"""Tests for Creator Studio v4: async job queue, live progress/cancel, social publish kits, YouTube/IG APIs, and local voice-clone Docker profile."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any, Dict

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import BASE_DIR, Settings
from app.jobs import JobManager
from app.main import create_app
from app.storage import Storage
from app.tools.registry import ToolRegistry


def _make_settings(tmp_path: Path, **kwargs: Any) -> Settings:
    ws = tmp_path / "workspace"
    ws.mkdir(parents=True, exist_ok=True)
    return Settings(
        workspace_dir=ws,
        db_path=tmp_path / "data" / "test.db",
        access_token="v4-secret-token",
        **kwargs,
    )


def _auth_headers() -> Dict[str, str]:
    return {"Authorization": "Bearer v4-secret-token", "Host": "127.0.0.1:8000"}


def test_publish_tools_auto_discovered_and_permissions(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    storage = Storage(cfg.db_path)
    reg = ToolRegistry()
    loaded = reg.discover_and_register(cfg, storage)

    assert "app.tools.publish_tools" in loaded
    assert reg.get_tool("prepare_social_publish_kit").definition.permission == "WRITE"
    assert reg.get_tool("publish_youtube_short").definition.permission == "DANGEROUS"
    assert reg.get_tool("publish_instagram_reel").definition.permission == "DANGEROUS"


def test_publish_kit_blocks_git_output_dir(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    storage = Storage(cfg.db_path)
    reg = ToolRegistry()
    reg.discover_and_register(cfg, storage)

    vid = cfg.workspace_dir / "media" / "clip.mp4"
    vid.parent.mkdir(parents=True, exist_ok=True)
    vid.write_bytes(b"fake-mp4")

    res = asyncio.run(
        reg.execute(
            "prepare_social_publish_kit",
            {"video_path": "media/clip.mp4", "title": "Hack", "output_dir": ".git/hooks"},
        )
    )
    assert res["ok"] is False
    assert ".git" in res["error"].lower()


def test_job_manager_progress_stream_and_cancel() -> None:
    async def _exercise() -> None:
        jm = JobManager(max_history=15)

        async def _fast_job(update):
            update(35, "Rendering frames")
            await asyncio.sleep(0.02)
            update(80, "Muxing audio")
            await asyncio.sleep(0.02)
            return {"ok": True, "output_path": "media/done.mp4"}

        rec = jm.submit("render_reel", "Fast Reel", _fast_job)
        snapshots = []
        async for snap in jm.stream_job(rec.job_id, heartbeat_s=0.1):
            snapshots.append(snap)
        assert snapshots[-1]["status"] == "completed"
        assert snapshots[-1]["progress"] == 100
        assert snapshots[-1]["result"]["output_path"] == "media/done.mp4"

        async def _slow_job(update):
            update(20, "Long encode")
            await asyncio.sleep(10.0)
            return {"ok": True}

        slow = jm.submit("render_reel", "Slow Reel", _slow_job)
        await asyncio.sleep(0.03)
        cancelled = jm.cancel_job(slow.job_id)
        assert cancelled is not None
        assert cancelled.status == "cancelled"
        await jm.wait_for_job(slow.job_id, timeout=1.0)
        assert jm.get_job(slow.job_id).status == "cancelled"

    asyncio.run(_exercise())


def test_real_ffmpeg_publish_kit_and_thumbnail(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    storage = Storage(cfg.db_path)
    reg = ToolRegistry()
    reg.discover_and_register(cfg, storage)

    # Create a real short 9:16 video with audio via render_meme_reel
    demo = asyncio.run(
        reg.execute(
            "render_meme_reel",
            {
                "scenes": [{"meme_top": "AGENT # v4", "stamp": "LAUNCH", "duration": 1.5}],
                "output_path": "media/source_demo.mp4",
                "preset": "youtube_shorts",
                "bg_music_style": "kuthu",
                "narrate": False,
                "fps": 12,
            },
        )
    )
    assert demo["ok"] is True, demo

    kit = asyncio.run(
        reg.execute(
            "prepare_social_publish_kit",
            {
                "video_path": "media/source_demo.mp4",
                "title": "AGENT # Studio Demo",
                "caption": "Built end-to-end with AGENT #",
                "platform": "youtube_shorts",
                "reencode_compliant": True,
            },
        )
    )
    assert kit["ok"] is True
    assert kit["checks"]["duration_ok"] is True
    assert kit["checks"]["is_portrait"] is True
    assert kit["checks"]["codec_h264"] is True
    assert (cfg.workspace_dir / kit["kit_path"]).exists()
    assert (cfg.workspace_dir / kit["guide_path"]).exists()
    assert kit["thumbnail_path"] and (cfg.workspace_dir / kit["thumbnail_path"]).exists()
    saved_json = json.loads((cfg.workspace_dir / kit["kit_path"]).read_text(encoding="utf-8"))
    assert "#Shorts" in saved_json["hashtags"]


def test_youtube_and_instagram_publish_mocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _make_settings(tmp_path)
    storage = Storage(cfg.db_path)
    reg = ToolRegistry()
    reg.discover_and_register(cfg, storage)

    vid = cfg.workspace_dir / "media" / "short.mp4"
    vid.parent.mkdir(parents=True, exist_ok=True)
    vid.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 512)

    # Missing token returns clean error
    monkeypatch.delenv("YOUTUBE_ACCESS_TOKEN", raising=False)
    no_yt = asyncio.run(reg.execute("publish_youtube_short", {"video_path": "media/short.mp4", "title": "Test"}))
    assert no_yt["ok"] is False
    assert "YOUTUBE_ACCESS_TOKEN" in no_yt["error"]

    # Non-HTTPS rejected for Instagram
    bad_ig = asyncio.run(reg.execute("publish_instagram_reel", {"video_url": "http://insecure.example/v.mp4"}))
    assert bad_ig["ok"] is False
    assert "https://" in bad_ig["error"]

    # Mock httpx.AsyncClient for both YouTube resumable upload and Instagram 2-step Graph API
    class FakeResp:
        def __init__(self, status_code: int, payload: Dict[str, Any], headers: Dict[str, str] | None = None):
            self.status_code = status_code
            self._payload = payload
            self.headers = headers or {}
            self.text = json.dumps(payload)

        def json(self) -> Dict[str, Any]:
            return self._payload

    class FakeAsyncClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def post(self, url: str, **kwargs: Any) -> FakeResp:
            if "googleapis.com/upload/youtube" in url:
                return FakeResp(200, {}, headers={"location": "https://upload.youtube.example/session-1"})
            if url.endswith("/media"):
                return FakeResp(200, {"id": "ig_creation_99"})
            if url.endswith("/media_publish"):
                return FakeResp(200, {"id": "ig_media_777"})
            return FakeResp(404, {"error": "unknown"})

        async def put(self, url: str, **kwargs: Any) -> FakeResp:
            assert url == "https://upload.youtube.example/session-1"
            return FakeResp(200, {"id": "yt_short_abc123"})

    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)
    monkeypatch.setenv("YOUTUBE_ACCESS_TOKEN", "fake-yt-token")
    monkeypatch.setenv("IG_USER_ID", "178414000000")
    monkeypatch.setenv("IG_ACCESS_TOKEN", "fake-ig-token")

    yt_res = asyncio.run(
        reg.execute(
            "publish_youtube_short",
            {"video_path": "media/short.mp4", "title": "My AI Short", "privacy_status": "private"},
        )
    )
    assert yt_res["ok"] is True
    assert yt_res["video_id"] == "yt_short_abc123"
    assert yt_res["url"] == "https://youtube.com/shorts/yt_short_abc123"

    ig_res = asyncio.run(
        reg.execute(
            "publish_instagram_reel",
            {"video_url": "https://cdn.example.com/reel.mp4", "caption": "AGENT # Reel"},
        )
    )
    assert ig_res["ok"] is True
    assert ig_res["media_id"] == "ig_media_777"


def test_local_xtts_voice_clone_url_wired_into_voiceover(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _make_settings(tmp_path, local_voice_clone_url="http://127.0.0.1:8020")
    sample = cfg.workspace_dir / "media" / "voice_samples" / "durga_voice.wav"
    sample.parent.mkdir(parents=True, exist_ok=True)
    sample.write_bytes(b"RIFF" + b"\x00" * 600)

    storage = Storage(cfg.db_path)
    reg = ToolRegistry()
    reg.discover_and_register(cfg, storage)

    class FakeResp:
        status_code = 200
        content = b"RIFF" + b"\x11" * 1024

    class FakeClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def post(self, url: str, **kwargs: Any) -> FakeResp:
            assert url == "http://127.0.0.1:8020/tts_to_audio"
            assert kwargs["json"]["speaker_wav"] == "durga_voice.wav"
            return FakeResp()

    monkeypatch.setattr(httpx, "AsyncClient", FakeClient)
    res = asyncio.run(
        reg.execute(
            "generate_voiceover",
            {"text": "Hello from local cloned voice!", "output_path": "media/local_cloned.wav"},
        )
    )
    assert res["ok"] is True
    assert res["engine"] == "local_xtts_clone"
    assert (cfg.workspace_dir / "media" / "local_cloned.wav").exists()


def test_gemini_38_flash_tts_expressive_voiceover_mocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import base64
    import math
    import struct

    cfg = _make_settings(tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-tts-key")
    storage = Storage(cfg.db_path)
    reg = ToolRegistry()
    reg.discover_and_register(cfg, storage)

    # 0.5s 24kHz 16-bit mono PCM sine tone
    pcm = b"".join(
        struct.pack("<h", int(12000 * math.sin(2 * math.pi * 440 * i / 24000)))
        for i in range(12000)
    )
    b64_pcm = base64.b64encode(pcm).decode("ascii")

    class FakeResp:
        status_code = 200

        def json(self) -> Dict[str, Any]:
            return {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "inlineData": {
                                        "mimeType": "audio/pcm;rate=24000",
                                        "data": b64_pcm,
                                    }
                                }
                            ]
                        }
                    }
                ]
            }

    captured: Dict[str, Any] = {}

    class FakeClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def post(self, url: str, **kwargs: Any) -> FakeResp:
            captured["url"] = url
            captured["json"] = kwargs.get("json")
            return FakeResp()

    monkeypatch.setattr(httpx, "AsyncClient", FakeClient)
    res = asyncio.run(
        reg.execute(
            "generate_voiceover",
            {
                "text": "Macha! <laugh> AGENT Sharp vera level da!",
                "output_path": "media/gemini_expressive.mp3",
                "expression_style": "Energetic young Chennai tech creator with warm expressive Tanglish delivery",
                "voice_name": "Puck",
            },
        )
    )
    assert res["ok"] is True, res
    assert res["engine"] == "gemini_tts:gemini-3.8-flash-tts"
    assert res["voice_name"] == "Puck"
    assert "v1beta/models/gemini-3.8-flash-tts:generateContent" in captured["url"]
    assert captured["json"]["contents"][0]["parts"][0]["speech_metadata"]["style"].startswith("Energetic")
    assert (cfg.workspace_dir / "media" / "gemini_expressive.mp3").stat().st_size > 500


def test_async_jobs_and_publish_api_endpoints_and_ui(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    app = create_app(cfg)

    with TestClient(app) as client:
        # Must reject unauthenticated access
        assert client.get("/api/jobs", headers={"Host": "127.0.0.1:8000"}).status_code == 401

        presets = client.get("/api/studio/presets", headers=_auth_headers())
        assert presets.status_code == 200
        assert "youtube_shorts" in presets.json()["publish_platforms"]

        # Submit an async Reel render job and poll until complete
        submit = client.post(
            "/api/studio/render-reel-async",
            headers=_auth_headers(),
            json={
                "scenes": [
                    {
                        "meme_top": "ASYNC JOB TEST",
                        "stamp": "LIVE PROGRESS",
                        "narration": "Background render test",
                        "duration": 1.5,
                    }
                ],
                "output_path": "media/async_test_reel.mp4",
                "preset": "instagram_reels",
                "bg_music_style": "none",
                "narrate": False,
                "fps": 12,
            },
        )
        assert submit.status_code == 202
        job_id = submit.json()["job"]["job_id"]

        final_job = None
        for _ in range(80):
            r = client.get(f"/api/jobs/{job_id}", headers=_auth_headers())
            assert r.status_code == 200
            final_job = r.json()["job"]
            if final_job["status"] in ("completed", "failed", "cancelled"):
                break
            time.sleep(0.1)

        assert final_job is not None
        assert final_job["status"] == "completed", final_job
        assert final_job["progress"] == 100
        assert (cfg.workspace_dir / "media" / "async_test_reel.mp4").exists()

        # Prepare publish kit via REST endpoint on the newly rendered reel
        kit_resp = client.post(
            "/api/studio/publish-kit",
            headers=_auth_headers(),
            json={
                "video_path": "media/async_test_reel.mp4",
                "title": "Async Reel Launch",
                "caption": "Zero UI blocking!",
                "platform": "instagram_reels",
            },
        )
        assert kit_resp.status_code == 200
        assert kit_resp.json()["ok"] is True

        # Verify v4 UI panels exist in served index.html
        html = client.get("/", headers={"Host": "127.0.0.1:8000"}).text
        assert 'id="studio-jobs-panel"' in html
        assert 'id="social-publish-form"' in html
        assert 'id="btn-publish-yt"' in html
        assert 'id="btn-publish-ig"' in html

    # Verify docker-compose.yml loopback binding & voice-clone profiles
    compose_text = (BASE_DIR / "docker-compose.yml").read_text(encoding="utf-8")
    assert "127.0.0.1:${FORGEPILOT_PORT:-8000}:8000" in compose_text
    assert 'profiles: ["voice-clone-cpu"]' in compose_text
    assert 'profiles: ["voice-clone-gpu"]' in compose_text
