"""Tests for Creator Studio v3: beat generator, animated meme reels, word-pop captions, auto-ducked mix_audio, AI image & Google Flow/Gemini AI video, and Visual Reel Timeline API/UI."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.storage import Storage
from app.tools.registry import ToolRegistry


@pytest.mark.asyncio
async def test_reel_studio_tools_auto_discovered_and_block_dot_git_writes(tmp_path: Path):
    cfg = Settings(
        workspace_dir=tmp_path / "ws",
        db_path=tmp_path / "data" / "v3_sec.db",
        access_token="tok-v3-sec",
    )
    storage = Storage(cfg.db_path)
    reg = ToolRegistry()
    loaded = reg.discover_and_register(cfg, storage)

    assert "app.tools.reel_studio_tools" in loaded
    for name in ("generate_bg_beat", "render_meme_reel", "burn_word_pop_captions", "generate_ai_image", "generate_ai_video"):
        tool = reg.get_tool(name)
        assert tool is not None
        assert tool.definition.permission == "WRITE"

    # Every new write tool must refuse .git paths via Settings.resolve_write_path
    r1 = await reg.execute("generate_bg_beat", {"style": "kuthu", "duration_seconds": 1.0, "output_path": ".git/beat.wav"})
    assert r1["ok"] is False and ".git" in r1["error"]

    r2 = await reg.execute("render_meme_reel", {"scenes": [{"meme_top": "Hi", "duration": 1.5}], "output_path": ".git/reel.mp4", "narrate": False})
    assert r2["ok"] is False and ".git" in r2["error"]

    r3 = await reg.execute("generate_ai_image", {"prompt": "Neon studio", "output_path": ".git/img.png"})
    assert r3["ok"] is False and ".git" in r3["error"]

    r4 = await reg.execute("generate_ai_video", {"prompt": "Cinematic drone", "output_path": ".git/vid.mp4"})
    assert r4["ok"] is False and ".git" in r4["error"]


@pytest.mark.asyncio
async def test_beats_auto_duck_word_pop_and_render_meme_reel_real_ffmpeg(tmp_path: Path):
    cfg = Settings(
        workspace_dir=tmp_path / "ws",
        db_path=tmp_path / "data" / "v3_media.db",
        access_token="tok-v3-media",
    )
    storage = Storage(cfg.db_path)
    reg = ToolRegistry()
    reg.discover_and_register(cfg, storage)

    # 1. Generate beats across all 4 styles
    for style in ("kuthu", "lofi", "tech", "trap"):
        bres = await reg.execute(
            "generate_bg_beat",
            {"style": style, "duration_seconds": 1.5, "output_path": f"media/beat_{style}.wav"},
        )
        assert bres["ok"] is True
        assert (cfg.workspace_dir / bres["output_path"]).stat().st_size > 10000

    # 2. Generate fallback visual poster image
    img_res = await reg.execute(
        "generate_ai_image",
        {"prompt": "3 AM Chennai coder neon desk", "output_path": "media/scene1.png", "aspect_ratio": "9:16"},
    )
    assert img_res["ok"] is True
    assert (cfg.workspace_dir / img_res["output_path"]).exists()

    # 3. Render 2-scene animated meme reel with word-pop captions & auto-ducked Kuthu beat
    reel_res = await reg.execute(
        "render_meme_reel",
        {
            "scenes": [
                {
                    "image_path": "media/scene1.png",
                    "meme_top": "POV: 3 AM CODING",
                    "stamp": "AYYO BUGS!",
                    "caption_text": "Macha deadline five mins la irukku",
                    "motion": "panic_zoom",
                    "duration": 1.5,
                },
                {
                    "meme_top": "AGENT # MASS ENTRY",
                    "stamp": "SEMMA MASS!",
                    "caption_text": "Oru click la ellame ready",
                    "motion": "confetti",
                    "duration": 1.5,
                },
            ],
            "output_path": "media/test_reel.mp4",
            "preset": "linkedin_square",
            "bg_music_style": "kuthu",
            "narrate": False,
            "fps": 12,
        },
    )
    assert reel_res["ok"] is True
    assert (cfg.workspace_dir / "media/test_reel.mp4").stat().st_size > 10000
    assert (cfg.workspace_dir / "media/test_reel.srt").exists()

    # 4. Burn trendy word-pop captions onto an existing clip + test auto-ducked mix_audio
    wp_res = await reg.execute(
        "burn_word_pop_captions",
        {
            "input_path": "media/test_reel.mp4",
            "text": "Trendy Word Pop Captions Working Live",
            "output_path": "media/test_wordpop.mp4",
        },
    )
    assert wp_res["ok"] is True
    assert (cfg.workspace_dir / "media/test_wordpop.mp4").stat().st_size > 10000

    mix_res = await reg.execute(
        "mix_audio",
        {
            "video_path": "media/test_reel.mp4",
            "audio_path": "media/beat_lofi.wav",
            "output_path": "media/test_ducked.mp4",
            "replace_original": False,
            "auto_duck": True,
            "normalize_loudness": True,
        },
    )
    assert mix_res["ok"] is True
    assert mix_res["auto_ducked"] is True
    assert mix_res["normalized_loudness"] is True


@pytest.mark.asyncio
async def test_generate_ai_video_google_flow_gemini_api_mocked(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    cfg = Settings(
        workspace_dir=tmp_path / "ws",
        db_path=tmp_path / "data" / "v3_vid.db",
        access_token="tok-v3-vid",
    )
    storage = Storage(cfg.db_path)
    reg = ToolRegistry()
    reg.discover_and_register(cfg, storage)

    # Without GEMINI_API_KEY -> clear actionable guidance
    missing = await reg.execute("generate_ai_video", {"prompt": "Neon cyber Chennai rain"})
    assert missing["ok"] is False
    assert "GEMINI_API_KEY" in missing["error"]

    # With GEMINI_API_KEY -> polls generate_videos operation and saves MP4 cleanly
    cfg.set_runtime_keys(gemini_api_key="test-gemini-video-key")

    class FakeModels:
        def generate_videos(self, **kwargs: Any) -> Any:
            assert kwargs["model"] == "gemini-omni-1.2-flash"
            return SimpleNamespace(done=False, name="ops/vid123")

    class FakeOps:
        def get(self, op: Any) -> Any:
            return SimpleNamespace(
                done=True,
                response=SimpleNamespace(
                    generated_videos=[
                        SimpleNamespace(video=SimpleNamespace(video_bytes=b"\x00\x00\x00\x18ftypmp42FAKEVIDEO"))
                    ]
                ),
            )

    class FakeClient:
        def __init__(self, api_key: str) -> None:
            self.models = FakeModels()
            self.operations = FakeOps()

    import google.genai as _genai

    monkeypatch.setattr(_genai, "Client", FakeClient)
    monkeypatch.setattr("time.sleep", lambda _s: None)

    ok_res = await reg.execute(
        "generate_ai_video",
        {"prompt": "Cinematic neon Chennai coding studio", "output_path": "media/flow_clip.mp4", "duration_seconds": 6},
    )
    assert ok_res["ok"] is True
    assert ok_res["engine"] == "gemini_video:gemini-omni-1.2-flash"
    assert (cfg.workspace_dir / "media/flow_clip.mp4").read_bytes().startswith(b"\x00\x00\x00\x18ftyp")


def test_studio_api_endpoints_ui_and_configurable_upload_cap(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("FORGEPILOT_MAX_UPLOAD_MB", "250")
    cfg = Settings(
        workspace_dir=tmp_path / "ws",
        db_path=tmp_path / "data" / "v3_api.db",
        access_token="tok-v3-api",
    )
    assert cfg.max_upload_bytes == 250 * 1024 * 1024

    app = create_app(cfg)
    client = TestClient(app, base_url="http://127.0.0.1:8000")
    headers = {"Authorization": "Bearer tok-v3-api"}

    presets = client.get("/api/studio/presets", headers=headers)
    assert presets.status_code == 200
    pdata = presets.json()
    assert "youtube_shorts" in pdata["export_presets"]
    assert "kuthu" in pdata["beat_styles"]
    assert pdata["gemini_video_model"] == "gemini-omni-1.2-flash"
    assert pdata["max_upload_mb"] == 250

    gen_img = client.post(
        "/api/studio/generate-image",
        headers=headers,
        json={"prompt": "Studio test art", "output_path": "media/api_art.png", "aspect_ratio": "1:1"},
    )
    assert gen_img.status_code == 200
    assert gen_img.json()["ok"] is True

    # Studio UI includes Visual Reel Timeline & AI Video tab
    html = client.get("/").text
    for expected_id in (
        'id="nav-reel"',
        'id="view-reel"',
        'id="btn-add-scene"',
        'id="btn-render-reel"',
        'id="reel-preset-select"',
        'id="reel-beat-select"',
        'id="ai-video-form"',
        'id="btn-gen-ai-video"',
    ):
        assert expected_id in html
