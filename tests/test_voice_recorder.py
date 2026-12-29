"""Tests for in-chat Voice Recorder & Upload (/api/voice/record), all phone/video audio formats, and voice cloning (/api/voice/clone)."""

from __future__ import annotations

import io
import subprocess
import wave
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def _make_sample_wav_bytes() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(b"\x10\x05" * 2400)  # 0.1s valid WAV
    return buf.getvalue()


def _make_ffmpeg_encoded_bytes(tmp_path: Path, ext: str) -> bytes:
    """Create a real valid audio/video recording (.m4a, .mp4, .ogg, .aac) using FFmpeg."""
    out_file = tmp_path / f"sample{ext}"
    if ext == ".mp4":
        cmd = [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=64x64:d=0.4",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=0.4",
            "-c:v", "libx264", "-c:a", "aac", "-shortest",
            str(out_file),
        ]
    elif ext == ".m4a":
        cmd = [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=0.4",
            "-c:a", "aac",
            str(out_file),
        ]
    elif ext == ".ogg":
        cmd = [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=0.4",
            "-c:a", "libvorbis",
            str(out_file),
        ]
    elif ext == ".aac":
        cmd = [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=0.4",
            "-c:a", "aac",
            str(out_file),
        ]
    else:
        raise ValueError(ext)
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return out_file.read_bytes()


def test_voice_record_profiles_security_and_local_clone(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    cfg = Settings(
        workspace_dir=tmp_path / "ws",
        db_path=tmp_path / "data" / "vrec.db",
        access_token="tok-vrec",
    )
    app = create_app(cfg)
    client = TestClient(app, base_url="http://127.0.0.1:8000")
    headers = {"Authorization": "Bearer tok-vrec"}

    # Unauthenticated requests must be rejected
    assert client.get("/api/voice/profiles").status_code == 401

    wav_bytes = _make_sample_wav_bytes()

    # Reject .git path attempts and non-audio extensions
    bad_git = client.post(
        "/api/voice/record?profile_name=.git/hooks",
        headers=headers,
        files={"file": ("voice.wav", wav_bytes, "audio/wav")},
    )
    assert bad_git.status_code == 403

    bad_ext = client.post(
        "/api/voice/record?profile_name=durga",
        headers=headers,
        files={"file": ("payload.html", b"<script>alert(1)</script>", "text/html")},
    )
    assert bad_ext.status_code == 400

    # Valid WAV recording uploads cleanly and persists active voice profile in memory
    ok_res = client.post(
        "/api/voice/record?profile_name=Durga+Prasath",
        headers=headers,
        files={"file": ("durga_sample.wav", wav_bytes, "audio/wav")},
    )
    assert ok_res.status_code == 200
    body = ok_res.json()
    assert body["ok"] is True
    assert body["path"].startswith("media/voice_samples/Durga_Prasath_")
    assert (cfg.workspace_dir / body["path"]).exists()

    # Profiles endpoint lists the recorded sample & supported formats
    prof = client.get("/api/voice/profiles", headers=headers)
    assert prof.status_code == 200
    pdata = prof.json()
    assert len(pdata["profiles"]) == 1
    assert pdata["active_voice_profile_path"] == body["path"]
    assert pdata["active_voice_profile_name"] == "Durga Prasath"
    for fmt in (".m4a", ".mp4", ".mp3", ".wav", ".ogg", ".opus", ".aac", ".3gp", ".mov"):
        assert fmt in pdata["supported_formats"]

    # Without ElevenLabs key, /api/voice/clone activates local_neural_profile cleanly
    clone_local = client.post(
        "/api/voice/clone",
        headers=headers,
        json={"profile_path": body["path"], "voice_name": "Durga Prasath"},
    )
    assert clone_local.status_code == 200
    assert clone_local.json()["mode"] == "local_neural_profile"


def test_voice_record_and_clone_supports_m4a_mp4_ogg_aac_phone_recordings(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    cfg = Settings(
        workspace_dir=tmp_path / "ws",
        db_path=tmp_path / "data" / "vformats.db",
        access_token="tok-vfmt",
    )
    app = create_app(cfg)
    client = TestClient(app, base_url="http://127.0.0.1:8000")
    headers = {"Authorization": "Bearer tok-vfmt"}

    for ext, mime in (
        (".m4a", "audio/mp4"),
        (".mp4", "video/mp4"),
        (".ogg", "audio/ogg"),
        (".aac", "audio/aac"),
    ):
        raw_bytes = _make_ffmpeg_encoded_bytes(tmp_path, ext)
        up = client.post(
            f"/api/voice/record?profile_name=Phone_{ext.lstrip('.')}",
            headers=headers,
            files={"file": (f"phone_rec{ext}", raw_bytes, mime)},
        )
        assert up.status_code == 200, f"Failed for {ext}: {up.text}"
        data = up.json()
        assert data["ok"] is True
        assert data["converted_to_wav"] is True
        assert data["path"].endswith(".wav")
        assert data["duration_seconds"] > 0

        cl = client.post(
            "/api/voice/clone",
            headers=headers,
            json={"profile_path": data["path"], "voice_name": f"Durga {ext}"},
        )
        assert cl.status_code == 200
        assert cl.json()["ok"] is True


def test_voice_clone_with_elevenlabs_fallback_and_studio_ui_controls(tmp_path: Path, monkeypatch):
    cfg = Settings(
        workspace_dir=tmp_path / "ws",
        db_path=tmp_path / "data" / "vclone.db",
        access_token="tok-vclone",
    )
    cfg.set_runtime_keys(elevenlabs_api_key="el-test-key")
    app = create_app(cfg)
    client = TestClient(app, base_url="http://127.0.0.1:8000")
    headers = {"Authorization": "Bearer tok-vclone"}

    up = client.post(
        "/api/voice/record?profile_name=Durga",
        headers=headers,
        files={"file": ("sample.wav", _make_sample_wav_bytes(), "audio/wav")},
    )
    assert up.status_code == 200
    rel_path = up.json()["path"]

    # 1. When ElevenLabs returns 200 -> cloud instant clone activates
    def fake_elevenlabs_ok(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("xi-api-key") == "el-test-key"
        return httpx.Response(200, json={"voice_id": "cloned_voice_durga_99"})

    orig_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        "httpx.AsyncClient",
        lambda *a, **kw: orig_async_client(*a, transport=httpx.MockTransport(fake_elevenlabs_ok), **kw),
    )

    res = client.post(
        "/api/voice/clone",
        headers=headers,
        json={"profile_path": rel_path, "voice_name": "Durga Prasath"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["mode"] == "elevenlabs_instant_clone"
    assert data["voice_id"] == "cloned_voice_durga_99"
    assert cfg.elevenlabs_voice_id == "cloned_voice_durga_99"

    # 2. When ElevenLabs returns 401 -> gracefully falls back to local_neural_profile instead of failing
    def fake_elevenlabs_401(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"detail": "invalid key"})

    monkeypatch.setattr(
        "httpx.AsyncClient",
        lambda *a, **kw: orig_async_client(*a, transport=httpx.MockTransport(fake_elevenlabs_401), **kw),
    )
    res_fb = client.post(
        "/api/voice/clone",
        headers=headers,
        json={"profile_path": rel_path, "voice_name": "Durga Prasath"},
    )
    assert res_fb.status_code == 200
    assert res_fb.json()["mode"] == "local_neural_profile"
    assert "elevenlabs_warning" in res_fb.json()

    # 3. Studio UI renders BOTH live Mic Record AND Upload Audio File controls
    html = client.get("/").text
    for expected_id in (
        'id="btn-rec-voice"',
        'id="voice-recorder-bar"',
        'id="voice-rec-audio"',
        'id="btn-save-voice-rec"',
        'id="btn-clone-voice-rec"',
        'id="voice-sample-file-input"',
        'id="btn-upload-voice-sample"',
    ):
        assert expected_id in html
