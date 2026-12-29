"""Tests for in-chat Voice Recorder upload (/api/voice/record), profile listing, and voice cloning (/api/voice/clone)."""

from __future__ import annotations

import io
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
        wf.writeframes(b"\x00\x00" * 2400)  # 0.1s silence WAV
    return buf.getvalue()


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

    # Valid recording uploads cleanly and persists active voice profile in memory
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

    # Profiles endpoint lists the recorded sample
    prof = client.get("/api/voice/profiles", headers=headers)
    assert prof.status_code == 200
    pdata = prof.json()
    assert len(pdata["profiles"]) == 1
    assert pdata["active_voice_profile_path"] == body["path"]
    assert pdata["active_voice_profile_name"] == "Durga Prasath"

    # Without ElevenLabs key, /api/voice/clone activates local reference mode cleanly
    clone_local = client.post(
        "/api/voice/clone",
        headers=headers,
        json={"profile_path": body["path"], "voice_name": "Durga Prasath"},
    )
    assert clone_local.status_code == 200
    assert clone_local.json()["mode"] == "local_reference"


def test_voice_clone_with_elevenlabs_and_studio_ui_controls(tmp_path: Path, monkeypatch):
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

    def fake_elevenlabs(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("xi-api-key") == "el-test-key"
        return httpx.Response(200, json={"voice_id": "cloned_voice_durga_99"})

    transport = httpx.MockTransport(fake_elevenlabs)
    orig_async_client = httpx.AsyncClient

    def patched_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = transport
        return orig_async_client(*args, **kwargs)

    monkeypatch.setattr("httpx.AsyncClient", patched_client)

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

    # Studio UI renders the in-chat voice recorder controls
    html = client.get("/").text
    for expected_id in (
        'id="btn-rec-voice"',
        'id="voice-recorder-bar"',
        'id="voice-rec-audio"',
        'id="btn-save-voice-rec"',
        'id="btn-clone-voice-rec"',
    ):
        assert expected_id in html
