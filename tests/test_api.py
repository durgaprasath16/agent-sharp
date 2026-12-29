"""API endpoint and SSE streaming integration tests for AGENT # FastAPI app."""

from __future__ import annotations

from pathlib import Path
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


TEST_TOKEN = "test-secret-access-token-12345"


def _make_client(tmp_path: Path, **overrides) -> TestClient:
    cfg = Settings(
        workspace_dir=tmp_path / "ws",
        db_path=tmp_path / "data" / "api.db",
        access_token=overrides.pop("access_token", TEST_TOKEN),
        **overrides,
    )
    app = create_app(cfg)
    return TestClient(
        app,
        base_url="http://127.0.0.1:8000",
        headers={"Authorization": f"Bearer {cfg.access_token}"},
    )


def test_health_config_and_static_ui(tmp_path: Path):
    client = _make_client(tmp_path)

    r = client.get("/")
    assert r.status_code == 200
    assert "AGENT #" in r.text
    assert 'id="btn-mic"' in r.text
    assert 'id="btn-voice-toggle"' in r.text
    assert 'id="auth-modal"' in r.text

    h = client.get("/api/health").json()
    assert h["status"] == "ok"
    assert h["ffmpeg_available"] is True
    assert h["shell_enabled"] is False
    assert h["tool_count"] >= 20

    cfg = client.get("/api/config").json()
    assert len(cfg["skills"]) >= 6
    assert any(s["id"] == "voice_accessibility" for s in cfg["skills"])


def test_session_chat_stream_and_tasks_api(tmp_path: Path):
    client = _make_client(tmp_path)

    sess = client.post("/api/sessions", json={"title": "API Test"}).json()["session"]
    sid = sess["id"]

    # SSE stream endpoint
    with client.stream(
        "POST",
        "/api/chat/stream",
        json={"session_id": sid, "message": "List workspace files", "mode": "local"},
    ) as resp:
        assert resp.status_code == 200
        body = "".join(resp.iter_text())
        assert '"type": "routing"' in body
        assert '"type": "tool_result"' in body
        assert '"type": "done"' in body

    # Tasks CRUD
    t = client.post("/api/tasks", json={"title": "Edit video intro", "category": "editing", "priority": "high"}).json()["task"]
    assert t["status"] == "todo"
    patched = client.patch(f"/api/tasks/{t['id']}", json={"status": "done"}).json()["task"]
    assert patched["status"] == "done"

    # Path traversal blocked on file serving endpoint
    bad = client.get("/api/files/raw", params={"path": "../../etc/passwd"})
    assert bad.status_code == 403


def test_voice_accessibility_speak_endpoint(tmp_path: Path):
    client = _make_client(tmp_path)
    res = client.post("/api/voice/speak", json={"text": "AGENT sharp voice accessibility is working cleanly."})
    assert res.status_code == 200
    data = res.json()
    assert data["ok"] is True
    assert data["media_type"] == "audio"
    assert data["size_kb"] > 0

    audio_resp = client.get(data["output_url"])
    assert audio_resp.status_code == 200
    assert len(audio_resp.content) > 500
