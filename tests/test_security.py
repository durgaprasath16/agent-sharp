"""Dedicated security tests covering all 5 hardening corrections."""

from __future__ import annotations

from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from app.config import BASE_DIR, Settings
from app.main import UPLOAD_CHUNK_BYTES, create_app
from app.storage import Storage
from app.tools.dev_tools import register_dev_tools
from app.tools.registry import ToolRegistry
from app.tools.workflow_tools import register_workflow_tools


SECRET_TOKEN = "super-secret-agent-sharp-token-999"


# ---------- Correction 1: Host 127.0.0.1 defaults & README wording ----------


def test_host_defaults_use_loopback_not_all_interfaces():
    run_sh = (BASE_DIR / "run.sh").read_text(encoding="utf-8")
    env_example = (BASE_DIR / ".env.example").read_text(encoding="utf-8")
    readme = (BASE_DIR / "README.md").read_text(encoding="utf-8")

    assert "127.0.0.1" in run_sh
    assert "0.0.0.0" not in run_sh

    assert "FORGEPILOT_HOST=127.0.0.1" in env_example
    assert "0.0.0.0" not in env_example
    assert "FORGEPILOT_ACCESS_TOKEN=" in env_example
    assert "FORGEPILOT_ENABLE_SHELL=false" in env_example

    assert "127.0.0.1" in readme
    assert "run_shell (sandboxed)" not in readme


# ---------- Correction 2: Mandatory access token & startup refusal ----------


def test_app_refuses_to_start_without_access_token(tmp_path: Path):
    cfg = Settings(
        workspace_dir=tmp_path / "ws",
        db_path=tmp_path / "data" / "no_tok.db",
        access_token="",
    )
    with pytest.raises(RuntimeError, match="FORGEPILOT_ACCESS_TOKEN"):
        create_app(cfg)

    # Deferred module-level app must also refuse startup during lifespan
    deferred_app = create_app(cfg, _defer_token_check=True)
    with pytest.raises(RuntimeError, match="FORGEPILOT_ACCESS_TOKEN"):
        with TestClient(deferred_app, base_url="http://127.0.0.1:8000"):
            pass


def test_all_api_routes_require_valid_access_token_and_media_cookie_works(tmp_path: Path):
    cfg = Settings(
        workspace_dir=tmp_path / "ws",
        db_path=tmp_path / "data" / "auth.db",
        access_token=SECRET_TOKEN,
    )
    (cfg.workspace_dir / "media" / "sample.txt").write_text("hello media", encoding="utf-8")
    app = create_app(cfg)

    anon = TestClient(app, base_url="http://127.0.0.1:8000")
    # Static UI still loads so the user can enter the token in the unlock dialog
    assert anon.get("/").status_code == 200

    # Every /api route must reject missing or wrong tokens
    protected_gets = [
        "/api/health",
        "/api/config",
        "/api/skills",
        "/api/tools",
        "/api/sessions",
        "/api/tasks",
        "/api/memory",
        "/api/workflows",
        "/api/files",
        "/api/files/raw?path=media/sample.txt",
    ]
    for path in protected_gets:
        assert anon.get(path).status_code == 401, f"Expected 401 on GET {path}"
        assert (
            anon.get(path, headers={"Authorization": "Bearer wrong-token"}).status_code == 401
        ), f"Expected 401 with wrong token on GET {path}"

    assert anon.post("/api/auth/session").status_code == 401
    assert anon.post("/api/chat/stream", json={"session_id": "s1", "message": "hi"}).status_code == 401

    # Valid Bearer token unlocks API + establishes HttpOnly media session cookie
    auth_headers = {"Authorization": f"Bearer {SECRET_TOKEN}"}
    assert anon.get("/api/health", headers=auth_headers).status_code == 200

    sess_resp = anon.post("/api/auth/session", headers=auth_headers)
    assert sess_resp.status_code == 200
    assert "agent_media_session" in sess_resp.cookies

    # Native browser media element request (no Bearer header, uses HttpOnly cookie) succeeds for /api/files/raw
    raw_resp = anon.get("/api/files/raw?path=media/sample.txt")
    assert raw_resp.status_code == 200
    assert raw_resp.text == "hello media"

    # Media cookie alone does NOT unlock other API endpoints
    assert anon.get("/api/config").status_code == 401


# ---------- Correction 3: No wildcard CORS; reject foreign Origin & unknown Host ----------


def test_no_wildcard_cors_and_rejects_foreign_origin_or_unknown_host(tmp_path: Path):
    cfg = Settings(
        workspace_dir=tmp_path / "ws",
        db_path=tmp_path / "data" / "cors.db",
        access_token=SECRET_TOKEN,
    )
    app = create_app(cfg)
    auth_headers = {"Authorization": f"Bearer {SECRET_TOKEN}"}

    client = TestClient(app, base_url="http://127.0.0.1:8000")

    # Same-origin local request succeeds and returns NO wildcard CORS header
    ok = client.get(
        "/api/health",
        headers={**auth_headers, "Origin": "http://127.0.0.1:8000"},
    )
    assert ok.status_code == 200
    assert "access-control-allow-origin" not in {k.lower() for k in ok.headers.keys()}

    # Foreign Origin rejected with 403
    foreign = client.get(
        "/api/health",
        headers={**auth_headers, "Origin": "https://evil.example"},
    )
    assert foreign.status_code == 403

    # Cross-port local Origin rejected with 403
    cross_port = client.get(
        "/api/health",
        headers={**auth_headers, "Origin": "http://localhost:9999"},
    )
    assert cross_port.status_code == 403

    # Unknown Host rejected with 403 (DNS rebinding protection)
    bad_host_client = TestClient(app, base_url="http://evil.example:8000")
    assert bad_host_client.get("/api/health", headers=auth_headers).status_code == 403
    assert bad_host_client.get("/").status_code == 403


# ---------- Correction 4: run_shell disabled by default & strips API keys when opted in ----------


@pytest.mark.asyncio
async def test_run_shell_disabled_by_default_including_workflows(tmp_path: Path):
    cfg = Settings(
        workspace_dir=tmp_path / "ws",
        db_path=tmp_path / "data" / "shell_off.db",
        access_token=SECRET_TOKEN,
        enable_shell=False,
    )
    storage = Storage(cfg.db_path)
    reg = ToolRegistry()
    register_dev_tools(reg, cfg)
    register_workflow_tools(reg, storage, cfg)

    # Not registered as an available tool
    tool_names = [t.name for t in reg.get_definitions()]
    assert "run_shell" not in tool_names

    # Blocked when saving a workflow via tool
    save_res = await reg.execute(
        "save_workflow",
        {
            "name": "Shell Attempt",
            "description": "Should be blocked",
            "steps": [{"tool": "run_shell", "arguments": {"command": "echo hacked"}}],
        },
    )
    assert save_res["ok"] is False

    # Blocked even if pre-inserted directly in SQLite and executed via run_workflow
    wf = storage.save_workflow(
        "Direct DB Shell WF",
        "Inserted directly",
        [{"tool": "run_shell", "arguments": {"command": "echo hacked"}}],
    )
    run_res = await reg.execute("run_workflow", {"workflow_id_or_name": wf["id"]})
    assert run_res["ok"] is False

    # Also blocked via REST API POST /api/workflows
    client = TestClient(
        create_app(cfg),
        base_url="http://127.0.0.1:8000",
        headers={"Authorization": f"Bearer {SECRET_TOKEN}"},
    )
    api_wf = client.post(
        "/api/workflows",
        json={
            "name": "API Shell Attempt",
            "description": "Should be blocked",
            "steps": [{"tool": "run_shell", "arguments": {"command": "id"}}],
        },
    )
    assert api_wf.status_code == 403


@pytest.mark.asyncio
async def test_run_shell_opt_in_strips_api_keys_and_secrets(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "secret-gemini-value")
    monkeypatch.setenv("OPENAI_API_KEY", "secret-openai-value")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret-anthropic-value")
    monkeypatch.setenv("ELEVENLABS_API_KEY", "secret-eleven-value")
    monkeypatch.setenv("FORGEPILOT_ACCESS_TOKEN", SECRET_TOKEN)
    monkeypatch.setenv("GH_TOKEN", "secret-gh-token")

    cfg = Settings(
        workspace_dir=tmp_path / "ws",
        db_path=tmp_path / "data" / "shell_on.db",
        access_token=SECRET_TOKEN,
        enable_shell=True,
    )
    reg = ToolRegistry()
    register_dev_tools(reg, cfg)

    res = await reg.execute("run_shell", {"command": "env"})
    assert res["ok"] is True
    out = res["stdout"]
    for leaked in (
        "secret-gemini-value",
        "secret-openai-value",
        "secret-anthropic-value",
        "secret-eleven-value",
        SECRET_TOKEN,
        "secret-gh-token",
        "GEMINI_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "ELEVENLABS_API_KEY",
        "FORGEPILOT_ACCESS_TOKEN",
        "GH_TOKEN",
    ):
        assert leaked not in out


# ---------- Correction 5: Chunked streaming 100 MB upload limit ----------


def test_chunked_upload_enforces_limit_and_cleans_up_temp_files(tmp_path: Path):
    # Verify default limit is 100 MiB
    default_cfg = Settings(workspace_dir=tmp_path / "ws_def", db_path=tmp_path / "d1.db", access_token=SECRET_TOKEN)
    assert default_cfg.max_upload_bytes == 100 * 1024 * 1024

    # Use a multi-chunk limit (2.5 MiB > UPLOAD_CHUNK_BYTES=1 MiB) so we exercise real multi-chunk streaming
    limit = int(UPLOAD_CHUNK_BYTES * 2.5)
    cfg = Settings(
        workspace_dir=tmp_path / "ws_up",
        db_path=tmp_path / "data" / "up.db",
        access_token=SECRET_TOKEN,
        max_upload_bytes=limit,
    )
    client = TestClient(
        create_app(cfg),
        base_url="http://127.0.0.1:8000",
        headers={"Authorization": f"Bearer {SECRET_TOKEN}"},
    )

    # Under-limit multi-chunk upload succeeds
    ok_payload = b"A" * (UPLOAD_CHUNK_BYTES + 1234)
    ok_resp = client.post(
        "/api/files/upload?folder=media",
        files={"file": ("good.bin", ok_payload, "application/octet-stream")},
    )
    assert ok_resp.status_code == 200
    assert ok_resp.json()["size_bytes"] == len(ok_payload)
    assert (cfg.workspace_dir / "media" / "good.bin").read_bytes() == ok_payload

    # Oversized upload rejected with 413 and leaves no destination or temp files
    too_big = b"B" * (limit + 500_000)
    bad_resp = client.post(
        "/api/files/upload?folder=media",
        files={"file": ("huge.bin", too_big, "application/octet-stream")},
    )
    assert bad_resp.status_code == 413
    assert not (cfg.workspace_dir / "media" / "huge.bin").exists()
    leftover_tmps = list((cfg.workspace_dir / "media").glob(".upload_*"))
    assert leftover_tmps == []
