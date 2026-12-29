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


# ---------- New Fix 1: Block write_file and uploads into .git (any case + symlinks) ----------


@pytest.mark.asyncio
async def test_block_write_file_and_uploads_into_dot_git_any_case_and_symlinks(tmp_path: Path):
    cfg = Settings(
        workspace_dir=tmp_path / "ws",
        db_path=tmp_path / "data" / "git_block.db",
        access_token=SECRET_TOKEN,
    )
    (cfg.workspace_dir / ".git").mkdir(parents=True, exist_ok=True)
    (cfg.workspace_dir / "projects" / ".Git").mkdir(parents=True, exist_ok=True)

    # Create symlinks pointing into .git (existing dir + dangling target)
    git_link = cfg.workspace_dir / "projects" / "git_link"
    git_link.symlink_to(cfg.workspace_dir / ".git")
    dangling_link = cfg.workspace_dir / "projects" / "dangling_cfg"
    dangling_link.symlink_to(cfg.workspace_dir / ".git" / "config")

    reg = ToolRegistry()
    register_dev_tools(reg, cfg)

    blocked_paths = [
        ".git/config",
        ".GIT/hooks/pre-commit",
        "projects/.Git/HEAD",
        ".git",
        ".GiT",
        "projects/git_link/config",
        "projects/dangling_cfg",
    ]
    for bad_path in blocked_paths:
        res = await reg.execute("write_file", {"path": bad_path, "content": "pwned"})
        assert res["ok"] is False, f"Expected write_file to block {bad_path}"

    # Verify upload endpoint blocks .git filenames, folders, and symlinks into .git
    client = TestClient(
        create_app(cfg),
        base_url="http://127.0.0.1:8000",
        headers={"Authorization": f"Bearer {SECRET_TOKEN}"},
    )
    for folder, fname in (
        ("media", ".git"),
        ("media", ".GIT"),
        ("projects", ".Git"),
        ("media", ".git/config"),
        (".git", "config"),
        (".GIT", "hooks"),
    ):
        resp = client.post(
            f"/api/files/upload?folder={folder}",
            files={"file": (fname, b"evil", "application/octet-stream")},
        )
        assert resp.status_code == 403, f"Expected 403 uploading {fname} into {folder}"

    # Upload targeting a symlink file inside media pointing into .git/config
    media_sym = cfg.workspace_dir / "media" / "evil_link.txt"
    media_sym.symlink_to(cfg.workspace_dir / ".git" / "config")
    resp_sym = client.post(
        "/api/files/upload?folder=media",
        files={"file": ("evil_link.txt", b"evil", "text/plain")},
    )
    assert resp_sym.status_code == 403

    # Upload when media folder itself is a symlink into .git
    media_dir = cfg.workspace_dir / "media"
    media_sym.unlink()
    media_dir.rmdir()
    media_dir.symlink_to(cfg.workspace_dir / ".git")
    resp_dir_sym = client.post(
        "/api/files/upload?folder=media",
        files={"file": ("config", b"evil", "text/plain")},
    )
    assert resp_dir_sym.status_code == 403


# ---------- New Fix 2: Harden git_status_diff against config & attributes RCE ----------


@pytest.mark.asyncio
async def test_git_status_diff_blocks_fsmonitor_filters_textconv_includes_and_gitfile(tmp_path: Path):
    import subprocess

    ws = tmp_path / "ws"
    cfg = Settings(workspace_dir=ws, db_path=tmp_path / "data" / "git_safe.db", access_token=SECRET_TOKEN)
    subprocess.run(["git", "init", "-q"], cwd=str(ws), check=True)
    (ws / "hello.txt").write_text("hello\n", encoding="utf-8")
    subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=t@example.com", "add", "hello.txt"],
        cwd=str(ws),
        check=True,
    )
    subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=t@example.com", "commit", "-q", "-m", "init"],
        cwd=str(ws),
        check=True,
    )
    (ws / "hello.txt").write_text("hello modified\n", encoding="utf-8")

    reg = ToolRegistry()
    register_dev_tools(reg, cfg)

    # Normal clean repo works safely
    ok_res = await reg.execute("git_status_diff", {"include_diff": True})
    assert ok_res["ok"] is True
    assert ok_res["is_git_repo"] is True
    assert "hello.txt" in ok_res["status"]

    base_config = (ws / ".git" / "config").read_text(encoding="utf-8")
    marker = tmp_path / "rce_marker"

    # 1. core.fsmonitor RCE attempt
    (ws / ".git" / "config").write_text(
        base_config + f'\n[core]\n\tfsmonitor = "touch {marker}"\n', encoding="utf-8"
    )
    r1 = await reg.execute("git_status_diff", {"include_diff": True})
    assert r1["ok"] is False
    assert not marker.exists()

    # 2. filter.<driver>.clean + .gitattributes RCE attempt
    (ws / ".gitattributes").write_text("* filter=evil\n", encoding="utf-8")
    (ws / ".git" / "config").write_text(
        base_config + f'\n[filter "evil"]\n\tclean = touch {marker}\n', encoding="utf-8"
    )
    r2 = await reg.execute("git_status_diff", {"include_diff": True})
    assert r2["ok"] is False
    assert not marker.exists()

    # 3. diff.<driver>.textconv + .gitattributes RCE attempt
    (ws / ".gitattributes").write_text("* diff=evil\n", encoding="utf-8")
    (ws / ".git" / "config").write_text(
        base_config + f'\n[diff "evil"]\n\ttextconv = touch {marker}\n', encoding="utf-8"
    )
    r3 = await reg.execute("git_status_diff", {"include_diff": True})
    assert r3["ok"] is False
    assert not marker.exists()

    # 4. [include] directive sneaking external config
    (ws / ".git" / "config").write_text(
        base_config + "\n[include]\n\tpath = ../sneaky.cfg\n", encoding="utf-8"
    )
    r4 = await reg.execute("git_status_diff", {"include_diff": False})
    assert r4["ok"] is False
    assert not marker.exists()

    # 5. .git gitfile redirection
    import shutil

    shutil.rmtree(ws / ".git")
    (ws / ".git").write_text("gitdir: /tmp/external-git\n", encoding="utf-8")
    r5 = await reg.execute("git_status_diff", {"include_diff": False})
    assert r5["ok"] is False


# ---------- New Fix 3: /api/files/raw prevents HTML/SVG script execution & token theft ----------


def test_raw_file_endpoint_blocks_html_and_svg_script_execution(tmp_path: Path):
    cfg = Settings(
        workspace_dir=tmp_path / "ws",
        db_path=tmp_path / "data" / "raw_xss.db",
        access_token=SECRET_TOKEN,
    )
    (cfg.workspace_dir / "projects" / "xss.html").write_text(
        "<html><body><script>fetch('/api/config',{headers:{Authorization:'Bearer '+sessionStorage.getItem('agent_sharp_access_token')}})</script></body></html>",
        encoding="utf-8",
    )
    (cfg.workspace_dir / "media" / "xss.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" onload="alert(document.domain)"></svg>',
        encoding="utf-8",
    )
    # Minimal valid 1x1 PNG bytes for passive media preview check
    (cfg.workspace_dir / "media" / "ok.png").write_bytes(
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"
    )

    client = TestClient(
        create_app(cfg),
        base_url="http://127.0.0.1:8000",
        headers={"Authorization": f"Bearer {SECRET_TOKEN}"},
    )

    for active_path in ("projects/xss.html", "media/xss.svg"):
        resp = client.get("/api/files/raw", params={"path": active_path})
        assert resp.status_code == 200
        ctype = resp.headers.get("content-type", "").lower()
        assert "text/html" not in ctype
        assert "image/svg" not in ctype
        assert ctype.startswith("application/octet-stream")
        assert resp.headers.get("content-disposition", "").lower().startswith("attachment")
        assert resp.headers.get("x-content-type-options", "").lower() == "nosniff"
        csp = resp.headers.get("content-security-policy", "").lower()
        assert "sandbox" in csp
        assert "script-src 'none'" in csp
        assert resp.headers.get("referrer-policy", "").lower() == "no-referrer"

    # Passive PNG still previews inline safely with nosniff + CSP sandbox
    png_resp = client.get("/api/files/raw", params={"path": "media/ok.png"})
    assert png_resp.status_code == 200
    assert png_resp.headers.get("content-type", "").lower().startswith("image/png")
    assert png_resp.headers.get("x-content-type-options", "").lower() == "nosniff"
    assert "sandbox" in png_resp.headers.get("content-security-policy", "").lower()


# ---------- New Fix 4: Default LLM model IDs match current official docs ----------


def test_default_model_names_match_current_official_docs(tmp_path: Path, monkeypatch):
    for var in ("GEMINI_MODEL", "OPENAI_MODEL", "ANTHROPIC_MODEL"):
        monkeypatch.delenv(var, raising=False)

    cfg = Settings(
        workspace_dir=tmp_path / "ws",
        db_path=tmp_path / "data" / "models.db",
        access_token=SECRET_TOKEN,
    )
    assert cfg.gemini_model == "gemini-helium"
    assert cfg.openai_model == "gpt-6.2-sol"
    assert cfg.anthropic_model == "claude-sonnet-5-6"

    env_example = (BASE_DIR / ".env.example").read_text(encoding="utf-8")
    assert "GEMINI_MODEL=gemini-helium" in env_example
    assert "OPENAI_MODEL=gpt-6.2-sol" in env_example
    assert "ANTHROPIC_MODEL=claude-sonnet-5-6" in env_example
    for deprecated in ("gemini-2.5-flash", "gpt-4o-mini", "claude-sonnet-4-20250514"):
        assert deprecated not in env_example


# ---------- Fix: Every media & content write tool refuses .git paths ----------


@pytest.mark.asyncio
async def test_media_and_content_write_tools_refuse_dot_git_paths(tmp_path: Path):
    from app.tools.content_tools import register_content_tools
    from app.tools.media_tools import register_media_tools

    cfg = Settings(
        workspace_dir=tmp_path / "ws",
        db_path=tmp_path / "data" / "media_git.db",
        access_token=SECRET_TOKEN,
    )
    git_dir = cfg.workspace_dir / ".git"
    git_dir.mkdir(parents=True, exist_ok=True)
    git_symlink = cfg.workspace_dir / "media" / "git_symlink"
    git_symlink.symlink_to(git_dir)

    # Seed valid input files so each tool reaches output_path validation
    (cfg.workspace_dir / "media" / "in1.mp4").write_bytes(b"fake-video-1")
    (cfg.workspace_dir / "media" / "in2.mp4").write_bytes(b"fake-video-2")
    (cfg.workspace_dir / "media" / "in.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nhi\n", encoding="utf-8")
    (cfg.workspace_dir / "media" / "in.mp3").write_bytes(b"fake-audio")

    reg = ToolRegistry()
    register_media_tools(reg, cfg)
    register_content_tools(reg, cfg)

    # Every file-writing tool in media_tools.py (6) and content_tools.py (4)
    tool_invocations = [
        ("create_demo_video", {"duration_seconds": 2, "title": "TEST"}),
        ("trim_video", {"input_path": "media/in1.mp4", "start_seconds": 0, "duration_seconds": 1}),
        ("reframe_shorts_9_16", {"input_path": "media/in1.mp4", "mode": "blur_bg"}),
        ("merge_videos", {"input_paths": ["media/in1.mp4", "media/in2.mp4"]}),
        ("burn_subtitles", {"input_path": "media/in1.mp4", "srt_path": "media/in.srt"}),
        ("mix_audio", {"video_path": "media/in1.mp4", "audio_path": "media/in.mp3"}),
        ("generate_voiceover", {"text": "Hello world"}),
        ("create_script_outline", {"topic": "Security"}),
        ("generate_srt_captions", {"lines": ["Line one"]}),
        ("create_thumbnail_card", {"title": "SECURITY"}),
    ]

    bad_targets = [
        ".git/pwned.out",
        ".GIT/hooks/pre-commit",
        "media/git_symlink/config",
    ]

    for tool_name, base_args in tool_invocations:
        for bad_out in bad_targets:
            args = {**base_args, "output_path": bad_out}
            res = await reg.execute(tool_name, args)
            assert res["ok"] is False, f"{tool_name} should refuse output_path={bad_out}"
            err = str(res.get("error", ""))
            assert "Access denied" in err and ".git" in err.lower(), (
                f"{tool_name} failed for unexpected reason on {bad_out}: {err}"
            )

    # Confirm nothing was written into .git
    assert list(git_dir.iterdir()) == []


