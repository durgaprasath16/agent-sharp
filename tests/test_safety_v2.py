"""Phase 5 tests for 3-tier Safety Gates, Dry-Run preview diffs, Auto-Rollback checkpoints, and Docker sandbox."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import pytest
from fastapi.testclient import TestClient

from app.agent import ForgePilotAgent
from app.checkpoints import CheckpointManager
from app.config import Settings
from app.llm.adapters import BaseLLMAdapter
from app.llm.router import TriCoreRouter
from app.llm.types import ChatMessage, LLMResponse, ToolCall, ToolDef
from app.main import create_app
from app.safety import PermissionLevel, SafetyGate, build_dry_run_preview, classify_tool_permission
from app.storage import Storage
from app.tools.dev_tools import build_docker_sandbox_cmd, register_dev_tools
from app.tools.registry import ToolRegistry


def test_permission_classification_and_three_tier_safety_gate():
    lvl_read, _ = classify_tool_permission("read_file", {"path": "a.py"})
    assert lvl_read == PermissionLevel.READ

    lvl_write, _ = classify_tool_permission("write_file", {"path": "a.py", "content": "x"})
    assert lvl_write == PermissionLevel.WRITE

    lvl_danger, reason_danger = classify_tool_permission("run_shell", {"command": "rm -rf /tmp/x"})
    assert lvl_danger == PermissionLevel.DANGEROUS
    assert "Always requires confirmation" in reason_danger

    assert classify_tool_permission("manage_tasks", {"action": "list"})[0] == PermissionLevel.READ
    assert classify_tool_permission("manage_tasks", {"action": "create"})[0] == PermissionLevel.WRITE
    assert classify_tool_permission("manage_tasks", {"action": "delete", "task_id": "t1"})[0] == PermissionLevel.DANGEROUS
    assert classify_tool_permission("mcp__db__drop_table", {"sql": "DROP TABLE x"})[0] == PermissionLevel.DANGEROUS

    gate = SafetyGate()
    # READ auto-allows without approval
    d_read = gate.evaluate("s1", "read_file", {"path": "a.py"})
    assert d_read.allowed is True
    assert d_read.requires_approval is False

    # WRITE asks once per session, then auto-allows in that session
    d_write_1 = gate.evaluate("s1", "write_file", {"path": "a.py", "content": "1"})
    assert d_write_1.allowed is False
    assert d_write_1.requires_approval is True

    d_write_2 = gate.evaluate("s1", "write_file", {"path": "a.py", "content": "1"}, approve_write=True)
    assert d_write_2.allowed is True
    assert gate.is_write_approved("s1") is True

    # Subsequent WRITE in same session auto-allows
    d_write_3 = gate.evaluate("s1", "write_file", {"path": "b.py", "content": "2"})
    assert d_write_3.allowed is True

    # Different session still requires WRITE approval
    assert gate.evaluate("s2", "write_file", {"path": "b.py", "content": "2"}).allowed is False

    # DANGEROUS always asks unless explicitly approved on that exact invocation
    d_dang_1 = gate.evaluate("s1", "run_shell", {"command": "echo hi"})
    assert d_dang_1.allowed is False
    assert d_dang_1.requires_approval is True
    assert gate.evaluate("s1", "run_shell", {"command": "echo hi"}, approve_dangerous=True).allowed is True
    # Must still ask on next dangerous call!
    assert gate.evaluate("s1", "run_shell", {"command": "echo hi"}).allowed is False


def test_dry_run_preview_generates_unified_diff_without_modifying_disk(tmp_path: Path):
    cfg = Settings(
        workspace_dir=tmp_path / "ws",
        db_path=tmp_path / "data" / "dry.db",
        access_token="tok-dry",
    )
    target = cfg.workspace_dir / "projects" / "app.py"
    target.write_text("print('old')\n", encoding="utf-8")

    preview = build_dry_run_preview(
        "write_file",
        {"path": "projects/app.py", "content": "print('new')\n"},
        cfg,
    )
    assert preview["ok"] is True
    assert preview["dry_run"] is True
    assert preview["action"] == "modify"
    assert "-print('old')" in preview["diff"]
    assert "+print('new')" in preview["diff"]
    # Disk untouched
    assert target.read_text(encoding="utf-8") == "print('old')\n"

    # Dry-run still enforces .git write refusal
    blocked = build_dry_run_preview(
        "write_file",
        {"path": ".git/config", "content": "bad"},
        cfg,
    )
    assert blocked["ok"] is False
    assert ".git" in blocked["error"]


def test_checkpoint_manager_and_rollback_restore_and_remove(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    existing = ws / "hello.txt"
    existing.write_text("v1", encoding="utf-8")
    new_file = ws / "created.txt"

    mgr = CheckpointManager(ws, tmp_path / "checkpoints")
    cp = mgr.create_checkpoint("sess_a", [existing, new_file], label="write_file")
    assert len(mgr.list_checkpoints("sess_a")) == 1
    assert cp["label"] == "write_file"

    # Simulate edits
    existing.write_text("v2-broken", encoding="utf-8")
    new_file.write_text("brand new", encoding="utf-8")

    rb = mgr.rollback_last("sess_a")
    assert rb["ok"] is True
    assert existing.read_text(encoding="utf-8") == "v1"
    assert not new_file.exists()

    # Second rollback with no remaining checkpoints fails cleanly
    rb2 = mgr.rollback_last("sess_a")
    assert rb2["ok"] is False


class WriteOnceStubAdapter(BaseLLMAdapter):
    provider_name = "anthropic"

    def __init__(self) -> None:
        self.step = 0

    def is_configured(self, settings: Settings) -> bool:
        return True

    async def generate(
        self,
        messages: List[ChatMessage],
        tools: List[ToolDef],
        settings: Settings,
        temperature: float = 0.3,
        model_override: Optional[str] = None,
    ) -> LLMResponse:
        self.step += 1
        if self.step == 1:
            return LLMResponse(
                provider="anthropic",
                model="claude-sonnet-5-6",
                tool_calls=[
                    ToolCall(
                        id="tc_w1",
                        name="write_file",
                        arguments={"path": "projects/demo.txt", "content": "UPDATED"},
                    )
                ],
            )
        return LLMResponse(provider="anthropic", model="claude-sonnet-5-6", content="Completed.")


@pytest.mark.asyncio
async def test_agent_dry_run_safety_gate_and_slash_rollback(tmp_path: Path):
    cfg = Settings(
        workspace_dir=tmp_path / "ws",
        db_path=tmp_path / "data" / "agent_safe.db",
        access_token="tok-safe",
    )
    target = cfg.workspace_dir / "projects" / "demo.txt"
    target.write_text("ORIGINAL", encoding="utf-8")

    storage = Storage(cfg.db_path)
    reg = ToolRegistry()
    register_dev_tools(reg, cfg)
    router = TriCoreRouter()
    router.adapters["anthropic"] = WriteOnceStubAdapter()

    agent = ForgePilotAgent(cfg, storage, reg, router)
    sess = storage.create_session("Safety Test")

    # 1. Dry-run previews diff without modifying file
    res_dry = await agent.run_once(
        sess["id"], "/dry-run update projects/demo.txt", mode="anthropic"
    )
    assert target.read_text(encoding="utf-8") == "ORIGINAL"
    assert any(ev.get("type") == "tool_result" and ev["result"].get("dry_run") for ev in res_dry["events"])

    # 2. Enforced safety gate blocks unapproved WRITE
    router.adapters["anthropic"] = WriteOnceStubAdapter()
    res_blocked = await agent.run_once(
        sess["id"], "update projects/demo.txt", mode="anthropic", enforce_permissions=True
    )
    assert target.read_text(encoding="utf-8") == "ORIGINAL"
    assert any(ev.get("type") == "approval_required" and ev["level"] == "WRITE" for ev in res_blocked["events"])

    # 3. Approved WRITE executes with auto-checkpoint, then /rollback restores ORIGINAL
    router.adapters["anthropic"] = WriteOnceStubAdapter()
    await agent.run_once(
        sess["id"],
        "update projects/demo.txt",
        mode="anthropic",
        enforce_permissions=True,
        approve_write=True,
    )
    assert target.read_text(encoding="utf-8") == "UPDATED"

    res_rb = await agent.run_once(sess["id"], "/rollback", mode="anthropic")
    assert target.read_text(encoding="utf-8") == "ORIGINAL"
    assert "Rolled back checkpoint" in res_rb["message"]["content"]


@pytest.mark.asyncio
async def test_docker_sandbox_cmd_and_missing_docker_refusal(tmp_path: Path, monkeypatch):
    cfg = Settings(
        workspace_dir=tmp_path / "ws",
        db_path=tmp_path / "data" / "docker.db",
        access_token="tok-docker",
        enable_shell=True,
        docker_sandbox=True,
        docker_image="python:3.12-slim",
    )
    argv = build_docker_sandbox_cmd("echo safe", cfg.workspace_dir, cfg.docker_image)
    assert argv[:4] == ["docker", "run", "--rm", "--network=none"]
    assert "--read-only" in argv
    assert f"{cfg.workspace_dir}:/workspace:rw" in argv
    assert "python:3.12-slim" in argv

    # If docker binary is unavailable, run_shell refuses cleanly rather than falling back to host shell
    monkeypatch.setattr("app.tools.dev_tools.shutil.which", lambda _name: None)
    reg = ToolRegistry()
    register_dev_tools(reg, cfg)
    res = await reg.execute("run_shell", {"command": "echo hi"})
    assert res["ok"] is False
    assert "Docker" in res["error"]


def test_checkpoints_and_rollback_api_endpoints(tmp_path: Path):
    cfg = Settings(
        workspace_dir=tmp_path / "ws",
        db_path=tmp_path / "data" / "cp_api.db",
        access_token="tok-cp-api",
    )
    app = create_app(cfg)
    client = TestClient(app, base_url="http://127.0.0.1:8000")
    headers = {"Authorization": "Bearer tok-cp-api"}

    f = cfg.workspace_dir / "projects" / "note.txt"
    f.write_text("before", encoding="utf-8")
    app.state.checkpoints.create_checkpoint("sess_api", [f], label="manual")
    f.write_text("after", encoding="utf-8")

    cps = client.get("/api/sessions/sess_api/checkpoints", headers=headers)
    assert cps.status_code == 200
    assert len(cps.json()["checkpoints"]) == 1

    rb = client.post("/api/sessions/sess_api/rollback", headers=headers)
    assert rb.status_code == 200
    assert rb.json()["ok"] is True
    assert f.read_text(encoding="utf-8") == "before"
