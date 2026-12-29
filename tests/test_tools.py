"""Integration tests for ForgePilot dev, media (FFmpeg), content, and workflow tools."""

from __future__ import annotations

from pathlib import Path
import pytest

from app.config import Settings
from app.storage import Storage
from app.tools.content_tools import register_content_tools
from app.tools.dev_tools import register_dev_tools
from app.tools.media_tools import register_media_tools
from app.tools.registry import ToolRegistry
from app.tools.workflow_tools import register_workflow_tools


@pytest.fixture()
def tool_env(tmp_path: Path):
    cfg = Settings(workspace_dir=tmp_path / "ws", db_path=tmp_path / "data" / "test.db")
    storage = Storage(cfg.db_path)
    registry = ToolRegistry()
    register_dev_tools(registry, cfg)
    register_media_tools(registry, cfg)
    register_content_tools(registry, cfg)
    register_workflow_tools(registry, storage, cfg)
    return cfg, storage, registry


@pytest.mark.asyncio
async def test_dev_tools_and_workspace_sandbox(tool_env):
    cfg, _, reg = tool_env

    w = await reg.execute("write_file", {"path": "projects/hello.py", "content": "def greet():\n    return 'hi'\n"})
    assert w["ok"] is True

    r = await reg.execute("read_file", {"path": "projects/hello.py"})
    assert r["ok"] is True
    assert "def greet()" in r["content"]

    s = await reg.execute("search_code", {"query": "greet"})
    assert s["ok"] is True
    assert s["match_count"] == 1

    # Path traversal must be rejected
    escape = await reg.execute("read_file", {"path": "../../etc/passwd"})
    assert escape["ok"] is False
    assert "Access denied" in escape["error"]

    # run_shell is disabled by default (not even registered)
    disabled = await reg.execute("run_shell", {"command": "echo hi"})
    assert disabled["ok"] is False

    # When explicitly opted in, dangerous shell commands are still blocked
    opt_in_cfg = Settings(workspace_dir=cfg.workspace_dir, db_path=cfg.db_path, enable_shell=True)
    opt_in_reg = ToolRegistry()
    register_dev_tools(opt_in_reg, opt_in_cfg)
    blocked = await opt_in_reg.execute("run_shell", {"command": "sudo ls"})
    assert blocked["ok"] is False
    assert "guardrails" in blocked["error"]


@pytest.mark.asyncio
async def test_media_and_content_pipeline_real_ffmpeg(tool_env):
    cfg, _, reg = tool_env

    demo = await reg.execute(
        "create_demo_video",
        {"output_path": "media/test_raw.mp4", "duration_seconds": 3, "title": "TEST CLIP"},
    )
    assert demo["ok"] is True
    assert (cfg.workspace_dir / "media/test_raw.mp4").exists()

    probe = await reg.execute("probe_media", {"input_path": "media/test_raw.mp4"})
    assert probe["ok"] is True
    assert probe["video"]["width"] == 1280
    assert probe["video"]["height"] == 720

    shorts = await reg.execute(
        "reframe_shorts_9_16",
        {"input_path": "media/test_raw.mp4", "output_path": "media/test_9_16.mp4", "mode": "blur_bg"},
    )
    assert shorts["ok"] is True
    probe_916 = await reg.execute("probe_media", {"input_path": "media/test_9_16.mp4"})
    assert probe_916["video"]["width"] == 1080
    assert probe_916["video"]["height"] == 1920

    srt = await reg.execute(
        "generate_srt_captions",
        {"lines": ["Line one", "Line two"], "output_path": "media/test.srt", "seconds_per_line": 1.5},
    )
    assert srt["ok"] is True

    burned = await reg.execute(
        "burn_subtitles",
        {"input_path": "media/test_raw.mp4", "srt_path": "media/test.srt", "output_path": "media/captioned.mp4"},
    )
    assert burned["ok"] is True
    assert (cfg.workspace_dir / "media/captioned.mp4").exists()

    thumb = await reg.execute(
        "create_thumbnail_card",
        {"title": "FORGEPILOT TEST", "output_path": "media/thumb.png"},
    )
    assert thumb["ok"] is True
    assert (cfg.workspace_dir / "media/thumb.png").exists()


@pytest.mark.asyncio
async def test_workflow_tasks_and_memory(tool_env):
    _, _, reg = tool_env

    mem = await reg.execute("save_memory", {"key": "fps", "value": "Always render 30fps", "category": "editing"})
    assert mem["ok"] is True
    recalled = await reg.execute("recall_memory", {"query": "30fps"})
    assert recalled["count"] == 1

    created = await reg.execute("manage_tasks", {"action": "create", "title": "Ship agent", "category": "dev"})
    assert created["ok"] is True
    tid = created["task"]["id"]

    done = await reg.execute("manage_tasks", {"action": "complete", "task_id": tid})
    assert done["ok"] is True
    assert done["task"]["status"] == "done"

    wf = await reg.execute(
        "save_workflow",
        {
            "name": "Quick Script + Thumb",
            "description": "Draft script and create thumbnail",
            "steps": [
                {"tool": "create_script_outline", "arguments": {"topic": "AI Agents", "output_path": "scripts/wf.md"}},
                {"tool": "create_thumbnail_card", "arguments": {"title": "AI AGENTS", "output_path": "media/wf_thumb.png"}},
            ],
        },
    )
    assert wf["ok"] is True

    run = await reg.execute("run_workflow", {"workflow_id_or_name": "Quick Script + Thumb"})
    assert run["ok"] is True
    assert run["steps_executed"] == 2
