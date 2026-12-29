"""Phase 5 tests for MCP Client (stdio & HTTP), Plan Mode (/plan & /approve), Self-Discovering ToolRegistry, and CLI."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import httpx
import pytest
from fastapi.testclient import TestClient

import cli
from app.agent import ForgePilotAgent
from app.config import Settings
from app.llm.router import TriCoreRouter
from app.main import create_app
from app.mcp_client import MCPManager, MCPServerClient
from app.planner import build_execution_plan, parse_plan_command, should_auto_plan
from app.storage import Storage
from app.tools.registry import ToolRegistry


MOCK_STDIO_MCP_SCRIPT = """
import json, sys

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    rid = req.get("id")
    method = req.get("method")
    if method == "initialize":
        resp = {"jsonrpc": "2.0", "id": rid, "result": {"protocolVersion": "2024-11-05", "capabilities": {}}}
    elif method == "tools/list":
        resp = {
            "jsonrpc": "2.0",
            "id": rid,
            "result": {
                "tools": [
                    {
                        "name": "ping_repo",
                        "description": "Ping a repository via mock MCP server",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"repo": {"type": "string"}},
                            "required": ["repo"],
                        },
                    }
                ]
            },
        }
    elif method == "tools/call":
        args = req.get("params", {}).get("arguments", {})
        resp = {
            "jsonrpc": "2.0",
            "id": rid,
            "result": {
                "isError": False,
                "content": [{"type": "text", "text": f"pong:{args.get('repo', '')}"}],
            },
        }
    else:
        resp = {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "Method not found"}}
    sys.stdout.write(json.dumps(resp) + "\\n")
    sys.stdout.flush()
"""


@pytest.mark.asyncio
async def test_mcp_stdio_client_discovers_and_executes_tools_in_registry(tmp_path: Path):
    server_script = tmp_path / "mock_mcp.py"
    server_script.write_text(MOCK_STDIO_MCP_SCRIPT, encoding="utf-8")

    manager = MCPManager(
        {
            "github_mock": {
                "transport": "stdio",
                "command": sys.executable,
                "args": [str(server_script)],
                "permission": "READ",
            }
        }
    )
    registry = ToolRegistry()
    summary = await manager.connect_and_register(registry)

    assert summary["servers_configured"] == 1
    assert summary["tools_registered"] == 1
    assert "mcp__github_mock__ping_repo" in summary["discovered"]["github_mock"]

    # Registered tool is included for every skill category automatically
    defs = registry.get_definitions(["dev"])
    assert any(d.name == "mcp__github_mock__ping_repo" for d in defs)

    exec_res = await registry.execute("mcp__github_mock__ping_repo", {"repo": "durgaprasath16/agent-sharp"})
    assert exec_res["ok"] is True
    assert exec_res["summary"] == "pong:durgaprasath16/agent-sharp"


@pytest.mark.asyncio
async def test_mcp_http_client_json_rpc(monkeypatch):
    def fake_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body["method"] == "tools/list":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": body["id"],
                    "result": {
                        "tools": [
                            {"name": "query_db", "description": "Query database", "inputSchema": {"type": "object"}}
                        ]
                    },
                },
            )
        return httpx.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": body["id"],
                "result": {"content": [{"type": "text", "text": "rows=42"}]},
            },
        )

    transport = httpx.MockTransport(fake_handler)
    orig_async_client = httpx.AsyncClient

    def patched_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = transport
        return orig_async_client(*args, **kwargs)

    monkeypatch.setattr("app.mcp_client.httpx.AsyncClient", patched_client)

    client = MCPServerClient("postgres", {"transport": "http", "url": "http://mcp.local/rpc"})
    tools = await client.list_tools()
    assert len(tools) == 1
    assert tools[0].name == "query_db"

    res = await client.call_tool("query_db", {"sql": "SELECT 1"})
    assert res["ok"] is True
    assert res["summary"] == "rows=42"


@pytest.mark.asyncio
async def test_plan_mode_and_approve_flow(tmp_path: Path):
    is_cmd, task = parse_plan_command("/plan Refactor projects/app.py and add tests")
    assert is_cmd is True
    assert "projects/app.py" in task
    assert should_auto_plan(
        "Please refactor the entire authentication architecture across multiple files and migrate our database schema cleanly"
    ) is True
    assert should_auto_plan("List files") is False

    cfg = Settings(
        workspace_dir=tmp_path / "ws",
        db_path=tmp_path / "data" / "plan.db",
        access_token="tok-plan",
    )
    (cfg.workspace_dir / "projects" / "app.py").write_text("print('hi')\n", encoding="utf-8")

    storage = Storage(cfg.db_path)
    reg = ToolRegistry()
    reg.discover_and_register(cfg, storage)

    plan = build_execution_plan("Refactor projects/app.py", cfg.workspace_dir, reg.get_definitions())
    assert "projects/app.py" in plan["candidate_files"]
    assert "Plan Mode" in plan["markdown"]

    agent = ForgePilotAgent(cfg, storage, reg, TriCoreRouter())
    sess = storage.create_session("Plan Test")

    # 1. /plan emits plan event and waits for approval
    r_plan = await agent.run_once(sess["id"], "/plan list workspace files in projects/app.py", mode="local")
    assert any(ev.get("type") == "plan" for ev in r_plan["events"])
    assert "/approve" in r_plan["message"]["content"]

    # 2. /approve executes the queued plan and approves session writes
    r_exec = await agent.run_once(sess["id"], "/approve", mode="local")
    assert agent.safety_gate.is_write_approved(sess["id"]) is True
    assert r_exec["message"]["content"]


def test_self_discovering_tool_registry_auto_registers_builtin_and_dropin_tools(tmp_path: Path):
    cfg = Settings(
        workspace_dir=tmp_path / "ws",
        db_path=tmp_path / "data" / "disc.db",
        access_token="tok-disc",
    )
    storage = Storage(cfg.db_path)

    plugin_dir = tmp_path / "custom_tools"
    plugin_dir.mkdir()
    (plugin_dir / "hello_plugin_tools.py").write_text(
        """
def register_hello_plugin_tools(registry):
    def greet(name: str = "world"):
        return {"ok": True, "summary": f"Hello {name}!"}
    registry.register(
        name="hello_plugin",
        description="Drop-in auto-discovered greeting tool",
        category="dev",
        parameters={"type": "object", "properties": {"name": {"type": "string"}}},
        handler=greet,
        permission="READ",
    )
""",
        encoding="utf-8",
    )

    reg = ToolRegistry()
    loaded = reg.discover_and_register(cfg, storage, package_name="app.tools", extra_dir=plugin_dir)

    assert "app.tools.dev_tools" in loaded
    assert "app.tools.media_tools" in loaded
    assert "app.tools.content_tools" in loaded
    assert "app.tools.workflow_tools" in loaded
    assert "hello_plugin_tools.py" in loaded
    assert reg.get_tool("hello_plugin") is not None
    assert len(reg.list_tools_metadata()) >= 20


def test_mcp_api_endpoints_and_cli_arg_parsing(tmp_path: Path):
    cfg = Settings(
        workspace_dir=tmp_path / "ws",
        db_path=tmp_path / "data" / "mcp_api.db",
        access_token="tok-mcp-api",
    )
    app = create_app(cfg)
    client = TestClient(app, base_url="http://127.0.0.1:8000")
    headers = {"Authorization": "Bearer tok-mcp-api"}

    res_status = client.get("/api/mcp/servers", headers=headers)
    assert res_status.status_code == 200
    assert "servers" in res_status.json()

    res_connect = client.post("/api/mcp/connect", headers=headers)
    assert res_connect.status_code == 200
    assert res_connect.json()["servers_configured"] == 0

    parsed = cli.parse_args(["--mode", "local", "--dry-run", "--one-shot", "/memory"])
    assert parsed.mode == "local"
    assert parsed.dry_run is True
    assert parsed.one_shot == "/memory"
