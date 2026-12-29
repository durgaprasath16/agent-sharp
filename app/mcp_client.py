"""Model Context Protocol (MCP) JSON-RPC 2.0 client supporting stdio and HTTP MCP servers."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import httpx

from app.tools.dev_tools import build_sanitized_subprocess_env
from app.tools.registry import ToolRegistry


@dataclass
class MCPToolSpec:
    server: str
    name: str
    description: str
    input_schema: Dict[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})


class MCPServerClient:
    """Connects to a single MCP server over stdio (JSON-RPC lines) or HTTP JSON-RPC."""

    def __init__(self, name: str, config: Dict[str, Any]) -> None:
        self.name = name
        self.config = config
        self.transport = str(config.get("transport", "stdio" if config.get("command") else "http")).lower()
        self._req_id = 0

    def _next_id(self) -> int:
        self._req_id += 1
        return self._req_id

    def _build_stdio_env(self) -> Dict[str, str]:
        env = build_sanitized_subprocess_env()
        # Allow explicitly passing specific env vars listed in config["pass_env"]
        for var in self.config.get("pass_env", []) or []:
            if isinstance(var, str) and var in os.environ:
                env[var] = os.environ[var]
        return env

    def _stdio_rpc_sync(self, method: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        cmd = self.config.get("command")
        if not cmd:
            raise RuntimeError(f"MCP server '{self.name}' missing 'command'.")
        args = [str(a) for a in (self.config.get("args") or [])]
        argv = [str(cmd), *args] if isinstance(cmd, str) else [str(x) for x in cmd]

        init_req = {
            "jsonrpc": "2.0",
            "id": self._next_id(),
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "agent-sharp", "version": "2.0.0"},
            },
        }
        call_id = self._next_id()
        call_req = {
            "jsonrpc": "2.0",
            "id": call_id,
            "method": method,
            "params": params or {},
        }
        stdin_payload = json.dumps(init_req) + "\n" + json.dumps(call_req) + "\n"

        proc = subprocess.run(
            argv,
            input=stdin_payload,
            env=self._build_stdio_env(),
            capture_output=True,
            text=True,
            timeout=int(self.config.get("timeout_seconds", 20)),
        )
        if proc.returncode != 0 and not proc.stdout.strip():
            raise RuntimeError(f"MCP stdio server '{self.name}' failed: {proc.stderr[:300]}")

        for raw_line in proc.stdout.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(msg, dict) and msg.get("id") == call_id:
                if "error" in msg and msg["error"]:
                    raise RuntimeError(f"MCP error: {msg['error']}")
                return msg.get("result", {})

        raise RuntimeError(f"MCP server '{self.name}' returned no matching response for '{method}'.")

    async def _http_rpc(self, method: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        url = str(self.config.get("url", "")).strip()
        if not url:
            raise RuntimeError(f"MCP HTTP server '{self.name}' missing 'url'.")
        headers: Dict[str, str] = {"Content-Type": "application/json", "Accept": "application/json"}
        token_env = self.config.get("auth_token_env")
        if isinstance(token_env, str) and token_env.strip() and os.environ.get(token_env.strip()):
            headers["Authorization"] = f"Bearer {os.environ[token_env.strip()]}"

        payload = {
            "jsonrpc": "2.0",
            "id": self._next_id(),
            "method": method,
            "params": params or {},
        }
        async with httpx.AsyncClient(timeout=float(self.config.get("timeout_seconds", 20))) as client:
            resp = await client.post(url, headers=headers, json=payload)
        if resp.status_code != 200:
            raise RuntimeError(f"MCP HTTP server '{self.name}' returned HTTP {resp.status_code}")
        data = resp.json()
        if "error" in data and data["error"]:
            raise RuntimeError(f"MCP error: {data['error']}")
        return data.get("result", {})

    async def rpc(self, method: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if self.transport == "http":
            return await self._http_rpc(method, params)
        return await asyncio.to_thread(self._stdio_rpc_sync, method, params)

    async def list_tools(self) -> List[MCPToolSpec]:
        result = await self.rpc("tools/list", {})
        tools: List[MCPToolSpec] = []
        for item in result.get("tools", []) or []:
            if not isinstance(item, dict) or not item.get("name"):
                continue
            schema = item.get("inputSchema") or item.get("parameters") or {"type": "object", "properties": {}}
            tools.append(
                MCPToolSpec(
                    server=self.name,
                    name=str(item["name"]),
                    description=str(item.get("description", f"MCP tool {item['name']} from {self.name}")),
                    input_schema=schema if isinstance(schema, dict) else {"type": "object", "properties": {}},
                )
            )
        return tools

    async def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        result = await self.rpc("tools/call", {"name": tool_name, "arguments": arguments or {}})
        content = result.get("content", [])
        text_parts: List[str] = []
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("text"):
                    text_parts.append(str(block["text"]))
        is_error = bool(result.get("isError", False))
        joined = "\n".join(text_parts).strip()
        return {
            "ok": not is_error,
            "server": self.name,
            "tool": tool_name,
            "result": result,
            "summary": joined or json.dumps(result)[:500],
        }


class MCPManager:
    """Manages configured MCP servers and registers their discovered tools into ToolRegistry."""

    def __init__(self, servers_config: Optional[Dict[str, Dict[str, Any]]] = None) -> None:
        self.servers_config: Dict[str, Dict[str, Any]] = dict(servers_config or {})
        self.clients: Dict[str, MCPServerClient] = {}
        self.discovered_tools: Dict[str, List[str]] = {}
        self.errors: Dict[str, str] = {}

    async def connect_and_register(self, registry: ToolRegistry) -> Dict[str, Any]:
        """Connect to every enabled MCP server and register discovered tools dynamically."""
        registered_total = 0
        for name, cfg in self.servers_config.items():
            if not isinstance(cfg, dict) or cfg.get("enabled") is False:
                continue
            client = MCPServerClient(name, cfg)
            self.clients[name] = client
            try:
                specs = await client.list_tools()
                names_for_server: List[str] = []
                for spec in specs:
                    reg_name = f"mcp__{name}__{spec.name}"

                    async def _handler(
                        _client: MCPServerClient = client,
                        _tool_name: str = spec.name,
                        **kwargs: Any,
                    ) -> Dict[str, Any]:
                        return await _client.call_tool(_tool_name, kwargs)

                    registry.register(
                        name=reg_name,
                        description=f"[MCP:{name}] {spec.description}",
                        category="mcp",
                        parameters=spec.input_schema,
                        handler=_handler,
                        permission=str(cfg.get("permission", "WRITE")).upper(),
                    )
                    names_for_server.append(reg_name)
                    registered_total += 1
                self.discovered_tools[name] = names_for_server
            except Exception as exc:
                self.errors[name] = str(exc)

        return {
            "servers_configured": len(self.servers_config),
            "tools_registered": registered_total,
            "discovered": self.discovered_tools,
            "errors": self.errors,
        }

    def status(self) -> Dict[str, Any]:
        return {
            "servers": list(self.servers_config.keys()),
            "discovered_tools": self.discovered_tools,
            "errors": self.errors,
        }
