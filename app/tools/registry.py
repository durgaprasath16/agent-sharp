"""ToolRegistry managing tool schemas, skill filtering, and safe async execution."""

from __future__ import annotations

import inspect
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List, Optional

from app.llm.types import ToolDef


ToolHandler = Callable[..., Awaitable[Dict[str, Any]] | Dict[str, Any]]


@dataclass
class RegisteredTool:
    definition: ToolDef
    handler: ToolHandler


class ToolRegistry:
    """Central registry for all ForgePilot tools with safe invocation & telemetry."""

    def __init__(self) -> None:
        self._tools: Dict[str, RegisteredTool] = {}

    def register(
        self,
        name: str,
        description: str,
        category: str,
        parameters: Dict[str, Any],
        handler: ToolHandler,
    ) -> None:
        self._tools[name] = RegisteredTool(
            definition=ToolDef(
                name=name,
                description=description,
                category=category,
                parameters=parameters,
            ),
            handler=handler,
        )

    def get_definitions(self, categories: Optional[List[str]] = None) -> List[ToolDef]:
        if not categories:
            return [rt.definition for rt in self._tools.values()]
        allowed = set(categories)
        return [
            rt.definition
            for rt in self._tools.values()
            if rt.definition.category in allowed
        ]

    def list_tools_metadata(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": rt.definition.name,
                "description": rt.definition.description,
                "category": rt.definition.category,
                "parameters": rt.definition.parameters,
            }
            for rt in self._tools.values()
        ]

    async def execute(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        if name not in self._tools:
            return {
                "ok": False,
                "error": f"Unknown tool '{name}'.",
                "duration_ms": 0,
            }

        rt = self._tools[name]
        try:
            res = rt.handler(**(arguments or {}))
            if inspect.isawaitable(res):
                res = await res
            if not isinstance(res, dict):
                res = {"ok": True, "result": res}
            res.setdefault("ok", True)
            res["duration_ms"] = int((time.perf_counter() - t0) * 1000)
            return res
        except TypeError as exc:
            return {
                "ok": False,
                "error": f"Invalid arguments for '{name}': {exc}",
                "duration_ms": int((time.perf_counter() - t0) * 1000),
            }
        except Exception as exc:
            return {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "duration_ms": int((time.perf_counter() - t0) * 1000),
            }
