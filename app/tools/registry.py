"""Self-discovering ToolRegistry managing tool schemas, permissions, skill filtering, and safe async execution."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import pkgutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional

from app.llm.types import ToolDef


ToolHandler = Callable[..., Awaitable[Dict[str, Any]] | Dict[str, Any]]


@dataclass
class RegisteredTool:
    definition: ToolDef
    handler: ToolHandler


class ToolRegistry:
    """Central self-discovering registry for all AGENT # tools with permission tags & telemetry."""

    def __init__(self) -> None:
        self._tools: Dict[str, RegisteredTool] = {}
        self.discovered_modules: List[str] = []

    def register(
        self,
        name: str,
        description: str,
        category: str,
        parameters: Dict[str, Any],
        handler: ToolHandler,
        permission: Optional[str] = None,
    ) -> None:
        if permission is None:
            from app.safety import classify_tool_permission

            resolved_perm = classify_tool_permission(name, {})[0].value
        else:
            resolved_perm = permission.upper()
        self._tools[name] = RegisteredTool(
            definition=ToolDef(
                name=name,
                description=description,
                category=category,
                parameters=parameters,
                permission=resolved_perm,
            ),
            handler=handler,
        )

    def get_tool(self, name: str) -> Optional[RegisteredTool]:
        return self._tools.get(name)

    def get_definitions(self, categories: Optional[List[str]] = None) -> List[ToolDef]:
        if not categories:
            return [rt.definition for rt in self._tools.values()]
        allowed = set(categories) | {"mcp"}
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
                "permission": rt.definition.permission,
                "parameters": rt.definition.parameters,
            }
            for rt in self._tools.values()
        ]

    def _invoke_register_fn(
        self, fn: Callable[..., Any], settings: Any, storage: Any
    ) -> None:
        """Call a module's register_* entrypoint injecting only the parameters it accepts."""
        sig = inspect.signature(fn)
        kwargs: Dict[str, Any] = {}
        for pname in sig.parameters:
            if pname == "registry":
                kwargs[pname] = self
            elif pname == "settings":
                kwargs[pname] = settings
            elif pname == "storage":
                kwargs[pname] = storage
        fn(**kwargs)

    def discover_and_register(
        self,
        settings: Any,
        storage: Any,
        package_name: str = "app.tools",
        extra_dir: Optional[Path] = None,
    ) -> List[str]:
        """Auto-discover and register all tool modules in app/tools/ (and optional extra_dir).

        Any Python module exposing a `register_*_tools` or `register_tools` or `register`
        function is loaded and registered automatically.
        """
        loaded: List[str] = []

        # 1. Discover modules inside the built-in package (app.tools)
        if package_name:
            pkg = importlib.import_module(package_name)
            pkg_paths = list(getattr(pkg, "__path__", []))
            for mod_info in sorted(pkgutil.iter_modules(pkg_paths), key=lambda m: m.name):
                if mod_info.name.startswith("_") or mod_info.name == "registry":
                    continue
                full_name = f"{package_name}.{mod_info.name}"
                mod = importlib.import_module(full_name)
                if self._register_from_module(mod, settings, storage):
                    loaded.append(full_name)

        # 2. Discover drop-in Python tool modules in an arbitrary directory (great for plugins & tests)
        if extra_dir and extra_dir.exists() and extra_dir.is_dir():
            for py_file in sorted(extra_dir.glob("*.py")):
                if py_file.name.startswith("_") or py_file.stem == "registry":
                    continue
                mod_name = f"agentsharp_discovered_{py_file.stem}_{abs(hash(str(py_file))) % 100000}"
                spec = importlib.util.spec_from_file_location(mod_name, str(py_file))
                if spec and spec.loader:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    if self._register_from_module(mod, settings, storage):
                        loaded.append(py_file.name)

        self.discovered_modules = loaded
        return loaded

    def _register_from_module(self, mod: Any, settings: Any, storage: Any) -> bool:
        found = False
        for attr_name in dir(mod):
            if attr_name in ("register_tools", "register") or (
                attr_name.startswith("register_") and attr_name.endswith("_tools")
            ):
                fn = getattr(mod, attr_name)
                if callable(fn) and getattr(fn, "__module__", None) == mod.__name__:
                    self._invoke_register_fn(fn, settings, storage)
                    found = True
        return found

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
