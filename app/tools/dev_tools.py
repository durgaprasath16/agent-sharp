"""Developer workflow tools: files, code search, opt-in shell commands, and git."""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List

from app.config import Settings
from app.tools.registry import ToolRegistry


BLOCKED_SHELL_PATTERNS = [
    r"\brm\s+-rf\s+/\b",
    r"\bsudo\b",
    r"\bmkfs\b",
    r"\bdd\s+if=",
    r"\bshutdown\b",
    r"\breboot\b",
    r":\(\)\s*\{\s*:\|:\s*&\s*\};:",
]

SAFE_SUBPROCESS_ENV_KEYS = {
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "TERM",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TMPDIR",
    "TEMP",
    "TMP",
    "VIRTUAL_ENV",
    "PYTHONPATH",
}

SENSITIVE_ENV_MARKERS = (
    "KEY",
    "TOKEN",
    "SECRET",
    "PASSWORD",
    "PASS",
    "CREDENTIAL",
    "AUTH",
    "COOKIE",
)


def build_sanitized_subprocess_env() -> Dict[str, str]:
    """Return a minimal subprocess environment with all API keys and secrets removed."""
    clean: Dict[str, str] = {}
    for k, v in os.environ.items():
        upper = k.upper()
        if any(marker in upper for marker in SENSITIVE_ENV_MARKERS):
            continue
        if k in SAFE_SUBPROCESS_ENV_KEYS:
            clean[k] = v
    clean.setdefault("PATH", "/usr/local/bin:/usr/bin:/bin")
    return clean


def build_docker_sandbox_cmd(cmd_str: str, workspace_dir: Path, image: str = "python:3.12-slim") -> List[str]:
    """Build hardened Docker container command with network disabled, resource caps, and read-only rootfs."""
    return [
        "docker",
        "run",
        "--rm",
        "--network=none",
        "--cpus=1",
        "--memory=512m",
        "--pids-limit=64",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=64m",
        "-v",
        f"{workspace_dir.resolve()}:/workspace:rw",
        "-w",
        "/workspace",
        image,
        "bash",
        "--noprofile",
        "--norc",
        "-c",
        cmd_str,
    ]


def register_dev_tools(registry: ToolRegistry, settings: Settings) -> None:
    def _rel(p: Path) -> str:
        try:
            return str(p.relative_to(settings.workspace_dir))
        except ValueError:
            return str(p)

    def list_files(path: str = ".", max_depth: int = 3) -> Dict[str, Any]:
        target = settings.resolve_workspace_path(path)
        if not target.exists():
            return {"ok": False, "error": f"Directory not found: {path}"}
        if target.is_file():
            return {
                "ok": True,
                "files": [{"path": _rel(target), "size_bytes": target.stat().st_size, "type": "file"}],
                "summary": f"1 file at {_rel(target)}",
            }

        items: List[Dict[str, Any]] = []
        base_depth = len(target.parts)
        for root, dirs, files in os.walk(target):
            dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in ("__pycache__", "node_modules", ".venv"))
            cur = Path(root)
            depth = len(cur.parts) - base_depth
            if depth > max_depth:
                dirs[:] = []
                continue
            for d in dirs:
                items.append({"path": _rel(cur / d) + "/", "type": "dir", "size_bytes": 0})
            for f in sorted(files):
                fp = cur / f
                items.append({"path": _rel(fp), "type": "file", "size_bytes": fp.stat().st_size})
                if len(items) >= 200:
                    break
            if len(items) >= 200:
                break

        return {
            "ok": True,
            "root": _rel(target),
            "count": len(items),
            "files": items,
            "summary": f"Listed {len(items)} items inside workspace/{_rel(target)}",
        }

    def read_file(path: str, start_line: int = 1, end_line: int = 200) -> Dict[str, Any]:
        target = settings.resolve_workspace_path(path)
        if not target.exists() or not target.is_file():
            return {"ok": False, "error": f"File not found: {path}"}
        text = target.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        s = max(1, start_line)
        e = min(len(lines), max(s, end_line))
        snippet = "\n".join(f"{i}: {lines[i - 1]}" for i in range(s, e + 1))
        return {
            "ok": True,
            "path": _rel(target),
            "total_lines": len(lines),
            "range": f"{s}-{e}",
            "content": snippet[:16000],
            "summary": f"Read lines {s}-{e} of {_rel(target)} ({len(lines)} total lines).",
        }

    def write_file(path: str, content: str, append: bool = False) -> Dict[str, Any]:
        target = settings.resolve_write_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if append else "w"
        with target.open(mode, encoding="utf-8") as fh:
            fh.write(content)
        rel_path = _rel(target)
        return {
            "ok": True,
            "output_path": rel_path,
            "output_url": f"/api/files/raw?path={rel_path}",
            "bytes_written": len(content.encode("utf-8")),
            "summary": f"{'Appended to' if append else 'Wrote'} {rel_path} ({len(content)} chars).",
        }

    def search_code(query: str, path: str = ".") -> Dict[str, Any]:
        if not query.strip():
            return {"ok": False, "error": "Search query cannot be empty."}
        target = settings.resolve_workspace_path(path)
        matches: List[Dict[str, Any]] = []
        pattern = re.compile(re.escape(query), re.IGNORECASE)

        for root, dirs, files in os.walk(target):
            dirs[:] = [d for d in dirs if not d.startswith(".") and d not in ("__pycache__", "node_modules", ".venv")]
            for fname in files:
                fp = Path(root) / fname
                if fp.suffix.lower() in (".mp4", ".mov", ".png", ".jpg", ".mp3", ".wav", ".db", ".pyc"):
                    continue
                try:
                    for idx, line in enumerate(fp.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                        if pattern.search(line):
                            matches.append({"file": _rel(fp), "line": idx, "text": line.strip()[:200]})
                            if len(matches) >= 60:
                                break
                except OSError:
                    continue
                if len(matches) >= 60:
                    break

        return {
            "ok": True,
            "query": query,
            "match_count": len(matches),
            "matches": matches,
            "summary": f"Found {len(matches)} matches for '{query}' in workspace/{_rel(target)}.",
        }

    async def run_shell(command: str, timeout_seconds: int = 20) -> Dict[str, Any]:
        if not settings.enable_shell:
            return {
                "ok": False,
                "error": "Shell execution is disabled by default. Set FORGEPILOT_ENABLE_SHELL=true to opt in.",
            }

        cmd = command.strip()
        if not cmd:
            return {"ok": False, "error": "Command cannot be empty."}
        for pat in BLOCKED_SHELL_PATTERNS:
            if re.search(pat, cmd, re.IGNORECASE):
                return {"ok": False, "error": "Command blocked by AGENT # safety guardrails."}

        timeout = max(1, min(timeout_seconds, 60))
        safe_env = build_sanitized_subprocess_env()
        use_docker = bool(settings.docker_sandbox)

        if use_docker:
            if not shutil.which("docker"):
                return {
                    "ok": False,
                    "error": "Docker sandbox mode is enabled (FORGEPILOT_DOCKER_SANDBOX=true) but 'docker' binary was not found.",
                }
            argv = build_docker_sandbox_cmd(cmd, settings.workspace_dir, settings.docker_image)
        else:
            argv = ["bash", "--noprofile", "--norc", "-c", cmd]

        def _exec() -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                argv,
                cwd=str(settings.workspace_dir),
                env=safe_env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )

        try:
            proc = await asyncio.to_thread(_exec)
            stdout = (proc.stdout or "")[:8000]
            stderr = (proc.stderr or "")[:4000]
            return {
                "ok": proc.returncode == 0,
                "exit_code": proc.returncode,
                "sandboxed_docker": use_docker,
                "stdout": stdout,
                "stderr": stderr,
                "summary": f"Command exited with code {proc.returncode}"
                + (" (docker sandbox)" if use_docker else "")
                + f": `{cmd}`",
            }
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": f"Command timed out after {timeout}s."}

    SAFE_GIT_CONFIG_EXACT_KEYS = {
        "core.repositoryformatversion",
        "core.filemode",
        "core.bare",
        "core.logallrefupdates",
        "core.ignorecase",
        "core.precomposeunicode",
        "core.autocrlf",
        "core.symlinks",
        "init.defaultbranch",
        "user.name",
        "user.email",
        "pull.rebase",
        "push.default",
        "push.autosetupremote",
    }

    def _is_safe_git_config_entry(key: str, value: str) -> bool:
        lk = key.strip().lower()
        if lk in SAFE_GIT_CONFIG_EXACT_KEYS:
            return True
        if re.fullmatch(r"branch\.[^.]+\.(remote|merge)", lk):
            return True
        if re.fullmatch(r"remote\.[^.]+\.fetch", lk):
            return True
        if re.fullmatch(r"remote\.[^.]+\.url", lk):
            return not value.strip().lower().startswith("ext::")
        return False

    async def git_status_diff(include_diff: bool = False) -> Dict[str, Any]:
        ws = settings.workspace_dir.resolve()
        git_dir = ws / ".git"
        if not os.path.lexists(git_dir):
            return {
                "ok": True,
                "is_git_repo": False,
                "summary": "Workspace is not initialized as a Git repository yet.",
            }
        if git_dir.is_symlink() or not git_dir.is_dir():
            return {
                "ok": False,
                "error": "Refused to run git: workspace .git must be a regular directory (not a symlink or gitfile).",
            }

        git_config = git_dir / "config"
        if os.path.lexists(git_config) and (git_config.is_symlink() or not git_config.is_file()):
            return {
                "ok": False,
                "error": "Refused to run git: workspace .git/config must be a regular file.",
            }

        safe_env = build_sanitized_subprocess_env()
        safe_env.update(
            {
                "GIT_DIR": str(git_dir),
                "GIT_WORK_TREE": str(ws),
                "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_CONFIG_GLOBAL": "/dev/null",
                "GIT_ATTR_NOSYSTEM": "1",
                "GIT_TERMINAL_PROMPT": "0",
                "GIT_PAGER": "cat",
                "GIT_EXTERNAL_DIFF": "",
            }
        )

        hardened_git_prefix = [
            "git",
            "--no-pager",
            "-c",
            "core.fsmonitor=false",
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "core.pager=cat",
            "-c",
            "diff.external=",
            "-c",
            "core.attributesFile=/dev/null",
            "-c",
            "submodule.recurse=false",
            "-c",
            "protocol.ext.allow=never",
        ]

        def _run_git(args: List[str]) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                [*hardened_git_prefix, *args],
                cwd=str(ws),
                env=safe_env,
                capture_output=True,
                text=True,
                timeout=10,
            )

        # Audit .git/config with --no-includes before running status/diff so filter.*, diff.*,
        # core.fsmonitor, include.*, hooksPath, pager.*, or other command-executing keys cannot run.
        if git_config.exists():
            cfg_proc = await asyncio.to_thread(
                _run_git, ["config", "--no-includes", "--file", str(git_config), "--list", "--null"]
            )
            if cfg_proc.returncode != 0:
                return {
                    "ok": False,
                    "error": "Refused to run git: could not safely parse workspace .git/config.",
                }
            unsafe_keys: List[str] = []
            for entry in cfg_proc.stdout.split("\0"):
                if not entry:
                    continue
                if "\n" in entry:
                    key, val = entry.split("\n", 1)
                else:
                    key, val = entry, ""
                if not _is_safe_git_config_entry(key, val):
                    unsafe_keys.append(key)
            if unsafe_keys:
                return {
                    "ok": False,
                    "error": (
                        "Refused to run git: disallowed config key(s) in workspace .git/config: "
                        + ", ".join(sorted(set(unsafe_keys)))
                    ),
                }

        check = await asyncio.to_thread(_run_git, ["rev-parse", "--is-inside-work-tree"])
        if check.returncode != 0:
            return {
                "ok": True,
                "is_git_repo": False,
                "summary": "Workspace is not initialized as a Git repository yet.",
            }

        status = await asyncio.to_thread(_run_git, ["status", "--short", "--branch"])
        diff_text = ""
        if include_diff:
            diff_proc = await asyncio.to_thread(
                _run_git, ["diff", "--no-ext-diff", "--no-textconv", "--stat"]
            )
            diff_text = (diff_proc.stdout or "")[:6000]

        return {
            "ok": True,
            "is_git_repo": True,
            "status": status.stdout.strip(),
            "diff_stat": diff_text,
            "summary": f"Git status:\n{status.stdout.strip() or '(clean working tree)'}",
        }

    registry.register(
        name="list_files",
        description="List files and folders inside the AGENT # workspace.",
        category="dev",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative directory inside workspace (default '.')."},
                "max_depth": {"type": "integer", "description": "Max folder depth (default 3)."},
            },
        },
        handler=list_files,
    )
    registry.register(
        name="read_file",
        description="Read text/code from a file in the workspace with line numbers.",
        category="dev",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative path to the file inside workspace."},
                "start_line": {"type": "integer", "description": "1-indexed start line."},
                "end_line": {"type": "integer", "description": "1-indexed end line."},
            },
            "required": ["path"],
        },
        handler=read_file,
    )
    registry.register(
        name="write_file",
        description="Create, overwrite, or append text/code to a file inside the workspace.",
        category="dev",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative path inside workspace (e.g., projects/app.py)."},
                "content": {"type": "string", "description": "File contents to write."},
                "append": {"type": "boolean", "description": "If true, append instead of overwrite."},
            },
            "required": ["path", "content"],
        },
        handler=write_file,
    )
    registry.register(
        name="search_code",
        description="Search workspace text and code files for a substring or symbol.",
        category="dev",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Text or symbol to search for."},
                "path": {"type": "string", "description": "Subdirectory to search inside (default '.')."},
            },
            "required": ["query"],
        },
        handler=search_code,
    )
    if settings.enable_shell:
        registry.register(
            name="run_shell",
            description=(
                "Execute a host shell command inside the workspace directory (opt-in via FORGEPILOT_ENABLE_SHELL=true; "
                "not OS-sandboxed; API keys are stripped from the environment)."
            ),
            category="dev",
            parameters={
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Bash command to run inside the workspace."},
                    "timeout_seconds": {"type": "integer", "description": "Timeout in seconds (max 60)."},
                },
                "required": ["command"],
            },
            handler=run_shell,
        )
    registry.register(
        name="git_status_diff",
        description="Check git branch, modified files, and optional diff summary in the workspace.",
        category="dev",
        parameters={
            "type": "object",
            "properties": {
                "include_diff": {"type": "boolean", "description": "Include git diff --stat output."},
            },
        },
        handler=git_status_diff,
    )
