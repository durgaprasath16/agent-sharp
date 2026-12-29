"""Three-tier Safety Gate (READ / WRITE / DANGEROUS) and Dry-Run Preview engine."""

from __future__ import annotations

import difflib
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Optional, Set, Tuple

from app.config import Settings


class PermissionLevel(str, Enum):
    READ = "READ"
    WRITE = "WRITE"
    DANGEROUS = "DANGEROUS"


READ_TOOLS: Set[str] = {
    "list_files",
    "read_file",
    "search_code",
    "git_status_diff",
    "probe_media",
    "recall_memory",
    "list_workflows",
    "search_session_memory",
}

WRITE_TOOLS: Set[str] = {
    "write_file",
    "create_demo_video",
    "trim_video",
    "reframe_shorts_9_16",
    "merge_videos",
    "burn_subtitles",
    "mix_audio",
    "generate_voiceover",
    "create_script_outline",
    "generate_srt_captions",
    "create_thumbnail_card",
    "save_memory",
    "save_workflow",
    "run_workflow",
}

DANGEROUS_TOOLS: Set[str] = {
    "run_shell",
    "delete_file",
}

DANGEROUS_COMMAND_HINTS = (
    "rm ",
    "rm -",
    "unlink",
    "curl ",
    "wget ",
    "pip install",
    "npm install",
    "apt-get",
    "chmod ",
    "chown ",
    "kill ",
    "pkill ",
    "docker ",
    "ssh ",
)


@dataclass
class GateDecision:
    allowed: bool
    level: PermissionLevel
    reason: str
    requires_approval: bool = False


def classify_tool_permission(
    tool_name: str,
    arguments: Dict[str, Any],
    declared_permission: Optional[str] = None,
) -> Tuple[PermissionLevel, str]:
    """Classify any tool invocation into READ, WRITE, or DANGEROUS with a human explanation."""
    args = arguments or {}

    if tool_name in DANGEROUS_TOOLS or declared_permission == PermissionLevel.DANGEROUS.value:
        detail = args.get("command", "") if tool_name == "run_shell" else str(args)[:120]
        return (
            PermissionLevel.DANGEROUS,
            f"Tool '{tool_name}' performs system, network, delete, or install actions ({detail}). Always requires confirmation.",
        )

    if tool_name == "manage_tasks":
        act = str(args.get("action", "list")).lower().strip()
        if act == "list":
            return PermissionLevel.READ, "Read-only task list lookup."
        if act == "delete":
            return (
                PermissionLevel.DANGEROUS,
                f"Deleting task '{args.get('task_id', '')}' is destructive and requires confirmation.",
            )
        return PermissionLevel.WRITE, f"Task board update ({act}) modifies stored tasks."

    if tool_name in READ_TOOLS:
        return PermissionLevel.READ, f"Read-only inspection via '{tool_name}'."

    if tool_name in WRITE_TOOLS or declared_permission == PermissionLevel.WRITE.value:
        target = args.get("output_path") or args.get("path") or args.get("name") or ""
        return PermissionLevel.WRITE, f"Tool '{tool_name}' writes or modifies '{target or 'workspace state'}'."

    if declared_permission == PermissionLevel.READ.value:
        return PermissionLevel.READ, f"Read-only inspection via '{tool_name}'."

    # Unknown / external MCP tools default to DANGEROUS if arguments hint destructive/network ops, else WRITE
    blob = f"{tool_name} {args}".lower()
    if any(k in blob for k in ("delete", "drop", "remove", "install", "exec", "shell", "http://", "https://")):
        return (
            PermissionLevel.DANGEROUS,
            f"External/unknown tool '{tool_name}' may perform destructive or network operations.",
        )
    return PermissionLevel.WRITE, f"Tool '{tool_name}' may modify workspace or external state."


class SafetyGate:
    """Enforces READ=auto-allow, WRITE=ask-once-per-session, DANGEROUS=always-ask."""

    def __init__(self) -> None:
        self._write_approved_sessions: Set[str] = set()

    def approve_session_writes(self, session_id: str) -> None:
        self._write_approved_sessions.add(session_id)

    def revoke_session_writes(self, session_id: str) -> None:
        self._write_approved_sessions.discard(session_id)

    def is_write_approved(self, session_id: str) -> bool:
        return session_id in self._write_approved_sessions

    def evaluate(
        self,
        session_id: str,
        tool_name: str,
        arguments: Dict[str, Any],
        *,
        declared_permission: Optional[str] = None,
        approve_write: bool = False,
        approve_dangerous: bool = False,
    ) -> GateDecision:
        level, reason = classify_tool_permission(tool_name, arguments, declared_permission)

        if level == PermissionLevel.READ:
            return GateDecision(allowed=True, level=level, reason=reason, requires_approval=False)

        if level == PermissionLevel.WRITE:
            if approve_write:
                self.approve_session_writes(session_id)
            if self.is_write_approved(session_id):
                return GateDecision(allowed=True, level=level, reason=reason, requires_approval=False)
            return GateDecision(
                allowed=False,
                level=level,
                reason=f"WRITE permission required once for this session: {reason}",
                requires_approval=True,
            )

        # DANGEROUS always asks unless explicitly approved for this exact invocation
        if approve_dangerous:
            return GateDecision(allowed=True, level=level, reason=reason, requires_approval=False)
        return GateDecision(
            allowed=False,
            level=level,
            reason=f"DANGEROUS action blocked pending explicit approval: {reason}",
            requires_approval=True,
        )


def build_dry_run_preview(
    tool_name: str, arguments: Dict[str, Any], settings: Settings
) -> Dict[str, Any]:
    """Preview file changes or commands without mutating the workspace."""
    args = arguments or {}
    if tool_name == "write_file":
        rel = str(args.get("path", ""))
        new_content = str(args.get("content", ""))
        append = bool(args.get("append", False))
        try:
            target = settings.resolve_write_path(rel)
        except ValueError as exc:
            return {"ok": False, "dry_run": True, "error": str(exc)}

        old_content = target.read_text(encoding="utf-8", errors="replace") if target.exists() else ""
        final_content = (old_content + new_content) if append else new_content
        diff_lines = list(
            difflib.unified_diff(
                old_content.splitlines(keepends=True),
                final_content.splitlines(keepends=True),
                fromfile=f"a/{rel}" if target.exists() else "/dev/null",
                tofile=f"b/{rel}",
                n=3,
            )
        )
        diff_text = "".join(diff_lines)[:6000] or "(no content change)"
        return {
            "ok": True,
            "dry_run": True,
            "action": "modify" if target.exists() else "create",
            "path": rel,
            "diff": diff_text,
            "summary": f"[DRY-RUN] Would {'modify' if target.exists() else 'create'} '{rel}' ({len(final_content)} chars).",
        }

    target_path = args.get("output_path") or args.get("path")
    if target_path:
        try:
            settings.resolve_write_path(str(target_path))
        except ValueError as exc:
            return {"ok": False, "dry_run": True, "error": str(exc)}

    return {
        "ok": True,
        "dry_run": True,
        "tool": tool_name,
        "target": target_path or "",
        "arguments": args,
        "summary": f"[DRY-RUN] Would execute '{tool_name}'" + (f" writing '{target_path}'." if target_path else "."),
    }
