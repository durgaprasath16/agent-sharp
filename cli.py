#!/usr/bin/env python3
"""AGENT # Interactive Terminal CLI (Think -> Decide -> Execute -> Observe).

Supports:
- Multi-model complexity routing (Anthropic, OpenAI, Gemini, OpenAI-compatible)
- Three-tier Safety Gate prompts (READ=auto, WRITE=ask once, DANGEROUS=always ask)
- Dry-run previews (/dry-run <task>), auto-rollback (/rollback), Plan Mode (/plan & /approve)
- Long-term semantic + TF-IDF memory (/memory [query], /forget [key|all])
- Session persistence & resume (--resume <session_id|last>, --list-sessions, /sessions)
- MCP external server tools (/mcp)
- Progressive token streaming & per-session token/cost summary after every task
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from typing import Any, Dict, Optional

from app.agent import ForgePilotAgent
from app.checkpoints import CheckpointManager
from app.config import BASE_DIR, Settings
from app.llm.router import TriCoreRouter
from app.llm.usage import format_usage_line
from app.mcp_client import MCPManager
from app.memory_store import LongTermMemoryEngine
from app.safety import SafetyGate
from app.storage import Storage
from app.tools.registry import ToolRegistry


HELP_TEXT = """
AGENT # v2.0 Terminal Commands
------------------------------
  /plan <task>         Show execution plan & candidate files before editing
  /approve             Approve pending plan and/or session WRITE permissions
  /dry-run <task>      Preview exact file diffs without modifying the workspace
  /rollback            Restore workspace to the previous pre-write checkpoint
  /memory [query]      View MEMORY.md + saved memory, or search last 20 sessions
  /forget [key|all]    Forget one memory key or clear all saved KV memory
  /usage               Show session token usage and estimated USD cost
  /sessions            List recent sessions you can resume with --resume <id|last>
  /mcp                 Connect configured MCP servers and list discovered tools
  /mode <name>         Switch router mode (auto, anthropic, openai, gemini, openai_compat, ensemble)
  /help                Show this help
  /exit                Exit AGENT # CLI
""".strip()


def resolve_session(storage: Storage, resume: str, skill_id: str, mode: str) -> Dict[str, Any]:
    """Resume an existing session by ID or 'last', or create a fresh session."""
    target = (resume or "").strip()
    if target:
        if target.lower() == "last":
            sessions = storage.list_sessions()
            if sessions:
                return sessions[0]
        else:
            existing = storage.get_session(target)
            if existing:
                return existing
    return storage.create_session(title="CLI Session", skill_id=skill_id, mode=mode)


async def run_turn_interactive(
    agent: ForgePilotAgent,
    session_id: str,
    prompt: str,
    *,
    skill_id: str = "tri_core_studio",
    mode: str = "auto",
    dry_run: bool = False,
    auto_plan: bool = False,
    non_interactive: bool = False,
) -> None:
    """Execute one turn, streaming tokens and interactively handling WRITE/DANGEROUS approval prompts."""
    approve_write = False
    approve_dangerous = False
    current_prompt = prompt

    for _attempt in range(3):
        pending_approval: Optional[Dict[str, Any]] = None
        last_usage_line = ""
        final_text = ""
        streamed_any = False

        async for ev in agent.run_stream(
            session_id=session_id,
            user_message=current_prompt,
            skill_id=skill_id,
            mode=mode,
            dry_run=dry_run,
            auto_plan=auto_plan,
            enforce_permissions=True,
            approve_write=approve_write,
            approve_dangerous=approve_dangerous,
        ):
            etype = ev.get("type")
            if etype == "routing":
                print(
                    f"[Router:{ev.get('complexity', 'medium')}] {ev.get('provider')}/{ev.get('model')} "
                    f"({ev.get('latency_ms', 0)}ms) — {ev.get('reason', '')}"
                )
            elif etype == "tool_start":
                print(f"  -> Tool [{ev.get('permission', 'READ')}] {ev.get('tool')}({ev.get('arguments')})")
            elif etype == "approval_required":
                pending_approval = ev
            elif etype == "tool_result":
                res = ev.get("result") or {}
                status = "OK" if ev.get("ok") else "BLOCKED/ERR"
                summary = res.get("summary") or res.get("error") or ""
                print(f"  <- {ev.get('tool')} [{status}] ({ev.get('duration_ms', 0)}ms) {str(summary)[:160]}")
                if res.get("dry_run") and res.get("diff"):
                    print(res["diff"])
            elif etype == "token":
                if not streamed_any:
                    print()
                    streamed_any = True
                sys.stdout.write(str(ev.get("delta", "")))
                sys.stdout.flush()
            elif etype == "assistant_message":
                final_text = (ev.get("message") or {}).get("content", "")
            elif etype == "done":
                last_usage_line = ev.get("usage_summary", "")

        if streamed_any:
            print("\n")

        if pending_approval and not non_interactive:
            lvl = pending_approval.get("level", "WRITE")
            reason = pending_approval.get("reason", "")
            print(f"\n[Safety Gate: {lvl}] {reason}")
            ans = input(f"Allow {lvl} action? [y/N]: ").strip().lower()
            if ans in ("y", "yes"):
                if lvl == "WRITE":
                    approve_write = True
                elif lvl == "DANGEROUS":
                    approve_dangerous = True
                continue

        if final_text and not streamed_any:
            print(f"\n{final_text}\n")
        if last_usage_line:
            print(f"--- {last_usage_line} ---\n")
        break


async def main_async(args: argparse.Namespace) -> int:
    cfg = Settings()
    storage = Storage(cfg.db_path)

    if args.list_sessions:
        sessions = storage.list_sessions()[:20]
        if not sessions:
            print("No saved sessions found.")
            return 0
        print("Recent AGENT # Sessions:")
        for s in sessions:
            print(f"  {s['id']}  [{s['mode']}]  {s['title']}")
        return 0

    registry = ToolRegistry()
    registry.discover_and_register(cfg, storage)

    memory_engine = LongTermMemoryEngine(
        storage=storage,
        project_root=BASE_DIR,
        workspace_dir=cfg.workspace_dir,
    )
    safety_gate = SafetyGate()
    checkpoints = CheckpointManager(
        workspace_dir=cfg.workspace_dir,
        checkpoint_root=cfg.db_path.parent / "checkpoints",
    )
    mcp_manager = MCPManager(cfg.mcp_servers)
    router = TriCoreRouter()

    agent = ForgePilotAgent(
        settings=cfg,
        storage=storage,
        registry=registry,
        router=router,
        memory_engine=memory_engine,
        safety_gate=safety_gate,
        checkpoints=checkpoints,
    )

    session = resolve_session(storage, args.resume, args.skill, args.mode)
    session_id = session["id"]
    mode = args.mode

    if args.one_shot:
        await run_turn_interactive(
            agent,
            session_id,
            args.one_shot,
            skill_id=args.skill,
            mode=mode,
            dry_run=args.dry_run,
            non_interactive=True,
        )
        return 0

    resumed_note = f" (resumed {session_id})" if args.resume else f" (session {session_id})"
    print(f"AGENT # v2.0 Terminal{resumed_note} — Type /help for commands, /exit to quit.")
    print(f"Workspace: {cfg.workspace_dir} | Tools discovered: {len(registry.list_tools_metadata())} | Mode: {mode}\n")

    while True:
        try:
            user_input = input("agent#> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not user_input:
            continue
        low = user_input.lower()
        if low in ("/exit", "/quit", "exit", "quit"):
            print("Goodbye.")
            break
        if low == "/help":
            print(f"\n{HELP_TEXT}\n")
            continue
        if low == "/sessions":
            for s in storage.list_sessions()[:10]:
                marker = "*" if s["id"] == session_id else " "
                print(f"  {marker} {s['id']} [{s['mode']}] {s['title']}")
            print()
            continue
        if low.startswith("/mode "):
            mode = user_input[6:].strip().lower() or "auto"
            print(f"Router mode set to: {mode}\n")
            continue
        if low == "/mcp":
            res = await mcp_manager.connect_and_register(registry)
            print(f"MCP connected: {res}\n")
            continue

        await run_turn_interactive(
            agent,
            session_id,
            user_input,
            skill_id=args.skill,
            mode=mode,
            dry_run=args.dry_run,
            auto_plan=True,
            non_interactive=False,
        )

    usage = storage.get_session_usage(session_id)
    print(f"Final session summary — {format_usage_line(usage)}")
    return 0


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AGENT # v2.0 Interactive Terminal CLI")
    parser.add_argument("--mode", default="auto", help="Router mode (auto, anthropic, openai, gemini, openai_compat, ensemble)")
    parser.add_argument("--skill", default="tri_core_studio", help="Skill pack ID")
    parser.add_argument("--dry-run", action="store_true", help="Preview file changes without mutating disk")
    parser.add_argument("--resume", default="", help="Resume an existing session ID or 'last'")
    parser.add_argument("--list-sessions", action="store_true", help="List recent saved sessions and exit")
    parser.add_argument("--one-shot", default="", help="Execute a single prompt non-interactively and exit")
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main_async(parse_args())))
