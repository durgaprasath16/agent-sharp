"""ForgePilot ReAct Agent Engine with live SSE streaming, multi-LLM complexity routing, safety gates, checkpoints, memory recall, and Plan Mode."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional

from app.checkpoints import CheckpointManager
from app.config import BASE_DIR, Settings
from app.llm.router import TriCoreRouter
from app.llm.types import ChatMessage
from app.llm.usage import format_usage_line
from app.memory_store import LongTermMemoryEngine
from app.planner import build_execution_plan, parse_plan_command, should_auto_plan
from app.safety import PermissionLevel, SafetyGate, build_dry_run_preview, classify_tool_permission
from app.skills import get_skill
from app.storage import Storage
from app.tools.registry import ToolRegistry


class ForgePilotAgent:
    """Orchestrates multi-LLM routing, skill/memory injection, safety gates, checkpoints, and tool execution."""

    def __init__(
        self,
        settings: Settings,
        storage: Storage,
        registry: ToolRegistry,
        router: TriCoreRouter,
        *,
        memory_engine: Optional[LongTermMemoryEngine] = None,
        safety_gate: Optional[SafetyGate] = None,
        checkpoints: Optional[CheckpointManager] = None,
    ) -> None:
        self.settings = settings
        self.storage = storage
        self.registry = registry
        self.router = router
        self.memory_engine = memory_engine or LongTermMemoryEngine(
            storage=storage,
            project_root=BASE_DIR,
            workspace_dir=settings.workspace_dir,
        )
        self.safety_gate = safety_gate or SafetyGate()
        self.checkpoints = checkpoints or CheckpointManager(
            workspace_dir=settings.workspace_dir,
            checkpoint_root=settings.db_path.parent / "checkpoints",
        )
        self._pending_plans: Dict[str, Dict[str, Any]] = {}

    def _build_system_prompt(self, skill_id: str, user_message: str = "") -> str:
        skill = get_skill(skill_id)
        blocks: List[str] = [
            skill.system_prompt,
            (
                f"Workspace root: `{self.settings.workspace_dir}` (use relative paths like `media/clip.mp4`, "
                f"`scripts/video.md`, `projects/main.py`)."
            ),
        ]

        # Persistent project rules from MEMORY.md
        md_memory = self.memory_engine.load_memory_markdown()
        if md_memory:
            blocks.append("Project Persistent Rules (MEMORY.md):\n" + md_memory[:2400])

        # Structured KV preferences
        memories = self.storage.recall_memory("")
        if memories:
            lines = [f"- [{m['category']}] {m['key']}: {m['value']}" for m in memories[:12]]
            blocks.append("Saved User Memory & Preferences:\n" + "\n".join(lines))

        # Hybrid vector + keyword recall from last 20 sessions
        if user_message.strip():
            recalled = self.memory_engine.search(user_message, top_k=3)
            session_hits = [r for r in recalled if r.get("source") == "session"]
            if session_hits:
                rec_lines = [
                    f"- [{h['title']}] (score {h['score']}): {h['excerpt'].replace(chr(10), ' ')[:200]}"
                    for h in session_hits
                ]
                blocks.append("Relevant Past Session Decisions:\n" + "\n".join(rec_lines))

        return "\n\n".join(blocks)

    def _build_conversation_messages(
        self, session_id: str, skill_id: str, user_message: str
    ) -> List[ChatMessage]:
        msgs: List[ChatMessage] = [
            ChatMessage(role="system", content=self._build_system_prompt(skill_id, user_message))
        ]
        history = self.storage.get_messages(session_id, limit=24)
        for item in history:
            if item["role"] in ("user", "assistant"):
                msgs.append(ChatMessage(role=item["role"], content=item["content"]))
        msgs.append(ChatMessage(role="user", content=user_message))
        return msgs

    def _extract_write_targets(self, tool_name: str, arguments: Dict[str, Any]) -> List[Path]:
        """Resolve any workspace target path(s) a write tool intends to modify for checkpointing."""
        args = arguments or {}
        candidates: List[str] = []
        if tool_name == "write_file" and isinstance(args.get("path"), str):
            candidates.append(args["path"])
        if isinstance(args.get("output_path"), str):
            candidates.append(args["output_path"])

        resolved: List[Path] = []
        for raw in candidates:
            try:
                resolved.append(self.settings.resolve_write_path(raw))
            except ValueError:
                # Invalid or .git paths are refused by the tool itself; never checkpoint them
                continue
        return resolved

    async def _yield_command_reply(
        self,
        session_id: str,
        content: str,
        routing_reason: str,
        extra_events: Optional[List[Dict[str, Any]]] = None,
    ) -> AsyncIterator[Dict[str, Any]]:
        for ev in extra_events or []:
            yield ev
        saved_msg = self.storage.add_message(
            session_id=session_id,
            role="assistant",
            content=content,
            provider="system",
            model="agent-sharp-command",
            routing_reason=routing_reason,
            tool_trace=[],
        )
        session_usage = self.storage.get_session_usage(session_id)
        yield {"type": "assistant_message", "message": saved_msg}
        yield {
            "type": "done",
            "session_id": session_id,
            "tool_count": 0,
            "usage": session_usage,
            "usage_summary": format_usage_line(session_usage),
        }

    async def run_stream(
        self,
        session_id: str,
        user_message: str,
        skill_id: str = "tri_core_studio",
        mode: str = "auto",
        max_steps: int = 8,
        *,
        dry_run: bool = False,
        plan_mode: bool = False,
        plan_approved: bool = False,
        auto_plan: bool = False,
        enforce_permissions: bool = False,
        approve_write: bool = False,
        approve_dangerous: bool = False,
    ) -> AsyncIterator[Dict[str, Any]]:
        """Run the agent turn and yield structured events for SSE streaming."""
        session = self.storage.get_session(session_id)
        if not session:
            session = self.storage.create_session(
                title=user_message[:48].strip() or "Studio Session",
                skill_id=skill_id,
                mode=mode,
            )
            session_id = session["id"]
        else:
            existing_msgs = self.storage.get_messages(session_id, limit=2)
            if not existing_msgs and session["title"] in ("New Studio Session", "Studio Session"):
                self.storage.update_session(
                    session_id,
                    title=(user_message[:50].strip() or "Studio Session"),
                    skill_id=skill_id,
                    mode=mode,
                )
            else:
                self.storage.update_session(session_id, skill_id=skill_id, mode=mode)

        skill = get_skill(skill_id)
        tools = self.registry.get_definitions(skill.categories)

        # Save user message immediately
        self.storage.add_message(session_id=session_id, role="user", content=user_message)

        yield {
            "type": "session",
            "session_id": session_id,
            "skill": skill.name,
            "mode": mode,
            "tools_enabled": len(tools),
            "dry_run": dry_run,
        }

        stripped = user_message.strip()
        lower_cmd = stripped.lower()

        # ---------- Built-in Slash Commands ----------
        if lower_cmd == "/memory" or lower_cmd.startswith("/memory "):
            query = stripped[7:].strip()
            reply = self.memory_engine.format_memory_overview(query)
            async for ev in self._yield_command_reply(session_id, reply, "Slash command: /memory"):
                yield ev
            return

        if lower_cmd == "/forget" or lower_cmd.startswith("/forget "):
            target = stripped[7:].strip() or "all"
            res = self.memory_engine.forget(target)
            async for ev in self._yield_command_reply(session_id, res["summary"], "Slash command: /forget"):
                yield ev
            return

        if lower_cmd == "/rollback":
            res = self.checkpoints.rollback_last(session_id)
            reply = res.get("summary") if res.get("ok") else f"Rollback failed: {res.get('error', 'unknown error')}"
            async for ev in self._yield_command_reply(
                session_id,
                reply,
                "Slash command: /rollback",
                extra_events=[{"type": "rollback", "result": res}],
            ):
                yield ev
            return

        if lower_cmd == "/usage":
            usage_summary = self.storage.get_session_usage(session_id)
            reply = (
                f"### Session Token Usage & Cost\n\n"
                f"- {format_usage_line(usage_summary)}\n"
                f"- **Prompt tokens:** `{usage_summary['prompt_tokens']:,}`\n"
                f"- **Completion tokens:** `{usage_summary['completion_tokens']:,}`\n"
                f"- **Estimated Cost:** `${usage_summary['estimated_cost_usd']:.6f}` across `{usage_summary['calls']}` call(s)"
            )
            async for ev in self._yield_command_reply(session_id, reply, "Slash command: /usage"):
                yield ev
            return

        if lower_cmd.startswith("/dry-run "):
            dry_run = True
            user_message = stripped[9:].strip()
            stripped = user_message
            lower_cmd = stripped.lower()

        if lower_cmd == "/approve":
            self.safety_gate.approve_session_writes(session_id)
            pending = self._pending_plans.pop(session_id, None)
            if not pending:
                async for ev in self._yield_command_reply(
                    session_id,
                    "Write permissions approved for this session. No pending plan in queue.",
                    "Slash command: /approve",
                ):
                    yield ev
                return
            user_message = pending["task"]
            plan_approved = True
            plan_mode = False
            stripped = user_message

        # ---------- Plan Mode (/plan or big task auto-plan) ----------
        is_plan_cmd, plan_task = parse_plan_command(stripped)
        if not plan_approved and (
            is_plan_cmd or plan_mode or (auto_plan and should_auto_plan(stripped))
        ):
            target_task = plan_task if is_plan_cmd else stripped
            if not target_task:
                reply = "Usage: `/plan <describe the task you want planned before editing files>`"
                async for ev in self._yield_command_reply(session_id, reply, "Slash command: /plan"):
                    yield ev
                return
            plan = build_execution_plan(target_task, self.settings.workspace_dir, tools)
            self._pending_plans[session_id] = plan
            async for ev in self._yield_command_reply(
                session_id,
                plan["markdown"],
                f"Plan Mode ({plan['complexity']})",
                extra_events=[{"type": "plan", "plan": plan}],
            ):
                yield ev
            return

        # ---------- Standard Think -> Decide -> Execute -> Observe Loop ----------
        messages = self._build_conversation_messages(session_id, skill_id, user_message)

        tool_trace: List[Dict[str, Any]] = []
        final_content = ""
        final_provider = "local"
        final_model = "forgepilot-local-orchestrator"
        final_routing_reason = ""
        final_ensemble_notes: List[Dict[str, str]] = []

        for step_idx in range(1, max_steps + 1):
            llm_resp = await self.router.route_and_generate(
                messages=messages,
                tools=tools,
                settings=self.settings,
                mode=mode,
                skill=skill,
                allow_ensemble=(mode == "ensemble"),
            )

            final_provider = llm_resp.provider
            final_model = llm_resp.model
            final_routing_reason = llm_resp.routing_reason
            if llm_resp.ensemble_notes:
                final_ensemble_notes = llm_resp.ensemble_notes

            # Track token usage & cost per session
            usage_obj = getattr(llm_resp, "usage", None)
            turn_usage_dict: Dict[str, Any] = {
                "prompt_tokens": usage_obj.prompt_tokens if usage_obj else 0,
                "completion_tokens": usage_obj.completion_tokens if usage_obj else 0,
                "total_tokens": usage_obj.total_tokens if usage_obj else 0,
                "estimated_cost_usd": usage_obj.estimated_cost_usd if usage_obj else 0.0,
            }
            self.storage.record_usage(
                session_id=session_id,
                provider=llm_resp.provider,
                model=llm_resp.model,
                complexity=getattr(llm_resp, "complexity", "medium"),
                prompt_tokens=turn_usage_dict["prompt_tokens"],
                completion_tokens=turn_usage_dict["completion_tokens"],
                estimated_cost_usd=turn_usage_dict["estimated_cost_usd"],
            )
            session_usage = self.storage.get_session_usage(session_id)

            yield {
                "type": "routing",
                "step": step_idx,
                "provider": llm_resp.provider,
                "model": llm_resp.model,
                "complexity": getattr(llm_resp, "complexity", "medium"),
                "reason": llm_resp.routing_reason,
                "latency_ms": llm_resp.latency_ms,
                "ensemble_notes": llm_resp.ensemble_notes,
            }
            yield {
                "type": "usage",
                "step": step_idx,
                "turn_usage": turn_usage_dict,
                "session_usage": session_usage,
                "formatted": format_usage_line(session_usage),
            }

            if not llm_resp.tool_calls:
                final_content = llm_resp.content or "Done."
                break

            messages.append(
                ChatMessage(
                    role="assistant",
                    content=llm_resp.content,
                    tool_calls=llm_resp.tool_calls,
                )
            )

            for tc in llm_resp.tool_calls:
                reg_tool = self.registry.get_tool(tc.name)
                declared_perm = reg_tool.definition.permission if reg_tool else None
                level, perm_reason = classify_tool_permission(tc.name, tc.arguments, declared_perm)

                yield {
                    "type": "tool_start",
                    "step": step_idx,
                    "tool_call_id": tc.id,
                    "tool": tc.name,
                    "permission": level.value,
                    "arguments": tc.arguments,
                }

                # 1. Enforce 3-tier Safety Gate when enabled
                if enforce_permissions:
                    decision = self.safety_gate.evaluate(
                        session_id=session_id,
                        tool_name=tc.name,
                        arguments=tc.arguments,
                        declared_permission=declared_perm,
                        approve_write=approve_write,
                        approve_dangerous=approve_dangerous,
                    )
                    if not decision.allowed:
                        result: Dict[str, Any] = {
                            "ok": False,
                            "requires_approval": True,
                            "permission_level": decision.level.value,
                            "error": decision.reason,
                            "duration_ms": 0,
                        }
                        yield {
                            "type": "approval_required",
                            "step": step_idx,
                            "tool_call_id": tc.id,
                            "tool": tc.name,
                            "level": decision.level.value,
                            "reason": decision.reason,
                            "arguments": tc.arguments,
                        }
                        tool_trace.append(
                            {
                                "step": step_idx,
                                "tool_call_id": tc.id,
                                "tool": tc.name,
                                "arguments": tc.arguments,
                                "result": result,
                            }
                        )
                        yield {
                            "type": "tool_result",
                            "step": step_idx,
                            "tool_call_id": tc.id,
                            "tool": tc.name,
                            "ok": False,
                            "duration_ms": 0,
                            "result": result,
                        }
                        messages.append(
                            ChatMessage(
                                role="tool",
                                tool_call_id=tc.id,
                                tool_name=tc.name,
                                content=json.dumps(result, default=str)[:12000],
                            )
                        )
                        continue

                # 2. Dry-Run Preview Mode (never mutates workspace for WRITE/DANGEROUS)
                if dry_run and level != PermissionLevel.READ:
                    result = build_dry_run_preview(tc.name, tc.arguments, self.settings)
                    result.setdefault("duration_ms", 0)
                else:
                    # 3. Auto-Rollback Checkpoint before any workspace file write
                    if level == PermissionLevel.WRITE:
                        targets = self._extract_write_targets(tc.name, tc.arguments)
                        if targets:
                            self.checkpoints.create_checkpoint(session_id, targets, label=tc.name)
                    result = await self.registry.execute(tc.name, tc.arguments)

                trace_entry = {
                    "step": step_idx,
                    "tool_call_id": tc.id,
                    "tool": tc.name,
                    "permission": level.value,
                    "arguments": tc.arguments,
                    "result": result,
                }
                tool_trace.append(trace_entry)

                yield {
                    "type": "tool_result",
                    "step": step_idx,
                    "tool_call_id": tc.id,
                    "tool": tc.name,
                    "ok": result.get("ok", True),
                    "duration_ms": result.get("duration_ms", 0),
                    "result": result,
                }

                messages.append(
                    ChatMessage(
                        role="tool",
                        tool_call_id=tc.id,
                        tool_name=tc.name,
                        content=json.dumps(result, default=str)[:12000],
                    )
                )
        else:
            final_content = (
                "Reached the maximum tool execution steps for this turn. "
                "Review the tool trace panel for everything completed so far."
            )

        # Emit progressive token chunks for live streaming UI & CLI output
        if final_content:
            chunk_size = 48
            for idx in range(0, len(final_content), chunk_size):
                yield {"type": "token", "delta": final_content[idx : idx + chunk_size]}

        saved_msg = self.storage.add_message(
            session_id=session_id,
            role="assistant",
            content=final_content,
            provider=final_provider,
            model=final_model,
            routing_reason=final_routing_reason,
            tool_trace=tool_trace,
            ensemble_notes=final_ensemble_notes,
        )
        session_usage = self.storage.get_session_usage(session_id)

        yield {
            "type": "assistant_message",
            "message": saved_msg,
        }
        yield {
            "type": "done",
            "session_id": session_id,
            "tool_count": len(tool_trace),
            "usage": session_usage,
            "usage_summary": format_usage_line(session_usage),
        }

    async def run_once(
        self,
        session_id: str,
        user_message: str,
        skill_id: str = "tri_core_studio",
        mode: str = "auto",
        *,
        dry_run: bool = False,
        plan_mode: bool = False,
        plan_approved: bool = False,
        auto_plan: bool = False,
        enforce_permissions: bool = False,
        approve_write: bool = False,
        approve_dangerous: bool = False,
    ) -> Dict[str, Any]:
        """Convenience non-streaming wrapper returning the final assistant message, usage, and events."""
        events: List[Dict[str, Any]] = []
        assistant_msg: Dict[str, Any] = {}
        usage: Dict[str, Any] = {}
        async for ev in self.run_stream(
            session_id=session_id,
            user_message=user_message,
            skill_id=skill_id,
            mode=mode,
            dry_run=dry_run,
            plan_mode=plan_mode,
            plan_approved=plan_approved,
            auto_plan=auto_plan,
            enforce_permissions=enforce_permissions,
            approve_write=approve_write,
            approve_dangerous=approve_dangerous,
        ):
            events.append(ev)
            if ev.get("type") == "assistant_message":
                assistant_msg = ev["message"]
            elif ev.get("type") == "done":
                usage = ev.get("usage", {})
        return {"message": assistant_msg, "events": events, "usage": usage}
