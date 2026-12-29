"""ForgePilot ReAct Agent Engine with live SSE event streaming and multi-LLM routing."""

from __future__ import annotations

import json
from typing import Any, AsyncIterator, Dict, List

from app.config import Settings
from app.llm.router import TriCoreRouter
from app.llm.types import ChatMessage
from app.skills import get_skill
from app.storage import Storage
from app.tools.registry import ToolRegistry


class ForgePilotAgent:
    """Orchestrates multi-LLM routing, skill prompt injection, and multi-step tool execution."""

    def __init__(
        self,
        settings: Settings,
        storage: Storage,
        registry: ToolRegistry,
        router: TriCoreRouter,
    ) -> None:
        self.settings = settings
        self.storage = storage
        self.registry = registry
        self.router = router

    def _build_system_prompt(self, skill_id: str) -> str:
        skill = get_skill(skill_id)
        memories = self.storage.recall_memory("")
        memory_block = ""
        if memories:
            lines = [f"- [{m['category']}] {m['key']}: {m['value']}" for m in memories[:12]]
            memory_block = "\n\nSaved User Memory & Preferences:\n" + "\n".join(lines)

        return (
            f"{skill.system_prompt}\n\n"
            f"Workspace root: `{self.settings.workspace_dir}` (use relative paths like `media/clip.mp4`, "
            f"`scripts/video.md`, `projects/main.py`)."
            f"{memory_block}"
        )

    def _build_conversation_messages(
        self, session_id: str, skill_id: str, user_message: str
    ) -> List[ChatMessage]:
        msgs: List[ChatMessage] = [
            ChatMessage(role="system", content=self._build_system_prompt(skill_id))
        ]
        history = self.storage.get_messages(session_id, limit=24)
        for item in history:
            if item["role"] in ("user", "assistant"):
                msgs.append(ChatMessage(role=item["role"], content=item["content"]))
        msgs.append(ChatMessage(role="user", content=user_message))
        return msgs

    async def run_stream(
        self,
        session_id: str,
        user_message: str,
        skill_id: str = "tri_core_studio",
        mode: str = "auto",
        max_steps: int = 8,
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
        messages = self._build_conversation_messages(session_id, skill_id, user_message)

        # Save user message immediately
        self.storage.add_message(session_id=session_id, role="user", content=user_message)

        yield {
            "type": "session",
            "session_id": session_id,
            "skill": skill.name,
            "mode": mode,
            "tools_enabled": len(tools),
        }

        tool_trace: List[Dict[str, Any]] = []
        final_content = ""
        final_provider = "local"
        final_model = "forgepilot-local-orchestrator"
        final_routing_reason = ""
        final_ensemble_notes: List[Dict[str, str]] = []

        for step_idx in range(1, max_steps + 1):
            # Allow ensemble synthesis on the final natural answer (or first turn before tools)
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

            yield {
                "type": "routing",
                "step": step_idx,
                "provider": llm_resp.provider,
                "model": llm_resp.model,
                "reason": llm_resp.routing_reason,
                "latency_ms": llm_resp.latency_ms,
                "ensemble_notes": llm_resp.ensemble_notes,
            }

            if not llm_resp.tool_calls:
                final_content = llm_resp.content or "Done."
                break

            # Append assistant tool-request message to LLM context
            messages.append(
                ChatMessage(
                    role="assistant",
                    content=llm_resp.content,
                    tool_calls=llm_resp.tool_calls,
                )
            )

            # Execute each requested tool and stream its live progress
            for tc in llm_resp.tool_calls:
                yield {
                    "type": "tool_start",
                    "step": step_idx,
                    "tool_call_id": tc.id,
                    "tool": tc.name,
                    "arguments": tc.arguments,
                }

                result = await self.registry.execute(tc.name, tc.arguments)
                trace_entry = {
                    "step": step_idx,
                    "tool_call_id": tc.id,
                    "tool": tc.name,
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

        yield {
            "type": "assistant_message",
            "message": saved_msg,
        }
        yield {
            "type": "done",
            "session_id": session_id,
            "tool_count": len(tool_trace),
        }

    async def run_once(
        self,
        session_id: str,
        user_message: str,
        skill_id: str = "tri_core_studio",
        mode: str = "auto",
    ) -> Dict[str, Any]:
        """Convenience non-streaming wrapper returning the final assistant message and events."""
        events: List[Dict[str, Any]] = []
        assistant_msg: Dict[str, Any] = {}
        async for ev in self.run_stream(
            session_id=session_id,
            user_message=user_message,
            skill_id=skill_id,
            mode=mode,
        ):
            events.append(ev)
            if ev.get("type") == "assistant_message":
                assistant_msg = ev["message"]
        return {"message": assistant_msg, "events": events}
