"""Unified adapters for Google Gemini, OpenAI, Anthropic Claude, and Local Tool Runner."""

from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from app.config import Settings
from app.llm.types import ChatMessage, LLMResponse, ToolCall, ToolDef


def _safe_json_loads(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {"value": parsed}
        except json.JSONDecodeError:
            return {"raw": raw}
    return {}


class BaseLLMAdapter(ABC):
    provider_name: str = "base"

    @abstractmethod
    def is_configured(self, settings: Settings) -> bool:
        raise NotImplementedError

    @abstractmethod
    async def generate(
        self,
        messages: List[ChatMessage],
        tools: List[ToolDef],
        settings: Settings,
        temperature: float = 0.3,
    ) -> LLMResponse:
        raise NotImplementedError


class GeminiAdapter(BaseLLMAdapter):
    """Google Gemini adapter using the official google-genai SDK."""

    provider_name = "gemini"

    def is_configured(self, settings: Settings) -> bool:
        return bool(settings.get_key("GEMINI_API_KEY"))

    @staticmethod
    def _clean_schema(schema: Dict[str, Any]) -> Dict[str, Any]:
        """Convert standard JSON Schema into Gemini-compatible parameter dict."""
        cleaned: Dict[str, Any] = {}
        for k, v in schema.items():
            if k in ("additionalProperties", "$schema", "default"):
                continue
            if k == "properties" and isinstance(v, dict):
                cleaned[k] = {pk: GeminiAdapter._clean_schema(pv) for pk, pv in v.items()}
            elif k == "items" and isinstance(v, dict):
                cleaned[k] = GeminiAdapter._clean_schema(v)
            else:
                cleaned[k] = v
        return cleaned

    def _call_sync(
        self,
        messages: List[ChatMessage],
        tools: List[ToolDef],
        settings: Settings,
        temperature: float,
    ) -> LLMResponse:
        from google import genai
        from google.genai import types

        api_key = settings.get_key("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured.")

        client = genai.Client(api_key=api_key)
        system_parts: List[str] = []
        contents: List[types.Content] = []

        for msg in messages:
            if msg.role == "system":
                system_parts.append(msg.content)
            elif msg.role == "user":
                contents.append(
                    types.Content(role="user", parts=[types.Part.from_text(text=msg.content)])
                )
            elif msg.role == "assistant":
                parts: List[types.Part] = []
                if msg.content:
                    parts.append(types.Part.from_text(text=msg.content))
                for tc in msg.tool_calls:
                    parts.append(
                        types.Part.from_function_call(name=tc.name, args=tc.arguments or {})
                    )
                if parts:
                    contents.append(types.Content(role="model", parts=parts))
            elif msg.role == "tool":
                resp_payload: Dict[str, Any]
                try:
                    parsed = json.loads(msg.content)
                    resp_payload = parsed if isinstance(parsed, dict) else {"result": parsed}
                except Exception:
                    resp_payload = {"result": msg.content}
                contents.append(
                    types.Content(
                        role="user",
                        parts=[
                            types.Part.from_function_response(
                                name=msg.tool_name or "tool",
                                response=resp_payload,
                            )
                        ],
                    )
                )

        gemini_tools = None
        if tools:
            declarations = [
                types.FunctionDeclaration(
                    name=t.name,
                    description=t.description,
                    parameters_json_schema=self._clean_schema(t.parameters),
                )
                for t in tools
            ]
            gemini_tools = [types.Tool(function_declarations=declarations)]

        config = types.GenerateContentConfig(
            system_instruction="\n\n".join(system_parts) if system_parts else None,
            temperature=temperature,
            tools=gemini_tools,
        )

        t0 = time.perf_counter()
        response = client.models.generate_content(
            model=settings.gemini_model,
            contents=contents,
            config=config,
        )
        latency_ms = int((time.perf_counter() - t0) * 1000)

        text_chunks: List[str] = []
        tool_calls: List[ToolCall] = []

        if response.candidates:
            candidate = response.candidates[0]
            if candidate.content and candidate.content.parts:
                for part in candidate.content.parts:
                    if getattr(part, "text", None):
                        text_chunks.append(part.text)
                    fc = getattr(part, "function_call", None)
                    if fc:
                        args = dict(fc.args) if fc.args else {}
                        tool_calls.append(
                            ToolCall(
                                id=f"gem_{uuid.uuid4().hex[:10]}",
                                name=fc.name,
                                arguments=args,
                            )
                        )

        return LLMResponse(
            provider="gemini",
            model=settings.gemini_model,
            content="\n".join(text_chunks).strip(),
            tool_calls=tool_calls,
            latency_ms=latency_ms,
        )

    async def generate(
        self,
        messages: List[ChatMessage],
        tools: List[ToolDef],
        settings: Settings,
        temperature: float = 0.3,
    ) -> LLMResponse:
        return await asyncio.to_thread(self._call_sync, messages, tools, settings, temperature)


class OpenAIAdapter(BaseLLMAdapter):
    """OpenAI adapter using the official AsyncOpenAI SDK."""

    provider_name = "openai"

    def is_configured(self, settings: Settings) -> bool:
        return bool(settings.get_key("OPENAI_API_KEY"))

    async def generate(
        self,
        messages: List[ChatMessage],
        tools: List[ToolDef],
        settings: Settings,
        temperature: float = 0.3,
    ) -> LLMResponse:
        from openai import AsyncOpenAI

        api_key = settings.get_key("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not configured.")

        client = AsyncOpenAI(api_key=api_key, timeout=60.0)
        oai_messages: List[Dict[str, Any]] = []

        for msg in messages:
            if msg.role in ("system", "user"):
                oai_messages.append({"role": msg.role, "content": msg.content})
            elif msg.role == "assistant":
                entry: Dict[str, Any] = {"role": "assistant", "content": msg.content or None}
                if msg.tool_calls:
                    entry["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments),
                            },
                        }
                        for tc in msg.tool_calls
                    ]
                oai_messages.append(entry)
            elif msg.role == "tool":
                oai_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg.tool_call_id or f"call_{uuid.uuid4().hex[:8]}",
                        "content": msg.content,
                    }
                )

        kwargs: Dict[str, Any] = {
            "model": settings.openai_model,
            "messages": oai_messages,
            "temperature": temperature,
        }
        if tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in tools
            ]
            kwargs["tool_choice"] = "auto"

        t0 = time.perf_counter()
        resp = await client.chat.completions.create(**kwargs)
        latency_ms = int((time.perf_counter() - t0) * 1000)

        choice = resp.choices[0].message
        tool_calls: List[ToolCall] = []
        if choice.tool_calls:
            for tc in choice.tool_calls:
                tool_calls.append(
                    ToolCall(
                        id=tc.id or f"oai_{uuid.uuid4().hex[:10]}",
                        name=tc.function.name,
                        arguments=_safe_json_loads(tc.function.arguments),
                    )
                )

        return LLMResponse(
            provider="openai",
            model=settings.openai_model,
            content=(choice.content or "").strip(),
            tool_calls=tool_calls,
            latency_ms=latency_ms,
        )


class AnthropicAdapter(BaseLLMAdapter):
    """Anthropic Claude adapter using the official AsyncAnthropic SDK."""

    provider_name = "anthropic"

    def is_configured(self, settings: Settings) -> bool:
        return bool(settings.get_key("ANTHROPIC_API_KEY"))

    async def generate(
        self,
        messages: List[ChatMessage],
        tools: List[ToolDef],
        settings: Settings,
        temperature: float = 0.3,
    ) -> LLMResponse:
        from anthropic import AsyncAnthropic

        api_key = settings.get_key("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not configured.")

        client = AsyncAnthropic(api_key=api_key, timeout=60.0)
        system_parts: List[str] = []
        anth_messages: List[Dict[str, Any]] = []

        for msg in messages:
            if msg.role == "system":
                system_parts.append(msg.content)
            elif msg.role == "user":
                anth_messages.append({"role": "user", "content": msg.content})
            elif msg.role == "assistant":
                blocks: List[Dict[str, Any]] = []
                if msg.content:
                    blocks.append({"type": "text", "text": msg.content})
                for tc in msg.tool_calls:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": tc.arguments or {},
                        }
                    )
                if blocks:
                    anth_messages.append({"role": "assistant", "content": blocks})
            elif msg.role == "tool":
                tool_block = {
                    "type": "tool_result",
                    "tool_use_id": msg.tool_call_id or f"tool_{uuid.uuid4().hex[:8]}",
                    "content": msg.content,
                }
                # Merge consecutive tool_result blocks into a single user turn per Anthropic spec
                if (
                    anth_messages
                    and anth_messages[-1]["role"] == "user"
                    and isinstance(anth_messages[-1]["content"], list)
                ):
                    anth_messages[-1]["content"].append(tool_block)
                else:
                    anth_messages.append({"role": "user", "content": [tool_block]})

        kwargs: Dict[str, Any] = {
            "model": settings.anthropic_model,
            "max_tokens": 4096,
            "temperature": temperature,
            "messages": anth_messages,
        }
        if system_parts:
            kwargs["system"] = "\n\n".join(system_parts)
        if tools:
            kwargs["tools"] = [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.parameters,
                }
                for t in tools
            ]

        t0 = time.perf_counter()
        resp = await client.messages.create(**kwargs)
        latency_ms = int((time.perf_counter() - t0) * 1000)

        text_chunks: List[str] = []
        tool_calls: List[ToolCall] = []
        for block in resp.content:
            if block.type == "text":
                text_chunks.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append(
                    ToolCall(
                        id=block.id,
                        name=block.name,
                        arguments=dict(block.input) if isinstance(block.input, dict) else {},
                    )
                )

        return LLMResponse(
            provider="anthropic",
            model=settings.anthropic_model,
            content="\n".join(text_chunks).strip(),
            tool_calls=tool_calls,
            latency_ms=latency_ms,
        )


class LocalOrchestratorAdapter(BaseLLMAdapter):
    """Zero-error built-in local tool runner when no cloud LLM keys are set yet.

    Translates natural developer & content creator intents directly into real tool calls
    (FFmpeg, ElevenLabs, file/git ops, tasks, workflows, thumbnails) and summarizes real results.
    """

    provider_name = "local"

    def is_configured(self, settings: Settings) -> bool:
        return True

    @staticmethod
    def _extract_quoted(text: str) -> Optional[str]:
        m = re.search(r"['\"]([^'\"]{2,240})['\"]", text)
        return m.group(1).strip() if m else None

    @staticmethod
    def _extract_path(text: str, ext_hint: str = "") -> Optional[str]:
        pattern = r"([a-zA-Z0-9_\-./]+\." + (ext_hint or r"[a-zA-Z0-9]{2,5}") + r")"
        m = re.search(pattern, text)
        return m.group(1) if m else None

    async def generate(
        self,
        messages: List[ChatMessage],
        tools: List[ToolDef],
        settings: Settings,
        temperature: float = 0.3,
    ) -> LLMResponse:
        t0 = time.perf_counter()
        available = {t.name for t in tools}

        # Find the latest user message and any tool outputs executed after it
        last_user_idx = -1
        for i in range(len(messages) - 1, -1, -1):
            if messages[i].role == "user":
                last_user_idx = i
                break

        user_text = messages[last_user_idx].content if last_user_idx >= 0 else ""
        tool_results_after = [
            m for m in messages[last_user_idx + 1 :] if m.role == "tool"
        ]

        # Phase 2: If tools already ran for this user prompt, format a clean summary of their outputs
        if tool_results_after:
            summary_lines = ["### Execution Summary (Local Studio Runner)\n"]
            for tm in tool_results_after:
                parsed = _safe_json_loads(tm.content)
                ok = parsed.get("ok", True)
                icon = "DONE" if ok else "ERROR"
                detail = (
                    parsed.get("summary")
                    or parsed.get("message")
                    or parsed.get("error")
                    or json.dumps(parsed, indent=2)[:700]
                )
                summary_lines.append(f"- **`{tm.tool_name}`** [{icon}]: {detail}")
                if parsed.get("output_url"):
                    summary_lines.append(f"  - Preview asset: `{parsed['output_url']}`")
                if parsed.get("output_path"):
                    summary_lines.append(f"  - Saved file: `{parsed['output_path']}`")

            summary_lines.append(
                "\n> **Tip:** Add a Gemini, OpenAI, or Anthropic API key in **Settings** (top-right) "
                "to unlock full multi-LLM reasoning and Tri-Core Ensemble mode alongside all these tools."
            )
            return LLMResponse(
                provider="local",
                model="forgepilot-local-orchestrator",
                content="\n".join(summary_lines),
                tool_calls=[],
                latency_ms=int((time.perf_counter() - t0) * 1000),
            )

        # Phase 1: Plan real tool calls based on user intent
        lower = user_text.lower()
        planned: List[ToolCall] = []

        def add_call(name: str, args: Dict[str, Any]) -> None:
            if name in available:
                planned.append(ToolCall(id=f"loc_{uuid.uuid4().hex[:10]}", name=name, arguments=args))

        # Media / FFmpeg intents
        if any(k in lower for k in ["demo video", "demo clip", "sample video", "test video", "create a 6-second", "create a video"]):
            dur_match = re.search(r"(\d+)\s*[- ]?sec", lower)
            duration = int(dur_match.group(1)) if dur_match else 6
            add_call(
                "create_demo_video",
                {
                    "output_path": "media/demo_clip.mp4",
                    "duration_seconds": max(2, min(duration, 20)),
                    "title": self._extract_quoted(user_text) or "AGENT # STUDIO",
                },
            )

        if any(k in lower for k in ["reframe", "9:16", "shorts", "reels", "vertical"]):
            src = self._extract_path(user_text, "mp4") or "media/demo_clip.mp4"
            add_call(
                "reframe_shorts_9_16",
                {"input_path": src, "output_path": "media/shorts_9_16.mp4", "mode": "blur_bg"},
            )

        if any(k in lower for k in ["trim", "cut video", "clip from"]):
            src = self._extract_path(user_text, "mp4") or "media/demo_clip.mp4"
            add_call(
                "trim_video",
                {
                    "input_path": src,
                    "output_path": "media/trimmed_clip.mp4",
                    "start_seconds": 0,
                    "duration_seconds": 4,
                },
            )

        if any(k in lower for k in ["probe", "metadata", "resolution", "ffprobe"]):
            src = self._extract_path(user_text, "(?:mp4|mov|mkv|mp3|wav)") or "media/demo_clip.mp4"
            add_call("probe_media", {"input_path": src})

        if any(k in lower for k in ["subtitle", "caption", "srt", "burn"]):
            src = self._extract_path(user_text, "mp4") or "media/demo_clip.mp4"
            add_call(
                "generate_srt_captions",
                {
                    "output_path": "media/captions.srt",
                    "lines": [
                        "Stop doing repetitive edits by hand.",
                        "AGENT # automates code, video, and scripts.",
                        "Ship faster with Tri-Core AI workflows.",
                    ],
                    "seconds_per_line": 2.0,
                },
            )
            if "burn" in lower:
                add_call(
                    "burn_subtitles",
                    {
                        "input_path": src,
                        "srt_path": "media/captions.srt",
                        "output_path": "media/captioned_clip.mp4",
                    },
                )

        # Content creator intents
        if any(k in lower for k in ["thumbnail", "cover card", "title card"]):
            title = self._extract_quoted(user_text) or "BUILD YOUR OWN AI AGENT"
            add_call(
                "create_thumbnail_card",
                {
                    "title": title,
                    "subtitle": "DEV + CREATOR WORKFLOW AUTOMATION",
                    "output_path": "media/thumbnail.png",
                },
            )

        if any(k in lower for k in ["voiceover", "voice over", "narration", "tts", "speak"]):
            narration = (
                self._extract_quoted(user_text)
                or "Welcome back builders. Today we are automating our developer and editing workflow with AGENT #."
            )
            add_call(
                "generate_voiceover",
                {"text": narration, "output_path": "media/voiceover.mp3"},
            )

        if any(k in lower for k in ["script", "hook", "youtube", "outline"]):
            topic = self._extract_quoted(user_text) or user_text.strip()[:90]
            add_call(
                "create_script_outline",
                {
                    "topic": topic,
                    "format": "shorts" if "short" in lower or "reel" in lower else "youtube",
                    "output_path": "scripts/latest_script.md",
                },
            )

        # Workflow, tasks & memory intents
        if any(k in lower for k in ["remember", "save memory", "preference", "brand"]):
            add_call(
                "save_memory",
                {
                    "key": "creator_preferences",
                    "value": user_text.strip(),
                    "category": "preferences",
                },
            )
        if any(k in lower for k in ["recall", "what do you remember", "memory"]):
            add_call("recall_memory", {"query": ""})

        if any(k in lower for k in ["workflow", "pipeline"]):
            if any(k in lower for k in ["save", "create", "add"]):
                add_call(
                    "save_workflow",
                    {
                        "name": "Shorts Studio Pipeline",
                        "description": "Generate demo clip, reframe to 9:16 vertical Shorts, and create thumbnail card",
                        "steps": [
                            {
                                "tool": "create_demo_video",
                                "arguments": {"output_path": "media/pipeline_raw.mp4", "duration_seconds": 6, "title": "SHORTS PIPELINE"},
                            },
                            {
                                "tool": "reframe_shorts_9_16",
                                "arguments": {"input_path": "media/pipeline_raw.mp4", "output_path": "media/pipeline_shorts.mp4", "mode": "blur_bg"},
                            },
                            {
                                "tool": "create_thumbnail_card",
                                "arguments": {"title": "AUTOMATED SHORTS", "subtitle": "BUILT WITH AGENT #", "output_path": "media/pipeline_thumb.png"},
                            },
                        ],
                    },
                )
            elif "run" in lower:
                add_call("list_workflows", {})
            else:
                add_call("list_workflows", {})

        if any(k in lower for k in ["task", "todo", "sprint", "board"]):
            if any(k in lower for k in ["add", "create", "new"]):
                if "3 tasks" in lower:
                    for t_title, cat in [
                        ("Record 45s coding demo walkthrough", "content"),
                        ("Reframe clip to 9:16 Shorts + burn captions", "editing"),
                        ("Ship FastAPI multi-LLM router unit tests", "dev"),
                    ]:
                        add_call("manage_tasks", {"action": "create", "title": t_title, "category": cat, "priority": "high"})
                else:
                    add_call(
                        "manage_tasks",
                        {
                            "action": "create",
                            "title": self._extract_quoted(user_text) or "New creator workflow task",
                            "category": "general",
                            "priority": "medium",
                        },
                    )
            else:
                add_call("manage_tasks", {"action": "list"})

        # Dev intents
        if any(k in lower for k in ["list file", "workspace", "folders", "what's in", "what is in"]):
            add_call("list_files", {"path": "."})
        if any(k in lower for k in ["git status", "git diff", "git"]):
            add_call("git_status_diff", {})
        if any(k in lower for k in ["search code", "find todo", "grep", "search the workspace"]):
            q = self._extract_quoted(user_text) or ("TODO" if "todo" in lower else "def ")
            add_call("search_code", {"query": q})
        if "read" in lower and self._extract_path(user_text):
            add_call("read_file", {"path": self._extract_path(user_text)})

        if planned:
            return LLMResponse(
                provider="local",
                model="forgepilot-local-orchestrator",
                content="",
                tool_calls=planned,
                latency_ms=int((time.perf_counter() - t0) * 1000),
            )

        # General welcome/capability response if no specific tool trigger matched
        return LLMResponse(
            provider="local",
            model="forgepilot-local-orchestrator",
            content=(
                "I'm **AGENT #**, your personal developer & content-creator AI agent — currently running in "
                "**Local Studio Runner** mode (no cloud LLM API keys configured yet).\n\n"
                "You can already test real local tools right now, for example:\n"
                "- **Video & Editing:** *\"Create a 6-second demo video, reframe it to 9:16 Shorts, and generate a thumbnail card\"*\n"
                "- **Content & Voiceover:** *\"Write a Shorts script about AI agents\"* or *\"Generate a voiceover saying 'Hello builders'\"*\n"
                "- **Dev Workspace:** *\"List workspace files and check git status\"*\n"
                "- **Workflows & Tasks:** *\"Add 3 tasks to my sprint board and save a Shorts workflow\"*\n\n"
                "Open **Settings** (top-right) to add your **Gemini**, **OpenAI**, and/or **Anthropic** API keys — "
                "AGENT # will automatically combine them using **Tri-Core Auto Routing** or **Tri-Core Ensemble** mode."
            ),
            tool_calls=[],
            latency_ms=int((time.perf_counter() - t0) * 1000),
        )
