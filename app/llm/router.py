"""Multi-Model Complexity Router & Ensemble unifying Anthropic, OpenAI, Gemini, and OpenAI-compatible APIs."""

from __future__ import annotations

import asyncio
import inspect
import time
from typing import Dict, List, Optional, Tuple

from app.config import Settings
from app.llm.adapters import (
    AnthropicAdapter,
    BaseLLMAdapter,
    GeminiAdapter,
    LocalOrchestratorAdapter,
    OpenAIAdapter,
    OpenAICompatibleAdapter,
)
from app.llm.types import ChatMessage, LLMResponse, ToolDef
from app.skills import SkillPack


async def _invoke_adapter(
    adapter: BaseLLMAdapter,
    messages: List[ChatMessage],
    tools: List[ToolDef],
    settings: Settings,
    temperature: float = 0.3,
    model_override: Optional[str] = None,
) -> LLMResponse:
    sig = inspect.signature(adapter.generate)
    if "model_override" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    ):
        return await adapter.generate(
            messages, tools, settings, temperature=temperature, model_override=model_override
        )
    return await adapter.generate(messages, tools, settings, temperature=temperature)


class TriCoreRouter:
    """Routes tasks by complexity (easy/medium/hard) and domain across multiple LLM providers with automatic failover."""

    def __init__(self) -> None:
        self.adapters: Dict[str, BaseLLMAdapter] = {
            "gemini": GeminiAdapter(),
            "openai": OpenAIAdapter(),
            "anthropic": AnthropicAdapter(),
            "openai_compat": OpenAICompatibleAdapter(),
            "local": LocalOrchestratorAdapter(),
        }

    def configured_cloud_providers(self, settings: Settings) -> List[str]:
        return [
            name
            for name in ("anthropic", "gemini", "openai", "openai_compat")
            if self.adapters[name].is_configured(settings)
        ]

    @staticmethod
    def classify_complexity(user_prompt: str) -> Tuple[str, str]:
        """Classify task complexity into 'easy', 'medium', or 'hard' for cost-optimal model tier selection."""
        text = (user_prompt or "").strip().lower()
        words = text.split()

        hard_keywords = (
            "architecture", "architect", "refactor", "redesign", "migrate", "security audit",
            "vulnerability", "debug", "root cause", "race condition", "deadlock", "concurrency",
            "distributed", "optimize performance", "memory leak", "multi-file", "end-to-end system",
            "design pattern", "production-ready", "scalability", "incident", "postmortem",
        )
        easy_keywords = (
            "read file", "read ", "list file", "list workspace", "show ", "explain",
            "what is", "what does", "summarize", "typo", "rename", "small fix",
            "quick fix", "check git", "git status", "format", "comment", "docstring",
        )

        hard_hits = sum(1 for kw in hard_keywords if kw in text)
        easy_hits = sum(1 for kw in easy_keywords if kw in text)

        if hard_hits >= 1 or len(words) >= 65:
            return (
                "hard",
                "High-complexity task (architecture/debugging/refactor) -> flagship model tier",
            )
        if easy_hits >= 1 and len(words) <= 22:
            return (
                "easy",
                "Lightweight task (read/explain/small fix) -> fast & low-cost model tier",
            )
        return (
            "medium",
            "Standard multi-step task -> balanced model tier",
        )

    @staticmethod
    def classify_task(user_prompt: str, skill: SkillPack) -> Tuple[str, List[str], str]:
        """Determine the task domain and ideal provider priority across Anthropic, OpenAI, Gemini, and OpenAI-compatible."""
        text = user_prompt.lower()

        code_score = sum(
            1
            for kw in (
                "code", "bug", "debug", "refactor", "python", "fastapi", "typescript",
                "react", "git", "test", "pytest", "function", "class", "api", "sql",
                "architecture", "review", "fix", "error", "script",
            )
            if kw in text
        )
        media_score = sum(
            1
            for kw in (
                "video", "ffmpeg", "trim", "cut", "merge", "reframe", "9:16", "shorts",
                "reels", "subtitle", "srt", "audio", "voiceover", "thumbnail", "edit",
                "clip", "caption", "music", "render", "1080p",
            )
            if kw in text
        )
        workflow_score = sum(
            1
            for kw in (
                "workflow", "pipeline", "automate", "schedule", "task", "board",
                "checklist", "batch", "steps", "memory", "remind", "plan", "organize",
            )
            if kw in text
        )

        if code_score > media_score and code_score >= workflow_score and code_score > 0:
            return (
                "engineering",
                ["anthropic", "openai", "gemini", "openai_compat"],
                "Code & architecture task -> prioritizing Anthropic Claude, then OpenAI, then Gemini",
            )
        if media_score >= code_score and media_score >= workflow_score and media_score > 0:
            return (
                "media_creator",
                ["gemini", "anthropic", "openai", "openai_compat"],
                "Video & creative production task -> prioritizing Google Gemini, then Anthropic, then OpenAI",
            )
        if workflow_score > 0:
            return (
                "automation",
                ["openai", "gemini", "anthropic", "openai_compat"],
                "Structured workflow automation -> prioritizing OpenAI, then Gemini, then Anthropic",
            )

        base_order = list(skill.preferred_providers)
        if "openai_compat" not in base_order:
            base_order.append("openai_compat")
        return (
            skill.id,
            base_order,
            f"Skill '{skill.name}' routing profile -> {' -> '.join(base_order)}",
        )

    @staticmethod
    def _merge_fallback_order(primary_order: List[str], settings: Settings) -> List[str]:
        merged: List[str] = []
        for p in [*primary_order, *settings.routing_fallback_order]:
            if p not in merged:
                merged.append(p)
        return merged

    async def route_and_generate(
        self,
        messages: List[ChatMessage],
        tools: List[ToolDef],
        settings: Settings,
        mode: str,
        skill: SkillPack,
        allow_ensemble: bool = True,
    ) -> LLMResponse:
        """Execute LLM call under mode: 'auto' | 'ensemble' | 'gemini' | 'openai' | 'anthropic' | 'openai_compat' | 'local'."""
        latest_user = next(
            (m.content for m in reversed(messages) if m.role == "user"),
            "",
        )
        mode = (mode or "auto").lower().strip()
        complexity, complexity_reason = self.classify_complexity(latest_user)

        # Direct single-provider modes
        if mode in ("gemini", "openai", "anthropic", "openai_compat", "local"):
            adapter = self.adapters[mode]
            if not adapter.is_configured(settings):
                fallback = await self.adapters["local"].generate(messages, tools, settings)
                fallback.complexity = complexity
                fallback.routing_reason = (
                    f"Requested '{mode}' is not configured yet -> gracefully fell back to Local Studio Runner."
                )
                return fallback
            model_name = (
                settings.get_model_for_tier(mode, complexity)
                if mode != "local"
                else "forgepilot-local-orchestrator"
            )
            try:
                resp = await _invoke_adapter(
                    adapter, messages, tools, settings, model_override=model_name
                )
                resp.complexity = complexity
                resp.routing_reason = f"Direct mode ({complexity}) -> {mode} ({resp.model})"
                return resp
            except Exception as exc:
                return await self._failover_after_error(
                    failed_provider=mode,
                    error_msg=str(exc),
                    messages=messages,
                    tools=tools,
                    settings=settings,
                    complexity=complexity,
                    order=[p for p in settings.routing_fallback_order if p != mode],
                )

        # Compute optimal priority order for 'auto' and 'ensemble'
        _, priority_order, base_reason = self.classify_task(latest_user, skill)
        full_order = self._merge_fallback_order(priority_order, settings)
        configured = [p for p in full_order if p in self.adapters and self.adapters[p].is_configured(settings)]

        if not configured:
            resp = await self.adapters["local"].generate(messages, tools, settings)
            resp.complexity = complexity
            resp.routing_reason = (
                f"ModelRouter ({complexity}) -> No cloud keys configured; running Local Studio Runner."
            )
            return resp

        # Tri-Core Ensemble Mode (combine responses from configured providers when >= 2)
        if mode == "ensemble" and allow_ensemble and len(configured) >= 2:
            return await self._run_ensemble(
                configured=configured,
                messages=messages,
                tools=tools,
                settings=settings,
                complexity=complexity,
                base_reason=base_reason,
            )

        # Complexity-aware Auto Mode with automatic failover
        errors: List[str] = []
        for idx, provider_name in enumerate(configured):
            tier_model = settings.get_model_for_tier(provider_name, complexity)
            try:
                resp = await _invoke_adapter(
                    self.adapters[provider_name], messages, tools, settings, model_override=tier_model
                )
                resp.complexity = complexity
                if idx == 0:
                    resp.routing_reason = (
                        f"ModelRouter [{complexity}]: {complexity_reason}; {base_reason} -> {provider_name} ({resp.model})"
                    )
                else:
                    resp.routing_reason = (
                        f"Tri-Core Failover [{complexity}] -> {provider_name} ({resp.model}) after errors: {'; '.join(errors)}"
                    )
                return resp
            except Exception as exc:
                errors.append(f"{provider_name}: {type(exc).__name__}")

        fallback = await self.adapters["local"].generate(messages, tools, settings)
        fallback.complexity = complexity
        fallback.routing_reason = (
            f"All cloud providers failed ({'; '.join(errors)}) -> fell back to Local Studio Runner."
        )
        return fallback

    async def _failover_after_error(
        self,
        failed_provider: str,
        error_msg: str,
        messages: List[ChatMessage],
        tools: List[ToolDef],
        settings: Settings,
        complexity: str,
        order: List[str],
    ) -> LLMResponse:
        errors = [f"{failed_provider}: {error_msg[:120]}"]
        for p in order:
            if p not in self.adapters or not self.adapters[p].is_configured(settings):
                continue
            tier_model = settings.get_model_for_tier(p, complexity)
            try:
                resp = await _invoke_adapter(
                    self.adapters[p], messages, tools, settings, model_override=tier_model
                )
                resp.complexity = complexity
                resp.routing_reason = f"Recovered via {p} ({resp.model}) after {failed_provider} error"
                return resp
            except Exception as exc:
                errors.append(f"{p}: {str(exc)[:120]}")

        fallback = await self.adapters["local"].generate(messages, tools, settings)
        fallback.complexity = complexity
        fallback.routing_reason = (
            f"Cloud call failed ({'; '.join(errors)}) -> fell back to Local Studio Runner."
        )
        return fallback

    async def _run_ensemble(
        self,
        configured: List[str],
        messages: List[ChatMessage],
        tools: List[ToolDef],
        settings: Settings,
        complexity: str,
        base_reason: str,
    ) -> LLMResponse:
        t0 = time.perf_counter()
        lead = configured[0]
        advisors = configured[1:]

        async def _safe_call(provider: str, call_tools: List[ToolDef]) -> Tuple[str, LLMResponse | None, str]:
            tier_model = settings.get_model_for_tier(provider, complexity)
            try:
                res = await _invoke_adapter(
                    self.adapters[provider], messages, call_tools, settings, model_override=tier_model
                )
                return provider, res, ""
            except Exception as exc:
                return provider, None, str(exc)

        tasks = [_safe_call(lead, tools)] + [_safe_call(p, []) for p in advisors]
        results = await asyncio.gather(*tasks)

        lead_resp = results[0][1]
        if lead_resp is None:
            for prov, res, _ in results[1:]:
                if res is not None:
                    res.complexity = complexity
                    res.routing_reason = f"Tri-Core Ensemble failover -> {prov}"
                    return res
            fallback = await self.adapters["local"].generate(messages, tools, settings)
            fallback.complexity = complexity
            fallback.routing_reason = "Tri-Core Ensemble: all providers failed -> Local Studio Runner."
            return fallback

        if lead_resp.tool_calls:
            lead_resp.complexity = complexity
            lead_resp.routing_reason = (
                f"Tri-Core Ensemble ({' + '.join(configured)}): {lead} executing tool plan first"
            )
            return lead_resp

        notes: List[Dict[str, str]] = [
            {"provider": lead_resp.provider, "model": lead_resp.model, "excerpt": lead_resp.content[:500]}
        ]
        advisor_sections: List[str] = []
        for prov, res, _ in results[1:]:
            if res and res.content:
                notes.append({"provider": prov, "model": res.model, "excerpt": res.content[:500]})
                advisor_sections.append(f"### Perspective from {prov.upper()} ({res.model})\n{res.content}")

        if not advisor_sections:
            lead_resp.complexity = complexity
            lead_resp.routing_reason = f"Tri-Core Ensemble ({lead} active)"
            lead_resp.ensemble_notes = notes
            return lead_resp

        synth_messages = [
            ChatMessage(
                role="system",
                content=(
                    "You are the Tri-Core Synthesizer combining insights from multiple LLMs. "
                    "Produce ONE unified, accurate, well-structured final answer that merges the best ideas "
                    "and eliminates contradictions. Do not mention prompt boilerplate."
                ),
            ),
            ChatMessage(
                role="user",
                content=(
                    f"## Primary Draft ({lead.upper()})\n{lead_resp.content}\n\n"
                    + "\n\n".join(advisor_sections)
                    + "\n\nSynthesize the strongest combined final response for the user."
                ),
            ),
        ]
        try:
            lead_tier_model = settings.get_model_for_tier(lead, complexity)
            synth_resp = await _invoke_adapter(
                self.adapters[lead], synth_messages, [], settings, temperature=0.2, model_override=lead_tier_model
            )
            synth_resp.provider = f"tri-core ({'+'.join(p['provider'] for p in notes)})"
            synth_resp.model = f"synth:{lead_resp.model}"
            synth_resp.complexity = complexity
            synth_resp.latency_ms = int((time.perf_counter() - t0) * 1000)
            synth_resp.routing_reason = (
                f"Tri-Core Ensemble [{complexity}] synthesized {len(notes)} LLMs ({', '.join(p['provider'] for p in notes)}). {base_reason}"
            )
            synth_resp.ensemble_notes = notes
            return synth_resp
        except Exception:
            lead_resp.complexity = complexity
            lead_resp.ensemble_notes = notes
            lead_resp.routing_reason = f"Tri-Core Ensemble ({lead} primary + {len(advisor_sections)} advisor notes)"
            return lead_resp


# Friendly alias matching AgentSharp naming
ModelRouter = TriCoreRouter
