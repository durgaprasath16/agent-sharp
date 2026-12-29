"""Tri-Core Multi-LLM Router & Ensemble combining Gemini, OpenAI, and Anthropic."""

from __future__ import annotations

import asyncio
import time
from typing import Dict, List, Tuple

from app.config import Settings
from app.llm.adapters import (
    AnthropicAdapter,
    BaseLLMAdapter,
    GeminiAdapter,
    LocalOrchestratorAdapter,
    OpenAIAdapter,
)
from app.llm.types import ChatMessage, LLMResponse, ToolDef
from app.skills import SkillPack


class TriCoreRouter:
    """Routes across Gemini, OpenAI, and Anthropic with smart selection, failover, and ensemble."""

    def __init__(self) -> None:
        self.adapters: Dict[str, BaseLLMAdapter] = {
            "gemini": GeminiAdapter(),
            "openai": OpenAIAdapter(),
            "anthropic": AnthropicAdapter(),
            "local": LocalOrchestratorAdapter(),
        }

    def configured_cloud_providers(self, settings: Settings) -> List[str]:
        return [
            name
            for name in ("anthropic", "gemini", "openai")
            if self.adapters[name].is_configured(settings)
        ]

    @staticmethod
    def classify_task(user_prompt: str, skill: SkillPack) -> Tuple[str, List[str], str]:
        """Determine the task domain and ideal provider priority across Gemini, OpenAI, Anthropic."""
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
                ["anthropic", "openai", "gemini"],
                "Code & architecture task -> prioritizing Anthropic Claude, then OpenAI, then Gemini",
            )
        if media_score >= code_score and media_score >= workflow_score and media_score > 0:
            return (
                "media_creator",
                ["gemini", "anthropic", "openai"],
                "Video & creative production task -> prioritizing Google Gemini, then Anthropic, then OpenAI",
            )
        if workflow_score > 0:
            return (
                "automation",
                ["openai", "gemini", "anthropic"],
                "Structured workflow automation -> prioritizing OpenAI, then Gemini, then Anthropic",
            )

        return (
            skill.id,
            list(skill.preferred_providers),
            f"Skill '{skill.name}' routing profile -> {' -> '.join(skill.preferred_providers)}",
        )

    async def route_and_generate(
        self,
        messages: List[ChatMessage],
        tools: List[ToolDef],
        settings: Settings,
        mode: str,
        skill: SkillPack,
        allow_ensemble: bool = True,
    ) -> LLMResponse:
        """Execute LLM call under mode: 'auto' | 'ensemble' | 'gemini' | 'openai' | 'anthropic' | 'local'."""
        latest_user = next(
            (m.content for m in reversed(messages) if m.role == "user"),
            "",
        )
        mode = (mode or "auto").lower().strip()

        # Direct single-provider modes
        if mode in ("gemini", "openai", "anthropic", "local"):
            adapter = self.adapters[mode]
            if not adapter.is_configured(settings):
                # Graceful fallback to local instead of hard crashing
                fallback = await self.adapters["local"].generate(messages, tools, settings)
                fallback.routing_reason = (
                    f"Requested '{mode}' is not configured yet -> gracefully fell back to Local Studio Runner."
                )
                return fallback
            try:
                resp = await adapter.generate(messages, tools, settings)
                resp.routing_reason = f"Direct mode -> {mode} ({resp.model})"
                return resp
            except Exception as exc:
                # Failover to any other configured cloud provider, then local
                return await self._failover_after_error(
                    failed_provider=mode,
                    error_msg=str(exc),
                    messages=messages,
                    tools=tools,
                    settings=settings,
                    order=[p for p in ("anthropic", "gemini", "openai") if p != mode],
                )

        # Compute optimal priority order for 'auto' and 'ensemble'
        _, priority_order, base_reason = self.classify_task(latest_user, skill)
        configured = [p for p in priority_order if self.adapters[p].is_configured(settings)]

        if not configured:
            resp = await self.adapters["local"].generate(messages, tools, settings)
            resp.routing_reason = (
                "Tri-Core Router -> No cloud keys configured; running Local Studio Runner with real tools."
            )
            return resp

        # Tri-Core Ensemble Mode (combine responses from all configured cloud providers when >= 2)
        if mode == "ensemble" and allow_ensemble and len(configured) >= 2:
            return await self._run_ensemble(
                configured=configured,
                messages=messages,
                tools=tools,
                settings=settings,
                base_reason=base_reason,
            )

        # Tri-Core Auto Mode with automatic failover
        errors: List[str] = []
        for idx, provider_name in enumerate(configured):
            try:
                resp = await self.adapters[provider_name].generate(messages, tools, settings)
                if idx == 0:
                    resp.routing_reason = f"Tri-Core Auto: {base_reason} (selected {provider_name})"
                else:
                    resp.routing_reason = (
                        f"Tri-Core Failover -> {provider_name} after errors: {'; '.join(errors)}"
                    )
                return resp
            except Exception as exc:
                errors.append(f"{provider_name}: {type(exc).__name__}")

        # All configured cloud providers failed -> graceful local fallback
        fallback = await self.adapters["local"].generate(messages, tools, settings)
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
        order: List[str],
    ) -> LLMResponse:
        errors = [f"{failed_provider}: {error_msg[:120]}"]
        for p in order:
            if not self.adapters[p].is_configured(settings):
                continue
            try:
                resp = await self.adapters[p].generate(messages, tools, settings)
                resp.routing_reason = f"Recovered via {p} after {failed_provider} error"
                return resp
            except Exception as exc:
                errors.append(f"{p}: {str(exc)[:120]}")

        fallback = await self.adapters["local"].generate(messages, tools, settings)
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
        base_reason: str,
    ) -> LLMResponse:
        """Combine Gemini + OpenAI + Anthropic:
        1. Lead provider runs with tools; if it emits tool calls, execute tools first cleanly.
        2. Advisory providers contribute parallel perspectives without duplicate side-effect tool calls.
        3. Lead provider synthesizes the strongest combined answer.
        """
        t0 = time.perf_counter()
        lead = configured[0]
        advisors = configured[1:]

        # Step 1: Run lead with tools and advisors in parallel (advisors run read-only without tools)
        async def _safe_call(provider: str, call_tools: List[ToolDef]) -> Tuple[str, LLMResponse | None, str]:
            try:
                res = await self.adapters[provider].generate(messages, call_tools, settings)
                return provider, res, ""
            except Exception as exc:
                return provider, None, str(exc)

        tasks = [_safe_call(lead, tools)] + [_safe_call(p, []) for p in advisors]
        results = await asyncio.gather(*tasks)

        lead_resp = results[0][1]
        if lead_resp is None:
            # Lead failed — pick first successful advisor
            for prov, res, _ in results[1:]:
                if res is not None:
                    res.routing_reason = f"Tri-Core Ensemble failover -> {prov}"
                    return res
            fallback = await self.adapters["local"].generate(messages, tools, settings)
            fallback.routing_reason = "Tri-Core Ensemble: all providers failed -> Local Studio Runner."
            return fallback

        # If the lead provider wants to run tools first, execute those tools before final synthesis
        if lead_resp.tool_calls:
            lead_resp.routing_reason = (
                f"Tri-Core Ensemble ({' + '.join(configured)}): {lead} executing tool plan first"
            )
            return lead_resp

        # Collect multi-model drafts for synthesis
        notes: List[Dict[str, str]] = [
            {"provider": lead_resp.provider, "model": lead_resp.model, "excerpt": lead_resp.content[:500]}
        ]
        advisor_sections: List[str] = []
        for prov, res, err in results[1:]:
            if res and res.content:
                notes.append({"provider": prov, "model": res.model, "excerpt": res.content[:500]})
                advisor_sections.append(f"### Perspective from {prov.upper()} ({res.model})\n{res.content}")

        if not advisor_sections:
            lead_resp.routing_reason = f"Tri-Core Ensemble ({lead} active)"
            lead_resp.ensemble_notes = notes
            return lead_resp

        # Synthesize combined final response using lead provider
        synth_messages = [
            ChatMessage(
                role="system",
                content=(
                    "You are the Tri-Core Synthesizer combining insights from Gemini, OpenAI, and Anthropic. "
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
            synth_resp = await self.adapters[lead].generate(synth_messages, [], settings, temperature=0.2)
            synth_resp.provider = f"tri-core ({'+'.join(p['provider'] for p in notes)})"
            synth_resp.model = f"synth:{lead_resp.model}"
            synth_resp.latency_ms = int((time.perf_counter() - t0) * 1000)
            synth_resp.routing_reason = (
                f"Tri-Core Ensemble synthesized {len(notes)} LLMs ({', '.join(p['provider'] for p in notes)}). {base_reason}"
            )
            synth_resp.ensemble_notes = notes
            return synth_resp
        except Exception:
            lead_resp.ensemble_notes = notes
            lead_resp.routing_reason = f"Tri-Core Ensemble ({lead} primary + {len(advisor_sections)} advisor notes)"
            return lead_resp
