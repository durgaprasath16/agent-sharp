"""Token estimation and per-model USD cost tracking for AgentSharp sessions."""

from __future__ import annotations

from typing import Dict, Tuple

from app.llm.types import TokenUsage


# USD per 1,000,000 tokens: (input_per_1m, output_per_1m)
MODEL_PRICING_PER_1M: Dict[str, Tuple[float, float]] = {
    # Google Gemini
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-helium": (0.30, 1.20),
    "gemini-4-neon": (1.50, 8.00),
    "gemini-4-carbon": (3.00, 15.00),
    # OpenAI
    "gpt-6-luna": (0.25, 1.00),
    "gpt-6.1-terra": (1.00, 5.00),
    "gpt-6.2-sol": (2.00, 10.00),
    "gpt-6.3-astra": (8.00, 40.00),
    # Anthropic Claude
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-6": (2.00, 10.00),
    "claude-opus-5-6": (4.00, 20.00),
    "claude-fable-5-2": (8.00, 40.00),
    # Local / offline
    "forgepilot-local-orchestrator": (0.0, 0.0),
}


def estimate_tokens(text: str) -> int:
    """Fast heuristic (~4 chars per token) used when a provider omits token counts."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def calculate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Compute estimated USD cost from model name and token counts."""
    key = (model or "").strip().lower()
    if key in MODEL_PRICING_PER_1M:
        in_rate, out_rate = MODEL_PRICING_PER_1M[key]
    else:
        # Match by prefix for dated snapshots or custom OpenAI-compatible aliases
        in_rate, out_rate = (0.0, 0.0)
        for known, rates in MODEL_PRICING_PER_1M.items():
            if key.startswith(known):
                in_rate, out_rate = rates
                break
    return round((prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000.0, 6)


def build_usage(model: str, prompt_tokens: int, completion_tokens: int) -> TokenUsage:
    pt = max(0, int(prompt_tokens))
    ct = max(0, int(completion_tokens))
    return TokenUsage(
        prompt_tokens=pt,
        completion_tokens=ct,
        total_tokens=pt + ct,
        estimated_cost_usd=calculate_cost_usd(model, pt, ct),
    )


def format_usage_line(usage: Dict[str, object]) -> str:
    """Format a compact terminal/UI usage summary line."""
    pt = int(usage.get("prompt_tokens", 0) or 0)
    ct = int(usage.get("completion_tokens", 0) or 0)
    tt = int(usage.get("total_tokens", pt + ct) or (pt + ct))
    cost = float(usage.get("estimated_cost_usd", 0.0) or 0.0)
    return f"Tokens: {tt:,} (in: {pt:,}, out: {ct:,}) | Est. Cost: ${cost:.5f}"
