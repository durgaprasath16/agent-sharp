"""Unified data structures shared across Gemini, OpenAI, Anthropic, OpenAI-compatible, and Local adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class TokenUsage:
    """Normalized token usage and estimated USD cost for an LLM call."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "estimated_cost_usd": round(self.estimated_cost_usd, 6),
        }


@dataclass
class ToolDef:
    """Provider-agnostic tool schema definition (JSON Schema for parameters)."""

    name: str
    description: str
    category: str  # "dev" | "media" | "content" | "workflow" | "mcp"
    parameters: Dict[str, Any]
    permission: str = "READ"  # "READ" | "WRITE" | "DANGEROUS"


@dataclass
class ToolCall:
    """Normalized tool invocation requested by an LLM."""

    id: str
    name: str
    arguments: Dict[str, Any]


@dataclass
class ChatMessage:
    """Normalized conversation turn supporting assistant tool calls and tool outputs."""

    role: str  # "system" | "user" | "assistant" | "tool"
    content: str = ""
    tool_calls: List[ToolCall] = field(default_factory=list)
    tool_call_id: Optional[str] = None
    tool_name: Optional[str] = None


@dataclass
class LLMResponse:
    """Normalized response from any LLM provider."""

    provider: str
    model: str
    content: str = ""
    tool_calls: List[ToolCall] = field(default_factory=list)
    routing_reason: str = ""
    complexity: str = "medium"
    latency_ms: int = 0
    usage: TokenUsage = field(default_factory=TokenUsage)
    ensemble_notes: List[Dict[str, str]] = field(default_factory=list)
