"""Unified data structures shared across Gemini, OpenAI, Anthropic, and Local adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ToolDef:
    """Provider-agnostic tool schema definition (JSON Schema for parameters)."""

    name: str
    description: str
    category: str  # "dev" | "media" | "content" | "workflow"
    parameters: Dict[str, Any]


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
    latency_ms: int = 0
    ensemble_notes: List[Dict[str, str]] = field(default_factory=list)
