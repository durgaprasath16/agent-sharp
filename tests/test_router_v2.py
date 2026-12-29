"""Phase 5 tests for Multi-Model Complexity Router, config.json, OpenAI-compatible adapter, and usage/cost tracking."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest
from fastapi.testclient import TestClient

from app.config import Settings, load_agentsharp_config
from app.llm.adapters import BaseLLMAdapter, OpenAICompatibleAdapter
from app.llm.router import ModelRouter, TriCoreRouter
from app.llm.types import ChatMessage, LLMResponse, TokenUsage, ToolDef
from app.llm.usage import build_usage, calculate_cost_usd, estimate_tokens, format_usage_line
from app.main import create_app
from app.skills import get_skill
from app.storage import Storage


class MockTierAdapter(BaseLLMAdapter):
    def __init__(self, name: str, *, fail_with: Optional[str] = None) -> None:
        self.provider_name = name
        self.fail_with = fail_with
        self.calls: List[Optional[str]] = []

    def is_configured(self, settings: Settings) -> bool:
        return True

    async def generate(
        self,
        messages: List[ChatMessage],
        tools: List[ToolDef],
        settings: Settings,
        temperature: float = 0.3,
        model_override: Optional[str] = None,
    ) -> LLMResponse:
        self.calls.append(model_override)
        if self.fail_with:
            raise RuntimeError(self.fail_with)
        model = model_override or f"{self.provider_name}-default"
        return LLMResponse(
            provider=self.provider_name,
            model=model,
            content=f"Handled by {self.provider_name}:{model}",
            usage=build_usage(model, 500, 200),
        )


def test_complexity_classification_tiers():
    easy_level, _ = TriCoreRouter.classify_complexity("Explain what main.py does")
    assert easy_level == "easy"

    med_level, _ = TriCoreRouter.classify_complexity(
        "Update the settings endpoint to return model tiers and add validation for empty fields"
    )
    assert med_level == "medium"

    hard_level, _ = TriCoreRouter.classify_complexity(
        "Refactor the multi-provider architecture to fix a race condition deadlock and redesign security"
    )
    assert hard_level == "hard"


def test_agentsharp_config_json_loading_without_hardcoded_keys(tmp_path: Path, monkeypatch):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(
        json.dumps(
            {
                "models": {
                    "anthropic": "claude-sonnet-5-6",
                    "openai": "gpt-6.2-sol",
                    "gemini": "gemini-helium",
                },
                "providers": {
                    "openai_compat": {
                        "base_url": "http://127.0.0.1:11434/v1",
                        "model": "qwen2.5-coder:14b",
                        "api_key_env": "MY_LOCAL_COMPAT_KEY",
                    }
                },
                "routing": {
                    "fallback_order": ["openai", "anthropic", "openai_compat"],
                    "tiers": {
                        "anthropic": {
                            "easy": "claude-haiku-5-5",
                            "medium": "claude-sonnet-5-6",
                            "hard": "claude-opus-5-6",
                        }
                    },
                },
                "sandbox": {
                    "docker": True,
                    "docker_image": "python:3.12-alpine",
                },
                "mcp_servers": {
                    "local_fs": {"transport": "stdio", "command": "python3", "args": ["-V"]}
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("MY_LOCAL_COMPAT_KEY", "compat-env-secret")

    loaded = load_agentsharp_config(cfg_file)
    assert loaded["routing"]["fallback_order"] == ["openai", "anthropic", "openai_compat"]

    cfg = Settings(
        workspace_dir=tmp_path / "ws",
        db_path=tmp_path / "data" / "app.db",
        config_path=cfg_file,
        access_token="tok-123",
    )
    assert cfg.openai_compat_base_url == "http://127.0.0.1:11434/v1"
    assert cfg.openai_compat_model == "qwen2.5-coder:14b"
    assert cfg.get_provider_key("openai_compat") == "compat-env-secret"
    assert cfg.docker_sandbox is True
    assert cfg.docker_image == "python:3.12-alpine"
    assert "local_fs" in cfg.mcp_servers
    assert cfg.get_model_for_tier("anthropic", "easy") == "claude-haiku-5-5"
    assert cfg.get_model_for_tier("anthropic", "hard") == "claude-opus-5-6"
    assert cfg.provider_availability()["openai_compat"]["configured"] is True


@pytest.mark.asyncio
async def test_model_router_routes_by_complexity_and_fails_over(tmp_path: Path):
    cfg = Settings(
        workspace_dir=tmp_path / "ws",
        db_path=tmp_path / "data" / "router.db",
        access_token="tok-router",
    )
    cfg.routing_fallback_order = ["anthropic", "openai", "openai_compat"]

    router = ModelRouter()
    anth = MockTierAdapter("anthropic", fail_with="HTTP 429 rate limit exceeded")
    oai = MockTierAdapter("openai")
    compat = MockTierAdapter("openai_compat")
    router.adapters["anthropic"] = anth
    router.adapters["openai"] = oai
    router.adapters["openai_compat"] = compat
    router.adapters["gemini"] = MockTierAdapter("gemini", fail_with="down")

    # 1. Hard task: anthropic rate-limits -> automatically falls over to openai hard tier
    resp_hard = await router.route_and_generate(
        messages=[ChatMessage(role="user", content="Refactor the architecture and fix the concurrency deadlock")],
        tools=[],
        settings=cfg,
        mode="auto",
        skill=get_skill("dev_architect"),
    )
    assert resp_hard.provider == "openai"
    assert resp_hard.complexity == "hard"
    assert resp_hard.model == cfg.get_model_for_tier("openai", "hard")
    assert "Failover" in resp_hard.routing_reason and "after errors" in resp_hard.routing_reason
    assert resp_hard.usage.total_tokens == 700
    assert resp_hard.usage.estimated_cost_usd > 0

    # 2. Easy task directly picks cheap/fast model
    anth.fail_with = None
    resp_easy = await router.route_and_generate(
        messages=[ChatMessage(role="user", content="Explain hello.py")],
        tools=[],
        settings=cfg,
        mode="auto",
        skill=get_skill("dev_architect"),
    )
    assert resp_easy.complexity == "easy"
    assert resp_easy.model == cfg.get_model_for_tier(resp_easy.provider, "easy")

    # 3. Direct OpenAI-compatible mode
    resp_compat = await router.route_and_generate(
        messages=[ChatMessage(role="user", content="Summarize README.md")],
        tools=[],
        settings=cfg,
        mode="openai_compat",
        skill=get_skill("dev_architect"),
    )
    assert resp_compat.provider == "openai_compat"


def test_openai_compat_adapter_availability_and_usage_helpers(tmp_path: Path):
    cfg = Settings(
        workspace_dir=tmp_path / "ws",
        db_path=tmp_path / "data" / "u.db",
        access_token="tok-u",
    )
    adapter = OpenAICompatibleAdapter()
    cfg.openai_compat_base_url = ""
    assert adapter.is_configured(cfg) is False
    cfg.openai_compat_base_url = "http://127.0.0.1:11434/v1"
    assert adapter.is_configured(cfg) is True

    assert estimate_tokens("") == 0
    assert estimate_tokens("abcdefgh") == 2
    cost = calculate_cost_usd("claude-sonnet-5-6", 1000, 500)
    assert cost > 0
    assert calculate_cost_usd("unknown-local-model", 1000, 500) == 0.0

    usage = build_usage("gpt-6.2-sol", 1000, 500)
    line = format_usage_line(usage.to_dict())
    assert "1,500" in line
    assert "$" in line


def test_session_usage_persistence_and_api_endpoint(tmp_path: Path):
    cfg = Settings(
        workspace_dir=tmp_path / "ws",
        db_path=tmp_path / "data" / "usage_api.db",
        access_token="tok-usage-api",
    )
    app = create_app(cfg)
    storage: Storage = app.state.storage
    sess = storage.create_session("Usage Test")

    storage.record_usage(
        session_id=sess["id"],
        provider="anthropic",
        model="claude-sonnet-5-6",
        complexity="medium",
        prompt_tokens=1200,
        completion_tokens=400,
        estimated_cost_usd=0.0064,
    )
    storage.record_usage(
        session_id=sess["id"],
        provider="openai",
        model="gpt-6-luna",
        complexity="easy",
        prompt_tokens=300,
        completion_tokens=100,
        estimated_cost_usd=0.000175,
    )

    client = TestClient(app, base_url="http://127.0.0.1:8000")
    headers = {"Authorization": "Bearer tok-usage-api"}

    res = client.get(f"/api/sessions/{sess['id']}/usage", headers=headers)
    assert res.status_code == 200
    body = res.json()
    assert body["usage"]["total_tokens"] == 2000
    assert body["usage"]["calls"] == 2
    assert len(body["usage"]["by_model"]) == 2
    assert "2,000" in body["formatted"]
