"""Tests for mocked OpenAI/Anthropic/OpenAI-Compat adapters, Router failover/ensemble edge cases, semantic memory recall, token streaming, CLI --resume, Web UI v2 parity, and CI/Docker artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest
from fastapi.testclient import TestClient

import cli
from app.agent import ForgePilotAgent
from app.config import BASE_DIR, Settings
from app.llm.adapters import (
    AnthropicAdapter,
    BaseLLMAdapter,
    OpenAIAdapter,
    OpenAICompatibleAdapter,
)
from app.llm.router import TriCoreRouter
from app.llm.types import ChatMessage, LLMResponse, ToolCall, ToolDef
from app.llm.usage import build_usage
from app.main import create_app
from app.memory_store import LongTermMemoryEngine
from app.skills import get_skill
from app.storage import Storage
from app.tools.registry import ToolRegistry


class FlexibleStubAdapter(BaseLLMAdapter):
    def __init__(
        self,
        name: str,
        *,
        configured: bool = True,
        fail: bool = False,
        fail_on_call: Optional[int] = None,
        tool_calls: Optional[List[ToolCall]] = None,
        content: str = "ok",
    ) -> None:
        self.provider_name = name
        self._configured = configured
        self._fail = fail
        self._fail_on_call = fail_on_call
        self._tool_calls = tool_calls or []
        self._content = content
        self.call_count = 0

    def is_configured(self, settings: Settings) -> bool:
        return self._configured

    async def generate(
        self,
        messages: List[ChatMessage],
        tools: List[ToolDef],
        settings: Settings,
        temperature: float = 0.3,
        model_override: Optional[str] = None,
    ) -> LLMResponse:
        self.call_count += 1
        if self._fail or (self._fail_on_call is not None and self.call_count == self._fail_on_call):
            raise RuntimeError(f"{self.provider_name} 429 rate limited")
        model = model_override or f"{self.provider_name}-model"
        return LLMResponse(
            provider=self.provider_name,
            model=model,
            content=f"{self._content} ({self.provider_name})",
            tool_calls=list(self._tool_calls),
            usage=build_usage(model, 250, 120),
        )


@pytest.mark.asyncio
async def test_openai_and_compat_adapters_parse_tool_calls_and_usage(tmp_path: Path, monkeypatch):
    cfg = Settings(
        workspace_dir=tmp_path / "ws",
        db_path=tmp_path / "data" / "adapt.db",
        access_token="tok-adapt",
    )
    cfg.set_runtime_keys(
        openai_api_key="sk-test-openai",
        openai_compat_base_url="http://127.0.0.1:11434/v1",
        openai_compat_model="qwen2.5-coder",
    )

    fake_tc = SimpleNamespace(
        id="call_abc",
        function=SimpleNamespace(name="list_files", arguments='{"path": "."}'),
    )
    fake_completion = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Listing files", tool_calls=[fake_tc]))],
        usage=SimpleNamespace(prompt_tokens=320, completion_tokens=80),
    )

    captured_init: Dict[str, Any] = {}

    class FakeAsyncOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            captured_init.update(kwargs)
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=self._create)
            )

        async def _create(self, **kwargs: Any) -> Any:
            return fake_completion

    monkeypatch.setattr("openai.AsyncOpenAI", FakeAsyncOpenAI)

    msgs = [
        ChatMessage(role="system", content="You are helpful."),
        ChatMessage(role="user", content="List files"),
    ]
    tools = [
        ToolDef(
            name="list_files",
            description="List files",
            category="dev",
            parameters={"type": "object", "properties": {"path": {"type": "string"}}},
        )
    ]

    oai_resp = await OpenAIAdapter().generate(msgs, tools, cfg, model_override="gpt-6.2-sol")
    assert oai_resp.provider == "openai"
    assert oai_resp.model == "gpt-6.2-sol"
    assert len(oai_resp.tool_calls) == 1
    assert oai_resp.tool_calls[0].name == "list_files"
    assert oai_resp.usage.total_tokens == 400
    assert oai_resp.usage.estimated_cost_usd > 0

    compat_resp = await OpenAICompatibleAdapter().generate(msgs, tools, cfg)
    assert compat_resp.provider == "openai_compat"
    assert compat_resp.model == "qwen2.5-coder"
    assert captured_init.get("base_url") == "http://127.0.0.1:11434/v1"


@pytest.mark.asyncio
async def test_anthropic_adapter_parses_text_tool_use_and_usage(tmp_path: Path, monkeypatch):
    cfg = Settings(
        workspace_dir=tmp_path / "ws",
        db_path=tmp_path / "data" / "anth.db",
        access_token="tok-anth",
    )
    cfg.set_runtime_keys(anthropic_api_key="sk-ant-test")

    fake_resp = SimpleNamespace(
        content=[
            SimpleNamespace(type="text", text="Inspecting repository."),
            SimpleNamespace(type="tool_use", id="tu_1", name="read_file", input={"path": "README.md"}),
        ],
        usage=SimpleNamespace(input_tokens=400, output_tokens=100),
    )

    class FakeAsyncAnthropic:
        def __init__(self, **kwargs: Any) -> None:
            self.messages = SimpleNamespace(create=self._create)

        async def _create(self, **kwargs: Any) -> Any:
            return fake_resp

    monkeypatch.setattr("anthropic.AsyncAnthropic", FakeAsyncAnthropic)

    resp = await AnthropicAdapter().generate(
        [ChatMessage(role="system", content="System"), ChatMessage(role="user", content="Read README")],
        [ToolDef(name="read_file", description="Read", category="dev", parameters={"type": "object"})],
        cfg,
        model_override="claude-sonnet-5-6",
    )
    assert resp.provider == "anthropic"
    assert resp.content == "Inspecting repository."
    assert resp.tool_calls[0].name == "read_file"
    assert resp.usage.prompt_tokens == 400
    assert resp.usage.completion_tokens == 100
    assert resp.usage.estimated_cost_usd > 0


@pytest.mark.asyncio
async def test_router_comprehensive_failover_direct_and_ensemble_paths(tmp_path: Path):
    cfg = Settings(
        workspace_dir=tmp_path / "ws",
        db_path=tmp_path / "data" / "rt_cov.db",
        access_token="tok-rt",
    )
    skill = get_skill("dev_architect")
    msgs = [ChatMessage(role="user", content="Explain architecture")]

    # 1. No cloud providers configured -> local fallback
    router = TriCoreRouter()
    for p in ("anthropic", "openai", "gemini", "openai_compat"):
        router.adapters[p] = FlexibleStubAdapter(p, configured=False)
    assert router.configured_cloud_providers(cfg) == []

    r_none = await router.route_and_generate(msgs, [], cfg, mode="auto", skill=skill)
    assert r_none.provider == "local"

    r_unconf_direct = await router.route_and_generate(msgs, [], cfg, mode="anthropic", skill=skill)
    assert r_unconf_direct.provider == "local"
    assert "not configured" in r_unconf_direct.routing_reason

    # 2. Direct mode fails -> recovers via fallback provider
    router.adapters["anthropic"] = FlexibleStubAdapter("anthropic", fail=True)
    router.adapters["openai"] = FlexibleStubAdapter("openai")
    r_direct_rec = await router.route_and_generate(msgs, [], cfg, mode="anthropic", skill=skill)
    assert r_direct_rec.provider == "openai"
    assert "Recovered via openai" in r_direct_rec.routing_reason

    # 3. Direct mode fails AND all fallbacks fail -> local runner
    router.adapters["openai"] = FlexibleStubAdapter("openai", fail=True)
    r_direct_local = await router.route_and_generate(msgs, [], cfg, mode="anthropic", skill=skill)
    assert r_direct_local.provider == "local"
    assert "Cloud call failed" in r_direct_local.routing_reason

    # 4. Auto mode: all configured providers fail -> local runner
    r_auto_all_fail = await router.route_and_generate(msgs, [], cfg, mode="auto", skill=skill)
    assert r_auto_all_fail.provider == "local"
    assert "All cloud providers failed" in r_auto_all_fail.routing_reason

    # 5. Ensemble: lead returns tool calls -> returns tool plan immediately
    router.adapters["anthropic"] = FlexibleStubAdapter(
        "anthropic", tool_calls=[ToolCall(id="tc1", name="list_files", arguments={})]
    )
    router.adapters["openai"] = FlexibleStubAdapter("openai")
    r_ens_tc = await router.route_and_generate(msgs, [], cfg, mode="ensemble", skill=skill, allow_ensemble=True)
    assert r_ens_tc.tool_calls
    assert "executing tool plan first" in r_ens_tc.routing_reason

    # 6. Ensemble: lead fails -> promotes advisor; all fail -> local
    router.adapters["anthropic"] = FlexibleStubAdapter("anthropic", fail=True)
    router.adapters["openai"] = FlexibleStubAdapter("openai")
    r_ens_fail = await router.route_and_generate(msgs, [], cfg, mode="ensemble", skill=skill, allow_ensemble=True)
    assert r_ens_fail.provider == "openai"
    assert "Ensemble failover" in r_ens_fail.routing_reason

    router.adapters["openai"] = FlexibleStubAdapter("openai", fail=True)
    r_ens_all_fail = await router.route_and_generate(msgs, [], cfg, mode="ensemble", skill=skill, allow_ensemble=True)
    assert r_ens_all_fail.provider == "local"

    # 7. Ensemble: advisors all fail -> returns lead active; synthesizer fails -> graceful lead fallback
    router.adapters["anthropic"] = FlexibleStubAdapter("anthropic")
    router.adapters["openai"] = FlexibleStubAdapter("openai", fail=True)
    r_ens_solo = await router.route_and_generate(msgs, [], cfg, mode="ensemble", skill=skill, allow_ensemble=True)
    assert "active" in r_ens_solo.routing_reason

    router.adapters["anthropic"] = FlexibleStubAdapter("anthropic", fail_on_call=2)
    router.adapters["openai"] = FlexibleStubAdapter("openai")
    r_ens_synth_fail = await router.route_and_generate(msgs, [], cfg, mode="ensemble", skill=skill, allow_ensemble=True)
    assert "advisor notes" in r_ens_synth_fail.routing_reason


def test_semantic_synonym_and_ngram_memory_recall(tmp_path: Path):
    storage = Storage(tmp_path / "data" / "sem.db")
    s1 = storage.create_session("Auth Design")
    storage.add_message(s1["id"], "user", "Use strict bearer authentication tokens for every API route")
    s2 = storage.create_session("Container Ops")
    storage.add_message(s2["id"], "user", "Run shell commands inside an isolated Docker sandbox image")

    engine = LongTermMemoryEngine(storage=storage, project_root=tmp_path, workspace_dir=tmp_path)

    # Searching "login jwt" semantically recalls "authentication tokens" via synonym clusters
    auth_hits = engine.search("login jwt signin", top_k=3)
    assert auth_hits
    assert auth_hits[0]["title"] == "Auth Design"

    # Searching "containers deployment" semantically recalls "Docker sandbox" via synonym + char 3-grams
    docker_hits = engine.search("containers deployment", top_k=3)
    assert docker_hits
    assert docker_hits[0]["title"] == "Container Ops"


@pytest.mark.asyncio
async def test_token_streaming_sse_and_cli_session_resume(tmp_path: Path):
    cfg = Settings(
        workspace_dir=tmp_path / "ws",
        db_path=tmp_path / "data" / "stream_cli.db",
        access_token="tok-stream-cli",
    )
    storage = Storage(cfg.db_path)
    reg = ToolRegistry()
    reg.discover_and_register(cfg, storage)
    agent = ForgePilotAgent(cfg, storage, reg, TriCoreRouter())

    s1 = storage.create_session("First CLI Session", mode="local")
    res = await agent.run_once(s1["id"], "List workspace files", mode="local")
    token_events = [e for e in res["events"] if e.get("type") == "token"]
    assert token_events
    assert "".join(e["delta"] for e in token_events) == res["message"]["content"]

    # CLI resolve_session: --resume last and --resume <id>
    resumed_last = cli.resolve_session(storage, "last", "tri_core_studio", "local")
    assert resumed_last["id"] == s1["id"]
    resumed_id = cli.resolve_session(storage, s1["id"], "tri_core_studio", "local")
    assert resumed_id["id"] == s1["id"]
    parsed = cli.parse_args(["--resume", "last", "--list-sessions"])
    assert parsed.resume == "last"
    assert parsed.list_sessions is True


def test_web_ui_v2_controls_and_ci_docker_artifacts(tmp_path: Path):
    cfg = Settings(
        workspace_dir=tmp_path / "ws",
        db_path=tmp_path / "data" / "ui_v2.db",
        access_token="tok-ui-v2",
    )
    app = create_app(cfg)
    client = TestClient(app, base_url="http://127.0.0.1:8000")

    html = client.get("/").text
    for expected_id in (
        'id="topbar-usage-badge"',
        'id="toggle-dry-run"',
        'id="toggle-plan-mode"',
        'id="toggle-safety-gate"',
        'id="approval-banner"',
        'id="btn-approval-accept"',
        'id="btn-quick-rollback"',
        'id="btn-connect-mcp"',
        'value="openai_compat"',
    ):
        assert expected_id in html

    ci_yml = (BASE_DIR / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "pytest -v -W default" in ci_yml
    assert "--fail-under=85" in ci_yml

    dockerfile = (BASE_DIR / "Dockerfile").read_text(encoding="utf-8")
    assert "USER agentsharp" in dockerfile
    assert "FORGEPILOT_HOST=127.0.0.1" in dockerfile
    assert "FORGEPILOT_ENABLE_SHELL=false" in dockerfile
