"""Unit tests for TriCoreRouter (task routing, failover, ensemble) and ForgePilotAgent."""

from __future__ import annotations

from pathlib import Path
import pytest

from app.agent import ForgePilotAgent
from app.config import Settings
from app.llm.adapters import BaseLLMAdapter
from app.llm.router import TriCoreRouter
from app.llm.types import ChatMessage, LLMResponse, ToolDef
from app.skills import get_skill
from app.storage import Storage
from app.tools.dev_tools import register_dev_tools
from app.tools.registry import ToolRegistry


class StubAdapter(BaseLLMAdapter):
    def __init__(self, name: str, configured: bool = True, fail: bool = False, reply: str = "ok") -> None:
        self.provider_name = name
        self._configured = configured
        self._fail = fail
        self._reply = reply

    def is_configured(self, settings: Settings) -> bool:
        return self._configured

    async def generate(self, messages, tools, settings, temperature=0.3) -> LLMResponse:
        if self._fail:
            raise RuntimeError(f"{self.provider_name} simulated outage")
        return LLMResponse(
            provider=self.provider_name,
            model=f"{self.provider_name}-stub",
            content=self._reply,
            latency_ms=5,
        )


def test_task_classification_picks_best_provider_per_domain():
    skill = get_skill("tri_core_studio")

    domain_code, order_code, _ = TriCoreRouter.classify_task("Refactor my FastAPI Python API and fix bug", skill)
    assert domain_code == "engineering"
    assert order_code[0] == "anthropic"

    domain_media, order_media, _ = TriCoreRouter.classify_task("Trim video and reframe 9:16 Shorts with subtitles", skill)
    assert domain_media == "media_creator"
    assert order_media[0] == "gemini"

    domain_wf, order_wf, _ = TriCoreRouter.classify_task("Automate my daily workflow checklist and task board", skill)
    assert domain_wf == "automation"
    assert order_wf[0] == "openai"


@pytest.mark.asyncio
async def test_router_auto_failover_and_ensemble(tmp_path: Path):
    cfg = Settings(workspace_dir=tmp_path / "ws", db_path=tmp_path / "data" / "r.db")
    router = TriCoreRouter()
    skill = get_skill("tri_core_studio")

    # Simulate Anthropic outage -> automatic failover to OpenAI on coding task
    router.adapters["anthropic"] = StubAdapter("anthropic", configured=True, fail=True)
    router.adapters["openai"] = StubAdapter("openai", configured=True, reply="OpenAI backup code solution")
    router.adapters["gemini"] = StubAdapter("gemini", configured=True, reply="Gemini insight")

    resp = await router.route_and_generate(
        messages=[ChatMessage(role="user", content="Fix this Python bug in FastAPI")],
        tools=[],
        settings=cfg,
        mode="auto",
        skill=skill,
    )
    assert resp.provider == "openai"
    assert "Failover" in resp.routing_reason

    # Ensemble combining all 3 healthy stubs
    router.adapters["anthropic"] = StubAdapter("anthropic", configured=True, reply="Synthesized best-of-3 answer")
    ens = await router.route_and_generate(
        messages=[ChatMessage(role="user", content="Design an agent architecture")],
        tools=[],
        settings=cfg,
        mode="ensemble",
        skill=skill,
    )
    assert "tri-core" in ens.provider
    assert len(ens.ensemble_notes) == 3


@pytest.mark.asyncio
async def test_agent_stream_end_to_end_local_tools(tmp_path: Path):
    cfg = Settings(workspace_dir=tmp_path / "ws", db_path=tmp_path / "data" / "a.db")
    storage = Storage(cfg.db_path)
    reg = ToolRegistry()
    register_dev_tools(reg, cfg)
    router = TriCoreRouter()
    agent = ForgePilotAgent(cfg, storage, reg, router)

    sess = storage.create_session("Test")
    res = await agent.run_once(session_id=sess["id"], user_message="List workspace files", mode="local")
    event_types = [e["type"] for e in res["events"]]
    assert "routing" in event_types
    assert "tool_start" in event_types
    assert "tool_result" in event_types
    assert "assistant_message" in event_types
    assert res["message"]["role"] == "assistant"
