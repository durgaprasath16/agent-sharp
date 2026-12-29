"""Phase 5 tests for Long-Term Memory: MEMORY.md, last-20 session recall, TF-IDF vector + keyword search, /memory & /forget."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.agent import ForgePilotAgent
from app.config import Settings
from app.llm.router import TriCoreRouter
from app.main import create_app
from app.memory_store import LongTermMemoryEngine
from app.storage import Storage
from app.tools.registry import ToolRegistry


def test_memory_md_and_hybrid_tfidf_search_over_last_20_sessions(tmp_path: Path):
    proj_root = tmp_path / "repo"
    proj_root.mkdir()
    (proj_root / "MEMORY.md").write_text(
        "# Project Rules\n\n## Security Policy\nAlways bind to 127.0.0.1 and block .git writes.\n",
        encoding="utf-8",
    )
    ws = tmp_path / "ws"
    ws.mkdir()

    storage = Storage(tmp_path / "data" / "mem.db")
    storage.save_memory("coding_style", "Prefer async FastAPI endpoints with strict type hints", "preferences")

    # Create 22 sessions; verify only most recent 20 are indexed in session recall
    for idx in range(22):
        s = storage.create_session(f"Session {idx}")
        if idx == 0:
            storage.add_message(s["id"], "user", "Ancient obsolete token zzz_oldest_session_only")
        elif idx == 21:
            storage.add_message(
                s["id"],
                "user",
                "We decided to use PostgreSQL with pgvector indexing for analytics queries",
            )
            storage.add_message(
                s["id"],
                "assistant",
                "Confirmed: PostgreSQL pgvector indexing is stored as our architecture decision.",
            )
        else:
            storage.add_message(s["id"], "user", f"Routine status check number {idx}")

    engine = LongTermMemoryEngine(storage=storage, project_root=proj_root, workspace_dir=ws)
    md = engine.load_memory_markdown()
    assert "Always bind to 127.0.0.1" in md

    # Hybrid search recalls relevant past session decision
    hits = engine.search("PostgreSQL pgvector architecture decision", top_k=5)
    assert hits
    assert hits[0]["source"] == "session"
    assert "pgvector" in hits[0]["excerpt"].lower()

    # Hybrid search recalls MEMORY.md section
    sec_hits = engine.search("block .git writes 127.0.0.1", top_k=5)
    assert any(h["source"] == "MEMORY.md" for h in sec_hits)

    # Verify 20-session window excludes session 0 (oldest beyond 20)
    corpus = storage.get_recent_conversation_corpus(limit_sessions=20)
    assert len(corpus) == 20
    assert all("zzz_oldest_session_only" not in item["text"] for item in corpus)


@pytest.mark.asyncio
async def test_slash_memory_and_slash_forget_commands(tmp_path: Path):
    cfg = Settings(
        workspace_dir=tmp_path / "ws",
        db_path=tmp_path / "data" / "mem_cmd.db",
        access_token="tok-mem",
    )
    storage = Storage(cfg.db_path)
    storage.save_memory("video_fps", "30fps 1080p", "creator")
    storage.save_memory("editor", "neovim", "tools")

    reg = ToolRegistry()
    reg.discover_and_register(cfg, storage)
    agent = ForgePilotAgent(cfg, storage, reg, TriCoreRouter())
    sess = storage.create_session("Memory Cmds")

    # /memory overview
    r1 = await agent.run_once(sess["id"], "/memory", mode="local")
    assert "Long-Term Memory Overview" in r1["message"]["content"]
    assert "video_fps" in r1["message"]["content"]

    # /memory <query>
    r2 = await agent.run_once(sess["id"], "/memory 1080p 30fps", mode="local")
    assert "Memory Search" in r2["message"]["content"]
    assert "video_fps" in r2["message"]["content"]

    # /forget single key
    r3 = await agent.run_once(sess["id"], "/forget editor", mode="local")
    assert "Forgot memory key 'editor'" in r3["message"]["content"]
    assert len(storage.recall_memory("")) == 1

    # /forget all
    r4 = await agent.run_once(sess["id"], "/forget all", mode="local")
    assert "Cleared 1" in r4["message"]["content"]
    assert storage.recall_memory("") == []


def test_memory_search_and_forget_api_endpoints(tmp_path: Path):
    cfg = Settings(
        workspace_dir=tmp_path / "ws",
        db_path=tmp_path / "data" / "mem_api.db",
        access_token="tok-mem-api",
    )
    app = create_app(cfg)
    client = TestClient(app, base_url="http://127.0.0.1:8000")
    headers = {"Authorization": "Bearer tok-mem-api"}

    client.post(
        "/api/memory",
        headers=headers,
        json={"key": "deploy_target", "value": "Cloud Run us-central1", "category": "infra"},
    )

    search_res = client.get("/api/memory/search?query=Cloud+Run+deploy", headers=headers)
    assert search_res.status_code == 200
    assert any("Cloud Run" in r["excerpt"] for r in search_res.json()["results"])

    forget_res = client.post("/api/memory/forget", headers=headers, json={"key": "all"})
    assert forget_res.status_code == 200
    assert forget_res.json()["ok"] is True
    assert forget_res.json()["cleared"] == 1
