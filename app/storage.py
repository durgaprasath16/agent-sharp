"""SQLite persistence for sessions, messages, tool runs, tasks, memory, and workflows."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Storage:
    """Thread-safe lightweight SQLite store using parameterized queries."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        self._seed_defaults()

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    skill_id TEXT NOT NULL DEFAULT 'tri_core_studio',
                    mode TEXT NOT NULL DEFAULT 'auto',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    provider TEXT,
                    model TEXT,
                    routing_reason TEXT,
                    tool_trace_json TEXT,
                    ensemble_json TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS tasks (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'general',
                    priority TEXT NOT NULL DEFAULT 'medium',
                    status TEXT NOT NULL DEFAULT 'todo',
                    notes TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS memory (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'general',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS workflows (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL UNIQUE,
                    description TEXT NOT NULL DEFAULT '',
                    steps_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS usage_log (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    complexity TEXT NOT NULL DEFAULT 'medium',
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
                );
                """
            )

    def _seed_defaults(self) -> None:
        """Seed one starter workflow so users can test pipeline execution immediately."""
        with self._conn() as conn:
            row = conn.execute("SELECT COUNT(*) AS c FROM workflows").fetchone()
            if row and row["c"] == 0:
                now = _utc_now()
                starter_steps = [
                    {
                        "tool": "create_demo_video",
                        "arguments": {
                            "output_path": "media/starter_clip.mp4",
                            "duration_seconds": 5,
                            "title": "AGENT # WORKFLOW",
                        },
                    },
                    {
                        "tool": "reframe_shorts_9_16",
                        "arguments": {
                            "input_path": "media/starter_clip.mp4",
                            "output_path": "media/starter_shorts.mp4",
                            "mode": "blur_bg",
                        },
                    },
                    {
                        "tool": "create_thumbnail_card",
                        "arguments": {
                            "title": "SHIP FASTER WITH AI",
                            "subtitle": "DEV + VIDEO AUTOMATION",
                            "output_path": "media/starter_thumb.png",
                        },
                    },
                ]
                conn.execute(
                    "INSERT INTO workflows (id, name, description, steps_json, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        f"wf_{uuid.uuid4().hex[:8]}",
                        "Shorts Launch Pipeline",
                        "Generates a 5s 1080p clip, reframes it to 9:16 vertical Shorts, and builds a studio thumbnail.",
                        json.dumps(starter_steps),
                        now,
                        now,
                    ),
                )

    # ---------- Sessions & Messages ----------

    def create_session(
        self, title: str = "New Studio Session", skill_id: str = "tri_core_studio", mode: str = "auto"
    ) -> Dict[str, Any]:
        sid = f"sess_{uuid.uuid4().hex[:10]}"
        now = _utc_now()
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO sessions (id, title, skill_id, mode, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                (sid, title, skill_id, mode, now, now),
            )
        return {
            "id": sid,
            "title": title,
            "skill_id": skill_id,
            "mode": mode,
            "created_at": now,
            "updated_at": now,
        }

    def list_sessions(self) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM sessions ORDER BY updated_at DESC LIMIT 50"
            ).fetchall()
            return [dict(r) for r in rows]

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
            return dict(row) if row else None

    def update_session(
        self,
        session_id: str,
        title: Optional[str] = None,
        skill_id: Optional[str] = None,
        mode: Optional[str] = None,
    ) -> None:
        now = _utc_now()
        with self._conn() as conn:
            if title is not None:
                conn.execute(
                    "UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?",
                    (title, now, session_id),
                )
            if skill_id is not None:
                conn.execute(
                    "UPDATE sessions SET skill_id = ?, updated_at = ? WHERE id = ?",
                    (skill_id, now, session_id),
                )
            if mode is not None:
                conn.execute(
                    "UPDATE sessions SET mode = ?, updated_at = ? WHERE id = ?",
                    (mode, now, session_id),
                )

    def delete_session(self, session_id: str) -> bool:
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            return cur.rowcount > 0

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        routing_reason: Optional[str] = None,
        tool_trace: Optional[List[Dict[str, Any]]] = None,
        ensemble_notes: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        mid = f"msg_{uuid.uuid4().hex[:10]}"
        now = _utc_now()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO messages
                    (id, session_id, role, content, provider, model, routing_reason, tool_trace_json, ensemble_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    mid,
                    session_id,
                    role,
                    content,
                    provider,
                    model,
                    routing_reason,
                    json.dumps(tool_trace or []),
                    json.dumps(ensemble_notes or []),
                    now,
                ),
            )
            conn.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id))
        return {
            "id": mid,
            "session_id": session_id,
            "role": role,
            "content": content,
            "provider": provider,
            "model": model,
            "routing_reason": routing_reason,
            "tool_trace": tool_trace or [],
            "ensemble_notes": ensemble_notes or [],
            "created_at": now,
        }

    def get_messages(self, session_id: str, limit: int = 100) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM messages WHERE session_id = ? ORDER BY created_at ASC LIMIT ?",
                (session_id, limit),
            ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["tool_trace"] = json.loads(d.pop("tool_trace_json") or "[]")
                d["ensemble_notes"] = json.loads(d.pop("ensemble_json") or "[]")
                out.append(d)
            return out

    # ---------- Tasks ----------

    def create_task(
        self, title: str, category: str = "general", priority: str = "medium", notes: str = ""
    ) -> Dict[str, Any]:
        tid = f"tsk_{uuid.uuid4().hex[:8]}"
        now = _utc_now()
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO tasks (id, title, category, priority, status, notes, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, 'todo', ?, ?, ?)",
                (tid, title, category, priority, notes, now, now),
            )
        return {
            "id": tid,
            "title": title,
            "category": category,
            "priority": priority,
            "status": "todo",
            "notes": notes,
            "created_at": now,
            "updated_at": now,
        }

    def list_tasks(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM tasks WHERE status = ? ORDER BY created_at DESC", (status,)
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM tasks ORDER BY created_at DESC").fetchall()
            return [dict(r) for r in rows]

    def update_task(
        self,
        task_id: str,
        status: Optional[str] = None,
        title: Optional[str] = None,
        priority: Optional[str] = None,
        notes: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        now = _utc_now()
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            if not row:
                return None
            new_status = status if status is not None else row["status"]
            new_title = title if title is not None else row["title"]
            new_priority = priority if priority is not None else row["priority"]
            new_notes = notes if notes is not None else row["notes"]
            conn.execute(
                "UPDATE tasks SET status = ?, title = ?, priority = ?, notes = ?, updated_at = ? WHERE id = ?",
                (new_status, new_title, new_priority, new_notes, now, task_id),
            )
            updated = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            return dict(updated) if updated else None

    def delete_task(self, task_id: str) -> bool:
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
            return cur.rowcount > 0

    # ---------- Memory ----------

    def save_memory(self, key: str, value: str, category: str = "general") -> Dict[str, Any]:
        now = _utc_now()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO memory (key, value, category, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value, category=excluded.category, updated_at=excluded.updated_at
                """,
                (key, value, category, now),
            )
        return {"key": key, "value": value, "category": category, "updated_at": now}

    def recall_memory(self, query: str = "") -> List[Dict[str, Any]]:
        with self._conn() as conn:
            if query.strip():
                like = f"%{query.strip()}%"
                rows = conn.execute(
                    "SELECT * FROM memory WHERE key LIKE ? OR value LIKE ? OR category LIKE ? ORDER BY updated_at DESC",
                    (like, like, like),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM memory ORDER BY updated_at DESC").fetchall()
            return [dict(r) for r in rows]

    def delete_memory(self, key: str) -> bool:
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM memory WHERE key = ?", (key,))
            return cur.rowcount > 0

    # ---------- Workflows ----------

    def save_workflow(
        self, name: str, description: str, steps: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        now = _utc_now()
        wid = f"wf_{uuid.uuid4().hex[:8]}"
        with self._conn() as conn:
            existing = conn.execute("SELECT id FROM workflows WHERE name = ?", (name,)).fetchone()
            if existing:
                wid = existing["id"]
                conn.execute(
                    "UPDATE workflows SET description = ?, steps_json = ?, updated_at = ? WHERE id = ?",
                    (description, json.dumps(steps), now, wid),
                )
            else:
                conn.execute(
                    "INSERT INTO workflows (id, name, description, steps_json, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (wid, name, description, json.dumps(steps), now, now),
                )
        return {
            "id": wid,
            "name": name,
            "description": description,
            "steps": steps,
            "updated_at": now,
        }

    def list_workflows(self) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM workflows ORDER BY updated_at DESC").fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["steps"] = json.loads(d.pop("steps_json") or "[]")
                out.append(d)
            return out

    def get_workflow(self, identifier: str) -> Optional[Dict[str, Any]]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM workflows WHERE id = ? OR lower(name) = lower(?)",
                (identifier, identifier),
            ).fetchone()
            if not row:
                return None
            d = dict(row)
            d["steps"] = json.loads(d.pop("steps_json") or "[]")
            return d

    def delete_workflow(self, workflow_id: str) -> bool:
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM workflows WHERE id = ?", (workflow_id,))
            return cur.rowcount > 0

    # ---------- Usage & Cost Tracking ----------

    def record_usage(
        self,
        session_id: str,
        provider: str,
        model: str,
        complexity: str,
        prompt_tokens: int,
        completion_tokens: int,
        estimated_cost_usd: float,
    ) -> Dict[str, Any]:
        uid = f"use_{uuid.uuid4().hex[:10]}"
        now = _utc_now()
        pt = max(0, int(prompt_tokens))
        ct = max(0, int(completion_tokens))
        tt = pt + ct
        cost = round(float(estimated_cost_usd), 6)
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO usage_log
                    (id, session_id, provider, model, complexity, prompt_tokens, completion_tokens, total_tokens, estimated_cost_usd, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (uid, session_id, provider, model, complexity, pt, ct, tt, cost, now),
            )
        return {
            "id": uid,
            "session_id": session_id,
            "provider": provider,
            "model": model,
            "complexity": complexity,
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "total_tokens": tt,
            "estimated_cost_usd": cost,
            "created_at": now,
        }

    def get_session_usage(self, session_id: str) -> Dict[str, Any]:
        with self._conn() as conn:
            row = conn.execute(
                """
                SELECT
                    COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                    COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                    COALESCE(SUM(total_tokens), 0) AS total_tokens,
                    COALESCE(SUM(estimated_cost_usd), 0.0) AS estimated_cost_usd,
                    COUNT(*) AS calls
                FROM usage_log
                WHERE session_id = ?
                """,
                (session_id,),
            ).fetchone()
            by_model_rows = conn.execute(
                """
                SELECT provider, model,
                    SUM(total_tokens) AS total_tokens,
                    SUM(estimated_cost_usd) AS estimated_cost_usd,
                    COUNT(*) AS calls
                FROM usage_log
                WHERE session_id = ?
                GROUP BY provider, model
                """,
                (session_id,),
            ).fetchall()
            return {
                "session_id": session_id,
                "prompt_tokens": int(row["prompt_tokens"]) if row else 0,
                "completion_tokens": int(row["completion_tokens"]) if row else 0,
                "total_tokens": int(row["total_tokens"]) if row else 0,
                "estimated_cost_usd": round(float(row["estimated_cost_usd"]), 6) if row else 0.0,
                "calls": int(row["calls"]) if row else 0,
                "by_model": [dict(r) for r in by_model_rows],
            }

    # ---------- Long-Term Memory Helpers ----------

    def clear_all_memory(self) -> int:
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM memory")
            return cur.rowcount

    def get_recent_conversation_corpus(self, limit_sessions: int = 20) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            sess_rows = conn.execute(
                "SELECT id, title, updated_at FROM sessions ORDER BY updated_at DESC LIMIT ?",
                (max(1, limit_sessions),),
            ).fetchall()
            corpus: List[Dict[str, Any]] = []
            for sr in sess_rows:
                msg_rows = conn.execute(
                    "SELECT role, content FROM messages WHERE session_id = ? ORDER BY created_at ASC LIMIT 30",
                    (sr["id"],),
                ).fetchall()
                if not msg_rows:
                    continue
                combined = "\n".join(f"{mr['role']}: {mr['content'][:400]}" for mr in msg_rows)
                corpus.append(
                    {
                        "session_id": sr["id"],
                        "title": sr["title"],
                        "updated_at": sr["updated_at"],
                        "text": combined,
                    }
                )
            return corpus
