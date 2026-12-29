"""Long-term memory engine: MEMORY.md loader, last-20 session recall, TF-IDF vector + keyword search, /memory & /forget."""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

from app.storage import Storage


_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]{2,}")


def _tokenize(text: str) -> List[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text or "")]


def _cosine_similarity(vec_a: Dict[str, float], vec_b: Dict[str, float]) -> float:
    if not vec_a or not vec_b:
        return 0.0
    common = set(vec_a.keys()) & set(vec_b.keys())
    if not common:
        return 0.0
    dot = sum(vec_a[k] * vec_b[k] for k in common)
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class LongTermMemoryEngine:
    """Combines persistent MEMORY.md, SQLite KV memory, and TF-IDF vector + keyword search over the last 20 sessions."""

    def __init__(self, storage: Storage, project_root: Path, workspace_dir: Path) -> None:
        self.storage = storage
        self.project_root = project_root.resolve()
        self.workspace_dir = workspace_dir.resolve()

    def load_memory_markdown(self) -> str:
        """Read project-root MEMORY.md (and optional workspace/MEMORY.md)."""
        parts: List[str] = []
        for candidate in (self.project_root / "MEMORY.md", self.workspace_dir / "MEMORY.md"):
            if candidate.exists() and candidate.is_file():
                try:
                    content = candidate.read_text(encoding="utf-8", errors="replace").strip()
                    if content:
                        parts.append(content[:4000])
                except OSError:
                    continue
        return "\n\n".join(parts)

    def _build_corpus(self, max_sessions: int = 20) -> List[Dict[str, Any]]:
        docs: List[Dict[str, Any]] = []

        # 1. MEMORY.md sections
        md = self.load_memory_markdown()
        if md:
            for idx, section in enumerate(re.split(r"\n(?=## )", md)):
                clean = section.strip()
                if clean:
                    docs.append(
                        {
                            "id": f"memory_md_{idx}",
                            "source": "MEMORY.md",
                            "title": clean.splitlines()[0][:80],
                            "text": clean,
                        }
                    )

        # 2. Structured persistent KV memories
        for m in self.storage.recall_memory(""):
            docs.append(
                {
                    "id": f"kv:{m['key']}",
                    "source": f"memory:{m['category']}",
                    "title": m["key"],
                    "text": f"{m['key']}: {m['value']}",
                }
            )

        # 3. Last 20 conversation sessions
        for item in self.storage.get_recent_conversation_corpus(limit_sessions=max_sessions):
            docs.append(
                {
                    "id": item["session_id"],
                    "source": "session",
                    "title": item["title"],
                    "text": item["text"],
                }
            )

        return docs

    def search(self, query: str, top_k: int = 5, max_sessions: int = 20) -> List[Dict[str, Any]]:
        """Hybrid TF-IDF cosine vector similarity + exact keyword overlap search."""
        q_tokens = _tokenize(query)
        if not q_tokens:
            return []

        docs = self._build_corpus(max_sessions=max_sessions)
        if not docs:
            return []

        tokenized_docs = [_tokenize(d["text"]) for d in docs]
        n_docs = len(docs)

        # Compute document frequency across corpus + query
        df: Counter[str] = Counter()
        for toks in tokenized_docs:
            for term in set(toks):
                df[term] += 1

        def tfidf_vec(toks: List[str]) -> Dict[str, float]:
            tf = Counter(toks)
            total = max(1, len(toks))
            vec: Dict[str, float] = {}
            for term, count in tf.items():
                idf = math.log((n_docs + 1.0) / (df.get(term, 0) + 1.0)) + 1.0
                vec[term] = (count / total) * idf
            return vec

        q_vec = tfidf_vec(q_tokens)
        q_set = set(q_tokens)
        scored: List[Tuple[float, Dict[str, Any]]] = []

        for doc, toks in zip(docs, tokenized_docs):
            if not toks:
                continue
            d_vec = tfidf_vec(toks)
            vec_score = _cosine_similarity(q_vec, d_vec)
            overlap = len(q_set & set(toks)) / max(1, len(q_set))
            # Hybrid score combining TF-IDF cosine + keyword coverage
            score = round(0.7 * vec_score + 0.3 * overlap, 4)
            if score > 0.05:
                scored.append(
                    (
                        score,
                        {
                            "id": doc["id"],
                            "source": doc["source"],
                            "title": doc["title"],
                            "score": score,
                            "excerpt": doc["text"][:320],
                        },
                    )
                )

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in scored[:top_k]]

    def forget(self, key: str = "all") -> Dict[str, Any]:
        """Clear a single memory key or all stored memory entries (/forget)."""
        target = (key or "").strip()
        if not target or target.lower() == "all":
            removed = self.storage.clear_all_memory()
            return {
                "ok": True,
                "cleared": removed,
                "summary": f"Cleared {removed} stored memory entry(ies). (Project MEMORY.md file left intact.)",
            }
        deleted = self.storage.delete_memory(target)
        return {
            "ok": deleted,
            "cleared": 1 if deleted else 0,
            "summary": f"Forgot memory key '{target}'." if deleted else f"Memory key not found: '{target}'.",
        }

    def format_memory_overview(self, query: str = "") -> str:
        """Format human-readable output for `/memory` and `/memory <query>` commands."""
        if query.strip():
            hits = self.search(query.strip(), top_k=6)
            if not hits:
                return f"### Memory Search (`{query.strip()}`)\n\nNo matching past sessions or memories found."
            lines = [f"### Memory Search (`{query.strip()}`)\n"]
            for h in hits:
                lines.append(
                    f"- **[{h['source']}] {h['title']}** (score `{h['score']}`): {h['excerpt'].replace(chr(10), ' ')[:200]}"
                )
            return "\n".join(lines)

        memories = self.storage.recall_memory("")
        sessions = self.storage.list_sessions()[:20]
        md_loaded = bool(self.load_memory_markdown())

        lines = ["### AGENT # Long-Term Memory Overview\n"]
        lines.append(f"- **Project `MEMORY.md`:** {'Loaded' if md_loaded else 'Not found'}")
        lines.append(f"- **Tracked Sessions:** {len(sessions)} (retaining last 20 for hybrid search)")
        lines.append(f"- **Saved Memory Entries:** {len(memories)}")
        if memories:
            lines.append("\n#### Saved Preferences & Facts")
            for m in memories[:15]:
                lines.append(f"- `{m['key']}` [{m['category']}]: {m['value']}")
        lines.append("\nUse `/memory <query>` to search past decisions, or `/forget <key|all>` to clear saved memory.")
        return "\n".join(lines)
