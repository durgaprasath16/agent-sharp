"""Long-term memory engine: MEMORY.md loader, last-20 session recall, hybrid semantic (synonym + char n-gram + TF-IDF) search, /memory & /forget."""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from app.storage import Storage


_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]{2,}")

# Lightweight domain concept clusters enabling offline semantic recall across synonyms
_SYNONYM_GROUPS: Tuple[Tuple[str, ...], ...] = (
    ("auth", "authentication", "login", "signin", "token", "bearer", "jwt", "session", "oauth"),
    ("db", "database", "sql", "sqlite", "postgres", "postgresql", "pgvector", "schema", "query"),
    ("security", "secure", "hardening", "cors", "xss", "csrf", "sandbox", "permission", "guard"),
    ("docker", "container", "containerized", "sandbox", "image", "kubernetes", "deploy", "deployment", "cloud"),
    ("video", "ffmpeg", "clip", "shorts", "reels", "render", "subtitle", "srt", "caption", "reframe"),
    ("audio", "voice", "voiceover", "tts", "speech", "elevenlabs", "espeak", "mic", "dictation"),
    ("bug", "error", "crash", "exception", "failure", "debug", "debugging", "fix", "patch", "rollback"),
    ("refactor", "redesign", "architecture", "modular", "cleanup", "optimize", "performance"),
    ("test", "tests", "pytest", "unittest", "coverage", "ci", "pipeline", "workflow"),
    ("model", "llm", "router", "provider", "anthropic", "claude", "openai", "gpt", "gemini", "ollama"),
)

_SYNONYM_LOOKUP: Dict[str, Set[str]] = {}
for _group in _SYNONYM_GROUPS:
    _group_set = set(_group)
    for _term in _group:
        _SYNONYM_LOOKUP.setdefault(_term, set()).update(_group_set)


def _tokenize(text: str) -> List[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text or "")]


def _expand_semantic_tokens(tokens: List[str]) -> List[str]:
    """Expand tokens with lightweight domain concept tags so synonyms match semantically."""
    expanded = list(tokens)
    for tok in set(tokens):
        related = _SYNONYM_LOOKUP.get(tok)
        if related:
            for syn in related:
                if syn != tok:
                    expanded.append(f"__syn_{syn}")
    return expanded


def _char_ngrams(tokens: List[str], n: int = 3) -> List[str]:
    grams: List[str] = []
    for tok in tokens:
        if len(tok) < n:
            grams.append(tok)
        else:
            for i in range(len(tok) - n + 1):
                grams.append(tok[i : i + n])
    return grams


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
    """Combines persistent MEMORY.md, SQLite KV memory, and hybrid semantic + TF-IDF search over the last 20 sessions."""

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
        """Hybrid semantic (synonym-expanded TF-IDF + char 3-gram vector cosine) + exact keyword search."""
        q_raw = _tokenize(query)
        if not q_raw:
            return []

        docs = self._build_corpus(max_sessions=max_sessions)
        if not docs:
            return []

        raw_docs = [_tokenize(d["text"]) for d in docs]
        sem_docs = [_expand_semantic_tokens(toks) for toks in raw_docs]
        ngram_docs = [_char_ngrams(toks) for toks in raw_docs]
        n_docs = len(docs)

        def build_df(corpus: List[List[str]]) -> Counter[str]:
            counts: Counter[str] = Counter()
            for toks in corpus:
                for term in set(toks):
                    counts[term] += 1
            return counts

        sem_df = build_df(sem_docs)
        ngram_df = build_df(ngram_docs)

        def tfidf_vec(toks: List[str], df: Counter[str]) -> Dict[str, float]:
            tf = Counter(toks)
            total = max(1, len(toks))
            vec: Dict[str, float] = {}
            for term, count in tf.items():
                idf = math.log((n_docs + 1.0) / (df.get(term, 0) + 1.0)) + 1.0
                vec[term] = (count / total) * idf
            return vec

        q_sem_vec = tfidf_vec(_expand_semantic_tokens(q_raw), sem_df)
        q_ngram_vec = tfidf_vec(_char_ngrams(q_raw), ngram_df)
        q_set = set(q_raw)
        scored: List[Tuple[float, Dict[str, Any]]] = []

        for doc, raw_toks, sem_toks, ng_toks in zip(docs, raw_docs, sem_docs, ngram_docs):
            if not raw_toks:
                continue
            sem_score = _cosine_similarity(q_sem_vec, tfidf_vec(sem_toks, sem_df))
            ng_score = _cosine_similarity(q_ngram_vec, tfidf_vec(ng_toks, ngram_df))
            overlap = len(q_set & set(raw_toks)) / max(1, len(q_set))
            score = round(0.50 * sem_score + 0.25 * ng_score + 0.25 * overlap, 4)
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
