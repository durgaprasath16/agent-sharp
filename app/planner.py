"""Plan Mode (/plan): builds a clear, reviewable execution plan before modifying files."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, List

from app.llm.router import TriCoreRouter
from app.llm.types import ToolDef


def parse_plan_command(user_message: str) -> tuple[bool, str]:
    """Return (is_plan_command, stripped_task_text)."""
    stripped = (user_message or "").strip()
    if stripped.lower() == "/plan":
        return True, ""
    if stripped.lower().startswith("/plan "):
        return True, stripped[6:].strip()
    return False, stripped


def should_auto_plan(user_message: str) -> bool:
    """Detect big architectural / multi-file tasks that benefit from Plan Mode."""
    text = (user_message or "").lower()
    big_signals = (
        "refactor",
        "architecture",
        "redesign",
        "migrate",
        "multi-file",
        "implement end-to-end",
        "add authentication",
        "overhaul",
    )
    return any(sig in text for sig in big_signals) and len(text.split()) >= 12


def build_execution_plan(
    task: str,
    workspace_dir: Path,
    available_tools: List[ToolDef],
) -> Dict[str, Any]:
    """Generate a structured, approval-ready plan listing candidate files and steps."""
    complexity, complexity_reason = TriCoreRouter.classify_complexity(task)

    # Discover existing workspace files & highlight any mentioned by name/keyword
    ws = workspace_dir.resolve()
    workspace_files: List[str] = []
    for root, dirs, files in os.walk(ws):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in ("__pycache__", ".venv"))
        for fname in sorted(files):
            fp = Path(root) / fname
            workspace_files.append(str(fp.relative_to(ws)))
            if len(workspace_files) >= 60:
                break
        if len(workspace_files) >= 60:
            break

    task_lower = task.lower()
    mentioned = re.findall(r"[a-zA-Z0-9_\-./]+\.(?:py|js|ts|html|css|md|json|mp4|mp3|png|srt)", task)
    candidate_files: List[str] = []
    for m in mentioned:
        if m not in candidate_files:
            candidate_files.append(m)
    for wf in workspace_files:
        stem = Path(wf).stem.lower()
        if stem and len(stem) >= 3 and stem in task_lower and wf not in candidate_files:
            candidate_files.append(wf)
    if not candidate_files:
        candidate_files = workspace_files[:5] or ["(new files to be created inside workspace/)"]

    tool_names = [t.name for t in available_tools]
    steps = [
        "1. Inspect relevant workspace files and existing tests (`list_files`, `read_file`, `search_code`).",
        "2. Create an automatic pre-write checkpoint so `/rollback` can restore prior state cleanly.",
        "3. Apply scoped changes across candidate files using write-safe tools (`resolve_write_path`).",
        "4. Verify outputs (tests, metadata probes, or dry-run diff) and report token usage & cost.",
    ]

    markdown = (
        f"### Plan Mode — Review Before Execution\n\n"
        f"- **Task:** {task}\n"
        f"- **Estimated Complexity:** `{complexity}` ({complexity_reason})\n"
        f"- **Candidate Files:** {', '.join(f'`{f}`' for f in candidate_files)}\n"
        f"- **Available Tools:** {len(tool_names)} registered\n\n"
        f"#### Proposed Steps\n"
        + "\n".join(steps)
        + "\n\n> Reply **`/approve`** (or send with `plan_approved=true`) to execute this plan, "
        "or use **`/dry-run <task>`** to preview exact file diffs first."
    )

    return {
        "task": task,
        "complexity": complexity,
        "candidate_files": candidate_files,
        "steps": steps,
        "markdown": markdown,
    }
