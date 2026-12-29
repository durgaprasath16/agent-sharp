"""Async background job manager with live progress tracking, cancellation, and SSE streaming."""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, List, Optional


ProgressCallback = Callable[[int, str], None]
JobFactory = Callable[[ProgressCallback], Awaitable[Dict[str, Any]]]


@dataclass
class JobRecord:
    job_id: str
    kind: str
    title: str
    status: str = "queued"  # queued | running | completed | failed | cancelled
    progress: int = 0
    stage: str = "Queued"
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "kind": self.kind,
            "title": self.title,
            "status": self.status,
            "progress": self.progress,
            "stage": self.stage,
            "created_at": round(self.created_at, 3),
            "updated_at": round(self.updated_at, 3),
            "duration_s": round(max(0.0, self.updated_at - self.created_at), 2),
            "result": self.result,
            "error": self.error,
        }


class JobManager:
    """In-process asyncio background job runner for long-running renders, AI video, and exports."""

    TERMINAL_STATES = {"completed", "failed", "cancelled"}

    def __init__(self, max_history: int = 60) -> None:
        self._max_history = max(10, max_history)
        self._jobs: Dict[str, JobRecord] = {}
        self._tasks: Dict[str, asyncio.Task[Any]] = {}
        self._events: Dict[str, asyncio.Event] = {}

    def _notify(self, job_id: str) -> None:
        ev = self._events.get(job_id)
        if ev is not None:
            ev.set()

    def _prune(self) -> None:
        if len(self._jobs) <= self._max_history:
            return
        terminal = sorted(
            (j for j in self._jobs.values() if j.status in self.TERMINAL_STATES),
            key=lambda j: j.created_at,
        )
        excess = len(self._jobs) - self._max_history
        for old in terminal[:excess]:
            self._jobs.pop(old.job_id, None)
            self._tasks.pop(old.job_id, None)
            self._events.pop(old.job_id, None)

    def submit(self, kind: str, title: str, factory: JobFactory) -> JobRecord:
        job_id = uuid.uuid4().hex[:12]
        rec = JobRecord(job_id=job_id, kind=kind, title=title)
        self._jobs[job_id] = rec
        self._events[job_id] = asyncio.Event()
        self._prune()

        def update_progress(pct: int, stage: str = "") -> None:
            if rec.status in self.TERMINAL_STATES:
                return
            rec.progress = max(0, min(100, int(pct)))
            if stage:
                rec.stage = stage
            rec.updated_at = time.time()
            self._notify(job_id)

        async def _runner() -> None:
            rec.status = "running"
            rec.progress = max(rec.progress, 5)
            rec.stage = "Starting..."
            rec.updated_at = time.time()
            self._notify(job_id)
            try:
                res = await factory(update_progress)
                if rec.status == "cancelled":
                    return
                if isinstance(res, dict) and res.get("ok") is False:
                    rec.status = "failed"
                    rec.error = str(res.get("error") or "Job failed")
                    rec.stage = "Failed"
                    rec.result = res
                else:
                    rec.status = "completed"
                    rec.progress = 100
                    rec.stage = "Done"
                    rec.result = res if isinstance(res, dict) else {"ok": True, "value": res}
            except asyncio.CancelledError:
                rec.status = "cancelled"
                rec.stage = "Cancelled"
                rec.error = "Cancelled by user"
                raise
            except Exception as exc:
                rec.status = "failed"
                rec.stage = "Failed"
                rec.error = f"{type(exc).__name__}: {exc}"
            finally:
                rec.updated_at = time.time()
                self._notify(job_id)

        self._tasks[job_id] = asyncio.create_task(_runner(), name=f"agentsharp-job-{job_id}")
        return rec

    def get_job(self, job_id: str) -> Optional[JobRecord]:
        return self._jobs.get(job_id)

    def list_jobs(self, limit: int = 25) -> List[Dict[str, Any]]:
        ordered = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
        return [j.to_dict() for j in ordered[: max(1, limit)]]

    def cancel_job(self, job_id: str) -> Optional[JobRecord]:
        rec = self._jobs.get(job_id)
        if not rec:
            return None
        if rec.status in self.TERMINAL_STATES:
            return rec
        rec.status = "cancelled"
        rec.stage = "Cancelled"
        rec.error = "Cancelled by user"
        rec.updated_at = time.time()
        task = self._tasks.get(job_id)
        if task is not None and not task.done():
            task.cancel()
        self._notify(job_id)
        return rec

    async def wait_for_job(self, job_id: str, timeout: float = 30.0) -> Optional[JobRecord]:
        task = self._tasks.get(job_id)
        if task is not None and not task.done():
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                pass
        return self._jobs.get(job_id)

    async def stream_job(self, job_id: str, heartbeat_s: float = 1.0) -> AsyncIterator[Dict[str, Any]]:
        rec = self._jobs.get(job_id)
        if not rec:
            return
        yield rec.to_dict()
        ev = self._events.get(job_id)
        while rec.status not in self.TERMINAL_STATES:
            if ev is None:
                await asyncio.sleep(0.2)
            else:
                ev.clear()
                try:
                    await asyncio.wait_for(ev.wait(), timeout=heartbeat_s)
                except asyncio.TimeoutError:
                    pass
            yield rec.to_dict()
