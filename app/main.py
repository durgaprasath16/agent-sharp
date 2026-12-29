"""FastAPI application serving the ForgePilot API, SSE chat stream, media assets, and web studio UI."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.agent import ForgePilotAgent
from app.config import BASE_DIR, Settings, settings as default_settings
from app.llm.router import TriCoreRouter
from app.skills import list_skills_dict
from app.storage import Storage
from app.tools.content_tools import register_content_tools
from app.tools.dev_tools import register_dev_tools
from app.tools.media_tools import register_media_tools
from app.tools.registry import ToolRegistry
from app.tools.workflow_tools import register_workflow_tools


# ---------- Pydantic Request Models ----------


class CreateSessionReq(BaseModel):
    title: str = "New Studio Session"
    skill_id: str = "tri_core_studio"
    mode: str = "auto"


class ChatReq(BaseModel):
    session_id: str
    message: str = Field(..., min_length=1, max_length=12000)
    skill_id: str = "tri_core_studio"
    mode: str = "auto"


class UpdateKeysReq(BaseModel):
    gemini_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None
    anthropic_api_key: Optional[str] = None
    elevenlabs_api_key: Optional[str] = None
    gemini_model: Optional[str] = None
    openai_model: Optional[str] = None
    anthropic_model: Optional[str] = None


class CreateTaskReq(BaseModel):
    title: str = Field(..., min_length=1, max_length=240)
    category: str = "general"
    priority: str = "medium"
    notes: str = ""


class UpdateTaskReq(BaseModel):
    status: Optional[str] = None
    title: Optional[str] = None
    priority: Optional[str] = None
    notes: Optional[str] = None


class SaveMemoryReq(BaseModel):
    key: str = Field(..., min_length=1, max_length=120)
    value: str = Field(..., min_length=1, max_length=4000)
    category: str = "general"


class SaveWorkflowReq(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    description: str = ""
    steps: List[Dict[str, Any]] = Field(..., min_length=1)


class VoiceSpeakReq(BaseModel):
    text: str = Field(..., min_length=1, max_length=2500)
    voice_id: Optional[str] = None


def create_app(app_settings: Optional[Settings] = None) -> FastAPI:
    cfg = app_settings or default_settings
    storage = Storage(cfg.db_path)
    registry = ToolRegistry()
    register_dev_tools(registry, cfg)
    register_media_tools(registry, cfg)
    register_content_tools(registry, cfg)
    register_workflow_tools(registry, storage)

    router = TriCoreRouter()
    agent = ForgePilotAgent(settings=cfg, storage=storage, registry=registry, router=router)

    app = FastAPI(
        title="AGENT # — Tri-Core Personal AI Agent",
        version="1.0.0",
        description="Personal AI agent combining Gemini, OpenAI, and Anthropic for software developers & content creators.",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Expose components on app.state for tests and introspection
    app.state.settings = cfg
    app.state.storage = storage
    app.state.registry = registry
    app.state.router = router
    app.state.agent = agent

    # ---------- System & Config ----------

    @app.get("/api/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "ffmpeg_available": bool(shutil.which("ffmpeg")),
            "ffprobe_available": bool(shutil.which("ffprobe")),
            "workspace": str(cfg.workspace_dir),
            "providers": cfg.provider_availability(),
            "tool_count": len(registry.list_tools_metadata()),
        }

    @app.get("/api/config")
    def get_config() -> Dict[str, Any]:
        return {
            "providers": cfg.provider_availability(),
            "workspace": str(cfg.workspace_dir),
            "skills": list_skills_dict(),
            "tools": registry.list_tools_metadata(),
        }

    @app.post("/api/config/keys")
    def update_keys(req: UpdateKeysReq) -> Dict[str, Any]:
        cfg.set_runtime_keys(
            gemini_api_key=req.gemini_api_key,
            openai_api_key=req.openai_api_key,
            anthropic_api_key=req.anthropic_api_key,
            elevenlabs_api_key=req.elevenlabs_api_key,
            gemini_model=req.gemini_model,
            openai_model=req.openai_model,
            anthropic_model=req.anthropic_model,
        )
        return {"ok": True, "providers": cfg.provider_availability()}

    @app.get("/api/skills")
    def get_skills() -> Dict[str, Any]:
        return {"skills": list_skills_dict()}

    @app.get("/api/tools")
    def get_tools() -> Dict[str, Any]:
        return {"tools": registry.list_tools_metadata()}

    # ---------- Sessions & Chat ----------

    @app.get("/api/sessions")
    def list_sessions() -> Dict[str, Any]:
        sessions = storage.list_sessions()
        if not sessions:
            first = storage.create_session("Studio Session")
            sessions = [first]
        return {"sessions": sessions}

    @app.post("/api/sessions")
    def create_session(req: CreateSessionReq) -> Dict[str, Any]:
        sess = storage.create_session(title=req.title, skill_id=req.skill_id, mode=req.mode)
        return {"session": sess}

    @app.get("/api/sessions/{session_id}")
    def get_session_detail(session_id: str) -> Dict[str, Any]:
        sess = storage.get_session(session_id)
        if not sess:
            raise HTTPException(status_code=404, detail="Session not found")
        return {"session": sess, "messages": storage.get_messages(session_id)}

    @app.delete("/api/sessions/{session_id}")
    def delete_session(session_id: str) -> Dict[str, Any]:
        ok = storage.delete_session(session_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Session not found")
        return {"ok": True}

    @app.post("/api/chat/stream")
    async def chat_stream(req: ChatReq) -> StreamingResponse:
        async def event_generator():
            try:
                async for event in agent.run_stream(
                    session_id=req.session_id,
                    user_message=req.message,
                    skill_id=req.skill_id,
                    mode=req.mode,
                ):
                    yield f"data: {json.dumps(event, default=str)}\n\n"
            except Exception as exc:
                err_payload = {"type": "error", "error": f"{type(exc).__name__}: {exc}"}
                yield f"data: {json.dumps(err_payload)}\n\n"

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/chat")
    async def chat_once(req: ChatReq) -> Dict[str, Any]:
        return await agent.run_once(
            session_id=req.session_id,
            user_message=req.message,
            skill_id=req.skill_id,
            mode=req.mode,
        )

    @app.post("/api/voice/speak")
    async def voice_speak(req: VoiceSpeakReq) -> Dict[str, Any]:
        """Generate accessible HD spoken audio via ElevenLabs for any assistant message."""
        import uuid as _uuid

        out_rel = f"media/tts_{_uuid.uuid4().hex[:8]}.mp3"
        res = await registry.execute(
            "generate_voiceover",
            {"text": req.text, "output_path": out_rel, "voice_id": req.voice_id},
        )
        if not res.get("ok"):
            raise HTTPException(status_code=400, detail=res.get("error", "TTS generation failed"))
        return res

    # ---------- Tasks, Memory, Workflows ----------

    @app.get("/api/tasks")
    def list_tasks(status: Optional[str] = None) -> Dict[str, Any]:
        return {"tasks": storage.list_tasks(status=status)}

    @app.post("/api/tasks")
    def create_task(req: CreateTaskReq) -> Dict[str, Any]:
        return {"task": storage.create_task(req.title, req.category, req.priority, req.notes)}

    @app.patch("/api/tasks/{task_id}")
    def update_task(task_id: str, req: UpdateTaskReq) -> Dict[str, Any]:
        updated = storage.update_task(task_id, req.status, req.title, req.priority, req.notes)
        if not updated:
            raise HTTPException(status_code=404, detail="Task not found")
        return {"task": updated}

    @app.delete("/api/tasks/{task_id}")
    def delete_task(task_id: str) -> Dict[str, Any]:
        if not storage.delete_task(task_id):
            raise HTTPException(status_code=404, detail="Task not found")
        return {"ok": True}

    @app.get("/api/memory")
    def list_memory(query: str = "") -> Dict[str, Any]:
        return {"memories": storage.recall_memory(query)}

    @app.post("/api/memory")
    def save_memory(req: SaveMemoryReq) -> Dict[str, Any]:
        return {"memory": storage.save_memory(req.key, req.value, req.category)}

    @app.delete("/api/memory/{key}")
    def delete_memory(key: str) -> Dict[str, Any]:
        if not storage.delete_memory(key):
            raise HTTPException(status_code=404, detail="Memory key not found")
        return {"ok": True}

    @app.get("/api/workflows")
    def list_workflows() -> Dict[str, Any]:
        return {"workflows": storage.list_workflows()}

    @app.post("/api/workflows")
    def save_workflow(req: SaveWorkflowReq) -> Dict[str, Any]:
        return {"workflow": storage.save_workflow(req.name, req.description, req.steps)}

    @app.post("/api/workflows/{workflow_id}/run")
    async def run_workflow_endpoint(workflow_id: str) -> Dict[str, Any]:
        res = await registry.execute("run_workflow", {"workflow_id_or_name": workflow_id})
        if not res.get("ok"):
            raise HTTPException(status_code=400, detail=res.get("error", "Workflow failed"))
        return res

    @app.delete("/api/workflows/{workflow_id}")
    def delete_workflow(workflow_id: str) -> Dict[str, Any]:
        if not storage.delete_workflow(workflow_id):
            raise HTTPException(status_code=404, detail="Workflow not found")
        return {"ok": True}

    # ---------- Workspace Files & Media Upload/Preview ----------

    @app.get("/api/files")
    async def list_workspace_files() -> Dict[str, Any]:
        res = await registry.execute("list_files", {"path": ".", "max_depth": 4})
        files = [f for f in res.get("files", []) if f.get("type") == "file"]
        for f in files:
            p = f["path"]
            ext = Path(p).suffix.lower()
            if ext in (".mp4", ".mov", ".webm", ".mkv"):
                f["kind"] = "video"
            elif ext in (".mp3", ".wav", ".m4a", ".ogg"):
                f["kind"] = "audio"
            elif ext in (".png", ".jpg", ".jpeg", ".webp", ".gif"):
                f["kind"] = "image"
            else:
                f["kind"] = "code"
            f["url"] = f"/api/files/raw?path={p}"
        return {"files": files}

    @app.post("/api/files/upload")
    async def upload_file(
        file: UploadFile = File(...),
        folder: str = Query(default="media"),
    ) -> Dict[str, Any]:
        safe_folder = "media" if folder not in ("media", "scripts", "projects") else folder
        clean_name = Path(file.filename or "upload.bin").name
        dest = cfg.resolve_workspace_path(f"{safe_folder}/{clean_name}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        content = await file.read()
        if len(content) > 100 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="File exceeds 100MB upload limit.")
        dest.write_bytes(content)
        rel = str(dest.relative_to(cfg.workspace_dir))
        return {
            "ok": True,
            "path": rel,
            "url": f"/api/files/raw?path={rel}",
            "size_bytes": len(content),
        }

    @app.get("/api/files/raw")
    def serve_workspace_file(path: str = Query(..., min_length=1)) -> FileResponse:
        try:
            target = cfg.resolve_workspace_path(path)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail=str(exc))
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail="File not found")
        return FileResponse(str(target))

    # ---------- Static Frontend ----------

    static_dir = BASE_DIR / "static"
    static_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/")
    def index() -> FileResponse:
        index_file = static_dir / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="Frontend index.html not built yet")
        return FileResponse(str(index_file))

    return app


app = create_app()
