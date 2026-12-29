"""FastAPI application serving the AGENT # API, SSE chat stream, media assets, and web studio UI."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit

from fastapi import FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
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


MEDIA_SESSION_COOKIE = "agent_media_session"
UPLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MiB


# ---------- Security Helpers ----------


def _require_access_token(cfg: Settings) -> str:
    token = (cfg.access_token or "").strip()
    if not token:
        raise RuntimeError(
            "FORGEPILOT_ACCESS_TOKEN must be set to a non-empty secret before starting AGENT #."
        )
    return token


def _media_cookie_value(access_token: str) -> str:
    return hmac.new(
        access_token.encode("utf-8"),
        b"agent-sharp:media-session:v1",
        hashlib.sha256,
    ).hexdigest()


def _extract_hostname(host_header: str) -> Optional[str]:
    raw = (host_header or "").strip().lower()
    if not raw or any(c.isspace() for c in raw) or "/" in raw or "@" in raw:
        return None
    if raw.startswith("["):
        end = raw.find("]")
        if end == -1:
            return None
        host = raw[: end + 1]
        rest = raw[end + 1 :]
        if rest and (not rest.startswith(":") or not rest[1:].isdigit()):
            return None
        return host
    if ":" in raw:
        host, port = raw.rsplit(":", 1)
        if not port.isdigit():
            return None
        return host or None
    return raw


def _is_allowed_host(host_header: str, allowed_hosts: tuple[str, ...]) -> bool:
    hostname = _extract_hostname(host_header)
    if not hostname:
        return False
    return hostname in allowed_hosts


def _is_allowed_origin(
    origin_header: str,
    request_host_header: str,
    allowed_hosts: tuple[str, ...],
) -> bool:
    raw_origin = (origin_header or "").strip()
    if not raw_origin:
        return True
    try:
        parsed = urlsplit(raw_origin)
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        return False
    if parsed.path not in ("", "/"):
        return False
    origin_netloc = parsed.netloc.lower()
    if not _is_allowed_host(origin_netloc, allowed_hosts):
        return False
    req_host = (request_host_header or "").strip().lower()
    return origin_netloc == req_host


def _extract_request_token(request: Request) -> str:
    auth = request.headers.get("authorization", "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return request.headers.get("x-access-token", "").strip()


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


def create_app(
    app_settings: Optional[Settings] = None,
    *,
    _defer_token_check: bool = False,
) -> FastAPI:
    cfg = app_settings or default_settings
    if not _defer_token_check:
        _require_access_token(cfg)

    storage = Storage(cfg.db_path)
    registry = ToolRegistry()
    register_dev_tools(registry, cfg)
    register_media_tools(registry, cfg)
    register_content_tools(registry, cfg)
    register_workflow_tools(registry, storage, cfg)

    router = TriCoreRouter()
    agent = ForgePilotAgent(settings=cfg, storage=storage, registry=registry, router=router)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        _require_access_token(cfg)
        yield

    app = FastAPI(
        title="AGENT # — Tri-Core Personal AI Agent",
        version="1.0.0",
        description="Personal AI agent combining Gemini, OpenAI, and Anthropic for software developers & content creators.",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def security_middleware(request: Request, call_next):
        host_header = request.headers.get("host", "")
        if not _is_allowed_host(host_header, cfg.allowed_hosts):
            return JSONResponse(
                {"detail": "Forbidden: unknown or disallowed Host header."},
                status_code=403,
            )

        origin_header = request.headers.get("origin", "")
        if origin_header and not _is_allowed_origin(origin_header, host_header, cfg.allowed_hosts):
            return JSONResponse(
                {"detail": "Forbidden: foreign Origin header rejected."},
                status_code=403,
            )

        path = request.url.path
        if path == "/api" or path.startswith("/api/"):
            expected_token = (cfg.access_token or "").strip()
            if not expected_token:
                return JSONResponse(
                    {"detail": "Server misconfigured: FORGEPILOT_ACCESS_TOKEN is not set."},
                    status_code=500,
                )

            provided = _extract_request_token(request)
            authed = bool(provided) and hmac.compare_digest(provided, expected_token)

            # Allow HttpOnly SameSite=Strict media cookie solely for read-only media previews
            if not authed and request.method in ("GET", "HEAD") and path == "/api/files/raw":
                cookie_val = request.cookies.get(MEDIA_SESSION_COOKIE, "")
                expected_cookie = _media_cookie_value(expected_token)
                authed = bool(cookie_val) and hmac.compare_digest(cookie_val, expected_cookie)

            if not authed:
                return JSONResponse(
                    {"detail": "Unauthorized: valid access token required."},
                    status_code=401,
                    headers={"WWW-Authenticate": "Bearer"},
                )

        return await call_next(request)

    # Expose components on app.state for tests and introspection
    app.state.settings = cfg
    app.state.storage = storage
    app.state.registry = registry
    app.state.router = router
    app.state.agent = agent

    # ---------- Auth Session Cookie for Browser Media Previews ----------

    @app.post("/api/auth/session")
    def establish_media_session(response: Response) -> Dict[str, Any]:
        token = _require_access_token(cfg)
        response.set_cookie(
            key=MEDIA_SESSION_COOKIE,
            value=_media_cookie_value(token),
            httponly=True,
            samesite="strict",
            path="/api/files/raw",
        )
        return {"ok": True}

    @app.post("/api/auth/logout")
    def clear_media_session(response: Response) -> Dict[str, Any]:
        response.delete_cookie(key=MEDIA_SESSION_COOKIE, path="/api/files/raw")
        return {"ok": True}

    # ---------- System & Config ----------

    @app.get("/api/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "ffmpeg_available": bool(shutil.which("ffmpeg")),
            "ffprobe_available": bool(shutil.which("ffprobe")),
            "workspace": str(cfg.workspace_dir),
            "shell_enabled": cfg.enable_shell,
            "providers": cfg.provider_availability(),
            "tool_count": len(registry.list_tools_metadata()),
        }

    @app.get("/api/config")
    def get_config() -> Dict[str, Any]:
        return {
            "providers": cfg.provider_availability(),
            "workspace": str(cfg.workspace_dir),
            "shell_enabled": cfg.enable_shell,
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
        """Generate accessible spoken audio for any assistant message."""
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
        if not cfg.enable_shell and any(step.get("tool") == "run_shell" for step in req.steps):
            raise HTTPException(
                status_code=403,
                detail="Workflow step 'run_shell' is disabled by default. Set FORGEPILOT_ENABLE_SHELL=true to opt in.",
            )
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

    SAFE_INLINE_MEDIA_TYPES: Dict[str, str] = {
        ".mp4": "video/mp4",
        ".webm": "video/webm",
        ".mov": "video/quicktime",
        ".mp3": "audio/mpeg",
        ".wav": "audio/wav",
        ".ogg": "audio/ogg",
        ".m4a": "audio/mp4",
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".gif": "image/gif",
    }
    SAFE_PLAIN_TEXT_EXTENSIONS = {
        ".txt",
        ".md",
        ".srt",
        ".json",
        ".py",
        ".css",
        ".yaml",
        ".yml",
        ".toml",
        ".csv",
        ".log",
    }
    RAW_FILE_SECURITY_HEADERS = {
        "X-Content-Type-Options": "nosniff",
        "Content-Security-Policy": (
            "sandbox; default-src 'none'; script-src 'none'; object-src 'none'; "
            "base-uri 'none'; frame-ancestors 'none'"
        ),
        "Referrer-Policy": "no-referrer",
    }

    @app.post("/api/files/upload")
    async def upload_file(
        request: Request,
        file: UploadFile = File(...),
        folder: str = Query(default="media"),
    ) -> Dict[str, Any]:
        raw_filename = file.filename or "upload.bin"
        if any(part.lower() == ".git" for part in Path(folder).parts) or any(
            part.lower() == ".git" for part in Path(raw_filename.replace("\\", "/")).parts
        ):
            await file.close()
            raise HTTPException(status_code=403, detail="Access denied: writing to .git paths is forbidden.")

        safe_folder = "media" if folder not in ("media", "scripts", "projects") else folder
        clean_name = Path(raw_filename.replace("\\", "/")).name
        if clean_name in ("", ".", ".."):
            await file.close()
            raise HTTPException(status_code=400, detail="Invalid upload filename.")

        try:
            dest = cfg.resolve_write_path(f"{safe_folder}/{clean_name}")
        except ValueError as exc:
            await file.close()
            raise HTTPException(status_code=403, detail=str(exc))

        dest.parent.mkdir(parents=True, exist_ok=True)

        max_bytes = cfg.max_upload_bytes
        content_length = request.headers.get("content-length")
        if content_length and content_length.isdigit() and int(content_length) > max_bytes:
            await file.close()
            raise HTTPException(status_code=413, detail="File exceeds 100MB upload limit.")

        total_bytes = 0
        tmp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=str(dest.parent), prefix=".upload_", delete=False
            ) as tf:
                tmp_path = Path(tf.name)
                while True:
                    chunk = await file.read(UPLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail="File exceeds 100MB upload limit.",
                        )
                    tf.write(chunk)

            os.replace(str(tmp_path), str(dest))
            tmp_path = None
        finally:
            await file.close()
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

        rel = str(dest.relative_to(cfg.workspace_dir))
        return {
            "ok": True,
            "path": rel,
            "url": f"/api/files/raw?path={rel}",
            "size_bytes": total_bytes,
        }

    @app.get("/api/files/raw")
    def serve_workspace_file(path: str = Query(..., min_length=1)) -> FileResponse:
        try:
            target = cfg.resolve_workspace_path(path)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail=str(exc))
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail="File not found")

        ext = target.suffix.lower()
        if ext in SAFE_INLINE_MEDIA_TYPES:
            return FileResponse(
                str(target),
                media_type=SAFE_INLINE_MEDIA_TYPES[ext],
                headers=RAW_FILE_SECURITY_HEADERS,
            )
        if ext in SAFE_PLAIN_TEXT_EXTENSIONS:
            return FileResponse(
                str(target),
                media_type="text/plain; charset=utf-8",
                headers=RAW_FILE_SECURITY_HEADERS,
            )
        # Force attachment + octet-stream for HTML, SVG, XML, JS, and unknown types so
        # uploaded or AI-written files can never execute scripts in the app origin.
        return FileResponse(
            str(target),
            media_type="application/octet-stream",
            filename=target.name,
            content_disposition_type="attachment",
            headers=RAW_FILE_SECURITY_HEADERS,
        )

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


app = create_app(_defer_token_check=True)
