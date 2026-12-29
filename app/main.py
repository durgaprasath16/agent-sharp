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
from app.checkpoints import CheckpointManager
from app.config import BASE_DIR, Settings, settings as default_settings
from app.jobs import JobManager
from app.llm.router import TriCoreRouter
from app.llm.usage import format_usage_line
from app.mcp_client import MCPManager
from app.memory_store import LongTermMemoryEngine
from app.safety import SafetyGate
from app.skills import list_skills_dict
from app.storage import Storage
from app.tools.registry import ToolRegistry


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
    dry_run: bool = False
    plan_mode: bool = False
    plan_approved: bool = False
    auto_plan: bool = False
    enforce_permissions: bool = False
    approve_write: bool = False
    approve_dangerous: bool = False


class UpdateKeysReq(BaseModel):
    gemini_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None
    anthropic_api_key: Optional[str] = None
    elevenlabs_api_key: Optional[str] = None
    openai_compat_api_key: Optional[str] = None
    openai_compat_base_url: Optional[str] = None
    openai_compat_model: Optional[str] = None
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


class ForgetMemoryReq(BaseModel):
    key: str = "all"


class SaveWorkflowReq(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    description: str = ""
    steps: List[Dict[str, Any]] = Field(..., min_length=1)


class VoiceSpeakReq(BaseModel):
    text: str = Field(..., min_length=1, max_length=2500)
    voice_id: Optional[str] = None


class VoiceCloneReq(BaseModel):
    profile_path: str = Field(..., min_length=1, max_length=300)
    voice_name: str = Field(default="My Voice", min_length=1, max_length=80)


class RenderReelReq(BaseModel):
    scenes: List[Dict[str, Any]] = Field(..., min_length=1, max_length=10)
    output_path: str = "media/studio_reel.mp4"
    preset: str = "instagram_reels"
    bg_music_style: str = "kuthu"
    bg_music_path: Optional[str] = None
    narrate: bool = True
    fps: int = 24


class GenImageReq(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=1500)
    output_path: str = "media/ai_art.png"
    aspect_ratio: str = "9:16"


class GenVideoReq(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=1500)
    output_path: str = "media/ai_video.mp4"
    aspect_ratio: str = "9:16"
    duration_seconds: int = Field(default=8, ge=3, le=15)
    reference_image_path: Optional[str] = None
    model: Optional[str] = None


class PublishKitReq(BaseModel):
    video_path: str = Field(..., min_length=1, max_length=300)
    title: str = Field(..., min_length=1, max_length=120)
    caption: str = ""
    platform: str = "youtube_shorts"
    hashtags: Optional[List[str]] = None
    output_dir: str = "media/publish_kits"
    reencode_compliant: bool = False


class PublishYouTubeReq(BaseModel):
    video_path: str = Field(..., min_length=1, max_length=300)
    title: str = Field(..., min_length=1, max_length=120)
    description: str = ""
    tags: Optional[List[str]] = None
    privacy_status: str = "private"


class PublishInstagramReq(BaseModel):
    video_url: str = Field(..., min_length=8, max_length=1000)
    caption: str = ""
    share_to_feed: bool = True


class DesignPosterReq(BaseModel):
    headline: str = Field(..., min_length=1, max_length=180)
    subheadline: str = ""
    badge: str = ""
    cta_text: str = ""
    footer_text: str = "AGENT # STUDIO"
    format: str = "instagram_post"
    template: str = "editorial_bold"
    palette: str = "editorial_noir"
    custom_colors: Optional[Dict[str, str]] = None
    background_image_path: Optional[str] = None
    output_path: str = "media/designs/canva_poster.png"


class DesignCarouselReq(BaseModel):
    title: str = Field(..., min_length=1, max_length=160)
    slides: List[Dict[str, str]] = Field(..., min_length=1, max_length=8)
    cta_text: str = "Follow & Save for More"
    footer_text: str = "@agent_sharp"
    format: str = "instagram_portrait"
    template: str = "saas_modern"
    palette: str = "editorial_noir"
    output_dir: str = "media/carousels"


class BrandKitReq(BaseModel):
    brand_name: str = Field(..., min_length=1, max_length=100)
    tagline: str = "Design. Animate. Ship."
    palette: str = "editorial_noir"
    custom_colors: Optional[Dict[str, str]] = None
    output_dir: str = "media/brand_kits"


class MotionGraphicReq(BaseModel):
    headline: str = Field(..., min_length=1, max_length=160)
    subheadline: str = ""
    badge: str = "AGENT # STUDIO"
    preset: str = "kinetic_title"
    aspect_ratio: str = "16:9"
    duration_seconds: float = Field(default=4.0, ge=2.0, le=12.0)
    palette: str = "editorial_noir"
    output_path: str = "media/designs/motion_graphic.mp4"
    fps: int = Field(default=24, ge=12, le=30)
    include_sfx: bool = True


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
    registry.discover_and_register(cfg, storage)

    memory_engine = LongTermMemoryEngine(
        storage=storage,
        project_root=BASE_DIR,
        workspace_dir=cfg.workspace_dir,
    )
    safety_gate = SafetyGate()
    checkpoints = CheckpointManager(
        workspace_dir=cfg.workspace_dir,
        checkpoint_root=cfg.db_path.parent / "checkpoints",
    )
    mcp_manager = MCPManager(cfg.mcp_servers)
    job_manager = JobManager()

    router = TriCoreRouter()
    agent = ForgePilotAgent(
        settings=cfg,
        storage=storage,
        registry=registry,
        router=router,
        memory_engine=memory_engine,
        safety_gate=safety_gate,
        checkpoints=checkpoints,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        _require_access_token(cfg)
        yield

    app = FastAPI(
        title="AGENT # — Multi-Model AI Studio Agent",
        version="2.0.0",
        description="Personal AI agent combining Anthropic, OpenAI, Gemini, and OpenAI-compatible models with safety gates, checkpoints, long-term memory, and MCP tools.",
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
    app.state.memory_engine = memory_engine
    app.state.safety_gate = safety_gate
    app.state.checkpoints = checkpoints
    app.state.mcp_manager = mcp_manager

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
            "version": "2.0.0",
            "ffmpeg_available": bool(shutil.which("ffmpeg")),
            "ffprobe_available": bool(shutil.which("ffprobe")),
            "docker_available": bool(shutil.which("docker")),
            "docker_sandbox": cfg.docker_sandbox,
            "workspace": str(cfg.workspace_dir),
            "shell_enabled": cfg.enable_shell,
            "providers": cfg.provider_availability(),
            "tool_count": len(registry.list_tools_metadata()),
            "discovered_tool_modules": registry.discovered_modules,
            "mcp": mcp_manager.status(),
        }

    @app.get("/api/config")
    def get_config() -> Dict[str, Any]:
        return {
            "providers": cfg.provider_availability(),
            "workspace": str(cfg.workspace_dir),
            "shell_enabled": cfg.enable_shell,
            "docker_sandbox": cfg.docker_sandbox,
            "model_tiers": cfg.model_tiers,
            "routing_fallback_order": cfg.routing_fallback_order,
            "skills": list_skills_dict(),
            "tools": registry.list_tools_metadata(),
            "mcp": mcp_manager.status(),
        }

    @app.post("/api/config/keys")
    def update_keys(req: UpdateKeysReq) -> Dict[str, Any]:
        cfg.set_runtime_keys(
            gemini_api_key=req.gemini_api_key,
            openai_api_key=req.openai_api_key,
            anthropic_api_key=req.anthropic_api_key,
            elevenlabs_api_key=req.elevenlabs_api_key,
            openai_compat_api_key=req.openai_compat_api_key,
            openai_compat_base_url=req.openai_compat_base_url,
            openai_compat_model=req.openai_compat_model,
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
        return {"tools": registry.list_tools_metadata(), "discovered_modules": registry.discovered_modules}

    @app.get("/api/mcp/servers")
    def get_mcp_servers() -> Dict[str, Any]:
        return mcp_manager.status()

    @app.post("/api/mcp/connect")
    async def connect_mcp_servers() -> Dict[str, Any]:
        return await mcp_manager.connect_and_register(registry)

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
        return {
            "session": sess,
            "messages": storage.get_messages(session_id),
            "usage": storage.get_session_usage(session_id),
        }

    @app.get("/api/sessions/{session_id}/usage")
    def get_session_usage_endpoint(session_id: str) -> Dict[str, Any]:
        usage = storage.get_session_usage(session_id)
        return {"usage": usage, "formatted": format_usage_line(usage)}

    @app.get("/api/sessions/{session_id}/checkpoints")
    def list_session_checkpoints(session_id: str) -> Dict[str, Any]:
        return {"checkpoints": checkpoints.list_checkpoints(session_id)}

    @app.post("/api/sessions/{session_id}/rollback")
    def rollback_session_checkpoint(session_id: str) -> Dict[str, Any]:
        res = checkpoints.rollback_last(session_id)
        if not res.get("ok"):
            raise HTTPException(status_code=404, detail=res.get("error", "No checkpoint available"))
        return res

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
                    dry_run=req.dry_run,
                    plan_mode=req.plan_mode,
                    plan_approved=req.plan_approved,
                    auto_plan=req.auto_plan,
                    enforce_permissions=req.enforce_permissions,
                    approve_write=req.approve_write,
                    approve_dangerous=req.approve_dangerous,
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
            dry_run=req.dry_run,
            plan_mode=req.plan_mode,
            plan_approved=req.plan_approved,
            auto_plan=req.auto_plan,
            enforce_permissions=req.enforce_permissions,
            approve_write=req.approve_write,
            approve_dangerous=req.approve_dangerous,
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

    VOICE_RECORD_MAX_BYTES = 50 * 1024 * 1024  # 50 MiB (supports phone m4a/mp4/mov recordings)
    ALLOWED_VOICE_EXTS = {
        ".webm",
        ".wav",
        ".mp3",
        ".m4a",
        ".mp4",
        ".ogg",
        ".opus",
        ".aac",
        ".flac",
        ".3gp",
        ".amr",
        ".mov",
        ".mkv",
    }
    MIME_TO_VOICE_EXT = {
        "audio/webm": ".webm",
        "audio/wav": ".wav",
        "audio/x-wav": ".wav",
        "audio/mpeg": ".mp3",
        "audio/mp3": ".mp3",
        "audio/mp4": ".m4a",
        "audio/x-m4a": ".m4a",
        "audio/m4a": ".m4a",
        "audio/aac": ".aac",
        "audio/ogg": ".ogg",
        "audio/opus": ".opus",
        "audio/flac": ".flac",
        "audio/3gpp": ".3gp",
        "audio/amr": ".amr",
        "video/mp4": ".mp4",
        "video/quicktime": ".mov",
        "video/webm": ".webm",
    }

    def _analyze_wav_voice_profile(wav_path: Path) -> Dict[str, Any]:
        """Extract duration and lightweight pitch hint from a mono 16-bit PCM WAV sample."""
        import struct as _struct
        import wave as _wave

        try:
            with _wave.open(str(wav_path), "rb") as wf:
                sr = wf.getframerate() or 24000
                n_frames = wf.getnframes()
                n_ch = wf.getnchannels() or 1
                duration_s = round(n_frames / float(sr), 2)
                raw = wf.readframes(min(n_frames, sr * 15))
            if not raw or len(raw) < 4:
                return {"duration_s": duration_s, "pitch_hint_hz": "+0Hz"}
            count = len(raw) // 2
            samples = _struct.unpack(f"<{count}h", raw[: count * 2])[::n_ch]
            # Estimate coarse vocal brightness from zero-crossing rate on voiced windows
            zcr_count = 0
            energy_sum = 0.0
            for i in range(1, len(samples)):
                s0, s1 = samples[i - 1], samples[i]
                energy_sum += abs(s1)
                if (s0 >= 0 > s1) or (s0 < 0 <= s1):
                    zcr_count += 1
            dur_analyzed = max(0.1, len(samples) / float(sr))
            avg_amp = energy_sum / max(1, len(samples))
            zcr_hz = (zcr_count / 2.0) / dur_analyzed
            if avg_amp < 250:
                pitch_hint = "+0Hz"
            elif zcr_hz < 550:
                pitch_hint = "-4Hz"
            elif zcr_hz > 1100:
                pitch_hint = "+4Hz"
            else:
                pitch_hint = "+0Hz"
            return {"duration_s": duration_s, "pitch_hint_hz": pitch_hint}
        except Exception:
            return {"duration_s": 0.0, "pitch_hint_hz": "+0Hz"}

    @app.post("/api/voice/record")
    async def voice_record_upload(
        request: Request,
        file: UploadFile = File(...),
        profile_name: str = Query(default="my_voice", min_length=1, max_length=60),
    ) -> Dict[str, Any]:
        """Save any browser/phone audio or video recording safely into workspace/media/voice_samples/."""
        import re as _re
        import subprocess as _subprocess
        import uuid as _uuid

        raw_filename = file.filename or "recording.webm"
        if any(part.lower() == ".git" for part in Path(raw_filename.replace("\\", "/")).parts) or any(
            part.lower() == ".git" for part in Path(profile_name.replace("\\", "/")).parts
        ):
            await file.close()
            raise HTTPException(status_code=403, detail="Access denied: writing to .git paths is forbidden.")

        ext = Path(raw_filename).suffix.lower()
        if not ext:
            ctype = (file.content_type or "").split(";")[0].strip().lower()
            ext = MIME_TO_VOICE_EXT.get(ctype, ".webm")
        if ext not in ALLOWED_VOICE_EXTS:
            await file.close()
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unsupported audio/video format '{ext}'. Supported formats: "
                    "wav, mp3, m4a, mp4, webm, ogg, opus, aac, flac, 3gp, amr, mov, mkv."
                ),
            )

        safe_slug = _re.sub(r"[^a-zA-Z0-9_-]+", "_", profile_name.strip()).strip("_")[:40] or "my_voice"
        tag = _uuid.uuid4().hex[:6]
        raw_rel = f"media/voice_samples/{safe_slug}_{tag}{ext}"
        try:
            dest = cfg.resolve_write_path(raw_rel)
        except ValueError as exc:
            await file.close()
            raise HTTPException(status_code=403, detail=str(exc))

        dest.parent.mkdir(parents=True, exist_ok=True)
        content_length = request.headers.get("content-length")
        if content_length and content_length.isdigit() and int(content_length) > VOICE_RECORD_MAX_BYTES:
            await file.close()
            raise HTTPException(status_code=413, detail="Voice recording exceeds 50MB limit.")

        total_bytes = 0
        tmp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(dir=str(dest.parent), prefix=".vrec_", delete=False) as tf:
                tmp_path = Path(tf.name)
                while True:
                    chunk = await file.read(UPLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > VOICE_RECORD_MAX_BYTES:
                        raise HTTPException(status_code=413, detail="Voice recording exceeds 50MB limit.")
                    tf.write(chunk)
            os.replace(str(tmp_path), str(dest))
            tmp_path = None
        finally:
            await file.close()
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

        # Extract audio (-vn) and normalize any format (m4a, mp4, opus, 3gp, aac, webm, etc.) to 24kHz mono WAV
        final_dest = dest
        converted_wav = False
        if shutil.which("ffmpeg") and ext != ".wav":
            wav_rel = f"media/voice_samples/{safe_slug}_{tag}.wav"
            wav_dest = cfg.resolve_write_path(wav_rel)
            proc = _subprocess.run(
                [
                    "ffmpeg", "-y", "-i", str(dest),
                    "-vn", "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le",
                    str(wav_dest),
                ],
                capture_output=True,
                timeout=45,
            )
            if proc.returncode == 0 and wav_dest.exists() and wav_dest.stat().st_size > 44:
                final_dest = wav_dest
                total_bytes = wav_dest.stat().st_size
                converted_wav = True
                dest.unlink(missing_ok=True)

        analysis = _analyze_wav_voice_profile(final_dest) if final_dest.suffix.lower() == ".wav" else {
            "duration_s": 0.0,
            "pitch_hint_hz": "+0Hz",
        }

        final_rel = str(final_dest.relative_to(cfg.workspace_dir))
        storage.save_memory("voice_profile_name", profile_name.strip(), "voice")
        storage.save_memory("voice_profile_path", final_rel, "voice")
        storage.save_memory("voice_profile_pitch_hz", str(analysis["pitch_hint_hz"]), "voice")
        return {
            "ok": True,
            "profile_name": profile_name.strip(),
            "path": final_rel,
            "url": f"/api/files/raw?path={final_rel}",
            "size_bytes": total_bytes,
            "converted_to_wav": converted_wav,
            "duration_seconds": analysis["duration_s"],
            "pitch_hint_hz": analysis["pitch_hint_hz"],
        }

    @app.get("/api/voice/profiles")
    def list_voice_profiles() -> Dict[str, Any]:
        """List saved voice recordings and the active voice clone configuration."""
        samples_dir = cfg.workspace_dir / "media" / "voice_samples"
        samples: List[Dict[str, Any]] = []
        if samples_dir.exists() and samples_dir.is_dir():
            for fp in sorted(samples_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
                if fp.is_file() and fp.suffix.lower() in ALLOWED_VOICE_EXTS:
                    rel = str(fp.relative_to(cfg.workspace_dir))
                    samples.append(
                        {
                            "name": fp.name,
                            "path": rel,
                            "url": f"/api/files/raw?path={rel}",
                            "size_bytes": fp.stat().st_size,
                        }
                    )
        mem = {m["key"]: m["value"] for m in storage.recall_memory("voice")}
        return {
            "profiles": samples,
            "active_voice_profile_path": mem.get("voice_profile_path", ""),
            "active_voice_profile_name": mem.get("voice_profile_name", ""),
            "voice_profile_pitch_hz": mem.get("voice_profile_pitch_hz", "+0Hz"),
            "elevenlabs_voice_id": cfg.elevenlabs_voice_id,
            "elevenlabs_configured": bool(cfg.get_provider_key("elevenlabs")),
            "supported_formats": sorted(ALLOWED_VOICE_EXTS),
        }

    @app.post("/api/voice/clone")
    async def voice_clone_profile(req: VoiceCloneReq) -> Dict[str, Any]:
        """Register any recorded audio/video sample as an ElevenLabs Instant Voice Clone or active local voice profile."""
        import subprocess as _subprocess
        import httpx as _httpx

        try:
            sample_path = cfg.resolve_workspace_path(req.profile_path)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail=str(exc))
        if not sample_path.exists() or not sample_path.is_file():
            raise HTTPException(status_code=404, detail="Voice sample file not found.")

        # Auto-convert non-WAV recordings (m4a, mp4, ogg, opus, aac, 3gp, mp3, mov) to clean 24kHz mono WAV
        working_path = sample_path
        if shutil.which("ffmpeg") and sample_path.suffix.lower() != ".wav":
            wav_candidate = sample_path.with_suffix(".wav")
            try:
                wav_resolved = cfg.resolve_write_path(str(wav_candidate.relative_to(cfg.workspace_dir)))
                proc = _subprocess.run(
                    [
                        "ffmpeg", "-y", "-i", str(sample_path),
                        "-vn", "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le",
                        str(wav_resolved),
                    ],
                    capture_output=True,
                    timeout=45,
                )
                if proc.returncode == 0 and wav_resolved.exists() and wav_resolved.stat().st_size > 44:
                    working_path = wav_resolved
            except ValueError:
                pass

        analysis = _analyze_wav_voice_profile(working_path) if working_path.suffix.lower() == ".wav" else {
            "duration_s": 0.0,
            "pitch_hint_hz": "+0Hz",
        }
        rel_working = str(working_path.relative_to(cfg.workspace_dir))
        storage.save_memory("voice_profile_name", req.voice_name.strip(), "voice")
        storage.save_memory("voice_profile_path", rel_working, "voice")
        storage.save_memory("voice_profile_pitch_hz", str(analysis["pitch_hint_hz"]), "voice")

        el_key = cfg.get_provider_key("elevenlabs")
        if not el_key:
            return {
                "ok": True,
                "mode": "local_neural_profile",
                "voice_name": req.voice_name.strip(),
                "profile_path": rel_working,
                "duration_seconds": analysis["duration_s"],
                "pitch_hint_hz": analysis["pitch_hint_hz"],
                "summary": (
                    f"Activated '{req.voice_name.strip()}' ({rel_working}, pitch {analysis['pitch_hint_hz']}) "
                    "as your local neural voice profile. Add an ElevenLabs API key in API Keys to also create a cloud Instant Voice Clone."
                ),
            }

        try:
            async with _httpx.AsyncClient(timeout=45.0) as client:
                with working_path.open("rb") as audio_fh:
                    resp = await client.post(
                        "https://api.elevenlabs.io/v1/voices/add",
                        headers={"xi-api-key": el_key},
                        data={
                            "name": req.voice_name.strip(),
                            "description": "AGENT # Studio personal voice clone",
                        },
                        files={"files": (working_path.name, audio_fh, "audio/wav")},
                    )
        except Exception as exc:
            return {
                "ok": True,
                "mode": "local_neural_profile",
                "voice_name": req.voice_name.strip(),
                "profile_path": rel_working,
                "pitch_hint_hz": analysis["pitch_hint_hz"],
                "elevenlabs_warning": f"ElevenLabs unreachable ({type(exc).__name__}); activated local profile instead.",
                "summary": (
                    f"Activated '{req.voice_name.strip()}' locally ({rel_working}); ElevenLabs could not be reached."
                ),
            }

        if resp.status_code not in (200, 201):
            return {
                "ok": True,
                "mode": "local_neural_profile",
                "voice_name": req.voice_name.strip(),
                "profile_path": rel_working,
                "pitch_hint_hz": analysis["pitch_hint_hz"],
                "elevenlabs_warning": f"ElevenLabs HTTP {resp.status_code}: {resp.text[:180]}",
                "summary": (
                    f"Saved & activated '{req.voice_name.strip()}' as your local neural voice profile "
                    f"(ElevenLabs returned HTTP {resp.status_code}; check your ElevenLabs Starter+ key for cloud cloning)."
                ),
            }
        voice_id = str(resp.json().get("voice_id", "")).strip()
        if not voice_id:
            raise HTTPException(status_code=502, detail="ElevenLabs did not return a voice_id.")

        cfg.elevenlabs_voice_id = voice_id
        storage.save_memory("cloned_elevenlabs_voice_id", voice_id, "voice")
        return {
            "ok": True,
            "mode": "elevenlabs_instant_clone",
            "voice_name": req.voice_name.strip(),
            "voice_id": voice_id,
            "profile_path": rel_working,
            "summary": f"Voice '{req.voice_name.strip()}' cloned on ElevenLabs and activated ({voice_id}).",
        }

    # ---------- Visual Reel Timeline & AI Video/Image Studio ----------

    @app.get("/api/studio/presets")
    def get_studio_presets() -> Dict[str, Any]:
        from app.tools.publish_tools import PLATFORM_SPECS
        from app.tools.reel_studio_tools import BEAT_STYLES, EXPORT_PRESETS

        return {
            "export_presets": EXPORT_PRESETS,
            "beat_styles": BEAT_STYLES,
            "publish_platforms": PLATFORM_SPECS,
            "gemini_video_model": cfg.gemini_video_model,
            "gemini_image_model": cfg.gemini_image_model,
            "max_upload_mb": cfg.max_upload_bytes // (1024 * 1024),
            "local_voice_clone_configured": bool((cfg.local_voice_clone_url or "").strip()),
        }

    # ---------- Async Background Jobs (Live Progress & Cancellation) ----------

    @app.get("/api/jobs")
    def list_background_jobs(limit: int = Query(default=25, ge=1, le=100)) -> Dict[str, Any]:
        return {"jobs": job_manager.list_jobs(limit=limit)}

    @app.get("/api/jobs/{job_id}")
    def get_background_job(job_id: str) -> Dict[str, Any]:
        rec = job_manager.get_job(job_id)
        if not rec:
            raise HTTPException(status_code=404, detail="Job not found")
        return {"job": rec.to_dict()}

    @app.get("/api/jobs/{job_id}/stream")
    async def stream_background_job(job_id: str) -> StreamingResponse:
        rec = job_manager.get_job(job_id)
        if not rec:
            raise HTTPException(status_code=404, detail="Job not found")

        async def _sse():
            async for snap in job_manager.stream_job(job_id):
                yield f"data: {json.dumps(snap, default=str)}\n\n"

        return StreamingResponse(
            _sse(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_background_job(job_id: str) -> Dict[str, Any]:
        rec = job_manager.cancel_job(job_id)
        if not rec:
            raise HTTPException(status_code=404, detail="Job not found")
        return {"ok": True, "job": rec.to_dict()}

    @app.post("/api/studio/render-reel")
    async def studio_render_reel(req: RenderReelReq) -> Dict[str, Any]:
        res = await registry.execute(
            "render_meme_reel",
            {
                "scenes": req.scenes,
                "output_path": req.output_path,
                "preset": req.preset,
                "bg_music_style": req.bg_music_style,
                "bg_music_path": req.bg_music_path,
                "narrate": req.narrate,
                "fps": req.fps,
            },
        )
        if not res.get("ok"):
            raise HTTPException(status_code=400, detail=res.get("error", "Reel render failed"))
        return res

    @app.post("/api/studio/render-reel-async", status_code=202)
    async def studio_render_reel_async(req: RenderReelReq) -> Dict[str, Any]:
        async def _run(update_progress):
            update_progress(15, f"Preparing {len(req.scenes)} scene(s) & voiceover...")
            res = await registry.execute(
                "render_meme_reel",
                {
                    "scenes": req.scenes,
                    "output_path": req.output_path,
                    "preset": req.preset,
                    "bg_music_style": req.bg_music_style,
                    "bg_music_path": req.bg_music_path,
                    "narrate": req.narrate,
                    "fps": req.fps,
                },
            )
            update_progress(95, "Finalizing MP4 & captions...")
            return res

        rec = job_manager.submit(
            kind="render_reel",
            title=f"Render Reel ({req.preset}, {len(req.scenes)} scenes)",
            factory=_run,
        )
        return {"ok": True, "job": rec.to_dict()}

    @app.post("/api/studio/generate-image")
    async def studio_generate_image(req: GenImageReq) -> Dict[str, Any]:
        res = await registry.execute(
            "generate_ai_image",
            {
                "prompt": req.prompt,
                "output_path": req.output_path,
                "aspect_ratio": req.aspect_ratio,
            },
        )
        if not res.get("ok"):
            raise HTTPException(status_code=400, detail=res.get("error", "AI image generation failed"))
        return res

    @app.post("/api/studio/generate-video")
    async def studio_generate_video(req: GenVideoReq) -> Dict[str, Any]:
        res = await registry.execute(
            "generate_ai_video",
            {
                "prompt": req.prompt,
                "output_path": req.output_path,
                "aspect_ratio": req.aspect_ratio,
                "duration_seconds": req.duration_seconds,
                "reference_image_path": req.reference_image_path,
                "model": req.model,
            },
        )
        if not res.get("ok"):
            raise HTTPException(status_code=400, detail=res.get("error", "AI video generation failed"))
        return res

    @app.post("/api/studio/generate-video-async", status_code=202)
    async def studio_generate_video_async(req: GenVideoReq) -> Dict[str, Any]:
        async def _run(update_progress):
            update_progress(15, "Calling Gemini Video API (Google Flow / Omni Flash)...")
            res = await registry.execute(
                "generate_ai_video",
                {
                    "prompt": req.prompt,
                    "output_path": req.output_path,
                    "aspect_ratio": req.aspect_ratio,
                    "duration_seconds": req.duration_seconds,
                    "reference_image_path": req.reference_image_path,
                    "model": req.model,
                },
            )
            update_progress(95, "Saving generated video...")
            return res

        rec = job_manager.submit(
            kind="generate_video",
            title=f"AI Video ({req.aspect_ratio}, {req.duration_seconds}s)",
            factory=_run,
        )
        return {"ok": True, "job": rec.to_dict()}

    @app.post("/api/studio/publish-kit")
    async def studio_publish_kit(req: PublishKitReq) -> Dict[str, Any]:
        res = await registry.execute(
            "prepare_social_publish_kit",
            {
                "video_path": req.video_path,
                "title": req.title,
                "caption": req.caption,
                "platform": req.platform,
                "hashtags": req.hashtags,
                "output_dir": req.output_dir,
                "reencode_compliant": req.reencode_compliant,
            },
        )
        if not res.get("ok"):
            raise HTTPException(status_code=400, detail=res.get("error", "Publish kit preparation failed"))
        return res

    @app.post("/api/studio/publish-kit-async", status_code=202)
    async def studio_publish_kit_async(req: PublishKitReq) -> Dict[str, Any]:
        async def _run(update_progress):
            update_progress(20, f"Validating & exporting {req.platform} kit...")
            res = await registry.execute(
                "prepare_social_publish_kit",
                {
                    "video_path": req.video_path,
                    "title": req.title,
                    "caption": req.caption,
                    "platform": req.platform,
                    "hashtags": req.hashtags,
                    "output_dir": req.output_dir,
                    "reencode_compliant": req.reencode_compliant,
                },
            )
            update_progress(95, "Writing publish metadata & thumbnail...")
            return res

        rec = job_manager.submit(
            kind="publish_kit",
            title=f"Export Kit ({req.platform}): {req.title[:40]}",
            factory=_run,
        )
        return {"ok": True, "job": rec.to_dict()}

    @app.post("/api/studio/publish-youtube")
    async def studio_publish_youtube(req: PublishYouTubeReq) -> Dict[str, Any]:
        res = await registry.execute(
            "publish_youtube_short",
            {
                "video_path": req.video_path,
                "title": req.title,
                "description": req.description,
                "tags": req.tags,
                "privacy_status": req.privacy_status,
            },
        )
        if not res.get("ok"):
            raise HTTPException(status_code=400, detail=res.get("error", "YouTube publish failed"))
        return res

    @app.post("/api/studio/publish-instagram")
    async def studio_publish_instagram(req: PublishInstagramReq) -> Dict[str, Any]:
        res = await registry.execute(
            "publish_instagram_reel",
            {
                "video_url": req.video_url,
                "caption": req.caption,
                "share_to_feed": req.share_to_feed,
            },
        )
        if not res.get("ok"):
            raise HTTPException(status_code=400, detail=res.get("error", "Instagram publish failed"))
        return res

    # ---------- Canva Graphic Design & Motion Graphics Studio ----------

    @app.get("/api/design/presets")
    def get_design_presets() -> Dict[str, Any]:
        from app.tools.design_studio_tools import (
            BRAND_PALETTES,
            DESIGN_FORMATS,
            DESIGN_TEMPLATES,
            MOTION_PRESETS,
        )

        return {
            "formats": DESIGN_FORMATS,
            "templates": DESIGN_TEMPLATES,
            "palettes": BRAND_PALETTES,
            "motion_presets": MOTION_PRESETS,
        }

    @app.post("/api/design/poster")
    async def api_design_poster(req: DesignPosterReq) -> Dict[str, Any]:
        res = await registry.execute(
            "design_canva_poster",
            {
                "headline": req.headline,
                "subheadline": req.subheadline,
                "badge": req.badge,
                "cta_text": req.cta_text,
                "footer_text": req.footer_text,
                "format": req.format,
                "template": req.template,
                "palette": req.palette,
                "custom_colors": req.custom_colors,
                "background_image_path": req.background_image_path,
                "output_path": req.output_path,
            },
        )
        if not res.get("ok"):
            raise HTTPException(status_code=400, detail=res.get("error", "Poster design failed"))
        return res

    @app.post("/api/design/carousel")
    async def api_design_carousel(req: DesignCarouselReq) -> Dict[str, Any]:
        res = await registry.execute(
            "design_carousel_deck",
            {
                "title": req.title,
                "slides": req.slides,
                "cta_text": req.cta_text,
                "footer_text": req.footer_text,
                "format": req.format,
                "template": req.template,
                "palette": req.palette,
                "output_dir": req.output_dir,
            },
        )
        if not res.get("ok"):
            raise HTTPException(status_code=400, detail=res.get("error", "Carousel design failed"))
        return res

    @app.post("/api/design/brand-kit")
    async def api_design_brand_kit(req: BrandKitReq) -> Dict[str, Any]:
        res = await registry.execute(
            "create_brand_kit",
            {
                "brand_name": req.brand_name,
                "tagline": req.tagline,
                "palette": req.palette,
                "custom_colors": req.custom_colors,
                "output_dir": req.output_dir,
            },
        )
        if not res.get("ok"):
            raise HTTPException(status_code=400, detail=res.get("error", "Brand kit creation failed"))
        return res

    @app.post("/api/design/motion-graphic")
    async def api_design_motion_graphic(req: MotionGraphicReq) -> Dict[str, Any]:
        res = await registry.execute(
            "render_motion_graphic",
            {
                "headline": req.headline,
                "subheadline": req.subheadline,
                "badge": req.badge,
                "preset": req.preset,
                "aspect_ratio": req.aspect_ratio,
                "duration_seconds": req.duration_seconds,
                "palette": req.palette,
                "output_path": req.output_path,
                "fps": req.fps,
                "include_sfx": req.include_sfx,
            },
        )
        if not res.get("ok"):
            raise HTTPException(status_code=400, detail=res.get("error", "Motion graphic render failed"))
        return res

    @app.post("/api/design/motion-graphic-async", status_code=202)
    async def api_design_motion_graphic_async(req: MotionGraphicReq) -> Dict[str, Any]:
        async def _run(update_progress):
            update_progress(20, f"Animating '{req.preset}' with Disney ease-out curves...")
            res = await registry.execute(
                "render_motion_graphic",
                {
                    "headline": req.headline,
                    "subheadline": req.subheadline,
                    "badge": req.badge,
                    "preset": req.preset,
                    "aspect_ratio": req.aspect_ratio,
                    "duration_seconds": req.duration_seconds,
                    "palette": req.palette,
                    "output_path": req.output_path,
                    "fps": req.fps,
                    "include_sfx": req.include_sfx,
                },
            )
            update_progress(95, "Finalizing motion graphic MP4 & SFX...")
            return res

        rec = job_manager.submit(
            kind="motion_graphic",
            title=f"Motion Graphic ({req.preset}, {req.aspect_ratio})",
            factory=_run,
        )
        return {"ok": True, "job": rec.to_dict()}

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

    @app.get("/api/memory/search")
    def search_memory(query: str = Query(..., min_length=1), top_k: int = Query(default=5, ge=1, le=20)) -> Dict[str, Any]:
        return {"query": query, "results": memory_engine.search(query, top_k=top_k)}

    @app.post("/api/memory")
    def save_memory(req: SaveMemoryReq) -> Dict[str, Any]:
        return {"memory": storage.save_memory(req.key, req.value, req.category)}

    @app.post("/api/memory/forget")
    def forget_memory(req: ForgetMemoryReq) -> Dict[str, Any]:
        return memory_engine.forget(req.key)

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
