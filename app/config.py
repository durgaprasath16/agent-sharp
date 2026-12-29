"""Configuration, workspace boundaries, and runtime secret management for ForgePilot."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional


BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_WORKSPACE = (BASE_DIR / "workspace").resolve()
DATA_DIR = (BASE_DIR / "data").resolve()


def _load_dotenv_file(env_path: Path) -> None:
    """Lightweight .env loader (does not overwrite existing OS environment variables)."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ and value:
            os.environ[key] = value


_load_dotenv_file(BASE_DIR / ".env")


def _parse_allowed_hosts(raw: str) -> tuple[str, ...]:
    hosts = [h.strip().lower() for h in raw.split(",") if h.strip()]
    return tuple(hosts) if hosts else ("127.0.0.1", "localhost", "[::1]")


def _parse_bool(raw: str) -> bool:
    return raw.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class Settings:
    """Runtime settings with support for live API key updates without restart."""

    workspace_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("FORGEPILOT_WORKSPACE", str(DEFAULT_WORKSPACE))
        ).resolve()
    )
    db_path: Path = field(default_factory=lambda: (DATA_DIR / "forgepilot.db").resolve())
    access_token: str = field(
        default_factory=lambda: os.environ.get("FORGEPILOT_ACCESS_TOKEN", "").strip()
    )
    enable_shell: bool = field(
        default_factory=lambda: _parse_bool(os.environ.get("FORGEPILOT_ENABLE_SHELL", "false"))
    )
    allowed_hosts: tuple[str, ...] = field(
        default_factory=lambda: _parse_allowed_hosts(
            os.environ.get("FORGEPILOT_ALLOWED_HOSTS", "127.0.0.1,localhost,[::1]")
        )
    )
    max_upload_bytes: int = 100 * 1024 * 1024
    gemini_model: str = field(
        default_factory=lambda: os.environ.get("GEMINI_MODEL", "gemini-helium")
    )
    openai_model: str = field(
        default_factory=lambda: os.environ.get("OPENAI_MODEL", "gpt-6.2-sol")
    )
    anthropic_model: str = field(
        default_factory=lambda: os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-6")
    )
    elevenlabs_voice_id: str = field(
        default_factory=lambda: os.environ.get("ELEVENLABS_VOICE_ID", "JBFqnCBsd6RMkjVDRZzb")
    )
    _runtime_keys: Dict[str, str] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.access_token = (self.access_token or "").strip()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        (self.workspace_dir / "media").mkdir(parents=True, exist_ok=True)
        (self.workspace_dir / "scripts").mkdir(parents=True, exist_ok=True)
        (self.workspace_dir / "projects").mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    def get_key(self, env_name: str) -> Optional[str]:
        """Return runtime-updated key first, then OS environment variable."""
        val = self._runtime_keys.get(env_name) or os.environ.get(env_name)
        return val.strip() if val and val.strip() else None

    def set_runtime_keys(
        self,
        gemini_api_key: Optional[str] = None,
        openai_api_key: Optional[str] = None,
        anthropic_api_key: Optional[str] = None,
        elevenlabs_api_key: Optional[str] = None,
        gemini_model: Optional[str] = None,
        openai_model: Optional[str] = None,
        anthropic_model: Optional[str] = None,
    ) -> None:
        mapping = {
            "GEMINI_API_KEY": gemini_api_key,
            "OPENAI_API_KEY": openai_api_key,
            "ANTHROPIC_API_KEY": anthropic_api_key,
            "ELEVENLABS_API_KEY": elevenlabs_api_key,
        }
        for key_name, value in mapping.items():
            if value is not None:
                cleaned = value.strip()
                if cleaned:
                    self._runtime_keys[key_name] = cleaned
                else:
                    self._runtime_keys.pop(key_name, None)

        if gemini_model and gemini_model.strip():
            self.gemini_model = gemini_model.strip()
        if openai_model and openai_model.strip():
            self.openai_model = openai_model.strip()
        if anthropic_model and anthropic_model.strip():
            self.anthropic_model = anthropic_model.strip()

    def provider_availability(self) -> Dict[str, Dict[str, object]]:
        return {
            "gemini": {
                "configured": bool(self.get_key("GEMINI_API_KEY")),
                "model": self.gemini_model,
                "strengths": ["media_planning", "long_context", "content_ideation", "multimodal"],
            },
            "openai": {
                "configured": bool(self.get_key("OPENAI_API_KEY")),
                "model": self.openai_model,
                "strengths": ["tool_automation", "structured_workflows", "fast_execution"],
            },
            "anthropic": {
                "configured": bool(self.get_key("ANTHROPIC_API_KEY")),
                "model": self.anthropic_model,
                "strengths": ["coding", "architecture", "debugging", "scriptwriting"],
            },
            "local": {
                "configured": True,
                "model": "forgepilot-local-orchestrator",
                "strengths": ["offline_tool_runner", "zero_cost_fallback"],
            },
            "elevenlabs": {
                "configured": bool(self.get_key("ELEVENLABS_API_KEY")),
                "voice_id": self.elevenlabs_voice_id,
            },
        }

    def resolve_workspace_path(self, relative_or_abs: str) -> Path:
        """Resolve a user/tool path safely inside workspace_dir to prevent path traversal."""
        raw = Path(relative_or_abs)
        target = raw.resolve() if raw.is_absolute() else (self.workspace_dir / raw).resolve()
        ws = self.workspace_dir.resolve()
        if target != ws and ws not in target.parents:
            raise ValueError(
                f"Access denied: path '{relative_or_abs}' escapes workspace boundary '{ws}'."
            )
        return target

    def resolve_write_path(self, relative_or_abs: str) -> Path:
        """Resolve a writable path inside workspace_dir, blocking any .git path (any case or via symlinks)."""
        raw = Path(relative_or_abs)
        if any(part.lower() == ".git" for part in raw.parts):
            raise ValueError("Access denied: writing to .git paths is forbidden.")

        ws = self.workspace_dir.resolve()
        candidate = raw if raw.is_absolute() else (self.workspace_dir / raw)
        target = candidate.resolve(strict=False)
        if target != ws and ws not in target.parents:
            raise ValueError(
                f"Access denied: path '{relative_or_abs}' escapes workspace boundary '{ws}'."
            )

        rel_parts = target.relative_to(ws).parts
        if any(part.lower() == ".git" for part in rel_parts):
            raise ValueError("Access denied: writing to .git paths is forbidden.")

        # Walk un-resolved components to block any intermediate or leaf symlink targeting .git or escaping workspace
        cur = Path(raw.anchor) if raw.is_absolute() else ws
        walk_parts = raw.parts[1:] if raw.is_absolute() else raw.parts
        for part in walk_parts:
            if part in ("", "."):
                continue
            cur = cur / part
            if cur.is_symlink():
                link_target = cur.resolve(strict=False)
                if any(p.lower() == ".git" for p in link_target.parts):
                    raise ValueError(
                        "Access denied: writing through a symlink into a .git path is forbidden."
                    )
                if link_target != ws and ws not in link_target.parents:
                    raise ValueError("Access denied: symlink escapes workspace boundary.")

        return target


settings = Settings()
