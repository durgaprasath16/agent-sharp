"""Configuration, ~/.agentsharp/config.json loading, workspace boundaries, and runtime secret management."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_WORKSPACE = (BASE_DIR / "workspace").resolve()
DATA_DIR = (BASE_DIR / "data").resolve()
DEFAULT_CONFIG_PATH = Path.home() / ".agentsharp" / "config.json"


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


def load_agentsharp_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load optional JSON config from ~/.agentsharp/config.json (or AGENTSHARP_CONFIG).

    API keys are never read directly from config.json; config specifies env var names
    and routing/model/MCP/sandbox preferences.
    """
    env_override = os.environ.get("AGENTSHARP_CONFIG", "").strip()
    path = config_path or (Path(env_override) if env_override else DEFAULT_CONFIG_PATH)
    if not path.exists() or not path.is_file():
        return {}
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


DEFAULT_MODEL_TIERS: Dict[str, Dict[str, str]] = {
    "anthropic": {
        "easy": "claude-haiku-5-5",
        "medium": "claude-sonnet-5-6",
        "hard": "claude-opus-5-6",
    },
    "openai": {
        "easy": "gpt-6-luna",
        "medium": "gpt-6.2-sol",
        "hard": "gpt-6.3-astra",
    },
    "gemini": {
        "easy": "gemini-3.5-flash-lite",
        "medium": "gemini-helium",
        "hard": "gemini-4-carbon",
    },
    "openai_compat": {
        "easy": "llama3.2",
        "medium": "llama3.2",
        "hard": "llama3.2",
    },
}


@dataclass
class Settings:
    """Runtime settings with ~/.agentsharp/config.json and live API key support."""

    workspace_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("FORGEPILOT_WORKSPACE", str(DEFAULT_WORKSPACE))
        ).resolve()
    )
    db_path: Path = field(default_factory=lambda: (DATA_DIR / "forgepilot.db").resolve())
    config_path: Optional[Path] = None
    access_token: str = field(
        default_factory=lambda: os.environ.get("FORGEPILOT_ACCESS_TOKEN", "").strip()
    )
    enable_shell: bool = field(
        default_factory=lambda: _parse_bool(os.environ.get("FORGEPILOT_ENABLE_SHELL", "false"))
    )
    docker_sandbox: bool = field(
        default_factory=lambda: _parse_bool(os.environ.get("FORGEPILOT_DOCKER_SANDBOX", "false"))
    )
    docker_image: str = field(
        default_factory=lambda: os.environ.get("FORGEPILOT_DOCKER_IMAGE", "python:3.12-slim")
    )
    allowed_hosts: tuple[str, ...] = field(
        default_factory=lambda: _parse_allowed_hosts(
            os.environ.get("FORGEPILOT_ALLOWED_HOSTS", "127.0.0.1,localhost,[::1]")
        )
    )
    max_upload_bytes: int = field(
        default_factory=lambda: max(
            1, int(os.environ.get("FORGEPILOT_MAX_UPLOAD_MB", "100") or "100")
        )
        * 1024
        * 1024
    )
    gemini_model: str = field(
        default_factory=lambda: os.environ.get("GEMINI_MODEL", "gemini-helium")
    )
    gemini_video_model: str = field(
        default_factory=lambda: os.environ.get("GEMINI_VIDEO_MODEL", "gemini-omni-1.2-flash")
    )
    gemini_image_model: str = field(
        default_factory=lambda: os.environ.get("GEMINI_IMAGE_MODEL", "imagen-4.0-generate-001")
    )
    gemini_tts_model: str = field(
        default_factory=lambda: os.environ.get("GEMINI_TTS_MODEL", "gemini-3.8-flash-tts")
    )
    gemini_tts_voice: str = field(
        default_factory=lambda: os.environ.get("GEMINI_TTS_VOICE", "Puck")
    )
    openai_model: str = field(
        default_factory=lambda: os.environ.get("OPENAI_MODEL", "gpt-6.2-sol")
    )
    anthropic_model: str = field(
        default_factory=lambda: os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-6")
    )
    openai_compat_base_url: str = field(
        default_factory=lambda: os.environ.get("OPENAI_COMPAT_BASE_URL", "").strip()
    )
    openai_compat_model: str = field(
        default_factory=lambda: os.environ.get("OPENAI_COMPAT_MODEL", "llama3.2").strip()
    )
    openai_compat_api_key_env: str = field(
        default_factory=lambda: os.environ.get("OPENAI_COMPAT_API_KEY_ENV", "OPENAI_COMPAT_API_KEY").strip()
    )
    elevenlabs_voice_id: str = field(
        default_factory=lambda: os.environ.get("ELEVENLABS_VOICE_ID", "JBFqnCBsd6RMkjVDRZzb")
    )
    local_voice_clone_url: str = field(
        default_factory=lambda: os.environ.get("FORGEPILOT_LOCAL_VOICE_CLONE_URL", "").strip()
    )
    model_tiers: Dict[str, Dict[str, str]] = field(
        default_factory=lambda: {k: dict(v) for k, v in DEFAULT_MODEL_TIERS.items()}
    )
    routing_fallback_order: List[str] = field(
        default_factory=lambda: ["anthropic", "openai", "gemini", "openai_compat"]
    )
    provider_api_key_envs: Dict[str, str] = field(
        default_factory=lambda: {
            "gemini": "GEMINI_API_KEY",
            "openai": "OPENAI_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
            "openai_compat": "OPENAI_COMPAT_API_KEY",
            "elevenlabs": "ELEVENLABS_API_KEY",
        }
    )
    mcp_servers: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    _runtime_keys: Dict[str, str] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.access_token = (self.access_token or "").strip()
        self._apply_json_config(load_agentsharp_config(self.config_path))
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        (self.workspace_dir / "media").mkdir(parents=True, exist_ok=True)
        (self.workspace_dir / "scripts").mkdir(parents=True, exist_ok=True)
        (self.workspace_dir / "projects").mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    def _apply_json_config(self, data: Dict[str, Any]) -> None:
        """Apply non-secret routing, model tier, sandbox, and MCP settings from config.json."""
        if not data:
            return
        models = data.get("models")
        if isinstance(models, dict):
            if isinstance(models.get("gemini"), str) and models["gemini"].strip():
                self.gemini_model = models["gemini"].strip()
            if isinstance(models.get("openai"), str) and models["openai"].strip():
                self.openai_model = models["openai"].strip()
            if isinstance(models.get("anthropic"), str) and models["anthropic"].strip():
                self.anthropic_model = models["anthropic"].strip()
            if isinstance(models.get("openai_compat"), str) and models["openai_compat"].strip():
                self.openai_compat_model = models["openai_compat"].strip()

        providers_cfg = data.get("providers")
        if isinstance(providers_cfg, dict):
            compat = providers_cfg.get("openai_compat")
            if isinstance(compat, dict):
                if isinstance(compat.get("base_url"), str) and compat["base_url"].strip() and not self.openai_compat_base_url:
                    self.openai_compat_base_url = compat["base_url"].strip()
                if isinstance(compat.get("model"), str) and compat["model"].strip():
                    self.openai_compat_model = compat["model"].strip()
                if isinstance(compat.get("api_key_env"), str) and compat["api_key_env"].strip():
                    self.openai_compat_api_key_env = compat["api_key_env"].strip()
                    self.provider_api_key_envs["openai_compat"] = self.openai_compat_api_key_env
            for pname, pcfg in providers_cfg.items():
                if isinstance(pcfg, dict) and isinstance(pcfg.get("api_key_env"), str) and pcfg["api_key_env"].strip():
                    self.provider_api_key_envs[pname] = pcfg["api_key_env"].strip()

        routing = data.get("routing")
        if isinstance(routing, dict):
            tiers = routing.get("tiers")
            if isinstance(tiers, dict):
                for provider, mapping in tiers.items():
                    if isinstance(mapping, dict):
                        self.model_tiers.setdefault(provider, {})
                        for level in ("easy", "medium", "hard"):
                            if isinstance(mapping.get(level), str) and mapping[level].strip():
                                self.model_tiers[provider][level] = mapping[level].strip()
            fb = routing.get("fallback_order")
            if isinstance(fb, list) and all(isinstance(x, str) for x in fb) and fb:
                self.routing_fallback_order = [x.strip().lower() for x in fb if x.strip()]

        sandbox = data.get("sandbox")
        if isinstance(sandbox, dict):
            if isinstance(sandbox.get("docker"), bool) and not self.docker_sandbox:
                self.docker_sandbox = sandbox["docker"]
            if isinstance(sandbox.get("docker_image"), str) and sandbox["docker_image"].strip():
                self.docker_image = sandbox["docker_image"].strip()

        mcp = data.get("mcp_servers")
        if isinstance(mcp, dict):
            self.mcp_servers = {
                str(k): v for k, v in mcp.items() if isinstance(v, dict)
            }

        # Sync balanced ("medium") tier with top-level model overrides
        self.model_tiers.setdefault("gemini", {})["medium"] = self.gemini_model
        self.model_tiers.setdefault("openai", {})["medium"] = self.openai_model
        self.model_tiers.setdefault("anthropic", {})["medium"] = self.anthropic_model
        self.model_tiers.setdefault("openai_compat", {})["medium"] = self.openai_compat_model

    def get_model_for_tier(self, provider: str, complexity: str = "medium") -> str:
        tier = complexity if complexity in ("easy", "medium", "hard") else "medium"
        prov_map = self.model_tiers.get(provider, {})
        if tier in prov_map and prov_map[tier]:
            return prov_map[tier]
        defaults = {
            "gemini": self.gemini_model,
            "openai": self.openai_model,
            "anthropic": self.anthropic_model,
            "openai_compat": self.openai_compat_model,
        }
        return defaults.get(provider, "forgepilot-local-orchestrator")

    def get_provider_key(self, provider: str) -> Optional[str]:
        env_name = self.provider_api_key_envs.get(provider, f"{provider.upper()}_API_KEY")
        return self.get_key(env_name)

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
        openai_compat_api_key: Optional[str] = None,
        openai_compat_base_url: Optional[str] = None,
        openai_compat_model: Optional[str] = None,
        gemini_model: Optional[str] = None,
        openai_model: Optional[str] = None,
        anthropic_model: Optional[str] = None,
    ) -> None:
        mapping = {
            self.provider_api_key_envs.get("gemini", "GEMINI_API_KEY"): gemini_api_key,
            self.provider_api_key_envs.get("openai", "OPENAI_API_KEY"): openai_api_key,
            self.provider_api_key_envs.get("anthropic", "ANTHROPIC_API_KEY"): anthropic_api_key,
            self.provider_api_key_envs.get("elevenlabs", "ELEVENLABS_API_KEY"): elevenlabs_api_key,
            self.provider_api_key_envs.get("openai_compat", "OPENAI_COMPAT_API_KEY"): openai_compat_api_key,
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
            self.model_tiers.setdefault("gemini", {})["medium"] = self.gemini_model
        if openai_model and openai_model.strip():
            self.openai_model = openai_model.strip()
            self.model_tiers.setdefault("openai", {})["medium"] = self.openai_model
        if anthropic_model and anthropic_model.strip():
            self.anthropic_model = anthropic_model.strip()
            self.model_tiers.setdefault("anthropic", {})["medium"] = self.anthropic_model
        if openai_compat_base_url is not None:
            self.openai_compat_base_url = openai_compat_base_url.strip()
        if openai_compat_model and openai_compat_model.strip():
            self.openai_compat_model = openai_compat_model.strip()
            self.model_tiers.setdefault("openai_compat", {})["medium"] = self.openai_compat_model

    def provider_availability(self) -> Dict[str, Dict[str, object]]:
        return {
            "gemini": {
                "configured": bool(self.get_provider_key("gemini")),
                "model": self.gemini_model,
                "tiers": self.model_tiers.get("gemini", {}),
                "strengths": ["media_planning", "long_context", "content_ideation", "multimodal"],
            },
            "openai": {
                "configured": bool(self.get_provider_key("openai")),
                "model": self.openai_model,
                "tiers": self.model_tiers.get("openai", {}),
                "strengths": ["tool_automation", "structured_workflows", "fast_execution"],
            },
            "anthropic": {
                "configured": bool(self.get_provider_key("anthropic")),
                "model": self.anthropic_model,
                "tiers": self.model_tiers.get("anthropic", {}),
                "strengths": ["coding", "architecture", "debugging", "scriptwriting"],
            },
            "openai_compat": {
                "configured": bool(self.openai_compat_base_url),
                "base_url": self.openai_compat_base_url,
                "model": self.openai_compat_model,
                "tiers": self.model_tiers.get("openai_compat", {}),
                "strengths": ["self_hosted", "custom_openai_compatible"],
            },
            "local": {
                "configured": True,
                "model": "forgepilot-local-orchestrator",
                "strengths": ["offline_tool_runner", "zero_cost_fallback"],
            },
            "elevenlabs": {
                "configured": bool(self.get_provider_key("elevenlabs")),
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
