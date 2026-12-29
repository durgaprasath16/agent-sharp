"""Social export & publishing tools: YouTube Shorts, Instagram Reels, compliance export kits, and auto-thumbnails."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

from app.config import Settings
from app.tools.registry import ToolRegistry


PLATFORM_SPECS: Dict[str, Dict[str, Any]] = {
    "youtube_shorts": {
        "label": "YouTube Shorts",
        "max_duration_s": 60.0,
        "width": 1080,
        "height": 1920,
        "aspect": "9:16",
        "default_hashtags": ["#Shorts", "#AI", "#CreatorStudio", "#AgentSharp"],
    },
    "instagram_reels": {
        "label": "Instagram Reels",
        "max_duration_s": 90.0,
        "width": 1080,
        "height": 1920,
        "aspect": "9:16",
        "default_hashtags": ["#Reels", "#InstagramReels", "#AI", "#AgentSharp"],
    },
    "youtube_landscape": {
        "label": "YouTube HD (16:9)",
        "max_duration_s": 3600.0,
        "width": 1920,
        "height": 1080,
        "aspect": "16:9",
        "default_hashtags": ["#YouTube", "#AI", "#Tech"],
    },
}


def _probe_video(video_path: Path) -> Dict[str, Any]:
    """Inspect video metadata using ffprobe."""
    if not shutil.which("ffprobe"):
        return {"duration_s": 0.0, "width": 0, "height": 0, "has_audio": False, "video_codec": "unknown"}
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        timeout=20,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return {"duration_s": 0.0, "width": 0, "height": 0, "has_audio": False, "video_codec": "unknown"}
    try:
        info = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {"duration_s": 0.0, "width": 0, "height": 0, "has_audio": False, "video_codec": "unknown"}

    streams = info.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), {})
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    duration = float(info.get("format", {}).get("duration") or v_stream.get("duration") or 0.0)
    return {
        "duration_s": round(duration, 2),
        "width": int(v_stream.get("width") or 0),
        "height": int(v_stream.get("height") or 0),
        "has_audio": a_stream is not None,
        "video_codec": str(v_stream.get("codec_name") or "unknown"),
        "audio_codec": str(a_stream.get("codec_name") or "") if a_stream else "",
    }


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", text.strip().lower()).strip("_")
    return slug[:48] or "export_kit"


def register_tools(registry: ToolRegistry, settings: Settings) -> None:
    """Auto-discovered by ToolRegistry.discover_and_register()."""

    def _rel(p: Path) -> str:
        return str(p.relative_to(settings.workspace_dir))

    async def prepare_social_publish_kit(
        video_path: str,
        title: str,
        caption: str = "",
        platform: str = "youtube_shorts",
        hashtags: Optional[List[str]] = None,
        output_dir: str = "media/publish_kits",
        reencode_compliant: bool = False,
    ) -> Dict[str, Any]:
        src = settings.resolve_workspace_path(video_path)
        if not src.exists() or not src.is_file():
            return {"ok": False, "error": f"Video not found: {video_path}"}

        spec_key = platform if platform in PLATFORM_SPECS else "youtube_shorts"
        spec = PLATFORM_SPECS[spec_key]
        slug = _slugify(title or src.stem)

        kit_json_path = settings.resolve_write_path(f"{output_dir}/{slug}_{spec_key}_kit.json")
        kit_md_path = settings.resolve_write_path(f"{output_dir}/{slug}_{spec_key}_kit.md")
        thumb_path = settings.resolve_write_path(f"{output_dir}/{slug}_{spec_key}_cover.png")
        kit_json_path.parent.mkdir(parents=True, exist_ok=True)

        meta = await asyncio.to_thread(_probe_video, src)
        final_video = src
        reencoded = False

        if reencode_compliant and shutil.which("ffmpeg"):
            out_vid = settings.resolve_write_path(f"{output_dir}/{slug}_{spec_key}_ready.mp4")
            tw, th = spec["width"], spec["height"]
            vf = f"scale={tw}:{th}:force_original_aspect_ratio=increase,crop={tw}:{th},setsar=1"
            cmd = [
                "ffmpeg", "-y", "-i", str(src),
                "-vf", vf,
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-ar", "48000", "-b:a", "192k",
                "-movflags", "+faststart",
            ]
            if spec["max_duration_s"] <= 90.0:
                cmd += ["-t", str(spec["max_duration_s"])]
            cmd.append(str(out_vid))
            proc = await asyncio.to_thread(
                subprocess.run, cmd, capture_output=True, text=True, timeout=180
            )
            if proc.returncode == 0 and out_vid.exists():
                final_video = out_vid
                reencoded = True
                meta = await asyncio.to_thread(_probe_video, final_video)

        # Extract cover frame thumbnail
        thumbnail_rel = ""
        if shutil.which("ffmpeg"):
            seek_s = min(1.0, max(0.0, (meta["duration_s"] or 1.0) * 0.25))
            proc_thumb = await asyncio.to_thread(
                subprocess.run,
                [
                    "ffmpeg", "-y", "-ss", f"{seek_s:.2f}", "-i", str(final_video),
                    "-vframes", "1", "-q:v", "2", str(thumb_path),
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if proc_thumb.returncode == 0 and thumb_path.exists():
                thumbnail_rel = _rel(thumb_path)

        tag_list = [
            t if t.startswith("#") else f"#{t.lstrip('#')}"
            for t in (hashtags or spec["default_hashtags"])
            if str(t).strip()
        ]
        if spec_key == "youtube_shorts" and not any(t.lower() == "#shorts" for t in tag_list):
            tag_list.insert(0, "#Shorts")

        checks = {
            "duration_ok": meta["duration_s"] <= spec["max_duration_s"] if meta["duration_s"] > 0 else True,
            "is_portrait": meta["height"] > meta["width"] if (meta["width"] and meta["height"]) else None,
            "has_audio": meta["has_audio"],
            "codec_h264": meta["video_codec"] == "h264",
        }
        warnings: List[str] = []
        if meta["duration_s"] > spec["max_duration_s"]:
            warnings.append(
                f"Duration {meta['duration_s']}s exceeds {spec['label']} limit ({spec['max_duration_s']}s)."
            )
        if spec["aspect"] == "9:16" and meta["width"] > meta["height"] and meta["width"] > 0:
            warnings.append("Video is landscape; enable reencode_compliant=true to crop to 9:16.")
        if not meta["has_audio"]:
            warnings.append("No audio track detected; add voiceover or auto-ducked beat.")

        full_caption = f"{caption.strip()}\n\n{' '.join(tag_list)}".strip() if caption.strip() else " ".join(tag_list)
        video_rel = _rel(final_video)
        kit_payload = {
            "platform": spec_key,
            "platform_label": spec["label"],
            "title": title.strip()[:100],
            "caption": full_caption,
            "hashtags": tag_list,
            "video_path": video_rel,
            "video_url": f"/api/files/raw?path={video_rel}",
            "thumbnail_path": thumbnail_rel,
            "thumbnail_url": f"/api/files/raw?path={thumbnail_rel}" if thumbnail_rel else "",
            "reencoded": reencoded,
            "metadata": meta,
            "checks": checks,
            "warnings": warnings,
        }
        kit_json_path.write_text(json.dumps(kit_payload, indent=2), encoding="utf-8")

        md_lines = [
            f"# {spec['label']} Publish Kit — {title.strip()}",
            "",
            f"- **Video:** `{video_rel}` ({meta['width']}x{meta['height']}, {meta['duration_s']}s)",
            f"- **Cover Thumbnail:** `{thumbnail_rel or 'N/A'}`",
            f"- **Compliance:** {'PASS' if not warnings else 'WARNINGS: ' + '; '.join(warnings)}",
            "",
            "## Title",
            title.strip()[:100],
            "",
            "## Caption & Hashtags",
            full_caption,
            "",
        ]
        kit_md_path.write_text("\n".join(md_lines), encoding="utf-8")

        return {
            "ok": True,
            "kit_path": _rel(kit_json_path),
            "guide_path": _rel(kit_md_path),
            "video_path": video_rel,
            "video_url": f"/api/files/raw?path={video_rel}",
            "thumbnail_path": thumbnail_rel,
            "thumbnail_url": f"/api/files/raw?path={thumbnail_rel}" if thumbnail_rel else "",
            "checks": checks,
            "warnings": warnings,
            "kit": kit_payload,
            "summary": (
                f"Prepared {spec['label']} publish kit at {_rel(kit_json_path)} "
                f"(video: {video_rel}, {meta['duration_s']}s, {len(warnings)} warning(s))."
            ),
        }

    async def publish_youtube_short(
        video_path: str,
        title: str,
        description: str = "",
        tags: Optional[List[str]] = None,
        privacy_status: str = "private",
    ) -> Dict[str, Any]:
        src = settings.resolve_workspace_path(video_path)
        if not src.exists() or not src.is_file():
            return {"ok": False, "error": f"Video file not found: {video_path}"}

        token = (settings.get_key("YOUTUBE_ACCESS_TOKEN") or os.environ.get("YOUTUBE_ACCESS_TOKEN", "")).strip()
        if not token:
            return {
                "ok": False,
                "error": (
                    "YOUTUBE_ACCESS_TOKEN is not configured. Generate an OAuth2 access token with the "
                    "'https://www.googleapis.com/auth/youtube.upload' scope in Google Cloud Console "
                    "and set YOUTUBE_ACCESS_TOKEN in .env."
                ),
            }

        safe_privacy = privacy_status if privacy_status in ("private", "unlisted", "public") else "private"
        clean_title = title.strip()[:100]
        if "#shorts" not in clean_title.lower() and "#shorts" not in description.lower():
            description = f"{description.strip()}\n\n#Shorts".strip()

        video_bytes = src.read_bytes()
        metadata = {
            "snippet": {
                "title": clean_title,
                "description": description[:4900],
                "tags": [str(t).lstrip("#").strip() for t in (tags or ["Shorts", "AgentSharp"]) if str(t).strip()][:30],
                "categoryId": "22",
            },
            "status": {
                "privacyStatus": safe_privacy,
                "selfDeclaredMadeForKids": False,
            },
        }

        init_url = "https://www.googleapis.com/upload/youtube/v3/videos?uploadType=resumable&part=snippet,status"
        try:
            async with httpx.AsyncClient(timeout=180.0) as client:
                init_resp = await client.post(
                    init_url,
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Content-Type": "application/json; charset=UTF-8",
                        "X-Upload-Content-Length": str(len(video_bytes)),
                        "X-Upload-Content-Type": "video/mp4",
                    },
                    json=metadata,
                )
                if init_resp.status_code not in (200, 201):
                    return {
                        "ok": False,
                        "error": f"YouTube upload init failed (HTTP {init_resp.status_code}): {init_resp.text[:250]}",
                    }
                upload_url = init_resp.headers.get("location") or init_resp.headers.get("Location")
                if not upload_url:
                    return {"ok": False, "error": "YouTube API did not return a resumable upload Location header."}

                put_resp = await client.put(
                    upload_url,
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Content-Type": "video/mp4",
                    },
                    content=video_bytes,
                )
                if put_resp.status_code not in (200, 201):
                    return {
                        "ok": False,
                        "error": f"YouTube video upload failed (HTTP {put_resp.status_code}): {put_resp.text[:250]}",
                    }
                data = put_resp.json()
        except Exception as exc:
            return {"ok": False, "error": f"YouTube upload error ({type(exc).__name__}): {exc}"}

        video_id = str(data.get("id", "")).strip()
        watch_url = f"https://youtube.com/shorts/{video_id}" if video_id else ""
        return {
            "ok": True,
            "platform": "youtube_shorts",
            "video_id": video_id,
            "url": watch_url,
            "privacy_status": safe_privacy,
            "summary": f"Published YouTube Short ({safe_privacy}): {watch_url or video_id}",
        }

    async def publish_instagram_reel(
        video_url: str,
        caption: str = "",
        share_to_feed: bool = True,
    ) -> Dict[str, Any]:
        clean_url = video_url.strip()
        if not clean_url.startswith("https://"):
            return {
                "ok": False,
                "error": "Instagram Graph API requires a publicly reachable HTTPS video_url (https://...).",
            }

        ig_user_id = (settings.get_key("IG_USER_ID") or os.environ.get("IG_USER_ID", "")).strip()
        ig_token = (settings.get_key("IG_ACCESS_TOKEN") or os.environ.get("IG_ACCESS_TOKEN", "")).strip()
        if not ig_user_id or not ig_token:
            return {
                "ok": False,
                "error": (
                    "IG_USER_ID and IG_ACCESS_TOKEN are required for Instagram Reels publishing. "
                    "Set both in .env from your Meta Instagram Graph API app."
                ),
            }

        graph_base = "https://graph.facebook.com/v21.0"
        try:
            async with httpx.AsyncClient(timeout=90.0) as client:
                c_resp = await client.post(
                    f"{graph_base}/{ig_user_id}/media",
                    data={
                        "media_type": "REELS",
                        "video_url": clean_url,
                        "caption": caption[:2200],
                        "share_to_feed": "true" if share_to_feed else "false",
                        "access_token": ig_token,
                    },
                )
                if c_resp.status_code not in (200, 201):
                    return {
                        "ok": False,
                        "error": f"Instagram container creation failed (HTTP {c_resp.status_code}): {c_resp.text[:250]}",
                    }
                creation_id = str(c_resp.json().get("id", "")).strip()
                if not creation_id:
                    return {"ok": False, "error": "Instagram API did not return a creation_id."}

                p_resp = await client.post(
                    f"{graph_base}/{ig_user_id}/media_publish",
                    data={
                        "creation_id": creation_id,
                        "access_token": ig_token,
                    },
                )
                if p_resp.status_code not in (200, 201):
                    return {
                        "ok": False,
                        "error": f"Instagram Reel publish failed (HTTP {p_resp.status_code}): {p_resp.text[:250]}",
                    }
                media_id = str(p_resp.json().get("id", "")).strip()
        except Exception as exc:
            return {"ok": False, "error": f"Instagram publish error ({type(exc).__name__}): {exc}"}

        return {
            "ok": True,
            "platform": "instagram_reels",
            "creation_id": creation_id,
            "media_id": media_id,
            "summary": f"Published Instagram Reel (media_id={media_id}).",
        }

    registry.register(
        name="prepare_social_publish_kit",
        description=(
            "Validate a video for YouTube Shorts / Instagram Reels / YouTube HD, extract an auto-cover thumbnail, "
            "optionally transcode to H.264+AAC faststart compliance, and save a ready-to-upload JSON + Markdown kit."
        ),
        parameters={
            "type": "object",
            "properties": {
                "video_path": {"type": "string", "description": "Workspace-relative path to the source video."},
                "title": {"type": "string", "description": "Short punchy title (max 100 chars)."},
                "caption": {"type": "string", "description": "Description / hook caption."},
                "platform": {
                    "type": "string",
                    "enum": ["youtube_shorts", "instagram_reels", "youtube_landscape"],
                    "default": "youtube_shorts",
                },
                "hashtags": {"type": "array", "items": {"type": "string"}},
                "output_dir": {"type": "string", "default": "media/publish_kits"},
                "reencode_compliant": {"type": "boolean", "default": False},
            },
            "required": ["video_path", "title"],
        },
        handler=prepare_social_publish_kit,
        category="publish",
        permission="WRITE",
    )

    registry.register(
        name="publish_youtube_short",
        description=(
            "Upload a workspace MP4 directly to YouTube Shorts via the official YouTube Data API v3 resumable upload "
            "(requires YOUTUBE_ACCESS_TOKEN; defaults to private privacy status)."
        ),
        parameters={
            "type": "object",
            "properties": {
                "video_path": {"type": "string"},
                "title": {"type": "string"},
                "description": {"type": "string", "default": ""},
                "tags": {"type": "array", "items": {"type": "string"}},
                "privacy_status": {"type": "string", "enum": ["private", "unlisted", "public"], "default": "private"},
            },
            "required": ["video_path", "title"],
        },
        handler=publish_youtube_short,
        category="publish",
        permission="DANGEROUS",
    )

    registry.register(
        name="publish_instagram_reel",
        description=(
            "Publish an Instagram Reel via the official Meta Instagram Graph API "
            "(requires IG_USER_ID, IG_ACCESS_TOKEN, and a public HTTPS video_url)."
        ),
        parameters={
            "type": "object",
            "properties": {
                "video_url": {"type": "string", "description": "Publicly accessible HTTPS URL of the 9:16 MP4."},
                "caption": {"type": "string", "default": ""},
                "share_to_feed": {"type": "boolean", "default": True},
            },
            "required": ["video_url"],
        },
        handler=publish_instagram_reel,
        category="publish",
        permission="DANGEROUS",
    )
