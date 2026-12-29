"""Content creator tools: ElevenLabs voiceovers, scripts, SRT captions, and Pillow thumbnails."""

from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from PIL import Image, ImageDraw, ImageFont

from app.config import Settings
from app.tools.registry import ToolRegistry


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    ):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _format_srt_ts(seconds: float) -> str:
    ms_total = int(round(seconds * 1000))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def register_content_tools(registry: ToolRegistry, settings: Settings) -> None:
    def _rel(p: Path) -> str:
        return str(p.relative_to(settings.workspace_dir))

    async def generate_voiceover(
        text: str,
        output_path: str = "media/voiceover.mp3",
        voice_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        import asyncio
        import shutil
        import subprocess
        import tempfile

        clean_text = text.strip()
        if not clean_text:
            return {"ok": False, "error": "Voiceover text cannot be empty."}

        out = settings.resolve_write_path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        api_key = settings.get_key("ELEVENLABS_API_KEY")
        elevenlabs_note = ""

        # 1. Try ElevenLabs HD TTS first if configured
        if api_key:
            vid = (voice_id or settings.elevenlabs_voice_id).strip()
            url = f"https://api.elevenlabs.io/v1/text-to-speech/{vid}"
            payload = {
                "text": clean_text[:2500],
                "model_id": "eleven_multilingual_v2",
                "voice_settings": {"stability": 0.5, "similarity_boost": 0.75},
            }
            try:
                async with httpx.AsyncClient(timeout=45.0) as client:
                    resp = await client.post(
                        url,
                        headers={
                            "xi-api-key": api_key,
                            "Accept": "audio/mpeg",
                            "Content-Type": "application/json",
                        },
                        json=payload,
                    )
                if resp.status_code == 200 and resp.content:
                    out.write_bytes(resp.content)
                    rel = _rel(out)
                    return {
                        "ok": True,
                        "engine": "elevenlabs",
                        "output_path": rel,
                        "output_url": f"/api/files/raw?path={rel}",
                        "media_type": "audio",
                        "size_kb": round(out.stat().st_size / 1024, 1),
                        "summary": f"Generated ElevenLabs HD voiceover ({round(out.stat().st_size / 1024, 1)} KB) at {rel}.",
                    }
                elevenlabs_note = f"ElevenLabs HTTP {resp.status_code}"
            except Exception as exc:
                elevenlabs_note = f"ElevenLabs unavailable ({type(exc).__name__})"

        # 2. Natural Human Neural TTS fallback (edge-tts: Indian/Tamil Neural voice — zero robot sound!)
        try:
            import edge_tts  # type: ignore[import-untyped]

            has_tamil = any("\u0b80" <= ch <= "\u0bff" for ch in clean_text)
            neural_voice = "ta-IN-ValluvarNeural" if has_tamil else "en-IN-PrabhatNeural"
            comm = edge_tts.Communicate(clean_text[:2500], voice=neural_voice, rate="+5%")
            await asyncio.wait_for(comm.save(str(out)), timeout=15.0)
            if out.exists() and out.stat().st_size > 500:
                rel = _rel(out)
                note = f" (after {elevenlabs_note})" if elevenlabs_note else ""
                return {
                    "ok": True,
                    "engine": f"neural_tts:{neural_voice}",
                    "output_path": rel,
                    "output_url": f"/api/files/raw?path={rel}",
                    "media_type": "audio",
                    "size_kb": round(out.stat().st_size / 1024, 1),
                    "summary": f"Generated natural human neural voiceover ({neural_voice}){note} ({round(out.stat().st_size / 1024, 1)} KB) at {rel}.",
                }
        except Exception:
            pass

        # 3. Automatic zero-error offline TTS fallback (espeak-ng -> FFmpeg MP3)
        espeak_bin = shutil.which("espeak-ng") or shutil.which("espeak")
        if not espeak_bin:
            return {
                "ok": False,
                "error": (
                    f"{elevenlabs_note or 'ELEVENLABS_API_KEY not configured'} and local espeak-ng TTS is not installed."
                ),
            }

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            wav_path = Path(tf.name)

        try:
            def _synth_local() -> None:
                p1 = subprocess.run(
                    [espeak_bin, "-s", "162", "-p", "46", "-w", str(wav_path), clean_text[:2500]],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if p1.returncode != 0:
                    raise RuntimeError(p1.stderr[:300] or "espeak-ng failed")
                p2 = subprocess.run(
                    ["ffmpeg", "-y", "-i", str(wav_path), "-codec:a", "libmp3lame", "-qscale:a", "4", str(out)],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if p2.returncode != 0:
                    raise RuntimeError(p2.stderr[-300:] or "ffmpeg mp3 encode failed")

            await asyncio.to_thread(_synth_local)
        except Exception as exc:
            return {"ok": False, "error": f"Offline voiceover fallback failed: {exc}"}
        finally:
            wav_path.unlink(missing_ok=True)

        rel = _rel(out)
        note = f" (fallback after {elevenlabs_note})" if elevenlabs_note else " (offline local TTS)"
        return {
            "ok": True,
            "engine": "local_espeak_tts",
            "output_path": rel,
            "output_url": f"/api/files/raw?path={rel}",
            "media_type": "audio",
            "size_kb": round(out.stat().st_size / 1024, 1),
            "summary": f"Generated voiceover MP3{note} ({round(out.stat().st_size / 1024, 1)} KB) at {rel}.",
        }

    def create_script_outline(
        topic: str,
        format: str = "shorts",
        output_path: str = "scripts/script_outline.md",
    ) -> Dict[str, Any]:
        out = settings.resolve_write_path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fmt = format.lower().strip()
        is_short = fmt in ("shorts", "short", "reels", "tiktok")

        content = f"""# {topic}
**Format:** {'Vertical Short / Reel (45-60s)' if is_short else 'Long-Form YouTube Breakdown (8-12 min)'}

## Title & Hook Options
1. **Curiosity:** Why I stopped doing {topic} manually (and built an AI agent instead)
2. **Direct Value:** Build a complete {topic} workflow in under 10 minutes
3. **Builder Angle:** Inside my Tri-Core AI Studio setup for {topic}

## Opening Hook (0:00 - 0:05)
> "If you're still switching between 6 tabs to code, edit, and ship content—watch this."
- **[Visual]**: Fast screen cut showing terminal + live 9:16 render completing automatically.

## Core Story Beats
- **Beat 1 (Problem):** Show the manual bottleneck developers and creators hit every week.
- **Beat 2 (Architecture):** Walk through the Tri-Core setup combining Gemini, OpenAI, and Anthropic with local FFmpeg & dev tools.
- **Beat 3 (Live Demo):** Run one command to generate, reframe to 9:16, caption, and export.
- **Beat 4 (Payoff):** Compare before vs. after turnaround time.

## Call To Action
> "Comment **AGENT** if you want the workflow template, and subscribe for more dev-creator builds."

## Edit & Post-Production Checklist
- [ ] Record clean 1080p screen capture
- [ ] Generate voiceover (`generate_voiceover`)
- [ ] Reframe 16:9 master to 9:16 Shorts (`reframe_shorts_9_16`)
- [ ] Generate & burn SRT captions (`generate_srt_captions` -> `burn_subtitles`)
- [ ] Export high-contrast thumbnail card (`create_thumbnail_card`)
"""
        out.write_text(content, encoding="utf-8")
        rel = _rel(out)
        return {
            "ok": True,
            "output_path": rel,
            "output_url": f"/api/files/raw?path={rel}",
            "preview": content[:900],
            "summary": f"Saved structured {fmt} script outline for '{topic}' to {rel}.",
        }

    def generate_srt_captions(
        lines: List[str],
        output_path: str = "media/captions.srt",
        seconds_per_line: float = 2.0,
    ) -> Dict[str, Any]:
        if not lines:
            return {"ok": False, "error": "Provide at least one caption line."}
        out = settings.resolve_write_path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        step = max(0.5, float(seconds_per_line))

        blocks: List[str] = []
        cursor = 0.0
        for idx, line in enumerate(lines, 1):
            start = _format_srt_ts(cursor)
            end = _format_srt_ts(cursor + step)
            blocks.append(f"{idx}\n{start} --> {end}\n{line.strip()}\n")
            cursor += step

        srt_text = "\n".join(blocks)
        out.write_text(srt_text, encoding="utf-8")
        rel = _rel(out)
        return {
            "ok": True,
            "output_path": rel,
            "output_url": f"/api/files/raw?path={rel}",
            "caption_count": len(lines),
            "total_duration_seconds": round(cursor, 2),
            "summary": f"Generated {len(lines)} timed SRT captions ({round(cursor, 2)}s) at {rel}.",
        }

    def create_thumbnail_card(
        title: str,
        subtitle: str = "SOFTWARE DEV + CREATOR WORKFLOW",
        badge: str = "AGENT # STUDIO",
        output_path: str = "media/thumbnail.png",
    ) -> Dict[str, Any]:
        out = settings.resolve_write_path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        img = Image.new("RGB", (1280, 720), color=(15, 18, 22))
        draw = ImageDraw.Draw(img)

        # Warm charcoal gradient backdrop
        for y in range(720):
            ratio = y / 720.0
            draw.line(
                [(0, y), (1280, y)],
                fill=(int(15 + ratio * 18), int(18 + ratio * 15), int(22 + ratio * 14)),
            )

        # Editorial left vertical accent rule + subtle framing border
        draw.rectangle([68, 68, 1212, 652], outline=(56, 63, 74), width=2)
        draw.rectangle([68, 68, 80, 652], fill=(232, 134, 62))

        f_badge = _load_font(24)
        f_title = _load_font(82)
        f_sub = _load_font(32)

        draw.text((126, 118), badge.upper()[:34], fill=(232, 134, 62), font=f_badge)

        wrapped = textwrap.wrap(title.strip().upper(), width=18)[:3]
        y_cursor = 198
        for line in wrapped:
            draw.text((126, y_cursor), line, fill=(246, 242, 234), font=f_title)
            y_cursor += 96

        draw.rectangle([126, y_cursor + 18, 290, y_cursor + 24], fill=(74, 186, 136))
        draw.text((126, y_cursor + 46), subtitle[:54], fill=(176, 184, 194), font=f_sub)

        img.save(out, "PNG")
        rel = _rel(out)
        return {
            "ok": True,
            "output_path": rel,
            "output_url": f"/api/files/raw?path={rel}",
            "media_type": "image",
            "resolution": "1280x720",
            "size_kb": round(out.stat().st_size / 1024, 1),
            "summary": f"Created 1280x720 studio thumbnail card at {rel}.",
        }

    registry.register(
        name="generate_voiceover",
        description="Generate an AI narration voiceover MP3 using ElevenLabs TTS.",
        category="content",
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Spoken narration script text."},
                "output_path": {"type": "string", "description": "Output MP3 path (default media/voiceover.mp3)."},
                "voice_id": {"type": "string", "description": "Optional ElevenLabs voice ID override."},
            },
            "required": ["text"],
        },
        handler=generate_voiceover,
    )
    registry.register(
        name="create_script_outline",
        description="Draft and save a structured video or Shorts script outline with title hooks, beats, and editing checklist.",
        category="content",
        parameters={
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "Video topic or headline."},
                "format": {
                    "type": "string",
                    "enum": ["shorts", "youtube"],
                    "description": "Target format ('shorts' or 'youtube').",
                },
                "output_path": {"type": "string", "description": "Destination markdown file inside scripts/."},
            },
            "required": ["topic"],
        },
        handler=create_script_outline,
    )
    registry.register(
        name="generate_srt_captions",
        description="Generate a properly timed .srt subtitle file from an ordered list of caption lines.",
        category="content",
        parameters={
            "type": "object",
            "properties": {
                "lines": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Caption lines in sequence.",
                },
                "output_path": {"type": "string", "description": "Destination .srt path (default media/captions.srt)."},
                "seconds_per_line": {"type": "number", "description": "Duration per caption line in seconds (default 2.0)."},
            },
            "required": ["lines"],
        },
        handler=generate_srt_captions,
    )
    registry.register(
        name="create_thumbnail_card",
        description="Render a crisp 1280x720 studio thumbnail PNG card using Pillow.",
        category="content",
        parameters={
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Bold headline text on the thumbnail."},
                "subtitle": {"type": "string", "description": "Supporting subtitle line."},
                "badge": {"type": "string", "description": "Top label text."},
                "output_path": {"type": "string", "description": "Destination PNG path (default media/thumbnail.png)."},
            },
            "required": ["title"],
        },
        handler=create_thumbnail_card,
    )
