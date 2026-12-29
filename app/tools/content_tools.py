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
        expression_style: Optional[str] = None,
        voice_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        import asyncio
        import base64
        import shutil
        import subprocess
        import tempfile

        clean_text = text.strip()
        if not clean_text:
            return {"ok": False, "error": "Voiceover text cannot be empty."}

        out = settings.resolve_write_path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        api_key = settings.get_key("ELEVENLABS_API_KEY")
        gemini_key = settings.get_key("GEMINI_API_KEY")
        elevenlabs_note = ""

        # 0. Try free self-hosted local voice-clone server (e.g. Docker XTTS-v2) if configured
        local_clone_url = (settings.local_voice_clone_url or "").strip().rstrip("/")
        if local_clone_url:
            samples_dir = settings.workspace_dir / "media" / "voice_samples"
            speaker_file: Optional[Path] = None
            if samples_dir.exists() and samples_dir.is_dir():
                wavs = sorted(
                    (p for p in samples_dir.iterdir() if p.is_file() and p.suffix.lower() in (".wav", ".mp3")),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
                if wavs:
                    speaker_file = wavs[0]
            if speaker_file is not None:
                has_tamil = any("\u0b80" <= ch <= "\u0bff" for ch in clean_text)
                try:
                    async with httpx.AsyncClient(timeout=60.0) as client:
                        resp = await client.post(
                            f"{local_clone_url}/tts_to_audio",
                            json={
                                "text": clean_text[:2500],
                                "speaker_wav": speaker_file.name,
                                "language": "ta" if has_tamil else "en",
                            },
                        )
                    if resp.status_code == 200 and resp.content and len(resp.content) > 200:
                        out.write_bytes(resp.content)
                        rel = _rel(out)
                        return {
                            "ok": True,
                            "engine": "local_xtts_clone",
                            "speaker_sample": speaker_file.name,
                            "output_path": rel,
                            "output_url": f"/api/files/raw?path={rel}",
                            "media_type": "audio",
                            "size_kb": round(out.stat().st_size / 1024, 1),
                            "summary": (
                                f"Generated free local cloned voiceover using '{speaker_file.name}' "
                                f"({round(out.stat().st_size / 1024, 1)} KB) at {rel}."
                            ),
                        }
                except Exception:
                    pass

        # 0.5. Try Gemini 3.8 Flash TTS (expressive human acting, inline vocal tags, regional accents)
        if gemini_key:
            tts_model = (settings.gemini_tts_model or "gemini-3.8-flash-tts").strip()
            g_voice = (voice_name or settings.gemini_tts_voice or "Puck").strip()
            style_dir = (
                expression_style
                or "Speak like a warm, expressive, charismatic human creator with natural rhythm, subtle emotional inflection, and conversational pauses."
            ).strip()
            part: Dict[str, Any] = {
                "text": clean_text[:2500],
                "speech_metadata": {"style": style_dir},
            }
            payload_g = {
                "contents": [{"role": "user", "parts": [part]}],
                "generationConfig": {
                    "responseModalities": ["AUDIO"],
                    "speechConfig": {
                        "voiceConfig": {
                            "prebuiltVoiceConfig": {"voiceName": g_voice}
                        }
                    },
                },
            }
            g_url = f"https://generativelanguage.googleapis.com/v1beta/models/{tts_model}:generateContent"
            try:
                async with httpx.AsyncClient(timeout=60.0) as client:
                    g_resp = await client.post(
                        g_url,
                        headers={
                            "x-goog-api-key": gemini_key,
                            "Content-Type": "application/json",
                        },
                        json=payload_g,
                    )
                if g_resp.status_code == 200:
                    data = g_resp.json()
                    cand_parts = (
                        data.get("candidates", [{}])[0]
                        .get("content", {})
                        .get("parts", [])
                    )
                    audio_b64 = ""
                    audio_mime = "audio/pcm;rate=24000"
                    for p_item in cand_parts:
                        inline = p_item.get("inlineData") or p_item.get("inline_data") or {}
                        if inline.get("data"):
                            audio_b64 = str(inline["data"])
                            audio_mime = str(inline.get("mimeType") or inline.get("mime_type") or audio_mime)
                            break
                    if audio_b64:
                        raw_bytes = base64.b64decode(audio_b64)
                        is_pcm = "pcm" in audio_mime.lower() or "l16" in audio_mime.lower()
                        if shutil.which("ffmpeg"):
                            with tempfile.NamedTemporaryFile(suffix=".pcm" if is_pcm else ".audio", delete=False) as tf:
                                tf.write(raw_bytes)
                                tmp_in = Path(tf.name)
                            try:
                                in_args = ["-f", "s16le", "-ar", "24000", "-ac", "1", "-i", str(tmp_in)] if is_pcm else ["-i", str(tmp_in)]
                                # Trim trailing 60ms boundary pop & apply subtle studio warmth EQ
                                af = "areverse,atrim=start=0.06,afade=t=in:d=0.025,areverse,highpass=f=80,equalizer=f=180:width_type=o:width=1.2:g=2.0"
                                enc_args = ["-c:a", "pcm_s16le", "-ar", "44100", "-ac", "2"] if out.suffix.lower() == ".wav" else ["-codec:a", "libmp3lame", "-qscale:a", "2"]
                                proc = await asyncio.to_thread(
                                    subprocess.run,
                                    ["ffmpeg", "-y", *in_args, "-af", af, *enc_args, str(out)],
                                    capture_output=True,
                                    timeout=45,
                                )
                                if proc.returncode != 0 or not out.exists() or out.stat().st_size < 200:
                                    out.write_bytes(raw_bytes)
                            finally:
                                tmp_in.unlink(missing_ok=True)
                        else:
                            out.write_bytes(raw_bytes)
                        rel = _rel(out)
                        return {
                            "ok": True,
                            "engine": f"gemini_tts:{tts_model}",
                            "voice_name": g_voice,
                            "expression_style": style_dir,
                            "output_path": rel,
                            "output_url": f"/api/files/raw?path={rel}",
                            "media_type": "audio",
                            "size_kb": round(out.stat().st_size / 1024, 1),
                            "summary": (
                                f"Generated expressive Gemini human voiceover ({tts_model}, voice={g_voice}) "
                                f"({round(out.stat().st_size / 1024, 1)} KB) at {rel}."
                            ),
                        }
            except Exception:
                pass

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

    async def generate_ai_image(
        prompt: str,
        output_path: str = "media/ai_art.png",
        aspect_ratio: str = "9:16",
    ) -> Dict[str, Any]:
        """Generate custom AI artwork/B-roll via Gemini Imagen or OpenAI Images, with stylized local poster fallback."""
        import asyncio
        import base64

        clean_prompt = (prompt or "").strip()
        if not clean_prompt:
            return {"ok": False, "error": "Image prompt cannot be empty."}
        out = settings.resolve_write_path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        aspect = aspect_ratio if aspect_ratio in ("9:16", "16:9", "1:1", "4:3", "3:4") else "9:16"
        cloud_errors: List[str] = []

        # 1. Try Google Gemini Imagen via google-genai SDK
        gemini_key = settings.get_provider_key("gemini")
        if gemini_key:
            try:
                from google import genai
                from google.genai import types

                def _call_gemini_img() -> Optional[bytes]:
                    client = genai.Client(api_key=gemini_key)
                    resp = client.models.generate_images(
                        model=settings.gemini_image_model,
                        prompt=clean_prompt,
                        config=types.GenerateImagesConfig(
                            number_of_images=1,
                            aspect_ratio=aspect,
                        ),
                    )
                    imgs = getattr(resp, "generated_images", None) or []
                    if imgs and getattr(imgs[0], "image", None) and getattr(imgs[0].image, "image_bytes", None):
                        return bytes(imgs[0].image.image_bytes)
                    return None

                img_bytes = await asyncio.to_thread(_call_gemini_img)
                if img_bytes:
                    out.write_bytes(img_bytes)
                    rel = _rel(out)
                    return {
                        "ok": True,
                        "engine": f"gemini:{settings.gemini_image_model}",
                        "output_path": rel,
                        "output_url": f"/api/files/raw?path={rel}",
                        "media_type": "image",
                        "aspect_ratio": aspect,
                        "size_kb": round(out.stat().st_size / 1024, 1),
                        "summary": f"Generated AI artwork via Gemini ({aspect}) at {rel}.",
                    }
            except Exception as exc:
                cloud_errors.append(f"Gemini Imagen: {type(exc).__name__}")

        # 2. Try OpenAI Images API (gpt-image-1)
        openai_key = settings.get_provider_key("openai")
        if openai_key:
            try:
                from openai import AsyncOpenAI

                size_map = {"9:16": "1024x1536", "16:9": "1536x1024", "1:1": "1024x1024"}
                client = AsyncOpenAI(api_key=openai_key, timeout=60.0)
                resp = await client.images.generate(
                    model="gpt-image-1",
                    prompt=clean_prompt,
                    size=size_map.get(aspect, "1024x1024"),
                )
                data = getattr(resp, "data", None) or []
                b64 = getattr(data[0], "b64_json", None) if data else None
                if b64:
                    out.write_bytes(base64.b64decode(b64))
                    rel = _rel(out)
                    return {
                        "ok": True,
                        "engine": "openai:gpt-image-1",
                        "output_path": rel,
                        "output_url": f"/api/files/raw?path={rel}",
                        "media_type": "image",
                        "aspect_ratio": aspect,
                        "size_kb": round(out.stat().st_size / 1024, 1),
                        "summary": f"Generated AI artwork via OpenAI ({aspect}) at {rel}.",
                    }
            except Exception as exc:
                cloud_errors.append(f"OpenAI Images: {type(exc).__name__}")

        # 3. Stylized local studio poster fallback (zero-key offline guarantee)
        dims = {"9:16": (720, 1280), "16:9": (1280, 720), "1:1": (900, 900), "4:3": (960, 720), "3:4": (720, 960)}
        w, h = dims.get(aspect, (720, 1280))
        img = Image.new("RGB", (w, h), (16, 20, 30))
        draw = ImageDraw.Draw(img)
        for y in range(h):
            r = y / max(1, h - 1)
            col = (int(16 + 44 * r), int(22 + 18 * r), int(36 + 52 * (1 - r)))
            draw.line([(0, y), (w, y)], fill=col)
        draw.rounded_rectangle([36, 36, w - 36, h - 36], radius=28, outline=(245, 158, 11), width=4)
        f_badge = _load_font(22)
        f_title = _load_font(44)
        draw.text((70, 82), "AGENT # STUDIO VISUAL CARD", fill=(245, 158, 11), font=f_badge)
        wrapped = textwrap.wrap(clean_prompt[:140], width=20)[:6]
        cy = h // 2 - (len(wrapped) * 58) // 2
        for line in wrapped:
            draw.text((70, cy), line, fill=(248, 250, 252), font=f_title)
            cy += 58
        img.save(out, "PNG")
        rel = _rel(out)
        note = f" (local poster fallback; {'; '.join(cloud_errors)})" if cloud_errors else " (local poster fallback; add GEMINI_API_KEY or OPENAI_API_KEY for cloud AI art)"
        return {
            "ok": True,
            "engine": "local_pillow_poster",
            "output_path": rel,
            "output_url": f"/api/files/raw?path={rel}",
            "media_type": "image",
            "aspect_ratio": aspect,
            "size_kb": round(out.stat().st_size / 1024, 1),
            "summary": f"Generated {w}x{h} visual card at {rel}{note}.",
        }

    async def generate_ai_video(
        prompt: str,
        output_path: str = "media/ai_video.mp4",
        aspect_ratio: str = "9:16",
        duration_seconds: int = 8,
        reference_image_path: Optional[str] = None,
        model: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Generate cinematic Google Flow-style AI video with native audio via Gemini Video API (gemini-omni-1.2-flash / Veo)."""
        import asyncio
        import time as _time

        clean_prompt = (prompt or "").strip()
        if not clean_prompt:
            return {"ok": False, "error": "Video prompt cannot be empty."}
        out = settings.resolve_write_path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        ref_img_path: Optional[Path] = None
        if reference_image_path:
            ref_img_path = settings.resolve_workspace_path(reference_image_path)
            if not ref_img_path.exists() or not ref_img_path.is_file():
                return {"ok": False, "error": f"Reference image not found: {reference_image_path}"}

        gemini_key = settings.get_provider_key("gemini")
        if not gemini_key:
            return {
                "ok": False,
                "error": (
                    "GEMINI_API_KEY is required for Google Flow / Gemini Omni Flash AI video generation. "
                    "Get a Gemini API key from https://aistudio.google.com/apikey and set GEMINI_API_KEY in .env or API Keys, "
                    "or use render_meme_reel for free local animated Reels."
                ),
            }

        target_model = (model or settings.gemini_video_model or "gemini-omni-1.2-flash").strip()
        aspect = aspect_ratio if aspect_ratio in ("9:16", "16:9") else "9:16"
        dur = max(3, min(15, int(duration_seconds or 8)))

        def _call_gemini_video() -> bytes:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=gemini_key)
            cfg_kwargs: Dict[str, Any] = {
                "aspect_ratio": aspect,
                "duration_seconds": dur,
            }
            call_kwargs: Dict[str, Any] = {
                "model": target_model,
                "prompt": clean_prompt,
                "config": types.GenerateVideosConfig(**cfg_kwargs),
            }
            if ref_img_path is not None:
                call_kwargs["image"] = types.Image.from_file(location=str(ref_img_path))

            operation = client.models.generate_videos(**call_kwargs)
            deadline = _time.monotonic() + 240.0
            while not getattr(operation, "done", False):
                if _time.monotonic() > deadline:
                    raise TimeoutError("Gemini AI video generation timed out after 240s.")
                _time.sleep(5)
                operation = client.operations.get(operation)

            resp = getattr(operation, "response", None) or getattr(operation, "result", None)
            vids = getattr(resp, "generated_videos", None) or []
            if not vids:
                raise RuntimeError("Gemini video API returned no generated videos.")
            video_obj = vids[0].video
            if getattr(video_obj, "video_bytes", None):
                return bytes(video_obj.video_bytes)
            downloaded = client.files.download(file=video_obj)
            if isinstance(downloaded, (bytes, bytearray)):
                return bytes(downloaded)
            video_obj.save(str(out))
            return out.read_bytes()

        try:
            video_bytes = await asyncio.to_thread(_call_gemini_video)
            if video_bytes:
                out.write_bytes(video_bytes)
        except Exception as exc:
            return {"ok": False, "error": f"Gemini AI video generation failed ({target_model}): {exc}"}

        rel = _rel(out)
        return {
            "ok": True,
            "engine": f"gemini_video:{target_model}",
            "output_path": rel,
            "output_url": f"/api/files/raw?path={rel}",
            "media_type": "video",
            "aspect_ratio": aspect,
            "duration_seconds": dur,
            "size_kb": round(out.stat().st_size / 1024, 1),
            "summary": f"Generated {dur}s AI video ({aspect}, {target_model}) at {rel}.",
        }

    registry.register(
        name="generate_voiceover",
        description=(
            "Generate expressive human narration voiceover "
            "(Local XTTS clone -> Gemini 3.8 Flash TTS with acting styles -> ElevenLabs HD -> Indian/Tamil Neural TTS -> offline fallback)."
        ),
        category="content",
        permission="WRITE",
        parameters={
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "Spoken narration script text (supports Gemini inline tags like <laugh>, <sigh>, <short pause>).",
                },
                "output_path": {"type": "string", "description": "Output MP3/WAV path (default media/voiceover.mp3)."},
                "voice_id": {"type": "string", "description": "Optional ElevenLabs voice ID override."},
                "expression_style": {
                    "type": "string",
                    "description": "Optional human acting direction for Gemini 3.8 Flash TTS (e.g. 'Excited Chennai creator, energetic and funny').",
                },
                "voice_name": {
                    "type": "string",
                    "description": "Optional Gemini 3.8 Flash TTS voice name (e.g. Puck, Kore, Charon, Veda).",
                },
            },
            "required": ["text"],
        },
        handler=generate_voiceover,
    )
    registry.register(
        name="create_script_outline",
        description="Draft and save a structured video or Shorts script outline with title hooks, beats, and editing checklist.",
        category="content",
        permission="WRITE",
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
        permission="WRITE",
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
        permission="WRITE",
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
    registry.register(
        name="generate_ai_image",
        description="Generate AI artwork, meme scene visuals, or thumbnails via Gemini Imagen / OpenAI Images (with offline poster fallback).",
        category="content",
        permission="WRITE",
        parameters={
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Detailed visual prompt for the image."},
                "output_path": {"type": "string", "default": "media/ai_art.png"},
                "aspect_ratio": {"type": "string", "enum": ["9:16", "16:9", "1:1", "4:3", "3:4"], "default": "9:16"},
            },
            "required": ["prompt"],
        },
        handler=generate_ai_image,
    )
    registry.register(
        name="generate_ai_video",
        description="Generate cinematic Google Flow-style AI video with native audio via Gemini Video API (gemini-omni-1.2-flash / Veo).",
        category="media",
        permission="WRITE",
        parameters={
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Cinematic scene prompt including motion and audio cues."},
                "output_path": {"type": "string", "default": "media/ai_video.mp4"},
                "aspect_ratio": {"type": "string", "enum": ["9:16", "16:9"], "default": "9:16"},
                "duration_seconds": {"type": "integer", "default": 8},
                "reference_image_path": {"type": "string", "description": "Optional workspace image path to animate."},
                "model": {"type": "string", "description": "Optional model override (default gemini-omni-1.2-flash or veo-3.1-generate-001)."},
            },
            "required": ["prompt"],
        },
        handler=generate_ai_video,
    )
