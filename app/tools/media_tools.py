"""FFmpeg & FFprobe headless video/audio editing tools for content creators."""

from __future__ import annotations

import asyncio
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image, ImageDraw, ImageFont

from app.config import Settings
from app.tools.registry import ToolRegistry


def _run_cmd(cmd: List[str], timeout: int = 120) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def register_media_tools(registry: ToolRegistry, settings: Settings) -> None:
    def _rel(p: Path) -> str:
        return str(p.relative_to(settings.workspace_dir))

    async def probe_media(input_path: str) -> Dict[str, Any]:
        target = settings.resolve_workspace_path(input_path)
        if not target.exists():
            return {"ok": False, "error": f"Media file not found: {input_path}"}

        proc = await asyncio.to_thread(
            _run_cmd,
            [
                "ffprobe",
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                str(target),
            ],
            30,
        )
        if proc.returncode != 0:
            return {"ok": False, "error": f"ffprobe failed: {proc.stderr[:400]}"}

        data = json.loads(proc.stdout or "{}")
        fmt = data.get("format", {})
        streams = data.get("streams", [])
        video = next((s for s in streams if s.get("codec_type") == "video"), None)
        audio = next((s for s in streams if s.get("codec_type") == "audio"), None)

        info: Dict[str, Any] = {
            "ok": True,
            "path": _rel(target),
            "output_url": f"/api/files/raw?path={_rel(target)}",
            "duration_seconds": round(float(fmt.get("duration", 0.0)), 2),
            "size_kb": round(target.stat().st_size / 1024, 1),
            "video": (
                {
                    "codec": video.get("codec_name"),
                    "width": video.get("width"),
                    "height": video.get("height"),
                    "fps": video.get("r_frame_rate"),
                }
                if video
                else None
            ),
            "audio": (
                {
                    "codec": audio.get("codec_name"),
                    "sample_rate": audio.get("sample_rate"),
                    "channels": audio.get("channels"),
                }
                if audio
                else None
            ),
        }
        v_desc = f"{video['width']}x{video['height']} ({video.get('codec_name')})" if video else "no video"
        info["summary"] = (
            f"Probed {_rel(target)}: {info['duration_seconds']}s, {v_desc}, {info['size_kb']} KB."
        )
        return info

    async def create_demo_video(
        output_path: str = "media/demo_clip.mp4",
        duration_seconds: int = 6,
        title: str = "AGENT # STUDIO",
        subtitle: str = "DEV + CREATOR AUTOMATION",
    ) -> Dict[str, Any]:
        dur = max(2, min(int(duration_seconds), 30))
        out = settings.resolve_write_path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        # Render a crisp 1280x720 studio slate with Pillow (avoids missing drawtext fonts)
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            slate_path = Path(tf.name)

        try:
            img = Image.new("RGB", (1280, 720), color=(18, 21, 26))
            draw = ImageDraw.Draw(img)
            # Subtle warm studio horizon bands
            for y in range(720):
                ratio = y / 720.0
                r = int(18 + ratio * 16)
                g = int(21 + ratio * 14)
                b = int(26 + ratio * 18)
                draw.line([(0, y), (1280, y)], fill=(r, g, b))

            # Clean editorial frame & warm amber accent bar
            draw.rectangle([72, 72, 1208, 648], outline=(58, 66, 78), width=2)
            draw.rectangle([110, 235, 220, 243], fill=(232, 134, 62))

            f_tag = _load_font(22)
            f_title = _load_font(62)
            f_sub = _load_font(28)

            draw.text((110, 195), "STUDIO CAPTURE  //  16:9 MASTER", fill=(168, 174, 184), font=f_tag)
            draw.text((110, 270), title[:36], fill=(244, 240, 232), font=f_title)
            draw.text((110, 360), subtitle[:54], fill=(232, 134, 62), font=f_sub)
            draw.text((110, 565), f"DURATION: {dur}s   |   H.264 + AAC   |   READY FOR EDITS", fill=(132, 140, 152), font=f_tag)
            img.save(slate_path, "PNG")

            cmd = [
                "ffmpeg",
                "-y",
                "-loop",
                "1",
                "-t",
                str(dur),
                "-i",
                str(slate_path),
                "-f",
                "lavfi",
                "-t",
                str(dur),
                "-i",
                "sine=frequency=220:sample_rate=44100",
                "-vf",
                "scale=1280:720,fade=t=in:st=0:d=0.4,fade=t=out:st=" + str(max(0.5, dur - 0.5)) + ":d=0.4",
                "-af",
                "volume=0.06,afade=t=in:st=0:d=0.3,afade=t=out:st=" + str(max(0.5, dur - 0.5)) + ":d=0.4",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-r",
                "30",
                "-c:a",
                "aac",
                "-shortest",
                str(out),
            ]
            proc = await asyncio.to_thread(_run_cmd, cmd, 90)
            if proc.returncode != 0:
                return {"ok": False, "error": f"FFmpeg failed: {proc.stderr[-500:]}"}
        finally:
            slate_path.unlink(missing_ok=True)

        rel = _rel(out)
        return {
            "ok": True,
            "output_path": rel,
            "output_url": f"/api/files/raw?path={rel}",
            "media_type": "video",
            "duration_seconds": dur,
            "resolution": "1280x720",
            "size_kb": round(out.stat().st_size / 1024, 1),
            "summary": f"Generated {dur}s studio demo clip at {rel} (1280x720, {round(out.stat().st_size / 1024, 1)} KB).",
        }

    async def trim_video(
        input_path: str,
        output_path: str = "media/trimmed.mp4",
        start_seconds: float = 0.0,
        duration_seconds: float = 5.0,
    ) -> Dict[str, Any]:
        src = settings.resolve_workspace_path(input_path)
        if not src.exists():
            return {"ok": False, "error": f"Input video not found: {input_path}"}
        out = settings.resolve_write_path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        cmd = [
            "ffmpeg",
            "-y",
            "-ss",
            str(max(0.0, float(start_seconds))),
            "-i",
            str(src),
            "-t",
            str(max(0.5, float(duration_seconds))),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(out),
        ]
        proc = await asyncio.to_thread(_run_cmd, cmd, 120)
        if proc.returncode != 0:
            return {"ok": False, "error": f"FFmpeg trim failed: {proc.stderr[-500:]}"}

        rel = _rel(out)
        return {
            "ok": True,
            "output_path": rel,
            "output_url": f"/api/files/raw?path={rel}",
            "media_type": "video",
            "size_kb": round(out.stat().st_size / 1024, 1),
            "summary": f"Trimmed {_rel(src)} ({start_seconds}s for {duration_seconds}s) -> {rel}.",
        }

    async def reframe_shorts_9_16(
        input_path: str,
        output_path: str = "media/shorts_9_16.mp4",
        mode: str = "blur_bg",
    ) -> Dict[str, Any]:
        src = settings.resolve_workspace_path(input_path)
        if not src.exists():
            return {"ok": False, "error": f"Input video not found: {input_path}"}
        out = settings.resolve_write_path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        if mode == "center_crop":
            vf = "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920"
            cmd = [
                "ffmpeg", "-y", "-i", str(src), "-vf", vf,
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(out),
            ]
        else:
            # Stylish blurred pillarbox framing (keeps full horizontal code/screen readable in 9:16!)
            fc = (
                "[0:v]scale=1080:1920:force_original_aspect_ratio=increase,"
                "crop=1080:1920,boxblur=24:2[bg];"
                "[0:v]scale=1080:-2[fg];"
                "[bg][fg]overlay=(W-w)/2:(H-h)/2,format=yuv420p[v]"
            )
            cmd = [
                "ffmpeg", "-y", "-i", str(src), "-filter_complex", fc,
                "-map", "[v]", "-map", "0:a?",
                "-c:v", "libx264", "-c:a", "aac", str(out),
            ]

        proc = await asyncio.to_thread(_run_cmd, cmd, 150)
        if proc.returncode != 0:
            return {"ok": False, "error": f"FFmpeg reframe failed: {proc.stderr[-500:]}"}

        rel = _rel(out)
        return {
            "ok": True,
            "output_path": rel,
            "output_url": f"/api/files/raw?path={rel}",
            "media_type": "video",
            "resolution": "1080x1920",
            "mode": mode,
            "size_kb": round(out.stat().st_size / 1024, 1),
            "summary": f"Reframed {_rel(src)} to 9:16 Shorts ({mode}) -> {rel} (1080x1920).",
        }

    async def merge_videos(
        input_paths: List[str],
        output_path: str = "media/merged.mp4",
    ) -> Dict[str, Any]:
        if not input_paths or len(input_paths) < 2:
            return {"ok": False, "error": "Provide at least 2 video paths to merge."}

        resolved = [settings.resolve_workspace_path(p) for p in input_paths]
        for p in resolved:
            if not p.exists():
                return {"ok": False, "error": f"Input video not found: {p}"}

        out = settings.resolve_write_path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        cmd = ["ffmpeg", "-y"]
        for p in resolved:
            cmd.extend(["-i", str(p)])

        filter_parts = []
        concat_inputs = []
        for idx in range(len(resolved)):
            filter_parts.append(
                f"[{idx}:v]scale=1280:720:force_original_aspect_ratio=decrease,"
                f"pad=1280:720:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=30[v{idx}]"
            )
            concat_inputs.append(f"[v{idx}]")

        fc = ";".join(filter_parts) + f";{''.join(concat_inputs)}concat=n={len(resolved)}:v=1:a=0[vout]"
        cmd.extend(["-filter_complex", fc, "-map", "[vout]", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)])

        proc = await asyncio.to_thread(_run_cmd, cmd, 180)
        if proc.returncode != 0:
            return {"ok": False, "error": f"FFmpeg merge failed: {proc.stderr[-500:]}"}

        rel = _rel(out)
        return {
            "ok": True,
            "output_path": rel,
            "output_url": f"/api/files/raw?path={rel}",
            "media_type": "video",
            "clips_merged": len(resolved),
            "size_kb": round(out.stat().st_size / 1024, 1),
            "summary": f"Merged {len(resolved)} videos into {rel}.",
        }

    async def burn_subtitles(
        input_path: str,
        srt_path: str,
        output_path: str = "media/captioned.mp4",
    ) -> Dict[str, Any]:
        src = settings.resolve_workspace_path(input_path)
        srt = settings.resolve_workspace_path(srt_path)
        if not src.exists():
            return {"ok": False, "error": f"Input video not found: {input_path}"}
        if not srt.exists():
            return {"ok": False, "error": f"SRT subtitle file not found: {srt_path}"}

        out = settings.resolve_write_path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        escaped_srt = str(srt).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
        vf = (
            f"subtitles='{escaped_srt}':"
            "force_style='FontSize=20,PrimaryColour=&H00F4F0E8,OutlineColour=&H0012151A,"
            "BackColour=&H8012151A,BorderStyle=3,Outline=1,MarginV=36'"
        )
        cmd = [
            "ffmpeg", "-y", "-i", str(src), "-vf", vf,
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "copy", str(out),
        ]
        proc = await asyncio.to_thread(_run_cmd, cmd, 150)
        if proc.returncode != 0:
            return {"ok": False, "error": f"FFmpeg subtitle burn failed: {proc.stderr[-500:]}"}

        rel = _rel(out)
        return {
            "ok": True,
            "output_path": rel,
            "output_url": f"/api/files/raw?path={rel}",
            "media_type": "video",
            "size_kb": round(out.stat().st_size / 1024, 1),
            "summary": f"Burned captions from {_rel(srt)} into {_rel(src)} -> {rel}.",
        }

    async def mix_audio(
        video_path: str,
        audio_path: str,
        output_path: str = "media/mixed_audio.mp4",
        audio_volume: float = 0.85,
        replace_original: bool = True,
        auto_duck: bool = False,
        normalize_loudness: bool = False,
    ) -> Dict[str, Any]:
        vid = settings.resolve_workspace_path(video_path)
        aud = settings.resolve_workspace_path(audio_path)
        if not vid.exists():
            return {"ok": False, "error": f"Video not found: {video_path}"}
        if not aud.exists():
            return {"ok": False, "error": f"Audio not found: {audio_path}"}

        out = settings.resolve_write_path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        vol = max(0.05, min(float(audio_volume), 2.5))
        norm_suffix = ",loudnorm=I=-15:TP=-1.5:LRA=9" if normalize_loudness else ""

        if replace_original:
            cmd = [
                "ffmpeg", "-y", "-i", str(vid), "-i", str(aud),
                "-map", "0:v:0", "-map", "1:a:0",
                "-af", f"volume={vol}{norm_suffix}",
                "-c:v", "copy", "-c:a", "aac", "-shortest", str(out),
            ]
        elif auto_duck:
            fc = (
                f"[1:a]asplit=2[vo_main][vo_sc];"
                f"[0:a]volume=0.40[bg_low];"
                f"[bg_low][vo_sc]sidechaincompress=threshold=0.03:ratio=5:attack=12:release=220[bg_duck];"
                f"[vo_main]volume={vol}[vgain];"
                f"[vgain][bg_duck]amix=inputs=2:duration=shortest:normalize=0{norm_suffix}[aout]"
            )
            cmd = [
                "ffmpeg", "-y", "-i", str(vid), "-i", str(aud),
                "-filter_complex", fc,
                "-map", "0:v:0", "-map", "[aout]",
                "-c:v", "copy", "-c:a", "aac", "-shortest", str(out),
            ]
        else:
            cmd = [
                "ffmpeg", "-y", "-i", str(vid), "-i", str(aud),
                "-filter_complex",
                f"[0:a]volume=0.35[a0];[1:a]volume={vol}[a1];[a0][a1]amix=inputs=2:duration=shortest{norm_suffix}[aout]",
                "-map", "0:v:0", "-map", "[aout]",
                "-c:v", "copy", "-c:a", "aac", "-shortest", str(out),
            ]

        proc = await asyncio.to_thread(_run_cmd, cmd, 120)
        if proc.returncode != 0:
            return {"ok": False, "error": f"FFmpeg audio mix failed: {proc.stderr[-500:]}"}

        rel = _rel(out)
        return {
            "ok": True,
            "output_path": rel,
            "output_url": f"/api/files/raw?path={rel}",
            "media_type": "video",
            "auto_ducked": bool(auto_duck and not replace_original),
            "normalized_loudness": bool(normalize_loudness),
            "size_kb": round(out.stat().st_size / 1024, 1),
            "summary": f"Mixed {_rel(aud)} onto {_rel(vid)} -> {rel}.",
        }

    registry.register(
        name="probe_media",
        description="Inspect video or audio file metadata (resolution, duration, codecs, size) via ffprobe.",
        category="media",
        parameters={
            "type": "object",
            "properties": {
                "input_path": {"type": "string", "description": "Workspace-relative path (e.g., media/demo_clip.mp4)."},
            },
            "required": ["input_path"],
        },
        handler=probe_media,
    )
    registry.register(
        name="create_demo_video",
        description="Generate a clean 1280x720 MP4 studio video clip with fade transitions and subtle audio for testing or intros.",
        category="media",
        parameters={
            "type": "object",
            "properties": {
                "output_path": {"type": "string", "description": "Output MP4 path (default media/demo_clip.mp4)."},
                "duration_seconds": {"type": "integer", "description": "Clip duration in seconds (2-30)."},
                "title": {"type": "string", "description": "Main title displayed on the video slate."},
                "subtitle": {"type": "string", "description": "Subtitle displayed under the title."},
            },
        },
        handler=create_demo_video,
    )
    registry.register(
        name="trim_video",
        description="Trim a video clip starting at start_seconds for duration_seconds using FFmpeg.",
        category="media",
        parameters={
            "type": "object",
            "properties": {
                "input_path": {"type": "string", "description": "Source video path inside workspace."},
                "output_path": {"type": "string", "description": "Destination MP4 path."},
                "start_seconds": {"type": "number", "description": "Start timestamp in seconds."},
                "duration_seconds": {"type": "number", "description": "Length of output clip in seconds."},
            },
            "required": ["input_path"],
        },
        handler=trim_video,
    )
    registry.register(
        name="reframe_shorts_9_16",
        description="Reframe a horizontal video into 1080x1920 vertical 9:16 format for YouTube Shorts/Reels.",
        category="media",
        parameters={
            "type": "object",
            "properties": {
                "input_path": {"type": "string", "description": "Source video path inside workspace."},
                "output_path": {"type": "string", "description": "Destination MP4 path (default media/shorts_9_16.mp4)."},
                "mode": {
                    "type": "string",
                    "enum": ["blur_bg", "center_crop"],
                    "description": "blur_bg keeps full 16:9 content over blurred background; center_crop crops center.",
                },
            },
            "required": ["input_path"],
        },
        handler=reframe_shorts_9_16,
    )
    registry.register(
        name="merge_videos",
        description="Concatenate two or more video clips into a single normalized 1280x720 MP4.",
        category="media",
        parameters={
            "type": "object",
            "properties": {
                "input_paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Ordered list of workspace video paths to concatenate.",
                },
                "output_path": {"type": "string", "description": "Destination MP4 path."},
            },
            "required": ["input_paths"],
        },
        handler=merge_videos,
    )
    registry.register(
        name="burn_subtitles",
        description="Burn an SRT subtitle file directly into a video with readable studio styling.",
        category="media",
        parameters={
            "type": "object",
            "properties": {
                "input_path": {"type": "string", "description": "Source video path."},
                "srt_path": {"type": "string", "description": "Path to .srt subtitle file."},
                "output_path": {"type": "string", "description": "Destination captioned MP4 path."},
            },
            "required": ["input_path", "srt_path"],
        },
        handler=burn_subtitles,
    )
    registry.register(
        name="mix_audio",
        description="Attach or mix a voiceover/music audio file onto a video.",
        category="media",
        parameters={
            "type": "object",
            "properties": {
                "video_path": {"type": "string", "description": "Source video path."},
                "audio_path": {"type": "string", "description": "Source MP3/WAV audio path."},
                "output_path": {"type": "string", "description": "Destination MP4 path."},
                "audio_volume": {"type": "number", "description": "Volume multiplier for added audio (default 0.85)."},
                "replace_original": {"type": "boolean", "description": "Replace video audio track instead of ducking/mixing."},
            },
            "required": ["video_path", "audio_path"],
        },
        handler=mix_audio,
    )
