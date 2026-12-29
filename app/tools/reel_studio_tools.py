"""Viral Reels & Content Studio tools: royalty-free beat synthesizer, animated Tamil/English meme reels, and word-pop captions."""

from __future__ import annotations

import asyncio
import math
import random
import shutil
import struct
import subprocess
import tempfile
import uuid
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

from app.config import Settings
from app.tools.registry import ToolRegistry


EXPORT_PRESETS: Dict[str, Dict[str, Any]] = {
    "youtube_shorts": {"label": "YouTube Shorts (9:16, <60s)", "width": 720, "height": 1280, "fps": 24, "max_seconds": 60},
    "instagram_reels": {"label": "Instagram Reels (9:16)", "width": 720, "height": 1280, "fps": 24, "max_seconds": 90},
    "youtube_landscape": {"label": "YouTube HD (16:9)", "width": 1280, "height": 720, "fps": 24, "max_seconds": 300},
    "linkedin_square": {"label": "LinkedIn / Feed Square (1:1)", "width": 720, "height": 720, "fps": 24, "max_seconds": 120},
}

BEAT_STYLES: Dict[str, Dict[str, Any]] = {
    "kuthu": {"label": "Kuthu Groove (126 BPM)", "default_bpm": 126},
    "lofi": {"label": "Lo-Fi Chill (84 BPM)", "default_bpm": 84},
    "tech": {"label": "Tech Synthwave (118 BPM)", "default_bpm": 118},
    "trap": {"label": "Hype Trap (136 BPM)", "default_bpm": 136},
}


def _load_font(size: int, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        (
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
        )
        if mono
        else (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        )
    )
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _probe_duration(path: Path) -> float:
    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=nw=1:nk=1",
                str(path),
            ],
            text=True,
            timeout=15,
        ).strip()
        return max(0.2, float(out))
    except Exception:
        return 4.0


def synthesize_beat_wav(out_wav: Path, style: str = "kuthu", duration_seconds: float = 20.0, bpm: Optional[int] = None) -> Dict[str, Any]:
    """Generate a clean, royalty-free stereo 16-bit WAV background groove locally in pure Python."""
    key = (style or "kuthu").strip().lower()
    if key not in BEAT_STYLES:
        key = "kuthu"
    tempo = int(bpm or BEAT_STYLES[key]["default_bpm"])
    tempo = max(60, min(180, tempo))
    dur = max(1.0, min(180.0, float(duration_seconds)))

    sr = 44100
    n_samples = int(dur * sr)
    step_sec = (60.0 / tempo) / 4.0

    # Style-specific rhythmic & melodic patterns (16th-note grid)
    if key == "lofi":
        kick_steps = {0, 7, 10}
        snare_steps = {4, 12}
        melody = [261.63, 0, 0, 329.63, 392.00, 0, 0, 0, 293.66, 0, 0, 349.23, 440.00, 0, 392.00, 0]
        bass = [65.41, 0, 0, 0, 73.42, 0, 0, 0, 82.41, 0, 0, 0, 73.42, 0, 0, 0]
    elif key == "tech":
        kick_steps = {0, 4, 8, 12}
        snare_steps = {4, 12}
        melody = [220.00, 261.63, 329.63, 440.00, 329.63, 261.63, 220.00, 329.63, 246.94, 293.66, 392.00, 493.88, 392.00, 293.66, 246.94, 392.00]
        bass = [55.00, 55.00, 0, 55.00, 55.00, 0, 65.41, 65.41, 61.74, 61.74, 0, 61.74, 73.42, 0, 65.41, 0]
    elif key == "trap":
        kick_steps = {0, 3, 6, 10}
        snare_steps = {4, 12}
        melody = [329.63, 0, 311.13, 0, 261.63, 0, 0, 246.94, 329.63, 0, 392.00, 0, 329.63, 0, 293.66, 0]
        bass = [49.00, 49.00, 0, 49.00, 0, 0, 55.00, 0, 49.00, 0, 65.41, 0, 55.00, 0, 49.00, 0]
    else:  # kuthu
        kick_steps = {0, 4, 8, 10, 12}
        snare_steps = {4, 12, 14}
        melody = [293.66, 0, 349.23, 392.00, 440.00, 0, 392.00, 349.23, 293.66, 0, 523.25, 440.00, 392.00, 349.23, 329.63, 0]
        bass = [73.42, 73.42, 0, 73.42, 87.31, 0, 98.00, 0, 73.42, 73.42, 0, 110.00, 98.00, 0, 87.31, 82.41]

    rng = random.Random(101 + len(key))
    frames = bytearray(n_samples * 4)

    for i in range(n_samples):
        t = i / sr
        step_f = t / step_sec
        step_idx = int(step_f) % 16
        step_t = (step_f - int(step_f)) * step_sec

        kick = 0.0
        if step_idx in kick_steps and step_t < 0.14:
            k_freq = 140.0 * math.exp(-step_t * 26.0) + 45.0
            kick = math.sin(2.0 * math.pi * k_freq * step_t) * math.exp(-step_t * 19.0) * 0.58

        snare = 0.0
        if step_idx in snare_steps and step_t < 0.08:
            snare = (rng.random() * 2.0 - 1.0) * math.exp(-step_t * 42.0) * 0.28

        hat = 0.0
        if (step_idx % 2 == 1 or (key == "trap" and step_idx in (13, 14, 15))) and step_t < 0.03:
            hat = (rng.random() * 2.0 - 1.0) * math.exp(-step_t * 95.0) * 0.10

        b_val = 0.0
        bf = bass[step_idx]
        if bf > 0 and step_t < step_sec * 0.9:
            b_val = (0.72 * math.sin(2.0 * math.pi * bf * t) + 0.28 * math.sin(4.0 * math.pi * bf * t)) * math.exp(-step_t * 8.0) * 0.26

        m_val = 0.0
        mf = melody[step_idx]
        if mf > 0 and step_t < step_sec * 0.95:
            env = min(1.0, step_t / 0.008) * math.exp(-step_t * (6.5 if key == "lofi" else 8.5))
            m_val = (0.68 * math.sin(2.0 * math.pi * mf * t) + 0.22 * math.sin(4.0 * math.pi * mf * t)) * env * 0.19

        fade = 1.0
        if t < 0.35:
            fade = t / 0.35
        elif t > dur - 0.8:
            fade = max(0.0, (dur - t) / 0.8)

        sample = max(-0.95, min(0.95, (kick + snare + hat + b_val + m_val) * fade))
        val = int(sample * 32767)
        struct.pack_into("<hh", frames, i * 4, val, val)

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(frames))

    return {"style": key, "bpm": tempo, "duration_seconds": round(dur, 2)}


def _build_gradient_backdrop(w: int, h: int, seed: int) -> Image.Image:
    """Create a rich dark studio gradient backdrop when a scene has no custom image."""
    palettes = [
        ((15, 23, 42), (88, 28, 135)),
        ((17, 24, 39), (180, 83, 9)),
        ((6, 78, 59), (15, 23, 42)),
        ((30, 27, 75), (157, 23, 77)),
    ]
    c1, c2 = palettes[seed % len(palettes)]
    img = Image.new("RGB", (w, h), c1)
    draw = ImageDraw.Draw(img)
    for y in range(h):
        r = y / max(1, h - 1)
        col = tuple(int(c1[i] * (1.0 - r) + c2[i] * r) for i in range(3))
        draw.line([(0, y), (w, y)], fill=col)
    return img


def _load_cover_canvas(path: Optional[Path], w: int, h: int, seed: int) -> Image.Image:
    if path and path.exists() and path.is_file():
        try:
            im = Image.open(path).convert("RGB")
            src_ratio = im.width / max(1, im.height)
            dst_ratio = w / max(1, h)
            if src_ratio > dst_ratio:
                new_h = h
                new_w = int(round(new_h * src_ratio))
            else:
                new_w = w
                new_h = int(round(new_w / src_ratio))
            im = im.resize((new_w, new_h), Image.Resampling.LANCZOS)
            x0 = (new_w - w) // 2
            y0 = (new_h - h) // 2
            return im.crop((x0, y0, x0 + w, y0 + h))
        except Exception:
            pass
    return _build_gradient_backdrop(w, h, seed)


def _draw_word_pop_overlay(
    od: ImageDraw.ImageDraw,
    words: List[str],
    active_idx: int,
    width: int,
    center_y: int,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    pill_rgb: Tuple[int, int, int] = (250, 204, 21),
) -> None:
    if not words:
        return
    space_w = 14
    max_line_w = int(width * 0.88)
    lines: List[List[Tuple[int, str, int, int]]] = [[]]
    cur_w = 0
    for idx_w, w_str in enumerate(words):
        disp = w_str.upper()
        bb = od.textbbox((0, 0), disp, font=font)
        ww = bb[2] - bb[0]
        wh = bb[3] - bb[1]
        if lines[-1] and cur_w + space_w + ww > max_line_w:
            lines.append([])
            cur_w = 0
        lines[-1].append((idx_w, disp, ww, wh))
        cur_w += (space_w if len(lines[-1]) > 1 else 0) + ww

    line_h = max(48, int(width * 0.088))
    start_y = center_y - (len(lines) - 1) * (line_h // 2)
    for l_idx, items in enumerate(lines):
        total_lw = sum(it[2] for it in items) + space_w * max(0, len(items) - 1)
        cur_x = width // 2 - total_lw // 2
        ly = start_y + l_idx * line_h
        for idx_w, disp, ww, wh in items:
            if idx_w == active_idx:
                od.rounded_rectangle(
                    [cur_x - 10, ly - 6, cur_x + ww + 10, ly + wh + 12],
                    radius=11,
                    fill=(*pill_rgb, 248),
                    outline=(15, 18, 24, 255),
                    width=3,
                )
                od.text((cur_x, ly), disp, font=font, fill=(14, 16, 22))
            else:
                od.text(
                    (cur_x, ly),
                    disp,
                    font=font,
                    fill=(255, 255, 255),
                    stroke_width=4,
                    stroke_fill=(10, 12, 16),
                )
            cur_x += ww + space_w


def _parse_hex_rgb(hex_str: str, fallback: Tuple[int, int, int] = (250, 204, 21)) -> Tuple[int, int, int]:
    s = (hex_str or "").strip().lstrip("#")
    if len(s) == 6:
        try:
            return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
        except ValueError:
            pass
    return fallback


def register_reel_studio_tools(registry: ToolRegistry, settings: Settings) -> None:
    def _rel(p: Path) -> str:
        return str(p.relative_to(settings.workspace_dir))

    async def generate_bg_beat(
        style: str = "kuthu",
        duration_seconds: float = 20.0,
        bpm: Optional[int] = None,
        output_path: str = "media/bg_beat.wav",
    ) -> Dict[str, Any]:
        out = settings.resolve_write_path(output_path)
        info = await asyncio.to_thread(synthesize_beat_wav, out, style, duration_seconds, bpm)
        rel = _rel(out)
        return {
            "ok": True,
            "output_path": rel,
            "output_url": f"/api/files/raw?path={rel}",
            "media_type": "audio",
            **info,
            "summary": f"Generated royalty-free '{info['style']}' beat ({info['bpm']} BPM, {info['duration_seconds']}s) at {rel}.",
        }

    async def render_meme_reel(
        scenes: List[Dict[str, Any]],
        output_path: str = "media/meme_reel.mp4",
        preset: str = "instagram_reels",
        bg_music_style: str = "kuthu",
        bg_music_path: Optional[str] = None,
        narrate: bool = True,
        fps: Optional[int] = None,
    ) -> Dict[str, Any]:
        if not scenes or not isinstance(scenes, list):
            return {"ok": False, "error": "Provide at least 1 scene in 'scenes'."}
        if not shutil.which("ffmpeg"):
            return {"ok": False, "error": "FFmpeg is not installed on this system."}

        out_mp4 = settings.resolve_write_path(output_path)
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        out_srt = settings.resolve_write_path(str(out_mp4.with_suffix(".srt").relative_to(settings.workspace_dir)))

        p_cfg = EXPORT_PRESETS.get(preset, EXPORT_PRESETS["instagram_reels"])
        width = int(p_cfg["width"])
        height = int(p_cfg["height"])
        use_fps = max(12, min(30, int(fps or p_cfg["fps"])))
        transition_sec = 0.30 if len(scenes) > 1 else 0.0

        with tempfile.TemporaryDirectory(prefix="agentsharp_reel_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            prepared: List[Dict[str, Any]] = []

            for idx, raw_sc in enumerate(scenes[:10]):
                sc = dict(raw_sc or {})
                img_path: Optional[Path] = None
                if sc.get("image_path"):
                    try:
                        img_path = settings.resolve_workspace_path(str(sc["image_path"]))
                    except ValueError as exc:
                        return {"ok": False, "error": str(exc)}

                narration = str(sc.get("narration", "") or "").strip()
                caption = str(sc.get("caption_text") or narration or sc.get("meme_top") or "").strip()
                vo_wav: Optional[Path] = None
                scene_dur = float(sc.get("duration") or 3.5)

                if narrate and narration:
                    vo_rel = f"media/.reel_vo_{uuid.uuid4().hex[:8]}.mp3"
                    vo_res = await registry.execute(
                        "generate_voiceover",
                        {"text": narration, "output_path": vo_rel},
                    )
                    if vo_res.get("ok"):
                        vo_file = settings.resolve_workspace_path(vo_res["output_path"])
                        wav_tmp = tmp_dir / f"vo_{idx}.wav"
                        subprocess.run(
                            [
                                "ffmpeg", "-y", "-i", str(vo_file),
                                "-af", "highpass=f=85,acompressor=threshold=-18dB:ratio=2.6:attack=5:release=60,apad=pad_dur=0.25",
                                "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le",
                                str(wav_tmp),
                            ],
                            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                        )
                        vo_file.unlink(missing_ok=True)
                        vo_wav = wav_tmp
                        scene_dur = max(1.5, _probe_duration(wav_tmp))

                prepared.append(
                    {
                        "image_path": img_path,
                        "meme_top": str(sc.get("meme_top", f"SCENE {idx + 1}")),
                        "meme_sub": str(sc.get("meme_sub", "AGENT # REEL STUDIO")),
                        "stamp": str(sc.get("stamp", "")),
                        "caption": caption,
                        "words": caption.split(),
                        "motion": str(sc.get("motion", "zoom_in")).lower(),
                        "vo_wav": vo_wav,
                        "duration": round(max(1.2, min(25.0, scene_dur)), 3),
                    }
                )

            cursor = 0.0
            for idx, sc in enumerate(prepared):
                sc["start_time"] = cursor
                sc["end_time"] = cursor + sc["duration"]
                cursor = sc["end_time"] - (transition_sec if idx < len(prepared) - 1 else 0.0)
            total_dur = max(1.2, prepared[-1]["end_time"])

            # Build audio track (voiceover + auto-ducked beat or silence)
            beat_wav: Optional[Path] = None
            if bg_music_path:
                try:
                    src_bg = settings.resolve_workspace_path(bg_music_path)
                except ValueError as exc:
                    return {"ok": False, "error": str(exc)}
                beat_wav = tmp_dir / "custom_bg.wav"
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-stream_loop", "-1", "-i", str(src_bg),
                        "-t", f"{total_dur:.3f}", "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le",
                        str(beat_wav),
                    ],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
            elif bg_music_style and bg_music_style.lower() != "none":
                beat_wav = tmp_dir / "bg_beat.wav"
                await asyncio.to_thread(synthesize_beat_wav, beat_wav, bg_music_style, total_dur + 0.5)

            vo_tracks = [(i, sc) for i, sc in enumerate(prepared) if sc["vo_wav"] is not None]
            master_audio = tmp_dir / "master_audio.m4a"
            if vo_tracks:
                vo_master = tmp_dir / "vo_master.wav"
                inputs: List[str] = []
                filters: List[str] = []
                labels: List[str] = []
                for k, (_i, sc) in enumerate(vo_tracks):
                    inputs.extend(["-i", str(sc["vo_wav"])])
                    delay_ms = int(round(sc["start_time"] * 1000))
                    filters.append(f"[{k}:a]adelay={delay_ms}|{delay_ms},volume=1.3[v{k}]")
                    labels.append(f"[v{k}]")
                filters.append(f"{''.join(labels)}amix=inputs={len(vo_tracks)}:duration=longest:normalize=0[vo_all]")
                subprocess.run(
                    [
                        "ffmpeg", "-y", *inputs,
                        "-filter_complex", ";".join(filters),
                        "-map", "[vo_all]", "-t", f"{total_dur:.3f}",
                        "-ar", "44100", "-ac", "2", str(vo_master),
                    ],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                if beat_wav:
                    subprocess.run(
                        [
                            "ffmpeg", "-y", "-i", str(vo_master), "-i", str(beat_wav),
                            "-filter_complex",
                            "[0:a]asplit=2[vo_main][vo_sc];"
                            "[1:a]volume=0.22[bg_low];"
                            "[bg_low][vo_sc]sidechaincompress=threshold=0.03:ratio=6:attack=12:release=220[bg_duck];"
                            "[vo_main][bg_duck]amix=inputs=2:duration=first:normalize=0,loudnorm=I=-15:TP=-1.5:LRA=9[out]",
                            "-map", "[out]", "-c:a", "aac", "-b:a", "192k", "-ar", "44100",
                            "-t", f"{total_dur:.3f}", str(master_audio),
                        ],
                        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    )
                else:
                    subprocess.run(
                        [
                            "ffmpeg", "-y", "-i", str(vo_master),
                            "-af", "loudnorm=I=-15:TP=-1.5:LRA=9",
                            "-c:a", "aac", "-b:a", "192k", "-ar", "44100",
                            "-t", f"{total_dur:.3f}", str(master_audio),
                        ],
                        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    )
            elif beat_wav:
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-i", str(beat_wav),
                        "-af", "volume=0.65,loudnorm=I=-15:TP=-1.5:LRA=9",
                        "-c:a", "aac", "-b:a", "192k", "-ar", "44100",
                        "-t", f"{total_dur:.3f}", str(master_audio),
                    ],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
            else:
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
                        "-t", f"{total_dur:.3f}", "-c:a", "aac", "-b:a", "128k", str(master_audio),
                    ],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )

            # Write companion synced SRT
            def _fmt_srt(sec: float) -> str:
                ms = int(round(max(0.0, sec) * 1000))
                h, rem = divmod(ms, 3_600_000)
                m, rem = divmod(rem, 60_000)
                s, msec = divmod(rem, 1000)
                return f"{h:02d}:{m:02d}:{s:02d},{msec:03d}"

            srt_blocks = [
                f"{i + 1}\n{_fmt_srt(sc['start_time'])} --> {_fmt_srt(sc['end_time'])}\n{sc['caption'] or sc['meme_top']}\n"
                for i, sc in enumerate(prepared)
            ]
            out_srt.write_text("\n".join(srt_blocks), encoding="utf-8")

            # Stream animated frames into FFmpeg
            def _render_frames_sync() -> None:
                hi_w, hi_h = int(width * 1.16), int(height * 1.16)
                canvases = [
                    _load_cover_canvas(sc["image_path"], hi_w, hi_h, idx)
                    for idx, sc in enumerate(prepared)
                ]
                scale_unit = min(width, height) / 720.0
                fonts = {
                    "header": _load_font(max(20, int(30 * scale_unit))),
                    "stamp": _load_font(max(18, int(24 * scale_unit))),
                    "caption": _load_font(max(24, int(38 * scale_unit))),
                    "micro": _load_font(max(13, int(15 * scale_unit)), mono=True),
                }
                rng = random.Random(77)
                confetti = [
                    (
                        rng.uniform(0, width),
                        rng.uniform(0, height),
                        rng.uniform(160, 320),
                        rng.choice([(250, 204, 21), (56, 189, 248), (244, 63, 94), (52, 211, 153)]),
                        rng.randint(8, 14),
                    )
                    for _ in range(30)
                ]

                def _draw_one(idx: int, sc: Dict[str, Any], lt: float, gt: float) -> Image.Image:
                    p = max(0.0, min(1.0, lt / max(0.01, sc["duration"])))
                    zoom = 1.0 + 0.08 * p
                    dx, dy = 0.0, 0.0
                    mot = sc["motion"]
                    if mot == "panic_zoom":
                        zoom = 1.0 + 0.12 * p
                        dx = math.sin(lt * 24.0) * 8.0
                    elif mot == "pan":
                        dx = -16.0 + 32.0 * p
                    elif mot == "confetti":
                        zoom = 1.10 - 0.08 * p

                    base = canvases[idx]
                    cw = min(hi_w, max(width, int(round(width / zoom * (hi_w / width)))))
                    ch = min(hi_h, max(height, int(round(height / zoom * (hi_h / height)))))
                    x0 = int(max(0, min(hi_w - cw, hi_w / 2.0 + dx - cw / 2.0)))
                    y0 = int(max(0, min(hi_h - ch, hi_h / 2.0 + dy - ch / 2.0)))
                    frame = base.crop((x0, y0, x0 + cw, y0 + ch)).resize((width, height), Image.Resampling.BILINEAR)

                    ov = Image.new("RGBA", (width, height), (0, 0, 0, 0))
                    od = ImageDraw.Draw(ov)

                    if mot == "confetti":
                        for xc, yc, spd, col, sz in confetti:
                            od.rectangle(
                                [(xc + math.sin(lt * 4 + xc) * 18) % width, (yc + lt * spd) % height,
                                 (xc + math.sin(lt * 4 + xc) * 18) % width + sz, (yc + lt * spd) % height + sz * 0.6],
                                fill=(*col, 220),
                            )

                    # Top Meme Header Card
                    hdr_h = int(112 * scale_unit)
                    od.rounded_rectangle(
                        [20, 24, width - 20, 24 + hdr_h],
                        radius=18,
                        fill=(18, 21, 28, 232),
                        outline=(245, 158, 11, 235),
                        width=3,
                    )
                    sub = sc["meme_sub"][:48]
                    sb = od.textbbox((0, 0), sub, font=fonts["micro"])
                    sw = sb[2] - sb[0]
                    od.rounded_rectangle(
                        [width // 2 - sw // 2 - 12, 34, width // 2 + sw // 2 + 12, 34 + (sb[3] - sb[1]) + 10],
                        radius=8,
                        fill=(245, 158, 11, 245),
                    )
                    od.text((width // 2 - sw // 2, 38), sub, font=fonts["micro"], fill=(15, 17, 22))

                    top_t = sc["meme_top"][:40]
                    tb = od.textbbox((0, 0), top_t, font=fonts["header"])
                    tw = tb[2] - tb[0]
                    od.text(
                        (width // 2 - tw // 2, 24 + hdr_h // 2),
                        top_t,
                        font=fonts["header"],
                        fill=(255, 255, 255),
                        stroke_width=3,
                        stroke_fill=(10, 12, 16),
                    )

                    # Optional Reaction Stamp
                    if sc["stamp"]:
                        st = sc["stamp"][:34]
                        stb = od.textbbox((0, 0), st, font=fonts["stamp"])
                        stw, sth = stb[2] - stb[0], stb[3] - stb[1]
                        sy = 24 + hdr_h + 12
                        od.rounded_rectangle(
                            [width // 2 - stw // 2 - 18, sy, width // 2 + stw // 2 + 18, sy + sth + 16],
                            radius=12,
                            fill=(239, 68, 68, 236),
                            outline=(255, 255, 255, 230),
                            width=2,
                        )
                        od.text((width // 2 - stw // 2, sy + 7), st, font=fonts["stamp"], fill=(255, 255, 255))

                    # Trendy Word-Pop Active-Word Captions
                    words = sc["words"]
                    if words:
                        w_idx = min(len(words) - 1, int(p * len(words)))
                        page = w_idx // 5
                        chunk = words[page * 5 : (page + 1) * 5]
                        _draw_word_pop_overlay(
                            od, chunk, w_idx - page * 5, width, int(height * 0.78), fonts["caption"]
                        )

                    # Animated progress bar
                    prog_w = int(width * min(1.0, gt / max(0.01, total_dur)))
                    od.rectangle([0, height - 10, width, height], fill=(30, 35, 45, 220))
                    od.rectangle([0, height - 10, prog_w, height], fill=(245, 158, 11, 255))

                    return Image.alpha_composite(frame.convert("RGBA"), ov).convert("RGB")

                total_frames = int(math.ceil(total_dur * use_fps))
                with subprocess.Popen(
                    [
                        "ffmpeg", "-y",
                        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
                        "-s", f"{width}x{height}", "-r", str(use_fps), "-i", "-",
                        "-i", str(master_audio),
                        "-c:v", "libx264", "-preset", "fast", "-crf", "22", "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-b:a", "192k", "-ar", "44100",
                        "-movflags", "+faststart", "-shortest",
                        str(out_mp4),
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                ) as proc:
                    assert proc.stdin is not None
                    for f_idx in range(total_frames):
                        gt = f_idx / use_fps
                        act = [(i, sc) for i, sc in enumerate(prepared) if sc["start_time"] <= gt <= sc["end_time"]]
                        if not act:
                            im = _draw_one(len(prepared) - 1, prepared[-1], prepared[-1]["duration"], gt)
                        elif len(act) == 1:
                            i, sc = act[0]
                            im = _draw_one(i, sc, gt - sc["start_time"], gt)
                        else:
                            (i1, sc1), (i2, sc2) = act[0], act[-1]
                            im1 = _draw_one(i1, sc1, gt - sc1["start_time"], gt)
                            im2 = _draw_one(i2, sc2, gt - sc2["start_time"], gt)
                            alpha = max(0.0, min(1.0, (gt - sc2["start_time"]) / max(0.01, transition_sec)))
                            im = Image.blend(im1, im2, alpha)
                        proc.stdin.write(im.tobytes())
                    proc.stdin.close()
                    err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
                    if proc.wait() != 0:
                        raise RuntimeError(f"FFmpeg reel render failed: {err[-600:]}")

            await asyncio.to_thread(_render_frames_sync)

        rel_mp4 = _rel(out_mp4)
        rel_srt = _rel(out_srt)
        return {
            "ok": True,
            "output_path": rel_mp4,
            "output_url": f"/api/files/raw?path={rel_mp4}",
            "srt_path": rel_srt,
            "media_type": "video",
            "preset": preset,
            "resolution": f"{width}x{height}",
            "duration_seconds": round(total_dur, 2),
            "scene_count": len(prepared),
            "size_kb": round(out_mp4.stat().st_size / 1024, 1),
            "summary": f"Rendered {round(total_dur, 1)}s animated Reel ({width}x{height}, {len(prepared)} scenes) at {rel_mp4}.",
        }

    async def burn_word_pop_captions(
        input_path: str,
        text: str,
        output_path: str = "media/word_pop_captioned.mp4",
        highlight_color: str = "#facc15",
    ) -> Dict[str, Any]:
        """Burn trendy Hormozi-style active-word pill captions onto an existing video."""
        if not shutil.which("ffmpeg"):
            return {"ok": False, "error": "FFmpeg is not installed on this system."}
        src = settings.resolve_workspace_path(input_path)
        if not src.exists() or not src.is_file():
            return {"ok": False, "error": f"Input video not found: {input_path}"}
        words = (text or "").strip().split()
        if not words:
            return {"ok": False, "error": "Caption text cannot be empty."}

        out = settings.resolve_write_path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        pill_rgb = _parse_hex_rgb(highlight_color)

        # Probe video dimensions & duration
        import json as _json

        probe_raw = subprocess.check_output(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=width,height:format=duration",
                "-of", "json", str(src),
            ],
            text=True,
            timeout=15,
        )
        pdata = _json.loads(probe_raw)
        stream = (pdata.get("streams") or [{}])[0]
        w = int(stream.get("width") or 720)
        h = int(stream.get("height") or 1280)
        dur = max(0.5, float((pdata.get("format") or {}).get("duration") or 5.0))
        ov_fps = 12

        def _burn_sync() -> None:
            font = _load_font(max(24, int(min(w, h) * 0.055)))
            total_frames = int(math.ceil(dur * ov_fps))
            with subprocess.Popen(
                [
                    "ffmpeg", "-y",
                    "-i", str(src),
                    "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgba",
                    "-s", f"{w}x{h}", "-r", str(ov_fps), "-i", "-",
                    "-filter_complex", "[0:v][1:v]overlay=0:0:shortest=1[v]",
                    "-map", "[v]", "-map", "0:a?",
                    "-c:v", "libx264", "-preset", "fast", "-crf", "21", "-pix_fmt", "yuv420p",
                    "-c:a", "copy", "-movflags", "+faststart",
                    str(out),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            ) as proc:
                assert proc.stdin is not None
                for f_idx in range(total_frames):
                    p = min(0.999, (f_idx / ov_fps) / dur)
                    w_idx = min(len(words) - 1, int(p * len(words)))
                    page = w_idx // 5
                    chunk = words[page * 5 : (page + 1) * 5]
                    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
                    od = ImageDraw.Draw(ov)
                    _draw_word_pop_overlay(od, chunk, w_idx - page * 5, w, int(h * 0.80), font, pill_rgb=pill_rgb)
                    proc.stdin.write(ov.tobytes())
                proc.stdin.close()
                err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
                if proc.wait() != 0:
                    raise RuntimeError(f"Word-pop caption burn failed: {err[-500:]}")

        await asyncio.to_thread(_burn_sync)
        rel = _rel(out)
        return {
            "ok": True,
            "output_path": rel,
            "output_url": f"/api/files/raw?path={rel}",
            "media_type": "video",
            "duration_seconds": round(dur, 2),
            "summary": f"Burned trendy word-pop captions onto {rel}.",
        }

    registry.register(
        name="generate_bg_beat",
        description="Synthesize a royalty-free background beat (kuthu, lofi, tech, trap) in stereo WAV.",
        category="media",
        permission="WRITE",
        parameters={
            "type": "object",
            "properties": {
                "style": {"type": "string", "enum": ["kuthu", "lofi", "tech", "trap"], "default": "kuthu"},
                "duration_seconds": {"type": "number", "default": 20.0},
                "bpm": {"type": "integer"},
                "output_path": {"type": "string", "default": "media/bg_beat.wav"},
            },
        },
        handler=generate_bg_beat,
    )

    registry.register(
        name="render_meme_reel",
        description="Render a multi-scene animated Reels/Shorts video with Tamil/English meme templates, bouncing word-pop captions, voiceover, and auto-ducked background beat.",
        category="media",
        permission="WRITE",
        parameters={
            "type": "object",
            "properties": {
                "scenes": {"type": "array", "items": {"type": "object"}},
                "output_path": {"type": "string", "default": "media/meme_reel.mp4"},
                "preset": {"type": "string", "enum": list(EXPORT_PRESETS.keys()), "default": "instagram_reels"},
                "bg_music_style": {"type": "string", "enum": ["kuthu", "lofi", "tech", "trap", "none"], "default": "kuthu"},
                "bg_music_path": {"type": "string"},
                "narrate": {"type": "boolean", "default": True},
                "fps": {"type": "integer", "default": 24},
            },
            "required": ["scenes"],
        },
        handler=render_meme_reel,
    )

    registry.register(
        name="burn_word_pop_captions",
        description="Burn trendy active-word pill captions (Hormozi/Reels style) onto any workspace video.",
        category="media",
        permission="WRITE",
        parameters={
            "type": "object",
            "properties": {
                "input_path": {"type": "string"},
                "text": {"type": "string"},
                "output_path": {"type": "string", "default": "media/word_pop_captioned.mp4"},
                "highlight_color": {"type": "string", "default": "#facc15"},
            },
            "required": ["input_path", "text"],
        },
        handler=burn_word_pop_captions,
    )
