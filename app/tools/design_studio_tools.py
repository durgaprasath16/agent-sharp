"""Canva-style Graphic Design & Disney-Principles Motion Graphics tools for AGENT #.

Auto-discovered by ToolRegistry.discover_and_register() via register_tools().
Provides:
- create_brand_kit: Brand Identity Kit JSON + 1600x1000 visual Brand Style Guide Board PNG with WCAG contrast specs
- design_canva_poster: Publication-grade posters, thumbnails, stories, banners & covers across 6 art-directed templates
- design_carousel_deck: Cohesive multi-slide Instagram/LinkedIn carousels + visual overview preview sheet
- render_motion_graphic: Disney-principles animated motion graphics MP4 (ease-out overshoot, squash & stretch, stagger, SFX)
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import shutil
import struct
import subprocess
import tempfile
import textwrap
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from app.config import Settings
from app.tools.registry import ToolRegistry


DESIGN_FORMATS: Dict[str, Dict[str, Any]] = {
    "instagram_post": {"label": "Instagram Post (1:1)", "width": 1080, "height": 1080},
    "instagram_portrait": {"label": "Instagram Feed (4:5)", "width": 1080, "height": 1350},
    "instagram_story": {"label": "Instagram Story / Reel Cover (9:16)", "width": 1080, "height": 1920},
    "youtube_thumbnail": {"label": "YouTube Thumbnail (16:9)", "width": 1280, "height": 720},
    "linkedin_banner": {"label": "LinkedIn / Social Banner", "width": 1200, "height": 628},
    "twitter_card": {"label": "X / Twitter Wide Card (16:9)", "width": 1600, "height": 900},
    "poster_a4": {"label": "Print / Event Poster (A4 Ratio)", "width": 1240, "height": 1754},
    "reel_cover": {"label": "Reel / Shorts Cover (9:16)", "width": 1080, "height": 1920},
}

BRAND_PALETTES: Dict[str, Dict[str, str]] = {
    "editorial_noir": {
        "label": "Editorial Noir & Gold",
        "bg": "#0F1117",
        "surface": "#191D28",
        "primary": "#F4A236",
        "accent": "#38BDF8",
        "text": "#F8FAFC",
        "muted": "#94A3B8",
    },
    "warm_terracotta": {
        "label": "Warm Editorial Terracotta",
        "bg": "#FAF5EE",
        "surface": "#EFE5D8",
        "primary": "#C8553D",
        "accent": "#2B4C59",
        "text": "#1D1B1A",
        "muted": "#5C5552",
    },
    "tamil_cinema_gold": {
        "label": "Tamil Cinema Mass Gold",
        "bg": "#140A0E",
        "surface": "#261118",
        "primary": "#FFD000",
        "accent": "#FF2E54",
        "text": "#FFFDF5",
        "muted": "#E5B8B8",
    },
    "minimal_swiss": {
        "label": "Minimal Swiss Ivory",
        "bg": "#F7F7F5",
        "surface": "#EAEAE5",
        "primary": "#E12D1C",
        "accent": "#111827",
        "text": "#111111",
        "muted": "#525252",
    },
    "cyber_electric": {
        "label": "Cyber Studio Cyan",
        "bg": "#070B14",
        "surface": "#10182B",
        "primary": "#00E5FF",
        "accent": "#FF4D8D",
        "text": "#F1F5F9",
        "muted": "#94A3B8",
    },
    "emerald_studio": {
        "label": "Modern Emerald Craft",
        "bg": "#0B1614",
        "surface": "#132622",
        "primary": "#22E58A",
        "accent": "#F59E0B",
        "text": "#F0FDF4",
        "muted": "#9CAFA8",
    },
}

DESIGN_TEMPLATES: Dict[str, str] = {
    "editorial_bold": "Swiss grid layout with oversized display headline, diagonal accent block, pill badge & CTA",
    "minimal_luxury": "Gallery-grade hairline frame, balanced negative space, refined centered typography",
    "tamil_cinema_mass": "Dramatic sunburst rays, golden stroked headline, crimson slash accent & reaction stamp",
    "saas_modern": "Soft radial mesh glow, floating glass container card, crisp product tag & action button",
    "magazine_cover": "Bold top masthead, full-bleed artwork scrim, coverline hierarchy & issue tag",
    "cyber_neon": "Deep midnight canvas, concentric neon rings, precision HUD corner brackets & electric highlight",
}

MOTION_PRESETS: Dict[str, str] = {
    "kinetic_title": "Overshoot ease-out display title with staggered subhead, sweeping accent rule & ambient parallax",
    "logo_reveal": "Anticipation shrink -> squash-and-stretch badge pop -> expanding radiant rings -> tagline glide",
    "promo_card": "Bouncing announcement card with shimmer highlight sweep, kinetic badge & pulsing CTA pill",
    "lower_third": "Broadcast-grade creator lower-third ribbon sliding in smoothly with ease-out settle",
}


# ---------- Typography, Color Theory & Easing Utilities ----------

def _hex_to_rgb(hex_color: str, fallback: Tuple[int, int, int] = (20, 20, 24)) -> Tuple[int, int, int]:
    raw = (hex_color or "").strip().lstrip("#")
    if len(raw) == 3:
        raw = "".join(c * 2 for c in raw)
    if len(raw) != 6:
        return fallback
    try:
        return (int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16))
    except ValueError:
        return fallback


def _relative_luminance(rgb: Tuple[int, int, int]) -> float:
    def _ch(c: int) -> float:
        s = c / 255.0
        return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4

    return 0.2126 * _ch(rgb[0]) + 0.7152 * _ch(rgb[1]) + 0.0722 * _ch(rgb[2])


def _wcag_contrast_ratio(hex_a: str, hex_b: str) -> float:
    la = _relative_luminance(_hex_to_rgb(hex_a))
    lb = _relative_luminance(_hex_to_rgb(hex_b))
    hi, lo = max(la, lb), min(la, lb)
    return round((hi + 0.05) / (lo + 0.05), 2)


def _contrast_ink(bg_rgb: Tuple[int, int, int]) -> Tuple[int, int, int]:
    return (16, 18, 24) if _relative_luminance(bg_rgb) > 0.42 else (250, 250, 252)


def _load_font(size: int, bold: bool = True, serif: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates: List[str] = []
    if serif:
        candidates += [
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
        ]
    if bold:
        candidates += [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        ]
    else:
        candidates += [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
        ]
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=max(10, int(size)))
            except OSError:
                continue
    return ImageFont.load_default()


def _fit_cover(img: Image.Image, tw: int, th: int) -> Image.Image:
    iw, ih = img.size
    scale = max(tw / max(1, iw), th / max(1, ih))
    nw, nh = int(round(iw * scale)), int(round(ih * scale))
    resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
    x0 = (nw - tw) // 2
    y0 = (nh - th) // 2
    return resized.crop((x0, y0, x0 + tw, y0 + th))


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: Any, max_width: int, max_lines: int = 4) -> List[str]:
    words = text.strip().split()
    if not words:
        return []
    lines: List[str] = []
    current = words[0]
    for w in words[1:]:
        candidate = f"{current} {w}"
        bb = draw.textbbox((0, 0), candidate, font=font)
        if (bb[2] - bb[0]) <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = w
            if len(lines) >= max_lines - 1:
                break
    remaining_idx = sum(len(l.split()) for l in lines)
    tail = " ".join(words[remaining_idx:])
    if tail and len(lines) < max_lines:
        lines.append(tail)
    return lines[:max_lines]


def _resolve_palette(palette_name: str, custom_colors: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    base = dict(BRAND_PALETTES.get(palette_name, BRAND_PALETTES["editorial_noir"]))
    if isinstance(custom_colors, dict):
        for k in ("bg", "surface", "primary", "accent", "text", "muted"):
            v = custom_colors.get(k)
            if isinstance(v, str) and v.strip().startswith("#"):
                base[k] = v.strip()
    return base


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", text.strip().lower()).strip("_")
    return slug[:44] or "design"


# Disney-principles easing functions
def _ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def _ease_out_back(t: float, s: float = 1.65) -> float:
    t = max(0.0, min(1.0, t))
    u = t - 1.0
    return 1.0 + (s + 1.0) * (u ** 3) + s * (u ** 2)


def _ease_in_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 4 * t * t * t if t < 0.5 else 1 - ((-2 * t + 2) ** 3) / 2


# ---------- Core Graphic Canvas Renderer ----------

def _render_canva_graphic(
    width: int,
    height: int,
    template: str,
    palette: Dict[str, str],
    headline: str,
    subheadline: str = "",
    badge: str = "",
    cta_text: str = "",
    footer_text: str = "",
    background_image: Optional[Path] = None,
) -> Image.Image:
    bg_rgb = _hex_to_rgb(palette["bg"])
    surf_rgb = _hex_to_rgb(palette["surface"])
    pri_rgb = _hex_to_rgb(palette["primary"])
    acc_rgb = _hex_to_rgb(palette["accent"])
    txt_rgb = _hex_to_rgb(palette["text"])
    mut_rgb = _hex_to_rgb(palette["muted"])

    canvas = Image.new("RGBA", (width, height), (*bg_rgb, 255))
    draw = ImageDraw.Draw(canvas, "RGBA")

    # 1. Optional Full-Bleed Hero Artwork Blend + Editorial Gradient Scrim
    if background_image and background_image.exists() and background_image.is_file():
        hero = _fit_cover(Image.open(background_image).convert("RGB"), width, height).convert("RGBA")
        canvas.alpha_composite(hero)
        scrim = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        sd = ImageDraw.Draw(scrim, "RGBA")
        for y in range(height):
            u = y / max(1, height - 1)
            alpha = int(125 + 105 * (u ** 1.25)) if template != "magazine_cover" else int(145 * (1 - u) + 185 * (u ** 1.7))
            sd.line([(0, y), (width, y)], fill=(*bg_rgb, min(225, alpha)))
        canvas.alpha_composite(scrim)
        draw = ImageDraw.Draw(canvas, "RGBA")
    else:
        # Subtle art-directed tonal background gradient (never flat/lifeless)
        for y in range(height):
            u = y / max(1, height - 1)
            r = int(bg_rgb[0] * (1 - u * 0.35) + surf_rgb[0] * (u * 0.35))
            g = int(bg_rgb[1] * (1 - u * 0.35) + surf_rgb[1] * (u * 0.35))
            b = int(bg_rgb[2] * (1 - u * 0.35) + surf_rgb[2] * (u * 0.35))
            draw.line([(0, y), (width, y)], fill=(r, g, b, 255))

    pad = int(min(width, height) * 0.08)
    serif_mode = template in ("minimal_luxury", "magazine_cover")

    # 2. Template-Specific Visual Composition & Geometric Craft
    if template == "editorial_bold":
        # Swiss diagonal accent ribbon & subtle geometric block
        draw.polygon(
            [(int(width * 0.66), 0), (width, 0), (width, int(height * 0.42)), (int(width * 0.80), int(height * 0.42))],
            fill=(*pri_rgb, 210),
        )
        draw.ellipse(
            (int(width * 0.70), int(height * 0.62), int(width * 1.15), int(height * 1.07)),
            fill=(*acc_rgb, 42),
            outline=(*acc_rgb, 110),
            width=4,
        )
        draw.rectangle((pad, pad, pad + 10, height - pad), fill=(*pri_rgb, 230))
        content_x = pad + 42
        content_w = width - content_x - pad
    elif template == "minimal_luxury":
        # Gallery hairline frame & subtle corner ticks
        m = int(pad * 0.65)
        draw.rectangle((m, m, width - m, height - m), outline=(*pri_rgb, 140), width=3)
        draw.rectangle((m + 14, m + 14, width - m - 14, height - m - 14), outline=(*txt_rgb, 45), width=1)
        content_x = pad + 24
        content_w = width - 2 * content_x
    elif template == "tamil_cinema_mass":
        # Sunburst rays + dramatic diagonal crimson/gold slashes
        cx, cy = width // 2, int(height * 0.44)
        max_r = int(math.hypot(width, height))
        for i in range(18):
            a0 = (i / 18.0) * 2 * math.pi
            a1 = a0 + (math.pi / 18.0) * 0.45
            draw.polygon(
                [
                    (cx, cy),
                    (cx + int(math.cos(a0) * max_r), cy + int(math.sin(a0) * max_r)),
                    (cx + int(math.cos(a1) * max_r), cy + int(math.sin(a1) * max_r)),
                ],
                fill=(*pri_rgb, 26),
            )
        draw.polygon(
            [(0, int(height * 0.78)), (width, int(height * 0.68)), (width, int(height * 0.75)), (0, int(height * 0.85))],
            fill=(*acc_rgb, 180),
        )
        content_x = pad
        content_w = width - 2 * pad
    elif template == "saas_modern":
        # Soft radial glow + clean elevated bento card
        glow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow, "RGBA")
        gd.ellipse(
            (int(width * 0.45), -int(height * 0.15), int(width * 1.15), int(height * 0.55)),
            fill=(*pri_rgb, 95),
        )
        gd.ellipse(
            (-int(width * 0.2), int(height * 0.55), int(width * 0.5), int(height * 1.15)),
            fill=(*acc_rgb, 70),
        )
        glow = glow.filter(ImageFilter.GaussianBlur(radius=max(24, int(min(width, height) * 0.08))))
        canvas.alpha_composite(glow)
        draw = ImageDraw.Draw(canvas, "RGBA")
        card_box = (pad, pad, width - pad, height - pad)
        draw.rounded_rectangle(card_box, radius=32, fill=(*surf_rgb, 210), outline=(*txt_rgb, 36), width=2)
        content_x = pad + int(pad * 0.65)
        content_w = width - 2 * content_x
    elif template == "magazine_cover":
        # Editorial masthead banner at top + bottom coverline zone
        bar_h = int(height * 0.13)
        draw.rectangle((0, 0, width, bar_h), fill=(*pri_rgb, 235))
        mh_font = _load_font(int(bar_h * 0.54), bold=True, serif=True)
        mast = (badge or "AGENT # STUDIO").upper()
        mbb = draw.textbbox((0, 0), mast, font=mh_font)
        draw.text(
            ((width - (mbb[2] - mbb[0])) // 2, (bar_h - (mbb[3] - mbb[1])) // 2 - 4),
            mast,
            font=mh_font,
            fill=(*_contrast_ink(pri_rgb), 255),
        )
        content_x = pad
        content_w = width - 2 * pad
    else:  # cyber_neon
        # Precision corner HUD brackets & glowing concentric rings
        cx, cy = int(width * 0.78), int(height * 0.30)
        for rad, alp in ((120, 120), (210, 75), (310, 40)):
            draw.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), outline=(*pri_rgb, alp), width=3)
        b_len = int(min(width, height) * 0.06)
        m = int(pad * 0.6)
        for (x0, y0, sx, sy) in (
            (m, m, 1, 1),
            (width - m, m, -1, 1),
            (m, height - m, 1, -1),
            (width - m, height - m, -1, -1),
        ):
            draw.line([(x0, y0), (x0 + sx * b_len, y0)], fill=(*pri_rgb, 220), width=5)
            draw.line([(x0, y0), (x0, y0 + sy * b_len)], fill=(*pri_rgb, 220), width=5)
        content_x = pad + 12
        content_w = width - 2 * content_x

    # 3. Typography Hierarchy (Eyebrow Badge -> Display Headline -> Subheadline -> CTA Pill -> Footer)
    scale_base = min(width, height)
    badge_font = _load_font(int(scale_base * 0.028), bold=True)
    head_font = _load_font(int(scale_base * (0.088 if width >= height else 0.082)), bold=True, serif=serif_mode)
    sub_font = _load_font(int(scale_base * 0.036), bold=False)
    cta_font = _load_font(int(scale_base * 0.034), bold=True)
    foot_font = _load_font(int(scale_base * 0.024), bold=False)

    centered = template in ("minimal_luxury", "tamil_cinema_mass")
    cursor_y = int(height * (0.20 if template != "magazine_cover" else 0.42))

    # Eyebrow Pill Badge (skip on magazine_cover since badge is masthead)
    if badge and template != "magazine_cover":
        b_txt = badge.strip().upper()
        bbb = draw.textbbox((0, 0), b_txt, font=badge_font)
        bw, bh = bbb[2] - bbb[0], bbb[3] - bbb[1]
        px, py = 22, 11
        bx = (width - (bw + 2 * px)) // 2 if centered else content_x
        draw.rounded_rectangle(
            (bx, cursor_y, bx + bw + 2 * px, cursor_y + bh + 2 * py),
            radius=99,
            fill=(*pri_rgb, 240),
        )
        draw.text((bx + px, cursor_y + py - 2), b_txt, font=badge_font, fill=(*_contrast_ink(pri_rgb), 255))
        cursor_y += bh + 2 * py + int(scale_base * 0.04)

    # Display Headline (3:1 scale hierarchy, wrapped cleanly inside safe zone)
    head_lines = _wrap_text(draw, headline.strip(), head_font, content_w, max_lines=4)
    line_step = int(scale_base * 0.105)
    for line in head_lines:
        lbb = draw.textbbox((0, 0), line, font=head_font)
        lw = lbb[2] - lbb[0]
        lx = (width - lw) // 2 if centered else content_x
        if template == "tamil_cinema_mass":
            draw.text(
                (lx, cursor_y),
                line,
                font=head_font,
                fill=(*pri_rgb, 255),
                stroke_width=6,
                stroke_fill=(12, 8, 10, 255),
            )
        else:
            # Subtle optical shadow for editorial depth
            draw.text((lx + 3, cursor_y + 4), line, font=head_font, fill=(0, 0, 0, 110))
            draw.text((lx, cursor_y), line, font=head_font, fill=(*txt_rgb, 255))
        cursor_y += line_step

    # Accent hairline divider
    cursor_y += int(scale_base * 0.015)
    bar_w = int(content_w * 0.22)
    bar_x = (width - bar_w) // 2 if centered else content_x
    draw.rounded_rectangle((bar_x, cursor_y, bar_x + bar_w, cursor_y + 7), radius=4, fill=(*acc_rgb, 235))
    cursor_y += int(scale_base * 0.04)

    # Subheadline
    if subheadline.strip():
        sub_lines = _wrap_text(draw, subheadline.strip(), sub_font, int(content_w * 0.92), max_lines=3)
        for sline in sub_lines:
            sbb = draw.textbbox((0, 0), sline, font=sub_font)
            sw = sbb[2] - sbb[0]
            sx = (width - sw) // 2 if centered else content_x
            draw.text((sx, cursor_y), sline, font=sub_font, fill=(*mut_rgb, 255))
            cursor_y += int(scale_base * 0.052)

    # CTA Pill Button
    if cta_text.strip():
        cursor_y += int(scale_base * 0.04)
        c_txt = cta_text.strip()
        cbb = draw.textbbox((0, 0), c_txt, font=cta_font)
        cw, ch = cbb[2] - cbb[0], cbb[3] - cbb[1]
        cpx, cpy = 34, 18
        cx0 = (width - (cw + 2 * cpx)) // 2 if centered else content_x
        cy0 = min(cursor_y, height - pad - ch - 2 * cpy - 46)
        draw.rounded_rectangle(
            (cx0, cy0, cx0 + cw + 2 * cpx, cy0 + ch + 2 * cpy),
            radius=18,
            fill=(*pri_rgb, 250),
        )
        draw.text((cx0 + cpx, cy0 + cpy - 2), c_txt, font=cta_font, fill=(*_contrast_ink(pri_rgb), 255))

    # Footer / Brand Handle
    if footer_text.strip():
        f_txt = footer_text.strip()
        fbb = draw.textbbox((0, 0), f_txt, font=foot_font)
        fw, fh = fbb[2] - fbb[0], fbb[3] - fbb[1]
        fx = (width - fw) // 2 if centered else content_x
        fy = height - pad - fh - (10 if template != "saas_modern" else 22)
        draw.text((fx, fy), f_txt, font=foot_font, fill=(*mut_rgb, 220))

    return canvas.convert("RGB")


# ---------- Synthesized Tactile Motion SFX (Whoosh + Chime) ----------

def _synth_motion_audio(duration_s: float, out_wav: Path) -> Path:
    sr = 44100
    n = max(1, int(sr * duration_s))
    buf = bytearray()
    for i in range(n):
        t = i / sr
        val = 0.0
        # Soft entry whoosh (0.05s - 0.48s)
        if 0.05 <= t <= 0.48:
            u = (t - 0.05) / 0.43
            env = math.sin(math.pi * u) ** 1.4
            val += math.sin(2 * math.pi * (160 + 520 * u) * t) * env * 0.22
        # Warm harmonic arrival chime at t = 0.42s
        if t >= 0.42:
            dt = t - 0.42
            env = math.exp(-dt * 4.5)
            val += (
                math.sin(2 * math.pi * 523.25 * dt) * 0.24
                + math.sin(2 * math.pi * 783.99 * dt) * 0.16
                + math.sin(2 * math.pi * 1046.50 * dt) * 0.10
            ) * env
        sample = max(-32767, min(32767, int(val * 32767)))
        buf += struct.pack("<hh", sample, sample)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(buf))
    return out_wav


# ---------- Tool Registration ----------

def register_tools(registry: ToolRegistry, settings: Settings) -> None:
    """Auto-discovered by ToolRegistry.discover_and_register()."""

    def _rel(p: Path) -> str:
        return str(p.relative_to(settings.workspace_dir))

    async def create_brand_kit(
        brand_name: str,
        tagline: str = "Design. Animate. Ship.",
        palette: str = "editorial_noir",
        custom_colors: Optional[Dict[str, str]] = None,
        output_dir: str = "media/brand_kits",
    ) -> Dict[str, Any]:
        slug = _slugify(brand_name)
        json_out = settings.resolve_write_path(f"{output_dir}/{slug}_brand_kit.json")
        board_out = settings.resolve_write_path(f"{output_dir}/{slug}_brand_board.png")
        json_out.parent.mkdir(parents=True, exist_ok=True)

        pal = _resolve_palette(palette, custom_colors)
        ratios = {
            "text_on_bg": _wcag_contrast_ratio(pal["text"], pal["bg"]),
            "primary_on_bg": _wcag_contrast_ratio(pal["primary"], pal["bg"]),
            "text_on_surface": _wcag_contrast_ratio(pal["text"], pal["surface"]),
        }

        def _render_board() -> None:
            W, H = 1600, 1000
            bg = _hex_to_rgb(pal["bg"])
            surf = _hex_to_rgb(pal["surface"])
            pri = _hex_to_rgb(pal["primary"])
            acc = _hex_to_rgb(pal["accent"])
            txt = _hex_to_rgb(pal["text"])
            mut = _hex_to_rgb(pal["muted"])

            img = Image.new("RGB", (W, H), bg)
            d = ImageDraw.Draw(img)

            # Top header bar
            d.text((64, 52), "BRAND IDENTITY & VISUAL SYSTEM", font=_load_font(22), fill=pri)
            d.text((64, 86), brand_name.strip()[:36], font=_load_font(62), fill=txt)
            d.text((64, 162), tagline.strip()[:80], font=_load_font(26, bold=False), fill=mut)
            d.line([(64, 214), (W - 64, 214)], fill=surf, width=3)

            # 60-30-10 Color Swatch Row
            d.text((64, 240), "COLOR SYSTEM (60-30-10 RULE + WCAG CONTRAST)", font=_load_font(20), fill=mut)
            swatches = [
                ("60% Canvas", pal["bg"]),
                ("30% Surface", pal["surface"]),
                ("10% Primary", pal["primary"]),
                ("Accent", pal["accent"]),
                ("Primary Ink", pal["text"]),
                ("Muted Ink", pal["muted"]),
            ]
            sw_w = (W - 128 - 5 * 20) // 6
            for idx, (label, hx) in enumerate(swatches):
                x0 = 64 + idx * (sw_w + 20)
                y0 = 282
                rgb = _hex_to_rgb(hx)
                d.rounded_rectangle((x0, y0, x0 + sw_w, y0 + 180), radius=18, fill=rgb, outline=surf, width=2)
                ink = _contrast_ink(rgb)
                d.text((x0 + 16, y0 + 16), hx.upper(), font=_load_font(22), fill=ink)
                d.text((x0 + 16, y0 + 142), label, font=_load_font(17, bold=False), fill=ink)

            # Typography Specimen Card (Left)
            d.rounded_rectangle((64, 500, 960, 930), radius=24, fill=surf)
            d.text((96, 528), "TYPOGRAPHY HIERARCHY", font=_load_font(18), fill=pri)
            d.text((96, 566), "Aa Bb Display Bold", font=_load_font(56), fill=txt)
            d.text((96, 646), "Editorial Subheading — 3:1 Scale Ratio", font=_load_font(30, bold=False), fill=txt)
            d.text(
                (96, 704),
                "Body copy stays spacious with 35% breathing room, clear\noptical margins, and strong readability on mobile & 4K.",
                font=_load_font(22, bold=False),
                fill=mut,
            )
            # Live CTA preview
            d.rounded_rectangle((96, 822, 396, 888), radius=16, fill=pri)
            d.text((136, 840), "PRIMARY ACTION", font=_load_font(22), fill=_contrast_ink(pri))
            d.rounded_rectangle((420, 822, 680, 888), radius=16, outline=acc, width=3)
            d.text((460, 840), "ACCENT TAG", font=_load_font(22), fill=acc)

            # Contrast & Art Direction Spec Card (Right)
            d.rounded_rectangle((992, 500, W - 64, 930), radius=24, fill=surf)
            d.text((1024, 528), "WCAG & MOTION SPECS", font=_load_font(18), fill=acc)
            specs = [
                f"Text / Canvas:  {ratios['text_on_bg']}:1  ({'PASS AA' if ratios['text_on_bg'] >= 4.5 else 'LARGE'})",
                f"Primary / Canvas: {ratios['primary_on_bg']}:1",
                f"Text / Surface: {ratios['text_on_surface']}:1",
                "Grid: 12-Col Swiss + Safe Zones",
                "Motion Curve: Cubic-Bezier Ease-Out",
                "Stagger Rhythm: 80-140ms Overlap",
                "Audio Target: -15 LUFS Auto-Ducked",
            ]
            sy = 580
            for line in specs:
                d.text((1024, sy), line, font=_load_font(21, bold=False), fill=txt)
                sy += 46

            img.save(str(board_out), format="PNG")

        await asyncio.to_thread(_render_board)

        kit_data = {
            "brand_name": brand_name.strip(),
            "tagline": tagline.strip(),
            "palette_id": palette,
            "colors": pal,
            "wcag_contrast": ratios,
            "typography": {
                "display_scale_ratio": "3:1",
                "safe_negative_space": "30-40%",
                "motion_curve": "cubic-bezier(0.22, 1, 0.36, 1)",
            },
            "board_path": _rel(board_out),
            "board_url": f"/api/files/raw?path={_rel(board_out)}",
        }
        json_out.write_text(json.dumps(kit_data, indent=2), encoding="utf-8")

        return {
            "ok": True,
            "kit_path": _rel(json_out),
            "board_path": _rel(board_out),
            "output_path": _rel(board_out),
            "output_url": f"/api/files/raw?path={_rel(board_out)}",
            "media_type": "image",
            "colors": pal,
            "wcag_contrast": ratios,
            "summary": (
                f"Created Brand Identity Kit for '{brand_name.strip()}' at {_rel(board_out)} "
                f"(contrast {ratios['text_on_bg']}:1, palette={palette})."
            ),
        }

    async def design_canva_poster(
        headline: str,
        subheadline: str = "",
        badge: str = "",
        cta_text: str = "",
        footer_text: str = "AGENT # STUDIO",
        format: str = "instagram_post",
        template: str = "editorial_bold",
        palette: str = "editorial_noir",
        custom_colors: Optional[Dict[str, str]] = None,
        background_image_path: Optional[str] = None,
        output_path: str = "media/designs/canva_poster.png",
    ) -> Dict[str, Any]:
        out = settings.resolve_write_path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        fmt_key = format if format in DESIGN_FORMATS else "instagram_post"
        tpl_key = template if template in DESIGN_TEMPLATES else "editorial_bold"
        fmt = DESIGN_FORMATS[fmt_key]
        pal = _resolve_palette(palette, custom_colors)

        bg_img_path: Optional[Path] = None
        if background_image_path and background_image_path.strip():
            resolved = settings.resolve_workspace_path(background_image_path.strip())
            if resolved.exists() and resolved.is_file():
                bg_img_path = resolved

        def _render() -> None:
            img = _render_canva_graphic(
                width=fmt["width"],
                height=fmt["height"],
                template=tpl_key,
                palette=pal,
                headline=headline,
                subheadline=subheadline,
                badge=badge,
                cta_text=cta_text,
                footer_text=footer_text,
                background_image=bg_img_path,
            )
            img.save(str(out), format="PNG")

        await asyncio.to_thread(_render)
        rel = _rel(out)
        return {
            "ok": True,
            "output_path": rel,
            "output_url": f"/api/files/raw?path={rel}",
            "media_type": "image",
            "format": fmt_key,
            "template": tpl_key,
            "palette": palette,
            "resolution": f"{fmt['width']}x{fmt['height']}",
            "size_kb": round(out.stat().st_size / 1024, 1),
            "summary": f"Designed {fmt['label']} graphic ({tpl_key}, {fmt['width']}x{fmt['height']}) at {rel}.",
        }

    async def design_carousel_deck(
        title: str,
        slides: List[Dict[str, str]],
        cta_text: str = "Follow & Save for More",
        footer_text: str = "@agent_sharp",
        format: str = "instagram_portrait",
        template: str = "saas_modern",
        palette: str = "editorial_noir",
        output_dir: str = "media/carousels",
    ) -> Dict[str, Any]:
        if not slides or len(slides) < 1:
            return {"ok": False, "error": "Provide at least 1 slide object with 'headline' and optional 'body'."}

        slug = _slugify(title)
        fmt_key = format if format in ("instagram_post", "instagram_portrait") else "instagram_portrait"
        fmt = DESIGN_FORMATS[fmt_key]
        tpl_key = template if template in DESIGN_TEMPLATES else "saas_modern"
        pal = _resolve_palette(palette)

        # Build complete slide deck: Cover + Content Slides + CTA Slide
        deck_specs: List[Dict[str, str]] = [
            {
                "badge": "SWIPE CAROUSEL ->",
                "headline": title.strip(),
                "subheadline": f"{len(slides)} Pro Insights • Curated Visual Deck",
                "cta": "Swipe ->",
            }
        ]
        for idx, s in enumerate(slides[:8], start=1):
            deck_specs.append(
                {
                    "badge": f"SLIDE {idx:02d} / {len(slides[:8]):02d}",
                    "headline": str(s.get("headline") or s.get("title") or f"Point {idx}").strip(),
                    "subheadline": str(s.get("body") or s.get("subheadline") or "").strip(),
                    "cta": "",
                }
            )
        deck_specs.append(
            {
                "badge": "READY TO APPLY?",
                "headline": cta_text.strip() or "Save This Guide!",
                "subheadline": f"Designed with AGENT # Canva Studio • {footer_text}",
                "cta": "Save & Share",
            }
        )

        # Resolve every output file upfront via resolve_write_path (strict .git guard)
        slide_paths: List[Path] = []
        for idx in range(len(deck_specs)):
            p = settings.resolve_write_path(f"{output_dir}/{slug}_slide_{idx + 1:02d}.png")
            p.parent.mkdir(parents=True, exist_ok=True)
            slide_paths.append(p)
        overview_path = settings.resolve_write_path(f"{output_dir}/{slug}_overview.png")

        def _render_all() -> None:
            rendered_imgs: List[Image.Image] = []
            for idx, (spec, out_p) in enumerate(zip(deck_specs, slide_paths)):
                img = _render_canva_graphic(
                    width=fmt["width"],
                    height=fmt["height"],
                    template=tpl_key,
                    palette=pal,
                    headline=spec["headline"],
                    subheadline=spec["subheadline"],
                    badge=spec["badge"],
                    cta_text=spec["cta"],
                    footer_text=f"{footer_text}  •  {idx + 1}/{len(deck_specs)}",
                )
                img.save(str(out_p), format="PNG")
                rendered_imgs.append(img)

            # Build horizontal strip / 2-row overview sheet
            cols = min(4, len(rendered_imgs))
            rows = math.ceil(len(rendered_imgs) / cols)
            tw = 360
            th = int(tw * fmt["height"] / fmt["width"])
            gap = 18
            sheet = Image.new("RGB", (cols * tw + (cols + 1) * gap, rows * th + (rows + 1) * gap), _hex_to_rgb(pal["bg"]))
            for idx, im in enumerate(rendered_imgs):
                r, c = divmod(idx, cols)
                thumb = im.resize((tw, th), Image.Resampling.LANCZOS)
                sheet.paste(thumb, (gap + c * (tw + gap), gap + r * (th + gap)))
            sheet.save(str(overview_path), format="PNG")

        await asyncio.to_thread(_render_all)
        rel_slides = [_rel(p) for p in slide_paths]
        ov_rel = _rel(overview_path)
        return {
            "ok": True,
            "slide_count": len(rel_slides),
            "slide_paths": rel_slides,
            "slide_urls": [f"/api/files/raw?path={p}" for p in rel_slides],
            "overview_path": ov_rel,
            "output_path": ov_rel,
            "output_url": f"/api/files/raw?path={ov_rel}",
            "media_type": "image",
            "summary": f"Designed {len(rel_slides)}-slide carousel deck '{title.strip()}' + overview at {ov_rel}.",
        }

    async def render_motion_graphic(
        headline: str,
        subheadline: str = "",
        badge: str = "AGENT # STUDIO",
        preset: str = "kinetic_title",
        aspect_ratio: str = "16:9",
        duration_seconds: float = 4.0,
        palette: str = "editorial_noir",
        output_path: str = "media/designs/motion_graphic.mp4",
        fps: int = 24,
        include_sfx: bool = True,
    ) -> Dict[str, Any]:
        if not shutil.which("ffmpeg"):
            return {"ok": False, "error": "FFmpeg is not installed on PATH."}

        out = settings.resolve_write_path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        preset_key = preset if preset in MOTION_PRESETS else "kinetic_title"
        pal = _resolve_palette(palette)
        dur = max(2.0, min(12.0, float(duration_seconds)))
        target_fps = max(12, min(30, int(fps)))

        if aspect_ratio == "9:16":
            W, H = 720, 1280
        elif aspect_ratio == "1:1":
            W, H = 720, 720
        else:
            W, H = 1280, 720

        bg_rgb = _hex_to_rgb(pal["bg"])
        surf_rgb = _hex_to_rgb(pal["surface"])
        pri_rgb = _hex_to_rgb(pal["primary"])
        acc_rgb = _hex_to_rgb(pal["accent"])
        txt_rgb = _hex_to_rgb(pal["text"])
        mut_rgb = _hex_to_rgb(pal["muted"])

        n_frames = max(24, int(round(dur * target_fps)))
        scale_b = min(W, H)
        f_head = _load_font(int(scale_b * 0.095), bold=True)
        f_sub = _load_font(int(scale_b * 0.044), bold=False)
        f_badge = _load_font(int(scale_b * 0.032), bold=True)

        def _render_mp4() -> None:
            sfx_wav: Optional[Path] = None
            if include_sfx:
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                    sfx_wav = Path(tf.name)
                _synth_motion_audio(dur, sfx_wav)

            try:
                cmd = [
                    "ffmpeg", "-y",
                    "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
                    "-s", f"{W}x{H}", "-r", str(target_fps), "-i", "-",
                ]
                if sfx_wav is not None:
                    cmd += ["-i", str(sfx_wav), "-c:a", "aac", "-ar", "48000", "-b:a", "192k", "-shortest"]
                cmd += [
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out),
                ]

                with subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
                    assert proc.stdin is not None
                    for fi in range(n_frames):
                        t = fi / float(target_fps)
                        # Global smooth fade-out on final 0.35s
                        exit_alpha = 1.0 if t < (dur - 0.35) else max(0.0, (dur - t) / 0.35)

                        frame = Image.new("RGBA", (W, H), (*bg_rgb, 255))
                        d = ImageDraw.Draw(frame, "RGBA")

                        # Ambient parallax geometric background motion (Secondary Action)
                        drift = math.sin(t * 1.4) * 28
                        d.ellipse(
                            (int(W * 0.65 + drift), -int(H * 0.15), int(W * 1.15 + drift), int(H * 0.45)),
                            fill=(*pri_rgb, 36),
                            outline=(*pri_rgb, 80),
                            width=3,
                        )
                        d.ellipse(
                            (-int(W * 0.15 - drift), int(H * 0.58), int(W * 0.38 - drift), int(H * 1.15)),
                            fill=(*acc_rgb, 30),
                            outline=(*acc_rgb, 75),
                            width=3,
                        )

                        if preset_key == "logo_reveal":
                            # Anticipation (0-0.2s) -> Squash & Stretch pop (0.2-0.7s) -> Expanding rings
                            if t < 0.20:
                                sc_x = sc_y = 0.25 + 0.10 * (1 - t / 0.20)
                            else:
                                u = min(1.0, (t - 0.20) / 0.55)
                                pop = _ease_out_back(u, s=2.1)
                                squash = math.sin(u * math.pi * 2) * 0.12 * (1 - u)
                                sc_x = max(0.1, pop + squash)
                                sc_y = max(0.1, pop - squash)

                            # Expanding glowing rings
                            if t > 0.28:
                                for ri in range(3):
                                    ru = ((t - 0.28) * 0.65 + ri * 0.28) % 1.0
                                    rad = int(60 + ru * scale_b * 0.46)
                                    ralp = int(170 * (1 - ru) * exit_alpha)
                                    d.ellipse(
                                        (W // 2 - rad, H // 2 - 45 - rad, W // 2 + rad, H // 2 - 45 + rad),
                                        outline=(*pri_rgb, ralp),
                                        width=4,
                                    )

                            bw = int(scale_b * 0.28 * sc_x)
                            bh = int(scale_b * 0.28 * sc_y)
                            cx, cy = W // 2, H // 2 - 45
                            d.rounded_rectangle(
                                (cx - bw // 2, cy - bh // 2, cx + bw // 2, cy + bh // 2),
                                radius=int(min(bw, bh) * 0.26),
                                fill=(*pri_rgb, int(245 * exit_alpha)),
                            )
                            monogram = "".join(w[0] for w in headline.strip().split()[:2]).upper() or "A#"
                            mf = _load_font(max(18, int(min(bw, bh) * 0.48)), bold=True)
                            mbb = d.textbbox((0, 0), monogram, font=mf)
                            d.text(
                                (cx - (mbb[2] - mbb[0]) // 2, cy - (mbb[3] - mbb[1]) // 2 - 4),
                                monogram,
                                font=mf,
                                fill=(*_contrast_ink(pri_rgb), int(255 * exit_alpha)),
                            )

                            # Staggered headline + tagline glide-in
                            hu = _ease_out_cubic((t - 0.55) / 0.55)
                            hy = int(H // 2 + scale_b * 0.16 + (1 - hu) * 44)
                            hbb = d.textbbox((0, 0), headline.strip()[:36], font=f_head)
                            d.text(
                                ((W - (hbb[2] - hbb[0])) // 2, hy),
                                headline.strip()[:36],
                                font=f_head,
                                fill=(*txt_rgb, int(255 * hu * exit_alpha)),
                            )
                            if subheadline.strip():
                                su = _ease_out_cubic((t - 0.80) / 0.50)
                                sbb = d.textbbox((0, 0), subheadline.strip()[:64], font=f_sub)
                                d.text(
                                    ((W - (sbb[2] - sbb[0])) // 2, hy + int(scale_b * 0.12) + int((1 - su) * 26)),
                                    subheadline.strip()[:64],
                                    font=f_sub,
                                    fill=(*mut_rgb, int(255 * su * exit_alpha)),
                                )

                        elif preset_key == "lower_third":
                            # Broadcast lower-third sliding smoothly from left with ease-out settle
                            u = _ease_out_cubic(min(1.0, t / 0.55))
                            card_w = int(W * 0.68)
                            card_h = int(scale_b * 0.22)
                            x0 = int(-card_w + u * (card_w + int(W * 0.06)))
                            y0 = int(H - card_h - H * 0.10)
                            d.rounded_rectangle(
                                (x0, y0, x0 + card_w, y0 + card_h),
                                radius=18,
                                fill=(*surf_rgb, int(235 * exit_alpha)),
                                outline=(*pri_rgb, int(210 * exit_alpha)),
                                width=3,
                            )
                            d.rectangle((x0, y0 + 14, x0 + 12, y0 + card_h - 14), fill=(*pri_rgb, int(255 * exit_alpha)))
                            d.text((x0 + 34, y0 + int(card_h * 0.16)), headline.strip()[:34], font=_load_font(int(card_h * 0.32)), fill=(*txt_rgb, int(255 * exit_alpha)))
                            if subheadline.strip() or badge.strip():
                                d.text(
                                    (x0 + 34, y0 + int(card_h * 0.56)),
                                    (subheadline.strip() or badge.strip())[:54],
                                    font=_load_font(int(card_h * 0.20), bold=False),
                                    fill=(*acc_rgb, int(255 * exit_alpha)),
                                )

                        else:
                            # kinetic_title & promo_card — staggered overshoot ease-out + animated accent bar + shimmer
                            if preset_key == "promo_card":
                                cu = _ease_out_back(min(1.0, t / 0.65), s=1.4)
                                pad_x, pad_y = int(W * 0.08), int(H * 0.14)
                                cy_off = int((1 - cu) * 90)
                                d.rounded_rectangle(
                                    (pad_x, pad_y + cy_off, W - pad_x, H - pad_y + cy_off),
                                    radius=30,
                                    fill=(*surf_rgb, int(232 * exit_alpha)),
                                    outline=(*pri_rgb, int(190 * exit_alpha)),
                                    width=3,
                                )

                            # Eyebrow badge (stagger 0.08s)
                            bu = _ease_out_back(min(1.0, max(0.0, (t - 0.08) / 0.45)), s=1.5)
                            b_txt = badge.strip().upper()
                            bbb = d.textbbox((0, 0), b_txt, font=f_badge)
                            bw, bh = bbb[2] - bbb[0], bbb[3] - bbb[1]
                            bx = (W - (bw + 40)) // 2
                            by = int(H * 0.26 + (1 - bu) * 38)
                            d.rounded_rectangle(
                                (bx, by, bx + bw + 40, by + bh + 20),
                                radius=99,
                                fill=(*pri_rgb, int(240 * min(1.0, bu) * exit_alpha)),
                            )
                            d.text((bx + 20, by + 8), b_txt, font=f_badge, fill=(*_contrast_ink(pri_rgb), int(255 * min(1.0, bu) * exit_alpha)))

                            # Headline (stagger 0.22s with back overshoot)
                            hu = _ease_out_back(min(1.0, max(0.0, (t - 0.22) / 0.55)), s=1.45)
                            lines = _wrap_text(d, headline.strip(), f_head, int(W * 0.78), max_lines=3)
                            hy = int(H * 0.39 + (1 - hu) * 56)
                            for li, line in enumerate(lines):
                                lbb = d.textbbox((0, 0), line, font=f_head)
                                lx = (W - (lbb[2] - lbb[0])) // 2
                                d.text(
                                    (lx, hy + li * int(scale_b * 0.115)),
                                    line,
                                    font=f_head,
                                    fill=(*txt_rgb, int(255 * min(1.0, hu) * exit_alpha)),
                                )

                            # Animated sweeping accent rule (stagger 0.45s)
                            ru = _ease_in_out_cubic(min(1.0, max(0.0, (t - 0.45) / 0.50)))
                            rule_w = int(W * 0.32 * ru)
                            rule_y = hy + len(lines) * int(scale_b * 0.115) + 18
                            if rule_w > 6:
                                d.rounded_rectangle(
                                    (W // 2 - rule_w // 2, rule_y, W // 2 + rule_w // 2, rule_y + 8),
                                    radius=4,
                                    fill=(*acc_rgb, int(240 * exit_alpha)),
                                )

                            # Subheadline (stagger 0.60s)
                            if subheadline.strip():
                                su = _ease_out_cubic(min(1.0, max(0.0, (t - 0.60) / 0.50)))
                                slines = _wrap_text(d, subheadline.strip(), f_sub, int(W * 0.76), max_lines=2)
                                sy = rule_y + 28 + int((1 - su) * 26)
                                for si, sline in enumerate(slines):
                                    sbb = d.textbbox((0, 0), sline, font=f_sub)
                                    d.text(
                                        ((W - (sbb[2] - sbb[0])) // 2, sy + si * int(scale_b * 0.056)),
                                        sline,
                                        font=f_sub,
                                        fill=(*mut_rgb, int(255 * su * exit_alpha)),
                                    )

                        proc.stdin.write(frame.convert("RGB").tobytes())

                    proc.stdin.close()
                    err_txt = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
                    rc = proc.wait()
                    if rc != 0:
                        raise RuntimeError(f"FFmpeg motion graphic encode failed: {err_txt[-400:]}")
            finally:
                if sfx_wav is not None:
                    sfx_wav.unlink(missing_ok=True)

        await asyncio.to_thread(_render_mp4)
        rel = _rel(out)
        return {
            "ok": True,
            "output_path": rel,
            "output_url": f"/api/files/raw?path={rel}",
            "media_type": "video",
            "preset": preset_key,
            "aspect_ratio": aspect_ratio,
            "duration_seconds": dur,
            "resolution": f"{W}x{H}",
            "size_kb": round(out.stat().st_size / 1024, 1),
            "summary": f"Rendered {dur:.1f}s '{preset_key}' motion graphic ({W}x{H}, ease-out & SFX) at {rel}.",
        }

    registry.register(
        name="create_brand_kit",
        description=(
            "Create a cohesive Brand Identity Kit (JSON + 1600x1000 visual Brand Style Guide Board PNG) "
            "with 60-30-10 color swatches, WCAG contrast ratios, typography scale, and motion specs."
        ),
        category="design",
        permission="WRITE",
        parameters={
            "type": "object",
            "properties": {
                "brand_name": {"type": "string", "description": "Brand or creator channel name."},
                "tagline": {"type": "string", "default": "Design. Animate. Ship."},
                "palette": {"type": "string", "enum": list(BRAND_PALETTES.keys()), "default": "editorial_noir"},
                "custom_colors": {
                    "type": "object",
                    "description": "Optional hex color overrides: bg, surface, primary, accent, text, muted.",
                },
                "output_dir": {"type": "string", "default": "media/brand_kits"},
            },
            "required": ["brand_name"],
        },
        handler=create_brand_kit,
    )

    registry.register(
        name="design_canva_poster",
        description=(
            "Design a publication-grade Canva-style graphic (YouTube thumbnail, Instagram post/story, LinkedIn banner, "
            "Reel cover, or A4 poster) using art-directed templates, Swiss grid hierarchy, optional hero image blending, and brand palettes."
        ),
        category="design",
        permission="WRITE",
        parameters={
            "type": "object",
            "properties": {
                "headline": {"type": "string", "description": "Bold display headline (3-8 words recommended)."},
                "subheadline": {"type": "string", "default": ""},
                "badge": {"type": "string", "default": ""},
                "cta_text": {"type": "string", "default": ""},
                "footer_text": {"type": "string", "default": "AGENT # STUDIO"},
                "format": {"type": "string", "enum": list(DESIGN_FORMATS.keys()), "default": "instagram_post"},
                "template": {"type": "string", "enum": list(DESIGN_TEMPLATES.keys()), "default": "editorial_bold"},
                "palette": {"type": "string", "enum": list(BRAND_PALETTES.keys()), "default": "editorial_noir"},
                "custom_colors": {"type": "object"},
                "background_image_path": {"type": "string", "description": "Optional workspace image to blend as hero backdrop."},
                "output_path": {"type": "string", "default": "media/designs/canva_poster.png"},
            },
            "required": ["headline"],
        },
        handler=design_canva_poster,
    )

    registry.register(
        name="design_carousel_deck",
        description=(
            "Design a cohesive multi-slide Instagram or LinkedIn carousel deck (Hook Cover + numbered Content Slides + CTA Card) "
            "plus a visual overview preview sheet."
        ),
        category="design",
        permission="WRITE",
        parameters={
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Hook cover title for slide 1."},
                "slides": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "headline": {"type": "string"},
                            "body": {"type": "string"},
                        },
                    },
                    "description": "List of content slides ({headline, body}).",
                },
                "cta_text": {"type": "string", "default": "Follow & Save for More"},
                "footer_text": {"type": "string", "default": "@agent_sharp"},
                "format": {"type": "string", "enum": ["instagram_post", "instagram_portrait"], "default": "instagram_portrait"},
                "template": {"type": "string", "enum": list(DESIGN_TEMPLATES.keys()), "default": "saas_modern"},
                "palette": {"type": "string", "enum": list(BRAND_PALETTES.keys()), "default": "editorial_noir"},
                "output_dir": {"type": "string", "default": "media/carousels"},
            },
            "required": ["title", "slides"],
        },
        handler=design_carousel_deck,
    )

    registry.register(
        name="render_motion_graphic",
        description=(
            "Render a Disney-principles animated motion graphic MP4 (kinetic_title, logo_reveal, promo_card, lower_third) "
            "with cubic-bezier ease-out, overshoot bounce, squash-and-stretch, staggered timing, parallax geometry, and tactile SFX."
        ),
        category="design",
        permission="WRITE",
        parameters={
            "type": "object",
            "properties": {
                "headline": {"type": "string", "description": "Main animated title or brand name."},
                "subheadline": {"type": "string", "default": ""},
                "badge": {"type": "string", "default": "AGENT # STUDIO"},
                "preset": {"type": "string", "enum": list(MOTION_PRESETS.keys()), "default": "kinetic_title"},
                "aspect_ratio": {"type": "string", "enum": ["16:9", "9:16", "1:1"], "default": "16:9"},
                "duration_seconds": {"type": "number", "default": 4.0},
                "palette": {"type": "string", "enum": list(BRAND_PALETTES.keys()), "default": "editorial_noir"},
                "output_path": {"type": "string", "default": "media/designs/motion_graphic.mp4"},
                "fps": {"type": "integer", "default": 24},
                "include_sfx": {"type": "boolean", "default": True},
            },
            "required": ["headline"],
        },
        handler=render_motion_graphic,
    )
