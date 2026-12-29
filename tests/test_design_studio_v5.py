"""Tests for Design & Animation Studio v5: Canva tools, Disney-principles motion graphics, brand kits, carousels, creative director skills, API & UI."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any, Dict

from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.main import create_app
from app.skills import SKILL_PACKS, list_skills_dict
from app.storage import Storage
from app.tools.design_studio_tools import DESIGN_TEMPLATES, MOTION_PRESETS
from app.tools.registry import ToolRegistry


def _make_settings(tmp_path: Path) -> Settings:
    ws = tmp_path / "workspace"
    ws.mkdir(parents=True, exist_ok=True)
    return Settings(
        workspace_dir=ws,
        db_path=tmp_path / "data" / "v5_test.db",
        access_token="v5-design-secret",
    )


def _auth_headers() -> Dict[str, str]:
    return {"Authorization": "Bearer v5-design-secret", "Host": "127.0.0.1:8000"}


def test_designer_animator_and_artist_skills_registered() -> None:
    ids = {s["id"] for s in list_skills_dict()}
    assert {"canva_design_director", "motion_animator_pro", "artistic_visual_director"}.issubset(ids)
    assert "design" in SKILL_PACKS["tri_core_studio"].categories
    assert "60-30-10" in SKILL_PACKS["canva_design_director"].system_prompt
    assert "Disney" in SKILL_PACKS["motion_animator_pro"].system_prompt
    assert "rim lighting" in SKILL_PACKS["artistic_visual_director"].system_prompt


def test_design_tools_auto_discovered_and_block_dot_git_writes(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    storage = Storage(cfg.db_path)
    reg = ToolRegistry()
    loaded = reg.discover_and_register(cfg, storage)

    assert "app.tools.design_studio_tools" in loaded
    for name in ("create_brand_kit", "design_canva_poster", "design_carousel_deck", "render_motion_graphic"):
        tool = reg.get_tool(name)
        assert tool is not None
        assert tool.definition.permission == "WRITE"
        assert tool.definition.category == "design"
    critic = reg.get_tool("critique_and_score_design")
    assert critic is not None
    assert critic.definition.permission == "READ"
    assert critic.definition.category == "design"

    # Every design/motion write tool must refuse .git paths
    r1 = asyncio.run(reg.execute("create_brand_kit", {"brand_name": "X", "output_dir": ".git/kits"}))
    assert r1["ok"] is False and ".git" in r1["error"].lower()

    r2 = asyncio.run(reg.execute("design_canva_poster", {"headline": "Hack", "output_path": ".git/poster.png"}))
    assert r2["ok"] is False and ".git" in r2["error"].lower()

    r3 = asyncio.run(
        reg.execute(
            "design_carousel_deck",
            {"title": "Hack", "slides": [{"headline": "A"}], "output_dir": ".git/car"},
        )
    )
    assert r3["ok"] is False and ".git" in r3["error"].lower()

    r4 = asyncio.run(reg.execute("render_motion_graphic", {"headline": "Hack", "output_path": ".git/m.mp4"}))
    assert r4["ok"] is False and ".git" in r4["error"].lower()


def test_brand_kit_canva_posters_and_carousel_deck_real_pillow(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    storage = Storage(cfg.db_path)
    reg = ToolRegistry()
    reg.discover_and_register(cfg, storage)

    # 1. Brand Identity Kit + 1600x1000 Visual Style Guide Board
    bk = asyncio.run(
        reg.execute(
            "create_brand_kit",
            {"brand_name": "AGENT # Studio", "tagline": "Design & Motion Craft", "palette": "editorial_noir"},
        )
    )
    assert bk["ok"] is True, bk
    assert bk["wcag_contrast"]["text_on_bg"] >= 10.0
    board_path = cfg.workspace_dir / bk["board_path"]
    assert board_path.exists()
    with Image.open(board_path) as im:
        assert im.size == (1600, 1000)
    kit_json = json.loads((cfg.workspace_dir / bk["kit_path"]).read_text(encoding="utf-8"))
    assert kit_json["brand_name"] == "AGENT # Studio"

    # 2. Create a sample hero image to test hero blending
    hero_path = cfg.workspace_dir / "media" / "hero_sample.png"
    hero_path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (640, 640), (40, 90, 160)).save(hero_path)

    # 3. Render posters across all 6 Canva templates
    for tpl in DESIGN_TEMPLATES:
        res = asyncio.run(
            reg.execute(
                "design_canva_poster",
                {
                    "headline": f"Template {tpl}",
                    "subheadline": "High-contrast grid hierarchy",
                    "badge": "PRO DESIGN",
                    "cta_text": "Explore Now",
                    "format": "youtube_thumbnail" if tpl == "editorial_bold" else "instagram_post",
                    "template": tpl,
                    "palette": "tamil_cinema_gold" if tpl == "tamil_cinema_mass" else "editorial_noir",
                    "background_image_path": "media/hero_sample.png" if tpl == "magazine_cover" else None,
                    "output_path": f"media/designs/test_{tpl}.png",
                },
            )
        )
        assert res["ok"] is True, res
        out_file = cfg.workspace_dir / res["output_path"]
        assert out_file.exists() and out_file.stat().st_size > 4000

    # 4. Multi-slide Carousel Deck + Overview Sheet
    car = asyncio.run(
        reg.execute(
            "design_carousel_deck",
            {
                "title": "3 Secrets of Pro Designers",
                "slides": [
                    {"headline": "Use Visual Hierarchy", "body": "Big bold headline first."},
                    {"headline": "Respect Whitespace", "body": "Keep 35% breathing room."},
                    {"headline": "60-30-10 Color Rule", "body": "Balanced palette every time."},
                ],
                "template": "saas_modern",
                "palette": "warm_terracotta",
            },
        )
    )
    assert car["ok"] is True, car
    assert car["slide_count"] == 5  # Cover + 3 content slides + CTA card
    assert (cfg.workspace_dir / car["overview_path"]).exists()


def test_disney_motion_graphics_real_ffmpeg(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    storage = Storage(cfg.db_path)
    reg = ToolRegistry()
    reg.discover_and_register(cfg, storage)

    for preset in MOTION_PRESETS:
        res = asyncio.run(
            reg.execute(
                "render_motion_graphic",
                {
                    "headline": "AGENT #",
                    "subheadline": f"Preset: {preset}",
                    "preset": preset,
                    "aspect_ratio": "9:16" if preset == "logo_reveal" else "16:9",
                    "duration_seconds": 2.0,
                    "fps": 12,
                    "output_path": f"media/designs/motion_{preset}.mp4",
                },
            )
        )
        assert res["ok"] is True, res
        mp4 = cfg.workspace_dir / res["output_path"]
        assert mp4.exists() and mp4.stat().st_size > 15000


def test_design_studio_api_endpoints_and_ui(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    app = create_app(cfg)

    with TestClient(app) as client:
        # Protected behind access token
        assert client.get("/api/design/presets", headers={"Host": "127.0.0.1:8000"}).status_code == 401

        presets = client.get("/api/design/presets", headers=_auth_headers())
        assert presets.status_code == 200
        pdata = presets.json()
        assert "youtube_thumbnail" in pdata["formats"]
        assert "tamil_cinema_mass" in pdata["templates"]
        assert "logo_reveal" in pdata["motion_presets"]

        poster = client.post(
            "/api/design/poster",
            headers=_auth_headers(),
            json={
                "headline": "CANVA MODE LIVE",
                "badge": "AGENT # v5",
                "format": "instagram_post",
                "template": "cyber_neon",
                "palette": "cyber_electric",
                "output_path": "media/designs/api_poster.png",
            },
        )
        assert poster.status_code == 200
        assert (cfg.workspace_dir / "media" / "designs" / "api_poster.png").exists()

        # Async motion graphic job polls cleanly to completion
        sub = client.post(
            "/api/design/motion-graphic-async",
            headers=_auth_headers(),
            json={
                "headline": "MOTION STUDIO",
                "preset": "kinetic_title",
                "aspect_ratio": "16:9",
                "duration_seconds": 2.0,
                "fps": 12,
                "output_path": "media/designs/api_motion.mp4",
            },
        )
        assert sub.status_code == 202
        job_id = sub.json()["job"]["job_id"]
        final_job = None
        for _ in range(80):
            r = client.get(f"/api/jobs/{job_id}", headers=_auth_headers())
            final_job = r.json()["job"]
            if final_job["status"] in ("completed", "failed", "cancelled"):
                break
            time.sleep(0.1)
        assert final_job is not None and final_job["status"] == "completed", final_job
        assert (cfg.workspace_dir / "media" / "designs" / "api_motion.mp4").exists()

        # Verify Design Studio tab exists in UI
        html = client.get("/", headers={"Host": "127.0.0.1:8000"}).text
        assert 'id="nav-design"' in html
        assert 'id="view-design"' in html
        assert 'id="design-poster-form"' in html
        assert 'id="design-motion-form"' in html
