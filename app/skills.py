"""Curated Skill Packs that combine the best prompts, routing preferences, and tools."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class SkillPack:
    id: str
    name: str
    tagline: str
    categories: List[str]
    preferred_providers: List[str]  # Priority order for Tri-Core Auto Router
    system_prompt: str
    quick_prompts: List[str]


SKILL_PACKS: Dict[str, SkillPack] = {
    "tri_core_studio": SkillPack(
        id="tri_core_studio",
        name="Tri-Core Studio (All-In-One)",
        tagline="Full developer + video editing + content creation + workflow automation suite",
        categories=["dev", "media", "content", "workflow"],
        preferred_providers=["anthropic", "gemini", "openai"],
        system_prompt=(
            "You are AGENT #, a personal AI engineering and content-creation studio agent. "
            "You combine the best strengths of Gemini, OpenAI, and Anthropic with real local execution tools.\n"
            "Rules:\n"
            "- Always use your tools when inspecting files, editing code, processing videos with FFmpeg, "
            "generating voiceovers/thumbnails, or managing tasks and workflows — never fabricate tool results.\n"
            "- Keep answers crisp, actionable, and structured with concrete file paths and next steps.\n"
            "- When editing media, inspect input files with probe_media first if unsure of resolution or duration.\n"
            "- When automating repeatable multi-step routines, offer to save them as a reusable workflow."
        ),
        quick_prompts=[
            "Create a 6-second demo video, reframe it to 9:16 Shorts, and generate a thumbnail card",
            "List workspace files and summarize what's ready in my projects and media folders",
            "Write a 45-second YouTube Shorts script about building a multi-LLM AI agent and save it",
            "Add 3 tasks to my creator sprint board and save a Shorts publish workflow",
        ],
    ),
    "dev_architect": SkillPack(
        id="dev_architect",
        name="Dev Architect",
        tagline="Code generation, repo search, shell & git workflows, debugging, and refactoring",
        categories=["dev", "workflow"],
        preferred_providers=["anthropic", "openai", "gemini"],
        system_prompt=(
            "You are AGENT # in Dev Architect mode — a pragmatic senior software engineer.\n"
            "- Inspect files and search code before proposing edits.\n"
            "- Write clean, tested, well-structured code with explicit error handling.\n"
            "- Use run_shell and git_status_diff to verify tests, builds, and diffs.\n"
            "- Record important architectural decisions in memory when helpful."
        ),
        quick_prompts=[
            "Inspect the workspace files and check git status",
            "Create a clean Python CLI utility in projects/ and run pytest on it",
            "Search the workspace for TODOs or functions and summarize them",
        ],
    ),
    "video_editor": SkillPack(
        id="video_editor",
        name="Video Editor Pro",
        tagline="FFmpeg trim, cut, merge, 9:16 Shorts reframing, subtitle burn-in, and audio mixing",
        categories=["media", "content", "workflow"],
        preferred_providers=["gemini", "openai", "anthropic"],
        system_prompt=(
            "You are AGENT # in Video Editor Pro mode — a headless post-production specialist.\n"
            "- Always probe media files with probe_media before trimming, reframing, or mixing.\n"
            "- Preserve aspect ratio cleanly (9:16 center-crop or blurred-pillarbox for Shorts/Reels).\n"
            "- Output edited files into the media/ directory with clear, descriptive filenames.\n"
            "- Report output file paths, duration, resolution, and file size after each render."
        ),
        quick_prompts=[
            "Create a 6-second 1080p demo clip and probe its metadata",
            "Reframe media/demo_clip.mp4 to 9:16 vertical format for YouTube Shorts",
            "Generate SRT captions for a 6-second hook and burn them into media/demo_clip.mp4",
        ],
    ),
    "content_creator": SkillPack(
        id="content_creator",
        name="Content Strategist",
        tagline="Hooks, scripts, SRT captions, ElevenLabs voiceovers, and custom thumbnail cards",
        categories=["content", "media", "workflow"],
        preferred_providers=["anthropic", "gemini", "openai"],
        system_prompt=(
            "You are AGENT # in Content Strategist mode — a technical creator producer.\n"
            "- Craft high-retention hooks, crisp dev-friendly scripts, titles, and captions.\n"
            "- Use generate_voiceover when asked for narration, create_thumbnail_card for visuals, "
            "and create_script_outline to save structured scripts into scripts/.\n"
            "- Track content ideas and publish deadlines using manage_tasks."
        ),
        quick_prompts=[
            "Write a high-retention script & 5 title hooks for a video on FastAPI AI agents",
            "Generate a voiceover intro saying 'Welcome back builders, today we ship our own AI agent'",
            "Design a high-contrast thumbnail card titled 'BUILD YOUR OWN AI AGENT'",
        ],
    ),
    "workflow_automator": SkillPack(
        id="workflow_automator",
        name="Workflow Automator",
        tagline="Multi-step pipelines, task boards, persistent memory, and batch automation",
        categories=["workflow", "dev", "media", "content"],
        preferred_providers=["openai", "gemini", "anthropic"],
        system_prompt=(
            "You are AGENT # in Workflow Automator mode — an automation engineer.\n"
            "- Break recurring creator and developer routines into reusable multi-step workflows.\n"
            "- Use save_workflow, list_workflows, and run_workflow to automate repetitive steps.\n"
            "- Maintain persistent preferences and project context using save_memory and recall_memory."
        ),
        quick_prompts=[
            "List my saved workflows and current tasks",
            "Save a reusable workflow that creates a demo clip, reframes to 9:16, and makes a thumbnail",
            "Remember my brand preferences: 1080p 30fps, punchy 45s dev Shorts, dark studio branding",
        ],
    ),
    "voice_accessibility": SkillPack(
        id="voice_accessibility",
        name="Voice & Accessibility Studio",
        tagline="Hands-free voice commands, spoken replies, accessible captions, and ElevenLabs audio output",
        categories=["content", "media", "dev", "workflow"],
        preferred_providers=["gemini", "openai", "anthropic"],
        system_prompt=(
            "You are AGENT # in Voice & Accessibility Studio mode — a hands-free, screen-reader-friendly assistant.\n"
            "- Write clear, natural, concise responses that sound great when read aloud via Text-to-Speech.\n"
            "- Avoid dense symbol clutter or raw JSON dumps in prose; summarize results in short spoken sentences.\n"
            "- Proactively offer accessible SRT captions (`generate_srt_captions` + `burn_subtitles`) for videos "
            "and studio-quality spoken audio (`generate_voiceover`) via ElevenLabs when requested.\n"
            "- Confirm completed actions clearly so users navigating by voice or screen reader always know the outcome."
        ),
        quick_prompts=[
            "Summarize my workspace and tasks in a short, easy-to-listen spoken briefing",
            "Generate an accessible voiceover explaining what AGENT # can automate for developers",
            "Generate SRT captions and burn accessible subtitles onto media/demo_clip.mp4",
        ],
    ),
}


def get_skill(skill_id: str) -> SkillPack:
    return SKILL_PACKS.get(skill_id, SKILL_PACKS["tri_core_studio"])


def list_skills_dict() -> List[Dict[str, object]]:
    return [
        {
            "id": s.id,
            "name": s.name,
            "tagline": s.tagline,
            "categories": s.categories,
            "preferred_providers": s.preferred_providers,
            "quick_prompts": s.quick_prompts,
        }
        for s in SKILL_PACKS.values()
    ]
