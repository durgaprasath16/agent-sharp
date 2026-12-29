# AGENT # — Tri-Core Personal AI Agent

A personal AI agent built for **software developers & content creators**, combining **Google Gemini**, **OpenAI**, and **Anthropic Claude** with real local execution tools and an interactive studio web UI.

## Key Capabilities

- **Tri-Core Multi-LLM Router & Ensemble (`app/llm/router.py`)**
  - **Tri-Core Auto**: Routes coding & scripts to Anthropic Claude, video & creative production to Google Gemini, and workflow automation to OpenAI — with automatic failover if any provider errors or lacks a key.
  - **Combine All 3 (Ensemble)**: Queries configured cloud LLMs in parallel and synthesizes one combined best response while surfacing individual perspectives.
  - **Local Studio Runner**: Works out-of-the-box with zero API keys to execute real FFmpeg, Pillow, ElevenLabs, Dev, Task, and Workflow tools.
- **Curated Skill Packs (`app/skills.py`)**: Tri-Core Studio (All-In-One), Dev Architect, Video Editor Pro, Content Strategist, Workflow Automator, and **Voice & Accessibility Studio**.
- **Voice Accessibility (Hands-Free Studio)**:
  - **Voice Mic Dictation** (`Alt+M`): Speak commands directly into the composer via Web Speech Recognition.
  - **Auto-Read Aloud & Per-Message Playback** (`Alt+S` / `Esc` to stop): Instant browser Text-to-Speech (`Listen`) plus on-demand studio-grade **ElevenLabs HD Voice** (`POST /api/voice/speak`).
  - **Screen-Reader & Keyboard Ready**: ARIA live regions (`aria-live="polite"` / `assertive`), `aria-pressed` states, and high-contrast `:focus-visible` outlines.
- **23 Real Tools (`app/tools/`)**:
  - **Dev**: `list_files`, `read_file`, `write_file`, `search_code`, `run_shell` (sandboxed), `git_status_diff`
  - **Video & Audio (FFmpeg)**: `create_demo_video`, `probe_media`, `trim_video`, `reframe_shorts_9_16`, `merge_videos`, `burn_subtitles`, `mix_audio`
  - **Content Creator**: `generate_voiceover` (ElevenLabs), `create_script_outline`, `generate_srt_captions`, `create_thumbnail_card` (Pillow)
  - **Workflow & Memory**: `save_memory`, `recall_memory`, `manage_tasks`, `save_workflow`, `list_workflows`, `run_workflow`

## Quick Start

```bash
chmod +x run.sh
./run.sh
```

Configure `GEMINI_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, and `ELEVENLABS_API_KEY` either in `.env` (see `.env.example`) or live via the **API Keys** modal in the web UI.

## Running Tests

```bash
./.venv/bin/pytest -v
```
