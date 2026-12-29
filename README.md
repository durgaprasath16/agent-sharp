# AGENT # — Tri-Core Personal AI Agent

A personal AI agent built for **software developers & content creators**, combining **Google Gemini**, **OpenAI**, and **Anthropic Claude** with local execution tools and an interactive studio web UI.

## Key Capabilities

- **Tri-Core Multi-LLM Router & Ensemble (`app/llm/router.py`)**
  - **Tri-Core Auto**: Routes coding & scripts to Anthropic Claude, video & creative production to Google Gemini, and workflow automation to OpenAI — with automatic failover if any provider errors or lacks a key.
  - **Combine All 3 (Ensemble)**: Queries configured cloud LLMs in parallel and synthesizes one combined best response while surfacing individual perspectives.
  - **Local Studio Runner**: Works out-of-the-box with zero LLM API keys to execute local FFmpeg, Pillow, TTS, Dev, Task, and Workflow tools.
- **Curated Skill Packs (`app/skills.py`)**: Tri-Core Studio (All-In-One), Dev Architect, Video Editor Pro, Content Strategist, Workflow Automator, and **Voice & Accessibility Studio**.
- **Voice Accessibility (Hands-Free Studio)**:
  - **Voice Mic Dictation** (`Alt+M`): Speak commands directly into the composer via Web Speech Recognition.
  - **Auto-Read Aloud & Per-Message Playback** (`Alt+S` / `Esc` to stop): Instant browser Text-to-Speech (`Listen`) plus on-demand **ElevenLabs HD Voice** with offline eSpeak NG MP3 fallback (`POST /api/voice/speak`).
  - **Screen-Reader & Keyboard Ready**: ARIA live regions (`aria-live="polite"` / `assertive`), `aria-pressed` states, and high-contrast `:focus-visible` outlines.
- **Tools (`app/tools/`)**:
  - **Dev**: `list_files`, `read_file`, `write_file`, `search_code`, `git_status_diff`, and optional `run_shell` (disabled by default; opt-in host shell execution via `FORGEPILOT_ENABLE_SHELL=true` with API keys stripped from the subprocess environment — **not** OS-sandboxed).
  - **Video & Audio (FFmpeg)**: `create_demo_video`, `probe_media`, `trim_video`, `reframe_shorts_9_16`, `merge_videos`, `burn_subtitles`, `mix_audio`
  - **Content Creator**: `generate_voiceover` (ElevenLabs + offline fallback), `create_script_outline`, `generate_srt_captions`, `create_thumbnail_card` (Pillow)
  - **Workflow & Memory**: `save_memory`, `recall_memory`, `manage_tasks`, `save_workflow`, `list_workflows`, `run_workflow`

## Security Defaults

- **Loopback-only binding**: Defaults to `127.0.0.1:8000` (not `0.0.0.0`).
- **Mandatory API Access Token**: Every `/api/*` endpoint requires `FORGEPILOT_ACCESS_TOKEN`. The server refuses to start if `FORGEPILOT_ACCESS_TOKEN` is missing or empty.
- **Host & Origin enforcement**: No wildcard CORS. Requests with unknown `Host` headers or foreign `Origin` headers are rejected with `403 Forbidden`.
- **Shell disabled by default**: `run_shell` is unregistered and blocked (including inside workflows) unless `FORGEPILOT_ENABLE_SHELL=true` is set. When enabled, API keys and secret environment variables are stripped before running commands.
- **Streaming upload limit**: Uploads to `/api/files/upload` are streamed in chunks and aborted immediately with `413 Payload Too Large` if they exceed 100 MB.

## Quick Start

```bash
cp .env.example .env
# Generate and set FORGEPILOT_ACCESS_TOKEN in .env:
python3 -c "import secrets; print('FORGEPILOT_ACCESS_TOKEN=' + secrets.token_urlsafe(32))"

chmod +x run.sh
./run.sh
```

Open `http://127.0.0.1:8000` in your browser and enter your `FORGEPILOT_ACCESS_TOKEN` when prompted. Configure `GEMINI_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, and `ELEVENLABS_API_KEY` either in `.env` or live via the **API Keys** modal in the web UI.

## Running Tests

```bash
./.venv/bin/pytest -v
```
