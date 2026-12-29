# AGENT # — Persistent Project Memory (`MEMORY.md`)

This file stores durable project rules, architecture invariants, and user preferences automatically injected into AGENT # sessions.

## Project Rules
- Keep API access protected by `FORGEPILOT_ACCESS_TOKEN` on every `/api/*` route.
- Bind server to loopback `127.0.0.1` by default — never expose `0.0.0.0` unintentionally.
- Never write into `.git` paths (any case or through symlinks) via tools or file uploads.
- Keep `run_shell` disabled by default unless explicitly opted in via `FORGEPILOT_ENABLE_SHELL=true` (and use Docker sandbox when enabled).
- Always create a pre-write checkpoint so `/rollback` can restore the last good state.

## User Coding & Creator Preferences
- Prefer clean, typed, modular Python with explicit error handling and pytest coverage.
- Keep responses concise, structured, and actionable with file links and exact verification output.
- Default media exports to 1080p / 30fps and 9:16 blurred-background vertical framing for Shorts/Reels.
