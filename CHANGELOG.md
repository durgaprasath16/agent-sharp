# Changelog

All notable changes to **AGENT #** (`agent-sharp`) are documented in this file.

## [2.0.0] - 2026-12-29

### Added
- **Phase 1 — Multi-Model Complexity Router & Usage Tracking**
  - Complexity classifier (`easy` / `medium` / `hard`) in `app/llm/router.py` (`TriCoreRouter` / `ModelRouter`) routing lightweight tasks to fast/cheap tiers, standard tasks to balanced tiers, and architecture/debugging/refactors to flagship tiers.
  - Added `OpenAICompatibleAdapter` (`provider_name="openai_compat"`) supporting Ollama, vLLM, Groq, OpenRouter, Together, and LM Studio alongside Anthropic Claude, OpenAI, and Google Gemini.
  - Added automatic multi-provider failover across configured fallback chains.
  - Added `~/.agentsharp/config.json` (or `AGENTSHARP_CONFIG`) configuration loader in `app/config.py` referencing environment variable names without hardcoding API keys.
  - Added token usage & USD cost estimation (`app/llm/usage.py`), SQLite `usage_log` persistence (`app/storage.py`), `/usage` slash command, `GET /api/sessions/{id}/usage`, and live SSE usage cards.
- **Phase 2 — Safety Gates, Dry-Run Preview, Auto-Rollback & Optional Docker Sandbox**
  - Added 3-tier `SafetyGate` (`READ` = auto-allow, `WRITE` = ask once per session, `DANGEROUS` = always ask with explanation) in `app/safety.py`.
  - Added `/dry-run <task>` unified diff preview engine (`build_dry_run_preview`) that never modifies workspace files.
  - Added automatic pre-write file snapshot checkpoints (`app/checkpoints.py`), `/rollback` slash command, `GET /api/sessions/{id}/checkpoints`, and `POST /api/sessions/{id}/rollback`.
  - Added optional hardened Docker sandbox execution (`build_docker_sandbox_cmd`, `FORGEPILOT_DOCKER_SANDBOX=true`) with `--network=none`, CPU/memory/PID caps, and `--read-only` root filesystem.
- **Phase 3 — Long-Term Memory Engine**
  - Added project-root `MEMORY.md` persistent rules and preferences loader (`app/memory_store.py`).
  - Added last-20 conversation session retention and pure-Python TF-IDF cosine vector + keyword hybrid search (`LongTermMemoryEngine.search`).
  - Added `/memory [query]` and `/forget [key|all]` slash commands plus `GET /api/memory/search` and `POST /api/memory/forget`.
- **Phase 4 — MCP Client, Plan Mode, Self-Discovering Registry & Terminal CLI**
  - Added Model Context Protocol (MCP) JSON-RPC 2.0 client (`app/mcp_client.py`) supporting stdio and HTTP servers, dynamically registering tools as `mcp__<server>__<tool>` (`GET /api/mcp/servers`, `POST /api/mcp/connect`).
  - Added Plan Mode (`app/planner.py`, `/plan <task>`, `/approve`) surfacing estimated complexity, candidate workspace files, and ordered steps before editing.
  - Upgraded `ToolRegistry` (`app/tools/registry.py`) to auto-discover and register modules in `app/tools/` and external plugin directories, with automatic `READ`/`WRITE`/`DANGEROUS` permission metadata inference.
  - Added interactive terminal REPL (`cli.py`) implementing the `Think -> Decide -> Execute -> Observe` loop with interactive permission prompts and per-turn token/cost reporting.
- **Phase 5 — Tests, Coverage, CI, Docker & Web UI Parity**
  - Added comprehensive v2 test suites (`tests/test_router_v2.py`, `tests/test_safety_v2.py`, `tests/test_memory_v2.py`, `tests/test_mcp_plan_discovery.py`, `tests/test_adapters_ci_v2.py`) bringing total tests to **46 passing (0 warnings)** with **93% coverage** across core v2 modules (**100%** on `app/llm/router.py`).
  - Added Web Studio v2 controls: live topbar token/cost badge, Dry-Run / Plan Mode / Safety Gate toggles, Rollback / Memory / Usage / MCP Sync buttons, OpenAI-Compatible modal fields, progressive token streaming, and interactive Approve / Dismiss banners.
  - Added CLI `--resume <id|last>`, `--list-sessions`, `/sessions`, and progressive token streaming in `cli.py`.
  - Upgraded `app/memory_store.py` with domain semantic synonym expansion + character 3-gram vector cosine blended with TF-IDF and keyword overlap.
  - Added GitHub Actions CI workflow (`.github/workflows/ci.yml`) enforcing `compileall`, `pytest -v -W default`, and an `85%+` coverage gate, plus non-root `Dockerfile` and `.dockerignore`.
  - Updated `README.md` with ASCII architecture diagram, `~/.agentsharp/config.json` example, slash commands table, test coverage report, and 2-minute demo script.

## [1.1.0] - 2026-12-29

### Security
- Bound server defaults strictly to `127.0.0.1` (removed `0.0.0.0` defaults).
- Enforced mandatory `FORGEPILOT_ACCESS_TOKEN` on every `/api/*` route with startup refusal when missing.
- Removed wildcard CORS middleware and enforced strict `Host` and `Origin` validation (`403 Forbidden`).
- Disabled `run_shell` by default (including in workflows) and stripped secrets/API keys using `bash --noprofile --norc -c`.
- Enforced streaming 100 MB upload limit in 1 MiB chunks with temporary file cleanup on abort.
- Blocked writes and uploads to `.git` paths (any letter case and through symlinks) across `write_file`, uploads, and every media/content write tool (`Settings.resolve_write_path`).
- Hardened `git_status_diff` with `-c core.fsmonitor=false` and strict `.git/config` `--no-includes` allow-list auditing.
- Hardened `/api/files/raw` so HTML, SVG, JS, and XML are served as `application/octet-stream` attachments with `nosniff` and `CSP: sandbox`.
- Updated default model names to official releases (`gemini-helium`, `gpt-6.2-sol`, `claude-sonnet-5-6`).

## [1.0.0] - 2026-12-28

### Added
- Initial release of **AGENT #**: FastAPI Tri-Core AI Studio combining Gemini, OpenAI, and Anthropic with dev, FFmpeg media, Pillow thumbnail, ElevenLabs/eSpeak NG voice accessibility, task board, and workflow automation tools.
