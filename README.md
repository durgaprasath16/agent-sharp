# AGENT # (v2.0) — Production Multi-Model AI Studio & Terminal Agent

A production-ready personal AI agent built for **software developers & content creators**, combining **Anthropic Claude**, **OpenAI**, **Google Gemini**, and **OpenAI-compatible endpoints** (Ollama, vLLM, Groq, OpenRouter, LM Studio) with complexity-based model routing, three-tier safety gates, dry-run diffs, auto-rollback checkpoints, long-term hybrid memory, MCP tool integration, Plan Mode, and both a **FastAPI Web Studio UI** and an **Interactive Terminal CLI**.

---

## What's New in v2.0

1. **Multi-Model Complexity Router (`app/llm/router.py`, `app/llm/usage.py`)**
   - Automatically classifies every prompt into **`easy`** (read/explain/small fix → fast/low-cost tier), **`medium`** (standard multi-step → balanced tier), or **`hard`** (architecture/debugging/refactoring → flagship tier).
   - Supports **Anthropic Claude**, **OpenAI**, **Google Gemini**, and any **OpenAI-compatible API** (`openai_compat`), plus a zero-key local orchestrator.
   - Automatic provider failover on API errors or `429` rate limits, plus **Combine All (Ensemble)** synthesis mode.
   - Reads optional routing, model tiers, sandbox, and MCP configuration from `~/.agentsharp/config.json` (never hardcodes API keys — always references environment variable names).
   - Tracks real prompt/completion tokens and estimated USD cost per session in SQLite (`usage_log`) and prints usage after every turn.
2. **Safety Gates, Dry-Run Preview, Auto-Rollback & Optional Docker Sandbox (`app/safety.py`, `app/checkpoints.py`, `app/tools/dev_tools.py`)**
   - **3 Permission Levels**: `READ` (auto-allow), `WRITE` (ask once per session), `DANGEROUS` (always ask with a clear explanation — delete, network, install, shell).
   - **Dry-Run Mode (`/dry-run <task>`)**: Generates unified file diffs without mutating a single byte on disk.
   - **Auto-Rollback (`/rollback`)**: Automatically snapshots target workspace files prior to writes so `/rollback` restores modified files and removes newly created files cleanly.
   - **Optional Docker Sandbox**: Set `FORGEPILOT_DOCKER_SANDBOX=true` (with `FORGEPILOT_ENABLE_SHELL=true`) to execute `run_shell` inside an isolated Docker container (`--network=none --cpus=1 --memory=512m --pids-limit=64 --read-only`). Plain host `run_shell` remains disabled by default and is **not** OS-sandboxed.
3. **Long-Term Memory Engine (`MEMORY.md`, `app/memory_store.py`)**
   - Loads persistent project rules & preferences from project-root [`MEMORY.md`](MEMORY.md).
   - Retains the **last 20 conversation sessions** and ranks relevant past decisions using pure-Python **TF-IDF cosine vector similarity + keyword overlap** hybrid search.
   - Slash commands `/memory [query]` and `/forget [key|all]` plus REST endpoints `/api/memory/search` and `/api/memory/forget`.
4. **MCP Client, Plan Mode & Self-Discovering Tool Registry (`app/mcp_client.py`, `app/planner.py`, `app/tools/registry.py`)**
   - **MCP (Model Context Protocol) JSON-RPC 2.0 Client**: Connects stdio or HTTP MCP servers (GitHub, filesystem, browser, database) configured in `~/.agentsharp/config.json` and registers discovered tools dynamically as `mcp__<server>__<tool>`.
   - **Plan Mode (`/plan <task>` + `/approve`)**: Inspects candidate workspace files and presents a clear execution plan before making multi-file edits.
   - **Self-Discovering Tool Registry**: Automatically discovers and registers any tool module placed in `app/tools/` exposing `register_*_tools`, `register_tools`, or `register`.
5. **Voice Accessibility & Studio UI (`app/skills.py`, `static/app.js`)**
   - Hands-free Web Speech mic dictation (`Alt+M`), Auto-Read Aloud (`Alt+S`), Escape-to-stop, ElevenLabs HD TTS with offline eSpeak NG fallback, and live SSE trace cards for routing tier, token cost, Plan Mode, Safety Gates, and rollbacks.

---

## Architecture (Think -> Decide -> Execute -> Observe)

```text
+------------------------------------------------------------------------------+
|  Clients:  Web Studio UI (http://127.0.0.1:8000)   |   Terminal CLI (cli.py) |
+------------------------------------+-----------------------------------------+
                                     |  Bearer Token + Host/Origin Guard (API)
                                     v
+------------------------------------------------------------------------------+
|                     ForgePilotAgent  (app/agent.py)                          |
|  1. Slash Commands: /plan  /approve  /dry-run  /rollback  /memory  /forget   |
|  2. Prompt Assembly: SkillPack + MEMORY.md + KV Memory + Top-3 Session Hits  |
|  3. ReAct Loop:      Think -> Decide -> Execute -> Observe                   |
+------------------+----------------------------------------+------------------+
                   |                                        |
                   v                                        v
+---------------------------------------+  +-----------------------------------+
|  ModelRouter (app/llm/router.py)      |  | Safety & Recovery Pipeline        |
|  - Complexity: easy | medium | hard   |  | - SafetyGate (READ/WRITE/DANGER)  |
|  - Providers: Anthropic, OpenAI,      |  | - Dry-Run Unified Diff Preview    |
|    Gemini, OpenAI-Compatible, Local   |  | - CheckpointManager (/rollback)   |
|  - Auto-Failover & Ensemble Synthesis |  | - Workspace + .git Write Guard    |
|  - Token & USD Cost Logger (usage.py) |  +-----------------+-----------------+
+---------------------------------------+                    |
                                                             v
+------------------------------------------------------------------------------+
|           Self-Discovering ToolRegistry  (app/tools/registry.py)             |
|  Built-in Auto-Discovered: dev_tools | media_tools | content_tools | workflow|
|  External Dynamic (MCP):   mcp__<server>__<tool> via stdio / HTTP JSON-RPC   |
|  Optional Docker Sandbox:  docker run --rm --network=none --read-only ...    |
+------------------------------------+-----------------------------------------+
                                     |
                                     v
+------------------------------------------------------------------------------+
|  Storage & Memory: SQLite (sessions, messages, tasks, memory, workflows,     |
|  usage_log) + MEMORY.md + TF-IDF Hybrid Search (last 20 sessions)            |
+------------------------------------------------------------------------------+
```

---

## Security Defaults

- **Loopback-only binding**: Defaults to `127.0.0.1:8000` (never `0.0.0.0`).
- **Mandatory API Access Token**: Every `/api/*` endpoint requires `FORGEPILOT_ACCESS_TOKEN`. The server refuses to start without a non-empty token.
- **Host & Origin Enforcement**: No wildcard CORS. Unknown `Host` headers and foreign `Origin` headers are rejected with `403 Forbidden`.
- **`.git` Write & Upload Protection**: `Settings.resolve_write_path` blocks writes and uploads to any `.git` path (any letter case, including via symlinks) across `write_file`, uploads, and all media/content write tools.
- **Hardened `git_status_diff`**: Runs with `-c core.fsmonitor=false` and audits `.git/config` via `--no-includes` allow-list.
- **Safe `/api/files/raw` Serving**: HTML, SVG, JS, and XML are served as `application/octet-stream` attachments with `X-Content-Type-Options: nosniff` and `Content-Security-Policy: sandbox; default-src 'none'; script-src 'none'`.
- **Opt-In Shell Execution**: `run_shell` is disabled by default (`FORGEPILOT_ENABLE_SHELL=false`), including inside workflows. When opted in, API keys and secrets are stripped via `bash --noprofile --norc -c`, and optional container isolation is available via `FORGEPILOT_DOCKER_SANDBOX=true`.
- **Chunked 100 MB Upload Limit**: `/api/files/upload` streams in 1 MiB chunks and aborts with `413 Payload Too Large` immediately upon exceeding 100 MB.

---

## Setup Steps

```bash
# 1. Create virtual environment and install dependencies
python3 -m venv .venv
./.venv/bin/pip install -r requirements.txt

# 2. Configure environment variables
cp .env.example .env
python3 -c "import secrets; print('FORGEPILOT_ACCESS_TOKEN=' + secrets.token_urlsafe(32))" >> .env
# Add one or more provider keys (ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY, OPENAI_COMPAT_BASE_URL)

# 3. Start Web Studio (binds strictly to 127.0.0.1:8000)
chmod +x run.sh
./run.sh

# Or launch the interactive Terminal CLI
./.venv/bin/python3 cli.py
```

Open `http://127.0.0.1:8000` in your browser and unlock with your `FORGEPILOT_ACCESS_TOKEN`.

---

## Example `~/.agentsharp/config.json`

Create `~/.agentsharp/config.json` (or set `AGENTSHARP_CONFIG=/path/to/config.json`). **Never put raw API keys in `config.json`** — only reference environment variable names via `api_key_env`:

```json
{
  "models": {
    "anthropic": "claude-sonnet-5-6",
    "openai": "gpt-6.2-sol",
    "gemini": "gemini-helium",
    "openai_compat": "llama3.2"
  },
  "providers": {
    "anthropic": { "api_key_env": "ANTHROPIC_API_KEY" },
    "openai": { "api_key_env": "OPENAI_API_KEY" },
    "gemini": { "api_key_env": "GEMINI_API_KEY" },
    "openai_compat": {
      "base_url": "http://127.0.0.1:11434/v1",
      "model": "qwen2.5-coder:14b",
      "api_key_env": "OPENAI_COMPAT_API_KEY"
    }
  },
  "routing": {
    "fallback_order": ["anthropic", "openai", "gemini", "openai_compat"],
    "tiers": {
      "anthropic": {
        "easy": "claude-haiku-5-5",
        "medium": "claude-sonnet-5-6",
        "hard": "claude-opus-5-6"
      },
      "openai": {
        "easy": "gpt-6-luna",
        "medium": "gpt-6.2-sol",
        "hard": "gpt-6.3-astra"
      },
      "gemini": {
        "easy": "gemini-3.5-flash-lite",
        "medium": "gemini-helium",
        "hard": "gemini-4-carbon"
      }
    }
  },
  "sandbox": {
    "docker": false,
    "docker_image": "python:3.12-slim"
  },
  "mcp_servers": {
    "github": {
      "transport": "stdio",
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-github"],
      "pass_env": ["GITHUB_PERSONAL_ACCESS_TOKEN"],
      "permission": "WRITE",
      "enabled": false
    },
    "filesystem": {
      "transport": "stdio",
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "./workspace"],
      "permission": "READ",
      "enabled": false
    }
  }
}
```

---

## Commands Reference

| Command | Works In | Description |
| --- | --- | --- |
| `/plan <task>` | Web UI & CLI | Generates an execution plan with complexity & candidate files; pauses for approval |
| `/approve` | Web UI & CLI | Approves the queued `/plan` and grants session `WRITE` permission |
| `/dry-run <task>` | Web UI & CLI | Shows unified file diffs and tool previews without modifying disk |
| `/rollback` | Web UI & CLI | Restores workspace files to the last automatic pre-write checkpoint |
| `/memory [query]` | Web UI & CLI | Views `MEMORY.md` + saved facts, or runs TF-IDF hybrid search over the last 20 sessions |
| `/forget [key\|all]` | Web UI & CLI | Deletes one saved memory key or clears all SQLite KV memory entries |
| `/usage` | Web UI & CLI | Displays session prompt/completion tokens, call count, and estimated USD cost |
| `/mcp` | CLI (API: `POST /api/mcp/connect`) | Connects configured MCP servers and registers discovered tools dynamically |
| `/mode <provider>` | CLI | Switches router mode (`auto`, `anthropic`, `openai`, `gemini`, `openai_compat`, `ensemble`) |
| `/help` / `/exit` | CLI | Prints command reference or exits with final session cost summary |

---

## Test Results & Coverage Proof

Run the exact GitHub Actions CI suite locally (`.github/workflows/ci.yml`):

```bash
python3 -m compileall -q app cli.py tests
./.venv/bin/pytest -v -W default
```

Latest verified run (**46 passed, 0 failed, 0 warnings**) with **93% total statement coverage** across new & upgraded v2 modules (and **100%** on `app/llm/router.py`):

| Module | Statements | Missed | Coverage |
| --- | ---: | ---: | ---: |
| `app/llm/router.py` | 173 | 0 | **100%** |
| `app/tools/registry.py` | 97 | 3 | **97%** |
| `app/checkpoints.py` | 77 | 5 | **94%** |
| `app/memory_store.py` | 145 | 8 | **94%** |
| `app/llm/usage.py` | 28 | 2 | **93%** |
| `app/agent.py` | 209 | 22 | **89%** |
| `app/planner.py` | 47 | 5 | **89%** |
| `app/safety.py` | 88 | 10 | **89%** |
| `app/mcp_client.py` | 127 | 17 | **87%** |
| **Total (v2 Modules)** | **991** | **72** | **93%** |

---

## 2-Minute Demo Script

```bash
# 0:00 — Verify zero-warning test suite
./.venv/bin/pytest -v -W default

# 0:25 — Launch interactive terminal CLI (works offline or with API keys)
./.venv/bin/python3 cli.py --mode auto

# 0:40 — Inspect persistent memory & project rules loaded from MEMORY.md
agent#> /memory

# 0:55 — Generate a reviewable execution plan before touching code
agent#> /plan Refactor projects/app.py and add input validation

# 1:10 — Preview exact unified diffs without mutating disk
agent#> /dry-run Update projects/app.py with input validation

# 1:25 — Approve plan & execute with automatic pre-write checkpoint + usage report
agent#> /approve

# 1:40 — Demonstrate instant one-command recovery
agent#> /rollback

# 1:50 — Check cumulative token usage & USD cost, then exit
agent#> /usage
agent#> /exit
```
