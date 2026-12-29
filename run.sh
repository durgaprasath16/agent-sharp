#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec ./.venv/bin/uvicorn app.main:app --host "${FORGEPILOT_HOST:-0.0.0.0}" --port "${FORGEPILOT_PORT:-8000}"
