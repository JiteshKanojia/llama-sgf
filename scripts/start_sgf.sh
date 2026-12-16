#!/usr/bin/env bash
# Start the SGF memory proxy on http://127.0.0.1:8090.
set -euo pipefail

cd "$(dirname "$0")/.."
export SGF_PROXY_HOST="${SGF_PROXY_HOST:-127.0.0.1}"
export SGF_PROXY_PORT="${SGF_PROXY_PORT:-8090}"

exec python -m uvicorn sgf_local.server:app \
  --host "$SGF_PROXY_HOST" \
  --port "$SGF_PROXY_PORT" \
  --log-level info
