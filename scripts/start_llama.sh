#!/usr/bin/env bash
# Launch llama-server with a fixed 4096-token context on a 4 GB VRAM GPU.
#
# The KV cache stays constant for the whole conversation (the SGF proxy never
# sends more than MAX_CONTEXT_TOKENS ~3600 tokens), so a quantised KV cache is
# roughly 12-25 MB regardless of how many turns are stored in SGF memory.
#
# Override any value with an environment variable, e.g.:
#   SGF_MODEL=./models/other.gguf SGF_LLAMA_PORT=8081 ./scripts/start_llama.sh
set -euo pipefail

MODEL="${SGF_MODEL:-./models/gemma-4-E2B-it-Q4_K_M.gguf}"
CTX="${SGF_CTX:-4096}"
PORT="${SGF_LLAMA_PORT:-8080}"
BIN="${LLAMA_SERVER_BIN:-llama-server}"

if ! command -v "$BIN" >/dev/null 2>&1; then
  echo "error: '$BIN' not found on PATH (set LLAMA_SERVER_BIN=/path/to/llama-server)" >&2
  exit 1
fi

if [[ ! -f "$MODEL" ]]; then
  echo "error: model not found: $MODEL" >&2
  echo "       download a GGUF or set SGF_MODEL=/path/to/model.gguf" >&2
  exit 1
fi

echo "llama-server: model=$MODEL ctx=$CTX port=$PORT (4 GB VRAM profile)"

# -ngl 99        : offload every layer
# -fa on         : flash attention
# -ctk/-ctv q8_0 : quantised KV cache (keeps the 4096-token cache tiny)
# --cache-reuse  : retain reusable prompt prefixes between requests
exec "$BIN" \
  -m "$MODEL" \
  -c "$CTX" \
  -ngl 99 \
  -fa on \
  -ctk q8_0 -ctv q8_0 \
  --cache-reuse 256 \
  -np 1 \
  --port "$PORT" \
  "$@"
