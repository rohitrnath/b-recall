#!/usr/bin/env bash
# Both profiles use this local server for vision and optional text routing.
set -euo pipefail
cd "$(dirname "$0")/.."
server="${LLAMA_SERVER:-models/qwen35/bin/llama-server}"
weights=models/qwen35/Qwen3.5-0.8B-Q4_0.gguf
projector=models/qwen35/mmproj-F16.gguf
[[ -x "$server" ]] || { echo 'Set LLAMA_SERVER or run bash scripts/build_llama_cpp.sh' >&2; exit 1; }
[[ -f "$weights" && -f "$projector" ]] || { echo 'Run python -m b_recall setup' >&2; exit 1; }
[[ $# == 0 || ( $# == 1 && "$1" == --vision ) ]] || { echo 'Usage: bash scripts/start_router.sh [--vision]' >&2; exit 2; }
exec "$server" -m "$weights" --mmproj "$projector" --no-mmproj-offload -a qwen35-router \
    --host 127.0.0.1 --port 18085 -c 4096 -t "${THREADS:-4}" -np 1 -ngl 0 \
    --jinja --reasoning off --no-ui --no-warmup
