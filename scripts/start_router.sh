#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
server="${LLAMA_SERVER:-models/qwen3vl/bin/llama-server}"
weights=models/qwen35/Qwen3.5-0.8B-Q4_0.gguf
[[ -x "$server" ]] || { echo 'Set LLAMA_SERVER or run bash scripts/build_llama_cpp.sh' >&2; exit 1; }
[[ -f "$weights" ]] || { echo 'Run python -m b_recall setup --backend router' >&2; exit 1; }
args=()
if [[ "${1:-}" == "--vision" ]]; then
    projector=models/qwen35/mmproj-F16.gguf
    [[ -f "$projector" ]] || { echo 'Run python -m b_recall setup --backend photo-qa' >&2; exit 1; }
    args=(--mmproj "$projector" --no-mmproj-offload)
fi
exec "$server" "${args[@]}" -m "$weights" -a qwen35-router --host 127.0.0.1 --port 18085 -c 4096 \
    -t "${THREADS:-4}" -np 1 -ngl 0 --jinja --reasoning off --no-ui
