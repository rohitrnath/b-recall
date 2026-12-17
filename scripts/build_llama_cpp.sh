#!/usr/bin/env bash
# Builds the pinned llama.cpp (b13401, commit e9be3d8) CPU-only server used by the optional Qwen3-VL backend.
# Usage: scripts/build_llama_cpp.sh [models_dir]   (needs git, cmake>=3.14, a C++17 compiler)
set -eo pipefail
MODELS="models"; if [ $# -ge 1 ]; then MODELS="$1"; fi
TAG=b13401
COMMIT=e9be3d8f6701ee7ef1989ebaa337639817f68d2d
SRC="$(pwd)/models/qwen3vl/llama.cpp-src"; if [ -n "$LLAMA_CPP_SRC" ]; then SRC="$LLAMA_CPP_SRC"; fi
if [ ! -d "$SRC/.git" ]; then git clone --depth 1 --branch "$TAG" https://github.com/ggml-org/llama.cpp "$SRC"; fi
test "$(git -C "$SRC" rev-parse HEAD)" = "$COMMIT" || { echo "llama.cpp checkout is not $COMMIT"; exit 1; }
cmake -S "$SRC" -B "$SRC/build-cpu" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_METAL=OFF \
  -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DBUILD_SHARED_LIBS=OFF
cmake --build "$SRC/build-cpu" -j"$(nproc)" --target llama-server llama-mtmd-cli
mkdir -p "$MODELS/qwen3vl/bin"
cp "$SRC/build-cpu/bin/llama-server" "$SRC/build-cpu/bin/llama-mtmd-cli" "$MODELS/qwen3vl/bin/"
"$MODELS/qwen3vl/bin/llama-server" --version
