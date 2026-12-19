#!/usr/bin/env bash
# Build only the local CPU server from the pinned llama.cpp b13401 release.
set -euo pipefail
cd "$(dirname "$0")/.."
commit=e9be3d8f6701ee7ef1989ebaa337639817f68d2d
root="models/qwen35"
src="$root/llama.cpp-$commit"
mkdir -p "$root/bin"
if [[ ! -f "$src/CMakeLists.txt" ]]; then
    archive="$root/llama.cpp-$commit.tar.gz"
    curl --fail --location --retry 3 "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$commit" -o "$archive"
    echo "497b91b547462b371d39fad300e33af49335d531829a2ea62d4df310f919cccb  $archive" | sha256sum -c -
    tar -xzf "$archive" -C "$root"
    rm "$archive"
fi
cmake -S "$src" -B "$src/build-cpu" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
    -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_METAL=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON -DBUILD_SHARED_LIBS=OFF \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_NUMBER=13401 -DLLAMA_BUILD_COMMIT="$commit"
cmake --build "$src/build-cpu" --parallel "${JOBS:-4}" --target llama-server
install -m 755 "$src/build-cpu/bin/llama-server" "$root/bin/llama-server"
"$root/bin/llama-server" --version
