#!/usr/bin/env bash
# Install the pinned CUDA build of llama.cpp and compile the WoI-RUA cache plugin.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    echo "Usage: ./tools/setup.sh"
    echo "Rebuild llama.cpp/{bin,cuda,src} on Linux x86-64. Stop the server first."
    exit 0
fi
[[ $# == 0 ]] || { echo "Usage: ./tools/setup.sh" >&2; exit 2; }

TAG=b13604
RELEASE=https://github.com/ggml-org/llama.cpp/releases/download/$TAG
SERVER=llama-$TAG-bin-ubuntu-cuda-12.8-x64.tar.gz
CUDA=cudart-llama-$TAG-bin-ubuntu-cuda-12.8-x64.tar.gz
SOURCE=llama-moe-cache.cpp

[[ $(uname -sm) == "Linux x86_64" ]] || { echo "Linux x86-64 is required" >&2; exit 1; }
for tool in curl g++ patch python3 sha256sum tar ldd grep; do
    command -v "$tool" >/dev/null || { echo "Please install: $tool" >&2; exit 1; }
done

python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))' || {
    echo "Python 3.10 or newer is required." >&2
    exit 1
}

check() { echo "$2  $1" | sha256sum --check --quiet --strict; }

fetch() { # file, url, sha256
    [[ -f $1 ]] && check "$1" "$3" && return
    echo "Downloading $(basename "$1")"
    curl -fL --retry 5 --retry-delay 2 -C - -o "$1.part" "$2"
    check "$1.part" "$3"
    mv "$1.part" "$1"
}

mkdir -p llama.cpp/download
cd llama.cpp
fetch download/$SERVER $RELEASE/$SERVER b77186bc392700b68f9311bb98b4b8ae6fdd4d204137d0604b86e8c51fd3b33f
fetch download/$CUDA $RELEASE/$CUDA 94bf11288e492c9150e781fda0fdda5f7f2ce565dd8fb1d6da6c86c8244ecee5
fetch download/source.tar.gz https://github.com/ggml-org/llama.cpp/archive/refs/tags/$TAG.tar.gz 8918b6e321dff37cea507e141cbf820de04e9f5faf8d021e11cde59b614da143

rm -rf bin cuda src
mkdir bin cuda src
tar -xzf download/$SERVER -C bin --strip-components=1
tar -xzf download/$CUDA -C cuda --strip-components=1
tar -xzf download/source.tar.gz -C src --strip-components=1
check src/src/$SOURCE 541a29b9bf87777c337d441e816c198e6c114465ec912f4c0fa50d843fe536d7

echo "Compiling the plugin"
patch -s -p1 -d src < ../tools/moe-cache.patch
g++ -std=c++17 -O2 -fPIC -shared -Isrc/src -Isrc/include -Isrc/ggml/include -Isrc/ggml/src \
    src/src/$SOURCE -o bin/woi-cache.so -Lbin -lllama -lggml -lggml-base -pthread
if ! deps=$(LD_LIBRARY_PATH=$PWD/bin:$PWD/cuda ldd -r bin/woi-cache.so 2>&1) ||
   grep -Eq 'undefined symbol|not found' <<< "$deps"; then
    echo "$deps" >&2
    echo "The plugin does not fit this build of llama.cpp" >&2
    exit 1
fi
LD_LIBRARY_PATH=$PWD/bin:$PWD/cuda bin/llama-server --version
echo "Ready. Next: python3 tools/download.py"
