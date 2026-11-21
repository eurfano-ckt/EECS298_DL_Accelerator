#!/usr/bin/env bash
# Build and run the HLS kernel + testbench natively, without Vitis (Linux/macOS/WSL/Git Bash).
#   bash hls/scripts/build_native.sh [--n-golden N] [--n-acc N]
# Uses g++ if available, otherwise clang from the 'ziglang' pip package.
set -euo pipefail
repo="$(cd "$(dirname "$0")/../.." && pwd)"
out="$repo/hls/build/native"
mkdir -p "$out"
srcs=("$repo/hls/src/resnet8.cpp" "$repo/hls/tb/tb_resnet8.cpp")
if command -v g++ >/dev/null; then
    g++ -O2 -std=c++17 -Wno-unknown-pragmas "${srcs[@]}" -o "$out/tb_resnet8"
else
    py="$repo/.venv/bin/python"; [ -x "$py" ] || py="$repo/.venv/Scripts/python"; [ -x "$py" ] || py=python
    "$py" -m ziglang c++ -O2 -std=c++17 -Wno-unknown-pragmas "${srcs[@]}" -o "$out/tb_resnet8"
fi
"$out/tb_resnet8" "$repo/data" "$@"
