#!/usr/bin/env bash
# Build and run the dataflow design + testbench natively (g++), without Vitis.
#   bash dataflow/scripts/build_native.sh                      # per-layer check, 10 golden images
#   bash dataflow/scripts/build_native.sh --n-acc 10000        # + full CIFAR-10 accuracy
#   bash dataflow/scripts/build_native.sh --threaded           # bounded FIFOs, one thread per process
#   bash dataflow/scripts/build_native.sh --fifo-search        # minimum deadlock-free skip FIFO depths
# Regenerates dataflow/src/df_weights.h first if it is missing. Extra args go to the testbench.
set -euo pipefail
repo="$(cd "$(dirname "$0")/../.." && pwd)"
out="$repo/dataflow/build/native"
mkdir -p "$out"
py="$repo/.venv/bin/python"; [ -x "$py" ] || py=python3
[ -f "$repo/dataflow/src/df_weights.h" ] || "$py" "$repo/dataflow/python/export_layers.py"
g++ -O2 -std=c++17 -pthread -Wall -Wno-unknown-pragmas -Wno-unused-label -DDF_NATIVE \
    -I "$repo/dataflow/native" \
    "$repo/dataflow/src/df_top.cpp" "$repo/dataflow/tb/tb_dataflow.cpp" -o "$out/tb_dataflow"
"$out/tb_dataflow" "$repo/data" "$@"
