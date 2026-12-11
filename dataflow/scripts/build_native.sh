#!/usr/bin/env bash
# Build and run a dataflow variant + its testbench natively (g++), without Vitis.
#   bash dataflow/scripts/build_native.sh                      # df_v1 (float): per-layer check, 10 golden images
#   bash dataflow/scripts/build_native.sh --n-acc 10000        # + full CIFAR-10 accuracy
#   bash dataflow/scripts/build_native.sh --threaded           # bounded FIFOs, one thread per process
#   bash dataflow/scripts/build_native.sh --fifo-search        # minimum deadlock-free skip FIFO depths (df_v1/v1b)
#   VARIANT=df_v1b bash dataflow/scripts/build_native.sh       # float, OG >= 8 config (df_config_v1b.h)
#   VARIANT=df_v2  bash dataflow/scripts/build_native.sh       # fixed point; bit-exact vs qsim, per layer
#   VARIANT=df_v2  bash dataflow/scripts/build_native.sh --n-acc 10000   # + exact logits on all 10k
# Regenerates generated headers first if they are missing. Extra args go to the testbench.
set -euo pipefail
repo="$(cd "$(dirname "$0")/../.." && pwd)"
variant="${VARIANT:-df_v1}"
out="$repo/dataflow/build/native"
mkdir -p "$out"
py="$repo/.venv/bin/python"; [ -x "$py" ] || py=python3
flags=(-O2 -std=c++17 -pthread -Wall -Wno-unknown-pragmas -Wno-unused-label -DDF_NATIVE -I "$repo/dataflow/native")
case "$variant" in
  df_v1|df_v1b)
    [ -f "$repo/dataflow/src/df_weights.h" ] || "$py" "$repo/dataflow/python/export_layers.py"
    extra=(); [ "$variant" = df_v1b ] && extra=(-DDF_CFG_V1B)
    g++ "${flags[@]}" "${extra[@]}" "$repo/dataflow/src/df_top.cpp" "$repo/dataflow/tb/tb_dataflow.cpp" -o "$out/tb_$variant"
    "$out/tb_$variant" "$repo/data" "$@" ;;
  df_v2)
    cfg="$(sed -n 's/#define DF2_QCONFIG "\(.*\)"/\1/p' "$repo/dataflow/src/df2_qparams.h" 2>/dev/null || true)"
    q="$repo/dataflow/build/q"
    if [ -z "$cfg" ] || [ ! -f "$q/${cfg}_taps10.bin" ]; then
      "$py" "$repo/dataflow/quant/export_fixed.py" --ref-all
      cfg="$(sed -n 's/#define DF2_QCONFIG "\(.*\)"/\1/p' "$repo/dataflow/src/df2_qparams.h")"
    fi
    g++ "${flags[@]}" "$repo/dataflow/src/df2_top.cpp" "$repo/dataflow/tb/tb_df2.cpp" -o "$out/tb_df_v2"
    ref=(--taps "$q/${cfg}_taps10.bin"); [ -f "$q/${cfg}_logits10k.bin" ] && ref+=(--logits10k "$q/${cfg}_logits10k.bin")
    "$out/tb_df_v2" "$repo/data" "${ref[@]}" "$@" ;;
  *) echo "unknown VARIANT $variant (df_v1, df_v1b, df_v2)"; exit 1 ;;
esac
