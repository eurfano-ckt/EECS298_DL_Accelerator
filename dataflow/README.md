# Dataflow ResNet-8 (layer-pipelined accelerator), side track

A second accelerator architecture for the same ResNet-8. It is kept **completely separate** from the team's
main line (`hls/`, `python/`, `results/`, `docs/handoff/`), so neither one gets in the other's way.

| | Team main line (`hls/`) | This folder (`dataflow/`) |
|---|---|---|
| Architecture | ONE shared conv engine, layers run one after another | ONE ENGINE PER LAYER, all layers run at once, connected by FIFOs (`#pragma HLS DATAFLOW`) |
| Optimizes for | resources / latency of one image | throughput (images per second) |
| Feature maps | 3 full on-chip buffers (90 BRAM_18K in v0) | streamed; only line buffers + 3 residual skip FIFOs |
| Weights | one flat ROM `RESNET8_PARAMS` | one ROM per layer, partitioned for that layer's parallelism |

Same model, part (`xck26-sfvc784-2LV-c`), clock (100 MHz), Vitis version (2023.2), weights and golden
vectors as the main line, so results can go side by side.

**Start here:** the newest log in [`docs/handoff/`](docs/handoff/README.md), then [`docs/DESIGN.md`](docs/DESIGN.md).

## Status (2026-11-30)
- **df_v1 (float) synthesized** (teammate's Vitis 2023.2 run): 3.72 ms/image (~269 images/s, ~336× v0), meets
  100 MHz, but **352 BRAM_18K of 288** and five layers at II=2. Details: `docs/DESIGN.md` §7.
- **df_v1b** (float, OG ≥ 8 config): fixes the II=2 layers; model says 232K cycles/image (−38%). Still too big in float.
- **df_v2** (fixed point, mixed precision, packed weights): fixes the memory; model says ~112 BRAM and 221K
  cycles/image. Verified natively: **bit-exact** with the Python quantization model on all 10k test images,
  accuracy **0.8494**. Not synthesized yet: run `scripts/df.tcl` with `VARIANT=df_v2`.

## Layout
```
dataflow/
  src/        df_v1/v1b (float): df_top.cpp, df_layers.h, df_types.h, df_weights.h (GENERATED),
                df_config.h (df_v1, GENERATED) / df_config_v1b.h (df_v1b + df_v2, GENERATED)
              df_v2 (fixed): df2_top.cpp, df2_layers.h, df2_types.h, df2_qparams.h (GENERATED)
              df_fifo.h (FIFO depths, all variants)
  tb/         tb_dataflow.cpp (float): golden per-layer check, accuracy, threaded deadlock check, FIFO search
              tb_df2.cpp (fixed): bit-exact per-layer + logits vs the Python model; df2_ref.h (GENERATED)
  native/     hls_stream.h: g++ stand-in for Vitis's hls::stream (native builds only)
  python/     export_layers.py (weights -> df_weights.h), balance.py (cycle model + SIMD/PE search)
  scripts/    build_native.sh (g++, VARIANT=df_v1|df_v1b|df_v2), df.tcl (Vitis, any variant), df_v1.tcl (as synthesized)
  results/    results table, df_v1/ (csynth report), estimates/ (model JSON)
  quant/      mixed-precision study (qsim.py, study.py, results/*.json) + export_fixed.py (-> df_v2 headers)
  docs/       DESIGN.md, handoff/ (this track's session logs), slides/ (overview deck)
```

## Commands (from the repo root)
Needs `data/vectors/*.bin` (run `python python/export.py` once; see the top-level README).
```bash
python dataflow/python/export_layers.py                # per-layer weight header (bit-exact copy of weights.bin)
python dataflow/python/balance.py --sweep               # model: throughput vs DSP budget
python dataflow/python/balance.py --check-v1            # model vs the df_v1 csynth, per layer
python dataflow/python/balance.py --dsp-budget 500 --write   # pick SIMD/PE per layer -> src/df_config_v1b.h
python dataflow/python/balance.py --config v1b --precision mixed   # cost of df_v2
python dataflow/quant/export_fixed.py --ref-all         # df_v2 headers + qsim integer references (~1 min)

bash dataflow/scripts/build_native.sh                   # per-layer check, 10 golden images (~6 s)
bash dataflow/scripts/build_native.sh --n-acc 10000     # + full accuracy (~3 min)
bash dataflow/scripts/build_native.sh --threaded        # bounded FIFOs, one thread per process: deadlock check
bash dataflow/scripts/build_native.sh --fifo-search     # minimum deadlock-free skip FIFO depths (~30 s)
bash dataflow/scripts/build_native.sh --threaded --fifo s1_skip=1000   # try a depth

VARIANT=df_v1b bash dataflow/scripts/build_native.sh   # float, OG >= 8 config
VARIANT=df_v2 bash dataflow/scripts/build_native.sh    # fixed point: bit-exact vs qsim, per layer (~10 s)
VARIANT=df_v2 bash dataflow/scripts/build_native.sh --n-acc 10000   # + exact logits on all 10k (~5 min)

VARIANT=df_v2 vitis_hls -f dataflow/scripts/df.tcl      # csim + csynth; Windows commands: docs/handoff/2026-11-30_csynth-fixes-v1b-v2.md
```

## Rules for this folder
- Don't edit files outside `dataflow/`. Shared inputs (`data/weights/*`, `data/vectors/*`) are read-only here.
- Each session adds a log to `dataflow/docs/handoff/` (same format as the team's).
- Each variant (df_v1, df_v2, ...) gets a Tcl script, a row in `results/README.md`, and a git tag `df_vN_...`.
