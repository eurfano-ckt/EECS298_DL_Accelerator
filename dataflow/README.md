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

## Status (2026-11-29)
- **df_v1 (float) is functionally verified natively (g++):** per-layer max error ≤ 1.05e-5 vs PyTorch,
  **CIFAR-10 accuracy 0.8614** (= PyTorch = v0), and no deadlock with the chosen FIFO depths (threaded check).
- **Not synthesized yet** (no Vitis where it was written). Every resource/latency number so far is from the
  model in `python/balance.py`: about 209K cycles/image (≈478 images/s, ≈600× v0's throughput) at about 425 DSP.
  These are predictions until csynth/cosim confirm them.

## Layout
```
dataflow/
  src/        df_top.cpp (top + DATAFLOW region), df_layers.h (conv / dup / add templates),
              df_types.h (number types), df_config.h (per-layer SIMD/PE, GENERATED),
              df_fifo.h (FIFO depths), df_weights.h (per-layer weights, GENERATED)
  tb/         tb_dataflow.cpp: golden per-layer check, accuracy, threaded deadlock check, FIFO search
  native/     hls_stream.h: g++ stand-in for Vitis's hls::stream (native builds only)
  python/     export_layers.py (weights -> df_weights.h), balance.py (cycle model + SIMD/PE search)
  scripts/    build_native.sh (g++), df_v1.tcl (Vitis 2023.2, untested)
  results/    results table for dataflow variants
  quant/      mixed-precision fake-quantization study (qsim.py, study.py, results/*.json)
  docs/       DESIGN.md, handoff/ (this track's session logs), slides/ (overview deck; Vitis numbers TBD)
```

## Commands (from the repo root)
Needs `data/vectors/*.bin` (run `python python/export.py` once; see the top-level README).
```bash
python dataflow/python/export_layers.py                # per-layer weight header (bit-exact copy of weights.bin)
python dataflow/python/balance.py --sweep               # model: throughput vs DSP budget
python dataflow/python/balance.py --dsp-budget 500 --write   # pick SIMD/PE per layer -> src/df_config.h

bash dataflow/scripts/build_native.sh                   # per-layer check, 10 golden images (~6 s)
bash dataflow/scripts/build_native.sh --n-acc 10000     # + full accuracy (~3 min)
bash dataflow/scripts/build_native.sh --threaded        # bounded FIFOs, one thread per process: deadlock check
bash dataflow/scripts/build_native.sh --fifo-search     # minimum deadlock-free skip FIFO depths (~30 s)
bash dataflow/scripts/build_native.sh --threaded --fifo s1_skip=1000   # try a depth

vitis_hls -f dataflow/scripts/df_v1.tcl                 # csim + csynth (UNTESTED); Windows commands: docs/handoff/2026-11-29_dataflow-v1-functional.md
```

## Rules for this folder
- Don't edit files outside `dataflow/`. Shared inputs (`data/weights/*`, `data/vectors/*`) are read-only here.
- Each session adds a log to `dataflow/docs/handoff/` (same format as the team's).
- Each variant (df_v1, df_v2, ...) gets a Tcl script, a row in `results/README.md`, and a git tag `df_vN_...`.
