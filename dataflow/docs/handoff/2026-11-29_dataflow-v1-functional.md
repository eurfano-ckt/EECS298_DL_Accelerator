# Dataflow track — session handoff — 2026-11-29 — df_v1: layer-pipelined ResNet-8, functional

**Author / driver:** Malak (with Claude)  
**Tools:** UCI HPC3 (Rocky 9.7), g++ 11.5.0, Python 3.13.9 + repo `.venv` (numpy 2.5.4). **No Vitis**, so nothing synthesized. Target (for later) `xck26-sfvc784-2LV-c`, 100 MHz, Vitis HLS 2023.2  
**Branch / commit:** `malak/dev` (local, from `main` @ `213d756`), not committed yet

## TL;DR
Started a separate dataflow architecture in `dataflow/`: one engine per layer, 18 processes connected by FIFOs.
It's float, so it compares directly with the team's v0. Natively it matches PyTorch per layer (≤1.05e-5) and gets
**0.8614** on all 10k test images. A new threaded checker with bounded FIFOs shows it doesn't deadlock, and it
measured the minimum residual FIFO depths (1535 / 1024 / 1024). The model predicts about 209K cycles/image
(about 478 images/s, about 600× v0's throughput) at about 425 DSP. **Next:** run `dataflow/scripts/df_v1.tcl`
in Vitis 2023.2 (csynth, then a 2-image cosim) and work through DESIGN.md §5.

## Tasks done
- [x] Folder `dataflow/` with its own src/tb/scripts/docs/results/handoff. Nothing outside it was changed.
- [x] `python/export_layers.py`: per-layer weight arrays `[Cout][K*K][Cin]` from the committed `weights.bin`; bit-exact round trip checked.
- [x] `src/`: `conv_layer` template (line buffer, SIMD×PE MAC with og innermost, adder tree), `dup_stream`, `add_relu`, `load`, `pool_fc`, `store`, DATAFLOW top `df_top(in, out, n_images)`.
- [x] `native/hls_stream.h`: g++ stand-in for `hls::stream`, with a sequential mode (like csim) and a threaded mode with bounded FIFOs and deadlock detection.
- [x] `tb/tb_dataflow.cpp`: per-layer golden check through value taps, accuracy, `--threaded`, `--fifo NAME=D`, `--fifo-search`.
- [x] `python/balance.py`: cycle/DSP/BRAM model + SIMD/PE search; generated `src/df_config.h` for a 500-DSP budget.
- [x] `scripts/df_v1.tcl` for Vitis (untested); docs `README.md`, `docs/DESIGN.md`, `results/README.md`.

## Experiments
| ID | Change / variant | Result | Verdict |
|----|------------------|--------|---------|
| E1 | `export_layers.py` | 20 arrays, 77,706 values, bit-exact vs weights.bin | worked |
| E2 | `balance.py --sweep` (model) | interval 1.20M → 326K → 209K → 161K → 139K cycles/image at 100/300/500/750/900 DSP; stops improving at 139K above about 850 DSP | the model says per-pixel overhead, not DSPs, is the limit (DESIGN.md §4) |
| E3 | df_v1 native, sequential, 10 golden images | per-layer max err ≤ 1.05e-5 (worst s3_conv2/s3_out), logits 7.6e-6, all value counts right, PASS, 6 s | worked on the first build |
| E4 | `--threaded`, first try | every stream "blocked" right away: false deadlock | **shim bug 1:** threads were started while processes were still being registered, so `load` blocked on its full FIFO before its consumer existed. Fix: register all, then start all |
| E5 | `--threaded`, second try | false deadlock again (active=18, blocked=18 in a debug trace) | **shim bug 2:** a woken thread still counted as blocked until it got the lock back. Fix: the waking side clears the flag and decrements the count |
| E6 | `--threaded` after fixes, skip depth 4096 | same errors as E3, PASS, 11 s | worked |
| E7 | `--threaded --fifo s1_skip=2` (negative test) | DEADLOCK: `dup1` writer blocked on full `s1_skip`, `s1_a`… readers empty | worked: the checker detects a real deadlock |
| E8 | `--fifo-search` (2 images), run twice | s1_skip **1535**, s2_skip **1024**, s3_skip **1024**, identical both runs, 32 s | worked; matches the hand analysis (3 input rows; 2 shortcut output rows) |
| E9 | depths set to 2048/1280/1280; `--threaded`; then `--n-acc 10000` sequential | PASS; **acc 0.8614** (10,000 images, 3 min 14 s) | worked; final df_v1 state |

## What worked
- Putting the output-channel group innermost in the MAC loop, so the float accumulator dependency spans OG iterations. This removes v0's II=4 problem on paper; still needs csynth to confirm.
- Per-layer debug taps (layer, image, c, h, w, value): the HWC streams can still be checked against the CHW golden files layer by layer.
- Threaded native check: in seconds, and without Vitis, it answers "does this FIFO depth deadlock?" (see DESIGN.md §3 for why that's exact).

## What didn't work (and why)
- Two bugs in my own threaded shim (E4, E5) gave false deadlocks. Both are fixed, and E7 confirms that real deadlocks are still caught.
- Nothing about synthesis is known yet: the pragmas (partitioning of argument ROMs, `DEPENDENCE distance=OG`, template params in pragma factors, the DATAFLOW structure) are written for 2023.2 but have never been through csynth.

## Decisions made
- **Separate folder, separate docs and logs**, at the user's request, so the team's main line isn't disturbed. Shared `data/` is read-only from here.
- **Float for df_v1**, so it uses the same golden vectors and compares directly with v0. Fixed-point comes later.
- **Per-layer weight ROMs generated from the committed `weights.bin`**, not by re-running `export.py`, which isn't reproducible across machines (see `docs/handoff/2026-11-28_repo-review-malak.md` E2).
- **500-DSP budget for df_v1:** the estimated BRAM (~234 + FIFOs) still fits under 288; 750+ DSP probably doesn't fit in float.
- **Skip FIFO depths 2048 / 1280 / 1280** = measured minimum + margin (DESIGN.md §3).
- `df_weights.h` (1.2 MB, generated) will be committed so Vitis users don't need Python; `build_native.sh` regenerates it if it's missing.

## Open issues / blockers
- No Vitis on HPC3: the first csynth/cosim must happen on a teammate's machine or after installing Vitis.
- The BRAM estimate in float is tight (rough model: 234 + ~10 of 288).
- The `balance.py` constants (pipeline depth, loop overheads) are guesses until csynth/cosim.

## Next steps
1. Vitis 2023.2: `vitis_hls -f dataflow/scripts/df_v1.tcl` (csim + csynth), then `STEPS="csynth cosim"` (together) with 2 images. Exact Windows commands are in the section "How to run df_v1 in Vitis" below. Check DESIGN.md §5 in order, fill the df_v1 row in `dataflow/results/README.md`, then tag `df_v1_float`.
2. Calibrate `balance.py` with the real per-layer numbers.
3. df_v2: remove the per-pixel overhead (wider streams, fold INIT into MAC, flatten COL×MAC). The model says this is the current limit.
4. Fixed-point (shared with the main line's quantization work).

## How to run df_v1 in Vitis (Ellris's setup: Windows, Vitis HLS 2023.2 in `N:\Xilinx`)
From the repo root, in a normal Command Prompt or PowerShell. Replace `N:\Xilinx` with your install folder.
```powershell
git fetch origin
git checkout malak/dev
# data/vectors/*.bin must exist (they do if you ran python python/export.py before).
# If `git status` then shows data/weights/* modified: git checkout -- data/weights/

# 1) C simulation (~seconds): expect the per-layer table and PASS, same as the native build
cmd /c "set STEPS=csim&& N:\Xilinx\Vitis_HLS\2023.2\bin\vitis_hls.bat -f dataflow/scripts/df_v1.tcl"

# 2) Synthesis (expect minutes, not v0's 15 s: 18 hardware blocks)
cmd /c "set STEPS=csynth&& N:\Xilinx\Vitis_HLS\2023.2\bin\vitis_hls.bat -f dataflow/scripts/df_v1.tcl"

# 3) Co-simulation, 2 images. It must run TOGETHER with csynth, because the script resets the solution on every run
cmd /c "set STEPS=csynth cosim&& N:\Xilinx\Vitis_HLS\2023.2\bin\vitis_hls.bat -f dataflow/scripts/df_v1.tcl"
```
**Where the results are:**
- `dataflow/build/df_v1/solution/syn/report/df_top_csynth.rpt` (top level).
- One `*_csynth.rpt` per conv instance, in the same folder.
- `vitis_hls.log` in the repo root.

**Please send back** (or copy into `dataflow/results/df_v1/`, as was done for v0):
- the two reports above;
- any ERROR/WARNING lines from the log, especially about DATAFLOW, ARRAY_PARTITION or DEPENDENCE.

The things to check, in order, are in `dataflow/docs/DESIGN.md` §5. The script is untested, so pragma errors on the first csynth run are possible.

**After the Vitis run (Ellris), fill in every TBD.** Everything Vitis measures is still TBD on purpose:
- Slides, `dataflow/docs/slides/resnet8_optimizations.pptx`:
  - slide 15 "Results: hardware", df_v1 row: time/image, images/s, speedup vs v0, LUT, FF, DSP, BRAM_18K, and whether 100 MHz is met;
  - slide 16 "Results: accuracy", the "On the FPGA (co-simulation)" line.
- `dataflow/results/README.md`: replace the df_v1 "model only" row with the csynth/cosim numbers.
- Time/image for the pipeline = cycles between consecutive finished images in the 2-image cosim (the interval), at 10 ns per cycle.
- The "df mixed precision" row stays TBD until the fixed-point HLS version exists.

## How to reproduce the native results (from the repo root, after `python python/export.py`)
```bash
source .venv/bin/activate
python dataflow/python/export_layers.py
python dataflow/python/balance.py --dsp-budget 500 --write
bash dataflow/scripts/build_native.sh                    # E3: PASS
bash dataflow/scripts/build_native.sh --threaded         # E9: PASS (no deadlock)
dataflow/build/native/tb_dataflow data --fifo-search     # E8: 1535 / 1024 / 1024
dataflow/build/native/tb_dataflow data --n-acc 10000     # E9: acc 0.8614
```
