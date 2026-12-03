# Dataflow track — session handoff — 2026-11-30 — First csynth results, OG fix (df_v1b) and fixed-point df_v2

**Author / driver:** Malak (with Claude)  
**Tools:** UCI HPC3, g++ 11.5.0, Python 3.13.9 + repo `.venv`. **No Vitis here.** The df_v1 csynth report came from a teammate (Vitis HLS 2023.2, `xck26-sfvc784-2LV-c`, 10 ns).  
**Branch / commit:** `malak/dev` @ `103c690` (+ this session's uncommitted work)

## TL;DR
df_v1's first csynth: it synthesizes and meets 100 MHz at 3.72 ms/image (~269 images/s, ~336× v0), but it has two problems:
- **BRAM is 352 of 288** (122%), so it doesn't fit;
- **five layers run at II=2**, about 2× slower than planned.

Both problems are fixed in C++ and verified natively:
- **df_v1b** (float): config change, OG ≥ 8. Predicted 232K cycles (−38%).
- **df_v2** (fixed point, mixed precision, packed weights): **bit-exact** with the Python quantization model on all 10k test images, at **84.94%** accuracy. Predicted ~112 BRAM and 221K cycles.

The slides now have before/after results. Estimates are marked `~`, and LUT/FF for df_v2 are TBD.

**Next:** someone with Vitis runs `VARIANT=df_v2` (and df_v1b) using the commands below, then replaces the estimates.

## Tasks done
- [x] Read the df_v1 csynth report. Saved it to `dataflow/results/df_v1/df_top_csynth.rpt`, and it's logged as E10 in `2026-11-29_dataflow-v1-functional.md`.
- [x] `python/balance.py` calibrated on the report:
  - new modes `--check-v1`, `--config`, `--precision`, `--json`;
  - II=1-only search;
  - writes `src/df_config_v1b.h`.
- [x] df_v1b: `df_top.cpp` picks `df_config_v1b.h` with `-DDF_CFG_V1B`. `df_config.h` stays as synthesized.
- [x] df_v2:
  - kernel in `src/df2_top.cpp`, `src/df2_layers.h`, `src/df2_types.h`;
  - generator `quant/export_fixed.py`, which writes `src/df2_qparams.h` and `tb/df2_ref.h`;
  - testbench `tb/tb_df2.cpp`.
- [x] `scripts/build_native.sh` takes `VARIANT=df_v1|df_v1b|df_v2`. New `scripts/df.tcl` runs any variant in Vitis. `df_v1.tcl` is unchanged.
- [x] Docs: `DESIGN.md` §7, `results/README.md` (df_v1 csynth row, plus df_v1b and df_v2 estimate rows), `README.md`, `quant/README.md`.
- [x] Slides, now 21:
  - slide 10's curve uses the calibrated model;
  - slide 11 says ≤1 DSP per 8-bit multiply-add (not 0.5);
  - new slide 15 "First synthesis";
  - new slide 16 "Fix 1";
  - new slide 17 "Fix 2";
  - slide 18 hardware table (filled);
  - new slide 19 "Before → after" with % change;
  - slide 20 accuracy (df_v2 measured in C++);
  - slide 21 roadmap.

## Experiments
| ID | Change / variant | Result | Verdict |
|----|------------------|--------|---------|
| E1 | BRAM rule vs the df_v1 csynth. Per bank, round the depth up to a power of two, then take the cheapest BRAM18 shape (512×36 … 16K×1) | Exact for all 7 3×3 convs (6/20/20/20/36/68/132). The 1×1 shortcuts come out 2 vs 5 and 5 vs 8 (+3 each, from something outside the weights and line buffer) | Worked. The rule is in `balance.py` (`bram18`, `BRAM_1X1_EXTRA`) |
| E2 | Where the csynth min/max interval comes from | `READ_ROWS` has `LOOP_TRIPCOUNT min=1 max=2`. The true value is the min for stride-1 layers and the max for stride-2. So the true df_v1 interval is s1_conv1's **371,971** cycles | The "max 388,356" in the report is pessimistic |
| E3 | Fit the per-pixel overhead from the 9 csynth layers | Outside the MAC loop: OG + COUT + 32 + 3.5·ceil(log2 SIMD) cycles per output pixel (3×3), ~25 (1×1). Float ACC_LAT = 8 (OG=4 → II=2, OG=8 → II=1). With II>1, DSP = lanes·5/II | `--check-v1`: **every layer within 0.4%** (cycles), DSP and BRAM exact |
| E4 | Old search with the calibrated model | Picked silly configs (SIMD 8 × PE 16 at II=8: "cheap" DSP from sharing, 136 BRAM per layer) | Didn't work. The search now only allows II=1 options |
| E5 | df_v1b = `--dsp-budget 500 --write` (OG ≥ 8) | s1 4×4 → 8×2, s2_conv1 1×8 → 2×4, s2_conv2 2×8 → 4×4, s3_conv2 1×16 → 2×8. **231,936 cycles** (−38%), ~431 images/s, DSP ~436, BRAM ~360 | Faster, but float still doesn't fit (est.) |
| E6 | Fixed-point BRAM, one bank per value vs packed SIMD words | w8a8: weights 109 → 71 BRAM; mixed: 93 → 55. Totals: mixed **~112**, w8a8 ~128 (vs 150 / 166 unpacked) | Packing is worth ~38 BRAM. Mixed beats 8-bit by only ~16 BRAM, because BRAM comes in fixed sizes |
| E7 | `export_fixed.py --ref-all` (mixed config) | Accumulators 18–22 bit. qsim on 10k: **0.8494** (= mean of half A 0.8462 and half B 0.8526). 60 s | Worked |
| E8 | df_v2 native, 10 golden images | **0 mismatches in every layer**; logits bit-exact | Worked on the first build |
| E9 | df_v2 native, `--n-acc 10000` | accuracy **0.8494**; **0 of 100,000 logits differ** from qsim; 4 min 54 s | Worked |
| E10 | df_v2 compiled with the real `ap_int` (AMD's open-source `HLS_arbitrary_Precision_Types`, g++, no DF_NATIVE) | Per-layer exact on 10 images; 1,000 images bit-exact, accuracy 0.8510; 7 min 46 s | Worked. This is the code path Vitis csim uses |
| E11 | df_v2 `--threaded`; then skip FIFO depths at the minimum / minimum−1 | PASS at the declared depths; s1_skip 1535 OK, 1534 deadlock; s3_skip 1023 deadlock | Same minimums as df_v1 (as expected: same line buffers) |
| E12 | df_v1b native: per layer, `--threaded`, `--fifo-search`, `--n-acc 10000` | Max err ≤ 1.0e-5; PASS threaded; minimums 1535/1024/1024; **acc 0.8614** | Worked |
| E13 | Per-module df_v1 reports (`report/`, same run, copied MAC reports to `dataflow/results/df_v1/per_module/`) | MAC loop II: conv0 1, s1_conv1 **2**, s1_conv2 **2**, s2_conv1 **2**, s2_conv2 **2**, s2_short 1, s3_conv1 1, s3_conv2 **2**, s3_short 1. The II=2 loops instantiate lanes/2 float units (e.g. s1_conv1: 8 fadd + 8 fmul for 16 lanes, 40 DSP); the adder is `fadd_32ns_32ns_32_4_full_dsp` (4-cycle latency) | **II=2 explanation confirmed**: exactly the OG=4 layers, with operator sharing |

## Before → after (what's on slides 18–19)
| | df_v1 (csynth) | df_v1b float (est.) | df_v2 mixed (est.) | v1 → v2 |
|---|---:|---:|---:|---:|
| Interval (cycles/image) | 371,972 | 231,936 | 221,184 | −41% |
| Time / image | 3.72 ms | 2.32 ms | 2.21 ms | −41% |
| Images / s | 269 | 431 | 452 | +68% |
| Latency, 1 image | 7.56 ms | – | ~4.49 ms (same latency/interval ratio as v1) | −41% |
| DSP | 256 | ~436 | ~86 | −66% |
| BRAM_18K (of 288) | 352 | ~360 | ~112 | −68% |
| LUT / FF | 60,955 / 67,071 | TBD | TBD | TBD |
| Accuracy (10k, C++) | 86.14% | 86.14% | 84.94% | −1.20 pts |

## What worked
- Calibrating the model on one real report instead of guessing constants. It now matches every layer, so the "after" estimates rest on something measured.
- Generating the HLS headers from the same Python object that produced the accuracy numbers (`qsim.QModel`). The C++ was bit-exact on the first build.
- Plain `int64_t` for the native build and `ap_int<W>` for Vitis, with every width sized from worst-case bounds. Both builds give the same integers (E9, E10).
- Packing the SIMD weights into one ROM word. It's an easy change in the generator and saves about 38 BRAM.

## What didn't work (and why)
- The first search with the calibrated model exploited operator sharing at II>1 (E4). It's restricted to II=1 now.
- Mixed precision only saves ~16 BRAM over uniform 8-bit in real BRAM blocks, because of granularity. The study's "−26% memory" was raw bits. Both versions fit easily now.
- Couldn't render the slides (no LibreOffice here, as before). Checked with the geometry script and `validate.py`. Please open them in PowerPoint once.

## Decisions made
- **Keep `df_config.h` and `df_v1.tcl` exactly as synthesized**, so df_v1 stays reproducible. The new config is a separate file, `df_config_v1b.h`.
- **df_v2 uses the same lanes as df_v1b**, so the comparison isolates precision. More lanes (DSPs are now cheap) is the next variant.
- **Integer logits on the output port** (`int`, value = integer·2^-DF2_LOGIT_FRAC), since argmax doesn't need floats. **8-bit pixels in**, with 1/255 folded into conv0.
- **Slides:** synthesized numbers are plain; estimates carry `~` and a "model" chip; LUT/FF for df_v2 are TBD (no reliable model).
- DSP estimate: 1 per integer lane, as an upper bound. Small multipliers may go to LUTs, and no DSP packing is assumed.

## Open issues / blockers
- **Nothing in df_v1b or df_v2 has been through Vitis.** The `ap_int` code path compiles and is exact with g++, but pragmas on `ap_uint<48>` ROM arguments, `df_lane` range slices and the generated typedefs are untested in csynth.
- ~~The II=2 explanation is inferred from the top-level report.~~ Confirmed by the per-module reports (E13).
- The fixed-point model constants (integer accumulate latency 1, extra 29 + log2 SIMD cycles per pixel, 1 DSP/lane) are guesses until the df_v2 csynth.

## Next steps
1. **Vitis (whoever has it):** run df_v2, then df_v1b, with the commands below. Send back `df2_top_csynth.rpt` / `df_top_csynth.rpt` and the per-conv `*_csynth.rpt`.
2. Replace every `~` and TBD:
   - slide 18 (the df_v2 row, and add df_v1b if wanted);
   - slide 19 (after values, LUT/FF);
   - slide 20 ("On the FPGA");
   - `dataflow/results/README.md`.

   Then recalibrate the fixed-point constants in `balance.py`.
3. df_v3: spend the freed DSPs. Integer lanes cost ~1 DSP, so ~5× more lanes fit the same budget. The per-pixel overhead (DESIGN.md §6) then becomes the limit.

## How to run df_v1b / df_v2 in Vitis (Windows, Vitis HLS 2023.2 in `N:\Xilinx`)
From the repo root. Everything needed is committed, including the generated headers, so no Python is required.
```powershell
git fetch origin
git checkout malak/dev

# df_v2 (fixed point): C simulation first (~1 min): expect "logits vs qsim (df2_ref.h): 0 of 100 differ (bit-exact)" and PASS
cmd /c "set VARIANT=df_v2&& set STEPS=csim&& N:\Xilinx\Vitis_HLS\2023.2\bin\vitis_hls.bat -f dataflow/scripts/df.tcl"
# synthesis
cmd /c "set VARIANT=df_v2&& set STEPS=csynth&& N:\Xilinx\Vitis_HLS\2023.2\bin\vitis_hls.bat -f dataflow/scripts/df.tcl"
# co-simulation, 2 images (always together with csynth: the script resets the solution)
cmd /c "set VARIANT=df_v2&& set STEPS=csynth cosim&& N:\Xilinx\Vitis_HLS\2023.2\bin\vitis_hls.bat -f dataflow/scripts/df.tcl"

# df_v1b (float, the II fix only): same, with VARIANT=df_v1b
cmd /c "set VARIANT=df_v1b&& set STEPS=csynth&& N:\Xilinx\Vitis_HLS\2023.2\bin\vitis_hls.bat -f dataflow/scripts/df.tcl"
```
**Results:** `dataflow/build/df_v2/solution/syn/report/df2_top_csynth.rpt` (and `dataflow/build/df_v1b/.../df_top_csynth.rpt`), plus one `*_csynth.rpt` per conv in the same folder. Copy them to `dataflow/results/df_v2/` and `dataflow/results/df_v1b/`.

**Check first in the df_v2 report:**
- MAC loops at II=1.
- BRAM close to ~112, DSP close to ~86.
- Each `DQW_*` ROM inside its own conv, partitioned by PE only.

Expected: df_v1b still doesn't fit (BRAM ~360) and is only there to confirm the II fix.

## How to reproduce (HPC3, from the repo root)
```bash
source .venv/bin/activate
python dataflow/python/balance.py --check-v1                         # E3: model vs csynth per layer
python dataflow/python/balance.py --dsp-budget 500 --write           # E5: src/df_config_v1b.h
for p in float w8a8 mixed; do python dataflow/python/balance.py --config v1b --precision $p; done   # E5, E6
python dataflow/quant/export_fixed.py --ref-all                      # E7 (~1 min)
VARIANT=df_v2 bash dataflow/scripts/build_native.sh                  # E8
VARIANT=df_v2 bash dataflow/scripts/build_native.sh --n-acc 10000    # E9 (~5 min)
VARIANT=df_v2 bash dataflow/scripts/build_native.sh --threaded       # E11
VARIANT=df_v1b bash dataflow/scripts/build_native.sh --fifo-search   # E12
# E10 (real ap_int with g++): clone https://github.com/Xilinx/HLS_arbitrary_Precision_Types somewhere, then
g++ -O1 -std=c++14 -I <clone>/include -I dataflow/native dataflow/src/df2_top.cpp dataflow/tb/tb_df2.cpp -o tb_apint
./tb_apint data --taps dataflow/build/q/mixed_taps10.bin --logits10k dataflow/build/q/mixed_logits10k.bin --n-acc 1000
```
Slides: the generator isn't in the repo (same as before). Edit the .pptx directly to fill in the TBDs.

## Update: slides restructured for the 7-minute class talk
`dataflow/docs/slides/resnet8_optimizations.pptx` is now a 13-slide story plus a Backup section (22 slides total).
- **Names on slides** (no internal tags): Baseline = team v0 (shared engine, 32-bit float); **Dataflow** = df_v1
  (layer pipeline, 32-bit float); **Dataflow + mixed precision** = df_v2 (4–8-bit integers per layer, plus the df_v1b lanes).
- **Story:** ResNet-8 → Baseline → pipelining / unrolling / line buffer → Dataflow → balancing → Dataflow synthesis
  result (336×, 122 % BRAM) → why (32-bit floats: stack 3 = 200 of 352 BRAM; float add 4 cycles → 5 layers 2× slower)
  → not all layers equal → mixed precision → final table (all three designs) with % change.
- The float-only lane fix (df_v1b) is no longer a main-story step: per `balance.py --config v1 --precision mixed`, an
  integer add (1 cycle) removes the stall even with the old lanes (~216K cycles, ~463 images/s), so "fewer bits fixes
  both problems" is accurate. df_v2 still uses the df_v1b lanes.
- **Red** = estimates waiting on the Vitis run (constant `PEND` in the generator). Replace them after the df_v2 csynth.
- Backup: one convolution, skip FIFO, fixed-point basics, uniform-bits curve, float lane fix, memory/packing, before → after, accuracy.
- Note for Q&A (in the speaker notes): 8 bits everywhere would also fit (~128 BRAM, 85.97 %); mixed saves ~12 % more memory for ~1 pt.
- Generator (not in the repo): `<scratchpad>/deck/build_story.js` = `story_blocks.js` + `assemble.py` over `build_deck_v21b.js`.

## Update: df_v2 synthesized (Vitis HLS 2023.2, xck26-sfvc784-2LV-c, 10 ns), teammate run, reports in `report2/` -> copied to `dataflow/results/df_v2/`
| | df_v1 (float) | df_v2 (mixed, csynth) | model estimate for df_v2 | change vs df_v1 |
|---|---:|---:|---:|---:|
| Interval (cycles) | 371,972 | **216,324** (2.16 ms, 462 img/s) | 221,184 | −42 % (+72 % img/s) |
| Latency (cycles) | 755,532 | **469,308** (4.69 ms) | ~464K | −38 % |
| LUT | 60,955 | **39,679** (33 %) | – | −35 % |
| FF | 67,071 | **34,314** (14 %) | – | −49 % |
| DSP | 256 | **53** (4 %) | ~86 | −79 % |
| BRAM_18K | 352 (122 %) | **100** (34.7 %, fits) | ~112 | −72 % |
| Timing est. | 7.30 ns | 7.30 ns | | |
- Interval: csynth range 216,324–232,708 is the READ_ROWS tripcount guess again; s1_conv1 (stride 1) is the slowest stage and its true value is the min, 216,323.
- Every conv MAC loop achieved II=1 (per-module reports). Speedup vs v0: 124,976,780 / 216,324 = 578×.
- Not yet done: C/RTL co-simulation; did the teammate's csim pass? (ask). No board run.
- Slides updated: 16 (memory bar 100, 8-bit marked est.), 17 (real numbers, red removed), hidden 20–22; notes + `dataflow/docs/slides/talk_script.md`.
