# Dataflow track — session handoff — 2026-11-29 — Mixed-precision quantization study (fake quantization)

**Author / driver:** Malak (with Claude)  
**Tools:** UCI HPC3 (4 cores), Python 3.13.9 + repo `.venv` (torch 2.11.0+cpu, numpy 2.5.4). No Vitis. Target (for later) `xck26-sfvc784-2LV-c`, 100 MHz  
**Branch / commit:** `malak/dev` @ `d5720c5` (+ this session's uncommitted work)

## TL;DR
Exact `ap_fixed` fake quantization (per layer) of the dataflow ResNet-8, run on HPC3 without Vitis.
- **Uniform 8-bit** loses only 0.17 points (85.97% on 10k images) and cuts DSPs 430 → 43 and memory about 4×.
- **Below 7 bits** a uniform width collapses (6-bit: −6.6 points).
- **Layers differ a lot.** The biggest layer, s3_conv2 (47% of the weights), tolerates 4-bit weights; conv0 can't.
- **Mixed precision from a hardware-aware greedy search:** on the held-out half, **−1.40 points vs float at about 29.6 BRAM_18K**, while 6-bit everywhere at the same memory loses **−6.16**. A milder point (only s3_conv2 at 4 bits) gives −0.94 at 32.1 BRAM_18K, vs −1.78 for 7-bit everywhere at 35.1.

**Next:** check that the simulation matches a real `ap_fixed` C++ build bit for bit, then build the fixed-point dataflow variant. The slides' results section has TBD cells that are filled after Ellris's Vitis run.

## Tasks done
- [x] `dataflow/quant/qsim.py`: per-layer ap_fixed simulation of the dataflow ResNet-8. Exact in float64, with ap_fixed rounding/saturation, raw uint8 input with 1/255 folded into conv0, and a hardware cost model (memory bits, DSPs).
- [x] `dataflow/quant/study.py`: E1 uniform sweep, E2 per-layer sensitivity, E3 hardware-aware greedy.
- [x] Slides `dataflow/docs/slides/resnet8_optimizations.pptx`, now 17 slides:
  - new slides 11–14: fixed-point, uniform sweep, per-layer sensitivity, mixed precision;
  - new results section, slides 15–16, with **every Vitis-derived number marked TBD**;
  - roadmap updated.

## Experiments
| ID | Change / variant | Result | Verdict |
|----|------------------|--------|---------|
| S1 | Float config through qsim (float64) | test acc **0.8614** (= PyTorch), 7 s for 10k | worked: the simulator matches the reference |
| S2 | W16A16 / W8A8, max calibration on 2k training images | test **0.8613** / **0.8597**; memory ≈ 80 / 40 BRAM_18K-equivalent vs 160 in float; DSP 86 / 43 vs 430 | 8-bit costs only 0.17 pts |
| S3 | Float accuracy on training images | 0.8968 (model trained on them) | so training images can't be the search set: search on test half A, report on half B |
| E1 | Uniform sweep, full 10k test (`results/e1_uniform.json`) | W=A, max calib: 16→0.8613, 12→0.8618, 10→0.8615, **8→0.8597**, 7→0.8467, 6→0.7955, 5→0.6378, 4→0.1680. Weights only (A float): 8→0.8599, 6→0.8063, 4→0.2655. Activations only (W float): 8→0.8617, 6→0.8561 (**0.8600 with p99.99 clipping**), 5→0.8187 (0.8413 clipped), 4→0.5969 (0.7069 clipped) | uniform 8-bit is nearly free (−0.17 pts, memory ÷4 vs float, DSP 430→43). Weights limit accuracy first. Clipping helps activations at ≤6 bits, slightly hurts at 8 |
| E2 | Sensitivity on half A: base W8A8 (0.8544), one knob at 6 / 4 bits | Most sensitive: **w:conv0 −3.52 / −55.6**, w:s1_conv1 −0.10 / −11.9, a:s1_conv2 −0.22 / −12.4, a:conv0 −0.32 / −10.7, w:s3_conv1 −0.86 / −8.4. Most robust: **w:s3_conv2 −0.06 / −0.46** (47% of all weights), w:s3_short, w:s2_short, a:s3_short, a:s3_out, a:s3_conv1 (all ≤0.1 at 4 bits) | strongly uneven, so mixed precision should pay off: the biggest layer tolerates 4 bits, and the sensitive layers are small |
| E3 | Greedy (noise-aware, ladder 8→6→5→4→3, max drop 1.0 pt on A; `results/e3_greedy.json`) | Steps: w:s3_conv2 8→6→5→4, w:s2_conv2→6, a:conv0→6, w:s1_conv1→6, w:s1_conv2→6, w:s2_conv1→6, a:s1_conv1→6; stopped after 9. **Final: weights conv0 8, s1 6/6, s2 6/6, s2_short 8, s3_conv1 8, s3_conv2 4, s3_short 8, fc 8; outputs conv0 6, s1_conv1 6, the rest 8** | memory 40.1 → 29.6 BRAM_18K-eq (−26%), DSP 43 |
| E3b | Held-out half B comparison (`results/e3_compare_B.json`); float on B = 0.8666 | W8A8 0.8650 (−0.16) @40.1 · W7A7 0.8488 (−1.78) @35.1 · **W6A6 0.8050 (−6.16) @30.1** · mixed step 3 0.8572 (−0.94) @32.1 · **mixed final 0.8526 (−1.40) @29.6** | at equal memory, mixed precision loses about 4.5× less accuracy than a uniform width |

## What worked
- Doing the simulation in float64: exact for ≤16-bit values, so the accuracy doesn't depend on summation order and should match the hardware integer math.
- Feeding the raw uint8 pixel and folding 1/255 into conv0: one less quantization point, and 8-bit DDR input.
- Percentile (p99.99) clipping for activations at ≤6 bits (A5: 0.8187 → 0.8413; A4: 0.5969 → 0.7069). It slightly hurts at 8 bits (0.8597 → 0.8581), so the greedy search picks the calibration by bit width.
- Searching on test half A and reporting on half B showed a real generalization gap: the search held within 1.0 point of float on A, but the final config is 1.40 points down on B. Reporting only the B number keeps it honest.

## What didn't work (and why)
- **Training images as the search set:** the float model scores 89.68% on them (it was trained on them). Switched to test half A for searching and half B for reporting.
- **First greedy run (stopped after 2 steps):** its score `saved / max(drop, 1e-4)` rewarded random accuracy *gains* (+0.06 points = 3 images) over big savings, so it took tiny moves (s3_conv1 8→7). It was also slow, about 100 s per step. Fixed:
  - drops below 0.2 points count as noise, so the biggest saving wins;
  - coarser steps: 8 → 6 → 5 → 4 → 3;
  - candidates compared in float32, accepted steps re-scored in float64.

  After the fix: 31 s per step, and the first move is the right one (s3_conv2 down to 4 bits in 3 steps).

## Decisions made
- **Mixed precision is a dataflow result.** Each layer is its own hardware block, so its width is free to choose. The shared-engine v0 would have to use the widest width for every layer.
- **Multiplier-free weights are left out** (user decision). DSPs aren't the bottleneck on the K26 for this network.
- **Quantization semantics = what the HLS would do:** power-of-two scales, weights rounded to nearest offline, activations AP_RND + AP_SAT, unsigned after ReLU, exact wide accumulators, raw uint8 input with 1/255 folded into conv0.
- **Data split:** calibration on 2,000 training images; search decisions on 5,000 test images (half A); reported numbers on the other 5,000 (half B). E1 makes no choices, so it reports the full 10k.

## Open issues / blockers
- Bit-exactness against a real `ap_fixed` C++ build is claimed by construction (float64 exact for ≤16-bit) but not yet tested.

## Next steps
1. **Bit-exactness check:** compile the dataflow C++ with `ap_fixed` types (AMD's open-source `HLS_arbitrary_Precision_Types` headers work with g++) using the E3 formats, and compare its predictions with `qsim.py` image by image.
2. **Build the fixed-point dataflow variant** (df_v2_mixed): per-layer types through the `conv_layer` templates, then re-run `balance.py` with the new DSP/BRAM costs.
3. Optional: per-output-channel power-of-two scales for the weights (likely to help conv0 and s1 the most), and quantization-aware fine-tuning if the 4–5-bit layers need it.
4. **After Ellris's Vitis run, fill the TBD cells:**
   - slide 15 (df_v1 row) and slide 16 ("On the FPGA") of `dataflow/docs/slides/resnet8_optimizations.pptx`;
   - the df_v1 row in `dataflow/results/README.md`.

   The df mixed-precision row stays TBD until step 2 is synthesized. The Vitis commands are in `2026-11-29_dataflow-v1-functional.md`.

## How to reproduce
```bash
source .venv/bin/activate
python dataflow/quant/study.py uniform        # E1
python dataflow/quant/study.py sensitivity    # E2
python dataflow/quant/study.py greedy         # E3 (~5 min: 9 steps x 31 s)
python dataflow/quant/study.py compare        # E3b (~1 min)
```
E1 ~4 min, E2 ~3 min on 4 HPC3 cores. The slides are regenerated from `results/*.json` (generator not in the repo; edit the .pptx directly to fill the TBD cells).
