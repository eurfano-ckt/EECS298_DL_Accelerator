# Dataflow variants: results

Same part (`xck26-sfvc784-2LV-c`), clock (10 ns), Vitis HLS 2023.2 and model (BN-folded ResNet-8, 86.14%)
as the team's `results/results.md`, so the rows can be compared directly. For reference, team v0 (shared
engine, float) = 124,976,780 cycles/image, LUT 4,398 / FF 3,158 / DSP 12 / BRAM_18K 234.

"Interval" = cycles between consecutive images in steady state (throughput); "latency" = cycles for
one image from start to end. For the dataflow design these are different numbers, and both should be reported.

| Variant (git tag) | Source of numbers | Interval (cycles/image) | Images/s | Latency (cycles) | LUT | FF | DSP | BRAM_18K | URAM | Max err vs float | Acc | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| df_v1 (tag `df_v1_float` after commit) | **csynth** 2026-11-30 (`df_v1/df_top_csynth.rpt`), no cosim yet | 371,972 (csynth 371,972–388,356; see note) | 269 | 755,532–760,140 | 60,955 | 67,071 | 256 | **352 (122%, doesn't fit)** | 0 | ≤1.05e-5 (native) | **0.8614** (native, 10k) | float; 7.30 ns est.; OG=4 layers at II=2 |
| df_v1b | **model** (calibrated on df_v1 csynth), not synthesized | ~231,936 | ~431 | – | TBD | TBD | ~436 | ~360 (doesn't fit) | 0 | ≤1.0e-5 (native) | **0.8614** (native, 10k) | float, OG ≥ 8 config (`src/df_config_v1b.h`) |
| df_v2 | **csynth** 2026-11-30 (`df_v2/df2_top_csynth.rpt`), no cosim yet | **216,324** (csynth 216,324–232,708; see note) | **462** | 469,308–473,916 | **39,679** | **34,314** | **53** | **100 (34.7 %, fits)** | 0 | bit-exact vs qsim (10k) | **0.8494** (native, 10k) | fixed point, mixed precision, packed weights, df_v1b config; 7.30 ns est.; every MAC loop II=1. Model had estimated 221,184 / ~86 DSP / ~112 BRAM |

Note on csynth's min/max interval: it comes from the `READ_ROWS` tripcount guess (1–2 rows); the true value is the
min for stride-1 layers and the max for stride-2 layers, so the slowest stage is s1_conv1 at 371,971.

Estimates are in `estimates/*.json` (written by `python dataflow/python/balance.py --config v1b --precision mixed --json ...`).
The cycle/BRAM model reproduces df_v1's csynth within 0.4 % per layer (cycles) and exactly (DSP, BRAM); its
fixed-point constants (integer adder latency, 1 DSP per lane) are not calibrated yet.

Per-module evidence for the II=2 problem: `df_v1/per_module/` (MAC-loop reports + the full `csynth.rpt` from the same run).
MAC loop II achieved: conv0 1, s1_conv1 2, s1_conv2 2, s2_conv1 2, s2_conv2 2, s2_short 1, s3_conv1 1, s3_conv2 2, s3_short 1.

df_v2 vs df_v1 (both csynth): interval −42 % (+72 % images/s), latency −38 %, LUT −35 %, FF −49 %, DSP −79 %, BRAM −72 %; accuracy −1.20 pts.
Model check: cycles 2.2 % pessimistic (it overcounts the per-pixel overhead for SIMD=8), BRAM 112 vs 100, DSP 86 vs 53
(HLS put some small multipliers in LUTs; 1 DSP/lane was an upper bound). Per-module reports: `df_v2/per_module/`.
