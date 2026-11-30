# Dataflow variants: results

Same part (`xck26-sfvc784-2LV-c`), clock (10 ns), Vitis HLS 2023.2 and model (BN-folded ResNet-8, 86.14%)
as the team's `results/results.md`, so the rows can be compared directly. For reference, team v0 (shared
engine, float) = 124,976,780 cycles/image, LUT 4,398 / FF 3,158 / DSP 12 / BRAM_18K 234.

"Interval" = cycles between consecutive images in steady state (throughput); "latency" = cycles for
one image from start to end. For the dataflow design these are different numbers, and both should be reported.

| Variant (git tag) | Source of numbers | Interval (cycles/image) | Images/s | Latency (cycles) | LUT | FF | DSP | BRAM_18K | URAM | Max err vs float | Acc | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| df_v1 (not tagged yet) | **model only** (`balance.py --dsp-budget 500`), not synthesized | ~208,992 | ~478 | – | – | – | ~425 (conv lanes) | ~234 + ~10 FIFO (rough) | 0 | ≤1.05e-5 (native) | **0.8614** (native, 10k) | float; functional + deadlock check pass natively; needs csynth/cosim |
