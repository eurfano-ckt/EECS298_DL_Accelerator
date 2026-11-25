# v0_baseline_float — synthesis results (Vitis HLS 2023.2, xck26-sfvc784-2LV-c, 10 ns)

Source: `hls/src/resnet8.cpp` as of the commit tagged `v0_baseline_float`, built with `hls/scripts/v0_baseline.tcl` (auto-pipelining off).
Reports: `resnet8_top_csynth.rpt`, `conv2d_csynth.rpt` in this folder.

## Summary
| Metric | Value | Note |
|---|---|---|
| Timing | 7.30 ns estimated (10 ns target) | meets 100 MHz |
| **Latency, full image** | **≈124,976,780 cycles ≈ 1.250 s** | derived per layer below; the report's own range is not meaningful |
| Cycles per MAC | 10.0 | 12,501,632 MACs per image (incl. FC) |
| LUT | 4,398 (3%) | |
| FF | 3,158 (1%) | |
| DSP | 12 (~0%) | |
| **BRAM_18K** | **234 of 288 (81%)** | weight ROM 140 + 3 feature buffers × 30 + m_axi 4 |
| URAM | 0 | |
| Accuracy | 0.8614 (native build, 10k images); csim max err ≤ 1e-5 per layer | |

## History: the first synthesis didn't fit (375/288 BRAM_18K, 130%)
The 140-BRAM_18K weight ROM `RESNET8_PARAMS` was built **twice**: once in `conv2d`, and once in the top function for the FC layer.
- Fix attempt 1, **didn't work**: passing the ROM to `conv2d`/`pool_fc` as an argument. Vitis traces the pointer back to the global array and still builds one copy per function.
- Fix attempt 2, **worked**: run the FC layer on `conv2d` as a 1×1 convolution (Cout=10, Cin=64) over the pooled 64×1×1 vector. `conv2d` is now the only reader of the ROM, so one copy, 234 BRAM_18K. This costs ~2,600 extra cycles (FC: 8,411 vs 5,790 cycles), which is negligible.
- **Rule for every future variant:** only one function may read `RESNET8_PARAMS`.

## Why the report's latency range is misleading
`conv2d` is one shared function with runtime dimensions, so HLS only knows the `LOOP_TRIPCOUNT` ranges. The reported
"max" multiplies every loop's maximum at once (64 ch × 32×32 × 64 ch × 3×3), a layer that doesn't exist in the network. The real number comes from
the exact per-iteration latencies in `conv2d_csynth.rpt`:

```
KW body = 9 cycles   (ROM read + fmap read + fmul 3 + fadd 4, not pipelined)
KH iter = 2 + 9k      CI iter = 2 + k(2 + 9k)      OW iter = 3 + Cin·CI      OH iter = 2 + Wo·OW
CO iter = 3 + Ho·OH   call    = 11 + Cout·CO
```
These reproduce the report's min (481 for Cin=3, 1×1, Cout=10) and its max iteration latencies (5,699 / 182,370).

| Layer | Cycles | MACs | cycles/MAC |
|---|---:|---:|---:|
| conv0 | 4,424,763 | 442,368 | 10.00 |
| s1_conv1 | 23,381,051 | 2,359,296 | 9.91 |
| s1_conv2 | 23,381,051 | 2,359,296 | 9.91 |
| s2_conv1 | 11,691,115 | 1,179,648 | 9.91 |
| s2_conv2 | 23,356,523 | 2,359,296 | 9.90 |
| s2_short | 1,729,643 | 131,072 | 13.20 |
| s3_conv1 | 11,678,923 | 1,179,648 | 9.90 |
| s3_conv2 | 23,344,331 | 2,359,296 | 9.89 |
| s3_short | 1,717,451 | 131,072 | 13.10 |
| fc (1×1 conv) | 8,411 | 640 | 13.14 |
| load + 3× add_relu + pool + store | 263,518 | | from the top-level loop table |
| **Total** | **124,976,780 (1.250 s)** | 12,501,632 | 10.00 |

Conv layers are 99.8% of the time. Co-simulation was not run: about 1.25×10^8 cycles of RTL simulation would take hours.
