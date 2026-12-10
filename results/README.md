# Results

Vitis HLS 2023.2, `xck26-sfvc784-2LV-c`, 100 MHz. Performance and resources are **C-synthesis estimates**
(no co-simulation or board run). Accuracy is the HLS C++, compiled natively, on all 10,000 CIFAR-10 test images.

| Design | Interval (cycles/image) | Latency (cycles) | LUT | FF | DSP | BRAM18K | Accuracy | Reports |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Baseline (`v0`) | 124,976,780 | 124,976,780 | 4,398 | 3,158 | 12 | 234 (81%) | 86.14% | [baseline/](baseline/) |
| Dataflow (`df_v1`) | 371,972 | 755,532 | 60,955 | 67,071 | 256 | 352 (122%) | 86.14% | [dataflow/](dataflow/) |
| Dataflow + MP (`df_v2`) | 216,324 | 469,308 | 39,679 | 34,314 | 53 | 100 (35%) | 84.94% | [dataflow_mp/](dataflow_mp/) |

`*_top_csynth.rpt` is the top-level report. `csynth.rpt` is the summary of every module and loop (II, BRAM, DSP per layer).

**Reading the reports**
- **Baseline:** one function runs every layer, so the report's latency range is not meaningful. The total is derived
  per layer in [baseline/README.md](baseline/README.md).
- **Dataflow designs:** the interval is reported as a range because of a loop trip-count annotation (`READ_ROWS`, 1 to 2 rows).
  The slowest layer has stride 1 and reads 1 row, so the minimum is the true value.

Quantization study results (JSON) are in [`dataflow/quant/results/`](../dataflow/quant/results/).
