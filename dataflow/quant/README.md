# Mixed-precision quantization study (dataflow track)

Fake quantization of the dataflow ResNet-8, matching exactly what HLS `ap_fixed` types compute.
Each layer gets its own weight width and output-activation width.
No Vitis needed. Details, decisions and dead ends: `../docs/handoff/2026-11-29_quant-study.md`.

## Files
- `qsim.py`: the simulator.
  - Power-of-two scales.
  - Weights rounded to nearest; activations use AP_RND + AP_SAT (`ap_ufixed` after ReLU).
  - Exact wide accumulators.
  - Raw uint8 pixel input, with 1/255 folded into conv0.
  - Runs in float64, which is exact for values of 16 bits or fewer.
  - Also has the hardware cost model (memory bits, DSPs) for the df_v1 structure.
- `study.py`: the experiments.
  - `uniform` (E1)
  - `sensitivity` (E2)
  - `greedy` (E3)
  - `compare` (E3b)
- `export_fixed.py`: turns a config (default: the final mixed one) into the df_v2 HLS headers
  (`src/df2_qparams.h`, `tb/df2_ref.h`) and integer references in `dataflow/build/q/`. The df_v2 C++ matches
  `qsim.py` bit for bit on all 10k test images (accuracy 0.8494 for the mixed config).
- `results/*.json`: raw results. The slides' charts are generated from these files.

## Data use
| Purpose | Images |
|---|---|
| Calibration (activation ranges) | 2,000 training images |
| Search decisions (E2, E3) | test half A (5,000) |
| Reported mixed-precision numbers | test half B (5,000, never seen by the search) |
| Uniform sweep (no choices made) | all 10,000 test images |

## Results (2026-11-29)
| Config | Accuracy | vs float | Memory (BRAM_18K-eq, lower bound) | DSP (df_v1 lanes) |
|---|---:|---:|---:|---:|
| float | 86.14 % (10k) / 86.66 % (B) | – | 160.2 | 430 |
| uniform W8A8 | 85.97 % (10k) / 86.50 % (B) | −0.17 / −0.16 | 40.1 | 43 |
| uniform W7A7 | 84.88 % (B) | −1.78 | 35.1 | 43 |
| uniform W6A6 | 80.50 % (B) | −6.16 | 30.1 | 43 |
| mixed, greedy step 3 (s3_conv2 weights at 4-bit) | 85.72 % (B) | −0.94 | 32.1 | 43 |
| **mixed, greedy final** | **85.26 % (B)** | **−1.40** | **29.6** | 43 |

Final bit widths:
- **Weights:** conv0 8, s1_conv1 6, s1_conv2 6, s2_conv1 6, s2_conv2 6, s2_short 8, s3_conv1 8, s3_conv2 4, s3_short 8, fc 8.
- **Outputs:** conv0 6, s1_conv1 6, all others 8.

Memory is the raw bit count of weights + line buffers + skip FIFOs, before HLS partitioning, so it's a lower bound. Actual BRAM: TBD after synthesis of a fixed-point variant.

## Reproduce
```bash
source .venv/bin/activate
python dataflow/quant/study.py all     # ~15 min on 4 HPC3 cores
```
