# EECS 298 paper (ACM sigconf, `\documentclass[sigconf,nonacm]{acmart}`)

## Overleaf
1. Build the zip (it is not committed): `cd dataflow/paper && zip -r overleaf_upload.zip main.tex references.bib figures/*.pdf`.
   Then Overleaf → New Project → Upload Project → choose `overleaf_upload.zip`.
2. Compiler: pdfLaTeX (Overleaf's default). `acmart` and `ACM-Reference-Format` are built into Overleaf.

## Files
- `main.tex`: the paper (~2,600 words, 6 figures, 3 tables; target ≤ 6 pages).
- `references.bib`: 21 references.
- `figures/*.pdf`: vector figures. `figures/src/make_figures.py` regenerates them (`python dataflow/paper/figures/src/make_figures.py`);
  PNG previews go to `figures/src/preview/`.

## Where every number comes from
| Number | Source |
|---|---|
| Baseline 124,976,780 cycles, LUT/FF/DSP/BRAM | `results/v0_baseline_float/README.md` (csynth, per-loop derivation) |
| Dataflow (float) 371,972 cycles, 755,532 latency, 60,955 LUT, 67,071 FF, 256 DSP, 352 BRAM; per-layer II | `dataflow/results/df_v1/` (csynth + per-module reports) |
| Dataflow + MP 216,324 cycles, 469,308 latency, 39,679 LUT, 34,314 FF, 53 DSP, 100 BRAM | `dataflow/results/df_v2/` (csynth + per-module reports) |
| Accuracy 86.14 % / 84.94 % (10k) | native HLS C++ runs (`dataflow/scripts/build_native.sh`) |
| Quantization study (uniform sweep, sensitivity, greedy path, half-B accuracies, memory) | `dataflow/quant/results/*.json` |
| Cycle-model predictions (221,184; 216,064; ~128 BRAM for W8A8) | `dataflow/python/balance.py --config v1b|v1 --precision mixed|w8a8` |

Not compiled locally (no working LaTeX on HPC3); compile once on Overleaf and check the page count and table widths.
