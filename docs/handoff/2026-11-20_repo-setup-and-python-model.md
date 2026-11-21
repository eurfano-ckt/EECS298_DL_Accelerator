# Session handoff — 2026-11-20 — Repo setup, Python reference model, HLS v0 skeleton

**Author / driver:** Ellris (with Claude)  
**Tools:** Python 3.12.6, PyTorch 2.11.0+cu128 (RTX 3060), NumPy 2.5.4, clang 22.1.8 (via `ziglang` 0.17.1). **Vitis HLS not installed.**  
**Branch / commit:** `main` @ `1c295e0` (initial commit) — remote: https://github.com/eurfano-ckt/EECS298_DL_Accelerator (private)

## TL;DR
The repo is set up, and the Python reference model is trained, exported and checked: **86.14%** CIFAR-10 accuracy with 77,706 parameters after BN folding. The v0 baseline HLS C++ (float, shared conv engine) is written. Compiled as a normal program, it matches PyTorch layer by layer (max error 8e-6) and gets the same 86.14%. **Next:** install Vitis (one version for everyone), then run `vitis_hls -f hls/scripts/v0_baseline.tcl` to get the first synthesis numbers (latency, LUT/FF/DSP/BRAM).

## Tasks done
- [x] Created a git repo for the project folder only (the home folder `C:\Users\Ellris` is a separate repo, so don't commit from there).
- [x] Folder structure, `.gitignore`, `README.md` (setup + workflow), `requirements.txt` (pinned), `results/results.md`.
- [x] Local `.venv` with CUDA PyTorch.
- [x] `python/model.py`: ResNet-8, MLPerf Tiny structure, 77,946 trainable params.
- [x] `python/train.py`: trained 60 epochs on GPU in 158 s → checkpoint `python/checkpoints/resnet8_cifar10.pt` (committed).
- [x] `python/export.py`: folds BN, checks folded == original, writes `data/weights/resnet8_weights.h` (one flat ROM + `OFF_*` offsets), `weights.bin`, `manifest.json`, the golden vectors for 10 images, and the full test set as `.bin`.
- [x] `python/verify_export.py`: an independent NumPy re-implementation that reads the exported files. Result: PASS.
- [x] Created the private GitHub repo `eurfano-ckt/EECS298_DL_Accelerator` and pushed `main`.
- [x] `hls/src/resnet8.{h,cpp}`: v0 baseline kernel, `hls/tb/tb_resnet8.cpp`: testbench, and the build scripts `hls/scripts/build_native.{ps1,sh}`, `v0_baseline.tcl`, `v0_baseline.cfg`.

## Experiments
| ID | Change / variant | Result | Verdict |
|----|------------------|--------|---------|
| E1 | 1-epoch smoke train | 57.0% test acc, 3 s/epoch on RTX 3060 | worked |
| E2 | Full training: 60 epochs, SGD+Nesterov, OneCycle lr 0.1, wd 5e-4, bs 128, crop+flip aug, seed 0 | **86.14%** test acc (fp32 eval) | worked. In line with the MLPerf Tiny reference (~85–87%) |
| E3 | BN-folding check on GPU with defaults | max logit diff 5.1e-3, assertion failed | didn't work: caused by **TF32**, not folding (see below) |
| E4 | Same check with TF32 disabled | max logit diff 1.05e-5, acc 0.8614 = 0.8614 | worked |
| E5 | NumPy check of the exported files | per-layer max err ≤ 8.6e-6, acc 0.8614 | worked |
| E6 | HLS v0 C++ compiled natively (clang -O2), 10 golden images + 10k test set | per-layer max err ≤ 8.3e-6, **acc 0.8614**, ~2 min for 10k images | worked |
| E7 | Are the exported weights identical on every machine? Compared GPU-folded (first commit) vs CPU-folded | 9,295 of 77,706 values differed (max abs diff 1.2e-7). After the fix: GPU machine and CPU-only run give the same `weights.bin` (sha256 `f8da62ed…`) | was a real problem, fixed: BN folding now always runs on the CPU |

## What worked
- PyTorch CUDA wheels (`cu128` index) on Python 3.12/Windows.
- Keeping the whole CIFAR-10 training set on the GPU, with GPU augmentation, avoids slow Windows DataLoader workers (3 s/epoch).
- A single flat weight ROM + offsets lets one non-inlined `conv2d` function serve every layer (the "shared compute hardware" from the proposal).
- The debug hook in the kernel (`resnet8_debug_hook`, C simulation only) reports the error of every layer. When a future variant breaks, the first bad layer is visible right away.
- The testbench searches parent folders for `data/`, so it works from Vitis's csim/cosim run folders without path settings.

## What didn't work (and why)
- **TF32 on Ampere GPUs:** cuDNN runs convs in TF32 by default, so the "float32" GPU outputs had about 5e-3 error. `export.py` now turns TF32 off. Note: the accuracy in `checkpoints/resnet8_cifar10.json` (0.8613) was measured with TF32 on. The true fp32 number is **0.8614**.
- **GPU-folded weights weren't reproducible:** folding BN on the GPU gave values a few bits different from a CPU fold, so a teammate without a GPU would have regenerated "changed" weight files. `export.py` now folds on the CPU (the GPU is only used to speed up the accuracy checks). The committed weights were regenerated once because of this. Accuracy is unchanged (0.8614).
- **MSVC unusable:** Build Tools 2022 are installed, but the Windows SDK is missing (`crtdbg.h` not found). Switched the native build to clang from the `ziglang` pip package. It's the same compiler on every OS and needs no admin install.
- **CIFAR-10 download** from cs.toronto.edu was very slow (~150 KB/s, ~15 min).

## Decisions made
- **We train our own ResNet-8 in PyTorch** (MLPerf Tiny structure) instead of converting the Keras MLPerf checkpoint. This avoids TensorFlow and the Keras asymmetric 'same' padding. *It differs from the proposal ("publicly available checkpoint"); mention it in the report.* The checkpoint is committed: **don't retrain without telling the group**, because every downstream number depends on it.
- **No matching hardware needed.** The GPU is only for training. Export, checks and the native C++ build run on any CPU, and synthesis results depend on the Vitis version, not the machine. Vitis needs x86 Windows/Linux, so Mac users need a lab machine or a teammate's PC for synthesis.
- **Running `export.py` must not change the committed weight files.** If `git status` shows `data/weights/*` as modified after an export, something is wrong (different checkpoint or code). Don't commit them without telling the group.
- **Input = pixel/255, no mean/std normalization.**
- **Symmetric padding = 1** on the stride-2 3×3 convs. Shortcut = 1×1 stride-2 conv with bias, no BN.
- **Weights:** one flat `RESNET8_PARAMS[77706]` ROM in `data/weights/resnet8_weights.h`, with `OFF_<LAYER>_{W,B}` offsets. Layouts: `[Cout][Cin][K][K]` and `[C][H][W]`.
- **v0 baseline design:** float, one shared `conv2d` with runtime dimensions (`LOOP_TRIPCOUNT` so synthesis reports a latency), three 16K-float ping-pong feature buffers, `m_axi` input/output + `s_axilite` control, and **auto-pipelining turned off** (`config_compile -pipeline_loops 0`) so v0 is truly unoptimized.
- **Proposed clock:** 10 ns (100 MHz), part `xck26-sfvc784-2LV-c`. The group still needs to confirm.

## Open issues / blockers
- **Vitis HLS not installed.** `v0_baseline.tcl` / `.cfg` are **untested**. The first person to run them should fix any problems and log it.
- **Expected BRAM pressure:** float weights ≈ 304 KB (~70 BRAM36) + 3 × 64 KB buffers (~45 BRAM36) ≈ 115 of the K26's 144 BRAM36. If it doesn't fit, move the feature buffers to URAM (`BIND_STORAGE impl=uram`). Weights can't go in URAM because URAM can't be initialized from the bitstream.
- **Co-simulation will be slow.** The baseline is roughly 12.5 M multiply-accumulates at several cycles each, so expect ~10^8 cycles. The scripts co-simulate only 1 image.
- **Collaborators not added yet.** The repo is private, so Malak, Phoebe and Tanjulee need invites (their GitHub usernames are needed).
- `gh` is installed at `C:\Program Files\GitHub CLI\gh.exe` but isn't on Git Bash's PATH; use it from PowerShell.
- Group to confirm the clock (100 MHz) and the Vitis version.

## Next steps
1. Invite Malak, Phoebe and Tanjulee to the GitHub repo (Settings → Collaborators, or `gh api -X PUT repos/eurfano-ckt/EECS298_DL_Accelerator/collaborators/<username>`).
2. Everyone: clone, `pip install -r requirements.txt` (after the CUDA torch line in the README), `python python/export.py`, `powershell -File hls/scripts/build_native.ps1` → should print PASS.
3. Install the agreed Vitis version, run `vitis_hls -f hls/scripts/v0_baseline.tcl`, fill the `v0_baseline_float` row in `results/results.md`, and `git tag v0_baseline_float`.
4. Start the optimization variants (v1 pipelining, v2 unrolling + partitioning, v3 line buffers, v4 fixed-point). Each gets its own script, results row and tag.
5. Fixed-point preparation: add per-layer value-range statistics to `export.py` to choose the `ap_fixed` integer bits.

## How to reproduce
```powershell
python -m venv .venv; .venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python python/export.py                                   # uses the committed checkpoint
python python/verify_export.py                            # expect PASS, acc 0.8614
powershell -File hls/scripts/build_native.ps1 --n-acc 10000   # expect PASS, acc 0.8614
# optional: python python/train.py   (retrains; changes all numbers)
```
