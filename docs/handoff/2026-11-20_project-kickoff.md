# Session handoff — 2026-11-20 — Project kickoff and planning

**Author / driver:** Ellris (with Claude)  
**Tools:** none run yet. Vitis version still to be chosen; part `xck26-sfvc784-2LV-c` planned  
**Branch / commit:** no project repo yet (see Open issues)

## TL;DR
Reviewed the proposal and agreed on a workflow. No code or experiments yet. Next: set up the repo, Python env and HLS skeleton, then split week-1 work across the four of us so it runs in parallel.

## Tasks done
- [x] Reviewed the proposal (`ResNet8_DL_Accelerator.pdf`) and the planned 6-step workflow.
- [x] Set the rule that every session keeps a handoff log (`CLAUDE.md`, `docs/handoff/`).
- [x] Created `docs/handoff/TEMPLATE.md` and this log.

## Experiments
None yet.

## What worked
- Nothing tested yet; planning only.

## What didn't work (and why)
- Nothing tested yet; planning only.

## Decisions made
- **Workflow:** keep the 6-step order (repo → software → Python model → weights to C++ → baseline metric → optimizations), but run the steps in parallel. The HLS conv kernel can be built with random weights before the Python export is ready.
- **Model:** use the MLPerf Tiny ResNet-8 (CIFAR-10, about 78K params) as the pretrained reference, so results are comparable to Minnella et al. [7]. The Python model is the *correctness reference*. The "unoptimized baseline" is the first HLS version.
- **Export:** BN-folded weights as C headers, plus each layer's output for a few test images, plus a plain C++ reference model.
- **Measurement:** same part and clock for every variant; fixed loop bounds or `LOOP_TRIPCOUNT`; co-simulation for real latency; one results-table row per variant, with a matching git tag.
- **Interface:** `m_axi` for data, `s_axilite` for control from the start, so moving to the KR260 later is mostly packaging.
- **Builds:** scripted (Tcl / `hls_config.cfg`), not IDE projects. HLS output folders go in `.gitignore`.

## Open issues / blockers
- `C:\Users\Ellris` (the home folder) is itself a git repo, and this project folder sits inside it. Give the project its own repo before committing anything.
- Vitis version not chosen yet. Everyone needs the same one.
- GitHub repo and access for all four members not created yet.
- Split week-1 roles (suggested: A = Python export, B = HLS conv kernel, C = infrastructure and C++ reference, D = residual/pool/FC kernels and fixed-point simulation).

## Next steps
1. Initialize the project git repo (separate from the home folder) and push to GitHub; add all members.
2. Set up the repo structure: `python/`, `data/`, `hls/{src,tb,ref,scripts}`, `results/`, `docs/`, plus `.gitignore`.
3. Pin the Python environment (`requirements.txt`) and the Vitis version in the README.
4. Starter Python script: load ResNet-8, check CIFAR-10 accuracy, fold BN, export headers and per-layer test vectors.
5. HLS skeleton: top function with `m_axi`/`s_axilite` interfaces, float 3×3 conv kernel, testbench, build script.
6. First baseline synthesis of a single conv layer, recorded in `results/`.

## How to reproduce
N/A (planning session).
