# Session handoff — 2026-11-28 — Repo review and next-step plan (Malak)

**Author / driver:** Malak (with Claude)  
**Tools:** UCI HPC3 (Linux, hpc3-15-16): g++ 11.5.0, Python 3.13.9 + repo `.venv` (torch 2.11.0+cpu), **no Vitis HLS, no `gh`**. Part `xck26-sfvc784-2LV-c`, clock 100 MHz (unchanged)  
**Branch / commit:** `malak/dev` (local, from `main` @ `213d756`; nothing committed yet)

## TL;DR
Reviewed everything up to the `v0_baseline_float` tag, plus the proposal PDF. Then set up a Python env on HPC3 and reproduced v0 natively: PASS, 86.14%. The weight export turned out not to be reproducible across machines (E2). The v0 float baseline is solid and verified: 86.14% accuracy, ≈125.0 M cycles (1.25 s) per image at 100 MHz, 10 cycles/MAC, BRAM_18K 234/288 (81%). BRAM is the tightest resource. The float `fadd` loop-carried dependency is the main latency limit. Nothing has been started toward a KR260 bitstream or board run yet, although the proposal promises one. Next: Malak picks one optimization track on `malak/dev` (see Next steps). Synthesis runs on Ellris's machine until Vitis is installed on HPC3.

## Tasks done
- [x] Read all code (`python/`, `hls/`), scripts, the three earlier handoff logs, `results/`, and the csynth reports.
- [x] Read the proposal (`ACM_Conference_Proceedings_Primary_Article_Template.pdf`, untracked in the repo root; the kickoff log calls it `ResNet8_DL_Accelerator.pdf`).
- [x] Checked which tools are on HPC3 (see the Tools line).
- [x] Created the branch `malak/dev`; set up `.venv`; downloaded CIFAR-10; ran export + both checks (E1–E4).

## Experiments
Environment: HPC3 node hpc3-15-16 (Rocky 9.7, 4 cores, AVX-512), `.venv` with Python 3.13.9, torch 2.11.0+cpu, torchvision 0.26.0+cpu, numpy 2.5.4, g++ 11.5.0.

| ID | Change / variant | Result | Verdict |
|----|------------------|--------|---------|
| E1 | `python python/export.py` (CPU) | original acc 0.8614, folded acc 0.8614, max logit diff 7.6e-6; 3 min 35 s | ran, **but changed `data/weights/*`** (see E2) |
| E2 | Compared the regenerated `weights.bin` with the committed one | 9,295 of 77,706 values differ, max abs diff 1.2e-7 (≤16 ULP, mostly 1). Only BN-folded tensors; `*_short_*` and `fc_*` are identical. The new file's sha256 `2d548a2b…` is **identical to the GPU-folded weights of the first commit `1c295e0`**, not the committed CPU fold `f8da62ed…` | **real problem: the export is still not reproducible across machines.** Restored the committed files with `git checkout -- data/weights/` |
| E3 | `python python/verify_export.py` (committed weights, golden vectors from E1) | per-layer max err ≤ 8.1e-6, acc **0.8614**, PASS, 28 s | worked |
| E4 | `bash hls/scripts/build_native.sh --n-acc 10000` (g++ -O2) | per-layer max err ≤ 8.6e-6, acc **0.8614**, PASS, 2 min 51 s | worked. v0 reproduces on HPC3 |

## What worked
- CPU-only `.venv` on HPC3 (`pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu`, then `pip install -r requirements.txt`) works with Python 3.13.
- The native g++ build reproduces v0 exactly (E4), so functional work can go ahead on HPC3 without Vitis.

## What didn't work (and why)
- **The weight export still depends on the machine.** Folding on the CPU (commit `0955fd2`) fixed GPU-vs-CPU but not CPU-vs-CPU. An AVX-512 Linux CPU gives the same bits as the original GPU fold, while Ellris's Windows CPU gives different bits. The likely cause is different vectorized elementwise kernels or FMA use per instruction set. The effect is harmless numerically (≤1.2e-7), but anyone who runs `export.py` on another machine sees `data/weights/*` as modified. **Suggested fix (needs group agreement, since it changes the committed weights once):** fold in float64 and cast to float32 once at the end, or have `export.py` skip rewriting the weights when they only differ at the ULP level.
- The first CIFAR-10 `curl` saved a 388-byte 301 redirect page: cs.toronto.edu now redirects to `cave.cs.toronto.edu`. Use `curl -L`. md5 `c58f30108f718f92721af3b95e74349a`.
- Installing pip into `.venv` on `/share/crsp` is slow (over 10 minutes for torch) because of the network filesystem.
- HPC3 can't run the HLS flow: there's no Vitis module or install.

## Decisions made
- Work on the branch `malak/dev`, not a GitHub fork. It keeps `main` untouched and is easier to merge back.
- Work without Vitis for now: functional development and checks on HPC3 (native build), with synthesis on a teammate's machine until Vitis is installed.

## Open issues / blockers
- **Where Malak runs Vitis 2023.2:** it isn't on HPC3. Options: a personal Windows/Linux machine, a lab PC, or Ellris's machine.
- **Don't commit `data/weights/*` from HPC3.** If `export.py` is run again, restore the files with `git checkout -- data/weights/`.
- **Fork vs branch: decided, branch.** Created the local branch `malak/dev` from `main` @ `213d756`. It isn't pushed yet (no `gh` on HPC3; pushing needs a GitHub token/SSH key with access to `eurfano-ckt/EECS298_DL_Accelerator`).
- **Vitis on HPC3: feasible, not installed yet.** Findings (2026-11-28):
  - OS: Rocky Linux 9.7, glibc 2.34. This is RHEL-9 compatible but not an officially listed OS for 2023.2, so expect "unsupported OS" warnings.
  - `libtinfo.so.5` / `libncurses.so.5` are present in `/usr/lib64`, so the usual RHEL 9 blocker is already solved.
  - No existing install: nothing in `module avail` or `/opt/apps`.
  - Disk: home has only 13 GB free (too small). `/pub/mgamalel` (dfs6b) has a 1 TiB quota with 163 GiB used and 8 M inodes, so install there. dfs6b is not backed up, which is fine for a tool install.
  - Licensing: Vitis HLS needs no license. K26 parts are in the free Vivado Standard edition.
  - The download needs an AMD account login (the user must do it), so Claude can't fetch it.
- **No bitstream / board work yet.** Vivado block design, PYNQ/Ubuntu on the KR260, and the driver all still need to be done. Is the board in hand?
- `hls/ref/` is listed in the README layout but doesn't exist.

## Next steps
- **2026-11-29:** started a separate dataflow track in `dataflow/` (own docs and logs: `dataflow/docs/handoff/`). Nothing in the main line was changed.
See the summary in the chat for this session. In short: v1 = loop reorder + pipeline (break the fadd chain), fixed-point range study in Python, re-layout the export for parallel reads, URAM for feature maps, then the board flow.

## How to reproduce (on HPC3)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision numpy        # CPU build is enough
python python/export.py                     # downloads CIFAR-10 (~170 MB); on HPC3 it DOES change data/weights/* (E2):
git checkout -- data/weights/                # ...so restore the committed weights afterwards
python python/verify_export.py              # expect PASS, acc 0.8614
bash hls/scripts/build_native.sh --n-acc 10000   # expect PASS, acc 0.8614
```
