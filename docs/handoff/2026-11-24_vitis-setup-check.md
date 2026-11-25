# Session handoff — 2026-11-24 — Vitis 2023.2 setup check for the v0 baseline

**Author / driver:** Ellris (with Claude)  
**Tools:** Vitis HLS 2023.2 (`N:\Xilinx\Vitis_HLS\2023.2`), part `xck26-sfvc784-2LV-c`, clock **100 MHz (10 ns), agreed by the team**  
**Branch / commit:** `main` @ `0955fd2`

## TL;DR
Vitis HLS 2023.2 works, and **the v0 baseline is done and fits**. It meets 100 MHz (7.30 ns) and takes **≈124,976,780 cycles ≈ 1.25 s per image** (10 cycles per MAC). Usage: LUT 4,398 (3%), FF 3,158 (1%), DSP 12, **BRAM_18K 234/288 (81%)**, URAM 0. C simulation matches PyTorch within 1e-5 per layer, and accuracy is 86.14%. The first synthesis overflowed BRAM (130%) because of a duplicated weight ROM. That was fixed by running the FC layer on the shared conv engine. Next: v1 pipelining.

## Tasks done
- [x] Located the Vitis install: `N:\Xilinx` (local disk, 165 GB free), with Vitis_HLS, Vitis, Vivado and Model_Composer 2023.2. It's **not on PATH**; the Start-menu "Vitis HLS 2023.2 Command Prompt" sets it up.
- [x] Repo in sync with `origin/main`, and the golden and test-set vectors are present in `data/vectors/`.

- [x] Updated the README pinned-tools table and the Vitis commands, and the results header, to Vitis 2023.2 / 100 MHz.
- [x] Confirmed the K26 part is installed (`set_part xck26-sfvc784-2LV-c` in a throwaway project).
- [x] Ran `hls/scripts/v0_baseline.tcl` with `STEPS=csim`. It passes and needed **no changes**; this is its first real run, since it was untested when written.

## Experiments
| ID | Change / variant | Result | Verdict |
|----|------------------|--------|---------|
| E1 | `set_part xck26-sfvc784-2LV-c` in vitis_hls 2023.2 | accepted (`get_part` returns it), 7 s | worked |
| E2 | v0_baseline C simulation (Vitis 2023.2, GCC, 10 golden images) | per-layer max err ≤ 1.0e-5 (worst: `s3_out` 1.0e-5, logits 4.8e-6), **PASS**, ~10 s total | worked. Matches the native clang build |
| E3 | v0_baseline synthesis, first version (`STEPS=csynth`, 14 s) | timing 7.30 ns; LUT 4,592 / FF 3,314 / DSP 12 / **BRAM_18K 375 (130%)** / URAM 0; latency ≈124,974,150 cycles (1.25 s), derived per layer | synthesized, but **doesn't fit** (duplicate weight ROM) |
| E4 | Fix attempt 1: pass the ROM to `conv2d`/`pool_fc` as a pointer argument | still 140 BRAM_18K in `conv2d` **and** at the top level | didn't work: Vitis traces the pointer back to the global and still duplicates the ROM |
| E5 | Fix attempt 2: FC layer runs on `conv2d` as a 1×1 conv (Cout=10, Cin=64) over the pooled vector; `conv2d` is the only reader of the ROM | **BRAM_18K 234 (81%)**, LUT 4,398, FF 3,158, DSP 12, 7.30 ns; latency 124,976,780 cycles (+2,630, FC 8,411 vs 5,790); native and csim PASS, acc 0.8614 | **worked**. This is the final v0 |

## What worked
- Running vitis_hls headless from scripts: `cmd /c "N:\Xilinx\Vitis_HLS\2023.2\bin\vitis_hls.bat -f hls/scripts/v0_baseline.tcl"` from the repo root.
- The testbench found `data/` from the absolute path the Tcl script passes in.
- `config_compile -pipeline_loops 0` (turns off auto-pipelining for the baseline) is accepted by 2023.2.

- The three `add_relu` calls were inlined with fixed trip counts, so their latencies (131,072 / 65,536 / 32,768) are exact.
- Synthesis is fast (14 s), so trying out variants is cheap.

## What didn't work (and why)
- **BRAM over budget (130%) in the first v0.** `RESNET8_PARAMS` is a global ROM read both inside `conv2d` (not inlined) and in `pool_fc` (inlined into the top function), so HLS built **two** 140-BRAM_18K copies. Passing the ROM as a pointer argument did **not** help (E4). What worked (E5): make `conv2d` the only function that reads the ROM. **Rule for all variants: only one function may read `RESNET8_PARAMS`.** This is written at the top of `resnet8.cpp`.
- **The report's latency is misleading for a shared conv engine.** It says min 659,242 / max 3,361,715,002 cycles, because the "max" combines every loop's largest trip count at once. The real latency was derived from the exact per-iteration numbers in `conv2d_csynth.rpt`. The formula and per-layer table are in `results/v0_baseline_float/README.md`. Any future variant that keeps one shared `conv2d` needs the same treatment, or co-simulation.
- **Co-simulation not run:** ~1.25×10^8 cycles of RTL simulation would take hours. Run it once the design is faster.
- Note (not a failure): 2023.2 prints `vitis_hls executable is being deprecated`. It's only a notice. Note: 2023.2 prints `vitis_hls executable is being deprecated, consider vitis-run --mode hls --tcl`. That's only a notice, and the classic flow works fine in 2023.2.

## Decisions made
- **Clock: 100 MHz (10 ns)** for every variant. Agreed by the team.
- **Vitis version: 2023.2** for everyone. This version uses the classic Tcl flow (`vitis_hls -f`), so `hls/scripts/v0_baseline.tcl` is the script to use. `v0_baseline.cfg` is for 2024.2+ and doesn't apply.

## Open issues / blockers
- Vitis is not on PATH. Use the full path below, or open the "Vitis HLS 2023.2 Command Prompt" from the Start menu.
- BRAM is at 81% in float. Optimized variants that partition arrays or add line buffers will need more, so watch it. Options: move feature buffers to URAM (64 available, unused), or the fixed-point variant (16-bit weights halve the ROM to ~70 BRAM_18K).

## Decisions made (continued)
- **FC runs on the shared conv engine** as a 1×1 conv. This keeps a single weight ROM and fits the proposal's "shared compute hardware". `pool_fc` was replaced by `avgpool` + `conv2d`.

## Next steps
1. ~~Commit and tag~~ **Done:** commit `1db0a7e`, annotated tag `v0_baseline_float` (pushed). Measure every speedup against this tag: `git checkout v0_baseline_float`.
2. v1 pipelining, with this in mind: the KW loop body is 9 cycles because of a chain of loads, then fmul (3), then fadd (4) feeding the next iteration. Pipelining the inner loop in float will be limited to II≈4 by that fadd dependency. Expect roughly a 2× gain, not 9×, until the accumulation is restructured or switched to fixed-point.
3. Teammates on Windows: install Vitis HLS 2023.2 with Zynq UltraScale+ device support, then run the commands below and expect PASS.

## How to reproduce
```powershell
# from the repo root, after: python python/export.py
cmd /c "set STEPS=csim&& N:\Xilinx\Vitis_HLS\2023.2\bin\vitis_hls.bat -f hls/scripts/v0_baseline.tcl"
# synthesis:
cmd /c "set STEPS=csynth&& N:\Xilinx\Vitis_HLS\2023.2\bin\vitis_hls.bat -f hls/scripts/v0_baseline.tcl"
```
(Replace `N:\Xilinx` with your own install folder.)
