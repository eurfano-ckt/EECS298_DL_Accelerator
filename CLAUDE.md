# EECS298 ResNet-8 DL Accelerator — instructions for Claude sessions

## Session handoff log (required)
Every session must keep a handoff log the group can share:

- One file per session: `docs/handoff/YYYY-MM-DD_<short-topic>.md`, written from `docs/handoff/TEMPLATE.md`.
  Using a separate file per session prevents merge conflicts when teammates work at the same time.
- Add a one-line entry to `docs/handoff/README.md` (newest first).
- Create the log at the start of the session and update it as work happens, not only at the end.
- Record what failed and the dead ends as well as what worked. Include real numbers whenever you have them
  (latency in cycles, II, LUT/FF/DSP/BRAM, accuracy, error vs. float reference) and the tool version and clock used.
- Write it for a teammate who wasn't in the session: include file paths, commands to reproduce results, and decisions with their reasons.

## Project context
- Target: AMD Kria KR260 (K26 SOM), Vitis HLS. ResNet-8 inference on CIFAR-10.
- Proposal: pretrained ResNet-8 → PyTorch golden reference → HLS baseline → pipelining / unrolling / partitioning / line buffers / fixed-point.
- Use the same part and clock for every variant so the comparisons are fair.
