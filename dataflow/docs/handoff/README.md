# Dataflow track: handoff logs

Session logs for the `dataflow/` side track only (the team's main-line logs are in `docs/handoff/`).
One file per session (copy `TEMPLATE.md`), newest first.

| Date | Log | Summary |
|------|-----|---------|
| 2026-12-03 | [ACM paper](2026-12-03_paper.md) | ≤6-page ACM sigconf paper in `dataflow/paper/` (5 figures, 3 tables, 18 refs) with the synthesized results: 578× baseline, 100/288 BRAM, 84.94 %. Upload `overleaf_upload.zip` to Overleaf; not compiled locally |
| 2026-11-30 | [csynth results, OG fix, fixed-point df_v2](2026-11-30_csynth-fixes-v1b-v2.md) | df_v1 csynth: 3.72 ms/image (336× v0) but BRAM 352/288 and II=2 on OG=4 layers. Fixes: df_v1b (OG ≥ 8, est. −38% cycles) and df_v2 (mixed fixed point, packed weights): bit-exact vs qsim on 10k, acc 0.8494, est. ~112 BRAM, 221K cycles. Slides 15–21 updated. Not synthesized yet |
| 2026-11-29 | [Mixed-precision quantization study](2026-11-29_quant-study.md) | Exact ap_fixed fake quantization: uniform 8-bit −0.17 pts; mixed precision −1.40 pts at 29.6 BRAM_18K-eq vs −6.16 for uniform 6-bit at the same memory; slides 11–16 added (Vitis numbers TBD) |
| 2026-11-29 | [df_v1 functional](2026-11-29_dataflow-v1-functional.md) | Dataflow ResNet-8 (18 processes, float) written and verified natively: max err ≤1.05e-5, acc 0.8614, no deadlock; skip FIFO minimums 1535/1024/1024; model ≈209K cycles/image at ≈425 DSP; not synthesized yet |
