# Dataflow track: handoff logs

Session logs for the `dataflow/` side track only (the team's main-line logs are in `docs/handoff/`).
One file per session (copy `TEMPLATE.md`), newest first.

| Date | Log | Summary |
|------|-----|---------|
| 2026-11-29 | [df_v1 functional](2026-11-29_dataflow-v1-functional.md) | Dataflow ResNet-8 (18 processes, float) written and verified natively: max err ≤1.05e-5, acc 0.8614, no deadlock; skip FIFO minimums 1535/1024/1024; model ≈209K cycles/image at ≈425 DSP; not synthesized yet |
