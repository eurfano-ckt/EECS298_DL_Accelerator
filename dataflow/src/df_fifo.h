// FIFO depths for the dataflow design (values, not bytes).
//
// Plain chain FIFOs can't deadlock at any depth >= 1, so they use the Vitis default of 2. The three
// residual "skip" FIFOs hold the shortcut data while the main path (two convs) catches up. They
// MUST be deep enough, or the design deadlocks: the fork can't write to the full skip FIFO, so the main path
// starves, so the add never drains the skip FIFO.
//
// Find the minimum depths with:   bash dataflow/scripts/build_native.sh --fifo-search
// (exact for deadlock-freedom; see dataflow/docs/DESIGN.md). Keep a margin above the minimum: the native
// model reads/writes two streams one after the other where the RTL does both in the same cycle,
// which can need up to ~1 more slot, and deeper FIFOs also reduce stalls.
#pragma once

#define FIFO_CHAIN 2
// Measured minimum (2026-11-29, --fifo-search, df_v1 line buffer): s1 1535, s2 1024, s3 1024.
// s1 = 3 input rows (3 x 32 x 16 = 1536) minus 1 value held in the 2-deep chain FIFOs; s2/s3 = 2 shortcut
// output rows (2 x 512). Chosen with margin; ~4 + 3 + 3 BRAM_18K as 32-bit FIFOs (vs 90 for v0's 3 fmap buffers).
#define FIFO_S1_SKIP 2048
#define FIFO_S2_SKIP 1280
#define FIFO_S3_SKIP 1280
