// Dataflow ResNet-8: top-level interface (shared by the kernel and the testbench).
#pragma once
#include "df_types.h"

#define DF_IN_SIZE (3 * 32 * 32)  // one image, [C][H][W], pixel/255 (same as v0)
#define DF_NUM_CLASSES 10

// Runs n_images back to back through the layer pipeline.
//   in : n_images x [3][32][32]  (CHW, same layout as v0 and data/vectors)
//   out: n_images x [10] logits
void df_top(const data_t *in, data_t *out, int n_images);

// ---- C-simulation-only per-layer taps (compiled out in synthesis) ---------------------------------
// Each stage reports every value it produces with its (c, h, w) position, so the testbench can compare
// whole layers against data/vectors/golden_<layer>.bin even though the data moves as HWC streams.
// Every tap has exactly one writer (one process), which keeps this safe in the threaded native mode.
enum DfTap {
    TAP_CONV0, TAP_S1_CONV1, TAP_S1_CONV2, TAP_S1_OUT,
    TAP_S2_CONV1, TAP_S2_CONV2, TAP_S2_SHORT, TAP_S2_OUT,
    TAP_S3_CONV1, TAP_S3_CONV2, TAP_S3_SHORT, TAP_S3_OUT,
    TAP_POOL, TAP_LOGITS, TAP_COUNT
};
#ifndef __SYNTHESIS__
typedef void (*df_tap_fn)(int tap, int img, int c, int h, int w, float v);
extern df_tap_fn df_tap_hook;
#define DF_TAP(tap, img, c, h, w, v) \
    do { if (df_tap_hook) df_tap_hook(tap, img, c, h, w, (float)(v)); } while (0)
#else
#define DF_TAP(tap, img, c, h, w, v)
#endif
