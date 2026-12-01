// df_v2: fixed-point dataflow ResNet-8 (mixed precision). Same structure as df_v1 (dataflow/src/df_top.cpp),
// with integer types from the quantization study and the OG >= 8 parallelism of df_config_v1b.h.
#pragma once
#include "df_top.h"   // DF_IN_SIZE, DF_NUM_CLASSES, DfTap ids
#include "df2_types.h"

// in : n_images x [3][32][32] raw 8-bit pixels (CHW, same order as data/vectors/test_images_u8.bin)
// out: n_images x [10] integer logits, value = integer * 2^-DF2_LOGIT_FRAC (argmax = the class)
void df2_top(const df_pix_t *in, int *out, int n_images);

#ifndef __SYNTHESIS__
typedef void (*df2_tap_fn)(int tap, int img, int c, int h, int w, long long v);
extern df2_tap_fn df2_tap_hook;
#define DF2_TAP(tap, img, c, h, w, v) \
    do { if (df2_tap_hook) df2_tap_hook(tap, img, c, h, w, (long long)(v)); } while (0)
#else
#define DF2_TAP(tap, img, c, h, w, v)
#endif
