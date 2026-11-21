// ResNet-8 accelerator — shared definitions.
#pragma once

typedef float data_t;   // v0 baseline: float. Fixed-point variants will change this typedef.

// Network dimensions
#define IN_C 3
#define IN_H 32
#define IN_W 32
#define IN_SIZE (IN_C * IN_H * IN_W)       // 3072
#define NUM_CLASSES 10
#define FMAP_MAX (16 * 32 * 32)            // largest feature map: 16x32x32 = 16384 values

// Top-level kernel. in: [3][32][32] pixel/255, out: [10] logits.
void resnet8_top(const data_t *in, data_t *out);

// ---- C-simulation-only debug hook (ignored in synthesis) -------------------------------
// The testbench can install a callback that receives every intermediate layer output,
// so mismatches can be traced to a specific layer. Layer names match data/vectors/manifest.json.
#ifndef __SYNTHESIS__
typedef void (*resnet8_debug_fn)(const char *layer, const data_t *buf, int n);
extern resnet8_debug_fn resnet8_debug_hook;
#endif
