// ResNet-8 accelerator — v0 BASELINE (unoptimized, float).
//
// Design intent (from the proposal): layers run sequentially on ONE shared conv engine,
// with explicit on-chip feature-map buffers. No PIPELINE/UNROLL/ARRAY_PARTITION here on purpose:
// this is the reference point every optimized variant is compared against.
// (Vitis HLS may still auto-pipeline inner loops; v0 scripts turn that off, see hls/scripts.)
//
// Memory:
//   weights : RESNET8_PARAMS, one flat ROM (77,706 floats ≈ 304 KB) — BRAM
//   fmaps   : 3 ping-pong buffers of FMAP_MAX floats (64 KB each)
//   I/O     : m_axi (DDR) for input/output, s_axilite for control
//
// IMPORTANT: conv2d must be the ONLY function that reads RESNET8_PARAMS. Vitis HLS builds a separate
// copy of a global ROM for every function that reads it (even through a pointer argument), and a
// second 140-BRAM_18K copy made v0 overflow the K26 (375/288 BRAM_18K). That's why the FC layer
// runs on conv2d as a 1x1 convolution over the pooled 64x1x1 vector.
#include "resnet8.h"
#include "../../data/weights/resnet8_weights.h"

#ifndef __SYNTHESIS__
resnet8_debug_fn resnet8_debug_hook = 0;
#define DBG(name, buf, n) do { if (resnet8_debug_hook) resnet8_debug_hook(name, buf, n); } while (0)
#else
#define DBG(name, buf, n)
#endif

// Generic convolution, out[co][oh][ow] = b[co] + sum_{ci,kh,kw} w[co][ci][kh][kw] * in[ci][ih][iw]
// with ih = oh*stride + kh - pad (zero outside the image). Optional ReLU.
static void conv2d(const data_t in[FMAP_MAX], data_t out[FMAP_MAX],
                   int cin, int h, int w, int cout, int k, int stride, int pad,
                   int w_off, int b_off, bool relu) {
    const int ho = (h + 2 * pad - k) / stride + 1;
    const int wo = (w + 2 * pad - k) / stride + 1;
CO: for (int co = 0; co < cout; co++) {
#pragma HLS LOOP_TRIPCOUNT min=10 max=64
    OH: for (int oh = 0; oh < ho; oh++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=32
        OW: for (int ow = 0; ow < wo; ow++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=32
                data_t acc = RESNET8_PARAMS[b_off + co];
            CI: for (int ci = 0; ci < cin; ci++) {
#pragma HLS LOOP_TRIPCOUNT min=3 max=64
                KH: for (int kh = 0; kh < k; kh++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=3
                    KW: for (int kw = 0; kw < k; kw++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=3
                            const int ih = oh * stride + kh - pad;
                            const int iw = ow * stride + kw - pad;
                            if (ih >= 0 && ih < h && iw >= 0 && iw < w) {
                                const data_t wv = RESNET8_PARAMS[w_off + ((co * cin + ci) * k + kh) * k + kw];
                                acc += wv * in[(ci * h + ih) * w + iw];
                            }
                        }
                    }
                }
                if (relu && acc < 0) acc = 0;
                out[(co * ho + oh) * wo + ow] = acc;
            }
        }
    }
}

// out[i] = relu(a[i] + b[i]); out may alias a.
static void add_relu(const data_t a[FMAP_MAX], const data_t b[FMAP_MAX], data_t out[FMAP_MAX], int n) {
ADD: for (int i = 0; i < n; i++) {
#pragma HLS LOOP_TRIPCOUNT min=4096 max=16384
        data_t s = a[i] + b[i];
        out[i] = s < 0 ? (data_t)0 : s;
    }
}

// Global average pool: [64][8][8] -> [64][1][1] (written to the start of out).
static void avgpool(const data_t in[FMAP_MAX], data_t out[FMAP_MAX]) {
POOL: for (int c = 0; c < 64; c++) {
        data_t s = 0;
    POOL_PX: for (int i = 0; i < 64; i++) s += in[c * 64 + i];
        out[c] = s / (data_t)64;
    }
}

void resnet8_top(const data_t *in, data_t *out) {
#pragma HLS INTERFACE mode=m_axi port=in  offset=slave bundle=gmem depth=3072
#pragma HLS INTERFACE mode=m_axi port=out offset=slave bundle=gmem depth=10
#pragma HLS INTERFACE mode=s_axilite port=return

    static data_t X[FMAP_MAX], T[FMAP_MAX], U[FMAP_MAX];

LOAD: for (int i = 0; i < IN_SIZE; i++) X[i] = in[i];

    // conv0: 3x32x32 -> 16x32x32
    conv2d(X, T, 3, 32, 32, 16, 3, 1, 1, OFF_CONV0_W, OFF_CONV0_B, true);        DBG("conv0", T, 16 * 32 * 32);

    // stack1 (identity shortcut): input T
    conv2d(T, U, 16, 32, 32, 16, 3, 1, 1, OFF_S1_CONV1_W, OFF_S1_CONV1_B, true); DBG("s1_conv1", U, 16 * 32 * 32);
    conv2d(U, X, 16, 32, 32, 16, 3, 1, 1, OFF_S1_CONV2_W, OFF_S1_CONV2_B, false);DBG("s1_conv2", X, 16 * 32 * 32);
    add_relu(X, T, X, 16 * 32 * 32);                                             DBG("s1_out", X, 16 * 32 * 32);

    // stack2 (1x1 stride-2 shortcut): input X
    conv2d(X, T, 16, 32, 32, 32, 3, 2, 1, OFF_S2_CONV1_W, OFF_S2_CONV1_B, true); DBG("s2_conv1", T, 32 * 16 * 16);
    conv2d(T, U, 32, 16, 16, 32, 3, 1, 1, OFF_S2_CONV2_W, OFF_S2_CONV2_B, false);DBG("s2_conv2", U, 32 * 16 * 16);
    conv2d(X, T, 16, 32, 32, 32, 1, 2, 0, OFF_S2_SHORT_W, OFF_S2_SHORT_B, false);DBG("s2_short", T, 32 * 16 * 16);
    add_relu(U, T, X, 32 * 16 * 16);                                             DBG("s2_out", X, 32 * 16 * 16);

    // stack3 (1x1 stride-2 shortcut): input X
    conv2d(X, T, 32, 16, 16, 64, 3, 2, 1, OFF_S3_CONV1_W, OFF_S3_CONV1_B, true); DBG("s3_conv1", T, 64 * 8 * 8);
    conv2d(T, U, 64, 8, 8, 64, 3, 1, 1, OFF_S3_CONV2_W, OFF_S3_CONV2_B, false);  DBG("s3_conv2", U, 64 * 8 * 8);
    conv2d(X, T, 32, 16, 16, 64, 1, 2, 0, OFF_S3_SHORT_W, OFF_S3_SHORT_B, false);DBG("s3_short", T, 64 * 8 * 8);
    add_relu(U, T, X, 64 * 8 * 8);                                               DBG("s3_out", X, 64 * 8 * 8);

    // pool + FC. FC weights [10][64] = a 1x1 conv [Cout=10][Cin=64][1][1] on a 64x1x1 input.
    avgpool(X, T);                                                               DBG("pool", T, 64);
    conv2d(T, U, 64, 1, 1, NUM_CLASSES, 1, 1, 0, OFF_FC_W, OFF_FC_B, false);     DBG("logits", U, NUM_CLASSES);

STORE: for (int i = 0; i < NUM_CLASSES; i++) out[i] = U[i];
}
