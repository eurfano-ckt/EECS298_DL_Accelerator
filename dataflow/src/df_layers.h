// Dataflow ResNet-8: streaming layer templates.
//
// Stream format everywhere: one value per stream beat, HWC order (row by row, pixel by pixel, channel
// innermost). Every process loops over n_images, so consecutive images overlap across the pipeline.
//
// Pragmas here are written for Vitis HLS 2023.2 but have NOT been through csynth yet (no Vitis on the
// machine this was written on). See dataflow/docs/DESIGN.md, "What to check first in csynth".
#pragma once
#include <hls_stream.h>
#include "df_top.h"

// Balanced adder tree over N values (any N). The C++ addition order is fixed by the template, so the
// float result is the same in C simulation and RTL, and the tree depth is ceil(log2 N) adders, not N.
template <int N> struct TreeSum {
    static acc_t run(const acc_t *v) { return TreeSum<N / 2>::run(v) + TreeSum<N - N / 2>::run(v + N / 2); }
};
template <> struct TreeSum<1> {
    static acc_t run(const acc_t *v) { return v[0]; }
};

// One convolution layer as its own hardware block.
//   TAP      : debug tap id (also makes every layer a distinct function, so Vitis gives each its own ROM)
//   SIMD, PE : input / output channels processed per cycle (SIMD*PE multipliers)
// Weights are [COUT][K*K][CIN] (dataflow/python/export_layers.py).
//
// Line buffer: the last K input rows, lb[row % K][w][c]. For each output row we first read the input
// rows it needs (rows that are no longer needed get overwritten), then compute the row. Stride 2 and
// the 1x1 shortcut use the same code; rows never needed are read and dropped (DRAIN).
//
// Float accumulation without the v0 II=4 problem: the pipelined MAC loop runs output-channel group
// (og) innermost, so acc[og] is updated again only OG iterations later. If OG >= fadd latency (4) the
// loop reaches II=1; otherwise II = ceil(4/OG) (balance.py models this).
template <int TAP, int CIN, int COUT, int H, int W, int K, int S, int P, bool RELU, int SIMD, int PE>
void conv_layer(hls::stream<data_t> &in, hls::stream<data_t> &out,
                const wt_t wts[COUT][K * K][CIN], const wt_t bias[COUT], int n_images) {
    static_assert(CIN % SIMD == 0, "SIMD must divide CIN");
    static_assert(COUT % PE == 0, "PE must divide COUT");
    constexpr int HO = (H + 2 * P - K) / S + 1;
    constexpr int WO = (W + 2 * P - K) / S + 1;
    constexpr int KK = K * K, CG = CIN / SIMD, OG = COUT / PE;
#pragma HLS ARRAY_PARTITION variable=wts dim=1 type=cyclic factor=PE
#pragma HLS ARRAY_PARTITION variable=wts dim=3 type=cyclic factor=SIMD

    data_t lb[K][W][CIN];
#pragma HLS ARRAY_PARTITION variable=lb dim=3 type=cyclic factor=SIMD
    acc_t acc[OG][PE];
#pragma HLS ARRAY_PARTITION variable=acc dim=2 type=complete

IMG:
    for (int img = 0; img < n_images; img++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=1
        int rows_read = 0;
    ROW:
        for (int oh = 0; oh < HO; oh++) {
            int last = oh * S - P + K - 1;  // last input row this output row needs
            if (last > H - 1) last = H - 1;
        READ_ROWS:
            for (; rows_read <= last; rows_read++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=2
            READ_PX:
                for (int i = 0; i < W * CIN; i++) {
#pragma HLS PIPELINE II=1
                    lb[rows_read % K][i / CIN][i % CIN] = in.read();
                }
            }
        COL:
            for (int ow = 0; ow < WO; ow++) {
            INIT:
                for (int og = 0; og < OG; og++) {
#pragma HLS PIPELINE II=1
                    for (int pe = 0; pe < PE; pe++) acc[og][pe] = bias[og * PE + pe];
                }
            MAC:
                for (int it = 0; it < KK * CG * OG; it++) {
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=acc type=inter direction=RAW dependent=true distance=OG
                    const int og = it % OG;
                    const int cg = (it / OG) % CG;
                    const int kk = it / (OG * CG);
                    const int ih = oh * S - P + kk / K;
                    const int iw = ow * S - P + kk % K;
                    const bool valid = ih >= 0 && ih < H && iw >= 0 && iw < W;
                    const int r = valid ? ih % K : 0;
                    const int c = valid ? iw : 0;
                    data_t x[SIMD];
#pragma HLS ARRAY_PARTITION variable=x type=complete
                    for (int s = 0; s < SIMD; s++) x[s] = valid ? lb[r][c][cg * SIMD + s] : (data_t)0;
                    for (int pe = 0; pe < PE; pe++) {
                        acc_t prod[SIMD];
#pragma HLS ARRAY_PARTITION variable=prod type=complete
                        for (int s = 0; s < SIMD; s++) prod[s] = wts[og * PE + pe][kk][cg * SIMD + s] * x[s];
                        acc[og][pe] += TreeSum<SIMD>::run(prod);
                    }
                }
            WRITE:
                for (int co = 0; co < COUT; co++) {
#pragma HLS PIPELINE II=1
                    acc_t v = acc[co / PE][co % PE];
                    if (RELU && v < 0) v = 0;
                    out.write((data_t)v);
                    DF_TAP(TAP, img, co, oh, ow, v);
                }
            }
        }
    DRAIN:
        for (; rows_read < H; rows_read++) {
#pragma HLS LOOP_TRIPCOUNT min=0 max=1
            for (int i = 0; i < W * CIN; i++) {
#pragma HLS PIPELINE II=1
                (void)in.read();
            }
        }
    }
}

// Fork one stream into two (main path + residual skip path).
template <int N>
void dup_stream(hls::stream<data_t> &in, hls::stream<data_t> &a, hls::stream<data_t> &b, int n_images) {
IMG:
    for (int img = 0; img < n_images; img++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=1
    DUP:
        for (int i = 0; i < N; i++) {
#pragma HLS PIPELINE II=1
            const data_t v = in.read();
            a.write(v);
            b.write(v);
        }
    }
}

// Residual join: out = relu(main + skip). Reads main first, then skip (fixed order for the native model).
template <int TAP, int C, int H, int W>
void add_relu(hls::stream<data_t> &main_in, hls::stream<data_t> &skip_in, hls::stream<data_t> &out,
              int n_images) {
IMG:
    for (int img = 0; img < n_images; img++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=1
    ADD:
        for (int i = 0; i < H * W * C; i++) {
#pragma HLS PIPELINE II=1
            const data_t m = main_in.read();
            const data_t s = skip_in.read();
            data_t v = m + s;
            if (v < 0) v = 0;
            out.write(v);
            DF_TAP(TAP, img, i % C, i / (W * C), (i / C) % W, v);
        }
    }
}
