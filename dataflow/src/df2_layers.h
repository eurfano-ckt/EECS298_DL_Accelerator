// df_v2: fixed-point streaming layer templates. Same structure and loop order as df_v1
// (dataflow/src/df_layers.h); what changes:
//   * integer types per layer (Q_* / A_* structs in df2_qparams.h, generated from the quantization study);
//   * weights are PACKED: one ROM word holds the SIMD weights a lane group reads together
//     (wts[COUT][K*K*CIN/SIMD], lane s at bits [s*WB, s*WB+WB)), partitioned only by PE. A 6-bit x 8 word
//     is one 48-bit read, instead of 8 tiny banks that would each waste a whole BRAM_18K;
//   * accumulation is an exact integer add (1 cycle), so the float II problem of df_v1 can't happen;
//   * each output is rounded + saturated once, on the way out (df_requant).
#pragma once
#include <hls_stream.h>
#include "df2_top.h"

template <class T, int N> struct TreeSumQ {
    static T run(const T *v) { return TreeSumQ<T, N / 2>::run(v) + TreeSumQ<T, N - N / 2>::run(v + N / 2); }
};
template <class T> struct TreeSumQ<T, 1> {
    static T run(const T *v) { return v[0]; }
};

template <int TAP, class Q, int CIN, int COUT, int H, int W, int K, int S, int P, int SIMD, int PE>
void conv_layer_q(hls::stream<typename Q::in_t> &in, hls::stream<typename Q::out_t> &out,
                  const typename Q::word_t wts[COUT][K * K * CIN / SIMD], const typename Q::acc_t bias[COUT],
                  int n_images) {
    static_assert(CIN % SIMD == 0, "SIMD must divide CIN");
    static_assert(COUT % PE == 0, "PE must divide COUT");
    static_assert(Q::SIMD == SIMD && Q::PE == PE, "df2_qparams.h was generated for another df_config_v1b.h");
    typedef typename Q::in_t in_t;
    typedef typename Q::acc_t acc_t;
    constexpr int HO = (H + 2 * P - K) / S + 1;
    constexpr int WO = (W + 2 * P - K) / S + 1;
    constexpr int KK = K * K, CG = CIN / SIMD, OG = COUT / PE;
#pragma HLS ARRAY_PARTITION variable=wts dim=1 type=cyclic factor=PE

    in_t lb[K][W][CIN];
#pragma HLS ARRAY_PARTITION variable=lb dim=3 type=cyclic factor=SIMD
    acc_t acc[OG][PE];
#pragma HLS ARRAY_PARTITION variable=acc dim=2 type=complete

IMG:
    for (int img = 0; img < n_images; img++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=1
        int rows_read = 0;
    ROW:
        for (int oh = 0; oh < HO; oh++) {
            int last = oh * S - P + K - 1;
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
                    in_t x[SIMD];
#pragma HLS ARRAY_PARTITION variable=x type=complete
                    for (int s = 0; s < SIMD; s++) x[s] = valid ? lb[r][c][cg * SIMD + s] : (in_t)0;
                    for (int pe = 0; pe < PE; pe++) {
                        const typename Q::word_t word = wts[og * PE + pe][kk * CG + cg];
                        acc_t prod[SIMD];
#pragma HLS ARRAY_PARTITION variable=prod type=complete
                        for (int s = 0; s < SIMD; s++) prod[s] = (acc_t)(df_lane<Q::WB>(word, s) * x[s]);
                        acc[og][pe] += TreeSumQ<acc_t, SIMD>::run(prod);
                    }
                }
            WRITE:
                for (int co = 0; co < COUT; co++) {
#pragma HLS PIPELINE II=1
                    const typename Q::wide_t v =
                        df_requant<Q::SHIFT, Q::LO, Q::HI, typename Q::wide_t>(acc[co / PE][co % PE]);
                    out.write((typename Q::out_t)v);
                    DF2_TAP(TAP, img, co, oh, ow, v);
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

template <class T, int N>
void dup_stream_q(hls::stream<T> &in, hls::stream<T> &a, hls::stream<T> &b, int n_images) {
IMG:
    for (int img = 0; img < n_images; img++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=1
    DUP:
        for (int i = 0; i < N; i++) {
#pragma HLS PIPELINE II=1
            const T v = in.read();
            a.write(v);
            b.write(v);
        }
    }
}

// out = relu(main + skip): both aligned to the finer binary point, exact add, one round + saturate.
template <int TAP, class A, int C, int H, int W>
void add_relu_q(hls::stream<typename A::main_t> &main_in, hls::stream<typename A::skip_t> &skip_in,
                hls::stream<typename A::out_t> &out, int n_images) {
    typedef typename A::sum_t sum_t;
IMG:
    for (int img = 0; img < n_images; img++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=1
    ADD:
        for (int i = 0; i < H * W * C; i++) {
#pragma HLS PIPELINE II=1
            const sum_t m = main_in.read();
            const sum_t s = skip_in.read();
            const sum_t t = (m << A::SH_MAIN) + (s << A::SH_SKIP);
            const typename A::wide_t v = df_requant<A::SHIFT, 0, A::HI, typename A::wide_t>(t);
            out.write((typename A::out_t)v);
            DF2_TAP(TAP, img, i % C, i / (W * C), (i / C) % W, v);
        }
    }
}
