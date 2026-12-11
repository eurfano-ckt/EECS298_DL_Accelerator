// df_v2 (fixed point): integer types. Every value is an integer with a per-tensor binary point
// (value = integer * 2^-frac); the formats come from dataflow/src/df2_qparams.h (generated).
//
// Vitis (csim / csynth / cosim): ap_int<W> / ap_uint<W>, so every stream, ROM and adder has its exact width.
// Native g++ build (DF_NATIVE): plain int64_t everywhere. That is exact too, because the generator sizes
// every type so no value ever overflows its width (accumulator bounds are worst case), and every narrowing
// is an explicit round + clamp in the code. So the native run and Vitis csim compute the same integers.
#pragma once
#include <stdint.h>

#if defined(DF_NATIVE) && !defined(__SYNTHESIS__)
template <int W> struct df_int { typedef int64_t t; };
template <int W> struct df_uint { typedef int64_t t; };
typedef uint8_t df_pix_t;  // raw 8-bit pixel in DDR
// lane s of a packed weight word (WB-bit two's complement)
template <int WB, class Word> static inline int64_t df_lane(Word word, int s) {
    int64_t v = ((int64_t)word >> (s * WB)) & ((1LL << WB) - 1);
    return v >= (1LL << (WB - 1)) ? v - (1LL << WB) : v;
}
#else
#include <ap_int.h>
template <int W> struct df_int { typedef ap_int<W> t; };
template <int W> struct df_uint { typedef ap_uint<W> t; };
typedef ap_uint<8> df_pix_t;
template <int WB, class Word> static inline ap_int<WB> df_lane(Word word, int s) {
#pragma HLS INLINE
    ap_int<WB> v;
    v.range(WB - 1, 0) = word.range(s * WB + WB - 1, s * WB);
    return v;
}
#endif

// Round half up by SHIFT bits (= AP_RND), or shift left if SHIFT < 0, then clamp to [LO, HI] (= AP_SAT;
// LO = 0 is the ReLU). Done in WIDE, which the generator sized to hold every intermediate.
template <int SHIFT, int LO, int HI, class WIDE, class T>
static inline WIDE df_requant(T v_in) {
#pragma HLS INLINE
    const int SP = SHIFT > 0 ? SHIFT : 1;
    const int SN = SHIFT < 0 ? -SHIFT : 0;
    WIDE v = v_in;
    if (SHIFT > 0) v = (v + (WIDE(1) << (SP - 1))) >> SP;
    else v = v << SN;
    if (v < WIDE(LO)) v = LO;
    if (v > WIDE(HI)) v = HI;
    return v;
}
