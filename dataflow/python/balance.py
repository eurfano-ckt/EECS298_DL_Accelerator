"""Balance the dataflow pipeline: pick SIMD (input-channel lanes) and PE (output-channel lanes) per conv layer.

    python dataflow/python/balance.py                     # print the plan for the default DSP budget
    python dataflow/python/balance.py --dsp-budget 600    # another budget
    python dataflow/python/balance.py --sweep             # throughput vs DSP budget table
    python dataflow/python/balance.py --write             # also write dataflow/src/df_config.h

In a dataflow design all layers run at once, so images come out every max(stage cycles) cycles. The
search finds the smallest target T such that every layer can reach <= T cycles/image with the total DSP
count within budget, using for each layer the cheapest (SIMD, PE) that meets T.

THE NUMBERS ARE A MODEL, NOT SYNTHESIS. The cycle formula mirrors the loop structure of conv_layer in
dataflow/src/df_layers.h; the constants are from the v0 csynth report (fadd 4 cycles / 2 DSP, fmul
3 cycles / 3 DSP, Vitis 2023.2, xck26, 10 ns). Check against csynth/cosim before trusting them, and update
the constants here when you have real numbers.
"""
import argparse
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CFG = REPO / "dataflow" / "src" / "df_config.h"

# name, Cin, Cout, H, W (input), K, stride, pad  (same order/values as df_top.cpp)
LAYERS = [
    ("conv0",    3, 16, 32, 32, 3, 1, 1),
    ("s1_conv1", 16, 16, 32, 32, 3, 1, 1),
    ("s1_conv2", 16, 16, 32, 32, 3, 1, 1),
    ("s2_conv1", 16, 32, 32, 32, 3, 2, 1),
    ("s2_conv2", 32, 32, 16, 16, 3, 1, 1),
    ("s2_short", 16, 32, 32, 32, 1, 2, 0),
    ("s3_conv1", 32, 64, 16, 16, 3, 2, 1),
    ("s3_conv2", 64, 64, 8, 8, 3, 1, 1),
    ("s3_short", 32, 64, 16, 16, 1, 2, 0),
]

# float32 operator costs on xck26 @ 10 ns, from results/v0_baseline_float/conv2d_csynth.rpt
FADD_LAT, FMUL_LAT = 4, 3
DSP_PER_LANE = 3 + 2          # one fmul (3 DSP) + one fadd (2 DSP) per SIMD x PE lane
LOOP_OVERHEAD = 3             # entry/exit cycles per non-flattened loop (rough)

# Non-conv stages: cycles/image (1 value per cycle per stream)
OTHER_STAGES = {
    "load": 2 * 3 * 32 * 32,            # burst into a buffer, then emit HWC
    "dup1/add1": 16 * 32 * 32,
    "dup2/add2": 32 * 16 * 16,
    "dup3/add3": 64 * 8 * 8,
    "pool_fc": 64 * 8 * 8 + 10 * (64 * FADD_LAT),
}


def divisors(n):
    return [d for d in range(1, n + 1) if n % d == 0]


def conv_cycles(cin, cout, h, w, k, s, p, simd, pe):
    ho, wo = (h + 2 * p - k) // s + 1, (w + 2 * p - k) // s + 1
    cg, og, kk = cin // simd, cout // pe, k * k
    ii = max(1, math.ceil(FADD_LAT / og))           # acc[og] is re-read every OG iterations
    depth = 2 + FMUL_LAT + FADD_LAT * math.ceil(math.log2(simd)) + FADD_LAT + 1 if simd > 1 else \
        2 + FMUL_LAT + FADD_LAT + 1
    per_pixel = (og + LOOP_OVERHEAD) + (kk * cg * og * ii + depth) + (cout + LOOP_OVERHEAD)
    reads = h * w * cin + h * LOOP_OVERHEAD
    return reads + ho * wo * per_pixel, ii


def conv_bram18(cin, cout, w, k, simd, pe):
    """Rough BRAM_18K estimate: weight banks + line-buffer banks (32-bit words, 512 words per BRAM_18K;
    banks <= 1024 bits assumed to go to LUTRAM)."""
    def banks(n_banks, words):
        return 0 if words * 32 <= 1024 else n_banks * math.ceil(words / 512)
    return banks(simd * pe, cout * k * k * cin // (simd * pe)) + banks(simd, k * w * cin // simd)


def options(layer):
    name, cin, cout, h, w, k, s, p = layer
    out = []
    for simd in divisors(cin):
        for pe in divisors(cout):
            cyc, ii = conv_cycles(cin, cout, h, w, k, s, p, simd, pe)
            out.append(dict(simd=simd, pe=pe, cycles=cyc, ii=ii, dsp=simd * pe * DSP_PER_LANE,
                            bram=conv_bram18(cin, cout, w, k, simd, pe)))
    return out


def plan(dsp_budget):
    opts = {l[0]: options(l) for l in LAYERS}
    floor = max(OTHER_STAGES.values())
    targets = sorted({o["cycles"] for v in opts.values() for o in v if o["cycles"] >= floor} | {floor})
    for t in targets:
        pick = {}
        for name, v in opts.items():
            ok = [o for o in v if o["cycles"] <= t]
            if not ok:
                break
            pick[name] = min(ok, key=lambda o: (o["dsp"], o["bram"], o["cycles"]))
        else:
            if sum(o["dsp"] for o in pick.values()) <= dsp_budget:
                return t, pick
    return None, None


def report(t, pick, budget):
    macs = {l[0]: l[2] * l[1] * l[5] ** 2 * ((l[3] + 2 * l[7] - l[5]) // l[6] + 1) ** 2 for l in LAYERS}
    print(f"DSP budget {budget}  ->  pipeline interval (slowest stage) = {max(t, max(OTHER_STAGES.values())):,} cycles/image")
    print(f"{'layer':10s} {'MACs':>10s} {'SIMD':>5s} {'PE':>4s} {'lanes':>6s} {'II':>3s} {'cycles':>10s} {'DSP':>5s} {'BRAM18':>7s}")
    for l in LAYERS:
        o = pick[l[0]]
        print(f"{l[0]:10s} {macs[l[0]]:10,} {o['simd']:5d} {o['pe']:4d} {o['simd'] * o['pe']:6d} {o['ii']:3d} "
              f"{o['cycles']:10,} {o['dsp']:5d} {o['bram']:7d}")
    for k, v in OTHER_STAGES.items():
        print(f"{k:10s} {'':10s} {'':5s} {'':4s} {'':6s} {'':3s} {v:10,}")
    dsp = sum(o["dsp"] for o in pick.values())
    bram = sum(o["bram"] for o in pick.values())
    interval = max(t, max(OTHER_STAGES.values()))
    print(f"total conv DSP {dsp} / 1248 ({100 * dsp / 1248:.0f}%), conv BRAM_18K ~{bram} / 288 (+ FIFOs)")
    print(f"throughput ~{1e8 / interval:,.0f} images/s at 100 MHz ({interval / 1e5:.2f} ms/image); "
          f"v0 = 124,976,780 cycles/image -> {124976780 / interval:,.0f}x more images/s")


def write_cfg(pick, budget, t):
    lines = ["// GENERATED by dataflow/python/balance.py --write "
             f"--dsp-budget {budget}. Re-run the script instead of editing by hand.",
             f"// Model estimate (NOT synthesis): slowest conv stage {t:,} cycles/image.",
             "// SIMD = input channels per cycle (must divide Cin), PE = output channels per cycle (must divide Cout).",
             "#pragma once"]
    for l in LAYERS:
        o = pick[l[0]]
        lines.append(f"#define CFG_{l[0].upper()}_SIMD {o['simd']}")
        lines.append(f"#define CFG_{l[0].upper()}_PE {o['pe']}")
    CFG.write_text("\n".join(lines) + "\n")
    print(f"wrote {CFG.relative_to(REPO)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dsp-budget", type=int, default=750, help="DSPs for conv lanes (K26 has 1248)")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    if args.sweep:
        print(f"{'DSP budget':>10s} {'interval cycles':>16s} {'images/s':>9s} {'DSP used':>9s} {'BRAM18~':>8s}")
        for b in (50, 100, 200, 300, 400, 500, 600, 750, 900, 1100):
            t, pick = plan(b)
            if t is None:
                print(f"{b:10d} {'infeasible':>16s}")
                continue
            iv = max(t, max(OTHER_STAGES.values()))
            print(f"{b:10d} {iv:16,} {1e8 / iv:9,.0f} {sum(o['dsp'] for o in pick.values()):9d} "
                  f"{sum(o['bram'] for o in pick.values()):8d}")
        return
    t, pick = plan(args.dsp_budget)
    if t is None:
        raise SystemExit("infeasible: budget too small for even 1 lane per layer")
    report(t, pick, args.dsp_budget)
    if args.write:
        write_cfg(pick, args.dsp_budget, t)


if __name__ == "__main__":
    main()
