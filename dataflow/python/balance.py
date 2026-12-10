"""Balance the dataflow pipeline: pick SIMD (input-channel lanes) and PE (output-channel lanes) per conv layer.

    python dataflow/python/balance.py                                  # plan for the default DSP budget (float)
    python dataflow/python/balance.py --dsp-budget 500 --write         # write dataflow/src/df_config_v1b.h
    python dataflow/python/balance.py --sweep                          # throughput vs DSP budget table
    python dataflow/python/balance.py --check-v1                       # model vs the df_v1 csynth report
    python dataflow/python/balance.py --precision mixed --config v1b   # cost of a fixed config in fixed point

In a dataflow design all layers run at once, so images come out every max(stage cycles) cycles. The
search finds the smallest target T such that every layer can reach <= T cycles/image with the total DSP
count within budget, using for each layer the cheapest (SIMD, PE) that meets T.

THE NUMBERS ARE A MODEL, NOT SYNTHESIS. It is CALIBRATED on the df_v1 csynth report
(results/dataflow/df_top_csynth.rpt, Vitis HLS 2023.2, xck26, 10 ns):
  * Float accumulation: acc[og] is read again OG iterations later. csynth gave II=2 (and HLS then shared
    the fadd/fmul units, so HALF the DSPs) for every layer with OG=4, and II=1 for OG>=8. So the effective
    accumulate latency is 5..8 cycles; ACC_LAT_FLOAT=8 => the search only picks OG>=8 (or pays II=2).
  * Per output pixel, outside the MAC loop: OG (INIT) + COUT (WRITE) + 32 + 3.5*ceil(log2 SIMD) cycles for
    3x3 layers, ~25 for 1x1 (fitted on all 9 layers, within ~1%).
  * BRAM_18K: per bank, depth rounded UP to a power of two, then the cheapest BRAM18 shape (512x36 ...
    16Kx1). Reproduces csynth exactly for all 3x3 layers; 1x1 layers are +3 each (kept as a constant).
  * Fixed point (--precision): integer add = 1 cycle, so no OG limit; ~1 DSP per lane (upper bound: small
    multipliers may go to LUTs); per-pixel overhead assumed 29 + ceil(log2 SIMD). These fixed-point
    constants are not calibrated: df_v2 predicted 221,184 cycles / 86 DSP / 112 BRAM, csynth 216,324 / 53 / 100.
"""
import argparse
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "dataflow" / "src"
QUANT = REPO / "dataflow" / "quant" / "results" / "e3_greedy.json"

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

# Calibrated constants (see the docstring). float: from the df_v1 csynth; fixed: estimates.
ACC_LAT = {"float": 8, "fixed": 1}
DSP_PER_LANE = {"float": 3 + 2, "fixed": 1}     # fmul 3 + fadd 2 DSP; fixed: one multiplier
BRAM_1X1_EXTRA = 3                               # csynth: both 1x1 layers had +3 BRAM_18K over the rule
LAYER_NAMES = [l[0] for l in LAYERS]


def precision_bits(prec):
    """(weight bits, input-activation bits) per conv layer; 32 = float."""
    if prec == "float":
        return {n: (32, 32) for n in LAYER_NAMES}
    if prec == "w8a8":
        return {n: (8, 8) for n in LAYER_NAMES}
    import json
    cfg = json.loads(QUANT.read_text())["path"][-1]["cfg"]       # mixed: final greedy config (E3)
    src = {"conv0": None, "s1_conv1": "conv0", "s1_conv2": "s1_conv1", "s2_conv1": "s1_out",
           "s2_conv2": "s2_conv1", "s2_short": "s1_out", "s3_conv1": "s2_out", "s3_conv2": "s3_conv1",
           "s3_short": "s2_out"}
    return {n: (cfg["w"][n], 8 if src[n] is None else cfg["a"][src[n]]) for n in LAYER_NAMES}


def other_stages(prec):
    """Non-conv stages: cycles/image (1 value per cycle per stream)."""
    return {
        "load": 2 * 3 * 32 * 32,            # burst into a buffer, then emit HWC
        "dup1/add1": 16 * 32 * 32,
        "dup2/add2": 32 * 16 * 16,
        "dup3/add3": 64 * 8 * 8,
        "pool_fc": 64 * 8 * 8 + 10 * (64 * (4 if prec == "float" else 1)),
    }


def divisors(n):
    return [d for d in range(1, n + 1) if n % d == 0]


def conv_cycles(cin, cout, h, w, k, s, p, simd, pe, prec="float"):
    ho, wo = (h + 2 * p - k) // s + 1, (w + 2 * p - k) // s + 1
    cg, og, kk = cin // simd, cout // pe, k * k
    fx = prec != "float"
    ii = max(1, math.ceil(ACC_LAT["fixed" if fx else "float"] / og))
    levels = math.ceil(math.log2(simd)) if simd > 1 else 0
    if k == 1:
        extra = 25
    else:
        extra = 29 + levels if fx else 32 + 3.5 * levels
    per_pixel = og + kk * cg * og * ii + cout + extra
    return int(round(h * w * cin + ho * wo * per_pixel)), ii


BRAM18_SHAPES = [(16384, 1), (8192, 2), (4096, 4), (2048, 9), (1024, 18), (512, 36)]


def bram18(depth, width):
    """BRAM_18K for one bank as csynth builds it: depth rounded up to a power of two, cheapest shape."""
    d = 1 << math.ceil(math.log2(max(depth, 1)))
    return min(math.ceil(d / md) * math.ceil(width / mw) for md, mw in BRAM18_SHAPES)


def conv_bram18(cin, cout, w, k, simd, pe, wbits=32, abits=32, packed=False):
    """Weight banks + line-buffer banks (SIMD), calibrated on the df_v1 csynth.
    df_v1 (float): SIMD*PE weight banks of one value each. df_v2 (packed=True): PE banks whose words hold the
    SIMD weights read together (SIMD*wbits wide), so small layers don't waste a BRAM per value."""
    depth = cout * k * k * cin // (simd * pe)
    wt = pe * bram18(depth, simd * wbits) if packed else simd * pe * bram18(depth, wbits)
    return wt + simd * bram18(k * w * cin // simd, abits) + (BRAM_1X1_EXTRA if k == 1 else 0)


def option(layer, simd, pe, prec="float"):
    name, cin, cout, h, w, k, s, p = layer
    wb, ab = precision_bits(prec)[name]
    cyc, ii = conv_cycles(cin, cout, h, w, k, s, p, simd, pe, prec)
    dsp_lane = DSP_PER_LANE["float" if prec == "float" else "fixed"]
    # with II>1 csynth shares the operators: lanes/II units are built (seen in the df_v1 report)
    return dict(simd=simd, pe=pe, cycles=cyc, ii=ii, dsp=int(math.ceil(simd * pe * dsp_lane / ii)),
                bram=conv_bram18(cin, cout, w, k, simd, pe, wb, ab, packed=prec != "float"))


def options(layer, prec="float"):
    """Only II=1 options: for float that is the OG >= ACC_LAT rule (II=2 halves the DSPs but doubles the cycles,
    which is what went wrong in df_v1)."""
    opts = [option(layer, simd, pe, prec) for simd in divisors(layer[1]) for pe in divisors(layer[2])]
    return [o for o in opts if o["ii"] == 1]


def plan(dsp_budget, prec="float"):
    opts = {l[0]: options(l, prec) for l in LAYERS}
    floor = max(other_stages(prec).values())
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


def report(t, pick, budget, prec="float"):
    macs = {l[0]: l[2] * l[1] * l[5] ** 2 * ((l[3] + 2 * l[7] - l[5]) // l[6] + 1) ** 2 for l in LAYERS}
    print(f"DSP budget {budget}  ->  pipeline interval (slowest stage) = {max(t, max(other_stages(prec).values())):,} cycles/image")
    print(f"{'layer':10s} {'MACs':>10s} {'SIMD':>5s} {'PE':>4s} {'lanes':>6s} {'II':>3s} {'cycles':>10s} {'DSP':>5s} {'BRAM18':>7s}")
    for l in LAYERS:
        o = pick[l[0]]
        print(f"{l[0]:10s} {macs[l[0]]:10,} {o['simd']:5d} {o['pe']:4d} {o['simd'] * o['pe']:6d} {o['ii']:3d} "
              f"{o['cycles']:10,} {o['dsp']:5d} {o['bram']:7d}")
    for k, v in other_stages(prec).items():
        print(f"{k:10s} {'':10s} {'':5s} {'':4s} {'':6s} {'':3s} {v:10,}")
    dsp = sum(o["dsp"] for o in pick.values())
    bram = sum(o["bram"] for o in pick.values())
    interval = max(t, max(other_stages(prec).values()))
    print(f"total conv DSP {dsp} / 1248 ({100 * dsp / 1248:.0f}%), conv BRAM_18K ~{bram} / 288 (+ non-conv, see --totals)")
    print(f"throughput ~{1e8 / interval:,.0f} images/s at 100 MHz ({interval / 1e5:.2f} ms/image); "
          f"v0 = 124,976,780 cycles/image -> {124976780 / interval:,.0f}x more images/s")


def write_cfg(pick, budget, t, path):
    lines = ["// GENERATED by dataflow/python/balance.py --write "
             f"--dsp-budget {budget} (calibrated model, OG >= 8 rule). Re-run the script instead of editing by hand.",
             f"// Model estimate (NOT synthesis): slowest conv stage {t:,} cycles/image (float).",
             "// SIMD = input channels per cycle (must divide Cin), PE = output channels per cycle (must divide Cout).",
             "#pragma once"]
    for l in LAYERS:
        o = pick[l[0]]
        lines.append(f"#define CFG_{l[0].upper()}_SIMD {o['simd']}")
        lines.append(f"#define CFG_{l[0].upper()}_PE {o['pe']}")
    path.write_text("\n".join(lines) + "\n")
    print(f"wrote {path.relative_to(REPO)}")


# df_v1 csynth (results/dataflow/df_top_csynth.rpt): per-layer interval (min, max), DSP, BRAM_18K.
# csynth's min/max comes from the READ_ROWS tripcount guess (1..2 rows per output row): the true value is
# the min for stride-1 layers and the max for stride-2 layers.
CSYNTH_V1 = {"conv0": (223491, 226563, 15, 6), "s1_conv1": (371971, 388355, 40, 20),
             "s1_conv2": (370947, 387331, 40, 20), "s2_conv1": (320385, 328577, 20, 20),
             "s2_conv2": (321158, 329862, 40, 36), "s2_short": (161382, 169574, 5, 5),
             "s3_conv1": (158273, 162369, 40, 68), "s3_conv2": (305414, 310022, 40, 132),
             "s3_short": (145206, 149302, 5, 8)}
# Non-conv BRAM_18K. float: csynth (load 8, pool_fc 5, 2 m_axi adapters 8, FIFOs 16).
# fixed: load buffer 3072 x 8 bit -> 2; pool_fc ~4 (FC ROM 640 x 8 -> 1, + the same 3 small arrays);
#        m_axi 8; FIFOs: 3 skip FIFOs at <= 8 bit -> 1 each, + the 4-BRAM out_r_c FIFO.
NONCONV_BRAM = {"float": 37, "fixed": 2 + 4 + 8 + 3 + 4}
NONCONV_DSP = {"float": 2 * 3 + 5, "fixed": 1}      # float: 3 add_relu (2 each) + pool_fc (5)


def read_cfg(path):
    vals = {}
    for line in path.read_text().splitlines():
        if line.startswith("#define CFG_"):
            _, k, v = line.split()
            vals[k] = int(v)
    return {n: (vals[f"CFG_{n.upper()}_SIMD"], vals[f"CFG_{n.upper()}_PE"]) for n in LAYER_NAMES}


def design(cfg, prec):
    """Whole-design estimate for a (SIMD, PE) config and a precision."""
    fam = "float" if prec == "float" else "fixed"
    per = {l[0]: option(l, *cfg[l[0]], prec) for l in LAYERS}
    interval = max(max(o["cycles"] for o in per.values()), max(other_stages(prec).values()))
    dsp = sum(o["dsp"] for o in per.values()) + NONCONV_DSP[fam]
    bram = sum(o["bram"] for o in per.values()) + NONCONV_BRAM[fam]
    return {"per_layer": per, "interval": interval, "images_per_s": 1e8 / interval, "ms": interval / 1e5,
            "dsp": dsp, "bram18": bram}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dsp-budget", type=int, default=500, help="DSPs for conv lanes (K26 has 1248)")
    ap.add_argument("--precision", default="float", choices=["float", "w8a8", "mixed"])
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--write", action="store_true", help="write dataflow/src/df_config_v1b.h")
    ap.add_argument("--check-v1", action="store_true", help="model vs the df_v1 csynth, per layer")
    ap.add_argument("--config", choices=["v1", "v1b"], help="evaluate an existing config file instead of searching")
    ap.add_argument("--json", help="with --config: also write the estimate to this JSON file")
    args = ap.parse_args()
    prec = args.precision
    if args.check_v1:
        cfg = read_cfg(SRC / "df_config.h")
        print(f"{'layer':10s} {'SIMD':>4s} {'PE':>3s} {'OG':>3s} {'II':>3s} {'model cyc':>10s} {'csynth true':>11s} "
              f"{'err':>6s} {'DSP m/c':>8s} {'BRAM m/c':>9s}")
        for l in LAYERS:
            o = option(l, *cfg[l[0]], "float")
            lo, hi, d, b = CSYNTH_V1[l[0]]
            true = lo if l[6] == 1 else hi
            print(f"{l[0]:10s} {o['simd']:4d} {o['pe']:3d} {l[2] // o['pe']:3d} {o['ii']:3d} {o['cycles']:10,} "
                  f"{true:11,} {100 * (o['cycles'] - true) / true:5.1f}% {o['dsp']:3d}/{d:<4d} {o['bram']:4d}/{b:<4d}")
        return
    if args.config:
        name = {"v1": "df_config.h", "v1b": "df_config_v1b.h"}[args.config]
        d = design(read_cfg(SRC / name), prec)
        for n, o in d["per_layer"].items():
            print(f"{n:10s} SIMD {o['simd']:2d} PE {o['pe']:2d} II {o['ii']}  {o['cycles']:9,} cyc  DSP {o['dsp']:3d}  BRAM {o['bram']:3d}")
        print(f"{args.config} {prec}: interval {d['interval']:,} cycles = {d['ms']:.2f} ms/image, "
              f"{d['images_per_s']:.0f} images/s, DSP ~{d['dsp']}, BRAM_18K ~{d['bram18']} / 288")
        if args.json:
            import json
            Path(args.json).write_text(json.dumps({k: v for k, v in d.items()}, indent=1))
        return
    if args.sweep:
        print(f"{'DSP budget':>10s} {'interval cycles':>16s} {'images/s':>9s} {'DSP used':>9s} {'BRAM18~':>8s}")
        for b in (50, 100, 200, 300, 400, 500, 600, 750, 900, 1100):
            t, pick = plan(b, prec)
            if t is None:
                print(f"{b:10d} {'infeasible':>16s}")
                continue
            iv = max(t, max(other_stages(prec).values()))
            print(f"{b:10d} {iv:16,} {1e8 / iv:9,.0f} {sum(o['dsp'] for o in pick.values()):9d} "
                  f"{sum(o['bram'] for o in pick.values()):8d}")
        return
    t, pick = plan(args.dsp_budget, prec)
    if t is None:
        raise SystemExit("infeasible: budget too small for even 1 lane per layer")
    report(t, pick, args.dsp_budget, prec)
    if args.write:
        write_cfg(pick, args.dsp_budget, t, SRC / "df_config_v1b.h")


if __name__ == "__main__":
    main()
