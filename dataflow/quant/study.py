"""Mixed-precision quantization study for the dataflow ResNet-8 (fake quantization, exact ap_fixed semantics).

    python dataflow/quant/study.py uniform        # E1: same bits everywhere (W=A, W-only, A-only, calib modes)
    python dataflow/quant/study.py sensitivity    # E2: one layer at a time to low bits, rest at 8
    python dataflow/quant/study.py greedy         # E3: hardware-aware greedy bit lowering -> Pareto path
    python dataflow/quant/study.py compare        # E3b: uniform vs mixed on the held-out half B
    python dataflow/quant/study.py all

Data use (so no number is tuned on the images it's reported on):
  calibration (activation ranges): 2,000 TRAINING images
  search  (E2, E3 decisions):      test images [random half A, 5,000]
  report  (E3 final numbers):      test images [the other half B, 5,000]; E1 (no choices made) uses all 10k
The model was trained on all 50k training images, so training images can't serve as a held-out search set
(float accuracy there is 89.7% vs 86.1% on test).
Results: dataflow/quant/results/*.json and printed tables.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import qsim

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
torch.set_num_threads(4)


def data(seed=0):
    xt, yt = qsim.load_test()
    idx = np.random.default_rng(seed).permutation(len(xt))
    a, b = idx[:5000], idx[5000:]
    (xc, _), _ = qsim.splits(seed=seed, n_calib=2000, n_val=0)
    return {"test": (xt, yt), "A": (xt[a], yt[a]), "B": (xt[b], yt[b]), "calib": xc}


def acc(cfg, ranges, xy, fast=False):
    """fast=True: float32 (approximate, ~2x faster) for search comparisons only; reported numbers use float64 (exact)."""
    return qsim.QModel(cfg, ranges, dtype=torch.float32 if fast else torch.float64).accuracy(*xy)


def cost_str(c):
    return f"mem {c['mem_kbit']:7.1f} kbit (~{c['bram18_min']:5.1f} BRAM18)  DSP {c['dsp']:6.1f}"


def save(name, obj):
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=1))
    print(f"-> {OUT / (name + '.json')}")


# --------------------------------------------------------------------------------------------- E1
def uniform(D):
    rmax = qsim.calibrate(D["calib"], "max")
    rp = qsim.calibrate(D["calib"], "p99.99")
    fl = acc(qsim.float_cfg(), rmax, D["test"])
    print(f"E1 uniform sweep, full test set (10k). float = {fl:.4f}")
    rows = []
    print(f"{'config':14s} {'calib':7s} {'acc':>7s} {'Δ pts':>6s}  cost")
    for kind in ("WA", "W", "A"):
        for b in (16, 12, 10, 8, 7, 6, 5, 4, 3):
            wb = b if kind in ("WA", "W") else None
            ab = b if kind in ("WA", "A") else None
            cfg = qsim.uniform_cfg(wb, ab)
            for cname, r in (("max", rmax), ("p99.99", rp)):
                if cname == "p99.99" and (ab is None or b > 8):
                    continue  # clipping only matters for activations at low bits
                a = acc(cfg, r, D["test"])
                c = qsim.hw_cost(cfg)
                label = {"WA": f"W{b}A{b}", "W": f"W{b} (A float)", "A": f"A{b} (W float)"}[kind]
                print(f"{label:14s} {cname:7s} {a:7.4f} {100 * (a - fl):+6.2f}  {cost_str(c)}")
                rows.append({"kind": kind, "bits": b, "calib": cname, "acc": a, "cost": c})
    save("e1_uniform", {"float_acc": fl, "rows": rows, "ranges_max": rmax, "ranges_p99.99": rp})


# --------------------------------------------------------------------------------------------- E2
def sensitivity(D, base_bits=8, low=(6, 4)):
    r = qsim.calibrate(D["calib"], "max")
    base = qsim.uniform_cfg(base_bits, base_bits)
    a0 = acc(base, r, D["A"])
    print(f"E2 sensitivity on search half A. base W{base_bits}A{base_bits} = {a0:.4f}")
    rows = []
    print(f"{'knob':16s} " + " ".join(f"{f'@{b}':>8s}" for b in low))
    for kind, names in (("w", qsim.W_LAYERS), ("a", qsim.A_TENSORS)):
        for n in names:
            res = {}
            for b in low:
                cfg = json.loads(json.dumps(base))
                cfg[kind][n] = b
                res[b] = acc(cfg, r, D["A"]) - a0
            rows.append({"kind": kind, "name": n, "delta": res})
            print(f"{kind}:{n:14s} " + " ".join(f"{100 * res[b]:+8.2f}" for b in low))
    save("e2_sensitivity", {"base_bits": base_bits, "base_acc": a0, "rows": rows})


# --------------------------------------------------------------------------------------------- E3
LADDER = [8, 6, 5, 4, 3]
NOISE = 0.002  # accuracy changes below 0.2 pts on 5k images are treated as noise


def greedy(D, max_drop=0.01, start_bits=8):
    """Start at W8A8. Each step, try lowering every knob one rung down LADDER; among moves that keep
    search accuracy >= float - max_drop, take the one that saves the most memory bits per point of accuracy
    lost (drops below NOISE count as NOISE, so the biggest saving wins among 'free' moves). Stop when no move
    is allowed. Candidates are compared in float32; every accepted step is re-scored exactly (float64) on
    half A and on the held-out half B."""
    rmax = qsim.calibrate(D["calib"], "max")
    rp = qsim.calibrate(D["calib"], "p99.99")

    def ranges_for(c):  # E1: clipping helps activations at <= 6 bits, slightly hurts at 8
        return {t: (rp[t] if (c["a"][t] or 99) <= 6 else rmax[t]) for t in qsim.A_TENSORS}

    r = rmax
    fl_A = acc(qsim.float_cfg(), r, D["A"])
    floor = fl_A - max_drop
    cfg = qsim.uniform_cfg(start_bits, start_bits)
    cur = acc(cfg, ranges_for(cfg), D["A"])
    path = [{"step": 0, "move": "start W8A8", "cfg": json.loads(json.dumps(cfg)), "acc_A": cur,
             "acc_B": acc(cfg, ranges_for(cfg), D["B"]), "cost": qsim.hw_cost(cfg)}]
    print(f"E3 greedy: float(A) = {fl_A:.4f}, floor = {floor:.4f}; start {cur:.4f}  {cost_str(path[0]['cost'])}")
    step = 0
    while True:
        step += 1
        t0 = time.time()
        best = None
        base_mem = qsim.hw_cost(cfg)["mem_kbit"]
        for kind, names in (("w", qsim.W_LAYERS), ("a", qsim.A_TENSORS)):
            for n in names:
                b = cfg[kind][n]
                if b == LADDER[-1]:
                    continue
                nb = LADDER[LADDER.index(b) + 1]
                cand = json.loads(json.dumps(cfg))
                cand[kind][n] = nb
                saved = base_mem - qsim.hw_cost(cand)["mem_kbit"]
                if saved <= 0:
                    continue
                a = acc(cand, ranges_for(cand), D["A"], fast=True)
                if a < floor:
                    continue
                score = saved / max(cur - a, NOISE)
                if best is None or score > best[0]:
                    best = (score, kind, n, nb, a, cand)
        if best is None:
            print(f"stop after {step - 1} steps (no move keeps accuracy >= {floor:.4f})")
            break
        _, kind, n, nb, _, cfg = best
        a = acc(cfg, ranges_for(cfg), D["A"])  # exact
        cur = a
        e = {"step": step, "move": f"{kind}:{n} -> {nb}", "cfg": json.loads(json.dumps(cfg)), "acc_A": a,
             "acc_B": acc(cfg, ranges_for(cfg), D["B"]), "cost": qsim.hw_cost(cfg)}
        path.append(e)
        print(f"step {step:2d} {e['move']:22s} A {a:.4f}  B {e['acc_B']:.4f}  {cost_str(e['cost'])}  ({time.time() - t0:.0f}s)",
              flush=True)
        save("e3_greedy", {"float_acc_A": fl_A, "max_drop": max_drop, "path": path})
    fl_B = acc(qsim.float_cfg(), r, D["B"])
    save("e3_greedy", {"float_acc_A": fl_A, "float_acc_B": fl_B, "max_drop": max_drop, "path": path})


# --------------------------------------------------------------------------------------- E3b compare
def compare(D):
    """Uniform W8/W7/W6 and greedy steps 3 and final, all scored on the held-out half B."""
    rmax = qsim.calibrate(D["calib"], "max")
    rp = qsim.calibrate(D["calib"], "p99.99")
    rf = lambda c: {t: (rp[t] if (c["a"][t] or 99) <= 6 else rmax[t]) for t in qsim.A_TENSORS}
    E3 = json.loads((OUT / "e3_greedy.json").read_text())
    out = {"float_B": E3["float_acc_B"], "rows": []}
    for b in (8, 7, 6):
        c = qsim.uniform_cfg(b, b)
        k = qsim.hw_cost(c)
        out["rows"].append({"cfg": f"uniform W{b}A{b}", "acc_B": acc(c, rf(c), D["B"]), "bram18_min": k["bram18_min"], "dsp": k["dsp"]})
    for i in (3, len(E3["path"]) - 1):
        p = E3["path"][i]
        out["rows"].append({"cfg": f"mixed (greedy step {i})", "acc_B": p["acc_B"], "bram18_min": p["cost"]["bram18_min"], "dsp": p["cost"]["dsp"]})
    print(f"float on B: {out['float_B']:.4f}")
    for r in out["rows"]:
        print(f"{r['cfg']:24s} B {r['acc_B']:.4f} ({100 * (r['acc_B'] - out['float_B']):+.2f} pts)  ~{r['bram18_min']:.1f} BRAM18  DSP {r['dsp']}")
    save("e3_compare_B", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["uniform", "sensitivity", "greedy", "compare", "all"])
    ap.add_argument("--max-drop", type=float, default=0.01, help="greedy: allowed accuracy drop vs float (search half)")
    args = ap.parse_args()
    D = data()
    if args.what in ("uniform", "all"):
        uniform(D)
    if args.what in ("sensitivity", "all"):
        sensitivity(D)
    if args.what in ("greedy", "all"):
        greedy(D, args.max_drop)
    if args.what in ("compare", "all"):
        compare(D)
