"""Fixed-point (ap_fixed) simulation of the dataflow ResNet-8, with a separate bit width per layer.

What gets quantized mirrors what the HLS dataflow design would do with ap_fixed types:
  * weights  per conv/FC layer: signed ap_fixed<Wb, I>, power-of-two scale, round to nearest (done
             offline by the exporter). I is chosen from max|w|, so weights never saturate.
  * biases   on the accumulator grid (frac bits = weight frac + input frac): exactly representable in the
             accumulator type, so they add no rounding of their own.
  * products and accumulation: exact (a wide ap_fixed accumulator, no rounding inside the sum).
  * activations: each layer output / residual-add output, cast to ap_fixed<Ab, I, AP_RND, AP_SAT>
             (round half up, saturate); ap_ufixed for tensors that are >= 0 (after ReLU), which gains 1 bit.
             I comes from calibration (max, or a percentile with saturation).
  * input:   the raw uint8 pixel (0..255) is fed as an exact integer, and the 1/255 is folded into conv0's
             weights before they're quantized. No input quantization error, and 8-bit DDR input.
  * pooling: the sum of 64 values / 64 is an exact shift, kept wide. Logits stay at accumulator precision.

EXACTNESS: every quantized value is a dyadic rational with few bits, and with W, A <= 16 the products
and sums need well under 53 bits, so float64 arithmetic here is EXACT (no rounding, any summation order).
These results should therefore match a bit-accurate ap_fixed C++ model exactly (still to be confirmed
with the native ap_fixed build). Use --fast (float32) only for quick exploration.

Config: {"w": {layer: bits or None}, "a": {tensor: bits or None}}; None = leave in float.
"""
import json
import math
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
W_DIR = REPO / "data" / "weights"
V_DIR = REPO / "data" / "vectors"
CIFAR_PY = REPO / "data" / "cifar10" / "cifar-10-batches-py"

# conv layers: name -> (stride, pad, relu, input tensor name). Same order/params as dataflow/src/df_top.cpp.
CONV = {
    "conv0":    (1, 1, True,  "input"),
    "s1_conv1": (1, 1, True,  "conv0"),
    "s1_conv2": (1, 1, False, "s1_conv1"),
    "s2_conv1": (2, 1, True,  "s1_out"),
    "s2_conv2": (1, 1, False, "s2_conv1"),
    "s2_short": (2, 0, False, "s1_out"),
    "s3_conv1": (2, 1, True,  "s2_out"),
    "s3_conv2": (1, 1, False, "s3_conv1"),
    "s3_short": (2, 0, False, "s2_out"),
}
W_LAYERS = list(CONV) + ["fc"]                       # weight knobs
A_TENSORS = ["conv0", "s1_conv1", "s1_conv2", "s1_out", "s2_conv1", "s2_conv2", "s2_short", "s2_out",
             "s3_conv1", "s3_conv2", "s3_short", "s3_out"]  # activation knobs (stream / FIFO values)
NONNEG = {"conv0", "s1_conv1", "s1_out", "s2_conv1", "s2_out", "s3_conv1", "s3_out"}  # after ReLU


# ----------------------------------------------------------------------------------------------- data
def load_weights():
    man = json.loads((W_DIR / "manifest.json").read_text())
    flat = np.fromfile(W_DIR / "weights.bin", dtype="<f4")
    return {t["name"]: flat[t["offset"]:t["offset"] + int(np.prod(t["shape"]))].reshape(t["shape"]).astype(np.float64)
            for t in man["tensors"]}


def load_test():
    vm = json.loads((V_DIR / "manifest.json").read_text())["test_set"]
    x = np.fromfile(V_DIR / vm["images"], dtype=np.uint8).reshape([vm["n"]] + vm["shape"])
    y = np.fromfile(V_DIR / vm["labels"], dtype="<i4")
    return x, y


def load_train():
    xs, ys = [], []
    for i in range(1, 6):
        with open(CIFAR_PY / f"data_batch_{i}", "rb") as f:
            d = pickle.load(f, encoding="bytes")
        xs.append(np.asarray(d[b"data"], dtype=np.uint8).reshape(-1, 3, 32, 32))
        ys.append(np.asarray(d[b"labels"], dtype=np.int64))
    return np.concatenate(xs), np.concatenate(ys)


def splits(seed=0, n_calib=2000, n_val=5000):
    """Calibration and search-validation sets from the TRAINING data (disjoint); the test set is for reporting."""
    x, y = load_train()
    idx = np.random.default_rng(seed).permutation(len(x))
    c, v = idx[:n_calib], idx[n_calib:n_calib + n_val]
    return (x[c], y[c]), (x[v], y[v])


# ------------------------------------------------------------------------------------------ quantizers
def int_bits(maxval, signed):
    """Integer bits I (incl. sign for signed) so that maxval fits: signed range [-2^(I-1), 2^(I-1)),
    unsigned [0, 2^I)."""
    if maxval <= 0:
        return 1
    e = math.floor(math.log2(maxval)) + 1          # 2^e > maxval
    return e + 1 if signed else e


def q_round_sat(x, bits, frac, signed):
    """ap_fixed cast with AP_RND (round half toward +inf) + AP_SAT, on the grid 2^-frac."""
    s = 2.0 ** frac
    lo, hi = (-(2 ** (bits - 1)), 2 ** (bits - 1) - 1) if signed else (0, 2 ** bits - 1)
    return torch.clamp(torch.floor(x * s + 0.5), lo, hi) / s


class QModel:
    """Folded ResNet-8 with per-layer fixed-point formats. Build once per (config, calibration)."""

    def __init__(self, cfg, ranges, dtype=torch.float64):
        self.cfg, self.dtype = cfg, dtype
        P = load_weights()
        self.fmt_a = {}  # tensor -> (bits, frac, signed) or None
        for t in A_TENSORS:
            b = cfg["a"].get(t)
            if b is None:
                self.fmt_a[t] = None
            else:
                signed = t not in NONNEG
                self.fmt_a[t] = (b, b - int_bits(ranges[t], signed), signed)
        in_frac = {"input": 0}  # raw integer pixels
        for t, f in self.fmt_a.items():
            in_frac[t] = None if f is None else f[1]
        self.W, self.B, self.wfmt = {}, {}, {}
        for name in W_LAYERS:
            w = P[f"{name}_w"].copy()
            b = P[f"{name}_b"].copy()
            if name == "conv0":
                w = w / 255.0                                    # input is the raw pixel 0..255
            if name == "fc":
                w = w.reshape(10, 64, 1, 1)
            bits = cfg["w"].get(name)
            if bits is not None:
                fr = bits - int_bits(np.abs(w).max(), True)
                w = np.clip(np.floor(w * 2.0 ** fr + 0.5), -(2 ** (bits - 1)), 2 ** (bits - 1) - 1) / 2.0 ** fr
                src = CONV[name][3] if name != "fc" else "s3_out"
                fin = in_frac.get(src)
                if name == "fc" and fin is not None:
                    fin = fin + 6                                # pool = sum / 64: 6 more fraction bits, exact
                if fin is not None:                              # bias on the accumulator grid
                    b = np.floor(b * 2.0 ** (fr + fin) + 0.5) / 2.0 ** (fr + fin)
                self.wfmt[name] = (bits, fr)
            self.W[name] = torch.tensor(w, dtype=dtype)
            self.B[name] = torch.tensor(b, dtype=dtype)

    def act(self, t, x):
        f = self.fmt_a[t]
        return x if f is None else q_round_sat(x, *f)

    @torch.no_grad()
    def forward(self, x_u8, collect=False):
        x = torch.tensor(x_u8, dtype=self.dtype)
        acts = {}

        def conv(name, inp):
            s, p, relu, _ = CONV[name]
            y = F.conv2d(inp, self.W[name], self.B[name], stride=s, padding=p)
            if relu:
                y = F.relu(y)
            y = self.act(name, y)
            if collect:
                acts[name] = y
            return y

        x = conv("conv0", x)
        for i in (1, 2, 3):
            y = conv(f"s{i}_conv2", conv(f"s{i}_conv1", x))
            sk = x if i == 1 else conv(f"s{i}_short", x)
            x = self.act(f"s{i}_out", F.relu(y + sk))
            if collect:
                acts[f"s{i}_out"] = x
        pooled = x.mean(dim=(2, 3), keepdim=True)                 # exact: /64
        logits = F.conv2d(pooled, self.W["fc"], self.B["fc"]).flatten(1)
        return (logits, acts) if collect else logits

    def accuracy(self, x_u8, y, bs=1000):
        correct = 0
        for i in range(0, len(x_u8), bs):
            correct += int((self.forward(x_u8[i:i + bs]).argmax(1).numpy() == y[i:i + bs]).sum())
        return correct / len(x_u8)


def float_cfg():
    return {"w": {k: None for k in W_LAYERS}, "a": {k: None for k in A_TENSORS}}


def uniform_cfg(wb, ab):
    return {"w": {k: wb for k in W_LAYERS}, "a": {k: ab for k in A_TENSORS}}


def calibrate(x_calib, mode="max", bs=1000):
    """Per-tensor range from the float model: max, or a percentile like 'p99.99' (values above it saturate)."""
    m = QModel(float_cfg(), {})
    vals = {t: [] for t in A_TENSORS}
    for i in range(0, len(x_calib), bs):
        _, acts = m.forward(x_calib[i:i + bs], collect=True)
        for t in A_TENSORS:
            a = acts[t].abs().flatten()
            vals[t].append(a.max().item() if mode == "max" else
                           np.percentile(a.numpy(), float(mode[1:])))
    return {t: max(v) for t, v in vals.items()}


# -------------------------------------------------------------------------------------- hardware cost
# Dataflow df_v1 structure (dataflow/src/df_top.cpp): input tensor + line-buffer size per conv, skip FIFOs.
N_PARAMS = {"conv0": 432, "s1_conv1": 2304, "s1_conv2": 2304, "s2_conv1": 4608, "s2_conv2": 9216,
            "s2_short": 512, "s3_conv1": 18432, "s3_conv2": 36864, "s3_short": 2048, "fc": 640}
LINEBUF = {"conv0": 3 * 32 * 3, "s1_conv1": 3 * 32 * 16, "s1_conv2": 3 * 32 * 16, "s2_conv1": 3 * 32 * 16,
           "s2_conv2": 3 * 16 * 32, "s2_short": 1 * 32 * 16, "s3_conv1": 3 * 16 * 32, "s3_conv2": 3 * 8 * 64,
           "s3_short": 1 * 16 * 32}
SKIP_FIFO = {"conv0": 2048, "s2_short": 1280, "s3_short": 1280}   # tensor carried -> depth (dataflow/src/df_fifo.h)
LANES = {"conv0": 3, "s1_conv1": 16, "s1_conv2": 16, "s2_conv1": 8, "s2_conv2": 16, "s2_short": 1,
         "s3_conv1": 8, "s3_conv2": 16, "s3_short": 1, "fc": 1}  # SIMD*PE, dataflow/src/df_config.h
BRAM18_BITS = 18 * 1024


def dsp_per_mult(wb, ab):
    """DSP48E2 = 27x18 multiplier. Two 8-bit products can share one DSP (AMD WP486). Float32 = fmul+fadd = 5."""
    if wb is None or ab is None:
        return 5.0
    if wb <= 8 and ab <= 8:
        return 0.5
    if min(wb, ab) <= 18 and max(wb, ab) <= 27:
        return 1.0
    return 2.0


def hw_cost(cfg):
    ab = lambda t: 8 if t == "input" else (cfg["a"][t] or 32)     # raw uint8 input; float = 32 bits
    wbits = sum(N_PARAMS[l] * (cfg["w"][l] or 32) for l in W_LAYERS)
    abits = sum(LINEBUF[l] * ab(CONV[l][3]) for l in LINEBUF) + sum(d * ab(t) for t, d in SKIP_FIFO.items())
    dsp = sum(LANES[l] * dsp_per_mult(cfg["w"][l], ab(CONV[l][3]) if l != "fc" else ab("s3_out")) for l in LANES)
    return {"weight_kbit": wbits / 1024, "act_kbit": abits / 1024, "mem_kbit": (wbits + abits) / 1024,
            "bram18_min": (wbits + abits) / BRAM18_BITS, "dsp": dsp}
