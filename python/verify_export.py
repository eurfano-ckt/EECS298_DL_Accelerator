"""Independent check of the exported files, using NumPy only (no PyTorch).

Reads data/weights/weights.bin + manifest the same way the C++ code will, re-runs the network with
plain loops/im2col, and compares against the golden vectors and the CIFAR-10 labels. If this passes,
the export layout is right and any later C++/HLS mismatch is in the C++/HLS code.

    python python/verify_export.py [--n-acc 10000]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
W_DIR = REPO / "data" / "weights"
V_DIR = REPO / "data" / "vectors"


def load_weights():
    man = json.loads((W_DIR / "manifest.json").read_text())
    flat = np.fromfile(W_DIR / "weights.bin", dtype="<f4")
    assert flat.size == man["total_floats"]
    w = {t["name"]: flat[t["offset"]:t["offset"] + int(np.prod(t["shape"]))].reshape(t["shape"])
         for t in man["tensors"]}
    cfg = {l["name"]: (l["stride"], l["padding"], l["relu"]) for l in man["layers"]}
    return w, cfg


def conv2d(x, w, b, stride, pad):
    """x [N,C,H,W], w [Co,C,K,K] -> [N,Co,Ho,Wo]; im2col + matmul in float32."""
    n, c, h, wd = x.shape
    co, _, k, _ = w.shape
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    ho = (h + 2 * pad - k) // stride + 1
    wo = (wd + 2 * pad - k) // stride + 1
    cols = np.empty((n, c, k, k, ho, wo), dtype=np.float32)
    for i in range(k):
        for j in range(k):
            cols[:, :, i, j] = xp[:, :, i:i + stride * ho:stride, j:j + stride * wo:stride]
    out = np.einsum("nckluv,ockl->nouv", cols, w, optimize=True)
    return out + b[None, :, None, None]


def forward(w, cfg, x):
    acts = {}

    def conv(name, inp):
        s, p, relu = cfg[name]
        y = conv2d(inp, w[f"{name}_w"], w[f"{name}_b"], s, p)
        if relu:
            y = np.maximum(y, 0)
        acts[name] = y
        return y

    x = conv("conv0", x)
    for i in (1, 2, 3):
        y = conv(f"s{i}_conv2", conv(f"s{i}_conv1", x))
        s = x if i == 1 else conv(f"s{i}_short", x)
        x = np.maximum(y + s, 0)
        acts[f"s{i}_out"] = x
    x = x.mean(axis=(2, 3))
    acts["pool"] = x
    acts["logits"] = x @ w["fc_w"].T + w["fc_b"]
    return acts["logits"], acts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-acc", type=int, default=10000, help="test images for the accuracy check")
    ap.add_argument("--tol", type=float, default=1e-4)
    args = ap.parse_args()

    w, cfg = load_weights()
    vman = json.loads((V_DIR / "manifest.json").read_text())
    n = vman["n_images"]
    golden = {t["name"]: np.fromfile(V_DIR / t["file"], dtype="<f4").reshape([n] + t["shape"])
              for t in vman["tensors"]}

    _, acts = forward(w, cfg, golden["input"])
    ok = True
    print(f"{'layer':10s} {'shape':>14s} {'max|err|':>10s}")
    for name, ref in golden.items():
        if name == "input":
            continue
        err = float(np.abs(acts[name] - ref).max())
        flag = "" if err < args.tol else "  <-- FAIL"
        ok &= err < args.tol
        print(f"{name:10s} {str(list(ref.shape[1:])):>14s} {err:10.2e}{flag}")
    pred = acts["logits"].argmax(1)
    print(f"golden images: predicted {pred.tolist()}  labels {vman['labels']}")

    ts = vman["test_set"]
    imgs = np.fromfile(V_DIR / ts["images"], dtype=np.uint8).reshape([ts["n"]] + ts["shape"])
    labels = np.fromfile(V_DIR / ts["labels"], dtype="<i4")
    m = min(args.n_acc, ts["n"])
    correct = 0
    for i in range(0, m, 500):
        logits, _ = forward(w, cfg, imgs[i:min(i + 500, m)].astype(np.float32) / 255.0)
        correct += int((logits.argmax(1) == labels[i:min(i + 500, m)]).sum())
    acc = correct / m
    ref_acc = json.loads((W_DIR / "manifest.json").read_text())["folded_test_accuracy"]
    print(f"numpy accuracy on {m} test images: {acc:.4f}  (pytorch folded, full set: {ref_acc:.4f})")
    if m == ts["n"] and abs(acc - ref_acc) > 1e-3:
        ok = False
        print("accuracy mismatch vs pytorch  <-- FAIL")

    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
