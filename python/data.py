"""CIFAR-10 loading. Images are kept as uint8 tensors; the model input is pixel / 255 (range [0, 1]).

No mean/std normalization: it keeps the accelerator input simple (unsigned fixed-point in [0, 1)),
and normalization cannot be folded exactly into conv0 because of zero padding.
"""
from pathlib import Path

import numpy as np
import torch
import torchvision

REPO = Path(__file__).resolve().parents[1]
DATA_DIR = REPO / "data" / "cifar10"

CLASSES = ("airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck")


def load_cifar10(train: bool):
    """Return (images uint8 [N,3,32,32], labels int64 [N]) as CPU tensors. Downloads on first use."""
    ds = torchvision.datasets.CIFAR10(root=str(DATA_DIR), train=train, download=True)
    x = torch.from_numpy(np.asarray(ds.data)).permute(0, 3, 1, 2).contiguous()  # NHWC -> NCHW
    y = torch.tensor(ds.targets, dtype=torch.int64)
    return x, y


def to_input(x_uint8: torch.Tensor) -> torch.Tensor:
    return x_uint8.float() / 255.0


def augment(x: torch.Tensor) -> torch.Tensor:
    """Random crop (pad 4) + horizontal flip, per sample, on whatever device x lives on."""
    b = x.shape[0]
    xp = torch.nn.functional.pad(x, (4, 4, 4, 4))
    dy = torch.randint(0, 9, (b,), device=x.device)
    dx = torch.randint(0, 9, (b,), device=x.device)
    base = torch.arange(32, device=x.device)
    rows = (dy[:, None] + base)[:, None, :, None]
    cols = (dx[:, None] + base)[:, None, None, :]
    bi = torch.arange(b, device=x.device)[:, None, None, None]
    ci = torch.arange(x.shape[1], device=x.device)[None, :, None, None]
    out = xp[bi, ci, rows, cols]
    flip = torch.rand(b, device=x.device) < 0.5
    return torch.where(flip[:, None, None, None], out.flip(3), out)
