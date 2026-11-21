"""Train ResNet-8 on CIFAR-10 and save python/checkpoints/resnet8_cifar10.pt.

    python python/train.py                 # defaults: 60 epochs, SGD + cosine LR
    python python/train.py --epochs 5      # quick smoke test

The committed checkpoint is the team's reference model. Retraining changes every downstream
number (weights, golden vectors, HLS results), so only retrain deliberately and log it in the handoff doc.
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from data import augment, load_cifar10, to_input
from model import ResNet8, count_params

CKPT_DIR = Path(__file__).resolve().parent / "checkpoints"


@torch.no_grad()
def evaluate(model, x_u8, y, device, bs=1000):
    model.eval()
    correct = 0
    for i in range(0, len(x_u8), bs):
        xb = to_input(x_u8[i:i + bs].to(device))
        correct += (model(xb).argmax(1).cpu() == y[i:i + bs]).sum().item()
    return correct / len(x_u8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default=str(CKPT_DIR / "resnet8_cifar10.pt"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}")

    xtr, ytr = load_cifar10(train=True)
    xte, yte = load_cifar10(train=False)
    xtr_d, ytr_d = xtr.to(device), ytr.to(device)

    model = ResNet8().to(device)
    print(f"parameters={count_params(model)}")
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.wd, nesterov=True)
    steps_per_epoch = (len(xtr) + args.bs - 1) // args.bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, epochs=args.epochs,
                                                steps_per_epoch=steps_per_epoch, pct_start=0.15)

    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(xtr), device=device)
        tot_loss = 0.0
        for i in range(0, len(xtr), args.bs):
            idx = perm[i:i + args.bs]
            xb = augment(to_input(xtr_d[idx]))
            loss = F.cross_entropy(model(xb), ytr_d[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot_loss += loss.item() * len(idx)
        if ep % 5 == 4 or ep == args.epochs - 1:
            acc = evaluate(model, xte, yte, device)
            print(f"epoch {ep + 1:3d}  loss {tot_loss / len(xtr):.4f}  test_acc {acc:.4f}  ({time.time() - t0:.0f}s)")

    acc = evaluate(model, xte, yte, device)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out)
    meta = {"test_accuracy": acc, "parameters": count_params(model), **vars(args),
            "torch": torch.__version__, "train_seconds": round(time.time() - t0, 1)}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"saved {out}  test_acc={acc:.4f}")


if __name__ == "__main__":
    main()
