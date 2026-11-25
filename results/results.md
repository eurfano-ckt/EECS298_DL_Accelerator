# Results

All variants use part `xck26-sfvc784-2LV-c`, a 100 MHz (10 ns) clock and Vitis HLS 2023.2. Latency figures come from co-simulation
when it was run; otherwise they are `csynth` estimates, marked *est*. Speedup is relative to `v0_baseline_float`.

## Reference model (Python)
| Model | Params | CIFAR-10 test acc (float32) | Source |
|-------|--------|-----------------------------|--------|
| ResNet-8 (PyTorch, BN folded) | 77,706 (77,946 before folding) | **0.8614** | `python/checkpoints/resnet8_cifar10.pt` |
| HLS v0 C++ code, native build (float) | same | **0.8614**; per-layer max err ≤ 8.3e-6 vs PyTorch | `hls/scripts/build_native.ps1 --n-acc 10000` |

## HLS variants
| Variant (git tag) | Scope | Clock | Latency (cycles) | Latency (ms) | II | LUT | FF | DSP | BRAM | URAM | Max err vs float | Acc | Speedup | Notes |
|-------------------|-------|-------|------------------|--------------|----|-----|----|-----|------|------|------------------|-----|---------|-------|
| v0_baseline_float | full network | 10 ns (est. 7.30) | ≈124,976,780 *est, derived* | ≈1,250 | – (not pipelined) | 4,398 | 3,158 | 12 | 234 (81%) | 0 | ≤1.0e-5 (csim) | 0.8614 | 1.0× | One shared conv engine (FC runs on it too). Details in [v0_baseline_float/](v0_baseline_float/README.md) |
