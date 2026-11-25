# ResNet-8 Accelerator on AMD Kria KR260 (Vitis HLS)

EECS 298 group project — Malak Gamal El-Din, Phoebe Achonwa, Ellris Urfano, Tanjulee Siddique.

We accelerate inference for a CIFAR-10 ResNet-8 with Vitis HLS. We start from an unoptimized float HLS baseline,
then compare pipelining, unrolling, array partitioning, line buffers and fixed-point arithmetic on
latency and LUT/FF/DSP/BRAM usage.

**Start here:** read the newest log in [`docs/handoff/`](docs/handoff/README.md). Every work session adds one.

## Repository layout
```
python/            model definition, training, BN folding + export, NumPy check of the export
  checkpoints/     team reference model (committed; do not retrain casually)
data/
  weights/         generated: resnet8_weights.h, weights.bin, manifest.json
  vectors/         generated: per-layer outputs + CIFAR-10 test set as .bin (not committed)
hls/
  src/             synthesizable kernels
  tb/              C simulation testbenches
  ref/             plain C++ reference model (no pragmas)
  scripts/         build scripts, one per design variant
results/           results table + summarized synthesis reports
docs/handoff/      per-session handoff logs
```

## Pinned tools
| Tool | Version | Notes |
|------|---------|-------|
| Python | 3.12 | packages in `requirements.txt` |
| PyTorch | see `requirements.txt` | CUDA build optional; CPU works but training is slower |
| Vitis HLS | **2023.2** (everyone uses the same version) | classic Tcl flow: `vitis_hls -f hls/scripts/<variant>.tcl` |
| Target part | `xck26-sfvc784-2LV-c` (K26 SOM on KR260) | same for every variant |
| Clock | **100 MHz (10 ns)** | same for every variant |
| C++ compiler (native build) | clang via `ziglang` pip package (in `requirements.txt`), or g++ | runs the HLS code outside Vitis |

## Setup
Windows PowerShell:
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
# CUDA build of PyTorch (NVIDIA GPU); for CPU-only drop the --index-url
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```
Linux/macOS: the same, but activate with `source .venv/bin/activate`.

## Workflow
```powershell
python python/train.py            # only to retrain (the checkpoint is already committed)
python python/export.py           # fold BN, write data/weights/* and data/vectors/*  (run this once after cloning)
python python/verify_export.py    # NumPy check of the export: per-layer error + accuracy
```
`export.py` downloads CIFAR-10 (~170 MB) into `data/cifar10/` the first time you run it. The official server
can be slow; copying `cifar-10-python.tar.gz` from a teammate into `data/cifar10/` also works.

HLS code, without Vitis (fast functional check; uses the same testbench as Vitis csim):
```powershell
powershell -File hls/scripts/build_native.ps1                 # per-layer check vs golden vectors
powershell -File hls/scripts/build_native.ps1 --n-acc 10000   # + full CIFAR-10 accuracy (~2 min)
```
HLS code, with Vitis 2023.2 (from the repo root; replace `N:\Xilinx` with your install folder):
```powershell
cmd /c "set STEPS=csim&& N:\Xilinx\Vitis_HLS\2023.2\bin\vitis_hls.bat -f hls/scripts/v0_baseline.tcl"
cmd /c "set STEPS=csynth&& N:\Xilinx\Vitis_HLS\2023.2\bin\vitis_hls.bat -f hls/scripts/v0_baseline.tcl"
```
`STEPS` can be any of `csim csynth cosim export` (default `csim csynth`). Output goes to `hls/build/<variant>/` (gitignored).
`hls/scripts/v0_baseline.cfg` is for the newer unified flow (2024.2+) and is not used with 2023.2.

## Conventions
- Activations are `[C][H][W]`, conv weights `[Cout][Cin][K][K]`, FC weights `[10][64]`, all row-major.
- The model input is `pixel / 255` with no mean/std normalization.
- Every design variant gets a build script in `hls/scripts/`, a row in `results/results.md` and a git tag.
