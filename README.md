# ResNet-8 Accelerator on the AMD Kria KR260

EECS 298 project, UC Irvine: Malak Gamal El-Din, Phoebe Achonwa, Ellris Urfano, Tanjulee Siddique

CIFAR-10 inference with ResNet-8, written in C++ for Vitis HLS. We build the same network three times for the same
chip and clock, and compare speed, resources and accuracy:

1. **Baseline:** one shared engine computes every layer, one multiply-add at a time, in 32-bit float.
2. **Dataflow:** every layer gets its own engine, and all layers run at once, connected by FIFOs.
3. **Dataflow + mixed precision (MP):** the same pipeline with 4 to 8-bit integers, chosen per layer.

![Project overview](figures/fig_framework.png)

## Results

| Design | Images/s | Speedup | Latency | LUT | FF | DSP | BRAM18K | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 0.8 | 1× | 1,250 ms | 4,398 | 3,158 | 12 | 234 (81%) | 86.14% |
| Dataflow | 269 | 336× | 7.56 ms | 60,955 | 67,071 | 256 | 352 (**122%**, does not fit) | 86.14% |
| **Dataflow + MP** | **462** | **578×** | **4.69 ms** | 39,679 | 34,314 | 53 | 100 (35%) | 84.94% |

Vitis HLS 2023.2, `xck26-sfvc784-2LV-c`, 100 MHz. Speed and resources are C-synthesis estimates; the designs were
not co-simulated or run on the board. Accuracy is measured with the HLS C++ on all 10,000 test images.
Synthesis reports are in [`results/`](results/).

| Resource use | Cycles per layer |
|---|---|
| ![Device utilization](figures/fig_util.png) | ![Per-layer interval](figures/fig_layers.png) |

Mixed precision fixes both problems of the float pipeline: the weights now fit in BRAM, and integer accumulation
lets the five layers that were stuck at II = 2 run at II = 1.

## How it works

**Model.** ResNet-8 has 77,706 parameters and needs 12.5 M multiply-adds per image.

![ResNet-8](figures/fig_resnet.png)

**Accelerator.** 18 processes run in parallel. Each convolution engine has a line buffer, SIMD × PE multipliers and a
pipelined loop. The skip-connection FIFOs are sized with a deadlock test.

![Dataflow architecture](figures/fig_architecture.png)

**Bit widths.** Layers differ a lot in how well they tolerate few bits, so a greedy search picks the width of each one.

![Quantization study](figures/fig_quant.png)

## Repository

```
python/      train the model, export weights and reference outputs
data/        exported weights; reference vectors are generated here
hls/         Baseline: kernel, testbench, build scripts
dataflow/    Dataflow and Dataflow + MP
  src/         HLS kernels (df_* = float, df2_* = mixed precision)
  tb/          testbenches
  quant/       bit-width search and fixed-point export
  python/      per-layer weight export, cycle model for choosing SIMD × PE
  scripts/     native build and Vitis scripts
  native/      hls::stream replacement for building without Vitis
results/     synthesis reports
figures/     figures used above
```

In the code, the designs are called `v0` (Baseline), `df_v1` (Dataflow) and `df_v2` (Dataflow + MP).
`df_v1b` is a float version with the lane arrangement of `df_v2`; it was not synthesized.

## Run it

Run everything from the repository root.

**1. Setup** (Python 3.12 or newer, g++)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python python/export.py          # downloads CIFAR-10 (170 MB), writes the reference vectors
```

The export also rewrites `data/weights/`. Values can differ from the committed ones in the last digit (about 1e-7);
`git checkout data/weights` restores them.

**2. Check the designs without Vitis**
```bash
bash hls/scripts/build_native.sh                          # Baseline
VARIANT=df_v1 bash dataflow/scripts/build_native.sh       # Dataflow
VARIANT=df_v2 bash dataflow/scripts/build_native.sh       # Dataflow + MP
```
Each command compares every layer with the Python reference on 10 images. Add `--n-acc 10000` to measure accuracy on
the full test set (a few minutes).

**3. Synthesize** (Vitis HLS 2023.2)
```bash
STEPS=csynth vitis_hls -f hls/scripts/v0_baseline.tcl                 # Baseline
VARIANT=df_v1 STEPS=csynth vitis_hls -f dataflow/scripts/df.tcl       # Dataflow
VARIANT=df_v2 STEPS=csynth vitis_hls -f dataflow/scripts/df.tcl       # Dataflow + MP
```
Reports go to `hls/build/` and `dataflow/build/`.

**Optional**
```bash
python dataflow/quant/study.py all                         # repeat the bit-width study (about 15 min)
python dataflow/python/balance.py --check-v1               # cycle model vs. synthesis
bash dataflow/scripts/build_native.sh --fifo-search        # smallest FIFO depths without deadlock
```
