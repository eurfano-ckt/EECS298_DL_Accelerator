# Dataflow ResNet-8: design notes (df_v1)

## 1. Architecture
```
load -> conv0 -> dup1 -+-> s1_conv1 -> s1_conv2 -+-> add1 -> dup2 -+-> s2_conv1 -> s2_conv2 -+-> add2 -> dup3 ...
                       +-------- s1_skip --------+                 +-> s2_short --> s2_skip --+
... dup3 -+-> s3_conv1 -> s3_conv2 -+-> add3 -> pool_fc -> store
          +-> s3_short --> s3_skip -+
```
18 processes in one `#pragma HLS DATAFLOW` region (`src/df_top.cpp`). Each conv layer is its own
instance of `conv_layer<...>` (`src/df_layers.h`), with its own weight ROM and its own parallelism.
All processes loop over `n_images`, so image *i+1* enters conv0 while image *i* is still in stack 3.
Throughput = 1 image per (slowest stage) cycles.

**Streams.** One `float` per beat, in HWC order (row by row, pixel by pixel, channel innermost).
The DDR layout stays CHW (same as v0 and `data/vectors`); `load` bursts an image into a buffer and
emits it as HWC.

**Weights.** `python/export_layers.py` rewrites the team's `data/weights/weights.bin` into one array per
layer, `DFW_<layer>[Cout][K*K][Cin]` (Cin innermost), plus `DFB_<layer>[Cout]`. It only reorders
values, so the result is bit-exact (checked by the script) and the same on every machine. Per-layer arrays
are required: if several dataflow processes read the one flat ROM, Vitis builds a full copy for each
(the v0 lesson: 375/288 BRAM).

## 2. The conv engine (`conv_layer`)
Template parameters: shape (CIN, COUT, H, W, K, S, P), ReLU, and the parallelism **SIMD** (input channels
per cycle, divides CIN) and **PE** (output channels per cycle, divides COUT). SIMD×PE multipliers.

- **Line buffer** `lb[K][W][CIN]`, row `r` stored in slot `r % K`. For each output row, the input rows
  it needs are read first (`READ_ROWS`), then the row is computed (`COL`). Stride 2 and the 1×1
  shortcut use the same code; trailing rows nobody needs are read and dropped (`DRAIN`).
  Partitioned by SIMD on the channel dimension.
- **MAC loop**, pipelined, iterating over (kernel position kk, input group cg, output group og) with
  **og innermost**. Each iteration does SIMD×PE multiplies, adds each PE's SIMD products with a balanced
  adder tree (`TreeSum`), and accumulates into `acc[og][pe]`.
- **Why og innermost:** in float, `acc += ...` takes 4 cycles (fadd latency), which is what holds
  v0 to about 10 cycles/MAC and would hold a plain pipelined loop to II=4. With og innermost, the same
  `acc[og]` is updated only every OG = COUT/PE iterations, so II=1 when OG ≥ 4 (declared to HLS with
  `DEPENDENCE ... distance=OG`). If OG < 4, II = ceil(4/OG), and `balance.py` charges for it.
- **Weight ROM** partitioned cyclic by PE (dim 1) and SIMD (dim 3): SIMD×PE banks, one read each per cycle.
- After the MAC loop, the COUT results are written to the output stream one per cycle (`WRITE`).

## 3. Residual skip FIFOs (the buffering problem)
At a fork (`dup`), the same data goes down the main path (two convs) and the skip path. The add at the
join needs the main path's first output before it can consume anything from the skip path. Until then,
everything the fork sends down the skip path has to sit in the skip FIFO. If it's too small, the fork
blocks, the main path starves, and the whole pipeline **deadlocks**.

**How the depth is found: an exact check without Vitis.** `native/hls_stream.h` can run every process in its
own thread with every FIFO bounded to its declared depth (`--threaded`). Processes with blocking reads/writes
on bounded FIFOs form a Kahn process network, which is determinate. So whether it deadlocks depends only on
the depths and on each process's order of stream accesses, not on timing or thread scheduling. The RTL has
the same access order, so this answers the deadlock question for the hardware. `--fifo-search` binary-searches
the smallest deadlock-free depth of each skip FIFO (2 images, other FIFOs at their declared depths).

**Results (2026-11-29, df_v1):**
| FIFO | minimum (measured) | why (analysis) | chosen | BRAM_18K (32-bit) |
|---|---:|---|---:|---:|
| s1_skip | 1535 | s1_conv2's first output needs s1_conv1 rows 0–1, so 3 input rows = 3×32×16 = 1536, minus 1 held in the chain FIFOs | 2048 | ~4 |
| s2_skip | 1024 | s2_short makes 2 output rows (2×16×32) before s2_conv2's first output | 1280 | ~3 |
| s3_skip | 1024 | same pattern, 2×8×64 | 1280 | ~3 |

So about 10 BRAM_18K for all residual buffering, compared with v0's 90 for three full feature-map buffers.
The search is deterministic: two runs gave the same numbers. A forced `--fifo s1_skip=2` deadlocks with
`dup1` blocked on the full `s1_skip`, as predicted.

**Caveats.** (a) Where the RTL reads or writes two FIFOs in the same cycle (`add_relu`, `dup`), the
native model does them one after the other, which can need about one more slot; hence the margin.
(b) Deadlock-free doesn't mean stall-free: deeper FIFOs can still raise throughput. Measure in cosim.
(c) The depths come from this line-buffer design, which reads whole rows. A design that starts computing
as soon as K rows + K pixels are present (Minnella et al.'s direction) would need smaller skip FIFOs.
That's a df_v2 idea.

## 4. Balancing the layers (`python/balance.py`)
Throughput is set by the slowest stage, so a layer with fewer MACs should get fewer lanes. The script
models each layer's cycles per image as

```
reads (H*W*CIN)  +  HO*WO * [ (OG + 3) + (K*K*CG*OG*II + pipeline_depth) + (COUT + 3) ]
                     init          MAC loop                            write
```
with II = max(1, ceil(4/OG)) and pipeline_depth = 2 + 3 (fmul) + 4·ceil(log2 SIMD) (tree) + 4 + 1, and DSPs
= 5 per lane (fmul 3 + fadd 2, from the v0 csynth report). It then finds the smallest target T for which
every layer can reach ≤ T cycles within the DSP budget, giving each layer its cheapest (SIMD, PE).

`--sweep` (model, not synthesis):
| DSP budget | interval (cycles/image) | images/s @100 MHz | DSP used | BRAM_18K (weights+line buf, rough) |
|---:|---:|---:|---:|---:|
| 100 | 1,197,104 | 84 | 100 | 181 |
| 300 | 325,728 | 307 | 300 | 206 |
| **500 (df_v1)** | **208,992** | **478** | **425** | **234** |
| 750 | 161,328 | 620 | 715 | 275 |
| 900+ | 139,360 | 718 | 850 | 304 |

**What the model shows:**
1. **Throughput stops improving at about 139K cycles/image** however many DSPs are added. Fixed costs per
   output pixel take over: the scalar output stream (COUT cycles per pixel to write), the INIT loop, and
   refilling the MAC pipeline at every pixel. For s1_conv1 at 32 lanes, the MACs take about 74K cycles
   but the total is about 139K.
2. **In float, BRAM is the limit, not DSPs.** The weights alone are about 135 BRAM_18K even before
   partitioning. Splitting the ROM into banks pushes the estimate to 234–304 of 288.

Both point to the next steps (section 6).

## 5. What to check first in csynth (df_v1 has never been synthesized)
1. **Each `DFW_*` ROM appears once**, inside its own conv instance, and total BRAM is close to the
   estimate (~234 + ~10 FIFOs + line buffers). If one appears twice, a second function is reading it.
2. **ARRAY_PARTITION on the weight-array arguments is applied** (factor PE / SIMD): look for SIMD×PE ROM banks.
3. **MAC loops reach the II the model expects** (1 when OG ≥ 4). Check that the
   `DEPENDENCE ... dependent=true distance=OG` syntax is accepted in 2023.2; if not, try
   `type=inter dependent=false` only where OG ≥ 4.
4. Template parameters in pragma factors (`factor=PE`) are accepted.
5. DATAFLOW messages: watch for warnings about `n_images` fanning out to all processes, or about
   non-canonical dataflow. Fix: give each process its own copy, or use a constant count.
6. `TreeSum` recursion is inlined (no sub-module per level).
7. Timing at 10 ns.
8. **Cosim with 2 images** (`STEPS="csynth cosim"` in one run; the script resets the solution each run): measure the per-image interval and compare it with the model
   (~209K). Then put the csynth/cosim constants back into `balance.py`.

## 6. Next variants (ideas, in order of expected payoff)
- **df_v2, remove the per-pixel overhead:** wider streams (a PE-wide or COUT-wide vector per beat), fold INIT
  into the first MAC iteration, and flatten COL×MAC so the pipeline doesn't refill per pixel. The model says the
  current ceiling is about 139K cycles; this attacks it directly.
- **Fixed-point / int8** (needs a quantization study; the main line's fixed-point work can be shared): halves or
  quarters the weight BRAM, cuts DSP per lane from 5 to 1 (or 0.5 with int8 packing), and removes the fadd II
  issue completely.
- **Finer-grained line buffer** (start after K-1 rows + K pixels): lower latency and smaller skip FIFOs.
- **Board run** (PYNQ on the KR260): measured images/s and power, compared with the shared-engine design.
