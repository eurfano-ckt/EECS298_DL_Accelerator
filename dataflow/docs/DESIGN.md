# Dataflow ResNet-8: design notes (df_v1, df_v1b, df_v2)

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

## 5. What to check first in csynth (written before the first csynth; results in section 7)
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
- **df_v3, remove the per-pixel overhead:** wider streams (a PE-wide or COUT-wide vector per beat), fold INIT
  into the first MAC iteration, and flatten COL×MAC so the pipeline doesn't refill per pixel. The model says the
  current ceiling is about 139K cycles; this attacks it directly.
- ~~Fixed-point~~: done as df_v2 (section 7). Next on top of it: more lanes, since an integer lane costs ~1 DSP
  instead of 5 (the budget that gave 16 float lanes per layer gives ~80 integer ones).
- **Finer-grained line buffer** (start after K-1 rows + K pixels): lower latency and smaller skip FIFOs.
- **Board run** (PYNQ on the KR260): measured images/s and power, compared with the shared-engine design.

## 7. First csynth (2026-11-30) and the two fixes

Report: `dataflow/results/df_v1/df_top_csynth.rpt` (Vitis HLS 2023.2, xck26, 10 ns, run by a teammate).
It synthesized without pragma errors and meets timing (7.30 ns est.). Interval 371,972 cycles (3.72 ms/image,
~269 images/s, ~336× v0), latency 755,532 cycles, DSP 256, LUT 60,955, FF 67,071, **BRAM_18K 352 / 288 (122%)**.

Note on csynth's min/max: each conv's interval is a range because `READ_ROWS` has `LOOP_TRIPCOUNT min=1 max=2`.
The true value is the min for stride-1 layers and the max for stride-2 layers (they really read 2 rows per output row).

### 7.1 Problem 1, II=2 on the OG=4 layers -> df_v1b (`src/df_config_v1b.h`)
Every layer with OG = COUT/PE = 4 (s1_conv1, s1_conv2, s2_conv1, s2_conv2, s3_conv2) got ~2× the planned cycles
and exactly half the planned DSPs. Layers with OG >= 8 matched the plan. Reading: the float accumulate chain
(fadd + the acc register mux) needs 5..8 cycles, the loop re-reads `acc[og]` after OG iterations, so with OG=4 the
loop ran at II=2 and HLS shared the operators (lanes/2 fmul+fadd units). **Confirmed** by the per-module reports
(`results/df_v1/per_module/*_Pipeline_MAC_csynth.rpt`): MAC achieved II=2 (target 1) in exactly these 5 layers, II=1
in the other 4, and the II=2 loops instantiate lanes/2 `fadd_32ns_32ns_32_4_full_dsp` (4-cycle) + `fmul` units.

Fix: keep OG >= 8, i.e. move lanes from PE (output channels) to SIMD (input channels). Same 16 lanes:
| layer | df_v1 SIMD×PE (OG) | df_v1b SIMD×PE (OG) |
|---|---|---|
| s1_conv1, s1_conv2 | 4×4 (4) | 8×2 (8) |
| s2_conv1 | 1×8 (4) | 2×4 (8) |
| s2_conv2 | 2×8 (4) | 4×4 (8) |
| s3_conv2 | 1×16 (4) | 2×8 (8) |

`balance.py` is now calibrated on this report (`--check-v1`): per pixel OG + COUT + 32 + 3.5·ceil(log2 SIMD)
cycles outside the MAC loop (25 for 1×1), ACC_LAT=8 for float, operators shared when II>1. It reproduces every
layer within 0.4% (cycles) and exactly (DSP, BRAM). It only allows II=1 options now. Prediction for df_v1b:
231,936 cycles/image (−38%), DSP ~436, BRAM ~360: faster, but **still doesn't fit** in float.

### 7.2 Problem 2, BRAM -> df_v2 (fixed point, mixed precision)
BRAM rule that reproduces csynth exactly for all 3×3 layers: per bank, depth rounded **up to a power of two**,
then the cheapest BRAM18 shape (512×36, 1K×18, 2K×9, 4K×4, 8K×2, 16K×1). 1×1 layers come out +3 each (kept
as a constant). So s3_conv2's 16 banks of 2304 floats cost 16 × 8 = 128 BRAM, not 16 × 4.5.

df_v2 (`src/df2_top.cpp`, `src/df2_layers.h`, `src/df2_types.h`, generated `src/df2_qparams.h`):
- Same 18 processes, FIFOs and loop order as df_v1; df_v1b's SIMD/PE.
- Integer types per tensor from the quantization study's final mixed config (weights 4–8 bit, activations
  6–8 bit, `dataflow/quant/results/e3_greedy.json`), generated by `dataflow/quant/export_fixed.py`.
  Value = integer · 2^-frac. Conv: exact accumulation (18–22-bit accumulators, sized from the worst case),
  then `(acc + 2^(s-1)) >> s` and clamp (= AP_RND + AP_SAT, lower clamp 0 = ReLU). Residual add: align to the finer
  binary point, add, same requantize. Pool: the integer sum is the mean with 6 more fraction bits. FC: integer
  logits (output port `int`). Input: raw 8-bit pixels (`ap_uint<8>` m_axi), 1/255 folded into conv0.
- **Packed weights:** one ROM word = the SIMD weights a lane group reads together (`wts[COUT][K*K*CIN/SIMD]`,
  lane s at bits [s·WB, s·WB+WB)), partitioned only by PE. Without packing, s1's 16 banks of 144 six-bit
  weights would each take a whole BRAM; packed it's 2 banks of 144×48 bit. Saves ~38 BRAM in df_v2.
- Types: `ap_int<W>` / `ap_uint<W>` in Vitis; plain `int64_t` in the native build (exact, since every width is
  sized so nothing overflows and every narrowing is an explicit round + clamp).

Verification (native, 2026-11-30): integer outputs of every layer equal qsim's for the 10 golden images, and the
logits are bit-exact on **all 10,000 test images** (accuracy **0.8494**). Same with the real `ap_int` headers
(AMD's open-source HLS_arbitrary_Precision_Types, compiled with g++): per-layer exact + 1,000 images exact.
Threaded: no deadlock; skip FIFO minimums unchanged (1535 / 1024 / 1024).

Estimates (calibrated model, `balance.py --config v1b --precision mixed`): 221,184 cycles/image (2.21 ms,
~452 images/s), DSP ~86 (1 per lane, upper bound: small multipliers may go to LUTs), **BRAM ~112 / 288**.
Uniform 8-bit (`--precision w8a8`): ~128 BRAM. LUT/FF: not estimated, wait for csynth.

What to check in the df_v2 csynth: the ROMs of `ap_uint<SIMD·WB>` words are BRAM (or LUTRAM for the small ones)
and partitioned by PE only; MAC loops at II=1; the `df_lane` range slices become wires; integer DSP count vs
~86; BRAM vs ~112.
