# Compressor backward (Ascend)

Backward of the compressor's pooling stage, the same math as CANN
`aclnnCompressorGrad`. RMSNorm and RoPE stay outside the operator: `d_cmp` is
the gradient of the reduced vector.

## Operator entry point

[compressor_bwd.py](compressor_bwd.py) validates and prepares the inputs, launches
the fused kernel, and returns `d_x`, `d_wkv`, `d_wgate`, and `d_ape`.

```python
from examples.ascend.compressor.compressor_bwd import compressor_bwd

d_x, d_wkv, d_wgate, d_ape = compressor_bwd(x, wkv, wgate, d_cmp, softmax, kv, cmp_ratio=4, coff=2)
```

| Files | Purpose |
| --- | --- |
| [kernel.py](kernel.py) | Fused backward and zero-gradient kernels |
| [compressor_bwd.py](compressor_bwd.py) | Host entry point, sequence layout, routing metadata, and cached compilation |
| [reference.py](reference.py) | PyTorch reference |
| [testing.py](testing.py) | Shared input generation |
| [run_compressor_bwd.py](run_compressor_bwd.py) | Correctness checks and the regression benchmark |
| [benchmark_compressor_bwd.py](benchmark_compressor_bwd.py) | Shape and layout performance matrix |
| [test_compressor_bwd.py](test_compressor_bwd.py) | Regression tests |

## Device stages

The four stages execute in one `T.MixedKernel` launch. AIV builds routing
metadata for packed inputs and for dense inputs outside the aligned C4 path.
Aligned C4 uses direct token indexing. When there are enough aligned rows,
it overlaps the next scatter phase with the current dX phase. Both schedules
use joint Cube for dX and dW, and read `x` at its true length. A separate AIV
launch writes the four zero gradients when there are no windows.

The mixed kernel uses an all-AIV barrier, so `cube_blocks` must be within the
device's physical AIC count. Packed routing supports up to 8192 ranges.

| Device stage | Inputs | Outputs |
| --- | --- | --- |
| Routing | Dense window indices or packed ranges | Window and tail metadata |
| Scatter | Metadata and saved tensors `d_cmp`, `softmax`, `kv` | Two token gradients and APE partials |
| APE reduction | Per-core APE partials | `d_ape` |
| Joint Cube | Token gradients, `x`, `wkv`, `wgate` | `d_x`, `d_wkv`, `d_wgate` |

## Computation

For each valid group the forward builds a window, adds APE, applies softmax
over the window, and reduces `softmax * kv_state` across that window. With
`coff=1` the window is the group's own `cmp_ratio` tokens. With `coff=2` it is
interleaved: even rows are the previous group's first `D` projection channels
(missing, and ignored, on the first group of a segment) and odd rows are this
group's second `D` channels. `kv` is that windowed projection, not the product.

```
dV = dC * softmax
dZ = softmax * (dC * kv - sum(softmax * dC * kv))
dX = dV_token @ Wkv + dZ_token @ Wgate
dWkv = dV_token^T @ X
dWgate = dZ_token^T @ X
dApe[pos % cmp_ratio] += dZ
```

`dV_token` and `dZ_token` are scattered back to the token rows. Overlap writes
the two halves into disjoint channel ranges, so the scatter does not use
atomics. APE partials are private to each core and summed in core order.

The vector kernel rounds token gradients to the input dtype before the Cube
GEMMs, matching a cast-then-matmul pipeline. `d_ape` stays fp32. `H` is a
multiple of 256 and `D` is 128 or 512, which covers the C4A (`D=512`,
`coff=2`, `cmp_ratio=4`), C4Li (`D=128`, `coff=2`, `cmp_ratio=4`) and C128A
(`D=512`, `coff=1`, `cmp_ratio=128`) shapes. Token gradients and `d_x` are
padded to a multiple of 256 within the fused kernel. `x` keeps its true length,
and the weight GEMM zero-fills the final K tile.

## Variable-length inputs

Pass packed `x[T,H]` and the input prefix `cu_seqlens[N+1]` to
`compressor_bwd`. Each sequence contributes only complete windows. For
`cmp_ratio=4` and sequence lengths `[3,5]`, the input prefix is `[0,3,8]`,
and the optional int32 `out_cu_seqlens` is `[0,0,1]`. Pass one row of
`d_cmp`, `softmax`, and `kv` in this example. The first three tokens and
the last token receive zero gradients. If the entire batch has zero
complete windows, pass empty window tensors and the operator returns zero
gradients for all four outputs.

When `seqused` is present, each sequence uses its first `seqused[i]` tokens.
With `out_cu_seqlens`, the saved tensors contain only active windows.
Without it, each sequence retains `length // cmp_ratio` slots, including
inactive slots. `d_cmp` accepts FP32 or the same BF16/FP16 dtype as `x`.
Scatter computes the pooling gradients in FP32, then writes the projection
gradients in the dtype of `x` for the Cube GEMMs. `d_ape` stays FP32.

```bash
export PYTHONPATH=.
python examples/ascend/compressor/run_compressor_bwd.py --no-bench
python examples/ascend/compressor/run_compressor_bwd.py
python -m pytest examples/ascend/compressor/test_compressor_bwd.py -q
```

The device tests share the precision check in `test_compressor_bwd.py`.
At least 99.5% of elements must pass the dtype-specific comparison.
The tests check that unused token gradients are zero and that repeated
launches return the same four gradients. Use `-s` to see per-output metrics.

```bash
test_file=examples/ascend/compressor/test_compressor_bwd.py
python -m pytest "$test_file" -q -s -k 'flash-c4a-dense-t8192 and fp32_d_cmp'
TILELANG_COMPRESSOR_LARGE_TESTS=1 python -m pytest "$test_file" -q -s -k compressor_bwd_precision
```

The joint Cube schedule requires `coff * D` to be a multiple of 256.
The benchmark shape is `T=8192`, `H=4096`, `D=512`, `coff=2`, `cmp_ratio=4`.
Reported TFLOPS count the four projection GEMMs (`8 * T * coff * D * H`) and
the timed region includes the scatter and APE reduction.

## Performance matrix

[benchmark_compressor_bwd.py](benchmark_compressor_bwd.py) covers the current
BF16 backward interface for both Flash (`H=4096`) and Pro (`H=7168`), each with
C128A, C4A, and C4Li. The original 64 aligned cases and the 24 varlen cases
make up the full 88-case matrix.

| Suite | Cases | Shapes and purpose |
| --- | ---: | --- |
| `core` | 6 | Dense `N=1, T=8192` for all six model and compression combinations. `flash-c4a-dense-t8192` is the existing benchmark shape. |
| `length` | 18 | Dense `N=1` with `T=r, 384, 32768` for each combination. This covers one compression group, Cube row padding, and a longer sequence. |
| `layout` | 28 | Fixed `T=8192` with packed `N=1`, equal `N=4`, ragged `N=4` with lengths `[128,512,2048,5504]`, and equal `N=32` for each combination. The four C4 combinations also run dense `T=8196` to exercise the generic metadata path and Cube padding. |
| `stress` | 12 | `T=131072` with dense `N=1` and packed equal lengths at the largest aligned `N` for that ratio. C4 uses `N=4096` with 32 tokens per sequence. C128 uses `N=1024` with 128 tokens per sequence. |
| `varlen` | 24 | Packed aligned and unaligned pairs, all with explicit `out_cu_seqlens`. The pairs hold `N,T,H,D,r,c` fixed and alternate lengths `L-1,L+1` in the unaligned case. Uses `T=8192,N=32` and `T=131072` at the same `N` as `stress`. |

List the matrix on any machine with Python. From the repository root, with
`PYTHONPATH=.`, run the full matrix on the Ascend device and save the CSV.

```bash
bench=examples/ascend/compressor/benchmark_compressor_bwd.py

python "$bench" --list
python "$bench" --suite all --cube-blocks 28 --backend both --output compressor_bwd_perf.csv
```

Run the existing performance point first, select a suite, or rerun one case
using the names printed by `--list`.

```bash
python "$bench" --case flash-c4a-dense-t8192 --cube-blocks 28
python "$bench" --suite core --cube-blocks 28 --output compressor_bwd_core.csv
python "$bench" --case pro-c4li-packed-n4-ragged --cube-blocks 28 --backend both
```

### Variable-length performance

Compare the original Flash C4A dense case and two packed cases with the same
`T=8192`. The packed pair uses the compact interface for both inputs.

```bash
bench=examples/ascend/compressor/benchmark_compressor_bwd.py
python "$bench" --case flash-c4a-dense-t8192 --case flash-c4a-varlen-n32-aligned \
  --case flash-c4a-varlen-n32-unaligned --cube-blocks 28 --backend both \
  --no-l2-flush --output compressor_varlen_quick.csv
python "$bench" --suite varlen --cube-blocks 28 --backend both \
  --no-l2-flush --output compressor_varlen.csv
python "$bench" --suite varlen --d-cmp-dtype float32 --cube-blocks 28 \
  --backend both --no-l2-flush --output compressor_varlen_fp32_dcmp.csv
```

`M` is the actual number of compressed windows and `T_effective = M * ratio`
counts tokens in complete groups. `mfu_pct` retains the original `T`-based
formula. `effective_mfu_pct` uses `T_effective` in the same formula, so it
discounts incomplete tails while keeping the measured device time.
`d_cmp_dtype` records the upstream dtype. The default is BF16. The peak for
both runs uses BF16 Cube because the projection GEMMs use BF16 inputs.

`msprof_us` is the device-task time used by the original benchmark. `wall_us`
is synchronized wall time and includes host-side metadata and submission.
Inputs and the first JIT launch are prepared before timing. CSV records `T_cube`,
the token count after padding to 256 for GEMMs, while TFLOPS use unpadded `T`
to match the original benchmark. The default is 10 warmups and 20 measured
iterations. Cases with `N >= 1024` default to one warmup and one measured
iteration to reduce profiler volume. Both counts can be overridden with
`--warmup` and `--repeat`.

The CSV records the BF16 Cube peak as `peak_tflops` and reports
`mfu_pct = 100 * tflops / peak_tflops`. This uses msprof device time and the
same unpadded FLOP count. A run with 28 Cube blocks defaults to 378 TFLOPS,
the 28-AIC Ascend 950 BF16 Cube reference. Use `--peak-tflops` to set the peak
for your hardware and participating AICs. `mfu_pct` is blank for wall-only
timing or when a peak is unavailable.
[Ascend 950 NPU architecture white paper, Table 3-1](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=14)

Use `--launch-only --repeat 5` to submit five calls under an external profiler
without starting the benchmark's own timers. Filter the external capture to
the Compressor kernel and inspect the individual task durations.

For the Flash C4A dense `T=8192` case with BF16 projections, FP32 `d_cmp`, and
28 AICs, both AIVs in each group run scatter. Each AIV owns 256 channels of
each projection half and writes those same columns into the shared APE partial.

The CSV is created at a new path and each completed row is flushed. If a case
fails or a run is interrupted, use its printed name with `--case` to retry
that case or `--start-at` to resume the suite in a new CSV.

```bash
python "$bench" --suite all --start-at pro-c4a-packed-n4096-t131072 --cube-blocks 28 \
  --backend both --output compressor_bwd_remaining.csv
```

If the driver reports an error from `aclrtDeviceL2CacheFlush`, the wall backend
can run the case without that call. Use `--no-l2-flush` to also collect msprof
device timings without flushing L2. The CSV column `msprof_l2_flush` records
the selected cache protocol. Compare device timings using the same setting.

```bash
python "$bench" --case pro-c4a-dense-t32768 --cube-blocks 28 --backend wall
python "$bench" --suite all --start-at pro-c4a-dense-t32768 --cube-blocks 28 \
  --backend both --no-l2-flush --output compressor_bwd_no_l2_flush.csv
```
