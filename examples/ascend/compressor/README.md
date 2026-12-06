# Compressor forward on Ascend

Stateful learned KV compression for Ascend 950 (`dav-3510`). The example computes
two BF16 projections with FP32 accumulation. Each completed projection is
rounded to BF16 (round to nearest, ties to even) and widened back to FP32
before adding positional scores, pooling, or updating the state cache.
The pooled output and updated state cache are FP32.
An optional postprocessing kernel applies RMSNorm and tail RoPE.

| File | Purpose |
| --- | --- |
| `kernel.py` | Projection, packed bulk reduction/pooling, and direct split-one path |
| `fwd.py` | Shape-specialized compilation, prepared buffers, and functional API |
| `cache.py` | Ring and paged state layout, block table, and row checks |
| `reference.py` | Frozen official CPU pooling reference and output checks |
| `reference/` | Immutable DeepSeek Compressor class snapshot and source attribution |
| `testing.py` | Deterministic cases, timing, environment capture, and retained profiling |
| `ascendc.py` | Native `cann-ops-transformer-custom` wheel comparison adapter |
| `run_compressor.py` | Correctness-gated benchmark and profiling runner |
| `test_compressor.py` | CPU reference contracts and NPU regression tests |

## Contract

Names follow the ops-transformer Compressor forward. Sequence tensors use TND
layout: batch sequences are packed on `T` and split by `cu_seqlens`. `x` is TD,
shaped `[T, D]`, where `D` is the hidden size,
4096 or 7168. The implemented prefill is still only `coff=2`, `cmp_ratio=2`,
and head dimension `head_dim` in `{128, 512}`. `head_dim` is `wkv.shape[0] // coff`.
Overlap is on: each output pools `2 * cmp_ratio` positions, the previous block's
low `head_dim` channels with the current block's high `head_dim` channels.
`coff=1`, other ratios, and the backward arguments `grad_enabled`,
`softmax_score`, and `kv` are not part of this example.

| Input | Layout | Shape | Dtype | Notes |
| --- | --- | --- | --- | --- |
| x | TD | T,D | BF16 | Packed tokens. `D` is hidden |
| wkv, wgate | ND | coff*head_dim,D | BF16 | No transpose at the API boundary |
| state_cache | ND | blocks,block_size,2*coff*head_dim | FP32 | Read-only. kv then score, and score already includes APE |
| ape | ND | cmp_ratio,coff*head_dim | FP32 | Optional. `None` uses zeros and skips the positional add |
| state_block_table | ND | B or B,pages | int32 | Required for both cache modes |
| cu_seqlens | ND | B+1 | int32 | Required. Prefix sums of the packed `T` segments |
| seqused | ND | B | int32 | Optional. `None` means the full segment. A tensor is decode and is not executed yet |
| start_pos | ND | B | int32 | Optional. `None` means zeros |

`cache_mode` is a keyword. Mode 2 is the ring: table `[B]`, row
`position % block_size`. Block id 0 is a real ring block. Mode 1 is paged: table
`[B, pages]`, page `position // block_size`. Paged block id 0 is the skip
sentinel and real pages are numbered from 1. Omit `cache_mode` and the table
rank decides. `state_cache_stride_dim0` accepts 0 or the contiguous dim-0 stride;
the tensor must still be contiguous.

`plan_cache` prefers a ring whose block size is
`align128(coff*cmp_ratio + max(L) - 1)`, at least 128. When that size would
exceed 1024 it falls back to 128-row pages. An explicit mode 2 keeps the ring
above 1024. This planner default is separate from the operator attribute
default, which is paged. Paged mode rejects an end position above int32.

The result contains `cmp_kv`, `out_cu_seqlens`, `state_cache_out`, and
`start_pos_out`. `cmp_kv` is TD, shaped `[T_out, head_dim]`, and is FP32 here.
Passing `norm_weight` `[head_dim]` FP32 adds BF16 outputs `cmp_normed_kv` and `raw_kv`.
`cmp_normed_kv` is each valid pooled row, rounded to BF16 and RMSNormed with `norm_eps`
(default 1e-6). `raw_kv` is `[T, head_dim]`: the high half of the reduced
projection, the channels `[head_dim:]`, with the same norm. `rope` defaults
off. With `rope=True`, the kernel rotates only the last `rope_head_dim` values.
A compressed output `i` reads frequency row
`(start_pos // cmp_ratio) * cmp_ratio + i * cmp_ratio`. A raw token reads its
own position, `start_pos + offset`. Both use complex `freqs_cis` shaped
`[positions, rope_head_dim / 2]`. The table must cover every requested position
on each call, including calls that reuse prepared buffers. The kernel raises a
device assertion for an out-of-range position. Hadamard and quantization stay
outside this kernel.
The official operator returns BF16 `cmp_kv` and updates `state_cache` in place;
this example keeps a separate output cache because pooling reads the input
snapshot. Metadata is int32.

For sequence s with L new tokens and start position p, the output count is
`(p+L)//cmp_ratio - p//cmp_ratio`. Packed capacity is `min(T, T//cmp_ratio+B)`;
only rows below `out_cu_seqlens[-1]` are defined. A ring stores the latest token
in each row. Paged mode stores every new absolute position. Mapped rows this
call does not write keep their input bits. The paged sentinel block is not a
result.

A provided `seqused` tensor is shape-checked on this same `[T, D]` input and
then refused until decode is implemented. Packed sequences may have empty segments,
but total T and B must be positive, with `B <= min(T,4096)` and `T <= 131072`.
`cu_seqlens` must start at zero, be nondecreasing, and end at T. `start_pos` is
nonnegative int32. Tensor contents are not validated by host reads in the NPU API.

`prepare_compressor(..., cmp_ratio=cmp_ratio, coff=coff)` compiles and allocates
once and returns a callable. Calling it submits on the current NPU stream. To
continue a sequence, copy `state_cache_out` and `start_pos_out` into the next
call.

## Implementation

Projection uses 128-token tiles and shape-dependent split-K. All partials
are summed in FP32 before rounding the final projection. The conversions run
in SIMD registers and projection scratch stays FP32. Pooling uses one output
row per task and a 64-wide channel tile.

When split-K is one, pooling consumes projection storage directly. The middle
kernel only produces retained state and metadata, avoiding the full Q allocation
and P-to-Q copy. The state and pooling kernels both round new projections on this path.
New scores receive APE after rounding. Historical state is read as FP32. This still uses three sequential kernel launches and does not
provide a mixed Cube/Vector producer-consumer pipeline.

## Run

Build TileLang with Ascend support; see the [backend guide](../../../tilelang/ascend/README.md).
Use matching PyTorch, torch_npu, CANN, and driver installations. The native
reference comparison additionally requires a server-built
`cann-ops-transformer-custom` wheel containing Compressor. The runner does not
install packages or build that wheel.

From the TileLang repository root:

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
export PYTHONPATH=.
python examples/ascend/compressor/run_compressor.py --suite smoke \
  --providers tilelang --output /tmp/compressor-smoke
python -m pytest examples/ascend/compressor/test_compressor.py -q
```

The default smoke suite has four short history/tail cases. A sweep covers H7168,
both head sizes, T128/512/2048/8192, and single/packed layouts (16 cases):

```bash
python examples/ascend/compressor/run_compressor.py --suite sweep \
  --output /tmp/compressor-sweep
python examples/ascend/compressor/run_compressor.py --suite sweep \
  --hidden 4096 7168 --tokens 128 256 512 1024 2048 8192 \
  --output /tmp/compressor-full
python examples/ascend/compressor/run_compressor.py --suite sweep \
  --tokens 127 129 511 513 2047 2049 --output /tmp/compressor-tails
```

`--list-cases` works without an NPU. Use `--case ID` to select cases, or
`--start-from ID` to resume inclusively into a new output directory. Other suites
are `baseline` (six T128 shapes), `typical` (ragged/empty/large-history cases),
`large` (T8192 single/packed), and `decode` (T1 completing a history block).
Shapes specialize compilation; large sweeps can take substantial compilation
and CPU-reference time. Maximum T/N and sustained decode throughput have not
been validated. This is a prefill-focused example.

## Native wheel and measurement boundaries

By default the runner imports `cann_ops_transformer_custom`, then resolves
`torch.ops.cann_ops_transformer.compressor`. When its internal
`_compressor_forward` is registered, the adapter binds that actual schema by
argument name and takes the compressed tensor from its tuple result. This avoids
public-wrapper positional ordering mismatches. `--ascendc-module` and
`--ascendc-op` override installed names. Both schemas and bound argument types
are saved before the first native call.

r2 overlap is not issued to the native wheel: that implementation enables overlap
only for compression ratio 4. Those cases are recorded as skipped, not as zero
latency. The wheel returns BF16 compressed values and updates a merged FP32 cache in
place; it does not return the TileLang metadata or complete separate ring-state
outputs. It also allocates outputs inside its API. Consequently the comparison
is a native-API diagnostic, not equal-boundary FP32 performance acceptance.
The adapter never synthesizes missing metadata as measured native outputs.

`start_pos` is int32 in both this example and the native operator. History that
does not fit int32 is not a supported input. Default `--ascendc-cache-mode linear` uses paged linear cache
for every T, avoiding a cache-mode change along the length sweep. `auto` permits
short ring cases; forced ring is skipped when the required block exceeds the
inspected arch35 limit of 1024. Cache layouts keep history reads disjoint from
new writes across repeated independent requests.

The runner checks all TileLang outputs before and after timing. Updated FP32
values use elementwise atol=rtol=1e-3; metadata and preserved cache rows are
exact. Paged block 0 is not compared; ring block 0 is a real block. Native BF16 compressed values use a separate configurable diagnostic
tolerance (`--ascendc-atol/rtol`, defaults 1e-2), with the original FP32 threshold
violations also recorded. Native updated FP32 cache still uses 1e-3 and unwritten
cache rows are bitwise checked.

Default timing is ten warmup calls and seven NPU Event samples of twenty calls.
It uses fixed inputs and warm caches, without explicit L2 flushing. Events cover
the complete device-stream interval, including submission and inter-kernel gaps;
they do not measure CPU API latency or isolated kernel time. Buffer allocation
and compilation for TileLang occur outside timing. Swap provider order with
`--providers ascendc tilelang` to check ordering effects.

A separate three-call torch_npu/CANN profile retains available raw data, traces,
and CSVs using Level1/PipeUtilization. `kernel_details.csv` is summarized by name;
its kernel-sum excludes gaps. Use `--metrics Memory` for another supported metric
collection, or `--no-profile` when wrapping the process with external msprof.
`--do-bench` adds `do_bench(backend="msprof")` for both full callables, separately
labeled as a secondary diagnostic because backend aggregation varies and its
temporary data may be deleted. Helper returns are milliseconds; Event results
are microseconds. Pipe ratios do not imply MFU or bandwidth saturation.

Each output directory saves environment/module/library identities, case/CLI
settings, exact inputs and shared weights, golden/results, generated ASC,
individual Event samples, throughput, errors, and retained profiles. A failure
keeps earlier checkpoints and exits nonzero; `--continue-on-error` collects more
cases but still reports failure. Native int32-unsupported cases are explicit
skips, not zero-latency samples.

## PyTorch precision reference

Use `torch_reference.torch_compressor` with captured CPU inputs to compare the
two projection-rounding modes. Pass BF16 `x`, `wkv`, `wgate`, and
`norm_weight` to the reference. For identical RMSNorm weights at the
TileLang API boundary, pass `norm_weight.float()` to TileLang. APE may be BF16
or FP32 and is added in FP32.

```python
from examples.ascend.compressor.torch_reference import torch_compressor

gold = torch_compressor(
    x, wkv, wgate, state_cache, ape, state_block_table, cu_seqlens,
    start_pos=start_pos, norm_weight=norm_weight_bf16,
    round_projection_to_bf16=True, return_intermediates=True,
)
valid = int(gold["out_cu_seqlens"][-1])
```

First compare `cmp_kv[:valid]` before RMSNorm, then compare
`cmp_normed_kv[:valid]` and the complete `raw_kv`. Enable `rope` and pass the
same absolute-position frequency table on both sides to include rotation.
`return_intermediates=True` exposes the FP32 projections and the KV and
scores that enter pooling. The reference's default
`round_projection_to_bf16=False` retains FP32 projection values before APE
and pooling. The BF16 projection branch uses `True`.

## Evidence and limitations

r4 and r128 specialized kernels are not in this tree. Earlier H7168 r4 sweep numbers
do not describe the remaining generic r2 kernels. CPU checks cover the overlap
window, ring and paged continuation, and metadata. They are not a substitute for executing
this example on an NPU. Static split/tiling choices and device-stage profiles still
need measurement; no speedup against the native wheel is claimed. The native wheel
does not implement r2 overlap, so that provider records these cases as skipped.
