"""Prepare and run Compressor pooling backward on Ascend."""

from __future__ import annotations

import argparse

import torch

if __package__:
    from . import kernel, layout
    from .compressor_bwd import compile_compressor_bwd
else:
    import kernel
    import layout
    from compressor_bwd import compile_compressor_bwd


def compressor_bwd(
    x,
    wkv,
    wgate,
    d_cmp,
    softmax,
    kv,
    *,
    cmp_ratio,
    coff=1,
    seqused=None,
    start_pos=None,
    cu_seqlens=None,
    out_cu_seqlens=None,
    cube_blocks=None,
):
    """Compute ``d_x``, ``d_wkv``, ``d_wgate`` and ``d_ape``.

    ``x`` is ``[B, S, H]`` or packed ``[T, H]`` with ``cu_seqlens``. ``wkv`` and
    ``wgate`` are ``[coff * D, H]``. ``d_cmp`` is ``[groups, D]`` in FP32 or
    the same dtype as ``x``. The scatter computes in FP32 and writes projection
    gradients in the dtype of ``x``. The saved ``softmax`` and ``kv`` are
    ``[groups, coff * cmp_ratio, D]`` in segment order.
    ``H`` must be a multiple of 256. ``D`` is 128 or 512. Only complete
    windows participate. Without ``out_cu_seqlens``, each segment reserves
    ``length // cmp_ratio`` input rows, including inactive windows past
    ``seqused``. Passing the prefix packs only the active windows. Tokens
    outside active windows have zero gradients.
    The returned ``d_x``, ``d_wkv`` and ``d_wgate`` match the corresponding
    input shapes and dtype. ``d_ape`` is FP32 with shape ``[cmp_ratio, coff * D]``.

    ``cube_blocks`` defaults to the number of AICs on the input device.
    The projection gradients use the joint Cube schedule, which requires
    ``coff * D`` to be divisible by 256.
    """
    if coff not in (1, 2):
        raise ValueError(f"coff must be 1 or 2, got {coff}")
    if cmp_ratio < 2 or cmp_ratio > 128:
        raise ValueError(f"cmp_ratio must be in [2, 128], got {cmp_ratio}")
    dtype = _dtype_name(x.dtype)
    if wkv.dtype != x.dtype or wgate.dtype != x.dtype:
        raise ValueError("x, wkv and wgate must use the same dtype")
    if d_cmp.dtype not in (x.dtype, torch.float32):
        raise ValueError("d_cmp must be float32 or use the same dtype as x")
    d_cmp_dtype = "float32" if d_cmp.dtype == torch.float32 else dtype
    use_dense_meta = (
        coff == 2
        and cmp_ratio == 4
        and x.ndim == 3
        and x.shape[0] == 1
        and x.shape[1] > 0
        and x.shape[1] % (kernel.DENSE_META_GROUP_TILE * cmp_ratio) == 0
        and seqused is None
        and start_pos is None
        and cu_seqlens is None
        and out_cu_seqlens is None
    )
    if use_dense_meta:
        flat = x[0]
    else:
        flat, cu, used, starts = layout.normalize_layout(x, seqused, start_pos, cu_seqlens)
    flat = flat.contiguous()
    tokens, hidden = flat.shape
    compress_dim = wkv.shape[0]
    head_dim = compress_dim // coff
    if head_dim not in (128, 512) or compress_dim != coff * head_dim:
        raise ValueError("D must be 128 or 512 and wkv/wgate must be [coff * D, H]")
    if compress_dim % 256:
        raise ValueError("joint Cube work requires compress_dim divisible by 256")
    if hidden % 256 != 0 or hidden < 256:
        raise ValueError(f"H must be a positive multiple of 256, got {hidden}")
    if wkv.shape != (compress_dim, hidden) or wgate.shape != (compress_dim, hidden):
        raise ValueError("wkv and wgate must both be [coff * D, H]")
    if use_dense_meta:
        groups = tokens // cmp_ratio
    else:
        lengths = cu.diff().tolist()
        layout.validate_segments(lengths, used, starts, cmp_ratio)
        counts = layout.window_counts(lengths, used, cmp_ratio, out_cu_seqlens)
        groups = sum(counts)
    window = coff * cmp_ratio
    if d_cmp.shape != (groups, head_dim):
        raise ValueError(f"d_cmp must be [{groups}, {head_dim}]")
    if softmax.shape != (groups, window, head_dim) or kv.shape != softmax.shape:
        raise ValueError(f"softmax and kv must be [{groups}, {window}, {head_dim}]")
    if softmax.dtype != torch.float32 or kv.dtype != torch.float32:
        raise ValueError("softmax and kv must be float32")
    if groups == 0:
        d_ape = x.new_zeros((cmp_ratio, compress_dim), dtype=torch.float32)
        return torch.zeros_like(x), torch.zeros_like(wkv), torch.zeros_like(wgate), d_ape

    device = flat.device
    cube_blocks = _resolve_cube_blocks(device, cube_blocks)
    wkv = wkv.contiguous()
    wgate = wgate.contiguous()
    d_cmp = d_cmp.contiguous()
    softmax = softmax.contiguous()
    kv = kv.contiguous()
    # Expand routing windows and zero-only token ranges.
    if use_dense_meta:
        meta = torch.empty((groups, 5), dtype=torch.int32, device=device)
        fill_meta = compile_compressor_bwd("fill_dense_meta", groups)
        fill_meta(meta)
    else:
        ranges, rows = layout.packed_meta_ranges(lengths, used, starts, counts, cmp_ratio, groups)
        num_ranges = len(ranges)
        if num_ranges <= kernel.PACKED_META_MAX_RANGES:
            pad_ranges = (-num_ranges) % 8
            ranges += [(0, 0, 0, 0, 0)] * pad_ranges
            ranges_dev = torch.tensor(ranges, dtype=torch.int32, device="cpu").to(device=device)
            fill_packed = compile_compressor_bwd("fill_packed_meta", num_ranges, rows, cmp_ratio, coff)
            meta = fill_packed(ranges_dev)[:rows]
        else:
            meta = layout.build_meta(lengths, used, starts, cmp_ratio, coff, device, counts=counts)

    # Run pooling backward on the Vector cores and combine APE partials.
    meta_rows = meta.shape[0]
    scatter = compile_compressor_bwd(
        "scatter", groups, tokens, head_dim, cmp_ratio, coff, dtype, meta_rows=meta_rows, d_cmp_dtype=d_cmp_dtype
    )
    reduce = compile_compressor_bwd("reduce_ape", cmp_ratio, compress_dim)
    d_new_kv, d_new_score, partial = scatter(d_cmp, softmax, kv, meta)
    d_ape = reduce(partial)

    # Run the projection gradients on Cube cores.
    pad = (256 - tokens % 256) % 256
    gemm_tokens = tokens + pad
    d_kv = _pad_rows(d_new_kv, pad)
    d_score = _pad_rows(d_new_score, pad)
    gemm_key = (gemm_tokens, hidden, compress_dim, dtype, cube_blocks)
    # Limit this specialization to the dense C4 cases with measured padding overhead.
    use_x_tail = (
        pad != 0
        and dtype == "bfloat16"
        and cube_blocks == 28
        and x.shape == (1, 8196, hidden)
        and hidden in (4096, 7168)
        and cmp_ratio == 4
        and coff == 2
        and cu_seqlens is None
        and out_cu_seqlens is None
        and seqused is None
        and start_pos is None
    )
    cube_x = flat if use_x_tail else _pad_rows(flat, pad)
    if use_x_tail:
        joint = compile_compressor_bwd("joint_cube", *gemm_key, x_tokens=tokens)
    else:
        joint = compile_compressor_bwd("joint_cube", *gemm_key)
    d_x, d_wkv, d_wgate = joint(d_kv, d_score, wkv, wgate, cube_x)
    d_x = d_x[:tokens]
    if x.ndim == 3:
        d_x = d_x.view(x.shape)
    return d_x, d_wkv, d_wgate, d_ape


def _dtype_name(dtype):
    if dtype == torch.bfloat16:
        return "bfloat16"
    if dtype == torch.float16:
        return "float16"
    raise ValueError("x, wkv and wgate must be bfloat16 or float16")


def _pad_rows(tensor, rows):
    if rows == 0:
        return tensor
    pad = tensor.new_zeros((rows, tensor.shape[-1]))
    return torch.cat((tensor, pad), dim=0)


def _resolve_cube_blocks(device, cube_blocks):
    if cube_blocks is None:
        cube_blocks = int(torch.npu.get_device_properties(device.index).cube_core_num)
    if cube_blocks <= 0:
        raise ValueError("cube_blocks must be positive")
    return cube_blocks


def run_regression_perf(batch=1, seq=8192, hidden=4096, head_dim=512, cmp_ratio=4, coff=2, *, cube_blocks=None):
    from tilelang.profiler import do_bench

    if __package__:
        from .compressor_test_utils import make_inputs
    else:
        from compressor_test_utils import make_inputs

    dtype = torch.bfloat16
    x, wkv, wgate, _ape = make_inputs(batch, seq, hidden, head_dim, cmp_ratio, coff, dtype, device="npu")
    cube_blocks = _resolve_cube_blocks(x.device, cube_blocks)
    groups = batch * seq // cmp_ratio
    window = coff * cmp_ratio
    softmax = torch.softmax(torch.randn(groups, window, head_dim, device="npu"), dim=1)
    kv = torch.randn(groups, window, head_dim, device="npu")
    d_cmp = torch.randn(groups, head_dim, device="npu", dtype=dtype)

    def launch():
        return compressor_bwd(x, wkv, wgate, d_cmp, softmax, kv, cmp_ratio=cmp_ratio, coff=coff, cube_blocks=cube_blocks)

    # Compile and complete the first launch before entering the benchmark.
    launch()
    torch.npu.synchronize()
    latency = do_bench(launch, backend="msprof", _n_warmup=10, _n_repeat=20)
    tokens = batch * seq
    compress_dim = coff * head_dim
    flops = 8.0 * tokens * compress_dim * hidden
    tflops = flops / (latency * 1e9)
    print(
        f"compressor_bwd (T={tokens}, H={hidden}, D={head_dim}, coff={coff}, ratio={cmp_ratio}, "
        f"cube_blocks={cube_blocks}): "
        f"{latency * 1000:.2f} us | {tflops:.1f} TFLOPS"
    )
    return latency


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", action=argparse.BooleanOptionalAction, default=True, help="benchmark after correctness checks")
    parser.add_argument("--cube-blocks", type=int, help="override the detected AIC count for comparison runs")
    parser.add_argument("--joint-cube", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if __package__:
        from .compressor_test_utils import run_correctness
    else:
        from compressor_test_utils import run_correctness

    options = {"cube_blocks": args.cube_blocks}
    run_correctness(**options)
    run_correctness(seq=256, head_dim=512, coff=1, cmp_ratio=128, **options)
    run_correctness(batch=2, seq=128, dtype=torch.float16, seqused=[64, 128], start_pos=[1, 0], packed=True, **options)
    if args.bench:
        run_regression_perf(**options)


if __name__ == "__main__":
    main()
