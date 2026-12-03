"""Ascend compressor backward: dX, dWkv, dWgate and dApe.

The launch follows the CANN CompressorGrad pipeline. Vector cores apply the
Hadamard and softmax backward and scatter the result onto tokens; Cube cores
then evaluate the four projection GEMMs. See ``README.md`` for the layout and
the supported shapes.
"""

from __future__ import annotations

import argparse
from itertools import accumulate

import torch
import tilelang

from kernel import (
    DENSE_META_GROUP_TILE,
    PACKED_META_MAX_RANGES,
    compressor_dw,
    compressor_dx,
    compressor_fill_dense_meta,
    compressor_fill_packed_meta,
    compressor_joint_cube,
    compressor_reduce_ape,
    compressor_scatter,
)
from reference import backward_rounded, compress_forward, normalize_layout, validate_segments, window_counts
from tilelang.profiler import do_bench

_CACHE = {}


def _compile(name, key, builder, out_idx):
    slot = (name, key)
    kernel = _CACHE.get(slot)
    if kernel is None:
        kernel = tilelang.compile(builder(), out_idx=out_idx, target="ascend")
        _CACHE[slot] = kernel
    return kernel


def _dtype_name(dtype):
    if dtype == torch.bfloat16:
        return "bfloat16"
    if dtype == torch.float16:
        return "float16"
    raise ValueError("x, wkv and wgate must be bfloat16 or float16")


def build_meta(lengths, used, starts, cmp_ratio, coff, device, *, counts=None):
    """Build window routing followed by zero-only ranges for uncovered rows.

    Window rows are (current, previous, APE base, active, clear low half).
    Tail rows use the first and last columns for the start and row count.
    """
    if counts is None:
        counts = [length // cmp_ratio for length in lengths]
    groups = sum(counts)
    cur = torch.empty(groups, dtype=torch.int32, device=device)
    prev = torch.empty(groups, dtype=torch.int32, device=device)
    ape = torch.empty(groups, dtype=torch.int32, device=device)
    valid = torch.empty(groups, dtype=torch.int32, device=device)
    zero_rows = torch.empty(groups, dtype=torch.int32, device=device)
    tails = []
    base = 0
    offset = 0
    for length, n_used, start, n_groups in zip(lengths, used, starts, counts, strict=True):
        if n_groups:
            n_valid = n_used // cmp_ratio
            idx = torch.arange(n_groups, device=device, dtype=torch.int32)
            slot = slice(offset, offset + n_groups)
            is_valid = idx < n_valid
            cur[slot] = base + idx * cmp_ratio
            ape[slot] = start
            valid[slot] = is_valid.to(torch.int32)
            if coff == 2:
                prev_token = base + (idx - 1) * cmp_ratio
                prev[slot] = torch.where(is_valid & (idx > 0), prev_token, torch.full_like(prev_token, -1))
                zero_rows[slot] = ((idx == n_valid - 1) & is_valid).to(torch.int32)
            else:
                prev[slot] = -1
                zero_rows[slot] = 0
        for token in range(base + n_groups * cmp_ratio, base + length, cmp_ratio):
            tails.append((token, -1, 0, 0, min(cmp_ratio, base + length - token)))
        base += length
        offset += n_groups
    meta = torch.stack((cur, prev, ape, valid, zero_rows), dim=1)
    if tails:
        meta = torch.cat((meta, torch.tensor(tails, device="cpu", dtype=torch.int32).to(device=device)), dim=0)
    return meta


def packed_meta_ranges(lengths, used, starts, counts, cmp_ratio, groups):
    """Plan window and tail ranges using the already validated sequence lengths.

    Each range holds (first metadata row, first token, active groups,
    APE base, tail end). A negative tail end denotes a window range.
    """
    windows = []
    tails = []
    base = 0
    group_offset = 0
    tail_offset = groups
    for length, n_used, start, count in zip(lengths, used, starts, counts, strict=True):
        if count:
            windows.append((group_offset, base, n_used // cmp_ratio, start, -1))
        tail_begin = base + count * cmp_ratio
        end = base + length
        if tail_begin < end:
            tails.append((tail_offset, tail_begin, 0, 0, end))
            tail_offset += (end - tail_begin + cmp_ratio - 1) // cmp_ratio
        group_offset += count
        base = end
    return windows + tails, tail_offset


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
    joint_cube=False,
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
    ``cube_blocks`` defaults to the number of AICs on the input device.
    ``joint_cube`` enables experimental dX/dW co-scheduling for projection
    widths divisible by 256.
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
        and x.shape[1] % (DENSE_META_GROUP_TILE * cmp_ratio) == 0
        and seqused is None
        and start_pos is None
        and cu_seqlens is None
        and out_cu_seqlens is None
    )
    if use_dense_meta:
        flat = x[0]
    else:
        flat, cu, used, starts = normalize_layout(x, seqused, start_pos, cu_seqlens)
    flat = flat.contiguous()
    tokens, hidden = flat.shape
    compress_dim = wkv.shape[0]
    head_dim = compress_dim // coff
    if head_dim not in (128, 512) or compress_dim != coff * head_dim:
        raise ValueError("D must be 128 or 512 and wkv/wgate must be [coff * D, H]")
    if joint_cube and compress_dim % 256:
        raise ValueError("joint Cube work requires compress_dim divisible by 256")
    if hidden % 256 != 0 or hidden < 256:
        raise ValueError(f"H must be a positive multiple of 256, got {hidden}")
    if wkv.shape != (compress_dim, hidden) or wgate.shape != (compress_dim, hidden):
        raise ValueError("wkv and wgate must both be [coff * D, H]")
    if use_dense_meta:
        groups = tokens // cmp_ratio
    else:
        lengths = cu.diff().tolist()
        validate_segments(lengths, used, starts, cmp_ratio)
        counts = window_counts(lengths, used, cmp_ratio, out_cu_seqlens)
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
    if use_dense_meta:
        meta = torch.empty((groups, 5), dtype=torch.int32, device=device)
        fill_meta = _compile("fill_dense_meta", (groups,), lambda: compressor_fill_dense_meta(groups), [])
        fill_meta(meta)
    else:
        ranges, rows = packed_meta_ranges(lengths, used, starts, counts, cmp_ratio, groups)
        num_ranges = len(ranges)
        if num_ranges <= PACKED_META_MAX_RANGES:
            pad_ranges = (-num_ranges) % 8
            ranges += [(0, 0, 0, 0, 0)] * pad_ranges
            ranges_dev = torch.tensor(ranges, dtype=torch.int32, device="cpu").to(device=device)
            fill_packed = _compile(
                "fill_packed_meta",
                (num_ranges, rows, cmp_ratio, coff),
                lambda: compressor_fill_packed_meta(num_ranges, rows, cmp_ratio, coff),
                [1],
            )
            meta = fill_packed(ranges_dev)[:rows]
        else:
            meta = build_meta(lengths, used, starts, cmp_ratio, coff, device, counts=counts)

    meta_rows = meta.shape[0]
    scatter = _compile(
        "scatter",
        (groups, tokens, head_dim, cmp_ratio, coff, dtype, meta_rows, d_cmp_dtype),
        lambda: compressor_scatter(groups, tokens, head_dim, cmp_ratio, coff, dtype, meta_rows=meta_rows, d_cmp_dtype=d_cmp_dtype),
        [4, 5, 6],
    )
    reduce = _compile(
        "reduce",
        (cmp_ratio, compress_dim),
        lambda: compressor_reduce_ape(cmp_ratio, compress_dim),
        -1,
    )
    d_new_kv, d_new_score, partial = scatter(d_cmp, softmax, kv, meta)
    d_ape = reduce(partial)

    pad = (256 - tokens % 256) % 256
    gemm_tokens = tokens + pad
    d_kv = _pad_rows(d_new_kv, pad)
    d_score = _pad_rows(d_new_score, pad)
    gemm_key = (gemm_tokens, hidden, compress_dim, dtype, cube_blocks)
    # Limit this specialization to the dense C4 cases with measured padding overhead.
    use_x_tail = (
        pad != 0
        and joint_cube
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
        joint = _compile(
            "joint_cube_x_tail",
            (*gemm_key, tokens),
            lambda: compressor_joint_cube(*gemm_key, x_tokens=tokens),
            [5, 6, 7],
        )
        d_x, d_wkv, d_wgate = joint(d_kv, d_score, wkv, wgate, cube_x)
    elif joint_cube:
        joint = _compile("joint_cube", gemm_key, lambda: compressor_joint_cube(*gemm_key), [5, 6, 7])
        d_x, d_wkv, d_wgate = joint(d_kv, d_score, wkv, wgate, cube_x)
    else:
        dx = _compile("dx", gemm_key, lambda: compressor_dx(*gemm_key), -1)
        dw = _compile("dw", gemm_key, lambda: compressor_dw(*gemm_key), [3, 4])
        d_x = dx(d_kv, d_score, wkv, wgate)
        d_wkv, d_wgate = dw(d_kv, d_score, cube_x)
    d_x = d_x[:tokens]
    if x.ndim == 3:
        d_x = d_x.view(x.shape)
    return d_x, d_wkv, d_wgate, d_ape


def _make_inputs(batch, seq, hidden, head_dim, cmp_ratio, coff, dtype, device="cpu"):
    torch.manual_seed(0)
    x = torch.randn(batch, seq, hidden, device=device, dtype=dtype)
    compress_dim = coff * head_dim
    scale = hidden**-0.5
    wkv = torch.randn(compress_dim, hidden, device=device, dtype=dtype) * scale
    wgate = torch.randn(compress_dim, hidden, device=device, dtype=dtype) * scale
    ape = torch.randn(cmp_ratio, compress_dim, device=device, dtype=torch.float32) * 0.1
    return x, wkv, wgate, ape


def run_correctness(
    batch=1,
    seq=128,
    hidden=512,
    head_dim=128,
    cmp_ratio=4,
    coff=2,
    dtype=torch.bfloat16,
    seqused=None,
    start_pos=None,
    packed=False,
    *,
    lengths=None,
    compact=False,
    d_cmp_dtype=None,
    cube_blocks=None,
    joint_cube=False,
):
    if lengths is None:
        lengths = [seq] * batch
    else:
        batch, seq, packed = 1, sum(lengths), True
    x, wkv, wgate, ape = _make_inputs(batch, seq, hidden, head_dim, cmp_ratio, coff, dtype)
    cu = None
    if packed:
        x = x.reshape(batch * seq, hidden)
        cu = torch.tensor(list(accumulate(lengths, initial=0)), dtype=torch.int32)
    used = lengths if seqused is None else [int(value) for value in seqused]
    out_cu = None
    if compact:
        out_cu = torch.tensor(list(accumulate((n // cmp_ratio for n in used), initial=0)), dtype=torch.int32)
    metadata = dict(seqused=seqused, start_pos=start_pos, cu_seqlens=cu, out_cu_seqlens=out_cu)
    _, softmax, kv = compress_forward(x, wkv, wgate, ape, cmp_ratio, coff, **metadata)
    groups = softmax.shape[0]
    d_cmp = torch.randn(groups, head_dim, dtype=dtype if d_cmp_dtype is None else d_cmp_dtype)
    expected = backward_rounded(x, wkv, wgate, d_cmp, softmax, kv, cmp_ratio, coff, **metadata)
    npu_inputs = tuple(tensor.npu() for tensor in (x, wkv, wgate, d_cmp, softmax, kv))
    npu_metadata = {name: torch.as_tensor(value, dtype=torch.int32).npu() for name, value in metadata.items() if value is not None}
    options = dict(cmp_ratio=cmp_ratio, coff=coff, cube_blocks=cube_blocks, joint_cube=joint_cube)
    actual = compressor_bwd(*npu_inputs, **options, **npu_metadata)
    names = ("d_x", "d_wkv", "d_wgate", "d_ape")
    for name, got, ref in zip(names, actual, expected, strict=True):
        tol = 1e-3 if name == "d_ape" else 2e-2
        torch.testing.assert_close(got.cpu().float(), ref.float(), rtol=tol, atol=tol)
    offset = 0
    for length, n_used in zip(lengths, used, strict=True):
        covered = n_used // cmp_ratio * cmp_ratio
        if covered < length:
            tail = actual[0].view(-1, hidden)[offset + covered : offset + length]
            torch.testing.assert_close(tail, torch.zeros_like(tail), rtol=0, atol=0)
        offset += length
    replay = compressor_bwd(*npu_inputs, **options, **npu_metadata)
    for first, second in zip(actual, replay, strict=True):
        torch.testing.assert_close(first, second, rtol=0, atol=0)
    print(f"compressor_bwd ({dtype}, d_cmp={d_cmp.dtype}, coff={coff}, ratio={cmp_ratio}, D={head_dim}, S={seq}): correctness passed")


def run_regression_perf(batch=1, seq=8192, hidden=4096, head_dim=512, cmp_ratio=4, coff=2, *, cube_blocks=None, joint_cube=False):
    dtype = torch.bfloat16
    x, wkv, wgate, _ape = _make_inputs(batch, seq, hidden, head_dim, cmp_ratio, coff, dtype, device="npu")
    cube_blocks = _resolve_cube_blocks(x.device, cube_blocks)
    groups = batch * seq // cmp_ratio
    window = coff * cmp_ratio
    softmax = torch.softmax(torch.randn(groups, window, head_dim, device="npu"), dim=1)
    kv = torch.randn(groups, window, head_dim, device="npu")
    d_cmp = torch.randn(groups, head_dim, device="npu", dtype=dtype)

    def launch():
        return compressor_bwd(
            x, wkv, wgate, d_cmp, softmax, kv, cmp_ratio=cmp_ratio, coff=coff, cube_blocks=cube_blocks, joint_cube=joint_cube
        )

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
        f"cube_blocks={cube_blocks}, joint_cube={joint_cube}): "
        f"{latency * 1000:.2f} us | {tflops:.1f} TFLOPS"
    )
    return latency


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", action=argparse.BooleanOptionalAction, default=True, help="benchmark after correctness checks")
    parser.add_argument("--cube-blocks", type=int, help="override the detected AIC count for comparison runs")
    parser.add_argument("--joint-cube", action="store_true", help="enable experimental joint dX and dW scheduling")
    args = parser.parse_args()
    cube_options = {"cube_blocks": args.cube_blocks, "joint_cube": args.joint_cube}
    run_correctness(**cube_options)
    run_correctness(seq=256, head_dim=512, coff=1, cmp_ratio=128, **cube_options)
    run_correctness(batch=2, seq=128, dtype=torch.float16, seqused=[64, 128], start_pos=[1, 0], packed=True, **cube_options)
    if args.bench:
        run_regression_perf(**cube_options)
