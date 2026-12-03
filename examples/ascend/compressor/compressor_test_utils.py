"""Input generation and four-gradient checks for Compressor examples."""

from __future__ import annotations

from itertools import accumulate

import torch

if __package__:
    from .compressor_bwd import compressor_bwd
    from .reference import backward_rounded, compress_forward
else:
    from compressor_bwd import compressor_bwd
    from reference import backward_rounded, compress_forward


def make_inputs(batch, seq, hidden, head_dim, cmp_ratio, coff, dtype, device="cpu"):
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
    x, wkv, wgate, ape = make_inputs(batch, seq, hidden, head_dim, cmp_ratio, coff, dtype)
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
