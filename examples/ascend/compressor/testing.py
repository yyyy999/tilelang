"""Shared input generation for Compressor backward."""

from __future__ import annotations

import torch


def make_inputs(batch, seq, hidden, head_dim, cmp_ratio, coff, dtype, device="cpu"):
    torch.manual_seed(0)
    x = torch.randn(batch, seq, hidden, device=device, dtype=dtype)
    compress_dim = coff * head_dim
    scale = hidden**-0.5
    wkv = torch.randn(compress_dim, hidden, device=device, dtype=dtype) * scale
    wgate = torch.randn(compress_dim, hidden, device=device, dtype=dtype) * scale
    ape = torch.randn(cmp_ratio, compress_dim, device=device, dtype=torch.float32) * 0.1
    return x, wkv, wgate, ape
