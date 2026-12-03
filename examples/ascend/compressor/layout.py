"""Shared sequence layout and routing metadata for Compressor backward."""

from __future__ import annotations

import torch


def _as_int_list(value, batch, name):
    """Accept a length-``batch`` tensor or Python sequence of segment integers."""
    if torch.is_tensor(value):
        tensor = value.to(device="cpu", dtype=torch.int32).reshape(-1)
    else:
        tensor = torch.tensor(list(value), device="cpu", dtype=torch.int32)
    if tensor.numel() != batch:
        raise ValueError(f"{name} must have {batch} elements")
    return [int(v) for v in tensor.tolist()]


def normalize_layout(x, seqused=None, start_pos=None, cu_seqlens=None):
    """Return flat ``[T, H]`` tokens and CPU metadata for launch preparation."""
    if x.ndim == 3:
        if cu_seqlens is not None:
            raise ValueError("cu_seqlens is only used with packed [T, H] input")
        batch, seq, _ = x.shape
        flat = x.reshape(batch * seq, x.shape[-1])
        cu = torch.arange(batch + 1, device="cpu", dtype=torch.int32) * seq
    elif x.ndim == 2:
        if cu_seqlens is None:
            raise ValueError("packed [T, H] input requires cu_seqlens")
        flat = x
        if cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2:
            raise ValueError("cu_seqlens must be a one-dimensional tensor with at least two entries")
        cu = cu_seqlens.to(device="cpu", dtype=torch.int32)
        batch = cu.numel() - 1
    else:
        raise ValueError(f"x must be [B, S, H] or [T, H], got ndim={x.ndim}")

    if int(cu[0]) != 0 or int(cu[-1]) != flat.shape[0]:
        raise ValueError("cu_seqlens must start at 0 and end at T")
    lengths = cu.diff().tolist()
    used = lengths if seqused is None else _as_int_list(seqused, batch, "seqused")
    starts = [0] * batch if start_pos is None else _as_int_list(start_pos, batch, "start_pos")
    return flat, cu, used, starts


def validate_segments(lengths, used, starts, cmp_ratio):
    if cmp_ratio < 2 or cmp_ratio > 128:
        raise ValueError(f"cmp_ratio must be in [2, 128], got {cmp_ratio}")
    for length, n_used, start in zip(lengths, used, starts, strict=True):
        if length <= 0:
            raise ValueError("each segment must have positive length")
        if n_used < 0 or n_used > length:
            raise ValueError(f"seqused {n_used} is outside segment length {length}")
        if start < 0:
            raise ValueError("start_pos must be non-negative")


def window_counts(lengths, used, cmp_ratio, out_cu_seqlens):
    """Use physical per-sequence capacity by default, or compact active windows."""
    if out_cu_seqlens is None:
        return [length // cmp_ratio for length in lengths]
    if out_cu_seqlens.ndim != 1 or out_cu_seqlens.dtype != torch.int32:
        raise ValueError("out_cu_seqlens must be a one-dimensional int32 tensor")
    counts = [n_used // cmp_ratio for n_used in used]
    offsets = out_cu_seqlens.tolist()
    if (
        len(offsets) != len(counts) + 1
        or offsets[0] != 0
        or any(end - begin != count for begin, end, count in zip(offsets[:-1], offsets[1:], counts, strict=True))
    ):
        raise ValueError("out_cu_seqlens must delimit each sequence's complete active windows")
    return counts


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
