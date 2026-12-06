"""PyTorch reference for packed ratio-2 overlap Compressor forward."""

import torch
from torch.nn.functional import linear

from examples.ascend.compressor.cache import PAGED, RING, locate


def _rms_norm_rope(values, weight, eps, positions, freqs):
    values = values.to(torch.bfloat16).float()
    inv_rms = torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + eps)
    normalized = (values * inv_rms * weight).to(torch.bfloat16)
    if freqs is not None:
        pairs = freqs.shape[1]
        tail_dim = 2 * pairs
        tail = normalized[:, -tail_dim:].float().reshape(values.shape[0], pairs, 2)
        rotated = torch.view_as_complex(tail.contiguous()) * freqs[positions]
        normalized[:, -tail_dim:] = torch.view_as_real(rotated).flatten(1).to(torch.bfloat16)
    return normalized


@torch.no_grad()
def torch_compressor(
    x,
    wkv,
    wgate,
    state_cache,
    ape,
    state_block_table,
    cu_seqlens,
    seqused=None,
    start_pos=None,
    *,
    cmp_ratio=2,
    coff=2,
    cache_mode=None,
    norm_weight=None,
    norm_eps=1e-6,
    rope=False,
    rope_head_dim=0,
    freqs_cis=None,
    round_projection_to_bf16=False,
    return_intermediates=False,
):
    """Compute the packed forward result from BF16 activations and weights.

    Both projections use FP32 inputs and FP32 output. Pass
    `round_projection_to_bf16=True` to apply a BF16 round trip to each
    completed projection before adding APE or pooling. RMSNorm and RoPE
    retain the Compressor's BF16 input and output boundaries.

    `cmp_kv` and `cmp_normed_kv` contain exactly the valid packed rows.
    All input tensors are on the same device. The CPU is suitable for
    precision comparisons without accelerator matmul precision settings.
    """
    if (cmp_ratio, coff) != (2, 2):
        raise ValueError("expected ratio-2 overlap (cmp_ratio=2, coff=2)")
    if seqused is not None:
        raise NotImplementedError("seqused is a decode parameter")
    if x.ndim != 2 or wkv.ndim != 2 or wkv.shape[1] != x.shape[1] or wkv.shape != wgate.shape:
        raise ValueError("expected x [T, H] and wkv and wgate [2*head_dim, H]")
    width = wkv.shape[0]
    dim = width // coff
    if dim == 0 or width % coff:
        raise ValueError("projection width must be twice a positive head_dim")
    if any(tensor.dtype != torch.bfloat16 for tensor in (x, wkv, wgate)):
        raise ValueError("x, wkv, and wgate must be BF16")
    if norm_weight is not None and (norm_weight.shape != (dim,) or norm_weight.dtype != torch.bfloat16):
        raise ValueError("norm_weight must be BF16 [head_dim]")
    if ape is not None and (ape.shape != (cmp_ratio, width) or ape.dtype not in (torch.float32, torch.bfloat16)):
        raise ValueError("ape must be FP32 or BF16 [cmp_ratio, 2*head_dim]")
    if state_cache.ndim != 3 or state_cache.shape[-1] != 2 * width or state_cache.dtype != torch.float32:
        raise ValueError("state_cache must be FP32 [blocks, block_size, 4*head_dim]")
    if state_cache.shape[0] == 0 or state_cache.shape[1] == 0:
        raise ValueError("state_cache must have positive block count and block size")
    if state_block_table.ndim not in (1, 2):
        raise ValueError("state_block_table must have shape [B] or [B, pages]")
    inferred_mode = RING if state_block_table.ndim == 1 else PAGED
    if cache_mode is not None and cache_mode != inferred_mode:
        raise ValueError("cache_mode does not match state_block_table rank")
    cache_mode = inferred_mode
    batch = state_block_table.shape[0]
    if cu_seqlens.shape != (batch + 1,) or cu_seqlens.dtype != torch.int32 or state_block_table.dtype != torch.int32:
        raise ValueError("cu_seqlens and state_block_table must have the matching batch shape and int32 dtype")
    if start_pos is None:
        start_pos = torch.zeros(batch, device=x.device, dtype=torch.int32)
    if start_pos.shape != (batch,) or start_pos.dtype != torch.int32:
        raise ValueError("start_pos must be int32 [B]")
    tensors = (wkv, wgate, state_cache, ape, state_block_table, cu_seqlens, start_pos, norm_weight, freqs_cis)
    if any(tensor is not None and tensor.device != x.device for tensor in tensors):
        raise ValueError("all tensors must be on the same device")
    cu = cu_seqlens.to(torch.int64)
    past = start_pos.to(torch.int64)
    lengths = cu.diff()
    if int(cu[0]) != 0 or int(cu[-1]) != len(x) or (lengths < 0).any() or (past < 0).any():
        raise ValueError("invalid cu_seqlens or start_pos")
    end = past + lengths
    if (end > torch.iinfo(torch.int32).max).any():
        raise ValueError("updated positions must fit int32")

    freqs = None
    if rope:
        if norm_weight is None or not 0 < rope_head_dim <= dim or rope_head_dim % 2:
            raise ValueError("rope requires norm_weight and a valid positive even rope_head_dim")
        if freqs_cis is None or not freqs_cis.is_complex() or freqs_cis.ndim != 2 or freqs_cis.shape[1] != rope_head_dim // 2:
            raise ValueError("freqs_cis must be complex [positions, rope_head_dim/2]")
        if (end[lengths != 0] > freqs_cis.shape[0]).any():
            raise ValueError("freqs_cis does not cover all requested RoPE positions")
        freqs = freqs_cis.to(torch.complex64)
    elif rope_head_dim or freqs_cis is not None:
        raise ValueError("rope_head_dim and freqs_cis require rope")

    positions = torch.arange(len(x), device=x.device) + torch.repeat_interleave(past - cu[:-1], lengths, output_size=len(x))
    with torch.autocast(device_type=x.device.type, enabled=False):
        fp32_x = x.float()
        projected_kv = linear(fp32_x, wkv.float())
        projected_gate = linear(fp32_x, wgate.float())
    if round_projection_to_bf16:
        kv = projected_kv.to(torch.bfloat16).float()
        gate = projected_gate.to(torch.bfloat16).float()
    else:
        kv, gate = projected_kv, projected_gate
    scores = gate if ape is None else gate + ape.float()[positions % cmp_ratio]

    counts = end // cmp_ratio - past // cmp_ratio
    out_cu = torch.cat((cu.new_zeros(1), counts.cumsum(0)))
    pooled = kv.new_empty((int(out_cu[-1]), dim))
    pooled_positions = positions.new_empty(pooled.shape[0])
    state_out = state_cache.clone()
    block_size = state_cache.shape[1]
    for seq, (lo, hi, start, first, last) in enumerate(
        zip(cu[:-1].tolist(), cu[1:].tolist(), past.tolist(), out_cu[:-1].tolist(), out_cu[1:].tolist())
    ):
        count = last - first
        if count:
            first_group = (start // cmp_ratio) * cmp_ratio
            history_start = first_group - cmp_ratio
            history_size = start - history_start
            history_kv = kv.new_zeros((history_size, width))
            history_scores = scores.new_full((history_size, width), -torch.inf)
            for pos in range(max(0, history_start), start):
                block, row = locate(state_block_table, cache_mode, block_size, seq, pos)
                if cache_mode == RING or block != 0:
                    history_kv[pos - history_start], history_scores[pos - history_start] = state_cache[block, row].split(width)
            kv_groups = torch.cat((history_kv, kv[lo:hi])).unfold(0, cmp_ratio, cmp_ratio).transpose(1, 2)
            score_groups = torch.cat((history_scores, scores[lo:hi])).unfold(0, cmp_ratio, cmp_ratio).transpose(1, 2)
            window_kv = torch.cat((kv_groups[:count, :, :dim], kv_groups[1 : count + 1, :, dim:]), dim=1)
            window_scores = torch.cat((score_groups[:count, :, :dim], score_groups[1 : count + 1, :, dim:]), dim=1)
            pooled[first:last] = (window_kv * window_scores.softmax(dim=1)).sum(dim=1)
            pooled_positions[first:last] = first_group + torch.arange(count, device=x.device) * cmp_ratio

        new_positions = positions[lo:hi]
        if cache_mode == RING:
            # Ring writes use unique rows, including when a chunk wraps more than once.
            first_write = max(lo, hi - block_size)
            rows = positions[first_write:hi] % block_size
            block = int(state_block_table[seq])
            state_out[block, rows, :width] = kv[first_write:hi]
            state_out[block, rows, width:] = scores[first_write:hi]
        else:
            blocks = state_block_table[seq, new_positions // block_size].long()
            mapped = blocks != 0
            rows = new_positions[mapped] % block_size
            state_out[blocks[mapped], rows, :width] = kv[lo:hi][mapped]
            state_out[blocks[mapped], rows, width:] = scores[lo:hi][mapped]

    outputs = dict(cmp_kv=pooled, out_cu_seqlens=out_cu.int(), state_cache_out=state_out, start_pos_out=end.int())
    if norm_weight is not None:
        weight = norm_weight.float()
        outputs["cmp_normed_kv"] = _rms_norm_rope(pooled, weight, norm_eps, pooled_positions, freqs)
        outputs["raw_kv"] = _rms_norm_rope(kv[:, dim:], weight, norm_eps, positions, freqs)
    if return_intermediates:
        outputs.update(kv_projection_fp32=projected_kv, gate_projection_fp32=projected_gate, kv_for_pool=kv, score_for_pool=scores)
    return outputs
