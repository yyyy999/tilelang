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
    """Reference for valid packed Compressor inputs with BF16 weights.

    Projection and pooling use FP32. The optional BF16 projection round trip
    happens before APE. Compressed outputs contain exactly the valid rows.
    """
    if (cmp_ratio, coff) != (2, 2):
        raise ValueError("expected ratio-2 overlap (cmp_ratio=2, coff=2)")
    if seqused is not None:
        raise NotImplementedError("seqused is a decode parameter")
    if any(weight is not None and weight.dtype != torch.bfloat16 for weight in (x, wkv, wgate, norm_weight)):
        raise ValueError("x and weights must be BF16")
    mode = RING if state_block_table.ndim == 1 else PAGED
    if cache_mode not in (None, mode):
        raise ValueError("cache_mode does not match state_block_table rank")

    width = wkv.shape[0]
    dim = width // coff
    cu = cu_seqlens.long()
    lengths = cu.diff()
    past = torch.zeros_like(lengths) if start_pos is None else start_pos.long()
    end = past + lengths
    freqs = None
    if rope:
        if norm_weight is None or not 0 < rope_head_dim <= dim or rope_head_dim % 2:
            raise ValueError("rope requires norm_weight and a valid positive even rope_head_dim")
        if freqs_cis is None or not freqs_cis.is_complex() or freqs_cis.shape[1:] != (rope_head_dim // 2,):
            raise ValueError("freqs_cis must be complex [positions, rope_head_dim/2]")
        if (end[lengths != 0] > len(freqs_cis)).any():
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
            history = state_cache.new_zeros((start - history_start, 2 * width))
            history[:, width:] = -torch.inf
            for pos in range(max(0, history_start), start):
                block, row = locate(state_block_table, mode, block_size, seq, pos)
                if mode == RING or block != 0:
                    history[pos - history_start] = state_cache[block, row]
            history_kv, history_scores = history.split(width, dim=-1)
            kv_groups = torch.cat((history_kv, kv[lo:hi])).unfold(0, cmp_ratio, cmp_ratio).transpose(1, 2)
            score_groups = torch.cat((history_scores, scores[lo:hi])).unfold(0, cmp_ratio, cmp_ratio).transpose(1, 2)
            window_kv = torch.cat((kv_groups[:count, :, :dim], kv_groups[1 : count + 1, :, dim:]), dim=1)
            window_scores = torch.cat((score_groups[:count, :, :dim], score_groups[1 : count + 1, :, dim:]), dim=1)
            pooled[first:last] = (window_kv * window_scores.softmax(dim=1)).sum(dim=1)
            pooled_positions[first:last] = first_group + torch.arange(count, device=x.device) * cmp_ratio

        new_positions = positions[lo:hi]
        if mode == RING:
            # Only the last writer of each ring row is kept.
            tokens = slice(max(lo, hi - block_size), hi)
            blocks = int(state_block_table[seq])
            rows = positions[tokens] % block_size
        else:
            blocks = state_block_table[seq, new_positions // block_size].long()
            mapped = blocks != 0
            tokens = torch.arange(lo, hi, device=x.device)[mapped]
            blocks, rows = blocks[mapped], new_positions[mapped] % block_size
        state_out[blocks, rows, :width] = kv[tokens]
        state_out[blocks, rows, width:] = scores[tokens]

    outputs = dict(cmp_kv=pooled, out_cu_seqlens=out_cu.int(), state_cache_out=state_out, start_pos_out=end.int())
    if norm_weight is not None:
        weight = norm_weight.float()
        outputs["cmp_normed_kv"] = _rms_norm_rope(pooled, weight, norm_eps, pooled_positions, freqs)
        outputs["raw_kv"] = _rms_norm_rope(kv[:, dim:], weight, norm_eps, positions, freqs)
    if return_intermediates:
        outputs.update(kv_projection_fp32=projected_kv, gate_projection_fp32=projected_gate, kv_for_pool=kv, score_for_pool=scores)
    return outputs
