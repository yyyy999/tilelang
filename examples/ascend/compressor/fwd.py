"""Prepared Compressor forward interface for Ascend 950.

The argument list follows the ops-transformer Compressor forward contract.
grad_enabled and the backward outputs softmax_score and kv are omitted.
Sequence tensors use TND layout. x is TD, shaped [T, D]. seqused is accepted
on that layout and is not executed yet.
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import torch
import tilelang

from examples.ascend.compressor.kernel import Config, programs

INPUT_NAMES = (
    "x",
    "wkv",
    "wgate",
    "state_cache",
    "ape",
    "state_block_table",
    "cu_seqlens",
    "seqused",
    "start_pos",
)
OUTPUT_NAMES = ("cmp_kv", "out_cu_seqlens", "state_cache_out", "start_pos_out")


@lru_cache(maxsize=64)
def compile_compressor(config):
    """Cache shape-specialized programs, never runtime tensor contents."""
    target = tilelang.tvm.target.Target({"kind": "ascend", "arch": "dav-3510"})
    with target:
        return {name: tilelang.compile(program, target=target) for name, program in programs(config).items()}


@dataclass
class PreparedCompressor:
    config: Config
    outputs: dict[str, torch.Tensor]
    kernels: dict
    scratch_bytes: int
    _run: Callable[[], None]

    def __call__(self):
        self._run()
        return self.outputs


def _expect(name, value, shape, dtype, device):
    if (
        value is None
        or tuple(value.shape) != tuple(shape)
        or value.dtype != dtype
        or value.device != device
        or not value.is_contiguous()
    ):
        raise ValueError(f"{name}: expected contiguous {tuple(shape)} {dtype} on {device}")


def prepare_compressor(
    x,
    wkv,
    wgate,
    state_cache,
    ape,
    state_block_table,
    cu_seqlens,
    seqused,
    start_pos,
    *,
    cmp_ratio,
    coff,
    cache_mode=None,
    state_cache_stride_dim0=0,
    norm_weight=None,
    norm_eps=1e-6,
    rope=False,
    rope_head_dim=0,
    freqs_cis=None,
    outputs=None,
):
    """Compile and allocate once for repeated independent calls on the same buffers.

    TND layout only: ``x`` is TD, shaped ``[T, D]``, and ``cu_seqlens`` splits
    the packed tokens. ``D`` is the hidden size. ``seqused`` trims each packed
    segment for decode and is refused until that kernel exists. ``start_pos``
    is int32 and defaults to zeros. ``ape`` defaults to zeros, which skips the
    positional add. ``state_cache`` stays read-only; the updated cache is
    ``state_cache_out``. ``cmp_kv`` is the FP32 pooled result, also TD.
    ``norm_weight`` adds a BF16 RMSNorm kernel. It writes pooled
    ``cmp_normed_kv`` and ``raw_kv`` from the high half of the projection.
    ``rope`` defaults off.
    """
    if x.ndim != 2:
        raise ValueError("x must have shape [T, D]")
    if cu_seqlens is None or cu_seqlens.ndim != 1:
        raise ValueError("x [T, D] requires cu_seqlens [B+1]")
    batch = cu_seqlens.shape[0] - 1
    if coff not in (1, 2):
        raise ValueError("coff must be 1 or 2")
    if wkv.ndim != 2 or wkv.shape[0] % coff != 0:
        raise ValueError("wkv must have shape [coff*head_dim, D]")
    head_dim = wkv.shape[0] // coff
    if start_pos is None:
        start_pos = torch.zeros(batch, dtype=torch.int32, device=x.device)
    if ape is None:
        ape = torch.zeros(cmp_ratio, coff * head_dim, dtype=torch.float32, device=x.device)
    if seqused is not None:
        _expect("seqused", seqused, (batch,), torch.int32, x.device)
        raise NotImplementedError("seqused is a decode parameter and is not implemented yet")
    if state_block_table.ndim == 1:
        inferred = 2
    elif state_block_table.ndim == 2:
        inferred = 1
    else:
        raise ValueError("state_block_table must have shape [B] or [B, pages]")
    if cache_mode is None:
        cache_mode = inferred
    elif cache_mode != inferred:
        raise ValueError("cache_mode does not match state_block_table rank")
    if state_cache.ndim != 3:
        raise ValueError("state_cache must have shape [blocks, block_size, 2*coff*head_dim]")
    if state_cache_stride_dim0 != 0 and state_cache_stride_dim0 != state_cache.stride(0):
        raise ValueError("state_cache_stride_dim0 must be 0 or the contiguous dim-0 stride")
    if rope and norm_weight is None:
        raise ValueError("rope requires norm_weight")
    freq_len = 0
    cos = sin = None
    if rope:
        if rope_head_dim <= 0 or rope_head_dim > head_dim or rope_head_dim % 2:
            raise ValueError("rope_head_dim must be a positive even size within head_dim")
        if freqs_cis is None or not freqs_cis.is_complex() or freqs_cis.ndim != 2 or freqs_cis.shape[1] != rope_head_dim // 2:
            raise ValueError("freqs_cis must be complex [positions, rope_head_dim/2]")
        freq_len = int(freqs_cis.shape[0])
        cos = freqs_cis.real.to(dtype=torch.float32).contiguous()
        sin = freqs_cis.imag.to(dtype=torch.float32).contiguous()
    elif rope_head_dim or freqs_cis is not None:
        raise ValueError("rope_head_dim and freqs_cis require rope")
    block_size = int(state_cache.shape[1])
    blocks = int(state_cache.shape[0])
    pages = 1 if cache_mode == 2 else int(state_block_table.shape[1])
    cfg = Config(
        x.shape[0],
        batch,
        x.shape[1],
        head_dim,
        cmp_ratio,
        coff,
        cache_mode,
        block_size,
        blocks,
        pages,
        norm_weight is not None,
        rope,
        rope_head_dim,
        freq_len,
    )
    if x.device.type not in ("npu", "privateuseone"):
        raise ValueError("Compressor requires an Ascend NPU")
    state_shape = (cfg.blocks, cfg.block_size, 2 * cfg.width)
    table_shape = (cfg.sequences,) if cache_mode == 2 else (cfg.sequences, cfg.pages)
    checked = {
        "x": (x, (cfg.tokens, cfg.hidden), torch.bfloat16),
        "wkv": (wkv, (cfg.width, cfg.hidden), torch.bfloat16),
        "wgate": (wgate, (cfg.width, cfg.hidden), torch.bfloat16),
        "state_cache": (state_cache, state_shape, torch.float32),
        "ape": (ape, (cfg.ratio, cfg.width), torch.float32),
        "state_block_table": (state_block_table, table_shape, torch.int32),
        "cu_seqlens": (cu_seqlens, (cfg.sequences + 1,), torch.int32),
        "start_pos": (start_pos, (cfg.sequences,), torch.int32),
    }
    if cfg.norm:
        checked["norm_weight"] = (norm_weight, (head_dim,), torch.float32)
    if cfg.rope:
        checked["freqs_cis"] = (cos, (freq_len, rope_head_dim // 2), torch.float32)
    for name, (value, shape, dtype) in checked.items():
        _expect(name, value, shape, dtype, x.device)
    out_names = OUTPUT_NAMES + (("cmp_normed_kv", "raw_kv") if cfg.norm else ())
    out_shapes = ((cfg.capacity, head_dim), (cfg.sequences + 1,), state_shape, (cfg.sequences,))
    out_dtypes = (torch.float32, torch.int32, torch.float32, torch.int32)
    if cfg.norm:
        out_shapes = out_shapes + ((cfg.capacity, head_dim), (cfg.tokens, head_dim))
        out_dtypes = out_dtypes + (torch.bfloat16, torch.bfloat16)
    if outputs is None:
        outputs = {
            name: torch.empty(shape, dtype=dtype, device=x.device) for name, shape, dtype in zip(out_names, out_shapes, out_dtypes)
        }
    elif set(outputs) != set(out_names):
        raise ValueError(f"outputs must contain exactly {out_names}")
    for name, shape, dtype in zip(out_names, out_shapes, out_dtypes):
        _expect(name, outputs[name], shape, dtype, x.device)
    inputs = (x, wkv, wgate, state_cache, ape, state_block_table, cu_seqlens, start_pos)
    if cfg.norm:
        inputs = inputs + (norm_weight,)
    if cfg.rope:
        inputs = inputs + (cos, sin)
    input_storage = {value.untyped_storage().data_ptr() for value in inputs}
    output_storage = [outputs[name].untyped_storage().data_ptr() for name in out_names]
    if len(set(output_storage)) != len(output_storage) or input_storage.intersection(output_storage):
        raise ValueError("output buffers must not alias inputs or each other")
    kernels = compile_compressor(cfg)
    pk, ps = [torch.empty((cfg.splits, cfg.tokens, cfg.width), dtype=torch.float32, device=x.device) for _ in range(2)]
    direct = cfg.splits == 1
    qk, qs = (
        [pk.view(cfg.tokens, cfg.width), ps.view(cfg.tokens, cfg.width)]
        if direct
        else [torch.empty((cfg.tokens, cfg.width), dtype=torch.float32, device=x.device) for _ in range(2)]
    )
    cmp_kv, outcu, state_out, pout = (outputs[name] for name in OUTPUT_NAMES)

    def run():
        kernels["projection"](x, wkv, wgate, pk, ps)
        if direct:
            kernels["reduce_state"](
                pk,
                ps,
                ape,
                cu_seqlens,
                start_pos,
                state_cache,
                state_block_table,
                state_out,
                outcu,
                pout,
            )
            kernels["pool"](qk, qs, ape, cu_seqlens, start_pos, state_cache, state_block_table, outcu, cmp_kv)
        else:
            kernels["reduce_state"](
                pk,
                ps,
                ape,
                cu_seqlens,
                start_pos,
                state_cache,
                state_block_table,
                qk,
                qs,
                state_out,
                outcu,
                pout,
            )
            kernels["pool"](qk, qs, cu_seqlens, start_pos, state_cache, state_block_table, outcu, cmp_kv)
        if cfg.norm:
            if cfg.rope:
                kernels["post"](
                    qk,
                    cmp_kv,
                    norm_weight,
                    cu_seqlens,
                    outcu,
                    start_pos,
                    cos,
                    sin,
                    outputs["raw_kv"],
                    outputs["cmp_normed_kv"],
                    norm_eps,
                )
            else:
                kernels["post"](qk, cmp_kv, norm_weight, outcu, outputs["raw_kv"], outputs["cmp_normed_kv"], norm_eps)

    scratch = (pk, ps) if direct else (pk, ps, qk, qs)
    return PreparedCompressor(cfg, outputs, kernels, sum(value.numel() * value.element_size() for value in scratch), run)

