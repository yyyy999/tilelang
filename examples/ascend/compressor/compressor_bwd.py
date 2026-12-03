"""JIT compilation for the Compressor backward device stages."""

from functools import cache

import tilelang

if __package__:
    from . import kernel
else:
    import kernel


_STAGES = {
    "fill_dense_meta": (kernel.compressor_fill_dense_meta, ()),
    "fill_packed_meta": (kernel.compressor_fill_packed_meta, (1,)),
    "scatter": (kernel.compressor_scatter, (4, 5, 6)),
    "reduce_ape": (kernel.compressor_reduce_ape, -1),
    "joint_cube": (kernel.compressor_joint_cube, (5, 6, 7)),
}


@cache
def compile_compressor_bwd(stage, *shape, **specialization):
    """Compile one device stage with its output indices and shape specialization."""
    define, outputs = _STAGES[stage]
    out_idx = list(outputs) if isinstance(outputs, tuple) else outputs
    return tilelang.compile(define(*shape, **specialization), out_idx=out_idx, target="ascend")
