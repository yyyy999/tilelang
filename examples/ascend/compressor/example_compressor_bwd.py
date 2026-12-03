"""Run correctness checks and a single-shape benchmark for Compressor backward."""

from __future__ import annotations

import argparse

import torch

from tilelang.profiler import do_bench

if __package__:
    from .compressor_bwd import _resolve_cube_blocks, compressor_bwd
    from .compressor_test_utils import make_inputs as _make_inputs
    from .compressor_test_utils import run_correctness
    from .layout import build_meta as build_meta
else:
    from compressor_bwd import _resolve_cube_blocks, compressor_bwd
    from compressor_test_utils import make_inputs as _make_inputs
    from compressor_test_utils import run_correctness
    from layout import build_meta as build_meta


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
