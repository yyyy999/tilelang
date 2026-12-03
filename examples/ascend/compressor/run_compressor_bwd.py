"""Correctness checks and the regression benchmark for Compressor backward."""

from __future__ import annotations

import argparse

import torch

from examples.ascend.compressor.compressor_bwd import compressor_bwd, resolve_cube_blocks
from examples.ascend.compressor.testing import make_inputs, run_correctness


def run_regression_perf(batch=1, seq=8192, hidden=4096, head_dim=512, cmp_ratio=4, coff=2, *, cube_blocks=None):
    from tilelang.profiler import do_bench

    dtype = torch.bfloat16
    x, wkv, wgate, _ape = make_inputs(batch, seq, hidden, head_dim, cmp_ratio, coff, dtype, device="npu")
    cube_blocks = resolve_cube_blocks(x.device, cube_blocks)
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

    options = {"cube_blocks": args.cube_blocks}
    run_correctness(**options)
    run_correctness(seq=256, head_dim=512, coff=1, cmp_ratio=128, **options)
    run_correctness(batch=2, seq=128, dtype=torch.float16, seqused=[64, 128], start_pos=[1, 0], packed=True, **options)
    if args.bench:
        run_regression_perf(**options)


if __name__ == "__main__":
    main()
