"""Launch Hy4 BF16 sparse MLA once per shape for `msprof op` profiling.

Compile and H2D happen before the measured kernel call. Pass one shape per
process; do not use tilelang.profiler.do_bench.

After msprof, fill the table locally with --latency-us or --fill (no NPU needed):

  python -m examples.ascend.hy4_mla.bench_msprof --shape-idx 4 --latency-us 1234.5 --aic 28
  python -m examples.ascend.hy4_mla.bench_msprof --fill results.txt --aic 28
"""

import argparse
import json
from pathlib import Path

# (nq, nk, topk).
# 0-7: fixed TopK=2048, sweep nq/nk (parallelism + gather).
# 8-10: fixed nq=2048, nk=131072, sweep TopK.
SHAPES = [
    # S1-S8
    (128, 8192, 2048),
    (512, 32768, 2048),
    (1024, 32768, 2048),
    (2048, 65536, 2048),
    (4096, 131072, 2048),
    (8192, 131072, 2048),
    (16384, 131072, 2048),
    (32768, 131072, 2048),
    # TopK sweep
    (2048, 131072, 512),
    (2048, 131072, 1024),
    (2048, 131072, 2048),
]

HEADS = 64
QK_K = 576
PV_K = 512
FLOPS_PER_SLOT_HEAD = 2 * QK_K + 2 * PV_K  # 2176
# Ascend 950PR Cube BF16 only (no Vector). 28 AIC = 87.5% of 32 AIC.
CUBE_BF16_TFLOPS = {32: 432.0, 28: 378.0}


def gemm_flops(nq, topk):
    """Padded Cube FLOPs: every allocated TopK slot is still GEMMed."""
    return nq * topk * HEADS * FLOPS_PER_SLOT_HEAD


def cube_bf16_tflops(aic, peak_tflops=None):
    if peak_tflops is not None:
        return float(peak_tflops)
    if aic in CUBE_BF16_TFLOPS:
        return CUBE_BF16_TFLOPS[aic]
    return CUBE_BF16_TFLOPS[32] * (aic / 32.0)


def metrics(nq, nk, topk, latency_us, *, aic, peak_tflops=None):
    flops = gemm_flops(nq, topk)
    seconds = latency_us * 1e-6
    peak = cube_bf16_tflops(aic, peak_tflops)
    tflops = flops / seconds / 1e12
    mfu = tflops / peak
    return {
        "nq": nq,
        "nk": nk,
        "topk": topk,
        "latency_us": latency_us,
        "flops": flops,
        "tflops": tflops,
        "peak_tflops": peak,
        "mfu": mfu,
        "mfu_pct": 100.0 * mfu,
        "aic": aic,
    }


def make_perf_inputs(nq, nk, topk, *, scale=1 / 16, seed=0):
    """Dense, full-length inputs so measured FLOPs match gemm_flops(nq, topk)."""
    import torch

    generator = torch.Generator(device="cpu").manual_seed(seed)
    q = (torch.randn((nq, 64, 576), generator=generator) * 0.3).to(torch.bfloat16)
    kv = (torch.randn((nk, 576), generator=generator) * 0.3).to(torch.bfloat16)
    indices = (torch.arange(topk, dtype=torch.int32) % nk).expand(nq, topk).contiguous()
    attn_sink = torch.zeros(64, dtype=torch.float32)
    lengths = torch.full((nq,), topk, dtype=torch.int32)
    return q, kv, indices, attn_sink, lengths, scale


def resolve_shape(args):
    if args.shape_idx is not None:
        if not 0 <= args.shape_idx < len(SHAPES):
            raise SystemExit(f"--shape-idx must be in [0, {len(SHAPES) - 1}]")
        return args.shape_idx, SHAPES[args.shape_idx]
    if None not in (args.nq, args.nk, args.topk):
        return None, (args.nq, args.nk, args.topk)
    raise SystemExit("Pass --shape-idx or all of --nq/--nk/--topk")


def print_markdown_table(rows):
    print("| idx | nq | nk | topk | latency_us | TFLOPS | MFU (%) |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in rows:
        idx = "" if row.get("idx") is None else row["idx"]
        print(
            f"| {idx} | {row['nq']} | {row['nk']} | {row['topk']} | "
            f"{row['latency_us']:.3f} | {row['tflops']:.2f} | {row['mfu_pct']:.2f} |"
        )


def parse_fill_file(path):
    """Lines: `shape_idx latency_us` or `nq nk topk latency_us`. `#` comments ok."""
    rows = []
    for lineno, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.replace(",", " ").split()
        try:
            if len(parts) == 2:
                idx = int(parts[0])
                latency_us = float(parts[1])
                nq, nk, topk = SHAPES[idx]
                rows.append({"idx": idx, "nq": nq, "nk": nk, "topk": topk, "latency_us": latency_us})
            elif len(parts) == 4:
                nq, nk, topk = int(parts[0]), int(parts[1]), int(parts[2])
                latency_us = float(parts[3])
                rows.append({"idx": None, "nq": nq, "nk": nk, "topk": topk, "latency_us": latency_us})
            else:
                raise ValueError("expected 2 or 4 columns")
        except (IndexError, ValueError) as exc:
            raise SystemExit(f"{path}:{lineno}: {exc}: {raw!r}") from exc
    return rows


def run_kernel(args, nq, nk, topk):
    import torch
    import torch_npu  # noqa: F401

    from examples.ascend.hy4_mla.prefill import compile_prefill

    torch.set_num_threads(4)
    torch.npu.set_op_timeout_ms(120000)
    device = torch.device("npu", torch.npu.current_device())
    properties = torch.npu.get_device_properties(device)
    device_cores = int(properties.cube_core_num)
    num_cores = device_cores if args.num_cores is None else args.num_cores
    peak = cube_bf16_tflops(device_cores, args.peak_tflops)

    q, kv, indices, attn_sink, lengths, scale = make_perf_inputs(nq, nk, topk, scale=args.scale, seed=args.seed)
    device_inputs = tuple(t.to(device) for t in (q, kv, indices, attn_sink, lengths))
    kernel = compile_prefill(
        nq,
        nk,
        topk,
        scale=scale,
        sink=True,
        variable_lengths=True,
        pipeline_stages=not args.no_pipeline,
        num_cores=num_cores,
    )
    symbol = str(kernel.prim_func.attrs.get("global_symbol", "main"))
    torch.npu.synchronize()

    # Single launch for msprof op. Keep all other NPU work above this call.
    output, maximum, lse = kernel(*device_inputs)
    torch.npu.synchronize()

    flops = gemm_flops(nq, topk)
    result = {
        "nq": nq,
        "nk": nk,
        "topk": topk,
        "scale": scale,
        "pipeline": not args.no_pipeline,
        "device": torch.npu.get_device_name(device),
        "device_aic": device_cores,
        "launch_cores": min(nq, num_cores),
        "kernel_symbol": symbol,
        "flops": flops,
        "peak_tflops": peak,
        "out_isfinite": bool(torch.isfinite(output).all()),
        "max_isfinite": bool(torch.isfinite(maximum).all()),
        "lse_isfinite": bool(torch.isfinite(lse).all()),
    }
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="Print the built-in shape table and exit")
    parser.add_argument("--table", action="store_true", help="Print an empty markdown table skeleton")
    parser.add_argument("--fill", type=str, help="Results file: `idx us` or `nq nk topk us` per line")
    parser.add_argument("--latency-us", type=float, help="msprof Task Duration in microseconds")
    parser.add_argument("--aic", type=int, default=28, help="Cube AIC count for peak TFLOPS (default 28)")
    parser.add_argument("--peak-tflops", type=float, help="Override Cube BF16 peak TFLOPS")
    parser.add_argument("--shape-idx", type=int, help="Index into SHAPES")
    parser.add_argument("--nq", type=int)
    parser.add_argument("--nk", type=int)
    parser.add_argument("--topk", type=int)
    parser.add_argument("--scale", type=float, default=1 / 16)
    parser.add_argument("--no-pipeline", action="store_true")
    parser.add_argument("--num-cores", type=int, help="Override launch core count")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.list:
        for idx, (nq, nk, topk) in enumerate(SHAPES):
            print(f"{idx}\t{nq}\t{nk}\t{topk}\t{gemm_flops(nq, topk)}")
        return

    if args.table:
        print("| idx | nq | nk | topk | latency_us | TFLOPS | MFU (%) |")
        print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for idx, (nq, nk, topk) in enumerate(SHAPES):
            print(f"| {idx} | {nq} | {nk} | {topk} |  |  |  |")
        print(f"\npeak = {cube_bf16_tflops(args.aic, args.peak_tflops):.1f} TFLOPS "
              f"(aic={args.aic}; FLOPs = nq*topk*64*2176)")
        return

    if args.fill:
        filled = []
        for item in parse_fill_file(args.fill):
            row = metrics(item["nq"], item["nk"], item["topk"], item["latency_us"], aic=args.aic, peak_tflops=args.peak_tflops)
            row["idx"] = item["idx"]
            filled.append(row)
        print_markdown_table(filled)
        return

    if args.latency_us is not None:
        idx, (nq, nk, topk) = resolve_shape(args)
        row = metrics(nq, nk, topk, args.latency_us, aic=args.aic, peak_tflops=args.peak_tflops)
        row["idx"] = idx
        print_markdown_table([row])
        print(json.dumps(row, indent=2), flush=True)
        return

    idx, (nq, nk, topk) = resolve_shape(args)
    del idx
    run_kernel(args, nq, nk, topk)


if __name__ == "__main__":
    main()
