"""Run the shape and layout performance matrix for Ascend compressor backward."""

from __future__ import annotations

import argparse
import csv
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import accumulate, pairwise
from math import isfinite
from pathlib import Path

SUITES = ("core", "length", "layout", "stress", "varlen")


@dataclass(frozen=True)
class Case:
    name: str
    suite: str
    hidden: int
    head_dim: int
    coff: int
    ratio: int
    lengths: tuple[int, ...]
    packed: bool = False
    compact: bool = False

    @property
    def tokens(self) -> int:
        return sum(self.lengths)

    @property
    def group_counts(self) -> tuple[int, ...]:
        return tuple(length // self.ratio for length in self.lengths)


def build_cases() -> list[Case]:
    cases = []
    for model, hidden in (("flash", 4096), ("pro", 7168)):
        for mode, coff, ratio, head_dim in (("c128a", 1, 128, 512), ("c4a", 2, 4, 512), ("c4li", 2, 4, 128)):
            max_n = 4096 if ratio == 4 else 1024
            shapes = [
                ("core", "dense-t8192", (8192,), False),
                ("length", f"dense-t{ratio}", (ratio,), False),
                ("length", "dense-t384", (384,), False),
                ("length", "dense-t32768", (32768,), False),
                ("layout", "packed-n1", (8192,), True),
                ("layout", "packed-n4-equal", (2048,) * 4, True),
                ("layout", "packed-n4-ragged", (128, 512, 2048, 5504), True),
                ("layout", "packed-n32", (256,) * 32, True),
                ("stress", "dense-t131072", (131072,), False),
                ("stress", f"packed-n{max_n}-t131072", (131072 // max_n,) * max_n, True),
            ]
            if ratio == 4:
                shapes.append(("layout", "dense-t8196", (8196,), False))
            for suite, suffix, lengths, packed in shapes:
                cases.append(Case(f"{model}-{mode}-{suffix}", suite, hidden, head_dim, coff, ratio, lengths, packed))
            for n, tokens in ((32, 8192), (max_n, 131072)):
                length = tokens // n
                for label, lengths in (("aligned", (length,) * n), ("unaligned", (length - 1, length + 1) * (n // 2))):
                    name = f"{model}-{mode}-varlen-n{n}-{label}"
                    cases.append(Case(name, "varlen", hidden, head_dim, coff, ratio, lengths, packed=True, compact=True))
    return sorted(cases, key=lambda case: (SUITES.index(case.suite), len(case.lengths) >= 1024))


def describe(case: Case) -> dict:
    n = len(case.lengths)
    if case.lengths.count(case.lengths[0]) == n:
        lengths = f"{n}*{case.lengths[0]}"
    elif n % 2 == 0 and case.lengths == case.lengths[:2] * (n // 2):
        lengths = f"{n // 2}*({case.lengths[0]},{case.lengths[1]})"
    else:
        lengths = ",".join(map(str, case.lengths))
    groups = sum(case.group_counts)
    return {
        "case": case.name,
        "suite": case.suite,
        "layout": "packed" if case.packed else "dense",
        "N": n,
        "T": case.tokens,
        "T_cube": ((case.tokens + 255) // 256) * 256,
        "H": case.hidden,
        "D": case.head_dim,
        "coff": case.coff,
        "ratio": case.ratio,
        "lengths": lengths,
        "compact": case.compact,
        "M": groups,
        "T_effective": groups * case.ratio,
    }


def benchmark_case(case: Case, args: argparse.Namespace) -> dict | None:
    import torch

    from tilelang.profiler import do_bench

    from examples.ascend.compressor.compressor_bwd import compressor_bwd, resolve_cube_blocks
    from examples.ascend.compressor.testing import make_inputs

    dtype = torch.bfloat16
    batch, seq = (1, case.tokens) if case.packed else (len(case.lengths), case.lengths[0])
    x, wkv, wgate, _ = make_inputs(batch, seq, case.hidden, case.head_dim, case.ratio, case.coff, dtype, device="npu")
    cu = None
    out_cu = None
    if case.packed:
        x = x.reshape(case.tokens, case.hidden)
        cu = torch.tensor(tuple(accumulate(case.lengths, initial=0)), device=x.device, dtype=torch.int32)
    group_offsets = tuple(accumulate(case.group_counts, initial=0))
    if case.compact:
        out_cu = torch.tensor(group_offsets, device=x.device, dtype=torch.int32)
    cube_blocks = resolve_cube_blocks(x.device, args.cube_blocks)
    groups = group_offsets[-1]
    window = (groups, case.coff * case.ratio, case.head_dim)
    logits = torch.randn(window, device=x.device, dtype=torch.float32)
    masked = None
    if case.compact and case.coff == 2:
        first = [False] * groups
        for start, end in pairwise(group_offsets):
            if start < end:
                first[start] = True
        first = torch.tensor(first, device=x.device, dtype=torch.bool)
        prev_rows = torch.arange(window[1], device=x.device) % 2 == 0
        masked = first[:, None, None] & prev_rows[None, :, None]
        logits.masked_fill_(masked, float("-inf"))
    softmax = torch.softmax(logits, dim=1)
    del logits
    kv = torch.randn(window, device=x.device, dtype=torch.float32)
    if masked is not None:
        kv.masked_fill_(masked, 0)
    d_cmp_dtype = torch.float32 if args.d_cmp_dtype == "float32" else dtype
    d_cmp = torch.randn(groups, case.head_dim, device=x.device, dtype=d_cmp_dtype)

    def launch():
        return compressor_bwd(
            x,
            wkv,
            wgate,
            d_cmp,
            softmax,
            kv,
            cmp_ratio=case.ratio,
            coff=case.coff,
            cu_seqlens=cu,
            out_cu_seqlens=out_cu,
            cube_blocks=cube_blocks,
        )

    if args.launch_only:
        for _ in range(args.repeat or 1):
            launch()
        torch.npu.synchronize()
        return None
    launch()
    torch.npu.synchronize()
    high_n = len(case.lengths) >= 1024
    warmup = args.warmup if args.warmup is not None else (1 if high_n else 10)
    repeat = args.repeat if args.repeat is not None else (1 if high_n else 20)
    timings = {"msprof_us": None, "wall_us": None}
    backends = ("msprof", "wall") if args.backend == "both" else (args.backend,)
    for backend in backends:
        if backend == "msprof" and args.no_l2_flush:
            from tilelang.profiler.msprof import bench_with_msprof

            # The device-time estimate in do_bench also flushes L2. These cases
            # already have explicit warmup and repeat counts.
            for _ in range(warmup):
                launch()
            cache = torch.empty(0, device=x.device, dtype=torch.int32)
            timing = bench_with_msprof(launch, cache, repeat, flush_l2=False)
        else:
            timing = do_bench(launch, backend=backend, _n_warmup=warmup, _n_repeat=repeat, device=x.device)
        timings[f"{backend}_us"] = timing * 1000
    msprof_us = timings["msprof_us"]
    flops = 8 * case.tokens * case.coff * case.head_dim * case.hidden
    tflops = flops / (msprof_us * 1e6) if msprof_us else None
    peak_tflops = args.peak_tflops
    if peak_tflops is None and cube_blocks == 28:
        peak_tflops = 378.0  # Ascend 950 28-AIC BF16 Cube reference peak.
    mfu_pct = 100 * tflops / peak_tflops if tflops is not None and peak_tflops is not None else None
    effective_fraction = groups * case.ratio / case.tokens
    return {
        "dtype": "bfloat16",
        "d_cmp_dtype": args.d_cmp_dtype,
        "cube_blocks": cube_blocks,
        "joint_cube": True,
        "warmup": warmup,
        "repeat": repeat,
        **timings,
        "msprof_l2_flush": not args.no_l2_flush if msprof_us is not None else None,
        "tflops": tflops,
        "peak_tflops": peak_tflops,
        "mfu_pct": mfu_pct,
        "effective_mfu_pct": mfu_pct * effective_fraction if mfu_pct is not None else None,
    }


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def positive_float(value: str) -> float:
    number = float(value)
    if not isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive number")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--suite", choices=("all", *SUITES), default="all")
    selection.add_argument("--case", action="append", help="select a case by name, repeatable")
    parser.add_argument("--start-at", help="run the selected suite starting at this case name")
    parser.add_argument("--list", action="store_true", help="list selected cases without loading the NPU runtime")
    parser.add_argument("--launch-only", action="store_true", help="launch for an external profiler (--repeat overrides one launch)")
    parser.add_argument("--cube-blocks", type=positive_int, help="override the detected AIC count")
    parser.add_argument("--peak-tflops", type=positive_float, help="BF16 Cube peak for MFU (defaults to 378 for 28 AICs)")
    parser.add_argument("--d-cmp-dtype", choices=("bfloat16", "float32"), default="bfloat16", help="dtype of the upstream gradient")
    parser.add_argument("--joint-cube", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--backend", choices=("msprof", "wall", "both"), default="msprof")
    parser.add_argument("--no-l2-flush", action="store_true", help="collect msprof timings without calling the NPU L2 flush API")
    parser.add_argument("--warmup", type=positive_int, help="override warmups per case")
    parser.add_argument("--repeat", type=positive_int, help="override timed iterations per case")
    parser.add_argument("--output", type=Path, help="write each completed result to a new CSV file")
    args = parser.parse_args()
    if args.launch_only and args.output:
        parser.error("--launch-only does not produce a timing CSV")

    cases = build_cases()
    if args.case:
        by_name = {case.name: case for case in cases}
        unknown = sorted(set(args.case).difference(by_name))
        if unknown:
            parser.error(f"unknown case(s): {', '.join(unknown)}")
        cases = [by_name[name] for name in args.case]
    elif args.suite != "all":
        cases = [case for case in cases if case.suite == args.suite]
    if args.start_at:
        names = [case.name for case in cases]
        if args.start_at not in names:
            parser.error(f"--start-at case is outside the selection: {args.start_at}")
        cases = cases[names.index(args.start_at) :]

    if args.list:
        for case in cases:
            print(" ".join(f"{key}={value}" for key, value in describe(case).items()))
        print(f"{len(cases)} case(s)")
        return

    try:
        output = args.output.open("x", encoding="utf-8", newline="") if args.output else nullcontext()
    except OSError as exc:
        parser.error(str(exc))
    with output as stream:
        writer = None
        for index, case in enumerate(cases, start=1):
            shape = describe(case)
            print(
                f"[{index}/{len(cases)}] {case.name} N={shape['N']} T={shape['T']} M={shape['M']} H={case.hidden} D={case.head_dim}",
                flush=True,
            )
            metrics = benchmark_case(case, args)
            if metrics is None:
                continue
            if stream is not None:
                row = {**shape, **metrics}
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
            timing_keys = ("msprof_us", "wall_us", "tflops", "mfu_pct", "effective_mfu_pct")
            print("  " + " | ".join(f"{key}={metrics[key]:.2f}" for key in timing_keys if metrics[key] is not None), flush=True)


if __name__ == "__main__":
    main()
