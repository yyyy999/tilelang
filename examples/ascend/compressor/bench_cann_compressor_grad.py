#!/usr/bin/env python3
"""Time CANN ops-transformer CompressorGrad and compare with the TileLang regression point.

This script does not import TileLang. Run it on the Ascend machine, in the
environment where ``cann_ops_transformer`` and ``aclnnCompressorGrad`` are installed.

What it times
    Only the backward call ``_compressor_backward``. The forward is not included.
    Inputs are random tensors with the official BSH shapes. This is a performance
    run, not a correctness check.

    Official ``d_cmp_kv`` is BF16 or FP16. The default is BF16, matching the
    TileLang regression point.

Comparison number
    TileLang ``flash-c4a-dense-t8192`` regression is 755.87 us. That number is
    the msprof device time of one fused launch, with L2 flushed before the
    launch, BF16, T=8192, H=4096, D=512, coff=2, cmp_ratio=4, N=1.

    Read the printed fields in this order:

    * ``device_span_us``: wall time of one backward on device (min start to max
      end of that launch's kernels). Use this when the official op is several
      overlapping kernels.
    * ``compressor_sum_us``: sum of those kernels' average durations. Overlap
      makes this larger than the wall time.
    * ``event_us``: NPU event around the Python call, excluding the L2 flush.
      Host launch overhead is included.

Prepare the machine
    Source CANN and the Python environment first. If ``aclnnCompressorGrad`` is
    not in the current CANN package, build it from the ops-transformer repo.
    Set ``--soc`` to the SoC name this machine actually supports.

        bash build.sh --pkg --ops=compressor_grad --vendor_name=custom -j8
        # install the run package under build_out/

    The PyTorch binding lives in the compressor torch extension:

        bash build.sh --torch_extension --ops=compressor
        python3 -m pip install build_out/cann_ops_transformer_custom-*.whl --force-reinstall --no-deps

Run
    python3 bench_cann_compressor_grad.py
    python3 bench_cann_compressor_grad.py --suite core
    python3 bench_cann_compressor_grad.py --case flash-c4a-dense-t8192 --output cann_grad.csv
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import importlib
import os
import statistics
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path


TILELANG_FLASH_C4A_US = 755.87

# Same six dense N=1, T=8192 cases as examples/ascend/compressor/benchmark_compressor_bwd.py.
CORE_CASES = (
    ("flash-c4a-dense-t8192", 4096, 512, 2, 4),
    ("flash-c128a-dense-t8192", 4096, 512, 1, 128),
    ("flash-c4li-dense-t8192", 4096, 128, 2, 4),
    ("pro-c4a-dense-t8192", 7168, 512, 2, 4),
    ("pro-c128a-dense-t8192", 7168, 512, 1, 128),
    ("pro-c4li-dense-t8192", 7168, 128, 2, 4),
)


@dataclass(frozen=True)
class Case:
    name: str
    tokens: int
    hidden: int
    head_dim: int
    coff: int
    ratio: int

    @property
    def groups(self) -> int:
        return self.tokens // self.ratio

    @property
    def flops(self) -> int:
        # Four projection GEMMs, same formula as the TileLang benchmark.
        return 8 * self.tokens * self.coff * self.head_dim * self.hidden


def load_backward():
    errors = []
    for module_name in (
        "cann_ops_transformer.ops.attention.compressor.compressor",
        "cann_ops_transformer_custom.ops.attention.compressor.compressor",
    ):
        try:
            module = importlib.import_module(module_name)
        except ImportError as exc:
            errors.append(f"{module_name}: {exc}")
            continue
        backward = getattr(module, "_compressor_backward", None)
        builder = getattr(module, "compressor_op_builder", None)
        if backward is None or builder is None:
            errors.append(f"{module_name}: module has no compressor backward binding")
            continue
        accept_either_argument_order(builder)
        return backward
    joined = "\n  ".join(errors)
    raise SystemExit(
        "Cannot import CompressorGrad's PyTorch binding.\n"
        "Install the compressor torch extension, then retry. Tried:\n  " + joined
    )


def flush_l2() -> None:
    import torch

    flush = flush_l2.fn
    torch.npu.synchronize()
    status = flush(None)
    if status:
        raise RuntimeError(f"aclrtDeviceL2CacheFlush failed: {status}")


flush_l2.fn = None


def bind_l2_flush() -> None:
    flush = ctypes.CDLL("libascendcl.so").aclrtDeviceL2CacheFlush
    flush.argtypes = [ctypes.c_void_p]
    flush.restype = ctypes.c_int
    flush_l2.fn = flush


def make_inputs(case: Case, dtype):
    import torch

    groups = case.groups
    window = case.coff * case.ratio
    x = torch.randn(1, case.tokens, case.hidden, device="npu", dtype=dtype)
    weight_shape = (case.coff * case.head_dim, case.hidden)
    wkv = torch.randn(weight_shape, device="npu", dtype=dtype)
    wgate = torch.randn(weight_shape, device="npu", dtype=dtype)
    d_cmp = torch.randn(1, groups, case.head_dim, device="npu", dtype=dtype)
    softmax = torch.randn(1, groups, window, case.head_dim, device="npu", dtype=torch.float32)
    kv = torch.randn(1, groups, window, case.head_dim, device="npu", dtype=torch.float32)
    return x, wkv, wgate, d_cmp, softmax, kv


def byte_count(case: Case) -> int:
    groups = case.groups
    window = case.coff * case.ratio
    bf16 = 2
    fp32 = 4
    tokens = case.tokens
    hidden = case.hidden
    head = case.head_dim
    compress = case.coff * head
    # x, two weights, d_cmp, two fp32 windows, plus the four outputs.
    return (
        tokens * hidden * bf16
        + 2 * compress * hidden * bf16
        + groups * head * bf16
        + 2 * groups * window * head * fp32
        + tokens * hidden * bf16
        + 2 * compress * hidden * bf16
        + case.ratio * compress * fp32
    )


def accept_either_argument_order(builder) -> None:
    """Reorder a Python-order pybind call without leaving the custom op.

    The installed ``_compressor_backward`` forwards ``cmp_ratio`` in the slot
    where pybind requires ``cu_seqlens``. Swapping here keeps the NPU device
    guard installed by that custom op. A wrapper that already passes the C++
    order has ``None`` in that slot and is left unchanged.
    """
    op_module = builder.load()
    current = op_module.compressor_backward
    if getattr(current, "_accepts_either_order", False):
        return

    def ordered(*args, **kwargs):
        if not kwargs and len(args) == 11 and isinstance(args[6], int):
            d_cmp, x, wkv, wgate, softmax, kv, cmp_ratio, cu_seqlens, seqused, start_pos, coff = args
            args = (
                d_cmp,
                x,
                wkv,
                wgate,
                softmax,
                kv,
                cu_seqlens,
                seqused,
                start_pos,
                cmp_ratio,
                coff,
            )
        return current(*args, **kwargs)

    ordered._accepts_either_order = True
    op_module.compressor_backward = ordered


def launch(backward, inputs, case: Case):
    x, wkv, wgate, d_cmp, softmax, kv = inputs
    # Names match the compressor tests. The adapter above corrects a wrapper
    # that then forwards those values in Python order.
    return backward(
        d_cmp,
        x,
        wkv,
        wgate,
        softmax,
        kv,
        cu_seqlens=None,
        seqused=None,
        start_pos=None,
        cmp_ratio=case.ratio,
        coff=case.coff,
    )


def event_times(backward, inputs, case: Case, warmup: int, repeat: int, do_flush: bool) -> list[float]:
    import torch

    starter = torch.npu.Event(enable_timing=True)
    ender = torch.npu.Event(enable_timing=True)
    for _ in range(warmup):
        if do_flush:
            flush_l2()
        launch(backward, inputs, case)
    torch.npu.synchronize()

    samples = []
    for _ in range(repeat):
        if do_flush:
            flush_l2()
        starter.record()
        launch(backward, inputs, case)
        ender.record()
        ender.synchronize()
        samples.append(starter.elapsed_time(ender) * 1000.0)
    return samples


def _header_map(fieldnames: list[str]) -> dict[str, str]:
    return {name.strip().lower(): name for name in fieldnames if name}


def _pick(row: dict, headers: dict[str, str], *candidates: str) -> str:
    for candidate in candidates:
        original = headers.get(candidate)
        if original is not None:
            return row.get(original, "")
    return ""


def _parse_float(text: str) -> float | None:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def parse_op_summary(root: Path, repeat: int) -> dict:
    summaries = [path for path in root.rglob("op_summary*.csv") if path.is_file() and "db" not in path.suffix]
    if not summaries:
        names = sorted({path.name for path in root.rglob("*") if path.is_file()})
        return {"error": "no op_summary csv", "files": names[:40]}

    rows = []
    for path in summaries:
        with path.open(newline="", encoding="utf-8", errors="replace") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames:
                continue
            headers = _header_map(reader.fieldnames)
            for row in reader:
                name = _pick(row, headers, "op name", "op type", "name", "optype")
                duration = _parse_float(_pick(row, headers, "task duration(us)", "task duration", "duration(us)"))
                start = _parse_float(_pick(row, headers, "task start time(us)", "start time(us)", "task start time"))
                if not name or duration is None:
                    continue
                rows.append((name, duration, start))

    def relevant(name: str) -> bool:
        lowered = name.lower()
        if "flush" in lowered or "l2cache" in lowered:
            return False
        return True

    kept = [(name, duration, start) for name, duration, start in rows if relevant(name)]
    compressor = [item for item in kept if "compressor" in item[0].lower()]
    chosen = compressor or kept

    by_name: dict[str, list[float]] = {}
    for name, duration, _start in chosen:
        by_name.setdefault(name, []).append(duration)
    kernels = [
        {"name": name, "count": len(values), "mean_us": statistics.fmean(values)}
        for name, values in sorted(by_name.items())
    ]
    compressor_sum = sum(item["mean_us"] * item["count"] for item in kernels) / repeat if kernels else None

    span = None
    timed = [item for item in chosen if item[2] is not None]
    if timed and repeat > 0 and len(timed) % repeat == 0:
        timed.sort(key=lambda item: item[2])
        group = len(timed) // repeat
        spans = []
        for index in range(repeat):
            chunk = timed[index * group : (index + 1) * group]
            start = min(item[2] for item in chunk)
            end = max(item[2] + item[1] for item in chunk)
            spans.append(end - start)
        span = statistics.fmean(spans)

    return {
        "compressor_sum_us": compressor_sum,
        "device_span_us": span,
        "kernels": kernels,
        "filtered_to_compressor": bool(compressor),
        "summary": str(summaries[0]),
    }


@contextmanager
def prof_dir():
    key = "ASCEND_WORK_PATH"
    old = os.environ.get(key)
    with tempfile.TemporaryDirectory(prefix="cann_compressor_grad_") as tmp:
        os.environ[key] = tmp
        try:
            yield Path(tmp)
        finally:
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old


def profile_launch(backward, inputs, case: Case, repeat: int, do_flush: bool) -> dict:
    import torch
    import torch_npu

    level = torch_npu.profiler.ProfilerLevel.Level1
    config_kwargs = {
        "profiler_level": level,
        "aic_metrics": torch_npu.profiler.AiCMetrics.PipeUtilization,
        "data_simplification": False,
    }
    export_type = getattr(torch_npu.profiler, "ExportType", None)
    if export_type is not None and hasattr(export_type, "Text"):
        config_kwargs["export_type"] = export_type.Text

    with prof_dir() as root:
        with torch_npu.profiler.profile(
            activities=[torch_npu.profiler.ProfilerActivity.NPU],
            schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=1, repeat=1, skip_first=0),
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(root)),
            experimental_config=torch_npu.profiler._ExperimentalConfig(**config_kwargs),
            record_shapes=False,
        ) as prof:
            for _ in range(repeat):
                if do_flush:
                    flush_l2()
                launch(backward, inputs, case)
            torch.npu.synchronize()
            prof.step()
        # The trace handler can finish writing the csv just after the profiler exits.
        for _ in range(20):
            if any(root.rglob("op_summary*.csv")):
                break
            time.sleep(0.25)
        return parse_op_summary(root, repeat)


def tflops(flops: int, microseconds: float | None) -> float | None:
    if microseconds is None or microseconds <= 0:
        return None
    return flops / (microseconds * 1e6)


def run_case(backward, case: Case, args) -> dict:
    import torch

    inputs = make_inputs(case, torch.bfloat16 if args.dtype == "bfloat16" else torch.float16)
    print("  first launch, the torch extension may compile here", flush=True)
    launch(backward, inputs, case)
    torch.npu.synchronize()

    samples = event_times(backward, inputs, case, args.warmup, args.repeat, not args.no_l2_flush)
    event_us = statistics.median(samples)
    profile = {}
    if not args.no_prof:
        print("  collecting msprof op summary", flush=True)
        try:
            profile = profile_launch(backward, inputs, case, args.prof_repeat, not args.no_l2_flush)
        except Exception as exc:  # noqa: BLE001 - profiling is optional next to the event time
            profile = {"error": f"{type(exc).__name__}: {exc}"}

    span = profile.get("device_span_us")
    kernel_sum = profile.get("compressor_sum_us")
    reference = TILELANG_FLASH_C4A_US if case.name == "flash-c4a-dense-t8192" else None
    return {
        "case": case.name,
        "T": case.tokens,
        "H": case.hidden,
        "D": case.head_dim,
        "coff": case.coff,
        "ratio": case.ratio,
        "M": case.groups,
        "dtype": args.dtype,
        "l2_flush": not args.no_l2_flush,
        "event_us": event_us,
        "event_min_us": min(samples),
        "event_max_us": max(samples),
        "device_span_us": span,
        "compressor_sum_us": kernel_sum,
        "tflops_event": tflops(case.flops, event_us),
        "tflops_span": tflops(case.flops, span),
        "tilelang_us": reference,
        "kernels": profile.get("kernels", []),
        "profile_error": profile.get("error"),
        "profile_note": profile.get("summary"),
        "filtered_to_compressor": profile.get("filtered_to_compressor"),
    }


def print_result(result: dict) -> None:
    def fmt(value, digits=2):
        return "n/a" if value is None else f"{value:.{digits}f}"

    print(
        f"  event_us={fmt(result['event_us'])} "
        f"(min {fmt(result['event_min_us'])}, max {fmt(result['event_max_us'])}) | "
        f"device_span_us={fmt(result['device_span_us'])} | "
        f"compressor_sum_us={fmt(result['compressor_sum_us'])} | "
        f"tflops_span={fmt(result['tflops_span'])}"
    )
    if result["tilelang_us"] is not None and result["device_span_us"] is not None:
        ratio = result["device_span_us"] / result["tilelang_us"]
        print(f"  tilelang_regression_us={result['tilelang_us']:.2f} | span/tilelang={ratio:.3f}")
    elif result["tilelang_us"] is not None:
        print(f"  tilelang_regression_us={result['tilelang_us']:.2f}")
    if result["profile_error"]:
        print(f"  profile_error={result['profile_error']}")
    for kernel in result["kernels"]:
        print(f"  kernel {kernel['name']} count={kernel['count']} mean_us={kernel['mean_us']:.2f}")
    if result["kernels"] and result["filtered_to_compressor"] is False:
        print("  profile rows did not contain 'compressor'; durations above include every non-flush kernel")


def selected_cases(args) -> list[Case]:
    catalog = [Case(name, args.tokens, hidden, head, coff, ratio) for name, hidden, head, coff, ratio in CORE_CASES]
    if args.case:
        by_name = {case.name: case for case in catalog}
        unknown = [name for name in args.case if name not in by_name]
        if unknown:
            raise SystemExit(f"unknown case(s): {', '.join(unknown)}. Choose from: {', '.join(by_name)}")
        return [by_name[name] for name in args.case]
    if args.suite == "regression":
        return catalog[:1]
    return catalog


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", choices=("regression", "core"), default="regression")
    parser.add_argument("--case", action="append", help="case name, repeatable; overrides --suite")
    parser.add_argument("--tokens", type=int, default=8192, help="sequence length T for every selected case")
    parser.add_argument("--dtype", choices=("bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=20, help="event-timed iterations")
    parser.add_argument("--prof-repeat", type=int, default=5, help="profiled iterations used for device time")
    parser.add_argument("--no-prof", action="store_true", help="skip msprof and print only NPU event time")
    parser.add_argument("--no-l2-flush", action="store_true", help="do not flush L2 before each launch")
    parser.add_argument("--output", type=Path, help="write a new CSV; refused if the file already exists")
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    if args.tokens <= 0 or args.warmup < 0 or args.repeat <= 0 or args.prof_repeat <= 0:
        parser.error("tokens and repeat counts must be positive; warmup must be >= 0")

    cases = selected_cases(args)
    for case in cases:
        if case.tokens % case.ratio != 0:
            parser.error(f"{case.name}: T={case.tokens} is not divisible by cmp_ratio={case.ratio}")

    import torch
    import torch_npu

    torch.npu.set_device(args.device)
    if not args.no_l2_flush:
        bind_l2_flush()
    backward = load_backward()

    print(
        f"CompressorGrad bench dtype={args.dtype} T={args.tokens} device={args.device} "
        f"l2_flush={not args.no_l2_flush} warmup={args.warmup} repeat={args.repeat}"
    )
    print("Compare device_span_us with TileLang. compressor_sum_us adds kernel durations and counts overlap again.")

    rows = []
    for index, case in enumerate(cases, start=1):
        mebibytes = byte_count(case) / (1024 * 1024)
        print(
            f"[{index}/{len(cases)}] {case.name} T={case.tokens} H={case.hidden} "
            f"D={case.head_dim} coff={case.coff} ratio={case.ratio} M={case.groups} "
            f"activation_mib≈{mebibytes:.0f}",
            flush=True,
        )
        result = run_case(backward, case, args)
        print_result(result)
        rows.append(result)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="") as stream:
            fields = [
                "case",
                "T",
                "H",
                "D",
                "coff",
                "ratio",
                "M",
                "dtype",
                "l2_flush",
                "event_us",
                "device_span_us",
                "compressor_sum_us",
                "tflops_event",
                "tflops_span",
                "tilelang_us",
                "profile_error",
            ]
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
