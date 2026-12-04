"""Check Compressor backward against the ops-transformer precision gates.

``d_x``, ``d_wkv`` and ``d_wgate`` use the BF16 gate. ``d_ape`` uses the FP32
gate. At least 99.5% of the elements must pass ``isclose``. Any failing
element whose normalized relative error reaches 10 fails the output. Unmatched
NaN or Inf fails the output. Tokens outside a complete window must be exact
zeros, and a second launch must match the first elementwise.
"""

from __future__ import annotations

import argparse
import sys
from itertools import accumulate

import torch

from examples.ascend.compressor.compressor_bwd import compressor_bwd
from examples.ascend.compressor.reference import backward_rounded, compress_forward
from examples.ascend.compressor.testing import make_inputs

PRECISION = {
    "bfloat16": {"rtol": 0.0078125, "atol": 0.0001, "pct_thd": 0.005, "diff_thd": 0.005, "max_diff_hd": 10.0},
    "float32": {"rtol": 0.005, "atol": 0.000025, "pct_thd": 0.005, "diff_thd": 0.005, "max_diff_hd": 10.0},
}
OUTPUT_DTYPE = {"d_x": "bfloat16", "d_wkv": "bfloat16", "d_wgate": "bfloat16", "d_ape": "float32"}

CASES = (
    {"name": "flash-c4a-dense-t8192", "seq": 8192, "hidden": 4096, "head_dim": 512, "coff": 2, "ratio": 4},
    {"name": "flash-c4li-dense-t8192", "seq": 8192, "hidden": 4096, "head_dim": 128, "coff": 2, "ratio": 4},
    {"name": "flash-c128a-dense-t8192", "seq": 8192, "hidden": 4096, "head_dim": 512, "coff": 1, "ratio": 128},
    {"name": "flash-c4a-dense-t384", "seq": 384, "hidden": 4096, "head_dim": 512, "coff": 2, "ratio": 4},
    {"name": "flash-c4a-dense-t8196", "seq": 8196, "hidden": 4096, "head_dim": 512, "coff": 2, "ratio": 4},
    {
        "name": "flash-c4a-packed-n4-equal",
        "lengths": (2048, 2048, 2048, 2048),
        "hidden": 4096,
        "head_dim": 512,
        "coff": 2,
        "ratio": 4,
        "packed": True,
    },
    {"name": "flash-c4a-packed-tail", "lengths": (3, 5), "hidden": 4096, "head_dim": 512, "coff": 2, "ratio": 4, "packed": True},
    {"name": "pro-c4a-dense-t8192", "seq": 8192, "hidden": 7168, "head_dim": 512, "coff": 2, "ratio": 4, "large": True},
    {"name": "flash-c4a-dense-t32768", "seq": 32768, "hidden": 4096, "head_dim": 512, "coff": 2, "ratio": 4, "large": True},
)


def check_output(actual: torch.Tensor, expect: torch.Tensor, data_type: str) -> dict:
    """Return the ops-transformer verdict for one output."""
    cfg = PRECISION[data_type]
    real = actual.detach().float().cpu().reshape(-1)
    gold = expect.detach().float().cpu().reshape(-1)
    if real.numel() != gold.numel():
        raise ValueError(f"shape mismatch: actual {tuple(actual.shape)} expect {tuple(expect.shape)}")
    if real.numel() == 0:
        return {"passed": True, "fulfill": 100.0, "max_rel": 0.0, "bad": 0}

    real_bad = torch.isnan(real) | torch.isinf(real)
    both_bad = (torch.isnan(real) & torch.isnan(gold)) | (torch.isinf(real) & torch.isinf(gold))
    unmatched = int((real_bad & ~both_bad).sum())
    close = torch.isclose(real, gold, rtol=cfg["rtol"], atol=cfg["atol"], equal_nan=False) | both_bad
    err = ~close
    fulfill = float(close.sum()) / float(real.numel()) * 100.0
    denom_floor = (1.0 / (1 << 14)) / cfg["diff_thd"]
    scale = torch.maximum(torch.maximum(real.abs(), gold.abs()), torch.full_like(real, denom_floor))
    relative = (real - gold).abs() / (scale + 1e-9)
    finite_err = err & torch.isfinite(relative)
    max_rel = float(relative[finite_err].max()) if bool(finite_err.any()) else 0.0
    passed = unmatched == 0 and fulfill >= (1.0 - cfg["pct_thd"]) * 100.0 and max_rel < cfg["max_diff_hd"]
    return {"passed": passed, "fulfill": fulfill, "max_rel": max_rel, "bad": unmatched}


def _launch_case(case: dict, d_cmp_dtype: torch.dtype, cube_blocks: int | None):
    packed = bool(case.get("packed"))
    lengths = case.get("lengths")
    if lengths is None:
        lengths = (case["seq"],)
    hidden = case["hidden"]
    ratio = case["ratio"]
    coff = case["coff"]
    x, wkv, wgate, ape = make_inputs(1, sum(lengths), hidden, case["head_dim"], ratio, coff, torch.bfloat16)
    cu = None
    if packed:
        x = x.reshape(sum(lengths), hidden)
        cu = torch.tensor(list(accumulate(lengths, initial=0)), dtype=torch.int32)
    elif x.shape[1] != lengths[0]:
        x = x[:, : lengths[0]]
    metadata = {"cu_seqlens": cu}
    _, softmax, kv = compress_forward(x, wkv, wgate, ape, ratio, coff, **metadata)
    d_cmp = torch.randn(softmax.shape[0], case["head_dim"], dtype=d_cmp_dtype)
    print(f"  reference {case['name']} M={softmax.shape[0]}", flush=True)
    expected = backward_rounded(x, wkv, wgate, d_cmp, softmax, kv, ratio, coff, **metadata)
    npu_inputs = tuple(tensor.npu() for tensor in (x, wkv, wgate, d_cmp, softmax, kv))
    npu_meta = {name: value.npu() for name, value in metadata.items() if value is not None}
    options = {"cmp_ratio": ratio, "coff": coff, "cube_blocks": cube_blocks}
    actual = compressor_bwd(*npu_inputs, **options, **npu_meta)
    torch.npu.synchronize()
    replay = compressor_bwd(*npu_inputs, **options, **npu_meta)
    torch.npu.synchronize()
    return x, actual, expected, replay, lengths


def _tail_is_zero(d_x: torch.Tensor, lengths: tuple[int, ...], ratio: int) -> bool:
    rows = d_x.detach().float().cpu().reshape(-1, d_x.shape[-1])
    offset = 0
    for length in lengths:
        covered = length // ratio * ratio
        if covered < length and not torch.equal(rows[offset + covered : offset + length], torch.zeros(length - covered, rows.shape[1])):
            return False
        offset += length
    return True


def run_case(case: dict, d_cmp_dtype: torch.dtype, cube_blocks: int | None) -> bool:
    x, actual, expected, replay, lengths = _launch_case(case, d_cmp_dtype, cube_blocks)
    ok = True
    dtype_name = "float32" if d_cmp_dtype == torch.float32 else "bfloat16"
    print(f"{case['name']} d_cmp={dtype_name} x={tuple(x.shape)}")
    for name, got, ref in zip(("d_x", "d_wkv", "d_wgate", "d_ape"), actual, expected, strict=True):
        verdict = check_output(got, ref, OUTPUT_DTYPE[name])
        ok = ok and verdict["passed"]
        status = "Pass" if verdict["passed"] else "Failed"
        print(
            f"  {name:7} {OUTPUT_DTYPE[name]:9} fulfill={verdict['fulfill']:.6f}% "
            f"max_rel={verdict['max_rel']:.6g} bad={verdict['bad']} {status}"
        )
    tail_ok = _tail_is_zero(actual[0], lengths, case["ratio"])
    same = all(torch.equal(first.cpu(), second.cpu()) for first, second in zip(actual, replay, strict=True))
    ok = ok and tail_ok and same
    print(f"  tail_zero={'Pass' if tail_ok else 'Failed'} replay={'Pass' if same else 'Failed'}")
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", help="case name; repeat to select several")
    parser.add_argument("--cube-blocks", type=int, default=28)
    parser.add_argument("--d-cmp-dtype", choices=("bfloat16", "float32", "both"), default="bfloat16")
    parser.add_argument("--large", action="store_true", help="include Pro H=7168 and T=32768")
    args = parser.parse_args()
    known = {case["name"] for case in CASES}
    selected = set(args.case or [])
    unknown = selected - known
    if unknown:
        raise SystemExit(f"unknown case(s): {', '.join(sorted(unknown))}")
    dtypes = (
        (torch.bfloat16, torch.float32)
        if args.d_cmp_dtype == "both"
        else ((torch.float32,) if args.d_cmp_dtype == "float32" else (torch.bfloat16,))
    )
    ran = False
    failed = False
    for case in CASES:
        if selected and case["name"] not in selected:
            continue
        if case.get("large") and not args.large and not selected:
            continue
        ran = True
        for dtype in dtypes:
            if not run_case(case, dtype, args.cube_blocks):
                failed = True
    if not ran:
        raise SystemExit("no cases selected")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    sys.exit(main())
