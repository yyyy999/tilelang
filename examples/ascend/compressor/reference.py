"""Use DeepSeek Compressor pooling with the BF16 projection rounding used by this variant.

Only the forward tail starting at self.norm(kv.to(dtype)) is removed by AST.
Packed boundaries and physical cache addressing are explicit API adaptation.
"""

from pathlib import Path
import ast
import hashlib
import torch
from torch import nn

from examples.ascend.compressor.cache import PAGED, RING, iter_mapped, locate, position_written

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "reference/compressor_original.py.txt"
SOURCE_SHA256 = "87405ec2fd549d7df6ce7ab9f18595cb483015dec4dd3f6ee3f6778760ed0fc2"


def _load_pooling_class():
    source = SOURCE.read_text()
    if hashlib.sha256(source.encode()).hexdigest() != SOURCE_SHA256:
        raise RuntimeError("official source snapshot changed")
    tree = ast.parse(source)
    cls = tree.body[0]
    if not isinstance(cls, ast.ClassDef) or cls.name != "Compressor":
        raise RuntimeError("unexpected upstream class")
    forward = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
    cut = [
        i
        for i, n in enumerate(forward.body)
        if isinstance(n, ast.Assign)
        and isinstance(n.value, ast.Call)
        and isinstance(n.value.func, ast.Attribute)
        and n.value.func.attr == "norm"
    ]
    if len(cut) != 1:
        raise RuntimeError("upstream normalization boundary changed")
    forward.body = forward.body[: cut[0]] + [ast.Return(value=ast.Name(id="kv", ctx=ast.Load()))]
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    overlap_assign = next(
        stmt
        for stmt in init.body
        if isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Attribute)
        and stmt.targets[0].attr == "overlap"
    )
    # Snapshot ties overlap to compress_ratio == 4. Keep that default, and allow
    # r=2 to opt into the same overlap_transform via an explicit argument.
    overlap_assign.value = ast.IfExp(
        test=ast.Compare(
            left=ast.Name(id="overlap", ctx=ast.Load()),
            ops=[ast.Is()],
            comparators=[ast.Constant(value=None)],
        ),
        body=overlap_assign.value,
        orelse=ast.Name(id="overlap", ctx=ast.Load()),
    )
    init.args.args.append(ast.arg(arg="overlap"))
    init.args.defaults.append(ast.Constant(value=None))
    ast.fix_missing_locations(tree)

    # Exact non-quantized upstream Linear path is F.linear with no bias.
    def linear(in_features, out_features, dtype):
        return nn.Linear(in_features, out_features, bias=False, dtype=dtype)

    ns = {"torch": torch, "nn": nn, "ModelArgs": object, "Linear": linear, "RMSNorm": nn.Identity}
    exec(compile(tree, str(SOURCE) + " [FP32 pooling boundary]", "exec"), ns)
    return ns["Compressor"]


OfficialPooling = _load_pooling_class()


@torch.no_grad()
def official_golden(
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
    safe_capacity=False,
):
    """CPU-only golden; all device candidates must independently implement this API."""
    if x.ndim != 2:
        raise ValueError("x must have shape [T, D]")
    if seqused is not None:
        raise NotImplementedError("seqused is a decode parameter and is not implemented yet")
    r, c = cmp_ratio, coff
    if (r, c) != (2, 2):
        raise ValueError("unsupported compressor reference configuration")
    if start_pos is None:
        start_pos = torch.zeros(cu_seqlens.shape[0] - 1, dtype=torch.int32)
    if ape is None:
        ape = torch.zeros(r, wkv.shape[0])
    if state_block_table.ndim == 1:
        inferred = RING
    elif state_block_table.ndim == 2:
        inferred = PAGED
    else:
        raise ValueError("state_block_table must have shape [N] or [N, pages]")
    if cache_mode is None:
        cache_mode = inferred
    elif cache_mode != inferred:
        raise ValueError("cache_mode does not match state_block_table rank")
    from types import SimpleNamespace

    N, width = start_pos.numel(), wkv.shape[0]
    if state_cache.ndim != 3 or state_cache.shape[-1] != 2 * width:
        raise ValueError("state_cache must have shape [blocks, block_size, 2*coff*D]")
    block_size = int(state_cache.shape[1])
    D = width // c
    counts = (start_pos + cu_seqlens.diff()) // r - start_pos // r
    out_cu = torch.cat([torch.zeros(1, dtype=torch.int64), counts.cumsum(0)]).to(torch.int32)
    capacity = min(x.shape[0], x.shape[0] // r + N) if safe_capacity else int(out_cu[-1])
    compressed = torch.empty(capacity, D, dtype=torch.float32)
    state_out = state_cache.clone()
    model = OfficialPooling(
        SimpleNamespace(dim=x.shape[1], rope_head_dim=0, norm_eps=1e-6, max_batch_size=1),
        r,
        D,
        False,
        c == 2,
    )
    model.wkv.weight.copy_(wkv.float())
    model.wgate.weight.copy_(wgate.float())
    model.ape.copy_(ape)
    model.kv_cache = torch.empty(0)  # Only the original forward assertion reads this before the cut.
    captured_kv, captured_score = [], []

    def round_projection(captured):
        def hook(_module, _args, out):
            rounded = out.to(torch.bfloat16).float()
            captured.append(rounded.clone())
            return rounded

        return hook

    h1 = model.wkv.register_forward_hook(round_projection(captured_kv))
    h2 = model.wgate.register_forward_hook(round_projection(captured_score))
    for seq in range(N):
        lo, hi = int(cu_seqlens[seq]), int(cu_seqlens[seq + 1])
        past = int(start_pos[seq])
        length = hi - lo
        if length == 0:
            continue
        model.kv_state.zero_()
        model.score_state.fill_(-float("inf"))
        current = past // r * r
        for position in range(max(0, current - r), past):
            logical = position - current + r
            block, row = locate(state_block_table, cache_mode, block_size, seq, position)
            if cache_mode == PAGED and block == 0:
                continue
            model.kv_state[0, logical].copy_(state_cache[block, row, :width])
            model.score_state[0, logical].copy_(state_cache[block, row, width:])
        captured_kv.clear()
        captured_score.clear()
        pooled = []
        if past == 0:
            y = model(x[lo:hi].unsqueeze(0), 0)
            if y is not None:
                pooled.append(y.squeeze(0))
        else:
            # Upstream incremental path accepts one token. Replay ragged continuation.
            for offset in range(length):
                y = model(x[lo + offset : lo + offset + 1].unsqueeze(0), past + offset)
                if y is not None:
                    pooled.append(y.squeeze(0))
        if pooled:
            pooled = torch.cat(pooled)
            assert len(pooled) == int(counts[seq])
            compressed[int(out_cu[seq]) : int(out_cu[seq + 1])].copy_(pooled)
        # Save the rounded projections before the model adds APE to the score.
        projected = torch.cat(captured_kv, dim=1)[0]
        scores = torch.cat(captured_score, dim=1)[0]
        for offset in range(length):
            pos = past + offset
            block, row = locate(state_block_table, cache_mode, block_size, seq, pos)
            if cache_mode == PAGED and block == 0:
                continue
            state_out[block, row, :width].copy_(projected[offset])
            state_out[block, row, width:].copy_(scores[offset] + ape[pos % r])
    h1.remove()
    h2.remove()
    return {
        "cmp_kv": compressed,
        "out_cu_seqlens": out_cu,
        "state_cache_out": state_out,
        "start_pos_out": start_pos + cu_seqlens.diff(),
    }


def rope_positions(out_cu, start_pos, cmp_ratio):
    """DSV4 frequency row for each compressed output: the start of its window."""
    positions = []
    for seq in range(int(start_pos.shape[0])):
        base = int(start_pos[seq]) // cmp_ratio * cmp_ratio
        count = int(out_cu[seq + 1] - out_cu[seq])
        for local in range(count):
            positions.append(base + local * cmp_ratio)
    return positions


def token_positions(cu_seqlens, start_pos):
    """Absolute position of each packed token."""
    positions = []
    for seq in range(int(start_pos.shape[0])):
        base = int(start_pos[seq])
        for local in range(int(cu_seqlens[seq + 1] - cu_seqlens[seq])):
            positions.append(base + local)
    return positions


def _normalize_rows(values, norm_weight, norm_eps, rope_head_dim, freqs_cis, positions):
    rounded = values.to(torch.bfloat16).float()
    inv = torch.rsqrt(rounded.pow(2).mean(-1, keepdim=True) + norm_eps)
    normalized = (rounded * inv * norm_weight.to(rounded.dtype)).to(torch.bfloat16)
    if rope_head_dim:
        if freqs_cis is None:
            raise ValueError("rope requires freqs_cis")
        tail = normalized[:, -rope_head_dim:].float().reshape(values.shape[0], rope_head_dim // 2, 2)
        freq = freqs_cis[positions]
        rotated = torch.view_as_real(torch.view_as_complex(tail.contiguous()) * freq).reshape(values.shape[0], rope_head_dim)
        normalized = normalized.clone()
        normalized[:, -rope_head_dim:] = rotated.to(torch.bfloat16)
    return normalized


def postprocess_reference(cmp_kv, out_cu, start_pos, norm_weight, *, cmp_ratio, norm_eps=1e-6, rope_head_dim=0, freqs_cis=None):
    """BF16 RMSNorm, then optional RoPE on the tail. Rows at or past ``out_cu[-1]`` are untouched."""
    valid = int(out_cu[-1])
    positions = rope_positions(out_cu, start_pos, cmp_ratio) if rope_head_dim else None
    normalized = _normalize_rows(cmp_kv[:valid], norm_weight, norm_eps, rope_head_dim, freqs_cis, positions)
    out = torch.empty(cmp_kv.shape[0], cmp_kv.shape[1], dtype=torch.bfloat16)
    out[:valid] = normalized
    return out


def raw_kv_reference(projected, cu_seqlens, start_pos, norm_weight, *, norm_eps=1e-6, rope_head_dim=0, freqs_cis=None):
    """Raw KV is the high half of the projection, normalized per token."""
    half = projected.shape[-1] // 2
    positions = token_positions(cu_seqlens, start_pos) if rope_head_dim else None
    return _normalize_rows(projected[:, half:], norm_weight, norm_eps, rope_head_dim, freqs_cis, positions)


"""Valid FP32 rows, exact metadata, and bitwise preservation of untouched cache rows."""
OUTPUTS = ("cmp_kv", "out_cu_seqlens", "state_cache_out", "start_pos_out")


def _within_tolerance(actual, expected):
    return (torch.isfinite(actual) & torch.isfinite(expected) & ((actual - expected).abs() <= 1e-3 + 1e-3 * expected.abs())) | (
        (actual == expected) & ~torch.isnan(actual)
    )


def compare_outputs(actual, expected, inputs, *, cmp_ratio, coff):
    del cmp_ratio, coff
    valid = int(expected["out_cu_seqlens"][-1])
    D = expected["cmp_kv"].shape[1]
    for name in OUTPUTS:
        if name == "state_cache_out":
            continue
        a, e = actual[name].detach().cpu(), expected[name].detach().cpu()
        if a.dtype != e.dtype:
            raise AssertionError(f"{name}: dtype {a.dtype}, expected {e.dtype}")
        if name == "cmp_kv":
            if a.ndim != 2 or a.shape[1] != D or a.shape[0] < valid:
                raise AssertionError("cmp_kv: insufficient capacity or wrong width")
            a, e = a[:valid], e[:valid]
        elif a.shape != e.shape:
            raise AssertionError(f"{name}: shape mismatch")
        if not a.is_floating_point():
            if not torch.equal(a, e):
                raise AssertionError(f"{name}: integer mismatch")
        else:
            within = _within_tolerance(a, e)
            if not within.all():
                row, channel = (~within).nonzero()[0].tolist()
                raise AssertionError(
                    f"{name}: FP32 element tolerance or finiteness violation at row {row}, channel {channel}"
                    f" (actual {a[row, channel].item()}, expected {e[row, channel].item()})"
                )
    cache = inputs[3].detach().cpu()
    table = inputs[5].detach().cpu()
    got = actual["state_cache_out"].detach().cpu()
    want = expected["state_cache_out"].detach().cpu()
    if got.shape != want.shape or got.dtype != want.dtype:
        raise AssertionError("state_cache_out: shape or dtype mismatch")
    if got.shape != cache.shape:
        raise AssertionError("state_cache_out: shape does not match state_cache")
    cache_mode = RING if table.ndim == 1 else PAGED
    block_size = int(cache.shape[1])
    cu, past = inputs[6].detach().cpu(), inputs[8].detach().cpu()
    for block, row, seq, page in iter_mapped(table, block_size):
        length = int(cu[seq + 1] - cu[seq])
        start = int(past[seq])
        written = position_written(cache_mode, block_size, start, start + length, row, page)
        if not _within_tolerance(got[block, row], want[block, row]).all():
            raise AssertionError("state_cache_out: FP32 element tolerance or finiteness violation")
        if not written and not torch.equal(got[block, row].view(torch.int32), cache[block, row].view(torch.int32)):
            raise AssertionError("state_cache_out: preserved row is not bitwise equal")
    return {"status": "passed", "valid_rows": valid, "compared_outputs": list(OUTPUTS)}
