"""CPU reference contracts and Ascend-only Compressor regression coverage."""

import torch
import pytest

from examples.ascend.compressor.cache import PAGED, RING, locate, plan_cache
from examples.ascend.compressor.reference import (
    compare_outputs,
    official_golden,
    postprocess_reference,
    raw_kv_reference,
    rope_positions,
    token_positions,
)
from examples.ascend.compressor.testing import INPUT_NAMES, make_inputs
from examples.ascend.compressor.torch_reference import torch_compressor


def test_history_completes_one_compressed_output():
    r, c = 2, 2
    h, d = 32, 8
    width = c * d
    x = torch.zeros(1, h, dtype=torch.bfloat16)
    weights = torch.zeros(width, h, dtype=torch.bfloat16)
    ape = torch.zeros(r, width)
    cu, past = torch.tensor([0, 1], dtype=torch.int32), torch.tensor([r - 1], dtype=torch.int32)
    plan = plan_cache([r - 1], [1], c, r)
    cache = torch.full((plan.blocks, plan.block_size, 2 * width), 2.0)
    cache[:, :, width:] = 0
    # Current window has r-1 historical high-halves plus the zero new token.
    # The missing previous window stays masked, so the mean is over r scores.
    block, row = locate(plan.table, plan.cache_mode, plan.block_size, 0, 0)
    cache[block, row, d:width] = 1
    expected = (r - 1) / 2
    inputs = (x, weights, weights, cache, ape, plan.table, cu, None, past)
    result = official_golden(*inputs, cmp_ratio=r, coff=c, safe_capacity=True)
    torch.testing.assert_close(result["cmp_kv"], torch.full((1, d), expected), rtol=0, atol=0)
    assert result["out_cu_seqlens"].tolist() == [0, 1]
    assert result["start_pos_out"].tolist() == [r]
    new_block, new_row = locate(plan.table, plan.cache_mode, plan.block_size, 0, r - 1)
    torch.testing.assert_close(result["state_cache_out"][new_block, new_row], torch.zeros(2 * width), rtol=0, atol=0)
    compare_outputs(result, result, inputs, cmp_ratio=r, coff=c)
    corrupt = {name: value.clone() for name, value in result.items()}
    corrupt["state_cache_out"][block, row, :1].view(torch.int32).bitwise_xor_(1)
    with pytest.raises(AssertionError, match="bitwise"):
        compare_outputs(corrupt, result, inputs, cmp_ratio=r, coff=c)


def test_r2_overlap_windows_match_explicit_formula():
    """Lock r=2 overlap to the same half-channel window as r=4, without using the class internals."""
    h, d, r, c = 8, 4, 2, 2
    width = c * d
    gen = torch.Generator().manual_seed(7)
    x = torch.randn(4, h, dtype=torch.bfloat16, generator=gen)
    w_kv = torch.randn(width, h, dtype=torch.bfloat16, generator=gen)
    w_score = torch.randn(width, h, dtype=torch.bfloat16, generator=gen)
    ape = torch.randn(r, width, generator=gen)
    cu = torch.tensor([0, 4], dtype=torch.int32)
    past = torch.tensor([0], dtype=torch.int32)
    plan = plan_cache([0], [4], c, r)
    cache = torch.randn(plan.blocks, plan.block_size, 2 * width, generator=gen)
    inputs = (x, w_kv, w_score, cache, ape, plan.table, cu, None, past)
    result = official_golden(*inputs, cmp_ratio=r, coff=c, safe_capacity=True)

    kv = torch.nn.functional.linear(x.float(), w_kv.float()).to(torch.bfloat16).float()
    score = torch.nn.functional.linear(x.float(), w_score.float()).to(torch.bfloat16).float() + ape.repeat(2, 1)
    low, high = kv[:, :d], kv[:, d:]
    slow, shigh = score[:, :d], score[:, d:]
    masked = torch.full((r, d), -torch.inf)
    windows_k = (
        torch.cat([torch.zeros(r, d), high[:r]], 0),
        torch.cat([low[:r], high[r:]], 0),
    )
    windows_s = (
        torch.cat([masked, shigh[:r]], 0),
        torch.cat([slow[:r], shigh[r:]], 0),
    )
    expected = torch.stack([(keys * weights.softmax(0)).sum(0) for keys, weights in zip(windows_k, windows_s)])
    assert result["out_cu_seqlens"].tolist() == [0, 2]
    torch.testing.assert_close(result["cmp_kv"][:2], expected)
    block = int(plan.table[0])
    for token in range(4):
        torch.testing.assert_close(result["state_cache_out"][block, token, :width], kv[token])
        torch.testing.assert_close(result["state_cache_out"][block, token, width:], score[token])


@pytest.mark.parametrize("cache_mode", [None, PAGED])
def test_r2_overlap_continuation_matches_full_prefill(cache_mode):
    h, d, r, c = 8, 4, 2, 2
    width = c * d
    gen = torch.Generator().manual_seed(11)
    x = torch.randn(5, h, dtype=torch.bfloat16, generator=gen)
    w_kv = torch.randn(width, h, dtype=torch.bfloat16, generator=gen)
    w_score = torch.randn(width, h, dtype=torch.bfloat16, generator=gen)
    ape = torch.randn(r, width, generator=gen)
    plan = plan_cache([0], [5], c, r, cache_mode)
    state = torch.randn(plan.blocks, plan.block_size, 2 * width, generator=gen)
    table = plan.table

    def run(tokens, past, cache):
        return official_golden(
            tokens,
            w_kv,
            w_score,
            cache,
            ape,
            table,
            torch.tensor([0, tokens.shape[0]], dtype=torch.int32),
            None,
            past,
            cmp_ratio=r,
            coff=c,
            cache_mode=plan.cache_mode,
            safe_capacity=True,
        )

    zeros = torch.zeros(1, dtype=torch.int32)
    full = run(x, zeros, state)
    first = run(x[:2], zeros, state)
    second = run(x[2:], first["start_pos_out"], first["state_cache_out"])
    assert full["out_cu_seqlens"].tolist() == [0, 2]
    assert first["out_cu_seqlens"].tolist() == [0, 1]
    assert second["out_cu_seqlens"].tolist() == [0, 1]
    torch.testing.assert_close(first["cmp_kv"][:1], full["cmp_kv"][:1])
    torch.testing.assert_close(second["cmp_kv"][:1], full["cmp_kv"][1:2])
    torch.testing.assert_close(second["state_cache_out"], full["state_cache_out"])
    assert second["start_pos_out"].tolist() == [5]
    block = int(table.reshape(-1)[0])
    assert not torch.equal(second["state_cache_out"][block, 0], state[block, 0])


def test_empty_sequence_and_huge_history_metadata():
    h, d, r, c = 32, 8, 2, 2
    width = c * d
    x, weights = torch.zeros(5, h, dtype=torch.bfloat16), torch.zeros(width, h, dtype=torch.bfloat16)
    cu = torch.tensor([0, 0, 1, 5], dtype=torch.int32)
    past_values = [2**30 + 3, 3, 7]
    past = torch.tensor(past_values, dtype=torch.int32)
    plan = plan_cache(past_values, [0, 1, 4], c, r)
    assert plan.cache_mode == RING
    cache = torch.ones(plan.blocks, plan.block_size, 2 * width)
    cache[:, :, width:] = 0
    inputs = (x, weights, weights, cache, torch.zeros(r, width), plan.table, cu, None, past)
    result = official_golden(*inputs, cmp_ratio=r, coff=c, safe_capacity=True)
    assert result["out_cu_seqlens"].tolist() == [0, 0, 1, 3]
    assert result["start_pos_out"].tolist() == [2**30 + 3, 4, 11]
    torch.testing.assert_close(result["cmp_kv"][:3], torch.tensor([0.75, 0.75, 0.25])[:, None].expand(3, d), rtol=0, atol=0)
    compare_outputs(result, result, inputs, cmp_ratio=r, coff=c)


def test_plan_cache_defaults_to_ring_and_falls_back_to_pages():
    short = plan_cache([0], [128], 2, 2)
    assert short.cache_mode == RING
    assert short.block_size <= 1024
    assert short.table.tolist() == [0]
    assert short.blocks == 1
    long = plan_cache([0], [8192], 2, 2)
    assert long.cache_mode == PAGED
    assert long.block_size == 128
    assert long.table.ndim == 2
    assert int(long.table.min()) == 1
    huge = plan_cache([2**53 + 3], [4], 2, 2)
    assert huge.cache_mode == RING
    with pytest.raises(ValueError, match="paged"):
        plan_cache([2**53], [1], 2, 2, cache_mode=PAGED)


def test_ring_and_paged_address_history_and_new_tokens():
    h, d, r, c = 8, 4, 2, 2
    width = c * d
    gen = torch.Generator().manual_seed(3)
    past, length = 6, 4
    x = torch.randn(length, h, dtype=torch.bfloat16, generator=gen)
    w_kv = torch.randn(width, h, dtype=torch.bfloat16, generator=gen)
    w_score = torch.randn(width, h, dtype=torch.bfloat16, generator=gen)
    ape = torch.randn(r, width, generator=gen)
    hist_k = torch.randn(2, width, generator=gen)
    hist_s = torch.randn(2, width, generator=gen)
    cu = torch.tensor([0, length], dtype=torch.int32)
    past_tensor = torch.tensor([past], dtype=torch.int32)

    ring_table = torch.tensor([0], dtype=torch.int32)
    ring_cache = torch.randn(1, 8, 2 * width, generator=gen)
    for index, pos in enumerate((4, 5)):
        ring_cache[0, pos % 8, :width] = hist_k[index]
        ring_cache[0, pos % 8, width:] = hist_s[index]
    paged_table = torch.tensor([[1, 2, 3]], dtype=torch.int32)
    paged_cache = torch.randn(4, 4, 2 * width, generator=gen)
    for index, pos in enumerate((4, 5)):
        page, row = divmod(pos, 4)
        block = int(paged_table[0, page])
        paged_cache[block, row, :width] = hist_k[index]
        paged_cache[block, row, width:] = hist_s[index]

    def run(cache, table, mode):
        return official_golden(
            x,
            w_kv,
            w_score,
            cache,
            ape,
            table,
            cu,
            None,
            past_tensor,
            cmp_ratio=r,
            coff=c,
            cache_mode=mode,
            safe_capacity=True,
        )

    ring = run(ring_cache, ring_table, RING)
    paged = run(paged_cache, paged_table, PAGED)
    valid = int(ring["out_cu_seqlens"][-1])
    assert valid == int(paged["out_cu_seqlens"][-1])
    torch.testing.assert_close(ring["cmp_kv"][:valid], paged["cmp_kv"][:valid])
    kv = torch.nn.functional.linear(x.float(), w_kv.float()).to(torch.bfloat16).float()
    score = torch.nn.functional.linear(x.float(), w_score.float()).to(torch.bfloat16).float()
    for offset, pos in enumerate(range(past, past + length)):
        scored = score[offset] + ape[pos % r]
        row = pos % 8
        torch.testing.assert_close(ring["state_cache_out"][0, row, :width], kv[offset])
        torch.testing.assert_close(ring["state_cache_out"][0, row, width:], scored)
        page, local = divmod(pos, 4)
        block = int(paged_table[0, page])
        torch.testing.assert_close(paged["state_cache_out"][block, local, :width], kv[offset])
        torch.testing.assert_close(paged["state_cache_out"][block, local, width:], scored)
    assert torch.equal(ring["state_cache_out"][0, 2].view(torch.int32), ring_cache[0, 2].view(torch.int32))
    ring_inputs = (x, w_kv, w_score, ring_cache, ape, ring_table, cu, None, past_tensor)
    paged_inputs = (x, w_kv, w_score, paged_cache, ape, paged_table, cu, None, past_tensor)
    compare_outputs(ring, ring, ring_inputs, cmp_ratio=r, coff=c)
    compare_outputs(paged, paged, paged_inputs, cmp_ratio=r, coff=c)
    ignored = {name: value.clone() for name, value in paged.items()}
    ignored["state_cache_out"][0, 0, 0] = 123.0
    compare_outputs(ignored, paged, paged_inputs, cmp_ratio=r, coff=c)


def test_decode_arguments_are_checked_and_not_executed():
    w = torch.zeros(16, 32, dtype=torch.bfloat16)
    cache = torch.zeros(1, 8, 32)
    table = torch.zeros(1, dtype=torch.int32)
    with pytest.raises(ValueError, match=r"\[T, D\]"):
        official_golden(
            torch.zeros(1, 1, 32, dtype=torch.bfloat16),
            w,
            w,
            cache,
            None,
            table,
            None,
            None,
            None,
            cmp_ratio=2,
            coff=2,
        )
    with pytest.raises(NotImplementedError, match="seqused"):
        official_golden(
            torch.zeros(1, 32, dtype=torch.bfloat16),
            w,
            w,
            cache,
            None,
            table,
            torch.tensor([0, 1], dtype=torch.int32),
            torch.zeros(1, dtype=torch.int32),
            None,
            cmp_ratio=2,
            coff=2,
        )


def test_postprocess_norm_then_optional_rope():
    pooled = torch.tensor(
        [
            [3.0, -1.0, 2.0, 4.0],
            [1.0, 1.0, 1.0, 1.0],
            [0.5, 0.25, -1.0, 2.0],
        ]
    )
    weight = torch.tensor([1.0, 0.5, 1.5, 1.0])
    out_cu = torch.tensor([0, 2, 3], dtype=torch.int32)
    start = torch.tensor([1, 4], dtype=torch.int32)
    eps = 1e-6
    got = postprocess_reference(pooled, out_cu, start, weight, cmp_ratio=2, norm_eps=eps)
    rounded = pooled.to(torch.bfloat16).float()
    normed = (rounded * torch.rsqrt(rounded.pow(2).mean(-1, keepdim=True) + eps) * weight).to(torch.bfloat16)
    torch.testing.assert_close(got[:3], normed, rtol=0, atol=0)
    assert rope_positions(out_cu, start, 2) == [0, 2, 4]

    angles = torch.tensor([0.0, 0.3, 0.5, 0.7, 1.1, 1.3])
    freqs = torch.polar(torch.ones(6, 1), angles[:, None])
    got = postprocess_reference(pooled, out_cu, start, weight, cmp_ratio=2, norm_eps=eps, rope_head_dim=2, freqs_cis=freqs)
    tail = normed[:, -2:].float().reshape(3, 1, 2)
    rotated = torch.view_as_real(torch.view_as_complex(tail.contiguous()) * freqs[[0, 2, 4]]).reshape(3, 2).to(torch.bfloat16)
    expect = normed.clone()
    expect[:, -2:] = rotated
    torch.testing.assert_close(got[:3], expect, rtol=0, atol=0)
    torch.testing.assert_close(got[:3, :2], normed[:, :2], rtol=0, atol=0)
    projected = torch.arange(3 * 8, dtype=torch.float32).reshape(3, 8)
    cu = torch.tensor([0, 3], dtype=torch.int32)
    raw_start = torch.tensor([1], dtype=torch.int32)
    raw = raw_kv_reference(projected, cu, raw_start, weight, norm_eps=eps, rope_head_dim=2, freqs_cis=freqs)
    high = projected[:, 4:]
    rounded = high.to(torch.bfloat16).float()
    raw_norm = (rounded * torch.rsqrt(rounded.pow(2).mean(-1, keepdim=True) + eps) * weight).to(torch.bfloat16)
    tail = raw_norm[:, -2:].float().reshape(3, 1, 2)
    rotated = torch.view_as_real(torch.view_as_complex(tail.contiguous()) * freqs[[1, 2, 3]]).reshape(3, 2).to(torch.bfloat16)
    expect_raw = raw_norm.clone()
    expect_raw[:, -2:] = rotated
    torch.testing.assert_close(raw, expect_raw, rtol=0, atol=0)
    assert token_positions(cu, raw_start) == [1, 2, 3]


def test_postprocess_rope_with_no_compressed_rows():
    pooled = torch.empty(1, 4)
    out_cu = torch.tensor([0, 0], dtype=torch.int32)
    start_pos = torch.tensor([0], dtype=torch.int32)
    freqs = torch.ones(1, 1, dtype=torch.complex64)
    result = postprocess_reference(pooled, out_cu, start_pos, torch.ones(4), cmp_ratio=2, rope_head_dim=2, freqs_cis=freqs)
    assert result.shape == pooled.shape
    assert result.dtype == torch.bfloat16


def test_postprocess_rope_emits_bounds_checks_without_device():
    import tilelang

    if tilelang.tvm.get_global_func("target.build.tilelang_ascend_without_compile", allow_missing=True) is None:
        pytest.skip("Ascend code generator required")
    from examples.ascend.compressor.kernel import Config, postprocess

    cfg = Config(3, 1, 4096, 128, 2, 2, norm=True, rope=True, rope_head_dim=64, freq_len=3)
    target = tilelang.tvm.target.Target({"kind": "ascend", "arch": "dav-3510"})
    with target:
        source = tilelang.lower(postprocess(cfg), target=target, enable_device_compile=False).kernel_source
    assert source.count("device_assert_with_msg(") == 2
    assert "Compressor freqs_cis does not cover the RoPE position" in source


def test_omitted_ape_and_start_pos_match_explicit_zeros():
    r, c, h, d = 2, 2, 8, 4
    width = c * d
    x = torch.zeros(2, h, dtype=torch.bfloat16)
    weights = torch.zeros(width, h, dtype=torch.bfloat16)
    plan = plan_cache([0], [2], c, r)
    cache = torch.zeros(plan.blocks, plan.block_size, 2 * width)
    cu = torch.tensor([0, 2], dtype=torch.int32)
    explicit = official_golden(
        x,
        weights,
        weights,
        cache,
        torch.zeros(r, width),
        plan.table,
        cu,
        None,
        torch.zeros(1, dtype=torch.int32),
        cmp_ratio=r,
        coff=c,
        safe_capacity=True,
    )
    omitted = official_golden(
        x,
        weights,
        weights,
        cache,
        None,
        plan.table,
        cu,
        None,
        None,
        cmp_ratio=r,
        coff=c,
        safe_capacity=True,
    )
    valid = int(explicit["out_cu_seqlens"][-1])
    torch.testing.assert_close(omitted["cmp_kv"][:valid], explicit["cmp_kv"][:valid])
    assert omitted["start_pos_out"].dtype == torch.int32
    assert omitted["start_pos_out"].tolist() == [2]


@pytest.fixture
def npu_device():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    torch.npu.set_op_timeout_ms(30000)
    return torch.device("npu", torch.npu.current_device())


@pytest.mark.parametrize(
    "t,n,d,r,c",
    [
        (128, 1, 512, 2, 2),
        (2048, 1, 512, 2, 2),
        (17, 3, 128, 2, 2),
        (1, 1, 128, 2, 2),
    ],
)
def test_forward_packed_direct_and_tails(npu_device, tmp_path, t, n, d, r, c):
    from examples.ascend.compressor.fwd import prepare_compressor

    lengths = [t] if n == 1 else ([0, 5, 12] if n == 3 else [t // 4 - 1, 1, t // 4, t - t // 2])
    case = dict(id=f"regression-{t}-{d}-{r}", T=t, N=n, H=7168, D=d, r=r, c=c, lengths=lengths, past=[r - 1] * n)
    cpu, _ = make_inputs(torch, case, 42, tmp_path)
    # Bounded integer operands with a power-of-two scale keep every FP32
    # partial sum exact (H * 8 * 16 < 2**24). The completed projections still
    # require BF16 rounding, independently of the GEMM accumulation order.
    generator = torch.Generator().manual_seed(42)
    cpu["x"] = torch.randint(-8, 9, cpu["x"].shape, dtype=torch.int16, generator=generator).to(torch.bfloat16)
    for name in ("wkv", "wgate"):
        values = torch.randint(-16, 17, cpu[name].shape, dtype=torch.int16, generator=generator)
        cpu[name] = values.to(torch.bfloat16) * (2.0**-12)
    expected = official_golden(*(cpu[name] for name in INPUT_NAMES), cmp_ratio=r, coff=c, safe_capacity=True)
    inputs = [None if cpu[name] is None else cpu[name].to(npu_device) for name in INPUT_NAMES]
    prepared = prepare_compressor(*inputs, cmp_ratio=r, coff=c, cache_mode=case["cache_mode"])
    for _ in range(2):
        actual = prepared()
        torch.npu.synchronize()
        compare_outputs(actual, expected, [cpu[name] for name in INPUT_NAMES], cmp_ratio=r, coff=c)
    for name, value in zip(INPUT_NAMES, inputs):
        if value is None:
            assert cpu[name] is None
        else:
            assert torch.equal(value.cpu().view(torch.uint8), cpu[name].view(torch.uint8))


@pytest.mark.parametrize("t,rope_head_dim", [(3, 0), (1, 64), (3, 64)])
def test_forward_norm_outputs(npu_device, tmp_path, t, rope_head_dim):
    from examples.ascend.compressor.fwd import prepare_compressor

    case = dict(id=f"norm-{t}-{rope_head_dim}", T=t, N=1, H=4096, D=128, r=2, c=2, lengths=[t], past=[0])
    cpu, _ = make_inputs(torch, case, 42, tmp_path)
    cpu_inputs = [cpu[name] for name in INPUT_NAMES]
    weight = torch.linspace(0.5, 1.5, case["D"], dtype=torch.bfloat16)
    freqs = None
    if rope_head_dim:
        angles = torch.linspace(0.1, 1.0, t * (rope_head_dim // 2)).reshape(t, rope_head_dim // 2)
        freqs = torch.polar(torch.ones_like(angles), angles)
    expected = torch_compressor(
        *cpu_inputs,
        norm_weight=weight,
        rope=bool(rope_head_dim),
        rope_head_dim=rope_head_dim,
        freqs_cis=freqs,
        round_projection_to_bf16=True,
    )
    prepared = prepare_compressor(
        *(None if x is None else x.to(npu_device) for x in cpu_inputs),
        cmp_ratio=2,
        coff=2,
        norm_weight=weight.to(device=npu_device, dtype=torch.float32),
        rope=bool(rope_head_dim),
        rope_head_dim=rope_head_dim,
        freqs_cis=None if freqs is None else freqs.to(npu_device),
    )
    actual = prepared()
    compare_outputs(actual, expected, cpu_inputs, cmp_ratio=2, coff=2)
    valid = int(expected["out_cu_seqlens"][-1])
    torch.testing.assert_close(actual["raw_kv"].cpu(), expected["raw_kv"], rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(actual["cmp_normed_kv"][:valid].cpu(), expected["cmp_normed_kv"], rtol=1e-2, atol=1e-2)


def test_same_addresses_metadata_and_state_continuation(npu_device, tmp_path):
    from examples.ascend.compressor.fwd import prepare_compressor

    case = dict(id="continuity", T=5, N=1, H=4096, D=128, r=2, c=2, lengths=[5], past=[2**30 + 6])
    cpu, _ = make_inputs(torch, case, 77, tmp_path)
    inputs = [None if cpu[name] is None else cpu[name].to(npu_device) for name in INPUT_NAMES]
    prepared = prepare_compressor(*inputs, cmp_ratio=2, coff=2, cache_mode=case["cache_mode"])
    counts = []
    for _ in range(2):
        expected = official_golden(*(cpu[name] for name in INPUT_NAMES), cmp_ratio=2, coff=2, safe_capacity=True)
        actual = prepared()
        torch.npu.synchronize()
        compare_outputs(actual, expected, [cpu[name] for name in INPUT_NAMES], cmp_ratio=2, coff=2)
        counts.append(int(actual["out_cu_seqlens"][-1].cpu()))
        for index, source, target in [
            (8, "start_pos", "start_pos_out"),
            (3, "state_cache", "state_cache_out"),
        ]:
            cpu[source] = actual[target].cpu()
            inputs[index].copy_(actual[target])
    assert counts == [2, 3]


@pytest.mark.parametrize("t,n,d,r,c", [(128, 1, 512, 2, 2), (2048, 1, 512, 2, 2)])
def test_prepared_buffer_abi_without_device(monkeypatch, t, n, d, r, c):
    """Check the host API's storage and call ABI with explicit CPU mocks."""
    from types import SimpleNamespace
    from examples.ascend.compressor import fwd

    device = SimpleNamespace(type="npu")

    class Tensor:
        def __init__(self, value):
            self.value = value
            self.device = device

        @property
        def shape(self):
            return self.value.shape

        @property
        def ndim(self):
            return self.value.ndim

        @property
        def dtype(self):
            return self.value.dtype

        def is_contiguous(self):
            return self.value.is_contiguous()

        def untyped_storage(self):
            return self.value.untyped_storage()

        def view(self, *shape):
            return Tensor(self.value.view(*shape))

        def numel(self):
            return self.value.numel()

        def element_size(self):
            return self.value.element_size()

    fake = SimpleNamespace(
        bfloat16=torch.bfloat16,
        float32=torch.float32,
        int32=torch.int32,
        int64=torch.int64,
        empty=lambda shape, *, dtype, device: Tensor(torch.empty(shape, dtype=dtype)),
    )
    monkeypatch.setattr(fwd, "torch", fake)
    cfg = fwd.Config(t, n, 4096, d, r, c, 2, 128, n, 1)
    observations = []

    def compilation(config):
        assert config == cfg

        seen = {}

        def projection(*args):
            assert len(args) == 5
            assert tuple(args[3].shape) == (cfg.splits, t, cfg.width)
            seen["pk"] = args[3]

        def state(*args):
            assert len(args) == (10 if cfg.splits == 1 else 12)
            assert tuple(args[6].shape) == (n,)
            if cfg.splits != 1:
                assert tuple(args[7].shape) == (t, cfg.width)
                assert args[0].untyped_storage().data_ptr() != args[7].untyped_storage().data_ptr()
            observations.append(int(args[4].value[0]))

        def pool(*args):
            assert len(args) == (9 if cfg.splits == 1 else 8)
            assert args[2] is inputs[4 if cfg.splits == 1 else 6]
            if cfg.splits == 1:
                assert args[0].untyped_storage().data_ptr() == seen["pk"].untyped_storage().data_ptr()

        return dict(projection=projection, reduce_state=state, pool=pool)

    monkeypatch.setattr(fwd, "compile_compressor", compilation)
    shapes = [
        (t, 4096),
        (cfg.width, 4096),
        (cfg.width, 4096),
        (n, 128, 2 * cfg.width),
        (r, cfg.width),
        (n,),
        (n + 1,),
        (n,),
    ]
    types = [torch.bfloat16] * 3 + [torch.float32, torch.float32, torch.int32, torch.int32, torch.int32]
    inputs = [Tensor(torch.zeros(shape, dtype=dtype)) for shape, dtype in zip(shapes, types)]
    inputs.insert(7, None)
    prepared = fwd.prepare_compressor(*inputs, cmp_ratio=r, coff=c)
    prepared()
    inputs[8].value.fill_(5)
    prepared()
    assert observations == [0, 5]
    expected = 2 * cfg.splits * t * cfg.width * 4
    if cfg.splits != 1:
        expected += 2 * t * cfg.width * 4
    assert prepared.scratch_bytes == expected


def test_torch_compressor_rounds_completed_projections_before_ape():
    x = torch.tensor([[1, 1], [1, 0]], dtype=torch.bfloat16)
    wkv = torch.tensor([[1, 2**-8], [1, 2**-8]], dtype=torch.bfloat16)
    wgate = torch.tensor([[0, 0], [1, 2**-8]], dtype=torch.bfloat16)
    ape = torch.tensor([[0, 2**-9], [0, -(2**-9)]], dtype=torch.bfloat16)
    args = (x, wkv, wgate, torch.zeros(1, 4, 4), ape, torch.tensor([0], dtype=torch.int32), torch.tensor([0, 2], dtype=torch.int32))

    with torch.autocast("cpu", dtype=torch.bfloat16):
        fp32 = torch_compressor(*args, return_intermediates=True)
        bf16 = torch_compressor(*args, round_projection_to_bf16=True, return_intermediates=True)

    projection = torch.tensor([1 + 2**-8, 1])
    torch.testing.assert_close(fp32["kv_projection_fp32"][:, 1], projection, rtol=0, atol=0)
    torch.testing.assert_close(bf16["gate_projection_fp32"][:, 1], projection, rtol=0, atol=0)
    torch.testing.assert_close(bf16["kv_for_pool"][:, 1], torch.ones(2), rtol=0, atol=0)
    torch.testing.assert_close(bf16["score_for_pool"][:, 1], torch.tensor([1 + 2**-9, 1 - 2**-9]), rtol=0, atol=0)
    expected_fp32 = (projection * (projection + ape[:, 1].float()).softmax(0)).sum()
    torch.testing.assert_close(fp32["cmp_kv"][0, 0], expected_fp32)
    torch.testing.assert_close(bf16["cmp_kv"], torch.ones(1, 1), rtol=0, atol=0)


@pytest.mark.parametrize("cache_mode", [RING, PAGED])
def test_torch_compressor_matches_reference_with_history_and_postprocess(cache_mode):
    cu = torch.tensor([0, 0, 5, 6], dtype=torch.int32)
    past = torch.tensor([17, 3, 0], dtype=torch.int32)
    if cache_mode == RING:
        table = torch.tensor([0, 1, 2], dtype=torch.int32)
    else:
        table = torch.tensor([[0, 0], [0, 2], [3, 0]], dtype=torch.int32)

    gen = torch.Generator().manual_seed(29)
    x = torch.randint(-7, 8, (6, 16), generator=gen).to(torch.bfloat16) / 8
    wkv = torch.randint(-15, 16, (8, 16), generator=gen).to(torch.bfloat16) / 64
    wgate = torch.randint(-15, 16, (8, 16), generator=gen).to(torch.bfloat16) / 64
    weight = torch.tensor([0.75, 1, 1.25, 1.5], dtype=torch.bfloat16)
    ape = torch.randn(2, 8, generator=gen)
    cache = torch.randn(int(table.max()) + 1, 4, 16, generator=gen)
    angles = torch.randn(8, 1, generator=gen)
    freqs = torch.polar(torch.ones_like(angles), angles)
    inputs = (x, wkv, wgate, cache, ape, table, cu, None, past)

    result = torch_compressor(*inputs, norm_weight=weight, rope=True, rope_head_dim=2, freqs_cis=freqs, round_projection_to_bf16=True)
    expected = official_golden(*inputs, cmp_ratio=2, coff=2)
    for name, value in expected.items():
        torch.testing.assert_close(result[name], value, rtol=1e-6, atol=1e-6)
    cmp_normed = postprocess_reference(
        expected["cmp_kv"], expected["out_cu_seqlens"], past, weight, cmp_ratio=2, rope_head_dim=2, freqs_cis=freqs
    )
    projected = x.float() @ wkv.float().T
    raw = raw_kv_reference(projected, cu, past, weight, rope_head_dim=2, freqs_cis=freqs)
    torch.testing.assert_close(result["cmp_normed_kv"], cmp_normed, rtol=0, atol=0)
    torch.testing.assert_close(result["raw_kv"], raw, rtol=0, atol=0)


def test_torch_compressor_rope_without_compressed_rows():
    x = torch.ones(1, 8, dtype=torch.bfloat16)
    w = torch.ones(8, 8, dtype=torch.bfloat16)
    table = torch.tensor([0], dtype=torch.int32)
    cu = torch.tensor([0, 1], dtype=torch.int32)
    inputs = (x, w, w, torch.zeros(1, 4, 16), None, table, cu)
    weight = torch.ones(4, dtype=torch.bfloat16)
    freqs = torch.ones(1, 1, dtype=torch.complex64)
    got = torch_compressor(*inputs, norm_weight=weight, rope=True, rope_head_dim=2, freqs_cis=freqs)
    assert got["cmp_kv"].shape == (0, 4)
    assert got["cmp_normed_kv"].shape == (0, 4)
    assert got["raw_kv"].shape == (1, 4)
    with pytest.raises(ValueError, match="does not cover"):
        torch_compressor(
            *inputs, start_pos=torch.tensor([1], dtype=torch.int32), norm_weight=weight, rope=True, rope_head_dim=2, freqs_cis=freqs
        )
