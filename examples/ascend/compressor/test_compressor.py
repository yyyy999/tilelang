"""CPU reference contracts and Ascend-only Compressor regression coverage."""

import torch
import pytest

from examples.ascend.compressor.reference import compare_outputs, official_golden
from examples.ascend.compressor.testing import INPUT_NAMES, make_inputs


def test_history_completes_one_compressed_output():
    r, c = 2, 2
    h, d = 32, 8
    x = torch.zeros(1, h, dtype=torch.bfloat16)
    weights = torch.zeros(c * d, h, dtype=torch.bfloat16)
    ape = torch.zeros(r, c * d)
    cu, past = torch.tensor([0, 1], dtype=torch.int32), torch.tensor([r - 1], dtype=torch.int64)
    kv, score = torch.full((1, c * r, c * d), 2.0), torch.zeros(1, c * r, c * d)
    # Current window has r-1 historical high-halves plus the zero new token.
    # The missing previous window stays masked, so the mean is over r scores.
    for slot in range(r - 1):
        kv[0, slot, d:] = slot + 1
    expected = (r - 1) / 2
    inputs = (x, weights, weights, ape, cu, past, kv, score)
    result = official_golden(*inputs, r=r, c=c, safe_capacity=True)
    torch.testing.assert_close(result["compressed"], torch.full((1, d), expected), rtol=0, atol=0)
    assert result["out_cu_seqlens"].tolist() == [0, 1]
    assert result["processed_lens_out"].tolist() == [r]
    torch.testing.assert_close(result["kv_state_out"][0, r - 1], torch.zeros(c * d), rtol=0, atol=0)
    compare_outputs(result, result, inputs, r=r, c=c)
    corrupt = {name: value.clone() for name, value in result.items()}
    corrupt["kv_state_out"][0, 0, :1].view(torch.int32).bitwise_xor_(1)
    with pytest.raises(AssertionError, match="bitwise"):
        compare_outputs(corrupt, result, inputs, r=r, c=c)


def test_r2_overlap_windows_match_explicit_formula():
    """Lock r=2 overlap to the same half-channel window as r=4, without using the class internals."""
    h, d, r, c = 8, 4, 2, 2
    gen = torch.Generator().manual_seed(7)
    x = torch.randn(4, h, dtype=torch.bfloat16, generator=gen)
    w_kv = torch.randn(c * d, h, dtype=torch.bfloat16, generator=gen)
    w_score = torch.randn(c * d, h, dtype=torch.bfloat16, generator=gen)
    ape = torch.randn(r, c * d, generator=gen)
    cu = torch.tensor([0, 4], dtype=torch.int32)
    past = torch.tensor([0], dtype=torch.int64)
    kv_state = torch.randn(1, c * r, c * d, generator=gen)
    score_state = torch.randn(1, c * r, c * d, generator=gen)
    inputs = (x, w_kv, w_score, ape, cu, past, kv_state, score_state)
    result = official_golden(*inputs, r=r, c=c, safe_capacity=True)

    kv = torch.nn.functional.linear(x.float(), w_kv.float())
    score = torch.nn.functional.linear(x.float(), w_score.float()) + ape.repeat(2, 1)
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
    torch.testing.assert_close(result["compressed"][:2], expected)
    for token in range(4):
        torch.testing.assert_close(result["kv_state_out"][0, token], kv[token])
        torch.testing.assert_close(result["score_state_out"][0, token], score[token])


def test_r2_overlap_continuation_matches_full_prefill():
    h, d, r, c = 8, 4, 2, 2
    gen = torch.Generator().manual_seed(11)
    x = torch.randn(5, h, dtype=torch.bfloat16, generator=gen)
    w_kv = torch.randn(c * d, h, dtype=torch.bfloat16, generator=gen)
    w_score = torch.randn(c * d, h, dtype=torch.bfloat16, generator=gen)
    ape = torch.randn(r, c * d, generator=gen)
    state_k = torch.randn(1, c * r, c * d, generator=gen)
    state_s = torch.randn(1, c * r, c * d, generator=gen)
    full = official_golden(
        x,
        w_kv,
        w_score,
        ape,
        torch.tensor([0, 5], dtype=torch.int32),
        torch.zeros(1, dtype=torch.int64),
        state_k,
        state_s,
        r=r,
        c=c,
        safe_capacity=True,
    )
    first = official_golden(
        x[:2],
        w_kv,
        w_score,
        ape,
        torch.tensor([0, 2], dtype=torch.int32),
        torch.zeros(1, dtype=torch.int64),
        state_k,
        state_s,
        r=r,
        c=c,
        safe_capacity=True,
    )
    second = official_golden(
        x[2:],
        w_kv,
        w_score,
        ape,
        torch.tensor([0, 3], dtype=torch.int32),
        first["processed_lens_out"],
        first["kv_state_out"],
        first["score_state_out"],
        r=r,
        c=c,
        safe_capacity=True,
    )
    assert full["out_cu_seqlens"].tolist() == [0, 2]
    assert first["out_cu_seqlens"].tolist() == [0, 1]
    assert second["out_cu_seqlens"].tolist() == [0, 1]
    torch.testing.assert_close(first["compressed"][:1], full["compressed"][:1])
    torch.testing.assert_close(second["compressed"][:1], full["compressed"][1:2])
    torch.testing.assert_close(second["kv_state_out"], full["kv_state_out"])
    torch.testing.assert_close(second["score_state_out"], full["score_state_out"])
    assert second["processed_lens_out"].tolist() == [5]
    # Token 4 lands on slot 0 and replaces the initial ring value.
    assert not torch.equal(second["kv_state_out"][0, 0], state_k[0, 0])


def test_empty_sequence_and_huge_history_metadata():
    h, d, r, c = 32, 8, 2, 2
    x, weights = torch.zeros(5, h, dtype=torch.bfloat16), torch.zeros(c * d, h, dtype=torch.bfloat16)
    cu = torch.tensor([0, 0, 1, 5], dtype=torch.int32)
    past = torch.tensor([2**53 + 3, 3, 7], dtype=torch.int64)
    inputs = (x, weights, weights, torch.zeros(r, c * d), cu, past, torch.ones(3, c * r, c * d), torch.zeros(3, c * r, c * d))
    result = official_golden(*inputs, r=r, c=c, safe_capacity=True)
    assert result["out_cu_seqlens"].tolist() == [0, 0, 1, 3]
    assert result["processed_lens_out"].tolist() == [2**53 + 3, 4, 11]
    torch.testing.assert_close(result["compressed"][:3], torch.tensor([0.75, 0.75, 0.25])[:, None].expand(3, d), rtol=0, atol=0)
    compare_outputs(result, result, inputs, r=r, c=c)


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
    expected = official_golden(*(cpu[name] for name in INPUT_NAMES), r=r, c=c, safe_capacity=True)
    inputs = [cpu[name].to(npu_device) for name in INPUT_NAMES]
    prepared = prepare_compressor(*inputs, r=r, c=c, D=d)
    for _ in range(2):
        actual = prepared()
        torch.npu.synchronize()
        compare_outputs(actual, expected, [cpu[name] for name in INPUT_NAMES], r=r, c=c)
    for name, value in zip(INPUT_NAMES, inputs):
        assert torch.equal(value.cpu().view(torch.uint8), cpu[name].view(torch.uint8))


def test_same_addresses_metadata_and_state_continuation(npu_device, tmp_path):
    from examples.ascend.compressor.fwd import prepare_compressor

    case = dict(id="continuity", T=5, N=1, H=4096, D=128, r=2, c=2, lengths=[5], past=[2**53 + 6])
    cpu, _ = make_inputs(torch, case, 77, tmp_path)
    inputs = [cpu[name].to(npu_device) for name in INPUT_NAMES]
    prepared = prepare_compressor(*inputs, r=2, c=2, D=128)
    counts = []
    for _ in range(2):
        expected = official_golden(*(cpu[name] for name in INPUT_NAMES), r=2, c=2, safe_capacity=True)
        actual = prepared()
        torch.npu.synchronize()
        compare_outputs(actual, expected, [cpu[name] for name in INPUT_NAMES], r=2, c=2)
        counts.append(int(actual["out_cu_seqlens"][-1].cpu()))
        for index, source, target in [
            (5, "processed_lens", "processed_lens_out"),
            (6, "kv_state", "kv_state_out"),
            (7, "score_state", "score_state_out"),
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
    cfg = fwd.Config(t, n, 4096, d, r, c)
    observations = []

    def compilation(config):
        assert config == cfg

        def projection(*args):
            assert len(args) == 5
            assert tuple(args[3].shape) == (cfg.splits, t, cfg.width)

        def state(*args):
            assert len(args) == 13
            assert tuple(args[7].shape) == (t, cfg.width)
            assert (args[0].untyped_storage().data_ptr() == args[7].untyped_storage().data_ptr()) == (cfg.splits == 1)
            observations.append(int(args[4].value[0]))

        def pool(*args):
            assert len(args) == (9 if cfg.splits == 1 else 8)
            assert args[2] is inputs[3 if cfg.splits == 1 else 4]

        return dict(projection=projection, reduce_state=state, pool=pool)

    monkeypatch.setattr(fwd, "compile_compressor", compilation)
    shapes = [(t, 4096), (cfg.width, 4096), (cfg.width, 4096), (r, cfg.width), (n + 1,), (n,), (n, c * r, cfg.width), (n, c * r, cfg.width)]
    types = [torch.bfloat16] * 3 + [torch.float32, torch.int32, torch.int64, torch.float32, torch.float32]
    inputs = [Tensor(torch.zeros(shape, dtype=dtype)) for shape, dtype in zip(shapes, types)]
    prepared = fwd.prepare_compressor(*inputs, r=r, c=c, D=d)
    prepared()
    inputs[5].value.fill_(5)
    prepared()
    assert observations == [0, 5]
    expected = 2 * cfg.splits * t * cfg.width * 4
    if cfg.splits != 1:
        expected += 2 * t * cfg.width * 4
    assert prepared.scratch_bytes == expected
