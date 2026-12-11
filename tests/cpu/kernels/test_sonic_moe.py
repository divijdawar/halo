"""CPU tests for SonicMoE: fp64 adjoint backward parity, edge cases (empty experts, empty dispatch, strided and
broadcast grads, frozen input subsets), and eligibility / env-flag contracts."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from halo.distributed.expert_parallel.moe_layer.compute import EPExpertComputeMixin
from halo.kernels import fused_glu
from halo.kernels.fused_glu import GluCombine
from halo.kernels.moe_permute import build_inv_map
from halo.kernels.sonic_moe import (
    _QUACK_CLUSTER_M,
    _QUACK_CLUSTER_N,
    _QUACK_LARGE_GATHER_SWIZZLE,
    _QUACK_MAX_SWIZZLE,
    _QUACK_SMALL_TILE_M,
    _QUACK_TILE_M,
    _QUACK_TILE_N,
    _alloc_ragged_rows,
    _build_cu_seqlens,
    _build_padded_a_idx,
    _quack_run_role,
    _uses_quack_gather,
    is_sonic_moe_supported,
    sonic_moe_enabled,
    sonic_moe_ffn,
)

_COMBINES = (
    GluCombine.gelu_tanh(),
    GluCombine.silu(),
    GluCombine.clamped_silu(limit=7.0, clamp_activated=False),
    GluCombine.clamped_silu(limit=7.0, clamp_activated=True),
    GluCombine.gptoss(alpha=1.702, limit=7.0),
)


def _reference_moe(recv_x, gate_up_proj, down_proj, offs, sorted_token_idx, sorted_weights, combine):
    """Naive fp64 per-expert forward + ``index_add`` unpermute, the ground-truth reference."""
    n_tokens, hidden = recv_x.shape
    x_sorted = recv_x.index_select(0, sorted_token_idx)
    outs = []
    start = 0
    for expert in range(gate_up_proj.shape[0]):
        end = int(offs[expert])
        if end > start:
            z = x_sorted[start:end] @ gate_up_proj[expert]
            h = combine.packed(z)
            outs.append(h @ down_proj[expert])
        start = end
    if not outs:
        return torch.zeros((n_tokens, hidden), dtype=recv_x.dtype)
    y = torch.cat(outs, dim=0) * sorted_weights.unsqueeze(-1)
    out = torch.zeros((n_tokens, hidden), dtype=recv_x.dtype)
    return out.index_add(0, sorted_token_idx, y)


def _build_routing(counts, n_tokens, top_k, seed=0):
    generator = torch.Generator().manual_seed(seed)
    n_sorted = sum(counts)
    slots = torch.arange(n_tokens, dtype=torch.long).repeat_interleave(top_k)
    sorted_token_idx = slots[torch.randperm(slots.numel(), generator=generator)[:n_sorted]]
    offs = torch.cumsum(torch.tensor(counts, dtype=torch.int32), dim=0)
    inv_map = build_inv_map(sorted_token_idx, n_tokens, top_k)
    return sorted_token_idx, offs, inv_map


@pytest.mark.parametrize("combine", _COMBINES, ids=lambda c: c.name)
def test_fp64_adjoint_forward_and_backward_match_naive_reference(combine):
    """Covers skewed counts with interior and trailing empty experts across every supported GLU combine."""
    torch.manual_seed(7)
    counts = (5, 0, 11, 3, 0, 7, 0)
    n_tokens, top_k, hidden, intermediate = 9, 4, 16, 12
    sorted_token_idx, offs, inv_map = _build_routing(counts, n_tokens, top_k, seed=3)
    n_sorted = sum(counts)

    x0 = torch.randn(n_tokens, hidden, dtype=torch.float64) * 0.4
    w1_0 = torch.randn(len(counts), hidden, 2 * intermediate, dtype=torch.float64) * 0.2
    w2_0 = torch.randn(len(counts), intermediate, hidden, dtype=torch.float64) * 0.2
    s0 = torch.rand(n_sorted, dtype=torch.float64)
    grad_out = torch.randn(n_tokens, hidden, dtype=torch.float64)

    x, w1, w2, s = (t.clone().requires_grad_(True) for t in (x0, w1_0, w2_0, s0))
    out = sonic_moe_ffn(x, w1, w2, offs, sorted_token_idx, s, inv_map, combine)
    out.backward(grad_out)

    rx, rw1, rw2, rs = (t.clone().requires_grad_(True) for t in (x0, w1_0, w2_0, s0))
    ref = _reference_moe(rx, rw1, rw2, offs, sorted_token_idx, rs, combine)
    ref.backward(grad_out)

    for label, got, want in (
        ("out", out, ref),
        ("dx", x.grad, rx.grad),
        ("dw1", w1.grad, rw1.grad),
        ("dw2", w2.grad, rw2.grad),
        ("dweights", s.grad, rs.grad),
    ):
        diff = (got - want).abs().max().item()
        assert diff < 1e-12, f"{combine.name}/{label}: max diff {diff:.3e}"
    # Empty experts must receive exact zero weight gradients.
    for expert, count in enumerate(counts):
        if count == 0:
            assert w1.grad[expert].abs().max().item() == 0.0
            assert w2.grad[expert].abs().max().item() == 0.0


def test_empty_dispatch_returns_zero_output_and_zero_grads():
    counts = (0, 0, 0, 0)
    n_tokens, top_k, hidden, intermediate = 6, 4, 16, 8
    sorted_token_idx, offs, inv_map = _build_routing(counts, n_tokens, top_k)

    x = torch.randn(n_tokens, hidden, dtype=torch.float64, requires_grad=True)
    w1 = torch.randn(len(counts), hidden, 2 * intermediate, dtype=torch.float64, requires_grad=True)
    w2 = torch.randn(len(counts), intermediate, hidden, dtype=torch.float64, requires_grad=True)
    s = torch.empty(0, dtype=torch.float64, requires_grad=True)

    out = sonic_moe_ffn(x, w1, w2, offs, sorted_token_idx, s, inv_map, GluCombine.gelu_tanh())
    assert out.shape == (n_tokens, hidden)
    assert out.abs().max().item() == 0.0
    out.sum().backward()

    assert x.grad is not None and x.grad.abs().max().item() == 0.0
    assert w1.grad is not None and w1.grad.shape == w1.shape and w1.grad.abs().max().item() == 0.0
    assert w2.grad is not None and w2.grad.shape == w2.shape and w2.grad.abs().max().item() == 0.0
    assert s.grad is not None and s.grad.shape == s.shape


def test_strided_and_broadcast_grads_match_reference():
    torch.manual_seed(11)
    counts = (4, 6, 2)
    n_tokens, top_k, hidden, intermediate = 5, 4, 16, 8
    sorted_token_idx, offs, inv_map = _build_routing(counts, n_tokens, top_k, seed=5)
    n_sorted = sum(counts)

    x0 = torch.randn(n_tokens, hidden, dtype=torch.float64)
    w1_0 = torch.randn(len(counts), hidden, 2 * intermediate, dtype=torch.float64) * 0.2
    w2_0 = torch.randn(len(counts), intermediate, hidden, dtype=torch.float64) * 0.2
    s0 = torch.rand(n_sorted, dtype=torch.float64)

    padded_grad = torch.randn(n_tokens, hidden + 12, dtype=torch.float64)[:, :hidden]
    assert padded_grad.stride() == (hidden + 12, 1)

    for grad in (padded_grad, torch.ones(1, 1, dtype=torch.float64).expand(n_tokens, hidden)):
        x, w1, w2, s = (t.clone().requires_grad_(True) for t in (x0, w1_0, w2_0, s0))
        sonic_moe_ffn(x, w1, w2, offs, sorted_token_idx, s, inv_map, GluCombine.gelu_tanh()).backward(grad)
        rx, rw1, rw2, rs = (t.clone().requires_grad_(True) for t in (x0, w1_0, w2_0, s0))
        _reference_moe(rx, rw1, rw2, offs, sorted_token_idx, rs, GluCombine.gelu_tanh()).backward(grad)
        for got, want in ((x.grad, rx.grad), (w1.grad, rw1.grad), (w2.grad, rw2.grad), (s.grad, rs.grad)):
            assert (got - want).abs().max().item() < 1e-12


@pytest.mark.parametrize(
    ("req_x", "req_w1", "req_w2", "req_s"),
    [
        (True, False, False, False),
        (False, False, True, False),
        (False, True, False, False),
        (False, False, False, True),
        (True, True, True, False),
    ],
)
def test_frozen_input_subsets_produce_exact_grads_only_for_trainable_inputs(req_x, req_w1, req_w2, req_s):
    torch.manual_seed(13)
    counts = (3, 5, 4)
    n_tokens, top_k, hidden, intermediate = 6, 4, 16, 8
    sorted_token_idx, offs, inv_map = _build_routing(counts, n_tokens, top_k, seed=9)
    n_sorted = sum(counts)

    x0 = torch.randn(n_tokens, hidden, dtype=torch.float64)
    w1_0 = torch.randn(len(counts), hidden, 2 * intermediate, dtype=torch.float64) * 0.2
    w2_0 = torch.randn(len(counts), intermediate, hidden, dtype=torch.float64) * 0.2
    s0 = torch.rand(n_sorted, dtype=torch.float64)
    grad_out = torch.randn(n_tokens, hidden, dtype=torch.float64)

    x = x0.clone().requires_grad_(req_x)
    w1 = w1_0.clone().requires_grad_(req_w1)
    w2 = w2_0.clone().requires_grad_(req_w2)
    s = s0.clone().requires_grad_(req_s)
    sonic_moe_ffn(x, w1, w2, offs, sorted_token_idx, s, inv_map, GluCombine.gelu_tanh()).backward(grad_out)

    rx = x0.clone().requires_grad_(req_x)
    rw1 = w1_0.clone().requires_grad_(req_w1)
    rw2 = w2_0.clone().requires_grad_(req_w2)
    rs = s0.clone().requires_grad_(req_s)
    _reference_moe(rx, rw1, rw2, offs, sorted_token_idx, rs, GluCombine.gelu_tanh()).backward(grad_out)

    for req, tensor, ref_tensor in ((req_x, x, rx), (req_w1, w1, rw1), (req_w2, w2, rw2), (req_s, s, rs)):
        if req:
            assert tensor.grad is not None and (tensor.grad - ref_tensor.grad).abs().max().item() < 1e-12
        else:
            assert tensor.grad is None


def test_env_flag_and_support_predicate(monkeypatch):
    monkeypatch.delenv("HALO_SONIC_MOE", raising=False)
    assert sonic_moe_enabled() is True
    monkeypatch.setenv("HALO_SONIC_MOE", "0")
    assert sonic_moe_enabled() is False

    assert is_sonic_moe_supported(torch.device("cpu"), torch.bfloat16, GluCombine.gelu_tanh()) is False
    with patch("halo.kernels.sonic_moe.supports_grouped_mm", return_value=True):
        cuda = torch.device("cuda:0")
        assert is_sonic_moe_supported(cuda, torch.bfloat16, GluCombine.gelu_tanh()) is True
        assert is_sonic_moe_supported(cuda, torch.float16, GluCombine.silu()) is True
        assert is_sonic_moe_supported(cuda, torch.float32, GluCombine.gelu_tanh()) is False
        assert is_sonic_moe_supported(cuda, torch.bfloat16, None) is False


def _make_eligible_layer(cls=EPExpertComputeMixin):
    layer = cls()
    layer._use_grouped_mm = True
    layer.gate_up_proj = torch.empty(0)
    layer._lowp = None
    layer._expert_lora_attrs = frozenset()
    layer._fused_glu_mul = GluCombine.gelu_tanh()
    return layer


def test_ep_expert_compute_sonic_moe_eligibility(monkeypatch):
    monkeypatch.delenv("HALO_SONIC_MOE", raising=False)
    monkeypatch.setattr(fused_glu, "_FUSED_GLU_ENABLED", True)
    assert _make_eligible_layer()._is_sonic_moe_eligible() is True

    monkeypatch.setenv("HALO_SONIC_MOE", "0")
    assert _make_eligible_layer()._is_sonic_moe_eligible() is False
    monkeypatch.delenv("HALO_SONIC_MOE", raising=False)

    monkeypatch.setattr(fused_glu, "_FUSED_GLU_ENABLED", False)
    assert _make_eligible_layer()._is_sonic_moe_eligible() is False
    monkeypatch.setattr(fused_glu, "_FUSED_GLU_ENABLED", True)

    no_grouped = _make_eligible_layer()
    no_grouped._use_grouped_mm = False
    assert no_grouped._is_sonic_moe_eligible() is False

    separate_glu = _make_eligible_layer()
    del separate_glu.gate_up_proj
    assert separate_glu._is_sonic_moe_eligible() is False

    lowp_layer = _make_eligible_layer()
    lowp_layer._lowp = SimpleNamespace(enabled=True)
    assert lowp_layer._is_sonic_moe_eligible() is False

    lora_layer = _make_eligible_layer()
    lora_layer._expert_lora_attrs = frozenset({"gate_up_proj"})
    assert lora_layer._is_sonic_moe_eligible() is False

    biased_layer = _make_eligible_layer()
    biased_layer.gate_up_proj_bias = torch.empty(0)
    assert biased_layer._is_sonic_moe_eligible() is False

    no_combine = _make_eligible_layer()
    no_combine._fused_glu_mul = None
    assert no_combine._is_sonic_moe_eligible() is False

    for method in ("_grouped_expert_ffn", "_glu_ffn", "_expert_base_proj", "_expert_proj"):
        sub_cls = type(f"Override_{method}", (EPExpertComputeMixin,), {method: lambda self, *a, **kw: None})
        assert _make_eligible_layer(sub_cls)._is_sonic_moe_eligible() is False


def test_quack_gather_predicate_and_cu_seqlens():
    offs = torch.tensor([3, 3, 10, 15], dtype=torch.int32)
    cu = _build_cu_seqlens(offs)
    assert cu.dtype == torch.int32 and cu.tolist() == [0, 3, 3, 10, 15]

    idx = torch.tensor([2, 0, 5, 1], dtype=torch.long)
    padded = _build_padded_a_idx(idx)
    assert padded.dtype == torch.int32 and padded.shape == (4,) and padded.is_contiguous()
    assert padded.tolist() == [2, 0, 5, 1]
    assert padded.untyped_storage().nbytes() >= (4 + _QUACK_TILE_M) * 4

    x_cpu = torch.empty((4, 16), dtype=torch.bfloat16)
    w1_cpu = torch.empty((2, 16, 32), dtype=torch.bfloat16)
    w2_cpu = torch.empty((2, 16, 16), dtype=torch.bfloat16)
    assert _uses_quack_gather(x_cpu, w1_cpu, w2_cpu) is False

    fake_x = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16, device=torch.device("cuda:0"), shape=(4, 16))
    fake_w1 = SimpleNamespace(shape=(2, 16, 32))
    fake_w2 = SimpleNamespace(shape=(2, 16, 16))
    with (
        patch("halo.kernels.sonic_moe.torch.cuda.get_device_capability", return_value=(10, 0)),
        patch("halo.kernels.sonic_moe._quack_gemm_ops", return_value=(object(), object())),
    ):
        assert _uses_quack_gather(fake_x, fake_w1, fake_w2) is True
        unaligned_x = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16, device=torch.device("cuda:0"), shape=(4, 12))
        assert _uses_quack_gather(unaligned_x, fake_w1, fake_w2) is False
    with (
        patch("halo.kernels.sonic_moe.torch.cuda.get_device_capability", return_value=(9, 0)),
        patch("halo.kernels.sonic_moe._quack_gemm_ops", return_value=(object(), object())),
    ):
        assert _uses_quack_gather(fake_x, fake_w1, fake_w2) is False
    with (
        patch("halo.kernels.sonic_moe.torch.cuda.get_device_capability", return_value=(10, 0)),
        patch("halo.kernels.sonic_moe._quack_gemm_ops", return_value=None),
    ):
        assert _uses_quack_gather(fake_x, fake_w1, fake_w2) is False


def test_quack_run_role_reuses_plan_across_varying_shapes(monkeypatch):
    monkeypatch.setattr("halo.kernels.sonic_moe._quack_plan_cache", {})
    dispatches: list[tuple] = []
    replays: list[tuple] = []
    fake_plan = object()

    def fake_dispatch(*args, **kwargs):
        dispatches.append((args, kwargs))
        return fake_plan

    def fake_replay(*args, **kwargs):
        replays.append((args, kwargs))

    with patch("halo.kernels.sonic_moe._quack_gemm_ops", return_value=(fake_dispatch, fake_replay)):
        a1 = torch.empty((16, 32), dtype=torch.bfloat16)
        b = torch.empty((4, 64, 32), dtype=torch.bfloat16)
        d1 = torch.empty((20, 64), dtype=torch.bfloat16)
        cu = torch.tensor([0, 5, 10, 15, 20], dtype=torch.int32)
        idx1 = torch.zeros(20, dtype=torch.int32)
        _quack_run_role("fwd_w1", a1, b, d1, cu_seqlens_m=cu, a_idx=idx1)

        a2 = torch.empty((29, 32), dtype=torch.bfloat16)
        d2 = torch.empty((43, 64), dtype=torch.bfloat16)
        idx2 = torch.zeros(43, dtype=torch.int32)
        _quack_run_role("fwd_w1", a2, b, d2, cu_seqlens_m=cu, a_idx=idx2)

        # Large-M tier (257..1024 rows/expert) dispatches 256x256 sw=8 and replays across shape changes.
        d3 = torch.empty((2048, 64), dtype=torch.bfloat16)
        idx3 = torch.zeros(2048, dtype=torch.int32)
        _quack_run_role("fwd_w1", a1, b, d3, cu_seqlens_m=cu, a_idx=idx3)
        d4 = torch.empty((2500, 64), dtype=torch.bfloat16)
        idx4 = torch.zeros(2500, dtype=torch.int32)
        _quack_run_role("fwd_w1", a2, b, d4, cu_seqlens_m=cu, a_idx=idx4)

        # Very-large-M fwd_w1 tier (> 1024 rows/expert) dispatches 256x256 sw=1 and replays across shape changes.
        d5 = torch.empty((5000, 64), dtype=torch.bfloat16)
        idx5 = torch.zeros(5000, dtype=torch.int32)
        _quack_run_role("fwd_w1", a1, b, d5, cu_seqlens_m=cu, a_idx=idx5)
        d6 = torch.empty((6000, 64), dtype=torch.bfloat16)
        idx6 = torch.zeros(6000, dtype=torch.int32)
        _quack_run_role("fwd_w1", a2, b, d6, cu_seqlens_m=cu, a_idx=idx6)

    assert len(dispatches) == 3
    assert len(replays) == 3
    assert dispatches[0][0][5:9] == (_QUACK_SMALL_TILE_M, _QUACK_TILE_N, _QUACK_CLUSTER_M, _QUACK_CLUSTER_N)
    assert dispatches[0][1]["max_swizzle_size"] == _QUACK_MAX_SWIZZLE
    assert dispatches[1][0][5:9] == (_QUACK_TILE_M, _QUACK_TILE_N, _QUACK_CLUSTER_M, _QUACK_CLUSTER_N)
    assert dispatches[1][1]["max_swizzle_size"] == _QUACK_MAX_SWIZZLE
    assert dispatches[2][0][5:9] == (_QUACK_TILE_M, _QUACK_TILE_N, _QUACK_CLUSTER_M, _QUACK_CLUSTER_N)
    assert dispatches[2][1]["max_swizzle_size"] == _QUACK_LARGE_GATHER_SWIZZLE
    assert all(r[0][0] is fake_plan for r in replays)


def test_alloc_ragged_rows_handles_empty_and_cpu_shapes():
    for shape in ((0, 8), (4, 16), (17, 32)):
        out = _alloc_ragged_rows(*shape, device=torch.device("cpu"), dtype=torch.bfloat16)
        assert out.shape == shape and out.dtype == torch.bfloat16 and out.is_contiguous()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
