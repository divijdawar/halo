#!/usr/bin/env python3
"""CPU unit tests for optimizations #3 (deferred expert gradient division) and #4 (fused multi-tensor grad norm):
- ``_defer_or_divide_expert_grads`` deferral eligibility, zero-token rank safety, power-of-2 guard, and fallbacks
- ``GradientClippingMixin._compute_global_grad_norm`` scaling of deferred expert squared norm per ``(state, step)``
- ``AdamWBF16.defer_param_grad_scale`` bit-exactness with in-place ``grad.div_(divisor)`` (bf16 & fp32, with/without clip)
- ``fused_grad_norm_sq`` / ``local_grad_norm_sq`` CPU behavior, edge cases, and zero host-sync guarantee
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from halo.kernels.fused_grad_norm import fused_grad_norm_sq
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin, clip_coefficient, local_grad_norm_sq
from halo.trainers.parallelism.grad_sync import _defer_or_divide_expert_grads


def _make_params(
    *, dtype: torch.dtype, seed: int = 0, zero_token_expert: bool = False
) -> tuple[list[tuple[str, nn.Parameter]], list[nn.Parameter], list[nn.Parameter]]:
    gen = torch.Generator().manual_seed(seed)
    experts = [nn.Parameter(torch.randn(16, 8, generator=gen).to(dtype)) for _ in range(2)]
    dense = [nn.Parameter(torch.randn(12, 8, generator=gen).to(dtype)) for _ in range(2)]
    for i, p in enumerate(experts):
        if zero_token_expert and i == 1:
            p.grad = None
        else:
            p.grad = (torch.randn(p.shape, generator=gen) * 3.0).to(dtype)
    for p in dense:
        p.grad = (torch.randn(p.shape, generator=gen) * 2.5).to(dtype)
    named = [(f"experts.{i}.w", p) for i, p in enumerate(experts)] + [(f"dense.{i}.w", p) for i, p in enumerate(dense)]
    return named, experts, dense


@pytest.mark.parametrize("divisor", (2, 4, 8))
@pytest.mark.parametrize("wrapped", (False, True), ids=("direct", "accelerate_wrapped"))
def test_defer_or_divide_expert_grads_defers_for_adamw_bf16_power_of_two(divisor: int, wrapped: bool):
    named, experts, _dense = _make_params(dtype=torch.bfloat16, zero_token_expert=True)
    opt = AdamWBF16(named, lr=1e-2, use_triton=False)
    trainer_opt = SimpleNamespace(optimizer=opt) if wrapped else opt
    state = SimpleNamespace(global_step=7)
    trainer = SimpleNamespace(optimizer=trainer_opt, state=state)
    grad0_before = experts[0].grad.clone()

    _defer_or_divide_expert_grads(trainer, experts, divisor, foreach=False)

    assert torch.equal(experts[0].grad, grad0_before), "deferred path must leave expert grads untouched in place"
    assert experts[1].grad is None, "zero-token expert keeps grad=None"
    assert trainer._deferred_expert_divisor_step == (state, 7, divisor)
    assert opt._param_grad_scales == (frozenset(id(p) for p in experts), 1.0 / divisor)


@pytest.mark.parametrize("foreach", (False, True))
def test_defer_or_divide_expert_grads_falls_back_when_ineligible(foreach: bool):
    # 1) divisor == 1 -> no-op
    named, experts, _ = _make_params(dtype=torch.bfloat16)
    opt = AdamWBF16(named, lr=1e-2, use_triton=False)
    trainer = SimpleNamespace(optimizer=opt, state=SimpleNamespace(global_step=0))
    grad0_before = experts[0].grad.clone()
    _defer_or_divide_expert_grads(trainer, experts, 1, foreach=foreach)
    assert torch.equal(experts[0].grad, grad0_before)
    assert trainer._deferred_expert_divisor_step is None
    assert opt._param_grad_scales is None

    # 2) Non-power-of-2 divisor (3) -> in-place divide so bf16 reciprocal cast does not bias grads
    named, experts, _ = _make_params(dtype=torch.bfloat16)
    opt = AdamWBF16(named, lr=1e-2, use_triton=False)
    trainer = SimpleNamespace(optimizer=opt, state=SimpleNamespace(global_step=1))
    expected = experts[0].grad.clone().div_(3)
    _defer_or_divide_expert_grads(trainer, experts, 3, foreach=foreach)
    assert trainer._deferred_expert_divisor_step is None
    assert opt._param_grad_scales is None
    torch.testing.assert_close(experts[0].grad, expected, rtol=1e-2, atol=1e-2)

    # 3) Missing trainer.state -> in-place divide so _compute_global_grad_norm cannot lose track of step
    named, experts, _ = _make_params(dtype=torch.bfloat16)
    opt = AdamWBF16(named, lr=1e-2, use_triton=False)
    trainer = SimpleNamespace(optimizer=opt)
    expected = experts[0].grad.clone().div_(2)
    _defer_or_divide_expert_grads(trainer, experts, 2, foreach=foreach)
    assert trainer._deferred_expert_divisor_step is None
    assert opt._param_grad_scales is None
    assert torch.equal(experts[0].grad, expected)

    # 4) Non-deferring optimizer (SGD) -> in-place divide
    named, experts, _ = _make_params(dtype=torch.bfloat16)
    sgd = torch.optim.SGD([p for _, p in named], lr=1e-2)
    trainer = SimpleNamespace(optimizer=sgd, state=SimpleNamespace(global_step=2))
    expected = experts[0].grad.clone().div_(2)
    _defer_or_divide_expert_grads(trainer, experts, 2, foreach=foreach)
    assert trainer._deferred_expert_divisor_step is None
    assert torch.equal(experts[0].grad, expected)

    # 5) AdamWBF16 missing one expert parameter -> in-place divide
    named, experts, dense = _make_params(dtype=torch.bfloat16)
    partial_opt = AdamWBF16([("experts.0.w", experts[0]), ("dense.0.w", dense[0])], lr=1e-2, use_triton=False)
    trainer = SimpleNamespace(optimizer=partial_opt, state=SimpleNamespace(global_step=3))
    expected = experts[0].grad.clone().div_(2)
    _defer_or_divide_expert_grads(trainer, experts, 2, foreach=foreach)
    assert trainer._deferred_expert_divisor_step is None
    assert partial_opt._param_grad_scales is None
    assert torch.equal(experts[0].grad, expected)


def test_compute_global_grad_norm_scales_deferred_expert_bucket_only_on_matching_step():
    named, experts, dense = _make_params(dtype=torch.float32, seed=11)
    all_params = experts + dense
    expert_ids = {id(p) for p in experts}
    state = SimpleNamespace(global_step=5)

    class _NormHost(GradientClippingMixin):
        def __init__(self):
            self._device_mesh = None
            self._fsdp_wrapped = False
            self._pp_chain_group = None
            self._ep_config = SimpleNamespace(expert_tp_size=1, expert_tp_group=None, dispatch_ep_group=None)
            self.state = state
            self._deferred_expert_divisor_step = None

        def _get_sharded_expert_param_ids(self):
            return expert_ids

        def _tp_sharded_plain_param_ids(self):
            return set()

    host = _NormHost()
    divisor = 4
    with patch("halo.trainers.parallelism.grad_clipping.current_device", return_value=torch.device("cpu")):
        # Unscaled reference norm when experts are divided by 4 in place.
        expected_sq = sum((p.grad.float() / divisor).pow(2).sum() for p in experts) + sum(
            p.grad.float().pow(2).sum() for p in dense
        )
        expected_norm = expected_sq.sqrt()
        undivided_norm = sum(p.grad.float().pow(2).sum() for p in all_params).sqrt()

        host._deferred_expert_divisor_step = (state, 5, divisor)
        got_norm = host._compute_global_grad_norm(all_params)
        torch.testing.assert_close(got_norm, expected_norm, rtol=1e-6, atol=1e-6)

        # Next step must NOT reuse step 5's deferred divisor.
        state.global_step = 6
        got_next = host._compute_global_grad_norm(all_params)
        torch.testing.assert_close(got_next, undivided_norm, rtol=1e-6, atol=1e-6)

        # A fresh TrainerState with global_step=5 must NOT match by integer alone.
        host.state = SimpleNamespace(global_step=5)
        got_fresh = host._compute_global_grad_norm(all_params)
        torch.testing.assert_close(got_fresh, undivided_norm, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float32), ids=("bf16", "fp32"))
@pytest.mark.parametrize("with_clip", (False, True), ids=("noclip", "clip"))
@pytest.mark.parametrize("divisor", (2, 8))
def test_adamw_bf16_deferred_param_scale_matches_inplace_div_bit_for_bit(
    dtype: torch.dtype, with_clip: bool, divisor: int
):
    named_ref, exp_ref, dense_ref = _make_params(dtype=dtype, seed=42)
    named_def, exp_def, dense_def = _make_params(dtype=dtype, seed=42)
    opt_ref = AdamWBF16(named_ref, lr=1e-2, use_triton=False)
    opt_def = AdamWBF16(named_def, lr=1e-2, use_triton=False)

    clip_scale = clip_coefficient(0.5, torch.tensor(3.7, dtype=torch.float32))
    expert_ids = frozenset(id(p) for p in exp_def)

    for step_idx in range(2):
        if step_idx > 0:
            gen = torch.Generator().manual_seed(100 + step_idx)
            for p_r, p_d in zip(exp_ref + dense_ref, exp_def + dense_def, strict=True):
                g = (torch.randn(p_r.shape, generator=gen) * 2.0).to(dtype)
                p_r.grad = g.clone()
                p_d.grad = g.clone()

        for p in exp_ref:
            p.grad.div_(divisor)
        opt_def.defer_param_grad_scale(expert_ids, 1.0 / divisor)
        if with_clip:
            opt_ref.defer_grad_scale(clip_scale)
            opt_def.defer_grad_scale(clip_scale)

        opt_ref.step()
        opt_def.step()

        assert opt_def._param_grad_scales is None, "step() must consume _param_grad_scales"
        for p_r, p_d in zip(exp_ref + dense_ref, exp_def + dense_def, strict=True):
            assert torch.equal(p_d.detach(), p_r.detach())
            assert torch.equal(opt_def.state[p_d]["exp_avg"], opt_ref.state[p_r]["exp_avg"])
            assert torch.equal(opt_def.state[p_d]["exp_avg_sq"], opt_ref.state[p_r]["exp_avg_sq"])

    # zero_grad() clears any pending deferred scales so discarded grads never affect a later step.
    opt_def.defer_param_grad_scale(expert_ids, 0.5)
    opt_def.defer_grad_scale(clip_scale)
    opt_def.zero_grad()
    assert opt_def._param_grad_scales is None
    assert opt_def._grad_scale is None


def test_fused_grad_norm_sq_cpu_edges_and_no_host_sync():
    cpu = torch.device("cpu")
    empty = local_grad_norm_sq([], device=cpu)
    assert empty.shape == () and empty.dtype == torch.float32 and empty.item() == 0.0

    zeros_only = local_grad_norm_sq([torch.empty(0, dtype=torch.bfloat16)], device=cpu)
    assert zeros_only.shape == () and zeros_only.item() == 0.0

    gen = torch.Generator().manual_seed(9)
    t_bf16 = torch.randn(17, 13, generator=gen).bfloat16()
    t_noncontig = torch.randn(11, 19, generator=gen).t()
    t_fp32 = torch.randn(31, generator=gen)
    shards = [t_bf16, torch.empty(0), t_noncontig, t_fp32]

    expected = sum(t.float().pow(2).sum() for t in shards if t.numel() > 0)
    with patch.object(torch.Tensor, "item", side_effect=AssertionError("host sync forbidden")):
        got = fused_grad_norm_sq(shards, device=cpu)
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)

    nan_out = fused_grad_norm_sq([torch.tensor([1.0, float("nan")])], device=cpu)
    assert torch.isnan(nan_out)
    inf_out = fused_grad_norm_sq([torch.tensor([1.0, float("-inf")])], device=cpu)
    assert torch.isinf(inf_out) and inf_out > 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
