#!/usr/bin/env python
"""GPU unit tests for deferred expert gradient division and the fused multi-tensor gradient norm kernel."""

from __future__ import annotations

from unittest.mock import patch

import torch
import torch.nn as nn

from halo.kernels.fused_grad_norm import _MAX_STAGING_ENTRIES, _TABLE_SIZE, fused_grad_norm_sq
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.parallelism.grad_clipping import clip_coefficient
from tests.common.harness import gpu_test_main, record_check


def _fp64_norm_sq(shards: list[torch.Tensor]) -> torch.Tensor:
    return sum(
        (t.double().pow(2).sum() for t in shards if t.numel() > 0), torch.zeros((), device="cuda", dtype=torch.float64)
    )


def _foreach_ref_norm_sq(shards: list[torch.Tensor]) -> torch.Tensor:
    non_empty = [t for t in shards if t.numel() > 0]
    if not non_empty:
        return torch.zeros((), device="cuda", dtype=torch.float32)
    norms = torch._foreach_norm(non_empty, dtype=torch.float32)
    return torch.linalg.vector_norm(torch.stack(norms)).pow(2)


def _check_fused_grad_norm_sq_shapes(dtype: torch.dtype) -> None:
    torch.manual_seed(123)
    shapes = [
        (1,),
        (7,),
        (16,),
        (17,),
        (2816,),
        (4095,),
        (4096,),
        (4097,),
        (64, 2816),
        (128, 704),
        (16, 2816, 1408),
    ]
    shards = [(torch.randn(s, device="cuda", dtype=torch.float32) * 0.1).to(dtype) for s in shapes]
    shards.append(torch.empty(0, device="cuda", dtype=dtype))

    got = fused_grad_norm_sq(shards, device=torch.device("cuda"))
    ref_fp64 = _fp64_norm_sq(shards).float()
    ref_foreach = _foreach_ref_norm_sq(shards)

    assert got.shape == () and got.dtype == torch.float32 and got.is_cuda
    torch.testing.assert_close(got, ref_fp64, rtol=5e-5, atol=1e-5)
    torch.testing.assert_close(got, ref_foreach, rtol=5e-5, atol=1e-5)


def test_fused_grad_norm_sq_multi_chunk_mixed_dtypes_unaligned_and_fallback():
    torch.manual_seed(456)
    # > _TABLE_SIZE (512) bf16 tensors forces multiple kernel chunks, plus fp32, unaligned slices, and non-contiguous.
    bf16_shards = [
        torch.randn(1024 + (i % 73), device="cuda", dtype=torch.bfloat16) * 0.05 for i in range(_TABLE_SIZE + 37)
    ]
    fp32_shards = [torch.randn(2048 + i, device="cuda", dtype=torch.float32) * 0.05 for i in range(15)]
    unaligned = [torch.randn(4099, device="cuda", dtype=torch.bfloat16)[1:] for _ in range(4)]
    assert all(t.data_ptr() % 16 != 0 for t in unaligned), "premise: exercise ALL_ALIGNED=False path"
    non_contig = [torch.randn(37, 29, device="cuda", dtype=torch.bfloat16).t()]
    shards = bf16_shards + fp32_shards + unaligned + non_contig

    got = fused_grad_norm_sq(shards, device=torch.device("cuda"))
    ref_fp64 = _fp64_norm_sq(shards).float()
    torch.testing.assert_close(got, ref_fp64, rtol=5e-5, atol=1e-4)


def test_fused_grad_norm_sq_nan_inf_determinism_burst_and_no_sync():
    torch.manual_seed(789)
    shards = [torch.randn(64, 2816, device="cuda", dtype=torch.bfloat16) * 0.1 for _ in range(32)]

    with patch.object(torch.Tensor, "item", side_effect=AssertionError("host sync forbidden")):
        outputs = [fused_grad_norm_sq(shards, device=torch.device("cuda")) for _ in range(_MAX_STAGING_ENTRIES + 8)]

    torch.cuda.synchronize()
    ref_fp64 = _fp64_norm_sq(shards).float()
    first = outputs[0]
    torch.testing.assert_close(first, ref_fp64, rtol=5e-5, atol=1e-4)
    for out in outputs[1:]:
        assert torch.equal(out, first), "fused_grad_norm_sq must be bit-for-bit deterministic across calls"

    # NaN and Inf propagation
    nan_t = torch.ones(8192, device="cuda", dtype=torch.bfloat16)
    nan_t[5003] = float("nan")
    assert torch.isnan(fused_grad_norm_sq([shards[0], nan_t], device=torch.device("cuda")))

    inf_t = torch.ones(8192, device="cuda", dtype=torch.bfloat16)
    inf_t[4097] = float("-inf")
    inf_out = fused_grad_norm_sq([shards[0], inf_t], device=torch.device("cuda"))
    assert torch.isinf(inf_out) and inf_out > 0


def _check_adamw_bf16_deferred_expert_div(divisor: int, with_clip: bool) -> None:
    torch.manual_seed(2026)
    # Mix bf16 experts (some divisible by 16, one tail shape), bf16 dense, and fp32 router params.
    specs = [
        ("experts.0.gate_up", (4, 256, 128), torch.bfloat16, True),
        ("experts.1.down", (4, 128, 256), torch.bfloat16, True),
        ("experts.2.tail", (3, 17, 19), torch.bfloat16, True),
        ("dense.0.q_proj", (256, 256), torch.bfloat16, False),
        ("dense.1.norm", (257,), torch.bfloat16, False),
        ("router.0.weight", (128, 256), torch.float32, False),
    ]

    ref_params: list[tuple[str, nn.Parameter]] = []
    def_params: list[tuple[str, nn.Parameter]] = []
    ref_experts: list[nn.Parameter] = []
    def_experts: list[nn.Parameter] = []

    for name, shape, dtype, is_expert in specs:
        w = (torch.randn(shape, device="cuda", dtype=torch.float32) * 0.2).to(dtype)
        p_r = nn.Parameter(w.clone())
        p_d = nn.Parameter(w.clone())
        ref_params.append((name, p_r))
        def_params.append((name, p_d))
        if is_expert:
            ref_experts.append(p_r)
            def_experts.append(p_d)

    opt_ref = AdamWBF16(ref_params, lr=1e-3, use_triton=True)
    opt_def = AdamWBF16(def_params, lr=1e-3, use_triton=True)
    expert_ids = frozenset(id(p) for p in def_experts)

    for step in range(3):
        for (_, p_r), (_, p_d) in zip(ref_params, def_params, strict=True):
            g = (torch.randn(p_r.shape, device="cuda", dtype=torch.float32) * (1.5 + step)).to(p_r.dtype)
            p_r.grad = g.clone()
            p_d.grad = g.clone()

        for p in ref_experts:
            p.grad.div_(divisor)
        opt_def.defer_param_grad_scale(expert_ids, 1.0 / divisor)

        if with_clip:
            clip_scale = clip_coefficient(0.75, torch.tensor(4.3 + step, device="cuda", dtype=torch.float32))
            opt_ref.defer_grad_scale(clip_scale)
            opt_def.defer_grad_scale(clip_scale)

        opt_ref.step()
        opt_def.step()

        for (name, p_r), (_, p_d) in zip(ref_params, def_params, strict=True):
            assert torch.equal(p_d.detach(), p_r.detach()), f"weight mismatch on {name} at step {step}"
            assert torch.equal(opt_def.state[p_d]["exp_avg"], opt_ref.state[p_r]["exp_avg"]), (
                f"exp_avg mismatch on {name} at step {step}"
            )
            assert torch.equal(opt_def.state[p_d]["exp_avg_sq"], opt_ref.state[p_r]["exp_avg_sq"]), (
                f"exp_avg_sq mismatch on {name} at step {step}"
            )


@gpu_test_main(exact_world_size=1, prefix="fused_grad_norm_and_deferred_div", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for label, dtype in (("bf16", torch.bfloat16), ("fp16", torch.float16), ("fp32", torch.float32)):
        record_check(checks, f"grad_norm_shapes[{label}]", lambda d=dtype: _check_fused_grad_norm_sq_shapes(d))
    record_check(
        checks, "grad_norm_multi_chunk_mixed", test_fused_grad_norm_sq_multi_chunk_mixed_dtypes_unaligned_and_fallback
    )
    record_check(
        checks, "grad_norm_nan_inf_burst_no_sync", test_fused_grad_norm_sq_nan_inf_determinism_burst_and_no_sync
    )
    for divisor in (2, 4, 8):
        for with_clip in (False, True):
            tag = "clip" if with_clip else "noclip"
            record_check(
                checks,
                f"adamw_deferred_div[d={divisor},{tag}]",
                lambda div=divisor, clip=with_clip: _check_adamw_bf16_deferred_expert_div(div, clip),
            )
    return {"checks": checks}


if __name__ == "__main__":
    run()
