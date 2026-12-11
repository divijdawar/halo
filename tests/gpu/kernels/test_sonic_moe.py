#!/usr/bin/env python
"""SonicMoE fused expert FFN GPU tests: bf16/fp16 numerics against an fp64 reference across activations and edge cases,
zero mid-step Triton recompiles after warmup, and peak activation-memory savings on Gemma 4's EP2 shape.
"""

import torch

from halo.hardware import supports_grouped_mm
from halo.kernels import sonic_moe
from halo.kernels.expert_gemm import expert_gemm
from halo.kernels.fused_glu import GluCombine
from halo.kernels.moe_permute import MoEGatherPermute, MoEWeightedUnpermute, build_inv_map
from halo.kernels.sonic_moe import sonic_moe_ffn, warm_sonic_moe_kernels
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err, max_abs_rel_err

_COMBINES = (
    GluCombine.gelu_tanh(),
    GluCombine.silu(),
    GluCombine.clamped_silu(limit=7.0, clamp_activated=False),
    GluCombine.clamped_silu(limit=7.0, clamp_activated=True),
    GluCombine.gptoss(alpha=1.702, limit=7.0),
)
# Tight bf16 / fp16 tolerances against the fp64 grouped reference over 2-GEMM + GLU FFN blocks.
_DTYPE_TOLS = ((torch.bfloat16, 4e-2, 2e-2), (torch.float16, 2e-2, 1e-2))


def _reference_moe_fp64(recv_x, gate_up_proj, down_proj, offs, sorted_token_idx, sorted_weights, combine):
    """Exact fp64 per-expert forward + ``index_add`` unpermute."""
    x_sorted = recv_x.index_select(0, sorted_token_idx)
    outs = []
    start = 0
    for expert in range(gate_up_proj.shape[0]):
        end = int(offs[expert])
        if end > start:
            h = combine.packed(x_sorted[start:end] @ gate_up_proj[expert])
            outs.append(h @ down_proj[expert])
        start = end
    if not outs:
        return torch.zeros((recv_x.shape[0], down_proj.shape[-1]), device=recv_x.device, dtype=recv_x.dtype)
    y = torch.cat(outs, dim=0) * sorted_weights.unsqueeze(-1)
    out = torch.zeros((recv_x.shape[0], down_proj.shape[-1]), device=recv_x.device, dtype=recv_x.dtype)
    return out.index_add(0, sorted_token_idx, y)


def _routing_from_counts(counts: tuple[int, ...], n_tokens: int, top_k: int, seed: int):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    n_sorted = sum(counts)
    slots = torch.arange(n_tokens, device="cuda", dtype=torch.long).repeat_interleave(top_k)
    sorted_token_idx = slots[torch.randperm(slots.numel(), generator=gen, device="cuda")[:n_sorted]]
    offs = torch.cumsum(torch.tensor(counts, device="cuda", dtype=torch.int32), dim=0)
    inv_map = build_inv_map(sorted_token_idx, n_tokens, top_k)
    return sorted_token_idx, offs, inv_map


def _check_against_fp64(
    n_tokens: int,
    counts: tuple[int, ...],
    hidden: int,
    intermediate: int,
    top_k: int,
    combine: GluCombine,
    dtype: torch.dtype,
    max_tol: float,
    fro_tol: float,
    *,
    grad_stride_pad: int = 0,
    broadcast_grad: bool = False,
    seed: int = 0,
):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    sorted_token_idx, offs, inv_map = _routing_from_counts(counts, n_tokens, top_k, seed=seed + 1)
    n_sorted = sum(counts)

    x0 = (torch.randn((n_tokens, hidden), generator=gen, device="cuda", dtype=dtype) * 0.25).contiguous()
    w1_0 = (
        torch.randn((len(counts), hidden, 2 * intermediate), generator=gen, device="cuda", dtype=dtype) * 0.1
    ).contiguous()
    w2_0 = (
        torch.randn((len(counts), intermediate, hidden), generator=gen, device="cuda", dtype=dtype) * 0.1
    ).contiguous()
    s0 = torch.rand((n_sorted,), generator=gen, device="cuda", dtype=dtype).contiguous()
    if broadcast_grad:
        grad = torch.ones((1, 1), device="cuda", dtype=dtype).expand(n_tokens, hidden)
    elif grad_stride_pad:
        grad = torch.randn((n_tokens, hidden + grad_stride_pad), generator=gen, device="cuda", dtype=dtype)[:, :hidden]
    else:
        grad = torch.randn((n_tokens, hidden), generator=gen, device="cuda", dtype=dtype)

    x, w1, w2, s = (t.clone().requires_grad_(True) for t in (x0, w1_0, w2_0, s0))
    out = sonic_moe_ffn(x, w1, w2, offs, sorted_token_idx, s, inv_map, combine)
    out.backward(grad)

    rx, rw1, rw2, rs = (t.double().requires_grad_(True) for t in (x0, w1_0, w2_0, s0))
    ref = _reference_moe_fp64(rx, rw1, rw2, offs, sorted_token_idx, rs, combine)
    ref.backward(grad.double())

    for label, got, want in (
        ("out", out, ref),
        ("dx", x.grad, rx.grad),
        ("dw1", w1.grad, rw1.grad),
        ("dw2", w2.grad, rw2.grad),
        ("dweights", s.grad, rs.grad),
    ):
        assert max_abs_rel_err(got, want) < max_tol, (
            f"{combine.name}/{dtype}/{label}: max {max_abs_rel_err(got, want)}"
        )
        assert fro_rel_err(got, want) < fro_tol, f"{combine.name}/{dtype}/{label}: fro {fro_rel_err(got, want)}"
    for expert, count in enumerate(counts):
        if count == 0:
            assert w1.grad[expert].abs().max().item() == 0.0
            assert w2.grad[expert].abs().max().item() == 0.0


def test_gemma4_shape_bf16_matches_fp64():
    """Gemma 4 EP2 dimensions (E=64, H=2816, I=704, top_k=8, gelu_tanh) with skewed counts and empty experts."""
    counts = tuple(0 if i in (0, 7, 31, 63) else 16 + (i * 7) % 48 for i in range(64))
    n_tokens = (sum(counts) + 7) // 8 + 32
    _check_against_fp64(n_tokens, counts, 2816, 704, 8, GluCombine.gelu_tanh(), torch.bfloat16, 4e-2, 2e-2, seed=42)


def test_all_activations_and_dtypes():
    counts = (17, 0, 33, 9, 0, 21, 0)
    for dtype, max_tol, fro_tol in _DTYPE_TOLS:
        for idx, combine in enumerate(_COMBINES):
            _check_against_fp64(24, counts, 256, 128, 4, combine, dtype, max_tol, fro_tol, seed=10 + idx)


def test_multi_tile_intermediate_matches_fp64():
    """Intermediate width beyond ``_BLOCK_I_MAX`` (the looped multi-tile GLU backward, including non-power-of-2 tail
    masking at ``intermediate=1536``) matches the fp64 reference."""
    counts = (13, 0, 29, 7)
    for idx, combine in enumerate((GluCombine.gelu_tanh(), GluCombine.silu())):
        _check_against_fp64(24, counts, 256, 1536, 4, combine, torch.bfloat16, 4e-2, 2e-2, seed=30 + idx)


def test_strided_and_broadcast_grads():
    counts = (19, 0, 27, 13)
    _check_against_fp64(
        20, counts, 256, 128, 4, GluCombine.gelu_tanh(), torch.bfloat16, 4e-2, 2e-2, grad_stride_pad=64, seed=7
    )
    _check_against_fp64(
        20, counts, 256, 128, 4, GluCombine.gelu_tanh(), torch.bfloat16, 4e-2, 2e-2, broadcast_grad=True, seed=8
    )


def test_empty_dispatch():
    counts = (0, 0, 0, 0)
    sorted_token_idx, offs, inv_map = _routing_from_counts(counts, 16, 4, seed=0)
    x = torch.randn((16, 128), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w1 = torch.randn((4, 128, 256), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w2 = torch.randn((4, 128, 128), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    s = torch.empty(0, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    out = sonic_moe_ffn(x, w1, w2, offs, sorted_token_idx, s, inv_map, GluCombine.gelu_tanh())
    assert out.shape == (16, 128) and out.abs().max().item() == 0.0
    out.sum().backward()
    for t in (x, w1, w2):
        assert t.grad is not None and t.grad.abs().max().item() == 0.0
    assert s.grad is not None and s.grad.shape == (0,)


def test_frozen_input_subsets():
    counts = (11, 15, 0, 9)
    sorted_token_idx, offs, inv_map = _routing_from_counts(counts, 16, 4, seed=5)
    n_sorted = sum(counts)
    x0 = torch.randn((16, 128), device="cuda", dtype=torch.bfloat16) * 0.25
    w1_0 = torch.randn((4, 128, 256), device="cuda", dtype=torch.bfloat16) * 0.1
    w2_0 = torch.randn((4, 128, 128), device="cuda", dtype=torch.bfloat16) * 0.1
    s0 = torch.rand((n_sorted,), device="cuda", dtype=torch.bfloat16)
    grad = torch.randn((16, 128), device="cuda", dtype=torch.bfloat16)

    for req_x, req_w1, req_w2, req_s in (
        (True, True, True, False),
        (False, False, True, False),
        (False, True, False, False),
        (True, False, False, False),
    ):
        x = x0.clone().requires_grad_(req_x)
        w1 = w1_0.clone().requires_grad_(req_w1)
        w2 = w2_0.clone().requires_grad_(req_w2)
        s = s0.clone().requires_grad_(req_s)
        sonic_moe_ffn(x, w1, w2, offs, sorted_token_idx, s, inv_map, GluCombine.gelu_tanh()).backward(grad)
        rx = x0.double().requires_grad_(req_x)
        rw1 = w1_0.double().requires_grad_(req_w1)
        rw2 = w2_0.double().requires_grad_(req_w2)
        rs = s0.double().requires_grad_(req_s)
        _reference_moe_fp64(rx, rw1, rw2, offs, sorted_token_idx, rs, GluCombine.gelu_tanh()).backward(grad.double())
        for req, got_t, want_t in ((req_x, x, rx), (req_w1, w1, rw1), (req_w2, w2, rw2), (req_s, s, rs)):
            if req:
                assert got_t.grad is not None and fro_rel_err(got_t.grad, want_t.grad) < 2e-2
            else:
                assert got_t.grad is None


def test_warmup_prevents_mid_step_triton_compiles():
    """After ``warm_sonic_moe_kernels``, varying dispatch sizes, DeepEP grad row strides and frozen expert weights
    (attention-only LoRA: ``compute_h_weighted=False, compute_dz=True``) must trigger zero new Triton compilations
    and zero new Quack plans."""
    kernel = sonic_moe._sonic_glu_bwd_grad_w_kernel
    combine = GluCombine.gelu_tanh()
    device = torch.device("cuda")
    kernel.device_caches.clear()
    sonic_moe._quack_plan_cache.clear()
    sonic_moe._warmed_keys.clear()
    warm_sonic_moe_kernels(4, 256, 128, 4, combine, device, torch.bfloat16)
    warm_count = len(kernel.device_caches[torch.cuda.current_device()][0])
    assert warm_count > 0
    warm_plans = len(sonic_moe._quack_plan_cache)

    # (n_tokens, grad_pad, req_s, req_experts): req_experts=False freezes w1/w2, as in attention-only LoRA runs.
    cases = (
        (7, 0, True, True),
        (19, 64, True, True),
        (65, 128, False, True),
        (3, 16, False, True),
        (11, 0, False, False),
        (23, 64, True, False),
    )
    for n_tokens, pad, req_s, req_experts in cases:
        sorted_token_idx, offs, inv_map = _routing_from_counts((n_tokens, 0, n_tokens, n_tokens), n_tokens, 4, seed=1)
        x = torch.randn((n_tokens, 256), device=device, dtype=torch.bfloat16, requires_grad=True)
        w1 = torch.randn((4, 256, 256), device=device, dtype=torch.bfloat16, requires_grad=req_experts)
        w2 = torch.randn((4, 128, 256), device=device, dtype=torch.bfloat16, requires_grad=req_experts)
        s = torch.rand((sorted_token_idx.numel(),), device=device, dtype=torch.bfloat16, requires_grad=req_s)
        grad = torch.randn((n_tokens, 256 + pad), device=device, dtype=torch.bfloat16)[:, :256]
        sonic_moe_ffn(x, w1, w2, offs, sorted_token_idx, s, inv_map, combine).backward(grad)
        assert x.grad is not None  # dz path ran even with frozen experts
        if not req_experts:
            assert w1.grad is None and w2.grad is None
    assert len(kernel.device_caches[torch.cuda.current_device()][0]) == warm_count, "mid-step recompile detected"
    assert len(sonic_moe._quack_plan_cache) == warm_plans, "mid-step Quack plan build detected"


def test_peak_activation_memory_savings_gemma4_ep2():
    """On Gemma 4 EP2 (4096 tokens, E=64, H=2816, I=704, top_k=8), SonicMoE drops ``sorted_tokens``, ``act_out`` and
    ``expert_out`` from the saved-tensor set, cutting per-layer saved activations by >=65% and 8-layer peak extra
    fwd+bwd memory by >=35%."""
    device, dtype = torch.device("cuda"), torch.bfloat16
    n_tokens, experts, hidden, intermediate, top_k = 4096, 64, 2816, 704, 8
    combine = GluCombine.gelu_tanh()
    per_expert = (n_tokens * top_k) // experts
    counts = (per_expert,) * experts
    sorted_token_idx, offs, inv_map = _routing_from_counts(counts, n_tokens, top_k, seed=0)
    n_sorted = sum(counts)

    x = torch.randn((n_tokens, hidden), device=device, dtype=dtype, requires_grad=True)
    w1 = (torch.randn((experts, hidden, 2 * intermediate), device=device, dtype=dtype) * 0.02).requires_grad_(True)
    w2 = (torch.randn((experts, intermediate, hidden), device=device, dtype=dtype) * 0.02).requires_grad_(True)
    s = torch.rand((n_sorted,), device=device, dtype=dtype, requires_grad=True)
    grad = torch.randn((n_tokens, hidden), device=device, dtype=dtype)

    def measure(fn, n_layers: int) -> tuple[int, int]:
        for p in (x, w1, w2, s):
            p.grad = None
        h = x
        for _ in range(n_layers):
            h = fn(h)
        h.backward(grad)  # warmup allocations
        del h
        for p in (x, w1, w2, s):
            p.grad = None
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        h = x
        for _ in range(n_layers):
            h = fn(h)
        torch.cuda.synchronize()
        saved = torch.cuda.memory_allocated() - base
        h.backward(grad)
        del h
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - base
        return saved, peak

    def baseline(inp: torch.Tensor) -> torch.Tensor:
        sorted_x = MoEGatherPermute.apply(inp, sorted_token_idx, inv_map)
        y = expert_gemm(combine.packed(expert_gemm(sorted_x, w1, offs=offs)), w2, offs=offs)
        return MoEWeightedUnpermute.apply(y.contiguous(), s, sorted_token_idx, inv_map)

    def sonic(inp: torch.Tensor) -> torch.Tensor:
        return sonic_moe_ffn(inp, w1, w2, offs, sorted_token_idx, s, inv_map, combine)

    base_saved, _ = measure(baseline, n_layers=1)
    sonic_saved, _ = measure(sonic, n_layers=1)
    saved_reduction = 1.0 - sonic_saved / base_saved
    assert saved_reduction >= 0.65, (
        f"expected >=65% saved-activation reduction, got {saved_reduction:.1%} ({sonic_saved} vs {base_saved})"
    )

    _, base_peak = measure(baseline, n_layers=8)
    _, sonic_peak = measure(sonic, n_layers=8)
    peak_reduction = 1.0 - sonic_peak / base_peak
    assert peak_reduction >= 0.35, (
        f"expected >=35% 8-layer peak extra memory reduction, got {peak_reduction:.1%} ({sonic_peak} vs {base_peak})"
    )


def test_large_unbalanced_gemma4_ep2_65k_sorted():
    """Large unbalanced DeepEP regime (n_sorted >= 65536 with empty, 1-token, and non-tile-multiple experts) runs
    fwd+bwd cleanly without MMU faults, produces gradients matching the ``grouped_mm`` baseline reference (the average
    expert crosses the large-gather tier threshold here), and exact zeros on empty experts."""
    device, dtype = torch.device("cuda"), torch.bfloat16
    experts, hidden, intermediate, top_k = 64, 2816, 704, 8
    counts = tuple(0 if i in (0, 15, 63) else (1 if i in (1, 32) else 900 + (i * 97) % 600) for i in range(experts))
    n_sorted = sum(counts)
    assert n_sorted >= 65536
    n_tokens = (n_sorted + top_k - 1) // top_k + 512
    sorted_token_idx, offs, inv_map = _routing_from_counts(counts, n_tokens, top_k, seed=99)

    gen = torch.Generator(device=device).manual_seed(99)
    x = (torch.randn((n_tokens, hidden), generator=gen, device=device, dtype=dtype) * 0.25).requires_grad_(True)
    w1 = (
        torch.randn((experts, hidden, 2 * intermediate), generator=gen, device=device, dtype=dtype) * 0.02
    ).requires_grad_(True)
    w2 = (
        torch.randn((experts, intermediate, hidden), generator=gen, device=device, dtype=dtype) * 0.02
    ).requires_grad_(True)
    s = torch.rand((n_sorted,), generator=gen, device=device, dtype=dtype, requires_grad=True)
    grad = torch.randn((n_tokens, hidden), generator=gen, device=device, dtype=dtype)

    out = sonic_moe_ffn(x, w1, w2, offs, sorted_token_idx, s, inv_map, GluCombine.gelu_tanh())
    out.backward(grad)
    torch.cuda.synchronize()
    for t in (out, x.grad, w1.grad, w2.grad, s.grad):
        assert t is not None and torch.isfinite(t).all()
    for empty_idx in (0, 15, 63):
        assert w1.grad[empty_idx].abs().max().item() == 0.0
        assert w2.grad[empty_idx].abs().max().item() == 0.0

    # Accuracy vs the grouped_mm baseline path: at ~65k sorted rows the average expert crosses
    # _QUACK_LARGE_GATHER_THRESHOLD, so fwd_w1 runs the tier-2 (swizzle=1) Quack plan; a silent tier bug must
    # fail here on values, not merely stay finite. Tolerance is the suite's bf16 frobenius bound vs fp64.
    combine = GluCombine.gelu_tanh()
    xr = x.detach().clone().requires_grad_(True)
    w1r = w1.detach().clone().requires_grad_(True)
    w2r = w2.detach().clone().requires_grad_(True)
    sr = s.detach().clone().requires_grad_(True)
    sorted_xr = MoEGatherPermute.apply(xr, sorted_token_idx, inv_map)
    z_ref = expert_gemm(sorted_xr, w1r, offs=offs)
    y_ref = expert_gemm(combine.packed(z_ref), w2r, offs=offs)
    ref_out = MoEWeightedUnpermute.apply(y_ref.contiguous(), sr, sorted_token_idx, inv_map)
    ref_out.backward(grad)
    for name, got, want in (
        ("out", out, ref_out),
        ("x.grad", x.grad, xr.grad),
        ("w1.grad", w1.grad, w1r.grad),
        ("w2.grad", w2.grad, w2r.grad),
        ("s.grad", s.grad, sr.grad),
    ):
        err = fro_rel_err(got, want)
        assert err < 2e-2, f"{name}: fro rel err {err:.4f} vs grouped_mm reference in the 65k tier-2 regime"


def test_determinism_and_dirty_allocator_empty_experts():
    """Rotating empty experts under dirty-allocator memory (``fill_uninitialized_memory``) must still receive exact
    zero weight gradients, and repeated deterministic runs must match bit-for-bit."""
    device, dtype = torch.device("cuda"), torch.bfloat16
    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    prev_fill = torch.utils.deterministic.fill_uninitialized_memory
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = True
    try:
        gen = torch.Generator(device=device).manual_seed(77)
        x0 = (torch.randn((24, 256), generator=gen, device=device, dtype=dtype) * 0.25).contiguous()
        w1_0 = (torch.randn((4, 256, 256), generator=gen, device=device, dtype=dtype) * 0.1).contiguous()
        w2_0 = (torch.randn((4, 128, 256), generator=gen, device=device, dtype=dtype) * 0.1).contiguous()
        grad = torch.randn((24, 256), generator=gen, device=device, dtype=dtype)
        combine = GluCombine.gelu_tanh()

        # Step 1 populates all 4 experts; step 2 rotates experts 0 and 2 to empty so reused allocator blocks are dirty.
        for step_idx, counts in enumerate(((12, 16, 10, 14), (0, 20, 0, 18))):
            sorted_token_idx, offs, inv_map = _routing_from_counts(counts, 24, 4, seed=80 + step_idx)
            s0 = torch.rand((sum(counts),), generator=gen, device=device, dtype=dtype)
            results = []
            for _ in range(2):
                x, w1, w2, s = (t.clone().requires_grad_(True) for t in (x0, w1_0, w2_0, s0))
                out = sonic_moe_ffn(x, w1, w2, offs, sorted_token_idx, s, inv_map, combine)
                out.backward(grad)
                results.append((out, x.grad, w1.grad, w2.grad, s.grad))
            for expert, count in enumerate(counts):
                if count == 0:
                    assert results[0][2][expert].abs().max().item() == 0.0
                    assert results[0][3][expert].abs().max().item() == 0.0
            for label, first, second in zip(("out", "dx", "dw1", "dw2", "ds"), results[0], results[1], strict=True):
                assert torch.equal(first, second), f"step {step_idx} {label}: non-deterministic across repeats"
    finally:
        torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)
        torch.utils.deterministic.fill_uninitialized_memory = prev_fill


@gpu_test_main(exact_world_size=1, prefix="sonic_moe", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    if not supports_grouped_mm():
        return {"checks": checks, "skipped": "grouped_mm requires SM90+"}
    record_check(checks, "gemma4_shape_bf16_matches_fp64", test_gemma4_shape_bf16_matches_fp64)
    record_check(checks, "all_activations_and_dtypes", test_all_activations_and_dtypes)
    record_check(checks, "multi_tile_intermediate_matches_fp64", test_multi_tile_intermediate_matches_fp64)
    record_check(checks, "strided_and_broadcast_grads", test_strided_and_broadcast_grads)
    record_check(checks, "empty_dispatch", test_empty_dispatch)
    record_check(checks, "frozen_input_subsets", test_frozen_input_subsets)
    record_check(checks, "warmup_prevents_mid_step_triton_compiles", test_warmup_prevents_mid_step_triton_compiles)
    record_check(checks, "peak_activation_memory_savings_gemma4_ep2", test_peak_activation_memory_savings_gemma4_ep2)
    record_check(checks, "large_unbalanced_gemma4_ep2_65k_sorted", test_large_unbalanced_gemma4_ep2_65k_sorted)
    record_check(
        checks,
        "determinism_and_dirty_allocator_empty_experts",
        test_determinism_and_dirty_allocator_empty_experts,
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
