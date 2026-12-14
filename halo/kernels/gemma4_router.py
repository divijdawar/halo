"""Fused Triton kernels for Gemma 4 routing: post-projection softmax -> top-k -> renorm -> per-expert-scale.

Eliminates ~35 tiny launches per layer and replaces the contended ``per_expert_scale[top_k_index]`` atomic backward
with an atomic-free persistent block reduction."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.kernels.fused_gemma4_norms import gemma4_fused_modules_enabled

_MAX_FUSED_EXPERTS = 256
_MAX_FUSED_TOP_K = 32
_BWD_PERSISTENT_CTAS = 128

_warmed_router_keys: set[tuple] = set()


@triton.jit(do_not_specialize=["n_rows"])
def _router_post_proj_fwd_kernel(
    scores_ptr,
    pes_ptr,
    probs_ptr,
    topk_weights_ptr,
    topk_norm_ptr,
    topk_idx_ptr,
    n_rows,
    NUM_EXPERTS: tl.constexpr,
    E_PAD: tl.constexpr,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    WRITE_PROBS: tl.constexpr,
):
    """Fused fp32 softmax -> exact lowest-index tie-broken top-k -> renorm -> ``* per_expert_scale[idx]``."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    e = tl.arange(0, E_PAD)
    in_e = e < NUM_EXPERTS
    z = tl.load(scores_ptr + row * NUM_EXPERTS + e, mask=in_e, other=-float("inf")).to(tl.float32)
    m = tl.max(z, axis=0)
    ex = tl.where(in_e, tl.exp(z - m), 0.0)
    probs = ex / tl.sum(ex, axis=0)
    if WRITE_PROBS:
        tl.store(probs_ptr + row * NUM_EXPERTS + e, probs, mask=in_e)

    work = tl.where(in_e, probs, -1.0)
    k_offs = tl.arange(0, K_PAD)
    topk_vals = tl.zeros((K_PAD,), dtype=tl.float32)
    topk_idxs = tl.zeros((K_PAD,), dtype=tl.int32)
    topk_sum = tl.full((), 0.0, dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        val = tl.max(work, axis=0)
        idx = tl.min(tl.where(work == val, e, E_PAD), axis=0)
        work = tl.where(e == idx, -1.0, work)
        topk_sum += val
        is_k = k_offs == k
        topk_vals = tl.where(is_k, val, topk_vals)
        topk_idxs = tl.where(is_k, idx, topk_idxs)

    k_mask = k_offs < TOP_K
    normed_w = topk_vals / topk_sum
    safe_idx = tl.minimum(topk_idxs, NUM_EXPERTS - 1)
    pes = tl.load(pes_ptr + safe_idx, mask=k_mask, other=0.0).to(tl.float32)
    out_w = normed_w * pes
    row_k = row * TOP_K + k_offs
    tl.store(topk_norm_ptr + row_k, normed_w, mask=k_mask)
    tl.store(topk_weights_ptr + row_k, out_w, mask=k_mask)
    tl.store(topk_idx_ptr + row_k, safe_idx.to(tl.int64), mask=k_mask)


@triton.jit(do_not_specialize=["n_rows", "n_ctas", "compute_dscores", "compute_dpes"])
def _router_post_proj_bwd_kernel(
    grad_w_ptr,
    topk_norm_ptr,
    topk_idx_ptr,
    pes_ptr,
    grad_scores_ptr,
    dpes_partial_ptr,
    n_rows,
    n_ctas,
    compute_dscores,
    compute_dpes,
    NUM_EXPERTS: tl.constexpr,
    E_PAD: tl.constexpr,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
):
    """Atomic-free persistent backward for ``softmax -> topk -> renorm -> * per_expert_scale[idx]``.

    Since ``w_norm = softmax(z_topk)`` is scale-invariant in the full softmax denominator, ``dL/dz_e`` vanishes
    outside the top-k indices and equals ``w_norm_k * (u_k - <u, w_norm>)`` at ``e = idx_k``.
    """
    pid = tl.program_id(0).to(tl.int64)
    e = tl.arange(0, E_PAD)
    in_e = e < NUM_EXPERTS
    k_offs = tl.arange(0, K_PAD)
    k_mask = k_offs < TOP_K
    out_ty = grad_scores_ptr.dtype.element_ty

    dpes_acc = tl.zeros((E_PAD,), dtype=tl.float32)
    row = pid
    while row < n_rows:
        row_k = row * TOP_K + k_offs
        g = tl.load(grad_w_ptr + row_k, mask=k_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        wn = tl.load(topk_norm_ptr + row_k, mask=k_mask, other=0.0, eviction_policy="evict_first")
        idx = tl.load(topk_idx_ptr + row_k, mask=k_mask, other=0, eviction_policy="evict_first").to(tl.int32)
        safe_idx = tl.minimum(idx, NUM_EXPERTS - 1)
        match = (e[:, None] == safe_idx[None, :]) & k_mask[None, :]

        if compute_dpes:
            dpes_k = g * wn
            dpes_acc += tl.sum(tl.where(match, dpes_k[None, :], 0.0), axis=1)

        if compute_dscores:
            s_k = tl.load(pes_ptr + safe_idx, mask=k_mask, other=0.0).to(tl.float32)
            u = g * s_k
            dot = tl.sum(tl.where(k_mask, u * wn, 0.0), axis=0)
            dz_k = wn * (u - dot)
            dz_row = tl.sum(tl.where(match, dz_k[None, :], 0.0), axis=1)
            tl.store(grad_scores_ptr + row * NUM_EXPERTS + e, dz_row.to(out_ty), mask=in_e)

        row += n_ctas

    if compute_dpes:
        tl.store(dpes_partial_ptr + pid * NUM_EXPERTS + e, dpes_acc, mask=in_e)


class _FusedRouterPostProj(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        expert_scores: torch.Tensor,
        per_expert_scale: torch.Tensor,
        top_k: int,
        return_probs: bool,
    ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
        n_rows, num_experts = expert_scores.shape
        scores_c = expert_scores.contiguous()
        pes_c = per_expert_scale.contiguous()
        device = scores_c.device
        probs = torch.empty((n_rows, num_experts), dtype=torch.float32, device=device) if return_probs else None
        topk_weights = torch.empty((n_rows, top_k), dtype=torch.float32, device=device)
        topk_norm = torch.empty((n_rows, top_k), dtype=torch.float32, device=device)
        topk_idx = torch.empty((n_rows, top_k), dtype=torch.long, device=device)

        if n_rows > 0:
            e_pad = triton.next_power_of_2(num_experts)
            k_pad = triton.next_power_of_2(top_k)
            _router_post_proj_fwd_kernel[(n_rows,)](
                scores_c,
                pes_c,
                probs if probs is not None else topk_weights,
                topk_weights,
                topk_norm,
                topk_idx,
                n_rows,
                NUM_EXPERTS=num_experts,
                E_PAD=e_pad,
                TOP_K=top_k,
                K_PAD=k_pad,
                WRITE_PROBS=return_probs,
                num_warps=4 if e_pad >= 128 else 2,
            )

        ctx.save_for_backward(
            topk_norm,
            topk_idx,
            pes_c,
            probs if return_probs else None,
        )
        ctx.scores_shape = (n_rows, num_experts)
        ctx.scores_dtype = scores_c.dtype
        ctx.top_k = top_k
        ctx.mark_non_differentiable(topk_idx)
        ctx.set_materialize_grads(False)
        return probs, topk_weights, topk_idx

    @staticmethod
    def backward(ctx, grad_probs: torch.Tensor | None, grad_weights: torch.Tensor | None, _grad_idx):
        topk_norm, topk_idx, pes_c, probs = ctx.saved_tensors
        n_rows, num_experts = ctx.scores_shape
        needs_scores, needs_pes = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not (needs_scores or needs_pes) or (grad_weights is None and grad_probs is None):
            return None, None, None, None

        device = topk_norm.device
        if n_rows == 0:
            ds = torch.zeros((0, num_experts), dtype=ctx.scores_dtype, device=device) if needs_scores else None
            dp = torch.zeros_like(pes_c) if needs_pes else None
            return ds, dp, None, None

        grad_scores = None
        grad_pes = None
        if grad_weights is not None:
            gw_c = grad_weights.contiguous()
            n_ctas = min(n_rows, _BWD_PERSISTENT_CTAS)
            e_pad = triton.next_power_of_2(num_experts)
            k_pad = triton.next_power_of_2(ctx.top_k)
            if needs_scores:
                grad_scores = torch.empty((n_rows, num_experts), dtype=ctx.scores_dtype, device=device)
            dpes_partial = (
                torch.empty((n_ctas, num_experts), dtype=torch.float32, device=device)
                if needs_pes
                else torch.empty(0, dtype=torch.float32, device=device)
            )
            grad_scores_buf = (
                grad_scores if grad_scores is not None else torch.empty(0, dtype=ctx.scores_dtype, device=device)
            )
            _router_post_proj_bwd_kernel[(n_ctas,)](
                gw_c,
                topk_norm,
                topk_idx,
                pes_c,
                grad_scores_buf,
                dpes_partial,
                n_rows,
                n_ctas,
                int(needs_scores),
                int(needs_pes),
                NUM_EXPERTS=num_experts,
                E_PAD=e_pad,
                TOP_K=ctx.top_k,
                K_PAD=k_pad,
                num_warps=4,
            )
            if needs_pes:
                grad_pes = dpes_partial.sum(dim=0).to(pes_c.dtype)

        if grad_probs is not None and needs_scores:
            assert probs is not None
            gp = grad_probs.float()
            ds_probs = (probs * (gp - (gp * probs).sum(dim=-1, keepdim=True))).to(ctx.scores_dtype)
            grad_scores = ds_probs if grad_scores is None else (grad_scores + ds_probs)

        if grad_pes is None and needs_pes:
            grad_pes = torch.zeros_like(pes_c)

        return grad_scores, grad_pes, None, None


def fused_router_post_proj(
    expert_scores: torch.Tensor,
    per_expert_scale: torch.Tensor,
    top_k: int,
    *,
    return_probs: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """``softmax(fp32) -> topk -> renorm -> * per_expert_scale[idx]`` in one Triton launch on CUDA."""
    num_experts = expert_scores.shape[-1]
    if (
        expert_scores.is_cuda
        and gemma4_fused_modules_enabled()
        and 1 <= num_experts <= _MAX_FUSED_EXPERTS
        and 1 <= top_k <= min(num_experts, _MAX_FUSED_TOP_K)
    ):
        return _FusedRouterPostProj.apply(expert_scores, per_expert_scale, top_k, return_probs)
    probs = F.softmax(expert_scores, dim=-1, dtype=torch.float32)
    top_k_weights, top_k_index = torch.topk(probs, k=top_k, dim=-1)
    top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)
    top_k_weights = top_k_weights * per_expert_scale[top_k_index]
    return (probs if return_probs else None), top_k_weights, top_k_index


def warm_gemma4_router_kernels(
    num_experts: int,
    top_k: int,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    """Precompile router Triton kernels forward+backward ahead of training so no rank compiles mid-step."""
    if not (device.type == "cuda" and gemma4_fused_modules_enabled()):
        return
    if num_experts > _MAX_FUSED_EXPERTS or top_k > _MAX_FUSED_TOP_K:
        return
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (num_experts, top_k, dtype, dev_idx)
    if key in _warmed_router_keys:
        return
    _warmed_router_keys.add(key)
    with (
        torch.inference_mode(False),
        torch.enable_grad(),
        torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
    ):
        for return_probs in (False, True):
            scores = torch.zeros((4, num_experts), device=device, dtype=dtype, requires_grad=True)
            pes = torch.ones((num_experts,), device=device, dtype=dtype, requires_grad=True)
            _, w, _ = fused_router_post_proj(scores, pes, top_k, return_probs=return_probs)
            torch.autograd.grad(w.sum(), (scores, pes))
