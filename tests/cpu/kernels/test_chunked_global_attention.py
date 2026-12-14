#!/usr/bin/env python
"""CPU tests for ``halo.kernels.chunked_global_attention`` and its ``sdpa_flex_sliding`` integration.

Verifies the chunked online-softmax forward and recomputed closed-form backward in fp32/fp64 against PyTorch SDPA
over pure-PyTorch stand-ins for the CUDA Triton kernels, plus dispatch guards, interval caching, and warm-up gating.
"""

from __future__ import annotations

import weakref
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from torch.autograd.function import FunctionCtx
from torch.distributed.tensor import DTensor, Replicate
from transformers import Gemma4ForCausalLM, Gemma4TextConfig

from halo.kernels import chunked_global_attention as kernel
from halo.kernels.chunked_global_attention import (
    _LOG2E,
    _MASK_CAUSAL,
    _MASK_INTERVAL,
    chunked_global_attention,
    supports_chunked_global_attention,
    warm_chunked_global_attention_kernels,
)
from halo.models.attention import sdpa_flex_sliding
from tests.common.distributed import fake_process_group_mesh
from tests.common.fake_cuda import CudaLike
from tests.common.models import TINY_GEMMA4_WIDE_HEAD_CONFIG

EXACT_TOL = 1e-12
FP32_TOL = 1e-5


def _tile_valid_mask(
    bh: int,
    bq: int,
    bk: int,
    group: int,
    kv_heads: int,
    bh_start: int,
    q_start: int,
    k_start: int,
    mask_mode: int,
    first_k: torch.Tensor | None,
    last_k: torch.Tensor | None,
    device: torch.device,
) -> torch.Tensor:
    """Boolean ``[bh, bq * group, bk]`` validity mask matching the Triton kernel's ``MASK_MODE`` rules."""
    if mask_mode == 0:
        return torch.ones((bh, bq * group, bk), dtype=torch.bool, device=device)
    q_pos = q_start + torch.arange(bq, device=device).repeat_interleave(group)
    k_pos = k_start + torch.arange(bk, device=device)
    if mask_mode == _MASK_CAUSAL:
        return (k_pos[None, :] <= q_pos[:, None])[None].expand(bh, -1, -1)
    assert mask_mode == _MASK_INTERVAL and first_k is not None and last_k is not None
    batch_idx = (bh_start + torch.arange(bh, device=device)) // kv_heads
    first = first_k[batch_idx[:, None], q_pos[None, :]]
    last = last_k[batch_idx[:, None], q_pos[None, :]]
    return (k_pos[None, None, :] >= first[:, :, None]) & (k_pos[None, None, :] <= last[:, :, None])


def _py_online_softmax_fwd(
    scores: torch.Tensor,
    m: torch.Tensor | None,
    l_sum: torch.Tensor | None,
    alpha: torch.Tensor | None,
    lse: torch.Tensor | None,
    first_k: torch.Tensor | None,
    last_k: torch.Tensor | None,
    *,
    bq: int,
    group: int,
    kv_heads: int,
    seq_q: int,
    bh_start: int,
    q_start: int,
    k_start: int,
    scale: float,
    mask_mode: int,
    is_first_k: bool,
    single_k: bool,
    dtype: torch.dtype,
    probs_out: torch.Tensor | None = None,
) -> torch.Tensor:
    bh, rows_per_bh, bk = scores.shape
    valid = _tile_valid_mask(
        bh, bq, bk, group, kv_heads, bh_start, q_start, k_start, mask_mode, first_k, last_k, scores.device
    )
    scaled2 = torch.where(
        valid, scores * (scale * _LOG2E), torch.tensor(float("-inf"), dtype=scores.dtype, device=scores.device)
    )
    tile_max2 = scaled2.amax(dim=-1).reshape(-1)
    if single_k:
        has_valid = tile_max2 > float("-inf")
        safe_m2 = torch.where(has_valid, tile_max2, torch.zeros_like(tile_max2)).view(bh, rows_per_bh, 1)
        probs = torch.exp2(scaled2 - safe_m2)
        l_new = probs.sum(dim=-1).reshape(-1)
        valid_row = l_new > 0.0
        inv_l = torch.where(valid_row, 1.0 / torch.where(valid_row, l_new, 1.0), 0.0).view(bh, rows_per_bh, 1)
        probs = probs * inv_l
        if lse is not None:
            lse2 = torch.where(valid_row, tile_max2 + torch.log2(torch.where(valid_row, l_new, 1.0)), 0.0).view(
                bh, bq, group
            )
            lse[bh_start : bh_start + bh, q_start : q_start + bq].copy_(lse2)
    elif is_first_k:
        assert m is not None and l_sum is not None
        has_valid = tile_max2 > float("-inf")
        safe_m2 = torch.where(has_valid, tile_max2, torch.zeros_like(tile_max2)).view(bh, rows_per_bh, 1)
        probs = torch.exp2(scaled2 - safe_m2)
        l_new = probs.sum(dim=-1).reshape(-1)
        m.copy_(tile_max2)
        l_sum.copy_(l_new)
    else:
        assert m is not None and l_sum is not None and alpha is not None
        m2_old = m.clone()
        l_old = l_sum.clone()
        m2_new = torch.maximum(m2_old, tile_max2)
        has_valid = m2_new > float("-inf")
        safe_m2 = torch.where(has_valid, m2_new, torch.zeros_like(m2_new))
        old_valid = (m2_old > float("-inf")) & has_valid
        alpha_val = torch.where(old_valid, torch.exp2(torch.where(old_valid, m2_old - safe_m2, 0.0)), 0.0)
        probs = torch.exp2(scaled2 - safe_m2.view(bh, rows_per_bh, 1))
        l_new = l_old * alpha_val + probs.sum(dim=-1).reshape(-1)
        m.copy_(m2_new)
        l_sum.copy_(l_new)
        alpha.copy_(alpha_val)
    out = probs.to(dtype)
    if probs_out is not None:
        probs_out.copy_(out)
        return probs_out
    return out


def _py_finalize_fwd_out(
    o_acc: torch.Tensor,
    m: torch.Tensor,
    l_sum: torch.Tensor,
    o_out: torch.Tensor,
    lse: torch.Tensor | None,
    *,
    bq: int,
    group: int,
    kv_heads: int,
    seq_q: int,
    bh_start: int,
    q_start: int,
) -> None:
    bh, rows_per_bh, dim = o_acc.shape
    m2_v = m.view(bh, rows_per_bh)
    l_v = l_sum.view(bh, rows_per_bh)
    valid_row = l_v > 0.0
    inv_l = torch.where(valid_row, 1.0 / torch.where(valid_row, l_v, 1.0), 0.0)
    o_slice = (o_acc * inv_l.unsqueeze(-1)).to(o_out.dtype).view(bh, bq, group, dim)
    for local_bh in range(bh):
        b, kv_h = divmod(bh_start + local_bh, kv_heads)
        o_out[b, q_start : q_start + bq, kv_h * group : (kv_h + 1) * group].copy_(o_slice[local_bh])
    if lse is not None:
        lse2 = torch.where(valid_row, m2_v + torch.log2(torch.where(valid_row, l_v, 1.0)), 0.0).view(bh, bq, group)
        lse[bh_start : bh_start + bh, q_start : q_start + bq].copy_(lse2)


def _py_chunked_softmax_bwd(
    scores: torch.Tensor,
    upstream_scores: torch.Tensor | None,
    lse: torch.Tensor,
    delta: torch.Tensor | None,
    first_k: torch.Tensor | None,
    last_k: torch.Tensor | None,
    *,
    bq: int,
    group: int,
    kv_heads: int,
    seq_q: int,
    bh_start: int,
    q_start: int,
    k_start: int,
    scale: float,
    mask_mode: int,
    writes_probs: bool,
    dtype: torch.dtype,
    probs_out: torch.Tensor | None = None,
    d_scores_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    bh, rows_per_bh, bk = scores.shape
    valid = _tile_valid_mask(
        bh, bq, bk, group, kv_heads, bh_start, q_start, k_start, mask_mode, first_k, last_k, scores.device
    )
    lse2_slice = lse[bh_start : bh_start + bh, q_start : q_start + bq].reshape(bh, rows_per_bh, 1)
    probs = torch.exp2(torch.where(valid, scores * (scale * _LOG2E) - lse2_slice, float("-inf")))
    out_probs = None
    if writes_probs:
        p_cast = probs.to(dtype)
        if probs_out is not None:
            probs_out.copy_(p_cast)
            out_probs = probs_out
        else:
            out_probs = p_cast
    out_ds = None
    if upstream_scores is not None:
        assert delta is not None
        delta_slice = delta[bh_start : bh_start + bh, q_start : q_start + bq].reshape(bh, rows_per_bh, 1)
        ds_cast = (probs * (upstream_scores - delta_slice) * scale).to(dtype)
        if d_scores_out is not None:
            d_scores_out.copy_(ds_cast)
            out_ds = d_scores_out
        else:
            out_ds = ds_cast
    return out_probs, out_ds


@pytest.fixture
def cpu_primitives(monkeypatch):
    """Replace the CUDA Triton primitives with exact PyTorch stand-ins and small chunk sizes to force multi-tile."""
    monkeypatch.setattr(kernel, "_online_softmax_fwd", _py_online_softmax_fwd)
    monkeypatch.setattr(kernel, "_finalize_fwd_out", _py_finalize_fwd_out)
    monkeypatch.setattr(kernel, "_chunked_softmax_bwd", _py_chunked_softmax_bwd)
    monkeypatch.setattr(kernel, "CHUNK_Q", 16)
    monkeypatch.setattr(kernel, "CHUNK_K", 24)


def _rel_err(got: torch.Tensor, truth: torch.Tensor) -> float:
    denom = truth.double().norm().item()
    diff = (got.double() - truth.double()).norm().item()
    return diff if denom == 0.0 else diff / denom


def _sdpa_ref(q, k, v, *, scale: float, is_causal: bool, mask: torch.Tensor | None = None):
    group = q.shape[1] // k.shape[1]
    kk = k.repeat_interleave(group, dim=1)
    vv = v.repeat_interleave(group, dim=1)
    if mask is not None:
        # Handle all-masked queries explicitly as zero output (SDPA returns NaN for empty boolean rows on CPU math).
        scores = (q @ kk.transpose(-1, -2)) * scale
        scores = scores.masked_fill(~mask, float("-inf"))
        has_any = mask.any(dim=-1, keepdim=True)
        probs = torch.where(has_any, torch.softmax(scores.masked_fill(~has_any, 0.0), dim=-1), 0.0)
        return (probs @ vv).transpose(1, 2)
    return F.scaled_dot_product_attention(q, kk, vv, is_causal=is_causal, scale=scale).transpose(1, 2)


def _documents_mask(rows: list[list[int]], pad: list[int] | None = None) -> torch.Tensor:
    masks = []
    for i, lengths in enumerate(rows):
        p = 0 if pad is None else pad[i]
        doc = torch.cat([torch.full((n,), j) for j, n in enumerate(lengths)] + [torch.full((p,), -1)])
        pos = torch.arange(doc.numel())
        real = doc >= 0
        masks.append((doc[:, None] == doc[None]) & (pos[None] <= pos[:, None]) & real[:, None] & real)
    return torch.stack(masks)[:, None]


@pytest.mark.parametrize(
    ("batch", "q_len", "kv_len", "is_causal", "scale"),
    [
        (1, 67, 67, True, 1.0),
        (3, 53, 53, True, 0.125),
        (2, 48, 48, False, 0.25),
        (1, 1, 40, False, 1.0),
        (2, 12, 45, True, 1.0),
        (2, 45, 12, True, 1.0),
    ],
)
def test_unmasked_chunked_attention_is_exact_in_fp64(
    cpu_primitives, monkeypatch, batch, q_len, kv_len, is_causal, scale
):
    """Multi-chunk Q, multi-chunk K, and sub-batch bh_step=1 slicing match SDPA to fp64 precision."""
    monkeypatch.setattr(kernel, "SCRATCH_BUDGET_BYTES", 4 * 16 * 24 * 4)  # forces bh_step=1 across KV heads & batch
    gen = torch.Generator().manual_seed(batch * 100 + q_len + kv_len)
    heads, kv_heads, dim = 8, 2, 16
    q = torch.randn(batch, heads, q_len, dim, dtype=torch.float64, generator=gen).requires_grad_()
    k = torch.randn(batch, kv_heads, kv_len, dim, dtype=torch.float64, generator=gen).requires_grad_()
    v = torch.randn(batch, kv_heads, kv_len, dim, dtype=torch.float64, generator=gen).requires_grad_()
    grad = torch.randn(batch, q_len, heads, dim, dtype=torch.float64, generator=gen)

    out = chunked_global_attention(q, k, v, scale, is_causal=is_causal)
    out.backward(grad)

    q2, k2, v2 = (t.detach().clone().requires_grad_() for t in (q, k, v))
    ref = _sdpa_ref(q2, k2, v2, scale=scale, is_causal=is_causal)
    ref.backward(grad)

    assert _rel_err(out, ref) < EXACT_TOL
    for got, want in ((q.grad, q2.grad), (k.grad, k2.grad), (v.grad, v2.grad)):
        assert _rel_err(got, want) < EXACT_TOL


def test_non_contiguous_query_and_grad_output_match_sdpa(cpu_primitives):
    """``Gemma4TextAttention`` hands transposed ``[B, H, S, D]`` queries and tests pass transposed ``grad_out``."""
    gen = torch.Generator().manual_seed(7)
    batch, heads, kv_heads, seq, dim = 2, 8, 2, 55, 16
    q = torch.randn(batch, seq, heads, dim, dtype=torch.float64, generator=gen).transpose(1, 2).requires_grad_()
    k = torch.randn(batch, seq, kv_heads, dim, dtype=torch.float64, generator=gen).transpose(1, 2).requires_grad_()
    v = torch.randn(batch, seq, kv_heads, dim, dtype=torch.float64, generator=gen).transpose(1, 2).requires_grad_()
    grad = torch.randn(batch, heads, seq, dim, dtype=torch.float64, generator=gen).transpose(1, 2)
    assert not q.is_contiguous() and not grad.is_contiguous()

    out = chunked_global_attention(q, k, v, 1.0, is_causal=True)
    out.backward(grad)

    q2, k2, v2 = (t.detach().clone().requires_grad_() for t in (q, k, v))
    ref = _sdpa_ref(q2, k2, v2, scale=1.0, is_causal=True)
    ref.backward(grad)
    assert _rel_err(out, ref) < EXACT_TOL
    for got, want in ((q.grad, q2.grad), (k.grad, k2.grad), (v.grad, v2.grad)):
        assert _rel_err(got, want) < EXACT_TOL


@pytest.mark.parametrize(
    ("rows", "pad"),
    [
        ([[30, 7, 25], [40, 22]], [0, 0]),
        ([[20, 10], [45]], [32, 17]),  # trailing all-masked Q tiles
        ([[10, 50]], [0]),  # doc 1 starts past tile 0, exercising empty-tile then valid-tile transition
    ],
    ids=["packed", "padded_with_empty_tiles", "doc_after_empty_k_tile"],
)
def test_interval_masked_packed_and_padded_rows_are_exact_in_fp64(cpu_primitives, monkeypatch, rows, pad):
    monkeypatch.setattr(kernel, "SCRATCH_BUDGET_BYTES", 4 * 16 * 24 * 4)  # exercises per-KV-head bh_step=1 slicing
    mask = _documents_mask(rows, pad)
    bounds = sdpa_flex_sliding.row_key_intervals(mask)
    assert bounds is not None
    batch, _, seq, _ = mask.shape
    heads, kv_heads, dim = 8, 2, 16
    gen = torch.Generator().manual_seed(seq + batch)
    q = torch.randn(batch, heads, seq, dim, dtype=torch.float64, generator=gen).requires_grad_()
    k = torch.randn(batch, kv_heads, seq, dim, dtype=torch.float64, generator=gen).requires_grad_()
    v = torch.randn(batch, kv_heads, seq, dim, dtype=torch.float64, generator=gen).requires_grad_()
    grad = torch.randn(batch, seq, heads, dim, dtype=torch.float64, generator=gen)

    out = chunked_global_attention(q, k, v, 1.0, is_causal=False, key_bounds=bounds)
    out.backward(grad)

    q2, k2, v2 = (t.detach().clone().requires_grad_() for t in (q, k, v))
    ref = _sdpa_ref(q2, k2, v2, scale=1.0, is_causal=False, mask=mask)
    ref.backward(grad)

    assert _rel_err(out, ref) < EXACT_TOL
    for got, want in ((q.grad, q2.grad), (k.grad, k2.grad), (v.grad, v2.grad)):
        assert got.isfinite().all()
        assert _rel_err(got, want) < EXACT_TOL


def test_single_k_fast_path_skips_finalize_and_matches_sdpa(cpu_primitives, monkeypatch):
    """When every Q-chunk fits in one K-tile (``seq <= CHUNK_K``), ``_finalize_fwd_out`` is never called."""
    finalize_calls = []
    real_finalize = kernel._finalize_fwd_out
    monkeypatch.setattr(
        kernel, "_finalize_fwd_out", lambda *a, **kw: finalize_calls.append(1) or real_finalize(*a, **kw)
    )
    monkeypatch.setattr(kernel, "CHUNK_Q", 8)
    monkeypatch.setattr(kernel, "CHUNK_K", 32)
    gen = torch.Generator().manual_seed(99)
    q = torch.randn(2, 8, 24, 16, dtype=torch.float64, generator=gen).requires_grad_()
    k = torch.randn(2, 2, 24, 16, dtype=torch.float64, generator=gen).requires_grad_()
    v = torch.randn(2, 2, 24, 16, dtype=torch.float64, generator=gen).requires_grad_()
    grad = torch.randn(2, 24, 8, 16, dtype=torch.float64, generator=gen)

    out = chunked_global_attention(q, k, v, 1.0, is_causal=True)
    out.backward(grad)
    assert finalize_calls == []

    q2, k2, v2 = (t.detach().clone().requires_grad_() for t in (q, k, v))
    ref = _sdpa_ref(q2, k2, v2, scale=1.0, is_causal=True)
    ref.backward(grad)
    assert _rel_err(out, ref) < EXACT_TOL
    for got, want in ((q.grad, q2.grad), (k.grad, k2.grad), (v.grad, v2.grad)):
        assert _rel_err(got, want) < EXACT_TOL


def test_negative_control_dropped_delta_breaks_q_and_k_grads(cpu_primitives, monkeypatch):
    """Dropping the softmax normalizer term ``delta`` leaves ``out`` and ``dV`` intact while breaking ``dQ``/``dK``."""
    real_pack_do = kernel._pack_do_and_row_dot

    def drop_delta(*args, **kwargs):
        do_packed, delta = real_pack_do(*args, **kwargs)
        return do_packed, None if delta is None else torch.zeros_like(delta)

    monkeypatch.setattr(kernel, "_pack_do_and_row_dot", drop_delta)
    gen = torch.Generator().manual_seed(3)
    q = torch.randn(1, 4, 40, 16, dtype=torch.float64, generator=gen).requires_grad_()
    k = torch.randn(1, 2, 40, 16, dtype=torch.float64, generator=gen).requires_grad_()
    v = torch.randn(1, 2, 40, 16, dtype=torch.float64, generator=gen).requires_grad_()
    grad = torch.randn(1, 40, 4, 16, dtype=torch.float64, generator=gen)
    out = chunked_global_attention(q, k, v, 1.0, is_causal=True)
    out.backward(grad)
    q2, k2, v2 = (t.detach().clone().requires_grad_() for t in (q, k, v))
    ref = _sdpa_ref(q2, k2, v2, scale=1.0, is_causal=True)
    ref.backward(grad)
    assert _rel_err(out, ref) < EXACT_TOL
    assert _rel_err(v.grad, v2.grad) < EXACT_TOL
    assert min(_rel_err(q.grad, q2.grad), _rel_err(k.grad, k2.grad)) > 1e-2


@pytest.mark.parametrize("trainable", ["q", "k", "v", "qk", "qv", "kv", "qkv"])
def test_frozen_inputs_skip_unused_work_and_match_full_grads(cpu_primitives, monkeypatch, trainable):
    delta_flags = []
    real_pack_do = kernel._pack_do_and_row_dot

    def spy_pack_do(*args, **kwargs):
        delta_flags.append(bool(kwargs.get("compute_delta")))
        return real_pack_do(*args, **kwargs)

    monkeypatch.setattr(kernel, "_pack_do_and_row_dot", spy_pack_do)
    gen = torch.Generator().manual_seed(11)
    q0 = torch.randn(1, 8, 44, 16, dtype=torch.float64, generator=gen)
    k0 = torch.randn(1, 2, 44, 16, dtype=torch.float64, generator=gen)
    v0 = torch.randn(1, 2, 44, 16, dtype=torch.float64, generator=gen)
    grad = torch.randn(1, 44, 8, 16, dtype=torch.float64, generator=gen)

    q_ref, k_ref, v_ref = (t.clone().requires_grad_() for t in (q0, k0, v0))
    _sdpa_ref(q_ref, k_ref, v_ref, scale=1.0, is_causal=True).backward(grad)
    truth = {"q": q_ref.grad, "k": k_ref.grad, "v": v_ref.grad}

    inputs = {name: t.clone().requires_grad_(name in trainable) for name, t in zip("qkv", (q0, k0, v0), strict=True)}
    chunked_global_attention(inputs["q"], inputs["k"], inputs["v"], 1.0, is_causal=True).backward(grad)
    assert delta_flags == ["q" in trainable or "k" in trainable]
    for name, tensor in inputs.items():
        if name in trainable:
            assert tensor.grad is not None and _rel_err(tensor.grad, truth[name]) < EXACT_TOL
        else:
            assert tensor.grad is None


def test_descending_k_order_skips_rescale_when_diagonal_dominates(cpu_primitives, monkeypatch):
    """Multi-K forward visits K tiles in descending order so rows whose diagonal dominates yield ``alpha == 1.0``."""
    seen_k_starts: list[int] = []
    alphas: list[torch.Tensor] = []
    real_sm = kernel._online_softmax_fwd
    real_rescale = kernel._rescale_o

    def spy_sm(*args, **kwargs):
        if not kwargs["single_k"]:
            seen_k_starts.append(kwargs["k_start"])
        return real_sm(*args, **kwargs)

    def spy_rescale(o_acc, alpha):
        alphas.append(alpha.clone())
        return real_rescale(o_acc, alpha)

    monkeypatch.setattr(kernel, "_online_softmax_fwd", spy_sm)
    monkeypatch.setattr(kernel, "_rescale_o", spy_rescale)
    gen = torch.Generator().manual_seed(55)
    # Give every token a strong self-dot so diagonal K-tile dominates earlier K-tiles.
    q = torch.randn(1, 4, 48, 16, dtype=torch.float64, generator=gen)
    k = q[:, :2].clone() * 4.0
    v = torch.randn(1, 2, 48, 16, dtype=torch.float64, generator=gen)
    q = q.requires_grad_()
    k = k.requires_grad_()
    v = v.requires_grad_()
    out = chunked_global_attention(q, k, v, 1.0, is_causal=True)
    # Last Q-chunk [32..48] has K range [0..48] -> tiles 24 and 0 in descending order.
    assert seen_k_starts[-2:] == [24, 0]
    assert alphas and (alphas[-1] == 1.0).any()
    ref = _sdpa_ref(q.detach(), k.detach(), v.detach(), scale=1.0, is_causal=True)
    assert _rel_err(out, ref) < EXACT_TOL


def test_key_equals_value_sums_both_gradients(cpu_primitives):
    gen = torch.Generator().manual_seed(13)
    q = torch.randn(1, 8, 40, 16, dtype=torch.float64, generator=gen).requires_grad_()
    kv = torch.randn(1, 2, 40, 16, dtype=torch.float64, generator=gen).requires_grad_()
    grad = torch.randn(1, 40, 8, 16, dtype=torch.float64, generator=gen)
    chunked_global_attention(q, kv, kv, 1.0, is_causal=True).backward(grad)

    q2, kv2 = q.detach().clone().requires_grad_(), kv.detach().clone().requires_grad_()
    _sdpa_ref(q2, kv2, kv2, scale=1.0, is_causal=True).backward(grad)
    assert _rel_err(q.grad, q2.grad) < EXACT_TOL
    assert _rel_err(kv.grad, kv2.grad) < EXACT_TOL


def test_nothing_is_saved_without_a_gradient_and_no_scores_saved_with_grad(cpu_primitives, monkeypatch):
    saved_calls = []
    real_save = FunctionCtx.save_for_backward
    monkeypatch.setattr(FunctionCtx, "save_for_backward", lambda ctx, *t: saved_calls.append(t) or real_save(ctx, *t))

    q = torch.randn(1, 8, 64, 16, dtype=torch.float32)
    k = torch.randn(1, 2, 64, 16, dtype=torch.float32)
    v = torch.randn(1, 2, 64, 16, dtype=torch.float32)
    with torch.no_grad():
        out = chunked_global_attention(q.clone().requires_grad_(), k, v, 1.0, is_causal=True)
    assert not saved_calls and out.grad_fn is None

    chunked_global_attention(
        q.clone().requires_grad_(), k.clone().requires_grad_(), v.clone().requires_grad_(), 1.0, is_causal=True
    )
    assert len(saved_calls) == 1
    saved_tensors = [t for t in saved_calls[0] if t is not None]
    score_count = 8 * 64 * 64
    assert all(t.numel() < score_count for t in saved_tensors), "no score-sized tensor may be saved"


def test_second_order_backward_is_refused(cpu_primitives):
    q = torch.randn(1, 4, 24, 16, dtype=torch.float32, requires_grad=True)
    k = torch.randn(1, 2, 24, 16, dtype=torch.float32, requires_grad=True)
    v = torch.randn(1, 2, 24, 16, dtype=torch.float32, requires_grad=True)
    out = chunked_global_attention(q, k, v, 1.0, is_causal=True)
    first = torch.autograd.grad(out.square().sum() + q.square().sum(), q, create_graph=True)[0]
    with pytest.raises(RuntimeError, match="once_differentiable"):
        first.sum().backward()


def test_dispatch_guards_reject_cpu_subclasses_and_opt_out(monkeypatch):
    q = torch.randn(1, 8, 32, 16, dtype=torch.bfloat16)
    k = torch.randn(1, 2, 32, 16, dtype=torch.bfloat16)
    assert not supports_chunked_global_attention(q, k, k)
    assert not supports_chunked_global_attention(
        q.as_subclass(CudaLike), k.as_subclass(CudaLike), k.as_subclass(CudaLike)
    )
    with fake_process_group_mesh(0, 1) as mesh:
        dt = DTensor.from_local(q, mesh, [Replicate()], run_check=False)
        assert not supports_chunked_global_attention(dt, k, k)
    monkeypatch.setenv("HALO_CHUNKED_GLOBAL_ATTENTION", "0")
    assert not supports_chunked_global_attention(q, k, k)


def test_row_key_intervals_caches_and_frees_with_mask():
    mask = _documents_mask([[20, 12], [32]])
    bounds = sdpa_flex_sliding.row_key_intervals(mask)
    assert bounds is not None
    assert sdpa_flex_sliding.row_key_intervals(mask) is bounds
    first_ref = weakref.ref(bounds[0])
    del mask, bounds
    assert first_ref() is None

    holed = _documents_mask([[32]])
    holed[0, 0, 20, 5:8] = False
    assert sdpa_flex_sliding.row_key_intervals(holed) is None


def test_warmup_is_noop_on_cpu_and_leaves_flex_deterministic_mode_unset(monkeypatch):
    monkeypatch.setattr(sdpa_flex_sliding, "_warmed_deterministic", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    warm_chunked_global_attention_kernels(dtype=torch.bfloat16)

    called = []
    monkeypatch.setattr(sdpa_flex_sliding, "warm_chunked_global_attention_kernels", lambda **kw: called.append(kw))
    config = Gemma4TextConfig(**TINY_GEMMA4_WIDE_HEAD_CONFIG, layer_types=["full_attention", "full_attention"])
    config._attn_implementation = sdpa_flex_sliding.register_flex_sliding_attention()
    model = Gemma4ForCausalLM(config)
    with patch.object(sdpa_flex_sliding, "flex_attention_calls", lambda _m: set()):
        sdpa_flex_sliding.warm_flex_sliding_kernels(model, dtype=torch.bfloat16)
    assert len(called) == 1 and called[0]["dtype"] == torch.bfloat16
    assert sdpa_flex_sliding._warmed_deterministic is None


def test_key_bounds_under_inference_mode():
    mask = _documents_mask([[20, 12]])
    with torch.inference_mode():
        bounds = sdpa_flex_sliding.row_key_intervals(mask.clone())
        assert bounds is not None
        first_k, last_k = bounds
        plan = kernel._plan_key_ranges(1, 2, 2, 32, 32, 16, False, first_k, last_k)
    assert len(plan) == 1
    bh_start, bh_end, spans = plan[0]
    assert (bh_start, bh_end) == (0, 2)
    assert spans == [(0, 16, 0, 16), (16, 32, 0, 32)]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
