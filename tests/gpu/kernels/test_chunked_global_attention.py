#!/usr/bin/env python
"""GPU parity, memory, warm-up compile-count, and model tests for ``halo.kernels.chunked_global_attention``."""

from __future__ import annotations

import os
from unittest.mock import patch

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import Gemma4ForCausalLM, Gemma4TextConfig

from halo.kernels import chunked_global_attention as kernel
from halo.kernels.chunked_global_attention import (
    _chunked_softmax_bwd_kernel,
    _finalize_fwd_out_kernel,
    _online_softmax_fwd_kernel,
    _pack_do_and_row_dot_kernel,
    _pack_q_kernel,
    _rescale_o_kernel,
    _scatter_cast_dq_kernel,
    _scatter_o_kernel,
    chunked_global_attention,
    warm_chunked_global_attention_kernels,
)
from halo.models.attention import sdpa_flex_sliding
from halo.models.attention.backend_setup import patch_sdpa_for_wide_heads
from halo.models.attention.sdpa_flex_sliding import register_flex_sliding_attention
from tests.common.attention_stubs import causal_attention
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import TINY_GEMMA4_WIDE_HEAD_CONFIG
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

GEMMA4_HEADS = 16
GEMMA4_KV_HEADS = 2
GEMMA4_DIM = 512


def _rms_normed(*shape, dtype: torch.dtype, generator: torch.Generator) -> torch.Tensor:
    x = torch.randn(*shape, device="cuda", generator=generator)
    return (x * x.pow(2).mean(-1, keepdim=True).rsqrt()).to(dtype)


def _document_mask(lengths: list[int], pad: int = 0) -> torch.Tensor:
    doc = torch.cat([torch.full((n,), i) for i, n in enumerate(lengths)] + [torch.full((pad,), -1)]).cuda()
    pos = torch.arange(doc.numel(), device="cuda")
    real = doc >= 0
    return (doc[:, None] == doc[None]) & (pos[None] <= pos[:, None]) & real[:, None] & real


def _fp64_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    grad: torch.Tensor,
    *,
    scale: float,
    is_causal: bool,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    group = q.shape[1] // k.shape[1]
    q64, k64, v64 = (t.detach().double().requires_grad_() for t in (q, k, v))
    kk, vv = k64.repeat_interleave(group, 1), v64.repeat_interleave(group, 1)
    if mask is None:
        with sdpa_kernel([SDPBackend.MATH]):
            out = F.scaled_dot_product_attention(q64, kk, vv, is_causal=is_causal, scale=scale).transpose(1, 2)
    else:
        scores = (q64 @ kk.transpose(-1, -2)) * scale
        scores = scores.masked_fill(~mask, float("-inf"))
        has_any = mask.any(dim=-1, keepdim=True)
        probs = torch.where(has_any, torch.softmax(scores.masked_fill(~has_any, 0.0), dim=-1), 0.0)
        out = (probs @ vv).transpose(1, 2)
    out.backward(grad.double())
    return out.detach(), q64.grad, k64.grad, v64.grad


def _sdpa_efficient(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    grad: torch.Tensor,
    *,
    scale: float,
    is_causal: bool,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    group = q.shape[1] // k.shape[1]
    q2, k2, v2 = (t.detach().clone().requires_grad_() for t in (q, k, v))
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
        out = F.scaled_dot_product_attention(
            q2,
            k2.repeat_interleave(group, 1),
            v2.repeat_interleave(group, 1),
            attn_mask=mask,
            is_causal=is_causal and mask is None,
            scale=scale,
        ).transpose(1, 2)
    out.backward(grad)
    return out.detach(), q2.grad, k2.grad, v2.grad


def _run_chunked(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    grad: torch.Tensor,
    *,
    scale: float,
    is_causal: bool,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    q1, k1, v1 = (t.detach().clone().requires_grad_() for t in (q, k, v))
    bounds = None if mask is None else sdpa_flex_sliding.row_key_intervals(mask)
    out = chunked_global_attention(q1, k1, v1, scale, is_causal=is_causal and mask is None, key_bounds=bounds)
    out.backward(grad)
    return out.detach(), q1.grad, k1.grad, v1.grad


def _errors(measured: tuple[torch.Tensor, ...], reference: tuple[torch.Tensor, ...]) -> list[float]:
    return [fro_rel_err(got, want) for got, want in zip(measured, reference, strict=True)]


def test_gemma4_causal_matches_fp64_within_sdpa_error():
    """Gemma 4 global geometry (16Q/2KV, D=512, scale=1.0, RMS-normed) across aligned, unaligned, and multi-K shapes."""
    cases = [
        (1, 1024, torch.bfloat16, 1.0, 256, 512),
        (1, 1531, torch.bfloat16, 1.0, 256, 512),
        (1, 2048, torch.bfloat16, 1.0, 512, 2048),  # single-K fast path across every Q-chunk
        (1, 2048, torch.bfloat16, 1.0, 512, 1024),  # multi-K + EVEN_K=True full tiles
        (2, 1024, torch.bfloat16, 1.0, 256, 512),
        (1, 512, torch.float16, GEMMA4_DIM**-0.5, 256, 512),
    ]
    for batch, seq, dtype, scale, cq, ck in cases:
        gen = torch.Generator(device="cuda").manual_seed(seq + batch)
        q = _rms_normed(batch, GEMMA4_HEADS, seq, GEMMA4_DIM, dtype=dtype, generator=gen)
        k = _rms_normed(batch, GEMMA4_KV_HEADS, seq, GEMMA4_DIM, dtype=dtype, generator=gen)
        v = _rms_normed(batch, GEMMA4_KV_HEADS, seq, GEMMA4_DIM, dtype=dtype, generator=gen)
        grad = torch.randn(batch, seq, GEMMA4_HEADS, GEMMA4_DIM, device="cuda", dtype=dtype, generator=gen)
        ref = _fp64_reference(q, k, v, grad, scale=scale, is_causal=True)
        sdpa_errs = _errors(_sdpa_efficient(q, k, v, grad, scale=scale, is_causal=True), ref)
        with (
            patch.object(kernel, "CHUNK_Q", cq),
            patch.object(kernel, "CHUNK_K", ck),
        ):
            got_errs = _errors(_run_chunked(q, k, v, grad, scale=scale, is_causal=True), ref)
        log(f"  [causal B={batch} S={seq} {dtype}] chunked={got_errs} sdpa={sdpa_errs}")
        for name, got, floor in zip(("out", "dQ", "dK", "dV"), got_errs, sdpa_errs, strict=True):
            assert got <= 1.5 * floor + 1e-4, f"B={batch} S={seq} {dtype} {name}: {got:.2e} vs SDPA {floor:.2e}"


def test_long_seq_8k_matches_sdpa():
    """Production 8192-token Gemma 4 global layer (past the old 2 GiB matmul cap) matches mem-efficient SDPA."""
    seq = 8192
    gen = torch.Generator(device="cuda").manual_seed(8192)
    q = _rms_normed(1, GEMMA4_HEADS, seq, GEMMA4_DIM, dtype=torch.bfloat16, generator=gen)
    k = _rms_normed(1, GEMMA4_KV_HEADS, seq, GEMMA4_DIM, dtype=torch.bfloat16, generator=gen)
    v = _rms_normed(1, GEMMA4_KV_HEADS, seq, GEMMA4_DIM, dtype=torch.bfloat16, generator=gen)
    grad = torch.randn(1, seq, GEMMA4_HEADS, GEMMA4_DIM, device="cuda", dtype=torch.bfloat16, generator=gen)

    chunked = _run_chunked(q, k, v, grad, scale=1.0, is_causal=True)
    sdpa = _sdpa_efficient(q, k, v, grad, scale=1.0, is_causal=True)
    diffs = _errors(chunked, sdpa)
    log(f"  [8k causal vs mem-efficient SDPA] diffs={diffs}")
    for name, diff in zip(("out", "dQ", "dK", "dV"), diffs, strict=True):
        assert diff < 2e-2, f"8k {name}: diff {diff:.2e}"


def test_packed_and_padded_wide_head_masks_match_fp64_and_isolate_documents():
    """Packed multi-document rows and right-padded batches with trailing all-masked tiles."""
    rows = [[700, 450, 600, 298], [1500, 250]]
    pad = [0, 298]
    seq, group = 2048, 8
    gen = torch.Generator(device="cuda").manual_seed(17)
    q = _rms_normed(2, group, seq, GEMMA4_DIM, dtype=torch.bfloat16, generator=gen)
    k = _rms_normed(2, 1, seq, GEMMA4_DIM, dtype=torch.bfloat16, generator=gen)
    v = _rms_normed(2, 1, seq, GEMMA4_DIM, dtype=torch.bfloat16, generator=gen)
    grad = torch.randn(2, seq, group, GEMMA4_DIM, device="cuda", dtype=torch.bfloat16, generator=gen)
    mask = torch.stack([_document_mask(r, p) for r, p in zip(rows, pad, strict=True)])[:, None]

    ref = _fp64_reference(q, k, v, grad, scale=1.0, is_causal=False, mask=mask)
    with patch.object(kernel, "CHUNK_Q", 256), patch.object(kernel, "CHUNK_K", 512):
        got = _run_chunked(q, k, v, grad, scale=1.0, is_causal=False, mask=mask)
    assert (got[0][1, -298:] == 0).all(), "all-masked padded queries must output exact zero"
    assert (got[1][1, :, -298:] == 0).all(), "all-masked padded queries must take zero gradient"
    assert all(t.isfinite().all() for t in got)
    errs = _errors(got, ref)
    log(f"  [packed+padded B=2 S=2048 D=512] errs vs fp64={errs}")
    for name, err in zip(("out", "dQ", "dK", "dV"), errs, strict=True):
        assert err < 2e-2, f"packed+padded {name}: {err:.2e}"

    # Bitwise document isolation: perturbing doc 0 must not move doc 1+ or row 1 by even one bit.
    packed_mask = torch.stack([_document_mask([700, 300, 500]), _document_mask([1000, 500])])[:, None]
    q_iso = _rms_normed(2, group, 1500, GEMMA4_DIM, dtype=torch.bfloat16, generator=gen)
    k_iso = _rms_normed(2, 1, 1500, GEMMA4_DIM, dtype=torch.bfloat16, generator=gen)
    v_iso = _rms_normed(2, 1, 1500, GEMMA4_DIM, dtype=torch.bfloat16, generator=gen)
    with torch.no_grad():
        base_out, _ = sdpa_flex_sliding.flex_sliding_attention(
            causal_attention(group, 1, GEMMA4_DIM), q_iso, k_iso, v_iso, packed_mask, scaling=1.0
        )
        q_iso[0, :, :700] *= 2.0
        k_iso[0, :, :700] *= -1.0
        v_iso[0, :, :700] += 1.0
        moved_out, _ = sdpa_flex_sliding.flex_sliding_attention(
            causal_attention(group, 1, GEMMA4_DIM), q_iso, k_iso, v_iso, packed_mask.clone(), scaling=1.0
        )
    assert not torch.equal(moved_out[0, :700], base_out[0, :700]), "premise: perturbed document must move"
    assert torch.equal(moved_out[0, 700:], base_out[0, 700:]), "another document of row 0 moved"
    assert torch.equal(moved_out[1], base_out[1]), "row 1 moved"


def test_non_causal_and_asymmetric_lengths_match_sdpa():
    gen = torch.Generator(device="cuda").manual_seed(23)
    for q_len, kv_len, is_causal in ((1, 64, False), (12, 64, True), (64, 12, True), (300, 300, False)):
        q = _rms_normed(1, 8, q_len, GEMMA4_DIM, dtype=torch.bfloat16, generator=gen)
        k = _rms_normed(1, 2, kv_len, GEMMA4_DIM, dtype=torch.bfloat16, generator=gen)
        v = _rms_normed(1, 2, kv_len, GEMMA4_DIM, dtype=torch.bfloat16, generator=gen)
        grad = torch.randn(1, q_len, 8, GEMMA4_DIM, device="cuda", dtype=torch.bfloat16, generator=gen)
        got = _run_chunked(q, k, v, grad, scale=GEMMA4_DIM**-0.5, is_causal=is_causal)
        ref = _fp64_reference(q, k, v, grad, scale=GEMMA4_DIM**-0.5, is_causal=is_causal)
        for name, err in zip(("out", "dQ", "dK", "dV"), _errors(got, ref), strict=True):
            assert err < 2e-2, f"q={q_len} kv={kv_len} causal={is_causal} {name}: {err:.2e}"


def test_saves_no_score_matrix():
    """At S=4096, H=16, D=512, saved tensors hold only (Q, K, V, O, LSE) — zero score-sized allocations."""
    seq = 4096
    q = torch.randn(1, GEMMA4_HEADS, seq, GEMMA4_DIM, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, GEMMA4_KV_HEADS, seq, GEMMA4_DIM, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(1, GEMMA4_KV_HEADS, seq, GEMMA4_DIM, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    saved: dict[int, int] = {}

    def pack(tensor):
        saved[tensor.untyped_storage().data_ptr()] = tensor.untyped_storage().nbytes()
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        chunked_global_attention(q, k, v, 1.0, is_causal=True)
    total_bytes = sum(saved.values())
    # Q (64 MiB) + O (64 MiB) + K (8 MiB) + V (8 MiB) + LSE (0.25 MiB) ~= 144.25 MiB << 1,536 MiB matmul scores.
    assert total_bytes < 200 * 2**20, f"saved {total_bytes / 2**20:.1f} MiB; score matrix leaked into saved_tensors"


def test_frozen_inputs_and_autocast_and_determinism():
    gen = torch.Generator(device="cuda").manual_seed(31)
    q = _rms_normed(1, GEMMA4_HEADS, 1024, GEMMA4_DIM, dtype=torch.bfloat16, generator=gen)
    k = _rms_normed(1, GEMMA4_KV_HEADS, 1024, GEMMA4_DIM, dtype=torch.bfloat16, generator=gen)
    v = _rms_normed(1, GEMMA4_KV_HEADS, 1024, GEMMA4_DIM, dtype=torch.bfloat16, generator=gen)
    grad = torch.randn(1, 1024, GEMMA4_HEADS, GEMMA4_DIM, device="cuda", dtype=torch.bfloat16, generator=gen)

    full = _run_chunked(q, k, v, grad, scale=1.0, is_causal=True)
    repeat = _run_chunked(q, k, v, grad, scale=1.0, is_causal=True)
    for name, a, b in zip(("out", "dQ", "dK", "dV"), full, repeat, strict=True):
        assert torch.equal(a, b), f"{name} is not bitwise deterministic"

    for idx, name in enumerate(("q", "k", "v")):
        qs = [t.detach().clone().requires_grad_(i == idx) for i, t in enumerate((q, k, v))]
        chunked_global_attention(qs[0], qs[1], qs[2], 1.0, is_causal=True).backward(grad)
        for i, t in enumerate(qs):
            if i == idx:
                assert torch.equal(t.grad, full[idx + 1]), f"frozen subset {name} diverged"
            else:
                assert t.grad is None

    # Autocast: fp32 parameters under bf16 autocast run bf16 kernel and return fp32 grads.
    qf, kf, vf = (t.float().detach().clone().requires_grad_() for t in (q, k, v))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out_ac, _ = sdpa_flex_sliding.flex_sliding_attention(
            causal_attention(GEMMA4_HEADS, GEMMA4_KV_HEADS, GEMMA4_DIM), qf, kf, vf, None, scaling=1.0
        )
    assert out_ac.dtype == torch.bfloat16
    out_ac.backward(grad)
    assert all(t.grad.dtype == torch.float32 for t in (qf, kf, vf))
    assert fro_rel_err(out_ac, full[0]) < 1e-4


def _triton_binary_counts() -> dict[str, int]:
    dev = torch.cuda.current_device()
    kernels = (
        ("pack_q", _pack_q_kernel),
        ("fwd_softmax", _online_softmax_fwd_kernel),
        ("fwd_rescale_o", _rescale_o_kernel),
        ("fwd_scatter_o", _scatter_o_kernel),
        ("fwd_finalize", _finalize_fwd_out_kernel),
        ("bwd_pack_do_dot", _pack_do_and_row_dot_kernel),
        ("bwd_scatter_dq", _scatter_cast_dq_kernel),
        ("bwd_softmax", _chunked_softmax_bwd_kernel),
    )
    return {name: len(k.device_caches[dev][0]) for name, k in kernels}


def test_warmup_leaves_zero_mid_run_compiles():
    """After ``warm_chunked_global_attention_kernels``, varied lengths, batches, masks, scales, and frozen subsets
    trigger zero new Triton compiles."""
    kernel._warmed_keys.clear()
    for k in (
        _pack_q_kernel,
        _online_softmax_fwd_kernel,
        _rescale_o_kernel,
        _scatter_o_kernel,
        _finalize_fwd_out_kernel,
        _pack_do_and_row_dot_kernel,
        _scatter_cast_dq_kernel,
        _chunked_softmax_bwd_kernel,
    ):
        k.device_caches.clear()

    warm_chunked_global_attention_kernels(dtype=torch.bfloat16)
    warmed = _triton_binary_counts()
    log(f"  [warm-up binaries] {warmed}")
    assert all(count > 0 for count in warmed.values()), warmed

    gen = torch.Generator(device="cuda").manual_seed(41)
    # Exercise both ragged tiles (CHUNK_K=256) and full EVEN_K=True tiles (CHUNK_K=2048, single-K and multi-K),
    # plus transposed Q/grad_out and non-512 head_dim (EVEN_D=False) vs 512 head_dim (EVEN_D=True).
    for cq, ck, head_dim, shapes in (
        (
            128,
            256,
            512,
            (
                (1, 512, True, False, 1.0),
                (3, 617, True, False, GEMMA4_DIM**-0.5),
                (2, 400, False, False, 0.125),
                (2, 520, False, True, 1.0),
            ),
        ),
        (
            1024,
            2048,
            512,
            (
                (1, 1024, True, False, 1.0),  # SINGLE_K=True, BLOCK_K=1024, EVEN_K=True, single_q=True
                (1, 1531, True, False, 1.0),  # SINGLE_K=True, BLOCK_K=2048, EVEN_K=False
                (1, 2048, False, False, 1.0),  # SINGLE_K=True, BLOCK_K=2048, EVEN_K=True
                (1, 2560, True, False, 1.0),  # multi-K: diagonal causal + full EVEN_K=True interior tile
                (1, 3072, True, False, 1.0),  # multi-K: diagonal bk=1024 (EVEN_K=True) + bk=2048 (EVEN_K=True)
            ),
        ),
        (
            128,
            256,
            256,
            (
                (1, 512, True, False, 1.0),  # EVEN_D=False
            ),
        ),
    ):
        with (
            patch.object(kernel, "CHUNK_Q", cq),
            patch.object(kernel, "CHUNK_K", ck),
        ):
            for batch, seq, is_causal, masked, scale in shapes:
                q = _rms_normed(batch, seq, 8, head_dim, dtype=torch.bfloat16, generator=gen).transpose(1, 2)
                k = _rms_normed(batch, 2, seq, head_dim, dtype=torch.bfloat16, generator=gen)
                v = _rms_normed(batch, 2, seq, head_dim, dtype=torch.bfloat16, generator=gen)
                grad = torch.randn(
                    batch, 8, seq, head_dim, device="cuda", dtype=torch.bfloat16, generator=gen
                ).transpose(1, 2)
                bounds = (
                    sdpa_flex_sliding.row_key_intervals(
                        torch.stack([_document_mask([250, seq - 250]) for _ in range(batch)])[:, None]
                    )
                    if masked
                    else None
                )
                with torch.no_grad():
                    chunked_global_attention(q, k, v, scale, is_causal=is_causal, key_bounds=bounds)
                for trained in ("qkv", "qk", "v"):
                    qs = [
                        t.detach().clone().requires_grad_(c in trained) for c, t in zip("qkv", (q, k, v), strict=True)
                    ]
                    chunked_global_attention(
                        qs[0], qs[1], qs[2], scale, is_causal=is_causal, key_bounds=bounds
                    ).backward(grad)
    after = _triton_binary_counts()
    assert after == warmed, f"mid-run Triton compile detected: warmed={warmed}, after={after}"


def test_tiny_gemma4_model_full_reentrant_and_lora_match_sdpa():
    """End-to-end tiny Gemma 4 (D=512 global layers) matches SDPA within bf16 rounding, with GC and LoRA."""
    patch_sdpa_for_wide_heads()
    name = register_flex_sliding_attention()
    cfg_sdpa = Gemma4TextConfig(**TINY_GEMMA4_WIDE_HEAD_CONFIG, layer_types=["sliding_attention", "full_attention"])
    cfg_sdpa._attn_implementation = "sdpa"
    cfg_flex = Gemma4TextConfig(**TINY_GEMMA4_WIDE_HEAD_CONFIG, layer_types=["sliding_attention", "full_attention"])
    cfg_flex._attn_implementation = name

    torch.manual_seed(0)
    fp32_ref = Gemma4ForCausalLM(cfg_sdpa).cuda().float()
    ids = torch.randint(3, TINY_GEMMA4_WIDE_HEAD_CONFIG["vocab_size"], (2, 192), device="cuda")

    def loss_and_grads(model):
        model.zero_grad(set_to_none=True)
        out = model(input_ids=ids, labels=ids, use_cache=False)
        out.loss.backward()
        return out.loss.detach(), {
            n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None
        }

    ref_loss, ref_grads = loss_and_grads(fp32_ref)
    sdpa_m = Gemma4ForCausalLM(cfg_sdpa).cuda()
    sdpa_m.load_state_dict(fp32_ref.state_dict())
    sdpa_loss, sdpa_grads = loss_and_grads(sdpa_m.to(torch.bfloat16))

    cand = Gemma4ForCausalLM(cfg_flex).cuda()
    cand.load_state_dict(fp32_ref.state_dict())
    cand = cand.to(torch.bfloat16)
    calls = []
    real_fn = sdpa_flex_sliding.chunked_global_attention
    with patch.object(
        sdpa_flex_sliding, "chunked_global_attention", lambda *a, **kw: calls.append(1) or real_fn(*a, **kw)
    ):
        cand_loss, cand_grads = loss_and_grads(cand)
    assert len(calls) == 1, f"expected 1 chunked global attention call, got {len(calls)}"
    assert abs(cand_loss.item() - ref_loss.item()) <= 2 * abs(sdpa_loss.item() - ref_loss.item()) + 1e-3
    for k_name, ref_g in ref_grads.items():
        sdpa_err = fro_rel_err(sdpa_grads[k_name], ref_g)
        cand_err = fro_rel_err(cand_grads[k_name], ref_g)
        assert cand_err <= 2 * sdpa_err + 1e-3, (k_name, cand_err, sdpa_err)

    # Reentrant GC + LoRA on q_proj/k_proj exercises no_grad first pass, recompute, and partial needs_input_grad.
    cand.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    cand.enable_input_require_grads()
    adapted = get_peft_model(
        cand, LoraConfig(r=4, target_modules=["q_proj", "k_proj"], init_lora_weights="gaussian")
    ).cuda()
    calls.clear()
    with patch.object(
        sdpa_flex_sliding, "chunked_global_attention", lambda *a, **kw: calls.append(1) or real_fn(*a, **kw)
    ):
        lora_loss, lora_grads = loss_and_grads(adapted)
    assert len(calls) == 2, (
        f"reentrant GC must call chunked global attention twice (fwd + recompute), got {len(calls)}"
    )
    assert lora_loss.isfinite() and all(g.isfinite().all() for g in lora_grads.values())

    # Opt-out env var bypasses chunked global attention cleanly.
    calls.clear()
    with (
        patch.dict(os.environ, {"HALO_CHUNKED_GLOBAL_ATTENTION": "0"}),
        patch.object(
            sdpa_flex_sliding, "chunked_global_attention", lambda *a, **kw: calls.append(1) or real_fn(*a, **kw)
        ),
    ):
        loss_and_grads(adapted)
    assert calls == [], "HALO_CHUNKED_GLOBAL_ATTENTION=0 must bypass chunked global attention"


@gpu_test_main(exact_world_size=1, prefix="chunked_global_attention")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    # Run warmup first so every subsequent test reuses the warmed Triton binaries without recompiling.
    record_check(checks, "warmup_leaves_zero_mid_run_compiles", test_warmup_leaves_zero_mid_run_compiles)
    record_check(
        checks,
        "gemma4_causal_matches_fp64_within_sdpa_error",
        test_gemma4_causal_matches_fp64_within_sdpa_error,
    )
    record_check(checks, "long_seq_8k_matches_sdpa", test_long_seq_8k_matches_sdpa)
    record_check(
        checks,
        "packed_and_padded_wide_head_masks_match_fp64_and_isolate_documents",
        test_packed_and_padded_wide_head_masks_match_fp64_and_isolate_documents,
    )
    record_check(
        checks, "non_causal_and_asymmetric_lengths_match_sdpa", test_non_causal_and_asymmetric_lengths_match_sdpa
    )
    record_check(checks, "saves_no_score_matrix", test_saves_no_score_matrix)
    record_check(checks, "frozen_inputs_and_autocast_and_determinism", test_frozen_inputs_and_autocast_and_determinism)
    record_check(
        checks,
        "tiny_gemma4_model_full_reentrant_and_lora_match_sdpa",
        test_tiny_gemma4_model_full_reentrant_and_lora_match_sdpa,
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
