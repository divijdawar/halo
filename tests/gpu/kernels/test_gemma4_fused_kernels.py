#!/usr/bin/env python
"""GPU parity, compile-count, launch-count, and end-to-end model tests for Gemma 4 fused kernels,
Triton mask analysis, batch-packed FlexAttention, and SonicMoE fused route-sort."""

from __future__ import annotations

import os
from unittest.mock import patch

import torch
import torch.nn.functional as F
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling
from transformers import Gemma4ForCausalLM, Gemma4TextConfig

from halo.kernels.fused_gemma4_norms import (
    _dual_norm_add_norm_res_scalar_bwd_kernel,
    _dual_norm_add_norm_res_scalar_fwd_kernel,
    _post_attn_add_triple_norm_bwd_kernel,
    _post_attn_add_triple_norm_fwd_kernel,
    fused_dual_norm_add_norm_res_scalar,
    fused_post_attn_add_triple_norm,
    warm_gemma4_norm_kernels,
)
from halo.kernels.fused_glu import GluCombine
from halo.kernels.fused_qk_norm_rope import (
    _qkv_norm_rope_bwd_kernel,
    _qkv_norm_rope_fwd_kernel,
    fused_gemma4_qkv_norm_rope,
    warm_gemma4_qk_norm_rope_kernels,
)
from halo.kernels.gemma4_router import (
    _router_post_proj_bwd_kernel,
    _router_post_proj_fwd_kernel,
    fused_router_post_proj,
    warm_gemma4_router_kernels,
)
from halo.kernels.moe_route_sort import (
    sort_routing_by_expert,
    sort_routing_for_sonic_moe,
    warm_route_sort_kernels,
    warm_sonic_route_sort_kernels,
)
from halo.kernels.sonic_moe import QUACK_TILE_M, sonic_moe_ffn, uses_quack_gather, warm_sonic_moe_kernels
from halo.model_loading.liger.gemma4_fused import apply_gemma4_fused_modules
from halo.models.attention.sdpa_flex_sliding import (
    _analyze_mask_batch,
    _analyze_mask_batch_eager,
    _block_sparse_attention,
    packed_block_mask,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import TINY_GEMMA4_MOE_CONFIG
from tests.common.numerics import cos_sim, fro_rel_err, max_abs_rel_err
from tests.common.rank_log import log


def _compiled_binaries(kernel) -> int:
    return len(kernel.device_caches[torch.cuda.current_device()][0])


def _eager_rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if weight is not None:
        y = y * weight.float()
    return y.type_as(x)


def _eager_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    c, s = cos.unsqueeze(2), sin.unsqueeze(2)
    half = x.shape[-1] // 2
    rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return (x * c) + (rot * s)


def test_triton_mask_analysis_matches_eager():
    device = torch.device("cuda")
    pos = torch.arange(2048, device=device)

    # 1. Pure causal, batch 9.
    causal = (pos[None, :] <= pos[:, None]).expand(9, 2048, 2048).contiguous()
    # 2. Sliding window 1024, batch 4.
    sliding = (
        ((pos[None, :] <= pos[:, None]) & (pos[:, None] - pos[None, :] < 1024)).expand(4, 2048, 2048).contiguous()
    )
    # 3. Packed distinct documents + trailing padding + empty query rows, non-tile-aligned seq=300.
    pos3 = torch.arange(300, device=device)
    rows = []
    for splits in ((80, 190, 260), (120, 220, 300), (0, 0, 0)):
        doc = torch.full((300,), -1, device=device)
        start = 0
        for did, end in enumerate(splits):
            if end > start:
                doc[start:end] = did
                start = end
        real = doc >= 0
        rows.append((doc[:, None] == doc[None, :]) & (pos3[None, :] <= pos3[:, None]) & real[:, None] & real)
    packed = torch.stack(rows, dim=0)
    # 4. Non-contiguous row (hole in the middle).
    hole = sliding[:2, :256, :256].clone()
    hole[1, 100, 50] = False

    for name, mask in (("causal", causal), ("sliding", sliding), ("packed", packed), ("hole", hole)):
        got = _analyze_mask_batch(mask)
        want = _analyze_mask_batch_eager(mask)
        if want is None:
            assert got is None, f"{name}: expected None for non-contiguous mask"
        else:
            assert got is not None
            (gf, gl), gc, gs = got
            (wf, wl), wc, ws = want
            assert torch.equal(gf, wf), f"{name}: first differs"
            assert torch.equal(gl, wl), f"{name}: last differs"
            assert gc == wc and gs == ws, f"{name}: flags {(gc, gs)} != {(wc, ws)}"
    log("  triton mask analysis: all 4 cases bit-exact vs eager")


def test_batch_packed_flex_matches_sdpa():
    torch.manual_seed(0)
    device = torch.device("cuda")
    b, hq, hkv, s, d = 4, 16, 8, 2048, 256
    pos = torch.arange(s, device=device)
    # Distinct packed + sliding masks per batch row.
    masks = []
    for split in (512, 1024, 1536, 2048):
        doc = (pos >= split).long()
        m = (doc[:, None] == doc[None, :]) & (pos[None, :] <= pos[:, None]) & (pos[:, None] - pos[None, :] < 1024)
        masks.append(m)
    attn_mask = torch.stack(masks, dim=0).unsqueeze(1)
    bm_packed = packed_block_mask(attn_mask)
    assert bm_packed is not None

    q = torch.randn(hq, b, s, d, device=device, dtype=torch.bfloat16).transpose(0, 1).requires_grad_(True)
    k = torch.randn(hkv, b, s, d, device=device, dtype=torch.bfloat16).transpose(0, 1).requires_grad_(True)
    v = torch.randn(hkv, b, s, d, device=device, dtype=torch.bfloat16).transpose(0, 1).requires_grad_(True)
    g = torch.randn(b, s, hq, d, device=device, dtype=torch.bfloat16)

    q2, k2, v2 = (t.detach().clone().requires_grad_(True) for t in (q, k, v))
    out_packed = _block_sparse_attention(q, k, v, bm_packed, scaling=1.0)
    out_packed.backward(g)
    group = hq // hkv
    ref = F.scaled_dot_product_attention(
        q2, k2.repeat_interleave(group, dim=1), v2.repeat_interleave(group, dim=1), attn_mask=attn_mask, scale=1.0
    ).transpose(1, 2)
    ref.backward(g)

    assert max_abs_rel_err(out_packed, ref) < 2e-2
    assert fro_rel_err(q.grad, q2.grad) < 1e-2
    assert fro_rel_err(k.grad, k2.grad) < 1e-2
    assert fro_rel_err(v.grad, v2.grad) < 1e-2
    log("  batch-packed FlexAttention: fwd+bwd matches SDPA oracle")


def test_gemma4_router_parity_and_warmup():
    torch.manual_seed(1)
    device = torch.device("cuda")
    experts, top_k = 128, 8
    warm_gemma4_router_kernels(experts, top_k, dtype=torch.bfloat16, device=device)
    warm_counts = [_compiled_binaries(k) for k in (_router_post_proj_fwd_kernel, _router_post_proj_bwd_kernel)]

    for t in (17, 2048):
        for return_probs in (False, True):
            # Distinct per-row bf16 values avoid unstable CUDA torch.topk tie-breaking on random bf16 collisions.
            levels = torch.linspace(-5.0, 5.0, experts, device=device, dtype=torch.bfloat16)
            perm = torch.argsort(torch.rand(t, experts, device=device), dim=-1)
            scores = levels[perm].detach().clone().requires_grad_(True)
            pes = torch.randn(experts, device=device, dtype=torch.bfloat16, requires_grad=True)
            scr, pesr = scores.detach().clone().requires_grad_(True), pes.detach().clone().requires_grad_(True)

            probs, w, idx = fused_router_post_proj(scores, pes, top_k, return_probs=return_probs)
            probs_r = F.softmax(scr, dim=-1, dtype=torch.float32)
            w_r, idx_r = torch.topk(probs_r, k=top_k, dim=-1)
            w_r = (w_r / w_r.sum(dim=-1, keepdim=True)) * pesr[idx_r]
            assert torch.equal(idx, idx_r)
            assert max_abs_rel_err(w, w_r) < 2e-2
            if return_probs:
                assert probs is not None and max_abs_rel_err(probs, probs_r) < 1e-4

            gw = torch.randn_like(w)
            loss = (w * gw).sum()
            loss_r = (w_r * gw).sum()
            if return_probs:
                gp = torch.randn_like(probs) * 0.1
                loss = loss + (probs * gp).sum()
                loss_r = loss_r + (probs_r * gp).sum()
            loss.backward()
            loss_r.backward()
            assert fro_rel_err(scores.grad, scr.grad) < 2e-2
            assert fro_rel_err(pes.grad, pesr.grad) < 2e-2

        # Exact-tie lowest-index tie-breaking check.
        tied_scores = torch.full((4, experts), 0.25, device=device, dtype=torch.bfloat16)
        tied_pes = torch.ones(experts, device=device, dtype=torch.bfloat16)
        _, _, tied_idx = fused_router_post_proj(tied_scores, tied_pes, top_k, return_probs=False)
        assert torch.equal(tied_idx, torch.arange(top_k, device=device).expand(4, top_k))

    after_counts = [_compiled_binaries(k) for k in (_router_post_proj_fwd_kernel, _router_post_proj_bwd_kernel)]
    assert after_counts == warm_counts, f"router mid-step recompile: {warm_counts} -> {after_counts}"
    log("  gemma4_router: fwd+bwd parity, tie-breaking, and zero mid-step compiles passed")


def test_fused_qk_norm_rope_parity_layouts_and_warmup():
    torch.manual_seed(2)
    device = torch.device("cuda")
    sigs = {(16, 8, 256, True, False), (16, 2, 512, True, True), (16, 8, 256, False, False)}
    warm_gemma4_qk_norm_rope_kernels(sigs, dtype=torch.bfloat16, device=device)
    warm_counts = (_compiled_binaries(_qkv_norm_rope_fwd_kernel), _compiled_binaries(_qkv_norm_rope_bwd_kernel))

    for hq, hkv, d, has_kv, k_eq_v in sorted(sigs):
        for layout in ("hbs_d", "bshd", "bhsd"):
            b, s = 2, 130
            q = torch.randn(b, s, hq, d, device=device, dtype=torch.bfloat16, requires_grad=True)
            k = torch.randn(b, s, hkv, d, device=device, dtype=torch.bfloat16, requires_grad=True) if has_kv else None
            v = (
                torch.randn(b, s, hkv, d, device=device, dtype=torch.bfloat16, requires_grad=True)
                if (has_kv and not k_eq_v)
                else None
            )
            wq = torch.randn(d, device=device, dtype=torch.bfloat16, requires_grad=True)
            wk = torch.randn(d, device=device, dtype=torch.bfloat16, requires_grad=True) if has_kv else None
            ang = torch.randn(1, s, d // 2, device=device, dtype=torch.float32)
            cos = torch.cat((ang.cos(), ang.cos()), dim=-1).to(torch.bfloat16)
            sin = torch.cat((ang.sin(), ang.sin()), dim=-1).to(torch.bfloat16)

            qo, ko, vo = fused_gemma4_qkv_norm_rope(q, k, v, wq, wk, cos, sin, 1e-6, out_layout=layout, k_eq_v=k_eq_v)
            if layout == "hbs_d":
                assert qo.transpose(0, 1).is_contiguous()
            elif layout == "bshd":
                assert qo.transpose(1, 2).is_contiguous()
            else:
                assert qo.is_contiguous()

            qr = q.detach().clone().requires_grad_(True)
            wqr = wq.detach().clone().requires_grad_(True)
            qor = _eager_rope(_eager_rms_norm(qr, wqr, 1e-6), cos, sin).transpose(1, 2)
            gq = torch.randn_like(qo)
            assert max_abs_rel_err(qo, qor) < 2e-2

            if not has_kv:
                qo.backward(gq)
                qor.backward(gq)
                assert fro_rel_err(q.grad, qr.grad) < 1e-2
                assert fro_rel_err(wq.grad, wqr.grad) < 1e-2
            else:
                kr = k.detach().clone().requires_grad_(True)
                vr = kr if k_eq_v else v.detach().clone().requires_grad_(True)
                wkr = wk.detach().clone().requires_grad_(True)
                kor = _eager_rope(_eager_rms_norm(kr, wkr, 1e-6), cos, sin).transpose(1, 2)
                vor = _eager_rms_norm(vr, None, 1e-6).transpose(1, 2)
                assert max_abs_rel_err(ko, kor) < 2e-2
                assert max_abs_rel_err(vo, vor) < 2e-2
                gk, gv = torch.randn_like(ko), torch.randn_like(vo)
                torch.autograd.backward((qo, ko, vo), (gq, gk, gv))
                torch.autograd.backward((qor, kor, vor), (gq, gk, gv))
                assert fro_rel_err(q.grad, qr.grad) < 1e-2
                assert fro_rel_err(k.grad, kr.grad) < 1e-2
                assert fro_rel_err(wq.grad, wqr.grad) < 1e-2
                assert fro_rel_err(wk.grad, wkr.grad) < 1e-2
                if not k_eq_v:
                    assert fro_rel_err(v.grad, vr.grad) < 1e-2

    after_counts = (_compiled_binaries(_qkv_norm_rope_fwd_kernel), _compiled_binaries(_qkv_norm_rope_bwd_kernel))
    assert after_counts == warm_counts, f"qk_norm_rope mid-step recompile: {warm_counts} -> {after_counts}"
    log("  fused_qk_norm_rope: all sigs/layouts parity and zero mid-step compiles passed")


def test_fused_gemma4_norms_parity_and_warmup():
    torch.manual_seed(3)
    device = torch.device("cuda")
    h = 2816
    warm_gemma4_norm_kernels(h, dtype=torch.bfloat16, device=device)
    warm_counts = [
        _compiled_binaries(k)
        for k in (
            _post_attn_add_triple_norm_fwd_kernel,
            _post_attn_add_triple_norm_bwd_kernel,
            _dual_norm_add_norm_res_scalar_fwd_kernel,
            _dual_norm_add_norm_res_scalar_bwd_kernel,
        )
    ]

    b, s = 2, 137
    res = torch.randn(b, s, h, device=device, dtype=torch.bfloat16, requires_grad=True)
    attn = torch.randn(b, s, h, device=device, dtype=torch.bfloat16, requires_grad=True)
    ws = [torch.randn(h, device=device, dtype=torch.bfloat16, requires_grad=True) for _ in range(4)]

    res_r, attn_r = res.detach().clone().requires_grad_(True), attn.detach().clone().requires_grad_(True)
    ws_r = [w.detach().clone().requires_grad_(True) for w in ws]

    nr, nm, nrt, nmo = fused_post_attn_add_triple_norm(res, attn, *ws, h**-0.5, 1e-6)
    nr_r = res_r + _eager_rms_norm(attn_r, ws_r[0], 1e-6)
    nm_r = _eager_rms_norm(nr_r, ws_r[1], 1e-6)
    flat_r = nr_r.reshape(-1, h)
    nrt_r = _eager_rms_norm(flat_r, None, 1e-6) * ws_r[2] * (h**-0.5)
    nmo_r = _eager_rms_norm(flat_r, ws_r[3], 1e-6)

    for got, want in ((nr, nr_r), (nm, nm_r), (nrt, nrt_r), (nmo, nmo_r)):
        assert max_abs_rel_err(got, want) < 2e-2

    grads = [torch.randn_like(t) for t in (nr, nm, nrt, nmo)]
    torch.autograd.backward((nr, nm, nrt, nmo), grads)
    torch.autograd.backward((nr_r, nm_r, nrt_r, nmo_r), grads)
    assert fro_rel_err(res.grad, res_r.grad) < 1e-2
    assert fro_rel_err(attn.grad, attn_r.grad) < 1e-2
    for w, wr in zip(ws, ws_r, strict=True):
        assert fro_rel_err(w.grad, wr.grad) < 1e-2

    # Second kernel: 2D moe_out + 3D mlp_out + non-unit layer_scalar.
    res2 = torch.randn(b, s, h, device=device, dtype=torch.bfloat16, requires_grad=True)
    mlp2 = torch.randn(b, s, h, device=device, dtype=torch.bfloat16, requires_grad=True)
    moe2 = torch.randn(b * s, h, device=device, dtype=torch.bfloat16, requires_grad=True)
    ws2 = [torch.randn(h, device=device, dtype=torch.bfloat16, requires_grad=True) for _ in range(3)]
    scalar = torch.tensor([0.65], device=device, dtype=torch.bfloat16)

    r2_r, ml2_r, mo2_r = (t.detach().clone().requires_grad_(True) for t in (res2, mlp2, moe2))
    ws2_r = [w.detach().clone().requires_grad_(True) for w in ws2]

    out = fused_dual_norm_add_norm_res_scalar(res2, mlp2, moe2, *ws2, scalar, 1e-6)
    h1 = _eager_rms_norm(ml2_r, ws2_r[0], 1e-6)
    h2 = _eager_rms_norm(mo2_r.reshape(b, s, h), ws2_r[1], 1e-6)
    out_r = (r2_r + _eager_rms_norm(h1 + h2, ws2_r[2], 1e-6)) * scalar
    assert max_abs_rel_err(out, out_r) < 3e-2

    go = torch.randn_like(out)
    out.backward(go)
    out_r.backward(go)
    assert moe2.grad.shape == (b * s, h)
    for t, tr in ((res2, r2_r), (mlp2, ml2_r), (moe2, mo2_r), *zip(ws2, ws2_r, strict=True)):
        assert fro_rel_err(t.grad, tr.grad) < 2e-2

    after_counts = [
        _compiled_binaries(k)
        for k in (
            _post_attn_add_triple_norm_fwd_kernel,
            _post_attn_add_triple_norm_bwd_kernel,
            _dual_norm_add_norm_res_scalar_fwd_kernel,
            _dual_norm_add_norm_res_scalar_bwd_kernel,
        )
    ]
    assert after_counts == warm_counts, f"norms mid-step recompile: {warm_counts} -> {after_counts}"
    log("  fused_gemma4_norms: fwd+bwd parity and zero mid-step compiles passed")


def test_sonic_moe_fused_sort_matches_legacy():
    torch.manual_seed(4)
    device = torch.device("cuda")
    t, e, k, h, inter = 256, 16, 4, 256, 128
    experts = torch.randint(-1, e, (t, k), device=device, dtype=torch.long)
    counts = tuple(int((experts == i).sum()) for i in range(e))
    w_ref = torch.rand(t, k, device=device, dtype=torch.float32, requires_grad=True)
    x_ref = torch.randn(t, h, device=device, dtype=torch.bfloat16, requires_grad=True)
    w1_ref = (torch.randn(e, h, 2 * inter, device=device, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
    w2_ref = (torch.randn(e, inter, h, device=device, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
    combine = GluCombine.gelu_tanh()

    use_q = uses_quack_gather(x_ref, w1_ref, w2_ref)
    warm_route_sort_kernels(k, e, device)
    warm_sonic_route_sort_kernels(k, e, device, weight_dtype=torch.bfloat16, idx_tail_pad=QUACK_TILE_M if use_q else 0)
    warm_sonic_moe_kernels(e, h, inter, k, combine, device, torch.bfloat16)

    ti_r, sw_r, _, offs_r, inv_r = sort_routing_by_expert(experts, w_ref, e, counts)
    out_r = sonic_moe_ffn(x_ref, w1_ref, w2_ref, offs_r, ti_r, sw_r, inv_r, combine)

    w_new, x_new, w1_new, w2_new = (t_.detach().clone().requires_grad_(True) for t_ in (w_ref, x_ref, w1_ref, w2_ref))
    ti_n, sw_n, cu_n, inv_n = sort_routing_for_sonic_moe(
        experts, w_new, e, counts, weight_dtype=torch.bfloat16, idx_tail_pad=QUACK_TILE_M if use_q else 0
    )
    out_n = sonic_moe_ffn(
        x_new,
        w1_new,
        w2_new,
        cu_n[1:],
        ti_n,
        sw_n,
        inv_n,
        combine,
        cu_seqlens=cu_n if use_q else None,
        padded_idx_i32=ti_n if use_q else None,
    )
    assert max_abs_rel_err(out_n, out_r) < 1e-2

    g = torch.randn_like(out_r)
    out_r.backward(g)
    out_n.backward(g)
    for got, want in (
        (x_new.grad, x_ref.grad),
        (w1_new.grad, w1_ref.grad),
        (w2_new.grad, w2_ref.grad),
        (w_new.grad, w_ref.grad),
    ):
        assert fro_rel_err(got, want) < 1e-2
    log(f"  sonic_moe fused sort (use_quack={use_q}): fwd+bwd matches legacy")


def test_tiny_gemma4_end_to_end_fused_matches_unfused():
    device = torch.device("cuda")
    cfg = Gemma4TextConfig(**{**TINY_GEMMA4_MOE_CONFIG, "attn_implementation": "eager"})
    apply_gemma4_fused_modules(gemma4_modeling)

    torch.manual_seed(5)
    ids = torch.randint(0, cfg.vocab_size, (2, 32), device=device)

    unfused_env = {"HALO_GEMMA4_FUSED_MODULES": "0"}

    # 1. Exact fp32 parity against unfused reference (catches any forward/backward discrepancy down to 1e-4).
    ref_fp32 = Gemma4ForCausalLM(cfg).to(device=device, dtype=torch.float32).train()
    with torch.no_grad():
        for layer in ref_fp32.model.layers:
            if getattr(layer, "enable_moe_block", False):
                layer.router.proj.weight.mul_(25.0)
    base_state = {k: v.detach().clone() for k, v in ref_fp32.state_dict().items()}

    with patch.dict(os.environ, unfused_env):
        out_ref32 = ref_fp32(input_ids=ids, labels=ids.clone())
        out_ref32.loss.backward()
    ref32_grads = {n: p.grad.detach().clone() for n, p in ref_fp32.named_parameters() if p.grad is not None}

    fused_fp32 = Gemma4ForCausalLM(cfg).to(device=device, dtype=torch.float32).train()
    fused_fp32.load_state_dict(base_state)
    out_fused32 = fused_fp32(input_ids=ids, labels=ids.clone())
    out_fused32.loss.backward()
    delta32 = abs(out_fused32.loss.item() - out_ref32.loss.item())
    assert delta32 < 1e-4, f"fp32 loss drift {delta32}"
    fused32_grads = {n: p.grad for n, p in fused_fp32.named_parameters() if p.grad is not None}
    assert fused32_grads.keys() == ref32_grads.keys()
    cos32 = {n: cos_sim(fused32_grads[n], ref32_grads[n], label=n) for n in ref32_grads}
    worst32 = min(cos32, key=cos32.get)
    log(f"  tiny gemma4 e2e [fp32]: loss Δ={delta32:.2e}, worst grad cos={cos32[worst32]:.5f} at {worst32}")
    assert cos32[worst32] > 0.9999, f"fp32 grad {worst32} diverged: {cos32[worst32]}"

    # 2. bf16 parity pinned against the fp32 oracle (eager bf16 uses low-precision bf16 atomics in router
    # IndexBackward0 while fused accumulates in fp32, so pin both against the fp32 oracle).
    eager_bf16 = Gemma4ForCausalLM(cfg).to(device=device, dtype=torch.bfloat16).train()
    eager_bf16.load_state_dict(base_state)
    with patch.dict(os.environ, unfused_env):
        out_eager16 = eager_bf16(input_ids=ids, labels=ids.clone())
        out_eager16.loss.backward()
    eager16_grads = {n: p.grad for n, p in eager_bf16.named_parameters() if p.grad is not None}

    fused_bf16 = Gemma4ForCausalLM(cfg).to(device=device, dtype=torch.bfloat16).train()
    fused_bf16.load_state_dict(base_state)
    out_fused16 = fused_bf16(input_ids=ids, labels=ids.clone())
    out_fused16.loss.backward()
    fused16_grads = {n: p.grad for n, p in fused_bf16.named_parameters() if p.grad is not None}
    assert fused16_grads.keys() == ref32_grads.keys()

    delta16 = abs(out_fused16.loss.item() - out_ref32.loss.item())
    eager_delta16 = abs(out_eager16.loss.item() - out_ref32.loss.item())
    cos_fused_vs_32 = {n: cos_sim(fused16_grads[n].float(), ref32_grads[n], label=n) for n in ref32_grads}
    cos_eager_vs_32 = {n: cos_sim(eager16_grads[n].float(), ref32_grads[n], label=n) for n in ref32_grads}
    worst16 = min(cos_fused_vs_32, key=cos_fused_vs_32.get)
    log(
        f"  tiny gemma4 e2e [bf16 vs fp32 oracle]: loss Δ={delta16:.2e} (eager {eager_delta16:.2e}), "
        f"worst grad cos={cos_fused_vs_32[worst16]:.5f} (eager {cos_eager_vs_32[worst16]:.5f}) at {worst16}"
    )
    assert delta16 < 2e-2, f"bf16 loss drift {delta16}"
    for name in ref32_grads:
        assert cos_fused_vs_32[name] > min(0.99, cos_eager_vs_32[name] - 0.02), (
            f"bf16 grad {name} worse than eager vs fp32 oracle: fused={cos_fused_vs_32[name]:.5f}, "
            f"eager={cos_eager_vs_32[name]:.5f}"
        )


@gpu_test_main(exact_world_size=1, prefix="gemma4_fused_kernels", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "triton_mask_analysis", test_triton_mask_analysis_matches_eager)
    record_check(checks, "batch_packed_flex", test_batch_packed_flex_matches_sdpa)
    with patch.dict(os.environ, {"HALO_GEMMA4_FUSED_MODULES": "1"}):
        record_check(checks, "gemma4_router", test_gemma4_router_parity_and_warmup)
        record_check(checks, "fused_qk_norm_rope", test_fused_qk_norm_rope_parity_layouts_and_warmup)
        record_check(checks, "fused_gemma4_norms", test_fused_gemma4_norms_parity_and_warmup)
        record_check(checks, "tiny_gemma4_e2e", test_tiny_gemma4_end_to_end_fused_matches_unfused)
    record_check(checks, "sonic_moe_fused_sort", test_sonic_moe_fused_sort_matches_legacy)
    return {"checks": checks}


if __name__ == "__main__":
    run()
