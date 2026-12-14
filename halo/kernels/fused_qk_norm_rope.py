"""Fused Triton QK-Norm + RoPE + V-Norm + layout transpose for Gemma 4 attention.

Replaces 16 forward and 28 backward launches per layer with 1 forward + 2 backward kernels, emitting Q/K/V directly in
the consumer's contiguous layout (``hbs_d``, ``bshd``, or ``bhsd``) without saving post-norm Q/K buffers."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.kernels.fused_gemma4_norms import gemma4_fused_modules_enabled

_BWD_PERSISTENT_CTAS = 148
_MAX_FUSED_HEAD_DIM = 1024

_warmed_qknorm_rope_keys: set[tuple] = set()


def _alloc_out_tensor(
    batch: int, heads: int, seq: int, head_dim: int, *, layout: str, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Allocate a ``[B, H, S, D]`` view backed by contiguous memory in ``layout`` (``hbs_d``, ``bshd``, or ``bhsd``)."""
    if layout == "hbs_d":
        return torch.empty((heads, batch, seq, head_dim), device=device, dtype=dtype).transpose(0, 1)
    if layout == "bshd":
        return torch.empty((batch, seq, heads, head_dim), device=device, dtype=dtype).transpose(1, 2)
    if layout == "bhsd":
        return torch.empty((batch, heads, seq, head_dim), device=device, dtype=dtype)
    raise ValueError(f"Unsupported out_layout {layout!r}; expected 'hbs_d', 'bshd', or 'bhsd'")


@triton.jit
def _load_split_f32(ptr, base, offs, mask, HALF_D: tl.constexpr, EVICT_FIRST: tl.constexpr):
    if EVICT_FIRST:
        a = tl.load(ptr + base + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        b = tl.load(ptr + base + HALF_D + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    else:
        a = tl.load(ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(ptr + base + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)
    return a, b


@triton.jit
def _store_split(ptr, base, a, b, offs, mask, HALF_D: tl.constexpr):
    tl.store(ptr + base + offs, a, mask=mask)
    tl.store(ptr + base + HALF_D + offs, b, mask=mask)


@triton.jit
def _rms_norm_split_rstd(x1_f, x2_f, mask, inv_d, eps):
    return tl.math.rsqrt(tl.sum(tl.where(mask, x1_f * x1_f + x2_f * x2_f, 0.0), axis=0) * inv_d + eps)


@triton.jit
def _rms_norm_split_bwd_dx(x1_f, x2_f, g1, g2, rstd, mask, inv_d):
    c = tl.sum(tl.where(mask, g1 * x1_f + g2 * x2_f, 0.0), axis=0) * (rstd * rstd * inv_d)
    return rstd * (g1 - x1_f * c), rstd * (g2 - x2_f * c)


@triton.jit
def _apply_weighted_norm_rope_store(
    x1_f,
    x2_f,
    rstd,
    in_ptr,
    w_ptr,
    cos_ptr,
    sin_ptr,
    cos_base,
    out_ptr,
    out_base,
    offs,
    mask,
    HALF_D: tl.constexpr,
):
    in_ty = in_ptr.dtype.element_ty
    out_ty = out_ptr.dtype.element_ty
    w1, w2 = _load_split_f32(w_ptr, 0, offs, mask, HALF_D, False)
    y1 = (x1_f * rstd * w1).to(in_ty).to(tl.float32)
    y2 = (x2_f * rstd * w2).to(in_ty).to(tl.float32)
    c1, c2 = _load_split_f32(cos_ptr, cos_base, offs, mask, HALF_D, False)
    s1, s2 = _load_split_f32(sin_ptr, cos_base, offs, mask, HALF_D, False)
    o1 = ((y1 * c1).to(out_ty).to(tl.float32) + ((-y2) * s1).to(out_ty).to(tl.float32)).to(out_ty)
    o2 = ((y2 * c2).to(out_ty).to(tl.float32) + (y1 * s2).to(out_ty).to(tl.float32)).to(out_ty)
    _store_split(out_ptr, out_base, o1, o2, offs, mask, HALF_D)


@triton.jit
def _inv_rope_grad(grad_ptr, grad_base, cos_ptr, sin_ptr, cos_base, offs, mask, HALF_D: tl.constexpr):
    c1, c2 = _load_split_f32(cos_ptr, cos_base, offs, mask, HALF_D, False)
    s1, s2 = _load_split_f32(sin_ptr, cos_base, offs, mask, HALF_D, False)
    do1, do2 = _load_split_f32(grad_ptr, grad_base, offs, mask, HALF_D, True)
    # Inverse RoPE: dy1 = do1 * c1 + do2 * s2, dy2 = do2 * c2 - do1 * s1.
    return do1 * c1 + do2 * s2, do2 * c2 - do1 * s1


@triton.jit(
    do_not_specialize=[
        "seq_len",
        "n_tokens",
        "hq",
        "hkv",
        "cos_sb",
        "cos_ss",
        "oq_sb",
        "oq_sh",
        "oq_ss",
        "ok_sb",
        "ok_sh",
        "ok_ss",
        "ov_sb",
        "ov_sh",
        "ov_ss",
        "eps",
    ]
)
def _qkv_norm_rope_fwd_kernel(
    q_in_ptr,
    k_in_ptr,
    v_in_ptr,
    wq_ptr,
    wk_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    rstd_q_ptr,
    rstd_k_ptr,
    rstd_v_ptr,
    seq_len,
    n_tokens,
    hq,
    hkv,
    cos_sb,
    cos_ss,
    oq_sb,
    oq_sh,
    oq_ss,
    ok_sb,
    ok_sh,
    ok_ss,
    ov_sb,
    ov_sh,
    ov_ss,
    eps,
    HEAD_DIM: tl.constexpr,
    HALF_D: tl.constexpr,
    HALF_PAD: tl.constexpr,
    HAS_KV: tl.constexpr,
    K_EQ_V: tl.constexpr,
):
    """Fused forward for Q (RMSNorm + RoPE), K (RMSNorm + RoPE), and V (weightless RMSNorm) in one launch.

    Grid: ``(B * S, H_q + H_kv)`` when ``K_EQ_V`` or ``not HAS_KV`` (``H_q`` only when ``not HAS_KV``),
    or ``(B * S, H_q + 2 * H_kv)`` when K and V have distinct inputs.
    """
    tok = tl.program_id(0).to(tl.int64)
    if tok >= n_tokens:
        return
    slot = tl.program_id(1).to(tl.int64)
    b = tok // seq_len
    s = tok % seq_len

    offs = tl.arange(0, HALF_PAD)
    mask = offs < HALF_D
    inv_d = 1.0 / HEAD_DIM
    z64 = tl.zeros((), dtype=tl.int64)
    cos_base = b * (z64 + cos_sb) + s * (z64 + cos_ss)

    if slot < hq:
        h = slot
        x1_f, x2_f = _load_split_f32(q_in_ptr, (tok * hq + h) * HEAD_DIM, offs, mask, HALF_D, False)
        rstd = _rms_norm_split_rstd(x1_f, x2_f, mask, inv_d, eps)
        tl.store(rstd_q_ptr + tok * hq + h, rstd)
        out_base = b * (z64 + oq_sb) + h * (z64 + oq_sh) + s * (z64 + oq_ss)
        _apply_weighted_norm_rope_store(
            x1_f, x2_f, rstd, q_in_ptr, wq_ptr, cos_ptr, sin_ptr, cos_base, q_out_ptr, out_base, offs, mask, HALF_D
        )
        return

    if HAS_KV:
        if slot < hq + hkv:
            h = slot - hq
            x1_f, x2_f = _load_split_f32(k_in_ptr, (tok * hkv + h) * HEAD_DIM, offs, mask, HALF_D, False)
            rstd = _rms_norm_split_rstd(x1_f, x2_f, mask, inv_d, eps)
            tl.store(rstd_k_ptr + tok * hkv + h, rstd)
            if K_EQ_V:
                v_out_ty = v_out_ptr.dtype.element_ty
                v_base = b * (z64 + ov_sb) + h * (z64 + ov_sh) + s * (z64 + ov_ss)
                _store_split(
                    v_out_ptr, v_base, (x1_f * rstd).to(v_out_ty), (x2_f * rstd).to(v_out_ty), offs, mask, HALF_D
                )
            out_base = b * (z64 + ok_sb) + h * (z64 + ok_sh) + s * (z64 + ok_ss)
            _apply_weighted_norm_rope_store(
                x1_f, x2_f, rstd, k_in_ptr, wk_ptr, cos_ptr, sin_ptr, cos_base, k_out_ptr, out_base, offs, mask, HALF_D
            )
            return

        if not K_EQ_V:
            h = slot - hq - hkv
            if h < hkv:
                x1_f, x2_f = _load_split_f32(v_in_ptr, (tok * hkv + h) * HEAD_DIM, offs, mask, HALF_D, False)
                rstd = _rms_norm_split_rstd(x1_f, x2_f, mask, inv_d, eps)
                tl.store(rstd_v_ptr + tok * hkv + h, rstd)
                v_out_ty = v_out_ptr.dtype.element_ty
                v_base = b * (z64 + ov_sb) + h * (z64 + ov_sh) + s * (z64 + ov_ss)
                _store_split(
                    v_out_ptr, v_base, (x1_f * rstd).to(v_out_ty), (x2_f * rstd).to(v_out_ty), offs, mask, HALF_D
                )


@triton.jit(
    do_not_specialize=[
        "seq_len",
        "n_tokens",
        "hq",
        "hkv",
        "n_ctas",
        "cos_sb",
        "cos_ss",
        "dq_sb",
        "dq_sh",
        "dq_ss",
        "dk_sb",
        "dk_sh",
        "dk_ss",
        "dv_sb",
        "dv_sh",
        "dv_ss",
        "has_dq",
        "has_dk",
        "has_dv",
        "need_dq",
        "need_dk",
        "need_dv",
        "need_dwq",
        "need_dwk",
    ]
)
def _qkv_norm_rope_bwd_kernel(
    dq_out_ptr,
    dk_out_ptr,
    dv_out_ptr,
    q_in_ptr,
    k_in_ptr,
    v_in_ptr,
    wq_ptr,
    wk_ptr,
    cos_ptr,
    sin_ptr,
    rstd_q_ptr,
    rstd_k_ptr,
    rstd_v_ptr,
    dq_in_ptr,
    dk_in_ptr,
    dv_in_ptr,
    dw_partial_ptr,
    seq_len,
    n_tokens,
    hq,
    hkv,
    n_ctas,
    cos_sb,
    cos_ss,
    dq_sb,
    dq_sh,
    dq_ss,
    dk_sb,
    dk_sh,
    dk_ss,
    dv_sb,
    dv_sh,
    dv_ss,
    has_dq,
    has_dk,
    has_dv,
    need_dq,
    need_dk,
    need_dv,
    need_dwq,
    need_dwk,
    HEAD_DIM: tl.constexpr,
    HALF_D: tl.constexpr,
    HALF_PAD: tl.constexpr,
    HAS_KV: tl.constexpr,
    K_EQ_V: tl.constexpr,
):
    """Persistent single-launch backward for Q (role 0) and K+V (role 1).

    Reads arbitrarily strided ``(dQ, dK, dV)`` straight from attention, applies inverse RoPE + RMSNorm backward in
    registers, writes contiguous ``[B, S, H, D]`` ``(dq_in, dk_in, dv_in)``, and accumulates ``dw_partial [2, C, D]``.
    When ``K_EQ_V``, sums ``dk_from_knorm_rope + dk_from_vnorm`` in registers with a single load of ``k_in``.
    """
    pid = tl.program_id(0).to(tl.int64)
    role = tl.program_id(1)
    offs = tl.arange(0, HALF_PAD)
    mask = offs < HALF_D
    inv_d = 1.0 / HEAD_DIM
    z64 = tl.zeros((), dtype=tl.int64)
    n_ctas64 = z64 + n_ctas
    seq64 = z64 + seq_len

    dw1_acc = tl.zeros((HALF_PAD,), dtype=tl.float32)
    dw2_acc = tl.zeros((HALF_PAD,), dtype=tl.float32)

    if role == 0:
        if has_dq:
            w1, w2 = _load_split_f32(wq_ptr, 0, offs, mask, HALF_D, False)
            out_ty = dq_in_ptr.dtype.element_ty
            total = (z64 + n_tokens) * (z64 + hq)
            idx = pid
            while idx < total:
                tok = idx // hq
                h = idx % hq
                b = tok // seq64
                s = tok % seq64
                cos_base = b * (z64 + cos_sb) + s * (z64 + cos_ss)
                go_base = b * (z64 + dq_sb) + h * (z64 + dq_sh) + s * (z64 + dq_ss)
                dy1, dy2 = _inv_rope_grad(dq_out_ptr, go_base, cos_ptr, sin_ptr, cos_base, offs, mask, HALF_D)

                in_base = idx * HEAD_DIM
                x1_f, x2_f = _load_split_f32(q_in_ptr, in_base, offs, mask, HALF_D, True)
                rstd = tl.load(rstd_q_ptr + idx)

                if need_dwq:
                    dw1_acc += dy1 * (x1_f * rstd)
                    dw2_acc += dy2 * (x2_f * rstd)

                if need_dq:
                    dx1, dx2 = _rms_norm_split_bwd_dx(x1_f, x2_f, dy1 * w1, dy2 * w2, rstd, mask, inv_d)
                    _store_split(dq_in_ptr, in_base, dx1.to(out_ty), dx2.to(out_ty), offs, mask, HALF_D)
                idx += n_ctas64

        if need_dwq:
            _store_split(dw_partial_ptr, pid * HEAD_DIM, dw1_acc, dw2_acc, offs, mask, HALF_D)
        return

    # role == 1: K (RMSNorm + RoPE) and V (weightless RMSNorm).
    if HAS_KV:
        w1, w2 = _load_split_f32(wk_ptr, 0, offs, mask, HALF_D, False)
        k_out_ty = dk_in_ptr.dtype.element_ty
        v_out_ty = dv_in_ptr.dtype.element_ty
        total_kv = (z64 + n_tokens) * (z64 + hkv)
        idx = pid
        while idx < total_kv:
            tok = idx // hkv
            h = idx % hkv
            b = tok // seq64
            s = tok % seq64
            in_base = idx * HEAD_DIM

            dxk1 = tl.zeros((HALF_PAD,), dtype=tl.float32)
            dxk2 = tl.zeros((HALF_PAD,), dtype=tl.float32)

            need_k_block = (has_dk | has_dv) != 0 if K_EQ_V else (has_dk != 0)
            if need_k_block:
                x1_f, x2_f = _load_split_f32(k_in_ptr, in_base, offs, mask, HALF_D, True)
                rstd_k = tl.load(rstd_k_ptr + idx)

                if has_dk != 0:
                    cos_base = b * (z64 + cos_sb) + s * (z64 + cos_ss)
                    gk_base = b * (z64 + dk_sb) + h * (z64 + dk_sh) + s * (z64 + dk_ss)
                    dy1, dy2 = _inv_rope_grad(dk_out_ptr, gk_base, cos_ptr, sin_ptr, cos_base, offs, mask, HALF_D)
                    if need_dwk != 0:
                        dw1_acc += dy1 * (x1_f * rstd_k)
                        dw2_acc += dy2 * (x2_f * rstd_k)
                    if need_dk != 0:
                        dxk1, dxk2 = _rms_norm_split_bwd_dx(x1_f, x2_f, dy1 * w1, dy2 * w2, rstd_k, mask, inv_d)

                if K_EQ_V:  # noqa: SIM102 - keep constexpr branch separate for Triton dead-code pruning
                    if (has_dv & need_dk) != 0:
                        gv_base = b * (z64 + dv_sb) + h * (z64 + dv_sh) + s * (z64 + dv_ss)
                        dv1, dv2 = _load_split_f32(dv_out_ptr, gv_base, offs, mask, HALF_D, True)
                        vdx1, vdx2 = _rms_norm_split_bwd_dx(x1_f, x2_f, dv1, dv2, rstd_k, mask, inv_d)
                        dxk1 += vdx1
                        dxk2 += vdx2

                if need_dk != 0:
                    _store_split(dk_in_ptr, in_base, dxk1.to(k_out_ty), dxk2.to(k_out_ty), offs, mask, HALF_D)

            if not K_EQ_V:  # noqa: SIM102 - keep constexpr branch separate for Triton dead-code pruning
                if (has_dv & need_dv) != 0:
                    vx1_f, vx2_f = _load_split_f32(v_in_ptr, in_base, offs, mask, HALF_D, True)
                    rstd_v = tl.load(rstd_v_ptr + idx)
                    gv_base = b * (z64 + dv_sb) + h * (z64 + dv_sh) + s * (z64 + dv_ss)
                    dv1, dv2 = _load_split_f32(dv_out_ptr, gv_base, offs, mask, HALF_D, True)
                    dxv1, dxv2 = _rms_norm_split_bwd_dx(vx1_f, vx2_f, dv1, dv2, rstd_v, mask, inv_d)
                    _store_split(dv_in_ptr, in_base, dxv1.to(v_out_ty), dxv2.to(v_out_ty), offs, mask, HALF_D)

            idx += n_ctas64

        if need_dwk:
            _store_split(dw_partial_ptr, (n_ctas64 + pid) * HEAD_DIM, dw1_acc, dw2_acc, offs, mask, HALF_D)


class _FusedQKVNormRoPE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_raw: torch.Tensor,
        k_raw: torch.Tensor | None,
        v_raw: torch.Tensor | None,
        w_q: torch.Tensor,
        w_k: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eps: float,
        out_layout: str,
        k_eq_v: bool,
    ):
        batch, seq_len, hq, head_dim = q_raw.shape
        device = q_raw.device
        q_c = q_raw.contiguous()
        wq_c = w_q.contiguous()
        cos_c = cos.contiguous()
        sin_c = sin.contiguous()
        has_kv = k_raw is not None
        hkv = k_raw.shape[2] if has_kv else 0
        k_c = k_raw.contiguous() if has_kv else None
        v_c = (None if k_eq_v else v_raw.contiguous()) if (has_kv and v_raw is not None) else None
        wk_c = w_k.contiguous() if (has_kv and w_k is not None) else None

        rot_dtype = torch.promote_types(q_c.dtype, cos_c.dtype)
        q_out = _alloc_out_tensor(batch, hq, seq_len, head_dim, layout=out_layout, device=device, dtype=rot_dtype)
        k_out = (
            _alloc_out_tensor(batch, hkv, seq_len, head_dim, layout=out_layout, device=device, dtype=rot_dtype)
            if has_kv
            else None
        )
        v_dtype = (k_c.dtype if k_eq_v else v_c.dtype) if has_kv else q_c.dtype
        v_out = (
            _alloc_out_tensor(batch, hkv, seq_len, head_dim, layout=out_layout, device=device, dtype=v_dtype)
            if has_kv
            else None
        )

        n_tokens = batch * seq_len
        rstd_q = torch.empty((n_tokens, hq), dtype=torch.float32, device=device)
        rstd_k = torch.empty((n_tokens, hkv), dtype=torch.float32, device=device) if has_kv else rstd_q
        rstd_v = (
            torch.empty((n_tokens, hkv), dtype=torch.float32, device=device) if (has_kv and not k_eq_v) else rstd_k
        )

        if n_tokens > 0:
            half_d = head_dim // 2
            half_pad = triton.next_power_of_2(half_d)
            cos_sb = cos_c.stride(0) if cos_c.shape[0] > 1 else 0
            cos_ss = cos_c.stride(1)
            oq_sb, oq_sh, oq_ss = q_out.stride(0), q_out.stride(1), q_out.stride(2)
            ok_sb, ok_sh, ok_ss = (
                (k_out.stride(0), k_out.stride(1), k_out.stride(2)) if k_out is not None else (0, 0, 0)
            )
            ov_sb, ov_sh, ov_ss = (
                (v_out.stride(0), v_out.stride(1), v_out.stride(2)) if v_out is not None else (0, 0, 0)
            )
            n_slots = hq + (hkv if (has_kv and k_eq_v) else (2 * hkv if has_kv else 0))
            _qkv_norm_rope_fwd_kernel[(n_tokens, n_slots)](
                q_c,
                k_c if k_c is not None else q_c,
                v_c if v_c is not None else (k_c if k_c is not None else q_c),
                wq_c,
                wk_c if wk_c is not None else wq_c,
                cos_c,
                sin_c,
                q_out,
                k_out if k_out is not None else q_out,
                v_out if v_out is not None else q_out,
                rstd_q,
                rstd_k,
                rstd_v,
                seq_len,
                n_tokens,
                hq,
                hkv,
                cos_sb,
                cos_ss,
                oq_sb,
                oq_sh,
                oq_ss,
                ok_sb,
                ok_sh,
                ok_ss,
                ov_sb,
                ov_sh,
                ov_ss,
                float(eps),
                HEAD_DIM=head_dim,
                HALF_D=half_d,
                HALF_PAD=half_pad,
                HAS_KV=has_kv,
                K_EQ_V=k_eq_v,
                num_warps=4 if half_pad >= 128 else 2,
            )

        ctx.save_for_backward(
            q_c,
            k_c,
            v_c,
            wq_c,
            wk_c,
            cos_c,
            sin_c,
            rstd_q,
            rstd_k if has_kv else None,
            rstd_v if (has_kv and not k_eq_v) else None,
        )
        ctx.has_kv = has_kv
        ctx.k_eq_v = k_eq_v
        ctx.hq = hq
        ctx.hkv = hkv
        ctx.seq_len = seq_len
        ctx.batch = batch
        ctx.head_dim = head_dim
        ctx.set_materialize_grads(False)
        return q_out, k_out, v_out

    @staticmethod
    def backward(ctx, grad_q: torch.Tensor | None, grad_k: torch.Tensor | None, grad_v: torch.Tensor | None):
        q_c, k_c, v_c, wq_c, wk_c, cos_c, sin_c, rstd_q, rstd_k, rstd_v = ctx.saved_tensors
        has_kv = ctx.has_kv
        k_eq_v = ctx.k_eq_v
        hq, hkv = ctx.hq, ctx.hkv
        batch, seq_len, head_dim = ctx.batch, ctx.seq_len, ctx.head_dim
        n_tokens = batch * seq_len
        device = q_c.device

        need_q, need_k, need_v, need_wq, need_wk = ctx.needs_input_grad[:5]
        has_dq = grad_q is not None and (need_q or need_wq)
        has_dk = has_kv and grad_k is not None and (need_k or need_wk)
        has_dv = has_kv and grad_v is not None and (need_k if k_eq_v else need_v)
        need_dwq = bool(need_wq and grad_q is not None)
        need_dwk = bool(has_kv and need_wk and grad_k is not None)

        if not (has_dq or has_dk or has_dv):
            return None, None, None, None, None, None, None, None, None, None

        dq_in = torch.empty_like(q_c) if (need_q and grad_q is not None) else None
        dk_in = (
            torch.empty_like(k_c)
            if (has_kv and need_k and (grad_k is not None or (k_eq_v and grad_v is not None)))
            else None
        )
        dv_in = torch.empty_like(v_c) if (has_kv and not k_eq_v and need_v and grad_v is not None) else None

        if n_tokens == 0:
            dwq = torch.zeros_like(wq_c) if need_dwq else None
            dwk = torch.zeros_like(wk_c) if need_dwk else None
            return dq_in, dk_in, dv_in, dwq, dwk, None, None, None, None, None

        # Unit-stride last dim is required for coalesced vector loads; transpose/head-major views already satisfy this.
        if grad_q is not None and grad_q.stride(-1) != 1:
            grad_q = grad_q.contiguous()
        if grad_k is not None and grad_k.stride(-1) != 1:
            grad_k = grad_k.contiguous()
        if grad_v is not None and grad_v.stride(-1) != 1:
            grad_v = grad_v.contiguous()

        half_d = head_dim // 2
        half_pad = triton.next_power_of_2(half_d)
        n_ctas = max(1, min(n_tokens * hq, _BWD_PERSISTENT_CTAS))
        dw_partial = (
            torch.empty((2, n_ctas, head_dim), dtype=torch.float32, device=device)
            if (need_dwq or need_dwk)
            else torch.empty(0, dtype=torch.float32, device=device)
        )
        cos_sb = cos_c.stride(0) if cos_c.shape[0] > 1 else 0
        cos_ss = cos_c.stride(1)
        dq_sb, dq_sh, dq_ss = (
            (grad_q.stride(0), grad_q.stride(1), grad_q.stride(2)) if grad_q is not None else (0, 0, 0)
        )
        dk_sb, dk_sh, dk_ss = (
            (grad_k.stride(0), grad_k.stride(1), grad_k.stride(2)) if grad_k is not None else (0, 0, 0)
        )
        dv_sb, dv_sh, dv_ss = (
            (grad_v.stride(0), grad_v.stride(1), grad_v.stride(2)) if grad_v is not None else (0, 0, 0)
        )

        rot_dtype = torch.promote_types(q_c.dtype, cos_c.dtype)
        dummy_dq_out = grad_q if grad_q is not None else torch.empty(0, dtype=rot_dtype, device=device)
        dummy_dk_out = grad_k if grad_k is not None else torch.empty(0, dtype=rot_dtype, device=device)
        v_dtype = (k_c.dtype if k_eq_v else v_c.dtype) if has_kv else q_c.dtype
        dummy_dv_out = grad_v if grad_v is not None else torch.empty(0, dtype=v_dtype, device=device)
        dummy_dq_in = dq_in if dq_in is not None else torch.empty(0, dtype=q_c.dtype, device=device)
        k_dtype = k_c.dtype if k_c is not None else q_c.dtype
        dummy_dk_in = dk_in if dk_in is not None else torch.empty(0, dtype=k_dtype, device=device)
        dummy_dv_in = dv_in if dv_in is not None else torch.empty(0, dtype=v_dtype, device=device)

        _qkv_norm_rope_bwd_kernel[(n_ctas, 2 if has_kv else 1)](
            dummy_dq_out,
            dummy_dk_out,
            dummy_dv_out,
            q_c,
            k_c if k_c is not None else q_c,
            v_c if v_c is not None else (k_c if k_c is not None else q_c),
            wq_c,
            wk_c if wk_c is not None else wq_c,
            cos_c,
            sin_c,
            rstd_q,
            rstd_k if rstd_k is not None else rstd_q,
            rstd_v if rstd_v is not None else (rstd_k if rstd_k is not None else rstd_q),
            dummy_dq_in,
            dummy_dk_in,
            dummy_dv_in,
            dw_partial,
            seq_len,
            n_tokens,
            hq,
            hkv,
            n_ctas,
            cos_sb,
            cos_ss,
            dq_sb,
            dq_sh,
            dq_ss,
            dk_sb,
            dk_sh,
            dk_ss,
            dv_sb,
            dv_sh,
            dv_ss,
            int(has_dq),
            int(has_dk),
            int(has_dv),
            int(dq_in is not None),
            int(dk_in is not None),
            int(dv_in is not None),
            int(need_dwq),
            int(need_dwk),
            HEAD_DIM=head_dim,
            HALF_D=half_d,
            HALF_PAD=half_pad,
            HAS_KV=has_kv,
            K_EQ_V=k_eq_v,
            num_warps=4 if half_pad >= 128 else 2,
        )

        dwq = None
        dwk = None
        if need_dwq and need_dwk:
            dw_sum = dw_partial.sum(dim=1)
            dwq = dw_sum[0].to(wq_c.dtype)
            dwk = dw_sum[1].to(wk_c.dtype)
        elif need_dwq:
            dwq = dw_partial[0].sum(dim=0).to(wq_c.dtype)
        elif need_dwk:
            dwk = dw_partial[1].sum(dim=0).to(wk_c.dtype)

        return dq_in, dk_in, dv_in, dwq, dwk, None, None, None, None, None


def _eager_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    c = cos.unsqueeze(2)
    s = sin.unsqueeze(2)
    half = x.shape[-1] // 2
    rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return (x * c) + (rot * s)


def fused_gemma4_qkv_norm_rope(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor | None,
    v_raw: torch.Tensor | None,
    w_q: torch.Tensor,
    w_k: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    *,
    out_layout: str = "bhsd",
    k_eq_v: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Fused Q/K RMSNorm + RoPE + weightless V RMSNorm returning ``(Q, K, V)`` shaped ``[B, H, S, D]``."""
    head_dim = q_raw.shape[-1]
    if q_raw.is_cuda and gemma4_fused_modules_enabled() and head_dim % 2 == 0 and 2 <= head_dim <= _MAX_FUSED_HEAD_DIM:
        return _FusedQKVNormRoPE.apply(
            q_raw,
            k_raw,
            None if k_eq_v else v_raw,
            w_q,
            w_k,
            cos,
            sin,
            eps,
            out_layout,
            k_eq_v,
        )

    def _norm(x: torch.Tensor, w: torch.Tensor | None) -> torch.Tensor:
        return F.rms_norm(x.float(), (x.shape[-1],), None if w is None else w.float(), eps).type_as(x)

    q = _eager_rope(_norm(q_raw, w_q), cos, sin).transpose(1, 2)
    if k_raw is None:
        return q, None, None
    v_src = k_raw if k_eq_v else v_raw
    k = _eager_rope(_norm(k_raw, w_k), cos, sin).transpose(1, 2)
    v = _norm(v_src, None).transpose(1, 2)
    return q, k, v


def warm_gemma4_qk_norm_rope_kernels(
    signatures: set[tuple[int, int, int, bool, bool]],
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    """Precompile QK-Norm+RoPE Triton kernels for every ``(hq, hkv, head_dim, has_kv, k_eq_v)`` layer signature."""
    if not (device.type == "cuda" and gemma4_fused_modules_enabled()):
        return
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    with (
        torch.inference_mode(False),
        torch.enable_grad(),
        torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
    ):
        for hq, hkv, head_dim, has_kv, k_eq_v in sorted(signatures):
            if head_dim % 2 != 0 or head_dim > _MAX_FUSED_HEAD_DIM:
                continue
            key = (head_dim, has_kv, k_eq_v, dtype, dev_idx)
            if key in _warmed_qknorm_rope_keys:
                continue
            _warmed_qknorm_rope_keys.add(key)
            q = torch.zeros((1, 4, hq, head_dim), device=device, dtype=dtype, requires_grad=True)
            wq = torch.ones((head_dim,), device=device, dtype=dtype, requires_grad=True)
            cos = torch.ones((1, 4, head_dim), device=device, dtype=dtype)
            sin = torch.zeros((1, 4, head_dim), device=device, dtype=dtype)
            if has_kv:
                k = torch.zeros((1, 4, hkv, head_dim), device=device, dtype=dtype, requires_grad=True)
                v = (
                    None
                    if k_eq_v
                    else torch.zeros((1, 4, hkv, head_dim), device=device, dtype=dtype, requires_grad=True)
                )
                wk = torch.ones((head_dim,), device=device, dtype=dtype, requires_grad=True)
                qo, ko, vo = fused_gemma4_qkv_norm_rope(
                    q, k, v, wq, wk, cos, sin, 1e-6, out_layout="hbs_d", k_eq_v=k_eq_v
                )
                inputs = (q, k, wq, wk) if k_eq_v else (q, k, v, wq, wk)
                torch.autograd.grad(qo.sum() + ko.sum() + vo.sum(), inputs)
            else:
                qo, _, _ = fused_gemma4_qkv_norm_rope(
                    q, None, None, wq, None, cos, sin, 1e-6, out_layout="hbs_d", k_eq_v=False
                )
                torch.autograd.grad(qo.sum(), (q, wq))
