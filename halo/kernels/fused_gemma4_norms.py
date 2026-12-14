"""Fused Triton decoder-layer norm, residual, and layer-scalar kernels for Gemma 4 MoE.

Fuses ``post_attention_layernorm(attn_out) + residual`` with the three downstream norms sharing that residual, and
fuses ``(residual + norm_post(norm1(mlp) + norm2(moe))) * layer_scalar`` — cutting 13 forward + 26 backward launches
per layer to 2 forward + 4 backward while avoiding saved intermediate activation buffers."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import env_flag

_MAX_FUSED_HIDDEN = 8192
_BWD_PERSISTENT_CTAS = 148

_warmed_norm_keys: set[tuple] = set()


def gemma4_fused_modules_enabled() -> bool:
    """Whether Halo's opt-in fused Gemma 4 attention, router, and decoder-layer norm kernels are enabled
    (``HALO_GEMMA4_FUSED_MODULES=1``, default off: fp32-accumulated router/RoPE rounding shifts Gemma 4 step-1
    gradients relative to eager bf16 at ``4096x2``)."""
    return env_flag("HALO_GEMMA4_FUSED_MODULES", False)


def _num_warps_for_block(block_h: int) -> int:
    if block_h >= 4096:
        return 16
    if block_h >= 2048:
        return 8
    return 4


@triton.jit
def _rms_norm_rstd(x_f, mask, inv_h, eps):
    return tl.math.rsqrt(tl.sum(tl.where(mask, x_f * x_f, 0.0), axis=0) * inv_h + eps)


@triton.jit
def _rms_norm_bwd_dx(x_f, g, rstd, mask, inv_h):
    c = tl.sum(tl.where(mask, g * x_f, 0.0), axis=0) * (rstd * rstd * inv_h)
    return rstd * (g - x_f * c)


@triton.jit(do_not_specialize=["n_rows", "scalar_root_size", "eps"])
def _post_attn_add_triple_norm_fwd_kernel(
    res_ptr,
    attn_ptr,
    w_post_attn_ptr,
    w_pre_mlp_ptr,
    w_router_scale_ptr,
    w_pre_moe_ptr,
    new_res_ptr,
    norm_mlp_ptr,
    norm_router_ptr,
    norm_moe_ptr,
    rstd_attn_ptr,
    rstd_res_ptr,
    n_rows,
    scalar_root_size,
    eps,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """1-launch forward: ``new_res = res + norm(attn)`` then 3 norms sharing one ``rstd(new_res)``."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_H)
    mask = cols < HIDDEN
    base = row * HIDDEN
    inv_h = 1.0 / HIDDEN
    out_ty = new_res_ptr.dtype.element_ty

    attn_f = tl.load(attn_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    res_f = tl.load(res_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)

    rstd_a = _rms_norm_rstd(attn_f, mask, inv_h, eps)
    tl.store(rstd_attn_ptr + row, rstd_a)

    w_pa = tl.load(w_post_attn_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    post_attn = (attn_f * rstd_a * w_pa).to(out_ty)
    new_res = (res_f + post_attn.to(tl.float32)).to(out_ty)
    tl.store(new_res_ptr + base + cols, new_res, mask=mask)

    new_res_f = new_res.to(tl.float32)
    rstd_r = _rms_norm_rstd(new_res_f, mask, inv_h, eps)
    tl.store(rstd_res_ptr + row, rstd_r)

    unit_f = new_res_f * rstd_r
    w_mlp = tl.load(w_pre_mlp_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(norm_mlp_ptr + base + cols, (unit_f * w_mlp).to(out_ty), mask=mask)

    w_moe = tl.load(w_pre_moe_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(norm_moe_ptr + base + cols, (unit_f * w_moe).to(out_ty), mask=mask)

    # Match eager router pre-norm: bf16(unit) * scale * scalar_root_size.
    unit_bf16 = unit_f.to(out_ty).to(tl.float32)
    w_rs = tl.load(w_router_scale_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    r_mid = (unit_bf16 * w_rs).to(out_ty).to(tl.float32)
    tl.store(norm_router_ptr + base + cols, (r_mid * scalar_root_size).to(out_ty), mask=mask)


@triton.jit(
    do_not_specialize=[
        "n_rows",
        "n_ctas",
        "scalar_root_size",
        "has_dres",
        "has_dmlp",
        "has_drtr",
        "has_dmoe",
        "need_dres_out",
        "need_dattn_out",
        "need_dw_pa",
        "need_dw_mlp",
        "need_dw_rtr",
        "need_dw_moe",
    ]
)
def _post_attn_add_triple_norm_bwd_kernel(
    d_new_res_ptr,
    d_mlp_ptr,
    d_rtr_ptr,
    d_moe_ptr,
    new_res_ptr,
    attn_ptr,
    w_pa_ptr,
    w_mlp_ptr,
    w_rtr_ptr,
    w_moe_ptr,
    rstd_attn_ptr,
    rstd_res_ptr,
    d_res_out_ptr,
    d_attn_out_ptr,
    dw_partial_ptr,
    n_rows,
    n_ctas,
    scalar_root_size,
    has_dres,
    has_dmlp,
    has_drtr,
    has_dmoe,
    need_dres_out,
    need_dattn_out,
    need_dw_pa,
    need_dw_mlp,
    need_dw_rtr,
    need_dw_moe,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Persistent 1-pass backward for ``fused_post_attn_add_triple_norm``.

    Exploits linearity of the 3 RMSNorm backwards sharing ``new_res`` (one dot reduction for all 3) and chains
    directly into ``post_attention_layernorm`` backward in registers.
    """
    pid = tl.program_id(0).to(tl.int64)
    z64 = tl.zeros((), dtype=tl.int64)
    n_ctas64 = z64 + n_ctas
    cols = tl.arange(0, BLOCK_H)
    mask = cols < HIDDEN
    inv_h = 1.0 / HIDDEN
    out_ty = d_res_out_ptr.dtype.element_ty

    w_pa = tl.load(w_pa_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    w_mlp = tl.load(w_mlp_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    w_rtr = tl.load(w_rtr_ptr + cols, mask=mask, other=0.0).to(tl.float32) * scalar_root_size
    w_moe = tl.load(w_moe_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    dw_pa_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    dw_mlp_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    dw_rtr_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    dw_moe_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)

    row = pid
    while row < n_rows:
        base = row * HIDDEN
        nr_f = tl.load(new_res_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        rstd_r = tl.load(rstd_res_ptr + row)
        unit_r = nr_f * rstd_r

        d_res_tot = tl.zeros((BLOCK_H,), dtype=tl.float32)
        if has_dres:
            d_res_tot = tl.load(d_new_res_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
        g_sum = tl.zeros((BLOCK_H,), dtype=tl.float32)

        if has_dmlp:
            dm = tl.load(d_mlp_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            if need_dw_mlp:
                dw_mlp_acc += dm * unit_r
            g_sum += dm * w_mlp

        if has_drtr:
            dr = tl.load(d_rtr_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            if need_dw_rtr:
                dw_rtr_acc += dr * unit_r * scalar_root_size
            g_sum += dr * w_rtr

        if has_dmoe:
            de = tl.load(d_moe_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            if need_dw_moe:
                dw_moe_acc += de * unit_r
            g_sum += de * w_moe

        if (has_dmlp | has_drtr | has_dmoe) != 0:
            d_res_tot += _rms_norm_bwd_dx(nr_f, g_sum, rstd_r, mask, inv_h)

        if need_dres_out != 0:
            tl.store(d_res_out_ptr + base + cols, d_res_tot.to(out_ty), mask=mask)

        if (need_dattn_out | need_dw_pa) != 0:
            attn_f = tl.load(attn_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            rstd_a = tl.load(rstd_attn_ptr + row)
            if need_dw_pa:
                dw_pa_acc += d_res_tot * (attn_f * rstd_a)
            if need_dattn_out:
                d_attn = _rms_norm_bwd_dx(attn_f, d_res_tot * w_pa, rstd_a, mask, inv_h)
                tl.store(d_attn_out_ptr + base + cols, d_attn.to(out_ty), mask=mask)

        row += n_ctas64

    stride_slot = n_ctas64 * HIDDEN
    if need_dw_pa:
        tl.store(dw_partial_ptr + 0 * stride_slot + pid * HIDDEN + cols, dw_pa_acc, mask=mask)
    if need_dw_mlp:
        tl.store(dw_partial_ptr + 1 * stride_slot + pid * HIDDEN + cols, dw_mlp_acc, mask=mask)
    if need_dw_rtr:
        tl.store(dw_partial_ptr + 2 * stride_slot + pid * HIDDEN + cols, dw_rtr_acc, mask=mask)
    if need_dw_moe:
        tl.store(dw_partial_ptr + 3 * stride_slot + pid * HIDDEN + cols, dw_moe_acc, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "eps"])
def _dual_norm_add_norm_res_scalar_fwd_kernel(
    res_ptr,
    mlp_ptr,
    moe_ptr,
    w1_ptr,
    w2_ptr,
    w_post_ptr,
    scalar_ptr,
    out_ptr,
    rstd1_ptr,
    rstd2_ptr,
    rstd_post_ptr,
    n_rows,
    eps,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """1-launch forward: ``(res + norm_post(norm1(mlp) + norm2(moe))) * layer_scalar``."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_H)
    mask = cols < HIDDEN
    base = row * HIDDEN
    inv_h = 1.0 / HIDDEN
    out_ty = out_ptr.dtype.element_ty

    mlp_f = tl.load(mlp_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    moe_f = tl.load(moe_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    res_f = tl.load(res_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)

    rstd1 = _rms_norm_rstd(mlp_f, mask, inv_h, eps)
    rstd2 = _rms_norm_rstd(moe_f, mask, inv_h, eps)
    tl.store(rstd1_ptr + row, rstd1)
    tl.store(rstd2_ptr + row, rstd2)

    w1 = tl.load(w1_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(w2_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    h1 = (mlp_f * rstd1 * w1).to(out_ty).to(tl.float32)
    h2 = (moe_f * rstd2 * w2).to(out_ty).to(tl.float32)
    comb = (h1 + h2).to(out_ty).to(tl.float32)

    rstd_p = _rms_norm_rstd(comb, mask, inv_h, eps)
    tl.store(rstd_post_ptr + row, rstd_p)

    w_p = tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    norm_p = (comb * rstd_p * w_p).to(out_ty).to(tl.float32)
    res_plus = (res_f + norm_p).to(out_ty).to(tl.float32)
    scalar = tl.load(scalar_ptr).to(tl.float32)
    tl.store(out_ptr + base + cols, (res_plus * scalar).to(out_ty), mask=mask)


@triton.jit(
    do_not_specialize=[
        "n_rows",
        "n_ctas",
        "need_dres",
        "need_dmlp",
        "need_dmoe",
        "need_dw1",
        "need_dw2",
        "need_dw_post",
    ]
)
def _dual_norm_add_norm_res_scalar_bwd_kernel(
    d_out_ptr,
    mlp_ptr,
    moe_ptr,
    w1_ptr,
    w2_ptr,
    w_post_ptr,
    scalar_ptr,
    rstd1_ptr,
    rstd2_ptr,
    rstd_post_ptr,
    d_res_ptr,
    d_mlp_ptr,
    d_moe_ptr,
    dw_partial_ptr,
    n_rows,
    n_ctas,
    need_dres,
    need_dmlp,
    need_dmoe,
    need_dw1,
    need_dw2,
    need_dw_post,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Persistent 1-pass backward recomputing ``comb = norm1(mlp) + norm2(moe)`` in registers."""
    pid = tl.program_id(0).to(tl.int64)
    z64 = tl.zeros((), dtype=tl.int64)
    n_ctas64 = z64 + n_ctas
    cols = tl.arange(0, BLOCK_H)
    mask = cols < HIDDEN
    inv_h = 1.0 / HIDDEN
    out_ty = d_out_ptr.dtype.element_ty

    w1 = tl.load(w1_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(w2_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    w_p = tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    scalar = tl.load(scalar_ptr).to(tl.float32)

    dw1_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    dw2_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    dwp_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)

    row = pid
    while row < n_rows:
        base = row * HIDDEN
        d_pre = (
            tl.load(d_out_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            * scalar
        )
        if need_dres:
            tl.store(d_res_ptr + base + cols, d_pre.to(out_ty), mask=mask)

        if (need_dmlp | need_dmoe | need_dw1 | need_dw2 | need_dw_post) != 0:
            mlp_f = tl.load(mlp_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            moe_f = tl.load(moe_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            rstd1 = tl.load(rstd1_ptr + row)
            rstd2 = tl.load(rstd2_ptr + row)
            rstd_p = tl.load(rstd_post_ptr + row)

            h1 = (mlp_f * rstd1 * w1).to(out_ty).to(tl.float32)
            h2 = (moe_f * rstd2 * w2).to(out_ty).to(tl.float32)
            comb_f = (h1 + h2).to(out_ty).to(tl.float32)

            if need_dw_post:
                dwp_acc += d_pre * (comb_f * rstd_p)

            d_comb = _rms_norm_bwd_dx(comb_f, d_pre * w_p, rstd_p, mask, inv_h)

            if need_dw1:
                dw1_acc += d_comb * (mlp_f * rstd1)
            if need_dmlp:
                tl.store(
                    d_mlp_ptr + base + cols,
                    _rms_norm_bwd_dx(mlp_f, d_comb * w1, rstd1, mask, inv_h).to(out_ty),
                    mask=mask,
                )

            if need_dw2:
                dw2_acc += d_comb * (moe_f * rstd2)
            if need_dmoe:
                tl.store(
                    d_moe_ptr + base + cols,
                    _rms_norm_bwd_dx(moe_f, d_comb * w2, rstd2, mask, inv_h).to(out_ty),
                    mask=mask,
                )

        row += n_ctas64

    stride_slot = n_ctas64 * HIDDEN
    if need_dw1:
        tl.store(dw_partial_ptr + 0 * stride_slot + pid * HIDDEN + cols, dw1_acc, mask=mask)
    if need_dw2:
        tl.store(dw_partial_ptr + 1 * stride_slot + pid * HIDDEN + cols, dw2_acc, mask=mask)
    if need_dw_post:
        tl.store(dw_partial_ptr + 2 * stride_slot + pid * HIDDEN + cols, dwp_acc, mask=mask)


class _FusedPostAttnAddTripleNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        residual: torch.Tensor,
        attn_out: torch.Tensor,
        w_post_attn: torch.Tensor,
        w_pre_mlp: torch.Tensor,
        w_router_scale: torch.Tensor,
        w_pre_moe: torch.Tensor,
        scalar_root_size: float,
        eps: float,
    ):
        orig_shape = residual.shape
        hidden = orig_shape[-1]
        res_2d = residual.reshape(-1, hidden).contiguous()
        attn_2d = attn_out.reshape(-1, hidden).contiguous()
        w_pa = w_post_attn.contiguous()
        w_mlp = w_pre_mlp.contiguous()
        w_rtr = w_router_scale.contiguous()
        w_moe = w_pre_moe.contiguous()
        n_rows = res_2d.shape[0]
        device = res_2d.device
        dtype = res_2d.dtype

        new_res = torch.empty_like(res_2d)
        norm_mlp = torch.empty_like(res_2d)
        norm_router = torch.empty_like(res_2d)
        norm_moe = torch.empty_like(res_2d)
        rstd_attn = torch.empty((n_rows,), dtype=torch.float32, device=device)
        rstd_res = torch.empty((n_rows,), dtype=torch.float32, device=device)

        if n_rows > 0:
            block_h = triton.next_power_of_2(hidden)
            _post_attn_add_triple_norm_fwd_kernel[(n_rows,)](
                res_2d,
                attn_2d,
                w_pa,
                w_mlp,
                w_rtr,
                w_moe,
                new_res,
                norm_mlp,
                norm_router,
                norm_moe,
                rstd_attn,
                rstd_res,
                n_rows,
                float(scalar_root_size),
                float(eps),
                HIDDEN=hidden,
                BLOCK_H=block_h,
                num_warps=_num_warps_for_block(block_h),
            )

        ctx.save_for_backward(new_res, attn_2d, w_pa, w_mlp, w_rtr, w_moe, rstd_attn, rstd_res)
        ctx.orig_shape = orig_shape
        ctx.scalar_root_size = float(scalar_root_size)
        ctx.dtype = dtype
        ctx.set_materialize_grads(False)
        return new_res.view(orig_shape), norm_mlp.view(orig_shape), norm_router, norm_moe

    @staticmethod
    def backward(ctx, d_new_res, d_mlp, d_rtr, d_moe):
        new_res, attn_2d, w_pa, w_mlp, w_rtr, w_moe, rstd_attn, rstd_res = ctx.saved_tensors
        n_rows, hidden = new_res.shape
        device = new_res.device
        dtype = ctx.dtype
        need_res, need_attn, need_wpa, need_wmlp, need_wrtr, need_wmoe = ctx.needs_input_grad[:6]

        if not any((need_res, need_attn, need_wpa, need_wmlp, need_wrtr, need_wmoe)):
            return None, None, None, None, None, None, None, None
        if d_new_res is None and d_mlp is None and d_rtr is None and d_moe is None:
            return None, None, None, None, None, None, None, None

        if n_rows == 0:
            return (
                torch.zeros(ctx.orig_shape, dtype=dtype, device=device) if need_res else None,
                torch.zeros(ctx.orig_shape, dtype=dtype, device=device) if need_attn else None,
                torch.zeros_like(w_pa) if need_wpa else None,
                torch.zeros_like(w_mlp) if need_wmlp else None,
                torch.zeros_like(w_rtr) if need_wrtr else None,
                torch.zeros_like(w_moe) if need_wmoe else None,
                None,
                None,
            )

        dummy_in = torch.empty(0, dtype=dtype, device=device)
        dres_2d = d_new_res.reshape(-1, hidden).contiguous() if d_new_res is not None else dummy_in
        dmlp_2d = d_mlp.reshape(-1, hidden).contiguous() if d_mlp is not None else dummy_in
        drtr_2d = d_rtr.reshape(-1, hidden).contiguous() if d_rtr is not None else dummy_in
        dmoe_2d = d_moe.reshape(-1, hidden).contiguous() if d_moe is not None else dummy_in

        d_res_out = torch.empty_like(new_res) if need_res else None
        d_attn_out = torch.empty_like(attn_2d) if need_attn else None
        n_ctas = min(n_rows, _BWD_PERSISTENT_CTAS)
        any_dw = need_wpa or need_wmlp or need_wrtr or need_wmoe
        dw_partial = (
            torch.empty((4, n_ctas, hidden), dtype=torch.float32, device=device)
            if any_dw
            else torch.empty(0, dtype=torch.float32, device=device)
        )

        block_h = triton.next_power_of_2(hidden)
        _post_attn_add_triple_norm_bwd_kernel[(n_ctas,)](
            dres_2d,
            dmlp_2d,
            drtr_2d,
            dmoe_2d,
            new_res,
            attn_2d,
            w_pa,
            w_mlp,
            w_rtr,
            w_moe,
            rstd_attn,
            rstd_res,
            d_res_out if d_res_out is not None else dummy_in,
            d_attn_out if d_attn_out is not None else dummy_in,
            dw_partial,
            n_rows,
            n_ctas,
            ctx.scalar_root_size,
            int(d_new_res is not None),
            int(d_mlp is not None),
            int(d_rtr is not None),
            int(d_moe is not None),
            int(need_res),
            int(need_attn),
            int(need_wpa),
            int(need_wmlp),
            int(need_wrtr),
            int(need_wmoe),
            HIDDEN=hidden,
            BLOCK_H=block_h,
            num_warps=_num_warps_for_block(block_h),
        )

        dw_pa = dw_mlp = dw_rtr = dw_moe = None
        if any_dw:
            dw_sum = dw_partial.sum(dim=1)
            if need_wpa:
                dw_pa = dw_sum[0].to(w_pa.dtype)
            if need_wmlp:
                dw_mlp = dw_sum[1].to(w_mlp.dtype)
            if need_wrtr:
                dw_rtr = dw_sum[2].to(w_rtr.dtype)
            if need_wmoe:
                dw_moe = dw_sum[3].to(w_moe.dtype)

        return (
            d_res_out.view(ctx.orig_shape) if d_res_out is not None else None,
            d_attn_out.view(ctx.orig_shape) if d_attn_out is not None else None,
            dw_pa,
            dw_mlp,
            dw_rtr,
            dw_moe,
            None,
            None,
        )


class _FusedDualNormAddNormResScalar(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        residual: torch.Tensor,
        mlp_out: torch.Tensor,
        moe_out: torch.Tensor,
        w_post1: torch.Tensor,
        w_post2: torch.Tensor,
        w_post_ffn: torch.Tensor,
        layer_scalar: torch.Tensor,
        eps: float,
    ):
        orig_shape = residual.shape
        hidden = orig_shape[-1]
        res_2d = residual.reshape(-1, hidden).contiguous()
        mlp_2d = mlp_out.reshape(-1, hidden).contiguous()
        moe_2d = moe_out.reshape(-1, hidden).contiguous()
        w1 = w_post1.contiguous()
        w2 = w_post2.contiguous()
        wp = w_post_ffn.contiguous()
        scalar_c = layer_scalar.contiguous()
        n_rows = res_2d.shape[0]
        device = res_2d.device

        out = torch.empty_like(res_2d)
        rstd1 = torch.empty((n_rows,), dtype=torch.float32, device=device)
        rstd2 = torch.empty((n_rows,), dtype=torch.float32, device=device)
        rstd_post = torch.empty((n_rows,), dtype=torch.float32, device=device)

        if n_rows > 0:
            block_h = triton.next_power_of_2(hidden)
            _dual_norm_add_norm_res_scalar_fwd_kernel[(n_rows,)](
                res_2d,
                mlp_2d,
                moe_2d,
                w1,
                w2,
                wp,
                scalar_c,
                out,
                rstd1,
                rstd2,
                rstd_post,
                n_rows,
                float(eps),
                HIDDEN=hidden,
                BLOCK_H=block_h,
                num_warps=_num_warps_for_block(block_h),
            )

        ctx.save_for_backward(mlp_2d, moe_2d, w1, w2, wp, scalar_c, rstd1, rstd2, rstd_post)
        ctx.orig_shape = orig_shape
        ctx.mlp_shape = mlp_out.shape
        ctx.moe_shape = moe_out.shape
        ctx.dtype = res_2d.dtype
        ctx.set_materialize_grads(False)
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, d_out: torch.Tensor | None):
        mlp_2d, moe_2d, w1, w2, wp, scalar_c, rstd1, rstd2, rstd_post = ctx.saved_tensors
        n_rows, hidden = mlp_2d.shape
        device = mlp_2d.device
        dtype = ctx.dtype
        need_res, need_mlp, need_moe, need_w1, need_w2, need_wp = ctx.needs_input_grad[:6]
        if d_out is None or not any((need_res, need_mlp, need_moe, need_w1, need_w2, need_wp)):
            return None, None, None, None, None, None, None, None

        if n_rows == 0:
            return (
                torch.zeros(ctx.orig_shape, dtype=dtype, device=device) if need_res else None,
                torch.zeros(ctx.mlp_shape, dtype=dtype, device=device) if need_mlp else None,
                torch.zeros(ctx.moe_shape, dtype=dtype, device=device) if need_moe else None,
                torch.zeros_like(w1) if need_w1 else None,
                torch.zeros_like(w2) if need_w2 else None,
                torch.zeros_like(wp) if need_wp else None,
                None,
                None,
            )

        dout_2d = d_out.reshape(-1, hidden).contiguous()
        dummy_out = torch.empty(0, dtype=dtype, device=device)
        d_res = torch.empty_like(mlp_2d) if need_res else None
        d_mlp = torch.empty_like(mlp_2d) if need_mlp else None
        d_moe = torch.empty_like(moe_2d) if need_moe else None
        n_ctas = min(n_rows, _BWD_PERSISTENT_CTAS)
        any_dw = need_w1 or need_w2 or need_wp
        dw_partial = (
            torch.empty((3, n_ctas, hidden), dtype=torch.float32, device=device)
            if any_dw
            else torch.empty(0, dtype=torch.float32, device=device)
        )

        block_h = triton.next_power_of_2(hidden)
        _dual_norm_add_norm_res_scalar_bwd_kernel[(n_ctas,)](
            dout_2d,
            mlp_2d,
            moe_2d,
            w1,
            w2,
            wp,
            scalar_c,
            rstd1,
            rstd2,
            rstd_post,
            d_res if d_res is not None else dummy_out,
            d_mlp if d_mlp is not None else dummy_out,
            d_moe if d_moe is not None else dummy_out,
            dw_partial,
            n_rows,
            n_ctas,
            int(need_res),
            int(need_mlp),
            int(need_moe),
            int(need_w1),
            int(need_w2),
            int(need_wp),
            HIDDEN=hidden,
            BLOCK_H=block_h,
            num_warps=_num_warps_for_block(block_h),
        )

        dw1 = dw2 = dwp = None
        if any_dw:
            dw_sum = dw_partial.sum(dim=1)
            if need_w1:
                dw1 = dw_sum[0].to(w1.dtype)
            if need_w2:
                dw2 = dw_sum[1].to(w2.dtype)
            if need_wp:
                dwp = dw_sum[2].to(wp.dtype)

        return (
            d_res.view(ctx.orig_shape) if d_res is not None else None,
            d_mlp.view(ctx.mlp_shape) if d_mlp is not None else None,
            d_moe.view(ctx.moe_shape) if d_moe is not None else None,
            dw1,
            dw2,
            dwp,
            None,
            None,
        )


def _rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), None if weight is None else weight.float(), eps).type_as(x)


def fused_post_attn_add_triple_norm(
    residual: torch.Tensor,
    attn_out: torch.Tensor,
    w_post_attn: torch.Tensor,
    w_pre_mlp: torch.Tensor,
    w_router_scale: torch.Tensor,
    w_pre_moe: torch.Tensor,
    scalar_root_size: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(new_res, norm_mlp, norm_router_flat, norm_moe_flat)``."""
    hidden = residual.shape[-1]
    if (
        residual.is_cuda
        and gemma4_fused_modules_enabled()
        and hidden <= _MAX_FUSED_HIDDEN
        and residual.dtype == attn_out.dtype
    ):
        return _FusedPostAttnAddTripleNorm.apply(
            residual, attn_out, w_post_attn, w_pre_mlp, w_router_scale, w_pre_moe, scalar_root_size, eps
        )
    new_res = residual + _rms_norm(attn_out, w_post_attn, eps)
    norm_mlp = _rms_norm(new_res, w_pre_mlp, eps)
    flat = new_res.reshape(-1, hidden)
    norm_router = _rms_norm(flat, None, eps) * w_router_scale * scalar_root_size
    norm_moe = _rms_norm(flat, w_pre_moe, eps)
    return new_res, norm_mlp, norm_router, norm_moe


def fused_dual_norm_add_norm_res_scalar(
    residual: torch.Tensor,
    mlp_out: torch.Tensor,
    moe_out: torch.Tensor,
    w_post1: torch.Tensor,
    w_post2: torch.Tensor,
    w_post_ffn: torch.Tensor,
    layer_scalar: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Return ``(residual + norm_post(norm1(mlp_out) + norm2(moe_out))) * layer_scalar``."""
    hidden = residual.shape[-1]
    if (
        residual.is_cuda
        and gemma4_fused_modules_enabled()
        and hidden <= _MAX_FUSED_HIDDEN
        and residual.dtype == mlp_out.dtype == moe_out.dtype
        and not layer_scalar.requires_grad
    ):
        return _FusedDualNormAddNormResScalar.apply(
            residual, mlp_out, moe_out, w_post1, w_post2, w_post_ffn, layer_scalar, eps
        )
    h1 = _rms_norm(mlp_out, w_post1, eps)
    h2 = _rms_norm(moe_out.reshape(residual.shape), w_post2, eps)
    out = residual + _rms_norm(h1 + h2, w_post_ffn, eps)
    return out * layer_scalar


def warm_gemma4_norm_kernels(hidden_size: int, *, dtype: torch.dtype, device: torch.device) -> None:
    """Precompile Gemma 4 fused decoder-layer norm kernels forward+backward before training starts."""
    if not (device.type == "cuda" and gemma4_fused_modules_enabled() and hidden_size <= _MAX_FUSED_HIDDEN):
        return
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (hidden_size, dtype, dev_idx)
    if key in _warmed_norm_keys:
        return
    _warmed_norm_keys.add(key)
    with (
        torch.inference_mode(False),
        torch.enable_grad(),
        torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
    ):
        a = torch.zeros((1, 4, hidden_size), device=device, dtype=dtype, requires_grad=True)
        b = torch.zeros((1, 4, hidden_size), device=device, dtype=dtype, requires_grad=True)
        ws = [torch.ones((hidden_size,), device=device, dtype=dtype, requires_grad=True) for _ in range(4)]
        nr, nm, nrt, nmo = fused_post_attn_add_triple_norm(a, b, *ws, hidden_size**-0.5, 1e-6)
        torch.autograd.grad(nr.sum() + nm.sum() + nrt.sum() + nmo.sum(), (a, b, *ws))

        c = torch.zeros((1, 4, hidden_size), device=device, dtype=dtype, requires_grad=True)
        ws2 = [torch.ones((hidden_size,), device=device, dtype=dtype, requires_grad=True) for _ in range(3)]
        scalar = torch.ones((1,), device=device, dtype=dtype)
        out = fused_dual_norm_add_norm_res_scalar(a, b, c, *ws2, scalar, 1e-6)
        torch.autograd.grad(out.sum(), (a, b, c, *ws2))
