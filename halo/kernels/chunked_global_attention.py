"""Chunked GQA global attention over cuBLASLt fp32-output GEMMs and fused Triton online-softmax / backward kernels.

Packs query heads per KV group onto the GEMM M axis, skips masked upper-triangle or out-of-interval key tiles, and
saves only the output and base-2 log-sum-exp so wide-head layers (e.g. Gemma 4 head_dim=512) run at tensor-core speed
with bounded scratch memory across every sequence length and batch size.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.kernels.fp32_matmul import GEMM_ALIGNMENT, bmm_fp32, to_autocast_dtype, wide_dtype

logger = logging.getLogger(__name__)

# Tile dimensions (multiples of GEMM_ALIGNMENT=8). At G=8 (Gemma 4), CHUNK_Q=1024 gives M=8192 (full B200 SM saturation
# even for N=512 GEMMs and 2x fewer host launches than 512), and SCRATCH_BUDGET_BYTES caps each slice's fp32 score
# buffer so bh_step batches across batch*kv_heads without OOM (512 MiB => bh_step=8 at s2048, 4x fewer launches at bmax).
CHUNK_Q = 1024
CHUNK_K = 2048
SCRATCH_BUDGET_BYTES = 512 * 2**20

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
_LOG2E = 1.4426950408889634
_MASK_NONE = 0
_MASK_CAUSAL = 1
_MASK_INTERVAL = 2
_SOFTMAX_BLOCK_K_SMALL = 1024
_SOFTMAX_BLOCK_K = 2048
_BWD_BLOCK_K_SMALL = 1024
_BWD_BLOCK_K = 2048
_HEAD_DIM_BLOCK = 512
_MAX_GRID_Z = 65535

# (dtype, device_index, even_d) triples whose Triton binaries have already been compiled in this process.
_warmed_keys: set[tuple[torch.dtype, int, bool]] = set()
# Cached Triton CompiledKernel C-launchers keyed by (kernel, device_index, variant_key).
_fast_bins: dict[tuple, tuple] = {}


def chunked_global_attention_enabled() -> bool:
    """Whether chunked cuBLASLt + Triton global attention is enabled (``HALO_CHUNKED_GLOBAL_ATTENTION``, default on)."""
    return env_flag("HALO_CHUNKED_GLOBAL_ATTENTION", True)


@triton.jit
def _key_valid_mask(
    k_offs,
    bk,
    q_local,
    bh_i32,
    kv_heads,
    seq_q,
    bh_start,
    q_start,
    k_start,
    first_ptr,
    last_ptr,
    MASK_MODE: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    """Per-key boolean validity mask for causal (mode 1), interval (mode 2), or ragged unmasked (mode 0) tiles."""
    if MASK_MODE == 1:
        valid = k_start + k_offs <= q_start + q_local
    elif MASK_MODE == 2:
        batch_idx = ((bh_start + bh_i32) // kv_heads).to(tl.int64)
        bounds_idx = batch_idx * seq_q + (q_start + q_local)
        k_pos = k_start + k_offs
        valid = (k_pos >= tl.load(first_ptr + bounds_idx)) & (k_pos <= tl.load(last_ptr + bounds_idx))
    else:
        valid = k_offs < bk
    if not EVEN_K and MASK_MODE != 0:
        valid = (k_offs < bk) & valid
    return valid


@triton.jit(do_not_specialize=["seq_q", "group", "kv_heads", "head_dim", "stride_b", "stride_h", "stride_s"])
def _pack_q_kernel(
    q_ptr,
    out_ptr,
    seq_q,
    group,
    kv_heads,
    head_dim,
    stride_b,
    stride_h,
    stride_s,
    EVEN_D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Pack ``[B, H_q, S, D]`` (arbitrary outer strides, unit D stride) into contiguous ``[B * H_kv, S, G, D]``."""
    q_pos = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    bh_i32 = tl.program_id(2)
    bh = bh_i32.to(tl.int64)
    b = (bh_i32 // kv_heads).to(tl.int64)
    kv_h = (bh_i32 % kv_heads).to(tl.int64)
    h = kv_h * group + g
    if EVEN_D:
        d_offs = tl.arange(0, BLOCK_D)
        in_base = (b * stride_b + h * stride_h + q_pos * stride_s) * BLOCK_D
        out_base = ((bh * seq_q + q_pos) * group + g) * BLOCK_D
        tl.store(out_ptr + out_base + d_offs, tl.load(q_ptr + in_base + d_offs))
    else:
        in_base = b * stride_b + h * stride_h + q_pos * stride_s
        out_base = ((bh * seq_q + q_pos) * group + g) * head_dim
        for d_start in range(0, head_dim, BLOCK_D):
            d_offs = d_start + tl.arange(0, BLOCK_D)
            d_mask = d_offs < head_dim
            tl.store(out_ptr + out_base + d_offs, tl.load(q_ptr + in_base + d_offs, mask=d_mask), mask=d_mask)


# 3D grid (bq, group, bh) eliminates int64 div/mod on MASK_MODE 0/1; base-2 exp2 + FMA hits SM100 hardware
# ex2.approx; eviction_policy="evict_first" streams one-shot fp32 scores without evicting bf16 probs/K/V from L2.
@triton.jit(
    do_not_specialize=["bq", "bk", "group", "kv_heads", "seq_q", "bh_start", "q_start", "k_start"],
)
def _online_softmax_fwd_kernel(
    scores_ptr,
    m_ptr,
    l_ptr,
    alpha_ptr,
    lse_ptr,
    probs_ptr,
    first_ptr,
    last_ptr,
    bq,
    bk,
    group,
    kv_heads,
    seq_q,
    bh_start,
    q_start,
    k_start,
    scale_log2e,
    MASK_MODE: tl.constexpr,
    IS_FIRST_K: tl.constexpr,
    SINGLE_K: tl.constexpr,
    EVEN_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    ALL_VALID: tl.constexpr = (MASK_MODE == 0) and EVEN_K
    q_local = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    bh_i32 = tl.program_id(2)
    bh = bh_i32.to(tl.int64)
    within_bh = q_local * group + g
    row = bh * (bq * group) + within_bh
    k_offs = tl.arange(0, BLOCK_K)
    row_base = row * BLOCK_K if EVEN_K else row * bk

    if EVEN_K:
        scores = tl.load(scores_ptr + row_base + k_offs, eviction_policy="evict_first").to(tl.float32)
    else:
        in_bounds = k_offs < bk
        scores = tl.load(scores_ptr + row_base + k_offs, mask=in_bounds, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )

    if ALL_VALID:
        scaled2 = scores * scale_log2e
    else:
        valid = _key_valid_mask(
            k_offs,
            bk,
            q_local,
            bh_i32,
            kv_heads,
            seq_q,
            bh_start,
            q_start,
            k_start,
            first_ptr,
            last_ptr,
            MASK_MODE,
            EVEN_K,
        )
        scaled2 = tl.where(valid, scores * scale_log2e, float("-inf"))
    tile_max2 = tl.max(scaled2, axis=0)

    if SINGLE_K:
        if ALL_VALID:
            probs = tl.math.exp2(tl.fma(scores, scale_log2e, -tile_max2))
            l_new = tl.sum(probs, axis=0)
            probs = probs * (1.0 / l_new)
            if lse_ptr is not None:
                out_row = ((bh_start + bh) * seq_q + q_start) * group + within_bh
                tl.store(lse_ptr + out_row, tile_max2 + tl.math.log2(l_new))
        else:
            safe_m2 = tl.where(tile_max2 > float("-inf"), tile_max2, 0.0)
            probs = tl.math.exp2(scaled2 - safe_m2)
            l_new = tl.sum(probs, axis=0)
            valid_row = l_new > 0.0
            inv_l = tl.where(valid_row, 1.0 / tl.where(valid_row, l_new, 1.0), 0.0)
            probs = probs * inv_l
            if lse_ptr is not None:
                out_row = ((bh_start + bh) * seq_q + q_start) * group + within_bh
                lse2 = tl.where(l_new != 0.0, tile_max2 + tl.math.log2(tl.where(valid_row, l_new, 1.0)), 0.0)
                tl.store(lse_ptr + out_row, lse2)
    elif IS_FIRST_K:
        if ALL_VALID:
            probs = tl.math.exp2(tl.fma(scores, scale_log2e, -tile_max2))
        else:
            safe_m2 = tl.where(tile_max2 > float("-inf"), tile_max2, 0.0)
            probs = tl.math.exp2(scaled2 - safe_m2)
        tl.store(m_ptr + row, tile_max2)
        tl.store(l_ptr + row, tl.sum(probs, axis=0))
    else:
        m2_old = tl.load(m_ptr + row)
        l_old = tl.load(l_ptr + row)
        m2_new = tl.maximum(m2_old, tile_max2)
        if ALL_VALID:
            old_valid = m2_old > float("-inf")
            alpha = tl.where(old_valid, tl.math.exp2(tl.where(old_valid, m2_old - m2_new, 0.0)), 0.0)
            probs = tl.math.exp2(tl.fma(scores, scale_log2e, -m2_new))
        else:
            has_valid = m2_new > float("-inf")
            safe_m2 = tl.where(has_valid, m2_new, 0.0)
            old_valid = (m2_old > float("-inf")) & has_valid
            alpha = tl.where(old_valid, tl.math.exp2(tl.where(old_valid, m2_old - safe_m2, 0.0)), 0.0)
            probs = tl.math.exp2(scaled2 - safe_m2)
        tl.store(m_ptr + row, m2_new)
        tl.store(l_ptr + row, l_old * alpha + tl.sum(probs, axis=0))
        tl.store(alpha_ptr + row, alpha)

    if EVEN_K:
        tl.store(probs_ptr + row_base + k_offs, probs.to(probs_ptr.dtype.element_ty))
    else:
        tl.store(probs_ptr + row_base + k_offs, probs.to(probs_ptr.dtype.element_ty), mask=in_bounds)


@triton.jit(do_not_specialize=["head_dim"])
def _rescale_o_kernel(o_acc_ptr, alpha_ptr, head_dim, EVEN_D: tl.constexpr, BLOCK_D: tl.constexpr):
    """Rescale ``o_acc`` rows in-place by ``alpha``; skips rows where ``alpha == 1.0`` (common in descending K)."""
    row = tl.program_id(0).to(tl.int64)
    a = tl.load(alpha_ptr + row)
    if a != 1.0:
        if EVEN_D:
            d_offs = tl.arange(0, BLOCK_D)
            base = o_acc_ptr + row * BLOCK_D
            tl.store(base + d_offs, tl.load(base + d_offs) * a)
        else:
            base = o_acc_ptr + row * head_dim
            for d_start in range(0, head_dim, BLOCK_D):
                d_offs = d_start + tl.arange(0, BLOCK_D)
                d_mask = d_offs < head_dim
                tl.store(base + d_offs, tl.load(base + d_offs, mask=d_mask) * a, mask=d_mask)


@triton.jit(do_not_specialize=["bq", "group", "kv_heads", "head_dim", "seq_q", "bh_start", "q_start"])
def _scatter_tile_kernel(
    src_ptr,
    dst_ptr,
    bq,
    group,
    kv_heads,
    head_dim,
    seq_q,
    bh_start,
    q_start,
    OUT_BSHD: tl.constexpr,
    EVEN_D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Scatter (and optionally cast) ``[bh, bq * G, D]`` into ``[B, S, H_q, D]`` (``OUT_BSHD``) or ``[B, H_q, S, D]``."""
    q_local = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    bh_i32 = tl.program_id(2)
    bh = bh_i32.to(tl.int64)
    in_row = bh * (bq * group) + q_local * group + g
    global_bh = bh_start + bh_i32
    b = (global_bh // kv_heads).to(tl.int64)
    kv_h = (global_bh % kv_heads).to(tl.int64)
    h = kv_h * group + g
    q_pos = q_start + q_local
    out_row = (
        (b * seq_q + q_pos) * (kv_heads * group) + h if OUT_BSHD else (b * (kv_heads * group) + h) * seq_q + q_pos
    )
    if EVEN_D:
        d_offs = tl.arange(0, BLOCK_D)
        val = tl.load(src_ptr + in_row * BLOCK_D + d_offs, eviction_policy="evict_first")
        tl.store(dst_ptr + out_row * BLOCK_D + d_offs, val.to(dst_ptr.dtype.element_ty))
    else:
        in_base = src_ptr + in_row * head_dim
        out_base = dst_ptr + out_row * head_dim
        for d_start in range(0, head_dim, BLOCK_D):
            d_offs = d_start + tl.arange(0, BLOCK_D)
            d_mask = d_offs < head_dim
            val = tl.load(in_base + d_offs, mask=d_mask, other=0.0, eviction_policy="evict_first")
            tl.store(out_base + d_offs, val.to(dst_ptr.dtype.element_ty), mask=d_mask)


@triton.jit(do_not_specialize=["bq", "group", "kv_heads", "head_dim", "seq_q", "bh_start", "q_start"])
def _finalize_fwd_out_kernel(
    o_acc_ptr,
    m_ptr,
    l_ptr,
    o_out_ptr,
    lse_ptr,
    bq,
    group,
    kv_heads,
    head_dim,
    seq_q,
    bh_start,
    q_start,
    EVEN_D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Normalize ``o_acc`` and write directly into ``[B, S, H_q, D]`` output and ``[B * H_kv, S, G]`` LSE."""
    q_local = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    bh_i32 = tl.program_id(2)
    bh = bh_i32.to(tl.int64)
    within_bh = q_local * group + g
    row = bh * (bq * group) + within_bh
    m2 = tl.load(m_ptr + row)
    l_val = tl.load(l_ptr + row)
    valid_row = l_val > 0.0
    inv_l = tl.where(valid_row, 1.0 / tl.where(valid_row, l_val, 1.0), 0.0)

    global_bh_i32 = bh_start + bh_i32
    global_bh = global_bh_i32.to(tl.int64)
    q_pos = q_start + q_local
    if lse_ptr is not None:
        lse_row = (global_bh * seq_q + q_pos) * group + g
        lse2 = tl.where(l_val != 0.0, m2 + tl.math.log2(tl.where(valid_row, l_val, 1.0)), 0.0)
        tl.store(lse_ptr + lse_row, lse2)

    b = (global_bh_i32 // kv_heads).to(tl.int64)
    kv_h = (global_bh_i32 % kv_heads).to(tl.int64)
    h = kv_h * group + g
    out_row = (b * seq_q + q_pos) * (kv_heads * group) + h
    if EVEN_D:
        d_offs = tl.arange(0, BLOCK_D)
        val = tl.load(o_acc_ptr + row * BLOCK_D + d_offs, eviction_policy="evict_first")
        tl.store(o_out_ptr + out_row * BLOCK_D + d_offs, (val * inv_l).to(o_out_ptr.dtype.element_ty))
    else:
        in_base = o_acc_ptr + row * head_dim
        out_base = o_out_ptr + out_row * head_dim
        for d_start in range(0, head_dim, BLOCK_D):
            d_offs = d_start + tl.arange(0, BLOCK_D)
            d_mask = d_offs < head_dim
            val = tl.load(in_base + d_offs, mask=d_mask, other=0.0, eviction_policy="evict_first")
            tl.store(out_base + d_offs, (val * inv_l).to(o_out_ptr.dtype.element_ty), mask=d_mask)


@triton.jit(do_not_specialize=["seq_q", "group", "kv_heads", "head_dim", "stride_b", "stride_s", "stride_h"])
def _pack_do_and_row_dot_kernel(
    grad_out_ptr,
    o_out_ptr,
    do_packed_ptr,
    delta_ptr,
    seq_q,
    group,
    kv_heads,
    head_dim,
    stride_b,
    stride_s,
    stride_h,
    COMPUTE_DELTA: tl.constexpr,
    EVEN_D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Pack ``grad_out [B, S, H_q, D]`` to ``[B * H_kv, S, G, D]`` and fuse ``delta = sum_d(dO * O)``."""
    q_pos = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    bh_i32 = tl.program_id(2)
    bh = bh_i32.to(tl.int64)
    b = (bh_i32 // kv_heads).to(tl.int64)
    kv_h = (bh_i32 % kv_heads).to(tl.int64)
    h = kv_h * group + g
    packed_row = (bh * seq_q + q_pos) * group + g
    o_row = (b * seq_q + q_pos) * (kv_heads * group) + h
    if EVEN_D:
        d_offs = tl.arange(0, BLOCK_D)
        do_in_base = (b * stride_b + q_pos * stride_s + h * stride_h) * BLOCK_D
        do_val = tl.load(grad_out_ptr + do_in_base + d_offs)
        tl.store(do_packed_ptr + packed_row * BLOCK_D + d_offs, do_val)
        if COMPUTE_DELTA:
            o_val = tl.load(o_out_ptr + o_row * BLOCK_D + d_offs, eviction_policy="evict_first")
            acc = tl.sum(do_val.to(tl.float32) * o_val.to(tl.float32), axis=0)
            tl.store(delta_ptr + packed_row, acc)
    else:
        do_in_base = b * stride_b + q_pos * stride_s + h * stride_h
        packed_base = packed_row * head_dim
        o_in_base = o_row * head_dim
        acc = 0.0
        for d_start in range(0, head_dim, BLOCK_D):
            d_offs = d_start + tl.arange(0, BLOCK_D)
            d_mask = d_offs < head_dim
            do_val = tl.load(grad_out_ptr + do_in_base + d_offs, mask=d_mask, other=0.0)
            tl.store(do_packed_ptr + packed_base + d_offs, do_val, mask=d_mask)
            if COMPUTE_DELTA:
                o_val = tl.load(o_out_ptr + o_in_base + d_offs, mask=d_mask, other=0.0, eviction_policy="evict_first")
                acc += tl.sum(do_val.to(tl.float32) * o_val.to(tl.float32), axis=0)
        if COMPUTE_DELTA:
            tl.store(delta_ptr + packed_row, acc)


@triton.jit(
    do_not_specialize=["bq", "bk", "group", "kv_heads", "seq_q", "bh_start", "q_start", "k_start"],
)
def _chunked_softmax_bwd_kernel(
    scores_ptr,
    upstream_ptr,
    lse_ptr,
    delta_ptr,
    first_ptr,
    last_ptr,
    probs_ptr,
    d_scores_ptr,
    bq,
    bk,
    group,
    kv_heads,
    seq_q,
    bh_start,
    q_start,
    k_start,
    scale,
    scale_log2e,
    MASK_MODE: tl.constexpr,
    EVEN_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    q_local = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    bh_i32 = tl.program_id(2)
    bh = bh_i32.to(tl.int64)
    within_bh = q_local * group + g
    row = bh * (bq * group) + within_bh
    k_offs = tl.arange(0, BLOCK_K)
    global_row = ((bh_start + bh) * seq_q + q_start) * group + within_bh
    lse2 = tl.load(lse_ptr + global_row)
    offsets = (row * BLOCK_K if EVEN_K else row * bk) + k_offs

    if EVEN_K:
        scores = tl.load(scores_ptr + offsets, eviction_policy="evict_first").to(tl.float32)
    else:
        in_bounds = k_offs < bk
        scores = tl.load(scores_ptr + offsets, mask=in_bounds, other=0.0, eviction_policy="evict_first").to(tl.float32)

    if MASK_MODE == 0 and EVEN_K:
        probs = tl.math.exp2(tl.fma(scores, scale_log2e, -lse2))
    else:
        valid = _key_valid_mask(
            k_offs,
            bk,
            q_local,
            bh_i32,
            kv_heads,
            seq_q,
            bh_start,
            q_start,
            k_start,
            first_ptr,
            last_ptr,
            MASK_MODE,
            EVEN_K,
        )
        probs = tl.math.exp2(tl.where(valid, tl.fma(scores, scale_log2e, -lse2), float("-inf")))

    if probs_ptr is not None:
        if EVEN_K:
            tl.store(probs_ptr + offsets, probs.to(probs_ptr.dtype.element_ty))
        else:
            tl.store(probs_ptr + offsets, probs.to(probs_ptr.dtype.element_ty), mask=in_bounds)
    if d_scores_ptr is not None:
        if EVEN_K:
            upstream = tl.load(upstream_ptr + offsets, eviction_policy="evict_first").to(tl.float32)
        else:
            upstream = tl.load(upstream_ptr + offsets, mask=in_bounds, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
        delta = tl.load(delta_ptr + global_row)
        d_scores = probs * (upstream - delta) * scale
        if EVEN_K:
            tl.store(d_scores_ptr + offsets, d_scores.to(d_scores_ptr.dtype.element_ty))
        else:
            tl.store(d_scores_ptr + offsets, d_scores.to(d_scores_ptr.dtype.element_ty), mask=in_bounds)


def _launch_triton(
    kernel,
    device: torch.device,
    variant_key: tuple,
    grid: tuple[int, ...],
    *args,
    **kwargs,
) -> None:
    """Launch a Triton kernel via its cached C-wrapper, falling back cleanly to ``kernel[grid]``."""
    dev_idx = torch.cuda.current_device() if device.index is None else device.index
    full_key = (kernel, dev_idx, variant_key)
    entry = _fast_bins.get(full_key)
    if entry is not None:
        if kernel.device_caches[dev_idx][0]:
            gx = grid[0]
            gy = grid[1] if len(grid) > 1 else 1
            gz = grid[2] if len(grid) > 2 else 1
            entry[0](
                gx,
                gy,
                gz,
                torch.cuda.current_stream(dev_idx).cuda_stream,
                entry[1],
                entry[2],
                None,
                None,
                None,
                *args,
            )
            return
        _fast_bins.pop(full_key, None)

    compiled = kernel[grid](*args, **kwargs)
    if (
        compiled is not None
        and hasattr(compiled, "run")
        and hasattr(compiled, "function")
        and hasattr(compiled, "packed_metadata")
    ):
        _fast_bins[full_key] = (compiled.run, compiled.function, compiled.packed_metadata)


def _bmm_fp32_write(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Write ``a @ b`` into a pre-allocated wide ``out`` (``beta=0``) without allocating a fresh tensor."""
    if a.is_cuda and a.dtype in _SUPPORTED_DTYPES:
        return torch.bmm(a, b, out_dtype=out.dtype, out=out)
    return torch.bmm(a.to(out.dtype), b.to(out.dtype), out=out)


def _pack_q(query: torch.Tensor, *, batch: int, kv_heads: int, group: int, q_len: int, dim: int) -> torch.Tensor:
    """Pack ``[B, H_q, S, D]`` into contiguous ``[B * H_kv, S, G, D]``."""
    total_bh = batch * kv_heads
    if query.is_cuda and total_bh <= _MAX_GRID_Z:
        src = query if (query.stride(-1) == 1 and query.data_ptr() % 16 == 0) else _aligned_contiguous(query)
        q_packed = torch.empty((total_bh, q_len, group, dim), dtype=src.dtype, device=src.device)
        s0, s1, s2 = src.stride(0), src.stride(1), src.stride(2)
        even_d = dim == _HEAD_DIM_BLOCK and s0 % dim == 0 and s1 % dim == 0 and s2 % dim == 0
        if even_d:
            s0, s1, s2 = s0 // dim, s1 // dim, s2 // dim
        _launch_triton(
            _pack_q_kernel,
            src.device,
            (src.dtype, even_d),
            (q_len, group, total_bh),
            src,
            q_packed,
            q_len,
            group,
            kv_heads,
            dim,
            s0,
            s1,
            s2,
            EVEN_D=even_d,
            BLOCK_D=_HEAD_DIM_BLOCK,
            num_warps=2 if even_d else 4,
        )
        return q_packed
    return (
        query.reshape(batch, kv_heads, group, q_len, dim)
        .permute(0, 1, 3, 2, 4)
        .contiguous()
        .view(total_bh, q_len, group, dim)
    )


def _rescale_o(o_acc: torch.Tensor, alpha: torch.Tensor) -> None:
    """Multiply each row of ``o_acc [bh, rows, D]`` by ``alpha [bh * rows]`` in place."""
    if o_acc.is_cuda:
        head_dim = o_acc.shape[-1]
        n_rows = o_acc.numel() // head_dim
        even_d = head_dim == _HEAD_DIM_BLOCK
        _launch_triton(
            _rescale_o_kernel,
            o_acc.device,
            (o_acc.dtype, even_d),
            (n_rows,),
            o_acc,
            alpha,
            head_dim,
            EVEN_D=even_d,
            BLOCK_D=_HEAD_DIM_BLOCK,
            num_warps=4,
        )
        return
    o_acc.mul_(alpha.view(o_acc.shape[0], o_acc.shape[1], 1))


def _scatter_tile(
    src: torch.Tensor,
    dst: torch.Tensor,
    *,
    bq: int,
    group: int,
    kv_heads: int,
    seq_q: int,
    bh_start: int,
    q_start: int,
    out_bshd: bool,
) -> None:
    """Scatter (and cast) ``[bh, bq * G, D]`` into ``[B, S, H_q, D]`` (``out_bshd``) or ``[B, H_q, S, D]``."""
    bh, _, head_dim = src.shape
    if src.is_cuda:
        even_d = head_dim == _HEAD_DIM_BLOCK
        _launch_triton(
            _scatter_tile_kernel,
            src.device,
            (src.dtype, dst.dtype, out_bshd, even_d),
            (bq, group, bh),
            src,
            dst,
            bq,
            group,
            kv_heads,
            head_dim,
            seq_q,
            bh_start,
            q_start,
            OUT_BSHD=out_bshd,
            EVEN_D=even_d,
            BLOCK_D=_HEAD_DIM_BLOCK,
            num_warps=4 if src.dtype == torch.float32 or not even_d else 2,
        )
        return
    tile = src.to(dst.dtype).view(bh, bq, group, head_dim)
    for local_bh in range(bh):
        b, kv_h = divmod(bh_start + local_bh, kv_heads)
        if out_bshd:
            dst[b, q_start : q_start + bq, kv_h * group : (kv_h + 1) * group].copy_(tile[local_bh])
        else:
            dst[b, kv_h * group : (kv_h + 1) * group, q_start : q_start + bq].copy_(tile[local_bh].transpose(0, 1))


def _online_softmax_fwd(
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
    bh, _, bk = scores.shape
    probs = torch.empty(scores.shape, dtype=dtype, device=scores.device) if probs_out is None else probs_out
    block_k = _SOFTMAX_BLOCK_K_SMALL if bk <= _SOFTMAX_BLOCK_K_SMALL else _SOFTMAX_BLOCK_K
    even_k = mask_mode != _MASK_INTERVAL and bk == block_k
    lse_arg = lse if single_k else None
    alpha_arg = None if is_first_k else alpha
    _launch_triton(
        _online_softmax_fwd_kernel,
        scores.device,
        (scores.dtype, dtype, mask_mode, is_first_k, single_k, even_k, block_k, lse_arg is not None),
        (bq, group, bh),
        scores,
        m,
        l_sum,
        alpha_arg,
        lse_arg,
        probs,
        first_k,
        last_k,
        bq,
        bk,
        group,
        kv_heads,
        seq_q,
        bh_start,
        q_start,
        k_start,
        scale * _LOG2E,
        MASK_MODE=mask_mode,
        IS_FIRST_K=is_first_k,
        SINGLE_K=single_k,
        EVEN_K=even_k,
        BLOCK_K=block_k,
        num_warps=4,
    )
    return probs


def _finalize_fwd_out(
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
    bh, _, head_dim = o_acc.shape
    even_d = head_dim == _HEAD_DIM_BLOCK
    _launch_triton(
        _finalize_fwd_out_kernel,
        o_acc.device,
        (o_acc.dtype, o_out.dtype, lse is not None, even_d),
        (bq, group, bh),
        o_acc,
        m,
        l_sum,
        o_out,
        lse,
        bq,
        group,
        kv_heads,
        head_dim,
        seq_q,
        bh_start,
        q_start,
        EVEN_D=even_d,
        BLOCK_D=_HEAD_DIM_BLOCK,
        num_warps=4,
    )


def _pack_do_and_row_dot(
    grad_out: torch.Tensor,
    o_out: torch.Tensor,
    *,
    batch: int,
    kv_heads: int,
    group: int,
    q_len: int,
    dim: int,
    compute_delta: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Pack ``grad_out [B, S, H_q, D]`` to ``[B * H_kv, S, G, D]`` and optionally compute ``delta = sum_d(dO * O)``."""
    total_bh = batch * kv_heads
    src = grad_out.to(o_out.dtype)
    if src.is_cuda and total_bh <= _MAX_GRID_Z:
        if src.stride(-1) != 1 or src.data_ptr() % 16 != 0:
            src = _aligned_contiguous(src)
        do_packed = torch.empty((total_bh, q_len, group, dim), dtype=o_out.dtype, device=src.device)
        delta = (
            torch.empty((total_bh, q_len, group), dtype=torch.float32, device=src.device) if compute_delta else None
        )
        s0, s1, s2 = src.stride(0), src.stride(1), src.stride(2)
        even_d = dim == _HEAD_DIM_BLOCK and s0 % dim == 0 and s1 % dim == 0 and s2 % dim == 0
        if even_d:
            s0, s1, s2 = s0 // dim, s1 // dim, s2 // dim
        _launch_triton(
            _pack_do_and_row_dot_kernel,
            src.device,
            (o_out.dtype, compute_delta, even_d),
            (q_len, group, total_bh),
            src,
            o_out,
            do_packed,
            delta,
            q_len,
            group,
            kv_heads,
            dim,
            s0,
            s1,
            s2,
            COMPUTE_DELTA=compute_delta,
            EVEN_D=even_d,
            BLOCK_D=_HEAD_DIM_BLOCK,
            num_warps=2 if even_d else 4,
        )
        return do_packed, delta

    do_packed = _aligned_contiguous(
        src.reshape(batch, q_len, kv_heads, group, dim)
        .permute(0, 2, 1, 3, 4)
        .contiguous()
        .view(total_bh, q_len, group, dim)
    )
    if not compute_delta:
        return do_packed, None
    o_packed = (
        o_out.reshape(batch, q_len, kv_heads, group, dim)
        .permute(0, 2, 1, 3, 4)
        .contiguous()
        .view(total_bh, q_len, group, dim)
    )
    wide = torch.promote_types(o_out.dtype, torch.float32)
    delta = (do_packed.to(wide) * o_packed.to(wide)).sum(dim=-1)
    return do_packed, delta


def _chunked_softmax_bwd(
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
    bh, _, bk = scores.shape
    probs = (
        None
        if not writes_probs
        else (torch.empty(scores.shape, dtype=dtype, device=scores.device) if probs_out is None else probs_out)
    )
    d_scores = (
        None
        if upstream_scores is None
        else (torch.empty(scores.shape, dtype=dtype, device=scores.device) if d_scores_out is None else d_scores_out)
    )
    block_k = _BWD_BLOCK_K_SMALL if bk <= _BWD_BLOCK_K_SMALL else _BWD_BLOCK_K
    even_k = mask_mode != _MASK_INTERVAL and bk == block_k
    _launch_triton(
        _chunked_softmax_bwd_kernel,
        scores.device,
        (scores.dtype, dtype, mask_mode, even_k, block_k, probs is not None, d_scores is not None),
        (bq, group, bh),
        scores,
        upstream_scores,
        lse,
        delta,
        first_k,
        last_k,
        probs,
        d_scores,
        bq,
        bk,
        group,
        kv_heads,
        seq_q,
        bh_start,
        q_start,
        k_start,
        scale,
        scale * _LOG2E,
        MASK_MODE=mask_mode,
        EVEN_K=even_k,
        BLOCK_K=block_k,
        num_warps=8,
    )
    return probs, d_scores


def _aligned_contiguous(tensor: torch.Tensor) -> torch.Tensor:
    """Contiguous tensor with a 16-byte-aligned base pointer so Triton never recompiles on pointer alignment."""
    if tensor.is_contiguous() and tensor.data_ptr() % 16 == 0:
        return tensor
    return tensor.clone(memory_format=torch.contiguous_format)


def _align_down(value: int, align: int) -> int:
    return (value // align) * align


def _align_up(value: int, align: int, limit: int) -> int:
    return min(((value + align - 1) // align) * align, limit)


def _zero_head_slice(
    out: torch.Tensor,
    kv_heads: int,
    group: int,
    bh_start: int,
    bh_end: int,
    q_start: int,
    q_end: int,
    *,
    out_bshd: bool,
) -> None:
    if bh_start % kv_heads == 0 and bh_end % kv_heads == 0:
        b0, b1 = bh_start // kv_heads, bh_end // kv_heads
        (out[b0:b1, q_start:q_end] if out_bshd else out[b0:b1, :, q_start:q_end]).zero_()
        return
    for bh_i in range(bh_start, bh_end):
        b, kv_h = divmod(bh_i, kv_heads)
        h0, h1 = kv_h * group, (kv_h + 1) * group
        (out[b, q_start:q_end, h0:h1] if out_bshd else out[b, h0:h1, q_start:q_end]).zero_()


def _plan_key_ranges(
    batch: int,
    kv_heads: int,
    bh_step: int,
    q_len: int,
    kv_len: int,
    q_step: int,
    is_causal: bool,
    first_k: torch.Tensor | None,
    last_k: torch.Tensor | None,
) -> list[tuple[int, int, list[tuple[int, int, int, int]]]]:
    """Per ``(bh_start, bh_end)`` slice, the ``(q_start, q_end, k_lo, k_hi)`` spans of every query chunk."""
    q_spans = [(q_start, min(q_start + q_step, q_len)) for q_start in range(0, q_len, q_step)]
    total_bh = batch * kv_heads
    if first_k is None or last_k is None:
        spans = [(q_start, q_end, 0, min(q_end, kv_len) if is_causal else kv_len) for q_start, q_end in q_spans]
        return [(bh_s, min(bh_s + bh_step, total_bh), spans) for bh_s in range(0, total_bh, bh_step)]

    # Interval-masked rows stay within one batch row so each row crops strictly to its own document/padding intervals.
    # Combine lo and hi into one host readback and cache the raw (los, his) on first_k so all global layers share it.
    # Skip caching under torch.inference_mode(): inference tensors have no version counter.
    can_cache = not (first_k.is_inference() or last_k.is_inference())
    cache_key = (q_len, kv_len, q_step, id(last_k), first_k._version, last_k._version) if can_cache else None
    cached = getattr(first_k, "_halo_global_key_range_cache", None) if can_cache else None
    if cached is not None and cached[0] == cache_key:
        los, his = cached[1]
    else:
        lo_vals, hi_vals = [], []
        for b in range(batch):
            for q_start, q_end in q_spans:
                lo_vals.append(first_k[b, q_start:q_end].amin())
                hi_vals.append(last_k[b, q_start:q_end].amax())
        n_vals = len(lo_vals)
        both = torch.stack(lo_vals + hi_vals).tolist()
        los, his = both[:n_vals], both[n_vals:]
        if can_cache:
            first_k._halo_global_key_range_cache = (cache_key, (los, his))

    per_row_bh_step = max(1, min(kv_heads, bh_step))
    plan = []
    idx = 0
    for b in range(batch):
        spans = []
        for q_start, q_end in q_spans:
            lo, hi = int(los[idx]), int(his[idx])
            idx += 1
            if hi < lo or hi < 0 or lo >= kv_len:
                spans.append((q_start, q_end, 0, 0))
            else:
                k_lo = _align_down(max(lo, 0), GEMM_ALIGNMENT)
                k_hi = _align_up(min(hi + 1, kv_len), GEMM_ALIGNMENT, kv_len)
                spans.append((q_start, q_end, k_lo, k_hi))
        row_bh0 = b * kv_heads
        row_bh1 = row_bh0 + kv_heads
        for bh_s in range(row_bh0, row_bh1, per_row_bh_step):
            plan.append((bh_s, min(bh_s + per_row_bh_step, row_bh1), spans))
    return plan


def _tile_mask_mode(q_start: int, k_end: int, is_causal: bool, has_intervals: bool) -> int:
    if has_intervals:
        return _MASK_INTERVAL
    if is_causal and k_end > q_start:
        return _MASK_CAUSAL
    return _MASK_NONE


class _ChunkedGlobalAttention(torch.autograd.Function):
    """Chunked GQA FlashAttention over ``bmm_fp32`` and fused Triton softmax kernels. Saves only ``(O, LSE)``."""

    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        first_k: torch.Tensor | None,
        last_k: torch.Tensor | None,
        scale: float,
        is_causal: bool,
        record_grad: bool,
    ) -> torch.Tensor:
        batch, heads, q_len, dim = query.shape
        kv_heads, kv_len = key.shape[1], key.shape[2]
        group = heads // kv_heads
        total_bh = batch * kv_heads
        records_grad = record_grad and any(ctx.needs_input_grad[:3])
        wide = wide_dtype(query.dtype)
        has_intervals = first_k is not None and last_k is not None

        q_step = min(CHUNK_Q, max(GEMM_ALIGNMENT, q_len))
        k_step = min(CHUNK_K, _SOFTMAX_BLOCK_K, _BWD_BLOCK_K)
        per_bh_bytes = max(1, group * q_step * min(k_step, max(kv_len, 1)) * 4)
        bh_step = max(1, min(total_bh, _MAX_GRID_Z, SCRATCH_BUDGET_BYTES // per_bh_bytes))

        # Pack Q to [B * H_kv, S_q, G, D] so every Q-chunk slice is a zero-copy [bh, bq * G, D] view.
        q_packed = _pack_q(query, batch=batch, kv_heads=kv_heads, group=group, q_len=q_len, dim=dim)
        k_flat = key.contiguous().view(total_bh, kv_len, dim)
        v_flat = value.contiguous().view(total_bh, kv_len, dim)
        first_i32 = _aligned_contiguous(first_k) if has_intervals else None
        last_i32 = _aligned_contiguous(last_k) if has_intervals else None

        # Write directly into final [B, S_q, H_q, D] output layout (zero o_packed buffer or post-loop unpack copy).
        o_out = torch.empty((batch, q_len, heads, dim), dtype=q_packed.dtype, device=query.device)
        lse = torch.empty((total_bh, q_len, group), dtype=wide, device=query.device) if records_grad else None
        plan = _plan_key_ranges(batch, kv_heads, bh_step, q_len, kv_len, q_step, is_causal, first_i32, last_i32)

        # Pre-allocate reusable 1D scratch pools (contiguous & 256B-aligned slices, zero per-tile allocator churn).
        max_bh = max((bh_e - bh_s for bh_s, bh_e, _ in plan), default=1)
        max_rows = max_bh * q_step * group
        max_bk = min(k_step, kv_len)
        scores_pool = torch.empty((max_rows * max_bk,), dtype=wide, device=query.device)
        probs_pool = torch.empty((max_rows * max_bk,), dtype=q_packed.dtype, device=query.device)
        o_single_pool: torch.Tensor | None = None
        o_acc_pool: torch.Tensor | None = None
        m_pool: torch.Tensor | None = None
        l_pool: torch.Tensor | None = None
        alpha_pool: torch.Tensor | None = None

        for bh_start, bh_end, spans in plan:
            bh = bh_end - bh_start
            k_b = k_flat[bh_start:bh_end]
            v_b = v_flat[bh_start:bh_end]

            for q_start, q_end, k_lo, k_hi in spans:
                bq = q_end - q_start
                if k_hi <= k_lo:
                    _zero_head_slice(o_out, kv_heads, group, bh_start, bh_end, q_start, q_end, out_bshd=True)
                    if lse is not None:
                        lse[bh_start:bh_end, q_start:q_end].zero_()
                    continue

                rows_per_bh = bq * group
                n_rows = bh * rows_per_bh
                q_chunk = q_packed[bh_start:bh_end, q_start:q_end].view(bh, rows_per_bh, dim)
                tile_meta = {
                    "bq": bq,
                    "group": group,
                    "kv_heads": kv_heads,
                    "seq_q": q_len,
                    "bh_start": bh_start,
                    "q_start": q_start,
                }

                if k_hi - k_lo <= k_step:
                    bk = k_hi - k_lo
                    scores_view = scores_pool[: n_rows * bk].view(bh, rows_per_bh, bk)
                    probs_view = probs_pool[: n_rows * bk].view(bh, rows_per_bh, bk)
                    direct = kv_heads == 1 and bh == 1
                    if direct:
                        # Single KV head + single batch slice: o_out[bh_start, q_start:q_end] is contiguous [1, bq * G, D].
                        o_target = o_out[bh_start, q_start:q_end].view(1, rows_per_bh, dim)
                    else:
                        if o_single_pool is None:
                            o_single_pool = torch.empty((max_rows * dim,), dtype=q_packed.dtype, device=query.device)
                        o_target = o_single_pool[: n_rows * dim].view(bh, rows_per_bh, dim)
                    _bmm_fp32_write(q_chunk, k_b[:, k_lo:k_hi].transpose(1, 2), scores_view)
                    probs = _online_softmax_fwd(
                        scores_view,
                        None,
                        None,
                        None,
                        lse,
                        first_i32,
                        last_i32,
                        **tile_meta,
                        k_start=k_lo,
                        scale=scale,
                        mask_mode=_tile_mask_mode(q_start, k_hi, is_causal, has_intervals),
                        is_first_k=True,
                        single_k=True,
                        dtype=q_chunk.dtype,
                        probs_out=probs_view,
                    )
                    torch.bmm(probs, v_b[:, k_lo:k_hi], out=o_target)
                    if not direct:
                        _scatter_tile(o_target, o_out, **tile_meta, out_bshd=True)
                    continue

                if m_pool is None:
                    o_acc_pool = torch.empty((max_rows * dim,), dtype=wide, device=query.device)
                    m_pool = torch.empty((max_rows,), dtype=wide, device=query.device)
                    l_pool = torch.empty((max_rows,), dtype=wide, device=query.device)
                    alpha_pool = torch.empty((max_rows,), dtype=wide, device=query.device)
                assert o_acc_pool is not None and l_pool is not None and alpha_pool is not None
                o_acc = o_acc_pool[: n_rows * dim].view(bh, rows_per_bh, dim)
                m = m_pool[:n_rows]
                l_sum = l_pool[:n_rows]
                alpha = alpha_pool[:n_rows]

                # Descending K order: diagonal tile runs first and sets row_max high so subsequent tiles skip O rescale.
                k_starts = range(k_lo, k_hi, k_step)
                first_k_start = k_starts[-1]
                for k_start in reversed(k_starts):
                    k_end = min(k_start + k_step, k_hi)
                    bk = k_end - k_start
                    scores_view = scores_pool[: n_rows * bk].view(bh, rows_per_bh, bk)
                    probs_view = probs_pool[: n_rows * bk].view(bh, rows_per_bh, bk)
                    is_first_k = k_start == first_k_start
                    _bmm_fp32_write(q_chunk, k_b[:, k_start:k_end].transpose(1, 2), scores_view)
                    probs = _online_softmax_fwd(
                        scores_view,
                        m,
                        l_sum,
                        alpha,
                        None,
                        first_i32,
                        last_i32,
                        **tile_meta,
                        k_start=k_start,
                        scale=scale,
                        mask_mode=_tile_mask_mode(q_start, k_end, is_causal, has_intervals),
                        is_first_k=is_first_k,
                        single_k=False,
                        dtype=q_chunk.dtype,
                        probs_out=probs_view,
                    )
                    if is_first_k:
                        _bmm_fp32_write(probs, v_b[:, k_start:k_end], o_acc)
                    else:
                        _rescale_o(o_acc, alpha)
                        bmm_fp32(probs, v_b[:, k_start:k_end], out=o_acc)

                _finalize_fwd_out(o_acc, m, l_sum, o_out, lse, **tile_meta)

        if records_grad:
            ctx.save_for_backward(q_packed, k_flat, v_flat, o_out, lse, first_i32, last_i32)
            ctx.plan = plan
            ctx.meta = (batch, heads, kv_heads, q_len, kv_len, dim, q_step, k_step, scale, is_causal, has_intervals)
        return o_out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        q_packed, k_flat, v_flat, o_out, lse, first_i32, last_i32 = ctx.saved_tensors
        batch, heads, kv_heads, q_len, kv_len, dim, q_step, k_step, scale, is_causal, has_intervals = ctx.meta
        group = heads // kv_heads
        needs_q, needs_k, needs_v = ctx.needs_input_grad[:3]
        needs_d_scores = needs_q or needs_k
        wide = wide_dtype(q_packed.dtype)

        do_packed, delta = _pack_do_and_row_dot(
            grad_out,
            o_out,
            batch=batch,
            kv_heads=kv_heads,
            group=group,
            q_len=q_len,
            dim=dim,
            compute_delta=needs_d_scores,
        )
        grad_query = (
            torch.empty((batch, heads, q_len, dim), dtype=q_packed.dtype, device=q_packed.device) if needs_q else None
        )

        # Single-Q fast path (q_len <= q_step): every K-tile is visited by at most one Q-chunk, so dK and dV write
        # directly to bf16 via torch.bmm (tensor-core fp32 reduction, zero fp32 buffer / zeros / baddbmm / cast).
        single_q = q_len <= q_step
        if single_q:
            covers_all_k = all(k_lo == 0 and k_hi == kv_len for _, _, spans in ctx.plan for _, _, k_lo, k_hi in spans)
            alloc_kv = torch.empty if covers_all_k else torch.zeros
            dk_buf = alloc_kv(k_flat.shape, dtype=k_flat.dtype, device=k_flat.device) if needs_k else None
            dv_buf = alloc_kv(v_flat.shape, dtype=v_flat.dtype, device=v_flat.device) if needs_v else None
        else:
            dk_buf = torch.zeros(k_flat.shape, dtype=wide, device=k_flat.device) if needs_k else None
            dv_buf = torch.zeros(v_flat.shape, dtype=wide, device=v_flat.device) if needs_v else None

        max_bh = max((bh_e - bh_s for bh_s, bh_e, _ in ctx.plan), default=1)
        max_rows = max_bh * q_step * group
        max_bk = min(k_step, kv_len)
        scores_pool = torch.empty((max_rows * max_bk,), dtype=wide, device=q_packed.device)
        upstream_pool = (
            torch.empty((max_rows * max_bk,), dtype=wide, device=q_packed.device) if needs_d_scores else None
        )
        probs_pool = (
            torch.empty((max_rows * max_bk,), dtype=q_packed.dtype, device=q_packed.device) if needs_v else None
        )
        ds_pool = (
            torch.empty((max_rows * max_bk,), dtype=q_packed.dtype, device=q_packed.device) if needs_d_scores else None
        )
        dq_single_pool: torch.Tensor | None = None
        dq_acc_pool: torch.Tensor | None = None

        with torch.autocast(grad_out.device.type, enabled=False):
            for bh_start, bh_end, spans in ctx.plan:
                bh = bh_end - bh_start
                k_b = k_flat[bh_start:bh_end]
                v_b = v_flat[bh_start:bh_end]
                dk_b = None if dk_buf is None else dk_buf[bh_start:bh_end]
                dv_b = None if dv_buf is None else dv_buf[bh_start:bh_end]

                for q_start, q_end, k_lo, k_hi in spans:
                    bq = q_end - q_start
                    if k_hi <= k_lo:
                        if grad_query is not None:
                            _zero_head_slice(
                                grad_query, kv_heads, group, bh_start, bh_end, q_start, q_end, out_bshd=False
                            )
                        continue

                    rows_per_bh = bq * group
                    n_rows = bh * rows_per_bh
                    q_chunk = q_packed[bh_start:bh_end, q_start:q_end].view(bh, rows_per_bh, dim)
                    do_chunk = do_packed[bh_start:bh_end, q_start:q_end].view(bh, rows_per_bh, dim)
                    tile_meta = {
                        "bq": bq,
                        "group": group,
                        "kv_heads": kv_heads,
                        "seq_q": q_len,
                        "bh_start": bh_start,
                        "q_start": q_start,
                    }
                    single_k = k_hi - k_lo <= k_step
                    dq_chunk_fp32: torch.Tensor | None = None
                    if needs_q and not single_k:
                        if dq_acc_pool is None:
                            dq_acc_pool = torch.empty((max_rows * dim,), dtype=wide, device=q_packed.device)
                        dq_chunk_fp32 = dq_acc_pool[: n_rows * dim].view(bh, rows_per_bh, dim)

                    for k_idx, k_start in enumerate(range(k_lo, k_hi, k_step)):
                        k_end = min(k_start + k_step, k_hi)
                        bk = k_end - k_start
                        k_chunk = k_b[:, k_start:k_end]
                        v_chunk = v_b[:, k_start:k_end]
                        scores_view = scores_pool[: n_rows * bk].view(bh, rows_per_bh, bk)
                        _bmm_fp32_write(q_chunk, k_chunk.transpose(1, 2), scores_view)
                        upstream_view = None
                        if needs_d_scores:
                            assert upstream_pool is not None
                            upstream_view = _bmm_fp32_write(
                                do_chunk,
                                v_chunk.transpose(1, 2),
                                upstream_pool[: n_rows * bk].view(bh, rows_per_bh, bk),
                            )
                        probs_view = (
                            None if probs_pool is None else probs_pool[: n_rows * bk].view(bh, rows_per_bh, bk)
                        )
                        ds_view = None if ds_pool is None else ds_pool[: n_rows * bk].view(bh, rows_per_bh, bk)
                        probs, d_scores = _chunked_softmax_bwd(
                            scores_view,
                            upstream_view,
                            lse,
                            delta,
                            first_i32,
                            last_i32,
                            **tile_meta,
                            k_start=k_start,
                            scale=scale,
                            mask_mode=_tile_mask_mode(q_start, k_end, is_causal, has_intervals),
                            writes_probs=needs_v,
                            dtype=q_chunk.dtype,
                            probs_out=probs_view,
                            d_scores_out=ds_view,
                        )
                        if needs_q:
                            assert d_scores is not None and grad_query is not None
                            if single_k:
                                if dq_single_pool is None:
                                    dq_single_pool = torch.empty(
                                        (max_rows * dim,), dtype=q_packed.dtype, device=q_packed.device
                                    )
                                dq_bf16 = dq_single_pool[: n_rows * dim].view(bh, rows_per_bh, dim)
                                torch.bmm(d_scores, k_chunk, out=dq_bf16)
                                _scatter_tile(dq_bf16, grad_query, **tile_meta, out_bshd=False)
                            else:
                                assert dq_chunk_fp32 is not None
                                if k_idx == 0:
                                    _bmm_fp32_write(d_scores, k_chunk, dq_chunk_fp32)
                                else:
                                    bmm_fp32(d_scores, k_chunk, out=dq_chunk_fp32)
                        if dk_b is not None:
                            assert d_scores is not None
                            if single_q:
                                torch.bmm(d_scores.transpose(1, 2), q_chunk, out=dk_b[:, k_start:k_end])
                            else:
                                bmm_fp32(d_scores.transpose(1, 2), q_chunk, out=dk_b[:, k_start:k_end])
                        if dv_b is not None:
                            assert probs is not None
                            if single_q:
                                torch.bmm(probs.transpose(1, 2), do_chunk, out=dv_b[:, k_start:k_end])
                            else:
                                bmm_fp32(probs.transpose(1, 2), do_chunk, out=dv_b[:, k_start:k_end])

                    if grad_query is not None and dq_chunk_fp32 is not None:
                        _scatter_tile(dq_chunk_fp32, grad_query, **tile_meta, out_bshd=False)

        if dk_buf is None:
            grad_key = None
        else:
            grad_key = (dk_buf if single_q else dk_buf.to(k_flat.dtype)).view(batch, kv_heads, kv_len, dim)
        if dv_buf is None:
            grad_value = None
        else:
            grad_value = (dv_buf if single_q else dv_buf.to(v_flat.dtype)).view(batch, kv_heads, kv_len, dim)
        return grad_query, grad_key, grad_value, None, None, None, None, None


def effective_dtype(tensor: torch.Tensor) -> torch.dtype:
    """Post-autocast dtype of ``tensor`` from metadata alone (no tensor allocation or cast kernel)."""
    if tensor.dtype != torch.float64 and torch.is_autocast_enabled(tensor.device.type):
        return torch.get_autocast_dtype(tensor.device.type)
    return tensor.dtype


def supports_chunked_global_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
) -> bool:
    """Whether ``(query, key, value)`` can run on the CUDA chunked global attention kernel (plain half CUDA tensors,
    matching shapes/dtypes after autocast, GEMM-aligned head dim, valid GQA head grouping)."""
    if not chunked_global_attention_enabled():
        return False
    if not all(type(t) is torch.Tensor and t.device.type == "cuda" and t.ndim == 4 for t in (query, key, value)):
        return False
    q_dtype, k_dtype, v_dtype = effective_dtype(query), effective_dtype(key), effective_dtype(value)
    if q_dtype not in _SUPPORTED_DTYPES or not (q_dtype == k_dtype == v_dtype):
        return False
    if key.shape != value.shape or query.shape[0] != key.shape[0] or query.shape[-1] != key.shape[-1]:
        return False
    batch, heads, q_len, dim = query.shape
    kv_heads, kv_len = key.shape[1], key.shape[2]
    return (
        batch > 0
        and q_len > 0
        and kv_len > 0
        and heads > 0
        and kv_heads > 0
        and heads % kv_heads == 0
        and dim > 0
        and dim % GEMM_ALIGNMENT == 0
    )


def chunked_global_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float,
    *,
    is_causal: bool,
    key_bounds: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """``[B, H, S_q, D]`` query and ``[B, H_kv, S_kv, D]`` key/value -> ``[B, S_q, H, D]`` output."""
    q, k, v = to_autocast_dtype(query, key, value)
    first_k, last_k = (None, None) if key_bounds is None else key_bounds
    record_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v))
    with torch.autocast(q.device.type, enabled=False):
        return _ChunkedGlobalAttention.apply(q, k, v, first_k, last_k, float(scale), is_causal, record_grad)


def warm_chunked_global_attention_kernels(
    *,
    dtype: torch.dtype,
    device: torch.device | None = None,
    head_dims: Iterable[int] | None = None,
) -> None:
    """Compile every Triton variant of wide-head global attention at load so no rank compiles mid-step. Rank-local."""
    if not chunked_global_attention_enabled() or dtype not in _SUPPORTED_DTYPES:
        return
    if device is None:
        if not torch.cuda.is_available():
            return
        device = torch.device("cuda", torch.cuda.current_device())
    if device.type != "cuda":
        return
    dev_index = torch.cuda.current_device() if device.index is None else device.index
    side = GEMM_ALIGNMENT
    # Warm only the EVEN_D specialization(s) needed by head_dims (both when head_dims is omitted).
    wanted_even = {False, True} if head_dims is None else {d == _HEAD_DIM_BLOCK for d in head_dims}
    pending_even = sorted(even for even in wanted_even if (dtype, dev_index, even) not in _warmed_keys)
    if not pending_even:
        return
    need_softmax = not any(k[0] == dtype and k[1] == dev_index for k in _warmed_keys)

    m = torch.zeros((side,), dtype=torch.float32, device=device)
    l_sum = torch.ones((side,), dtype=torch.float32, device=device)
    alpha = torch.ones((side,), dtype=torch.float32, device=device)
    lse = torch.zeros((1, side, 1), dtype=torch.float32, device=device)
    warm_meta = {"bq": side, "group": 1, "kv_heads": 1, "seq_q": side, "bh_start": 0, "q_start": 0}

    if need_softmax:
        scores_ragged_small = torch.zeros((1, side, side), dtype=torch.float32, device=device)
        scores_even_small = torch.zeros((1, side, _SOFTMAX_BLOCK_K_SMALL), dtype=torch.float32, device=device)
        scores_ragged_large = torch.zeros((1, side, _SOFTMAX_BLOCK_K_SMALL + side), dtype=torch.float32, device=device)
        scores_even_large = torch.zeros((1, side, _SOFTMAX_BLOCK_K), dtype=torch.float32, device=device)
        first_k = torch.zeros((1, side), dtype=torch.int32, device=device)
        last_k = torch.full((1, side), side - 1, dtype=torch.int32, device=device)
        delta = torch.zeros((1, side, 1), dtype=torch.float32, device=device)
        mode_scores = (
            (_MASK_NONE, scores_ragged_small),
            (_MASK_NONE, scores_even_small),
            (_MASK_NONE, scores_ragged_large),
            (_MASK_NONE, scores_even_large),
            (_MASK_CAUSAL, scores_ragged_small),
            (_MASK_CAUSAL, scores_even_small),
            (_MASK_CAUSAL, scores_ragged_large),
            (_MASK_CAUSAL, scores_even_large),
            (_MASK_INTERVAL, scores_ragged_small),
            (_MASK_INTERVAL, scores_ragged_large),
        )
        for mode, sc in mode_scores:
            fk = first_k if mode == _MASK_INTERVAL else None
            lk = last_k if mode == _MASK_INTERVAL else None
            for is_first_k in (True, False):
                _online_softmax_fwd(
                    sc,
                    m,
                    l_sum,
                    None if is_first_k else alpha,
                    None,
                    fk,
                    lk,
                    **warm_meta,
                    k_start=0,
                    scale=1.0,
                    mask_mode=mode,
                    is_first_k=is_first_k,
                    single_k=False,
                    dtype=dtype,
                )
            for lse_arg in (lse, None):
                _online_softmax_fwd(
                    sc,
                    None,
                    None,
                    None,
                    lse_arg,
                    fk,
                    lk,
                    **warm_meta,
                    k_start=0,
                    scale=1.0,
                    mask_mode=mode,
                    is_first_k=True,
                    single_k=True,
                    dtype=dtype,
                )
            for upstream, writes_probs in ((sc, True), (sc, False), (None, True)):
                _chunked_softmax_bwd(
                    sc,
                    upstream,
                    lse,
                    None if upstream is None else delta,
                    fk,
                    lk,
                    **warm_meta,
                    k_start=0,
                    scale=1.0,
                    mask_mode=mode,
                    writes_probs=writes_probs,
                    dtype=dtype,
                )

    for even_d in pending_even:
        d = _HEAD_DIM_BLOCK if even_d else side
        q_dummy = torch.zeros((1, 1, side, d), dtype=dtype, device=device)
        _pack_q(q_dummy, batch=1, kv_heads=1, group=1, q_len=side, dim=d)

        o_acc = torch.zeros((1, side, d), dtype=torch.float32, device=device)
        _rescale_o(o_acc, alpha)

        o_slice = torch.zeros((1, side, d), dtype=dtype, device=device)
        o_out = torch.zeros((1, side, 1, d), dtype=dtype, device=device)
        _scatter_tile(o_slice, o_out, **warm_meta, out_bshd=True)
        _finalize_fwd_out(o_acc, m, l_sum, o_out, lse, **warm_meta)
        _finalize_fwd_out(o_acc, m, l_sum, o_out, None, **warm_meta)

        for compute_delta in (True, False):
            _pack_do_and_row_dot(
                o_out, o_out, batch=1, kv_heads=1, group=1, q_len=side, dim=d, compute_delta=compute_delta
            )

        _scatter_tile(o_acc, q_dummy, **warm_meta, out_bshd=False)
        _scatter_tile(o_slice, q_dummy, **warm_meta, out_bshd=False)
        _warmed_keys.add((dtype, dev_index, even_d))

    logger.info(
        f"Compiled chunked global attention Triton kernels for {dtype} on cuda:{dev_index} (even_d={pending_even})"
    )
