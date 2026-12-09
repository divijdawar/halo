"""Chunked linear projection + in-place softcapped cross-entropy kernel.

Designed for large-vocabulary causal LMs (such as Gemma 4's ``V=262,144``, ``H=2,816``, ``softcap=30.0``) where:
- Unfused ``lm_head + softcap + CE`` materializes multiple ``[N, V]`` planes (~11 GiB at 4k, ~85 GiB at 32k) and
  spends >50% of head time on elementwise HBM round-trips.
- Stock Liger FLCE sizes chunks by ``ceil(V / H) = 94``, forcing 64 tiny chunks per step and thrashing HBM with
  hundreds of GB of repeated ``weight`` and fp32 ``dweight`` reads/writes (~100 ms floor on B200).

Optimizations combined in this kernel:
1. **Zero-``nonzero`` fused Triton compaction & scatter:** drops ``target == ignore_index`` rows (e.g. ~50% prompt
   tokens under ``train_on_completions_only: true``) before the ``lm_head`` GEMM using a single ``cumsum`` (whose
   last element supplies ``n_valid`` with no ``sum()`` reduction) + fused Triton gather/scatter kernels.
2. **Distributed DP token load balancing (optional ``dp_group``):** exchanges supervised counts in a single
   ``all_gather_into_tensor``, greedily rebalances asymmetric ranks over NVLink via synchronous default-stream
   ``all_to_all_single`` (packing ``loss``+``pred`` into one collective), enforces identical ``num_chunks`` across all
   ranks (eliminating cross-rank desync stalls), and lets FSDP2's ``reduce_scatter`` sum the algebraically invariant
   ``dW`` contributions.
3. **Exact-1-hot + absorbed-scale Blackwell FP8 backward (SM90+/SM100, auto when ``M >= 2048``):**
   - Forward ``lm_head`` GEMM and FP32 softcap CE stay 100% pure BF16/FP32 so loss, logits, and argmax are unchanged.
   - Decomposes ``dL/dz = (p - 1_y) * s' = P - 1_y * s'_y`` into a smooth non-negative ``P = p * s'`` term plus an
     exact BF16 1-hot term (avoiding the 40x accuracy drop of naive FP8 on the ``-1`` target spike; achieves
     ``cos >= 0.99999`` on both high-entropy init and peaked/mixed-entropy distributions).
   - Emits row-scaled ``P_fp8`` (1 B/elem) directly in CE Pass 2 using Pass 1's ``max_p = exp2(m2 - lse2)`` (zero
     extra pass, releasing the BF16 logits buffer immediately), computes ``dx`` via rowwise ``torch._scaled_mm``
     (~2,700 TFLOPS) + in-place Triton 1-hot subtraction, and absorbs ``scale_p * dloss`` into ``x`` so ``dW`` runs
     as tensorwise ``torch._scaled_mm`` (~4,390 TFLOPS on B200) with zero re-quantization of ``P``.
4. **Software-pipelined Blackwell Triton softcap CE kernel:** ``BLOCK_V=4096``, ``num_warps=8``, ``num_stages=3``
   (5.45 TB/s on B200), single-instruction PTX ``tanh.approx.f32``, hardware ``exp2``/``log2`` softmax, mask-free
   ``EVEN_V`` path with ``evict_first`` cache hints, guarded ``argmax``, and pure-BF16 + ``quack`` multi-chunk fallback.
"""

from __future__ import annotations

import functools
import logging
from typing import Literal

import torch
import torch.distributed as dist
from torch import Tensor
from torch.amp import custom_bwd, custom_fwd

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only host without triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

from halo.kernels.logprobs import LABEL_IGNORE_INDEX

logger = logging.getLogger(__name__)

# 16384 compacted rows (<= 8 GiB BF16 logits, vs 85 GiB baseline at 32k) keeps 1k-32k completion-only SFT
# single-chunk with zero fp32 dW accumulator while chunking 64k+ long-context cleanly via quack fp32 dW.
DEFAULT_CHUNK_SIZE = 16384

# 8-element BF16 alignment (16 bytes) for quack TMA; 16-element minimum / 128-element optimal K-tile for SM100 FP8.
_QUACK_ALIGN = 8
_FP8_ALIGN = 16
_FP8_K_ALIGN = 128

# Minimum compacted row count where factored tensorwise FP8 dx+dW (~4,390 TFLOPS) beats pure BF16 after W-quant.
_FP8_BWD_MIN_M = 1024

# 4096 / 256 threads (8 warps, 3 software pipeline stages) -> 5.45 TB/s on B200 HBM3e.
_MAX_CE_BLOCK_V = 4096
_CE_NUM_STAGES = 3

# Minimum per-rank supervised-token skew before triggering cross-rank NVLink rebalancing.
_MIN_BALANCE_SKEW = 64

# cuBLASLt SM100 NN dx GEMM ([M, V] @ [V, H]) hits a 2.38-wave quantization cliff near M=4096 for large vocab.
_DX_WAVE_CLIFF_MIN_M = 3584
_DX_WAVE_CLIFF_MAX_M = 4608
_DX_WAVE_CLIFF_SLAB = 1024
_DX_WAVE_CLIFF_MIN_V = 65536


def _ce_launch_config(n_cols: int) -> tuple[int, int]:
    """Choose ``(BLOCK_V, num_warps)`` for ``_inplace_softcap_ce_kernel`` maximizing SM100 HBM3e bandwidth."""
    if not _HAS_TRITON:
        raise RuntimeError("triton is required to launch _inplace_softcap_ce_kernel")
    block_v = min(_MAX_CE_BLOCK_V, triton.next_power_of_2(max(n_cols, 16)))
    num_warps = 8 if block_v >= 1024 else 4
    return block_v, num_warps


def _plan_chunks(
    n_rows: int, chunk_size: int, *, ref_rows: int | None = None, align: int = _QUACK_ALIGN
) -> tuple[int, int]:
    """Choose ``(num_chunks, eff_chunk_size)`` absorbing tiny <=6.25% tails and matching ``ref_rows`` across ranks."""
    plan_rows = max(n_rows, ref_rows) if ref_rows is not None else n_rows
    if plan_rows <= 0:
        return 1, max(1, n_rows)
    slop = chunk_size // 16
    if plan_rows <= chunk_size + slop:
        return 1, max(n_rows, 1)
    num_chunks = (plan_rows - slop + chunk_size - 1) // chunk_size
    if slop == 0:
        return num_chunks, chunk_size
    eff_chunk = (n_rows + num_chunks - 1) // num_chunks
    if n_rows % align == 0 and eff_chunk >= align:
        eff_chunk = ((eff_chunk + align - 1) // align) * align
    return num_chunks, max(eff_chunk, 1)


def _supports_fp8_bwd(
    n_rows: int,
    hidden: int,
    vocab: int,
    x_dtype: torch.dtype,
    weight_dtype: torch.dtype,
    device: torch.device,
    *,
    num_chunks: int,
    fp8_bwd: bool | None,
) -> bool:
    """Whether exact-1-hot absorbed-scale FP8 backward should be used for this single-chunk training step."""
    if fp8_bwd is False:
        return False
    if not _HAS_TRITON or device.type != "cuda" or num_chunks != 1:
        return False
    if x_dtype != torch.bfloat16 or weight_dtype != torch.bfloat16:
        return False
    if n_rows == 0 or hidden % _FP8_ALIGN != 0 or vocab % _FP8_ALIGN != 0:
        return False
    if fp8_bwd is None and n_rows < _FP8_BWD_MIN_M:
        return False
    major, _ = torch.cuda.get_device_capability(device)
    return major >= 9


if _HAS_TRITON:

    @triton.jit
    def _fast_tanh(x):
        """Single-instruction hardware MUFU ``tanh.approx.f32`` (~2e-6 error, 2000x finer than BF16)."""
        return tl.inline_asm_elementwise(
            "tanh.approx.f32 $0, $1;",
            constraints="=f,f",
            args=[x],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _inplace_softcap_ce_kernel(
        logits_ptr,
        stride_logits_row,
        targets_ptr,
        loss_ptr,
        predicted_ptr,
        n_cols,
        ignore_index,
        softcap,
        inv_softcap,
        HAS_SOFTCAP: tl.constexpr,
        COMPUTE_GRAD: tl.constexpr,
        RETURN_PREDICTED: tl.constexpr,
        EVEN_V: tl.constexpr,
        BLOCK_V: tl.constexpr,
        STAGES: tl.constexpr,
    ):
        """One program per token row: software-pipelined fp32 online-exp2 CE, guarded argmax, and in-place dlogits."""
        row_idx = tl.program_id(0).to(tl.int64)
        row_ptr = logits_ptr + row_idx * tl.full((), stride_logits_row, dtype=tl.int64)
        y = tl.load(targets_ptr + row_idx).to(tl.int64)

        if y == ignore_index:
            tl.store(loss_ptr + row_idx, 0.0)
            if RETURN_PREDICTED:
                tl.store(predicted_ptr + row_idx, -1)
            if COMPUTE_GRAD:
                zero = tl.zeros((BLOCK_V,), dtype=row_ptr.dtype.element_ty)
                for col_start in range(0, n_cols, BLOCK_V):
                    cols = col_start + tl.arange(0, BLOCK_V)
                    if EVEN_V:
                        tl.store(row_ptr + cols, zero, eviction_policy="evict_first")
                    else:
                        tl.store(row_ptr + cols, zero, mask=cols < n_cols, eviction_policy="evict_first")
            return

        log2e: tl.constexpr = 1.4426950408889634
        ln2: tl.constexpr = 0.6931471805599453
        softcap_log2e = softcap * log2e

        # Target logit read once before streaming, matching the exact fp32 value used in softmax.
        z_y = tl.load(row_ptr + y).to(tl.float32)
        if HAS_SOFTCAP:
            t_y = _fast_tanh(z_y * inv_softcap)
            s_y = t_y * softcap
        else:
            t_y = 0.0
            s_y = z_y

        # Pass 1: software-pipelined online softmax in base-2 (hardware EX2 + tanh.approx) + guarded argmax.
        m2 = tl.full((), float("-inf"), dtype=tl.float32)
        d = tl.full((), 0.0, dtype=tl.float32)
        best_val = tl.full((), float("-inf"), dtype=tl.float32)
        best_idx = tl.full((), 0, dtype=tl.int64)

        for col_start in tl.range(0, n_cols, BLOCK_V, num_stages=STAGES):
            cols = col_start + tl.arange(0, BLOCK_V)
            if EVEN_V:
                z = tl.load(row_ptr + cols, eviction_policy="evict_first").to(tl.float32)
                if HAS_SOFTCAP:  # noqa: SIM108 - compile-time tl.constexpr branch
                    s2 = _fast_tanh(z * inv_softcap) * softcap_log2e
                else:
                    s2 = z * log2e
            else:
                mask = cols < n_cols
                z = tl.load(row_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                if HAS_SOFTCAP:
                    s2 = tl.where(mask, _fast_tanh(z * inv_softcap) * softcap_log2e, float("-inf"))
                else:
                    s2 = tl.where(mask, z * log2e, float("-inf"))

            block_max2 = tl.max(s2, axis=0)
            m2_new = tl.maximum(m2, block_max2)
            d = d * tl.math.exp2(m2 - m2_new) + tl.sum(tl.math.exp2(s2 - m2_new), axis=0)
            m2 = m2_new

            if RETURN_PREDICTED:  # noqa: SIM102 - compile-time tl.constexpr guard
                if block_max2 > best_val:
                    best_val = block_max2
                    best_idx = tl.argmax(s2, axis=0).to(tl.int64) + col_start

        lse2 = m2 + tl.math.log2(d)
        tl.store(loss_ptr + row_idx, lse2 * ln2 - s_y)
        if RETURN_PREDICTED:
            tl.store(predicted_ptr + row_idx, best_idx)

        # Pass 2 (training only): overwrite logits in-place with p * ds/dz, then apply the single -1 fixup at col y.
        if COMPUTE_GRAD:
            for col_start in tl.range(0, n_cols, BLOCK_V, num_stages=STAGES):
                cols = col_start + tl.arange(0, BLOCK_V)
                if EVEN_V:
                    z = tl.load(row_ptr + cols, eviction_policy="evict_first").to(tl.float32)
                    if HAS_SOFTCAP:
                        t = _fast_tanh(z * inv_softcap)
                        s2 = t * softcap_log2e
                        ds_dz = tl.fma(-t, t, 1.0)
                    else:
                        s2 = z * log2e
                        ds_dz = 1.0
                    d_z = tl.math.exp2(s2 - lse2) * ds_dz
                    tl.store(row_ptr + cols, d_z.to(row_ptr.dtype.element_ty), eviction_policy="evict_first")
                else:
                    mask = cols < n_cols
                    z = tl.load(row_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                    if HAS_SOFTCAP:
                        t = _fast_tanh(z * inv_softcap)
                        s2 = t * softcap_log2e
                        ds_dz = tl.fma(-t, t, 1.0)
                    else:
                        s2 = z * log2e
                        ds_dz = 1.0
                    d_z = tl.math.exp2(s2 - lse2) * ds_dz
                    tl.store(
                        row_ptr + cols, d_z.to(row_ptr.dtype.element_ty), mask=mask, eviction_policy="evict_first"
                    )

            tl.debug_barrier()
            p_y = tl.math.exp2(s_y * log2e - lse2)
            ds_dz_y = tl.fma(-t_y, t_y, 1.0) if HAS_SOFTCAP else 1.0
            tl.store(row_ptr + y, ((p_y - 1.0) * ds_dz_y).to(row_ptr.dtype.element_ty))

    @triton.jit
    def _ce_emit_fp8_kernel(
        logits_ptr,
        stride_logits_row,
        p_fp8_ptr,
        stride_p_row,
        targets_ptr,
        loss_ptr,
        predicted_ptr,
        scale_p_ptr,
        ds_dz_y_ptr,
        n_cols,
        ignore_index,
        softcap,
        inv_softcap,
        HAS_SOFTCAP: tl.constexpr,
        RETURN_PREDICTED: tl.constexpr,
        EVEN_V: tl.constexpr,
        BLOCK_V: tl.constexpr,
        STAGES: tl.constexpr,
    ):
        """FP32 softcap CE emitting row-scaled ``P_fp8 = quant(p * ds/dz)``, ``scale_p``, and 1-hot ``ds_dz_y``."""
        row_idx = tl.program_id(0).to(tl.int64)
        row_ptr = logits_ptr + row_idx * tl.full((), stride_logits_row, dtype=tl.int64)
        out_ptr = p_fp8_ptr + row_idx * tl.full((), stride_p_row, dtype=tl.int64)
        y = tl.load(targets_ptr + row_idx).to(tl.int64)

        if y == ignore_index:
            tl.store(loss_ptr + row_idx, 0.0)
            tl.store(scale_p_ptr + row_idx, 0.0)
            tl.store(ds_dz_y_ptr + row_idx, 0.0)
            if RETURN_PREDICTED:
                tl.store(predicted_ptr + row_idx, -1)
            zero = tl.zeros((BLOCK_V,), dtype=tl.float8e4nv)
            for col_start in range(0, n_cols, BLOCK_V):
                cols = col_start + tl.arange(0, BLOCK_V)
                if EVEN_V:
                    tl.store(out_ptr + cols, zero, eviction_policy="evict_first")
                else:
                    tl.store(out_ptr + cols, zero, mask=cols < n_cols, eviction_policy="evict_first")
            return

        log2e: tl.constexpr = 1.4426950408889634
        ln2: tl.constexpr = 0.6931471805599453
        softcap_log2e = softcap * log2e

        z_y = tl.load(row_ptr + y).to(tl.float32)
        if HAS_SOFTCAP:
            t_y = _fast_tanh(z_y * inv_softcap)
            s_y = t_y * softcap
            ds_dz_y = tl.fma(-t_y, t_y, 1.0)
        else:
            s_y = z_y
            ds_dz_y = 1.0
        tl.store(ds_dz_y_ptr + row_idx, ds_dz_y)

        # Pass 1: online softmax in base-2 + guarded argmax.
        m2 = tl.full((), float("-inf"), dtype=tl.float32)
        d = tl.full((), 0.0, dtype=tl.float32)
        best_val = tl.full((), float("-inf"), dtype=tl.float32)
        best_idx = tl.full((), 0, dtype=tl.int64)

        for col_start in tl.range(0, n_cols, BLOCK_V, num_stages=STAGES):
            cols = col_start + tl.arange(0, BLOCK_V)
            if EVEN_V:
                z = tl.load(row_ptr + cols, eviction_policy="evict_first").to(tl.float32)
                if HAS_SOFTCAP:  # noqa: SIM108 - compile-time tl.constexpr branch
                    s2 = _fast_tanh(z * inv_softcap) * softcap_log2e
                else:
                    s2 = z * log2e
            else:
                mask = cols < n_cols
                z = tl.load(row_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                if HAS_SOFTCAP:
                    s2 = tl.where(mask, _fast_tanh(z * inv_softcap) * softcap_log2e, float("-inf"))
                else:
                    s2 = tl.where(mask, z * log2e, float("-inf"))

            block_max2 = tl.max(s2, axis=0)
            m2_new = tl.maximum(m2, block_max2)
            d = d * tl.math.exp2(m2 - m2_new) + tl.sum(tl.math.exp2(s2 - m2_new), axis=0)
            m2 = m2_new

            if RETURN_PREDICTED:  # noqa: SIM102 - compile-time tl.constexpr guard
                if block_max2 > best_val:
                    best_val = block_max2
                    best_idx = tl.argmax(s2, axis=0).to(tl.int64) + col_start

        lse2 = m2 + tl.math.log2(d)
        tl.store(loss_ptr + row_idx, lse2 * ln2 - s_y)
        if RETURN_PREDICTED:
            tl.store(predicted_ptr + row_idx, best_idx)

        # Row scale from Pass-1 max probability (upper bound on max(p * ds/dz) since 0 <= ds/dz <= 1).
        max_p = tl.maximum(tl.math.exp2(m2 - lse2), 1e-12)
        scale_p = max_p * (1.0 / 448.0)
        inv_scale_p = 448.0 / max_p
        tl.store(scale_p_ptr + row_idx, scale_p)

        # Pass 2: emit smooth non-negative P_fp8 = clamp((p * ds/dz) / scale_p, 0, 448) in 1 B/elem (no 1-hot spike!).
        for col_start in tl.range(0, n_cols, BLOCK_V, num_stages=STAGES):
            cols = col_start + tl.arange(0, BLOCK_V)
            if EVEN_V:
                z = tl.load(row_ptr + cols, eviction_policy="evict_first").to(tl.float32)
                if HAS_SOFTCAP:
                    t = _fast_tanh(z * inv_softcap)
                    s2 = t * softcap_log2e
                    ds_dz = tl.fma(-t, t, 1.0)
                else:
                    s2 = z * log2e
                    ds_dz = 1.0
                p_q = tl.clamp(tl.math.exp2(s2 - lse2) * ds_dz * inv_scale_p, 0.0, 448.0)
                tl.store(out_ptr + cols, p_q.to(tl.float8e4nv), eviction_policy="evict_first")
            else:
                mask = cols < n_cols
                z = tl.load(row_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                if HAS_SOFTCAP:
                    t = _fast_tanh(z * inv_softcap)
                    s2 = t * softcap_log2e
                    ds_dz = tl.fma(-t, t, 1.0)
                else:
                    s2 = z * log2e
                    ds_dz = 1.0
                p_q = tl.clamp(tl.math.exp2(s2 - lse2) * ds_dz * inv_scale_p, 0.0, 448.0)
                tl.store(out_ptr + cols, p_q.to(tl.float8e4nv), mask=mask, eviction_policy="evict_first")

    @triton.jit
    def _col_absmax_kernel(w_ptr, stride_row, out_i32_ptr, n_rows, n_cols, BR: tl.constexpr, BC: tl.constexpr):
        """Coalesced 1-pass column-wise absmax via non-negative IEEE-754 int32 atomic_max (~0.25 ms on [262k, 2816])."""
        pid_r = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        rr = pid_r * BR + tl.arange(0, BR)
        rc = pid_c * BC + tl.arange(0, BC)
        mask = (rr[:, None] < n_rows) & (rc[None, :] < n_cols)
        vals = tl.load(
            w_ptr + rr[:, None] * tl.full((), stride_row, dtype=tl.int64) + rc[None, :],
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        cmax = tl.max(tl.abs(vals), axis=0)
        tl.atomic_max(out_i32_ptr + rc, cmax.to(tl.int32, bitcast=True), mask=rc < n_cols)

    @triton.jit
    def _quant_w_col_transpose_kernel(
        w_ptr, stride_row, inv_scale_ptr, out_t_ptr, n_rows, n_cols, BR: tl.constexpr, BC: tl.constexpr
    ):
        """Fused per-column FP8 quantization + transpose ``W [V, H] -> W_t_fp8 [H, V]`` (~0.40 ms on [262k, 2816])."""
        pid_r = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        rr = pid_r * BR + tl.arange(0, BR)
        rc = pid_c * BC + tl.arange(0, BC)
        mask = (rr[:, None] < n_rows) & (rc[None, :] < n_cols)
        inv_sc = tl.load(inv_scale_ptr + rc, mask=rc < n_cols, other=1.0).to(tl.float32)
        vals = tl.load(
            w_ptr + rr[:, None] * tl.full((), stride_row, dtype=tl.int64) + rc[None, :],
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        q = tl.clamp(vals * inv_sc[None, :], -448.0, 448.0).to(tl.float8e4nv)
        tl.store(
            out_t_ptr + rc[:, None] * tl.full((), n_rows, dtype=tl.int64) + rr[None, :],
            tl.trans(q),
            mask=tl.trans(mask),
            eviction_policy="evict_first",
        )

    @triton.jit
    def _transpose_fp8_kernel(src_ptr, dst_ptr, n_rows, n_cols, BM: tl.constexpr, BN: tl.constexpr):
        """Tiled shared-memory FP8 transpose ``[M, V] -> [V, M]`` (6.19 TB/s on B200)."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        mask = (rm[:, None] < n_rows) & (rn[None, :] < n_cols)
        tile = tl.load(
            src_ptr + rm[:, None] * tl.full((), n_cols, dtype=tl.int64) + rn[None, :],
            mask=mask,
            eviction_policy="evict_first",
        )
        tl.store(
            dst_ptr + rn[:, None] * tl.full((), n_rows, dtype=tl.int64) + rm[None, :],
            tl.trans(tile),
            mask=tl.trans(mask),
            eviction_policy="evict_first",
        )

    @triton.jit
    def _sub_onehot_dx_kernel(
        dx_ptr,
        stride_dx_row,
        w_ptr,
        stride_w_row,
        targets_ptr,
        scale_p_ptr,
        scale_w_ptr,
        ds_dz_y_ptr,
        hidden,
        ignore_index,
        BLOCK_H: tl.constexpr,
    ):
        """In-place factored-scale unscaling + exact BF16 1-hot subtraction:
        ``dx[i, h] = dx[i, h] * (scale_p[i] * scale_w[h]) - ds_dz_y[i] * weight[targets[i], h]`` (~0.025 ms)."""
        row = tl.program_id(0).to(tl.int64)
        y = tl.load(targets_ptr + row).to(tl.int64)
        if y == ignore_index:
            return
        sc_p = tl.load(scale_p_ptr + row).to(tl.float32)
        coeff = tl.load(ds_dz_y_ptr + row).to(tl.float32)
        dx_base = dx_ptr + row * tl.full((), stride_dx_row, dtype=tl.int64)
        w_base = w_ptr + y * tl.full((), stride_w_row, dtype=tl.int64)
        for h_start in range(0, hidden, BLOCK_H):
            cols = h_start + tl.arange(0, BLOCK_H)
            m = cols < hidden
            sc_w = tl.load(scale_w_ptr + cols, mask=m, other=0.0).to(tl.float32)
            d_val = tl.load(dx_base + cols, mask=m).to(tl.float32) * (sc_p * sc_w)
            w_val = tl.load(w_base + cols, mask=m).to(tl.float32)
            tl.store(dx_base + cols, tl.fma(-coeff, w_val, d_val).to(dx_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _scale_rows_and_absmax_kernel(
        x_ptr,
        stride_x_row,
        row_scale_ptr,
        scalar_ptr,
        out_fp32_ptr,
        max_i32_ptr,
        n_valid_rows,
        hidden,
        BLOCK_H: tl.constexpr,
    ):
        """Compute ``out_fp32[i] = (scalar * row_scale[i]) * x[i]`` (zero on pad rows >= n_valid_rows) + absmax."""
        row = tl.program_id(0).to(tl.int64)
        o_base = out_fp32_ptr + row * tl.full((), hidden, dtype=tl.int64)
        if row >= n_valid_rows:
            zero = tl.zeros((BLOCK_H,), dtype=tl.float32)
            for h_start in range(0, hidden, BLOCK_H):
                cols = h_start + tl.arange(0, BLOCK_H)
                tl.store(o_base + cols, zero, mask=cols < hidden)
            return
        sc = tl.load(scalar_ptr).to(tl.float32) * tl.load(row_scale_ptr + row).to(tl.float32)
        x_base = x_ptr + row * tl.full((), stride_x_row, dtype=tl.int64)
        rmax = tl.full((), 0.0, dtype=tl.float32)
        for h_start in range(0, hidden, BLOCK_H):
            cols = h_start + tl.arange(0, BLOCK_H)
            m = cols < hidden
            v = tl.load(x_base + cols, mask=m, other=0.0).to(tl.float32) * sc
            tl.store(o_base + cols, v, mask=m)
            rmax = tl.maximum(rmax, tl.max(tl.abs(v), axis=0))
        tl.atomic_max(max_i32_ptr, rmax.to(tl.int32, bitcast=True))

    @triton.jit
    def _quant_fp32_tensor_transpose_kernel(
        src_ptr, max_i32_ptr, out_t_ptr, n_rows, n_cols, BM: tl.constexpr, BN: tl.constexpr
    ):
        """Quantize ``src_fp32 [M, H]`` with scalar absmax and write col-major FP8 ``out_t [H, M]``."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        mask = (rm[:, None] < n_rows) & (rn[None, :] < n_cols)
        amax = tl.maximum(tl.load(max_i32_ptr).to(tl.float32, bitcast=True), 1e-30)
        inv_sc = 448.0 / amax
        vals = tl.load(src_ptr + rm[:, None] * tl.full((), n_cols, dtype=tl.int64) + rn[None, :], mask=mask, other=0.0)
        q = tl.clamp(vals * inv_sc, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(
            out_t_ptr + rn[:, None] * tl.full((), n_rows, dtype=tl.int64) + rm[None, :],
            tl.trans(q),
            mask=tl.trans(mask),
        )

    @triton.jit
    def _scale_rows_neg_bf16_kernel(
        x_ptr,
        stride_x_row,
        row_scale_ptr,
        scalar_ptr,
        out_ptr,
        stride_out_row,
        hidden,
        BLOCK_H: tl.constexpr,
    ):
        """Compute ``out[i] = -(scalar * row_scale[i]) * x[i]`` in BF16 for exact 1-hot ``dW`` scatter."""
        row = tl.program_id(0).to(tl.int64)
        sc = -(tl.load(scalar_ptr).to(tl.float32) * tl.load(row_scale_ptr + row).to(tl.float32))
        x_base = x_ptr + row * tl.full((), stride_x_row, dtype=tl.int64)
        o_base = out_ptr + row * tl.full((), stride_out_row, dtype=tl.int64)
        for h_start in range(0, hidden, BLOCK_H):
            cols = h_start + tl.arange(0, BLOCK_H)
            m = cols < hidden
            v = tl.load(x_base + cols, mask=m).to(tl.float32) * sc
            tl.store(o_base + cols, v.to(out_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _compact_gather_kernel(
        x_ptr,
        stride_x_row,
        t_ptr,
        mask_ptr,
        pos_1based_ptr,
        out_x_ptr,
        stride_out_row,
        out_t_ptr,
        n_rows,
        n_valid,
        n_aligned,
        hidden,
        ignore_index,
        BLOCK_H: tl.constexpr,
    ):
        """Fused compaction gather + optional alignment tail zero-pad in one launch (takes 1-based cumsum ``pos``)."""
        row = tl.program_id(0).to(tl.int64)
        if row < n_rows:
            if tl.load(mask_ptr + row).to(tl.int32) == 0:
                return
            dst = tl.load(pos_1based_ptr + row).to(tl.int64) - 1
            tl.store(out_t_ptr + dst, tl.load(t_ptr + row))
            src_base = x_ptr + row * tl.full((), stride_x_row, dtype=tl.int64)
            dst_base = out_x_ptr + dst * tl.full((), stride_out_row, dtype=tl.int64)
            for h_start in range(0, hidden, BLOCK_H):
                cols = h_start + tl.arange(0, BLOCK_H)
                m = cols < hidden
                tl.store(dst_base + cols, tl.load(src_base + cols, mask=m), mask=m)
        else:
            pad_dst = n_valid + (row - n_rows)
            if pad_dst < n_aligned:
                tl.store(out_t_ptr + pad_dst, ignore_index)
                dst_base = out_x_ptr + pad_dst * tl.full((), stride_out_row, dtype=tl.int64)
                zero = tl.zeros((BLOCK_H,), dtype=out_x_ptr.dtype.element_ty)
                for h_start in range(0, hidden, BLOCK_H):
                    cols = h_start + tl.arange(0, BLOCK_H)
                    tl.store(dst_base + cols, zero, mask=cols < hidden)

    @triton.jit
    def _scatter_uncompact_kernel(
        mask_ptr,
        pos_1based_ptr,
        loss_in_ptr,
        loss_out_ptr,
        pred_in_ptr,
        pred_out_ptr,
        dx_in_ptr,
        stride_dx_in,
        dx_out_ptr,
        stride_dx_out,
        hidden,
        HAS_PRED: tl.constexpr,
        HAS_DX: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        """Fused scatter of compacted (loss, pred, dx) back to full [N] layout with ignored rows zeroed/-1."""
        row = tl.program_id(0).to(tl.int64)
        if tl.load(mask_ptr + row).to(tl.int32) != 0:
            src = tl.load(pos_1based_ptr + row).to(tl.int64) - 1
            tl.store(loss_out_ptr + row, tl.load(loss_in_ptr + src))
            if HAS_PRED:
                tl.store(pred_out_ptr + row, tl.load(pred_in_ptr + src))
            if HAS_DX:
                src_base = dx_in_ptr + src * tl.full((), stride_dx_in, dtype=tl.int64)
                dst_base = dx_out_ptr + row * tl.full((), stride_dx_out, dtype=tl.int64)
                for h_start in range(0, hidden, BLOCK_H):
                    cols = h_start + tl.arange(0, BLOCK_H)
                    m = cols < hidden
                    tl.store(dst_base + cols, tl.load(src_base + cols, mask=m), mask=m)
        else:
            tl.store(loss_out_ptr + row, 0.0)
            if HAS_PRED:
                tl.store(pred_out_ptr + row, -1)
            if HAS_DX:
                dst_base = dx_out_ptr + row * tl.full((), stride_dx_out, dtype=tl.int64)
                zero = tl.zeros((BLOCK_H,), dtype=dx_out_ptr.dtype.element_ty)
                for h_start in range(0, hidden, BLOCK_H):
                    cols = h_start + tl.arange(0, BLOCK_H)
                    tl.store(dst_base + cols, zero, mask=cols < hidden)

    @triton.jit
    def _scale_bf16_kernel(x_ptr, scale_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
        """Fused fp32-scaled cast ``out = (x.float() * scale).to(x.dtype)`` with zero fp32 temporary buffer."""
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        scale = tl.load(scale_ptr).to(tl.float32)
        val = tl.load(x_ptr + offs, mask=mask).to(tl.float32) * scale
        tl.store(out_ptr + offs, val.to(out_ptr.dtype.element_ty), mask=mask)


def _scale_in_fp32(x: Tensor, scale_fp32: Tensor) -> Tensor:
    """Compute ``(x.float() * scale_fp32).to(x.dtype)`` in one Triton pass on CUDA (zero fp32 temp allocation)."""
    if _HAS_TRITON and x.is_cuda and x.is_contiguous():
        out = torch.empty_like(x)
        n = x.numel()
        if n > 0:
            block = 2048
            _scale_bf16_kernel[(triton.cdiv(n, block),)](x, scale_fp32, out, n, BLOCK=block, num_warps=8)
        return out
    return (x.float() * scale_fp32).to(x.dtype)


def inplace_softcap_cross_entropy(
    logits: Tensor,
    targets: Tensor,
    *,
    loss_out: Tensor,
    predicted_out: Tensor | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    softcap: float | None = None,
    compute_grad: bool = True,
) -> None:
    """In-place softcapped cross-entropy over ``logits [M, V]``: writes per-row fp32 loss into ``loss_out [M]``,
    optional argmax into ``predicted_out [M]``, and (when ``compute_grad``) overwrites ``logits`` with ``dL/dlogits``."""
    if not _HAS_TRITON:
        raise RuntimeError("inplace_softcap_cross_entropy requires triton on a CUDA device")
    if logits.dim() != 2 or not logits.is_cuda or logits.stride(-1) != 1:
        raise ValueError(
            f"logits must be a 2D row-contiguous CUDA tensor, got shape={tuple(logits.shape)} "
            f"device={logits.device} strides={logits.stride()}"
        )
    n_rows, n_cols = logits.shape
    if n_rows == 0:
        return
    if targets.shape != (n_rows,) or targets.device != logits.device:
        raise ValueError(f"targets must have shape ({n_rows},) on {logits.device}, got {tuple(targets.shape)}")
    if loss_out.shape != (n_rows,) or loss_out.dtype != torch.float32 or loss_out.device != logits.device:
        raise ValueError(f"loss_out must be fp32 ({n_rows},) on {logits.device}")
    if softcap is not None and softcap <= 0:
        raise ValueError(f"softcap must be positive when set, got {softcap}")

    block_v, num_warps = _ce_launch_config(n_cols)
    has_softcap = softcap is not None
    cap_val = float(softcap) if has_softcap else 1.0
    inv_cap = 1.0 / cap_val if has_softcap else 1.0
    return_predicted = predicted_out is not None
    pred_ptr = predicted_out if return_predicted else targets

    _inplace_softcap_ce_kernel[(n_rows,)](
        logits,
        logits.stride(0),
        targets,
        loss_out,
        pred_ptr,
        n_cols,
        ignore_index,
        cap_val,
        inv_cap,
        HAS_SOFTCAP=has_softcap,
        COMPUTE_GRAD=compute_grad,
        RETURN_PREDICTED=return_predicted,
        EVEN_V=(n_cols % block_v == 0),
        BLOCK_V=block_v,
        STAGES=_CE_NUM_STAGES,
        num_warps=num_warps,
    )


def _quantize_weight_colwise_fp8(weight: Tensor) -> tuple[Tensor, Tensor]:
    """Quantize ``weight [V, H]`` per column into col-major ``W_cm_fp8 [V, H]`` + ``scale_w [H]`` (~0.65 ms)."""
    vocab, hidden = weight.shape
    device = weight.device
    max_i32 = torch.zeros((hidden,), device=device, dtype=torch.int32)
    _col_absmax_kernel[(triton.cdiv(vocab, 256), triton.cdiv(hidden, 64))](
        weight, weight.stride(0), max_i32, vocab, hidden, BR=256, BC=64, num_warps=8
    )
    col_max = max_i32.view(torch.float32).clamp(min=1e-12)
    scale_w = col_max * (1.0 / 448.0)
    inv_scale_w = 448.0 / col_max

    w_t_fp8 = torch.empty((hidden, vocab), device=device, dtype=torch.float8_e4m3fn)
    _quant_w_col_transpose_kernel[(triton.cdiv(vocab, 128), triton.cdiv(hidden, 64))](
        weight, weight.stride(0), inv_scale_w, w_t_fp8, vocab, hidden, BR=128, BC=64, num_warps=8
    )
    return w_t_fp8.T, scale_w


def _fp8_dw_finalize(
    p_fp8: Tensor,
    x_chunk: Tensor,
    targets_chunk: Tensor,
    scale_p: Tensor,
    ds_dz_y: Tensor,
    dloss: Tensor,
    weight_dtype: torch.dtype,
    *,
    ignore_index: int,
) -> Tensor:
    """Compute exact-1-hot absorbed-scale tensorwise FP8 ``dW = P.T @ (dloss * x) - scatter(dloss * ds_dz_y * x)``."""
    m_fp8, vocab = p_fp8.shape
    n_rows, hidden = x_chunk.shape
    device = p_fp8.device
    dloss_fp32 = dloss.float()

    # 1. Tiled 128x128 shared-memory FP8 transpose: [m_fp8, V] -> [V, m_fp8] (6.19 TB/s on B200).
    p_t_fp8 = torch.empty((vocab, m_fp8), device=device, dtype=torch.float8_e4m3fn)
    _transpose_fp8_kernel[(triton.cdiv(m_fp8, 128), triton.cdiv(vocab, 128))](
        p_fp8, p_t_fp8, m_fp8, vocab, BM=128, BN=128, num_warps=8
    )

    # 2. Absorb (dloss * scale_p[i]) into x[i] (zero-padded to m_fp8) and quantize tensorwise to col-major FP8.
    x_tilde_fp32 = torch.empty((m_fp8, hidden), device=device, dtype=torch.float32)
    max_i32 = torch.zeros((), device=device, dtype=torch.int32)
    block_h = min(1024, triton.next_power_of_2(max(hidden, 16)))
    _scale_rows_and_absmax_kernel[(m_fp8,)](
        x_chunk,
        x_chunk.stride(0),
        scale_p,
        dloss_fp32,
        x_tilde_fp32,
        max_i32,
        n_rows,
        hidden,
        BLOCK_H=block_h,
        num_warps=8 if block_h >= 512 else 4,
    )
    xt_t_fp8 = torch.empty((hidden, m_fp8), device=device, dtype=torch.float8_e4m3fn)
    _quant_fp32_tensor_transpose_kernel[(triton.cdiv(m_fp8, 64), triton.cdiv(hidden, 64))](
        x_tilde_fp32, max_i32, xt_t_fp8, m_fp8, hidden, BM=64, BN=64, num_warps=4
    )
    scale_xt = max_i32.view(torch.float32).clamp(min=1e-30) * (1.0 / 448.0)
    scale_one = torch.ones((), device=device, dtype=torch.float32)

    # 3. 128-aligned tensorwise FP8 dW GEMM (4,390 TFLOPS on B200!) + in-place exact BF16 1-hot subtraction.
    dw = torch._scaled_mm(
        p_t_fp8,
        xt_t_fp8.T,
        scale_a=scale_one,
        scale_b=scale_xt,
        out_dtype=weight_dtype,
        use_fast_accum=True,
    )
    neg_x_1hot = torch.empty_like(x_chunk)
    _scale_rows_neg_bf16_kernel[(n_rows,)](
        x_chunk,
        x_chunk.stride(0),
        ds_dz_y,
        dloss_fp32,
        neg_x_1hot,
        neg_x_1hot.stride(0),
        hidden,
        BLOCK_H=block_h,
        num_warps=8 if block_h >= 512 else 4,
    )
    safe_targets = torch.where(targets_chunk == ignore_index, 0, targets_chunk)
    dw.index_add_(0, safe_targets, neg_x_1hot if neg_x_1hot.dtype == dw.dtype else neg_x_1hot.to(dw.dtype))
    return dw


@functools.lru_cache(maxsize=1)
def _quack_dw_ops() -> tuple[object, object, object] | None:
    """Return ``(gemm, gemm_add, gemm_add_inplace)`` from ``quack.gemm_interface`` when installed, else ``None``."""
    try:
        from quack.gemm_interface import gemm, gemm_add, gemm_add_inplace  # noqa: PLC0415 - optional SM100 dep
    except ImportError:
        return None
    return gemm, gemm_add, gemm_add_inplace


def _can_use_quack_dw(
    chunk_len: int,
    hidden: int,
    vocab: int,
    dtype: torch.dtype,
    device: torch.device,
    *,
    use_quack: bool | None = None,
) -> bool:
    """Whether ``quack``'s TMA-aligned GEMMs can compute/accumulate ``dW = dlogits.T @ x`` for this chunk."""
    if use_quack is False:
        return False
    if device.type != "cuda" or dtype not in (torch.bfloat16, torch.float16):
        return False
    if chunk_len == 0 or chunk_len % _QUACK_ALIGN != 0 or hidden % _QUACK_ALIGN != 0 or vocab % _QUACK_ALIGN != 0:
        return False
    return _quack_dw_ops() is not None


def _dx_gemm(dlogits_chunk: Tensor, weight: Tensor, out: Tensor) -> None:
    """Compute ``out = dlogits_chunk @ weight``, avoiding cuBLASLt's SM100 ``M≈4096`` 2.38-wave cliff."""
    m, vocab = dlogits_chunk.shape
    if dlogits_chunk.is_cuda and vocab >= _DX_WAVE_CLIFF_MIN_V and _DX_WAVE_CLIFF_MIN_M <= m <= _DX_WAVE_CLIFF_MAX_M:
        for s in range(0, m, _DX_WAVE_CLIFF_SLAB):
            e = min(s + _DX_WAVE_CLIFF_SLAB, m)
            torch.mm(dlogits_chunk[s:e], weight, out=out[s:e])
        return
    torch.mm(dlogits_chunk, weight, out=out)


def _dw_gemm_store(
    dlogits_chunk: Tensor,
    x_chunk: Tensor,
    dw_fp32: Tensor,
    *,
    use_quack: bool | None,
    tuned: bool,
) -> None:
    """First-chunk write ``dw_fp32 = dlogits_chunk.T @ x_chunk`` without reading zeros from ``dw_fp32``."""
    chunk_len, vocab = dlogits_chunk.shape
    hidden = x_chunk.shape[1]
    if _can_use_quack_dw(chunk_len, hidden, vocab, x_chunk.dtype, x_chunk.device, use_quack=use_quack):
        quack_gemm, _, _ = _quack_dw_ops()
        quack_gemm(dlogits_chunk.T, x_chunk, out=dw_fp32, tuned=tuned)
    else:
        dw_fp32.copy_(torch.mm(dlogits_chunk.T, x_chunk))


def _dw_gemm_add_inplace(
    dlogits_chunk: Tensor,
    x_chunk: Tensor,
    dw_fp32: Tensor,
    *,
    use_quack: bool | None,
    tuned: bool,
) -> None:
    """Middle-chunk accumulate ``dw_fp32 += dlogits_chunk.T @ x_chunk`` in fp32."""
    chunk_len, vocab = dlogits_chunk.shape
    hidden = x_chunk.shape[1]
    if _can_use_quack_dw(chunk_len, hidden, vocab, x_chunk.dtype, x_chunk.device, use_quack=use_quack):
        _, _, quack_gemm_add_inplace = _quack_dw_ops()
        quack_gemm_add_inplace(dlogits_chunk.T, x_chunk, dw_fp32, tuned=tuned)
    else:
        dw_fp32.add_(torch.mm(dlogits_chunk.T, x_chunk))


def _dw_gemm_finalize(
    last_dlogits_chunk: Tensor,
    last_x_chunk: Tensor,
    dw_fp32: Tensor | None,
    dloss: Tensor,
    weight_dtype: torch.dtype,
    *,
    use_quack: bool | None,
    tuned: bool,
) -> Tensor:
    """Finish deferred last-chunk ``dW`` with upstream ``dloss`` scaling and single downcast to ``weight_dtype``."""
    chunk_len, vocab = last_dlogits_chunk.shape
    hidden = last_x_chunk.shape[1]
    can_quack = _can_use_quack_dw(
        chunk_len, hidden, vocab, last_x_chunk.dtype, last_x_chunk.device, use_quack=use_quack
    )
    dloss_fp32 = dloss.float()

    if dw_fp32 is None:
        if last_x_chunk.dtype == torch.bfloat16 and weight_dtype == torch.bfloat16 and not (use_quack and tuned):
            scaled_x = _scale_in_fp32(last_x_chunk, dloss_fp32)
            return torch.mm(last_dlogits_chunk.T, scaled_x)
        if can_quack:
            quack_gemm, _, _ = _quack_dw_ops()
            return quack_gemm(
                last_dlogits_chunk.T,
                last_x_chunk,
                out_dtype=weight_dtype,
                alpha=dloss_fp32,
                tuned=tuned,
            )
        if last_x_chunk.dtype == torch.bfloat16:
            scaled_x = _scale_in_fp32(last_x_chunk, dloss_fp32)
            out = torch.mm(last_dlogits_chunk.T, scaled_x)
            return out if out.dtype == weight_dtype else out.to(weight_dtype)
        return (torch.mm(last_dlogits_chunk.T, last_x_chunk).float() * dloss_fp32).to(weight_dtype)

    if can_quack:
        _, quack_gemm_add, quack_gemm_add_inplace = _quack_dw_ops()
        if weight_dtype == dw_fp32.dtype:
            quack_gemm_add_inplace(
                last_dlogits_chunk.T,
                last_x_chunk,
                dw_fp32,
                alpha=dloss_fp32,
                beta=dloss_fp32,
                tuned=tuned,
            )
            return dw_fp32
        return quack_gemm_add(
            last_dlogits_chunk.T,
            last_x_chunk,
            dw_fp32,
            alpha=dloss_fp32,
            beta=dloss_fp32,
            out_dtype=weight_dtype,
            tuned=tuned,
        )

    dw_fp32.add_(torch.mm(last_dlogits_chunk.T, last_x_chunk))
    dw_fp32.mul_(dloss_fp32)
    return dw_fp32 if dw_fp32.dtype == weight_dtype else dw_fp32.to(weight_dtype)


def _compute_rebalance_splits(counts: list[int]) -> tuple[list[list[int]], list[int]]:
    """Deterministic greedy plan mapping ``counts[src]`` supervised rows to balanced ``target_counts[dst]``.

    Returns ``(matrix, target_counts)`` where ``matrix[src][dst]`` is the number of rows rank ``src`` sends to rank
    ``dst``. Each rank keeps as many of its own rows as possible; only surplus rows move over NVLink.
    """
    world = len(counts)
    total = sum(counts)
    base, rem = divmod(total, world)
    targets = [base + (1 if r < rem else 0) for r in range(world)]
    matrix = [[0] * world for _ in range(world)]

    deficits: list[int] = []
    surpluses: list[int] = []
    for r in range(world):
        keep = min(counts[r], targets[r])
        matrix[r][r] = keep
        surpluses.append(counts[r] - keep)
        deficits.append(targets[r] - keep)

    src = 0
    dst = 0
    while src < world and dst < world:
        if surpluses[src] == 0:
            src += 1
            continue
        if deficits[dst] == 0:
            dst += 1
            continue
        move = min(surpluses[src], deficits[dst])
        matrix[src][dst] += move
        surpluses[src] -= move
        deficits[dst] -= move
    return matrix, targets


def _pad_rows_to_align(
    x: Tensor, targets: Tensor, ignore_index: int, align: int = _QUACK_ALIGN
) -> tuple[Tensor, Tensor, int]:
    """Pad ``x [M, H]`` and ``targets [M]`` with at most ``align - 1`` zero-gradient rows for TMA/GEMM alignment."""
    m = x.shape[0]
    pad = (-m) % align
    if pad == 0:
        return x, targets, 0
    x_pad = torch.empty((m + pad, x.shape[1]), device=x.device, dtype=x.dtype)
    x_pad[:m].copy_(x)
    x_pad[m:].zero_()
    t_pad = torch.empty((m + pad,), device=targets.device, dtype=targets.dtype)
    t_pad[:m].copy_(targets)
    t_pad[m:].fill_(ignore_index)
    return x_pad, t_pad, pad


def _chunked_linear_ce_fwd(
    x: Tensor,
    weight: Tensor,
    targets: Tensor,
    *,
    chunk_size: int,
    ref_rows: int | None = None,
    ignore_index: int,
    softcap: float | None,
    need_dx: bool,
    need_dw: bool,
    return_predicted_tokens: bool,
    use_quack: bool | None,
    tuned: bool,
    fp8_bwd: bool | None = None,
    weight_dtype: torch.dtype | None = None,
) -> tuple[
    Tensor,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    tuple[Tensor, Tensor, Tensor, Tensor, Tensor] | None,
]:
    """Chunked forward pass reusing a single ``[eff_chunk, V]`` scratch buffer; uses exact-1-hot FP8 bwd when optimal."""
    n_rows, hidden = x.shape
    vocab = weight.shape[0]
    device = x.device
    eff_w_dtype = weight_dtype or weight.dtype
    num_chunks, eff_chunk = _plan_chunks(n_rows, chunk_size, ref_rows=ref_rows)
    compute_grad = need_dx or need_dw

    # Exact-1-hot + factored-scale tensorwise FP8 backward (pure BF16 fwd, five-nines dx/dw parity, ~4,390 TFLOPS).
    if compute_grad and _supports_fp8_bwd(
        n_rows, hidden, vocab, x.dtype, eff_w_dtype, device, num_chunks=num_chunks, fp8_bwd=fp8_bwd
    ):
        # Decoupled FP8 alignment: keep BF16 fwd + CE at n_rows (zero extra FLOPs), pad only P_fp8 to 128-row
        # multiple (16-row for small test shapes) so cuBLASLt's 128x256_128x6 SM100 FP8 kernel never falls off TMA.
        fp8_align = _FP8_K_ALIGN if n_rows >= _FP8_K_ALIGN else _FP8_ALIGN
        m_fp8 = ((n_rows + fp8_align - 1) // fp8_align) * fp8_align

        loss_rows = torch.empty(n_rows, device=device, dtype=torch.float32)
        predicted = torch.empty(n_rows, device=device, dtype=torch.int64) if return_predicted_tokens else None
        logits_buf = torch.empty((n_rows, vocab), device=device, dtype=x.dtype)
        torch.mm(x, weight.mT, out=logits_buf)

        p_fp8 = torch.empty((m_fp8, vocab), device=device, dtype=torch.float8_e4m3fn)
        if m_fp8 > n_rows:
            p_fp8[n_rows:].zero_()
        scale_p = torch.empty((n_rows,), device=device, dtype=torch.float32)
        ds_dz_y = torch.empty((n_rows,), device=device, dtype=torch.float32)

        block_v, num_warps = _ce_launch_config(vocab)
        has_softcap = softcap is not None
        cap_val = float(softcap) if has_softcap else 1.0
        inv_cap = 1.0 / cap_val if has_softcap else 1.0
        _ce_emit_fp8_kernel[(n_rows,)](
            logits_buf,
            logits_buf.stride(0),
            p_fp8,
            p_fp8.stride(0),
            targets,
            loss_rows,
            predicted if predicted is not None else targets,
            scale_p,
            ds_dz_y,
            vocab,
            ignore_index,
            cap_val,
            inv_cap,
            HAS_SOFTCAP=has_softcap,
            RETURN_PREDICTED=predicted is not None,
            EVEN_V=(vocab % block_v == 0),
            BLOCK_V=block_v,
            STAGES=_CE_NUM_STAGES,
            num_warps=num_warps,
        )
        # Release the 2x larger BF16 logits buffer immediately before dx GEMM and backward storage.
        del logits_buf

        dx: Tensor | None = None
        if need_dx:
            w_cm_fp8, scale_w = _quantize_weight_colwise_fp8(weight)
            scale_one = torch.ones((), device=device, dtype=torch.float32)
            # Factor scale_p[i] and scale_w[h] outside the V-contraction -> unlocks tensorwise SM100 FP8 (~4,390T)!
            dx_full = torch._scaled_mm(
                p_fp8,
                w_cm_fp8,
                scale_a=scale_one,
                scale_b=scale_one,
                out_dtype=x.dtype,
                use_fast_accum=True,
            )
            del w_cm_fp8
            dx = dx_full[:n_rows] if m_fp8 > n_rows else dx_full
            block_h = min(1024, triton.next_power_of_2(max(hidden, 16)))
            _sub_onehot_dx_kernel[(n_rows,)](
                dx,
                dx.stride(0),
                weight,
                weight.stride(0),
                targets,
                scale_p,
                scale_w,
                ds_dz_y,
                hidden,
                ignore_index,
                BLOCK_H=block_h,
                num_warps=8 if block_h >= 512 else 4,
            )

        fp8_dw_state = (p_fp8, x, targets, scale_p, ds_dz_y) if need_dw else None
        return loss_rows, predicted, dx, None, None, None, fp8_dw_state

    # Pure BF16/FP32 path (small M < 2048, multi-chunk 64k+ via quack fp32 dW, non-BF16, eval, or fp8_bwd=False).
    loss_rows = torch.empty(n_rows, device=device, dtype=torch.float32)
    predicted = torch.empty(n_rows, device=device, dtype=torch.int64) if return_predicted_tokens else None
    logits_buf = torch.empty((min(eff_chunk, n_rows), vocab), device=device, dtype=x.dtype)
    dx = torch.empty_like(x) if need_dx else None
    dw_fp32 = torch.empty((vocab, hidden), device=device, dtype=torch.float32) if need_dw and num_chunks > 1 else None

    last_dlogits_chunk: Tensor | None = None
    last_x_chunk: Tensor | None = None

    for i in range(num_chunks):
        start = i * eff_chunk
        end = min(start + eff_chunk, n_rows)
        chunk_len = end - start
        if chunk_len <= 0:
            break
        x_chunk = x[start:end]
        target_chunk = targets[start:end]
        logits_chunk = logits_buf[:chunk_len]

        torch.mm(x_chunk, weight.mT, out=logits_chunk)
        inplace_softcap_cross_entropy(
            logits_chunk,
            target_chunk,
            loss_out=loss_rows[start:end],
            predicted_out=None if predicted is None else predicted[start:end],
            ignore_index=ignore_index,
            softcap=softcap,
            compute_grad=compute_grad,
        )

        if need_dx:
            assert dx is not None
            _dx_gemm(logits_chunk, weight, dx[start:end])

        if not need_dw:
            continue

        if i == num_chunks - 1 or end == n_rows:
            last_dlogits_chunk = logits_chunk
            last_x_chunk = x_chunk
        elif i == 0:
            assert dw_fp32 is not None
            _dw_gemm_store(logits_chunk, x_chunk, dw_fp32, use_quack=use_quack, tuned=tuned)
        else:
            assert dw_fp32 is not None
            _dw_gemm_add_inplace(logits_chunk, x_chunk, dw_fp32, use_quack=use_quack, tuned=tuned)

    return loss_rows, predicted, dx, dw_fp32, last_dlogits_chunk, last_x_chunk, None


def _run_compacted_and_balanced_fwd(
    x_2d: Tensor,
    w_2d: Tensor,
    targets_1d: Tensor,
    *,
    chunk_size: int,
    ignore_index: int,
    softcap: float | None,
    need_dx: bool,
    need_dw: bool,
    return_predicted_tokens: bool,
    compact_ignored: bool,
    dp_group: dist.ProcessGroup | None,
    use_quack: bool | None,
    tuned: bool,
    fp8_bwd: bool | None = None,
    weight_dtype: torch.dtype | None = None,
) -> tuple[
    Tensor,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    tuple[Tensor, Tensor, Tensor, Tensor, Tensor] | None,
]:
    """Optionally compact out ignored rows and rebalance supervised tokens across DP ranks before chunked linear CE."""
    n_rows, hidden = x_2d.shape
    vocab = w_2d.shape[0]
    device = x_2d.device
    use_triton_gather = _HAS_TRITON and x_2d.is_cuda
    # Keep BF16 fwd/CE at 8-element TMA alignment (FP8 backward pads only P_fp8 to 128-row multiples internally).
    row_align = _QUACK_ALIGN

    valid_mask: Tensor | None = None
    pos_1based: Tensor | None = None
    valid_idx_cpu: Tensor | None = None
    n_valid = n_rows
    if compact_ignored:
        valid_mask = targets_1d != ignore_index
        if use_triton_gather:
            pos_1based = valid_mask.cumsum(0, dtype=torch.int32)
            n_valid_t = pos_1based[-1:].to(torch.int64)
        else:
            valid_idx_cpu = valid_mask.nonzero(as_tuple=False).squeeze(-1)
            n_valid = int(valid_idx_cpu.shape[0])
            n_valid_t = torch.tensor([n_valid], device=device, dtype=torch.int64)
    else:
        n_valid_t = torch.tensor([n_rows], device=device, dtype=torch.int64)

    # Single host sync for both local n_valid AND cross-rank DP counts.
    balanced = False
    send_splits: list[int] = []
    recv_splits: list[int] = []
    ref_aligned_rows: int | None = None
    use_dp = dp_group is not None and dist.is_initialized() and dist.get_world_size(dp_group) > 1

    if use_dp:
        assert dp_group is not None
        world = dist.get_world_size(dp_group)
        rank = dist.get_rank(dp_group)
        all_counts_t = torch.empty((world,), device=device, dtype=torch.int64)
        dist.all_gather_into_tensor(all_counts_t, n_valid_t, group=dp_group)
        counts = all_counts_t.tolist()
        n_valid = counts[rank]
        if max(counts) - min(counts) >= _MIN_BALANCE_SKEW and sum(counts) > 0:
            matrix, target_counts = _compute_rebalance_splits(counts)
            send_splits = matrix[rank]
            recv_splits = [matrix[src][rank] for src in range(world)]
            work_rows = target_counts[rank]
            max_target = max(target_counts)
            ref_aligned_rows = max_target + ((-max_target) % row_align)
            balanced = True
        else:
            work_rows = n_valid
            max_c = max(counts)
            ref_aligned_rows = max_c + ((-max_c) % row_align)
    else:
        if compact_ignored and use_triton_gather:
            n_valid = int(n_valid_t.item())
        work_rows = n_valid

    is_compacted = compact_ignored and n_valid < n_rows

    # Gather local supervised rows (and fuse alignment tail zero-pad when not rebalancing).
    pre_aligned = False
    pad = 0
    if not is_compacted:
        x_work = x_2d
        t_work = targets_1d
    elif n_valid == 0:
        x_work = torch.empty((0, hidden), device=device, dtype=x_2d.dtype)
        t_work = torch.empty((0,), device=device, dtype=targets_1d.dtype)
    elif use_triton_gather:
        assert valid_mask is not None and pos_1based is not None
        pad_local = 0 if balanced else ((-n_valid) % row_align)
        n_alloc = n_valid + pad_local
        x_work = torch.empty((n_alloc, hidden), device=device, dtype=x_2d.dtype)
        t_work = torch.empty((n_alloc,), device=device, dtype=targets_1d.dtype)
        block_h = min(1024, triton.next_power_of_2(max(hidden, 16)))
        _compact_gather_kernel[(n_rows + pad_local,)](
            x_2d,
            x_2d.stride(0),
            targets_1d,
            valid_mask,
            pos_1based,
            x_work,
            x_work.stride(0),
            t_work,
            n_rows,
            n_valid,
            n_alloc,
            hidden,
            ignore_index,
            BLOCK_H=block_h,
            num_warps=8 if block_h >= 512 else 4,
        )
        if not balanced:
            pad = pad_local
            pre_aligned = True
    else:
        assert valid_idx_cpu is not None
        x_work = x_2d.index_select(0, valid_idx_cpu)
        t_work = targets_1d.index_select(0, valid_idx_cpu)

    # Rebalance across DP ranks on the default stream.
    if balanced:
        assert dp_group is not None
        pad = (-work_rows) % row_align
        x_recv_pad = torch.empty((work_rows + pad, hidden), device=device, dtype=x_work.dtype)
        t_recv_pad = torch.empty((work_rows + pad,), device=device, dtype=t_work.dtype)
        dist.all_to_all_single(x_recv_pad[:work_rows], x_work, recv_splits, send_splits, group=dp_group)
        dist.all_to_all_single(t_recv_pad[:work_rows], t_work, recv_splits, send_splits, group=dp_group)
        if pad:
            x_recv_pad[work_rows:].zero_()
            t_recv_pad[work_rows:].fill_(ignore_index)
        x_work = x_recv_pad
        t_work = t_recv_pad
        pre_aligned = True

    if work_rows == 0:
        loss_rows_out = torch.zeros((n_rows,), device=device, dtype=torch.float32)
        pred_out = torch.full((n_rows,), -1, device=device, dtype=torch.int64) if return_predicted_tokens else None
        dx_out = torch.zeros_like(x_2d) if need_dx else None
        dw_zero = torch.zeros((vocab, hidden), device=device, dtype=torch.float32) if need_dw else None
        return loss_rows_out, pred_out, dx_out, dw_zero, None, None, None

    if pre_aligned:
        x_aligned, t_aligned = x_work, t_work
    else:
        x_aligned, t_aligned, pad = _pad_rows_to_align(x_work, t_work, ignore_index, align=row_align)

    loss_a, pred_a, dx_a, dw_fp32, last_dlogits, last_x, fp8_dw_state = _chunked_linear_ce_fwd(
        x_aligned,
        w_2d,
        t_aligned,
        chunk_size=chunk_size,
        ref_rows=ref_aligned_rows,
        ignore_index=ignore_index,
        softcap=softcap,
        need_dx=need_dx,
        need_dw=need_dw,
        return_predicted_tokens=return_predicted_tokens,
        use_quack=use_quack,
        tuned=tuned,
        fp8_bwd=fp8_bwd,
        weight_dtype=weight_dtype,
    )

    loss_work = loss_a[:work_rows] if pad else loss_a
    pred_work = (pred_a[:work_rows] if pad else pred_a) if pred_a is not None else None
    dx_work = (dx_a[:work_rows] if pad else dx_a) if dx_a is not None else None

    # Return borrowed outputs on default stream, packing (loss, pred) into one collective when both exist.
    if balanced:
        assert dp_group is not None
        if pred_work is not None:
            meta_send = torch.empty((work_rows, 2), device=device, dtype=torch.int64)
            meta_send[:, 0] = loss_work.view(torch.int32).to(torch.int64)
            meta_send[:, 1] = pred_work
            meta_recv = torch.empty((n_valid, 2), device=device, dtype=torch.int64)
            dist.all_to_all_single(meta_recv, meta_send, send_splits, recv_splits, group=dp_group)
            loss_work = meta_recv[:, 0].to(torch.int32).view(torch.float32)
            pred_work = meta_recv[:, 1].contiguous()
        else:
            loss_own = torch.empty((n_valid,), device=device, dtype=torch.float32)
            dist.all_to_all_single(loss_own, loss_work, send_splits, recv_splits, group=dp_group)
            loss_work = loss_own
        if dx_work is not None:
            dx_own = torch.empty((n_valid, hidden), device=device, dtype=dx_work.dtype)
            dist.all_to_all_single(dx_own, dx_work, send_splits, recv_splits, group=dp_group)
            dx_work = dx_own

    if not is_compacted:
        return loss_work, pred_work, dx_work, dw_fp32, last_dlogits, last_x, fp8_dw_state

    if n_valid == 0:
        loss_full = torch.zeros((n_rows,), device=device, dtype=torch.float32)
        pred_full = torch.full((n_rows,), -1, device=device, dtype=torch.int64) if pred_work is not None else None
        dx_full = torch.zeros_like(x_2d) if dx_work is not None else None
        return loss_full, pred_full, dx_full, dw_fp32, last_dlogits, last_x, fp8_dw_state

    if use_triton_gather:
        assert valid_mask is not None and pos_1based is not None
        loss_full = torch.empty((n_rows,), device=device, dtype=torch.float32)
        pred_full = torch.empty((n_rows,), device=device, dtype=torch.int64) if pred_work is not None else None
        dx_full = torch.empty_like(x_2d) if dx_work is not None else None
        block_h = min(1024, triton.next_power_of_2(max(hidden, 16)))
        _scatter_uncompact_kernel[(n_rows,)](
            valid_mask,
            pos_1based,
            loss_work,
            loss_full,
            pred_work if pred_work is not None else loss_work,
            pred_full if pred_full is not None else loss_full,
            dx_work if dx_work is not None else x_2d,
            dx_work.stride(0) if dx_work is not None else x_2d.stride(0),
            dx_full if dx_full is not None else x_2d,
            dx_full.stride(0) if dx_full is not None else x_2d.stride(0),
            hidden,
            HAS_PRED=pred_full is not None,
            HAS_DX=dx_full is not None,
            BLOCK_H=block_h,
            num_warps=8 if block_h >= 512 else 4,
        )
        return loss_full, pred_full, dx_full, dw_fp32, last_dlogits, last_x, fp8_dw_state

    assert valid_idx_cpu is not None
    loss_full = torch.zeros((n_rows,), device=device, dtype=torch.float32)
    loss_full.index_copy_(0, valid_idx_cpu, loss_work)

    pred_full = None
    if pred_work is not None:
        pred_full = torch.full((n_rows,), -1, device=device, dtype=torch.int64)
        pred_full.index_copy_(0, valid_idx_cpu, pred_work)

    dx_full = None
    if dx_work is not None:
        dx_full = torch.zeros_like(x_2d)
        dx_full.index_copy_(0, valid_idx_cpu, dx_work)

    return loss_full, pred_full, dx_full, dw_fp32, last_dlogits, last_x, fp8_dw_state


def _resolve_compute_dtype(x: Tensor, weight: Tensor) -> torch.dtype:
    if torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return torch.promote_types(x.dtype, weight.dtype)


class ChunkedLinearCrossEntropyFunction(torch.autograd.Function):
    """Autograd function for chunked linear projection + in-place softcapped CE with deferred last-chunk ``dW``."""

    @staticmethod
    @custom_fwd(device_type="cuda")
    def forward(
        ctx,
        x: Tensor,
        weight: Tensor,
        targets: Tensor,
        compute_dtype: torch.dtype,
        num_items_in_batch: Tensor | None = None,
        ignore_index: int = LABEL_IGNORE_INDEX,
        reduction: Literal["sum", "mean"] = "sum",
        softcap: float | None = None,
        return_predicted_tokens: bool = True,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        compact_ignored: bool = True,
        dp_group: dist.ProcessGroup | None = None,
        use_quack: bool | None = None,
        tuned: bool = False,
        fp8_bwd: bool | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        x_dtype = x.dtype
        weight_dtype = weight.dtype
        need_dx = x.requires_grad
        need_dw = weight.requires_grad

        batch_shape = x.shape[:-1]
        x_2d = x.reshape(-1, x.shape[-1])
        if x_2d.dtype != compute_dtype:
            x_2d = x_2d.to(compute_dtype)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()

        w_2d = weight
        if w_2d.dtype != compute_dtype:
            w_2d = w_2d.to(compute_dtype)
        if w_2d.stride(-1) != 1:
            w_2d = w_2d.contiguous()

        targets_1d = targets.reshape(-1)
        if not targets_1d.is_contiguous():
            targets_1d = targets_1d.contiguous()

        effective_dp_group = (
            dp_group if (reduction == "sum" or num_items_in_batch is not None or not need_dw) else None
        )
        loss_rows, predicted, dx, dw_fp32, last_dlogits_chunk, last_x_chunk, fp8_dw_state = (
            _run_compacted_and_balanced_fwd(
                x_2d,
                w_2d,
                targets_1d,
                chunk_size=chunk_size,
                ignore_index=ignore_index,
                softcap=softcap,
                need_dx=need_dx,
                need_dw=need_dw,
                return_predicted_tokens=return_predicted_tokens,
                compact_ignored=compact_ignored,
                dp_group=effective_dp_group,
                use_quack=use_quack,
                tuned=tuned,
                fp8_bwd=fp8_bwd,
                weight_dtype=weight_dtype,
            )
        )

        loss_sum = loss_rows.sum()
        if num_items_in_batch is not None:
            denom = num_items_in_batch.to(device=loss_sum.device, dtype=torch.float32).clamp(min=1.0)
            loss = loss_sum / denom
            loss_scale: Tensor | None = 1.0 / denom
        elif reduction == "sum":
            loss = loss_sum
            loss_scale = None
        else:
            denom = (targets_1d != ignore_index).sum().clamp(min=1).float()
            loss = loss_sum / denom
            loss_scale = 1.0 / denom

        if predicted is not None:
            ctx.mark_non_differentiable(predicted)

        if fp8_dw_state is not None:
            p_fp8, x_fp8_src, t_fp8_src, scale_p, ds_dz_y = fp8_dw_state
        else:
            p_fp8 = x_fp8_src = t_fp8_src = scale_p = ds_dz_y = None

        ctx.save_for_backward(
            dx,
            dw_fp32,
            last_dlogits_chunk,
            last_x_chunk,
            loss_scale,
            p_fp8,
            x_fp8_src,
            t_fp8_src,
            scale_p,
            ds_dz_y,
        )
        ctx.batch_shape = batch_shape
        ctx.x_dtype = x_dtype
        ctx.weight_dtype = weight_dtype
        ctx.ignore_index = ignore_index
        ctx.use_quack = use_quack
        ctx.tuned = tuned
        return loss, predicted

    @staticmethod
    @custom_bwd(device_type="cuda")
    def backward(ctx, dloss: Tensor, _dpredicted: Tensor | None):
        (
            dx,
            dw_fp32,
            last_dlogits_chunk,
            last_x_chunk,
            loss_scale,
            p_fp8,
            x_fp8_src,
            t_fp8_src,
            scale_p,
            ds_dz_y,
        ) = ctx.saved_tensors
        scale = dloss if loss_scale is None else dloss * loss_scale

        if dx is not None:
            dx.mul_(scale)
            dx = dx.reshape(*ctx.batch_shape, dx.shape[-1])
            if dx.dtype != ctx.x_dtype:
                dx = dx.to(ctx.x_dtype)

        dw: Tensor | None = None
        if p_fp8 is not None:
            assert x_fp8_src is not None and t_fp8_src is not None and scale_p is not None and ds_dz_y is not None
            dw = _fp8_dw_finalize(
                p_fp8,
                x_fp8_src,
                t_fp8_src,
                scale_p,
                ds_dz_y,
                scale,
                ctx.weight_dtype,
                ignore_index=ctx.ignore_index,
            )
        elif last_dlogits_chunk is not None:
            assert last_x_chunk is not None
            dw = _dw_gemm_finalize(
                last_dlogits_chunk,
                last_x_chunk,
                dw_fp32,
                scale,
                ctx.weight_dtype,
                use_quack=ctx.use_quack,
                tuned=ctx.tuned,
            )
        elif dw_fp32 is not None:
            dw = dw_fp32 if dw_fp32.dtype == ctx.weight_dtype else dw_fp32.to(ctx.weight_dtype)

        return dx, dw, None, None, None, None, None, None, None, None, None, None, None, None, None


def chunked_linear_cross_entropy(
    hidden: Tensor,
    weight: Tensor,
    targets: Tensor,
    *,
    num_items_in_batch: Tensor | int | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    reduction: Literal["sum", "mean"] = "sum",
    softcap: float | None = None,
    return_predicted_tokens: bool = True,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    compact_ignored: bool = True,
    dp_group: dist.ProcessGroup | None = None,
    use_quack: bool | None = None,
    tuned: bool = False,
    fp8_bwd: bool | None = None,
) -> tuple[Tensor, Tensor | None]:
    """Chunked ``lm_head`` projection + optional logit softcap + cross-entropy with deferred last-chunk ``dW``.

    Args:
        hidden: ``[..., H]`` hidden states on CUDA.
        weight: ``[V, H]`` output-embedding weight on CUDA (bias-free).
        targets: ``[...]`` integer target token IDs on CUDA (aligned with ``hidden.shape[:-1]``).
        num_items_in_batch: optional global supervised token count (matching ``ForCausalLMLoss``); when provided,
            divides the summed loss by ``num_items_in_batch`` and folds ``1 / num_items_in_batch`` into the deferred
            ``dW`` scaling with zero host syncs.
        ignore_index: target value ignored in loss, gradients, and predicted tokens (set to ``-1``).
        reduction: ``"sum"`` or ``"mean"`` (ignored when ``num_items_in_batch`` is set).
        softcap: optional positive softcap ``c`` applying ``c * tanh(logits / c)`` inside the Triton CE kernel.
        return_predicted_tokens: return flat ``[N]`` int64 argmax predictions (``-1`` on ignored rows) or ``None``.
        chunk_size: target rows per logits tile (default 16384; small <=6.25% tails are absorbed cleanly).
        compact_ignored: strip ``targets == ignore_index`` rows before the ``lm_head`` GEMM (exact under
            ``train_on_completions_only: true``, skipping prompt tokens completely).
        dp_group: optional DP process group whose ranks share identical ``weight`` and uniform upstream ``dloss``
            (e.g. FSDP2/DDP with ``average_tokens_across_devices: true``); when given, rebalances asymmetric
            supervised token counts across ranks via ``all_to_all_single``.
        use_quack: ``None`` auto-selects ``quack.gemm_interface`` on multi-chunk ``dW`` when installed and 8-aligned;
            ``False`` forces the cuBLASLt PyTorch fallback; ``True`` enables ``quack`` whenever aligned.
        tuned: passed through to ``quack`` GEMMs when active (default ``False`` to avoid multi-minute autotuning).
        fp8_bwd: ``None`` auto-enables exact-1-hot absorbed-scale FP8 backward on SM90+/SM100 single-chunk BF16 runs
            with ``M >= 1024`` (keeps ``fwd`` pure BF16 for identical loss/argmax and ``cos >= 0.99999`` gradients);
            ``False`` forces pure BF16 backward; ``True`` enables FP8 backward whenever shapes are 16-aligned.

    Returns:
        ``(loss, predicted_tokens)`` where ``loss`` is a scalar fp32 tensor and ``predicted_tokens`` is ``[N]`` int64
        or ``None``.
    """
    if reduction not in ("sum", "mean"):
        raise ValueError(f"Unsupported reduction {reduction!r}; expected 'sum' or 'mean'.")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")
    if softcap is not None and softcap <= 0:
        raise ValueError(f"softcap must be positive when set, got {softcap}.")
    if hidden.dim() < 2 or weight.dim() != 2 or hidden.shape[-1] != weight.shape[1]:
        raise ValueError(
            f"Incompatible shapes: hidden={tuple(hidden.shape)}, weight={tuple(weight.shape)} "
            f"(expected hidden[..., H] and weight[V, H])."
        )
    if targets.shape != hidden.shape[:-1]:
        raise ValueError(
            f"targets shape {tuple(targets.shape)} must match hidden batch shape {tuple(hidden.shape[:-1])}."
        )
    if not (hidden.is_cuda and weight.is_cuda and targets.is_cuda):
        raise ValueError("chunked_linear_cross_entropy requires CUDA tensors.")

    n_rows = targets.numel()
    if n_rows == 0:
        zero_loss = hidden.sum().float() * 0.0 + weight.sum().float() * 0.0
        empty_pred = torch.empty(0, device=hidden.device, dtype=torch.int64) if return_predicted_tokens else None
        return zero_loss, empty_pred

    num_items_t: Tensor | None = None
    if num_items_in_batch is not None:
        if isinstance(num_items_in_batch, Tensor):
            num_items_t = num_items_in_batch
        else:
            num_items_t = torch.tensor(float(num_items_in_batch), device=hidden.device, dtype=torch.float32)

    compute_dtype = _resolve_compute_dtype(hidden, weight)

    if not torch.is_grad_enabled() or not (hidden.requires_grad or weight.requires_grad):
        x_2d = hidden.reshape(-1, hidden.shape[-1])
        if x_2d.dtype != compute_dtype:
            x_2d = x_2d.to(compute_dtype)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        w_2d = weight.to(compute_dtype) if weight.dtype != compute_dtype else weight
        if w_2d.stride(-1) != 1:
            w_2d = w_2d.contiguous()
        targets_1d = targets.reshape(-1).contiguous()
        loss_rows, predicted, *_ = _run_compacted_and_balanced_fwd(
            x_2d,
            w_2d,
            targets_1d,
            chunk_size=chunk_size,
            ignore_index=ignore_index,
            softcap=softcap,
            need_dx=False,
            need_dw=False,
            return_predicted_tokens=return_predicted_tokens,
            compact_ignored=compact_ignored,
            dp_group=dp_group,
            use_quack=use_quack,
            tuned=tuned,
            fp8_bwd=False,
        )
        loss_sum = loss_rows.sum()
        if num_items_t is not None:
            return loss_sum / num_items_t.to(device=loss_sum.device, dtype=torch.float32).clamp(min=1.0), predicted
        if reduction == "sum":
            return loss_sum, predicted
        denom = (targets_1d != ignore_index).sum().clamp(min=1).float()
        return loss_sum / denom, predicted

    return ChunkedLinearCrossEntropyFunction.apply(
        hidden,
        weight,
        targets,
        compute_dtype,
        num_items_t,
        ignore_index,
        reduction,
        softcap,
        return_predicted_tokens,
        chunk_size,
        compact_ignored,
        dp_group,
        use_quack,
        tuned,
        fp8_bwd,
    )


def warm_chunked_linear_ce_kernels(
    vocab_size: int,
    hidden_size: int,
    *,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | None = None,
    softcap: float | None = 30.0,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    use_quack: bool | None = None,
    tuned: bool = False,
) -> None:
    """Rank-local pre-compilation of Triton CE, compact/scatter, FP8 bwd, and optional ``quack`` GEMMs before collectives."""
    if not torch.cuda.is_available():
        return
    dev = device or torch.device(f"cuda:{torch.cuda.current_device()}")
    weight = torch.zeros((vocab_size, hidden_size), device=dev, dtype=dtype, requires_grad=True)
    for n_rows, cs, compact, fp8_flag in (
        (16, min(chunk_size, 16), False, False),
        (32, 16, False, False),
        (24, 16, True, False),
        (32, 32, False, True),
    ):
        x = torch.zeros((n_rows, hidden_size), device=dev, dtype=dtype, requires_grad=True)
        targets = torch.zeros((n_rows,), device=dev, dtype=torch.long)
        if compact:
            targets[:8] = LABEL_IGNORE_INDEX
        loss, _ = chunked_linear_cross_entropy(
            x,
            weight,
            targets,
            num_items_in_batch=max(1, n_rows) if compact else None,
            reduction="sum",
            softcap=softcap,
            return_predicted_tokens=True,
            chunk_size=cs,
            compact_ignored=compact,
            use_quack=use_quack,
            tuned=tuned,
            fp8_bwd=fp8_flag,
        )
        loss.backward()
        weight.grad = None
    with torch.no_grad():
        x_eval = torch.zeros((16, hidden_size), device=dev, dtype=dtype)
        targets_eval = torch.zeros((16,), device=dev, dtype=torch.long)
        chunked_linear_cross_entropy(
            x_eval,
            weight,
            targets_eval,
            reduction="sum",
            softcap=softcap,
            return_predicted_tokens=False,
            chunk_size=16,
            compact_ignored=False,
            use_quack=use_quack,
            tuned=tuned,
        )
    del weight
    logger.info(
        f"Warmed chunked_linear_ce kernels (V={vocab_size}, H={hidden_size}, dtype={dtype}, softcap={softcap})"
    )
