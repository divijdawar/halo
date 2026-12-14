"""Memory-efficient SonicMoE expert FFN kernels: fused grouped GEMM, GLU activation and adjoint router-weight backward.

Avoids saving ``sorted_tokens``, ``act_out`` and ``expert_out`` between forward and backward by recomputing the
activation in registers inside the backward kernel and using ``<dY @ W2^T, h>`` for the routing-weight gradient.
"""

from __future__ import annotations

import functools

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import env_flag
from halo.hardware import supports_grouped_mm
from halo.kernels.fused_glu import (
    GELU_SQRT_2_OVER_PI,
    GELU_TANH_COEFF,
    GluCombine,
    clamped_glu_terms,
    gelu_tanh_terms,
    glu_forward_packed_into,
)
from halo.kernels.grouped_mm import GROUPED_MM_SMALL_TILE_DIM, materialize_valid_strides
from halo.kernels.jit_cache import silence_cute_dsl_deprecations
from halo.kernels.moe_permute import build_inv_map, gather_reduce_rows

_SUPPORTED_DTYPES = frozenset({torch.bfloat16, torch.float16})
_SUPPORTED_ACTIVATION_IDS = frozenset({0, 1, 2})

_BLOCK_I_MAX = 1024
_BLOCK_I_MIN = 16
_WARMUP_ROWS_SMALL = 1
_WARMUP_ROWS_GROUPED_MM_LARGE = GROUPED_MM_SMALL_TILE_DIM + 1
_WARMUP_STRIDE_PAD = 64
_QUACK_TMA_ALIGN = 8
# Per-role SM100 2-CTA Quack tile/schedule configs with hardware TMA gather4 (no cp.async DSMEM hazard).
# Small-M gather roles (fwd_w1, bwd_dh) halve tile_m to 128 when per-expert rows <= 256 to double CTA parallelism;
# fwd_w1 switches to max_swizzle_size=1 past 1024 rows/expert to avoid L2 gather thrashing.
QUACK_TILE_M = 256
_QUACK_TILE_N = 256
_QUACK_SMALL_TILE_M = 128
_QUACK_CLUSTER_M = 2
_QUACK_CLUSTER_N = 1
_QUACK_MAX_SWIZZLE = 8
_QUACK_LARGE_GATHER_SWIZZLE = 1
_QUACK_LARGE_GATHER_THRESHOLD = 1024
_QUACK_SMALL_M_THRESHOLDS: dict[str, int] = {"fwd_w1": 256, "bwd_dh": 256}
_QUACK_STATIC_SCHED_ROLES = frozenset({"fwd_w2"})

# (role, tier_id, dim0, dim1, dtype, device_index) -> immutable quack _GemmPlan. Keyed independent of the
# dynamic DeepEP row counts (n_tokens, n_sorted) so every training step replays the pre-built symbolic plan via
# ``run_gemm_plan`` with zero plan-cache misses, while distinct model widths never share a plan built for another.
_quack_plan_cache: dict[tuple[str, int, int, int, torch.dtype, int], object] = {}
# (experts_per_rank, hidden, intermediate, top_k, combine, device_index, dtype) already warmed in this process:
# every EP layer shares the same kernel binaries, so only the first layer pays the compile cost.
_warmed_keys: set[tuple[int, int, int, int, GluCombine, int, torch.dtype]] = set()


@functools.lru_cache(maxsize=1)
def _quack_gemm_ops() -> tuple[object, object] | None:
    """Return ``(gemm_dispatch, run_gemm_plan)`` from ``quack.gemm_interface`` when installed, else ``None``."""
    silence_cute_dsl_deprecations()
    try:
        from quack.gemm_interface import gemm_dispatch, run_gemm_plan  # noqa: PLC0415 — optional SM100 CuTe-DSL dep

        return gemm_dispatch, run_gemm_plan
    except ImportError:
        return None


def uses_quack_gather(recv_x: torch.Tensor, gate_up_proj: torch.Tensor, down_proj: torch.Tensor) -> bool:
    """Whether to route SonicMoE's grouped GEMMs through Quack's SM100 CuTe-DSL ``gather_A`` / ``varlen_k`` kernels,
    eliminating the ``x_sorted`` and ``dy_gathered`` HBM copies in forward and backward."""
    if not recv_x.is_cuda or recv_x.dtype not in _SUPPORTED_DTYPES:
        return False
    if torch.cuda.get_device_capability(recv_x.device)[0] < 10:
        return False
    hidden = recv_x.shape[-1]
    intermediate = down_proj.shape[-2]
    if hidden % _QUACK_TMA_ALIGN != 0 or intermediate % _QUACK_TMA_ALIGN != 0:
        return False
    return gate_up_proj.shape[-1] == 2 * intermediate and _quack_gemm_ops() is not None


def _build_cu_seqlens(offs_i32: torch.Tensor) -> torch.Tensor:
    """Prepend ``0`` to cumulative expert ends ``[E]`` -> ``[E + 1]`` int32 for Quack varlen GEMMs."""
    return F.pad(offs_i32, (1, 0))


def _build_padded_a_idx(sorted_token_idx: torch.Tensor) -> torch.Tensor:
    """Cast routing indices to int32 with ``QUACK_TILE_M`` trailing mapped zeros in the backing buffer so
    ``a_prefetch_warp`` loads near the end of an ``expandable_segments`` page never touch unmapped virtual memory."""
    n_sorted = sorted_token_idx.shape[0]
    buf = torch.empty((n_sorted + QUACK_TILE_M,), device=sorted_token_idx.device, dtype=torch.int32)
    buf[:n_sorted].copy_(sorted_token_idx)
    buf[n_sorted:].zero_()
    return buf[:n_sorted]


def _quack_plan_config(
    role: str,
    n_sorted: int,
    num_experts: int,
    *,
    tier_override: int | None = None,
) -> tuple[int, int, int, int, int, int, bool]:
    """Return ``(tier_id, tile_m, tile_n, cluster_m, cluster_n, max_swizzle, dynamic_persistent)`` for ``role``.

    Tiers: ``1`` = small-M ``128x256`` (``<= 256`` rows/expert), ``0`` = default ``256x256`` ``sw=8``,
    ``2`` = very-large-M ``fwd_w1`` ``256x256`` ``sw=1`` (``> 1024`` rows/expert, avoids L2 gather thrashing).
    """
    if tier_override is not None:
        tier_id = tier_override
    else:
        threshold = _QUACK_SMALL_M_THRESHOLDS.get(role)
        if threshold is not None and num_experts > 0 and n_sorted <= threshold * num_experts:
            tier_id = 1
        elif role == "fwd_w1" and num_experts > 0 and n_sorted > _QUACK_LARGE_GATHER_THRESHOLD * num_experts:
            tier_id = 2
        else:
            tier_id = 0
    tile_m = _QUACK_SMALL_TILE_M if tier_id == 1 else QUACK_TILE_M
    swizzle = _QUACK_LARGE_GATHER_SWIZZLE if tier_id == 2 else _QUACK_MAX_SWIZZLE
    dynamic_persistent = role not in _QUACK_STATIC_SCHED_ROLES
    return tier_id, tile_m, _QUACK_TILE_N, _QUACK_CLUSTER_M, _QUACK_CLUSTER_N, swizzle, dynamic_persistent


def _quack_run_role(
    role: str,
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    out: torch.Tensor,
    *,
    cu_seqlens_m: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    a_idx: torch.Tensor | None = None,
    tier_override: int | None = None,
) -> None:
    """Execute one SM100 Quack grouped GEMM using a cached 2-CTA ``_GemmPlan`` keyed by ``(role, tier, K, N, dtype, dev)``.

    Caller passes tensors in Quack kernel orientation (``mat_b`` already transposed to ``[E, N, K]`` or ``[N, total_K]``).
    First call builds and runs the plan via ``gemm_dispatch``; subsequent calls replay ``run_gemm_plan`` directly
    across any dynamic ``(n_tokens, n_sorted)`` without re-keying Quack's shape-specific ``_gemm_plan_cache``.
    """
    gemm_dispatch, run_gemm_plan = _quack_gemm_ops()
    cu_seqlens = cu_seqlens_m if cu_seqlens_m is not None else cu_seqlens_k
    num_experts = int(cu_seqlens.shape[0]) - 1 if cu_seqlens is not None else 0
    n_sorted = out.shape[0] if cu_seqlens_m is not None else mat_b.shape[-1]
    tier_id, tile_m, tile_n, cluster_m, cluster_n, max_swizzle, dynamic_persistent = _quack_plan_config(
        role, n_sorted, num_experts, tier_override=tier_override
    )
    # Logical GEMM dims in kernel orientation: mm roles carry [rows, K] x [E, N, K]; varlen_k roles carry
    # [K, rows] x [N, rows]. Dynamic row counts stay out of the key so plans replay across DeepEP shapes.
    if cu_seqlens_m is not None:
        k_dim, n_dim = mat_a.shape[-1], mat_b.shape[-2]
    else:
        k_dim, n_dim = mat_a.shape[0], mat_b.shape[0]
    key = (role, tier_id, k_dim, n_dim, mat_a.dtype, mat_a.device.index if mat_a.device.index is not None else 0)
    plan = _quack_plan_cache.get(key)
    if plan is None:
        plan = gemm_dispatch(
            mat_a,
            mat_b,
            out,
            None,
            None,
            tile_m,
            tile_n,
            cluster_m,
            cluster_n,
            1,
            pingpong=False,
            persistent=True,
            is_dynamic_persistent=dynamic_persistent,
            max_swizzle_size=max_swizzle,
            cu_seqlens_m=cu_seqlens_m,
            cu_seqlens_k=cu_seqlens_k,
            A_idx=a_idx,
            use_tma_gather=a_idx is not None,
        )
        _quack_plan_cache[key] = plan
    else:
        run_gemm_plan(
            plan,
            mat_a,
            mat_b,
            out,
            None,
            cu_seqlens_m=cu_seqlens_m,
            cu_seqlens_k=cu_seqlens_k,
            A_idx=a_idx,
        )


@triton.jit
def _glu_bwd_tile(
    gate,
    up,
    dh_unw,
    weight,
    dz_ptr,
    hw_ptr,
    row_z,
    row_h,
    width,
    cols,
    mask,
    alpha,
    limit,
    compute_h_weighted,
    compute_dz,
    ACTIVATION: tl.constexpr,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
):
    """One column tile of the GLU backward: stores ``dz``/``h_weighted`` for this tile and returns ``h``."""
    if ACTIVATION == 0:
        sigmoid = tl.sigmoid(gate)
        activated = gate * sigmoid
        h = activated * up
        if compute_dz:
            dh = dh_unw * weight
            dgate = dh * up * (sigmoid * (1.0 + gate * (1.0 - sigmoid)))
            dup = dh * activated
            tl.store(dz_ptr + row_z + cols, dgate, mask=mask)
            tl.store(dz_ptr + row_z + width + cols, dup, mask=mask)
    elif ACTIVATION == 1:
        activated, tanh_inner = gelu_tanh_terms(gate)
        h = activated * up
        if compute_dz:
            dh = dh_unw * weight
            inner_grad = GELU_SQRT_2_OVER_PI * (1.0 + 3.0 * GELU_TANH_COEFF * (gate * gate))
            act_grad = 0.5 * (1.0 + tanh_inner) + 0.5 * gate * (1.0 - tanh_inner * tanh_inner) * inner_grad
            dgate = dh * up * act_grad
            dup = dh * activated
            tl.store(dz_ptr + row_z + cols, dgate, mask=mask)
            tl.store(dz_ptr + row_z + width + cols, dup, mask=mask)
    else:
        activated, up_g, gate_a, s, glu = clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED, UP_PLUS_ONE)
        h = activated * up_g
        if compute_dz:
            dh = dh_unw * weight
            dglu = s + gate_a * alpha * s * (1.0 - s)
            up_in = tl.where((up >= -limit) & (up <= limit), 1.0, 0.0)
            gate_in = tl.where(glu <= limit, 1.0, 0.0) if CLAMP_ACTIVATED else tl.where(gate <= limit, 1.0, 0.0)
            dgate = dh * up_g * dglu * gate_in
            dup = dh * activated * up_in
            tl.store(dz_ptr + row_z + cols, dgate, mask=mask)
            tl.store(dz_ptr + row_z + width + cols, dup, mask=mask)
    if compute_h_weighted:
        tl.store(hw_ptr + row_h + cols, h * weight, mask=mask)
    return h


# ``n_rows`` and the three output flags stay unspecialized: the flags are uniform runtime branches (as in
# ``_weighted_unpermute_bwd_kernel``), so the one binary the warm-up compiles serves every dynamic DeepEP dispatch
# size and every requires_grad combination (full fine-tune, frozen experts, attention-only LoRA) without mid-step
# recompiles. ``SINGLE_TILE`` eliminates the column loop and dot accumulator for ``width <= _BLOCK_I_MAX`` while
# ``width`` stays specialized for 128-bit vector loads/stores.
@triton.jit(do_not_specialize=["n_rows", "pad_rows", "compute_grad_w", "compute_h_weighted", "compute_dz"])
def _sonic_glu_bwd_grad_w_kernel(
    z_ptr,
    dh_ptr,
    weights_ptr,
    dz_ptr,
    hw_ptr,
    grad_w_ptr,
    n_rows,
    pad_rows,
    width,
    alpha,
    limit,
    compute_grad_w,
    compute_h_weighted,
    compute_dz,
    SINGLE_TILE: tl.constexpr,
    ACTIVATION: tl.constexpr,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    """Fused backward epilogue per sorted row: recomputes ``h = GLU(z)``, accumulates ``grad_w = <dh_unweighted, h>``
    in fp32, writes ``h_weighted = h * w`` for ``dW2`` and ``dz = dGLU(dh_unweighted * w, z)``. Rows in
    ``[n_rows, n_rows + pad_rows)`` zero the trailing ragged TMA guard rows in the same launch."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        if row < tl.zeros((), dtype=tl.int64) + n_rows + pad_rows:
            row_z = row * (2 * width)
            row_h = row * width
            if SINGLE_TILE:
                cols = tl.arange(0, BLOCK_I)
                mask = cols < width
                if compute_dz:
                    z_zero = tl.zeros((BLOCK_I,), dtype=dz_ptr.dtype.element_ty)
                    tl.store(dz_ptr + row_z + cols, z_zero, mask=mask)
                    tl.store(dz_ptr + row_z + width + cols, z_zero, mask=mask)
                if compute_h_weighted:
                    h_zero = tl.zeros((BLOCK_I,), dtype=hw_ptr.dtype.element_ty)
                    tl.store(hw_ptr + row_h + cols, h_zero, mask=mask)
            else:
                z_zero = tl.zeros((BLOCK_I,), dtype=dz_ptr.dtype.element_ty)
                h_zero = tl.zeros((BLOCK_I,), dtype=hw_ptr.dtype.element_ty)
                for start in range(0, width, BLOCK_I):
                    cols = start + tl.arange(0, BLOCK_I)
                    mask = cols < width
                    if compute_dz:
                        tl.store(dz_ptr + row_z + cols, z_zero, mask=mask)
                        tl.store(dz_ptr + row_z + width + cols, z_zero, mask=mask)
                    if compute_h_weighted:
                        tl.store(hw_ptr + row_h + cols, h_zero, mask=mask)
        return
    weight = tl.load(weights_ptr + row).to(tl.float32)
    row_z = row * (2 * width)
    row_h = row * width
    if SINGLE_TILE:
        cols = tl.arange(0, BLOCK_I)
        mask = cols < width
        gate = tl.load(z_ptr + row_z + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        up = tl.load(z_ptr + row_z + width + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        dh_unw = tl.load(dh_ptr + row_h + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        h = _glu_bwd_tile(
            gate,
            up,
            dh_unw,
            weight,
            dz_ptr,
            hw_ptr,
            row_z,
            row_h,
            width,
            cols,
            mask,
            alpha,
            limit,
            compute_h_weighted,
            compute_dz,
            ACTIVATION,
            CLAMP_ACTIVATED,
            UP_PLUS_ONE,
        )
        if compute_grad_w:
            tl.store(grad_w_ptr + row, tl.sum(tl.where(mask, dh_unw * h, 0.0), axis=0))
        return

    dot = tl.zeros((BLOCK_I,), dtype=tl.float32)
    for start in range(0, width, BLOCK_I):
        cols = start + tl.arange(0, BLOCK_I)
        mask = cols < width
        gate = tl.load(z_ptr + row_z + cols, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(z_ptr + row_z + width + cols, mask=mask, other=0.0).to(tl.float32)
        dh_unw = tl.load(dh_ptr + row_h + cols, mask=mask, other=0.0).to(tl.float32)
        h = _glu_bwd_tile(
            gate,
            up,
            dh_unw,
            weight,
            dz_ptr,
            hw_ptr,
            row_z,
            row_h,
            width,
            cols,
            mask,
            alpha,
            limit,
            compute_h_weighted,
            compute_dz,
            ACTIVATION,
            CLAMP_ACTIVATED,
            UP_PLUS_ONE,
        )
        if compute_grad_w:
            dot += tl.where(mask, dh_unw * h, 0.0)
    if compute_grad_w:
        tl.store(grad_w_ptr + row, tl.sum(dot, axis=0))


def _block_i_for_width(width: int) -> int:
    return min(_BLOCK_I_MAX, max(_BLOCK_I_MIN, triton.next_power_of_2(width)))


def _grouped_mm_forward(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """``[M_total, K] @ [E, K, N] -> [M_total, N]`` grouped by ``offs`` (``int32`` cumulative ends)."""
    if not mat_a.is_cuda:
        outs = []
        start = 0
        for expert in range(mat_b.shape[0]):
            end = int(offs[expert])
            outs.append(mat_a[start:end] @ mat_b[expert])
            start = end
        return torch.cat(outs, dim=0)
    mat_a = materialize_valid_strides(mat_a)
    return F.grouped_mm(mat_a, mat_b, offs=offs)


def _grouped_mm_wgrad(mat_a: torch.Tensor, grad_out: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """``[M_total, K]^T @ [M_total, N] -> [E, K, N]`` per expert; empty experts receive exact zeros."""
    if not mat_a.is_cuda:
        num_experts = offs.shape[0]
        out = torch.zeros((num_experts, mat_a.shape[-1], grad_out.shape[-1]), device=mat_a.device, dtype=mat_a.dtype)
        start = 0
        for expert in range(num_experts):
            end = int(offs[expert])
            if end > start:
                out[expert] = mat_a[start:end].transpose(0, 1) @ grad_out[start:end]
            start = end
        return out
    mat_a = materialize_valid_strides(mat_a)
    grad_out = materialize_valid_strides(grad_out)
    return F.grouped_mm(mat_a.transpose(-2, -1), grad_out, offs=offs)


def _sonic_glu_bwd_grad_w_eager(
    z: torch.Tensor,
    dh_unweighted: torch.Tensor,
    weights: torch.Tensor,
    combine: GluCombine,
    *,
    compute_grad_w: bool,
    compute_h_weighted: bool,
    compute_dz: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Eager reference for ``_sonic_glu_bwd_grad_w_kernel`` (CPU path and fp64 verification)."""
    acc = torch.promote_types(z.dtype, torch.float32)
    width = z.shape[-1] // 2
    with torch.enable_grad():
        gate = z[:, :width].detach().to(acc).requires_grad_(compute_dz)
        up = z[:, width:].detach().to(acc).requires_grad_(compute_dz)
        h = combine.eager(gate, up)
        dh = dh_unweighted.detach().to(acc)
        w = weights.detach().to(acc)
        dz = (
            torch.cat(torch.autograd.grad(h, [gate, up], grad_outputs=dh * w.unsqueeze(-1)), dim=-1).to(z.dtype)
            if compute_dz
            else None
        )
    h_det = h.detach()
    h_weighted = (h_det * w.unsqueeze(-1)).to(z.dtype) if compute_h_weighted else None
    grad_w = (dh * h_det).sum(dim=-1).to(weights.dtype) if compute_grad_w else None
    return dz, h_weighted, grad_w


def _sonic_glu_fwd(z: torch.Tensor, combine: GluCombine, *, pad_ragged: bool = False) -> torch.Tensor:
    """GLU forward via ``fused_glu``'s kernel, optionally into a ragged-padded buffer zeroed in the same launch."""
    if not z.is_cuda:
        return combine.packed(z).contiguous()
    z = z.contiguous()
    n_rows, two_width = z.shape
    width = two_width // 2
    pad_rows = QUACK_TILE_M if (pad_ragged and n_rows > 0) else 0
    buf = torch.empty((n_rows + pad_rows, width), device=z.device, dtype=z.dtype)
    h = buf[:n_rows]
    glu_forward_packed_into(z, combine, h, pad_rows=pad_rows)
    return h


def _sonic_glu_bwd_grad_w(
    z: torch.Tensor,
    dh_unweighted: torch.Tensor,
    weights: torch.Tensor,
    combine: GluCombine,
    *,
    compute_grad_w: bool,
    compute_h_weighted: bool,
    compute_dz: bool,
    pad_ragged: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Run the fused Triton backward kernel on CUDA, or the exact eager form off CUDA."""
    if not z.is_cuda:
        return _sonic_glu_bwd_grad_w_eager(
            z,
            dh_unweighted,
            weights,
            combine,
            compute_grad_w=compute_grad_w,
            compute_h_weighted=compute_h_weighted,
            compute_dz=compute_dz,
        )
    z = z.contiguous()
    dh_unweighted = dh_unweighted.contiguous()
    weights = weights.contiguous()

    n_rows, two_width = z.shape
    width = two_width // 2
    pad_rows = QUACK_TILE_M if (pad_ragged and n_rows > 0) else 0
    dz = (
        torch.empty((n_rows + pad_rows, two_width), device=z.device, dtype=z.dtype)[:n_rows]
        if compute_dz
        else torch.empty(0, device=z.device, dtype=z.dtype)
    )
    h_weighted = (
        torch.empty((n_rows + pad_rows, width), device=z.device, dtype=z.dtype)[:n_rows]
        if compute_h_weighted
        else torch.empty(0, device=z.device, dtype=z.dtype)
    )
    grad_w = (
        torch.empty((n_rows,), device=z.device, dtype=weights.dtype)
        if compute_grad_w
        else torch.empty(0, device=z.device, dtype=weights.dtype)
    )

    if n_rows > 0:
        _sonic_glu_bwd_grad_w_kernel[(n_rows + pad_rows,)](
            z,
            dh_unweighted,
            weights,
            dz,
            h_weighted,
            grad_w,
            n_rows,
            pad_rows,
            width,
            combine.alpha,
            combine.limit,
            int(compute_grad_w),
            int(compute_h_weighted),
            int(compute_dz),
            SINGLE_TILE=width <= _BLOCK_I_MAX,
            ACTIVATION=combine.activation,
            CLAMP_ACTIVATED=combine.clamp_activated,
            UP_PLUS_ONE=combine.up_plus_one,
            BLOCK_I=_block_i_for_width(width),
            num_warps=4,
        )
    return (
        dz if compute_dz else None,
        h_weighted if compute_h_weighted else None,
        grad_w if compute_grad_w else None,
    )


def _backend_mm(
    use_quack: bool,
    role: str,
    a: torch.Tensor,
    weight: torch.Tensor,
    *,
    transpose_b: bool,
    offs: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    idx_long: torch.Tensor | None = None,
    idx_i32: torch.Tensor | None = None,
) -> torch.Tensor:
    """Expert-grouped ``a @ weight`` (``a @ weight^T`` when ``transpose_b``), gathering ``a``'s rows by routing idx
    when given: Quack ``gather_A`` on SM100+, else ``index_select`` + ``F.grouped_mm``. ``weight`` is ``[E, K, N]``."""
    if use_quack:
        rows = idx_i32.shape[0] if idx_i32 is not None else a.shape[0]
        cols = weight.shape[-2] if transpose_b else weight.shape[-1]
        out = torch.empty((rows, cols), device=a.device, dtype=a.dtype)
        _quack_run_role(
            role, a, weight if transpose_b else weight.transpose(-2, -1), out, cu_seqlens_m=cu_seqlens, a_idx=idx_i32
        )
        return out
    gathered = a.index_select(0, idx_long) if idx_long is not None else a
    return _grouped_mm_forward(gathered, weight.transpose(-2, -1) if transpose_b else weight, offs)


def _backend_wgrad(
    use_quack: bool,
    role: str,
    a: torch.Tensor,
    g: torch.Tensor,
    *,
    offs: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    gather_a_long: torch.Tensor | None = None,
    gather_a_i32: torch.Tensor | None = None,
    gather_g_i32: torch.Tensor | None = None,
) -> torch.Tensor:
    """Expert-grouped weight gradient ``a^T @ g -> [E, a_K, g_N]``, gathering ``a``'s or ``g``'s rows by routing idx
    when given: Quack ``varlen_k`` on SM100+, else gather + ``F.grouped_mm``."""
    if use_quack:
        out = torch.empty((offs.shape[0], a.shape[-1], g.shape[-1]), device=a.device, dtype=a.dtype)
        if gather_a_i32 is not None:
            _quack_run_role(
                role, a.transpose(0, 1), g.transpose(0, 1), out, cu_seqlens_k=cu_seqlens, a_idx=gather_a_i32
            )
        else:
            _quack_run_role(
                role,
                g.transpose(0, 1),
                a.transpose(0, 1),
                out.transpose(-2, -1),
                cu_seqlens_k=cu_seqlens,
                a_idx=gather_g_i32,
            )
        return out
    if gather_a_long is not None:
        a = a.index_select(0, gather_a_long)
    return _grouped_mm_wgrad(a, g, offs)


class _SonicMoEFunction(torch.autograd.Function):
    """Fused MoE forward and memory-efficient SonicMoE backward saving only ``recv_x`` and ``gate_up``.

    On SM100+ with ``quack-kernels`` installed, uses CuTe-DSL ``gather_A`` / ``varlen_k`` grouped GEMMs so neither
    ``x_sorted`` nor ``dy_gathered`` is ever materialized in HBM. Falls back to ``F.grouped_mm`` elsewhere.
    """

    @staticmethod
    def forward(
        ctx,
        recv_x: torch.Tensor,
        gate_up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        offs: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        sorted_weights: torch.Tensor,
        inv_map: torch.Tensor,
        combine: GluCombine,
        cu_seqlens_in: torch.Tensor | None = None,
        padded_idx_i32_in: torch.Tensor | None = None,
    ) -> torch.Tensor:
        offs_i32 = offs.to(torch.int32)
        n_sorted = sorted_token_idx.shape[0]
        ctx.combine = combine
        ctx.n_sorted = n_sorted
        use_quack = n_sorted > 0 and uses_quack_gather(recv_x, gate_up_proj, down_proj)
        ctx.use_quack = use_quack

        if n_sorted == 0:
            ctx.save_for_backward(
                recv_x, None, gate_up_proj, down_proj, offs_i32, None, sorted_token_idx, None, sorted_weights, inv_map
            )
            return torch.zeros((inv_map.shape[0], down_proj.shape[-1]), device=recv_x.device, dtype=recv_x.dtype)

        if use_quack:
            recv_x = recv_x.contiguous()
            gate_up_proj = gate_up_proj.contiguous()
            down_proj = down_proj.contiguous()
        cu_seqlens = (
            (cu_seqlens_in if cu_seqlens_in is not None else _build_cu_seqlens(offs_i32)) if use_quack else None
        )
        idx_i32 = (
            (padded_idx_i32_in if padded_idx_i32_in is not None else _build_padded_a_idx(sorted_token_idx))
            if use_quack
            else None
        )
        mm = functools.partial(_backend_mm, use_quack, offs=offs_i32, cu_seqlens=cu_seqlens)

        z = mm("fwd_w1", recv_x, gate_up_proj, transpose_b=False, idx_long=sorted_token_idx, idx_i32=idx_i32)
        h = _sonic_glu_fwd(z, combine, pad_ragged=use_quack)
        y = mm("fwd_w2", h, down_proj, transpose_b=False)
        del h
        out = gather_reduce_rows(y, inv_map, sorted_weights)
        del y
        ctx.save_for_backward(
            recv_x,
            z,
            gate_up_proj,
            down_proj,
            offs_i32,
            cu_seqlens,
            sorted_token_idx if not use_quack else None,
            idx_i32,
            sorted_weights,
            inv_map,
        )
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (
            recv_x,
            z,
            gate_up_proj,
            down_proj,
            offs_i32,
            cu_seqlens,
            sorted_token_idx,
            idx_i32,
            sorted_weights,
            inv_map,
        ) = ctx.saved_tensors
        needs_x, needs_w1, needs_w2, _, _, needs_w = ctx.needs_input_grad[:6]

        if ctx.n_sorted == 0:
            dx = torch.zeros_like(recv_x) if needs_x else None
            dw1 = torch.zeros_like(gate_up_proj) if needs_w1 else None
            dw2 = torch.zeros_like(down_proj) if needs_w2 else None
            dw = torch.zeros_like(sorted_weights) if needs_w else None
            return dx, dw1, dw2, None, None, dw, None, None, None, None

        if not (needs_x or needs_w1 or needs_w2 or needs_w):
            return None, None, None, None, None, None, None, None, None, None

        combine = ctx.combine
        use_quack = ctx.use_quack
        dx = dw1 = dw2 = dw = None
        needs_upstream = needs_x or needs_w1

        # Quack TMA loads need contiguous grads; grouped_mm only needs valid strides (materialize broadcast grads
        # from e.g. .sum().backward() while leaving DeepEP row-strided buffers in place).
        grad_out = grad_out.to(down_proj.dtype)
        grad_out = grad_out.contiguous() if use_quack else materialize_valid_strides(grad_out)
        mm = functools.partial(_backend_mm, use_quack, offs=offs_i32, cu_seqlens=cu_seqlens)
        wgrad = functools.partial(_backend_wgrad, use_quack, offs=offs_i32, cu_seqlens=cu_seqlens)
        dy = grad_out if use_quack else grad_out.index_select(0, sorted_token_idx)

        if needs_upstream or needs_w:
            dh_unweighted = mm("bwd_dh", dy, down_proj, transpose_b=True, idx_i32=idx_i32)
            if not use_quack and not needs_w2:
                del dy
            dz, h_weighted, dw = _sonic_glu_bwd_grad_w(
                z,
                dh_unweighted,
                sorted_weights,
                combine,
                compute_grad_w=needs_w,
                compute_h_weighted=needs_w2,
                compute_dz=needs_upstream,
                pad_ragged=use_quack,
            )
            del dh_unweighted
        else:
            # Only W2 needs a gradient: skip the W2^T GEMM and weight h directly, in place on the GLU output
            # (ragged-padded on the Quack path so the varlen_k loads stay in mapped memory).
            h_weighted = _sonic_glu_fwd(z, combine, pad_ragged=use_quack)
            h_weighted.mul_(sorted_weights.unsqueeze(-1).to(z.dtype))
            dz = None

        if needs_w2:
            dw2 = wgrad("bwd_dw2", h_weighted, dy, gather_g_i32=idx_i32)
            if not use_quack:
                del dy
        del h_weighted

        if needs_w1:
            dw1 = wgrad("bwd_dw1", recv_x, dz, gather_a_long=sorted_token_idx, gather_a_i32=idx_i32)

        if needs_x:
            dx_sorted = mm("bwd_dx", dz, gate_up_proj, transpose_b=True)
            del dz
            dx = gather_reduce_rows(dx_sorted, inv_map).to(recv_x.dtype)
            del dx_sorted

        return dx, dw1, dw2, None, None, dw, None, None, None, None


def sonic_moe_enabled() -> bool:
    """Whether the SonicMoE memory-efficient expert FFN path is enabled (``HALO_SONIC_MOE``, default on)."""
    return env_flag("HALO_SONIC_MOE", True)


def is_sonic_moe_supported(device: torch.device, dtype: torch.dtype, combine: object) -> bool:
    """Whether ``sonic_moe_ffn`` serves ``(device, dtype, combine)``: CUDA SM90+, bf16/fp16 and a ``GluCombine``."""
    return (
        device.type == "cuda"
        and supports_grouped_mm()
        and dtype in _SUPPORTED_DTYPES
        and isinstance(combine, GluCombine)
        and combine.activation in _SUPPORTED_ACTIVATION_IDS
    )


def sonic_moe_ffn(
    recv_x: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    offs: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    sorted_weights: torch.Tensor,
    inv_map: torch.Tensor,
    combine: GluCombine,
    *,
    cu_seqlens: torch.Tensor | None = None,
    padded_idx_i32: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run the SonicMoE expert FFN over expert-sorted routing metadata from ``sort_routing_by_expert`` or
    ``sort_routing_for_sonic_moe``."""
    if not isinstance(combine, GluCombine) or combine.activation not in _SUPPORTED_ACTIVATION_IDS:
        raise ValueError(f"sonic_moe_ffn requires a supported GluCombine, got {combine!r}")
    # Match recv_x's dtype so Triton compiles one binary regardless of whether the router passed fp32 or bf16 weights.
    weights = sorted_weights if sorted_weights.dtype == recv_x.dtype else sorted_weights.to(recv_x.dtype)
    return _SonicMoEFunction.apply(
        recv_x, gate_up_proj, down_proj, offs, sorted_token_idx, weights, inv_map, combine, cu_seqlens, padded_idx_i32
    )


def warm_sonic_moe_kernels(
    experts_per_rank: int,
    hidden: int,
    intermediate: int,
    top_k: int,
    combine: GluCombine,
    device: torch.device,
    dtype: torch.dtype,
    *,
    gate_up_proj: torch.Tensor | None = None,
    down_proj: torch.Tensor | None = None,
) -> None:
    """Precompile every SonicMoE forward and backward kernel before the first DeepEP dispatch so no rank compiles
    mid-step. Covers small- and large-tile grouped GEMMs and DeepEP-strided gradients; the GLU backward output flags
    are runtime arguments, so the single compiled binary also serves frozen-expert runs."""
    if not is_sonic_moe_supported(device, dtype, combine):
        return
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (experts_per_rank, hidden, intermediate, top_k, combine, dev_idx, dtype)
    if key in _warmed_keys:
        return
    with (
        torch.inference_mode(False),
        torch.enable_grad(),
        torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
    ):
        gate_up_w = (
            gate_up_proj.detach().to(device=device, dtype=dtype).requires_grad_(True)
            if gate_up_proj is not None
            else torch.zeros(
                (experts_per_rank, hidden, 2 * intermediate), device=device, dtype=dtype, requires_grad=True
            )
        )
        down_w = (
            down_proj.detach().to(device=device, dtype=dtype).requires_grad_(True)
            if down_proj is not None
            else torch.zeros((experts_per_rank, intermediate, hidden), device=device, dtype=dtype, requires_grad=True)
        )
        probe = torch.zeros((max(2, experts_per_rank), hidden), device=device, dtype=dtype)
        use_quack = uses_quack_gather(probe, gate_up_w, down_w)
        # Quack plans are shape-independent, so 1 row/expert + explicit tier_override warms every tile tier without
        # allocating a 257-row activation buffer; F.grouped_mm needs both sides of GROUPED_MM_SMALL_TILE_DIM (128).
        sweep = (_WARMUP_ROWS_SMALL,) if use_quack else (_WARMUP_ROWS_SMALL, _WARMUP_ROWS_GROUPED_MM_LARGE)
        for rows_per_expert in sweep:
            n_sorted = experts_per_rank * rows_per_expert
            n_tokens = max(1, (n_sorted + top_k - 1) // top_k)
            sorted_token_idx = (torch.arange(n_sorted, device=device, dtype=torch.long) // top_k).clamp(
                max=n_tokens - 1
            )
            inv_map = build_inv_map(sorted_token_idx, n_tokens, top_k)
            offs = torch.arange(1, experts_per_rank + 1, device=device, dtype=torch.int32) * rows_per_expert
            recv_x = torch.zeros((n_tokens, hidden), device=device, dtype=dtype, requires_grad=True)
            weights = torch.zeros((n_sorted,), device=device, dtype=dtype, requires_grad=True)
            out = sonic_moe_ffn(recv_x, gate_up_w, down_w, offs, sorted_token_idx, weights, inv_map, combine)
            strided_grad = torch.zeros((n_tokens, hidden + _WARMUP_STRIDE_PAD), device=device, dtype=dtype)[:, :hidden]
            torch.autograd.grad(
                out, [recv_x, gate_up_w, down_w, weights], grad_outputs=strided_grad, allow_unused=True
            )
        if use_quack:
            small_cu = _build_cu_seqlens(
                torch.arange(1, experts_per_rank + 1, device=device, dtype=torch.int32) * _WARMUP_ROWS_SMALL
            )
            small_idx = _build_padded_a_idx(torch.zeros((experts_per_rank,), device=device, dtype=torch.long))
            small_z = torch.empty((experts_per_rank, 2 * intermediate), device=device, dtype=dtype)
            small_dh = torch.empty((experts_per_rank, intermediate), device=device, dtype=dtype)
            for tier in (0, 2):
                _quack_run_role(
                    "fwd_w1",
                    probe,
                    gate_up_w.transpose(-2, -1),
                    small_z,
                    cu_seqlens_m=small_cu,
                    a_idx=small_idx,
                    tier_override=tier,
                )
            _quack_run_role(
                "bwd_dh",
                probe,
                down_w,
                small_dh,
                cu_seqlens_m=small_cu,
                a_idx=small_idx,
                tier_override=0,
            )
    _warmed_keys.add(key)
