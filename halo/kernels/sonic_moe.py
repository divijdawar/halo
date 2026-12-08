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
from halo.kernels.fused_glu import GluCombine
from halo.kernels.grouped_mm import GROUPED_MM_SMALL_TILE_DIM
from halo.kernels.jit_cache import silence_cute_dsl_deprecations
from halo.kernels.moe_permute import build_inv_map, gather_reduce_rows

_SUPPORTED_DTYPES = frozenset({torch.bfloat16, torch.float16})
_SUPPORTED_ACTIVATION_IDS = frozenset({0, 1, 2})

# torch's tanh-GELU: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + k * x^3))).
_GELU_SQRT_2_OVER_PI = tl.constexpr(0.7978845608028654)
_GELU_TANH_COEFF = tl.constexpr(0.044715)
_BLOCK_I_MAX = 1024
_BLOCK_I_MIN = 16
_FWD_GLU_ROWS = 2
_WARMUP_ROWS_SMALL = 1
_WARMUP_STRIDE_PAD = 64
_QUACK_TMA_ALIGN = 8
# Per-role SM100 2-CTA Quack tile/schedule configs with hardware TMA gather4 (no cp.async DSMEM hazard).
# Small-M gather roles (fwd_w1, bwd_dh) halve tile_m to 128 when per-expert rows <= 256 to double CTA parallelism;
# fwd_w1 switches to max_swizzle_size=1 past 1024 rows/expert to avoid L2 gather thrashing.
_QUACK_TILE_M = 256
_QUACK_TILE_N = 256
_QUACK_SMALL_TILE_M = 128
_QUACK_CLUSTER_M = 2
_QUACK_CLUSTER_N = 1
_QUACK_MAX_SWIZZLE = 8
_QUACK_LARGE_GATHER_SWIZZLE = 1
_QUACK_LARGE_GATHER_THRESHOLD = 1024
_QUACK_SMALL_M_THRESHOLDS: dict[str, int] = {"fwd_w1": 256, "bwd_dh": 256}
_QUACK_STATIC_SCHED_ROLES = frozenset({"fwd_w2"})
_WARMUP_ROWS_LARGE = max(GROUPED_MM_SMALL_TILE_DIM + 1, max(_QUACK_SMALL_M_THRESHOLDS.values()) + 1)

# (role, tier_id, dtype, device_index) -> immutable quack _GemmPlan. Keyed independent of dynamic DeepEP shapes
# so every training step replays the pre-built symbolic plan via ``run_gemm_plan`` with zero plan-cache misses.
_quack_plan_cache: dict[tuple[str, int, torch.dtype, int], object] = {}


@functools.lru_cache(maxsize=1)
def _quack_gemm_ops() -> tuple[object, object] | None:
    """Return ``(gemm_dispatch, run_gemm_plan)`` from ``quack.gemm_interface`` when installed, else ``None``."""
    silence_cute_dsl_deprecations()
    try:
        from quack.gemm_interface import gemm_dispatch, run_gemm_plan  # noqa: PLC0415 — optional SM100 CuTe-DSL dep

        return gemm_dispatch, run_gemm_plan
    except Exception:
        return None


def _use_quack_gather(recv_x: torch.Tensor, gate_up_proj: torch.Tensor, down_proj: torch.Tensor) -> bool:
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


def _make_cu_seqlens(offs_i32: torch.Tensor) -> torch.Tensor:
    """Prepend ``0`` to cumulative expert ends ``[E]`` -> ``[E + 1]`` int32 for Quack varlen GEMMs."""
    return F.pad(offs_i32, (1, 0))


def _make_padded_a_idx(sorted_token_idx: torch.Tensor) -> torch.Tensor:
    """Cast routing indices to int32 with ``_QUACK_TILE_M`` trailing mapped zeros in the backing buffer so
    ``a_prefetch_warp`` loads near the end of an ``expandable_segments`` page never touch unmapped virtual memory."""
    n_sorted = sorted_token_idx.shape[0]
    buf = torch.empty((n_sorted + _QUACK_TILE_M,), device=sorted_token_idx.device, dtype=torch.int32)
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
    tile_m = _QUACK_SMALL_TILE_M if tier_id == 1 else _QUACK_TILE_M
    swizzle = _QUACK_LARGE_GATHER_SWIZZLE if tier_id == 2 else _QUACK_MAX_SWIZZLE
    dynamic_persistent = role not in _QUACK_STATIC_SCHED_ROLES
    return tier_id, tile_m, _QUACK_TILE_N, _QUACK_CLUSTER_M, _QUACK_CLUSTER_N, swizzle, dynamic_persistent


def _alloc_ragged_rows(n_rows: int, cols: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Allocate a ``(n_rows, cols)`` buffer with ``_QUACK_TILE_M`` trailing mapped zero rows in its backing storage
    so SM100 Quack ragged TMA loads (``varlen_m`` / ``varlen_k``) near an ``expandable_segments`` page boundary
    never touch unmapped virtual memory."""
    if device.type != "cuda" or n_rows == 0:
        return torch.empty((n_rows, cols), device=device, dtype=dtype)
    buf = torch.empty((n_rows + _QUACK_TILE_M, cols), device=device, dtype=dtype)
    buf[n_rows:].zero_()
    return buf[:n_rows]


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
    """Execute one SM100 Quack grouped GEMM using a cached 2-CTA ``_GemmPlan`` keyed by ``(role, tier, dtype, dev)``.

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
    key = (role, tier_id, mat_a.dtype, mat_a.device.index if mat_a.device.index is not None else 0)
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
def _tanh_approx(x):
    """SM75+ single-instruction hardware SFU ``tanh.approx.f32`` (~1e-6 fp32 accuracy, well below bf16/fp16 ULP)."""
    return tl.inline_asm_elementwise(
        asm="tanh.approx.f32 $0, $1;",
        constraints="=f,f",
        args=[x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _gelu_tanh_terms(gate):
    """tanh-GELU of ``gate``, and the tanh reused by its derivative."""
    tanh_inner = _tanh_approx(_GELU_SQRT_2_OVER_PI * (gate + _GELU_TANH_COEFF * gate * gate * gate))
    return 0.5 * gate * (1.0 + tanh_inner), tanh_inner


@triton.jit
def _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED: tl.constexpr, UP_PLUS_ONE: tl.constexpr):
    up_g = tl.minimum(tl.maximum(up, -limit), limit)
    if UP_PLUS_ONE:
        up_g = up_g + 1.0
    gate_a = gate if CLAMP_ACTIVATED else tl.minimum(gate, limit)
    s = tl.sigmoid(gate_a * alpha)
    glu = gate_a * s
    activated = tl.minimum(glu, limit) if CLAMP_ACTIVATED else glu
    return activated, up_g, gate_a, s, glu


@triton.jit(do_not_specialize=["n_rows"])
def _sonic_glu_fwd_kernel(
    z_ptr,
    h_ptr,
    n_rows,
    width,
    alpha,
    limit,
    ACTIVATION: tl.constexpr,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
    BLOCK_I: tl.constexpr,
    ROWS: tl.constexpr,
):
    """Single-tile forward GLU kernel (``width <= _BLOCK_I_MAX``) using SM75+ hardware ``tanh.approx.f32``."""
    row_base = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.arange(0, BLOCK_I)
    mask = cols < width
    for r in tl.static_range(ROWS):
        row = row_base + r
        if row < n_rows:
            row_z = row * (2 * width)
            row_h = row * width
            gate = tl.load(z_ptr + row_z + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            up = tl.load(z_ptr + row_z + width + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            if ACTIVATION == 0:
                h = (gate * tl.sigmoid(gate)) * up
            elif ACTIVATION == 1:
                activated, _ = _gelu_tanh_terms(gate)
                h = activated * up
            else:
                activated, up_g, _, _, _ = _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED, UP_PLUS_ONE)
                h = activated * up_g
            tl.store(h_ptr + row_h + cols, h, mask=mask)


# ``n_rows`` stays unspecialized so one compiled binary per output-flag mode (warmed for weight_grad on/off)
# serves every dynamic DeepEP dispatch size without mid-step recompiles; ``SINGLE_TILE`` eliminates the column loop
# and dot accumulator for ``width <= _BLOCK_I_MAX`` while ``width`` stays specialized for 128-bit vector loads/stores.
@triton.jit(do_not_specialize=["n_rows"])
def _sonic_glu_bwd_grad_w_kernel(
    z_ptr,
    dh_ptr,
    weights_ptr,
    dz_ptr,
    hw_ptr,
    grad_w_ptr,
    n_rows,
    width,
    alpha,
    limit,
    COMPUTE_GRAD_W: tl.constexpr,
    COMPUTE_H_WEIGHTED: tl.constexpr,
    COMPUTE_DZ: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
    ACTIVATION: tl.constexpr,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    """Fused backward epilogue per sorted row: recomputes ``h = GLU(z)``, accumulates ``grad_w = <dh_unweighted, h>``
    in fp32, writes ``h_weighted = h * w`` for ``dW2`` and ``dz = dGLU(dh_unweighted * w, z)``."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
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
        if ACTIVATION == 0:
            sigmoid = tl.sigmoid(gate)
            activated = gate * sigmoid
            h = activated * up
            if COMPUTE_DZ:
                dh = dh_unw * weight
                dgate = dh * up * (sigmoid * (1.0 + gate * (1.0 - sigmoid)))
                dup = dh * activated
                tl.store(dz_ptr + row_z + cols, dgate, mask=mask)
                tl.store(dz_ptr + row_z + width + cols, dup, mask=mask)
        elif ACTIVATION == 1:
            activated, tanh_inner = _gelu_tanh_terms(gate)
            h = activated * up
            if COMPUTE_DZ:
                dh = dh_unw * weight
                inner_grad = _GELU_SQRT_2_OVER_PI * (1.0 + 3.0 * _GELU_TANH_COEFF * (gate * gate))
                act_grad = 0.5 * (1.0 + tanh_inner) + 0.5 * gate * (1.0 - tanh_inner * tanh_inner) * inner_grad
                dgate = dh * up * act_grad
                dup = dh * activated
                tl.store(dz_ptr + row_z + cols, dgate, mask=mask)
                tl.store(dz_ptr + row_z + width + cols, dup, mask=mask)
        else:
            activated, up_g, gate_a, s, glu = _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED, UP_PLUS_ONE)
            h = activated * up_g
            if COMPUTE_DZ:
                dh = dh_unw * weight
                dglu = s + gate_a * alpha * s * (1.0 - s)
                up_in = tl.where((up >= -limit) & (up <= limit), 1.0, 0.0)
                gate_in = tl.where(glu <= limit, 1.0, 0.0) if CLAMP_ACTIVATED else tl.where(gate <= limit, 1.0, 0.0)
                dgate = dh * up_g * dglu * gate_in
                dup = dh * activated * up_in
                tl.store(dz_ptr + row_z + cols, dgate, mask=mask)
                tl.store(dz_ptr + row_z + width + cols, dup, mask=mask)
        if COMPUTE_H_WEIGHTED:
            tl.store(hw_ptr + row_h + cols, h * weight, mask=mask)
        if COMPUTE_GRAD_W:
            tl.store(grad_w_ptr + row, tl.sum(tl.where(mask, dh_unw * h, 0.0), axis=0))
        return

    dot = tl.zeros((BLOCK_I,), dtype=tl.float32)
    for start in range(0, width, BLOCK_I):
        cols = start + tl.arange(0, BLOCK_I)
        mask = cols < width
        gate = tl.load(z_ptr + row_z + cols, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(z_ptr + row_z + width + cols, mask=mask, other=0.0).to(tl.float32)
        dh_unw = tl.load(dh_ptr + row_h + cols, mask=mask, other=0.0).to(tl.float32)
        if ACTIVATION == 0:
            sigmoid = tl.sigmoid(gate)
            activated = gate * sigmoid
            h = activated * up
            if COMPUTE_DZ:
                dh = dh_unw * weight
                dgate = dh * up * (sigmoid * (1.0 + gate * (1.0 - sigmoid)))
                dup = dh * activated
                tl.store(dz_ptr + row_z + cols, dgate, mask=mask)
                tl.store(dz_ptr + row_z + width + cols, dup, mask=mask)
        elif ACTIVATION == 1:
            activated, tanh_inner = _gelu_tanh_terms(gate)
            h = activated * up
            if COMPUTE_DZ:
                dh = dh_unw * weight
                inner_grad = _GELU_SQRT_2_OVER_PI * (1.0 + 3.0 * _GELU_TANH_COEFF * (gate * gate))
                act_grad = 0.5 * (1.0 + tanh_inner) + 0.5 * gate * (1.0 - tanh_inner * tanh_inner) * inner_grad
                dgate = dh * up * act_grad
                dup = dh * activated
                tl.store(dz_ptr + row_z + cols, dgate, mask=mask)
                tl.store(dz_ptr + row_z + width + cols, dup, mask=mask)
        else:
            activated, up_g, gate_a, s, glu = _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED, UP_PLUS_ONE)
            h = activated * up_g
            if COMPUTE_DZ:
                dh = dh_unw * weight
                dglu = s + gate_a * alpha * s * (1.0 - s)
                up_in = tl.where((up >= -limit) & (up <= limit), 1.0, 0.0)
                gate_in = tl.where(glu <= limit, 1.0, 0.0) if CLAMP_ACTIVATED else tl.where(gate <= limit, 1.0, 0.0)
                dgate = dh * up_g * dglu * gate_in
                dup = dh * activated * up_in
                tl.store(dz_ptr + row_z + cols, dgate, mask=mask)
                tl.store(dz_ptr + row_z + width + cols, dup, mask=mask)
        if COMPUTE_GRAD_W:
            dot += tl.where(mask, dh_unw * h, 0.0)
        if COMPUTE_H_WEIGHTED:
            tl.store(hw_ptr + row_h + cols, h * weight, mask=mask)
    if COMPUTE_GRAD_W:
        tl.store(grad_w_ptr + row, tl.sum(dot, axis=0))


def _block_i_for_width(width: int) -> int:
    return min(_BLOCK_I_MAX, max(_BLOCK_I_MIN, triton.next_power_of_2(width)))


def _materialize_valid_strides(tensor: torch.Tensor) -> torch.Tensor:
    """SM100+ ``F.grouped_mm`` rejects zero-stride broadcasts and non-unit trailing strides."""
    if tensor.stride(-1) != 1 or any(stride == 0 for stride in tensor.stride()):
        if tensor.numel() == 0:
            return torch.empty(tensor.shape, device=tensor.device, dtype=tensor.dtype)
        return tensor.contiguous()
    return tensor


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
    mat_a = _materialize_valid_strides(mat_a)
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
    mat_a = _materialize_valid_strides(mat_a)
    grad_out = _materialize_valid_strides(grad_out)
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
    acc_dtype = torch.promote_types(z.dtype, torch.float32)
    width = z.shape[-1] // 2
    gate = z[:, :width].to(acc_dtype)
    up = z[:, width:].to(acc_dtype)
    dh_unw = dh_unweighted.to(acc_dtype)
    w = weights.to(acc_dtype).unsqueeze(-1)
    dh = dh_unw * w

    act_id = combine.activation
    if act_id == 0:
        sigmoid = torch.sigmoid(gate)
        activated = gate * sigmoid
        h = activated * up
        dgate = dh * up * (sigmoid * (1.0 + gate * (1.0 - sigmoid)))
        dup = dh * activated
    elif act_id == 1:
        c0 = 0.7978845608028654
        c1 = 0.044715
        tanh_inner = torch.tanh(c0 * (gate + c1 * gate * gate * gate))
        activated = 0.5 * gate * (1.0 + tanh_inner)
        h = activated * up
        inner_grad = c0 * (1.0 + 3.0 * c1 * (gate * gate))
        act_grad = 0.5 * (1.0 + tanh_inner) + 0.5 * gate * (1.0 - tanh_inner * tanh_inner) * inner_grad
        dgate = dh * up * act_grad
        dup = dh * activated
    else:
        limit = combine.limit
        alpha = combine.alpha
        up_g = up.clamp(min=-limit, max=limit)
        if combine.up_plus_one:
            up_g = up_g + 1.0
        gate_a = gate if combine.clamp_activated else gate.clamp(max=limit)
        s = torch.sigmoid(gate_a * alpha)
        glu = gate_a * s
        activated = glu.clamp(max=limit) if combine.clamp_activated else glu
        h = activated * up_g
        dglu = s + gate_a * alpha * s * (1.0 - s)
        up_in = ((up >= -limit) & (up <= limit)).to(acc_dtype)
        gate_in = (glu <= limit if combine.clamp_activated else gate <= limit).to(acc_dtype)
        dgate = dh * up_g * dglu * gate_in
        dup = dh * activated * up_in

    grad_w = (dh_unw * h).sum(dim=-1) if compute_grad_w else None
    h_weighted = (h * w).to(z.dtype) if compute_h_weighted else None
    dz = torch.cat((dgate, dup), dim=-1).to(z.dtype) if compute_dz else None
    return dz, h_weighted, grad_w


def _sonic_glu_fwd(z: torch.Tensor, combine: GluCombine, *, pad_ragged: bool = False) -> torch.Tensor:
    """Run single-tile Triton GLU forward on CUDA for ``width <= _BLOCK_I_MAX``, else ``combine.packed``."""
    width = z.shape[-1] // 2
    if not z.is_cuda or width > _BLOCK_I_MAX:
        h = combine.packed(z).contiguous()
        if pad_ragged and h.is_cuda and h.shape[0] > 0:
            padded = _alloc_ragged_rows(h.shape[0], h.shape[1], device=h.device, dtype=h.dtype)
            padded.copy_(h)
            return padded
        return h
    z = z.contiguous()
    n_rows = z.shape[0]
    h = (
        _alloc_ragged_rows(n_rows, width, device=z.device, dtype=z.dtype)
        if pad_ragged
        else torch.empty((n_rows, width), device=z.device, dtype=z.dtype)
    )
    if n_rows > 0:
        _sonic_glu_fwd_kernel[(triton.cdiv(n_rows, _FWD_GLU_ROWS),)](
            z,
            h,
            n_rows,
            width,
            combine.alpha,
            combine.limit,
            ACTIVATION=combine.activation,
            CLAMP_ACTIVATED=combine.clamp_activated,
            UP_PLUS_ONE=combine.up_plus_one,
            BLOCK_I=_block_i_for_width(width),
            ROWS=_FWD_GLU_ROWS,
            num_warps=4,
        )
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
    alloc = (
        _alloc_ragged_rows
        if pad_ragged
        else lambda r, c, device, dtype: torch.empty((r, c), device=device, dtype=dtype)
    )
    dz = (
        alloc(n_rows, two_width, device=z.device, dtype=z.dtype)
        if compute_dz
        else torch.empty(0, device=z.device, dtype=z.dtype)
    )
    h_weighted = (
        alloc(n_rows, width, device=z.device, dtype=z.dtype)
        if compute_h_weighted
        else torch.empty(0, device=z.device, dtype=z.dtype)
    )
    grad_w = (
        torch.empty((n_rows,), device=z.device, dtype=weights.dtype)
        if compute_grad_w
        else torch.empty(0, device=z.device, dtype=weights.dtype)
    )

    if n_rows > 0:
        _sonic_glu_bwd_grad_w_kernel[(n_rows,)](
            z,
            dh_unweighted,
            weights,
            dz,
            h_weighted,
            grad_w,
            n_rows,
            width,
            combine.alpha,
            combine.limit,
            COMPUTE_GRAD_W=compute_grad_w,
            COMPUTE_H_WEIGHTED=compute_h_weighted,
            COMPUTE_DZ=compute_dz,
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
    ) -> torch.Tensor:
        offs_i32 = offs.to(torch.int32)
        n_sorted = sorted_token_idx.shape[0]
        ctx.combine = combine
        ctx.n_sorted = n_sorted
        use_quack = n_sorted > 0 and _use_quack_gather(recv_x, gate_up_proj, down_proj)
        ctx.use_quack = use_quack

        if n_sorted == 0:
            ctx.save_for_backward(
                recv_x, None, gate_up_proj, down_proj, offs_i32, sorted_token_idx, sorted_weights, inv_map
            )
            return torch.zeros((inv_map.shape[0], down_proj.shape[-1]), device=recv_x.device, dtype=recv_x.dtype)

        if use_quack:
            recv_x = recv_x.contiguous()
            gate_up_proj = gate_up_proj.contiguous()
            down_proj = down_proj.contiguous()
            cu_seqlens = _make_cu_seqlens(offs_i32)
            sorted_idx_i32 = _make_padded_a_idx(sorted_token_idx)
            z = torch.empty((n_sorted, gate_up_proj.shape[-1]), device=recv_x.device, dtype=recv_x.dtype)
            _quack_run_role(
                "fwd_w1",
                recv_x,
                gate_up_proj.transpose(-2, -1),
                z,
                cu_seqlens_m=cu_seqlens,
                a_idx=sorted_idx_i32,
            )
            h = _sonic_glu_fwd(z, combine, pad_ragged=True)
            y = torch.empty((n_sorted, down_proj.shape[-1]), device=recv_x.device, dtype=recv_x.dtype)
            _quack_run_role("fwd_w2", h, down_proj.transpose(-2, -1), y, cu_seqlens_m=cu_seqlens)
            del h
            out = gather_reduce_rows(y, inv_map, sorted_weights)
            del y
            ctx.save_for_backward(
                recv_x, z, gate_up_proj, down_proj, cu_seqlens, sorted_idx_i32, sorted_weights, inv_map
            )
            return out

        x_sorted = recv_x.index_select(0, sorted_token_idx)
        z = _grouped_mm_forward(x_sorted, gate_up_proj, offs_i32)
        del x_sorted
        h = _sonic_glu_fwd(z, combine)
        y = _grouped_mm_forward(h, down_proj, offs_i32)
        del h
        out = gather_reduce_rows(y, inv_map, sorted_weights)
        del y

        ctx.save_for_backward(recv_x, z, gate_up_proj, down_proj, offs_i32, sorted_token_idx, sorted_weights, inv_map)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        recv_x, z, gate_up_proj, down_proj, offs_or_cu, sorted_token_idx, sorted_weights, inv_map = ctx.saved_tensors
        needs_x, needs_w1, needs_w2, _, _, needs_w = ctx.needs_input_grad[:6]

        if ctx.n_sorted == 0:
            dx = torch.zeros_like(recv_x) if needs_x else None
            dw1 = torch.zeros_like(gate_up_proj) if needs_w1 else None
            dw2 = torch.zeros_like(down_proj) if needs_w2 else None
            dw = torch.zeros_like(sorted_weights) if needs_w else None
            return dx, dw1, dw2, None, None, dw, None, None

        if not (needs_x or needs_w1 or needs_w2 or needs_w):
            return None, None, None, None, None, None, None, None

        combine = ctx.combine
        dx = dw1 = dw2 = dw = None
        needs_upstream = needs_x or needs_w1

        if ctx.use_quack:
            cu_seqlens = offs_or_cu
            grad_out = grad_out.to(down_proj.dtype).contiguous()
            n_sorted = ctx.n_sorted

            if needs_upstream or needs_w:
                dh_unweighted = torch.empty(
                    (n_sorted, down_proj.shape[-2]), device=grad_out.device, dtype=grad_out.dtype
                )
                _quack_run_role(
                    "bwd_dh",
                    grad_out,
                    down_proj,
                    dh_unweighted,
                    cu_seqlens_m=cu_seqlens,
                    a_idx=sorted_token_idx,
                )
                dz, h_weighted, grad_w = _sonic_glu_bwd_grad_w(
                    z,
                    dh_unweighted,
                    sorted_weights,
                    combine,
                    compute_grad_w=needs_w,
                    compute_h_weighted=needs_w2,
                    compute_dz=needs_upstream,
                    pad_ragged=True,
                )
                del dh_unweighted
                if needs_w:
                    dw = grad_w.to(sorted_weights.dtype)
            else:
                h_weighted = _alloc_ragged_rows(n_sorted, down_proj.shape[-2], device=z.device, dtype=z.dtype)
                h_weighted.copy_(_sonic_glu_fwd(z, combine) * sorted_weights.unsqueeze(-1).to(z.dtype))
                dz = None

            if needs_w2:
                dw2 = torch.empty_like(down_proj)
                _quack_run_role(
                    "bwd_dw2",
                    grad_out.transpose(0, 1),
                    h_weighted.transpose(0, 1),
                    dw2.transpose(-2, -1),
                    cu_seqlens_k=cu_seqlens,
                    a_idx=sorted_token_idx,
                )
            del h_weighted

            if needs_w1:
                dw1 = torch.empty_like(gate_up_proj)
                _quack_run_role(
                    "bwd_dw1",
                    recv_x.transpose(0, 1),
                    dz.transpose(0, 1),
                    dw1,
                    cu_seqlens_k=cu_seqlens,
                    a_idx=sorted_token_idx,
                )

            if needs_x:
                dx_sorted = torch.empty((n_sorted, recv_x.shape[-1]), device=recv_x.device, dtype=dz.dtype)
                _quack_run_role("bwd_dx", dz, gate_up_proj, dx_sorted, cu_seqlens_m=cu_seqlens)
                del dz
                dx = gather_reduce_rows(dx_sorted, inv_map).to(recv_x.dtype)
                del dx_sorted

            return dx, dw1, dw2, None, None, dw, None, None

        offs_i32 = offs_or_cu
        grad_out = grad_out.to(down_proj.dtype)
        # Materialize broadcast gradients (e.g. .sum().backward()) while leaving DeepEP row-strided buffers in place.
        if grad_out.stride(-1) != 1 or any(stride == 0 for stride in grad_out.stride()):
            grad_out = grad_out.contiguous()

        dy_gathered = grad_out.index_select(0, sorted_token_idx)

        if needs_upstream or needs_w:
            dh_unweighted = _grouped_mm_forward(dy_gathered, down_proj.transpose(-2, -1), offs_i32)
            dz, h_weighted, grad_w = _sonic_glu_bwd_grad_w(
                z,
                dh_unweighted,
                sorted_weights,
                combine,
                compute_grad_w=needs_w,
                compute_h_weighted=needs_w2,
                compute_dz=needs_upstream,
            )
            del dh_unweighted
            if needs_w:
                dw = grad_w.to(sorted_weights.dtype)
        else:
            # Only W2 needs a gradient: skip the W2^T GEMM and weight h directly.
            h_weighted = combine.packed(z) * sorted_weights.unsqueeze(-1).to(z.dtype)
            dz = None

        if needs_w2:
            dw2 = _grouped_mm_wgrad(h_weighted, dy_gathered, offs_i32)
        del dy_gathered, h_weighted

        if needs_w1:
            x_sorted = recv_x.index_select(0, sorted_token_idx)
            dw1 = _grouped_mm_wgrad(x_sorted, dz, offs_i32)
            del x_sorted

        if needs_x:
            dx_sorted = _grouped_mm_forward(dz, gate_up_proj.transpose(-2, -1), offs_i32)
            del dz
            dx = gather_reduce_rows(dx_sorted, inv_map).to(recv_x.dtype)
            del dx_sorted

        return dx, dw1, dw2, None, None, dw, None, None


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
) -> torch.Tensor:
    """Run the SonicMoE expert FFN over expert-sorted routing metadata from ``sort_routing_by_expert``."""
    if not isinstance(combine, GluCombine) or combine.activation not in _SUPPORTED_ACTIVATION_IDS:
        raise ValueError(f"sonic_moe_ffn requires a supported GluCombine, got {combine!r}")
    # Match recv_x's dtype so Triton compiles one binary regardless of whether the router passed fp32 or bf16 weights.
    weights = sorted_weights.to(recv_x.dtype)
    return _SonicMoEFunction.apply(recv_x, gate_up_proj, down_proj, offs, sorted_token_idx, weights, inv_map, combine)


def warm_sonic_moe_kernels(
    experts_per_rank: int,
    hidden: int,
    intermediate: int,
    top_k: int,
    combine: GluCombine,
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    """Precompile every SonicMoE forward and backward kernel before the first DeepEP dispatch so no rank compiles
    mid-step. Covers small- and large-tile grouped GEMMs, weight-grad on/off and DeepEP-strided gradients."""
    if device.type != "cuda" or not is_sonic_moe_supported(device, dtype, combine):
        return
    with (
        torch.inference_mode(False),
        torch.enable_grad(),
        torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
    ):
        gate_up_w = torch.zeros(
            (experts_per_rank, hidden, 2 * intermediate), device=device, dtype=dtype, requires_grad=True
        )
        down_w = torch.zeros((experts_per_rank, intermediate, hidden), device=device, dtype=dtype, requires_grad=True)
        for rows_per_expert in (_WARMUP_ROWS_SMALL, _WARMUP_ROWS_LARGE):
            n_sorted = experts_per_rank * rows_per_expert
            n_tokens = max(1, (n_sorted + top_k - 1) // top_k)
            sorted_token_idx = (torch.arange(n_sorted, device=device, dtype=torch.long) // top_k).clamp(
                max=n_tokens - 1
            )
            inv_map = build_inv_map(sorted_token_idx, n_tokens, top_k)
            offs = torch.arange(1, experts_per_rank + 1, device=device, dtype=torch.int32) * rows_per_expert
            for weight_grad in (True, False):
                recv_x = torch.zeros((n_tokens, hidden), device=device, dtype=dtype, requires_grad=True)
                weights = torch.zeros((n_sorted,), device=device, dtype=dtype, requires_grad=weight_grad)
                out = sonic_moe_ffn(recv_x, gate_up_w, down_w, offs, sorted_token_idx, weights, inv_map, combine)
                strided_grad = torch.zeros((n_tokens, hidden + _WARMUP_STRIDE_PAD), device=device, dtype=dtype)[
                    :, :hidden
                ]
                targets = [recv_x, gate_up_w, down_w, *([weights] if weight_grad else [])]
                torch.autograd.grad(out, targets, grad_outputs=strided_grad, allow_unused=True)
        # Precompile the very-large-M fwd_w1 tier (sw=1) using a tiny tensor since Quack plans are shape-independent.
        if _use_quack_gather(recv_x, gate_up_w, down_w):
            small_cu = _make_cu_seqlens(
                torch.arange(1, experts_per_rank + 1, device=device, dtype=torch.int32) * _WARMUP_ROWS_SMALL
            )
            small_idx = _make_padded_a_idx(torch.zeros((experts_per_rank,), device=device, dtype=torch.long))
            small_z = torch.empty((experts_per_rank, 2 * intermediate), device=device, dtype=dtype)
            _quack_run_role(
                "fwd_w1",
                torch.zeros((max(2, experts_per_rank), hidden), device=device, dtype=dtype),
                gate_up_w.transpose(-2, -1),
                small_z,
                cu_seqlens_m=small_cu,
                a_idx=small_idx,
                tier_override=2,
            )
