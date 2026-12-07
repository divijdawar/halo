"""Memory-efficient SonicMoE expert FFN kernels: fused grouped GEMM, GLU activation and adjoint router-weight backward.

Avoids saving ``sorted_tokens``, ``act_out`` and ``expert_out`` between forward and backward by recomputing the
activation in registers inside the backward kernel and using ``<dY @ W2^T, h>`` for the routing-weight gradient.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

from halo.env import env_flag
from halo.hardware import supports_grouped_mm
from halo.kernels.fused_glu import GluCombine
from halo.kernels.grouped_mm import GROUPED_MM_SMALL_TILE_DIM
from halo.kernels.moe_permute import build_inv_map, gather_reduce_rows

_SUPPORTED_DTYPES = frozenset({torch.bfloat16, torch.float16})
_SUPPORTED_ACTIVATION_IDS = frozenset({0, 1, 2})

# torch's tanh-GELU: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + k * x^3))).
_GELU_SQRT_2_OVER_PI = tl.constexpr(0.7978845608028654)
_GELU_TANH_COEFF = tl.constexpr(0.044715)
_BLOCK_I_MAX = 1024
_BLOCK_I_MIN = 16
_WARMUP_ROWS_SMALL = 1
_WARMUP_STRIDE_PAD = 64


@triton.jit
def _gelu_tanh_terms(gate):
    """tanh-GELU of ``gate``, and the tanh reused by its derivative."""
    tanh_inner = tanh(_GELU_SQRT_2_OVER_PI * (gate + _GELU_TANH_COEFF * gate * gate * gate))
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


# Runtime row count and output-enable flags stay unspecialized so one binary compiled at warmup serves every
# dispatch size and requires_grad combination without mid-step recompiles; ``width`` stays specialized so contiguous
# row indexing (``row * width`` / ``row * (2 * width)``) keeps 128-bit vector loads/stores.
@triton.jit(
    do_not_specialize=[
        "n_rows",
        "compute_grad_w",
        "compute_h_weighted",
        "compute_dz",
    ]
)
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
    compute_grad_w,
    compute_h_weighted,
    compute_dz,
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
    dot = tl.zeros((BLOCK_I,), dtype=tl.float32)
    row_z = row * (2 * width)
    row_h = row * width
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
            if compute_dz:
                dh = dh_unw * weight
                dgate = dh * up * (sigmoid * (1.0 + gate * (1.0 - sigmoid)))
                dup = dh * activated
                tl.store(dz_ptr + row_z + cols, dgate, mask=mask)
                tl.store(dz_ptr + row_z + width + cols, dup, mask=mask)
        elif ACTIVATION == 1:
            activated, tanh_inner = _gelu_tanh_terms(gate)
            h = activated * up
            if compute_dz:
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
            if compute_dz:
                dh = dh_unw * weight
                dglu = s + gate_a * alpha * s * (1.0 - s)
                up_in = tl.where((up >= -limit) & (up <= limit), 1.0, 0.0)
                gate_in = tl.where(glu <= limit, 1.0, 0.0) if CLAMP_ACTIVATED else tl.where(gate <= limit, 1.0, 0.0)
                dgate = dh * up_g * dglu * gate_in
                dup = dh * activated * up_in
                tl.store(dz_ptr + row_z + cols, dgate, mask=mask)
                tl.store(dz_ptr + row_z + width + cols, dup, mask=mask)
        if compute_grad_w:
            dot += tl.where(mask, dh_unw * h, 0.0)
        if compute_h_weighted:
            tl.store(hw_ptr + row_h + cols, h * weight, mask=mask)
    if compute_grad_w:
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


def _sonic_glu_bwd_grad_w(
    z: torch.Tensor,
    dh_unweighted: torch.Tensor,
    weights: torch.Tensor,
    combine: GluCombine,
    *,
    compute_grad_w: bool,
    compute_h_weighted: bool,
    compute_dz: bool,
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
    dz = (
        torch.empty((n_rows, two_width), device=z.device, dtype=z.dtype)
        if compute_dz
        else torch.empty(0, device=z.device, dtype=z.dtype)
    )
    h_weighted = (
        torch.empty((n_rows, width), device=z.device, dtype=z.dtype)
        if compute_h_weighted
        else torch.empty(0, device=z.device, dtype=z.dtype)
    )
    grad_w = (
        torch.empty((n_rows,), device=z.device, dtype=torch.float32)
        if compute_grad_w
        else torch.empty(0, device=z.device, dtype=torch.float32)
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
            int(compute_grad_w),
            int(compute_h_weighted),
            int(compute_dz),
            ACTIVATION=combine.activation,
            CLAMP_ACTIVATED=combine.clamp_activated,
            UP_PLUS_ONE=combine.up_plus_one,
            BLOCK_I=_block_i_for_width(width),
        )
    return (
        dz if compute_dz else None,
        h_weighted if compute_h_weighted else None,
        grad_w if compute_grad_w else None,
    )


class _SonicMoEFunction(torch.autograd.Function):
    """Fused MoE forward and memory-efficient SonicMoE backward saving only ``recv_x`` and ``gate_up``."""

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

        if n_sorted == 0:
            ctx.save_for_backward(
                recv_x, None, gate_up_proj, down_proj, offs_i32, sorted_token_idx, sorted_weights, inv_map
            )
            return torch.zeros((inv_map.shape[0], down_proj.shape[-1]), device=recv_x.device, dtype=recv_x.dtype)

        x_sorted = recv_x.index_select(0, sorted_token_idx)
        z = _grouped_mm_forward(x_sorted, gate_up_proj, offs_i32)
        del x_sorted
        h = combine.packed(z)
        y = _grouped_mm_forward(h, down_proj, offs_i32)
        del h
        out = gather_reduce_rows(y, inv_map, sorted_weights)
        del y

        ctx.save_for_backward(recv_x, z, gate_up_proj, down_proj, offs_i32, sorted_token_idx, sorted_weights, inv_map)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        recv_x, z, gate_up_proj, down_proj, offs_i32, sorted_token_idx, sorted_weights, inv_map = ctx.saved_tensors
        needs_x, needs_w1, needs_w2, _, _, needs_w = ctx.needs_input_grad[:6]

        if ctx.n_sorted == 0:
            dx = torch.zeros_like(recv_x) if needs_x else None
            dw1 = torch.zeros_like(gate_up_proj) if needs_w1 else None
            dw2 = torch.zeros_like(down_proj) if needs_w2 else None
            dw = torch.zeros_like(sorted_weights) if needs_w else None
            return dx, dw1, dw2, None, None, dw, None, None

        if not (needs_x or needs_w1 or needs_w2 or needs_w):
            return None, None, None, None, None, None, None, None

        grad_out = grad_out.to(down_proj.dtype)
        # Materialize broadcast gradients (e.g. .sum().backward()) while leaving DeepEP row-strided buffers in place.
        if grad_out.stride(-1) != 1 or any(stride == 0 for stride in grad_out.stride()):
            grad_out = grad_out.contiguous()

        dy_gathered = grad_out.index_select(0, sorted_token_idx)
        combine = ctx.combine

        dx = dw1 = dw2 = dw = None
        needs_upstream = needs_x or needs_w1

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
        for rows_per_expert in (_WARMUP_ROWS_SMALL, GROUPED_MM_SMALL_TILE_DIM + 1):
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
