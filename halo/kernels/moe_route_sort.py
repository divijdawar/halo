"""Expert-sorted routing for the grouped-GEMM MoE compute. On CUDA a counting sort in three Triton launches, sized by
the dispatch's host-side receive counts or, at ``ep_size`` 1, by every slot; off CUDA the torch construction."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.kernels.histogram import sync_free_bincount
from halo.kernels.moe_permute import build_inv_map

# Whole rows of the padded top_k, so every slot of a row lands in the one program that builds its ``inv_map``.
_BLOCK_SLOTS = 1024
_LANE_BITS = (_BLOCK_SLOTS - 1).bit_length()
# Elements of one scan tile, blocks x padded local experts.
_SCAN_TILE = 2048
_GATHER_BLOCK = 1024
RECEIVE_COUNTS_DISAGREE = "DeepEP receive counts disagree with the received expert ids"
# At ep_size 1 no dispatch pads, so an id outside the local range came from the routing itself.
NONLOCAL_EXPERT_ID_MESSAGE = (
    "An expert id outside the local experts at ep_size 1, where the routing hands over only local ids"
)


@triton.jit
def _block_slots(experts_ptr, n_rows, n_local, TOP_K: tl.constexpr, K_PAD: tl.constexpr, ROWS: tl.constexpr):
    # This program's ROWS rows as ROWS * K_PAD lanes in slot order; lanes past TOP_K or the last row hold no slot.
    lane = tl.arange(0, ROWS * K_PAD)
    row = tl.program_id(0).to(tl.int64) * ROWS + lane // K_PAD
    k = lane % K_PAD
    exists = (row < n_rows) & (k < TOP_K)
    slot = row * TOP_K + k
    expert = tl.load(experts_ptr + slot, mask=exists, other=-1)
    local = exists & (expert >= 0) & (expert < n_local)
    return lane, slot, exists, expert, local


# The row, block and slot counts change every dispatch; see ``fused_glu._glu_fwd_kernel``.
@triton.jit(do_not_specialize=["n_rows"])
def _histogram_kernel(
    experts_ptr,
    hist_ptr,
    n_rows,
    n_local,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    ROWS: tl.constexpr,
    E_PAD: tl.constexpr,
):
    # hist[b, e] = the local slots of block b routed to expert e.
    _, _, _, expert, local = _block_slots(experts_ptr, n_rows, n_local, TOP_K, K_PAD, ROWS)
    counts = tl.histogram(tl.where(local, expert, 0).to(tl.int32), E_PAD, mask=local)
    tl.store(hist_ptr + tl.program_id(0).to(tl.int64) * E_PAD + tl.arange(0, E_PAD), counts)


@triton.jit(do_not_specialize=["n_blocks", "n_valid"])
def _scan_kernel(
    hist_ptr, cu_seqlens_ptr, shift_ptr, ok_ptr, n_blocks, n_local, n_valid, E_PAD: tl.constexpr, CHUNK: tl.constexpr
):
    # cu_seqlens[0] = 0; cu_seqlens[1 + e] = the end of expert e's group (offs[e]), summed over all blocks.
    # shift[b, e] = where block b's first expert-e slot lands, minus that slot's position in the block's sorted order.
    # ok = the local slots number n_valid, the host count that sized the outputs.
    e = tl.arange(0, E_PAD)
    totals = tl.zeros((E_PAD,), dtype=tl.int32)
    for b0 in range(0, n_blocks, CHUNK):
        b = b0 + tl.arange(0, CHUNK)
        h = tl.load(hist_ptr + b[:, None] * E_PAD + e[None, :], mask=(b < n_blocks)[:, None], other=0)
        totals += tl.sum(h, axis=0)
    end = tl.cumsum(totals, axis=0)
    tl.store(cu_seqlens_ptr, tl.zeros((), dtype=tl.int32))
    tl.store(cu_seqlens_ptr + 1 + e, end, mask=e < n_local)
    running = end - totals
    for b0 in range(0, n_blocks, CHUNK):
        b = b0 + tl.arange(0, CHUNK)
        tile = b[:, None] * E_PAD + e[None, :]
        in_range = (b < n_blocks)[:, None]
        h = tl.load(hist_ptr + tile, mask=in_range, other=0)
        block_start = running[None, :] + tl.cumsum(h, axis=0) - h
        first_in_block = tl.cumsum(h, axis=1) - h
        tl.store(shift_ptr + tile, block_start - first_in_block, mask=in_range)
        running += tl.sum(h, axis=0)
    tl.store(ok_ptr, (tl.sum(totals, axis=0) == n_valid).to(tl.int32))


@triton.jit(do_not_specialize=["n_rows", "n_valid", "tail_pad"])
def _place_kernel(
    experts_ptr,
    weights_ptr,
    shift_ptr,
    dest_ptr,
    sorted_token_ptr,
    sorted_weight_ptr,
    sorted_expert_ptr,
    inv_map_ptr,
    n_rows,
    n_local,
    n_valid,
    tail_pad,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    ROWS: tl.constexpr,
    E_PAD: tl.constexpr,
    LANE_BITS: tl.constexpr,
):
    lane, slot, exists, expert, local = _block_slots(experts_ptr, n_rows, n_local, TOP_K, K_PAD, ROWS)
    pid = tl.program_id(0).to(tl.int64)
    # The block's slots by expert, in slot order within one: (expert, lane) packed in one int64 and sorted, the
    # non-local slots keyed past every expert. A sorted lane's position is its index ``lane``.
    key = tl.where(local, expert, n_local).to(tl.int64)
    packed = tl.sort((key << LANE_BITS) | lane.to(tl.int64))
    s_key = packed >> LANE_BITS
    s_lane = packed - (s_key << LANE_BITS)
    s_local = s_key < n_local
    shift = tl.load(shift_ptr + pid * E_PAD + s_key, mask=s_local, other=0).to(tl.int64)
    s_dest = tl.where(s_local, shift + lane, n_valid)
    s_row = pid * ROWS + s_lane // K_PAD
    s_slot = s_row * TOP_K + s_lane % K_PAD
    tl.store(sorted_token_ptr + s_dest, s_row.to(sorted_token_ptr.dtype.element_ty), mask=s_local)
    w_val = tl.load(weights_ptr + s_slot, mask=s_local)
    tl.store(sorted_weight_ptr + s_dest, w_val.to(sorted_weight_ptr.dtype.element_ty), mask=s_local)
    tl.store(sorted_expert_ptr + s_dest, s_key, mask=s_local)
    if pid == 0:
        n_valid64 = tl.zeros((), dtype=tl.int64) + n_valid
        for t0 in range(0, tail_pad, 256):
            t = t0 + tl.arange(0, 256)
            tl.store(
                sorted_token_ptr + n_valid64 + t,
                tl.zeros((256,), dtype=sorted_token_ptr.dtype.element_ty),
                mask=t < tail_pad,
            )
    # Back in slot order by a sort on the lane (every lane distinct), then each row's sorted positions ascending, its
    # non-local slots last as the sentinel n_valid.
    dest = tl.sort((s_lane << 32) | s_dest) - (lane.to(tl.int64) << 32)
    tl.store(dest_ptr + slot, dest.to(tl.int32), mask=exists)
    row_dest = tl.sort(tl.reshape(dest, ROWS, K_PAD), dim=1)
    tl.store(inv_map_ptr + tl.reshape(slot, ROWS, K_PAD), row_dest, mask=tl.reshape(exists, ROWS, K_PAD))


@triton.jit(do_not_specialize=["n_slots", "n_valid"])
def _gather_grad_weights_kernel(grad_sorted_ptr, dest_ptr, grad_out_ptr, n_slots, n_valid, BLOCK: tl.constexpr):
    """Gather each slot's weight gradient from its sorted index in one launch (non-local sentinels get 0)."""
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    in_bounds = offs < n_slots
    d = tl.load(dest_ptr + offs, mask=in_bounds, other=-1).to(tl.int64)
    valid = in_bounds & (d >= 0) & (d < n_valid)
    val = tl.load(grad_sorted_ptr + d, mask=valid, other=0.0)
    tl.store(grad_out_ptr + offs, val.to(grad_out_ptr.dtype.element_ty), mask=in_bounds)


class _CountingSort(torch.autograd.Function):
    """Only the gate weights carry a gradient, each slot's read back at its sorted position."""

    @staticmethod
    def forward(
        ctx,
        weights: torch.Tensor,
        experts: torch.Tensor,
        num_local_experts: int,
        counts: tuple[int, ...] | None,
        weight_dtype: torch.dtype | None = None,
        idx_tail_pad: int = 0,
    ):
        if idx_tail_pad < 0:
            raise ValueError(f"idx_tail_pad must be >= 0, got {idx_tail_pad}")
        n_rows, top_k = experts.shape
        device = experts.device
        k_pad = triton.next_power_of_2(top_k)
        rows = _BLOCK_SLOTS // k_pad
        e_pad = triton.next_power_of_2(num_local_experts)
        n_blocks = triton.cdiv(n_rows, rows)
        n_valid = n_rows * top_k if counts is None else sum(counts)
        experts, weights = experts.contiguous(), weights.contiguous()
        out_w_dtype = weights.dtype if weight_dtype is None else weight_dtype
        idx_dtype = torch.int32 if idx_tail_pad > 0 else torch.long

        hist = torch.empty((n_blocks, e_pad), dtype=torch.int32, device=device)
        shift = torch.empty_like(hist)
        cu_seqlens = torch.empty(num_local_experts + 1, dtype=torch.int32, device=device)
        ok = torch.empty(1, dtype=torch.int32, device=device)
        dest = torch.empty(n_rows * top_k, dtype=torch.int32, device=device)
        sorted_token_buf = torch.empty(n_valid + idx_tail_pad, dtype=idx_dtype, device=device)
        sorted_token_idx = sorted_token_buf[:n_valid]
        sorted_weights = torch.empty(n_valid, dtype=out_w_dtype, device=device)
        sorted_expert_ids = torch.empty(n_valid, dtype=experts.dtype, device=device)
        inv_map = torch.empty((n_rows, top_k), dtype=torch.long, device=device)
        block = {"TOP_K": top_k, "K_PAD": k_pad, "ROWS": rows, "E_PAD": e_pad}
        _histogram_kernel[(n_blocks,)](experts, hist, n_rows, num_local_experts, **block)
        _scan_kernel[(1,)](
            hist,
            cu_seqlens,
            shift,
            ok,
            n_blocks,
            num_local_experts,
            n_valid,
            E_PAD=e_pad,
            CHUNK=max(1, _SCAN_TILE // e_pad),
        )
        # Before the placement, as a wrong total would write past the outputs the counts sized or leave them short.
        torch._assert_async(ok, NONLOCAL_EXPERT_ID_MESSAGE if counts is None else RECEIVE_COUNTS_DISAGREE)
        _place_kernel[(n_blocks,)](
            experts,
            weights,
            shift,
            dest,
            sorted_token_idx,
            sorted_weights,
            sorted_expert_ids,
            inv_map,
            n_rows,
            num_local_experts,
            n_valid,
            idx_tail_pad,
            LANE_BITS=_LANE_BITS,
            **block,
        )
        ctx.save_for_backward(dest)
        ctx.weights_shape = weights.shape
        ctx.weights_dtype = weights.dtype
        ctx.n_valid = n_valid
        ctx.mark_non_differentiable(sorted_token_idx, sorted_expert_ids, cu_seqlens, inv_map)
        # The integer outputs take no gradient; materialized, each would cost a zero-fill in every backward.
        ctx.set_materialize_grads(False)
        return sorted_token_idx, sorted_weights, sorted_expert_ids, cu_seqlens, inv_map

    @staticmethod
    def backward(ctx, _token_grad, sorted_weights_grad, _expert_grad, _cu_grad, _inv_map_grad):
        if sorted_weights_grad is None:
            return None, None, None, None, None, None
        (dest,) = ctx.saved_tensors
        if dest.is_cuda:
            n_slots = dest.numel()
            grad = torch.empty((n_slots,), dtype=ctx.weights_dtype, device=dest.device)
            if n_slots > 0:
                src = (
                    sorted_weights_grad.contiguous()
                    if ctx.n_valid > 0
                    else torch.empty((1,), dtype=sorted_weights_grad.dtype, device=dest.device)
                )
                _gather_grad_weights_kernel[(triton.cdiv(n_slots, _GATHER_BLOCK),)](
                    src, dest, grad, n_slots, ctx.n_valid, BLOCK=_GATHER_BLOCK
                )
            return grad.view(ctx.weights_shape), None, None, None, None, None
        # Off CUDA (including TRITON_INTERPRET=1 CPU tests): pad one zero sentinel at n_valid and gather.
        grad_in = (
            sorted_weights_grad
            if sorted_weights_grad.dtype == ctx.weights_dtype
            else sorted_weights_grad.to(ctx.weights_dtype)
        )
        grad = F.pad(grad_in, (0, 1)).gather(0, dest)
        return grad.view(ctx.weights_shape), None, None, None, None, None


# Eager under torch.compile, as its kernels are already fused and, traced, the host counts would become graph inputs
# that change every step.
@torch.compiler.disable
def _counting_sort(
    experts: torch.Tensor, weights: torch.Tensor, num_local_experts: int, counts: tuple[int, ...] | None
):
    sorted_token_idx, sorted_weights, sorted_expert_ids, cu_seqlens, inv_map = _CountingSort.apply(
        weights, experts, num_local_experts, counts, None, 0
    )
    return sorted_token_idx, sorted_weights, sorted_expert_ids, cu_seqlens[1:], inv_map


@torch.compiler.disable
def _counting_sort_for_sonic(
    experts: torch.Tensor,
    weights: torch.Tensor,
    num_local_experts: int,
    counts: tuple[int, ...] | None,
    weight_dtype: torch.dtype,
    idx_tail_pad: int,
):
    sorted_token_idx, sorted_weights, _, cu_seqlens, inv_map = _CountingSort.apply(
        weights, experts, num_local_experts, counts, weight_dtype, idx_tail_pad
    )
    return sorted_token_idx, sorted_weights, cu_seqlens, inv_map


def _argsort_routing(
    experts: torch.Tensor, weights: torch.Tensor, num_local_experts: int, counts: tuple[int, ...] | None
):
    """``counts`` sizes the compaction, None when every id is local."""
    n_rows, top_k = experts.shape
    flat_experts = experts.reshape(-1)
    flat_weights = weights.reshape(-1)
    flat_token_idx = torch.arange(n_rows, device=experts.device).unsqueeze(1).expand(-1, top_k).reshape(-1)
    valid = (flat_experts >= 0) & (flat_experts < num_local_experts)
    if counts is None:
        # An id outside the range would be sorted in as an expert of its own, misaligning the groups.
        torch._assert_async(valid.all(), NONLOCAL_EXPERT_ID_MESSAGE)
    else:
        num_valid = sum(counts)
        # A count that disagrees with the received ids would silently truncate or -1-pad the compaction.
        torch._assert_async(valid.sum() == num_valid, RECEIVE_COUNTS_DISAGREE)
        valid_idx = torch.nonzero_static(valid, size=num_valid).squeeze(1)
        flat_experts = flat_experts[valid_idx]
        flat_weights = flat_weights[valid_idx]
        flat_token_idx = flat_token_idx[valid_idx]
    order = torch.argsort(flat_experts, stable=True)
    sorted_expert_ids = flat_experts[order]
    sorted_token_idx = flat_token_idx[order]
    # unique_consecutive(return_counts=True) would size its output from the run count.
    offs = torch.cumsum(sync_free_bincount(sorted_expert_ids, num_local_experts, dtype=torch.long), 0).to(torch.int32)
    inv_map = build_inv_map(sorted_token_idx, n_rows, top_k)
    return sorted_token_idx, flat_weights[order], sorted_expert_ids, offs, inv_map


def sort_routing_by_expert(
    experts: torch.Tensor, weights: torch.Tensor, num_local_experts: int, counts: tuple[int, ...] | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Each local expert's slots in slot order, ids outside ``[0, num_local_experts)`` (DeepEP's ``-1``) dropped,
    ``offs`` the int32 group ends. ``counts[e]`` is the host-side slot count of expert ``e``, None when every id is
    local; a size that disagrees with the ids trips a device-side assert. On CUDA nothing is read back and the kernels
    take only unspecialized launch scalars, so one compile serves every receive, where the torch argsort picks kernels
    by slot count. A per-sort copy of the counts would stage through a pinned host block and grow the pinned pool. Both
    paths return the same integers in the same order."""
    if counts is not None and len(counts) != num_local_experts:
        raise ValueError(f"{len(counts)} receive counts for {num_local_experts} local experts")
    if experts.is_cuda:
        return _counting_sort(experts, weights, num_local_experts, counts)
    return _argsort_routing(experts, weights, num_local_experts, counts)


def sort_routing_for_sonic_moe(
    experts: torch.Tensor,
    weights: torch.Tensor,
    num_local_experts: int,
    counts: tuple[int, ...] | None,
    *,
    weight_dtype: torch.dtype,
    idx_tail_pad: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Expert-sorted routing fused directly into SonicMoE's ready-to-consume ``(sorted_token_idx, sorted_weights,
    cu_seqlens, inv_map)``: avoids the separate ``F.pad(offs)``, ``sorted_weights.to(bf16)`` fwd+bwd casts, and
    ``_build_padded_a_idx`` int32 copy+zero launches."""
    if counts is not None and len(counts) != num_local_experts:
        raise ValueError(f"{len(counts)} receive counts for {num_local_experts} local experts")
    if experts.is_cuda:
        return _counting_sort_for_sonic(experts, weights, num_local_experts, counts, weight_dtype, idx_tail_pad)
    sorted_token_idx, sorted_weights, _, offs, inv_map = _argsort_routing(experts, weights, num_local_experts, counts)
    cu_seqlens = F.pad(offs, (1, 0))
    if idx_tail_pad > 0:
        n_valid = sorted_token_idx.shape[0]
        buf = torch.zeros((n_valid + idx_tail_pad,), dtype=torch.int32, device=sorted_token_idx.device)
        buf[:n_valid].copy_(sorted_token_idx)
        sorted_token_idx = buf[:n_valid]
    return sorted_token_idx, sorted_weights.to(weight_dtype), cu_seqlens, inv_map


def warm_route_sort_kernels(top_k: int, num_local_experts: int, device: torch.device) -> None:
    """Sort one synthetic receive forward and backward with grad enabled; one call covers every receive size, with
    counts or without. The ids and weights carry the dtypes the expert compute is handed: int64 (DeepEP's
    ``topk_idx_t``, the routers' top-k) and fp32 (DeepEP's, and every family's routing casts to it)."""
    experts = torch.zeros((1, top_k), dtype=torch.long, device=device)
    weights = torch.zeros((1, top_k), dtype=torch.float32, device=device, requires_grad=True)
    counts = (top_k,) + (0,) * (num_local_experts - 1)
    sorted_weights = sort_routing_by_expert(experts, weights, num_local_experts, counts)[1]
    torch.autograd.grad(sorted_weights.sum(), weights)


def warm_sonic_route_sort_kernels(
    top_k: int,
    num_local_experts: int,
    device: torch.device,
    *,
    weight_dtype: torch.dtype,
    idx_tail_pad: int = 0,
) -> None:
    """Precompile the fused SonicMoE route-sort variant (``bf16`` sorted weights + padded ``int32`` indices)."""
    experts = torch.zeros((1, top_k), dtype=torch.long, device=device)
    weights = torch.zeros((1, top_k), dtype=torch.float32, device=device, requires_grad=True)
    counts = (top_k,) + (0,) * (num_local_experts - 1)
    sonic_weights = sort_routing_for_sonic_moe(
        experts,
        weights,
        num_local_experts,
        counts,
        weight_dtype=weight_dtype,
        idx_tail_pad=idx_tail_pad,
    )[1]
    torch.autograd.grad(sonic_weights.sum(), weights)
