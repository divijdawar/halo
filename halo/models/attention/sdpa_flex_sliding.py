"""The ``sdpa_flex_sliding`` attention: masked causal layers on compiled FlexAttention, wide-head global layers on
chunked cuBLASLt + Triton attention (falling back to matmul attention or per-document mem-efficient attention for
non-half dtypes or opt-out), and the rest on ``sdpa``."""

from __future__ import annotations

import functools
import logging

import torch
import triton
import triton.language as tl
from torch.nn.attention.flex_attention import BlockMask, flex_attention
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.env import env_flag, env_pinned
from halo.hardware import is_blackwell_gpu
from halo.kernels.chunked_global_attention import (
    chunked_global_attention,
    effective_dtype,
    supports_chunked_global_attention,
    warm_chunked_global_attention_kernels,
)
from halo.kernels.fp32_matmul import bmm_fp32, to_autocast_dtype
from halo.log import warn_once
from halo.models.attention.backend_setup import (
    FA4_BWD_PACK_GQA_ENV,
    WARMUP_MIN_SEQ_LEN,
    fa4_bwd_pack_gqa_choices,
)
from halo.models.attention.gpt_oss_sinks import uses_gpt_oss_sinks
from halo.models.attention.layout import AttentionCall, attention_call, attention_calls, has_sliding_window_layers
from halo.models.attention.selection import (
    FLASH_MAX_HEAD_DIM,
    declared_model_class,
    effective_attn_implementation,
    flash_attention_deterministic,
    flash_kernel,
    has_attention_logit_softcap,
    has_head_dim_beyond_flash,
)

logger = logging.getLogger(__name__)

SDPA_FLEX_SLIDING = "sdpa_flex_sliding"

# A call carrying any of these keeps SDPA.
_SDPA_ONLY_KWARGS = ("s_aux", "softcap", "position_bias")

# Saved for backward per score: the fp32 softmax output and the 16-bit weights.
_SAVED_BYTES_PER_SCORE = 6
# 16 heads at 4,096 tokens per row; past it a global layer moves to mem-efficient SDPA.
MATMUL_GLOBAL_BUDGET_BYTES = 2 * 2**30

# Tuned on Gemma 4's head_dim-256 sliding layers on SM100+. A length-dependent choice would be a guard the compiled
# kernel recompiles on.
_SM100_SLIDING_KERNEL_OPTIONS = {
    "BLOCK_M": 128,
    "BLOCK_N": 64,
    "BLOCK_M1": 32,
    "BLOCK_N1": 64,
    "BLOCK_M2": 64,
    "BLOCK_N2": 32,
    "num_warps": 8,
    "num_stages": 2,
}
_TUNED_HEAD_DIM = 256

# FlexAttention's block-sparsity tile.
FLEX_TILE = 128
# The narrowest query/key or value head Inductor's FlexAttention kernel takes (``tl.dot``'s minimum); a narrower
# one keeps SDPA, as a head wider than FLASH_MAX_HEAD_DIM does.
FLEX_MIN_HEAD_DIM = 16
# Query rows of a dense mask reduced to key runs per pass, to bound the temporaries.
_INTERVAL_ROWS = 256
# Cap per-chunk element count across batch and key length (~4 MiB of int32 temporaries).
_INTERVAL_ELEMENTS = _INTERVAL_ROWS * 4096

# On the dense mask (empty for a mask SDPA serves), so every layer of a forward shares them and they are freed with it.
_PACKED_BLOCK_MASK_ATTR = "_flex_sliding_packed_block_mask"
_DOCUMENTS_ATTR = "_flex_sliding_documents"
_MASK_ANALYSIS_ATTR = "_flex_sliding_mask_analysis"
_MASK_ANALYZE_BLOCK_K = 2048
# Head widths FA4's SM100 dense causal kernel validates (used when ``FLEX_TILE < seq <= window`` on pure-causal masks).
_FA4_CAUSAL_HEAD_DIMS = (64, 128, 192, 256)
# ``custom_mask_type`` of the mem-efficient kernel: causal from each document's first query and key.
_CAUSAL_FROM_TOP_LEFT = 1

# Every call has one shape family per attention signature (one padded row, a block mask, autocast off, all
# inputs requiring grad or none), so it compiles twice, a training and a forward-only graph, both at warm-up.
_compiled_flex = torch.compile(flex_attention, dynamic=True)

# The deterministic-algorithms mode the warm-up compiled under, ``None`` in a process that ran none.
_warmed_deterministic: bool | None = None
# Set if FA4 dense-causal warm-up fails so no rank later attempts a mid-step JIT compile or hits the same error.
_fa4_warmup_failed: bool = False

_warned_unwarmed_calls: set[tuple] = set()


def _pad_to_tile(length: int) -> int:
    return -length % FLEX_TILE


@triton.jit(do_not_specialize=["batch", "q_len", "kv_len", "s_b", "s_q", "s_k"])
def _analyze_mask_batch_kernel(
    allowed_ptr,
    first_ptr,
    last_ptr,
    flags_ptr,
    batch,
    q_len,
    kv_len,
    s_b,
    s_q,
    s_k,
    BLOCK_K: tl.constexpr,
):
    """Scan every ``(b, q)`` row of a uint8 ``[B, Q, K]`` boolean mask in one launch to extract ``(first, last)``
    key bounds plus ``(is_contig, is_pure_causal, is_same_rows)`` flags."""
    q = tl.program_id(0)
    if q >= q_len:
        return
    z64 = tl.zeros((), dtype=tl.int64)
    z32 = tl.zeros((), dtype=tl.int32)
    q64 = z64 + q
    sb64 = z64 + s_b
    sq64 = z64 + s_q
    sk64 = z64 + s_k
    q_len64 = z64 + q_len
    kv_len_i32 = z32 + kv_len
    q_i32 = z32 + q

    all_contig = tl.full((), 1, dtype=tl.int32)
    all_causal = tl.where(q_len == kv_len, 1, 0).to(tl.int32)
    all_same = tl.full((), 1, dtype=tl.int32)
    f0 = tl.full((), 0, dtype=tl.int32)
    l0 = tl.full((), 0, dtype=tl.int32)

    for b in range(0, batch):
        b64 = z64 + b
        row_base = b64 * sb64 + q64 * sq64
        cnt = tl.full((), 0, dtype=tl.int32)
        lo = kv_len_i32
        hi = tl.full((), -1, dtype=tl.int32)
        for k0 in range(0, kv_len, BLOCK_K):
            ks = k0 + tl.arange(0, BLOCK_K)
            in_bounds = ks < kv_len
            vals = tl.load(allowed_ptr + row_base + ks.to(tl.int64) * sk64, mask=in_bounds, other=0) != 0
            cnt += tl.sum(vals.to(tl.int32), axis=0)
            lo = tl.minimum(lo, tl.min(tl.where(vals, ks, kv_len_i32), axis=0))
            hi = tl.maximum(hi, tl.max(tl.where(vals, ks, -1), axis=0))
        is_empty = cnt == 0
        f = tl.where(is_empty, kv_len_i32, lo)
        l_val = tl.where(is_empty, -1, hi)
        out_idx = b64 * q_len64 + q64
        tl.store(first_ptr + out_idx, f)
        tl.store(last_ptr + out_idx, l_val)
        # A non-empty subset of [f, l_val] is one contiguous run iff its cardinality equals (l_val - f + 1).
        row_contig = is_empty | ((l_val - f + 1) == cnt)
        all_contig = tl.where(row_contig, all_contig, 0)
        all_causal = tl.where((f == 0) & (l_val == q_i32), all_causal, 0)
        is_first_b = b == 0
        f0 = tl.where(is_first_b, f, f0)
        l0 = tl.where(is_first_b, l_val, l0)
        all_same = tl.where(is_first_b | ((f == f0) & (l_val == l0)), all_same, 0)

    zero_i32 = tl.full((), 0, dtype=tl.int32)
    if all_contig == 0:
        tl.store(flags_ptr + 0, zero_i32)
    if all_causal == 0:
        tl.store(flags_ptr + 1, zero_i32)
    if all_same == 0:
        tl.store(flags_ptr + 2, zero_i32)


def _analyze_mask_batch_triton(
    allowed: torch.Tensor,
) -> tuple[tuple[torch.Tensor, torch.Tensor], bool, bool] | None:
    batch, q_len, kv_len = allowed.shape
    first = torch.empty((batch, q_len), dtype=torch.int32, device=allowed.device)
    last = torch.empty_like(first)
    if q_len == 0:
        return (first, last), kv_len == 0, True
    flags = torch.ones(3, dtype=torch.int32, device=allowed.device)
    allowed_u8 = allowed.view(torch.uint8)
    s_b, s_q, s_k = allowed_u8.stride()
    _analyze_mask_batch_kernel[(q_len,)](
        allowed_u8,
        first,
        last,
        flags,
        batch,
        q_len,
        kv_len,
        s_b,
        s_q,
        s_k,
        BLOCK_K=_MASK_ANALYZE_BLOCK_K,
        num_warps=8,
    )
    is_contig, is_pure_causal, is_same = flags.tolist()
    if not is_contig:
        return None
    return (first, last), bool(is_pure_causal), bool(is_same)


def _analyze_mask_batch_eager(
    allowed: torch.Tensor,
) -> tuple[tuple[torch.Tensor, torch.Tensor], bool, bool] | None:
    """Eager fallback for :func:`_analyze_mask_batch` (CPU path and CUDA parity oracle)."""
    batch, q_len, kv_len = allowed.shape
    first = torch.empty((batch, q_len), dtype=torch.int32, device=allowed.device)
    last = torch.empty_like(first)
    contiguous = torch.ones((), dtype=torch.bool, device=allowed.device)
    row_chunk = max(1, _INTERVAL_ELEMENTS // max(batch * kv_len, 1))
    for start in range(0, q_len, row_chunk):
        rows = allowed[:, start : start + row_chunk]
        count = rows.sum(dim=-1, dtype=torch.int32)
        lo = rows.view(torch.uint8).argmax(dim=-1)  # the first allowed key (0 for an empty row)
        runs = rows[..., 0].to(torch.int32) + (rows[..., 1:] & ~rows[..., :-1]).sum(dim=-1, dtype=torch.int32)
        contiguous &= (runs <= 1).all()
        empty = count == 0
        first[:, start : start + rows.shape[1]] = torch.where(empty, kv_len, lo)
        last[:, start : start + rows.shape[1]] = torch.where(empty, -1, lo + count - 1)
    same_rows = (
        torch.ones((), dtype=torch.bool, device=allowed.device)
        if batch == 1
        else ((first == first[:1]) & (last == last[:1])).all()
    )
    if q_len == kv_len:
        positions = torch.arange(q_len, dtype=torch.int32, device=allowed.device)
        pure_causal = ((first == 0) & (last == positions)).all()
    else:
        pure_causal = torch.zeros((), dtype=torch.bool, device=allowed.device)
    is_contig, is_pure_causal, is_same = torch.stack((contiguous, pure_causal, same_rows)).tolist()
    if not is_contig:  # one host sync per mask, which every sliding layer of a forward shares
        return None
    return (first, last), bool(is_pure_causal), bool(is_same)


def _analyze_mask_batch(
    allowed: torch.Tensor,
) -> tuple[tuple[torch.Tensor, torch.Tensor], bool, bool] | None:
    """For a boolean ``[B, Q, K]`` mask, return ``((first, last), is_pure_causal, is_same_rows)`` or ``None`` when any
    query's allowed keys are not a single contiguous run. One host sync for the whole batch."""
    if allowed.shape[0] == 0:
        return None
    if allowed.is_cuda and allowed.dtype == torch.bool:
        return _analyze_mask_batch_triton(allowed)
    return _analyze_mask_batch_eager(allowed)


def _mask_analysis(
    attention_mask: torch.Tensor,
) -> tuple[tuple[torch.Tensor, torch.Tensor], bool, bool] | None:
    """Cached ``((first, last), is_pure_causal, is_same_rows)`` on ``attention_mask`` (freed with the mask)."""
    if hasattr(attention_mask, _MASK_ANALYSIS_ATTR):
        return getattr(attention_mask, _MASK_ANALYSIS_ATTR)
    analysis = _analyze_mask_batch(attention_mask.to(torch.bool)[:, 0])
    setattr(attention_mask, _MASK_ANALYSIS_ATTR, analysis)
    return analysis


def key_intervals(allowed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Per query, the first and last key of a boolean ``[Q, K]`` mask as int32 ``[Q]`` tensors (an empty row gets
    ``first = K``, ``last = -1``), or ``None`` when some query's keys are not one contiguous run."""
    analysis = _analyze_mask_batch(allowed.unsqueeze(0))
    if analysis is None:
        return None
    first, last = analysis[0]
    return first[0], last[0]


def is_pure_causal_mask(attention_mask: torch.Tensor) -> bool:
    """Whether every batch row of a ``[B, 1, S, S]`` boolean mask is a single unpadded causal document."""
    analysis = _mask_analysis(attention_mask)
    return analysis is not None and analysis[1]


def _make_interval_mask_mod(first: torch.Tensor, last: torch.Tensor):
    """Single closure definition shared by single-row and batch-packed ``BlockMask``s so Dynamo sees one
    ``mask_mod.__code__`` object across ``B=1`` warm-up and ``B>1`` packed calls."""

    def mask_mod(b, h, q_idx, kv_idx):
        return (kv_idx >= first[q_idx]) & (kv_idx <= last[q_idx])

    return mask_mod


def _root_tensor(t: torch.Tensor) -> torch.Tensor:
    """Return a contiguous non-view tensor (``_base is None``) so Dynamo guards identically across ``B=1`` and ``B>1``."""
    return t.clone() if t._base is not None or not t.is_contiguous() else t


def packed_interval_block_mask(
    first: torch.Tensor, last: torch.Tensor, kv_len: int, *, is_same_rows: bool = False
) -> BlockMask:
    """Pack a ``[B, Q]`` batch of contiguous key intervals into one block-diagonal ``[1, 1, B*Q_tiles, B*KV_tiles]``
    ``BlockMask`` so every batch size runs through the same ``B=1`` compiled FlexAttention graph in a single launch."""
    batch, q_len = first.shape
    device = first.device
    q_pad, kv_pad = q_len + _pad_to_tile(q_len), kv_len + _pad_to_tile(kv_len)
    q_tiles, kv_tiles = q_pad // FLEX_TILE, kv_pad // FLEX_TILE
    if q_pad != q_len:
        first_p = torch.nn.functional.pad(first, (0, q_pad - q_len), value=kv_pad)
        last_p = torch.nn.functional.pad(last, (0, q_pad - q_len), value=-1)
    else:
        first_p, last_p = first, last

    starts = torch.arange(0, kv_pad, FLEX_TILE, device=device, dtype=torch.int32)
    ends = starts + FLEX_TILE - 1
    tile_src_f = first_p[:1] if is_same_rows else first_p
    tile_src_l = last_p[:1] if is_same_rows else last_p
    tile_first = tile_src_f.view(-1, q_tiles, FLEX_TILE)
    tile_last = tile_src_l.view(-1, q_tiles, FLEX_TILE)
    full = (tile_first.amax(dim=-1)[..., None] <= starts) & (tile_last.amin(dim=-1)[..., None] >= ends)
    reached = (tile_first.amin(dim=-1)[..., None] <= ends) & (tile_last.amax(dim=-1)[..., None] >= starts)
    partial = reached & ~full

    tile_row_off = (torch.arange(batch, device=device, dtype=torch.int32) * kv_tiles)[:, None, None]
    pad_cols = (batch - 1) * kv_tiles

    def blocks(selected: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        counts = selected.sum(dim=-1, dtype=torch.int32)
        indices = torch.argsort(selected.to(torch.int8), dim=-1, descending=True, stable=True).to(torch.int32)
        if is_same_rows:
            counts = counts.expand(batch, q_tiles)
        indices = (indices + tile_row_off).reshape(1, 1, batch * q_tiles, kv_tiles)
        if pad_cols:
            indices = torch.nn.functional.pad(indices, (0, pad_cols))
        return _root_tensor(counts.reshape(1, 1, batch * q_tiles)), _root_tensor(indices)

    empty = last_p < first_p
    tok_off = (torch.arange(batch, device=device, dtype=torch.int32) * kv_pad)[:, None]
    first_flat = _root_tensor(torch.where(empty, batch * kv_pad, first_p + tok_off).reshape(-1))
    last_flat = _root_tensor(torch.where(empty, -1, last_p + tok_off).reshape(-1))

    return BlockMask.from_kv_blocks(
        *blocks(partial),
        *blocks(full),
        BLOCK_SIZE=FLEX_TILE,
        mask_mod=_make_interval_mask_mod(first_flat, last_flat),
        seq_lengths=(batch * q_pad, batch * kv_pad),
    )


def packed_block_mask(attention_mask: torch.Tensor) -> BlockMask | None:
    """Single block-diagonal ``BlockMask`` covering every batch row, cached on ``attention_mask``."""
    sentinel = getattr(attention_mask, _PACKED_BLOCK_MASK_ATTR, False)
    if sentinel is not False:
        return sentinel
    kv_len = attention_mask.shape[-1]
    analysis = _mask_analysis(attention_mask)
    if analysis is None:
        packed = None
    else:
        (first, last), _, is_same = analysis
        packed = packed_interval_block_mask(first, last, kv_len, is_same_rows=is_same)
    setattr(attention_mask, _PACKED_BLOCK_MASK_ATTR, packed)
    return packed


def row_key_intervals(attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Per-row ``(first, last)`` int32 ``[B, Q]`` key bounds for a boolean ``[B, 1, Q, K]`` mask, or ``None`` when
    some query's keys are not one contiguous run. Built once per mask tensor."""
    analysis = _mask_analysis(attention_mask)
    return None if analysis is None else analysis[0]


def causal_documents(attention_mask: torch.Tensor) -> tuple[torch.Tensor, int] | None:
    """``(cu_seqlens, max_len)`` when each query attends exactly its own document, from the document's first token up
    to itself; ``None`` for any other mask, which SDPA then serves. Built once per mask tensor."""
    if hasattr(attention_mask, _DOCUMENTS_ATTR):
        return getattr(attention_mask, _DOCUMENTS_ATTR)
    batch, _, seq, _ = attention_mask.shape
    documents = None
    bounds = row_key_intervals(attention_mask)
    if bounds is not None:
        first, last = bounds
        positions = torch.arange(seq, dtype=torch.int32, device=attention_mask.device)
        begins = first == positions
        document_start = torch.where(begins, positions, 0).cummax(dim=1).values
        causal = ((last == positions) & (first == document_start)).all()
        if causal.item():
            starts = [positions[begins[row]] + row * seq for row in range(batch)]
            cu_seqlens = torch.cat([*starts, positions.new_tensor([batch * seq])])
            documents = cu_seqlens, int(cu_seqlens.diff().max())
    setattr(attention_mask, _DOCUMENTS_ATTR, documents)
    return documents


def _pack_batch_for_flex(tensor: torch.Tensor) -> torch.Tensor:
    """Pack ``[B, H, S, D]`` into a contiguous ``[1, H, B * S', D]`` (``S'`` padded to whole tiles). When ``S`` is
    tile-aligned and ``tensor`` is already head-major ``[H, B, S, D]`` contiguous (as fused QK-Norm+RoPE emits), this
    is a zero-copy view."""
    batch, heads, seq, dim = tensor.shape
    padding = _pad_to_tile(seq)
    if batch == 1:
        return torch.nn.functional.pad(tensor, (0, 0, 0, padding)) if padding else tensor.contiguous()
    head_major = tensor.transpose(0, 1)  # [H, B, S, D]
    if padding:
        return torch.nn.functional.pad(head_major, (0, 0, 0, padding)).reshape(1, heads, batch * (seq + padding), dim)
    return head_major.contiguous().view(1, heads, batch * seq, dim)


def _block_sparse_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_mask: BlockMask | None,
    scaling: float | None,
) -> torch.Tensor:
    """Returns ``[B, S, H, D]``. The batch runs in one ``[1, H, B*S', D]`` FlexAttention launch (reusing the warmed
    ``B=1`` compiled graph); ``block_mask=None`` runs it unmasked on the packed batch."""
    batch, heads, q_len, dim = query.shape
    # fp32 rotary output beside 16-bit values would otherwise be a graph the warm-up never compiled.
    query, key, value = to_autocast_dtype(query, key, value)
    records_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value))
    if records_grad:
        # A frozen input joins as a detached leaf, so the graph never depends on which projections train.
        query, key, value = (t if t.requires_grad else t.detach().requires_grad_() for t in (query, key, value))
    tuned = (
        query.dtype in (torch.bfloat16, torch.float16) and query.shape[-1] == _TUNED_HEAD_DIM and is_blackwell_gpu()
    )
    kernel_options = _SM100_SLIDING_KERNEL_OPTIONS if tuned else None
    enable_gqa = heads != key.shape[1]

    q_pad = q_len + _pad_to_tile(q_len)
    q_packed = _pack_batch_for_flex(query)
    k_packed = _pack_batch_for_flex(key)
    v_packed = _pack_batch_for_flex(value)
    with torch.set_grad_enabled(records_grad), torch.autocast(query.device.type, enabled=False):
        out = _compiled_flex(
            q_packed,
            k_packed,
            v_packed,
            block_mask=block_mask,
            scale=scaling,
            enable_gqa=enable_gqa,
            kernel_options=kernel_options,
        )
    if batch == 1:
        if out.shape[-2] != q_len:
            out = out[:, :, :q_len]
        return out.transpose(1, 2).contiguous()
    out = out.view(heads, batch, q_pad, value.shape[-1])
    if q_pad != q_len:
        out = out[:, :, :q_len]
    return out.permute(1, 2, 0, 3).contiguous()


class _Fp32ScoreMatmul(torch.autograd.Function):
    """In at least fp32 at 16-bit GEMM speed (upcast inputs would run an fp32 GEMM, ~18x slower at Gemma 4's shapes).
    :func:`bmm_fp32` has no derivative on that path, hence the explicit backward."""

    @staticmethod
    def forward(ctx, query: torch.Tensor, key_t: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(query, key_t)
        return bmm_fp32(query, key_t)

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        query, key_t = ctx.saved_tensors
        grad = grad.to(query.dtype)
        grad_query = torch.bmm(grad, key_t.transpose(1, 2)) if ctx.needs_input_grad[0] else None
        grad_key_t = torch.bmm(query.transpose(1, 2), grad) if ctx.needs_input_grad[1] else None
        return grad_query, grad_key_t


def _matmul_global_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    is_causal: bool,
) -> torch.Tensor:
    """Two matmuls and a softmax over fp32 logits, as mem-efficient SDPA keeps them. Each KV group's query heads stack
    on the sequence axis, so no KV copy is made; masked scores take the dtype minimum, so no row softmaxes to NaN."""
    batch, heads, q_len, dim = query.shape
    kv_heads = key.shape[1]
    group = heads // kv_heads
    causal = attention_mask is None and is_causal and q_len > 1
    if causal:
        key, value = key[:, :, :q_len], value[:, :, :q_len]
    kv_len = key.shape[-2]
    q = query.reshape(batch * kv_heads, group * q_len, dim)
    k = key.reshape(batch * kv_heads, kv_len, dim)
    q, k = to_autocast_dtype(q, k)  # bmm's out_dtype form falls through autocast
    scores = _Fp32ScoreMatmul.apply(q, k.transpose(1, 2))
    if scaling != 1.0:
        scores.mul_(scaling)
    scores = scores.view(batch, kv_heads, group, q_len, kv_len)
    if causal:
        allowed = torch.ones(q_len, kv_len, dtype=torch.bool, device=query.device).tril()
    elif attention_mask is not None:
        allowed = (
            attention_mask[:, :, None]
            if attention_mask.shape[1] == 1
            else attention_mask.view(batch, kv_heads, group, q_len, kv_len)
        )
    else:
        allowed = None
    if allowed is not None:
        scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
    # Rebound, so the fp32 logits are freed before the 16-bit copy of the weights is made.
    scores = torch.softmax(scores, dim=-1)
    out = torch.matmul(scores.to(query.dtype).view(batch, kv_heads, group * q_len, kv_len), value)
    return out.view(batch, heads, q_len, dim).transpose(1, 2).contiguous()


class _VarlenCausalAttention(torch.autograd.Function):
    """The kernel SDPA runs these heads on, causal within each ``cu_seqlens`` document, over their own tiles."""

    @staticmethod
    def forward(ctx, query, key, value, cu_seqlens: torch.Tensor, max_len: int, scale: float) -> torch.Tensor:
        records_grad = any(ctx.needs_input_grad[:3])
        out, logsumexp, seed, offset, *_ = torch.ops.aten._efficient_attention_forward(
            query,
            key,
            value,
            None,
            cu_seqlens,
            cu_seqlens,
            max_len,
            max_len,
            0.0,
            _CAUSAL_FROM_TOP_LEFT,
            compute_log_sumexp=records_grad,
            scale=scale,
        )
        if records_grad:
            ctx.save_for_backward(query, key, value, out, logsumexp, cu_seqlens, seed, offset)
            ctx.max_len, ctx.scale = max_len, scale
        return out

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        query, key, value, out, logsumexp, cu_seqlens, seed, offset = ctx.saved_tensors
        grad_query, grad_key, grad_value, _ = torch.ops.aten._efficient_attention_backward(
            grad.contiguous(),
            query,
            key,
            value,
            None,
            out,
            cu_seqlens,
            cu_seqlens,
            ctx.max_len,
            ctx.max_len,
            logsumexp,
            0.0,
            seed,
            offset,
            _CAUSAL_FROM_TOP_LEFT,
            False,
            scale=ctx.scale,
        )
        return grad_query, grad_key, grad_value, None, None, None


def _varlen_causal_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    documents: tuple[torch.Tensor, int],
    scaling: float,
) -> torch.Tensor:
    """The KV heads repeat per query group as SDPA repeats them. Returns ``[B, S, H, D]``."""
    batch, heads, seq, dim = query.shape
    query, key, value = to_autocast_dtype(query, key, value)

    def tokens(tensor: torch.Tensor) -> torch.Tensor:
        tokens_first, group = tensor.transpose(1, 2), heads // tensor.shape[1]
        if group > 1:
            tokens_first = tokens_first.repeat_interleave(group, dim=2)
        return tokens_first.reshape(1, batch * seq, heads, dim)

    with torch.autocast(query.device.type, enabled=False):
        out = _VarlenCausalAttention.apply(tokens(query), tokens(key), tokens(value), *documents, scaling)
    return out.view(batch, seq, heads, dim)


def _flex_widths(head_dim: int, v_head_dim: int) -> bool:
    return min(head_dim, v_head_dim) >= FLEX_MIN_HEAD_DIM and head_dim <= FLASH_MAX_HEAD_DIM


def _flex_runs(call: AttentionCall) -> bool:
    return _flex_widths(call.head_dim, call.v_head_dim) and call.softcap is None


def _flex_call(module: torch.nn.Module) -> AttentionCall | None:
    call = attention_call(module)
    return call if call is not None and _flex_runs(call) else None


def _flex_serves(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float | None,
) -> bool:
    """Whether FlexAttention takes a masked call: more queries and keys than one tile (a single-tile side gives the
    block mask size-1 dims, which Dynamo specializes on), and the heads, widths and scaling of the call the warm-up
    compiles for the module, so no call compiles mid-run. Calls within the sliding window (``FLEX_TILE < seq <= window``)
    still skip upper-triangle and cross-document tiles and avoid dense-bias mem-efficient SDPA."""
    if not (
        attention_mask is not None
        and attention_mask.shape == (query.shape[0], 1, query.shape[-2], key.shape[-2])
        and _flex_widths(query.shape[-1], value.shape[-1])
        and query.shape[-2] > FLEX_TILE
        and key.shape[-2] > FLEX_TILE
    ):
        return False
    # A pure-causal sliding call within its window masks no keys beyond causality; keep SDPA there (matching base
    # numerics) while packed/padded within-window rows still take block-sparse FlexAttention for document isolation.
    window = getattr(module, "sliding_window", None)
    if window is not None and query.shape[-2] <= window and is_pure_causal_mask(attention_mask):
        return False
    call = _flex_call(module)
    expected = None if call is None else (call.heads, call.kv_heads, call.head_dim, call.v_head_dim, call.scaling)
    made = (query.shape[1], key.shape[1], query.shape[-1], value.shape[-1], scaling)
    if made == expected:
        return True
    warn_once(
        logger,
        _warned_unwarmed_calls,
        (type(module).__name__, made),
        "%s: a %s call (query / KV heads, query / value widths, scaling) %s is not the call the FlexAttention "
        "warm-up compiles for its module, %s, so it runs SDPA",
        SDPA_FLEX_SLIDING,
        type(module).__name__,
        made,
        expected,
    )
    return False


def flex_sliding_fa4_enabled() -> bool:
    """Opt-in SM100 FA4 fast path for pure-causal sliding calls within the window (default off: FA4's lazy
    ``rescale_threshold=8.0`` and dedicated ``head_dim=256`` kernel shift Gemma 4 ``scaling=1.0`` losses)."""
    return env_flag("HALO_FLEX_SLIDING_FA4", False)


@functools.lru_cache(maxsize=1)
def _fa4_dense_kernel():
    try:
        return flash_kernel("flash_attention_4", varlen=False)
    except ImportError:
        return None


def _fa4_causal_serves(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    window: int | None,
) -> bool:
    """Whether SM100 FA4 dense causal can serve a sliding-window call whose sequence fits within the window
    (``FLEX_TILE < seq <= window``), where the window masks no keys and ``window_size=(None, None)`` is exact."""
    if not (
        not _fa4_warmup_failed
        and attention_mask is not None
        and window is not None
        and window > FLEX_TILE
        and FLEX_TILE < query.shape[-2] <= window
        and query.shape[-2] == key.shape[-2]
        and attention_mask.shape == (query.shape[0], 1, query.shape[-2], key.shape[-2])
        and query.shape[-1] == value.shape[-1]
        and query.shape[-1] in _FA4_CAUSAL_HEAD_DIMS
        and query.shape[1] % key.shape[1] == 0
        and is_blackwell_gpu()
        and flex_sliding_fa4_enabled()
        and not torch.are_deterministic_algorithms_enabled()
        and not flash_attention_deterministic()
    ):
        return False
    return effective_dtype(query) in (torch.bfloat16, torch.float16) and _fa4_dense_kernel() is not None


def _fa4_causal_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Batched SM100 FA4 pure-causal attention; returns ``[B, S, H, D]`` with zero input/output copies on Gemma 4."""
    fa4_fn = _fa4_dense_kernel()
    assert fa4_fn is not None
    query, key, value = to_autocast_dtype(query, key, value)
    q_t, k_t, v_t = query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
    with torch.autocast(query.device.type, enabled=False):
        out = fa4_fn(q_t, k_t, v_t, softmax_scale=scale, causal=True, window_size=(None, None))
    return out[0] if isinstance(out, tuple) else out


def _varlen_serves(query: torch.Tensor, key: torch.Tensor, attention_mask: torch.Tensor | None) -> bool:
    return (
        attention_mask is not None
        and query.shape[-2] == key.shape[-2]
        and attention_mask.shape == (query.shape[0], 1, query.shape[-2], key.shape[-2])
        and query.shape[-1] > FLASH_MAX_HEAD_DIM
    )


def flex_sliding_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    sliding_window: int | None = None,
    is_causal: bool | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """Mem-efficient-only causal global calls on chunked cuBLASLt + Triton attention (falling back to budgeted matmul
    or per-document mem-efficient attention for non-half dtypes or opt-out), masked causal calls on FlexAttention,
    the rest on ``sdpa``."""
    boolean_mask = attention_mask is None or attention_mask.dtype == torch.bool
    eligible = (
        query.is_cuda
        and not dropout
        and not kwargs.get("output_attentions", False)
        and boolean_mask
        and getattr(module, "is_causal", False)
        and all(kwargs.get(name) is None for name in _SDPA_ONLY_KWARGS)
    )
    mem_efficient_only = (
        eligible
        and sliding_window is None
        and query.shape[-1] == value.shape[-1]
        # SDPA would run this head on its mem-efficient kernel alone.
        and (query.shape[-1] > FLASH_MAX_HEAD_DIM or not torch.backends.cuda.flash_sdp_enabled())
    )
    scale = query.shape[-1] ** -0.5 if scaling is None else scaling
    if mem_efficient_only and supports_chunked_global_attention(query, key, value):
        if attention_mask is None:
            causal = (module.is_causal if is_causal is None else is_causal) and query.shape[-2] > 1
            return chunked_global_attention(query, key, value, scale, is_causal=causal), None
        if query.shape[-1] > FLASH_MAX_HEAD_DIM and attention_mask.shape == (
            query.shape[0],
            1,
            query.shape[-2],
            key.shape[-2],
        ):
            bounds = row_key_intervals(attention_mask)
            if bounds is not None:
                return chunked_global_attention(query, key, value, scale, is_causal=False, key_bounds=bounds), None
    if (
        mem_efficient_only
        and query.shape[:-1].numel() * key.shape[-2] * _SAVED_BYTES_PER_SCORE <= MATMUL_GLOBAL_BUDGET_BYTES
    ):
        causal = module.is_causal if is_causal is None else is_causal
        return _matmul_global_attention(query, key, value, attention_mask, scale, causal), None
    if (
        eligible
        and _fa4_causal_serves(query, key, value, attention_mask, sliding_window)
        and is_pure_causal_mask(attention_mask)
    ):
        return _fa4_causal_attention(query, key, value, scale), None
    if eligible and _flex_serves(module, query, key, value, attention_mask, scaling):
        block_mask = packed_block_mask(attention_mask)
        if block_mask is not None:
            return _block_sparse_attention(query, key, value, block_mask, scaling), None
    if mem_efficient_only and _varlen_serves(query, key, attention_mask):
        documents = causal_documents(attention_mask)
        if documents is not None:
            return _varlen_causal_attention(query, key, value, documents, scale), None
    return ALL_ATTENTION_FUNCTIONS["sdpa"](
        module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs
    )


def register_flex_sliding_attention() -> str:
    if SDPA_FLEX_SLIDING not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(SDPA_FLEX_SLIDING, flex_sliding_attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register(SDPA_FLEX_SLIDING, sdpa_mask)
        logger.info(
            f"Registered attention '{SDPA_FLEX_SLIDING}': masked causal layers (sliding windows, packed "
            "documents) on compiled block-sparse FlexAttention, mem-efficient-only global layers on chunked "
            "cuBLASLt + Triton attention (budgeted matmul / per-document fallback), the rest on SDPA."
        )
    return SDPA_FLEX_SLIDING


def flex_sliding_enabled() -> bool:
    return env_flag("HALO_FLEX_SLIDING", True)


def resolve_flex_sliding_attn_implementation(model_config, attn_implementation: str) -> str:
    """Taken where the run resolved to ``sdpa`` on CUDA for a model with sliding-window layers or a head wider than
    flash runs. Plain SDPA stays for a model whose every call carries what these kernels are not given (GptOss's sinks,
    Gemma 2's softcap), a class transformers does not declare backend-compatible (Inkling, whose calls carry a dense
    relative bias) and remote code, whose attention need not dispatch through the registry."""
    if (
        attn_implementation != "sdpa"
        or not torch.cuda.is_available()
        or not flex_sliding_enabled()
        or uses_gpt_oss_sinks(model_config)
        or has_attention_logit_softcap(model_config)
    ):
        return attn_implementation
    model_class = declared_model_class(model_config)
    if (
        model_class is None
        or not model_class.is_backend_compatible()
        or not (has_sliding_window_layers(model_config) or has_head_dim_beyond_flash(model_config))
    ):
        return attn_implementation
    return register_flex_sliding_attention()


def flex_attention_calls(model: torch.nn.Module) -> set[AttentionCall]:
    """The call arguments the compiled kernel's guards key on."""
    return {call for call in attention_calls(model) if _flex_runs(call)}


def warm_flex_sliding_kernels(
    model: torch.nn.Module, *, dtype: torch.dtype, device: torch.device | None = None
) -> None:
    """Compile the training and forward-only graphs of each masked call, so no rank compiles one mid-run, and record
    the deterministic mode they compiled under. Rank-local; the caller fences it."""
    global _warmed_deterministic
    if effective_attn_implementation(model.config) != SDPA_FLEX_SLIDING:
        return
    if has_head_dim_beyond_flash(model.config) or not torch.backends.cuda.flash_sdp_enabled():
        global_head_dims = {
            c.head_dim
            for c in attention_calls(model)
            if c.window is None
            and c.head_dim == c.v_head_dim
            and (c.head_dim > FLASH_MAX_HEAD_DIM or not torch.backends.cuda.flash_sdp_enabled())
        }
        warm_chunked_global_attention_kernels(dtype=dtype, device=device, head_dims=global_head_dims or None)
    calls = flex_attention_calls(model)
    if not calls:  # no graph for a later mode to miss
        return
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    for call in sorted(calls, key=str):
        span = max(call.window or 0, FLEX_TILE)
        seq = 2 * span + 3  # past the window and a tile, off the tile edge (the padded path)
        positions = torch.arange(seq, device=device)
        document = positions >= span  # two documents
        mask = (positions[None] <= positions[:, None]) & (document[None] == document[:, None])
        if call.window:
            mask &= positions[:, None] - positions[None] < call.window
        block_mask = packed_block_mask(mask[None, None])
        q_shape, k_shape = (1, call.heads, seq, call.head_dim), (1, call.kv_heads, seq, call.head_dim)
        v_shape = (1, call.kv_heads, seq, call.v_head_dim)
        for records_grad in (True, False):
            q = torch.zeros(q_shape, device=device, dtype=dtype, requires_grad=records_grad)
            k = torch.zeros(k_shape, device=device, dtype=dtype, requires_grad=records_grad)
            v = torch.zeros(v_shape, device=device, dtype=dtype, requires_grad=records_grad)
            out = _block_sparse_attention(q, k, v, block_mask, call.scaling)
            if records_grad:
                out.sum().backward()
    _warmed_deterministic = torch.are_deterministic_algorithms_enabled()
    _warm_flex_sliding_fa4_kernels(calls, dtype=dtype, device=device)
    logger.info(
        f"Compiled the {SDPA_FLEX_SLIDING} FlexAttention kernels of {len(calls)} call(s) (training and forward-only)"
    )


def _warm_flex_sliding_fa4_kernels(calls: set[AttentionCall], *, dtype: torch.dtype, device: torch.device) -> None:
    """Warm SM100 FA4 dense causal for sliding calls with ``window > FLEX_TILE`` so no rank JIT-compiles mid-step."""
    global _fa4_warmup_failed
    if (
        device.type != "cuda"
        or dtype not in (torch.bfloat16, torch.float16)
        or not is_blackwell_gpu()
        or not flex_sliding_fa4_enabled()
        or torch.are_deterministic_algorithms_enabled()
        or flash_attention_deterministic()
    ):
        return
    fa4_calls = sorted(
        {
            (c.heads, c.kv_heads, c.head_dim)
            for c in calls
            if c.window is not None
            and c.window > FLEX_TILE
            and c.head_dim == c.v_head_dim
            and c.head_dim in _FA4_CAUSAL_HEAD_DIMS
            and c.softcap is None
        }
    )
    if not fa4_calls:
        return
    fa4_fn = _fa4_dense_kernel()
    if fa4_fn is None:
        return
    _fa4_warmup_failed = False
    try:
        seq = max(WARMUP_MIN_SEQ_LEN, 2 * FLEX_TILE)
        pack_choices = fa4_bwd_pack_gqa_choices()
        for heads, kv_heads, head_dim in fa4_calls:
            q = torch.zeros((1, seq, heads, head_dim), device=device, dtype=dtype)
            k = torch.zeros((1, seq, kv_heads, head_dim), device=device, dtype=dtype)
            v = torch.zeros((1, seq, kv_heads, head_dim), device=device, dtype=dtype)
            with torch.no_grad():
                fa4_fn(q, k, v, softmax_scale=head_dim**-0.5, causal=True, window_size=(None, None))
            q, k, v = (t.requires_grad_() for t in (q, k, v))
            for choice in pack_choices:
                with env_pinned(FA4_BWD_PACK_GQA_ENV, choice):
                    out = fa4_fn(q, k, v, softmax_scale=head_dim**-0.5, causal=True, window_size=(None, None))
                    (out[0] if isinstance(out, tuple) else out).sum().backward()
        logger.info(
            f"Warmed {SDPA_FLEX_SLIDING} FA4 dense causal kernels for {fa4_calls} "
            f"(dtype={dtype}, bwd_pack_gqa={pack_choices})"
        )
    except Exception as exc:
        _fa4_warmup_failed = True
        logger.warning(f"{SDPA_FLEX_SLIDING} FA4 warmup skipped (non-fatal): {type(exc).__name__}: {exc}")


def reject_full_determinism_after_warmup(full_determinism: bool) -> None:
    """Call before ``Trainer.__init__`` turns it on. Dynamo guards on the mode, so each rank would recompile at its own
    first long masked call while its peers wait in the next collective."""
    if full_determinism and _warmed_deterministic is False:
        raise ValueError(
            f"full_determinism: true cannot run with the {SDPA_FLEX_SLIDING} attention this model was built with: "
            "its FlexAttention graphs were compiled at load without deterministic mode, which full_determinism "
            "turns on afterwards, so each rank would recompile them at its own first long masked call while its "
            "peers wait in the next collective (a DeepEP dispatch times out). Set HALO_FLEX_SLIDING=0 to build "
            "the model on plain SDPA, or drop full_determinism."
        )
