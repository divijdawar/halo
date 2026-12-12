"""Realistic Gemma 4 26B-A4B EP2 DeepEP workload builder for isolated ``sonic_moe`` benchmarking and profiling.

Simulates EP rank 0's exact DeepEP ``dispatch_forward`` output (``recv_x``, ``recv_topk_idx`` with ``-1`` remote
sentinels, fp32 ``recv_topk_weights``, host-side ``recv_counts``) across multiple distinct MoE layers with per-layer
routing skew and varying ``(recv_tokens, n_sorted)`` shapes.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from halo.kernels.fused_glu import GluCombine
from halo.kernels.moe_route_sort import sort_routing_by_expert

# Gemma 4 26B-A4B EP2 reference row geometry (scripts/benchmarks/reference/configs/gemma4-26b-a4b-sft-ep2.yaml).
GEMMA4_HIDDEN = 2816
GEMMA4_INTERMEDIATE = 704
GEMMA4_NUM_EXPERTS = 128
GEMMA4_EP_SIZE = 2
GEMMA4_TOP_K = 8
GEMMA4_NUM_LAYERS = 30

DTYPE_MAP: dict[str, torch.dtype] = {"bf16": torch.bfloat16, "fp16": torch.float16}
ROUTING_MODES = ("gemma4", "uniform", "unbalanced")
ACTIVATION_MODES = ("gelu_tanh", "silu", "clamped_silu", "gptoss")
STRIDED_GRAD_PAD = 64


@dataclass(frozen=True)
class LayerDispatch:
    """One EP rank's DeepEP receive and pre-sorted routing tensors for a single MoE layer."""

    layer_idx: int
    local_tokens: int
    recv_tokens: int
    n_sorted: int
    recv_x: torch.Tensor
    recv_topk_idx: torch.Tensor
    recv_topk_weights: torch.Tensor
    recv_counts: tuple[int, ...]
    sorted_token_idx: torch.Tensor
    sorted_weights_fp32: torch.Tensor
    offs: torch.Tensor
    inv_map: torch.Tensor
    grad_out: torch.Tensor
    sentinel_fraction: float


@dataclass(frozen=True)
class Gemma4EPWorkload:
    """Multi-layer Gemma 4 EP MoE stack with distinct weights and dynamic per-layer DeepEP dispatches."""

    ep_size: int
    num_global_experts: int
    experts_per_rank: int
    hidden: int
    intermediate: int
    top_k: int
    dtype: torch.dtype
    combine: GluCombine
    routing: str
    local_tokens: int
    layers: tuple[LayerDispatch, ...]
    gate_up_projs: tuple[torch.Tensor, ...]
    down_projs: tuple[torch.Tensor, ...]

    @property
    def num_layers(self) -> int:
        return len(self.layers)

    @property
    def total_n_sorted(self) -> int:
        return sum(layer.n_sorted for layer in self.layers)

    @property
    def mean_recv_tokens(self) -> float:
        return sum(layer.recv_tokens for layer in self.layers) / len(self.layers)

    @property
    def mean_n_sorted(self) -> float:
        return self.total_n_sorted / len(self.layers)

    @property
    def mean_sentinel_fraction(self) -> float:
        return sum(layer.sentinel_fraction for layer in self.layers) / len(self.layers)

    @property
    def total_empty_experts(self) -> int:
        return sum(sum(c == 0 for c in layer.recv_counts) for layer in self.layers)

    @property
    def max_expert_tokens(self) -> int:
        return max(max(layer.recv_counts, default=0) for layer in self.layers)


def build_combine(name: str) -> GluCombine:
    if name == "gelu_tanh":
        return GluCombine.gelu_tanh()
    if name == "silu":
        return GluCombine.silu()
    if name == "clamped_silu":
        return GluCombine.clamped_silu(limit=7.0, clamp_activated=False)
    if name == "gptoss":
        return GluCombine.gptoss(alpha=1.702, limit=7.0)
    raise ValueError(f"Unsupported activation {name!r}")


def _sample_global_routing(
    global_tokens: int,
    num_global_experts: int,
    experts_per_rank: int,
    top_k: int,
    routing: str,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample global ``[global_tokens, top_k]`` expert IDs and normalized fp32 routing weights."""
    device = gen.device
    logits = torch.randn((global_tokens, num_global_experts), generator=gen, device=device, dtype=torch.float32)

    if routing == "gemma4":
        # Gemma 4 trains with ``moe_balancing: none``; per-layer expert affinity bias yields realistic ~2-3x
        # max/mean load skew and distinct per-layer DeepEP receive counts without synthetic clipping.
        expert_bias = torch.randn((num_global_experts,), generator=gen, device=device, dtype=torch.float32) * 0.45
        logits = logits + expert_bias.unsqueeze(0)
    elif routing == "unbalanced":
        ranks = torch.arange(1, num_global_experts + 1, device=device, dtype=torch.float32)
        perm = torch.randperm(num_global_experts, generator=gen, device=device)
        zipf_bias = (-1.1 * torch.log(ranks))[perm]
        logits = logits + zipf_bias.unsqueeze(0)
        # Force a few local experts empty so 0-token and tiny-token edge cases are always exercised.
        if experts_per_rank >= 4:
            for empty_id in (0, experts_per_rank // 4, experts_per_rank - 1):
                logits[:, empty_id] = -1e9
    elif routing != "uniform":
        raise ValueError(f"Unsupported routing mode {routing!r}")

    probs = torch.softmax(logits, dim=-1)
    top_vals, top_idx = torch.topk(probs, min(top_k, num_global_experts), dim=-1)
    top_weights = (top_vals / top_vals.sum(dim=-1, keepdim=True).clamp_min(1e-12)).float()

    if routing == "unbalanced" and experts_per_rank >= 4 and global_tokens >= 2:
        # Force two local experts to have exactly 1 token to stress non-tile-multiple edge counts.
        for slot_i, one_id in enumerate((1, experts_per_rank // 2)):
            top_idx = torch.where(top_idx == one_id, torch.full_like(top_idx, 2), top_idx)
            top_idx[slot_i, 0] = one_id

    return top_idx.long(), top_weights


def _build_layer_dispatch(
    *,
    layer_idx: int,
    local_tokens: int,
    ep_size: int,
    experts_per_rank: int,
    hidden: int,
    top_k: int,
    dtype: torch.dtype,
    routing: str,
    strided_grad: bool,
    seed: int,
) -> LayerDispatch:
    device = torch.device("cuda")
    num_global_experts = ep_size * experts_per_rank
    global_tokens = local_tokens * ep_size
    gen = torch.Generator(device=device).manual_seed(seed + layer_idx * 997)

    global_idx, global_weights = _sample_global_routing(
        global_tokens, num_global_experts, experts_per_rank, top_k, routing, gen
    )

    if ep_size > 1:
        # Simulate EP rank 0's DeepEP dispatch: keep every global token with >=1 local slot in [0, experts_per_rank),
        # mark remote slots as -1 (DeepEP's exact wire format), and compute host-side recv_counts.
        is_local = (global_idx >= 0) & (global_idx < experts_per_rank)
        recv_mask = is_local.any(dim=-1)
        if not recv_mask.any():
            recv_mask[0] = True
            global_idx[0, 0] = 0
            is_local[0, 0] = True
        recv_local = is_local[recv_mask]
        recv_topk_idx = torch.where(recv_local, global_idx[recv_mask], torch.full_like(global_idx[recv_mask], -1))
        recv_topk_weights = torch.where(
            recv_local, global_weights[recv_mask], torch.zeros_like(global_weights[recv_mask])
        ).float()
        valid_ids = recv_topk_idx[recv_topk_idx >= 0]
        hist = torch.bincount(valid_ids, minlength=experts_per_rank)
        recv_counts: tuple[int, ...] = tuple(int(c) for c in hist.tolist())
        counts_arg: tuple[int, ...] | None = recv_counts
    else:
        recv_topk_idx = global_idx
        recv_topk_weights = global_weights.float()
        hist = torch.bincount(recv_topk_idx.reshape(-1), minlength=experts_per_rank)
        recv_counts = tuple(int(c) for c in hist.tolist())
        counts_arg = None

    recv_tokens = recv_topk_idx.shape[0]
    sorted_token_idx, sorted_weights_fp32, _, offs, inv_map = sort_routing_by_expert(
        recv_topk_idx, recv_topk_weights, experts_per_rank, counts_arg
    )
    n_sorted = int(sorted_token_idx.shape[0])
    sentinel_fraction = float((inv_map >= n_sorted).float().mean().item())

    # Gemma 4 hidden=2816 is divisible by DEEPEP_HIDDEN_ALIGN=256, so DeepEP V2 returns contiguous recv_x & grad_out.
    recv_x = (torch.randn((recv_tokens, hidden), generator=gen, device=device, dtype=dtype) * 0.25).contiguous()
    if strided_grad:
        grad_out = torch.randn((recv_tokens, hidden + STRIDED_GRAD_PAD), generator=gen, device=device, dtype=dtype)[
            :, :hidden
        ]
    else:
        grad_out = torch.randn((recv_tokens, hidden), generator=gen, device=device, dtype=dtype).contiguous()

    return LayerDispatch(
        layer_idx=layer_idx,
        local_tokens=local_tokens,
        recv_tokens=recv_tokens,
        n_sorted=n_sorted,
        recv_x=recv_x,
        recv_topk_idx=recv_topk_idx,
        recv_topk_weights=recv_topk_weights,
        recv_counts=recv_counts,
        sorted_token_idx=sorted_token_idx,
        sorted_weights_fp32=sorted_weights_fp32,
        offs=offs,
        inv_map=inv_map,
        grad_out=grad_out,
        sentinel_fraction=sentinel_fraction,
    )


def build_gemma4_ep_workload(
    *,
    local_tokens: int,
    num_layers: int,
    ep_size: int = GEMMA4_EP_SIZE,
    experts_per_rank: int = GEMMA4_NUM_EXPERTS // GEMMA4_EP_SIZE,
    hidden: int = GEMMA4_HIDDEN,
    intermediate: int = GEMMA4_INTERMEDIATE,
    top_k: int = GEMMA4_TOP_K,
    dtype: torch.dtype = torch.bfloat16,
    combine: GluCombine | None = None,
    routing: str = "gemma4",
    strided_grad: bool = False,
    seed: int = 0,
) -> Gemma4EPWorkload:
    """Build ``num_layers`` distinct EP MoE layers with independent weights and per-layer DeepEP dispatches."""
    if num_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}")
    if ep_size < 1:
        raise ValueError(f"ep_size must be >= 1, got {ep_size}")
    resolved_combine = combine if combine is not None else GluCombine.gelu_tanh()
    device = torch.device("cuda")
    w_gen = torch.Generator(device=device).manual_seed(seed + 100_003)

    layers = tuple(
        _build_layer_dispatch(
            layer_idx=idx,
            local_tokens=local_tokens,
            ep_size=ep_size,
            experts_per_rank=experts_per_rank,
            hidden=hidden,
            top_k=top_k,
            dtype=dtype,
            routing=routing,
            strided_grad=strided_grad,
            seed=seed,
        )
        for idx in range(num_layers)
    )
    gate_up_projs = tuple(
        (
            torch.randn((experts_per_rank, hidden, 2 * intermediate), generator=w_gen, device=device, dtype=dtype)
            * 0.02
        ).contiguous()
        for _ in range(num_layers)
    )
    down_projs = tuple(
        (
            torch.randn((experts_per_rank, intermediate, hidden), generator=w_gen, device=device, dtype=dtype) * 0.02
        ).contiguous()
        for _ in range(num_layers)
    )
    return Gemma4EPWorkload(
        ep_size=ep_size,
        num_global_experts=ep_size * experts_per_rank,
        experts_per_rank=experts_per_rank,
        hidden=hidden,
        intermediate=intermediate,
        top_k=top_k,
        dtype=dtype,
        combine=resolved_combine,
        routing=routing,
        local_tokens=local_tokens,
        layers=layers,
        gate_up_projs=gate_up_projs,
        down_projs=down_projs,
    )
