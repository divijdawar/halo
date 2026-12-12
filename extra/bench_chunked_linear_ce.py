#!/usr/bin/env python
"""2-GPU FSDP2 Gemma 4 26B-A4B SFT benchmark: baseline vs ``halo.kernels.chunked_linear_ce``.

Simulates the real distributed SFT lifecycle of ``gemma4-26b-a4b-sft-ep2``
(``scripts/benchmarks/reference/configs/gemma4-26b-a4b-sft-ep2.yaml``) under ``torchrun --nproc_per_node=2``:
- **Exact Gemma 4 head & tied embedding topology:** ``nn.Embedding(262144, 2816)`` tied to
  ``lm_head: nn.Linear(2816, 262144, bias=False)`` (``1.48 GB`` weight) + ``final_logit_softcapping=30.0`` + a stack
  of Gemma-4-width decoder trunk layers (``--trunk-layers``, default 4).
- **Halo's real FSDP2 wrapping (``apply_fsdp2_for_dp``):** sharded across DP ranks with
  ``MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32)``, tied ``embed_tokens``/``lm_head`` reserved in the root
  FSDP2 unit, decoder layers in child FSDP2 units, and real NVLink ``all_gather`` + ``reduce_scatter`` collectives.
- **Real cross-rank SFT collectives:**
  1. Asymmetric per-rank completion-only masks (e.g. rank 0 = 35%, rank 1 = 65%) synced via
     ``dist.all_reduce(num_items_in_batch, SUM)`` (``average_tokens_across_devices: true``).
  2. Real ``SFTTrainer._record_loss_metrics`` + ``WorldMetrics.flush()`` (``dist.all_reduce`` across ranks).
  3. Full backward through head -> trunk layers -> tied ``embed_tokens`` -> root FSDP2 FP32 ``reduce_scatter``.
  4. Real ``clip_grad_norm_(max_norm=1.0)`` (DTensor norm ``all_reduce``) + fused ``AdamW`` optimizer step.
- **Distributed parity gate:** verifies across ALL ranks that forward loss, flushed ``mean_token_accuracy``,
  post-``reduce_scatter`` sharded ``DTensor`` gradients (tied head/embed shard AND trunk shards), and clipped global
  grad norm match ``baseline`` before timing.

Usage:
    # 2x B200 FSDP2 distributed SFT simulation (recommended)
    torchrun --nproc_per_node=2 extra/bench_chunked_linear_ce.py

    # Sweep with Chrome traces on both ranks and FULL_SHARD check
    torchrun --nproc_per_node=2 extra/bench_chunked_linear_ce.py \\
        --points 1024x1,2048x1,4096x1,4096x2,8192x1,16384x1,32768x1 \\
        --trace-dir /mnt/halo/traces/chunked_lce_2gpu

    # Single-GPU mode still works without torchrun (skips FSDP2)
    python extra/bench_chunked_linear_ce.py --points 4096x1,8192x1
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy
from torch.distributed.tensor import DTensor
from torch.profiler import ProfilerActivity, profile, record_function
from transformers.loss.loss_utils import ForCausalLMLoss

from halo.distributed.fsdp import apply_fsdp2_for_dp
from halo.kernels.chunked_linear_ce import (
    DEFAULT_CHUNK_SIZE,
    _quack_dw_ops,
    chunked_linear_cross_entropy,
    warm_chunked_linear_ce_kernels,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.liger.cross_entropy import patch_loss_utils_cross_entropy
from halo.trainers.metrics.world_metrics import WorldMetrics
from halo.trainers.sft import _record_loss_metrics

GEMMA4_HIDDEN = 2816
GEMMA4_DENSE_INTERMEDIATE = 2112  # Gemma 4 26B-A4B dense parallel MLP width (Gemma4TextMLP).
GEMMA4_VOCAB = 262144
GEMMA4_SOFTCAP = 30.0

DEFAULT_POINTS = ("1024x1", "2048x1", "4096x1", "4096x2", "8192x1", "16384x1", "32768x1")
ALL_VARIANTS = ("baseline", "chunked_quack", "chunked_cublas", "stock_liger")
_DTYPE_MAP = {"bf16": torch.bfloat16, "fp16": torch.float16}
_L2_FLUSH_BYTES = 128 * 1024 * 1024
_GIB = 1024**3


def _emit(line: str = "", *, rank: int = 0) -> None:
    if rank == 0:
        sys.stdout.write(f"{line}\n")
        sys.stdout.flush()


def _local_tensor(t: torch.Tensor) -> torch.Tensor:
    return t.to_local() if isinstance(t, DTensor) else t


def _init_dist() -> tuple[int, int, int, torch.device]:
    """Initialize NCCL process group under ``torchrun``; fall back cleanly to single GPU otherwise."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl", device_id=device)
        return rank, world_size, local_rank, device
    torch.cuda.set_device(0)
    return 0, 1, 0, torch.device("cuda", 0)


def _barrier(world_size: int) -> None:
    if world_size > 1:
        dist.barrier()


def _all_reduce_max_float(value: float, device: torch.device, world_size: int) -> float:
    if world_size <= 1:
        return value
    t = torch.tensor(value, device=device, dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t.item())


def _all_reduce_min_float(value: float, device: torch.device, world_size: int) -> float:
    if world_size <= 1:
        return value
    t = torch.tensor(value, device=device, dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.MIN)
    return float(t.item())


class _MiniGemma4TrunkLayer(nn.Module):
    """Lightweight Gemma-4-width dense residual block producing real per-layer FSDP2 all_gather/reduce_scatter
    collectives and propagating backward gradients from head ``dx`` down to tied ``embed_tokens``."""

    def __init__(self, hidden: int, intermediate: int) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(hidden, eps=1e-6)
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)
        self.norm2 = nn.RMSNorm(hidden, eps=1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        mlp = self.down_proj(F.gelu(self.gate_proj(h), approximate="tanh") * self.up_proj(h))
        return x + self.norm2(mlp)


class _MiniGemma4TextModel(nn.Module):
    """Mimics ``Gemma4TextModel`` (``embed_tokens``, ``layers`` ModuleList, final ``norm``) for Halo FSDP2 discovery."""

    def __init__(self, vocab: int, hidden: int, intermediate: int, num_layers: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList([_MiniGemma4TrunkLayer(hidden, intermediate) for _ in range(num_layers)])
        self.norm = nn.RMSNorm(hidden, eps=1e-6)
        self.embed_scale = hidden**0.5

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed_tokens(input_ids) * self.embed_scale
        for layer in self.layers:
            h = layer(h)
        return self.norm(h)


class _MiniGemma4Composite(nn.Module):
    """Mimics ``Gemma4Model`` holding ``.language_model`` so ``apply_fsdp2_per_layer`` builds the exact same unit tree."""

    def __init__(self, vocab: int, hidden: int, intermediate: int, num_layers: int) -> None:
        super().__init__()
        self.language_model = _MiniGemma4TextModel(vocab, hidden, intermediate, num_layers)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.language_model(input_ids)


class _SimulatedGemma4FSDPModel(nn.Module):
    """Full-vocab Gemma 4 composite with tied ``embed_tokens``/``lm_head`` wrapped by Halo's ``apply_fsdp2_for_dp``."""

    def __init__(
        self,
        vocab: int,
        hidden: int,
        intermediate: int,
        num_layers: int,
        softcap: float,
    ) -> None:
        super().__init__()
        text_cfg = SimpleNamespace(
            model_type="gemma4_text",
            hidden_size=hidden,
            vocab_size=vocab,
            final_logit_softcapping=softcap,
            tie_word_embeddings=True,
        )
        self.config = SimpleNamespace(
            model_type="gemma4",
            text_config=text_cfg,
            vocab_size=vocab,
            tie_word_embeddings=True,
            get_text_config=lambda: text_cfg,
        )
        self.softcap = softcap
        self.model = _MiniGemma4Composite(vocab, hidden, intermediate, num_layers)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        # Exact Gemma 4 tied embedding <-> lm_head weight sharing (reserved for root FSDP2 unit by Halo).
        self.lm_head.weight = self.model.language_model.embed_tokens.weight
        self._init_weights(hidden)

    def _init_weights(self, hidden: int) -> None:
        with torch.no_grad():
            self.lm_head.weight.normal_(mean=0.0, std=hidden**-0.5)
            for layer in self.model.language_model.layers:
                layer.gate_proj.weight.normal_(mean=0.0, std=0.02)
                layer.up_proj.weight.normal_(mean=0.0, std=0.02)
                layer.down_proj.weight.normal_(mean=0.0, std=0.01)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        num_items_in_batch: torch.Tensor,
        *,
        variant: str,
        chunk_size: int,
        return_token_accuracy: bool,
        compact_ignored: bool = True,
        dp_group: dist.ProcessGroup | None = None,
    ) -> SimpleNamespace:
        with record_function("trunk_forward"):
            hidden = self.model(input_ids)

        with record_function(f"{variant}_head_forward"):
            if variant == "baseline":
                logits = self.lm_head(hidden)
                logits = logits / self.softcap
                logits = torch.tanh(logits)
                logits = logits * self.softcap
                loss = ForCausalLMLoss(
                    logits=logits,
                    labels=labels,
                    vocab_size=logits.shape[-1],
                    num_items_in_batch=num_items_in_batch,
                )
                return SimpleNamespace(loss=loss, logits=logits, token_accuracy=None)

            shift_targets = F.pad(labels, (0, 1), value=LABEL_IGNORE_INDEX)[..., 1:].reshape(-1).contiguous()
            flat_hidden = hidden.reshape(-1, hidden.shape[-1]).contiguous()

            if variant in ("chunked_quack", "chunked_cublas"):
                loss, predicted = chunked_linear_cross_entropy(
                    flat_hidden,
                    self.lm_head.weight,
                    shift_targets,
                    num_items_in_batch=num_items_in_batch,
                    ignore_index=LABEL_IGNORE_INDEX,
                    reduction="sum",
                    softcap=self.softcap,
                    return_predicted_tokens=return_token_accuracy,
                    chunk_size=chunk_size,
                    compact_ignored=compact_ignored,
                    dp_group=dp_group,
                    use_quack=(variant == "chunked_quack"),
                    tuned=False,
                )
            elif variant == "stock_liger":
                res = liger_fused_linear_cross_entropy(
                    flat_hidden,
                    self.lm_head.weight,
                    shift_targets,
                    None,
                    ignore_index=LABEL_IGNORE_INDEX,
                    reduction="sum",
                    softcap=self.softcap,
                    accum_dtype=torch.float32,
                    return_predicted_tokens=return_token_accuracy,
                )
                loss_sum = getattr(res, "loss", res)
                predicted = getattr(res, "predicted_tokens", None)
                loss = loss_sum / num_items_in_batch.to(device=loss_sum.device, dtype=loss_sum.dtype)
            else:
                raise ValueError(f"Unknown variant {variant!r}")

            token_accuracy = None
            if return_token_accuracy and predicted is not None:
                supervised = shift_targets != LABEL_IGNORE_INDEX
                token_accuracy = ((predicted == shift_targets) & supervised).sum() / supervised.sum().clamp(min=1)
            return SimpleNamespace(loss=loss, logits=None, token_accuracy=token_accuracy)


@dataclass(frozen=True)
class Point:
    seq: int
    batch: int

    @property
    def label(self) -> str:
        return f"{self.seq}x{self.batch}"

    @property
    def tokens(self) -> int:
        return self.seq * self.batch


@dataclass(frozen=True)
class DistributedParityReport:
    point: str
    variant: str
    loss_max_diff: float
    acc_diff: float
    tied_head_grad_cos: float
    tied_head_grad_ratio: float
    worst_trunk_grad_cos: float
    worst_trunk_param: str
    grad_norm_rel_diff: float
    passed: bool


@dataclass(frozen=True)
class DistributedTimingResult:
    point: str
    variant: str
    status: str
    fwd_ms: float | None = None
    metrics_ms: float | None = None
    bwd_ms: float | None = None
    optim_ms: float | None = None
    total_cuda_ms: float | None = None
    worst_rank_wall_ms: float | None = None
    p90_wall_ms: float | None = None
    peak_alloc_gib: float | None = None
    delta_alloc_gib: float | None = None
    error: str | None = None


def _parse_points(spec: str) -> list[Point]:
    points: list[Point] = []
    for raw in spec.split(","):
        item = raw.strip().lower()
        if not item:
            continue
        seq_s, sep, batch_s = item.partition("x")
        if not sep:
            raise ValueError(f"Invalid point {raw!r}; expected '<seq>x<batch>' (e.g. '4096x1').")
        points.append(Point(seq=int(seq_s), batch=int(batch_s)))
    if not points:
        raise ValueError("No benchmark points provided.")
    return points


def _build_distributed_sft_batch(
    point: Point,
    vocab_size: int,
    *,
    rank: int,
    world_size: int,
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build rank-distinct SFT microbatches with asymmetric completion lengths and cross-rank ``num_items_in_batch``."""
    gen = torch.Generator(device=device).manual_seed(seed + 1009 * rank)
    input_ids = torch.randint(0, vocab_size, (point.batch, point.seq), generator=gen, device=device, dtype=torch.long)
    labels = input_ids.clone()
    # Asymmetric prompt/completion splits across ranks (35% vs 65% supervised on 2 GPUs) mirror real SFT skew.
    supervised_frac = 0.35 + 0.30 * (rank % 2) if world_size > 1 else 0.50
    prompt_len = max(1, int(point.seq * (1.0 - supervised_frac)))
    labels[:, :prompt_len] = LABEL_IGNORE_INDEX
    num_items = (labels[:, 1:] != LABEL_IGNORE_INDEX).sum().to(device=device, dtype=torch.long)
    if world_size > 1:
        dist.all_reduce(num_items, op=dist.ReduceOp.SUM)
    return input_ids, labels, num_items


def _build_fsdp_model(
    *,
    vocab: int,
    hidden: int,
    intermediate: int,
    trunk_layers: int,
    softcap: float,
    dtype: torch.dtype,
    device: torch.device,
    world_size: int,
    reshard_after_forward: bool,
    fp32_reduce: bool,
    seed: int,
) -> _SimulatedGemma4FSDPModel:
    # Identical seed on every rank before FSDP2 sharding so both ranks start from the exact same parameter tensor.
    torch.manual_seed(seed)
    model = _SimulatedGemma4FSDPModel(vocab, hidden, intermediate, trunk_layers, softcap).to(
        device=device, dtype=dtype
    )
    if world_size > 1:
        apply_fsdp2_for_dp(
            model,
            dp_size=world_size,
            compute_dtype=dtype,
            fp32_reduce=fp32_reduce,
            reshard_after_forward=reshard_after_forward,
        )
    return model.train()


def _snapshot_local_grads(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: _local_tensor(param.grad).detach().float().clone()
        for name, param in model.named_parameters()
        if param.grad is not None
    }


def _cos_and_ratio_distributed(
    cand_local: torch.Tensor, ref_local: torch.Tensor, device: torch.device, world_size: int
) -> tuple[float, float]:
    """Exact global cosine similarity and L2 norm ratio over FSDP2-sharded ``DTensor`` local shards."""
    c = cand_local.float().reshape(-1)
    r = ref_local.float().reshape(-1)
    stats = torch.tensor(
        [float((c * r).sum().item()), float((c * c).sum().item()), float((r * r).sum().item())],
        device=device,
        dtype=torch.float64,
    )
    if world_size > 1:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    dot, c2, r2 = stats.tolist()
    denom = (c2 * r2) ** 0.5
    cos = dot / denom if denom > 0 else 1.0
    ratio = (c2 / r2) ** 0.5 if r2 > 0 else 1.0
    return cos, ratio


def _run_distributed_parity_checks(
    model: _SimulatedGemma4FSDPModel,
    candidates: list[str],
    point: Point,
    *,
    chunk_size: int,
    compact_ignored: bool,
    dp_group: dist.ProcessGroup | None,
    dtype: torch.dtype,
    rank: int,
    world_size: int,
    device: torch.device,
    seed: int,
) -> list[DistributedParityReport]:
    """Verify forward loss, flushed ``WorldMetrics``, sharded FSDP2 gradients, and clipped grad norm across ranks."""
    input_ids, labels, num_items = _build_distributed_sft_batch(
        point, model.config.vocab_size, rank=rank, world_size=world_size, device=device, seed=seed
    )
    inputs_dict = {"input_ids": input_ids, "labels": labels}

    def _run_once(variant: str) -> tuple[float, float, dict[str, torch.Tensor], float]:
        model.zero_grad(set_to_none=True)
        metrics = WorldMetrics()
        with torch.amp.autocast("cuda", dtype=dtype):
            outputs = model(
                input_ids,
                labels,
                num_items,
                variant=variant,
                chunk_size=chunk_size,
                return_token_accuracy=True,
                compact_ignored=compact_ignored,
                dp_group=dp_group,
            )
        if variant != "baseline":
            assert outputs.logits is None, f"{variant} materialized logits"
            assert outputs.token_accuracy is not None, f"{variant} returned token_accuracy=None"
        _record_loss_metrics(metrics, outputs, inputs_dict, labels, cp_shard=None, training=True)
        flushed = metrics.flush()
        outputs.loss.backward()
        grads = _snapshot_local_grads(model)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        loss_val = float(outputs.loss.item())
        acc_val = float(flushed["mean_token_accuracy"])
        model.zero_grad(set_to_none=True)
        del outputs, metrics
        torch.cuda.empty_cache()
        return loss_val, acc_val, grads, grad_norm

    ref_loss, ref_acc, ref_grads, ref_norm = _run_once("baseline")

    reports: list[DistributedParityReport] = []
    for variant in candidates:
        cand_loss, cand_acc, cand_grads, cand_norm = _run_once(variant)
        assert cand_grads.keys() == ref_grads.keys(), (
            f"{variant} grad keys mismatch: missing={sorted(ref_grads.keys() - cand_grads.keys())} "
            f"extra={sorted(cand_grads.keys() - ref_grads.keys())}"
        )

        loss_diff = _all_reduce_max_float(abs(cand_loss - ref_loss), device, world_size)
        acc_diff = abs(cand_acc - ref_acc)
        norm_rel = abs(cand_norm - ref_norm) / max(ref_norm, 1e-12)

        tied_cos, tied_ratio = 1.0, 1.0
        worst_trunk_cos = 1.0
        worst_trunk_name = "<none>"
        for name, ref_g in ref_grads.items():
            cos, ratio = _cos_and_ratio_distributed(cand_grads[name], ref_g, device, world_size)
            if "lm_head" in name or "embed_tokens" in name:
                tied_cos, tied_ratio = cos, ratio
            elif cos < worst_trunk_cos:
                worst_trunk_cos = cos
                worst_trunk_name = name

        passed = (
            loss_diff < 5e-3
            and acc_diff < 5e-3
            and tied_cos > 0.999
            and abs(tied_ratio - 1.0) < 2e-2
            and worst_trunk_cos > 0.999
            and norm_rel < 2e-2
        )
        reports.append(
            DistributedParityReport(
                point=point.label,
                variant=variant,
                loss_max_diff=loss_diff,
                acc_diff=acc_diff,
                tied_head_grad_cos=tied_cos,
                tied_head_grad_ratio=tied_ratio,
                worst_trunk_grad_cos=worst_trunk_cos,
                worst_trunk_param=worst_trunk_name,
                grad_norm_rel_diff=norm_rel,
                passed=passed,
            )
        )
    return reports


def _benchmark_distributed_variant(
    model: _SimulatedGemma4FSDPModel,
    optimizer: torch.optim.Optimizer | None,
    variant: str,
    point: Point,
    *,
    chunk_size: int,
    compact_ignored: bool,
    dp_group: dist.ProcessGroup | None,
    include_sft_metrics: bool,
    flush_world_metrics: bool,
    warmup: int,
    iters: int,
    dtype: torch.dtype,
    rank: int,
    world_size: int,
    device: torch.device,
    seed: int,
    l2_flush_buf: torch.Tensor,
) -> DistributedTimingResult:
    """Measure full 2-GPU FSDP2 SFT step (all_gather + fwd + metrics + bwd + reduce_scatter + clip + AdamW)."""
    model.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    _barrier(world_size)

    input_ids, labels, num_items = _build_distributed_sft_batch(
        point, model.config.vocab_size, rank=rank, world_size=world_size, device=device, seed=seed
    )
    inputs_dict = {"input_ids": input_ids, "labels": labels}

    def _one_step(record_events: bool):
        model.zero_grad(set_to_none=True)
        metrics = WorldMetrics()

        if record_events:
            e_start = torch.cuda.Event(enable_timing=True)
            e_fwd = torch.cuda.Event(enable_timing=True)
            e_met = torch.cuda.Event(enable_timing=True)
            e_bwd = torch.cuda.Event(enable_timing=True)
            e_opt = torch.cuda.Event(enable_timing=True)
            e_start.record()

        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=dtype):
            outputs = model(
                input_ids,
                labels,
                num_items,
                variant=variant,
                chunk_size=chunk_size,
                return_token_accuracy=include_sft_metrics,
                compact_ignored=compact_ignored,
                dp_group=dp_group,
            )
        if record_events:
            e_fwd.record()

        if include_sft_metrics:
            _record_loss_metrics(metrics, outputs, inputs_dict, labels, cp_shard=None, training=True)
            if flush_world_metrics:
                metrics.flush()
        if record_events:
            e_met.record()

        outputs.loss.backward()
        if record_events:
            e_bwd.record()

        if optimizer is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        if record_events:
            e_opt.record()

        del outputs, metrics
        if not record_events:
            return None
        torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return (
            e_start.elapsed_time(e_fwd),
            e_fwd.elapsed_time(e_met),
            e_met.elapsed_time(e_bwd),
            e_bwd.elapsed_time(e_opt),
            e_start.elapsed_time(e_opt),
            wall_ms,
        )

    oom_local = 0
    oom_msg = ""
    try:
        for _ in range(warmup):
            _one_step(record_events=False)
        torch.cuda.synchronize()
    except torch.cuda.OutOfMemoryError as exc:
        oom_local = 1
        oom_msg = str(exc).splitlines()[0][:160]
        model.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()

    # Keep all ranks synchronized on OOM so no rank enters collectives alone.
    oom_any = int(_all_reduce_max_float(float(oom_local), device, world_size))
    if oom_any:
        return DistributedTimingResult(point=point.label, variant=variant, status="oom", error=oom_msg or "peer OOM")

    _barrier(world_size)
    base_alloc = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)

    fwd_times: list[float] = []
    met_times: list[float] = []
    bwd_times: list[float] = []
    opt_times: list[float] = []
    tot_times: list[float] = []
    worst_wall_times: list[float] = []

    try:
        for _ in range(iters):
            l2_flush_buf.zero_()
            torch.cuda.synchronize()
            _barrier(world_size)
            f_ms, m_ms, b_ms, o_ms, t_ms, w_ms = _one_step(record_events=True)
            # Distributed step time is governed by the slowest rank.
            w_max = _all_reduce_max_float(w_ms, device, world_size)
            fwd_times.append(f_ms)
            met_times.append(m_ms)
            bwd_times.append(b_ms)
            opt_times.append(o_ms)
            tot_times.append(t_ms)
            worst_wall_times.append(w_max)
    except torch.cuda.OutOfMemoryError as exc:
        oom_local = 1
        oom_msg = str(exc).splitlines()[0][:160]
        model.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()

    oom_any = int(_all_reduce_max_float(float(oom_local), device, world_size))
    if oom_any:
        return DistributedTimingResult(point=point.label, variant=variant, status="oom", error=oom_msg or "peer OOM")

    peak_alloc_gib = _all_reduce_max_float(torch.cuda.max_memory_allocated(device) / _GIB, device, world_size)
    delta_alloc_gib = _all_reduce_max_float(
        (torch.cuda.max_memory_allocated(device) - base_alloc) / _GIB, device, world_size
    )
    sorted_wall = sorted(worst_wall_times)
    p90_idx = min(len(sorted_wall) - 1, int(0.9 * len(sorted_wall)))

    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    return DistributedTimingResult(
        point=point.label,
        variant=variant,
        status="ok",
        fwd_ms=_all_reduce_max_float(statistics.median(fwd_times), device, world_size),
        metrics_ms=_all_reduce_max_float(statistics.median(met_times), device, world_size),
        bwd_ms=_all_reduce_max_float(statistics.median(bwd_times), device, world_size),
        optim_ms=_all_reduce_max_float(statistics.median(opt_times), device, world_size),
        total_cuda_ms=_all_reduce_max_float(statistics.median(tot_times), device, world_size),
        worst_rank_wall_ms=statistics.median(worst_wall_times),
        p90_wall_ms=sorted_wall[p90_idx],
        peak_alloc_gib=peak_alloc_gib,
        delta_alloc_gib=delta_alloc_gib,
    )


def _collect_distributed_trace(
    model: _SimulatedGemma4FSDPModel,
    optimizer: torch.optim.Optimizer | None,
    variant: str,
    point: Point,
    *,
    trace_dir: Path,
    chunk_size: int,
    compact_ignored: bool,
    dp_group: dist.ProcessGroup | None,
    include_sft_metrics: bool,
    flush_world_metrics: bool,
    dtype: torch.dtype,
    rank: int,
    world_size: int,
    device: torch.device,
    seed: int,
) -> Path | None:
    model.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    _barrier(world_size)
    trace_dir.mkdir(parents=True, exist_ok=True)

    input_ids, labels, num_items = _build_distributed_sft_batch(
        point, model.config.vocab_size, rank=rank, world_size=world_size, device=device, seed=seed
    )
    inputs_dict = {"input_ids": input_ids, "labels": labels}

    def _step() -> None:
        model.zero_grad(set_to_none=True)
        metrics = WorldMetrics()
        with record_function(f"{variant}_step_forward"), torch.amp.autocast("cuda", dtype=dtype):
            outputs = model(
                input_ids,
                labels,
                num_items,
                variant=variant,
                chunk_size=chunk_size,
                return_token_accuracy=include_sft_metrics,
                compact_ignored=compact_ignored,
                dp_group=dp_group,
            )
        if include_sft_metrics:
            with record_function(f"{variant}_sft_metrics"):
                _record_loss_metrics(metrics, outputs, inputs_dict, labels, cp_shard=None, training=True)
                if flush_world_metrics:
                    metrics.flush()
        with record_function(f"{variant}_backward_and_reduce_scatter"):
            outputs.loss.backward()
        if optimizer is not None:
            with record_function(f"{variant}_clip_and_adamw"):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        del outputs, metrics

    oom_local = 0
    try:
        for _ in range(2):
            _step()
        torch.cuda.synchronize()
    except torch.cuda.OutOfMemoryError:
        oom_local = 1
        model.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()

    if int(_all_reduce_max_float(float(oom_local), device, world_size)):
        _emit(f"  trace {variant} @ {point.label}: OOM", rank=rank)
        return None

    _barrier(world_size)
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
        profile_memory=True,
        with_stack=False,
    ) as prof:
        _step()
        torch.cuda.synchronize()
    _barrier(world_size)

    out_path = trace_dir / f"gemma4_fsdp2_{variant}_{point.label}_c{chunk_size}_rank{rank}.json.gz"
    prof.export_chrome_trace(str(out_path))
    if rank == 0:
        _emit(f"\n=== Rank 0 Top CUDA Kernels: {variant} @ {point.label} (FSDP2 world={world_size}) ===", rank=rank)
        _emit(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=22), rank=rank)
        _emit(f"Saved traces: {out_path} (plus sibling ranks)", rank=rank)
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    return out_path


def _print_summary(
    points: list[Point],
    variants: list[str],
    results: dict[tuple[str, str], DistributedTimingResult],
    *,
    world_size: int,
    rank: int,
) -> None:
    if rank != 0:
        return
    _emit("")
    _emit(f"=== Gemma 4 26B-A4B Distributed FSDP2 SFT Comparison (world_size={world_size}) ===")
    header = (
        f"{'Point':<8} | {'Variant':<15} | {'Wall ms':>8} | {'CUDA ms':>8} {'(fwd/met/bwd/opt)':>26} | "
        f"{'vs Base':>8} | {'Peak GiB':>8} | {'ΔGiB':>7} | {'Saved GiB':>9}"
    )
    _emit(header)
    _emit("-" * len(header))
    for pt in points:
        base = results.get((pt.label, "baseline"))
        for variant in variants:
            res = results[(pt.label, variant)]
            if res.status != "ok":
                _emit(
                    f"{pt.label:<8} | {variant:<15} | {'OOM':>8} | {'OOM':>8} {'(--/--/--/--)':>26} | "
                    f"{'OOM':>8} | {'OOM':>8} | {'OOM':>7} | {'N/A':>9}"
                )
                continue
            split_s = f"({res.fwd_ms:5.1f}/{res.metrics_ms:4.1f}/{res.bwd_ms:5.1f}/{res.optim_ms:4.1f})"
            if variant == "baseline" or base is None:
                vs_base = "1.00x"
                saved = "+0.00"
            elif base.status == "ok":
                vs_base = f"{base.worst_rank_wall_ms / res.worst_rank_wall_ms:.2f}x"
                saved = f"{base.delta_alloc_gib - res.delta_alloc_gib:+.2f}"
            else:
                vs_base = "UNLOCKED"
                saved = "OOM->FIT"
            _emit(
                f"{pt.label:<8} | {variant:<15} | {res.worst_rank_wall_ms:8.2f} | {res.total_cuda_ms:8.2f} "
                f"{split_s:>26} | {vs_base:>8} | {res.peak_alloc_gib:8.2f} | {res.delta_alloc_gib:7.2f} | {saved:>9}"
            )
        _emit("-" * len(header))
    for variant in variants:
        if variant == "baseline":
            continue
        ratios = [
            results[(pt.label, "baseline")].worst_rank_wall_ms / results[(pt.label, variant)].worst_rank_wall_ms
            for pt in points
            if results.get((pt.label, "baseline")) is not None
            and results[(pt.label, "baseline")].status == "ok"
            and results[(pt.label, variant)].status == "ok"
        ]
        if ratios:
            geomean = statistics.geometric_mean(ratios)
            _emit(
                f"Geomean vs baseline ({variant}): {geomean:.2f}x across {len(ratios)} points "
                f"(min={min(ratios):.2f}x, max={max(ratios):.2f}x)"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--points", default=",".join(DEFAULT_POINTS), help="Comma-separated <seq>x<batch> points.")
    parser.add_argument(
        "--variants",
        default="baseline,chunked_quack,chunked_cublas",
        help=f"Comma-separated variants from {ALL_VARIANTS}.",
    )
    parser.add_argument("--include-stock-liger", action="store_true", help="Also run stock liger FLCE.")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--no-compact", action="store_true", help="Disable supervised-row compaction.")
    parser.add_argument(
        "--no-dp-balance", action="store_true", help="Disable cross-rank DP supervised-token rebalancing."
    )
    parser.add_argument("--parity-point", default="2048x1")
    parser.add_argument("--hidden-size", type=int, default=GEMMA4_HIDDEN)
    parser.add_argument("--intermediate-size", type=int, default=GEMMA4_DENSE_INTERMEDIATE)
    parser.add_argument("--vocab-size", type=int, default=GEMMA4_VOCAB)
    parser.add_argument("--softcap", type=float, default=GEMMA4_SOFTCAP)
    parser.add_argument(
        "--trunk-layers", type=int, default=4, help="Number of FSDP2-sharded Gemma-4-width trunk layers."
    )
    parser.add_argument(
        "--reshard-after-forward",
        action="store_true",
        help="Use FSDP2 FULL_SHARD instead of Halo's default SHARD_GRAD_OP (reshard_after_forward=False).",
    )
    parser.add_argument("--no-fp32-reduce", action="store_true", help="Disable FSDP2 fp32 gradient reduce_scatter.")
    parser.add_argument("--no-optim", action="store_true", help="Skip clip_grad_norm_ + fused AdamW step.")
    parser.add_argument("--no-sft-metrics", action="store_true", help="Skip SFTTrainer._record_loss_metrics.")
    parser.add_argument(
        "--no-metrics-flush",
        action="store_true",
        help="Record WorldMetrics locally without per-step dist.all_reduce flush.",
    )
    parser.add_argument("--dtype", choices=tuple(_DTYPE_MAP), default="bf16")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-parity", action="store_true")
    parser.add_argument("--trace-dir", type=Path, default=None)
    parser.add_argument("--trace-points", default="4096x1,16384x1")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("extra/bench_chunked_linear_ce.py requires CUDA GPUs.")

    rank, world_size, _local_rank, device = _init_dist()
    try:
        variants = [v.strip().lower() for v in args.variants.split(",") if v.strip()]
        if args.include_stock_liger and "stock_liger" not in variants:
            variants.append("stock_liger")
        unknown = [v for v in variants if v not in ALL_VARIANTS]
        if unknown:
            raise ValueError(f"Unknown variants {unknown}; expected subset of {ALL_VARIANTS}.")

        has_quack = _quack_dw_ops() is not None
        if "chunked_quack" in variants and not has_quack:
            _emit("WARNING: quack.gemm_interface unavailable; dropping 'chunked_quack'.", rank=rank)
            variants = [v for v in variants if v != "chunked_quack"]

        dtype = _DTYPE_MAP[args.dtype]
        points = _parse_points(args.points)
        include_sft_metrics = not args.no_sft_metrics
        flush_world_metrics = not args.no_metrics_flush
        fp32_reduce = not args.no_fp32_reduce
        compact_ignored = not args.no_compact
        dp_group = dist.group.WORLD if (world_size > 1 and not args.no_dp_balance) else None

        patch_loss_utils_cross_entropy()

        gpu_name = torch.cuda.get_device_name(device)
        total_mem_gib = torch.cuda.get_device_properties(device).total_memory / _GIB
        fsdp_mode = (
            "disabled (1 GPU)"
            if world_size == 1
            else ("FULL_SHARD" if args.reshard_after_forward else "SHARD_GRAD_OP")
        )
        _emit(
            f"GPU: {world_size}x {gpu_name} ({total_mem_gib:.1f} GiB/GPU) | FSDP2={fsdp_mode} "
            f"(fp32_reduce={fp32_reduce}) | trunk_layers={args.trunk_layers} | optim={not args.no_optim}",
            rank=rank,
        )
        _emit(
            f"Gemma 4 tied head: H={args.hidden_size}, V={args.vocab_size}, softcap={args.softcap}, "
            f"chunk_size={args.chunk_size}, compact={compact_ignored}, dp_balance={dp_group is not None}, "
            f"dtype={args.dtype}, sft_metrics={include_sft_metrics} (flush={flush_world_metrics}), quack={has_quack}",
            rank=rank,
        )

        # Rank-fenced kernel pre-warming (mirrors Halo's pre-training barrier fence before collectives).
        if any(v in ("chunked_quack", "chunked_cublas") for v in variants):
            _barrier(world_size)
            warm_chunked_linear_ce_kernels(
                min(args.vocab_size, 1024),
                args.hidden_size,
                dtype=dtype,
                device=device,
                softcap=args.softcap,
                chunk_size=16,
                use_quack=("chunked_quack" in variants),
                tuned=False,
            )
            _barrier(world_size)

        model = _build_fsdp_model(
            vocab=args.vocab_size,
            hidden=args.hidden_size,
            intermediate=args.intermediate_size,
            trunk_layers=args.trunk_layers,
            softcap=args.softcap,
            dtype=dtype,
            device=device,
            world_size=world_size,
            reshard_after_forward=args.reshard_after_forward,
            fp32_reduce=fp32_reduce,
            seed=args.seed,
        )

        parity_reports: list[DistributedParityReport] = []
        candidates = [v for v in variants if v != "baseline"]
        if not args.skip_parity and "baseline" in variants and candidates:
            parity_pt = _parse_points(args.parity_point)[0]
            _emit(f"\n--- Distributed FSDP2 Parity ({parity_pt.label}, world_size={world_size}) ---", rank=rank)
            parity_reports = _run_distributed_parity_checks(
                model,
                candidates,
                parity_pt,
                chunk_size=args.chunk_size,
                compact_ignored=compact_ignored,
                dp_group=dp_group,
                dtype=dtype,
                rank=rank,
                world_size=world_size,
                device=device,
                seed=args.seed,
            )
            for rep in parity_reports:
                _emit(
                    f"  {rep.variant:<15}: loss Δ={rep.loss_max_diff:.2e} acc Δ={rep.acc_diff:.2e} | "
                    f"tied_head_grad cos={rep.tied_head_grad_cos:.6f} ratio={rep.tied_head_grad_ratio:.5f} | "
                    f"worst_trunk cos={rep.worst_trunk_grad_cos:.6f} ({rep.worst_trunk_param}) | "
                    f"grad_norm relΔ={rep.grad_norm_rel_diff:.2e} | {'PASS' if rep.passed else 'FAIL'}",
                    rank=rank,
                )
                if not rep.passed:
                    raise AssertionError(f"Distributed FSDP2 parity failed for {rep.variant}: {rep}")

        optimizer = (
            None if args.no_optim else torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.0, fused=True)
        )
        # Materialize optimizer state once so steady-state timing and delta-memory exclude step-0 state alloc.
        if optimizer is not None:
            p0 = _parse_points("1024x1")[0]
            ids0, lbl0, ni0 = _build_distributed_sft_batch(
                p0, args.vocab_size, rank=rank, world_size=world_size, device=device, seed=args.seed
            )
            with torch.amp.autocast("cuda", dtype=dtype):
                out0 = model(
                    ids0,
                    lbl0,
                    ni0,
                    variant="baseline",
                    chunk_size=args.chunk_size,
                    return_token_accuracy=False,
                )
            out0.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            model.zero_grad(set_to_none=True)
            del out0, ids0, lbl0, ni0
            gc.collect()
            torch.cuda.empty_cache()
            _barrier(world_size)

        l2_flush_buf = torch.empty(_L2_FLUSH_BYTES // 4, dtype=torch.int32, device=device)
        results: dict[tuple[str, str], DistributedTimingResult] = {}

        for pt in points:
            _emit(f"\n--- Point {pt.label} ({pt.tokens} tokens/GPU, {pt.tokens * world_size} global) ---", rank=rank)
            for variant in variants:
                res = _benchmark_distributed_variant(
                    model,
                    optimizer,
                    variant,
                    pt,
                    chunk_size=args.chunk_size,
                    compact_ignored=compact_ignored,
                    dp_group=dp_group,
                    include_sft_metrics=include_sft_metrics,
                    flush_world_metrics=flush_world_metrics,
                    warmup=args.warmup,
                    iters=args.iters,
                    dtype=dtype,
                    rank=rank,
                    world_size=world_size,
                    device=device,
                    seed=args.seed,
                    l2_flush_buf=l2_flush_buf,
                )
                results[(pt.label, variant)] = res
                if res.status == "ok":
                    _emit(
                        f"  {variant:<15}: wall={res.worst_rank_wall_ms:7.2f} ms (CUDA {res.total_cuda_ms:7.2f} | "
                        f"fwd={res.fwd_ms:5.1f} met={res.metrics_ms:4.1f} bwd={res.bwd_ms:5.1f} opt={res.optim_ms:4.1f}) "
                        f"| peak={res.peak_alloc_gib:6.2f} GiB (Δ={res.delta_alloc_gib:6.2f} GiB)",
                        rank=rank,
                    )
                else:
                    _emit(f"  {variant:<15}: OOM ({res.error})", rank=rank)

        _print_summary(points, variants, results, world_size=world_size, rank=rank)

        trace_paths: list[str] = []
        if args.trace_dir is not None:
            for pt in _parse_points(args.trace_points):
                for variant in variants:
                    path = _collect_distributed_trace(
                        model,
                        optimizer,
                        variant,
                        pt,
                        trace_dir=args.trace_dir,
                        chunk_size=args.chunk_size,
                        compact_ignored=compact_ignored,
                        dp_group=dp_group,
                        include_sft_metrics=include_sft_metrics,
                        flush_world_metrics=flush_world_metrics,
                        dtype=dtype,
                        rank=rank,
                        world_size=world_size,
                        device=device,
                        seed=args.seed,
                    )
                    if path is not None and rank == 0:
                        trace_paths.append(str(path))

        if args.json_out is not None and rank == 0:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "gpu": gpu_name,
                "world_size": world_size,
                "total_mem_gib": total_mem_gib,
                "fsdp_mode": fsdp_mode,
                "quack_available": has_quack,
                "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "parity": [asdict(r) for r in parity_reports],
                "results": [asdict(results[(pt.label, v)]) for pt in points for v in variants],
                "traces": trace_paths,
            }
            args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            _emit(f"\nWrote JSON results to {args.json_out}", rank=rank)

        return 0
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
