#!/usr/bin/env python3
"""Cold-L2 isolated GPU benchmark for optimizations #3 (deferred expert grad division) and #4 (fused multi-tensor grad norm).

Reproduces Gemma 4 26B-A4B EP2's exact per-rank gradient footprint (~26.3 GB across ~510 sharded tensors):
- ``expert`` bucket: 60 bf16 tensors (30 layers x [64, 2816, 1408] + [64, 704, 2816] = 22.84 GB)
- ``fsdp_full`` bucket: 420 bf16 tensors (30 layers attention/MLP/norms + sharded vocab = 3.43 GB)
- ``other`` bucket: 60 fp32 tensors (30 layers router proj + scale = 0.04 GB)

Benchmarks three isolated workloads with a 128 MiB L2 cache flush before every timed iteration:
1. (#4) Gradient L2 norm-squared: ``torch._foreach_norm`` (3 buckets) vs ``fused_grad_norm_sq`` (3 buckets)
2. (#3) Expert gradient division + ``AdamWBF16.step()``: in-place ``div_(2)`` + step vs deferred ``1/2`` + step
3. (#3 + #4) Combined post-backward grad-prep + optimizer step tail
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time

import torch
import torch.nn as nn

from halo.kernels.fused_grad_norm import fused_grad_norm_sq
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.parallelism.grad_clipping import clip_coefficient

GEMMA4_NUM_LAYERS = 30
GEMMA4_HIDDEN = 2816
GEMMA4_EXPERT_INTERMEDIATE = 704
GEMMA4_SHARED_INTERMEDIATE = 2112
GEMMA4_EXPERTS_PER_RANK = 64
GEMMA4_VOCAB = 262144
GEMMA4_EP_SIZE = 2


def _emit(line: str = "") -> None:
    sys.stdout.write(f"{line}\n")
    sys.stdout.flush()


def _flush_l2(buf: torch.Tensor) -> None:
    buf.zero_()


def _bench_cuda(fn, *, flush_buf: torch.Tensor, warmup: int, iters: int) -> tuple[float, float]:
    for _ in range(warmup):
        _flush_l2(flush_buf)
        fn()
    torch.cuda.synchronize()

    times_ms: list[float] = []
    for _ in range(iters):
        _flush_l2(flush_buf)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times_ms.append(start.elapsed_time(end))
    return statistics.median(times_ms), min(times_ms)


def _foreach_norm_sq(shards: list[torch.Tensor]) -> torch.Tensor:
    norms = torch._foreach_norm(shards, dtype=torch.float32)
    return torch.linalg.vector_norm(torch.stack(norms)).pow(2)


def _build_gemma4_ep2_buckets(num_layers: int = GEMMA4_NUM_LAYERS):
    """Build realistic per-rank Gemma 4 26B-A4B EP2 gradient buckets + AdamWBF16 parameters."""
    device = torch.device("cuda")
    expert_params: list[tuple[str, nn.Parameter]] = []
    fsdp_params: list[tuple[str, nn.Parameter]] = []
    other_params: list[tuple[str, nn.Parameter]] = []

    for layer in range(num_layers):
        # 64 local experts per EP2 rank
        gu = nn.Parameter(
            torch.randn(
                GEMMA4_EXPERTS_PER_RANK,
                GEMMA4_HIDDEN,
                2 * GEMMA4_EXPERT_INTERMEDIATE,
                device=device,
                dtype=torch.bfloat16,
            )
            * 0.02
        )
        dn = nn.Parameter(
            torch.randn(
                GEMMA4_EXPERTS_PER_RANK, GEMMA4_EXPERT_INTERMEDIATE, GEMMA4_HIDDEN, device=device, dtype=torch.bfloat16
            )
            * 0.02
        )
        gu.grad = torch.randn_like(gu) * 0.01
        dn.grad = torch.randn_like(dn) * 0.01
        expert_params.append((f"layers.{layer}.experts.gate_up", gu))
        expert_params.append((f"layers.{layer}.experts.down", dn))

        # FSDP2-sharded (/2 across EP2) dense layer weights (attention + shared MLP + norms)
        is_global = (layer + 1) % 6 == 0
        q_dim = 16 * (512 if is_global else 256)
        kv_dim = 2 * 512 if is_global else 8 * 256
        layer_shapes = [
            ("q_proj", (q_dim // GEMMA4_EP_SIZE, GEMMA4_HIDDEN)),
            ("k_proj", (kv_dim // GEMMA4_EP_SIZE, GEMMA4_HIDDEN)),
            ("o_proj", (GEMMA4_HIDDEN // GEMMA4_EP_SIZE, q_dim)),
            ("mlp_gate", (GEMMA4_SHARED_INTERMEDIATE // GEMMA4_EP_SIZE, GEMMA4_HIDDEN)),
            ("mlp_up", (GEMMA4_SHARED_INTERMEDIATE // GEMMA4_EP_SIZE, GEMMA4_HIDDEN)),
            ("mlp_down", (GEMMA4_HIDDEN // GEMMA4_EP_SIZE, GEMMA4_SHARED_INTERMEDIATE)),
        ]
        if not is_global:
            layer_shapes.append(("v_proj", (kv_dim // GEMMA4_EP_SIZE, GEMMA4_HIDDEN)))
        for idx in range(7):
            layer_shapes.append((f"norm_{idx}", (GEMMA4_HIDDEN // GEMMA4_EP_SIZE,)))
        for suffix, shape in layer_shapes:
            p = nn.Parameter(torch.randn(shape, device=device, dtype=torch.bfloat16) * 0.02)
            p.grad = torch.randn_like(p) * 0.01
            fsdp_params.append((f"layers.{layer}.{suffix}", p))

        # Replicated fp32 router weights
        r_proj = nn.Parameter(torch.randn(128, GEMMA4_HIDDEN, device=device, dtype=torch.float32) * 0.02)
        r_scale = nn.Parameter(torch.randn(GEMMA4_HIDDEN, device=device, dtype=torch.float32) * 0.02)
        r_proj.grad = torch.randn_like(r_proj) * 0.01
        r_scale.grad = torch.randn_like(r_scale) * 0.01
        other_params.append((f"layers.{layer}.router.proj", r_proj))
        other_params.append((f"layers.{layer}.router.scale", r_scale))

    # FSDP2-sharded tied embedding / lm_head
    embed = nn.Parameter(
        torch.randn(GEMMA4_VOCAB // GEMMA4_EP_SIZE, GEMMA4_HIDDEN, device=device, dtype=torch.bfloat16) * 0.02
    )
    embed.grad = torch.randn_like(embed) * 0.01
    fsdp_params.append(("embed_tokens.weight", embed))

    return expert_params, fsdp_params, other_params


def _bytes_of(tensors: list[torch.Tensor]) -> int:
    return sum(t.numel() * t.element_size() for t in tensors)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=int, default=GEMMA4_NUM_LAYERS, help="Number of Gemma 4 layers (default: 30)")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=15)
    parser.add_argument(
        "--skip-optimizer", action="store_true", help="Benchmark grad norm (#4) only (saves ~75 GB VRAM)"
    )
    args = parser.parse_args()

    device_name = torch.cuda.get_device_name(0)
    free_gb, total_gb = (b / 1e9 for b in torch.cuda.mem_get_info())
    _emit(f"GPU: {device_name} ({free_gb:.1f} / {total_gb:.1f} GB free)")

    t0 = time.perf_counter()
    torch.manual_seed(0)
    expert_named, fsdp_named, other_named = _build_gemma4_ep2_buckets(args.layers)
    expert_grads = [p.grad for _, p in expert_named]
    fsdp_grads = [p.grad for _, p in fsdp_named]
    other_grads = [p.grad for _, p in other_named]
    all_grads = expert_grads + fsdp_grads + other_grads

    exp_gb = _bytes_of(expert_grads) / 1e9
    fsdp_gb = _bytes_of(fsdp_grads) / 1e9
    other_gb = _bytes_of(other_grads) / 1e9
    total_gb_grads = _bytes_of(all_grads) / 1e9
    _emit(
        f"Built {args.layers} Gemma 4 EP2 layers in {time.perf_counter() - t0:.1f}s: "
        f"{len(expert_grads)} expert ({exp_gb:.2f} GB) + {len(fsdp_grads)} fsdp ({fsdp_gb:.2f} GB) "
        f"+ {len(other_grads)} other ({other_gb:.2f} GB) = {len(all_grads)} tensors, {total_gb_grads:.2f} GB grads"
    )

    flush_buf = torch.empty(128 * 1024 * 1024 // 4, device="cuda", dtype=torch.float32)

    # Verify numerical parity before timing.
    ref_norm = (
        _foreach_norm_sq(expert_grads) * 0.25 + _foreach_norm_sq(fsdp_grads) + _foreach_norm_sq(other_grads)
    ).sqrt()
    fused_norm = (
        fused_grad_norm_sq(expert_grads, device="cuda") * 0.25
        + fused_grad_norm_sq(fsdp_grads, device="cuda")
        + fused_grad_norm_sq(other_grads, device="cuda")
    ).sqrt()
    rel_err = ((fused_norm - ref_norm).abs() / ref_norm.clamp_min(1e-12)).item()
    _emit(f"\n[Parity #4] ref_norm={ref_norm.item():.6f}, fused_norm={fused_norm.item():.6f}, rel_err={rel_err:.2e}")

    # 1. Benchmark #4: Grad L2 Norm (3 buckets)
    def run_foreach_norm():
        e = _foreach_norm_sq(expert_grads)
        f = _foreach_norm_sq(fsdp_grads)
        o = _foreach_norm_sq(other_grads)
        return (e + f + o).sqrt()

    def run_fused_norm():
        e = fused_grad_norm_sq(expert_grads, device="cuda") * 0.25
        f = fused_grad_norm_sq(fsdp_grads, device="cuda")
        o = fused_grad_norm_sq(other_grads, device="cuda")
        return (e + f + o).sqrt()

    norm_base_med, norm_base_min = _bench_cuda(
        run_foreach_norm, flush_buf=flush_buf, warmup=args.warmup, iters=args.iters
    )
    norm_opt_med, norm_opt_min = _bench_cuda(run_fused_norm, flush_buf=flush_buf, warmup=args.warmup, iters=args.iters)

    norm_base_bw = total_gb_grads / (norm_base_med / 1e3) / 1e3  # TB/s
    norm_opt_bw = total_gb_grads / (norm_opt_med / 1e3) / 1e3  # TB/s
    _emit("\n=== #4: Multi-Tensor Gradient L2 Norm (3 buckets, cold L2) ===")
    _emit(
        f"  Baseline (_foreach_norm):    median={norm_base_med:.3f} ms  min={norm_base_min:.3f} ms  ({norm_base_bw:.2f} TB/s)"
    )
    _emit(
        f"  Fused Triton (grad_norm_sq): median={norm_opt_med:.3f} ms  min={norm_opt_min:.3f} ms  ({norm_opt_bw:.2f} TB/s)"
    )
    _emit(f"  Speedup: {norm_base_med / norm_opt_med:.2f}x  |  Saved: {norm_base_med - norm_opt_med:+.3f} ms/step")

    # 2. Benchmark #3 isolated: in-place expert div_(2)
    def run_inplace_div():
        for g in expert_grads:
            g.div_(2)

    div_med, div_min = _bench_cuda(run_inplace_div, flush_buf=flush_buf, warmup=args.warmup, iters=args.iters)
    div_bw = (2.0 * exp_gb) / (div_med / 1e3) / 1e3  # read + write
    _emit("\n=== #3 (isolated): In-place Expert Grad div_(2) (cold L2) ===")
    _emit(f"  Baseline (60x grad.div_(2)): median={div_med:.3f} ms  min={div_min:.3f} ms  ({div_bw:.2f} TB/s R+W)")
    _emit("  Deferred (AdamWBF16 scale):  0.000 ms (eliminated)")

    if args.skip_optimizer:
        return

    # 3. Benchmark #3 + #4 with full AdamWBF16.step()
    all_named = expert_named + fsdp_named + other_named
    opt = AdamWBF16(all_named, lr=1e-4, use_triton=True)
    expert_ids = frozenset(id(p) for _, p in expert_named)
    clip_coeff = clip_coefficient(1.0, ref_norm)

    # Materialize AdamWBF16 moments with one warm step (zero lr / tiny grads won't overflow).
    opt.defer_grad_scale(clip_coeff)
    opt.step()
    torch.cuda.synchronize()
    # Refresh grads cleanly (in-place div_(2) above shrank expert_grads).
    for g in expert_grads:
        g.normal_(0.0, 0.01)

    def run_step_only_baseline():
        for g in expert_grads:
            g.div_(2)
        opt.defer_grad_scale(clip_coeff)
        opt.step()

    def run_step_only_deferred():
        opt.defer_param_grad_scale(expert_ids, 0.5)
        opt.defer_grad_scale(clip_coeff)
        opt.step()

    step_base_med, step_base_min = _bench_cuda(
        run_step_only_baseline, flush_buf=flush_buf, warmup=args.warmup, iters=args.iters
    )
    for g in expert_grads:
        g.normal_(0.0, 0.01)
    step_opt_med, step_opt_min = _bench_cuda(
        run_step_only_deferred, flush_buf=flush_buf, warmup=args.warmup, iters=args.iters
    )

    _emit("\n=== #3 (with AdamWBF16.step()): div_(2) + step vs deferred + step (cold L2) ===")
    _emit(f"  Baseline (div_(2) + AdamWBF16):  median={step_base_med:.3f} ms  min={step_base_min:.3f} ms")
    _emit(f"  Deferred (scale + AdamWBF16):    median={step_opt_med:.3f} ms  min={step_opt_min:.3f} ms")
    _emit(f"  Speedup: {step_base_med / step_opt_med:.2f}x  |  Saved: {step_base_med - step_opt_med:+.3f} ms/step")

    # 4. Combined #3 + #4 tail: div + norm + clip_coeff + AdamWBF16.step()
    for g in expert_grads:
        g.normal_(0.0, 0.01)

    def run_combined_baseline():
        for g in expert_grads:
            g.div_(2)
        norm = (_foreach_norm_sq(expert_grads) + _foreach_norm_sq(fsdp_grads) + _foreach_norm_sq(other_grads)).sqrt()
        opt.defer_grad_scale(clip_coefficient(1.0, norm))
        opt.step()

    def run_combined_optimized():
        opt.defer_param_grad_scale(expert_ids, 0.5)
        norm = (
            fused_grad_norm_sq(expert_grads, device="cuda") * 0.25
            + fused_grad_norm_sq(fsdp_grads, device="cuda")
            + fused_grad_norm_sq(other_grads, device="cuda")
        ).sqrt()
        opt.defer_grad_scale(clip_coefficient(1.0, norm))
        opt.step()

    comb_base_med, comb_base_min = _bench_cuda(
        run_combined_baseline, flush_buf=flush_buf, warmup=args.warmup, iters=args.iters
    )
    for g in expert_grads:
        g.normal_(0.0, 0.01)
    comb_opt_med, comb_opt_min = _bench_cuda(
        run_combined_optimized, flush_buf=flush_buf, warmup=args.warmup, iters=args.iters
    )

    _emit("\n=== Combined (#3 + #4): Post-Backward Grad-Prep + Clip + AdamWBF16.step() (cold L2) ===")
    _emit(f"  Baseline (div_ + _foreach_norm + step):    median={comb_base_med:.3f} ms  min={comb_base_min:.3f} ms")
    _emit(f"  Optimized (deferred + fused_norm + step):  median={comb_opt_med:.3f} ms  min={comb_opt_min:.3f} ms")
    _emit(f"  Speedup: {comb_base_med / comb_opt_med:.2f}x  |  Saved: {comb_base_med - comb_opt_med:+.3f} ms/step")


if __name__ == "__main__":
    main()
