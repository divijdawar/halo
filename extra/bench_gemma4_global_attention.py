#!/usr/bin/env python
"""Isolated Gemma 4 26B-A4B global attention (``head_dim=512``) benchmark: baseline vs chunked cuBLASLt + Triton.

Mirrors the exact 5 global attention layers of ``google/gemma-4-26B-A4B-it``
(``scripts/benchmarks/reference/configs/gemma4-26b-a4b-sft-ep2.yaml``):
- 16 query heads, 2 KV heads (8:1 GQA), ``head_dim = 512``, ``scaling = 1.0``, RMS-normed distinct ``K`` and ``V``
  (Gemma 4 applies weighted ``k_norm`` + RoPE to ``K`` and weightless ``v_norm`` to ``V``).
- Multi-layer stack (default ``--layers 5``, matching all 5 global layers held live across forward before reverse-order
  backward, with distinct per-layer tensors so L2 is not artificially hot on one buffer).
- Variants compared side-by-side on identical inputs and seeds:
  - ``baseline_halo``: unmodified Halo ``sdpa_flex_sliding`` path (``HALO_CHUNKED_GLOBAL_ATTENTION=0``: 2 GiB budgeted
    ``_matmul_global_attention`` at <=4k B=1, falling back to PyTorch mem-efficient SDPA + ``repeat_kv`` past 2 GiB).
  - ``sdpa_efficient``: PyTorch ``SDPBackend.EFFICIENT_ATTENTION`` + ``repeat_kv`` at every shape.
  - ``chunked_triton``: ``halo.kernels.chunked_global_attention`` (cuBLASLt ``bmm_fp32`` + fused Triton online-softmax
    forward and recomputed backward).

Usage (inside the Halo Blackwell container on 1 GPU):
    # Full Gemma 4 global-layer sweep (5 layers, 1k..32k, parity gate + L2-flushed timing)
    python extra/bench_gemma4_global_attention.py

    # Focus on the 8k bottleneck + 16k/32k scaling, including pure SDPA
    python extra/bench_gemma4_global_attention.py \\
        --points 4096x1,8192x1,16384x1,32768x1 \\
        --variants baseline_halo,sdpa_efficient,chunked_triton

    # Single-layer isolation with fp64 parity check and Perfetto Chrome traces
    python extra/bench_gemma4_global_attention.py \\
        --layers 1 --points 4096x1,8192x1 --fp64-ref --trace-dir /tmp/global_attn_traces
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import os
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.profiler import ProfilerActivity, profile, record_function

from halo.kernels.chunked_global_attention import (
    chunked_global_attention,
    warm_chunked_global_attention_kernels,
)
from halo.models.attention.backend_setup import patch_sdpa_for_wide_heads
from halo.models.attention.sdpa_flex_sliding import flex_sliding_attention, row_key_intervals

# Gemma 4 26B-A4B global attention geometry (google/gemma-4-26B-A4B-it).
GEMMA4_HEADS = 16
GEMMA4_KV_HEADS = 2
GEMMA4_HEAD_DIM = 512
GEMMA4_SCALE = 1.0
GEMMA4_GLOBAL_LAYERS = 5

DEFAULT_POINTS = ("1024x1", "2048x1", "4096x1", "4096x2", "8192x1", "16384x1", "32768x1")
ALL_VARIANTS = ("baseline_halo", "sdpa_efficient", "chunked_triton")
DEFAULT_VARIANTS = ("baseline_halo", "chunked_triton")
MASK_MODES = ("causal", "packed", "full")
_DTYPE_MAP = {"bf16": torch.bfloat16, "fp16": torch.float16}
_L2_FLUSH_BYTES = 128 * 1024 * 1024
_GIB = 1024**3


def _emit(line: str = "") -> None:
    sys.stdout.write(f"{line}\n")
    sys.stdout.flush()


def _parse_point(spec: str) -> tuple[int, int]:
    parts = spec.lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"Point {spec!r} must have format '<seq>x<batch>' (e.g. '8192x1').")
    seq, batch = int(parts[0]), int(parts[1])
    if seq <= 0 or batch <= 0:
        raise ValueError(f"Point {spec!r} must have positive seq and batch.")
    return seq, batch


def _fro_rel_err(got: torch.Tensor, want: torch.Tensor) -> float:
    got_f = got.detach().float()
    want_f = want.detach().float()
    denom = float(want_f.norm().item())
    diff = float((got_f - want_f).norm().item())
    return diff if denom == 0.0 else diff / denom


def _max_abs_err(got: torch.Tensor, want: torch.Tensor) -> float:
    return float((got.detach().float() - want.detach().float()).abs().max().item())


def _rms_normed(*shape: int, dtype: torch.dtype, device: torch.device, generator: torch.Generator) -> torch.Tensor:
    x = torch.randn(*shape, device=device, dtype=torch.float32, generator=generator)
    return (x * x.pow(2).mean(dim=-1, keepdim=True).rsqrt()).to(dtype)


def _make_causal_module(heads: int, kv_heads: int, head_dim: int) -> SimpleNamespace:
    """Minimal module object matching ``sdpa_flex_sliding.flex_sliding_attention`` expectations."""
    return SimpleNamespace(
        is_causal=True,
        sliding_window=None,
        head_dim=head_dim,
        num_key_value_groups=heads // kv_heads,
        config=SimpleNamespace(
            num_attention_heads=heads,
            num_key_value_heads=kv_heads,
            head_dim=head_dim,
            global_head_dim=head_dim,
            attention_bias=False,
        ),
    )


def _build_packed_mask(batch: int, seq: int, device: torch.device) -> torch.Tensor:
    """Build realistic packed multi-document causal boolean masks ``[B, 1, S, S]`` with distinct splits per row."""
    rows: list[torch.Tensor] = []
    for b in range(batch):
        # 3-4 uneven documents per row (matching FineWeb packed SFT sequences).
        splits = [seq // 3 + (b * 137) % max(1, seq // 8), seq // 4, seq // 5]
        lengths: list[int] = []
        rem = seq
        for s in splits:
            take = max(1, min(rem, s))
            if take > 0:
                lengths.append(take)
                rem -= take
            if rem == 0:
                break
        if rem > 0:
            lengths.append(rem)
        doc = torch.cat([torch.full((n,), i, device=device, dtype=torch.int32) for i, n in enumerate(lengths)])
        pos = torch.arange(seq, device=device, dtype=torch.int32)
        rows.append((doc[:, None] == doc[None, :]) & (pos[None, :] <= pos[:, None]))
    return torch.stack(rows, dim=0).unsqueeze(1)


@dataclass(frozen=True)
class LayerInputs:
    """Pre-built distinct Q, K, V and upstream dO tensors for one global attention layer."""

    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    grad_out: torch.Tensor


@dataclass(frozen=True)
class Workload:
    """Multi-layer Gemma 4 global attention workload shared across variants at one ``(seq, batch)`` point."""

    seq: int
    batch: int
    heads: int
    kv_heads: int
    head_dim: int
    scale: float
    dtype: torch.dtype
    mask_mode: str
    layers: tuple[LayerInputs, ...]
    mask: torch.Tensor | None
    key_bounds: tuple[torch.Tensor, torch.Tensor] | None
    module: SimpleNamespace


def _build_workload(
    *,
    seq: int,
    batch: int,
    num_layers: int,
    heads: int,
    kv_heads: int,
    head_dim: int,
    scale: float,
    dtype: torch.dtype,
    mask_mode: str,
    seed: int,
    device: torch.device,
) -> Workload:
    layers: list[LayerInputs] = []
    for layer_idx in range(num_layers):
        gen = torch.Generator(device=device).manual_seed(seed + layer_idx * 1009 + seq * 7 + batch)
        q = _rms_normed(batch, heads, seq, head_dim, dtype=dtype, device=device, generator=gen)
        # Distinct K and V (matching Gemma 4 weighted k_norm+RoPE vs weightless v_norm).
        k = _rms_normed(batch, kv_heads, seq, head_dim, dtype=dtype, device=device, generator=gen)
        v = _rms_normed(batch, kv_heads, seq, head_dim, dtype=dtype, device=device, generator=gen)
        grad_out = torch.randn((batch, seq, heads, head_dim), device=device, dtype=dtype, generator=gen) * 0.1
        layers.append(LayerInputs(q=q, k=k, v=v, grad_out=grad_out))

    mask = _build_packed_mask(batch, seq, device) if mask_mode == "packed" else None
    key_bounds = row_key_intervals(mask) if mask is not None else None
    module = _make_causal_module(heads, kv_heads, head_dim)
    module.is_causal = mask_mode == "causal"
    return Workload(
        seq=seq,
        batch=batch,
        heads=heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        scale=scale,
        dtype=dtype,
        mask_mode=mask_mode,
        layers=tuple(layers),
        mask=mask,
        key_bounds=key_bounds,
        module=module,
    )


def _attention_flops(wl: Workload) -> tuple[float, float, float]:
    """Analytical forward, backward, and total FLOPs for the full layer stack."""
    per_layer_full_fwd = 4.0 * wl.batch * wl.heads * (wl.seq**2) * wl.head_dim
    if wl.mask_mode == "causal":
        per_layer_fwd = 0.5 * per_layer_full_fwd
    elif wl.mask_mode == "packed":
        assert wl.mask is not None
        density = float(wl.mask.float().mean().item())
        per_layer_fwd = density * per_layer_full_fwd
    else:
        per_layer_fwd = per_layer_full_fwd
    fwd = per_layer_fwd * len(wl.layers)
    bwd = 2.5 * fwd
    return fwd, bwd, fwd + bwd


def _make_leaves(wl: Workload) -> tuple[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], list[torch.Tensor]]:
    leaves: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    flat: list[torch.Tensor] = []
    for layer in wl.layers:
        q = layer.q.detach().clone().requires_grad_(True)
        k = layer.k.detach().clone().requires_grad_(True)
        v = layer.v.detach().clone().requires_grad_(True)
        leaves.append((q, k, v))
        flat.extend((q, k, v))
    return leaves, flat


@contextlib.contextmanager
def _variant_env(variant: str):
    """Configure Halo kernel env switches once outside the timed loop (zero per-layer Python overhead)."""
    if variant == "baseline_halo":
        with patch.dict(os.environ, {"HALO_CHUNKED_GLOBAL_ATTENTION": "0"}):
            yield
    elif variant == "chunked_triton":
        with patch.dict(os.environ, {"HALO_CHUNKED_GLOBAL_ATTENTION": "1"}):
            yield
    else:
        yield


def _run_layer_forward(variant: str, wl: Workload, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Run one layer forward returning ``[B, S, H, D]`` (caller enters ``_variant_env(variant)``)."""
    is_causal = wl.mask_mode == "causal"
    if variant == "baseline_halo":
        out, _ = flex_sliding_attention(
            wl.module,
            q,
            k,
            v,
            wl.mask,
            scaling=wl.scale,
            is_causal=is_causal if wl.mask is None else False,
        )
        return out
    if variant == "sdpa_efficient":
        group = wl.heads // wl.kv_heads
        kk = k.repeat_interleave(group, dim=1) if group > 1 else k
        vv = v.repeat_interleave(group, dim=1) if group > 1 else v
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
            out = F.scaled_dot_product_attention(
                q,
                kk,
                vv,
                attn_mask=wl.mask,
                is_causal=is_causal and wl.mask is None,
                scale=wl.scale,
            )
        return out.transpose(1, 2)
    if variant == "chunked_triton":
        return chunked_global_attention(
            q,
            k,
            v,
            wl.scale,
            is_causal=is_causal,
            key_bounds=wl.key_bounds,
        )
    raise ValueError(f"Unknown variant {variant!r}")


def _fp64_layer_reference(
    wl: Workload, layer: LayerInputs
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact fp64 math reference for one layer (only for moderate S where S^2 fits comfortably)."""
    group = wl.heads // wl.kv_heads
    q64 = layer.q.detach().double().requires_grad_(True)
    k64 = layer.k.detach().double().requires_grad_(True)
    v64 = layer.v.detach().double().requires_grad_(True)
    kk = k64.repeat_interleave(group, dim=1) if group > 1 else k64
    vv = v64.repeat_interleave(group, dim=1) if group > 1 else v64
    if wl.mask is None:
        with sdpa_kernel([SDPBackend.MATH]):
            out = F.scaled_dot_product_attention(
                q64, kk, vv, is_causal=wl.mask_mode == "causal", scale=wl.scale
            ).transpose(1, 2)
    else:
        scores = (q64 @ kk.transpose(-1, -2)) * wl.scale
        scores = scores.masked_fill(~wl.mask, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        out = (probs @ vv).transpose(1, 2)
    out.backward(layer.grad_out.double())
    assert q64.grad is not None and k64.grad is not None and v64.grad is not None
    return out.detach(), q64.grad.detach(), k64.grad.detach(), v64.grad.detach()


def _run_parity_single_layer(
    variant: str, wl: Workload
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    layer = wl.layers[0]
    q = layer.q.detach().clone().requires_grad_(True)
    k = layer.k.detach().clone().requires_grad_(True)
    v = layer.v.detach().clone().requires_grad_(True)
    with _variant_env(variant):
        out = _run_layer_forward(variant, wl, q, k, v)
        out.backward(layer.grad_out)
    assert q.grad is not None and k.grad is not None and v.grad is not None
    return out.detach(), q.grad.detach(), k.grad.detach(), v.grad.detach()


@dataclass
class ParityStats:
    out_rel: float
    dq_rel: float
    dk_rel: float
    dv_rel: float
    out_max_abs: float
    dq_max_abs: float
    dk_max_abs: float
    dv_max_abs: float
    finite: bool


def _compare_outputs(
    got: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ref: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> ParityStats:
    finite = all(bool(t.isfinite().all().item()) for t in got)
    return ParityStats(
        out_rel=_fro_rel_err(got[0], ref[0]),
        dq_rel=_fro_rel_err(got[1], ref[1]),
        dk_rel=_fro_rel_err(got[2], ref[2]),
        dv_rel=_fro_rel_err(got[3], ref[3]),
        out_max_abs=_max_abs_err(got[0], ref[0]),
        dq_max_abs=_max_abs_err(got[1], ref[1]),
        dk_max_abs=_max_abs_err(got[2], ref[2]),
        dv_max_abs=_max_abs_err(got[3], ref[3]),
        finite=finite,
    )


@dataclass
class BenchResult:
    point: str
    seq: int
    batch: int
    layers: int
    mask_mode: str
    dtype: str
    variant: str
    status: str
    error: str | None = None
    compile_s: float = 0.0
    fwd_ms: float = 0.0
    bwd_ms: float = 0.0
    total_ms: float = 0.0
    total_p10_ms: float = 0.0
    total_p90_ms: float = 0.0
    per_layer_total_ms: float = 0.0
    fwd_tflops: float = 0.0
    bwd_tflops: float = 0.0
    total_tflops: float = 0.0
    peak_gib: float = 0.0
    delta_peak_gib: float = 0.0
    parity_vs_ref: dict[str, float | bool] | None = None


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    idx = (len(ordered) - 1) * q
    lo = int(idx)
    hi = min(len(ordered) - 1, lo + 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _warm_variant(variant: str, dtype: torch.dtype, device: torch.device) -> float:
    t0 = time.perf_counter()
    if variant == "chunked_triton":
        with patch.dict(os.environ, {"HALO_CHUNKED_GLOBAL_ATTENTION": "1"}):
            warm_chunked_global_attention_kernels(dtype=dtype, device=device)
    torch.cuda.synchronize(device)
    return time.perf_counter() - t0


def _benchmark_variant(
    variant: str,
    wl: Workload,
    *,
    warmup: int,
    iters: int,
    l2_flush: torch.Tensor | None,
    trace_dir: Path | None,
    device: torch.device,
) -> BenchResult:
    point = f"{wl.seq}x{wl.batch}"
    fwd_flops, bwd_flops, total_flops = _attention_flops(wl)

    gc.collect()
    torch.cuda.empty_cache()

    try:
        compile_s = _warm_variant(variant, wl.dtype, device)
        leaves, flat = _make_leaves(wl)

        def step_fwd() -> list[torch.Tensor]:
            outs: list[torch.Tensor] = []
            for q, k, v in leaves:
                outs.append(_run_layer_forward(variant, wl, q, k, v))
            return outs

        def step_bwd(outs: list[torch.Tensor]) -> None:
            for layer_idx in range(len(wl.layers) - 1, -1, -1):
                outs[layer_idx].backward(wl.layers[layer_idx].grad_out)

        with _variant_env(variant):
            # Warmup iterations on this exact shape.
            for _ in range(warmup):
                for t in flat:
                    t.grad = None
                outs = step_fwd()
                step_bwd(outs)
                del outs
            torch.cuda.synchronize(device)

            # Measure peak memory and activation+scratch delta over one clean forward + backward pass.
            for t in flat:
                t.grad = None
            gc.collect()
            torch.cuda.empty_cache()
            base_alloc = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            outs = step_fwd()
            step_bwd(outs)
            del outs
            torch.cuda.synchronize(device)
            peak_bytes = torch.cuda.max_memory_allocated(device)
            peak_gib = peak_bytes / _GIB
            delta_peak_gib = max(0, peak_bytes - base_alloc) / _GIB

            # Timed iterations with optional L2 flush between every step.
            fwd_times: list[float] = []
            bwd_times: list[float] = []
            tot_times: list[float] = []
            for _ in range(iters):
                for t in flat:
                    t.grad = None
                if l2_flush is not None:
                    l2_flush.zero_()
                ev_start = torch.cuda.Event(enable_timing=True)
                ev_mid = torch.cuda.Event(enable_timing=True)
                ev_end = torch.cuda.Event(enable_timing=True)
                ev_start.record()
                outs = step_fwd()
                ev_mid.record()
                step_bwd(outs)
                ev_end.record()
                del outs
                torch.cuda.synchronize(device)
                f_ms = ev_start.elapsed_time(ev_mid)
                b_ms = ev_mid.elapsed_time(ev_end)
                fwd_times.append(f_ms)
                bwd_times.append(b_ms)
                tot_times.append(f_ms + b_ms)

            # Optional Chrome trace (1 clean step).
            if trace_dir is not None:
                trace_dir.mkdir(parents=True, exist_ok=True)
                for t in flat:
                    t.grad = None
                if l2_flush is not None:
                    l2_flush.zero_()
                torch.cuda.synchronize(device)
                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
                    with record_function(f"{variant}_fwd"):
                        outs = step_fwd()
                    with record_function(f"{variant}_bwd"):
                        step_bwd(outs)
                    del outs
                    torch.cuda.synchronize(device)
                trace_path = trace_dir / f"global_attn_{variant}_{wl.mask_mode}_{point}_L{len(wl.layers)}.json"
                prof.export_chrome_trace(str(trace_path))

        fwd_med = statistics.median(fwd_times)
        bwd_med = statistics.median(bwd_times)
        tot_med = statistics.median(tot_times)
        return BenchResult(
            point=point,
            seq=wl.seq,
            batch=wl.batch,
            layers=len(wl.layers),
            mask_mode=wl.mask_mode,
            dtype=str(wl.dtype).replace("torch.", ""),
            variant=variant,
            status="ok",
            compile_s=compile_s,
            fwd_ms=fwd_med,
            bwd_ms=bwd_med,
            total_ms=tot_med,
            total_p10_ms=_percentile(tot_times, 0.10),
            total_p90_ms=_percentile(tot_times, 0.90),
            per_layer_total_ms=tot_med / len(wl.layers),
            fwd_tflops=(fwd_flops / (fwd_med * 1e-3)) / 1e12 if fwd_med > 0 else 0.0,
            bwd_tflops=(bwd_flops / (bwd_med * 1e-3)) / 1e12 if bwd_med > 0 else 0.0,
            total_tflops=(total_flops / (tot_med * 1e-3)) / 1e12 if tot_med > 0 else 0.0,
            peak_gib=peak_gib,
            delta_peak_gib=delta_peak_gib,
        )
    except torch.cuda.OutOfMemoryError as exc:
        gc.collect()
        torch.cuda.empty_cache()
        return BenchResult(
            point=point,
            seq=wl.seq,
            batch=wl.batch,
            layers=len(wl.layers),
            mask_mode=wl.mask_mode,
            dtype=str(wl.dtype).replace("torch.", ""),
            variant=variant,
            status="oom",
            error=str(exc).splitlines()[0][:160],
        )
    except Exception as exc:
        gc.collect()
        torch.cuda.empty_cache()
        return BenchResult(
            point=point,
            seq=wl.seq,
            batch=wl.batch,
            layers=len(wl.layers),
            mask_mode=wl.mask_mode,
            dtype=str(wl.dtype).replace("torch.", ""),
            variant=variant,
            status="error",
            error=f"{type(exc).__name__}: {str(exc).splitlines()[0][:160]}",
        )


def _print_summary_table(results: list[BenchResult], baseline_variant: str) -> None:
    by_point_base: dict[str, BenchResult] = {
        r.point: r for r in results if r.variant == baseline_variant and r.status == "ok"
    }
    _emit()
    header = (
        f"{'Point':<9} {'Variant':<16} {'Status':<6} "
        f"{'Fwd(ms)':>8} {'Bwd(ms)':>8} {'Tot(ms)':>8} {'/Lyr':>7} "
        f"{'Speedup':>8} {'Saved':>9} {'TFLOPS':>7} {'ActGiB':>7} "
        f"{'OutErr':>8} {'dQErr':>8} {'dKErr':>8} {'dVErr':>8}"
    )
    _emit("=" * len(header))
    _emit(header)
    _emit("-" * len(header))
    prev_point: str | None = None
    for r in results:
        if prev_point is not None and r.point != prev_point:
            _emit("-" * len(header))
        prev_point = r.point
        if r.status != "ok":
            _emit(f"{r.point:<9} {r.variant:<16} {r.status.upper():<6}  {r.error or ''}")
            continue
        base = by_point_base.get(r.point)
        if base is not None and base.total_ms > 0:
            speedup = f"{base.total_ms / r.total_ms:6.2f}x"
            saved = f"{base.total_ms - r.total_ms:+7.2f}ms"
        else:
            speedup = f"{'--':>7}"
            saved = f"{'--':>9}"
        p = r.parity_vs_ref
        if p is not None:
            o_e = f"{float(p['out_rel']):.2e}"
            dq_e = f"{float(p['dq_rel']):.2e}"
            dk_e = f"{float(p['dk_rel']):.2e}"
            dv_e = f"{float(p['dv_rel']):.2e}"
        else:
            o_e = dq_e = dk_e = dv_e = f"{'--':>8}"
        _emit(
            f"{r.point:<9} {r.variant:<16} {'OK':<6} "
            f"{r.fwd_ms:8.2f} {r.bwd_ms:8.2f} {r.total_ms:8.2f} {r.per_layer_total_ms:7.2f} "
            f"{speedup:>8} {saved:>9} {r.total_tflops:7.1f} {r.delta_peak_gib:7.2f} "
            f"{o_e:>8} {dq_e:>8} {dk_e:>8} {dv_e:>8}"
        )
    _emit("=" * len(header))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Isolated Gemma 4 26B-A4B global attention (head_dim=512) benchmark.")
    parser.add_argument(
        "--points",
        default=",".join(DEFAULT_POINTS),
        help="Comma-separated '<seq>x<batch>' points (default: 1024x1,2048x1,4096x1,4096x2,8192x1,16384x1,32768x1).",
    )
    parser.add_argument(
        "--variants",
        default=",".join(DEFAULT_VARIANTS),
        help=f"Comma-separated variants from {','.join(ALL_VARIANTS)} (default: {','.join(DEFAULT_VARIANTS)}).",
    )
    parser.add_argument(
        "--layers", type=int, default=GEMMA4_GLOBAL_LAYERS, help="Global layers held live (default: 5)."
    )
    parser.add_argument("--heads", type=int, default=GEMMA4_HEADS, help="Query heads (default: 16).")
    parser.add_argument("--kv-heads", type=int, default=GEMMA4_KV_HEADS, help="KV heads (default: 2).")
    parser.add_argument("--head-dim", type=int, default=GEMMA4_HEAD_DIM, help="Head dimension (default: 512).")
    parser.add_argument("--scale", type=float, default=GEMMA4_SCALE, help="Softmax scale (default: 1.0).")
    parser.add_argument("--dtype", choices=tuple(_DTYPE_MAP), default="bf16", help="Input dtype (default: bf16).")
    parser.add_argument("--mask-mode", choices=MASK_MODES, default="causal", help="Mask pattern (default: causal).")
    parser.add_argument("--warmup", type=int, default=5, help="Warmup iterations per variant (default: 5).")
    parser.add_argument("--iters", type=int, default=15, help="Timed iterations per variant (default: 15).")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed (default: 42).")
    parser.add_argument("--no-l2-flush", action="store_true", help="Disable 128 MiB L2 flush between timed steps.")
    parser.add_argument("--skip-parity", action="store_true", help="Skip pre-timing numerical parity check.")
    parser.add_argument(
        "--fp64-ref",
        action="store_true",
        help="Compare parity against exact fp64 math SDPA (for S <= 4096) instead of baseline_halo/sdpa_efficient.",
    )
    parser.add_argument(
        "--parity-tol",
        type=float,
        default=2.5e-2,
        help="Max Frobenius relative error allowed by the parity gate before printing a warning (default: 2.5e-2).",
    )
    parser.add_argument("--trace-dir", type=Path, default=None, help="Optional directory to write Chrome traces.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON path for machine-readable output.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required to run extra/bench_gemma4_global_attention.py.")

    variants = tuple(v.strip() for v in args.variants.split(",") if v.strip())
    for v in variants:
        if v not in ALL_VARIANTS:
            raise ValueError(f"Unknown variant {v!r}; choose from {ALL_VARIANTS}.")
    points = tuple(_parse_point(p.strip()) for p in args.points.split(",") if p.strip())
    dtype = _DTYPE_MAP[args.dtype]
    device = torch.device("cuda", torch.cuda.current_device())

    # Apply Gemma 4's exact process-wide SDPA backend pin (disables flash/cuDNN SDPA for wide heads).
    patch_sdpa_for_wide_heads()

    gpu_name = torch.cuda.get_device_name(device)
    cap = torch.cuda.get_device_capability(device)
    _emit(
        f"Gemma 4 Global Attention Benchmark | GPU={gpu_name} (sm_{cap[0]}{cap[1]}) | "
        f"torch={torch.__version__} | layers={args.layers} H_q={args.heads} H_kv={args.kv_heads} "
        f"D={args.head_dim} scale={args.scale} dtype={args.dtype} mask={args.mask_mode}"
    )
    _emit(f"Variants: {', '.join(variants)} | Points: {', '.join(f'{s}x{b}' for s, b in points)}")
    _emit(f"Timing: warmup={args.warmup}, iters={args.iters}, l2_flush={not args.no_l2_flush}")

    l2_flush = None if args.no_l2_flush else torch.empty(_L2_FLUSH_BYTES // 4, dtype=torch.int32, device=device)
    baseline_variant = "baseline_halo" if "baseline_halo" in variants else variants[0]

    all_results: list[BenchResult] = []
    for seq, batch in points:
        point = f"{seq}x{batch}"
        _emit(f"\n--- Point {point} (layers={args.layers}, mask={args.mask_mode}) ---")
        wl = _build_workload(
            seq=seq,
            batch=batch,
            num_layers=args.layers,
            heads=args.heads,
            kv_heads=args.kv_heads,
            head_dim=args.head_dim,
            scale=args.scale,
            dtype=dtype,
            mask_mode=args.mask_mode,
            seed=args.seed,
            device=device,
        )

        # Phase 1: run numerical parity on layer 0 for all variants, then free reference tensors before timing.
        parity_by_variant: dict[str, dict[str, float | bool] | None] = {}
        if not args.skip_parity:
            ref_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
            ref_label = ""
            try:
                if args.fp64_ref and seq <= 4096:
                    ref_tensors = _fp64_layer_reference(wl, wl.layers[0])
                    ref_label = "fp64_math"
                else:
                    ref_variant = "baseline_halo" if "baseline_halo" in variants else "sdpa_efficient"
                    ref_tensors = _run_parity_single_layer(ref_variant, wl)
                    ref_label = ref_variant
            except Exception as exc:
                _emit(f"  [parity] skipped reference ({type(exc).__name__}: {str(exc).splitlines()[0][:120]})")
                ref_tensors = None

            if ref_tensors is not None:
                for variant in variants:
                    if variant == ref_label:
                        continue
                    try:
                        got = _run_parity_single_layer(variant, wl)
                        stats = _compare_outputs(got, ref_tensors)
                        parity_by_variant[variant] = asdict(stats)
                        max_rel = max(stats.out_rel, stats.dq_rel, stats.dk_rel, stats.dv_rel)
                        flag = "PASS" if (stats.finite and max_rel <= args.parity_tol) else "FAIL"
                        _emit(
                            f"  [parity {variant:<14} vs {ref_label:<13}] {flag} "
                            f"rel(out={stats.out_rel:.2e}, dQ={stats.dq_rel:.2e}, dK={stats.dk_rel:.2e}, dV={stats.dv_rel:.2e}) "
                            f"max_abs(out={stats.out_max_abs:.2e}, dQ={stats.dq_max_abs:.2e}, "
                            f"dK={stats.dk_max_abs:.2e}, dV={stats.dv_max_abs:.2e})"
                        )
                        del got
                    except Exception as exc:
                        _emit(
                            f"  [parity {variant:<14}] ERROR: {type(exc).__name__}: {str(exc).splitlines()[0][:140]}"
                        )
                del ref_tensors
                gc.collect()
                torch.cuda.empty_cache()

        # Phase 2: benchmark each variant cleanly with zero parity tensors resident in HBM.
        for variant in variants:
            res = _benchmark_variant(
                variant,
                wl,
                warmup=args.warmup,
                iters=args.iters,
                l2_flush=l2_flush,
                trace_dir=args.trace_dir,
                device=device,
            )
            res.parity_vs_ref = parity_by_variant.get(variant)
            all_results.append(res)
            if res.status == "ok":
                _emit(
                    f"  [bench  {variant:<14}] fwd={res.fwd_ms:7.2f}ms  bwd={res.bwd_ms:7.2f}ms  "
                    f"tot={res.total_ms:7.2f}ms (p10={res.total_p10_ms:.2f}, p90={res.total_p90_ms:.2f})  "
                    f"TFLOPS={res.total_tflops:6.1f} (fwd={res.fwd_tflops:6.1f}, bwd={res.bwd_tflops:6.1f})  "
                    f"act={res.delta_peak_gib:5.2f}GiB  peak={res.peak_gib:5.2f}GiB  warm={res.compile_s:.2f}s"
                )
            else:
                _emit(f"  [bench  {variant:<14}] {res.status.upper()}: {res.error}")

        del wl
        gc.collect()
        torch.cuda.empty_cache()

    _print_summary_table(all_results, baseline_variant)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "gpu": gpu_name,
            "compute_capability": f"sm_{cap[0]}{cap[1]}",
            "torch": torch.__version__,
            "config": {
                "layers": args.layers,
                "heads": args.heads,
                "kv_heads": args.kv_heads,
                "head_dim": args.head_dim,
                "scale": args.scale,
                "dtype": args.dtype,
                "mask_mode": args.mask_mode,
                "warmup": args.warmup,
                "iters": args.iters,
                "l2_flush": not args.no_l2_flush,
            },
            "results": [asdict(r) for r in all_results],
        }
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n")
        _emit(f"\nSaved JSON report to {args.json_out}")


if __name__ == "__main__":
    main()
