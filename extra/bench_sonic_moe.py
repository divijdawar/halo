#!/usr/bin/env python
"""Isolated Gemma 4 26B-A4B EP2 benchmark for ``halo.kernels.sonic_moe``.

Mirrors ``EPGemma4MoELayer._compute_experts_grouped`` on ``gemma4-26b-a4b-sft-ep2``:
- EP=2 DeepEP receive simulation (128 global experts -> 64 local on rank 0, ``recv_tokens ~= 2 * local_tokens``,
  ``-1`` remote sentinels in ``recv_topk_idx`` and ``inv_map``, fp32 routing weights).
- Multi-layer stack with distinct cold weights and dynamic per-layer ``(recv_tokens, n_sorted, recv_counts)``
  held live across forward before reverse-order backward (matching ``gradient_checkpointing: false``).
- Exact ``sort_routing_by_expert`` + ``torch.amp.autocast(bf16)`` + ``sonic_moe_ffn`` call path.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import statistics
import sys
from pathlib import Path
from unittest.mock import patch

import torch
from torch.profiler import record_function

from extra.gemma4_ep2_workload import (
    ACTIVATION_MODES,
    DTYPE_MAP,
    GEMMA4_EP_SIZE,
    GEMMA4_HIDDEN,
    GEMMA4_INTERMEDIATE,
    GEMMA4_NUM_EXPERTS,
    GEMMA4_NUM_LAYERS,
    GEMMA4_TOP_K,
    ROUTING_MODES,
    Gemma4EPWorkload,
    LayerDispatch,
    build_combine,
    build_gemma4_ep_workload,
)
from halo.diagnostics.profiling import torch_profiler_session
from halo.kernels import sonic_moe
from halo.kernels.expert_gemm import expert_gemm
from halo.kernels.moe_permute import MoEGatherPermute, MoEWeightedUnpermute, gather_reduce_rows
from halo.kernels.moe_route_sort import sort_routing_by_expert, warm_route_sort_kernels
from halo.kernels.sonic_moe import sonic_moe_ffn, warm_sonic_moe_kernels

_ALL_VARIANTS = ("baseline", "sonic_grouped_mm", "sonic_quack")
_SWEEP_TOKENS = (1024, 2048, 4096, 8192, 16384, 32768)
_L2_FLUSH_BYTES = 128 * 1024 * 1024


def _emit(line: str = "") -> None:
    sys.stdout.write(f"{line}\n")
    sys.stdout.flush()


@contextlib.contextmanager
def _variant_context(variant: str):
    if variant == "sonic_grouped_mm":
        with patch.object(sonic_moe, "_use_quack_gather", return_value=False):
            yield
    else:
        yield


def _prepare_layer_leaves(
    wl: Gemma4EPWorkload,
    *,
    include_sort: bool,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    """Build per-layer leaf activations/routing-weights and enable grads on shared layer weights."""
    xs = [layer.recv_x.detach().clone().requires_grad_(True) for layer in wl.layers]
    if include_sort:
        ws = [layer.recv_topk_weights.detach().clone().requires_grad_(True) for layer in wl.layers]
    else:
        ws = [layer.sorted_weights_fp32.to(wl.dtype).detach().clone().requires_grad_(True) for layer in wl.layers]
    all_params: list[torch.Tensor] = []
    for w1, w2 in zip(wl.gate_up_projs, wl.down_projs, strict=True):
        w1.requires_grad_(True)
        w2.requires_grad_(True)
        w1.grad = None
        w2.grad = None
        all_params.extend((w1, w2))
    all_params.extend(xs)
    all_params.extend(ws)
    return xs, ws, all_params


def _run_layer_fwd(
    variant: str,
    layer: LayerDispatch,
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w_in: torch.Tensor,
    wl: Gemma4EPWorkload,
    *,
    include_sort: bool,
) -> torch.Tensor:
    if include_sort:
        counts_arg = layer.recv_counts if wl.ep_size > 1 else None
        sorted_token_idx, sorted_weights, _, offs, inv_map = sort_routing_by_expert(
            layer.recv_topk_idx, w_in, wl.experts_per_rank, counts_arg
        )
        weights_cast = sorted_weights.to(wl.dtype)
    else:
        sorted_token_idx = layer.sorted_token_idx
        offs = layer.offs
        inv_map = layer.inv_map
        weights_cast = w_in

    if variant == "baseline":
        sorted_x = MoEGatherPermute.apply(x, sorted_token_idx, inv_map)
        with torch.amp.autocast("cuda", dtype=wl.dtype):
            y = expert_gemm(wl.combine.packed(expert_gemm(sorted_x, w1, offs=offs)), w2, offs=offs)
        return MoEWeightedUnpermute.apply(y.contiguous(), weights_cast, sorted_token_idx, inv_map)

    with torch.amp.autocast("cuda", dtype=wl.dtype):
        return sonic_moe_ffn(x, w1, w2, offs, sorted_token_idx, weights_cast, inv_map, wl.combine)


def _run_stack_fwd(
    variant: str,
    xs: list[torch.Tensor],
    ws: list[torch.Tensor],
    wl: Gemma4EPWorkload,
    *,
    include_sort: bool,
) -> list[torch.Tensor]:
    return [
        _run_layer_fwd(variant, layer, x, w1, w2, w_in, wl, include_sort=include_sort)
        for layer, x, w1, w2, w_in in zip(wl.layers, xs, wl.gate_up_projs, wl.down_projs, ws, strict=True)
    ]


def _run_stack_bwd(outs: list[torch.Tensor], wl: Gemma4EPWorkload) -> None:
    for idx in range(wl.num_layers - 1, -1, -1):
        outs[idx].backward(wl.layers[idx].grad_out)


def _time_cuda(fn, *, warmup: int, iters: int, l2_buf: torch.Tensor | None, prepare=None) -> list[float]:
    for _ in range(warmup):
        if prepare is not None:
            prepare()
        fn()
    torch.cuda.synchronize()

    samples: list[float] = []
    for _ in range(iters):
        if prepare is not None:
            prepare()
        if l2_buf is not None:
            l2_buf.zero_()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))
    return samples


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    idx = (len(ordered) - 1) * pct / 100.0
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)


def _stack_gemm_flops(wl: Gemma4EPWorkload) -> tuple[float, float, float]:
    """Exact grouped-GEMM FLOPs summed across all layers in ``wl``."""
    m = float(wl.total_n_sorted)
    h, inter = float(wl.hidden), float(wl.intermediate)
    return 6.0 * m * h * inter, 12.0 * m * h * inter, 18.0 * m * h * inter


def _measure_memory_mib(variant: str, wl: Gemma4EPWorkload, *, include_sort: bool) -> tuple[float, float]:
    """Return ``(saved_activation_mib, peak_extra_mib)`` across the full ``wl.num_layers`` stack."""
    xs, ws, params = _prepare_layer_leaves(wl, include_sort=include_sort)
    with _variant_context(variant):
        outs = _run_stack_fwd(variant, xs, ws, wl, include_sort=include_sort)
        _run_stack_bwd(outs, wl)
        del outs
        for p in params:
            p.grad = None
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()

        outs = _run_stack_fwd(variant, xs, ws, wl, include_sort=include_sort)
        torch.cuda.synchronize()
        saved_bytes = torch.cuda.memory_allocated() - base
        _run_stack_bwd(outs, wl)
        del outs
        torch.cuda.synchronize()
        peak_bytes = torch.cuda.max_memory_allocated() - base
    return saved_bytes / 2**20, peak_bytes / 2**20


def _capture_layer0_outputs(variant: str, wl: Gemma4EPWorkload, *, include_sort: bool) -> dict[str, torch.Tensor]:
    layer = wl.layers[0]
    x = layer.recv_x.detach().clone().requires_grad_(True)
    w1 = wl.gate_up_projs[0].detach().clone().requires_grad_(True)
    w2 = wl.down_projs[0].detach().clone().requires_grad_(True)
    w_in = (
        layer.recv_topk_weights.detach().clone().requires_grad_(True)
        if include_sort
        else layer.sorted_weights_fp32.to(wl.dtype).detach().clone().requires_grad_(True)
    )
    with _variant_context(variant):
        out = _run_layer_fwd(variant, layer, x, w1, w2, w_in, wl, include_sort=include_sort)
        out.backward(layer.grad_out)
    torch.cuda.synchronize()
    return {
        "out": out.detach().float(),
        "dx": x.grad.detach().float(),
        "dw1": w1.grad.detach().float(),
        "dw2": w2.grad.detach().float(),
        "dw": w_in.grad.detach().float(),
    }


def _max_rel_errs(got: dict[str, torch.Tensor], ref: dict[str, torch.Tensor]) -> dict[str, float]:
    errs: dict[str, float] = {}
    for key, ref_t in ref.items():
        denom = ref_t.abs().max().item()
        diff = (got[key] - ref_t).abs().max().item()
        errs[key] = diff / denom if denom > 0.0 else diff
    return errs


def _bench_variant(
    variant: str,
    wl: Gemma4EPWorkload,
    *,
    include_sort: bool,
    warmup: int,
    iters: int,
    l2_buf: torch.Tensor | None,
    ref_outputs: dict[str, torch.Tensor] | None,
) -> dict:
    xs, ws, params = _prepare_layer_leaves(wl, include_sort=include_sort)
    fwd_flops, bwd_flops, total_flops = _stack_gemm_flops(wl)

    def clear_grads() -> None:
        for p in params:
            p.grad = None

    with _variant_context(variant):
        warm_route_sort_kernels(wl.top_k, wl.experts_per_rank, xs[0].device)
        if variant != "baseline":
            warm_sonic_moe_kernels(
                wl.experts_per_rank, wl.hidden, wl.intermediate, wl.top_k, wl.combine, xs[0].device, wl.dtype
            )

        with torch.no_grad():
            fwd_samples = _time_cuda(
                lambda: _run_stack_fwd(variant, xs, ws, wl, include_sort=include_sort),
                warmup=warmup,
                iters=iters,
                l2_buf=l2_buf,
            )

        holder: list[list[torch.Tensor] | None] = [None]

        def prep_bwd() -> None:
            clear_grads()
            holder[0] = _run_stack_fwd(variant, xs, ws, wl, include_sort=include_sort)

        def run_bwd() -> None:
            outs = holder[0]
            holder[0] = None
            assert outs is not None
            _run_stack_bwd(outs, wl)

        bwd_samples = _time_cuda(run_bwd, warmup=warmup, iters=iters, l2_buf=l2_buf, prepare=prep_bwd)

        def run_fb() -> None:
            outs = _run_stack_fwd(variant, xs, ws, wl, include_sort=include_sort)
            _run_stack_bwd(outs, wl)

        fb_samples = _time_cuda(run_fb, warmup=warmup, iters=iters, l2_buf=l2_buf, prepare=clear_grads)

    saved_mib, peak_mib = _measure_memory_mib(variant, wl, include_sort=include_sort)
    n_layers = wl.num_layers
    fwd_ms = statistics.median(fwd_samples)
    bwd_ms = statistics.median(bwd_samples)
    fb_ms = statistics.median(fb_samples)

    entry: dict = {
        "layers": n_layers,
        "fwd_ms_per_layer": fwd_ms / n_layers,
        "bwd_ms_per_layer": bwd_ms / n_layers,
        "fwd_bwd_ms_per_layer": fb_ms / n_layers,
        "fwd_bwd_p10_ms_per_layer": _percentile(fb_samples, 10) / n_layers,
        "fwd_bwd_p90_ms_per_layer": _percentile(fb_samples, 90) / n_layers,
        "projected_30l_ms": (fb_ms / n_layers) * GEMMA4_NUM_LAYERS,
        "fwd_tflops": fwd_flops / (fwd_ms * 1e9),
        "bwd_tflops": bwd_flops / (bwd_ms * 1e9),
        "fwd_bwd_tflops": total_flops / (fb_ms * 1e9),
        "saved_mib_per_layer": saved_mib / n_layers,
        "projected_30l_saved_gib": (saved_mib / n_layers) * GEMMA4_NUM_LAYERS / 1024.0,
        "peak_extra_mib_stack": peak_mib,
    }
    if ref_outputs is not None:
        entry["max_rel_err_vs_baseline"] = _max_rel_errs(
            _capture_layer0_outputs(variant, wl, include_sort=include_sort), ref_outputs
        )
    return entry


def _breakdown_stack(
    wl: Gemma4EPWorkload,
    *,
    backend: str,
    include_sort: bool,
    warmup: int,
    iters: int,
    l2_buf: torch.Tensor | None,
) -> list[dict]:
    """Per-stage CUDA event breakdown cycling through all dynamic layers in ``wl``."""
    per_layer_state = []
    for layer, w1, w2 in zip(wl.layers, wl.gate_up_projs, wl.down_projs, strict=True):
        x = layer.recv_x.contiguous()
        s = layer.sorted_weights_fp32.to(wl.dtype).contiguous()
        w1_t = w1.transpose(-2, -1)
        w2_t = w2.transpose(-2, -1)
        cu_seqlens = sonic_moe._make_cu_seqlens(layer.offs)
        a_idx = sonic_moe._make_padded_a_idx(layer.sorted_token_idx)
        grad_c = layer.grad_out.to(w2.dtype).contiguous()
        z = torch.empty((layer.n_sorted, 2 * wl.intermediate), device=x.device, dtype=wl.dtype)
        y = torch.empty((layer.n_sorted, wl.hidden), device=x.device, dtype=wl.dtype)
        dh_unw = torch.empty((layer.n_sorted, wl.intermediate), device=x.device, dtype=wl.dtype)
        dw2 = torch.empty_like(w2)
        dw1 = torch.empty_like(w1)
        dx_sorted = torch.empty((layer.n_sorted, wl.hidden), device=x.device, dtype=wl.dtype)

        if backend == "quack":
            sonic_moe._quack_run_role("fwd_w1", x, w1_t, z, cu_seqlens_m=cu_seqlens, a_idx=a_idx)
            h_act = sonic_moe._sonic_glu_fwd(z, wl.combine, pad_ragged=True)
            sonic_moe._quack_run_role("fwd_w2", h_act, w2_t, y, cu_seqlens_m=cu_seqlens)
            sonic_moe._quack_run_role("bwd_dh", grad_c, w2, dh_unw, cu_seqlens_m=cu_seqlens, a_idx=a_idx)
            dz, h_weighted, _ = sonic_moe._sonic_glu_bwd_grad_w(
                z,
                dh_unw,
                s,
                wl.combine,
                compute_grad_w=True,
                compute_h_weighted=True,
                compute_dz=True,
                pad_ragged=True,
            )
            assert dz is not None and h_weighted is not None
            sonic_moe._quack_run_role("bwd_dx", dz, w1, dx_sorted, cu_seqlens_m=cu_seqlens)
            x_sorted = dy_gathered = None
        else:
            x_sorted = x.index_select(0, layer.sorted_token_idx)
            z = sonic_moe._grouped_mm_forward(x_sorted, w1, layer.offs)
            h_act = wl.combine.packed(z)
            y = sonic_moe._grouped_mm_forward(h_act, w2, layer.offs)
            dy_gathered = grad_c.index_select(0, layer.sorted_token_idx)
            dh_unw = sonic_moe._grouped_mm_forward(dy_gathered, w2_t, layer.offs)
            dz, h_weighted, _ = sonic_moe._sonic_glu_bwd_grad_w(
                z, dh_unw, s, wl.combine, compute_grad_w=True, compute_h_weighted=True, compute_dz=True
            )
            assert dz is not None and h_weighted is not None
            dx_sorted = sonic_moe._grouped_mm_forward(dz, w1_t, layer.offs)

        per_layer_state.append(
            (
                layer,
                x,
                w1,
                w2,
                w1_t,
                w2_t,
                s,
                cu_seqlens,
                a_idx,
                grad_c,
                z,
                h_act,
                y,
                dh_unw,
                dz,
                h_weighted,
                dw2,
                dw1,
                dx_sorted,
                x_sorted,
                dy_gathered,
            )
        )

    m_mean = wl.mean_n_sorted
    h_f, i_f = float(wl.hidden), float(wl.intermediate)
    f_w1 = 2.0 * m_mean * h_f * (2.0 * i_f)
    f_w2 = 2.0 * m_mean * i_f * h_f

    def cycle(stage_fn):
        idx = [0]

        def run():
            st = per_layer_state[idx[0] % len(per_layer_state)]
            idx[0] += 1
            return stage_fn(st)

        return run

    stages: list[tuple[str, float | None, object]] = []
    if include_sort:
        stages.append(
            (
                "fwd.sort_routing",
                None,
                cycle(
                    lambda st: sort_routing_by_expert(
                        st[0].recv_topk_idx,
                        st[0].recv_topk_weights,
                        wl.experts_per_rank,
                        st[0].recv_counts if wl.ep_size > 1 else None,
                    )
                ),
            )
        )

    if backend == "quack":
        stages.extend(
            [
                (
                    "fwd.setup_meta",
                    None,
                    cycle(
                        lambda st: (
                            sonic_moe._make_cu_seqlens(st[0].offs),
                            sonic_moe._make_padded_a_idx(st[0].sorted_token_idx),
                        )
                    ),
                ),
                (
                    "fwd.quack_w1_gather",
                    f_w1,
                    cycle(
                        lambda st: sonic_moe._quack_run_role(
                            "fwd_w1", st[1], st[4], st[10], cu_seqlens_m=st[7], a_idx=st[8]
                        )
                    ),
                ),
                (
                    "fwd.glu_packed",
                    None,
                    cycle(lambda st: sonic_moe._sonic_glu_fwd(st[10], wl.combine, pad_ragged=True)),
                ),
                (
                    "fwd.quack_w2",
                    f_w2,
                    cycle(lambda st: sonic_moe._quack_run_role("fwd_w2", st[11], st[5], st[12], cu_seqlens_m=st[7])),
                ),
                ("fwd.unpermute", None, cycle(lambda st: gather_reduce_rows(st[12], st[0].inv_map, st[6]))),
                ("bwd.grad_out_contig", None, cycle(lambda st: st[0].grad_out.to(st[3].dtype).contiguous())),
                (
                    "bwd.quack_dh_gather",
                    f_w2,
                    cycle(
                        lambda st: sonic_moe._quack_run_role(
                            "bwd_dh", st[9], st[3], st[13], cu_seqlens_m=st[7], a_idx=st[8]
                        )
                    ),
                ),
                (
                    "bwd.sonic_glu_bwd",
                    None,
                    cycle(
                        lambda st: sonic_moe._sonic_glu_bwd_grad_w(
                            st[10],
                            st[13],
                            st[6],
                            wl.combine,
                            compute_grad_w=True,
                            compute_h_weighted=True,
                            compute_dz=True,
                            pad_ragged=True,
                        )
                    ),
                ),
                (
                    "bwd.quack_dw2_varlenk",
                    f_w2,
                    cycle(
                        lambda st: sonic_moe._quack_run_role(
                            "bwd_dw2",
                            st[9].transpose(0, 1),
                            st[15].transpose(0, 1),
                            st[16].transpose(-2, -1),
                            cu_seqlens_k=st[7],
                            a_idx=st[8],
                        )
                    ),
                ),
                (
                    "bwd.quack_dw1_varlenk",
                    f_w1,
                    cycle(
                        lambda st: sonic_moe._quack_run_role(
                            "bwd_dw1",
                            st[1].transpose(0, 1),
                            st[14].transpose(0, 1),
                            st[17],
                            cu_seqlens_k=st[7],
                            a_idx=st[8],
                        )
                    ),
                ),
                (
                    "bwd.quack_dx",
                    f_w1,
                    cycle(lambda st: sonic_moe._quack_run_role("bwd_dx", st[14], st[2], st[18], cu_seqlens_m=st[7])),
                ),
                (
                    "bwd.dx_unpermute",
                    None,
                    cycle(lambda st: gather_reduce_rows(st[18], st[0].inv_map).to(st[1].dtype)),
                ),
            ]
        )
    else:
        stages.extend(
            [
                ("fwd.gather_x", None, cycle(lambda st: st[1].index_select(0, st[0].sorted_token_idx))),
                ("fwd.gmm_w1", f_w1, cycle(lambda st: sonic_moe._grouped_mm_forward(st[19], st[2], st[0].offs))),
                ("fwd.glu_packed", None, cycle(lambda st: sonic_moe._sonic_glu_fwd(st[10], wl.combine))),
                ("fwd.gmm_w2", f_w2, cycle(lambda st: sonic_moe._grouped_mm_forward(st[11], st[3], st[0].offs))),
                ("fwd.unpermute", None, cycle(lambda st: gather_reduce_rows(st[12], st[0].inv_map, st[6]))),
                (
                    "bwd.gather_dy",
                    None,
                    cycle(lambda st: st[0].grad_out.to(st[3].dtype).index_select(0, st[0].sorted_token_idx)),
                ),
                ("bwd.gmm_dh", f_w2, cycle(lambda st: sonic_moe._grouped_mm_forward(st[20], st[5], st[0].offs))),
                (
                    "bwd.sonic_glu_bwd",
                    None,
                    cycle(
                        lambda st: sonic_moe._sonic_glu_bwd_grad_w(
                            st[10],
                            st[13],
                            st[6],
                            wl.combine,
                            compute_grad_w=True,
                            compute_h_weighted=True,
                            compute_dz=True,
                        )
                    ),
                ),
                ("bwd.gmm_dw2", f_w2, cycle(lambda st: sonic_moe._grouped_mm_wgrad(st[15], st[20], st[0].offs))),
                ("bwd.regather_x", None, cycle(lambda st: st[1].index_select(0, st[0].sorted_token_idx))),
                ("bwd.gmm_dw1", f_w1, cycle(lambda st: sonic_moe._grouped_mm_wgrad(st[19], st[14], st[0].offs))),
                ("bwd.gmm_dx", f_w1, cycle(lambda st: sonic_moe._grouped_mm_forward(st[14], st[4], st[0].offs))),
                (
                    "bwd.dx_unpermute",
                    None,
                    cycle(lambda st: gather_reduce_rows(st[18], st[0].inv_map).to(st[1].dtype)),
                ),
            ]
        )

    rows: list[dict] = []
    for name, flops, fn in stages:
        ms = statistics.median(_time_cuda(fn, warmup=warmup, iters=iters, l2_buf=l2_buf))
        rows.append({"stage": name, "ms": ms, "tflops": (flops / (ms * 1e9)) if flops is not None else None})
    total_ms = sum(r["ms"] for r in rows)
    for r in rows:
        r["pct"] = 100.0 * r["ms"] / total_ms if total_ms > 0.0 else 0.0
    return rows


def _profile_step(
    variant: str,
    step_idx: int,
    xs: list[torch.Tensor],
    ws: list[torch.Tensor],
    params: list[torch.Tensor],
    wl: Gemma4EPWorkload,
    *,
    include_sort: bool,
) -> None:
    for p in params:
        p.grad = None
    torch.cuda.nvtx.range_push(f"{variant}.step{step_idx}.fwd")
    with record_function(f"{variant}.fwd"):
        outs = _run_stack_fwd(variant, xs, ws, wl, include_sort=include_sort)
    torch.cuda.nvtx.range_pop()
    torch.cuda.nvtx.range_push(f"{variant}.step{step_idx}.bwd")
    with record_function(f"{variant}.bwd"):
        _run_stack_bwd(outs, wl)
    torch.cuda.nvtx.range_pop()


def _run_trace_capture(
    variants: list[str],
    wl: Gemma4EPWorkload,
    *,
    include_sort: bool,
    trace_dir: str | None,
    cuda_profiler: bool,
    warmup: int,
    active_iters: int,
) -> None:
    for variant in variants:
        xs, ws, params = _prepare_layer_leaves(wl, include_sort=include_sort)
        with _variant_context(variant):
            warm_route_sort_kernels(wl.top_k, wl.experts_per_rank, xs[0].device)
            if variant != "baseline":
                warm_sonic_moe_kernels(
                    wl.experts_per_rank, wl.hidden, wl.intermediate, wl.top_k, wl.combine, xs[0].device, wl.dtype
                )
            for _ in range(warmup):
                for p in params:
                    p.grad = None
                outs = _run_stack_fwd(variant, xs, ws, wl, include_sort=include_sort)
                _run_stack_bwd(outs, wl)
            torch.cuda.synchronize()

            if trace_dir is not None:
                label = f"{variant}_ep{wl.ep_size}_t{wl.local_tokens}_L{wl.num_layers}"
                with torch_profiler_session(trace_dir, label=label, ranks="0", with_stack=False):
                    for idx in range(active_iters):
                        _profile_step(variant, idx, xs, ws, params, wl, include_sort=include_sort)
                    torch.cuda.synchronize()
                _emit(f"[trace] wrote {label} artifacts to {trace_dir}")

            if cuda_profiler:
                cudart = torch.cuda.cudart()
                cudart.cudaProfilerStart()
                for idx in range(active_iters):
                    _profile_step(variant, idx, xs, ws, params, wl, include_sort=include_sort)
                torch.cuda.synchronize()
                cudart.cudaProfilerStop()
                _emit(f"[cudaProfilerApi] captured {active_iters} warmed iters for {variant}")


def _print_summary(wl: Gemma4EPWorkload, results: dict[str, dict]) -> None:
    _emit(
        f"\n=== local_tokens={wl.local_tokens} (EP={wl.ep_size}, L={wl.num_layers}, "
        f"mean_recv={wl.mean_recv_tokens:.0f}, mean_sorted={wl.mean_n_sorted:.0f}, "
        f"sentinels={wl.mean_sentinel_fraction:.1%}, empty_experts={wl.total_empty_experts}, "
        f"max_expert={wl.max_expert_tokens}) ==="
    )
    header = (
        f"{'variant':<18} {'fwd/L':>7} {'bwd/L':>7} {'f+b/L':>7} {'30L ms':>8} "
        f"{'TFLOPS':>7} {'saved30G':>9} {'peakMiB':>9} {'vs base':>8}"
    )
    _emit(header)
    _emit("-" * len(header))
    base_fb = results["baseline"]["fwd_bwd_ms_per_layer"] if "baseline" in results else None
    for name, r in results.items():
        speedup = f"{base_fb / r['fwd_bwd_ms_per_layer']:.2f}x" if base_fb is not None else "-"
        _emit(
            f"{name:<18} {r['fwd_ms_per_layer']:7.3f} {r['bwd_ms_per_layer']:7.3f} "
            f"{r['fwd_bwd_ms_per_layer']:7.3f} {r['projected_30l_ms']:8.2f} "
            f"{r['fwd_bwd_tflops']:7.1f} {r['projected_30l_saved_gib']:9.2f} "
            f"{r['peak_extra_mib_stack']:9.1f} {speedup:>8}"
        )
        if "max_rel_err_vs_baseline" in r:
            errs = " ".join(f"{k}={v:.2e}" for k, v in r["max_rel_err_vs_baseline"].items())
            _emit(f"  rel_err(layer0) vs baseline: {errs}")


def _print_breakdown(title: str, rows: list[dict]) -> None:
    total_ms = sum(r["ms"] for r in rows)
    _emit(
        f"\n--- Stage breakdown/layer: {title} (sum={total_ms:.3f} ms, 30L={total_ms * GEMMA4_NUM_LAYERS:.1f} ms) ---"
    )
    _emit(f"{'stage':<24} {'ms':>8} {'30L ms':>8} {'%':>7} {'TFLOPS':>9}")
    _emit("-" * 60)
    for r in rows:
        tflops = f"{r['tflops']:9.1f}" if r["tflops"] is not None else f"{'-':>9}"
        _emit(f"{r['stage']:<24} {r['ms']:8.3f} {r['ms'] * GEMMA4_NUM_LAYERS:8.2f} {r['pct']:6.1f}% {tflops}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Realistic Gemma 4 26B-A4B EP2 benchmark for sonic_moe.py")
    parser.add_argument("--tokens", type=int, nargs="+", default=[1024, 4096, 8192, 16384])
    parser.add_argument("--sweep", action="store_true", help="Benchmark full SFT sweep: 1k 2k 4k 8k 16k 32k.")
    parser.add_argument("--ep-size", type=int, default=GEMMA4_EP_SIZE, help="Simulated EP degree (default: 2).")
    parser.add_argument(
        "--experts",
        type=int,
        default=GEMMA4_NUM_EXPERTS // GEMMA4_EP_SIZE,
        help="Local experts per rank (default: 64).",
    )
    parser.add_argument("--layers", type=int, default=4, help="Distinct dynamic MoE layers stacked (30=full Gemma 4).")
    parser.add_argument("--hidden", type=int, default=GEMMA4_HIDDEN)
    parser.add_argument("--intermediate", type=int, default=GEMMA4_INTERMEDIATE)
    parser.add_argument("--top-k", type=int, default=GEMMA4_TOP_K)
    parser.add_argument("--activation", choices=ACTIVATION_MODES, default="gelu_tanh")
    parser.add_argument("--dtype", choices=tuple(DTYPE_MAP), default="bf16")
    parser.add_argument("--routing", choices=ROUTING_MODES, default="gemma4")
    parser.add_argument(
        "--include-sort",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include sort_routing_by_expert in forward+backward like EPGemma4MoELayer (default: on).",
    )
    parser.add_argument(
        "--strided-grad", action="store_true", help="Simulate non-256-aligned DeepEP strided grad_out."
    )
    parser.add_argument("--variants", nargs="+", choices=_ALL_VARIANTS, default=list(_ALL_VARIANTS))
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--flush-l2", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--breakdown", action="store_true", help="Per-stage CUDA timings across all dynamic layers.")
    parser.add_argument("--trace-dir", type=str, default=None, help="Export torch.profiler Chrome/TraceLens traces.")
    parser.add_argument("--cuda-profiler", action="store_true", help="Emit cudaProfilerStart/Stop for nsys/ncu.")
    parser.add_argument(
        "--profile-tokens", type=int, default=None, help="Local token count to profile (default: last)."
    )
    parser.add_argument("--profile-iters", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=None, help="Optional JSON path for benchmark results.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required to benchmark halo.kernels.sonic_moe")

    token_list = list(_SWEEP_TOKENS) if args.sweep else list(args.tokens)
    dtype = DTYPE_MAP[args.dtype]
    combine = build_combine(args.activation)
    l2_buf = torch.empty(_L2_FLUSH_BYTES, dtype=torch.uint8, device="cuda") if args.flush_l2 else None

    cc = torch.cuda.get_device_capability()
    quack_ops = sonic_moe._quack_gemm_ops()
    _emit(
        f"Device: {torch.cuda.get_device_name()} (SM{cc[0]}{cc[1]}) | torch={torch.__version__} | "
        f"quack={'available' if quack_ops is not None else 'unavailable'} | "
        f"EP={args.ep_size} ({args.experts} local / {args.ep_size * args.experts} global) | "
        f"layers={args.layers} | routing={args.routing} | include_sort={args.include_sort} | "
        f"strided_grad={args.strided_grad} | flush_l2={args.flush_l2}"
    )

    all_results: dict[str, dict] = {}
    workloads: dict[int, Gemma4EPWorkload] = {}

    for local_tokens in token_list:
        wl = build_gemma4_ep_workload(
            local_tokens=local_tokens,
            num_layers=args.layers,
            ep_size=args.ep_size,
            experts_per_rank=args.experts,
            hidden=args.hidden,
            intermediate=args.intermediate,
            top_k=args.top_k,
            dtype=dtype,
            combine=combine,
            routing=args.routing,
            strided_grad=args.strided_grad,
            seed=args.seed,
        )
        workloads[local_tokens] = wl
        quack_ok = sonic_moe._use_quack_gather(wl.layers[0].recv_x, wl.gate_up_projs[0], wl.down_projs[0])

        active_variants: list[str] = []
        for variant in args.variants:
            if variant == "sonic_quack" and not quack_ok:
                _emit(f"[skip] sonic_quack unavailable for tokens={local_tokens} (requires SM100+ & quack-kernels)")
                continue
            active_variants.append(variant)

        ref_outputs = (
            _capture_layer0_outputs("baseline", wl, include_sort=args.include_sort)
            if "baseline" in active_variants
            else None
        )
        per_variant: dict[str, dict] = {}
        for variant in active_variants:
            per_variant[variant] = _bench_variant(
                variant,
                wl,
                include_sort=args.include_sort,
                warmup=args.warmup,
                iters=args.iters,
                l2_buf=l2_buf,
                ref_outputs=None if variant == "baseline" else ref_outputs,
            )
        _print_summary(wl, per_variant)

        breakdowns: dict[str, list[dict]] = {}
        if args.breakdown:
            if "sonic_quack" in active_variants:
                breakdowns["sonic_quack"] = _breakdown_stack(
                    wl,
                    backend="quack",
                    include_sort=args.include_sort,
                    warmup=args.warmup,
                    iters=args.iters,
                    l2_buf=l2_buf,
                )
                _print_breakdown(f"sonic_quack (tokens={local_tokens})", breakdowns["sonic_quack"])
            if "sonic_grouped_mm" in active_variants:
                breakdowns["sonic_grouped_mm"] = _breakdown_stack(
                    wl,
                    backend="grouped_mm",
                    include_sort=args.include_sort,
                    warmup=args.warmup,
                    iters=args.iters,
                    l2_buf=l2_buf,
                )
                _print_breakdown(f"sonic_grouped_mm (tokens={local_tokens})", breakdowns["sonic_grouped_mm"])

        all_results[str(local_tokens)] = {
            "ep_size": wl.ep_size,
            "num_layers": wl.num_layers,
            "mean_recv_tokens": wl.mean_recv_tokens,
            "mean_n_sorted": wl.mean_n_sorted,
            "mean_sentinel_fraction": wl.mean_sentinel_fraction,
            "total_empty_experts": wl.total_empty_experts,
            "max_expert_tokens": wl.max_expert_tokens,
            "variants": per_variant,
            "breakdowns": breakdowns,
        }

    if args.trace_dir is not None or args.cuda_profiler:
        target_tokens = args.profile_tokens if args.profile_tokens is not None else token_list[-1]
        wl = workloads.get(target_tokens) or build_gemma4_ep_workload(
            local_tokens=target_tokens,
            num_layers=args.layers,
            ep_size=args.ep_size,
            experts_per_rank=args.experts,
            hidden=args.hidden,
            intermediate=args.intermediate,
            top_k=args.top_k,
            dtype=dtype,
            combine=combine,
            routing=args.routing,
            strided_grad=args.strided_grad,
            seed=args.seed,
        )
        quack_ok = sonic_moe._use_quack_gather(wl.layers[0].recv_x, wl.gate_up_projs[0], wl.down_projs[0])
        prof_variants = [v for v in args.variants if v != "sonic_quack" or quack_ok]
        _run_trace_capture(
            prof_variants,
            wl,
            include_sort=args.include_sort,
            trace_dir=args.trace_dir,
            cuda_profiler=args.cuda_profiler,
            warmup=args.warmup,
            active_iters=args.profile_iters,
        )

    if args.out is not None:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "meta": {
                "device": torch.cuda.get_device_name(),
                "compute_capability": list(cc),
                "torch": torch.__version__,
                "quack_available": quack_ops is not None,
                "args": vars(args),
            },
            "results": all_results,
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n")
        _emit(f"\nWrote JSON results to {out_path}")


if __name__ == "__main__":
    main()
