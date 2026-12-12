#!/usr/bin/env python
"""Dedicated Gemma 4 26B-A4B EP2 profiler for ``halo.kernels.sonic_moe``.

Mirrors ``EPGemma4MoELayer._compute_experts_grouped`` on ``gemma4-26b-a4b-sft-ep2`` (EP=2 DeepEP receive with
``recv_tokens ~= 2 * local_tokens``, ``-1`` remote sentinels in ``recv_topk_idx``/``inv_map``, fp32 routing weights,
distinct dynamic-shape layers, ``sort_routing_by_expert``, and ``torch.amp.autocast(bf16)``).

Supports profiling either the full multi-layer pass (with non-invasive ``record_function`` + NVTX annotations around
every internal kernel) or isolated sub-kernels (``sort_routing_by_expert``, ``_make_cu_seqlens``,
``_make_padded_a_idx``, ``fwd_w1``, ``combine.packed``, ``fwd_w2``, ``gather_reduce_rows``, ``grad_out_contig``,
``bwd_dh``, ``_sonic_glu_bwd_grad_w_kernel``, ``bwd_dw2``, ``bwd_dw1``, ``bwd_dx``) via ``torch.profiler``,
CUDA events (TFLOPS + HBM GB/s + 30-layer step projection), or ``cudaProfilerApi`` + NVTX (``nsys`` / ``ncu``).
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import json
import math
import statistics
import sys
from collections.abc import Callable
from dataclasses import dataclass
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
from halo.kernels.fused_glu import GluCombine
from halo.kernels.moe_permute import gather_reduce_rows
from halo.kernels.moe_route_sort import sort_routing_by_expert, warm_route_sort_kernels
from halo.kernels.sonic_moe import sonic_moe_ffn, warm_sonic_moe_kernels

_L2_FLUSH_BYTES = 128 * 1024 * 1024

_KERNEL_ORDER = (
    "sort_routing_by_expert",
    "_make_cu_seqlens",
    "_make_padded_a_idx",
    "fwd_w1",
    "combine.packed",
    "fwd_w2",
    "gather_reduce_rows_fwd",
    "grad_out_contig",
    "bwd_dh",
    "_sonic_glu_bwd_grad_w_kernel",
    "bwd_dw2",
    "bwd_dw1",
    "bwd_dx",
    "gather_reduce_rows_bwd",
)

_KERNEL_ALIASES: dict[str, tuple[str, ...]] = {
    "all": _KERNEL_ORDER,
    "gather_reduce_rows": ("gather_reduce_rows_fwd", "gather_reduce_rows_bwd"),
    "gemms": ("fwd_w1", "fwd_w2", "bwd_dh", "bwd_dw2", "bwd_dw1", "bwd_dx"),
}

_VALID_KERNEL_CHOICES = tuple(dict.fromkeys(("all", "gemms", "gather_reduce_rows", *_KERNEL_ORDER)))


def _emit(line: str = "") -> None:
    sys.stdout.write(f"{line}\n")
    sys.stdout.flush()


@dataclass(frozen=True)
class KernelTarget:
    """One isolated sub-kernel cycling over all dynamic layers in ``wl``, with mean FLOP/byte models."""

    name: str
    per_layer_fns: tuple[Callable[[], object], ...]
    mean_flops: float | None
    mean_est_bytes: float

    def make_runner(self) -> Callable[[], object]:
        idx = [0]
        fns = self.per_layer_fns
        n = len(fns)

        def run() -> object:
            fn = fns[idx[0] % n]
            idx[0] += 1
            return fn()

        return run


def _resolve_kernels(requested: list[str]) -> list[str]:
    expanded: list[str] = []
    for item in requested:
        if item in _KERNEL_ALIASES:
            expanded.extend(_KERNEL_ALIASES[item])
        elif item in _KERNEL_ORDER:
            expanded.append(item)
        else:
            raise ValueError(f"Unknown kernel {item!r}; valid choices: {', '.join(_VALID_KERNEL_CHOICES)}")
    return list(dict.fromkeys(expanded))


@contextlib.contextmanager
def _backend_context(backend: str, wl: Gemma4EPWorkload):
    if backend == "grouped_mm":
        with patch.object(sonic_moe, "_use_quack_gather", return_value=False):
            yield
        return
    if backend == "quack":
        if not sonic_moe._use_quack_gather(wl.layers[0].recv_x, wl.gate_up_projs[0], wl.down_projs[0]):
            raise RuntimeError(
                "Quack backend unavailable for this GPU/shape (requires SM100+, 8-aligned hidden/intermediate, "
                "and quack-kernels installed). Re-run with --backend grouped_mm."
            )
        yield
        return
    raise ValueError(f"Unsupported backend {backend!r}")


@contextlib.contextmanager
def _instrument_sonic_moe():
    """Wrap internal ``sonic_moe`` sub-kernels with ``record_function`` + NVTX ranges without touching source."""
    orig_quack = sonic_moe._quack_run_role
    orig_gmm_fwd = sonic_moe._grouped_mm_forward
    orig_gmm_wgrad = sonic_moe._grouped_mm_wgrad
    orig_glu_fwd = sonic_moe._sonic_glu_fwd
    orig_glu_bwd = sonic_moe._sonic_glu_bwd_grad_w
    orig_gather_reduce = sonic_moe.gather_reduce_rows
    orig_padded_idx = sonic_moe._make_padded_a_idx
    orig_cu_seqlens = sonic_moe._make_cu_seqlens
    orig_packed = GluCombine.packed

    @functools.wraps(orig_quack)
    def wrapped_quack(role: str, *args, **kwargs):
        tag = f"sonic.{role}"
        torch.cuda.nvtx.range_push(tag)
        try:
            with record_function(tag):
                return orig_quack(role, *args, **kwargs)
        finally:
            torch.cuda.nvtx.range_pop()

    @functools.wraps(orig_gmm_fwd)
    def wrapped_gmm_fwd(*args, **kwargs):
        tag = "sonic.grouped_mm_fwd"
        torch.cuda.nvtx.range_push(tag)
        try:
            with record_function(tag):
                return orig_gmm_fwd(*args, **kwargs)
        finally:
            torch.cuda.nvtx.range_pop()

    @functools.wraps(orig_gmm_wgrad)
    def wrapped_gmm_wgrad(*args, **kwargs):
        tag = "sonic.grouped_mm_wgrad"
        torch.cuda.nvtx.range_push(tag)
        try:
            with record_function(tag):
                return orig_gmm_wgrad(*args, **kwargs)
        finally:
            torch.cuda.nvtx.range_pop()

    @functools.wraps(orig_glu_fwd)
    def wrapped_glu_fwd(*args, **kwargs):
        tag = "sonic._sonic_glu_fwd"
        torch.cuda.nvtx.range_push(tag)
        try:
            with record_function(tag):
                return orig_glu_fwd(*args, **kwargs)
        finally:
            torch.cuda.nvtx.range_pop()

    @functools.wraps(orig_glu_bwd)
    def wrapped_glu_bwd(*args, **kwargs):
        tag = "sonic._sonic_glu_bwd_grad_w_kernel"
        torch.cuda.nvtx.range_push(tag)
        try:
            with record_function(tag):
                return orig_glu_bwd(*args, **kwargs)
        finally:
            torch.cuda.nvtx.range_pop()

    @functools.wraps(orig_gather_reduce)
    def wrapped_gather_reduce(src, inv_map, weights=None):
        tag = "sonic.gather_reduce_rows_fwd" if weights is not None else "sonic.gather_reduce_rows_bwd"
        torch.cuda.nvtx.range_push(tag)
        try:
            with record_function(tag):
                return orig_gather_reduce(src, inv_map, weights)
        finally:
            torch.cuda.nvtx.range_pop()

    @functools.wraps(orig_padded_idx)
    def wrapped_padded_idx(*args, **kwargs):
        tag = "sonic._make_padded_a_idx"
        torch.cuda.nvtx.range_push(tag)
        try:
            with record_function(tag):
                return orig_padded_idx(*args, **kwargs)
        finally:
            torch.cuda.nvtx.range_pop()

    @functools.wraps(orig_cu_seqlens)
    def wrapped_cu_seqlens(*args, **kwargs):
        tag = "sonic._make_cu_seqlens"
        torch.cuda.nvtx.range_push(tag)
        try:
            with record_function(tag):
                return orig_cu_seqlens(*args, **kwargs)
        finally:
            torch.cuda.nvtx.range_pop()

    @functools.wraps(orig_packed)
    def wrapped_packed(self, gate_up: torch.Tensor) -> torch.Tensor:
        tag = "sonic.combine.packed"
        torch.cuda.nvtx.range_push(tag)
        try:
            with record_function(tag):
                return orig_packed(self, gate_up)
        finally:
            torch.cuda.nvtx.range_pop()

    with (
        patch.object(sonic_moe, "_quack_run_role", wrapped_quack),
        patch.object(sonic_moe, "_grouped_mm_forward", wrapped_gmm_fwd),
        patch.object(sonic_moe, "_grouped_mm_wgrad", wrapped_gmm_wgrad),
        patch.object(sonic_moe, "_sonic_glu_fwd", wrapped_glu_fwd),
        patch.object(sonic_moe, "_sonic_glu_bwd_grad_w", wrapped_glu_bwd),
        patch.object(sonic_moe, "gather_reduce_rows", wrapped_gather_reduce),
        patch.object(sonic_moe, "_make_padded_a_idx", wrapped_padded_idx),
        patch.object(sonic_moe, "_make_cu_seqlens", wrapped_cu_seqlens),
        patch.object(GluCombine, "packed", wrapped_packed),
    ):
        yield


def _build_kernel_targets(wl: Gemma4EPWorkload, backend: str) -> dict[str, KernelTarget]:
    """Construct per-layer isolated callables and mean FLOP/byte models for every sub-kernel."""
    per_name_fns: dict[str, list[Callable[[], object]]] = {name: [] for name in _KERNEL_ORDER}

    for layer, w1, w2 in zip(wl.layers, wl.gate_up_projs, wl.down_projs, strict=True):
        x = layer.recv_x.contiguous()
        s = layer.sorted_weights_fp32.to(wl.dtype).contiguous()
        offs = layer.offs
        idx = layer.sorted_token_idx
        w1_t = w1.transpose(-2, -1)
        w2_t = w2.transpose(-2, -1)

        cu_seqlens = sonic_moe._make_cu_seqlens(offs)
        a_idx = sonic_moe._make_padded_a_idx(idx)
        grad_c = layer.grad_out.to(w2.dtype).contiguous()
        z = torch.empty((layer.n_sorted, 2 * wl.intermediate), device=x.device, dtype=wl.dtype)
        y = torch.empty((layer.n_sorted, wl.hidden), device=x.device, dtype=wl.dtype)
        dh_unw = torch.empty((layer.n_sorted, wl.intermediate), device=x.device, dtype=wl.dtype)
        dw2 = torch.empty_like(w2)
        dw1 = torch.empty_like(w1)
        dx_sorted = torch.empty((layer.n_sorted, wl.hidden), device=x.device, dtype=wl.dtype)

        if backend == "quack":
            sonic_moe._quack_run_role("fwd_w1", x, w1_t, z, cu_seqlens_m=cu_seqlens, a_idx=a_idx)
            h_act = wl.combine.packed(z).contiguous()
            sonic_moe._quack_run_role("fwd_w2", h_act, w2_t, y, cu_seqlens_m=cu_seqlens)
            sonic_moe._quack_run_role("bwd_dh", grad_c, w2, dh_unw, cu_seqlens_m=cu_seqlens, a_idx=a_idx)
            dz, h_weighted, _ = sonic_moe._sonic_glu_bwd_grad_w(
                z, dh_unw, s, wl.combine, compute_grad_w=True, compute_h_weighted=True, compute_dz=True
            )
            assert dz is not None and h_weighted is not None
            sonic_moe._quack_run_role("bwd_dx", dz, w1, dx_sorted, cu_seqlens_m=cu_seqlens)

            grad_c_t = grad_c.transpose(0, 1)
            h_weighted_t = h_weighted.transpose(0, 1)
            dw2_t = dw2.transpose(-2, -1)
            x_t = x.transpose(0, 1)
            dz_t = dz.transpose(0, 1)

            per_name_fns["fwd_w1"].append(
                functools.partial(
                    sonic_moe._quack_run_role, "fwd_w1", x, w1_t, z, cu_seqlens_m=cu_seqlens, a_idx=a_idx
                )
            )
            per_name_fns["fwd_w2"].append(
                functools.partial(sonic_moe._quack_run_role, "fwd_w2", h_act, w2_t, y, cu_seqlens_m=cu_seqlens)
            )
            per_name_fns["bwd_dh"].append(
                functools.partial(
                    sonic_moe._quack_run_role, "bwd_dh", grad_c, w2, dh_unw, cu_seqlens_m=cu_seqlens, a_idx=a_idx
                )
            )
            per_name_fns["bwd_dw2"].append(
                functools.partial(
                    sonic_moe._quack_run_role,
                    "bwd_dw2",
                    grad_c_t,
                    h_weighted_t,
                    dw2_t,
                    cu_seqlens_k=cu_seqlens,
                    a_idx=a_idx,
                )
            )
            per_name_fns["bwd_dw1"].append(
                functools.partial(
                    sonic_moe._quack_run_role, "bwd_dw1", x_t, dz_t, dw1, cu_seqlens_k=cu_seqlens, a_idx=a_idx
                )
            )
            per_name_fns["bwd_dx"].append(
                functools.partial(sonic_moe._quack_run_role, "bwd_dx", dz, w1, dx_sorted, cu_seqlens_m=cu_seqlens)
            )
        else:
            x_sorted = x.index_select(0, idx)
            z = sonic_moe._grouped_mm_forward(x_sorted, w1, offs)
            h_act = wl.combine.packed(z)
            y = sonic_moe._grouped_mm_forward(h_act, w2, offs)
            dy_gathered = grad_c.index_select(0, idx)
            dh_unw = sonic_moe._grouped_mm_forward(dy_gathered, w2_t, offs)
            dz, h_weighted, _ = sonic_moe._sonic_glu_bwd_grad_w(
                z, dh_unw, s, wl.combine, compute_grad_w=True, compute_h_weighted=True, compute_dz=True
            )
            assert dz is not None and h_weighted is not None
            dx_sorted = sonic_moe._grouped_mm_forward(dz, w1_t, offs)

            per_name_fns["fwd_w1"].append(functools.partial(sonic_moe._grouped_mm_forward, x_sorted, w1, offs))
            per_name_fns["fwd_w2"].append(functools.partial(sonic_moe._grouped_mm_forward, h_act, w2, offs))
            per_name_fns["bwd_dh"].append(functools.partial(sonic_moe._grouped_mm_forward, dy_gathered, w2_t, offs))
            per_name_fns["bwd_dw2"].append(
                functools.partial(sonic_moe._grouped_mm_wgrad, h_weighted, dy_gathered, offs)
            )
            per_name_fns["bwd_dw1"].append(functools.partial(sonic_moe._grouped_mm_wgrad, x_sorted, dz, offs))
            per_name_fns["bwd_dx"].append(functools.partial(sonic_moe._grouped_mm_forward, dz, w1_t, offs))

        counts_arg = layer.recv_counts if wl.ep_size > 1 else None
        per_name_fns["sort_routing_by_expert"].append(
            functools.partial(
                sort_routing_by_expert, layer.recv_topk_idx, layer.recv_topk_weights, wl.experts_per_rank, counts_arg
            )
        )
        per_name_fns["_make_cu_seqlens"].append(functools.partial(sonic_moe._make_cu_seqlens, offs))
        per_name_fns["_make_padded_a_idx"].append(functools.partial(sonic_moe._make_padded_a_idx, idx))
        per_name_fns["combine.packed"].append(
            functools.partial(_run_packed_glu, wl.combine, z, contiguous=(backend == "quack"))
        )
        per_name_fns["gather_reduce_rows_fwd"].append(functools.partial(gather_reduce_rows, y, layer.inv_map, s))
        per_name_fns["grad_out_contig"].append(functools.partial(_run_grad_contig, layer.grad_out, w2.dtype))
        per_name_fns["_sonic_glu_bwd_grad_w_kernel"].append(
            functools.partial(
                sonic_moe._sonic_glu_bwd_grad_w,
                z,
                dh_unw,
                s,
                wl.combine,
                compute_grad_w=True,
                compute_h_weighted=True,
                compute_dz=True,
            )
        )
        per_name_fns["gather_reduce_rows_bwd"].append(
            functools.partial(_run_dx_unpermute, dx_sorted, layer.inv_map, x.dtype)
        )

    m = wl.mean_n_sorted
    n_recv = wl.mean_recv_tokens
    h = float(wl.hidden)
    inter = float(wl.intermediate)
    e = float(wl.experts_per_rank)
    k = float(wl.top_k)
    eb = float(wl.layers[0].recv_x.element_size())
    idx_bytes = m * 4.0 if backend == "quack" else 0.0
    f_w1 = 2.0 * m * h * (2.0 * inter)
    f_w2 = 2.0 * m * inter * h

    specs: dict[str, tuple[float | None, float]] = {
        "sort_routing_by_expert": (None, n_recv * k * (8.0 + 4.0 + 4.0) + m * (8.0 + 4.0)),
        "_make_cu_seqlens": (None, (2.0 * e + 1.0) * 4.0),
        "_make_padded_a_idx": (None, m * 8.0 + (m + 128.0) * 4.0 + m * 4.0),
        "fwd_w1": (f_w1, (m * h + e * h * 2.0 * inter + m * 2.0 * inter) * eb + idx_bytes),
        "combine.packed": (None, 3.0 * m * inter * eb),
        "fwd_w2": (f_w2, (m * inter + e * inter * h + m * h) * eb),
        "gather_reduce_rows_fwd": (None, (m * h + n_recv * h + m) * eb + n_recv * k * 4.0),
        "grad_out_contig": (None, 2.0 * n_recv * h * eb),
        "bwd_dh": (f_w2, (m * h + e * inter * h + m * inter) * eb + idx_bytes),
        "_sonic_glu_bwd_grad_w_kernel": (None, 6.0 * m * inter * eb + m * (eb + 4.0)),
        "bwd_dw2": (f_w2, (m * h + m * inter + e * inter * h) * eb + idx_bytes),
        "bwd_dw1": (f_w1, (m * h + m * 2.0 * inter + e * h * 2.0 * inter) * eb + idx_bytes),
        "bwd_dx": (f_w1, (m * 2.0 * inter + e * h * 2.0 * inter + m * h) * eb),
        "gather_reduce_rows_bwd": (None, (m * h + n_recv * h) * eb + n_recv * k * 4.0),
    }

    return {
        name: KernelTarget(
            name=name,
            per_layer_fns=tuple(per_name_fns[name]),
            mean_flops=specs[name][0],
            mean_est_bytes=specs[name][1],
        )
        for name in _KERNEL_ORDER
    }


def _run_packed_glu(combine: GluCombine, z: torch.Tensor, *, contiguous: bool) -> torch.Tensor:
    out = sonic_moe._sonic_glu_fwd(z, combine)
    return out.contiguous() if contiguous else out


def _run_grad_contig(grad_out: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return grad_out.to(dtype).contiguous()


def _run_dx_unpermute(dx_sorted: torch.Tensor, inv_map: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return gather_reduce_rows(dx_sorted, inv_map).to(dtype)


def _prepare_stack_leaves(
    wl: Gemma4EPWorkload,
    *,
    include_sort: bool,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    xs = [layer.recv_x.detach().clone().requires_grad_(True) for layer in wl.layers]
    if include_sort:
        ws = [layer.recv_topk_weights.detach().clone().requires_grad_(True) for layer in wl.layers]
    else:
        ws = [layer.sorted_weights_fp32.to(wl.dtype).detach().clone().requires_grad_(True) for layer in wl.layers]
    params: list[torch.Tensor] = []
    for w1, w2 in zip(wl.gate_up_projs, wl.down_projs, strict=True):
        w1.requires_grad_(True)
        w2.requires_grad_(True)
        w1.grad = None
        w2.grad = None
        params.extend((w1, w2))
    params.extend(xs)
    params.extend(ws)
    return xs, ws, params


def _run_full_layer(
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
        torch.cuda.nvtx.range_push("sonic.sort_routing_by_expert")
        try:
            with record_function("sonic.sort_routing_by_expert"):
                sorted_token_idx, sorted_weights, _, offs, inv_map = sort_routing_by_expert(
                    layer.recv_topk_idx, w_in, wl.experts_per_rank, counts_arg
                )
        finally:
            torch.cuda.nvtx.range_pop()
        weights_cast = sorted_weights.to(wl.dtype)
    else:
        sorted_token_idx = layer.sorted_token_idx
        offs = layer.offs
        inv_map = layer.inv_map
        weights_cast = w_in

    with torch.amp.autocast("cuda", dtype=wl.dtype):
        return sonic_moe_ffn(x, w1, w2, offs, sorted_token_idx, weights_cast, inv_map, wl.combine)


def _run_full_stack_fwd(
    xs: list[torch.Tensor],
    ws: list[torch.Tensor],
    wl: Gemma4EPWorkload,
    *,
    include_sort: bool,
) -> list[torch.Tensor]:
    return [
        _run_full_layer(layer, x, w1, w2, w_in, wl, include_sort=include_sort)
        for layer, x, w1, w2, w_in in zip(wl.layers, xs, wl.gate_up_projs, wl.down_projs, ws, strict=True)
    ]


def _run_full_stack_bwd(outs: list[torch.Tensor], wl: Gemma4EPWorkload) -> None:
    for idx in range(wl.num_layers - 1, -1, -1):
        outs[idx].backward(wl.layers[idx].grad_out)


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    idx = (len(ordered) - 1) * pct / 100.0
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)


def _time_cuda_events(
    fn: Callable[[], object],
    *,
    warmup: int,
    iters: int,
    l2_buf: torch.Tensor | None,
    prepare: Callable[[], None] | None = None,
) -> list[float]:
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


def _evt_self_cuda_us(evt: object) -> float:
    val = getattr(evt, "self_device_time_total", None)
    if val is None:
        val = getattr(evt, "self_cuda_time_total", 0.0)
    return float(val)


def _evt_total_cuda_us(evt: object) -> float:
    val = getattr(evt, "device_time_total", None)
    if val is None:
        val = getattr(evt, "cuda_time_total", 0.0)
    return float(val)


def _print_torch_range_summary(prof: object, *, title: str, divisor: int) -> list[dict]:
    """Print ``sonic.*`` annotated range totals and top raw CUDA kernels from a completed profiler."""
    averages = prof.key_averages()
    sonic_rows: list[dict] = []
    for evt in averages:
        if evt.key.startswith("sonic."):
            total_cuda_ms = _evt_total_cuda_us(evt) / 1000.0 / max(1, divisor)
            self_cpu_ms = float(evt.self_cpu_time_total) / 1000.0 / max(1, divisor)
            total_cpu_ms = float(evt.cpu_time_total) / 1000.0 / max(1, divisor)
            sonic_rows.append(
                {
                    "range": evt.key,
                    "calls_per_unit": evt.count / max(1, divisor),
                    "cuda_ms": total_cuda_ms,
                    "cpu_total_ms": total_cpu_ms,
                    "cpu_self_ms": self_cpu_ms,
                }
            )
    sonic_rows.sort(key=lambda r: r["cuda_ms"], reverse=True)

    if sonic_rows:
        _emit(f"\n--- torch.profiler annotated ranges: {title} (per-layer avg) ---")
        _emit(f"{'range':<36} {'calls':>6} {'CUDA ms':>9} {'30L ms':>8} {'CPU tot':>9} {'CPU self':>9}")
        _emit("-" * 82)
        for r in sonic_rows:
            _emit(
                f"{r['range']:<36} {r['calls_per_unit']:6.1f} {r['cuda_ms']:9.3f} "
                f"{r['cuda_ms'] * GEMMA4_NUM_LAYERS:8.2f} {r['cpu_total_ms']:9.3f} {r['cpu_self_ms']:9.3f}"
            )

    kernel_rows = [evt for evt in averages if _evt_self_cuda_us(evt) > 0.0 and not evt.key.startswith("sonic.")]
    kernel_rows.sort(key=_evt_self_cuda_us, reverse=True)
    total_self_cuda_us = sum(_evt_self_cuda_us(evt) for evt in kernel_rows)
    if kernel_rows:
        _emit(f"\n--- Top 15 CUDA ops/kernels: {title} (per-layer avg) ---")
        _emit(f"{'kernel / op':<54} {'calls':>6} {'CUDA ms':>9} {'%':>7}")
        _emit("-" * 80)
        for evt in kernel_rows[:15]:
            us = _evt_self_cuda_us(evt)
            pct = 100.0 * us / total_self_cuda_us if total_self_cuda_us > 0.0 else 0.0
            label = evt.key if len(evt.key) <= 54 else f"{evt.key[:51]}..."
            _emit(f"{label:<54} {evt.count / max(1, divisor):6.1f} {us / 1000.0 / max(1, divisor):9.3f} {pct:6.1f}%")

    return sonic_rows


def _profile_full_cuda_events(
    wl: Gemma4EPWorkload,
    *,
    backend: str,
    include_sort: bool,
    warmup: int,
    iters: int,
    l2_buf: torch.Tensor | None,
) -> dict:
    xs, ws, params = _prepare_stack_leaves(wl, include_sort=include_sort)

    def clear_grads() -> None:
        for p in params:
            p.grad = None

    with torch.no_grad():
        fwd_samples = _time_cuda_events(
            lambda: _run_full_stack_fwd(xs, ws, wl, include_sort=include_sort),
            warmup=warmup,
            iters=iters,
            l2_buf=l2_buf,
        )

    holder: list[list[torch.Tensor] | None] = [None]

    def prep_bwd() -> None:
        clear_grads()
        holder[0] = _run_full_stack_fwd(xs, ws, wl, include_sort=include_sort)

    def run_bwd() -> None:
        outs = holder[0]
        holder[0] = None
        assert outs is not None
        _run_full_stack_bwd(outs, wl)

    bwd_samples = _time_cuda_events(run_bwd, warmup=warmup, iters=iters, l2_buf=l2_buf, prepare=prep_bwd)

    def run_fb() -> None:
        outs = _run_full_stack_fwd(xs, ws, wl, include_sort=include_sort)
        _run_full_stack_bwd(outs, wl)

    fb_samples = _time_cuda_events(run_fb, warmup=warmup, iters=iters, l2_buf=l2_buf, prepare=clear_grads)

    m_tot, h, inter = float(wl.total_n_sorted), float(wl.hidden), float(wl.intermediate)
    fwd_ms = statistics.median(fwd_samples)
    bwd_ms = statistics.median(bwd_samples)
    fb_ms = statistics.median(fb_samples)
    n_l = wl.num_layers
    summary = {
        "backend": backend,
        "layers": n_l,
        "fwd_ms_per_layer": fwd_ms / n_l,
        "bwd_ms_per_layer": bwd_ms / n_l,
        "fwd_bwd_ms_per_layer": fb_ms / n_l,
        "fwd_bwd_p10_ms_per_layer": _percentile(fb_samples, 10) / n_l,
        "fwd_bwd_p90_ms_per_layer": _percentile(fb_samples, 90) / n_l,
        "projected_30l_ms": (fb_ms / n_l) * GEMMA4_NUM_LAYERS,
        "fwd_tflops": (6.0 * m_tot * h * inter) / (fwd_ms * 1e9),
        "bwd_tflops": (12.0 * m_tot * h * inter) / (bwd_ms * 1e9),
        "fwd_bwd_tflops": (18.0 * m_tot * h * inter) / (fb_ms * 1e9),
    }

    _emit(
        f"\n=== Full Gemma4 EP{wl.ep_size} stack CUDA events "
        f"({backend}, L={n_l}, local_tokens={wl.local_tokens}, mean_recv={wl.mean_recv_tokens:.0f}, "
        f"mean_sorted={wl.mean_n_sorted:.0f}) ==="
    )
    _emit(
        f"per-layer: fwd={summary['fwd_ms_per_layer']:.3f} ms ({summary['fwd_tflops']:.1f} TFLOPS) | "
        f"bwd={summary['bwd_ms_per_layer']:.3f} ms ({summary['bwd_tflops']:.1f} TFLOPS) | "
        f"f+b={summary['fwd_bwd_ms_per_layer']:.3f} ms "
        f"[p10..p90: {summary['fwd_bwd_p10_ms_per_layer']:.3f}..{summary['fwd_bwd_p90_ms_per_layer']:.3f}] "
        f"({summary['fwd_bwd_tflops']:.1f} TFLOPS) | 30L step={summary['projected_30l_ms']:.2f} ms"
    )
    return summary


def _profile_full_trace(
    wl: Gemma4EPWorkload,
    *,
    backend: str,
    include_sort: bool,
    mode: str,
    out_dir: str,
    warmup: int,
    iters: int,
    with_stack: bool,
) -> list[dict]:
    xs, ws, params = _prepare_stack_leaves(wl, include_sort=include_sort)

    for _ in range(warmup):
        for p in params:
            p.grad = None
        outs = _run_full_stack_fwd(xs, ws, wl, include_sort=include_sort)
        _run_full_stack_bwd(outs, wl)
    torch.cuda.synchronize()

    def run_step(idx: int) -> None:
        for p in params:
            p.grad = None
        torch.cuda.nvtx.range_push(f"sonic.full.step{idx}.fwd")
        with record_function("sonic.full.fwd"):
            outs = _run_full_stack_fwd(xs, ws, wl, include_sort=include_sort)
        torch.cuda.nvtx.range_pop()
        torch.cuda.nvtx.range_push(f"sonic.full.step{idx}.bwd")
        with record_function("sonic.full.bwd"):
            _run_full_stack_bwd(outs, wl)
        torch.cuda.nvtx.range_pop()

    with _instrument_sonic_moe():
        if mode == "torch":
            label = f"sonic_full_{backend}_ep{wl.ep_size}_t{wl.local_tokens}_L{wl.num_layers}"
            with torch_profiler_session(
                out_dir,
                label=label,
                ranks="0",
                with_stack=with_stack,
                profile_memory=True,
                export_memory_timeline=True,
            ) as prof:
                for idx in range(iters):
                    run_step(idx)
                torch.cuda.synchronize()
            _emit(f"[torch.profiler] wrote {label} artifacts to {out_dir}")
            return _print_torch_range_summary(prof, title=label, divisor=iters * wl.num_layers) if prof else []

        cudart = torch.cuda.cudart()
        cudart.cudaProfilerStart()
        for idx in range(iters):
            run_step(idx)
        torch.cuda.synchronize()
        cudart.cudaProfilerStop()
        _emit(f"[cuda_api] captured {iters} warmed {wl.num_layers}-layer steps ({backend}) with NVTX ranges")
        return []


def _profile_kernels_cuda_events(
    targets: list[KernelTarget],
    *,
    backend: str,
    warmup: int,
    iters: int,
    l2_buf: torch.Tensor | None,
) -> list[dict]:
    rows: list[dict] = []
    for target in targets:
        runner = target.make_runner()
        samples = _time_cuda_events(runner, warmup=warmup, iters=iters, l2_buf=l2_buf)
        ms = statistics.median(samples)
        rows.append(
            {
                "kernel": target.name,
                "ms": ms,
                "p10_ms": _percentile(samples, 10),
                "p90_ms": _percentile(samples, 90),
                "projected_30l_ms": ms * GEMMA4_NUM_LAYERS,
                "tflops": (target.mean_flops / (ms * 1e9)) if target.mean_flops is not None else None,
                "gb_s": (target.mean_est_bytes / (ms * 1e6)) if ms > 0.0 else 0.0,
            }
        )
    total_ms = sum(r["ms"] for r in rows)
    for r in rows:
        r["pct"] = 100.0 * r["ms"] / total_ms if total_ms > 0.0 else 0.0

    _emit(
        f"\n=== Per-kernel CUDA events ({backend}, sum={total_ms:.3f} ms/layer, "
        f"30L={total_ms * GEMMA4_NUM_LAYERS:.2f} ms) ==="
    )
    header = f"{'kernel':<30} {'ms/L':>8} {'30L ms':>8} {'p10..p90':>15} {'%':>7} {'TFLOPS':>9} {'est GB/s':>10}"
    _emit(header)
    _emit("-" * len(header))
    for r in rows:
        spread = f"{r['p10_ms']:.3f}..{r['p90_ms']:.3f}"
        tflops = f"{r['tflops']:9.1f}" if r["tflops"] is not None else f"{'-':>9}"
        _emit(
            f"{r['kernel']:<30} {r['ms']:8.3f} {r['projected_30l_ms']:8.2f} {spread:>15} "
            f"{r['pct']:6.1f}% {tflops} {r['gb_s']:10.1f}"
        )
    return rows


def _profile_kernels_trace(
    targets: list[KernelTarget],
    *,
    backend: str,
    mode: str,
    out_dir: str,
    warmup: int,
    iters: int,
    with_stack: bool,
    split_traces: bool,
) -> dict[str, list[dict]]:
    runners = [(target, target.make_runner()) for target in targets]
    for _, runner in runners:
        for _ in range(warmup):
            runner()
    torch.cuda.synchronize()

    def run_target(target: KernelTarget, runner: Callable[[], object]) -> None:
        tag = f"sonic.{target.name}"
        for idx in range(iters):
            torch.cuda.nvtx.range_push(f"{tag}.iter{idx}")
            with record_function(tag):
                runner()
            torch.cuda.nvtx.range_pop()

    summaries: dict[str, list[dict]] = {}
    if mode == "torch":
        if split_traces:
            for target, runner in runners:
                label = f"sonic_kernel_{target.name}_{backend}"
                with torch_profiler_session(
                    out_dir,
                    label=label,
                    ranks="0",
                    with_stack=with_stack,
                    profile_memory=False,
                    export_memory_timeline=False,
                ) as prof:
                    run_target(target, runner)
                    torch.cuda.synchronize()
                _emit(f"[torch.profiler] wrote {label} artifacts to {out_dir}")
                summaries[target.name] = (
                    _print_torch_range_summary(prof, title=label, divisor=iters) if prof is not None else []
                )
        else:
            label = f"sonic_kernels_{backend}"
            with torch_profiler_session(
                out_dir,
                label=label,
                ranks="0",
                with_stack=with_stack,
                profile_memory=False,
                export_memory_timeline=False,
            ) as prof:
                for target, runner in runners:
                    run_target(target, runner)
                torch.cuda.synchronize()
            _emit(f"[torch.profiler] wrote {label} artifacts to {out_dir}")
            summaries["combined"] = (
                _print_torch_range_summary(prof, title=label, divisor=iters) if prof is not None else []
            )
        return summaries

    cudart = torch.cuda.cudart()
    cudart.cudaProfilerStart()
    for target, runner in runners:
        run_target(target, runner)
    torch.cuda.synchronize()
    cudart.cudaProfilerStop()
    names = ", ".join(t.name for t in targets)
    _emit(f"[cuda_api] captured {iters} warmed iters each for: {names}")
    return summaries


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Profile sonic_moe.py on realistic Gemma 4 26B-A4B EP2 workloads.")
    parser.add_argument(
        "--scope",
        choices=("full", "kernels", "both"),
        default="both",
        help="Profile full multi-layer Gemma 4 EP2 pass, isolated sub-kernels, or both (default: both).",
    )
    parser.add_argument(
        "--kernels",
        nargs="+",
        choices=_VALID_KERNEL_CHOICES,
        default=["all"],
        help="Sub-kernels to profile when --scope is kernels or both (default: all).",
    )
    parser.add_argument(
        "--profiler",
        choices=("torch", "cuda_events", "cuda_api", "all"),
        default="all",
        help="torch=torch.profiler trace, cuda_events=CUDA event roofline table, cuda_api=nsys/ncu, all=cuda_events+torch.",
    )
    parser.add_argument("--backend", choices=("quack", "grouped_mm"), default="quack")
    parser.add_argument("--tokens", type=int, default=8192, help="Local tokens per GPU (seq * batch, default: 8192).")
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
        help="Include sort_routing_by_expert in --scope full like EPGemma4MoELayer (default: on).",
    )
    parser.add_argument(
        "--strided-grad", action="store_true", help="Simulate non-256-aligned DeepEP strided grad_out."
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument(
        "--iters", type=int, default=None, help="Measured iterations (default: 24 cuda_events, 3 trace)."
    )
    parser.add_argument(
        "--flush-l2",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Flush 128 MiB L2 between cuda_events iterations (default: on).",
    )
    parser.add_argument("--out-dir", type=str, default="/mnt/halo/outputs/sonic_profile")
    parser.add_argument(
        "--split-traces",
        action="store_true",
        help="Write one separate torch.profiler trace per selected kernel instead of one combined trace.",
    )
    parser.add_argument("--with-stack", action="store_true", help="Include Python stacks in torch.profiler traces.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", type=str, default=None, help="Optional path to save summary JSON.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required to profile halo.kernels.sonic_moe")

    dtype = DTYPE_MAP[args.dtype]
    combine = build_combine(args.activation)
    selected_kernel_names = _resolve_kernels(args.kernels)
    wl = build_gemma4_ep_workload(
        local_tokens=args.tokens,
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

    cc = torch.cuda.get_device_capability()
    _emit(
        f"Device: {torch.cuda.get_device_name()} (SM{cc[0]}{cc[1]}) | backend={args.backend} | "
        f"scope={args.scope} | profiler={args.profiler} | EP={wl.ep_size} ({wl.experts_per_rank}/{wl.num_global_experts}) | "
        f"L={wl.num_layers} | local_tokens={wl.local_tokens} mean_recv={wl.mean_recv_tokens:.0f} "
        f"mean_sorted={wl.mean_n_sorted:.0f} sentinels={wl.mean_sentinel_fraction:.1%} | "
        f"routing={args.routing} (empty={wl.total_empty_experts}, max={wl.max_expert_tokens})"
    )

    event_iters = args.iters if args.iters is not None else 24
    trace_iters = args.iters if args.iters is not None else 3
    l2_buf = torch.empty(_L2_FLUSH_BYTES, dtype=torch.uint8, device="cuda") if args.flush_l2 else None

    report: dict[str, object] = {
        "meta": {
            "device": torch.cuda.get_device_name(),
            "compute_capability": list(cc),
            "torch": torch.__version__,
            "backend": args.backend,
            "scope": args.scope,
            "selected_kernels": selected_kernel_names,
            "ep_size": wl.ep_size,
            "num_layers": wl.num_layers,
            "local_tokens": wl.local_tokens,
            "mean_recv_tokens": wl.mean_recv_tokens,
            "mean_n_sorted": wl.mean_n_sorted,
            "mean_sentinel_fraction": wl.mean_sentinel_fraction,
            "experts_per_rank": wl.experts_per_rank,
            "hidden": wl.hidden,
            "intermediate": wl.intermediate,
            "top_k": wl.top_k,
            "routing": args.routing,
            "include_sort": args.include_sort,
            "strided_grad": args.strided_grad,
        }
    }

    with _backend_context(args.backend, wl):
        # Always warm route-sort + Triton + Quack CuTe-DSL plans before any CUPTI / cudaProfilerApi window.
        warm_route_sort_kernels(wl.top_k, wl.experts_per_rank, wl.layers[0].recv_x.device)
        warm_sonic_moe_kernels(
            wl.experts_per_rank,
            wl.hidden,
            wl.intermediate,
            wl.top_k,
            wl.combine,
            wl.layers[0].recv_x.device,
            wl.dtype,
        )
        torch.cuda.synchronize()

        if args.scope in ("full", "both"):
            if args.profiler in ("cuda_events", "all"):
                report["full_cuda_events"] = _profile_full_cuda_events(
                    wl,
                    backend=args.backend,
                    include_sort=args.include_sort,
                    warmup=args.warmup,
                    iters=event_iters,
                    l2_buf=l2_buf,
                )
            if args.profiler in ("torch", "all"):
                report["full_torch_ranges"] = _profile_full_trace(
                    wl,
                    backend=args.backend,
                    include_sort=args.include_sort,
                    mode="torch",
                    out_dir=args.out_dir,
                    warmup=args.warmup,
                    iters=trace_iters,
                    with_stack=args.with_stack,
                )
            if args.profiler == "cuda_api":
                _profile_full_trace(
                    wl,
                    backend=args.backend,
                    include_sort=args.include_sort,
                    mode="cuda_api",
                    out_dir=args.out_dir,
                    warmup=args.warmup,
                    iters=trace_iters,
                    with_stack=False,
                )

        if args.scope in ("kernels", "both"):
            all_targets = _build_kernel_targets(wl, args.backend)
            targets = [all_targets[name] for name in selected_kernel_names]
            if args.profiler in ("cuda_events", "all"):
                report["kernels_cuda_events"] = _profile_kernels_cuda_events(
                    targets, backend=args.backend, warmup=args.warmup, iters=event_iters, l2_buf=l2_buf
                )
            if args.profiler in ("torch", "all"):
                report["kernels_torch_ranges"] = _profile_kernels_trace(
                    targets,
                    backend=args.backend,
                    mode="torch",
                    out_dir=args.out_dir,
                    warmup=args.warmup,
                    iters=trace_iters,
                    with_stack=args.with_stack,
                    split_traces=args.split_traces,
                )
            if args.profiler == "cuda_api":
                _profile_kernels_trace(
                    targets,
                    backend=args.backend,
                    mode="cuda_api",
                    out_dir=args.out_dir,
                    warmup=args.warmup,
                    iters=trace_iters,
                    with_stack=False,
                    split_traces=False,
                )

    if args.json is not None:
        json_path = Path(args.json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(report, indent=2) + "\n")
        _emit(f"\nWrote profile summary JSON to {json_path}")


if __name__ == "__main__":
    main()
