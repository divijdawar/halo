#!/usr/bin/env python
"""Isolated 1-GPU benchmark for Gemma 4 sliding-window attention at seq <= window (and 2k reference).

Compares (forward + backward, per layer and x25 sliding layers, plus fp64 parity):
  0. baseline_sdpa_mask   : SM80 mem-efficient SDPA + dense bool mask + manual KV repeat (pre-fix s1024 path)
  1. flex_phase1          : halo.models.attention.sdpa_flex_sliding (Phase 1, B=1 loop, SM100 tuned tiles, native GQA)
  2. fa4_dense_causal     : flash_attn.cute.flash_attn_func (SM100 2-CTA head_dim=256, batched, zero-copy [B,S,H,D])
  3. fa4_strided_causal   : flash_attn.cute.flash_attn_func fed head-major transposed views [B,H,S,D].transpose(1,2)
  4. fa2_sdpa_causal      : torch SDPA SDPBackend.FLASH_ATTENTION (is_causal=True, enable_gqa=True, batched, no mask)
  5. fa2_pkg_causal       : flash_attn.flash_attn_func (FA2, batched, zero-copy [B,S,H,D])
  6. flex_batched_shared  : compiled FlexAttention with [B,H,S,D] and one shared B=1 BlockMask (unpacked B > 1)

Also measures mask-building + row_block_masks overhead and verifies fp64 Frobenius relative error for every backend.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Callable
from unittest.mock import patch

import torch
import torch.nn.functional as F
import triton
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.flex_attention import flex_attention

from halo.kernels.jit_cache import ensure_fa4_kernel_cache_env
from halo.models.attention import sdpa_flex_sliding
from halo.models.attention.backend_setup import patch_sdpa_for_wide_heads
from halo.models.attention.sdpa_flex_sliding import (
    _SM100_SLIDING_KERNEL_OPTIONS,
    flex_sliding_attention,
    interval_block_mask,
    key_intervals,
    row_block_masks,
)
from tests.common.attention_stubs import causal_attention
from tests.common.numerics import fro_rel_err

HEADS = 16
KV_HEADS = 8
HEAD_DIM = 256
WINDOW = 1024
SCALE = 1.0
NUM_SLIDING_LAYERS = 25

_BATCHED_FLEX = torch.compile(flex_attention, dynamic=True)


def _make_causal_sliding_mask(batch: int, seq: int, window: int, device: torch.device) -> torch.Tensor:
    pos = torch.arange(seq, device=device)
    base = (pos[None] <= pos[:, None]) & (pos[:, None] - pos[None] < window)
    return base[None, None].expand(batch, 1, seq, seq).contiguous()


def _make_packed_mask(lengths: list[int], window: int, device: torch.device) -> torch.Tensor:
    doc = torch.cat([torch.full((n,), i, device=device) for i, n in enumerate(lengths)])
    pos = torch.arange(doc.numel(), device=device)
    base = (doc[:, None] == doc[None]) & (pos[None] <= pos[:, None]) & (pos[:, None] - pos[None] < window)
    return base[None, None].contiguous()


def _rms_normed_qkv(
    batch: int, seq: int, device: torch.device, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate Gemma 4-like RMS-normed Q, K, V in Gemma 4's actual non-contiguous [B,H,S,D] layout (from [B,S,H,D])."""
    gen = torch.Generator(device=device).manual_seed(seed)

    def _norm(shape):
        x = torch.randn(shape, device=device, generator=gen)
        return (x * x.pow(2).mean(-1, keepdim=True).rsqrt()).bfloat16()

    # Gemma 4 applies q/k/v_proj -> view(B, S, H, D) -> transpose(1, 2) -> rotary (preserves B,S,H,D strides).
    q_bshd = _norm((batch, seq, HEADS, HEAD_DIM))
    k_bshd = _norm((batch, seq, KV_HEADS, HEAD_DIM))
    v_bshd = _norm((batch, seq, KV_HEADS, HEAD_DIM))
    grad_bshd = torch.randn((batch, seq, HEADS, HEAD_DIM), device=device, generator=gen, dtype=torch.bfloat16)
    return q_bshd, k_bshd, v_bshd, grad_bshd


def _bench_fn(fn: Callable[[], None], *, warmup: int = 10, rep: int = 50) -> float:
    return float(triton.testing.do_bench(fn, warmup=warmup, rep=rep))


def _fp64_reference(
    q_bshd: torch.Tensor, k_bshd: torch.Tensor, v_bshd: torch.Tensor, grad_bshd: torch.Tensor, mask: torch.Tensor
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    group = HEADS // KV_HEADS
    q64 = q_bshd.detach().transpose(1, 2).double().requires_grad_()
    k64 = k_bshd.detach().transpose(1, 2).double().requires_grad_()
    v64 = v_bshd.detach().transpose(1, 2).double().requires_grad_()
    scores = (q64 @ k64.repeat_interleave(group, 1).transpose(-1, -2)) * SCALE
    out64 = (torch.softmax(scores.masked_fill(~mask, float("-inf")), -1) @ v64.repeat_interleave(group, 1)).transpose(
        1, 2
    )
    out64.backward(grad_bshd.double())
    return out64.detach(), (q64.grad.transpose(1, 2), k64.grad.transpose(1, 2), v64.grad.transpose(1, 2))


def _eval_errors(
    out_bshd: torch.Tensor,
    dq_bshd: torch.Tensor,
    dk_bshd: torch.Tensor,
    dv_bshd: torch.Tensor,
    ref_out: torch.Tensor,
    ref_grads: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> dict[str, float]:
    return {
        "out": float(fro_rel_err(out_bshd, ref_out)),
        "dq": float(fro_rel_err(dq_bshd, ref_grads[0])),
        "dk": float(fro_rel_err(dk_bshd, ref_grads[1])),
        "dv": float(fro_rel_err(dv_bshd, ref_grads[2])),
    }


def _run_case(batch: int, seq: int, *, packed: list[int] | None = None, check_parity: bool = False) -> dict:
    device = torch.device("cuda")
    q_bshd, k_bshd, v_bshd, grad_bshd = _rms_normed_qkv(batch, seq, device, seed=batch * 10000 + seq)
    mask = (
        _make_packed_mask(packed, WINDOW, device)
        if packed is not None
        else _make_causal_sliding_mask(batch, seq, WINDOW, device)
    )
    is_pure_causal_within_window = packed is None and seq <= WINDOW
    group = HEADS // KV_HEADS
    module = causal_attention(HEADS, KV_HEADS, HEAD_DIM, scaling=SCALE, sliding_window=WINDOW)

    ref_out, ref_grads = _fp64_reference(q_bshd, k_bshd, v_bshd, grad_bshd, mask) if check_parity else (None, None)

    results: dict[str, dict] = {}

    def _record(
        name: str,
        step_fn: Callable[[], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        bench_fn: Callable[[], None],
    ):
        try:
            t0 = time.perf_counter()
            out, dq, dk, dv = step_fn()
            torch.cuda.synchronize()
            first_ms = (time.perf_counter() - t0) * 1000.0
            errs = _eval_errors(out, dq, dk, dv, ref_out, ref_grads) if check_parity else None
            ms = _bench_fn(bench_fn, warmup=25, rep=100)
            entry = {
                "ms_per_layer": round(ms, 4),
                "ms_x25_layers": round(ms * NUM_SLIDING_LAYERS, 3),
                "first_call_ms": round(first_ms, 1),
            }
            if errs is not None:
                entry["fp64_rel_err"] = {k: float(f"{v:.3e}") for k, v in errs.items()}
            results[name] = entry
        except Exception as exc:
            results[name] = {"error": f"{type(exc).__name__}: {str(exc)[:220]}"}

    def _make_leaves_bshd():
        return (
            q_bshd.detach().clone().requires_grad_(),
            k_bshd.detach().clone().requires_grad_(),
            v_bshd.detach().clone().requires_grad_(),
        )

    # 0. Baseline: SM80 mem-efficient SDPA + dense bool mask + manual repeat_kv (pre-fix s1024 path)
    qb, kb, vb = _make_leaves_bshd()

    def _baseline_step():
        qb.grad = kb.grad = vb.grad = None
        q_h, k_h, v_h = qb.transpose(1, 2), kb.transpose(1, 2), vb.transpose(1, 2)
        kk = k_h.repeat_interleave(group, 1)
        vv = v_h.repeat_interleave(group, 1)
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
            out = F.scaled_dot_product_attention(q_h, kk, vv, attn_mask=mask, scale=SCALE).transpose(1, 2).contiguous()
        out.backward(grad_bshd)
        return out.detach(), qb.grad.detach(), kb.grad.detach(), vb.grad.detach()

    _record("baseline_sdpa_mask", _baseline_step, lambda: _baseline_step() and None)

    # 1. Production Halo path: flex_sliding_attention (Phase 1 + Phase 2A FA4 fast path when eligible)
    qf_prod, kf_prod, vf_prod = _make_leaves_bshd()

    def _halo_default_step():
        qf_prod.grad = kf_prod.grad = vf_prod.grad = None
        out, _ = flex_sliding_attention(
            module,
            qf_prod.transpose(1, 2),
            kf_prod.transpose(1, 2),
            vf_prod.transpose(1, 2),
            mask,
            scaling=SCALE,
            sliding_window=WINDOW,
        )
        out.backward(grad_bshd)
        return out.detach(), qf_prod.grad.detach(), kf_prod.grad.detach(), vf_prod.grad.detach()

    _record("halo_flex_sliding", _halo_default_step, lambda: _halo_default_step() and None)

    # 1b. Phase 1 only (HALO_FLEX_SLIDING_FA4=0, compiled FlexAttention B=1 loop)
    row_block_masks(mask)  # pre-populate mask cache (measured separately below)
    qf, kf, vf = _make_leaves_bshd()

    def _flex_phase1_step():
        qf.grad = kf.grad = vf.grad = None
        out, _ = flex_sliding_attention(
            module,
            qf.transpose(1, 2),
            kf.transpose(1, 2),
            vf.transpose(1, 2),
            mask,
            scaling=SCALE,
            sliding_window=WINDOW,
        )
        out.backward(grad_bshd)
        return out.detach(), qf.grad.detach(), kf.grad.detach(), vf.grad.detach()

    with patch.dict(os.environ, {"HALO_FLEX_SLIDING_FA4": "0"}):
        _record("flex_phase1_only", _flex_phase1_step, lambda: _flex_phase1_step() and None)

    # 1c. Measure fresh mask analysis / BlockMask build cost (1x per forward, amortized across 25 layers)
    def run_mask_build():
        for attr in (sdpa_flex_sliding._BLOCK_MASKS_ATTR, sdpa_flex_sliding._MASK_ANALYSIS_ATTR):
            if hasattr(mask, attr):
                delattr(mask, attr)
        if is_pure_causal_within_window:
            sdpa_flex_sliding.is_pure_causal_mask(mask)
        else:
            row_block_masks(mask)

    mask_build_ms = _bench_fn(run_mask_build, warmup=5, rep=25)
    results["mask_setup_once_per_fwd"] = {"ms": round(mask_build_ms, 4)}

    # 2. Candidate 2A: FA4 dense causal (legal for pure causal seq <= window; zero-copy [B, S, H, D]!)
    if is_pure_causal_within_window:
        try:
            from flash_attn.cute import flash_attn_func as fa4_func  # noqa: PLC0415

            q4, k4, v4 = _make_leaves_bshd()

            def _fa4_dense_step():
                q4.grad = k4.grad = v4.grad = None
                out = fa4_func(q4, k4, v4, softmax_scale=SCALE, causal=True, window_size=(None, None))
                out = out[0] if isinstance(out, tuple) else out
                out.backward(grad_bshd)
                return out.detach(), q4.grad.detach(), k4.grad.detach(), v4.grad.detach()

            _record("fa4_dense_causal", _fa4_dense_step, lambda: _fa4_dense_step() and None)

            # Also test head-major contiguous -> .transpose(1, 2) strided view
            q4s = q_bshd.transpose(1, 2).contiguous().detach().requires_grad_()
            k4s = k_bshd.transpose(1, 2).contiguous().detach().requires_grad_()
            v4s = v_bshd.transpose(1, 2).contiguous().detach().requires_grad_()

            def _fa4_strided_step():
                q4s.grad = k4s.grad = v4s.grad = None
                out = fa4_func(
                    q4s.transpose(1, 2),
                    k4s.transpose(1, 2),
                    v4s.transpose(1, 2),
                    softmax_scale=SCALE,
                    causal=True,
                    window_size=(None, None),
                )
                out = out[0] if isinstance(out, tuple) else out
                out.backward(grad_bshd)
                return (
                    out.detach(),
                    q4s.grad.transpose(1, 2).detach(),
                    k4s.grad.transpose(1, 2).detach(),
                    v4s.grad.transpose(1, 2).detach(),
                )

            _record("fa4_strided_causal", _fa4_strided_step, lambda: _fa4_strided_step() and None)
        except Exception as exc:
            results["fa4_dense_causal"] = {"error": f"{type(exc).__name__}: {str(exc)[:220]}"}

        # 3. Candidate 2B: PyTorch SDPA SDPBackend.FLASH_ATTENTION (FA2) with is_causal=True, enable_gqa=True
        q2s, k2s, v2s = _make_leaves_bshd()

        def _fa2_sdpa_step():
            q2s.grad = k2s.grad = v2s.grad = None
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
                out = (
                    F.scaled_dot_product_attention(
                        q2s.transpose(1, 2),
                        k2s.transpose(1, 2),
                        v2s.transpose(1, 2),
                        is_causal=True,
                        scale=SCALE,
                        enable_gqa=True,
                    )
                    .transpose(1, 2)
                    .contiguous()
                )
            out.backward(grad_bshd)
            return out.detach(), q2s.grad.detach(), k2s.grad.detach(), v2s.grad.detach()

        _record("fa2_sdpa_causal", _fa2_sdpa_step, lambda: _fa2_sdpa_step() and None)

        # 4. Candidate 2B-alt: standalone flash_attn.flash_attn_func (FA2, native [B, S, H, D])
        try:
            from flash_attn import flash_attn_func as fa2_func  # noqa: PLC0415

            q2p, k2p, v2p = _make_leaves_bshd()

            def _fa2_pkg_step():
                q2p.grad = k2p.grad = v2p.grad = None
                out = fa2_func(q2p, k2p, v2p, softmax_scale=SCALE, causal=True)
                out.backward(grad_bshd)
                return out.detach(), q2p.grad.detach(), k2p.grad.detach(), v2p.grad.detach()

            _record("fa2_pkg_causal", _fa2_pkg_step, lambda: _fa2_pkg_step() and None)
        except Exception as exc:
            results["fa2_pkg_causal"] = {"error": f"{type(exc).__name__}: {str(exc)[:220]}"}

    # 5. Candidate 2C: Batched FlexAttention with ONE shared B=1 BlockMask (for uniform unpacked B > 1, including 2k!)
    if packed is None and batch > 1:
        shared_bm = interval_block_mask(*key_intervals(mask[0, 0]), seq)
        qfb, kfb, vfb = _make_leaves_bshd()

        def _flex_batched_step():
            qfb.grad = kfb.grad = vfb.grad = None
            out = _BATCHED_FLEX(
                qfb.transpose(1, 2).contiguous(),
                kfb.transpose(1, 2).contiguous(),
                vfb.transpose(1, 2).contiguous(),
                block_mask=shared_bm,
                scale=SCALE,
                enable_gqa=True,
                kernel_options=_SM100_SLIDING_KERNEL_OPTIONS,
            )
            out = out.transpose(1, 2).contiguous()
            out.backward(grad_bshd)
            return out.detach(), qfb.grad.detach(), kfb.grad.detach(), vfb.grad.detach()

        _record("flex_batched_shared", _flex_batched_step, lambda: _flex_batched_step() and None)

    return {
        "batch": batch,
        "seq": seq,
        "packed": packed,
        "gpu": torch.cuda.get_device_name(0),
        "results": results,
    }


def _log(msg: str) -> None:
    sys.stdout.write(msg + "\n")
    sys.stdout.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json-out", type=str, default=None)
    args = parser.parse_args()

    ensure_fa4_kernel_cache_env()
    # Mirror Gemma 4 loader's process-global SDPA pin so flex_phase1 exercises the exact training dispatch.
    patch_sdpa_for_wide_heads()
    sdpa_flex_sliding.register_flex_sliding_attention()
    # Ramp GPU clocks out of idle P-state before timing the first micro-kernel.
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    for _ in range(10):
        _ = a @ a
    torch.cuda.synchronize()
    del a

    cases = [
        (1, 1024, None, True),
        (1, 1024, [600, 424], True),
        (8, 1024, None, True),
        (16, 1024, None, False),
        (32, 1024, None, False),
        (8, 2048, None, False),
    ]

    all_records = []
    for batch, seq, packed, check_parity in cases:
        label = f"B={batch} S={seq}" + (f" packed={packed}" if packed else " unpacked")
        _log(f"\n=== {label} ===")
        rec = _run_case(batch, seq, packed=packed, check_parity=check_parity)
        all_records.append(rec)
        base_ms = rec["results"].get("baseline_sdpa_mask", {}).get("ms_x25_layers")
        for name, vals in rec["results"].items():
            if "error" in vals:
                _log(f"  {name:24s}  ERROR: {vals['error']}")
            elif "ms_x25_layers" in vals:
                speedup = f" ({base_ms / vals['ms_x25_layers']:5.2f}x)" if base_ms else ""
                err_s = ""
                if "fp64_rel_err" in vals:
                    e = vals["fp64_rel_err"]
                    err_s = f"  | err(out/dq/dk/dv)={e['out']:.2e}/{e['dq']:.2e}/{e['dk']:.2e}/{e['dv']:.2e}"
                _log(
                    f"  {name:24s}  {vals['ms_per_layer']:7.3f} ms/layer  "
                    f"x25={vals['ms_x25_layers']:8.2f} ms{speedup}{err_s}"
                )
            else:
                _log(f"  {name:24s}  {vals}")

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(all_records, f, indent=2)


if __name__ == "__main__":
    if not torch.cuda.is_available():
        sys.exit("CUDA GPU required")
    main()
