#!/usr/bin/env python
"""GPU numerical parity and memory tests for ``halo.kernels.chunked_linear_ce``.

Compares ``chunked_linear_cross_entropy`` (both the SM100 ``quack`` dW path and the cuBLASLt fallback path) against an
FP32 eager reference across single-chunk, multi-chunk, ragged-tail, softcapped, masked, eval, frozen-head, autocast,
and full Gemma 4 26B-A4B vocabulary (``V=262,144, H=2,816, softcap=30.0``) shapes.
"""

from __future__ import annotations

import gc

import torch
import torch.nn.functional as F

from halo.kernels.chunked_linear_ce import (
    _quack_dw_ops,
    chunked_linear_cross_entropy,
    warm_chunked_linear_ce_kernels,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import cos_sim
from tests.common.rank_log import log

SEED = 42
GEMMA4_H = 2816
GEMMA4_V = 262144
GEMMA4_SOFTCAP = 30.0

LOSS_ATOL_BF16 = 5e-3
GRAD_COS_MIN = 0.999
GRAD_NORM_RATIO_TOL = 2e-2


def _eager_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int = -100,
    reduction: str = "sum",
    softcap: float | None = None,
    upstream_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    x_ref = x.detach().float().clone().requires_grad_(x.requires_grad)
    w_ref = weight.detach().float().clone().requires_grad_(weight.requires_grad)
    logits = x_ref @ w_ref.T
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    loss_sum = F.cross_entropy(logits, targets, ignore_index=ignore_index, reduction="sum")
    loss = loss_sum if reduction == "sum" else loss_sum / (targets != ignore_index).sum().clamp(min=1).float()
    pred = logits.detach().argmax(dim=-1)
    pred = torch.where(targets == ignore_index, torch.full_like(pred, -1), pred)
    if x.requires_grad or weight.requires_grad:
        (loss * upstream_scale).backward()
    return loss.detach(), pred, x_ref.grad, w_ref.grad


def _check_case(
    label: str,
    n_rows: int,
    hidden: int,
    vocab: int,
    *,
    chunk_size: int,
    softcap: float | None,
    reduction: str = "sum",
    dtype: torch.dtype = torch.bfloat16,
    compact_ignored: bool = True,
    use_quack: bool | None = None,
    ignore_frac: float = 0.5,
    upstream_scale: float = 1.0,
    need_dx: bool = True,
    need_dw: bool = True,
    return_predicted: bool = True,
    device: torch.device,
) -> None:
    gen = torch.Generator(device=device).manual_seed(SEED + n_rows + vocab)
    x_base = torch.randn((n_rows, hidden), generator=gen, device=device, dtype=dtype) * 1.5
    w_base = torch.randn((vocab, hidden), generator=gen, device=device, dtype=dtype) * (hidden**-0.5)
    targets = torch.randint(0, vocab, (n_rows,), generator=gen, device=device, dtype=torch.long)
    if ignore_frac >= 1.0:
        targets.fill_(-100)
    elif ignore_frac > 0.0:
        targets[: max(1, int(n_rows * ignore_frac))] = -100

    x_ref = x_base.detach().clone().requires_grad_(need_dx)
    w_ref = w_base.detach().clone().requires_grad_(need_dw)
    ref_loss, ref_pred, ref_dx, ref_dw = _eager_ref(
        x_ref, w_ref, targets, reduction=reduction, softcap=softcap, upstream_scale=upstream_scale
    )

    x_cand = x_base.detach().clone().requires_grad_(need_dx)
    w_cand = w_base.detach().clone().requires_grad_(need_dw)
    if need_dx or need_dw:
        loss, pred = chunked_linear_cross_entropy(
            x_cand,
            w_cand,
            targets,
            reduction=reduction,
            softcap=softcap,
            return_predicted_tokens=return_predicted,
            chunk_size=chunk_size,
            compact_ignored=compact_ignored,
            use_quack=use_quack,
        )
        (loss * upstream_scale).backward()
    else:
        with torch.no_grad():
            loss, pred = chunked_linear_cross_entropy(
                x_cand,
                w_cand,
                targets,
                reduction=reduction,
                softcap=softcap,
                return_predicted_tokens=return_predicted,
                chunk_size=chunk_size,
                compact_ignored=compact_ignored,
                use_quack=use_quack,
            )

    loss_diff = abs(loss.item() - ref_loss.item())
    loss_rel = loss_diff / max(abs(ref_loss.item()), 1.0)
    assert loss_rel < LOSS_ATOL_BF16, (
        f"{label}: loss ref={ref_loss.item():.6f} cand={loss.item():.6f} (rel={loss_rel:.2e})"
    )

    if return_predicted:
        assert pred is not None and pred.dtype == torch.int64 and pred.shape == (n_rows,)
        ignored = targets == -100
        assert (pred[ignored] == -1).all(), f"{label}: ignored rows did not emit -1"
        supervised = ~ignored
        if supervised.any():
            # Compare argmax against the same-dtype matmul + fp32 softcap (avoids BF16-vs-FP32 tie flips on i.i.d. noise).
            with torch.no_grad():
                bf16_logits = (x_base @ w_base.T).float()
                if softcap is not None:
                    bf16_logits = torch.tanh(bf16_logits / softcap) * softcap
                expected_pred = bf16_logits.argmax(dim=-1)
            agree = float((pred[supervised] == expected_pred[supervised]).float().mean().item())
            assert agree >= 0.999, f"{label}: predicted_tokens agreement {agree:.4f} < 0.999"
    else:
        assert pred is None

    summary = f"  {label}: loss={loss.item():.4f} (rel={loss_rel:.2e})"
    if need_dx:
        assert x_cand.grad is not None and x_cand.grad.dtype == dtype and ref_dx is not None
        if ignore_frac >= 1.0:
            assert x_cand.grad.abs().max().item() == 0.0
        else:
            dx_cos = cos_sim(x_cand.grad, ref_dx, label=f"{label}.dx")
            dx_ratio = x_cand.grad.float().norm().item() / max(ref_dx.norm().item(), 1e-12)
            summary += f" | dx cos={dx_cos:.5f} ratio={dx_ratio:.4f}"
            assert dx_cos > GRAD_COS_MIN, f"{label} dx cosine {dx_cos:.5f} < {GRAD_COS_MIN}"
            assert abs(dx_ratio - 1.0) < GRAD_NORM_RATIO_TOL, f"{label} dx norm ratio {dx_ratio:.4f}"
    else:
        assert x_cand.grad is None

    if need_dw:
        assert w_cand.grad is not None and w_cand.grad.dtype == dtype and ref_dw is not None
        if ignore_frac >= 1.0:
            assert w_cand.grad.abs().max().item() == 0.0
        else:
            dw_cos = cos_sim(w_cand.grad, ref_dw, label=f"{label}.dw")
            dw_ratio = w_cand.grad.float().norm().item() / max(ref_dw.norm().item(), 1e-12)
            summary += f" | dw cos={dw_cos:.5f} ratio={dw_ratio:.4f}"
            assert dw_cos > GRAD_COS_MIN, f"{label} dw cosine {dw_cos:.5f} < {GRAD_COS_MIN}"
            assert abs(dw_ratio - 1.0) < GRAD_NORM_RATIO_TOL, f"{label} dw norm ratio {dw_ratio:.4f}"
    else:
        assert w_cand.grad is None

    log(summary)


def _check_fp8_exact_1hot_bwd(device: torch.device) -> None:
    """Verify exact-1-hot absorbed-scale FP8 backward achieves >=0.9999 cosine on Gemma 4 init, peaked, and mixed rows."""
    if torch.cuda.get_device_capability(device)[0] < 9:
        log("  SKIP gemma4_fp8_exact_1hot_bwd (requires SM90+)")
        return
    n_rows, hidden, vocab = 2048, GEMMA4_H, GEMMA4_V
    for label, row_scale in (
        ("init", torch.full((n_rows, 1), 1.5, device=device)),
        ("peaked", torch.full((n_rows, 1), 5.0, device=device)),
        (
            "mixed",
            torch.cat(
                [torch.full((n_rows // 2, 1), 0.5, device=device), torch.full((n_rows // 2, 1), 8.0, device=device)]
            ),
        ),
    ):
        gc.collect()
        torch.cuda.empty_cache()
        gen = torch.Generator(device=device).manual_seed(777)
        x_base = (torch.randn((n_rows, hidden), generator=gen, device=device, dtype=torch.float32) * row_scale).to(
            torch.bfloat16
        )
        w_base = torch.randn((vocab, hidden), generator=gen, device=device, dtype=torch.bfloat16) * (hidden**-0.5)
        targets = torch.randint(0, vocab, (n_rows,), generator=gen, device=device, dtype=torch.long)
        targets[:317] = -100
        num_items = torch.tensor(2048, device=device, dtype=torch.long)

        # Pure BF16 reference via fp8_bwd=False (identical BF16 fwd + FP32 CE).
        x_ref = x_base.detach().clone().requires_grad_(True)
        w_ref = w_base.detach().clone().requires_grad_(True)
        ref_loss, ref_pred = chunked_linear_cross_entropy(
            x_ref,
            w_ref,
            targets,
            num_items_in_batch=num_items,
            softcap=GEMMA4_SOFTCAP,
            return_predicted_tokens=True,
            chunk_size=16384,
            compact_ignored=True,
            fp8_bwd=False,
        )
        ref_loss.backward()

        x_cand = x_base.detach().clone().requires_grad_(True)
        w_cand = w_base.detach().clone().requires_grad_(True)
        cand_loss, cand_pred = chunked_linear_cross_entropy(
            x_cand,
            w_cand,
            targets,
            num_items_in_batch=num_items,
            softcap=GEMMA4_SOFTCAP,
            return_predicted_tokens=True,
            chunk_size=16384,
            compact_ignored=True,
            fp8_bwd=True,
        )
        cand_loss.backward()

        assert ref_pred is not None and cand_pred is not None and torch.equal(cand_pred, ref_pred)
        assert abs(cand_loss.item() - ref_loss.item()) < 1e-5
        assert (
            x_cand.grad is not None and x_ref.grad is not None and w_cand.grad is not None and w_ref.grad is not None
        )
        dx_cos = cos_sim(x_cand.grad, x_ref.grad, label=f"fp8_{label}.dx")
        dx_ratio = x_cand.grad.float().norm().item() / max(x_ref.grad.float().norm().item(), 1e-12)
        dw_cos = cos_sim(w_cand.grad, w_ref.grad, label=f"fp8_{label}.dw")
        dw_ratio = w_cand.grad.float().norm().item() / max(w_ref.grad.float().norm().item(), 1e-12)
        log(
            f"  fp8_exact_1hot[{label}]: lossΔ={abs(cand_loss.item() - ref_loss.item()):.2e} | "
            f"dx cos={dx_cos:.6f} ratio={dx_ratio:.5f} | dw cos={dw_cos:.6f} ratio={dw_ratio:.5f}"
        )
        assert dx_cos > 0.9999 and abs(dx_ratio - 1.0) < 1e-2
        assert dw_cos > 0.9999 and abs(dw_ratio - 1.0) < 1e-2


def _check_num_items_async_dw_overlap(device: torch.device) -> None:
    """Verify ``num_items_in_batch`` async ``dw_stream`` path for both unit and non-unit upstream ``dloss``."""
    for upstream in (1.0, 0.37):
        gen = torch.Generator(device=device).manual_seed(123 + int(upstream * 100))
        n_rows, hidden, vocab = 1024, GEMMA4_H, GEMMA4_V
        x_base = torch.randn((n_rows, hidden), generator=gen, device=device, dtype=torch.bfloat16) * 1.5
        w_base = torch.randn((vocab, hidden), generator=gen, device=device, dtype=torch.bfloat16) * (hidden**-0.5)
        targets = torch.randint(0, vocab, (n_rows,), generator=gen, device=device, dtype=torch.long)
        targets[:377] = -100
        num_items = torch.tensor(1293, device=device, dtype=torch.long)

        x_ref = x_base.detach().clone().requires_grad_(True)
        w_ref = w_base.detach().clone().requires_grad_(True)
        ref_loss_sum, _, ref_dx, ref_dw = _eager_ref(
            x_ref, w_ref, targets, reduction="sum", softcap=GEMMA4_SOFTCAP, upstream_scale=upstream / 1293.0
        )
        ref_loss = ref_loss_sum / 1293.0

        x_cand = x_base.detach().clone().requires_grad_(True)
        w_cand = w_base.detach().clone().requires_grad_(True)
        loss, pred = chunked_linear_cross_entropy(
            x_cand,
            w_cand,
            targets,
            num_items_in_batch=num_items,
            softcap=GEMMA4_SOFTCAP,
            return_predicted_tokens=True,
            chunk_size=16384,
            compact_ignored=True,
        )
        (loss * upstream).backward()

        assert pred is not None and x_cand.grad is not None and w_cand.grad is not None
        loss_rel = abs(loss.item() - ref_loss.item()) / max(abs(ref_loss.item()), 1.0)
        dx_cos = cos_sim(x_cand.grad, ref_dx, label=f"async_dw_{upstream}.dx")
        dw_cos = cos_sim(w_cand.grad, ref_dw, label=f"async_dw_{upstream}.dw")
        dw_ratio = w_cand.grad.float().norm().item() / max(ref_dw.norm().item(), 1e-12)
        log(
            f"  async_dw (upstream={upstream}): loss_rel={loss_rel:.2e} "
            f"dx_cos={dx_cos:.5f} dw_cos={dw_cos:.5f} dw_ratio={dw_ratio:.4f}"
        )
        assert loss_rel < LOSS_ATOL_BF16 and dx_cos > GRAD_COS_MIN and dw_cos > GRAD_COS_MIN
        assert abs(dw_ratio - 1.0) < GRAD_NORM_RATIO_TOL


def _check_gemma4_production_shapes(device: torch.device, *, use_quack: bool) -> None:
    """Verify full Gemma 4 26B-A4B (H=2816, V=262144, softcap=30.0) single-chunk, 2-chunk, and 3-chunk parity."""
    mode = "quack" if use_quack else "cublas_fallback"
    # With 50% ignored compaction: (1024, 8192) -> 1 chunk of 512; (2048, 512) -> 2 chunks; (3072, 512) -> 3 chunks
    # (exercises gemm, gemm_add_inplace, and gemm_add), plus uncompacted parity check.
    for n_rows, cs, compact in ((1024, 8192, True), (2048, 512, True), (3072, 512, True), (1024, 512, False)):
        gc.collect()
        torch.cuda.empty_cache()
        _check_case(
            f"gemma4_{mode}_N{n_rows}_C{cs}_{'cmp' if compact else 'raw'}",
            n_rows,
            GEMMA4_H,
            GEMMA4_V,
            chunk_size=cs,
            softcap=GEMMA4_SOFTCAP,
            reduction="sum",
            compact_ignored=compact,
            upstream_scale=1.0 / max(1, n_rows),
            use_quack=use_quack,
            device=device,
        )


def _check_autocast_and_3d_shape(device: torch.device) -> None:
    """Verify 3D ``[B, S, H]`` inputs under ``torch.amp.autocast('cuda', dtype=bfloat16)`` with fp32 master weight."""
    gen = torch.Generator(device=device).manual_seed(99)
    b, s, h, v = 2, 64, 128, 512
    x = (torch.randn((b, s, h), generator=gen, device=device, dtype=torch.bfloat16) * 1.5).requires_grad_(True)
    w = (torch.randn((v, h), generator=gen, device=device, dtype=torch.float32) * (h**-0.5)).requires_grad_(True)
    targets = torch.randint(0, v, (b, s), generator=gen, device=device, dtype=torch.long)
    targets[:, :16] = -100

    ref_loss, _, ref_dx, ref_dw = _eager_ref(
        x.reshape(-1, h), w, targets.reshape(-1), reduction="mean", softcap=0.1, upstream_scale=1.0
    )

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        loss, pred = chunked_linear_cross_entropy(
            x, w, targets, reduction="mean", softcap=0.1, return_predicted_tokens=True, chunk_size=32
        )
    loss.backward()

    assert x.grad is not None and x.grad.shape == (b, s, h) and x.grad.dtype == torch.bfloat16
    assert w.grad is not None and w.grad.shape == (v, h) and w.grad.dtype == torch.float32
    assert pred is not None and pred.shape == (b * s,)
    loss_rel = abs(loss.item() - ref_loss.item()) / max(abs(ref_loss.item()), 1.0)
    dx_cos = cos_sim(x.grad.reshape(-1, h), ref_dx, label="autocast.dx")
    dw_cos = cos_sim(w.grad, ref_dw, label="autocast.dw")
    log(f"  autocast 3D fp32-weight: loss_rel={loss_rel:.2e} dx_cos={dx_cos:.5f} dw_cos={dw_cos:.5f}")
    assert loss_rel < LOSS_ATOL_BF16 and dx_cos > GRAD_COS_MIN and dw_cos > GRAD_COS_MIN


def _check_single_chunk_memory_bound(device: torch.device) -> None:
    """At 4096x1 with V=262144, deferred dW must avoid allocating a 2.95 GiB fp32 dW accumulator."""
    gc.collect()
    torch.cuda.empty_cache()
    x = torch.randn((4096, GEMMA4_H), device=device, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn((GEMMA4_V, GEMMA4_H), device=device, dtype=torch.bfloat16, requires_grad=True)
    targets = torch.randint(0, GEMMA4_V, (4096,), device=device, dtype=torch.long)

    # Warm up first.
    loss, _ = chunked_linear_cross_entropy(x, w, targets, softcap=GEMMA4_SOFTCAP, chunk_size=4096)
    loss.backward()
    x.grad = None
    w.grad = None
    del loss
    gc.collect()
    torch.cuda.empty_cache()

    base_alloc = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    loss, pred = chunked_linear_cross_entropy(x, w, targets, softcap=GEMMA4_SOFTCAP, chunk_size=4096)
    (loss / 4096.0).backward()
    peak_delta_gib = (torch.cuda.max_memory_allocated(device) - base_alloc) / (1024**3)
    log(f"  4096x1 Gemma4 single-chunk peak Δmem = {peak_delta_gib:.2f} GiB (expected <= 4.2 GiB vs 8.6 GiB baseline)")
    # One 2.0 GiB BF16 logits buffer + one 1.48 GiB BF16 dW output (never the 2.95 GiB FP32 accumulator).
    assert peak_delta_gib < 4.2, f"peak delta memory {peak_delta_gib:.2f} GiB exceeded 4.2 GiB"
    assert pred is not None and w.grad is not None and x.grad is not None


@gpu_test_main(min_world_size=1, prefix="test_chunked_linear_ce")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    device = ctx.device
    torch.cuda.set_device(device)
    has_quack = _quack_dw_ops() is not None
    log(f"quack.gemm_interface available: {has_quack}")

    log("\n--- small shapes: softcap, ragged tails, reduction, modes ---")
    record_check(
        checks,
        "small_ragged_softcap_sat",
        lambda: _check_case(
            "ragged_N19_C8_cap0.05",
            19,
            128,
            512,
            chunk_size=8,
            softcap=0.05,
            reduction="sum",
            upstream_scale=1.0 / 13.0,
            device=device,
        ),
    )
    record_check(
        checks,
        "small_no_softcap_mean",
        lambda: _check_case(
            "even_N64_C16_nocap_mean",
            64,
            128,
            512,
            chunk_size=16,
            softcap=None,
            reduction="mean",
            device=device,
        ),
    )
    record_check(
        checks,
        "small_all_ignored",
        lambda: _check_case(
            "all_ignored_N32_C16",
            32,
            128,
            512,
            chunk_size=16,
            softcap=30.0,
            ignore_frac=1.0,
            device=device,
        ),
    )
    record_check(
        checks,
        "small_frozen_head",
        lambda: _check_case(
            "frozen_head_N48_C16",
            48,
            128,
            512,
            chunk_size=16,
            softcap=30.0,
            need_dx=True,
            need_dw=False,
            device=device,
        ),
    )
    record_check(
        checks,
        "small_eval_loss_only",
        lambda: _check_case(
            "eval_N48_C16",
            48,
            128,
            512,
            chunk_size=16,
            softcap=30.0,
            need_dx=False,
            need_dw=False,
            return_predicted=False,
            device=device,
        ),
    )
    record_check(checks, "autocast_3d_fp32_weight", lambda: _check_autocast_and_3d_shape(device))

    log("\n--- Gemma 4 production shape (H=2816, V=262144, softcap=30.0) ---")
    record_check(
        checks,
        "gemma4_cublas_fallback",
        lambda: _check_gemma4_production_shapes(device, use_quack=False),
    )
    if has_quack:
        record_check(
            checks,
            "gemma4_quack_dw",
            lambda: _check_gemma4_production_shapes(device, use_quack=True),
        )
    record_check(checks, "gemma4_4k_single_chunk_memory", lambda: _check_single_chunk_memory_bound(device))
    record_check(checks, "gemma4_fp8_exact_1hot_bwd", lambda: _check_fp8_exact_1hot_bwd(device))
    record_check(checks, "gemma4_num_items_async_dw", lambda: _check_num_items_async_dw_overlap(device))
    record_check(
        checks,
        "warm_chunked_linear_ce_kernels",
        lambda: warm_chunked_linear_ce_kernels(512, 128, dtype=torch.bfloat16, device=device, softcap=30.0),
    )

    return {"checks": checks}


if __name__ == "__main__":
    run()
