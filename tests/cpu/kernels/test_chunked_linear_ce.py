#!/usr/bin/env python
"""CPU unit tests for ``halo.kernels.chunked_linear_ce`` (validation, chunking, deferred dW, and quack dispatch)."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from halo.kernels import chunked_linear_ce as clce
from halo.kernels.chunked_linear_ce import (
    _MAX_CE_BLOCK_V,
    _can_use_quack_dw,
    _ce_launch_config,
    _chunked_linear_ce_fwd,
    _dw_gemm_finalize,
    _pad_rows_to_align,
    _plan_chunks,
    _resolve_compute_dtype,
    _run_compacted_and_balanced_fwd,
    chunked_linear_cross_entropy,
)
from halo.trainers.fused_ce_rebalance import compute_rebalance_splits


def _cpu_inplace_softcap_ce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    loss_out: torch.Tensor,
    predicted_out: torch.Tensor | None = None,
    ignore_index: int = -100,
    softcap: float | None = None,
    compute_grad: bool = True,
) -> None:
    """Pure-torch CPU stand-in matching ``inplace_softcap_cross_entropy``'s exact semantics."""
    z = logits.float().detach().requires_grad_(compute_grad)
    s = torch.tanh(z / softcap) * softcap if softcap is not None else z
    per_row = F.cross_entropy(s, targets, ignore_index=ignore_index, reduction="none")
    loss_out.copy_(per_row.detach())
    if predicted_out is not None:
        pred = s.detach().argmax(dim=-1)
        pred = torch.where(targets == ignore_index, torch.full_like(pred, -1), pred)
        predicted_out.copy_(pred)
    if compute_grad:
        per_row.sum().backward()
        assert z.grad is not None
        logits.copy_(z.grad.to(logits.dtype))


def _eager_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int = -100,
    softcap: float | None = None,
    dloss: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    x_ref = x.detach().clone().float().requires_grad_(x.requires_grad)
    w_ref = weight.detach().clone().float().requires_grad_(weight.requires_grad)
    logits = x_ref @ w_ref.T
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    loss = F.cross_entropy(logits, targets, ignore_index=ignore_index, reduction="sum")
    pred = logits.detach().argmax(dim=-1)
    pred = torch.where(targets == ignore_index, torch.full_like(pred, -1), pred)
    if x.requires_grad or weight.requires_grad:
        (loss * dloss).backward()
    return loss.detach(), pred, x_ref.grad, w_ref.grad


def test_can_use_quack_dw_alignment_and_device_guards():
    cuda_dev = torch.device("cuda", 0)
    cpu_dev = torch.device("cpu")
    fake_ops = (object(), object(), object())

    with patch.object(clce, "_quack_dw_ops", return_value=fake_ops):
        assert _can_use_quack_dw(4096, 2816, 262144, torch.bfloat16, cuda_dev) is True
        assert _can_use_quack_dw(1024, 2816, 262144, torch.float16, cuda_dev) is True
        # CPU and FP32 are rejected.
        assert _can_use_quack_dw(4096, 2816, 262144, torch.bfloat16, cpu_dev) is False
        assert _can_use_quack_dw(4096, 2816, 262144, torch.float32, cuda_dev) is False
        # Explicit opt-out.
        assert _can_use_quack_dw(4096, 2816, 262144, torch.bfloat16, cuda_dev, use_quack=False) is False
        # Unaligned M, H, or V (not multiple of 8).
        assert _can_use_quack_dw(17, 2816, 262144, torch.bfloat16, cuda_dev) is False
        assert _can_use_quack_dw(64, 2815, 262144, torch.bfloat16, cuda_dev) is False
        assert _can_use_quack_dw(64, 2816, 262143, torch.bfloat16, cuda_dev) is False
        assert _can_use_quack_dw(0, 2816, 262144, torch.bfloat16, cuda_dev) is False

    with patch.object(clce, "_quack_dw_ops", return_value=None):
        assert _can_use_quack_dw(4096, 2816, 262144, torch.bfloat16, cuda_dev) is False


def test_ce_launch_config_bounds():
    if not clce._HAS_TRITON:
        pytest.skip("triton not installed on this host")
    for vocab, expected_warps in ((12, 4), (128, 4), (1024, 8), (2048, 8), (4096, 8), (262144, 8)):
        block_v, num_warps = _ce_launch_config(vocab)
        assert 16 <= block_v <= _MAX_CE_BLOCK_V
        assert block_v & (block_v - 1) == 0, "BLOCK_V must be a power of two"
        assert num_warps == expected_warps


def test_plan_chunks_absorbs_small_tails_and_syncs_across_ranks():
    # Small <=6.25% tail absorbed into 1 chunk (prevents 8200 vs 8192 desync at 16k and 16392 vs 16384 at 32k).
    assert _plan_chunks(8200, 8192) == (1, 8200)
    assert _plan_chunks(16392, 16384) == (1, 16392)
    # Multi-chunk splits evenly with 8-aligned chunk sizes; ref_rows keeps both ranks at identical num_chunks.
    n0, c0 = _plan_chunks(16392, 8192, ref_rows=16392)
    n1, c1 = _plan_chunks(16384, 8192, ref_rows=16392)
    assert n0 == n1 == 2 and c0 == 8200 and c1 == 8192
    # Small chunk_size (<16) keeps exact unabsorbed chunking for unit tests.
    assert _plan_chunks(19, 8) == (3, 8)
    assert _plan_chunks(24, 8) == (3, 8)


def test_compute_rebalance_splits_conserves_rows_and_inverts():
    for counts in ([1433, 2662], [0, 100], [100, 0, 50, 210], [512, 512]):
        matrix, targets = compute_rebalance_splits(counts)
        world = len(counts)
        assert sum(targets) == sum(counts)
        assert max(targets) - min(targets) <= 1
        for r in range(world):
            assert sum(matrix[r]) == counts[r], "row sum must equal rank send count"
            assert sum(matrix[src][r] for src in range(world)) == targets[r], "col sum must equal rank target"
            assert matrix[r][r] == min(counts[r], targets[r]), "rank must retain max local rows"


def test_pad_rows_to_align_exactness():
    x = torch.randn(13, 16)
    t = torch.randint(0, 32, (13,))
    x_pad, t_pad, pad = _pad_rows_to_align(x, t, ignore_index=-100, align=8)
    assert pad == 3
    assert x_pad.shape == (16, 16) and t_pad.shape == (16,)
    assert torch.equal(x_pad[:13], x) and torch.equal(x_pad[13:], torch.zeros(3, 16))
    assert torch.equal(t_pad[:13], t) and (t_pad[13:] == -100).all()

    # Already aligned tensor must return without copying.
    x_a = torch.randn(16, 16)
    t_a = torch.randint(0, 32, (16,))
    x_out, t_out, pad_a = _pad_rows_to_align(x_a, t_a, ignore_index=-100, align=8)
    assert pad_a == 0 and x_out is x_a and t_out is t_a


@pytest.mark.parametrize("ignore_pattern", ["half", "none", "all"])
def test_compacted_fwd_matches_uncompacted_on_cpu(ignore_pattern):
    torch.manual_seed(7)
    n_rows, hidden, vocab = 21, 16, 48
    x = torch.randn(n_rows, hidden, dtype=torch.float32, requires_grad=True)
    w = torch.randn(vocab, hidden, dtype=torch.float32, requires_grad=True)
    targets = torch.randint(0, vocab, (n_rows,))
    if ignore_pattern == "half":
        targets[::2] = -100
    elif ignore_pattern == "all":
        targets.fill_(-100)

    dloss_val = 1.0 / 19.0
    ref_loss, ref_pred, ref_dx, ref_dw = _eager_reference(x, w, targets, softcap=30.0, dloss=dloss_val)

    with patch.object(clce, "inplace_softcap_cross_entropy", side_effect=_cpu_inplace_softcap_ce):
        loss_rows, pred, dx, dw_fp32, last_d, last_x, _ = _run_compacted_and_balanced_fwd(
            x.detach(),
            w.detach(),
            targets,
            chunk_size=8,
            ignore_index=-100,
            softcap=30.0,
            need_dx=True,
            need_dw=True,
            return_predicted_tokens=True,
            compact_ignored=True,
            row_rebalancer=None,
            use_quack=False,
            tuned=False,
        )

    assert pred is not None and dx is not None
    dloss = torch.tensor(dloss_val, dtype=torch.float32)
    if last_d is not None:
        assert last_x is not None
        dw = _dw_gemm_finalize(last_d, last_x, dw_fp32, dloss, w.dtype, use_quack=False, tuned=False)
    else:
        assert dw_fp32 is not None
        dw = dw_fp32

    torch.testing.assert_close(loss_rows.sum(), ref_loss, atol=1e-5, rtol=1e-5)
    assert torch.equal(pred, ref_pred)
    torch.testing.assert_close(dx * dloss, ref_dx, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dw, ref_dw, atol=1e-5, rtol=1e-5)


def test_resolve_compute_dtype_promotion():
    assert _resolve_compute_dtype(torch.empty(1, dtype=torch.bfloat16), torch.empty(1, dtype=torch.bfloat16)) == (
        torch.bfloat16
    )
    assert _resolve_compute_dtype(torch.empty(1, dtype=torch.float32), torch.empty(1, dtype=torch.bfloat16)) == (
        torch.float32
    )
    assert _resolve_compute_dtype(torch.empty(1, dtype=torch.float16), torch.empty(1, dtype=torch.float16)) == (
        torch.float16
    )


def test_chunked_linear_cross_entropy_input_validation():
    x = torch.randn(4, 16)
    w = torch.randn(32, 16)
    t = torch.randint(0, 32, (4,))

    with pytest.raises(ValueError, match="reduction"):
        chunked_linear_cross_entropy(x, w, t, reduction="none")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="chunk_size"):
        chunked_linear_cross_entropy(x, w, t, chunk_size=0)
    with pytest.raises(ValueError, match="softcap"):
        chunked_linear_cross_entropy(x, w, t, softcap=0.0)
    with pytest.raises(ValueError, match="Incompatible shapes"):
        chunked_linear_cross_entropy(torch.randn(4, 15), w, t)
    with pytest.raises(ValueError, match="targets shape"):
        chunked_linear_cross_entropy(x, w, torch.randint(0, 32, (3,)))
    with pytest.raises(ValueError, match="CUDA tensors"):
        chunked_linear_cross_entropy(x, w, t)


@pytest.mark.parametrize(
    "n_rows,chunk_size", [(8, 16), (19, 8), (24, 8)], ids=["single", "ragged_multi", "even_multi"]
)
@pytest.mark.parametrize("softcap", [None, 0.25, 30.0], ids=["no_cap", "sat_cap", "gemma4_cap"])
def test_chunked_fwd_and_deferred_dw_match_eager_on_cpu(n_rows, chunk_size, softcap):
    """Exercises single-chunk (dw_fp32=None), multi-chunk, and ragged-tail paths with deferred dW + upstream dloss."""
    torch.manual_seed(0)
    hidden, vocab = 16, 48
    x = torch.randn(n_rows, hidden, dtype=torch.float32, requires_grad=True)
    w = torch.randn(vocab, hidden, dtype=torch.float32, requires_grad=True)
    targets = torch.randint(0, vocab, (n_rows,))
    targets[: max(1, n_rows // 3)] = -100
    dloss_val = 1.0 / 37.0

    ref_loss, ref_pred, ref_dx, ref_dw = _eager_reference(x, w, targets, softcap=softcap, dloss=dloss_val)

    with patch.object(clce, "inplace_softcap_cross_entropy", side_effect=_cpu_inplace_softcap_ce):
        loss_rows, pred, dx, dw_fp32, last_dlogits, last_x, _ = _chunked_linear_ce_fwd(
            x.detach(),
            w.detach(),
            targets,
            chunk_size=chunk_size,
            ignore_index=-100,
            softcap=softcap,
            need_dx=True,
            need_dw=True,
            return_predicted_tokens=True,
            use_quack=False,
            tuned=False,
        )

    if n_rows <= chunk_size:
        assert dw_fp32 is None, "single-chunk path must defer dW without allocating an fp32 [V, H] accumulator"
    else:
        assert dw_fp32 is not None and dw_fp32.dtype == torch.float32

    assert last_dlogits is not None and last_x is not None and dx is not None and pred is not None
    dloss = torch.tensor(dloss_val, dtype=torch.float32)
    dx_scaled = dx * dloss
    dw = _dw_gemm_finalize(last_dlogits, last_x, dw_fp32, dloss, w.dtype, use_quack=False, tuned=False)

    torch.testing.assert_close(loss_rows.sum(), ref_loss, atol=1e-5, rtol=1e-5)
    assert torch.equal(pred, ref_pred)
    torch.testing.assert_close(dx_scaled, ref_dx, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dw, ref_dw, atol=1e-5, rtol=1e-5)


def test_chunked_fwd_all_ignored_and_loss_only_modes():
    torch.manual_seed(1)
    x = torch.randn(12, 16)
    w = torch.randn(32, 16)
    all_ignored = torch.full((12,), -100, dtype=torch.long)

    with patch.object(clce, "inplace_softcap_cross_entropy", side_effect=_cpu_inplace_softcap_ce):
        loss_rows, pred, dx, dw_fp32, last_dlogits, last_x, _ = _chunked_linear_ce_fwd(
            x,
            w,
            all_ignored,
            chunk_size=8,
            ignore_index=-100,
            softcap=30.0,
            need_dx=True,
            need_dw=True,
            return_predicted_tokens=True,
            use_quack=False,
            tuned=False,
        )
    assert loss_rows.sum().item() == 0.0
    assert (pred == -1).all()
    assert dx is not None and torch.equal(dx, torch.zeros_like(dx))
    dw = _dw_gemm_finalize(last_dlogits, last_x, dw_fp32, torch.tensor(1.0), w.dtype, use_quack=False, tuned=False)
    assert torch.equal(dw, torch.zeros_like(dw))

    # Eval / loss-only mode must skip dx, dw, and last-chunk caches entirely.
    targets = torch.randint(0, 32, (12,))
    with patch.object(clce, "inplace_softcap_cross_entropy", side_effect=_cpu_inplace_softcap_ce):
        loss_eval, pred_eval, dx_eval, dw_eval, last_d_eval, last_x_eval, _ = _chunked_linear_ce_fwd(
            x,
            w,
            targets,
            chunk_size=8,
            ignore_index=-100,
            softcap=30.0,
            need_dx=False,
            need_dw=False,
            return_predicted_tokens=False,
            use_quack=False,
            tuned=False,
        )
    assert pred_eval is None and dx_eval is None and dw_eval is None and last_d_eval is None and last_x_eval is None
    assert loss_eval.sum().item() > 0.0


def test_quack_dw_dispatch_sequence_on_aligned_chunks():
    """Verify chunk 0 calls quack ``gemm(..., out=dw)``, middle chunks ``gemm_add_inplace``, and backward ``gemm_add``."""
    calls: list[tuple[str, tuple[int, ...], dict]] = []

    def fake_gemm(a, b, *, out=None, out_dtype=None, alpha=None, tuned=True):
        calls.append(("gemm", tuple(a.shape), {"has_out": out is not None, "out_dtype": out_dtype, "alpha": alpha}))
        res = torch.mm(a.float(), b.float())
        if alpha is not None:
            res = res * alpha
        if out is not None:
            out.copy_(res)
            return out
        return res.to(out_dtype or a.dtype)

    def fake_gemm_add(a, b, c, *, alpha=None, beta=None, out_dtype=None, tuned=True):
        calls.append(("gemm_add", tuple(a.shape), {"alpha": alpha, "beta": beta, "out_dtype": out_dtype}))
        res = torch.mm(a.float(), b.float())
        if alpha is not None:
            res = res * alpha
        c_scaled = c.float() * beta if beta is not None else c.float()
        return (res + c_scaled).to(out_dtype or c.dtype)

    def fake_gemm_add_inplace(a, b, c, *, alpha=None, beta=None, tuned=True):
        calls.append(("gemm_add_inplace", tuple(a.shape), {"alpha": alpha, "beta": beta}))
        res = torch.mm(a.float(), b.float())
        if alpha is not None:
            res = res * alpha
        if beta is not None:
            c.mul_(beta)
        c.add_(res)

    torch.manual_seed(2)
    x = torch.randn(24, 16, dtype=torch.bfloat16)
    w = torch.randn(32, 16, dtype=torch.bfloat16)
    targets = torch.randint(0, 32, (24,))
    dloss = torch.tensor(0.25, dtype=torch.float32)

    with (
        patch.object(clce, "inplace_softcap_cross_entropy", side_effect=_cpu_inplace_softcap_ce),
        patch.object(clce, "_quack_dw_ops", return_value=(fake_gemm, fake_gemm_add, fake_gemm_add_inplace)),
        patch.object(clce, "_can_use_quack_dw", return_value=True),
    ):
        _, _, _, dw_fp32, last_d, last_x, _ = _chunked_linear_ce_fwd(
            x,
            w,
            targets,
            chunk_size=8,
            ignore_index=-100,
            softcap=30.0,
            need_dx=False,
            need_dw=True,
            return_predicted_tokens=False,
            use_quack=True,
            tuned=True,
        )
        dw = _dw_gemm_finalize(last_d, last_x, dw_fp32, dloss, w.dtype, use_quack=True, tuned=True)

    assert [name for name, _, _ in calls] == ["gemm", "gemm_add_inplace", "gemm_add"]
    assert calls[0][2]["has_out"] is True
    assert calls[2][2]["out_dtype"] == torch.bfloat16
    assert dw.dtype == torch.bfloat16


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
