"""Cross-rank DP row rebalancing for chunked linear cross-entropy over a single NVLink domain.

Keeps ``torch.distributed`` collectives in ``halo/trainers/`` (L9) so ``halo/kernels/`` and ``halo/model_loading/``
stay tool-safe and sharding-agnostic.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import Tensor

# Minimum per-rank supervised-token skew before triggering cross-rank NVLink rebalancing.
MIN_BALANCE_SKEW = 64


def compute_rebalance_splits(counts: list[int]) -> tuple[list[list[int]], list[int]]:
    """Deterministic greedy plan mapping ``counts[src]`` supervised rows to balanced ``target_counts[dst]``.

    Returns ``(matrix, target_counts)`` where ``matrix[src][dst]`` is the number of rows rank ``src`` sends to rank
    ``dst``. Each rank keeps as many of its own rows as possible; only surplus rows move over NVLink.
    """
    world = len(counts)
    total = sum(counts)
    base, rem = divmod(total, world)
    targets = [base + (1 if r < rem else 0) for r in range(world)]
    matrix = [[0] * world for _ in range(world)]

    deficits: list[int] = []
    surpluses: list[int] = []
    for r in range(world):
        keep = min(counts[r], targets[r])
        matrix[r][r] = keep
        surpluses.append(counts[r] - keep)
        deficits.append(targets[r] - keep)

    src = 0
    dst = 0
    while src < world and dst < world:
        if surpluses[src] == 0:
            src += 1
            continue
        if deficits[dst] == 0:
            dst += 1
            continue
        move = min(surpluses[src], deficits[dst])
        matrix[src][dst] += move
        surpluses[src] -= move
        deficits[dst] -= move
    return matrix, targets


@dataclass(frozen=True)
class _RebalanceState:
    balanced: bool
    n_valid: int
    work_rows: int
    send_splits: list[int]
    recv_splits: list[int]


class DPRowRebalancer:
    """Rebalances compacted supervised rows across DP ranks via ``all_to_all_single`` so every rank runs equal chunks."""

    def __init__(self, group: dist.ProcessGroup) -> None:
        self.group = group

    def is_active(self) -> bool:
        return dist.is_initialized() and dist.get_world_size(self.group) > 1

    def plan(self, n_valid_t: Tensor, *, row_align: int) -> tuple[int, int, int, _RebalanceState]:
        """Exchange per-rank supervised counts and decide whether to rebalance.

        Requires ``min(target_counts) > 0`` before setting ``balanced=True`` so no rank can take an empty-work early
        return and skip the matching return ``all_to_all_single`` collectives.
        """
        world = dist.get_world_size(self.group)
        rank = dist.get_rank(self.group)
        all_counts_t = torch.empty((world,), device=n_valid_t.device, dtype=torch.int64)
        dist.all_gather_into_tensor(all_counts_t, n_valid_t, group=self.group)
        counts = all_counts_t.tolist()
        n_valid = counts[rank]
        if max(counts) - min(counts) >= MIN_BALANCE_SKEW and sum(counts) >= world:
            matrix, target_counts = compute_rebalance_splits(counts)
            send_splits = matrix[rank]
            recv_splits = [matrix[src][rank] for src in range(world)]
            work_rows = target_counts[rank]
            max_target = max(target_counts)
            ref_aligned = max_target + ((-max_target) % row_align)
            return (
                n_valid,
                work_rows,
                ref_aligned,
                _RebalanceState(True, n_valid, work_rows, send_splits, recv_splits),
            )
        max_c = max(counts)
        ref_aligned = max_c + ((-max_c) % row_align)
        return n_valid, n_valid, ref_aligned, _RebalanceState(False, n_valid, n_valid, [], [])

    def scatter(
        self,
        x_work: Tensor,
        t_work: Tensor,
        *,
        row_align: int,
        ignore_index: int,
        state: _RebalanceState,
    ) -> tuple[Tensor, Tensor, int]:
        """Exchange compacted ``(x, targets)`` rows across DP ranks and pad the receive buffer to ``row_align``."""
        work_rows = state.work_rows
        pad = (-work_rows) % row_align
        x_recv = torch.empty((work_rows + pad, x_work.shape[1]), device=x_work.device, dtype=x_work.dtype)
        t_recv = torch.empty((work_rows + pad,), device=t_work.device, dtype=t_work.dtype)
        dist.all_to_all_single(x_recv[:work_rows], x_work, state.recv_splits, state.send_splits, group=self.group)
        dist.all_to_all_single(t_recv[:work_rows], t_work, state.recv_splits, state.send_splits, group=self.group)
        if pad:
            x_recv[work_rows:].zero_()
            t_recv[work_rows:].fill_(ignore_index)
        return x_recv, t_recv, pad

    def gather(
        self,
        loss_work: Tensor,
        pred_work: Tensor | None,
        dx_work: Tensor | None,
        state: _RebalanceState,
    ) -> tuple[Tensor, Tensor | None, Tensor | None]:
        """Return borrowed ``(loss, predicted_tokens, dx)`` rows to their owning DP ranks."""
        device = loss_work.device
        n_valid, work_rows = state.n_valid, state.work_rows
        if pred_work is not None:
            meta_send = torch.empty((work_rows, 2), device=device, dtype=torch.int64)
            meta_send[:, 0] = loss_work.view(torch.int32).to(torch.int64)
            meta_send[:, 1] = pred_work
            meta_recv = torch.empty((n_valid, 2), device=device, dtype=torch.int64)
            dist.all_to_all_single(meta_recv, meta_send, state.send_splits, state.recv_splits, group=self.group)
            loss_out = meta_recv[:, 0].to(torch.int32).view(torch.float32)
            pred_out: Tensor | None = meta_recv[:, 1].contiguous()
        else:
            loss_out = torch.empty((n_valid,), device=device, dtype=torch.float32)
            dist.all_to_all_single(loss_out, loss_work, state.send_splits, state.recv_splits, group=self.group)
            pred_out = None
        dx_out: Tensor | None = None
        if dx_work is not None:
            dx_out = torch.empty((n_valid, dx_work.shape[1]), device=device, dtype=dx_work.dtype)
            dist.all_to_all_single(dx_out, dx_work, state.send_splits, state.recv_splits, group=self.group)
        return loss_out, pred_out, dx_out
