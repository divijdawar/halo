"""Fused multi-tensor L2 gradient norm-squared Triton kernel.

Sweeps up to 512 contiguous CUDA gradient shards per launch with 128-bit vectorized loads, event-guarded pinned
staging buffers, and zero host syncs (replacing ``torch._foreach_norm``). Set ``HALO_FUSED_GRAD_NORM=0`` to fall back."""

from __future__ import annotations

import threading

import torch
import triton
import triton.language as tl

from halo.env import env_flag

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def fused_grad_norm_enabled() -> bool:
    """Whether the fused multi-tensor gradient norm kernel is enabled (``HALO_FUSED_GRAD_NORM``, default on)."""
    return env_flag("HALO_FUSED_GRAD_NORM", True)


_TABLE_SIZE = 512
_BLOCK_SIZE = 2048
_BLOCKS_PER_PROGRAM = 64
_NORM_NUM_WARPS = 8
_ROW_FIRST_PROGRAM = tl.constexpr(0)
_ROW_NUMEL = tl.constexpr(1)
_ROW_OFF = tl.constexpr(2)
_TABLE_ROWS = 3
_INITIAL_PARTIALS_CAP = 131072
_MAX_STAGING_ENTRIES = 16


@triton.constexpr_function
def _halvings(size: int) -> int:
    return size.bit_length() - 1


@triton.jit(do_not_specialize=["num_tensors"])
def _multi_tensor_norm_sq_kernel(
    base_ptr,
    table_ptr,
    partial_ptr,
    num_tensors,
    ALL_ALIGNED: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Multi-tensor squared L2 norm accumulated in fp32 without atomics (bit-deterministic)."""
    pid = tl.program_id(0)
    tensor = 0
    for level in tl.static_range(_halvings(TABLE_SIZE)):
        probe = tl.minimum(tensor + (TABLE_SIZE >> (level + 1)), num_tensors - 1)
        tensor = tl.where(tl.load(table_ptr + probe) <= pid, probe, tensor)

    t_first = tl.load(table_ptr + _ROW_FIRST_PROGRAM * num_tensors + tensor)
    t_numel = tl.load(table_ptr + _ROW_NUMEL * num_tensors + tensor)
    t_off = tl.load(table_ptr + _ROW_OFF * num_tensors + tensor)
    if ALL_ALIGNED:
        t_off = tl.multiple_of(t_off, 16 // base_ptr.dtype.element_ty.itemsize)

    first_block = (pid - t_first) * BLOCKS_PER_PROGRAM
    n_blocks = tl.cdiv(t_numel, BLOCK_SIZE)
    end_block = tl.minimum(first_block + BLOCKS_PER_PROGRAM, n_blocks)
    full_end = tl.minimum(end_block, t_numel // BLOCK_SIZE)

    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    # Interior full blocks: unmasked 128-bit streaming loads (99.9%+ of gradient bytes).
    for block in range(first_block, full_end):
        offsets = block.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        x = tl.load(base_ptr + t_off + offsets, eviction_policy="evict_first").to(tl.float32)
        acc += x * x
    if full_end < end_block:
        offsets = full_end.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < t_numel
        x = tl.load(base_ptr + t_off + offsets, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        acc += x * x

    tl.store(partial_ptr + pid, tl.sum(acc, axis=0))


class _NormStagingEntry:
    """One pinned host + device pointer table and partial-sum buffer guarded by a CUDA event."""

    __slots__ = ("device", "host_flat", "dev_flat", "partial_buf", "done_event", "in_flight")

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.host_flat = torch.empty(_TABLE_ROWS * _TABLE_SIZE, dtype=torch.int64, pin_memory=True)
        self.dev_flat = torch.empty(_TABLE_ROWS * _TABLE_SIZE, dtype=torch.int64, device=device)
        self.partial_buf = torch.empty(_INITIAL_PARTIALS_CAP, dtype=torch.float32, device=device)
        self.done_event = torch.cuda.Event()
        self.in_flight = False

    def is_ready(self) -> bool:
        if not self.in_flight:
            return True
        if self.done_event.query():
            self.in_flight = False
            return True
        return False

    def partials(self, count: int) -> torch.Tensor:
        if count > self.partial_buf.numel():
            self.partial_buf = torch.empty(count, dtype=torch.float32, device=self.device)
        return self.partial_buf[:count]


class _NormStagingPool:
    """Small event-guarded staging pool per device so multi-bucket grad norms never allocate pinned memory or block."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._entries: list[_NormStagingEntry] = [_NormStagingEntry(device)]

    def acquire(self) -> _NormStagingEntry:
        for entry in self._entries:
            if entry.is_ready():
                return entry
        if len(self._entries) < _MAX_STAGING_ENTRIES:
            entry = _NormStagingEntry(self.device)
            self._entries.append(entry)
            return entry
        oldest = self._entries[0]
        oldest.done_event.synchronize()
        oldest.in_flight = False
        return oldest


_pool_lock = threading.Lock()
_pools: dict[int, _NormStagingPool] = {}
_warmed_keys: set[tuple[torch.dtype, int]] = set()


def _get_pool(device: torch.device) -> _NormStagingPool:
    idx = device.index
    pool = _pools.get(idx)
    if pool is None:
        with _pool_lock:
            pool = _pools.get(idx)
            if pool is None:
                pool = _NormStagingPool(device)
                _pools[idx] = pool
    return pool


def _launch_norm_sq_chunk(tensors: list[torch.Tensor]) -> torch.Tensor:
    base = tensors[0]
    device = base.device
    base_ptr = base.data_ptr()
    elem_size = base.element_size()
    per_program = _BLOCK_SIZE * _BLOCKS_PER_PROGRAM

    first_programs: list[int] = []
    numels: list[int] = []
    offsets: list[int] = []
    num_programs = 0
    all_aligned = (base_ptr & 15) == 0
    for t in tensors:
        n = t.numel()
        ptr = t.data_ptr()
        if all_aligned and (ptr & 15) != 0:
            all_aligned = False
        first_programs.append(num_programs)
        numels.append(n)
        offsets.append((ptr - base_ptr) // elem_size)
        num_programs += (n + per_program - 1) // per_program

    n_tensors = len(tensors)
    entry = _get_pool(device).acquire()

    host_tbl = entry.host_flat[: _TABLE_ROWS * n_tensors].view(_TABLE_ROWS, n_tensors)
    dev_tbl = entry.dev_flat[: _TABLE_ROWS * n_tensors].view(_TABLE_ROWS, n_tensors)
    host_tbl.copy_(torch.tensor((first_programs, numels, offsets), dtype=torch.int64))
    dev_tbl.copy_(host_tbl, non_blocking=True)

    partials = entry.partials(num_programs)
    _multi_tensor_norm_sq_kernel[(num_programs,)](
        base,
        dev_tbl,
        partials,
        n_tensors,
        ALL_ALIGNED=all_aligned,
        TABLE_SIZE=_TABLE_SIZE,
        BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
        BLOCK_SIZE=_BLOCK_SIZE,
        num_warps=_NORM_NUM_WARPS,
    )
    chunk_sum = partials.sum()
    entry.done_event.record()
    entry.in_flight = True
    return chunk_sum


def _fallback_norm_sq(shards: list[torch.Tensor], device) -> torch.Tensor:
    norms = torch._foreach_norm(shards, dtype=torch.float32)
    return torch.linalg.vector_norm(torch.stack(norms)).pow(2).to(device)


def fused_grad_norm_sq(shards: list[torch.Tensor], *, device) -> torch.Tensor:
    """Summed squared L2 norm of ``shards`` in fp32 as a 0-dim tensor on ``device`` (no host sync)."""
    if not shards:
        return torch.zeros((), device=device, dtype=torch.float32)
    if not fused_grad_norm_enabled():
        return _fallback_norm_sq(shards, device)

    by_key: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
    fallback: list[torch.Tensor] = []
    for t in shards:
        if t.numel() == 0:
            continue
        if t.is_cuda and t.is_contiguous() and t.dtype in _SUPPORTED_DTYPES and t.data_ptr() % t.element_size() == 0:
            by_key.setdefault((t.device, t.dtype), []).append(t)
        else:
            fallback.append(t)

    if not by_key:
        if not fallback:
            return torch.zeros((), device=device, dtype=torch.float32)
        return _fallback_norm_sq(fallback, device)

    total: torch.Tensor | None = None
    for tensors in by_key.values():
        for start in range(0, len(tensors), _TABLE_SIZE):
            chunk_sum = _launch_norm_sq_chunk(tensors[start : start + _TABLE_SIZE]).to(device)
            total = chunk_sum if total is None else total + chunk_sum

    if fallback:
        fb = _fallback_norm_sq(fallback, device)
        total = fb if total is None else total + fb

    assert total is not None
    return total


def warm_fused_grad_norm_kernels(
    *,
    dtypes: tuple[torch.dtype, ...] = (torch.bfloat16, torch.float32),
    device: torch.device | None = None,
) -> None:
    """Precompile the aligned and unaligned multi-tensor norm-squared kernels so no rank compiles on step 1."""
    if not (torch.cuda.is_available() and fused_grad_norm_enabled()):
        return
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    if device.type != "cuda":
        return
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    for dtype in dtypes:
        if dtype not in _SUPPORTED_DTYPES:
            continue
        key = (dtype, dev_idx)
        if key in _warmed_keys:
            continue
        _warmed_keys.add(key)
        buf = torch.zeros(32, device=device, dtype=dtype)
        _launch_norm_sq_chunk([buf])
        _launch_norm_sq_chunk([buf[1:]])
