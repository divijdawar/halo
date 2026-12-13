"""AdamW with bf16 master weights and moments (6 B/param), stochastically rounded so a sub-ULP ``lr*step`` update
and the non-negative second moment stay unbiased. The fused step bumps ``_version`` itself, as its Triton stores are
invisible to ATen and the low-precision weight cache keys on the counter."""

import functools
import logging
import math
from collections.abc import Iterable, Sequence
from typing import Any, NamedTuple

import torch
import triton
import triton.language as tl
from torch import Tensor

from halo.optimizers.param_groups import decay_groups
from halo.optimizers.step_skip import DeviceStepSkipMixin, write_unless_skipped
from halo.optimizers.stochastic_rounding import (
    _SR_SEED_MASK,
    SR_BLOCK_SIZE,
    _splitmix64,
    require_param_names,
    sr_param_index,
    sr_round_to_bf16,
    sr_seed_pair,
    stochastic_round_to_bf16,
)
from halo.runtime.dtensor import to_local
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Key of this optimizer's rounding noise; Muon keys its own, so the two never share a stream.
_SR_KEY = 0xB165EED
# One thread per Philox lane of four elements, which beats Triton's default 4 warps on a memory-bound step.
_ADAM_NUM_WARPS = SR_BLOCK_SIZE // 4 // 32
# Rows of the int64 index table (_launch_tables): first program, element count, seed, each role's element offset.
_ROW_FIRST_PROGRAM = tl.constexpr(0)
_ROW_NUMEL = tl.constexpr(1)
_ROW_SEED = tl.constexpr(2)
_ROW_P = tl.constexpr(3)
_ROW_GRAD = tl.constexpr(4)
_ROW_EA = tl.constexpr(5)
_ROW_EASQ = tl.constexpr(6)
_ROLE_ROWS = tuple(row.value for row in (_ROW_P, _ROW_GRAD, _ROW_EA, _ROW_EASQ))
_INDEX_ROWS = _ROW_EASQ.value + 1
# Rows of the fp32 scalar table, in _FusedUpdate.hparams order.
_ROW_BETA1 = tl.constexpr(0)
_ROW_BETA2 = tl.constexpr(1)
_ROW_STEP_SIZE = tl.constexpr(2)
_ROW_BC2_SQRT = tl.constexpr(3)
_ROW_EPS = tl.constexpr(4)
_ROW_WD_FACTOR = tl.constexpr(5)
# 1 - beta from the float64 betas, as the eager step and the bias corrections take it: 1 minus the fp32-rounded beta
# is off by that rounding over 1 - beta (1.3e-5 relative at beta2 0.999), which the bias correction does not cancel.
_ROW_ONE_MINUS_BETA1 = tl.constexpr(6)
_ROW_ONE_MINUS_BETA2 = tl.constexpr(7)
_HPARAM_ROWS = _ROW_ONE_MINUS_BETA2.value + 1
# Each program binary-searches its launch's first-program row, one probe per halving: 8 probes at this cap.
_MAX_TENSORS_PER_LAUNCH = 256
# B200 and B300, where the multi-tensor launch is measured. Elsewhere each launch steps one tensor at TABLE_SIZE 1,
# which compiles to a lone tensor's per-element code.
_MULTI_TENSOR_LAUNCH_CAPABILITIES = frozenset({(10, 0), (10, 3)})
# A program's lookup and table reads run once for all its blocks (the two 1 - beta reads run per block), so a block
# costs about what a lone launch's program does; more would leave a launch of small tensors too few programs to fill
# the GPU.
_BLOCKS_PER_PROGRAM = 16
# 64K registers over 2,048 threads, a lone tensor's launch's count. Uncapped, the per-tensor scalars a program holds
# across its blocks take 48, and an SM fits 5 programs instead of 8.
_ADAM_MAX_REGISTERS = 32
# Triton's launcher specializes an integer argument as divisible when it is a multiple of this, and a pointer
# argument when its address is.
_DIVISIBILITY = tl.constexpr(16)
_DIVISIBILITY_FLAGS = ("NUMEL_DIVISIBLE", "P_ALIGNED", "GRAD_ALIGNED", "EA_ALIGNED", "EASQ_ALIGNED")


@triton.constexpr_function
def _halvings(size: int) -> int:
    return size.bit_length() - 1


@triton.jit
def _program_blocks(
    index_table,
    num_tensors,
    NUMEL_DIVISIBLE: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """The tensor slot this program steps, its element count and the range ``[first, end)`` of its blocks. The slot is
    binary-searched in the sorted first-program row; a probe past ``num_tensors`` reads the last tensor's entry."""
    pid = tl.program_id(0)
    tensor = 0
    for level in tl.static_range(_halvings(TABLE_SIZE)):
        probe = tl.minimum(tensor + (TABLE_SIZE >> (level + 1)), num_tensors - 1)
        tensor = tl.where(tl.load(index_table + probe) <= pid, probe, tensor)
    n_elements = tl.load(index_table + _ROW_NUMEL * num_tensors + tensor)
    # Hinted on the load, as Triton drops a hint applied to the value this call returns.
    if NUMEL_DIVISIBLE:
        n_elements = tl.multiple_of(n_elements, _DIVISIBILITY)
    first = (pid - tl.load(index_table + tensor)) * BLOCKS_PER_PROGRAM
    return tensor, n_elements, first, tl.minimum(first + BLOCKS_PER_PROGRAM, tl.cdiv(n_elements, BLOCK_SIZE))


@triton.jit(do_not_specialize=["num_tensors"])
def _adam_bf16_sr_kernel(
    p_base,
    grad_base,
    ea_base,
    easq_base,
    index_table,
    hparam_table,
    num_tensors,
    grad_scale_ptr,
    skip_ptr,
    HAS_GRAD_SCALE: tl.constexpr,
    HAS_SKIP: tl.constexpr,
    NUMEL_DIVISIBLE: tl.constexpr,
    P_ALIGNED: tl.constexpr,
    GRAD_ALIGNED: tl.constexpr,
    EA_ALIGNED: tl.constexpr,
    EASQ_ALIGNED: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused Adam step for a group of bf16 params: reads bf16, computes fp32, stochastically rounds the writes.
    A block's index within its tensor keys the noise exactly as a launch over that tensor alone would. The clip scale
    applies as CUDA's ``grad.mul_(scale)`` computes it, scale and product rounded to the gradient's dtype. The
    divisibility flags restore what the table loads hide from the compiler: the per-element code, each element's FMA
    association included, depends on them, so a tensor matches its lone launch bit for bit only under its own flags.
    ``num_tensors`` is unspecialized, so how many tensors a launch steps selects no variant."""
    # One Philox call per lane of four elements: 4 x 32 bits give each element two 16-bit draws (high half for the
    # second moment, low half for the weight). A call per element would make the Philox rounds the bound over memory.
    QUARTER: tl.constexpr = BLOCK_SIZE // 4
    tensor, n_elements, first_block, end_block = _program_blocks(
        index_table, num_tensors, NUMEL_DIVISIBLE, TABLE_SIZE, BLOCKS_PER_PROGRAM, BLOCK_SIZE
    )
    if HAS_SKIP:
        end_block = tl.where(tl.load(skip_ptr), first_block, end_block)
    seed = tl.load(index_table + _ROW_SEED * num_tensors + tensor)
    p_off = tl.load(index_table + _ROW_P * num_tensors + tensor)
    grad_off = tl.load(index_table + _ROW_GRAD * num_tensors + tensor)
    ea_off = tl.load(index_table + _ROW_EA * num_tensors + tensor)
    easq_off = tl.load(index_table + _ROW_EASQ * num_tensors + tensor)
    beta1 = tl.load(hparam_table + _ROW_BETA1 * num_tensors + tensor)
    beta2 = tl.load(hparam_table + _ROW_BETA2 * num_tensors + tensor)
    step_size = tl.load(hparam_table + _ROW_STEP_SIZE * num_tensors + tensor)
    bc2_sqrt = tl.load(hparam_table + _ROW_BC2_SQRT * num_tensors + tensor)
    eps = tl.load(hparam_table + _ROW_EPS * num_tensors + tensor)
    wd_factor = tl.load(hparam_table + _ROW_WD_FACTOR * num_tensors + tensor)
    if P_ALIGNED:
        p_off = tl.multiple_of(p_off, _DIVISIBILITY // p_base.dtype.element_ty.itemsize)
    if GRAD_ALIGNED:
        grad_off = tl.multiple_of(grad_off, _DIVISIBILITY // grad_base.dtype.element_ty.itemsize)
    if EA_ALIGNED:
        ea_off = tl.multiple_of(ea_off, _DIVISIBILITY // ea_base.dtype.element_ty.itemsize)
    if EASQ_ALIGNED:
        easq_off = tl.multiple_of(easq_off, _DIVISIBILITY // easq_base.dtype.element_ty.itemsize)

    for block in range(first_block, end_block):
        lane = tl.arange(0, QUARTER)
        offsets = block * BLOCK_SIZE + (lane[:, None] * 4 + tl.arange(0, 4)[None, :])
        mask = offsets < n_elements

        p = tl.load(p_base + p_off + offsets, mask=mask).to(tl.float32)
        grad_raw = tl.load(grad_base + grad_off + offsets, mask=mask)
        grad = grad_raw.to(tl.float32)
        if HAS_GRAD_SCALE:
            scale = tl.load(grad_scale_ptr).to(grad_raw.dtype).to(tl.float32)
            grad = (grad * scale).to(grad_raw.dtype).to(tl.float32)
        ea = tl.load(ea_base + ea_off + offsets, mask=mask).to(tl.float32)
        easq = tl.load(easq_base + easq_off + offsets, mask=mask).to(tl.float32)

        # Read here: hoisted, they change sm_100/sm_103's f32x2 pairing against the per-parameter kernel.
        one_minus_beta1 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA1 * num_tensors + tensor)
        one_minus_beta2 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA2 * num_tensors + tensor)
        ea = tl.fma(one_minus_beta1, grad, beta1 * ea)
        easq = tl.fma(one_minus_beta2 * grad, grad, beta2 * easq)

        # exp_avg is a signed ~zero-mean EMA, so nearest rounding is already unbiased.
        tl.store(ea_base + ea_off + offsets, ea.to(tl.bfloat16), mask=mask)

        r0, r1, r2, r3 = tl.randint4x(seed, block * QUARTER + lane)
        bits = tl.reshape(tl.join(tl.join(r0, r1), tl.join(r2, r3)), (QUARTER, 4)).to(tl.uint32, bitcast=True)
        easq_noise = (bits >> 16).to(tl.int32)
        rand_noise = (bits & 0xFFFF).to(tl.int32)

        # Near the bf16 underflow floor nearest rounding biases this accumulator, and the step, by tens of percent.
        tl.store(easq_base + easq_off + offsets, sr_round_to_bf16(easq, easq_noise), mask=mask)

        # The weight update reads the un-rounded second moment.
        p = p * wd_factor
        denom = tl.math.sqrt(easq) / bc2_sqrt + eps
        p = p - step_size * ea / denom
        tl.store(p_base + p_off + offsets, sr_round_to_bf16(p, rand_noise), mask=mask)


class _FusedUpdate(NamedTuple):
    param: Tensor
    tensors: tuple[Tensor, Tensor, Tensor, Tensor]  # local p, grad, exp_avg, exp_avg_sq
    hparams: tuple[float, float, float, float, float, float, float, float]  # _ROW_BETA1 .. _ROW_ONE_MINUS_BETA2
    seed: int
    divisible: tuple[bool, bool, bool, bool, bool]  # _divisibility(tensors)

    @property
    def group_key(self) -> tuple:
        """A launch specializes on each role's dtype and device and on the divisibility flags."""
        return (*((tensor.device, tensor.dtype) for tensor in self.tensors), self.divisible)


def _step_hparams(group: dict, step: int) -> tuple[float, float, float, float, float, float]:
    """In ``_ROW_BETA1 .. _ROW_WD_FACTOR`` order."""
    beta1, beta2 = group["betas"]
    lr = group["lr"]
    step_size = lr / (1.0 - beta1**step)
    bc2_sqrt = math.sqrt(1.0 - beta2**step)
    return beta1, beta2, step_size, bc2_sqrt, group["eps"], 1.0 - lr * group["weight_decay"]


def _flagged_fp32_operands(
    skip: Tensor, dtype: torch.dtype, beta1: float, beta2: float, wd_factor: float, eps: float
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """0-dim operands that let the skip flag ride the update's own ops: a -0.0 gradient, the moment decays, the weight
    decay factor and ``eps``. Unset, each holds its float's value, so the step writes the same bits. Set, the factors
    are one and ``eps`` is infinite: the moments keep their values and the weight update is a signed zero, which keeps
    every weight except a -0.0 one beside a negative (or -0.0) ``exp_avg``, which turns +0.0."""
    factors = tuple(
        torch.full((), value, dtype=dtype, device=skip.device).masked_fill_(skip, identity)
        for value, identity in ((beta1, 1.0), (beta2, 1.0), (wd_factor, 1.0), (eps, math.inf))
    )
    return torch.full((), -0.0, dtype=torch.float32, device=skip.device), *factors


def _divisibility(tensors: Sequence[Tensor]) -> tuple[bool, bool, bool, bool, bool]:
    """What Triton would mark divisible in a launch over ``tensors`` alone: the element count, each tensor's start."""
    divisor = _DIVISIBILITY.value
    return (tensors[0].numel() % divisor == 0, *(tensor.data_ptr() % divisor == 0 for tensor in tensors))


def _specialization(divisible: Iterable[tuple[bool, ...]]) -> dict[str, bool]:
    """The flags must agree, as flags other than a tensor's own compile other per-element code for it."""
    distinct = set(divisible)
    if len(distinct) != 1:
        raise ValueError(f"a fused AdamWBF16 launch takes one specialization, got {sorted(distinct)}")
    return dict(zip(_DIVISIBILITY_FLAGS, distinct.pop(), strict=True))


def _fused_update(p: Tensor, name: str, state: dict, group: dict) -> _FusedUpdate:
    tensors = (to_local(p), to_local(p.grad), to_local(state["exp_avg"]), to_local(state["exp_avg_sq"]))
    step = state["step"]
    # The kernel derives both noise streams from the first seed.
    seed = sr_seed_pair(_SR_KEY, step, sr_param_index(name))[0]
    beta1, beta2 = group["betas"]
    hparams = (*_step_hparams(group, step), 1.0 - beta1, 1.0 - beta2)
    return _FusedUpdate(p, tensors, hparams, seed, _divisibility(tensors))


def _launch_tables(updates: Sequence[_FusedUpdate]) -> tuple[Tensor, Tensor, int]:
    """The int64 index table, the fp32 scalar table (rounded from Python floats as the launcher rounds a float
    argument) and the total program count. An empty update owns no program."""
    # One launch shares each role's dtype, so the first update's tensors give every role's base and element size.
    bases = [tensor.data_ptr() for tensor in updates[0].tensors]
    sizes = [tensor.element_size() for tensor in updates[0].tensors]
    per_program = SR_BLOCK_SIZE * _BLOCKS_PER_PROGRAM
    rows: list[list[int]] = [[] for _ in range(_INDEX_ROWS)]
    first_programs, numels, seeds = rows[_ROW_FIRST_PROGRAM], rows[_ROW_NUMEL], rows[_ROW_SEED]
    offsets = [rows[row] for row in _ROLE_ROWS]
    num_programs = 0
    for update in updates:
        n = update.tensors[0].numel()
        first_programs.append(num_programs)
        numels.append(n)
        seeds.append(update.seed)
        for column, tensor, base, size in zip(offsets, update.tensors, bases, sizes, strict=True):
            byte_offset = tensor.data_ptr() - base
            if tensor.numel() != n or not tensor.is_contiguous() or byte_offset % size:
                raise ValueError(
                    f"AdamWBF16 steps contiguous, element-aligned local shards: got a {tuple(tensor.shape)} "
                    f"tensor with strides {tensor.stride()} at byte offset {byte_offset} beside a "
                    f"{n}-element parameter"
                )
            column.append(byte_offset // size)
        num_programs += (n + per_program - 1) // per_program
    index = torch.tensor(rows, dtype=torch.int64)
    hparams = torch.tensor(list(zip(*(update.hparams for update in updates), strict=True)), dtype=torch.float32)
    return index, hparams, num_programs


def _launch_fused(
    updates: Sequence[_FusedUpdate],
    index: Tensor,
    hparams: Tensor,
    num_programs: int,
    grad_scale: Tensor | None,
    skip: Tensor | None,
    table_size: int,
) -> None:
    if len(updates) > table_size or table_size & (table_size - 1):
        raise ValueError(
            f"a fused AdamWBF16 launch searches a power-of-two table no smaller than its tensors: got a table of "
            f"{table_size} for {len(updates)} tensors"
        )
    p, grad, exp_avg, exp_avg_sq = updates[0].tensors
    _adam_bf16_sr_kernel[(num_programs,)](
        p,
        grad,
        exp_avg,
        exp_avg_sq,
        index,
        hparams,
        len(updates),
        grad_scale if grad_scale is not None else grad,
        skip if skip is not None else grad,
        HAS_GRAD_SCALE=grad_scale is not None,
        HAS_SKIP=skip is not None,
        TABLE_SIZE=table_size,
        BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
        BLOCK_SIZE=SR_BLOCK_SIZE,
        num_warps=_ADAM_NUM_WARPS,
        maxnreg=_ADAM_MAX_REGISTERS,
        **_specialization(update.divisible for update in updates),
    )


@functools.cache
def _tensors_per_launch(device: torch.device) -> int:
    if torch.cuda.get_device_capability(device) in _MULTI_TENSOR_LAUNCH_CAPABILITIES:
        return _MAX_TENSORS_PER_LAUNCH
    return 1


class _StaticParamMeta:
    """Per-parameter static launch metadata cached across steps so ``step()`` avoids repeating ``sr_param_index``,
    contiguity, and static alignment checks on unchanged parameter/state storages."""

    __slots__ = (
        "name",
        "param_index",
        "p_local",
        "ea_local",
        "easq_local",
        "p_ptr",
        "ea_ptr",
        "easq_ptr",
        "numel",
        "elem_size",
        "num_programs",
        "static_div",
        "p_key",
        "ea_key",
        "easq_key",
    )

    def __init__(self, name: str, p_local: Tensor, ea_local: Tensor, easq_local: Tensor) -> None:
        self.name = name
        self.param_index = sr_param_index(name)
        self.p_local = p_local
        self.ea_local = ea_local
        self.easq_local = easq_local
        self.p_ptr = p_local.data_ptr()
        self.ea_ptr = ea_local.data_ptr()
        self.easq_ptr = easq_local.data_ptr()
        self.numel = p_local.numel()
        self.elem_size = p_local.element_size()
        per_program = SR_BLOCK_SIZE * _BLOCKS_PER_PROGRAM
        self.num_programs = (self.numel + per_program - 1) // per_program
        divisor = _DIVISIBILITY.value
        self.static_div = (
            self.numel % divisor == 0,
            self.p_ptr % divisor == 0,
            self.ea_ptr % divisor == 0,
            self.easq_ptr % divisor == 0,
        )
        self.p_key = (p_local.device, p_local.dtype)
        self.ea_key = (ea_local.device, ea_local.dtype)
        self.easq_key = (easq_local.device, easq_local.dtype)

    def matches(self, name: str, p_local: Tensor, ea_local: Tensor, easq_local: Tensor) -> bool:
        return (
            self.name == name
            and self.p_local is p_local
            and self.ea_local is ea_local
            and self.easq_local is easq_local
            and p_local.data_ptr() == self.p_ptr
            and ea_local.data_ptr() == self.ea_ptr
            and easq_local.data_ptr() == self.easq_ptr
            and p_local.numel() == self.numel
            and p_local.is_contiguous()
            and ea_local.is_contiguous()
            and easq_local.is_contiguous()
        )


_MAX_STAGING_ENTRIES = 16


class _LaunchSlotEntry:
    """One pinned host + device staging table pair guarded by a CUDA completion event."""

    __slots__ = (
        "index_host_flat",
        "hparams_host_flat",
        "index_dev_flat",
        "hparams_dev_flat",
        "done_event",
        "in_flight",
        "last_static_sig",
        "last_num_programs",
    )

    def __init__(self, device: torch.device, capacity: int) -> None:
        use_cuda = device.type == "cuda"
        self.index_host_flat = torch.empty(_INDEX_ROWS * capacity, dtype=torch.int64, pin_memory=use_cuda)
        self.hparams_host_flat = torch.empty(_HPARAM_ROWS * capacity, dtype=torch.float32, pin_memory=use_cuda)
        self.index_dev_flat = torch.empty(_INDEX_ROWS * capacity, dtype=torch.int64, device=device)
        self.hparams_dev_flat = torch.empty(_HPARAM_ROWS * capacity, dtype=torch.float32, device=device)
        self.done_event: torch.cuda.Event | None = torch.cuda.Event() if use_cuda else None
        self.in_flight = False
        self.last_static_sig: tuple | None = None
        self.last_num_programs = 0

    def is_ready(self) -> bool:
        if not self.in_flight or self.done_event is None:
            return True
        if self.done_event.query():
            self.in_flight = False
            return True
        return False


class _LaunchSlotBuffers:
    """Pre-allocated pinned host + device staging tables for one fused AdamWBF16 launch slot, eliminating per-step
    ``cudaHostAlloc``/``cudaFreeHost`` (``pin_memory``) and rebuilding only dynamic rows (seeds, grad offsets, hparams)
    when static parameter/state storages are unchanged. Grows a small ring only while prior launches are still in
    flight, so back-to-back steps enqueue without blocking the host."""

    def __init__(self, device: torch.device, capacity: int) -> None:
        self.device = device
        self.capacity = capacity
        self._entries: list[_LaunchSlotEntry] = [_LaunchSlotEntry(device, capacity)]
        self._active_entry: _LaunchSlotEntry | None = None

    def _acquire_entry(self) -> _LaunchSlotEntry:
        for entry in self._entries:
            if entry.is_ready():
                return entry
        if len(self._entries) < _MAX_STAGING_ENTRIES:
            entry = _LaunchSlotEntry(self.device, self.capacity)
            self._entries.append(entry)
            return entry
        oldest = self._entries[0]
        if oldest.done_event is not None:
            oldest.done_event.synchronize()
        oldest.in_flight = False
        return oldest

    def stage(self, updates: Sequence[_FusedUpdate], metas: Sequence[_StaticParamMeta]) -> tuple[Tensor, Tensor, int]:
        entry = self._acquire_entry()
        n = len(updates)
        index_host = entry.index_host_flat[: _INDEX_ROWS * n].view(_INDEX_ROWS, n)
        hparams_host = entry.hparams_host_flat[: _HPARAM_ROWS * n].view(_HPARAM_ROWS, n)
        index_dev = entry.index_dev_flat[: _INDEX_ROWS * n].view(_INDEX_ROWS, n)
        hparams_dev = entry.hparams_dev_flat[: _HPARAM_ROWS * n].view(_HPARAM_ROWS, n)

        static_sig = (
            n,
            tuple(m.p_ptr for m in metas),
            tuple(m.ea_ptr for m in metas),
            tuple(m.easq_ptr for m in metas),
            tuple(m.numel for m in metas),
        )
        grad_base = updates[0].tensors[1].data_ptr()
        grad_size = updates[0].tensors[1].element_size()

        if static_sig != entry.last_static_sig:
            bases = [tensor.data_ptr() for tensor in updates[0].tensors]
            sizes = [tensor.element_size() for tensor in updates[0].tensors]
            first_programs: list[int] = []
            numels: list[int] = []
            seeds: list[int] = []
            p_offs: list[int] = []
            g_offs: list[int] = []
            ea_offs: list[int] = []
            easq_offs: list[int] = []
            num_programs = 0
            for update, meta in zip(updates, metas, strict=True):
                el = meta.numel
                first_programs.append(num_programs)
                numels.append(el)
                seeds.append(update.seed)
                for col, tensor, base, size in zip(
                    (p_offs, g_offs, ea_offs, easq_offs), update.tensors, bases, sizes, strict=True
                ):
                    byte_offset = tensor.data_ptr() - base
                    if tensor.numel() != el or not tensor.is_contiguous() or byte_offset % size:
                        raise ValueError(
                            f"AdamWBF16 steps contiguous, element-aligned local shards: got a {tuple(tensor.shape)} "
                            f"tensor with strides {tensor.stride()} at byte offset {byte_offset} beside a "
                            f"{el}-element parameter"
                        )
                    col.append(byte_offset // size)
                num_programs += meta.num_programs
            index_host[_ROW_FIRST_PROGRAM.value] = torch.tensor(first_programs, dtype=torch.int64)
            index_host[_ROW_NUMEL.value] = torch.tensor(numels, dtype=torch.int64)
            index_host[_ROW_SEED.value] = torch.tensor(seeds, dtype=torch.int64)
            index_host[_ROW_P.value] = torch.tensor(p_offs, dtype=torch.int64)
            index_host[_ROW_GRAD.value] = torch.tensor(g_offs, dtype=torch.int64)
            index_host[_ROW_EA.value] = torch.tensor(ea_offs, dtype=torch.int64)
            index_host[_ROW_EASQ.value] = torch.tensor(easq_offs, dtype=torch.int64)
            entry.last_static_sig = static_sig
            entry.last_num_programs = num_programs
        else:
            num_programs = entry.last_num_programs
            seeds = []
            g_offs = []
            for update, meta in zip(updates, metas, strict=True):
                seeds.append(update.seed)
                grad = update.tensors[1]
                byte_offset = grad.data_ptr() - grad_base
                if grad.numel() != meta.numel or not grad.is_contiguous() or byte_offset % grad_size:
                    raise ValueError(
                        f"AdamWBF16 steps contiguous, element-aligned local shards: got a {tuple(grad.shape)} "
                        f"tensor with strides {grad.stride()} at byte offset {byte_offset} beside a "
                        f"{meta.numel}-element parameter"
                    )
                g_offs.append(byte_offset // grad_size)
            index_host[_ROW_SEED.value] = torch.tensor(seeds, dtype=torch.int64)
            index_host[_ROW_GRAD.value] = torch.tensor(g_offs, dtype=torch.int64)

        first_hp = updates[0].hparams
        if all(u.hparams is first_hp or u.hparams == first_hp for u in updates):
            for row, val in enumerate(first_hp):
                hparams_host[row].fill_(val)
        else:
            hparams_host.copy_(
                torch.tensor(list(zip(*(u.hparams for u in updates), strict=True)), dtype=torch.float32)
            )

        use_non_blocking = self.device.type == "cuda"
        index_dev.copy_(index_host, non_blocking=use_non_blocking)
        hparams_dev.copy_(hparams_host, non_blocking=use_non_blocking)
        self._active_entry = entry
        return index_dev, hparams_dev, num_programs

    def mark_launched(self) -> None:
        entry = self._active_entry
        self._active_entry = None
        if entry is not None and entry.done_event is not None:
            entry.done_event.record()
            entry.in_flight = True


def _fused_adam_bf16_step(updates: Sequence[_FusedUpdate], grad_scale: Tensor | None, skip: Tensor | None) -> None:
    """Step non-empty ``updates``, at most :func:`_tensors_per_launch` sharing a group key, in one kernel launch."""
    index, hparams, num_programs = _launch_tables(updates)
    device = updates[0].tensors[0].device
    # A pageable copy would synchronize the stream at the step's head.
    index = index.pin_memory().to(device, non_blocking=True)
    hparams = hparams.pin_memory().to(device, non_blocking=True)
    _launch_fused(updates, index, hparams, num_programs, grad_scale, skip, _tensors_per_launch(device))


def _scaled_grad(grad: Tensor, grad_scale: Tensor | None) -> Tensor:
    return grad if grad_scale is None else grad * grad_scale


def _eager_adam_bf16_step(
    p: Tensor,
    grad: Tensor,
    exp_avg: Tensor,
    exp_avg_sq: Tensor,
    step_size: float,
    bc2_sqrt: float,
    eps: float,
    wd_factor: float,
    beta1: float,
    beta2: float,
    sr_seeds: tuple[int, int],
    grad_scale: Tensor | None = None,
    skip: Tensor | None = None,
):
    """Eager Adam step for one bf16 parameter, seeding its two SR writes with ``sr_seeds``."""
    easq_seed, weight_seed = sr_seeds
    p_data = to_local(p).detach()
    grad_fp32 = _scaled_grad(to_local(grad), grad_scale).float()
    exp_avg = to_local(exp_avg)
    exp_avg_sq = to_local(exp_avg_sq)

    # In fp32, as in the kernel, since in-place bf16 ops would lose small gradients.
    ea_fp32 = exp_avg.float()
    ea_fp32.mul_(beta1).add_(grad_fp32, alpha=1.0 - beta1)
    write_unless_skipped(exp_avg, ea_fp32.bfloat16(), skip)

    easq_fp32 = exp_avg_sq.float()
    easq_fp32.mul_(beta2).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)

    # sqrt() stays out of place, as the SR store below reads the un-rounded second moment.
    p_fp32 = p_data.float() * wd_factor
    denom = easq_fp32.sqrt().div_(bc2_sqrt).add_(eps)
    p_fp32.addcdiv_(ea_fp32, denom, value=-step_size)
    del denom

    write_unless_skipped(exp_avg_sq, stochastic_round_to_bf16(easq_fp32, seed=easq_seed), skip)
    write_unless_skipped(p_data, stochastic_round_to_bf16(p_fp32, seed=weight_seed), skip)
    # A DTensor's copy_ bumps only the local shard's counter, not the wrapper's cached_fake_quant reads.
    torch.autograd.graph.increment_version(p)


class AdamWBF16(DeviceStepSkipMixin, torch.optim.Optimizer):
    """bf16 params take the fused Triton step (eager with ``use_triton=False`` or off CUDA), many per launch on
    sm_100/103 and one elsewhere; fp32 params (``fp32_router`` / ``fp32_experts``) take plain AdamW."""

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        use_triton: bool = True,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta1: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta2: {betas[1]}")

        super().__init__(params, {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay})
        require_param_names(self.param_groups, type(self).__name__)
        self._use_triton = use_triton
        self._grad_scale: Tensor | None = None
        self._param_grad_scales: tuple[frozenset[int], float] | None = None
        self._scale_scalar_cache: dict[tuple[torch.device, float], Tensor] = {}
        self._param_meta_cache: dict[int, _StaticParamMeta] = {}
        self._launch_slot_buffers: dict[tuple[torch.device, int], _LaunchSlotBuffers] = {}

    def _dispatch_fused_chunk(
        self,
        slot_idx: int,
        updates: Sequence[_FusedUpdate],
        metas: Sequence[_StaticParamMeta],
        grad_scale: Tensor | None,
        skip: Tensor | None,
    ) -> None:
        device = updates[0].tensors[0].device
        table_size = _tensors_per_launch(device)
        if device.type != "cuda":
            _fused_adam_bf16_step(updates, grad_scale, skip)
            return
        slot_key = (device, slot_idx)
        buf = self._launch_slot_buffers.get(slot_key)
        if buf is None or buf.capacity < table_size:
            buf = _LaunchSlotBuffers(device, table_size)
            self._launch_slot_buffers[slot_key] = buf
        index_dev, hparams_dev, num_programs = buf.stage(updates, metas)
        _launch_fused(updates, index_dev, hparams_dev, num_programs, grad_scale, skip, table_size)
        buf.mark_launched()

    def defer_grad_scale(self, scale: Tensor) -> None:
        """Multiply every gradient by ``scale`` (a device fp32 scalar) once, inside the next :meth:`step`. Each is
        scaled exactly as ``grad.mul_(scale)`` would, product rounded to its dtype, so the step matches clip-then-step
        bit for bit and bf16 rounding absorbs the coefficient's last-bit run-to-run noise as the in-place clip does."""
        self._grad_scale = scale.detach().to(dtype=torch.float32).reshape(())

    def defer_param_grad_scale(self, param_ids: frozenset[int], scale: float) -> None:
        """Fold a per-subset scalar gradient multiplier (such as EP's ``1 / expert_divisor``) into the next
        :meth:`step` without touching the gradient buffers in place. Composes multiplicatively with
        :meth:`defer_grad_scale`."""
        self._param_grad_scales = (param_ids, float(scale))

    def zero_grad(self, set_to_none: bool = True) -> None:
        # Scales deferred for gradients that are being discarded must not reach the next step's.
        self._grad_scale = None
        self._param_grad_scales = None
        super().zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        grad_scale, self._grad_scale = self._grad_scale, None
        param_grad_scales, self._param_grad_scales = self._param_grad_scales, None
        extra_ids, extra_factor = param_grad_scales if param_grad_scales is not None else (None, 1.0)
        extra_scale_by_device: dict[torch.device, Tensor] = {}

        def _effective_scale(pid: int, device: torch.device) -> tuple[bool, Tensor | None]:
            if extra_ids is None or pid not in extra_ids:
                return False, grad_scale
            eff = extra_scale_by_device.get(device)
            if eff is None:
                if grad_scale is not None:
                    eff = grad_scale * extra_factor
                else:
                    cache_key = (device, extra_factor)
                    eff = self._scale_scalar_cache.get(cache_key)
                    if eff is None:
                        eff = torch.tensor(extra_factor, dtype=torch.float32, device=device)
                        self._scale_scalar_cache[cache_key] = eff
                extra_scale_by_device[device] = eff
            return True, eff

        skip = self._take_step_skip(self.param_groups)
        # A full launch goes out at once, so the GPU starts on it while the host builds the rest.
        pending: dict[tuple, tuple[list[_FusedUpdate], list[_StaticParamMeta], Tensor | None]] = {}
        eager_updates: list[tuple[dict, Tensor, str, dict, int, Tensor | None]] = []
        fused_params = []
        meta_cache = self._param_meta_cache
        step_mix_cache: dict[int, int] = {}
        divisor = _DIVISIBILITY.value
        slot_idx = 0
        for group in self.param_groups:
            group_hparams_cache: dict[int, tuple[float, ...]] = {}
            beta1, beta2 = group["betas"]
            one_minus_beta1, one_minus_beta2 = 1.0 - beta1, 1.0 - beta2
            for p, name in zip(group["params"], group["param_names"], strict=True):
                # A param with no grad counts too, so replicas whose grad presence differs agree on its seed's step.
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                step = state["step"] + 1
                state["step"] = step
                if p.grad is None:
                    continue

                pid = id(p)
                if p.dtype == torch.bfloat16 and self._use_triton and p.is_cuda:
                    fused_params.append(p)
                    p_local = to_local(p)
                    ea_local = to_local(state["exp_avg"])
                    easq_local = to_local(state["exp_avg_sq"])
                    meta = meta_cache.get(pid)
                    if meta is None or not meta.matches(name, p_local, ea_local, easq_local):
                        meta = _StaticParamMeta(name, p_local, ea_local, easq_local)
                        meta_cache[pid] = meta
                    if not meta.numel:
                        continue
                    grad_local = to_local(p.grad)
                    step_mix = step_mix_cache.get(step)
                    if step_mix is None:
                        step_mix = _splitmix64(_SR_KEY ^ step)
                        step_mix_cache[step] = step_mix
                    seed = _splitmix64(step_mix ^ meta.param_index) & _SR_SEED_MASK
                    hparams = group_hparams_cache.get(step)
                    if hparams is None:
                        hparams = (*_step_hparams(group, step), one_minus_beta1, one_minus_beta2)
                        group_hparams_cache[step] = hparams
                    sdiv = meta.static_div
                    divisible = (sdiv[0], sdiv[1], grad_local.data_ptr() % divisor == 0, sdiv[2], sdiv[3])
                    is_extra, eff_scale = _effective_scale(pid, p_local.device)
                    group_key = (
                        meta.p_key,
                        (grad_local.device, grad_local.dtype),
                        meta.ea_key,
                        meta.easq_key,
                        divisible,
                        is_extra,
                    )
                    update = _FusedUpdate(p, (p_local, grad_local, ea_local, easq_local), hparams, seed, divisible)
                    bucket = pending.get(group_key)
                    if bucket is None:
                        bucket = ([], [], eff_scale)
                        pending[group_key] = bucket
                    launch_updates, launch_metas, bucket_scale = bucket
                    launch_updates.append(update)
                    launch_metas.append(meta)
                    if len(launch_updates) == _tensors_per_launch(p_local.device):
                        self._dispatch_fused_chunk(slot_idx, launch_updates, launch_metas, bucket_scale, skip)
                        slot_idx += 1
                        launch_updates.clear()
                        launch_metas.clear()
                    continue
                _, eff_scale = _effective_scale(pid, p.device)
                eager_updates.append((group, p, name, state, step, eff_scale))

        # Flush every fused bf16 bucket before eager fp32 router/norm params so the CPU overhead of
        # eager per-tensor launches stays hidden behind the large fused bf16 HBM sweeps.
        for launch_updates, launch_metas, bucket_scale in pending.values():
            if launch_updates:
                self._dispatch_fused_chunk(slot_idx, launch_updates, launch_metas, bucket_scale, skip)
                slot_idx += 1
        if fused_params:
            torch.autograd.graph.increment_version(fused_params)

        # They carry the group's hyperparameters, so they live per group (and dtype).
        flagged_operands_by_group: dict[tuple[int, torch.dtype], tuple[Tensor, ...]] = {}
        for group, p, name, state, step, eff_scale in eager_updates:
            beta1, beta2, step_size, bc2_sqrt, eps, wd_factor = _step_hparams(group, step)
            if p.dtype == torch.bfloat16:
                _eager_adam_bf16_step(
                    p,
                    p.grad,
                    state["exp_avg"],
                    state["exp_avg_sq"],
                    step_size,
                    bc2_sqrt,
                    eps,
                    wd_factor,
                    beta1,
                    beta2,
                    sr_seed_pair(_SR_KEY, step, sr_param_index(name)),
                    eff_scale,
                    skip,
                )
                continue

            # _foreach_* cannot mix FSDP2 DTensor params with plain tensors. All four tensors share one sharding,
            # so the pointwise update on local shards writes through.
            p_data = to_local(p).detach()
            exp_avg = to_local(state["exp_avg"])
            exp_avg_sq = to_local(state["exp_avg_sq"])
            grad_fp32 = _scaled_grad(to_local(p.grad), eff_scale).float()
            ea_decay, easq_decay, p_decay, denom_eps = beta1, beta2, wd_factor, eps
            if skip is not None:
                fkey = (id(group), p_data.dtype)
                if fkey not in flagged_operands_by_group:
                    flagged_operands_by_group[fkey] = _flagged_fp32_operands(
                        skip, p_data.dtype, beta1, beta2, wd_factor, eps
                    )
                skipped_grad, ea_decay, easq_decay, p_decay, denom_eps = flagged_operands_by_group[fkey]
                # A select, as a non-finite gradient survives multiplication by zero.
                grad_fp32 = torch.where(skip, skipped_grad, grad_fp32)
            exp_avg.mul_(ea_decay).add_(grad_fp32, alpha=1.0 - beta1)
            exp_avg_sq.mul_(easq_decay).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)
            if group["weight_decay"] != 0.0:
                p_data.mul_(p_decay)
            denom = (exp_avg_sq.sqrt() / bc2_sqrt).add_(denom_eps)
            p_data.addcdiv_(exp_avg, denom, value=-step_size)
        return loss


def adamw_bf16_optimizer_from_args(model: torch.nn.Module, args: Any, decay_parameters: Sequence[str]):
    # Two groups even when one is empty, as the count defines the index space of a saved state dict.
    grouped = decay_groups(model.named_parameters(), decay_parameters, args.weight_decay, keep_empty=True)
    optimizer = AdamWBF16(
        grouped,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        eps=args.adam_epsilon,
        weight_decay=args.weight_decay,
    )
    if is_global_main_process():
        bf16_params = [p for g in grouped for p in g["params"] if p.dtype == torch.bfloat16]
        bf16_count = sum(p.numel() for p in bf16_params)
        fp32_count = sum(p.numel() for g in grouped for p in g["params"] if p.dtype == torch.float32)
        launch_device = next((p.device for p in bf16_params if p.is_cuda), None)
        bf16_step = (
            "eager step"
            if launch_device is None
            else f"fused Triton step, up to {_tensors_per_launch(launch_device)} per launch"
        )
        logger.info(
            f"✓ AdamWBF16 optimizer: {bf16_count / 1e6:.1f}M bf16 params (SR, {bf16_step}), "
            f"{fp32_count / 1e6:.1f}M fp32 params (standard)"
        )
    return optimizer
