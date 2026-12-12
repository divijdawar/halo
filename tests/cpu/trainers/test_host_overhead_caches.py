#!/usr/bin/env python3
"""Unit tests for step-time host-overhead caches and guards:
- ``DistributedTrainerMixin._top_level_model`` memoization and invalidation
- ``_classify_deferred_params`` / ``_resolve_fsdp_norm_group`` caching inside ``_param_id_caches``
- ``_skip_redundant_train_walk`` safety across first step, eval transitions, and ``train(False)``
- FSDP2 text-only multimodal grad-presence agreement skip + runtime media-input guard
- ``AdamWBF16`` ``_LaunchSlotBuffers`` parity with ``_launch_tables`` under moving grads and varying chunk sizes
"""

from __future__ import annotations

from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from halo.distributed import fsdp
from halo.optimizers.adamw_bf16 import (
    _ROW_FIRST_PROGRAM,
    _ROW_GRAD,
    _ROW_NUMEL,
    _ROW_SEED,
    _fused_update,
    _launch_tables,
    _LaunchSlotBuffers,
    _StaticParamMeta,
)
from halo.trainers import distributed_trainer as dt_mod
from halo.trainers.distributed_trainer import DistributedTrainerMixin


def test_top_level_model_memoizes_per_model_object_and_tracks_replacement():
    calls = 0

    def fake_unwrap(model):
        nonlocal calls
        calls += 1
        return model

    host = SimpleNamespace(model=nn.Linear(4, 4), _top_level_model_of=(None, None))
    host._top_level_model = MethodType(DistributedTrainerMixin._top_level_model, host)

    with patch.object(dt_mod, "unwrap_framework_wrappers", fake_unwrap):
        first = host._top_level_model()
        second = host._top_level_model()
        assert first is host.model and second is host.model
        assert calls == 1

        host.model = nn.Linear(4, 4)
        third = host._top_level_model()
        assert third is host.model
        assert calls == 2


def test_classify_deferred_params_caches_and_clears_with_param_id_caches():
    walk_count = 0
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))

    class _CountingModel:
        def named_parameters(self):
            nonlocal walk_count
            walk_count += 1
            return model.named_parameters()

    ep_cfg = SimpleNamespace(is_deferred_dp=False, ep_group_size=2)
    host = SimpleNamespace(
        _param_id_caches={},
        _get_sharded_expert_param_ids=lambda: {id(model[0].weight)},
        _get_ep_param_ids=lambda: {id(model[0].weight), id(model[0].bias)},
        _top_level_model=lambda: _CountingModel(),
    )
    host._classify_deferred_params = MethodType(DistributedTrainerMixin._classify_deferred_params, host)

    first = host._classify_deferred_params(ep_cfg)
    second = host._classify_deferred_params(ep_cfg)
    assert first is second
    assert walk_count == 1
    assert [id(p) for p in first[0]] == [id(model[0].weight)]

    host._param_id_caches.clear()
    third = host._classify_deferred_params(ep_cfg)
    assert third is not first
    assert walk_count == 2


def test_resolve_fsdp_norm_group_caches_and_clears_with_param_id_caches():
    walk_count = 0
    stage_group = object()
    model = nn.Linear(4, 4)

    class _CountingModel:
        def parameters(self):
            nonlocal walk_count
            walk_count += 1
            return model.parameters()

    host = SimpleNamespace(
        _param_id_caches={},
        _pp_stage_group=stage_group,
        _get_sharded_expert_param_ids=lambda: set(),
        _top_level_model=lambda: _CountingModel(),
    )
    host._resolve_fsdp_norm_group = MethodType(DistributedTrainerMixin._resolve_fsdp_norm_group, host)

    assert host._resolve_fsdp_norm_group() is stage_group
    assert host._resolve_fsdp_norm_group() is stage_group
    assert walk_count == 1

    host._param_id_caches.clear()
    assert host._resolve_fsdp_norm_group() is stage_group
    assert walk_count == 2


def test_skip_redundant_train_walk_runs_once_then_skips_until_eval_or_reset():
    train_calls: list[bool] = []

    class _TrackingModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.child = nn.Linear(4, 4)

        def train(self, mode: bool = True):
            train_calls.append(mode)
            return super().train(mode)

    model = _TrackingModel()
    host = SimpleNamespace(_train_mode_verified_model=None)
    host._skip_redundant_train_walk = MethodType(DistributedTrainerMixin._skip_redundant_train_walk, host)

    # First step must run full train(True)
    with host._skip_redundant_train_walk(model):
        model.train()
    assert train_calls == [True]
    assert host._train_mode_verified_model is model

    # Second step skips redundant train(True) walk
    with host._skip_redundant_train_walk(model):
        model.train()
    assert train_calls == [True]
    assert "train" not in model.__dict__

    # Calling train(False) inside the guarded block still executes and invalidates verification
    with host._skip_redundant_train_walk(model):
        model.eval()
    assert train_calls == [True, False]
    assert not model.training
    assert host._train_mode_verified_model is None

    # Next step runs full train(True) again
    with host._skip_redundant_train_walk(model):
        model.train()
    assert train_calls == [True, False, True]
    assert model.training and model.child.training


@pytest.mark.parametrize(
    ("columns", "expected_skip"),
    [
        (["input_ids", "attention_mask", "labels"], True),
        (["input_ids", "labels", "seq_lengths"], True),
        (["input_ids", "labels", "row"], True),
        (["input_ids", "pixel_values", "labels"], False),
        (["messages"], False),
        (["input_ids", "images"], False),
        ([], False),
        (None, False),
    ],
)
def test_configure_fsdp_grad_presence_agreement_only_skips_allowlisted_text_schemas(columns, expected_skip):
    group = SimpleNamespace(_halo_skip_grad_presence_agreement=False)
    model = SimpleNamespace(config=SimpleNamespace(vision_config=object()))
    host = SimpleNamespace(
        model=model,
        train_dataset=SimpleNamespace(column_names=columns) if columns is not None else None,
        _fsdp_skip_grad_agreement=False,
        _top_level_model=lambda: model,
    )
    host._configure_fsdp_grad_presence_agreement = MethodType(
        DistributedTrainerMixin._configure_fsdp_grad_presence_agreement, host
    )
    with (
        patch.object(dt_mod, "config_declares_multimodality", return_value=True),
        patch.object(dt_mod, "rank_consensus", lambda ok: SimpleNamespace(all_ok=ok)),
        patch.object(fsdp, "fsdp2_param_groups", return_value=[group]),
    ):
        host._configure_fsdp_grad_presence_agreement()

    assert host._fsdp_skip_grad_agreement is expected_skip
    assert group._halo_skip_grad_presence_agreement is expected_skip


def test_training_step_refuses_unexpected_media_inputs_when_agreement_skipped():
    host = SimpleNamespace(_fsdp_skip_grad_agreement=True)
    host.training_step = MethodType(DistributedTrainerMixin.training_step, host)
    with pytest.raises(RuntimeError, match="media inputs"):
        host.training_step(nn.Linear(2, 2), {"input_ids": torch.zeros(1, 2), "pixel_values": torch.zeros(1, 3, 4, 4)})


def test_launch_slot_buffers_match_launch_tables_across_moving_grads_and_chunk_sizes():
    params = [nn.Parameter(torch.randn(n, dtype=torch.bfloat16)) for n in (32, 64, 17, 128)]
    names = [f"layer.{i}.weight" for i in range(len(params))]
    states = {p: {"step": 0, "exp_avg": torch.zeros_like(p), "exp_avg_sq": torch.zeros_like(p)} for p in params}
    group = {"lr": 1e-3, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.01}
    slot = _LaunchSlotBuffers(torch.device("cpu"), capacity=8)

    for step, subset in [(1, [0, 1, 2, 3]), (2, [0, 1, 2, 3]), (3, [0, 2]), (4, [0, 1, 2, 3])]:
        group["lr"] = 1e-3 / step
        # Allocate fresh grads while old ones live so every grad data_ptr changes
        new_grads = [torch.randn_like(params[i]) for i in subset]
        updates, metas = [], []
        for idx, g in zip(subset, new_grads, strict=True):
            p = params[idx]
            p.grad = g
            states[p]["step"] = step + (1 if idx == 2 and step == 4 else 0)
            updates.append(_fused_update(p, names[idx], states[p], group))
            metas.append(_StaticParamMeta(names[idx], p, states[p]["exp_avg"], states[p]["exp_avg_sq"]))

        ref_index, ref_hparams, ref_progs = _launch_tables(updates)
        got_index, got_hparams, got_progs = slot.stage(updates, metas)
        assert got_progs == ref_progs
        assert got_index.is_contiguous() and got_hparams.is_contiguous()
        assert torch.equal(got_index, ref_index), f"step {step} index mismatch"
        assert torch.equal(got_hparams, ref_hparams), f"step {step} hparams mismatch"
        assert got_index[_ROW_FIRST_PROGRAM.value].tolist() == ref_index[_ROW_FIRST_PROGRAM.value].tolist()
        assert got_index[_ROW_NUMEL.value].tolist() == ref_index[_ROW_NUMEL.value].tolist()
        assert got_index[_ROW_SEED.value].tolist() == ref_index[_ROW_SEED.value].tolist()
        assert got_index[_ROW_GRAD.value].tolist() == ref_index[_ROW_GRAD.value].tolist()

    # Non-contiguous grad on a cached static_sig must still raise ValueError
    p0 = params[0]
    bad_grad = torch.zeros(64, dtype=torch.bfloat16)[::2]
    p0.grad = bad_grad
    updates[0] = _fused_update(p0, names[0], states[p0], group)
    with pytest.raises(ValueError, match="contiguous, element-aligned local shards"):
        slot.stage(updates, metas)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
