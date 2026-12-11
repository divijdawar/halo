#!/usr/bin/env python
"""Liger's fused loss trains the head transform each family declares on its ``HeadTransformSpec``, or refuses it.
The kernel is Triton-only, so torch computes the same contraction here."""

import types

import pytest
import torch
from transformers import (
    Cohere2Config,
    Cohere2ForCausalLM,
    Gemma4Config,
    Gemma4ForCausalLM,
    Gemma4ForConditionalGeneration,
    Gemma4TextConfig,
    NemotronHConfig,
    NemotronHForCausalLM,
)
from transformers.loss.loss_utils import ForCausalLMLoss
from transformers.models.cohere2_moe import Cohere2MoeConfig, Cohere2MoeForCausalLM
from transformers.models.glm4_moe_lite import Glm4MoeLiteConfig, Glm4MoeLiteForCausalLM

from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.dispatch import LIGER_APPLIED_CONFIG_ATTR
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model
from halo.model_loading.parallel import whole_model
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from halo.models.head_transform import HeadTransform
from tests.common.models import (
    TINY_ALTERNATING_SLIDING_CONFIG,
    TINY_COHERE2_MOE_CONFIG,
    TINY_GEMMA4_MOE_CONFIG,
    TINY_GEMMA4_VISION_CONFIG,
    TINY_GLM4_MOE_LITE_CONFIG,
    TINY_NEMOTRON_H_CONFIG,
)

# Four times the class default (0.0625), so a stale default would train a different loss.
LOGIT_SCALE = 0.25
FAMILIES = {
    "cohere2": (Cohere2Config, Cohere2ForCausalLM, TINY_ALTERNATING_SLIDING_CONFIG),
    "cohere2_moe": (Cohere2MoeConfig, Cohere2MoeForCausalLM, TINY_COHERE2_MOE_CONFIG),
    "glm4_moe_lite": (Glm4MoeLiteConfig, Glm4MoeLiteForCausalLM, TINY_GLM4_MOE_LITE_CONFIG),
    "nemotron_h": (NemotronHConfig, NemotronHForCausalLM, TINY_NEMOTRON_H_CONFIG),
}


def _torch_fused_loss(hidden_states, lm_head_weight, labels, hidden_size, shift_labels=None, **kwargs):
    """``LigerForCausalLMLoss``'s contraction on any device."""
    logits = hidden_states.reshape(-1, hidden_size) @ lm_head_weight.T
    logits = logits.view(*hidden_states.shape[:-1], -1)
    return ForCausalLMLoss(logits, labels, vocab_size=logits.shape[-1], shift_labels=shift_labels, **kwargs)


def _torch_liger_flce(
    hidden,
    weight,
    targets,
    bias=None,
    *,
    ignore_index=-100,
    reduction="sum",
    softcap=None,
    accum_dtype=None,
    return_predicted_tokens=False,
):
    """``liger_fused_linear_cross_entropy``'s softcapped contraction on CPU."""
    logits = torch.nn.functional.linear(hidden, weight, bias).float()
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    loss = torch.nn.functional.cross_entropy(logits, targets, ignore_index=ignore_index, reduction=reduction)
    if not return_predicted_tokens:
        return loss
    predicted = logits.argmax(dim=-1)
    predicted = torch.where(targets == ignore_index, torch.full_like(predicted, -1), predicted)
    return types.SimpleNamespace(loss=loss, predicted_tokens=predicted)


def _tiny_fused_model(family: str, monkeypatch, **overrides):
    config_cls, model_cls, tiny = FAMILIES[family]
    torch.manual_seed(0)
    model = model_cls(config_cls(**{**tiny, **overrides})).train()
    spec = next(spec for spec in LIGER_FAMILY_SPECS if family in spec.model_types)
    apply_fused_modules_to_model(model, spec, {"fused_linear_cross_entropy": True})
    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", _torch_fused_loss)
    monkeypatch.setattr(cross_entropy, "liger_fused_linear_cross_entropy", _torch_liger_flce)
    return model


def _batch(model) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    input_ids = torch.randint(0, model.config.vocab_size, (2, 12), generator=generator)
    labels = input_ids.clone()
    labels[:, :3] = -100
    return input_ids, labels


@pytest.mark.parametrize("family", ["cohere2", "cohere2_moe"])
def test_fused_loss_trains_the_configured_logit_scale(family, monkeypatch):
    model = _tiny_fused_model(family, monkeypatch, logit_scale=LOGIT_SCALE)
    config_cls = FAMILIES[family][0]
    assert model.config.logit_scale == model.logit_scale == LOGIT_SCALE != config_cls().logit_scale
    input_ids, labels = _batch(model)
    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids, labels=labels)
        fused = model(input_ids=input_ids, labels=labels)
        unfused = model(input_ids=input_ids, labels=labels, skip_logits=False)
    assert fused.logits is None, "the forward did not take the fused path"
    torch.testing.assert_close(fused.loss, native.loss)
    torch.testing.assert_close(unfused.logits, native.logits)
    torch.testing.assert_close(unfused.loss, native.loss)


@pytest.mark.parametrize("wrapper", [False, True], ids=["text", "wrapper"])
def test_fused_loss_trains_gemma4_softcapped_head(wrapper, monkeypatch):
    """Softcapped heads (both ``Gemma4ForCausalLM`` and ``Gemma4ForConditionalGeneration``) route through Liger's
    softcapped FLCE kernel with matching loss, ``num_items_in_batch`` normalization, and token accuracy."""
    # Small enough to saturate tanh on random weights, proving the softcap is actually applied.
    softcap = 0.05
    text_cfg = {**TINY_GEMMA4_MOE_CONFIG, "final_logit_softcapping": softcap, "attn_implementation": "eager"}
    torch.manual_seed(0)
    if wrapper:
        config = Gemma4Config(text_config=text_cfg, vision_config=dict(TINY_GEMMA4_VISION_CONFIG), audio_config=None)
        model = Gemma4ForConditionalGeneration(config).train()
    else:
        model = Gemma4ForCausalLM(Gemma4TextConfig(**text_cfg)).train()
    spec = next(spec for spec in LIGER_FAMILY_SPECS if "gemma4" in spec.model_types)
    apply_fused_modules_to_model(model, spec, {"fused_linear_cross_entropy": True})
    monkeypatch.setattr(cross_entropy, "liger_fused_linear_cross_entropy", _torch_liger_flce)

    generator = torch.Generator().manual_seed(1)
    vocab = model.config.get_text_config().vocab_size
    input_ids = torch.randint(0, vocab, (2, 12), generator=generator)
    labels = input_ids.clone()
    labels[:, :3] = -100
    num_items = (labels[:, 1:] != -100).sum() * 2

    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids, labels=labels)
        native_scaled = type(model).forward(model, input_ids=input_ids, labels=labels, num_items_in_batch=num_items)
        fused = model(input_ids=input_ids, labels=labels, return_token_accuracy=True)
        fused_scaled = model(input_ids=input_ids, labels=labels, num_items_in_batch=num_items)
        unfused = model(input_ids=input_ids, labels=labels, skip_logits=False)
    assert fused.logits is None, "the forward did not take the fused path"
    torch.testing.assert_close(fused.loss, native.loss)
    torch.testing.assert_close(fused_scaled.loss, native_scaled.loss)
    torch.testing.assert_close(unfused.logits, native.logits)
    torch.testing.assert_close(unfused.loss, native.loss)

    shift_preds = native.logits[:, :-1].argmax(dim=-1)
    shift_labels = labels[:, 1:]
    mask = shift_labels != -100
    expected_acc = ((shift_preds == shift_labels) & mask).sum() / mask.sum()
    torch.testing.assert_close(fused.token_accuracy, expected_acc)


def test_softcapped_fused_loss_refuses_dft_token_scaling(monkeypatch):
    model = _tiny_fused_model("glm4_moe_lite", monkeypatch, final_logit_softcapping=30.0)
    input_ids, labels = _batch(model)
    with pytest.raises(ValueError, match="use_token_scaling"):
        model(input_ids=input_ids, labels=labels, use_token_scaling=True)


def test_fused_loss_refuses_a_wrapped_lm_head(monkeypatch):
    """A PEFT tuner wrapping ``lm_head`` overrides ``forward``; contracting with ``.weight`` alone would drop it."""
    model = _tiny_fused_model("glm4_moe_lite", monkeypatch)

    class _WrappedLinear(torch.nn.Linear):
        def forward(self, x):
            return super().forward(x)

    wrapped = _WrappedLinear(model.lm_head.in_features, model.lm_head.out_features, bias=False)
    model.lm_head = wrapped
    input_ids, labels = _batch(model)
    with pytest.raises(ValueError, match="fused_linear_cross_entropy: false"):
        model(input_ids=input_ids, labels=labels)


def test_fused_loss_refuses_a_vocabulary_cut(monkeypatch):
    model = _tiny_fused_model("glm4_moe_lite", monkeypatch)
    truncating = types.SimpleNamespace(transform=lambda config: HeadTransform(vocab_size=config.vocab_size // 2))
    monkeypatch.setattr(cross_entropy, "resolve_head_transform_spec", lambda model_class: truncating)
    input_ids, labels = _batch(model)
    with pytest.raises(ValueError, match="fused_linear_cross_entropy: false"):
        model(input_ids=input_ids, labels=labels)


@pytest.mark.parametrize("packed", [False, True], ids=["plain", "packed"])
def test_nemotrons_fused_loss_is_its_heads_loss(monkeypatch, packed):
    """Its forward hands every kwarg to the loss too, and the packed row's marker must stop at the backbone."""
    apply_nemotron_h_patches()
    model = _tiny_fused_model("nemotron_h", monkeypatch)
    input_ids, labels = _batch(model)
    kwargs = {"use_cache": False}
    if packed:
        kwargs["seq_idx"] = torch.tensor([[0] * 5 + [1] * 7] * 2, dtype=torch.int32)
    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids, labels=labels, **kwargs)
        fused = model(input_ids=input_ids, labels=labels, **kwargs)
    assert fused.logits is None, "the forward did not take the fused path"
    torch.testing.assert_close(fused.loss, native.loss)


def test_nemotrons_unfused_logits_stay_in_the_dtype_its_head_returns(monkeypatch):
    """Its head casts them to fp32, where a log-softmax runs on TRL's fp32 branch; the bf16 branch rounds log-probs."""
    model = _tiny_fused_model("nemotron_h", monkeypatch).to(torch.bfloat16).eval()
    input_ids, _ = _batch(model)
    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids)
        unfused = model(input_ids=input_ids)
        model.forward = types.MethodType(cross_entropy.build_lce_forward(), model)
        uncast = model(input_ids=input_ids)
    assert native.logits.dtype == unfused.logits.dtype == torch.float32
    assert torch.equal(unfused.logits, native.logits)
    assert uncast.logits.dtype == torch.bfloat16, "the cast is not what keeps them in fp32"


def test_fused_ce_row_rebalancer_scopes_and_restores_on_exception():
    sentinel_outer = object()
    sentinel_inner = object()
    assert cross_entropy._current_fused_ce_row_rebalancer() is None
    with cross_entropy.fused_ce_row_rebalancer(sentinel_outer):
        assert cross_entropy._current_fused_ce_row_rebalancer() is sentinel_outer
        with pytest.raises(RuntimeError, match="boom"):
            with cross_entropy.fused_ce_row_rebalancer(sentinel_inner):
                assert cross_entropy._current_fused_ce_row_rebalancer() is sentinel_inner
                raise RuntimeError("boom")
        assert cross_entropy._current_fused_ce_row_rebalancer() is sentinel_outer
    assert cross_entropy._current_fused_ce_row_rebalancer() is None


def test_softcapped_cuda_dispatches_to_chunked_linear_ce(monkeypatch):
    """On CUDA, softcapped FLCE routes directly to ``chunked_linear_cross_entropy`` with ``num_items_in_batch``,
    ``softcap``, ``compact_ignored=True``, and the scoped ``row_rebalancer``."""
    softcap = 30.0
    text_cfg = {**TINY_GEMMA4_MOE_CONFIG, "final_logit_softcapping": softcap, "attn_implementation": "eager"}
    torch.manual_seed(0)
    model = Gemma4ForCausalLM(Gemma4TextConfig(**text_cfg)).train()
    spec = next(spec for spec in LIGER_FAMILY_SPECS if "gemma4" in spec.model_types)
    apply_fused_modules_to_model(model, spec, {"fused_linear_cross_entropy": True})

    captured: dict = {}

    def _fake_chunked_ce(hidden, weight, targets, **kwargs):
        captured["hidden"] = hidden
        captured["weight"] = weight
        captured["targets"] = targets
        captured.update(kwargs)
        logits = torch.nn.functional.linear(hidden, weight).float()
        logits = torch.tanh(logits / kwargs["softcap"]) * kwargs["softcap"]
        loss_sum = torch.nn.functional.cross_entropy(
            logits, targets, ignore_index=kwargs["ignore_index"], reduction="sum"
        )
        denom = kwargs["num_items_in_batch"]
        if denom is None:
            denom = (targets != kwargs["ignore_index"]).sum().clamp(min=1).float()
        loss = loss_sum / denom
        pred = None
        if kwargs["return_predicted_tokens"]:
            pred = logits.argmax(dim=-1)
            pred = torch.where(targets == kwargs["ignore_index"], torch.full_like(pred, -1), pred)
        return loss, pred

    monkeypatch.setattr(cross_entropy, "_use_chunked_softcap_kernel", lambda _: True)
    monkeypatch.setattr(cross_entropy, "chunked_linear_cross_entropy", _fake_chunked_ce)

    generator = torch.Generator().manual_seed(1)
    input_ids = torch.randint(0, text_cfg["vocab_size"], (2, 12), generator=generator)
    labels = input_ids.clone()
    labels[:, :3] = -100
    num_items = (labels[:, 1:] != -100).sum() * 2
    fake_rebalancer = object()

    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids, labels=labels, num_items_in_batch=num_items)
        with cross_entropy.fused_ce_row_rebalancer(fake_rebalancer):
            fused = model(
                input_ids=input_ids,
                labels=labels,
                num_items_in_batch=num_items,
                return_token_accuracy=True,
            )

    assert fused.logits is None
    assert captured["weight"] is model.lm_head.weight
    assert captured["softcap"] == softcap
    assert captured["num_items_in_batch"] is num_items
    assert captured["compact_ignored"] is True
    assert captured["row_rebalancer"] is fake_rebalancer
    assert captured["return_predicted_tokens"] is True
    torch.testing.assert_close(fused.loss, native.loss)


def test_warm_chunked_linear_ce_kernels_guards(monkeypatch):
    """``_warm_chunked_linear_ce_kernels`` warms softcapped FLCE models and skips unfused or non-softcapped ones."""
    calls: list[tuple] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(whole_model, "current_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(
        whole_model,
        "warm_chunked_linear_ce_kernels",
        lambda vocab, hidden, **kwargs: calls.append((vocab, hidden, kwargs)),
    )

    text_cfg = {**TINY_GEMMA4_MOE_CONFIG, "final_logit_softcapping": 30.0, "attn_implementation": "eager"}
    model = Gemma4ForCausalLM(Gemma4TextConfig(**text_cfg))

    # Without the Liger FLCE stamp, warmup must be a no-op.
    whole_model._warm_chunked_linear_ce_kernels(model, dtype=torch.bfloat16)
    assert calls == []

    # With FLCE stamped, Gemma 4 warms with its exact vocab/hidden/softcap.
    setattr(model.config, LIGER_APPLIED_CONFIG_ATTR, {"fused_linear_cross_entropy": True})
    whole_model._warm_chunked_linear_ce_kernels(model, dtype=torch.bfloat16)
    assert len(calls) == 1
    vocab, hidden, kwargs = calls[0]
    assert (vocab, hidden) == tuple(model.lm_head.weight.shape)
    assert kwargs["softcap"] == 30.0
    assert kwargs["dtype"] == torch.bfloat16

    # Non-softcapped models skip chunked_linear_ce warmup.
    non_softcap = Glm4MoeLiteForCausalLM(Glm4MoeLiteConfig(**TINY_GLM4_MOE_LITE_CONFIG))
    setattr(non_softcap.config, LIGER_APPLIED_CONFIG_ATTR, {"fused_linear_cross_entropy": True})
    whole_model._warm_chunked_linear_ce_kernels(non_softcap, dtype=torch.bfloat16)
    assert len(calls) == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
