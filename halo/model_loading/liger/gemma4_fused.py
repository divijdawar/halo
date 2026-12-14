"""Fused forward patches for Gemma 4 ``Gemma4TextAttention`` and ``Gemma4TextDecoderLayer``, plus load-time warm-up.

Installed via :func:`halo.models.gradient_checkpointing.patch_layer_forward` so class identities, gradient
checkpointing, hooks, and PEFT/LoRA stay intact. Opt-in via ``HALO_GEMMA4_FUSED_MODULES=1`` (default off); falls back
to stock forwards whenever disabled or when hooks apply."""

from __future__ import annotations

import functools
from types import ModuleType

import torch
import torch.nn as nn
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.hardware import current_device, is_blackwell_gpu
from halo.kernels.fused_gemma4_norms import (
    fused_dual_norm_add_norm_res_scalar,
    fused_post_attn_add_triple_norm,
    gemma4_fused_modules_enabled,
    warm_gemma4_norm_kernels,
)
from halo.kernels.fused_qk_norm_rope import (
    fused_gemma4_qkv_norm_rope,
    warm_gemma4_qk_norm_rope_kernels,
)
from halo.kernels.gemma4_router import (
    fused_router_post_proj,
    warm_gemma4_router_kernels,
)
from halo.models.attention.sdpa_flex_sliding import (
    FLEX_TILE,
    SDPA_FLEX_SLIDING,
    flex_sliding_fa4_enabled,
    is_pure_causal_mask,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.unwrapping import base_transformers_model

_GEMMA4_FUSED_MARKER = "_halo_gemma4_fused_forward"
_HOOK_ATTRS = (
    "_forward_hooks",
    "_forward_pre_hooks",
    "_backward_hooks",
    "_backward_pre_hooks",
    "_full_backward_hooks",
)
_FA4_SLIDING_HEAD_DIM = 256


def _has_module_hooks(module: nn.Module) -> bool:
    return any(bool(getattr(module, attr, None)) for attr in _HOOK_ATTRS)


def _has_global_hooks() -> bool:
    mod = torch.nn.modules.module
    return bool(
        mod._global_forward_hooks
        or mod._global_forward_pre_hooks
        or mod._global_backward_hooks
        or mod._global_backward_pre_hooks
    )


def _norm_eps(module: nn.Module) -> float:
    eps = getattr(module, "variance_epsilon", None)
    if eps is None:
        eps = getattr(module, "eps", None)
    if eps is None:
        raise AttributeError(f"{type(module).__name__} exposes neither `variance_epsilon` nor `eps`")
    return float(eps)


def _preferred_qkv_layout(
    attn: nn.Module,
    batch: int,
    seq_len: int,
    attention_mask: torch.Tensor | None,
    cache,
) -> str:
    """Pick the physical backing layout for ``[B, H, S, D]`` Q/K/V so the attention backend consumes it zero-copy."""
    if cache is not None or getattr(attn.config, "_attn_implementation", None) != SDPA_FLEX_SLIDING:
        return "bhsd"
    if not getattr(attn, "is_sliding", False) or seq_len <= FLEX_TILE:
        return "bhsd"
    window = getattr(attn, "sliding_window", None)
    if (
        window is not None
        and seq_len <= window
        and attention_mask is not None
        and attention_mask.ndim == 4
        and attention_mask.shape == (batch, 1, seq_len, seq_len)
        and is_pure_causal_mask(attention_mask)
    ):
        if attn.head_dim == _FA4_SLIDING_HEAD_DIM and flex_sliding_fa4_enabled() and is_blackwell_gpu():
            return "bshd"
        return "bhsd"
    return "hbs_d" if batch > 1 else "bhsd"


def _build_fused_attention_forward(upstream, eager_attention_forward):
    @functools.wraps(upstream)
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        shared_kv_states=None,
        cache=None,
        **kwargs,
    ):
        if (
            not hidden_states.is_cuda
            or hidden_states.ndim != 3
            or not gemma4_fused_modules_enabled()
            or "past_key_values" in kwargs
            or _has_global_hooks()
            or _has_module_hooks(self.q_norm)
            or not getattr(self.q_norm, "with_scale", True)
        ):
            if cache is not None:
                kwargs["cache"] = cache
            return upstream(self, hidden_states, position_embeddings, attention_mask, shared_kv_states, **kwargs)

        cos, sin = position_embeddings
        if cos.ndim != 3 or cos.shape != sin.shape or cos.shape[-1] != self.head_dim:
            return upstream(
                self,
                hidden_states,
                position_embeddings,
                attention_mask,
                shared_kv_states,
                cache=cache,
                **kwargs,
            )

        eps = _norm_eps(self.q_norm)
        if not self.is_kv_shared_layer and (
            _has_module_hooks(self.k_norm)
            or _has_module_hooks(self.v_norm)
            or not getattr(self.k_norm, "with_scale", True)
            or getattr(self.v_norm, "with_scale", False)
            or _norm_eps(self.k_norm) != eps
            or _norm_eps(self.v_norm) != eps
        ):
            return upstream(
                self,
                hidden_states,
                position_embeddings,
                attention_mask,
                shared_kv_states,
                cache=cache,
                **kwargs,
            )

        batch, seq_len, _ = hidden_states.shape
        input_shape = (batch, seq_len)
        hidden_shape = (batch, seq_len, -1, self.head_dim)
        out_layout = _preferred_qkv_layout(self, batch, seq_len, attention_mask, cache)

        q_raw = self.q_proj(hidden_states).view(hidden_shape)
        if self.is_kv_shared_layer:
            query_states, _, _ = fused_gemma4_qkv_norm_rope(
                q_raw,
                None,
                None,
                self.q_norm.weight,
                None,
                cos,
                sin,
                eps,
                out_layout=out_layout,
                k_eq_v=False,
            )
            key_states, value_states = shared_kv_states[self.layer_type]
        else:
            k_raw = self.k_proj(hidden_states).view(hidden_shape)
            k_eq_v = self.v_proj is None
            v_raw = None if k_eq_v else self.v_proj(hidden_states).view(hidden_shape)
            query_states, key_states, value_states = fused_gemma4_qkv_norm_rope(
                q_raw,
                k_raw,
                v_raw,
                self.q_norm.weight,
                self.k_norm.weight,
                cos,
                sin,
                eps,
                out_layout=out_layout,
                k_eq_v=k_eq_v,
            )
            if cache is not None:
                key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

        if self.store_full_length_kv:
            shared_kv_states[self.layer_type] = key_states, value_states

        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=self.attention_dropout if self.training else 0.0,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

    setattr(forward, _GEMMA4_FUSED_MARKER, "attention")
    return forward


def _can_fuse_decoder_layer(layer: nn.Module) -> float | None:
    """Return the shared norm epsilon when ``layer`` satisfies every fusion invariant, else ``None``."""
    if not getattr(layer, "enable_moe_block", False) or getattr(layer, "hidden_size_per_layer_input", 0):
        return None
    layer_scalar = getattr(layer, "layer_scalar", None)
    if layer_scalar is None or layer_scalar.requires_grad or layer_scalar.numel() != 1:
        return None
    weighted_norms = (
        layer.post_attention_layernorm,
        layer.pre_feedforward_layernorm,
        layer.pre_feedforward_layernorm_2,
        layer.post_feedforward_layernorm_1,
        layer.post_feedforward_layernorm_2,
        layer.post_feedforward_layernorm,
    )
    router = layer.router
    if any(_has_module_hooks(m) for m in (*weighted_norms, router, router.norm)):
        return None
    if not all(getattr(m, "with_scale", True) for m in weighted_norms):
        return None
    if getattr(router.norm, "with_scale", False):
        return None
    eps = _norm_eps(weighted_norms[0])
    if any(_norm_eps(m) != eps for m in (*weighted_norms[1:], router.norm)):
        return None
    return eps


def _build_fused_decoder_layer_forward(upstream):
    @functools.wraps(upstream)
    def forward(
        self,
        hidden_states: torch.Tensor,
        per_layer_input: torch.Tensor | None = None,
        shared_kv_states=None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        **kwargs,
    ) -> torch.Tensor:
        eps = (
            _can_fuse_decoder_layer(self)
            if (
                hidden_states.is_cuda
                and gemma4_fused_modules_enabled()
                and "past_key_values" not in kwargs
                and not _has_global_hooks()
            )
            else None
        )
        if eps is None:
            if cache is not None:
                kwargs["cache"] = cache
            return upstream(
                self,
                hidden_states,
                per_layer_input=per_layer_input,
                shared_kv_states=shared_kv_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                **kwargs,
            )

        residual = hidden_states
        normed_in = self.input_layernorm(hidden_states)
        attn_out, _ = self.self_attn(
            hidden_states=normed_in,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            shared_kv_states=shared_kv_states,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )
        new_residual, norm_mlp, norm_router_flat, norm_moe_flat = fused_post_attn_add_triple_norm(
            residual,
            attn_out,
            self.post_attention_layernorm.weight,
            self.pre_feedforward_layernorm.weight,
            self.router.scale,
            self.pre_feedforward_layernorm_2.weight,
            self.router.scalar_root_size,
            eps,
        )
        mlp_out = self.mlp(norm_mlp)
        expert_scores = self.router.proj(norm_router_flat)
        _, top_k_weights, top_k_index = fused_router_post_proj(
            expert_scores,
            self.router.per_expert_scale,
            self.router.config.top_k_experts,
            return_probs=False,
        )
        moe_out = self.experts(norm_moe_flat, top_k_index, top_k_weights)
        return fused_dual_norm_add_norm_res_scalar(
            new_residual,
            mlp_out,
            moe_out,
            self.post_feedforward_layernorm_1.weight,
            self.post_feedforward_layernorm_2.weight,
            self.post_feedforward_layernorm.weight,
            self.layer_scalar,
            eps,
        )

    setattr(forward, _GEMMA4_FUSED_MARKER, "decoder_layer")
    return forward


def apply_gemma4_fused_modules(module: ModuleType) -> list[str]:
    """Install Gemma 4's fused attention and decoder-layer forwards on ``modeling_gemma4`` (idempotent)."""
    patched: list[str] = []

    attn_cls = getattr(module, "Gemma4TextAttention", None)
    eager_fn = getattr(module, "eager_attention_forward", None)
    if (
        isinstance(attn_cls, type)
        and eager_fn is not None
        and not getattr(attn_cls.forward, _GEMMA4_FUSED_MARKER, None)
    ):
        patch_layer_forward(attn_cls, _build_fused_attention_forward(attn_cls.forward, eager_fn))
        patched.append("Gemma4TextAttention")

    layer_cls = getattr(module, "Gemma4TextDecoderLayer", None)
    if isinstance(layer_cls, type) and not getattr(layer_cls.forward, _GEMMA4_FUSED_MARKER, None):
        patch_layer_forward(layer_cls, _build_fused_decoder_layer_forward(layer_cls.forward))
        patched.append("Gemma4TextDecoderLayer")

    return patched


def warm_gemma4_fused_kernels(model: nn.Module, *, dtype: torch.dtype) -> None:
    """Precompile Gemma 4 fused router post-projection, QK-Norm+RoPE, and decoder-layer norm kernels before step-1
    collectives."""
    if not torch.cuda.is_available():
        return
    base = base_transformers_model(model)
    attn_sigs: set[tuple[int, int, int, bool, bool]] = set()
    router_sigs: set[tuple[int, int]] = set()
    norm_hiddens: set[int] = set()

    for module in base.modules():
        name = type(module).__name__
        if name == "Gemma4TextAttention" and getattr(type(module).forward, _GEMMA4_FUSED_MARKER, None):
            hq = int(module.config.num_attention_heads)
            hkv = hq // int(module.num_key_value_groups)
            has_kv = not bool(getattr(module, "is_kv_shared_layer", False))
            k_eq_v = has_kv and getattr(module, "v_proj", None) is None
            attn_sigs.add((hq, hkv, int(module.head_dim), has_kv, k_eq_v))
        elif (
            name == "Gemma4TextDecoderLayer"
            and getattr(type(module).forward, _GEMMA4_FUSED_MARKER, None)
            and getattr(module, "enable_moe_block", False)
            and not getattr(module, "hidden_size_per_layer_input", 0)
        ):
            norm_hiddens.add(int(module.hidden_size))
            router = module.router
            router_sigs.add((int(router.config.num_experts), int(router.config.top_k_experts)))

    if not (attn_sigs or router_sigs or norm_hiddens):
        return
    device = current_device()
    if attn_sigs:
        warm_gemma4_qk_norm_rope_kernels(attn_sigs, dtype=dtype, device=device)
    for num_experts, top_k in sorted(router_sigs):
        warm_gemma4_router_kernels(num_experts, top_k, dtype=dtype, device=device)
    for hidden_size in sorted(norm_hiddens):
        warm_gemma4_norm_kernels(hidden_size, dtype=dtype, device=device)
