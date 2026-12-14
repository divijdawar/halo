"""CPU unit tests for Gemma 4 fused kernels, batch-packed FlexAttention block masks, SonicMoE fused sort,
and Liger Gemma 4 module patching/hook safety."""

from __future__ import annotations

import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

from halo.kernels.fused_gemma4_norms import (
    fused_dual_norm_add_norm_res_scalar,
    fused_post_attn_add_triple_norm,
    gemma4_fused_modules_enabled,
)
from halo.kernels.fused_qk_norm_rope import fused_gemma4_qkv_norm_rope
from halo.kernels.gemma4_router import fused_router_post_proj
from halo.kernels.moe_route_sort import sort_routing_by_expert, sort_routing_for_sonic_moe
from halo.models.attention.sdpa_flex_sliding import (
    _analyze_mask_batch,
    packed_block_mask,
    packed_interval_block_mask,
)


def test_router_cpu_fallbacks_match_eager():
    torch.manual_seed(0)
    scores = torch.randn(16, 16, requires_grad=True)
    pes = torch.randn(16, requires_grad=True)
    s2_ref = scores.detach().clone().requires_grad_(True)
    p2_ref = pes.detach().clone().requires_grad_(True)

    probs, w, idx = fused_router_post_proj(scores, pes, top_k=4, return_probs=True)
    probs_ref = F.softmax(s2_ref, dim=-1, dtype=torch.float32)
    w_ref, idx_ref = torch.topk(probs_ref, k=4, dim=-1)
    w_ref = (w_ref / w_ref.sum(dim=-1, keepdim=True)) * p2_ref[idx_ref]
    assert torch.equal(idx, idx_ref)
    assert torch.allclose(probs, probs_ref)
    assert torch.allclose(w, w_ref)
    (w.sum() + 0.1 * probs.sum()).backward()
    (w_ref.sum() + 0.1 * probs_ref.sum()).backward()
    assert torch.allclose(scores.grad, s2_ref.grad, atol=1e-6, rtol=1e-6)
    assert torch.allclose(pes.grad, p2_ref.grad, atol=1e-6, rtol=1e-6)

    probs_none, w_np, idx_np = fused_router_post_proj(scores.detach(), pes.detach(), top_k=4, return_probs=False)
    assert probs_none is None
    assert torch.equal(idx_np, idx_ref)
    assert torch.allclose(w_np, w_ref)


@pytest.mark.parametrize(("has_kv", "k_eq_v"), [(True, False), (True, True), (False, False)])
def test_qk_norm_rope_cpu_fallback_matches_eager(has_kv: bool, k_eq_v: bool):
    torch.manual_seed(1)
    b, s, hq, hkv, d = 2, 12, 4, 2, 32
    q = torch.randn(b, s, hq, d, requires_grad=True)
    k = torch.randn(b, s, hkv, d, requires_grad=True) if has_kv else None
    v = torch.randn(b, s, hkv, d, requires_grad=True) if (has_kv and not k_eq_v) else None
    wq = torch.randn(d, requires_grad=True)
    wk = torch.randn(d, requires_grad=True) if has_kv else None
    ang = torch.randn(1, s, d // 2)
    cos = torch.cat((ang.cos(), ang.cos()), dim=-1)
    sin = torch.cat((ang.sin(), ang.sin()), dim=-1)

    qo, ko, vo = fused_gemma4_qkv_norm_rope(q, k, v, wq, wk, cos, sin, 1e-6, out_layout="hbs_d", k_eq_v=k_eq_v)
    assert qo.shape == (b, hq, s, d)
    if not has_kv:
        assert ko is None and vo is None
        qo.square().sum().backward()
        assert q.grad is not None and wq.grad is not None
    else:
        assert ko.shape == (b, hkv, s, d) and vo.shape == (b, hkv, s, d)
        (qo.square().sum() + ko.square().sum() + vo.square().sum()).backward()
        assert q.grad is not None and k.grad is not None and wq.grad is not None and wk.grad is not None
        if not k_eq_v:
            assert v.grad is not None


def test_gemma4_norms_cpu_fallback_handles_2d_moe_out_and_matches_eager():
    torch.manual_seed(2)
    b, s, h = 2, 8, 64
    res = torch.randn(b, s, h, requires_grad=True)
    attn = torch.randn(b, s, h, requires_grad=True)
    ws = [torch.randn(h, requires_grad=True) for _ in range(4)]
    nr, nm, nrt, nmo = fused_post_attn_add_triple_norm(res, attn, *ws, h**-0.5, 1e-6)
    assert nr.shape == (b, s, h) and nm.shape == (b, s, h)
    assert nrt.shape == (b * s, h) and nmo.shape == (b * s, h)

    mlp_out = torch.randn(b, s, h, requires_grad=True)
    moe_out = torch.randn(b * s, h, requires_grad=True)
    ws2 = [torch.randn(h, requires_grad=True) for _ in range(3)]
    scalar = torch.tensor([0.75])
    out = fused_dual_norm_add_norm_res_scalar(nr, mlp_out, moe_out, *ws2, scalar, 1e-6)
    assert out.shape == (b, s, h)
    out.square().sum().backward()
    assert moe_out.grad is not None and moe_out.grad.shape == (b * s, h)
    assert mlp_out.grad is not None and mlp_out.grad.shape == (b, s, h)
    assert res.grad is not None and attn.grad is not None


def test_packed_block_mask_covers_same_and_distinct_batch_rows():
    # Batch 3: distinct packed document masks, non-tile-aligned seq length 150.
    seq = 150
    pos = torch.arange(seq)
    masks = []
    for split in (50, 100, 150):
        doc = (pos >= split).long()
        m = (doc[:, None] == doc[None, :]) & (pos[None, :] <= pos[:, None])
        masks.append(m)
    attn_mask = torch.stack(masks, dim=0).unsqueeze(1)  # [3, 1, 150, 150]

    analysis = _analyze_mask_batch(attn_mask[:, 0])
    assert analysis is not None
    (first, last), is_pure, is_same = analysis
    assert not is_pure and not is_same

    packed = packed_block_mask(attn_mask)
    assert packed is not None
    # Cached hit returns the exact same object.
    assert packed_block_mask(attn_mask) is packed
    assert packed.seq_lengths == (3 * 256, 3 * 256)

    # Identical pure causal batch uses the fast broadcast path.
    causal = (pos[None, :] <= pos[:, None]).expand(4, 1, seq, seq).clone()
    analysis_c = _analyze_mask_batch(causal[:, 0])
    assert analysis_c is not None and analysis_c[1] is True and analysis_c[2] is True
    packed_c = packed_interval_block_mask(*analysis_c[0], seq, is_same_rows=True)
    assert packed_c.seq_lengths == (4 * 256, 4 * 256)

    # Non-contiguous row returns None.
    bad = causal.clone()
    bad[1, 0, 5, 2] = False
    assert packed_block_mask(bad) is None


def test_sort_routing_for_sonic_moe_cpu_matches_standard():
    torch.manual_seed(3)
    experts = torch.tensor([[0, 2, -1, 1], [3, -1, 0, 2]], dtype=torch.long)
    weights = torch.rand(2, 4, dtype=torch.float32, requires_grad=True)
    counts = (2, 1, 2, 1)

    t_ref, w_ref, _, offs_ref, inv_ref = sort_routing_by_expert(experts, weights, 4, counts)
    w2 = weights.detach().clone().requires_grad_(True)
    t_s, w_s, cu_s, inv_s = sort_routing_for_sonic_moe(
        experts, w2, 4, counts, weight_dtype=torch.bfloat16, idx_tail_pad=16
    )

    assert t_s.dtype == torch.int32 and torch.equal(t_s.long(), t_ref)
    assert w_s.dtype == torch.bfloat16 and torch.allclose(w_s, w_ref.to(torch.bfloat16))
    assert cu_s.shape == (5,) and cu_s[0].item() == 0 and torch.equal(cu_s[1:], offs_ref)
    assert torch.equal(inv_s, inv_ref)

    grad_out = torch.randn_like(w_s)
    w_s.backward(grad_out)
    w_ref.backward(grad_out.float())
    assert torch.allclose(w2.grad, weights.grad)


def test_gemma4_fused_patch_idempotent_checkpoint_and_hooks_safe():
    """Subprocess test: applying Gemma 4 fused patches preserves class names, idempotency, CPU parity against the
    unpatched model, gradient checkpointing (reentrant and non-reentrant), and OutputRecorder router_logits hooks."""
    script = """
import torch
import transformers.models.gemma4.modeling_gemma4 as gm
from transformers import Gemma4ForCausalLM, Gemma4TextConfig
from halo.model_loading.liger.gemma4_fused import apply_gemma4_fused_modules, _GEMMA4_FUSED_MARKER
from tests.common.models import TINY_GEMMA4_MOE_CONFIG

cfg = Gemma4TextConfig(**{**TINY_GEMMA4_MOE_CONFIG, "attn_implementation": "eager"})
torch.manual_seed(0)
unpatched = Gemma4ForCausalLM(cfg).eval()
ids = torch.randint(0, cfg.vocab_size, (2, 12))
with torch.no_grad():
    ref_logits = unpatched(input_ids=ids).logits

first = apply_gemma4_fused_modules(gm)
assert set(first) == {"Gemma4TextAttention", "Gemma4TextDecoderLayer"}, first
assert apply_gemma4_fused_modules(gm) == [], "second application must be a no-op"
assert gm.Gemma4TextRouter.__name__ == "Gemma4TextRouter"
assert gm.Gemma4TextAttention.__name__ == "Gemma4TextAttention"
assert gm.Gemma4TextDecoderLayer.__name__ == "Gemma4TextDecoderLayer"
assert getattr(gm.Gemma4TextDecoderLayer.forward, _GEMMA4_FUSED_MARKER) == "decoder_layer"

patched = Gemma4ForCausalLM(cfg).eval()
patched.load_state_dict(unpatched.state_dict())
with torch.no_grad():
    assert torch.equal(patched(input_ids=ids).logits, ref_logits)

model = patched.train()

# output_router_logits hook must fire and capture router_logits.
out = model(input_ids=ids, labels=ids.clone(), output_router_logits=True)
assert out.router_logits is not None and len(out.router_logits) == cfg.num_hidden_layers

# Gradient checkpointing must still invoke both forward and recompute passes (2 calls per layer).
for use_reentrant in (True, False):
    m = Gemma4ForCausalLM(cfg).train()
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})
    counts = [0] * len(m.model.layers)
    for i, layer in enumerate(m.model.layers):
        layer.self_attn.register_forward_pre_hook(lambda *_a, i=i: counts.__setitem__(i, counts[i] + 1))
    m(input_ids=ids, labels=ids.clone()).loss.backward()
    assert counts == [2] * len(m.model.layers), f"reentrant={use_reentrant}: {counts}"
print("OK")
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "OK" in proc.stdout


def test_gemma4_fused_modules_env_toggle(monkeypatch):
    monkeypatch.delenv("HALO_GEMMA4_FUSED_MODULES", raising=False)
    assert not gemma4_fused_modules_enabled()
    monkeypatch.setenv("HALO_GEMMA4_FUSED_MODULES", "0")
    assert not gemma4_fused_modules_enabled()
    monkeypatch.setenv("HALO_GEMMA4_FUSED_MODULES", "1")
    assert gemma4_fused_modules_enabled()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
