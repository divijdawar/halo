#!/usr/bin/env python
"""Standalone Gemma 4 26B-A4B SFT head + loss benchmark: baseline vs Halo softcapped FLCE.

Simulates the exact head, loss, SFT metric recording, and backward pass of an actual
``gemma4-26b-a4b-sft-ep2`` step (``scripts/benchmarks/reference/configs/gemma4-26b-a4b-sft-ep2.yaml``):
- Hidden size 2816, vocab size 262,144, ``final_logit_softcapping = 30.0``, BF16 autocast.
- Completion-only labels (``train_on_completions_only: true``, ``ignore_index = -100``).
- Cross-device token normalization (``average_tokens_across_devices: true`` -> ``num_items_in_batch``).
- Real Halo code paths on both sides:
  - ``baseline``: ``lm_head(hidden)`` -> ``30 * tanh(logits / 30)`` -> ``ForCausalLMLoss`` with Halo's
    scoped ``LigerCrossEntropyLoss`` patch + ``SFTTrainer``'s ``_record_loss_metrics`` (which computes
    ``argmax`` and ``entropy_from_logits`` whenever ``outputs.logits`` is materialized).
  - ``flce``: Halo's ``build_lce_forward()`` -> ``_fused_softcap_causal_lm_loss()`` ->
    ``fused_head_ce_sum()`` (``liger_fused_linear_cross_entropy(..., softcap=30.0)``) returning
    ``logits=None`` and ``token_accuracy``, followed by ``_record_loss_metrics``.

Usage (inside the Halo Blackwell container on 1 GPU):
    python extra/bench_gemma4_flce.py
    python extra/bench_gemma4_flce.py --points 4096x1,4096x2,8192x1,16384x1,32768x1
    python extra/bench_gemma4_flce.py --no-sft-metrics --points 4096x1,8192x1
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MethodType, SimpleNamespace

import torch
import torch.nn as nn
from torch.profiler import ProfilerActivity, profile, record_function
from transformers.loss.loss_utils import ForCausalLMLoss
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.liger.cross_entropy import build_lce_forward, patch_loss_utils_cross_entropy
from halo.trainers.metrics.world_metrics import WorldMetrics
from halo.trainers.sft import _record_loss_metrics

# Gemma 4 26B-A4B head geometry (google/gemma-4-26B-A4B-it).
GEMMA4_HIDDEN = 2816
GEMMA4_VOCAB = 262144
GEMMA4_SOFTCAP = 30.0
GEMMA4_EP_DP_WORLD = 2  # EP=2 on 2 GPUs -> dp_world_size=2 for num_items_in_batch scaling.

DEFAULT_POINTS = ("1024x1", "2048x1", "4096x1", "4096x2", "8192x1", "16384x1", "32768x1")
_DTYPE_MAP = {"bf16": torch.bfloat16, "fp16": torch.float16}
_L2_FLUSH_BYTES = 128 * 1024 * 1024
_GIB = 1024**3


def _emit(line: str = "") -> None:
    sys.stdout.write(f"{line}\n")
    sys.stdout.flush()


class _StubBackbone(nn.Module):
    """Returns the pre-built final-layer hidden states as a backbone output, simulating the decoder tail."""

    def __init__(self) -> None:
        super().__init__()
        self._hidden: torch.Tensor | None = None

    def set_hidden(self, hidden: torch.Tensor) -> None:
        self._hidden = hidden

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        use_cache=None,
        **kwargs,
    ) -> BaseModelOutputWithPast:
        assert self._hidden is not None, "call set_hidden() before forward()"
        return BaseModelOutputWithPast(
            last_hidden_state=self._hidden,
            past_key_values=None,
            hidden_states=None,
            attentions=None,
        )


class _SimulatedGemma4HeadModel(nn.Module):
    """Minimal Gemma 4 wrapper exposing ``config``, ``model``, ``lm_head``, and ``loss_function`` so both the
    unfused baseline forward and Halo's ``build_lce_forward()`` execute their exact production paths."""

    def __init__(self, hidden_size: int, vocab_size: int, softcap: float, dtype: torch.dtype, device: torch.device):
        super().__init__()
        text_cfg = SimpleNamespace(
            model_type="gemma4_text",
            hidden_size=hidden_size,
            vocab_size=vocab_size,
            final_logit_softcapping=softcap,
            output_router_logits=False,
        )
        self.config = SimpleNamespace(
            model_type="gemma4",
            text_config=text_cfg,
            vocab_size=vocab_size,
            output_router_logits=False,
            get_text_config=lambda: text_cfg,
        )
        self.model = _StubBackbone()
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False, device=device, dtype=dtype)
        # Match realistic pretrained scale (~1/sqrt(H)) so raw logits span the softcap transition smoothly.
        with torch.no_grad():
            self.lm_head.weight.normal_(mean=0.0, std=hidden_size**-0.5)
        self.loss_function = ForCausalLMLoss

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        """Exact baseline ``Gemma4ForConditionalGeneration.forward`` head path (unfused logits + softcap + CE)."""
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])
        softcap = self.config.get_text_config().final_logit_softcapping
        if softcap is not None:
            logits = logits / softcap
            logits = torch.tanh(logits)
            logits = logits * softcap
        loss = None
        if labels is not None:
            # Strip TRL Liger-only kwargs that ForCausalLMLoss does not accept.
            loss_kwargs = {
                k: v
                for k, v in kwargs.items()
                if k not in ("skip_logits", "return_token_accuracy", "use_token_scaling")
            }
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=logits.shape[-1], **loss_kwargs)
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


@dataclass(frozen=True)
class Point:
    seq: int
    batch: int

    @property
    def label(self) -> str:
        return f"{self.seq}x{self.batch}"

    @property
    def tokens(self) -> int:
        return self.seq * self.batch


@dataclass(frozen=True)
class ParityReport:
    point: str
    baseline_loss: float
    flce_loss: float
    loss_abs_diff: float
    baseline_acc: float
    flce_acc: float
    acc_abs_diff: float
    dhidden_cos: float
    dhidden_norm_ratio: float
    dhidden_max_abs: float
    dweight_cos: float
    dweight_norm_ratio: float
    dweight_max_abs: float
    passed: bool


@dataclass(frozen=True)
class TimingResult:
    point: str
    variant: str
    status: str
    fwd_ms: float | None = None
    metrics_ms: float | None = None
    bwd_ms: float | None = None
    total_cuda_ms: float | None = None
    total_wall_ms: float | None = None
    p90_cuda_ms: float | None = None
    peak_alloc_gib: float | None = None
    peak_reserved_gib: float | None = None
    delta_alloc_gib: float | None = None
    error: str | None = None


def _parse_points(spec: str) -> list[Point]:
    points: list[Point] = []
    for raw in spec.split(","):
        item = raw.strip().lower()
        if not item:
            continue
        seq_s, sep, batch_s = item.partition("x")
        if not sep:
            raise ValueError(f"Invalid point {raw!r}; expected '<seq>x<batch>' (e.g. '4096x1').")
        points.append(Point(seq=int(seq_s), batch=int(batch_s)))
    if not points:
        raise ValueError("No benchmark points provided.")
    return points


def _build_sft_batch(
    point: Point,
    hidden_size: int,
    vocab_size: int,
    supervised_fraction: float,
    dp_world: int,
    dtype: torch.dtype,
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Synthetic SFT microbatch matching ``train_on_completions_only: true`` and ``average_tokens_across_devices``."""
    gen = torch.Generator(device=device).manual_seed(seed)
    # Typical post-RMSNorm Gemma 4 hidden state magnitude (~1.0-2.0 rms).
    hidden = torch.randn((point.batch, point.seq, hidden_size), generator=gen, device=device, dtype=dtype) * 1.5
    input_ids = torch.randint(0, vocab_size, (point.batch, point.seq), generator=gen, device=device, dtype=torch.long)
    labels = input_ids.clone()
    prompt_len = max(1, int(point.seq * (1.0 - supervised_fraction)))
    labels[:, :prompt_len] = LABEL_IGNORE_INDEX
    local_supervised = (labels[:, 1:] != LABEL_IGNORE_INDEX).sum()
    # Mirrors Trainer.get_batch_samples() all-reduced num_items_in_batch across dp_world ranks.
    num_items_in_batch = local_supervised * dp_world
    return hidden, input_ids, labels, num_items_in_batch


def _cos_and_ratio(candidate: torch.Tensor, reference: torch.Tensor) -> tuple[float, float, float]:
    c = candidate.float().reshape(-1)
    r = reference.float().reshape(-1)
    cos = float(torch.nn.functional.cosine_similarity(c.unsqueeze(0), r.unsqueeze(0)).item())
    r_norm = float(r.norm().item())
    c_norm = float(c.norm().item())
    ratio = c_norm / r_norm if r_norm > 0 else float("nan")
    max_abs = float((c - r).abs().max().item())
    return cos, ratio, max_abs


def _run_parity_check(
    baseline_model: _SimulatedGemma4HeadModel,
    flce_model: _SimulatedGemma4HeadModel,
    point: Point,
    *,
    supervised_fraction: float,
    dp_world: int,
    dtype: torch.dtype,
    device: torch.device,
    seed: int,
) -> ParityReport:
    """Compare baseline vs softcapped FLCE loss, token_accuracy, d_hidden, and d_lm_head_weight."""
    hidden_base, input_ids, labels, num_items = _build_sft_batch(
        point,
        baseline_model.lm_head.in_features,
        baseline_model.lm_head.out_features,
        supervised_fraction,
        dp_world,
        dtype,
        device,
        seed,
    )

    # 1. Baseline
    baseline_model.zero_grad(set_to_none=True)
    h_ref = hidden_base.detach().clone().requires_grad_(True)
    baseline_model.model.set_hidden(h_ref)
    with torch.amp.autocast("cuda", dtype=dtype):
        out_ref = baseline_model(
            input_ids=input_ids,
            labels=labels,
            num_items_in_batch=num_items,
            use_cache=False,
        )
    out_ref.loss.backward()
    with torch.no_grad():
        shift_logits = out_ref.logits[:, :-1]
        shift_labels = labels[:, 1:]
        mask = shift_labels != LABEL_IGNORE_INDEX
        ref_acc = float(
            (((shift_logits.argmax(dim=-1) == shift_labels) & mask).sum() / mask.sum().clamp(min=1)).item()
        )
    ref_loss = float(out_ref.loss.item())
    ref_dh = h_ref.grad.detach().clone()
    ref_dw = baseline_model.lm_head.weight.grad.detach().clone()
    del out_ref, shift_logits
    torch.cuda.empty_cache()

    # 2. Softcapped FLCE (using Halo's build_lce_forward)
    flce_model.zero_grad(set_to_none=True)
    h_flce = hidden_base.detach().clone().requires_grad_(True)
    flce_model.model.set_hidden(h_flce)
    with torch.amp.autocast("cuda", dtype=dtype):
        out_flce = flce_model(
            input_ids=input_ids,
            labels=labels,
            num_items_in_batch=num_items,
            use_cache=False,
            skip_logits=True,
            return_token_accuracy=True,
            use_token_scaling=False,
        )
    assert out_flce.logits is None, "FLCE forward materialized logits instead of taking the fused path"
    assert out_flce.token_accuracy is not None, "FLCE forward returned token_accuracy=None"
    out_flce.loss.backward()
    flce_loss = float(out_flce.loss.item())
    flce_acc = float(out_flce.token_accuracy.item())
    dh_cos, dh_ratio, dh_max = _cos_and_ratio(h_flce.grad, ref_dh)
    dw_cos, dw_ratio, dw_max = _cos_and_ratio(flce_model.lm_head.weight.grad, ref_dw)
    del out_flce, ref_dh, ref_dw, h_ref, h_flce
    baseline_model.zero_grad(set_to_none=True)
    flce_model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()

    loss_diff = abs(flce_loss - ref_loss)
    acc_diff = abs(flce_acc - ref_acc)
    passed = loss_diff < 5e-3 and acc_diff < 5e-3 and dh_cos > 0.999 and dw_cos > 0.999
    return ParityReport(
        point=point.label,
        baseline_loss=ref_loss,
        flce_loss=flce_loss,
        loss_abs_diff=loss_diff,
        baseline_acc=ref_acc,
        flce_acc=flce_acc,
        acc_abs_diff=acc_diff,
        dhidden_cos=dh_cos,
        dhidden_norm_ratio=dh_ratio,
        dhidden_max_abs=dh_max,
        dweight_cos=dw_cos,
        dweight_norm_ratio=dw_ratio,
        dweight_max_abs=dw_max,
        passed=passed,
    )


def _benchmark_variant(
    model: _SimulatedGemma4HeadModel,
    variant: str,
    point: Point,
    *,
    supervised_fraction: float,
    dp_world: int,
    include_sft_metrics: bool,
    warmup: int,
    iters: int,
    dtype: torch.dtype,
    device: torch.device,
    seed: int,
    l2_flush_buf: torch.Tensor,
) -> TimingResult:
    """Measure forward, SFT metric recording, backward, wall-clock time, and peak GPU memory."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    hidden_base, input_ids, labels, num_items = _build_sft_batch(
        point,
        model.lm_head.in_features,
        model.lm_head.out_features,
        supervised_fraction,
        dp_world,
        dtype,
        device,
        seed,
    )
    inputs_dict = {"input_ids": input_ids, "labels": labels}
    is_flce = variant == "flce"

    def _one_step(record_events: bool):
        model.zero_grad(set_to_none=True)
        h = hidden_base.detach().clone().requires_grad_(True)
        model.model.set_hidden(h)
        metrics = WorldMetrics()

        if record_events:
            e_start = torch.cuda.Event(enable_timing=True)
            e_fwd = torch.cuda.Event(enable_timing=True)
            e_met = torch.cuda.Event(enable_timing=True)
            e_bwd = torch.cuda.Event(enable_timing=True)
            e_start.record()

        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=dtype):
            if is_flce:
                outputs = model(
                    input_ids=input_ids,
                    labels=labels,
                    num_items_in_batch=num_items,
                    use_cache=False,
                    skip_logits=True,
                    return_token_accuracy=True,
                    use_token_scaling=False,
                )
            else:
                outputs = model(
                    input_ids=input_ids,
                    labels=labels,
                    num_items_in_batch=num_items,
                    use_cache=False,
                )
        if record_events:
            e_fwd.record()

        if include_sft_metrics:
            _record_loss_metrics(metrics, outputs, inputs_dict, labels, cp_shard=None, training=True)
        if record_events:
            e_met.record()

        outputs.loss.backward()
        if record_events:
            e_bwd.record()

        # Drop references before next iteration so peak memory reflects a single SFT microstep.
        del outputs, h, metrics
        if not record_events:
            return None
        torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return (
            e_start.elapsed_time(e_fwd),
            e_fwd.elapsed_time(e_met),
            e_met.elapsed_time(e_bwd),
            e_start.elapsed_time(e_bwd),
            wall_ms,
        )

    try:
        for _ in range(warmup):
            _one_step(record_events=False)
        torch.cuda.synchronize()

        base_alloc = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)

        fwd_times: list[float] = []
        met_times: list[float] = []
        bwd_times: list[float] = []
        tot_times: list[float] = []
        wall_times: list[float] = []

        for _ in range(iters):
            l2_flush_buf.zero_()
            torch.cuda.synchronize()
            f_ms, m_ms, b_ms, t_ms, w_ms = _one_step(record_events=True)
            fwd_times.append(f_ms)
            met_times.append(m_ms)
            bwd_times.append(b_ms)
            tot_times.append(t_ms)
            wall_times.append(w_ms)

        peak_alloc = torch.cuda.max_memory_allocated(device)
        peak_reserved = torch.cuda.max_memory_reserved(device)
        sorted_tot = sorted(tot_times)
        p90_idx = min(len(sorted_tot) - 1, int(0.9 * len(sorted_tot)))

        result = TimingResult(
            point=point.label,
            variant=variant,
            status="ok",
            fwd_ms=statistics.median(fwd_times),
            metrics_ms=statistics.median(met_times),
            bwd_ms=statistics.median(bwd_times),
            total_cuda_ms=statistics.median(tot_times),
            total_wall_ms=statistics.median(wall_times),
            p90_cuda_ms=sorted_tot[p90_idx],
            peak_alloc_gib=peak_alloc / _GIB,
            peak_reserved_gib=peak_reserved / _GIB,
            delta_alloc_gib=(peak_alloc - base_alloc) / _GIB,
        )
    except torch.cuda.OutOfMemoryError as exc:
        model.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        result = TimingResult(
            point=point.label,
            variant=variant,
            status="oom",
            error=str(exc).splitlines()[0][:160],
        )
    finally:
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()

    return result


def _collect_trace(
    model: _SimulatedGemma4HeadModel,
    variant: str,
    point: Point,
    *,
    trace_dir: Path,
    supervised_fraction: float,
    dp_world: int,
    include_sft_metrics: bool,
    dtype: torch.dtype,
    device: torch.device,
    seed: int,
) -> Path | None:
    """Capture a 1-step PyTorch CPU+CUDA Chrome trace and print top CUDA kernels."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    trace_dir.mkdir(parents=True, exist_ok=True)

    hidden_base, input_ids, labels, num_items = _build_sft_batch(
        point,
        model.lm_head.in_features,
        model.lm_head.out_features,
        supervised_fraction,
        dp_world,
        dtype,
        device,
        seed,
    )
    inputs_dict = {"input_ids": input_ids, "labels": labels}
    is_flce = variant == "flce"

    def _step() -> None:
        model.zero_grad(set_to_none=True)
        h = hidden_base.detach().clone().requires_grad_(True)
        model.model.set_hidden(h)
        metrics = WorldMetrics()
        with record_function(f"{variant}_forward"), torch.amp.autocast("cuda", dtype=dtype):
            if is_flce:
                outputs = model(
                    input_ids=input_ids,
                    labels=labels,
                    num_items_in_batch=num_items,
                    use_cache=False,
                    skip_logits=True,
                    return_token_accuracy=True,
                    use_token_scaling=False,
                )
            else:
                outputs = model(
                    input_ids=input_ids,
                    labels=labels,
                    num_items_in_batch=num_items,
                    use_cache=False,
                )
        if include_sft_metrics:
            with record_function(f"{variant}_sft_metrics"):
                _record_loss_metrics(metrics, outputs, inputs_dict, labels, cp_shard=None, training=True)
        with record_function(f"{variant}_backward"):
            outputs.loss.backward()
        del outputs, h, metrics

    try:
        # Warm up 2 steps before capturing a clean steady-state trace.
        for _ in range(2):
            _step()
        torch.cuda.synchronize()

        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            record_shapes=True,
            profile_memory=True,
            with_stack=False,
        ) as prof:
            _step()
            torch.cuda.synchronize()

        out_path = trace_dir / f"gemma4_{variant}_{point.label}.json.gz"
        prof.export_chrome_trace(str(out_path))
        _emit(f"\n=== Profiler Top CUDA Kernels: {variant} @ {point.label} ===")
        _emit(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=20))
        _emit(f"Saved trace: {out_path}")
        return out_path
    except torch.cuda.OutOfMemoryError as exc:
        _emit(f"\n  trace {variant} @ {point.label}: OOM ({str(exc).splitlines()[0][:120]})")
        return None
    finally:
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()


def _print_summary(points: list[Point], results: dict[tuple[str, str], TimingResult]) -> None:
    _emit("")
    _emit("=== Gemma 4 26B-A4B SFT Head + Loss Comparison (baseline vs softcapped FLCE) ===")
    header = (
        f"{'Point':<10} | {'Base ms':>9} {'(fwd/met/bwd)':>17} | "
        f"{'FLCE ms':>9} {'(fwd/met/bwd)':>17} | {'Speedup':>8} | "
        f"{'Base ΔGiB':>9} | {'FLCE ΔGiB':>9} | {'Saved GiB':>9}"
    )
    _emit(header)
    _emit("-" * len(header))
    for pt in points:
        base = results[(pt.label, "baseline")]
        flce = results[(pt.label, "flce")]
        if base.status == "ok":
            base_str = f"{base.total_cuda_ms:9.2f} ({base.fwd_ms:5.1f}/{base.metrics_ms:4.1f}/{base.bwd_ms:5.1f})"
            base_mem = f"{base.delta_alloc_gib:9.2f}"
        else:
            base_str = f"{'OOM':>9} {'(--/--/--)':>17}"
            base_mem = f"{'OOM':>9}"
        if flce.status == "ok":
            flce_str = f"{flce.total_cuda_ms:9.2f} ({flce.fwd_ms:5.1f}/{flce.metrics_ms:4.1f}/{flce.bwd_ms:5.1f})"
            flce_mem = f"{flce.delta_alloc_gib:9.2f}"
        else:
            flce_str = f"{'OOM':>9} {'(--/--/--)':>17}"
            flce_mem = f"{'OOM':>9}"
        if base.status == "ok" and flce.status == "ok":
            speedup = f"{base.total_cuda_ms / flce.total_cuda_ms:7.2f}x"
            saved = f"{base.delta_alloc_gib - flce.delta_alloc_gib:+9.2f}"
        elif base.status == "oom" and flce.status == "ok":
            speedup = f"{'UNLOCKED':>8}"
            saved = f"{'OOM->FIT':>9}"
        else:
            speedup = f"{'N/A':>8}"
            saved = f"{'N/A':>9}"
        _emit(f"{pt.label:<10} | {base_str} | {flce_str} | {speedup} | {base_mem} | {flce_mem} | {saved}")

    _emit("")
    _emit("Wall-clock vs CUDA time (captures host sync overhead such as LigerCrossEntropyLoss):")
    for pt in points:
        base = results[(pt.label, "baseline")]
        flce = results[(pt.label, "flce")]
        b_wall = f"{base.total_wall_ms:.2f} ms (CUDA {base.total_cuda_ms:.2f})" if base.status == "ok" else "OOM"
        f_wall = f"{flce.total_wall_ms:.2f} ms (CUDA {flce.total_cuda_ms:.2f})" if flce.status == "ok" else "OOM"
        _emit(f"  {pt.label:<8}: baseline={b_wall} | flce={f_wall}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--points", default=",".join(DEFAULT_POINTS), help="Comma-separated <seq>x<batch> points.")
    parser.add_argument("--parity-point", default="2048x1", help="Point used for strict numerical parity check.")
    parser.add_argument("--hidden-size", type=int, default=GEMMA4_HIDDEN)
    parser.add_argument("--vocab-size", type=int, default=GEMMA4_VOCAB)
    parser.add_argument("--softcap", type=float, default=GEMMA4_SOFTCAP)
    parser.add_argument("--supervised-fraction", type=float, default=0.5, help="Fraction of non-ignored SFT tokens.")
    parser.add_argument(
        "--dp-world", type=int, default=GEMMA4_EP_DP_WORLD, help="DP world size for num_items_in_batch."
    )
    parser.add_argument("--dtype", choices=tuple(_DTYPE_MAP), default="bf16")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-sft-metrics",
        action="store_true",
        help="Skip SFTTrainer._record_loss_metrics (measure pure head + loss + backward only).",
    )
    parser.add_argument("--skip-parity", action="store_true", help="Skip the numerical parity check.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to save JSON results.")
    parser.add_argument("--trace-dir", type=Path, default=None, help="Directory to export Chrome traces (.json.gz).")
    parser.add_argument(
        "--trace-points",
        default="4096x1,16384x1",
        help="Comma-separated <seq>x<batch> points to profile when --trace-dir is set.",
    )
    parser.add_argument(
        "--trace-variants",
        default="flce,baseline",
        help="Comma-separated variants to trace (subset of: flce,baseline).",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("extra/bench_gemma4_flce.py requires a CUDA GPU.")

    device = torch.device("cuda")
    dtype = _DTYPE_MAP[args.dtype]
    points = _parse_points(args.points)
    include_sft_metrics = not args.no_sft_metrics

    # Apply Halo's scoped Liger CE patch exactly as baseline Gemma 4 SFT runs do (cross_entropy: true).
    patch_loss_utils_cross_entropy()

    gpu_name = torch.cuda.get_device_name(device)
    total_mem_gib = torch.cuda.get_device_properties(device).total_memory / _GIB
    _emit(f"GPU: {gpu_name} ({total_mem_gib:.1f} GiB) | dtype={args.dtype} | sft_metrics={include_sft_metrics}")
    _emit(
        f"Gemma 4 head: H={args.hidden_size}, V={args.vocab_size}, softcap={args.softcap}, "
        f"supervised_frac={args.supervised_fraction:.2f}, dp_world={args.dp_world}"
    )

    torch.manual_seed(args.seed)
    baseline_model = _SimulatedGemma4HeadModel(args.hidden_size, args.vocab_size, args.softcap, dtype, device).train()
    flce_model = _SimulatedGemma4HeadModel(args.hidden_size, args.vocab_size, args.softcap, dtype, device).train()
    # Share the exact same lm_head weight tensor between both wrappers to avoid holding two 1.48 GB copies.
    flce_model.lm_head.weight = baseline_model.lm_head.weight
    flce_model.forward = MethodType(build_lce_forward(), flce_model)

    parity: ParityReport | None = None
    if not args.skip_parity:
        parity_pt = _parse_points(args.parity_point)[0]
        _emit(f"\n--- Numerical Parity ({parity_pt.label}) ---")
        parity = _run_parity_check(
            baseline_model,
            flce_model,
            parity_pt,
            supervised_fraction=args.supervised_fraction,
            dp_world=args.dp_world,
            dtype=dtype,
            device=device,
            seed=args.seed,
        )
        _emit(
            f"  loss: base={parity.baseline_loss:.6f} flce={parity.flce_loss:.6f} (Δ={parity.loss_abs_diff:.2e}) | "
            f"acc: base={parity.baseline_acc:.6f} flce={parity.flce_acc:.6f} (Δ={parity.acc_abs_diff:.2e})"
        )
        _emit(
            f"  d_hidden: cos={parity.dhidden_cos:.6f} ratio={parity.dhidden_norm_ratio:.5f} max={parity.dhidden_max_abs:.2e} | "
            f"d_weight: cos={parity.dweight_cos:.6f} ratio={parity.dweight_norm_ratio:.5f} max={parity.dweight_max_abs:.2e}"
        )
        if not parity.passed:
            raise AssertionError(f"Parity check failed: {parity}")
        _emit("  PASS: parity within tolerance")

    l2_flush_buf = torch.empty(_L2_FLUSH_BYTES // 4, dtype=torch.int32, device=device)
    results: dict[tuple[str, str], TimingResult] = {}

    for pt in points:
        _emit(f"\n--- Point {pt.label} ({pt.tokens} tokens) ---")
        for variant, mdl in (("baseline", baseline_model), ("flce", flce_model)):
            res = _benchmark_variant(
                mdl,
                variant,
                pt,
                supervised_fraction=args.supervised_fraction,
                dp_world=args.dp_world,
                include_sft_metrics=include_sft_metrics,
                warmup=args.warmup,
                iters=args.iters,
                dtype=dtype,
                device=device,
                seed=args.seed,
                l2_flush_buf=l2_flush_buf,
            )
            results[(pt.label, variant)] = res
            if res.status == "ok":
                _emit(
                    f"  {variant:<8}: total={res.total_cuda_ms:7.2f} ms (wall {res.total_wall_ms:7.2f} ms, "
                    f"fwd={res.fwd_ms:6.2f}, met={res.metrics_ms:5.2f}, bwd={res.bwd_ms:6.2f}) | "
                    f"peak={res.peak_alloc_gib:6.2f} GiB (Δ={res.delta_alloc_gib:6.2f} GiB)"
                )
            else:
                _emit(f"  {variant:<8}: OOM ({res.error})")

    _print_summary(points, results)

    trace_paths: list[str] = []
    if args.trace_dir is not None:
        trace_points = _parse_points(args.trace_points)
        trace_variants = [v.strip().lower() for v in args.trace_variants.split(",") if v.strip()]
        variant_models = {"baseline": baseline_model, "flce": flce_model}
        for pt in trace_points:
            for variant in trace_variants:
                if variant not in variant_models:
                    raise ValueError(f"Unknown trace variant {variant!r}; expected 'baseline' or 'flce'.")
                path = _collect_trace(
                    variant_models[variant],
                    variant,
                    pt,
                    trace_dir=args.trace_dir,
                    supervised_fraction=args.supervised_fraction,
                    dp_world=args.dp_world,
                    include_sft_metrics=include_sft_metrics,
                    dtype=dtype,
                    device=device,
                    seed=args.seed,
                )
                if path is not None:
                    trace_paths.append(str(path))

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "gpu": gpu_name,
            "total_mem_gib": total_mem_gib,
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "parity": asdict(parity) if parity is not None else None,
            "results": [asdict(results[(pt.label, v)]) for pt in points for v in ("baseline", "flce")],
            "traces": trace_paths,
        }
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        _emit(f"\nWrote JSON results to {args.json_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
