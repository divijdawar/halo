# Submission

## Track

- Track: `opt-gemma`
- Model: `google/gemma-4-26B-A4B-it`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `gemma4-26b-a4b-sft-ep2`
- Best-use tracks: none
- Team lead: `@divijdawar`
- Branch of the public fork that holds the final code: `opt-gemma`

## What changed and why

This submission speeds up full SFT of `google/gemma-4-26B-A4B-it` at EP=2 on 2x B200 GPUs and lowers peak allocated memory by about 33.5 GiB without changing data order or loss dynamics. Five changes address the main bottlenecks of `gemma4-26b-a4b-sft-ep2`: (1) [chunked_global_attention.py](halo/kernels/chunked_global_attention.py) replaces the Ampere SM80 mem-efficient SDPA fallback on Gemma 4's 5 `head_dim=512` global attention layers with a Q-chunked cuBLASLt and Triton online-softmax kernel using 8:1 GQA head packing and `K == V` reuse; (2) [sonic_moe.py](halo/kernels/sonic_moe.py), [moe_route_sort.py](halo/kernels/moe_route_sort.py), and [fused_glu.py](halo/kernels/fused_glu.py) fuse routed expert FFN computation via SonicMoE activation recomputation, SM100 QuACK 2-CTA TMA grouped GEMMs, PTX `tanh` GLU, and fused route-sort; (3) [chunked_linear_ce.py](halo/kernels/chunked_linear_ce.py) computes softcapped (`30.0`) linear cross-entropy in chunks without materializing 262k-vocab logits; (4) [sdpa_flex_sliding.py](halo/models/attention/sdpa_flex_sliding.py) adds single-launch Triton mask analysis and packs `B > 1` sliding-window sequences beyond the window into one `B = 1` FlexAttention graph while keeping pure-causal `seq <= 1024` calls on SDPA; and (5) [fused_grad_norm.py](halo/kernels/fused_grad_norm.py), [adamw_bf16.py](halo/optimizers/adamw_bf16.py), and trainer/FSDP caches reduce per-step launch and host overhead.

## Result

Measured on 2x NVIDIA B200 (183 GiB), `google/gemma-4-26B-A4B-it` (`gemma4-26b-a4b-sft-ep2`), 25 steps (throughput over steps 6 to 25), seed `42`, 3 interleaved repeats per side against `base_commit` `6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2` (artifact: `competition/artifacts/result.json`):

- Geometric mean over measured points: `10635.6` to `17986.9` `tokens/s/GPU` (`1.691x`, `+69.1%`, all 7 reference checks passed on every repeat: `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`).
- `seq 4k, batch 2`: `11807.1` to `18250.8` `tokens/s/GPU` (`1.546x`), peak allocated memory `151.5` to `118.0` GiB.
- `seq 8k, batch 1`: `9580.4` to `17726.8` `tokens/s/GPU` (`1.850x`), peak allocated memory `151.4` to `118.0` GiB.
- Remaining row points (`1k`, `2k`, `4k` batch 1, `16k`, `32k`) were not re-measured on the final commit due to remaining GPU budget before cutoff; a 2-step `16384x1` probe on head ran at `151.4` GiB peak allocated memory where base OOMs on 2x B200.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 4096x2
```

Requires 2 NVIDIA B200 GPUs on one node in the Halo 1.3.0 Blackwell image (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`), about 5 minutes including data build and cold load. Verified on both `base_commit` (`11807.0` `tokens/s/GPU`) and head (`18368.0` `tokens/s/GPU`) with identical `batch_digests_sha256` (`34cb9cc03a9912a9a96b5eeec9ea83a985c99b8d1956f08f2575cd69a139f70a`).

## What it builds on

- `Dao-AILab/sonic-moe` (SonicMoE adjoint router-weight backward and activation recomputation)
- `Dao-AILab/quack` (SM100 CuTe-DSL grouped GEMM `gather_A`/`varlen_k` kernels and symbolic plan replay)
- `marin-community/marin` (Levanter grug `_moe/sonic.py` design reference)

## Limits

Benchmarked only on 2x B200 at EP=2; Hopper GPUs, B300, RTX 6000 PRO, and EP=8 were not measured. Only `4096x2` and `8192x1` completed 3-repeat `compare.py run` measurements on the final commit. `HALO_FLEX_SLIDING_FA4` and `HALO_GEMMA4_FUSED_MODULES` remain opt-in (default off) because fp32-vs-bf16 rounding shifts Gemma 4 step-1/step-2 losses past the strict loss band. SonicMoE QuACK grouped GEMMs target Blackwell; other GPUs fall back to standard grouped MM.

## Acknowledgment

- Rules read and accepted by: @divijdawar, 2026-12-03
