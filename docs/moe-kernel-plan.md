# moe_w4a16 v10 plan: weight-streaming NVFP4 expert kernel (CUDA, swap-AB mma)

> Design note from 2026-10-28, written before the kernel and lightly trimmed. The estimate below
> (2.0-2.8x) was too optimistic: the finished kernel scored 1.49x. See the README for results.

Written 2026-10-28. Plan only, no code yet.

## 1. What the numbers say

Bytes per local expert: w13 18.9 MB (8192 rows x 4096 K, fp4 + e4m3 scales) + w2 9.4 MB = **28.3 MB**.
The floors in TASK.md are weight traffic at 4.8 TB/s, so they tell us how many experts the busiest GPU touches:

| load | bs | ~active experts | weight MB | floor us | SGLang (Marlin) us | SGLang eff. TB/s |
|---|---|---|---|---|---|---|
| decode 1  | 1   | 1.9  | 55  | 11.4  | 82  | 0.70 |
| decode 16 | 16  | 8.9  | 252 | 52.5  | 198 | 1.30 |
| decode 32 | 32  | 12.0 | 340 | 70.8  | 218 | 1.59 |
| verify 1  | 8   | 6.3  | 179 | 37.3  | 155 | 1.18 |
| verify 16 | 128 | 17.2 | 486 | 101.3 | 474 | 1.03 |
| verify 32 | 256 | 18.5 | 523 | 108.9 | 625 | 0.84 |

The whole problem is streaming each active expert's weights once, as fast as HBM allows.
Compute is not the limit: even at bs 256 the math is ~40 us at tensor-core peak vs ~109 us of traffic.

At 2.5-3.0 TB/s effective plus ~8-15 us fixed cost (route, zeroing, norm, launches), the
estimate is **~2.0-2.8x geomean**.

## 2. Why the last Triton attempt (v8/v9) ran at 0.24-0.33x

- Grid was (2I/BN, 32 experts) with BN=64: each CTA walked all of K=4096 serially with
  ~2 KB tiles and 2 stages, so only ~4 KB in flight per CTA.
- To hold 4.8 TB/s with ~1 us memory latency you need ~4.8 MB in flight GPU-wide, i.e.
  **~32-64 KB per SM**. v9 had ~10x too little, so it was latency-bound, as the ledger concluded.
- Triton also fought us on fp4 decode and transposes (tl.trans broke cp.async pipelining).

The fix is structural: big contiguous weight chunks per work item, deep prefetch, and
enough work items to fill 132 SMs even when only 2 experts are active.

## 3. Kernel design

Write it in CUDA via `load_inline` (`-arch=sm_90a`). The bf16 submission already does this on the
judge (`_cuda()` / `gemv` with m16n8k16 fragments), so the toolchain path is proven.

### 3.1 prepare() — lossless repack (allowed: permutation only)
- w13: interleave gate row i with up row i inside each tile, so a tile holds matching gate/up rows.
- Reorder both weights into **fragment-major, tile-contiguous** layout:
  `[expert][n_tile (128 rows)][k_chunk (256 K)][lane-order bytes]` so each thread's 16-byte load
  is directly the fp4 payload of its m16n8k16 A fragment (same idea as bf16 `_pack`).
  One work-item chunk = contiguous bytes: a single coalesced stream, no gathers.
- Scales (e4m3, per 16 K) repacked without duplication: lane (g, t) loads 8 bytes for k-block
  4c + t, and quad lanes share them with `__shfl_sync` (a per-lane copy would add ~37% traffic).

**M0 done (2026-10-28):** `moe/v10/layout.py` (repack), `moe/v10/emulate.py` (CPU model of the
kernel's decode and mma data flow) and `moe/v10/test_m0.py`: lossless round trip at full expert
size, bit-exact decode over every weight byte x every e4m3 scale, modelled MoE at 0.3% rel L2
vs fp64. Still unproven on hardware: bf16 subnormal handling in `mul.bf16x2` (codes 0/0.5 and
e4m3 subnormals go through bf16 subnormals before the 2^126 / 2^120 rebias); the M1 self-test
must cover it.

Note on the floors: speed_of_light counts only 0.75 x the mean distinct experts, so the real
active-expert counts (and bytes) are ~1.33x the table above.
- Keep the Marlin bank too, as a fallback and as ground truth for the self-test.

### 3.2 Kernels (all static grids, graph-safe)
1. **route** (1 small kernel): from topk_ids keep local slots, build per-expert pair lists
   (token, slot, weight), counts, a compacted **active-expert list**, and zero the split-K
   accumulators it owns (fold memsets in here instead of separate launches).
2. **gemm1** (persistent, grid = 132 x k CTAs): work item = (active expert, 128-row tile of w13,
   K slice). CTAs stride over items from the compacted list, so 2 active experts still fill the GPU.
   - Swap-AB: weights are the mma **M** side (128 rows/CTA, 16 per warp strip), tokens are the
     **N** side in n=8 tiles. No padding tokens up to 16/64 like Marlin does.
   - Dequant in registers: e2m1 -> bf16 by bit ops (Marlin-style lop3/prmt), times the e4m3
     scale. e2m1 x e4m3 is **exact in bf16**, so the weights stay at their own precision;
     the per-expert fp32 global scale goes in the fp32 epilogue.
   - Loads: `ld.global.nc.v4` with a prefetch distance of 4-8 chunks (register-direct, like the
     bf16 gemv), aiming at >=32 KB in flight per SM. Fallback if that is short: `cp.async.bulk`
     (1D TMA) of the contiguous 16 KB chunks into a 4-stage smem ring.
   - x rows for the expert's tokens staged once into smem as bf16 B fragments.
   - Output: fp32 gate/up partials, `atomicAdd` when split-K is on.
3. **gemm2** (same skeleton over w2): operand = silu(gate) * up computed while loading, rounded
   to **bf16** (SGLang keeps this activation bf16), fp32 atomics into Y[pair, 4096].
4. **norm + weighted sum**: per token, sum over its local slots g * rmsnorm(y * (1 + w)),
   exactly the reference semantics; slots routed elsewhere contribute 0 (lesson from v8:
   never read stale buffers for filtered slots).

### 3.3 Shape policy (branching on bs is allowed)
- bs <= 32: split-K on both GEMMs (K slice 1024: ~256 items for gemm1 even at 2 experts),
  fp32 atomics; the buffers are small (<= 256 pairs).
- bs >= 128: no split-K on gemm1 (18 experts x 64 tiles already fills the GPU; avoids zeroing
  ~64 MB), and light split on gemm2 only if occupancy needs it.
- Token count per expert > 64-128: split the expert's tokens into consecutive work items over the
  same weight tile, scheduled back to back so the re-read hits the 50 MB L2.

## 4. How we verify without a local GPU

Checks are limited (~20/day), so every check must pay for itself.

1. **Offline, on the CPU first:** emulate the repack + fragment indexing + dequant in torch CPU and
   prove it bit-exact vs `nvfp4.dequantize` (the prefill Phase 2 did this). Run `static_name_check.py`.
2. **In prepare(), on the judge GPU:**
   - Self-test the new path against the Marlin path on synthetic routings (bs 1, 8, 33, 257, a
     skewed one, filtered slots). Ship Triton/CUDA only if it matches, else fall back to Marlin
     (the pattern that made runs unfailable).
   - Time each stage as a CUDA graph with a cold L2 and print effective TB/s, so one check
     gives a full per-kernel table.
3. **Never score without** a check that beats the previous best outside the 95% interval.

## 5. Milestones and check budget

| step | goal | checks |
|---|---|---|
| M0 | CPU-exact repack/dequant, static checks | 0 |
| M1 | gemm1 alone in the prepare diag: >= 2.5 TB/s at bs 1 and 16 | 1-2 |
| M2 | full path (route, gemm1, gemm2, norm) passes the self-test; per-shape table | 1-2 |
| M3 | tune prefetch depth, K slice and tile rows per bs bucket; large-bs token chunking | 3-5 |
| M4 | scored run | 1 scored |
| M5 | swap the decode layer's `_experts_marlin` for the new path | 2-3 |

Stop rule: if M1 can't pass ~2 TB/s at bs 16 after 3 checks, switch gemm1 to the TMA smem ring
before tuning anything else.

## 6. Risks
- fp4 decode ALU cost at large bs: ~1G values at bs 256. Budget it; if it bites, decode once
  per tile and reuse the bf16 fragment across all token tiles (weights stay in registers).
- Atomic nondeterminism: fine for a 1.5% bound, but keep the K slices big (few atomics per output).
- load_inline compile time counts toward the 10 min run limit; keep one module, few templates.
- The decode layer's routing comes from router, so re-run its routing checks after M5.

**M1 built (2026-10-28), not yet run:** `moe/v10/cuda_src.py` (route, moe_gemm, decode_dump),
`moe/v10/m1_main.py` (Marlin kernel_fn + diag), bundled by `moe/v10/build.py m1` into
`moe/submission_m1.py`. Layout change vs the M0 note above: K is permuted inside each mma so
thread t owns real k 16t..16t+15 of a 64-K block (one 32 B x load, one scale group, no
shuffles); decode is a single bf16 multiply by S = e4m3 * 2^118, epilogue * gs * 2^8.
CPU dry run of the harness: `moe/v10/test_m1_cpu.py`. Read the check's log for the [m1] lines.
