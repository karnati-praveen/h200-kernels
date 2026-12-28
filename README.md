# H200 kernels for Muse Spark Open

CUDA and Triton kernels for serving Muse Spark Open, an 816B-parameter mixture-of-experts model, on NVIDIA H200. I wrote them with AI coding agents for the [Open Kernel Challenge](https://openkernelchallenge.dev) (October 25 to November 5, 2026), where each kernel is timed against the one SGLang uses.

| Kernel | What it computes | Speedup over SGLang | 95% interval |
|---|---|---|---|
| [`moe/submission_m13.py`](moe/submission_m13.py) | NVFP4 mixture-of-experts layer, 32 experts, top-8 routing | **1.49x** | 1.47 to 1.51 |
| [`attention/submission_h12.py`](attention/submission_h12.py) | Attention over a paged FP8 KV cache, 80K-token contexts | **1.43x** | 1.41 to 1.45 |
| [`decode/submission_v14.py`](decode/submission_v14.py) | One full decoder layer | **1.26x** | 1.25 to 1.28 |

The challenge's judge measured these on an H200, replaying each kernel as a CUDA graph with a cold L2 cache, in alternation with SGLang's. Each score is the geometric mean over the six loads below. All three runs passed every correctness test. I had no H200 of my own, so I haven't reproduced the timings independently, and near-identical code moved by a few percent between runs.

| Load | MoE | Attention | Decoder layer |
|---|---|---|---|
| decode, batch 1 | 1.84x | 1.90x | 1.34x |
| decode, batch 16 | 1.53x | 1.47x | 1.34x |
| decode, batch 32 | 1.22x | 1.45x | 1.15x |
| verify, batch 1 | 1.59x | 1.90x | 1.51x |
| verify, batch 16 | 1.44x | 1.05x | 1.20x |
| verify, batch 32 | 1.40x | 1.05x | 1.10x |

"Verify" checks an 8-token speculative draft in one step. Times for every shape are in [`results/scores.csv`](results/scores.csv).

## How the MoE kernel works

At these batch sizes the layer is limited by memory bandwidth: almost all the time goes to reading expert weights. The kernel is built around reading each active expert's weights once, in order.

- **Weights are repacked, not converted.** They stay in NVFP4. `prepare()` reorders the bytes so each GPU thread's 16-byte load is already the operand its matrix instruction needs. The repacking is lossless and can be reversed exactly.
- **Decoding is cheap and exact.** A 4-bit value becomes a BF16 value with a few bit operations and one multiply by its scale.
- **Weights take the 16-row side of the matrix instruction, tokens the 8-column side.** An expert that gets only a few tokens then needs little padding.
- **Launches overlap.** The second matrix multiply starts prefetching its weights before the first one finishes.
- **It chooses its own settings.** `prepare()` times several configurations per batch size on the GPU it runs on. It falls back to SGLang's kernel if the new path is slower or fails a numerical self-test.

[`moe/v10/layout.py`](moe/v10/layout.py) documents the byte layout, [`emulate.py`](moe/v10/emulate.py) models the kernel on a CPU, and [`cuda_src.py`](moe/v10/cuda_src.py) has the CUDA source. The original design note is in [`docs/moe-kernel-plan.md`](docs/moe-kernel-plan.md).

There is room left. At batch 1 the expert path takes 47 µs, while a probe that only loads the same bytes takes 25 µs.

## What moved the attention kernel

The attention kernel is plain Triton. These changes took it from 1.32x to 1.43x:

| Change | Gain |
|---|---|
| Skip the mask on tiles where every key is visible | +3.2% |
| Split the query/key preparation across more of the GPU | +2.1% |
| Look up rotary embeddings in a table instead of computing sines and cosines | +1.4% |
| Use smaller tiles for small sliding-window batches | +0.8% |

The weak spot is verify at batch 16 and 32 with full context, where it only matches SGLang.

## What didn't work

- **MoE in Triton: 0.29x.** The generated code couldn't keep enough weight data in flight.
- **A persistent MoE kernel fed by bulk (TMA) copies: 1.49x, no gain.** Bulk copies read only about 4% faster than plain loads, so the way weights were loaded wasn't the bottleneck.
- **More warps per block in the attention kernel: 1.32x down to 1.16x.** Combining results across warp groups cost more than the extra threads gained.
- **Prefill.** My rule-compliant versions reached only 1.02x, so I left them out.
- **Dense projections.** My version was built on the kernels from the [muse_bf16_proj guide](https://thethings.ai/p/okc/muse-bf16-proj-report), so I left it out. A later decoder layer that scored 1.38x is missing for the same reason.

## Running it

The CPU tests check the MoE weight layout, decoding and arithmetic. They need PyTorch but no GPU. They also need the challenge's `nvfp4.py`, which isn't mine to redistribute: `okc init` writes it beside the starter files. Copy it to the repo root as `muse_moe_w4a16_nvfp4.py`, then run:

```bash
python moe/v10/test_m0.py        # layout and decoding, a few seconds
python moe/v10/test_m7_cpu.py    # the full forward pass, about a minute
```

The kernels themselves need an H200, a CUDA toolkit with `nvcc`, PyTorch, Triton, and SGLang at commit `a55ab7d5`. Each `submission_*.py` is one self-contained file exposing `kernel_fn`, which is the format the judge takes. They are exactly the files that were scored.

`python moe/v10/patch_m13.py` rebuilds `submission_m13.py` from `submission_m7.py`, byte for byte. Running `build.py m7` overwrites `submission_m7.py` with a larger file, because `cuda_src.py` also holds later experiments.

## License

Apache 2.0, the license the challenge applies to submissions. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
