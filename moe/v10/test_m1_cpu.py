"""CPU dry run of the built M1 submission's self-test harness (no GPU, no sglang).

  python moe/v10/test_m1_cpu.py

- stubs sglang / sgl_kernel and swaps the CUDA module for a torch stand-in that does what
  route / gemm / decode_dump must do, then runs the submission's own _test_decode,
  _test_route and _check_gemm1 on the judge's weight shapes: a harness bug would show up
  here instead of costing a check
- re-derives the kernel's index arithmetic (weight / scale pointers, gate-up epilogue column)
  in Python and checks it against the packed tensors' strides and gate_up_perm
"""

import importlib.util
import os
import sys
import time
import types

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
FAILS = []


def report(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not ok:
        FAILS.append(name)


def _stub_modules():
    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m
        return m
    nothing = lambda *a, **k: None  # noqa: E731
    for name in ("sglang", "sglang.kernels", "sglang.kernels.ops", "sglang.kernels.ops.activation",
                 "sglang.kernels.ops.moe", "sglang.kernels.ops.muse_spark_v12", "sglang.srt", "sglang.srt.layers",
                 "sglang.srt.layers.moe", "sglang.srt.layers.quantization", "sgl_kernel"):
        mod(name)
    mod("sgl_kernel.scalar_type", scalar_types=types.SimpleNamespace(float4_e2m1f=None))
    mod("sglang.kernels.ops.activation.activation", silu_and_mul=nothing)
    mod("sglang.kernels.ops.moe.moe_wna16_marlin", moe_wna16_marlin_gemm=nothing)
    mod("sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton",
        fused_post_expert_norm_weighted_sum=nothing)
    mod("sglang.srt.layers.moe.fused_moe_triton", moe_align_block_size=nothing)
    mod("sglang.srt.layers.quantization.marlin_utils", marlin_make_workspace=nothing)
    mod("sglang.srt.layers.quantization.marlin_utils_fp4", prepare_moe_nvfp4_layer_for_marlin=nothing)
    spec = importlib.util.spec_from_file_location("nvfp4", os.path.join(ROOT, "muse_moe_w4a16_nvfp4.py"))
    nv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nv)
    sys.modules["nvfp4"] = nv
    return nv


class FakeMod:
    """What the CUDA kernels must compute, in torch (logical results, kernel-independent)."""

    def __init__(self, sub):
        self.sub = sub

    def route(self, ids, lo, ne, row_of, pair_slot, e_cnt, e_off, act):
        flat = ids.view(-1).long() - lo
        pos = 0
        a = 0
        act.fill_(-1)
        for e in range(ne):
            sel = torch.nonzero(flat == e).flatten()
            e_cnt[e], e_off[e] = sel.numel(), pos
            if sel.numel():
                act[a] = e
                a += 1
            sel = sel[torch.randperm(sel.numel())]  # the kernel's order inside an expert is arbitrary
            pair_slot[pos:pos + sel.numel()] = sel.int()
            row_of[pos:pos + sel.numel()] = (sel // 8).int()
            pos += sel.numel()

    def gemm(self, x, wq, sq, gs, row_of, e_off, e_cnt, act, out, K, N, SK, slots, NB, U, gu, atomic):
        perm = self.sub.gate_up_perm(N // 2) if gu else None
        for sl in range(slots):
            e = int(act[sl])
            if e < 0:
                continue
            c, o = int(e_cnt[e]), int(e_off[e])
            w = self.sub.fragments_to_matrix(self.sub.decode_fragments(wq[e], sq[e]), perm).float()
            r = x[row_of[o:o + c].long()].float() @ w.T * (float(gs[e]) * self.sub.OUT_BIAS)
            if atomic:
                out[o:o + c] += r
            else:
                out[o:o + c] = r

    def decode_dump(self, wq, sq, out, T, KBn):
        out.copy_(self.sub.decode_fragments(wq, sq))


def test_index_math(sub):
    # weight pointer ((((e*T + tile)*KBn + kb)*8 + s)*32 + lane) and scale pointer, vs strides
    E, T, KBn = 3, 64, 64
    wq = torch.empty((E, T, KBn, 8, 32, 16), dtype=torch.uint8)
    sq = torch.empty((E, T, KBn // 4, 8, 32, 8), dtype=torch.uint8)
    ok = True
    for e, tile, kb, s, lane in ((0, 0, 0, 0, 0), (2, 63, 63, 7, 31), (1, 17, 42, 3, 9), (2, 5, 4, 6, 30)):
        wi = ((((e * T + tile) * KBn + kb) * 8 + s) * 32 + lane) * 16
        si = ((((e * T + tile) * (KBn // 4) + kb // 4) * 8 + s) * 32 + lane) * 8
        ok &= wi == wq[e, tile, kb, s, lane].storage_offset() and si == sq[e, tile, kb // 4, s, lane].storage_offset()
        # per-k-block step 256 uint4, per-scale-group step 256 uint2
        ok &= (wq[e, tile, kb + 1 if kb < 63 else kb, s, lane].storage_offset() - wq[e, tile, kb, s, lane].storage_offset()
               in (0, 256 * 16))
    report("kernel weight / scale pointer arithmetic matches the packed tensors", ok)
    # gate-up epilogue: packed row tile*128 + s*16 + g + 8*(q >> 1) -> logical column
    inter = 4096
    perm = sub.gate_up_perm(inter)
    good = True
    for tile in range(64):
        for s in range(8):
            for g in range(8):
                for q in (0, 2):
                    unit = (tile * 8 + s) * 8 + g
                    col = unit if q < 2 else inter + unit
                    good &= int(perm[tile * 128 + s * 16 + g + 8 * (q >> 1)]) == col
    report("kernel gate/up epilogue column == gate_up_perm", good)


def main():
    nv = _stub_modules()
    torch.cuda.synchronize = lambda *a, **k: None
    sys.path.insert(0, os.path.join(ROOT, "moe"))
    spec = importlib.util.spec_from_file_location("submission_m1", os.path.join(ROOT, "moe", "submission_m1.py"))
    sub = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sub)
    test_index_math(sub)

    t = time.time()
    gen = torch.Generator().manual_seed(5252)
    lo, ne = sub.LOCAL
    w13, sf13, gs13 = nv.random_weights(2 * sub.I_DIM, sub.H_DIM, generator=gen, device="cpu", leading=(ne,))
    w2, sf2, gs2 = nv.random_weights(sub.H_DIM, sub.I_DIM, generator=gen, device="cpu", leading=(ne,))
    weights = {"w13": w13, "w13_sf": sf13, "w13_gs": gs13.expand(ne).contiguous(),
               "w2": w2, "w2_sf": sf2, "w2_gs": gs2.expand(ne).contiguous()}
    v = sub._pack_v10(weights, lo, ne)
    print(f"  packed 32 experts on CPU in {time.time() - t:.0f}s", flush=True)
    mod = FakeMod(sub)

    ok, lines = sub._test_decode(mod, v, weights, nv.dequantize, "cpu")
    report("harness _test_decode", ok, " | ".join(lines))

    cache = {}
    for bs, dist, seed in ((1, "normal", 11), (16, "normal", 14), (33, "normal", 16), (128, "skewed", 17)):
        x, ids, _ = sub._routing(bs, seed, dist, "cpu")
        buf = sub._bufs(bs * 8, ne, "cpu")
        sub._route(mod, ids, lo, ne, buf)
        rok = sub._test_route(buf, ids, lo, ne)
        ref = sub._ref_gemm1(x, ids, weights, nv.dequantize, lo, ne, cache)
        res = []
        for cfg in ((1, 1, 4), (4, 2, 8)):
            out = torch.full((bs * 8, 2 * sub.I_DIM), float("nan"))
            sub._gemm1(mod, x, v, buf, out, cfg, ne)
            res.append(sub._check_gemm1(out, buf, ref, lo))
        good = rok and all(r < 1e-4 and w < 1e-3 for r, w in res)
        report(f"harness route + gemm1 check, bs {bs} {dist}", good,
               f"route {rok}, {len(ref)} experts, rel/worst " + ", ".join(f"{r:.1e}/{w:.1e}" for r, w in res))
    # the harness must also catch a wrong result
    x, ids, _ = sub._routing(16, 14, "normal", "cpu")
    buf = sub._bufs(128, ne, "cpu")
    sub._route(mod, ids, lo, ne, buf)
    out = torch.zeros((128, 2 * sub.I_DIM))
    sub._gemm1(mod, x, v, buf, out, (1, 1, 4), ne)
    out[:, :8] = out[:, 8:16]  # swap in wrong gate columns
    rel, worst = sub._check_gemm1(out, buf, sub._ref_gemm1(x, ids, weights, nv.dequantize, lo, ne, cache), lo)
    report("harness flags a corrupted gemm1 result", worst > 1e-3, f"worst {worst:.1e}")
    print(f"\n{'ALL PASS' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}  ({time.time() - t:.0f}s)")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
