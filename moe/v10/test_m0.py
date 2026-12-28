"""M0: prove the v10 layout and decode on the CPU before any GPU run.

  python moe/v10/test_m0.py          (from the repo root; a few seconds)

1. lane maps tile every 16x64 block exactly once
2. pack/unpack is lossless, at full expert size, with and without the gate/up interleave
3. decode is bit-exact vs nvfp4.dequantize: every e2m1 byte x every e4m3 scale, both
   random_weights scale modes, and a full-size w2 expert
4. each thread's mma rows g and g+8 of w13 are gate i and up i (silu can fuse)
5. the modelled gemm matches an fp64 matmul
6. the modelled MoE forward is within the judge's 1.5% of an fp64 reference, with
   filtered (non-local) routes and skewed routing
"""

import importlib.util
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
_spec = importlib.util.spec_from_file_location(
    "nvfp4", os.path.join(HERE, "..", "..", "muse_moe_w4a16_nvfp4.py"))
nvfp4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nvfp4)

import emulate as em  # noqa: E402
import layout as lay  # noqa: E402

GEN = torch.Generator().manual_seed(1234)
FAILS = []


def report(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not ok:
        FAILS.append(name)


def rel_l2(a, b):
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm().clamp_min(1e-300))


def test_lane_maps():
    row, k = lay.lane_maps()
    idx = (row * lay.KB + k).flatten()
    report("lane maps cover the 16x64 block once", torch.equal(idx.sort().values, torch.arange(16 * 64)))
    # thread t's 16 real k of a block are contiguous and inside one scale group
    lane_t = (torch.arange(32) % 4).view(32, 1, 1).expand(32, 4, 8)
    report("thread t owns k 16t..16t+15 of each block", torch.equal(k // 16, lane_t))


def test_roundtrip():
    for name, (n, k, gate_up) in {"w13 full 8192x4096 interleaved": (8192, 4096, True),
                                  "w2 full 4096x4096": (4096, 4096, False),
                                  "small 256x256 interleaved, rt 64": (256, 256, True)}.items():
        rt = 64 if n == 256 else lay.RT_DEFAULT
        packed = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, generator=GEN)
        sf = torch.randint(0, 256, (n, k // 16), dtype=torch.uint8, generator=GEN)
        perm = lay.gate_up_perm(n // 2) if gate_up else None
        wq, sq = lay.pack_expert(packed, sf, rt, perm)
        p2, s2 = lay.unpack_expert(wq, sq, perm)
        same_size = wq.numel() == packed.numel() and sq.numel() == sf.numel()
        report(f"lossless round trip, {name}", torch.equal(p2, packed) and torch.equal(s2, sf) and same_size,
               f"wq {tuple(wq.shape)}, sq {tuple(sq.shape)}")


def _decode_matches(packed, sf, rt, perm, label):
    wq, sq = lay.pack_expert(packed, sf, rt, perm)
    got = em.fragments_to_matrix(em.decode_fragments(wq, sq), perm).float() * lay.OUT_BIAS
    ref = nvfp4.dequantize(packed, sf.view(torch.float8_e4m3fn), 1.0)
    bad = int((got != ref).sum())
    report(f"bit-exact decode, {label}", bad == 0, f"{bad} of {ref.numel()} differ")


def test_decode_exhaustive():
    # Row r uses e4m3 byte r for every scale; each row's K holds all 256 weight bytes twice
    # in shuffled order, so every (weight byte, scale byte) pair is decoded.
    scales = [b for b in range(256) if b not in (0x7F, 0xFF)]  # the two NaN encodings
    n = 256
    rows = (scales * 2)[:n]
    k = 1024
    packed = torch.stack([torch.cat([torch.randperm(256, generator=GEN)] * 2).to(torch.uint8) for _ in range(n)])
    sf = torch.tensor(rows, dtype=torch.uint8).view(n, 1).expand(n, k // 16).contiguous()
    _decode_matches(packed, sf, 128, None, "all 256 weight bytes x all 254 e4m3 scales")
    _decode_matches(packed, sf, 128, lay.gate_up_perm(n // 2), "same, gate/up interleaved")


def test_decode_random_weights():
    for wide in (False, True):
        p, sf, _ = nvfp4.random_weights(512, 512, generator=GEN, device="cpu", wide_scales=wide)
        _decode_matches(p, sf.view(torch.uint8), 128, None, f"random_weights wide_scales={wide}")
    t = time.time()
    p, sf, _ = nvfp4.random_weights(4096, 4096, generator=GEN, device="cpu")
    _decode_matches(p, sf.view(torch.uint8), 128, None, f"full-size w2 expert, {time.time() - t:.0f}s")


def test_gate_up_pairing():
    inter = 4096
    perm = lay.gate_up_perm(inter)
    strips = perm.view(-1, 16)
    ok = torch.equal(strips[:, 8:] - strips[:, :8], torch.full((inter // 8, 8), inter))
    ok &= bool((strips[:, :8] < inter).all())
    report("w13 strip rows g / g+8 are gate i / up i", ok)


def test_gemm():
    n, k, r = 256, 512, 5
    p, sf, gs = nvfp4.random_weights(n, k, generator=GEN, device="cpu")
    wq, sq = lay.pack_expert(p, sf, 128)
    x = torch.randn((r, k), generator=GEN).to(torch.bfloat16)
    got = em.gemm(wq, sq, gs, x)
    ref = x.double() @ nvfp4.dequantize(p, sf, gs).double().T
    e = rel_l2(got, ref)
    report("modelled gemm vs fp64 matmul", e < 1e-5, f"rel L2 {e:.2e}")


def test_moe_forward():
    hdim, inter, n_exp, local = 512, 256, 64, (0, 32)
    w13, sf13, gs13 = nvfp4.random_weights(2 * inter, hdim, generator=GEN, device="cpu", leading=(n_exp,))
    w2, sf2, gs2 = nvfp4.random_weights(hdim, inter, generator=GEN, device="cpu", leading=(n_exp,))
    pnw = (0.1 * torch.randn((hdim,), generator=GEN)).to(torch.bfloat16)
    perm13 = lay.gate_up_perm(inter)
    packs = []
    for e in range(*local):
        packs.append((lay.pack_expert(w13[e], sf13[e], 128, perm13), lay.pack_expert(w2[e], sf2[e], 128), gs13, gs2))
    for bs, skew in ((1, False), (4, False), (33, False), (64, True)):
        x = torch.randn((bs, hdim), generator=GEN).to(torch.bfloat16)
        scores = torch.rand((bs, n_exp), generator=GEN)
        if skew:
            scores = scores + torch.rand((n_exp,), generator=GEN).pow(6) * 4
            x = nvfp4.outlier_channels(x, generator=GEN)
        routed = scores.topk(8, dim=-1)
        ids, tw = routed.indices, (routed.values / routed.values.sum(-1, keepdim=True)).float()
        got = em.moe_forward(x, ids, tw, packs, pnw, inter, perm13, local)
        # fp64 reference in the judge's form (reference.ref_kernel, no bf16 rounding inside)
        ref = torch.zeros((bs, hdim), dtype=torch.float64)
        for e in torch.unique(ids).tolist():
            if not local[0] <= e < local[1]:
                continue
            tok, slot = (ids == e).nonzero(as_tuple=True)
            h = x[tok].double() @ nvfp4.dequantize(w13[e], sf13[e], gs13).double().T
            a = torch.nn.functional.silu(h[:, :inter]) * h[:, inter:]
            y = (a @ nvfp4.dequantize(w2[e], sf2[e], gs2).double().T) * (1.0 + pnw.double())
            y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-8)
            ref.index_add_(0, tok, y * tw[tok, slot].double().unsqueeze(1))
        e_all = rel_l2(got, ref)
        live = ref.norm(dim=1) > 0
        rows = [rel_l2(got[i], ref[i]) for i in range(bs) if live[i]]
        zero_ok = bool((got[~live] == 0).all())
        report(f"modelled MoE vs fp64 reference, bs {bs}{' skewed' if skew else ''}",
               e_all < 1.5e-2 and max(rows) < 7.5e-2 and zero_ok,
               f"rel L2 {e_all:.2e}, worst row {max(rows):.2e}, {int((~live).sum())} all-remote rows zero={zero_ok}")


if __name__ == "__main__":
    t0 = time.time()
    test_lane_maps()
    test_roundtrip()
    test_decode_exhaustive()
    test_decode_random_weights()
    test_gate_up_pairing()
    test_gemm()
    test_moe_forward()
    print(f"\n{'ALL PASS' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}  ({time.time() - t0:.0f}s)")
    sys.exit(1 if FAILS else 0)
