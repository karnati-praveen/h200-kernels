"""M7: gemm1 with silu(gate) * up fused into its epilogue as an autotune choice, whole-path
timed per (gemm1, gemm2) pair. M6: M5 plus 3 / 4 CTA-per-SM builds of moe_gemm in the autotune (buckets 1, 128 keep M2's
route form). M5: M4, except buckets 1 and 128 pinned to M2's scored form and configs. M4: M2 with the split-K zeroing folded into the route and silu kernels (two fewer graph nodes)
and a wider SK/NB autotune. The full v10 path (route, gemm1, silu*up, gemm2, norm + weighted sum), chosen per batch-size
bucket in prepare() against SGLang's Marlin path by CUDA-graph timing with a cold L2, and only
where it passes a full-MoE fp64 self-test (else Marlin). Bundled after m1_main.py, whose Marlin
path, routing generator, benchmark and packing it reuses; prepare / kernel_fn here replace M1's.
"""

import time
import traceback

import torch

BUCKETS = (1, 8, 16, 32, 128, 256)
# (SK, NB) candidates per bucket for gemm1 (N 8192) and gemm2 (N 4096); U = 4 throughout (M1: U 8 spills)
# (kind, SK, NB): kind 0 = register-pipelined moe_gemm (M2's winners), 1 = cp.async moe_gemmp
# (kind, SK, NB): kind 0 = moe_gemm at 2 CTAs/SM, 3 = built for 3 CTAs/SM, 5 = gemm1 with silu(gate) * up
# fused into its epilogue (SK 1, no fp32 h1, no act kernel). Whole forward paths are timed, since kind 5 changes
# the node chain.
G1_CANDS = {1: [(0, 4, 1), (5, 1, 1)], 8: [(0, 2, 1), (5, 1, 1)], 16: [(0, 2, 1), (5, 1, 1), (5, 1, 2)],
            32: [(0, 1, 1), (5, 1, 1), (5, 1, 2)], 128: [(0, 1, 2), (5, 1, 2), (5, 1, 4)],
            256: [(0, 2, 2), (5, 1, 2), (5, 1, 4)]}
G2_CANDS = {1: [(3, 4, 1), (0, 8, 1)], 8: [(3, 2, 1), (0, 4, 1)], 16: [(0, 2, 1), (0, 4, 1)],
            32: [(0, 2, 1), (0, 4, 1)], 128: [(0, 2, 2)], 256: [(0, 4, 2)]}
PINNED = {1: ((0, 4, 1), (0, 8, 1)), 128: ((0, 1, 2), (0, 2, 2))}
TEST_CASES = ((1, "normal", 31), (4, "normal", 32), (8, "normal", 33), (16, "normal", 34), (32, "normal", 35),
              (33, "normal", 36), (128, "skewed", 37), (256, "normal", 38), (257, "normal", 39))


def _bucket(bs):
    for b in BUCKETS:
        if bs <= b:
            return b
    return BUCKETS[-1]


def _build2():
    from torch.utils.cpp_extension import load_inline
    return load_inline("okc_moe_v10_m7", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                       functions=["route", "moe_route2", "moe_route3", "gemm", "gemm_mb", "gemm_act", "moe_act", "moe_act2", "moe_norm", "decode_dump"],
                       extra_cuda_cflags=["-O3", "-arch=sm_90a"], verbose=False)


def _mm(mod, c, xin, wq, sq, gs, rows, e_off, e_cnt, act, out, K, N, slots, gu):
    kind, sk, nb = c
    if kind == 0:
        mod.gemm(xin, wq, sq, gs, rows, e_off, e_cnt, act, out, K, N, sk, slots, nb, 4, gu, sk > 1)
    else:  # kind = min CTAs per SM (3 or 4): same kernel, fewer registers, more loads in flight
        mod.gemm_mb(xin, wq, sq, gs, rows, e_off, e_cnt, act, out, K, N, sk, slots, nb, gu, sk > 1, kind)


def _v10_forward(x, ids, tw, state, cfg, fused=True):
    mod, v = state["mod"], state["v10"]
    lo, ne = LOCAL
    bs = x.shape[0]
    mk = bs * TOP_K
    dev = x.device
    i32 = dict(dtype=torch.int32, device=dev)
    row_of, pair_slot, pos_of = torch.empty(mk, **i32), torch.empty(mk, **i32), torch.empty(mk, **i32)
    e_cnt, e_off, act = torch.empty(ne, **i32), torch.empty(ne, **i32), torch.empty(ne, **i32)
    c1, c2 = cfg
    slots = min(ne, mk)
    if c1[0] == 5:
        # gemm1 writes bf16 silu(gate) * up itself; route zeroes the split-K gemm2 output
        y = torch.empty((mk, H_DIM), dtype=torch.float32, device=dev)
        mod.moe_route3(ids, lo, ne, row_of, pair_slot, e_cnt, e_off, act, pos_of, y, c2[1] > 1)
        inter = torch.empty((mk, I_DIM), dtype=torch.bfloat16, device=dev)
        mod.gemm_act(x, v["w13q"], v["w13s"], v["gs13"], row_of, e_off, e_cnt, act, inter, H_DIM, 2 * I_DIM,
                     slots, c1[2])
        _mm(mod, c2, inter, v["w2q"], v["w2s"], v["gs2"], state["ident"], e_off, e_cnt, act, y, I_DIM, H_DIM, slots,
            False)
        out = torch.empty((bs, H_DIM), dtype=torch.bfloat16, device=dev)
        mod.moe_norm(y, pos_of, tw, state["norm_w"], out, POST_NORM_EPS)
        return out
    if fused:
        # split-K outputs are zeroed inside route (h1) and act (y): two fewer graph nodes than memsets
        h1 = torch.empty((mk, 2 * I_DIM), dtype=torch.float32, device=dev)
        mod.moe_route3(ids, lo, ne, row_of, pair_slot, e_cnt, e_off, act, pos_of, h1, c1[1] > 1)
    else:
        # M2's form (judge: better at bs 1, job 68a63cd3 vs f87b7f58)
        mod.moe_route2(ids, lo, ne, row_of, pair_slot, e_cnt, e_off, act, pos_of)
        h1 = (torch.zeros if c1[1] > 1 else torch.empty)((mk, 2 * I_DIM), dtype=torch.float32, device=dev)
    _mm(mod, c1, x, v["w13q"], v["w13s"], v["gs13"], row_of, e_off, e_cnt, act, h1, H_DIM, 2 * I_DIM, slots, True)
    inter = torch.empty((mk, I_DIM), dtype=torch.bfloat16, device=dev)
    if fused:
        y = torch.empty((mk, H_DIM), dtype=torch.float32, device=dev)
        mod.moe_act2(h1, inter, e_cnt, e_off, ne, I_DIM, y, c2[1] > 1)
    else:
        mod.moe_act(h1, inter, e_cnt, e_off, ne, I_DIM)
        y = (torch.zeros if c2[1] > 1 else torch.empty)((mk, H_DIM), dtype=torch.float32, device=dev)
    _mm(mod, c2, inter, v["w2q"], v["w2s"], v["gs2"], state["ident"], e_off, e_cnt, act, y, I_DIM, H_DIM, slots, False)
    out = torch.empty((bs, H_DIM), dtype=torch.bfloat16, device=dev)
    mod.moe_norm(y, pos_of, tw, state["norm_w"], out, POST_NORM_EPS)
    return out


def _ref_moe(x, ids, tw, weights, dequantize, cache):
    """fp64 reference in the judge's form (reference.ref_kernel)."""
    lo, ne = LOCAL
    out = torch.zeros(x.shape, dtype=torch.float64, device=x.device)
    pnw = weights["post_norm_w"].double()
    for e in torch.unique(ids).tolist():
        if not lo <= e < lo + ne:
            continue
        if e not in cache:
            cache[e] = (dequantize(weights["w13"][e], weights["w13_sf"][e], weights["w13_gs"][e]),
                        dequantize(weights["w2"][e], weights["w2_sf"][e], weights["w2_gs"][e]))
        w13, w2 = cache[e]
        tok, slot = (ids == e).nonzero(as_tuple=True)
        h = x[tok].double() @ w13.double().T
        a = torch.nn.functional.silu(h[:, :I_DIM]) * h[:, I_DIM:]
        y = (a @ w2.double().T) * (1.0 + pnw)
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + POST_NORM_EPS)
        out.index_add_(0, tok, y * tw[tok, slot].double().unsqueeze(1))
    return out


def _errs(got, ref):
    g, r = got.double(), ref
    rel = float((g - r).norm() / r.norm().clamp_min(1e-300))
    rn = r.norm(dim=1)
    floor = 0.1 * rn.mean()
    worst = float(((g - r).norm(dim=1) / torch.maximum(rn, floor)).max())
    return rel, worst, bool(torch.isfinite(g).all())


def _m2_setup(weights, state):
    from nvfp4 import dequantize
    device = weights["w13"].device
    lo, ne = LOCAL
    t0 = time.time()
    state["mod"] = _build2()
    state["v10"] = _pack_v10(weights, lo, ne)
    state["ident"] = torch.arange(4096, dtype=torch.int32, device=device)
    torch.cuda.synchronize()
    print(f"[m7] build+pack {time.time() - t0:.0f}s", flush=True)
    mod, v = state["mod"], state["v10"]
    flush = torch.empty(64 * 1024 * 1024, dtype=torch.float32, device=device)

    # tune gemm1 / gemm2 per bucket, then whole path v10 vs Marlin
    choice = {}
    for b in BUCKETS:
        x, ids, tw = _routing(b, 7000 + b, "normal", device)
        mk = b * TOP_K
        buf = _bufs(mk, ne, device)
        pos_of = torch.empty(mk, dtype=torch.int32, device=device)
        mod.moe_route2(ids, lo, ne, buf["row_of"], buf["pair_slot"], buf["e_cnt"], buf["e_off"], buf["act"], pos_of)
        slots = min(ne, mk)
        h1 = torch.zeros((mk, 2 * I_DIM), dtype=torch.float32, device=device)
        y = torch.zeros((mk, H_DIM), dtype=torch.float32, device=device)
        inter = torch.empty((mk, I_DIM), dtype=torch.bfloat16, device=device)

        fused = b not in PINNED
        tt = {}
        for c1 in G1_CANDS[b]:
            for c2 in G2_CANDS[b]:
                try:
                    tt[(c1, c2)] = _bench(lambda: _v10_forward(x, ids, tw, state, (c1, c2), fused), flush, 20)
                except Exception as ex:
                    print(f"[m7] bs{b} {c1} {c2} skipped: {str(ex).splitlines()[0][:120]}", flush=True)
                    torch.cuda.synchronize()
        cfg = min(tt, key=tt.get)
        print(f"[m7] bs{b} " + " ".join(f"{k[0]}{k[1]}:{t:.1f}" for k, t in tt.items()), flush=True)
        local_ids = state["bank"]["expert_map"][ids].contiguous()
        tv = _bench(lambda: _v10_forward(x, ids, tw, state, cfg, fused), flush, 30)
        tm = _bench(lambda: _experts_marlin(x, tw, local_ids, state), flush, 30)
        choice[b] = ("v10", cfg, fused) if tv < tm else ("marlin", None, fused)
        print(f"[m7] bs{b}: {cfg} | v10 all {tv:.1f}us vs marlin {tm:.1f}us ({tm / tv:.2f}x) -> {choice[b][0]}",
              flush=True)
        del h1, y, inter

    # full-MoE self-test of the chosen configs (+ v10 at every bucket for the record)
    cache = {}
    bad = set()
    for bs, dist, seed in TEST_CASES:
        b = _bucket(bs)
        x, ids, tw = _routing(bs, seed, dist, device)
        ref = _ref_moe(x, ids, tw, weights, dequantize, cache)
        cfg = choice[b][1] if choice[b][0] == "v10" else ((0, 2, 1), (0, 4, 1))
        got = _v10_forward(x, ids, tw, state, cfg, choice[b][2])
        local_ids = state["bank"]["expert_map"][ids].contiguous()
        mref = _experts_marlin(x, tw, local_ids, state)
        torch.cuda.synchronize()
        rel, worst, fin = _errs(got, ref)
        mrel, mworst, _ = _errs(mref, ref)
        ok = fin and rel < 6e-3 and worst < 3e-2
        if not ok:
            bad.add(b)
        print(f"[m7] test bs{bs} {dist}: v10 {cfg} rel {rel:.2e} worst {worst:.2e} {'ok' if ok else 'FAIL'} | "
              f"marlin rel {mrel:.2e} worst {mworst:.2e}", flush=True)
    del cache
    for b in bad:
        choice[b] = ("marlin", None, True)
    state["choice"] = choice
    del flush
    torch.cuda.empty_cache()
    print(f"[m7] choice {choice}  ({time.time() - t0:.0f}s)", flush=True)


def prepare(weights):
    device = weights["w13"].device
    state = {
        "bank": _marlin_bank(weights, *LOCAL),
        "workspace": marlin_make_workspace(device, max_blocks_per_sm=4),
        "norm_w": (weights["post_norm_w"].float() + 1.0).to(torch.bfloat16),
        "choice": {b: ("marlin", None, True) for b in BUCKETS},
    }
    torch.cuda.synchronize()
    try:
        _m2_setup(weights, state)
    except Exception:
        print("[m7] setup error, Marlin everywhere:\n" + traceback.format_exc()[-3000:], flush=True)
        state["choice"] = {b: ("marlin", None, True) for b in BUCKETS}
    torch.cuda.synchronize()
    return state


def kernel_fn(data, state):
    x = data["hidden_states"].contiguous()
    ids = data["topk_ids"].to(torch.int32).contiguous()
    tw = data["topk_weights"].to(torch.float32).contiguous()
    kind, cfg, fused = state["choice"][_bucket(x.shape[0])]
    if kind == "v10":
        return _v10_forward(x, ids, tw, state, cfg, fused)
    local_ids = state["bank"]["expert_map"][ids].contiguous()
    return _experts_marlin(x, tw, local_ids, state)
