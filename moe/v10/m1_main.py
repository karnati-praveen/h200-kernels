"""M1 driver: kernel_fn stays SGLang's Marlin path (so the check passes at ~1.00x and nothing
on the board changes); prepare() builds the v10 CUDA module and reports, in the run log:

  [m1] decode    bit-exact check of the in-register decode vs nvfp4.dequantize (incl. every
                 e2m1 byte x every e4m3 scale, i.e. the bf16 subnormal inputs) and vs the
                 torch model of the decode
  [m1] route     the grouping kernel vs a torch count
  [m1] gemm1     every config vs an fp64 reference, routings bs 1 .. 257 incl. skewed
  [m1] time      CUDA-graph replays with a cold L2: route, gemm1 per config, Marlin gemm1 and
                 Marlin's whole path, as us and effective TB/s of w13 traffic

Everything v10 runs inside try/except: a compile or test failure only prints.
"""

import time
import traceback
import types

import torch
from sgl_kernel.scalar_type import scalar_types

from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import (
    fused_post_expert_norm_weighted_sum,
)
from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin

from cuda_src import CPP_SRC, CUDA_SRC
from emulate import decode_fragments, fragments_to_matrix
from layout import OUT_BIAS, gate_up_perm, pack_expert, pack_experts

N_EXPERTS = 256
TOP_K = 8
BLOCK_SIZE_M_CANDIDATES = (8, 16, 32, 48, 64)
POST_NORM_EPS = 1e-8
LOCAL = (0, 32)
H_DIM = 4096
I_DIM = 4096
W13_BYTES = 2 * I_DIM * H_DIM // 2 + 2 * I_DIM * H_DIM // 16   # one expert's w13 incl. scales


# ---------------------------------------------------------------- SGLang's Marlin path
def _marlin_layer(weights, start, count):
    sl = slice(start, start + count)
    layer = types.SimpleNamespace(
        quant_config=types.SimpleNamespace(group_size=16),
        moe_runner_config=types.SimpleNamespace(is_gated=True),
        intermediate_size_per_partition=weights["w13"].shape[1] // 2,
        params_dtype=torch.bfloat16,
        w13_weight=weights["w13"][sl].contiguous(),
        w2_weight=weights["w2"][sl].contiguous(),
        w13_weight_scale=weights["w13_sf"][sl].contiguous(),
        w2_weight_scale=weights["w2_sf"][sl].contiguous(),
        w13_weight_scale_2=weights["w13_gs"][sl].contiguous(),
        w2_weight_scale_2=weights["w2_gs"][sl].contiguous(),
    )
    prepare_moe_nvfp4_layer_for_marlin(layer)
    return layer


def _marlin_bank(weights, start, count):
    device = weights["w13"].device
    layer = _marlin_layer(weights, start, count)
    expert_map = torch.full((N_EXPERTS,), -1, dtype=torch.int32, device=device)
    expert_map[start:start + count] = torch.arange(count, dtype=torch.int32, device=device)
    return {"w13": layer.w13_weight.data, "w13_s": layer.w13_weight_scale.data, "w13_gs": layer.w13_weight_scale_2.data,
            "w2": layer.w2_weight.data, "w2_s": layer.w2_weight_scale.data, "w2_gs": layer.w2_weight_scale_2.data,
            "expert_map": expert_map, "count": count, "size_n": layer.intermediate_size_per_partition}


def _block_size_m(num_tokens, count):
    for block_size_m in BLOCK_SIZE_M_CANDIDATES:
        if num_tokens * TOP_K / count / block_size_m < 0.9:
            break
    return block_size_m


def _marlin_common(block_size_m):
    return dict(moe_block_size=block_size_m, mul_topk_weights=False, is_ep=True,
                b_q_type=scalar_types.float4_e2m1f, is_k_full=True, use_atomic_add=False,
                use_fp32_reduce=True, is_zp_float=False)


def _experts_marlin(x, topk_weights, local_ids, state):
    """SGLang's MuseSpark1xFp4Experts._forward_marlin (baseline.py), EP8 bank."""
    bank = state["bank"]
    num_tokens, size_k = x.shape
    size_n = bank["size_n"]
    gemm1_n = 2 * size_n
    topk_weights = topk_weights.to(torch.float32).contiguous()
    block_size_m = _block_size_m(num_tokens, bank["count"])
    sorted_ids, block_experts, n_padded = moe_align_block_size(local_ids, block_size_m, N_EXPERTS)
    tot = num_tokens * TOP_K
    cache2 = torch.empty((tot, size_n), device=x.device, dtype=x.dtype)
    cache13 = torch.empty((tot * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype)
    cache1 = cache13[: tot * gemm1_n].view(-1, gemm1_n)
    cache3 = cache13[: tot * size_k].view(-1, size_k)
    common = _marlin_common(block_size_m)
    ws = state["workspace"]
    cache1 = moe_wna16_marlin_gemm(
        x, cache1, bank["w13"], None, bank["w13_s"], bank["w13_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=TOP_K,
        size_m=num_tokens, size_n=gemm1_n, size_k=size_k, **common)
    silu_and_mul(cache1.view(-1, gemm1_n), cache2, expert_ids=local_ids.view(-1), expert_step=1)
    y = moe_wna16_marlin_gemm(
        cache2, cache3, bank["w2"], None, bank["w2_s"], bank["w2_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=1,
        size_m=tot, size_n=size_k, size_k=size_n, **common).view(num_tokens, TOP_K, size_k)
    return fused_post_expert_norm_weighted_sum(
        y, topk_weights, norm_weight=state["norm_w"], eps=POST_NORM_EPS, weight_first=True,
        slot_expert_ids=local_ids)


# ---------------------------------------------------------------- v10 pieces
def _build():
    from torch.utils.cpp_extension import load_inline
    return load_inline("okc_moe_v10_m1", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                       functions=["route", "gemm", "decode_dump"],
                       extra_cuda_cflags=["-O3", "-arch=sm_90a"], verbose=False)


def _pack_v10(weights, lo, ne):
    ex = range(lo, lo + ne)
    w13q, w13s = pack_experts(weights["w13"], weights["w13_sf"], ex, gate_up=True)
    w2q, w2s = pack_experts(weights["w2"], weights["w2_sf"], ex)
    return {"w13q": w13q, "w13s": w13s, "w2q": w2q, "w2s": w2s,
            "gs13": weights["w13_gs"][lo:lo + ne].float().contiguous(),
            "gs2": weights["w2_gs"][lo:lo + ne].float().contiguous()}


def _bufs(mk, ne, device):
    i32 = dict(dtype=torch.int32, device=device)
    return {"row_of": torch.zeros(max(mk, 1), **i32), "pair_slot": torch.zeros(max(mk, 1), **i32),
            "e_cnt": torch.zeros(ne, **i32), "e_off": torch.zeros(ne, **i32), "act": torch.full((ne,), -1, **i32)}


def _route(mod, ids, lo, ne, buf):
    mod.route(ids.contiguous(), lo, ne, buf["row_of"], buf["pair_slot"], buf["e_cnt"], buf["e_off"], buf["act"])


def _gemm1(mod, x, v, buf, out, cfg, ne):
    sk, nb, u = cfg
    if sk > 1:
        out.zero_()
    slots = min(ne, out.shape[0])
    mod.gemm(x, v["w13q"], v["w13s"], v["gs13"], buf["row_of"], buf["e_off"], buf["e_cnt"], buf["act"], out,
             H_DIM, 2 * I_DIM, sk, slots, nb, u, True, sk > 1)


def _routing(bs, seed, dist, device):
    """Routings shaped like the judge's (normal: popularity-skewed top-8; skewed: hot experts),
    rotated so experts 0-31 are the busiest GPU's."""
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((bs, H_DIM), generator=gen, device=device).to(torch.bfloat16)
    scores = torch.rand((bs, N_EXPERTS), generator=gen, device=device)
    if dist == "normal":
        z = torch.randn((N_EXPERTS,), generator=gen, device=device)
        u = torch.rand((N_EXPERTS,), generator=gen, device=device).clamp(min=1e-12)
        scores = scores + 0.03 * z / (-u.log()).sqrt()
    else:
        scores = scores + torch.rand((N_EXPERTS,), generator=gen, device=device).pow(6) * 4
    routed = scores.topk(TOP_K, dim=-1)
    ids = routed.indices
    pairs = torch.bincount((ids // 32).flatten(), minlength=N_EXPERTS // 32)
    ids = (ids - 32 * pairs.argmax()) % N_EXPERTS
    tw = (routed.values / routed.values.sum(-1, keepdim=True)).float()
    return x, ids.to(torch.int32).contiguous(), tw


# ---------------------------------------------------------------- self-tests
def _test_decode(mod, v, weights, dequantize, device):
    lines = []
    cases = [("w13 e0", v["w13q"][0], v["w13s"][0], weights["w13"][LOCAL[0]], weights["w13_sf"][LOCAL[0]],
              gate_up_perm(I_DIM, device)),
             ("w2 e0", v["w2q"][0], v["w2s"][0], weights["w2"][LOCAL[0]], weights["w2_sf"][LOCAL[0]], None)]
    # every e2m1 byte x every e4m3 scale (254 non-NaN), 256 rows x 1024 k
    gen = torch.Generator(device="cpu").manual_seed(7)
    scales = [b for b in range(256) if b not in (0x7F, 0xFF)]
    rows = torch.tensor((scales * 2)[:256], dtype=torch.uint8)
    pk = torch.stack([torch.cat([torch.randperm(256, generator=gen)] * 2).to(torch.uint8) for _ in range(256)])
    sfx = rows.view(256, 1).expand(256, 64).contiguous()
    pq, ps = pack_expert(pk.to(device), sfx.to(device).view(torch.float8_e4m3fn), 128)
    cases.append(("all bytes x all scales", pq, ps, pk.to(device), sfx.to(device).view(torch.float8_e4m3fn), None))
    ok = True
    for name, q, s, w, sf, perm in cases:
        nt, kbn = q.shape[0], q.shape[1]
        out = torch.empty((nt, kbn, 8, 32, 4, 4, 2), dtype=torch.bfloat16, device=device)
        mod.decode_dump(q, s, out, nt, kbn)
        torch.cuda.synchronize()
        got = fragments_to_matrix(out, perm).float() * OUT_BIAS
        ref = dequantize(w, sf, 1.0)
        bad = int((got != ref).sum())
        badm = int((out.view(torch.int16) != decode_fragments(q, s).view(torch.int16)).sum())
        lines.append(f"{name}: {bad}/{ref.numel()} differ from dequantize, {badm} from the torch model")
        ok &= bad == 0 and badm == 0
        del out, got, ref
    return ok, lines


def _ref_gemm1(x, ids, weights, dequantize, lo, ne, cache):
    """fp64 x[tok] @ W13[e].T per local pair, keyed by (expert, token)."""
    res = {}
    for e in torch.unique(ids).tolist():
        if not lo <= e < lo + ne:
            continue
        if e not in cache:
            cache[e] = dequantize(weights["w13"][e], weights["w13_sf"][e], weights["w13_gs"][e])
        tok = (ids == e).nonzero(as_tuple=True)[0]
        res[e] = (tok, x[tok].double() @ cache[e].double().T)
    return res


def _check_gemm1(out, buf, ref, lo):
    """rel L2 over all pairs and the worst pair, with the kernel's pair order (route's grouping)."""
    e_cnt, e_off = buf["e_cnt"].cpu(), buf["e_off"].cpu()
    row_of = buf["row_of"].cpu()
    num = den = 0.0
    worst = 0.0
    for e, (tok, r) in ref.items():
        el = e - lo
        c, o = int(e_cnt[el]), int(e_off[el])
        if c != tok.numel():
            return float("inf"), float("inf")
        rows = row_of[o:o + c].to(r.device)
        order = torch.argsort(rows)
        if not torch.equal(rows[order], tok):
            return float("inf"), float("inf")
        got = out[o:o + c].double()[order]
        d = (got - r).norm(dim=1)
        rn = r.norm(dim=1).clamp_min(1e-30)
        num += float((d ** 2).sum())
        den += float((rn ** 2).sum())
        worst = max(worst, float((d / rn).max()))
    return (num / max(den, 1e-300)) ** 0.5, worst


def _test_route(buf, ids, lo, ne):
    flat = ids.view(-1).cpu().long()
    loc = (flat >= lo) & (flat < lo + ne)
    want = torch.bincount((flat[loc] - lo), minlength=ne)
    e_cnt, e_off = buf["e_cnt"].cpu().long(), buf["e_off"].cpu().long()
    ps, ro = buf["pair_slot"].cpu().long(), buf["row_of"].cpu().long()
    ok = torch.equal(e_cnt, want) and torch.equal(e_off, torch.cumsum(want, 0) - want)
    n = int(want.sum())
    ok &= torch.equal(ro[:n], ps[:n] // TOP_K)
    for el in range(ne):
        seg = ps[e_off[el]:e_off[el] + e_cnt[el]]
        ok &= bool((flat[seg] == el + lo).all())
    act = buf["act"].cpu().long()
    na = int((want > 0).sum())
    ok &= torch.equal(act[:na], torch.nonzero(want > 0).flatten()) and bool((act[na:] == -1).all())
    return ok


# ---------------------------------------------------------------- timing
def _bench(fn, flush, reps=30):
    """Median us of one CUDA-graph replay of fn after a cold-L2 flush (events around the replay)."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    ev = []
    for _ in range(reps):
        flush.zero_()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        ev.append((a, b))
    torch.cuda.synchronize()
    t = sorted(a.elapsed_time(b) * 1e3 for a, b in ev)
    del g
    return t[len(t) // 2]


GEMM1_CFGS = {  # bs -> (SK, NB, U) to time
    1: [(1, 1, 4), (2, 1, 8), (4, 1, 4), (4, 1, 8), (8, 1, 4), (8, 1, 8)],
    8: [(2, 1, 8), (4, 1, 4), (4, 1, 8), (8, 1, 8), (4, 2, 8)],
    16: [(2, 1, 8), (4, 1, 8), (2, 2, 8), (4, 2, 8), (8, 2, 4)],
    32: [(2, 2, 8), (4, 2, 8), (2, 4, 8), (4, 4, 4), (4, 4, 8)],
    128: [(1, 4, 8), (2, 4, 8), (1, 4, 4), (2, 2, 8)],
    256: [(1, 4, 8), (2, 4, 8), (1, 4, 4), (2, 2, 8)],
}


def _m1_diag(weights, state):
    from nvfp4 import dequantize
    device = weights["w13"].device
    lo, ne = LOCAL
    t0 = time.time()
    mod = _build()
    print(f"[m1] build {time.time() - t0:.0f}s", flush=True)
    t1 = time.time()
    v = _pack_v10(weights, lo, ne)
    torch.cuda.synchronize()
    print(f"[m1] pack {time.time() - t1:.1f}s  w13q {tuple(v['w13q'].shape)} w13s {tuple(v['w13s'].shape)}", flush=True)

    ok, lines = _test_decode(mod, v, weights, dequantize, device)
    print(f"[m1] decode {'PASS' if ok else 'FAIL'}: " + " | ".join(lines), flush=True)

    cache = {}
    route_ok = True
    worst_all = 0.0
    fails = []
    cases = [(1, "normal", 11), (4, "normal", 12), (8, "normal", 13), (16, "normal", 14), (32, "normal", 15),
             (33, "normal", 16), (128, "skewed", 17), (257, "normal", 18)]
    for bs, dist, seed in cases:
        x, ids, _ = _routing(bs, seed, dist, device)
        buf = _bufs(bs * TOP_K, ne, device)
        _route(mod, ids, lo, ne, buf)
        torch.cuda.synchronize()
        route_ok &= _test_route(buf, ids, lo, ne)
        ref = _ref_gemm1(x, ids, weights, dequantize, lo, ne, cache)
        cfgs = sorted({c for k in GEMM1_CFGS for c in GEMM1_CFGS[k]})
        for cfg in cfgs:
            out = torch.full((bs * TOP_K, 2 * I_DIM), float("nan"), dtype=torch.float32, device=device)
            _gemm1(mod, x, v, buf, out, cfg, ne)
            torch.cuda.synchronize()
            rel, worst = _check_gemm1(out, buf, ref, lo)
            worst_all = max(worst_all, worst)
            if not (rel < 1e-4 and worst < 1e-3):
                fails.append(f"bs{bs}{dist[0]} cfg{cfg} rel {rel:.2e} worst {worst:.2e}")
    del cache
    print(f"[m1] route {'PASS' if route_ok else 'FAIL'}", flush=True)
    print(f"[m1] gemm1 {'PASS' if not fails else 'FAIL'}: {len(cases)} routings x all configs, worst pair rel "
          f"{worst_all:.2e}" + ("" if not fails else " | " + "; ".join(fails[:8])), flush=True)

    flush = torch.empty(64 * 1024 * 1024, dtype=torch.float32, device=device)  # 256 MB > L2
    tiny = torch.zeros(1, device=device)
    print(f"[m1] time: empty graph {_bench(lambda: tiny.add_(1), flush):.1f}us (fixed cost, not subtracted)", flush=True)
    bank = state["bank"]
    for bs in (1, 8, 16, 32, 128, 256):
        x, ids, tw = _routing(bs, 9000 + bs, "normal", device)
        mk = bs * TOP_K
        buf = _bufs(mk, ne, device)
        flat = ids.view(-1)
        n_act = int(torch.unique(flat[(flat >= lo) & (flat < lo + ne)]).numel())
        mb = n_act * W13_BYTES / 1e6
        _route(mod, ids, lo, ne, buf)
        t_route = _bench(lambda: _route(mod, ids, lo, ne, buf), flush)
        out = torch.zeros((mk, 2 * I_DIM), dtype=torch.float32, device=device)
        res = []
        for cfg in GEMM1_CFGS[bs]:
            tt = _bench(lambda: _gemm1(mod, x, v, buf, out, cfg, ne), flush)
            res.append(f"{cfg[0]}/{cfg[1]}/{cfg[2]} {tt:.1f}us {mb / tt:.2f}")  # MB/us = TB/s
        local_ids = bank["expert_map"][ids].contiguous()
        bsm = _block_size_m(bs, bank["count"])
        sorted_ids, block_experts, n_padded = moe_align_block_size(local_ids, bsm, N_EXPERTS)
        cache1 = torch.empty((mk, 2 * I_DIM), dtype=torch.bfloat16, device=device)
        twc = tw.contiguous()

        def marlin_g1():
            moe_wna16_marlin_gemm(
                x, cache1, bank["w13"], None, bank["w13_s"], bank["w13_gs"], None, None, None, state["workspace"],
                sorted_ids, block_experts, n_padded, twc, top_k=TOP_K,
                size_m=bs, size_n=2 * I_DIM, size_k=H_DIM, **_marlin_common(bsm))
        t_mg1 = _bench(marlin_g1, flush)
        t_mall = _bench(lambda: _experts_marlin(x, twc, local_ids, state), flush)
        print(f"[m1] time bs{bs}: {n_act} experts, w13 {mb:.0f}MB | route {t_route:.1f}us | marlin gemm1 "
              f"{t_mg1:.1f}us ({mb / t_mg1:.2f}TB/s), marlin all {t_mall:.1f}us | v10 gemm1 SK/NB/U us TB/s: "
              + "; ".join(res), flush=True)
        del out, cache1
    del v, flush
    torch.cuda.empty_cache()
    print(f"[m1] done {time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- entry points
def prepare(weights):
    device = weights["w13"].device
    state = {
        "bank": _marlin_bank(weights, *LOCAL),
        "workspace": marlin_make_workspace(device, max_blocks_per_sm=4),
        "norm_w": (weights["post_norm_w"].float() + 1.0).to(torch.bfloat16),
    }
    torch.cuda.synchronize()
    try:
        _m1_diag(weights, state)
    except Exception:
        print("[m1] diag error:\n" + traceback.format_exc()[-3000:], flush=True)
    torch.cuda.synchronize()
    return state


def kernel_fn(data, state):
    x = data["hidden_states"].contiguous()
    local_ids = state["bank"]["expert_map"][data["topk_ids"].to(torch.int32)].contiguous()
    return _experts_marlin(x, data["topk_weights"], local_ids, state)
