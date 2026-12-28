# okc: problem=muse_decode_layer
"""One full decoder layer of Muse Spark Open on one H200, composed from judge-proven
components: split-K projection GEMMs + router (bf16_proj lineage), the fused gated
attention (attention_decode lineage), and SGLang's Marlin NVFP4 grouped experts
(moe_w4a16 v8 lineage). Glue in plain torch; cross-op fusion comes next."""

import types

import torch
import triton
import triton.language as tl

@triton.jit
def _gemv_splitk(
    X, W1, W2, OUT, P,
    N, NSTRIDE,
    K_SPAN: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr, SK: tl.constexpr,
    TWO_W: tl.constexpr, ATOMIC: tl.constexpr, NS: tl.constexpr,
):
    pid = tl.program_id(0)
    n_tiles = N // BN
    pid_n = pid % n_tiles
    pid_k = pid // n_tiles
    offs_n = pid_n * BN + tl.arange(0, BN)
    k0 = pid_k * K_SPAN

    acc = tl.zeros((BK, BN), dtype=tl.float32)
    if TWO_W:
        acc2 = tl.zeros((BK, BN), dtype=tl.float32)
    for kk in tl.range(0, K_SPAN, BK, num_stages=NS):
        kidx = k0 + kk + tl.arange(0, BK)
        w = tl.load(W1 + kidx[:, None] * NSTRIDE + offs_n[None, :],
                    eviction_policy="evict_first").to(tl.float32)
        xv = tl.load(X + kidx).to(tl.float32)
        acc += xv[:, None] * w
        if TWO_W:
            w2 = tl.load(W2 + kidx[:, None] * NSTRIDE + offs_n[None, :],
                         eviction_policy="evict_first").to(tl.float32)
            acc2 += xv[:, None] * w2
    val = tl.sum(acc, 0)
    if TWO_W:
        val += tl.sum(acc2, 0)
    if ATOMIC:
        tl.atomic_add(OUT + offs_n, val)
    elif SK == 1:
        tl.store(OUT + offs_n, val.to(OUT.dtype.element_ty))
    else:
        tl.store(P + pid_k * N + offs_n, val)


@triton.jit
def _mm_splitk(
    X, W1, W2, OUT, P,
    M, N, K, NSTRIDE,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    K_SPAN: tl.constexpr, SK: tl.constexpr, NPM: tl.constexpr,
    TWO_W: tl.constexpr, ATOMIC: tl.constexpr, NS: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = pid % NPM
    pid_n = pid // NPM
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mmask = offs_m < M

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    if TWO_W:
        acc2 = tl.zeros((BM, BN), dtype=tl.float32)
    k0 = pid_k * K_SPAN
    for kk in tl.range(0, K_SPAN, BK, num_stages=NS):
        offs_k = k0 + kk + tl.arange(0, BK)
        xt = tl.load(X + offs_m[:, None] * K + offs_k[None, :],
                     mask=mmask[:, None], other=0.0)
        wt = tl.load(W1 + offs_k[:, None] * NSTRIDE + offs_n[None, :],
                     eviction_policy="evict_first")
        acc = tl.dot(xt, wt, acc)
        if TWO_W:
            wt2 = tl.load(W2 + offs_k[:, None] * NSTRIDE + offs_n[None, :],
                          eviction_policy="evict_first")
            acc2 = tl.dot(xt, wt2, acc2)

    val = acc
    if TWO_W:
        val += acc2
    if ATOMIC:
        tl.atomic_add(OUT + offs_m[:, None] * N + offs_n[None, :], val,
                      mask=mmask[:, None])
    elif SK == 1:
        odtype = tl.float32 if TWO_W else tl.bfloat16
        tl.store(OUT + offs_m[:, None] * N + offs_n[None, :], val.to(odtype),
                 mask=mmask[:, None])
    else:
        tl.store(P + pid_k * (M * N) + offs_m[:, None] * N + offs_n[None, :],
                 val, mask=mmask[:, None])


@triton.jit
def _mm_tma(
    X, W1, W2, OUT, P,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    K_SPAN: tl.constexpr, SK: tl.constexpr, NPM: tl.constexpr,
    TWO_W: tl.constexpr, NS: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = pid % NPM
    pid_n = pid // NPM
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mmask = offs_m < M
    d1 = tl.make_tensor_descriptor(W1, shape=[K, N], strides=[N, 1],
                                   block_shape=[BK, BN])
    if TWO_W:
        d2 = tl.make_tensor_descriptor(W2, shape=[K, N], strides=[N, 1],
                                       block_shape=[BK, BN])
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    if TWO_W:
        acc2 = tl.zeros((BM, BN), dtype=tl.float32)
    k0 = pid_k * K_SPAN
    for kk in tl.range(0, K_SPAN, BK, num_stages=NS):
        offs_k = k0 + kk + tl.arange(0, BK)
        xt = tl.load(X + offs_m[:, None] * K + offs_k[None, :],
                     mask=mmask[:, None], other=0.0)
        wt = d1.load([k0 + kk, pid_n * BN])
        acc = tl.dot(xt, wt, acc)
        if TWO_W:
            wt2 = d2.load([k0 + kk, pid_n * BN])
            acc2 = tl.dot(xt, wt2, acc2)
    val = acc
    if TWO_W:
        val += acc2
    if SK == 1:
        odtype = tl.float32 if TWO_W else tl.bfloat16
        tl.store(OUT + offs_m[:, None] * N + offs_n[None, :], val.to(odtype),
                 mask=mmask[:, None])
    else:
        tl.store(P + pid_k * (M * N) + offs_m[:, None] * N + offs_n[None, :],
                 val, mask=mmask[:, None])


@triton.jit
def _gemv_row(
    X, W1, W2, OUT, P,
    N, K, K_SPAN: tl.constexpr,
    BK: tl.constexpr, BN: tl.constexpr,
    TWO_W: tl.constexpr, ATOMIC: tl.constexpr, NS: tl.constexpr,
):
    # W in native [N, K] row-major: long contiguous runs along K per row.
    pid = tl.program_id(0)
    pid_k = tl.program_id(1)
    n_tiles = N // BN
    pid_n = pid % n_tiles
    offs_n = (pid_n * BN + tl.arange(0, BN)).to(tl.int64)
    k0 = pid_k * K_SPAN
    acc = tl.zeros((BN,), dtype=tl.float32)
    if TWO_W:
        acc2 = tl.zeros((BN,), dtype=tl.float32)
    for kk in tl.range(0, K_SPAN, BK, num_stages=NS):
        kidx = (k0 + kk + tl.arange(0, BK)).to(tl.int64)
        xv = tl.load(X + kidx).to(tl.float32)
        w = tl.load(W1 + offs_n[:, None] * K + kidx[None, :],
                    eviction_policy="evict_first").to(tl.float32)
        acc += tl.sum(w * xv[None, :], 1)
        if TWO_W:
            w2 = tl.load(W2 + offs_n[:, None] * K + kidx[None, :],
                         eviction_policy="evict_first").to(tl.float32)
            acc2 += tl.sum(w2 * xv[None, :], 1)
    val = acc
    if TWO_W:
        val += acc2
    if ATOMIC:
        tl.atomic_add(OUT + offs_n, val)
    else:
        tl.store(P + pid_k * N + offs_n, val)


@triton.jit
def _router_gemv(
    X, WHI, WLO, OUT,
    K: tl.constexpr, N: tl.constexpr, BK: tl.constexpr,
):
    # one CTA per output column; whole-K stream, block reduce, fp32 out.
    n = tl.program_id(0)
    m = tl.program_id(1)
    acc = tl.zeros((BK,), dtype=tl.float32)
    for kk in range(0, K, BK):
        k = kk + tl.arange(0, BK)
        x = tl.load(X + m * K + k).to(tl.float32)
        whi = tl.load(WHI + n * K + k).to(tl.float32)
        wlo = tl.load(WLO + n * K + k).to(tl.float32)
        acc += x * (whi + wlo)
    tl.store(OUT + m * N + n, tl.sum(acc, 0))


@triton.jit
def _reduce_kernel(P, OUT, M, N, SK: tl.constexpr, BLOCK: tl.constexpr):
    pid_n = tl.program_id(0)
    row = tl.program_id(1)
    offs = pid_n * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    base = P + row * N + offs
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in tl.static_range(SK):
        acc += tl.load(base + s * (M * N), mask=mask, other=0.0)
    tl.store(OUT + row * N + offs, acc.to(OUT.dtype.element_ty), mask=mask)


LAYERS = {"qkv_gate": (2304, 8192), "o": (8192, 1024), "pooler": (4096, 8192),
          "unpooler": (8192, 4096), "router": (256, 8192)}


EPS = tl.constexpr(1e-5)
TARGET_CTAS = 2048
NEG = tl.constexpr(-1.0e38)
LOG2E = tl.constexpr(1.4426950408889634)

_ROPE = {}
ROPE_POSITIONS = 1 << 21


def _cos_sin(theta, d, device):
    """[2^21, d] float32 cos | sin, as SGLang's RotaryEmbedding builds it, cached per theta."""
    cache = _ROPE.get(theta)
    if cache is None:
        inv_freq = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float, device=device) / d))
        freqs = torch.einsum("i,j -> ij", torch.arange(ROPE_POSITIONS, dtype=torch.float, device=device), inv_freq)
        cache = _ROPE[theta] = torch.cat((freqs.cos(), freqs.sin()), dim=-1)
    return cache


@triton.jit
def _prep(
    QKV, POS, LOC, KSCALE, VSCALE, QOUT, KC, VC, ROPE_TAB,
    STRIDE_T, HQ, HKV, D: tl.constexpr, PAGE,
    QKF, ROPE: tl.constexpr, THETA,
    BMQ: tl.constexpr, BMK: tl.constexpr,
):
    t = tl.program_id(0)                    # token in [0, B*L)
    sl = tl.program_id(1)                   # slice: 0/1 = q halves, 2 = k + v
    pi = tl.load(POS + t).to(tl.int64)
    kscale = tl.load(KSCALE)
    vscale = tl.load(VSCALE)
    base = QKV + t * STRIDE_T
    d = tl.arange(0, D)[None, :]

    # RoPE on the full [1, D] grid: freq of channel j is theta^(-2*(j//2)/D);
    # rotating partner of channel j is j^1.  Each slice CTA reads its cos|sin
    # from the shared table row of its own position.
    cosd = tl.zeros((1, D), tl.float32)
    sind = cosd
    sgn = cosd
    if ROPE:
        # The [2^21, D] fp32 table is the reference's own cos|sin cache (built
        # once on host, dict-cached per theta, outside graph capture): row p
        # holds cos(p*freq_k) in columns [0, D/2) and sin(p*freq_k) in
        # [D/2, D), freq_k = theta^(-2k/D), so channel j reads column j//2
        # for cos and D/2 + j//2 for sin -- the exact fp32 values the judge's
        # reference consumes, with no libdevice trig or range reduction.
        row = ROPE_TAB + pi * D
        pair = d // 2
        cosd = tl.load(row + pair)
        sind = tl.load(row + D // 2 + pair)
        sgn = tl.where(d % 2 == 0, -1.0, 1.0)

    # ---- q: RMSNorm per head, x qk_scale, RoPE, stash bf16.
    # The token's HQ head-norms are split across two slice CTAs: sl 0 does
    # heads [0, qhalf), sl 1 [qhalf, HQ).  Per-row masks keep the math and
    # the QOUT addressing identical to the unsplit version (RMSNorm is per
    # row over D, so masking whole rows cannot perturb a kept row's norm).
    if sl != 2:
        qhalf = (HQ + 1) // 2
        rq = tl.arange(0, BMQ)[:, None]
        if sl == 0:
            mq = rq < qhalf
        else:
            mq = (rq >= qhalf) & (rq < HQ)
        q = tl.load(base + rq * D + d, mask=mq, other=0.0).to(tl.float32)
        q = q * tl.rsqrt(tl.sum(q * q, 1)[:, None] / D + EPS) * QKF
        if ROPE:
            q_rot = tl.load(base + rq * D + (d ^ 1), mask=mq, other=0.0).to(tl.float32)
            q_rot = q_rot * tl.rsqrt(tl.sum(q_rot * q_rot, 1)[:, None] / D + EPS) * QKF
            # normalized partner: same row norm, so recompute independently
            q = q * cosd + q_rot * sind * sgn
        tl.store(QOUT + t * HQ * D + rq * D + d, q.to(QOUT.dtype.element_ty), mask=mq)

    # ---- k: RMSNorm per kv head, RoPE, /kscale -> fp8 cache; v: raw /vscale -> fp8
    if sl == 2:
        rk = tl.arange(0, BMK)[:, None]
        mk = rk < HKV
        slot = tl.load(LOC + t).to(tl.int64)
        kbase = base + HQ * D + rk * D
        k = tl.load(kbase + d, mask=mk, other=0.0).to(tl.float32)
        kn = k * tl.rsqrt(tl.sum(k * k, 1)[:, None] / D + EPS)
        if ROPE:
            k_rot = tl.load(kbase + (d ^ 1), mask=mk, other=0.0).to(tl.float32)
            k_rot = k_rot * tl.rsqrt(tl.sum(k_rot * k_rot, 1)[:, None] / D + EPS)
            kn = kn * cosd + k_rot * sind * sgn
        tl.store(KC + slot * HKV * D + rk * D + d,
                 (kn / kscale).to(tl.float8e4nv), mask=mk)
        v = tl.load(base + (HQ + HKV) * D + rk * D + d, mask=mk, other=0.0).to(tl.float32)
        tl.store(VC + slot * HKV * D + rk * D + d, (v / vscale).to(tl.float8e4nv), mask=mk)


@triton.jit
def _epilogue_row(acc, l_i, GATE, OUT, row_id, row_ok, GSTRIDE, HQ, D: tl.constexpr):
    o = acc / l_i[:, None]
    o = o * tl.rsqrt(tl.sum(o * o, 1)[:, None] / D + EPS)
    d = tl.arange(0, D)
    # row_id = t * HQ + h is a per-head row; the gate has one HQ*D row per token,
    # strided inside qkv: token * GSTRIDE + head * D.
    tok = row_id // HQ
    g = tl.load(GATE + tok[:, None] * GSTRIDE + (row_id - tok * HQ)[:, None] * D + d[None, :],
                mask=row_ok[:, None], other=0.0).to(tl.float32)
    o = o * tl.sigmoid(g)
    tl.store(OUT + row_id[:, None] * D + d[None, :], o.to(tl.bfloat16),
             mask=row_ok[:, None])


@triton.jit
def _attn(
    QOUT, KC, VC, PT, POS, CSLEN, KSCALE, VSCALE, GATE,
    PM, PL, PACC, OUT,
    L, HQ, HKV, MAXP, PAGE, ROWS, GSTRIDE,
    T, WINDOW, SMS,
    GROUP: tl.constexpr, D: tl.constexpr, BN: tl.constexpr, BM: tl.constexpr,
    WRITE_OUT: tl.constexpr, PRECISE: tl.constexpr,
):
    split = tl.program_id(0)
    pid_bh = tl.program_id(1)               # b * HKV + h
    b = pid_bh // HKV
    h = pid_bh % HKV

    seqlen = tl.load(CSLEN + b)             # int32
    rows = tl.arange(0, BM)
    lrow = rows // GROUP
    grow = rows % GROUP
    row_ok = rows < L * GROUP
    row_id = tl.where(row_ok, (b * L + lrow) * HQ + h * GROUP + grow, 0)

    pos = tl.load(POS + b * L + lrow, mask=row_ok, other=0).to(tl.int32)
    # interior-test sentinels: padding rows must not lower the min nor raise
    # the max, hence separate loads with neutral `other` (pos keeps other=0).
    pos_min = tl.load(POS + b * L + lrow, mask=row_ok, other=1 << 30).to(tl.int32)
    pos_max = tl.load(POS + b * L + lrow, mask=row_ok, other=-1).to(tl.int32)
    min_pos = tl.min(pos_min, 0)
    max_pos = tl.max(pos_max, 0)
    d = tl.arange(0, D)
    q = tl.load(QOUT + row_id[:, None] * D + d[None, :],
                mask=row_ok[:, None], other=0.0)      # e4m3, as FA3 rounds queries

    m_i = tl.full((BM,), NEG, tl.float32)
    l_i = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, D), tl.float32)

    first = 0
    if WINDOW:
        first = tl.maximum(seqlen - WINDOW - L, 0) // BN
    n_tiles = tl.cdiv(seqlen, BN)
    kscale = tl.load(KSCALE)

    # page prefetch: next tile's page entries load while the current tile's
    # KV streams, collapsing the dependent page->KV latency chain.
    tp0 = split + first
    ts0 = tp0 * BN + tl.arange(0, BN)
    v0 = ts0 < seqlen
    pg_n = tl.maximum(tl.load(PT + b * MAXP + ts0 // PAGE, mask=v0, other=0), 0)
    for tile in range(split + first, n_tiles, T):
        ts = tile * BN + tl.arange(0, BN)
        valid = ts < seqlen
        pages, pg_n = pg_n, tl.maximum(
            tl.load(PT + b * MAXP + (tile + T) * BN // PAGE + tl.arange(0, BN) // PAGE,
                    mask=(tile + T) * BN + tl.arange(0, BN) < seqlen, other=0), 0)
        kr = pages * PAGE + ts % PAGE
        kt = tl.load(KC + kr[:, None] * (HKV * D) + h * D + d[None, :],
                     mask=valid[:, None], other=0.0)   # e4m3, dot in fp8
        # interior tiles: every key in [lo, lo+BN) is visible to every real
        # query row (causal: ts <= lo+BN-1 <= min_pos <= pos; window: lo >
        # max_pos-WINDOW >= pos-WINDOW; valid: lo+BN <= min_pos+1 <= seqlen),
        # so the vis compute + where are identity there and get elided.
        lo = tile * BN
        interior = lo + BN <= min_pos + 1
        if WINDOW:
            interior &= lo > max_pos - WINDOW
        if interior:
            sc = tl.dot(q, tl.trans(kt)) * (SMS * kscale * LOG2E)
        else:
            sc = tl.dot(q, tl.trans(kt)) * (SMS * kscale * LOG2E)
            vis = (ts[None, :] <= pos[:, None]) & valid[None, :]
            if WINDOW:
                vis &= ts[None, :] > pos[:, None] - WINDOW
            sc = tl.where(vis & row_ok[:, None], sc, NEG)
        m_new = tl.maximum(m_i, tl.max(sc, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(sc - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        if PRECISE:
            vt = tl.load(VC + kr[:, None] * (HKV * D) + h * D + d[None, :],
                         mask=valid[:, None], other=0.0).to(tl.float32)
            acc = acc * alpha[:, None] + tl.dot(p, vt, input_precision="ieee")
        else:
            vt = tl.load(VC + kr[:, None] * (HKV * D) + h * D + d[None, :],
                         mask=valid[:, None], other=0.0).to(tl.bfloat16)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), vt)
        m_i = m_new

    if WRITE_OUT:
        acc = acc * tl.load(VSCALE)
        _epilogue_row(acc, l_i, GATE, OUT, row_id, row_ok, GSTRIDE, HQ, D)
    else:
        tl.store(PM + split * ROWS + row_id, m_i, mask=row_ok)
        tl.store(PL + split * ROWS + row_id, l_i, mask=row_ok)
        tl.store(PACC + (split * ROWS + row_id)[:, None] * D + d[None, :],
                 (acc * tl.load(VSCALE)).to(tl.bfloat16), mask=row_ok[:, None])


@triton.jit
def _attn2(
    QOUT, KC, VC, PT, POS, CSLEN, KSCALE, VSCALE, GATE,
    PM, PL, PACC, OUT,
    L, HQ, HKV, MAXP, PAGE, ROWS, GSTRIDE,
    T, WINDOW, SMS,
    GROUP: tl.constexpr, D: tl.constexpr, BN: tl.constexpr, BM: tl.constexpr,
    WRITE_OUT: tl.constexpr, PRECISE: tl.constexpr,
):
    # head-fused twin of _attn: one CTA serves BOTH kv heads of a request, so
    # each K/V line (head0|head1, 2*D fp8 = one 128B line at D=64) is read
    # once by the CTA that needs both halves, and the page-table gather,
    # q load and loop overhead are paid once instead of per head.
    split = tl.program_id(0)
    b = tl.program_id(1)

    seqlen = tl.load(CSLEN + b)
    rows = tl.arange(0, BM)
    lrow = rows // GROUP
    grow = rows % GROUP
    row_ok = rows < L * GROUP
    tok = b * L + lrow
    row0 = tl.where(row_ok, tok * HQ + grow, 0)          # head 0 rows
    row1 = tl.where(row_ok, tok * HQ + GROUP + grow, 0)   # head 1 rows

    pos = tl.load(POS + tok, mask=row_ok, other=0).to(tl.int32)
    # interior-test sentinels: padding rows must not lower the min nor raise
    # the max, hence separate loads with neutral `other` (pos keeps other=0).
    pos_min = tl.load(POS + tok, mask=row_ok, other=1 << 30).to(tl.int32)
    pos_max = tl.load(POS + tok, mask=row_ok, other=-1).to(tl.int32)
    min_pos = tl.min(pos_min, 0)
    max_pos = tl.max(pos_max, 0)
    d = tl.arange(0, D)
    q0 = tl.load(QOUT + row0[:, None] * D + d[None, :],
                 mask=row_ok[:, None], other=0.0)
    q1 = tl.load(QOUT + row1[:, None] * D + d[None, :],
                 mask=row_ok[:, None], other=0.0)

    m0 = tl.full((BM,), NEG, tl.float32)
    l0 = tl.zeros((BM,), tl.float32)
    a0 = tl.zeros((BM, D), tl.float32)
    m1 = tl.full((BM,), NEG, tl.float32)
    l1 = tl.zeros((BM,), tl.float32)
    a1 = tl.zeros((BM, D), tl.float32)

    first = 0
    if WINDOW:
        first = tl.maximum(seqlen - WINDOW - L, 0) // BN
    n_tiles = tl.cdiv(seqlen, BN)
    kscale = tl.load(KSCALE)

    tp0 = split + first
    ts0 = tp0 * BN + tl.arange(0, BN)
    v0 = ts0 < seqlen
    pg_n = tl.maximum(tl.load(PT + b * MAXP + ts0 // PAGE, mask=v0, other=0), 0)
    for tile in range(split + first, n_tiles, T):
        ts = tile * BN + tl.arange(0, BN)
        valid = ts < seqlen
        pages, pg_n = pg_n, tl.maximum(
            tl.load(PT + b * MAXP + (tile + T) * BN // PAGE + tl.arange(0, BN) // PAGE,
                    mask=(tile + T) * BN + tl.arange(0, BN) < seqlen, other=0), 0)
        kr = pages * PAGE + ts % PAGE
        base = KC + kr[:, None] * (HKV * D)
        kt0 = tl.load(base + d[None, :], mask=valid[:, None], other=0.0)
        kt1 = tl.load(base + D + d[None, :], mask=valid[:, None], other=0.0)
        # interior tiles: every key in [lo, lo+BN) is visible to every real
        # query row (see _attn); both head chains share one branch, and vis
        # is computed once in the else, before both wheres.
        lo = tile * BN
        interior = lo + BN <= min_pos + 1
        if WINDOW:
            interior &= lo > max_pos - WINDOW
        if interior:
            sc = tl.dot(q0, tl.trans(kt0)) * (SMS * kscale * LOG2E)
            sc1 = tl.dot(q1, tl.trans(kt1)) * (SMS * kscale * LOG2E)
        else:
            sc = tl.dot(q0, tl.trans(kt0)) * (SMS * kscale * LOG2E)
            sc1 = tl.dot(q1, tl.trans(kt1)) * (SMS * kscale * LOG2E)
            vis = (ts[None, :] <= pos[:, None]) & valid[None, :]
            if WINDOW:
                vis &= ts[None, :] > pos[:, None] - WINDOW
            sc = tl.where(vis & row_ok[:, None], sc, NEG)
            sc1 = tl.where(vis & row_ok[:, None], sc1, NEG)
        m_new = tl.maximum(m0, tl.max(sc, 1))
        alpha = tl.exp2(m0 - m_new)
        p = tl.exp2(sc - m_new[:, None])
        l0 = l0 * alpha + tl.sum(p, 1)
        m1n = tl.maximum(m1, tl.max(sc1, 1))
        alpha1 = tl.exp2(m1 - m1n)
        p1 = tl.exp2(sc1 - m1n[:, None])
        l1 = l1 * alpha1 + tl.sum(p1, 1)
        if PRECISE:
            vt0 = tl.load(VC + kr[:, None] * (HKV * D) + d[None, :], mask=valid[:, None],
                          other=0.0).to(tl.float32)
            a0 = a0 * alpha[:, None] + tl.dot(p, vt0, input_precision="ieee")
            vt1 = tl.load(VC + kr[:, None] * (HKV * D) + D + d[None, :], mask=valid[:, None],
                          other=0.0).to(tl.float32)
            a1 = a1 * alpha1[:, None] + tl.dot(p1, vt1, input_precision="ieee")
        else:
            vt0 = tl.load(VC + kr[:, None] * (HKV * D) + d[None, :], mask=valid[:, None],
                          other=0.0).to(tl.bfloat16)
            a0 = a0 * alpha[:, None] + tl.dot(p.to(tl.bfloat16), vt0)
            vt1 = tl.load(VC + kr[:, None] * (HKV * D) + D + d[None, :], mask=valid[:, None],
                          other=0.0).to(tl.bfloat16)
            a1 = a1 * alpha1[:, None] + tl.dot(p1.to(tl.bfloat16), vt1)
        m0 = m_new
        m1 = m1n

    vs = tl.load(VSCALE)
    if WRITE_OUT:
        _epilogue_row(a0 * vs, l0, GATE, OUT, row0, row_ok, GSTRIDE, HQ, D)
        _epilogue_row(a1 * vs, l1, GATE, OUT, row1, row_ok, GSTRIDE, HQ, D)
    else:
        tl.store(PM + split * ROWS + row0, m0, mask=row_ok)
        tl.store(PL + split * ROWS + row0, l0, mask=row_ok)
        tl.store(PACC + (split * ROWS + row0)[:, None] * D + d[None, :],
                 (a0 * vs).to(tl.bfloat16), mask=row_ok[:, None])
        tl.store(PM + split * ROWS + row1, m1, mask=row_ok)
        tl.store(PL + split * ROWS + row1, l1, mask=row_ok)
        tl.store(PACC + (split * ROWS + row1)[:, None] * D + d[None, :],
                 (a1 * vs).to(tl.bfloat16), mask=row_ok[:, None])


@triton.jit
def _combine(
    PM, PL, PACC, GATE, OUT,
    ROWS, T, GSTRIDE, HQ, BTM: tl.constexpr, D: tl.constexpr,
):
    row = tl.program_id(0)
    d = tl.arange(0, D)
    t = tl.arange(0, BTM)
    tmask = t < T
    pm = tl.load(PM + t * ROWS + row, mask=tmask, other=NEG)
    m_g = tl.max(pm, 0)
    w = tl.exp2(pm - m_g)
    pl = tl.load(PL + t * ROWS + row, mask=tmask, other=0.0)
    l_tot = tl.sum(w * pl, 0)
    pa = tl.load(PACC + (t[:, None] * ROWS + row) * D + d[None, :],
                 mask=tmask[:, None], other=0.0).to(tl.float32)
    acc = tl.sum(pa * w[:, None], 0)
    o = acc / tl.maximum(l_tot, 1e-30)
    o = o * tl.rsqrt(tl.sum(o * o, 0) / D + EPS)
    tok = row // HQ
    g = tl.load(GATE + tok * GSTRIDE + (row - tok * HQ) * D + d).to(tl.float32)
    o = o * tl.sigmoid(g)
    tl.store(OUT + row * D + d, o.to(tl.bfloat16))




PROJ = {"qkv_gate": (2304, 8192), "o": (8192, 1024), "pooler": (4096, 8192),
        "unpooler": (8192, 4096)}


def _proj_conf(layer, m):
    """(kind, BM, BN, BK, SK, warps, stages) - winners measured on the judge."""
    if layer == "qkv_gate":
        if m == 1:
            return ("fma", 0, 128, 128, 8, 4, 3)
        if m <= 16:
            return ("dot", 16, 64, 128, 4, 4, 4)
        if m <= 32:
            return ("dot", 32, 128, 128, 4, 4, 4)
        return ("mm",)
    if layer == "o":
        if m <= 16:
            return ("dot", 16, 128, 128, 1, 4, 4)
        if m <= 32:
            return ("dot", 32, 64, 128, 1, 4, 4)
        return ("mm",)
    if layer == "pooler":
        if m == 1:
            return ("fma", 0, 64, 128, 16, 4, 3)
        if m <= 16:
            return ("dot", 16, 128, 128, 4, 4, 4)
        if m <= 32:
            return ("dot", 32, 128, 128, 4, 4, 4)
        return ("mm",)
    if m <= 8:
        return ("dotslice", 16, 64, 128, 8, 4, 3)
    if m <= 32:
        return ("dot", 32, 64, 128, 1, 4, 4)
    return ("mm",)


def proj_run(conf, x, state, layer, m, n, k):
    kind = conf[0]
    if kind == "mm":
        return torch.mm(x, state[layer])
    _, BM, BN, BK, SK, nw, ns = conf
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    part = (torch.empty((SK, m, n), dtype=torch.float32, device=x.device)
            if SK > 1 else out)
    if layer == "unpooler" and m <= 8:
        w1 = state["unpooler_slice"]
    else:
        w1 = state[layer]
    nstride = w1.shape[1]
    if kind == "fma":
        _gemv_splitk[((n // BN) * SK,)](
            x, w1, w1, out, part, n, nstride,
            K_SPAN=k // SK, BK=BK, BN=BN, SK=SK, TWO_W=False, ATOMIC=False, NS=ns,
            num_warps=nw, num_stages=ns)
    else:
        npm = triton.cdiv(m, BM)
        _mm_splitk[(npm * (n // BN), SK)](
            x, w1, w1, out, part, m, n, k, nstride,
            BM=BM, BN=BN, BK=BK, K_SPAN=k // SK, SK=SK, NPM=npm,
            TWO_W=False, ATOMIC=False, NS=ns,
            num_warps=nw, num_stages=ns)
    if SK > 1:
        BLOCK = 512 if n >= 512 else max(64, triton.next_power_of_2(n))
        _reduce_kernel[(triton.cdiv(n, BLOCK), m)](
            part, out, m, n, SK=SK, BLOCK=BLOCK, num_warps=4)
    return out



def attention_run(data, qkv_in, state):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    HQ, HKV, D = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    page = cfg["page_size"]
    window = cfg["window"]
    tokens = B * L
    group = HQ // HKV
    dev = qkv_in.device

    qkv = qkv_in.reshape(tokens, -1)
    BM = max(16, triton.next_power_of_2(L * group))
    rows = tokens * HQ

    qout = torch.empty((tokens, HQ, D), dtype=torch.float8_e4m3fn, device=dev)
    rope = window != 0 and cfg["rope_theta"] != 0
    _prep[(tokens, 3)](
        qkv, data["positions"], data["cache_loc"], data["k_scale"], data["v_scale"],
        qout, data["k_cache"], data["v_cache"],
        state["rope"] if rope else qout,
        qkv.shape[1], HQ, HKV, PAGE=page,
        D=D,
        QKF=cfg["qk_scale_factor"], ROPE=rope,
        THETA=(cfg["rope_theta"] or 1.0),
        BMQ=triton.next_power_of_2(HQ), BMK=triton.next_power_of_2(HKV),
        num_warps=4,
    )

    gate = qkv[:, (HQ + 2 * HKV) * D:]
    gstride = gate.stride(0)
    out = torch.empty((tokens, HQ * D), dtype=torch.bfloat16, device=dev)
    pt = data["page_table"]
    cap = pt.shape[1] * page
    eff = min(window + L, cap) if window else cap
    # BN=128 everywhere: at 4 warps the [64,128] verify score tile is 64
    # regs/thread (fits), and halving tile count halves the per-tile softmax
    # prologue and acc-rescale work that dominates verify-full
    BN = 128
    cap_tiles = triton.cdiv(eff, BN)
    # the old cap_tiles//4 cap left sliding verify at 8 splits (16-256 CTAs,
    # a fraction of the GPU); cap_tiles itself is small for a 2K window
    T = max(1, min(cap_tiles, TARGET_CTAS // (B * HKV), 128))
    # verify on sliding layers: when the base (B*HKV) grid times cap_tiles
    # exceeds ~2 waves of resident CTAs, every CTA runs a single tile and the
    # partial store + combine pass dominate; use fewer, longer splits there.
    if window and L >= 8 and B * HKV >= 64:
        T = min(T, max(2, 256 // (B * HKV)))
    write_out = T == 1

    if write_out:
        pm = pl = pacc = out
    else:
        pm = torch.empty((T, rows), dtype=torch.float32, device=dev)
        pl = torch.empty((T, rows), dtype=torch.float32, device=dev)
        pacc = torch.empty((T, rows, D), dtype=torch.bfloat16, device=dev)

    # head fusion doubles per-CTA register pressure: it wins only on the
    # batched verify-full shapes (+5% at B=16/32, jobs eb172a81/4771fbf6) and
    # loses 12-27% at B<=4 (verify-1-full) and on decode, so gate it there.
    if HKV == 2 and group >= 8 and L >= 8 and not window and B >= 8:
        _attn2[(T, B)](
            qout, data["k_cache"], data["v_cache"], pt, data["positions"],
            data["cache_seqlens"], data["k_scale"], data["v_scale"], gate,
            pm, pl, pacc, out,
            L, HQ, HKV, pt.shape[1], page, rows, gstride,
            T, window, cfg["sm_scale"],
            GROUP=group, D=D, BN=BN, BM=BM, WRITE_OUT=write_out, PRECISE=write_out,
            num_warps=4, num_stages=5 if BN <= 64 else 3,
        )
    else:
        _attn[(T, B * HKV)](
            qout, data["k_cache"], data["v_cache"], pt, data["positions"],
            data["cache_seqlens"], data["k_scale"], data["v_scale"], gate,
            pm, pl, pacc, out,
            L, HQ, HKV, pt.shape[1], page, rows, gstride,
            T, window, cfg["sm_scale"],
            GROUP=group, D=D, BN=BN, BM=BM, WRITE_OUT=write_out, PRECISE=write_out,
            num_warps=4, num_stages=5 if BN <= 64 else 3,
        )
    if not write_out:
        _combine[(rows,)](pm, pl, pacc, gate, out, rows, T, gstride, HQ,
                          BTM=max(2, triton.next_power_of_2(T)), D=D,
                          num_warps=2)
    return out


# ---- NVFP4 grouped experts via SGLang's Marlin path (moe v8 lineage) ----
from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import (
    fused_post_expert_norm_weighted_sum,
)
from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin
from sgl_kernel.scalar_type import scalar_types

N_EXPERTS = 256
TOP_K = 8
LOCAL_EXPERTS = 32
POST_NORM_EPS = 1e-8
BLOCK_SIZE_M_CANDIDATES = (8, 16, 32, 48, 64)


def _marlin_layer(weights):
    """The 32 local experts repacked into Marlin's shuffle (moe v8 _marlin_layer)."""
    layer = types.SimpleNamespace(
        quant_config=types.SimpleNamespace(group_size=16),
        moe_runner_config=types.SimpleNamespace(is_gated=True),
        intermediate_size_per_partition=weights["w13"].shape[1] // 2,
        params_dtype=torch.bfloat16,
        w13_weight=weights["w13"].contiguous(),
        w2_weight=weights["w2"].contiguous(),
        w13_weight_scale=weights["w13_sf"].contiguous(),
        w2_weight_scale=weights["w2_sf"].contiguous(),
        w13_weight_scale_2=weights["w13_gs"].contiguous(),
        w2_weight_scale_2=weights["w2_gs"].contiguous(),
    )
    prepare_moe_nvfp4_layer_for_marlin(layer)
    return layer


def _experts_marlin(x, topk_weights, slot_ids, state):
    """x [T, 4096] bf16, topk_weights [T, 8] fp32, slot_ids [T, 8] int32 local slot
    (0-31, -1 = another GPU's expert). Returns [T, 4096] bf16."""
    bank = state["bank"]
    num_tokens, size_k = x.shape
    size_n = bank["size_n"]
    gemm1_n = 2 * size_n
    topk_weights = topk_weights.to(torch.float32).contiguous()
    tot = num_tokens * TOP_K
    for block_size_m in BLOCK_SIZE_M_CANDIDATES:
        if tot / bank["count"] / block_size_m < 0.9:
            break
    sorted_ids, block_experts, n_padded = moe_align_block_size(
        slot_ids, block_size_m, N_EXPERTS)
    cache2 = state["cache2"][:tot]
    cache13 = state["cache13"][:tot * max(gemm1_n, size_k)]
    cache1 = cache13[: tot * gemm1_n].view(-1, gemm1_n)
    cache3 = cache13[: tot * size_k].view(-1, size_k)
    common = dict(moe_block_size=block_size_m, mul_topk_weights=False, is_ep=True,
                  b_q_type=scalar_types.float4_e2m1f, is_k_full=True, use_atomic_add=False,
                  use_fp32_reduce=True, is_zp_float=False)
    ws = state["workspace"]
    cache1 = moe_wna16_marlin_gemm(
        x, cache1, bank["w13"], None, bank["w13_s"], bank["w13_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=TOP_K,
        size_m=num_tokens, size_n=gemm1_n, size_k=size_k, **common)
    silu_and_mul(cache1.view(-1, gemm1_n), cache2, expert_ids=slot_ids.view(-1), expert_step=1)
    y = moe_wna16_marlin_gemm(
        cache2, cache3, bank["w2"], None, bank["w2_s"], bank["w2_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=1,
        size_m=tot, size_n=size_k, size_k=size_n, **common).view(num_tokens, TOP_K, size_k)
    return fused_post_expert_norm_weighted_sum(
        y, topk_weights, norm_weight=state["norm_w"], eps=POST_NORM_EPS, weight_first=True,
        slot_expert_ids=slot_ids)

@triton.jit
def _bnd1(AO, STREAM, GATE, PNW, S1, H32, HB,
          H: tl.constexpr, CH: tl.constexpr, WRITE32: tl.constexpr,
          EPSA: tl.constexpr, EPSB: tl.constexpr):
    # post-attention boundary, one row per CTA (SGLang FusedPostNormResidualPreNorm):
    # ao_n = rms(ao, 1e-8) over the full 8192 row; s1 = alpha*s + beta*ao_n
    # (alpha/beta per-channel from gate); h32 = rms(s1, 1e-5) * (1 + pre_ffn_norm);
    # h = bf16(h32). Chunked over H to stay in registers; AO re-reads hit L2.
    row = tl.program_id(0)
    ssq_ao = 0.0
    for c in tl.static_range(H // CH):
        d = c * CH + tl.arange(0, CH)
        ao = tl.load(AO + row * H + d).to(tl.float32)
        ssq_ao += tl.sum(ao * ao, 0)
    r_ao = tl.rsqrt(ssq_ao / H + EPSA)
    ssq = 0.0
    for c in tl.static_range(H // CH):
        d = c * CH + tl.arange(0, CH)
        ao_n = tl.load(AO + row * H + d).to(tl.float32) * r_ao
        gate = tl.load(GATE + d).to(tl.float32)
        w = gate / 0.3
        beta = tl.sigmoid(w)
        alpha = tl.sqrt(tl.maximum(tl.sigmoid(-w) * (1.0 + beta), 1e-3))
        s = tl.load(STREAM + row * H + d)
        s1 = alpha * s + beta * ao_n
        tl.store(S1 + row * H + d, s1)
        ssq += tl.sum(s1 * s1, 0)
    r = tl.rsqrt(ssq / H + EPSB)
    for c in tl.static_range(H // CH):
        d = c * CH + tl.arange(0, CH)
        s1 = tl.load(S1 + row * H + d)
        pnw = tl.load(PNW + d).to(tl.float32)
        h32 = s1 * r * (1.0 + pnw)
        if WRITE32:
            tl.store(H32 + row * H + d, h32)
        tl.store(HB + row * H + d, h32.to(tl.bfloat16))


@triton.jit
def _bnd2(UNPO, S1, POST_NW, GATE2, NEXT_NW, S2, HID,
          Q: tl.constexpr, H: tl.constexpr, CH: tl.constexpr,
          SLICED: tl.constexpr, EPSA: tl.constexpr, EPSB: tl.constexpr):
    # post-FFN boundary, one row per CTA: f = pad(unpo) * (1 + post_ffn_norm);
    # f2 = rms(f, 1e-8); s2 = alpha2*s1 + beta2*f2; hid = bf16(rms(s2, 1e-5)*(1+next_norm)).
    row = tl.program_id(0)
    ssq = 0.0
    for c in tl.static_range(H // CH):
        d = c * CH + tl.arange(0, CH)
        if SLICED:
            f = tl.load(UNPO + row * Q + d, mask=d < Q, other=0.0).to(tl.float32)
        else:
            f = tl.load(UNPO + row * H + d).to(tl.float32)
        f = f * (1.0 + tl.load(POST_NW + d).to(tl.float32))
        ssq += tl.sum(f * f, 0)
    rf = tl.rsqrt(ssq / H + EPSA)
    ssq2 = 0.0
    for c in tl.static_range(H // CH):
        d = c * CH + tl.arange(0, CH)
        if SLICED:
            f = tl.load(UNPO + row * Q + d, mask=d < Q, other=0.0).to(tl.float32)
        else:
            f = tl.load(UNPO + row * H + d).to(tl.float32)
        gate = tl.load(GATE2 + d).to(tl.float32)
        w = gate / 0.3
        beta = tl.sigmoid(w)
        alpha = tl.sqrt(tl.maximum(tl.sigmoid(-w) * (1.0 + beta), 1e-3))
        f2 = f * (1.0 + tl.load(POST_NW + d).to(tl.float32)) * rf
        s1 = tl.load(S1 + row * H + d)
        s2 = alpha * s1 + beta * f2
        tl.store(S2 + row * H + d, s2)
        ssq2 += tl.sum(s2 * s2, 0)
    rh = tl.rsqrt(ssq2 / H + EPSB)
    for c in tl.static_range(H // CH):
        d = c * CH + tl.arange(0, CH)
        s2 = tl.load(S2 + row * H + d)
        hid = s2 * rh * (1.0 + tl.load(NEXT_NW + d).to(tl.float32))
        tl.store(HID + row * H + d, hid.to(tl.bfloat16))

@triton.jit
def _route_top8(ROUT, BIAS, LOCSTART, IDS, SLOT, TOPW,
                N: tl.constexpr, K: tl.constexpr, MUL: tl.constexpr):
    # fused routing, one row per CTA (SGLang FusedMuseSparkRouting + expert map):
    # biased = sigmoid(rout * MUL) + bias; top-8 by biased score (first index on
    # ties, as torch.topk); weights = unbiased score renormalized; slot = the
    # local expert index (-1 = another GPU's expert).
    row = tl.program_id(0)
    n = tl.arange(0, N)
    logits = tl.load(ROUT + row * N + n)
    scores = tl.sigmoid(logits * MUL)
    biased = scores + tl.load(BIAS + n)
    ls = tl.load(LOCSTART)
    kk = tl.arange(0, K)
    ids_v = tl.zeros((K,), tl.int32)
    slot_v = tl.zeros((K,), tl.int32)
    pick_v = tl.zeros((K,), tl.float32)
    ssum = 0.0
    for k in tl.static_range(K):
        idx = tl.argmax(biased, 0)
        pick = tl.sum(tl.where(n == idx, scores, 0.0), 0)
        ssum += pick
        glob = idx.to(tl.int32)
        loc = glob - ls
        loc = tl.where(loc < 0, loc + 256, loc)
        sel = kk == k
        ids_v = tl.where(sel, glob, ids_v)
        slot_v = tl.where(sel, tl.where(loc < 32, loc, -1), slot_v)
        pick_v = tl.where(sel, pick, pick_v)
        biased = tl.where(n == idx, -1.0e38, biased)
    tl.store(IDS + row * K + kk, ids_v)
    tl.store(SLOT + row * K + kk, slot_v)
    tl.store(TOPW + row * K + kk, pick_v / (ssum + 1e-15))

@triton.jit
def _pnorm(PO, NW, OUT, N: tl.constexpr, EPS: tl.constexpr):
    # pre-expert norm, one row per CTA: rms(pooler_out, 1e-5) * (1 + w) -> bf16
    row = tl.program_id(0)
    d = tl.arange(0, N)
    x = tl.load(PO + row * N + d).to(tl.float32)
    x = x * tl.rsqrt(tl.sum(x * x, 0) / N + EPS) * (1.0 + tl.load(NW + d).to(tl.float32))
    tl.store(OUT + row * N + d, x.to(tl.bfloat16))


def _rms_t(x, eps):
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)


def _resid_gate(gate):
    w = gate.float() / 0.3
    beta = torch.sigmoid(w)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=1e-3))
    return alpha, beta


import time
import traceback

# ==================== moe/v10/layout.py ====================
KB = 64        # K per warp block: 4 mma k16 steps
STRIP = 16     # rows per warp block: one mma M
GROUP = 16     # NVFP4 scale group along K
RT_DEFAULT = 128

SCALE_BIAS = 2.0 ** 118   # S = bf16(e4m3 * 2^118); a = (e2m1 * 2^-126) * S = e2m1 * scale * 2^-8
OUT_BIAS = 2.0 ** 8       # the epilogue's factor on top of the global scale


def lane_maps(device=None):
    """(row in strip, k in block), each int64 [32 lanes, 4 words, 8 nibbles]."""
    lane = torch.arange(32, device=device).view(32, 1, 1)
    j = torch.arange(4, device=device).view(1, 4, 1)
    q = torch.arange(8, device=device).view(1, 1, 8)
    g, t = lane // 4, lane % 4
    p, e = q % 4, q // 4
    row = g + 8 * (p % 2)
    k = 16 * t + 4 * j + 2 * (p // 2) + e
    return row.expand(32, 4, 8).contiguous(), k.expand(32, 4, 8).contiguous()


def gate_up_perm(inter: int, device=None) -> torch.Tensor:
    """Row order for w13 [2*inter, ...]: per strip, 8 gate rows then the matching 8 up rows."""
    gate = torch.arange(inter, device=device).view(inter // 8, 8)
    return torch.cat((gate, gate + inter), 1).flatten()


def unpack_codes(packed: torch.Tensor) -> torch.Tensor:
    """uint8 [..., K/2] -> uint8 [..., K] of 4-bit codes (element 2i = low nibble)."""
    p = packed.view(torch.uint8)
    return torch.stack((p & 0x0F, p >> 4), dim=-1).flatten(-2)


def pack_codes(codes: torch.Tensor) -> torch.Tensor:
    """Inverse of unpack_codes."""
    return codes[..., 0::2] | (codes[..., 1::2] << 4)


def _check(n, k, rt):
    if rt % STRIP or n % rt or k % (4 * KB):
        raise ValueError(f"shape [{n}, {k}] does not tile by rows {rt} and 4 k-blocks of {KB}")


def _quad_rows(device=None):
    """[8 g, 2 h] -> row g + 8h."""
    return torch.arange(8, device=device).view(8, 1) + 8 * torch.arange(2, device=device).view(1, 2)


def pack_expert(packed: torch.Tensor, sf: torch.Tensor, rt: int = RT_DEFAULT, perm: torch.Tensor | None = None):
    """One expert: packed uint8 [N, K/2], sf e4m3 [N, K/16] -> (wq, sq) as in the module doc.
    perm reorders the rows first (gate_up_perm for w13)."""
    sfb = sf.view(torch.uint8)
    if perm is not None:
        packed, sfb = packed[perm], sfb[perm]
    n, k = packed.shape[0], packed.shape[1] * 2
    _check(n, k, rt)
    s = rt // STRIP
    codes = unpack_codes(packed).view(n // rt, s, STRIP, k // KB, KB).permute(0, 3, 1, 2, 4)
    row, kk = lane_maps(packed.device)
    frag = codes[:, :, :, row, kk]                       # [T, KBn, S, 32, 4, 8]
    wq = pack_codes(frag).reshape(n // rt, k // KB, s, 32, 16).contiguous()
    c = k // (4 * KB)
    sv = sfb.reshape(n // rt, s, STRIP, c, 4, 4)                      # [T, S, row, c, b, t]: group 16c + 4b + t
    sq = sv[:, :, _quad_rows(packed.device)]                          # [T, S, g, h, c, b, t]
    sq = sq.permute(0, 4, 1, 2, 6, 3, 5).reshape(n // rt, c, s, 32, 8).contiguous()
    return wq, sq


def unpack_expert(wq: torch.Tensor, sq: torch.Tensor, perm: torch.Tensor | None = None):
    """Inverse of pack_expert: (packed uint8 [N, K/2], sf uint8 [N, K/16]) in the original row order."""
    nt, kbn, s = wq.shape[:3]
    rt, n, k = s * STRIP, nt * s * STRIP, kbn * KB
    row, kk = lane_maps(wq.device)
    codes = torch.empty((nt, kbn, s, STRIP, KB), dtype=torch.uint8, device=wq.device)
    codes[:, :, :, row, kk] = unpack_codes(wq).view(nt, kbn, s, 32, 4, 8)
    packed = pack_codes(codes.permute(0, 2, 3, 1, 4).reshape(n, k))
    c = kbn // 4
    sv = torch.empty((nt, s, STRIP, c, 4, 4), dtype=torch.uint8, device=wq.device)
    sv[:, :, _quad_rows(wq.device)] = sq.view(nt, c, s, 8, 4, 2, 4).permute(0, 2, 3, 5, 1, 6, 4)
    sfb = sv.reshape(n, k // GROUP)
    if perm is not None:
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(perm.numel(), device=perm.device)
        packed, sfb = packed[inv], sfb[inv]
    assert rt * nt == n
    return packed.contiguous(), sfb.contiguous()


def pack_experts(w: torch.Tensor, sf: torch.Tensor, experts, rt: int = RT_DEFAULT, gate_up: bool = False):
    """Pack the given experts of w uint8 [E, N, K/2] / sf [E, N, K/16], one at a time to bound
    temporaries. Returns (wq [len, ...], sq [len, ...])."""
    perm = gate_up_perm(w.shape[1] // 2, w.device) if gate_up else None
    qs, ss = [], []
    for e in experts:
        a, b = pack_expert(w[e], sf[e], rt, perm)
        qs.append(a)
        ss.append(b)
    return torch.stack(qs), torch.stack(ss)


# ==================== moe/v10/cuda_src.py ====================
CUDA_SRC = r'''
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>
#include <stdint.h>

typedef __nv_bfloat16 bf16;

__device__ __forceinline__ uint4 ld_stream(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint2 ld_stream2(const uint2* p) {
  uint2 r;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
  return r;
}
__device__ __forceinline__ void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// a * b per bf16 half, as fma with a -0 addend (exact here: the products fit bf16)
__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(0x80008000u));
  return r;
}
// e4m3 byte -> bf16x2 {S, S}, S = e4m3 * 2^118 (exact)
__device__ __forceinline__ uint32_t scale2(uint32_t byte) {
  __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)(byte & 0xFFu), __NV_E4M3);
  float f = __half2float(__half(hr)) * __int_as_float(0x7A800000);  // 2^118
  uint32_t u = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(f));
  return u | (u << 16);
}
// e2m1 pair p of word w (nibbles p and p+4) -> bf16x2 e2m1 * 2^-126
__device__ __forceinline__ uint32_t e2m1x2(uint32_t w, int p) {
  uint32_t x = w >> (4 * p);
  return ((x & 0x00070007u) << 6) | ((x & 0x00080008u) << 12);
}
// one word = the 4 A registers of one mma; S0 / S1 = scales of rows g / g + 8
__device__ __forceinline__ void decode_word(uint32_t w, uint32_t S0, uint32_t S1, uint32_t (&a)[4]) {
  a[0] = bmul2(e2m1x2(w, 0), S0);
  a[1] = bmul2(e2m1x2(w, 1), S1);
  a[2] = bmul2(e2m1x2(w, 2), S0);
  a[3] = bmul2(e2m1x2(w, 3), S1);
}

__global__ void route_kernel(const int* __restrict__ ids, int MK, int lo, int ne, int* __restrict__ row_of,
                             int* __restrict__ pair_slot, int* __restrict__ e_cnt, int* __restrict__ e_off,
                             int* __restrict__ act, int* __restrict__ pos_of) {
  __shared__ int cnt[64], off[64], fill[64];
  const int tid = threadIdx.x;
  if (tid < 64) { cnt[tid] = 0; fill[tid] = 0; }
  __syncthreads();
  for (int i = tid; i < MK; i += blockDim.x) {
    int e = ids[i] - lo;
    if (e >= 0 && e < ne) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  if (tid == 0) {
    int o = 0, a = 0;
    for (int e = 0; e < ne; e++) {
      off[e] = o; e_off[e] = o; e_cnt[e] = cnt[e];
      if (cnt[e] > 0) act[a++] = e;
      o += cnt[e];
    }
    for (int s = a; s < ne; s++) act[s] = -1;
  }
  __syncthreads();
  for (int i = tid; i < MK; i += blockDim.x) {
    int e = ids[i] - lo;
    int pos = -1;
    if (e >= 0 && e < ne) {
      pos = off[e] + atomicAdd(&fill[e], 1);
      row_of[pos] = i / 8;
      pair_slot[pos] = i;
    }
    if (pos_of) pos_of[i] = pos;
  }
}

// inter[p] = bf16(silu(h[p, :I]) * h[p, I:]) for the pairs that exist
__global__ void act_kernel(const float* __restrict__ h, bf16* __restrict__ o, const int* __restrict__ e_cnt,
                           const int* __restrict__ e_off, int ne, int I) {
  const int total = e_off[ne - 1] + e_cnt[ne - 1];
  for (int p = blockIdx.x; p < total; p += gridDim.x) {
    const float4* hg = (const float4*)(h + (size_t)p * 2 * I);
    const float4* hu = (const float4*)(h + (size_t)p * 2 * I + I);
    __nv_bfloat162* op = (__nv_bfloat162*)(o + (size_t)p * I);
    for (int c = threadIdx.x; c < I / 4; c += blockDim.x) {
      float4 g = hg[c], u = hu[c];
      float r0 = g.x / (1.f + expf(-g.x)) * u.x, r1 = g.y / (1.f + expf(-g.y)) * u.y;
      float r2 = g.z / (1.f + expf(-g.z)) * u.z, r3 = g.w / (1.f + expf(-g.w)) * u.w;
      op[2 * c] = __floats2bfloat162_rn(r0, r1);
      op[2 * c + 1] = __floats2bfloat162_rn(r2, r3);
    }
  }
}

// out[t] = sum over t's local slots of tw * rmsnorm(bf16(y[p] * nw)); one CTA (256 thr) per token, H = 4096
__global__ void __launch_bounds__(256) norm_kernel(const float* __restrict__ y, const int* __restrict__ pos_of,
                                                   const float* __restrict__ tw, const bf16* __restrict__ nw,
                                                   bf16* __restrict__ out, int H, float eps) {
  const int t = blockIdx.x, tid = threadIdx.x;
  __shared__ float red[8];
  float w[16], acc[16];
#pragma unroll
  for (int k = 0; k < 4; k++)
#pragma unroll
    for (int q = 0; q < 4; q++) {
      w[k * 4 + q] = __bfloat162float(nw[k * 1024 + tid * 4 + q]);
      acc[k * 4 + q] = 0.f;
    }
  for (int s = 0; s < 8; s++) {
    const int p = pos_of[t * 8 + s];
    if (p < 0) continue;
    float z[16], ss = 0.f;
#pragma unroll
    for (int k = 0; k < 4; k++) {
      float4 v = *(const float4*)(y + (size_t)p * H + k * 1024 + tid * 4);
      float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int q = 0; q < 4; q++) {
        float zz = __bfloat162float(__float2bfloat16_rn(vv[q] * w[k * 4 + q]));
        z[k * 4 + q] = zz;
        ss += zz * zz;
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    __syncthreads();
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) tot += red[i];
    const float r = rsqrtf(tot / H + eps) * tw[t * 8 + s];
#pragma unroll
    for (int i = 0; i < 16; i++) acc[i] += z[i] * r;
  }
#pragma unroll
  for (int k = 0; k < 4; k++) {
    __nv_bfloat162* op = (__nv_bfloat162*)(out + (size_t)t * H + k * 1024 + tid * 4);
    op[0] = __floats2bfloat162_rn(acc[k * 4], acc[k * 4 + 1]);
    op[1] = __floats2bfloat162_rn(acc[k * 4 + 2], acc[k * 4 + 3]);
  }
}

template <int NB, int U, bool GU, bool ATOMIC, int MB = 2, bool ACT = false>
__global__ void __launch_bounds__(256, MB)
moe_gemm_kernel(const bf16* __restrict__ xin, const uint4* __restrict__ wq, const uint2* __restrict__ sq,
                const float* __restrict__ gs, const int* __restrict__ row_of, const int* __restrict__ e_off,
                const int* __restrict__ e_cnt, const int* __restrict__ act, float* __restrict__ out,
                int K, int N, int SK, bf16* __restrict__ act_out = nullptr) {
  static_assert(!ACT || (GU && !ATOMIC), "fused silu needs the gate/up layout and a whole K");
  static_assert(U % 4 == 0, "U must cover whole scale groups");
  const int e = act[blockIdx.y];
  if (e < 0) return;
  const int cnt = e_cnt[e], off = e_off[e];
  const int lane = threadIdx.x & 31, s = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int T = N / 128, KBn = K / 64;
  const int tile = blockIdx.x / SK, ks = blockIdx.x % SK;
  const int KBS = KBn / SK, kb0 = ks * KBS;
  // weights: [e][tile][kb][strip 8][lane 32] uint4; scales: [e][tile][kb/4][strip 8][lane 32] uint2
  const uint4* wp = wq + ((((size_t)e * T + tile) * KBn + kb0) * 8 + s) * 32 + lane;
  const uint2* sp = sq + ((((size_t)e * T + tile) * (KBn / 4) + kb0 / 4) * 8 + s) * 32 + lane;
  const float osc = gs[e] * 256.f;

  for (int c0 = 0; c0 < cnt; c0 += 8 * NB) {
    const bf16* xr[NB];
#pragma unroll
    for (int nb = 0; nb < NB; nb++) {
      int idx = min(c0 + nb * 8 + g, cnt - 1);
      xr[nb] = xin + (size_t)row_of[off + idx] * K + kb0 * 64 + 16 * t;
    }
    float acc[NB][4];
#pragma unroll
    for (int nb = 0; nb < NB; nb++) acc[nb][0] = acc[nb][1] = acc[nb][2] = acc[nb][3] = 0.f;

    uint4 a[U];
    uint2 sc[U / 4];
#pragma unroll
    for (int u = 0; u < U; u++) a[u] = ld_stream(wp + (size_t)u * 256);
#pragma unroll
    for (int v = 0; v < U / 4; v++) sc[v] = ld_stream2(sp + (size_t)v * 256);

    for (int i = 0; i < KBS; i += U) {
      uint4 na[U];
      uint2 nsc[U / 4];
      const bool more = i + U < KBS;
      if (more) {
#pragma unroll
        for (int u = 0; u < U; u++) na[u] = ld_stream(wp + (size_t)(i + U + u) * 256);
#pragma unroll
        for (int v = 0; v < U / 4; v++) nsc[v] = ld_stream2(sp + (size_t)((i + U) / 4 + v) * 256);
      }
#pragma unroll
      for (int u = 0; u < U; u++) {
        const int b = u & 3;
        const uint32_t S0 = scale2(sc[u >> 2].x >> (8 * b));
        const uint32_t S1 = scale2(sc[u >> 2].y >> (8 * b));
        uint32_t xw[NB][8];
#pragma unroll
        for (int nb = 0; nb < NB; nb++) {
          const uint4* xp = (const uint4*)(xr[nb] + (i + u) * 64);
          uint4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
          xw[nb][0] = x0.x; xw[nb][1] = x0.y; xw[nb][2] = x0.z; xw[nb][3] = x0.w;
          xw[nb][4] = x1.x; xw[nb][5] = x1.y; xw[nb][6] = x1.z; xw[nb][7] = x1.w;
        }
        const uint32_t w[4] = {a[u].x, a[u].y, a[u].z, a[u].w};
#pragma unroll
        for (int j = 0; j < 4; j++) {
          uint32_t A[4];
          decode_word(w[j], S0, S1, A);
#pragma unroll
          for (int nb = 0; nb < NB; nb++) mma16816(acc[nb], A[0], A[1], A[2], A[3], xw[nb][2 * j], xw[nb][2 * j + 1]);
        }
      }
      if (more) {
#pragma unroll
        for (int u = 0; u < U; u++) a[u] = na[u];
#pragma unroll
        for (int v = 0; v < U / 4; v++) sc[v] = nsc[v];
      }
    }

    // C fragment: q = 0, 1 -> row g, token 2t + q; q = 2, 3 -> row g + 8, token 2t + q - 2
    if (ACT) {
      // rows g / g + 8 are gate / up of unit (tile*8 + s)*8 + g: write bf16(silu(gate) * up) directly
      const int unit = (tile * 8 + s) * 8 + g, I = N / 2;
#pragma unroll
      for (int nb = 0; nb < NB; nb++) {
#pragma unroll
        for (int q = 0; q < 2; q++) {
          const int idx = c0 + nb * 8 + 2 * t + q;
          if (idx >= cnt) continue;
          const float gt = acc[nb][q] * osc, up = acc[nb][q + 2] * osc;
          act_out[(size_t)(off + idx) * I + unit] = __float2bfloat16_rn(gt / (1.f + expf(-gt)) * up);
        }
      }
      continue;
    }
#pragma unroll
    for (int nb = 0; nb < NB; nb++) {
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const int idx = c0 + nb * 8 + 2 * t + (q & 1);
        if (idx >= cnt) continue;
        int col;
        if (GU) {
          const int unit = (tile * 8 + s) * 8 + g;
          col = (q < 2) ? unit : (N / 2 + unit);
        } else {
          col = tile * 128 + s * 16 + g + (q >> 1) * 8;
        }
        float* o = out + (size_t)(off + idx) * N + col;
        const float v = acc[nb][q] * osc;
        if (ATOMIC) atomicAdd(o, v); else *o = v;
      }
    }
  }
}

// out bf16 [T, KBn, 8, 32, 4 words, 4 pairs, 2] = the A registers moe_gemm decodes (one expert)
__global__ void decode_dump_kernel(const uint4* __restrict__ wq, const uint2* __restrict__ sq,
                                   uint32_t* __restrict__ out, int T, int KBn) {
  const long long n = (long long)T * KBn * 8 * 32;
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
    const int lane = (int)(i % 32), s = (int)((i / 32) % 8), kb = (int)((i / 256) % KBn), tile = (int)(i / (256LL * KBn));
    const uint4 a = wq[i];
    const uint2 sc = sq[(((size_t)tile * (KBn / 4) + kb / 4) * 8 + s) * 32 + lane];
    const int b = kb & 3;
    const uint32_t S0 = scale2(sc.x >> (8 * b)), S1 = scale2(sc.y >> (8 * b));
    const uint32_t w[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
    for (int j = 0; j < 4; j++) {
      uint32_t A[4];
      decode_word(w[j], S0, S1, A);
#pragma unroll
      for (int p = 0; p < 4; p++) out[i * 16 + j * 4 + p] = A[p];
    }
  }
}

void route(torch::Tensor ids, int64_t lo, int64_t ne, torch::Tensor row_of, torch::Tensor pair_slot,
           torch::Tensor e_cnt, torch::Tensor e_off, torch::Tensor act) {
  TORCH_CHECK(ne <= 64, "route: at most 64 local experts");
  route_kernel<<<1, 1024, 0, c10::cuda::getCurrentCUDAStream()>>>(
      (const int*)ids.data_ptr(), (int)ids.numel(), (int)lo, (int)ne, (int*)row_of.data_ptr(),
      (int*)pair_slot.data_ptr(), (int*)e_cnt.data_ptr(), (int*)e_off.data_ptr(), (int*)act.data_ptr(), nullptr);
}

void moe_route2(torch::Tensor ids, int64_t lo, int64_t ne, torch::Tensor row_of, torch::Tensor pair_slot,
            torch::Tensor e_cnt, torch::Tensor e_off, torch::Tensor act, torch::Tensor pos_of) {
  TORCH_CHECK(ne <= 64, "route: at most 64 local experts");
  route_kernel<<<1, 1024, 0, c10::cuda::getCurrentCUDAStream()>>>(
      (const int*)ids.data_ptr(), (int)ids.numel(), (int)lo, (int)ne, (int*)row_of.data_ptr(),
      (int*)pair_slot.data_ptr(), (int*)e_cnt.data_ptr(), (int*)e_off.data_ptr(), (int*)act.data_ptr(),
      (int*)pos_of.data_ptr());
}

void moe_act(torch::Tensor h, torch::Tensor o, torch::Tensor e_cnt, torch::Tensor e_off, int64_t ne, int64_t I) {
  const int grid = (int)std::min<int64_t>(std::max<int64_t>(o.size(0), 1), 1024);
  act_kernel<<<grid, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
      (const float*)h.data_ptr(), (bf16*)o.data_ptr(), (const int*)e_cnt.data_ptr(), (const int*)e_off.data_ptr(),
      (int)ne, (int)I);
}

void moe_norm(torch::Tensor y, torch::Tensor pos_of, torch::Tensor tw, torch::Tensor nw, torch::Tensor out, double eps) {
  TORCH_CHECK(out.size(1) == 4096, "norm: H must be 4096");
  norm_kernel<<<(int)out.size(0), 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
      (const float*)y.data_ptr(), (const int*)pos_of.data_ptr(), (const float*)tw.data_ptr(),
      (const bf16*)nw.data_ptr(), (bf16*)out.data_ptr(), 4096, (float)eps);
}

template <int NB, int U, bool GU, bool AT, int MB = 2, bool ACT = false>
static void launch_gemm(torch::Tensor x, torch::Tensor wq, torch::Tensor sq, torch::Tensor gs, torch::Tensor row_of,
                        torch::Tensor e_off, torch::Tensor e_cnt, torch::Tensor act, torch::Tensor out,
                        int K, int N, int SK, int slots, bf16* act_out = nullptr) {
  dim3 grid((N / 128) * SK, slots);
  moe_gemm_kernel<NB, U, GU, AT, MB, ACT><<<grid, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
      (const bf16*)x.data_ptr(), (const uint4*)wq.data_ptr(), (const uint2*)sq.data_ptr(),
      (const float*)gs.data_ptr(), (const int*)row_of.data_ptr(), (const int*)e_off.data_ptr(),
      (const int*)e_cnt.data_ptr(), (const int*)act.data_ptr(), (float*)out.data_ptr(), K, N, SK, act_out);
}

#define GEMM_CASE(NB_, U_, GU_, AT_) \
  if (NB == NB_ && U == U_ && gu == GU_ && atomic == AT_) { \
    launch_gemm<NB_, U_, GU_, AT_>(x, wq, sq, gs, row_of, e_off, e_cnt, act, out, (int)K, (int)N, (int)SK, (int)slots); \
    return; }
void gemm(torch::Tensor x, torch::Tensor wq, torch::Tensor sq, torch::Tensor gs, torch::Tensor row_of,
          torch::Tensor e_off, torch::Tensor e_cnt, torch::Tensor act, torch::Tensor out,
          int64_t K, int64_t N, int64_t SK, int64_t slots, int64_t NB, int64_t U, bool gu, bool atomic) {
  TORCH_CHECK(N % 128 == 0 && K % 256 == 0 && (K / 64) % SK == 0 && ((K / 64) / SK) % U == 0, "gemm: bad tiling");
  GEMM_CASE(1, 4, true, true)
  GEMM_CASE(2, 4, true, true)
  GEMM_CASE(4, 4, true, true)
  GEMM_CASE(1, 4, true, false)
  GEMM_CASE(2, 4, true, false)
  GEMM_CASE(4, 4, true, false)
  GEMM_CASE(1, 4, false, true)
  GEMM_CASE(2, 4, false, true)
  GEMM_CASE(4, 4, false, true)
  GEMM_CASE(1, 4, false, false)
  GEMM_CASE(2, 4, false, false)
  GEMM_CASE(4, 4, false, false)
  TORCH_CHECK(false, "gemm: unsupported config");
}


// ---------------------------------------------------------------- cp.async pipelined variant
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(uint32_t s, const void* g) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(s), "l"(g));
}
__device__ __forceinline__ void cp8(uint32_t s, const void* g) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(s), "l"(g));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N)); }

// Same work split and output as moe_gemm_kernel. Each thread streams its own weight lane through a
// private D-deep cp.async ring in shared memory (no syncs: a thread only reads what it copied), scales
// ride along every 4 k-blocks, and the chunk's B tokens (8*NB rows x the CTA's K slice) are staged in
// shared memory once per chunk. A slot is refilled one iteration after it was read, so its old value
// is already consumed in registers. Commit order: B tile, prologue kb 0..D-1, then one group per
// iteration (iteration i refills kb i-1+D), so kb i is complete after wait_group(D-2).
template <int NB, int D, bool GU, bool ATOMIC>
__global__ void __launch_bounds__(256, 2)
moe_gemmp_kernel(const bf16* __restrict__ xin, const uint4* __restrict__ wq, const uint2* __restrict__ sq,
                 const float* __restrict__ gs, const int* __restrict__ row_of, const int* __restrict__ e_off,
                 const int* __restrict__ e_cnt, const int* __restrict__ act, float* __restrict__ out,
                 int K, int N, int SK) {
  static_assert(D % 4 == 0 && D >= 4, "D must hold whole scale groups");
  extern __shared__ __align__(16) unsigned char smraw[];
  uint4* ring = (uint4*)smraw;                                            // [D][256]
  uint2* sring = (uint2*)(smraw + D * 256 * 16);                          // [D/4][256]
  bf16* xs = (bf16*)(smraw + D * 256 * 16 + (D / 4) * 256 * 8);           // [8*NB][XS]
  const int e = act[blockIdx.y];
  if (e < 0) return;
  const int cnt = e_cnt[e], off = e_off[e];
  const int tid = threadIdx.x, lane = tid & 31, s = tid >> 5, g = lane >> 2, t = lane & 3;
  const int T = N / 128, KBn = K / 64;
  const int tile = blockIdx.x / SK, ks = blockIdx.x % SK;
  const int KBS = KBn / SK, kb0 = ks * KBS;
  const int XS = KBS * 64 + 8;
  const uint4* wp = wq + ((((size_t)e * T + tile) * KBn + kb0) * 8 + s) * 32 + lane;
  const uint2* sp = sq + ((((size_t)e * T + tile) * (KBn / 4) + kb0 / 4) * 8 + s) * 32 + lane;
  const float osc = gs[e] * 256.f;

  for (int c0 = 0; c0 < cnt; c0 += 8 * NB) {
    __syncthreads();
    const int vpr = KBS * 8;  // 16 B vectors per staged row
    for (int v = tid; v < 8 * NB * vpr; v += 256) {
      const int r = v / vpr, c = v - r * vpr;
      const int idx = min(c0 + r, cnt - 1);
      cp16(smem_u32(xs + r * XS + c * 8), xin + (size_t)row_of[off + idx] * K + kb0 * 64 + c * 8);
    }
    cp_commit();
    // weight prologue goes out before waiting for the B tile, so both round trips overlap
#pragma unroll
    for (int d = 0; d < D; d++) {
      if (d < KBS) {
        cp16(smem_u32(ring + d * 256 + tid), wp + (size_t)d * 256);
        if ((d & 3) == 0) cp8(smem_u32(sring + ((d >> 2) % (D / 4)) * 256 + tid), sp + (size_t)(d >> 2) * 256);
      }
      cp_commit();
    }
    cp_wait<D>();      // the B-tile group (committed first) is done
    __syncthreads();
    float acc[NB][4];
#pragma unroll
    for (int nb = 0; nb < NB; nb++) acc[nb][0] = acc[nb][1] = acc[nb][2] = acc[nb][3] = 0.f;
    uint2 sc = make_uint2(0u, 0u);
    for (int i = 0; i < KBS; i++) {
      cp_wait<D - 2>();
      const uint4 a = ring[(i % D) * 256 + tid];
      if ((i & 3) == 0) sc = sring[((i >> 2) % (D / 4)) * 256 + tid];
      if (i > 0) {
        const int n = i - 1 + D;
        if (n < KBS) {
          cp16(smem_u32(ring + ((i - 1) % D) * 256 + tid), wp + (size_t)n * 256);
          if ((n & 3) == 0) cp8(smem_u32(sring + ((n >> 2) % (D / 4)) * 256 + tid), sp + (size_t)(n >> 2) * 256);
        }
      }
      cp_commit();
      const int b = i & 3;
      const uint32_t S0 = scale2(sc.x >> (8 * b));
      const uint32_t S1 = scale2(sc.y >> (8 * b));
      uint32_t xw[NB][8];
#pragma unroll
      for (int nb = 0; nb < NB; nb++) {
        const uint4* xp = (const uint4*)(xs + (nb * 8 + g) * XS + i * 64 + 16 * t);
        const uint4 x0 = xp[0], x1 = xp[1];
        xw[nb][0] = x0.x; xw[nb][1] = x0.y; xw[nb][2] = x0.z; xw[nb][3] = x0.w;
        xw[nb][4] = x1.x; xw[nb][5] = x1.y; xw[nb][6] = x1.z; xw[nb][7] = x1.w;
      }
      const uint32_t w[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
      for (int j = 0; j < 4; j++) {
        uint32_t A[4];
        decode_word(w[j], S0, S1, A);
#pragma unroll
        for (int nb = 0; nb < NB; nb++) mma16816(acc[nb], A[0], A[1], A[2], A[3], xw[nb][2 * j], xw[nb][2 * j + 1]);
      }
    }
    cp_wait<0>();

#pragma unroll
    for (int nb = 0; nb < NB; nb++) {
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const int idx = c0 + nb * 8 + 2 * t + (q & 1);
        if (idx >= cnt) continue;
        int col;
        if (GU) {
          const int unit = (tile * 8 + s) * 8 + g;
          col = (q < 2) ? unit : (N / 2 + unit);
        } else {
          col = tile * 128 + s * 16 + g + (q >> 1) * 8;
        }
        float* o = out + (size_t)(off + idx) * N + col;
        const float v = acc[nb][q] * osc;
        if (ATOMIC) atomicAdd(o, v); else *o = v;
      }
    }
  }
}

template <int NB, int D, bool GU, bool AT>
static void launch_gemmp(torch::Tensor x, torch::Tensor wq, torch::Tensor sq, torch::Tensor gs, torch::Tensor row_of,
                         torch::Tensor e_off, torch::Tensor e_cnt, torch::Tensor act, torch::Tensor out,
                         int K, int N, int SK, int slots) {
  const int KBS = (K / 64) / SK;
  const size_t smem = (size_t)D * 256 * 16 + (size_t)(D / 4) * 256 * 8 + (size_t)8 * NB * (KBS * 64 + 8) * 2;
  TORCH_CHECK(smem <= 200 * 1024, "gemmp: shared memory too large for this SK/NB");
  static size_t set_to = 0;
  if (set_to < smem) {
    cudaFuncSetAttribute(moe_gemmp_kernel<NB, D, GU, AT>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    set_to = smem;
  }
  dim3 grid((N / 128) * SK, slots);
  moe_gemmp_kernel<NB, D, GU, AT><<<grid, 256, smem, c10::cuda::getCurrentCUDAStream()>>>(
      (const bf16*)x.data_ptr(), (const uint4*)wq.data_ptr(), (const uint2*)sq.data_ptr(),
      (const float*)gs.data_ptr(), (const int*)row_of.data_ptr(), (const int*)e_off.data_ptr(),
      (const int*)e_cnt.data_ptr(), (const int*)act.data_ptr(), (float*)out.data_ptr(), K, N, SK);
}

#define GEMMP_CASE(NB_, GU_, AT_) \
  if (NB == NB_ && gu == GU_ && atomic == AT_) { \
    launch_gemmp<NB_, 16, GU_, AT_>(x, wq, sq, gs, row_of, e_off, e_cnt, act, out, (int)K, (int)N, (int)SK, (int)slots); \
    return; }
void gemmp(torch::Tensor x, torch::Tensor wq, torch::Tensor sq, torch::Tensor gs, torch::Tensor row_of,
           torch::Tensor e_off, torch::Tensor e_cnt, torch::Tensor act, torch::Tensor out,
           int64_t K, int64_t N, int64_t SK, int64_t slots, int64_t NB, bool gu, bool atomic) {
  TORCH_CHECK(N % 128 == 0 && K % 256 == 0 && (K / 64) % SK == 0 && ((K / 64) / SK) % 4 == 0, "gemmp: bad tiling");
  TORCH_CHECK(false, "gemmp: unsupported config");
}


// ---------------------------------------------------------------- fewer graph nodes
// route + zeroing of the split-K gemm1 output: block 0 routes, blocks 1.. zero z[0, zn) (float4)
__global__ void route3_kernel(const int* __restrict__ ids, int MK, int lo, int ne, int* __restrict__ row_of,
                              int* __restrict__ pair_slot, int* __restrict__ e_cnt, int* __restrict__ e_off,
                              int* __restrict__ act, int* __restrict__ pos_of, float4* __restrict__ z, long long zn4) {
  if (blockIdx.x > 0) {
    const float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
    for (long long i = (long long)(blockIdx.x - 1) * blockDim.x + threadIdx.x; i < zn4;
         i += (long long)(gridDim.x - 1) * blockDim.x)
      z[i] = zero;
    return;
  }
  __shared__ int cnt[64], off[64], fill[64];
  const int tid = threadIdx.x;
  if (tid < 64) { cnt[tid] = 0; fill[tid] = 0; }
  __syncthreads();
  for (int i = tid; i < MK; i += blockDim.x) {
    int e = ids[i] - lo;
    if (e >= 0 && e < ne) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  if (tid == 0) {
    int o = 0, a = 0;
    for (int e = 0; e < ne; e++) {
      off[e] = o; e_off[e] = o; e_cnt[e] = cnt[e];
      if (cnt[e] > 0) act[a++] = e;
      o += cnt[e];
    }
    for (int s = a; s < ne; s++) act[s] = -1;
  }
  __syncthreads();
  for (int i = tid; i < MK; i += blockDim.x) {
    int e = ids[i] - lo;
    int pos = -1;
    if (e >= 0 && e < ne) {
      pos = off[e] + atomicAdd(&fill[e], 1);
      row_of[pos] = i / 8;
      pair_slot[pos] = i;
    }
    pos_of[i] = pos;
  }
}

// act_kernel + zeroing of the split-K gemm2 output rows that exist (y may be null)
__global__ void act2_kernel(const float* __restrict__ h, bf16* __restrict__ o, const int* __restrict__ e_cnt,
                            const int* __restrict__ e_off, int ne, int I, float* __restrict__ y, int H) {
  const int total = e_off[ne - 1] + e_cnt[ne - 1];
  for (int p = blockIdx.x; p < total; p += gridDim.x) {
    const float4* hg = (const float4*)(h + (size_t)p * 2 * I);
    const float4* hu = (const float4*)(h + (size_t)p * 2 * I + I);
    __nv_bfloat162* op = (__nv_bfloat162*)(o + (size_t)p * I);
    for (int c = threadIdx.x; c < I / 4; c += blockDim.x) {
      float4 g = hg[c], u = hu[c];
      float r0 = g.x / (1.f + expf(-g.x)) * u.x, r1 = g.y / (1.f + expf(-g.y)) * u.y;
      float r2 = g.z / (1.f + expf(-g.z)) * u.z, r3 = g.w / (1.f + expf(-g.w)) * u.w;
      op[2 * c] = __floats2bfloat162_rn(r0, r1);
      op[2 * c + 1] = __floats2bfloat162_rn(r2, r3);
    }
    if (y) {
      float4* yp = (float4*)(y + (size_t)p * H);
      for (int c = threadIdx.x; c < H / 4; c += blockDim.x) yp[c] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
  }
}

void moe_route3(torch::Tensor ids, int64_t lo, int64_t ne, torch::Tensor row_of, torch::Tensor pair_slot,
                torch::Tensor e_cnt, torch::Tensor e_off, torch::Tensor act, torch::Tensor pos_of,
                torch::Tensor z, bool zero) {
  TORCH_CHECK(ne <= 64, "route: at most 64 local experts");
  const long long zn4 = zero ? (long long)(z.numel() / 4) : 0;
  const int zblocks = zero ? (int)std::min<long long>(std::max<long long>((zn4 + 4095) / 4096, 1), 256) : 0;
  route3_kernel<<<1 + zblocks, 1024, 0, c10::cuda::getCurrentCUDAStream()>>>(
      (const int*)ids.data_ptr(), (int)ids.numel(), (int)lo, (int)ne, (int*)row_of.data_ptr(),
      (int*)pair_slot.data_ptr(), (int*)e_cnt.data_ptr(), (int*)e_off.data_ptr(), (int*)act.data_ptr(),
      (int*)pos_of.data_ptr(), (float4*)z.data_ptr(), zn4);
}

void moe_act2(torch::Tensor h, torch::Tensor o, torch::Tensor e_cnt, torch::Tensor e_off, int64_t ne, int64_t I,
              torch::Tensor y, bool zero) {
  const int grid = (int)std::min<int64_t>(std::max<int64_t>(o.size(0), 1), 1024);
  act2_kernel<<<grid, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
      (const float*)h.data_ptr(), (bf16*)o.data_ptr(), (const int*)e_cnt.data_ptr(), (const int*)e_off.data_ptr(),
      (int)ne, (int)I, zero ? (float*)y.data_ptr() : nullptr, (int)y.size(1));
}


#define GEMM_MB_CASE(NB_, GU_, AT_, MB_) \
  if (NB == NB_ && gu == GU_ && atomic == AT_ && MB == MB_) { \
    launch_gemm<NB_, 4, GU_, AT_, MB_>(x, wq, sq, gs, row_of, e_off, e_cnt, act, out, (int)K, (int)N, (int)SK, (int)slots); \
    return; }
void gemm_mb(torch::Tensor x, torch::Tensor wq, torch::Tensor sq, torch::Tensor gs, torch::Tensor row_of,
             torch::Tensor e_off, torch::Tensor e_cnt, torch::Tensor act, torch::Tensor out,
             int64_t K, int64_t N, int64_t SK, int64_t slots, int64_t NB, bool gu, bool atomic, int64_t MB) {
  TORCH_CHECK(N % 128 == 0 && K % 256 == 0 && (K / 64) % SK == 0 && ((K / 64) / SK) % 4 == 0, "gemm_mb: bad tiling");
  GEMM_MB_CASE(1, true, true, 3)
  GEMM_MB_CASE(2, true, true, 3)
  GEMM_MB_CASE(1, true, false, 3)
  GEMM_MB_CASE(2, true, false, 3)
  GEMM_MB_CASE(1, false, true, 3)
  GEMM_MB_CASE(2, false, true, 3)
  GEMM_MB_CASE(1, false, false, 3)
  GEMM_MB_CASE(2, false, false, 3)
  GEMM_MB_CASE(1, true, true, 4)
  GEMM_MB_CASE(2, true, true, 4)
  GEMM_MB_CASE(1, true, false, 4)
  GEMM_MB_CASE(2, true, false, 4)
  GEMM_MB_CASE(1, false, true, 4)
  GEMM_MB_CASE(2, false, true, 4)
  GEMM_MB_CASE(1, false, false, 4)
  GEMM_MB_CASE(2, false, false, 4)
  TORCH_CHECK(false, "gemm_mb: unsupported config");
}


// gemm1 (gate/up layout, SK must be 1) writing inter = bf16(silu(gate) * up) [pairs, N/2]; `out` is unused
void gemm_act(torch::Tensor x, torch::Tensor wq, torch::Tensor sq, torch::Tensor gs, torch::Tensor row_of,
              torch::Tensor e_off, torch::Tensor e_cnt, torch::Tensor act, torch::Tensor inter,
              int64_t K, int64_t N, int64_t slots, int64_t NB) {
  TORCH_CHECK(N % 128 == 0 && K % 256 == 0 && (K / 64) % 4 == 0, "gemm_act: bad tiling");
  float* none = nullptr;
  bf16* ip = (bf16*)inter.data_ptr();
  dim3 grid(N / 128, slots);
#define GEMM_ACT_CASE(NB_) \
  if (NB == NB_) { \
    moe_gemm_kernel<NB_, 4, true, false, 2, true><<<grid, 256, 0, c10::cuda::getCurrentCUDAStream()>>>( \
        (const bf16*)x.data_ptr(), (const uint4*)wq.data_ptr(), (const uint2*)sq.data_ptr(), \
        (const float*)gs.data_ptr(), (const int*)row_of.data_ptr(), (const int*)e_off.data_ptr(), \
        (const int*)e_cnt.data_ptr(), (const int*)act.data_ptr(), none, (int)K, (int)N, 1, ip); \
    return; }
  GEMM_ACT_CASE(1)
  GEMM_ACT_CASE(2)
  GEMM_ACT_CASE(4)
  TORCH_CHECK(false, "gemm_act: unsupported NB");
}

void decode_dump(torch::Tensor wq, torch::Tensor sq, torch::Tensor out, int64_t T, int64_t KBn) {
  decode_dump_kernel<<<1024, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
      (const uint4*)wq.data_ptr(), (const uint2*)sq.data_ptr(), (uint32_t*)out.data_ptr(), (int)T, (int)KBn);
}
'''

CPP_SRC = (
    "#include <torch/extension.h>\n"
    "void route(torch::Tensor ids, int64_t lo, int64_t ne, torch::Tensor row_of, torch::Tensor pair_slot, "
    "torch::Tensor e_cnt, torch::Tensor e_off, torch::Tensor act);\n"
    "void gemm(torch::Tensor x, torch::Tensor wq, torch::Tensor sq, torch::Tensor gs, torch::Tensor row_of, "
    "torch::Tensor e_off, torch::Tensor e_cnt, torch::Tensor act, torch::Tensor out, int64_t K, int64_t N, "
    "int64_t SK, int64_t slots, int64_t NB, int64_t U, bool gu, bool atomic);\n"
    "void decode_dump(torch::Tensor wq, torch::Tensor sq, torch::Tensor out, int64_t T, int64_t KBn);\n"
    "void moe_route2(torch::Tensor ids, int64_t lo, int64_t ne, torch::Tensor row_of, torch::Tensor pair_slot, "
    "torch::Tensor e_cnt, torch::Tensor e_off, torch::Tensor act, torch::Tensor pos_of);\n"
    "void moe_act(torch::Tensor h, torch::Tensor o, torch::Tensor e_cnt, torch::Tensor e_off, int64_t ne, int64_t I);\n"
    "void moe_norm(torch::Tensor y, torch::Tensor pos_of, torch::Tensor tw, torch::Tensor nw, torch::Tensor out, "
    "double eps);\n"
    "void gemmp(torch::Tensor x, torch::Tensor wq, torch::Tensor sq, torch::Tensor gs, torch::Tensor row_of, "
    "torch::Tensor e_off, torch::Tensor e_cnt, torch::Tensor act, torch::Tensor out, int64_t K, int64_t N, "
    "int64_t SK, int64_t slots, int64_t NB, bool gu, bool atomic);\n"
    "void moe_route3(torch::Tensor ids, int64_t lo, int64_t ne, torch::Tensor row_of, torch::Tensor pair_slot, "
    "torch::Tensor e_cnt, torch::Tensor e_off, torch::Tensor act, torch::Tensor pos_of, torch::Tensor z, bool zero);\n"
    "void moe_act2(torch::Tensor h, torch::Tensor o, torch::Tensor e_cnt, torch::Tensor e_off, int64_t ne, "
    "int64_t I, torch::Tensor y, bool zero);\n"
    "void gemm_mb(torch::Tensor x, torch::Tensor wq, torch::Tensor sq, torch::Tensor gs, torch::Tensor row_of, "
    "torch::Tensor e_off, torch::Tensor e_cnt, torch::Tensor act, torch::Tensor out, int64_t K, int64_t N, "
    "int64_t SK, int64_t slots, int64_t NB, bool gu, bool atomic, int64_t MB);\n"
    "void gemm_act(torch::Tensor x, torch::Tensor wq, torch::Tensor sq, torch::Tensor gs, torch::Tensor row_of, "
    "torch::Tensor e_off, torch::Tensor e_cnt, torch::Tensor act, torch::Tensor inter, int64_t K, int64_t N, "
    "int64_t slots, int64_t NB);\n"
)


# ==================== moe/v10/x10_main.py ====================
_X10_H = 4096
_X10_I = 4096
_X10_NE = 32
_X10_BUCKETS = (1, 8, 16, 32, 128, 256)
# (kind, SK, NB): kind 0 = moe_gemm (2 CTAs/SM), 3 = built for 3 CTAs/SM, 5 = gemm1 with fused silu*up.
# From the MoE board runs (M5 / M7); buckets 1 and 128 keep the memset form of route.
_X10_G1 = {1: [(0, 4, 1), (5, 1, 1)], 8: [(0, 2, 1), (5, 1, 1)], 16: [(0, 2, 1), (5, 1, 1)],
           32: [(0, 1, 1), (5, 1, 1)], 128: [(0, 1, 2), (5, 1, 2)], 256: [(0, 2, 2), (5, 1, 2)]}
_X10_G2 = {1: [(3, 4, 1), (0, 8, 1)], 8: [(3, 2, 1), (0, 4, 1)], 16: [(0, 2, 1), (0, 4, 1)],
           32: [(0, 2, 1), (0, 4, 1)], 128: [(0, 2, 2)], 256: [(0, 4, 2)]}
_X10_PINNED = (1, 128)
_X10_TESTS = ((1, "normal", 31), (8, "normal", 33), (9, "normal", 40), (16, "normal", 34), (24, "normal", 41),
              (32, "normal", 35), (33, "normal", 36), (40, "normal", 42), (128, "skewed", 37), (256, "normal", 38))


def _x10_bucket(t):
    for b in _X10_BUCKETS:
        if t <= b:
            return b
    return _X10_BUCKETS[-1]


def _x10_build():
    from torch.utils.cpp_extension import load_inline
    return load_inline("okc_decode_x10", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                       functions=["moe_route2", "moe_route3", "gemm", "gemm_mb", "gemm_act", "moe_act",
                                  "moe_act2", "moe_norm"],
                       extra_cuda_cflags=["-O3", "-arch=sm_90a"], verbose=False)


def _x10_mm(mod, c, xin, wq, sq, gs, rows, e_off, e_cnt, act, out, K, N, slots, gu):
    kind, sk, nb = c
    if kind == 0:
        mod.gemm(xin, wq, sq, gs, rows, e_off, e_cnt, act, out, K, N, sk, slots, nb, 4, gu, sk > 1)
    else:
        mod.gemm_mb(xin, wq, sq, gs, rows, e_off, e_cnt, act, out, K, N, sk, slots, nb, gu, sk > 1, kind)


def _x10_forward(x, slot_ids, tw, state, cfg, fused):
    """x bf16 [T, 4096], slot_ids int32 [T, 8] (local, -1 remote), tw fp32 [T, 8] -> bf16 [T, 4096]."""
    mod, v = state["x10_mod"], state["x10"]
    ne = _X10_NE
    t_ = x.shape[0]
    mk = t_ * TOP_K
    dev = x.device
    i32 = dict(dtype=torch.int32, device=dev)
    row_of, pair_slot, pos_of = torch.empty(mk, **i32), torch.empty(mk, **i32), torch.empty(mk, **i32)
    e_cnt, e_off, act = torch.empty(ne, **i32), torch.empty(ne, **i32), torch.empty(ne, **i32)
    c1, c2 = cfg
    slots = min(ne, mk)
    if c1[0] == 5:
        y = torch.empty((mk, _X10_H), dtype=torch.float32, device=dev)
        mod.moe_route3(slot_ids, 0, ne, row_of, pair_slot, e_cnt, e_off, act, pos_of, y, c2[1] > 1)
        inter = torch.empty((mk, _X10_I), dtype=torch.bfloat16, device=dev)
        mod.gemm_act(x, v["w13q"], v["w13s"], v["gs13"], row_of, e_off, e_cnt, act, inter, _X10_H, 2 * _X10_I,
                     slots, c1[2])
    else:
        if fused:
            h1 = torch.empty((mk, 2 * _X10_I), dtype=torch.float32, device=dev)
            mod.moe_route3(slot_ids, 0, ne, row_of, pair_slot, e_cnt, e_off, act, pos_of, h1, c1[1] > 1)
        else:
            mod.moe_route2(slot_ids, 0, ne, row_of, pair_slot, e_cnt, e_off, act, pos_of)
            h1 = (torch.zeros if c1[1] > 1 else torch.empty)((mk, 2 * _X10_I), dtype=torch.float32, device=dev)
        _x10_mm(mod, c1, x, v["w13q"], v["w13s"], v["gs13"], row_of, e_off, e_cnt, act, h1, _X10_H, 2 * _X10_I,
                slots, True)
        inter = torch.empty((mk, _X10_I), dtype=torch.bfloat16, device=dev)
        if fused:
            y = torch.empty((mk, _X10_H), dtype=torch.float32, device=dev)
            mod.moe_act2(h1, inter, e_cnt, e_off, ne, _X10_I, y, c2[1] > 1)
        else:
            mod.moe_act(h1, inter, e_cnt, e_off, ne, _X10_I)
            y = (torch.zeros if c2[1] > 1 else torch.empty)((mk, _X10_H), dtype=torch.float32, device=dev)
    _x10_mm(mod, c2, inter, v["w2q"], v["w2s"], v["gs2"], state["x10_ident"], e_off, e_cnt, act, y, _X10_I, _X10_H,
            slots, False)
    out = torch.empty((t_, _X10_H), dtype=torch.bfloat16, device=dev)
    mod.moe_norm(y, pos_of, tw, state["norm_w"], out, POST_NORM_EPS)
    return out


def _x10_experts(x, topk_weights, slot_ids, state):
    """Drop-in for _experts_marlin: the bucket's prepare()-time choice, Marlin if none."""
    kind, cfg, fused = state.get("x10_choice", {}).get(_x10_bucket(x.shape[0]), ("marlin", None, True))
    if kind == "v10":
        return _x10_forward(x.contiguous(), slot_ids.contiguous(), topk_weights.to(torch.float32).contiguous(),
                            state, cfg, fused)
    return _experts_marlin(x, topk_weights, slot_ids, state)


def _x10_routing(t_, seed, dist, device):
    """Expert inputs and local slot routing shaped like the MoE board's (busiest-GPU rotation)."""
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((t_, _X10_H), generator=gen, device=device).to(torch.bfloat16)
    scores = torch.rand((t_, 256), generator=gen, device=device)
    if dist == "normal":
        z = torch.randn((256,), generator=gen, device=device)
        u = torch.rand((256,), generator=gen, device=device).clamp(min=1e-12)
        scores = scores + 0.03 * z / (-u.log()).sqrt()
    else:
        scores = scores + torch.rand((256,), generator=gen, device=device).pow(6) * 4
    routed = scores.topk(TOP_K, dim=-1)
    ids = routed.indices
    pairs = torch.bincount((ids // 32).flatten(), minlength=8)
    ids = (ids - 32 * pairs.argmax()) % 256
    slot = torch.where(ids < _X10_NE, ids, torch.full_like(ids, -1)).to(torch.int32).contiguous()
    tw = (routed.values / routed.values.sum(-1, keepdim=True)).float().contiguous()
    return x, slot, tw


def _x10_ref(x, slot, tw, weights, dequantize, cache):
    out = torch.zeros(x.shape, dtype=torch.float64, device=x.device)
    pnw = weights["post_expert_norm"].double()
    for e in torch.unique(slot).tolist():
        if e < 0:
            continue
        if e not in cache:
            cache[e] = (dequantize(weights["w13"][e], weights["w13_sf"][e], weights["w13_gs"][e]),
                        dequantize(weights["w2"][e], weights["w2_sf"][e], weights["w2_gs"][e]))
        w13, w2 = cache[e]
        tok, s = (slot == e).nonzero(as_tuple=True)
        h = x[tok].double() @ w13.double().T
        a = torch.nn.functional.silu(h[:, :_X10_I]) * h[:, _X10_I:]
        y = (a @ w2.double().T) * (1.0 + pnw)
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + POST_NORM_EPS)
        out.index_add_(0, tok, y * tw[tok, s].double().unsqueeze(1))
    return out


def _x10_errs(got, ref):
    g = got.double()
    rel = float((g - ref).norm() / ref.norm().clamp_min(1e-300))
    rn = ref.norm(dim=1)
    worst = float(((g - ref).norm(dim=1) / torch.maximum(rn, 0.1 * rn.mean())).max())
    return rel, worst, bool(torch.isfinite(g).all())


def _x10_bench(fn, flush, reps=20):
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


def _x10_setup(weights, state):
    from nvfp4 import dequantize
    device = weights["w13"].device
    t0 = time.time()
    state["x10_mod"] = _x10_build()
    ex = range(_X10_NE)
    w13q, w13s = pack_experts(weights["w13"], weights["w13_sf"], ex, gate_up=True)
    w2q, w2s = pack_experts(weights["w2"], weights["w2_sf"], ex)
    state["x10"] = {"w13q": w13q, "w13s": w13s, "w2q": w2q, "w2s": w2s,
                    "gs13": weights["w13_gs"][:_X10_NE].float().contiguous(),
                    "gs2": weights["w2_gs"][:_X10_NE].float().contiguous()}
    state["x10_ident"] = torch.arange(4096, dtype=torch.int32, device=device)
    torch.cuda.synchronize()
    print(f"[x10] build+pack {time.time() - t0:.0f}s", flush=True)
    flush = torch.empty(64 * 1024 * 1024, dtype=torch.float32, device=device)
    choice = {}
    for b in _X10_BUCKETS:
        x, slot, tw = _x10_routing(b, 7000 + b, "normal", device)
        fused = b not in _X10_PINNED
        tt = {}
        for c1 in _X10_G1[b]:
            for c2 in _X10_G2[b]:
                try:
                    tt[(c1, c2)] = _x10_bench(lambda: _x10_forward(x, slot, tw, state, (c1, c2), fused), flush)
                except Exception as exn:
                    print(f"[x10] T{b} {c1} {c2} skipped: {str(exn).splitlines()[0][:120]}", flush=True)
                    torch.cuda.synchronize()
        cfg = min(tt, key=tt.get)
        tv = _x10_bench(lambda: _x10_forward(x, slot, tw, state, cfg, fused), flush, 30)
        tm = _x10_bench(lambda: _experts_marlin(x, tw, slot, state), flush, 30)
        choice[b] = ("v10", cfg, fused) if tv < tm else ("marlin", None, fused)
        print(f"[x10] T{b}: {cfg} v10 {tv:.1f}us vs marlin {tm:.1f}us ({tm / tv:.2f}x) -> {choice[b][0]}", flush=True)
    cache = {}
    bad = set()
    for t_, dist, seed in _X10_TESTS:
        b = _x10_bucket(t_)
        x, slot, tw = _x10_routing(t_, seed, dist, device)
        ref = _x10_ref(x, slot, tw, weights, dequantize, cache)
        cfg = choice[b][1] if choice[b][0] == "v10" else ((0, 2, 1), (0, 4, 1))
        got = _x10_forward(x, slot, tw, state, cfg, choice[b][2])
        mref = _experts_marlin(x, tw, slot, state)
        torch.cuda.synchronize()
        rel, worst, fin = _x10_errs(got, ref)
        mrel, mworst, _ = _x10_errs(mref, ref)
        ok = fin and rel < 6e-3 and worst < 3e-2
        if not ok:
            bad.add(b)
        print(f"[x10] test T{t_} {dist}: v10 rel {rel:.2e} worst {worst:.2e} {'ok' if ok else 'FAIL'} | marlin rel "
              f"{mrel:.2e} worst {mworst:.2e}", flush=True)
    del cache, flush
    for b in bad:
        choice[b] = ("marlin", None, True)
    state["x10_choice"] = choice
    torch.cuda.empty_cache()
    print(f"[x10] choice {choice} ({time.time() - t0:.0f}s)", flush=True)


def _x10_try_setup(weights, state):
    state["x10_choice"] = {}
    try:
        _x10_setup(weights, state)
    except Exception:
        print("[x10] setup error, Marlin experts everywhere:\n" + traceback.format_exc()[-2500:], flush=True)
        state["x10_choice"] = {}
    torch.cuda.synchronize()



def prepare(weights):
    state = {}
    for name in ("qkv_gate", "o", "pooler", "unpooler"):
        state[name] = weights[name].t().contiguous()
    state["unpooler_slice"] = state["unpooler"][:, :1024].contiguous()
    r = weights["router"].contiguous().float()
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    state["router_hi"] = hi.t().contiguous()
    state["router_lo"] = lo.t().contiguous()
    state["router_hi_nat"] = hi.contiguous()
    state["router_lo_nat"] = lo.contiguous()
    state["router_f32"] = r
    for k in ("attn_residual_gate", "pre_ffn_norm", "router_bias", "pre_expert_norm",
              "post_ffn_norm", "ffn_residual_gate", "next_pre_attn_norm"):
        state[k] = weights[k]
    bank_layer = _marlin_layer(weights)
    state["bank"] = {
        "w13": bank_layer.w13_weight.data, "w13_s": bank_layer.w13_weight_scale.data,
        "w13_gs": bank_layer.w13_weight_scale_2.data,
        "w2": bank_layer.w2_weight.data, "w2_s": bank_layer.w2_weight_scale.data,
        "w2_gs": bank_layer.w2_weight_scale_2.data,
        "count": LOCAL_EXPERTS, "size_n": bank_layer.intermediate_size_per_partition,
    }
    state["workspace"] = marlin_make_workspace(weights["w13"].device, max_blocks_per_sm=4)
    state["norm_w"] = (weights["post_expert_norm"].float() + 1.0).to(torch.bfloat16)
    tot_max = 256 * TOP_K
    state["cache2"] = torch.empty((tot_max, 4096), device=weights["w13"].device, dtype=torch.bfloat16)
    state["cache13"] = torch.empty((tot_max * 8192,), device=weights["w13"].device, dtype=torch.bfloat16)
    state["rope"] = _cos_sin(500000.0, 64, weights["w13"].device)
    state["side"] = torch.cuda.Stream()
    print("[decode-layer] v14: v10 NVFP4 experts (moe M7 form) with Marlin fallback")
    _x10_try_setup(weights, state)
    return state


def _diag(state):
    """Per-stage ktime on synthetic scored-shape inputs (untimed prepare)."""
    dev = torch.device("cuda")
    H = 8192
    for B in (1, 16):
        ctx, page = 80000, 1
        pages_per = ctx + 8
        total = B * pages_per
        pt = torch.arange(total, dtype=torch.int32, device=dev).view(B, pages_per)
        seq = torch.full((B,), ctx, dtype=torch.int64, device=dev)
        kc = torch.empty((total, page, 2, 64), dtype=torch.float8_e4m3fn, device=dev)
        vc = torch.empty_like(kc)
        kc.view(torch.uint8).random_(0, 255)
        vc.view(torch.uint8).random_(0, 255)
        for L in (1, 8):
            for layer in ("sliding", "full"):
                T = B * L
                window = 2048 if layer == "sliding" else 0
                pos2 = seq[:, None] + torch.arange(L, device=dev)[None, :]
                positions = pos2.reshape(-1)
                cache_loc = (pt.long().gather(1, pos2 // page) * page + pos2 % page).reshape(-1)
                data = {
                    "stream": torch.randn(T, H, device=dev),
                    "attn_input": torch.randn(T, H, device=dev, dtype=torch.bfloat16),
                    "positions": positions, "cache_loc": cache_loc,
                    "cache_seqlens": (seq + L).to(torch.int32),
                    "k_cache": kc, "v_cache": vc,
                    "k_scale": torch.tensor(1.0, device=dev), "v_scale": torch.tensor(1.0, device=dev),
                    "page_table": pt,
                    "local_start": torch.tensor([0], dtype=torch.int32, device=dev),
                    "config": {"batch": B, "q_len": L, "tokens": T, "num_q_heads": 16,
                               "num_kv_heads": 2, "head_dim": 64, "page_size": page,
                               "window": window, "rope_theta": 500000.0 if window else 0.0,
                               "qk_scale_factor": 5.4730064863875, "sm_scale": 0.125},
                }

                def run(name, fn, n=10):
                    for _ in range(3):
                        fn()
                    torch.cuda.synchronize()
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record()
                    for _ in range(n):
                        fn()
                    e1.record()
                    torch.cuda.synchronize()
                    print(f"[dtime] B={B} L={L} {layer} {name}: {e0.elapsed_time(e1) * 1e3 / n:.1f}us")

                conf = _proj_conf("qkv_gate", T)
                run("qkv", lambda: proj_run(conf, data["attn_input"], state, "qkv_gate", T, 2304, 8192))
                qkv = proj_run(conf, data["attn_input"], state, "qkv_gate", T, 2304, 8192)
                run("attn", lambda: attention_run(data, qkv, state))
                a = attention_run(data, qkv, state)
                run("o", lambda: proj_run(_proj_conf("o", T), a, state, "o", T, 8192, 1024))
                ao = proj_run(_proj_conf("o", T), a, state, "o", T, 8192, 1024)

                s1b = torch.empty((T, H), dtype=torch.float32, device=dev)
                h32b = torch.empty((T, H), dtype=torch.float32, device=dev)
                hb = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
                run("bnd1", lambda: _bnd1[(T,)](ao, data["stream"], state["attn_residual_gate"],
                                                state["pre_ffn_norm"], s1b, h32b, hb,
                                                H=8192, CH=4096, WRITE32=(T <= 8), EPSA=1e-8, EPSB=1e-5,
                                                num_warps=8))
                _bnd1[(T,)](ao, data["stream"], state["attn_residual_gate"], state["pre_ffn_norm"],
                            s1b, h32b, hb, H=8192, CH=4096, WRITE32=(T <= 8), EPSA=1e-8, EPSB=1e-5,
                            num_warps=8)
                h32, h, stream = h32b, hb, s1b
                if T <= 8:
                    run("router_f32", lambda: torch.nn.functional.linear(h32, state["router_f32"]))
                    rout = torch.nn.functional.linear(h32, state["router_f32"])
                else:
                    run("router_mm", lambda: torch.mm(h, state["router_hi"], out_dtype=torch.float32))
                    rout = (torch.mm(h, state["router_hi"], out_dtype=torch.float32)
                            + torch.mm(h, state["router_lo"], out_dtype=torch.float32))

                def route_all():
                    ids_ = torch.empty((T, 8), dtype=torch.int32, device=dev)
                    slot_ = torch.empty((T, 8), dtype=torch.int32, device=dev)
                    topw_ = torch.empty((T, 8), dtype=torch.float32, device=dev)
                    _route_top8[(T,)](rout, state["router_bias"], data["local_start"],
                                      ids_, slot_, topw_, N=256, K=8,
                                      MUL=0.1767766952966369, num_warps=4)
                    return ids_, topw_, slot_

                run("route_top8", route_all)
                ids, topk_w, slot_ids = route_all()
                run("pooler", lambda: proj_run(_proj_conf("pooler", T), h, state, "pooler", T, 4096, 8192))
                po_ = proj_run(_proj_conf("pooler", T), h, state, "pooler", T, 4096, 8192)
                p = torch.empty((T, 4096), dtype=torch.bfloat16, device=dev)
                _pnorm[(T,)](po_, state["pre_expert_norm"], p, N=4096, EPS=1e-5, num_warps=8)
                run("experts", lambda: _experts_marlin(p, topk_w, slot_ids, state))
                y = _experts_marlin(p, topk_w, slot_ids, state)
                if T <= 8:
                    uconf = ("dotslice", 16, 64, 128, 8, 4, 3)
                    run("unpool", lambda: proj_run(uconf, y, state, "unpooler", T, 1024, 4096))
                else:
                    uconf = _proj_conf("unpooler", T)
                    run("unpool", lambda: proj_run(uconf, y, state, "unpooler", T, 8192, 4096))

                s2b = torch.empty((T, H), dtype=torch.float32, device=dev)
                hidb = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
                if T <= 8:
                    unpo_ = proj_run(("dotslice", 16, 64, 128, 8, 4, 3), y, state, "unpooler", T, 1024, 4096)
                    run("bnd2", lambda: _bnd2[(T,)](unpo_, stream, state["post_ffn_norm"],
                                                    state["ffn_residual_gate"], state["next_pre_attn_norm"],
                                                    s2b, hidb, Q=1024, H=8192, CH=4096, SLICED=True,
                                                    EPSA=1e-8, EPSB=1e-5, num_warps=8))
                else:
                    ufull_ = proj_run(_proj_conf("unpooler", T), y, state, "unpooler", T, 8192, 4096)
                    run("bnd2", lambda: _bnd2[(T,)](ufull_, stream, state["post_ffn_norm"],
                                                    state["ffn_residual_gate"], state["next_pre_attn_norm"],
                                                    s2b, hidb, Q=8192, H=8192, CH=4096, SLICED=False,
                                                    EPSA=1e-8, EPSB=1e-5, num_warps=8))
        del kc, vc, pt
        torch.cuda.empty_cache()
    print("[dtime] done")


def kernel_fn(data, state):
    cfg = data["config"]
    T = cfg["tokens"]
    dev = data["stream"].device

    # 1. attention block from the fused projection
    qkv = proj_run(_proj_conf("qkv_gate", T), data["attn_input"], state,
                   "qkv_gate", T, 2304, 8192)
    a = attention_run(data, qkv, state)                       # [T, 1024]

    # 2. o projection + fused boundary 1 (rms -> gated residual -> pre-FFN norm;
    #    router input h32 is the FP32 pre-FFN norm, h its bf16 cast)
    ao = proj_run(_proj_conf("o", T), a, state, "o", T, 8192, 1024)
    stream = torch.empty((T, 8192), dtype=torch.float32, device=dev)
    h32 = torch.empty((T, 8192), dtype=torch.float32, device=dev)
    h = torch.empty((T, 8192), dtype=torch.bfloat16, device=dev)
    _bnd1[(T,)](ao, data["stream"], state["attn_residual_gate"], state["pre_ffn_norm"],
                stream, h32, h, H=8192, CH=4096, WRITE32=(T <= 8), EPSA=1e-8, EPSB=1e-5,
                num_warps=8)

    # 3. routing on a side stream, overlapping the pooler GEMM (SGLang's own
    #    step structure; stream fork/join is graph-capturable)
    main_stream = torch.cuda.current_stream()
    side = state["side"]
    side.wait_stream(main_stream)
    with torch.cuda.stream(side):
        if T <= 8:
            rout = torch.empty((T, 256), dtype=torch.float32, device=dev)
            _router_gemv[(256, T)](h32, state["router_hi_nat"], state["router_lo_nat"], rout,
                                   K=8192, N=256, BK=1024, num_warps=8)
        else:
            rout = (torch.mm(h, state["router_hi"], out_dtype=torch.float32)
                    + torch.mm(h, state["router_lo"], out_dtype=torch.float32))
        ids = torch.empty((T, 8), dtype=torch.int32, device=dev)
        slot_ids = torch.empty((T, 8), dtype=torch.int32, device=dev)
        topk_w = torch.empty((T, 8), dtype=torch.float32, device=dev)
        _route_top8[(T,)](rout, state["router_bias"], data["local_start"], ids, slot_ids,
                          topk_w, N=256, K=8, MUL=0.1767766952966369, num_warps=4)
        if not torch.cuda.is_current_stream_capturing():
            for t_ in (ids, slot_ids, topk_w, rout):
                t_.record_stream(main_stream)

    # 4. pooler on the main stream (overlaps the routing above), then experts
    po = proj_run(_proj_conf("pooler", T), h, state, "pooler", T, 4096, 8192)
    p = torch.empty((T, 4096), dtype=torch.bfloat16, device=dev)
    _pnorm[(T,)](po, state["pre_expert_norm"], p, N=4096, EPS=1e-5, num_warps=8)
    main_stream.wait_stream(side)
    y = _x10_experts(p, topk_w, slot_ids, state)
    # 5. unpooler + fused boundary 2 (gain -> rms -> gated residual -> next norm)
    hidden = torch.empty((T, 8192), dtype=torch.bfloat16, device=dev)
    stream2 = torch.empty((T, 8192), dtype=torch.float32, device=dev)
    if T <= 8:
        unpo = proj_run(("dotslice", 16, 64, 128, 8, 4, 3), y, state,
                        "unpooler", T, 1024, 4096)
        _bnd2[(T,)](unpo, stream, state["post_ffn_norm"], state["ffn_residual_gate"],
                    state["next_pre_attn_norm"], stream2, hidden,
                    Q=1024, H=8192, CH=4096, SLICED=True, EPSA=1e-8, EPSB=1e-5,
                    num_warps=8)
    else:
        unpo = proj_run(_proj_conf("unpooler", T), y, state, "unpooler", T, 8192, 4096)
        _bnd2[(T,)](unpo, stream, state["post_ffn_norm"], state["ffn_residual_gate"],
                    state["next_pre_attn_norm"], stream2, hidden,
                    Q=8192, H=8192, CH=4096, SLICED=False, EPSA=1e-8, EPSB=1e-5,
                    num_warps=8)
    return hidden, stream2, ids
