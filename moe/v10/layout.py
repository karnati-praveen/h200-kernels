"""v10 MoE weight layout: NVFP4 experts repacked into m16n8k16 A-fragment order.

The repack is a pure permutation of the original bytes (pack_expert / unpack_expert
round-trip exactly), so the weights stay NVFP4. Depends only on torch, so prepare()
can run it on the GPU and the M0 tests can run it on the CPU.

Swap-AB: weight rows are the mma M side, tokens the N side.

Packed shapes, per expert, with RT rows per CTA tile and KB = 64 K per warp block:
  wq uint8 [N/RT, K/64, RT/16, 32, 16]   tile, k-block, strip, lane, 16 bytes
  sq uint8 [N/RT, K/256, RT/16, 32, 8]   tile, 4-k-block group, strip, lane, 8 e4m3 bytes
A work item (tile, run of k-blocks) is one contiguous byte range: every k-block puts
the RT/16 strips' 512 B side by side, so a CTA's warps read RT*32 B contiguously.
sq is exactly as large as the original scales (no duplication: scale bytes are 1/8 of the
weight bytes, so copying them per lane would add ~37% traffic).

Lane l of a strip (g = l // 4, t = l % 4) loads 16 B = 4 little-endian u32 words.
Word j is mma k-step j. Inside an mma only the pairing of A and B along k matters, so the
mma's logical k (2t + 8*(p // 2) + e) is mapped to real k = 16t + 4j + 2*(p // 2) + e:
thread t then owns real k 16t .. 16t+15 of every 64-K block. Its B registers for the 4 steps
are one contiguous 32 B load of x, and its weights are exactly one scale group (group t).
Nibble q of a word (bits 4q..4q+3) is pair p = q % 4, element e = q // 4, and pair p is A
register a{2p}, a{2p+1}:
  p0 row g    k 16t+4j+e      p1 row g+8  k 16t+4j+e
  p2 row g    k 16t+4j+2+e    p3 row g+8  k 16t+4j+2+e
so one word decodes to the four bf16x2 A registers of one mma with
  pr_p = ((w >> 4p) & 0x00070007) << 6 | ((w >> 4p) & 0x00080008) << 12   (= e2m1 * 2^-126)
  a_p  = pr_p * S_h   (mul.rn.bf16x2; S_h = bf16(e4m3 * 2^118) of row half h = p % 2)
so a = e2m1 * scale * 2^-8, exact and normal in bf16; the epilogue multiplies by gs * 2^8.
Scales: lane (g, t) loads 8 bytes per 4-k-block group c; byte h*4 + b is row g + 8h, scale
group t of k-block 4c + b. Every byte is used by exactly one lane (no duplication).

w13 rows are interleaved per strip: strip s holds gate rows 8s..8s+7 (rows 0-7) and up rows
8s..8s+7 (rows 8-15). An mma's C rows g and g+8 are then gate and up of the same unit for
the same thread, so silu(gate) * up can run in registers when K is not split.
"""

import torch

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
