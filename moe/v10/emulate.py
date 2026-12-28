"""CPU model of what the v10 CUDA kernels compute, lane by lane, from the packed layout.

decode_* reproduce the exact integer and bf16 operations the kernel will run, so a
bit-exact match against nvfp4.dequantize here pins down the layout and the decode
formula before any GPU time is spent. gemm / expert_forward model the mma data flow
(swap-AB, fp32 accumulation per k16 step, epilogue global scale, bf16 intermediate).
"""

import torch

from layout import KB, OUT_BIAS, SCALE_BIAS, STRIP, lane_maps

_BF = torch.bfloat16


def bits_to_bf16(bits: torch.Tensor) -> torch.Tensor:
    """int64 holding 16-bit patterns -> bf16 with those bits."""
    b = bits.to(torch.int32)
    return torch.where(b >= 32768, b - 65536, b).to(torch.int16).view(_BF)


def decode_weight_words(wq: torch.Tensor) -> torch.Tensor:
    """uint8 [..., 16] (one lane's load) -> bf16 [..., 4 words, 4 pairs, 2 elems] = e2m1 * 2^-126.

    Kernel: x = w >> 4p; pr = ((x & 0x00070007) << 6) | ((x & 0x00080008) << 12)."""
    w = wq.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF            # [..., 4]
    x = w.unsqueeze(-1) >> (4 * torch.arange(4, device=wq.device))                # [..., 4, 4]
    pair = (((x & 0x00070007) << 6) | ((x & 0x00080008) << 12)) & 0xFFFFFFFF
    bits = torch.stack((pair & 0xFFFF, pair >> 16), dim=-1)                       # [..., 4, 4, 2]
    return bits_to_bf16(bits)


def decode_scale_bytes(sq: torch.Tensor) -> torch.Tensor:
    """uint8 e4m3 -> bf16 S = e4m3 * 2^118. Kernel: cvt e4m3 -> f16 -> f32, * 2^118, cvt.rn.bf16."""
    return (sq.contiguous().view(torch.float8_e4m3fn).float() * SCALE_BIAS).to(_BF)


def decode_fragments(wq: torch.Tensor, sq: torch.Tensor) -> torch.Tensor:
    """bf16 A values [T, KBn, S, 32, 4 words, 4 pairs, 2 elems] = e2m1 * scale * 2^-8 (exact).
    Pair p of k-block kb uses scale byte (p % 2) * 4 + kb % 4 of group kb // 4."""
    v = decode_weight_words(wq)
    nt, c, s = sq.shape[:3]
    sk = sq.view(nt, c, s, 32, 2, 4).permute(0, 1, 5, 2, 3, 4).reshape(nt, 4 * c, s, 32, 2)
    sb = decode_scale_bytes(sk)                                                    # [..., h]
    s_p = sb[..., torch.arange(4, device=wq.device) % 2]                           # [..., p]
    return v * s_p[..., None, :, None]


def fragments_to_matrix(frag: torch.Tensor, perm: torch.Tensor | None = None) -> torch.Tensor:
    """[T, KBn, S, 32, 4, 4, 2] values -> [N, K] in the original row order."""
    nt, kbn, s = frag.shape[:3]
    n, k = nt * s * STRIP, kbn * KB
    row, kk = lane_maps(frag.device)
    q = frag.transpose(-1, -2).reshape(nt, kbn, s, 32, 4, 8)                      # nibble q = 4e + p
    tile = torch.zeros((nt, kbn, s, STRIP, KB), dtype=frag.dtype, device=frag.device)
    tile[:, :, :, row, kk] = q
    m = tile.permute(0, 2, 3, 1, 4).reshape(n, k)
    if perm is not None:
        out = torch.empty_like(m)
        out[perm] = m
        m = out
    return m


def gemm(wq, sq, gs, x: torch.Tensor, perm=None) -> torch.Tensor:
    """x bf16 [r, K] @ W.T -> fp32 [r, N], modelled as the kernel runs it: decoded bf16 A
    tiles, bf16 B = x, fp32 accumulation one k16 step at a time, times gs * 2^8 in the epilogue."""
    a = fragments_to_matrix(decode_fragments(wq, sq), perm).float()               # [N, K], bf16-exact
    xb = x.to(_BF).float()
    acc = torch.zeros((x.shape[0], a.shape[0]), dtype=torch.float32)
    for k0 in range(0, a.shape[1], 16):
        acc += xb[:, k0:k0 + 16] @ a[:, k0:k0 + 16].T
    return acc * (float(gs) * OUT_BIAS)


def post_norm(y: torch.Tensor, w: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """The template's post_expert_norm: scale by (1 + w), round to bf16, RMSNorm."""
    y = (y.float() * (1.0 + w.float())).to(_BF).float()
    return y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)


def expert_forward(x, p13, p2, gs13, gs2, inter: int, perm13) -> torch.Tensor:
    """One expert on its tokens x bf16 [r, H]: gemm1 -> silu(gate) * up rounded to bf16 ->
    gemm2 -> fp32 y [r, H] (before the post norm)."""
    h = gemm(*p13, gs13, x, perm13)
    act = (torch.nn.functional.silu(h[:, :inter]) * h[:, inter:]).to(_BF)
    return gemm(*p2, gs2, act)


def moe_forward(x, topk_ids, topk_w, packs, post_norm_w, inter: int, perm13, local=(0, 32)):
    """The full local MoE output, bf16 [M, H], from the packed experts. packs[e] = (p13, p2, gs13, gs2)."""
    out = torch.zeros(x.shape, dtype=torch.float32)
    lo, hi = local
    for e in sorted(set(topk_ids.flatten().tolist())):
        if not lo <= e < hi:
            continue
        tok, slot = (topk_ids == e).nonzero(as_tuple=True)
        p13, p2, gs13, gs2 = packs[e - lo]
        y = expert_forward(x[tok], p13, p2, gs13, gs2, inter, perm13)
        out.index_add_(0, tok, post_norm(y, post_norm_w) * topk_w[tok, slot].unsqueeze(1))
    return out.to(_BF)
