"""CUDA source for the v10 MoE kernels (built with load_inline, -arch=sm_90a).

route       one CTA: local pairs grouped by expert -> row_of (token per pair), pair_slot
            (flat token*8 + slot), e_cnt / e_off per local expert, act (active experts, then -1)
moe_gemm    grid (N/128 * SK, slots): one CTA = one active expert x one 128-row weight tile x
            one K slice; 8 warps, warp s streams strip s. Swap-AB m16n8k16: weights are A
            (decoded in registers), the expert's tokens are B in n8 tiles (NB per pass).
            GU: rows are w13's gate/up interleave, written back to logical columns.
            ATOMIC: K is split across CTAs and partials are added in fp32.
decode_dump writes the A registers moe_gemm decodes, for the bit-exact self-test.

Layout and decode: see layout.py (thread t owns real k 16t..16t+15 of each 64-K block).
"""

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
        constexpr bool LEANX = NB >= 4;  // wide token tiles: load x per mma pair (2 regs) instead of 8 regs per nb
        uint32_t xw[LEANX ? 1 : NB][8];
        if (!LEANX) {
#pragma unroll
          for (int nb = 0; nb < NB; nb++) {
            const uint4* xp = (const uint4*)(xr[nb] + (i + u) * 64);
            uint4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
            xw[nb][0] = x0.x; xw[nb][1] = x0.y; xw[nb][2] = x0.z; xw[nb][3] = x0.w;
            xw[nb][4] = x1.x; xw[nb][5] = x1.y; xw[nb][6] = x1.z; xw[nb][7] = x1.w;
          }
        }
        const uint32_t w[4] = {a[u].x, a[u].y, a[u].z, a[u].w};
#pragma unroll
        for (int j = 0; j < 4; j++) {
          uint32_t A[4];
          decode_word(w[j], S0, S1, A);
#pragma unroll
          for (int nb = 0; nb < NB; nb++) {
            if (LEANX) {
              const uint2 xx = __ldg(((const uint2*)(xr[nb] + (i + u) * 64)) + j);
              mma16816(acc[nb], A[0], A[1], A[2], A[3], xx.x, xx.y);
            } else {
              mma16816(acc[nb], A[0], A[1], A[2], A[3], xw[LEANX ? 0 : nb][2 * j], xw[LEANX ? 0 : nb][2 * j + 1]);
            }
          }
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
  GEMM_CASE(8, 4, true, true)
  GEMM_CASE(1, 4, true, false)
  GEMM_CASE(2, 4, true, false)
  GEMM_CASE(4, 4, true, false)
  GEMM_CASE(8, 4, true, false)
  GEMM_CASE(1, 4, false, true)
  GEMM_CASE(2, 4, false, true)
  GEMM_CASE(4, 4, false, true)
  GEMM_CASE(8, 4, false, true)
  GEMM_CASE(1, 4, false, false)
  GEMM_CASE(2, 4, false, false)
  GEMM_CASE(4, 4, false, false)
  GEMM_CASE(8, 4, false, false)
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
  GEMM_ACT_CASE(8)
  TORCH_CHECK(false, "gemm_act: unsupported NB");
}

void decode_dump(torch::Tensor wq, torch::Tensor sq, torch::Tensor out, int64_t T, int64_t KBn) {
  decode_dump_kernel<<<1024, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
      (const uint4*)wq.data_ptr(), (const uint2*)sq.data_ptr(), (uint32_t*)out.data_ptr(), (int)T, (int)KBn);
}

// ---- probes (M8): same grid / indexing as moe_gemm_kernel<1,4,...>, with parts of the work removed ----
// MODE 0: weight+scale loads only (XOR sink). MODE 1: decode + mma on registers, no weight loads.
// MODE 2: mma on (weight xor i) fragments, no decode, no weight loads.
template <int MODE>
__global__ void __launch_bounds__(256, 2)
probe_kernel(const bf16* __restrict__ xin, const uint4* __restrict__ wq, const uint2* __restrict__ sq,
             const int* __restrict__ e_cnt, const int* __restrict__ act, float* __restrict__ out,
             int K, int N, int SK) {
  const int e = act[blockIdx.y];
  if (e < 0) return;
  const int cnt = e_cnt[e];
  const int lane = threadIdx.x & 31, s = threadIdx.x >> 5, t = lane & 3;
  const int T = N / 128, KBn = K / 64;
  const int tile = blockIdx.x / SK, ks = blockIdx.x % SK;
  const int KBS = KBn / SK, kb0 = ks * KBS;
  const uint4* wp = wq + ((((size_t)e * T + tile) * KBn + kb0) * 8 + s) * 32 + lane;
  const uint2* sp = sq + ((((size_t)e * T + tile) * (KBn / 4) + kb0 / 4) * 8 + s) * 32 + lane;
  uint32_t sink = 0;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  const uint4* xp = (const uint4*)(xin + 16 * t);
  const uint4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
  const uint32_t xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
  const int passes = (cnt + 7) / 8;
  for (int pass = 0; pass < passes; pass++) {
    uint4 a[4];
    uint2 sc;
#pragma unroll
    for (int u = 0; u < 4; u++) a[u] = ld_stream(wp + (size_t)u * 256);
    sc = ld_stream2(sp);
    for (int i = 0; i < KBS; i += 4) {
      uint4 na[4];
      uint2 nsc;
      const bool more = i + 4 < KBS;
      if (MODE == 0 && more) {
#pragma unroll
        for (int u = 0; u < 4; u++) na[u] = ld_stream(wp + (size_t)(i + 4 + u) * 256);
        nsc = ld_stream2(sp + (size_t)((i + 4) / 4) * 256);
      }
#pragma unroll
      for (int u = 0; u < 4; u++) {
        if (MODE == 0) {
          sink ^= a[u].x ^ a[u].y ^ a[u].z ^ a[u].w;
        } else {
          const uint32_t S0 = scale2(sc.x >> (8 * u));
          const uint32_t S1 = scale2(sc.y >> (8 * u));
          const uint32_t w[4] = {a[u].x ^ (uint32_t)i, a[u].y, a[u].z, a[u].w};
#pragma unroll
          for (int j = 0; j < 4; j++) {
            uint32_t A[4];
            if (MODE == 1) {
              decode_word(w[j], S0, S1, A);
            } else {
              A[0] = w[j]; A[1] = w[j] + S0; A[2] = w[j] ^ S1; A[3] = w[j] + 1u;
            }
            mma16816(acc, A[0], A[1], A[2], A[3], xw[2 * j], xw[2 * j + 1]);
          }
        }
      }
      if (MODE == 0) {
        sink ^= sc.x ^ sc.y;
        if (more) {
#pragma unroll
          for (int u = 0; u < 4; u++) a[u] = na[u];
          sc = nsc;
        }
      }
    }
  }
  out[((size_t)blockIdx.y * gridDim.x + blockIdx.x) * 256 + threadIdx.x] =
      __uint_as_float(sink) + acc[0] + acc[1] + acc[2] + acc[3];
}

// plain 128-bit streaming read of n16 uint4 words, grid-stride (DRAM roofline reference)
__global__ void __launch_bounds__(256) probe_stream_kernel(const uint4* __restrict__ p, size_t n16, uint32_t* out) {
  uint32_t sink = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n16; i += (size_t)gridDim.x * blockDim.x) {
    uint4 v = ld_stream(p + i);
    sink ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] = sink;
}

void moe_probe(int64_t mode, torch::Tensor x, torch::Tensor wq, torch::Tensor sq, torch::Tensor e_cnt,
               torch::Tensor act, torch::Tensor out, int64_t K, int64_t N, int64_t SK, int64_t slots) {
  TORCH_CHECK(N % 128 == 0 && K % 256 == 0 && (K / 64) % SK == 0 && ((K / 64) / SK) % 4 == 0, "probe: bad tiling");
  dim3 grid((N / 128) * SK, slots);
  auto st = c10::cuda::getCurrentCUDAStream();
#define PROBE_CASE(M_) \
  if (mode == M_) { \
    probe_kernel<M_><<<grid, 256, 0, st>>>((const bf16*)x.data_ptr(), (const uint4*)wq.data_ptr(), \
        (const uint2*)sq.data_ptr(), (const int*)e_cnt.data_ptr(), (const int*)act.data_ptr(), \
        (float*)out.data_ptr(), (int)K, (int)N, (int)SK); \
    return; }
  PROBE_CASE(0)
  PROBE_CASE(1)
  PROBE_CASE(2)
  TORCH_CHECK(false, "probe: bad mode");
}

void moe_probe_stream(torch::Tensor wq, int64_t n16, torch::Tensor out) {
  probe_stream_kernel<<<132 * 8, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
      (const uint4*)wq.data_ptr(), (size_t)n16, (uint32_t*)out.data_ptr());
}


// ---- wgmma path (M11): weights decoded once per 64 tokens, tensor-core work on wgmma instead of mma.sync ----
// wgmma exists only in the sm_90a build; torch also builds plain sm_90, where these are no-ops (the autotune check then rejects kind 8)
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define WG_OK 1
#endif
#ifdef WG_OK
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
#else
__device__ __forceinline__ void wg_fence() {}
__device__ __forceinline__ void wg_commit() {}
__device__ __forceinline__ void wg_wait0() {}
#endif
__device__ __forceinline__ void proxy_fence() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }

// no-swizzle K-major B descriptor: start addr, LBO 128 B (next 8-wide k chunk), SBO 1024 B (next 8 tokens)
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32);
}

__device__ __forceinline__ void wgmma64(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  #ifdef WG_OK
  asm volatile(
      "{\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "{%32, %33, %34, %35}, %36, 1, 1, 1, 0;\n"
      "}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));
#endif
}

// grid (N/128, slots); K whole (no split). ACT: gate/up layout, writes bf16 silu(gate)*up to act_out; else fp32 out.
template <bool ACT, int MODE = 0>
__global__ void __launch_bounds__(256, 2)
moe_wg_kernel(const bf16* __restrict__ xin, const uint4* __restrict__ wq, const uint2* __restrict__ sq,
              const float* __restrict__ gs, const int* __restrict__ row_of, const int* __restrict__ e_off,
              const int* __restrict__ e_cnt, const int* __restrict__ act, float* __restrict__ out,
              int K, int N, bf16* __restrict__ act_out) {
  __shared__ __align__(128) unsigned char xs[5][8192];  // WGS = 5 stages, prefetch distance 4 k-blocks
  const int e = act[blockIdx.y];
  if (e < 0) return;
  const int cnt = e_cnt[e], off = e_off[e];
  const int lane = threadIdx.x & 31, s = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int T = N / 128, KBn = K / 64;
  const int tile = blockIdx.x;
  const uint4* wp = wq + ((((size_t)e * T + tile) * KBn) * 8 + s) * 32 + lane;
  const uint2* sp = sq + ((((size_t)e * T + tile) * (KBn / 4)) * 8 + s) * 32 + lane;
  const float osc = gs[e] * 256.f;
  const int tid = threadIdx.x;

  for (int c0 = 0; c0 < cnt; c0 += 64) {
    // this thread stages 2 x 16 B of the x tile per k-block: chunk q = tid + 256 r -> token n = q >> 3, k chunk c = q & 7
    const bf16* xsrc[2];
    uint32_t sdst[2];
#pragma unroll
    for (int r = 0; r < 2; r++) {
      const int q = tid + 256 * r, n = q >> 3, c = q & 7;
      const int idx = min(c0 + n, cnt - 1);
      xsrc[r] = xin + (size_t)row_of[off + idx] * K + c * 8;
      sdst[r] = (uint32_t)((n >> 3) * 1024 + c * 128 + (n & 7) * 16);
    }
    const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(&xs[0][0]);
    float acc[32];
#pragma unroll
    for (int i = 0; i < 32; i++) acc[i] = 0.f;

#pragma unroll
    for (int p = 0; p < 4; p++) {
#pragma unroll
      for (int r = 0; r < 2; r++) cp16(sbase + (uint32_t)(p * 8192) + sdst[r], xsrc[r] + (size_t)p * 64);
      cp_commit();
    }

    uint4 a[4];
    uint2 sc;
#pragma unroll
    for (int u = 0; u < 4; u++) a[u] = ld_stream(wp + (size_t)u * 256);
    sc = ld_stream2(sp);

    for (int i = 0; i < KBn; i += 4) {
      uint4 na[4];
      uint2 nsc;
      const bool more = i + 4 < KBn;
      if (more && MODE != 5) {
#pragma unroll
        for (int u = 0; u < 4; u++) na[u] = ld_stream(wp + (size_t)(i + 4 + u) * 256);
        nsc = ld_stream2(sp + (size_t)((i + 4) / 4) * 256);
      }
#pragma unroll
      for (int u = 0; u < 4; u++) {
        const int kb = i + u;
        cp_wait<3>();
        if (MODE != 3) proxy_fence();
        __syncthreads();
        if (kb + 4 < KBn && MODE != 4) {
          const uint32_t nb_ = sbase + (uint32_t)(((kb + 4) % 5) * 8192);
#pragma unroll
          for (int r = 0; r < 2; r++) cp16(nb_ + sdst[r], xsrc[r] + (size_t)(kb + 4) * 64);
        }
        cp_commit();
        const uint32_t sb = sbase + (uint32_t)((kb % 5) * 8192);
        const uint32_t S0 = scale2(sc.x >> (8 * u));
        const uint32_t S1 = scale2(sc.y >> (8 * u));
        const uint32_t w[4] = {a[u].x, a[u].y, a[u].z, a[u].w};
        uint32_t A[4][4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
          if (MODE == 2) { A[j][0] = w[j]; A[j][1] = w[j] ^ S0; A[j][2] = w[j] + S1; A[j][3] = w[j] + 7u; }
          else decode_word(w[j], S0, S1, A[j]);
        }
        wg_fence();
#pragma unroll
        for (int j = 0; j < 4; j++) {
          if (MODE == 1) { acc[j] += __uint_as_float(A[j][0] ^ A[j][1] ^ A[j][2] ^ A[j][3]); }
          else wgmma64(acc, A[j][0], A[j][1], A[j][2], A[j][3], wg_desc(sb + j * 256));
        }
        wg_commit();
        wg_wait0();
      }
      if (more) {
#pragma unroll
        for (int u = 0; u < 4; u++) a[u] = na[u];
        sc = nsc;
      }
    }
    cp_wait<0>();
    __syncthreads();

    // D fragment j: block nb = j >> 2, q = j & 3 -> row g (q < 2) / g + 8, token 8 nb + 2t + (q & 1)
#pragma unroll
    for (int nb = 0; nb < 8; nb++) {
      if (ACT) {
        const int unit = (tile * 8 + s) * 8 + g, I = N / 2;
#pragma unroll
        for (int q = 0; q < 2; q++) {
          const int idx = c0 + nb * 8 + 2 * t + q;
          if (idx >= cnt) continue;
          const float gt = acc[nb * 4 + q] * osc, up = acc[nb * 4 + q + 2] * osc;
          // K-permuted store (logical order j, h, t, e inside each 64 block) so the next wgmma gemm reads it as is
          const int r = unit & 63, pos = ((r >> 2) & 3) * 16 + ((r >> 1) & 1) * 8 + (r >> 4) * 2 + (r & 1);
          act_out[(size_t)(off + idx) * I + (unit & ~63) + pos] = __float2bfloat16_rn(gt / (1.f + expf(-gt)) * up);
        }
      } else {
#pragma unroll
        for (int q = 0; q < 4; q++) {
          const int idx = c0 + nb * 8 + 2 * t + (q & 1);
          if (idx >= cnt) continue;
          const int col = tile * 128 + s * 16 + g + (q >> 1) * 8;
          out[(size_t)(off + idx) * N + col] = acc[nb * 4 + q] * osc;
        }
      }
    }
  }
}

void moe_wg(torch::Tensor x, torch::Tensor wq, torch::Tensor sq, torch::Tensor gs, torch::Tensor row_of,
            torch::Tensor e_off, torch::Tensor e_cnt, torch::Tensor act, torch::Tensor out,
            int64_t K, int64_t N, int64_t slots, bool fused_act) {
  TORCH_CHECK(N % 128 == 0 && K % 256 == 0, "moe_wg: bad tiling");
  dim3 grid(N / 128, slots);
  auto st = c10::cuda::getCurrentCUDAStream();
  if (fused_act) {
    moe_wg_kernel<true><<<grid, 256, 0, st>>>(
        (const bf16*)x.data_ptr(), (const uint4*)wq.data_ptr(), (const uint2*)sq.data_ptr(),
        (const float*)gs.data_ptr(), (const int*)row_of.data_ptr(), (const int*)e_off.data_ptr(),
        (const int*)e_cnt.data_ptr(), (const int*)act.data_ptr(), nullptr, (int)K, (int)N, (bf16*)out.data_ptr());
  } else {
    moe_wg_kernel<false><<<grid, 256, 0, st>>>(
        (const bf16*)x.data_ptr(), (const uint4*)wq.data_ptr(), (const uint2*)sq.data_ptr(),
        (const float*)gs.data_ptr(), (const int*)row_of.data_ptr(), (const int*)e_off.data_ptr(),
        (const int*)e_cnt.data_ptr(), (const int*)act.data_ptr(), (float*)out.data_ptr(), (int)K, (int)N, nullptr);
  }
}

__global__ void wg_flag_kernel(int* o) {
#ifdef WG_OK
  *o = 1;
#else
  *o = 0;
#endif
}
int64_t moe_wg_built() {
  int* d; int h = -1;
  cudaMalloc(&d, 4);
  wg_flag_kernel<<<1, 1, 0, c10::cuda::getCurrentCUDAStream()>>>(d);
  cudaMemcpy(&h, d, 4, cudaMemcpyDeviceToHost);
  cudaFree(d);
  return h;
}

void moe_wg_probe(torch::Tensor x, torch::Tensor wq, torch::Tensor sq, torch::Tensor gs, torch::Tensor row_of,
                  torch::Tensor e_off, torch::Tensor e_cnt, torch::Tensor act, torch::Tensor out,
                  int64_t K, int64_t N, int64_t slots, int64_t mode) {
  dim3 grid(N / 128, slots);
  auto st = c10::cuda::getCurrentCUDAStream();
#define WGP(M_) if (mode == M_) { moe_wg_kernel<false, M_><<<grid, 256, 0, st>>>(         (const bf16*)x.data_ptr(), (const uint4*)wq.data_ptr(), (const uint2*)sq.data_ptr(),         (const float*)gs.data_ptr(), (const int*)row_of.data_ptr(), (const int*)e_off.data_ptr(),         (const int*)e_cnt.data_ptr(), (const int*)act.data_ptr(), (float*)out.data_ptr(), (int)K, (int)N, nullptr); return; }
  WGP(0) WGP(1) WGP(2) WGP(3) WGP(4) WGP(5)
}
std::vector<int64_t> moe_wg_attrs() {
  cudaFuncAttributes a;
  cudaFuncGetAttributes(&a, moe_wg_kernel<false, 0>);
  cudaFuncAttributes b;
  cudaFuncGetAttributes(&b, moe_gemm_kernel<1, 4, true, false, 2, true>);
  return {a.numRegs, (int64_t)a.localSizeBytes, (int64_t)a.sharedSizeBytes, b.numRegs, (int64_t)b.localSizeBytes};
}

__device__ __forceinline__ void wgmma32(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#ifdef WG_OK
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "setp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, "
      "{%16, %17, %18, %19}, %20, p, 1, 1, 0;\n"
      "}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));
#endif
}

// grid (N/256, slots), 512 threads. Warp s: tile 2*blockIdx.x + (s >> 3), strip s & 7. MODE 4: no x staging (timing only).
template <bool ACT, int MODE = 0>
__global__ void __launch_bounds__(512, 1)
moe_wg2_kernel(const bf16* __restrict__ xin, const uint4* __restrict__ wq, const uint2* __restrict__ sq,
               const float* __restrict__ gs, const int* __restrict__ row_of, const int* __restrict__ e_off,
               const int* __restrict__ e_cnt, const int* __restrict__ act, float* __restrict__ out,
               int K, int N, bf16* __restrict__ act_out) {
  __shared__ __align__(128) unsigned char xs[5][4096];
  const int e = act[blockIdx.y];
  if (e < 0) return;
  const int cnt = e_cnt[e], off = e_off[e];
  const int tid = threadIdx.x;
  const int lane = tid & 31, s = tid >> 5, g = lane >> 2, t = lane & 3;
  const int T = N / 128, KBn = K / 64;
  const int tile = blockIdx.x * 2 + (s >> 3), strip = s & 7;
  const uint4* wp = wq + ((((size_t)e * T + tile) * KBn) * 8 + strip) * 32 + lane;
  const uint2* sp = sq + ((((size_t)e * T + tile) * (KBn / 4)) * 8 + strip) * 32 + lane;
  const float osc = gs[e] * 256.f;
  const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(&xs[0][0]);

  for (int c0 = 0; c0 < cnt; c0 += 32) {
    // threads 0..255 stage one 16 B chunk of the 32-token x tile per k-block: token n = tid >> 3, k chunk c = tid & 7
    const int n_ = (tid >> 3) & 31, c_ = tid & 7;
    const bf16* xsrc = xin + (size_t)row_of[off + min(c0 + n_, cnt - 1)] * K + c_ * 8;
    const uint32_t sdst = (uint32_t)((n_ >> 3) * 1024 + c_ * 128 + (n_ & 7) * 16);
    const bool stager = tid < 256 && MODE != 4;
    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; i++) acc[i] = 0.f;

#pragma unroll
    for (int p = 0; p < 4; p++) {
      if (stager) cp16(sbase + (uint32_t)(p * 4096) + sdst, xsrc + (size_t)p * 64);
      cp_commit();
    }

    uint4 a[4];
    uint2 sc;
#pragma unroll
    for (int u = 0; u < 4; u++) a[u] = ld_stream(wp + (size_t)u * 256);
    sc = ld_stream2(sp);

    for (int i = 0; i < KBn; i += 4) {
      uint4 na[4];
      uint2 nsc;
      const bool more = i + 4 < KBn;
      if (more && MODE != 5) {
#pragma unroll
        for (int u = 0; u < 4; u++) na[u] = ld_stream(wp + (size_t)(i + 4 + u) * 256);
        nsc = ld_stream2(sp + (size_t)((i + 4) / 4) * 256);
      }
#pragma unroll
      for (int u = 0; u < 4; u++) {
        const int kb = i + u;
        cp_wait<3>();
        proxy_fence();
        __syncthreads();
        if (stager && kb + 4 < KBn) cp16(sbase + (uint32_t)(((kb + 4) % 5) * 4096) + sdst, xsrc + (size_t)(kb + 4) * 64);
        cp_commit();
        const uint32_t sb = sbase + (uint32_t)((kb % 5) * 4096);
        const uint32_t S0 = scale2(sc.x >> (8 * u));
        const uint32_t S1 = scale2(sc.y >> (8 * u));
        const uint32_t w[4] = {a[u].x, a[u].y, a[u].z, a[u].w};
        uint32_t A[4][4];
#pragma unroll
        for (int j = 0; j < 4; j++) decode_word(w[j], S0, S1, A[j]);
        wg_fence();
#pragma unroll
        for (int j = 0; j < 4; j++) wgmma32(acc, A[j][0], A[j][1], A[j][2], A[j][3], wg_desc(sb + j * 256));
        wg_commit();
        wg_wait0();
      }
      if (more) {
#pragma unroll
        for (int u = 0; u < 4; u++) a[u] = na[u];
        sc = nsc;
      }
    }
    cp_wait<0>();
    __syncthreads();

#pragma unroll
    for (int nb = 0; nb < 4; nb++) {
      if (ACT) {
        const int unit = (tile * 8 + strip) * 8 + g, I = N / 2;
#pragma unroll
        for (int q = 0; q < 2; q++) {
          const int idx = c0 + nb * 8 + 2 * t + q;
          if (idx >= cnt) continue;
          const float gt = acc[nb * 4 + q] * osc, up = acc[nb * 4 + q + 2] * osc;
          const int r = unit & 63, pos = ((r >> 2) & 3) * 16 + ((r >> 1) & 1) * 8 + (r >> 4) * 2 + (r & 1);
          act_out[(size_t)(off + idx) * I + (unit & ~63) + pos] = __float2bfloat16_rn(gt / (1.f + expf(-gt)) * up);
        }
      } else {
#pragma unroll
        for (int q = 0; q < 4; q++) {
          const int idx = c0 + nb * 8 + 2 * t + (q & 1);
          if (idx >= cnt) continue;
          const int col = tile * 128 + strip * 16 + g + (q >> 1) * 8;
          out[(size_t)(off + idx) * N + col] = acc[nb * 4 + q] * osc;
        }
      }
    }
  }
}

void moe_wg2(torch::Tensor x, torch::Tensor wq, torch::Tensor sq, torch::Tensor gs, torch::Tensor row_of,
             torch::Tensor e_off, torch::Tensor e_cnt, torch::Tensor act, torch::Tensor out,
             int64_t K, int64_t N, int64_t slots, bool fused_act, int64_t mode) {
  TORCH_CHECK(N % 256 == 0 && K % 256 == 0, "moe_wg2: bad tiling");
  dim3 grid(N / 256, slots);
  auto st = c10::cuda::getCurrentCUDAStream();
#define WG2(ACT_, MODE_) if (fused_act == ACT_ && mode == MODE_) { moe_wg2_kernel<ACT_, MODE_><<<grid, 512, 0, st>>>( \
        (const bf16*)x.data_ptr(), (const uint4*)wq.data_ptr(), (const uint2*)sq.data_ptr(), \
        (const float*)gs.data_ptr(), (const int*)row_of.data_ptr(), (const int*)e_off.data_ptr(), \
        (const int*)e_cnt.data_ptr(), (const int*)act.data_ptr(), ACT_ ? nullptr : (float*)out.data_ptr(), \
        (int)K, (int)N, ACT_ ? (bf16*)out.data_ptr() : nullptr); return; }
  WG2(false, 0) WG2(false, 4) WG2(false, 5) WG2(true, 0) WG2(true, 4)
  TORCH_CHECK(false, "moe_wg2: bad mode");
}

#ifdef WG_OK
__device__ __forceinline__ void wg_wait1() { asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory"); }
#else
__device__ __forceinline__ void wg_wait1() {}
#endif

template <bool ACT, int MODE = 0>
__global__ void __launch_bounds__(512, 1)
moe_wg3_kernel(const bf16* __restrict__ xin, const uint4* __restrict__ wq, const uint2* __restrict__ sq,
               const float* __restrict__ gs, const int* __restrict__ row_of, const int* __restrict__ e_off,
               const int* __restrict__ e_cnt, const int* __restrict__ act, float* __restrict__ out,
               int K, int N, bf16* __restrict__ act_out) {
  extern __shared__ __align__(1024) unsigned char smem3[];
  constexpr int S = 6, D = 4;
  const int e = act[blockIdx.y];
  if (e < 0) return;
  const int cnt = e_cnt[e], off = e_off[e];
  const int tid = threadIdx.x;
  const int lane = tid & 31, s = tid >> 5, g = lane >> 2, t = lane & 3;
  const int T = N / 128, KBn = K / 64;
  const int tile = blockIdx.x * 2 + (s >> 3), strip = s & 7;
  const uint4* wp = wq + ((((size_t)e * T + tile) * KBn) * 8 + strip) * 32 + lane;
  const uint2* sp = sq + ((((size_t)e * T + tile) * (KBn / 4)) * 8 + strip) * 32 + lane;
  const float osc = gs[e] * 256.f;
  const uint32_t sw = (uint32_t)__cvta_generic_to_shared(smem3);
  const uint32_t sx = sw + S * 8192;
  const uint32_t wslot = (uint32_t)tid * 16;

  for (int c0 = 0; c0 < cnt; c0 += 32) {
    const int n_ = (tid >> 3) & 31, c_ = tid & 7;
    const bf16* xsrc = xin + (size_t)row_of[off + min(c0 + n_, cnt - 1)] * K + c_ * 8;
    const uint32_t sdst = (uint32_t)((n_ >> 3) * 1024 + c_ * 128 + (n_ & 7) * 16);
    const bool stager = tid < 256 && MODE != 4;
    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; i++) acc[i] = 0.f;

#pragma unroll
    for (int p = 0; p < D; p++) {
      cp16(sw + (uint32_t)(p * 8192) + wslot, wp + (size_t)p * 256);
      if (stager) cp16(sx + (uint32_t)(p * 4096) + sdst, xsrc + (size_t)p * 64);
      cp_commit();
    }
    uint2 sc = ld_stream2(sp);
    uint2 nsc = KBn > 4 ? ld_stream2(sp + 256) : sc;
    uint32_t A[2][4][4];

    for (int kb = 0; kb < KBn; kb += 2) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int k = kb + h;
        cp_wait<D - 1>();
        proxy_fence();
        __syncthreads();
        if (k + D < KBn) {
          const int ns = (k + D) % S;
          cp16(sw + (uint32_t)(ns * 8192) + wslot, wp + (size_t)(k + D) * 256);
          if (stager) cp16(sx + (uint32_t)(ns * 4096) + sdst, xsrc + (size_t)(k + D) * 64);
        }
        cp_commit();
        if ((k & 3) == 0 && k > 0) {
          sc = nsc;
          if ((k >> 2) + 1 < KBn / 4) nsc = ld_stream2(sp + (size_t)((k >> 2) + 1) * 256);
        }
        const uint4 wv = *(const uint4*)(smem3 + (k % S) * 8192 + wslot);
        const uint32_t S0 = scale2(sc.x >> (8 * (k & 3)));
        const uint32_t S1 = scale2(sc.y >> (8 * (k & 3)));
        const uint32_t w[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
        for (int j = 0; j < 4; j++) decode_word(w[j], S0, S1, A[h][j]);
        wg_fence();
        const uint32_t sb = sx + (uint32_t)((k % S) * 4096);
#pragma unroll
        for (int j = 0; j < 4; j++) wgmma32(acc, A[h][j][0], A[h][j][1], A[h][j][2], A[h][j][3], wg_desc(sb + j * 256));
        wg_commit();
        wg_wait1();
      }
    }
    wg_wait0();
    cp_wait<0>();
    __syncthreads();

#pragma unroll
    for (int nb = 0; nb < 4; nb++) {
      if (ACT) {
        const int unit = (tile * 8 + strip) * 8 + g, I = N / 2;
#pragma unroll
        for (int q = 0; q < 2; q++) {
          const int idx = c0 + nb * 8 + 2 * t + q;
          if (idx >= cnt) continue;
          const float gt = acc[nb * 4 + q] * osc, up = acc[nb * 4 + q + 2] * osc;
          const int r = unit & 63, pos = ((r >> 2) & 3) * 16 + ((r >> 1) & 1) * 8 + (r >> 4) * 2 + (r & 1);
          act_out[(size_t)(off + idx) * I + (unit & ~63) + pos] = __float2bfloat16_rn(gt / (1.f + expf(-gt)) * up);
        }
      } else {
#pragma unroll
        for (int q = 0; q < 4; q++) {
          const int idx = c0 + nb * 8 + 2 * t + (q & 1);
          if (idx >= cnt) continue;
          const int col = tile * 128 + strip * 16 + g + (q >> 1) * 8;
          out[(size_t)(off + idx) * N + col] = acc[nb * 4 + q] * osc;
        }
      }
    }
  }
}

void moe_wg3(torch::Tensor x, torch::Tensor wq, torch::Tensor sq, torch::Tensor gs, torch::Tensor row_of,
             torch::Tensor e_off, torch::Tensor e_cnt, torch::Tensor act, torch::Tensor out,
             int64_t K, int64_t N, int64_t slots, bool fused_act, int64_t mode) {
  TORCH_CHECK(N % 256 == 0 && K % 256 == 0 && K / 64 >= 8, "moe_wg3: bad tiling");
  dim3 grid(N / 256, slots);
  auto st = c10::cuda::getCurrentCUDAStream();
  const int smem = 6 * (8192 + 4096);
  static bool inited = false;
  if (!inited) {
    cudaFuncSetAttribute(moe_wg3_kernel<false, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaFuncSetAttribute(moe_wg3_kernel<false, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaFuncSetAttribute(moe_wg3_kernel<true, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    inited = true;
  }
#define WG3(ACT_, MODE_) if (fused_act == ACT_ && mode == MODE_) { moe_wg3_kernel<ACT_, MODE_><<<grid, 512, smem, st>>>( \
        (const bf16*)x.data_ptr(), (const uint4*)wq.data_ptr(), (const uint2*)sq.data_ptr(), \
        (const float*)gs.data_ptr(), (const int*)row_of.data_ptr(), (const int*)e_off.data_ptr(), \
        (const int*)e_cnt.data_ptr(), (const int*)act.data_ptr(), ACT_ ? nullptr : (float*)out.data_ptr(), \
        (int)K, (int)N, ACT_ ? (bf16*)out.data_ptr() : nullptr); return; }
  WG3(false, 0) WG3(false, 4) WG3(true, 0)
  TORCH_CHECK(false, "moe_wg3: bad mode");
}

__device__ __forceinline__ void mb_init(uint32_t a, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(n) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint32_t a) {
  asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.shared::cta.b64 st, [%0];\n}" :: "r"(a) : "memory");
}
__device__ __forceinline__ void mb_wait(uint32_t a, uint32_t parity) {
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "WAIT_LOOP:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@P1 bra WAIT_DONE;\n"
      "bra WAIT_LOOP;\n"
      "WAIT_DONE:\n"
      "}\n" :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void cp_mb_arrive(uint32_t a) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(a) : "memory");
}

template <bool ACT>
__global__ void __launch_bounds__(544, 1)
moe_wg4_kernel(const bf16* __restrict__ xin, const uint4* __restrict__ wq, const uint2* __restrict__ sq,
               const float* __restrict__ gs, const int* __restrict__ row_of, const int* __restrict__ e_off,
               const int* __restrict__ e_cnt, const int* __restrict__ act, float* __restrict__ out,
               int K, int N, bf16* __restrict__ act_out) {
  constexpr int S = 6;
  __shared__ __align__(1024) unsigned char xs[S][4096];
  __shared__ __align__(8) unsigned long long bars[2 * S];
  const int e = act[blockIdx.y];
  if (e < 0) return;
  const int cnt = e_cnt[e], off = e_off[e];
  const int tid = threadIdx.x;
  const int lane = tid & 31, s = tid >> 5, g = lane >> 2, t = lane & 3;
  const int KBn = K / 64;
  const uint32_t sx = (uint32_t)__cvta_generic_to_shared(&xs[0][0]);
  const uint32_t bb = (uint32_t)__cvta_generic_to_shared(&bars[0]);  // full[i] = bb + 8 i, empty[i] = bb + 8 (S + i)
  if (tid == 0) {
    for (int i = 0; i < S; i++) { mb_init(bb + 8 * i, 32); mb_init(bb + 8 * (S + i), 16); }
  }
  __syncthreads();

  if (s == 16) {  // ------------------------------------------------ producer: token tile
    int base = 0;
    for (int c0 = 0; c0 < cnt; c0 += 32) {
      const bf16* xp[8];
      uint32_t sd[8];
#pragma unroll
      for (int r = 0; r < 8; r++) {
        const int q = lane + 32 * r, n = q >> 3, c = q & 7;
        xp[r] = xin + (size_t)row_of[off + min(c0 + n, cnt - 1)] * K + c * 8;
        sd[r] = (uint32_t)((n >> 3) * 1024 + c * 128 + (n & 7) * 16);
      }
      for (int kb = 0; kb < KBn; kb++) {
        const int it = base + kb, st = it % S;
        mb_wait(bb + 8 * (S + st), ((it / S) & 1) ^ 1);
#pragma unroll
        for (int r = 0; r < 8; r++) cp16(sx + (uint32_t)(st * 4096) + sd[r], xp[r] + (size_t)kb * 64);
        cp_mb_arrive(bb + 8 * st);
      }
      base += KBn;
    }
    return;
  }

  // ---------------------------------------------------- consumers (warps 0..15)
  const int T = N / 128;
  const int tile = blockIdx.x * 2 + (s >> 3), strip = s & 7;
  const uint4* wp = wq + ((((size_t)e * T + tile) * KBn) * 8 + strip) * 32 + lane;
  const uint2* sp = sq + ((((size_t)e * T + tile) * (KBn / 4)) * 8 + strip) * 32 + lane;
  const float osc = gs[e] * 256.f;
  int base = 0;
  for (int c0 = 0; c0 < cnt; c0 += 32) {
    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; i++) acc[i] = 0.f;
    uint4 a[4];
    uint2 sc;
#pragma unroll
    for (int u = 0; u < 4; u++) a[u] = ld_stream(wp + (size_t)u * 256);
    sc = ld_stream2(sp);

    for (int i = 0; i < KBn; i += 4) {
      uint4 na[4];
      uint2 nsc;
      const bool more = i + 4 < KBn;
      if (more) {
#pragma unroll
        for (int u = 0; u < 4; u++) na[u] = ld_stream(wp + (size_t)(i + 4 + u) * 256);
        nsc = ld_stream2(sp + (size_t)((i + 4) / 4) * 256);
      }
#pragma unroll
      for (int u = 0; u < 4; u++) {
        const int kb = i + u, it = base + kb, st = it % S;
        const uint32_t S0 = scale2(sc.x >> (8 * u));
        const uint32_t S1 = scale2(sc.y >> (8 * u));
        const uint32_t w[4] = {a[u].x, a[u].y, a[u].z, a[u].w};
        uint32_t A[4][4];
#pragma unroll
        for (int j = 0; j < 4; j++) decode_word(w[j], S0, S1, A[j]);
        mb_wait(bb + 8 * st, (it / S) & 1);
        proxy_fence();
        wg_fence();
        const uint32_t sb = sx + (uint32_t)(st * 4096);
#pragma unroll
        for (int j = 0; j < 4; j++) wgmma32(acc, A[j][0], A[j][1], A[j][2], A[j][3], wg_desc(sb + j * 256));
        wg_commit();
        wg_wait1();
        if (kb > 0 && lane == 0) mb_arrive(bb + 8 * (S + ((it - 1) % S)));
      }
      if (more) {
#pragma unroll
        for (int u = 0; u < 4; u++) a[u] = na[u];
        sc = nsc;
      }
    }
    wg_wait0();
    if (lane == 0) mb_arrive(bb + 8 * (S + ((base + KBn - 1) % S)));
    base += KBn;

#pragma unroll
    for (int nb = 0; nb < 4; nb++) {
      if (ACT) {
        const int unit = (tile * 8 + strip) * 8 + g, I = N / 2;
#pragma unroll
        for (int q = 0; q < 2; q++) {
          const int idx = c0 + nb * 8 + 2 * t + q;
          if (idx >= cnt) continue;
          const float gt = acc[nb * 4 + q] * osc, up = acc[nb * 4 + q + 2] * osc;
          const int r = unit & 63, pos = ((r >> 2) & 3) * 16 + ((r >> 1) & 1) * 8 + (r >> 4) * 2 + (r & 1);
          act_out[(size_t)(off + idx) * I + (unit & ~63) + pos] = __float2bfloat16_rn(gt / (1.f + expf(-gt)) * up);
        }
      } else {
#pragma unroll
        for (int q = 0; q < 4; q++) {
          const int idx = c0 + nb * 8 + 2 * t + (q & 1);
          if (idx >= cnt) continue;
          const int col = tile * 128 + strip * 16 + g + (q >> 1) * 8;
          out[(size_t)(off + idx) * N + col] = acc[nb * 4 + q] * osc;
        }
      }
    }
  }
}

void moe_wg4(torch::Tensor x, torch::Tensor wq, torch::Tensor sq, torch::Tensor gs, torch::Tensor row_of,
             torch::Tensor e_off, torch::Tensor e_cnt, torch::Tensor act, torch::Tensor out,
             int64_t K, int64_t N, int64_t slots, bool fused_act) {
  TORCH_CHECK(N % 256 == 0 && K % 256 == 0, "moe_wg4: bad tiling");
  dim3 grid(N / 256, slots);
  auto st = c10::cuda::getCurrentCUDAStream();
  if (fused_act) {
    moe_wg4_kernel<true><<<grid, 544, 0, st>>>(
        (const bf16*)x.data_ptr(), (const uint4*)wq.data_ptr(), (const uint2*)sq.data_ptr(),
        (const float*)gs.data_ptr(), (const int*)row_of.data_ptr(), (const int*)e_off.data_ptr(),
        (const int*)e_cnt.data_ptr(), (const int*)act.data_ptr(), nullptr, (int)K, (int)N, (bf16*)out.data_ptr());
  } else {
    moe_wg4_kernel<false><<<grid, 544, 0, st>>>(
        (const bf16*)x.data_ptr(), (const uint4*)wq.data_ptr(), (const uint2*)sq.data_ptr(),
        (const float*)gs.data_ptr(), (const int*)row_of.data_ptr(), (const int*)e_off.data_ptr(),
        (const int*)e_cnt.data_ptr(), (const int*)act.data_ptr(), (float*)out.data_ptr(), (int)K, (int)N, nullptr);
  }
}
std::vector<int64_t> moe_wg4_attrs() {
  cudaFuncAttributes a;
  cudaFuncGetAttributes(&a, moe_wg4_kernel<false>);
  return {a.numRegs, (int64_t)a.localSizeBytes, (int64_t)a.sharedSizeBytes};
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
    "void moe_wg(torch::Tensor x, torch::Tensor wq, torch::Tensor sq, torch::Tensor gs, torch::Tensor row_of, "
    "torch::Tensor e_off, torch::Tensor e_cnt, torch::Tensor act, torch::Tensor out, int64_t K, int64_t N, "
    "int64_t slots, bool fused_act);\n"
    "void moe_wg_probe(torch::Tensor x, torch::Tensor wq, torch::Tensor sq, torch::Tensor gs, torch::Tensor row_of, "
    "torch::Tensor e_off, torch::Tensor e_cnt, torch::Tensor act, torch::Tensor out, int64_t K, int64_t N, int64_t slots, int64_t mode);\n"
    "std::vector<int64_t> moe_wg_attrs();\n"
    "void moe_wg2(torch::Tensor x, torch::Tensor wq, torch::Tensor sq, torch::Tensor gs, torch::Tensor row_of, "
    "torch::Tensor e_off, torch::Tensor e_cnt, torch::Tensor act, torch::Tensor out, int64_t K, int64_t N, "
    "int64_t slots, bool fused_act, int64_t mode);\n"
    "void moe_wg3(torch::Tensor x, torch::Tensor wq, torch::Tensor sq, torch::Tensor gs, torch::Tensor row_of, "
    "torch::Tensor e_off, torch::Tensor e_cnt, torch::Tensor act, torch::Tensor out, int64_t K, int64_t N, "
    "int64_t slots, bool fused_act, int64_t mode);\n"
    "void moe_wg4(torch::Tensor x, torch::Tensor wq, torch::Tensor sq, torch::Tensor gs, torch::Tensor row_of, "
    "torch::Tensor e_off, torch::Tensor e_cnt, torch::Tensor act, torch::Tensor out, int64_t K, int64_t N, "
    "int64_t slots, bool fused_act);\n"
    "std::vector<int64_t> moe_wg4_attrs();\n"
    "int64_t moe_wg_built();\n"
    "void moe_probe(int64_t mode, torch::Tensor x, torch::Tensor wq, torch::Tensor sq, torch::Tensor e_cnt, "
    "torch::Tensor act, torch::Tensor out, int64_t K, int64_t N, int64_t SK, int64_t slots);\n"
    "void moe_probe_stream(torch::Tensor wq, int64_t n16, torch::Tensor out);\n"
)
