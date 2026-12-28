"""moe/submission_m13.py = M7 + the decode board's expert wins (decode v20 / v23 / v24 / v25):
finer GEMM blocks (4 / 2 warps per CTA, autotune kinds 6-9), longest-expert-first grid order at bs >= 256,
programmatic dependent launch on gemm1 -> gemm2 -> norm, wider candidate tables.
M7's CUDA_SRC / CPP_SRC are byte-identical to decode v17's expert source, so the decode patches apply as-is."""
src = open('moe/submission_m7.py', encoding='utf-8').read()


def rep(text, old, new, n=1):
    assert text.count(old) == n, (old, text.count(old))
    return text.replace(old, new)


# ================= v20: finer blocks
a = src.index("template <int NB, int U, bool GU, bool ATOMIC, int MB = 2, bool ACT = false>\n__global__")
b = src.index("// out bf16 [T, KBn, 8, 32, 4 words", a)
seg = src[a:b]
seg = rep(seg, "template <int NB, int U, bool GU, bool ATOMIC, int MB = 2, bool ACT = false>\n__global__ void __launch_bounds__(256, MB)",
          "template <int NB, int U, bool GU, bool ATOMIC, int MB = 2, bool ACT = false, int WPC = 8>\n__global__ void __launch_bounds__(WPC * 32, MB * 8 / WPC)")
seg = rep(seg, "  const int tile = blockIdx.x / SK, ks = blockIdx.x % SK;\n",
          "  constexpr int PARTS = 8 / WPC;\n  const int part = blockIdx.x % PARTS, tq = blockIdx.x / PARTS;\n"
          "  const int tile = tq / SK, ks = tq % SK, sg = s + part * WPC;\n")
seg = rep(seg, "* 8 + s) * 32 + lane", "* 8 + sg) * 32 + lane", 2)
seg = rep(seg, "(tile * 8 + s)", "(tile * 8 + sg)", 2)
seg = rep(seg, "tile * 128 + s * 16", "tile * 128 + sg * 16")
src = src[:a] + seg + src[b:]

old = "template <int NB, int U, bool GU, bool AT, int MB = 2, bool ACT = false>\nstatic void launch_gemm("
src = rep(src, old, "template <int NB, int U, bool GU, bool AT, int MB = 2, bool ACT = false, int WPC = 8>\nstatic void launch_gemm(")
old = "  dim3 grid((N / 128) * SK, slots);\n  moe_gemm_kernel<NB, U, GU, AT, MB, ACT><<<grid, 256, 0, c10::cuda::getCurrentCUDAStream()>>>("
src = rep(src, old, "  dim3 grid((N / 128) * SK * (8 / WPC), slots);\n"
          "  moe_gemm_kernel<NB, U, GU, AT, MB, ACT, WPC><<<grid, WPC * 32, 0, c10::cuda::getCurrentCUDAStream()>>>(")

NEWC = r'''
#define GEMM_P_CASE(NB_, GU_, AT_, W_) \
  if (NB == NB_ && gu == GU_ && atomic == AT_ && WPC == W_) { \
    launch_gemm<NB_, 4, GU_, AT_, 2, false, W_>(x, wq, sq, gs, row_of, e_off, e_cnt, act, out, (int)K, (int)N, (int)SK, (int)slots); \
    return; }
void gemm_p(torch::Tensor x, torch::Tensor wq, torch::Tensor sq, torch::Tensor gs, torch::Tensor row_of,
            torch::Tensor e_off, torch::Tensor e_cnt, torch::Tensor act, torch::Tensor out,
            int64_t K, int64_t N, int64_t SK, int64_t slots, int64_t NB, bool gu, bool atomic, int64_t WPC) {
  TORCH_CHECK(N % 128 == 0 && K % 256 == 0 && (K / 64) % SK == 0 && ((K / 64) / SK) % 4 == 0, "gemm_p: bad tiling");
  GEMM_P_CASE(1, true, true, 4) GEMM_P_CASE(1, true, false, 4) GEMM_P_CASE(1, false, true, 4) GEMM_P_CASE(1, false, false, 4)
  GEMM_P_CASE(2, true, true, 4) GEMM_P_CASE(2, true, false, 4) GEMM_P_CASE(2, false, true, 4) GEMM_P_CASE(2, false, false, 4)
  GEMM_P_CASE(1, true, true, 2) GEMM_P_CASE(1, true, false, 2) GEMM_P_CASE(1, false, true, 2) GEMM_P_CASE(1, false, false, 2)
  GEMM_P_CASE(2, true, true, 2) GEMM_P_CASE(2, true, false, 2) GEMM_P_CASE(2, false, true, 2) GEMM_P_CASE(2, false, false, 2)
  TORCH_CHECK(false, "gemm_p: unsupported config");
}
#define GEMM_ACT_P_CASE(NB_, W_) \
  if (NB == NB_ && WPC == W_) { \
    launch_gemm<NB_, 4, true, false, 2, true, W_>(x, wq, sq, gs, row_of, e_off, e_cnt, act, inter, (int)K, (int)N, 1, (int)slots, (bf16*)inter.data_ptr()); \
    return; }
void gemm_act_p(torch::Tensor x, torch::Tensor wq, torch::Tensor sq, torch::Tensor gs, torch::Tensor row_of,
                torch::Tensor e_off, torch::Tensor e_cnt, torch::Tensor act, torch::Tensor inter,
                int64_t K, int64_t N, int64_t slots, int64_t NB, int64_t WPC) {
  TORCH_CHECK(N % 128 == 0 && K % 256 == 0 && (K / 64) % 4 == 0, "gemm_act_p: bad tiling");
  GEMM_ACT_P_CASE(1, 4) GEMM_ACT_P_CASE(2, 4) GEMM_ACT_P_CASE(1, 2) GEMM_ACT_P_CASE(2, 2)
  TORCH_CHECK(false, "gemm_act_p: unsupported config");
}
'''
anchor = "void decode_dump(torch::Tensor wq, torch::Tensor sq, torch::Tensor out, int64_t T, int64_t KBn) {"
src = rep(src, anchor, NEWC + "\n" + anchor)

BS = chr(92)
i = src.index("CPP_SRC = (")
j = src.index("\n)\n", i)
decl = ('    "void gemm_p(torch::Tensor x, torch::Tensor wq, torch::Tensor sq, torch::Tensor gs, torch::Tensor row_of, "\n'
        '    "torch::Tensor e_off, torch::Tensor e_cnt, torch::Tensor act, torch::Tensor out, int64_t K, int64_t N, "\n'
        '    "int64_t SK, int64_t slots, int64_t NB, bool gu, bool atomic, int64_t WPC);' + BS + 'n"\n'
        '    "void gemm_act_p(torch::Tensor x, torch::Tensor wq, torch::Tensor sq, torch::Tensor gs, torch::Tensor row_of, "\n'
        '    "torch::Tensor e_off, torch::Tensor e_cnt, torch::Tensor act, torch::Tensor inter, int64_t K, int64_t N, "\n'
        '    "int64_t slots, int64_t NB, int64_t WPC);' + BS + 'n"')
src = src[:j] + "\n" + decl + src[j:]

# ================= v23: longest-expert-first at bs >= 256
old = "    for (int s = a; s < ne; s++) act[s] = -1;\n"
new = ("    for (int i = 1; MK >= 2048 && i < a; i++) {  // longest-first only at bs >= 256 (measured: hurts 16-128)\n"
       "      const int v = act[i], cv = cnt[v];\n"
       "      int j = i - 1;\n"
       "      while (j >= 0 && cnt[act[j]] < cv) { act[j + 1] = act[j]; j--; }\n"
       "      act[j + 1] = v;\n"
       "    }\n") + old
src = rep(src, old, new, 2)

# ================= v24: PDL
HELPER = r'''
template <typename... KArgs, typename... Args>
static void launch_pdl(void (*kern)(KArgs...), dim3 grid, dim3 block, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = 0;
  cfg.stream = c10::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  cudaError_t err = cudaLaunchKernelEx(&cfg, kern, static_cast<KArgs>(args)...);
  if (err != cudaSuccess) {
    cudaGetLastError();
    kern<<<grid, block, 0, cfg.stream>>>(static_cast<KArgs>(args)...);
  }
}
'''
TD = "typedef __nv_bfloat16 bf16;\n"
j0 = src.index(TD) + len(TD)
src = src[:j0] + HELPER + src[j0:]

a = src.index("template <int NB, int U, bool GU, bool ATOMIC, int MB = 2, bool ACT = false, int WPC = 8>\n__global__")
b = src.index("// out bf16 [T, KBn, 8, 32, 4 words", a)
seg = src[a:b]
seg = rep(seg, "  const int e = act[blockIdx.y];\n  if (e < 0) return;\n",
          '  asm volatile("griddepcontrol.launch_dependents;");\n  const int e = act[blockIdx.y];\n  if (e < 0) return;\n')
seg = rep(seg, "    for (int v = 0; v < U / 4; v++) sc[v] = ld_stream2(sp + (size_t)v * 256);\n",
          "    for (int v = 0; v < U / 4; v++) sc[v] = ld_stream2(sp + (size_t)v * 256);\n"
          '    if (c0 == 0) asm volatile("griddepcontrol.wait;" ::: "memory");\n')
src = src[:a] + seg + src[b:]
src = rep(src, "  moe_gemm_kernel<NB, U, GU, AT, MB, ACT, WPC><<<grid, WPC * 32, 0, c10::cuda::getCurrentCUDAStream()>>>(\n",
          "  launch_pdl(moe_gemm_kernel<NB, U, GU, AT, MB, ACT, WPC>, grid, dim3(WPC * 32),\n")
src = rep(src, "    moe_gemm_kernel<NB_, 4, true, false, 2, true><<<grid, 256, 0, c10::cuda::getCurrentCUDAStream()>>>( \\\n",
          "    launch_pdl(moe_gemm_kernel<NB_, 4, true, false, 2, true>, grid, dim3(256), \\\n")
src = rep(src, "  for (int s = 0; s < 8; s++) {\n    const int p = pos_of[t * 8 + s];\n",
          '  asm volatile("griddepcontrol.wait;" ::: "memory");\n  for (int s = 0; s < 8; s++) {\n    const int p = pos_of[t * 8 + s];\n')
src = rep(src, "  norm_kernel<<<(int)out.size(0), 256, 0, c10::cuda::getCurrentCUDAStream()>>>(\n",
          "  launch_pdl(norm_kernel, dim3((int)out.size(0)), dim3(256),\n")

# ================= python side
src = rep(src, '"okc_moe_v10_m7"', '"okc_moe_v10_m13"')
src = rep(src, '"moe_act2", "moe_norm", "decode_dump"],', '"moe_act2", "moe_norm", "decode_dump", "gemm_p", "gemm_act_p"],')
src = rep(src, "    else:  # kind = min CTAs per SM (3 or 4): same kernel, fewer registers, more loads in flight\n",
          "    elif kind in (8, 9):  # 4 / 2 warps per CTA (finer blocks, thinner last wave)\n"
          "        mod.gemm_p(xin, wq, sq, gs, rows, e_off, e_cnt, act, out, K, N, sk, slots, nb, gu, sk > 1,\n"
          "                   4 if kind == 8 else 2)\n"
          "    else:  # kind = min CTAs per SM (3 or 4): same kernel, fewer registers, more loads in flight\n")
src = rep(src, "    if c1[0] == 5:\n        # gemm1 writes", "    if c1[0] in (5, 6, 7):\n        # gemm1 writes")
src = rep(src, '''        mod.gemm_act(x, v["w13q"], v["w13s"], v["gs13"], row_of, e_off, e_cnt, act, inter, H_DIM, 2 * I_DIM,
                     slots, c1[2])
''', '''        if c1[0] == 5:
            mod.gemm_act(x, v["w13q"], v["w13s"], v["gs13"], row_of, e_off, e_cnt, act, inter, H_DIM, 2 * I_DIM,
                         slots, c1[2])
        else:
            mod.gemm_act_p(x, v["w13q"], v["w13s"], v["gs13"], row_of, e_off, e_cnt, act, inter, H_DIM, 2 * I_DIM,
                           slots, c1[2], 4 if c1[0] == 6 else 2)
''')
old = src[src.index("G1_CANDS = {1:"):src.index("PINNED = {1:")]
new = '''G1_CANDS = {1: [(0, 4, 1), (5, 1, 1), (6, 1, 1), (7, 1, 1)],
            8: [(0, 2, 1), (5, 1, 1), (6, 1, 1), (7, 1, 1)],
            16: [(0, 2, 1), (5, 1, 1), (6, 1, 1), (7, 1, 1), (7, 1, 2)],
            32: [(0, 1, 1), (5, 1, 1), (6, 1, 1), (7, 1, 1), (6, 1, 2), (7, 1, 2)],
            128: [(0, 1, 2), (5, 1, 2), (6, 1, 2), (7, 1, 2)],
            256: [(0, 2, 2), (5, 1, 2), (6, 1, 2), (7, 1, 2)]}
G2_CANDS = {1: [(3, 4, 1), (0, 8, 1), (8, 4, 1), (9, 4, 1), (9, 8, 1)],
            8: [(3, 2, 1), (0, 4, 1), (8, 2, 1), (9, 2, 1), (9, 4, 1)],
            16: [(0, 2, 1), (0, 4, 1), (8, 2, 1), (9, 2, 1), (9, 4, 1)],
            32: [(0, 2, 1), (0, 4, 1), (8, 2, 1), (9, 2, 1), (9, 4, 1)],
            128: [(0, 2, 2), (8, 2, 2), (9, 2, 2)],
            256: [(0, 4, 2), (8, 4, 2), (9, 4, 2)]}
'''
src = src.replace(old, new)
src = src.replace("[m7]", "[m13]")
open('moe/submission_m13.py', 'w', encoding='utf-8', newline='\n').write(src)
print("written", len(src))
