"""CPU smoke test of the M2 forward + self-test math with a torch stand-in for the CUDA module."""
import importlib.util, os, sys, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import test_m1_cpu as t1

class Fake2(t1.FakeMod):
    def gemm_act(self, x, wq, sq, gs, rows, e_off, e_cnt, act, inter, K, N, slots, NB):
        h = torch.full((inter.shape[0], N), float("nan"))
        self.gemm(x, wq, sq, gs, rows, e_off, e_cnt, act, h, K, N, 1, slots, NB, 4, True, False)
        n = int(e_cnt.sum())
        inter[:n] = (torch.nn.functional.silu(h[:n, :N // 2]) * h[:n, N // 2:]).to(torch.bfloat16)

    def gemm_mb(self, x, wq, sq, gs, rows, e_off, e_cnt, act, out, K, N, SK, slots, NB, gu, atomic, MB):
        self.gemm(x, wq, sq, gs, rows, e_off, e_cnt, act, out, K, N, SK, slots, NB, 4, gu, atomic)

    def gemmp(self, x, wq, sq, gs, rows, e_off, e_cnt, act, out, K, N, SK, slots, NB, gu, atomic):
        self.gemm(x, wq, sq, gs, rows, e_off, e_cnt, act, out, K, N, SK, slots, NB, 4, gu, atomic)
    def moe_route2(self, ids, lo, ne, row_of, pair_slot, e_cnt, e_off, act, pos_of):
        self.route(ids, lo, ne, row_of, pair_slot, e_cnt, e_off, act)
        pos_of.fill_(-1)
        n = int(e_cnt.sum())
        pos_of[pair_slot[:n].long()] = torch.arange(n, dtype=torch.int32)
    def moe_route3(self, ids, lo, ne, row_of, pair_slot, e_cnt, e_off, act, pos_of, z, zero):
        self.moe_route2(ids, lo, ne, row_of, pair_slot, e_cnt, e_off, act, pos_of)
        if zero:
            z.zero_()
        else:
            z.fill_(float("nan"))  # a non-split gemm must overwrite every row it uses

    def moe_act2(self, h, o, e_cnt, e_off, ne, I, y, zero):
        self.moe_act(h, o, e_cnt, e_off, ne, I)
        n = int(e_cnt.sum())
        y.fill_(float("nan"))
        if zero:
            y[:n] = 0

    def moe_act(self, h, o, e_cnt, e_off, ne, I):
        n = int(e_cnt.sum())
        o[:n] = (torch.nn.functional.silu(h[:n, :I]) * h[:n, I:]).to(torch.bfloat16)
    def moe_norm(self, y, pos_of, tw, nw, out, eps):
        bs = out.shape[0]
        acc = torch.zeros(out.shape)
        for t in range(bs):
            for s in range(8):
                p = int(pos_of[t * 8 + s])
                if p < 0: continue
                z = (y[p] * nw.float()).to(torch.bfloat16).float()
                acc[t] += z * torch.rsqrt(z.pow(2).mean() + eps) * tw[t, s]
        out.copy_(acc.to(torch.bfloat16))

nv = t1._stub_modules(); torch.cuda.synchronize = lambda *a, **k: None
spec = importlib.util.spec_from_file_location("sub", os.path.join(ROOT, "moe", "submission_m7.py"))
sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
gen = torch.Generator().manual_seed(5252); lo, ne = sub.LOCAL
w13, sf13, gs13 = nv.random_weights(8192, 4096, generator=gen, device="cpu", leading=(ne,))
w2, sf2, gs2 = nv.random_weights(4096, 4096, generator=gen, device="cpu", leading=(ne,))
weights = {"w13": w13, "w13_sf": sf13, "w13_gs": gs13.expand(ne).contiguous(), "w2": w2, "w2_sf": sf2,
           "w2_gs": gs2.expand(ne).contiguous(), "post_norm_w": (0.1 * torch.randn(4096, generator=gen)).to(torch.bfloat16)}
state = {"mod": Fake2(sub), "v10": sub._pack_v10(weights, lo, ne), "ident": torch.arange(4096, dtype=torch.int32),
         "norm_w": (weights["post_norm_w"].float() + 1).to(torch.bfloat16)}
ok = True
for (bs, dist, seed), cfg in zip(((1, "normal", 31), (4, "normal", 32), (33, "normal", 36)),
                                 (((5, 1, 1), (3, 4, 1)), ((5, 1, 2), (0, 1, 1)), ((5, 1, 4), (0, 2, 2)))):
    x, ids, tw = sub._routing(bs, seed, dist, "cpu")
    got = sub._v10_forward(x, ids, tw, state, cfg, bs != 1)
    rel, worst, fin = sub._errs(got, sub._ref_moe(x, ids, tw, weights, nv.dequantize, {}))
    good = fin and rel < 6e-3 and worst < 3e-2; ok &= good
    print(f"[{'PASS' if good else 'FAIL'}] v10 forward bs{bs}: rel {rel:.2e} worst {worst:.2e}")
print("ALL PASS" if ok else "FAILED"); sys.exit(0 if ok else 1)
