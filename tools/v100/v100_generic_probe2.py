#!/usr/bin/env python3
"""formhp-v100-generic-1106: second measurement (layout of uint4 / mxfp4 scales, generic NVFP4 / AWQ dense stages)."""
import json, os, sys
import torch
SO = "/opt/flliper/v100/lib/python3.12/site-packages/vllm"
for lib in ("_C.abi3.so", "_moe_C.abi3.so"):
    torch.ops.load_library(os.path.join(SO, lib))
ops = torch.ops._C
dev = torch.device("cuda", int(sys.argv[1]) if len(sys.argv) > 1 else 1)
torch.cuda.set_device(dev)
out = {}
K, N, G = 256, 128, 32
q = torch.randint(0, 16, (K, N), dtype=torch.uint8, device=dev)
sc = (torch.arange(K // G * N, device=dev, dtype=torch.float32).view(K // G, N) * 0.25 + 1.0).half()
zr = (torch.arange(K // G * N, device=dev).view(K // G, N) % 16).half()
w, s, meta = ops.uint4_sm70_prepare(q, sc, zr, G, False)
p = s.contiguous().view(torch.float16).view(K // G, N, 2)
sv = set(sc.float().reshape(-1).tolist()); zv = set(zr.float().reshape(-1).tolist())
a, b = p[..., 0].float(), p[..., 1].float()
out["uint4_pair0_in_scales"] = all(x in sv for x in a.reshape(-1).tolist())
out["uint4_pair1_in_zeros"] = all(x in zv for x in b.reshape(-1).tolist())
out["uint4_pair0_eq_scales_sorted"] = bool(torch.equal(torch.sort(a.reshape(-1)).values, torch.sort(sc.float().reshape(-1)).values))
out["uint4_pair1_eq_zeros_sorted"] = bool(torch.equal(torch.sort(b.reshape(-1)).values, torch.sort(zr.float().reshape(-1)).values))
out["uint4_pair_sample"] = p.reshape(-1, 2)[:6].float().tolist()
out["uint4_meta"] = meta.tolist()
# is it a position-wise pair (scale_j, zero_j) of the same input cell?
idx = torch.arange(K // G * N, device=dev, dtype=torch.float32).view(K // G, N)
sc2 = (idx * 0.25 + 1.0).half(); zr2 = (idx.long() % 16).half()
_, s2, _ = ops.uint4_sm70_prepare(q, sc2, zr2, G, False)
p2 = s2.contiguous().view(torch.float16).view(-1, 2).float()
cell = ((p2[:, 0] - 1.0) / 0.25).round().long()
out["uint4_pairs_same_cell"] = bool(((cell % 16).float() == p2[:, 1]).all())
# mxfp4: e8m0 codes -> stored uint8 ?
e8 = (torch.arange(K // 32 * N, device=dev).view(K // 32, N) % 64 + 100).to(torch.uint8)
r = ops.mxfp4_sm70_prepare(q, e8, 32, False)
st = r[1].reshape(-1)
out["mxfp4_s_unique_in"] = sorted(set(e8.reshape(-1).tolist()))[:5]
out["mxfp4_s_unique_out"] = sorted(set(st.tolist()))[:12]
out["mxfp4_meta"] = r[2].tolist() if len(r) > 2 else None
# single-code probes: which output value does input code c map to
mp = {}
for c in (100, 120, 127, 128, 140, 163, 0, 1, 254):
    rr = ops.mxfp4_sm70_prepare(q, torch.full_like(e8, c), 32, False)[1]
    mp[c] = sorted(set(rr.reshape(-1).tolist()))
out["mxfp4_code_map"] = mp
# generic dense stages: nvfp4 / awq with k=2048, n=1536
E_ = 8
H, I = 2048, 768
for fam in ("nvfp4", "awq", "mxfp4"):
    try:
        tws, tss = [], []
        for e in range(E_):
            cq = torch.randint(0, 16, (H, 2 * I), dtype=torch.uint8, device=dev)
            if fam == "nvfp4":
                rr = ops.nvfp4_sm70_prepare(cq, (torch.rand(H // 16, 2 * I, device=dev) * 0.01 + 0.001).half(), 16, False); grp = 16
            elif fam == "awq":
                rr = ops.uint4_sm70_prepare(cq, (torch.rand(H // 32, 2 * I, device=dev) * 0.01 + 0.001).half(),
                                            torch.randint(0, 16, (H // 32, 2 * I), device=dev).half(), 32, False); grp = 32
            else:
                rr = ops.mxfp4_sm70_prepare(cq, torch.randint(115, 125, (H // 32, 2 * I), device=dev).to(torch.uint8), 32, False); grp = 32
            tws.append(rr[0]); tss.append(rr[1]); m = rr[2]
        tw, ts = torch.stack(tws), torch.stack(tss)
        pw = ops.awq_moe_build_strided_ptrs(tw, ts, int(m[0]), int(m[1]), E_)
        T = 24
        x = torch.randn(T, H, device=dev).half()
        offs = torch.tensor([0, 3, 3, 9, 12, 12, 20, 22, 24], dtype=torch.int32, device=dev)
        ids = torch.arange(E_, dtype=torch.int32, device=dev)
        y = torch.empty(T, 2 * I, dtype=torch.float16, device=dev)
        getattr(ops, f"{fam}_moe_dense_stage_sm70_out")(y, x, offs, ids, pw[0], pw[1], E_, H, 2 * I, grp)
        # reference via the per-expert dense gemm op of the same family (same weights)
        ref = torch.empty_like(y)
        for e in range(E_):
            a0, a1 = int(offs[e]), int(offs[e + 1])
            if a1 > a0:
                getattr(ops, f"{fam}_gemm_sm70_out")(ref[a0:a1], x[a0:a1].contiguous(), tw[e], ts[e], grp, int(m[0]), int(m[1]), False)
        out[f"{fam}_dense_stage_generic"] = dict(ok=True, max_abs_vs_gemm=float((y.float() - ref.float()).abs().max()),
                                                 nan=bool(~torch.isfinite(y).all()))
    except Exception as ex:
        out[f"{fam}_dense_stage_generic"] = f"ERR {type(ex).__name__}: {str(ex)[:240]}"
print(json.dumps(out, default=str))
