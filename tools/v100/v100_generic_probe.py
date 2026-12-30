#!/usr/bin/env python3
"""formhp-v100-generic-1106: MEASURE what the 1Cat sm70 prepare ops store (before a format's V100 path is built).

  ssh host 'cd /tmp && PYTHONDONTWRITEBYTECODE=1 nvv /opt/flliper/v100/bin/python -I \
      /srv/rootfs/srv/flliper/wt-fl-v100-generic-1106/tools/v100/v100_generic_probe.py --device 1'

Questions (precision rule: weights and scales as in the checkpoint, only repacked):
  P1 uint4_sm70_prepare / awq_sm70_prepare: are scale and zero stored SEPARATELY (exact) or as a product (rounded)?
  P2 the AWQ (compressed-tensors int4 g32) checkpoint's bf16 scales: is bf16 -> fp16 exact for EVERY value (all experts of a few
     layers)?
  P3 mxfp4_sm70_prepare / fp8_sm70_prepare: what do the stored scales hold?
  P4 nvfp4_sm70_prepare / nvfp4_expand_raw_scales / nvfp4_moe_{indexed_}dense_stage on a NON-Qwen3.8 shape (k / n params).
"""
import argparse
import json
import os

import torch

SO = "/opt/flliper/v100/lib/python3.12/site-packages/vllm"


def log(*a):
    print(*a, flush=True)


def p1(ops, dev):
    out = {}
    K, N, G = 256, 128, 32
    q = torch.randint(0, 16, (K, N), dtype=torch.uint8, device=dev)  # codes [K, N] (unpacked, 1Cat's input form)
    # index-coded scales: distinct fp16 values, zeros distinct small integers
    sc = (torch.arange(K // G * N, device=dev, dtype=torch.float32).view(K // G, N) * 0.25 + 1.0).half()
    zr = (torch.arange(K // G * N, device=dev).view(K // G, N) % 16).half()
    for name in ("uint4_sm70_prepare", "awq_sm70_prepare"):
        if not hasattr(ops, name):
            continue
        try:
            res = getattr(ops, name)(q.int() if name == "awq_sm70_prepare" and False else q, sc, zr, G, False)
        except Exception as e:  # noqa: BLE001
            out[name] = f"ERR {type(e).__name__}: {str(e)[:200]}"
            continue
        w, s, meta = res[0], res[1], res[2] if len(res) > 2 else None
        info = dict(w=(str(w.dtype), tuple(w.shape)), s=(str(s.dtype), tuple(s.shape)), meta=meta.tolist() if meta is not None else None)
        sv = s.reshape(-1)
        if s.dtype in (torch.float16, torch.float32):
            vals = set(sv.float().cpu().tolist())
            info["has_all_scales"] = set(sc.float().reshape(-1).cpu().tolist()) <= vals
            info["has_all_zeros"] = set(zr.float().reshape(-1).cpu().tolist()) <= vals
            prod = set((sc.float() * zr.float()).half().float().reshape(-1).cpu().tolist())
            negprod = set((-(sc.float() * zr.float())).half().float().reshape(-1).cpu().tolist())
            info["has_products"] = len(prod & vals) / max(1, len(prod))
            info["has_neg_products"] = len(negprod & vals) / max(1, len(negprod))
            info["n_stored"] = int(sv.numel())
            info["n_in"] = int(sc.numel())
        else:
            info["note"] = "non-float scales"
        out[name] = info
    return out


def p2(dev, ckpt, layers=(0, 23, 47), experts=512):
    from safetensors import safe_open

    wm = json.load(open(os.path.join(ckpt, "model.safetensors.index.json")))["weight_map"]
    bad, tot, mn, mx = 0, 0, float("inf"), 0.0
    files = {}
    for L in layers:
        for e in range(experts):
            for p in ("gate_proj", "up_proj", "down_proj"):
                k = f"model.language_model.layers.{L}.mlp.experts.{e}.{p}.weight_scale"
                files.setdefault(wm[k], []).append(k)
    for fn, ks in files.items():
        with safe_open(os.path.join(ckpt, fn), "pt") as f:
            for k in ks:
                s = f.get_tensor(k)
                back = s.to(torch.float16).to(torch.bfloat16)
                bad += int((back.view(torch.int16) != s.view(torch.int16)).sum())
                tot += s.numel()
                a = s.float().abs()
                nz = a[a > 0]
                if nz.numel():
                    mn = min(mn, float(nz.min()))
                mx = max(mx, float(a.max()))
    return dict(layers=list(layers), values=tot, not_exact=bad, min_abs_nonzero=mn, max_abs=mx, dtype="bfloat16")


def p3(ops, dev):
    out = {}
    K, N = 256, 128
    q = torch.randint(0, 16, (K, N), dtype=torch.uint8, device=dev)
    # mxfp4: e8m0 codes index-coded (100..163 -> 2^-27 .. 2^36, beyond fp16 at both ends)
    e8 = (torch.arange(K // 32 * N, device=dev).view(K // 32, N) % 64 + 100).to(torch.uint8)
    for arg in (e8,):
        try:
            res = ops.mxfp4_sm70_prepare(q, arg, 32, False)
            s = res[1]
            info = dict(w=(str(res[0].dtype), tuple(res[0].shape)), s=(str(s.dtype), tuple(s.shape)))
            if s.dtype == torch.uint8:
                info["codes_permuted"] = bool(torch.equal(torch.sort(s.reshape(-1)).values, torch.sort(e8.reshape(-1)).values))
            else:
                info["sample"] = s.reshape(-1)[:8].float().tolist()
            out["mxfp4_u8"] = info
        except Exception as e:  # noqa: BLE001
            out["mxfp4_u8"] = f"ERR {type(e).__name__}: {str(e)[:200]}"
    # fp8: e4m3 codes [K, N] + a block/channel scale
    w8 = torch.randint(0, 0x7E, (K, N), dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
    for G, shp in ((128, (K // 128, N)), (-1, (1, N))):
        sc = (torch.arange(shp[0] * shp[1], device=dev, dtype=torch.float32).view(*shp) * 0.001 + 0.01)
        for dt in (torch.float32, torch.float16):
            try:
                res = ops.fp8_sm70_prepare(w8, sc.to(dt), G, False)
                s = res[1]
                vals = s.reshape(-1).float()
                out[f"fp8_g{G}_{dt}"] = dict(w=(str(res[0].dtype), tuple(res[0].shape)), s=(str(s.dtype), tuple(s.shape)),
                                             scales_exact=bool(set(sc.to(dt).float().reshape(-1).cpu().tolist())
                                                               <= set(vals.cpu().tolist())))
            except Exception as e:  # noqa: BLE001
                out[f"fp8_g{G}_{dt}"] = f"ERR {type(e).__name__}: {str(e)[:160]}"
    return out


def p4(ops, dev, H=2048, I=768, E=16):
    """NVFP4 grouped on a synthetic non-Qwen3.8 shape: prepare + raw expand + indexed_dense_stage / dense_stage vs fp32."""
    E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], device=dev)
    gen = torch.Generator(device="cpu").manual_seed(5)
    out = {}
    for name, K_, N_ in (("w13", H, 2 * I), ("w2", I, H)):
        codes = torch.randint(0, 16, (E, K_, N_), dtype=torch.uint8, generator=gen).to(dev)
        sc8 = torch.randint(0x30, 0x48, (E, K_ // 16, N_), dtype=torch.uint8, generator=gen).to(dev)
        glob = torch.rand(E, 2 if name == "w13" else 1, generator=gen).to(dev) * 0.01 + 0.001
        if name == "w13":
            gcol = torch.where(torch.arange(N_, device=dev)[None, :] < N_ // 2, glob[:, 0:1], glob[:, 1:2])
        else:
            gcol = glob[:, 0:1].expand(E, N_)
        f16 = (sc8.view(torch.float8_e4m3fn).float() * gcol[:, None, :]).half()
        tw, ts = [], []
        try:
            for e in range(E):
                r = ops.nvfp4_sm70_prepare(codes[e].contiguous(), f16[e].contiguous(), 16, False)
                tw.append(r[0])
                ts.append(r[1])
                meta = r[2]
        except Exception as ex:  # noqa: BLE001
            out[name] = f"prepare ERR {type(ex).__name__}: {str(ex)[:200]}"
            return out
        tw, ts = torch.stack(tw), torch.stack(ts)
        info = dict(tw=(str(tw.dtype), tuple(tw.shape)), ts=(str(ts.dtype), tuple(ts.shape)), meta=meta.tolist())
        # raw expansion: permuted codes in prepare's scale order
        ws = torch.empty_like(ts)
        try:
            # permutation of prepare's scale output, measured with index-coded scales (row, col hi, col lo)
            kg = K_ // 16
            row = torch.arange(kg, device=dev)[:, None].expand(kg, N_)
            col = torch.arange(N_, device=dev)[None, :].expand(kg, N_)
            z = torch.zeros(K_, N_, dtype=torch.uint8, device=dev)
            got = [ops.nvfp4_sm70_prepare(z, v.half().contiguous(), 16, False)[1].float().long() - 1
                   for v in (row + 1, col // 64 + 1, col % 64 + 1)]
            src = (got[0] * N_ + got[1] * 64 + got[2]).reshape(-1)
            info["perm_ok"] = bool(torch.equal(torch.sort(src).values, torch.arange(kg * N_, device=dev)))
            pc = sc8.reshape(E, -1)[:, src].view(ts.shape[0], *ts.shape[1:])
            ops.nvfp4_expand_raw_scales_sm70_out(ws, pc, glob.contiguous(), False, False)
            info["expand_bitequal"] = bool(torch.equal(ws, ts))
        except Exception as ex:  # noqa: BLE001
            info["expand"] = f"ERR {type(ex).__name__}: {str(ex)[:200]}"
        info["_w"] = (codes, sc8, glob, tw, ts, meta)
        out[name] = info
    # grouped compute vs fp32 reference: T tokens, top-k random over E experts
    try:
        T, k = 37, 4
        x = (torch.randn(T, H, generator=gen) * 0.5).half().to(dev)
        ids = torch.stack([torch.randperm(E, generator=gen)[:k] for _ in range(T)]).to(dev)
        wts = torch.softmax(torch.randn(T, k, generator=gen), 1).float().to(dev)
        c13, s13, g13, tw13, ts13, m13 = out["w13"]["_w"]
        c2, s2, g2, tw2, ts2, m2 = out["w2"]["_w"]
        p13 = ops.awq_moe_build_strided_ptrs(tw13, ts13, int(m13[0]), int(m13[1]), E)
        p2_ = ops.awq_moe_build_strided_ptrs(tw2, ts2, int(m2[0]), int(m2[1]), E)
        flat = ids.reshape(-1).long()
        key, sidx = torch.sort(flat, stable=True)
        rows_idx = (sidx // k).to(torch.int32)
        offs64 = torch.searchsorted(key, torch.arange(E + 1, device=dev))
        offs = offs64.to(torch.int32)
        inv = torch.empty(T * k, dtype=torch.int32, device=dev)
        inv.scatter_(0, sidx, torch.arange(T * k, dtype=torch.int32, device=dev))
        dense = torch.arange(E, dtype=torch.int32, device=dev)
        gu = torch.empty(T * k, 2 * I, dtype=torch.float16, device=dev)
        ops.nvfp4_moe_indexed_dense_stage_sm70_out(gu, x, rows_idx, offs, dense, p13[0], p13[1], E, H, 2 * I, 16)
        a = (torch.nn.functional.silu(gu[:, :I].float()) * gu[:, I:].float()).half()
        y = torch.empty(T * k, H, dtype=torch.float16, device=dev)
        ops.nvfp4_moe_dense_stage_sm70_out(y, a, offs, dense, p2_[0], p2_[1], E, I, H, 16)
        o = torch.empty(T, H, dtype=torch.float16, device=dev)
        torch.ops._moe_C.moe_unpermute(y, wts, inv.view(T, k), offs64, k, o)
        # reference
        def deq(c, s8, gcol, K_, N_):
            return E2M1[c.long()] * (s8.view(torch.float8_e4m3fn).float() * gcol[None, :]).half().float().repeat_interleave(16, 0)
        ref = torch.zeros(T, H, device=dev)
        for t in range(T):
            for j in range(k):
                e = int(ids[t, j])
                gc13 = torch.where(torch.arange(2 * I, device=dev) < I, g13[e, 0], g13[e, 1])
                W13 = deq(c13[e], s13[e], gc13, H, 2 * I)  # [H, 2I]
                W2 = deq(c2[e], s2[e], g2[e, 0].expand(H), I, H)  # [I, H]
                h = x[t].float() @ W13
                ref[t] += wts[t, j] * ((torch.nn.functional.silu(h[:I]) * h[I:]) @ W2)
        rel = ((o.float() - ref).norm() / ref.norm()).item()
        out["grouped_rel_err"] = rel
    except Exception as ex:  # noqa: BLE001
        out["grouped"] = f"ERR {type(ex).__name__}: {str(ex)[:300]}"
    for n in ("w13", "w2"):
        if isinstance(out.get(n), dict):
            out[n].pop("_w", None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=1)
    ap.add_argument("--awq", default="/models/Qwen3.8-Flash-Next-AWQ-INT4-cyankiwi")
    ap.add_argument("--only", default="1234")
    a = ap.parse_args()
    for lib in ("_C.abi3.so", "_moe_C.abi3.so"):
        torch.ops.load_library(os.path.join(SO, lib))
    ops = torch.ops._C
    dev = torch.device("cuda", a.device)
    torch.cuda.set_device(dev)
    res = {}
    if "1" in a.only:
        res["P1"] = p1(ops, dev)
        log("P1", json.dumps(res["P1"], default=str))
    if "2" in a.only:
        res["P2"] = p2(dev, a.awq)
        log("P2", json.dumps(res["P2"]))
    if "3" in a.only:
        res["P3"] = p3(ops, dev)
        log("P3", json.dumps(res["P3"], default=str))
    if "4" in a.only:
        res["P4"] = p4(ops, dev)
        log("P4", json.dumps(res["P4"], default=str))


if __name__ == "__main__":
    main()
