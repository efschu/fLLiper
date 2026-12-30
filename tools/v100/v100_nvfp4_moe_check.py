#!/usr/bin/env python3
"""S3: 1Cat-vLLM v1.5.2 NVFP4-MoE kernels (SM70, raw e4m3 scale codes) on a Tesla V100,
checked against an fp32 reference computed from the checkpoint bits (Qwen3.8-Flash-Next NVFP4).

Run (on the host; the container path /srv/flliper/wt-fl-v100-1106 is /srv/rootfs/srv/flliper/wt-fl-v100-1106
on the host):

  ssh host 'cd /tmp && nice -n 19 nvv /opt/flliper/v100/bin/python -I \
      /srv/rootfs/srv/flliper/wt-fl-v100-1106/tools/v100/v100_nvfp4_moe_check.py \
      --layers 0,47 --subset 96 --device 1'

What it does
  * loads ONLY the experts of a scattered subset (default 96 of 512, seeded) of the given layers from the safetensors
  * splits every expert (inter 640) into 4 sub-experts of inter 160 (= 1Cat's TP4 shard shape, the only shape its
    Qwen3.8 kernels accept); sub-expert slot = local_expert*4 + shard. Gate/up rows and down columns are cut at the
    160 boundary (10 whole 16-groups), so every e4m3 block scale and the per-projection fp32 global stay untouched.
  * e2m1 nibbles are repacked by 1Cat's own nvfp4_sm70_prepare; e4m3 block-scale BYTES of the checkpoint are only
    permuted into 1Cat's scale order (the permutation is measured from nvfp4_sm70_prepare itself) -> raw codes +
    fp32 globals, consumed by the *_raw_* ops. No fp16 scale tensor is ever passed to a decode op.
  * the slot arrays of all layers live in ONE arena; each layer is a [512, ...] view at offset layer*subset*4
    (1Cat's ops insist on dim0 == 512; the 128-slot tail pad makes the last view legal).
  * decode (M = 1, 2, 6, 16): nvfp4_moe_qpn_raw_w13_swiglu_batch_sm70_out + nvfp4_moe_qpn_raw_w2_reduce_sm70_out,
    sub-routes packed into "virtual tokens" of 10 routes (same input row), fp16 virtual partials summed in fp32.
  * prefill (M = 512, 4096): nvfp4_expand_raw_scales_sm70_out (codes -> transient fp16 workspace, per call) +
    nvfp4_moe_indexed_dense_stage_sm70_out (W13) + SwiGLU + nvfp4_moe_dense_stage_sm70_out (W2) + fp32 weighted sum.
  * reference: fp32 on the V100 from the checkpoint bits (e2m1 x e4m3 x fp32 global), plus the same with bf16
    activations/stage outputs (the Marlin class) as yardstick.
  * timing: CUDA graphs (one per routing set, sets rotated so the weights do not sit in L2), CUDA events.
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

SP = "/opt/flliper/v100/lib/python3.12/site-packages/vllm/"
CKPT = "/models/Qwen3.8-Flash-Next-NVFP4-nvidia"
H, I, E, K = 2560, 640, 512, 10
NSH, IS = 4, 160  # shards per expert, inter per shard
SLOT_BYTES = 2560 * 320 // 2 + 160 * 320 + 160 * 2560 // 2 + 10 * 2560  # w13 nibbles+codes, w2 nibbles+codes
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
HBM = 900e9


def log(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------------------------------------------------------
# checkpoint
# ----------------------------------------------------------------------------------------------------------------
def load_experts(layer, experts, wm, projs=("gate_proj", "up_proj", "down_proj"), parts=("weight", "weight_scale", "weight_scale_2")):
    from safetensors import safe_open

    want = {}
    for e in experts:
        for p in projs:
            for s in parts:
                k = f"model.language_model.layers.{layer}.mlp.experts.{e}.{p}.{s}"
                want.setdefault(wm[k], []).append((e, p, s, k))
    out = {e: {p: {} for p in projs} for e in experts}
    for fn, items in want.items():
        with safe_open(os.path.join(CKPT, fn), framework="pt") as f:
            for e, p, s, k in items:
                out[e][p][s] = f.get_tensor(k)
    return out


def unpack_codes(packed_u8):
    """uint8 [N, K/2] (low nibble = even element) -> uint8 codes [K, N] (1Cat unpack_mxfp4_weight)."""
    lo = packed_u8 & 15
    hi = packed_u8 >> 4
    return torch.stack([lo, hi], dim=-1).flatten(-2).t().contiguous()


def deq(w_u8, s_e4m3, s2, lut):
    """fp32 [N, K] = e2m1 x e4m3 block scale (16 along K) x fp32 global (all exact up to the one fp32 product)."""
    n = w_u8.shape[0]
    codes = torch.stack([w_u8 & 15, w_u8 >> 4], dim=-1).view(n, -1).long()
    return lut[codes] * s_e4m3.float().repeat_interleave(16, dim=1) * s2.float().reshape(())


# ----------------------------------------------------------------------------------------------------------------
# 1Cat weight build
# ----------------------------------------------------------------------------------------------------------------
class Arena:
    def __init__(self, n_layers, s4, dev):
        self.s4 = s4
        n = n_layers * s4 + (512 - s4)
        self.w13 = torch.zeros(n, 2560, 40, dtype=torch.int32, device=dev)
        self.w2 = torch.zeros(n, 160, 320, dtype=torch.int32, device=dev)
        self.c13 = torch.zeros(n, 160, 320, dtype=torch.uint8, device=dev)
        self.c2 = torch.zeros(n, 10, 2560, dtype=torch.uint8, device=dev)
        self.g13 = torch.zeros(n, 2, dtype=torch.float32, device=dev)
        self.g2 = torch.zeros(n, 1, dtype=torch.float32, device=dev)

    def view(self, li):
        a = li * self.s4
        b = a + 512
        return dict(w13=self.w13[a:b], w2=self.w2[a:b], c13=self.c13[a:b], c2=self.c2[a:b], g13=self.g13[a:b], g2=self.g2[a:b])


def scale_perm(ops, codes_kn, kg, n, dev):
    """Flat source index of nvfp4_sm70_prepare's scale output, measured with index-coded fp16 inputs."""
    r = (torch.arange(kg, device=dev, dtype=torch.float32)[:, None].expand(kg, n) + 1).half().contiguous()
    col = torch.arange(n, device=dev)[None, :].expand(kg, n)
    # fp16 holds integers exactly only up to 2048: encode the column as hi*64 + lo in two calls
    ch = ((col // 64) + 1).half().contiguous()
    cl = ((col % 64) + 1).half().contiguous()
    pr = ops.nvfp4_sm70_prepare(codes_kn, r, 16, False)[1]
    ph = ops.nvfp4_sm70_prepare(codes_kn, ch, 16, False)[1]
    pl = ops.nvfp4_sm70_prepare(codes_kn, cl, 16, False)[1]
    assert pr.shape == (kg, n) and ph.shape == (kg, n), (pr.shape, ph.shape)
    pc = (ph.float() - 1).long() * 64 + (pl.float() - 1).long()
    src = ((pr.float() - 1).long() * n + pc).view(-1)
    assert torch.equal(torch.sort(src).values, torch.arange(kg * n, device=dev)), "prepare does not permute scales"
    return src, bool(torch.equal(src, torch.arange(kg * n, device=dev)))


def build_layer(ops, raw, experts, view, dev, perms):
    """Fill the layer's slots; returns (prepared fp16 scales [s4,...] of 1Cat's fp16 path, meta, proof dict)."""
    s4 = len(experts) * NSH
    prep13 = torch.empty(s4, 160, 320, dtype=torch.float16, device=dev)
    prep2 = torch.empty(s4, 10, 2560, dtype=torch.float16, device=dev)
    rt_bad13 = rt_bad2 = 0
    meta = None
    for l, e in enumerate(experts):
        g, u, d = raw[e]["gate_proj"], raw[e]["up_proj"], raw[e]["down_proj"]
        for t in (g, u, d):
            assert t["weight"].dtype == torch.uint8 and t["weight_scale"].dtype == torch.float8_e4m3fn
            assert t["weight_scale_2"].dtype == torch.float32 and t["weight_scale_2"].numel() == 1
        gg, gu, gd = (t["weight_scale_2"].reshape(()).to(dev) for t in (g, u, d))
        gw, uw, dw = (t["weight"].to(dev) for t in (g, u, d))
        gs, us, ds = (t["weight_scale"].to(dev) for t in (g, u, d))
        for s in range(NSH):
            slot = l * NSH + s
            r0, r1 = s * IS, (s + 1) * IS
            # ---- W13 (non-interleaved: N = [gate 160 | up 160])
            packed13 = torch.cat([gw[r0:r1], uw[r0:r1]], 0)  # [320, 1280]
            codes13 = unpack_codes(packed13)  # [2560, 320]
            sc13 = torch.cat([gs[r0:r1], us[r0:r1]], 0)  # e4m3 [320, 160]
            f13 = sc13.float()
            f13[:IS] *= gg
            f13[IS:] *= gu
            p13 = ops.nvfp4_sm70_prepare(codes13, f13.half().t().contiguous(), 16, False)
            meta13 = (int(p13[2][0].item()), int(p13[2][1].item())) if meta is None else None
            view["w13"][slot].copy_(p13[0].view(2560, 40))
            prep13[slot] = p13[1].view(160, 320)
            if "13" not in perms:
                perms["13"] = scale_perm(ops, codes13, 160, 320, dev)
            src = perms["13"][0]
            raw13 = sc13.view(torch.uint8).t().contiguous().view(-1)[src].view(160, 320)  # checkpoint bytes, permuted
            view["c13"][slot] = raw13
            view["g13"][slot, 0] = gg
            view["g13"][slot, 1] = gu
            # 1Cat's own round trip (prepared fp16 / global -> e4m3) must give the same bytes
            phys = torch.cat([gg.expand(IS), gu.expand(IS)])  # global per N column
            rt = (p13[1].view(160, 320).float() / phys[None, :]).to(torch.float8_e4m3fn).view(torch.uint8)
            rt_bad13 += int((rt != raw13).sum())
            # ---- W2 (K = inter shard)
            packed2 = dw[:, s * 80:(s + 1) * 80]  # [2560, 80]
            codes2 = unpack_codes(packed2.contiguous())  # [160, 2560]
            sc2 = ds[:, s * 10:(s + 1) * 10].contiguous()  # e4m3 [2560, 10]
            p2 = ops.nvfp4_sm70_prepare(codes2, (sc2.float() * gd).half().t().contiguous(), 16, False)
            if meta is None:
                meta = dict(w13=meta13, w2=(int(p2[2][0].item()), int(p2[2][1].item())))
            view["w2"][slot].copy_(p2[0].view(160, 320))
            prep2[slot] = p2[1].view(10, 2560)
            if "2" not in perms:
                perms["2"] = scale_perm(ops, codes2, 10, 2560, dev)
            raw2 = sc2.view(torch.uint8).t().contiguous().view(-1)[perms["2"][0]].view(10, 2560)
            view["c2"][slot] = raw2
            view["g2"][slot, 0] = gd
            rt = (p2[1].view(10, 2560).float() / gd).to(torch.float8_e4m3fn).view(torch.uint8)
            rt_bad2 += int((rt != raw2).sum())
    return prep13, prep2, meta, dict(roundtrip_mismatch_w13=rt_bad13, roundtrip_mismatch_w2=rt_bad2)


def scale_proofs(ops, view, prep13, prep2, s4, dev):
    """P2/P3: the raw expansion reproduces 1Cat's fp16 scales bit for bit (prefill: exact; decode: x16384 form)."""
    ws13 = torch.empty(512, 160, 320, dtype=torch.float16, device=dev)
    ws2 = torch.empty(512, 10, 2560, dtype=torch.float16, device=dev)
    out = {}
    for fast in (False, True):
        ops.nvfp4_expand_raw_scales_sm70_out(ws13, view["c13"], view["g13"], False, fast)
        ops.nvfp4_expand_raw_scales_sm70_out(ws2, view["c2"], view["g2"], False, fast)
        mul = 16384.0 if fast else 1.0
        out[f"w13_{'decode' if fast else 'prefill'}_bitequal"] = bool(torch.equal(ws13[:s4], prep13 * mul))
        out[f"w2_{'decode' if fast else 'prefill'}_bitequal"] = bool(torch.equal(ws2[:s4], prep2 * mul))
        out[f"w13_{'decode' if fast else 'prefill'}_mismatch"] = int((ws13[:s4] != prep13 * mul).sum())
        out[f"w2_{'decode' if fast else 'prefill'}_mismatch"] = int((ws2[:s4] != prep2 * mul).sum())
    return out


# ----------------------------------------------------------------------------------------------------------------
# reference (fp32 and bf16 class), on the V100
# ----------------------------------------------------------------------------------------------------------------
class Ref:
    def __init__(self, raw, experts, dev):
        lut = torch.tensor(E2M1, dtype=torch.float32, device=dev)
        self.w13, self.w2 = [], []
        for e in experts:
            g, u, d = raw[e]["gate_proj"], raw[e]["up_proj"], raw[e]["down_proj"]
            wg = deq(g["weight"].to(dev), g["weight_scale"].to(dev), g["weight_scale_2"].to(dev), lut)
            wu = deq(u["weight"].to(dev), u["weight_scale"].to(dev), u["weight_scale_2"].to(dev), lut)
            self.w13.append(torch.cat([wg, wu], 0))  # [1280, 2560]
            self.w2.append(deq(d["weight"].to(dev), d["weight_scale"].to(dev), d["weight_scale_2"].to(dev), lut))  # [2560, 640]

    def partial(self, x32, slots, wts, bf16=False):
        """sum_j w[t,j] * expert_{slots[t,j]}(x[t]) over slots >= 0; fp32 (bf16=True: Marlin-class roundings)."""
        T = x32.shape[0]
        out = torch.zeros(T, H, dtype=torch.float32, device=x32.device)
        rnd = (lambda z: z.bfloat16().float()) if bf16 else (lambda z: z)
        xx = rnd(x32)
        flat = slots.view(-1)
        tok = torch.arange(T, device=x32.device).repeat_interleave(K)
        w = wts.reshape(-1)
        for l in torch.unique(flat[flat >= 0]).tolist():
            sel = torch.nonzero(flat == l).squeeze(1)
            t = tok[sel]
            gu = rnd(xx[t] @ self.w13[l].t())
            a = rnd(F.silu(gu[:, :I]) * gu[:, I:])
            y = rnd(a @ self.w2[l].t())
            out.index_add_(0, t, y * w[sel, None])
        return rnd(out)


# ----------------------------------------------------------------------------------------------------------------
# 1Cat execution
# ----------------------------------------------------------------------------------------------------------------
def sub_routes(slots, wts):
    """[T,10] local slots (-1 = other tier) -> [T,40] sub-expert slots (local*4+shard) and weights."""
    ar = torch.arange(NSH, device=slots.device, dtype=torch.int32)
    sub = torch.where(slots[:, :, None] >= 0, slots[:, :, None] * NSH + ar, torch.full_like(slots[:, :, None], -1))
    ws = torch.where(slots[:, :, None] >= 0, wts[:, :, None].expand(-1, -1, NSH), torch.zeros_like(wts[:, :, None]))
    return sub.reshape(slots.shape[0], -1).contiguous(), ws.reshape(slots.shape[0], -1).contiguous()


class DecodePlan:
    """Static buffers for one decode call (graph-capturable exec)."""

    def __init__(self, slots, wts, V=None, chunk=16):
        dev = slots.device
        T = slots.shape[0]
        sub, ws = sub_routes(slots, wts)
        order = torch.argsort((sub < 0).to(torch.int8), dim=1, stable=True)
        sub, ws = torch.gather(sub, 1, order), torch.gather(ws, 1, order)
        nvalid = int((sub >= 0).sum(1).max())
        self.V = V if V is not None else max(1, math.ceil(nvalid / K))
        assert nvalid <= self.V * K
        n = T * self.V
        sub = sub[:, : self.V * K].reshape(n, K)
        ws = ws[:, : self.V * K].reshape(n, K)
        owner = torch.arange(T, device=dev).repeat_interleave(self.V)
        self.chunks = []
        P = 0
        for c0 in range(0, n, chunk):
            m = min(chunk, n - c0)
            p = 4 if m <= 4 else (8 if m <= 8 else 16)
            self.chunks.append((P, p))
            P += p
        ids = torch.full((P, K), -1, dtype=torch.int32, device=dev)
        wv = torch.zeros(P, K, dtype=torch.float32, device=dev)
        xrow = torch.zeros(P, dtype=torch.int64, device=dev)
        own = torch.zeros(P, dtype=torch.int64, device=dev)
        r = 0
        for (c0, (P0, p)) in zip(range(0, n, chunk), self.chunks):
            m = min(chunk, n - c0)
            ids[P0:P0 + m] = sub[c0:c0 + m]
            wv[P0:P0 + m] = ws[c0:c0 + m]
            xrow[P0:P0 + m] = owner[c0:c0 + m]
            own[P0:P0 + m] = owner[c0:c0 + m]
        self.ids, self.wv, self.xrow, self.own, self.P, self.T = ids.view(-1).contiguous(), wv.contiguous(), xrow, own, P, T
        self.inter = torch.empty(P * K, IS, dtype=torch.float16, device=dev)
        self.vout = torch.empty(P, H, dtype=torch.float16, device=dev)
        self.out = torch.empty(T, H, dtype=torch.float32, device=dev)
        self.slots_touched = int(torch.unique(sub[sub >= 0]).numel())

    def run(self, ops, view, x16, kernels_only=False):
        xin = x16.index_select(0, self.xrow)
        for P0, p in self.chunks:
            ops.nvfp4_moe_qpn_raw_w13_swiglu_batch_sm70_out(
                self.inter[P0 * K:(P0 + p) * K], xin[P0:P0 + p], view["w13"], view["c13"], view["g13"],
                self.ids[P0 * K:(P0 + p) * K], False)
            ops.nvfp4_moe_qpn_raw_w2_reduce_sm70_out(
                self.vout[P0:P0 + p], self.inter[P0 * K:(P0 + p) * K], view["w2"], view["c2"], view["g2"],
                self.ids[P0 * K:(P0 + p) * K], self.wv[P0:P0 + p])
        if kernels_only:
            return self.vout
        self.out.zero_()
        self.out.index_add_(0, self.own, self.vout.float())
        return self.out


class PrefillRunner:
    def __init__(self, ops, view, meta, dev):
        self.ops, self.view, self.dev = ops, view, dev
        self.ws13 = torch.empty(512, 160, 320, dtype=torch.float16, device=dev)
        self.ws2 = torch.empty(512, 10, 2560, dtype=torch.float16, device=dev)
        p13 = ops.awq_moe_build_strided_ptrs(view["w13"], self.ws13, meta["w13"][0], meta["w13"][1], 512)
        p2 = ops.awq_moe_build_strided_ptrs(view["w2"], self.ws2, meta["w2"][0], meta["w2"][1], 512)
        self.p13, self.p2 = p13, p2
        self.dense_ids = torch.arange(512, dtype=torch.int32, device=dev)

    def route(self, slots, wts):
        T = slots.shape[0]
        sub, ws = sub_routes(slots, wts)
        flat = sub.view(-1)
        sel = torch.nonzero(flat >= 0).squeeze(1)
        s = flat[sel]
        order = torch.argsort(s, stable=True)
        sel = sel[order]
        s = s[order]
        tok = (sel // (K * NSH)).to(torch.int32)
        w = ws.view(-1)[sel].contiguous()
        R = int(s.numel())
        Rp = max(10, math.ceil(R / 10) * 10)
        rows = torch.zeros(Rp, dtype=torch.int32, device=self.dev)
        rows[:R] = tok
        offs = torch.zeros(513, dtype=torch.int32, device=self.dev)
        offs[1:] = torch.cumsum(torch.bincount(s.long(), minlength=512), 0).to(torch.int32)
        # moe_unpermute: inv[t, c] = sorted row of sub-route (t, c); rows >= offs[512] (= R) are skipped (invalid lanes)
        inv = torch.full((T * K * NSH,), R, dtype=torch.int32, device=self.dev)
        inv[sel] = torch.arange(R, dtype=torch.int32, device=self.dev)
        return dict(T=T, R=R, Rp=Rp, rows=rows, offs=offs, offs64=offs.long(), inv=inv.view(T, K * NSH), ws=ws,
                    tok=tok.long(), w=w, slots_touched=int(torch.unique(s).numel()))

    def run(self, x16, rt, stages=None):
        ops, v, T, R, Rp = self.ops, self.view, rt["T"], rt["R"], rt["Rp"]
        xrows = max(T, Rp // 10)
        if not hasattr(self, "xbuf") or self.xbuf.shape[0] < xrows:
            self.xbuf = torch.zeros(xrows, H, dtype=torch.float16, device=self.dev)
        self.xbuf[:T].copy_(x16)
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(6)] if stages is not None else None
        if ev: ev[0].record()
        ops.nvfp4_expand_raw_scales_sm70_out(self.ws13, v["c13"], v["g13"], False, False)
        ops.nvfp4_expand_raw_scales_sm70_out(self.ws2, v["c2"], v["g2"], False, False)
        if ev: ev[1].record()
        gu = torch.empty(Rp, 320, dtype=torch.float16, device=self.dev)
        ops.nvfp4_moe_indexed_dense_stage_sm70_out(gu, self.xbuf[: Rp // 10], rt["rows"], rt["offs"], self.dense_ids,
                                                   self.p13[0], self.p13[1], 512, 2560, 320, 16)
        if ev: ev[2].record()
        a = (F.silu(gu[:R, :IS].float()) * gu[:R, IS:].float()).half()
        if ev: ev[3].record()
        y = torch.empty(R, H, dtype=torch.float16, device=self.dev)
        ops.nvfp4_moe_dense_stage_sm70_out(y, a, rt["offs"], self.dense_ids, self.p2[0], self.p2[1], 512, 160, 2560, 16)
        if ev: ev[4].record()
        out16 = torch.empty(T, H, dtype=torch.float16, device=self.dev)
        torch.ops._moe_C.moe_unpermute(y, rt["ws"], rt["inv"], rt["offs64"], K * NSH, out16)  # fp32 acc, fp16 out
        out = out16.float()
        if ev:
            ev[5].record()
            torch.cuda.synchronize()
            names = ("expand", "w13", "swiglu", "w2", "reduce")
            for i, nm in enumerate(names):
                stages[nm] = stages.get(nm, 0.0) + ev[i].elapsed_time(ev[i + 1])
        return out


# ----------------------------------------------------------------------------------------------------------------
# routing
# ----------------------------------------------------------------------------------------------------------------
def make_decode_routing(T, experts, g2l, gen, dev, hits_range=(3, 5), all_in_subset=False):
    sub_ids = torch.tensor(experts)
    others = torch.tensor([e for e in range(E) if e not in set(experts)])
    ids = torch.empty(T, K, dtype=torch.int64)
    for t in range(T):
        h = K if all_in_subset else int(torch.randint(hits_range[0], hits_range[1] + 1, (1,), generator=gen))
        a = sub_ids[torch.randperm(len(sub_ids), generator=gen)[:h]]
        b = others[torch.randperm(len(others), generator=gen)[: K - h]]
        ids[t] = torch.cat([a, b])[torch.randperm(K, generator=gen)]
    return finish_routing(ids, g2l, gen, dev)


def make_uniform_routing(T, g2l, gen, dev):
    logits = torch.randn(T, E, generator=gen)
    ids = torch.topk(logits, K, dim=1).indices
    return finish_routing(ids, g2l, gen, dev)


def finish_routing(ids, g2l, gen, dev):
    T = ids.shape[0]
    w = torch.softmax(torch.randn(T, K, generator=gen) * 1.5, dim=1).float()  # renormalised top-k (norm_topk_prob)
    ids = ids.to(dev)
    slots = g2l[ids].to(torch.int32)  # global -> local, -1 = not on this peer
    wts = torch.where(slots >= 0, w.to(dev), torch.zeros_like(w.to(dev)))  # tier_inputs: masked, NOT renormalised
    return ids, slots.contiguous(), wts.contiguous()


def errs(y, ref):
    d = (y.float() - ref).norm(dim=1)
    n = ref.norm(dim=1)
    ok = n > 0
    rel = d[ok] / n[ok]
    return float(rel.max()) if rel.numel() else 0.0, float(rel.mean()) if rel.numel() else 0.0


# ----------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="0,47")
    ap.add_argument("--subset", type=int, default=96)
    ap.add_argument("--seed", type=int, default=1106)
    ap.add_argument("--device", type=int, default=1)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--sets", type=int, default=24)
    ap.add_argument("--scan-all-scales", action="store_true", help="count zero/subnormal e4m3 codes over all 512 experts")
    args = ap.parse_args()
    assert args.subset * NSH <= 512, "one layer view holds at most 128 experts (512 sub-expert slots)"

    torch.ops.load_library(SP + "_C.abi3.so")
    torch.ops.load_library(SP + "_moe_C.abi3.so")
    ops = torch.ops._C
    dev = torch.device("cuda", args.device)
    torch.cuda.set_device(dev)
    p = torch.cuda.get_device_properties(dev)
    log(f"device cuda:{args.device} {p.name} cc{p.major}.{p.minor} bus={getattr(p, 'pci_bus_id', '?')} "
        f"mem={p.total_memory >> 20} MiB torch={torch.__version__}")
    assert (p.major, p.minor) == (7, 0), "not a V100"

    layers = [int(x) for x in args.layers.split(",")]
    gen = torch.Generator().manual_seed(args.seed)
    experts = sorted(torch.randperm(E, generator=gen)[: args.subset].tolist())
    log(f"subset {len(experts)}/512 experts: {experts[:12]} ... {experts[-4:]}")
    g2l = torch.full((E,), -1, dtype=torch.int64, device=dev)
    g2l[torch.tensor(experts, device=dev)] = torch.arange(len(experts), device=dev)
    wm = json.load(open(os.path.join(CKPT, "model.safetensors.index.json")))["weight_map"]

    s4 = len(experts) * NSH
    arena = Arena(len(layers), s4, dev)
    perms = {}
    results = {}
    for li, L in enumerate(layers):
        t0 = time.time()
        raw = load_experts(L, experts, wm)
        view = arena.view(li)
        prep13, prep2, meta, proof = build_layer(ops, raw, experts, view, dev, perms)
        proof.update(scale_proofs(ops, view, prep13, prep2, s4, dev))
        allc = torch.cat([view["c13"][:s4].reshape(-1), view["c2"][:s4].reshape(-1)])
        proof["codes_exp0_in_subset"] = int(((allc & 0x78) == 0).sum())
        proof["perm_identity_w13"], proof["perm_identity_w2"] = perms["13"][1], perms["2"][1]
        proof["meta"] = meta
        del prep13, prep2
        ref = Ref(raw, experts, dev)
        del raw
        log(f"[L{L}] built in {time.time() - t0:.1f}s  proofs: {proof}")
        res = results.setdefault(L, {"proof": proof, "err": {}, "time": {}})

        # ---------------- negative control: the raw ops read THESE codes / globals
        x16 = (torch.randn(1, H, generator=gen).bfloat16().float()).half().to(dev)
        _, sl, wt = make_decode_routing(1, experts, g2l, gen, dev, (5, 5))
        plan = DecodePlan(sl, wt)
        y0 = plan.run(ops, view, x16).clone()
        used = int(plan.ids[plan.ids >= 0][0])
        keep = view["c13"][used].clone()
        view["c13"][used] = torch.where((keep > 0) & (keep < 0x7E), keep + 1, keep)  # +1 ulp e4m3, one used slot
        y1 = plan.run(ops, view, x16).clone()
        view["c13"][used] = keep
        keepg = view["g2"][used].clone()
        view["g2"][used] *= 2.0
        y2 = plan.run(ops, view, x16).clone()
        view["g2"][used] = keepg
        y3 = plan.run(ops, view, x16)
        res["neg_control"] = dict(code_bump_changes_out=bool(not torch.equal(y0, y1)),
                                  global_x2_changes_out=bool(not torch.equal(y0, y2)),
                                  restored_bitequal=bool(torch.equal(y0, y3)))
        log(f"[L{L}] negative control {res['neg_control']}")

        # ---------------- correctness
        cases = [("dec_M1", 1, False), ("dec_M1_all10", 1, True), ("dec_M2", 2, False), ("dec_M6", 6, False),
                 ("dec_M6_c8", 6, False), ("dec_M16", 16, False), ("dec_M16_c8", 16, False),
                 ("pf_M512", 512, None), ("pf_M4096", 4096, None)]
        pfr = PrefillRunner(ops, view, meta, dev)
        for name, M, alls in cases:
            x32 = torch.randn(M, H, generator=gen).bfloat16().float().to(dev)  # host wire is bf16; bf16->fp16 exact here
            x16 = x32.half()
            if alls is None:
                _, sl, wt = make_uniform_routing(M, g2l, gen, dev)
                rt = pfr.route(sl, wt)
                y = pfr.run(x16, rt)
                extra = f"hits/token={float((sl >= 0).sum()) / M:.2f} sub-routes={rt['R']}"
            else:
                _, sl, wt = make_decode_routing(M, experts, g2l, gen, dev, all_in_subset=alls)
                plan = DecodePlan(sl, wt, chunk=8 if name.endswith("_c8") else 16)
                y = plan.run(ops, view, x16)
                extra = f"virtual_tokens={M * plan.V} padded={plan.P}"
            r32 = ref.partial(x32, sl, wt)
            rbf = ref.partial(x32, sl, wt, bf16=True)
            e1, ebf = errs(y, r32), errs(rbf, r32)
            nan = bool(torch.isnan(y).any() or torch.isinf(y).any())
            res["err"][name] = dict(max=e1[0], mean=e1[1], bf16_max=ebf[0], bf16_mean=ebf[1],
                                    ratio_mean=e1[1] / ebf[1] if ebf[1] else float("nan"), nan_inf=nan)
            log(f"[L{L}] {name:13s} 1cat max={e1[0]:.3e} mean={e1[1]:.3e} | bf16 max={ebf[0]:.3e} mean={ebf[1]:.3e} "
                f"| ratio={res['err'][name]['ratio_mean']:.2f} nan/inf={nan} | {extra}")
        del ref
        torch.cuda.empty_cache()

        # ---------------- timing: decode (CUDA graphs, rotating routing sets)
        for M, chunk in ((1, 16), (6, 16), (6, 8), (16, 16), (16, 8)):
            for kernels_only in (True, False):
                plans, graphs, xs = [], [], []
                for i in range(args.sets):
                    _, sl, wt = make_decode_routing(M, experts, g2l, gen, dev)
                    pl = DecodePlan(sl, wt, V=2, chunk=chunk)  # 3..5 hits -> <= 20 sub-routes -> 2 virtual tokens, fixed shapes
                    xx = torch.randn(M, H, generator=gen).half().to(dev)
                    for _ in range(3):
                        pl.run(ops, view, xx, kernels_only)
                    torch.cuda.synchronize()
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        pl.run(ops, view, xx, kernels_only)
                    plans.append(pl); graphs.append(g); xs.append(xx)
                for i in range(2 * args.sets):
                    graphs[i % args.sets].replay()
                torch.cuda.synchronize()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                for i in range(args.iters):
                    graphs[i % args.sets].replay()
                b.record()
                torch.cuda.synchronize()
                us = a.elapsed_time(b) * 1000.0 / args.iters
                touched = sum(pl.slots_touched for pl in plans) / len(plans)
                gbs = touched * SLOT_BYTES / (us * 1e-6) / 1e9
                key = f"dec_M{M}_c{chunk}{'_kern' if kernels_only else ''}"
                res["time"][key] = dict(us=us, experts_touched=touched / NSH, GBps=gbs, hbm_pct=100 * gbs * 1e9 / HBM)
                log(f"[L{L}] time {key:14s} {us:8.1f} us/call  experts={touched / NSH:.1f}  {gbs:6.1f} GB/s "
                    f"= {100 * gbs * 1e9 / HBM:.1f}% HBM")
                del plans, graphs, xs

        # ---------------- timing: prefill (eager, includes routing on GPU and the per-call scale expansion)
        for M in (512, 4096):
            sets = []
            for i in range(4):
                _, sl, wt = make_uniform_routing(M, g2l, gen, dev)
                sets.append((torch.randn(M, H, generator=gen).half().to(dev), sl, wt))
            for x16, sl, wt in sets:
                pfr.run(x16, pfr.route(sl, wt))
            torch.cuda.synchronize()
            n_it = max(4, args.iters // (8 if M == 4096 else 2))
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            rts = [pfr.route(sl, wt) for _, sl, wt in sets]
            torch.cuda.synchronize()
            a.record()
            for i in range(n_it):
                x16, sl, wt = sets[i % 4]
                pfr.run(x16, rts[i % 4])
            b.record()
            torch.cuda.synchronize()
            ms_exec = a.elapsed_time(b) / n_it
            a.record()
            for i in range(n_it):
                x16, sl, wt = sets[i % 4]
                pfr.run(x16, pfr.route(sl, wt))
            b.record()
            torch.cuda.synchronize()
            ms_all = a.elapsed_time(b) / n_it
            stages = {}
            for i in range(8):
                pfr.run(sets[i % 4][0], rts[i % 4], stages)
            stages = {k: v / 8 for k, v in stages.items()}
            R = sum(r["R"] for r in rts) / 4
            touched = sum(r["slots_touched"] for r in rts) / 4
            flops = 2 * R * (2560 * 320 + 160 * 2560)
            gbs = touched * SLOT_BYTES / (ms_exec * 1e-3) / 1e9
            res["time"][f"pf_M{M}"] = dict(ms_exec=ms_exec, ms_with_route=ms_all, tok_s=M / (ms_exec * 1e-3),
                                           tok_s_with_route=M / (ms_all * 1e-3), tflops=flops / (ms_exec * 1e-3) / 1e12,
                                           GBps_weights=gbs, hbm_pct=100 * gbs * 1e9 / HBM, sub_routes=R,
                                           experts_touched=touched / NSH, stages_ms=stages)
            log(f"[L{L}] time pf_M{M}: exec {ms_exec:.3f} ms ({M / (ms_exec * 1e-3):,.0f} tok/s), with route "
                f"{ms_all:.3f} ms ({M / (ms_all * 1e-3):,.0f} tok/s), {flops / (ms_exec * 1e-3) / 1e12:.2f} TFLOPS, "
                f"weights {gbs:.1f} GB/s = {100 * gbs * 1e9 / HBM:.1f}% HBM, sub-routes {R:.0f}, stages {stages}")
        del pfr
        torch.cuda.empty_cache()

    if args.scan_all_scales:
        from safetensors import safe_open
        for L in layers:
            raw = load_experts(L, list(range(E)), wm, parts=("weight_scale",))
            z = sum(int(((raw[e][p]["weight_scale"].view(torch.uint8) & 0x78) == 0).sum()) for e in raw for p in raw[e])
            tot = sum(raw[e][p]["weight_scale"].numel() for e in raw for p in raw[e])
            results[L]["scan_exp0_all512"] = (z, tot)
            log(f"[L{L}] all 512 experts: e4m3 codes with exponent 0 (zero/subnormal): {z} of {tot}")

    log("RESULT_JSON " + json.dumps(results, default=str))


if __name__ == "__main__":
    main()
