#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""D4-M1 offline comparison of the MTP drafter formats against BF16 on CPU samples (formhp-mtpfmt-1104).

PROXY, named as such: the real drafter input (the target's final residual + the token, through fc fusion, HC, attention) needs a boot
dump that does not exist yet. What runs here is the MTP layer's MoE block (router -> top-10 routed experts + gated shared expert) on
proxy hidden states ``x = rms_norm(embed(token))`` of real tokens of a few prompts, then ``logits = lm_head(rms_norm(x + moe(x)))``.
That isolates exactly what the formats change in the routed experts / shared expert and turns it into the quantities that move the
acceptance (KLD of the next-token distribution, top-1 agreement). The Q8_0 projections are compared per tensor (relative output error
on the same proxy inputs); the Basalt "tuned" dense is a different (self-distilled) weight set, not a quantisation of ours -- its
distance to BF16 is reported, its acceptance only a boot can tell.

Arms: bf16 (reference) | q2 (our Q2_0 == Basalt's mtp/experts section, byte-identical) | nvfp4 (ModelOpt recipe, the fallback) |
q2+q8own (Q2_0 experts + our Q8_0 shared expert) | q2+q8tuned (Q2_0 experts + Basalt's tuned Q8_0 shared expert, router, gate).

Weights: routed experts BF16 from the Minachist checkpoint's mtp.* (bit-identical to Basalt's BF16 source and to dealignai -- sha256
checked 04.11.), router / shared expert from the same, embed_tokens + lm_head BF16 from the NVIDIA checkpoint (fc694b54), Basalt sections
from FLLIPER_FORMHP_MTP_BASALT_DIR. CPU only, read-only. Usage:
    CUDA_VISIBLE_DEVICES= nice -n 19 python devtools/formhp_mtp_fmt_kld.py --json out.json [--tokens 384] [--threads 8]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
from flliper.srt import formhp_mtp_basalt as mb  # noqa: E402

MINACHIST = "/models/Qwen3.8-Flash-Next-INT4-Mixed-AutoRound-Minachist"
NVIDIA = "/models/Qwen3.8-Flash-Next-NVFP4-nvidia"
PROMPTS = [
    "def merge_sorted(a, b):\n    out = []\n    i = j = 0\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n",
    "The Odyssey follows Odysseus on his ten-year journey home after the fall of Troy, facing monsters, gods and temptation.",
    "Der Scheduler entscheidet je Runde, wie viele Zeilen jeder Sitz verifiziert; die Kosten steigen mit den verschiedenen Experten.",
    '{"name": "get_weather", "arguments": {"city": "Berlin", "unit": "celsius", "days": 3}}',
    "Theorem. For every prime p > 2, the number 2^(p-1) - 1 is divisible by p. Proof: by Fermat's little theorem,",
]


class Ckpt:
    def __init__(self, d):
        from safetensors import safe_open

        self.d = d
        self.wm = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
        self._open = safe_open
        self._h = {}

    def get(self, name):
        f = self.wm[name]
        if f not in self._h:
            self._h[f] = self._open(os.path.join(self.d, f), "pt")
        return self._h[f].get_tensor(name)

    def rows(self, name, idx):
        f = self.wm[name]
        if f not in self._h:
            self._h[f] = self._open(os.path.join(self.d, f), "pt")
        sl = self._h[f].get_slice(name)
        return torch.stack([sl[int(i)] for i in idx])


def rms(x, w=None, eps=1e-6):
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return y if w is None else y * (1.0 + w)


def kld_top(ref_logits, logits):
    lp = torch.log_softmax(ref_logits, -1)
    lq = torch.log_softmax(logits, -1)
    kld = (lp.exp() * (lp - lq)).sum(-1)
    t1 = (ref_logits.argmax(-1) == logits.argmax(-1)).float()
    a = ref_logits.topk(16, -1).indices
    b = logits.topk(16, -1).indices
    ov = torch.tensor([len(set(a[i].tolist()) & set(b[i].tolist())) / 16.0 for i in range(a.shape[0])])
    return kld, t1, ov


def head_logits(head_w, h, chunk=24576):
    outs = []
    for s in range(0, head_w.shape[0], chunk):
        outs.append(h @ head_w[s:s + chunk].to(torch.float32).t())
    return torch.cat(outs, -1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--basalt", default=mb.DEFAULT_BASALT_DIR)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    t0 = time.time()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(NVIDIA)
    ids = []
    for p in PROMPTS:
        ids += tok(p)["input_ids"]
    while len(ids) < a.tokens:
        ids += ids
    ids = ids[: a.tokens]
    nv, mi = Ckpt(NVIDIA), Ckpt(MINACHIST)
    emb = nv.rows("model.language_model.embed_tokens.weight", ids).to(torch.float32)
    x = rms(emb)
    gate = mi.get("mtp.layers.0.mlp.gate.weight").to(torch.float32)
    sg = mi.get("mtp.layers.0.mlp.shared_expert_gate.weight").to(torch.float32)
    sh = {k: mi.get(f"mtp.layers.0.mlp.shared_expert.{k}_proj.weight").to(torch.float32) for k in ("gate", "up", "down")}
    probs = torch.softmax(x @ gate.t(), -1)
    tw, ti = probs.topk(10, -1)
    tw = tw / tw.sum(-1, keepdim=True)   # norm_topk_prob
    used = sorted(set(ti.reshape(-1).tolist()))
    print(f"tokens {len(ids)} distinct experts {len(used)} ({time.time() - t0:.0f}s)", flush=True)
    tuned = None
    try:
        tuned = mb.load_basalt_dense("basalt_tuned", a.basalt)
    except (OSError, ValueError) as exc:
        print("no Basalt tuned dense:", exc)

    def q2(w):
        return mb.dequantize_q2_0(mb.quantize_q2_0(w))

    def nv4(w):
        return mb.dequantize_nvfp4(*mb.quantize_nvfp4(w))

    def q8(w):
        return mb.dequantize_q8_0(mb.quantize_q8_0(w), w.shape[1])

    ident = lambda w: w  # noqa: E731
    arms = {"bf16": (ident, ident, None), "q2": (q2, ident, None), "nvfp4": (nv4, ident, None), "q2+q8own": (q2, q8, None)}
    if tuned is not None:
        def tq(short):
            kind, t = tuned.tensor(short)
            return mb.dequantize_q8_0(t, tuned.index[short].cols) if kind == "q8_0" else t.to(torch.float32)
        arms["q2+q8tuned"] = (q2, ident, {"gate_w": tq("mlp.gate.weight"), "sgw": tq("mlp.shared_expert_gate.weight"),
                                          "shw": {k: tq(f"mlp.shared_expert.{k}_proj.weight") for k in ("gate", "up", "down")}})
    # routing per arm (the tuned arm has its own router), then ONE pass over the experts: each expert is read once (BF16) and
    # transformed per arm, only the tokens an arm routes to it are computed -- the 512 experts are never all held in fp32
    route = {}
    for name, (_fe, _fs, extra) in arms.items():
        gw = gate if not extra else extra["gate_w"]
        p = torch.softmax(x @ gw.t(), -1)
        w_, i_ = p.topk(10, -1)
        route[name] = (w_ / w_.sum(-1, keepdim=True), i_)
    ys = {name: torch.zeros_like(x) for name in arms}
    basalt_experts = os.path.join(a.basalt, mb.BASALT_FILES["experts"])
    basalt_experts = basalt_experts if os.path.exists(basalt_experts) else None
    experts = sorted(set(torch.cat([r[1].reshape(-1) for r in route.values()]).tolist()))
    for n_e, e in enumerate(experts):
        g = mi.get(f"mtp.layers.0.mlp.experts.{e}.gate_proj.weight").to(torch.float32)
        u = mi.get(f"mtp.layers.0.mlp.experts.{e}.up_proj.weight").to(torch.float32)
        d = mi.get(f"mtp.layers.0.mlp.experts.{e}.down_proj.weight").to(torch.float32)
        g13 = torch.cat([g, u])
        done = {}
        for name, (fe, _fs, _extra) in arms.items():
            w_, i_ = route[name]
            tok, slot = torch.nonzero(i_ == e, as_tuple=True)
            if tok.numel() == 0:
                continue
            key = fe.__name__ if hasattr(fe, "__name__") else name
            if key not in done:
                if key == "q2" and basalt_experts:
                    # byte-identical to quantize_q2_0 of these BF16 experts (test_our_q2_0_equals_basalts_experts_section): read, don't redo
                    gb, db = mb.read_basalt_expert(basalt_experts, e)
                    done[key] = (mb.dequantize_q2_0(torch.from_numpy(gb.copy())), mb.dequantize_q2_0(torch.from_numpy(db.copy())))
                else:
                    done[key] = (fe(g13), fe(d))
            a13, a2 = done[key]
            gu = x[tok] @ a13.t()
            ys[name].index_add_(0, tok, w_[tok, slot][:, None] * ((torch.nn.functional.silu(gu[:, :640]) * gu[:, 640:]) @ a2.t()))
        if n_e % 64 == 0:
            print(f"expert {n_e}/{len(experts)} ({time.time() - t0:.0f}s)", flush=True)
    for name, (_fe, fs, extra) in arms.items():
        shw = (extra or {}).get("shw") or {k: fs(v) for k, v in sh.items()}
        sgw_ = (extra or {}).get("sgw", sg)
        hs = (torch.nn.functional.silu(x @ shw["gate"].t()) * (x @ shw["up"].t())) @ shw["down"].t()
        ys[name] = ys[name] + torch.sigmoid(x @ sgw_.t()) * hs
    head_w = nv.get("lm_head.weight")
    res = {}
    ref_h = rms(x + ys["bf16"])
    ref_logits = head_logits(head_w, ref_h)
    for name, y in ys.items():
        if name == "bf16":
            continue
        lg = head_logits(head_w, rms(x + y))
        kld, t1, ov = kld_top(ref_logits, lg)
        moe_rel = float((y - ys["bf16"]).norm() / ys["bf16"].norm())
        res[name] = {"kld_mean": float(kld.mean()), "kld_p50": float(kld.median()), "kld_p95": float(kld.quantile(0.95)),
                     "top1_same": float(t1.mean()), "top16_overlap": float(ov.mean()), "moe_out_rel": moe_rel}
        print(name, json.dumps(res[name]), flush=True)
    # Q8_0 projections: relative output error on the proxy inputs (own Q8_0 of the BF16 tensor; tuned = distance of Basalt's weights)
    proj = {}
    for short in sorted(mb.MTP_Q8):
        name = "mtp." + (short if short.startswith(("fc_", "pre_")) else "layers.0." + short)
        try:
            w = mi.get(name).to(torch.float32)
        except KeyError:
            continue
        xin = x if w.shape[1] == 2560 else torch.randn(x.shape[0], w.shape[1], generator=torch.Generator().manual_seed(0))
        ref = xin @ w.t()
        r = {"own_q8_out_rel": float(((xin @ q8(w).t()) - ref).norm() / ref.norm())}
        if tuned is not None and short in tuned.index:
            kind, t = tuned.tensor(short)
            wt = mb.dequantize_q8_0(t, w.shape[1])
            r["tuned_vs_bf16_out_rel"] = float(((xin @ wt.t()) - ref).norm() / ref.norm())
        proj[short] = r
    out = {"proxy": "MoE block on rms_norm(embed(token)), logits through the NVIDIA BF16 lm_head", "tokens": len(ids),
           "distinct_experts": len(used), "arms": res, "projections": proj, "seconds": round(time.time() - t0, 1)}
    json.dump(out, open(a.json, "w"), indent=1)
    print(json.dumps(proj, indent=0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
