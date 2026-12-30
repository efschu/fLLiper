#!/usr/bin/env python3
"""kld_a8_op_int4.py -- operator-level error of INT4-A16 vs INT4-A8i on REAL NF expert weights.

Runs INSIDE the image (htsglang:cu130-weg2-rc12z30y9h88int22-27b-nf, PYTHONPATH=python from $FLLIPER_RIG_ROOT/src-nf) on ONE
card. For each chosen layer of Qwen3.8-Flash-Next-INT4-Mixed-AutoRound-Minachist-abl-wxp it loads all 512 routed
experts (compressed-tensors int4, g128, symmetric), the real router (mlp.gate.weight, top-10, softmax, renormalised)
and the real mlp_hyper_connection.hc_norm weight, then runs the SAME tokens through

  A16  = CompressedTensorsWNA16MoE   (Marlin W4A16, the default path)
  A8i  = CompressedTensorsWNA16A8MoE (Marlin W4A8, int8 activation per token; FLLIPER_MOE_ACT_INT8)

and compares each with an fp64 reference built from the DEQUANTISED int4 weights (the scales exactly as the scheme
holds them after loading) and the UNquantised bf16 activations. Weight quantisation is common to both arms
and to the reference; the error is activation quantisation + kernel arithmetic.

Activations (the real MoE input exists only inside a running model -- it is the output of
mlp_hyper_connection.mix, not of a module): NAMED proxies, see --acts:
  S1  N(0,1) per element (the H88 test inputs)
  S2  N(0,1) x c, c = 0.5 * mean_b(1 + hc_norm.weight[b]) per channel (Gemma RMSNorm per branch, sigmoid mix ~0.5)
  S3  Student-t(nu=4)/sqrt(2) x c (heavy tail)
All in bf16. int8 per-token quantisation is scale invariant, so only the SHAPE of a row matters here.

Per token row: rel = ||y - ref||_2 / ||ref||_2, cos(y, ref); the test metric mean|y-ref| / mean|ref| per batch.
Output: one JSON (--out) with per (layer, act, M, arm) aggregates and the per-row rel arrays.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from types import SimpleNamespace
from unittest import mock

import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

E_TOTAL, HIDDEN, INTER, GS, TOPK = 512, 2560, 640, 128, 10


def _ct_config():
    from flliper.srt.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsConfig

    cfg = {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "config_groups": {"group_0": {
            "targets": ["re:.*mlp.experts.*"],
            "weights": {"num_bits": 4, "type": "int", "symmetric": True, "strategy": "group", "group_size": GS},
            "input_activations": None}},
        "ignore": ["lm_head"],
    }
    return CompressedTensorsConfig.from_config(cfg)


def _weight_quant():
    from compressed_tensors.quantization import QuantizationArgs

    return QuantizationArgs(num_bits=4, type="int", symmetric=True, strategy="group", group_size=GS)


def load_layer(model_dir: str, layer: int):
    """CT checkpoint tensors of one layer, stacked in the scheme's create_weights layout:
    w13_packed int32 [E, K/8, 2N], w13_scale [E, K/GS, 2N], w2_packed [E, N/8, K], w2_scale [E, N/GS, K];
    router [E, K] bf16; hc_norm [4*K] bf16."""
    from safetensors import safe_open

    idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
    pfx = f"model.language_model.layers.{layer}.mlp."
    handles = {}

    def get(name):
        fn = idx[name]
        if fn not in handles:
            handles[fn] = safe_open(os.path.join(model_dir, fn), "pt")
        return handles[fn].get_tensor(name)

    w13p, w13s, w2p, w2s = [], [], [], []
    for e in range(E_TOTAL):
        b = f"{pfx}experts.{e}."
        g, u, d = (get(b + p + ".weight_packed") for p in ("gate_proj", "up_proj", "down_proj"))
        gs_, us_, ds_ = (get(b + p + ".weight_scale") for p in ("gate_proj", "up_proj", "down_proj"))
        assert tuple(g.shape) == (INTER, HIDDEN // 8) and tuple(d.shape) == (HIDDEN, INTER // 8), (g.shape, d.shape)
        w13p.append(torch.cat([g.t(), u.t()], dim=1).contiguous())
        w13s.append(torch.cat([gs_.t(), us_.t()], dim=1).contiguous())
        w2p.append(d.t().contiguous())
        w2s.append(ds_.t().contiguous())
    lay = f"model.language_model.layers.{layer}."
    out = dict(
        w13_packed=torch.stack(w13p), w13_scale=torch.stack(w13s),
        w2_packed=torch.stack(w2p), w2_scale=torch.stack(w2s),
        router=get(pfx + "gate.weight"), hc_norm=get(lay + "mlp_hyper_connection.hc_norm.weight"),
        scale_dtype=str(w13s[0].dtype),
    )
    return out


def unpack_int4(p: torch.Tensor, k: int) -> torch.Tensor:
    """int32 [..., K/8, N] packed along K (low nibble first) -> int [..., K, N] values 0..15."""
    shifts = torch.arange(0, 32, 4, device=p.device, dtype=torch.int32)
    q = (p.unsqueeze(-2) >> shifts.view(-1, 1)) & 0xF  # [..., K/8, 8, N]
    return q.reshape(*p.shape[:-2], k, p.shape[-1])


def dequant(p: torch.Tensor, s: torch.Tensor, k: int) -> torch.Tensor:
    """[K/8, N] packed + [K/GS, N] scale -> fp64 [K, N] = (q - 8) * s (exact: int4 x fp16/bf16 scale)."""
    q = unpack_int4(p, k).double() - 8.0
    return q * s.double().repeat_interleave(GS, dim=0)


def build(scheme_cls, W, dev):
    scheme = scheme_cls(_ct_config(), weight_quant=_weight_quant())
    with torch.device(dev):
        layer = torch.nn.Module()
        layer.moe_tp_size = 1
        layer.moe_tp_rank = 0
        layer.layer_id = 0
        layer.num_local_experts = E_TOTAL
        scheme.create_weights(layer, E_TOTAL, HIDDEN, INTER, torch.bfloat16)
        layer.w13_weight_packed.data.copy_(W["w13_packed"])
        layer.w2_weight_packed.data.copy_(W["w2_packed"])
        layer.w13_weight_scale.data.copy_(W["w13_scale"])
        layer.w2_weight_scale.data.copy_(W["w2_scale"])
        held = (layer.w13_weight_scale.detach().clone(), layer.w2_weight_scale.detach().clone())
        scheme.process_weights_after_loading(layer)
    scheme.moe_runner_config = SimpleNamespace(activation="silu", is_gated=True, routed_scaling_factor=None,
                                               swiglu_limit=None)
    return scheme, layer, held


def apply(scheme, layer, x, w, ids):
    d = mock.Mock()
    d.hidden_states = x
    d.topk_output = (w, ids, torch.zeros(x.shape[0], E_TOTAL, device=x.device))
    return scheme.apply_weights(layer, d).hidden_states


def route(x, router):
    logits = x.float() @ router.float().t()
    p = torch.softmax(logits, dim=-1)
    w, ids = torch.topk(p, TOPK, dim=-1)
    w = w / w.sum(-1, keepdim=True)
    return w.float(), ids.to(torch.int32)


def reference(W, held_scales, x, w, ids, dev):
    """fp64: sum_k w_k * down(silu(gate x) * up x) with dequantised weights (scales as held by the scheme)."""
    s13, s2 = held_scales
    M = x.shape[0]
    xf = x.double()
    out = torch.zeros(M, HIDDEN, dtype=torch.float64, device=dev)
    for e in torch.unique(ids).tolist():
        rows, slot = (ids == e).nonzero(as_tuple=True)
        w13 = dequant(W["w13_packed"][e].to(dev), s13[e], HIDDEN)  # [K, 2N]
        w2 = dequant(W["w2_packed"][e].to(dev), s2[e], INTER)  # [N, K]
        h = xf[rows] @ w13
        a = torch.nn.functional.silu(h[:, :INTER]) * h[:, INTER:]
        out.index_add_(0, rows, w[rows, slot].double().unsqueeze(1) * (a @ w2))
    return out


def make_acts(kind: str, M: int, hc_norm: torch.Tensor, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    c = 0.5 * (1.0 + hc_norm.float().view(4, HIDDEN)).mean(0)
    if kind == "S1":
        x = torch.randn(M, HIDDEN, generator=g)
    elif kind == "S2":
        x = torch.randn(M, HIDDEN, generator=g) * c
    elif kind == "S3":
        z = torch.randn(M, HIDDEN, generator=g)
        # Student-t(4) per element: z / sqrt(chi2_4 / 4), chi2 from the same generator
        u = torch.randn(M, HIDDEN, 4, generator=g).pow(2).sum(-1) / 4.0
        x = z / u.sqrt() / math.sqrt(2.0) * c
    else:
        raise ValueError(kind)
    return x.to(torch.bfloat16)


def row_stats(y: torch.Tensor, ref: torch.Tensor) -> dict:
    y = y.double()
    ref = ref.double()
    d = (y - ref).norm(dim=1)
    r = ref.norm(dim=1).clamp_min(1e-30)
    rel = (d / r)
    cos = torch.nn.functional.cosine_similarity(y, ref, dim=1)
    q = torch.quantile(rel, torch.tensor([0.5, 0.99], device=rel.device, dtype=rel.dtype))
    return {
        "rel_mean": float(rel.mean()), "rel_median": float(q[0]), "rel_p99": float(q[1]), "rel_max": float(rel.max()),
        "cos_min": float(cos.min()), "cos_mean": float(cos.mean()),
        "test_metric": float((y - ref).abs().mean() / ref.abs().mean()),
        "finite": bool(torch.isfinite(y).all()),
        "rel_rows": [round(float(v), 6) for v in rel.tolist()],
    }


def crest(x: torch.Tensor) -> dict:
    xf = x.float()
    c = xf.abs().amax(1) / xf.pow(2).mean(1).sqrt()
    return {"crest_median": float(c.median()), "crest_max": float(c.max()), "rms_mean": float(xf.pow(2).mean(1).sqrt().mean()),
            "amax": float(xf.abs().max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--layers", default="3,23,44")
    ap.add_argument("--ms", default="1,7,256,2048")
    ap.add_argument("--acts", default="S1,S2,S3")
    ap.add_argument("--seed", type=int, default=1008)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save", default="", help="torch.save of the per-run outputs (fp32) and the reference")
    a = ap.parse_args()
    dev = "cuda"
    saved = {}
    from flliper.srt.layers.quantization.compressed_tensors.schemes import (
        CompressedTensorsWNA16A8MoE, CompressedTensorsWNA16MoE)

    props = torch.cuda.get_device_properties(0)
    res = {"schema": "kld-a8-op-int4/1", "device": props.name, "cc": list(torch.cuda.get_device_capability()),
           "model": a.model, "torch": torch.__version__, "started": time.strftime("%FT%TZ", time.gmtime()), "runs": []}
    print(f"[op-int4] device {props.name} cc {res['cc']}", flush=True)
    for L in [int(v) for v in a.layers.split(",")]:
        t0 = time.time()
        W = load_layer(a.model, L)
        print(f"[op-int4] layer {L} loaded in {time.time()-t0:.1f}s scale dtype {W['scale_dtype']}", flush=True)
        s16, l16, held16 = build(CompressedTensorsWNA16MoE, W, dev)
        s8, l8, held8 = build(CompressedTensorsWNA16A8MoE, W, dev)
        assert torch.equal(held16[0], held8[0]) and torch.equal(held16[1], held8[1])
        router = W["router"].to(dev)
        for act in a.acts.split(","):
            for M in [int(v) for v in a.ms.split(",")]:
                x = make_acts(act, M, W["hc_norm"], a.seed * 7919 + L * 31 + M).to(dev)
                w, ids = route(x, router)
                ref = reference(W, held16, x, w, ids, dev)
                y16 = apply(s16, l16, x, w, ids)
                y8 = apply(s8, l8, x, w, ids)
                torch.cuda.synchronize()
                st16, st8 = row_stats(y16, ref), row_stats(y8, ref)
                d88 = row_stats(y8, y16.double())
                if a.save:
                    saved[f"L{L}_{act}_M{M}"] = {"ref": ref.float().cpu(), "A16": y16.float().cpu(), "A8i": y8.float().cpu()}
                run = {"layer": L, "act": act, "M": M, "x": crest(x), "A16": st16, "A8i": st8, "A8i_vs_A16": d88,
                       "n_experts_hit": int(torch.unique(ids).numel())}
                res["runs"].append(run)
                print(f"[op-int4] L{L} {act} M={M}: A16 rel mean {st16['rel_mean']:.5f} p99 {st16['rel_p99']:.5f} | "
                      f"A8i rel mean {st8['rel_mean']:.5f} p99 {st8['rel_p99']:.5f} max {st8['rel_max']:.5f} | "
                      f"test-metric A16 {st16['test_metric']:.4f} A8i {st8['test_metric']:.4f} | crest med {run['x']['crest_median']:.2f}",
                      flush=True)
        del s16, l16, s8, l8, W
        torch.cuda.empty_cache()
    res["ended"] = time.strftime("%FT%TZ", time.gmtime())
    with open(a.out, "w") as f:
        json.dump(res, f)
    if a.save:
        torch.save(saved, a.save)
    print(f"[op-int4] wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
