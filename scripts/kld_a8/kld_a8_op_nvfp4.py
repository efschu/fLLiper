#!/usr/bin/env python3
"""kld_a8_op_nvfp4.py -- operator-level error of FP4-A4 (5090, native NVFP4 incl. FP4 activation) vs FP4-A8i@sm86
(3080, NVFP4 weights on the INT8 tensor cores, int8 activation per token) on REAL NF NVFP4 expert weights.

Runs INSIDE the image on ONE card; the arm follows the card:
  sm_120 -> FP4-A4:  ModelOptFp4LinearMethod (backend cutlass, the native branch), activation fp4_quantize with the
                     checkpoint's STATIC input_scale (per expert; gate/up share one, as the cutlass MoE path takes
                     max over the w13 shards), fp4 GEMM, bf16 out.
  sm_86  -> FP4-A8i: the same processed native layout (native branch forced as in test_nvfp4_w4a8.py), then the
                     serving seam nvfp4_w4a8_int8_apply (decode GEMV for M <= 48, tiled INT8 GEMM above).
Both arms run each routed expert as its three linears (gate, up, down) on the tokens routed to it, SiLU(gate)*up in
bf16 between, and combine with the router weights in fp32 -- the per-expert arithmetic a fused MoE kernel performs.

Reference (fp64, identical on both cards up to fp64 summation order): dequantised NVFP4 weights (e2m1 x e4m3 block scale x
weight_scale_2) and UNquantised bf16 activations, fp32 intermediate. Weight quantisation is common to both arms.

Activations: the proxies of kld_a8_op_int4.py (S1/S2/S3), scaled per layer by ONE factor so that the max |x| of a
2048-token batch of the same proxy equals the median calibrated amax of the gate inputs (input_scale * 448 * 6) --
the static FP4 activation scale then sits where calibration put it. Reported: the fraction of activation elements
above the routed expert's calibrated amax (would saturate the FP4 block scale).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

torch.backends.cuda.matmul.allow_tf32 = False

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kld_a8_op_int4 as I4  # noqa: E402  (make_acts, route, row_stats, crest)

E_TOTAL, HIDDEN, INTER, TOPK = 512, 2560, 640, 10
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


def load_layer(model_dir: str, layer: int):
    from safetensors import safe_open

    idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
    pfx = f"model.language_model.layers.{layer}.mlp."
    handles = {}

    def get(name):
        fn = idx[name]
        if fn not in handles:
            handles[fn] = safe_open(os.path.join(model_dir, fn), "pt")
        return handles[fn].get_tensor(name)

    ex = []
    for e in range(E_TOTAL):
        d = {}
        for p in ("gate_proj", "up_proj", "down_proj"):
            b = f"{pfx}experts.{e}.{p}."
            d[p] = dict(w=get(b + "weight"), ws=get(b + "weight_scale"), ws2=get(b + "weight_scale_2").float().reshape(1),
                        ins=get(b + "input_scale").float().reshape(1))
        ex.append(d)
    lay = f"model.language_model.layers.{layer}."
    return dict(ex=ex, router=get(pfx + "gate.weight"), hc_norm=get(lay + "mlp_hyper_connection.hc_norm.weight"))


def dequant(t: dict, dev) -> torch.Tensor:
    """fp64 [N, K] = e2m1 * e4m3 block scale * weight_scale_2 (element 2j in the LOW nibble of byte j)."""
    w = t["w"].to(dev)
    lut = torch.tensor(E2M1, dtype=torch.float64, device=dev)
    n = w.shape[0]
    codes = torch.empty((n, w.shape[1] * 2), dtype=torch.long, device=dev)
    codes[:, 0::2] = (w & 0xF).long()
    codes[:, 1::2] = (w >> 4).long()
    vals = lut[codes].view(n, -1, 16) * t["ws"].to(dev).double().unsqueeze(-1)
    return vals.view(n, -1) * t["ws2"].to(dev).double()


def make_linear(t: dict, ins: torch.Tensor, dev):
    import flliper.srt.layers.quantization.modelopt_quant as mq

    cfg = mq.ModelOptFp4Config(is_checkpoint_nvfp4_serialized=True, group_size=16)
    method = mq.ModelOptFp4LinearMethod(cfg)
    n, k = t["w"].shape[0], t["w"].shape[1] * 2
    with torch.device(dev):
        layer = torch.nn.Module()
        method.create_weights(layer, k, [n], k, n, torch.bfloat16, weight_loader=lambda *a, **kw: None)
        layer.weight.data = t["w"].to(dev).clone()
        layer.weight_scale.data = t["ws"].to(dev).clone()
        layer.input_scale.data = ins.to(dev).clone()
        layer.weight_scale_2.data = t["ws2"].to(dev).clone()
        method.process_weights_after_loading(layer)
    return method, layer


class Arm:
    def __init__(self, sm: tuple, dev):
        import flliper.srt.layers.quantization.fp4_utils as fp4_utils
        import flliper.srt.layers.quantization.modelopt_quant as mq

        fp4_utils.FP4_GEMM_RUNNER_BACKEND = fp4_utils.Fp4GemmRunnerBackend.CUTLASS
        self.dev = dev
        if sm[0] == 12:
            self.name = "FP4-A4"
        elif sm == (8, 6):
            self.name = "FP4-A8i@sm86"
            mq.is_blackwell_supported = lambda *a, **k: True  # native layout on the 3080 (as test_nvfp4_w4a8.py)
            from flliper.srt.layers.quantization.nvfp4_w4a8_int8 import nvfp4_w4a8_int8_apply

            self._w4a8 = nvfp4_w4a8_int8_apply
        else:
            raise SystemExit(f"no arm for sm {sm}")

    def linear(self, ml, x):
        method, layer = ml
        if self.name == "FP4-A4":
            return method.apply(layer, x)
        return self._w4a8(x, layer.weight, layer.weight_scale_interleaved, layer.weight_scale_2.max(),
                          int(layer.output_size_per_partition))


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
    sm = torch.cuda.get_device_capability()
    arm = Arm(sm, dev)
    res = {"schema": "kld-a8-op-nvfp4/1", "device": torch.cuda.get_device_properties(0).name, "cc": list(sm),
           "arm": arm.name, "model": a.model, "started": time.strftime("%FT%TZ", time.gmtime()), "runs": []}
    print(f"[op-nvfp4] {res['device']} cc {sm} arm {arm.name}", flush=True)
    for L in [int(v) for v in a.layers.split(",")]:
        t0 = time.time()
        W = load_layer(a.model, L)
        ins13 = torch.stack([torch.maximum(d["gate_proj"]["ins"], d["up_proj"]["ins"]) for d in W["ex"]]).view(-1)
        ins2 = torch.stack([d["down_proj"]["ins"] for d in W["ex"]]).view(-1)
        amax13 = ins13 * 448.0 * 6.0
        amax_med = float(amax13.median())
        lin = []
        for d in W["ex"]:
            i13 = torch.maximum(d["gate_proj"]["ins"], d["up_proj"]["ins"])
            lin.append({p: make_linear(d[p], i13 if p != "down_proj" else d[p]["ins"], dev)
                        for p in ("gate_proj", "up_proj", "down_proj")})
        print(f"[op-nvfp4] layer {L} loaded+processed {time.time()-t0:.1f}s; calibrated gate amax median {amax_med:.3f} "
              f"min {float(amax13.min()):.3f} max {float(amax13.max()):.3f}; down amax median {float(ins2.median()*2688):.3f}",
              flush=True)
        router = W["router"].to(dev)
        for act in a.acts.split(","):
            calib = I4.make_acts(act, 2048, W["hc_norm"], a.seed * 7919 + L * 31 + 2048).float()
            fac = amax_med / float(calib.abs().max())
            for M in [int(v) for v in a.ms.split(",")]:
                x = (I4.make_acts(act, M, W["hc_norm"], a.seed * 7919 + L * 31 + M).float() * fac).to(torch.bfloat16).to(dev)
                w, ids = I4.route(x, router)
                ref = torch.zeros(M, HIDDEN, dtype=torch.float64, device=dev)
                y = torch.zeros(M, HIDDEN, dtype=torch.float32, device=dev)
                over = 0
                for e in torch.unique(ids).tolist():
                    rows, slot = (ids == e).nonzero(as_tuple=True)
                    xe = x[rows]
                    over += int((xe.float().abs() > float(amax13[e])).sum())
                    wg, wu, wd = (dequant(W["ex"][e][p], dev) for p in ("gate_proj", "up_proj", "down_proj"))
                    xf = xe.double()
                    r_a = torch.nn.functional.silu(xf @ wg.t()) * (xf @ wu.t())
                    ref.index_add_(0, rows, w[rows, slot].double().unsqueeze(1) * (r_a @ wd.t()))
                    g = arm.linear(lin[e]["gate_proj"], xe)
                    u = arm.linear(lin[e]["up_proj"], xe)
                    act_bf = (torch.nn.functional.silu(g.float()) * u.float()).to(torch.bfloat16)
                    dn = arm.linear(lin[e]["down_proj"], act_bf)
                    y.index_add_(0, rows, w[rows, slot].unsqueeze(1) * dn.float())
                torch.cuda.synchronize()
                st = I4.row_stats(y, ref)
                if a.save:
                    saved[f"L{L}_{act}_M{M}"] = {"ref": ref.float().cpu(), "y": y.cpu(), "x": x.cpu()}
                run = {"layer": L, "act": act, "M": M, "x": I4.crest(x), "scale_factor": fac, "amax_cal_median": amax_med,
                       "frac_over_cal_amax": over / float(M * TOPK * HIDDEN), "arm": arm.name, "stats": st}
                res["runs"].append(run)
                print(f"[op-nvfp4] L{L} {act} M={M} {arm.name}: rel mean {st['rel_mean']:.5f} median {st['rel_median']:.5f} "
                      f"p99 {st['rel_p99']:.5f} max {st['rel_max']:.5f} test-metric {st['test_metric']:.4f} "
                      f"over-cal {run['frac_over_cal_amax']:.2e}", flush=True)
        del lin, W
        torch.cuda.empty_cache()
    res["ended"] = time.strftime("%FT%TZ", time.gmtime())
    with open(a.out, "w") as f:
        json.dump(res, f)
    if a.save:
        torch.save(saved, a.save)
    print(f"[op-nvfp4] wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
