#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""formhp-int8g32-1030: offline dense-layer error of the online quantisers against the BF16 checkpoint (CPU, no GPU).

For every tensor of the Form B host's online set (``formhp_dense_quant.dense_quant_policy`` = fp8 / fp8_head: attention,
QSA indexer, GDN in/out projections, shared experts, hyper-connection mixers, lm_head), read from the checkpoint's
safetensors one tensor at a time and processed in row chunks (bounded RAM; the lm_head is 248320 x 2560):

  weight space   rel L2 = ||W_hat - W||_F / ||W||_F of
                   fp8      per-channel E4M3 (the default, formhp_dense_quant.quantize_dense_e4m3_per_channel)
                   int8g32  INT8 + bf16 scale per 32 (formhp_dense_int8g32.quantize_int8_g32), exact q * s
                   int8g32k the same as the Marlin W8A16 kernel multiplies it: bf16(q * s)
  output space   rel L2 of y = x W^T against the BF16 product, x = T rows of N(0, 1) rounded to bf16 (fp32 accumulate):
                   w8a16_int8g32  bf16 x, int8g32k weight      (the int8g32 lane, every row count)
                   w8a16_fp8      bf16 x, fp8 weight           (the default's <= 16-row GEMV lane)
                   w8a8_fp8       per-token e4m3 x, fp8 weight (the default's > 16-row lane: prefill)

Aggregated per class (attn / gdn / shared / hc / head) as the energy-weighted rel L2 (sqrt(sum err^2 / sum ref^2)) and
the worst single tensor; one machine line ``FORMHP-DENSE-QERR {json}`` at the end.

    PYTHONPATH=<wt>/python python devtools/formhp_dense_qerr.py --layers 0,3,11 --head
    PYTHONPATH=<wt>/python python devtools/formhp_dense_qerr.py            # the whole set (minutes, ~2 GB RAM)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Tuple

import torch

DEFAULT_CKPT = "/models/Qwen3.8-Flash-Next-NVFP4-nvidia"
ROW_CHUNK = 8192
E4M3_MAX = 448.0
WEIGHT_ARMS = ("fp8", "int8g32", "int8g32k")
OUTPUT_ARMS = ("w8a16_int8g32", "w8a16_fp8", "w8a8_fp8")


def tensor_class(name: str) -> Optional[str]:
    if name.endswith("lm_head.weight"):
        return "head"
    if "input_mix_weight_" in name:
        return "hc"
    if ".shared_expert." in name:
        return "shared"
    if ".linear_attn." in name:
        return "gdn"
    if ".self_attn." in name:
        return "attn"
    return None


def online_tensors(ckpt: str) -> List[Tuple[str, str, List[int]]]:
    """(name, shard file, shape) of the online set, from the headers."""
    from flliper.srt.formhp_dense_quant import dense_quant_policy, host_dense_tensor
    from flliper.srt.formhp_loader_plan import _safetensors_header

    wm = json.load(open(os.path.join(ckpt, "model.safetensors.index.json")))["weight_map"]
    out = []
    for shard in sorted(set(wm.values())):
        for name, meta in _safetensors_header(os.path.join(ckpt, shard)).items():
            if name == "__metadata__" or not host_dense_tensor(name) or "embed_tokens" in name:
                continue
            if meta["dtype"] not in ("BF16", "F32") or len(meta["shape"]) != 2:
                continue
            dt = torch.bfloat16 if meta["dtype"] == "BF16" else torch.float32
            if dense_quant_policy(name, torch.Size(meta["shape"]), dt).action in ("fp8", "fp8_head"):
                out.append((name, shard, list(meta["shape"])))
    return out


def _layer_of(name: str) -> Optional[int]:
    m = re.search(r"\.layers\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def per_token_e4m3(x: torch.Tensor) -> torch.Tensor:
    s = (x.abs().amax(dim=1, keepdim=True) / E4M3_MAX).clamp_min(2.0**-30)
    return (x / s).to(torch.float8_e4m3fn).to(torch.float32) * s


def tensor_errors(w: torch.Tensor, x: torch.Tensor) -> Dict[str, Tuple[float, float]]:
    """{arm: (sum err^2, sum ref^2)} for one tensor, in row chunks."""
    from flliper.srt.formhp_dense_quant import dequantize_e4m3_per_channel, quantize_dense_e4m3_per_channel
    from flliper.srt.layers.quantization.formhp_dense_int8g32 import (
        dequantize_int8_g32,
        dequantize_marlin_semantics,
        quantize_int8_g32,
    )

    acc = {a: [0.0, 0.0] for a in WEIGHT_ARMS + OUTPUT_ARMS}
    xb = x.to(torch.bfloat16).to(torch.float32)
    x8 = per_token_e4m3(xb)
    for r0 in range(0, w.shape[0], ROW_CHUNK):
        wc = w[r0:r0 + ROW_CHUNK]
        w32 = wc.to(torch.float32)
        ref_w2 = float(w32.double().pow(2).sum())
        c8, s8 = quantize_dense_e4m3_per_channel(wc)
        w_fp8 = dequantize_e4m3_per_channel(c8, s8)
        ci, si = quantize_int8_g32(wc)
        w_i8 = dequantize_int8_g32(ci, si)
        w_i8k = dequantize_marlin_semantics(ci, si).to(torch.float32)
        for arm, wh in (("fp8", w_fp8), ("int8g32", w_i8), ("int8g32k", w_i8k)):
            acc[arm][0] += float((wh - w32).double().pow(2).sum())
            acc[arm][1] += ref_w2
        y_ref = xb @ w32.t()
        ref_y2 = float(y_ref.double().pow(2).sum())
        for arm, y in (("w8a16_int8g32", xb @ w_i8k.t()), ("w8a16_fp8", xb @ w_fp8.t()), ("w8a8_fp8", x8 @ w_fp8.t())):
            acc[arm][0] += float((y - y_ref).double().pow(2).sum())
            acc[arm][1] += ref_y2
    return {a: (v[0], v[1]) for a, v in acc.items()}


def rel(e: float, r: float) -> float:
    return math.sqrt(e / r) if r > 0 else 0.0


def main(argv: Optional[Iterable[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--layers", default="", help="comma list of layer indices (default: all)")
    ap.add_argument("--head", action="store_true", help="with --layers: include lm_head (always included without --layers)")
    ap.add_argument("--classes", default="", help="comma list of attn,gdn,shared,hc,head (default: all)")
    ap.add_argument("--rows", type=int, default=16, help="activation rows T of the output-space error")
    ap.add_argument("--seed", type=int, default=30)
    ap.add_argument("--json-out", default="")
    a = ap.parse_args(list(argv) if argv is not None else None)

    from safetensors import safe_open

    layers = {int(v) for v in a.layers.split(",") if v.strip()} if a.layers else None
    classes = {v.strip() for v in a.classes.split(",") if v.strip()} or None
    todo = []
    for name, shard, shape in online_tensors(a.ckpt):
        cls = tensor_class(name)
        if cls is None or (classes and cls not in classes):
            continue
        li = _layer_of(name)
        if layers is not None and not ((li is not None and li in layers) or (cls == "head" and a.head)
                                       or (li is None and cls != "head" and a.head)):
            continue
        todo.append((name, shard, shape, cls))
    if not todo:
        print("FORMHP-DENSE-QERR-ERROR nothing selected", file=sys.stderr)
        return 2
    gen = torch.Generator().manual_seed(a.seed)
    per_cls: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: {k: [0.0, 0.0] for k in WEIGHT_ARMS + OUTPUT_ARMS})
    worst: Dict[str, Dict[str, Tuple[float, str]]] = defaultdict(dict)
    handles = {}
    for i, (name, shard, shape, cls) in enumerate(todo):
        if shard not in handles:
            handles[shard] = safe_open(os.path.join(a.ckpt, shard), framework="pt")
        w = handles[shard].get_tensor(name)
        x = torch.randn(a.rows, shape[1], generator=gen)
        errs = tensor_errors(w, x)
        line = []
        for arm, (e, r) in errs.items():
            per_cls[cls][arm][0] += e
            per_cls[cls][arm][1] += r
            v = rel(e, r)
            if v > worst[cls].get(arm, (-1.0, ""))[0]:
                worst[cls][arm] = (v, name)
            line.append(f"{arm}={v:.3e}")
        print(f"[{i + 1}/{len(todo)}] {cls:6s} {name} {tuple(shape)} " + " ".join(line), flush=True)
        del w
    summary = {}
    print("\nclass   " + " ".join(f"{a_:>14s}" for a_ in WEIGHT_ARMS + OUTPUT_ARMS) + "   (energy-weighted rel L2)")
    for cls in ("attn", "gdn", "shared", "hc", "head"):
        if cls not in per_cls:
            continue
        vals = {arm: rel(*per_cls[cls][arm]) for arm in WEIGHT_ARMS + OUTPUT_ARMS}
        summary[cls] = {"rel_l2": vals, "worst": {arm: {"rel_l2": worst[cls][arm][0], "tensor": worst[cls][arm][1]}
                                                 for arm in vals}}
        print(f"{cls:7s} " + " ".join(f"{vals[arm]:14.3e}" for arm in WEIGHT_ARMS + OUTPUT_ARMS))
    res = {"ckpt": a.ckpt, "tensors": len(todo), "rows": a.rows, "seed": a.seed, "classes": summary}
    print("FORMHP-DENSE-QERR " + json.dumps(res, sort_keys=True))
    if a.json_out:
        with open(a.json_out, "w") as f:
            json.dump(res, f, indent=2, sort_keys=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
