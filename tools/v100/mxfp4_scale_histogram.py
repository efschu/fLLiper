#!/usr/bin/env python3
"""Histogram of the e8m0 scale codes of an MXFP4 safetensors checkpoint (compressed-tensors ``weight_scale`` / gpt-oss ``*_scales``): how much of it
lies inside 103..142 = 2^-24 .. 2^15, the codes whose 2^(e-127) is an fp16 number (formhp_v100_experts_tm.E8M0_MIN / MAX). Reads scale tensors only.

  python3 -I tools/v100/mxfp4_scale_histogram.py <checkpoint dir> [--layers 0,23] [--experts 16]

07.11.: no MXFP4 safetensors checkpoint exists on host:/models (the 15 checkpoints there are NVFP4, FP8, int4 / AWQ, W8, GGUF), so
the histogram of a real one is still to be taken; the V100 path refuses an out-of-range code BY NAME (it never rounds a checkpoint scale)."""
import argparse
import collections
import json
import os
import sys

import torch
from safetensors import safe_open


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--layers", default="0,1,2,3")
    ap.add_argument("--experts", type=int, default=16)
    ap.add_argument("--lo", type=int, default=103)
    ap.add_argument("--hi", type=int, default=142)
    a = ap.parse_args()
    wm = json.load(open(os.path.join(a.ckpt, "model.safetensors.index.json")))["weight_map"]
    hist = collections.Counter()
    for L in [int(x) for x in a.layers.split(",")]:
        keys = sorted(k for k in wm if f".layers.{L}.mlp.experts." in k and (k.endswith(".weight_scale") or k.endswith("_proj_scales")))
        if len(keys) > a.experts * 3:          # compressed-tensors: 3 scale tensors per expert; gpt-oss: 2 fused tensors per layer
            keys = keys[:a.experts * 3]
        for k in keys:
            with safe_open(os.path.join(a.ckpt, wm[k]), framework="pt") as f:
                t = f.get_tensor(k).view(torch.uint8)
            for i, c in enumerate(torch.bincount(t.reshape(-1).long(), minlength=256).tolist()):
                if c:
                    hist[i] += c
    if not hist:
        print("no e8m0 scale tensors found (weight_scale / *_proj_scales)")
        return 2
    tot = sum(hist.values())
    inside = sum(c for e, c in hist.items() if a.lo <= e <= a.hi)
    print(f"{tot} e8m0 codes, range {min(hist)}..{max(hist)}, inside {a.lo}..{a.hi}: {inside} ({100.0 * inside / tot:.4f} %)")
    for e in sorted(hist):
        print(f"  e8m0 {e:3d} = 2^{e - 127:+d}: {hist[e]:10d}{'' if a.lo <= e <= a.hi else '   <-- OUTSIDE the fp16 range'}")
    return 0 if inside == tot else 1


if __name__ == "__main__":
    sys.exit(main())
