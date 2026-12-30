import argparse
import sys

import torch

sys.path.insert(0, "/kld")
import kld_a8_op_int4 as K  # noqa: E402
from flliper.srt.layers.quantization.compressed_tensors.schemes import (  # noqa: E402
    CompressedTensorsWNA16A8MoE, CompressedTensorsWNA16MoE)

ap = argparse.ArgumentParser()
ap.add_argument("--out")
ap.add_argument("--model")
a = ap.parse_args()
W = K.load_layer(a.model, 23)
s = W["w13_scale"].float()
s2 = W["w2_scale"].float()
print("w13 scale min/med/max", s.min().item(), s.median().item(), s.max().item(), "w2", s2.min().item(), s2.median().item(), s2.max().item())
print("ratio max/median w13", (s.max() / s.median()).item(), "w2", (s2.max() / s2.median()).item())
dev = "cuda"
for variant in ["real", "flatscale"]:
    WW = dict(W)
    if variant == "flatscale":
        WW["w13_scale"] = torch.full_like(W["w13_scale"], 0.01)
        WW["w2_scale"] = torch.full_like(W["w2_scale"], 0.01)
    s8, l8, held = K.build(CompressedTensorsWNA16A8MoE, WW, dev)
    s16, l16, _ = K.build(CompressedTensorsWNA16MoE, WW, dev)
    print(variant, "factors", {n: getattr(l8, n).item() for n in dir(l8) if n.endswith("act_scale_factor")})
    x = K.make_acts("S1", 8, W["hc_norm"], 1).to(dev)
    w, ids = K.route(x, W["router"].to(dev))
    ref = K.reference(WW, held, x, w, ids, dev)
    y8 = K.apply(s8, l8, x, w, ids).float()
    y16 = K.apply(s16, l16, x, w, ids).float()
    print(variant, "ref norm", ref.norm(dim=1)[:4].tolist(), "y16", y16.norm(dim=1)[:4].tolist(), "y8", y8.norm(dim=1)[:4].tolist())
    ids1 = ids[:, :1].contiguous()
    w1 = torch.ones_like(w[:, :1])
    r1 = K.reference(WW, held, x, w1, ids1, dev)
    a1 = K.apply(s8, l8, x, w1, ids1).float()
    b1 = K.apply(s16, l16, x, w1, ids1).float()
    print(variant, "top1 rel a8", ((a1 - r1).norm(dim=1) / r1.norm(dim=1)).tolist()[:4],
          "a16", ((b1 - r1).norm(dim=1) / r1.norm(dim=1)).tolist()[:4])
