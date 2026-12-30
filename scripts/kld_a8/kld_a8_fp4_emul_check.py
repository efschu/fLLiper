#!/usr/bin/env python3
"""kld_a8_fp4_emul_check.py -- plausibility check of the FP4-A4 operator error: the same MoE with the activations
fake-quantised to NVFP4 in torch (block 16, e4m3 block scale from the checkpoint's static input_scale, E2M1 round to
nearest even, both GEMM inputs) against (a) the kernel output on the 5090 and (b) the fp32 reference. If (a) is small
and (b) reproduces the kernel's ~15 %, the 15 % is the arithmetic of FP4 activations, not a kernel/scale defect."""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kld_a8_op_int4 as I4  # noqa: E402
import kld_a8_op_nvfp4 as N4  # noqa: E402

E2M1_POS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def fp4_fake(x: torch.Tensor, input_scale: float) -> torch.Tensor:
    gsf = 1.0 / input_scale  # = 448*6/amax_cal
    m, k = x.shape
    xb = x.float().view(m, k // 16, 16)
    amax_b = xb.abs().amax(-1, keepdim=True)
    sf = (amax_b / 6.0 * gsf).clamp(max=448.0).to(torch.float8_e4m3fn).float()
    scaled = torch.where(sf > 0, xb * gsf / sf.clamp_min(1e-30), torch.zeros_like(xb)).clamp(-6, 6)
    grid = E2M1_POS.to(x.device)
    idx = (scaled.abs().unsqueeze(-1) - grid).abs().argmin(-1)
    q = grid[idx] * scaled.sign()
    return (q * sf / gsf).view(m, k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--layer", type=int, default=23)
    ap.add_argument("--M", type=int, default=256)
    ap.add_argument("--out")
    a = ap.parse_args()
    dev = "cuda"
    arm = N4.Arm(torch.cuda.get_device_capability(), dev)
    W = N4.load_layer(a.model, a.layer)
    i13 = float(torch.maximum(W["ex"][0]["gate_proj"]["ins"], W["ex"][0]["up_proj"]["ins"]))
    i2 = float(W["ex"][0]["down_proj"]["ins"])
    amax_med = i13 * 2688.0
    calib = I4.make_acts("S1", 2048, W["hc_norm"], 1008 * 7919 + a.layer * 31 + 2048).float()
    fac = amax_med / float(calib.abs().max())
    x = (I4.make_acts("S1", a.M, W["hc_norm"], 1008 * 7919 + a.layer * 31 + a.M).float() * fac).to(torch.bfloat16).to(dev)
    w, ids = I4.route(x, W["router"].to(dev))
    ref = torch.zeros(a.M, 2560, device=dev)
    emu = torch.zeros(a.M, 2560, device=dev)
    y = torch.zeros(a.M, 2560, device=dev)
    for e in torch.unique(ids).tolist():
        rows, slot = (ids == e).nonzero(as_tuple=True)
        xe = x[rows]
        wg, wu, wd = (N4.dequant(W["ex"][e][p], dev) for p in ("gate_proj", "up_proj", "down_proj"))
        xf = xe.float()
        r = torch.nn.functional.silu(xf @ wg.t()) * (xf @ wu.t())
        ref.index_add_(0, rows, w[rows, slot].unsqueeze(1) * (r @ wd.t()))
        xq = fp4_fake(xe, i13)
        h = (torch.nn.functional.silu(xq @ wg.t()) * (xq @ wu.t())).to(torch.bfloat16)
        emu.index_add_(0, rows, w[rows, slot].unsqueeze(1) * (fp4_fake(h, i2) @ wd.t()))
        lin = {p: N4.make_linear(W["ex"][e][p], W["ex"][e][p]["ins"] if p == "down_proj" else torch.tensor([i13]), dev)
               for p in ("gate_proj", "up_proj", "down_proj")}
        g = arm.linear(lin["gate_proj"], xe)
        u = arm.linear(lin["up_proj"], xe)
        dn = arm.linear(lin["down_proj"], (torch.nn.functional.silu(g.float()) * u.float()).to(torch.bfloat16))
        y.index_add_(0, rows, w[rows, slot].unsqueeze(1) * dn.float())

    def rel(p, q):
        return float(((p - q).norm(dim=1) / q.norm(dim=1)).mean())

    print(f"[fp4-check] {arm.name} L{a.layer} M={a.M}: kernel vs fp32-ref {rel(y, ref):.4f} | torch-FP4-emulation vs fp32-ref "
          f"{rel(emu, ref):.4f} | kernel vs emulation {rel(y, emu):.4f}", flush=True)


if __name__ == "__main__":
    main()
