# SPDX-License-Identifier: Apache-2.0
"""formhp-expfmt-1030 GPU parity of the INT4 g128 expert format (run in a gpuq window, one card, small share):

  python test/manual/formhp_expfmt_gpu_parity.py [--device cuda:0] [--ckpt <Minachist dir>] [--layer 3] [--experts 8]

(a) Form A repack == Form B arena: the checkpoint's experts of one layer through EXACTLY what CompressedTensorsWNA16MoEMethod does
    on the card (weight_packed.T stack -> gptq_marlin_moe_repack; scales transposed into a bf16 param -> marlin_moe_permute_scales)
    against ``formhp_expert_format.INT4G128.native_to_marlin`` (torch reference) -- every byte.
(b) cold-ring converter on the card: ``ggml_i4_gate_up_to_marlin`` of the CPU tier's rows on cuda == the reference block.
(c) Marlin uint4b8 call over the Form B arena (``formhp_marlin_grouped.marlin_masked_moe``, gs None) against the float64 oracle
    of the checkpoint values (bf16-rounded scales -- the call's own) -- relative L2 below 2e-2 (bf16 activations / output).
Prints one PASS / FAIL line per check; exit code 1 on any FAIL.
"""

from __future__ import annotations

import argparse
import sys

import torch

DEFAULT_CKPT = "/models/Qwen3.8-Flash-Next-INT4-Mixed-AutoRound-Minachist-abl-wxp"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--layer", type=int, default=3)
    ap.add_argument("--experts", type=int, default=8)
    a = ap.parse_args()
    dev = torch.device(a.device)
    torch.cuda.set_device(dev)

    from flliper.srt import formhp_construct as C
    from flliper.srt import formhp_expert_format as ef
    from flliper.srt.hardware_backend.gpu.quantization.gptq_kernels import gptq_marlin_moe_repack
    from flliper.srt.layers.quantization import int4_expert_layouts as il
    from flliper.srt.layers.quantization.marlin_utils import marlin_moe_permute_scales

    ef.set_current(ef.INT4G128)
    src = C.CheckpointExpertSource(a.ckpt, ef.INT4G128)
    nes = [src.native_expert(a.layer, e) for e in range(a.experts)]
    ref = ef.INT4G128.native_to_marlin(C._native_block(nes))  # CPU reference
    bad = 0

    # (a) Form A on the card
    def packed_t(rows):  # [E, R, C/2] native uint8 -> CT's [E, C/8, R] int32 (the loader's transposed weight_packed)
        return torch.stack([r.contiguous().view(torch.int32).t().contiguous() for r in rows]).to(dev)

    w13 = packed_t([torch.cat([n.gate[0], n.up[0]], 0) for n in nes])
    w2 = packed_t([n.down[0] for n in nes])
    E = len(nes)
    empty = torch.empty((E, 0), dtype=torch.int32, device=dev)
    m13 = gptq_marlin_moe_repack(w13, empty, w13.shape[1] * 8, w13.shape[2], 4)
    m2 = gptq_marlin_moe_repack(w2, empty, w2.shape[1] * 8, w2.shape[2], 4)

    def scales_a(rows, size_k):
        st = torch.stack(rows)  # [E, N, K/128] fp16
        p = torch.empty(E, st.shape[2], st.shape[1], dtype=torch.bfloat16, device=dev)
        p.copy_(st.transpose(1, 2).to(dev))
        return marlin_moe_permute_scales(p, size_k, p.shape[2], 128)

    s13 = scales_a([torch.cat([n.gate[1], n.up[1]], 0) for n in nes], m13.shape[2])
    s2 = scales_a([n.down[1] for n in nes], (nes[0].down[1].shape[1]) * 128)
    for name, x, y in (("w13", m13, ref.w13), ("w2", m2, ref.w2), ("s13", s13, ref.s13), ("s2", s2, ref.s2)):
        ok = torch.equal(x.cpu().contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))
        bad += not ok
        print(f"{'PASS' if ok else 'FAIL'} (a) Form A gptq_marlin_moe_repack / marlin_moe_permute_scales == Form B arena: {name}")

    # (b) the cold converter on the card
    rows = [ef.INT4G128.ggml_from_native(n.gate, n.up, n.down) for n in nes]
    got = il.ggml_i4_gate_up_to_marlin(torch.stack([r.gu for r in rows]).to(dev), torch.stack([r.down for r in rows]).to(dev))
    for f in ref.fields():
        ok = torch.equal(getattr(got, f).cpu().contiguous().view(torch.uint8), getattr(ref, f).contiguous().view(torch.uint8))
        bad += not ok
        print(f"{'PASS' if ok else 'FAIL'} (b) ggml_i4_gate_up_to_marlin on {dev} == reference: {f}")

    # (c) the Marlin uint4b8 call over the arena
    from flliper.srt.layers.moe.formhp_marlin_grouped import marlin_masked_moe

    arena = type(ref)(*(getattr(ref, f).to(dev) for f in ("w13", "w2", "s13", "s2")))
    T, k = 6, 2
    g = torch.Generator().manual_seed(1)
    x = (torch.randn(T, nes[0].gate[0].shape[1] * 2, generator=g) * 0.5).to(torch.bfloat16)
    ids = torch.randint(0, E, (T, k), generator=g, dtype=torch.int32)
    w = torch.rand(T, k, generator=g)
    out = marlin_masked_moe(x.to(dev), arena, ids.to(dev), w.to(dev), mode="filtered").float().cpu()
    want = torch.zeros(T, x.shape[1], dtype=torch.float64)
    xf = x.double()
    for t in range(T):
        for j in range(k):
            n = nes[int(ids[t, j])]
            dq = lambda p: il.dequant_native_i4_float64(p[0], p[1].to(torch.bfloat16).to(torch.float32))  # noqa: E731
            gte, up_, dn = dq(n.gate), dq(n.up), dq(n.down)
            gg = xf[t] @ gte.T
            want[t] += float(w[t, j]) * (((gg * torch.sigmoid(gg)) * (xf[t] @ up_.T)) @ dn.T)
    rel = float((out.double() - want).norm() / want.norm().clamp_min(1e-30))
    ok = rel < 2e-2
    bad += not ok
    print(f"{'PASS' if ok else 'FAIL'} (c) marlin_masked_moe uint4b8 (gs None) vs float64 oracle: rel L2 {rel:.3e}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
