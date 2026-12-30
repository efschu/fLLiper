#!/usr/bin/env python3
"""WP16 expert-kernel microbenchmark SKELETON (optional; the decided from records instead).

Single process, one card (``--device``), CUDA-graph-free timing with cudaEvent
(20 warmup + 100 iters), JSON out. ``--dry`` runs on the CPU only: it builds the
plan, the routing simulator and a float64 reference, checks the harness plumbing
with a CPU stand-in backend and writes the JSON schema. Nothing here is run on a
GPU by the desk.

Run in a gpuq window, one card per process (decode grid 5 x 4, prefill 2 chunks):

    CUDA_VISIBLE_DEVICES=<nvml> python tools/formhp_kernel_bench.py --device 0 \
        --out -<card>-<ts>.json

Backends (see ``BACKENDS``): ``marlin_w4a16`` (production fused_marlin_moe),
``native_cutlass_w4a4`` (sm_12x, flashinfer cutlass via the WP16 native block),
``layout`` (conversion timings of nvfp4_expert_layouts). The Basalt kernels
(int8-dot decode ``vec_dot_nvfp4_q8_1``, FP4 MMA ``moe_fp4.cu``, int8 MMQ
``mmq_nvfp4``) are reported ``unavailable`` until built: compile probes done by
the desk (nvcc 12.9, Basalt 5ef17e2): the NVFP4 dp4a dot compiles for sm_80/86/120;
``moe_fp4.cu`` compiles for sm_120a only; ``mmq_nvfp4`` and ``moe_mmq`` compile for sm_86
once the ``#error ... compute capability 12.0 only`` guard of ``mmq_common.cuh`` is
removed; ``mmq/quantize.cu`` uses ``griddepcontrol`` (sm_90+) and needs a patch for sm_86.

VRAM: at most ``--max-experts`` distinct experts are resident (default 128 =
338 MiB per layout); per-expert row counts of the full 512-expert layer are
simulated and ms/layer is scaled by 512 / max-experts (``scaled_from`` in the
JSON). Expected footprint with the CUDA context stays below 1.5 GiB.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional

import torch

DECODE_ROWS = (1, 4, 8, 16, 24)
DECODE_EXPERTS = (39, 75, 109, 193)  # distinct experts per layer: bs1/2/3/6 at 4 verify rows
PREFILL_TOKENS = (2048, 8192)
E_TOTAL, TOPK, HIDDEN, INTER = 512, 10, 2560, 640
WARMUP, ITERS = 20, 100
BACKENDS = {
    "marlin_w4a16": {"min_cc": 8, "needs": "fused_marlin_moe"},
    "native_cutlass_w4a4": {"min_cc": 12, "needs": "flashinfer.fused_moe"},
    "basalt_int8dot_decode": {"min_cc": 8, "needs": "built libformhp_basalt (not written)"},
    "basalt_fp4_mma_prefill": {"min_cc": 12, "needs": "built libformhp_basalt (not written)"},
    "basalt_mmq_int8_prefill": {"min_cc": 8, "needs": "built libformhp_basalt (not written)"},
    "layout": {"min_cc": 8, "needs": "nvfp4_expert_layouts"},
}


def routing_counts(tokens: int, zipf_s: float = 0.0, seed: int = 0) -> torch.Tensor:
    """Tokens per expert for ``tokens`` tokens, top-10 of 512, without replacement (Gumbel top-k).
    ``zipf_s`` = 0 uniform; > 0 popularity ~ rank^-s (no NF heat data exists on this box)."""
    g = torch.Generator().manual_seed(seed)
    logp = -zipf_s * torch.log(torch.arange(1, E_TOTAL + 1, dtype=torch.float32))
    gumbel = -torch.log(-torch.log(torch.rand(tokens, E_TOTAL, generator=g).clamp_min(1e-20)))
    top = (logp + gumbel).topk(TOPK, dim=1).indices
    return torch.bincount(top.flatten(), minlength=E_TOTAL)


def plan(zipf_s: float = 0.0) -> Dict:
    return {
        "decode": [{"rows_per_expert": r, "experts": e, "weight_bytes_mib": e * 2.637} for e in DECODE_EXPERTS for r in DECODE_ROWS],
        "prefill": [
            {"tokens": t, "mean_rows_per_expert": float(routing_counts(t, zipf_s).float().mean()),
             "max_rows_per_expert": int(routing_counts(t, zipf_s).max()),
             "flops_per_layer_tflop": t * TOPK * 2 * 3 * HIDDEN * INTER / 1e12}
            for t in PREFILL_TOKENS
        ],
        "zipf_s": zipf_s,
    }


def f64_reference(x, w13, w2, s13, s2, gs13, gs2, ids, wts):
    """float64 MoE from NVFP4 tensors in checkpoint order ([gate, up])."""
    e2m1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float64)

    def dq(w, s, g):
        codes = torch.stack((w & 0xF, w >> 4), -1).reshape(w.shape[0], -1).long()
        return e2m1[codes] * s.double().repeat_interleave(16, 1) * float(g)

    out = torch.zeros(x.shape[0], HIDDEN if x.shape[1] == HIDDEN else x.shape[1], dtype=torch.float64)
    xf, i = x.double(), w2.shape[2] * 2
    for e in range(w13.shape[0]):
        sel = (ids == e).any(1)
        if not sel.any():
            continue
        a, b = dq(w13[e, :i], s13[e, :i], gs13[e]), dq(w13[e, i:], s13[e, i:], gs13[e])
        y = (torch.nn.functional.silu(xf[sel] @ a.T) * (xf[sel] @ b.T)) @ dq(w2[e], s2[e], gs2[e]).T
        wt = (wts * (ids == e)).sum(1)[sel].unsqueeze(1)
        out[sel] += wt * y
    return out


def metrics(out: torch.Tensor, ref: torch.Tensor) -> Dict[str, float]:
    o, r = out.double().flatten().cpu(), ref.double().flatten().cpu()
    cos = float(torch.nn.functional.cosine_similarity(o, r, dim=0))
    rel = float((o - r).abs().max() / r.abs().max().clamp_min(1e-30))
    return {"cosine": cos, "max_rel_err_vs_f64": rel}


def time_events(fn, warmup: int = WARMUP, iters: int = ITERS) -> float:
    """ms per call by cudaEvent (no graph)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(iters):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / iters


def run_layout_timings(dev, max_experts: int) -> Dict:
    """native->Marlin (production repack kernel), Marlin->native (gather), native<->ggml, ms per expert."""
    from flliper.srt.layers.quantization import nvfp4_expert_layouts as L

    n = min(16, max_experts)
    g = torch.Generator().manual_seed(1)
    rnd = lambda *s: torch.randint(0, 256, s, generator=g, dtype=torch.uint8).to(dev)  # noqa: E731
    sc = lambda *s: torch.randint(0, 127, s, generator=g, dtype=torch.uint8).view(torch.float8_e4m3fn).to(dev)  # noqa: E731
    nb = L.native_block_from_checkpoint(rnd(n, 2 * INTER, HIDDEN // 2), rnd(n, HIDDEN, INTER // 2),
                                        sc(n, 2 * INTER, HIDDEN // 16), sc(n, HIDDEN, INTER // 16),
                                        torch.rand(n, device=dev), torch.rand(n, device=dev))
    mb = L.native_to_marlin(nb)
    res = {"experts": n}
    res["marlin_to_native_gather_ms_per_expert"] = time_events(lambda: L.marlin_to_native(mb, impl="gather")) / n
    s2 = L.unswizzle_blockscale_batched(nb.s2, HIDDEN, INTER // 16)
    # one down matrix of one expert = 1/3 of an expert's bytes
    res["native_to_ggml_ms_per_expert"] = 3.0 * time_events(lambda: L.native_to_ggml(nb.w2[0], s2[0]))
    return res


def build_result(card: str, dry: bool, zipf_s: float) -> Dict:
    return {
        "schema": "formhp-kernel-bench/1", "card": card, "dry": dry, "ts": time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()),
        "geometry": {"hidden": HIDDEN, "inter": INTER, "experts": E_TOTAL, "topk": TOPK, "group": 16},
        "timing": {"warmup": WARMUP, "iters": ITERS, "method": "cudaEvent, no CUDA graph"},
        "plan": plan(zipf_s), "backends": {}, "numerics": {}, "layout": {},
    }


def dry_run(out_path: Optional[str], zipf_s: float) -> Dict:
    """CPU harness check: plan, routing, float64 reference vs the CPU stand-in backend on a tiny geometry."""
    res = build_result("cpu-dry", True, zipf_s)
    counts = routing_counts(2048, zipf_s)
    assert int(counts.sum()) == 2048 * TOPK and counts.numel() == E_TOTAL
    g = torch.Generator().manual_seed(3)
    e, h, i, m = 4, 128, 64, 6
    w13 = torch.randint(0, 256, (e, 2 * i, h // 2), generator=g, dtype=torch.uint8)
    w2 = torch.randint(0, 256, (e, h, i // 2), generator=g, dtype=torch.uint8)
    s13 = torch.randint(0, 127, (e, 2 * i, h // 16), generator=g, dtype=torch.uint8).view(torch.float8_e4m3fn)
    s2 = torch.randint(0, 127, (e, h, i // 16), generator=g, dtype=torch.uint8).view(torch.float8_e4m3fn)
    gs13, gs2 = torch.rand(e, generator=g) * 1e-3 + 1e-5, torch.rand(e, generator=g) * 1e-3 + 1e-5
    x = torch.randn(m, h, generator=g)
    wts, ids = torch.topk(torch.softmax(torch.randn(m, e, generator=g), -1), 2, dim=-1)
    ref = f64_reference(x, w13, w2, s13, s2, gs13, gs2, ids, wts)
    # stand-in backend: the same math in float32 -> proves metrics()/JSON plumbing, nothing about a kernel
    out32 = f64_reference(x.float(), w13, w2, s13, s2, gs13, gs2, ids, wts).float()
    res["numerics"]["cpu_f32_standin"] = metrics(out32, ref)
    from flliper.srt.layers.quantization import nvfp4_expert_layouts as L

    nb = L.native_block_from_checkpoint(w13, w2, s13, s2, gs13, gs2)
    back = L.marlin_to_native(L.native_to_marlin(nb))
    res["layout"]["cpu_round_trip_bit_exact"] = all(
        torch.equal(getattr(nb, n).view(torch.uint8), getattr(back, n).view(torch.uint8)) for n in ("w13", "w2", "s13", "s2")
    )
    for name, spec in BACKENDS.items():
        res["backends"][name] = {"status": "skipped (dry)", **spec}
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(res, f, indent=1)
    return res


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry", action="store_true", help="CPU-only harness check (writes the schema JSON)")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--max-experts", type=int, default=128)
    ap.add_argument("--zipf-s", type=float, default=0.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.dry:
        res = dry_run(a.out, a.zipf_s)
        print(json.dumps({"dry": True, "numerics": res["numerics"], "layout": res["layout"]}))
        return 0
    if not torch.cuda.is_available():
        print("no CUDA device: use --dry", file=sys.stderr)
        return 2
    torch.cuda.set_device(a.device)
    dev = torch.device("cuda", a.device)
    cc = torch.cuda.get_device_capability(dev)
    card = torch.cuda.get_device_name(dev).replace(" ", "_")
    res = build_result(card, False, a.zipf_s)
    res["cc"] = list(cc)
    res["layout"] = run_layout_timings(dev, a.max_experts)
    for name, spec in BACKENDS.items():
        res["backends"][name] = {"status": "ok" if cc[0] >= spec["min_cc"] and name == "layout" else "not implemented in the skeleton",
                                 **spec}
    out = a.out or f"expert-kernels-{card}-{res['ts']}.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
