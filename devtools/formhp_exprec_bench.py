#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""formhp-exprec-1029 MICROBENCH: one tier call of one layer, per card x phase x arithmetic x kernel, the way production calls it.

Run it in a GPU window (one card, ~3-6 min per card; nothing else on the card), e.g.

    PYTHONPATH=<wt>/python python devtools/formhp_exprec_bench.py --device cuda:0 --out /tmp/exprec_5090.json
    PYTHONPATH=<wt>/python python devtools/formhp_exprec_bench.py --device cuda:1 --out /tmp/exprec_3080.json

What one row measures (all on the SAME synthetic arena and routing, the arena in Marlin layout exactly as a tier holds it):
  kernel  marlin      = formhp_marlin_grouped.marlin_masked_moe forced to w4a16 (the production call: MOE-LEAN chain when it applies)
          exprec16    = the exprec chain with bf16 activations (w4a16 arithmetic; separates the chain/launch effect from int8)
          w4a8, w4a4  = the exprec chain, int8 tensor cores (w4a8 = Q8 per 32 / Basalt q8_1, w4a4 = NVFP4 activations)
          pffp4       = 5090 prefill w4a4 of resident experts on the FP4 tensor cores (ggml scratch per wave + PFFP4 engine)
  phase   decode rows 8 (bs1) and 48 (bs6): the call is CAPTURED in a CUDA graph and the replay is timed (production = graphs);
          prefill rows 1024 / 4096 / 8192 as 2048-row sub-chunks (the exchange's prefill sub-chunk), eager, summed.
  us      median of --reps timed calls (CUDA events)
  GB/s    weight bytes READ (distinct experts of the call x 2,764,800 B Marlin expert-layer) / time, and % of the card's peak
  AI      FLOP / weight byte; TOPS = 2 x lookups x (H x 2I + I x H) / time -- for prefill against the int8 / bf16 / fp4 peaks
  rows/expert: the realized distribution of the routing (decode: --rows-hist, typically 1 to 5; the formb194/196 logs
          carry no per-expert row counts -- FORMHP-ROUND/ZC give experts per stage, not rows per expert)
--profile adds a per-kernel breakdown (torch.profiler, eager call): GEMM1 / GEMM2 / small kernels and launches per call, so the
gain from fewer launches (fusion) and the gain from int8 can be read apart.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from typing import Dict, List, Optional, Tuple

import torch

MARLIN_EXPERT_BYTES = 2_764_800   # w13 + w2 int32 codes + fp8 scales of one expert-layer (2560 x 640 geometry)
H, I = 2560, 640
# datasheet peaks (override on the command line; the 3080 BF16 figure is the measured GA10X unlock value)
PEAKS = {
    "5090": {"gbs": 1792.0, "bf16_tf": 209.5, "int8_tops": 838.0, "fp4_tops": 1676.0},
    "3080": {"gbs": 760.0, "bf16_tf": 109.8, "int8_tops": 238.0, "fp4_tops": 0.0},
}


def parse_hist(s: str) -> List[Tuple[int, float]]:
    out = []
    for part in s.split(","):
        r, p = part.split(":")
        out.append((int(r), float(p)))
    tot = sum(p for _, p in out)
    return [(r, p / tot) for r, p in out]


def make_arena(E: int, device: torch.device, seed: int):
    from flliper.srt.layers.quantization import nvfp4_expert_layout_kernels as K
    from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl

    g = torch.Generator().manual_seed(seed)
    w13 = torch.randint(0, 256, (E, 2 * I, H // 2), generator=g, dtype=torch.uint8)
    w2 = torch.randint(0, 256, (E, H, I // 2), generator=g, dtype=torch.uint8)
    s13 = (torch.rand(E, 2 * I, H // 16, generator=g) * 2 + 0.05).to(torch.float8_e4m3fn)
    s2 = (torch.rand(E, H, I // 16, generator=g) * 2 + 0.05).to(torch.float8_e4m3fn)
    gs13 = torch.rand(E, generator=g) * 0.002 + 0.0005
    gs2 = torch.rand(E, generator=g) * 0.002 + 0.0005
    nb = nl.native_block_from_checkpoint(w13, w2, s13, s2, gs13, gs2)
    nb = nl.NativeExpertBlock(*(t.to(device) for t in (nb.w13, nb.w2, nb.s13, nb.s2, nb.gs13, nb.gs2)))
    mb = K.native_to_marlin_gpu(nb)
    import dataclasses

    return dataclasses.replace(mb, gs13_f32=None, gs2_f32=None)


def routing_decode(T: int, k: int, E: int, share: float, hist: List[Tuple[int, float]], seed: int):
    """[T, k] slots of THIS tier: ~share x T x k live lookups; experts hit by r rows with probability hist[r]; a row never hits one
    expert twice. -> (slots int32, weights fp32, realized {rows: experts})."""
    g = torch.Generator().manual_seed(seed)
    target = max(1, int(round(share * T * k)))
    slots = torch.full((T, k), -1, dtype=torch.int32)
    free = [list(range(k)) for _ in range(T)]
    used, realized, live = set(), {}, 0
    rs = [r for r, _ in hist]
    ps = torch.tensor([p for _, p in hist])
    while live < target and len(used) < E:
        r = min(rs[int(torch.multinomial(ps, 1, generator=g))], T)
        rows = [int(x) for x in torch.randperm(T, generator=g)[:r] if free[int(x)]]
        if not rows:
            break
        e = int(torch.randint(0, E, (1,), generator=g))
        while e in used:
            e = (e + 1) % E
        used.add(e)
        for t in rows:
            j = free[t].pop(int(torch.randint(0, len(free[t]), (1,), generator=g)))
            slots[t, j] = e
            live += 1
        realized[len(rows)] = realized.get(len(rows), 0) + 1
    w = torch.rand((T, k), generator=g)
    w = torch.where(slots >= 0, w, torch.zeros_like(w))
    return slots, w, realized


def routing_prefill(T: int, k: int, E: int, share: float, seed: int):
    g = torch.Generator().manual_seed(seed)
    slots = torch.full((T, k), -1, dtype=torch.int32)
    for t in range(T):
        perm = torch.randperm(E, generator=g)[:k]
        live = torch.rand(k, generator=g) < share
        slots[t] = torch.where(live, perm.to(torch.int32), torch.full((k,), -1, dtype=torch.int32))
    w = torch.rand((T, k), generator=g)
    return slots, torch.where(slots >= 0, w, torch.zeros_like(w))


def call_fn(kernel: str, arena, peer: bool):
    from flliper.srt.layers.moe import formhp_exprec as xp
    from flliper.srt.layers.moe.formhp_marlin_grouped import marlin_masked_moe

    if kernel == "marlin":
        def f(h, s, w):
            with xp.force("w4a16"):
                if peer:
                    return marlin_masked_moe(h, arena, s, w, masked_weights=True)
                return marlin_masked_moe(h, arena, s, w, masked_weights=True, out_fp32=True)
        return f
    if kernel == "pffp4":
        return lambda h, s, w: xp.pffp4_resident(h, arena, s, w)
    arith = {"exprec16": "w4a16", "w4a8": "w4a8", "w4a4": "w4a4"}[kernel]
    return lambda h, s, w: xp.run_chain(h, arena, s, w, arith, out_fp32=not peer)


def time_graph(fn, args, reps: int, warmup: int) -> float:
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            fn(*args)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            fn(*args)
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) * 1000.0)
    del g
    return statistics.median(ts)


def time_eager(fn, chunks, reps: int, warmup: int) -> float:
    for _ in range(warmup):
        for c in chunks:
            fn(*c)
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for c in chunks:
            fn(*c)
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) * 1000.0)
    return statistics.median(ts)


def profile_breakdown(fn, args) -> Dict[str, float]:
    from torch.profiler import ProfilerActivity, profile

    fn(*args)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(5):
            fn(*args)
        torch.cuda.synchronize()
    agg: Dict[str, float] = {}
    n = 0
    for ev in prof.key_averages():
        if ev.device_type is None or getattr(ev, "self_device_time_total", getattr(ev, "self_cuda_time_total", 0)) <= 0:
            continue
        t = float(getattr(ev, "self_device_time_total", getattr(ev, "self_cuda_time_total", 0.0))) / 5.0
        name = ev.key
        cls = ("gemm1" if ("xp_gemm_kernel<true" in name or "xp_gemm_kernelILb1" in name) else
               "gemm2" if ("xp_gemm_kernel<false" in name or "xp_gemm_kernelILb0" in name) else
               "marlin" if "Marlin" in name or "marlin" in name else
               "fp4mma" if "gemm_kernel" in name or "moe_fp4" in name else "small")
        agg[cls] = agg.get(cls, 0.0) + t
        agg["launches"] = agg.get("launches", 0.0) + ev.count / 5.0
        n += 1
    return {k: round(v, 2) for k, v in agg.items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--experts", type=int, default=0, help="arena slots of the tier (0 = 160 on a 5090, 64 on a 3080)")
    ap.add_argument("--share", type=float, default=0.0, help="this tier's share of the lookups (0 = 0.5 host / 0.15 peer)")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--decode-rows", default="8,48")
    ap.add_argument("--prefill-rows", default="1024,4096,8192")
    ap.add_argument("--rows-hist", default="1:0.35,2:0.25,3:0.18,4:0.12,5:0.10")
    ap.add_argument("--kernels", default="marlin,exprec16,w4a8,w4a4,pffp4")
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--peak-gbs", type=float, default=0.0)
    ap.add_argument("--out", default="")
    ap.add_argument("--seed", type=int, default=20261029)
    a = ap.parse_args(argv)

    from flliper.srt.layers.moe import formhp_exprec as xp

    dev = torch.device(a.device)
    torch.cuda.set_device(dev)
    card = xp.card_of(dev) or "?"
    peer = card == "3080"
    peaks = dict(PEAKS.get(card, PEAKS["5090"]))
    if a.peak_gbs:
        peaks["gbs"] = a.peak_gbs
    E = a.experts or (160 if card == "5090" else 64)
    share = a.share or (0.5 if card == "5090" else 0.15)
    hist = parse_hist(a.rows_hist)
    kernels = [x for x in a.kernels.split(",") if x and (x != "pffp4" or card == "5090")]
    print(f"# card={card} device={dev} experts={E} share={share} k={a.k} kernels={kernels}", flush=True)
    t0 = time.time()
    arena = make_arena(E, dev, a.seed)
    print(f"# arena built in {time.time() - t0:.1f}s", flush=True)
    rows_out = []
    flop_per_lookup = 2 * (H * 2 * I + I * H)
    for T in [int(x) for x in a.decode_rows.split(",") if x]:
        slots, w, realized = routing_decode(T, a.k, E, share, hist, a.seed + T)
        h = (torch.randn(T, H, generator=torch.Generator().manual_seed(T)) * 1.5).to(torch.bfloat16).to(dev)
        s_d, w_d = slots.to(dev), w.to(dev)
        n_exp = int(torch.unique(slots[slots >= 0]).numel())
        lookups = int((slots >= 0).sum())
        nbytes = n_exp * MARLIN_EXPERT_BYTES
        for kern in kernels:
            if kern == "pffp4":
                continue
            fn = call_fn(kern, arena, peer)
            try:
                us = time_graph(fn, (h, s_d, w_d), a.reps, a.warmup)
            except Exception as exc:  # noqa: BLE001 -- named in the table
                print(f"decode T={T} {kern}: FAILED {type(exc).__name__}: {exc}", flush=True)
                continue
            row = dict(card=card, phase="decode", rows=T, kernel=kern, us=round(us, 2), experts=n_exp, lookups=lookups,
                       rows_per_expert=round(lookups / max(1, n_exp), 2), realized_hist=realized,
                       gbs=round(nbytes / us / 1e3, 1), pct_peak_bw=round(100 * nbytes / us / 1e3 / peaks["gbs"], 1),
                       ai_flop_per_byte=round(flop_per_lookup * lookups / nbytes, 2),
                       tops=round(flop_per_lookup * lookups / us / 1e6, 2))
            if a.profile:
                row["breakdown_us"] = profile_breakdown(fn, (h, s_d, w_d))
            rows_out.append(row)
            print(json.dumps(row), flush=True)
    for T in [int(x) for x in a.prefill_rows.split(",") if x]:
        slots, w = routing_prefill(T, a.k, E, share, a.seed + T)
        h = (torch.randn(T, H, generator=torch.Generator().manual_seed(T)) * 1.5).to(torch.bfloat16).to(dev)
        chunks = [(h[s:s + 2048], slots[s:s + 2048].to(dev), w[s:s + 2048].to(dev)) for s in range(0, T, 2048)]
        lookups = int((slots >= 0).sum())
        n_exp = int(torch.unique(slots[slots >= 0]).numel())
        nbytes = n_exp * MARLIN_EXPERT_BYTES * len(chunks)
        flops = flop_per_lookup * lookups
        with xp.phase_scope("prefill"):
            for kern in kernels:
                fn = call_fn(kern, arena, peer)
                try:
                    us = time_eager(fn, chunks, max(3, a.reps // 10), 1)
                except Exception as exc:  # noqa: BLE001
                    print(f"prefill T={T} {kern}: FAILED {type(exc).__name__}: {exc}", flush=True)
                    continue
                peak = (peaks["bf16_tf"] if kern in ("marlin", "exprec16") else
                        peaks["fp4_tops"] if kern == "pffp4" else peaks["int8_tops"])
                tops = flops / us / 1e6
                row = dict(card=card, phase="prefill", rows=T, kernel=kern, us=round(us, 1), experts=n_exp, lookups=lookups,
                           tops=round(tops, 1), pct_peak_compute=round(100 * tops / peak, 1) if peak else None,
                           peak_used=peak, gbs=round(nbytes / us / 1e3, 1), ai_flop_per_byte=round(flops / nbytes, 1))
                if a.profile:
                    row["breakdown_us"] = profile_breakdown(fn, chunks[0])
                rows_out.append(row)
                print(json.dumps(row), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"card": card, "peaks": peaks, "experts": E, "share": share, "rows": rows_out}, f, indent=1)
    # table
    print("\n| phase | rows | kernel | us | GB/s | %BW | TOPS | AI |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows_out:
        print(f"| {r['phase']} | {r['rows']} | {r['kernel']} | {r['us']} | {r.get('gbs')} | {r.get('pct_peak_bw', '-')} | "
              f"{r.get('tops')} | {r.get('ai_flop_per_byte')} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
