#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""formhp-d1overlap-1031 (D1b): what does the next-layer L2 prefetch buy on THIS card, with nothing but synthetic kernels around it.

One "layer" of the decode chain, in CUDA-graph replay (the form the Form B host runs):

    expert stand-in   a streaming read of ``--expert-mib`` MiB (the host tier's Marlin read of the layer's experts: DRAM busy, ~97 us on the 5090)
    hc small kernels  ``--small`` tiny dependent elementwise kernels (the hc mixer norm / down / end: ~40 us of latency-bound work, DRAM idle)
    dense GEMV        x [rows, K] @ W [N, K]^T in bf16, W = ``--w-mib`` MiB (the GDN in_proj / attention qkv: ~61 us at ~80 % of DRAM)

arms (per prefetch budget in MiB, ``--budgets``): 0 = no prefetch; b > 0 = at the layer's end the first b MiB of W go to L2 through jit_kernel/l2_prefetch.cuh
on a side stream forked inside the capture and joined once after the last layer (exactly formhp_l2pf's fork), ``--layers`` layers per graph so the join is once.
Reported: us per layer (graph replay / layers), the saving against budget 0, and the DRAM bytes the GEMV avoided are not measured here (use ncu / nvidia-smi dmon);
the figure that matters is the per-layer time. The spare-DRAM reasoning: the prefetch fills while the small kernels run; ``--small 0`` shows what happens
when there is no idle window (the prefetch then competes with the GEMV's own reads).

Footprint: layers x (expert + W) = 2 x 48 x (80 + 84) MiB would not fit a small card -- the buffers are SHARED between layers by default (``--share``: one W, one
expert buffer, which keeps W's lines hot across layers and flatters budget 0: pass ``--no-share`` with ``--layers 6`` for the cold, per-layer-weights case).

  CUDA_VISIBLE_DEVICES=<nvml> python devtools/formhp_l2pf_bench.py [--budgets 0,16,32,48,64] [--json out.json]

Run only inside a gpuq window; < 2 GiB.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys

import torch


def _time(fn, reps):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) * 1000.0)
    return statistics.median(ts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budgets", default="0,16,32,48,64")
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--w-mib", type=float, default=84.0)
    ap.add_argument("--k", type=int, default=2560)
    ap.add_argument("--rows", type=int, default=9)
    ap.add_argument("--expert-mib", type=float, default=78.0)
    ap.add_argument("--small", type=int, default=6)
    ap.add_argument("--ctas", type=int, default=8)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--no-share", action="store_true")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    from flliper.jit_kernel import l2_prefetch as k

    dev = torch.device("cuda", 0)
    props = torch.cuda.get_device_properties(dev)
    print(f"# {props.name} sm_{props.major}{props.minor} L2 {getattr(props, 'L2_cache_size', 0) / 2**20:.0f} MiB torch {torch.__version__}", flush=True)
    k.load()
    n = int(a.w_mib * 2**20 / 2 / a.k) // 64 * 64
    nlay = a.layers
    nw = nlay if a.no_share else 1
    ws = [torch.randn(n, a.k, device=dev, dtype=torch.bfloat16) * 0.02 for _ in range(nw)]
    ex = [torch.randn(int(a.expert_mib * 2**20 / 2), device=dev, dtype=torch.bfloat16) for _ in range(nw)]
    x = torch.randn(a.rows, a.k, device=dev, dtype=torch.bfloat16)
    tiny = torch.randn(1024, device=dev, dtype=torch.float32)
    side = torch.cuda.Stream()
    rows = []
    base = None
    for mib in [int(t) for t in a.budgets.split(",")]:
        ranges = []
        for w in ws:
            r = torch.zeros((8, 2), dtype=torch.int64)
            r[0, 0], r[0, 1] = int(w.data_ptr()), min(mib << 20, w.numel() * 2) // 16 * 16
            ranges.append(r.to(dev))

        def one_round():
            y = x
            for l in range(nlay):
                i = 0 if not a.no_share else l
                e = ex[i].sum()                        # streaming read of the "experts" (reduction: DRAM-bound)
                t = tiny + e.float() * 0.0
                for _ in range(a.small):
                    t = t * 1.0001 + 0.5               # latency-bound small kernels
                y = (y + t[:1].to(y.dtype)) @ ws[i].t()
                y = y[:, : a.k] if y.shape[1] >= a.k else torch.nn.functional.pad(y, (0, a.k - y.shape[1]))
                if mib > 0 and l + 1 < nlay:
                    j = 0 if not a.no_share else l + 1
                    side.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(side):
                        k.prefetch(ranges[j], 1, a.ctas)
            if mib > 0:
                torch.cuda.current_stream().wait_stream(side)
            return y

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                one_round()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            one_round()
        us = _time(g.replay, a.reps) / nlay
        if base is None:
            base = us
        row = dict(budget_mib=mib, us_per_layer=round(us, 2), saving_us_per_layer=round(base - us, 2), saving_pct=round(100 * (base - us) / base, 2))
        rows.append(row)
        print(json.dumps(row), flush=True)
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)
    print(f"# x48 layers: budget {rows[-1]['budget_mib']} MiB saves {rows[-1]['saving_us_per_layer'] * 48 / 1000:.2f} ms a round", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
