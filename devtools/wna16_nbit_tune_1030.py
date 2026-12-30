#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""desk/wna16-nbit-native-1030: tile/stage/split-K sweep of the native N-bit kernels on ONE card, against the 6->8-bit
widening + Marlin, over the int6 g64 dense shapes of the Minachist checkpoint and the decode M range; writes the
measured choice per (card, N, K, M) into the dispatch table (python/flliper/jit_kernel/wna16_nbit_table.json, merged
per sm tag) and prints, per shape and M, native-best vs Marlin.

  CUDA_VISIBLE_DEVICES=<one card> python devtools/wna16_nbit_tune_1030.py [--table PATH] [--ms 1,2,4,8,...] [--quick]

Timing: CUDA-graph replay of 10 back-to-back calls, per call (the decode graph's launch floor amortised). Random codes
and scales of the real shapes (the kernels' speed does not depend on the values; exactness is the CUDA test's job).
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import statistics
import sys

import torch

SHAPES = [(10240, 2560), (6144, 2560), (2560, 6144), (12288, 2560), (640, 2560), (2560, 640), (512, 2560)]
MS = (1, 2, 4, 8, 16, 24, 32, 40, 48, 64)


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


def _graph(fn, reps=20, inner=10):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(inner):
            fn()
    return _time(g.replay, reps) / inner


def _marlin(wp, sc, n, k, dev):
    os.environ["FLLIPER_WNA16_NBIT_NATIVE"] = "0"
    from flliper.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16 import CompressedTensorsWNA16

    s = CompressedTensorsWNA16(strategy="group", num_bits=6, group_size=64, symmetric=True)
    layer = torch.nn.Module()
    with torch.device(dev):
        s.create_weights(layer, output_size=n, input_size=k, output_partition_sizes=[n], input_size_per_partition=k,
                         params_dtype=torch.bfloat16, weight_loader=None)
    layer.weight_packed.load_column_parallel_weight(wp, tp_rank=0)
    layer.weight_scale.load_column_parallel_weight(sc, tp_rank=0)
    s.process_weights_after_loading(layer)
    os.environ["FLLIPER_WNA16_NBIT_NATIVE"] = "1"
    return s, layer


def main() -> int:
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--table", default=os.path.join(here, "..", "python", "flliper", "jit_kernel", "wna16_nbit_table.json"))
    ap.add_argument("--ms", default=",".join(map(str, MS)))
    ap.add_argument("--quick", action="store_true", help="fewer configs (stages 3/4, slices 1/2/4)")
    a = ap.parse_args()
    from flliper.jit_kernel import wna16_nbit as cu
    from flliper.srt.layers.quantization import wna16_nbit_triton as nb

    dev = torch.device("cuda", 0)
    props = torch.cuda.get_device_properties(dev)
    tag = f"sm{props.major}{props.minor}"
    print(f"# {props.name} {tag} SMs={props.multi_processor_count}", flush=True)
    tiles = (1, 2, 3, 5, 7)
    stages = (3, 4) if a.quick else (2, 3, 4)
    slices = (1, 2, 4) if a.quick else (1, 2, 3, 4, 6, 8)
    table = {}
    summary = []
    for n, k in SHAPES:
        torch.manual_seed(0)
        wp = nb.pack_codes_ref(torch.randint(0, 64, (n, k), dtype=torch.int32), 6, nb.LAYOUT_DENSE).to(dev)
        sc = (torch.rand(n, k // 64) * 0.02 + 0.001).to(torch.float16).to(dev)
        so, lo = _marlin(wp, sc, n, k, dev)
        sem = torch.zeros(n // 64 + 1, dtype=torch.int32, device=dev)
        rows = {}
        for m in [int(t) for t in a.ms.split(",")]:
            x = (torch.randn(m, k, device=dev) * 0.3).to(torch.bfloat16)
            t_old = _graph(lambda: so.apply_weights(lo, x, None))
            cand = []
            if m <= 8:
                cand.append((_graph(lambda: cu.gemv(x, wp, sc, bits=6, group=64)), -1, 0))
            for tile, st, kw in itertools.product(tiles, stages, (1, 2)):
                if kw == 2 and (tile != 2 or m > 32):
                    continue
                cfg = tile | (st << 8) | (kw << 16)
                for sl in slices:
                    if sl > k // 64:
                        continue
                    try:
                        t = _graph(lambda: cu.mma(x, wp, sc, bits=6, group=64, slices=sl, sem=sem, cfg=cfg))
                    except Exception as exc:  # noqa: BLE001 -- a config the card refuses
                        print(f"# skip cfg={cfg:#x} sl={sl}: {type(exc).__name__}: {str(exc)[:120]}", flush=True)
                        continue
                    cand.append((t, cfg, sl))
            best = min(cand)
            rows[str(m)] = [best[1], best[2]]
            line = dict(N=n, K=k, M=m, marlin_us=round(t_old, 2), native_best_us=round(best[0], 2),
                        cfg=best[1], slices=best[2], ratio=round(best[0] / t_old, 3))
            summary.append(line)
            print(json.dumps(line), flush=True)
        table[f"{n},{k}"] = rows
        so = lo = None
        torch.cuda.empty_cache()
    try:
        with open(a.table) as fh:
            full = json.load(fh)
    except (OSError, ValueError):
        full = {}
    full[tag] = table
    with open(a.table, "w") as fh:
        json.dump(full, fh, indent=1, sort_keys=True)
    worse = [r for r in summary if r["ratio"] > 1.0]
    print(f"# table {tag} -> {a.table}; slower than Marlin in {len(worse)}/{len(summary)} (shape, M) cells", flush=True)
    for r in worse:
        print(f"#   N={r['N']} K={r['K']} M={r['M']}: {r['native_best_us']} vs {r['marlin_us']} us", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
