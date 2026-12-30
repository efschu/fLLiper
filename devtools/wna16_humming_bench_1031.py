#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""desk/formhp-w6gemm-1031: the 6-bit dense GEMM, kernel alone, on ONE card: Humming (vllm-project/humming, after the lossless repack of
the checkpoint codes) against the native N-bit kernels of the line (jit_kernel/csrc/gemm/wna16_nbit.cuh, today's route) and against the old
6->8-bit widening + 8-bit Marlin, at the merged int6 shapes of the Minachist checkpoint and the rows the rig runs.

Per shape and M, in CUDA-graph replay (10 back-to-back calls, per call: the decode graph's launch floor amortised; eager events for the prefill
rows) it reports microseconds, achieved weight-read bandwidth (checkpoint bytes / time) and its fraction of the card's measured peak
(``--peak-gbs``, 5090: 1662), and the correctness of every route against the exact fp64 dequant of the checkpoint codes
(relative to |x||W|^T). The weights are random codes / scales of the real shapes (speed does not depend on the values; exactness is graded here
on the same tensors).

Rows (``--ms``): 1 (bs1 draft-free), 9 (bs1 + 8 draft tokens), 16, 24, 32, 48, 54 (bs6 x 9 verify rows), 64 (last tensor-core decode row of the
native route), 128, 2048 and 4096 (prefill chunks). Shapes (``--shapes``, N x K): the five merged int6 shapes -- GDN qkvz 16384x2560, attention
qkv 13312x2560, out / o projection 2560x6144, shared gate_up 1280x2560, shared down 2560x640.

NO GPU is booked by this file: run it inside a gpuq window, one card, footprint < 1.5 GiB:

  CUDA_VISIBLE_DEVICES=<nvml> python devtools/wna16_humming_bench_1031.py [--json out.json] [--reps 20] [--peak-gbs 1662] [--marlin]

The first call per (shape, M range) compiles Humming's cubins (NVRTC, parallel; cached under HUMMING_CACHE_DIR): the first run is slow, set
HUMMING_CACHE_DIR to a persistent directory. The script prints the Humming version and the toolchain it found.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

import torch

SHAPES = [(16384, 2560), (13312, 2560), (2560, 6144), (1280, 2560), (2560, 640)]
MS = (1, 9, 16, 24, 32, 48, 54, 64, 128, 2048, 4096)
GROUP = 64
BITS = 6
#: modules of each merged shape in the Minachist model (192 in all: 36 GDN qkvz, 12 attention qkv, 36 + 12 out / o, 48 + 48 shared gate_up / down)
ROUND_COUNTS = {(16384, 2560): 36, (13312, 2560): 12, (2560, 6144): 48, (1280, 2560): 48, (2560, 640): 48}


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


def _graph(fn, reps, inner=10):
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


def _scheme_layer(wp, sc, n, k, dev, native: bool):
    """A real CompressedTensorsWNA16 layer through the real scheme; Humming OFF (the bench builds the Humming state itself, without the gate)."""
    os.environ["FLLIPER_WNA16_HUMMING"] = "0"
    os.environ["FLLIPER_WNA16_NBIT_NATIVE"] = "1" if native else "0"
    from flliper.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16 import CompressedTensorsWNA16

    s = CompressedTensorsWNA16(strategy="group", num_bits=BITS, group_size=GROUP, symmetric=True)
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
    ap.add_argument("--json", default="")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--peak-gbs", type=float, default=1662.0, help="the card's measured peak read bandwidth (5090: 1662 GB/s)")
    ap.add_argument("--ms", default=",".join(map(str, MS)))
    ap.add_argument("--shapes", default=",".join(f"{n}x{k}" for n, k in SHAPES))
    ap.add_argument("--marlin", action="store_true", help="also time the old 6->8-bit widening + 8-bit Marlin (1.0 B per weight)")
    a = ap.parse_args()
    from flliper.srt.layers.quantization import wna16_nbit_triton as nb
    from flliper.srt.layers.quantization.compressed_tensors.schemes import wna16_humming as hum

    ok, why = hum.probe()
    props = torch.cuda.get_device_properties(0)
    print(f"# {props.name} sm_{props.major}{props.minor} SMs={props.multi_processor_count} torch {torch.__version__} | humming: {why}", flush=True)
    if not ok:
        print("# Humming is not usable here; nothing to measure", flush=True)
        return 2
    dev = torch.device("cuda", 0)
    shapes = [tuple(int(v) for v in t.split("x")) for t in a.shapes.split(",")]
    rows = []
    for n, k in shapes:
        torch.manual_seed(0)
        wp = nb.pack_codes_ref(torch.randint(0, 64, (n, k), dtype=torch.int32), BITS, nb.LAYOUT_DENSE)
        sc = (torch.rand(n, k // GROUP) * 0.02 + 0.001).to(torch.float16)
        sn, ln = _scheme_layer(wp, sc, n, k, dev, True)
        so = lo = None
        if a.marlin:
            so, lo = _scheme_layer(wp, sc, n, k, dev, False)
        st = hum._build(sn, ln, torch.bfloat16, lambda t: t)
        bytes_ckpt = ln.weight_packed.numel() * 4 + ln.weight_scale.numel() * 2
        wref = nb.dequant_ref(ln.weight_packed.data, ln.weight_scale.data, bits=BITS, k=k, group=GROUP, layout=nb.LAYOUT_DENSE,
                              dtype=torch.float64)
        for m in [int(t) for t in a.ms.split(",")]:
            x = (torch.randn(m, k, device=dev) * 0.3).to(torch.bfloat16)
            from flliper.srt.layers.quantization.compressed_tensors.schemes.wna16_nbit_native import apply_native

            def _try(f):
                try:
                    return f()
                except Exception as exc:  # noqa: BLE001 -- reported in the row, the bench goes on
                    errs.append(f"{type(exc).__name__}: {str(exc)[:300]}")
                    return None

            errs = []
            xd = x.double()
            yr = xd @ wref.t()
            den = xd.abs() @ wref.abs().t() + 1e-12
            yn = _try(lambda: apply_native(sn, ln, x, None))
            yh = _try(lambda: st.run(x))
            ym = _try(lambda: so.apply_weights(lo, x, None)) if so is not None else None
            rel = lambda y: None if y is None else float(((y.double() - yr).abs() / den).max())  # noqa: E731
            graphed = m <= 64
            t = {}
            for key, fn in (("native", lambda: apply_native(sn, ln, x, None)), ("humming", lambda: st.run(x)),
                            ("marlin8", (lambda: so.apply_weights(lo, x, None)) if so is not None else None)):
                if fn is None:
                    continue
                t[key] = _try(lambda: _graph(fn, a.reps) if graphed else _time(fn, max(5, a.reps // 4)))

            def gbs(us):
                return None if not us else round(bytes_ckpt / (us * 1e-6) / 1e9, 1)

            row = dict(n=n, k=k, m=m, mib=round(bytes_ckpt / 2**20, 2), graph=graphed,
                       us_native=None if t.get("native") is None else round(t["native"], 2),
                       us_humming=None if t.get("humming") is None else round(t["humming"], 2),
                       us_marlin8=None if t.get("marlin8") is None else round(t["marlin8"], 2),
                       gbs_native=gbs(t.get("native")), gbs_humming=gbs(t.get("humming")),
                       peak_frac_native=None if not t.get("native") else round(gbs(t["native"]) / a.peak_gbs, 3),
                       peak_frac_humming=None if not t.get("humming") else round(gbs(t["humming"]) / a.peak_gbs, 3),
                       ratio_humming_over_native=None if not (t.get("native") and t.get("humming")) else round(t["humming"] / t["native"], 3),
                       rel_err_native=rel(yn), rel_err_humming=rel(yh), rel_err_marlin8=rel(ym), errors=errs)
            rows.append(row)
            print(json.dumps(row), flush=True)
        del wref, st, ln, lo
        torch.cuda.empty_cache()
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)
    dec = [r for r in rows if r["graph"] and r["ratio_humming_over_native"]]
    if dec:
        gm = 1.0
        for r in dec:
            gm *= r["ratio_humming_over_native"]
        gm **= 1.0 / len(dec)
        print(f"# decode rows (M <= 64): geometric mean humming/native time = {gm:.3f} over {len(dec)} cells", flush=True)
    for m in (1, 9, 54):
        cells = [r for r in rows if r["m"] == m and (r["n"], r["k"]) in ROUND_COUNTS]
        if len({(r["n"], r["k"]) for r in cells}) != len(ROUND_COUNTS):
            continue
        for key in ("native", "humming", "marlin8"):
            us = [r[f"us_{key}"] for r in cells]
            if any(u is None for u in us):
                continue
            tot = sum(ROUND_COUNTS[(r["n"], r["k"])] * r[f"us_{key}"] for r in cells) / 1000.0
            print(f"# int6 dense set per verify round at M={m}: {key} {tot:.2f} ms (sum over {sum(ROUND_COUNTS.values())} modules, graph us)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
