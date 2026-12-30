#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""desk/wna16-nbit-native-1030: native N-bit (checkpoint packing) vs the 6->8-bit widening + 8-bit Marlin, on one card.

Real tensors of the Minachist Qwen3.8-Flash-Next INT4/INT6 checkpoint (6-bit g64 dense projections, fp16 scales), both paths built
through the REAL scheme (CompressedTensorsWNA16 with FLLIPER_WNA16_NBIT_NATIVE=1 / =0). Per shape and M:
  * exactness: native dequant kernel == exact (code - 32) * scale (torch.equal), output rel. error of both paths vs fp64;
  * time: median of CUDA-event timed launches, decode M additionally as CUDA-graph replay (what the server runs).
One card, small footprint (< 1 GiB). Run only inside a gpuq window.

  CUDA_VISIBLE_DEVICES=<nvml> python devtools/wna16_nbit_bench_1030.py [--ckpt DIR] [--reps 50] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

import torch

DEFAULT_CKPT = "/models/Qwen3.8-Flash-Next-INT4-Mixed-AutoRound-Minachist-abl-wxp"
LAYERS = [
    "model.language_model.layers.0.linear_attn.in_proj_qkv",
    "model.language_model.layers.0.linear_attn.in_proj_z",
    "model.language_model.layers.0.linear_attn.out_proj",
    "model.language_model.layers.3.self_attn.q_proj",
    "model.language_model.layers.3.self_attn.o_proj",
    "model.language_model.layers.0.mlp.shared_expert.gate_proj",
    "model.language_model.layers.0.mlp.shared_expert.down_proj",
    "model.language_model.layers.3.self_attn.k_proj",
]
MS = (1, 8, 16, 24, 32, 40, 48, 4096, 16384)


def _load(ckpt: str, name: str):
    from safetensors import safe_open

    idx = json.load(open(os.path.join(ckpt, "model.safetensors.index.json")))["weight_map"]
    with safe_open(os.path.join(ckpt, idx[name + ".weight_packed"]), "pt") as h:
        return (h.get_tensor(name + ".weight_packed"), h.get_tensor(name + ".weight_scale"),
                [int(v) for v in h.get_tensor(name + ".weight_shape").tolist()])


def _build(native: bool, wp, ws, n, k, dev):
    os.environ["FLLIPER_WNA16_NBIT_NATIVE"] = "1" if native else "0"
    from flliper.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16 import CompressedTensorsWNA16

    s = CompressedTensorsWNA16(strategy="group", num_bits=6, group_size=64, symmetric=True)
    layer = torch.nn.Module()
    with torch.device(dev):
        s.create_weights(layer, output_size=n, input_size=k, output_partition_sizes=[n], input_size_per_partition=k,
                         params_dtype=torch.bfloat16, weight_loader=None)
    layer.weight_packed.load_column_parallel_weight(wp.to(dev), tp_rank=0)
    layer.weight_scale.load_column_parallel_weight(ws.to(dev), tp_rank=0)
    s.process_weights_after_loading(layer)
    return s, layer


def _time(fn, reps: int) -> float:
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


def _time_graph(fn, reps: int, inner: int = 10) -> float:
    """CUDA-graph replay of ``inner`` back-to-back calls, per call (the host launch floor amortised, as in a decode
    graph with hundreds of nodes)."""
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--json", default="")
    ap.add_argument("--layers", type=int, default=len(LAYERS))
    ap.add_argument("--ms", default=",".join(str(m) for m in MS))
    a = ap.parse_args()
    from flliper.srt.layers.quantization import wna16_nbit_triton as nb

    dev = torch.device("cuda", 0)
    props = torch.cuda.get_device_properties(dev)
    print(f"# {props.name} sm_{props.major}{props.minor} SMs={props.multi_processor_count} torch {torch.__version__}")
    rows = []
    for name in LAYERS[: a.layers]:
        wp, ws, (n, k) = _load(a.ckpt, name)
        lay = nb.detect_layout(wp.shape[1], k, 6)
        sn, ln = _build(True, wp, ws, n, k, dev)
        so, lo = _build(False, wp, ws, n, k, dev)
        ref = nb.dequant_ref(wp.to(dev), ws.to(dev), bits=6, k=k, group=64, layout=lay, dtype=torch.float32)
        got = nb.wna16_nbit_dequant(ln.weight_packed, ln.weight_scale, bits=6, k=k, group=64, layout=lay)
        exact = bool(torch.equal(got, ref))
        try:
            from flliper.jit_kernel import wna16_nbit as cu

            dq = cu.dequant(ln.weight_packed, ln.weight_scale, bits=6, k=k, group=64, out_dtype=torch.bfloat16)
            exact = exact and bool(torch.equal(dq, ref.to(torch.bfloat16)))  # one RNE rounding of the exact product
        except Exception as exc:  # noqa: BLE001
            print(f"# cuda dequant check failed: {type(exc).__name__}: {str(exc)[:400]}", flush=True)
            exact = False
        packed_kept = bool(torch.equal(ln.weight_packed.cpu(), wp)) and ln.weight_scale.dtype == ws.dtype
        bytes_native = ln.weight_packed.numel() * 4 + ln.weight_scale.numel() * ln.weight_scale.element_size()
        bytes_old = lo.weight_packed.numel() * 4 + lo.weight_scale.numel() * lo.weight_scale.element_size()
        short = name.split("layers.")[1]
        for m in [int(t) for t in a.ms.split(",")]:
            x = (torch.randn(m, k, device=dev) * 0.3).to(torch.bfloat16)
            def _try(f):
                try:
                    return f()
                except Exception as exc:  # noqa: BLE001 -- reported in the row, the bench goes on
                    errs.append(f"{type(exc).__name__}: {str(exc)[:300]}")
                    return None

            errs = []
            yr = x.double() @ ref.double().t()
            den = x.double().abs() @ ref.double().abs().t() + 1e-12
            yn = _try(lambda: sn.apply_weights(ln, x, None))
            yo = _try(lambda: so.apply_weights(lo, x, None))
            rel_n = None if yn is None else float(((yn.double() - yr).abs() / den).max())
            rel_o = None if yo is None else float(((yo.double() - yr).abs() / den).max())
            tn = _try(lambda: _time(lambda: sn.apply_weights(ln, x, None), a.reps))
            to = _try(lambda: _time(lambda: so.apply_weights(lo, x, None), a.reps))
            gn = go = None
            if m <= 64:
                gn = _try(lambda: _time_graph(lambda: sn.apply_weights(ln, x, None), a.reps))
                go = _try(lambda: _time_graph(lambda: so.apply_weights(lo, x, None), a.reps))
            wd = ref.to(torch.bfloat16)
            tb = _time(lambda: x @ wd.t(), a.reps)
            row = dict(layer=short, n=n, k=k, m=m, exact_dequant=exact, packed_kept=packed_kept,
                       mib_native=round(bytes_native / 2**20, 2), mib_widened=round(bytes_old / 2**20, 2),
                       us_native=None if tn is None else round(tn, 2), us_widen8_marlin=None if to is None else round(to, 2),
                       us_bf16_cublas=round(tb, 2),
                       graph_us_native=None if gn is None else round(gn, 2), graph_us_widen8=None if go is None else round(go, 2),
                       rel_err_native=rel_n, rel_err_widen8=rel_o, errors=errs)
            rows.append(row)
            print(json.dumps(row), flush=True)
        del ref, got
        torch.cuda.empty_cache()
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
