#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""formhp-draftq-1030: GPU pre-check + micro-bench of the four FLLIPER_FORMHP_DRAFT_QUANT linear methods, NO boot.

Run INSIDE a gpuq window (one card, ~2 GiB, < 2 min), before the first boot of a mode:

    python devtools/formhp_draft_quant_bench.py [--modes fp8_w8a8,fp8_w8a16,int8_w8a16,int8_w8a8] [--rows 8,48,512]

Per mode and per REAL DFlash2 linear shape (qkv 6144x2560, o 2560x4096, gate_up 15360x2560, down 2560x7680,
kernel_projection 640x2560, fc 2560x12800) it builds the production method exactly as the seam does (create_weights ->
the quantising loader with a synthetic BF16 weight -> process_weights_after_loading), then for every row count:
  * err   = rel. Frobenius error vs the BF16 F.linear (and vs the CPU emulation of the mode, ``emu`` -- the kernel must
            match its own numerics model to ~bf16 rounding);
  * graph = a CUDA graph of ``apply`` captured and replayed, output BIT-equal to the eager call (the draft decode capture
            needs exactly this; a mode that fails here would fall back to the eager drafter at boot:
            FORMHP-DRAFT-GRAPH FALLBACK EAGER);
  * us    = median CUDA-event time per call, graph replay, BF16 cuBLAS beside it.
The 8-row line is the bs1 draft block (8 tokens), 48 = bs6; 512 = a context-KV materialisation chunk.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys

import torch
import torch.nn.functional as F

SHAPES = {
    "qkv": (6144, 2560), "o": (2560, 4096), "gate_up": (15360, 2560), "down": (2560, 7680),
    "kproj": (640, 2560), "fc": (2560, 12800),
}


class _Layer(torch.nn.Module):
    def __init__(self, n: int, k: int):
        super().__init__()
        self.output_size_per_partition = self.output_size = n
        self.input_size_per_partition = self.input_size = k
        self.prefix = f"bench[{n}x{k}]"


def _copy_loader(param, w, *args, **kwargs):
    param.data.copy_(w.to(param.device).reshape(param.shape))


def build(mode: str, w_bf16: torch.Tensor, device):
    from flliper.srt import formhp_draft_quant as dq

    n, k = w_bf16.shape
    layer = _Layer(n, k)
    method = dq.method_for(mode)
    method.create_weights(layer, k, [n], k, n, torch.bfloat16, weight_loader=_copy_loader)
    layer.to(device)
    layer.weight.weight_loader(layer.weight, w_bf16.cpu())  # the quantising loader (CPU stream, like the checkpoint)
    method.process_weights_after_loading(layer)
    return layer, method


def _time(fn, iters: int) -> float:
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(iters):
        st.record()
        fn()
        en.record()
        en.synchronize()
        ts.append(st.elapsed_time(en) * 1000.0)
    return statistics.median(ts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="fp8_w8a8,fp8_w8a16,int8_w8a16,int8_w8a8")
    ap.add_argument("--rows", default="8,48,512")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    if not torch.cuda.is_available():
        print("no CUDA device: run inside a gpuq window", file=sys.stderr)
        return 2
    from flliper.srt import formhp_draft_quant as dq

    dev = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(0)
    rows = [int(r) for r in a.rows.split(",")]
    out, bad = [], 0
    print(f"card {torch.cuda.get_device_name(dev)} sm_{''.join(map(str, torch.cuda.get_device_capability(dev)))}")
    for name, (n, k) in SHAPES.items():
        w = (torch.randn(n, k) * (1.0 / k**0.5)).to(torch.bfloat16)
        wd = w.to(dev)
        for mode in a.modes.split(","):
            mode = dq.parse_mode(mode)
            try:
                layer, method = build(mode, w, dev)
            except Exception as exc:  # noqa: BLE001 -- a report line per failing mode
                bad += 1
                print(f"{name:8s} {mode:11s} BUILD FAILED {type(exc).__name__}: {exc}")
                continue
            w_emu = dq.emulate_weight(w.float(), mode).to(dev)
            for m in rows:
                x = torch.randn(m, k, device=dev, dtype=torch.bfloat16)
                ref = F.linear(x, wd)
                emu = F.linear(dq.fake_quant_act(x, mode), w_emu)
                y = method.apply(layer, x)
                err = float((y.float() - ref.float()).norm() / ref.float().norm())
                err_emu = float((y.float() - emu.float()).norm() / emu.float().norm())
                g = torch.cuda.CUDAGraph()
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                graph_ok = False
                us = float("nan")
                try:
                    with torch.cuda.stream(s):
                        method.apply(layer, x)  # warmup on the capture stream
                    torch.cuda.current_stream().wait_stream(s)
                    with torch.cuda.graph(g):
                        yg = method.apply(layer, x)
                    g.replay()
                    torch.cuda.synchronize()
                    graph_ok = bool(torch.equal(yg, y))
                    us = _time(g.replay, a.iters)
                except Exception as exc:  # noqa: BLE001
                    print(f"{name:8s} {mode:11s} rows={m} GRAPH FAILED {type(exc).__name__}: {exc}")
                gb = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gb):
                    F.linear(x, wd)
                us_bf16 = _time(gb.replay, a.iters)
                bad += int(not graph_ok) + int(err_emu > 0.02)
                row = {"shape": name, "n": n, "k": k, "mode": mode, "rows": m, "err": err, "err_emu": err_emu,
                       "graph_bitequal": graph_ok, "us": us, "us_bf16": us_bf16}
                out.append(row)
                print(f"{name:8s} {mode:11s} rows={m:4d} err={err:.2e} emu={err_emu:.1e} graph={'ok' if graph_ok else 'FAIL'} "
                      f"us={us:8.1f} bf16_us={us_bf16:8.1f} x{us_bf16 / us if us == us and us > 0 else float('nan'):.2f}")
            del layer, method
            torch.cuda.empty_cache()
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(out, fh, indent=1)
    # per mode: the sum over the 5 decoder-layer linears x 5 layers + fc at each row count = the drafter's GEMM time
    for mode in a.modes.split(","):
        for m in rows:
            sel = [r for r in out if r["mode"] == mode and r["rows"] == m]
            if len(sel) == len(SHAPES):
                per = {r["shape"]: r for r in sel}
                q = 5 * (per["qkv"]["us"] + per["o"]["us"] + per["gate_up"]["us"] + per["down"]["us"]
                         + 2 * per["kproj"]["us"]) + per["fc"]["us"]
                b = 5 * (per["qkv"]["us_bf16"] + per["o"]["us_bf16"] + per["gate_up"]["us_bf16"] + per["down"]["us_bf16"]
                         + 2 * per["kproj"]["us_bf16"]) + per["fc"]["us_bf16"]
                print(f"DRAFT-GEMM-SUM mode={mode} rows={m} us={q:.1f} bf16_us={b:.1f} x{b / q if q > 0 else 0:.2f}")
    print(f"DRAFT-QUANT-BENCH {'OK' if bad == 0 else f'{bad} PROBLEM(S)'}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
