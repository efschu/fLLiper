# SPDX-License-Identifier: MIT AND Apache-2.0
"""formhp-kvstream-1102: the GPU parity script for the KV streaming kernels -- run it ONCE on the 5090 inside a gpuq window (never while a boot runs):

    CUDA_VISIBLE_DEVICES=<the 5090> python test/manual/formhp_kvstream_gpu_parity.py [--rows 262144] [--slots 24720] [--n-q 48] [--cap 2051]

What it checks on metal (the CPU tests prove the algorithm over the host simulation; this proves PTX ordering, the UVA copy and the graph capture):
 1. the boot selftest (LayerStream.selftest) on the real device library (nvcc builds it at first use, sm_120);
 2. N random indexer-shaped selections (n_q x cap rows, zipf-skewed, -1 tail): after every call every translated row's arena bytes == the host copy, the map
    inverts the slot table, no overflow;
 3. BIT-IDENTICAL attention: the real rows kernel over a fully resident fp8 pool and over the streamed arena with the translated rows;
 4. the CUDA graph: resolve + attend captured once, replayed with new selections written into the captured input buffer: outputs equal the eager ones;
 5. numbers: resolve+copy ms per call cold (every block a miss) and warm (hit rate ~87 %), the UVA copy GB/s, max_need.
It prints PASS / FAIL per check and exits non-zero on any FAIL. The numbers go into the report; nothing here changes a setting."""
from __future__ import annotations

import argparse
import sys
import time

import torch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=262144)
    ap.add_argument("--slots", type=int, default=24720)
    ap.add_argument("--n-q", type=int, default=48)
    ap.add_argument("--cap", type=int, default=2051)
    ap.add_argument("--calls", type=int, default=40)
    a = ap.parse_args()
    assert torch.cuda.is_available(), "needs the GPU window"
    from flliper.srt import formhp_kvstream as ks
    from flliper.srt.layers.attention.qsa import sparse_attn as sa

    H, D = 2, 256
    rb = H * D
    dev = torch.device("cuda")
    fails = []

    def check(name, ok, extra=""):
        print(("PASS " if ok else "FAIL ") + name + (" " + extra if extra else ""))
        if not ok:
            fails.append(name)

    hk, dk = ks.alloc_pinned((a.rows, rb))
    hv, dv = ks.alloc_pinned((a.rows, rb))
    g = torch.Generator().manual_seed(1)
    kf = (torch.randn(a.rows, H, D, generator=g) * 1.5).to(torch.float8_e4m3fn)
    vf = (torch.randn(a.rows, H, D, generator=g) * 1.5).to(torch.float8_e4m3fn)
    hk.copy_(kf.view(torch.uint8).reshape(a.rows, rb))
    hv.copy_(vf.view(torch.uint8).reshape(a.rows, rb))
    ak = torch.zeros(a.slots * 4, rb, dtype=torch.uint8, device=dev)
    av = torch.zeros(a.slots * 4, rb, dtype=torch.uint8, device=dev)
    layer = ks.LayerStream(hk, hv, ak, av, a.slots, host_dev_k=dk, host_dev_v=dv, layer=0)
    k_res, v_res = kf.to(dev), vf.to(dev)  # the fully resident reference pool

    # 1. selftest on a scratch copy of the pool state (it zeroes the rows it uses: take the data back afterwards)
    saved_k, saved_v = hk.clone(), hv.clone()
    try:
        layer.selftest()
        check("selftest", True)
    except RuntimeError as exc:
        check("selftest", False, str(exc))
    hk.copy_(saved_k)
    hv.copy_(saved_v)
    layer.reset(force=True)  # the script is the only user of the layer: the boot-style reset

    nblocks = a.rows // 4

    def make_sel(seed):
        gg = torch.Generator().manual_seed(seed)
        sel = torch.full((a.n_q, a.cap), -1, dtype=torch.int32)
        hot = (torch.rand(a.n_q, a.cap // 4, generator=gg).pow(3.0) * (nblocks - 1)).long()
        for q in range(a.n_q):
            blocks = torch.unique(hot[q])
            cells = (blocks.unsqueeze(1) * 4 + torch.arange(4)).reshape(-1)[: a.cap]
            sel[q, : cells.numel()] = cells.to(torch.int32)
        return sel

    # 2. exactness of every call
    exact = True
    for it in range(a.calls):
        sel = make_sel(100 + it).to(dev)
        out = layer.resolve(sel)
        torch.cuda.synchronize()
        valid = sel >= 0
        r, o = sel[valid].long(), out[valid].long()
        if bool((o < 0).any()) or not torch.equal(ak[o], k_res.view(torch.uint8).reshape(a.rows, rb)[r]) or not torch.equal(
                av[o], v_res.view(torch.uint8).reshape(a.rows, rb)[r]):
            exact = False
            break
    c = layer.counters()
    check("resolve exact + map consistent + no overflow", exact and layer.consistent() and c["overflow"] == 0, str(c))

    # 3. bit-identical attention through the real rows kernel
    q = torch.randn(a.n_q, 24, D, device=dev).to(torch.bfloat16)
    sel = make_sel(7).to(dev)
    ref, lse_r = sa.sparse_attn_rows_triton(q, k_res, v_res, sel, 0.0625)
    out_rows = layer.resolve(sel)
    got, lse_g = sa.sparse_attn_rows_triton(q, ak.view(torch.float8_e4m3fn).reshape(-1, H, D), av.view(torch.float8_e4m3fn).reshape(-1, H, D), out_rows, 0.0625)
    check("attention bit-identical (rows kernel, streamed vs resident)", torch.equal(ref, got) and torch.equal(lse_r, lse_g))

    # 4. CUDA graph: resolve + attend captured, replayed with new selections
    static_sel = make_sel(8).to(dev)
    static_out = torch.empty_like(static_sel)
    kA, vA = ak.view(torch.float8_e4m3fn).reshape(-1, H, D), av.view(torch.float8_e4m3fn).reshape(-1, H, D)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):  # warm-up (compiles the Triton build)
        layer.resolve(static_sel, static_out)
        sa.sparse_attn_rows_triton(q, kA, vA, static_out, 0.0625)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        layer.resolve(static_sel, static_out)
        g_out, g_lse = sa.sparse_attn_rows_triton(q, kA, vA, static_out, 0.0625)
    same = True
    for seed in (21, 22, 23):
        new = make_sel(seed).to(dev)
        static_sel.copy_(new)
        graph.replay()
        torch.cuda.synchronize()
        eager, _ = sa.sparse_attn_rows_triton(q, k_res, v_res, new, 0.0625)
        same = same and torch.equal(g_out, eager)
    check("graph replay (resolve + attend) equals the resident eager attention", same, str(layer.counters()))

    # 5. numbers
    def timed(sel_dev, n):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            layer.resolve(sel_dev)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / n * 1e3

    layer.reset(force=True)  # the script is the only user of the layer: the boot-style reset
    cold_sel = make_sel(31).to(dev)
    cold_ms = timed(cold_sel, 1)
    miss_blocks = layer.counters()["misses"]
    warm_ms = timed(cold_sel, 20)
    bytes_per_call = miss_blocks * 4 * rb * 2
    print(f"NUMBERS cold resolve+copy {cold_ms:.3f} ms for {miss_blocks} blocks = {bytes_per_call / 2**20:.1f} MiB "
          f"({bytes_per_call / max(cold_ms, 1e-9) / 1e6:.1f} GB/s over the uplink); warm (all hits) {warm_ms:.3f} ms; max_need {layer.counters()['max_need']} of {a.slots}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
