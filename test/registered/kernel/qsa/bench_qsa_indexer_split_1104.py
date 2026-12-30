# SPDX-License-Identifier: Apache-2.0
"""formhp-idxsplit-1104 (H2) micro-bench: old full-width grid vs the split grid of the decode QSA indexer MQA, plus the -inf fill (H4).

Review d2a-review-1104 FIX 4: run in the SAME gpuq window as test_qsa_indexer_d2a_gpu_1104.py, before READY of the next boot. Not a pytest
file (no ``test_`` prefix). One line per case, CUDA events around a captured CUDA graph of N launches (the production path replays
graphs; graph replay removes the Python launch cost from the number):

    CUDA_VISIBLE_DEVICES=<card> PYTHONPATH=python python test/registered/kernel/qsa/bench_qsa_indexer_split_1104.py [--reps 50]

Geometry = the NF decode verify graph: 8 index heads x head_dim 128 (bf16), compressed page size 16, page table 16384 pages wide (the 1M
ceiling = 262144 compressed keys), rows = 8 x bs (verify width 8). Cases bs1 / bs6 x live length 1024 (KURZ, 4k tokens) / 65536
(256k tokens) / 262143 (1M) compressed keys.

Per case: us per launch of old grid (FLLIPER_QSA_INDEXER_SPLIT=off), split grid (auto), the grouped kernel (H3, formhp-idxgroup-1105:
8 verify rows per request in one CTA row; its target is the floor_req column), the -inf fill alone (H4's saving), and the
physics floor = the K bytes the kernel must read at least once per request (len x 256 B x bs) and at most once per row
(len x 256 B x rows) at the card's peak bandwidth (``--bw`` GB/s, default 1790 for the 5090; 760 for a 3080). FEATURE line:

    D2A-BENCH bs=<b> rows=<r> len=<n> old_us=<> split_us=<> split=<s> grouped_us=<> fill_us=<> floor_req_us=<> floor_row_us=<> gain_us=<>
    per_round_ms(12_layers)=<>
"""

from __future__ import annotations

import argparse
import os

import torch


def _case(rows, live, ps=16, max_pages=16384, heads=8, dim=128, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    pool_pages = max_pages + 7
    q = torch.randn(rows, heads, dim, generator=g).to("cuda", torch.bfloat16)
    cache = torch.randn(pool_pages, ps, 1, dim, generator=g).to("cuda", torch.bfloat16)
    table = torch.randperm(pool_pages, generator=g)[:max_pages].to(torch.int32).repeat(rows, 1).to("cuda")
    lens = torch.full((rows,), live, dtype=torch.int32, device="cuda")
    return q, cache, table, lens, max_pages * ps


def _graph_time_us(fn, reps):
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(reps):
            fn()
    graph.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    best = float("inf")
    for _ in range(5):
        a.record()
        graph.replay()
        b.record()
        torch.cuda.synchronize()
        best = min(best, a.elapsed_time(b) * 1000.0 / reps)
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--bw", type=float, default=1790.0, help="peak DRAM GB/s of the card (5090 1790, 3080 760)")
    ap.add_argument("--layers", type=int, default=12)
    args = ap.parse_args()
    from flliper.srt.layers.attention.qsa import mqa

    assert torch.cuda.is_available() and mqa.HAS_TILELANG, "needs CUDA + TileLang"
    print(f"D2A-BENCH device={torch.cuda.get_device_name()} sms={torch.cuda.get_device_properties(0).multi_processor_count} "
          f"bw={args.bw:.0f}GB/s reps={args.reps}", flush=True)
    for bs in (1, 6):
        rows = 8 * bs
        for live in (1024, 65536, 262143):
            q, cache, table, lens, mml = _case(rows, live)
            os.environ["FLLIPER_QSA_INDEXER_SPLIT"] = "off"
            old_us = _graph_time_us(lambda: mqa.tilelang_qsa_mqa_decode(q, cache, table, lens, mml, fill_tail=False), args.reps)
            os.environ["FLLIPER_QSA_INDEXER_SPLIT"] = "auto"
            split, _ctas = mqa.decode_grid(rows, table.shape[1], 16, q.device)
            new_us = _graph_time_us(lambda: mqa.tilelang_qsa_mqa_decode(q, cache, table, lens, mml, fill_tail=False), args.reps)
            # formhp-idxgroup-1105 (H3): the 8 verify rows of a request in one CTA row (K read once per request)
            qo = mqa.uniform_qo_indptr(bs, 8, q.device)
            grp_us = _graph_time_us(lambda: mqa.tilelang_qsa_mqa_decode(q, cache, table, lens, mml, fill_tail=False, qo_indptr=qo,
                                                                         max_q_len=8), args.reps)
            buf = torch.empty((rows, mml), dtype=torch.float32, device="cuda")
            fill_us = _graph_time_us(lambda: buf.fill_(-float("inf")), args.reps)
            k_req = live * 128 * 2 * bs
            k_row = live * 128 * 2 * rows
            floor_req = k_req / (args.bw * 1e3)
            floor_row = k_row / (args.bw * 1e3)
            print(f"D2A-BENCH bs={bs} rows={rows} len={live} old_us={old_us:.1f} split_us={new_us:.1f} split={split} "
                  f"grouped_us={grp_us:.1f} fill_us={fill_us:.1f} floor_req_us={floor_req:.1f} floor_row_us={floor_row:.1f} gain_us={old_us - new_us:.1f} "
                  f"per_round_ms({args.layers}_layers)={(old_us - new_us + fill_us) * args.layers / 1000.0:.3f}", flush=True)
            del q, cache, table, lens, buf
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
