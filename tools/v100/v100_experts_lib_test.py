#!/usr/bin/env python3
"""S4a test: python/flliper/srt/layers/moe/formhp_v100_experts.py on a Tesla V100.

  ssh host 'cd /tmp && nice -n 19 nvv /opt/flliper/v100/bin/python -I \
      /srv/rootfs/srv/flliper/wt-fl-v100-1106/tools/v100/v100_experts_lib_test.py --device 1'

Phase A: layers 0/24/47 only, W13 plain vs interleaved: error against the fp32 checkpoint reference (and the bf16 class)
         for decode M1/M6 and prefill 4096, prefill time -> pick the mode.
Phase B: ALL 48 layers with a realistic assignment (~100 experts per layer, unequal sizes, scattered ids) in one arena
         on the card: per-layer load time + checks, memory; partial() vs reference for layers 0/24/47; time per layer and
         call including the packing (decode: one CUDA graph per layer, replayed over all 48 layers; prefill: eager).
"""
import argparse
import importlib.util
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(HERE, "..", "..", "python", "flliper", "srt", "layers", "moe", "formhp_v100_experts.py")
CKPT = "/models/Qwen3.8-Flash-Next-NVFP4-nvidia"
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
H, E, K = 2560, 512, 10


def log(*a):
    print(*a, flush=True)


def load_lib():
    spec = importlib.util.spec_from_file_location("formhp_v100_experts", LIB)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert not any(k.startswith("flliper") for k in sys.modules), "the library pulled in flliper"
    return m


def deq(t, dev, lut):
    w = t["weight"].to(dev)
    n = w.shape[0]
    codes = torch.stack([w & 15, w >> 4], dim=-1).view(n, -1).long()
    return lut[codes] * t["weight_scale"].to(dev).float().repeat_interleave(16, 1) * t["weight_scale_2"].to(dev).float().reshape(())


def ref_partial(raw, x32, ids, w, dev, bf16=False):
    """fp32 reference from the checkpoint bits, streamed per expert (only this card's experts = keys of ``raw``)."""
    lut = torch.tensor(E2M1, dtype=torch.float32, device=dev)
    rnd = (lambda z: z.bfloat16().float()) if bf16 else (lambda z: z)
    T = x32.shape[0]
    out = torch.zeros(T, H, dtype=torch.float32, device=dev)
    xx = rnd(x32)
    flat = ids.reshape(-1)
    tok = torch.arange(T, device=dev).repeat_interleave(K)
    wf = w.reshape(-1).float()
    for e in sorted(set(flat.tolist()) & set(raw)):
        sel = torch.nonzero(flat == e).squeeze(1)
        t = tok[sel]
        r = raw[e]
        w13 = torch.cat([deq(r["gate_proj"], dev, lut), deq(r["up_proj"], dev, lut)], 0)
        w2 = deq(r["down_proj"], dev, lut)
        gu = rnd(xx[t] @ w13.t())
        a = rnd(F.silu(gu[:, :640]) * gu[:, 640:])
        out.index_add_(0, t, rnd(a @ w2.t()) * wf[sel, None])
    return rnd(out)


def decode_ids(T, own, gen, dev, lo=3, hi=5):
    others = torch.tensor(sorted(set(range(E)) - set(own)))
    ownt = torch.tensor(own)
    ids = torch.empty(T, K, dtype=torch.int64)
    for t in range(T):
        h = int(torch.randint(lo, hi + 1, (1,), generator=gen))
        a = ownt[torch.randperm(len(ownt), generator=gen)[:h]]
        b = others[torch.randperm(len(others), generator=gen)[:K - h]]
        ids[t] = torch.cat([a, b])[torch.randperm(K, generator=gen)]
    w = torch.softmax(torch.randn(T, K, generator=gen) * 1.5, 1).float()
    return ids.to(dev), w.to(dev)


def uniform_ids(T, gen, dev):
    ids = torch.topk(torch.randn(T, E, generator=gen), K, dim=1).indices
    w = torch.softmax(torch.randn(T, K, generator=gen) * 1.5, 1).float()
    return ids.to(dev), w.to(dev)


def errs(y, ref):
    n = ref.norm(dim=1)
    ok = n > 0
    rel = ((y.float() - ref).norm(dim=1)[ok] / n[ok])
    return float(rel.max()), float(rel.mean())


def accuracy(lib, raws, layers, gen, dev, tag):
    res = {}
    for L in layers:
        for name, T, kind in (("dec_M1", 1, "d"), ("dec_M6", 6, "d"), ("pf_M4096", 4096, "p")):
            ids, w = decode_ids(T, lib.holds(L), gen, dev) if kind == "d" else uniform_ids(T, gen, dev)
            x32 = torch.randn(T, H, generator=gen).bfloat16().float().to(dev)
            y = lib.partial(L, x32.bfloat16(), ids, w)
            r32 = ref_partial(raws[L], x32, ids, w, dev)
            rbf = ref_partial(raws[L], x32, ids, w, dev, bf16=True)
            e, eb = errs(y, r32), errs(rbf, r32)
            yb = lib.partial_bf16(L, x32.bfloat16(), ids, w)
            res[f"L{L}_{name}"] = dict(max=e[0], mean=e[1], bf16_mean=eb[1], ratio=e[1] / eb[1],
                                       nan=bool(~torch.isfinite(y).all()), bf16_variant_ok=bool(torch.equal(yb, y.bfloat16())))
            log(f"[{tag}] L{L:2d} {name:9s} max={e[0]:.3e} mean={e[1]:.3e} | bf16 class mean={eb[1]:.3e} "
                f"ratio={e[1] / eb[1]:.2f} nan={res[f'L{L}_{name}']['nan']}")
    return res


def time_prefill(lib, layers, gen, dev, T=4096, iters=12):
    out = {}
    for L in layers:
        sets = [uniform_ids(T, gen, dev) + (torch.randn(T, H, generator=gen).bfloat16().to(dev),) for _ in range(3)]
        for ids, w, x in sets:
            lib.partial(L, x, ids, w)
        torch.cuda.synchronize()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for i in range(iters):
            ids, w, x = sets[i % 3]
            lib.partial(L, x, ids, w)
        b.record()
        torch.cuda.synchronize()
        ms = a.elapsed_time(b) / iters
        out[L] = dict(ms=ms, tok_s=T / (ms * 1e-3))
    return out


def time_decode_graphs(lib, layers, gen, dev, T, iters=40):
    """One graph per layer over the shared DecodeWork(T); replay layer after layer (a round), weights differ per layer."""
    wk = lib.work[T]
    h = torch.randn(T, H, generator=gen).bfloat16().to(dev)
    graphs, keep, touched = [], [], 0
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for L in layers:
            ids, w = decode_ids(T, lib.holds(L), gen, dev)
            keep.append((ids, w))
            touched += len(set(ids.reshape(-1).tolist()) & set(lib.holds(L)))
            for _ in range(2):
                lib.decode_into(wk, L, h, ids, w)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    for L, (ids, w) in zip(layers, keep):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            lib.decode_into(wk, L, h, ids, w)
        graphs.append(g)
    for g in graphs:
        g.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(iters):
        for g in graphs:
            g.replay()
    b.record()
    torch.cuda.synchronize()
    us = a.elapsed_time(b) * 1000.0 / (iters * len(graphs))
    # the same 48 layers in ONE graph (no per-layer launch): what the card itself needs per layer
    big = torch.cuda.CUDAGraph()
    with torch.cuda.graph(big):
        for L, (ids, w) in zip(layers, keep):
            lib.decode_into(wk, L, h, ids, w)
    big.replay()
    torch.cuda.synchronize()
    a.record()
    for _ in range(iters):
        big.replay()
    b.record()
    torch.cuda.synchronize()
    us_one = a.elapsed_time(b) * 1000.0 / (iters * len(graphs))
    ex = touched / len(layers)
    gbs = ex * 4 * 691200 / (us * 1e-6) / 1e9
    # graph replay == eager (same buffers, same inputs)
    ids, w = keep[-1]
    graphs[-1].replay()
    torch.cuda.synchronize()
    yg = wk.out.clone()
    ye = lib.decode_into(wk, layers[-1], h, ids, w).clone()
    return dict(us_per_layer=us, us_per_layer_one_graph=us_one, experts_per_layer=ex, GBps=gbs, hbm_pct=100 * gbs / 900, graph_eq_eager=bool(torch.equal(yg, ye)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1106)
    ap.add_argument("--skip-phase-a", action="store_true")
    ap.add_argument("--interleaved", type=int, default=-1, help="-1 = decide in phase A")
    args = ap.parse_args()
    m = load_lib()
    dev = torch.device("cuda", args.device)
    torch.cuda.set_device(dev)
    gen = torch.Generator().manual_seed(args.seed)
    assignment = {}
    for L in range(48):
        n = int(torch.randint(92, 109, (1,), generator=gen))
        assignment[L] = sorted(torch.randperm(E, generator=gen)[:n].tolist())
    log(f"assignment: 48 layers, {sum(map(len, assignment.values()))} experts, per layer "
        f"{min(map(len, assignment.values()))}..{max(map(len, assignment.values()))}")
    test_layers = [0, 24, 47]
    raws = {L: m.load_layer_raw(CKPT, L, assignment[L]) for L in test_layers}
    summary = {}

    inter = args.interleaved
    if not args.skip_phase_a:
        small = {L: assignment[L] for L in test_layers}
        pa = {}
        for il in (False, True):
            lib = m.V100Experts(CKPT, small, dev, interleaved=il, log=lambda s: log("  " + s))
            tag = f"A-{'il' if il else 'plain'}"
            acc = accuracy(lib, raws, test_layers, torch.Generator().manual_seed(7), dev, tag)
            tp = time_prefill(lib, test_layers, gen, dev)
            log(f"[{tag}] prefill 4096: " + ", ".join(f"L{L} {v['ms']:.2f} ms ({v['tok_s']:,.0f} tok/s)" for L, v in tp.items()))
            pa[il] = dict(acc=acc, prefill=tp)
            del lib
            torch.cuda.empty_cache()
        worse = [k for k in pa[True]["acc"] if pa[True]["acc"][k]["mean"] > pa[False]["acc"][k]["mean"] * 1.01]
        if inter < 0:
            inter = 0 if worse else 1
        log(f"[A] interleaved cases with mean error > 1.01x plain: {worse} -> interleaved={bool(inter)}")
        summary["phase_a"] = {str(k): v for k, v in pa.items()}
    inter = bool(inter if inter >= 0 else 0)

    t0 = time.time()
    lib = m.V100Experts(CKPT, assignment, dev, interleaved=inter, log=log)
    summary["load"] = dict(seconds=time.time() - t0, plan=lib.plan, report={str(k): v for k, v in lib.load_report.items()},
                           allocated_mib=torch.cuda.memory_allocated(dev) >> 20, free_mib=torch.cuda.mem_get_info(dev)[0] >> 20)
    summary["acc"] = accuracy(lib, raws, test_layers, torch.Generator().manual_seed(7), dev, "B")
    summary["decode"] = {}
    for T in (1, 6):
        r = time_decode_graphs(lib, list(range(48)), gen, dev, T)
        summary["decode"][T] = r
        log(f"[B] decode M{T} graph, 48 layers: {r['us_per_layer']:.1f} us/layer/call (incl. packing), "
            f"one graph for 48 layers {r['us_per_layer_one_graph']:.1f} us/layer, {r['experts_per_layer']:.1f} own experts/layer, {r['GBps']:.0f} GB/s = {r['hbm_pct']:.1f}% HBM, "
            f"graph==eager {r['graph_eq_eager']}")
    tp = time_prefill(lib, test_layers, gen, dev)
    summary["prefill"] = tp
    log("[B] prefill 4096 (eager, incl. packing+expand): " + ", ".join(
        f"L{L} {v['ms']:.2f} ms ({v['tok_s']:,.0f} tok/s)" for L, v in tp.items()))
    log("[B] memory: allocated %d MiB, reserved %d MiB, free %d MiB, peak %d MiB" % (
        torch.cuda.memory_allocated(dev) >> 20, torch.cuda.memory_reserved(dev) >> 20, torch.cuda.mem_get_info(dev)[0] >> 20,
        torch.cuda.max_memory_allocated(dev) >> 20))
    log("RESULT_JSON " + json.dumps(summary, default=str))


if __name__ == "__main__":
    main()
