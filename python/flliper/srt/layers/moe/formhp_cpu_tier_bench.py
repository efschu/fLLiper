# SPDX-License-Identifier: Apache-2.0
"""Micro-timing of one NVFP4 expert on the CPU tier: pool layouts x (L3-warm latency, DRAM-streaming bandwidth).

  CUDA_VISIBLE_DEVICES="" PYTHONPATH=python python3 -m flliper.srt.layers.moe.formhp_cpu_tier_bench [--copies 160]

CPU only, short (~1 min), host RAM = copies x 2.64 MiB (+ torch). Layouts run: every usable CCD with one pool each
(the production layout; with a single usable CCD that is one pool), and, for comparison on one CCD, 1 pool x N
threads vs 2 pools x N/2 threads (same cores, byte-split between the pools). "warm" repeats ONE expert (2.6 MiB, stays
in L3: latency / dispatch overhead); "stream" cycles through ``copies`` distinct placed copies (> L3 of the pool's
CCD, so the bytes come from DRAM: the bandwidth the planner needs).
"""

from __future__ import annotations

import argparse
import os
import resource
import statistics
import time

import torch

from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
from flliper.srt.layers.moe import formhp_cpu_tier as T

CKPT = os.environ.get("FLLIPER_FORMHP_CKPT", "")      # an NVFP4 checkpoint; without one the bench makes an expert up


def _expert():
    from flliper.srt.layers.moe.formhp_cpu_nvfp4 import load_expert_projection

    if os.path.isdir(CKPT):
        raw = [load_expert_projection(CKPT, 0, 0, p) for p in ("gate_proj", "up_proj", "down_proj")]
        return k.expert_from_native_projections(*((r["weight"], r["weight_scale"], float(r["weight_scale_2"])) for r in raw)), "real layer0/expert0"
    g = torch.Generator().manual_seed(0)
    mk = lambda n, kk: (torch.randint(0, 256, (n, kk // 2), dtype=torch.uint8, generator=g),
                        (torch.rand((n, kk // 16), generator=g) * 0.2 + 0.01).to(torch.float8_e4m3fn), 0.0021)
    return k.expert_from_native_projections(mk(640, 2560), mk(640, 2560), mk(2560, 640)), "synthetic"


def warm(tier, e, x, n=300):
    p = tier.place([e])[0]
    for _ in range(20):
        tier.run([(p, x)])
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        tier.run([(p, x)])
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts) * 1e6, min(ts) * 1e6


def stream(tier, e, x, copies, rounds=4):
    """Per-call times over ``copies`` distinct placed copies; returns (best-round mean us, median us, p10 us, GB/s of the
    best round, GB/s at the p10 call). The best round / p10 are the least-disturbed estimates on a shared host."""
    placed = tier.place([e] * copies)
    best, calls = float("inf"), []
    for _ in range(rounds):
        ts = []
        for p in placed:
            t0 = time.perf_counter()
            tier.run([(p, x)])
            ts.append(time.perf_counter() - t0)
        best = min(best, sum(ts) / len(ts))
        calls += ts
    calls.sort()
    p10, med = calls[len(calls) // 10], calls[len(calls) // 2]
    nb = e.nbytes()
    return best * 1e6, med * 1e6, p10 * 1e6, nb / best / 1e9, nb / p10 / 1e9


def row(label, tier, e, x, copies):
    wm, wmin = warm(tier, e, x)
    bm, med, p10, gbs, gbs10 = stream(tier, e, x, copies)
    cap = tier.capacity()
    print(f"{label:<44} warm med {wm:6.1f} min {wmin:6.1f} us | stream best-round {bm:6.1f} med {med:6.1f} p10 {p10:6.1f} us "
          f"= {gbs:5.2f} GB/s (p10 call {gbs10:5.2f}) | pools {len(tier.pools)} thr {cap.threads}")
    return gbs10  # the p10 call = least-disturbed estimate on a shared host; the planner capacity uses it


def loadavg() -> str:
    try:
        with open("/proc/loadavg") as f:
            return f.read().split()[0]
    except OSError:
        return "?"


def matrix_one(tier, e, n_per: int, nt: int, copies: int, reps: int, gap_us: int = 0):
    """GB/s per call of a batch of ``n_per`` DISTINCT experts x ``nt`` tokens, timed in C (no Python in the loop) over
    ``copies // n_per`` batches (set >> L3: DRAM streaming). Returns (GB/s at the median batch, GB/s at the p10 batch,
    median us, p10 us). ``gap_us``: idle time before every timed call (workers may sleep). A batch is what the door adapter hands the
    group for one layer: the union of that layer's cold experts."""
    import ctypes

    nb = max(copies // n_per, 8)
    placed = tier.place([e] * (nb * n_per))
    g = torch.Generator().manual_seed(1)
    xs = [torch.randn(nt, e.n_embd, generator=g) for _ in range(nb)]
    outs = [torch.empty(nt, e.n_embd) for _ in range(n_per * nb)]
    items = (k.Item * (nb * n_per))()
    for b in range(nb):
        for j in range(n_per):
            i, p = b * n_per + j, placed[b * n_per + j]
            items[i].gu, items[i].down, items[i].x, items[i].out = p.gu.data_ptr(), p.down.data_ptr(), xs[b].data_ptr(), outs[i].data_ptr()
            items[i].sg, items[i].su, items[i].sd = p.sg, p.su, p.sd
            items[i].n_embd, items[i].n_ff, items[i].nt = p.n_embd, p.n_ff, nt
    res = (ctypes.c_double * (2 * nb))()
    if k.lib().formhp_group_bench(tier.group_handle, items, n_per, nb, reps, res, gap_us) != 0:
        raise RuntimeError("bench run failed")
    best = sorted(res[2 * b] for b in range(nb))      # per batch fastest of `reps`
    mean = sorted(res[2 * b + 1] for b in range(nb))  # per batch mean of `reps`
    nbytes = n_per * e.nbytes()
    f = lambda ns: nbytes / ns  # bytes/ns = GB/s
    return f(mean[nb // 2]), f(best[nb // 10]), mean[nb // 2] / 1e3, best[nb // 10] / 1e3


def run_matrix(e, usable, copies, reps, nts=(1, 4), ns=(1, 2, 4)):
    """Before/after table: layouts x (experts per call) x T. One CCD = the first usable one, both = all usable."""
    layouts = [("1CCD", usable[:1])]
    if len(usable) >= 2:
        layouts.append(("2CCD", usable))
    print(f"{'layout':<6} {'thr':>3} {'E':>2} {'T':>2} | {'median us':>9} {'GB/s med':>8} | {'p10 us':>8} {'GB/s p10':>8} | loadavg")
    out = []
    for name, ccds in layouts:
        with T.CpuTier(ccds=ccds) as tier:
            thr = tier.capacity().threads
            for n in ns:
                for nt in nts:
                    gm, gb, med, p10 = matrix_one(tier, e, n, nt, copies, reps)
                    print(f"{name:<6} {thr:>3} {n:>2} {nt:>2} | {med:9.1f} {gm:8.2f} | {p10:8.1f} {gb:8.2f} | {loadavg()}", flush=True)
                    out.append((name, n, nt, gm, gb))
    return out


def run_engine(e, usable, threads: int, n_layer: int, colds=(6, 8, 12), nt: int = 4, topk: int = 10, reps: int = 60):
    """formhp-cpucold-1026: wall time of ONE layer request through the eager engine (what the door poller / the overflow
    wave run per MoE layer), Python loop vs the direct C call, and the old synchronous overflow wave (per-link waves of
    masked engine calls). ``n_layer`` distinct placed copies (> L3: DRAM). Per-expert = wall / unique cold experts."""
    from flliper.srt.formhp_construct import Avx2CpuEngine, ColdWavePrefill, CpuWaveExecutor

    ccd = usable[0]
    with T.CpuTier(ccds=[ccd], threads_per_ccd=threads) as tier:
        arenas = {0: [e] * n_layer}
        eng = Avx2CpuEngine(arenas, pool=tier)
        g = torch.Generator().manual_seed(3)
        print(f"engine: CCD{ccd.index} x {tier.capacity().threads} threads, layer arena {n_layer} placed copies, T={nt} topk={topk}")
        print(f"{'cold':>4} | {'python us':>9} {'/exp':>6} | {'direct us':>9} {'/exp':>6} | {'old wave us':>11} {'new wave us':>11} | max|d| py-direct")
        rows_out = []
        for nc in colds:
            ts = {"py": [], "dir": [], "wave_old": [], "wave_new": []}
            maxd = 0.0
            for rep in range(reps):
                ids = torch.randperm(n_layer, generator=g)[:nc].to(torch.int32)
                rows = torch.full((nt, topk), -1, dtype=torch.int32)
                # every cold expert used by >= 1 row, spread over the window's lookups (the miss union of a T-row window)
                pos = torch.randperm(nt * topk, generator=g)[: max(nc, min(nt * topk, nc + nc // 2))]
                for i, p in enumerate(pos.tolist()):
                    rows.view(-1)[p] = ids[i % nc]
                for t in range(nt):  # top-k ids are distinct per row
                    seen = set()
                    for j in range(topk):
                        v = int(rows[t, j])
                        if v in seen:
                            rows[t, j] = -1
                        seen.add(v)
                w = torch.rand(nt, topk, generator=g)
                x = (torch.randn(nt, e.n_embd, generator=g) * 0.5).to(torch.bfloat16)
                eng.direct = False
                t0 = time.perf_counter(); a = eng(0, x, rows, w); ts["py"].append(time.perf_counter() - t0)
                eng.direct = True
                t0 = time.perf_counter(); b = eng(0, x, rows, w); ts["dir"].append(time.perf_counter() - t0)
                maxd = max(maxd, float((a - b).abs().max()))
                for key, on_cpu, direct in (("wave_old", False, False), ("wave_new", True, True)):
                    eng.direct = direct
                    cw = ColdWavePrefill(CpuWaveExecutor(eng))
                    cw.runs_on_cpu = on_cpu
                    t0 = time.perf_counter(); cw(0, x, rows, w); ts[key].append(time.perf_counter() - t0)
            m = {k2: statistics.median(v) * 1e6 for k2, v in ts.items()}
            uniq = nc
            print(f"{nc:>4} | {m['py']:9.0f} {m['py'] / uniq:6.0f} | {m['dir']:9.0f} {m['dir'] / uniq:6.0f} | {m['wave_old']:11.0f} "
                  f"{m['wave_new']:11.0f} | {maxd:.2e}   loadavg {loadavg()}", flush=True)
            rows_out.append((nc, m))
        eng.close()
        return rows_out


def run_w16ab(e, usable, copies, reps, rounds=5, nts=(1, 2, 4, 8), ns=(1, 4, 10), threads=0):
    """formhp-cpuw4a16-1029: the W4A16 kernel (2) against the fast Q8_0 kernel (1) on the SAME placed experts, same pool,
    alternating per round (A B A B ...: host noise hits both alike). DRAM streaming (``copies`` distinct experts >> L3), C-timed
    (formhp_group_bench). Per cell: median over rounds of the per-call median -> us per call, us per expert, GB/s, ratio 2/1.
    Then the compute ceiling: ONE thread, ONE L3-resident expert, both kernels (GB/s a core can decode + dot)."""
    ccds = usable[:1]
    kw = dict(threads_per_ccd=threads) if threads else {}
    rows = []
    with T.CpuTier(ccds=ccds, **kw) as tier:
        thr = tier.capacity().threads
        print(f"pool: CCD{ccds[0].index} x {thr} threads, stream set {copies} experts ({copies * e.nbytes() / 2**20:.0f} MiB), "
              f"{rounds} alternating rounds x {reps} reps; loadavg {loadavg()}")
        print(f"{'E':>2} {'T':>2} | {'q8 us/call':>10} {'q8 us/exp':>9} {'q8 GB/s':>7} | {'w16 us/call':>11} {'w16 us/exp':>10} "
              f"{'w16 GB/s':>8} | {'w16/q8':>6}")
        for n in ns:
            for nt in nts:
                med = {1: [], 2: []}
                for _ in range(rounds):
                    for kern in (1, 2):
                        tier.set_knobs(kernel=kern)
                        _gm, _gb, m_us, _p10 = matrix_one(tier, e, n, nt, copies, reps)
                        med[kern].append(m_us)
                q, w = statistics.median(med[1]), statistics.median(med[2])
                gb = lambda us: n * e.nbytes() / (us * 1e3)  # noqa: E731
                print(f"{n:>2} {nt:>2} | {q:10.1f} {q / n:9.1f} {gb(q):7.2f} | {w:11.1f} {w / n:10.1f} {gb(w):8.2f} | {w / q:6.3f}",
                      flush=True)
                rows.append((n, nt, q, w))
        tier.set_knobs(kernel=k.tier_kernel())
    # compute ceiling: one thread, one warm expert (L3), C-timed through the same bench entry
    with T.CpuTier(ccds=ccds, threads_per_ccd=1) as t1:
        print("compute ceiling (1 thread, 1 L3-resident expert, steal off):")
        for nt in nts:
            out = {}
            for kern in (1, 2):
                t1.set_knobs(kernel=kern, steal=0)
                vals = [matrix_one(t1, e, 1, nt, 1, max(reps, 20))[3] for _ in range(3)]
                out[kern] = min(vals)
            gb = lambda us: e.nbytes() / (us * 1e3)  # noqa: E731
            print(f"   T={nt}: q8 {out[1]:7.1f} us ({gb(out[1]):5.2f} GB/s)  w16 {out[2]:7.1f} us ({gb(out[2]):5.2f} GB/s)  "
                  f"w16/q8 {out[2] / out[1]:.3f}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--copies", type=int, default=160)
    ap.add_argument("--nt", type=int, default=1)
    ap.add_argument("--matrix", action="store_true", help="GB/s per call for 1/2/4 experts x T=1/4 on one CCD and both (C-timed)")
    ap.add_argument("--reps", type=int, default=6)
    ap.add_argument("--engine", action="store_true", help="per-layer engine request: Python loop vs direct C call vs old overflow wave")
    ap.add_argument("--threads", type=int, default=4, help="--engine: worker threads on the first usable CCD (keep modest beside a boot)")
    ap.add_argument("--w16ab", action="store_true", help="formhp-cpuw4a16-1029: W4A16 vs fast Q8_0 kernel, alternating, DRAM + compute")
    ap.add_argument("--rounds", type=int, default=5)
    a = ap.parse_args()
    if a.w16ab:
        e, src = _expert()
        allowed = set(os.sched_getaffinity(0))
        usable = [c for c in T.detect_ccds() if allowed & set(c.physical)]
        print(f"expert: {src}, {e.nbytes()} B; affinity {sorted(allowed)}; usable CCDs {[c.index for c in usable]}")
        run_w16ab(e, usable, a.copies, a.reps, rounds=a.rounds, threads=a.threads if a.threads != 4 else 0)
        return
    if a.engine:
        e, src = _expert()
        ccds = T.detect_ccds()
        allowed = set(os.sched_getaffinity(0))
        usable = [c for c in ccds if allowed & set(c.physical)]
        print(f"expert: {src}, {e.nbytes()} B")
        run_engine(e, usable, a.threads, a.copies, reps=a.reps * 10)
        return
    if a.matrix:
        e, src = _expert()
        ccds = T.detect_ccds()
        allowed = set(os.sched_getaffinity(0))
        usable = [c for c in ccds if allowed & set(c.physical)]
        print(f"expert: {src}, {e.nbytes()} B, stream set >= {a.copies} experts; affinity {sorted(allowed)}; usable CCDs {[c.index for c in usable]}")
        run_matrix(e, usable, a.copies, a.reps)
        return
    e, src = _expert()
    x = torch.randn(a.nt, e.n_embd, generator=torch.Generator().manual_seed(0))
    print(f"expert: {src}, {e.nbytes() / 2**20:.3f} MiB, nt={a.nt}, stream set {a.copies} x = {a.copies * e.nbytes() / 2**20:.0f} MiB")
    print(f"affinity {sorted(os.sched_getaffinity(0))}")
    ccds = T.detect_ccds()
    allowed = set(os.sched_getaffinity(0))
    usable = [c for c in ccds if allowed & set(c.physical)]
    print(f"CCDs known {[c.index for c in ccds]}, usable here {[c.index for c in usable]}")
    c0 = usable[0]
    n0 = len(c0.physical)
    with T.CpuTier(ccds=[c0], threads_per_ccd=1) as t:
        row("CCD%d, 1 pool x 1 thread" % c0.index, t, e, x, a.copies)
    with T.CpuTier(ccds=[c0], threads_per_ccd=4) as t:
        row("CCD%d, 1 pool x 4 threads" % c0.index, t, e, x, a.copies)
    with T.CpuTier(ccds=[c0], pools_per_ccd=1) as t:
        g1 = row("CCD%d, 1 pool x %d threads" % (c0.index, n0), t, e, x, a.copies)
        t.set_measured_bandwidth({c0.index: g1 * 1e9})
        print("   capacity ->", t.capacity())
    with T.CpuTier(ccds=[c0], pools_per_ccd=2) as t:
        row("CCD%d, 2 pools x %d threads (byte split)" % (c0.index, n0 // 2), t, e, x, a.copies)
    if len(usable) >= 2:
        with T.CpuTier(ccds=usable) as t:
            row("CCD%s, one pool per CCD, byte split" % "+".join(str(c.index) for c in usable), t, e, x, a.copies)
    else:
        print("one pool per CCD on 2 CCDs: NOT MEASURABLE here (CCD1 is outside this process's cpuset); the same script runs it when CCD1 is allowed")
    print(f"peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f} GiB")


if __name__ == "__main__":
    main()
