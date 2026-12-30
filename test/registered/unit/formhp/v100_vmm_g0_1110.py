#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""v100_vmm_g0_1110 -- G0 frame for the SHARED KvVmmArena primitives (one arena code for 3080 and V100; branch desk/formhp-v100vmm-1110): a LIST of steps, run per card, serial.

WHO RUNS IT: the planner, in the boot gap before 7xc5, NO server / NO V100 peer running (wrapper v100_vmm_g0_1110.sh). The author did NOT run it (no GPU).
``python -I``; imports no flliper: ``kv_vmm_backing.py`` is loaded BY PATH (--kv-path). V100: under nvv (580 driver) on the host; 3080: the rig driver 595, the shvllm venv, no nvv.

COMMAND LINES (planner, from the container, nothing interactive):
    v100_vmm_g0_1110.sh /srv/flliper/wt-fl-v100vmm-1110                     # r3 then r4 (default --card v100)
    v100_vmm_g0_1110.sh /srv/flliper/wt-fl-v100vmm-1110 --card all          # r3, r4, then a free 3080 (point 9)
    v100_vmm_g0_1110.sh /srv/flliper/wt-fl-v100vmm-1110 --card 3080         # only the 3080
    v100_vmm_g0_1110.sh /srv/flliper/wt-fl-v100vmm-1110 --dry-run           # fake driver + CPU memory model, no GPU, no ssh
  Direct (host, one card):  nvv /opt/flliper/v100/bin/python -I v100_vmm_g0_1110.py --kv-path kv_vmm_backing.py --cards r3=0000:14:00.0 --no-final

OUTPUT: ``VMM-G0 step=<name> card=<c> ok|FAIL <detail>``; per card ``VMM-G0 SUMMARY card=<c> result=PASS|FAIL|XID|TIMEOUT <numbers>`` and ``VMM-G0 CARD card=<c> PASS|FAIL``; last line
``VMM-G0 RESULT PASS|FAIL|XID|TIMEOUT``. EXIT CODES: 0 all PASS; 1 at least one FAIL (the lines say which; the card is aborted at its first FAIL and the NEXT card runs);
2 not started (usage / pre-flight: card busy or foreign process); 3 Xid seen (immediate cleanup and abort of ALL cards); 124 total time exceeded.
ABORT per card (arena closed, then FAIL): a step beyond its own deadline (SIGALRM), a new ``Xid`` line in dmesg (looked at after EVERY step -> exit 3), SIGTERM / SIGINT / SIGHUP /
SIGPIPE, a card with more than --max-used-mib used before the first step. Never touches a foreign process.

STEPS (fast deciders first; a step is a function ``s_x(env, st) -> detail`` decorated ``@step(name, seconds)``; ``StepFail`` / any exception fails it; ``st["m"][key]`` = a number for SUMMARY):
  attrs          60->10 s  attribute 102 == 1 (110 / 116 / granularity MIN + RECOMMENDED / driver: information), granule == 2 MiB
  sink_multimap  60 s      a small arena: boot commit, decommit_span maps every un-mapped chunk onto the ONE 0xFF page (multi-map of one handle), a read gives 0xFF, no error
  create_map     60 s      6 000 chunks: raw cuMemCreate / Map / SetAccess / Unmap / Release p50 + p99 over >= 6 000 chunks (un-map + release <= 0.10 ms, create + map + access <= 0.15 ms
                           at p50), commit of the first placement (5 000 chunks) <= 2.0 s, the replacement page under >= 2 000 chunks, NVML delta of the un-map = yield +- 4 MiB, back +- 8 MiB
  yield_delta    30 s      small arena: NVML delta == yield, re-map, kept-area checksums equal, writable at the same address
  graph_live     120 s     a captured CUDA graph reads the arena on a second stream in a loop while foreign chunks are un-mapped / re-mapped: addresses and sums stable, result correct
                           after the re-map, replay p99 during <= base + 2 ms, a TIMELINE of every un-map against the replays (does cuMemUnmap stop the running graph?)
  drift_cycles   120 s     20 un-map / re-map cycles: NVML drift <= 16 MiB, handle count constant, no sink mapping left
  bar1_pin       60 s      cuMemAlloc 64 / 252 / 325 / 756 MiB + ioctl 240 beside the sunk chunks: runs == 1, 325 MiB pin <= 5 ms, CPU probe via resource1_wc, ioctl 241 rc 0
                           (580-specific: skipped on a 3080, --profile 3080)
--preflight-only: only the pre-flight reading (pure NVML, BEFORE any torch / CUDA context; allocates nothing), exit 0 / 1. The pre-flight of a normal run reads BEFORE the context too
(10.11., 7xc5b2: the old order measured our own ~311 MiB context and called it foreign); the context cost is then printed as information (``VMM-G0 info card=<c> CONTEXT overhead=..``), no limit.
--dry-run [--fault no-vmm|nvml-short|no-sink|leak|xid|graph-stall|graph-wrong|slow-commit|few-sink|drift|pin-runs2|hang]: fake driver + CPU memory model; a fault must fail its step.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import re
import signal
import subprocess
import sys
import threading
import time
import traceback
import types
from typing import Any, Callable, Dict, List, Optional, Tuple

MIB = 1 << 20
TAG = "VMM-G0"
SMALL = 32           # granules of the small arena
LENT_FROM = 16       # granules [LENT_FROM, SMALL) are the foreign / lent tail
BIG = 6000           # granules of the big arena (create_map)
BIG_FIRST = 5000     # "the first placement"
BIG_LENT = (1000, 3500)   # 2 500 chunks un-mapped in one call (>= 2 000 replacement-page mappings)
CYCLES = 20
DEFAULT_CARDS = "r3=0000:14:00.0,r4=0000:11:00.0"
#: limits (the architect's minimum list, v100-vmm-v3-1110-ABGEBROCHEN.md section 2)
LIMITS = {"commit_first_s": 2.0, "unmap_ms": 0.10, "remap_ms": 0.15, "p99_factor": 10.0, "pin_325_ms": 5.0, "nvml_yield_mib": 4.0, "nvml_back_mib": 8.0, "drift_mib": 16.0,
          "graph_p99_extra_ms": 2.0, "sink_places": 2000}
XID = re.compile(r"\bXid\b", re.I)
EXIT_PASS, EXIT_FAIL, EXIT_NOSTART, EXIT_XID, EXIT_TIMEOUT = 0, 1, 2, 3, 124


class StepFail(RuntimeError):
    pass


class SoftFail(StepFail):
    """the step finished its work and reports a FAIL; the card CONTINUES (the verdict is FAIL at the end)"""


class StepTimeout(BaseException):
    pass


class XidSeen(BaseException):
    pass


STEPS: List[Tuple[str, int, Callable[[Any, Dict[str, Any]], str]]] = []


def step(name: str, seconds: int = 30):
    def deco(fn):
        STEPS.append((name, seconds, fn))
        return fn
    return deco


def need(cond: bool, why: str) -> None:
    if not cond:
        raise StepFail(why)


def pct(xs: List[float], q: float) -> float:
    ys = sorted(xs)
    return ys[min(len(ys) - 1, int(q * len(ys)))] if ys else 0.0


def metric(st: Dict[str, Any], key: str, val: Any) -> None:
    st.setdefault("m", {})[key] = val


def settled_free(env, tries: int = 6, gap_s: float = 0.1) -> int:
    """NVML free after a sync, read until two consecutive readings agree (the driver frees / books with a delay); the last reading if they never agree."""
    env.sync()
    last, _ = env.nvml_free_total()
    for _ in range(tries):
        cur, _ = env.nvml_free_total()
        if cur == last:
            return cur
        last = cur
        time.sleep(gap_s)
    return last


def rebase(env, st) -> float:
    """The reference of a step that measures the ARENA effect (yield / drift): the free memory NOW, same NVML path (``env.nvml_free_total``) as the later readings. What the card did since the boot
    reading of the small arena (create_map's torch / driver state, a kernel module load, ...) is not the arena's effect: it is returned and printed as ``drift_since_boot_mib`` (named, no limit,
    never subtracted from a limit). 10.11. 7xc5c: yield_delta compared the free memory after the un-map with the reading taken before create_map -> -26 MiB (= 32 - 58 MiB of other growth)."""
    st["free_ref"] = settled_free(env)
    drift = (st["free_ref"] - st["free_boot"]) / MIB
    metric(st, "drift_since_boot_mib", round(drift, 1))
    return drift


def small_arena(env, st):
    """The small arena (boot commit of SMALL chunks + a pattern), made once per card."""
    if "arena" in st:
        return st["arena"], st["granule"]
    g = st["granule"] = env.granule()
    env.warmup(g)                  # 10.11. (7xc5c): the first fill_ / D2H copy / sync of the torch side loads its kernels and fills its allocator (tens of MiB) -- BEFORE the first reading, never between two
    f0, _ = env.nvml_free_total()
    arena = st["arena"] = env.new_arena(reserve=SMALL * 2 * g)
    arena.commit_range(0, SMALL * g)
    env.sync()
    f1, _ = env.nvml_free_total()
    st["free_boot"] = f1
    delta, want = (f0 - f1) / MIB, SMALL * g / MIB + g / MIB          # + the replacement page
    need(arena.backed_bytes == SMALL * g, f"backed {arena.backed_bytes} != {SMALL * g}")
    need(abs(delta - want) <= 8, f"NVML-free fell by {delta:.1f} MiB, the small arena backs {want:.0f} MiB (+-8)")
    for i in range(SMALL):
        env.fill(arena, i * g, g, (i % 250) + 1)
    env.sync()
    st["heads"] = [env.checksum(arena, i * g) for i in range(LENT_FROM)]
    return arena, g


# =====================================================================================================================================
# the steps
# =====================================================================================================================================
@step("attrs", 10)
def s_attrs(env, st):
    a = env.attrs()
    need(a["vmm"] == 1, f"CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED = {a['vmm']} (need 1)")
    st["granule"] = env.granule()
    need(st["granule"] == 2 * MIB, f"granularity MIN {st['granule']} != 2 MiB (the contract's chunk would be the granule)")
    return (f"vmm={a['vmm']} rdma_with_vmm={a['rdma_with_vmm']} rdma={a['rdma']} granule_min={st['granule']} granule_rec={a['granule_rec']} "
            f"driver={a['driver_version']} nvml_total_mib={env.nvml_free_total()[1] // MIB}")


@step("sink_multimap", 60)
def s_sink_multimap(env, st):
    arena, g = small_arena(env, st)
    n = SMALL - LENT_FROM
    t0 = time.perf_counter()
    got = arena.decommit_span(0, LENT_FROM * g, SMALL * g)
    env.sync()
    dt = (time.perf_counter() - t0) * 1e3
    need(got == n * g, f"released {got} != {n * g}")
    need(arena.sunk_bytes == n * g, f"sunk_bytes {arena.sunk_bytes} != {n * g} (the replacement page covers every un-mapped chunk)")
    for i in (LENT_FROM, (LENT_FROM + SMALL) // 2, SMALL - 1):
        v = env.read_chunk(arena, i * g)
        need(v == 0xFF, f"chunk {i} under the replacement page reads 0x{v:02X}, not 0xFF")
    metric(st, "sink_ms_chunk", round(dt / n, 3))
    # leave the small arena in its boot state for the next steps
    arena.commit_span(0, LENT_FROM * g, SMALL * g)
    for i in range(LENT_FROM, SMALL):
        env.fill(arena, i * g, g, (i % 250) + 1)
    env.sync()
    return f"sunk_chunks={n} multi_map_of_one_handle=ok read_0xFF=ok unmap_ms_per_chunk={dt / n:.3f}"


@step("create_map", 60)
def s_create_map(env, st):
    g = env.granule()
    # (a) raw driver times over >= 6 000 chunks (one at a time on one VA: no VRAM growth)
    raw = env.raw_cycle_times(BIG)
    need(len(raw["create"]) >= 6000, f"only {len(raw['create'])} raw samples")
    p = {k: (pct(v, 0.5) * 1e3, pct(v, 0.99) * 1e3) for k, v in raw.items()}            # ms
    unmap50, unmap99 = p["unmap"][0] + p["release"][0], p["unmap"][1] + p["release"][1]
    map50, map99 = p["create"][0] + p["map"][0] + p["access"][0], p["create"][1] + p["map"][1] + p["access"][1]
    metric(st, "unmap_p50_ms", round(unmap50, 4))
    metric(st, "unmap_p99_ms", round(unmap99, 4))
    metric(st, "remap_p50_ms", round(map50, 4))
    metric(st, "remap_p99_ms", round(map99, 4))
    need(unmap50 <= LIMITS["unmap_ms"], f"raw un-map+release p50 {unmap50:.4f} ms > {LIMITS['unmap_ms']} (p99 {unmap99:.3f})")
    need(map50 <= LIMITS["remap_ms"], f"raw create+map+access p50 {map50:.4f} ms > {LIMITS['remap_ms']} (p99 {map99:.3f})")
    need(unmap99 <= LIMITS["unmap_ms"] * LIMITS["p99_factor"] and map99 <= LIMITS["remap_ms"] * LIMITS["p99_factor"],
         f"p99 beyond {LIMITS['p99_factor']:.0f}x the limit (un-map {unmap99:.3f} ms, map {map99:.3f} ms)")
    # (b) the arena: the first placement, the replacement page at scale, NVML delta at scale
    f0, _ = env.nvml_free_total()
    arena = env.new_arena(reserve=BIG * 2 * g)
    try:
        t0 = time.perf_counter()
        arena.commit_range(0, BIG_FIRST * g)
        env.sync()
        first_s = time.perf_counter() - t0
        metric(st, "commit_first_s", round(first_s, 3))
        need(first_s <= LIMITS["commit_first_s"], f"commit of the first placement ({BIG_FIRST} chunks) took {first_s:.2f} s > {LIMITS['commit_first_s']}")
        arena.commit_range(0, BIG * g)
        env.sync()
        f1, _ = env.nvml_free_total()
        need(abs((f0 - f1) / MIB - (BIG * g + g) / MIB) <= 8, f"NVML-free fell by {(f0 - f1) / MIB:.0f} MiB for {BIG} chunks + the page (+-8)")
        lo, hi = BIG_LENT
        t0 = time.perf_counter()
        got = arena.decommit_span(0, lo * g, hi * g)
        env.sync()
        un_s = time.perf_counter() - t0
        n = hi - lo
        need(got == n * g and arena.sunk_bytes == n * g and n >= LIMITS["sink_places"], f"released {got}, sunk {arena.sunk_bytes} of {n} chunks")
        metric(st, "sink_places", arena.sunk_bytes // g)
        for i in (lo, (lo + hi) // 2, hi - 1):
            v = env.read_chunk(arena, i * g)
            need(v == 0xFF, f"chunk {i} reads 0x{v:02X} under the replacement page, not 0xFF")
        f2, _ = env.nvml_free_total()
        gain = (f2 - f1) / MIB
        metric(st, "nvml_yield_mib", round(gain, 1))
        need(abs(gain - n * g / MIB) <= LIMITS["nvml_yield_mib"], f"NVML-free rose by {gain:.1f} MiB, the yield is {n * g / MIB:.0f} MiB (+-{LIMITS['nvml_yield_mib']:.0f})")
        t0 = time.perf_counter()
        back = arena.commit_span(0, lo * g, hi * g)
        env.sync()
        re_s = time.perf_counter() - t0
        f3, _ = env.nvml_free_total()
        need(back == n * g and arena.sunk_bytes == 0, f"re-mapped {back}, sunk left {arena.sunk_bytes}")
        need(abs((f3 - f1) / MIB) <= LIMITS["nvml_back_mib"], f"NVML-free after the re-map is {(f3 - f1) / MIB:+.1f} MiB from before (+-{LIMITS['nvml_back_mib']:.0f})")
    finally:
        arena.close()
    return (f"raw_p50_ms unmap+release={unmap50:.4f} create+map+access={map50:.4f} raw_p99_ms {unmap99:.3f}/{map99:.3f} n={len(raw['create'])} commit_first_{BIG_FIRST}_s={first_s:.2f} "
            f"sink_places={n} unmap_call_ms_per_chunk={un_s * 1e3 / n:.3f} remap_call_ms_per_chunk={re_s * 1e3 / n:.3f} nvml_yield_mib={gain:.1f}")


@step("yield_delta", 30)
def s_yield_delta(env, st):
    arena, g = small_arena(env, st)
    n = SMALL - LENT_FROM
    drift0 = rebase(env, st)                         # the reference is the free memory right before the un-map: only the arena's effect is measured
    f_ref = st["free_ref"]
    arena.decommit_span(0, LENT_FROM * g, SMALL * g)
    env.sync()
    f_lent = settled_free(env)
    gain = (f_lent - f_ref) / MIB
    need(abs(gain - n * g / MIB) <= LIMITS["nvml_yield_mib"],
         f"NVML-free rose by {gain:.1f} MiB, the computed yield is {n * g / MIB:.0f} MiB (+-4) (same NVML path, reference taken right before the un-map; free moved {drift0:+.1f} MiB between the boot reading and this step)")
    back = arena.commit_span(0, LENT_FROM * g, SMALL * g)
    env.sync()
    f_back = settled_free(env)
    need(back == n * g and arena.sunk_bytes == 0, f"re-mapped {back}, sunk left {arena.sunk_bytes}")
    need(abs((f_back - f_ref) / MIB) <= LIMITS["nvml_back_mib"], f"NVML-free after the re-map is {(f_back - f_ref) / MIB:+.1f} MiB from before the un-map (+-8)")
    need([env.checksum(arena, i * g) for i in range(LENT_FROM)] == st["heads"], "a kept-area checksum changed (memory integrity)")
    for i in range(LENT_FROM, SMALL):
        env.fill(arena, i * g, g, 7)                  # real memory again: writable at the same address
    env.sync()
    return f"yield_mib={gain:.1f} computed_mib={n * g / MIB:.0f} nvml_after_mib={(f_back - f_ref) / MIB:+.1f} drift_since_boot_mib={drift0:+.1f}"


@step("graph_live", 120)
def s_graph_live(env, st):
    arena, g = small_arena(env, st)
    kept = [(i * g, g) for i in range(LENT_FROM)]                   # the graph reads whole kept chunks (the "live experts")
    want = [((i % 250) + 1) * g for i in range(LENT_FROM)]
    probe = (LENT_FROM * g + 4096, 4096)                            # a foreign chunk's bytes, read by a second graph captured BEFORE the cycles
    ptrs0 = env.ptrs(arena, [o for o, _ in kept] + [probe[0]])
    replay, out = env.make_graph(arena, kept)
    replay_p, out_p = env.make_graph(arena, [probe])
    for _ in range(3):
        replay()
    base = []
    for _ in range(200):
        t0 = time.perf_counter()
        replay()
        base.append((time.perf_counter() - t0) * 1e3)
    need(out() == want, "the graph's sums of the kept chunks differ from the pattern before any un-map")
    base_p50, base_p99 = pct(base, 0.5), pct(base, 0.99)
    # un-map time without load
    t_idle = []
    for i in range(LENT_FROM, SMALL):
        t0 = time.perf_counter()
        arena.decommit_span(0, i * g, (i + 1) * g)
        t_idle.append((time.perf_counter() - t0) * 1e3)
    arena.commit_span(0, LENT_FROM * g, SMALL * g)
    # the replay loop on the second stream, un-map / re-map of foreign chunks from this thread
    stop, errs, reps, bad = threading.Event(), [], [], []

    def loop():
        try:
            while not stop.is_set():
                t0 = time.perf_counter()
                replay()
                t1 = time.perf_counter()
                reps.append((t0, t1))
                if out() != want:
                    bad.append(out())
        except BaseException as exc:  # noqa: BLE001
            errs.append(exc)
    th = threading.Thread(target=loop, daemon=True)
    th.start()
    time.sleep(0.05)
    unmaps, t_loaded = [], []
    try:
        t_loop, rounds = time.time(), 0
        while rounds < 5 or (len(reps) < 200 and time.time() - t_loop < 15 and rounds < 400):     # >= 5 rounds and enough replays to make the p99 mean something
            rounds += 1
            for i in range(LENT_FROM, SMALL):
                t0 = time.perf_counter()
                arena.decommit_span(0, i * g, (i + 1) * g)
                t1 = time.perf_counter()
                unmaps.append((t0, t1))
                t_loaded.append((t1 - t0) * 1e3)
            arena.commit_span(0, LENT_FROM * g, SMALL * g)
    finally:
        stop.set()
        th.join(20)
    need(not errs, f"the replaying graph raised: {errs[0]!r}" if errs else "")
    need(len(reps) >= 20, f"only {len(reps)} replays during the cycles")
    need(not bad, f"{len(bad)} replay(s) summed the kept chunks wrongly while foreign chunks were un-mapped: first {bad[0] if bad else None}")
    dur = [(b - a) * 1e3 for a, b in reps]
    during_p99 = pct(dur, 0.99)
    # timeline: the longest replay that overlapped an un-map, and how long that replay was beyond the base p50
    over = [(b - a) * 1e3 for a, b in reps if any(u0 < b and a < u1 for u0, u1 in unmaps)]
    worst_overlap = max(over) if over else 0.0
    metric(st, "graph_p99_base_ms", round(base_p99, 3))
    metric(st, "graph_p99_during_ms", round(during_p99, 3))
    metric(st, "graph_unmap_stall_ms", round(max(0.0, worst_overlap - base_p50), 3))
    need(during_p99 <= base_p99 + LIMITS["graph_p99_extra_ms"], f"replay p99 during the cycles {during_p99:.3f} ms > base p99 {base_p99:.3f} + {LIMITS['graph_p99_extra_ms']}")
    need(env.ptrs(arena, [o for o, _ in kept] + [probe[0]]) == ptrs0, "an arena address changed under the graph")
    # the same graphs (same addresses) read the page while lent, and the new memory after the re-map
    arena.decommit_span(0, LENT_FROM * g, SMALL * g)
    replay_p()
    lent = out_p()
    arena.commit_span(0, LENT_FROM * g, SMALL * g)
    env.fill(arena, probe[0], probe[1], 9)
    env.sync()
    replay_p()
    replay()
    after = out_p()
    need(lent == [0xFF * 4096], f"the lent range read {lent} through the graph, the replacement page gives {[0xFF * 4096]}")
    need(after == [9 * 4096] and out() == want, f"after the re-map the graphs read {after} / {out()}, expected [{9 * 4096}] / the kept pattern (same address, new memory)")
    ts = [(b - a) * 1e3 for a, b in unmaps]
    metric(st, "unmap_idle_p50_ms", round(pct(t_idle, 0.5), 3))
    metric(st, "unmap_loaded_p50_ms", round(pct(t_loaded, 0.5), 3))
    return (f"replays={len(reps)} unmaps={len(unmaps)} base_p50_ms={base_p50:.3f} base_p99_ms={base_p99:.3f} during_p99_ms={during_p99:.3f} worst_replay_overlapping_an_unmap_ms={worst_overlap:.3f} "
            f"unmap_ms_idle_p50={pct(t_idle, 0.5):.3f} unmap_ms_loaded_p50={pct(ts, 0.5):.3f} ptrs_stable=ok sums_every_replay=ok lent_reads_0xFF=ok remap_visible=ok")


@step("drift_cycles", 120)
def s_drift(env, st):
    arena, g = small_arena(env, st)
    h0 = arena.backed_bytes // g
    drift0 = rebase(env, st)                         # drift over the cycles is measured from the start of THIS step (what the cycles do), the earlier growth is only named
    worst = 0.0
    for _ in range(CYCLES):
        arena.decommit_span(0, LENT_FROM * g, SMALL * g)
        arena.commit_span(0, LENT_FROM * g, SMALL * g)
        f, _t = env.nvml_free_total()
        worst = max(worst, abs((f - st["free_ref"]) / MIB))
    env.sync()
    metric(st, "drift_mib", round(worst, 1))
    need(worst <= LIMITS["drift_mib"], f"NVML-free drifted {worst:.1f} MiB over {CYCLES} cycles (limit {LIMITS['drift_mib']:.0f})")
    need(arena.backed_bytes // g == h0 and arena.sunk_bytes == 0, f"handles {arena.backed_bytes // g} != {h0} or sink maps {arena.sunk_bytes} left")
    return f"cycles={CYCLES} drift_mib_max={worst:.1f} handles={h0} drift_since_boot_mib={drift0:+.1f}"


@step("bar1_pin", 60)
def s_pin(env, st):
    if not env.pin_supported:
        return "skipped (NV_ESC_NVV_BAR1_PIN is the 580 nvidia_v patch: not on this driver / card)"
    arena, g = small_arena(env, st)
    arena.decommit_span(0, LENT_FROM * g, SMALL * g)              # the pin sits BESIDE un-mapped chunks
    out = []
    try:
        for mib in (64, 252, 325, 756):
            r = env.pin_cycle(mib * MIB)
            out.append(r)
            need("error" not in r, f"pin cycle {mib} MiB: {r.get('error')}")
            need(r["runs"] == 1 and r["status"] == 0, f"pin {mib} MiB: runs={r['runs']} status={r['status']}")
            need(r["probe_ok"], f"pin {mib} MiB: the CPU probe through resource1_wc was not what the device read")
            need(r["unpin_rc"] == 0, f"unpin {mib} MiB rc {r['unpin_rc']}")
        p325 = [r for r in out if int(r["window_mib"]) == 325][0]
        metric(st, "pin325_ms", round(p325["t_pin_ms"], 2))
        need(p325["t_pin_ms"] <= LIMITS["pin_325_ms"], f"pin 325 MiB took {p325['t_pin_ms']:.2f} ms > {LIMITS['pin_325_ms']}")
    finally:
        arena.commit_span(0, LENT_FROM * g, SMALL * g)
    return " ".join(f"pin{int(r['window_mib'])}: runs={r['runs']} t_pin_ms={r['t_pin_ms']:.2f} t_unpin_ms={r['t_unpin_ms']:.2f}" for r in out)


# =====================================================================================================================================
# the machines
# =====================================================================================================================================
def load_kv(path: str):
    name = "kv_vmm_backing_g0"
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def dmesg_xids() -> int:
    try:
        return sum(1 for x in subprocess.run(["dmesg"], capture_output=True, text=True, timeout=20).stdout.splitlines() if XID.search(x))
    except Exception:  # noqa: BLE001
        return 0


def raw_cycle_times(d, idx: int, g: int, n: int) -> Dict[str, List[float]]:
    """create / map / setaccess / unmap / release of ``n`` single granules one after the other on ONE VA (2 MiB of VRAM at a time): seconds per call, for p50 / p99."""
    prop = d.CUmemAllocationProp()
    prop.type = d.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = d.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    prop.location.id = idx
    acc = d.CUmemAccessDesc()
    acc.location.type = d.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    acc.location.id = idx
    acc.flags = d.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    va = int(d.cuMemAddressReserve(g, g, 0, 0)[1])
    out: Dict[str, List[float]] = {k: [] for k in ("create", "map", "access", "unmap", "release")}
    pc = time.perf_counter
    try:
        for _ in range(n):
            t0 = pc(); r = d.cuMemCreate(g, prop, 0); t1 = pc()
            h = r[1]
            d.cuMemMap(va, g, 0, h, 0); t2 = pc()
            d.cuMemSetAccess(va, g, [acc], 1); t3 = pc()
            d.cuMemUnmap(va, g); t4 = pc()
            d.cuMemRelease(h); t5 = pc()
            out["create"].append(t1 - t0); out["map"].append(t2 - t1); out["access"].append(t3 - t2); out["unmap"].append(t4 - t3); out["release"].append(t5 - t4)
    finally:
        d.cuMemAddressFree(va, g)
    return out


def _bdf4(b: str) -> str:
    return b[-12:] if len(b) > 12 else b


def nvml_used_mib_bdf(bdf: str) -> float:
    """The pre-flight figure: what OTHERS hold, without the driver-reserved memory -- pure NVML (pynvml) / nvidia-smi, NO torch, NO cuda import, so no CUDA context of ours exists when it
    is measured (10.11., 7xc5b2: the "311 MiB before our context" were our OWN context, measured after ``Real(...)``). On 5xx drivers the v1 ``free`` already has the fixed reserved
    block (551 MiB) taken off, so ``total - free`` is never 0 on an empty card; ``nvmlDeviceGetMemoryInfo`` v2 has ``used`` apart from ``reserved``. Fallback without v2: nvidia-smi
    ``memory.used`` of this BDF (the same number as the wrapper's shell pre-flight); if neither can be read the pre-flight FAILS (never a guess)."""
    import pynvml
    bdf = _bdf4(bdf)
    pynvml.nvmlInit()
    h = pynvml.nvmlDeviceGetHandleByPciBusId(bdf.encode())
    try:
        mi = pynvml.nvmlDeviceGetMemoryInfo(h, version=pynvml.nvmlMemory_v2)
        return float(mi.used) / MIB
    except Exception:  # noqa: BLE001 -- no v2 in this pynvml / driver
        pass
    r = subprocess.run(["nvidia-smi", "--query-gpu=pci.bus_id,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
    for line in r.stdout.splitlines():
        b, _, used = line.partition(",")
        if b.strip().lower().endswith(bdf[-10:].lower()):
            return float(used.strip())
    raise RuntimeError(f"neither NVML v2 nor nvidia-smi gives memory.used for {bdf}")


def measure_before_context(bdf: str, dry: bool = False, foreign_mib: int = 0) -> float:
    """The pre-flight reading, taken BEFORE the env (CUDA context) is built. Dry run: the fake card has no context yet, only what ``--fake-foreign-mib`` holds."""
    return float(foreign_mib) if dry else nvml_used_mib_bdf(bdf)


def make_env(a: argparse.Namespace, bdf: str) -> Any:
    """Builds the env = the CUDA context (Real: torch + cuInit + set_device). Called ONLY after the pre-flight reading."""
    if a.dry_run:
        return Fake(bdf, a.kv_path, a.fault, a.profile, a.fake_reserved_mib, a.fake_foreign_mib, a.fake_context_mib, a.fake_lazy_mib)
    return Real(bdf, a.kv_path, a.profile)


class Real:
    """The device: cuda.bindings, torch, NVML by BDF, the nvidia_v pin ioctl (580 only)."""

    def __init__(self, bdf: str, kv_path: str, profile: str = "v100", dmesg=dmesg_xids):
        import torch
        from cuda.bindings import driver as drv
        bdf = _bdf4(bdf)
        self.torch, self.drv, self.bdf, self.kv = torch, drv, bdf, load_kv(kv_path)
        self.dmesg = dmesg
        self.pin_supported = profile != "3080"
        drv.cuInit(0)
        r = drv.cuDeviceGetByPCIBusId(bdf.encode())
        if r[0] != drv.CUresult.CUDA_SUCCESS:
            raise SystemExit(f"{TAG} no CUDA device for {bdf}: {r[0]}")
        self.idx = int(r[1])
        torch.cuda.set_device(self.idx)
        pid = getattr(torch.cuda.get_device_properties(self.idx), "pci_bus_id", None)   # where torch names it: the ordinal must be THIS card
        if pid is not None and int(pid) != int(bdf.split(":")[1], 16):
            raise SystemExit(f"{TAG} torch ordinal {self.idx} is PCI bus {int(pid):02x}, not {bdf}")

    def attrs(self):
        d = self.drv

        def one(n):
            r = d.cuDeviceGetAttribute(d.CUdevice_attribute(n), self.idx)
            return int(r[1]) if r[0] == d.CUresult.CUDA_SUCCESS else -1
        rec = -1
        try:
            p = d.CUmemAllocationProp()
            p.type = d.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
            p.location.type = d.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
            p.location.id = self.idx
            rec = int(d.cuMemGetAllocationGranularity(p, d.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_RECOMMENDED)[1])
        except Exception:  # noqa: BLE001
            pass
        return {"vmm": one(102), "rdma_with_vmm": one(110), "rdma": one(116), "granule_rec": rec, "driver_version": int(d.cuDriverGetVersion()[1])}

    def granule(self):
        return int(self.kv.query_granularity(self.idx))

    def nvml_free_total(self):
        import pynvml
        pynvml.nvmlInit()
        mi = pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByPciBusId(self.bdf.encode()))
        return int(mi.free), int(mi.total)

    def nvml_used_mib(self):
        """Used MiB of this card NOW (after our context exists: preflight + our own CONTEXT overhead). The pre-flight itself runs BEFORE ``Real(...)`` via ``measure_before_context``."""
        return nvml_used_mib_bdf(self.bdf)

    def new_arena(self, reserve):
        return self.kv.KvVmmArena(self.idx, reserve_bytes=reserve, commit_chunk_bytes=1, retain_handles=False, with_pool=False, sink=True)

    def raw_cycle_times(self, n):
        return raw_cycle_times(self.drv, self.idx, self.granule(), n)

    def _t(self, arena, off, n):
        t = self.torch

        class CAI:
            def __init__(s):
                s.__cuda_array_interface__ = {"shape": (n,), "typestr": "|u1", "data": (int(arena.base + off), False), "version": 3, "strides": None}
        return t.as_tensor(CAI(), device=t.device("cuda", self.idx))

    def ptrs(self, arena, offs):
        return [int(self._t(arena, o, 1).data_ptr()) for o in offs]

    def fill(self, arena, off, n, val):
        self._t(arena, off, n).fill_(val)

    def checksum(self, arena, off):
        return int(self._t(arena, off, 4096).to("cpu").to(self.torch.int64).sum())

    def read_chunk(self, arena, off):
        x = self._t(arena, off, arena.granularity).to("cpu")
        return int(x[0]) if bool((x == x[0]).all()) else -1

    def sync(self):
        self.torch.cuda.synchronize(self.idx)

    def warmup(self, g):
        """The torch-side first uses (fill_ kernel, D2H copy, sync, the caching allocator's first block) BEFORE the first NVML reading; the block stays cached (no empty_cache)."""
        t = self.torch
        x = t.empty(g, dtype=t.uint8, device=t.device("cuda", self.idx))
        x.fill_(1)
        y = x.to("cpu")
        int(y[:4096].to(t.int64).sum())
        bool((y == y[0]).all())
        t.cuda.synchronize(self.idx)
        del x

    def make_graph(self, arena, ranges):
        t = self.torch
        views = [self._t(arena, off, n) for off, n in ranges]
        out = t.zeros(len(ranges), dtype=t.int64, device=t.device("cuda", self.idx))

        def body():
            for i, v in enumerate(views):
                out[i] = v.to(t.int64).sum()
        s = t.cuda.Stream(device=self.idx)
        with t.cuda.stream(s):
            body()                                     # warm-up outside the capture
        s.synchronize()
        g = t.cuda.CUDAGraph()
        with t.cuda.graph(g, stream=s):
            body()
        gstream = t.cuda.Stream(device=self.idx)       # the SECOND stream: the replays run here, the un-maps come from another thread

        def replay():
            with t.cuda.stream(gstream):
                g.replay()
            gstream.synchronize()
        return replay, lambda: [int(x) for x in out.to("cpu")]

    def pin_cycle(self, window_bytes):
        import fcntl
        import mmap
        import struct
        import ctypes as C
        d = self.drv
        size = -(-(window_bytes + 4096) // 65536) * 65536
        dptr = int(d.cuMemAlloc(size)[1])
        fd = os.open("/dev/nvidiactl", os.O_RDWR)
        out: Dict[str, Any] = {"window_mib": window_bytes / MIB}
        try:
            FMT = "<QQQIIQQIIIi16s"
            rng = (C.c_uint64 * 32)()
            a = bytearray(struct.pack(FMT, dptr, size, C.addressof(rng), 16, 0, 0, 0, 0, 0, 0, 0, b"\0" * 16))
            t0 = time.perf_counter()
            fcntl.ioctl(fd, (3 << 30) | (struct.calcsize(FMT) << 16) | (ord("F") << 8) | 240, a, True)
            out["t_pin_ms"] = (time.perf_counter() - t0) * 1e3
            _va, _ln, _, _, _, handle, bar1, _p, _e, nr, st, _u = struct.unpack(FMT, a)
            out.update(runs=int(nr), status=int(st))
            start = int(open(f"/sys/bus/pci/devices/{self.bdf}/resource").read().split("\n")[1].split()[0], 16)
            f1 = os.open(f"/sys/bus/pci/devices/{self.bdf}/resource1_wc", os.O_RDWR | os.O_SYNC)
            try:
                mm = mmap.mmap(f1, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=bar1 - start)
                probe = os.urandom(4096)
                mm[window_bytes:window_bytes + 4096] = probe
                self.sync()
                cai = types.SimpleNamespace(__cuda_array_interface__={"shape": (4096,), "typestr": "|u1", "data": (dptr + window_bytes, False), "version": 3, "strides": None})
                out["probe_ok"] = self.torch.as_tensor(cai, device=self.torch.device("cuda", self.idx)).cpu().numpy().tobytes() == probe
                mm.close()
            finally:
                os.close(f1)
            UN = "<QiI"
            b = bytearray(struct.pack(UN, int(handle), 0, 0))
            t0 = time.perf_counter()
            fcntl.ioctl(fd, (3 << 30) | (struct.calcsize(UN) << 16) | (ord("F") << 8) | 241, b, True)
            out["t_unpin_ms"] = (time.perf_counter() - t0) * 1e3
            out["unpin_rc"] = int(struct.unpack(UN, b)[1])
        except OSError as exc:
            out["error"] = f"errno {exc.errno}: {exc}"
        finally:
            os.close(fd)
            d.cuMemFree(dptr)
        return out


# ---- the fake machine (--dry-run): a CUDA VMM driver with the device's invariants + a sparse CPU memory model ---------------------------------
class _Res:
    def __init__(self, n):
        self.n = n

    def __repr__(self):
        return self.n


OK_, OOM_, BAD_ = _Res("CUDA_SUCCESS"), _Res("CUDA_ERROR_OUT_OF_MEMORY"), _Res("CUDA_ERROR_INVALID_VALUE")


class _Enum:
    def __getattr__(self, k):
        return k


class FakeDriver:
    CUresult = types.SimpleNamespace(CUDA_SUCCESS=OK_, CUDA_ERROR_OUT_OF_MEMORY=OOM_)
    CUmemAllocationType = _Enum()
    CUmemLocationType = _Enum()
    CUmemAllocationGranularity_flags = _Enum()
    CUmemAccess_flags = _Enum()
    G = 2 * MIB

    def __init__(self, fault: Optional[str] = None):
        self.va, self.reserved, self.handles, self.maps, self.nh, self.fault = 0x7F0000000000, {}, {}, {}, 100, fault
        self.releases = 0
        self.unmap_lock = threading.Lock()

    def CUmemAllocationProp(self):  # noqa: N802
        return types.SimpleNamespace(type=None, location=types.SimpleNamespace(type=None, id=None))

    def CUmemAccessDesc(self):  # noqa: N802
        return types.SimpleNamespace(location=types.SimpleNamespace(type=None, id=None), flags=None)

    def cuInit(self, f):  # noqa: N802
        return (OK_,)

    def cuMemGetAllocationGranularity(self, p, f):  # noqa: N802
        return (OK_, self.G)

    def cuMemAddressReserve(self, size, al, addr, fl):  # noqa: N802
        b = self.va
        self.va += (size + (1 << 30)) // self.G * self.G
        self.reserved[b] = size
        return (OK_, b)

    def cuMemAddressFree(self, b, size):  # noqa: N802
        self.reserved.pop(b)
        return (OK_,)

    def cuMemCreate(self, size, prop, fl):  # noqa: N802
        if self.fault == "slow-commit":
            time.sleep(0.0006)                                  # 6 000 x 0.6 ms: the first placement cannot commit in 2 s
        self.nh += 1
        self.handles[self.nh] = size
        return (OK_, self.nh)

    def cuMemMap(self, va, size, off, h, fl):  # noqa: N802
        assert h in self.handles
        for k in range(va, va + size, self.G):
            assert k not in self.maps, "VA mapped twice"
        self.maps[va] = (size, h)
        for k in range(va + self.G, va + size, self.G):
            self.maps[k] = (0, h)                               # continuation marker (every granule is looked up by its own start)
        return (OK_,)

    def cuMemSetAccess(self, va, size, d, c):  # noqa: N802
        return (OK_,)

    def cuMemUnmap(self, va, size):  # noqa: N802
        if va not in self.maps:
            return (BAD_,)
        if self.fault == "graph-stall" and getattr(getattr(self, "fake", None), "step_name", "") == "graph_live":
            with self.unmap_lock:
                time.sleep(0.02)                                # a running graph that needs the lock waits behind this un-map
        for k in range(va, va + size, self.G):
            self.maps.pop(k, None)
        return (OK_,)

    def cuMemRelease(self, h):  # noqa: N802
        self.releases += 1
        if self.fault == "leak" and self.handles.get(h) == self.G:
            self.handles[-h] = self.handles.pop(h)              # the physical page is never given back
            return (OK_,)
        self.handles.pop(h)
        return (OK_,)

    def cuMemsetD8(self, va, v, n):  # noqa: N802
        return (OK_,)

    def physical(self):
        return sum(self.handles.values())

    def mapped(self, va):
        m = self.maps.get(va - va % self.G)
        return m[1] if m else None


class Fake:
    """The dry-run machine. ``fault``: no-vmm | nvml-short | no-sink | leak | xid | graph-stall | graph-wrong | slow-commit | few-sink | drift | pin-runs2 | hang."""

    def __init__(self, bdf: str, kv_path: str, fault: Optional[str] = None, profile: str = "v100", reserved_mib: int = 551, foreign_mib: int = 0, context_mib: int = 0, lazy_mib: int = 0):
        import numpy as np
        self.np, self.fault, self.bdf = np, fault, bdf
        self.pin_supported = profile != "3080"
        self.kv = load_kv(kv_path)
        self.drv = FakeDriver(fault)
        self.drv.fake = self
        tcuda = types.SimpleNamespace(device=lambda *a, **k: _Null(), synchronize=lambda *a, **k: None, empty_cache=lambda *a, **k: None,
                                      memory_reserved=lambda *a: 0, memory_allocated=lambda *a: 0, mem_get_info=lambda *a: (8 << 30, 16 << 30))
        self.kv._driver = lambda: self.drv
        self.kv.torch = types.SimpleNamespace(cuda=tcuda)
        self.total = 16 << 30
        self.reserved, self.foreign = reserved_mib * MIB, foreign_mib * MIB     # like a 5xx driver: the reserved block is off the v1 free of an EMPTY card
        self.context = context_mib * MIB                         # our own CUDA context: exists only once the env is built (the pre-flight reads BEFORE it)
        self.base_used = self.reserved + self.foreign + self.context
        self.lazy_pending = lazy_mib * MIB                       # torch / driver lazy init: lands on the FIRST fill / copy / warmup (kernel modules, allocator), once
        self.mem: Dict[Tuple[int, int], Any] = {}               # (arena base, granule index) -> bytes
        self.step_name = ""
        self.step_nvml = 0
        self.xid_calls = 0
        self.last_step = None

    # -- runner hooks
    def dmesg(self):
        self.xid_calls += 1
        return 0 if self.fault != "xid" or self.xid_calls < 3 else 1

    def attrs(self):
        return {"vmm": 0 if self.fault == "no-vmm" else 1, "rdma_with_vmm": 0, "rdma": 1, "granule_rec": self.drv.G, "driver_version": 12080}

    def granule(self):
        return self.drv.G

    def nvml_free_total(self):
        if self.step_name == "drift_cycles":
            self.step_nvml += 1
        used = self.base_used + self.drv.physical()
        if self.fault == "nvml-short":
            used = self.base_used + self.drv.physical() // 2
        if self.fault == "drift" and self.step_name == "drift_cycles":
            used += self.step_nvml * 2 * MIB
        return self.total - used, self.total

    def nvml_used_mib(self):
        return float(self.foreign + self.context + self.drv.physical()) / MIB     # v2 ``used``: what others (and we) hold, without the reserved block

    def new_arena(self, reserve):
        a = self.kv.KvVmmArena(0, reserve_bytes=reserve, commit_chunk_bytes=1, retain_handles=False, with_pool=False, sink=True)
        if self.fault == "few-sink" and reserve > 1000 * self.drv.G:      # the big arena covers only a quarter of the asked chunks with the replacement page
            orig = a.decommit_span
            a.decommit_span = lambda off, lo, hi: orig(off, lo, lo + (hi - lo) // 4)
        return a

    def raw_cycle_times(self, n):
        return raw_cycle_times(self.drv, 0, self.drv.G, n)

    def ptrs(self, arena, offs):
        return [arena.base + o for o in offs]

    def _pieces(self, arena, off, n):
        """[(granule index, offset in it, bytes, state)] with state 'sink' | block (int = a uniform value, ndarray, or None = zero)."""
        g = arena.granularity
        sink = getattr(arena, "_sink_handle", None)
        pos = 0
        while pos < n:
            gi, o = (off + pos) // g, (off + pos) % g
            take = min(g - o, n - pos)
            if sink is not None and self.drv.mapped(arena.base + gi * g) == sink:
                yield gi, o, take, "sink"
            else:
                yield gi, o, take, self.mem.get((arena.base, gi))
            pos += take

    def _read(self, arena, off, n):
        np = self.np
        out = np.empty(n, dtype=np.uint8)
        pos = 0
        for gi, o, take, blk in self._pieces(arena, off, n):
            if isinstance(blk, str):
                out[pos:pos + take] = 0 if self.fault == "no-sink" else 0xFF
            elif blk is None:
                out[pos:pos + take] = 0
            elif isinstance(blk, int):
                out[pos:pos + take] = blk
            else:
                out[pos:pos + take] = blk[o:o + take]
            pos += take
        return out

    def _sum(self, arena, off, n):
        tot = 0
        for gi, o, take, blk in self._pieces(arena, off, n):
            if isinstance(blk, str):
                tot += (0 if self.fault == "no-sink" else 0xFF) * take
            elif blk is None:
                pass
            elif isinstance(blk, int):
                tot += blk * take
            else:
                tot += int(blk[o:o + take].sum(dtype=self.np.int64))
        return tot

    def _lazy_hit(self):
        self.base_used += self.lazy_pending
        self.lazy_pending = 0

    def warmup(self, g):
        self._lazy_hit()

    def fill(self, arena, off, n, val):
        self._lazy_hit()
        if self.fault == "graph-wrong" and self.step_name == "graph_live" and off % arena.granularity == 4096:
            return                                              # the write after the re-map does not arrive
        np, g = self.np, arena.granularity
        for gi, o, take, blk in list(self._pieces(arena, off, n)):
            if isinstance(blk, str):
                continue                                        # a write into the replacement page is dropped (never reaches the shared page)
            key = (arena.base, gi)
            if o == 0 and take == g:
                self.mem[key] = int(val)
            else:
                cur = np.full(g, 0 if blk is None else blk, dtype=np.uint8) if not isinstance(blk, np.ndarray) else blk
                cur[o:o + take] = val
                self.mem[key] = cur

    def checksum(self, arena, off):
        return int(self._read(arena, off, 4096).astype(self.np.int64).sum())

    def read_chunk(self, arena, off):
        v = self._read(arena, off, arena.granularity)
        return int(v[0]) if bool((v == v[0]).all()) else -1

    def sync(self):
        pass

    def make_graph(self, arena, ranges):
        box = [[0] * len(ranges)]
        np = self.np

        def read():
            return [self._sum(arena, off, n) for off, n in ranges]

        def replay():
            if self.fault == "graph-stall":
                with self.drv.unmap_lock:                       # waits behind a running un-map: the graph is stopped by it
                    pass
            box[0] = read()
        replay()
        return replay, lambda: list(box[0])

    def pin_cycle(self, window_bytes):
        return {"window_mib": window_bytes / MIB, "runs": 2 if self.fault == "pin-runs2" else 1, "status": 0, "probe_ok": True, "t_pin_ms": 1.0, "t_unpin_ms": 0.5, "unpin_rc": 0}


class _Null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


# =====================================================================================================================================
# the runner
# =====================================================================================================================================
def summary_line(card: str, result: str, st: Dict[str, Any], failed: Optional[str]) -> str:
    m = st.get("m", {})
    nums = " ".join(f"{k}={v}" for k, v in m.items())
    return f"{TAG} SUMMARY card={card} result={result}" + (f" failed={failed}" if failed else "") + (f" {nums}" if nums else "")


def run_card(card: str, env: Any, say: Callable[[str], None], steps=None, xid_fn: Callable[[], int] = dmesg_xids, deadline_scale: float = 1.0,
             deadline_at: Optional[float] = None) -> str:
    """-> 'PASS' | 'FAIL' | 'XID' | 'TIMEOUT'. A FAIL ends THIS card (the arena is closed); an Xid or the total deadline ends the run.
    A SoftFail prints the same FAIL line but does NOT end the card: the step finished its work, the next step runs, and the FIRST
    soft step names the verdict at the end (result=FAIL) unless a hard error follows, which then wins."""
    st: Dict[str, Any] = {}
    steps = STEPS if steps is None else steps
    xid0 = xid_fn()

    def on_alarm(sig, frm):
        raise StepTimeout()
    signal.signal(signal.SIGALRM, on_alarm)
    result, failed = "PASS", None
    soft = None                                        # name of the FIRST SoftFail step (soft = the card continues)
    try:
        for name, secs, fn in steps:
            if deadline_at is not None and time.time() > deadline_at:
                say(f"{TAG} step={name} card={card} FAIL total time exceeded")
                result, failed = "TIMEOUT", name
                break
            if hasattr(env, "step_name"):
                env.step_name = name
            t0 = time.perf_counter()
            why, detail, soft_hit = None, "", False
            limit = max(1, int(round(secs * deadline_scale))) if deadline_scale < 1 else int(secs * deadline_scale)
            signal.alarm(limit)
            try:
                detail = fn(env, st)
            except SoftFail as exc:                    # before StepFail: SoftFail IS a StepFail; only the SOFT reading continues
                why, soft_hit = str(exc), True
            except StepFail as exc:
                why = str(exc)
            except StepTimeout:
                why = f"step longer than its deadline of {limit} s"
            except Exception as exc:  # noqa: BLE001
                fr = traceback.extract_tb(exc.__traceback__)[-1]
                why = f"{type(exc).__name__}: {exc} (at {os.path.basename(fr.filename)}:{fr.lineno} in {fr.name})"
            finally:
                signal.alarm(0)
            ms = (time.perf_counter() - t0) * 1e3
            xids = xid_fn() - xid0
            if xids > 0:
                say(f"{TAG} step={name} card={card} FAIL {xids} new Xid line(s) in dmesg (abort of ALL cards) (ms={ms:.0f})")
                result, failed = "XID", name
                break
            if why is None:
                say(f"{TAG} step={name} card={card} ok {detail} (ms={ms:.0f})")
            else:
                say(f"{TAG} step={name} card={card} FAIL {why} (ms={ms:.0f})")
                if soft_hit:
                    if soft is None:
                        soft = name                    # first soft FAIL names the verdict; the card continues
                else:
                    result, failed = "FAIL", name
                    break
    finally:
        arena = st.get("arena")
        if arena is not None:
            try:
                arena.close()
            except Exception as exc:  # noqa: BLE001
                say(f"{TAG} step=cleanup card={card} FAIL arena.close: {type(exc).__name__}: {exc}")
                if result == "PASS":
                    result, failed = "FAIL", "cleanup"
    if result == "PASS" and soft is not None:          # after finally: a hard cleanup FAIL (result != PASS) already wins
        result, failed = "FAIL", soft
    say(summary_line(card, result, st, failed))
    say(f"{TAG} CARD card={card} {'PASS' if result == 'PASS' else 'FAIL'}")
    return result


def _term(sig, frm):
    raise SystemExit(f"{TAG} RESULT FAIL interrupted by signal {sig} (own cleanup only)")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--kv-path", required=True, help="kv_vmm_backing.py (loaded by path; never an import of flliper)")
    ap.add_argument("--cards", default=DEFAULT_CARDS, help="name=BDF,... serial (default r3 then r4)")
    ap.add_argument("--profile", default="v100", choices=["v100", "3080"], help="3080: the rig driver, no BAR1 pin step")
    ap.add_argument("--dry-run", action="store_true", help="fake driver + CPU memory model, no GPU")
    ap.add_argument("--fault", default=None, choices=["no-vmm", "nvml-short", "no-sink", "leak", "xid", "graph-stall", "graph-wrong", "slow-commit", "few-sink", "drift", "pin-runs2", "hang"],
                    help="dry-run only: must turn the result into FAIL at its step")
    ap.add_argument("--no-final", action="store_true", help="no RESULT line (the wrapper aggregates the cards)")
    ap.add_argument("--max-used-mib", type=int, default=200)
    ap.add_argument("--fake-reserved-mib", type=int, default=551, help="dry-run only: the driver-reserved block of the fake card (not counted by the pre-flight)")
    ap.add_argument("--fake-foreign-mib", type=int, default=0, help="dry-run only: MiB another process holds on the fake card (pre-flight FAILs above --max-used-mib)")
    ap.add_argument("--fake-context-mib", type=int, default=0, help="dry-run only: MiB the fake env's own CUDA context takes once built (the pre-flight reads BEFORE it, so it must not count)")
    ap.add_argument("--fake-lazy-mib", type=int, default=0, help="dry-run only: MiB the fake torch side takes once, at its first fill / copy (lazy init); the warm-up must put it before the first reading")
    ap.add_argument("--preflight-only", action="store_true", help="only the pre-flight reading per card (pure NVML, no torch / CUDA import, no context, nothing allocated), then exit 0 / 1")
    ap.add_argument("--only", default=None, help="comma list of step names (default all)")
    ap.add_argument("--total-s", type=float, default=None, help="total time budget of this run (exit 124 when a step would start after it)")
    ap.add_argument("--deadline-scale", type=float, default=1.0, help="multiplies every step deadline (the tests use a small one to cut a hanging step)")
    a = ap.parse_args(argv)
    if a.fault and not a.dry_run:
        print(f"{TAG} RESULT FAIL --fault needs --dry-run")
        return EXIT_NOSTART
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGPIPE):
        signal.signal(s, _term)
    if a.dry_run:
        sys.setswitchinterval(1e-4)                              # the fake replay thread and the main thread share one GIL: keep its slices short
    cards = [tuple(x.split("=", 1)) for x in a.cards.split(",") if x]
    steps = [s for s in STEPS if not a.only or s[0] in a.only.split(",")]
    deadline_at = None if a.total_s is None else time.time() + a.total_s
    say = lambda m: print(m, flush=True)  # noqa: E731
    results: Dict[str, str] = {}
    for name, bdf in cards:
        try:
            # the pre-flight reads BEFORE the env exists: Real(...) opens the CUDA context (~311 MiB on a V100), which is OURS and no reason to refuse the card
            try:
                used = measure_before_context(bdf, a.dry_run, a.fake_foreign_mib)
                bad = (f"PREFLIGHT used={used:.0f} MiB (before context, NVML v2) limit={a.max_used_mib} FAIL: another process holds VRAM -- nothing touched"
                       if used > a.max_used_mib else None)
            except Exception as exc:  # noqa: BLE001
                bad = f"cannot read the used memory ({type(exc).__name__}: {exc}) -- nothing touched"
            if bad:
                say(f"{TAG} step=preflight card={name} FAIL {bad}")
                say(summary_line(name, "FAIL", {}, "preflight"))
                results[name] = "FAIL"
                continue
            say(f"{TAG} step=preflight card={name} ok PREFLIGHT used={used:.0f} MiB (before context, NVML v2) limit={a.max_used_mib} ok (driver-reserved memory not counted)")
            if a.preflight_only:
                results[name] = "PASS"
                continue
            env = make_env(a, bdf)
            try:                                                # information only, no limit: what our own context costs
                say(f"{TAG} info card={name} CONTEXT overhead={env.nvml_used_mib() - used:.0f} MiB (after context, no limit)")
            except Exception as exc:  # noqa: BLE001
                say(f"{TAG} info card={name} CONTEXT overhead unreadable ({type(exc).__name__}: {exc})")
            if a.fault == "hang":
                orig = steps[0]
                steps = [(orig[0], orig[1], lambda e, s, _o=orig[2]: (time.sleep(30), _o(e, s))[1])] + steps[1:]
            res = run_card(name, env, say, steps, xid_fn=env.dmesg, deadline_scale=a.deadline_scale, deadline_at=deadline_at)
        except SystemExit:
            raise
        except Exception as exc:  # noqa: BLE001
            say(f"{TAG} step=setup card={name} FAIL {type(exc).__name__}: {exc}")
            say(summary_line(name, "FAIL", {}, "setup"))
            res = "FAIL"
        results[name] = res
        if res in ("XID", "TIMEOUT"):
            break
    verdict = "XID" if "XID" in results.values() else "TIMEOUT" if "TIMEOUT" in results.values() else "PASS" if all(v == "PASS" for v in results.values()) else "FAIL"
    if not a.no_final:
        print(f"{TAG} RESULT {verdict}", flush=True)
    return {"PASS": EXIT_PASS, "FAIL": EXIT_FAIL, "XID": EXIT_XID, "TIMEOUT": EXIT_TIMEOUT}[verdict]


if __name__ == "__main__":
    sys.exit(main())
