# SPDX-License-Identifier: Apache-2.0
"""formhp-roundside-ondemand-1105 + formhp-hicache16-1105 + formhp-releasescan-1105 (order A4). CPU only.

Pinned:
  * SideWorker ON DEMAND: no wake per round boundary when no job's state part changed; a job runs on kick(), on a changed state part,
    or at its period (floored at MIN_PERIOD, 20 ms); thread CPU per job (time.thread_time) -> FEATURE-EFFECT round-side-cpu with
    side_cpu_pct_<job>, HARM above 2 % (mutant "a job burns CPU" -> HARM);
  * ACCEPTANCE: the side thread's total CPU < 2 % at bs1 (~40 boundaries/s) and bs6 (~20/s) with the production job set (B's mem 50 ms,
    trim / eplan / rpump at the floor, handback-ec relook 50 ms) -- mutant "old 5-ms poll + wake per boundary" measured as the reference;
  * under KVSTREAM no kv-floor job exists (a pre-plan one is unregistered by the stage tick);
  * hicache kernel gate: a multiple of 16 B (the int8_g64 row, 528 B) is accepted, 520 B refused; the 16-B tail form's lane / package
    plan covers every package of the element exactly once (emulated for the kernel's kNumThreads), the 128-B form unchanged;
  * release scan: the cached reserve-row walk gives the same candidates and committed bytes as the full walk (random rows), and reads
    each row's bytes once.
"""
from __future__ import annotations

import importlib.util
import os
import random
import threading
import time
import types
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_kvstream as ks  # noqa: E402
from flliper.srt import formhp_kvstream_stage as kss  # noqa: E402
from flliper.srt import formhp_round_side as rs  # noqa: E402
from flliper.srt import formhp_roundgap as rg  # noqa: E402
from flliper.srt.pdflip import d_seat_vram as V  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=25, suite="base-a-test-cpu")


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_a4_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


KV = _sibling("test_formhp_kv_elastic_1026")


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    for e in (rs.ENV, rs.MIN_PERIOD_ENV):
        monkeypatch.delenv(e, raising=False)
    for m in (rs, rg, fe, kss):
        m.reset_for_tests()
    yield
    for m in (rs, rg, fe, kss):
        m.reset_for_tests()


def _until(cond, timeout=3.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.002)
    return False


class _Sched:
    pass


# ------------------------------------------------------------------------------------------------ on demand
def test_no_wake_per_boundary_without_a_changed_state_part():
    part = ("same",)
    rs.register("st", lambda st: None, lambda r: None, state_fn=lambda s: part)
    assert _until(lambda: rs.stats()["st"]["ticks"] >= 1)
    w = rs.worker()
    time.sleep(0.05)
    loops0, ticks0 = w.loops, rs.stats()["st"]["ticks"]
    for _ in range(200):
        rs.round_boundary(_Sched())
    time.sleep(0.05)
    assert rs.stats()["st"]["ticks"] - ticks0 <= 1          # the part never changed: the job is not run per boundary
    assert w.loops - loops0 <= 2                            # and the thread is not woken per boundary


def test_changed_state_part_and_kick_run_the_job():
    box = {"p": object()}
    rs.register("st", lambda st: None, lambda r: None, state_fn=lambda s: box["p"])
    assert _until(lambda: rs.stats()["st"]["ticks"] >= 1)
    rs.round_boundary(_Sched())
    _until(lambda: rs.stats()["st"]["ticks"] >= 2)
    t1 = rs.stats()["st"]["ticks"]
    box["p"] = object()                                     # the part changed
    rs.round_boundary(_Sched())
    assert _until(lambda: rs.stats()["st"]["ticks"] > t1)
    t2 = rs.stats()["st"]["ticks"]
    rs.kick("st")
    assert _until(lambda: rs.stats()["st"]["ticks"] > t2)


def test_period_is_floored():
    rs.register("fast", lambda st: None, lambda r: None, 0.002)
    assert rs.stats()["fast"]["period_s"] == pytest.approx(0.02)
    time.sleep(0.5)
    assert rs.stats()["fast"]["ticks"] <= 30               # <= 0.5 s / 20 ms + slack (the old form: 100 at 5 ms, + boundaries)


def _production_jobs():
    """The live job set's shapes (B3 / A2c): idle ticks are a clock read and a deque pop each."""
    q = []
    rs.register("mem", lambda st: (time.monotonic(), None)[1], lambda r: None, 0.05)
    rs.register("trim", lambda st: None, lambda r: None, 0.005)
    rs.register("eplan", lambda st: None, lambda r: None, 0.002)
    rs.register("rpump", lambda st: None, lambda r: None, 0.002)
    rs.register("handback-ec", lambda st: (q.pop() if q else None), lambda r: None, 0.05)


def _side_cpu_pct(rate_hz, seconds=3.0):
    _production_jobs()
    w = rs.worker()
    time.sleep(0.05)
    c0 = w.thread_cpu_s
    t0 = time.monotonic()
    n = int(rate_hz * seconds)
    for _ in range(n):
        rs.round_boundary(_Sched())
        time.sleep(1.0 / rate_hz)
    rs.kick()                      # one last look stamps the thread's CPU
    time.sleep(0.02)
    wall = time.monotonic() - t0
    return 100.0 * (w.thread_cpu_s - c0) / wall


@pytest.mark.parametrize("rate_hz", [40, 20])
def test_side_thread_cpu_under_two_percent(rate_hz, capsys):
    pct = _side_cpu_pct(rate_hz)
    with capsys.disabled():
        print(f"\nA4 side thread CPU at {rate_hz} boundaries/s: {pct:.3f} % (whole thread: loop + jobs)")
    assert pct < 2.0, pct


def test_fe_harm_when_a_job_burns_cpu(monkeypatch):
    t = {"now": 0.0}
    monkeypatch.setattr(fe, "_clock", lambda: t["now"])
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT_WINDOW_S", "1")

    def burn(st):
        e = time.thread_time() + 0.004
        while time.thread_time() < e:
            pass
    rs.register("burner", burn, lambda r: None, 0.02)
    rs.cpu_effect(now=0.0)
    time.sleep(0.6)
    rs.cpu_effect(now=0.6)
    t["now"] = 5.0
    lines = [ln for ln in fe.tick() if f"name={rs.FE_CPU}" in ln]
    assert lines and "verdict=HARM" in lines[0] and "side_cpu_pct_burner=" in lines[0], lines


def test_fe_ok_when_idle(monkeypatch):
    t = {"now": 0.0}
    monkeypatch.setattr(fe, "_clock", lambda: t["now"])
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT_WINDOW_S", "1")
    rs.register("idle", lambda st: None, lambda r: None, 0.05)
    rs.cpu_effect(now=0.0)
    time.sleep(0.3)
    rs.cpu_effect(now=0.3)
    t["now"] = 5.0
    lines = [ln for ln in fe.tick() if f"name={rs.FE_CPU}" in ln]
    assert lines and "verdict=OK" in lines[0], lines


# ------------------------------------------------------------------------------------------------ KVSTREAM: no kv-floor job
def test_kv_floor_job_is_unregistered_under_kvstream(monkeypatch):
    # formhp-kv-stage-lean-1111: the FIXED-top form unregisters the kv-floor job; the lean stage (default) keeps it -- pin the fallback
    monkeypatch.setenv(kss.LEAN_ENV, "0")
    kss.reset_for_tests()
    monkeypatch.setattr(ks, "_PLAN", object())
    ke.set_boot_tokens(None)
    w = KV._world()
    ke.install(w.ex)
    try:
        monkeypatch.setattr(V, "_engage_kv_cap", lambda alloc, tokens, page: tokens)
        monkeypatch.setattr(ke, "resolved_stage_tokens", lambda env=None: (1000, 2000, 4000, 7000))
        rs.register("kv-floor", lambda st: None, lambda r: None, state_fn=lambda s: None)   # a pre-plan registration
        s = KV._sched(running_tokens=(500,))
        ke.scheduler_tick(s)
        ke.scheduler_tick(s)
        assert "kv-floor" not in rs.stats()
    finally:
        ke.install(None)


# ------------------------------------------------------------------------------------------------ hicache kernel: 16-B elements
def test_kernel_gate_accepts_multiples_of_16(monkeypatch):
    from flliper.jit_kernel import hicache as H

    built = []
    monkeypatch.setattr(H, "_jit_hicache_module", lambda **kw: built.append(kw) or object())
    assert H.can_use_hicache_jit_kernel(element_size=528) is True     # the int8_g64 row
    assert H.can_use_hicache_jit_kernel(element_size=1024) is True
    assert H.can_use_hicache_jit_kernel(element_size=520) is False    # not a multiple of 16 B
    assert [kw["element_size"] for kw in built] == [528, 1024]


@pytest.mark.parametrize("elem", [528, 144, 16, 1040, 1024, 2048])
@pytest.mark.parametrize("unroll", [1, 2, 4])
def test_tail_form_covers_every_package_once(elem, unroll):
    """Emulates hicache.cuh load_vec/store_vec: worker = kNumThreads lanes; 128-B form: kBytes/128 loops of (128/kNumThreads)-B packages;
    16-B tail form: ceil(kBytes/16 / kNumThreads) loops of 16-B packages, guarded j < kBytes/16."""
    nthreads = 32 // unroll
    cover = [0] * elem
    if elem % 128 == 0:
        pkg = 128 // nthreads
        for lane in range(nthreads):
            for i in range(elem // 128):
                j = i * nthreads + lane
                for b in range(j * pkg, (j + 1) * pkg):
                    cover[b] += 1
    else:
        pk = elem // 16
        loops = (pk + nthreads - 1) // nthreads
        assert loops * 16 <= 1024    # per-thread storage stays small (H47)
        for lane in range(nthreads):
            for i in range(loops):
                j = i * nthreads + lane
                if j < pk:
                    for b in range(j * 16, (j + 1) * 16):
                        cover[b] += 1
    assert cover == [1] * elem


def test_kernel_source_keeps_the_128_form_and_adds_the_guarded_tail():
    src = (Path(ke.__file__).resolve().parents[1] / "jit_kernel" / "csrc" / "kvcacheio" / "hicache.cuh").read_text()
    assert "if constexpr (kBytes % 128 == 0)" in src and "if (j < kPkgs)" in src and "kTail16Loops" in src


# ------------------------------------------------------------------------------------------------ release scan
class _Row:
    def __init__(self, nb, reserve, filled):
        self.gu = torch.empty(nb // 2, dtype=torch.uint8)
        self.down = torch.empty(nb - nb // 2, dtype=torch.uint8)
        self._reserve, self._filled = reserve, filled


def _reference(ex, cpu, t, hs):
    """The pre-A4 walk (every row, _row_bytes per filled reserve row), on a copy of _row_seen."""
    seen_map = dict(ex._row_seen)
    cand, committed = [], 0
    for l in range(ex.L):
        rows = cpu.get(l) or []
        tier_row, _s, cpu_row_row = ex._rows(l)
        ref = ke._referenced_rows(tier_row, cpu_row_row)
        for r, e in enumerate(rows):
            key = (l, r)
            if not (getattr(e, "_reserve", False) and getattr(e, "_filled", False)):
                seen_map.pop(key, None)
                continue
            nb = ke._row_bytes(e)
            committed += nb
            if r in ref:
                seen_map[key] = t
                continue
            seen = seen_map.setdefault(key, t)
            if t - seen >= hs:
                cand.append((l, r, nb))
    return cand, committed


def test_release_scan_same_candidates_with_the_cached_walk(monkeypatch):
    rnd = random.Random(1105)
    w = KV._world(L=6)
    ex = w.ex
    cpu = {l: [_Row(rnd.choice((64, 128, 4096)), rnd.random() < 0.4, rnd.random() < 0.7) for _ in range(40)] for l in range(6)}
    w.store.cpu = cpu
    ex.store.cpu = cpu
    ex.store.release_cpu_row = lambda *a, **k: None
    monkeypatch.setattr(ex, "_ahead_protected", lambda: set())
    monkeypatch.setattr(ex, "_release_skip", lambda: "")
    got = []
    monkeypatch.setattr(ex, "_release_rows", lambda rel, cand, committed, hs, rep: got.append((list(cand), committed)) or rep)
    reads = {"n": 0}
    real = ke._row_bytes
    monkeypatch.setattr(ke, "_row_bytes", lambda e: reads.__setitem__("n", reads["n"] + 1) or real(e))
    ex.release_reserve(now=100.0, hold_s=1.0, every_s=0.0)        # first sight of every row
    n_filled = sum(1 for l in cpu for e in cpu[l] if e._reserve and e._filled)
    want = _reference(ex, cpu, 102.0, 1.0)
    reads["n"] = 0
    ex.release_reserve(now=102.0, hold_s=1.0, every_s=0.0)
    assert got and got[-1] == want
    assert reads["n"] == 0 or reads["n"] < n_filled              # bytes read once per row object (cached from the first pass)


def test_mutant_wake_per_boundary_is_seen(monkeypatch):
    """Mutant: publish_state wakes on every boundary again (the 230cv form) -- the loop count the test above bounds goes up."""
    def old_publish(self, state):
        self._state_ref[0] = state
        self._wake.set()
    monkeypatch.setattr(rs.SideWorker, "publish_state", old_publish)
    part = ("same",)
    rs.register("st", lambda st: None, lambda r: None, state_fn=lambda s: part)
    assert _until(lambda: rs.stats()["st"]["ticks"] >= 1)
    w = rs.worker()
    time.sleep(0.05)
    loops0 = w.loops
    for _ in range(200):
        rs.round_boundary(_Sched())
        time.sleep(0.0005)
    time.sleep(0.05)
    assert w.loops - loops0 > 2


# ------------------------------------------------------------------------------------------------ the L2 load-back of an int8_g64 streamed pool
def _hc():
    spec = importlib.util.spec_from_file_location("_a4_hc", Path(__file__).parents[1] / "mem_cache" / "test_arena_hostcopy_async_1102.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def hc_state(monkeypatch):
    from flliper.srt.mem_cache.pool_host import arena_pool as ap

    for k in ("load", "disk", "save"):
        ap._HOSTCOPY[k] = None
    ap._HOSTCOPY["verified"].clear()
    saved = dict(ap._GATHER_BUNDLE)
    monkeypatch.delenv("FLLIPER_FORMHP_ARENA_HOSTCOPY_BUNDLE", raising=False)
    yield ap
    ap._GATHER_BUNDLE.clear()
    ap._GATHER_BUNDLE.update(saved)


def test_int8_row_warms_the_bundle_and_the_load_takes_the_pointer_kernel(monkeypatch, hc_state):
    """230cv: PDFLIP-ARENA-GATHER JIT warm-up cell=528B ok=False -> bundle off -> _hostcopy_ready None -> the L2 load-back of the streamed
    int8_g64 pool ran as a host memcpy in the scheduler thread (5.6 s, FE r1_hostcopy HARM). Now the 528-B element is accepted at the warm-up."""
    from flliper.jit_kernel import hicache as H

    ap = hc_state
    monkeypatch.setattr(H, "_jit_hicache_module", lambda **kw: object())
    ap._GATHER_BUNDLE["ok"] = None
    assert ap._warm_gather_kernel(528) is True and ap._GATHER_BUNDLE["ok"] is not False


def test_mutant_old_128_gate_turns_the_bundle_off(monkeypatch, hc_state):
    ap = hc_state
    from flliper.jit_kernel import hicache as H

    monkeypatch.setattr(H, "_jit_hicache_module", lambda **kw: object())
    real = H.can_use_hicache_jit_kernel
    monkeypatch.setattr(H, "can_use_hicache_jit_kernel", lambda *, element_size, **kw: element_size % 128 == 0 and real(element_size=element_size, **kw))
    ap._GATHER_BUNDLE["ok"] = None
    assert ap._warm_gather_kernel(528) is False and ap._GATHER_BUNDLE["ok"] is False   # the 230cv state


def test_int8_row_load_is_bit_identical_and_only_enqueued(monkeypatch, hc_state):
    """The int8_g64 geometry (head_num 1 x 528 B uint8, 12 layers, 64 tokens a page): bytes equal to the torch page load (pointer kernel
    replayed on the CPU), and at the 230cv size (4551 pages = 291k tokens) the scheduler thread only plans and enqueues."""
    ap = hc_state
    hc = _hc()
    P, L, Hn, D = 64, 12, 1, 528
    pool, cell = hc._pool(P, L, Hn, D, torch.uint8, slots=8)
    assert cell == 528
    rows = 8 * P
    dp = hc._streamed(rows, L, Hn, D, torch.uint8)
    ref = hc._clone(dp)
    slots = torch.tensor([5, 1, 7, 0], dtype=torch.int64)
    didx = torch.randperm(rows)[: slots.numel() * P]
    monkeypatch.setenv("FLLIPER_FORMHP_ARENA_HOSTCOPY_BUNDLE", "0")
    ap.ArenaMHAHostPool._load_pages_all_layers(pool, ref, slots, didx)
    monkeypatch.delenv("FLLIPER_FORMHP_ARENA_HOSTCOPY_BUNDLE")
    n = []
    hc._emulate(monkeypatch, n)
    ap.ArenaMHAHostPool._load_pages_all_layers(pool, dp, slots, didx)
    assert n == [slots.numel() * P], n
    for l in range(L):
        assert torch.equal(dp.k_buffer[l], ref.k_buffer[l]) and torch.equal(dp.v_buffer[l], ref.v_buffer[l]), l
    # 230cv's load: 4551 pages -- the plan and the launches only (counting no-op kernel, pre-verified form, no bytes behind the rows)
    pages = 4551
    pool2, cell2 = hc._pool(P, L, Hn, D, torch.uint8, slots=1)
    dp2 = hc._sp([torch.zeros((1, Hn, D), dtype=torch.uint8) for _ in range(L)], [torch.zeros((1, Hn, D), dtype=torch.uint8) for _ in range(L)], cell2)
    ap._HOSTCOPY["verified"].add(("load", P, P, L, cell2, pool2._page_bytes))
    cnt = []
    monkeypatch.setattr(ap, "_HOSTCOPY_LAUNCH", lambda pd, idd, ps, isr, *a: cnt.append(int(idd.numel())), raising=False)
    t0 = time.perf_counter()
    ap.ArenaMHAHostPool._load_pages_all_layers(pool2, dp2, torch.arange(pages, dtype=torch.int64), torch.arange(pages * P, dtype=torch.int64))
    ms = (time.perf_counter() - t0) * 1e3
    print(f"\nA4 L2 load-back 4551 pages x 64 tokens x 12 layers (int8_g64): scheduler thread {ms:.1f} ms (230cv torch path: 5528 ms)")
    assert sum(cnt) == pages * P and ms < 100.0, (ms, len(cnt))
