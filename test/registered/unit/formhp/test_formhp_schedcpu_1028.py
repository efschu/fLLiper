# SPDX-License-Identifier: Apache-2.0
"""formhp-schedcpu-1028: the Form B host scheduler's per-round Python on the decode critical path. CPU only.

formb141 (66f9f8dbd, boot 1028_110132): FORMHP-SWAP-SUMMARY ``prewait=1264/4/1246:30.87/140.4`` -- the swap cascade computed
1264 plans in the decode round's length wait (mean 30.9 ms), the tick used 4 and planned the other 1246 AGAIN inline in the
pre-replay stretch (FORMHP-DSTEP ``v_tick`` max 34-93 ms), because the tick dropped every stored plan in the repair window
(1182 of 1243 jobs ``urgent=1``) or with a due KV-AHEAD ladder.

* fix A: the stored plan carries its key (repair window, held room, ladder victims) and is taken under the same key; the wait
  also plans when the tick would plan without the adapt gap (window / ladder).
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import time

import pytest

import test_formhp_hostrunde_1027 as hr
from flliper.srt import formhp_prewait as pw
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _clean_prewait(monkeypatch):
    # formhp-planasync-1028: the stored-plan keys are pinned on the plan computed IN the wait (A/B form); the same _take_pre
    # checks gate the plan thread's result (test_formhp_planasync_1028)
    monkeypatch.setenv("FLLIPER_FORMHP_PLAN_ASYNC", "0")
    pw.reset_for_tests()
    yield
    pw.reset_for_tests()


def _counting(d):
    n = {"compute": 0}

    def compute(unbounded):
        n["compute"] += 1
        return ([], {}, 0, 0, float("nan"), float("nan"))  # planned {}: _plan returns right after taking it

    d._plan_compute = compute
    return n


def _open_window(d, s=30.0):
    d._urgent_until = time.monotonic() + s


# -- fix A: the stored plan is used in the repair window -------------------------------------------------------------
def test_repair_window_tick_takes_the_stored_plan():
    d = hr._bare_driver()
    n = _counting(d)
    _open_window(d)
    assert d.urgent_now()
    assert d.prewait() and n["compute"] == 1
    d.ticks += 1
    d._plan()
    # before formhp-schedcpu-1028: compute == 2 (the tick dropped the stored plan as ``urgent`` and planned again)
    assert n["compute"] == 1 and d.prewait_stats["used"] == 1 and d.prewait_stats["stale"] == 0
    assert d.prewait_stats.get("used_hot") == 1


def test_window_opened_after_the_wait_replans():
    d = hr._bare_driver()
    n = _counting(d)
    assert not d.urgent_now()
    assert d.prewait() and n["compute"] == 1
    _open_window(d)  # a KV grow opened the repair window between the wait and the tick: the fresh blend differs
    d.ticks += 1
    d._plan()
    assert n["compute"] == 2 and d.prewait_stats["stale"] == 1 and d.prewait_stats["used"] == 0


def test_window_closed_after_the_wait_replans():
    d = hr._bare_driver()
    n = _counting(d)
    _open_window(d)
    assert d.prewait()
    d._urgent_until = 0.0
    d.ticks += 1
    d._plan()
    assert n["compute"] == 2 and d.prewait_stats["stale"] == 1


def test_room_change_replans():
    d = hr._bare_driver()
    n = _counting(d)
    d.room_held = False
    assert d.prewait()
    d.room_held = True  # a prefill chunk took the room: the plan is peers-only now
    d.ticks += 1
    d._plan()
    assert n["compute"] == 2 and d.prewait_stats["stale"] == 1


def test_ladder_victims_key_the_stored_plan():
    d = hr._bare_driver()
    n = _counting(d)
    vic = {"v": {3: [1, 2]}}
    d.executor.kv_ahead = lambda: vic["v"]
    d._ahead_due = (time.monotonic(), True)  # the ladder is due (cached by ahead_due)
    assert d.prewait() and n["compute"] == 1
    d.ticks += 1
    d._plan()
    assert n["compute"] == 1 and d.prewait_stats["used"] == 1  # same victims: taken
    assert d.prewait()
    vic["v"] = {3: [1, 4]}  # the prediction moved between the wait and the tick
    d.ticks += 1
    d._plan()
    assert n["compute"] == 3 and d.prewait_stats["stale"] == 1


def test_wait_plans_in_the_window_despite_the_adapt_gap():
    d = hr._bare_driver()
    n = _counting(d)
    d.settings = hr._settings(adapt_every=4)
    d._last_plan_tick = d.ticks
    assert not d.prewait() and n["compute"] == 0  # outside the window: the tick would not plan either
    _open_window(d)
    assert d.prewait() and n["compute"] == 1  # the tick plans at once in the window (_advance) -- so does the wait


def test_wait_plans_for_a_due_ladder_despite_the_adapt_gap():
    d = hr._bare_driver()
    n = _counting(d)
    d.settings = hr._settings(adapt_every=4)
    d._last_plan_tick = d.ticks
    d.executor.kv_ahead = lambda: {0: [1]}
    d._ahead_due = (time.monotonic(), True)
    assert d.prewait() and n["compute"] == 1


def test_urgent_stored_plan_equals_the_inline_urgent_plan():
    a, b = hr._bare_driver(hr._noisy_executor(11)), hr._bare_driver(hr._noisy_executor(11))
    _open_window(a)
    _open_window(b)
    inline = a._plan_compute(unbounded=False)
    assert b.prewait()
    b.ticks += 1
    pre = b._take_pre(unbounded=False)
    assert pre is not None and pre[0]
    assert hr._key(pre[0]) == hr._key(inline[0]) and pre[1] == inline[1] and pre[2:4] == inline[2:4]


def test_idle_push_never_takes_the_stored_plan():
    d = hr._bare_driver()
    n = _counting(d)
    _open_window(d)
    assert d.prewait()
    d.settings = hr._settings(idle_push=True)
    d._idle = True
    d.ticks += 1
    d._plan()
    assert n["compute"] == 2 and d.prewait_stats["stale"] == 1


# -- fix B: plan_lfu's take loop on the C++ batch reads field lists (no per-candidate objects) -----------------------------
def _prog_key(p):
    sw = p.swap
    return (int(p.layer), int(sw.promote), int(sw.demote), int(sw.promote_from), int(sw.demote_from), float(sw.gain),
            tuple(p.new_promote), tuple(p.new_demote), p.path)


@pytest.mark.parametrize("seed,ladder,sat", [(0, False, False), (1, True, False), (2, True, True), (3, False, True)])
def test_full_size_cpp_plan_equals_python_plan(seed, ladder, sat, monkeypatch):
    """48 x 512, 117 5090 slots: the C++ batch path (new take loop) == the Python rule, program for program, with the
    counters the job line prints (deferred, cap, saturation, ranked counts)."""
    import copy

    import numpy as np

    import bench_formhp_schedcpu_1028 as bench

    ex, vic = bench.world(seed)
    if ladder:
        ex.kv_ahead = lambda: vic
    ex.saturated = sat
    ex.peer_saturated = sat
    ex2 = copy.deepcopy(ex)
    if ladder:
        ex2.kv_ahead = lambda: vic
    busy = lambda *a: (np.ones(bench.L, bool), np.ones(bench.L, bool))  # noqa: E731
    ex._busy_layers = busy
    ex2._busy_layers = busy
    monkeypatch.setenv("FLLIPER_FORMHP_PLAN_CPP", "0")
    a = ex.plan_programs()
    monkeypatch.setenv("FLLIPER_FORMHP_PLAN_CPP", "1")
    b = ex2.plan_programs()
    assert a[0], "a full-size world plans work"
    assert [_prog_key(p) for p in a[0]] == [_prog_key(p) for p in b[0]]
    assert a[1] == b[1] and a[2] == b[2] and a[3] == b[3]
    assert dict(ex.gated) == dict(ex2.gated)
    assert (ex.saturated, ex.peer_saturated, ex.host_ranked, ex.peer_ranked, ex.last_ladder, ex.last_chains) == \
        (ex2.saturated, ex2.peer_saturated, ex2.host_ranked, ex2.peer_ranked, ex2.last_ladder, ex2.last_chains)


# -- fix C: ladder_pairs on arrays == the list form, edge cases included ---------------------------------------------------
@pytest.mark.parametrize("seed", range(60))
def test_ladder_pairs_np_equals_list_form(seed):
    import numpy as np

    import test_formhp_ladderfast_1027 as lf
    from flliper.srt import formhp_kv_elastic as ke

    rng = np.random.default_rng(1000 + seed)
    E = int(rng.choice([16, 64, 512]))
    tier = rng.choice([0, 1, 2, 3], size=E, p=[0.25, 0.25, 0.25, 0.25]).astype(np.uint8)
    heat = rng.gamma(0.6, 4.0, size=E)
    if seed % 3 == 0:
        heat = np.round(heat)  # many exact ties: the id / side tie-breaks decide
    if seed % 7 == 0:
        heat[rng.random(E) < 0.3] = 0.0
    host = np.nonzero(tier == 0)[0]
    if not host.size:
        return
    vic = rng.choice(host, size=int(rng.integers(1, host.size + 1)), replace=False).tolist()
    if seed % 4 == 1:
        vic += rng.choice(E, size=5).tolist()  # victims on other tiers are ignored
    if seed % 5 == 2:
        vic += vic[:2]  # duplicated victims: the list form decides
    gap = float(rng.choice([0.0, 0.5, 1.5, 4.0, -1.0]))
    got = ke.ladder_pairs(heat, tier, vic, min_gap=gap)
    want = ke._ladder_pairs_list(np.asarray(heat, np.float64), tier, vic, min_gap=gap)
    assert got == want
    assert got == lf._ladder_old(heat, tier, vic, min_gap=gap)
    assert all(type(x) is int for t in got for x in t)


def test_ladder_pairs_nan_and_empty_cases():
    import numpy as np

    from flliper.srt import formhp_kv_elastic as ke

    tier = np.array([0, 0, 1, 2, 3, 0], np.uint8)
    heat = np.array([9.0, np.nan, 0.5, 1.0, 3.0, 8.0])
    assert ke.ladder_pairs(heat, tier, [0, 1, 5]) == ke._ladder_pairs_list(heat, tier, [0, 1, 5])
    assert ke.ladder_pairs(heat, tier, []) == []
    assert ke.ladder_pairs(heat, np.array([0, 0, 3, 3, 3, 0], np.uint8), [0, 5]) == []  # no 3080 expert
    assert ke.ladder_pairs(np.array([9.0, 9, 0.5, 1, 3, 8]), tier, [0, 5]) == [(0, 2, 1), (5, 3, 2)]


# -- fix D: row_holders / _standby_of on arrays == the former loops ----------------------------------------------------------
def _row_holders_old(tier_row, cpu_row_row, holder):
    import numpy as np

    from flliper.srt import formhp_kv_elastic as ke

    cpu = np.nonzero(np.asarray(tier_row) == ke.TIER_CPU)[0]
    for e in cpu.tolist():
        r = int(cpu_row_row[e])
        if r >= 0:
            holder[r] = int(e)
    return holder


def _standby_of_old(self, l, tier_row, cpu_row_row, *, need_free=True):
    from flliper.srt import formhp_kv_elastic as ke

    n_rows = self._n_rows(l)
    ref = ke._referenced_rows(tier_row, cpu_row_row)
    hold = self.holder[l]
    standby = {e: r for r, e in hold.items() if r not in ref and 0 <= r < n_rows and tier_row[e] == ke.TIER_HOST}
    odd = ke._open_rows(self.store, l)
    if odd:
        standby = {e: r for e, r in standby.items() if r not in odd}
    if not need_free:
        return ref, standby, []
    resv = self._ahead_reserved.get(l, ())
    free = [r for r in range(n_rows)
            if r not in ref and r not in resv and not (r in hold and tier_row[hold[r]] == ke.TIER_HOST)]
    return ref, standby, free


def _kv_world(seed):
    import numpy as np

    rng = np.random.default_rng(seed)
    E, n_rows = 512, int(rng.integers(200, 420))
    tier = rng.choice([0, 1, 2, 3], size=E, p=[0.23, 0.25, 0.25, 0.27]).astype(np.uint8)
    rows = np.full(E, -1, np.int32)
    cpu = np.nonzero(tier == 3)[0]
    pick = rng.choice(n_rows + 40, size=cpu.size, replace=False)  # some rows beyond the store (stale)
    rows[cpu] = pick
    rows[cpu[rng.random(cpu.size) < 0.1]] = -1
    if seed % 3 == 0:
        rows[rng.choice(E, size=5)] = rng.integers(0, n_rows, size=5)  # rows also named by non-CPU experts / twice
    hold = {}
    for r in rng.choice(n_rows + 30, size=int(rng.integers(0, n_rows)), replace=False).tolist():
        hold[int(r) - (15 if seed % 4 == 0 else 0)] = int(rng.integers(0, E))  # negative / out-of-range rows too
    return rng, tier, rows, hold, n_rows


@pytest.mark.parametrize("seed", range(40))
def test_row_holders_equals_loop(seed):
    rng, tier, rows, hold, _n = _kv_world(seed)
    a, b = dict(hold), dict(hold)
    from flliper.srt import formhp_kv_elastic as ke

    ke.row_holders(tier, rows, a)
    _row_holders_old(tier, rows, b)
    assert a == b and list(a.items()) == list(b.items())  # same content AND insertion order
    assert all(type(k) is int and type(v) is int for k, v in a.items())


@pytest.mark.parametrize("seed", range(40))
@pytest.mark.parametrize("need_free", [True, False])
def test_standby_of_equals_loop(seed, need_free):
    from types import SimpleNamespace

    from flliper.srt import formhp_kv_elastic as ke

    rng, tier, rows, hold, n_rows = _kv_world(seed)
    odd = frozenset(rng.choice(n_rows, size=int(rng.integers(0, 6)), replace=False).tolist()) if seed % 2 else frozenset()
    resv = {0: set(rng.choice(n_rows, size=int(rng.integers(0, 8)), replace=False).tolist())} if seed % 3 else {}
    fake = SimpleNamespace(holder={0: hold}, store=SimpleNamespace(open_rows=lambda l: odd), _ahead_reserved=resv,
                           _n_rows=lambda l: n_rows)
    got = ke.HostKvElastic._standby_of(fake, 0, tier, rows, need_free=need_free)
    want = _standby_of_old(fake, 0, tier, rows, need_free=need_free)
    assert got[0] == want[0]
    assert got[1] == want[1] and list(got[1].items()) == list(want[1].items())
    assert got[2] == want[2]
    assert all(type(r) is int for r in got[2])


# -- fix A2: one _flip_ready (= one _spare_counts(CPU) pass) per plan, in the wait and in the tick --------------------------
@pytest.mark.parametrize("flip", [False, True])
def test_one_flip_read_per_plan(flip):
    d = hr._bare_driver(hr._noisy_executor(3))
    n = {"flip": 0}

    def flip_ready():
        n["flip"] += 1
        return flip

    d._flip_ready = flip_ready
    d._plan_ring = lambda caps, used: False
    d._ring_compute = lambda caps, used: []      # formhp-noinline-1107: the ring's moves come from the aux compute
    d.executor.plan_programs = lambda admit=None: ([], {}, 0, 0)  # the flip is read before the plan; planned {} ends _plan
    assert d.prewait()
    assert n["flip"] == 1  # before: 2 (_plan_compute + the _pre_flip re-read)
    assert d._pre_flip is flip
    n["flip"] = 0
    d._pre = None  # no stored plan: the tick plans inline
    d.ticks += 1
    d._plan()
    assert n["flip"] == 1  # before: 2 (_plan + _plan_compute)
    assert getattr(d, "_flip_hint", None) is None


# -- fix E: ChunkFit memoises the hull and the price per row count, bit-identical ------------------------------------------
@pytest.mark.parametrize("seed", range(20))
def test_chunk_fit_memo_equals_plain_fit_rows(seed):
    import numpy as np

    from flliper.srt import formhp_chunk_fit as cf

    MIB = cf.MIB
    rng = np.random.default_rng(seed)
    fit = cf.ChunkFit(16384, 64)
    for step in range(60):
        ev = rng.integers(0, 6)
        if ev == 0:
            r = int(rng.integers(cf.MIN_SAMPLE_ROWS, 16384))
            fit.note_demand(r, int((rng.uniform(300, 900) + rng.uniform(0.2, 0.35) * r) * MIB))
        elif ev == 1:
            fit.sample = (int(rng.integers(512, 16384)), int(rng.integers(500, 6000)) * MIB)
        elif ev == 2:
            fit.demand_mib_per_row = float(rng.uniform(0.1, 0.5))
        hull = fit.demand_fit()
        assert hull == cf.demand_hull([(r, g / MIB) for r, g in fit.demand_points])
        avail = int(rng.integers(200, 24000)) * MIB
        want = cf.fit_rows(fit.cap, avail, fit.page, fit.sample, mib_per_row=fit.demand_mib_per_row, fit=hull)
        got = cf.fit_rows(fit.cap, avail, fit.page, fit.sample, mib_per_row=fit.demand_mib_per_row, fit=hull,
                          need=fit._need_fn(hull))
        assert got == want
        fit._avail = avail
        held = int(rng.integers(0, 4000)) * MIB
        assert fit._fit_without(held) == cf.fit_rows(fit.cap, max(0, avail - held), fit.page, fit.sample,
                                                     mib_per_row=fit.demand_mib_per_row, fit=hull)


def test_chunk_fit_memo_drops_on_every_input(monkeypatch):
    from flliper.srt import formhp_chunk_fit as cf

    fit = cf.ChunkFit(16384, 64)
    fit.sample = (4096, 2000 * cf.MIB)
    n1 = fit._need_fn(None)
    v1 = n1(8192)
    assert fit._need_memo == {8192: v1}
    assert fit._need_fn(None)(8192) == v1 and len(fit._need_memo) == 1  # same inputs: kept
    fit.sample = (4096, 2500 * cf.MIB)
    assert fit._need_fn(None)(8192) != v1 and len(fit._need_memo) == 1  # new sample: dropped, re-priced
    fit.demand_mib_per_row = 0.4
    fit._need_fn(None)
    assert fit._need_memo == {}
    fit._need_fn(None)(64)
    monkeypatch.setenv("FLLIPER_FORMHP_COLD_STREAM_WAVE", "7")  # a price env changed: dropped
    fit._need_fn(None)
    assert fit._need_memo == {}
    fit._need_fn(None)(64)
    monkeypatch.setattr(cf, "ring_bytes", lambda rows: 123 * cf.MIB)  # the module's ring price replaced: dropped and used
    n = fit._need_fn(None)
    assert fit._need_memo == {}
    assert n(64) == cf.effective_need_bytes(64, fit.sample, cf._PLAN_DEFAULT, 0.4, cf.ring_bytes, None)
    fit.note_demand(4096, 1500 * cf.MIB)
    fit.note_demand(8192, 2600 * cf.MIB)
    h = fit.demand_fit()
    assert h is not None and fit.demand_fit() is h  # same points: the stored hull
    fit.note_demand(12288, 3700 * cf.MIB)
    assert fit.demand_fit() != h
