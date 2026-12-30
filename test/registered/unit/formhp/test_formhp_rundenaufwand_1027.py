# SPDX-License-Identifier: Apache-2.0
"""formhp-rundenaufwand-1027: the Form B decode round's host work. CPU only.

* the captured window's drain feeds its [L, E] heat in ONE call per consumer (``ExecutorObserver.counts_all`` ->
  ``HeatRecorder.add_all`` / ``TierCostRecorder.on_rows`` / ``CascadeExecutor.observe_rows``; the round collector's
  ``record_layers``) -- state identical to the per-layer calls it replaces (FORMHP-DSTEP v_drain ~2 ms per round);
* the heat dump's payload via ``ndarray.tolist`` (same floats);
* FORMHP-DSTEP carries the scheduler thread's CPU per round and per mark, its schedstat run / run-queue / blocked split
  and the other Python threads' CPU (the GIL / run-queue question of the host-bound round).
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from flliper.srt import formhp_dstep as ds
from flliper.srt import formhp_graph_window as gw
from flliper.srt import formhp_tier_cost as tc
from flliper.srt.formhp_construct import ExecutorObserver
from flliper.srt.formhp_instruments import FormhpInstrumentsError, FormhpRoundCollector
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2
from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.srt.layers.moe.formhp_swaps import TierTables
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="stage-a-test-cpu")

L, E = 6, 16
CAP = {TIER_HOST: 4, TIER_PEER1: 4, TIER_PEER2: 4, TIER_CPU: 4}


class _ConstClock:
    def __init__(self, t=100.0):
        self.t = t

    def __call__(self):
        return self.t


def _settings(**kw):
    base = sc.CascadeSettings(background=False, summary_every_s=0.0, slots_per_peer=8, tune_every_s=0.0)
    return dataclasses.replace(base, **kw)


def _executor(settings, clock):
    tabs = TierTables.initial(L, E, CAP)
    return sc.CascadeExecutor(tabs, settings.executor_config(settings.class_pairs()), settings, top_k=2, clock=clock)


def _drains(seed=0, n=5, prompt_at=None):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        m = rng.integers(0, 4, size=(L, E)).astype(np.int32)
        m[1, :] = 0  # an empty layer
        if prompt_at is not None and i == prompt_at:
            m[2, :] = 5000  # far above any decode window: the prompt branch (cosine blend)
        out.append(m)
    return out


def _state(ex):
    tn = ex.tuner
    return {
        "heat": ex.heat.copy(), "block": ex.block.copy(), "since_move": ex.since_move.copy(),
        "exposure_s": ex.exposure_s.copy(), "since": ex.since.copy(), "win": ex.win.copy(), "obs": ex.obs.copy(),
        "t_prev": ex._t_prev.copy(), "tier_lookups": dict(ex.tier_lookups), "seeds": ex.seeds,
        "decode_lookups": getattr(tn, "decode_lookups", None), "decode_windows": getattr(tn, "decode_windows", None),
    }


def _assert_same(a, b):
    assert a.keys() == b.keys()
    for k in a:
        if isinstance(a[k], np.ndarray):
            np.testing.assert_array_equal(a[k], b[k], err_msg=k)
        else:
            assert a[k] == b[k], k


@pytest.mark.parametrize("policy,prompt_at", [("decayed_lfu", None), ("decayed_lfu", 3), ("rate", None)])
def test_observe_rows_equals_observe_row_per_layer_in_order(policy, prompt_at):
    s = _settings(policy=policy)
    ca, cb = _ConstClock(), _ConstClock()
    a, b = _executor(s, ca), _executor(s, cb)
    for i, m in enumerate(_drains(prompt_at=prompt_at)):
        ca.t = cb.t = 100.0 + 0.03 * i  # one clock value per drain (the rows are the same captured window)
        for l in range(L):
            a.observe_row(l, m[l])
        b.observe_rows(m)
    if prompt_at is not None and s.lfu:
        assert a.seeds > 0  # the prompt branch ran
    _assert_same(_state(a), _state(b))


def test_observe_rows_takes_a_shorter_matrix_and_a_vector_falls_back():
    s = _settings()
    a, b = _executor(s, _ConstClock()), _executor(s, _ConstClock())
    m = _drains(n=1)[0][:3, :10]
    for l in range(3):
        a.observe_row(l, m[l])
    b.observe_rows(m)
    _assert_same(_state(a), _state(b))


def test_heat_recorder_add_all_and_payload_match_the_per_layer_path(tmp_path):
    a = sc.HeatRecorder(L, E, path=str(tmp_path / "a.json"))
    b = sc.HeatRecorder(L, E, path=str(tmp_path / "b.json"))
    for m in _drains(n=3):
        for l in range(L):
            a.add(l, torch.from_numpy(m[l]))
        b.add_all(torch.from_numpy(m))
    np.testing.assert_array_equal(a.counts, b.counts)
    pay = b.payload()
    v = b.counts + b.tie
    assert pay == {str(l): [float(x) for x in v[l]] for l in range(L)}  # the old comprehension's values
    assert all(type(x) is float for x in pay["0"])


def _tier_cost(tmp_path):
    return tc.TierCostRecorder("k", layers=L, top_k=8, max_decode_rows=8, every=2, path=str(tmp_path / "tc.json"),
                               emit=lambda *_: None)


def _tc_state(r):
    return {"n": r._n.copy(), "dc": r._dc.copy(), "pc": r._pc.copy(), "dp": r._dp.copy(), "pp": r._pp.copy(),
            "round": r._round, "sample": r._sample, "hist": dict(r.rows_hist), "hd": list(r._host_d),
            "hp": list(r._host_p)}


def test_tier_cost_on_rows_equals_on_row_per_layer(tmp_path):
    a, b = _tier_cost(tmp_path), _tier_cost(tmp_path)
    tiers = np.asarray(TierTables.initial(L, E, CAP).tier_of)
    drains = _drains(n=6)
    drains[2][0, :] = 0  # an empty layer 0: that round is not sampled
    for m in drains:
        for l in range(L):
            a.on_row(l, m[l], tiers[l])
        b.on_rows(m, tiers)
    sa, sb = _tc_state(a), _tc_state(b)
    for k in sa:
        if isinstance(sa[k], np.ndarray):
            np.testing.assert_array_equal(sa[k], sb[k], err_msg=k)
        else:
            assert sa[k] == sb[k], k
    assert sa["n"].sum() > 0  # some rounds were sampled


def test_executor_observer_counts_all_equals_counts_per_layer(tmp_path):
    s = _settings()
    ca, cb = _ConstClock(), _ConstClock()
    ea, eb = _executor(s, ca), _executor(s, cb)
    ra, rb = sc.HeatRecorder(L, E), sc.HeatRecorder(L, E)
    ta, tb = _tier_cost(tmp_path), _tier_cost(tmp_path)
    oa, ob = ExecutorObserver(ea, E, ra, tier_cost=ta), ExecutorObserver(eb, E, rb, tier_cost=tb)
    for i, m in enumerate(_drains(n=4)):
        ca.t = cb.t = 50.0 + i
        heat = torch.from_numpy(m)
        for l in range(L):
            oa.counts(l, heat[l])
        ob.counts_all(heat)
    _assert_same(_state(ea), _state(eb))
    np.testing.assert_array_equal(ra.counts, rb.counts)
    np.testing.assert_array_equal(ta._n, tb._n)


def test_executor_observer_counts_all_feeds_a_dict_only_executor():
    got = {}
    ex = type("Ex", (), {"observe_counts": lambda self, layer, c: got.update({layer: c})})()
    ExecutorObserver(ex, 6).counts_all(torch.tensor([[0, 3, 0, 1, 0, 0], [2, 0, 0, 0, 0, 1]]))
    assert got == {0: {1: 3, 3: 1}, 1: {0: 2, 5: 1}}


def test_collector_record_layers_equals_record_layer():
    colds, thr = [3, 0, 9, 4, 12, 1], 4
    a, b = FormhpRoundCollector(layers=6), FormhpRoundCollector(layers=6)
    a.start_round(7)
    b.start_round(7)
    for l, c in enumerate(colds):
        a.record_layer(l, c, door_wait_ms=None, xchg_wait_ms=None, overflow=c > thr)
    b.record_layers(colds, overflow_threshold=thr)
    assert a.finish_round() == b.finish_round()
    with pytest.raises(FormhpInstrumentsError):
        b.record_layers(colds)  # no open round
    b.start_round(8)
    with pytest.raises(FormhpInstrumentsError):
        b.record_layers([1, -1])
    c = FormhpRoundCollector(layers=6)
    c.start_round(1)
    with pytest.raises(FormhpInstrumentsError):
        c.record_layers([0] * 7)


def _fake_runtime(snap, collector, observe):
    stats = SimpleNamespace(read=lambda force=False: snap)
    rt = SimpleNamespace(collector=collector, observe=observe, _cursor=SimpleNamespace(round=5), overflow_threshold=4,
                         swap_bytes_source=None, exchange=SimpleNamespace(), tier_map=None)
    return SimpleNamespace(stats=stats, rt=rt, errors=[], _door_late_seen=0)


def test_graph_drain_uses_the_matrix_path_and_keeps_the_round_line():
    m = _drains(n=1)[0]
    snap = {"err": 0, "cold": [3, 0, 9, 4, 12, 1], "state": [5, 0, 0, 0, 0, 0, 0, 0], "heat": torch.from_numpy(m)}
    calls = []
    obs = SimpleNamespace(counts_all=lambda heat, rnd=None: calls.append(("all", tuple(heat.shape))),
                          counts=lambda l, row: calls.append(("one", l)))
    col_new, col_old = FormhpRoundCollector(layers=6), FormhpRoundCollector(layers=6)
    gw.FormhpGraphRuntime.drain(_fake_runtime(snap, col_new, obs))
    assert calls == [("all", (L, E))]
    # the per-layer reference (a collector without record_layers, an observer without counts_all)
    old_col = SimpleNamespace(start_round=col_old.start_round, record_layer=col_old.record_layer,
                              record_swap_bytes=col_old.record_swap_bytes, finish_round=col_old.finish_round)
    calls.clear()
    obs_old = SimpleNamespace(counts=lambda l, row: calls.append(("one", l)))
    gw.FormhpGraphRuntime.drain(_fake_runtime(snap, old_col, obs_old))
    assert calls == [("one", l) for l in range(L)]
    assert col_new._cold == col_old._cold and col_new._overflow == col_old._overflow == [2, 4]


def test_graph_drain_still_raises_on_an_abort_before_feeding():
    snap = {"err": 0, "cold": [0] * 6, "state": [5, 0x0101 << 48, 0, 0, 0, 0, 0, 0], "heat": torch.zeros(L, E)}
    obs = SimpleNamespace(counts_all=lambda heat, rnd=None: pytest.fail("fed after an abort"))
    fake = _fake_runtime(snap, None, obs)
    fake._abort_names_a_dead_peer = lambda abort: None
    with pytest.raises(gw.FormhpGraphWindowAborted):
        gw.FormhpGraphRuntime.drain(fake)


# ---------------------------------------------------------------------------------------------------------------------
# FORMHP-DSTEP: CPU, schedstat, thread census
# ---------------------------------------------------------------------------------------------------------------------
class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def step(self, ms):
        self.t += ms / 1000.0


def test_dstep_reports_cpu_per_round_and_per_mark():
    wall, cpu = _Clock(), _Clock()
    lines = []
    d = ds.FormhpDStep(2, clock=wall, emit=lines.append, cpu_clock=cpu, census=None)
    d._census = None
    for _ in range(3):
        d.begin(rows=8)
        wall.step(4.0)
        cpu.step(1.0)  # waited 3 of 4 ms (GIL / device)
        d.mark("v_drain")
        wall.step(2.0)
        cpu.step(2.0)
        d.mark("a_acc")
        d.end()
        wall.step(1.0)
        cpu.step(0.5)
    kv = ds.parse_dstep_line(lines[0])
    assert kv["wall_ms"] == "7.00/7.00"
    assert kv["cpu_ms"] == "3.50/3.50" and kv["offcpu_ms"] == "3.50/3.50"
    by = dict(x.split(":") for x in kv["cpu_by"].split(","))
    assert by["v_drain"] == "1.00" and by["a_acc"] == "2.00" and by["s_rest"] == "0.50"


def test_dstep_cpu_off_keeps_the_old_line():
    wall = _Clock()
    lines = []
    d = ds.FormhpDStep(1, clock=wall, emit=lines.append, cpu_clock=None)
    for _ in range(2):
        d.begin()
        wall.step(1.0)
        d.mark("d_prep")
        d.end()
    kv = ds.parse_dstep_line(lines[0])
    assert "cpu_ms" not in kv and "run_ms" not in kv


def test_thread_census_splits_run_queue_and_blocked_and_names_threads():
    tid = __import__("threading").get_native_id()
    stat = {tid: [0.0, 0.0], 101: [0.0, 0.0], 102: [0.0, 0.0]}
    proc = [10.0]

    def read(path):
        t = int(path.split("/")[4])
        return tuple(stat[t]) if t in stat else None

    cen = ds.ThreadCensus(read=read, proc_cpu=lambda: proc[0],
                          threads=lambda: [("MainThread", tid), ("formhp-swap-stage", 101), ("formhp-heat dump", 102)])
    first = cen.sample(4, 100.0)
    assert first[0] == "run_ms=- rq_ms=- sleep_ms=- idle_wait_ms=- blocked_ms=-"   # item 12: the census gained the two columns (§36 idle wait, blocked)
    stat[tid] = [40e6, 8e6]  # 40 ms on CPU, 8 ms runnable over 4 rounds of 25 ms
    stat[101] = [36e6, 0.0]
    stat[102] = [4e6, 0.0]
    proc[0] = 10.2
    f = cen.sample(4, 100.0)
    assert f[0] == "run_ms=10.00 rq_ms=2.00 sleep_ms=13.00 idle_wait_ms=0.00 blocked_ms=13.00"   # sleep = idle wait (none here) + blocked
    assert f[1] == "thr=formhp-swap-stage:9.00,formhp-heat_dump:1.00"
    assert f[2] == "proc_cpu_ms=50.00"


# ---------------------------------------------------------------------------------------------------------------------
# the staging grant after the verify launch
# ---------------------------------------------------------------------------------------------------------------------
def _bare_driver():
    import threading

    d = object.__new__(sc.CascadeSwapDriver)
    d.ticks = 0
    d._last_round_t = 0.0
    d._tick_ev = threading.Event()
    d.executor = SimpleNamespace(tuner=None)
    d.recorder = None
    d.settings = SimpleNamespace(summary_every_s=0.0)
    d.disabled = "test: no state machine"
    return d


def test_driver_tick_deferred_holds_the_grant_until_grant():
    d = _bare_driver()
    d.tick()
    assert d._tick_ev.is_set() and d.ticks == 1  # the eager / default tick grants at once, as before
    d._tick_ev.clear()
    d.tick_deferred()
    assert not d._tick_ev.is_set() and d.ticks == 2
    d.grant()
    assert d._tick_ev.is_set()
    d._tick_ev.clear()
    d.grant()  # nothing held: no extra grant
    assert not d._tick_ev.is_set()


def test_graph_runtime_ticks_deferred_before_replay_and_grants_after_launch():
    calls = []
    rt = SimpleNamespace(_cursor=SimpleNamespace(next_layer=0), round_start=lambda: calls.append("tick"),
                         round_start_deferred=lambda: calls.append("tick_deferred"),
                         round_grant=lambda: calls.append("grant"))
    fake = SimpleNamespace(rt=rt, check_tier_map_unmoved=lambda: calls.append("tmap"))
    gw.FormhpGraphRuntime._round_start(fake, defer_grant=True)
    assert calls == ["tick_deferred", "tmap"]
    gw.FormhpGraphRuntime._release_grant(fake)
    gw.FormhpGraphRuntime._release_grant(fake)  # once per tick
    assert calls == ["tick_deferred", "tmap", "grant"]
    calls.clear()
    gw.FormhpGraphRuntime._round_start(fake)  # an eager round: the plain tick (grant inside), nothing held
    gw.FormhpGraphRuntime._release_grant(fake)
    assert calls == ["tick", "tmap"]
    # a runtime without the deferred pair ticks as before even on the replay path
    calls.clear()
    rt2 = SimpleNamespace(_cursor=SimpleNamespace(next_layer=0), round_start=lambda: calls.append("tick"))
    fake2 = SimpleNamespace(rt=rt2, check_tier_map_unmoved=lambda: None)
    gw.FormhpGraphRuntime._round_start(fake2, defer_grant=True)
    gw.FormhpGraphRuntime._release_grant(fake2)
    assert calls == ["tick"]


def test_replay_hooks_order_the_grant_after_the_launch():
    import inspect

    src_before = inspect.getsource(gw.FormhpGraphRuntime.before_replay)
    src_after = inspect.getsource(gw.FormhpGraphRuntime.after_replay)
    assert "_round_start(defer_grant=True)" in src_before and "_release_grant" not in src_before
    assert "_release_grant()" in src_after


# ---------------------------------------------------------------------------------------------------------------------
# the pre-replay gate for background Python
# ---------------------------------------------------------------------------------------------------------------------
from flliper.srt import formhp_round_gate as rg  # noqa: E402


def test_round_gate_waits_for_leave_and_is_bounded():
    import threading
    import time as _t

    rg.reset_for_tests(on=True)
    assert rg.wait_outside() == 0.0  # no stretch open: no wait
    rg.enter()
    rg.enter()  # idempotent
    assert rg.in_stretch() and rg.stats()["enters"] == 1
    t = threading.Timer(0.03, rg.leave)
    t.start()
    t0 = _t.perf_counter()
    waited = rg.wait_outside(max_s=1.0)
    assert 0.02 <= _t.perf_counter() - t0 < 0.5 and waited > 0.0 and not rg.in_stretch()
    rg.enter()
    assert rg.wait_outside(max_s=0.01) >= 0.009  # bounded: a stretch that never closes costs max_s per unit
    assert rg.stats()["timeouts"] == 1
    rg.leave()
    rg.reset_for_tests(on=False)
    rg.enter()
    assert rg.wait_outside(max_s=1.0) == 0.0  # switched off: never waits
    rg.reset_for_tests(on=True)


def test_staging_units_do_not_start_inside_the_stretch():
    import threading
    import time as _t

    rg.reset_for_tests(on=True)
    d = _bare_driver()
    d.settings = SimpleNamespace(lfu=False, stage_budget_ms=0.0, background=True, stage_idle_s=0.01)
    d.job = None
    started = []
    rg.enter()
    th = threading.Thread(target=d._paced, args=([1, 2], lambda it: started.append((it, _t.perf_counter()))))
    t_enter = _t.perf_counter()
    th.start()
    _t.sleep(0.005)
    assert started == []  # held while the host is before its verify launch
    rg.leave()
    th.join(1.0)
    assert [i for i, _ in started] == [1, 2] and started[0][1] - t_enter >= 0.004
    # an unbounded (idle push) job is not held: no decode to protect
    rg.enter()
    started.clear()
    d._paced([3], lambda it: started.append(it), unbounded=True)
    assert started == [3]
    rg.leave()


def test_worker_and_window_open_and_close_the_stretch():
    import inspect

    from flliper.srt.speculative import dflash_worker_v2 as dw

    src = inspect.getsource(dw.DFlashWorkerV2.forward_batch_generation)
    i_wait = src.index('_dstep.mark("d_wait")')
    i_enter = src.index("_round_gate.enter()")
    i_leave = src.index("_round_gate.leave()")
    assert i_wait < i_enter < src.index("is_verify=True") < i_leave
    assert "_round_gate.leave()" in inspect.getsource(gw.FormhpGraphRuntime.after_replay)
