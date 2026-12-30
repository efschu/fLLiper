# SPDX-License-Identifier: Apache-2.0
"""formhp-s3b-1105: regression S3b (the host gap between two decode rounds) -- two per-round posts out of the round path.

ROUNDGAP 230cz (601ddeb6b5, 05.11., D TP0): kv_statecache 0.37-0.66 ms, rt_handback 0.26-0.34 ms per round (p50 of 64-gap windows).

Pinned (CPU only, the device halves are stand-ins):
  * FORMHP-STATECACHE-CENSUS-SIDE: the round path (round boundary + the statecache tick) does no device work on the free list, no sync,
    no host readback of a device tensor; the census arrives through the side thread EXACT (hot / host-RAM free ids of the list as of the
    mark) and ``note_census`` gets the issue's mark; side and in-path census give the same answer on random alloc/free sequences with
    draws between issue and take; switch off / host list / round-side off -> BLOCKED line, in-path census; a side job the worker
    disabled -> the in-path census, named; ON line + FEATURE-EFFECT statecache-census-side.
    Mutant "census back in the path" -> the guard counts device work (red).
  * FORMHP-HANDBACK-FOREIGN-LAZY: a round tick without a give-back takes no allocator reading; a give-back takes exactly one, before its
    kicks, and closes it with note_foreign_work. Mutant "reading every tick" (switch 0) -> counted (red).
  * the standard instruments stay where they are (ROUNDGAP spans kv_statecache / rt_handback, the loop's marks).
  * CPU measurement (printed): path ms per tick of the census in-path vs side; D-DECODE-GAP and LOOP-ITER-SLOW per round (P0C posts).
"""
from __future__ import annotations

import inspect
import os
import random
import threading
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_round_side as rs  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402
from flliper.srt import formhp_statecache as S  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

MAIN = threading.main_thread()
_COUNT = {"n": 0, "what": []}
_ARMED = [False]
_META = {"numel", "size", "dim", "__len__", "is_cuda", "device", "dtype", "shape", "__get__", "__repr__", "__format__", "as_subclass",
         "_make_subclass", "__hash__"}


def _hit(what):
    if _ARMED[0] and threading.current_thread() is MAIN:
        _COUNT["n"] += 1
        _COUNT["what"].append(what)


class _Dev(torch.Tensor):
    """A CPU tensor that claims to live on the device: every op on it from the scheduler thread inside the armed window counts
    (a kernel launch / a copy / a readback in the round path)."""

    @property
    def is_cuda(self):
        return True

    @classmethod
    def __torch_function__(cls, func, types_, args=(), kwargs=None):
        name = getattr(func, "__name__", str(func))
        if name not in _META:
            _hit(f"device op {name}")
        return super().__torch_function__(func, types_, args, kwargs or {})


def _dev(t):
    return torch.Tensor._make_subclass(_Dev, t.as_subclass(torch.Tensor) if isinstance(t, torch.Tensor) else torch.tensor(t))


class _Ev:
    def record(self, *a, **k):
        return None

    def query(self):
        return True

    def synchronize(self):
        _hit("Event.synchronize")


@pytest.fixture
def guard(monkeypatch):
    def wrap(owner, attr, label, ret=None):
        if not hasattr(owner, attr):
            return

        def f(*a, **k):
            _hit(label)
            return ret
        monkeypatch.setattr(owner, attr, f)

    wrap(torch.cuda, "synchronize", "torch.cuda.synchronize")
    wrap(torch.cuda, "mem_get_info", "torch.cuda.mem_get_info", (0, 0))
    wrap(torch.cuda, "empty_cache", "torch.cuda.empty_cache")
    wrap(torch.cuda, "memory_stats", "torch.cuda.memory_stats", {})
    wrap(torch.cuda, "memory_stats_as_nested_dict", "torch.cuda.memory_stats_as_nested_dict", {})
    wrap(torch.cuda.Stream, "synchronize", "Stream.synchronize")
    monkeypatch.setattr(torch.cuda, "Event", _Ev)   # the in-path census records events (CPU desk: stand-in)
    _COUNT.update(n=0, what=[])
    yield _COUNT
    _ARMED[0] = False


# ------------------------------------------------------------------------------------------------ the statecache world
class _Alloc:
    """The census's view of MambaSlotAllocator: free list, draw/evict counters, the real note_census / census_mark."""

    def __init__(self, free, hot):
        self.free_slots = free
        self._hot_limit = hot
        self._cls_drawn = [0, 0]
        self._cls_evicted = 0
        self._hot_lb = 0
        self._cold_lb = 0

    from flliper.srt.mem_cache.allocator.mamba import MambaSlotAllocator as _M
    census_mark = _M.census_mark
    note_census = _M.note_census
    del _M

    def draw_hot(self, n):   # what _do_alloc does to the list and the counters (hot side, no host-RAM spill)
        self.free_slots = self.free_slots[n:]
        self._cls_drawn[0] += n

    def free(self, ids):
        self.free_slots = torch.cat((self.free_slots, ids))

    def available_size(self):
        return int(self.free_slots.numel())


def _world(monkeypatch, free_ids, hot=7, slots=16, dev=True):
    S._STATE.clear()
    t = torch.tensor(free_ids, dtype=torch.int64)
    alloc = _Alloc(_dev(t) if dev else t, hot)
    S._STATE.update(allocator=alloc, hot=hot, slots=slots, counters={"hot_alloc": 0, "cold_active": 0, "probed": 0}, probes=[],
                    line_t=time.monotonic())
    monkeypatch.setattr(S, "_cs_record", lambda: _Ev())
    monkeypatch.setattr(S, "_cs_count", lambda fs, hl, ev, cs: int((fs.as_subclass(torch.Tensor) <= hl).sum()))
    monkeypatch.setattr(S, "_gated_pin", lambda ctor, *a, what=None, **k: ctor(*a, **{x: y for x, y in k.items() if x != "pin_memory"}))
    sched = types.SimpleNamespace(running_batch=types.SimpleNamespace(reqs=[object()]), chunked_req=None, cur_batch=None,
                                  last_batch=None, tree_cache=None)
    return alloc, sched


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    for e in (rs.ENV, S.ENV_CENSUS_SIDE, S.ENV_RECLAIM, hooks.FOREIGN_LAZY_ENV):
        monkeypatch.delenv(e, raising=False)
    monkeypatch.setenv(S.ENV_CENSUS_SIDE_MS, "0")
    monkeypatch.setenv(rs.TICK_ENV, "1")
    rs.reset_for_tests()
    fe.reset_for_tests()
    S._STATE.clear()
    hooks._FOREIGN_LAZY.clear()
    hooks._FL_REG.clear()
    yield
    rs.reset_for_tests()
    fe.reset_for_tests()
    S._STATE.clear()
    hooks._FOREIGN_LAZY.clear()
    hooks._FL_REG.clear()


def _round(sched, now):
    _ARMED[0] = True
    try:
        rs.round_boundary(sched)
        S.tick(sched, now=now)
    finally:
        _ARMED[0] = False


def _rounds_until(sched, cond, n=400):
    for i in range(n):
        _round(sched, 100.0 + i * 0.01)
        if cond():
            return True
        time.sleep(0.003)   # the side thread's turn, outside the round path
    return False


def test_census_round_path_has_no_device_work_and_the_census_arrives_exact(monkeypatch, guard, caplog):
    import logging

    free = [1, 2, 3, 9, 10, 11, 12, 13]                  # 3 free hot ids (<= 7), 5 free host-RAM ids
    alloc, sched = _world(monkeypatch, free)
    with caplog.at_level(logging.INFO, logger=S.logger.name):
        assert _rounds_until(sched, lambda: S._STATE.get("census_vals") is not None)
    assert guard["n"] == 0, guard["what"]
    hot_free, cold_free, _t = S._STATE["census_vals"]
    assert (hot_free, cold_free) == (3, 5)
    assert (alloc._hot_lb, alloc._cold_lb) == (3, 5)     # note_census applied with the issue's mark
    assert S._STATE["cs"]["mode"] == "side" and S.CENSUS_SIDE_JOB in rs.worker().jobs
    on = [r.getMessage() for r in caplog.records if S.CENSUS_SIDE_MARK + " ON" in r.getMessage()]
    assert len(on) == 1 and "period_ms" in on[0]
    f = fe._FEATURES.get(S.CENSUS_SIDE_FE)
    assert f is not None and f.samples.get("metric")      # the usefulness measure is observed per tick


def test_census_draws_after_the_mark_are_subtracted(monkeypatch, guard):
    alloc, sched = _world(monkeypatch, [1, 2, 3, 4, 9, 10])
    cs = S._cs(S._STATE)
    cs["mode"] = "side"
    monkeypatch.setattr(S, "_census_side_active", lambda st: True)
    part = S._cs_state(sched)                              # the boundary: references + mark
    alloc.draw_hot(2)                                      # two active states drawn after the issue
    res = S._cs_tick(types.MappingProxyType({S.CENSUS_SIDE_JOB: part}))
    S._cs_apply(res)
    assert res[:2] == (4, 2)                               # the list as of the mark
    S.tick(sched, now=1.0)
    assert (alloc._hot_lb, alloc._cold_lb) == (2, 2)       # 4 - 2 draws since the mark


def test_census_side_equals_in_path_on_random_sequences(monkeypatch):
    rnd = random.Random(1105)
    for _trial in range(40):
        ids = list(range(1, 16))
        rnd.shuffle(ids)
        alloc, sched = _world(monkeypatch, ids[: rnd.randint(0, 15)], dev=False)
        cs = S._cs(S._STATE)
        for _step in range(6):
            if alloc.available_size() and rnd.random() < 0.5:
                alloc.draw_hot(rnd.randint(1, alloc.available_size()))
            else:
                used = [i for i in range(1, 16) if i not in set(alloc.free_slots.tolist())]
                if used:
                    alloc.free(torch.tensor(rnd.sample(used, rnd.randint(1, len(used))), dtype=torch.int64))
            # side form
            cs["part"] = cs["done"] = None
            part = S._cs_state(sched)
            side = S._cs_tick(types.MappingProxyType({S.CENSUS_SIDE_JOB: part}))
            # in-path form on the same list and mark
            S._STATE["census"] = None
            S._census_issue(S._STATE, 0.0)
            inp = S._census_read(S._STATE)
            assert side[0] == inp[0] and side[1] == inp[1] and side[3] == part[4]


def test_mutant_census_back_in_the_path_is_seen(monkeypatch, guard):
    alloc, sched = _world(monkeypatch, [1, 2, 9, 10])
    monkeypatch.setattr(S, "_census_side_active", lambda st: False)   # the mutant: the old in-path census
    for i in range(3):
        _round(sched, 10.0 + i)
    assert guard["n"] > 0 and any("device op" in w for w in guard["what"])


def test_census_switch_off_and_host_list_stay_in_path_named(monkeypatch, caplog):
    import logging

    monkeypatch.setenv(S.ENV_CENSUS_SIDE, "0")
    alloc, sched = _world(monkeypatch, [1, 2, 9], dev=False)
    with caplog.at_level(logging.INFO, logger=S.logger.name):
        S.tick(sched, now=1.0)
        S.tick(sched, now=1.1)
    assert S._STATE["cs"]["mode"] == "off" and S._STATE["census_vals"][:2] == (2, 1)
    assert any("BLOCKED reason=switch_off" in r.getMessage() for r in caplog.records)
    monkeypatch.delenv(S.ENV_CENSUS_SIDE)
    alloc, sched = _world(monkeypatch, [1, 2, 9], dev=False)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=S.logger.name):
        S.tick(sched, now=1.0)
    assert S._STATE["cs"]["mode"] == "off" and any("BLOCKED reason=host_list" in r.getMessage() for r in caplog.records)


def test_census_round_side_off_and_disabled_job_fall_back(monkeypatch, caplog):
    import logging

    monkeypatch.setenv(rs.ENV, "0")
    rs.reset_for_tests()
    alloc, sched = _world(monkeypatch, [1, 9])
    monkeypatch.setattr(S, "_census_issue", lambda st, now: st.__setitem__("census", None) or st.__setitem__("issued_in_path", True))
    with caplog.at_level(logging.INFO, logger=S.logger.name):
        S.tick(sched, now=1.0)
    assert S._STATE["cs"]["mode"] == "off" and S._STATE.get("issued_in_path")
    assert any("BLOCKED reason=round_side_off" in r.getMessage() for r in caplog.records)
    # a job the worker disabled: back into the path, named
    monkeypatch.delenv(rs.ENV)
    rs.reset_for_tests()
    alloc, sched = _world(monkeypatch, [1, 9])
    monkeypatch.setattr(S, "_census_issue", lambda st, now: st.__setitem__("census", None) or st.__setitem__("issued_in_path", True))
    S.tick(sched, now=1.0)
    assert S._STATE["cs"]["mode"] == "side" and not S._STATE.get("issued_in_path")
    rs.worker().jobs[S.CENSUS_SIDE_JOB].disabled = "tick: RuntimeError: x"
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=S.logger.name):
        S.tick(sched, now=1.1)
    assert S._STATE["cs"]["mode"] == "off" and S._STATE.get("issued_in_path")
    assert any(S.CENSUS_SIDE_MARK + " OFF" in r.getMessage() for r in caplog.records)


# ------------------------------------------------------------------------------------------------ the hand-back reading
def _hb_world(monkeypatch, transient, long_waiting=0):
    calls = []
    from flliper.srt.model_executor import vram_peak_window as vpw

    monkeypatch.setattr(vpw, "note_foreign_begin", lambda: calls.append("begin"))
    monkeypatch.setattr(vpw, "note_foreign_work", lambda fn=None: calls.append("work"))
    monkeypatch.setattr(hooks, "_side_pause", lambda what: False)
    monkeypatch.setattr(hooks, "_longrest_holds", lambda: False)
    monkeypatch.setattr(hooks, "long_prefill_waiting", lambda self, gate=None, tick=False: long_waiting)
    monkeypatch.setattr(hooks, "decode_waits", lambda self: True)
    monkeypatch.setattr(hooks, "_last_batch_decoded", lambda self: True)
    monkeypatch.setattr(hooks, "_after_room", lambda self, fit: calls.append("after_room"))
    fit = types.SimpleNamespace(cap=4, room=lambda *a, **k: calls.append("room"))
    ex = types.SimpleNamespace(transient=transient, _handback=None,
                               handback_start=lambda why: calls.append("handback_start"), handback_mark_end=lambda: None)
    sched = types.SimpleNamespace(_formhp_chunk_fit=fit, chunked_req=None)
    return sched, ex, calls


def test_handback_tick_without_give_back_takes_no_reading(monkeypatch):
    sched, ex, calls = _hb_world(monkeypatch, transient=0)
    for _ in range(50):
        assert hooks.handback_tick(sched, ex) is None
    assert calls == []
    sched, ex, calls = _hb_world(monkeypatch, transient=600, long_waiting=1)
    monkeypatch.setattr(hooks, "decode_waits", lambda self: False)        # a long request waits, no decode: held
    for _ in range(10):
        assert hooks.handback_tick(sched, ex).startswith("held")
    assert calls == []
    f = fe._FEATURES.get(hooks._FL_FE)
    assert f is not None and max(f.samples.get("metric")) == 0.0


def test_handback_give_back_takes_one_reading_before_its_kicks(monkeypatch):
    sched, ex, calls = _hb_world(monkeypatch, transient=600)
    assert hooks.handback_tick(sched, ex) == "give-back"
    assert calls == ["begin", "handback_start", "room", "after_room", "work"]


def test_mutant_reading_every_tick_is_counted(monkeypatch):
    monkeypatch.setenv(hooks.FOREIGN_LAZY_ENV, "0")
    sched, ex, calls = _hb_world(monkeypatch, transient=0)
    for _ in range(5):
        hooks.handback_tick(sched, ex)
    assert calls.count("begin") == 5                          # the old form: one reading per round tick
    f = fe._FEATURES.get(hooks._FL_FE)
    assert f is not None and min(f.samples.get("metric")) == 1.0   # the FEATURE-EFFECT shows it against Soll 0.05


# ------------------------------------------------------------------------------------------------ standard instruments stay
def test_standard_instruments_stay_in_place():
    from flliper.srt import formhp_kv_elastic as ke
    from flliper.srt.managers import scheduler as sch

    src_ke = inspect.getsource(ke.scheduler_tick)
    assert 'span_next("kv_statecache"' in src_ke and "_fsc.tick(sched)" in src_ke
    src_h = inspect.getsource(hooks._round_tick_bound)
    assert '_rg.span("rt_handback"' in src_h and '_rg.span("rt_kv"' in src_h
    src_loop = inspect.getsource(sch.Scheduler.event_loop_overlap)
    for mark in ("_roundgap.result_done", "_roundgap.launch", "_round_side.round_boundary", '_h58_span("sched_ms"'):
        assert mark in src_loop
    # formhp-s3b-1105: the gap's tail is named -- "post" (plan -> launch gate) and "launch_gate" (side launch + CXXRUN try_start), both
    # before the launch mark
    i_launch = src_loop.index("_roundgap.launch(batch)")
    assert src_loop.index('_roundgap.span("post"') < i_launch and src_loop.index('_roundgap.span("launch_gate"') < i_launch
    assert src_loop.index('_roundgap.span("sched"') < src_loop.index('_roundgap.span("post"')


# ------------------------------------------------------------------------------------------------ CPU measurement (printed)
def _per_call_us(fn, n=2000):
    for _ in range(50):
        fn()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t0) / n * 1e6


def test_cpu_measurement_census_and_p0c_posts(monkeypatch, capsys):
    # (1) the census part of the statecache tick on the scheduler thread: in-path (five ops + copy + event + readback) vs side (take)
    alloc, sched = _world(monkeypatch, list(range(1, 96)), hot=7, slots=96)
    monkeypatch.setattr(torch.cuda, "Event", _Ev)
    monkeypatch.setattr(S, "_census_side_active", lambda st: False)
    inpath = _per_call_us(lambda: S.tick(sched, now=1.0))
    alloc, sched = _world(monkeypatch, list(range(1, 96)), hot=7, slots=96)
    S._cs(S._STATE)["mode"] = "side"
    monkeypatch.setattr(S, "_census_side_active", lambda st: True)
    cs = S._STATE["cs"]

    def side_round():   # worst case: a new snapshot at every boundary and an answer to take at every tick
        cs["done"] = cs["part"]
        S._cs_state(sched)
        cs["result"] = (3, 92, 1.0, alloc.census_mark())
        S.tick(sched, now=1.0)
    side = _per_call_us(side_round)
    # (2) P0C: D-DECODE-GAP on the Form B host (8 spans + on_batch + on_run_end per round) and LOOP-ITER-SLOW (begin/arm/disarm/6 spans/end)
    from flliper.srt.pdflip import d_decode_gap as dg
    from flliper.srt.managers.scheduler_components import loop_iter_slow as lis

    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    dsched = types.SimpleNamespace(tp_rank=0)
    fm = types.SimpleNamespace(is_decode=lambda: True, is_extend=lambda: False)
    batch = types.SimpleNamespace(forward_mode=fm, reqs=[types.SimpleNamespace(rid=f"r{i}") for i in range(6)], batch_size=lambda: 6)

    def dgap_round():
        t = time.perf_counter()
        for name in ("result", "recv", "round_tick", "rt_kv", "rt_swap", "admit", "match", "rt_kv"):
            dg.span(dsched, name, t)
        dg.on_batch(dsched, batch)
        dg.on_run_end(dsched, batch)
    dgap = _per_call_us(dgap_round)
    slow = lis.LoopIterSlow(watch=lis.SchedStallWatch(start_thread=False, tail_s=0.03))
    lg = __import__("logging").getLogger("lis-bench")

    def slow_iter():
        slow.begin()
        t = time.perf_counter()
        for k in ("recv_ms", "lane_ms", "war_ms"):
            slow.span(k, t)
        slow.sched_begin()
        slow.sched_end()
        for k in ("sched_ms", "run_ms", "result_ms"):
            slow.span(k, t)
        slow.end(lg)
    lit = _per_call_us(slow_iter)
    with capsys.disabled():
        print(f"\nS3B-CPU census_tick_us in_path={inpath:.1f} side={side:.1f} | d_decode_gap_round_us={dgap:.1f} | "
              f"loop_iter_slow_iter_us={lit:.1f}")
    assert side < inpath
