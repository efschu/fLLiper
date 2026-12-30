# SPDX-License-Identifier: Apache-2.0
"""formhp-roundside-1105 (FORMHP-ROUND-SIDE + FORMHP-ROUNDGAP, stage 1): the round boundary only swaps references; the bookkeeping runs
on the side thread; max_live_page comes from the side thread's host mirror; no device sync in the round path. CPU only.

Pinned:
  * the interface: register / publish_state / apply_ready (one-slot mailbox, newer replaces older, apply never blocks on a slow tick,
    a failing job is named and disabled after MAX_ERRORS, the round runs on); switch off = nothing registered, boundary does nothing;
  * SYNC GUARD on the round path: the round boundary (round_boundary) + the KV floor read (floor_callable) + the stage machine, driven
    with an allocator whose free lists are DEVICE-like tensors: 0 calls of torch.cuda.synchronize / Event.synchronize /
    Stream.synchronize / mem_get_info / empty_cache / memory_snapshot / memory_stats / max_live_page and 0 host conversions
    (.to(cpu) / .cpu / .tolist / .item / .numpy) of a device tensor; the floor arrives through the side thread and is EXACT
    (= max_live_page of the same lists); a page taken after the mirror was made is never missed (mutant "max_live_page again in the
    path" -> red; mutant "mirror guard off" -> red);
  * mirror == device on random alloc/free sequences (bit-identical floor);
  * FORMHP-ROUNDGAP: decode->decode gaps only, the named spans, a line per 64 gaps, FEATURE-EFFECT round-gap with DEFECT above 0.5 ms,
    ON line ("Zeile fehlt" -> red); the scheduler loop calls round_boundary / result_done / launch.
"""
from __future__ import annotations

import inspect
import os
import threading
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt import feature_effect as fe
from flliper.srt import formhp_kv_floor_async as kfa
from flliper.srt import formhp_round_side as rs
from flliper.srt import formhp_roundgap as rg
from flliper.srt.pdflip import d_seat_vram as V
from flliper.srt.pdflip.d_mem_sched import MemSched
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

MAIN = threading.main_thread()


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    for e in (rs.ENV, kfa.ENV, rg.ENV):
        monkeypatch.delenv(e, raising=False)
    monkeypatch.setenv(rs.TICK_ENV, "1")
    rs.reset_for_tests()
    kfa.reset_for_tests()
    rg.reset_for_tests()
    fe.reset_for_tests()
    yield
    rs.reset_for_tests()
    kfa.reset_for_tests()
    rg.reset_for_tests()
    fe.reset_for_tests()


def _until(cond, timeout=5.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.002)
    return False


# ------------------------------------------------------------------------------------------------ the interface
def test_result_is_applied_at_the_boundary_only():
    got = []
    rs.register("j", lambda st: ("r", st["boundary"]) if st else None, got.append)
    rs.round_boundary(object())
    assert _until(lambda: rs.stats()["j"]["results"] >= 1)
    assert got == []                      # not before the boundary
    rs.round_boundary(object())
    assert got and got[0][0] == "r"


def test_apply_never_blocks_on_a_slow_tick():
    gate = threading.Event()
    rs.register("slow", lambda st: gate.wait(5) and "x", lambda r: None)
    rs.round_boundary(object())
    t0 = time.perf_counter()
    for _ in range(20):
        assert rs.round_boundary(object()) == 0
    assert time.perf_counter() - t0 < 0.05
    gate.set()


def test_one_slot_newer_replaces_older():
    w = rs.SideWorker("t-one-slot")
    job = rs._Job("a", lambda s: None, lambda r: None, None)
    w.jobs["a"] = job
    job.box.append(1)
    job.box.append(2)
    got = []
    job.apply_fn = got.append
    assert w.apply_ready() == 1 and got == [2] and w.apply_ready() == 0


def test_failing_job_is_named_disabled_and_the_round_runs_on(caplog):
    def boom(st):
        raise RuntimeError("side broke")

    with caplog.at_level("WARNING"):
        rs.register("bad", boom, lambda r: None)
        rs.register("good", lambda st: 1, lambda r: None)
        for _ in range(10):
            rs.round_boundary(object())
            time.sleep(0.005)
    assert _until(lambda: rs.stats()["bad"]["disabled"] is not None)
    assert any("job=bad FAILED" in r.getMessage() for r in caplog.records)

    def good_applied():
        rs.round_boundary(object())
        return rs.stats()["good"]["applies"] >= 1
    assert _until(good_applied)


def test_switch_off_registers_nothing(monkeypatch):
    monkeypatch.setenv(rs.ENV, "0")
    rs.reset_for_tests()
    assert rs.register("x", lambda s: 1, lambda r: None) is False
    assert rs.round_boundary(object()) == 0 and rs.stats() == {}


def test_on_line_once(caplog):
    with caplog.at_level("INFO"):
        rs.register("a", lambda s: None, lambda r: None)
        rs.register("b", lambda s: None, lambda r: None)
    assert sum(1 for r in caplog.records if r.getMessage().startswith(rs.MARK + " ON")) == 1


# ------------------------------------------------------------------------------------------------ device-like lists + sync guard
_COUNT = {"n": 0, "what": []}
_ARMED = [False]


def _hit(what):
    if _ARMED[0] and threading.current_thread() is MAIN:
        _COUNT["n"] += 1
        _COUNT["what"].append(what)


class _Dev(torch.Tensor):
    """A CPU tensor that claims to live on the device: every host conversion of it counts as a sync in the round path."""

    @property
    def is_cuda(self):
        return True

    @classmethod
    def __torch_function__(cls, func, types_, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = getattr(func, "__name__", str(func))
        if name in ("cpu", "tolist", "item", "numpy", "__array__"):
            _hit(f"Tensor.{name}")
        elif name == "to":
            dev = kwargs.get("device", args[1] if len(args) > 1 else None)
            if isinstance(dev, (str, torch.device)) and str(dev).startswith("cpu"):
                _hit("Tensor.to(cpu)")
        elif name == "__getitem__" and len(args) > 1 and isinstance(args[1], _Dev):
            _hit("index by a device tensor")
        return super().__torch_function__(func, types_, args, kwargs)


def _dev(vals):
    return torch.Tensor._make_subclass(_Dev, torch.tensor(list(vals), dtype=torch.int64))


@pytest.fixture
def guard(monkeypatch):
    names = []

    def wrap(owner, attr, label):
        if not hasattr(owner, attr):
            return
        real = getattr(owner, attr)

        def f(*a, **k):
            _hit(label)
            return real(*a, **k) if label not in ("torch.cuda.synchronize", "torch.cuda.mem_get_info", "torch.cuda.empty_cache",
                                                  "torch.cuda.memory_snapshot", "torch.cuda.memory_stats") else None
        monkeypatch.setattr(owner, attr, f)
        names.append(label)

    wrap(torch.cuda, "synchronize", "torch.cuda.synchronize")
    wrap(torch.cuda, "mem_get_info", "torch.cuda.mem_get_info")
    wrap(torch.cuda, "empty_cache", "torch.cuda.empty_cache")
    wrap(torch.cuda, "memory_snapshot", "torch.cuda.memory_snapshot")
    wrap(torch.cuda, "memory_stats", "torch.cuda.memory_stats")
    wrap(torch.cuda.Event, "synchronize", "Event.synchronize")
    wrap(torch.cuda.Stream, "synchronize", "Stream.synchronize")
    real_mlp = V.max_live_page

    def mlp(a):
        _hit("max_live_page")
        return real_mlp(a)
    monkeypatch.setattr(V, "max_live_page", mlp)
    _COUNT.update(n=0, what=[])
    yield _COUNT
    _ARMED[0] = False


class _Ev:
    def query(self):
        return True


def _world(monkeypatch, free, n=40):
    alloc = types.SimpleNamespace(num_pages=n, free_pages=_dev(free), release_pages=_dev([]))
    sched = types.SimpleNamespace(token_to_kv_pool_allocator=alloc)
    ex = types.SimpleNamespace()
    # the device halves of the mirror (event record on the boundary, D2H on the side thread) -- stand-ins on the CPU desk
    monkeypatch.setattr(kfa.AsyncFloor, "_record", lambda self: _Ev())
    monkeypatch.setattr(kfa.AsyncFloor, "_copy",
                        lambda self, srcs, ev: [None if t is None else t.as_subclass(torch.Tensor).clone() for t in srcs])
    return alloc, sched, ex


def _round(sched, alloc, ex, ms, used=10):
    _ARMED[0] = True
    try:
        rs.round_boundary(sched)
        st = ms.step(used, 0, floor_tokens=kfa.floor_callable(ex, alloc, 1))
    finally:
        _ARMED[0] = False
    return st


def _rounds_until(sched, alloc, ex, ms, cond, n=200):
    for _ in range(n):
        st = _round(sched, alloc, ex, ms)
        if cond(st):
            return st
        time.sleep(0.003)   # the side thread's turn (outside the round path)
    return None


def test_round_path_has_no_sync_and_the_floor_arrives_exact(monkeypatch, guard):
    alloc, sched, ex = _world(monkeypatch, free=[25, 26, 27, 40, 39, 38, 37])   # live 1..24, 28..36 -> floor 36
    ms = MemSched(stage_tokens=(30, 36, 40), air_tokens=0, hysteresis_rounds=1, stage=2)
    ms.pending = 1                                    # a decided shrink to 36 tokens, waiting for its floor
    st = _round(sched, alloc, ex, ms)
    assert st.changed is False and ms.stage == 2      # the floor is not known yet: pending, no shrink
    st = _rounds_until(sched, alloc, ex, ms, lambda s: s.changed)
    assert st is not None and ms.stage == 1           # the mirror's floor arrived through the boundary: the shrink goes
    assert guard["n"] == 0, guard["what"]
    plain = types.SimpleNamespace(num_pages=40, free_pages=alloc.free_pages.as_subclass(torch.Tensor),
                                  release_pages=torch.tensor([], dtype=torch.int64))
    assert ex._kv_floor_async.side_ready[1] == V.max_live_page(plain) == 36


def test_page_taken_after_the_mirror_is_never_missed(monkeypatch, guard):
    alloc, sched, ex = _world(monkeypatch, free=[40, 39, 38, 37])          # floor 36
    ms = MemSched(stage_tokens=(30, 36, 40), air_tokens=0, hysteresis_rounds=1, stage=2)
    ms.pending = 1
    af_ready = lambda s: getattr(getattr(ex, "_kv_floor_async", None), "side_ready", None) is not None
    ms_probe = MemSched(stage_tokens=(30, 36, 40), air_tokens=0, hysteresis_rounds=1, stage=2)
    ms_probe.pending = None
    # get a mirror in without letting the real machine shrink: drive boundaries + reads with a machine that holds
    for _ in range(200):
        _ARMED[0] = True
        try:
            rs.round_boundary(sched)
            kfa.floor_callable(ex, alloc, 1)()
        finally:
            _ARMED[0] = False
        if af_ready(None):
            break
        time.sleep(0.003)
    assert ex._kv_floor_async.side_ready[1] == 36
    alloc.free_pages = alloc.free_pages[1:]           # page 40 taken after the mirror was made (re-slice: new tensor)
    st = _round(sched, alloc, ex, ms)
    assert ms.stage == 2 and not st.changed           # never a shrink on the old mirror (it said 36)
    assert guard["n"] == 0, guard["what"]


def test_mirror_equals_device_on_random_alloc_free(monkeypatch):
    g = torch.Generator().manual_seed(11)
    n = 96
    alloc, sched, ex = _world(monkeypatch, free=list(range(1, n + 1)), n=n)
    af = kfa.AsyncFloor()
    for step in range(60):
        k = int(torch.randint(0, 6, (1,), generator=g))
        if k and alloc.free_pages.numel() >= k:
            alloc.free_pages = alloc.free_pages[k:]                                  # alloc: take from the front
        live = sorted(set(range(1, n + 1)) - set(alloc.free_pages.as_subclass(torch.Tensor).tolist()))
        if live and int(torch.randint(0, 3, (1,), generator=g)) == 0:
            pick = [live[int(i)] for i in torch.randint(0, len(live), (2,), generator=g)]
            alloc.free_pages = _dev(sorted(set(pick)) + alloc.free_pages.as_subclass(torch.Tensor).tolist())   # free: cat
        part = af._state(sched)
        res = af._tick(types.MappingProxyType({"kv-floor": part}))
        if res is not None:
            af._apply(res)
        plain = types.SimpleNamespace(num_pages=n, free_pages=alloc.free_pages.as_subclass(torch.Tensor),
                                      release_pages=torch.tensor([], dtype=torch.int64))
        assert af.side_ready[0] == kfa._guard(alloc)
        assert af.side_ready[1] == V.max_live_page(plain), step


def test_mutant_max_live_page_in_the_path_is_seen(monkeypatch, guard):
    """The guard itself: the old form (max_live_page on device lists in the round path) is counted."""
    alloc, sched, ex = _world(monkeypatch, free=[40])
    _ARMED[0] = True
    try:
        V.max_live_page(alloc)
    finally:
        _ARMED[0] = False
    assert guard["n"] >= 1 and "max_live_page" in guard["what"]


def test_scheduler_loop_calls_the_boundary_and_the_gap_marks():
    from flliper.srt.managers import scheduler as S

    src = inspect.getsource(S.Scheduler.event_loop_overlap)
    for frag in ("_round_side.round_boundary(self)", "_roundgap.result_done(tmp_batch)", "_roundgap.launch(batch)",
                 '_roundgap.span("sched", _h58_t0)'):
        assert frag in src, frag
    from flliper.srt import formhp_kv_elastic as KE

    assert "floor_tokens=_kvfa.floor_callable(ex, alloc, page)" in inspect.getsource(KE)


# ------------------------------------------------------------------------------------------------ FORMHP-ROUNDGAP
class _B:
    def __init__(self, decode=True):
        self.forward_mode = types.SimpleNamespace(is_decode=lambda: decode)


def test_roundgap_line_spans_and_fe(monkeypatch, caplog):
    t = {"now": 0.0}
    monkeypatch.setattr(fe, "_clock", lambda: t["now"])
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT_WINDOW_S", "1")
    with caplog.at_level("INFO"):
        for i in range(rg.EVERY):
            rg.result_done(_B())
            t0 = time.perf_counter()
            time.sleep(0.002)                       # a 2 ms hook inside the gap
            rg.span("rt_kv", t0)
            rg.launch(_B())
        rg.result_done(_B(False))                    # a prefill result: no gap counted
        assert rg.launch(_B()) is None
    msgs = [r.getMessage() for r in caplog.records]
    assert sum(1 for m in msgs if m.startswith(rg.MARK + " ON")) == 1
    lines = [m for m in msgs if m.startswith(rg.MARK + " n=")]
    assert len(lines) == 1 and "rt_kv:" in lines[0] and "target_ms=0.5" in lines[0]
    t["now"] = 5.0
    fel = [ln for ln in fe.tick() if "name=round-gap" in ln]
    assert fel and "verdict=DEFECT" in fel[0] and "metric=gap_ms" in fel[0]


def test_roundgap_ok_when_small(monkeypatch):
    t = {"now": 0.0}
    monkeypatch.setattr(fe, "_clock", lambda: t["now"])
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT_WINDOW_S", "1")
    for _ in range(8):
        rg.result_done(_B())
        rg.launch(_B())
    t["now"] = 5.0
    fel = [ln for ln in fe.tick() if "name=round-gap" in ln]
    assert fel and "verdict=OK" in fel[0]
