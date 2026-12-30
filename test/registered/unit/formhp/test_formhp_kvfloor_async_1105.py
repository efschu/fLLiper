# SPDX-License-Identifier: Apache-2.0
"""formhp-kvfloor-async-1105 (FORMHP-KV-FLOOR-ASYNC): the pending KV shrink's live floor from an async snapshot -- never a device sync on
the scheduler thread, never a shrink on a floor older than the free lists. Plus the ON / FEATURE-EFFECT lines of the H2/H3 switches
(design rules 3b: "Zeile fehlt" -> red). CPU only.

Pinned:
  * the snapshot floor equals ``max_live_page`` (same mask: free, release, withheld; page 0 never live);
  * a snapshot is used only while the free lists are the very tensors it copied: a page taken after it (re-slice), a free (cat), a
    free+take that keeps the length, a cap edit -> the snapshot is dropped and a fresh one queued (mutants: guard on length only, guard
    off);
  * a snapshot in flight answers None; ``MemSched._shrink_to`` then keeps the shrink PENDING, the stage where it is, no compaction pass
    (mutants: compactor on None, shrink on None);
  * the Form B tick hands the async floor to the machine (no ``max_live_page`` lambda left there);
  * switch off = ``max_live_page`` per read (counted as sync_reads);
  * ON line once; FEATURE-EFFECT lines of kv-floor-async, lbw-rope-bound, sched-thread-start appear in their window.
"""
from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt import feature_effect as fe
from flliper.srt import formhp_kv_floor_async as kfa
from flliper.srt.pdflip import d_seat_vram as V
from flliper.srt.pdflip.d_mem_sched import MemSched
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.delenv(kfa.ENV, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_ROUND_SIDE", "0")   # this file pins the in-path snapshot form; the side form: test_formhp_round_side_1105
    from flliper.srt import formhp_round_side as rs

    rs.reset_for_tests()
    kfa.reset_for_tests()
    fe.reset_for_tests()
    yield
    kfa.reset_for_tests()
    fe.reset_for_tests()


class _Dev(torch.Tensor):
    """A CPU tensor that claims to live on the device (the snapshot path is taken for it)."""

    @property
    def is_cuda(self):
        return True


def _t(vals, dev):
    t = torch.tensor(list(vals), dtype=torch.int64)
    return torch.Tensor._make_subclass(_Dev, t) if dev else t


def _alloc(n=40, free=None, release=(), held=None, dev=False):
    a = types.SimpleNamespace(num_pages=n)
    a.free_pages = _t(list(free) if free is not None else list(range(20, n + 1)), dev)
    a.release_pages = _t(list(release), dev)
    if held is not None:
        a._pdflip_kv_stage_cap = types.SimpleNamespace(_withheld=_t(list(held), dev))
    return a


class _EvT:
    def __init__(self, done=True):
        self.done = done

    def query(self):
        return self.done


@pytest.fixture
def sync_copy(monkeypatch):
    """The side-stream D2H, stood in by a host clone whose event is complete (CPU desk)."""
    def q(self, alloc, guard):
        srcs = list(kfa._lists(alloc))
        host = [None if t is None else t.as_subclass(torch.Tensor).clone() for t in srcs]
        self.snap = {"guard": guard, "ev": _EvT(True), "host": host, "refs": srcs, "value": None}
        self.stats["queued"] += 1
    monkeypatch.setattr(kfa.AsyncFloor, "_queue", q)


def _read(f, a, page=1, n=3):
    """The floor as the tick sees it over a few iterations (None while the snapshot is being made)."""
    for _ in range(n):
        v = f.tokens(a, page)
        if v is not None:
            return v
    return None


def test_host_lists_are_read_exactly_in_the_path():
    """Host-resident lists (no device behind them): no snapshot, the exact floor at once (no recursion, no wait)."""
    a = _alloc(40, free=[40, 39])
    assert kfa.AsyncFloor().tokens(a, 1) == 38


def test_snapshot_floor_equals_max_live_page():
    g = torch.Generator().manual_seed(3)
    for _ in range(50):
        n = 64
        perm = torch.randperm(n, generator=g) + 1
        k = int(torch.randint(0, n, (1,), generator=g))
        free, rest = perm[:k], perm[k:]
        r = int(torch.randint(0, max(1, rest.numel()), (1,), generator=g))
        a = _alloc(n, free.tolist(), rest[:r].tolist(), held=rest[r:r + 3].tolist())
        f = kfa.AsyncFloor()
        assert f.tokens(a, 64) == V.max_live_page(a) * 64


def test_page_taken_after_the_snapshot_is_never_missed(sync_copy):
    a = _alloc(40, free=[39, 40, 20, 21], dev=True)        # live: 1..19, 22..38 -> floor 38
    f = kfa.AsyncFloor()
    assert f.tokens(a, 1) is None and _read(f, a) == 38
    a.free_pages = a.free_pages[1:]              # an allocation takes page 39 (the front of the list)
    assert f.tokens(a, 1) is None                # the old snapshot is dropped, never its 38
    assert _read(f, a) == 39 == V.max_live_page(a)
    assert f.stats["stale"] == 1


def test_free_plus_take_of_equal_length_is_caught(sync_copy):
    """Mutant 'guard on length only': a free (cat, new storage) and a take that keep the length must still drop the snapshot."""
    a = _alloc(40, free=[39, 40, 20], dev=True)
    f = kfa.AsyncFloor()
    assert _read(f, a) == 38
    a.free_pages = _t([5, 39, 20], True)                              # page 40 taken, page 5 freed: same length
    assert f.tokens(a, 1) is None and _read(f, a) == 40 == V.max_live_page(a)


def test_cap_edit_drops_the_snapshot(sync_copy):
    a = _alloc(40, free=[30, 31], held=[40], dev=True)
    f = kfa.AsyncFloor()
    assert _read(f, a) == 39
    a._pdflip_kv_stage_cap._withheld = _t([], True)   # the cap edit (here: 40 handed to a request)
    assert f.tokens(a, 1) is None and _read(f, a) == 40


class _Ev:
    def __init__(self, done):
        self.done = done

    def query(self):
        return self.done


def test_in_flight_answers_none_then_the_value():
    a = _alloc(40, free=[40], dev=True)
    f = kfa.AsyncFloor()
    f.snap = {"guard": kfa._guard(a), "ev": _Ev(False), "host": [a.free_pages.as_subclass(torch.Tensor).clone(),
                                                                a.release_pages.as_subclass(torch.Tensor).clone(), None],
              "refs": [], "value": None}
    assert f.tokens(a, 64) is None and f.stats["inflight"] == 1
    f.snap["ev"].done = True
    assert f.tokens(a, 64) == 39 * 64


def test_in_flight_snapshot_of_old_lists_is_dropped(sync_copy):
    a = _alloc(40, free=[40, 39], dev=True)
    f = kfa.AsyncFloor()
    f.snap = {"guard": kfa._guard(a), "ev": _Ev(True), "host": [a.free_pages.as_subclass(torch.Tensor).clone(),
                                                                a.release_pages.as_subclass(torch.Tensor).clone(), None],
              "refs": [], "value": None}
    a.free_pages = a.free_pages[1:]                  # page 40 taken after the snapshot was queued
    assert f.tokens(a, 1) is None and _read(f, a) == 40   # never the snapshot's 38


def test_none_keeps_the_shrink_pending_without_compaction():
    calls = []
    ms = MemSched(stage_tokens=(100, 200, 300), air_tokens=0, hysteresis_rounds=1, stage=2)
    ms.compactor = lambda *a: calls.append(a) or None
    st = ms.step(10, 0, ended=True, floor_tokens=lambda: None)
    assert st.changed is False and ms.stage == 2 and ms.pending == 0
    assert calls == [] and ms.counters["floor_wait"] == 1
    st = ms.step(10, 0, floor_tokens=lambda: None)   # still pending, still no compaction
    assert ms.stage == 2 and calls == []
    st = ms.step(10, 0, floor_tokens=lambda: 50)     # the floor is in: the shrink goes
    assert st.changed and ms.stage == 0 and ms.pending is None


def test_form_b_tick_uses_the_async_floor():
    import inspect

    from flliper.srt import formhp_kv_elastic as KE

    src = inspect.getsource(KE)
    assert "floor_tokens=_kvfa.floor_callable(ex, alloc, page)" in src
    assert "floor_tokens=lambda: (V.max_live_page(alloc) * page)" not in src


def test_switch_off_reads_synchronously(monkeypatch):
    monkeypatch.setenv(kfa.ENV, "0")
    kfa.reset_for_tests()
    n = []
    real = V.max_live_page
    monkeypatch.setattr(V, "max_live_page", lambda a: n.append(1) or real(a))
    a = _alloc(40, free=[40])
    f = kfa.AsyncFloor()
    assert f.tokens(a, 2) == 78 and n == [1] and f.stats["sync_reads"] == 1


def test_on_line_once(caplog):
    a = _alloc(40, free=[40])
    f = kfa.AsyncFloor()
    with caplog.at_level("INFO"):
        f.tokens(a, 1)
        f.tokens(a, 1)
    lines = [r.getMessage() for r in caplog.records if kfa.MARK in r.getMessage()]
    assert len(lines) == 1 and " ON:" in lines[0]


def _window(monkeypatch):
    t = {"now": 0.0}
    monkeypatch.setattr(fe, "_clock", lambda: t["now"])
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT_WINDOW_S", "1")
    return t


def test_feature_effect_lines_appear(monkeypatch, caplog):
    """'Zeile fehlt' -> red: each new switch's FEATURE-EFFECT line is in its window."""
    from flliper.srt import formhp_sched_thread as st
    from flliper.srt.speculative import formhp_lbw as lbw

    t = _window(monkeypatch)
    lbw.reset_for_tests()
    st.reset_for_tests()
    a = _alloc(40, free=[40])
    kfa.AsyncFloor().tokens(a, 1)
    lbw.maybe_verdict(types.SimpleNamespace(spec_v2_attn_backends=()), None)
    lbw.maybe_verdict(types.SimpleNamespace(spec_v2_attn_backends=()), None)
    h = st.start("t-fe-%d" % id(t), lambda: None)
    h.join(5)
    t["now"] = 5.0
    lines = fe.tick()
    names = {ln.split(" name=")[1].split(" ")[0] for ln in lines}
    assert {"kv-floor-async", "lbw-rope-bound", "sched-thread-start"} <= names, lines
    kf = [ln for ln in lines if "name=kv-floor-async" in ln][0]
    assert "metric=sched_ms_per_floor_read" in kf and "target=0.2" in kf
