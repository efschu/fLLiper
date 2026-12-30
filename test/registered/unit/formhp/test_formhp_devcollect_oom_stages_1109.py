# SPDX-License-Identifier: Apache-2.0
"""formhp-oomfix-1109 F4 ((b)): a failed device-collect landing allocation is retried in STAGES before the OOM kills the rank.

230v7x9 (5090): the landing buffer ``rows.clone()`` of the SE5 device collect (formhp_exchange.land) is allocated on the seat chain's
stream while the pass pool routes ANOTHER stream. ``formhp_oom_retry.alloc`` never helped there: ``_outside_route`` broke off unless the CURRENT stream was the
routed one (``routes_here``). The OOM was about ``captures_underway`` (torch parks frees and does not flush the general cache while the pass's pool stands in it),
which has nothing to do with the stream of this one allocation.

Pinned (CPU only, fake route API, plain pytest, never -n):
  * ``formhp_pfpool._outside_route(any_stream=True)`` suspends the standing pass route from a foreign stream and re-enters it with the PASS stream current
    (``begin`` filters by the current stream); the old call (any_stream False) from a foreign stream still yields False;
  * ``formhp_oom_retry.alloc_staged``: stage 1 = suspend the route, poll PendFree, empty_cache, retry once; stage 2 = the fallback (the seat's pre-booked landing slot); stage 3 =
    the ORIGINAL exception; one line per stage (card, MiB, stage, ok) + FEATURE-EFFECT counters; the ledger counts a caught OOM, never an OOM step;
  * never while capturing; a non-OOM error is not swallowed; ``FLLIPER_FORMHP_OOM_RETRY_S=0`` is the plain allocation;
  * the wiring: ``land()`` of the device collect allocates through ``alloc_staged`` with what=devcollect-land and the buffer's bytes.
"""

from __future__ import annotations

import contextlib
import logging
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flliper.srt import formhp_oom_retry as OR
from flliper.srt import formhp_pfpool as PP
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

MIB = 1 << 20
_REAL_ON_PASS_STREAM = getattr(PP, "_on_pass_stream", None)


class FakeOOM(RuntimeError):
    pass


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    OR.reset_for_tests()
    monkeypatch.setattr(OR, "_is_oom", lambda e: isinstance(e, FakeOOM))
    monkeypatch.setattr(OR, "_capturing", lambda: False)
    monkeypatch.delenv("FLLIPER_FORMHP_OOM_RETRY_S", raising=False)
    yield
    OR.reset_for_tests()


class Route:
    """The pass route as ``_outside_route(any_stream=True)`` sees it: suspended for the ``with`` body, entered again after it."""

    def __init__(self, ok=True):
        self.inside = True
        self.ok = ok
        self.suspensions = 0
        self.reentered = 0
        self.kwargs = []

    @contextlib.contextmanager
    def outside(self, any_stream=False):
        self.kwargs.append(any_stream)
        if self.ok:
            self.inside = False
            self.suspensions += 1
        try:
            yield self.ok
        finally:
            if self.ok:
                self.inside = True
                self.reentered += 1


def _stage(monkeypatch, route, **kw):
    log = []
    monkeypatch.setattr(PP, "_outside_route", route.outside)
    kw.setdefault("poll_fn", lambda: log.append(("poll", route.inside)) or 0)
    kw.setdefault("empty_fn", lambda: log.append(("empty", route.inside)))
    return log, kw


def test_stage1_suspends_the_route_polls_pendfree_empties_the_cache_and_retries_once(monkeypatch, caplog):
    r = Route()
    log, kw = _stage(monkeypatch, r)
    calls = []

    def fn():
        calls.append(r.inside)
        if len(calls) == 1:
            raise FakeOOM("first clone")
        return "block"

    import flliper.srt.formhp_vram_ledger as vl

    caught = []
    monkeypatch.setattr(vl, "oom_caught", lambda *a, **k: caught.append(a[0]))
    with caplog.at_level(logging.WARNING):
        out = OR.alloc_staged(fn, 10 * MIB, "devcollect-land", None, **kw)
    assert out == "block" and calls == [True, False]                       # the retry ran with the route suspended
    assert log == [("poll", False), ("empty", False)]                      # PendFree polled and the cache emptied INSIDE the interruption, poll first
    assert r.kwargs == [True] and r.suspensions == 1 and r.reentered == 1 and r.inside   # any_stream=True; the route is back
    assert OR.STATS["route_exit"] == 1 and OR.STATS["recovered"] == 1 and OR.STATS["failed"] == 0
    assert caught == ["FORMHP-OOM-RETRY devcollect-land"]                 # a caught OOM for the ledger (no OOM step)
    lines = [m for m in caplog.messages if "FORMHP-OOM-RETRY STAGE" in m]
    assert len(lines) == 1 and "what=devcollect-land" in lines[0] and "need_mib=10" in lines[0] and "stage=1" in lines[0] and "ok=1" in lines[0]
    assert "card=" in lines[0]


def test_stage2_slot_when_stage1_fails(monkeypatch, caplog):
    """a1: fn loses twice (the first attempt and stage 1); stage 2 is the fallback (the landing slot): no allocation attempt, no hook."""
    r = Route()
    log, kw = _stage(monkeypatch, r)
    sentinel = object()
    n = {"n": 0, "fb": 0}

    def fn():
        n["n"] += 1
        raise FakeOOM("no room")

    def fb():
        n["fb"] += 1
        return sentinel

    with caplog.at_level(logging.WARNING):
        assert OR.alloc_staged(fn, 10 * MIB, "devcollect-land", None, fallback_fn=fb, **kw) is sentinel
    assert n["n"] == 2 and n["fb"] == 1                                    # fn exactly twice: no retry after the slot
    assert OR.STATS["stage2_slot_ok"] == 1 and OR.STATS["recovered"] == 1 and OR.STATS["failed"] == 0
    assert r.suspensions == 1 and r.reentered == 1                         # only stage 1 interrupted the route
    lines = [m for m in caplog.messages if "FORMHP-OOM-RETRY STAGE" in m and "stage=2" in m]
    assert len(lines) == 1 and "ok=1" in lines[0] and "via=slot" in lines[0] and "what=devcollect-land" in lines[0] and "card=" in lines[0]
    assert any("stage=1" in m and "ok=0" in m for m in caplog.messages)


def test_stage3_without_fallback(monkeypatch, caplog):
    """a2: no fallback_fn -> after stage 1 the ORIGINAL exception; stage2_none counted, the line says via=none."""
    r = Route()
    log, kw = _stage(monkeypatch, r)
    first = FakeOOM("the original")
    n = {"n": 0}

    def fn():
        n["n"] += 1
        raise first if n["n"] == 1 else FakeOOM("later")

    with caplog.at_level(logging.WARNING):
        with pytest.raises(FakeOOM) as ei:
            OR.alloc_staged(fn, 10 * MIB, "devcollect-land", None, **kw)
    assert ei.value is first and n["n"] == 2
    assert OR.STATS["stage2_none"] == 1 and OR.STATS["stage3"] == 1 and OR.STATS["failed"] == 1 and OR.STATS["recovered"] == 0
    assert any("stage=2" in m and "via=none" in m and "ok=0" in m for m in caplog.messages)
    assert any("stage=3" in m and "ok=0" in m for m in caplog.messages)
    assert r.reentered == r.suspensions == 1


def test_a_fallback_that_cannot_land_answers_none_and_the_original_stands(monkeypatch):
    r = Route()
    log, kw = _stage(monkeypatch, r)
    first = FakeOOM("orig")
    n = {"n": 0}

    def fn():
        n["n"] += 1
        raise first if n["n"] == 1 else FakeOOM("later")

    with pytest.raises(FakeOOM) as ei:
        OR.alloc_staged(fn, MIB, "t", None, fallback_fn=lambda: None, **kw)
    assert ei.value is first and OR.STATS["stage2_none"] == 1 and OR.STATS["stage3"] == 1 and OR.STATS.get("stage2_slot_ok", 0) == 0


def test_a_fallback_that_raises_does_not_replace_the_original_oom(monkeypatch):
    r = Route()
    log, kw = _stage(monkeypatch, r)
    first = FakeOOM("orig")
    n = {"n": 0}

    def fn():
        n["n"] += 1
        raise first if n["n"] == 1 else FakeOOM("later")

    with pytest.raises(FakeOOM) as ei:
        OR.alloc_staged(fn, MIB, "t", None, fallback_fn=lambda: (_ for _ in ()).throw(RuntimeError("slot bug")), **kw)
    assert ei.value is first and OR.STATS["stage2_none"] == 1


def test_a6_no_evict_hook_api_is_left():
    """a6: no dead connection: the hook API is gone from formhp_oom_retry (AST: no def / name / string key of it)."""
    import ast
    import inspect

    src = inspect.getsource(OR)
    tree = ast.parse(src)
    names = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    assigned = {t.id for n in ast.walk(tree) if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
    strs = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    for gone in ("set_evict_hook", "evict_hook", "_unpack_evict", "_EVICT"):
        assert gone not in names and gone not in assigned, gone
    assert not hasattr(OR, "set_evict_hook") and not hasattr(OR, "_EVICT")
    assert "stage2_nohook" not in strs and "stage2_hook_error" not in strs
    import inspect as _i

    assert "evict_fn" not in _i.signature(OR.alloc_staged).parameters and "fallback_fn" in _i.signature(OR.alloc_staged).parameters


def test_a_route_that_cannot_be_suspended_still_polls_empties_and_retries(monkeypatch):
    r = Route(ok=False)                                                    # no pass standing (or it cannot be suspended)
    log, kw = _stage(monkeypatch, r)
    n = {"n": 0}

    def fn():
        n["n"] += 1
        if n["n"] == 1:
            raise FakeOOM("x")
        return "ok"

    assert OR.alloc_staged(fn, MIB, "t", None, **kw) == "ok"
    assert log == [("poll", True), ("empty", True)] and OR.STATS.get("route_exit", 0) == 0 and OR.STATS["recovered"] == 1


def test_a_success_at_once_costs_nothing_and_a_non_oom_error_is_not_swallowed(monkeypatch):
    r = Route()
    log, kw = _stage(monkeypatch, r)
    assert OR.alloc_staged(lambda: 7, MIB, "t", None, **kw) == 7 and r.suspensions == 0 and log == []
    with pytest.raises(ValueError):
        OR.alloc_staged(lambda: (_ for _ in ()).throw(ValueError("x")), MIB, "t", None, **kw)
    assert r.suspensions == 0 and OR.STATS["caught"] == 0


def test_never_while_capturing_and_budget_zero_is_the_plain_allocation(monkeypatch):
    r = Route()
    log, kw = _stage(monkeypatch, r)
    monkeypatch.setattr(OR, "_capturing", lambda: True)
    with pytest.raises(FakeOOM):
        OR.alloc_staged(lambda: (_ for _ in ()).throw(FakeOOM("c")), MIB, "t", None, **kw)
    assert r.suspensions == 0 and OR.STATS["capture_skipped"] == 1
    monkeypatch.setattr(OR, "_capturing", lambda: False)
    monkeypatch.setenv("FLLIPER_FORMHP_OOM_RETRY_S", "0")
    with pytest.raises(FakeOOM):
        OR.alloc_staged(lambda: (_ for _ in ()).throw(FakeOOM("c")), MIB, "t", None, **kw)
    assert r.suspensions == 0 and OR.STATS["off"] == 1


# -- pfpool._outside_route(any_stream=True) -------------------------------------------------------------------------------------------------------
class Pool:
    id = (0, 9)


@pytest.fixture()
def pass_route(monkeypatch):
    log = []
    cur = {"h": 99}                                                         # the stream the thread is on: NOT the pass's (5)

    def begin(dev, pid):
        log.append(("begin", cur["h"]))

    api = (begin, lambda dev, pid: log.append(("end", cur["h"])), lambda dev, pid: log.append(("release", cur["h"])))

    @contextlib.contextmanager
    def on_pass_stream(handle, dev):
        old = cur["h"]
        cur["h"] = handle
        log.append(("switch", handle))
        try:
            yield
        finally:
            cur["h"] = old

    monkeypatch.setattr(PP, "_stream_api", lambda t: api)
    monkeypatch.setattr(PP, "shared_on", lambda: True)
    monkeypatch.setattr(PP, "_capturing", lambda: False)
    monkeypatch.setattr(PP, "_stream_handle", lambda t: cur["h"])
    monkeypatch.setattr(PP, "_on_pass_stream", on_pass_stream, raising=False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.delenv("FLLIPER_FORMHP_CTX_OUTSIDE_ROUTE", raising=False)
    saved = (dict(PP._PASS), dict(PP._KEPT))
    PP._PASS.update(active=True, stream=5, suspended=False)
    PP._KEPT.clear()
    PP._KEPT["pass"] = Pool()
    yield log
    PP._PASS.clear()
    PP._PASS.update(saved[0])
    PP._KEPT.clear()
    PP._KEPT.update(saved[1])


def test_any_stream_suspends_from_a_foreign_stream_and_re_enters_on_the_pass_stream(pass_route):
    log = pass_route
    with PP._outside_route(any_stream=True) as ok:
        assert ok is True and PP._PASS["suspended"] is True
        log.append(("body",))
    assert PP._PASS["suspended"] is False
    assert [e[0] for e in log] == ["end", "release", "body", "switch", "begin"]
    assert ("switch", 5) in log and log[-1] == ("begin", 5)                # begin filters by the CURRENT stream: it must be the pass's (5), not 99


def test_the_old_call_from_a_foreign_stream_still_breaks_off(pass_route):
    with PP._outside_route() as ok:
        assert ok is False
    assert pass_route == []


def test_any_stream_without_a_standing_pass_or_while_capturing_breaks_off(pass_route, monkeypatch):
    PP._PASS["active"] = False
    with PP._outside_route(any_stream=True) as ok:
        assert ok is False
    PP._PASS["active"] = True
    monkeypatch.setattr(PP, "_capturing", lambda: True)
    with PP._outside_route(any_stream=True) as ok:
        assert ok is False
    assert pass_route == []


def test_any_stream_on_the_pass_stream_itself_does_not_switch(pass_route, monkeypatch):
    monkeypatch.setattr(PP, "_stream_handle", lambda t: 5)
    monkeypatch.setattr(PP, "_on_pass_stream", _REAL_ON_PASS_STREAM)       # the real helper: the pass's stream already current -> no switch (the fixture's fake always logs one)
    with PP._outside_route(any_stream=True) as ok:
        assert ok is True
    assert all(e[0] != "switch" for e in pass_route)


# -- the wiring in the device collect ------------------------------------------------------------------------------------------------------------
def test_land_allocates_through_alloc_staged(monkeypatch):
    import test_formhp_se5_devcollect_1108 as dc
    from flliper.srt.layers.moe import formhp_exchange as FX

    seen = []
    real = OR.alloc_staged

    def spy(fn, nbytes, what, device=None, **kw):
        assert callable(kw.get("fallback_fn")), "land must hand the seat's slot landing as the stage-2 fallback"
        seen.append((int(nbytes), what))
        return real(fn, nbytes, what, device, **kw)

    monkeypatch.setattr(OR, "alloc_staged", spy)
    from flliper.srt.layers.moe import formhp_pfcpp
    from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeV2, plan_chunks

    formhp_pfcpp.prepare(("cpu",), wait=True)
    if not formhp_pfcpp.se5_available("cpu"):
        pytest.skip("cpu stream ops unavailable")
    monkeypatch.setattr(FormhpExchangeV2, "DC_ALLOW_CPU", True)
    monkeypatch.setenv("FLLIPER_FORMHP_SE5_DEVCOLLECT", "1")
    geo, exs = dc._world()
    plan = plan_chunks(8, geo.prefill_sub_chunk_rows)
    dc._send(exs, geo, plan, 0, 0, dc.PEERS)
    total = torch.zeros(8, dc.H)
    exs[0].collect_chunk(0, dc.LAYER, 0, plan, total, deadline_s=5.0)
    assert torch.equal(total, torch.full((8, dc.H), 10.0))
    pdt_item = geo.partial_dtype(8, plan.n_chunks).itemsize
    assert seen == [(8 * dc.H * pdt_item, "devcollect-land")] * len(dc.PEERS), seen
    assert FX._oomr is OR


# -- stage 2 = the seat's pre-booked landing slot (answer, "Antworten an den Umsetzer" (a)) ---------------------------------
def _dc_world(monkeypatch):
    import test_formhp_se5_devcollect_1108 as dc
    from flliper.srt.layers.moe import formhp_pfcpp
    from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeV2

    formhp_pfcpp.prepare(("cpu",), wait=True)
    if not formhp_pfcpp.se5_available("cpu"):
        pytest.skip("cpu stream ops unavailable")
    monkeypatch.setattr(FormhpExchangeV2, "DC_ALLOW_CPU", True)
    monkeypatch.setenv("FLLIPER_FORMHP_SE5_DEVCOLLECT", "1")
    geo, exs = dc._world()
    return dc, geo, exs


def _normal_compact(rows, ridx, n_dev):
    count = rows.shape[0]
    valid = (torch.arange(count, device=rows.device, dtype=torch.int32) < n_dev.view(1)).unsqueeze(1)
    part = torch.where(valid, rows.clone(), torch.zeros((), dtype=rows.dtype, device=rows.device))
    full = torch.zeros_like(part)
    full.index_copy_(0, ridx, part)
    return full


def test_slot_land_is_allocation_free_and_equal(monkeypatch):
    """a3: the emergency landing equals the normal one bit for bit (dense and compact, a NaN in an invalid row) and allocates NOTHING."""
    dc, geo, exs = _dc_world(monkeypatch)
    host = exs[0]
    dev = torch.device("cpu")
    pdt = torch.bfloat16
    H = dc.H
    for compact, seat in ((False, 0), (True, 3)):
        assert host._dc_slot_make(seat, compact, dev, None, pdt)
    count = 6
    g = torch.Generator().manual_seed(7)
    rows = torch.randn(count, H, generator=g).to(pdt)
    n = 4
    rows[5] = float("nan")                                                  # an invalid row (>= n) with NaN: masked_fill_ must give the same as where
    rows[4] = float("inf")
    ridx = torch.tensor([3, 0, 5, 1, 2, 4], dtype=torch.int64)
    n_dev = torch.tensor([n], dtype=torch.int32)

    ref_dense = rows.clone()
    ref_compact = _normal_compact(rows, ridx, n_dev)

    forbidden = []
    with monkeypatch.context() as m:
        def boom(name):
            def f(*a, **k):
                forbidden.append(name)
                raise AssertionError(f"{name} called in the emergency landing")
            return f

        for nm in ("empty", "zeros_like", "where", "arange"):
            m.setattr(torch, nm, boom(f"torch.{nm}"))
        for nm in ("clone", "to"):
            m.setattr(torch.Tensor, nm, boom(f"Tensor.{nm}"))
        got_dense = host._dc_slot_land(0, rows, count, pdt, False, None, None, dev, None)
        got_compact = host._dc_slot_land(3, rows, count, pdt, True, ridx, n_dev, dev, None)
    assert not forbidden
    assert got_dense is not None and got_compact is not None
    assert torch.equal(got_dense.view(torch.int16), ref_dense.view(torch.int16))                     # bitwise (the NaN row is in both)
    assert torch.equal(got_compact, ref_compact) and not torch.isnan(got_compact).any() and not torch.isinf(got_compact).any()
    # the slot memory itself is what came back: no new block
    assert got_dense.data_ptr() == host._dc()["slots"][0][0].data_ptr()
    assert got_compact.data_ptr() == host._dc()["slots"][3][1].data_ptr()


def test_slot_land_refuses_by_returning_none_when_it_cannot_land_exactly(monkeypatch):
    dc, geo, exs = _dc_world(monkeypatch)
    host = exs[0]
    dev = torch.device("cpu")
    assert host._dc_slot_land(0, torch.zeros(4, dc.H, dtype=torch.bfloat16), 4, torch.bfloat16, False, None, None, dev, None) is None   # no slot made yet
    assert host._dc_slot_make(0, False, dev, None, torch.bfloat16)
    assert host._dc_slot_land(0, torch.zeros(4, dc.H), 4, torch.float32, False, None, None, dev, None) is None       # another dtype than the slot's
    too_big = geo.prefill_sub_chunk_rows + 1
    assert host._dc_slot_land(0, torch.zeros(too_big, dc.H, dtype=torch.bfloat16), too_big, torch.bfloat16, False, None, None, dev, None) is None
    assert host._dc_slot_make(3, True, dev, None, torch.bfloat16)
    rows = torch.zeros(4, dc.H, dtype=torch.bfloat16)
    assert host._dc_slot_land(3, rows, 4, torch.bfloat16, True, torch.zeros(4, dtype=torch.int64), torch.tensor([2], dtype=torch.int32), torch.device("meta"), None) is None  # the
    # compact seat's ridx / n_dev are not on the card: the stage names it (None), it never copies them over


class _Ev:
    made = []

    def __init__(self, *a, **k):
        self.rec = None
        _Ev.made.append(self)

    def record(self, stream):
        self.rec = stream


class _Stream:
    def __init__(self, log):
        self.log = log

    def wait_event(self, ev):
        self.log.append(("wait", ev))


class _CopySpy(torch.Tensor):
    log = None

    def copy_(self, *a, **k):
        _CopySpy.log.append("copy")
        return super().copy_(*a, **k)


def test_slot_waits_on_last_reader(monkeypatch):
    """a4: before the slot is written the chain stream waits for the event the compute stream recorded after the adds that last read it; after the
    adds the event is recorded again on cur; a slot part gets NO pendfree hold."""
    dc, geo, exs = _dc_world(monkeypatch)
    host = exs[0]
    dev = torch.device("cpu")
    log = []
    _CopySpy.log = log
    assert host._dc_slot_make(0, False, dev, None, torch.bfloat16)
    st = host._dc()
    st["slots"][0][0] = st["slots"][0][0].as_subclass(_CopySpy)
    ev = object()
    st["slot_ev"][0] = ev
    chain = _Stream(log)
    host._dc_slot_land(0, torch.zeros(4, dc.H, dtype=torch.bfloat16), 4, torch.bfloat16, False, None, None, dev, chain)
    assert [e if isinstance(e, str) else e[0] for e in log] == ["wait", "copy"] and log[0][1] is ev      # wait_event BEFORE the write
    # no event yet -> no wait
    log.clear()
    st["slot_ev"].pop(0)
    host._dc_slot_land(0, torch.zeros(4, dc.H, dtype=torch.bfloat16), 4, torch.bfloat16, False, None, None, dev, chain)
    assert log == ["copy"]
    # the mark: a fresh event recorded on cur
    _Ev.made.clear()
    monkeypatch.setattr(torch.cuda, "Event", _Ev)
    cur = object()
    host._dc_slot_mark(st, 0, cur)
    assert len(_Ev.made) == 1 and _Ev.made[0].rec is cur and st["slot_ev"][0] is _Ev.made[0]
    host._dc_slot_mark(st, 1, None)                                             # no stream (the CPU build): nothing
    assert 1 not in st["slot_ev"]


def test_a_slot_part_is_marked_after_the_adds_and_never_held_in_pendfree(monkeypatch):
    dc, geo, exs = _dc_world(monkeypatch)
    from flliper.srt.layers.moe import formhp_exchange as FX
    from flliper.srt.layers.moe.formhp_exchange import plan_chunks

    host = exs[0]
    events = []
    dc._AddSpy.log = events
    fake = dc._FakePF(events)
    monkeypatch.setattr(FX, "_pendfree", fake, raising=False)
    monkeypatch.setattr(OR, "alloc_staged", lambda fn, nbytes, what, device=None, fallback_fn=None, **kw: fallback_fn() if fallback_fn is not None else fn())
    orig_mark = type(host)._dc_slot_mark

    def mark(self, st, seat, cur):
        events.append("mark")
        return orig_mark(self, st, seat, cur)

    monkeypatch.setattr(type(host), "_dc_slot_mark", mark)
    plan = plan_chunks(16, geo.prefill_sub_chunk_rows)
    total = torch.zeros(16, dc.H).as_subclass(dc._AddSpy)
    for k in range(plan.n_chunks):
        dc._send(exs, geo, plan, 0, k, dc.PEERS)
        n0 = len(events)
        host.collect_chunk(0, dc.LAYER, k, plan, total, deadline_s=5.0)
        ev = events[n0:]
        assert ev.count("add") == len(dc.PEERS) and ev.count("mark") == len(dc.PEERS) and "hold" not in ev and "hold2" not in ev, ev
        assert min(i for i, e in enumerate(ev) if e == "mark") > max(i for i, e in enumerate(ev) if e == "add"), ev   # after the LAST add
    assert torch.equal(total.as_subclass(torch.Tensor), torch.full((16, dc.H), 10.0))        # the slot landing summed the same as the normal one


def test_pfchunk_a_mixed_chunk_holds_only_the_non_slot_parts_in_one_ticket(monkeypatch):
    """pfchunk-1109: slot parts NEVER go into the chunk's pendfree ticket; the other seats' parts do, all in ONE ticket."""
    dc, geo, exs = _dc_world(monkeypatch)
    from flliper.srt.layers.moe import formhp_exchange as FX
    from flliper.srt.layers.moe.formhp_exchange import plan_chunks

    host = exs[0]
    events = []
    dc._AddSpy.log = events
    fake = dc._FakePF(events)
    monkeypatch.setattr(FX, "_pendfree", fake, raising=False)
    calls = {"n": 0}

    def alloc(fn, nbytes, what, device=None, fallback_fn=None, **kw):
        calls["n"] += 1
        return fallback_fn() if (fallback_fn is not None and calls["n"] % 2 == 1) else fn()   # every other seat lands in its slot

    monkeypatch.setattr(OR, "alloc_staged", alloc)
    plan = plan_chunks(16, geo.prefill_sub_chunk_rows)
    total = torch.zeros(16, dc.H).as_subclass(dc._AddSpy)
    for k in range(plan.n_chunks):
        dc._send(exs, geo, plan, 0, k, dc.PEERS)
        n0, h0 = len(events), len(fake.holds)
        host.collect_chunk(0, dc.LAYER, k, plan, total, deadline_s=5.0)
        ev = events[n0:]
        assert ev.count("hold") == 1 and ev.count("release") == 1, ev
        held = fake.holds[h0:]
        assert len(held) == 1 and held[0][0] == len(dc.PEERS) // 2, held     # 2 of 4 seats on the slot: only the other 2 parts are in the ticket
    assert torch.equal(total.as_subclass(torch.Tensor), torch.full((16, dc.H), 10.0))


def test_slots_booked_once_per_seat(monkeypatch):
    """a5: one ledger booking per seat, sub_rows x H x itemsize x k / MiB (k = 1 dense, 2 compact)."""
    from flliper.srt import formhp_vram_ledger as fvl
    from flliper.srt.layers.moe.formhp_exchange import plan_chunks

    dc, geo, exs = _dc_world(monkeypatch)
    host = exs[0]
    booked = []

    class _Led:
        def book(self, name, mib, source=None, **kw):
            booked.append((name, float(mib), source))

    monkeypatch.setattr(fvl, "current", lambda: _Led())
    plan = plan_chunks(16, geo.prefill_sub_chunk_rows)
    total = torch.zeros(16, dc.H)
    for k in range(plan.n_chunks):                                              # two chunks: the second must not book again
        dc._send(exs, geo, plan, 0, k, dc.PEERS)
        host.collect_chunk(0, dc.LAYER, k, plan, total, deadline_s=5.0)
    assert len(booked) == len(dc.PEERS) and len({b[0] for b in booked}) == len(dc.PEERS)
    one = geo.prefill_sub_chunk_rows * dc.H * geo.partial_dtype(8, plan.n_chunks).itemsize / float(1 << 20)   # the partial's own dtype
    assert all(b[1] == pytest.approx(one) and b[2] == "oomfix-1109" and b[0].startswith("devcollect landing slot seat ") for b in booked), booked
    booked.clear()
    assert host._dc_slot_make(9, True, torch.device("cpu"), None, geo.partial_dtype(8, plan.n_chunks))
    assert len(booked) == 1 and booked[0][1] == pytest.approx(2 * one) and booked[0][0].endswith("seat 9")
    assert host._dc_slot_make(9, True, torch.device("cpu"), None, geo.partial_dtype(8, plan.n_chunks))                 # already there: no second booking
    assert len(booked) == 1


def test_a_failed_slot_booking_is_named_and_blocks_nothing(monkeypatch):
    from flliper.srt import formhp_vram_ledger as fvl

    dc, geo, exs = _dc_world(monkeypatch)
    monkeypatch.setattr(fvl, "current", lambda: (_ for _ in ()).throw(RuntimeError("ledger down")))
    assert exs[0]._dc_slot_make(0, False, torch.device("cpu"), None, torch.bfloat16)


def test_a_slot_that_cannot_be_allocated_is_named_once_and_the_collect_goes_on(monkeypatch):
    dc, geo, exs = _dc_world(monkeypatch)
    host = exs[0]
    real = torch.empty
    n = {"hit": 0}

    def flaky(*a, **k):
        n["hit"] += 1
        raise FakeOOM("CUDA out of memory (slot)")

    st = host._dc()
    st["round"] = 1
    with monkeypatch.context() as m:
        m.setattr(torch, "empty", flaky)
        assert host._dc_slot_make(0, False, torch.device("cpu"), None, torch.bfloat16) is False
        assert host._dc_slot_make(0, False, torch.device("cpu"), None, torch.bfloat16) is False   # not tried again in the same round
        assert n["hit"] == 1 and 0 not in st["slots"]
        st["round"] = 2                                                                         # review oomfix-s2-1109: the next round tries once more
        assert host._dc_slot_make(0, False, torch.device("cpu"), None, torch.bfloat16) is False
        assert n["hit"] == 2 and st["slot_fail"][0][:2] == (2, 2)
    st["round"] = 3                                                                             # the room is back: the seat gets its slot after all
    assert host._dc_slot_make(0, False, torch.device("cpu"), None, torch.bfloat16) is True
    assert 0 in st["slots"] and 0 not in st["slot_fail"]


def test_review_a_slot_on_another_device_never_lands(monkeypatch):
    """review oomfix-s2-1109: device mismatch (the slot's card is not the accumulator's) -> None (via=none), never a part on the wrong card."""
    dc, geo, exs = _dc_world(monkeypatch)
    host = exs[0]
    assert host._dc_slot_make(0, False, torch.device("cpu"), None, torch.bfloat16)
    rows = torch.zeros(4, dc.H, dtype=torch.bfloat16)
    assert host._dc_slot_land(0, rows, 4, torch.bfloat16, False, None, None, torch.device("meta"), None) is None
    assert host._dc_slot_land(0, rows, 4, torch.bfloat16, False, None, None, torch.device("cpu"), None) is not None


def _compact_round(monkeypatch, spy):
    import test_formhp_pfcompact_1106 as pcm
    from flliper.srt.layers.moe import formhp_pfcpp

    formhp_pfcpp.prepare(("cpu",), wait=True)
    if not formhp_pfcpp.se5_available("cpu"):
        pytest.skip("cpu stream ops unavailable")
    monkeypatch.setattr(OR, "alloc_staged", spy)
    tmap = pcm._tier_map4()
    put_cls = pcm._Put
    put_cls.flag_word = lambda self, dst, off: (int(self.fabric.windows[dst].data_ptr()) + int(off), False)   # as FabricTransport.flag_word
    try:
        _totals, _rows, host = pcm._run_round(pcm._geo(), tmap, pcm._arenas(tmap), compact=True, pull=False, mode="random")   # asserts == dense reference
    finally:
        del put_cls.flag_word
    return host, pcm


def test_review_compact_seat_lands_in_its_slot_equal_to_the_dense_reference_and_waits_first(monkeypatch):
    """review oomfix-s2-1109: the compact seat (x4) through the REAL collect with every landing forced into stage 2: each layer's total equals the dense
    reference (_run_round asserts it), the staged bytes are 2 x count x H x isz for the compact seat, and the compact branch waits on the slot's event
    before it writes (mutant: the wait dropped in the compact branch only)."""
    from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeV2

    monkeypatch.setattr(FormhpExchangeV2, "DC_ALLOW_CPU", True)
    monkeypatch.setenv("FLLIPER_FORMHP_SE5_DEVCOLLECT", "1")
    calls = []
    waits = []
    real_wait = FormhpExchangeV2._dc_slot_wait

    def wait(self, st, seat, stream):
        waits.append(seat)
        return real_wait(self, st, seat, stream)

    monkeypatch.setattr(FormhpExchangeV2, "_dc_slot_wait", wait)

    def spy(fn, nbytes, what, device=None, fallback_fn=None, **kw):
        got = fallback_fn()
        assert got is not None and got[1] is True, "the slot could not land"
        calls.append(int(nbytes))
        return got

    host, pcm = _compact_round(monkeypatch, spy)
    st = host._dc()
    assert st["on"] and st["chunks"] > 0 and pcm.X4 in host._compact
    cseat = host.geometry.seat_of(pcm.X4)
    assert len(st["slots"][cseat]) == 2 and all(len(st["slots"][s]) == 1 for s in st["slots"] if s != cseat)
    assert len(waits) == len(calls) and waits.count(cseat) > 0          # every slot landing (dense AND compact) waited before its write
    assert any(c == 2 * c1 for c in calls for c1 in calls)              # the compact seat's staged bytes: copy + scattered result


def test_review_the_compact_scatter_is_inside_the_staged_allocation(monkeypatch):
    """review oomfix-s2-1109 (architect (a): fn is the WHOLE landing): an OOM in the compact seat's torch.where is retried by stage 1, it never escapes
    (mutant: arange / where / zeros_like / index_copy_ moved back out of fn)."""
    from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeV2

    monkeypatch.setattr(FormhpExchangeV2, "DC_ALLOW_CPU", True)
    monkeypatch.setenv("FLLIPER_FORMHP_SE5_DEVCOLLECT", "1")
    monkeypatch.setattr(OR, "_empty", lambda: None)
    real = OR.alloc_staged
    real_where = torch.where
    hit = {"n": 0, "compact": 0}

    def spy(fn, nbytes, what, device=None, **kw):
        first = {"armed": True}

        def fn2():
            if first["armed"]:
                first["armed"] = False

                def where(*a, **k):
                    hit["n"] += 1
                    raise FakeOOM("CUDA out of memory (where)")

                with monkeypatch.context() as m:
                    m.setattr(torch, "where", where)
                    return fn()
            return fn()

        out = real(fn2, nbytes, what, device, **kw)
        return out

    host, pcm = _compact_round(monkeypatch, spy)
    assert torch.where is real_where
    assert hit["n"] > 0 and OR.STATS["stage1_ok"] == hit["n"] and OR.STATS.get("stage3", 0) == 0
