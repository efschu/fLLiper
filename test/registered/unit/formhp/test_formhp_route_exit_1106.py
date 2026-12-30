# SPDX-License-Identifier: Apache-2.0
"""§98 (Fix 4): a routed allocation the kept pass pool cannot serve gets ONE attempt outside the route (the general pool) before the
retry's wait -- all three 3-card deaths of 06.11. were routed allocations ("serves general=True kept=False": the pass pool had no block, the general pool a 426 MiB one).

Pinned (CPU only, plain pytest, never -n): the attempt outside succeeds -> the value is returned, ``route_exit`` counted, no caught OOM / ledger OOM step, the route entered
again afterwards; it also covers a caller that did not say it is routed (gather_rows, the stage buffers); the route that cannot be suspended, an allocation that loses
outside too, an unrouted call and the switch fall back to the old behaviour; the ROUTE-EXIT line is once per 16.
"""

from __future__ import annotations

import contextlib
import logging
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import formhp_oom_retry as OR
from flliper.srt import formhp_pfpool as PP
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class FakeOOM(RuntimeError):
    pass


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    OR.reset_for_tests()
    monkeypatch.setattr(OR, "_is_oom", lambda e: isinstance(e, FakeOOM))
    monkeypatch.setattr(OR, "_empty", lambda: None)
    monkeypatch.setenv("FLLIPER_FORMHP_OOM_RETRY_ROUTE_S", "0")      # the old wait is off: a failed exit raises the first OOM at once
    monkeypatch.delenv("FLLIPER_FORMHP_OOM_ROUTE_EXIT", raising=False)
    monkeypatch.setattr(OR, "_capturing", lambda: False)


class Route:
    """The pass route: ``inside`` while routed, the fake ``_outside_route`` suspends it for the ``with`` body (``ok`` = whether it could)."""

    def __init__(self, ok=True):
        self.inside = True
        self.ok = ok
        self.suspensions = 0
        self.reentered = 0

    @contextlib.contextmanager
    def outside(self):
        if self.ok:
            self.inside = False
            self.suspensions += 1
        try:
            yield self.ok
        finally:
            if self.ok:
                self.inside = True
                self.reentered += 1


def _setup(monkeypatch, ok=True):
    r = Route(ok)
    monkeypatch.setattr(PP, "routes_here", lambda: r.inside)
    monkeypatch.setattr(PP, "_outside_route", r.outside)
    return r


def test_the_exit_serves_what_the_pass_pool_cannot(monkeypatch):
    r = _setup(monkeypatch)
    calls = []

    def fn():
        calls.append(r.inside)
        if r.inside:
            raise FakeOOM("pass pool: no block")
        return "block-from-general"

    caught = []
    import flliper.srt.formhp_vram_ledger as vl

    monkeypatch.setattr(vl, "oom_caught", lambda *a, **k: caught.append(a))
    assert OR.alloc(fn, 44 << 20, "test.routed") == "block-from-general"      # the caller did not pass route_active: detected
    assert calls == [True, False] and r.suspensions == 1 and r.reentered == 1 and r.inside
    assert OR.STATS["route_exit"] == 1 and OR.STATS["caught"] == 0 and caught == []   # not an OOM step, not a caught OOM
    assert "route_exit=1" in OR.stats_text()


def test_it_covers_an_explicit_route_active_call_too(monkeypatch):
    r = _setup(monkeypatch)
    out = OR.alloc(lambda: "x" if not r.inside else (_ for _ in ()).throw(FakeOOM("no block")), 1 << 20, "test", route_active=True)
    assert out == "x" and OR.STATS["route_exit"] == 1


def test_an_allocation_that_loses_outside_too_keeps_the_old_path(monkeypatch):
    r = _setup(monkeypatch)

    def fn():
        raise FakeOOM("everywhere")

    with pytest.raises(FakeOOM):
        OR.alloc(fn, 1 << 20, "test")
    assert OR.STATS["route_exit_failed"] == 1 and OR.STATS.get("route_exit", 0) == 0 and r.reentered == 1   # the route is entered again either way


def test_a_route_that_cannot_be_suspended_keeps_the_old_path(monkeypatch):
    r = _setup(monkeypatch, ok=False)
    calls = []

    def fn():
        calls.append(1)
        raise FakeOOM("no block")

    with pytest.raises(FakeOOM):
        OR.alloc(fn, 1 << 20, "test")
    assert len(calls) == 1 and OR.STATS.get("route_exit", 0) == 0 and r.suspensions == 0     # fn ran once: the exit never asked


def test_no_route_no_attempt(monkeypatch):
    r = _setup(monkeypatch)
    r.inside = False                                                           # not routed
    calls = []

    def fn():
        calls.append(1)
        raise FakeOOM("no block")

    with pytest.raises(FakeOOM):
        OR.alloc(fn, 1 << 20, "test", budget=0.0)
    assert len(calls) == 1 and r.suspensions == 0 and OR.STATS.get("route_exit", 0) == 0


def test_the_switch_is_the_old_behaviour(monkeypatch):
    r = _setup(monkeypatch)
    monkeypatch.setenv("FLLIPER_FORMHP_OOM_ROUTE_EXIT", "0")

    def fn():
        raise FakeOOM("no block") if r.inside else None

    with pytest.raises(FakeOOM):
        OR.alloc(fn, 1 << 20, "test")
    assert r.suspensions == 0


def test_the_line_is_once_in_sixteen(monkeypatch, caplog):
    r = _setup(monkeypatch)
    with caplog.at_level(logging.WARNING):
        for _ in range(17):
            OR.alloc(lambda: "x" if not r.inside else (_ for _ in ()).throw(FakeOOM("no block")), 1 << 20, "test.line")
    assert sum(1 for m in caplog.messages if "ROUTE-EXIT" in m) == 2          # n = 1 and 16
