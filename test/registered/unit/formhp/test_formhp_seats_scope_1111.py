# SPDX-License-Identifier: Apache-2.0
"""formhp-cxxrec-1111: ``seat_scope`` -- the seat range for the in-scheduler C++ recorder (formhp-cxxrec). It books through ``want`` (over the Hauptverteiler's seat book, never
past him), waits for the map with a Frist (drain / flush_barrier, no Takt), refuses a short grant by name (``SeatScopeRefused``) BEFORE the yield, and gives nothing back by
hand at the end (the seats shrink at the existing request end, ``scheduler_tick`` -> ``rt.tick(live, need)``)."""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import formhp_seats as FS

try:
    from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

    register_cpu_ci(est_time=30, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001 -- CI registration only inside CI; the tests run without it
    pass


@pytest.fixture(autouse=True)
def fresh():
    yield
    FS.reset_for_tests()


class FakeRT:
    """A seat runtime on the host: ``want`` raises the granted seats to its cap, ``drain`` may lift them further (the finished MAP). No ``tick`` / ``_shrink_to`` on purpose:
    a scope that shrank by hand at its end would hit an AttributeError here (test 4)."""

    def __init__(self, want_grants, drain_grants=None):
        self.engaged = True
        self.granted = 0
        self._warm_sched = None
        self.calls = []
        self.want_grants = int(want_grants)
        self.drain_grants = None if drain_grants is None else int(drain_grants)

    def want(self, n_need):
        self.calls.append(("want", int(n_need)))
        self.granted = min(int(n_need), self.want_grants)
        return self.granted

    def drain(self, in_run=False):
        self.calls.append(("drain", bool(in_run)))
        if self.drain_grants is not None:
            self.granted = max(self.granted, self.drain_grants)

    def flush_barrier(self, timeout_s=30.0):
        self.calls.append(("flush", round(float(timeout_s), 3)))


def test_scope_without_runtime_yields_none_and_calls_nothing():
    fake = FakeRT(4)
    FS.install(fake)
    FS.reset_for_tests()          # no seat runtime: _RT is None again
    sched = object()
    with FS.seat_scope(sched, 4) as got:
        assert got is None        # no seat runtime -> None, nothing booked
    assert fake.calls == []       # the scope touched no runtime at all


def test_scope_books_through_want_and_waits_until_mapped():
    fake = FakeRT(want_grants=2, drain_grants=4)   # the ask grants 2, the finished MAP (read by drain) lifts to 4
    sched = object()
    FS.install(fake)
    with FS.seat_scope(sched, 4, why="cxxrec") as got:
        assert got == 4                            # the scope yields only after the seats are really granted
    assert ("want", 4) in fake.calls               # booked over want -> the Hauptverteiler's seat_book
    assert any(c[0] == "drain" for c in fake.calls)  # the wait reads finished map jobs, it is not only a flush
    assert fake._warm_sched is sched               # like admission_cap: the Hauptverteiler sees the CXXWARM hold's sched


def test_scope_refuses_by_name_before_the_yield():
    fake = FakeRT(want_grants=2)                   # drain brings nothing more: granted stays below n
    FS.install(fake)
    with pytest.raises(FS.SeatScopeRefused) as ei:
        with FS.seat_scope(object(), 4, why="small card", timeout_s=0.2):
            raise AssertionError("the body must not run when the seats were refused")
    assert "wanted 4, granted 2" in str(ei.value)   # the refusal names both numbers, raised BEFORE the yield


def test_leaving_the_scope_does_not_shrink_by_hand():
    fake = FakeRT(want_grants=4)                   # no tick / _shrink_to on the fake: a call from the scope would raise AttributeError
    FS.install(fake)
    sched = object()
    with FS.seat_scope(sched, 4) as got:
        assert got == 4
    assert got == 4
    # every call the fake saw is an ask/drain/flush -- no tick, no second release path at the scope's end
    assert {c[0] for c in fake.calls} <= {"want", "drain", "flush"}
