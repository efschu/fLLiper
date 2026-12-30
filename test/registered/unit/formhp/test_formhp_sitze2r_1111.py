# SPDX-License-Identifier: Apache-2.0
"""formhp-sitze2-1111 (port onto the hotfix line): the seat book's freshness is decided AT EVENT START, and a stale mirror yields to THIS event's measurement.

The CXXWARM-HOLD exploration reads the household mirror's chunk-fit avail above the hard floor. Before this port the freshness was checked INSIDE ``_seat_explore_hold``
-- after the seat event's own surplus measurement -- so one slow first measurement (the torch-import pattern of the real boots) aged a fresh snapshot out of its own
event and the seat refused with ``chunk-fit avail fehlt/veraltet`` although the same event HAD just measured the place. Pinned here:
  (a) a slow measurement inside the event (it moves the household clock past FREE_FRESH_S and answers None) keeps the snapshot usable -> the seat books ``erkundung-hold``;
  (b) a snapshot that is stale BEFORE the event starts yields to this event's surplus measurement (the floor-line arm of measuring now), and the booked grant names the figure;
  (c) stale + a too-small measurement -> refused, and ``SeatGrant.fit_mib`` carries the measured figure the next ask compares against;
  (d) stale and no measurement at all -> refused as missing (``fehlt/veraltet``), ``fit_mib`` stays None;
  (e) a refusal on a FRESH snapshot still names the measured figure in ``fit_mib``.
CPU only, plain pytest, never -n.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_vram_haus as H  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _boss(free_mib=1100.0, move_mib=2.6):
    H.reset_for_tests()
    h = H.arm(0, 32607.0)
    h.measure(free_mib=free_mib, src={"frei": "test"}, move_ms_per_slot=0.0)
    with h._lock:
        h._publish(move_mib=move_mib)
    H.BOSS._seat_eff.clear()
    H.BOSS._seat_life.clear()
    H.BOSS._seat_mib.clear()
    H.BOSS.counters.clear()
    return H.BOSS, h


def _ask(n_want, n_live, mib=704.0, base=6, hold=True):
    # formhp-sitze2-1111: on the hotfix line the exploration branch is the CXXWARM-HOLD one (warm_hold=True -> rule "erkundung-hold")
    return H.SeatAsk(n_live=n_live, n_want=n_want, mib={0: mib}, why="test", base=base, warm_hold=hold)


@pytest.fixture(autouse=True)
def _clean():
    yield
    H.reset_for_tests()


# ---------------------------------------------------------------- (a) freshness is decided at event start
def test_a_slow_first_measurement_does_not_age_the_snapshot_out_of_its_own_event(monkeypatch):
    boss, h = _boss(free_mib=1200.0, move_mib=0.0)   # 1200 free: 176 over the plan line, 800 over the hard floor; the seat needs 704
    t0 = h.clock()
    calls = []

    def slow_probe():
        calls.append(1)
        h.clock = lambda: t0 + 10.0     # the first measurement is slow (torch import): the wall clock moves past FREE_FRESH_S INSIDE the event
        return None                      # ... and this event measured nothing over the floor line

    monkeypatch.setattr(boss, "surplus_probe", slow_probe)
    g = boss.seat_book(_ask(7, 6, mib=704, hold=True))
    assert calls == [1], "the seat event measures exactly once"
    assert g.ok and g.rule == "erkundung-hold", g.reason   # fresh AT EVENT START -- the slow probe inside the event may not age the mirror out
    assert boss.seat_booked_mib(0) == 704.0


# ---------------------------------------------------------------- (b) stale mirror yields to this event's measurement
def test_a_stale_snapshot_yields_to_this_events_measurement(monkeypatch):
    boss, h = _boss(free_mib=1200.0, move_mib=0.0)
    h.clock = lambda: h.snapshot.free_t + 1000.0      # the snapshot is long stale BEFORE the event starts
    monkeypatch.setattr(boss, "surplus_probe", lambda: {"avail_mib": 1200.0, "line_mib": 400.0, "reserve_mib": 0})
    g = boss.seat_book(_ask(7, 6, mib=704, hold=True))
    assert g.ok and g.rule == "erkundung-hold", g.reason
    assert "800 MiB" in g.reason, g.reason            # avail 1200 - floor line 400 = the measured figure, named in the booked grant
    assert g.fit_mib is None                          # booked -> the figure stays None (only a refusal names it)


# ---------------------------------------------------------------- (c) stale + small measurement: the refusal carries the number
def test_a_stale_snapshot_with_a_small_measurement_refuses_with_the_measured_number(monkeypatch):
    boss, h = _boss(free_mib=1200.0, move_mib=0.0)
    h.clock = lambda: h.snapshot.free_t + 1000.0
    monkeypatch.setattr(boss, "surplus_probe", lambda: {"avail_mib": 600.0, "line_mib": 400.0, "reserve_mib": 0})
    g = boss.seat_book(_ask(7, 6, mib=704, hold=True))   # measured avail over the floor line: 200 MiB < the 704 MiB the seat needs
    assert not g.ok and g.rule == "warten", g.reason
    assert "chunk-fit avail 200 MiB" in g.reason, g.reason
    assert g.fit_mib == pytest.approx(200.0), g.fit_mib


# ---------------------------------------------------------------- (d) stale + no measurement: named as missing
def test_a_stale_snapshot_without_any_measurement_still_refuses_named(monkeypatch):
    boss, h = _boss(free_mib=1200.0, move_mib=0.0)
    h.clock = lambda: h.snapshot.free_t + 1000.0
    monkeypatch.setattr(boss, "surplus_probe", lambda: None)
    g = boss.seat_book(_ask(7, 6, mib=704, hold=True))
    assert not g.ok and g.rule == "warten", g.reason
    assert "chunk-fit avail fehlt/veraltet" in g.reason, g.reason
    assert g.fit_mib is None


# ---------------------------------------------------------------- (e) a refusal on a fresh snapshot names the figure too
def test_a_refusal_on_a_fresh_snapshot_names_the_measured_figure_in_fit_mib():
    boss, h = _boss(free_mib=600.0, move_mib=0.0)     # fresh mirror: 200 MiB over the hard floor (400); the seat needs 704
    g = boss.seat_book(_ask(7, 6, mib=704, hold=True))
    assert not g.ok and g.rule == "warten" and "chunk-fit avail 200 MiB" in g.reason, g.reason
    assert g.fit_mib == pytest.approx(200.0), g.fit_mib
