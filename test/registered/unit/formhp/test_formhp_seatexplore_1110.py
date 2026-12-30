# SPDX-License-Identifier: Apache-2.0
"""formhp-seatexplore-1110: during the CXXWARM-HOLD a seat above the base with an unmeasured T(n) / victim price is EXPLORED (CPU only, plain pytest, never -n).

7xc3 restart (boot ...1110_010944): 231x ``FORMHP-VRAMBOSS ev=seat_book n=7|8 bedarf={0:704} regel=warten ... T(n) ungemessen`` -- CXXWARM needs bs6-8 to measure exactly
that, the seat book wants the measurement first (a circle); without luckily much free VRAM READY was never reached (points 2 and 4a).
Pinned:
  * HOLD on + unmeasured T(n) (or price) + the seat's bytes fit the chunk-fit avail above the near-OOM floor -> booked, rule ``erkundung-hold``, counter, own line ``FORMHP-SEATS EXPLORE-HOLD``;
  * HOLD off -> ``warten`` as today (the same ask); a measured gain <= price waits in the HOLD too (only the UNMEASURED is explored);
  * the physical limit stays hard: bytes above the chunk-fit avail (or an avail that is not measured fresh) -> NOT booked, named, counted; a seat at or below the live seats is no exploration;
  * ``formhp_seats.warm_hold``: all requests are warm phases' -> True; one foreign request, nothing running, unreadable -> False; ``SeatRuntime._ask`` carries it;
  * MUTANT without the physical check is caught.
"""

from __future__ import annotations

import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_seats as FS  # noqa: E402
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


def _ask(n_want, n_live, mib=704.0, base=6, hold=False):
    return H.SeatAsk(n_live=n_live, n_want=n_want, mib={0: mib}, why="test", base=base, warm_hold=hold)


@pytest.fixture(autouse=True)
def _clean():
    yield
    H.reset_for_tests()


def test_hold_on_an_unmeasured_seat_above_the_base_is_explored_and_booked(caplog):
    boss, h = _boss(free_mib=1200.0)   # 7xc3 B: f1197; plan line 1024 -> 176 over; hard floor 400 -> 800 over it; the seat needs 704
    with caplog.at_level(logging.INFO, logger=H.logger.name):
        g = boss.seat_book(_ask(7, 6, mib=704.0, hold=True))
    assert g.ok and g.rule == "erkundung-hold" and "CXXWARM-HOLD" in g.reason and "passen" in g.reason
    assert boss.counters.get("seat_explore_hold") == 1 and boss.seat_booked_mib(0) == 704.0
    assert g.victims_mib == pytest.approx(704.0 - 176.0, abs=1.0), "the victims are named as for any seat above the plan line"
    assert any(r.getMessage().startswith("FORMHP-SEATS EXPLORE-HOLD n=7 need=704 MiB") and "gebucht" in r.getMessage() for r in caplog.records)
    # formhp-sitze2-1111: between two admissions the mirror is re-measured (the fix covers ONE slow measurement INSIDE an event); the second event starts fresh again
    assert h.measure(free_mib=1200.0, src={"frei": "test"})
    g8 = boss.seat_book(_ask(8, 7, mib=300.0, hold=True))
    assert g8.ok and g8.rule == "erkundung-hold" and boss.seat_booked_mib(0) == 1004.0


def test_hold_off_the_same_ask_is_explored_too_formhp_z4seat_1115():
    """formhp-z4seat-1115 (Z4W2): outside the HOLD an unmeasured seat is no longer left waiting for its own measurement -- booked as ``erkundung`` within
    the same physical limit (before: ``warten ... ungemessen``, 24 waits, the bs8 load ran as bs2)."""
    boss, h = _boss(free_mib=1200.0)
    g = boss.seat_book(_ask(7, 6, mib=704.0, hold=False))
    assert g.ok and g.rule == "erkundung" and boss.counters.get("seat_explore_unmeasured") == 1 and boss.seat_booked_mib(0) == 704.0
    assert boss.counters.get("seat_explore_hold", 0) == 0


def test_the_measured_exploration_of_before_is_unchanged_with_and_without_the_hold():
    for hold in (False, True):
        boss, h = _boss(free_mib=1100.0)
        for _ in range(4):
            boss.note_seat_window(48, 44.5)
        boss.note_seat_life(60.0)
        boss._dest_jobs[-1] = [(100, 200.0), (200, 400.0), (300, 600.0)]
        g = boss.seat_book(_ask(7, 6, mib=432.0, hold=hold))
        assert g.ok and g.rule == "erkundung" and boss.counters.get("seat_explore") == 1, "T(7) unmeasured, price measured: the old exploration answers first"


def test_a_measured_gain_below_the_price_is_named_in_the_hold_too():
    boss, h = _boss(free_mib=1100.0)
    for _ in range(4):
        boss.note_seat_window(48, 44.5)
        boss.note_seat_window(56, 80.0)   # T(7) much worse
    boss.note_seat_life(60.0)
    boss._dest_jobs[-1] = [(100, 200.0), (200, 400.0), (300, 600.0)]
    g = boss.seat_book(_ask(7, 6, mib=432.0, hold=True))
    assert g.ok and g.rule == "anfrage" and "<=" in g.reason, "a request stands at the seat: named, not decisive (qwen-sitzraum-1223); a measured loss is no exploration"


def test_the_price_unmeasured_with_a_measured_gain_is_explored_with_and_without_the_hold():
    for hold, rule in ((True, "erkundung-hold"), (False, "erkundung")):
        boss, h = _boss(free_mib=1100.0, move_mib=0.0)   # no victim price measurable
        for _ in range(4):
            boss.note_seat_window(48, 44.5)
            boss.note_seat_window(56, 47.0)
        g = boss.seat_book(_ask(7, 6, mib=432.0, hold=hold))
        assert g.ok and g.rule == rule


def test_the_physical_limit_stays_hard_bytes_above_the_nvml_free_are_not_booked_and_named(caplog):
    boss, h = _boss(free_mib=600.0)   # 200 MiB over the near-OOM floor (400); the seat needs 704
    with caplog.at_level(logging.INFO, logger=H.logger.name):
        g = boss.seat_book(_ask(7, 6, mib=704.0, hold=True))
    assert not g.ok and g.rule == "warten" and "Grenze" in g.reason and "chunk-fit avail 200 MiB" in g.reason and "NVML 200" not in g.reason
    assert boss.counters.get("seat_explore_hold_refused") == 1 and boss.counters.get("seat_explore_hold", 0) == 0 and boss.seat_booked_mib(0) == 0.0
    assert any("EXPLORE-HOLD" in r.getMessage() and "NICHT gebucht" in r.getMessage() for r in caplog.records)


def test_a_free_that_is_not_measured_fresh_is_no_physical_proof():
    boss, h = _boss(free_mib=5000.0)
    h.clock = lambda: 1e9 + 1000.0   # the measurement is long stale
    g = boss.seat_book(_ask(7, 6, mib=704.0, hold=True))
    assert not g.ok and "chunk-fit avail fehlt/veraltet" in g.reason and boss.counters.get("seat_explore_hold_refused") == 1


def test_no_exploration_for_a_seat_at_or_below_the_live_seats_and_the_free_and_bestand_rules_come_first():
    boss, h = _boss(free_mib=2000.0)
    g = boss.seat_book(_ask(3, 2, mib=432.0, hold=True))
    assert g.ok and g.rule == "free"
    boss, h = _boss(free_mib=1100.0)
    g = boss.seat_book(_ask(5, 4, mib=432.0, hold=True))
    assert g.ok and g.rule == "bestand"
    boss, h = _boss(free_mib=1200.0)
    g = boss.seat_book(_ask(7, 7, mib=704.0, hold=True))   # n_want == n_live: nothing to explore
    assert not g.ok and g.rule == "warten" and boss.counters.get("seat_explore_hold", 0) == 0


def test_the_line_is_said_the_1st_and_every_16th(caplog):
    boss, h = _boss(free_mib=1200.0)
    with caplog.at_level(logging.INFO, logger=H.logger.name):
        for _ in range(33):
            boss._seat_mib.clear()
            boss.seat_book(_ask(7, 6, mib=300.0, hold=True))
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("FORMHP-SEATS EXPLORE-HOLD")]
    assert len(lines) == 3 and boss.counters["seat_explore_hold"] == 33


def test_mutant_without_the_physical_check_is_caught(monkeypatch):
    """MUTANT: the exploration books whatever the avail says. The physical-limit test's assertion turns red against it."""
    orig = H.Hauptverteiler._seat_explore_hold

    def mutant(self, a, need, victims, price, gain, why, n_new, fresh=True, probe_phys=None):
        return H.SeatGrant(True, n_new, victims, 0.0, 0.0, "mutant", "erkundung-hold")

    monkeypatch.setattr(H.Hauptverteiler, "_seat_explore_hold", mutant)
    boss, h = _boss(free_mib=600.0)
    g = boss.seat_book(_ask(7, 6, mib=704.0, hold=True))
    with pytest.raises(AssertionError):
        assert not g.ok, "the physical limit"
    monkeypatch.setattr(H.Hauptverteiler, "_seat_explore_hold", orig)
    boss, h = _boss(free_mib=600.0)
    assert not boss.seat_book(_ask(7, 6, mib=704.0, hold=True)).ok


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the HOLD seen from the scheduler process
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _sched(running=(), waiting=(), chunked=None):
    rb = types.SimpleNamespace(reqs=[types.SimpleNamespace(rid=r) for r in running])
    return types.SimpleNamespace(running_batch=rb, waiting_queue=[types.SimpleNamespace(rid=r) for r in waiting],
                                 chunked_req=types.SimpleNamespace(rid=chunked) if chunked else None)


def test_warm_hold_is_true_only_when_every_request_is_a_warm_phases():
    assert FS.warm_hold(_sched(running=["formhp-cxxwarm-bs6-0", "formhp-cxxwarm-bs6-1"], waiting=["formhp-cxxwarm-bs8-3"])) is True
    assert FS.warm_hold(_sched(running=["formhp-cxxwarm-bs6-0"], waiting=["agent-1"])) is False, "a foreign request: the HOLD is over"
    assert FS.warm_hold(_sched(running=["formhp-cxxwarm-bs6-0"], chunked="agent-2")) is False
    assert FS.warm_hold(_sched(running=["formhp-cxxwarm-bs6-0"], chunked="formhp-cxxwarm-prep-0")) is True
    assert FS.warm_hold(_sched()) is False, "nothing running: no HOLD claimed"
    assert FS.warm_hold(_sched(running=["HEALTH_CHECK_abc"])) is False, "a health probe alone is no warm phase"
    assert FS.warm_hold(_sched(running=["formhp-cxxwarm-bs6-0", "HEALTH_CHECK_abc"])) is True, "a health probe beside the phases does not end the HOLD"
    assert FS.warm_hold(None) is False and FS.warm_hold(object()) is False


def test_the_seat_runtime_ask_carries_the_hold_and_admission_cap_hands_the_scheduler_over():
    rt = object.__new__(FS.SeatRuntime)
    rt.live, rt.base = 6, 6
    assert rt._ask(7, {0: 704.0}, "w").warm_hold is False, "no scheduler seen yet"
    rt._warm_sched = _sched(running=["formhp-cxxwarm-bs6-0"])
    a = rt._ask(7, {0: 704.0}, "w")
    assert a.warm_hold is True and a.n_want == 7 and a.base == 6
    rt._warm_sched = _sched(running=["formhp-cxxwarm-bs6-0"], waiting=["agent"])
    assert rt._ask(7, {0: 704.0}, "w").warm_hold is False
    stub = types.SimpleNamespace(engaged=True, live=0, drain=lambda in_run=False: None, v100_seat_limit=lambda: None, want=lambda n: 6)
    old = FS._RT
    FS._RT = stub
    try:
        s = _sched(running=["formhp-cxxwarm-bs6-0"])
        assert FS.admission_cap(s, 1) == 6 and stub._warm_sched is s
    finally:
        FS._RT = old
