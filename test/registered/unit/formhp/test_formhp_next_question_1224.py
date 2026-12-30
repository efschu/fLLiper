# SPDX-License-Identifier: Apache-2.0
"""qwen-1224 (FORMHP-NEXT-QUESTION): the place of the next short question is there before the question comes.

Start 16g2 (7a43071145), 24.12.2026, eight sessions: "kleiner_durchgang=21(von 1101)" behind nearly every pass, the next question of 184 rows borrowed 762 and again 762 MiB, 450 ms on the scheduler
thread with every session standing. The item could keep what lay free, and what a loan left of rows the driver had; the rows a loan lends to the pass pool are not among them. The real Hauptverteiler over the ceiling's
interface (test_formhp_surplus_f2_1109), then over the real arena and executor (test_formhp_surplus_experts_1109)."""
from __future__ import annotations

import inspect
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

import test_formhp_surplus_f2_1109 as F2
from flliper.srt import formhp_chunk_fit as CF
from flliper.srt import formhp_kv_elastic as KE
from flliper.srt import formhp_vram_haus as VH
from flliper.srt.formhp_pf2b_switches import NAMES
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")
boss = pytest.fixture(F2.boss.__wrapped__ if hasattr(F2.boss, "__wrapped__") else F2.boss)
MIB, LV = 1 << 20, 126.6


class Rows(F2.FakeCeiling):
    """... with the partner cards' free places and the experts that move out of rows before they go."""

    def __init__(self, places=10 ** 6, states=("ready",), **k):
        super().__init__(level_mib=LV, k_cap=134, k_max=160, **k)
        self.arena.slots_boot, self.places, self.states, self.asked, self.blocked, self.free = 111, places, list(states), [], False, None

    def victims_without_place(self, mib):
        return max(0, int(-(-mib // self._lv)) * 48 - self.places)

    def clear_rows_for(self, mib):
        self.asked.append(int(round(mib / self._lv)))
        return (self.states.pop(0) if len(self.states) > 1 else self.states[0]), "named"

    def surplus_blocked(self):
        return self.blocked

    def shrink_ceiling(self, mib):
        freed, note = super().shrink_ceiling(mib)
        if self.free is not None:
            self.free[0] += freed
        return freed, note


@pytest.fixture(autouse=True)
def _clock(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_REFILL_HARD_LINE", "1")
    for k in (CF.SMALL_PASS_ROOM_ENV, CF.SMALL_PASS_ROWS_ENV, VH.NEXT_QUESTION_ENV):
        monkeypatch.delenv(k, raising=False)
    t = [1000.0]
    monkeypatch.setattr(VH, "time", types.SimpleNamespace(monotonic=lambda: t[0], perf_counter=lambda: t[0], time=lambda: t[0]))
    return t


def _fit(price_mib):
    CF._ACTIVE_FIT[:] = [types.SimpleNamespace(cap=16384, _pend=None, demand_fit=lambda: None, _need_fn=lambda hull, live=True: (lambda r: int(price_mib(r) * MIB)), _pend_price_floor=lambda: 0)]


def _card(boss, free, **k):
    """The card with ``free`` MiB (less the books), the hard line at 400, the item priced 1 110."""
    F2._acct(900.0)
    _fit(lambda r: 1110.0)
    ex = boss.surplus_exec = Rows(**k)
    ex.free = [float(free)]
    boss.surplus_probe = lambda: {"avail_mib": ex.free[0], "line_mib": 400.0, "prefill_waits": False, "note": "test"}
    return ex


def _tick(boss, t, n=1, waits=False):
    out = 0.0
    for _ in range(n):
        t[0] += 0.05
        out += boss.next_question_tick(waits)
    return out


def test_eight_sessions_the_place_comes_once_and_stays(boss, _clock):
    """409 MiB measured, 9 of 1 110 over the line. What is missing are nine levels; the experts in them move first."""
    ex = _card(boss, 409.0, states=["moving", "moving", "ready"])
    boss.surplus_event("handback-closed")
    assert ex.given == [] and "1101 MiB fehlen von 1110" in boss._nq_due
    assert _tick(boss, _clock) == 0.0 and ex.asked == [9] and ex.given == []                       # they are on their way, the 5090 answers for them: the rows stay
    assert _tick(boss, _clock, 14) == pytest.approx(9 * LV) and ex.asked == [9, 9, 9]              # four looks a second, not twenty
    assert ex.arena.k_cap == 125 and boss._nq_due == ""
    assert _tick(boss, _clock, 200) == 0.0 and ex.asked == [9, 9, 9]                               # it is there: nobody looks any more
    out = boss.surplus_event("handback-closed")                                                    # the next question ran in it and went
    assert out["grown"] == 0.0 and boss._nq_due == "" and ex.arena.k_cap == 125 and ex.free[0] - 400 >= 1110


def test_nothing_due_is_one_look_at_an_attribute(boss, _clock, monkeypatch):
    monkeypatch.setattr(boss, "_surplus_ex", lambda: 1 / 0)
    assert boss._nq_due == "" and _tick(boss, _clock, 5) == 0.0


@pytest.mark.parametrize("who", ["a question waits", "a pass is running", "the room stands", "a loan is out", "a seat waits", "a seat is being laid", "rows on their way", "a hand-back or a fill"])
def test_never_in_front_of_somebody(boss, _clock, who):
    ex = _card(boss, 409.0)
    boss.surplus_event("handback-closed")
    a, waits = VH._CARDS[0], who == "a question waits"
    undo = None
    if who == "a pass is running":
        undo, a.state = a.state, VH.IN_USE
    elif who == "the room stands":
        undo, a.state = a.state, VH.STANDING
    elif who == "a loan is out":
        ex.transient = 762 * MIB
    elif who == "a seat waits":
        boss.seat_waiters = [F2.SeatRt(blocked=2)._waiter]
    elif who == "a seat is being laid":
        boss.seat_waiters = [F2.SeatRt(serving=True)._waiter]
    elif who == "rows on their way":
        ex._busy = "map-up"
    elif who == "a hand-back or a fill":
        ex.blocked = True
    assert _tick(boss, _clock, 40, waits=waits) == 0.0 and ex.asked == [] and ex.given == [] and boss._nq_due
    if undo is not None:
        a.state = undo
    ex.transient, ex._busy, ex.blocked, boss.seat_waiters = 0, None, False, []
    assert _tick(boss, _clock, 6) == pytest.approx(9 * LV)                                         # .. and when they are through, it comes


@pytest.mark.parametrize("places, levels", [(9 * 48, 9), (9 * 48 - 1, 8), (3 * 48 + 5, 3), (47, 0), (0, 0)])
def test_nobody_goes_to_the_cpu_for_it(boss, _clock, places, levels):
    """Whoever leaves the 5090 for the item has a place on a partner card in his layer; where those are full the item stays smaller."""
    ex = _card(boss, 409.0, places=places)
    boss.surplus_event("handback-closed")
    assert _tick(boss, _clock, 60) == pytest.approx(levels * LV) and ex.asked == ([levels] if levels else [])
    if not levels:
        assert boss._nq_due == "" and sum("kein freier Platz auf einer Partnerkarte" in l for l in VH._LOG.lines) == 1


def test_experts_that_do_not_come_away_keep_their_rows(boss, _clock):
    ex = _card(boss, 409.0, states=["moving"])
    boss.surplus_event("handback-closed")
    assert _tick(boss, _clock, 150) == 0.0 and boss._nq_due                                        # nobody waits for it: ten seconds
    assert _tick(boss, _clock, 100) == 0.0 and ex.given == [] and boss._nq_due == ""               # .. then the next pass's end asks again
    assert 30 <= len(ex.asked) <= 44                                                              # (a look every quarter of a second, the clock here goes in twentieths)
    ex.states = ["no_place"]
    boss.surplus_event("handback-closed")
    assert _tick(boss, _clock, 40) == 0.0 and ex.given == []


@pytest.mark.parametrize("reserve", [0, 2048])
def test_it_is_booked_with_the_main_distributor_and_the_users_reserve_is_not_touched(boss, _clock, reserve):
    """The measurement as the planner makes it (formhp_chunk_fit.measure_event_avail): the books, the user's reserve among them, are off the free bytes, and the hard line holds the reserve once more."""
    driver = [float(reserve + 409 + 477)]                                                          # what the card itself has free: the reserve, and what start 16g2 had beside its books
    ex = _card(boss, 0.0)
    real = ex.shrink_ceiling
    ex.shrink_ceiling = lambda mib: (lambda got: (driver.__setitem__(0, driver[0] + got[0]), got)[1])(real(mib))
    boss.surplus_probe = lambda: {"avail_mib": driver[0] - 477 - reserve, "reserve_mib": float(reserve), "line_mib": 400.0 + reserve, "prefill_waits": False, "note": "test"}
    VH.arm(0, 32607.0)
    boss.surplus_event("handback-closed")
    assert _tick(boss, _clock, 10) == pytest.approx(9 * LV)                                        # as many levels with a reserve as without one
    assert driver[0] >= reserve + 400 + 477 + 1110                                                 # .. and above the reserve, the hard line and the books lies the next question's place
    boss.surplus_event("handback-closed")
    assert boss.konten()[0]["posten"][VH.NEXT_PASS] == pytest.approx(1110.0) and boss._nq_due == ""


def test_the_plan_is_the_floor(boss, _clock):
    ex = _card(boss, 409.0)
    ex.arena.k_cap = 113
    boss.surplus_event("handback-closed")
    assert _tick(boss, _clock, 10) == pytest.approx(2 * LV) and ex.arena.k_cap == 111
    boss.surplus_event("handback-closed")
    assert _tick(boss, _clock, 10) == 0.0 and boss._nq_due == ""


def test_a_wider_question_has_a_wider_place(boss, _clock, monkeypatch):
    """FLLIPER_FORMHP_SMALL_PASS_ROWS in the running server: the item grows at the next pass's end, and shrinks again behind it."""
    ex = _card(boss, 1510.0)
    _fit(lambda r: 700.0 + 0.4 * r)
    boss.surplus_event("handback-closed")
    assert boss._nq_due == "" and boss._next_pass[0] == pytest.approx(700 + 409.6)
    monkeypatch.setenv(CF.SMALL_PASS_ROWS_ENV, "2816")
    assert CF.small_pass_rows() == 2816 and CF.small_pass_room_mib() == pytest.approx(700 + 0.4 * 2816, abs=1)      # over the 1 536 the place of 1 024 rows may ask for
    boss.surplus_event("handback-closed")
    assert _tick(boss, _clock, 10) == pytest.approx(6 * LV) and ex.free[0] - 400 >= CF.small_pass_room_mib()
    monkeypatch.setenv(CF.SMALL_PASS_ROWS_ENV, "1024")
    assert boss.surplus_event("handback-closed")["grown"] == pytest.approx(5 * LV)                 # the experts take back what the narrow one leaves
    for text, rows in (("", 1024), ("viel", 1024), ("3", 64), ("4096", 4096)):
        monkeypatch.setenv(CF.SMALL_PASS_ROWS_ENV, text)
        assert CF.small_pass_rows() == rows


def test_the_switches(boss, _clock, monkeypatch):
    assert VH.NEXT_QUESTION_ENV in NAMES and CF.SMALL_PASS_ROWS_ENV in NAMES
    ex = _card(boss, 409.0)
    boss.surplus_event("handback-closed")
    monkeypatch.setenv(VH.NEXT_QUESTION_ENV, "0")
    assert _tick(boss, _clock, 10) == 0.0 and ex.asked == [] and boss._nq_due == ""
    monkeypatch.setenv(CF.SMALL_PASS_ROOM_ENV, "0")                                                # no item, no place for it
    monkeypatch.delenv(VH.NEXT_QUESTION_ENV)
    ex = _card(boss, 409.0)
    boss.surplus_event("handback-closed")
    assert boss._nq_due == "" and _tick(boss, _clock, 10) == 0.0


def test_an_error_leaves_the_loan_as_it_was(boss, _clock):
    ex = _card(boss, 409.0)
    boss.surplus_event("handback-closed")
    ex.clear_rows_for = lambda mib: 1 / 0
    assert _tick(boss, _clock, 10) == 0.0 and boss._nq_due == "" and ex.arena.k_cap == 134


def test_the_kv_tick_asks_behind_the_surplus_and_says_who_waits():
    src = inspect.getsource(KE.scheduler_tick)
    a, b, c = src.index("_first_token_waits = first_token_waits(sched)"), src.index("_sdel()"), src.index("_nqt(bool(ex._first_token_waits))")
    assert a < b < src.index("release_tick(ex)") < c < src.index("room_copy_tick(ex)")


def test_the_real_arena_gives_whole_levels_and_the_experts_have_a_home(boss, _clock, monkeypatch):
    import test_formhp_surplus_experts_1109 as SE

    w = SE._world(va=6)
    ex, lv = w.ex, w.ex.level_mib()
    assert ex.grow_ceiling(3 * lv)[0] > 0
    ex.land()                                                                                      # the CPU's three of each layer take the new rows
    host = lambda: [int((SE.np.asarray(t) == KE.TIER_HOST).sum()) for t in w.mirror.tier_of]       # noqa: E731
    k, cap = int(ex.k), int(ex.arena.k_cap)
    assert cap == int(ex.arena.slots_boot) + 3 and k == cap and host() == [k, k]
    F2._acct(900.0)
    boss.surplus_exec = ex
    free = [400.0]
    m0 = ex.arena.mapped(k)
    boss.surplus_probe = lambda: {"avail_mib": free[0] + (m0 - ex.arena.mapped(int(ex.k))) / MIB, "line_mib": 400.0, "prefill_waits": False, "note": "test"}
    _fit(lambda r: 2 * lv)
    monkeypatch.setattr(KE, "_places_to_live_in", lambda drv: {l: 40 for l in range(w.L)})
    boss.surplus_event("handback-closed")
    assert boss._nq_due and _tick(boss, _clock, 10) == pytest.approx(2 * lv)
    assert int(ex.arena.k_cap) == cap - 2 and int(ex.k) == k - 2 and boss._nq_due == "" and host() == [k - 2, k - 2]
    assert boss.surplus_probe()["avail_mib"] - 400 >= 2 * lv * 0.999                                # the next question's bytes lie there
    SE.kt._host_bytes_match(w)
    monkeypatch.setattr(KE, "_places_to_live_in", lambda drv: {l: 0 for l in range(w.L)})
    _fit(lambda r: 4 * lv)
    boss.surplus_event("handback-closed")
    assert _tick(boss, _clock, 10) == 0.0 and int(ex.arena.k_cap) == cap - 2                        # the partner cards are full: it stays as it is
