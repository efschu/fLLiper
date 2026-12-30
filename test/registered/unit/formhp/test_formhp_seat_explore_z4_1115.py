# SPDX-License-Identifier: Apache-2.0
"""formhp-z4seat-1115: a fresh boot must not wait for a measurement the waiting request itself would make (CPU only, plain pytest, never -n).

Boot 568f31e972 (Z4W2) D-Log Z.72765/72766: ``SEAT-PHYS wait: 7 seats wanted, 2 granted ... Gewinn/Preis nicht belegt: T(0) ungemessen`` and, one ask later,
``8 seats wanted, 2 granted ... T(1)=21.2 ms T(8)=52.8 ms; der Request wartet`` -- 24 such lines, the bs8 load ran as bs2, 6 seats free.
Two defects, both in ``formhp_vram_haus``:
  * ``seat_gain_price`` asked for T(0) when nothing ran: a decode window of bs 0 does not exist (``note_seat_window``: bs >= 1), so no ask from an empty batch above the base
    could ever have a gain -- the rate of an empty batch is 0, its T is not needed;
  * outside the CXXWARM-HOLD an UNMEASURED gain or price (fresh boot: no T(n), no seat lifetime, no victim cost) was a WAIT -- the measurement needs the seat. The seat is
    booked as ``erkundung`` (the first WAIT_MIN_SAMPLES windows of this bs are the measurement); a MEASURED gain <= price still waits.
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


def _ask(n_want, n_live, mib=704.0, base=6, hold=False):
    return H.SeatAsk(n_live=n_live, n_want=n_want, mib={0: mib}, why="test", base=base, warm_hold=hold)


@pytest.fixture(autouse=True)
def _clean():
    yield
    H.reset_for_tests()


def test_an_empty_batch_has_a_rate_of_zero_not_an_unmeasured_t0():
    g, p, why = H.seat_gain_price(0, 7, {7: 48.0}, 2.95, None, None)
    assert g is not None and g > 0 and "ungemessen" not in why, (g, p, why)


def test_the_fresh_boot_ask_from_an_empty_batch_above_the_base_is_booked_not_left_at_2_granted():
    """RED on 568f31e972 (Z.72766): ``wartet ... T(0) ungemessen``."""
    boss, h = _boss(free_mib=1200.0)
    g = boss.seat_book(_ask(7, 0, mib=704.0))
    assert g.ok, g.reason
    assert g.rule in ("erkundung", "gewinn"), g.rule


def test_a_measured_gain_with_an_unmeasured_price_is_explored_outside_the_hold():
    """RED on 568f31e972 (Z.72773): ``T(1)=21.2 ms T(8)=52.8 ms; der Request wartet`` -- the price (victim cost / seat lifetime) is unmeasured on a fresh boot."""
    boss, h = _boss(free_mib=1100.0, move_mib=0.0)
    for _ in range(4):
        boss.note_seat_window(8, 21.2)     # T(1)
        boss.note_seat_window(64, 52.8)    # T(8)
    g = boss.seat_book(_ask(8, 1, mib=432.0))
    assert g.ok and g.rule == "erkundung", (g.ok, g.rule, g.reason)


def test_a_measured_gain_below_the_price_waits_while_nobody_stands_at_the_seat():
    """... and is named only when somebody does (qwen-sitzraum-1223: 32 of 56 refused seats of 7.12.-18.12. were this)."""
    boss, h = _boss(free_mib=1100.0)
    for _ in range(4):
        boss.note_seat_window(48, 44.5)
        boss.note_seat_window(56, 80.0)   # T(7) much worse
    boss.note_seat_life(60.0)
    boss._dest_jobs[-1] = [(100, 200.0), (200, 400.0), (300, 600.0)]
    g = boss.seat_book(_ask(7, 7, mib=432.0))
    assert not g.ok and g.rule == "warten" and "<=" in g.reason
    g = boss.seat_book(_ask(7, 6, mib=432.0))
    assert g.ok and g.rule == "anfrage" and "<=" in g.reason


def test_a_seat_at_or_below_the_live_seats_is_no_exploration():
    boss, h = _boss(free_mib=1100.0, move_mib=0.0)
    g = boss.seat_book(_ask(6, 6, mib=432.0, base=2))
    assert not (g.ok and g.rule == "erkundung")


def test_the_z4w2_picture_a_refused_3_pair_ask_names_what_still_fits_so_the_runtime_can_ask_with_fewer_pairs():
    """Z4W2: warm_hold off, live=0, 7 seats wanted, need 2106 MiB (3 x 702) above the free over the plan line (~1330): the seat runtime's step-down
    (``formhp_seats.py`` ``grant.fit_mib`` -> one re-ask with fewer pairs) needs the refusal's NUMBER. RED before: ``warten`` with ``fit_mib=None`` (the refusal never
    named it, so the request waited minutes at 2 granted)."""
    boss, h = _boss(free_mib=1330.0 + 1024.0 - 1024.0 + 400.0, move_mib=0.0)   # ~1730 free: 1330 over the 400 floor ... the 2106 MiB ask does not fit
    g = boss.seat_book(_ask(7, 0, mib=2106.0))
    assert not g.ok, "2106 MiB do not fit physically in this card state"
    assert g.fit_mib is not None and g.fit_mib >= 702.0, f"the refusal must name what still fits (>= one pair of 702 MiB): {g.fit_mib}"
    g2 = boss.seat_book(_ask(4, 0, mib=int(g.fit_mib // 702) * 702.0 or 702.0))   # the runtime's second ask with fewer pairs, at or below the base
    assert g2.ok, g2.reason


# ---- review of 5992667dc8 ----------------------------------------------------------------------------------------------------------------------------
def test_a_measured_loss_holds_back_a_seat_nobody_waits_for_and_no_request_that_does():
    """Review A1 let a measured loss (T(7) worse than T(6)) keep the seat shut. qwen-sitzraum-1223 (SCHEDULER_RULES R2): not for a request that stands at it -- the figure is named only."""
    boss, h = _boss(free_mib=1100.0, move_mib=0.0)   # no victim price measurable
    for _ in range(4):
        boss.note_seat_window(48, 44.5)
        boss.note_seat_window(56, 90.0)   # n/T falls: gain < 0
    g = boss.seat_book(_ask(7, 7, mib=432.0))
    assert not g.ok and g.rule == "warten", (g.ok, g.rule, g.reason)
    g = boss.seat_book(_ask(7, 6, mib=432.0))
    assert g.ok and g.rule == "erkundung", (g.ok, g.rule, g.reason)


def test_the_cold_price_of_an_empty_batch_is_zero_not_a_made_up_t0():
    """Review A2: with n_now = 0 the rate is 0, so the cold price is 0. RED on 5992667dc8: ``tcur.get(0, 1.0)`` = 1 ms made it ~26000 tok/s and the measured gain lost."""
    boss, h = _boss(free_mib=1100.0)
    for _ in range(4):
        boss.note_seat_window(56, 47.0)   # T(7)
    boss.note_seat_life(60.0)
    boss._dest_jobs[-1] = [(100, 200.0), (200, 400.0), (300, 600.0)]
    boss._eff_lent, boss._eff_free = [100.0] * 8, [10.0] * 8     # a lent room costs the decode a lot (cold rate), measured
    g = boss.seat_book(_ask(7, 0, mib=432.0))
    assert g.ok and g.rule in ("gewinn", "erkundung"), (g.ok, g.rule, g.reason)
    assert not (g.rule == "warten")


def test_the_victim_price_falls_back_to_the_measured_job_cost_line_of_all_destinations():
    """Review A6: the CPU line needs 3 PURE CPU jobs (none while partner places are free); the household's job cost line over all relocation jobs is a measurement too.
    With it the price is measurable and named: a small one books the seat as ``gewinn``, a big one is said and the request gets its seat all the same (``anfrage``, qwen-sitzraum-1223); without a
    request it decides."""
    for per_move, pays in ((0.5, True), (5000.0, False)):
        boss, h = _boss(free_mib=1100.0, move_mib=2.6)
        h.measure(move_ms_per_slot=per_move, move_fixed_ms=0.0)
        for _ in range(4):
            boss.note_seat_window(48, 44.5)
            boss.note_seat_window(56, 47.0)
        boss.note_seat_life(60.0)
        assert boss.dest_cost(-1, 10) is None, "no pure CPU line"
        g = boss.seat_book(_ask(7, 6, mib=432.0))
        assert g.ok and g.rule == ("gewinn" if pays else "anfrage") and g.price_ms > 0.0, (per_move, g.rule, g.reason)


def test_a_measured_gain_with_an_unmeasurable_price_opens_the_seat_every_time():
    """Review A6 (c) opened it once (its own victims' jobs were to make the price measurable) and let the NEXT ask wait. Device 23.12.: no job ever made it, two of eight waited 6 s
    (qwen-sitzraum-1223)."""
    boss, h = _boss(free_mib=1100.0, move_mib=0.0)
    for _ in range(4):
        boss.note_seat_window(48, 44.5)
        boss.note_seat_window(56, 47.0)
    g1 = boss.seat_book(_ask(7, 6, mib=432.0))
    assert g1.ok and g1.rule == "erkundung"
    g2 = boss.seat_book(_ask(7, 6, mib=432.0))
    assert g2.ok and g2.rule == "erkundung", (g2.rule, g2.reason)
