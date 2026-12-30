"""formhp-paket-s-1103 S1: the chunk room is held beside decoding seats while the measured break-even says so.

Bisect boot 230bd with package R off (``boot_weg2_dkrnfnvfp4bbar1sw311032117_3d7bdca996_1103_211808.D.log``): 726 room grows = 60 s on
the scheduler thread, 750 shrinks, fill 22.6 GiB/min host -> card, 132144 experts demoted; the linger ("keep ... for ... s after the last long prefill")
never ran (``may_linger`` is False while a decode runs), the give-back ran after every prefill (854x) and the next turn 1-2 s later lent again.
The hold keeps the room while holding is cheaper than giving back and lending again -- both sides measured, the window is their break-even.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_formhp_handback_1027 as HB  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20


def _red(check, *args) -> None:
    with pytest.raises(AssertionError):
        check(*args)


def _measured(monkeypatch, f, gap_ms=1200.0, relend_ms=636.0, cold=0.32, gaps=3):
    """230bd numbers: one-shot re-lend 636 ms (CHUNK-ROOM 'over the one-shot 636 ms'), decode cold share 0.32, turns 1-2 s apart."""
    monkeypatch.setattr(cf, "decode_cold_measured", lambda: True)
    monkeypatch.setattr(cf, "decode_cold_frac", lambda: cold)
    f.room_cost_ms = relend_ms
    f._s_gap_ms, f._s_gaps = gap_ms, gaps


def test_the_window_is_the_measured_break_even():
    assert cf.hold_window_ms(636.0, 0.32) == pytest.approx(1987.5)
    assert cf.hold_window_ms(None, 0.32) is None and cf.hold_window_ms(636.0, None) is None and cf.hold_window_ms(636.0, 0.0) is None


def test_unmeasured_gives_back_as_before(monkeypatch):
    f, ex = HB._held(monkeypatch)
    f.room(16384, 0, decode_live=True, long_queued=False)
    assert ex.transient < 2000 * MIB  # no measurement, no hold: HEAD's give-back


def test_repro_230bd_turns_within_the_break_even_keep_the_room(monkeypatch):
    f, ex = HB._held(monkeypatch)
    _measured(monkeypatch, f)
    h0 = int(cf.ROOM_HOLD["holds"])
    f.room(16384, 0, decode_live=True, long_queued=False)
    assert ex.transient == 2000 * MIB and int(cf.ROOM_HOLD["holds"]) == h0 + 1
    # the next turn's need measures the gap and ends the hold (kept, not released)
    r0 = int(cf.ROOM_HOLD["released"])
    f.clock = lambda: f._s_done_t + 1.5
    f._hold_note_need(f.clock())
    assert f._s_gaps == 4 and f._s_hold_t0 is None and int(cf.ROOM_HOLD["released"]) == r0
    assert f._s_gap_ms == pytest.approx(0.7 * 1200.0 + 0.3 * 1500.0)


def _gives_back_after_a_long_gap(monkeypatch, gap_ms, held_s):
    f, ex = HB._held(monkeypatch)
    _measured(monkeypatch, f, gap_ms=gap_ms)
    now = f.clock()
    f._s_done_t = now - held_s
    f.room(16384, 0, decode_live=True, long_queued=False)
    assert ex.transient < 2000 * MIB, ex.transient // MIB


def test_a_gap_beyond_the_break_even_gives_back(monkeypatch):
    _gives_back_after_a_long_gap(monkeypatch, gap_ms=3000.0, held_s=0.0)   # turns come slower than the break-even: no hold
    _gives_back_after_a_long_gap(monkeypatch, gap_ms=1200.0, held_s=2.5)   # this hold outlived the 1987-ms window: back


def test_danger_k1_a_hold_forever_mutant_goes_red(monkeypatch):
    """K1 danger: holding through a long decode phase. Mutant 'holds always' -> the long-gap check fails."""
    real = cf.ChunkFit._hold_beside

    def always(self, now, held, want, ex):
        real(self, now, held, want, ex)
        return True

    monkeypatch.setattr(cf.ChunkFit, "_hold_beside", always)
    _red(_gives_back_after_a_long_gap, monkeypatch, 3000.0, 0.0)


def test_no_hold_without_a_decode_or_on_an_over_lend(monkeypatch):
    f, ex = HB._held(monkeypatch)
    _measured(monkeypatch, f)
    f.room(16384, 0, decode_live=False, long_queued=False)  # nothing decodes: the old rules (no linger without a queued long prompt)
    assert ex.transient < 2000 * MIB
    f, ex = HB._held(monkeypatch)
    _measured(monkeypatch, f)
    f.room(16384, 0, decoding=True)  # the explicit decode-protect never waits
    assert ex.transient < 2000 * MIB


def test_switch_off_gives_back(monkeypatch):
    f, ex = HB._held(monkeypatch)
    _measured(monkeypatch, f)
    monkeypatch.setattr(cf, "room_hold_beside_on", lambda: False)
    f.room(16384, 0, decode_live=True, long_queued=False)
    assert ex.transient < 2000 * MIB


def test_the_decision_costs_microseconds(monkeypatch):
    f, ex = HB._held(monkeypatch)
    _measured(monkeypatch, f)
    d0, n0 = float(cf.ROOM_HOLD["decide_us"]), int(cf.ROOM_HOLD["decides"])
    for _ in range(200):
        f._hold_beside(f.clock(), 2000 * MIB, 0, ex)
    per = (float(cf.ROOM_HOLD["decide_us"]) - d0) / (int(cf.ROOM_HOLD["decides"]) - n0)
    assert per < 200.0, per  # host arithmetic + a throttled line (measured on the CPU test box; the line is throttled to 10 s)


def test_the_feature_effect_line_judges_the_net(monkeypatch):
    """review S F4: kept holds x the measured re-lend ms minus the decode cold price; an aged release is pure price."""
    from flliper.srt import feature_effect as fe
    from flliper.srt import feature_effect_lines as fel

    fe.reset_for_tests()
    fel.room_hold_start(1366 * MIB)
    fel.room_hold_end(1500.0, 0.32, False, 636.0)  # kept: +636 - 480
    f = fe._FEATURES[fel.RH]
    v, why, extra = fel._rh_verdict(f, 60.0)
    assert v == "OK" and "net_ms=156" in extra and "fill_avoided_upper_gib_per_min=1.33" in extra, (v, why, extra)
    fel.room_hold_start(1366 * MIB)
    fel.room_hold_end(2000.0, 0.32, True, 636.0)  # released: -640
    v, why, extra = fel._rh_verdict(f, 60.0)
    assert v == "IMPL_GAP" and "net_ms=-484" in extra, (v, why, extra)


def test_the_seed_cold_share_holds_until_measured_but_too_few_gaps_do_not(monkeypatch):
    """formhp-pbmin-1104 (230bl "HOLD BLOCKED ... reason=decode cold share not measured"): measure instead of block -- unmeasured, the window
    is priced with the seed (636 ms / 0.32 = 1987 ms > the 1200 ms gaps); the gaps stay a must."""
    f, ex = HB._held(monkeypatch)
    _measured(monkeypatch, f)
    monkeypatch.setattr(cf, "decode_cold_measured", lambda: False)  # the seed ROOM_DECODE_COLD_FRAC prices the window until measured
    f.room(16384, 0, decode_live=True, long_queued=False)
    assert ex.transient == 2000 * MIB
    f, ex = HB._held(monkeypatch)
    _measured(monkeypatch, f, gaps=cf.ROOM_GAP_MIN_SAMPLES - 1)
    f.room(16384, 0, decode_live=True, long_queued=False)
    assert ex.transient < 2000 * MIB



# ---------------------------------------------------------------------------------------------------------------------------------------------
# review S repros A-C, turned into regressions
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _tick_hold_release(monkeypatch, f, ex, T, strict=True):
    """One production cycle (formhp_scheduler_hooks.handback_tick: handback_start + handback_mark_end BEFORE fit.room): hold at T, aged release at
    T + 2.1 s, rows back 0.4 s later; returns the closed record."""
    ex.transient = 2000 * MIB
    f._s_done_t, f._s_hold_t0 = None, None
    f._room_retry_t, f._room_wait_held = -1e18, None  # compressed test time: the real-time residue wait of the previous cycle is over
    f.clock = lambda: T
    f._lend_open, f._lend_ms = True, 200.0  # review S v2: _lend_parts is NOT reset per cycle (the close resets it itself)
    ex.handback_start("prefill-done")
    ex.handback_mark_end(t=T)
    f.room(f.cap, 0, decode_live=True, long_queued=False)
    assert ex.transient == 2000 * MIB or not strict  # held (B: a cheaper measured re-lend may shorten the window below the gap: no hold)
    f.clock = lambda: T + 2.1
    ex.handback_start("prefill-done")
    ex.handback_mark_end(t=T + 2.1)
    f.room(f.cap, 0, decode_live=True, long_queued=False)
    assert ex.transient < 2000 * MIB or not strict  # aged past the window: released
    return ex._handback_log(T + 2.5)


def _hb_times_only_the_give_back(monkeypatch):
    f, ex = HB._held(monkeypatch)
    _measured(monkeypatch, f)
    T = f.clock()
    hb = _tick_hold_release(monkeypatch, f, ex, T)
    assert hb["ms"] == pytest.approx(400.0, abs=1.0), hb["ms"]  # the hold's 2100 ms are not in the hand-back
    c0 = f.room_cost_ms
    f._fold_handback(ex)
    assert f.room_cost_ms <= c0, (c0, f.room_cost_ms)


def test_review_A_the_hold_is_not_priced_into_the_handback(monkeypatch):
    _hb_times_only_the_give_back(monkeypatch)


def _window_stays_bounded(monkeypatch):
    f, ex = HB._held(monkeypatch)
    _measured(monkeypatch, f)
    w0 = cf.hold_window_ms(f.room_cost_ms, 0.32)
    T = f.clock()
    for i in range(30):
        _tick_hold_release(monkeypatch, f, ex, T + 10.0 * i, strict=False)
        f._fold_handback(ex)
        f._s_gap_ms, f._s_gaps = 1200.0, max(3, f._s_gaps)
    w = cf.hold_window_ms(f.room_cost_ms, 0.32)
    assert w <= 1.1 * w0, (w0, w)


def test_review_B_thirty_aged_releases_keep_the_window(monkeypatch):
    _window_stays_bounded(monkeypatch)


def test_danger_review_F1_an_open_record_mutant_goes_red(monkeypatch):
    monkeypatch.setattr(cf.ChunkFit, "_hold_discard_handback", staticmethod(lambda ex: None))
    _red(_hb_times_only_the_give_back, monkeypatch)


def _decode_end_accounts_the_hold(monkeypatch):
    f, ex = HB._held(monkeypatch)
    _measured(monkeypatch, f)
    T = f.clock()
    f.clock = lambda: T
    r0, ms0 = int(cf.ROOM_HOLD["released"]), float(cf.ROOM_HOLD["hold_ms"])
    f.room(f.cap, 0, decode_live=True, long_queued=False)
    assert f._s_hold_t0 is not None
    f.clock = lambda: T + 0.5
    f.room(f.cap, 0, decode_live=False, long_queued=False)  # the decode ended: the give-back runs
    assert ex.transient < 2000 * MIB
    assert f._s_hold_t0 is None and int(cf.ROOM_HOLD["released"]) == r0 + 1
    f.clock = lambda: T + 60.0
    f._hold_note_need(f.clock())  # the idle minute is no hold time
    assert float(cf.ROOM_HOLD["hold_ms"]) - ms0 == pytest.approx(500.0, abs=1.0)


def test_review_C_a_hold_ended_by_another_give_back_is_accounted(monkeypatch):
    _decode_end_accounts_the_hold(monkeypatch)


def test_danger_review_F2_no_hold_end_mutant_goes_red(monkeypatch):
    real = cf.ChunkFit._hold_end

    def only_aged(self, now, released):
        import inspect
        if released and inspect.stack()[1].function == "room":
            return None  # the mutant: the other give-backs do not account the hold
        return real(self, now, released)

    monkeypatch.setattr(cf.ChunkFit, "_hold_end", only_aged)
    _red(_decode_end_accounts_the_hold, monkeypatch)


def test_review_F3_a_stale_re_lend_cost_does_not_hold(monkeypatch):
    f, ex = HB._held(monkeypatch)
    _measured(monkeypatch, f)
    f._cost_t = f.clock() - cf.ROOM_COST_TTL_S - 1.0
    f.room(16384, 0, decode_live=True, long_queued=False)
    assert ex.transient < 2000 * MIB



# ---------------------------------------------------------------------------------------------------------------------------------------------
# review S v2 ("Urteil v2") repros E / F, turned into regressions
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _tick(f, ex, t):
    f.clock = lambda: t
    ex.handback_start("prefill-done")
    ex.handback_mark_end(t=t)
    f.room(f.cap, 0, decode_live=True, long_queued=False)


def _a_working_record_survives_the_hold(monkeypatch):
    import time as _time

    f, ex = HB._held(monkeypatch)
    _measured(monkeypatch, f)
    ex.handback_start("last-chunk")
    hb = ex._handback
    hb["shrink_ms"], hb["arena_mib"], hb["t_back"], hb["t_issue"] = 31.0, 444.0, _time.monotonic(), _time.monotonic()
    _tick(f, ex, f.clock())
    assert ex.transient == 2000 * MIB  # held
    assert ex._handback is hb and hb["t_end"] is None and hb["shrink_ms"] == 31.0  # re-stamped, the shrink and the issued fill stay


def test_review2_E_a_record_with_a_shrink_or_an_issued_fill_is_not_dropped(monkeypatch):
    _a_working_record_survives_the_hold(monkeypatch)


def test_danger_review2_F1a_drop_on_rows_only_mutant_goes_red(monkeypatch):
    def rows_only(ex):
        hb = getattr(ex, "_handback", None)
        if isinstance(hb, dict) and int(hb.get("rows", 0) or 0) == 0 and int(hb.get("fills", 0) or 0) == 0:
            ex._handback = None

    monkeypatch.setattr(cf.ChunkFit, "_hold_discard_handback", staticmethod(rows_only))
    _red(_a_working_record_survives_the_hold, monkeypatch)


def _chain_cost(monkeypatch, n_turns):
    import types as _types

    f, ex = HB._held(monkeypatch)
    _measured(monkeypatch, f)
    T = f.clock()
    f._lend_open, f._lend_ms, f._lend_parts = True, 200.0, 1
    _tick(f, ex, T)
    for i in range(n_turns):  # the next turn inside the window: need (kept), a 70-ms top-up grow, prefill done -> hold again
        t = T + 1.2 * (i + 1)
        f._hold_note_need(t)
        f._note_lend(_types.SimpleNamespace(ms=70.0, converted=0))
        _tick(f, ex, t + 0.3)
    ex.last_handback = {"ms": 400.0, "shrink_ms": 30.0, "fill_ms": 10.0, "ms_total": 400.0, "lent_mib": 1366.0}
    f._fold_handback(ex)
    return f.room_cost_ms


def _kept_chains_price_per_lend(monkeypatch):
    a, c = _chain_cost(monkeypatch, 0), _chain_cost(monkeypatch, 40)
    assert c <= 1.1 * a, (a, c)


def test_review2_F_a_chain_of_kept_holds_is_priced_per_lend(monkeypatch):
    _kept_chains_price_per_lend(monkeypatch)


def test_danger_review2_F1b_no_lend_part_mutant_goes_red(monkeypatch):
    real = cf.ChunkFit._hold_note_need

    def no_part(self, now):
        parts = int(self._lend_parts)
        real(self, now)
        self._lend_parts = parts  # the mutant: a kept hold adds no lend part

    monkeypatch.setattr(cf.ChunkFit, "_hold_note_need", no_part)
    _red(_kept_chains_price_per_lend, monkeypatch)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# formhp-paket-s-follow-1104: review S v3 KANN points K1 (repro H inverted) and K2
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _need_like_production(f, ex, t, with_ex=True):
    """The need side of room(): _fold_handback, handback_reuse (closes an open record INTERRUPTED), _hold_note_need."""
    f.clock = lambda: t
    f._fold_handback(ex)
    if ex.transient > 0 or getattr(ex, "_handback", None) is not None:
        ex.handback_reuse()
    f._hold_note_need(t, ex) if with_ex else f._hold_note_need(t)


def _one_part_per_kept_turn(monkeypatch, with_ex=True):
    import time as _time

    f, ex = HB._held(monkeypatch)
    _measured(monkeypatch, f)
    T = f.clock()
    f._lend_open, f._lend_ms, f._lend_parts = True, 200.0, 1
    ex.handback_start("last-chunk")
    ex._handback["shrink_ms"], ex._handback["t_back"] = 31.0, _time.monotonic()  # real work: re-stamped, not dropped
    _tick(f, ex, T)
    assert ex._handback is not None
    _need_like_production(f, ex, T + 1.2, with_ex)  # reuse closes it INTERRUPTED
    f.clock = lambda: T + 1.3
    f._fold_handback(ex)  # the next room() call folds the INTERRUPTED record: its part
    assert f._lend_parts == 2, f._lend_parts  # one kept turn = one part (review v3 repro H: 3)


def test_follow_K1_a_restamped_record_counts_one_part(monkeypatch):
    _one_part_per_kept_turn(monkeypatch, with_ex=True)
    _one_part_per_kept_turn(monkeypatch, with_ex=False)  # a caller without ex: the hold's own re-stamp flag decides


def test_danger_follow_K1_double_part_mutant_goes_red(monkeypatch):
    monkeypatch.setattr(cf.ChunkFit, "_hold_part_counted_by_record", lambda self, ex: False)
    _red(_one_part_per_kept_turn, monkeypatch)


def _owed_rest_is_not_held(monkeypatch):
    f, ex = HB._held(monkeypatch)
    _measured(monkeypatch, f)
    ex.room_owed = True  # the card could not pay the rest back: the stepped repayment must go on
    f.room(16384, 0, decode_live=True, long_queued=False)
    assert ex.transient < 2000 * MIB


def test_follow_K2_an_owed_rest_is_not_held(monkeypatch):
    _owed_rest_is_not_held(monkeypatch)
    f, ex = HB._held(monkeypatch)  # the same state without the owed flag holds
    _measured(monkeypatch, f)
    ex.room_owed = False
    f.room(16384, 0, decode_live=True, long_queued=False)
    assert ex.transient == 2000 * MIB


def _small_rest_need_counts_its_part(monkeypatch):
    """review S follow, Nachtrag 3 (repro I inverted): a kept turn whose need is a SMALL rest (target < ROOM_MIN_ROWS: no handback_reuse, the
    re-stamped record stays open) still counts its lend part."""
    import time as _time

    f, ex = HB._held(monkeypatch)
    _measured(monkeypatch, f)
    T = f.clock()
    f._lend_open, f._lend_ms, f._lend_parts = True, 200.0, 1
    ex.handback_start("last-chunk")
    ex._handback["shrink_ms"], ex._handback["t_back"] = 31.0, _time.monotonic()  # real work: re-stamped
    _tick(f, ex, T)
    assert ex._handback is not None and f._s_hold_t0 is not None
    monkeypatch.setattr(cf, "room_small_rest_on", lambda: True)
    monkeypatch.setattr(cf, "room_min_saved_chunks", lambda: 1)
    f.clock = lambda: T + 1.2
    f.room(64, 900, decode_live=True, long_queued=False)  # the next turn: a small rest that does not fit 64 rows
    assert f._s_hold_t0 is None  # the kept hold ended
    assert f._lend_parts == 2, f._lend_parts  # its part counted (Nachtrag 3: 1 -- nobody counted)


def test_follow_I_a_small_rest_need_counts_the_kept_part(monkeypatch):
    _small_rest_need_counts_its_part(monkeypatch)


def test_danger_follow_I_open_record_counts_as_counted_mutant_goes_red(monkeypatch):
    real = cf.ChunkFit._hold_part_counted_by_record

    def open_counts(self, ex):
        if ex is not None and getattr(ex, "_handback", None) is not None:
            return True  # the mutant: the v1 rule "record open -> already counted"
        return real(self, ex)

    monkeypatch.setattr(cf.ChunkFit, "_hold_part_counted_by_record", open_counts)
    _red(_small_rest_need_counts_its_part, monkeypatch)
