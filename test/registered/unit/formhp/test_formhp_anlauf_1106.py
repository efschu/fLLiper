# SPDX-License-Identifier: Apache-2.0
"""§95 FORMHP-ANLAUF + the decode's cold lookups priced per batch width (plan-1106 item 3, 230ed/230ei/230ej first minutes after READY).

Pinned here (CPU only, plain pytest, never -n):
  * Anlauf: steady level (late minutes, else provisional lowest), anlauf_s = first minute of the settled tail, not_reached while the last minute is above the line,
    0 without a start-up excess; the minute line (curve with lines and lent share) once per completed minute; FEATURE-EFFECT ``anlauf``; the switch;
  * HostIdle feeds a MEASURED card (``card_src=waited`` and the exact line) and never the table value (``best``);
  * the decode classes book cold lookups at the reference width: the same per-request cold at bs 6 / bs 2 reads as the same class level, lent / free ratio ~1
    (before: bs 2 rounds read 1/3 of bs 6 rounds -> a +186 % price out of noise); width unknown / switch off = raw as before; HostIdle.round sets the width.
"""

import logging

import pytest

from flliper.srt import formhp_anlauf as AN
from flliper.srt import formhp_chunk_fit as cf
from flliper.srt.speculative import formhp_round_run as rr


def _feed(a, series, bs=6, lent=lambda m: False, per_min=2):
    out = []
    for m, v in enumerate(series):
        for i in range(per_min):
            r = a.note(bs, v, lent(m), now=1000.0 + m * AN.BUCKET_S + i * 5.0)
            if r:
                out.append(r)
    return out


def test_anlauf_is_the_start_of_the_settled_tail():
    a = AN.Anlauf()
    _feed(a, [100, 95, 90, 70, 58, 57, 58, 56, 57, 58, 57, 58, 56, 57, 58])
    ev = a.evaluate(6)
    assert ev["steady"] == pytest.approx(57.0) and not ev["provisional"]
    assert ev["state"] == "reached" and ev["anlauf_s"] == 240.0            # minute 3 (70) is above 1.15 x 57, minute 4 starts the tail


def test_before_the_late_minutes_the_steady_level_is_provisional_the_lowest_minute():
    a = AN.Anlauf()
    _feed(a, [100, 90, 60, 58, 59])
    ev = a.evaluate(6)
    assert ev["provisional"] and ev["steady"] == 58 and ev["anlauf_s"] == 120.0


def test_not_reached_while_the_last_minute_is_above_the_line():
    a = AN.Anlauf()
    _feed(a, [60, 58, 57, 58, 57, 58, 57, 58, 57, 58, 57, 58, 90])
    ev = a.evaluate(6)
    assert ev["state"] == "not_reached" and ev["anlauf_s"] is None


def test_no_start_up_excess_is_zero_seconds():
    a = AN.Anlauf()
    _feed(a, [57, 58, 57, 58, 57, 58, 57, 58, 57, 58, 57, 58])
    assert a.evaluate(6)["anlauf_s"] == 0.0


def test_the_minute_line_comes_once_per_completed_minute_with_lent_share(caplog):
    a = AN.Anlauf()
    with caplog.at_level(logging.INFO):
        lines = _feed(a, [100, 90, 60], lent=lambda m: m == 0)
    assert len(lines) == 2                                                   # minute 0 and 1 completed; minute 2 is still open
    assert "bs=6" in lines[0] and "0:100(2|100%)" in lines[0] and "§95" in lines[0]
    assert "1:90(2|0%)" in lines[1]
    assert sum(1 for m in caplog.messages if m.startswith(AN.MARK)) == 2


def test_the_effect_is_registered_and_observed(monkeypatch):
    from flliper.srt import feature_effect as fe

    a = AN.Anlauf()
    _feed(a, [100, 90, 60, 58, 59, 58, 57, 58, 57, 58, 57, 58, 57])
    rec = fe._FEATURES.get(AN.NAME)
    assert rec is not None and any(v == 120.0 for v in rec.samples.get("metric", []))


def test_switch_off_feeds_nothing(monkeypatch):
    AN.reset_for_tests()
    monkeypatch.setenv("FLLIPER_FORMHP_ANLAUF", "0")
    AN.note_card(6, 60.0)
    assert AN.instance().t0 is None


def test_hostidle_feeds_a_measured_card_only(monkeypatch):
    AN.reset_for_tests()
    h = rr.HostIdle()
    for i in range(rr.HostIdle.EVERY):
        h.round(6, 52.0, 50.0 if i % 2 == 0 else None, 0.0, 0.0)
    assert AN.instance().cards[6][0] == [50.0]                                # ... but the waited card reached it
    AN.reset_for_tests()
    monkeypatch.setattr(rr, "best_round_ms", lambda rows: 40.0)
    h2 = rr.HostIdle()
    for _ in range(rr.HostIdle.EVERY):
        h2.round(4, 45.0, None, 0.0, 0.0)
    assert AN.instance().t0 is None                                           # card_src=best: no reading


def test_hostidle_round_sets_the_batch_width():
    AN.CUR_BS["bs"] = 0
    rr.HostIdle().round(3, 10.0, None, 0.0, 0.0)
    assert AN.CUR_BS["bs"] == 3


# ---------------------------------------------------------------- decode cold per width
def test_cold_is_scaled_to_the_reference_width():
    assert cf.decode_cold_per_width(300.0, 6) == 300.0
    assert cf.decode_cold_per_width(100.0, 2) == pytest.approx(300.0)
    assert cf.decode_cold_per_width(100.0, 0) == 100.0
    AN.CUR_BS["bs"] = 0
    assert cf.decode_cold_per_width(100.0, None) == 100.0                       # CUR_BS unset here
    AN.CUR_BS["bs"] = 2
    assert cf.decode_cold_per_width(100.0, None) == pytest.approx(300.0)        # the latest round's width
    AN.CUR_BS["bs"] = 0


def test_switch_off_is_the_raw_count(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_DECODE_COLD_PER_WIDTH", "0")
    assert cf.decode_cold_per_width(100.0, 2) == 100.0


def _reset(monkeypatch):
    for k in ("lent", "free", "after", "held"):
        monkeypatch.setitem(cf.DECODE_COLD, k, [0.0, 0])


def test_the_classes_compare_the_same_per_request_cold_as_equal(monkeypatch):
    """free rounds at bs 2 (100 cold = 50 a request), lent rounds at bs 6 (300 = 50 a request): the lent room costs nothing -> ratio 1 -> extra share ~0."""
    _reset(monkeypatch)
    from flliper.srt import formhp_kv_elastic as KE

    state = {"lent": False}
    monkeypatch.setattr(KE, "installed", lambda: object())
    monkeypatch.setattr(KE, "room_in_use", lambda ex: state["lent"])
    monkeypatch.setattr(cf, "PASSHOLD_ON", {"on": False})
    for _ in range(40):
        AN.CUR_BS["bs"] = 2
        state["lent"] = False
        cf.note_round_cold(100, decode=True)
        AN.CUR_BS["bs"] = 6
        state["lent"] = True
        cf.note_round_cold(300, decode=True)
    assert cf.DECODE_COLD["free"][0] == pytest.approx(300.0) and cf.DECODE_COLD["lent"][0] == pytest.approx(300.0)
    assert cf.decode_cold_frac() == pytest.approx(0.0, abs=1e-6)


def test_without_the_width_the_old_raw_ratio_is_what_comes_out(monkeypatch):
    """mutant 'normalisation missing': the same rounds with the width unknown read lent/free = 3 -> frac clamped at the bound (the 230ej noise)."""
    _reset(monkeypatch)
    from flliper.srt import formhp_kv_elastic as KE

    state = {"lent": False}
    monkeypatch.setattr(KE, "installed", lambda: object())
    monkeypatch.setattr(KE, "room_in_use", lambda ex: state["lent"])
    monkeypatch.setattr(cf, "PASSHOLD_ON", {"on": False})
    AN.CUR_BS["bs"] = 0
    for _ in range(40):
        state["lent"] = False
        cf.note_round_cold(100, decode=True)
        state["lent"] = True
        cf.note_round_cold(300, decode=True)
    assert cf.decode_cold_frac() == pytest.approx(1.0)
