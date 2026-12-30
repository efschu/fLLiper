"""formhp-roomsmall-1104: small chunks (< 1024 rows) are priced from this boot's MEASURED small passes.

230bh (``boot_weg2_dkrnfnvfp4bbar1sw311040556_658d3f7c34_1104_055626.D.log``): 99 of 191 room lends served chunks < 1024 rows, p50 320
rows lending p50 1513 MiB; 198 lends demoted 72597 experts (the room RAM copy churn follows them 1:1). CHUNK-FIT rows=64 need=528 MiB
avail=1402 MiB -- small=464 MiB = 0.50 MiB/row x 1.25 x 64 + 256 + ring 168: 424 MiB of the price are the two lumps SMALL_FIXED_MIB / SMALL_SLACK
and the ring, and every short agent turn lent the room for that price against avail - plan line.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_formhp_paketr_1103 as PR  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_pfpool as pp  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20
card = PR.card  # the fake card fixture of package R (clean probe on, pool / staging / credit off)


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setitem(cf.SMALL_MEASURED, "fit", None)
    monkeypatch.setitem(cf.SMALL_MEASURED, "ver", 0)
    monkeypatch.delenv("FLLIPER_FORMHP_CHUNK_SMALL_MEASURED", raising=False)
    # RV-3: the armed flag is process state -- without this reset one test that opens a pass window would disable the
    # window fallback for every later test that measures through the decision's window
    monkeypatch.setitem(pp._SMALLPASS, "armed", 0)
    monkeypatch.setitem(pp._SMALLPASS, "id", 0)
    pp._SMALLWIN.update(cur=None)
    yield


def _old(rows, fit=None):
    line = None if fit.demand_fit() is None else (lambda h: (float(h[0]), float(h[1]), int(h[2])))(fit.demand_fit())
    return cf.small_need_bytes(rows, fit.demand_mib_per_row, cf.ring_bytes, line)


def _measure(fit, passes, ct0=1):
    """passes: (rows, tensors MiB, reserved growth MiB) each; one decide / forward / decide per pass on the fake card."""
    ct = ct0
    for rows, tens, grown in passes:
        PR._one_pass(fit, 20000, 23000, 3000, rows, tens, grown, ct=ct)
        ct += 2
    return ct


def _small_passes_230bh():
    """Short agent turns: tensors ~0.3 MiB/row, the pass's reserved growth = ring 168 + its tensors + ~40 MiB allocator surcharge."""
    out = []
    for rows in (64, 128, 192, 256, 320, 448, 576, 704, 832, 960):
        tens = int(0.3 * rows)
        out.append((rows, tens, 168 + tens + 40))
    return out


def test_eight_measured_small_passes_set_the_price(card):
    fit = cf.ChunkFit(16384, 64)
    assert cf.small_measured_bytes(320) is None
    _measure(fit, _small_passes_230bh()[:7])
    assert cf.SMALL_MEASURED["fit"] is None  # 7 < SMALL_MEASURED_MIN
    _measure(fit, _small_passes_230bh()[7:], ct0=40)
    assert cf.SMALL_MEASURED["fit"] is not None
    new, old = cf.small_measured_bytes(320), _old(320, fit)
    # the measured hull: >= every measured pass, far below the old lumps (old 0.40-0.50 x 1.25 x 320 + 256 + 168)
    assert (168 + 96 + 40) * MIB <= new < old, (new // MIB, old // MIB)
    assert cf._effective_raw(320, fit.sample, mib_per_row=fit.demand_mib_per_row, fit=fit.demand_fit()) <= new


def _never_below_a_measured_pass(card):
    fit = cf.ChunkFit(16384, 64)
    passes = _small_passes_230bh()
    _measure(fit, passes)
    for rows, tens, grown in passes:
        assert cf.small_measured_bytes(rows) >= max(tens, grown) * MIB, rows


def test_the_hull_is_never_below_a_measured_pass(card):
    _never_below_a_measured_pass(card)


def test_danger_tensors_only_mutant_goes_red(card, monkeypatch):
    """formb54 direction for small passes: priced on tensors alone, the ring and the allocator surcharge (reserved growth) would be missing."""
    real = cf.clean_probe_bytes

    def tensors_only(peak_alloc, a0, peak_res, res0, pool_own_peak=None, pool_res_start=None):
        _p, t, g = real(peak_alloc, a0, peak_res, res0, pool_own_peak, pool_res_start)
        return t, t, g

    monkeypatch.setattr(cf, "clean_probe_bytes", tensors_only)
    PR._red(_never_below_a_measured_pass, card)


def test_never_above_the_old_price_and_never_beyond_the_measured_range(card, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_TOOK_PRICE", "0")  # qwen-1224: with it nobody books less than such passes took, whatever the old price says (test_formhp_took_price_1224)
    fit = cf.ChunkFit(16384, 64)
    _measure(fit, [(r, 10, 3000) for r in (64, 96, 128, 160, 192, 224, 256, 288)])  # huge growth: the measured hull lies above the old price
    for r in (64, 128, 288):
        assert cf._effective_raw(r, fit.sample, mib_per_row=fit.demand_mib_per_row, fit=fit.demand_fit()) <= _old(r, fit)
        assert min(_old(r, fit), cf.small_measured_bytes(r)) == _old(r, fit)  # min() keeps the old price
    assert cf.small_measured_bytes(320) is None  # beyond the widest measured small pass (288): the old price


def test_switch_off_keeps_the_old_price(card, monkeypatch):
    fit = cf.ChunkFit(16384, 64)
    _measure(fit, _small_passes_230bh())
    monkeypatch.setattr(cf, "small_measured_on", lambda: False)
    assert cf.small_measured_bytes(320) is None


def test_repro_230bh_the_room_for_a_short_turn_shrinks(card):
    """-like: avail 1402 MiB, plan line 1024 -> budget 378 MiB. The old price of a 320-row chunk needs a room of old - budget; with the
    measured small passes the same width needs the room of new - budget -- the difference is expert slots not demoted per short turn."""
    fit = cf.ChunkFit(16384, 64)
    _measure(fit, _small_passes_230bh())
    # unit context: ring_bytes is 0 here (no env registry) -- the measured passes carry the 168-MiB ring the old price adds on top live; the budget
    # is set to leave the same room the live decision left the old price (old - budget = the top-up)
    old = _old(320, fit)
    budget = old - 400 * MIB
    old_room = max(0, old - budget)
    new_room = max(0, cf.small_measured_bytes(320) - budget)
    assert new_room < old_room, (old // MIB, cf.small_measured_bytes(320) // MIB, old_room // MIB, new_room // MIB)


def test_the_feature_effect_line_names_an_under_booking(card):
    from flliper.srt import feature_effect as fe
    from flliper.srt import feature_effect_lines as fel

    fe.reset_for_tests()
    fel.room_small(320, 300 * MIB, 624 * MIB, 310 * MIB)
    f = fe._FEATURES[fel.RS]
    v, why, extra = fel._rs_verdict(f, 60.0)
    assert v == "OK", (v, why, extra)
    fel.room_small(320, 400 * MIB, 624 * MIB, 310 * MIB)  # took more than the price in force
    v, why, extra = fel._rs_verdict(f, 60.0)
    assert v == "HARM", (v, why, extra)


def test_a_pass_above_the_price_in_force_reaches_the_feature_line_as_harm(card):
    """The FE line compares a pass with the price it RAN UNDER (read before its own point joins the hull); a pass that took more than that price
    is an under-booking and must say HARM -- read after (or not at all) the pass would price itself and never be red."""
    from flliper.srt import feature_effect as fe
    from flliper.srt import feature_effect_lines as fel

    fe.reset_for_tests()
    fit = cf.ChunkFit(16384, 64)
    ct = _measure(fit, _small_passes_230bh())
    f = fe._FEATURES[fel.RS]
    assert fel._rs_verdict(f, 60.0)[0] != "HARM"  # every pass so far within its price
    in_force = cf.small_measured_bytes(320)
    assert in_force is not None
    _measure(fit, [(320, 10, in_force // MIB + 200)], ct0=ct)  # took 200 MiB more than the measured price in force
    v, why, extra = fel._rs_verdict(f, 60.0)
    assert v == "HARM", (v, why, extra)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# review 1104 --------------------------------------------------------------------------------------------------------------------------------------------
# -
_K = [(384, 450.0), (448, 452.0), (512, 448.0), (640, 455.0), (768, 470.0), (896, 490.0), (1000, 520.0), (960, 505.0)]


def test_review_RS1_repro_K_inverted_no_extrapolation_below_the_smallest_pass(monkeypatch):
    """Repro K: a flat fixed part (~450 MiB) measured at 384..1000 rows; the least-squares line (a=411, b=0.109) read at 64 rows gave 418 MiB --
    under the 450 MiB the smallest measured pass took, at the most frequent agent turn (64 rows). Below rmin the hull is read at rmin."""
    hull = cf.small_hull(_K)
    assert hull is not None and int(hull[3]) == 384 and int(hull[2]) == 1000
    monkeypatch.setitem(cf.SMALL_MEASURED, "fit", hull)
    for r in (1, 32, 64, 128, 256, 383, 384):
        assert cf.small_measured_bytes(r) >= 450 * MIB, (r, cf.small_measured_bytes(r) // MIB)
    assert cf.small_measured_bytes(64) == cf.small_measured_bytes(384)  # read at rmin, not below it
    for r, g in _K:  # never below a measured pass
        assert cf.small_measured_bytes(r) >= int(g * MIB), r


def _live(fit, passes, ct0=1):
    """RS-2c: the live state of 230bh -- the decision sees a general cache (reserved - allocated) of ``cache`` MiB (p50 906 over 325 small
    decisions). passes: (rows, tensors MiB, reserved growth MiB, cache MiB). A pass served from the cache grows reserved by 0."""
    ct = ct0
    for rows, tens, grown, cache in passes:
        PR._one_pass(fit, 27000, 27000 + cache, 1000, rows, tens, grown, ct=ct)
        ct += 2
    return ct


#: three fresh small passes (the cache was short: reserved grew 1.7 x the tensors), as the 230bh replay's first fresh ones
_FRESH3 = [(658, 380, 646, 60), (163, 160, 272, 60), (704, 400, 680, 60)]
#: cache-served short turns against a 906-MiB general cache: tensors only, reserved does not grow
_CACHED = [(r, int(80 + 0.3 * r), 0, 906) for r in (64, 128, 192, 256, 320, 448, 576, 704, 832, 960)]


def test_review_RS2a_cache_served_points_are_lifted_by_the_measured_surcharge(card, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_GRAPH_PRICE", "0")  # formhp-smallgraph-1108: the old rule (3 fresh first) is the bisect position
    monkeypatch.setattr(cf, "ring_bytes", lambda rows: 168 * MIB)  # live: the old price carries the 168-MiB ring (0 in the unit context)
    fit = cf.ChunkFit(16384, 64)
    ct = _live(fit, _CACHED[:5])
    sur = fit.small_surcharge
    assert cf.SMALL_MEASURED["fit"] is None and sur["cache_served"] == 5 and not fit.small_lifted_points  # < 3 fresh: counted, not taken
    ct = _live(fit, _FRESH3[:2], ct0=ct)
    ct = _live(fit, _CACHED[:2], ct0=ct)
    assert sur["cache_served"] == 7 and not fit.small_lifted_points  # 2 fresh passes do not yet teach the surcharge (SMALL_SURCHARGE_MIN 3)
    ct = _live(fit, _FRESH3[2:], ct0=ct)
    assert sur["n"] == 3 and abs(float(sur["ema"]) - 1.7) < 0.01
    _live(fit, _CACHED, ct0=ct)
    assert sur["lifted"] == 10 and cf.SMALL_MEASURED["fit"] is not None  # ON: 3 fresh + lifted cache-served points
    for (r, g), (_r, tens, _g, _c) in zip(fit.small_lifted_points, _CACHED):
        assert g >= int(tens * 1.7) * MIB - MIB, (r, g // MIB, tens)  # lifted by the measured surcharge, never the bare tensors
    for r, tens, grown, _c in _FRESH3 + _CACHED:
        assert cf.small_measured_bytes(r) >= max(int(tens * 1.7) - 1, grown) * MIB, r
    assert cf.small_measured_bytes(320) < _old(320, fit)  # the effect: below the old lumps


def test_review_RS2a_lifted_points_never_push_a_fresh_pass_out_of_the_hull(card):
    """A fresh pass with a large fixed part (a narrow pass that paid a whole segment) must stay under the hull although 24 later lifted points
    (a proportional surcharge) would lie below it -- the two kinds are kept apart."""
    fit = cf.ChunkFit(16384, 64)
    ct = _live(fit, _FRESH3 + [(96, 60, 420, 60)])  # a narrow fresh pass: 420 MiB reserved growth for 60 MiB of tensors
    _live(fit, (_CACHED * 3)[:24], ct0=ct)
    assert len(fit.small_points) == 4 and len(fit.small_lifted_points) == 24
    assert cf.small_measured_bytes(96) >= 420 * MIB


def test_review_RS2_only_cache_served_passes_never_price(card, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_GRAPH_PRICE", "0")  # formhp-smallgraph-1108: default ON prices them from the first (own test)
    fit = cf.ChunkFit(16384, 64)
    _live(fit, _CACHED * 3)
    assert cf.SMALL_MEASURED["fit"] is None and cf.small_measured_bytes(320) is None
    assert fit.small_surcharge["cache_served"] == 30


def test_review_RS2b_the_gate_line_names_the_counts(card, monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_GRAPH_PRICE", "0")  # formhp-smallgraph-1108: 'not taken' is the bisect position's count
    import logging
    import time as _t

    fit = cf.ChunkFit(16384, 64)
    clock = {"t": 1000.0}
    monkeypatch.setattr(_t, "monotonic", lambda: clock["t"])
    with caplog.at_level(logging.WARNING, logger=cf.logger.name):
        _live(fit, _CACHED[:2])
        clock["t"] += cf.SMALL_GATE_S + 1
        _live(fit, _CACHED[2:4], ct0=10)
    gate = [r.getMessage() for r in caplog.records if "FORMHP-CHUNK-SMALL GATE" in r.getMessage()]
    assert len(gate) == 1 and "not taken 3" in gate[0]  # said once, at the first pass past the gate and "fresh 0" in gate[0], gate


# ---------------------------------------------------------------------------------------------------------------------------------------------
# R price measurement 1104: the effect is the grow share and the room share per pass
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _pass(G, fit, rows, sched, room, grow):
    """RS-5: the scheduler namespace carries the chunk fit -- pfgap tags a pass "priced" by the EFFECTIVE price (hull below old at the pass width)."""
    import types

    G.begin()
    G.add("room", room)
    G.add("grow", grow)
    fm = types.SimpleNamespace(is_extend=lambda: True)
    return G.emit(types.SimpleNamespace(chunked_req=None, _formhp_chunk_fit=fit),
                  types.SimpleNamespace(forward_mode=fm, reqs=[], extend_num_tokens=rows), sched)


def test_the_feature_line_judges_the_grow_share_under_the_measured_price(card, monkeypatch):
    from flliper.srt import feature_effect as fe
    from flliper.srt import feature_effect_lines as fel
    from flliper.srt import formhp_pfgap as G

    monkeypatch.delenv("FLLIPER_FORMHP_PFGAP", raising=False)
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT_WINDOW_S", "1e9")  # (one window, however long the test itself takes: behind sixty seconds its counters begin anew)
    fe.reset_for_tests()
    fit = cf.ChunkFit(16384, 64)
    # before the price (no hull yet): 230bh-like, 68 % of the passes grow (room 76 of 144 ms)
    for i in range(25):
        _pass(G, fit, 320, 144.0, 76.0 if i % 25 < 17 else 0.0, 60.0 if i % 25 < 17 else 0.0)
    ct = _measure(fit, _small_passes_230bh())
    _measure(fit, [(320, 96, 304)], ct0=ct)  # one small pass under the measured price (within it)
    assert cf.SMALL_MEASURED["fit"] is not None
    f = fe._FEATURES[fel.RS]
    # under the price: bisect level, 9 of 30 passes grow (0.30)
    for i in range(30):
        _pass(G, fit, 320, 100.0, 40.0 if i % 10 < 3 else 0.0, 30.0 if i % 10 < 3 else 0.0)
    v, why, extra = fel._rs_verdict(f, 60.0)
    assert v == "OK" and "grow_share_priced=0.30" in extra and "grow_share_before=0.68" in extra, (v, why, extra)
    assert "room_share_priced=" in extra and "room_share_before=" in extra
    # 30 more that all grow: 39 / 60 = 0.65 > 0.40 -> no effect
    for _i in range(30):
        _pass(G, fit, 320, 100.0, 40.0, 30.0)
    v, why, extra = fel._rs_verdict(f, 60.0)
    assert v == "NO_EFFECT" and "grow share 0.65" in why, (v, why, extra)


def test_an_under_booking_beats_a_good_grow_share(card):
    from flliper.srt import feature_effect as fe
    from flliper.srt import feature_effect_lines as fel

    fe.reset_for_tests()
    for _i in range(40):
        fel.room_small_pass(320, 100.0, 0.0, 0.0, True)
    fel.room_small(320, 400 * MIB, 624 * MIB, 310 * MIB)
    assert fel._rs_verdict(fe._FEATURES[fel.RS], 60.0)[0] == "HARM"


# ---------------------------------------------------------------------------------------------------------------------------------------------
# review nachtrag 2 (roomsmall-review-1104.md): RS-4 (the point is the forward itself) and RS-5 (in force = the EFFECTIVE price)
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _rs4_pass(fit, rows, tens_mib, grown_mib, decode_mib, ct, a0=20000, res0=23000, free0=3000):
    """One small pass as the live boot ..._1104_172817 runs it: decide, the pass under pfpool's pass-only watch, THEN the decode round of the
    gap (its own transient, booked apart), then the next decide collects. 230br numbers: pass grown 227-496 MiB, round transient 646-746 MiB."""
    from flliper.srt import formhp_pfpool as pp

    PR._set(a0, res0, free0)
    c = PR._Alloc.cuda
    c.peak_alloc, c.peak_res = c.alloc, c.reserved
    fit.decide(forward_ct=ct)
    opened = pp._small_window_open(rows)
    assert opened is not None, rows  # the outer EXTEND scope of a small pass always carries the window
    PR._touch(a0 + tens_mib, res0 + grown_mib)  # the forward itself
    pp._small_window_end(opened, rows)          # read AT PASS END -- the round of the gap is not in it yet
    PR._touch(a0 + decode_mib, res0 + decode_mib)
    PR._set(a0, res0 + 40, max(0, free0 - 40))
    fit.note_forward(ct + 1, rows)
    fit.decide(forward_ct=ct + 2)


def _rs4_points():
    return [(64, 19, 227), (128, 38, 259), (192, 57, 291), (256, 76, 323), (320, 96, 355), (448, 134, 387), (576, 172, 451), (704, 211, 496)]


def _rs4_check_measured_from_the_forward(card):
    fit = cf.ChunkFit(16384, 64)
    ct = 1
    for rows, tens, grown in _rs4_points():
        _rs4_pass(fit, rows, tens, grown, 750, ct)  # the decode round peaks at 750 MiB AFTER every pass
        ct += 2
    assert cf.SMALL_MEASURED["fit"] is not None
    # pass-only points: the hull at 320 rows sits over the biggest pass-only point at-or-under it (355 MiB), not over the round transient (750 MiB)
    hull_320 = cf.small_measured_bytes(320)
    assert 355 * MIB <= hull_320 <= 500 * MIB, hull_320 // MIB
    return fit


def test_rs4_the_point_is_the_forward_not_the_window(card):
    fit = _rs4_check_measured_from_the_forward(card)
    for rows, _t, grown in _rs4_points():  # every point kept its pass-only growth, not the round's
        assert any(int(g) == grown * MIB for r, g in fit.small_points), rows


def test_rs4_mutant_window_closes_decode_again_goes_red(card, monkeypatch):
    """Gefahrrichtung: a reading that keeps the decide-to-decide window (decode round inside) prices every small pass ~0,4 MiB/row too high --
    the hull/old share never drops below ~1,8 (230bh) and the effect is 0. With the window back, the pass-only assertions above must fail."""
    from flliper.srt import formhp_pfpool as pp

    monkeypatch.setattr(pp, "small_pass_reading", lambda: None)  # the old reading basis: the decision's window
    PR._red(_rs4_check_measured_from_the_forward, card)


def test_rs5_in_force_is_hull_below_old(card, monkeypatch):
    fit = cf.ChunkFit(16384, 64)
    monkeypatch.setitem(cf.SMALL_MEASURED, "fit", (200.0, 0.30, 960, 64))     # hull at 320 rows: ~296 MiB
    assert cf.small_effective(fit, 320) is True                                # below the old price (~416 MiB): in force
    monkeypatch.setitem(cf.SMALL_MEASURED, "fit", (500.0, 0.30, 960, 64))     # hull at 320 rows: ~596 MiB
    assert cf.small_effective(fit, 320) is False                              # at/above the old price: the old price stands
    monkeypatch.setitem(cf.SMALL_MEASURED, "fit", None)
    assert cf.small_effective(fit, 320) is False
    assert cf.small_effective(None, 320) is False


def test_rs5_harm_checks_against_the_effective_price(card):
    """RS-5: with hull >= old the EFFECTIVE price is the old one -- took above OLD is the under-booking; comparing against the bare hull would
    never say HARM there (the hull is the higher of the two)."""
    from flliper.srt import feature_effect as fe
    from flliper.srt import feature_effect_lines as fel

    fe.reset_for_tests()
    fel.room_small(64, 200 * MIB, 288 * MIB, None)   # hull not below old -> effective price = old = 288 MiB; took fits
    assert fel._rs_verdict(fe._FEATURES[fel.RS], 60.0)[0] == "NO_EFFECT"
    fel.room_small(64, 350 * MIB, 288 * MIB, None)   # took more than the EFFECTIVE price
    assert fel._rs_verdict(fe._FEATURES[fel.RS], 60.0)[0] == "HARM"


def test_rs5_on_line_names_the_share_and_gate_covers_a_hull_that_never_hits(card, monkeypatch, caplog):
    import logging
    import time as _t

    fit = cf.ChunkFit(16384, 64)
    clock = {"t": 1000.0}
    monkeypatch.setattr(_t, "monotonic", lambda: clock["t"])

    def _line(rows=320):
        cf.SMALL_SAID["t"] = -1e9
        cf._small_line(fit, rows, 306 * MIB, 96 * MIB, 306 * MIB, cf.small_measured_bytes(rows))

    fit.small_surcharge = {"n": 0, "ema": None, "cache_served": 0, "lifted": 0, "t0": None, "dec": 0, "low": 0}
    monkeypatch.setitem(cf.SMALL_MEASURED, "fit", (200.0, 0.30, 960, 64))
    with caplog.at_level(logging.INFO, logger=cf.logger.name):
        _line()
    on = [r.getMessage() for r in caplog.records if "FORMHP-CHUNK-SMALL ON" in r.getMessage()]
    assert len(on) == 1 and "hull below old in 1/1 decisions" in on[0], on

    fit.small_surcharge = {"n": 0, "ema": None, "cache_served": 0, "lifted": 0, "t0": None, "dec": 0, "low": 0}
    monkeypatch.setitem(cf.SMALL_MEASURED, "fit", (500.0, 0.30, 960, 64))
    with caplog.at_level(logging.INFO, logger=cf.logger.name):
        _line()
    blocked = [r.getMessage() for r in caplog.records if "FORMHP-CHUNK-SMALL BLOCKED" in r.getMessage()]
    assert len(blocked) == 1 and "hull not below the old price" in blocked[0], blocked
    with caplog.at_level(logging.WARNING, logger=cf.logger.name):
        clock["t"] += cf.SMALL_GATE_S + 1
        _line()
        clock["t"] += 1.0
        _line()
    gate = [r.getMessage() for r in caplog.records if "FORMHP-CHUNK-SMALL GATE" in r.getMessage()]
    assert len(gate) == 1 and "hull below old 0/3" in gate[0], gate


def test_rs5_mutant_priced_counts_the_bare_hull_goes_red(card, monkeypatch):
    """Mutant for RS-5: counting every pass while SOME hull exists as priced (the v3 form). The grow-share then judges by passes that ran at the
    old price -- the grow_share_priced figure of the feature test above must no longer hold once the hull stops biting at some widths."""
    from flliper.srt import feature_effect as fe
    from flliper.srt import feature_effect_lines as fel

    fe.reset_for_tests()
    # three passes with the hull below old, three at/above it: the effective count is 3 of 6
    for hull in ((200.0, 0.30, 960, 64), (500.0, 0.30, 960, 64)):
        monkeypatch.setitem(cf.SMALL_MEASURED, "fit", hull)
        for _i in range(3):
            fel.room_small_pass(320, 100.0, 40.0, 30.0, cf.small_effective(cf.ChunkFit(16384, 64), 320))
    f = fe._FEATURES[fel.RS]
    assert int(f.counters.get("pf_priced", 0)) == 3 and int(f.counters.get("pf_before", 0)) == 3, dict(f.counters)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# review roomsmall v4: RV-1/RV-2/RV-3 and the guards for the surviving mutants M2/M7/M8/M10/M15
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _scope_pass(fit, rows, tens_mib, grown_mib, decode_mib, ct, a0=20000, res0=23000, free0=3000):
    """One small pass whose window is carried by formhp_pfpool.pass_scope ITSELF (guard M15: the wiring, not just the helpers): decide, then the
    forward inside the scope, then the gap's decode round (peak AFTER the scope end), then the collecting decide."""
    PR._set(a0, res0, free0)
    c = PR._Alloc.cuda
    c.peak_alloc, c.peak_res = c.alloc, c.reserved
    fit.decide(forward_ct=ct)
    with pp.pass_scope(rows, True):
        assert pp._SMALLWIN["cur"] is not None, "pass_scope did not open the pass-only window"  # M15: the wiring is the test
        PR._touch(a0 + tens_mib, res0 + grown_mib)
        fit.note_forward(ct + 1, rows)
    PR._touch(a0 + decode_mib, res0 + decode_mib)  # the round of the gap: outside the window, inside the decision's watch
    PR._set(a0, res0 + 40, max(0, free0 - 40))
    fit.decide(forward_ct=ct + 2)


def test_m15_pass_scope_wires_the_window_and_beats_the_decision_window(card):
    """M15 survived the v4 tests because they drove _small_window_open/_small_window_end directly. Without the pass_scope wiring the point falls
    back to the decide-to-decide window -- the RS-4 contamination -- so this test drives the scope itself."""
    fit = cf.ChunkFit(16384, 64)
    _scope_pass(fit, 320, 96, 355, 750, 1)
    assert fit.small_points and fit.small_points[-1] == (320, 355 * MIB), [(r, g // MIB) for r, g in fit.small_points]
    rd = pp.small_pass_reading()
    assert rd is not None and int(rd["rows"]) == 320 and int(rd["peak_res"]) - int(rd["base_res"]) == 355 * MIB, rd


def test_m8_a_cache_served_pass_in_the_window_keeps_its_tensor_side(card):
    """M8 (survived v4): with base_alloc read at the window's END the tensor side of a cache-served small pass is lost (tens=0) -- the pass would
    become a tiny "fresh" point or nothing. Three fresh passes teach the surcharge; the cache-served pass's lifted point must carry its tensors."""
    fit = cf.ChunkFit(16384, 64)
    ct = 1
    for rows, tens, grown in ((192, 57, 291), (256, 76, 323), (320, 96, 355)):  # fresh: grown >= tens
        _rs4_pass(fit, rows, tens, grown, 700, ct)
        ct += 2
    assert int(fit.small_surcharge["n"]) == 3
    _rs4_pass(fit, 640, 347, 10, 900, ct)  # cache-served: tensors 347 MiB, reserved grows 10 MiB
    assert fit.small_lifted_points, "the cache-served pass-with-window dropped out of the hull entirely"
    r, g = fit.small_lifted_points[-1]
    assert r == 640 and g >= 347 * MIB, (r, g // MIB)  # lifted by the measured surcharge, never the bare ~0 of a lost tensor side


def test_m2_a_stale_reading_gives_no_point_and_is_counted(card):
    """M2 (survived v4): the id check pairs the reading with the decision. A replay of the SAME width (no scope, no fresh reading) must not reuse
    the previous pass's reading, and -- armed counter -- must not fall back to the decision's window either (RV-3): no point, counted."""
    fit = cf.ChunkFit(16384, 64)
    _rs4_pass(fit, 320, 96, 355, 750, 1)  # one eager small pass: the point, and its reading is consumed by the collecting decide
    assert len(fit.small_points) == 1
    PR._set(20000, 23000, 3000)
    c = PR._Alloc.cuda
    c.peak_alloc, c.peak_res = c.alloc, c.reserved
    fit.decide(forward_ct=3)              # _small_id0 := 1 (the eager pass's reading)
    PR._touch(20000 + 500, 23000 + 900)   # the graph replay of the SAME width: no pass_scope, no reading
    PR._set(20000, 23000, 2100)
    fit.note_forward(4, 320)
    fit.decide(forward_ct=5)
    assert len(fit.small_points) == 1, [(r, g // MIB) for r, g in fit.small_points]  # no second point from the stale reading
    assert int(fit.small_surcharge.get("no_watch", 0)) == 1, fit.small_surcharge
    assert "graph/nested not taken 1" in cf._small_counts(fit)  # RV-3: named on the ON / BLOCKED line


def test_m10_the_pass_staging_is_taken_out_once(card, monkeypatch):
    """M10 (survived v4): the pass's own KV staging is priced apart, so it leaves the point exactly once. cp 400, staged 150 -> the point is 250;
    a double subtraction (the old window/probe overlap) would give 100 -- under-booking at the physics floor."""
    monkeypatch.setattr(cf, "_staged_ran", lambda: 150 * MIB)  # the card fixture pins 0; this small pass stages 150 MiB (live p50 ~165)
    fit = cf.ChunkFit(16384, 64)
    _rs4_pass(fit, 320, 96, 400, 750, 1)  # fresh: grown 400 >= tens 96
    assert fit.small_points and fit.small_points[-1] == (320, 250 * MIB), [(r, g // MIB) for r, g in fit.small_points]


def test_m7_the_small_hull_never_prices_a_width_at_or_above_1024(card, monkeypatch):
    """M7 (survived v4): roomsmall must leave >= MIN_SAMPLE_ROWS to the demand hull / package R line. A hull that reaches past the boundary (fit set
    through 4095 rows) must not change the price of 2048 rows -- not even when it lies far below it."""
    fit = cf.ChunkFit(16384, 64)
    # priced with an explicit plan (the unit context leaves the module's own plan unpriced -> full=0 -> min() always 0, a deaf guard):
    # the price at 2048 rows is then the small-chunk line (1.25 x 0.40 x 2048 + 256 = 1280 MiB) -- a hull that reached this width would cut it
    args = dict(plan=lambda rows: 4000 * MIB, mib_per_row=None, ring=lambda rows: 0, fit=None)
    base = cf._effective_raw(2048, None, **args)
    assert base == 1280 * MIB, base // MIB
    monkeypatch.setitem(cf.SMALL_MEASURED, "fit", (0.0, 0.10, 4095, 64))  # ~205 MiB at 2048 rows: would cut every wide price
    assert cf.small_measured_bytes(2048) is not None                      # the hull DOES know the width...
    assert cf._effective_raw(2048, None, **args) == base                  # ...the price does not use it


def test_rv3_missing_reading_while_armed_gives_no_point(card):
    """RV-3 live rule: with the counter armed, a small pass WITHOUT a pass-only reading is a scope-less pass (graph replay / nested scope) --
    no point, never the decide-to-decide window (that window is the contamination RS-4 exists to remove, 39-58 % of the small passes run as
    prefilled-graph replays: 116 graph / 85 eager in _205211)."""
    fit = cf.ChunkFit(16384, 64)
    _rs4_pass(fit, 96, 29, 240, 700, 1)             # arms the counter (a real eager small pass)
    n = len(fit.small_points)
    PR._set(20000, 23000, 3000)
    c = PR._Alloc.cuda
    c.peak_alloc, c.peak_res = c.alloc, c.reserved
    fit.decide(forward_ct=3)
    PR._touch(20000 + 300, 23000 + 800)              # a scope-less small forward: window would read 800 MiB
    PR._set(20000, 23000, 2100)
    fit.note_forward(4, 128)
    fit.decide(forward_ct=5)
    assert len(fit.small_points) == n, [(r, g // MIB) for r, g in fit.small_points]   # no point from the window
    assert int(fit.small_surcharge.get("no_watch", 0)) >= 1
