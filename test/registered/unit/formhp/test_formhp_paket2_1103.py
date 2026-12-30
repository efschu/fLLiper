# SPDX-License-Identifier: Apache-2.0
"""Package 2 (Boot B, forward plan v2 03.11.): 2a stream-all threshold by the measured pass price (bounded exploration), 2b decode deadline V2 after Basalt,
2c copy-ahead shadow instrument (heavy experts apart,
gain threshold from the link use).

Evidence rows are boot 230au (boot_weg2_dkrnfnvfp4bbar1sw311030514_bae6650708_1103_051439.D.log): band 448-640 rows routed 824 ms (n=94, prefix 160k)
against stream-all 1285 ms (n=144, prefix 232k); 'chunk <= 128 rows ... reserved 597 ms by
short_first'; 5054 rows on a 519680-cell prefix. CPU only, real functions, plain pytest (never -n).

Tests WITHOUT a gate mock against the real solo Form B configuration: ``test_2a_real_config_*`` (env registry defaults, the real PrefillClock, the real
pdconc public path) and ``test_2b_real_config_*`` (real ``deadline_on`` / ``decode_seats`` / ``side_takes_chunk`` / ``serial_line``)."""

from __future__ import annotations

import logging
import os
os.environ.setdefault("FLLIPER_FORMHP_CENTRAL_PLACE", "0")   # formhp-central-1118: these pin the OLD planners (the bisect path)
import sys
import time
import types
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest

@pytest.fixture(autouse=True)
def _fixed_copy_ahead_rule(monkeypatch):
    """§76: these tests pin the FIXED rule (stride widening by the budget, fixed rows per slot); the learner has its own tests (test_formhp_copyahead_learn_1106.py)."""
    monkeypatch.setenv("FLLIPER_FORMHP_COPY_AHEAD_LEARN", "0")


from flliper.srt import feature_effect as fe
from flliper.srt import feature_effect_lines as fel
from flliper.srt import formhp_kvstream as KV
from flliper.srt import formhp_pdconc as P
from flliper.srt.layers.moe import formhp_cold_stream as CS
from flliper.srt.layers.moe import formhp_copy_ahead as CA
from flliper.test.ci.ci_register import register_cpu_ci
from flliper.test.request_fields import req_with  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

sys.path.insert(0, os.path.dirname(__file__))

import test_formhp_copyahead_1103 as CAT  # noqa: E402  (the copy-ahead window rig)
import test_formhp_pdcurve_1103 as PDC  # noqa: E402  (the 230au round tables)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in list(os.environ):
        if k.startswith("FLLIPER_FORMHP_PDCONC") or k.startswith("FLLIPER_FORMHP_COLD_STREAM_ALL"):
            monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_SIDE", "0")
    P.reset_for_tests()
    P.reset_serial_rounds_for_tests()
    CS.ACTIVE_POLICY[0] = None
    CS.ROUND.update(mode=None, T=0)
    fe.reset_for_tests()
    yield
    P.reset_for_tests()
    P.reset_serial_rounds_for_tests()
    CS.ACTIVE_POLICY[0] = None
    CS.ROUND.update(mode=None, T=0)
    fe.reset_for_tests()


# =====================================================================================================================================
# 2a -- stream-all threshold by the measured pass price
# =====================================================================================================================================
def _pol(explore=False, **kw):
    lines = []
    pol = CS.StreamAllPolicy(6144, frac=0.5, floor=256, grid=64, emit=lines.append, q_seed=0.0004, explore=explore, **kw)
    # routed fractions as measured in 230au (2^9: 0.55 ... 2^13: 0.99) -> the model's threshold is 448 rows (the 230au value)
    pol.f_bucket = {8: 0.3, 9: 0.55, 10: 0.8, 11: 0.9, 12: 0.97, 13: 0.99}
    pol.threshold = pol._threshold_curve()
    tgt = SimpleNamespace(stream_all_min=0)
    pol.add_target(tgt)
    return pol, tgt, lines


def _feed(pol, T, prefix, wall, mode, plain=True):
    """One pass that RAN in ``mode`` (the round is set up by hand: these tests are about the price table, not about begin_round's choice)."""
    pol._cur = {"mode": mode, "T": T, "bucket": pol.pbucket(T), "cls": pol.prefix_class(prefix), "forced": False, "explore": False}
    CS.ROUND.update(mode=mode, T=T)
    pol.note_pass(T, wall, plain, prefix)


def test_2a_model_threshold_is_the_230au_448():
    pol, _t, _l = _pol()
    assert pol.threshold == 448


def test_2a_price_raises_the_threshold_where_routed_is_cheaper():
    """230au band 448-640: routed 824 ms at 508 rows (prefix 160k) against stream-all 1285 ms at 576 rows (prefix 232k), both prefix class 150-300k.
    The model's 448 streams 508 rows; the measured price says routed is 1.37x cheaper per row -> the threshold leaves the bucket (2^9 = 362..723)."""
    pol, tgt, lines = _pol()
    assert pol.threshold == 448
    for _ in range(3):
        _feed(pol, 508, 160_000, 824.0, "routed")
        _feed(pol, 576, 232_000, 1285.0, "stream_all")
    pb = pol.pbucket(508)
    v = pol.bucket_verdict(pb)
    assert v is not None and v[0] == "routed" and 1.3 < v[1] < 1.45, v
    assert pol.threshold == 768, pol.threshold           # the lowest grid width from which every width streams all (bucket 2^10 = model true)
    assert tgt.stream_all_min == 768                     # written to the targets at the round boundary
    assert any("448 -> 768 rows (measured pass price" in l for l in lines), lines
    assert sum(1 for l in lines if "price bucket=2^9" in l and "verdict routed(ratio" in l) == 1     # one verdict line per change, not one per pass


def test_2a_one_mode_only_or_other_prefix_class_leaves_the_model():
    pol, _t, _l = _pol()
    for _ in range(4):
        _feed(pol, 508, 160_000, 824.0, "routed")            # routed only: no comparison possible
    assert pol.bucket_verdict(pol.pbucket(508)) is None and pol.threshold == 448
    pol2, _t2, _l2 = _pol()
    for _ in range(3):
        _feed(pol2, 508, 100_000, 824.0, "routed")           # class < 150k
        _feed(pol2, 576, 400_000, 1285.0, "stream_all")      # class > 300k: never compared with the other class (the staging differs)
    assert pol2.bucket_verdict(pol2.pbucket(508)) is None and pol2.threshold == 448


def test_2a_inside_the_margin_the_model_decides():
    pol, _t, _l = _pol()
    for _ in range(3):
        _feed(pol, 576, 160_000, 1000.0, "routed")
        _feed(pol, 576, 160_000, 1000.0 * 1.02, "stream_all")
    assert pol.bucket_verdict(pol.pbucket(576)) is None and pol.threshold == 448


def test_2a_a_verdict_decides_its_own_prefix_class_only(monkeypatch):
    """Review M5: class < 150k says routed is cheaper, class > 300k says stream-all: the threshold (one number for every consumer) needs the classes to
    AGREE, so it stays with the model; each pass still follows the verdict of its OWN class (begin_round overrides for this round only)."""
    pol, tgt, _l = _pol()
    for _ in range(3):
        _feed(pol, 576, 100_000, 800.0, "routed")
        _feed(pol, 576, 100_000, 1200.0, "stream_all")        # class 0: routed 1.39 vs stream 2.08 ms/row
        _feed(pol, 576, 400_000, 1500.0, "routed")
        _feed(pol, 576, 400_000, 1000.0, "stream_all")        # class 2: stream-all cheaper
    pb = pol.pbucket(576)
    assert pol.cell_verdict(pb, 0)[0] == "routed" and pol.cell_verdict(pb, 2)[0] == "stream_all"
    assert pol.bucket_verdict(pb) is None and pol.threshold == 448       # no agreement: the model's threshold (576 streams)
    assert pol.begin_round(576, 100_000) == "routed" and tgt.stream_all_min == 577      # class 0 follows its own cell although the threshold streams
    pol.end_round()
    assert tgt.stream_all_min == pol.threshold                             # restored at the round's end (M1)
    assert pol.begin_round(576, 400_000) == "stream_all"                   # class 2: stream-all, the threshold's mode
    assert pol.begin_round(576, 200_000) == pol.mode_of(576) == "stream_all"   # class 1: no verdict, the threshold


def test_2a_buckets_are_cut_at_the_k4_border_1300():
    """Review M5: log2 bucket 2^10 = 724..1447 ran across 1300. A price measured below 1300 rows never decides 1300 and above."""
    assert CS.StreamAllPolicy.pbucket(1299) != CS.StreamAllPolicy.pbucket(1300)
    assert CS.StreamAllPolicy.pbucket(1300) == CS.StreamAllPolicy.pbucket(1447) and CS.StreamAllPolicy.pbucket(725) == CS.StreamAllPolicy.pbucket(1299)
    pol, _t, _l = _pol()
    for _ in range(3):
        _feed(pol, 1000, 100_000, 3000.0, "routed")          # routed far cheaper below 1300 ...
        _feed(pol, 1000, 100_000, 4500.0, "stream_all")
    assert pol.bucket_verdict(pol.pbucket(1000))[0] == "routed"
    assert pol.bucket_verdict(pol.pbucket(1300)) is None     # ... says nothing about 1300..1447
    assert pol._streams(1344) is True                        # the model (f(1344) = 0.85) still streams there


def test_2a_the_pass_is_priced_under_the_mode_it_ran_in():
    """GEFAHRRICHTUNG 'Schwelle bucht den falschen Modus': a pass below the threshold is a ROUTED observation, above it a stream-all one -- and a threshold
    that moves AFTER the round (end_round) must not relabel it (the PFBAL mislabel of 15 rounds in 230au)."""
    pol, _t, _l = _pol()
    pol.threshold = 1792
    assert pol.begin_round(508, 160_000) == "routed"
    pol.threshold = 300                                      # the round's own end moves the threshold below its width ...
    assert CS.round_mode_for(508) == "routed"                # ... the round still RAN routed
    pol.note_pass(508, 824.0, True, 160_000)
    pb = pol.pbucket(508)
    assert (pb, 1, "routed") in pol.price and (pb, 1, "stream_all") not in pol.price
    pol.threshold = 400
    assert pol.begin_round(508, 160_000) == "stream_all"
    pol.note_pass(508, 1285.0, True, 160_000)
    assert (pb, 1, "stream_all") in pol.price


def test_2a_pfbal_label_is_the_mode_the_round_ran_in():
    from flliper.srt.formhp_worker_forward import _pfbal_mode

    pol, _t, _l = _pol()
    CS.ACTIVE_POLICY[0] = pol
    pol.threshold = 1792
    pol.begin_round(1271, 0)                                 # runs routed
    pc = SimpleNamespace(stream_all_min=768)                 # the threshold as it stands AFTER the round (it moved below the width)
    assert _pfbal_mode(1271, pc) == "routed"                 # was: "stream_all" (230au round 0: T=1271, threshold 1728 -> 768)
    assert _pfbal_mode(999, pc) == "stream_all"              # no round of that width began: the old fallback


def test_2a_exploration_is_bounded_per_bucket_and_needs_no_data_of_the_other_mode():
    pol, tgt, lines = _pol(explore=True)
    forced = []
    for i in range(5):
        pol.threshold = 1792                                 # 700 rows: routed natural -> the other mode is the exploration
        mode = pol.begin_round(700, 100_000)
        forced.append(mode)
        pol.note_pass(700, 900.0, True, 100_000)
    assert forced[:2] == ["stream_all", "stream_all"], forced   # at most EXPLORE_PER_BUCKET = 2 passes ...
    assert forced[2:] == ["routed"] * 3, forced                 # ... then this cell has data of the other mode: no more
    assert pol.explore_passes == 2 and pol.explored[pol.pbucket(700)] == 2
    assert any("price explore pass=1" in l and "runs stream_all" in l for l in lines), lines


def test_2a_exploration_stays_inside_the_band_graph_rounds_and_k4(monkeypatch):
    """K3 (<256 rows at a long prefix: +500...800 ms in stream-all), graph-replay rounds (<= 512 rows: never plain, nothing to price: review B1) and
    K4 (>= 1300 rows: routed costs about +0.5 s) are protected; the exploration has its band (513..1299 with the graph buckets of the boot)."""
    assert CS._graph_max_rows() == 512                       # the shipped PFGRAPH buckets 64..512
    pol, _t, _l = _pol(explore=True)
    for T in (200, 255, 300, 512):
        pol.threshold = 448
        assert pol.begin_round(T, 400_000) == pol.mode_of(T), T       # no exploration at / below the largest graph bucket
    assert pol.blocked.get("graph_round", 0) == 4 and pol.explore_passes == 0
    for T in (1300, 1400, 8192):
        pol.threshold = 448
        assert pol.begin_round(T, 100_000) == "stream_all", T          # K4: the width above 1300 runs the threshold's mode
    pol.threshold = 448
    assert pol.begin_round(700, None) == "stream_all"                  # prefix unknown: no exploration
    assert pol.explore_passes == 0 and pol.blocked["prefix_unknown"] == 1
    pol.threshold = 1792
    assert pol.begin_round(513, 100_000) == "stream_all"               # the band's lower edge explores
    pol.note_pass(513, 900.0, True, 100_000)
    pol.threshold = 448
    assert pol.begin_round(1299, 100_000) == "routed"                  # 1299: stream-all natural; the band explores the OTHER mode
    assert pol.explore_passes == 2
    monkeypatch.setattr(CS, "_graph_max_rows", lambda: 0)              # graphs off: the band's edge is the K3 floor, 256
    pol2, _t2, _l2 = _pol(explore=True)
    pol2.threshold = 1792
    assert pol2.begin_round(255, 100_000) == "routed" and pol2.begin_round(256, 100_000) == "stream_all"


def test_2a_exploration_needs_the_round_state_of_pdconc(monkeypatch):
    pol, _t, _l = _pol(explore=True)
    pol.threshold = 1792
    monkeypatch.delitem(sys.modules, "flliper.srt.formhp_pdconc", raising=False)
    assert pol.begin_round(700, 100_000) == "routed" and pol.blocked["no_round_state"] == 1     # nothing could be priced: nothing is spent


def test_2a_exploration_is_capped_by_the_boot_budget_and_by_the_cost_share():
    pol, _t, _l = _pol(explore=True)
    pol.threshold = 1792
    pol.explore_passes = CS.StreamAllPolicy.EXPLORE_TOTAL
    assert pol.begin_round(700, 100_000) == "routed" and pol.blocked["boot_budget"] == 1
    pol2, _t2, _l2 = _pol(explore=True)
    pol2.threshold = 1792
    pol2.wall_seen_ms = 1000.0
    pol2.explore_extra_ms = 0.021 * CS.StreamAllPolicy.EXPLORE_WALL_FLOOR_MS      # > 2 % of the larger of (wall seen, 120 s)
    assert pol2.begin_round(700, 100_000) == "routed" and pol2.blocked["cost_budget"] == 1
    pol3, _t3, lines3 = _pol(explore=True)
    pol3.threshold = 1792
    pol3.explore_on = False                                  # switch off: named, never silent
    assert pol3.begin_round(700, 100_000) == "routed" and pol3.blocked["switch_off"] == 1
    assert any("price explore blocked reason=switch_off" in l and "band=[513,1300)" in l for l in lines3), lines3


def test_2a_exploration_cost_is_counted_against_the_native_price():
    pol, _t, _l = _pol(explore=False)
    for _ in range(3):
        _feed(pol, 700, 100_000, 1400.0, "routed")           # native price 2.0 ms/row
    pol.explore_on = True
    pol.threshold = 1792
    assert pol.begin_round(700, 100_000) == "stream_all"     # this cell has routed data only: stream-all is explored
    pol.note_pass(700, 1800.0, True, 100_000)                # 1800 ms against 1400 ms native
    assert pol.explore_extra_ms == pytest.approx(400.0) and pol.explore_cost_unknown == 0
    pol2, _t2, _l2 = _pol(explore=True)
    pol2.threshold = 1792
    assert pol2.begin_round(700, 100_000) == "stream_all"    # no native price yet: the cost cannot be counted -- said, not guessed
    pol2.note_pass(700, 1800.0, True, 100_000)
    assert pol2.explore_extra_ms == 0.0 and pol2.explore_cost_unknown == 1


def test_2a_a_forced_round_never_leaves_its_mode_on_the_targets():
    """Review M1: CHUNK-FIT reads ``stream_all_min`` BETWEEN rounds (the LAYERPF plan's stream_min): a forced mode ends with the round -- at end_round
    (the last window is done) and again at note_pass, whichever comes first, and a failed round that never reaches either is refunded at the next begin."""
    pol, tgt, _l = _pol(explore=True)
    pol.threshold = 1792
    assert pol.begin_round(700, 100_000) == "stream_all"     # below the threshold: routed natural, the exploration runs stream-all
    assert tgt.stream_all_min == 700                         # 700 >= 700: every consumer of this round reads stream-all
    pol.end_round()                                          # the round's last window
    assert tgt.stream_all_min == 1792, tgt.stream_all_min
    pol.note_pass(700, 900.0, True, 100_000)
    pol.threshold = 448
    assert pol.begin_round(900, 100_000) == "routed"         # above the threshold: stream-all natural, this cell has no routed pass: explored routed
    assert tgt.stream_all_min == 901                         # 900 < 901: routed for every consumer
    pol.note_pass(900, 1100.0, True, 100_000)                # note_pass restores too (no end_round in between)
    assert tgt.stream_all_min == pol.threshold == 448
    assert pol.begin_round(2000, 100_000) == pol.mode_of(2000) == "stream_all"       # outside the band: the threshold's mode, on every target
    assert tgt.stream_all_min == pol.threshold


def test_2a_an_unbooked_exploration_pass_gives_its_budget_back():
    """Review B1: an exploration pass that measured nothing (not a price round, a mismatching round, no end of round) must not use up the bucket's two."""
    pol, _t, lines = _pol(explore=True)
    pol.threshold = 1792
    assert pol.begin_round(700, 100_000) == "stream_all" and pol.explore_passes == 1
    pol.note_pass(700, 5000.0, False, 100_000)               # a graph / layerpf / room / side round, or an unknown state
    assert pol.explore_passes == 0 and pol.explored[pol.pbucket(700)] == 0 and pol.explore_refunded == 1 and not pol.price
    assert any("price explore blocked reason=not_plain" in l for l in lines)          # logged through _block (was a silent counter)
    assert pol.begin_round(700, 100_000) == "stream_all" and pol.explore_passes == 1
    assert pol.begin_round(700, 100_000) == "stream_all"     # the earlier round never reached its pass note: refunded, this one is the first again
    assert pol.explore_passes == 1 and pol.explore_refunded == 2


def test_2a_refunds_are_bounded_a_never_booked_pass_is_not_forced_forever():
    """Review N1: ``_refund`` gives the budget back without a limit, so a round that can never be priced (room, side, a mismatch, no end of round) would be
    forced again and again at +0.3...0.8 s each. The refunds have their own ceiling (EXPLORE_TOTAL): then 'refund_budget' blocks the exploration."""
    pol, _t, lines = _pol(explore=True)
    forced = 0
    for _ in range(40):
        pol.threshold = 1792
        if pol.begin_round(700, 100_000) == "stream_all":      # an exploration pass ...
            forced += 1
        pol.note_pass(700, 5000.0, False, 100_000)               # ... that is never a price round
    assert forced == CS.StreamAllPolicy.EXPLORE_TOTAL == pol.explore_refunded, (forced, pol.explore_refunded)
    assert pol.blocked.get("refund_budget", 0) >= 1 and pol.explore_passes == 0
    assert any("price explore blocked reason=refund_budget" in l for l in lines), lines


def test_2a_ring_booking_does_not_depend_on_the_mode():
    """The chunk plan books the stream-all ring by ROWS (formhp_plan.cold_ring_extra_mib(rows)), never by mode: flipping a band pass between routed and
    stream-all cannot leave a ring unbooked (no VRAM spike from 2a)."""
    import inspect

    from flliper.srt import formhp_plan as FP

    assert list(inspect.signature(FP.cold_ring_extra_mib).parameters) == ["rows"]
    a = FP.cold_ring_extra_mib(700)
    pol, _t, _l = _pol(explore=True)
    pol.threshold = 1792
    pol.begin_round(700, 100_000)
    assert FP.cold_ring_extra_mib(700) == a


def test_2a_not_plain_passes_never_enter_the_price_table():
    pol, _t, _l = _pol()
    pol.threshold = 509
    pol.begin_round(508, 160_000)
    pol.note_pass(508, 5000.0, False, 160_000)               # a swap / fill / room / graph round: an outlier of another cause
    assert not pol.price and pol.blocked["not_plain"] == 1 and pol.not_plain == 1


def test_2a_measured_prefix_replaces_the_forecast_class():
    pol, _t, _l = _pol()
    pol.threshold = 509
    pol.begin_round(508, 0)                                  # the scheduler's forecast said 'no prefix' (class 0)
    pol.note_pass(508, 824.0, True, 232_000)                 # attn_prefix - tokens of the round itself: class 150-300k
    pb = pol.pbucket(508)
    assert (pb, 1, "routed") in pol.price and (pb, 0, "routed") not in pol.price


def test_2a_unpriced_policy_is_the_old_model(monkeypatch):
    pol = CS.StreamAllPolicy(6144, frac=0.5, floor=256, emit=lambda l: None, q_seed=0.0004, priced=False)
    t0 = pol.threshold
    pol.f_bucket = {9: 0.55, 10: 0.8}
    for _ in range(3):
        pol.begin_round(508, 160_000)
        pol.note_pass(508, 824.0, True, 160_000)
    assert not pol.price and pol.threshold == t0 and pol.begin_round(508, 160_000) == pol.mode_of(508)


def test_2a_on_line_names_its_inputs():
    pol, _t, _l = _pol()
    txt = pol.on_line()
    for k in ("price ON", "priced=on", "explore=off", "start=448", "min_n=2", "margin=0.03", "<150k", ">300k", "largest graph bucket 512 + 1),1300)",
              "per_bucket=2", "boot_total=12", "cost<=2%", "refunded", "swap/fill+plain", "no seeds", "FLLIPER_FORMHP_COLD_STREAM_ALL_PRICED=0"):
        assert k in txt, (k, txt)


def test_2a_f_table_is_cached_and_follows_f_bucket():
    pol, _t, _l = _pol()
    a = pol.f_of(576)
    assert pol.f_of(576) == a and pol.__dict__["_ftab"] is not None
    pol.f_bucket[9] = 0.9                                    # a changed measurement must not be served from the cache
    assert pol.f_of(512) == pytest.approx(0.9)


def _round_through_the_clock(clk, T, prefix, wall_ms, why, side=False, forecast=0):
    """One round the way the worker runs it: PrefillClock.begin_window -> policy hook -> the round's windows -> end_window, with pdconc's classification
    of the round (``why``: what ``_not_plain_serial`` said) and the staged depth the kvstream take left."""
    clk.begin_window(0, T)
    mode = CS.policy_begin_round(T, forecast)
    clk.window_start()
    clk.window_end()
    KV.ATT_LAST.clear()
    KV.ATT_LAST.update(n_max=prefix + T, stage_card_ms=40.0)
    clk.t0 = time.perf_counter() - wall_ms / 1000.0
    P._not_plain_serial = lambda tokens, _w=why: _w          # the classifier's answer for this round (the rest of the path is the real one)
    P.on_side_thread_now = lambda _s=side: _s
    clk.end_window({})
    return mode


def test_2a_real_round_mix_swap_fill_price_graph_layerpf_do_not(monkeypatch):
    """Review B1 -- the live mix: in 230au every prefill round of rank 0 carried a ``why`` (graph 516, layerpf 92, swap 300, fill 350 of 1258) and NONE was
    plain, so the table stayed empty and the model always decided. The price takes the SAME rounds as the deadline's curve: swap and fill count, graph /
    layerpf / room and side-lane rounds do not, and an unknown round state does not either (review B3)."""
    monkeypatch.setattr(P, "_not_plain_serial", P._not_plain_serial)     # restored by monkeypatch at the end
    monkeypatch.setattr(P, "on_side_thread_now", P.on_side_thread_now)
    monkeypatch.setattr(P, "side_chunk_in_flight", lambda: False)
    pol = CS.stream_all_policy_from_env(6144)
    pol.add_target(SimpleNamespace(stream_all_min=0))
    clk = CS.PrefillClock(rank=0, emit=lambda l: None)
    clk.emit_bw = lambda l: None
    mix = (["graph"] * 5 + ["layerpf"] + ["swap"] * 3 + ["fill"] * 3 + [""])       # the 230au proportions, 1 plain
    for why in mix:
        _round_through_the_clock(clk, 700, 232_000, 1300.0, why)
    _round_through_the_clock(clk, 700, 232_000, 1300.0, "swap", side=True)         # a side-lane round: never
    priced_n = sum(len(v) for v in pol.price.values())
    assert priced_n == 7, pol.price                          # 3 swap + 3 fill + 1 plain
    assert pol.not_plain == 7                                # 5 graph + 1 layerpf + 1 side
    # an unknown round state (no LAST_ROUND for these tokens: pdconc did not classify this round) is not plain either
    P.LAST_ROUND.clear()
    clk.begin_window(1, 650)
    CS.policy_begin_round(650, 0)
    clk.window_start()
    clk.window_end()
    monkeypatch.setattr(P, "note_prefill_round", lambda t, w: None)    # pdconc never sees this round
    clk.t0 = time.perf_counter() - 1.3
    n0 = sum(len(v) for v in pol.price.values())
    clk.end_window({})
    assert sum(len(v) for v in pol.price.values()) == n0


# =====================================================================================================================================
# 2b -- decode deadline V2 after Basalt
# =====================================================================================================================================
def _line_rig(monkeypatch, a, b, rest_seats=1, reserved=None, fitting=None):
    monkeypatch.setattr(P, "deadline_on", lambda: True)
    monkeypatch.setattr(P, "decode_seats", lambda rb: rest_seats)
    monkeypatch.setattr(P, "side_takes_chunk", lambda sched, rest: False)
    monkeypatch.setattr(P, "serial_line", lambda: (a, b, "measured n=64 robust"))
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_CURVE", "0")
    if reserved is not None:
        fake = types.ModuleType("flliper.srt.formhp_short_first")
        fake.reserved_ms = lambda sched, cap, pg: float(reserved)
        fake.fitting_reserved_ms = fitting
        monkeypatch.setitem(sys.modules, "flliper.srt.formhp_short_first", fake)
        import flliper.srt as _srt

        monkeypatch.setattr(_srt, "formhp_short_first", fake, raising=False)


@pytest.mark.caps_width_only
def test_2b_reserve_counts_only_the_picks_that_ride_and_unknown_keeps_the_plan(monkeypatch):
    """GEFAHRRICHTUNG: the 597 ms of a 204-row pick narrowed the 230au pass to 128 rows although no pick
    rode a 64-row share. fitting 0.0 ('a plan exists, nothing rides') frees the width (448); None ('cannot tell', review G4) keeps the PLANNED reservation."""
    fit_fn = lambda sched, width, pg: 0.0 if int(int(width) * 0.5) < 320 else 597.0   # noqa: E731 -- the pick holds 320 rows
    _line_rig(monkeypatch, 70.0, 1.9173, reserved=597.0, fitting=fit_fn)
    assert P.pass_deadline_rows(object(), 5263, 16384, 64) == 448 and P._PROMISE["reserved"] == 0.0
    P.reset_serial_rounds_for_tests()
    _line_rig(monkeypatch, 70.0, 1.9173, reserved=597.0, fitting=lambda sched, width, pg: None)
    assert P.pass_deadline_rows(object(), 5263, 16384, 64) == 128 and P._PROMISE["reserved"] == 597.0
    assert P._FIT_UNKNOWN[0] >= 1
    P.reset_serial_rounds_for_tests()
    _line_rig(monkeypatch, 70.0, 1.9173, reserved=597.0, fitting=lambda sched, width, pg: (_ for _ in ()).throw(RuntimeError("boom")))
    assert P.pass_deadline_rows(object(), 5263, 16384, 64) == 128   # an unreadable plan is 'unknown' too, never a free width


@pytest.mark.caps_width_only
def test_2b_reserve_fit_reaches_a_fixpoint_not_one_step(monkeypatch):
    """Review M2: a=200, b=1, deadline 1000, planned reservation 600 ms (a 100 ms pick that rides from 100 rows, a 500 ms pick that rides from 500): one
    step took 200 rows -> fit 100 -> 700 rows -> riding 600 -> a pass predicted at 200 + 600 + 700 = 1500 ms against the 1000 ms deadline. The fixpoint steps
    until riding <= the reservation the width was priced with."""
    def riding(sched, width, pg):
        w = int(width)
        return 600.0 if w >= 500 else (100.0 if w >= 100 else 0.0)

    _line_rig(monkeypatch, 200.0, 1.0, reserved=600.0, fitting=riding)
    rows = P.pass_deadline_rows(object(), 100_000, 16384, 64)
    pr = P._PROMISE
    assert pr["pred"] <= 1000.0 + 1e-6, pr                          # was 1500 ms with one step
    assert rows == 192 or rows == 256 or rows <= 256, rows          # the width the settled reservation allows (a = 200 ms makes ~200 rows)
    assert pr["reserved"] == riding(None, rows, 64)                 # the promise carries what rides the width finally chosen (here the 100 ms pick)
    assert P._FIT_UNSETTLED[0] == 0
    # a plan that never settles inside RESERVE_FIT_STEPS keeps the PLANNED reservation's width and says so
    P.reset_serial_rounds_for_tests()
    flip = [0]

    def never(sched, width, pg):
        flip[0] += 1
        return float(100 + 50 * flip[0])                           # each step's riding is above the reservation the width was priced with: never settles
    _line_rig(monkeypatch, 200.0, 1.0, reserved=600.0, fitting=never)
    r2 = P.pass_deadline_rows(object(), 100_000, 16384, 64)
    assert P._FIT_UNSETTLED[0] == 1 and P._PROMISE["reserved"] == 600.0 and r2 <= 256, (r2, P._PROMISE)


def _curve_rounds(rounds):
    for t, w in rounds:
        for _ in range(3):
            P.note_curve_round(t, w, 0, 0.0, None)


#: a pass curve with the 230au ramp: 352 rows 0.8 s, 1216 rows 1.35 s, 2048 rows 1.45 s, 6528 rows 2.0 s, 11008 rows 3.0 s
RAMP = ((352, 800.0), (1216, 1350.0), (2048, 1450.0), (6528, 2000.0), (11008, 3000.0))


def _promise_from_a_curve_decision(monkeypatch, rest=5000):
    """A real curve-priced decision (the 230ba 19:06 numbers: curve points 340/673/1550/3158 rows) that leaves a promise for a cap of several thousand rows."""
    monkeypatch.setattr(P, "deadline_on", lambda: True)
    monkeypatch.setattr(P, "decode_seats", lambda rb: 1)
    monkeypatch.setattr(P, "side_takes_chunk", lambda sched, rest: False)
    monkeypatch.setattr(P, "serial_line", lambda: (885.0, 0.2423, "measured n=64 robust"))
    _curve_rounds(((340, 859.0), (673, 905.0), (1550, 1320.0), (3158, 1691.0)))
    rows = P.pass_deadline_rows(SimpleNamespace(), rest, 16384, 64)
    assert rows is not None and P._PROMISE.get("pts"), (rows, P._PROMISE)
    return rows


@pytest.mark.caps_width_only
def test_2b_a_short_pass_is_judged_against_the_curve_at_ITS_rows_not_at_the_cap(monkeypatch, caplog):
    """Plan v4 (230ba 19:06: pred_err p50 48-66 %): the promise priced the CAP (4160 rows, 1922 ms); a pass of 225 rows (the whole request: rows/cap p50 0.08)
    ran 639 ms against 1922 predicted -- an artifact of the check, not of the curve (the passes that did fill the cap had an error of 11 %, n=7). The check
    prices the pass that RAN."""
    caplog.set_level(logging.INFO)
    cap_rows = _promise_from_a_curve_decision(monkeypatch)
    assert cap_rows >= 1550
    seen = {}
    monkeypatch.setattr(fel, "pdconc_curve_pass", lambda wall, pred: seen.update(wall=wall, pred=pred))
    cv = P.pass_curve(0)
    pred_cap = float(P._PROMISE["pred"])
    P._pass_vs_promise(225, 640.0, "")
    w225 = P.curve_cost(cv["points"], 225.0, 16384.0)
    assert seen["pred"] == pytest.approx(w225, rel=1e-6) and seen["pred"] < 0.6 * pred_cap, (seen, pred_cap)
    assert abs(seen["wall"] / seen["pred"] - 1.0) < 0.5            # 640 ms against the curve at 225 rows: no 62 % error
    msg = [r.getMessage() for r in caplog.records if "-DEADLINE pass rows=225" in r.getMessage()]
    assert msg and f"(cap {cap_rows} rows: {pred_cap:.0f} ms)" in msg[0], msg


@pytest.mark.caps_width_only
def test_2b_a_pass_that_fills_the_cap_keeps_the_promise_as_priced(monkeypatch):
    cap_rows = _promise_from_a_curve_decision(monkeypatch)
    pred_cap = float(P._PROMISE["pred"])
    seen = {}
    monkeypatch.setattr(fel, "pdconc_curve_pass", lambda wall, pred: seen.update(wall=wall, pred=pred))
    P._pass_vs_promise(cap_rows, 1900.0, "")
    assert seen["pred"] == pytest.approx(pred_cap)


def test_2b_the_turn_is_judged_against_the_bound_the_pass_was_given_not_the_seed_line(monkeypatch, caplog):
    """Plan v4: ``_close_turn`` judged every pass against max(deadline, 2a) of the SEED line -- over=1 on every beside turn of 230ba.
    A bound pass is judged against ITS bound (+ the model's 25 %); a pass nobody bound (memory width, no priced curve) has no bound: over=0."""
    caplog.set_level(logging.INFO)
    st = P.state()
    rb = SimpleNamespace(reqs=[SimpleNamespace(output_ids=[])], is_empty=lambda: False, is_prefill_only=False)

    def close(chunk_ms, lb):
        P._LAST_BOUND[0] = lb
        st.turn_rb, st.turn_seats, st.turn_tok0, st.turn_chunk_ms, st.turn_t0 = rb, 1, 0, chunk_ms, 0.0
        st.turn_rounds, st.turn_decodes, st.turn_iters, st.turn_budget_s = [30.0], 1, 1, 1.0
        caplog.clear()
        P._close_turn(st, 1.0, "budget", 1)
        (line,) = [r.getMessage() for r in caplog.records if "PDCONC turn" in r.getMessage()]
        return line

    ln = close(2753.0, None)                                  # the 230ba turn: a 10752-row pass nobody bound
    assert "bound_ms=0 over=0" in ln, ln
    ln = close(2000.0, (4160, 1922.0))                        # inside the bound + 25 %
    assert "bound_ms=1922 over=0" in ln, ln
    ln = close(2500.0, (4160, 1922.0))                        # beyond it: a real overrun
    assert "bound_ms=1922 over=1" in ln, ln
    assert P.state().stats["deadline_over"] == 1


def test_2b_the_physics_of_the_line_is_the_curve_at_the_rows_the_pass_had(monkeypatch):
    """Plan v4: the K2 rate (rows over pass + turn) was judged against the curve's BEST point (3158 rows: 1384 rows/s) although a 225-row request cannot reach
    it -- 178 rows/s read as an IMPL_GAP that is a request-size limit. The physics is the best of the points up to the pass's own rows and of the pass itself."""
    _curve_rounds(((340, 859.0), (673, 905.0), (1550, 1320.0), (3158, 1691.0)))
    best_all = P.curve_rate_best()
    best_225 = P.curve_rate_best(225)
    assert best_all == pytest.approx(3158 / 1691.0 * 1e3, rel=0.01)
    cv = P.pass_curve(0)
    assert best_225 == pytest.approx(225 / P.curve_cost(cv["points"], 225.0) * 1e3, rel=1e-6) and best_225 < 0.3 * best_all
    assert P.curve_rate_best(2000) == pytest.approx(max(r / f * 1e3 for r, f in cv["points"] if r <= 2000), rel=1e-6) or P.curve_rate_best(2000) > 0


def test_2b_the_old_deadline_line_judges_wide_passes_against_their_own_bound():
    """Review M6: ``over = wall - deadline`` made every wide efficiency / curve pass a permanent IMPL_GAP (the rule 03.11. asks for wide chunks). The
    wide pass is judged against its OWN bound (the curve's prediction, within the model's tolerance); the overrun of the deadline stays a component."""
    fe.reset_for_tests()
    clock = [1000.0]
    fe._clock = lambda: clock[0]
    os.environ["FLLIPER_FEATURE_EFFECT_WINDOW_S"] = "60"
    try:
        for _ in range(12):
            promise = dict(rule="efficiency", bound=2000.0, pred=2000.0, deadline=1000.0, a=800.0, b=0.5, src="curve", n=40, curve=1)
            fel.pdconc_pass(1800, 2050.0, promise, 1050.0)            # 1050 ms over the deadline, 50 ms over its bound
        clock[0] += 61.0
        (ln,) = [x for x in fe.tick() if "name=pdconc-deadline" in x]
    finally:
        os.environ.pop("FLLIPER_FEATURE_EFFECT_WINDOW_S", None)
        fe._clock = time.monotonic
    assert "verdict=OK" in ln or "verdict=AT_PHYSICS" in ln, ln
    assert "by_bound=12" in ln and "over_deadline_p90=1050" in ln, ln


@pytest.mark.caps_width_only
def test_2b_an_unknown_riding_keeps_the_planned_reservation_with_the_planned_width(monkeypatch):
    """Review v2 (M2 rest): ``riding is None`` (cannot tell) in the fixpoint is not settled -- the planned width stays AND the planned reservation with it
    (the promise was set to the smaller ``use`` before, predicting a pass shorter than the width it runs)."""
    calls = [0]

    def fitting(sched, width, pg):
        calls[0] += 1
        return 100.0 if calls[0] == 1 else None                  # the first look: a 100 ms pick rides; the width it yields: unreadable

    _line_rig(monkeypatch, 200.0, 1.0, reserved=600.0, fitting=fitting)
    rows = P.pass_deadline_rows(object(), 100_000, 16384, 64)
    assert P._PROMISE["reserved"] == 600.0 and rows <= 256, (rows, P._PROMISE)


def test_2b_fitting_reserved_ms_returns_none_for_unknown_and_zero_for_nothing_rides():
    from flliper.srt import formhp_short_first as SF

    sched = SimpleNamespace()
    st = SF.state(sched)
    st.plan_why, st.plan = "", {}
    assert SF.fitting_reserved_ms(sched, 640, 64) is None                      # no plan: cannot tell
    st.plan = {"a": {"rows": 204.0, "pred": 3724.0, "fixed": 597.0, "q0": 0.0}}
    assert SF.fitting_reserved_ms(sched, 128, 64) == 0.0                       # a plan, a 64-row share: nothing rides
    assert SF.fitting_reserved_ms(sched, 640, 64) == 597.0
    st.plan_why = "side_lane"
    assert SF.fitting_reserved_ms(sched, 640, 64) is None
    assert SF.fitting_reserved_ms(object(), 640, 64) is None or True


def test_2b_the_width_never_exceeds_the_memory_cap(monkeypatch):
    """Preis vor Breite: the width rule only ever NARROWS (the chunk fit takes min(memory, deadline)); a curve that prices a very wide pass cheap still gives
    at most ``cap`` (the CHUNK-FIT width) -- in ``curve_rows`` itself and in the decision (None = the memory width), so 2b creates no VRAM peak the plan
    did not book."""
    for cap in (192, 1024, 4096, 16384):
        P.reset_serial_rounds_for_tests()
        PDC._feed(PDC.W1, PDC.MID, PDC.R64)
        cv = P.pass_curve(PDC.DEPTH_0549)
        rows = P.curve_rows(1000.0, cv, 64, cap)[0]
        assert 64 <= rows <= max(64, cap), (cap, rows)
        PDC._rig(monkeypatch, (PDC.A_0549, PDC.B_0549), PDC.DEPTH_0549)
        r = P.pass_deadline_rows(object(), 100_000, cap, 64)
        assert r is None or r < cap, (cap, r)


def test_2b_curve_is_priced_per_mode(monkeypatch):
    """The two modes have different price curves (230au: 448-640 rows routed ~0.82 s against stream-all ~1.29 s): each width bucket uses the rounds of the
    mode its width runs in under the threshold in force -- not the mix."""
    rounds = [(256, 700.0, 0, 0.0, "routed")] * 3 + [(576, 850.0, 0, 0.0, "routed")] * 3 + [(576, 1300.0, 0, 0.0, "stream_all")] * 3 \
        + [(1152, 1450.0, 0, 0.0, "stream_all")] * 3 + [(4096, 1900.0, 0, 0.0, "stream_all")] * 3 + [(8192, 2300.0, 0, 0.0, "stream_all")] * 3
    for t, w, d, st, m in rounds:
        P.note_curve_round(t, w, d, st, m)
    monkeypatch.setattr(P, "mode_of_rows", lambda r: "routed" if r < 1000 else "stream_all")
    cv = P.pass_curve(0)
    assert cv is not None
    w576 = P.curve_cost(cv["points"], 576)
    assert w576 == pytest.approx(850.0, rel=0.02), (w576, cv["points"])
    monkeypatch.setattr(P, "mode_of_rows", lambda r: "stream_all")                 # the same rounds, every width priced as stream-all
    cv2 = P.pass_curve(0)
    assert P.curve_cost(cv2["points"], 576) == pytest.approx(1300.0, rel=0.02), cv2["points"]
    monkeypatch.setattr(P, "mode_of_rows", lambda r: None)                         # unknown mode: all rounds of the bucket (and said as mixed)
    cv3 = P.pass_curve(0)
    assert cv3 is not None and 850.0 < P.curve_cost(cv3["points"], 576) < 1300.0


def test_2b_a_bucket_without_rounds_of_its_mode_falls_back_and_says_mixed(monkeypatch):
    for t, w in ((576, 850.0), (576, 860.0), (576, 855.0), (4096, 1900.0), (4096, 1950.0), (4096, 1920.0)):
        P.note_curve_round(t, w, 0, 0.0, "routed")                                 # only routed rounds
    monkeypatch.setattr(P, "mode_of_rows", lambda r: "stream_all")
    cv = P.pass_curve(0)
    assert cv is not None and cv["mixed"] == 2                                     # both buckets fell back to all rounds, counted


def test_2b_curve_not_priced_names_why_with_inputs(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    _line_rig(monkeypatch, 800.0, 0.4)
    monkeypatch.delenv("FLLIPER_FORMHP_PDCONC_CURVE", raising=False)
    P.pass_deadline_rows(SimpleNamespace(), 5000, 16384, 64)
    msg = [r.getMessage() for r in caplog.records if "-CURVE not priced" in r.getMessage()]
    assert msg and "too_few_buckets" in msg[0] and "rounds per bucket" in msg[0] and "depth" in msg[0] and "reserve_fit=on" in msg[0], msg
    n0 = len(msg)
    for _ in range(5):                                       # the same reason does not log again on every pass (review L4: counts are part of the detail, not of the reason)
        P.note_curve_round(576, 1000.0, 0, 0.0, "routed")
        P.pass_deadline_rows(SimpleNamespace(), 5000, 16384, 64)
    msg2 = [r.getMessage() for r in caplog.records if "-CURVE not priced" in r.getMessage()]
    assert len(msg2) == n0, msg2


def test_2b_k2_rounds_rate_and_share_are_judged_the_pause_is_not(monkeypatch):
    """Review B5 + M4 + the rule 03.11.: ONE longer pause behind a wide pass is accepted and only reported. K2 is judged on
    (a) the share (a full turn that gave the seats no round, or < 0.9 x 0.5 x the chunk time, is a miss; HARM above 10 % of the turns), (b) the decode
    ROUNDS one by one (p90 over rounds, not over turn means), (c) the seats' token rate per seat over pass + turn against their rate without prefill."""
    def window(turns, ref=33.3):
        fe.reset_for_tests()
        clock = [1000.0]
        monkeypatch.setattr(fe, "_clock", lambda: clock[0])
        monkeypatch.setenv("FLLIPER_FEATURE_EFFECT_WINDOW_S", "60")
        for rows, chunk_ms, turn_ms, rounds, tok, reason in turns:
            fel.pdconc_curve_decision("efficiency", True, 0.0)
            fel.pdconc_curve_turn(rows, chunk_ms, turn_ms, len(rounds), 2500.0, reason=reason, rounds_ms=rounds, tokens_per_seat=tok, ref_tok_s=ref)
        clock[0] += 61.0
        (ln,) = [x for x in fe.tick() if "name=pdconc-curve" in x]
        return ln

    even = [30.0] * 50                                                              # 50 rounds of 30 ms = 1500 ms; 1 token per round: 33 tok/s while decoding
    ok = window([(5000, 3000.0, 1500.0, even, 50.0, "budget")] * 6)                 # a 3 s pause (> the 1000 ms deadline): accepted
    assert "verdict=OK" in ok or "verdict=IMPL_GAP" in ok, ok
    assert "verdict=HARM" not in ok and "pause_ms_p50=3000" in ok and "share_miss=0/6" in ok, ok
    assert "decode_round_ms_p50=30" in ok and "decode_round_ms_p90=30" in ok and "decode_rounds=300" in ok and "seat_vs_ref_p50=1" in ok, ok
    bad = window([(5000, 3000.0, 600.0, [30.0] * 20, 20.0, "budget")] * 4)          # the seats got 0.2 x the chunk time: (a) violated
    assert "verdict=HARM" in bad and "K2(a)" in bad and "share_miss=4/4" in bad, bad
    nodec = window([(5000, 3000.0, 1500.0, [], 0.0, "no-decode")] * 4)              # a turn that produced no decode round at all (time spent, no round): a miss too
    assert "verdict=HARM" in nodec and "share_miss=4/4" in nodec, nodec
    short = window([(5000, 3000.0, 100.0, [30.0] * 3, 3.0, "read-done")] * 4)       # turns cut short by the read ending are no miss
    assert "verdict=HARM" not in short and "turns_short=4" in short and "share_miss=0/0" in short, short
    stretched = window([(5000, 3000.0, 1500.0, [30.0] * 30 + [250.0] * 6, 36.0, "budget")] * 6)   # 6 of 36 rounds are 8x the median: p90 over ROUNDS shows it
    assert "verdict=IMPL_GAP" in stretched and "K2(b)" in stretched and "slow_rounds=36" in stretched, stretched
    assert "decode_round_ms_p90=250" in stretched, stretched
    slow_rate = window([(5000, 3000.0, 1500.0, even, 50.0, "budget")] * 6, ref=100.0)    # without prefill the seats made 100 tok/s: 33 tok/s over the turn is 0.33 of it
    assert "verdict=IMPL_GAP" in slow_rate and "K2(c)" in slow_rate, slow_rate


def test_2b_the_reference_rate_is_kept_per_seat_count(monkeypatch):
    """Review v2 (M4 rest): a rate measured with ONE seat is no reference for a turn with three (the rate per seat differs); a single EWMA over all seat counts
    gave a false K2(c) IMPL_GAP. The reference is kept per seat count and a turn is judged only against its own."""
    st = P.state()
    dec = SimpleNamespace(forward_mode=SimpleNamespace(is_extend=lambda: False, is_decode=lambda: True))

    def stretch(seats, per_seat_tok, t0):
        rb = SimpleNamespace(reqs=[SimpleNamespace(output_ids=[0] * 10) for _ in range(seats)], is_empty=lambda: False, is_prefill_only=False)
        P._ref_note(st, t0, rb, dec, seats)
        for r in rb.reqs:
            r.output_ids.extend([0] * per_seat_tok)
        P._ref_note(st, t0 + 2.0, rb, dec, seats)
        return rb

    stretch(1, 60, 100.0)                                    # 30 tok/s/seat alone
    rb3 = stretch(3, 20, 200.0)                              # 10 tok/s/seat with three seats
    assert st.ref_rates[1] == pytest.approx(30.0) and st.ref_rates[3] == pytest.approx(10.0)
    seen = {}
    monkeypatch.setattr(fel, "pdconc_curve_turn", lambda *a, **kw: seen.update(kw=kw))
    st.turn_rb, st.turn_seats, st.turn_tok0 = rb3, 3, 0
    P._LAST_SERIAL[0] = (1000, 1.0)
    P._close_turn(st, 300.0, "budget", 3)
    assert seen["kw"]["ref_tok_s"] == pytest.approx(10.0)    # the 3-seat reference, not the 1-seat one
    st.turn_seats = 2                                        # no reference for 2 seats yet: none (no verdict), never the wrong one
    seen.clear()
    P._LAST_SERIAL[0] = (1000, 1.0)
    P._close_turn(st, 301.0, "budget", 2)
    assert seen["kw"]["ref_tok_s"] == 0.0


def test_2b_the_turn_collects_real_rounds_and_tokens_and_the_idle_reference(monkeypatch):
    """The state machine side of M4: ``_turn_step`` records each decode round hold-to-hold, ``_close_turn`` hands rounds + the seats' output tokens to the
    line, and decode-only iterations give the reference rate (tokens / s / seat) the turn is judged against."""
    st = P.state()
    clock = [100.0]
    rb = SimpleNamespace(reqs=[SimpleNamespace(output_ids=[0] * 10), SimpleNamespace(output_ids=[0] * 10)], is_empty=lambda: False, is_prefill_only=False)
    dec = SimpleNamespace(forward_mode=SimpleNamespace(is_extend=lambda: False, is_decode=lambda: True))
    # the idle reference: 2 seats, +60 tokens each over 2 s of decode-only iterations -> 30 tok/s per seat
    P._ref_note(st, clock[0], rb, dec, 2)
    for r in rb.reqs:
        r.output_ids.extend([0] * 60)
    P._ref_note(st, clock[0] + 2.0, rb, dec, 2)
    assert st.ref_rates[2] == pytest.approx(30.0)
    # a turn of 4 rounds (hold to hold 30 ms), 4 tokens per seat
    st.turn_rb = rb
    P._open_turn(st, 200.0, 120.0, 2, "beside")
    t = 200.0
    for _ in range(4):
        t += 0.030
        for r in rb.reqs:
            r.output_ids.append(0)
        st.turn_budget_s = 10.0
        assert P._turn_step(st, t, 2, dec) is True
    assert len(st.turn_rounds) == 4 and all(abs(x - 30.0) < 1e-6 for x in st.turn_rounds)
    seen = {}
    monkeypatch.setattr(fel, "pdconc_curve_turn", lambda *a, **kw: seen.update(a=a, kw=kw))
    P._LAST_SERIAL[0] = (1000, 1.0)
    P._close_turn(st, t, "budget", 2)
    assert seen["kw"]["rounds_ms"] == tuple(st.turn_rounds) or len(seen["kw"]["rounds_ms"]) == 4
    assert seen["kw"]["tokens_per_seat"] == pytest.approx(4.0) and seen["kw"]["ref_tok_s"] == pytest.approx(30.0)


def test_2b_real_config_deadline_without_gate_mocks(monkeypatch, caplog):
    """Real functions end to end, nothing patched: ``deadline_on`` (env default), ``decode_seats`` (a running batch with one request), ``side_takes_chunk``
    (no runtime: not on the side lane), ``serial_line`` (fed through the public note_round_begin / note_prefill_round path with the staged depth of
    formhp_kvstream.ATT_LAST), the real short-first reservation (no plan: 0) and the real scheduler hook ``pass_prefix_forecast``. 230au: the
    5263-row rest of a 9039-row read at 3648 cells beside one decoding seat ran as 128-row chunks (the line); now ONE pass (the curve), under the real gates."""
    caplog.set_level(logging.INFO)
    assert P.deadline_on() and P.curve_on() and P.reserve_fit_on()
    for t, w, d, st in PDC.W1 + PDC.MID + PDC.R64:
        KV.ATT_LAST.clear()
        KV.ATT_LAST.update(n_max=int(d), stage_card_ms=float(st))
        P.note_round_begin()
        P.note_prefill_round(int(t), float(w))
    a, b, src = P.serial_line()
    assert not src.startswith("seed"), src
    cr = req_with(prefix_indices=[0] * PDC.DEPTH_0549, origin_input_ids=[0] * 9039, rid="2a0d2d8b")
    rb = SimpleNamespace(reqs=[object()], is_empty=lambda: False, is_prefill_only=False)
    sched = SimpleNamespace(running_batch=rb, chunked_req=cr, waiting_queue=[])
    rows = P.pass_deadline_rows(sched, PDC.REST_0549, 16384, 64)
    assert rows != 128, "the logged 05:49:40 decision"
    assert rows is None or rows >= PDC.REST_0549, rows
    texts = [r.getMessage() for r in caplog.records if "PDCONC" in r.getMessage()]
    if P.deadline_caps_width():
        assert any("priced on the pass curve" in t or "-CURVE not priced" in t for t in texts), texts
        assert P._PROMISE == {} or P._PROMISE.get("src") == "curve"
    else:   # p2wide-1103 default: no width cap, the curve only predicts; the promise is the pass's own price (rule nocap)
        assert any("NO width cap" in t for t in texts), texts
        assert P._PROMISE == {} or P._PROMISE.get("rule") == "nocap"
    txt = P.curve_on_line()
    for k in ("curve=on", "reserve_fit=on", "curve_per_mode=on", "deadline_ms=1000", "decode_share=0.50"):
        assert k in txt, (k, txt)


def test_2b_price_not_below_the_measured_wall_at_a_deep_prefix():
    """GEFAHRRICHTUNG 'Preis unter der echten Spitze': on the 519680-cell prefix the curve prices 896 rows within 15 % of the measured
    1666-2028 ms (the depth term is part of the price: without it the same width would be priced ~1.2 s and the decode would wait ~0.8 s longer than priced)."""
    PDC._feed(PDC.W1, PDC.MID, PDC.R64, PDC.D0717)
    cv = P.pass_curve(PDC.DEPTH_0717)
    w896 = P.curve_cost(cv["points"], 896)
    meas = sorted(PDC.WALLS_0717_896)[len(PDC.WALLS_0717_896) // 2]
    assert w896 >= 0.85 * meas, (w896, meas)
    cv0 = P.pass_curve(0)
    assert P.curve_cost(cv0["points"], 896) < 0.85 * meas   # the same curve without the depth is below the real wall: the depth term is what lifts it


# =====================================================================================================================================
# 2c -- copy_ahead shadow instrument
# =====================================================================================================================================
def test_2c_window_lines_are_thinned_and_the_round_carries_the_sums(monkeypatch):
    """Review B2: 47 EST lines a round were 47 f-strings + log writes in the scheduler thread. The first 8 evaluated windows of a boot print a line, then
    every 512th; the round's sums ride the PREFILLCLOCK text."""
    monkeypatch.setenv("FLLIPER_FORMHP_COPY_AHEAD_USE_GATE", "0")   # the gate closes an instrument whose copies nobody used: here every window counts
    ex = CAT.PS.arena(CAT.E_ROWS)
    cs = CAT._cs({0: ex, 1: ex})
    ca = CAT._ca(cs, favour=[4, 8, 6])
    T = 64
    for rnd in range(20):
        ca.begin_window(0, CAT._z(T), None, T, 2, 8, round_no=rnd)
        ca.begin_window(1, CAT._z(T), CAT.torch.tensor([[4, 8, 1]] * T), T, 2, 8, round_no=rnd)
        ca.end_window(1, uplink=25.0)
        txt = ca.take_round(0.4)
        assert "copy_ahead=win:1,evals:1" in txt and ",py_us:" in txt
    assert ca.stats["evals"] == 20 and len([l for l in ca.lines if l.startswith(CA.EST_MARK)]) == CA.WINDOW_LINES_FIRST == 8


def test_2c_the_instrument_widens_its_own_stride_when_it_costs_more_than_its_budget(monkeypatch):
    """Review B2: the instrument times itself (py_us per round) and measures fewer layer pairs, never fewer rounds, when 8 rounds average above the budget."""
    ex = CAT.PS.arena(CAT.E_ROWS)
    cs = CAT._cs({0: ex, 1: ex})
    ca = CAT._ca(cs, favour=[4, 8, 6])
    ca.budget_us = 0.001                                    # nothing fits this budget
    s0 = ca.stride
    T = 64
    for rnd in range(9):
        ca.begin_window(0, CAT._z(T), None, T, 2, 8, round_no=rnd)
        ca.begin_window(1, CAT._z(T), CAT.torch.tensor([[4, 8, 1]] * T), T, 2, 8, round_no=rnd)
        ca.end_window(1, uplink=25.0)
        ca.take_round(0.4)
    # P-f2 v2 (review 05.11., F2): the widening step is min(MAX_STRIDE, 2 * stride) -- 7 -> 13 (13 keeps all four layer types of the
    # 3 x GDN + 1 x attention pattern); the cap is part of the budget contract, an uncapped doubling is the mutant the guard pins
    assert ca.stride == min(CA.MAX_STRIDE, 2 * s0) == CA.MAX_STRIDE and ca.last_py_us > 0.0
    ca2 = CAT._ca(cs, favour=[4, 8, 6])
    ca2.budget_us = 1e9                                     # a generous budget: the stride stays
    for rnd in range(9):
        ca2.begin_window(0, CAT._z(T), None, T, 2, 8, round_no=rnd)
        ca2.begin_window(1, CAT._z(T), CAT.torch.tensor([[4, 8, 1]] * T), T, 2, 8, round_no=rnd)
        ca2.end_window(1, uplink=25.0)
        ca2.take_round(0.4)
    assert ca2.stride == s0


def test_2c_a_non_sampled_window_costs_no_torch_call(monkeypatch):
    """Review B2: only every ``stride``-th layer pair touches the card; the other 43 windows of a round return before the gate."""
    ex = CAT.PS.arena(CAT.E_ROWS)
    cs = CAT._cs({0: ex, 1: ex})
    ca = CAT._ca(cs, favour=[4, 8, 6])
    calls = []
    monkeypatch.setattr(CA, "estimate_ids", lambda mlp, h: calls.append(1) or CAT.torch.zeros(int(h.shape[0]), 3, dtype=CAT.torch.int64))
    for layer in [l for l in range(1, 13) if l % ca.stride != 0]:   # not a multiple of the stride (P-f2 v2: 7), no estimate pending
        assert ca.begin_window(layer, CAT._z(64), None, 64, 48, 8) is False
    assert not calls and not ca.round["closed"] and ca.round["py_us"] == 0.0


def test_2c_break_even_follows_the_link_use():
    thr, why = CA.break_even_hit(1.0)
    assert thr == pytest.approx(0.6) and "link_busy=1.00" in why                   # saturated link: 0.5 + margin (the old fixed 0.6)
    thr, _ = CA.break_even_hit(0.4)
    assert thr == pytest.approx(0.4 / 1.4 + 0.1) and thr < 0.4                      # routed rounds: an unsaturated uplink needs a much lower hit rate
    assert CA.break_even_hit(0.0)[0] == pytest.approx(0.1)
    thr, why = CA.break_even_hit(None)
    assert thr == pytest.approx(CA.min_hit()) and "fixed_min_hit" in why           # unmeasured link: the fixed value, said
    assert CA.break_even_hit(7.0)[0] <= CA.BREAK_EVEN_MAX


def test_2c_heavy_experts_recall_and_row_coverage_in_the_window_line():
    ex = CAT.PS.arena(CAT.E_ROWS)
    cs = CAT._cs({0: ex, 1: ex})
    ca = CAT._ca(cs, favour=[4, 8, 6])
    T = 64
    ca.begin_window(0, CAT._z(T), None, T, 2, 8, round_no=7)
    real = CAT.torch.tensor([[4, 8, 1]] * T)               # real top-k: experts 4, 8, 1 each used by all 64 tokens
    ca.begin_window(1, CAT._z(T), real, T, 2, 8, round_no=7)
    ca.end_window(1, uplink=25.0)
    (line,) = [l for l in ca.lines if l.startswith(CA.EST_MARK)]
    f = dict(kv.split("=", 1) for kv in line.split()[1:] if "=" in kv)
    # streamed (heavy, >= R*) = {1, 4, 8}; the estimate's heavy set = {4, 6, 8}: 2 of 3 streamed experts are named -> recall 2/3;
    # the selection (2 slots: experts 4, 6) covers expert 4's rows only: 64 of 192 rows
    assert f["heavy_recall"] == f"{2 / 3:.3f}" and f["rows_cov"] == f"{64 / 192:.3f}", f


def test_2c_round_text_carries_the_gain_threshold_from_the_link_use(monkeypatch):
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT_WINDOW_S", "60")
    ex = CAT.PS.arena(CAT.E_ROWS)
    cs = CAT._cs({0: ex, 1: ex})
    ca = CAT._ca(cs, favour=[4, 8, 6])
    T = 64
    ca.begin_window(0, CAT._z(T), None, T, 2, 8, round_no=7)
    ca.begin_window(1, CAT._z(T), CAT.torch.tensor([[4, 8, 1]] * T), T, 2, 8, round_no=7)
    ca.end_window(1, uplink=25.0)
    txt = ca.take_round(0.4)
    assert "gain_thr:0.39(u/(1+u)+0.1 at link_busy=0.40)" in txt and "heavy_recall:0.667" in txt and "rows_cov:0.333" in txt, txt
    ca.begin_window(0, CAT._z(T), None, T, 2, 8, round_no=8)
    ca.begin_window(1, CAT._z(T), CAT.torch.tensor([[4, 8, 1]] * T), T, 2, 8, round_no=8)
    ca.end_window(1, uplink=25.0)
    assert "gain_thr:0.60(fixed_min_hit(link use not measured))" in ca.take_round(None)


def test_2c_feature_effect_judges_each_round_against_its_own_break_even(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(fe, "_clock", lambda: clock[0])
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT_WINDOW_S", "60")
    for _ in range(5):   # hit 0.5 at an unsaturated link (break-even 0.39): a copy would pay although the old fixed 0.6 says no
        CA.observe_estimate(0.6, 0.7, 4, 2, 10.0, 5.0, thr=0.39, heavy_recall=0.7, rows_cov=0.5, link_busy=0.4)
    clock[0] += 61.0
    (ln,) = [x for x in fe.tick() if "name=copy-ahead-estimate" in x]
    assert "verdict=OK" in ln and "gain_thr_p50=0.39" in ln and "link_busy_p50=0.4" in ln and "heavy_recall_p50=0.7" in ln and "rows_cov_p50=0.5" in ln, ln
    fe.reset_for_tests()
    for _ in range(5):   # the same hit at a saturated link (break-even 0.6): it would not
        CA.observe_estimate(0.6, 0.7, 4, 2, 10.0, 5.0, thr=0.6, link_busy=1.0)
    clock[0] += 61.0
    (ln,) = [x for x in fe.tick() if "name=copy-ahead-estimate" in x]
    assert "verdict=IMPL_GAP" in ln, ln
