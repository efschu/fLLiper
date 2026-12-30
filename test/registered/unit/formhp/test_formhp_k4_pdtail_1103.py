# SPDX-License-Identifier: Apache-2.0
"""formhp-pdtail-1103 (strand 4; decision 03.11.): a tail <= N rows rides with the deadline chunk when the estimated
deadline overrun is <= 10 % of the decode deadline (from the measured serial line b ms / row) -- otherwise the remainder is split as
the deadline says. Decode-turn alternation stays ON.

230ao3 (boot ..._fa861408ee_1103_011415): a 104-row turn (487168 cached) ran as 64 + 40 rows a 355-row turn
(73984 cached) as 320 + 35 -- each tail behind a decode turn (FORMHP-PDCONC turn chunk_ms 530 / 447, turn_ms 292 / 244) and a
second chunk fixed cost (~1 s, FORMHP-PREFILLCLOCK); PFGAP queue_ms 1214 / 1234 = the p90 of phase-choice HARM."""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import sys
import types as _t

import pytest

import flliper.srt as _srt
from flliper.srt import formhp_pdconc as P


def test_230ao3_both_tails_ride_with_their_chunk():
    # 320 rows ran 447 ms beside the decode: a ~290 ms, b ~0.49 ms/row -> 355 rows (384 paged) ~478 ms, inside the deadline
    whole, why = P.tail_rows(355, 320, 16384, 64, 1000.0, 290.0, 0.49, 0.0)
    assert whole == 384 and why.startswith("tail")
    # 64 rows ran 530 ms on the 487k context: b ~3.75 ms/row -> 104 rows (128 paged) ~770 ms, inside the deadline
    whole, _why = P.tail_rows(104, 64, 16384, 64, 1000.0, 290.0, 3.75, 0.0)
    assert whole == 128


def test_a_long_remainder_is_split_as_before():
    assert P.tail_rows(60000, 64, 16384, 64, 1000.0, 528.0, 0.1875, 0.0) is None


def test_the_overrun_is_measured_against_the_deadline_chunk_itself():
    """a + reserved alone passes the deadline (1100 > 1000): the chunk is not charged for that again -- only the tail's b x rows
    counts against the 10 % (100 ms): 512 tail rows x 0.1875 = 96 ms ride, 576 x 0.1875 = 108 ms do not."""
    assert P.tail_rows(64 + 512, 64, 16384, 64, 1000.0, 1100.0, 0.1875, 0.0) is not None
    assert P.tail_rows(64 + 576, 64, 16384, 64, 1000.0, 1100.0, 0.1875, 0.0) is None


def _rig(monkeypatch, line=(290.0, 0.49)):
    monkeypatch.setattr(P, "deadline_on", lambda: True)
    monkeypatch.setattr(P, "decode_seats", lambda rb: 1)
    monkeypatch.setattr(P, "side_takes_chunk", lambda sched, rest: False)
    monkeypatch.setattr(P, "serial_line", lambda: (line[0], line[1], "measured robust n=12"))
    monkeypatch.setattr(P, "deadline_rows", lambda d, a, b, page, cap, reserved_ms=0.0: (320, "deadline: test"))
    fake = _t.ModuleType("flliper.srt.formhp_short_first")
    fake.reserved_ms = lambda sched, cap, page: 0.0
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_short_first", fake)
    monkeypatch.setattr(_srt, "formhp_short_first", fake, raising=False)


@pytest.mark.caps_width_only
def test_the_pass_takes_the_tail_and_the_promise_carries_it(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PDCONC_TAIL", raising=False)
    _rig(monkeypatch)
    assert P.pass_deadline_rows(object(), 355, 16384, 64) == 384
    assert P._PROMISE["rule"] == "tail" and P._PROMISE["bound"] >= P._PROMISE["pred"]


@pytest.mark.caps_width_only
def test_switch_off_splits_the_tail_again(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_TAIL", "0")
    _rig(monkeypatch)
    assert P.pass_deadline_rows(object(), 355, 16384, 64) == 320


# ------------------------------------------------------------------------------------- formhp-tailsum-1103
A_AQ, B_AQ = 857.0, 0.606   # 230aq CHUNK-ROOM "a 857 ms, b 605.8 ms/1k rows"


def test_230aq_a_tail_and_a_waiting_short_run_as_one_pass():
    """The 156-row tail ran alone at 'rest for the sum: 327 rows', the 171-row prompt waited 2653 ms. 327 rows (384 paged)
    cost 857 + 0.606 x 384 = 1090 ms: 90 ms over the 1000-ms deadline <= 10 % -> one pass."""
    whole, why, joined, over = P.tail_sum_rows(156, 192, 192, [171], 16384, 64, 1000.0, A_AQ, B_AQ, 0.0)
    assert (whole, joined) == (384, 1) and why.startswith("tail-sum") and over <= 100.0


def test_the_boundary_case_stays_split():
    """192 + 156 + 171: the 348-row head rides by the tail rule (384 paged, 90 ms over), the 171er would bring 576 paged rows = 206 ms
    over -> not taken; the head's pass stays the head's."""
    assert P.tail_sum_rows(348, 192, 192, [171], 16384, 64, 1000.0, A_AQ, B_AQ, 0.0) is None   # the head does not end in 192
    whole, _w = P.tail_rows(348, 192, 16384, 64, 1000.0, A_AQ, B_AQ, 0.0)
    assert whole == 384
    assert P.tail_sum_rows(348, whole, 192, [171], 16384, 64, 1000.0, A_AQ, B_AQ, 0.0) is None


def test_queue_order_stops_at_the_first_that_would_not_ride():
    # 100 + 60 = 160 fit the width as they are (no extension), the 5000er stops the walk before the 20er: nothing to extend
    assert P.tail_sum_rows(100, 192, 192, [60, 5000, 20], 16384, 64, 1000.0, A_AQ, B_AQ, 0.0) is None
    whole, _why, joined, _over = P.tail_sum_rows(100, 192, 192, [60, 90, 5000, 20], 16384, 64, 1000.0, A_AQ, B_AQ, 0.0)
    assert (whole, joined) == (256, 2)                # 250 rows (256 paged): 857 + 155 = 1012 ms, 12 ms over
    assert P.tail_sum_rows(100, 192, 192, [], 16384, 64, 1000.0, A_AQ, B_AQ, 0.0) is None


@pytest.mark.caps_width_only
def test_the_pass_takes_the_sum_through_pass_deadline_rows(monkeypatch):
    _rig(monkeypatch, line=(A_AQ, B_AQ))
    monkeypatch.setattr(P, "deadline_rows", lambda d, a, b, page, cap, reserved_ms=0.0: (192, "deadline: test"))
    assert P.pass_deadline_rows(object(), 156, 16384, 64, more_rows=[171]) == 384
    assert P._PROMISE["rule"] == "tail"
    assert P.pass_deadline_rows(object(), 156, 16384, 64) == 192          # no one waiting: the deadline width
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_TAIL", "0")
    assert P.pass_deadline_rows(object(), 156, 16384, 64, more_rows=[171]) == 192   # the tail switch covers the sum too


def test_more_rows_respects_the_free_seats(monkeypatch):
    from flliper.srt import formhp_chunk_fit as CF
    from flliper.srt import formhp_scheduler_hooks as H

    monkeypatch.setattr(CF, "uncached_rows", lambda r: int(r.n))
    monkeypatch.setattr(H, "room_seats", lambda s: 2)
    q = [_t.SimpleNamespace(n=171), _t.SimpleNamespace(n=50), _t.SimpleNamespace(n=30)]
    s = _t.SimpleNamespace(waiting_queue=q, chunked_req=object())
    assert H.pass_more_rows(s) == [171, 50]          # a chunked head: every waiting request is behind it, 2 seats
    s.chunked_req = None
    assert H.pass_more_rows(s) == [50]               # the first waiting request is the head and takes a seat


def test_tail_sum_effect_line(monkeypatch):
    from flliper.srt import feature_effect as fe
    from flliper.srt import formhp_tailsum_effect as TE

    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT", "1")
    t = {"now": 1000.0}
    monkeypatch.setattr(fe, "_clock", lambda: t["now"])
    fe.reset_for_tests()
    fe.tick()
    TE.note_join(1, A_AQ, 90.0, 1000.0)
    t["now"] += fe.window_s() + 1.0
    ln = [x for x in fe.tick() if f"name={TE.NAME} " in x][0]
    # v3 (review of the measured-overrun v2): a join decision without MIN_MEASURED measured passes is NO_DATA, never OK / HARM
    assert "verdict=NO_DATA" in ln and "passes_spared=1" in ln and "fixed_ms_spared=857" in ln and "overrun_frac_max=0.09" in ln
    fe.reset_for_tests()


def _ts_line(monkeypatch, join_walls, plain_resid=()):
    """Joined passes through pass_deadline_rows (230aq: 156-row head + the 171er, 384 rows), each with its measured wall
    ``join_walls[i](d, base)`` through _pass_vs_promise, plus plain deadline passes (rest 5000, 192 rows) whose wall misses the line's
    prediction by ``plain_resid[j]`` x the deadline; returns the tail-sum FEATURE-EFFECT line of the window."""
    from flliper.srt import feature_effect as fe
    from flliper.srt import formhp_tailsum_effect as TE

    monkeypatch.delenv("FLLIPER_FORMHP_PDCONC_TAIL", raising=False)
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT", "1")
    t = {"now": 1000.0}
    monkeypatch.setattr(fe, "_clock", lambda: t["now"])
    fe.reset_for_tests()
    fe.tick()
    _rig(monkeypatch, line=(A_AQ, B_AQ))
    monkeypatch.setattr(P, "deadline_rows", lambda d, a, b, page, cap, reserved_ms=0.0: (192, "deadline: test"))
    d = None
    for wall in join_walls:
        assert P.pass_deadline_rows(object(), 156, 16384, 64, more_rows=[171]) == 384
        assert P._PROMISE["tailsum"] == 1
        base = P._PROMISE["tailsum_base"]
        d = P._PROMISE["deadline"]
        assert base == pytest.approx(max(d, A_AQ + B_AQ * 192))
        P._pass_vs_promise(384, wall(d, base), "")
    for r in plain_resid:
        assert P.pass_deadline_rows(object(), 5000, 16384, 64) == 192
        assert "tailsum" not in P._PROMISE
        d = P._PROMISE["deadline"]
        P._pass_vs_promise(192, P._PROMISE["pred"] + r * d, "")
    t["now"] += fe.window_s() + 1.0
    ln = [x for x in fe.tick() if f"name={TE.NAME} " in x][0]
    fe.reset_for_tests()
    return ln, d


@pytest.mark.caps_width_only
def test_tail_sum_harm_comes_from_the_measured_wall(monkeypatch):
    """Delta review LOW (02c0974cf): the estimated overrun is <= 10 % by construction -- the line judges the joined passes' MEASURED wall
    (RED on 02c0974cf: no measurement at all)."""
    ln, d = _ts_line(monkeypatch, [lambda d, base: base + 0.30 * d] * 5)
    assert "verdict=HARM" in ln and "measured_passes=5" in ln and "measured_over_frac_p90=0.30" in ln and "resid_src=none" in ln, ln


@pytest.mark.caps_width_only
def test_tail_sum_within_the_bound_measured_is_ok(monkeypatch):
    ln, d = _ts_line(monkeypatch, [lambda d, base: base + 0.05 * d] * 5)
    assert "verdict=OK" in ln and "measured_passes=5" in ln and "measured_over_frac_max=0.05" in ln, ln


@pytest.mark.caps_width_only
def test_tail_sum_few_joined_passes_are_no_data(monkeypatch):
    """Review of v2: with fewer than MIN_MEASURED joined passes the p90 is their maximum -- one slow pass is no HARM (RED on v2)."""
    ln, d = _ts_line(monkeypatch, [lambda d, base: base + 0.30 * d] * 2)
    assert "verdict=NO_DATA" in ln and "measured_passes=2" in ln and "min_measured=5" in ln, ln


@pytest.mark.caps_width_only
def test_tail_sum_overrun_is_measured_against_the_plain_passes_residual(monkeypatch):
    """Review of v2: the line's own miss (every deadline pass of the window +0.25 x d over its prediction) is not the join's -- the
    joined passes' 0.30 over their base less the plain residual 0.25 = 0.05 <= 0.10 (RED on v2: HARM)."""
    ln, d = _ts_line(monkeypatch, [lambda d, base: base + 0.30 * d] * 5, plain_resid=[0.25] * 4)
    assert "verdict=OK" in ln and "plain_resid_frac_p50=0.25" in ln and "resid_src=plain_n=4" in ln, ln
    assert "measured_over_frac_max=0.05" in ln, ln


@pytest.mark.caps_width_only
def test_a_plain_deadline_pass_feeds_no_tail_sum_measurement(monkeypatch):
    _rig(monkeypatch)
    assert P.pass_deadline_rows(object(), 5000, 16384, 64) == 320
    assert "tailsum" not in P._PROMISE


@pytest.mark.caps_width_only
def test_the_tail_sum_line_appears_without_a_join(monkeypatch):
    """(formb230as, log ..._1103_035211: no FEATURE-EFFECT name=tail-sum line at all -- the line registered only at the
    first join): every pass decision counts where the rule stood, the line appears with active=0 and the gates named (RED on 02c0974cf)."""
    from flliper.srt import feature_effect as fe
    from flliper.srt import formhp_tailsum_effect as TE

    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT", "1")
    t = {"now": 1000.0}
    monkeypatch.setattr(fe, "_clock", lambda: t["now"])
    fe.reset_for_tests()
    fe.tick()
    _rig(monkeypatch)
    monkeypatch.setattr(P, "decode_seats", lambda rb: 0)
    assert P.pass_deadline_rows(object(), 5000, 16384, 64) is None          # nothing decodes: the deadline does not bind
    monkeypatch.setattr(P, "decode_seats", lambda rb: 1)
    assert P.pass_deadline_rows(object(), 5000, 16384, 64) == 320           # binds, nobody waits behind the head
    t["now"] += fe.window_s() + 1.0
    lines = [x for x in fe.tick() if f"name={TE.NAME} " in x]
    fe.reset_for_tests()
    assert len(lines) == 1, lines
    ln = lines[0]
    assert "active=0" in ln and "verdict=NO_EFFECT" in ln and "considered=2" in ln, ln
    assert "gates=no_decode:1,no_waiting:1" in ln, ln
