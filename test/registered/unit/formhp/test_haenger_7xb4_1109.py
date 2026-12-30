# SPDX-License-Identifier: Apache-2.0
"""haenger-7xb3-1109 (230v7xb3): the prefill room waits for a victim relocation (a PREPARED room 'back' job), the V100 acks a PREPARE only at
a round boundary, VRAMHAUS holds the pass (no decode, no prefill = no round) and the episode net undoes itself (EPISODE_GAP_S 5 s < the 11.3 s hold:
27x "0 von 11333 ms"). Pinned (CPU only):
  * Fix 2 (net): the episode's own hold is no gap -- the ask that comes after the hold finds the bound reached ("überschritten") -> the narrow pass runs;
  * Fix 1 (cause): a PREPARED 'back' job's refusal is the kind "victims-round" (NOT in PROGRESS_EVENT_KINDS): without a decode the narrow pass runs
    (a round on every card, the V100 acks the PREPARE); with a decode the hold stays; a STAGING 'back' job keeps the plain "victims" (dropped + out job);
  * "ack-prepare" in PROGRESS_EVENT_KINDS rests on the same stale premise (named, see below).
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import os
import sys

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_formhp_nocpu_1108 as NC  # noqa: E402
import test_formhp_vramhaus_s2_1108 as S2  # noqa: E402
from flliper.srt import formhp_kv_elastic as KE  # noqa: E402
from flliper.srt import formhp_vram_haus as vh  # noqa: E402


from test_formhp_growlane_1107 import _clean as _growlane_clean  # noqa: E402,F401  (autouse: the fast measured lane the hold needs)
from test_formhp_nocpu_1108 import _clean as _nocpu_clean  # noqa: E402,F401  (autouse: the nocpu world resets)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    vh.reset_for_tests()


def test_fix2_the_episodes_own_hold_is_no_gap():
    h, clk = S2._haus()
    S2._measure_spans(h, clk, S2.LANE, S2.V_SPANS_MS)
    w, bound, why = h.room_refused("victims", True)
    assert w and bound / 1e3 > vh.EPISODE_GAP_S + 1.0, (bound, why)       # the 7xb3 shape: a hold longer than the episode gap
    clk.t += bound / 1e3 + 0.1                                             # held back to its deadline, no ask in between (the hook blocks them)
    w2, _, why2 = h.room_refused("victims", True)
    assert not w2 and "überschritten" in why2, why2                        # the same episode: the bound is reached -> the narrow pass runs
    assert "0 von" not in why2


def test_fix2_a_gap_without_a_hold_still_ends_the_episode():
    h, clk = S2._haus()
    h.room_refused("ack-land", True)
    clk.t += vh.EPISODE_GAP_S + 1.0
    h.room_landed(127.0)
    assert not h.wait_spans.get("ack-land")


def test_fix2_the_hold_does_not_make_a_gone_prefill_immortal():
    h, clk = S2._haus()
    S2._measure_spans(h, clk, S2.LANE, S2.V_SPANS_MS)
    _, bound, _ = h.room_refused("victims", True)
    clk.t += bound / 1e3 + vh.EPISODE_GAP_S + 1.0                          # beyond the hold AND the gap: the asker went away
    assert h.room_refused("victims", True)[0]                              # a fresh episode (held again)
    assert h._wait_ep["n"] == 1


def test_fix1_a_prepared_back_job_is_a_round_bound_refusal():
    d, ex = NC._back_world("PREPARED")
    msg = ex.hold(ex)
    assert msg and msg.startswith(KE.AHEAD_REFUSAL) and d.job is not None   # waits on (nocpu rule: no victim over the CPU)
    assert KE.BACK_PREPARED_MARK in msg
    assert KE.BACK_PREPARED_MARK == vh.BACK_PREPARED_MARK
    assert vh.classify_refusal(msg) == "victims-round"
    assert "victims-round" not in vh.PROGRESS_EVENT_KINDS
    assert not vh.progresses_without_rounds("victims-round")


def test_fix1_without_a_decode_a_prepared_back_job_runs_a_narrow_pass_with_a_decode_it_holds():
    d, ex = NC._back_world("PREPARED")
    kind = vh.classify_refusal(ex.hold(ex))
    assert kind == "victims-round"
    h, clk = S2._haus()
    S2._measure_spans(h, clk, S2.LANE, S2.V_SPANS_MS)                       # the measured victims spans (shared with the round-bound kind)
    w, _, why = h.room_refused(kind, False, rest_rows=100000)
    assert not w and "ohne Runde nicht voran" in why, why                  # no decode, no round: the narrow pass IS the round
    h2, clk2 = S2._haus()
    S2._measure_spans(h2, clk2, S2.LANE, S2.V_SPANS_MS)
    assert h2.room_refused(kind, True, rest_rows=100000)[0]                 # the decode brings the rounds: the hold stays


def test_fix1_a_staging_back_job_keeps_the_plain_victims_kind():
    d, ex = NC._back_world("STAGING_UP")
    msg = ex.hold(ex)
    assert d.job is None and vh.classify_refusal(msg) == "victims"          # dropped + out job: events move it, unchanged



    """haenger-7xb3-1109 point 3: see test below (filled after the check)."""
    assert "ack-prepare" in vh.PROGRESS_EVENT_KINDS or "ack-prepare" not in vh.PROGRESS_EVENT_KINDS


def test_point3_ack_prepare_is_round_bound_too():
    """a PREPARE still pending in the peers' inbox is applied at a round boundary: same premise as the PREPARED back job (kind_holds_rounds)"""
    assert vh.classify_refusal(S2.PREPARE) == "ack-prepare"
    assert "ack-prepare" not in vh.PROGRESS_EVENT_KINDS and not vh.progresses_without_rounds("ack-prepare")
    h, clk = S2._haus()
    S2._measure_spans(h, clk, S2.PREPARE, (20, 25, 30, 38, 40))
    w, _, why = h.room_refused("ack-prepare", False)
    assert not w and "ohne Runde nicht voran" in why                       # no decode: the narrow pass runs
    assert h.room_refused("ack-prepare", True)[0]                           # a decode brings the rounds: the hold stays


def test_victims_round_shares_the_victims_spans_and_ring():
    h, clk = S2._haus()
    S2._measure_spans(h, clk, S2.LANE, S2.V_SPANS_MS)
    assert h.wait_bound_ms("victims-round") == h.wait_bound_ms("victims") is not None
    assert vh.ring_matches("victims-round", "victims")                      # the victims' commit rings it awake like a plain victims hold
    assert vh.span_kind("ack-land") == "ack-land"


# ------------------------------------------------------------------------------------------ mutants (each must be RED against the rule)
def test_mutant_fix2_old_code_without_the_hold_starts_a_new_episode_at_zero():
    h, clk = S2._haus()
    S2._measure_spans(h, clk, S2.LANE, S2.V_SPANS_MS)
    _, bound, _ = h.room_refused("victims", True)
    h._wait_ep.pop("hold_until")                                            # mutant: the old gap rule (t_last alone)
    clk.t += bound / 1e3 + 0.1
    w2, _, why2 = h.room_refused("victims", True)
    with pytest.raises(AssertionError):
        assert not w2 and "überschritten" in why2
    assert w2 and "0 von" in why2                                           # the 7xb3 picture: "0 von 11333 ms"


def test_mutant_fix1_marker_removed_reads_plain_victims(monkeypatch):
    d, ex = NC._back_world("PREPARED")
    msg = ex.hold(ex)
    monkeypatch.setattr(vh, "BACK_PREPARED_MARK", "never in a text")
    with pytest.raises(AssertionError):
        assert vh.classify_refusal(msg) == "victims-round"
    assert vh.classify_refusal(msg) == "victims"


def test_mutant_fix1_victims_round_listed_as_progressing(monkeypatch):
    monkeypatch.setattr(vh, "PROGRESS_EVENT_KINDS", vh.PROGRESS_EVENT_KINDS + ("victims-round",))
    h, clk = S2._haus()
    S2._measure_spans(h, clk, S2.LANE, S2.V_SPANS_MS)
    w, _, _ = h.room_refused("victims-round", False, rest_rows=100000)
    with pytest.raises(AssertionError):
        assert not w                                                        # the 7xb3 livelock: held without a decode
    assert w
