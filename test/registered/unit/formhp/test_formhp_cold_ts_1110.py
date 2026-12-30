# SPDX-License-Identifier: Apache-2.0
"""formhp-cold-ts-1110 (swap T0.1, the decision about shadow copies): the coldest K experts per (layer, 3080 tier) once per minute as ONE jsonl line
(with the overlap against minute m-1 / m-10), plus the distinct refused (layer, promote expert) pairs of the ending minute -- ``formhp_cold_ts``, its hook
behind ``formhp_tier_inv.count_plan`` and its refusal booking at the take loop's refusal sites in ``formhp_swap_cascade``. CPU only.

Pinned: ``coldest`` against hand computation (order, ties by expert id, only the two 3080 tiers, fewer than K -> all, a static tier out); ``overlap`` exact
(full / half / disjoint / None); the minute line with an injected clock (one line per minute, ov1 = the hand value 0.5, ov10 against m-10, None for a missing
minute, JSON round trip through ``FLLIPER_FORMHP_COLD_TS_PATH``); the distinct refusal counters (four bookings -> distinct=3, no_spare subset, fresh sets
after the swap) and the INFO line; the count_plan hook (line + inversions survive, switch off, a raising observe_plan); the take loop's booking
(``ref_n == gated["mailbox"] == refused_total`` on the bpfix worlds).
"""

from __future__ import annotations

import json
import logging
import os

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest

from flliper.srt.layers.moe import formhp_cold_ts as cts
from flliper.srt.layers.moe import formhp_tier_inv as ti
from flliper.srt.layers.moe.expert_heat_migration import STATIC_CLASS, TIER_PEER1, TIER_PEER2, tier_class_table

TC4 = tier_class_table(4)  # host, 3080a, 3080b, cpu, v100a (4), v100b (5)

# --------------------------------------------------------------------------------------------- the synthetic layout for coldest
# 7 experts per layer, columns: host 0 | 3080a 1 | 3080b 2 | 3080a 3 | 3080b 4 | cpu 3 | v100a 4
TIERS = np.array([[0, 1, 2, 1, 2, 3, 4],
                  [0, 1, 2, 1, 2, 3, 4],
                  [1, 1, 2, 1, 2, 3, 4]])
HEAT = np.array([[9, 5, 4, 5, 2, 1, 3],
                 [8, 7, 9, 6, 0, 5, 4],
                 [7, 2, 8, 2, 1, 6, 3]], dtype=np.float64)


def _lines(path: str):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh.read().splitlines() if ln.strip()]


# -------------------------------------------------------------------------------------------------------- coldest
def test_coldest_is_the_k_smallest_per_tier_and_layer_exactly():
    res = cts.coldest(HEAT, TIERS, TC4, 2)
    # layer 0 tier1: experts 1,3 both usage 5 -> tie, ids ascending [1,3]; tier2: expert 4 (usage 2) before 2 (usage 4)
    # layer 1 tier1: expert 3 (usage 6) before 1 (usage 7); tier2: expert 4 (usage 0) before 2 (usage 9)
    # layer 2 tier1: three experts, usage 2/2/7 -> [1,3,0], k=2 keeps [1,3] (the tie again by ids)
    assert res == {TIER_PEER1: {0: [1, 3], 1: [3, 1], 2: [1, 3]},
                   TIER_PEER2: {0: [4, 2], 1: [4, 2], 2: [4, 2]}}
    k1 = cts.coldest(HEAT, TIERS, TC4, 1)
    assert k1 == {TIER_PEER1: {0: [1], 1: [3], 2: [1]}, TIER_PEER2: {0: [4], 1: [4], 2: [4]}}


def test_coldest_with_k_above_the_expert_count_returns_all_and_only_the_two_3080_tiers():
    res = cts.coldest(HEAT, TIERS, TC4, 9)  # a layer holds at most 3 tier-1 experts -> all, usage order kept
    assert res[TIER_PEER1][2] == [1, 3, 0]
    assert set(res) == {TIER_PEER1, TIER_PEER2}  # only the two 3080 tiers appear ...
    # ... and every listed expert really sits on that tier of that layer (host / CPU / V100 columns never do)
    for tier in (TIER_PEER1, TIER_PEER2):
        for l in range(TIERS.shape[0]):
            want = {int(c) for c in np.flatnonzero(TIERS[l] == tier)}
            assert set(res[tier][l]) == want, (tier, l)


def test_a_static_tier_takes_no_part_in_the_cold_set():
    tc = tier_class_table(4, static_seats=(0,))  # seat 0 = tier code 1 is STATIC now
    assert int(tc[TIER_PEER1]) == STATIC_CLASS
    res = cts.coldest(HEAT, TIERS, tc, 3)
    assert all(res[TIER_PEER1][l] == [] for l in range(3))           # the static 3080a contributes nothing
    assert res[TIER_PEER2][0] == [4, 2]                              # the live one is unaffected


# -------------------------------------------------------------------------------------------------------- overlap
def test_overlap_is_the_share_of_a_that_b_contains():
    a = {TIER_PEER1: {0: [1, 3]}, TIER_PEER2: {0: []}}
    assert cts.overlap(a, {TIER_PEER1: {0: [1, 3, 7]}}) == 1.0
    assert cts.overlap(a, {TIER_PEER1: {0: [3, 7]}}) == 0.5
    assert cts.overlap(a, {TIER_PEER1: {0: [7, 8]}}) == 0.0
    assert cts.overlap(a, None) is None
    assert cts.overlap({}, a) is None       # empty a: no share to take
    assert cts.overlap(a, {}) == 0.0


# -------------------------------------------------------------------------------------------------------- the minute line (injected clock)
USAGE5 = np.array([[3, 1, 4, 2, 9, 7]], dtype=np.float64)     # tier1 -> [1, 0], tier2 -> [3, 5]
USAGE6 = np.array([[1, 6, 2, 9, 1, 7]], dtype=np.float64)     # tier1 -> [0, 2], tier2 -> [4, 5]
TIERROW = np.array([[1, 1, 1, 2, 2, 2]])
# minute 5 set A = {(1,0,1),(1,0,0),(2,0,3),(2,0,5)}, minute 6 set B = {(1,0,0),(1,0,2),(2,0,4),(2,0,5)}: two of four shared -> ov = 0.5


@pytest.fixture
def _path(tmp_path, monkeypatch):
    p = str(tmp_path / "formhp-cold-ts.jsonl")
    monkeypatch.setenv("FLLIPER_FORMHP_COLD_TS_PATH", p)
    monkeypatch.setenv("FLLIPER_FORMHP_COLD_TS_K", "2")
    return p


def test_one_line_per_minute_with_the_hand_overlaps(_path):
    ex = type("Ex", (), {})()
    cts.observe_plan(ex, USAGE5, TIERROW, TC4, now=5 * 60 + 1.0)          # minute 5: the first line
    cts.observe_plan(ex, USAGE5, TIERROW, TC4, now=5 * 60 + 30.0)         # same minute: nothing
    ls = _lines(_path)
    assert len(ls) == 1
    assert ls[0]["minute"] == 5 and ls[0]["k"] == 2 and ls[0]["ov1"] is None and ls[0]["ov10"] is None
    assert ls[0]["cold"] == {"1": {"0": [1, 0]}, "2": {"0": [3, 5]}}      # the hand-computed coldest sets
    assert ls[0]["ref_prev"] == {"minute": None, "distinct": 0, "distinct_no_spare": 0, "n": 0}
    cts.observe_plan(ex, USAGE6, TIERROW, TC4, now=6 * 60 + 1.0)          # minute 6: ov1 against minute 5
    ls = _lines(_path)
    assert len(ls) == 2
    assert ls[1]["minute"] == 6 and ls[1]["ov1"] == pytest.approx(0.5) and ls[1]["ov10"] is None
    assert ls[1]["ref_prev"] == {"minute": 5, "distinct": 0, "distinct_no_spare": 0, "n": 0}
    cts.observe_plan(ex, USAGE6, TIERROW, TC4, now=15 * 60 + 1.0)         # minute 15: hist has 5 (and 6), not 14
    ls = _lines(_path)
    assert len(ls) == 3
    assert ls[2]["minute"] == 15
    assert ls[2]["ov1"] is None                                           # minute 14 is missing
    assert ls[2]["ov10"] == pytest.approx(0.5)                            # minute 15's set against minute 5's: two of four shared


def test_the_default_path_follows_the_evidence_dir_rule(tmp_path, monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_COLD_TS_PATH", raising=False)
    monkeypatch.setenv("FLLIPER_PDFLIP_EVIDENCE_DIR", str(tmp_path))
    assert cts.default_cold_ts_path() == str(tmp_path / "formhp-cold-ts.jsonl")
    monkeypatch.setenv("FLLIPER_FORMHP_COLD_TS_PATH", str(tmp_path / "other.jsonl"))
    assert cts.default_cold_ts_path() == str(tmp_path / "other.jsonl")


# -------------------------------------------------------------------------------------------------------- the refusal book
def _enc(l: int, e: int) -> int:
    return l * cts._KEY_STRIDE + e


def test_distinct_refusals_count_once_per_pair_and_the_next_minute_carries_them(_path, caplog):
    caplog.set_level(logging.INFO, logger=cts.logger.name)
    ex = type("Ex", (), {})()
    cts.observe_plan(ex, USAGE5, TIERROW, TC4, now=20 * 60 + 1.0)         # minute 20 opens with empty counts
    cts.book(ex, 3, 7, "lane")
    cts.book(ex, 3, 7, "no_spare")                                        # the pair (3,7) twice, once per reason
    cts.book(ex, 3, 8, "lane")
    cts.book(ex, 4, 7, "no_spare")
    bk = cts.book_of(ex)
    assert bk.ref_n == 4                                                  # every call counts
    assert bk.ref_all == {_enc(3, 7), _enc(3, 8), _enc(4, 7)}             # distinct pairs: 3
    assert bk.ref_ns == {_enc(3, 7), _enc(4, 7)}                          # only the no_spare ones: 2
    cts.observe_plan(ex, USAGE5, TIERROW, TC4, now=21 * 60 + 1.0)         # minute 21 writes the ending minute's counts
    ls = _lines(_path)
    assert len(ls) == 2
    assert ls[1]["ref_prev"] == {"minute": 20, "distinct": 3, "distinct_no_spare": 2, "n": 4}
    assert bk.ref_all == set() and bk.ref_ns == set() and bk.ref_n == 0   # fresh sets after the swap (not cleared old ones leaked)
    ln = [r.getMessage() for r in caplog.records if "FORMHP-COLD-TS minute=" in r.getMessage()][-1]
    assert "minute=21" in ln and "distinct=3 distinct_no_spare=2 refused=4" in ln and f"path={_path}" in ln


def test_the_on_line_is_said_once(caplog):
    cts._SAID["on"] = False
    with caplog.at_level(logging.INFO, logger=cts.logger.name):
        cts.say_on()
        cts.say_on()
    lines = [r.getMessage() for r in caplog.records if "FORMHP-COLD-TS on:" in r.getMessage()]
    assert len(lines) == 1 and "FLLIPER_FORMHP_COLD_TS" in lines[0]


# -------------------------------------------------------------------------------------------------------- the count_plan hook
UH = np.array([[1.0, 2.0, 3.0], [4.0, 1.0, 5.0]])
TH = np.array([[0, 1, 2]] * 2)


def test_count_plan_writes_the_line_and_keeps_counting_inversions(_path):
    ex = type("Ex", (), {})()
    ti.count_plan(ex, UH, TH, TC4, None)
    assert ti.book_of(ex).now                                              # the inversion count still booked
    assert len(_lines(_path)) == 1                                         # one cold-ts line for this minute
    ti.count_plan(ex, UH, TH, TC4, None)                                   # same real minute -> still one line
    assert len(_lines(_path)) == 1


def test_switch_off_writes_no_line_but_still_counts_inversions(_path, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_COLD_TS", "0")
    ex = type("Ex", (), {})()
    ti.count_plan(ex, UH, TH, TC4, None)
    assert ti.book_of(ex).now                                              # the tier-inv instrument is unaffected
    assert not os.path.exists(_path)                                       # no cold-ts line at all


def test_a_raising_observe_plan_does_not_disturb_count_plan(_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("instrument broke")

    monkeypatch.setattr(cts, "observe_plan", boom)
    ex = type("Ex", (), {})()
    ti.count_plan(ex, UH, TH, TC4, None)                                   # must not raise despite the broken cold-ts
    assert ti.book_of(ex).now


# -------------------------------------------------------------------------------------------------------- the take loop
from test_formhp_v100_bpfix_1106 import _plan  # noqa: E402


def test_the_take_loop_books_every_refused_pair_and_matches_the_mailbox(_path):
    # the helper-based route (same worlds as test_formhp_tier_inv_1110.py's mailbox invariant): the real admission runs, its refusals land in BOTH books
    res, ex, d = _plan("full_v100_hot")
    bk = ti.book_of(ex)
    cold = cts.book_of(ex)
    assert ex.gated["mailbox"] == bk.refused_total() > 0
    assert cold.ref_n == bk.refused_total() == ex.gated["mailbox"]         # every refusal booked once, same count as the tier-inv book
    assert cold.ref_all and len(cold.ref_all) <= cold.ref_n
    L, E = ex.heat.shape
    assert all(0 <= key // cts._KEY_STRIDE < L and 0 <= key % cts._KEY_STRIDE < E for key in cold.ref_all)
    assert len(_lines(_path)) == 1                                         # the plan spoke one minute line (count_plan's hook)


# -------------------------------------------------------------------------------------------------------- the switch (Auflage 11.11.)
def test_the_cold_ts_switch_understands_the_documented_off_words(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_COLD_TS", "off")
    assert cts.enabled() is False                                   # the EnvBool does not parse "off" -- the documented word wins (formhp_shadow rule)
    monkeypatch.setenv("FLLIPER_FORMHP_COLD_TS", "no")
    assert cts.enabled() is False
    monkeypatch.setenv("FLLIPER_FORMHP_COLD_TS", "false")
    assert cts.enabled() is False
    monkeypatch.setenv("FLLIPER_FORMHP_COLD_TS", "0")
    assert cts.enabled() is False
    monkeypatch.setenv("FLLIPER_FORMHP_COLD_TS", "1")
    assert cts.enabled() is True
    monkeypatch.delenv("FLLIPER_FORMHP_COLD_TS", raising=False)
    assert cts.enabled() is True                                    # unset: the env layer's default (ON) still answers
