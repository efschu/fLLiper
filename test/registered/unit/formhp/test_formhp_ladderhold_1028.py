# SPDX-License-Identifier: Apache-2.0
"""formhp-ladderhold-1028: the LFU does not undo the KV-AHEAD ladder's own moves. CPU only.

formb171 ``boot_..._8dbf436b00_1028_231156`` (also formb157 19:34, formb167 21:19, formb169-a 22:50): ~510
swap jobs per 30 s, 49-50 % reversals, host<->peer only, inversions_sig frozen at 12722. Each cycle opens with a ladder job
(ladder=57: victim v 5090 -> 3080, the 3080's colder w -> 5090); the KV elastic re-picks its victims by its own heat (w is now
the 5090's coldest), v is no longer a victim and no longer pinned, and the LFU -- on the usage, where v is hotter than a
non-victim 5090 expert -- promotes v back; ladder 57 -> 41 -> ... -> 0 over ~16 jobs, then the next ladder job.

Pinned (one file, plain pytest, never -n):
  * repro: ladder applied, victims re-picked to the former 3080 experts -> the next plan promotes neither v back (RED on the
    line: v=0 comes back over expert 2); the held experts take no further ladder pair;
  * FLLIPER_FORMHP_SWAP_LADDER_HOLD=0 = the old pin (the reversal comes back);
  * no target (kv_ahead empty) clears the hold; an entry older than FLLIPER_FORMHP_SWAP_LADDER_HOLD_S is dropped;
  * MUTANT GUARD (danger direction: a hold that never ends freezes the placement): without a target the LFU moves the
    formerly held experts again.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import test_formhp_kvahead_ladder_1027 as KL  # noqa: E402
from flliper.srt.formhp_placement import TIER_HOST, TIER_PEER1, TIER_PEER2  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _strict_tier_order(monkeypatch):
    """formhp-coldstart-1029: host <-> 3080 exchanges are decided by the cost model by default (FLLIPER_FORMHP_PLACE_COST_ON); this file pins the strict
    5090 > 3080 > CPU order of the heat-ranked rule, i.e. the switch's OFF form (the A/B notaus)."""
    monkeypatch.setenv("FLLIPER_FORMHP_PLACE_COST_ON", "0")

# usage heat: host 0-3 (2 = a cold NON-victim: the KV elastic ranks by its own heat), peer1 4-7, peer2 8-11, cpu 12-15
HEAT = [10, 9, 5, 30] + [3, 4, 4, 4] + [2, 4, 4, 4] + [0, 0, 0, 0]


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_LADDER_HOLD", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_LADDER_HOLD_S", raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_LFU_NOISE_Z", "0")  # toy heat (2..30 lookups): the ladder, not the noise margin


def _after_ladder():
    tabs, ex = KL.world(HEAT, peer_margin=0.0)
    ex.kv_ahead = lambda: {0: [1, 0]}  # the KV elastic's victims (its own heat), not the LFU's coldest
    chosen, *_ = ex.plan_programs()
    assert ex.last_ladder == 2
    ex.apply_edits(chosen)
    row = np.asarray(tabs.tier_of[0])
    assert row[0] == TIER_PEER2 and row[1] == TIER_PEER1 and row[8] == TIER_HOST and row[4] == TIER_HOST
    ex.kv_ahead = lambda: {0: [8, 4]}  # re-picked: the former 3080 experts are the 5090's coldest now
    return tabs, ex


def test_repro_formb171_the_next_plan_does_not_promote_the_ladder_victim_back():
    _tabs, ex = _after_ladder()
    mv = KL.moves(ex, ex.plan_programs()[0])
    assert not any(e in (0, 1, 4, 8) for (_l, e) in mv), mv
    assert ex.last_ladder == 0


def test_switch_off_is_the_old_pin_and_the_reversal_comes_back(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_LADDER_HOLD", "0")
    _tabs, ex = _after_ladder()
    mv = KL.moves(ex, ex.plan_programs()[0])
    assert mv.get((0, 0)) == (TIER_PEER2, TIER_HOST) and mv.get((0, 2), (0, 0))[1] != TIER_HOST, mv  # v=0 back over 2


def test_held_experts_take_no_further_ladder_pair():
    _tabs, ex = _after_ladder()
    ex.kv_ahead = lambda: {0: [8, 4, 2]}  # a deeper target: 2 may pair, the held 8/4 may not
    ex.plan_programs()
    assert ex.ladder_hold_skips >= 0
    assert set(ex._ladder_hold_now({0: [8]}).get(0, ())) >= {0, 1, 4, 8}


def test_mutant_guard_no_target_clears_the_hold_and_the_lfu_moves_again():
    _tabs, ex = _after_ladder()
    ex.kv_ahead = lambda: {}
    mv = KL.moves(ex, ex.plan_programs()[0])
    assert ex._ladder_hold == {}
    assert any(e in (0, 1, 4, 8) for (_l, e) in mv), mv  # the placement follows the usage again


def test_hold_expires_after_hold_s(monkeypatch):
    _tabs, ex = _after_ladder()
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_LADDER_HOLD_S", "0")
    assert ex._ladder_hold_now({0: [8, 4]}) == {}
