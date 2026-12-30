# SPDX-License-Identifier: Apache-2.0
"""formhp-nospare-b5-1113 NS9B5 cap-collapse fix (NS7B5 boot 51b84cd61f_1113_204612: 31 LAND-STAGE-NACK lines halved the pair cap 41 -> 20 -> 10 -> 5 -> 2 -> 1 in 18 s, ``cap_pairs:1`` to the end of the boot):
the card's NACK carries the pairs it can hold (the capacity word), the host sets its cap to that in ONE step; without an answer the blind halving stays. CPU doubles only."""
from __future__ import annotations

import inspect
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

from flliper.srt.layers.moe import formhp_arena_1cat as ar  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _driver():
    d = sc.CascadeSwapDriver.__new__(sc.CascadeSwapDriver)
    d.skips = {}
    d.state = d.STAGING_UP
    return d


def _job(n):
    j = sc._Job(id=11, programs=[object()] * n, planned={}, link=0, deferred=0)
    return j


def test_the_cards_answer_is_the_cap_in_one_step_never_above_the_job_and_never_below_one():
    d = _driver()
    assert sc.CascadeSwapDriver._stage_cap_halve(d, _job(41), [30, 0]) == 41 and d._stage_cap_dyn == 30      # 41 -> 30 in ONE nack (it was 20, 10, 5, 2, 1)
    d._stage_cap_dyn = None
    sc.CascadeSwapDriver._stage_cap_halve(d, _job(41), [60])
    assert d._stage_cap_dyn == 40                                                                              # an answer above the job's size cannot raise it
    d._stage_cap_dyn = None
    sc.CascadeSwapDriver._stage_cap_halve(d, _job(41), [0, 0])
    assert d._stage_cap_dyn == 20                                                                              # no answer: the blind halving stays
    d._stage_cap_dyn = None
    sc.CascadeSwapDriver._stage_cap_halve(d, _job(1), [5])
    assert d._stage_cap_dyn == 1


def test_the_stage_nack_of_a_card_sets_the_cap_to_what_the_card_named():
    d = _driver()
    job = _job(12)
    d.job = job
    d.mailbox = types.SimpleNamespace(stride=1 << 20)
    assert sc.CascadeSwapDriver._stage_nack_apply(d, job, "LAND", [{"peer": 1, "seat": 0, "layer": 0, "expert": 1, "capacity": 7}]) is True
    assert d._stage_cap_dyn == 7 and d.job is None and d.skips["land_stage_nack"] == 1


def test_a_stub_ingest_without_staged_drops_nothing_and_the_sources_carry_the_word():
    ing = ar.V100Ingest.__new__(ar.V100Ingest)
    assert ing.drop_staged(5) == 0
    assert "this card fits {fit} pair(s)" in inspect.getsource(sc.PeerSwapData.stage_pairs) and "(int(run[0][1]), int(run[0][2]), fit, LAND_STAGE_NACK)" in inspect.getsource(sc.PeerSwapData.stage_pairs)
    assert "(int(layer), int(expert), fit, STAGE_NACK)" in inspect.getsource(ar.OneCatArenaIO._stage_item)
