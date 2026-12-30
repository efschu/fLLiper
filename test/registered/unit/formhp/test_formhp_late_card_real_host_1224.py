# SPDX-License-Identifier: Apache-2.0
"""qwen-1224: the bar "no load of an expert whose last record a V100 has not taken over" (HostControl.late_experts_open) asked of the host control the SERVER builds, with real records over the real control
channel to two real cards: the bookkeeping tests (test_formhp_late_card_1224) ask a control without a constructor."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import test_formhp_flip_record_stream_1222 as FR  # noqa: E402
from test_formhp_flip_record_stream_1222 import _env, fabric_window_pointers, pg, sim, world  # noqa: E402,F401
from flliper.srt.formhp_placement import TIER_PEER1, TIER_PEER2  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


def test_the_servers_own_control_says_which_experts_a_late_card_has_still_to_move(sim, world, fabric_window_pointers):  # noqa: F811
    f = FR.Flip(world, sim)
    hc = f.hc
    assert not hc.late_experts_open(1, [0], [0]).any() and "_late_cells" not in hc.__dict__          # no card is late: nothing is kept
    hc.lazy_seats = frozenset({1})                                                                   # the second card answers when its next round starts, as the V100s do
    for i in range(3):
        FR._armed(f)
        cells = f.cells(tier=TIER_PEER2 if i % 2 else TIER_PEER1)
        l, e = cells[:, 0].tolist(), cells[:, 1].tolist()
        other = next(x for x in range(FR.kit.E) if x not in e)
        said = []

        def out():
            f.send(cells, stamp=0)                                                                   # inside round R: the cards read it when R+1 starts, no card has taken it over
            said.append((hc.late_experts_open(1, l, e), hc.late_experts_open(0, l, e), hc.late_expert_open(1, 0, other), hc.late_expert_open(1, l[0], e[0])))

        FR.TG.accept(f.round(3, at={1: out}))
        f.edit()
        (late, prompt, untouched, one), = said
        assert late.all() and late.size == len(l) and one and not prompt.any() and not untouched
        FR._armed(f)
        FR.TG.accept(f.round(3))                                                                     # R+1: both cards read it at its start
        f.settled(i + 1)
        assert not hc.late_experts_open(1, l, e).any() and not hc._late_cells                        # taken over: the loads go, the book is empty
    f.w.close()
    assert np.unique(cells[:, 0]).size == FR.kit.L
