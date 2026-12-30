# SPDX-License-Identifier: Apache-2.0
"""What comes right behind a decode RUN that ended before a switch's round: a round of Python's, the next RUN, a prompt's pass -- each of them on ONE table on every card, although the cards were armed before the host made
the record due. The world is test_formhp_flip_record_stream_1222's (the real host, two real 3080 runtimes on threads, the real control channel, the armed wait compiled from the kernel's source, exact sums). ``blind`` = the
arming as it was: what each of the three cases did then, so that the case is known to see it."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import test_formhp_blind_arm_1225 as BA  # noqa: E402
from test_formhp_flip_record_stream_1222 import _env, fabric_window_pointers, sim, world  # noqa: E402, F401
from flliper.srt.formhp_placement import TIER_PEER1, TIER_PEER2  # noqa: E402
from flliper.srt.layers.moe import formhp_control as FC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=90, suite="base-a-test-cpu")

ROWS, PROMPT = 3, 21


def _run(f, rounds, *, switch_at=None, ahead=2, tier=TIER_PEER1):
    """One RUN of the round engine as the cards see it: its rounds back to back. A switch goes out inside round ``switch_at`` for the head ``ahead`` rounds on; the host's own table turns over at that head. A RUN that ends
    before it: the record is made due at once and the host turns over with it (the post the engine did not reach). -> layers summed wrongly"""
    bad, head, base = [], None, int(f.host.round_no)
    for i in range(rounds):
        if head is not None and int(f.host.round_no) == head:
            f.edit()
            f.spoil_vacated()
            head = None
        at = None
        if i == switch_at:
            cells = f.cells(tier=tier)
            f.pending = cells
            head = base + i + ahead
            at = {1: lambda: f.hc.send(cells, FC.tier_map_digest(f.tm, extra=np.asarray(cells, np.int64)), stamp=head)}
        bad += f.round(ROWS, at=at, check=False).bad
    if head is not None:
        assert f.hc.restamp_now()
        f.edit()
    return bad


@pytest.mark.parametrize("blind", [False, True])
@pytest.mark.parametrize("after", ["a round of Python's", "a new run", "a prompt's pass"])
def test_behind_a_run_that_ended_before_the_switchs_round(sim, world, fabric_window_pointers, after, blind):  # noqa: F811
    f = BA._flip(world, sim, tick_s=5.0)                    # (the cards' own look comes too late, however busy this machine is)
    if blind:
        for gr in f.grs.values():
            gr.reads_stamp = False
        f.round(ROWS)
    n, wrong = f.hc.n_sent, []
    for i in range(3):
        assert not _run(f, 3, switch_at=1, ahead=3, tier=TIER_PEER2 if i % 2 else TIER_PEER1)       # ends one round before the switch's
        n += 1
        if after == "a new run":
            wrong += _run(f, 5, switch_at=2, ahead=2)                                                # .. itself with a switch it does reach
            n += 1
        else:
            wrong += f.round(ROWS if after == "a round of Python's" else PROMPT, check=False).bad
        f.spoil_vacated()
        f.settled(n)
        assert not f.round(ROWS, check=False).bad                                                    # one round on, everybody agrees again
    assert bool(wrong) == (blind and after != "a prompt's pass"), wrong
    f.w.close()
