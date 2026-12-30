# SPDX-License-Identifier: Apache-2.0
"""v100-1225: the record of a switch and the next round's first request, one right behind the other, on cards that are armed for that round.

A switch of an idle server, and one in front of a prompt's pieces: the 5090 is through with everything, its own table is changed, the record is sent, and the next round's request follows at once. A
card that is armed for this round must not begin it with the table it has. Either its idle wait sees the record, or -- the request was there first -- the armed wait looks at the inbox behind the request's own flag, and where the
request does not fit the armed round (another number of rows, a prompt's piece) Python looks once more behind the visible request. None of this may depend on who is a few microseconds earlier.

The world is test_formhp_flip_record_stream_1222's: the real host runtime, two real partner runtimes on their threads, the real control channel, the armed wait compiled from the kernel's own source, exact sums. Every switch is sent
at another moment of the cards' boundary: they may be armed, about to arm, or still at the end of the round before."""
from __future__ import annotations

import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import test_formhp_flip_record_stream_1222 as FR  # noqa: E402
from test_formhp_flip_record_stream_1222 import _env, fabric_window_pointers, sim, world  # noqa: E402, F401
from flliper.srt.formhp_placement import TIER_CPU, TIER_PEER1, TIER_PEER2  # noqa: E402
from flliper.srt.layers.moe import formhp_control as FC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=120, suite="base-a-test-cpu")
kit = FR.kit
N = int(os.environ.get("RECORD_AND_REQUEST_N", "24"))


def _wait(rng):
    """0 .. 2 ms, half of the time nothing at all."""
    t = rng.choice((0.0, 0.0, 0.0, 2e-5, 1e-4, 5e-4, 2e-3))
    end = time.perf_counter() + t
    while time.perf_counter() < end:
        pass


def _acked(f):
    end = time.monotonic() + 5.0
    while not f.hc.acked():
        assert time.monotonic() < end, "a card did not take the record over"
        time.sleep(0.0002)


def _onto(f, tier):
    """One expert a layer out of host RAM into a free row of ``tier``: the way 45 experts at a time reach a V100 in front of a prompt."""
    out = []
    for l in range(kit.L):
        e = next(x for x in range(kit.E) if int(f.tm.tier_of[l, x]) == TIER_CPU)
        n = f.next_row = f.next_row + 1
        f.w.arenas[tier].rows[(l, n)] = f.w.arenas[TIER_CPU].rows[(l, int(f.tm.cpu_row[l, e]))]
        out.append((l, e, tier, n, -1))
        f.home = getattr(f, "home", []) + [(l, e, int(f.tm.cpu_row[l, e]), tier, n)]
    return np.asarray(out, np.int32)


def _back(f):
    out = [(l, e, TIER_CPU, -1, r) for l, e, r, _t, _n in f.home]
    f.vacated += [(t, l, n) for l, _e, _r, t, n in f.home]
    f.home = []
    return np.asarray(out, np.int32)


def _send(f, cells):
    """As the driver does it outside a replay: the 5090's table (its stream is drained), then the record."""
    FC.apply_cells(f.tm, cells)
    f.hc.send(cells, FC.tier_map_digest(f.tm))


@pytest.mark.parametrize("names", ["0", "1"], ids=["a record without a round", "one that names it"])
@pytest.mark.parametrize("looks", ["the idle wait looks at the inbox", "only the request path looks", "Python looks every 2 ms"])
@pytest.mark.parametrize("rows", ["the armed number of rows", "another number of rows", "a prompt's pieces"])
def test_the_record_and_the_request_right_behind_it(sim, world, fabric_window_pointers, monkeypatch, looks, rows, names):  # noqa: F811
    monkeypatch.setenv(FC.TABLE_ROUND_ENV, names)
    f = FR.Flip(world, sim)
    f.hc.round_fn = lambda: int(f.host.round_no)
    for gr in f.grs.values():
        gr.liveness_every_s = 0.002 if looks.startswith("Python") else 5.0
        if not looks.startswith("the idle"):
            gr.idle_ctrl_event = None
    f.round(3)
    rng = random.Random(len(looks) * 100 + len(rows))
    wrong = []
    for i in range(N):
        n = f.hc.n_sent
        if rng.random() < 0.5:
            FR._armed(f)                                                     # (else: the cards are on their way from the round before)
        for k in range(rng.choice((1, 1, 2))):                               # two switches in a row, as in front of a prompt's first piece: the second waits for the first one's answers
            if k:
                _acked(f)
            what = rng.randrange(4)
            tier = rng.choice((TIER_PEER1, TIER_PEER2))
            if getattr(f, "home", None):
                cells = _back(f)
            else:
                cells = _onto(f, tier) if what else f.cells(tier=tier)
            _send(f, cells)
            n += 1
            _wait(rng)
        T = {"the": 3, "ano": rng.choice((1, 2, 4)), "a p": rng.choice((6, 8, 21))}[rows[:3]]
        wrong += [(i, T, x) for x in f.round(T, check=False).bad]
        f.spoil_vacated()
        f.settled(n)
        if rng.random() < 0.5:
            wrong += [(i, 3, x) for x in f.round(3, check=False).bad]
    assert not wrong, wrong[:8]
    assert f.hc.table_rounds == ({"same": 2 * f.hc.n_sent, "early": 0, "late": 0, "unsaid": 0} if names == "1" else None)
    f.w.close()


def test_mutant_a_card_that_does_not_look_begins_with_the_old_table(sim, world, fabric_window_pointers):  # noqa: F811
    """The proof that the cases above would see it: the same with a card that is armed blind."""
    f = FR.Flip(world, sim)
    for gr in f.grs.values():
        gr.liveness_every_s = 5.0
        words = gr._arm_words
        gr._arm_words = lambda *a, _w=words, **k: (-1, *_w(*a, **k)[1:])
    f.round(3)
    f.round(3)
    FR._armed(f)
    _send(f, f.cells(tier=TIER_PEER2))
    assert f.round(3, check=False).bad
