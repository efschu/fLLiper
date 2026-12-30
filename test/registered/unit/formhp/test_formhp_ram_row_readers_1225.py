# SPDX-License-Identifier: Apache-2.0
"""nemochonk-422b-1225: who still reads a row in host RAM. A round reads the rows of the table it was launched with: the processor does, and a partner card that takes experts off it (FORMHP-RAM-SHARE). When the exchange
moves an expert out of RAM its row is free for the next one, but the round launched before the switch may still be on the cards. Both readers are through when the first card is through with that round, it waits for
their answers in every layer; the exchange has to leave the row alone until then. A row written too early gives a wrong sum that nothing reports."""
from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pytest

import test_formhp_ram_rule_1225 as RW
from test_formhp_ram_rule_1225 import _clean  # noqa: F401  (a fixture: the rules this model exchanges by, the code's own are another model's)
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


def _rounds(monkeypatch, forget=False, unfenced=False, n=240, seed=5):
    """-> (rows opened for writing, those of them that a round still on the cards could read)."""
    w = RW._world(monkeypatch)
    flight = []                                                              # (round, the rows its table names), the newest last
    st = {"n": 0, "commit": False, "old": None, "opened": 0}
    early = []

    def opened(keys):
        for l, r in keys:
            st["opened"] += 1
            early.extend((int(l), int(r), f) for f, rows in flight if (int(l), int(r)) in rows)

    def launch(real=w.bx.after_launch):
        if st["commit"]:                                                     # a switch took effect at this boundary: every round launched so far has the table before it
            st["old"] = st["n"]
            if forget:
                w.bx.switched = []
        st["n"] += 1
        T, R = np.asarray(w.tables.tier_of), np.asarray(w.tables.cpu_row)
        flight.append((st["n"], {(int(l), int(R[l, e])) for l, e in zip(*np.nonzero(T == RW.C))}))
        return real()

    def fence():                                                             # (the driver waits for the event behind the last switch: those rounds are through)
        if st["old"] is not None:
            flight[:] = [f for f in flight if f[0] > st["old"]]
            st["old"] = None

    w.d.store._row_seq_open, w.bx.after_launch = opened, launch
    w.d._commit_fence = (lambda: None) if unfenced else fence
    rng = np.random.default_rng(seed)
    for i in range(n):
        if i % 40 == 0:
            hot = rng.choice(RW.E_, 20, replace=False)                       # another topic: other experts come out of RAM
        del flight[:-2]                                                      # the scheduler has read the results of everything before
        st["commit"] = w.d.job is not None
        w.round(RW._lookups(rng, hot))
    return st["opened"], early


@pytest.mark.parametrize("seed", range(4))
def test_a_row_in_ram_is_written_only_when_no_round_reads_it_any_more(monkeypatch, seed):
    n, early = _rounds(monkeypatch, seed=seed)
    assert n > 30, "nothing moved: the test says nothing"
    assert not early, f"{len(early)} of {n} rows written while a round could read them, the first: layer {early[0][0]} row {early[0][1]}, round {early[0][2]}"


@pytest.mark.parametrize("how", ["forget", "unfenced"])
def test_the_test_sees_a_row_that_is_written_too_early(monkeypatch, how):
    """Without either half of the guard: the executor forgets the rows of the switch that has just gone out; the driver does not wait for the rounds before it."""
    n, early = _rounds(monkeypatch, **{how: True})
    assert n > 30 and early
