# SPDX-License-Identifier: Apache-2.0
"""``BufSwapHost.cpu_first_now`` looks for a row before it lists and sorts a layer's experts in RAM.

A card's row counts as free while a load is on its way into it. With DeepSeek-V4.1 that is so in most rounds somewhere: the layer's 200 experts in RAM were listed and sorted by heat, and then no card had a row for any
of them (2.6 of the 17 ms a round the exchange takes of the scheduler's thread, by 527 stacks of the running server). Who moves, and in what order, stays as it was: ``FLLIPER_FORMHP_ROWS_FIRST=0`` lists
them first and is the reference here."""

from __future__ import annotations

import inspect
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
from test_formhp_ram_rule_1225 import C, L_, P1, P2, _clean, _world  # noqa: F401

from flliper.srt.layers.moe import formhp_bufswap_exec as BX
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

ENV = "FLLIPER_FORMHP_ROWS_FIRST"


def _sorted_by(bx):
    """-> (what the scan launched, how many experts were given a rank to sort them by)."""
    code, n = {c for c in BX.BufSwapHost.cpu_first_now.__code__.co_consts if inspect.iscode(c)}, [0]

    def prof(frame, event, _arg):
        n[0] += event == "call" and frame.f_code in code and frame.f_code.co_name == "<lambda>"

    sys.setprofile(prof)
    try:
        got = bx.cpu_first_now()
    finally:
        sys.setprofile(None)
    return got, n[0]


def test_nobody_is_listed_where_no_card_has_a_row(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    w = _world(monkeypatch)
    in_ram = int((np.asarray(w.tables.tier_of) == C).sum())
    monkeypatch.setattr(w.bx, "_layers_with_room", lambda partners, L: np.ones(L, bool))      # (the count's answer while loads are on their way)
    assert _sorted_by(w.bx) == (0, 0) and not w.bx.flights
    monkeypatch.setenv(ENV, "0")                                                              # (read at every scan)
    assert _sorted_by(w.bx) == (0, in_ram) and in_ram > 60                                    # (all of them, for nothing)


def _some_rows(w, rng):
    """Some cards of some layers get rows nobody lives in, some of those are spoken for."""
    for l in range(L_):
        for t in (P1, P2):
            more = int(rng.integers(0, 4))
            first = w.caps[(l, t)]
            w.caps[(l, t)] = first + more
            w.cards[(l, t)] = np.concatenate([w.cards[(l, t)], np.zeros(more, np.int32)])
            taken = [r for r in range(first, first + more) if rng.random() < 0.4]
            if taken:
                w.bx.flights.append(BX._Flight(gid=900 + 10 * l + t, moves=[], rows=[(t, l, r) for r in taken], loads=[BX._Load("host", event=_Open())]))
    w.ex.heat[:] = rng.integers(0, 6, w.ex.heat.shape)                                        # (ties: the lower number goes first)


class _Open:
    def query(self):
        return False


@pytest.mark.parametrize("seed", range(12))
def test_the_same_experts_set_out_in_the_same_order(monkeypatch, seed):
    out = []
    for first in ("1", "0"):
        with monkeypatch.context() as mp:
            mp.setenv(ENV, first)
            w = _world(mp)
            _some_rows(w, np.random.default_rng(seed))
            w.bx.cpu_first_budget_s, was = 0.0, len(w.bx.flights)
            got = [w.bx.cpu_first_now(), w.bx.cpu_first_now()]                                                          # (a second look finds what the first has left)
            out.append((got, w.bx._cpu_waiting, [([tuple(map(int, m)) for m in x.moves], [tuple(map(int, r)) for r in x.rows]) for x in w.bx.flights[was:]], w.board.w.copy()))
    assert out[0][:3] == out[1][:3] and np.array_equal(out[0][3], out[1][3])
    if seed == 0:
        assert out[0][0][0] > 2
