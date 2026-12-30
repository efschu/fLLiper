# SPDX-License-Identifier: Apache-2.0
"""nemochonk-422b-1225: lent rows grow, a move is on its way into them, a prefill takes them back -- with no expert in any book yet. The move must neither be switched onto the lost
bytes nor be overtaken by the unmap."""
import logging
import types

import numpy as np
import pytest

from flliper.srt import formhp_lend_rows as LR
from flliper.srt.layers.moe import formhp_bufswap_exec as BX
from flliper.test.ci.ci_register import register_cpu_ci
from test_formhp_lend_decode_line_1225 import card  # noqa: F401

register_cpu_ci(est_time=12, suite="base-a-test-cpu")
HOST, CPU, E = 0, 3, 80


class _Drv:
    """Tables, a capacity that follows the arena, and a switch that is done at once (as the real one is after its commit)."""

    IDLE = state = "idle"
    next_job = 7

    def __init__(self, z):
        self.z, self.job, self.flips = z, None, []
        T, S, C = np.full((1, E), CPU), np.full((1, E), -1), np.arange(E)[None].copy()
        T[0, :40], S[0, :40] = HOST, np.arange(40)
        self.executor = types.SimpleNamespace(tables=types.SimpleNamespace(tier_of=T, slot_of=S, cpu_row=C))

    def _cap(self, l, t):
        return int(self.z.bound(l)) if t == HOST else 1 << 20

    def _lent_tier_code(self):
        return -9

    def _check_flip(self, moves):
        return None

    def bufswap_flip(self, moves, checked=False):
        t = self.executor.tables
        for l, e, _st, _sa, dt, da in moves:
            t.tier_of[l, e] = dt
            (t.slot_of if dt == HOST else t.cpu_row)[l, e] = da
        self.flips.append(list(moves))
        self.z.note_moves(moves)
        return True

    def bufswap_flip_checked(self, moves):
        return self.bufswap_flip(moves, checked=True)


@pytest.fixture
def world(card, monkeypatch):  # noqa: F811
    monkeypatch.setattr(BX, "STATS", dict(BX.STATS))
    drv = _Drv(card.z)
    h = object.__new__(next(c for c in vars(BX).values() if isinstance(c, type) and "_all_free" in vars(c)))
    h.drv, h.flights, h.switched, h.max_switch, h._xchg_more, h.board = drv, [], [], 64, False, None
    monkeypatch.setattr(type(h), "_settle", lambda self, moves: None)
    return types.SimpleNamespace(z=card.z, drv=drv, h=h)


def _flight(w, e, row):
    f = BX._Flight(gid=1, moves=[(0, e, CPU, e, HOST, row)])
    w.h.flights.append(f)
    return f


def test_a_move_into_a_row_that_was_given_back_meanwhile_is_not_switched(world):
    """MUTANT (no _drop_lost): the row is mapped again and free, every check says yes, the expert is switched onto an empty page."""
    w = world
    w.z.grow(7)
    lost, kept = _flight(w, 60, 44 + 6), _flight(w, 61, 44 + 2)
    assert LR._back_step(w.z, w.drv, 5, "a prefill waits") == "done"               # nobody sits above the cut
    w.z.grow(7)                                                                    # and the rows are there again
    assert w.h._all_free(lost.moves) is True                                       # what the switch asked until now
    assert w.h.switch([lost, kept]) == 1
    assert w.drv.executor.tables.tier_of[0, 60] == CPU and w.drv.executor.tables.slot_of[0, 61] == 46
    assert lost not in w.h.flights and w.h._xchg_more and BX.STATS["lend_lost_groups"] == 1
    again = _flight(w, 60, 44 + 6)                                                 # planned anew, copied into the page that is there now
    assert w.h.switch([again]) == 1 and w.drv.executor.tables.slot_of[0, 60] == 50


def test_the_unmap_waits_for_a_job_that_brings_an_expert_above_the_cut(world):
    """MUTANT (no job_above): unmapped under the job, its commit points the table at a row without memory."""
    w = world
    w.z.grow(7)
    mv = [(0, 60, CPU, 60, HOST, 44 + 6)]
    w.drv.job = types.SimpleNamespace(id=3, moves=mv)
    assert LR._back_step(w.z, w.drv, 5, "a prefill waits") == "busy" and w.z.lent_levels() == 7 and w.z.draining
    w.drv.job = None
    w.drv.bufswap_flip(mv)                                                         # it commits: now the books have it
    assert LR._back_step(w.z, w.drv, 5, "a prefill waits") == "launched"
    assert w.drv.executor.tables.tier_of[0, 60] == CPU                             # back on its RAM row
    assert LR._back_step(w.z, w.drv, 5, "a prefill waits") == "done" and w.z.lent_levels() == 5
    w.z.grow(7)
    w.drv.job = types.SimpleNamespace(id=4, moves=[(0, 61, CPU, 61, HOST, 44 + 1)])
    assert LR._back_step(w.z, w.drv, 5, "a prefill waits") == "done"               # a job below the cut is in nobody's way


def test_a_switch_onto_an_unmapped_row_is_said_aloud(world, caplog):
    w = world
    w.z.grow(3)
    with caplog.at_level(logging.ERROR):
        w.z.note_moves([(0, 60, CPU, 60, HOST, 44 + 2)])
        assert not caplog.records
        w.z.note_moves([(0, 61, CPU, 61, HOST, 44 + 3)])
    assert "MOVE INTO AN UNMAPPED ROW" in caplog.text and w.z.stats["into_unmapped"] == 1


def test_what_counts_as_lost(card, monkeypatch):  # noqa: F811
    z = card.z
    z.grow(8)
    g0 = LR.cut_gen()
    LR._back_step(z, types.SimpleNamespace(job=None), 5, "x")
    assert LR.cut_gen() == g0 + 1
    assert LR.lost_since(g0, 0, 44 + 5) and not LR.lost_since(g0, 0, 44 + 4) and not LR.lost_since(g0, 0, 10) and not LR.lost_since(g0 + 1, 0, 44 + 7)
    for i in range(300):
        z.grow(8)
        LR._back_step(z, types.SimpleNamespace(job=None), 7, "x")
    assert LR.lost_since(g0, 0, 44) and not LR.lost_since(g0, 0, 43)               # older than the log: every lent row, never a boot row
    monkeypatch.setitem(LR._INSTALLED, "lend", None)
    assert LR.cut_gen() == 0 and LR.lost_since(0, 0, 999) is False
