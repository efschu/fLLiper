# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1220 v14: the buffer row's book of the buffer-swap executor -- "taken -> restored", named and counted.

The rule (the VRAM corridor rule): the buffer row (one unoccupied row per card and layer) is a PLANNING target, soft at run time -- it may be
taken in an emergency and must come back at the next chance, with a line and a counter ("BUFFER-ROW taken by ... restored after N rounds"). Under the executor
``_central_first_aid`` does not run (``_central_compute(soll_only)`` returns before it), so the book is STATE-based in the executor's tick: every way that takes
a card's last unoccupied row counts (cpu / exchange / plan / demote, and ``other``: what no switch of the executor named -- the K/V, a room, the hand-back).
CPU only."""
from __future__ import annotations

import ast
import inspect
import logging
import os
import textwrap
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np  # noqa: E402

from flliper.srt.layers.moe import formhp_bufswap_exec as BX  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_lanes as LN  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

HOST, P1, CPU, V1 = 0, 1, 3, 4


class _Drv:
    """Two layers, cards of 4 rows: layer 0 -- the 5090 holds 3 (its buffer row free), the 3080 4 (NO buffer row since the boot), the V100 2; layer 1 -- 3, 3, 3."""

    def __init__(self):
        L, E = 2, 12
        self.T = np.full((L, E), CPU, np.int64)
        self.SL = np.full((L, E), -1, np.int64)
        for l, fill in enumerate(({HOST: 3, P1: 4, V1: 2}, {HOST: 3, P1: 3, V1: 3})):
            e = 0
            for tr, n in fill.items():
                for r in range(n):
                    self.T[l, e], self.SL[l, e] = tr, r
                    e += 1
        self.executor = SimpleNamespace(tables=SimpleNamespace(tier_of=self.T, slot_of=self.SL, cpu_row=np.full((L, E), 7, np.int64)), heat=np.ones((L, E)), L=L)
        self.seat_of_tier = {P1: 0, V1: 1}

    def _cap(self, l, t):
        return 4

    def lend_chain(self, drv_order=True):
        return SimpleNamespace(t3080=(P1,), v100=(V1,))


def _ex():
    drv = _Drv()
    board = LN.LaneBoard(np.zeros(LN.bytes_needed(2, 64) // 8, np.int64), 2, 64, create=True)
    ex = BX.BufSwapHost(drv, board, {LN.RING_MARLIN: object()}, v100_tiers=[V1], host_land=lambda l, e, r: None)
    ex.BUFROW_EVERY_S = 0.0
    return drv, ex


def _story(drv, ex):
    """boot look -> a CPU expert takes the 5090's last free row (+5 rounds) -> the exchange restores it (+7) -> something no switch named fills the V100 of layer
    1 (+1) -> a demote gives the 3080 of layer 0 its row back (+2)."""
    ex._bufrow_book()
    f = BX._Flight(gid=1, moves=[(0, 11, CPU, 7, HOST, 3)])
    ex._bufrow_note([f])
    drv.T[0, 11], drv.SL[0, 11] = HOST, 3                     # the switch's COMMIT
    BX.STATS["ticks"] += 5
    ex._bufrow_book()
    g = BX._Flight(gid=2, moves=[(0, 0, HOST, 0, V1, 2)], xchg=True)
    ex._bufrow_note([g])
    drv.T[0, 0], drv.SL[0, 0] = V1, 2
    BX.STATS["ticks"] += 7
    ex._bufrow_book()
    drv.T[1, 9], drv.SL[1, 9] = V1, 3                          # no switch of the executor: the K/V / a room / the hand-back
    BX.STATS["ticks"] += 1
    ex._bufrow_book()
    h = BX._Flight(gid=3, moves=[(0, 3, P1, 0, CPU, 7)])
    h.demote = True                                            # r2's mark
    ex._bufrow_note([h])
    drv.T[0, 3], drv.SL[0, 3] = CPU, -1
    BX.STATS["ticks"] += 2
    ex._bufrow_book()


def test_the_book_names_every_taken_buffer_row_with_its_cause_and_its_restore_after_n_rounds(caplog):
    drv, ex = _ex()
    s0 = dict(BX.STATS)
    with caplog.at_level(logging.INFO, logger=BX.logger.name):
        _story(drv, ex)
    d = {k: BX.STATS[k] - s0.get(k, 0) for k in ("bufrow_taken", "bufrow_restored", "bufrow_taken_cpu", "bufrow_taken_other", "bufrow_taken_exchange")}
    assert d == {"bufrow_taken": 2, "bufrow_restored": 2, "bufrow_taken_cpu": 1, "bufrow_taken_other": 1, "bufrow_taken_exchange": 0}, d
    assert BX.STATS["bufrow_open"] == 1 and set(ex._bufrow_open) == {(1, V1)} and BX.STATS["bufrow_rounds_max"] >= 15
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("BUFFER-ROW")]
    assert any(ln.startswith("BUFFER-ROW taken by cpu layer=0 tier=0 ") for ln in lines), lines
    assert any("layer=0 tier=0 taken by cpu restored after 7 rounds by exchange" in ln for ln in lines), lines
    assert any(ln.startswith("BUFFER-ROW taken by other layer=1 tier=4 ") for ln in lines), lines
    assert any("layer=0 tier=1 taken by boot restored after 15 rounds by demote" in ln for ln in lines), lines
    assert "bufrow_taken=" in ex.line() and "bufrow_open=" in ex.line()          # the counts ride the FORMHP-BUFSWAP line


def test_the_tick_books_and_every_switch_notes_its_cells_and_the_mutant_loses_the_causes(monkeypatch, caplog):
    src = textwrap.dedent(inspect.getsource(BX.BufSwapHost._tick))
    calls = [ast.unparse(n.func) for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Call)]
    assert calls.count("self._bufrow_book") == 1 and calls.count("self._bufrow_note") == 2 and calls.count("self.switch") == 2
    # the MUTANT: the switches do not note their cells -- the book still counts, but every cause is "other"
    monkeypatch.setattr(BX.BufSwapHost, "_bufrow_note", lambda self, flights: None)
    drv, ex = _ex()
    with caplog.at_level(logging.INFO, logger=BX.logger.name):
        _story(drv, ex)
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("BUFFER-ROW")]
    assert any(ln.startswith("BUFFER-ROW taken by other layer=0 tier=0 ") for ln in lines) and not any("taken by cpu" in ln for ln in lines), lines
