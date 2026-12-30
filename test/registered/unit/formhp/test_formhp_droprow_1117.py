# SPDX-License-Identifier: Apache-2.0
"""formhp-droprow-1117: a DROPPED job's LAND gives its arena rows back on a card that claims rows per expert (1Cat / V100).

P2B3 cd9ae1fa76: 226 LAND NACKs on the V100 x16, 113 "no spare row (the host names slot 84; capacity 96, all held)" -- the landed experts of refused jobs kept their rows
while the host counted them free. Pinned: a dropped, not-live expert is released; a live one (the map routes to it on this tier) is kept; one not held is skipped; the switch
off releases nothing (MUTANT: the live check dropped -> the live row is released -> red)."""
from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np  # noqa: E402

from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402

MY = 5


class _IO:
    def __init__(self, held):
        self.held = dict(held)   # (l, e) -> row
        self.released = []

    def local_of(self, l, e):
        return self.held.get((l, e))

    def release(self, l, e):
        self.released.append((l, e))
        return self.held.pop((l, e))


def _peer(held, live=()):
    tier = np.zeros((2, 8), np.int8)
    for l, e in live:
        tier[l, e] = MY
    return SimpleNamespace(my_tier=MY, seat=3, io=_IO(held), _tables=lambda: (tier, np.zeros_like(tier)))


def test_a_dropped_land_gives_its_row_back():
    p = _peer({(0, 3): 7, (1, 2): 9})
    n = SC.CascadeSwapDriver_release_dropped(p, [(4, 0, 3), (4, 1, 2)])
    assert n == 2 and sorted(p.io.released) == [(0, 3), (1, 2)]


def test_a_live_expert_keeps_its_row():
    p = _peer({(0, 3): 7}, live=[(0, 3)])
    live0 = SC.DROP_ROWS["live"]
    assert SC.CascadeSwapDriver_release_dropped(p, [(4, 0, 3)]) == 0
    assert p.io.released == [] and SC.DROP_ROWS["live"] == live0 + 1


def test_not_held_is_skipped():
    p = _peer({})
    assert SC.CascadeSwapDriver_release_dropped(p, [(4, 0, 3)]) == 0


def test_unreadable_map_releases_nothing():
    p = _peer({(0, 3): 7})
    p._tables = lambda: (_ for _ in ()).throw(RuntimeError("x"))
    assert SC.CascadeSwapDriver_release_dropped(p, [(4, 0, 3)]) == 0 and p.io.released == []


def test_switch(monkeypatch):
    assert SC._release_dropped_lands_on()
    monkeypatch.setenv("FLLIPER_FORMHP_RELEASE_DROPPED_LANDS", "0")
    assert not SC._release_dropped_lands_on()


def test_central_n_the_next_land_releases_a_dropped_jobs_orphans_first():
    # P2B32: each dropped job left orphan rows that were freed only at the next COMMIT -- the next LAND hit them first (V100-NACK). Now the LAND releases them before it picks rows.
    p = _peer({(0, 3): 7, (1, 2): 9}, live=[(1, 2)])
    p._landed = {(4, 0, 3): 7, (4, 1, 2): 9, (5, 0, 1): 2}
    seen = {}

    def body(todo, btodo, job):
        seen["released_before_body"] = list(p.io.released)

    p._land_copy_body = body
    p._pstage_drop = lambda older_than: None
    p._release_dropped_before = lambda job: SC.PeerSwapData._release_dropped_before(p, job)
    SC.PeerSwapData._land_copy(p, [], [], 5)
    assert seen["released_before_body"] == [(0, 3)]          # job 4 was dropped: its row released; the live expert (1, 2) keeps its row
    assert set(p._landed) == {(5, 0, 1)}                    # job 4's entries forgotten, job 5's kept
