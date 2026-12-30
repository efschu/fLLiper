# SPDX-License-Identifier: Apache-2.0
"""A model that waits for every round's tokens (DeepSeek-V4.1): what a round's scan loads switches while that round runs (formhp_graph_window.late_switch), its row is free for the scan
behind the next launch. Before: loaded behind R, switched behind R + 1, the row free behind R + 3."""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from test_formhp_bufswap_after_launch_1220 import _replay_boundary, _rig  # noqa: E402


def _rounds(monkeypatch, late, n=16):
    """(the tables' flips after every one of ``n`` rounds in which another expert is wanted, groups the late look sent, moves switched)."""
    from flliper.srt import formhp_graph_window as W

    BI, rig = _rig(monkeypatch)
    try:
        m0, f0, flips = int(BI.BX.STATS["switched_moves"]), rig.flips, []
        for r in range(n):
            rig.heat += 1e-6
            rig.heat[:, 7 + r % 5] += 40.0
            W.LATE["tick"] = late
            try:
                _replay_boundary(rig)                               # behind the launch: the acknowledgements ...
            finally:
                W.LATE["tick"] = False
            BI.SC.CascadeSwapDriver.after_launch(rig.d)             # ... then the scan
            for _ in range(6):
                rig.pump()                                          # its copies land and the partners answer long before the round ends
            if late:
                rig.bx.late_switch(time.monotonic(), 0.05)
            flips.append(rig.flips - f0)
        assert not rig.violations, rig.violations[:3]
        return flips, int(BI.BX.STATS.get("late_switches", 0)), int(BI.BX.STATS["switched_moves"]) - m0
    finally:
        BI.ke.install(None)


def test_a_round_switches_what_it_loaded(monkeypatch):
    f0, none, before = _rounds(monkeypatch, late=False)
    f1, some, after = _rounds(monkeypatch, late=True)
    assert none == 0 and some > 0 and after >= before and all(b >= a for a, b in zip(f0, f1)) and sum(f1) > sum(f0), (f0, f1, some, before, after)


def test_it_waits_no_longer_than_its_part_of_the_round_and_not_at_all_behind_a_switch(monkeypatch):
    BI, rig = _rig(monkeypatch)
    try:
        bx = rig.bx
        assert bx.late_switch(time.monotonic(), 0.05) == 0          # nothing loaded: nothing waited for
        flight = object.__new__(BI.BX._Flight)
        flight.__dict__.update(gid=1, moves=[(0, 0, 1, 0, 0, 0)], loads=[], t0=0.0, rows=[], batch=None, p2p_book=[], t_copy=0.0, t_ready=0.0)
        bx.flights = [flight]
        monkeypatch.setattr(type(bx), "_state", lambda self, f: "wait")
        t0 = time.monotonic()
        assert bx.late_switch(t0, 0.03) == 0
        assert 0.010 < time.monotonic() - t0 < 0.03                 # 0.4 of a round of 30 ms
        t0 = time.monotonic()
        assert bx.late_switch(t0 - 1.0, 0.03) == 0 and time.monotonic() - t0 < 0.005
        bx.switched = [flight]
        t0 = time.monotonic()
        assert bx.late_switch(t0, 5.0) == 0 and time.monotonic() - t0 < 0.005
        bx.switched = []
    finally:
        bx.flights = []
        BI.ke.install(None)


def test_the_window_asks_once_a_round(monkeypatch):
    from flliper.srt import formhp_graph_window as W
    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    asked = []
    monkeypatch.setattr(SC, "_INSTALLED", type("D", (), {"late_switch": lambda self, t, left: asked.append((t, left)) or 3})())
    W.LATE["t"] = 12.5
    assert W.late_switch(0.02) == 3 and W.late_switch(0.02) == 0 and asked == [(12.5, 0.02)]
