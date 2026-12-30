# SPDX-License-Identifier: Apache-2.0
"""formhp-nospare-b5-1113 (NS6B5 -> NS9B5, decision 14.11.): the relay branch of the ring plan asks the source's UP share (``admit_peer``) BEFORE the destination's DOWN share (``admit_fill``) and gives
a UP share back (``admit_peer.undo``) when no V100 home is found -- a DOWN item counted for a relay whose UP was refused was a phantom in the V100 seat's share. CPU doubles only (``test_formhp_nocpu_1108``'s ring world).
"""
from __future__ import annotations

import inspect
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


# ------------------------------------------------------------------------------------------------------------- the relay branch: the source's UP share before the destination's DOWN share
def _relay_clean():
    for k in list(sc.RING_PARK):
        sc.RING_PARK[k] = 0
    sc._RING_PARK_SAID.clear()


def test_relay_asks_the_source_up_share_before_the_destination_down_share(monkeypatch):
    import test_formhp_nocpu_1108 as N

    _relay_clean()
    monkeypatch.setattr(sc, "_ring_room_wanted", lambda drv: True)
    d = N._relay_world(N.HAVE_RELAY)                                              # the 3080 short on layer 0; the x16 / x4 have free homes
    d._cpu_row_for = lambda l, e, taken: (500 + e, False)
    fills = []
    mv = sc.CascadeSwapDriver._ring_moves(d, lambda seat: False, lambda seat: True, lambda seat: fills.append(seat) or True)
    assert not fills                                                              # the UP share refused: no DOWN item was counted for a relay that cannot happen (a phantom in the V100 seat's share)
    assert not [m for m in mv if m[2] == N.TH3080]
    assert sc.RING_PARK["relay"] == 0


def test_relay_gives_a_counted_up_share_back_when_no_v100_home_is_there(monkeypatch):
    import test_formhp_nocpu_1108 as N

    _relay_clean()
    monkeypatch.setattr(sc, "_ring_room_wanted", lambda drv: True)
    used = {"up": 0}

    def up(seat):
        used["up"] += 1
        return True

    up.undo = lambda seat: used.__setitem__("up", used["up"] - 1)
    full = {N.TIER_HOST: [2, 2], N.TH3080: [1, 2], N.T4: [2, 2], N.T5: [2, 2]}     # no V100 home free: the CPU row (physics)
    d = N._relay_world(full)
    d._cpu_row_for = lambda l, e, taken: (500 + e, False)
    mv = sc.CascadeSwapDriver._ring_moves(d, up, lambda seat: True, lambda seat: True)
    assert mv and all(m[4] == N.TIER_CPU for m in mv if m[2] == N.TH3080)
    assert used["up"] == len(mv)                                                  # one UP per move that happens (the CPU parks): the relay attempt left no phantom UP


def test_relay_still_parks_on_a_free_v100_home_with_both_shares(monkeypatch):
    import test_formhp_nocpu_1108 as N

    _relay_clean()
    monkeypatch.setattr(sc, "_ring_room_wanted", lambda drv: True)
    d = N._relay_world(N.HAVE_RELAY)
    d._cpu_row_for = lambda l, e, taken: (500 + e, False)
    ups, downs = [], []
    mv = sc.CascadeSwapDriver._ring_moves(d, lambda seat: ups.append(seat) or True, lambda seat: True, lambda seat: downs.append(seat) or True)
    sc._ring_book(getattr(sc._AUX_TL, "ring_notes", None) if getattr(sc._AUX_TL, "snap", None) is not None else d._ring_notes)   # (what N._fill does after the moves)
    assert len(mv) == 1 and mv[0][2] == N.TH3080 and mv[0][4] == N.T4 and sc.RING_PARK["relay"] == 1
    assert len(ups) == 1 and len(downs) == 1                                      # exactly one share each


def test_relay_source_pin():
    src = inspect.getsource(sc.CascadeSwapDriver._ring_moves)
    i = src.index("PEER RELAY")
    j = src.index("admit_fill(self.seat_of_tier[u])", i)
    assert src.index("if not admit_peer(s_src):", i) < j                          # the source's UP share is asked before any destination's DOWN share


