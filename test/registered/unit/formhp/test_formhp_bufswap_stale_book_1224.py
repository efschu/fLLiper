"""qwen-1224: the V100 lane's book names a row an expert lived in long ago; a load into THAT row must not cost the expert the copy that is landing in another one.

Device, 24.12.2026 (start 15, eight sessions beginning together; arena events 12926 - 12930 of the V100b): expert (24, 160) landed in row 45, was given back three loads later, right in front of
a landing in row 48, and the switch that followed found no bytes: the seat refused the record, the maps of the ranks differed, the server ended.

Eight loads of a lane are issued one after the other and booked when they are DONE. The book (3 031 entries by then) still said 48 for expert 160, whose load into 45 was on its way; the load into 48 asked
the book who lies there and gave back "160" -- by expert, not by row: the copy that had just been claimed in 45.

Everything of ours is real: the lane board, the loader, the card's book (PeerSwapData), its arena hook's ``discard`` (OneCatArenaIO); only the arena's memory is a table."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.moe import formhp_arena_1cat as A1  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_lanes as LN  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_peer as BP  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="stage-a-test-cpu")
LAYERS, EXPERTS, TIER = 4, 32, 5
FREE, LANDED, LIVE = 0, 1, 2


class _Ing:
    """V100Ingest as the lane and ``discard`` use it: who is claimed where, refused by the same names."""

    dev = "cpu"

    def __init__(self):
        self.at = {}                       # (layer, row) -> [expert, state]

    def ingest_form(self, layer, expert, rec, slot, stream):
        if self.local_of(layer, expert) is not None:
            raise RuntimeError(f"layer {layer} expert {expert} is already in a local slot")
        if (layer, slot) in self.at:
            raise RuntimeError(f"layer {layer}: local slot {slot} is not free")
        self.at[(layer, slot)] = [expert, LANDED]
        return slot

    def local_of(self, layer, expert):
        return next((r for (l, r), (e, _s) in self.at.items() if l == layer and e == expert), None)

    def holds(self, layer, live_only=False):
        return [e for (l, _r), (e, s) in self.at.items() if l == layer and (s == LIVE or not live_only)]

    def release(self, layer, expert, stream=None):
        del self.at[(layer, self.local_of(layer, expert))]


@pytest.fixture
def card():
    ing = _Ing()
    io = NS(ing=ing, stream=None, on_freed=None)
    for name in ("discard", "_freed"):                                                  # the card's own, bound to this arena
        setattr(io, name, getattr(A1.OneCatArenaIO, name).__get__(io))
    tm = NS(tier_of=torch.zeros((LAYERS, EXPERTS), dtype=torch.int8), slot_of=torch.zeros((LAYERS, EXPERTS), dtype=torch.int16))
    data = SC.PeerSwapData(NS(index=lambda seat, direction, job: {}, bar=None, codec=NS()), NS(blocks={l: NS(gs13=torch.zeros(4), gs2=torch.zeros(4)) for l in range(LAYERS)}), TIER, 3, tm, arena_io=io)
    board = LN.LaneBoard(np.zeros(LN.bytes_needed(4, 16) // 8, np.int64), 4, 16, create=True)
    fields = [{"name": "w", "dtype": "uint8", "shape": [16], "offset": 0, "nbytes": 16}]
    lane = BP.V100BufferLoader(ing, fields, board, 3, torch.zeros(4096, dtype=torch.uint8), data=data)
    seq = [0]

    def load(*items):
        """One swing: the loads are issued back to back, booked when they are done. -> their states"""
        cmds = []
        for l, e, r in items:
            seq[0] += 1
            cmds.append((l, e, r, LN.RING_ONECAT, 0, 16, seq[0]))
        s = board.post(3, cmds)
        for _ in range(3):
            lane.at_round()
        return [board.status(3, q)[0] for q in s]

    def lives(l, e):
        r = ing.local_of(l, e)
        ing.at[(l, r)][1] = LIVE
        tm.tier_of[l, e], tm.slot_of[l, e] = TIER, r

    def leaves(l, e):
        """The exchange moves it to another card: the commit hook gives the row back, the book is not asked (OneCatCommitHooks.post_cells)."""
        ing.release(l, e)
        tm.tier_of[l, e] = 0

    return NS(ing=ing, data=data, lane=lane, load=load, lives=lives, leaves=leaves, tm=tm)


def _switch(c, l, e, r):
    """The COMMIT of a switch without a copy, as the commit hook asks it: the bytes are held where the record says, or the seat refuses."""
    assert c.ing.local_of(l, e) == r, f"expert ({l}, {e}) enters slot {r} of this peer but no DOWN slot carries its bytes (held in {c.ing.local_of(l, e)})"


def test_a_load_into_the_row_an_expert_lived_in_leaves_the_copy_that_is_landing(card):
    assert card.load((1, 7, 12)) == [LN.DONE]
    card.lives(1, 7)
    card.leaves(1, 7)                                                                   # the book goes on saying 12
    assert card.data.shadow_slots() == {(1, 7): 12}
    assert card.load((1, 7, 9), (1, 20, 10), (1, 21, 12)) == [LN.DONE] * 3              # one swing: 7 into row 9, somebody else into row 12
    for e, r in ((7, 9), (20, 10), (21, 12)):
        _switch(card, 1, e, r)
    assert card.data.shadow_slots() == {(1, 7): 9, (1, 20): 10, (1, 21): 12} and card.lane.orphans_dropped == 0
    assert card.data._shadow_at == {(1, 9): 7, (1, 10): 20, (1, 12): 21}                # ... and nobody is named twice


def test_the_same_in_the_other_order_and_over_two_swings(card):
    for e, r in ((7, 12), (8, 13)):
        assert card.load((1, e, r)) == [LN.DONE]
        card.lives(1, e)
        card.leaves(1, e)
    assert card.load((1, 21, 12), (1, 7, 13), (1, 8, 12 + 2)) == [LN.DONE] * 3          # 21 takes 7's old row, 7 takes 8's, 8 a new one
    for e, r in ((21, 12), (7, 13), (8, 14)):
        _switch(card, 1, e, r)
    assert card.load((1, 22, 15), (1, 23, 16)) == [LN.DONE] * 2
    assert {k: v[0] for k, v in card.ing.at.items()} == {(1, 12): 21, (1, 13): 7, (1, 14): 8, (1, 15): 22, (1, 16): 23}


def test_many_swings_of_a_busy_server_lose_no_copy(card):
    """Experts come, live, leave and come back, eight loads a swing: whatever lands is there at its switch, and the book names the rows the arena holds."""
    rng = np.random.default_rng(11)
    away = {l: list(range(EXPERTS)) for l in range(LAYERS)}
    here = {l: {} for l in range(LAYERS)}
    for swing in range(400):
        items = []
        for _ in range(8):
            l = int(rng.integers(LAYERS))
            free = [r for r in range(12) if r not in here[l].values() and (l, r) not in [(a, c) for a, _b, c in items]]
            gone = [e for e in away[l] if (l, e) not in [(a, b) for a, b, _c in items]]
            if free and gone:
                items.append((l, int(rng.choice(gone)), int(rng.choice(free))))
        assert card.load(*items) == [LN.DONE] * len(items), swing
        for l, e, r in items:
            _switch(card, l, e, r)
            card.lives(l, e)
            here[l][e] = r
            away[l].remove(e)
        for l in range(LAYERS):
            for e in [e for e in here[l] if rng.random() < 0.6]:
                card.leaves(l, e)
                del here[l][e]
                away[l].append(e)
        assert all(card.ing.local_of(l, e) == r for l in range(LAYERS) for e, r in here[l].items()), swing
    assert card.lane.orphans_dropped == 0


def test_a_real_orphan_is_still_given_back_and_a_live_home_never(card):
    assert card.load((2, 5, 6)) == [LN.DONE]                                            # its group is dropped: the copy stays LANDED, the tables never name it
    assert card.load((2, 9, 6)) == [LN.DONE] and card.ing.local_of(2, 5) is None and card.lane.orphans_dropped == 1      # another expert into its row
    assert card.load((2, 9, 7)) == [LN.DONE] and card.ing.at == {(2, 7): [9, LANDED]} and card.lane.orphans_dropped == 2  # the same expert into another row
    card.lives(2, 9)
    assert card.load((2, 11, 7)) == [LN.FAIL] and card.ing.at == {(2, 7): [9, LIVE]}     # a home: the load fails by name


def test_a_refused_load_does_not_leave_a_name_that_costs_a_copy_later(card):
    """The claim notes the row before the bytes land: a load that fails there leaves the note without a copy."""
    card.ing.at[(3, 4)] = [30, LIVE]                                                    # somebody else's home: the load into it is refused
    assert card.load((3, 6, 4)) == [LN.FAIL]
    del card.ing.at[(3, 4)]
    assert card.load((3, 6, 8), (3, 31, 4)) == [LN.DONE] * 2
    _switch(card, 3, 6, 8)
    _switch(card, 3, 31, 4)
