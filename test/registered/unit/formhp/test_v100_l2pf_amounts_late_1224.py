# SPDX-License-Identifier: Apache-2.0
"""v100-1224 (FORMHP-L2PF): the amounts of the read-ahead changed while the server runs, on a card that fetches them late.

``formhp_l2pf._set`` hands the switches' values over through pinned memory and does not wait. With one line of it a second change could write over the first before the card had come to its copy (the kind
of fault start 16a ended on, there with the lengths of a reservation). The card here is a queue (qwen's stand-in, test_formhp_lens_of_their_own_1224): copies are taken down in order, read their source when
the card comes to them, and an event has passed when everything before it has run."""
from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt import formhp_l2pf as P

MIB = 1 << 20


class Card:
    def __init__(self):
        self.todo, self.done = [], 0

    def later(self, fn):
        self.todo.append(fn)

    def run(self, n=None):
        for _ in range(len(self.todo) if n is None else n):
            self.todo.pop(0)()
            self.done += 1

    def mark(self, _device=None):
        at = self.done + len(self.todo)
        return types.SimpleNamespace(query=lambda: self.done >= at)


class LateWords:
    """The card's words: a copy into them reads its source when the card comes to it."""

    def __init__(self, card, seen):
        self.card, self.seen, self.t, self.device = card, seen, torch.zeros(4, dtype=torch.int64), torch.device("cpu")

    def copy_(self, src, non_blocking=False):
        def go():
            self.t.copy_(src)                                                            # by reference: the pinned line, fetched late
            self.seen.append(tuple(self.t[:3].tolist()))
        self.card.later(go)


@pytest.fixture
def rig(monkeypatch):
    for n in ("FLLIPER_FORMHP_L2PF_MIB", "FLLIPER_FORMHP_L2PF_MID_MIB", "FLLIPER_FORMHP_L2PF_LEAD_US"):
        monkeypatch.delenv(n, raising=False)
    card, seen, st = Card(), [], P._State()
    st.ctl, st.staging = LateWords(card, seen), torch.zeros((P.SENDS, 4), dtype=torch.int64)
    st.prepared, st.l2 = True, 96 * MIB
    monkeypatch.setattr(P, "_mark", card.mark)
    monkeypatch.setattr(P, "_S", st)
    monkeypatch.setattr(P, "_say", lambda st: None)

    def ask(mib, mid=0):
        monkeypatch.setenv("FLLIPER_FORMHP_L2PF_MIB", str(mib))
        monkeypatch.setenv("FLLIPER_FORMHP_L2PF_MID_MIB", str(mid))
        P.note_round([3.0])
        return mib * MIB if mib > 0 else 0

    return types.SimpleNamespace(card=card, seen=seen, st=st, ask=ask)


def test_every_change_arrives_as_it_was_asked_for(rig):
    want = [rig.ask(m) for m in (12, 48, -1)]
    assert not rig.seen, "the card has not come to it"
    rig.card.run()
    assert [s[0] for s in rig.seen] == want == [12 * MIB, 48 * MIB, 0]


def test_a_card_that_is_far_behind_loses_no_change(rig):
    """More changes than lines: the ones that find none wait for a sampled round at which a line is free; what is asked for in the end is what the card has in the end, and no line is written twice."""
    for m in range(1, P.SENDS + 1):
        rig.ask(m)
    before = rig.st.staging.clone()
    rig.ask(60), rig.ask(24, 8)
    assert torch.equal(rig.st.staging, before) and rig.st.limits[0] == P.SENDS * MIB and len(rig.card.todo) == P.SENDS
    rig.card.run(1)
    rig.ask(24, 8)                                                                              # the next sampled round: one line is free again
    rig.card.run()
    assert [s[0] for s in rig.seen] == [m * MIB for m in (*range(1, P.SENDS + 1), 24)] and rig.seen[-1][2] == 8 * MIB and rig.st.limits == rig.seen[-1]


def test_the_stand_in_shows_the_fault_it_is_there_for(rig, monkeypatch):
    """One line for every change, as it was: the first copy delivers the second change."""
    monkeypatch.setattr(P, "_mark", lambda device: None)                                          # "fetched at once", which it was not
    rig.ask(12), rig.ask(48)
    rig.card.run()
    assert [s[0] for s in rig.seen] == [48 * MIB, 48 * MIB]


def test_no_change_no_copy_and_the_same_on_a_card_that_is_quick(rig):
    rig.ask(12)
    rig.card.run()
    for _ in range(3):
        rig.ask(12)
    assert len(rig.seen) == 1 and not rig.card.todo
    for m in range(1, 3 * P.SENDS):
        rig.ask(m)
        rig.card.run()
    assert [s[0] for s in rig.seen[1:]] == [m * MIB for m in range(1, 3 * P.SENDS)]
