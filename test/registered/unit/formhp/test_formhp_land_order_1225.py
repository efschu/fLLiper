# SPDX-License-Identifier: Apache-2.0
"""The experts a hand-back brings to the 5090 change their place in the map behind the round that is on the card, not in the middle of it.

The scheduler's stream carries the edit; in front of it stands only the running round's read-done event, which a recorded decode round sets before its replay. The edit is three writes. Here the round is
a queue of layers, and the card gets to one of them exactly between the first write and the second."""

import types

import pytest
import torch

import test_formhp_pkgg_1027 as P
from flliper.srt import formhp_kv_elastic as ke
from flliper.srt.speculative import formhp_round_record as RR
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


class Stream:
    def __init__(self, name, log):
        self.name, self.log, self.todo = name, log, []

    def go(self, n=None):
        for _ in range(len(self.todo) if n is None else min(n, len(self.todo))):
            self.todo.pop(0)()

    def query(self):
        return not self.todo

    def wait_stream(self, other):
        self.log.append((self.name, "waits for", other.name))
        other.go()


class Watched(torch.Tensor):
    """The map's tier table: after a write to it the card is one layer further."""

    after = None

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        if Watched.after is not None:
            Watched.after()


@pytest.fixture()
def rig(monkeypatch):
    """A hand-back whose bytes are on the card and whose land is due, and a decode round that is still running."""
    monkeypatch.setattr(ke, "_FillLane", P._HeldLane)
    w = P._real_world(fast=True)
    w.ex.grow(7000)
    w.ex.shrink(1000)
    log = []
    fwd, beside, sched = (Stream(n, log) for n in ("forward", "beside", "sched"))
    w.ex.forward_stream = fwd
    monkeypatch.setattr(RR, "beside_streams", lambda: [beside])
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: sched)
    w.ex._fill_job["lane"].cuda = True                 # (its tensors are the processor's, its order is the card's)
    P._HeldLane.last.done = True
    w.live.tier_of = torch.Tensor._make_subclass(Watched, w.live.tier_of)
    seen = []

    def layer(l):
        tier, slot = torch.Tensor(w.live.tier_of[l].tolist()), w.live.slot_of[l]
        seen.append(int(((tier == P.H) & (slot < 0)).sum()))

    fwd.todo += [lambda l=l: layer(l) for l in range(w.L)]
    Watched.after = lambda: (log.append("edit"), fwd.go(1))
    yield types.SimpleNamespace(w=w, fwd=fwd, log=log, seen=seen)
    Watched.after = None


def test_no_layer_of_the_running_round_meets_an_expert_without_its_slot(rig):
    ch = rig.w.ex.fill_free()
    rig.fwd.go()
    assert ch is not None and ch.promoted == 6 and P._host_count(rig.w) == [6, 6], "the experts are home"
    assert rig.seen == [0] * rig.w.L, f"lookups of {rig.seen} experts a layer were computed by nobody"


def test_the_edit_waits_for_both_streams_of_the_round(rig):
    assert rig.w.ex.fill_free() is not None
    assert rig.log[:3] == [("sched", "waits for", "forward"), ("sched", "waits for", "beside"), "edit"]


@pytest.mark.parametrize("round_on_the_card, in_front, want", [(True, False, "1/1"), (False, False, "0/1"), (True, True, "0/1")])
def test_the_line_says_how_many_lands_a_round_was_in_the_way_of(rig, round_on_the_card, in_front, want):
    """``in_front``: the scheduler's stream itself still waits (a prompt's pass: the barrier stands behind all of it) -- the edit would not have reached the card beside it."""
    if not round_on_the_card:
        rig.fwd.go()
    if in_front:
        torch.cuda.current_stream().todo.append(lambda: None)
    assert f" behind_round={want} " in rig.w.ex.fill_free().note + " "


def test_a_land_that_is_not_due_waits_for_nothing(rig):
    P._HeldLane.last.done = False
    assert rig.w.ex.fill_free() is None and rig.log == []


def test_off_a_card_nothing_waits(rig):
    rig.w.ex._fill_job["lane"].cuda = False
    assert rig.w.ex.fill_free() is not None
    assert not [x for x in rig.log if x != "edit"]
