# SPDX-License-Identifier: Apache-2.0
"""A write into host RAM (L2) that fails half way. The copies before the failure are on the write stream, behind a forward at the earliest; the write is undone, its places are given back, and
somebody else reads his page out of the store into one of them. Then the late copy comes. Both ways a finished turn takes: the copier's thread (``_s108_issue``, undone at the
acknowledgement) and the scheduler's own write (``_pdflip_write_or_abort``). The arena, the pool, the tree's bookkeeping, the controller and the copier are the real ones; the card is
a stream that runs its copies when it is let. CPU only."""
from __future__ import annotations

import logging
import os
import sys
import threading
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_k2b_chunk_publish_1102 as base  # noqa: E402
from flliper.srt.mem_cache.unified_radix_cache import _Behind  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

pytestmark = pytest.mark.skipif(base.shutil.which("gcc") is None, reason="needs gcc (real C arena)")

U, B, PAGE, S = base.U, base.B, base.PAGE, base.S
PAGES = base.CHUNK // PAGE                                       # of one turn
SLOTS = PAGES + 8                                                # the arena holds one turn and a little more


class World:
    """One finished turn on the card, an arena with little more than room for it, and a write stream that stands behind a forward until :meth:`go_on`."""

    def __init__(self, tmp_path, monkeypatch):
        self.r = r = base.Rig(tmp_path, monkeypatch, slots=SLOTS)
        self.cc, self.t, self.arena, self.pool = r.cc, r.t, r.arena, r.pool
        self.gate, self.fail = threading.Event(), True
        self.cc.write_stream.enqueue(lambda: self.gate.wait(20))
        self.pool.backup_from_device_all_layer = self.backup
        self.pool.backup_from_device_indices = lambda device_pool, host, dev, pool_transfers=None: self.backup(device_pool, host, dev, "direct")
        self.pool.backup_accepts_device_indices = lambda *a: "a test"
        self.pool.entry_map = {}
        self.t.__dict__.update(_drain_depth_every=0, pp_rank=0, staging_write_ring=None)
        self.unlocked = []
        monkeypatch.setattr(U, "dec_lock_ref", lambda t, n, p: self.unlocked.append(n.id))
        self.node = r.chunk()                                    # its K/V reads 1.0 on the card
        base.time.sleep(0.05)

    def backup(self, device_pool, host, dev, io_backend, pool_transfers=None):
        """Two parts, as K/V and state are; the second cannot be made."""
        host, dev = (torch.as_tensor(x).as_subclass(torch.Tensor).clone() for x in (host, dev))
        half = len(host) // 2 if self.fail else len(host)
        self.cc.write_stream.enqueue(lambda: self.r.host.__setitem__(host[:half], self.r.dev_kv[dev[:half]]))
        if self.fail:
            raise RuntimeError("CUDA error: out of memory")

    def look(self):
        """The scheduler's look at the acknowledgements, once a pass."""
        U.writing_check(self.t)

    def go_on(self):
        self.gate.set()
        through = threading.Event()
        self.cc.write_stream.enqueue(through.set)
        assert through.wait(10)

    def others(self, name, value):
        """The store's reader: as many pages of somebody else as get a place are read into it and complete. -> {place: value}"""
        keys = [f"{name}-{i}" for i in range(SLOTS)]
        got = {}
        for (slot, state, gen) in self.arena.claim_slots(keys, [base.SLOT_BYTES] * SLOTS):
            if state != 0 or slot < 0:
                continue
            self.r.host[S + slot * PAGE: S + (slot + 1) * PAGE] = value
            assert self.arena.complete_slots([slot], [gen], [(0, base.SLOT_BYTES)]) == [1]
            got[slot] = value
        return got

    def wrong(self, pages):
        return sorted(s for s, v in pages.items() if not bool((self.r.host[S + s * PAGE: S + (s + 1) * PAGE] == v).all()))

    def under_its_key(self):
        """How many pages of the turn a reader would take for complete."""
        return sum(1 for _slot, state in self.arena.find_slots(self.pool._stems(self.node.hash_value)) if state == 2)


def by_the_copier(w):
    st = U._k2b_publish_chunk(w.t, w.r.req)
    assert st["issued"] == 1 and w.r.copier().join(10)
    w.look()                                                     # the acknowledgement: the copier could not do it


def by_the_scheduler(w):
    w.t._pdflip_direct_mamba_rows = {}
    pre = w.pool.alloc_write(w.node.hash_value)
    assert pre is not None
    with pytest.raises(RuntimeError, match="out of memory"):
        U._pdflip_write_or_abort(w.t, w.node, torch.as_tensor(w.node.component_data[B].value).as_subclass(torch.Tensor), [], pre, None)


@pytest.fixture
def world(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    yield w
    w.gate.set()
    w.r.close()


@pytest.mark.parametrize("way", (by_the_copier, by_the_scheduler))
def test_a_late_copy_never_lies_under_another_pages_key(world, way, caplog):
    w = world
    way(w)
    assert w.under_its_key() == 0
    first = w.others("first", 7.0)                               # what is free now
    assert len(first) >= 8 and w.wrong(first) == []
    if way is by_the_copier:
        assert w.unlocked == []                                  # its rows on the card are still read
    w.look()
    assert w.under_its_key() == 0 and w.wrong(first) == []
    w.go_on()                                                    # the late copies
    assert w.wrong(first) == []
    with caplog.at_level(logging.WARNING):
        w.look()
    assert len(first) + len(w.others("second", 9.0)) == SLOTS   # no place is lost
    assert w.wrong(first) == [] and w.under_its_key() == 0
    assert f"{PAGES} place(s) of host RAM" in caplog.text and "are free again" in caplog.text
    if way is by_the_copier:
        assert w.unlocked == [w.node.id]


@pytest.mark.parametrize("way", (by_the_copier, by_the_scheduler))
def test_the_next_try_of_the_same_turn_is_whole(world, way):
    """The turn is written again behind the failure (the sweep does so): under its key lie its own bytes, all of them."""
    w = world
    way(w)
    w.go_on()
    w.look()
    w.fail = False
    pre = w.pool.alloc_write(w.node.hash_value)
    assert pre is not None
    w.backup(None, pre, w.node.component_data[B].value, "direct")
    w.go_on()
    assert w.pool.complete_write(pre) == PAGES == w.under_its_key()
    assert bool((w.r.host[pre] == 1.0).all())


@pytest.mark.parametrize("way", (by_the_copier, by_the_scheduler))
def test_places_nobody_can_tell_of_stay_out_of_use(world, way, caplog, monkeypatch):
    """The card does not say when its copies are through: nobody gets the places, and there is a line with their number and size."""
    w = world

    def silent(cc):
        raise RuntimeError("CUDA error: device lost")

    monkeypatch.setattr(type(w.cc), "write_mark", silent, raising=False)
    with caplog.at_level(logging.ERROR):
        way(w)
        w.look()
    first = w.others("first", 7.0)
    w.go_on()
    w.look()
    assert w.wrong(first) == [] and len(first) == SLOTS - PAGES and w.others("second", 9.0) == {} and w.under_its_key() == 0
    assert sum("stay out of use" in r.getMessage() for r in caplog.records) == 1
    assert f"{PAGES} place(s) of host RAM, {PAGES * base.SLOT_BYTES / 2**20:.1f} MiB" in caplog.text


def test_a_claim_that_cannot_be_given_back_does_not_keep_the_others(world, caplog):
    """Of three failed writes the first is not through yet, and the pool raises when the second one's places go back. RED before: the exception took the list with it, and the places of the others were gone for good."""
    w, given, through = world, [], []

    def behind(done, *steps, locked=None):
        b = _Behind(SimpleNamespace(query=done))
        for step in steps:
            b.add(3, base.SLOT_BYTES, step)
        b.locked = locked
        return b

    def refuse():
        raise RuntimeError("place 3 is nobody's")

    w.t._behind_writes = [behind(lambda: bool(through), lambda: given.append("first")), behind(lambda: True, refuse, lambda: given.append("second"), locked=(w.node, None)),
                          behind(lambda: True, lambda: given.append("third"))]
    with caplog.at_level(logging.WARNING):
        w.look()
    assert given == ["second", "third"] and w.unlocked == [w.node.id] and len(w.t._behind_writes) == 1
    assert "6 place(s)" in caplog.text and "1 of 3 steps could not give theirs back, those stay out of use (RuntimeError: place 3 is nobody's)" in caplog.text
    through.append(True)
    w.look()
    assert given[2:] == ["first"] and "_behind_writes" not in w.t.__dict__


def test_a_write_that_succeeds_holds_nothing_back(world):
    w = world
    w.fail = False
    st = U._k2b_publish_chunk(w.t, w.r.req)
    assert st["issued"] == 1 and w.r.copier().join(10)           # (its copies are on the stream; without the wait a busy machine lets the stream run dry before they come)
    w.go_on()
    w.t._finish_write_through_ack = lambda ack: w.pool.complete_write(w.node.component_data[B].host_value)
    w.look()
    assert w.under_its_key() == PAGES and "_behind_writes" not in w.t.__dict__ and bool((w.r.host_rows(w.node) == 1.0).all())
