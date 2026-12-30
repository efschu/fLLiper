# SPDX-License-Identifier: Apache-2.0
"""A slot of the host's form ring knows everybody who has it (``FormStore``: ``_Held``).

One mark a slot was one holder a slot. Two ways that wanted the same expert at once -- the prefill relief and an exchange, the cold experts of a prompt and a fill -- shared it: the second took the first
one's mark away, and whoever was through first freed the slot for both. In a ring that is full the next record then went into bytes a card was still copying: an expert with another one's weights, without a
word. The same with a record that was still being read out of the file: whoever asked for it meanwhile got its bytes half written. And a partner card's ACK of a relieved window says that its copies are
issued; the leases now go back behind the window's last collect, which needs their result.

On the CPU, with a small file, a ring of four slots and events that pass when the test says so."""

from __future__ import annotations

import os
import tempfile
import threading
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

import test_formhp_ring_need_1220 as small
from flliper.srt.layers.moe import formhp_formstore as FS
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


class Copy:
    """The event behind a copy out of a slot."""

    def __init__(self):
        self.passed = False

    def query(self):
        return self.passed

    def synchronize(self):
        self.passed = True


@pytest.fixture
def ring():
    with tempfile.TemporaryDirectory() as tmp:
        path, table, _stride = small._file(tmp)
        st = small._store(path, table)
        assert st.n_slots == 4
        yield st


def _bytes(e):
    return bytes([(e * 7 + i) % 251 for i in range(64)])


def _full_but_for(st, key):
    """Three other records are handed out for good: the only slot anybody can still get is ``key``'s."""
    st.get_many([(0, 9), (0, 10), (0, 11)])
    assert key in st.lru and not st.free_slots


def _free(st):
    """Does a new record get a slot now? (-> it did, and gave it back)"""
    try:
        assert st.get_many([(0, 8)])[0] is not None
    except FS.RingFull:
        return False
    st.release_now(0, 8)
    return True


@pytest.mark.parametrize("second", ["at once", "behind a copy"])
@pytest.mark.parametrize("first", ["at once", "behind a copy"])
def test_a_slot_two_have_is_free_when_both_are_through(ring, first, second):
    k = (0, 0)
    a, b = ring.get_many([k])[0], ring.get_many([k])[0]
    assert a.data_ptr() == b.data_ptr() and ring.handed_out() == 1
    _full_but_for(ring, k)
    copies = []
    for n, how in enumerate((first, second)):
        if how == "at once":
            ring.release_now(*k)
        else:
            copies.append(Copy())
            ring.release_after(*k, copies[-1])
        if n == 0:                                                     # the first one is through: the second still copies
            for c in copies:
                c.passed = True
            assert not _free(ring) and bytes(a[:64].tolist()) == _bytes(0)
    if second == "behind a copy":
        assert not _held(ring, k).query()
        copies[-1].passed = True
    assert _free(ring) and k not in ring.lru


def _held(st, key):
    return st.busy[st.lru[key]]


def test_a_copy_that_is_on_its_way_is_not_forgotten_when_somebody_else_takes_the_slot_and_gives_it_back(ring):
    k, first = (0, 0), Copy()
    ring.get_many([k])
    ring.release_after(*k, first)                                      # the first one's copy runs ...
    ring.get_many([k])
    ring.release_now(*k)                                               # ... the second one looks at the record and gives it back
    _full_but_for(ring, k)
    real, first.synchronize = first.synchronize, lambda: waited.append(1) or real()
    waited = []
    assert _free(ring) and waited == [1]                               # the ring's owner waits for that copy, it does not write into it


@pytest.mark.parametrize("taken", [1, 3])
def test_a_refused_call_gives_back_what_it_took_and_nobody_elses(ring, taken):
    k = (0, 0)
    for _ in range(taken):
        ring.get_many([k])
    _full_but_for(ring, k)
    with pytest.raises(FS.RingFull):
        ring.get_many([k, k, (0, 5)])
    assert _held(ring, k).out == taken and ring.handed_out() == 4
    for _ in range(taken):
        assert not _free(ring)
        ring.release_now(*k)
    assert _free(ring)


def test_a_key_twice_in_one_call_is_given_back_twice(ring):
    a, b = ring.get_many([(0, 3), (0, 3)])
    assert bytes(a[:64].tolist()) == bytes(b[:64].tolist()) == _bytes(3) and _held(ring, (0, 3)).out == 2
    ring.release_now(0, 3)
    assert ring.handed_out() == 1
    ring.release_now(0, 3)
    assert ring.handed_out() == 0 and not ring.busy


def _slow_reads(st, monkeypatch, fail=False):
    go, begun, real = threading.Event(), threading.Event(), st._read_into

    def read(key, slot):
        begun.set()
        assert go.wait(30)
        if fail:
            raise FS.FormStoreError("the disk said no")
        return real(key, slot)

    monkeypatch.setattr(st, "_read_into", read)
    return go, begun


@pytest.mark.parametrize("fail", [False, True], ids=["read", "refused"])
@pytest.mark.parametrize("who", ["another caller", "the background"])
def test_who_asks_for_a_record_that_is_being_read_gets_it_when_it_is_there(ring, monkeypatch, who, fail):
    k, got = (0, 6), {}
    go, begun = _slow_reads(ring, monkeypatch, fail)

    def ask(name):
        got[name] = ring.get_many([k])[0]

    if who == "another caller":
        one = threading.Thread(target=ask, args=("one",))
        one.start()
    else:
        ring.prefetch([k], limit=8)
    assert begun.wait(30)
    assert not ring.in_ring([k]) and ring.ring_has([k]) == [False]     # nobody takes it for a record that is there
    two = threading.Thread(target=ask, args=("two",))
    two.start()
    two.join(0.3)
    assert two.is_alive() and "two" not in got                         # it has no bytes to give yet
    go.set()
    two.join(30)
    if who == "another caller":
        one.join(30)
    if fail:
        assert all(v is None for v in got.values()) and k not in ring.lru and len(ring.free_slots) == 4 and not ring.busy and not ring.inflight
        return
    assert all(bytes(v[:64].tolist()) == _bytes(6) for v in got.values()) and _held(ring, k).out == len(got)
    for _ in got:
        assert ring.handed_out() == 1
        ring.release_now(*k)
    assert ring.handed_out() == 0 and not ring.inflight


@pytest.mark.parametrize("fail", [False, True], ids=["read", "refused"])
def test_who_is_told_of_another_callers_read_finds_the_record_there_or_gone(ring, monkeypatch, fail):
    """The exchange asks once and is then woken by the read's end: what it is told has to be true at that moment, nobody wakes it a second time."""
    k, seen = (0, 6), []
    go, begun = _slow_reads(ring, monkeypatch, fail)
    one = threading.Thread(target=ring.get_many, args=([k],))
    one.start()
    assert begun.wait(30) and ring.ready_or_prefetch([k]) is False
    told = threading.Event()
    assert ring.notify_when_read([k], lambda key: (seen.append((key, ring.in_ring([key]), key in ring.lru)), told.set())) == [k]
    go.set()
    assert told.wait(30)
    one.join(30)
    assert seen == [(k, not fail, not fail)]


def test_a_background_read_keeps_its_slot_when_the_call_that_joined_it_is_refused(ring, monkeypatch):
    k = (0, 6)
    ring.get_many([(0, 9), (0, 10), (0, 11)])
    go, begun = _slow_reads(ring, monkeypatch)
    assert ring.prefetch([k], limit=8) == 1 and begun.wait(30)
    with pytest.raises(FS.RingFull):
        ring.get_many([k, (0, 5)])                                     # the ring has no slot for the second one: the call gives the first one back
    with pytest.raises(FS.RingFull):
        ring.get_many([(0, 5)])                                        # ... and its slot is still being filled
    fut = ring.inflight[k]
    go.set()
    fut.result(30)
    for _ in range(200):
        if k in ring.prefetched:
            break
        threading.Event().wait(0.01)
    assert not ring.busy.get(ring.lru[k]) and _free(ring)


def test_with_one_mark_a_slot_the_second_caller_loses_it(ring, monkeypatch):
    """The way it was: whoever gives back first takes the mark away."""
    monkeypatch.setattr(ring, "_give_back", lambda slot, event=None: ring.busy.pop(slot, None))
    k = (0, 0)
    ring.get_many([k])
    seen = ring.get_many([k])[0]
    _full_but_for(ring, k)
    ring.release_now(*k)
    assert _free(ring) and bytes(seen[:64].tolist()) == _bytes(8)      # another expert's bytes under the second one's hands


@pytest.mark.parametrize("card", [True, False], ids=["on a card", "without"])
def test_the_leases_of_a_relieved_window_go_back_behind_its_last_collect(monkeypatch, card):
    import test_formhp_pf_relief_1121 as w

    tmap = w._tier_map4()
    rl, peers, _table, store = w._step2(tmap)
    for rp in peers.values():
        rp.tick()
    ids, wt = w.kit.make_route(0, 0, 8)
    win = rl.open(2, 0, 3, ids.to(torch.int32), wt, w.PEERS)
    rl.compute(win, w.kit.make_h(0, 0, 8), None)
    for rp in peers.values():
        assert rp.begin(2, 0) is not None                              # both owners have issued their copies, and say so
    behind = []
    monkeypatch.setattr(store, "release_after", lambda l, e, ev: (behind.append(ev), store.release_now(l, e)))
    if card:
        streams = [object()]
        monkeypatch.setattr(torch.cuda, "current_stream", lambda *_a: streams[0])
        monkeypatch.setattr(torch.cuda, "Event", lambda *_a, **_k: SimpleNamespace(on=[], record=lambda st, _s=streams: marks.append(st)))
        marks = []
        monkeypatch.setattr(rl, "cuda", True)
    held = len(rl._leases[(2, 0)])
    rl.close(win)
    monkeypatch.setattr(rl, "cuda", False)
    rl.settle(0.0)
    assert held > 0 and (2, 0) not in rl._leases
    if card:
        assert marks == streams and len(behind) == held and len({id(ev) for ev in behind}) == 1
    else:
        assert not behind
