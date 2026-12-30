# SPDX-License-Identifier: Apache-2.0
"""FORMHP-ARENA: the memory a row is given is zero BEFORE an expert is copied into it, whatever else the card does. CPU only.

The driver stand-in of the lend's tests, with what the card adds: every stream is a line of its own, the null stream's among them, and a line moves when somebody waits for it or when the card has time. The
copy of an expert is over at once (another engine). Real ``KvVmmArena``, real ledger, real claim."""
from __future__ import annotations

import os
import sys
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import flliper.srt.mem_cache.kv_vmm_backing as backing  # noqa: E402
from flliper.srt.layers.moe import formhp_arena_vmm as VM  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from v100lend_fakes import BAD, SUCCESS, FakeDriver, G, _fake_torch  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

SLOT = 1638400                                                                  # one expert's part of a field: smaller than a granule, two of them share one


class Card(FakeDriver):
    def __init__(self):
        super().__init__()
        self.memory, self.lines, self.made, self.waits = {}, {0: []}, [], 0     # {granule: its bytes}, {stream: what waits there}, [(flags, priority)], how often somebody waited

    def _write(self, va, data):
        for at in range(va - va % G, va + data.size, G):
            lo, hi = max(va, at), min(va + data.size, at + G)
            self.memory.setdefault(at, np.full(G, 0xAA, np.uint8))[lo - at:hi - at] = data[lo - va:hi - va]

    def read(self, va, n):
        return np.concatenate([self.memory.get(at, np.full(G, 0xAA, np.uint8))[max(va, at) - at:min(va + n, at + G) - at] for at in range(va - va % G, va + n, G)])

    def copy(self, va, data):
        """The loads' own stream: nothing stands in front of it."""
        self._write(va, data)

    def run(self, *streams):
        for s in streams or list(self.lines):
            for va, v, n in self.lines[s]:
                self._write(va, np.full(n, v, np.uint8))
            self.lines[s].clear()

    def cuMemsetD8(self, va, value, n):  # noqa: N802
        self.lines[0].append((va, value, n))
        return (SUCCESS,)

    def cuStreamCreateWithPriority(self, flags, priority):  # noqa: N802
        self.made.append((flags, priority))
        s = 7000 + len(self.made)
        self.lines[s] = []
        return (SUCCESS, s)

    def cuMemsetD8Async(self, va, value, n, stream):  # noqa: N802
        if self._fails("cuMemsetD8Async"):
            return (BAD,)
        assert any(v <= va and va + n <= v + z for v, (z, _h) in self.maps.items()), "a memset of memory that is not there"
        self.lines[stream].append((va, value, n))
        return (SUCCESS,)

    def cuStreamSynchronize(self, stream):  # noqa: N802
        self.waits += 1
        self.run(stream)
        return (SUCCESS,)


@pytest.fixture
def card(monkeypatch):
    c = Card()
    monkeypatch.setattr(VM, "device_attrs", lambda i: {"vmm": 1, "rdma_vmm": -1})
    with mock.patch.multiple(backing, _driver=lambda: c, torch=_fake_torch()):
        yield c


def rows(card, slots=12, log=lambda s: None):
    vf = VM.VmmFields(torch.device("cuda", 0), {"w13": slots * SLOT, "w2": slots * (SLOT // 2)}, kv=backing, log=log)
    return vf, {"w13": (vf.va("w13"), SLOT, slots), "w2": (vf.va("w2"), SLOT // 2, slots)}


def expert(e, n):
    return np.full(n, 1 + e, np.uint8)


def test_an_expert_is_whole_whatever_the_card_does_beside_his_copy(card):
    """Experts land in rows that get their memory for them, neighbours among them (a granule holds more than one row); the card has time for the rest of its lines only afterwards."""
    vf, at = rows(card)
    for e, slot in ((0, 3), (1, 4), (2, 5), (3, 0)):
        assert VM.claim_slot(vf, at, slot) > 0 or slot in (4, 5)
        for f, (va, n, _cap) in at.items():
            card.copy(va + slot * n, expert(e, n))
    card.run()                                                                  # everything that still waited somewhere has its turn
    for e, slot in ((0, 3), (1, 4), (2, 5), (3, 0)):
        for f, (va, n, _cap) in at.items():
            assert (card.read(va + slot * n, n) == 1 + e).all(), (e, f)


def test_a_row_that_got_its_memory_is_zero_when_the_claim_returns(card):
    vf, at = rows(card)
    VM.claim_slot(vf, at, 2)
    for va, n, _cap in at.values():
        assert (card.read(va + 2 * n, n) == 0).all()
    assert card.made == [(1, -1)]                                               # one stream of the driver's own, non-blocking, in front of the card's other work
    VM.claim_slot(vf, at, 9)
    assert len(card.made) == 1


def test_one_wait_a_claim_and_none_where_no_memory_is_new(card):
    vf, _at = rows(card, slots=40)
    vf.claim("w13", 0, 20 * SLOT)                                               # sixteen granules
    assert card.waits == 1
    vf.claim("w13", 0, SLOT)
    assert card.waits == 1


def test_a_neighbour_is_not_claimed_before_the_granule_they_share_is_zero(card):
    """The wait is part of the claim, under the ledger's lock: whoever claims a row in the same granule beside it gets it only afterwards."""
    vf, at = rows(card)
    held, real = [], card.cuStreamSynchronize

    def wait(stream):
        held.append(vf.ledger._lk._is_owned() and vf.ledger.ref == {})          # nobody counts yet
        return real(stream)

    card.cuStreamSynchronize = wait
    vf.claim("w13", 0, SLOT)
    assert held == [True] and vf.ledger.ref


@pytest.mark.parametrize("call", ["cuMemsetD8Async", "cuStreamSynchronize"])
def test_memory_that_cannot_be_zeroed_is_not_handed_out(card, call):
    vf, at = rows(card)
    if call == "cuMemsetD8Async":
        card.fail_on(call, 2)
    else:
        real, card.cuStreamSynchronize = card.cuStreamSynchronize, lambda s: (BAD,)
    with pytest.raises(VM.ArenaCommitRefused):
        VM.claim_slot(vf, at, 3)
    assert vf.committed_bytes() == 0 and vf.experts_bytes() == 0
    if call != "cuMemsetD8Async":
        card.cuStreamSynchronize = real
    assert VM.claim_slot(vf, at, 3) > 0


def test_the_event_says_what_the_zeroing_cost(card):
    said = []
    vf, at = rows(card, log=said.append)
    VM.claim_slot(vf, at, 3)
    VM.release_slot(vf, at, 3)
    land, gone = [x for x in said if "FORMHP-ARENA-EVENT" in x]
    assert " ev=land " in land and " zero_ms=" in land and " ev=release_many " in gone and "zero_ms" not in gone


def test_nothing_of_the_arena_goes_over_the_null_stream_once_it_stands(card):
    """The replacement page is filled once, at the birth; from then on that stream is not used."""
    vf, at = rows(card)
    born = len(card.lines[0])
    for slot in range(12):
        VM.claim_slot(vf, at, slot)
    VM.release_slots(vf, at, list(range(4, 12)))
    assert born == len(card.lines[0]) == 1


def test_the_calls_are_the_drivers_own():
    """The names used here exist in the bindings (where they are installed)."""
    drv = pytest.importorskip("cuda.bindings.driver")
    for name in ("cuMemsetD8Async", "cuStreamCreateWithPriority", "cuStreamSynchronize"):
        assert hasattr(drv, name), name
