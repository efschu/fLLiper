"""formhp-pf2b-mirrorbook-1201 / formhp-pinclean-1201 (459): the dense mirror's page-locked block goes through the host account, a refused
registration is named + cleared, and a block made unpinned is asked again.

The device case (Z1E86 552cdd8c90, 01.12., the first PF2b episode behind an agent load, the host at 3.7 GiB available):
"FORMHP-PF2B-DENSEFREE MIRROR: one page-locked block of 2641 MiB ... registered=False" -- booked nowhere, refused by the driver, the code
left in the last-error slot ("the 5090's stream block is not allocated at the stage's build (AcceleratorError: CUDA error: out of memory"
with 15.7 GiB free on the card), and the block stayed pageable for the boot: reload 256-6334 ms an episode instead of 114 ms.

Every danger direction has a mutant (the invariant is a ``check_*`` function, the mutant must go RED). CPU only. Fremdprojekte: none new --
the own ``utils.cuda_tolerated`` (name + clear) and ``formhp_host_konto`` (room first, then book) are USED, nothing is rebuilt.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import types

import pytest
import torch

from flliper.srt import formhp_pf2b_densefree as DF
from flliper.srt.layers.moe import formhp_formstore as FS
from flliper.srt.utils import cuda_tolerated as CT
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("pf2b_densefree_tests_for_mirrorbook", os.path.join(_HERE, "test_formhp_pf2bdensefree_1110.py"))
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)           # the densefree tests' fake saver (FakeOps / ArenaOps / _card_with_layers): reused, not rebuilt

MiB = 1 << 20
FLOOR = 2048 * MiB


class Konto:
    """The host account's three calls the mirror uses; every call lands in the shared event list."""

    def __init__(self, ev, avail=64 * 1024 * MiB):
        self.ev, self._avail, self.floor_bytes = ev, int(avail), FLOOR

    def avail(self):
        return self._avail

    def book(self, post, nbytes, why="", notify=True):
        self.ev.append(("book", post, int(nbytes)))

    def make_room(self, need, why="", exclude=()):
        self.ev.append(("room", int(need), tuple(exclude)))
        self._avail += int(need)
        return int(need)


class Block:
    """A mirror block whose registration is refused ``refuse`` times, then taken."""

    def __init__(self, nbytes, ev, refuse):
        self.t, self.nbytes, self.ev, self.left = torch.zeros(int(nbytes), dtype=torch.uint8), int(nbytes), ev, int(refuse)
        self.pinned = self._ask()

    def _ask(self):
        self.ev.append(("pin", self.nbytes))
        if self.left > 0:
            self.left -= 1
            return False
        return True

    def repin(self):
        if not self.pinned:
            self.pinned = self._ask()
        return self.pinned


class Ops(T.ArenaOps):
    def __init__(self, card, ev, refuse=0):
        super().__init__(card)
        self.ev, self.refuse = ev, refuse

    def arena(self, nbytes):
        self.ev.append(("arena", int(nbytes)))
        blk = Block(nbytes, self.ev, self.refuse)
        self.blocks.append(blk)
        return blk


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(DF.MIRROR_BOOK_ENV, raising=False)
    monkeypatch.delenv(DF.MIRROR_ARENA_ENV, raising=False)
    DF.MIRROR_STATS.update(booked_mib=0, repin_tried=0, repin_ok=0)
    yield
    DF.MIRROR_STATS.update(booked_mib=0, repin_tried=0, repin_ok=0)


def world(monkeypatch, refuse=0, avail=64 * 1024 * MiB):
    ev = []
    k = Konto(ev, avail)
    monkeypatch.setattr(DF, "_konto", lambda: k)
    c, ts, _o = T._card_with_layers(n_layers=4, mb=6)
    ops = Ops(c, ev, refuse)
    return ev, k, ops, DF.DenseFree(ops), ts


def check_booked_before_made(monkeypatch):
    ev, _k, _ops, df, ts = world(monkeypatch)
    df.release(ts, 1)
    assert ev[:3] == [("book", DF.MIRROR_POST, 24 * MiB), ("arena", 24 * MiB), ("pin", 24 * MiB)], ev
    df.reload(1)
    df.release(ts, 2)
    df.reload(2)
    assert [e for e in ev if e[0] == "book"] == [("book", DF.MIRROR_POST, 24 * MiB)], "the block is kept for the boot: booked ONCE"
    assert DF.MIRROR_STATS["booked_mib"] == 24


def test_459_the_mirrors_block_is_booked_before_it_is_made(monkeypatch):
    check_booked_before_made(monkeypatch)


def test_mutant_459_an_unbooked_block_is_red(monkeypatch):
    monkeypatch.setattr(DF, "_book_mirror", lambda nbytes, why: None)
    with pytest.raises(AssertionError):
        check_booked_before_made(monkeypatch)


def test_459_no_account_changes_nothing(monkeypatch):
    monkeypatch.setattr(DF, "_konto", lambda: None)
    c, ts, _o = T._card_with_layers(n_layers=4, mb=6)
    ops = T.ArenaOps(c)
    df = DF.DenseFree(ops)
    df.release(ts, 1)
    df.reload(1)
    assert len(ops.blocks) == 1 and c.d2h == 4 and DF.MIRROR_STATS["booked_mib"] == 0


def check_repin(monkeypatch, caplog=None):
    """The block is refused when it is made (the host was short), and taken when it is asked again at the NEXT release."""
    ev, k, ops, df, ts = world(monkeypatch, refuse=1)
    df.release(ts, 1)
    assert ops.blocks[0].pinned is False and [e for e in ev if e[0] == "pin"] == [("pin", 24 * MiB)]
    df.reload(1)
    df.release(ts, 2)
    assert ops.blocks[0].pinned is True, "asked again at the release, taken"
    assert [e for e in ev if e[0] == "pin"] == [("pin", 24 * MiB)] * 2 and DF.MIRROR_STATS["repin_ok"] == 1
    df.reload(2)
    df.release(ts, 3)
    assert [e for e in ev if e[0] == "pin"] == [("pin", 24 * MiB)] * 2, "a pinned block is never asked again"
    assert not [e for e in ev if e[0] == "room"], "the host has room: no giver is asked"


def test_459_a_block_made_unpinned_is_asked_again_at_the_next_release(monkeypatch, caplog):
    with caplog.at_level(logging.INFO, logger=DF.__name__):
        check_repin(monkeypatch)
    said = [r.getMessage() for r in caplog.records if "MIRROR REPIN" in r.getMessage()]
    assert len(said) == 1 and "24 MiB is page-locked NOW" in said[0] and "try #1" in said[0], said


def test_mutant_459_a_block_never_asked_again_is_red(monkeypatch):
    monkeypatch.setattr(DF.DenseFree, "_repin_mirror", lambda self: 0)
    with pytest.raises(AssertionError):
        check_repin(monkeypatch)


def test_459_the_account_makes_the_room_before_the_late_pin(monkeypatch):
    # available 2048 + 10 MiB, the block 24 MiB: the pin would take the host 14 MiB below the floor -- the givers hand exactly that back first
    ev, k, ops, df, ts = world(monkeypatch, refuse=1, avail=FLOOR + 10 * MiB)
    df.release(ts, 1)
    df.reload(1)
    df.release(ts, 2)
    i_room = ev.index(("room", 14 * MiB, (DF.MIRROR_POST,)))
    i_pin2 = [i for i, e in enumerate(ev) if e[0] == "pin"][1]
    assert i_room < i_pin2 and ops.blocks[0].pinned is True, ev


def test_459_a_block_that_stays_refused_is_named_and_tried_once_an_episode(monkeypatch, caplog):
    ev, k, ops, df, ts = world(monkeypatch, refuse=99)
    with caplog.at_level(logging.INFO, logger=DF.__name__):
        for ep in (1, 2, 3):
            df.release(ts, ep)
            df.reload(ep)
    assert len([e for e in ev if e[0] == "pin"]) == 3 and ops.blocks[0].pinned is False       # made + one ask at each LATER release
    assert DF.MIRROR_STATS["repin_tried"] == 2 and DF.MIRROR_STATS["repin_ok"] == 0
    assert sum("is still refused" in r.getMessage() for r in caplog.records) == 2


def test_459_switch_off_is_the_way_of_before(monkeypatch):
    monkeypatch.setenv(DF.MIRROR_BOOK_ENV, "0")
    ev, k, ops, df, ts = world(monkeypatch, refuse=1)
    df.release(ts, 1)
    df.reload(1)
    df.release(ts, 2)
    assert [e[0] for e in ev] == ["arena", "pin"] and ops.blocks[0].pinned is False, ev


# ---- PinnedBlock: a refused registration is NAMED and CLEARED, repin() asks again ---------------------------------------------------------------
class Rt:
    def __init__(self, codes):
        self.codes, self.calls, self.unreg = list(codes), [], 0

    def cudaHostRegister(self, ptr, nbytes, flags):
        self.calls.append((int(ptr), int(nbytes), int(flags)))
        return self.codes.pop(0)

    def cudaHostUnregister(self, ptr):
        self.unreg += 1
        return 0


def check_pinned_block(monkeypatch):
    rt = Rt([2, 0])
    told = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "cudart", lambda: rt)
    monkeypatch.setattr(CT, "tolerate", lambda what, rc, **kw: told.append((what, int(rc), kw.get("consequence", ""))) or "x")
    blk = FS.PinnedBlock(2 * MiB)
    assert blk.pinned is False and blk.pin_rc == 2 and blk.t is not None and int(blk.t.numel()) == 2 * MiB
    assert len(told) == 1 and told[0][0] == "cudaHostRegister(2 MiB block)" and told[0][1] == 2 and "repin" in told[0][2], told
    assert blk.repin() is True and blk.pinned is True and blk.pin_rc == 0 and len(rt.calls) == 2 and len(told) == 1
    assert blk.repin() is True and len(rt.calls) == 2, "a pinned block is not registered twice"
    assert rt.calls[0] == rt.calls[1] == (blk.ptr, 2 * MiB, 1)
    blk.release()
    assert rt.unreg == 1 and blk.repin() is False and len(rt.calls) == 2, "a released block is never registered again"


def test_459_a_refused_registration_is_named_cleared_and_can_be_asked_again(monkeypatch):
    check_pinned_block(monkeypatch)


def test_mutant_459_the_refusal_left_in_the_slot_is_red(monkeypatch):
    def old(self):                                    # the registration of before: the code is read, nothing is named or cleared
        rc = torch.cuda.cudart().cudaHostRegister(self.ptr, self.nbytes, 1)
        self.pin_rc = int(rc)
        self.pinned = self.pin_rc == 0
        return self.pinned

    monkeypatch.setattr(FS.PinnedBlock, "_register", old)
    with pytest.raises(AssertionError):
        check_pinned_block(monkeypatch)


def test_459_tolerate_reads_and_resets_every_runtime():
    """The helper this builds on: ``cudaGetLastError`` is read (= reset) in the runtime handed over, and the line names the code."""
    class R:
        n = 0

        def cudaGetLastError(self):
            R.n += 1
            return 2 if R.n == 1 else 0

    said = []
    txt = CT.tolerate("cudaHostRegister(2641 MiB block)", 2, rts=[R()], log=said.append)
    assert R.n == 1 and "CUDA-ERR-TOLERATED cudaHostRegister(2641 MiB block) -> 2" in txt and "last error cleared" in txt and said == [txt]


def test_459_without_cuda_a_block_is_the_same_memory_unpinned():
    blk = FS.PinnedBlock(MiB)
    if not torch.cuda.is_available():
        assert blk.pinned is False and blk.pin_rc == 0 and blk.repin() is False
    blk.release()
