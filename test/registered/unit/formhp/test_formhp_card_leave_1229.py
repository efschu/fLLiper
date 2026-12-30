# SPDX-License-Identifier: Apache-2.0
"""karten-1229: a V100 gives its memory back while the server runs and has it again (formhp_card_leave). CPU: the five ranks of ``test_formhp_card_direct_1228`` after their start, over a driver that keeps its word: a V100's
memory is a file, its BAR1 is that file, an allocation is a part of it at an address in this process, and what nobody holds any more belongs to somebody else at once. The 5090's mappings are the real ones (``barlink_iomap``)."""
import ctypes as C
import itertools
import json
import mmap
import os
import subprocess
import sys
import threading
import time
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pytest
import test_formhp_card_direct_1228 as TD
import test_formhp_swap_tie_1228 as TT
import torch

from flliper.srt import formhp_pf2b_epreg as EPR
from flliper.srt.distributed.device_communicators import barlink_bar1 as bb
from flliper.srt.distributed.device_communicators import barlink_iomap as IO
from flliper.srt.layers.moe import formhp_bufswap_lanes as LN
from flliper.srt.layers.moe import formhp_card_direct as CD
from flliper.srt.layers.moe import formhp_card_leave as CL
from flliper.srt.layers.moe import formhp_card_paths as CP
from flliper.srt.layers.moe import formhp_card_station as ST
from flliper.srt.layers.moe import formhp_swap_engine as se
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

_cards, _any_rate, _engine, board = TD._cards, TD._any_rate, TT._engine, TT.board              # (fixtures; the engine is the real one, on the CPU)
M2, L, BDF, FIELDS = 2 << 20, TD.L, TD.BDF, TD.FIELDS
CARDS = {}
REAL_OPEN = os.open


class Vram:
    """One V100 as its driver has it. An allocation is kept by its owner's handle, by every process that has opened it, and by every file it is shared by."""
    number = itertools.count(1)                                               # (the ranks are threads, and two V100s make their landing areas at once)

    def __init__(self, bdf):
        self.bdf, self.fd, self.end = bdf, os.memfd_create(f"v100-{bdf}"), 0
        self.all, self.keeps, self.others, self.pins, self.room, self.nopin, self.astray = {}, {}, [], {}, 1 << 40, False, 0

    def make(self, n):
        """-> the number of a new allocation"""
        if n > self.room:
            raise bb.Bar1Unavailable("cuMemCreate -> 2 (out of memory)")
        self.room -= n
        a = next(Vram.number)
        off, self.end = self.end, self.end + n                                # never where something lay before: the pins come to lie elsewhere
        os.ftruncate(self.fd, self.end + M2)
        self.keeps[a] = 0
        self.all[a] = (off, n)
        return a

    def lay(self, a, at):
        off, n = self.all[a]
        _map(at, n, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED, self.fd, off)
        self.keeps[a] += 1

    @property
    def live(self):
        """{number: (where, bytes)}. What nobody keeps is somebody else's."""
        for a, (off, n) in list(self.all.items()):
            if not self.keeps[a] and not _open_files(f"shared-{a}-"):
                if self.all.pop(a, None) is None:            # (the card's own thread has just looked, too)
                    continue
                self.room += n
                os.pwrite(self.fd, b"\xee" * n, off)
                self.others.append((off, n))
                self.pins = {h: o for h, o in self.pins.items() if not off <= o < off + n}
        return self.all

    def untouched(self):
        """Nobody has written into what is not this card's any more."""
        return bool(self.live or True) and all(os.pread(self.fd, n, off) == b"\xee" * n for off, n in self.others)


def _map(at, n, prot, flags, fd, off):
    lib = IO._libc()
    got = lib.mmap(at, n, prot, flags | (0x10 if at else 0), fd, off)
    assert got not in (None, IO._MAP_FAILED)
    return got


@pytest.fixture(autouse=True)
def _files():
    """The stand-ins' files go with their world: a process has only so many."""
    before = set(os.listdir("/proc/self/fd"))
    yield
    for f in set(os.listdir("/proc/self/fd")) - before:
        try:
            if any(n in os.readlink(f"/proc/self/fd/{f}") for n in ("memfd:v100-", "memfd:3080-", "memfd:shared-", "memfd:dmabuf-", "memfd:rmclient-")):
                os.close(int(f))
        except OSError:
            pass


def _place(n):
    return -(-_map(None, n + 2 * M2, 0, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, -1, 0) // M2) * M2


class Lib:
    """What a V100's process calls besides: cuMemAlloc and cuIpc, for memory that stays where it is."""

    def __init__(self, bdf, sees):
        self.card, self.sees = CARDS.get(bdf) or CARDS.setdefault(bdf, Vram(bdf)), sees
        self.cuIpcOpenMemHandle_v2 = lambda p, h, flags: self._open(p, h, flags)

    def cuMemAlloc_v2(self, p, n):
        a, p._obj.value = self.card.make(int(n.value)), _place(int(n.value))
        self.card.lay(a, p._obj.value)
        self.card.ipc = {**getattr(self.card, "ipc", {}), int(p._obj.value): (a, set())}
        return 0

    def cuIpcGetMemHandle(self, h, base):
        C.memmove(h, f"{self.card.bdf} {int(base.value)}".encode().ljust(64, b"\0"), 64)
        return 0

    def _open(self, p, h, flags):
        bdf, at = bytes(h.reserved).rstrip(b"\0").decode().split()
        if bdf not in self.sees:
            return 101
        a, there = CARDS[bdf].ipc[int(at)]
        p._obj.value = _place(CARDS[bdf].live[a][1])
        CARDS[bdf].lay(a, p._obj.value)
        there.add(int(p._obj.value))
        return 0

    def cuIpcCloseMemHandle(self, p):
        next(t for c in CARDS.values() for _a, t in getattr(c, "ipc", {}).values() if int(p.value) in t).discard(int(p.value))
        return 0


class Parts:
    """``barlink_bar1._Cuda`` in a V100's process: allocations at addresses of the caller's choice, shared by files. cuMemUnmap under a card that still works there is a fault."""
    busy = False

    def __init__(self, bdf):
        self.card, self.drv, self.here = CARDS[bdf], NS(cuMemAddressFree=lambda *_a: 0), {}

    def vmm_reserve(self, _ordinal, n):
        return _place(n), n

    def vmm_alloc_at(self, _ordinal, n, at, rdma=False):
        assert rdma, "its driver pins no other memory into BAR1"
        a = self.card.make(n)
        self.card.lay(a, at)
        self.here[at] = (self.card, a)
        return at, a, n

    def export_shareable(self, a):
        fd = os.memfd_create(f"shared-{a}-")
        os.write(fd, json.dumps([self.card.bdf, a]).encode())
        return fd

    def vmm_open(self, _ordinal, n, at, fd):
        bdf, a = json.loads(os.pread(fd, 200, 0))
        assert CARDS[bdf].live[a][1] == n
        CARDS[bdf].lay(a, at)
        self.here[at] = (CARDS[bdf], a)
        return 1000 + a

    def vmm_drop(self, at, _handle, n):
        assert not Parts.busy, "a part went while the card still worked in it"
        card, a = self.here.pop(at)
        _map(at, n, 0, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, -1, 0)          # (whoever still uses the address does not come back from there)
        card.keeps[a] -= 1

    def memset_d8(self, at, b, n):
        C.memset(at, b, n)
        Parts.busy = True

    def _d(self, name, *_a):
        assert name == "cuCtxSynchronize"
        Parts.busy = False


class Regs:
    """What the 5090's driver has registered; ``keeps``: addresses it does not let go of; ``shift``: where it shows a new one."""

    def __init__(self):
        self.at, self.keeps, self.shift, self.no = {}, set(), 0, 0

    def register_io(self, at, n):
        if self.no:
            raise bb.Bar1Unavailable("cudaHostRegister -> cudaError 2")
        assert at not in self.at
        self.at[at] = n

    def unregister(self, at):
        if at in self.keeps:
            return False
        self.at.pop(at)
        return True

    def dev_ptr(self, at):
        assert at in self.at
        return at + self.shift


class Drv(EPR.CudaDriver):
    regs = None

    def __init__(self):
        self.bb, self.cuda = bb, Drv.regs


def _five(monkeypatch, astray=None, parts=True):
    _five_cards(monkeypatch, astray, parts)
    out, libs, w = TD._open(monkeypatch)
    w.tls.r = 0
    return out, libs, w


def _five_cards(monkeypatch, astray=None, parts=True):
    """The V100s' driver and the 5090's. -> {}, for whoever makes the arenas himself. ``parts``: their processes may open each other's files"""
    from flliper.srt.distributed.device_communicators import barlink_user_region as ur

    CARDS.clear()
    Parts.busy = False
    made = {}
    monkeypatch.setattr(CD, "_vmm", lambda drv: made.setdefault(drv.bdf(None), Parts(drv.bdf(None))) if parts else None)
    monkeypatch.setattr(ur, "fetch_fd", lambda _pid, fd: os.dup(fd))          # (one process here: test_a_file_of_another_process has the real one)
    if astray is not None:                                                    # that card's pins lead somewhere else
        CARDS[BDF[astray]] = Vram(BDF[astray])
        CARDS[BDF[astray]].astray = M2 // 2
    Drv.regs, blocks = Regs(), []
    monkeypatch.setattr(TD, "_Libcuda", Lib), monkeypatch.setattr(TD, "_Barlink", Drv)
    monkeypatch.setattr(bb, "bar1_window", lambda _b: NS(base=0, end=1 << 40, size=1 << 40))
    monkeypatch.setattr(os, "open", lambda p, *a, **k: os.dup({**CARDS, **Geforce.all}[str(p).split("/")[-2]].fd) if str(p).endswith("resource1_wc") else REAL_OPEN(p, *a, **k))

    def pin(_fd, p, _n, bdf, ioctl=None):
        c = CARDS[bdf]
        if c.nopin:
            raise EPR.PinError("NV_ESC_NVV_BAR1_PIN status 81")
        mine = [(at, a) for at, (its, a) in made[bdf].here.items() if its is c] if parts else [(at, a) for at, (a, _t) in c.ipc.items()]
        off = next(c.live[a][0] + p - at for at, a in mine if at <= p < at + c.live[a][1])
        c.pins[p] = off
        return {"handle": p, "bar1_offset": off + c.astray}

    monkeypatch.setattr(EPR, "bar1_pin", pin)
    monkeypatch.setattr(EPR, "bar1_unpin", lambda _fd, h, ioctl=None: next(c for c in CARDS.values() if h in c.pins).pins.pop(h) and None)
    was = CD.Block
    monkeypatch.setattr(CD, "Block", lambda *a, **k: blocks.append(was(*a, **k)) or blocks[-1])
    monkeypatch.setattr(CD, "block_of", lambda arenas: next(b for b in blocks if [int(a.handle[0]) for a in arenas] == [b.base + at for at in b.at]))
    monkeypatch.setenv(CD.ENV_ARENA, "1")
    return {}


@pytest.fixture
def five(monkeypatch, _any_rate):
    """The ranks' card paths after the start, the V100s' arenas open to the 5090 as with GGUF experts; the V100s' experts; the ranks."""
    got = _five(monkeypatch)
    assert {(-1, 2), (-1, 3), (2, 3), (3, 2)} <= set(got[0][0].gbps)
    return got


def _all(five, fn):
    out, _libs, w = five
    got = []
    for r, p in enumerate(out):
        w.tls.r = r
        got.append(fn(p))
    w.tls.r = 0
    return got


def _on(five, r, fn, *a):
    five[2].tls.r = r
    try:
        return fn(five[0][r], *a)
    finally:
        five[2].tls.r = 0


def _expert(seed):
    g = torch.Generator().manual_seed(seed)
    return {f: torch.randint(-9999, 9999, s, generator=g, dtype=torch.int32).to(torch.int16) for f, s in FIELDS.items()}


def _goes(five, seat=2):
    """Everybody lets go, the card gives its memory back. -> what :func:`give_back` said"""
    said = dict(zip([CL.HOST, 0, 1, 2, 3], _all(five, lambda p: CL.unbind(p, seat))))
    assert set(map(tuple, said.values())) == {()}
    return _on(five, seat + 1, CL.give_back, {s: said[s] for s in CL.readers(five[0][0], seat)})


def _comes(five, seat=2):
    offer = _on(five, seat + 1, CL.take_again)
    said = _all(five, lambda p: CL.rebind(p, seat, offer))
    assert said == [""] * 5, said
    _on(five, seat + 1, CL.settled)
    _all(five, lambda p: CL.joined(p, seat))
    return offer


def _ways(p):
    return {(a, b): p.way(a, b) for a in range(-1, 4) for b in range(-1, 4) if a != b}


def test_a_v100_goes_and_comes_back_and_every_way_carries_the_right_bytes(five):
    out, libs, w = five
    card, ways, fields = CARDS[BDF[3]], _ways(out[0]), [t for l in range(L) for t in libs[3][l].views.values()]
    at, seen, pins = [int(t.data_ptr()) for t in fields], out[0].regions[2].spans(), dict(card.pins)
    assert CL.why_not(out[0], 2) == "" and CL.readers(out[0], 2) == {-1, 3} and "memory of their own" in CL.why_not(out[0], 0)      # (the stand-in's 3080s)
    areas = lambda: [{s: int(at) for s, at in p.station.base.items()} for p in out]                                      # noqa: E731
    regs, where = len(Drv.regs.at), areas()
    got = _goes(five)
    assert got["bytes"] == L * M2 + out[3].station.block.total and not card.live and not card.pins, "its arena and its landing area"
    assert len(Drv.regs.at) == regs - L - 1 and all(n for n in Drv.regs.at.values()), "the 5090 holds nothing of it any more"
    for p in out:
        assert all(p.way(a, b) is None if 2 in (a, b) else p.way(a, b) == ways[(a, b)] for a, b in ways) and not p.ok(-1, 2) and not p.takes(2, 0) and not p.station.ok(-1, 2)
        assert "is out" in p.reason(2, 0)
    for r, l in ((0, 1), (4, 0), (0, out[0].station.geo.at(1, 1))):          # nobody gets an address of it, not even an old one
        with pytest.raises(RuntimeError, match="does not see the memory of rank 3 now"):
            out[r]._far(2, l, "w13", 0)
    rows = _expert(1)
    _on(five, 4, lambda p: p.pull(0, 0, 1, rows))                             # the others go on: a V100 reads a 3080
    assert torch.equal(rows["w13"], libs[1][0].views["w13"][1])
    offer = _comes(five)
    assert [int(t.data_ptr()) for t in fields] == at and out[0].regions[2].spans() == seen, "every address is the one it was"
    assert areas() == where and 2 in where[3], "so is that of a landing area, and the card that was out finds its own: what is brought there it takes into its rows itself"
    b = out[3].block
    assert not set(card.pins.values()) & set(pins.values()) and offer["arena"]["pins"] == [card.pins[b.base + a] for a in b.at], "it lies elsewhere in BAR1"
    assert not any(bool(t.any()) for t in fields), "it comes back empty"
    assert _ways(out[0]) == ways and all(p.away == set() for p in out)
    for r in (3, 4):                                                          # the places of the check are clean
        for l in range(L):
            a = libs[r][l]._formhp_direct_arena
            assert not a.buf[a.layout.check_off: a.layout.check_off + 5 * (64 << 10)].any()
    # an expert goes into it from the 5090 and lies in the very fields it had; the 5090 and the other V100 read him there
    him = _expert(7)
    out[0].push(2, 1, 4, him)
    assert all(torch.equal(libs[3][1].views[f][4], him[f]) for f in FIELDS)
    for r in (0, 4):
        back = {f: torch.zeros_like(t) for f, t in him.items()}
        _on(five, r, lambda p: p.pull(2, 1, 4, back))
        assert all(torch.equal(back[f], him[f]) for f in FIELDS)
    assert card.untouched(), "nobody wrote into what was somebody else's meanwhile"


@pytest.mark.parametrize("as_it_was", (False, True))
def test_a_v100_that_was_out_finds_its_own_landing_area(five, monkeypatch, as_it_was):
    """What the other cards lay there it takes into its rows itself. ``as_it_was``: asked to let go like every reader it lost the address, and nothing brought it back: every expert laid there was refused by its own card."""
    if as_it_was:
        real = CL.take_again
        monkeypatch.setattr(CL, "take_again", lambda p: (real(p), p.station.base.__setitem__(p.seat, CD._Away(p.here.rank)))[0])
    _goes(five), _comes(five)
    him, back = _expert(7), {f: torch.zeros_like(t) for f, t in _expert(7).items()}
    _on(five, 0, lambda p: p.station.put(2, 1, 0, him))
    take = lambda: _on(five, 3, lambda p: p.station.get(2, 1, 0, back))                                                 # noqa: E731
    if as_it_was:
        with pytest.raises(RuntimeError, match="does not see the memory of rank 3 now"):
            take()
        return
    take()
    assert all(torch.equal(back[f], him[f]) for f in FIELDS)


def test_both_go_one_after_the_other_and_a_card_that_is_out_lets_go_too(five):
    out = five[0]
    _goes(five, 2)
    assert CL.readers(out[0], 3) == {-1, 2}, "seat 2 is out, and its process still has the arena of seat 3 open"
    with pytest.raises(CL.StillSeen, match="seat 2: it has not said"):
        _on(five, 4, CL.give_back, {-1: []})
    _goes(five, 3)
    assert not CARDS[BDF[3]].live and not CARDS[BDF[4]].live and out[0].way(0, 1) is not None
    _comes(five, 3), _comes(five, 2)
    assert all(p.away == set() for p in out) and CARDS[BDF[3]].untouched() and CARDS[BDF[4]].untouched()


@pytest.mark.parametrize("said, who", [({}, "the 5090: it has not said"), ({-1: []}, "seat 3: it has not said"), ({-1: ["its arena, piece 1: .."], 3: []}, "the 5090: its arena, piece 1")])
def test_one_word_missing_and_the_memory_stays(five, said, who):
    live = dict(CARDS[BDF[3]].live)
    _all(five, lambda p: CL.unbind(p, 2))
    with pytest.raises(CL.StillSeen, match=who):
        _on(five, 3, CL.give_back, said)
    assert CARDS[BDF[3]].live == live and len(CARDS[BDF[3]].pins) == L + 1


def test_the_landing_area_belongs_to_what_a_reader_has(five):
    """MUTANT (the arena alone): the 5090 says that it has let go and writes into the places of a card that is gone."""
    out, _libs, _w = five
    area = int(out[0].station.base[2])
    Drv.regs.keeps.add(area)
    left = CL.unbind(out[0], 2)
    assert len(left) == 1 and "its landing area, piece 0: the driver keeps the registration" in left[0] and Drv.regs.at.keys() & {area}
    _on(five, 4, CL.unbind, 2)
    with pytest.raises(CL.StillSeen, match="the 5090: its landing area"):
        _on(five, 3, CL.give_back, {-1: left, 3: []})
    Drv.regs.keeps.clear()                                                    # asked again, it tries what is left
    assert CL.unbind(out[0], 2) == [] and area not in Drv.regs.at
    assert _on(five, 3, CL.give_back, {-1: [], 3: []})["bytes"]


def test_the_other_v100_lets_go_or_the_memory_does_not_become_free(five):
    """The driver keeps shared memory until the last process has let go of it. MUTANT (nobody closes it there): the card has given back all it had, and 14 GiB of it are not free."""
    card, arena, area = CARDS[BDF[3]], five[0][3].block, five[0][3].station.block
    n = len(card.live)
    assert CL.unbind(five[0][0], 2) == [] and arena.give_back() == L * M2     # (formhp_card_leave.give_back asks for the other one's word first)
    assert len(card.live) == n
    assert _on(five, 4, CL.unbind, 2) == [] and len(card.live) == n - L and not arena.handles and len(area.handles) == 1


def test_a_card_that_gave_back_a_part_of_it_gives_back_the_rest(five, monkeypatch):
    """MUTANT (it is out, there is nothing to do): 0 bytes and no error, and two layers are the server's for good."""
    card, arena, bad, was = CARDS[BDF[3]], five[0][3].block, [1], Parts.vmm_drop
    _all(five, lambda p: CL.unbind(p, 2))

    def drop(self, at, handle, n):
        if bad and at == arena.base + arena.at[1]:
            raise bb.Bar1Unavailable("cuMemUnmap -> 999 (unknown error)")
        was(self, at, handle, n)

    monkeypatch.setattr(Parts, "vmm_drop", drop)
    with pytest.raises(bb.Bar1Unavailable, match="999"):
        _on(five, 3, CL.give_back, {-1: [], 3: []})
    assert len(arena.handles) == 2 and card.live
    bad.clear()
    assert _on(five, 3, CL.give_back, {-1: [], 3: []})["bytes"] and not card.live and not arena.handles
    _comes(five)


@pytest.mark.parametrize("no, parts", [(1, False), (9, True)])
def test_who_gets_no_files_of_other_processes_does_not_lay_its_memory_in_parts(monkeypatch, _any_rate, no, parts):
    """EPERM: this process may not (no CAP_SYS_PTRACE). EBADF: it may, and the one above it has no file 0. MUTANT (it asks itself): that is always allowed, and the two V100s lose their way to each other."""
    from flliper.srt.distributed.device_communicators import barlink_user_region as ur

    _five_cards(monkeypatch)
    was = ur.fetch_fd
    monkeypatch.setattr(ur, "fetch_fd", lambda pid, fd: (_ for _ in ()).throw(OSError(no, os.strerror(no))) if pid == os.getppid() else was(pid, fd))
    CARDS[BDF[3]] = Vram(BDF[3])
    b = CD.Block([M2, M2], TD.CPU, driver=TD._Pin(BDF[3], ()), view=TD._at)
    assert (b.vmm is not None, len(b.handles), bool(b.stays)) == (parts, 2 * parts, not parts) and len(CARDS[BDF[3]].live) == (2 if parts else 1)


def test_a_block_from_one_cumemalloc_stays_and_says_so(monkeypatch, _any_rate):
    """Where the processes get no files of each other's (or the driver makes no such memory) a start is what it was, the V100s see each other through cuIpc, and the card does not leave: cuMemAlloc never gives an address twice."""
    out, libs, w = got = _five(monkeypatch, parts=False)
    p = out[0]
    assert {(-1, 2), (2, 3), (3, 2)} <= set(p.gbps) and isinstance(out[4].regions[2].way, CD._Opened) and "would not come back to its addresses" in CL.why_not(p, 2)
    rows = {f: torch.zeros(s, dtype=torch.int16) for f, s in FIELDS.items()}
    _on(got, 4, lambda q: q.pull(2, 1, 2, rows))
    assert all(torch.equal(rows[f], libs[3][1].views[f][2]) for f in FIELDS)
    a, there = next(iter(CARDS[BDF[3]].ipc.values()))
    assert len(there) == 1 and _on(got, 4, CL.unbind, 2) == [] and not there
    with pytest.raises(RuntimeError, match="would not come back to them"):
        _on(got, 3, CL.give_back, {-1: CL.unbind(p, 2), 3: []})
    assert a in CARDS[BDF[3]].live


def test_a_way_that_did_not_stand_at_the_start_holds_nobodys_memory(monkeypatch, _any_rate, request):
    """What the 5090 writes into seat 3 does not arrive: that pair goes by the RAM, and its mapping is gone, too. MUTANT (it is forgotten): the 5090 is no reader of that card, and still has it mapped when its memory goes."""
    out, _libs, _w = _five(monkeypatch, astray=4)
    assert out[0].way(-1, 3) is None and "did not arrive" in out[0].why[(-1, 3)] and CL.readers(out[0], 3) == {2} and CL.readers(out[0], 2) == {-1, 3} and len(Drv.regs.at) == L + 1


def test_a_way_that_did_not_stand_and_does_not_close_has_to_be_asked_for(monkeypatch, _any_rate):
    """MUTANT (a warning in the log, and forgotten): the other V100 has the arena open, is no reader of it, and nobody asks before the memory goes."""
    stuck, real = _no_drop(monkeypatch), CD._Shared.coming
    monkeypatch.setattr(CD._Shared, "coming", lambda self, o: _astray(real(self, o)))
    got = _five(monkeypatch)
    out = got[0]
    assert (2, 3) not in out[0].gbps and (3, 2) not in out[0].gbps and CL.readers(out[0], 2) == {-1, 3} and CL.readers(out[0], 3) == {-1, 2}
    left = _on(got, 4, CL.unbind, 2)
    assert len(left) == L and all("its arena" in x and "cuMemUnmap -> 1" in x for x in left)
    stuck.clear()
    assert _on(got, 4, CL.unbind, 2) == [] and CL.unbind(out[0], 2) == [] and _on(got, 3, CL.give_back, {-1: [], 3: []})["bytes"]


def _no_drop(monkeypatch):
    """The driver does not take back what a process has opened of another one's, until the list is empty."""
    stuck, was = [1], Parts.vmm_drop

    def drop(self, at, handle, n):
        if stuck and handle >= 1000:
            raise bb.Bar1Unavailable("cuMemUnmap -> 1 (invalid argument)")
        was(self, at, handle, n)

    monkeypatch.setattr(Parts, "vmm_drop", drop)
    return stuck


def _astray(steps):
    """What an opening returns, half a layer further on: the pattern lands there, and the owner does not find it."""
    at = yield from steps
    return [a + M2 // 2 for a in at]


def test_one_that_closes_nothing_is_told_and_the_card_keeps_its_memory(five, monkeypatch):
    _no_drop(monkeypatch)
    left = _on(five, 4, CL.unbind, 2)
    assert len(left) == L and all("its arena" in x and "cuMemUnmap -> 1" in x for x in left)
    with pytest.raises(CL.StillSeen, match="seat 3: its arena"):
        _on(five, 3, CL.give_back, {-1: CL.unbind(five[0][0], 2), 3: left})


def test_a_change_that_is_given_up_leaves_the_experts_where_they_are(five):
    """The 5090 has let go, the other V100 cannot: the card never gave anything back, and the 5090 sees it again."""
    out, libs, _w = five
    card, live = CARDS[BDF[3]], dict(CARDS[BDF[3]].live)
    want = [{f: t.clone() for f, t in libs[3][l].views.items()} for l in range(L)]
    assert CL.unbind(out[0], 2) == [] and not out[0].regions[2].spans()
    _comes(five)
    assert card.live == live and all(torch.equal(libs[3][l].views[f], want[l][f]) for l in range(L) for f in FIELDS)
    rows = {f: torch.zeros(s, dtype=torch.int16) for f, s in FIELDS.items()}
    out[0].pull(2, 2, 3, rows)
    assert all(torch.equal(rows[f], want[2][f][3]) for f in FIELDS)


@pytest.mark.parametrize("what, now, says", [("room", 2 * M2, "out of memory"), ("nopin", True, "BAR1 took 0 of")])
def test_a_card_that_does_not_get_its_memory_stays_out(five, what, now, says):
    out = five[0]
    card = CARDS[BDF[3]]
    _goes(five)
    was = card.live and None or getattr(card, what)                           # (what was let go of last is counted in)
    setattr(card, what, now)
    for _ in range(2):
        with pytest.raises(RuntimeError, match=says):
            _on(five, 3, CL.take_again)
        assert not card.live and not card.pins and out[3].block.out and out[3].station.block.out and out[0].way(-1, 2) is None
    setattr(card, what, was)                                                  # the other program is gone: now
    _comes(five)
    assert card.untouched()


def test_it_goes_in_steps_too_and_the_offer_travels_as_text(five):
    """MUTANT (the first step leaves the addresses): somebody orders a copy between two steps, and its last layers are gone when it runs."""
    out = five[0]
    p, steps, seen = out[0], CL.unbinding(out[0], 2), []
    for k in steps:
        seen.append((k, len(Drv.regs.at), p.regions[2].spans(), p.way(-1, 2)))
    assert [s[0] for s in seen] == [*range(L)][::-1] + [0] and [s[1] for s in seen] == [2 * L + 1 - i for i in range(L)] + [L + 1] and not any(s[2] or s[3] for s in seen)
    _on(five, 4, CL.unbind, 2)
    assert _on(five, 3, CL.give_back, json.loads(json.dumps({-1: CL.unbind(p, 2), 3: []})))["bytes"]
    offer = _on(five, 3, CL.take_again)
    assert json.loads(json.dumps(offer)) == offer
    steps = CL.rebinding(p, 2, json.loads(json.dumps(offer)))
    assert len([*steps]) == L + 1 and len(p.regions[2].spans()) == L and p.way(-1, 2) is None


def test_nobody_waits_for_a_card_that_waits_for_him(five, monkeypatch):
    """The driver's calls here return when the card is empty (formhp_blocking_sync). A kernel that waits for a word of this very process: they never do."""
    from flliper.srt import formhp_blocking_sync as BS

    out, n = five[0], len(Drv.regs.at)
    monkeypatch.setattr(BS, "nothing_owed", lambda *_a: False)
    assert "waits for a word of this process" in CL.unbind(out[0], 2)[0] and len(Drv.regs.at) == n and out[0].way(-1, 2) is None
    with pytest.raises(RuntimeError, match="waits for a word of this process"):
        _on(five, 3, CL.give_back, {-1: [], 3: []})
    assert CARDS[BDF[3]].live


def test_what_the_5090_sees_elsewhere_than_before_it_does_not_take(five):
    """Whoever has kept the address (the engine's plans, the pipeline's tables) would read somewhere else."""
    out = five[0]
    _goes(five)
    offer = _on(five, 3, CL.take_again)
    Drv.regs.shift = 4096
    n = len(Drv.regs.at)
    why = CL.rebind(out[0], 2, offer)
    assert "sees the slice at" in why and "before" in why and len(Drv.regs.at) == n and not out[0].regions[2].spans() and out[0].way(-1, 2) is None
    Drv.regs.shift, Drv.regs.no = 0, 1
    assert "cudaHostRegister" in CL.rebind(out[0], 2, offer) and len(Drv.regs.at) == n
    Drv.regs.no = 0
    assert CL.rebind(out[0], 2, offer) == "" and len(Drv.regs.at) == n + L + 1


@pytest.mark.parametrize("fails", ["the address is not told", "the address is another one"])
def test_a_registration_nobody_could_take_back_is_known(five, monkeypatch, fails):
    """MUTANT (what did not come is taken for gone): the 5090 says it sees nothing, and a layer is registered still; the next one is mapped right over it."""
    out = five[0]
    p = out[0]
    _goes(five)
    offer = _on(five, 3, CL.take_again)
    if fails.endswith("told"):
        monkeypatch.setattr(Regs, "dev_ptr", lambda self, at: (_ for _ in ()).throw(bb.Bar1Unavailable("cudaHostGetDevicePointer -> cudaError 1")))
    else:
        Drv.regs.shift = 4096
    keep = p.regions[2].way.maps[0].reg_address
    Drv.regs.keeps.add(keep)
    assert "the driver keeps the registration" in CL.rebind(p, 2, offer) and keep in Drv.regs.at and p.regions[2].pieces() == 1
    left = CL.unbind(p, 2)
    assert len(left) == 1 and "piece 0: the driver keeps the registration" in left[0]
    Drv.regs.keeps.clear()
    assert CL.unbind(p, 2) == [] and keep not in Drv.regs.at and p.regions[2].pieces() == 0


@pytest.mark.parametrize("gives_up", [False, True])
def test_a_slice_that_is_unregistered_and_would_not_go_goes_the_next_time(five, monkeypatch, gives_up):
    """MUTANT (asked again it is unregistered again): the driver knows nothing of it, the answer is "keeps the registration" for ever, and the card never leaves."""
    out, was = five[0], IO.GuardedIoMap._put
    p, bad = out[0], [1]
    monkeypatch.setattr(IO.GuardedIoMap, "_put", lambda self, *a: (_ for _ in ()).throw(OSError(12, "no memory")) if bad and bad.pop() else was(self, *a))
    left = CL.unbind(p, 2)
    assert len(left) == 1 and "still mapped" in left[0] and p.regions[2].pieces() == 1
    monkeypatch.setattr(Regs, "unregister", lambda self, at: at in self.at and bool(self.at.pop(at)))
    if gives_up:                                                              # .. or it is wanted again: registered anew, for the slice alone is nobody's way
        _comes(five)
        assert len(p.regions[2].spans()) == L and all(a in Drv.regs.at for a, _b in p.regions[2].spans())
    assert CL.unbind(p, 2) == [] and p.regions[2].pieces() == 0


def test_a_way_that_carries_other_bytes_is_no_way(five):
    out = five[0]
    _goes(five)
    offer = _on(five, 3, CL.take_again)
    old = dict(offer, arena=dict(offer["arena"], turn=offer["arena"]["turn"] + 1))
    assert "reads other bytes than its owner has laid there" in CL.rebind(out[0], 2, old) and not out[0].regions[2].spans()
    was = out[0].here.cuda.memcpy_async
    lost = out[0].regions[2]
    out[0].here.cuda = NS(memcpy_async=lambda d, s, n, st: None if any(a <= int(d) < b for a, b in lost.spans()) else was(d, s, n, st))
    assert "what this card writes there does not come back" in CL.rebind(out[0], 2, offer)


# ------------------------------------------------------------------------------------------------ copies that begin later
def _trip(p, board, seat, src, dst, send=True):
    """An expert on his way from the landing area of ``seat`` to the 5090, ordered as the exchange orders him, on the real engine: it begins when the V100 has answered."""
    lanes = NS(cross_async=lambda _s, _i, _b, down, **tie: TT._job(src, dst, **tie), cross_note=lambda *_a: 0)
    job = ST.Job(lanes, {}, board, seat, False)
    bx = NS(board=board, _area_job=lambda *_a: job, _long_at_home=lambda *_a: False)
    trip = p.station.pool.hold(seat, lambda k: ST.Trip(bx, None, p.station.geo, seat, k, False, 0, 7, 1, 3, 0))
    assert not send or job.send()
    return job, trip


def test_a_copy_that_waits_for_the_card_is_called_back_and_never_begins(five):
    """MUTANT (only what runs is waited for): the card is gone, its line is answered at last, and the engine's thread copies out of memory that is somebody else's, up to ten minutes later. The same copy from the other V100,
    which nobody has called back, does begin with that answer."""
    p = five[0][0]
    board = LN.LaneBoard(np.zeros(LN.bytes_needed(5, 4) // 8, np.int64), 5, 4, create=True, own=True)
    src, dst, other = TD._at(p.station.regions[3].spans()[0][0], 4096), torch.zeros(4096, dtype=torch.uint8), torch.zeros(4096, dtype=torch.uint8)
    src.fill_(5)
    job, trip = _trip(p, board, 2, src, dst)
    _job, stays = _trip(p, board, 3, TD._at(p.station.regions[4].spans()[0][0], 4096).fill_(6), other)
    assert any("name its memory" in w for w in CL.names(p, 2)) and any("1 of 4 places" in w for w in CL.names(p, 2)) and len(CL.names(p, 3)) == 2
    left = CL.unbind(p, 2)
    assert left and "1 of 4 places" in left[0] and job.over and job.back and p.regions[2].spans(), "nothing is taken down while the V100 has a command of his"
    board.answer(2, trip.seq, LN.DONE), board.answer(3, stays.seq, LN.DONE)    # too late for him
    assert TT._until(lambda: bool((other == 6).all())), "nobody but the engine's own thread has begun it"
    time.sleep(0.02)
    assert not dst.any() and CL.names(p, 2) == [] and CL.unbind(p, 2) == [] and not p.regions[2].spans() and not trip.bad, "called back is no fault of that way"


def test_nobody_waits_for_a_copy_with_the_lock_the_other_cards_places_need(five, monkeypatch):
    """A copy into the area has begun and stands behind a round that waits for a word of the scheduler's thread; that one asks for a place of the OTHER V100 before it says it. MUTANT (the change waits for the copy, with the
    lock): neither goes on."""
    p = five[0][0]
    board = LN.LaneBoard(np.zeros(LN.bytes_needed(5, 4) // 8, np.int64), 5, 4, create=True, own=True)
    word = threading.Event()
    monkeypatch.setattr(se, "async_call_back", lambda _h: False)              # (it has begun)
    monkeypatch.setattr(se, "async_done", lambda _h: True if word.is_set() else None)
    monkeypatch.setattr(se, "async_wait", lambda _h: word.wait(30)), monkeypatch.setattr(se, "async_info", lambda _h: {}), monkeypatch.setattr(se, "async_release", lambda _h: None)
    lanes = NS(cross_async=lambda *_a, **_k: 77, cross_note=lambda *_a: 0)
    job = ST.Job(lanes, {}, board, 2, True)
    bx = NS(board=board, _area_job=lambda *_a: job, _long_at_home=lambda *_a: False)
    trip = p.station.pool.hold(2, lambda k: ST.Trip(bx, None, p.station.geo, 2, k, True, 0, 7, 1, 3, 0))
    assert job.send()
    got, free = [], []
    ts = [threading.Thread(target=lambda: got.append(CL.unbind(p, 2)), daemon=True), threading.Thread(target=lambda: free.append(p.station.pool.free(3)), daemon=True)]
    [t.start() for t in ts], [t.join(5) for t in ts]
    assert free == [4] and "1 of 4 places" in got[0][0] and p.regions[2].spans()
    word.set()                                                                # .. and once he has said it, and the V100 has answered, it goes
    board.answer(2, trip.seq, LN.DONE)
    assert CL.unbind(p, 2) == [] and not trip.failed


def test_a_job_that_is_still_to_go_out_goes_out_on_the_thread_that_made_it(five):
    """The change of the cards runs on a thread of its own on the 5090. MUTANT (it sends the job itself): the copy stands behind that thread's stream and not behind the rounds."""
    p = five[0][0]
    board = LN.LaneBoard(np.zeros(LN.bytes_needed(5, 4) // 8, np.int64), 5, 4, create=True, own=True)
    src, dst = torch.ones(4096, dtype=torch.uint8), torch.zeros(4096, dtype=torch.uint8)
    job, trip = _trip(p, board, 2, src, dst, send=False)
    got = []
    t = threading.Thread(target=lambda: got.append(CL.unbind(p, 2)))
    t.start(), t.join(20)
    assert "1 of 4 places" in got[0][0] and not job.sent
    assert job.send() and "1 of 4 places" in CL.unbind(p, 2)[0] and job.back
    board.answer(2, trip.seq, LN.FAIL, LN.AUX_COPY)
    assert CL.unbind(p, 2) == [] and not dst.any()


def test_the_engine_says_whose_memory_its_jobs_name(board):
    src, dst = TT._pair()
    q = TT._cmd(board, 0)
    hd = TT._job(src, dst, after=[board.line(0, q)])
    span = lambda t, a=0, b=None: (int(t.data_ptr()) + a, int(t.data_ptr()) + (t.numel() if b is None else b))   # noqa: E731
    assert se.naming([span(src)]) == se.naming([span(dst)]) == se.naming([(0, 1), span(dst)]) == [hd] and se.naming([]) == [] == se.naming([(0, 4096)])
    board.answer(0, q, LN.DONE)
    assert TT._until(lambda: se.async_done(hd) is True) and se.naming([span(src)]) == [], "it is over"
    se.async_release(hd)


# ------------------------------------------------------------------------------------------------ an address that is kept
def test_a_job_that_was_dropped_half_way_is_named_until_it_is_over(board, monkeypatch):
    """A round that breaks off drops what it had ordered ahead, and the engine goes on with it. MUTANT (its handle goes with it): the card asks whose memory is still named, hears that nobody's is, and the experts come into
    memory it has given away."""
    from flliper.srt.layers.moe import formhp_peer_cold as PC

    monkeypatch.setattr(PC, "_LEFT", [])
    src, dst = TT._pair()
    span, q = (int(dst.data_ptr()), int(dst.data_ptr()) + dst.numel()), TT._cmd(board, 0)
    lane = PC._LaneCopy(TT._job(src, dst, after=[board.line(0, q)]))
    hd = lane.handle
    del lane
    assert se.naming([span]) == [hd] and PC._LEFT == [hd]
    board.answer(0, q, LN.DONE)
    assert TT._until(lambda: PC._over(hd)) and torch.equal(src, dst) and se.naming([span]) == []
    other = TT._job(src, torch.zeros_like(dst))
    assert TT._until(lambda: PC._over(other))
    PC._LaneCopy(other)                                                       # (dropped at once: the look takes both along)
    assert PC._LEFT == [] and not {hd, other} & set(se._ASYNC)


def _who_has_it(p, board, monkeypatch):
    """What the card says about its own memory while a job of its engine waits, while a piece of a prompt has its rows, and behind them."""
    from flliper.srt.layers.moe import formhp_lent_stage as LS

    monkeypatch.setitem(LS.HERE, "stage", None)
    said = [CL.still_used(p)]
    for at, behind in CL.own_spans(p):
        q, src = TT._cmd(board, 0), TT._pair()[0]
        hd = TT._job(src, TD._at(behind - 4096, 4096), after=[board.line(0, q)])
        said.append(CL.still_used(p))
        board.answer(0, q, LN.DONE)
        assert TT._until(lambda h=hd: se.async_done(h) is True)
        se.async_release(hd)
        said.append(CL.still_used(p))
    monkeypatch.setitem(LS.HERE, "stage", NS(lock=threading.Lock(), taken=True))
    return said + [CL.still_used(p), CL.still_used(None)]


def test_a_v100_says_who_may_still_write_into_its_own_memory(five, board, monkeypatch):
    n, its = len(CL.own_spans(five[0][3])), "1 jobs of its own copy engine name its memory"
    assert n == 2 and _on(five, 3, _who_has_it, board, monkeypatch) == [[]] + [[its], []] * n + [["a wide piece of the host's card still has the rows it lends"]] * 2


def test_a_3080_says_so_too(real, board, monkeypatch):
    n, its = len(CL.own_spans(real[0][1])), "1 jobs of its own copy engine name its memory"
    assert n == L and _on(real, 1, _who_has_it, board, monkeypatch) == [[]] + [[its], []] * n + [["a wide piece of the host's card still has the rows it lends"]] * 2


def test_an_address_stays_this_process_s_while_nothing_lies_there():
    fd = os.memfd_create("bar1")
    os.ftruncate(fd, 4 * M2)
    os.pwrite(fd, b"old" * 1000, 0), os.pwrite(fd, b"new" * 1000, 2 * M2)
    regs = Regs()
    g = IO.map_io_guarded(fd, M2, 0)
    regs.register_io(g.address, M2)
    m = bb.Mapping(bar1_base=0, bar1_offset=0, length=M2, mmap_obj=g, reg_address=g.address, host_address=g.address, dev_ptr=g.address, holder_handle=0)
    prot = lambda: next(ln.split()[1] for ln in open("/proc/self/maps") if int(ln.split("-")[0], 16) <= g.address < int(ln.split("-")[1].split()[0], 16))   # noqa: E731
    assert C.string_at(g.address, 3) == b"old" and prot() == "rw-s"
    regs.keeps.add(g.address)
    assert "keeps the registration" in IO.vacate(regs, m) and prot() == "rw-s", "MUTANT (unmapped all the same): the card still maps an address that is somebody else's next"
    regs.keeps.clear()
    assert IO.vacate(regs, m) == "" and prot() == "---p" and not regs.at
    regs.no = 1
    with pytest.raises(bb.Bar1Unavailable):
        IO.occupy(regs, m, fd, 2 * M2)
    assert prot() == "---p" and m.bar1_offset == 0
    regs.no = 0
    with pytest.raises(ValueError, match="does not begin"):
        IO.occupy(regs, m, fd, 2 * M2 + 64)
    IO.occupy(regs, m, fd, 2 * M2)
    assert C.string_at(g.address, 3) == b"new" and prot() == "rw-s" and regs.at == {g.address: M2} and m.bar1_offset == 2 * M2 and IO.stands(m)
    assert IO.vacate(regs, m) == "" and not IO.stands(m)
    g.close(), os.close(fd)


# ------------------------------------------------------------------------------------------------ a 3080: its memory is exported, and every process has the exports
class Geforce:
    """A 3080 as its driver has it: its memory is a file and its BAR1 is that file. An export is a file of its own, one more for every process that is given it; the memory is somebody else's when the last one is closed."""
    all, number = {}, itertools.count(1)

    def __init__(self, bdf):
        self.bdf, self.fd, self.end, self.live, self.held, self.others, self.room = bdf, os.memfd_create(f"3080-{bdf}"), 0, {}, {}, [], 1 << 40
        Geforce.all[bdf] = self

    def alloc(self, n, at=None):
        n = -(-int(n) // M2) * M2
        if n > self.room:
            raise bb.Bar1Unavailable("cuMemCreate -> 2 (out of memory)")
        self.room -= n
        if at is None:
            at = -(-_map(None, n + 2 * M2, 0, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, -1, 0) // M2) * M2
        off, self.end = self.end, self.end + n
        os.ftruncate(self.fd, self.end)
        _map(at, n, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED, self.fd, off)
        handle = next(Geforce.number)
        self.live[handle] = (at, off, n)
        return at, handle, n

    def free(self, handle):
        at, off, n = self.live[handle]
        open_ = _open_files(f"dmabuf-{handle}-")
        assert not open_ and handle not in self.held.values(), f"the driver keeps the memory: {open_} exports are open, {list(self.held.values()).count(handle)} attached"
        del self.live[handle]
        self.room += n
        os.pwrite(self.fd, b"\xee" * n, off)
        self.others.append((off, n))

    untouched = Vram.untouched


def _open_files(name):
    n = 0
    for f in os.listdir("/proc/self/fd"):
        try:
            n += name in os.readlink(f"/proc/self/fd/{f}")
        except OSError:                                      # (another thread has closed it meanwhile)
            pass
    return n


class Cuda595(Regs):
    """``barlink_bar1._Cuda`` of every rank."""

    def dmabuf_fd(self, at, handle, n, _ordinal):
        card = next(c for c in Geforce.all.values() if handle in c.live)
        fd = os.memfd_create(f"dmabuf-{handle}-")
        os.write(fd, json.dumps([card.bdf, handle, card.live[handle][1], n]).encode())
        return fd, [os.memfd_create(f"rmclient-{handle}-"), os.memfd_create(f"rmclient-{handle}-")], "NV_ESC_EXPORT_TO_DMABUF_FD"

    def vmm_alloc_at(self, _ordinal, n, at):
        return self.card.alloc(n, at)

    writes = False

    def memset_d8(self, at, b, n):
        C.memset(at, b, n)
        self.writes = True                                                    # (it returns before the card is through)

    def memcpy_async(self, d, s, n, _st):
        C.memmove(int(d), int(s), int(n))

    def _d(self, name, *a):
        a = [int(x.value) for x in a]
        if name == "cuCtxSynchronize":
            self.writes = False
        elif name == "cuMemUnmap":
            assert not self.writes, "a layer went while the card still wrote zeros into it: a page fault, and the 3080's process is gone"
            _map(a[0], a[1], 0, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, -1, 0)
        elif name == "cuMemRelease":
            next(c for c in Geforce.all.values() if a[0] in c.live).free(a[0])


class Attach:
    """``barlink_bar1.Holder``"""
    number = itertools.count(1)

    def hold(self, fd, _bdf):
        bdf, handle, off, n = json.loads(os.pread(fd, 200, 0))
        h = next(self.number)
        Geforce.all[bdf].held[h] = handle
        return h, [bb.SgEntry(off, n)], n

    def release(self, h):
        card = next(c for c in Geforce.all.values() if h in c.held)
        assert _open_files(f"rmclient-{card.held[h]}-") >= 2, "the owner has closed its files first: the export led into nothing while somebody had it mapped"
        del card.held[h]

    def close(self):
        pass


GEFORCE = {1: "0000:18:00.0", 2: "0000:19:00.0"}


@pytest.fixture
def real(monkeypatch, _any_rate):
    """The five after a start in which the 3080s' memory was opened by the real ``open_adopted_regions``, for the 5090 and each other, and once more for the V100s."""
    import torch.distributed as dist

    from flliper.srt.distributed.device_communicators import barlink_matrix as bm
    from flliper.srt.distributed.device_communicators import barlink_user_region as ur

    w, blocks = TD._World(5), _five_cards(monkeypatch)
    Geforce.all.clear()
    libs = {r: TD._filled(CP.born_library(range(L), lambda _l: TD.SPECS, world=5, alloc=lambda n, c=Geforce(bdf): (lambda got: (got, TD._at(got[0], got[2])))(c.alloc(n))), r) for r, bdf in GEFORCE.items()}
    for r, bdf in BDF.items():
        libs[r], blocks[r] = TD._arena(bdf, r)
    regs = Drv.regs = Cuda595()
    Cuda595.card = property(lambda _self: Geforce.all[GEFORCE[w.tls.r]])
    monkeypatch.setattr(TD.sd, "_gather", w.gather)
    monkeypatch.setattr(EPR, "CudaDriver", Drv), monkeypatch.setattr(EPR, "PinDriver", lambda: TD._Pin(BDF[w.tls.r], tuple(BDF.values())))
    monkeypatch.setattr(CD, "offered", lambda arenas: dict(blocks[w.tls.r].offer(), check=[int(a.layout.check_off) for a in arenas]))
    monkeypatch.setattr(bb, "_Cuda", lambda: regs), monkeypatch.setattr(bb, "Holder", Attach)
    monkeypatch.setattr(bb, "_exchange_fds", lambda _g, r, _n, fds: [list(f) if o == r else [os.dup(x) for x in f] for o, f in enumerate(w.gather(None, list(fds)))])
    monkeypatch.setattr(bm, "bdf_of_card", lambda _d: {**GEFORCE, **BDF}.get(w.tls.r, "0000:15:00.0"))
    monkeypatch.setattr(dist, "get_world_size", lambda _g=None: 5), monkeypatch.setattr(dist, "get_rank", lambda _g=None: w.tls.r)
    monkeypatch.setattr(dist, "all_gather_object", lambda box, obj, group=None: box.__setitem__(slice(None), w.gather(None, obj)))
    st = NS(cuda_stream=0, synchronize=lambda: None)
    for n, v in (("Stream", lambda device=None: st), ("current_stream", lambda _d=None: st), ("current_device", lambda: 0)):
        monkeypatch.setattr(torch.cuda, n, v)
    monkeypatch.setattr(ur, "pending_cuda_error", lambda *_a, **_k: "")
    monkeypatch.setattr(ur.AdoptedRegions, "own_tensor", lambda self, i: TD._at(self.own[i][0], self.own[i][2]))
    out, errs = [None] * 5, []

    def body(r):
        w.tls.r = r
        try:
            own = [(*a.handle, a.layout.check_off) for a in (libs[r][l]._formhp_direct_arena for l in range(L))] if r in GEFORCE else []
            main = ur.open_adopted_regions(None, TD.CPU, own, sources=[0], name="formhp-arena", report={}, optional_sources=(1, 2))
            out[r] = CP.open_paths(None, TD.CPU, NS(region=main, has_seat=lambda s: s in (0, 1)), rank=r, host_rank=0, peers=[1, 2, 3, 4], members=[3, 4], world=5, mods=libs.get(r) or TD._plain(9))
        except BaseException as exc:  # noqa: BLE001
            errs.append((r, exc))
            w.b.abort()

    ts = [threading.Thread(target=body, args=(r,)) for r in range(5)]
    [t.start() for t in ts], [t.join(60) for t in ts]
    assert not errs, errs
    w.tls.r = 0
    return out, libs, w


def test_a_3080_goes_and_comes_back_too(real):
    out, libs, _w = real
    card, ways = Geforce.all[GEFORCE[1]], _ways(out[0])
    fields = [t for l in range(L) for t in libs[1][l].views.values()]
    at, seen = [int(t.data_ptr()) for t in fields], {r: out[r].regions[0].ptr(1, 1) for r in (0, 2, 3, 4)}
    assert all(CL.why_not(out[0], s) == "" for s in range(4)) and CL.readers(out[0], 0) == {-1, 1, 2, 3} and {(-1, 0), (1, 0), (2, 0), (3, 0)} <= set(out[0].gbps)
    n, files = len(Drv.regs.at), _open_files("rmclient-")
    got = _goes(real, 0)
    assert got["bytes"] == L * M2 and not card.live and not card.held and len(Drv.regs.at) == n - 4 * L and _open_files("rmclient-") == files - 2 * 2 * L, "four cards had it mapped, five processes its exports"
    assert all(p.way(a, b) is None if 0 in (a, b) else p.way(a, b) == ways[(a, b)] for p in out[:1] for a, b in ways)
    for r in (0, 2, 3):
        with pytest.raises(bb.Bar1Unavailable, match="no mapping of allocation 1 of rank 1"):
            out[r]._far(0, 1, "w13", 0)
    offer = _comes(real, 0)
    assert json.loads(json.dumps(offer)) == offer and [int(t.data_ptr()) for t in fields] == at and {r: out[r].regions[0].ptr(1, 1) for r in seen} == seen and not any(bool(t.any()) for t in fields)
    him = _expert(9)
    _on(real, 3, lambda p: p.push(0, 2, 4, him))                              # a V100 writes him into the 3080, and everybody reads him there
    assert all(torch.equal(libs[1][2].views[f][4], him[f]) for f in FIELDS)
    for r in (0, 2, 3, 4):
        back = {f: torch.zeros_like(t) for f, t in him.items()}
        _on(real, r, lambda p: p.pull(0, 2, 4, back))
        assert all(torch.equal(back[f], him[f]) for f in FIELDS), r
    assert card.untouched() and _ways(out[0]) == ways
    _goes(real, 0), _comes(real, 0)                                           # .. and once more, with the exports of the second time
    assert card.untouched() and len(card.others) == 2 * L


def test_what_a_driver_has_to_take_again(real, monkeypatch):
    """A 3080's memory is known to every other card's driver, a V100's to the first card's alone: the other V100 sees it through the driver they share. Whoever is told of RAM keeps room for those who come back."""
    from flliper.srt import formhp_pd_room as R
    from flliper.srt.layers.moe import formhp_later_rows as LR

    out, first, v100 = real[0], real[0][0], real[0][3]
    was = {s: CL.registers(first, s) for s in range(4)}
    assert min(was.values()) > 0 and was[0] == was[1] and was[2] == was[3] == sum(b - a for _w, r in CL._seen(first, 2) for a, b in r.spans())
    assert CL.registers(v100, 0) > 0 and CL.registers(v100, 3) == 0
    assert all(CL.owed(first, [s]) == 0 for s in range(4)) and CL.owed(first, []) == 0, "the same comes back as went"
    _goes(real, 0)
    assert CL.registers(first, 0) == was[0], "the same while it is out"
    assert CL.owed(first, [2]) == was[0] == CL.owed(first, []) and CL.owed(v100, [3]) == CL.registers(v100, 0), "whoever comes first"
    monkeypatch.setattr(R, "_driver_free", lambda: 10 * was[0]), monkeypatch.setitem(CL.HERE, "paths", lambda: v100)
    from flliper.srt.formhp_placement import peer_tier
    assert LR._room_for(peer_tier(3)) == 10 * was[0] - CL.registers(v100, 0)
    _comes(real, 0)
    assert not any(p.away for p in out) and CL.owed(v100, [3]) == 0


class _Book:
    """A process' driver by its numbers: ``takes`` bytes more now, the memory of each card, the RAM each one's experts borrow. It has what :func:`formhp_card_leave.may_borrow` lets it have."""

    def __init__(self, monkeypatch, takes, memory, ram, me=-1):
        self.p, self.free, self.memory, self.ram, self.me, self.inside, self.has, self.low = NS(seat=me, away=set()), takes, memory, ram, me, True, {}, takes
        monkeypatch.setattr(CL, "registers", lambda p, s: self.memory[s])

    def out(self):
        return self.p.away | (set() if self.inside else {self.me})

    def _told(self, s):
        self.has[s] = max(0, min(self.ram[s], CL.may_borrow(self.p, s, self.free, self.has)))
        self.free -= self.has[s]

    def goes(self, s):
        if s == self.me:                                     # (it forgets the others' RAM, and is asked for nothing until it is back)
            self.free, self.has, self.inside = self.free + sum(self.has.values()), {}, False
            return
        if self.inside:
            self._told(s)
        self.free += self.memory[s]
        self.p.away.add(s)

    def comes(self, s):
        if s == self.me:
            self.inside = True
            for t in sorted(self.p.away):
                self._told(t)
            return
        self.low = min(self.low, self.free - self.memory[s])
        self.free += self.has.pop(s, 0) - self.memory[s]
        self.p.away.discard(s)


def test_two_large_cards_go_and_the_first_one_comes_back_first(monkeypatch):
    """A V100's driver takes 88 GiB, and an RTX 3080 has 17.8 of its memory to be known: with all cards in 12.65 are left. RED before: for the second card it was told of 17.4 GiB of RAM, and when the first one was back the second
    one's memory had 13 GiB."""
    G = 1000                                                 # (MiB, about)
    for back in ((0, 1), (1, 0)):
        b = _Book(monkeypatch, 12650, {0: 17800, 1: 17800}, {0: 17400, 1: 17400})
        b.goes(0), b.goes(1)
        assert b.has == {0: 12650, 1: 12650} and b.free == 12650 + 2 * (17800 - 12650) < 24 * G
        [b.comes(s) for s in back]
        assert b.low >= 0 and b.free == 12650, back


def test_whoever_goes_every_card_comes_back_in_any_order(monkeypatch):
    """Cards of any size go and come, this process' own as well: there is always room for the memory of the one that comes, and the RAM the driver is told of is as much as that leaves."""
    rng, told = np.random.default_rng(1), 0
    for _ in range(3000):
        n = int(rng.integers(1, 5))
        me = int(rng.integers(-1, n))
        b = _Book(monkeypatch, int(rng.integers(0, 25000)), {s: 0 if s == me else int(rng.choice([0, rng.integers(0, 20000)])) for s in range(n)}, {s: int(rng.integers(0, 20000)) for s in range(n)}, me)
        first = b.free
        for step in range(12 + 2 * n):
            can = [(b.comes, s) for s in b.out()] + [(b.goes, s) for s in range(n) if s not in b.out() and step < 12]
            if not can:
                break
            f, s = can[int(rng.integers(len(can)))]
            f(s)
            told += sum(b.has.values())
        assert b.low >= 0 and b.free == first and not b.out() and not b.has
    assert told > 0


def test_all_four_go_one_after_the_other_and_come_back_in_another_order(real):
    """Who is out lets go of the others' memory and sees it again like everybody: its process lives."""
    out, libs, _w = real
    ways, seen = _ways(out[0]), {(r, s): [m for _what, x in CL._seen(out[r], s) for m in x.spans()] for r in range(5) for s in range(4) if s != r - 1}
    for s in (2, 0, 3, 1):
        assert _goes(real, s)["bytes"]
    assert not any(c.live for c in [*Geforce.all.values(), *CARDS.values()]) and not Drv.regs.at and all(out[0].way(a, b) is None for a, b in ways)
    for s in (1, 2, 0, 3):
        _comes(real, s)
    assert _ways(out[0]) == ways and all(p.away == set() for p in out) and all(c.untouched() for c in [*Geforce.all.values(), *CARDS.values()])
    assert all([m for _what, x in CL._seen(out[r], s) for m in x.spans()] == was for (r, s), was in seen.items())
    him = _expert(3)
    for writer, seat in ((0, 2), (3, 0), (4, 1), (0, 3)):
        _on(real, writer, lambda p: p.push(seat, 0, 1, him))
        assert all(torch.equal(libs[seat + 1][0].views[f][1], him[f]) for f in FIELDS), (writer, seat)


def test_an_export_that_is_open_somewhere_keeps_a_3080s_memory(real):
    """The V100 maps nothing of the 5090's region, and was given its exports all the same. MUTANT (who maps nothing has nothing to close): the 3080 is out, and not one byte is free. The stand-in's driver says so."""
    out, _libs, _w = real
    card = Geforce.all[GEFORCE[1]]
    lets_go = [r for r in range(5) if r != 4]
    for r in lets_go:
        assert _on(real, r, CL.unbind, 0) == []
    with pytest.raises(CL.StillSeen, match="seat 3: it has not said"):
        _on(real, 1, CL.give_back, {-1: [], 1: [], 2: []})
    assert len(card.live) == L
    with pytest.raises(AssertionError, match="exports are open"):              # .. which it would be asked for nothing without that word
        _on(real, 1, CL.give_back, {-1: [], 1: [], 2: [], 3: []})


def test_a_3080_that_finds_no_room_stays_out_with_nothing(real):
    out = real[0]
    card = Geforce.all[GEFORCE[1]]
    _goes(real, 0)
    files = _open_files("rmclient-")
    card.room = (L - 1) * M2                                                  # somebody else has a layer's worth of it
    for _ in range(2):
        with pytest.raises(bb.Bar1Unavailable, match="out of memory"):
            _on(real, 1, CL.take_again)
        assert not card.live and out[1].block.out and card.room == (L - 1) * M2 and _open_files("rmclient-") == files
    card.room = L * M2
    _comes(real, 0)
    assert len(card.live) == L and card.room == 0


def test_a_3080_whose_change_is_given_up_is_opened_again_as_it_is(real):
    out, libs, _w = real
    card = Geforce.all[GEFORCE[2]]
    live, want = dict(card.live), libs[2][0].views["w13"].clone()
    m = out[3].regions[1].peers[(2, 1)]
    Drv.regs.keeps.add(m.reg_address)                                         # the V100's driver does not let go of a layer
    left = _on(real, 3, CL.unbind, 1)
    assert len(left) == 1 and "piece 1: the driver keeps the registration" in left[0] and _on(real, 0, CL.unbind, 1) == [] and _on(real, 4, CL.unbind, 1) == []
    Drv.regs.keeps.clear()
    _comes(real, 1)
    rows = {f: torch.zeros(s, dtype=torch.int16) for f, s in FIELDS.items()}
    _on(real, 4, lambda p: p.pull(1, 0, 2, rows))
    assert card.live == live and torch.equal(libs[2][0].views["w13"], want) and torch.equal(rows["w13"], want[2])


def test_without_a_way_to_pass_an_export_on_a_3080_does_not_leave(real, monkeypatch):
    out = real[0]
    out[0].fetch = "rank 3: PermissionError: [Errno 1] pidfd_getfd(process 7, file 3): Operation not permitted"
    assert "no process gets a file of another one: rank 3" in CL.why_not(out[0], 1) and CL.why_not(out[0], 2) == ""


def test_a_file_of_another_process():
    from flliper.srt.distributed.device_communicators.barlink_user_region import fetch_fd

    there = subprocess.Popen([sys.executable, "-c", "import os, sys; f = os.memfd_create('x'); os.write(f, b'seen'); print(f, flush=True); sys.stdin.read()"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        try:
            fd = fetch_fd(there.pid, int(there.stdout.readline()))
        except PermissionError as exc:
            pytest.skip(f"this container does not let one process have another's files: {exc}")
        assert os.pread(fd, 4, 0) == b"seen"
        os.close(fd)
        with pytest.raises(OSError, match="pidfd_getfd"):
            fetch_fd(there.pid, 999)
    finally:
        there.kill(), there.wait(10)


@pytest.mark.parametrize("fails, undone", [(None, []), ("cuMemMap", ["cuMemRelease"]), ("cuMemSetAccess", ["cuMemUnmap", "cuMemRelease"])])
def test_what_the_driver_is_asked_for_memory_at_an_address(fails, undone):
    """Memory without the flag is refused by the V100's pin (EINVAL, 29.12.); without a handle type nobody else opens it. What fails halfway leaves nothing behind."""
    asked, props = [], []

    class Driver:
        def __getattr__(self, name):
            def call(*a):
                asked.append(name)
                props.extend((p.requestedHandleTypes, p.allocFlags.gpuDirectRDMACapable) for p in (getattr(x, "_obj", None) for x in a) if isinstance(p, bb._CUmemAllocationProp))
                return int(name == fails)
            return call

    cu = bb._Cuda.__new__(bb._Cuda)
    cu.drv, cu.granularity = Driver(), lambda _o: M2
    for first, ask in (("cuMemCreate", lambda: cu.vmm_alloc_at(0, 5, M2, rdma=True)), ("cuMemImportFromShareableHandle", lambda: cu.vmm_open(0, M2, M2, 7))):
        asked.clear()
        if fails is None:
            got = ask()
            assert got == (M2, 0, M2) or got == 0
        else:
            with pytest.raises(bb.Bar1Unavailable, match=fails):
                ask()
        want = [first, "cuMemMap", "cuMemSetAccess"]
        assert [n for n in asked if n != "cuGetErrorString"] == want[: want.index(fails) + 1 if fails else 3] + undone
    assert props == [(1, 1)]
    cu.vmm_alloc_at(0, M2, M2) if fails is None else None
    assert props[1:] == ([(1, 0)] if fails is None else []), "the 3080s' memory is made as it was"
