# SPDX-License-Identifier: Apache-2.0
"""FORMHP-TALKS, host RAM (formhp_talks_ram): as much memory as there are rows, given back with the last one of a block; and when a copy into it has ended."""
from __future__ import annotations

import ctypes
import mmap
import os
import random
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest

from flliper.srt import formhp_talks_ram as T
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")
MIB = 1 << 20


def resident(store, area=0):
    """MiB the kernel has behind an area's addresses, page by page (it joins neighbouring mappings into one: their sums in /proc say nothing about ours)."""
    at, page = int(store.rows[area].ctypes.data), mmap.PAGESIZE
    seen, libc = np.zeros(store.sizes[area] // page, np.uint8), ctypes.CDLL(None, use_errno=True)
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    assert libc.mincore(at, store.sizes[area], seen.ctypes.data) == 0
    return float((seen & 1).sum()) * page / MIB


class Host:
    """The driver's host pages: real memory at the addresses it reserved, which nobody may touch before it is mapped."""

    def __init__(self, room=10**9):
        self.libc, self.room, self.maps, self.handles, self.log, self.fail = ctypes.CDLL(None, use_errno=True), room, {}, set(), [], ""
        self.libc.mmap.restype, self.libc.mmap.argtypes = ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
        self.libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        self.libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]

    def reserve(self, size, align):
        at = self.libc.mmap(None, size + align, 0, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, -1, 0)
        return -(-at // align) * align

    def create(self, size, device, numa):
        assert size == T.BLOCK and not device and numa == 0
        if len(self.maps) >= self.room or self.fail == "create":
            raise RuntimeError("cuMemCreate(host NUMA 2 MiB) failed: CUresult 2")
        self.handles.add(len(self.log) + 1)
        self.log.append("create")
        return len(self.log)

    def map(self, at, size, h):
        assert h in self.handles and at % size == 0 and at not in self.maps
        self.maps[at] = h
        self.log.append("map")

    def set_access_host(self, at, size, dev, numa):
        if self.fail == "access":
            raise RuntimeError("cuMemSetAccess failed")
        assert self.maps[at] and dev == 7 and self.libc.mprotect(at, size, 3) == 0

    def release(self, h):
        self.handles.remove(h)

    def unmap(self, at, size):
        del self.maps[at]
        assert self.libc.madvise(at, size, mmap.MADV_DONTNEED) == 0 and self.libc.mprotect(at, size, 0) == 0


INLINE = types.SimpleNamespace(run=lambda f: f())


def test_memory_is_behind_what_was_written_and_goes_with_it():
    """MUTANT (the memory stays): a conversation of a million tokens keeps a gigabyte for ever."""
    told = []
    s = T.Store(1 << 20, 2080, told.append)                  # (2 GiB of addresses)
    empty = resident(s)
    assert empty == 0 == s.nbytes()
    a = s.take(65536)
    s.rows[0][a] = 7
    assert 130 <= resident(s) - empty <= 134 and s.n == 65536
    b = s.take(1000)
    s.rows[0][b] = 9
    s.back(a)
    assert resident(s) - empty <= 6 and (s.rows[0][b] == 9).all()
    c = s.take(10)
    assert c.tolist() == list(range(10)) and not s.rows[0][c].any()
    s.back(b), s.back(c)
    assert s.n == 0 and resident(s) - empty < 1


@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("widths, places", [([2080], 5000), ([288 * 32, 128 * 32, 576 * 64, 256 * 64], 700), ([3 * MIB + 4096], 9), ([T.BLOCK, 5], 7), ([1], 3 * MIB)])
def test_nobody_loses_a_row_and_no_place_has_two(widths, places, pinned):
    """MUTANT (a block goes while somebody has a place in it): his rows are zero, or the process ends."""
    host, told = Host(), [0]
    rng, s, mine = random.Random(places), T.Store(places, widths, told.append, driver=(host, 7, 0) if pinned else None, worker=INLINE), {}
    for turn in range(50):
        if rng.random() < 0.55 and s.n < places:
            n = rng.randint(1, max(1, min(places - s.n, places // 4)))
            got = s.take(n)
            if places <= 20000:
                assert got.tolist() == sorted(set(range(places)) - {p for ps, _v in mine.values() for p in ps.tolist()})[:n], "the lowest ones"
            assert not any(np.intersect1d(got, ps).size for ps, _v in mine.values())
            for i, r in enumerate(s.rows):
                r[got] = (turn + i) % 251 + 1
            mine[turn] = got, turn
        elif mine:
            s.back(mine.pop(rng.choice(sorted(mine)))[0])
        for ps, v in mine.values():
            assert all((r[ps] == (v + i) % 251 + 1).all() for i, r in enumerate(s.rows))
        need = [np.zeros(n // T.BLOCK, bool) for n in s.sizes]
        for ps, _v in mine.values():
            for i, w in enumerate(widths):
                for a, n, _k in s.runs(ps):
                    need[i][a * w // T.BLOCK: ((a + n) * w - 1) // T.BLOCK + 1] = True
        if pinned:
            assert all((t >= x).all() and t.sum() <= x.sum() + 1 for t, x in zip(s._there, need)) and len(host.maps) * T.BLOCK == s.nbytes() and not host.handles
        assert all((a == b).all() for a, b in zip(s._in, need)) and s.n == sum(len(ps) for ps, _v in mine.values()) and told[-1] == s.nbytes()
    for ps, _v in mine.values():
        s.back(ps)
    assert s.nbytes() == 0 == len(host.maps)


def test_the_next_block_is_made_beside_whoever_asked():
    jobs, host = [], Host()
    s = T.Store(100_000, [2080, 1000], driver=(host, 7, 0), worker=types.SimpleNamespace(run=jobs.append))
    s.take(10)
    assert s.waited == 2 and len(jobs) == 1 and len(host.maps) == 2
    s.take(10)
    assert len(jobs) == 1, "asked for once"
    jobs.pop()()
    assert len(host.maps) == 4
    s.rows[0][s.take(1500)] = 1
    assert s.waited == 2 and s.made == 4 and len(jobs) == 1


@pytest.mark.parametrize("fail", ["create", "access", "room"])
def test_a_host_without_a_page_says_so_and_nothing_is_taken(fail):
    """Who saves a conversation waits then until something has been given back; its memory on the card stays."""
    host = Host(room=1)
    s = T.Store(100_000, [2080, 1000], driver=(host, 7, 0), worker=INLINE)
    host.fail = fail
    with pytest.raises(T.NoRoom, match="no host page for 10 rows"):
        s.take(10)
    assert s.n == 0 and len(host.maps) == (1 if fail == "room" else 0) and not host.handles
    host.fail, host.room = "", 100
    assert s.take(10).tolist() == list(range(10)) and s.n == 10


@pytest.mark.parametrize("full", ["the host has no page", "the store has no place"])
def test_what_has_rested_longest_goes_and_who_computes_stays(full):
    """MUTANT (it waits for room, or gives up at the first refusal): a request finds no region although nobody computes, or a conversation is not kept although there was an older one."""
    host = Host(room=3)
    s = T.Store(4096 if full.startswith("the host") else 3072, 2048, driver=(host, 7, 0) if full.startswith("the host") else None, worker=types.SimpleNamespace(run=lambda f: None))
    rests, computes, gone = {}, "third", []

    def drop():
        old = next((k for k in rests if k != computes), None)
        if old is None:
            return False
        gone.append(old)
        s.back(rests.pop(old))
        return True

    for name in ("first", "second", "third"):
        rests[name] = s.take_for(1024, drop)
    assert not gone and s.n == 3072
    rests["fourth"] = s.take_for(1024, drop)
    assert gone == ["first"] and s.n == 3072
    rests["fifth"] = s.take_for(2048, drop)
    assert gone == ["first", "second", "fourth"] and list(rests) == ["third", "fifth"]
    with pytest.raises(T.NoRoom):
        s.take_for(3000, drop)
    assert gone[-1] == "fifth" and list(rests) == ["third"] and s.n == 1024


def test_who_comes_too_late_reads_nothing_and_who_reads_is_waited_for():
    """The disk tier reads piece by piece, long after the save. MUTANT (only asked whether the places are in use): it writes another conversation's rows under the old name. MUTANT (given away while they are read): the same,
    within a piece."""
    s = T.Store(16, 4096)
    mine = s.take(6)
    turns = s.turns(mine)
    s.rows[0][mine] = 1
    assert s.reading(mine[:3], turns[:3]) and s.reading(mine[2:4], turns[2:4])
    s.back(mine)                                             # (it falls while two pieces are under way)
    assert not s.reading(mine[:1], turns[:1]) and s.n == 4 and (s.rows[0][mine[:4]] == 1).all()
    assert s.take(3).tolist() == [4, 5, 6], "none that is being read"
    s.read(mine[:3])
    assert s.n == 3 + 2 and s.take(2).tolist() == [0, 1]
    s.read(mine[2:4])
    other = s.take(2)
    assert other.tolist() == [2, 3] and not s.reading(mine, turns) and s.reading(other, s.turns(other))
    s.read(other)
    for wrong in (lambda: s.read(other), lambda: (s.back(other), s.back(other))):
        with pytest.raises(RuntimeError):
            wrong()


def test_what_is_given_back_twice_or_asked_for_beyond_the_end_is_said():
    s = T.Store(8, 4096)
    a = s.take(5)
    s.back(a[:2])
    for wrong in (a[:1], [a[3], a[3]], [7]):
        with pytest.raises(RuntimeError, match="not in use"):
            s.back(wrong)
    with pytest.raises(T.NoRoom, match="only 5 of 8 places are free"):
        s.take(6)
    assert s.take(5).tolist() == [0, 1, 5, 6, 7] and s.take(0).tolist() == [] and s.back([]) is None
    for bad in ((0, 5), (5, []), (5, [3, 0])):
        with pytest.raises(ValueError):
            T.Store(*bad)


def test_places_in_a_row_are_one_piece():
    assert T.Store.runs([3, 4, 5, 9, 20, 21]) == [(3, 3, 0), (9, 1, 3), (20, 2, 4)] and T.Store.runs([]) == []


def test_a_copy_that_has_ended_is_not_always_a_conversation_that_is_kept():
    heard = []
    s = T.Saved()
    s.then(lambda x: heard.append((x.kept(), threading.current_thread().name)))
    assert not s.ended() and not s.kept() and not s.wait(0.01) and heard == []
    t = threading.Thread(target=s.done, name="copier")
    t.start(), t.join()
    assert s.ended() and s.kept() and s.wait(0) and heard == [(True, "copier")]
    with pytest.raises(RuntimeError, match="had ended already"):
        s.done("again")
    bad = T.Saved()
    bad.done("the card did not answer")
    bad.then(lambda x: heard.append(x.why))
    assert bad.ended() and not bad.kept() and heard[-1] == "the card did not answer" and T.all_kept().kept()


def test_behind_a_refusal_the_driver_gets_room_back_for_others(monkeypatch, caplog):
    """The rows are the driver's pages (the old way), and it refuses the next one. MUTANT (they go on up to the line): from then on every small buffer of anybody's is refused. A page that cannot be mapped for another reason says
    nothing about the line."""
    monkeypatch.setattr(T, "SPARE", 2 * T.BLOCK)
    host = Host(room=5)
    monkeypatch.setattr(host, "create", lambda size, device, numa, real=host.create: real(size, device, numa) if len(host.maps) < host.room else (_ for _ in ()).throw(RuntimeError(
        "cuMemCreate(host NUMA 2 MiB) failed: CUresult 2 CUDA_ERROR_OUT_OF_MEMORY")))
    s, rests = T.Store(100_000, 2048, driver=(host, 7, 0), worker=types.SimpleNamespace(run=lambda f: None)), []

    def drop():
        if not rests:
            return False
        s.back(rests.pop(0))
        return True

    for _ in range(5):
        rests.append(s.take(1024))                                         # (a page each)
    with caplog.at_level("ERROR"):
        rests.append(s.take_for(1024, drop))
    assert s.most == 3 * T.BLOCK and len(host.maps) == 3 and len(rests) == 3 and "stay below 6 MiB" in caplog.text
    for _ in range(4):
        rests.append(s.take_for(1024, drop))
        assert len(host.maps) == 3, "never again up to the line"
    host.fail = "access"
    s = T.Store(100_000, 2048, driver=(host, 7, 0), worker=INLINE)
    with pytest.raises(T.NoRoom):
        s.take(10)
    assert s.most is None
