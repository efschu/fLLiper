# SPDX-License-Identifier: Apache-2.0
"""FORMHP-L3-ROOM (qwen-1226): a disk store smaller than the host RAM's tier does not write in circles.

What happened: a store of 15 GB. The cap took the file of a page that still lay in RAM, the write-behind wrote it again at once, the cap took the next one: 892 928 pages, 332 GB in 43 minutes, a third of all prompt passes with
more than 50 ms of deleting beside them. There was no room for them because the states held nine tenths of the store, where the rule gives them the half: a page that goes marks the states standing on it as dead, whether it lies in
RAM or not, and a state called dead was left out of the share rule's plan.

Real are the arenas (the C library), the store with its index and its evictor, the write-behind's pass and the book of the states."""
from __future__ import annotations

import importlib.util
import os
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest

from flliper.srt.mem_cache import l3_anchor_policy as ap
from flliper.srt.mem_cache import l3_own_requests as own
from flliper.srt.mem_cache import l3_secured as l3s
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")
L3_ASYNC_REAL = True                                                                     # (the scheduler's forms of l3_secured, not the bench's writing ones)


def _load(name):
    spec = importlib.util.spec_from_file_location("_t_" + name, os.path.join(os.path.dirname(__file__), name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


O = _load("test_l3_own_requests_1224")
B = O.B
FILE = 4096                                                                              # what a small file takes on the disk
CHAINS = [B._hashes(t) for t in ("a0", "b0", "c0", "d0")]                                # 32 pages = all the arenas hold


@pytest.fixture()
def be(tmp_path, monkeypatch):
    for k in (own.ENV, own.RIDS_ENV, "FLLIPER_FORMHP_L3_ROOM"):
        monkeypatch.delenv(k, raising=False)
    own.reset_for_tests()
    monkeypatch.setenv("FLLIPER_HICACHE_FILE_BACKEND_EVICT_OFFPATH", "0")                # (the cap is held in the writer's own thread: no waiting in the test)
    b = B._boot(tmp_path, monkeypatch, "boot1")
    b._evictor._on_evict, b._evictor._on_policy_evict = b._l3sec_on_evict, b._l3sec_on_policy_evict      # (as ``HiCacheFile.__init__`` does)
    yield b
    own.reset_for_tests()


def _taken(be, stems):
    ev = be._evictor
    for st in stems:
        with ev._lock:
            assert ev._evict_one_lru_locked(only_stem=st)[0] == "evicted"


def _kv(be, hashes):
    return [be._get_suffixed_key(h) for h in hashes]


def _on_disk(be, hashes):
    return [os.path.exists(be._existing_path(s)) for s in _kv(be, hashes)]


def _rounds(be, n=12):
    return [O._pass(be)["written"] for _ in range(n)]


@pytest.mark.parametrize("on", [True, False])
def test_a_store_smaller_than_the_ram_does_not_write_in_circles(be, monkeypatch, on):
    monkeypatch.setenv("FLLIPER_FORMHP_L3_ROOM", str(int(on)))
    be._evictor.set_limits(max_size_bytes=40 * FILE)                                     # 20 of the 32 pages with their index pages
    for c in CHAINS:
        B._prefill(be, c)
    first, *rest = _rounds(be)
    if on:
        assert 64 <= first + sum(rest) <= 2 * 64 and rest[-6:] == [0] * 6, f"each page once, and once again: {first} {rest}"
        assert be._evictor._directory_bytes_locked() <= 48 * FILE                        # (a page of 64 bytes is let in as 64 and lies there as 4096: a batch goes over by a few)
    else:
        assert min(rest) > 0 and sum(rest) > 2 * 64, f"(as before: {rest})"


def test_once_again_and_then_only_when_somebody_has_used_it(be):
    be._evictor.set_limits(max_size_bytes=400 * FILE)
    a, c = CHAINS[:2]
    B._prefill(be, a), O._pass(be)
    _taken(be, _kv(be, a))
    assert not any(O._may_leave(be, a)[0]), "it waits for its copy"
    assert O._pass(be)["written"] == 16 and _on_disk(be, a) == [True] * 8                # (an index page goes and comes with its page)
    _taken(be, _kv(be, a))
    n = O._pass(be)
    assert (n["written"], n["let_go"], _on_disk(be, a)) == (0, 16, [False] * 8)
    assert all(O._may_leave(be, a)[0]) and all(l3s.unsecured_keys_lo(x, be).shape[0] == 0 for x in be._arenas.values()), "a full RAM must be able to let them go"
    B._prefill(be, c)
    assert O._pass(be)["written"] == 16 and _on_disk(be, a) == [False] * 8, "what is new is written as ever, and only that"
    own.begin(O.REAL), own.turn_end(O.REAL, O._nodes(a[:4]), None), own.end(O.REAL)      # a conversation goes through half of the chain
    assert O._pass(be)["written"] == 8 and _on_disk(be, a) == [True] * 4 + [False] * 4
    _taken(be, _kv(be, a[:4]))
    assert O._pass(be)["written"] == 8, "and once again from here"
    _taken(be, _kv(be, a[:4]))
    assert O._pass(be)["written"] == 0


def test_what_is_used_between_the_two_is_not_let_go(be):
    be._evictor.set_limits(max_size_bytes=400 * FILE)
    a = CHAINS[0]
    B._prefill(be, a), O._pass(be)
    for _ in range(3):
        _taken(be, _kv(be, a))
        assert O._pass(be)["written"] == 16
        own.begin(O.REAL), own.turn_end(O.REAL, O._nodes(a), None), own.end(O.REAL)
        O._pass(be)


def test_what_a_claim_asks_for_is_not_written_a_third_time_either(be):
    be._evictor.set_limits(max_size_bytes=400 * FILE)
    a = CHAINS[0]
    B._prefill(be, a), O._pass(be)
    _taken(be, _kv(be, a)), O._pass(be), _taken(be, _kv(be, a))
    for x, size in ((be._arenas[B.KV_TOTAL], B.KV_TOTAL), (be._arenas[B.Q_TOTAL], B.Q_TOTAL)):
        l3s.request(x, O._slots(be, a, size))
    assert O._pass(be)["written"] == 0


def test_the_switch_takes_it_back_at_once(be, monkeypatch):
    be._evictor.set_limits(max_size_bytes=400 * FILE)
    a = CHAINS[0]
    B._prefill(be, a), O._pass(be)
    _taken(be, _kv(be, a)), O._pass(be), _taken(be, _kv(be, a))
    assert O._pass(be)["written"] == 0 and all(O._may_leave(be, a)[0])
    monkeypatch.setenv("FLLIPER_FORMHP_L3_ROOM", "0")
    assert not any(O._may_leave(be, a)[0]), "now they wait for their copy again"
    assert O._pass(be)["written"] == 16 and _on_disk(be, a) == [True] * 8


def test_a_slot_used_anew_is_a_new_page(be):
    be._evictor.set_limits(max_size_bytes=400 * FILE)
    a = CHAINS[0]
    B._prefill(be, a), O._pass(be)
    _taken(be, _kv(be, a)), O._pass(be), _taken(be, _kv(be, a))
    slots = O._slots(be, a)
    be._arenas[B.Q_TOTAL].free_slots([int(s) for s in O._slots(be, a, B.Q_TOTAL)])
    be._arenas[B.KV_TOTAL].free_slots([int(s) for s in slots])
    for c in CHAINS[1:]:
        B._prefill(be, c)
    last = B._hashes("ff")
    B._prefill(be, last)
    assert set(O._slots(be, last).tolist()) == set(slots.tolist()), "(the arena gives the freed slots again)"
    O._pass(be)
    assert _on_disk(be, last) == [True] * 8
    _taken(be, _kv(be, last)), O._pass(be)
    assert _on_disk(be, last) == [True] * 8, "its first time, whatever happened to the page that lay there before"


# -- the states' share ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
P = _load("test_l3_anchor_policy_1102")


class _Dir:
    """The store of the policy's own tests, with states whose K/V page lies in host RAM alone."""

    def __init__(self, d, n, cap, age):
        now, self.d, self.n = time.time(), d, n
        for j in range(20):
            P._write(d, P._kv(900 + j), P.KV_BYTES, now - 5_000 + j)
        for i in range(n):
            P._write(d, P._st(i), P.ANCHOR_BYTES, now - age + i * 0.01)
        self.ev = ev = P._ev(d)
        ev.max_size_bytes = cap * P.ANCHOR_BYTES
        ev._anchor_book = ap.BOOK
        ev._anchor_alive_l2 = lambda stems: [any(s.startswith(P._h(i)) for i in range(n)) for s in stems]
        for i in range(n):
            ap.BOOK.note(P._h(i), 20000 + i, None, now=now - age + i * 0.01)
            ap.BOOK.bind_stem(P._h(i), P._st(i))
            ap.BOOK.page_gone(P._h(i))                                                   # the cap took the file of its last page

    def left(self):
        return [i for i in range(self.n) if P._exists(self.d, P._st(i))], sum(P._exists(self.d, P._kv(900 + j)) for j in range(20))


@pytest.fixture()
def book(tmp_path):
    t = P._Base("setUp")
    t.setUp()
    yield t.d
    t.doCleanups(), t.tearDown()


@pytest.mark.parametrize("age", [30.0, 300.0])
def test_states_whose_page_lies_in_ram_go_by_the_share(book, age):
    """8 states where the rule allows 5: three of them go, the oldest first, and not a page of K/V in their place."""
    s = _Dir(book, 8, 10, age)
    P._evict_bytes(s.ev, 3 * P.ANCHOR_BYTES)
    assert s.left() == ([3, 4, 5, 6, 7], 20)


def test_a_book_the_scan_does_not_get_through_at_once(book):
    s = _Dir(book, 60, 60, 300.0)
    s.ev._dead_scan_n = 16
    P._evict_bytes(s.ev, 30 * P.ANCHOR_BYTES)
    states, pages = s.left()
    assert pages == 20 and states == list(range(30, 60)), (states, pages)


def test_below_their_share_the_states_stay(book):
    s = _Dir(book, 4, 10, 300.0)
    P._evict_bytes(s.ev, 3 * P.KV_BYTES)
    assert s.left() == ([0, 1, 2, 3], 17)
