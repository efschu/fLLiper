# SPDX-License-Identifier: Apache-2.0
"""FORMHP-KEYS-REST (CPU only): the index keys of a conversation that rests leave the card and are back, byte for byte, before anybody reads them.

The prefix tree, the allocator of the slots, the reservation's ledger of granules and the cap's controller are the real ones; the card is host memory in granules: one without memory reads as 0xFF and must not be written, one
that comes back is zero. Every row a request reads is compared with what its tokens stand for."""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

import math
import random
import re
import threading
import time
import types
from array import array
from pathlib import Path

import pytest
import torch

from flliper.srt import formhp_keys_rest as KR
from flliper.srt import formhp_kv_index_vmm as KI
from flliper.srt import formhp_seat_pages as SP
from flliper.srt.layers.moe import formhp_arena_vmm as AV
from flliper.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from flliper.srt.mem_cache.base_prefix_cache import EvictParams, InsertParams, MatchPrefixParams
from flliper.srt.mem_cache.cache_init_params import CacheInitParams
from flliper.srt.mem_cache.common import evict_from_tree_cache
from flliper.srt.mem_cache.radix_cache import RadixKey
from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType
from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from flliper.srt.pdflip import pp_slot_fidelity as FS

LAYERS, WIDTH, UNIT, GRANULE = 3, 12, 64, 512         # (a unit and layer = 768 bytes: its neighbours share granules)
SRT = Path(KR.__file__).resolve().parent


class Card:
    """The arena behind the ledger: ``have`` = the granules with memory, ``room`` = how many more the driver gives."""

    def __init__(self, size):
        self.buf = torch.full((size,), 0xFF, dtype=torch.uint8)
        self.have, self.room, self.fences = set(), 10 ** 6, 0

    def commit_span(self, off, lo, hi):
        g = lo // GRANULE
        if self.room <= 0:
            raise AV.ArenaCommitRefused("CUDA_ERROR_OUT_OF_MEMORY")
        assert g not in self.have
        self.room -= 1
        self.have.add(g)
        self.buf[lo:hi] = 0
        return hi - lo

    def decommit_span(self, off, lo, hi, after=None):
        self.fences += after is not None
        for g in range(lo // GRANULE, hi // GRANULE):
            self.have.remove(g)
            self.room += 1
        self.buf[lo:hi] = 0xFF
        return hi - lo


class Fields:
    def __init__(self, sizes):
        n = -(-sum(sizes.values()) // GRANULE) * GRANULE
        self.card, self.dev = Card(n), None
        self.ledger = AV.ChunkLedger(self.card, {KI.FIELD: 0}, {KI.FIELD: n}, GRANULE)
        self.claim, self.claim_many, self.committed_bytes = self.ledger.claim, self.ledger.claim_many, self.ledger.committed_bytes

    def release_many(self, spans, fence=None):
        return self.ledger.release_many(spans, fence)

    def tensor(self, field, off, shape, dtype, fill=0):
        return self.card.buf[off:off + shape[0] * shape[1]].view(*shape)

    def close(self):
        pass


class Req:
    def __init__(self, rid, ids):
        self.rid, self.origin_input_ids, self.extra_key, self.prefix_indices = rid, array("q", ids), None, ()


def key_of(ids):
    return RadixKey(array("q", ids))


def written(ids):
    """What the rows of these tokens hold: a value of the token, its place and the layer."""
    t = torch.tensor(ids, dtype=torch.int64)
    p = torch.arange(len(ids))
    return torch.stack([torch.stack([(t * 7 + p * 13 + l * 31 + b * 3) % 251 for b in range(WIDTH)], 1) for l in range(LAYERS)]).to(torch.uint8)


class Rig:
    def __init__(self, monkeypatch, rows=1028, air=0, inline=True):
        monkeypatch.setattr(KI, "UNIT_ROWS", UNIT)
        monkeypatch.setattr(KI, "wanted", lambda: True)
        for k, v in (("CHUNK_ROWS", 2 * UNIT), ("AIR_TOKENS", air), ("EVAL_TICKS", 1), ("SHRINK_EVALS", 1), ("CENSUS_TICKS", 1), ("STALE_PATH", 0), ("LOW_FIRST_EVERY", 1)):
            monkeypatch.setenv(f"FLLIPER_FORMHP_KVINDEX_{k}", str(v))
        monkeypatch.setattr(FS, "formhp_host_alone", lambda tree: True)
        monkeypatch.setattr(AV, "open_fields", lambda dev, sizes, log=print, **kw: (Fields(sizes), ""))
        self.bufs = KI.alloc_index_buffers("cpu", LAYERS, rows, WIDTH, torch.uint8)
        self.arena, self.card = KI.arena(), KI.arena().vf.card
        pool = types.SimpleNamespace(index_k_buffer_pool=self.bufs)
        self.alloc = TokenToKVPoolAllocator(size=rows - 4, dtype=torch.bfloat16, device="cpu", kvcache=pool, need_sort=False)
        self.tree = UnifiedRadixCache(params=CacheInitParams(
            req_to_token_pool=None, token_to_kv_pool_allocator=self.alloc, page_size=1, disable=False, sliding_window_size=None, tree_components=(ComponentType.FULL,), enable_kv_cache_events=False,
            eviction_policy="lru", is_eagle=False))
        self.sched = types.SimpleNamespace(token_to_kv_pool_allocator=self.alloc, tree_cache=self.tree, waiting_queue=[], running_batch=types.SimpleNamespace(reqs=[]), max_running_requests=4, chunked_req=None,
                                           _formhp_solo=True, last_batch=None)
        KI.tick(self.sched)
        KR.scheduler_tick(self.sched)
        self.rt = KR.runtime()
        self.now, self.free, self.lent = 0.0, None, 0
        self.rt.clock, self.rt.free_mib, self.rt.lent = (lambda: self.now), (lambda: self.free), (lambda: self.lent)
        if inline:
            self.rt._submit = lambda job: job()
        self.open = {}

    def backed(self, rows):
        for l in range(LAYERS):
            a = (l * self.arena.rows + rows) * WIDTH
            if not {int(x) for x in torch.unique(torch.cat([a // GRANULE, (a + WIDTH - 1) // GRANULE]))} <= self.card.have:
                return False
        return True

    def arrive(self, rid, ids):
        r = Req(rid, list(ids))
        self.sched.waiting_queue.append(r)
        return r

    def admit(self, r):
        """What the scheduler does with a request that waits: its keys, its match, the lock, the slots of the rest, the pass."""
        self.tick(0.0)                                                          # (the cap grows for who waits)
        if r not in self.sched.waiting_queue or r.rid in KR.admission(self.sched):
            return False
        ids = r.origin_input_ids
        m = self.tree.match_prefix(MatchPrefixParams(key=key_of(ids[:-1])))
        have = m.device_indices.reshape(-1).to(torch.int64)
        self.tree.inc_lock_ref(m.last_device_node)
        n = len(ids) - int(have.numel())
        evict_from_tree_cache(self.tree, n)
        new = self.alloc.alloc(n)
        assert new is not None, "no slots"
        self.sched.waiting_queue.remove(r)
        self.sched.running_batch.reqs.append(r)
        self.open[r.rid] = [r, m.last_device_node, have, new.to(torch.int64)]
        want = written(ids)
        assert self.backed(have), "a prefix is read that has no memory"
        for l in range(LAYERS):
            assert torch.equal(self.bufs[l][have], want[l][: have.numel()]), "a prefix that is not what was written"
        self.write(r.rid, len(ids) - n)
        return True

    def write(self, rid, at):
        r, _node, _have, new = self.open[rid]
        assert self.backed(new), "a row is written that has no memory"
        want = written(r.origin_input_ids)[:, at:]
        for l in range(LAYERS):
            self.bufs[l][new[-want.shape[1]:]] = want[l]

    def say(self, rid, ids):
        """The request answers: more tokens."""
        o = self.open[rid]
        new = self.alloc.alloc(len(ids))
        assert new is not None
        at = len(o[0].origin_input_ids)
        o[0].origin_input_ids = o[0].origin_input_ids + array("q", ids)
        o[3] = torch.cat([o[3], new.to(torch.int64)])
        self.write(rid, at)

    def end(self, rid, insert=True):
        r, node, have, new = self.open.pop(rid)
        if insert:
            self.tree.insert(InsertParams(key=key_of(r.origin_input_ids), value=torch.cat([have, new]), prev_prefix_len=int(have.numel())))
        else:
            self.alloc.free(new)
        self.tree.dec_lock_ref(node)
        self.sched.running_batch.reqs.remove(r)

    def tick(self, dt=1.0):
        self.now += dt
        self.tree.uniform_avail_floor, self.tree.uniform_admitted_since_floor = self.alloc.available_size(), 0      # (what the scheduler publishes at the beginning of an iteration, also where it is alone)
        KI.tick(self.sched)
        KR.scheduler_tick(self.sched)

    def talk(self, rid, ids, more=()):
        assert self.admit(self.arrive(rid, ids))
        if more:
            self.say(rid, more)
        self.end(rid)
        return list(ids) + list(more)

    def check(self):
        """Every slot is in exactly one place, what is free can be written, the lend counts what is really gone."""
        rt, a = self.rt, self.alloc
        rt.drain()
        free = torch.cat([a.free_pages.to(torch.int64), a.release_pages.to(torch.int64)])
        live, stack = [], list(self.tree.root_node.children.values())
        while stack:
            n = stack.pop()
            stack.extend(n.children.values())
            live.append(n.component_data[ComponentType.FULL].value.reshape(-1).to(torch.int64))
        mine = [x[3] for x in self.open.values()]
        top = getattr(a, KI.CAP_ATTR, None)
        above = torch.arange((a.size if top is None or top.cap is None else top.cap) + 1, a.size + 1)
        every = torch.cat([free, rt.held.to(torch.int64), above, *live, *mine])
        assert torch.equal(torch.sort(every).values, torch.arange(1, a.size + 1)), "a slot twice, or lost"
        assert a.residency_withheld_slots == int(above.numel()) + int(rt.held.numel())
        assert self.backed(free) and all(self.backed(x) for x in mine)
        assert set(self.arena.off) == set(rt.units) and rt.mask.nonzero().flatten().tolist() == sorted(rt.units)
        rows = torch.cat([torch.arange(*self.arena.unit_span(k)) for k in rt.units] or [free[:0]])
        assert int(torch.isin(rt.held, rows).sum()) == int(rt.held.numel())
        for k, u in rt.units.items():
            lo, hi = self.arena.unit_span(k)
            assert u.live == sum(int(((v >= lo) & (v < hi)).sum()) for v in live) and u.live + u.free == hi - lo


@pytest.fixture(autouse=True)
def _fresh():
    KI.reset_for_tests()
    KR.reset_for_tests()
    yield
    KI.reset_for_tests()
    KR.reset_for_tests()


def words(seed, n):
    r = random.Random(seed)
    return [r.randrange(1, 200) for _ in range(n)]


def test_a_conversation_rests_while_another_computes_and_is_back_before_it_is_read(monkeypatch):
    rig = Rig(monkeypatch)
    a = rig.talk("a", words(1, 300))
    for _ in range(5):
        rig.tick()
    assert not rig.rt.units and not rig.arena.off                               # nobody else computes: it keeps its keys
    had, idle = len(rig.card.have), KI.idle_mib_for_lend()
    b = rig.arrive("b", words(2, 100))
    assert rig.admit(b)
    rig.check()
    gone = sorted(rig.rt.units)
    assert gone and 0 not in gone and len(rig.card.have) < had                  # .. now its whole units are gone, all but the first
    assert KI.idle_mib_for_lend() > idle and rig.rt.ram_bytes() > 0
    assert rig.card.fences == 0                                                 # (no fence without a card)
    rig.tick()
    rig.end("b")
    a = rig.talk("a2", a + words(3, 5))                                         # (:meth:`Rig.admit` compares every row it reads)
    rig.check()
    assert rig.rt.count["late"] == 0 and rig.rt.count["differs"] == 0 and rig.rt.count["woken"] >= len(gone)
    assert not set(gone) & set(rig.rt.units)


def test_a_prompt_longer_than_what_is_free_sends_the_others_to_rest_as_well(monkeypatch):
    rig = Rig(monkeypatch)
    rig.talk("a", words(1, 300))
    monkeypatch.setattr(KI.IndexArena, "prepare", lambda self, rows: "running")  # (the pages for more ids are not laid yet)
    assert rig.admit(rig.arrive("b", words(2, 200)))
    assert sorted(rig.rt.units) == [1, 2, 3] and rig.rt.held.numel() == 0
    rig.check()


def test_who_waits_keeps_the_free_rows_and_nobody_is_evicted_for_them(monkeypatch):
    rig = Rig(monkeypatch)
    rig.talk("a", words(1, 300))                                                # .. its last unit has 19 free rows, and the pool offers what "b" needs and no more
    assert rig.admit(rig.arrive("b", words(2, 100)))
    assert int(rig.tree.match_prefix(MatchPrefixParams(key=key_of(words(1, 300)))).device_indices.numel()) == 300
    assert len(rig.rt.units) == 3 and rig.rt.held.numel() == 0
    rig.check()


def test_the_only_conversation_never_leaves_the_card(monkeypatch):
    rig = Rig(monkeypatch)
    ids = words(5, 200)
    for turn in range(6):
        ids = rig.talk(f"t{turn}", ids + words(100 + turn, 20), words(200 + turn, 11))
        rig.tick()
        rig.check()
    assert rig.rt.count["rested"] == 0 and rig.rt.count["woken"] == 0


def test_a_file_holds_it_up_while_the_server_runs(monkeypatch, tmp_path):
    hold = tmp_path / "hold"
    monkeypatch.setenv(KR.HOLD_ENV, str(hold))
    rig = Rig(monkeypatch)
    a = rig.talk("a", words(1, 300))
    assert rig.admit(rig.arrive("b", words(2, 100))) and rig.rt.units
    hold.touch()
    rig.free, rig.lent = 0.0, 7
    rig.tick(2.0)
    assert rig.rt.units and rig.arena.off_wanted                                 # they come back when there is room
    rig.free = 1e6
    rig.tick()
    rig.check()
    assert not rig.rt.units
    rig.end("b")
    rig.talk("c", words(3, 50))
    rig.tick()
    assert not rig.rt.units
    hold.unlink()
    rig.now += 2.0
    assert rig.admit(rig.arrive("d", words(4, 50))) and rig.rt.units
    rig.end("d")
    rig.talk("a2", a + [9])
    rig.check()


def test_what_is_held_stays_and_rests_when_it_is_let_go(monkeypatch):
    rig = Rig(monkeypatch)
    a = rig.talk("a", words(1, 300))
    node = rig.tree.match_prefix(MatchPrefixParams(key=key_of(a))).last_device_node
    rig.tree.inc_lock_ref(node)                                                 # the disk tier writes it
    assert rig.admit(rig.arrive("b", words(2, 100)))
    rig.tick()
    assert not rig.rt.units
    rig.tree.dec_lock_ref(node)
    rig.tick()
    rig.check()
    assert rig.rt.units
    rig.tree.inc_lock_ref(node)                                                 # somebody nobody announced: fetched, and counted
    assert not rig.rt.units and rig.rt.count["late"] == 1
    rows = rig.tree.match_prefix(MatchPrefixParams(key=key_of(a))).device_indices
    assert all(torch.equal(rig.bufs[l][rows], written(a)[l]) for l in range(LAYERS))


def told_the_lend(rig):
    """Is what the lend takes off its 643 free MiB what is on its way: the units at rest somebody waits for, and what the pool grows by meanwhile? -> the former, in units."""
    from flliper.srt import formhp_lend_rows as LR

    a = rig.arena
    grows = max(0, a.wanted - a.mapped)
    assert a.coming_bytes() == (grows + a.off_wanted * UNIT) * WIDTH * LAYERS and a.idle_bytes() + a.coming_bytes() == a.released_bytes()
    assert LR.free_for_rows_mib() == pytest.approx(643.0 - a.coming_bytes() / KR.MIB, abs=1e-9) and LR.driver_free_mib() == 643.0
    return a.off_wanted


@pytest.fixture
def lend_sees(monkeypatch):
    """The driver's word for whoever lends rows: 643 MiB, and no seat waits for pages."""
    from flliper.srt import formhp_lend_rows as LR

    monkeypatch.setattr(LR, "driver_free_mib", lambda: 643.0)
    monkeypatch.setattr(LR, "_seats_coming_mib", lambda: 0.0)


def beside_an_answer(rig):
    """Two conversations, and the second goes on: its answer is being written. -> the first one's words, whose keys rest."""
    a = rig.talk("a", words(1, 300))
    b = rig.talk("b", words(2, 100))
    assert rig.admit(rig.arrive("b2", b + [8])) and rig.rt.units and rig.rt.owner.others()
    return a


def test_a_request_waits_until_the_lend_has_given_the_room_back(monkeypatch):
    rig = Rig(monkeypatch)
    a = beside_an_answer(rig)
    rig.free, rig.lent = KR.NEAR_MIB, 7
    r = rig.arrive("a2", a + [9])
    assert not rig.admit(r) and 0 < rig.arena.off_wanted <= len(rig.rt.units)
    n = rig.arena.off_wanted
    wanted = KI.idle_mib_for_lend()
    rig.arena.off_wanted = 0
    assert KI.idle_mib_for_lend() > wanted                                       # what he waits for is no room for experts
    rig.arena.off_wanted, epoch = n, KR.hold_epoch()
    rig.tick(0.01)
    assert KR.hold_epoch() == epoch and not rig.admit(r)                         # still no room
    rig.free += 1.0
    rig.tick(0.01)
    assert KR.hold_epoch() > epoch and rig.arena.off_wanted == 0 and rig.admit(r)
    rig.check()
    assert rig.rt.count["late"] == 0


def test_a_request_does_not_wait_for_ever(monkeypatch, caplog):
    """The lend gives nothing back, and an answer is being written: a fixed number of seconds, then what the driver has. MUTANT (as long as less stays free than the answer may take): it waits as long as somebody writes."""
    caplog.set_level("INFO")
    rig = Rig(monkeypatch)
    a = beside_an_answer(rig)
    rig.free, rig.lent = 0.0, 7
    r = rig.arrive("a2", a + [9])
    while rig.now - rig.rt.waits.get("a2", rig.now) < KR.MOST_S - 0.1:
        assert not rig.admit(r)
        rig.now += 0.1
    assert rig.rt.count["tight"] == 0 and "TIGHT" not in caplog.text
    room, rig.card.room = rig.card.room, 0
    rig.now += 0.2
    assert not rig.admit(r) and rig.rt.units                                     # the driver itself has none: nothing is half done
    rig.card.room = room
    assert rig.admit(r) and rig.rt.count["tight"] >= 1 and "TIGHT" in caplog.text
    rig.check()


@pytest.mark.parametrize("needs, free, seconds", [(None, 399.0, KR.MOST_S), (100.0, 101.0, KR.HOLD_S), (100.0, 99.0, KR.MOST_S), (900.0, 399.0, KR.MOST_S)],
                         ids=["not known: the hard line", "what it may take stays", "it would be short", "never more than the hard line"])
def test_what_an_answer_may_still_take_stays_free_beside_it(monkeypatch, needs, free, seconds):
    """The 422B, 643 MiB free and 552 of keys: half a second, and 91 were left for whoever writes. MUTANT (after HOLD_S whatever the driver has): all four are let in then."""
    rig = Rig(monkeypatch)
    a = beside_an_answer(rig)
    rig.rt.needs, rig.free, rig.lent = (lambda: needs), free, 7
    r, t0 = rig.arrive("a2", a + [9]), rig.now
    while not rig.admit(r):
        assert rig.arena.off_wanted, "the lend knows of it meanwhile"
        rig.now += 0.05
        assert rig.now - t0 < KR.MOST_S + 1.0
    assert seconds <= rig.now - t0 <= seconds + 0.11 and rig.rt.count["tight"] == (seconds == KR.MOST_S)
    rig.check()


def test_where_nobody_is_answered_nobody_waits_for_the_lend(monkeypatch):
    """Nothing else takes memory, and in front of the pass the lent rows make room. MUTANT (the lend is waited for all the same): half a second at every question behind a long conversation."""
    rig = Rig(monkeypatch)
    a = rig.talk("a", words(1, 300))
    rig.talk("b", words(2, 100))
    rig.free, rig.lent = 1.0, 7
    assert rig.rt.units and not rig.rt.owner.others() and rig.admit(rig.arrive("a2", a + [9]))
    assert rig.rt.count["waited"] == 0 and rig.rt.count["tight"] == 0 and rig.arena.off_wanted == 0
    rig.check()


def test_the_keys_somebody_waits_for_are_told_to_the_lend(monkeypatch, lend_sees):
    """What is idle and what is on its way are together all that has no memory, whoever waits, and the driver's free bytes are less what is on its way: where the lend asks, not where the keys ask for themselves."""
    rig = Rig(monkeypatch)
    a = beside_an_answer(rig)
    assert told_the_lend(rig) == 0
    rig.free, rig.lent = KR.NEAR_MIB, 7
    r = rig.arrive("a2", a + [9])
    assert not rig.admit(r) and told_the_lend(rig) > 0
    rig.free = 1e6
    rig.tick(0.01)
    assert rig.admit(r) and told_the_lend(rig) == 0
    rig.check()


def test_the_rows_the_pool_is_to_grow_by_are_told_to_the_lend(monkeypatch, lend_sees):
    """The pool wants more rows than have memory, and the page thread lays them in a moment. MUTANT (what rests alone): they are neither idle nor off the free bytes, and experts are lent the room they are about to take."""
    from flliper.srt import formhp_lend_rows as LR

    rig = Rig(monkeypatch)
    rig.talk("a", words(1, 60))
    arena = rig.arena
    if arena._job is not None:
        arena._job["done"].wait(5.0)
    assert arena.mapped + 2 * UNIT <= arena.rows
    seen = []
    for wanted in (arena.mapped, arena.mapped + 2 * UNIT, arena.rows, arena.mapped):
        arena.wanted = wanted
        assert told_the_lend(rig) == 0
        seen.append(LR.free_for_rows_mib())
    assert seen[0] == seen[3] == 643.0 > seen[1] > seen[2]


@pytest.mark.parametrize("others", [False, True], ids=["nobody else waits", "somebody with less waits on"])
def test_who_is_aborted_while_he_waits_is_off_the_lends_reckoning(monkeypatch, lend_sees, others):
    """His client has hung up. MUTANT (the most anybody has asked for stays until nobody waits): the lend does without the room of a long conversation as long as a short one waits."""
    rig = Rig(monkeypatch)
    long, short = rig.talk("a", words(1, 400)), rig.talk("c", words(3, 70))
    b = rig.talk("b", words(2, 100))
    assert rig.admit(rig.arrive("b2", b + [8])) and rig.rt.owner.others()
    rig.free, rig.lent = 0.0, 7
    r = rig.arrive("a2", long + [9])
    assert not rig.admit(r)
    most = told_the_lend(rig)
    assert most > 1
    if others:
        q = rig.arrive("c2", short + [9])
        assert not rig.admit(q) and set(rig.rt.waits) == {"a2", "c2"} and told_the_lend(rig) == most
    rig.sched.waiting_queue.remove(r)
    rig.tick(0.01)
    if not others:
        assert not rig.rt.waits and told_the_lend(rig) == 0
    else:
        assert set(rig.rt.waits) == {"c2"} and 0 < told_the_lend(rig) < most
        rig.free = 1e6
        rig.tick(0.01)
        assert rig.admit(q) and told_the_lend(rig) == 0
    rig.check()


def test_a_large_way_back_is_always_in_the_log(monkeypatch, caplog):
    """MUTANT (as the other lines: the first ones, then one in 64): the memory falls by half a gigabyte and nobody can say why."""
    caplog.set_level("INFO")
    rig = Rig(monkeypatch)
    a, b = rig.talk("a", words(1, 200)), rig.talk("b", words(2, 200))
    rig.free, rig.rt._said = 1e6, 1000
    lines = lambda: [r.getMessage() for r in caplog.records if " BACK " in r.getMessage()]  # noqa: E731
    a = rig.talk("a2", a + [9])
    assert rig.rt.count["woken"] and not lines(), "a small one says nothing"
    monkeypatch.setattr(KR, "SAY_MIB", 0.0)
    for n in range(3):
        b, a = rig.talk(f"b{n}", b + [n]), rig.talk(f"a{n}", a + [n])
    assert len(lines()) >= 6 and "1000000 MiB of the card were free in front of it" in lines()[0] and "nobody is being answered" in lines()[0]
    rig.check()




def test_who_reads_without_asking_first_gets_room_from_the_experts(monkeypatch):
    """(Nothing of it goes to torch in between: there is no card here, formhp_vram_mapper.trim says so.)"""
    rig = Rig(monkeypatch)
    a = rig.talk("a", words(1, 300))
    rig.talk("b", words(2, 100))
    node = rig.tree.match_prefix(MatchPrefixParams(key=key_of(a))).last_device_node
    room, rig.card.room, asked = rig.card.room, 0, []

    def give(mib):
        asked.append(mib)
        rig.card.room = room

    rig.rt.make_room = give
    rig.tree.inc_lock_ref(node)
    assert len(asked) == 1 and asked[0] > 0 and rig.rt.count["late"] == 1
    rig.check()


def owned(rig, kept=2000.0, free=2000.0, lent=7, level=1.0):
    """A card whose owner keeps ``kept`` MiB, all of it free and nothing beside it; ``lent`` levels that go when the test says so."""
    rig.rt.owner.reserve, rig.rt.owner.level_mib, rig.free, rig.lent = (lambda: kept), (lambda: level), free, lent
    rig.rt.owner.others = lambda: bool(rig.sched.running_batch.reqs)
    rig.low = free
    return rig


def turn(rig, r, dt=0.1):
    """One round of the scheduler for a request that waits. -> is he in"""
    KR.scheduler_tick(rig.sched)
    done = r in rig.sched.waiting_queue and rig.admit(r)                         # (in the queue still: a refusal takes it out)
    rig.now += dt
    return done


@pytest.fixture
def told(monkeypatch):
    """What the scheduler answers a request it takes out of the queue: (rid, status, text)."""
    from flliper.srt import formhp_kv_elastic as KE

    out = []

    def abort(sched, req, status, message):
        out.append((req.rid, int(status), message))
        sched.waiting_queue.remove(req)

    monkeypatch.setattr(KE, "_abort_waiting", abort)
    return out


def test_what_the_owner_of_the_card_keeps_is_not_taken_while_rows_are_lent(monkeypatch, told):
    rig = Rig(monkeypatch)
    a = rig.talk("a", words(1, 300))
    assert rig.admit(rig.arrive("b", words(2, 100)))                             # (it goes on answering)
    owned(rig, lent=70)
    r, levels = rig.arrive("a2", a + [9]), []
    for _ in range(300):
        assert not turn(rig, r)                                                  # half a minute, and as long as somebody answers
        levels.append(KR.most_levels())
    need = rig.rt.unit_bytes(rig.rt.paths["a2"] & set(rig.arena.off)) / KR.MIB
    assert levels[0] is None and set(levels) == {None, 70 - math.ceil(need)} and levels[-1] is not None and not told      # said once, as many as are missing
    rig.free = 2400.0
    assert turn(rig, r) and KR.most_levels() is None
    rig.check()


@pytest.mark.parametrize("lent", [0, 7], ids=["nothing is lent", "experts do not go"])
def test_who_does_not_fit_though_nobody_else_is_served_is_refused_with_what_is_missing(monkeypatch, told, lent, caplog):
    """MUTANTS (it is taken from the owner's part; it waits for ever). While another answer runs he waits, whatever is lent."""
    rig = Rig(monkeypatch)
    a = rig.talk("a", words(1, 300))
    assert rig.admit(rig.arrive("b", words(2, 100)))
    owned(rig, lent=lent)
    r = rig.arrive("a2", a + [9])
    for _ in range(1200):                                                        # two minutes
        assert not turn(rig, r)
    assert not told and rig.rt.units
    rig.end("b")
    t0 = rig.now
    while not told:
        assert not turn(rig, r) and rig.now - t0 < 30.0
    (rid, status, text), = told
    assert rid == "a2" and status == 503 and SP.GIVE_UP_S <= rig.now - t0 <= 2 * SP.GIVE_UP_S + 2.0
    assert "MiB are missing beside the 2000 MiB" in text and "RESERVE_MIB=1999 instead of 2000" in text
    assert bool([x for x in caplog.records if "did not go for a conversation" in x.getMessage()]) == bool(lent)
    assert not rig.rt.waits and not rig.rt.ends and KR.most_levels() is None
    KR.scheduler_tick(rig.sched), KR.scheduler_tick(rig.sched)
    assert rig.arena.off_wanted == 0, "the lend has back what he had asked for"
    rig.rt.owner.reserve = lambda: 0.0                                           # (the server goes on, for the next one there is room)
    rig.free = 1e6
    assert turn(rig, rig.arrive("a3", a + [9]))
    rig.check()


def test_a_card_that_refuses_without_an_owner_ends_so_as_well(monkeypatch, told):
    rig = Rig(monkeypatch)
    a = rig.talk("a", words(1, 300))
    rig.talk("b", words(2, 100))
    owned(rig, kept=0.0, free=1.0, lent=0)
    room, rig.card.room = rig.card.room, 0
    r = rig.arrive("a2", a + [9])
    for _ in range(200):
        if told:
            break
        assert not turn(rig, r)
    assert len(told) == 1 and "RESERVE_MIB" not in told[0][2]
    rig.card.room = room
    rig.check()


def test_the_keys_of_others_who_wait_leave_before_one_is_refused(monkeypatch, told):
    """Two conversations wait with their keys on the card or on their way. For the first one the other's are only in the way: they go before he hears that he does not fit."""
    rig = Rig(monkeypatch)
    a, b = rig.talk("a", words(1, 300)), rig.talk("b", words(2, 300))
    KR.admission(rig.sched)
    assert rig.rt.units and not any(rig.rt.paths.values())
    rb = rig.arrive("b2", b + [9])
    KR.admission(rig.sched)
    here = set(rig.rt.paths["b2"])
    assert here and not here & set(rig.rt.units), "b's keys are on the card, and stay while he waits"
    ra = rig.arrive("a2", a + [9])
    rig.sched.waiting_queue[:] = [ra, rb]
    free = lambda: 2000.0 + (rig.rt.unit_bytes(rig.arena.off) - rig.rt.unit_bytes(base)) / KR.MIB  # noqa: E731
    base = set(rig.arena.off)
    owned(rig, lent=0)
    rig.rt.free_mib = lambda: free()
    for _ in range(300):
        assert free() >= 2000.0 - 1e-9
        KR.scheduler_tick(rig.sched)
        if rig.admit(ra):
            break
        rig.now += 0.1
    assert ra not in rig.sched.waiting_queue and not told
    rig.end("a2")
    for _ in range(300):
        KR.scheduler_tick(rig.sched)
        if rig.admit(rb):
            break
        rig.now += 0.1
    assert rb not in rig.sched.waiting_queue and not told
    rig.check()


def test_a_pool_that_would_grow_into_the_owners_part_is_full(monkeypatch):
    """An answer grows, a prompt comes: the pool does what it does on a smaller card. A kept prefix goes; is there none, the allocation is refused as ever."""
    rig = Rig(monkeypatch)
    monkeypatch.setattr(KI, "_CLOCK", lambda: rig.now)
    from flliper.srt import formhp_vram_rest, formhp_lend_rows
    from flliper.srt import formhp_seat_pages as SPG

    a = rig.talk("a", words(1, 200))
    free = [2000.0]
    monkeypatch.setattr(formhp_vram_rest, "user_reserve_mib", lambda: 2000.0)
    monkeypatch.setattr(formhp_lend_rows, "driver_free_mib", lambda: free[0])
    levels = [9]
    KI._owner().lent, KI._owner().giving = (lambda: levels[0]), (lambda: False)
    mapped = rig.arena.mapped
    assert not rig.admit(rig.arrive("b", words(2, 100))) or rig.arena.mapped == mapped
    rig.alloc.alloc(max(0, rig.alloc.available_size()))
    assert rig.alloc.alloc(400) is None and rig.arena.mapped == mapped, "no row has taken anything of the owner's part"
    KI.tick(rig.sched)
    assert KI.most_levels() is not None and KI.most_levels() < 9, "and experts are asked to go for it"
    free[0] = 5000.0                                                             # they have gone
    assert rig.alloc.alloc(400) is not None and rig.arena.mapped > mapped
    KI.tick(rig.sched)
    assert KI.most_levels() is None


@pytest.mark.parametrize("kept, lent", [(2000.0, 0), (2000.0, 9), (0.0, 0)], ids=["reserved, nothing lent", "reserved, experts do not go", "nothing reserved, the card is full"])
def test_a_new_prompt_that_does_not_fit_is_refused_when_nobody_else_is_served(monkeypatch, told, kept, lent):
    """A long prompt nobody has asked before: nothing of it rests, its rows are the pool's to grow by. MUTANT (nobody ends it): it waits for ever, and with it whoever comes behind."""
    from flliper.srt import formhp_lend_rows, formhp_vram_rest

    rig = Rig(monkeypatch)
    monkeypatch.setattr(formhp_vram_rest, "user_reserve_mib", lambda: kept)
    free = [kept]
    monkeypatch.setattr(formhp_lend_rows, "driver_free_mib", lambda: free[0])
    monkeypatch.setattr(KI, "_CLOCK", lambda: rig.now)
    KI._owner().lent, KI._owner().giving = (lambda: lent), (lambda: False)
    if not kept:
        room, rig.card.room = rig.card.room, 0
    assert rig.admit(rig.arrive("b", words(2, 60)))
    long = rig.arrive("long", words(3, 700))

    def look(n):
        for _ in range(n):
            KI.tick(rig.sched)
            job = rig.arena._job
            if job is not None:
                job["done"].wait(5.0)
            rig.now += 0.1

    look(600)
    assert not told and long in rig.sched.waiting_queue, "a minute, and as long as somebody answers"
    rig.end("b")
    t0 = rig.now
    while not told:
        look(1)
        assert rig.now - t0 < 30.0
    (rid, status, text), = told
    assert rid == "long" and status == 503 and rig.now - t0 >= SP.GIVE_UP_S and "MiB are missing" in text and ("instead of 2000" in text) == bool(kept)
    short = rig.arrive("short", words(4, 30))
    look(100)
    assert len(told) == 1 and rig.admit(short), "who fits is served"
    free[0] = 1e6
    if not kept:
        rig.card.room = room
    again = rig.arrive("again", words(3, 700))
    look(5)
    assert len(told) == 1 and rig.arena.mapped >= 700 and rig.admit(again)


class OwnedCard:
    """The card's memory as it is: what rests is free, what is laid is not, a level of experts that goes leaves its room. ``free() >= kept`` has to hold whatever is asked for."""

    def __init__(self, rig, monkeypatch, kept=2000.0, lent=0, goes=True):
        from flliper.srt import formhp_lend_rows, formhp_vram_rest

        self.rig, self.kept, self.lent, self.lent0, self.goes = rig, kept, lent, lent, goes
        self.unit = rig.rt.unit_bytes([1]) / KR.MIB
        self.level, self.mapped0, self.off0, self.low = self.unit / 2, rig.arena.mapped, rig.rt.unit_bytes(rig.arena.off), kept
        monkeypatch.setattr(formhp_vram_rest, "user_reserve_mib", lambda: kept)
        monkeypatch.setattr(formhp_lend_rows, "driver_free_mib", self.free)
        monkeypatch.setattr(KI, "_CLOCK", lambda: rig.now)
        for part in (rig.rt.owner, KI._owner()):
            part.reserve, part.level_mib, part.lent, part.giving = (lambda: kept), (lambda: self.level), (lambda: self.lent), (lambda: False)
        rig.rt.owner.others = lambda: bool(rig.sched.running_batch.reqs)
        rig.rt.lent, rig.rt.free_mib = (lambda: self.lent), self.free
        rig.rt.make_room = lambda mib: self.go(self.lent - math.ceil(max(0.0, mib - self.free()) / self.level))

    def free(self):
        laid = (self.rig.arena.mapped - self.mapped0) * WIDTH * LAYERS / KR.MIB
        self.now = self.kept + (self.rig.rt.unit_bytes(self.rig.arena.off) / KR.MIB - self.off0 / KR.MIB) - laid + (self.lent0 - self.lent) * self.level
        self.low = min(self.low, self.now)
        return self.now

    def go(self, levels):
        if self.goes:
            self.lent = max(0, min(self.lent, int(levels)))

    def round(self):
        """A round of the server: the pool, the keys, the lend."""
        KI.tick(self.rig.sched)
        job = self.rig.arena._job
        if job is not None:
            job["done"].wait(5.0)
        KR.scheduler_tick(self.rig.sched)
        for m in (KR.most_levels(), KI.most_levels()):
            if m is not None:
                self.go(m)
        assert self.free() >= self.kept - 1e-6, "somebody has taken of the owner's part"
        self.rig.now += 0.1


def at_rest(rig, n=400):
    """A conversation is over and its keys are in host RAM, while another one answers. -> its text"""
    a = rig.talk("a", words(1, n))
    assert rig.admit(rig.arrive("s", words(2, 20)))
    for _ in range(5):
        KR.scheduler_tick(rig.sched)
        rig.now += 1.0
    assert sum(u.live for u in rig.rt.units.values()) >= n - 2 * UNIT, "it rests"
    return a


@pytest.mark.parametrize("goes", [True, False], ids=["experts go", "experts do not go"])
def test_a_new_prompt_beside_a_conversation_at_rest(monkeypatch, told, goes):
    """The rows of a conversation at rest are counted as the pool's: it can be evicted. They have no memory, and beside the owner's part there is none for them. MUTANT (counted, and let in on them): the pool has no row for a
    prompt that is in already, and the server ends."""
    rig = Rig(monkeypatch)
    at_rest(rig)
    card = OwnedCard(rig, monkeypatch, lent=40, goes=goes)
    here = rig.arena.mapped - rig.arena.off_rows()
    assert here < rig.arena.mapped
    n = rig.arrive("n", words(3, min(here + 100, rig.arena.mapped - 8)))
    for k in range(300):
        card.round()
        if n in rig.sched.waiting_queue and rig.admit(n):                        # (``admit`` asserts that the pool gives what the admission has promised)
            break
        assert not told
    assert (n not in rig.sched.waiting_queue) is goes, "half a minute beside an answer that is written"
    if goes:
        assert 0 < card.lent < 40 and card.low >= card.kept - 1e-6
        rig.check()
        return
    rig.end("s")
    t0 = rig.now
    while not told:
        card.round()
        assert not (n in rig.sched.waiting_queue and rig.admit(n)) and rig.now - t0 < 30.0, "he does not wait for ever"
    assert told[0][:2] == ("n", 503) and "RESERVE_MIB" in told[0][2] and rig.rt.count["late"] == 0
    short = rig.arrive("short", words(4, 30))
    for _ in range(20):
        card.round()
        if short not in rig.sched.waiting_queue or rig.admit(short):
            break
    assert short not in rig.sched.waiting_queue and len(told) == 1, "the server goes on"
    rig.check()


@pytest.mark.parametrize("room", [False, True], ids=["no room", "there is room by now"])
def test_rows_at_rest_are_no_rows_for_a_new_prompt(monkeypatch, told, room):
    """The pool's own word, whatever the keys' side has seen: a prompt longer than the rows that have memory, shorter than all of them, and nobody runs. MUTANT (held against all the rows): it "fits", and waits for ever."""
    rig = Rig(monkeypatch)
    at_rest(rig)
    rig.end("s")
    OwnedCard(rig, monkeypatch, kept=0.0 if room else 2000.0, lent=0)
    if room:
        from flliper.srt import formhp_lend_rows

        monkeypatch.setattr(formhp_lend_rows, "driver_free_mib", lambda: 5000.0)      # (nobody keeps anything, and the driver has plenty: whatever holds the pool up, it is not the room)
    here = rig.arena.mapped - rig.arena.off_rows()
    rig.arrive("n", words(3, (here + rig.arena.mapped) // 2))
    rig.arena.wanted = rig.arena.mapped + UNIT
    for _ in range(12):
        KI._tell_the_lend(rig.arena, rig.sched)
        rig.now += 1.0
    assert bool(told) is not room, told


def test_a_new_prompt_does_not_fetch_who_rests_where_the_pool_can_grow(monkeypatch):
    """The owner keeps his part and there is room beside it. MUTANT (whoever rests comes back first): a third of a second for keys nobody reads."""
    rig = Rig(monkeypatch)
    at_rest(rig)
    card = OwnedCard(rig, monkeypatch, lent=0)
    monkeypatch.setattr(card, "off0", card.off0 - 900 * KR.MIB)                  # (900 MiB beside the owner's part)
    n, woken, mapped = rig.arrive("n", words(3, rig.rt.rows_here() + 50)), rig.rt.count["woken"], rig.arena.mapped
    assert rig.admit(n) and rig.rt.count["late"] == 0 and card.free() >= card.kept
    assert rig.arena.mapped > mapped or rig.rt.count["woken"] - woken <= 1
    rig.check()


def test_two_prompts_are_not_let_in_on_the_same_rows(monkeypatch, told):
    """MUTANT (each is looked at by itself): there are rows for one, and both are in."""
    rig = Rig(monkeypatch)
    at_rest(rig)
    card = OwnedCard(rig, monkeypatch, lent=0)
    n = rig.rt.rows_here() * 2 // 3
    x, y = rig.arrive("x", words(3, n)), rig.arrive("y", words(5, n))
    out = KR.admission(rig.sched)
    assert "x" not in out and "y" in out
    assert rig.admit(x) and not rig.admit(y) and card.free() >= card.kept - 1e-6


def test_what_a_new_prompt_needs_does_not_rest_where_memory_does_not_come_back(monkeypatch):
    """MUTANT (it rests as ever): its rows are what the next prompt is written to when it is evicted."""
    rig = Rig(monkeypatch)
    rig.talk("a", words(1, 400))
    OwnedCard(rig, monkeypatch, lent=0)
    rig.arrive("n", words(3, rig.rt.rows_here() - 40))
    assert rig.admit(rig.arrive("s", words(2, 20)))
    for _ in range(5):
        KR.scheduler_tick(rig.sched)
        rig.now += 1.0
    assert not rig.rt.units and rig.rt.count["rested"] == 0, "nor does it leave and come back"
    assert rig.admit(rig.sched.waiting_queue[0])


@pytest.mark.parametrize("why", ["the first waits for his keys", "the admission passes the first over"])
def test_nobody_behind_the_first_is_let_in_unseen(monkeypatch, why):
    """One seat is free, and the first of the queue does not get it. MUTANT (as many of the queue are looked at as seats are free): the second is in without his keys, and they are fetched though there is no room."""
    rig = Rig(monkeypatch)
    a, b = rig.talk("a", words(1, 300)), rig.talk("b", words(2, 300))
    assert rig.admit(rig.arrive("s", words(3, 20)))
    for _ in range(5):
        KR.scheduler_tick(rig.sched)
        rig.now += 1.0
    rig.sched.max_running_requests = 2
    first = rig.arrive("a2", a + [9]) if why.startswith("the first") else rig.arrive("x", words(5, 10))
    second = rig.arrive("b2", b + [9])
    card = OwnedCard(rig, monkeypatch, lent=0)
    out = KR.admission(rig.sched)
    assert (first.rid in out) is why.startswith("the first")
    assert "b2" not in set(out) and "b2" in out, "looked at when it is his turn"
    assert rig.rt.count["late"] == 0 and card.free() >= card.kept - 1e-6 and not rig.admit(second)


def test_one_sentence_for_every_model(monkeypatch):
    """What is missing, and what helps: the figure of the start script, where it would do."""
    from flliper.srt import formhp_kv_elastic as KE
    from flliper.srt import formhp_vram_rest as R

    assert R.no_room(61000, 120.2, 2000.0) == ("This conversation of 61000 tokens does not fit on the main card, also with nobody else served: 121 MiB are missing beside the 2000 MiB that are kept free for other programs. "
                                               "What helps: RESERVE_MIB=1879 instead of 2000 at the start (--rank-user-reserve-mib), or a shorter conversation.")
    assert R.no_room(None, 120, 100.0).endswith("beside the 100 MiB that are kept free for other programs. What helps: a shorter conversation."), "giving all of it back would not do"
    assert R.no_room(None, 0.0, 0.0) == "This conversation does not fit on the main card, also with nobody else served: 1 MiB are missing. What helps: a shorter conversation."
    monkeypatch.setattr(R, "user_reserve_mib", lambda: 300.0)
    assert "RESERVE_MIB=290 instead of 300" in R.no_room(5, 10)
    out = []
    monkeypatch.setattr(KE, "_abort_waiting", lambda sched, req, status, message: out.append((req, int(status), message)))
    R.refuse("sched", "req", "why", "MARK")
    assert out == [("req", 503, "why")]


@pytest.fixture
def missed(monkeypatch):
    """The admission has overlooked somebody: he holds a prefix whose keys rest. -> (rig, his request, its lock)"""
    from flliper.srt.pdflip import prefill_oom_retreat as back

    monkeypatch.setattr(back, "_formhp_applies", lambda sched, adder=None: (True, "") if adder != "anchor tails" else (False, "anchor_tails"))
    rig = Rig(monkeypatch)
    a = at_rest(rig)

    def lock(r):
        m = rig.tree.match_prefix(MatchPrefixParams(key=key_of(a)))
        r.last_node = m.last_device_node
        rig.tree.inc_lock_ref(r.last_node)

    r = Req("late", a + [9])
    return rig, r, lock


def test_a_pass_whose_keys_have_no_room_is_taken_back(missed, monkeypatch, told):
    """MUTANT (fetched at the lock as ever): it takes of the owner's part. Behind the third time the request is refused, whatever the admission thinks of it."""
    from flliper.srt.mem_cache.common import PrefillOutOfPages

    rig, r, lock = missed
    card = OwnedCard(rig, monkeypatch, lent=0)
    for n in range(1, 4):
        with KR.letting_in(rig.sched):
            lock(r)
            assert rig.rt.unserved and card.free() >= card.kept - 1e-6
            KR.before_the_pass(rig.sched, None, [r])
            with pytest.raises(PrefillOutOfPages) as got:
                KR.check(rig.tree, [r])
            assert got.value.reason == "keys_at_rest"
            KR.check(rig.tree, [r])                                              # (said once)
            rig.tree.dec_lock_ref(r.last_node)                                   # (prefill_oom_retreat gives back what the pass holds)
        assert not rig.rt.unserved and not rig.rt.letting and rig.rt.count["passes back"] == n and bool(rig.rt.ends) == (n == 3)
        if n == 1:
            rig.sched.waiting_queue.insert(0, r)
    KR.scheduler_tick(rig.sched)
    assert rig.rt.count["passes_mib"] == pytest.approx(3 * rig.rt.unit_bytes(rig.rt.units) / KR.MIB, rel=0.5)
    assert [x[:2] for x in told] == [("late", 503)] and "RESERVE_MIB" in told[0][2] and rig.rt.count["taken"] == 0 and card.low >= card.kept - 1e-6


def test_the_way_back_gives_back_what_the_pass_holds(missed, monkeypatch):
    """With the real way back, the real release and the real allocation: behind it nothing of the prefix is locked, however often. MUTANT (taken back in front of the allocation, when a new request has no line of the request table
    yet): the ordinary release finds nothing to release, the lock stays until the server is started again, and the pool is smaller by it."""
    from flliper.srt import runtime_context as RC
    from flliper.srt.managers.schedule_batch import Req as Real
    from flliper.srt.mem_cache import common as MC
    from flliper.srt.mem_cache.memory_pool import ReqToTokenPool
    from flliper.srt.pdflip import prefill_oom_retreat as back
    from flliper.srt.sampling.sampling_params import SamplingParams

    rig, fake, lock = missed
    monkeypatch.setattr(RC.get_context(), "_server_args", type("Args", (), {"__getattr__": lambda self, name: False})(), raising=False)      # (every switch off)
    OwnedCard(rig, monkeypatch, lent=0)
    table = rig.tree.req_to_token_pool = ReqToTokenPool(size=4, max_context_len=1028, device="cpu", enable_memory_saver=False)
    r = Real(rid="late", origin_input_text="", origin_input_ids=array("q", fake.origin_input_ids), sampling_params=SamplingParams(max_new_tokens=4))
    rig.sched._add_request_to_queue = lambda req, is_retracted=False: rig.sched.waiting_queue.append(req)
    behind, evictable, lines, adder = rig.arrive("behind", words(8, 5)), rig.tree.evictable_size(), len(table.free_slots), types.SimpleNamespace(new_chunked_req=None, new_anchor_tails=None)
    for n in range(1, 4):
        rig.sched.waiting_queue[:] = [q for q in rig.sched.waiting_queue if q is not r]
        with KR.letting_in(rig.sched):
            lock(r)
            m = rig.tree.match_prefix(MatchPrefixParams(key=key_of(fake.origin_input_ids[:-1])))
            r.prefix_indices = m.device_indices
            batch = types.SimpleNamespace(maybe_evict_swa=lambda: None, reqs=[r], prefix_lens=[len(r.prefix_indices)], extend_lens=[1], extend_num_tokens=1, device="cpu", tree_cache=rig.tree, req_to_token_pool=table)
            KR.before_the_pass(rig.sched, adder, [r])
            assert rig.tree.evictable_size() < evictable
            with pytest.raises(MC.PrefillOutOfPages) as got:
                MC.alloc_for_extend(batch)
            assert back.retreat(rig.sched, got.value, batch, [r], adder) is True
        assert rig.tree.evictable_size() == evictable and len(table.free_slots) == lines and r.req_pool_idx is None, "nothing is held any more"
        assert rig.sched.waiting_queue == [r, behind] and rig.rt.count["passes back"] == n and rig.rt.count["taken"] == 0


def test_the_rest_of_a_half_read_prompt_is_refused_though_nobody_waits(missed, monkeypatch):
    """MUTANT (an empty queue: everything that is noted goes): it is taken back again and again."""
    from flliper.srt.layers.moe import formhp_nan_purge as purge
    from flliper.srt.mem_cache.common import PrefillOutOfPages

    ended = []
    monkeypatch.setattr(purge, "_abort", lambda sched, req, why, mark="": ended.append((req.rid, why)))
    rig, r, lock = missed
    OwnedCard(rig, monkeypatch, lent=0)
    rig.sched.chunked_req = r
    for _ in range(3):
        assert not ended
        KR.scheduler_tick(rig.sched)
        with KR.letting_in(rig.sched):
            KR.admission(rig.sched)
            lock(r)
            with pytest.raises(PrefillOutOfPages):
                KR.check(rig.tree, [r])
            rig.tree.dec_lock_ref(r.last_node)
    KR.scheduler_tick(rig.sched)
    assert [x[0] for x in ended] == ["late"] and "RESERVE_MIB" in ended[0][1] and not rig.rt.ends
    rig.sched.chunked_req = None
    KR.scheduler_tick(rig.sched)
    assert not rig.rt.back_n


def test_experts_that_can_go_are_asked_first(missed, monkeypatch):
    rig, r, lock = missed
    card = OwnedCard(rig, monkeypatch, lent=60)
    with KR.letting_in(rig.sched):
        lock(r)
        KR.before_the_pass(rig.sched, None, [r]), KR.check(rig.tree, [r])
    assert not rig.rt.held_by(r) & set(rig.rt.units) and card.lent < 60 and card.low >= card.kept - 1e-6 and rig.rt.count["taken"] == 0


@pytest.mark.parametrize("where", ["in the round", "in the pass that ran last", "nowhere yet"])
@pytest.mark.parametrize("how", ["an answer that is being written", "a pass that cannot be taken back"])
def test_whoever_reads_already_ends_and_the_server_goes_on(missed, monkeypatch, how, where, caplog):
    """Its rounds are under way: without memory under these rows the server ends. So much is taken, that answer ends at once with 503, and what it had taken is free again. MUTANT (it goes on)."""
    from flliper.srt.layers.moe import formhp_nan_purge as purge

    ended = []
    monkeypatch.setattr(purge, "_abort", lambda sched, req, why, mark="": ended.append((req.rid, why)) or setattr(req, "to_finish", "told"))
    caplog.set_level("INFO")
    rig, r, lock = missed
    card = OwnedCard(rig, monkeypatch, lent=0)
    rig.rt.tally_t = float("-inf")                                               # (its first line was by the real clock)
    if how.startswith("an answer"):
        lock(r)
    else:
        with KR.letting_in(rig.sched):
            lock(r)
            KR.before_the_pass(rig.sched, "anchor tails", [r])
    assert not rig.rt.held_by(r) & set(rig.rt.units) and rig.rt.count["taken"] == 1, "its rows are there"
    if where == "in the round":
        rig.sched.running_batch.reqs.append(r)
    else:
        if where == "nowhere yet":                                               # (its pass is under way)
            KR.scheduler_tick(rig.sched)
            assert not ended and rig.rt.broken, "looked for again"
        rig.sched.last_batch = types.SimpleNamespace(reqs=[r], forward_mode=types.SimpleNamespace(is_extend=lambda: True))
    KR.scheduler_tick(rig.sched)
    assert [x[0] for x in ended] == ["late"] and "RESERVE_MIB=2000" in ended[0][1] and not rig.rt.broken, "and nobody else's answer"
    if where != "in the round":
        rig.sched.last_batch = None
        rig.sched.running_batch.reqs.append(r)
    KR.scheduler_tick(rig.sched)
    assert len(ended) == 1 and card.free() < card.kept and rig.rt.borrowed
    used = card.kept - card.free()
    rig.tree.dec_lock_ref(r.last_node)                                           # (it has ended, and so has everybody: nobody is served any more)
    rig.sched.running_batch.reqs.clear()
    for _ in range(3):
        rig.now += 0.1
        KR.scheduler_tick(rig.sched)
    assert card.free() >= card.kept - 1e-6 and not rig.rt.borrowed, "at once, not with the next request"
    rig.now += KR.TALLY_S
    rig.rt.dirty = True
    KR.scheduler_tick(rig.sched)
    said = [x.getMessage() for x in caplog.records]
    first, = [x for x in said if "RESERVE-USED n=1 card=cpu" in x]
    assert float(re.search(r"mib=(\d+)", first)[1]) == pytest.approx(used, abs=1.0) and any("RESERVE-USED over: the owner of the card has his 2000 MiB again after 0." in x for x in said)
    assert re.search(r"passes taken back 0 \(0 MiB\), the owner's part used 1 \(\d+ MiB, 0 MiB at the moment\)", [x for x in said if " TALLY " in x][-1])


def test_no_pass_came_of_it(missed, monkeypatch):
    """Somebody was passed over behind his lock, and has let go: nothing is fetched for him."""
    rig, r, lock = missed
    card = OwnedCard(rig, monkeypatch, lent=0)
    with KR.letting_in(rig.sched):
        lock(r)
        rig.tree.dec_lock_ref(r.last_node)
    assert not rig.rt.unserved and rig.rt.count["taken"] == 0 and card.free() >= card.kept - 1e-6


def test_a_pass_that_never_finds_its_rows_does_not_go_on_for_ever(missed, monkeypatch, told):
    """The admission says there are rows and the pool has none, each time anew. Beside an answer it is tried again; with nobody answering for five seconds it is refused. MUTANT (no end)."""
    from flliper.srt.mem_cache.common import PrefillOutOfPages

    rig, r, _lock = missed
    OwnedCard(rig, monkeypatch, lent=0)
    rig.sched.waiting_queue.append(r)
    exc = PrefillOutOfPages("no rows", need=500, free=20)
    for _ in range(100):                                                         # (one answers)
        KR.no_rows(rig.sched, exc, [r])
        rig.now += 0.1
    assert not rig.rt.ends
    rig.sched.running_batch.reqs.clear()
    for k in range(40):
        KR.no_rows(rig.sched, exc, [r])
        rig.now += 0.1
    assert not rig.rt.ends, "four seconds"
    for k in range(20):
        KR.no_rows(rig.sched, exc, [r])
        rig.now += 0.1
    KR.scheduler_tick(rig.sched)
    assert [x[:2] for x in told] == [("late", 503)] and not rig.rt.short
    got = PrefillOutOfPages("keys")
    got.reason = "keys_at_rest"
    KR.no_rows(rig.sched, got, [r])
    assert not rig.rt.short, "that one is counted where it is raised"


def test_whoever_waits_for_a_pictures_room_holds_none(monkeypatch, told):
    """Its picture waits for memory: the keys of its conversation stay where they are, and the pool is not held against its prompt. MUTANT (the queue as it is): they lie on the card, for as long as that takes."""
    rig = Rig(monkeypatch)
    a, b = rig.talk("a", words(1, 300)), rig.talk("b", words(2, 200))
    assert rig.admit(rig.arrive("s", words(3, 20)))
    for _ in range(5):
        KR.scheduler_tick(rig.sched)
        rig.now += 1.0
    picture, other = rig.arrive("picture", a + [9]), rig.arrive("b2", b + [9])
    rig.sched._formhp_vision_air_wait = {"picture"}
    KR.admission(rig.sched)
    assert "picture" not in rig.rt.paths and "b2" in rig.rt.paths and rig.rt.count["woken"]
    held = rig.rt.prefix_units(picture) & set(rig.rt.units)
    assert held and not rig.rt.waits, "its keys rest on"
    card = OwnedCard(rig, monkeypatch, lent=0)
    rig.sched.waiting_queue.remove(other)
    rig.sched.running_batch.reqs.clear()
    rig.arena.wanted = rig.arena.mapped + UNIT
    for _ in range(12):
        KI._tell_the_lend(rig.arena, rig.sched)
        KR.scheduler_tick(rig.sched)
        rig.now += 1.0
    assert not told and picture in rig.sched.waiting_queue and card.free() >= card.kept - 1e-6
    rig.sched._formhp_vision_air_wait = None
    out = KR.admission(rig.sched)
    assert "picture" in rig.rt.paths and "picture" in out, "there is room for it now: its keys are asked for"


def test_an_error_while_one_is_looked_at_is_not_the_servers_end(monkeypatch):
    """MUTANT (raised in the middle of the admission's loop)."""
    rig = Rig(monkeypatch)
    at_rest(rig)
    first, second = rig.arrive("x", words(5, 10)), rig.arrive("y", words(6, 10))
    rig.sched.max_running_requests = 2
    out = KR.admission(rig.sched)
    monkeypatch.setattr(rig.rt, "prefix_units", lambda req: 1 / 0)
    assert second.rid not in out and first.rid not in out
    from flliper.srt.layers.moe import formhp_control as FC

    rig.rt.paths.clear()
    monkeypatch.setattr(rig.rt, "prefix_units", lambda req: (_ for _ in ()).throw(FC.FormhpCommitTorn("half")))
    with pytest.raises(FC.FormhpCommitTorn):
        "y" in KR.Waits(rig.rt, {"y": second})


def test_the_scheduler_asks_in_front_of_the_pages():
    from flliper.srt.managers import scheduler as S

    text = Path(S.__file__).read_text(encoding="utf-8")
    raw = text.index("ret, running_batch = self._get_new_batch_prefill_raw(")
    assert "with _formhp_keys_rest.letting_in(self):" in text[raw - 220 : raw] and text.count("self._get_new_batch_prefill_raw(") == 1
    ask, take, back = (text.index(x) for x in ("_formhp_keys_rest.before_the_pass(self, adder, can_run_list)", "            new_batch.prepare_for_extend()\n", "        except PrefillOutOfPages as _oom:"))
    assert ask < take < back and "try:" in text[ask - 120 : ask] and "_formhp_keys_rest.no_rows(self, _oom, can_run_list)" in text[back : back + 2600]


def test_a_prompt_the_pool_has_no_rows_for_is_taken_back_not_the_server():
    """Whatever the admission has missed: the error is the one the scheduler takes a prompt's pass back for."""
    from flliper.srt.mem_cache import common as MC

    pool = types.SimpleNamespace(available_size=lambda: 3, alloc=lambda n: None)
    tree = types.SimpleNamespace(token_to_kv_pool_allocator=pool, pretty_print=lambda: None)
    with pytest.MonkeyPatch.context() as m:
        for name, v in (("evict_from_tree_cache", lambda t, n: 0), ("payable_size", lambda a: 3), ("available_and_evictable_str", lambda t: ""), ("_eviction_shortfall_note", lambda *a: ""), ("_attempt_extend_relief", lambda n: 0)):
            m.setattr(MC, name, v)
        with pytest.raises(MC.PrefillOutOfPages) as got:
            MC.alloc_token_slots(tree, 10)
    assert got.value.need == 10 and got.value.free == 3 and isinstance(got.value, RuntimeError)


def test_the_rows_that_are_counted_are_there(monkeypatch):
    """Free ones, those a prefix nobody holds has, those above the cap that are backed; not those at rest, wherever they lie."""
    rig = Rig(monkeypatch)
    at_rest(rig)
    ctl, a = KI._STATE["ctl"], rig.arena
    live = sum(u.live for u in rig.rt.units.values())
    assert live and rig.rt.rows_here() == rig.alloc.available_size() + rig.tree.evictable_size() - live + KI.rows_above_the_cap(rig.alloc)
    assert KI.rows_above_the_cap(rig.alloc) == a.mapped - 1 - ctl.cap
    top = (a.mapped - 1) // UNIT
    a.off.add(top)
    assert KI.rows_above_the_cap(rig.alloc) == max(0, a.mapped - 1 - ctl.cap - min(UNIT, a.mapped - ctl.cap))
    a.off.discard(top)


def test_pages_on_their_way_are_nobody_elses_room(monkeypatch):
    """Free at the driver, and taken in the next moment: a seat's by the keys and the pool, the pool's by the keys and a seat. MUTANT (each asks the driver alone): two of them take the same room, and the owner's part is short."""
    from flliper.srt import formhp_lend_rows

    rig = Rig(monkeypatch)
    monkeypatch.setattr(formhp_lend_rows, "driver_free_mib", lambda: 5000.0)
    monkeypatch.setattr(SP, "pending_mib", lambda: 300.0)
    row = rig.arena.width * rig.arena.layers / KR.MIB
    done = threading.Event()
    rig.arena._job = {"target": rig.arena.mapped + 1000, "done": done, "cancel": False}
    assert KI.laying_mib() == pytest.approx(1000 * row)
    assert KR._beside_what_comes(5000.0) == pytest.approx(4700.0 - 1000 * row) and KR._beside_what_comes(None) is None
    assert KI._left(100.0) == pytest.approx(4600.0)
    done.set()
    assert KI.laying_mib() == 0.0 and KR._beside_what_comes(5000.0) == pytest.approx(4700.0)


def test_nobody_passes_one_who_has_waited_a_minute(monkeypatch, told):
    """A steady stream of short questions: the server is never still. MUTANT (no such rule): he waits as long as the stream lasts. He does not block the server either: when nothing runs he is served or refused."""
    rig = Rig(monkeypatch)
    a = rig.talk("a", words(1, 300))
    assert rig.admit(rig.arrive("s0", words(2, 40)))
    owned(rig)
    r, passed, n = rig.arrive("a2", a + [9]), 0, 0
    while not told:
        n += 1
        assert n < 200 and not turn(rig, r, 0.0)
        for q in [q for q in rig.sched.waiting_queue if q is not r]:
            passed += bool(rig.admit(q))
        if all(q is r for q in rig.sched.waiting_queue):
            rig.arrive(f"s{n}", words(100 + n, 5))
        for rid in list(rig.open)[:-1] if len(rig.open) > 1 else (list(rig.open) if rig.rt.nobody_past else []):
            rig.end(rid)
        rig.now += 1.0
    assert passed > 10 and KR.PASS_S <= rig.now <= KR.PASS_S + 40.0 and [x[0] for x in told] == ["a2"]
    rig.free = 1e6
    KR.scheduler_tick(rig.sched)
    assert all(rig.admit(q) for q in list(rig.sched.waiting_queue)), "the others go on"
    rig.check()


def test_who_waits_on_begins_anew_when_the_first_one_goes(monkeypatch):
    rig = Rig(monkeypatch)
    a, b = rig.talk("a", words(1, 200)), rig.talk("b", words(2, 200))
    assert rig.admit(rig.arrive("c", words(3, 40)))
    rig.rt.owner.reserve, rig.free, rig.lent = (lambda: 2000.0), 2000.0, 7
    ra, rb = rig.arrive("a2", a + [9]), rig.arrive("b2", b + [9])
    for _ in range(30):
        KR.admission(rig.sched)
        rig.now += 0.2
    assert set(rig.rt.waits) == {"a2", "b2"} and rig.rt.owner.since is not None
    rig.sched.waiting_queue.remove(ra)
    KR.scheduler_tick(rig.sched)
    assert set(rig.rt.waits) == {"b2"} and (rig.rt.owner.since is None or rig.rt.owner.since == rig.now)
    assert rb in rig.sched.waiting_queue


def test_who_cannot_wait_has_torchs_blocks_given_back_at_once(monkeypatch):
    """Somebody else had them given back half a second ago. He cannot be told to come again: the error would leave the tree's lock and end the server."""
    from flliper.srt import formhp_vram_mapper as VM

    rig = Rig(monkeypatch)
    a = rig.talk("a", words(1, 300))
    rig.talk("b", words(2, 100))
    room, rig.card.room = rig.card.room, 0
    monkeypatch.setattr(VM, "trim", lambda why, torch=None: setattr(rig.card, "room", room) or 1.0)
    monkeypatch.setattr(SP, "_TRIM", [SP.time.monotonic()])
    assert not SP.unused_back("a seat")
    rig.tree.inc_lock_ref(rig.tree.match_prefix(MatchPrefixParams(key=key_of(a))).last_device_node)
    assert rig.rt.count["late"] == 1
    rig.check()


def test_who_is_admitted_already_gets_his_keys_whoever_runs(monkeypatch):
    """His slots are taken and only the keys are missing: he cannot be sent back. The lend gives first, then he takes what is there; it is counted."""
    rig = Rig(monkeypatch)
    a = rig.talk("a", words(1, 300))
    assert rig.admit(rig.arrive("b", words(2, 100)))
    asked = []
    rig.rt.owner.reserve, rig.free, rig.lent, rig.rt.make_room = (lambda: 2000.0), 2000.0, 7, asked.append
    rig.rt.owner.others = lambda: True
    rig.tree.inc_lock_ref(rig.tree.match_prefix(MatchPrefixParams(key=key_of(a))).last_device_node)
    assert rig.rt.count["late"] == 1 and len(asked) == 1 and asked[0] > 2000.0
    rig.check()


@pytest.mark.parametrize("others", [False, True], ids=["nobody else waits", "somebody else waits"])
def test_who_gives_up_waiting_costs_the_experts_nothing_any_more(monkeypatch, others):
    """MUTANT (cleared where the next look is, and there is none while nothing changes): the lend does without that room until the answer that runs is over."""
    rig = Rig(monkeypatch)
    a = rig.talk("a", words(1, 300))
    assert rig.admit(rig.arrive("b", words(2, 100)))                             # (it goes on answering)
    rig.rt.owner.reserve, rig.free, rig.lent = (lambda: 2000.0), 2000.0, 7
    r = rig.arrive("a2", a + [9])
    for _ in range(30):
        assert not rig.admit(r)
        rig.now += 0.05
    assert KR.most_levels() is not None and rig.arena.off_wanted > 0
    lend = KI.idle_mib_for_lend()
    if others:
        rig.arrive("c", words(3, 5))
    rig.sched.waiting_queue.remove(r)
    rig.rt.dirty = False
    KR.scheduler_tick(rig.sched)
    assert KR.most_levels() is None and rig.arena.off_wanted == 0 and KI.idle_mib_for_lend() > lend and not rig.rt.waits
    rig.check()


def test_what_the_pool_asks_for_stays_wanted_as_long_as_it_asks(monkeypatch):
    """It asks in front of the look, every round it is short. MUTANT (cleared because no request waits): experts take the room again in the very round it was asked for."""
    rig = Rig(monkeypatch)
    rig.talk("a", words(1, 400))
    assert rig.admit(rig.arrive("b", words(2, 60)))
    rig.tree.evict(EvictParams(num_tokens=400))
    rig.rt.drain()
    idle = KI.idle_mib_for_lend()
    rig.free, rig.lent = KR.NEAR_MIB, 7
    for dirty in (False, True, False):
        assert not rig.rt.supply(100, must=False)
        rig.rt.dirty = dirty
        KR.scheduler_tick(rig.sched)
        assert KI.idle_mib_for_lend() < idle
    rig.rt.dirty = False
    KR.scheduler_tick(rig.sched)
    assert KI.idle_mib_for_lend() == idle, "it asks no more"
    rig.check()


def test_what_rests_lies_in_memory_of_its_own_and_all_of_it_passes_one_landing(monkeypatch):
    """A card's driver registers only so much: what rests is plain memory. MUTANT (the unit keeps the landing itself): the next unit's rows lie over it, and all of them come back with the last one's."""
    rig = Rig(monkeypatch)
    rig.talk("a", words(1, 400))
    lands, real = [], rig.rt._landing
    monkeypatch.setattr(rig.rt, "_landing", lambda rows: lands.append(real(rows)) or lands[-1])
    assert rig.admit(rig.arrive("b", words(2, 60)))
    rig.rt.drain()
    at = [u.block.untyped_storage().data_ptr() for u in rig.rt.units.values() if u.block is not None]
    assert len(at) >= 2 and len(set(at)) == len(at) == len(lands) and {x.untyped_storage().data_ptr() for x in lands} == {rig.rt.land.untyped_storage().data_ptr()}
    assert rig.rt.land.untyped_storage().data_ptr() not in at and rig.rt.land.shape[1] == rig.arena.unit_rows
    rig.check()


@pytest.mark.parametrize("twice", [False, True])
def test_a_row_that_differs_is_seen_and_copied_again_or_its_text_is_computed_anew(monkeypatch, twice):
    from flliper.srt.layers.moe import formhp_nan_purge as NP

    NP._reset_for_tests()
    rig = Rig(monkeypatch)
    a = rig.talk("a", words(1, 300))
    rig.talk("b", words(2, 100))
    real, runs = rig.rt._fill, []

    def fill(units):
        runs.append(list(units))
        if twice or len(runs) == 1:
            u = rig.rt.units[units[0]]
            u.block[1, 41, 7] += 1                                              # one byte of one row
            try:
                return real(units)
            finally:
                u.block[1, 41, 7] -= 1
        return real(units)

    rig.rt._fill = fill
    r = rig.arrive("a2", a + [9])
    assert KR.admission(rig.sched) == set()
    assert len(runs) == 2 and len(runs[1]) == 1 and rig.rt.count["differs"] == 1 and rig.rt.count["lost"] == int(twice)
    got = int(rig.tree.match_prefix(MatchPrefixParams(key=key_of(a))).device_indices.numel())
    assert got < len(a) if twice else got == len(a)
    if not twice:
        assert rig.admit(r)
        rig.check()
    NP._reset_for_tests()


def test_evicted_rows_of_a_unit_at_rest_are_not_handed_out_before_they_have_memory(monkeypatch):
    rig = Rig(monkeypatch)
    rig.talk("a", words(1, 400))
    assert rig.admit(rig.arrive("b", words(2, 60)))
    n = len(rig.rt.units)
    free = rig.alloc.available_size()
    rig.tree.evict(EvictParams(num_tokens=400))
    rig.check()
    assert len(rig.rt.units) == n and rig.rt.ram_bytes() == 0 and rig.alloc.available_size() < free + 400
    rig.end("b")
    assert rig.admit(rig.arrive("c", words(3, 900)))                             # needs them all
    rig.check()
    assert rig.rt.count["supplied"] > 0


def test_a_pool_that_can_grow_does_so_before_a_prefix_goes(monkeypatch):
    rig = Rig(monkeypatch)
    rig.talk("a", words(1, 300))
    monkeypatch.setattr(KI.IndexArena, "prepare", lambda self, rows: "running")  # the page thread is not there yet
    rig.talk("b", words(2, 200))
    assert int(rig.tree.match_prefix(MatchPrefixParams(key=key_of(words(1, 300)))).device_indices.numel()) == 300
    rig.check()


def test_free_rows_that_are_wanted_get_room_from_the_experts(monkeypatch):
    rig = Rig(monkeypatch)
    rig.talk("a", words(1, 400))
    assert rig.admit(rig.arrive("b", words(2, 60)))
    rig.tree.evict(EvictParams(num_tokens=400))
    rig.rt.drain()
    room, rig.card.room, asked = rig.card.room, 0, []

    def give(mib):
        asked.append(mib)
        rig.card.room = room

    rig.rt.make_room = give
    assert rig.rt.supply(100, must=True) and len(asked) == 1
    rig.check()


def test_a_full_pool_gives_what_it_evicted_at_once(monkeypatch):
    """The rows of an older conversation lie in units at rest: evicted they are free and have no memory. Who counts what is there right behind the eviction must find them, or he takes a request back that fits."""
    rig = Rig(monkeypatch)
    rig.talk("a", words(1, 600))
    b = rig.arrive("b", words(2, 380))
    assert rig.admit(b) and rig.rt.units
    rig.tick()
    n = rig.alloc.available_size() + 40
    evict_from_tree_cache(rig.tree, n)
    assert rig.alloc.available_size() >= n
    rig.check()


@pytest.mark.parametrize("way", ["supply", "alloc", "tick", "admission", "need"])
def test_tables_that_disagree_end_the_server_from_everywhere(monkeypatch, way):
    from flliper.srt import formhp_scheduler_hooks as SH

    class FormhpCommitTorn(RuntimeError):
        pass

    def torn(mib):
        raise FormhpCommitTorn("half of the cards have switched")

    rig = Rig(monkeypatch)
    a = rig.talk("a", words(1, 600))
    assert rig.admit(rig.arrive("b", words(2, 380)))
    if way in ("supply", "alloc", "tick"):
        rig.tree.evict(EvictParams(num_tokens=600))
    rig.rt.drain()
    rig.card.room, rig.rt.make_room = 0, torn
    assert SH.tables_torn(FormhpCommitTorn())
    with pytest.raises(FormhpCommitTorn):
        if way == "supply":
            rig.rt.supply(100, must=True)
        elif way == "alloc":
            rig.alloc.alloc(rig.alloc.available_size() + 100)
        elif way == "tick":
            monkeypatch.setattr(KI, "_need_tokens", lambda sched: 1000)
            KI._STATE["ctl"].cap = None                                          # (the pool can offer no other ids: they have to come from here)
            KI.tick(rig.sched)
        elif way == "need":
            rig.tree.inc_lock_ref(rig.tree.match_prefix(MatchPrefixParams(key=key_of(a))).last_device_node)
        else:
            monkeypatch.setattr(KR.KeysRest, "wake", lambda self, units, **kw: torn(0))
            rig.arrive("a2", a + [9])
            KR.admission(rig.sched)


@pytest.mark.parametrize("error, fault", [(TypeError("no such argument"), True), (KeyError(7), True), (RuntimeError("the driver has no room"), False)], ids=["an argument", "a key", "the card"])
def test_an_error_of_our_own_does_not_pass_for_a_full_card(monkeypatch, caplog, error, fault):
    """The request waits either way and the server goes on. MUTANT (one line for both, and that one in 64): a request that waits for ever, and nothing says why."""
    rig = Rig(monkeypatch)
    a = beside_an_answer(rig)
    wake, r = KR.KeysRest.wake, rig.arrive("a2", a + [9])

    def broken(self, units, **kw):
        raise error

    monkeypatch.setattr(KR.KeysRest, "wake", broken)
    for _ in range(5):
        assert not rig.admit(r)
        rig.now += 0.1
    said = [x for x in caplog.records if " FAULT " in x.getMessage()]
    assert len(said) == (3 if fault else 0) and all(x.exc_info for x in said) and bool(rig.rt.count["faults"]) is fault
    monkeypatch.setattr(KR.KeysRest, "wake", wake)
    assert rig.admit(r)
    rig.check()


def test_a_pool_that_is_emptied(monkeypatch):
    rig = Rig(monkeypatch)
    rig.talk("a", words(1, 400))
    rig.talk("b", words(2, 60))
    assert rig.rt.units
    rig.tree.reset()
    rig.alloc.clear()
    rig.check()
    assert rig.rt.ram_bytes() == 0
    rig.talk("c", words(4, 1000))
    rig.check()


def test_a_unit_that_is_wanted_while_it_leaves_stays(monkeypatch):
    rig = Rig(monkeypatch)
    a = rig.talk("a", words(1, 300))
    jobs = []
    rig.rt._submit = jobs.append
    rig.talk("b", words(2, 60))
    assert jobs and rig.rt.job is not None and not rig.arena.off
    rig.rt._submit = lambda job: job()
    real = rig.rt.drain

    def drain(**kw):
        if kw.get("cancel"):
            rig.rt.job.cancel = True
            jobs.pop()()
        real(**kw)

    rig.rt.drain = drain
    assert rig.admit(rig.arrive("a2", a + [9]))
    rig.rt.drain = real
    assert rig.rt.count["cancelled"] == 1 and rig.rt.count["rested"] == 0 or rig.rt.count["rested"]
    rig.check()


@pytest.mark.parametrize("seed,inline,air", [(1, True, 0), (2, True, 100), (3, False, 0), (4, True, 200), (5, False, 100), (6, True, 0)])
def test_many_conversations_in_any_order(monkeypatch, seed, inline, air):
    rig, r = Rig(monkeypatch, air=air, inline=inline), random.Random(seed)
    talks, n = {k: words(seed * 100 + k, r.randrange(20, 160)) for k in range(6)}, 0
    for step in range(400):
        what = r.random()
        idle = [k for k in talks if str(k) not in rig.open and all(q.rid != str(k) for q in rig.sched.waiting_queue)]
        if what < 0.35 and idle and len(rig.open) < 3:
            k = r.choice(idle)
            if len(talks[k]) > 260:
                talks[k] = words(step, 40)
            req = rig.arrive(str(k), talks[k] + words(step + 1000, r.randrange(1, 30)))
            if sum(len(o[0].origin_input_ids) for o in rig.open.values()) + len(req.origin_input_ids) > 800:
                rig.sched.waiting_queue.remove(req)
            else:
                assert rig.admit(req)
                n += 1
        elif what < 0.65 and rig.open:
            rid = r.choice(sorted(rig.open))
            some = words(step + 2000, r.randrange(1, 8))
            if rig.alloc.available_size() >= len(some):
                rig.say(rid, some)
        elif what < 0.8 and rig.open:
            rid = r.choice(sorted(rig.open))
            ids, keep = list(rig.open[rid][0].origin_input_ids), r.random() < 0.85
            rig.end(rid, insert=keep)
            if keep:
                talks[int(rid)] = ids
        elif what < 0.83:
            rig.tree.evict(EvictParams(num_tokens=r.randrange(1, 200)))
        elif what < 0.835 and not rig.open:
            rig.tree.reset()
            rig.alloc.clear()
        rig.tick(r.choice([0.01, 0.1, 1.0]))
        if rig.rt.job is not None and r.random() < 0.5:
            rig.rt.drain(wait=True)
        if rig.rt.job is None:
            rig.check()
    c = rig.rt.count
    assert n > 40 and c["rested"] > 20 and c["woken"] > 20 and c["differs"] == c["lost"] == 0


def test_the_search_loads_no_slot_behind_a_requests_end():
    """The page table names, behind the end of a request, slots of one that sat there before: a load of their keys could meet an address that is changing its memory."""
    src = (SRT.parent / "kernels/ops/attention/dsa_index_score.py").read_text()
    loads = re.findall(r"slot = tl\.load\(.*?offs_n, mask=(.*?), other=0\)", src)
    assert loads == ["m_s", "offs_n < n_row", "offs_n < n_blk", "m_n & (offs_n <= p_hi)"]


def test_who_calls_it():
    hooks, sched, tree = ((SRT / p).read_text() for p in ("formhp_scheduler_hooks.py", "managers/scheduler.py", "mem_cache/unified_radix_cache.py"))
    assert hooks.index("_kiv.tick(self)") < hooks.index("_keysr.scheduler_tick(self)")
    at = sched.index("_formhp_keys_rest.admission(self)")
    assert at < sched.index("for req in self.waiting_queue:", at) < at + 400 and '_note_skip("keys_rest", req.rid)' in sched[at:at + 900]
    assert tree.count("_formhp_keys_rest.locked(self, node)") == 1 and tree.count("_formhp_keys_rest.unlocked()") == 1


def test_the_rehearsal_changes_nothing(monkeypatch):
    rig = Rig(monkeypatch)
    rig.talk("a", words(1, 300))
    had = [b.clone() for b in rig.bufs]
    rig.rt.rehearse()
    assert all(torch.equal(a, b) for a, b in zip(had, rig.bufs)) and not rig.rt.units
    rig.check()


def test_it_stays_off_where_it_cannot_work(monkeypatch):
    monkeypatch.setenv(KR.ENV, "0")
    monkeypatch.setattr(KI, "UNIT_ROWS", UNIT)
    s = types.SimpleNamespace(_formhp_solo=False)
    KR.scheduler_tick(s)
    assert KR.runtime() is None and not KR._RT["tried"]                          # not alone yet: asked again
    monkeypatch.setitem(KI._STATE, "ctl", KI.KvIndexCtl())
    s._formhp_solo = True
    KR.scheduler_tick(s)
    assert KR.runtime() is None and KR._RT["tried"] and KR.admission(s) == set()
    time.sleep(0)
