# SPDX-License-Identifier: Apache-2.0
"""FORMHP-L2-ROOM (qwen-1226): a conversation longer than host RAM, read in one go, lies on the disk when the next one takes its place on the card.

Real are the prefix tree with its locks and its eviction, the pool over the arena in shared memory with its claims and its clock, the controller's write and the copier's thread, the store with its files, its index, its
writer's pass and its evictor, and the probe a returning question makes. The card is a table of rows, its streams are threads; a copy into host RAM is a memcpy into the arena's place, with the page's index page beside it.
The writer's thread is its pass, called by a clock of the test's own wherever ``l3_pass_first`` lets it work, at the pace it has on the metal: twice as fast as a long prompt computes."""
from __future__ import annotations

import ctypes
import importlib.util
import os
import shutil
import sys
import threading
import types
import weakref
from array import array
from collections import Counter
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import test_unified_radix_cache_unittest as UT  # noqa: E402
from flliper.srt import formhp_detach  # noqa: E402
from flliper.srt.managers import pdflip_flush_nonblock as FN  # noqa: E402
from flliper.srt.mem_cache import common  # noqa: E402
from flliper.srt.mem_cache import form_a_host_shadow as R12  # noqa: E402
from flliper.srt.mem_cache import l2_room as lr  # noqa: E402
from flliper.srt.mem_cache import l3_own_requests as own  # noqa: E402
from flliper.srt.mem_cache import l3_pass_first as pf  # noqa: E402
from flliper.srt.mem_cache import l3_secured as l3s  # noqa: E402
from flliper.srt.mem_cache import l3_write_behind as wb  # noqa: E402
from flliper.srt.mem_cache import unified_radix_cache as urc  # noqa: E402
from flliper.srt.mem_cache.base_prefix_cache import EvictParams, InsertParams, MatchPrefixParams  # noqa: E402
from flliper.srt.mem_cache.hicache_storage import PoolHitPolicy, PoolName, PoolTransfer  # noqa: E402
from flliper.srt.mem_cache.hybrid_cache import hybrid_cache_controller as hcc  # noqa: E402
from flliper.srt.mem_cache.pool_host import arena_pool as ap  # noqa: E402
from flliper.srt.mem_cache.radix_cache import RadixKey  # noqa: E402
from flliper.srt.mem_cache.storage.file import pageio  # noqa: E402
from flliper.srt.mem_cache.storage.file.hicache_arena import ShmArena  # noqa: E402
from flliper.srt.pdflip import chunk_publish_b as k2b  # noqa: E402
from flliper.srt.pdflip import kv_passthrough as kvp  # noqa: E402
from flliper.srt.pdflip import landed_hold  # noqa: E402
from flliper.srt.pdflip import pp_slot_fidelity as SF  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")
L3_ASYNC_REAL = True                                                                     # (the scheduler's forms of l3_secured, not the bench's writing ones)


def _load(name):
    spec = importlib.util.spec_from_file_location("_t_" + name, os.path.join(HERE, name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


K2, B = _load("test_k2b_chunk_publish_1102"), _load("test_l3_reuse_after_restart_0928")
pytestmark = K2.pytestmark
U, KV = urc.UnifiedRadixCache, urc.BASE_COMPONENT_TYPE
PROMPT = types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_extend=lambda: True))
PAGE = 4                                                                                 # tokens of a page
PAGES = 8                                                                                # of a prompt's pass (the metal: 256)
PASS = PAGES * PAGE
PLACES = 80                                                                              # of host RAM: ten passes (2 647)
CARD = 40 * PASS                                                                         # rows of the card
STAGING = 8                                                                              # rows in front of the arena's
PACE = 1                                                                                 # pages the writer does in a tenth of a second: two passes' worth while one is computed, as on the metal


def _text(n, passes):
    return [10_000 * n + k for k in range(passes * PASS)]


def _computed(tokens, at):
    """What the card holds for these tokens at this depth: 16 bytes a row."""
    k = torch.tensor(tokens, dtype=torch.float32)
    return torch.stack([k, torch.arange(at, at + len(tokens), dtype=torch.float32), k + 0.5, -k], dim=1)


class Host:
    """The one scheduler of a Form B server with its card, its host RAM and its disk."""

    def __init__(self, tmp_path, monkeypatch, places=PLACES, card=CARD):
        mp, self.now, self.stood = monkeypatch, 1000.0, 0.0
        for k, v in {**K2.FORMB, "FLLIPER_HICACHE_FILE_BACKEND_EVICT_OFFPATH": "0", SF.ENV: "1"}.items():
            mp.setenv(k, v)
        for m in (pf, own, lr):
            mp.setattr(m, "clock", lambda: self.now)
        mp.setattr(formhp_detach, "_HOST_DETACHED", True)
        mp.setattr(R12, "role", lambda: "host")
        mp.setattr(SF, "_formhp_host", lambda: True)
        mp.setattr(hcc, "device_module", K2.FakeDev)
        mp.setattr(k2b, "_event_factory", lambda: K2.FakeEvent)
        mp.setattr(k2b, "_CONTROLLERS", weakref.WeakSet())
        mp.setattr(U, "W3_SPILL_MIN_PAGES", 2)                                           # (64 of the metal's 2 647)
        mp.setattr(lr, "AHEAD", 3 * PASS)
        mp.setattr(FN, "idle_publish_on", lambda: True)
        self.sched, self.fwd = K2.FakeStream("schedule"), K2.FakeStream("forward")
        K2._CUR[:] = [self.sched]
        self.be = be = B._boot(tmp_path, mp, "boot1")
        be._evictor._on_evict, be._evictor._on_policy_evict = be._l3sec_on_evict, be._l3sec_on_policy_evict      # (as ``HiCacheFile.__init__`` does)
        be._evictor._relied_on, be._evictor._pair_l2_live = be._l3_relied_on, be._pair_l2_live_states
        be._evictor.set_limits(max_size_bytes=1 << 30)                                   # (a cap it does not reach: without one nobody is asked before a file goes)
        (tmp_path / "ram").mkdir()
        self.kv = ShmArena(str(tmp_path / "ram" / "kv.bin"), B.KV_TOTAL, places)
        self.index = ShmArena(str(tmp_path / "ram" / "index.bin"), B.Q_TOTAL, 4096)
        be._arenas = {B.KV_TOTAL: self.kv, B.Q_TOTAL: self.index}
        for a in be._arenas.values():
            l3s.register_backend(a, be), l3s.arrays(a, create=True)
        self.rows = torch.zeros(card + 1, 4)
        self.pool, self.cc = self._pool(places), None
        self.tree, self.alloc, _ = UT.build_fixture(UT.CacheConfig(page_size=PAGE, kv_size=card, components=(KV,)))
        self.cc = self._controller()
        t = self.tree
        t.cache_controller, t.enable_storage, t.load_back_threshold = self.cc, True, 10
        t.components[KV]._full_kv_pool_host, t._pdflip_direct_pool = self.pool, lambda: self.pool
        SF.mark_floor_scope(t, True)
        self.names, self.reqs, self.copied, self.again = {}, {}, Counter(), 0
        self.beside, self.lost, drop = 0, [], t._ud_drop_unbacked_leaf                   # pages written while a prompt was computed; nodes that left the card and are nowhere else
        t._ud_drop_unbacked_leaf = lambda n, tracker: (None if n.l3_present else self.lost.append(n), drop(n, tracker))[1]
        self.loop = types.SimpleNamespace(enable_hierarchical_cache=True, tree_cache=t, running_batch=None, waiting_queue=[], chunked_req=None, forward_ct=0)

    def _pool(self, places):
        pool = object.__new__(ap.ArenaMHAHostPool)
        pool.size = STAGING
        pool._arena_init_fields()
        pool._arena_page_tokens, pool.arena = PAGE, self.kv
        pool.arena_tokens, pool.arena_slots, pool.row_slot = places * PAGE, places, None
        pool._page_bytes, pool._own_extents, pool._backend = B.KV_TOTAL, [(0, B.KV_TOTAL)], self.be
        pool._pending_mask, pool._pending_gen, pool._pending_fresh = torch.zeros(places, dtype=torch.bool), torch.zeros(places, dtype=torch.int64), torch.zeros(places, dtype=torch.bool)
        pool._older = torch.full((places,), -1, dtype=torch.int64)
        pool.layout, pool.can_use_write_back_jit = "page_first", True
        pool.backup_from_device_all_layer = self._to_host
        return pool

    def _controller(self):
        cc = object.__new__(hcc.HybridCacheController)
        cc.write_queue, cc.ack_write_queue, cc.load_queue, cc.ack_load_queue = [], [], [], []
        cc.mem_pool_host, cc.mem_pool_host_draft = self.pool, None
        cc.mem_pool_device = types.SimpleNamespace(k_buffer=[self.rows], v_buffer=[self.rows])
        cc.io_backend, cc.write_policy, cc.storage_backend, cc.enable_storage, cc.tp_rank = "kernel", "write_back", self.be, True, 0
        cc.write_stream, cc.load_fence_stream, cc._dcp_owner_ctx_cache = K2.FakeStream("write-unused"), self.fwd, None
        cc.draft_tier_armed = lambda direction: False
        return cc

    def _to_host(self, _card, host, card, _io, pool_transfers=None):
        """The copy of whole pages into their places, the index page of each beside it."""
        data = self.rows[torch.as_tensor(card).long()].contiguous()
        for k, first in enumerate(torch.as_tensor(host).view(-1, PAGE)[:, 0].tolist()):
            place, page = (first - STAGING) // PAGE, data[k * PAGE: (k + 1) * PAGE].numpy()
            ctypes.memmove(self.kv.slot_ptr(place), page.ctypes.data, B.KV_TOTAL)
            self.copied[self.kv.slot_stem(place).removesuffix(B.SFX)] += 1
            stem = self.be._get_suffixed_key(self.kv.slot_stem(place).removesuffix(B.SFX) + f".{PoolName.QSA_INDEXER}")
            half = page.reshape(-1)[: B.Q_TOTAL // 4].copy()
            self.index.write([stem], [B.Q_TOTAL], [((0, B.Q_TOTAL),)], [half.ctypes.data])

    def close(self):
        cop = self.cc.__dict__.get("_s108_copier")
        if cop is not None:
            cop.join(10.0)
        self.sched.close(), self.fwd.close(), self.cc.write_stream.close()

    # -- what a server does -------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def land(self):
        """Copies under way come through, and the scheduler hears of them."""
        cop = self.cc.__dict__.get("_s108_copier")
        assert cop is None or cop.join(10.0)
        for s in (self.sched, self.fwd):
            ev = threading.Event()
            s.enqueue(ev.set)
            assert ev.wait(10.0)
        self.tree.writing_check()

    def writer(self, seconds):
        """The write-behind's thread, for so long: it stands beside a prompt, ten seconds at the most (``l3_pass_first.turn``)."""
        end = self.now + seconds
        if seconds >= U.W3_SPILL_EMPTY_BACKOFF_S:
            self.tree._w3_spill_quiet_until = 0.0                                        # (half a second behind an answer "nobody" the tree is asked again; this one goes by the machine's clock)
        while self.now < end - 1e-9:
            if pf.hold():
                self.stood += 0.1
                if self.stood >= pf.MAX_WAIT_S:
                    pf._st["open"] = self.now + pf.OPEN_S
            else:
                self.stood, busy = 0.0, pf.busy()
                did = self.be.l3_write_behind_pass(budget_bytes=PACE * B.KV_TOTAL, slice_s=0, quiet=self.be._l3wb_quiet)
                l3s.note_cycle(did)
                self.beside += did["written"] if busy else 0
            self.now += 0.1

    def rests(self, seconds):
        """Nobody asks for anything: the idle loop hands on what has no copy, as the places come free, and the writer writes."""
        for _ in range(int(seconds * 10)):
            FN.idle_publish(self.loop)
            self.land()
            self.writer(0.1)

    def room_on_the_card(self, n):
        """As ``common.alloc_paged_token_slots_extend``: the tree is asked once; was that not enough, again while the copies it ordered come through (``again``: how often the prompt stood for that)."""
        if self.alloc.available_size() < n:
            common.evict_from_tree_cache(self.tree, n)
        rows = self.alloc.alloc(n)
        if rows is None:
            rows, _got, rounds = common.peel_while_evictions_land(self.tree, self.alloc, n, lambda: self.alloc.alloc(n))
            self.again += rounds
        assert rows is not None, "Prefill out of memory"
        return rows

    def ask(self, rid, text, seconds=1.7):
        """A prompt, pass by pass: its rows get room, are computed, are hung into the tree; the chunk is saved. The writer's thread runs beside it. Asked again with a longer text it goes on where it was."""
        t, lookup = self.tree, lambda n: self.tree.match_prefix(MatchPrefixParams(key=RadixKey(array("q", text[:n]))))
        req = self.reqs.get(rid)
        if req is None:
            own.begin(rid), pf.asked(rid)
            req = self.reqs[rid] = types.SimpleNamespace(rid=rid, last_node=t.root_node, extra_key=None, text=text, at=0, lock=None)
            self.names[rid] = []
        req.text = text
        for at in range(req.at, len(text), PASS):
            pf.pass_begin(PROMPT)
            rows = self.room_on_the_card(PASS)
            self.rows[rows] = _computed(text[at: at + PASS], at)
            have = lookup(at).device_indices if at else rows[:0]
            assert len(have) == at, "its own beginning went from under it"
            t.insert(InsertParams(key=RadixKey(array("q", text[: at + PASS])), value=torch.cat([have, rows]), prev_prefix_len=at))
            node = lookup(at + PASS).last_device_node
            lock = t.inc_lock_ref(node)
            self._let_go(req)
            req.last_node, req.lock, req.at = node, lock, at + PASS
            self.names[rid] += node.hash_value
            req.full_untruncated_fill_ids, req.extend_range = text, types.SimpleNamespace(end=at + PASS)
            U._pdflip_publish_at_chunk(t, req, None)
            self.land()
            self.writer(seconds)
            pf.pass_end(PROMPT)
        return req

    def _let_go(self, req):
        if req.lock is not None:
            self.tree.dec_lock_ref(req.last_node, req.lock.to_dec_params())
            req.lock = None

    def end(self, rid):
        """Its answer is through."""
        self.loop.forward_ct += 1
        req = self.reqs.pop(rid)
        pf.answered(rid)
        self.tree._s108_turn_end_l2(req, RadixKey(array("q", req.text[: req.at])))
        self._let_go(req)                                                                # (behind it, as in ``cache_finished_req``: until then its request runs)
        own.end(rid)
        self.land()

    def talk(self, rid, text, **kw):
        self.ask(rid, text, **kw)
        self.end(rid)

    # -- what there is ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def nodes(self, rid):
        """Its nodes, the first pass in front; None where the tree has none any more."""
        by_name, todo = {}, [self.tree.root_node]
        for n in todo:
            todo += n.children.values()
            if n.hash_value:
                by_name[n.hash_value[0]] = n
        return [by_name.get(self.names[rid][i]) for i in range(0, len(self.names[rid]), PAGES)]

    def places(self, rid):
        """How many places of host RAM each of its nodes has."""
        return [0 if n is None or n.component_data[KV].host_value is None else len(n.component_data[KV].host_value) // PAGE for n in self.nodes(rid)]

    def file(self, name):
        return self.be._existing_path(self.be._get_suffixed_key(name))

    def comes_back(self, rid):
        """Somebody goes on with it: how many of its pages the store finds, in host RAM or on the disk, each with its index page."""
        return self.be.batch_exists_v2(self.names[rid], [PoolTransfer(name=PoolName.QSA_INDEXER, keys=[], hit_policy=PoolHitPolicy.ALL_PAGES)]).kv_hit_pages

    def there(self, rid):
        """How many of its pages are anywhere: on the card, in host RAM, on the disk."""
        on_card = [n is not None and n.component_data[KV].value is not None for n in self.nodes(rid)]
        return sum(on_card[i // PAGES] or self.be.batch_exists_v2([x], [PoolTransfer(name=PoolName.QSA_INDEXER, keys=[], hit_policy=PoolHitPolicy.ALL_PAGES)]).kv_hit_pages for i, x in enumerate(self.names[rid]))

    def on_the_disk(self, rid, text):
        """... on the disk alone, and are the bytes those the card computed?"""
        n = 0
        for i, name in enumerate(self.names[rid]):
            path = self.file(name)
            if os.path.exists(path):
                with open(path, "rb") as f:
                    assert f.read() == _computed(text[i * PAGE: (i + 1) * PAGE], i * PAGE).numpy().tobytes(), f"page {i} is another one"
                n += 1
        return n


@pytest.fixture()
def host(tmp_path, monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_L2_ROOM", raising=False), monkeypatch.delenv("FLLIPER_FORMHP_L3_PASS_FIRST", raising=False)
    monkeypatch.delenv(own.ENV, raising=False), monkeypatch.delenv(own.RIDS_ENV, raising=False)
    own.reset_for_tests(), pf._reset(), wb._reset_for_tests(), lr.STATS.clear()
    hosts = []

    def start(root=tmp_path, **kw):
        hosts.append(Host(root, monkeypatch, **kw))
        pf._reset()
        return hosts[-1]

    yield start
    for h in hosts:
        h.close()
    own.reset_for_tests(), pf._reset(), wb._reset_for_tests(), lr.STATS.clear()


A, C = "chatcmpl-a", "chatcmpl-c"


# -- what it is for ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("on", [True, False], ids=["with the rule", "as before"])
def test_two_conversations_three_times_as_long_as_host_ram_one_behind_the_other(host, monkeypatch, on):
    """Each is read in one go, the second begins as soon as the first has its answer, a very short one, and takes the card. Then somebody goes on with the first."""
    monkeypatch.setenv("FLLIPER_FORMHP_L2_ROOM", str(int(on)))
    h, a, c = host(), _text(1, 30), _text(2, 30)
    h.talk(A, a)
    h.talk(C, c)
    on_card = sum(n is not None and n.component_data[KV].value is not None for n in h.nodes(A))
    assert on_card <= 12, "the second one did not need the card: nothing is tested here"
    if on:
        assert h.comes_back(A) == len(h.names[A]) == 240 and not h.lost
        assert h.there(C) == 240, "(the card has all of the second one still)"
        h.rests(60.0)
        assert h.on_the_disk(A, a) == 240 == h.on_the_disk(C, c)
        assert set(h.copied.values()) == {1}, "what the card copied twice"
    else:
        assert h.there(A) < 0.6 * 240 and h.lost, "it was no loss before: the test does not show it"


def test_a_third_one_behind_them(host):
    """Nothing of the first is left on the card or in host RAM."""
    h, texts = host(), [_text(n, 30) for n in (1, 2, 3)]
    for n, x in enumerate(texts):
        h.talk(f"chatcmpl-{n}", x)
    h.rests(60.0)
    assert not h.lost and not any(n is not None and n.component_data[KV].value is not None for n in h.nodes("chatcmpl-0"))
    for n, x in enumerate(texts[:2]):
        assert h.on_the_disk(f"chatcmpl-{n}", x) == 240 == h.comes_back(f"chatcmpl-{n}")


def test_a_prompt_never_waits_for_the_disk(host, monkeypatch):
    """The writer does not come through with a single page: the prompts are read all the same, and what found no place is computed again some day, as before."""
    h = host()
    monkeypatch.setattr(h.be, "l3_write_behind_pass", lambda **k: {"written": 0})
    h.talk(A, _text(1, 30))
    h.talk(C, _text(2, 30))
    assert h.on_the_disk(A, _text(1, 30)) == 0


# -- who is asked, and in which order ------------------------------------------------------------------------------------------------------------------------------------------------------------
def _asked(h, kept=None):
    """-> (conversation, the number of its pass) in the order in which they give way"""
    where = {id(n): (rid, i) for rid in h.names for i, n in enumerate(h.nodes(rid)) if n is not None}
    return [where[id(r.node)] for r in lr.order(h.tree, h.pool, Counter() if kept is None else kept)]


def _off_the_card(h, rid):
    """Its nodes leave the card, from its end on; they lie in host RAM alone then."""
    for n in reversed(h.nodes(rid)):
        assert h.tree._is_device_leaf(n) and n.backuped
        h.tree._evict_device_leaf(n, Counter())
        assert n.evicted and n.backuped


def test_who_has_rested_longest_goes_first_and_who_runs_last(host):
    h = host()
    h.talk("old", _text(1, 2)), h.talk("new", _text(2, 2))
    h.ask("runs", _text(3, 3))
    h.writer(30.0)
    want = [("old", 1), ("old", 0), ("new", 1), ("new", 0), ("runs", 2), ("runs", 1), ("runs", 0)]
    assert _asked(h) == want
    _off_the_card(h, "new")
    assert _asked(h) == want, "it is the time that counts, not where a conversation lies"
    landed_hold.note_landed(h.tree, "waits", h.nodes("new"))
    assert _asked(h) == want[:2] + want[4:] + want[2:4], "what was just read back for somebody who waits is the last to go"
    old = h.nodes("old")
    for n in old:
        n.l3_present = False                                                             # (the copy's own word sets it, as a rule before anybody asks)
    assert lr.release(h.tree, h.pool, 3 * PAGES) == 3 * PAGES
    assert (h.places("old"), h.places("runs"), h.places("new")) == ([0, 0], [PAGES, PAGES, 0], [PAGES, PAGES])
    assert all(n.l3_present and n.component_data[KV].value is not None for n in old), "on the card a node stays in the tree"
    h.tree.match_prefix(MatchPrefixParams(key=RadixKey(array("q", _text(1, 2)))))
    assert h.comes_back("old") == 2 * PAGES


def test_a_node_that_has_left_the_card_leaves_the_tree_and_is_on_the_disk(host):
    h, a = host(), _text(1, 3)
    h.talk(A, a)
    h.writer(30.0)
    _off_the_card(h, A)
    assert lr.release(h.tree, h.pool, PAGES + 1) == 2 * PAGES
    assert [n is None for n in h.nodes(A)] == [False, True, True] and h.places(A) == [PAGES, 0, 0]
    assert h.pool.make_secured_room(2 * PAGES) == 2 * PAGES
    assert h.comes_back(A) == 3 * PAGES == h.on_the_disk(A, a)


def test_a_turns_end_gets_places_from_a_conversation_that_has_left_the_card(host, monkeypatch):
    """Two thirds to nine tenths of host RAM were such pages, and a turn's end asked the others only."""
    h = host()
    h.talk(A, _text(1, 10))
    h.writer(30.0)
    _off_the_card(h, A)
    assert ap._arena_free_slots(h.kv) == 0
    monkeypatch.setenv("FLLIPER_FORMHP_L2_ROOM", "0")
    h.ask(C, _text(2, 1))
    assert h.places(C) == [0], "(a chunk takes free places only)"
    h.end(C)
    assert h.places(C) == [0], "(and so does the end: nobody it asks lies on the card)"
    monkeypatch.setenv("FLLIPER_FORMHP_L2_ROOM", "1")
    h.tree._w3_spill_quiet_until = 0.0                                                   # (half a second behind an answer "nobody")
    h.reqs[C] = types.SimpleNamespace(rid=C, last_node=h.nodes(C)[-1], extra_key=None, text=_text(2, 1), at=PASS, lock=None)
    h.end(C)
    assert h.places(C) == [PAGES]


def test_a_tail_longer_than_one_publish_takes_goes_from_its_beginning(host, monkeypatch):
    """Of more nodes without a copy than one publish may take (64) the walk gave all up."""
    from flliper.srt.pdflip import retain_publish as rp

    monkeypatch.setattr(rp, "max_issue", lambda: 3)
    h = host()
    monkeypatch.setattr(h.pool, "claim_bulk_noroom", lambda names: [None] * len(names), raising=False)
    h.ask(A, _text(1, 5))
    assert h.places(A) == [0] * 5
    del h.pool.claim_bulk_noroom
    U._k2b_publish_chunk(h.tree, h.reqs[A])
    assert h.places(A) == [PAGES] * 3 + [0] * 2
    h.land()
    U._k2b_publish_chunk(h.tree, h.reqs[A])
    assert h.places(A) == [PAGES] * 5


def test_a_node_longer_than_host_ram_does_not_empty_it(host):
    """It cannot be saved whatever goes for it."""
    h = host()
    h.talk(A, _text(1, 10)), h.ask(C, _text(2, 1), seconds=0.0)
    h.writer(30.0)
    before = h.places(A)
    assert h.tree._w3_arena_spill(h.pool, PLACES + 1, claimer=h.nodes(C)[0]) == 0 and h.places(A) == before
    assert h.tree._w3_arena_spill(h.pool, PAGES, claimer=h.nodes(C)[0]) == PAGES and sum(h.places(A)) == sum(before) - PAGES


# -- who keeps his places ------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("runs", [False, True])
def test_nobody_gives_up_what_the_disk_does_not_have(host, runs):
    h, a = host(), _text(1, 4)
    h.ask(A, a, seconds=0.0)                                                             # the writer has not been there
    if not runs:
        h.end(A)
    whole = lambda: [all(os.path.exists(h.file(x)) for x in h.names[A][i: i + PAGES]) for i in range(0, 4 * PAGES, PAGES)]  # noqa: E731
    assert h.on_the_disk(A, a) == 0 and lr.release(h.tree, h.pool, 8) == 0 and h.places(A) == [PAGES] * 4
    while sum(whole()) < 2:
        h.writer(0.1)
    done = whole()
    assert sum(done) == 2 and lr.release(h.tree, h.pool, 4 * PAGES) == 2 * PAGES and h.places(A) == [0 if x else PAGES for x in done]
    h.writer(30.0)
    assert lr.release(h.tree, h.pool, 4 * PAGES) == 2 * PAGES and h.places(A) == [0] * 4
    assert h.comes_back(A) == 4 * PAGES == h.on_the_disk(A, a)


def _forget_the_copies(h, rid, passes):
    """As if the writer had not been at these nodes yet."""
    for i in passes:
        slots = [int(s) for s, _ in h.kv.find_slots([h.be._get_suffixed_key(x) for x in h.names[rid][i * PAGES: (i + 1) * PAGES]])]
        l3s.arrays(h.kv)[0][slots], h.kv._l3wb_sec[0][slots] = -1, -1


def test_a_node_above_pages_without_a_copy_goes_behind_the_others(host):
    """On its way off the card it would take them with it, or be copied once more. Is there nobody else, it goes all the same, the first of its conversation first: that one leaves the card last."""
    h = host()
    h.talk("old", _text(1, 4)), h.talk("new", _text(2, 1)), h.ask("runs", _text(3, 1))
    h.writer(30.0)
    _forget_the_copies(h, "old", [3])
    here = lambda: [h.places(x) for x in ("old", "new", "runs")]  # noqa: E731
    assert lr.release(h.tree, h.pool, PAGES) == PAGES and here() == [[PAGES] * 4, [0], [PAGES]]
    assert lr.release(h.tree, h.pool, PAGES) == PAGES and here() == [[0] + [PAGES] * 3, [0], [PAGES]]
    assert lr.release(h.tree, h.pool, 4 * PAGES) == 3 * PAGES and here() == [[0, 0, 0, PAGES], [0], [0]]


def test_a_page_that_never_gets_a_copy_holds_nobody_else_up(host):
    """Its index page is nowhere, so it can never go to the disk (``l3_secured.mark_unpairable``). It keeps its place; the nodes in front of it do not wait for it."""
    h = host()
    h.talk("old", _text(1, 3), seconds=0.0), h.talk("new", _text(2, 1), seconds=0.0)
    name = h.names["old"][2 * PAGES + 1]
    (slot, _st), = h.kv.find_slots([h.be._get_suffixed_key(name)])
    (its_index, _st), = h.index.find_slots([h.be._get_suffixed_key(name + f".{PoolName.QSA_INDEXER}")])
    h.index.free_slots([its_index], reason="test")
    l3s.mark_unpairable(h.kv, [slot], h.kv.slot_gens_np([slot]), final=True)
    h.writer(30.0)
    assert not os.path.exists(h.file(name)) and l3s.unpairable_mask(h.kv, [slot]).all()
    assert lr.release(h.tree, h.pool, PAGES) == PAGES and (h.places("old"), h.places("new")) == ([PAGES, 0, PAGES], [PAGES])
    assert lr.release(h.tree, h.pool, 4 * PAGES) == 2 * PAGES and (h.places("old"), h.places("new")) == ([0, 0, PAGES], [0])


@pytest.mark.parametrize("runs", [False, True])
def test_a_node_above_one_that_is_held_keeps_its_copy_and_the_card_gets_its_room(host, runs):
    """The reason for W3-KEEP-PAYABLE: a node without a copy leaves the card only with all that lies below it. Is something there held in host RAM -- a read of it is under way --, the node cannot go, and where host RAM is full
    of what the disk does not have, it gets no new copy either. The next prompt finds no room: "Prefill out of memory"."""
    h = host(card=8 * PASS, places=4 * PAGES)
    h.ask(A, _text(1, 4))
    if not runs:
        h.end(A)
    h.writer(30.0)
    first = h.nodes(A)
    held = first[2]
    held.component_data[KV].host_lock_ref += 1
    kept = Counter()
    assert _asked(h, kept) == [(A, 3)] and dict(kept) == {"held": PAGES, "held_below": 2 * PAGES}
    assert lr.release(h.tree, h.pool, 4 * PAGES) == PAGES and h.places(A) == [PAGES] * 3 + [0]
    if runs:
        h.end(A)
    h.ask(C, _text(2, 8), seconds=0.0)                                                   # the whole card (``room_on_the_card`` asserts that it gets it), and the writer does not come to its pages
    assert not any(n is not None and n.component_data[KV].value is not None for n in h.nodes(A))
    held.component_data[KV].host_lock_ref -= 1
    assert held.component_data[KV].host_value is not None, "what somebody reads was taken from him"


def test_a_copy_that_is_being_made_below_counts_while_nobody_uses_the_nodes(host):
    h = host()
    h.talk(A, _text(1, 3)), h.ask(C, _text(2, 3))
    h.writer(30.0)
    for rid in (A, C):
        n = h.nodes(rid)[2]
        h.tree.ongoing_write_through[n.id] = types.SimpleNamespace()
    kept = Counter()
    assert _asked(h, kept) == [(C, 1), (C, 0)], "its request runs: nobody wants these off the card, and the copy is through in a moment"
    assert dict(kept) == {"being_written": 2 * PAGES, "held_below": 2 * PAGES}


def test_a_page_read_past_host_ram_counts_as_on_the_disk_where_it_lies(host):
    """A node of which two pages came straight from the disk to the card, for want of room: its other pages kept their places for good."""
    h, a = host(), _text(1, 2)
    h.talk(A, a)
    h.writer(30.0)
    node = h.nodes(A)[1]
    cd, names = node.component_data[KV], node.hash_value
    stems = [h.be._get_suffixed_key(x) for x in names[-2:]]
    disk = kvp.REGISTRY.alloc(names[-2:], stems, [h.file(x) for x in names[-2:]], B.KV_TOTAL)
    h.pool.free(cd.host_value[-2 * PAGE:])
    cd.host_value = torch.cat([cd.host_value[:-2 * PAGE], *[kvp.disk_ids(d, PAGE) for d in disk]])
    try:
        said = h.pool.secure_rows_to_l3_batch([cd.host_value, h.nodes(A)[0].component_data[KV].host_value])
        assert [(x["pages"], x["on_disk"], x["lost"]) for x in said] == [(PAGES, PAGES, 0)] * 2
        assert h.pool.secure_rows_to_l3(cd.host_value)["pages"] == PAGES
        h.be._l3idx.remove(stems[:1])                                                    # the cap took its file: only as long as it is held open is it anywhere
        assert [x["lost"] for x in h.pool.secure_rows_to_l3_batch([cd.host_value])] == [1]
        assert lr.release(h.tree, h.pool, PAGES) == PAGES and h.places(A) == [0, PAGES], "the other node gave way"
        h.be._l3idx.add(stems[:1])
        assert lr.release(h.tree, h.pool, PAGES) == PAGES - 2 and h.places(A) == [0, 0] and kvp.REGISTRY.live() == 0
    finally:
        kvp.REGISTRY.release(disk)


# -- on the disk, and nowhere else ---------------------------------------------------------------------------------------------------------------------------------------------------------------
def _candidates(h, rid, node=0):
    """The places of a node's pages as the arena's clock hands them out: nobody refers to them."""
    n = h.nodes(rid)[node]
    assert lr.release(h.tree, h.pool, 1) and n.component_data[KV].host_value is None
    return h.kv.evict_candidates(PAGES)


@pytest.mark.parametrize("when", ["before the cap asks", "between its question and the index", "between the index and the file", "between the file and its last word"])
def test_the_cap_and_somebody_who_gives_the_place_away_meet(host, monkeypatch, when):
    """The disk store's cap takes the oldest page, and in the same moment the scheduler gives the page's place in host RAM away because the disk has it. The page has to be in one of the two at the end."""
    h, a = host(), _text(1, 1)
    h.talk(A, a)
    h.writer(30.0)
    monkeypatch.setattr(l3s, "_hand_thread_start", lambda: None)                         # (the thread that makes a relied-on file the youngest comes when the test lets it)
    cands = _candidates(h, A)
    name = next(x for x in h.names[A] if h.kv.slot_stem(cands[0][0]) == h.be._get_suffixed_key(x))
    stem, path, ev, idx = h.be._get_suffixed_key(name), h.file(name), h.be._evictor, h.be._l3idx
    l3s._PROMOTE.clear()
    said = []

    def give_away():
        if not said:
            said.append(l3s.verify_candidates(h.kv, cands[:1], h.be)["mask"][0])

    remove, unlink, gone = idx.remove, os.remove, ev._on_evict
    if when == "before the cap asks":
        give_away()
    elif when == "between its question and the index":
        monkeypatch.setattr(idx, "remove", lambda s: (give_away(), remove(s))[1])
    elif when == "between the index and the file":
        monkeypatch.setattr(os, "remove", lambda p, *k: (give_away() if p == path else None, unlink(p, *k))[1])
    else:
        monkeypatch.setattr(ev, "_on_evict", lambda s: (give_away(), gone(s))[1])
    with ev._lock:
        outcome, _ = ev._evict_one_lru_locked(only_stem=stem)
    monkeypatch.undo()
    assert len(said) == 1
    given, there = said[0], os.path.exists(path)
    assert there or not given, "the place is somebody else's and the file is gone"
    assert (given, there, outcome) == ((True, True, "skipped") if when in ("before the cap asks", "between its question and the index") else (False, False, "evicted"))
    assert idx.has([stem]) == [there]
    if there:
        assert next(reversed(ev._lru)) == stem, "it goes behind all the others"
        assert l3s._promote_drain() >= 1 and not l3s.relied_on(h.be, stem)
        with ev._lock:
            assert ev._evict_one_lru_locked(only_stem=stem)[0] == "evicted", "from now on it is a file like every other"


def test_what_is_relied_on_stays_named_until_its_file_is_the_youngest(host, monkeypatch):
    h = host()
    h.talk(A, _text(1, 1))
    h.writer(30.0)
    monkeypatch.setattr(l3s, "_hand_thread_start", lambda: None)
    cands = _candidates(h, A)
    l3s._PROMOTE.clear()                                                                 # (the release has named them already)
    assert all(l3s.verify_candidates(h.kv, cands, h.be)["mask"])
    stems = [h.kv.slot_stem(c[0]) for c in cands]
    real, seen = h.be._l3_refresh_kept, []
    monkeypatch.setattr(h.be, "_l3_refresh_kept", lambda s, mtime=True: (seen.append([l3s.relied_on(h.be, x) for x in s]), real(s, mtime=mtime))[1])
    l3s._promote_drain()
    assert seen == [[True] * len(stems)] and not any(l3s.relied_on(h.be, x) for x in stems)
    monkeypatch.setattr(l3s, "PROMOTE_MAX", 0)
    assert not any(l3s.verify_candidates(h.kv, cands, h.be)["mask"]), "a page that could not be named keeps its place"


def _taken_by_the_cap(h, name):
    ev, stem = h.be._evictor, h.be._get_suffixed_key(name)
    l3s._promote_drain()
    with ev._lock:
        assert ev._evict_one_lru_locked(only_stem=stem)[0] == "evicted"


def test_a_page_the_cap_took_since_is_copied_again_before_the_card_lets_go_of_it(host):
    """A node gave its copy in host RAM up for its files and rests on the card. The disk's cap takes one of them, and the next prompt takes the card."""
    h = host()
    h.talk(A, _text(1, 2)), h.talk(C, _text(2, 8))                                       # host RAM is full to the last place
    h.writer(30.0)
    assert lr.release(h.tree, h.pool, 2 * PAGES) == 2 * PAGES and h.places(A) == [0, 0]
    h.talk("chatcmpl-d", _text(3, 2))                                                    # ... and again
    h.writer(30.0)
    assert ap._arena_free_slots(h.kv) == 0 and h.places(A) == [0, 0]
    first, last = h.nodes(A)
    assert first.l3_present and last.l3_present
    _taken_by_the_cap(h, h.names[A][PAGES + 3])
    h.tree._evict_device_leaf(last, Counter())
    assert last.evicted and h.places(A) == [0, PAGES]
    assert h.comes_back(A) == 2 * PAGES


def test_a_page_of_our_own_measurements_is_not_copied_again_because_the_disk_does_not_have_it(host):
    """It is to stay off the disk (``l3_own_requests``): it gives way like one that lies there, and nobody misses its file."""
    h, ours = host(), "pdv100-a"
    h.now += 2 * own.GRACE_S                                                             # (no real request is about)
    h.talk(ours, _text(1, 2))
    h.writer(30.0)
    assert h.on_the_disk(ours, _text(1, 2)) == 0
    assert lr.release(h.tree, h.pool, 2 * PAGES) == 2 * PAGES == h.pool.make_secured_room(2 * PAGES) and h.places(ours) == [0, 0]
    before = sum(h.copied.values())
    h.tree._evict_device_leaf(h.nodes(ours)[1], Counter())
    h.land()
    assert sum(h.copied.values()) == before and [n is None for n in h.nodes(ours)] == [False, True] and h.comes_back(ours) == 0


@pytest.mark.parametrize("on", [True, False], ids=["with the rule", "as before"])
def test_what_lies_on_the_disk_leaves_the_card_without_another_copy(host, monkeypatch, on):
    """A node that gave its copy up leaves the card. There is room in host RAM: it was copied there once more, and the prompt that needs its rows waited for the copy. With the rule there is always a little room."""
    h, a = host(), _text(1, 3)
    h.talk(A, a)
    h.writer(30.0)
    assert lr.release(h.tree, h.pool, 3 * PAGES) == 3 * PAGES == h.pool.make_secured_room(3 * PAGES) and ap._arena_free_slots(h.kv) == PLACES
    monkeypatch.setenv("FLLIPER_FORMHP_L2_ROOM", str(int(on)))
    free, before = h.alloc.available_size(), sum(h.copied.values())
    h.tree.evict(EvictParams(num_tokens=PASS))
    assert not on or h.alloc.available_size() == free + PASS, "its rows are there at once"
    h.land()
    assert sum(h.copied.values()) - before == (0 if on else PAGES)
    assert h.comes_back(A) == 3 * PAGES == h.on_the_disk(A, a)


ATTR = "user.flliper.sum"


@pytest.fixture()
def takes_sums(tmp_path):
    """A directory whose files take attributes (a container's own /tmp may not)."""
    for root in (tmp_path, Path("/dev/shm"), Path.cwd()):
        d = root / f"l2-room-{os.getpid()}-{tmp_path.name}"
        try:
            d.mkdir()
            (d / "probe").write_bytes(b"x")
            os.setxattr(d / "probe", ATTR, b"x")
        except OSError:
            shutil.rmtree(d, ignore_errors=True)
            continue
        yield d
        shutil.rmtree(d, ignore_errors=True)
        return
    pytest.skip("no filesystem here takes attributes")


def test_a_file_that_cannot_speak_for_itself_is_written_again_before_anybody_relies_on_it(host, takes_sums):
    """A page an older server wrote has no checksum. Once its place in host RAM is given away, a read of the file has to be able to tell that it is not what was written."""
    h, a = host(root=takes_sums), _text(1, 1)
    h.talk(A, a)
    h.writer(30.0)
    paths, before = [h.file(x) for x in h.names[A]], h.be._evictor._directory_bytes_locked()
    for p in paths[:3]:
        os.removexattr(p, ATTR)
    with open(paths[0], "r+b") as f:
        f.write(b"\xff" * 8)                                                             # other bytes than host RAM has, and nobody could tell
    with open(paths[3], "r+b") as f:
        f.truncate(B.KV_TOTAL // 2)                                                      # no page: it ended early
    old = [os.stat(p).st_ino for p in paths]
    slots = [int(s) for s, _ in h.kv.find_slots([h.be._get_suffixed_key(x) for x in h.names[A]])]
    _forget_the_copies(h, A, [0])                                                        # (as behind a start: the writer sees these pages for the first time)
    assert not l3s.secured(h.kv, slots, h.be).any()
    h.writer(3.0)
    assert l3s.secured(h.kv, slots, h.be).all() and h.on_the_disk(A, a) == PAGES == h.comes_back(A)
    assert all(len(os.getxattr(p, ATTR)) == 24 for p in paths) and h.be._evictor._directory_bytes_locked() == before
    once = [os.stat(p).st_ino for p in paths]
    assert [a == b for a, b in zip(once, old)] == [False] * 4 + [True] * 4, "a file that can speak for itself is left alone"
    _forget_the_copies(h, A, [0])                                                        # (the start after this one)
    h.writer(3.0)
    assert l3s.secured(h.kv, slots, h.be).all() and [os.stat(p).st_ino for p in paths] == once, "written again once, and never after that"
    assert not [x for x in Path(h.be.file_path).rglob("*") if "csumbad" in x.name]
    pio, out = pageio.load(), np.zeros(B.KV_TOTAL, dtype=np.uint8)
    read = lambda p: pio.read_pages([p], [B.KV_TOTAL], [((0, B.KV_TOTAL),)], [out.ctypes.data], False)  # noqa: E731
    assert read(paths[0]) == [0]
    with open(paths[0], "r+b") as f:
        f.write(b"\xff")
    assert read(paths[0]) == [5], "a read of it can tell"


def test_a_file_that_does_not_leave_the_disk_is_not_relied_on(host, takes_sums, monkeypatch):
    h = host(root=takes_sums)
    h.talk(A, _text(1, 1))
    h.writer(30.0)
    for x in h.names[A]:
        os.removexattr(h.file(x), ATTR)
    slots = [int(s) for s, _ in h.kv.find_slots([h.be._get_suffixed_key(x) for x in h.names[A]])]
    _forget_the_copies(h, A, [0])

    def stays(stems, lock=False):
        raise OSError("read-only")

    monkeypatch.setattr(h.be._evictor, "drop_named", stays)
    h.writer(3.0)
    assert not l3s.secured(h.kv, slots, h.be).any() and lr.release(h.tree, h.pool, PAGES) == 0 and h.places(A) == [PAGES]
    monkeypatch.setattr(pageio.load(), "sum_files", lambda paths, total: [3] * len(paths))       # no attributes at all here: as before (the server said so when it started)
    h.writer(3.0)
    assert l3s.secured(h.kv, slots, h.be).all()


def test_a_file_the_index_does_not_know_has_to_speak_for_itself_too(host, takes_sums):
    """Right behind a start the index does not name every file yet, and the writer finds one that is there."""
    h, a = host(root=takes_sums), _text(1, 1)
    h.talk(A, a)
    h.writer(30.0)
    paths, stems = [h.file(x) for x in h.names[A]], [h.be._get_suffixed_key(x) for x in h.names[A]]
    os.removexattr(paths[0], ATTR)
    kept = os.stat(paths[1]).st_ino
    h.be._evictor.forget(stems[:2]), h.be._l3idx.remove(stems[:2])
    _forget_the_copies(h, A, [0])
    h.writer(3.0)
    assert l3s.secured(h.kv, [int(s) for s, _ in h.kv.find_slots(stems)], h.be).all() and h.on_the_disk(A, a) == PAGES == h.comes_back(A)
    assert len(os.getxattr(paths[0], ATTR)) == 24 and os.stat(paths[1]).st_ino == kept


@pytest.mark.parametrize("known", [True, False])
def test_the_writer_of_what_the_clock_handed_over_writes_such_a_file_again_too(host, takes_sums, known):
    h, a = host(root=takes_sums), _text(1, 1)
    h.talk(A, a)
    h.writer(30.0)
    os.removexattr(h.file(h.names[A][0]), ATTR)
    cands = _candidates(h, A)
    if not known:                                                                        # (right behind a start the index does not name it yet)
        stem = h.be._get_suffixed_key(h.names[A][0])
        h.be._evictor.forget([stem]), h.be._l3idx.remove([stem])
    first = [c for c in cands if h.kv.slot_stem(c[0]) == h.be._get_suffixed_key(h.names[A][0])]
    said = h.be.arena_secure_to_disk(h.kv, first)
    assert (said["written"], said["on_disk"], said["lost"]) == (1, 0, 0) and len(os.getxattr(h.file(h.names[A][0]), ATTR)) == 24
    said = h.be.arena_secure_to_disk(h.kv, first)
    assert (said["written"], said["on_disk"], said["lost"]) == (0, 1, 0) and h.on_the_disk(A, a) == PAGES


# -- beside a prompt -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("on", [True, False], ids=["with the rule", "as before"])
def test_with_room_on_the_card_nothing_is_written_beside_a_prompt(host, monkeypatch, on):
    """It is three times as long as host RAM and takes 51 seconds. The card keeps all of it, so nothing is in danger; the copies are made behind it."""
    monkeypatch.setenv("FLLIPER_FORMHP_L2_ROOM", str(int(on)))
    h, a = host(), _text(1, 30)
    h.ask(A, a)
    assert len(a) // PASS * 1.7 > 3 * pf.MAX_WAIT_S, "the time limit would have come three times"
    if not on:
        assert h.beside > 0
        return
    assert h.beside == 0 == h.on_the_disk(A, a) and pf.STATS["beside_limit"] == 0
    h.end(A)
    h.rests(60.0)
    assert h.beside == 0 and h.on_the_disk(A, a) == 240 == h.comes_back(A)


def test_without_room_everything_has_a_copy_before_it_leaves_the_card(host):
    """The first conversation had no time to be saved, and the next one takes the card."""
    h, a, c = host(), _text(1, 30), _text(2, 30)
    h.talk(A, a)
    assert h.beside == 0 and sum(h.places(A)) == PLACES and h.on_the_disk(A, a) == 0, "two thirds of it are on the card alone"
    left, demote = [], h.tree._evict_to_host
    h.tree._evict_to_host = lambda n, tracker=None: (left.append(n), demote(n, tracker))[1]
    h.ask(C, c)
    assert h.beside > 0 and len(left) >= 20 and not h.lost
    assert h.comes_back(A) == 240, "every page of it is in host RAM or on the disk"


def test_what_has_a_copy_makes_the_room_and_nothing_is_written_beside_the_prompt(host):
    """The same two, but the first one had its time: the second one takes its place on the card, and the writer stands all the same."""
    h, a, c = host(), _text(1, 30), _text(2, 30)
    h.talk(A, a)
    h.rests(60.0)
    assert h.on_the_disk(A, a) == 240
    h.ask(C, c)
    gone = sum(n is None or n.component_data[KV].value is None for n in h.nodes(A))
    assert gone >= 20 and h.beside == 0 and not h.lost and h.comes_back(A) == 240


def test_the_places_are_for_what_has_to_leave_and_the_prompt_itself_waits(host, monkeypatch):
    """While the first conversation is in danger the second one takes no place in host RAM: the card keeps what is being read. When it is through its own beginning is saved."""
    h = host()
    h.talk(A, _text(1, 30))
    taken, publish = [], U._k2b_publish_chunk

    def seen(tree, req):
        stats = publish(tree, req)
        taken.append((stats["issued"], stats["deferred"]))
        return stats

    monkeypatch.setattr(U, "_k2b_publish_chunk", seen)
    h.ask(C, _text(2, 30))
    assert [x for x, _ in taken[:-1]] == [0] * 29 and taken[-1][0] >= PLACES // PAGES - 1
    assert [y for _, y in taken[:3]] == [1, 2, 3], "named for later"


def test_what_the_rest_of_a_prompt_takes_from_whom(host):
    """Free rows first, then nodes with a copy, from the end of a conversation on; the rest would have to come from a node without one, if there is any."""
    h = host()
    h.talk(A, _text(1, 10))                                                              # host RAM has all of it
    free = h.alloc.available_size()
    assert free == CARD - 10 * PASS and [lr._unpaid(h.tree, free + k * PASS) for k in (0, 10, 11)] == [0, 0, 0]
    shared = _text(1, 2) + _text(5, 1)                                                   # goes on from the second pass of it, and finds no place
    h.ask("b", shared, seconds=0.0), h.end("b")
    assert h.places("b") == [PAGES, PAGES, 0]
    free = h.alloc.available_size()
    assert free == CARD - 11 * PASS and [lr._unpaid(h.tree, free + k * PASS) for k in (8, 9, 11)] == [0, PASS, 3 * PASS], "what lies above a node without a copy cannot go in front of it"
    reads, bare = h.nodes(A)[4], h.nodes("b")[2]
    lock = h.tree.inc_lock_ref(reads)                                                    # somebody goes on from here
    assert [lr._unpaid(h.tree, free + k * PASS) for k in (5, 6)] == [0, PASS]
    h.tree.dec_lock_ref(reads, lock.to_dec_params())
    for name, copy in (("l3_present", True), ("write_through_pending_id", 1)):           # on the disk; on its way to host RAM
        old = getattr(bare, name)
        setattr(bare, name, copy)
        assert lr._unpaid(h.tree, free + 11 * PASS) == 0, name
        setattr(bare, name, old)
    assert lr._unpaid(h.tree, free + 11 * PASS) == 3 * PASS


def test_a_measurement_of_our_own_needs_no_writer(host):
    """Nobody wants its pages on the disk, so their places in host RAM can be given away as they are."""
    h, ours = host(), "pdv100-a"
    h.now += 2 * own.GRACE_S
    h.talk(ours, _text(1, 30))
    h.writer(0.5)                                                                        # (it has to hear once whose they are)
    assert sum(h.places(ours)) <= PLACES and lr._unpaid(h.tree, CARD) == 0
    h.ask("pdv100-b", _text(2, 30))
    assert h.beside == 0


def test_every_chunk_has_a_word_for_the_writer(host, monkeypatch):
    """The last one of a prompt, too, and it holds for two passes: that is how long nobody speaks at a prompt's end."""
    h, said = host(), []
    monkeypatch.setattr(pf, "fits", lambda s: said.append(s))
    h.ask(A, _text(1, 1)), h.ask(C, _text(2, 3))
    assert said == [2 * lr.NEED_S] * 4 and lr.NEED_S > 1.7


def test_whoever_comes_next_finds_room_without_a_loss(host):
    """The first conversation had no time to be saved. Then prompts of a single pass come one behind the other, without a pause: none of them needs what the first one has, all together they do. The writer is called while there is still
    room for three."""
    h, a = host(), _text(1, 30)
    h.talk(A, a)
    free, before = h.alloc.available_size() // PASS, []
    for i in range(16):
        h.talk(f"one-{i}", _text(50 + i, 1))
        before.append(h.beside)
    assert free == 10 and before[5] == 0 < before[7], "six of them leave four passes free, the seventh three, the eighth two"
    assert not h.lost and h.there(A) == 240 and all(h.there(f"one-{i}") == PAGES for i in range(16))
    assert any(n is None or n.component_data[KV].value is None for i in range(16) for n in h.nodes(f"one-{i}")), "nobody had to leave: nothing is tested here"


def test_an_empty_card_that_is_too_small_calls_nobody(host):
    """Nothing rests there, so nothing is in danger: where the rows come from is not the write-behind's business."""
    h = host(card=8 * PASS, places=4 * PAGES)
    h.ask(A, _text(1, 7))
    assert lr._unpaid(h.tree, CARD) == 0 and h.beside == 0


@pytest.mark.parametrize("on", [True, False], ids=["with the rule", "as before"])
def test_a_node_that_is_lost_calls_the_writer_for_the_next_one(host, monkeypatch, on):
    """Host RAM is full of what the disk does not have, and the card is wanted at once. (The first pass of a prompt takes its rows before its first chunk can look.) As long as others can pay nobody is called."""
    h, called = host(), []
    h.talk(A, _text(1, 10), seconds=0.0), h.talk(C, _text(2, 1), seconds=0.0)
    monkeypatch.setenv("FLLIPER_FORMHP_L2_ROOM", str(int(on)))
    monkeypatch.setattr(pf, "need", lambda *s: called.append(s))
    assert h.places(C) == [0]
    h.tree.evict(EvictParams(num_tokens=10 * PASS))
    assert h.there(C) == PAGES and not h.lost and called == []
    h.tree.evict(EvictParams(num_tokens=PASS))
    assert h.there(C) == 0 and len(h.lost) == 1 and called == ([(lr.NEED_S,)] if on else [])


def test_the_log_names_the_prompt_the_writer_works_beside(host, caplog):
    h = host()
    with caplog.at_level("INFO", logger=lr.logger.name):
        h.talk(A, _text(1, 30))
        said = lambda: [r.getMessage() for r in caplog.records if "works beside the prompt" in r.getMessage()]  # noqa: E731
        assert not said()
        h.ask(C, _text(2, 30))
    (line,) = said()
    assert line.startswith(f"{lr.MARK} rid={C} {32 * PASS} more rows of the card are wanted ({3 * PASS} of them for whoever comes next); {9 * PASS} are free, and nodes with a copy cannot pay {23 * PASS}:")


@pytest.mark.parametrize("on", [True, False], ids=["with the rule", "as before"])
def test_a_turns_end_that_finds_no_place_calls_nobody(host, monkeypatch, on):
    """Its rows stay on the card. (Host RAM is full of pages without a copy to which nobody refers.)"""
    h, called = host(), []
    h.talk(A, _text(1, 10), seconds=0.0)
    monkeypatch.setenv("FLLIPER_FORMHP_L2_ROOM", str(int(on)))
    monkeypatch.setattr(h.kv, "ref_census", lambda: (0, 0, PLACES))
    h.ask(C, _text(2, 2), seconds=0.0)
    monkeypatch.setattr(pf, "need", lambda *a: called.append(a))
    h.end(C)
    assert h.places(C) == [0, 0] and bool(called) == (not on)


def test_a_request_says_what_is_still_to_come():
    """The two things that are read of it, on the server's own class."""
    from flliper.srt.managers.schedule_batch import Req
    from flliper.srt.sampling.sampling_params import SamplingParams

    req = Req(rid="r", origin_input_text="", origin_input_ids=array("q", range(100)), sampling_params=SamplingParams(temperature=0, max_new_tokens=8))
    req.init_next_round_input()
    req.set_extend_range(0, 64)
    assert len(req.full_untruncated_fill_ids) - req.extend_range.end == 36 and len(req.get_fill_ids()) == 64


def test_with_everything_on_the_disk_the_writer_is_not_called(host, monkeypatch):
    h, called = host(), []
    h.talk(A, _text(1, 10))
    h.writer(30.0)
    monkeypatch.setattr(pf, "need", lambda *a: called.append(1))
    h.ask(C, _text(2, 5), seconds=0.0)
    assert h.places(C) == [PAGES] * 5 and called == []


def test_the_switch_takes_it_back_while_the_server_runs(host, monkeypatch):
    h = host()
    h.talk(A, _text(1, 10))
    h.writer(30.0)
    asked = []
    real = lr.release
    monkeypatch.setattr(lr, "release", lambda *a, **k: asked.append(1) or real(*a, **k))
    monkeypatch.setenv("FLLIPER_FORMHP_L2_ROOM", "0")
    h.ask(C, _text(2, 1))
    assert h.places(C) == [0] and asked == []
    monkeypatch.setenv("FLLIPER_FORMHP_L2_ROOM", "1")
    h.ask(C, _text(2, 2))
    assert h.places(C) == [PAGES] * 2 and asked == [1]


def test_a_host_with_partners_keeps_the_old_way(host, monkeypatch):
    """Where others hold the same places, or have to let go of the same nodes, one of them does not decide alone."""
    h = host()
    assert lr.here(h.tree)
    monkeypatch.setattr(SF, "_formhp_host", lambda: False)
    assert not lr.here(h.tree)


def test_the_line_of_a_minute(host, caplog):
    h = host()
    h.talk(A, _text(1, 4))
    h.writer(30.0)
    lr.STATS.clear()
    lr._said[0] = h.now
    lines = lambda: [r.getMessage() for r in caplog.records if r.getMessage().startswith(lr.MARK)]  # noqa: E731
    with caplog.at_level("INFO"):
        assert lr.release(h.tree, h.pool, PAGES) == PAGES
        assert not lines(), "not yet a minute"
        h.now += 61
        assert lr.release(h.tree, h.pool, PAGES) == PAGES
    (line,) = lines()
    assert "asked 2 times for 16 places of host RAM, 16 let go of: 16 of nodes that rest on the card" in line and not lr.STATS
