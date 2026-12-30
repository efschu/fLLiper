# SPDX-License-Identifier: Apache-2.0
"""v100-1226 FORMHP-WRONG-SUM / FORMHP-NAN-PURGE: a page that is being taken out does not come back by its name.

An answer turns out wrong, and at once somebody asks with the same beginning. The tree lets nobody onto the nodes that go. The store in front of which it stands still finds their pages, for a page is looked up by the hash
of its text: a read would hang them into the tree as nodes nobody marked, a writer would take them for his own. He has to compute that part anew, and what he computed is found by the next one.

Real: the prefix tree, the host cache's controller with its threads, the store that finds pages by their names, the requests, the finding with everything it sets off; for the other models the direct store (FORMHP-L3D) with
its files, its lookup, its read and its insert; the arena in shared memory with the pool that claims its slots. The first store lies in files here: what the arena does when it is asked for pages (they go, unless
somebody holds them) is the fixture's. CPU only."""
from __future__ import annotations

import os
import sys
import time
import types
import unittest
from array import array

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "formhp"), os.path.join(os.path.dirname(HERE), "models")]

import pytest  # noqa: E402

import test_formhp_l3d_and_the_rebuild_1224 as L3T  # noqa: E402
import test_unified_radix_cache_unittest as UT  # noqa: E402
import test_v100_wrong_sum_1226 as WT  # noqa: E402
from test_formhp_l3d_1221 import _no_tier_left_behind  # noqa: E402, F401
from test_v100_answer_guard_1225 import _fresh  # noqa: E402, F401
from test_v100_wrong_sum_1226 import _book, arena  # noqa: E402, F401
from flliper.srt import formhp_pool_rebuild as RB  # noqa: E402
from flliper.srt import formhp_wrong_sum as WS  # noqa: E402
from flliper.srt.layers.moe import formhp_nan_purge as P  # noqa: E402
from flliper.srt.layers.moe import formhp_nan_response as NR  # noqa: E402
from flliper.srt.managers.schedule_batch import FINISH_LENGTH, Req  # noqa: E402
from flliper.srt.mem_cache import match_refusal_census as MC  # noqa: E402
from flliper.srt.mem_cache.base_prefix_cache import DecLockRefParams, EvictParams, InsertParams, MatchPrefixParams  # noqa: E402
from flliper.srt.mem_cache.radix_cache import RadixKey  # noqa: E402
from flliper.srt.runtime_context import get_context  # noqa: E402
from flliper.srt.sampling.sampling_params import SamplingParams  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

PAGE = 4
TEXT = list(range(100, 100 + 8 * PAGE))
MORE = list(range(500, 500 + 4 * PAGE))
#: where the first request began to compute itself: two pages of the text were there before it and are right
CLEAN = 2 * PAGE


class _Upstream(UT.UnifiedRadixCacheSuite, unittest.TestCase):
    """The set-up of the upstream's own tests of that tree."""

    __test__ = False
    cfg = UT.CacheConfig(page_size=PAGE, kv_size=512)

    def runTest(self):
        pass


class Shelf:
    def __init__(self, tmp_path):
        self.u, self.dir = _Upstream(), tmp_path
        self.cache, self.alloc, self.rows = UT.build_fixture(self.u.cfg)
        self.u._init_hicache(self.cache, storage_backend="file", storage_dir=str(tmp_path), prefetch_threshold=1)
        self.cache.cache_controller.mem_pool_host.backup_from_device_all_layer = lambda *a, **k: None       # (the copy from the card is a kernel of its own; nobody looks at the bytes here)
        self.store = self.cache.cache_controller.storage_backend
        self.held = set()                               # names somebody else holds in the host cache
        self.store.forget_pages = self.forget
        self.s = types.SimpleNamespace(tree_cache=self.cache, running_batch=types.SimpleNamespace(reqs=[]), last_batch=None, waiting_queue=[], chunked_req=None, aborts=[])
        self.s.abort_request = self.s.aborts.append

    def files(self, name):
        return list(self.dir.rglob(f"{name}*"))

    def forget(self, names, draft=None):
        """As the arena answers (``HiCacheFile.forget_pages`` over one is in test_v100_wrong_sum_1226): a node in the tree holds its pages."""
        held, nodes = set(self.held), list(self.cache.root_node.children.values())
        while nodes:
            n = nodes.pop()
            nodes += n.children.values()
            held.update(n.hash_value or ())
        for h in names:
            for f in self.files(h) if h not in held else ():
                f.unlink()
        return [h for h in names if h in held]

    def match(self, text):
        m = self.cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", text))))
        return m, len(m.device_indices) + int(m.host_hit_length)

    def compute(self, rid, text):
        """A request computes what the tree does not have of it. Its nodes are in the tree, its own until its next result, their pages in the host cache under their names."""
        m, have = self.match(text)
        new = self.alloc.alloc(len(text) - have)
        assert int(m.host_hit_length) == 0 and new is not None
        self.cache.insert(InsertParams(key=RadixKey(array("q", text)), value=UT.torch.cat([m.device_indices, new])))
        r = Req(rid=rid, origin_input_text="", origin_input_ids=array("q", text), sampling_params=SamplingParams(temperature=0, max_new_tokens=8))
        r.output_ids, r.extra_key, r.prefix_indices = array("q"), None, m.device_indices
        m, have = self.match(text)
        assert have == len(text)
        r.last_node, r.new_rows = m.last_device_node, m.device_indices[-len(new):].tolist()
        r.lock = self.cache.inc_lock_ref(r.last_node)
        self.u._backup_node(self.cache, r.last_node)
        self.u._write_path_to_l3(self.cache, r.last_node)
        self.u._flush_l3_backups(self.cache)
        self.s.running_batch.reqs.append(r)
        return r

    def result(self, r):
        """Its next result is there: it is over and lets go of its nodes."""
        r.finished_reason = r.finished_reason or FINISH_LENGTH(length=0)
        self.cache.dec_lock_ref(r.last_node, DecLockRefParams(swa_uuid_for_lock=getattr(r.lock, "swa_uuid_for_lock", None)))
        self.s.running_batch.reqs.remove(r)

    def names(self, text):
        return P._text_pages(self.cache, types.SimpleNamespace(origin_input_ids=text, output_ids=[]), 0)

    def tick(self):
        """Between two rounds, as round_tick has it."""
        WS.take(self.s)
        if P.pending():
            P.scheduler_tick(self.s)

    def found(self, count, r):
        """The sum of the pass that computed the request's part does not come out."""
        WT._launch(r, lens=[len(r.origin_input_ids) - len(r.prefix_indices)])
        WS.found("FORMHP-PASS-TALLY", count[0], len(r.origin_input_ids) - len(r.prefix_indices), None, WS.latest())
        self.tick()

    def ask(self, rid, text):
        """Somebody asks: the match, and the store is asked for the rest. -> (tokens the tree has, is something being read)"""
        m, have = self.match(text)
        node = m.last_host_node
        self.cache.prefetch_from_storage(rid, node, array("q", text[have:]), node.get_last_hash_value(), None)
        return have, rid in self.cache.ongoing_prefetch

    def landed(self, rid, n):
        """The controller's thread has the bytes; nobody has looked at them yet."""
        op, end = self.cache.ongoing_prefetch[rid].operation, time.monotonic() + 10
        while op.completed_tokens < n and time.monotonic() < end:
            time.sleep(0.002)
        assert op.completed_tokens == n

    def read(self, rid):
        self.u._run_prefetch_to_completion(self.cache, rid)
        self.cache.drain_storage_control_queues()

    def out_of_the_tree(self):
        self.cache.evict(EvictParams(num_tokens=1 << 20))
        self.cache.evict_host(1 << 20)
        assert not self.cache.root_node.children


@pytest.fixture
def shelf(tmp_path, monkeypatch):
    monkeypatch.setattr(get_context(), "_server_args", get_context()._server_args)
    s = Shelf(tmp_path)
    s.compute("before", TEXT[:CLEAN])
    yield s
    s.u.doCleanups()


def _anew(s, count, first):
    """The part is nobody's, the store is empty of it, the disk takes pages; whoever computes it now is found by the next one, in the tree and by a read that begins now."""
    assert not P.pending() and not NR.kv_l3_blocked()
    assert s.match(TEXT + MORE)[1] == CLEAN and not any(s.files(h) for h in s.names(TEXT + MORE)[CLEAN // PAGE:])
    b = s.compute("b", TEXT + MORE)
    assert len(b.new_rows) == len(TEXT + MORE) - CLEAN
    m, have = s.match(TEXT + MORE)
    assert have == len(TEXT + MORE) and m.device_indices[CLEAN:].tolist() == b.new_rows
    for r in list(s.s.running_batch.reqs):
        s.result(r)
    s.out_of_the_tree()
    assert s.ask("d", TEXT + MORE) == (0, True)
    s.read("d")
    assert s.match(TEXT + MORE)[1] == len(TEXT + MORE), "right pages are refused"
    s.cache.sanity_check()


# -- the models with a host cache -----------------------------------------------------------------------------------------------------------------
def test_found_and_at_once_somebody_asks_with_the_same_beginning(shelf, _book):
    """The nodes are the ended request's until its next result: marked, still in the tree, their pages whole in the store."""
    s = shelf
    a = s.compute("a", TEXT)
    s.found(_book, a)
    assert {x.rid for x in s.s.aborts} == {"a"} and P.pending() and all(s.files(h) for h in s.names(TEXT)), "the pages are gone already: nothing is tested here"
    before = MC.PREFETCH_GATE_COUNTS.get("taken_out", 0)
    assert s.ask("b", TEXT + MORE) == (CLEAN, False), "the wrong pages are read back"
    assert MC.PREFETCH_GATE_COUNTS.get("taken_out", 0) == before + 1 and "taken_out" in MC.PREFETCH_INTAKE_PARTITION
    s.result(a)
    s.tick()
    _anew(s, _book, a)


@pytest.mark.parametrize("held", [False, True], ids=["nobody holds a page", "somebody holds one"])
def test_a_read_that_was_under_way_when_it_was_found_brings_nothing_back(shelf, _book, caplog, held):
    """The nodes had left the tree before the sum was known, their pages were in the store: a read of them stands complete when the finding comes. Its nodes would be new ones."""
    s = shelf
    a = s.compute("a", TEXT)
    s.result(a)
    s.result(s.s.running_batch.reqs[0])
    s.out_of_the_tree()
    assert s.ask("b", TEXT) == (0, True)
    s.landed("b", len(TEXT))
    names = s.names(TEXT)
    s.held = {names[5]} if held else set()
    s.found(_book, a)
    assert P.pending() is held and NR.kv_l3_blocked() is held, "a page somebody holds is asked for again, and the disk waits for it"
    assert [bool(s.files(h)) for h in names] == [i < CLEAN // PAGE or i == 5 and held for i in range(len(names))], "the pages of a text whose nodes are gone stay in the store"
    s.read("b")
    assert "READ REFUSED rid=b" in caplog.text and s.match(TEXT)[1] == 0, "the wrong pages are in the tree, and nobody marks them"
    s.held.clear()
    s.tick()
    s.compute("before", TEXT[:CLEAN])
    _anew(s, _book, a)


def test_a_node_of_which_one_page_was_never_filled_is_read_again(shelf, caplog):
    """FORMHP-PAGE-AGAIN marks it, too. There the pages are right but one, and its file lies aside: the request that asked for it goes back into the queue and reads them again, at once."""
    s = shelf
    a = s.compute("a", TEXT)
    for r in list(s.s.running_batch.reqs):
        s.result(r)
    assert P.queue_nodes(s.cache, [a.last_node], "a page that was never filled", "page-again") >= 1 and P.pending()
    assert s.ask("b", TEXT) == (CLEAN, True), "a whole conversation is computed again for one page"
    s.landed("b", len(TEXT) - CLEAN)
    s.tick()
    assert not P.pending() and s.match(TEXT)[1] == CLEAN
    s.read("b")
    assert s.match(TEXT)[1] == len(TEXT) and "READ REFUSED" not in caplog.text and all(s.files(h) for h in s.names(TEXT)) and not P.takes_out(s.names(TEXT))


def test_what_somebody_computed_on_top_of_it_goes_with_it(shelf, _book):
    """He asked with the whole text and more while nobody knew. His part is right in itself and stands on wrong keys and values; its pages have names that are not in the first one's text."""
    s = shelf
    a = s.compute("a", TEXT)
    b = s.compute("c", TEXT + MORE)
    assert len(b.new_rows) == len(MORE)
    s.found(_book, a)
    assert {x.rid for x in s.s.aborts} == {"a", "c"} and s.ask("b", TEXT + MORE) == (CLEAN, False)
    s.result(a)
    s.tick()
    assert P.pending() and all(s.files(h) for h in s.names(TEXT + MORE)), "his nodes are still his"
    s.result(b)
    s.tick()
    _anew(s, _book, a)


def test_a_read_of_somebody_elses_text_is_not_refused(shelf, _book, caplog):
    s = shelf
    other = [x + 5000 for x in TEXT]
    b, a = s.compute("o", other), s.compute("a", TEXT)
    s.result(b)
    s.cache.evict(EvictParams(num_tokens=1 << 20))
    s.cache.evict_host(1 << 20)
    assert s.ask("p", other) == (0, True)
    s.landed("p", len(other))
    s.found(_book, a)
    s.read("p")
    assert "READ REFUSED" not in caplog.text and s.match(other)[1] == len(other)


def test_a_record_that_gives_up_keeps_its_pages_out_for_good(shelf, _book):
    s = shelf
    a = s.compute("a", TEXT)
    names = s.names(TEXT)
    s.held = {names[5]}
    s.found(_book, a)
    s.result(a)
    s.tick()
    assert P.pending()
    P.scheduler_tick(s.s, now=time.monotonic() + P.max_s() + 1)
    assert not P.pending() and P.takes_out([names[5]]) and P.takes_out(names) and not P.takes_out(names[: CLEAN // PAGE])


# -- the arena: a page somebody still holds there, and one who computed the same text anew ----------------------------------------------------------
@pytest.mark.parametrize("bulk", [False, True], ids=["a node's pages", "a chain's"])
@pytest.mark.parametrize("mask", [True, False], ids=["the K/V's pool", "a pool without the mask"])
def test_whoever_computed_a_page_anew_waits_until_the_last_of_the_wrong_ones_is_gone(monkeypatch, arena, bulk, mask):  # noqa: F811
    """The disk's writer has one of them. That one is still there under its name when the text's pages are written again: it is not taken for his. The others are gone: a page of his in their place would be held by his node, and
    the record, which asks for all of them until nobody has one, would never be closed. When it is, every page gets a slot."""
    pool, names, slot = arena.pool(), arena.names, arena.slot(arena.names[2])
    pool._backend = arena.be
    if not mask:
        pool._pending_mask = None
    write = (lambda x: pool.claim_bulk_noroom([x[:1], x[1:]])[0]) if bulk else pool.alloc_write
    refs = lambda: arena.a.slot_refs(range(4))  # noqa: E731
    tree = types.SimpleNamespace(cache_controller=types.SimpleNamespace(storage_backend=arena.be), root_node=None)
    rec = {"rids": set(), "marked": [], "n": 1, "why": "x", "t": 0.0, "reqs": []}
    monkeypatch.setitem(P._ST, "records", [rec])
    P._owes(rec, names[1:])
    arena.a.ref_slots([slot], +1)
    assert P._forget(tree, rec) == 1 and arena.there() == 1
    P._names(tree)
    if bulk and not mask:
        pytest.skip("that pool claims no chains")
    for want in (names, names[1:2] + names[3:], names[2:3]):
        assert (write(want) if len(want) > 1 or not bulk else None) is None, "he has a page while a wrong one is there"
    assert arena.a.find_states([arena.be._get_suffixed_key(h) for h in names]) == [2, 0, 2, 0] and sum(refs()) == 1, "a refused claim left something behind"
    arena.a.ref_slots([slot], -1)
    assert P._forget(tree, rec) == 0 and arena.there() == 1
    P._done_check(tree, rec, 0.0, 0)
    got = write(names)
    assert got is not None and not P.pending() and arena.a.find_states([arena.be._get_suffixed_key(h) for h in names])[1:] == [1, 1, 1] and arena.there() == 1


def test_a_state_that_is_being_taken_out_is_not_read_for_another_node(monkeypatch, shelf):
    """The state behind a page lies beside it under the page's name; it is read on its own where the tree has the K/V already."""
    from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache as U

    t0, asked = time.monotonic(), []
    monkeypatch.setitem(P._ST, "names", frozenset({"wrong"}))
    pool = types.SimpleNamespace(alloc_read=lambda n: asked.append(n))
    req = types.SimpleNamespace(rid="b")
    monkeypatch.setitem(shelf.cache.__dict__, "_aor_async_armed", True)
    assert U._aor_blob_read(shelf.cache, req, 8, "wrong", None, pool, "match") == ("no_row", None) and not asked
    U._aor_blob_read(shelf.cache, req, 8, "right", None, pool, "match")
    assert asked == [1]
    from flliper.srt.mem_cache import anchor_async_read as AAR

    for name, state in (("right", "ok"), ("wrong", "miss")):               # found while it was read, and closed again
        monkeypatch.setitem(P._ST, "names", frozenset())
        monkeypatch.setitem(P._ST, "past", [(t0 + 1, frozenset({"wrong"}))])
        j = AAR.Job("b", 8, "row", None, None)
        j.t0, j.done, j.ok, j.req, j.tree_id = t0, True, True, req, id(shelf.cache)
        req._aor_jobs, req._aor_missed = {8: j}, set()
        assert U._aor_blob_read(shelf.cache, req, 8, name, None, pool, "match") == (state, "row")


# -- the other models' store ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("when", ["before", "while it reads", "behind the read"])
def test_the_direct_store_found_and_somebody_asks_with_the_same_beginning(monkeypatch, tmp_path, when):
    """The card has let go of the conversation, its files are there. They are taken off the disk as he arrives, while his read runs, or when it has all its bytes."""
    root = L3T._root(tmp_path)
    t0 = RB.time.monotonic()
    one, prompt, out, _states = L3T._session(monkeypatch, root)
    one.cache.evict(EvictParams(num_tokens=1 << 20, mamba_num=1 << 10))
    talk = list(prompt) + list(out) + L3T.MORE
    find = lambda: WS.Disk(t0)(True)  # noqa: E731
    assert L3T._files(root)
    if when == "before":
        find()
    else:
        read = one.l3._restore
        monkeypatch.setattr(one.l3, "_restore", lambda rj: (find(), read(rj)) if when == "while it reads" else (read(rj), find()))
    _req, _lk, rj = one.arrive_and_restore("b-arrive", talk)
    assert (rj is None) if when == "before" else (rj.ok is (when == "behind the read")), "the read had them, or not: not the case that is meant"
    b = one.req("b", talk)
    assert len(b.prefix_indices) == 0, "the wrong rows are in the tree"
    one.finish(b, talk, L3T.ANSWER, (len(talk) + len(L3T.ANSWER)) // 64 * 64)
    one.write_states()
    assert one.drain_persist() >= 1 and L3T._files(root), "what he computed is not written"
    one.cache.evict(EvictParams(num_tokens=1 << 20, mamba_num=1 << 10))
    if when != "before":
        monkeypatch.setattr(one.l3, "_restore", read)
    L3T._restored(one, talk + L3T.ANSWER + L3T.MORE, "c")
