# SPDX-License-Identifier: Apache-2.0
"""FORMHP-DEAD-NODE (nemochonk-1224): what the tree remembers of its nodes goes with them when it is made anew, and a node of a tree that is gone gives nothing back.

ON THE METAL (the Qwen with its MTP) the boot's proof makes tree and lists anew (FORMHP-POOL-REBUILD). A minute later a turn end needs a place for a state in host RAM and takes its
victim from the last census of the anchors that may give way -- node 83, of the tree that was gone (the first node behind the rebuild is 110). Released, it is filed as a leaf of the NEW tree. The
first eviction takes it, for it is the oldest, and gives its state slot 93 back, which is free: MambaSlotDoubleFree, the server ends. Is the slot somebody's by then, nobody says a word: it goes to a second
owner, and the node's pages with it.

It takes a census from before the rebuild. With a state every 64 tokens the warm-up fills the host's 16 places and five are taken; with one every 256 the first came behind the rebuild in all eight starts.
The fault is the same: here both intervals run, with the warm-up's ends long enough for either.

Real here: the tree by its own constructor, the row table, the page list and the state slots; the states' arena in shared memory with its pool; the turn end's way to a place for a state
(``_s108_mamba_free_claim`` -> ``_s108_anchor_spill`` -> ``_pdflip_flush_spill_room`` -> ``_pdflip_release_anchor``), the census on its copier thread, the record of what the disk holds, the rebuild's step and
the eviction. The controller is what they ask of one, the K/V's host pool counts numbers."""
from __future__ import annotations

import collections
import gc
import importlib.util
import os
import re
import sys
import threading
import types
from array import array

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_arena_mamba_direct_1427 as mam  # noqa: E402
from flliper.srt import formhp_pool_rebuild as R  # noqa: E402
from flliper.srt.mem_cache import anchor_async_read as AAR  # noqa: E402
from flliper.srt.mem_cache import l3_secured as L3S  # noqa: E402
from flliper.srt.mem_cache import unified_radix_cache as urc  # noqa: E402
from flliper.srt.mem_cache.base_prefix_cache import EvictParams, InsertParams  # noqa: E402
from flliper.srt.mem_cache.hicache_storage import PoolName  # noqa: E402
from flliper.srt.mem_cache.radix_cache import RadixKey  # noqa: E402
from flliper.srt.mem_cache.storage.file.hicache_arena import ShmArena  # noqa: E402
from flliper.srt.mem_cache.unified_cache_components.tree_component import EvictLayer  # noqa: E402
from flliper.srt.pdflip import anchor_census as ac  # noqa: E402
from flliper.srt.pdflip import d_turn_end_l2 as te  # noqa: E402
from flliper.srt.pdflip import mamba_arena_displace as mad  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")
pytestmark = pytest.mark.skipif(mam.shutil.which("gcc") is None, reason="needs gcc (real C arena)")


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(__file__), file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


T, W = _load("_t_build_dead_tree", "_hybrid_tree_builder.py"), _load("_t_world_dead_tree", "test_formhp_pool_rebuild_1224.py")
U, B, M = urc.UnifiedRadixCache, urc.BASE_COMPONENT_TYPE, urc.ComponentType.MAMBA
PLACES = 4                                      # for states in host RAM (the metal: 16)


class KvHost:
    """The K/V's host pool, as far as numbers go."""

    arena_read = True

    def __init__(self, n):
        self.free_, self.n = list(range(n)), n

    def alloc(self, k):
        out, self.free_ = self.free_[:k], self.free_[k:]
        assert len(out) == k
        return torch.tensor(out, dtype=torch.int64)

    def free(self, rows):
        self.free_ += [int(x) for x in rows.tolist()]
        return len(rows)

    release_tree_rows = free


class World:
    def __init__(self, tmp_path, monkeypatch, interval):
        monkeypatch.delenv(R.ENV, raising=False)
        self.interval, self.said = interval, []
        self.cache, self.pool, self.kv = T._build(kv_size=32 * interval, max_context_len=2 * interval)
        self.states = self.pool.mamba_allocator
        self.arena = ShmArena(str(tmp_path / "states.bin"), mam.TOTAL, PLACES)
        self.mp, self.card, self.kv_host = mam._pool(self.arena), mam._device_pool(), KvHost(64 * interval)
        self.mp._backend._arenas = {"states": self.arena}
        pools = {PoolName.MAMBA: self.mp, PoolName.KV: self.kv_host}
        self.cc = types.SimpleNamespace(storage_backend=self.mp._backend, _s108_submit=lambda *a, **k: None, reset=lambda: None, write_policy="write_through", enable_storage=False,
                                        write=lambda *a, **k: self.said.append("write") or 0, write_queue=[], ack_write_queue=[], load_queue=[], ack_load_queue=[], tp_rank=0,
                                        mem_pool_host=types.SimpleNamespace(arena_read=True, entry_map=pools, get_pool=pools.get, clear=lambda: None))
        c = self.cache
        c.cache_controller, c.write_through_threshold, c.load_back_threshold = self.cc, 1 << 30, 1 << 30
        c.components[M]._mamba_pool_host, c.components[B]._full_kv_pool_host = self.mp, self.kv_host
        c._pdflip_orphan_sweep_armed = True                                                                              # (as init_hicache leaves it: what no holder names behind the reset goes back)
        self.n, self.running = 0, None

    def finish(self, length):
        """A request ends. What the tree keeps of it reaches to its last track boundary; its state there is the tree's from now on, and the turn end wants a copy of it in host RAM."""
        self.n += 1
        depth = length // self.interval * self.interval
        assert depth, "nothing to keep: no boundary was reached"
        toks = list(range(10_000 * self.n, 10_000 * self.n + depth))
        c, slot, pages = self.cache, self.states.alloc(1), self.kv.alloc(depth)
        assert slot is not None and pages is not None
        c.insert(InsertParams(key=RadixKey(array("q", toks)), value=pages, mamba_value=slot.reshape(1)))
        node = W.NT._node_at(c, toks, depth)
        node.hash_value = [f"end-{self.n}"]
        node.component_data[B].host_value = self.kv_host.alloc(depth)                                                    # the K/V's write is through
        c._s108_room_tried, c._s108_spill_left, c._s108_turn_end_active = set(), {"mamba": 1}, True                      # (as _s108_turn_end_l2 sets them)
        try:
            with ac.window("turn_end"):
                rows = U._s108_mamba_free_claim(c, self.mp, node.hash_value[-1], node=node)
        finally:
            c._s108_room_tried, c._s108_spill_left, c._s108_turn_end_active = None, None, False
        if rows is None:
            U._s108_anchor_defer_add(c, node)
            c.__dict__.setdefault("_s108_deferred", {})[node.id] = node
        else:
            U._anchor_l3_track(c, self.mp, rows, node)
            self.mp.backup_from_device_all_layer(self.card, rows, torch.tensor([self.n % 4]), "direct")
            assert self.mp.complete_write(rows) == 1
            node.component_data[M].host_value = rows.clone()
            slots, gens, _lo, _hi = self.arena.complete_census()
            L3S.publish(self.arena, slots, gens)                                                                         # the write-behind has been there
        return node

    def settle(self):
        assert te.copier_of(self.cc).join(20.0)

    def rebuild(self):
        s = W.Sched(self.cache, self.pool, self.kv)
        R.order(R.FINDING + "test")
        assert R.closed() and R.tick(s) is True and not R.closed()

    def nodes(self):
        out, stack = [], list(self.cache.root_node.children.values())
        while stack:
            n = stack.pop()
            out.append(n)
            stack.extend(n.children.values())
        return out

    def each_number_once(self):
        """Every page and every state slot is free, the tree's, or the running request's -- one of them."""
        for what, size, free, ct, mine in (("page", self.kv.size, torch.cat((self.kv.free_pages, self.kv.release_pages)), B, None if self.running is None else self.running[0]),
                                           ("state slot", self.states.size, self.states.free_slots, M, None if self.running is None else self.running[1])):
            where = collections.defaultdict(list)
            for x in free.tolist():
                where[x].append("free")
            for n in self.nodes():
                v = n.component_data[ct].value
                for x in ([] if v is None else v.reshape(-1).tolist()):
                    where[x].append(f"node {n.id}")
            for x in ([] if mine is None else mine.reshape(-1).tolist()):
                where[x].append("running")
            wrong = {k: v for k, v in where.items() if len(v) != 1}
            assert not wrong, (what, dict(list(wrong.items())[:6]))
            assert set(where) == set(range(1, size + 1)), (what, "gone", sorted(set(range(1, size + 1)) - set(where))[:6])


@pytest.fixture(autouse=True)
def _fresh():
    R.reset_for_tests(), ac.reset_for_tests()
    U._dead_node_n = 0
    yield
    R.reset_for_tests(), ac.reset_for_tests()


NAMES = ("_asc_result", "_s108_deferred", "_s108_anchor_deferred", "_s108_anchor_deferred_t", "_anchor_l3_pending", "_1472_issued_at")      # what the tree remembers of its nodes beside themselves
CASES = [(64, 159), (256, 300)]                 # a state every ... tokens; how long a request of the warm-up gets (the metal: 64 + 96 tokens, at 256 nothing of it is kept)


def _until_the_rebuild(w, length, ends=PLACES + 3):
    """The warm-up: ends beyond the host's places, so anchors give way and a census of them stands when everything is made anew."""
    for _ in range(ends):
        w.finish(length)
        w.settle()
    assert ac.C["done"] >= 1 and w.cache.__dict__["_asc_result"]["lr"]
    w.cache.__dict__["_1472_issued_at"] = {1: 0.0}                                                                       # (the one of them this warm-up does not fill)
    assert all(w.cache.__dict__.get(k) for k in NAMES)
    w.each_number_once()
    old = {n.id: n for n in w.nodes()}
    w.rebuild()
    assert not w.nodes()
    w.each_number_once()
    return old


@pytest.mark.parametrize("numbers_are", ["free by now", "a node's of today", "a running request's"])                     # (without the fix: the metal's MambaSlotDoubleFree, and twice not a word)
@pytest.mark.parametrize("interval,length", CASES)
def test_under_pressure_a_node_from_before_the_rebuild_gives_nothing_back(interval, length, numbers_are, tmp_path, monkeypatch, caplog):
    w = World(tmp_path, monkeypatch, interval)
    old = _until_the_rebuild(w, length, ends=PLACES + 3 if numbers_are == "a node's of today" else 3 * PLACES)           # numbers are handed out from the front: the late ones are not taken again so soon
    for _ in range(PLACES + 2):                                                                                         # the conversations of today; the host is full again and an anchor gives way
        w.finish(length)
        w.settle()
    if numbers_are == "a running request's":                                                                                    # somebody runs and holds every page and every slot that is left
        w.running = w.kv.alloc(w.kv.available_size()), w.states.alloc(int(w.states.free_slots.numel()))
    w.each_number_once()
    have = len(w.nodes())
    for _ in range(3):                                                                                                  # the next prompts need room, more than once
        got = w.cache.evict(EvictParams(num_tokens=length // interval * interval, mamba_num=1))
        assert got.num_tokens_evicted > 0
        w.each_number_once()
    left = [n for n in w.nodes() if n.component_data[B].value is not None]
    assert have - len(left) == 3 and "FORMHP-DEAD-NODE" not in caplog.text                                              # each time a node of today went, and nobody had to be stopped
    assert not (w.cache.evictable_device_leaves & set(old.values()))


def _dead_within_reach(w):
    """Every node of a dead tree that something the server keeps still leads to: the tree, its parts, the controller, and what the modules themselves remember."""
    seen, found = set(), []
    todo = [("tree", w.cache.__dict__), ("controller", w.cc.__dict__)] + [("part", c.__dict__) for c in w.cache._components_tuple]
    todo += [(m, v) for m, mod in list(sys.modules.items()) if m.startswith("flliper.srt") and mod is not None for v in list(vars(mod).values())
             if isinstance(v, (dict, list, set, collections.deque)) and v is not vars(mod)]
    leaves = (str, bytes, int, float, bool, type(None), type, types.ModuleType, types.FunctionType, types.BuiltinFunctionType, types.FrameType, torch.Tensor, threading.Thread)
    while todo:
        way, o = todo.pop()
        if id(o) in seen or isinstance(o, leaves):
            continue
        seen.add(id(o))
        if isinstance(o, urc.UnifiedTreeNode) and U._of_a_dead_tree(w.cache, o):
            found.append((way, o.id))
            continue
        if isinstance(o, types.MethodType):
            o = [o.__self__]
        if isinstance(o, dict):
            todo += [(way if len(way) > 90 else f"{way}.{k}" if isinstance(k, str) else way, v) for k, v in list(o.items())] + [(way, k) for k in list(o) if not isinstance(k, leaves)]
        else:
            todo += [(way, x) for x in gc.get_referents(o)]
    return found


@pytest.mark.parametrize("interval,length", CASES)
def test_nothing_the_server_keeps_leads_to_a_node_of_the_dead_tree(interval, length, tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, interval)
    old = _until_the_rebuild(w, length)
    assert old and _dead_within_reach(w) == [] and not set(NAMES) & set(w.cache.__dict__)
    w.cache.__dict__["_some_new_list"] = [next(iter(old.values()))]                                                     # (the search sees one that is kept)
    assert [(way.rsplit(".", 1)[-1], nid) for way, nid in _dead_within_reach(w)] == [("_some_new_list", next(iter(old)))]


def test_what_dies_with_the_tree_is_what_somebody_fills():
    """A name in the list that nobody uses would forget nothing."""
    src = "".join(open(m.__file__, encoding="utf-8").read() for m in (urc, ac))
    for name in U._DIES_WITH_THE_TREE:
        assert len(re.findall(r"\b%s\b" % re.escape(name), src)) >= 3, name
    assert set(NAMES) <= set(U._DIES_WITH_THE_TREE)


@pytest.mark.parametrize("comes_back", ["before", "during", "never"])
def test_an_anchor_read_under_way_does_not_take_the_place_of_a_new_anchor(comes_back, tmp_path, monkeypatch, caplog):
    """A read holds a reference on the host slot it found. Its request is gone with the rebuild; the reap gave the slot back at the next pass -- by then a new anchor's."""
    w = World(tmp_path, monkeypatch, 64)
    c = w.cache
    node = w.finish(159)
    rows = w.mp.alloc_read(1)
    transfer = types.SimpleNamespace(host_indices=rows, keys=[w.mp._backend._log_key(PoolName.MAMBA, node.hash_value[-1])], name=PoolName.MAMBA)
    assert w.mp.arena_resolve_reads(w.mp._backend, rows, transfer.keys) == [True]                                        # what the read thread does first: the slot is his, too
    slot = int(rows[0]) - w.mp.staging_rows
    assert w.arena.slot_refs([slot]) == [2]
    j = AAR.Job("somebody", 128, transfer, w.mp._backend, PoolName.MAMBA)
    j.tree_id, j.req, j.done = id(c), types.SimpleNamespace(rid="somebody"), comes_back == "before"
    c.__dict__["_aor_pending"] = {"somebody": {j}}
    if comes_back == "during":
        threading.Timer(0.05, lambda: setattr(j, "done", True)).start()
    monkeypatch.setattr(U, "AOR_RESET_WAIT_S", 0.3 if comes_back == "never" else 20.0)
    with caplog.at_level("INFO"):
        w.rebuild()
    assert f"1 anchor read(s) ended with the tree they were for, {int(comes_back == 'never')} still under way" in caplog.text
    for _ in range(PLACES):
        w.finish(159)
        w.settle()
    assert w.arena.slot_refs(list(range(PLACES))) == [1] * PLACES                                                       # every place is one new anchor's
    j.done = True
    c.pdflip_aor_reap(set())                                                                                            # the next pass: nobody waits for that read
    assert w.arena.slot_refs(list(range(PLACES))) == [1] * PLACES
    assert {int(n.component_data[M].host_value[0]) - w.mp.staging_rows for n in w.nodes()} == set(range(PLACES))
    w.each_number_once()


@pytest.mark.parametrize("late", ["the walk", "the last word"])
def test_a_census_that_ends_behind_the_rebuild_counts_for_nobody(late, tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, 64)
    for _ in range(PLACES):
        w.finish(159)
    old_root, begun, go, walks, primed = w.cache.root_node, threading.Event(), threading.Event(), mad.tree_anchors, ac.C["primed"]
    if late == "the walk":                                                                                              # the copier is still walking when everything is made anew
        monkeypatch.setattr(mad, "tree_anchors", lambda **k: (walks(**k), begun.set(), go.wait(20.0))[0])
        assert ac.post(w.cache, w.mp, "turn_end") is True and begun.wait(20.0)
        w.rebuild()
        go.set()
        w.settle()
        assert "_asc_result" not in w.cache.__dict__ and ac.C["primed"] == primed                                       # (and nobody was sent to copy a dead anchor to the disk)
    else:                                                                                                               # it had looked for the last time in front of it
        assert ac.post(w.cache, w.mp, "turn_end") is True
        w.settle()
        res = w.cache.__dict__["_asc_result"]
        w.rebuild()
        w.cache.__dict__["_asc_result"] = res
    assert w.cache.root_node is not old_root and ac.result(w.cache) is None and ac.C["old_tree"] == 1
    monkeypatch.setattr(mad, "tree_anchors", walks)
    for _ in range(PLACES + 2):
        w.finish(159)
        w.settle()
    assert ac.result(w.cache)["root"] is w.cache.root_node and ac.C["old_tree"] == 1                                    # today's are counted as before
    w.each_number_once()


WAYS = {
    "the eviction, its pages": lambda c, n, w: c._evict_component_and_detach_lru(n, c.components[B], target=EvictLayer.DEVICE, tracker=None),
    "the eviction, its state": lambda c, n, w: c._evict_component_and_detach_lru(n, c.components[M], target=EvictLayer.DEVICE, tracker=None),
    "the host's eviction, its state": lambda c, n, w: c._evict_component_and_detach_lru(n, c.components[M], target=EvictLayer.HOST, tracker=None),
    "the host's eviction, its pages": lambda c, n, w: c._evict_component_and_detach_lru(n, c.components[B], target=EvictLayer.HOST, tracker=None),
    "everything at once": lambda c, n, w: c._evict_component_and_detach_lru(n, c.components[M], target=EvictLayer.ALL, tracker=None),
    "the spill": lambda c, n, w: c._pdflip_release_anchor(mad.OwnedAnchor(node=n, depth=128, rid="", slots=(int(n.component_data[M].host_value[0]) - w.mp.staging_rows,)), w.mp,
                                                          c._pdflip_anchor_ledger.of(""), "turn_end_spill", "turn_end"),
    "a write": lambda c, n, w: c.write_backup(n),
    "a write of the state": lambda c, n, w: (n.component_data[M].__setattr__("host_value", None), c.write_backup_anchor_only(n))[1],
    "a leaf": lambda c, n, w: c._update_evictable_leaf_sets(n),
}


@pytest.mark.parametrize("way", list(WAYS))
def test_whoever_brings_a_dead_node_is_stopped_and_named(way, tmp_path, monkeypatch, caplog):
    """The second line: another keeper than those the reset knows of. The node's numbers are a running request's by now, its host slot is another anchor's."""
    w = World(tmp_path, monkeypatch, 64)
    old = _until_the_rebuild(w, 159)
    dead = next(n for n in old.values() if n.component_data[M].host_value is not None and n.component_data[M].value is not None)
    for _ in range(PLACES):
        w.finish(159)
        w.settle()
    w.running = w.kv.alloc(w.kv.available_size()), w.states.alloc(int(w.states.free_slots.numel()))
    monkeypatch.setattr(w.mp, "drop_unreferenced", lambda slots: w.said.append("drop") or 0)                             # (a slot nobody refers to at the moment is a copy that can be had again)
    before = sorted(int(x) for x in w.arena.complete_census()[0]), len(w.kv_host.free_), len(w.nodes())
    assert len(before[0]) == PLACES
    with caplog.at_level("ERROR"):
        got = WAYS[way](w.cache, dead, w)
    assert got in (0, (0, 0), None) and w.said == []
    assert before == (sorted(int(x) for x in w.arena.complete_census()[0]), len(w.kv_host.free_), len(w.nodes()))
    assert dead not in w.cache.evictable_device_leaves and dead not in w.cache.evictable_host_leaves
    assert "FORMHP-DEAD-NODE n=1" in caplog.text and f"node={dead.id} " in caplog.text and "test_whoever_brings" in caplog.text
    w.each_number_once()
    if "eviction" in way or way == "everything at once":                                                                # it has forgotten the numbers: there is nothing left to stop
        assert WAYS[way](w.cache, dead, w) == (0, 0) and U._dead_node_n == 1


def test_a_node_a_partial_reset_keeps_is_this_trees_and_one_it_drops_is_not(tmp_path, monkeypatch, caplog):
    w = World(tmp_path, monkeypatch, 64)
    keep, drop = w.finish(159), w.finish(159)
    c = w.cache
    c.reset_keep([keep])
    assert keep.id < c.root_node.id and not U._of_a_dead_tree(c, keep) and U._of_a_dead_tree(c, drop)
    assert c.evictable_device_leaves == {keep}
    freed = int(w.states.free_slots.numel())
    got = c.evict(EvictParams(num_tokens=128, mamba_num=0))
    assert got.num_tokens_evicted == 128 and int(w.states.free_slots.numel()) == freed + 1 and "FORMHP-DEAD-NODE" not in caplog.text
    c.reset()
    assert U._of_a_dead_tree(c, keep) and U._of_a_dead_tree(c, drop) and not U._of_a_dead_tree(c, c.root_node)
