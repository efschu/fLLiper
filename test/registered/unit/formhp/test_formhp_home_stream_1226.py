# SPDX-License-Identifier: Apache-2.0
"""FORMHP-HOME-STREAM (qwen-1226): the tree's numbers, the free lists and the table of the rows are worked on where they live, on the planner's stream.

A decode run reserves its rows while the forward's stream is current. With the pool full that clears the tree: on bea1fae7ff a node's slot number (45) was read over there after the planner's stream had given
its memory to a page release; 32 769, that release's filler (number of pages + 1), went back to the free list of the slots.

The card is formhp_card_sim: every operation runs at once, the ORDER of the streams is judged by the rules, so the fault shows whatever the timing. Real: the reservation (dflash_info_v2), the clearing (common),
both allocators, the note of a node's number. Twins in torch: the three kernels of the reservation, which are started by address.
Red without the fix: every case with ``home`` False is the way of before and has to be named by the card."""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

import logging
import sys
import types

import formhp_card_sim as cs
import pytest
import torch

from flliper.srt import formhp_pool_rebuild as RB
from flliper.srt.mem_cache import common
from flliper.srt.mem_cache import home_stream as H
from flliper.srt.mem_cache import mamba_id_guard as G
from flliper.srt.mem_cache.allocator import paged as P
from flliper.srt.mem_cache.allocator.mamba import MambaSlotAllocator
from flliper.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from flliper.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from flliper.srt.speculative import dflash_info_v2 as D

PG = 64


@pytest.fixture(autouse=True)
def _no_home():
    H.settle(None), H.AWAY.clear()
    yield
    H.settle(None), H.AWAY.clear()


@pytest.fixture
def two(monkeypatch):
    """The card, the planner's stream and the forward's."""
    monkeypatch.setenv("FLLIPER_FORMHP_KV_FEW_PIECES", "0")                    # (the Qwen's setting; the other one compares addresses the stand-in tensors do not have)
    with cs.card(monkeypatch) as c:
        plain = torch.tensor

        def tensor(*a, device=None, **k):                                      # (torch.tensor asks for the card before the stand-in hears of it)
            return c.card(plain(*a, **k)) if device is not None and torch.device(device).type == "cuda" else plain(*a, **k)

        monkeypatch.setattr(torch, "tensor", tensor)
        s, f = torch.cuda.Stream(), torch.cuda.Stream()
        c.names[s.cuda_stream], c.names[f.cuda_stream] = "planner", "forward"
        yield c, s, f


class Tree:
    """Nodes with rows and, some, a state's slot: cleared oldest first, as the radix tree does it (rows first, the capped states behind them)."""

    uniform_mamba_avail_floor = uniform_min_avail = None

    def __init__(self, kv, slots):
        self.token_to_kv_pool_allocator, self.slots, self.nodes = kv, slots, []

    def is_chunk_cache(self): return False

    def add(self, pages, state=True):
        self.nodes.append([self.token_to_kv_pool_allocator.alloc(pages * PG).clone(), self.slots.alloc(1).clone() if state else None])

    def evict(self, params):
        gone, states = 0, []
        while self.nodes and gone < params.num_tokens:
            rows, slot = self.nodes.pop(0)
            gone += len(rows)
            self.token_to_kv_pool_allocator.free(rows)
            states.append(slot)
        for slot in states:
            if slot is not None:
                self.slots.free(slot)
        return types.SimpleNamespace(num_tokens_evicted=gone)


def _world(monkeypatch, c, planner, pages=8):
    """A pool whose pages are all in the tree, and a request that has to reserve one."""
    with torch.cuda.stream(planner):
        kv = PagedTokenToKVPoolAllocator(size=PG * pages, page_size=PG, dtype=torch.bfloat16, device="cuda", kvcache=None, need_sort=False)
        tree = Tree(kv, MambaSlotAllocator(size=137, device="cuda"))
        for _ in range(pages // 2):
            tree.add(2)
        table = torch.zeros((4, PG * 32), dtype=torch.int32, device="cuda")
        at = torch.tensor([1], device="cuda")
    req = types.SimpleNamespace(kv_committed_len=PG, kv_allocated_len=PG, sampling_params=types.SimpleNamespace(top_k=1))
    batch = types.SimpleNamespace(device="cuda", batch_size=lambda: 1, reqs=[req], token_to_kv_pool_allocator=kv, tree_cache=tree, req_pool_indices=at,
                                  req_to_token_pool=types.SimpleNamespace(req_to_token=table))
    monkeypatch.setattr(D, "get_server_args", lambda: types.SimpleNamespace(speculative_num_draft_tokens=8))
    monkeypatch.setattr(D, "get_alloc_reserve_per_decode", lambda alloc_len: 2 * alloc_len)
    monkeypatch.setattr(D, "get_last_loc", lambda t, idx, cur: t[idx, cur.long() - 1])

    def extend(tree_cache, pre, pre_cpu, seq, seq_cpu, last, need):
        common.evict_from_tree_cache(tree_cache, need)
        return kv.alloc(int(need)) + 0 * last.sum() + 0 * (pre.sum() + seq.sum())

    monkeypatch.setattr(D, "alloc_paged_token_slots_extend", extend)

    def assign(idx, t, a, b, rows, bs):
        t[1, PG: PG + len(rows)] = rows.to(torch.int32) + 0 * (a.sum() + b.sum()).to(torch.int32)

    monkeypatch.setattr(D, "assign_req_to_token_pool_func", assign)
    return types.SimpleNamespace(kv=kv, tree=tree, table=table, batch=batch, req=req, info=D.DFlashDraftInputV2.create_idle_input(torch.device("cuda")))


@pytest.mark.parametrize("home", [True, False])
def test_a_run_reserves_its_rows_from_a_full_pool(monkeypatch, two, home):
    c, planner, forward = two
    w = _world(monkeypatch, c, planner)
    if home:
        H.settle(planner)
    forward.wait_stream(planner)                                               # (the offer's own preamble: formhp_round_run_sched._forward_ctx)
    with torch.cuda.stream(forward):
        w.info.prepare_for_decode(w.batch, reserve_override=3 * PG)
        rows = w.table[1, PG: 2 * PG].sum()                                    # the round that follows reads the rows
    assert w.req.kv_allocated_len == 4 * PG and len(w.tree.nodes) == 2
    with torch.cuda.stream(planner):                                           # the planner goes on at once: a request ends, a prompt draws a slot
        w.kv.free(w.table[1, PG: 2 * PG].long())
        w.tree.slots.alloc(1)
    del rows
    said = "\n".join(c.races)
    if home:
        assert not c.races, said
        assert H.AWAY == {"the reservation of a decode round's rows": 1}       # one change of stream for the lot
        return
    assert "a block of 8 bytes made on planner" in said and "is freed while forward may still read" in said, said        # the slot's number, the fault itself
    assert "is not ordered behind the write" in said, said                                                               # and the lists made over there, read here


def test_the_planner_s_own_reservation_changes_no_stream(monkeypatch, two):
    """Every round without a run: the same operations and marks as before, on the same stream."""
    c, planner, _forward = two
    did = []
    for home in (None, planner):
        H.settle(None)
        w = _world(monkeypatch, c, planner)
        H.settle(home)
        with torch.cuda.stream(planner):
            marks, ops = cs.Event._n[0], c.ops
            w.info.prepare_for_decode(w.batch, reserve_override=3 * PG)
            did.append((cs.Event._n[0] - marks, c.ops - ops))
            w.kv.free(w.table[1, PG: 2 * PG].long()), w.tree.slots.alloc(1)
    c.check()
    assert did[0] == did[1] and not H.AWAY


def _slots(): return MambaSlotAllocator(size=137, device="cuda")
def _pages(): return PagedTokenToKVPoolAllocator(size=PG * 32, page_size=PG, dtype=torch.bfloat16, device="cuda", kvcache=None, need_sort=False)
def _tokens(): return TokenToKVPoolAllocator(PG * 32, torch.bfloat16, "cuda", None, need_sort=False)


@pytest.mark.parametrize("home", [True, False])
@pytest.mark.parametrize("make,n", [(_slots, 1), (_pages, 2 * PG), (_tokens, 5)], ids=["slots", "pages", "tokens"])
def test_giving_back_and_drawing_from_another_stream(two, make, n, home):
    """Whatever the caller's stream: what it gives back is read before its memory has a new owner, and the list it leaves is written before the planner reads it."""
    c, planner, forward = two
    with torch.cuda.stream(planner):
        al = make()
        held = al.alloc(n).clone()
    if home:
        H.settle(planner)
    forward.wait_stream(planner)
    with torch.cuda.stream(forward):
        al.free(held)
        mine = al.alloc(n)
        used = mine + 1                                                        # the caller's stream works with what it drew ...
    del held, mine                                                             # ... and lets it go
    with torch.cuda.stream(planner):
        al.free(al.alloc(n)), al.alloc(n)
    del used
    assert bool(c.races) is not home, "\n".join(c.races)
    assert (set(H.AWAY) == {f"{type(al).__name__}.free", f"{type(al).__name__}.alloc"}) is home


@pytest.mark.parametrize("home", [True, False])
@pytest.mark.parametrize("make,n", [(_slots, 1), (_pages, 2 * PG), (_tokens, 5)], ids=["slots", "pages", "tokens"])
def test_numbers_made_on_a_third_stream_are_announced_where_they_are_read(two, make, n, home):
    c, planner, _f = two
    third = torch.cuda.Stream()
    with torch.cuda.stream(planner):
        al = make()
        held = al.alloc(n)
        third.wait_stream(planner)
        with torch.cuda.stream(third):
            made = held.clone()                                                # (numbers that came with a copy from the store, say)
        planner.wait_stream(third)
        if home:
            H.settle(planner)
        al.free_group_begin() if make is _tokens else None                     # (staged: read when the group ends)
        al.free(made)
        al.free_group_end() if make is _tokens else None
        del made
    said = [r for r in c.races if "is freed while planner may still read" in r]
    assert bool(said) is (not home and make is not _pages), "\n".join(c.races)      # (the pages' release has the card's answer before it lets go)


def test_an_error_at_home_leaves_the_caller_behind_it(two):
    c, planner, forward = two
    H.settle(planner)
    with torch.cuda.stream(planner):
        t = torch.zeros(4, device="cuda")
    with torch.cuda.stream(forward):
        with pytest.raises(ValueError):
            with H.at_home("a test"):
                assert torch.cuda.current_stream() == planner
                t.add_(1)
                raise ValueError
        assert torch.cuda.current_stream() == forward
        t.sum()
    c.check()


def test_while_a_graph_is_recorded_no_stream_is_changed(monkeypatch, two):
    _c, planner, forward = two
    H.settle(planner)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with torch.cuda.stream(forward), H.at_home("a test") as caller:
        assert caller is None and torch.cuda.current_stream() == forward and not H.AWAY


def test_each_place_is_said_once_with_who_asked(two, caplog):
    _c, planner, forward = two
    H.settle(planner)
    with torch.cuda.stream(planner):
        al = _slots()
    with caplog.at_level(logging.INFO, logger=H.logger.name), torch.cuda.stream(forward):
        for _ in range(3):
            al.free(al.alloc(1))
    got = [m for m in caplog.messages if m.startswith(H.MARK)]
    assert len(got) == 2 and all("test_formhp_home_stream_1226.py" in m for m in got) and H.AWAY == {"MambaSlotAllocator.free": 3, "MambaSlotAllocator.alloc": 3}


def test_the_loop_says_which_stream_is_the_planner_s(monkeypatch, two):
    from flliper.srt.managers import scheduler as S

    c, *_ = two
    seen = []
    monkeypatch.setattr(S, "dispatch_event_loop", lambda sched: seen.append((H.stream(), torch.cuda.current_stream())))
    monkeypatch.setattr(S, "use_mlx", lambda: False)
    monkeypatch.setattr(S, "is_cuda", lambda: True)
    fake = types.SimpleNamespace(device_module=torch.cuda, device="cuda")
    S.Scheduler.run_event_loop(fake)
    assert seen and seen[0][0] is fake.schedule_stream and seen[0][1] == fake.schedule_stream


def test_the_ways_in_of_the_real_tree_and_the_release_are_kept():
    from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    from flliper.srt.speculative import eagle_utils

    for fn in (UnifiedRadixCache.evict, common.evict_from_tree_cache, common.release_kv_cache, eagle_utils.eagle_prepare_for_decode, MambaSlotAllocator.free, MambaSlotAllocator.alloc,
               MambaSlotAllocator.alloc_hot, PagedTokenToKVPoolAllocator.free, PagedTokenToKVPoolAllocator.free_segment, PagedTokenToKVPoolAllocator.alloc_extend, TokenToKVPoolAllocator.free):
        assert getattr(fn, "__wrapped__", None) is not None, fn


# ---- a slot goes back under the number the node was given ------------------------------------------------------------------------------------------------------------------------------
class Node:
    id = 606


@pytest.fixture
def lists(monkeypatch):
    said = []
    monkeypatch.setattr(RB, "lost", lambda why, files=True: said.append(why) or True)
    monkeypatch.setattr(G, "_PENDING", type(G._PENDING)())
    al = MambaSlotAllocator(size=137, device="cpu")
    pool = types.SimpleNamespace(mamba_allocator=al, size=137)
    from flliper.srt.mem_cache.unified_cache_components.mamba_component import MambaComponent

    comp = types.SimpleNamespace(int8_ckpt_pool=None, cache=types.SimpleNamespace(req_to_token_pool=pool))
    monkeypatch.setattr(G, "pool_rows", lambda cache: 138)
    monkeypatch.setattr(G, "kv_size", lambda cache: 2097152)
    return types.SimpleNamespace(al=al, said=said, free=lambda value, node=None: MambaComponent._free_mamba_value(comp, value, node), comp=comp)


@pytest.mark.parametrize("foreign", [32769, 65, 1])
def test_whatever_stands_in_the_tensor_the_node_s_own_slot_goes_back(lists, caplog, foreign):
    al, node = lists.al, Node()
    al.alloc(100)                                                              # 1 .. 100 are held by somebody
    value = torch.tensor([45])
    G.note_set(lists.comp.cache, node, value, "a test")
    value.fill_(foreign)                                                       # its memory had another owner
    with caplog.at_level(logging.ERROR):
        lists.free(value, node)
    assert 45 in al.free_slots.tolist() and foreign not in al.free_slots.tolist()
    assert al.slot_used[foreign if foreign <= 137 else 1].item() is True       # who holds that slot keeps it
    assert lists.said == [f"a tree node's state slot [45] was held as [{foreign}]"]
    got = [m for m in caplog.messages if "FORMHP-MAMBA-SLOT-OOR NODE" in m]
    assert len(got) == 1 and "test_formhp_home_stream_1226.py" in got[0] and al._oor_stats["node_other"] == 1


def test_a_node_whose_tensor_says_what_it_was_given_is_no_finding(lists):
    lists.al.alloc(100)
    node, value = Node(), torch.tensor([45])
    G.note_set(lists.comp.cache, node, value, "a test")
    lists.free(value, node)
    assert lists.al.free_slots.tolist()[-1] == 45 and not lists.said and "node_other" not in lists.al.__dict__.get("_oor_stats", {})


def test_the_eviction_of_a_node_goes_by_the_number_it_was_given(lists):
    from flliper.srt.mem_cache.unified_cache_components.mamba_component import MambaComponent
    from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType, EvictLayer

    lists.al.alloc(100)
    node, value, ct = Node(), torch.tensor([45]), ComponentType.MAMBA
    node.component_data = {ct: types.SimpleNamespace(value=value, host_value=None, host_lock_ref=0)}
    G.note_set(lists.comp.cache, node, value, "a test")
    value.fill_(65)
    comp = lists.comp
    comp.component_type, comp._mamba_pool_host, comp.cache.host_lru_lists, comp.cache.component_evictable_size_ = ct, None, {ct: None}, {ct: 1}
    comp._free_mamba_value = types.MethodType(MambaComponent._free_mamba_value, comp)
    assert MambaComponent.evict_component(comp, node, EvictLayer.DEVICE) == (1, 0)
    assert lists.al.free_slots.tolist()[-1] == 45 and lists.said and node.component_data[ct].value is None and comp.cache.component_evictable_size_[ct] == 0


@pytest.mark.parametrize("why", ["another tensor", "not noted", "still on its way", "out of range then", "the guard is off"])
def test_where_the_host_does_not_know_the_number_the_tensor_counts(lists, monkeypatch, why):
    lists.al.alloc(100)
    node, value = Node(), torch.tensor([45])
    if why != "not noted":
        G.note_set(lists.comp.cache, node, value if why != "another tensor" else torch.tensor([44]), "a test")
    if why == "still on its way":
        node._mig_pend = True
    if why == "out of range then":
        node._mig_bad = True
    if why == "the guard is off":
        monkeypatch.setenv("FLLIPER_MAMBA_ID_GUARD", "0")
    assert G.own_ids(node, value) is None
    lists.free(value, node)
    assert lists.al.free_slots.tolist()[-1] == 45 and not lists.said


def test_several_slots_of_one_node(lists):
    lists.al.alloc(100)
    node, value = Node(), torch.tensor([45, 46])
    G.note_set(lists.comp.cache, node, value, "a test")
    value[1] = 7
    lists.free(value, node)
    assert lists.al.free_slots.tolist()[-2:] == [45, 46] and lists.said == ["a tree node's state slot [45, 46] was held as [45, 7]"]


def test_the_number_is_noted_behind_its_making_whoever_asks(monkeypatch, two):
    """The note of a node's number is a copy on the current stream: asked for on the forward's it runs at home, behind the tensor's own making."""
    c, planner, forward = two
    H.settle(planner)
    monkeypatch.setattr(G, "_PENDING", type(G._PENDING)()), monkeypatch.setattr(G, "_RING", [])
    monkeypatch.setattr(G, "pool_rows", lambda cache: 138), monkeypatch.setattr(G, "kv_size", lambda cache: 0)
    node = Node()
    forward.wait_stream(planner)
    with torch.cuda.stream(planner):
        value = _slots().alloc(1).clone()
    with torch.cuda.stream(forward):
        G.note_set(object(), node, value, "a test")
    c.check()
    G.poll()
    assert G.own_ids(node, value) == [137] or G.own_ids(node, value) == [1]


# ---- the release that does not wait for the card ------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("home", [True, False])
def test_rows_go_back_without_waiting_only_where_the_order_is_made(monkeypatch, two, home):
    c, planner, forward = two
    monkeypatch.setenv("FLLIPER_FORMHP_FREE_SEGMENT", "1")
    monkeypatch.setattr(P, "_SEGMENT_SHUT_SAID", [False])
    with torch.cuda.stream(planner):
        al = _pages()
        rows = al.alloc(4 * PG).clone()
    if home:
        H.settle(planner)
    assert P.free_segment_on() is home
    forward.wait_stream(planner)
    with torch.cuda.stream(forward):
        al.free_segment(rows)
    del rows
    with torch.cuda.stream(planner):
        al.alloc(PG)
    if home:
        c.check()


# ---- who called ------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _names_seen_from(walk):
    """What ``walk`` says when it is asked from inside something that is kept at home, twice."""
    inner = H.homely(lambda: walk(), "a test's inner call")

    def the_middle():
        return inner()

    outer = H.homely(the_middle, "a test's outer call")

    def the_caller():
        return outer()

    return the_caller()


@pytest.mark.parametrize("home", [False, True])
def test_who_asks_the_stack_for_a_caller_does_not_find_the_wrapper(monkeypatch, home):
    """The free trail, the evictions' site, the id guard and the copy watch name callers by walking the stack: the frame the wrapper adds is none of them, at home or without one."""
    from flliper.srt.mem_cache import mamba_cow_watch, mamba_evict_probe, mamba_id_guard
    from flliper.srt.mem_cache.allocator.free_trail import FreeTrail

    if home:
        H.settle(object())
        monkeypatch.setattr(torch.cuda, "current_stream", lambda *_a: H.stream())
    trail = FreeTrail(4)

    def free():
        trail.note(None)
        return [name for _f, _l, name in reversed(trail.entries[-1][1])]

    for walk in (free, lambda: mamba_evict_probe.caller_names(sys._getframe(1), 12), lambda: mamba_cow_watch.caller_chain(12).split("<"), lambda: mamba_id_guard.caller_chain(12).split("<")):
        got = _names_seen_from(walk)
        at = got.index("the_middle")
        assert got[at + 1] == "the_caller" and "run" not in got[: at + 3], got


def test_every_walk_up_the_stack_in_the_cache_knows_the_wrapper():
    """A function of mem_cache that collects names by ``f_back`` steps over ``home_stream.FRAME`` -- or stands here with the reason why it never meets it."""
    import ast
    import pathlib

    never = {("pool_host/base.py", "free"): "the host pool's own: steps over its whole module, nothing of it is kept at home",
             ("unified_radix_cache.py", "writing_check"): "asks for the first caller that is no drain; a drain is called by its own name"}
    root, bad = pathlib.Path(H.__file__).parent, []
    for f in sorted(root.rglob("*.py")):
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            inner = {id(n) for d in ast.walk(fn) if d is not fn and isinstance(d, (ast.FunctionDef, ast.AsyncFunctionDef)) for n in ast.walk(d)}
            own = [n for n in ast.walk(fn) if id(n) not in inner]
            if not any(isinstance(n, ast.Attribute) and n.attr == "f_back" for n in own):
                continue
            knows = any((isinstance(n, ast.Name) and n.id == "FRAME") or (isinstance(n, ast.Attribute) and n.attr == "FRAME") for n in own)
            if not knows and (str(f.relative_to(root)), fn.name) not in never:
                bad.append(f"{f.relative_to(root)}:{fn.lineno} {fn.name}")
    assert not bad, bad
