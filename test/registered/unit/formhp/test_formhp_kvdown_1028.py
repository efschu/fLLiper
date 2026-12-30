# SPDX-License-Identifier: Apache-2.0
"""formhp-kvdown-1028 FORMHP-KV-DOWN: the Form B host's KV stage comes down when the requests no longer need it. CPU only.

formb139 (boot_weg2_dkrnfnvfp4bbar1sw310280931_c0f947cf77_1028_093131.D.log): six long agents grew the stage to 524288; after
they were replaced by short ones (KVPLATZ census used 31k-109k, queued ~0) the stage stayed at 524288 -- MemSched's shrink was
blocked by the live floor ``max_live_page``, which counts the cached tree pages of the finished requests, and Form B gave
MemSched no compactor. 5090 expert slots 47-66 per layer instead of ~147.

Pinned:
  * repro: a finished request's cached pages above the wanted stage block the shrink -> they are demoted (L2 copy kept) and
    the stage comes down; the pages below the stage stay on the card; the free list is merge-sorted;
  * nothing un-secured leaves: an un-backed leaf is kept and named (the stage stays), once it is backed the next pass takes it;
    a leaf with an un-secured device GDN anchor is kept, a secured anchor (host copy / L3 mark) leaves;
  * an L3-only (store-backed) childless leaf leaves through the tree's L3 drop; with children it is kept;
  * a parent above the stage leaves after its device child (the child below the stage goes first);
  * hysteresis: nothing is demoted while the shrink would be held (deadband after a grow);
  * KV-AHEAD: a predicted ROOM at the current stage does not hold a KV shrink; a predicted grow above the target does;
  * switch FLLIPER_FORMHP_KV_DOWN=0: no compactor (the old form).
"""

from __future__ import annotations

import importlib.util
import logging
import os
import types
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt.mem_cache.evict_policy import LRUStrategy  # noqa: E402
from flliper.srt.pdflip import d_seat_vram as V  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_kd_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


KV = _sibling("test_formhp_kv_elastic_1026")
STAGES = (1000, 2000, 4000, 7000)


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    ke.set_boot_tokens(None)
    ke.install(None)
    monkeypatch.setenv("FLLIPER_FORMHP_KV_DOWN_EVERY_S", "0")
    yield
    ke.set_boot_tokens(None)
    ke.install(None)


# ------------------------------------------------------------------------------------------------------------------------------
# a fake tree: FULL KV (device slots = page ids at page size 1), host copy, L3 mark, GDN anchor, locks
# ------------------------------------------------------------------------------------------------------------------------------
class _CD:
    def __init__(self, value=None, host_value=None):
        self.value, self.host_value, self.lock_ref = value, host_value, 0


class _Node:
    def __init__(self, nid, slots, parent, *, l2=True, l3=False, anchor=None, t=0.0):
        self.id, self.parent, self.children = nid, parent, {}
        v = torch.tensor(list(slots), dtype=torch.int64) if slots is not None else None
        self.component_data = [_CD(v, ("host" if l2 else None)), _CD(), _CD()]
        if anchor is not None:  # "unsecured" | "host" | "l3mark"
            self.component_data[2].value = torch.tensor([1])
            self.component_data[2].host_value = "h" if anchor == "host" else None
            self.anchor_l3mark = anchor == "l3mark"
        self.l3_present = bool(l3)
        self.last_access_time = t
        if parent is not None:
            parent.children[nid] = self

    @property
    def backuped(self):
        return self.component_data[0].host_value is not None

    @property
    def evicted(self):
        return self.parent is not None and self.component_data[0].value is None


class _Alloc:
    def __init__(self):
        self.live, self.sorted = set(), 0

    def merge_and_sort_free(self):
        self.sorted += 1


class _Tree:
    def __init__(self, alloc):
        self.alloc = alloc
        self.root_node = _Node("root", None, None)
        self.eviction_strategy = LRUStrategy()
        self.evictable_device_leaves = set()
        self.cache_controller = None
        self.tree_components = (0, 2)  # FULL + MAMBA: the tree adds to every component's key (KeyError on a missing one)
        self.evicted_ids, self.l3_dropped = [], []
        self.published, self.ack_publish = [], False
        self.udh_children_lost, self.writing_checks = [], 0

    def writing_check(self, write_back=False, only=None):
        self.writing_checks += 1

    def publish_unbacked_sweep(self, max_issue=64, first=None, chain_only=False, clock=None):
        assert chain_only and first is not None
        ids = [n.id for n in first][:max_issue]
        self.published.append(ids)
        if not self.ack_publish:  # the L2 arena is full
            return {"issued": 0, "refused": len(ids), "why": "arena_claim"}
        for n in first[:max_issue]:
            n.component_data[0].host_value = "host"
            if n.component_data[2].value is not None:
                n.component_data[2].host_value = "h"
        return {"issued": len(ids)}

    def add(self, nid, slots, parent=None, **kw):
        n = _Node(nid, slots, parent or self.root_node, **kw)
        self.alloc.live.update(int(s) for s in slots)
        self.refresh()
        return n

    def _all(self):
        st, out = list(self.root_node.children.values()), []
        while st:
            n = st.pop()
            out.append(n)
            st.extend(n.children.values())
        return out

    def refresh(self):
        self.evictable_device_leaves = {
            n for n in self._all()
            if not n.evicted and all(cd.lock_ref == 0 for cd in n.component_data)
            and not any(c.component_data[0].value is not None for c in n.children.values())}

    def _free(self, n, tracker):
        v = n.component_data[0].value
        self.alloc.live.difference_update(int(s) for s in v)
        tracker[0] += len(v)
        tracker[2] += 0 if n.component_data[2].value is None else 1
        n.component_data[0].value = None
        n.component_data[2].value = None

    def _evict_device_leaf(self, n, tracker):
        assert n in self.evictable_device_leaves and n.backuped, "only a backed leaf may come here"
        self._free(n, tracker)
        self.evicted_ids.append(n.id)
        self.refresh()

    pressure = True  # E1 (FLLIPER_PDFLIP_L3_DROP_ONLY_UNDER_PRESSURE): the arena would refuse the claim

    def _pdflip_l3_drop_under_pressure(self, n):
        return self.pressure

    def _pdflip_l3_drop(self, n, tracker):
        if not n.l3_present or n.backuped:
            return False
        if not self._pdflip_l3_drop_under_pressure(n):
            return False  # E1: with room the real tree demotes to L2 instead (the drop refuses)
        if n.children:
            # the real drop's UD-H deletes the host-only children's L2 copies first (not secured by L3)
            self.udh_children_lost.extend(c.id for c in n.children.values())
            n.children.clear()
        self._free(n, tracker)
        del n.parent.children[n.id]
        self.l3_dropped.append(n.id)
        self.refresh()
        return True

    def _pdflip_anchor_secured_holds(self, n):
        return bool(getattr(n, "anchor_l3mark", False))


def _setup(monkeypatch):
    w = KV._world()
    t = {"now": 100.0}
    w.ex.clock = lambda: t["now"]
    ke.install(w.ex)
    caps = []
    monkeypatch.setattr(V, "_engage_kv_cap", lambda alloc, tokens, page: caps.append(tokens) or tokens)
    monkeypatch.setattr(ke, "resolved_stage_tokens", lambda env=None: STAGES)
    monkeypatch.setattr(ke, "shrink_hold_s", lambda: 30.0)
    alloc = _Alloc()
    monkeypatch.setattr(V, "max_live_page", lambda a: max(a.live) if a.live else 0)
    tree = _Tree(alloc)
    s = KV._sched(waiting_tokens=(6500,))
    s.token_to_kv_pool_allocator = alloc
    s.tree_cache = tree
    ke.scheduler_tick(s)  # the long turn arrives: grow to the top
    assert w.ex.tokens == 7000
    s.running_batch.reqs, s.waiting_queue = list(s.waiting_queue), []
    ke.scheduler_tick(s)
    return w, t, caps, alloc, tree, s


def _finish_and_idle(s, t, w, rounds=2):
    """The long turn ends; the agents that follow are short (nothing queued): two hold windows of idle ticks."""
    s.running_batch.reqs = []
    for _ in range(rounds):
        t["now"] += 31.0
        for _ in range(40):
            ke.scheduler_tick(s)


def test_repro_formb139_cached_pages_above_the_stage_are_demoted_and_the_stage_comes_down(monkeypatch, caplog):
    w, t, caps, alloc, tree, s = _setup(monkeypatch)
    # the finished turn's prompt is cached in the tree: a prefix below 1000 and its tail up to 6500 (both backed in L2)
    a = tree.add("A", range(1, 901), t=1.0)
    b = tree.add("B", range(901, 6501), a, t=2.0)
    with caplog.at_level(logging.INFO):
        _finish_and_idle(s, t, w)
    # before: max_live_page = 6500 held MemSched's shrink pending at the top stage for good (formb139: 524288->524288)
    assert w.ex.tokens == 1000, (w.ex.tokens, s._formhp_mem_sched.pending)
    assert w.ex.counters["shrink"] == 1 and caps[-1] == 1000
    assert tree.evicted_ids == ["B"] and b.evicted and b.backuped  # demoted: the host copy stays, the node stays in the tree
    assert not a.evicted  # below the stage: stays on the card
    assert alloc.sorted >= 1 and max(alloc.live) == 900
    assert any("FORMHP-KV-DOWN pass 7000->1000" in r.getMessage() for r in caplog.records)


def test_unbacked_pages_are_never_dropped_and_go_once_backed(monkeypatch, caplog):
    w, t, caps, alloc, tree, s = _setup(monkeypatch)
    a = tree.add("A", range(1, 901), t=1.0)
    b = tree.add("B", range(901, 6501), a, l2=False, t=2.0)  # the turn-end L2 write was deferred (arena_claim)
    with caplog.at_level(logging.INFO):
        _finish_and_idle(s, t, w)
    assert w.ex.tokens == 7000 and tree.evicted_ids == [] and not b.evicted  # kept on the card, nothing lost
    assert any("kept_unsecured=1/5600" in r.getMessage() and "published=0" in r.getMessage() for r in caplog.records)
    assert tree.published and tree.published[0] == ["B"]  # its chain went to the tree's publish (A is backed already)
    b.component_data[0].host_value = "host"  # the idle sweep / L3 write-behind secured it
    _finish_and_idle(s, t, w, rounds=1)
    assert w.ex.tokens == 1000 and tree.evicted_ids == ["B"]


def test_device_anchor_must_be_secured(monkeypatch):
    w, t, caps, alloc, tree, s = _setup(monkeypatch)
    a = tree.add("A", range(1, 901), t=1.0)
    b = tree.add("B", range(901, 4001), a, anchor="unsecured", t=2.0)
    c = tree.add("C", range(4001, 5001), a, anchor="host", t=3.0)
    d = tree.add("D", range(5001, 6001), a, anchor="l3mark", t=4.0)
    _finish_and_idle(s, t, w)
    assert set(tree.evicted_ids) == {"C", "D"} and not b.evicted
    assert w.ex.tokens == 4000  # B (anchor without a copy) holds 4000: the shrink goes as far as the floor allows
    b.component_data[2].host_value = "h"
    _finish_and_idle(s, t, w, rounds=1)
    assert w.ex.tokens == 1000 and "B" in tree.evicted_ids


def test_l3_only_childless_leaf_leaves_through_the_l3_drop(monkeypatch):
    w, t, caps, alloc, tree, s = _setup(monkeypatch)
    a = tree.add("A", range(1, 901), t=1.0)
    tree.add("B", range(901, 6501), a, l2=False, l3=True, t=2.0)
    _finish_and_idle(s, t, w)
    assert tree.l3_dropped == ["B"] and w.ex.tokens == 1000


def test_parent_above_leaves_after_its_child_below(monkeypatch):
    w, t, caps, alloc, tree, s = _setup(monkeypatch)
    p = tree.add("P", range(3001, 6501), t=1.0)  # the long prompt took the high ids
    c = tree.add("C", range(1, 501), p, t=5.0)  # its next turn's tail landed low
    _finish_and_idle(s, t, w)
    assert tree.evicted_ids == ["C", "P"] and p.evicted and c.evicted and w.ex.tokens == 1000


def test_a_locked_node_keeps_the_rest_pending(monkeypatch):
    w, t, caps, alloc, tree, s = _setup(monkeypatch)
    a = tree.add("A", range(1, 901), t=1.0)
    b = tree.add("B", range(901, 3501), a, t=2.0)
    tree.add("X", range(5001, 6501), t=3.0)  # cached, backed
    b.component_data[0].lock_ref = 1  # a running request (short, its seat's need is in the census) holds B
    tree.refresh()
    _finish_and_idle(s, t, w)
    assert tree.evicted_ids == ["X"] and w.ex.tokens == 4000  # B holds 3500 -> the shrink goes to 4000, 1000 stays pending
    b.component_data[0].lock_ref = 0  # the turn ended
    tree.refresh()
    _finish_and_idle(s, t, w, rounds=1)
    assert w.ex.tokens == 1000 and "B" in tree.evicted_ids


def test_nothing_is_demoted_while_the_shrink_is_held(monkeypatch):
    w, t, caps, alloc, tree, s = _setup(monkeypatch)
    a = tree.add("A", range(1, 901), t=1.0)
    tree.add("B", range(901, 6501), a, t=2.0)
    s.running_batch.reqs = []
    t["now"] += 5.0  # inside the deadband after the grow
    for _ in range(40):
        ke.scheduler_tick(s)
    assert tree.evicted_ids == [] and w.ex.tokens == 7000


def test_kv_ahead_room_at_the_current_stage_does_not_hold_a_kv_shrink():
    w = KV._world()
    t = {"now": 100.0}
    w.ex.clock = lambda: t["now"]
    w.ex.tokens, w.ex.k = 7000, 3
    w.ex._ahead = {"k": 1, "why": "stage 7000 room 64 MiB", "stage": 1000}
    assert w.ex.shrink_sustained(STAGES, 2000, now=t["now"]) is None
    w.ex._ahead["stage"] = 4000  # the demand one reaction ahead needs 4000: the shrink to 2000 would grow back
    assert "further grow is predicted" in (w.ex.shrink_sustained(STAGES, 2000, now=t["now"]) or "")


def test_ahead_tick_records_the_demand_stage_not_the_mapped_one(monkeypatch):
    w = KV._world()
    w.ex.tokens, w.ex.k = 7000, 3
    ms = types.SimpleNamespace(stage_tokens=STAGES, air_tokens=0, _smallest_holding=lambda n: next(
        (j for j, x in enumerate(STAGES) if x >= n), None))
    monkeypatch.setattr(ke, "predict_room_bytes", lambda sched, ex: 0)
    monkeypatch.setattr(ke, "slots_for_stage", lambda need, freed, boot: 1)
    monkeypatch.setattr(w.ex, "ahead_pump", lambda now=None: None)
    monkeypatch.setattr(w.ex, "_victims_for", lambda k, heat=None: {})
    ke.ahead_tick(None, w.ex, ms, ke.Census(used=500), now=1.0)
    assert w.ex._ahead is not None and w.ex._ahead["stage"] == 1000


def test_switch_off_keeps_the_old_form(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_DOWN", "0")
    w, t, caps, alloc, tree, s = _setup(monkeypatch)
    a = tree.add("A", range(1, 901), t=1.0)
    tree.add("B", range(901, 6501), a, t=2.0)
    _finish_and_idle(s, t, w)
    assert w.ex.tokens == 7000 and tree.evicted_ids == [] and s._formhp_mem_sched.compactor is None


def test_kept_chain_is_published_and_demoted_at_the_next_pass(monkeypatch):
    w, t, caps, alloc, tree, s = _setup(monkeypatch)
    tree.ack_publish = True  # the L2 arena takes it
    p = tree.add("P", range(901, 3001), l2=False, t=1.0)
    c = tree.add("C", range(3001, 6501), p, l2=False, t=2.0)
    _finish_and_idle(s, t, w)
    assert tree.published[0] == ["P", "C"]  # root first, chain only
    assert tree.evicted_ids == ["C", "P"] and w.ex.tokens == 1000 and c.backuped and p.backuped


def test_room_refusal_in_grow_never_holds_a_kv_shrink():
    # pfsmall interface (formb139: 422x "DEADBAND: room kept ..., a further grow is predicted (KV-AHEAD k=44 < 76: stage
    # 524288 room 3904 MiB)"): a chunk ROOM refused by KV-AHEAD at the mapped stage set the prediction without a stage --
    # shrink_sustained then held the KV shrink for good, although a shrink GIVES the room slots
    w = KV._world()
    t = {"now": 100.0}
    w.ex.clock = lambda: t["now"]
    w.ex.grow(7000)
    assert (w.ex.tokens, w.ex.k) == (7000, 3)
    for l in range(w.L):
        w.ex.holder[l].clear()  # no CPU copy of the next victims yet
    w.ex.transient = 100
    w.ex._k_cache.clear()
    with pytest.raises(ke.ElasticRefused, match="KV-AHEAD"):
        w.ex.grow(7000, sync_max=0, why="room")
    assert w.ex._ahead is not None and w.ex._ahead["stage"] == 0
    t["now"] += 31.0
    assert w.ex.shrink_sustained(STAGES, 2000, now=t["now"]) is None
    # a refused STAGE grow names its stage: it holds a shrink below it
    w2 = KV._world()
    w2.ex.clock = lambda: t["now"]
    for l in range(w2.L):
        w2.ex.holder[l].clear()
    with pytest.raises(ke.ElasticRefused, match="KV-AHEAD"):
        w2.ex.grow(7000, sync_max=0)
    assert w2.ex._ahead["stage"] == 7000
    w2.ex.tokens, w2.ex.k = 7000, 4  # (as if mapped) -- the predicted 7000 is above a shrink to 2000
    assert "further grow is predicted" in (w2.ex.shrink_sustained(STAGES, 2000, now=t["now"]) or "")


# ------------------------------------------------------------------------------------------------------------------------------
# review 28.10. (B1-B6)
# ------------------------------------------------------------------------------------------------------------------------------
def test_b1_a_failing_demotion_switches_off_only_kv_down(monkeypatch, caplog):
    w, t, caps, alloc, tree, s = _setup(monkeypatch)
    a = tree.add("A", range(1, 901), t=1.0)
    tree.add("B", range(901, 6501), a, t=2.0)

    def boom(n, tracker):
        raise RuntimeError("ack drain failed")

    tree._evict_device_leaf = boom
    with caplog.at_level(logging.INFO):
        _finish_and_idle(s, t, w)
    assert getattr(s, "_formhp_kvelastic_broken", None) is None  # the KV elastic stays on
    assert s._formhp_mem_sched.compactor is None and w.ex.tokens == 7000
    assert any("FORMHP-KV-DOWN OFF for this boot" in r.getMessage() for r in caplog.records)
    s.waiting_queue = [types.SimpleNamespace(rid="r8", origin_input_ids=[0] * 6800, output_ids=[])]
    ke.scheduler_tick(s)  # the executor still answers (no BROKEN)
    assert getattr(s, "_formhp_kvelastic_broken", None) is None


def test_b2_the_slice_starts_after_the_build_and_a_cut_without_progress_keeps_the_gap(monkeypatch):
    from flliper.srt import formhp_kv_down as kd

    alloc = _Alloc()
    tree = _Tree(alloc)
    a = tree.add("A", range(1, 901), t=1.0)
    tree.add("B", range(901, 3001), a, t=2.0)
    tree.add("C", range(3001, 6501), a, t=3.0)
    tk = {"now": 0.0}

    def clock():
        tk["now"] += 0.05  # 50 ms per reading: the build alone is over a 20 ms slice
        return tk["now"]

    res = kd.demote_above(tree, 1001, budget_ms=20.0, clock=clock)
    assert res.demoted_l2 >= 1 and res.cut  # at least one leaf per pass, then cut
    # a cut WITHOUT progress (only unsecured leaves) must not skip the 1 s gap: no walk + sync at every tick
    monkeypatch.setenv("FLLIPER_FORMHP_KV_DOWN_EVERY_S", "1")
    w, t, caps, alloc2, tree2, s = _setup(monkeypatch)
    a2 = tree2.add("A", range(1, 901), t=1.0)
    for i, lo in enumerate(range(901, 6501, 700)):
        tree2.add(f"U{i}", range(lo, min(lo + 700, 6501)), a2, l2=False, t=2.0 + i)
    kdn = s._formhp_mem_sched.compactor
    kdn_clock = {"now": 1000.0}
    kdn.clock = lambda: kdn_clock["now"]
    monkeypatch.setattr(kd, "slice_ms", lambda: 1e-9)
    w.ex._last_grow_t = -1e9
    w.ex._last_stage_grow_t = -1e9  # formhp-kvback-1030: the stage deadband's own stamp
    w.ex._need_win = ke.PeakWindow()
    kdn(0, False, 6500)
    p1 = kdn.counters["passes"]
    assert p1 == 1 and kdn.cut is False
    kdn(0, False, 6500)  # the same instant: inside the gap
    assert kdn.counters["passes"] == p1


def test_b3_l3_leaf_with_arena_room_goes_the_l2_way_and_leaves(monkeypatch):
    w, t, caps, alloc, tree, s = _setup(monkeypatch)
    tree.pressure = False  # E1: the L2 arena has room -> the tree's drop refuses
    tree.ack_publish = True
    a = tree.add("A", range(1, 901), t=1.0)
    b = tree.add("B", range(901, 6501), a, l2=False, l3=True, t=2.0)
    _finish_and_idle(s, t, w)
    assert tree.l3_dropped == [] and tree.published and tree.published[0] == ["B"]
    assert tree.evicted_ids == ["B"] and b.backuped and w.ex.tokens == 1000  # demoted to L2 at the next pass


def test_b3_l3_leaf_with_host_children_never_drops_them(monkeypatch):
    w, t, caps, alloc, tree, s = _setup(monkeypatch)
    tree.ack_publish = True
    a = tree.add("A", range(1, 901), t=1.0)
    b = tree.add("B", range(901, 6501), a, l2=False, l3=True, t=2.0)
    h = _Node("H", None, b, t=3.0)  # a host-only child (L2 copy only, evicted from the device)
    h.component_data[0].host_value = "host"
    tree.refresh()
    _finish_and_idle(s, t, w)
    assert tree.udh_children_lost == [] and tree.l3_dropped == []
    assert "B" in tree.evicted_ids and "H" in b.children and w.ex.tokens == 1000


def test_b3_parent_is_rechecked_after_its_children_left(monkeypatch):
    w, t, caps, alloc, tree, s = _setup(monkeypatch)
    p = tree.add("P", range(3001, 6501), t=1.0)
    tree.add("C1", range(1, 301), p, l2=False, l3=True, t=5.0)
    tree.add("C2", range(301, 601), p, t=6.0)
    _finish_and_idle(s, t, w)
    assert tree.l3_dropped == ["C1"] and tree.evicted_ids == ["C2", "P"] and w.ex.tokens == 1000


def test_b4_l3_path_counts_only_the_l3_anchor_mark(monkeypatch):
    w, t, caps, alloc, tree, s = _setup(monkeypatch)
    a = tree.add("A", range(1, 901), t=1.0)
    b = tree.add("B", range(901, 3001), a, l2=False, l3=True, anchor="host", t=2.0)  # host copy dies with the L3 drop
    c = tree.add("C", range(3001, 6501), a, l2=False, l3=True, anchor="l3mark", t=3.0)
    _finish_and_idle(s, t, w)
    assert tree.l3_dropped == ["C"] and not b.evicted and w.ex.tokens == 4000


def test_b5_no_blocking_drain_of_every_write(monkeypatch):
    w, t, caps, alloc, tree, s = _setup(monkeypatch)
    tree.cache_controller = types.SimpleNamespace(write_policy="write_back")
    a = tree.add("A", range(1, 901), t=1.0)
    tree.add("B", range(901, 6501), a, t=2.0)
    _finish_and_idle(s, t, w)
    assert w.ex.tokens == 1000 and tree.writing_checks == 0


def test_b6_nothing_is_demoted_when_the_copy_down_refuses_to_stop(monkeypatch):
    w, t, caps, alloc, tree, s = _setup(monkeypatch)
    a = tree.add("A", range(1, 901), t=1.0)
    tree.add("B", range(901, 6501), a, t=2.0)
    monkeypatch.setattr(w.ex, "ahead_stop", lambda: "KV-AHEAD: the copy-down is finishing a batch")
    _finish_and_idle(s, t, w)
    assert tree.evicted_ids == [] and w.ex.tokens == 7000
