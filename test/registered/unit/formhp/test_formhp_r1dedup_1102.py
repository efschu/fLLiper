"""formhp-r1dedup-1102: the decision-free measurement of how much of the L2 KV arena duplicates the KV-stream host copy (tokens whose FULL
component has a device value AND a host value), one tree walk per window, bounded, on the FEATURE-EFFECT framework."""
from __future__ import annotations

import os
import re
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_r1_dedup_effect as r1d  # noqa: E402
from flliper.srt.mem_cache.unified_cache_components import ComponentType  # noqa: E402

FULL = int(ComponentType.FULL)


def _node(value=None, host=None, children=()):
    cd = [types.SimpleNamespace(value=None, host_value=None) for _ in range(FULL + 2)]
    cd[FULL].value = None if value is None else torch.arange(value)
    cd[FULL].host_value = None if host is None else torch.arange(host)
    return types.SimpleNamespace(component_data=cd, children={i: c for i, c in enumerate(children)})


def _tree():
    # root -> a (L1 128 + L2 128: duplicated) -> b (L1 only 64), c (L2 only 256); root -> d (L1 64 + L2 64: duplicated)
    b, c = _node(value=64), _node(host=256)
    a = _node(value=128, host=128, children=(b, c))
    d = _node(value=64, host=64)
    return _node(children=(a, d))


def _sched(root, page_bytes=786432, P=64, complete=1000, slots=16384):
    arena = types.SimpleNamespace(stats=lambda: {"slots": slots, "complete": complete})
    hp = types.SimpleNamespace(_page_bytes=page_bytes, _arena_page_tokens=P, arena=arena)
    group = types.SimpleNamespace(anchor_entry=types.SimpleNamespace(host_pool=hp), page_size=P)
    return types.SimpleNamespace(tree_cache=types.SimpleNamespace(root_node=root, cache_controller=types.SimpleNamespace(mem_pool_host=group)))


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    fe.reset_for_tests()
    r1d._STATE["t"] = None
    r1d._STATE["walk"] = None
    monkeypatch.delenv("FLLIPER_FORMHP_R1_DEDUP_S", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_R1_DEDUP_SLICE_MS", raising=False)
    yield
    fe.reset_for_tests()


def test_walk_counts_l1_l2_and_the_duplicated_tokens():
    l1, l2, dup, nodes, ticks, ms = r1d.walk(_tree(), FULL)
    assert (l1, l2, dup, nodes, ticks) == (128 + 64 + 64, 128 + 256 + 64, 128 + 64, 4, 1)
    assert ms >= 0.0


def test_a_walk_resumes_across_slices_and_counts_the_whole_tree():
    """Review 79: a 5-ms slice per pass, the stack kept across passes, the whole tree counted (no biased stop)."""
    root = _node(children=tuple(_node(value=64, host=64) for _ in range(600)))
    t = [0.0]

    def clock():
        t[0] += 0.001  # 1 ms per clock read: every slice stops at its first check (256 nodes)
        return t[0]

    w = r1d.Walk(root, FULL)
    steps = 0
    while not w.step(0.0001, clock=clock):
        steps += 1
        assert w.nodes == 256 * steps  # one slice = 256 nodes here
    assert w.nodes == 600 and w.dup == 600 * 64 and w.ticks == 3


def test_tick_feeds_one_line_per_window_with_dup_gib(monkeypatch):
    t = [100.0]
    monkeypatch.setattr(fe, "_clock", lambda: t[0])
    s = _sched(_tree())
    res = r1d.tick(s, now=1000.0)
    assert res["dup_tokens"] == 192 and res["bytes_per_token"] == 786432 // 64 and res["ticks"] == 1 and res["approx"] == 0
    assert res["dup_gib"] == pytest.approx(192 * 12288 / 2**30)
    assert res["arena_complete_gib"] == pytest.approx(1000 * 786432 / 2**30)
    assert r1d.tick(s, now=1030.0) is None  # inside the 60-s window: no second walk
    t[0] += 61.0
    lines = [x for x in fe.tick() if "name=r1_dedup" in x]
    assert len(lines) == 1, lines
    f = dict(re.findall(r"(\w+)=(\S+)", lines[0]))
    assert f["verdict"] == "IMPL_GAP" and f["dup_tokens"] == "192" and f["l2_tokens"] == "448" and f["arena_complete"] == "1000"
    assert f["physics"] == "unknown" and f["ticks"] == "1" and f["approx"] == "0" and "walk_ms" in f and f["dup_share_of_l2"] == "0.429"


def test_off_and_no_tree_are_quiet(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_R1_DEDUP_S", "0")
    assert r1d.tick(_sched(_tree()), now=1.0) is None
    monkeypatch.delenv("FLLIPER_FORMHP_R1_DEDUP_S")
    assert r1d.tick(types.SimpleNamespace(tree_cache=None), now=1.0) is None


def test_a_big_tree_feeds_its_result_only_when_the_walk_is_complete(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_R1_DEDUP_SLICE_MS", "0.000001")  # every pass stops at its first check
    root = _node(children=tuple(_node(value=64, host=64) for _ in range(600)))
    s = _sched(root)
    got = [r1d.tick(s, now=1000.0 + i) for i in range(5)]
    done = [g for g in got if g is not None]
    assert len(done) == 1 and done[0]["nodes"] == 600 and done[0]["approx"] == 1 and done[0]["ticks"] >= 3, got


# formhp-arenadup-1103: the arena by PAGE HASH -- L1 pages held twice, and COMPLETE arena slots no tree node maps to (orphans)
ARENA = {"h1": (10, 2), "h2": (11, 2), "h3": (12, 2), "h4": (13, 1), "h9": (19, 2)}  # page hash -> (slot, state); 2 = COMPLETE


def _hnode(value=None, host=None, hv=None, children=()):
    n = _node(value=value, host=host, children=children)
    n.hash_value = hv
    return n


def _lookup(keys):
    import numpy as np

    got = [ARENA.get(k, (-1, 0)) for k in keys]
    return np.asarray([g[0] for g in got], dtype=np.int64), np.asarray([g[1] for g in got], dtype=np.int8)


def _htree():
    # L1 node with pages h1,h2 (both COMPLETE -> held twice), L1 node with h4 (claimed, not COMPLETE), L2-only node with h3 (COMPLETE,
    # a tree slot but no L1 duplicate), an L1 node without page hashes (unhashed, 64 tokens); h9 is COMPLETE but no node maps to it
    a = _hnode(value=128, hv=["h1", "h2"])
    b = _hnode(value=64, hv=["h4"])
    c = _hnode(host=64, hv=["h3"])
    d = _hnode(value=64, hv=None)
    return _hnode(children=(a, b, c, d))


def test_walk_counts_l1_pages_held_twice_and_the_tree_slots():
    w = r1d.Walk(_htree(), FULL, lookup=_lookup)
    while not w.step(1.0):
        pass
    assert w.arena_dup_pages == 2 and w.tree_slots == {10, 11, 12} and w.unhashed == 64 and w.stems == 4


def test_tick_names_arena_dup_and_orphans_through_the_store_stems(monkeypatch):
    t = [100.0]
    monkeypatch.setattr(fe, "_clock", lambda: t[0])
    s = _sched(_htree(), complete=4)  # 4 COMPLETE slots in the arena: 10, 11, 12, 19
    seen = []

    def find_slots_np(stems):
        seen.extend(stems)
        return _lookup([x[: -len("_sfx")] for x in stems])

    hp = s.tree_cache.cache_controller.mem_pool_host.anchor_entry.host_pool
    hp.arena.find_slots_np = find_slots_np
    s.tree_cache.cache_controller.storage_backend = types.SimpleNamespace(_suffix_for_key=lambda k: ("_sfx",))
    res = r1d.tick(s, now=1000.0)
    assert seen and all(x.endswith("_sfx") for x in seen)  # the store stems, as the load-chain proof builds them
    assert res["arena_dup_pages"] == 2 and res["tree_slots"] == 3 and res["orphan_slots"] == 1
    assert res["arena_dup_gib"] == pytest.approx(2 * 786432 / 2**30) and res["orphan_gib"] == pytest.approx(786432 / 2**30)
    assert res["arena_dup_share"] == pytest.approx(0.5) and res["unhashed_tokens"] == 64 and res["lookup_ms"] >= 0.0
    t[0] += 61.0
    f = dict(re.findall(r"(\w+)=(\S+)", [x for x in fe.tick() if "name=r1_dedup" in x][0]))
    for k in ("arena_dup_gib", "arena_dup_share", "tree_slots", "orphan_slots", "orphan_gib", "unhashed_tokens", "lookup_ms", "stems"):
        assert k in f, k
    assert f["orphan_slots"] == "1" and f["tree_slots"] == "3" and f["verdict"] == "IMPL_GAP"


def test_a_big_lookup_is_sliced_across_passes(monkeypatch):
    """Thousands of page hashes in one node: the lookup runs in LOOKUP_BATCH batches, the slice checks its clock between them."""
    monkeypatch.setattr(r1d, "LOOKUP_BATCH", 100)
    big = _hnode(value=64 * 500, hv=[f"h1" if i == 0 else f"x{i}" for i in range(500)])
    root = _hnode(children=(big,))
    t = [0.0]

    def clock():
        t[0] += 0.001  # 1 ms per clock read: each slice resolves ~1 batch
        return t[0]

    w = r1d.Walk(root, FULL, lookup=_lookup)
    steps = 0
    while not w.step(0.0015, clock=clock):
        steps += 1
        assert steps < 50
    assert w.stems == 500 and w.arena_dup_pages == 1 and steps >= 3
