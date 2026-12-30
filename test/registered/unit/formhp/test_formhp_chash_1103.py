"""formhp-chash-1103 (strand 5b): the L2 KV arena drops its copy of an L1-resident (KV-stream host copy), store-backed page once
that page's generation is L3-secured -- inside the r1_dedup walk's lookup, on a REAL shared arena (arena.c), with the real
l3_secured record. One test per danger direction:

* L3 loss      -- a page whose L3 copy is not proven (record AND index) is never dropped, it is requested of the write-behind;
                  a released page that lost its L3 listing later is HARM in the line.
* evict w/o copy -- a referenced slot (tree host value / reader / write-behind pin) and a node that is not store-backed
                  (Full host value, or not l3_present) keep their arena copy.
* bytes unequal -- a slot freed and re-claimed for another page between the check and the drop is never dropped (generation
                  bound); the copy-on-evict from the host copy is byte-identical to the dropped L2 copy."""
from __future__ import annotations

import os
import re
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_chash as ch  # noqa: E402
from flliper.srt import formhp_r1_dedup_effect as r1d  # noqa: E402
from flliper.srt.mem_cache import l3_secured as l3s  # noqa: E402
from flliper.srt.mem_cache.storage.file.hicache_arena import ShmArena  # noqa: E402
from flliper.srt.mem_cache.unified_cache_components import ComponentType  # noqa: E402

FULL = int(ComponentType.FULL)
SB = 64


# -- a real arena, a store backend double (KV keys carry no suffix; an L3 stem index as a set) -------------------------------
class _Backend:
    def __init__(self):
        self.l3 = set()

    def _suffix_for_key(self, k):
        return ("",)

    def l3_listed(self, stems):
        return [s in self.l3 for s in stems]


def _arena(tmp_path, slots=64):
    return ShmArena(str(tmp_path / f"arena-{slots}.bin"), SB, slots)


def _put(a, stems):
    """claim + complete ``stems``; returns {stem: (slot, gen)}."""
    got = a.claim_slots(stems, [SB] * len(stems))
    a.complete_slots([g[0] for g in got], [g[2] for g in got], [(0, SB)])
    return {s: (int(g[0]), int(g[2])) for s, g in zip(stems, got)}


def _secure(a, be, placed, stems):
    """the write-behind's two proofs: the shared record (this generation copied) and the L3 index lists the stem."""
    sl = [placed[s][0] for s in stems]
    l3s.publish(a, sl, [placed[s][1] for s in stems])
    be.l3.update(stems)


def _state(a, stem):
    s, st = a.find_slots_np([stem])
    return int(s[0]), int(st[0])


class _Node(types.SimpleNamespace):
    """a tree node stand-in that takes a weakref, like UnifiedTreeNode (the release remembers its node weakly)"""


def _node(value=None, host=None, hv=None, l3=False, children=()):
    cd = [types.SimpleNamespace(value=None, host_value=None) for _ in range(FULL + 2)]
    cd[FULL].value = None if value is None else torch.arange(value)
    cd[FULL].host_value = None if host is None else torch.arange(host)
    n = _Node(component_data=cd, children={i: c for i, c in enumerate(children)}, hash_value=hv, l3_present=l3)
    return n


def _releaser(a, be):
    hp = types.SimpleNamespace(arena=a)
    return ch.Releaser(types.SimpleNamespace(), hp, a, be)


def _walk(root, a, rel):
    lookup = lambda keys: a.find_slots_np(list(keys))  # noqa: E731 -- stems == keys (no suffix)
    rel.begin_walk()
    w = r1d.Walk(root, FULL, lookup=lookup, hook=rel.on_batch)
    while not w.step(1.0):
        pass
    return w


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    fe.reset_for_tests()
    ch._reset_for_tests()
    r1d._STATE.update(t=None, walk=None, rel=None, gate_t=None)
    for k in ("FLLIPER_FORMHP_CHASH", "FLLIPER_FORMHP_CHASH_S", "FLLIPER_FORMHP_CHASH_PERSIST_S", "FLLIPER_FORMHP_R1_DEDUP_S",
              "FLLIPER_FORMHP_R1_DEDUP_SLICE_MS"):
        monkeypatch.delenv(k, raising=False)
    yield
    fe.reset_for_tests()
    ch._reset_for_tests()


# -- arena.c: the generation-bound drop ------------------------------------------------------------------------------------------
def test_drop_unreferenced_gen_statuses(tmp_path):
    a = _arena(tmp_path)
    p = _put(a, ["s1", "s2", "s3"])
    a.ref_slots([p["s2"][0]], +1)                       # a tree host value / reader holds s2
    held = a.claim_slots(["s4"], [SB])[0]               # s4 claimed, never completed
    st = a.drop_unreferenced_gen([p["s1"][0], p["s2"][0], p["s3"][0], held[0]],
                                 [p["s1"][1], p["s2"][1], p["s3"][1] + 7, held[2]])
    assert st.tolist() == [1, 3, 2, 4]
    assert _state(a, "s1") == (-1, 0) and _state(a, "s2")[1] == 2 and _state(a, "s3")[1] == 2
    assert a.stats()["complete"] == 2


def test_a_slot_recycled_for_another_page_is_never_dropped_under_the_old_generation(tmp_path):
    """bytes unequal: free + re-claim moves the generation -- the drop judged on the old one refuses the new page."""
    a = _arena(tmp_path, slots=1)
    p = _put(a, ["old"])
    a.free_slots([p["old"][0]], reason="test")
    q = _put(a, ["new"])
    assert q["new"][0] == p["old"][0] and q["new"][1] != p["old"][1]
    st = a.drop_unreferenced_gen([p["old"][0]], [p["old"][1]])
    assert st.tolist() == [2] and _state(a, "new")[1] == 2


# -- the release inside the walk -------------------------------------------------------------------------------------------------
def test_secured_pages_of_a_store_backed_l1_node_are_released(tmp_path):
    a, be = _arena(tmp_path), _Backend()
    p = _put(a, ["h1", "h2", "h3"])
    _secure(a, be, p, ["h1", "h2", "h3"])
    root = _node(children=(_node(value=192, hv=["h1", "h2", "h3"], l3=True),))
    rel = _releaser(a, be)
    w = _walk(root, a, rel)
    assert w.released_pages == 3 and w.arena_dup_pages == 0 and w.tree_slots == set()
    assert a.stats()["complete"] == 0 and all(_state(a, h) == (-1, 0) for h in ("h1", "h2", "h3"))
    res = rel.walk_done(w.arena_dup_pages, page_bytes=786432, complete=a.stats()["complete"], slots=64)
    assert res["released_pages"] == 3 and res["arena_dup_gib"] == 0.0 and res["released_total_pages"] == 3


def test_l3_loss_an_unsecured_page_stays_and_is_requested(tmp_path):
    """danger L3 loss: no record, or a record whose stem the L3 index does not list (the LRU took the file) -> kept."""
    a, be = _arena(tmp_path), _Backend()
    p = _put(a, ["u1", "u2", "u3"])
    l3s.publish(a, [p["u2"][0]], [p["u2"][1]])           # u2: recorded, but not listed in the index
    _secure(a, be, p, ["u3"])                             # u3: both proofs
    root = _node(children=(_node(value=192, hv=["u1", "u2", "u3"], l3=True),))
    rel = _releaser(a, be)
    w = _walk(root, a, rel)
    assert w.released_pages == 1 and _state(a, "u3") == (-1, 0)
    assert _state(a, "u1")[1] == 2 and _state(a, "u2")[1] == 2 and w.arena_dup_pages == 2
    assert rel.w["deferred"] == 2
    assert {p["u1"][0], p["u2"][0]} <= set(getattr(a, "_l3wb_urgent", set()))   # asked of the write-behind first
    res = rel.walk_done(w.arena_dup_pages, page_bytes=786432, complete=2, slots=64)
    assert res["chash_deferred_pages"] == 2 and res["deferred_gib"] == pytest.approx(2 * 786432 / 2**30)


def test_evict_without_copy_referenced_and_not_store_backed_pages_stay(tmp_path):
    """danger eviction without a copy: a referenced slot, a node with a Full host value (backuped), a node not l3_present,
    and an L2-only node (no device rows) all keep their arena copies."""
    a, be = _arena(tmp_path), _Backend()
    stems = ["r1", "b1", "n1", "l2"]
    p = _put(a, stems)
    _secure(a, be, p, stems)
    a.ref_slots([p["r1"][0]], +1)
    root = _node(children=(_node(value=64, hv=["r1"], l3=True),           # referenced
                           _node(value=64, host=64, hv=["b1"], l3=True),  # backuped: its host value IS the slot
                           _node(value=64, hv=["n1"], l3=False),          # not store-backed: a publish would ask again
                           _node(host=64, hv=["l2"], l3=True)))           # no device rows: the arena copy is the only one
    rel = _releaser(a, be)
    w = _walk(root, a, rel)
    assert w.released_pages == 0 and all(_state(a, s)[1] == 2 for s in stems)
    assert rel.w["refused_ref"] == 1 and rel.w["ineligible_dup"] == 2


def test_bytes_unequal_a_slot_recycled_during_the_check_is_not_dropped(tmp_path, monkeypatch):
    """danger bytes unequal: the slot is freed and re-claimed for ANOTHER page while the release asks l3_secured -- the
    generation read before and after differs, the new page is never dropped."""
    a, be = _arena(tmp_path, slots=1), _Backend()
    p = _put(a, ["g1"])
    _secure(a, be, p, ["g1"])
    real = l3s.secured

    def racing(arena, slots, backend=None, evicting_ok=False):
        out = real(arena, slots, backend, evicting_ok)
        arena.free_slots([p["g1"][0]], reason="test")
        _put(arena, ["other"])                     # same slot, new generation, another page's bytes
        return out

    monkeypatch.setattr(l3s, "secured", racing)
    root = _node(children=(_node(value=64, hv=["g1"], l3=True),))
    rel = _releaser(a, be)
    w = _walk(root, a, rel)
    assert w.released_pages == 0 and _state(a, "other")[1] == 2


def test_kept_and_unreadable_keep_lists_release_nothing(tmp_path, monkeypatch):
    from flliper.srt.mem_cache.storage.file.hicache_arena import stem_keys_lo
    from flliper.srt.pdflip import handoff_pending as hpd

    a, be = _arena(tmp_path), _Backend()
    p = _put(a, ["k1", "k2"])
    _secure(a, be, p, ["k1", "k2"])
    keep = types.SimpleNamespace(keys=np.sort(np.asarray(stem_keys_lo(["k1"]), dtype=np.uint64)))
    monkeypatch.setattr(hpd, "keep_for", lambda pool: keep)
    root = _node(children=(_node(value=128, hv=["k1", "k2"], l3=True),))
    rel = _releaser(a, be)
    w = _walk(root, a, rel)
    assert w.released_pages == 1 and _state(a, "k1")[1] == 2 and rel.w["kept"] == 1

    def boom(pool):
        raise OSError("mark dir gone")

    monkeypatch.setattr(hpd, "keep_for", boom)
    p2 = _put(a, ["k3"])
    _secure(a, be, p2, ["k3"])
    w = _walk(_node(children=(_node(value=64, hv=["k3"], l3=True),)), a, rel)
    assert w.released_pages == 0 and _state(a, "k3")[1] == 2 and rel.w["keep_unreadable"] == 1


# -- the persistence census and the line -----------------------------------------------------------------------------------------
def test_a_released_page_that_lost_its_l3_file_on_the_device_is_republished_off_it_harm(tmp_path, monkeypatch):
    """review 90 F2: the L3 file is the released page's only store copy. The LRU unlink (or the census) clears the node's
    l3_present while it is on the device (a publish path backs it up again); a node that already left the device lost it: HARM."""
    t = [100.0]
    monkeypatch.setattr(fe, "_clock", lambda: t[0])
    clk = [0.0]
    a, be = _arena(tmp_path), _Backend()
    p = _put(a, ["x1", "x2"])
    _secure(a, be, p, ["x1", "x2"])
    n1 = _node(value=64, hv=["x1"], l3=True)
    n2 = _node(value=64, hv=["x2"], l3=True)
    root = _node(children=(n1, n2, _node(value=64, hv=["gap"], l3=True)))
    rel = ch.Releaser(types.SimpleNamespace(), types.SimpleNamespace(arena=a), a, be, clock=lambda: clk[0])
    ch._STATE["rel"] = rel
    w = _walk(root, a, rel)
    r0 = rel.walk_done(w.arena_dup_pages, 786432, 0, 64)
    assert w.released_pages == 2 and r0["released_unpersisted"] == 0 and r0["l3_unpersisted_now"] == 1   # "gap": nowhere
    # the LRU unlinks x1 (its thread -> note_l3_unlink): x1's node is still on the device -> l3_present cleared at the walk start
    be.l3.discard("x1")
    ch.note_l3_unlink("x1")
    assert rel.unlinked
    # x2's node leaves the device (L3-DROP), later the LRU unlinks x2's file: no tier holds the page -> HARM
    n2.component_data[FULL].value = None
    be.l3.discard("x2")
    clk[0] += 61.0
    w = _walk(root, a, rel)
    assert n1.l3_present is False and rel.w["l3_cleared"] == 1
    r1 = rel.walk_done(w.arena_dup_pages, 786432, 0, 64)
    assert r1["l3_live_pages_unpersisted"] == 1           # "gap" missed L3 in both censuses
    # a node off the device is not walked as L1 (the census cannot see it): the LRU's unlink callback names the loss
    ch.note_l3_unlink("x2")
    rel.begin_walk()
    assert rel.walk_done(0, 786432, 0, 64)["released_unpersisted"] == 0   # review 92 R1: one walk without a hit is not enough
    rel.begin_walk()
    res = rel.walk_done(0, 786432, 0, 64)
    assert res["released_unpersisted"] == 1
    t[0] += 61.0
    lines = [x for x in fe.tick() if "name=chash" in x]
    f = dict(re.findall(r"(\w+)=(\S+)", lines[0]))
    assert f["verdict"] == "HARM" and f["released_unpersisted"] == "1" and f["l3_cleared"] == "1"


def test_released_pages_are_touched_in_the_l3_lru(tmp_path):
    """review 90 F2 (a): the released page's L3 file becomes the youngest the LRU holds (in-memory touch, no disk I/O)."""
    a, be = _arena(tmp_path), _Backend()
    touched = []
    be._l3_refresh_kept = lambda stems, mtime=True: (touched.append((sorted(stems), mtime)), len(stems))[1]
    p = _put(a, ["y1", "y2", "y3"])
    _secure(a, be, p, ["y1", "y2"])
    rel = _releaser(a, be)
    w = _walk(_node(children=(_node(value=192, hv=["y1", "y2", "y3"], l3=True),)), a, rel)
    assert w.released_pages == 2 and touched == [(["y1", "y2"], False)] and rel.w["l3_touched"] == 2


def test_line_ok_when_only_the_backlog_is_left(tmp_path, monkeypatch):
    t = [100.0]
    monkeypatch.setattr(fe, "_clock", lambda: t[0])
    a, be = _arena(tmp_path), _Backend()
    p = _put(a, ["o1", "o2"])
    _secure(a, be, p, ["o1"])
    rel = _releaser(a, be)
    w = _walk(_node(children=(_node(value=128, hv=["o1", "o2"], l3=True),)), a, rel)
    rel.walk_done(w.arena_dup_pages, 786432, a.stats()["complete"], 64)
    t[0] += 61.0
    f = dict(re.findall(r"(\w+)=(\S+)", [x for x in fe.tick() if "name=chash" in x][0]))
    assert f["verdict"] == "OK" and f["released_pages"] == "1" and f["chash_deferred_pages"] == "1"
    assert "arena_shrinkable_gib" in f and "copy_on_evict_ms_p90" in f and "release_ms_p90" in f


# -- the gate, the tick, the eviction hook ---------------------------------------------------------------------------------------
def test_gate_names_why_and_opens_only_on_form_b_solo(tmp_path, monkeypatch):
    from flliper.srt import formhp_detach as fd
    from flliper.srt import formhp_kvstream as kvs

    a, be = _arena(tmp_path), _Backend()
    dev = types.SimpleNamespace(kv_streamed=True)
    hp = types.SimpleNamespace(arena=a, device_pool=dev, _owner_tok=None)
    tree = types.SimpleNamespace(cache_controller=types.SimpleNamespace(mem_pool_host=hp, storage_backend=be), tp_world_size=1)
    monkeypatch.setattr(fd, "host_is_detached", lambda: False)
    assert ch.gate(tree)[0] == "not_formb_solo"
    monkeypatch.setattr(fd, "host_is_detached", lambda: True)
    assert ch.gate(tree)[0] is None and ch.releaser_for(tree) is not None
    hp._owner_tok = torch.arange(4)
    assert ch.gate(tree)[0] == "token_cut"
    hp._owner_tok = None
    dev.kv_streamed = False
    assert kvs.pool_streamed(dev) is False and ch.gate(tree)[0] == "kv_not_streamed"
    dev.kv_streamed = True
    tree.tp_world_size = 3
    assert ch.gate(tree)[0] == "tp_group"
    tree.tp_world_size = 1
    monkeypatch.setenv("FLLIPER_FORMHP_CHASH", "0")
    assert ch.gate(tree)[0] == "switch_off" and ch.releaser_for(tree) is None


def test_tick_releases_every_chash_period_and_r1_dedup_counts_the_residual(tmp_path, monkeypatch):
    from flliper.srt import formhp_detach as fd

    t = [100.0]
    monkeypatch.setattr(fe, "_clock", lambda: t[0])
    monkeypatch.setattr(fd, "host_is_detached", lambda: True)
    a, be = _arena(tmp_path), _Backend()
    p = _put(a, ["t1", "t2"])
    _secure(a, be, p, ["t1"])
    hp = types.SimpleNamespace(arena=a, device_pool=types.SimpleNamespace(kv_streamed=True), _owner_tok=None,
                               _page_bytes=786432, _arena_page_tokens=64)
    root = _node(children=(_node(value=128, hv=["t1", "t2"], l3=True),))
    sched = types.SimpleNamespace(tree_cache=types.SimpleNamespace(
        root_node=root, tp_world_size=1, cache_controller=types.SimpleNamespace(mem_pool_host=hp, storage_backend=be)))
    res = r1d.tick(sched, now=1000.0)
    assert res is not None and res["arena_dup_pages"] == 1 and _state(a, "t1") == (-1, 0)   # t2 not secured: the residual
    assert r1d.tick(sched, now=1005.0) is None                     # inside the 10-s chash period
    _secure(a, be, p, ["t2"])
    r1d.tick(sched, now=1011.0)                                     # release-only walk (r1_dedup's 60 s not due)
    assert _state(a, "t2") == (-1, 0)
    t[0] += 61.0
    names = {re.search(r"name=(\S+)", x).group(1) for x in fe.tick()}
    assert {"chash", "r1_dedup"} <= names


def test_note_evict_write_times_the_copy_of_a_store_backed_node(tmp_path, monkeypatch):
    t = [100.0]
    monkeypatch.setattr(fe, "_clock", lambda: t[0])
    a, be = _arena(tmp_path), _Backend()
    tree = types.SimpleNamespace()
    rel = ch.Releaser(tree, types.SimpleNamespace(arena=a), a, be)
    ch._STATE["rel"] = rel
    ch.note_evict_write(tree, types.SimpleNamespace(l3_present=True, hash_value=["a", "b"]), 12.5, 128)
    ch.note_evict_write(tree, types.SimpleNamespace(l3_present=False, hash_value=["c"]), 99.0, 64)   # not a released node
    rel.walk_done(0, 786432, 0, 64)
    t[0] += 61.0
    f = dict(re.findall(r"(\w+)=(\S+)", [x for x in fe.tick() if "name=chash" in x][0]))
    assert f["copy_on_evict_n"] == "1" and f["copy_on_evict_ms_p90"] == "12.5" and f["copy_on_evict_pages"] == "2"


# -- bytes: the copy-on-evict from the host copy equals the dropped L2 copy ------------------------------------------------------
def test_copy_on_evict_from_the_host_copy_is_byte_identical_to_the_released_l2_copy():
    """The release drops an L2 page whose bytes the host copy rows hold; the eviction later writes them back
    (``_backup_paged_copy``: the R1 kernel on a CUDA box, its torch path here -- the kernel is verified against it at
    runtime). The page written at the eviction equals the page written at the publish, byte for byte."""
    from flliper.srt.mem_cache.pool_host import arena_pool as ap

    P, L, H, D, dtype, slots = 4, 3, 2, 8, torch.bfloat16, 6
    e = torch.empty(0, dtype=dtype).element_size()
    cell = H * D * e
    block = P * cell
    pb = 2 * L * block + 16
    pool = object.__new__(ap.ArenaMHAHostPool)
    pool._arena_page_tokens = P
    pool._page_view = torch.zeros((slots, pb), dtype=torch.uint8)
    pool._page_bytes = pb
    pool._k_offs_b = [l * block for l in range(L)]
    pool._v_offs_b = [L * block + l * block for l in range(L)]
    pool._data_base = int(pool._page_view.data_ptr())
    pool._all_pinned = True
    pool.head_num, pool.head_dim, pool.dtype = H, D, dtype
    pool.element_dim = H * D
    pool.pin_slots = lambda s: 0
    g = torch.Generator().manual_seed(5)
    rows = 32
    kb = [torch.randn((rows, H, D), generator=g).to(dtype) for _ in range(L)]
    vb = [torch.randn((rows, H, D), generator=g).to(dtype) for _ in range(L)]
    dp = types.SimpleNamespace(k_buffer=kb, v_buffer=vb)   # the streamed pool's host copy (CPU rows)
    di = torch.tensor([4, 5, 6, 7, 20, 21, 22, 23], dtype=torch.int64)   # two pages of a node
    ap.ArenaMHAHostPool._backup_paged_copy(pool, dp, torch.tensor([0, 1]), di)     # the publish
    published = pool._page_view[[0, 1]].clone()
    pool._page_view[[0, 1]] = 0                                                      # the release drops the L2 copy
    ap.ArenaMHAHostPool._backup_paged_copy(pool, dp, torch.tensor([3, 5]), di)     # the copy-on-evict, fresh slots
    assert torch.equal(pool._page_view[[3, 5]], published)
    for l in range(L):
        want = kb[l].view(torch.uint8).reshape(rows, -1)[di].reshape(2, block)
        assert torch.equal(pool._page_view[[3, 5], pool._k_offs_b[l]:pool._k_offs_b[l] + block], want)


def test_a_node_evicted_between_push_and_lookup_is_not_released(tmp_path):
    """the walk spans scheduler passes: the page is pushed in one pass, looked up in the next -- a node that left the device
    (or got a host value) meanwhile is re-read at the drain and keeps its arena copy (the only L2 copy now)."""
    a, be = _arena(tmp_path), _Backend()
    p = _put(a, ["e1"])
    _secure(a, be, p, ["e1"])
    node = _node(value=64, hv=["e1"], l3=True)
    rel = _releaser(a, be)
    rel.begin_walk()
    w = r1d.Walk(_node(children=(node,)), FULL, lookup=lambda k: a.find_slots_np(list(k)), hook=rel.on_batch)
    t = [0.0]

    def clock():
        t[0] += 1.0
        return t[0]

    assert not w.step(1e-9, clock=clock)          # pushed, the drain did not fit the slice
    assert w.pending_keys == ["e1"]
    node.component_data[FULL].value = None         # evicted (L3-DROP / demote) before the next pass
    while not w.step(1e9):
        pass
    assert w.released_pages == 0 and _state(a, "e1")[1] == 2


def test_bytes_unequal_a_slot_recycled_right_before_the_drop_is_refused_in_c(tmp_path):
    """danger bytes unequal, the last window: the slot is recycled AFTER both generation reads, right before the C drop -- the
    drop is bound to the judged generation (arena_drop_unreferenced_gen) and refuses the new page (status 2)."""
    a, be = _arena(tmp_path, slots=1), _Backend()
    p = _put(a, ["d1"])
    _secure(a, be, p, ["d1"])
    real_gen, real_plain = a.drop_unreferenced_gen, a.drop_unreferenced
    seen = []

    def _recycle():
        a.free_slots([p["d1"][0]], reason="test")
        _put(a, ["d2"])

    def recycle_then_drop(slots, gens, key_lo=None, reason="chash_release"):
        _recycle()
        st = real_gen(slots, gens, key_lo=key_lo, reason=reason)
        seen.append(st.tolist())
        return st

    def recycle_then_plain_drop(slots):   # any drop entry: the recycle lands right before it
        _recycle()
        return real_plain(slots)

    a.drop_unreferenced_gen = recycle_then_drop
    a.drop_unreferenced = recycle_then_plain_drop
    rel = _releaser(a, be)
    w = _walk(_node(children=(_node(value=64, hv=["d1"], l3=True),)), a, rel)
    assert _state(a, "d2")[1] == 2, "the recycled slot's NEW page was dropped"
    assert seen == [[2]] and w.released_pages == 0 and rel.w["refused_gen"] == 1



# -- review 90 F1: the aged reaper inside a drop (deterministic, through the test-only hook of arena.c) ------------------------
def _with_hook(a, fn):
    import ctypes

    CB = ctypes.CFUNCTYPE(None, ctypes.c_int64, ctypes.c_int32)
    cb = CB(fn)
    a._lib.arena_test_set_drop_hook(ctypes.cast(cb, ctypes.c_void_p))
    return cb


def _no_hook(a):
    a._lib.arena_test_set_drop_hook(None)


def _drop(a, entry, s0, g0):
    if entry == "gen":
        return a.drop_unreferenced_gen([s0], [g0]).tolist()[0]
    return 1 if a.drop_unreferenced([s0]) == 1 else 6


@pytest.mark.parametrize("entry", ["gen", "plain"])
def test_f1_the_aged_reaper_never_takes_a_slot_in_the_middle_of_a_drop(tmp_path, entry):
    """The page's arena copy is older than the reaper's 60 s; the reaper runs while the drop holds the slot EVICTING. The drop
    stamps touched_ms before its CAS, so the reaper sees the slot young: it takes nothing and the drop completes."""
    a = _arena(tmp_path, slots=2)
    p = _put(a, ["r1"])
    s0, g0 = p["r1"]
    a._lib.arena_test_age_touched(a._base, s0, 120_000)
    reaped = []
    cb = _with_hook(a, lambda slot, phase: reaped.append(a.reap_stale(60.0)))
    try:
        st = _drop(a, entry, s0, g0)
    finally:
        _no_hook(a)
    del cb
    assert reaped == [0] and st == 1 and _state(a, "r1") == (-1, 0) and a.stats()["complete"] == 0


@pytest.mark.parametrize("entry", ["gen", "plain"])
def test_f1_a_slot_the_reaper_took_anyway_is_left_to_its_new_owner(tmp_path, entry):
    """Fault injection: the stamp does not hold (aged inside the drop), the reaper frees the EVICTING slot and a claim takes it
    for ANOTHER page, which completes. The drop must neither unlink the new page's index cell, nor free its slot, nor
    restore a state on it; the occupancy counter stays exact and the old key is gone from the index."""
    a = _arena(tmp_path, slots=4)
    p = _put(a, ["old", "f1", "f2"])
    s0, g0 = p["old"]
    tmp = a.claim_slots(["tmp"], [SB])[0]          # moves the clock hand past the last slot: the next claim scans from s0
    a.free_slots([tmp[0]], reason="test")          # one slot of room by the counters (3 COMPLETE of 4)
    seen = []

    def hook(slot, phase):
        a._lib.arena_test_age_touched(a._base, slot, 120_000)
        seen.append(a.reap_stale(60.0))
        seen.append(_put(a, ["new"])["new"])

    cb = _with_hook(a, hook)
    try:
        st = _drop(a, entry, s0, g0)
    finally:
        _no_hook(a)
    del cb
    assert seen[0] == 1 and seen[1][0] == s0           # reaped, re-claimed for "new" (the clock hand's next slot)
    assert st == 6
    assert _state(a, "new") == (s0, 2) and _state(a, "old") == (-1, 0) and _state(a, "f1")[1] == 2
    assert a.stats()["complete"] == 3                   # f1 + f2 + new: our CAS's count was given back, not leaked


def test_f3_a_slot_whose_key_moved_is_not_dropped(tmp_path):
    from flliper.srt.mem_cache.storage.file.hicache_arena import stem_keys_lo

    a = _arena(tmp_path)
    p = _put(a, ["k1"])
    s0, g0 = p["k1"]
    st = a.drop_unreferenced_gen([s0], [g0], key_lo=np.asarray(stem_keys_lo(["other"]), dtype=np.uint64)).tolist()
    assert st == [5] and _state(a, "k1")[1] == 2
    st = a.drop_unreferenced_gen([s0], [g0], key_lo=np.asarray(stem_keys_lo(["k1"]), dtype=np.uint64)).tolist()
    assert st == [1]


def test_f4_the_release_hook_sees_small_batches(tmp_path):
    """review 90 F4: with the hook a lookup batch is HOOK_BATCH pages, the slice clock is checked between them."""
    a, be = _arena(tmp_path, slots=1024), _Backend()
    hv = [f"b{i}" for i in range(700)]
    sizes = []
    rel = _releaser(a, be)
    real = rel.on_batch

    def spy(keys, *args, **kw):
        sizes.append(len(keys))
        return real(keys, *args, **kw)

    rel.begin_walk()
    w = r1d.Walk(_node(children=(_node(value=700 * 64, hv=hv, l3=True),)), FULL,
                 lookup=lambda k: a.find_slots_np(list(k)), hook=spy)
    while not w.step(1.0):
        pass
    assert max(sizes) <= r1d.HOOK_BATCH and sum(sizes) == 700



# -- review 91 -------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("entry", ["gen", "plain"])
@pytest.mark.parametrize("what", ["gen", "key"])
def test_n1_a_cas_that_hit_a_recycled_slot_gives_the_page_back(tmp_path, entry, what):
    """review 91 N1: the slot was recycled between the reads and the CAS (page B in it, generation or key moved); the CAS
    took B to EVICTING. B goes back to COMPLETE, its index cell and the occupancy counter untouched (status 2 / 5)."""
    from flliper.srt.mem_cache.storage.file.hicache_arena import stem_keys_lo

    a = _arena(tmp_path, slots=2)
    p = _put(a, ["b1"])
    s0, g0 = p["b1"]
    xor = 0x5A if what == "key" else 0
    cb = _with_hook(a, lambda slot, phase: a._lib.arena_test_perturb(a._base, slot, 1 if what == "gen" else 0, xor))
    try:
        if entry == "gen":
            st = a.drop_unreferenced_gen([s0], [g0], key_lo=np.asarray(stem_keys_lo(["b1"]), dtype=np.uint64)).tolist()[0]
        else:
            st = 1 if a.drop_unreferenced([s0]) == 1 else 0
    finally:
        _no_hook(a)
    del cb
    if xor:
        a._lib.arena_test_perturb(a._base, s0, 0, xor)   # the key back: the index cell must still find the page
    want = (2 if what == "gen" else 5) if entry == "gen" else 0
    assert st == want
    assert _state(a, "b1") == (s0, 2) and a.stats()["complete"] == 1


def _split(node, at):
    """``_split_node``: the prefix pages move into a NEW node (l3_present copied), the old object stays as the suffix child."""
    pre = _node(value=at * 64, hv=list(node.hash_value[:at]), l3=node.l3_present)
    node.hash_value = list(node.hash_value[at:])
    node.component_data[FULL].value = node.component_data[FULL].value[at * 64:]
    pre.children = {0: node}
    return pre


def test_n2_an_unlink_after_a_split_repairs_the_node_that_holds_the_page_now(tmp_path):
    a, be = _arena(tmp_path), _Backend()
    p = _put(a, ["s1", "s2"])
    _secure(a, be, p, ["s1", "s2"])
    old = _node(value=128, hv=["s1", "s2"], l3=True)
    root = _node(children=(old,))
    rel = _releaser(a, be)
    ch._STATE["rel"] = rel
    assert _walk(root, a, rel).released_pages == 2
    rel.walk_done(0, 786432, 0, 64)
    pre = _split(old, 1)                     # s1 now lives in the new prefix node, `old` is the suffix child with s2
    root.children = {0: pre}
    be.l3.discard("s1")
    ch.note_l3_unlink("s1")
    _walk(root, a, rel)
    assert pre.l3_present is False and old.l3_present is True and rel.w["l3_cleared"] == 1
    assert rel.walk_done(0, 786432, 0, 64)["released_unpersisted"] == 0


def test_n3_a_page_held_by_a_host_value_is_not_counted_lost(tmp_path):
    """review 91 N3: after the copy-on-evict the node holds the page in L2 (host value) -- not lost; a node deleted from the
    tree (no walk sees the key) is."""
    a, be = _arena(tmp_path), _Backend()
    p = _put(a, ["h1", "h2"])
    _secure(a, be, p, ["h1", "h2"])
    n1 = _node(value=64, hv=["h1"], l3=True)
    n2 = _node(value=64, hv=["h2"], l3=True)
    root = _node(children=(n1, n2))
    rel = _releaser(a, be)
    ch._STATE["rel"] = rel
    assert _walk(root, a, rel).released_pages == 2
    rel.walk_done(0, 786432, 0, 64)
    n1.component_data[FULL].value = None                     # demoted: device rows gone, the L2 copy is its host value
    n1.component_data[FULL].host_value = torch.arange(64)
    root.children = {0: n1}                                   # n2 deleted from the tree
    for h in ("h1", "h2"):
        be.l3.discard(h)
        ch.note_l3_unlink(h)
    _walk(root, a, rel)
    res = rel.walk_done(0, 786432, 0, 64)
    assert res["released_unpersisted"] == 0 and res["l3_cleared"] == 0 and len(rel.unlinked) == 1   # h2: one walk unseen
    _walk(root, a, rel)
    res = rel.walk_done(0, 786432, 0, 64)
    assert res["released_unpersisted"] == 1 and not rel.unlinked                                      # two walks: lost



# -- review 92 R1: a live node one walk does not see keeps its pending repair ----------------------------------------------------
def _released_and_unlinked(tmp_path):
    a, be = _arena(tmp_path), _Backend()
    p = _put(a, ["u1", "u2"])
    _secure(a, be, p, ["u1", "u2"])
    old = _node(value=128, hv=["u1", "u2"], l3=True)
    root = _node(children=(old,))
    rel = _releaser(a, be)
    ch._STATE["rel"] = rel
    assert _walk(root, a, rel).released_pages == 2
    rel.walk_done(0, 786432, 0, 64)
    be.l3.discard("u1")
    ch.note_l3_unlink("u1")
    return a, be, rel, root, old


def test_r1_a_split_in_the_middle_of_the_walk_is_repaired_by_the_next_walk(tmp_path):
    """The walk took the root's children onto its stack; then a split hangs the new prefix node (now holding u1) above that
    already-taken part: this walk visits only the suffix object. The key stays pending; the next walk repairs the prefix."""
    a, be, rel, root, old = _released_and_unlinked(tmp_path)
    rel.begin_walk()
    w = r1d.Walk(root, FULL, lookup=lambda k: a.find_slots_np(list(k)), hook=rel.on_batch)
    pre = _split(old, 1)
    root.children = {0: pre}
    while not w.step(1.0):
        pass
    assert rel.walk_done(0, 786432, 0, 64)["released_unpersisted"] == 0 and rel.unlinked
    _walk(root, a, rel)
    assert pre.l3_present is False and old.l3_present is True and rel.w["l3_cleared"] == 1
    assert rel.walk_done(0, 786432, 0, 64)["released_unpersisted"] == 0 and not rel.unlinked


def test_r1_a_lookup_batch_that_raised_does_not_give_the_key_up(tmp_path):
    a, be, rel, root, old = _released_and_unlinked(tmp_path)
    calls = [0]

    def flaky(keys):
        calls[0] += 1
        if calls[0] == 1:
            raise OSError("arena lookup failed")
        return a.find_slots_np(list(keys))

    rel.begin_walk()
    w = r1d.Walk(root, FULL, lookup=flaky, hook=rel.on_batch)
    while not w.step(1.0):
        pass
    assert rel.walk_done(0, 786432, 0, 64)["released_unpersisted"] == 0 and rel.unlinked
    _walk(root, a, rel)
    assert old.l3_present is False and rel.w["l3_cleared"] == 1
    assert rel.walk_done(0, 786432, 0, 64)["released_unpersisted"] == 0 and not rel.unlinked


def test_r1_a_split_between_push_and_drain_does_not_repair_the_suffix_object(tmp_path):
    """The page was pushed with the old object; a split before its drain moved it into a new prefix node. The drain does not
    repair the object that no longer carries the key; the next walk repairs the prefix."""
    a, be, rel, root, old = _released_and_unlinked(tmp_path)
    rel.begin_walk()
    w = r1d.Walk(root, FULL, lookup=lambda k: a.find_slots_np(list(k)), hook=rel.on_batch)
    t = [0.0]

    def clock():
        t[0] += 1.0
        return t[0]

    assert not w.step(1e-9, clock=clock)            # pushed u1/u2 with `old`, drain deferred
    pre = _split(old, 1)
    root.children = {0: pre}
    while not w.step(1e9):
        pass
    assert old.l3_present is True and rel.w["l3_cleared"] == 0
    assert rel.walk_done(0, 786432, 0, 64)["released_unpersisted"] == 0 and rel.unlinked
    _walk(root, a, rel)
    assert pre.l3_present is False and old.l3_present is True
    assert not rel.unlinked


def _mk_releaser():
    """walk_done reads only the Releaser's own bookkeeping -- no arena, no tree needed."""
    return ch.Releaser(types.SimpleNamespace(), types.SimpleNamespace(), None, None)


class _CountKey:
    """Hashable page-key stand-in that counts the comparisons made for it: LIST membership walks __eq__ over the elements, SET membership
    stays on the hash -- so the counter separates an O(n) scan from the old O(n x m) one without relying on wall-clock."""
    __slots__ = ("i",)
    N = 0

    def __init__(self, i):
        self.i = i

    def __hash__(self):
        return hash(self.i)

    def __eq__(self, other):
        _CountKey.N += 1
        return isinstance(other, _CountKey) and other.i == self.i


def test_k1_the_walk_end_overflow_gives_up_in_linear_time(monkeypatch):
    """instr-1103 K1 (boot 230as line shape, dozens of thousands pending): gone must be a SET -- with the old LIST the overflow scan
    compared every pending key against the gone list (O(n x m)). Counted deterministically: comparisons linear in the pending count."""
    _CountKey.N = 0
    monkeypatch.setattr(ch, "UNLINKED_CAP", 2000)
    rel = _mk_releaser()
    olds = [_CountKey(i) for i in range(1500)]              # one earlier walk already missed them: bumped to GIVE_UP_WALKS, gone at once
    fresh = [_CountKey(10_000 + i) for i in range(1500)]    # missed this walk the first time
    for k in olds:
        rel.unlinked_misses[k] = 1
    rel.unlinked.update(olds)
    rel.unlinked.update(fresh)
    rel.unlinked_at_start = rel.unlinked.copy()
    res = rel.walk_done(0, 786432, 0, 64)
    assert res["released_unpersisted"] == 1500 + 1000       # the give-ups + as many overflow extras as the cap asks for
    assert len(rel.unlinked) == 500
    assert _CountKey.N <= 12 * 3000                         # linear in the pending keys; the old LIST went into the millions


def test_k2_the_overflow_gives_up_the_longest_waiting_first(monkeypatch):
    """instr-1103 K2: 'the oldest are given up' (note_unlink_lo) -- among the overflow extras the key that already waited a walk gives
    up before one that joined during this walk; a bare set iteration would pick between them arbitrarily by hash order."""
    monkeypatch.setattr(ch, "UNLINKED_CAP", 2)
    rel = _mk_releaser()
    old, first_miss, joined_now = 1, 2, 3
    rel.unlinked_misses[old] = 1
    rel.unlinked.update((old, first_miss, joined_now))
    rel.unlinked_at_start = {old, first_miss}               # joined_now arrived mid-walk (LRU thread), never part of the walk's start
    res = rel.walk_done(0, 786432, 0, 64)
    assert res["released_unpersisted"] == 2                 # old gives up (GIVE_UP_WALKS reached); the overflow extra is first_miss...
    assert rel.unlinked == {joined_now}                     # ... chosen over joined_now: the longer-waiting key goes first


# -- formhp-chashgate-1103 (boot 230au: "not active ... form_a_group" on the Form B solo host) -----------------------------------
# No gate mock: the real R12 shadow (form_a_host_shadow.role / cut_role over the installed rank_role plan), the real detach mark
# (formhp_detach.host_is_detached reads _HOST_DETACHED).
@pytest.fixture
def form_a_plan(monkeypatch):
    from flliper.srt import rank_role

    monkeypatch.setenv("FLLIPER_PDFLIP_ENABLE_FORM_A_HOST_SHADOW", "1")

    def install(rank=0):
        rank_role.set_form_a_role_plan(rank_role.RankRolePlan.parse("host,worker,worker"), rank=rank)

    yield install
    rank_role.set_form_a_role_plan(None)


def _gate_tree(tmp_path, tp=1, owner_tok=None, streamed=True):
    tmp_path.mkdir(parents=True, exist_ok=True)
    a, be = _arena(tmp_path), _Backend()
    hp = types.SimpleNamespace(arena=a, device_pool=types.SimpleNamespace(kv_streamed=streamed), _owner_tok=owner_tok)
    return types.SimpleNamespace(cache_controller=types.SimpleNamespace(mem_pool_host=hp, storage_backend=be), tp_world_size=tp)


def test_gate_opens_on_the_detached_form_b_host_with_the_r12_shadow_active(tmp_path, monkeypatch, form_a_plan, caplog):
    from flliper.srt import formhp_detach as fd
    from flliper.srt.mem_cache import form_a_host_shadow as r12

    form_a_plan(rank=0)
    monkeypatch.setattr(fd, "_HOST_DETACHED", True)
    assert r12.role() == "host" and r12.cut_role() is None and fd.host_is_detached()   # the live 230au state
    tree = _gate_tree(tmp_path)
    assert ch.gate(tree)[0] is None
    with caplog.at_level("INFO"):
        assert ch.releaser_for(tree) is not None
    line = [r.getMessage() for r in caplog.records if "FORMHP-CHASH ON" in r.getMessage()]
    assert line and "'r12_role': 'host'" in line[0] and "'detached': True" in line[0]


def test_gate_closes_for_a_live_form_a_group_a_worker_and_the_token_cut(tmp_path, monkeypatch, form_a_plan, caplog):
    from flliper.srt import formhp_detach as fd
    from flliper.srt.distributed import utils as dutils

    form_a_plan(rank=0)
    monkeypatch.setattr(fd, "_HOST_DETACHED", False)              # a live group: TP0 + mirroring workers
    assert ch.gate(_gate_tree(tmp_path, tp=3))[0] == "not_formb_solo"
    monkeypatch.setattr(fd, "_HOST_DETACHED", True)
    assert ch.gate(_gate_tree(tmp_path / "a", tp=3))[0] == "tp_group"
    form_a_plan(rank=1)                                            # a worker rank
    assert ch.gate(_gate_tree(tmp_path / "b"))[0] == "form_a_worker"
    form_a_plan(rank=0)
    monkeypatch.setattr(dutils, "uneven_dcp_owner_bounds", lambda: (64, 0, 0))   # the token cut is installed
    assert ch.gate(_gate_tree(tmp_path / "c"))[0] == "token_cut"
    monkeypatch.setattr(dutils, "uneven_dcp_owner_bounds", lambda: None)
    assert ch.gate(_gate_tree(tmp_path / "d", owner_tok=torch.arange(4)))[0] == "token_cut"
    with caplog.at_level("INFO"):
        assert ch.releaser_for(_gate_tree(tmp_path / "e", streamed=False)) is None
    msg = [r.getMessage() for r in caplog.records if "not active" in r.getMessage()]
    assert msg and "kv_not_streamed inputs=" in msg[0] and "'kv_streamed': False" in msg[0] and "'r12_role': 'host'" in msg[0]


def _drop_leaf(anchor=False, children=None):
    """an l3_present device leaf: KV rows on the device, no host value; ``anchor`` = a mamba / GDN state on the device"""
    n = len(ComponentType)
    cd = [types.SimpleNamespace(value=None, host_value=None) for _ in range(n)]
    cd[FULL].value = torch.arange(64)
    if anchor:
        cd[int(ComponentType.MAMBA)].value = torch.tensor([3])
    return types.SimpleNamespace(l3_present=True, backuped=False, id=7, children=children or {}, component_data=cd,
                                 key=list(range(64)))


def test_l3_drop_on_the_detached_form_b_host_takes_the_e1_way_not_the_form_a_branch(monkeypatch, form_a_plan):
    """A released node evicted with arena room must be DEMOTED into L2 (E1: copy-on-evict), not dropped to L3 by the
    group-uniform Form A branch -- on the detached solo host there is no group."""
    from flliper.srt import formhp_detach as fd
    from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache as URC
    from flliper.srt.pdflip import pp_slot_fidelity as sf

    form_a_plan(rank=0)
    monkeypatch.setattr(fd, "_HOST_DETACHED", True)
    calls = []
    monkeypatch.setattr(URC, "_pdflip_l3_drop_forma", staticmethod(lambda self, n, t: calls.append("forma") or True))
    monkeypatch.setattr(URC, "_pdflip_l3_drop_under_pressure", staticmethod(lambda self, n: calls.append("e1") or False))
    tree = types.SimpleNamespace(**{sf.FLOOR_LOCAL_PP_ATTR: True}, ongoing_write_through={})
    node = _drop_leaf()
    assert URC._pdflip_l3_drop(tree, node, {}) is False          # room: not dropped -- the caller demotes (write_backup)
    assert calls == ["e1"]
    monkeypatch.setattr(fd, "_HOST_DETACHED", False)              # a live Form A group keeps its branch
    calls.clear()
    assert URC._pdflip_l3_drop(tree, node, {}) is True and calls == ["forma"]



# -- review 96 G1 + the solo-e1 line ---------------------------------------------------------------------------------------------
def _solo_drop_setup(monkeypatch, form_a_plan, pressure=True):
    from flliper.srt import formhp_detach as fd
    from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache as URC
    from flliper.srt.pdflip import pp_slot_fidelity as sf

    form_a_plan(rank=0)
    monkeypatch.setattr(fd, "_HOST_DETACHED", True)
    calls = []
    monkeypatch.setattr(URC, "_pdflip_l3_drop_forma", staticmethod(lambda self, n, t: calls.append("forma") or False))
    monkeypatch.setattr(URC, "_pdflip_l3_drop_under_pressure", staticmethod(lambda self, n: calls.append("e1") or pressure))
    tree = types.SimpleNamespace(**{sf.FLOOR_LOCAL_PP_ATTR: True}, ongoing_write_through={},
                                 _ud_clear_host_children=lambda n: calls.append("ud_h") or True,
                                 _ud_drop_unbacked_leaf=lambda n, t: calls.append("ud_drop"))
    return URC, tree, calls


@pytest.mark.parametrize("shape", ["anchor", "children"])
def test_g1_a_leaf_with_a_device_anchor_or_children_is_not_dropped_under_arena_pressure(monkeypatch, form_a_plan, shape):
    """review 96 G1: the Form A protection stays on the detached host -- under arena pressure such a leaf is NOT dropped
    here (no UD-H, no drop, no Form A branch either): the caller's write_backup / anchor saves / UD-LAST hold run."""
    monkeypatch.setenv("FLLIPER_PDFLIP_L3_DROP_ANCHOR_SAVE", "0")   # formhp-kvfree-1112: with the anchor save OFF the old protected route (the 'anchor' shape)
    URC, tree, calls = _solo_drop_setup(monkeypatch, form_a_plan, pressure=True)
    node = _drop_leaf(anchor=True) if shape == "anchor" else _drop_leaf(children={1: object()})
    assert URC._pdflip_l3_drop(tree, node, {}) is False
    assert calls == []                                    # neither E1, nor UD-H, nor the drop, nor the Form A branch


def test_g1_a_leaf_with_children_stays_protected_even_with_the_anchor_save_on(monkeypatch, form_a_plan):
    URC, tree, calls = _solo_drop_setup(monkeypatch, form_a_plan, pressure=True)
    assert URC._pdflip_l3_drop(tree, _drop_leaf(anchor=True, children={1: object()}), {}) is False and calls == []


def _anchor_save_setup(monkeypatch, form_a_plan, outcome, pass1=False):
    """formhp-kvfree-1112: a store-backed leaf with a device anchor under arena pressure; ``outcome`` = what K15's save does:
    'saved' (a readable copy exists), 'held' (K15 parked ITS OWN write: the walk's no-wait list took the node, NW_LAST set, returns False), 'foreign' (a write is pending
    that is not K15's own parked one: write_through_pending_id set, no NW_LAST, returns False), 'lost' (no copy, nothing pending). ``pass1`` = UD-LAST's pass-1 list is open."""
    from flliper.srt import formhp_detach as fd  # noqa: F401
    from flliper.srt.pdflip import ud_last as udl

    URC, tree, calls = _solo_drop_setup(monkeypatch, form_a_plan, pressure=True)
    from flliper.srt.pdflip import pp_slot_fidelity as sf

    monkeypatch.setattr(sf, "unbacked_drop_allowed", lambda tr, n: True)
    if pass1:
        tree._ud_last_hold = []

    def fake_save(self, n):
        calls.append("save")
        if outcome == "saved":
            n.component_data[int(ComponentType.MAMBA)].host_value = torch.tensor([9])   # a copy that is readable now
            return True
        if outcome == "held":
            setattr(self, udl.NW_LAST, n)
            n.write_through_pending_id = n.id
        elif outcome == "foreign":
            n.write_through_pending_id = n.id
        return False
    monkeypatch.setattr(URC, "pdflip_save_anchor_before_tombstone", staticmethod(fake_save))
    return URC, tree, calls


def test_kvfree_1112_an_unsecured_anchor_is_saved_first_then_the_store_backed_leaf_is_dropped_without_a_whole_kv_claim(monkeypatch, form_a_plan):
    URC, tree, calls = _anchor_save_setup(monkeypatch, form_a_plan, "saved")
    node = _drop_leaf(anchor=True)
    assert URC._pdflip_l3_drop(tree, node, {}) is True
    assert calls == ["e1", "save", "ud_drop"], calls      # the pressure question, the save, the drop -- no write_backup anywhere


def test_kvfree_1112_pass1_holds_the_anchored_leaf_without_save_claim_or_drop(monkeypatch, form_a_plan):
    """review B2 + B3: in peel pass 1 (UD-LAST's list open) the leaf is HELD -- no blocking join (K15 can park its write only in pass 2), no over-eviction for a small request."""
    URC, tree, calls = _anchor_save_setup(monkeypatch, form_a_plan, "saved", pass1=True)
    node = _drop_leaf(anchor=True)
    assert URC._pdflip_l3_drop(tree, node, {}) is True
    assert calls == ["e1"], calls                          # the pressure question only: no save, no drop
    assert tree._ud_last_hold == [node], "parked in UD-LAST's pass-1 list: the peel pays from the backed leaves first"


def test_kvfree_1112_a_keeper_walk_that_held_such_a_leaf_runs_no_pass_2(monkeypatch, form_a_plan):
    from flliper.srt.mem_cache import lb_evict_budget as P

    monkeypatch.setattr(P, "eligible", lambda tree: True)
    P.reset_for_tests()
    URC, tree, calls = _anchor_save_setup(monkeypatch, form_a_plan, "saved", pass1=True)
    tree._p0e_lb_pass = P._Pass(5.0)
    w = P.keeper_walk_begin(tree, 5.0)
    assert URC._pdflip_l3_drop(tree, _drop_leaf(anchor=True), {}) is True
    assert w.room_held and P.stopped(tree), "pass 2 is where the save and the drop happen: the keeper beside the decode does neither"
    P.walk_end(tree, w)


def test_kvfree_1112_a_parked_own_write_keeps_the_leaf_this_pass_and_drops_nothing(monkeypatch, form_a_plan):
    URC, tree, calls = _anchor_save_setup(monkeypatch, form_a_plan, "held")
    assert URC._pdflip_l3_drop(tree, _drop_leaf(anchor=True), {}) is True
    assert calls == ["e1", "save"], calls                  # parked in the walk's no-wait list: no UD-H, no drop; the next pass sees the readable copy


def test_kvfree_1112_a_foreign_pending_write_is_not_a_held_save(monkeypatch, form_a_plan):
    """review B4: ``write_through_pending_id`` alone is not 'held' -- the leaf stands in no hold list, nothing would take it later; the old path decides."""
    URC, tree, calls = _anchor_save_setup(monkeypatch, form_a_plan, "foreign")
    assert URC._pdflip_l3_drop(tree, _drop_leaf(anchor=True), {}) is False
    assert calls == ["e1", "save"], calls


def test_kvfree_1112_a_lost_save_leaves_the_decision_to_the_old_path(monkeypatch, form_a_plan):
    URC, tree, calls = _anchor_save_setup(monkeypatch, form_a_plan, "lost")
    assert URC._pdflip_l3_drop(tree, _drop_leaf(anchor=True), {}) is False
    assert calls == ["e1", "save"], calls                  # no drop here: the caller's claim / UD runs as before (K15 named the loss once)


def test_kvfree_1112_a_copy_readable_now_needs_no_second_save(monkeypatch, form_a_plan):
    URC, tree, calls = _anchor_save_setup(monkeypatch, form_a_plan, "saved")
    node = _drop_leaf(anchor=True)
    node.component_data[int(ComponentType.MAMBA)].host_value = torch.tensor([9])
    assert URC._pdflip_l3_drop(tree, node, {}) is True
    assert calls == ["e1", "ud_drop"], calls


def test_kvfree_1112_a_stale_secured_mark_is_no_proof_the_save_runs(monkeypatch, form_a_plan):
    """review B1 (data loss): the mark ``pdflip_anchor_secured`` goes stale when the clock frees the slot without an L3 copy (dropped_without_l3, y6b) while the device
    original lives. Mark set, ``_pdflip_anchor_secured_holds`` False -> the save MUST run before the leaf may drop."""
    URC, tree, calls = _anchor_save_setup(monkeypatch, form_a_plan, "saved")
    node = _drop_leaf(anchor=True)
    node.pdflip_anchor_secured = True
    node.backuped = False
    monkeypatch.setattr(URC, "_s25_kv_in_store", staticmethod(lambda n: True))
    monkeypatch.setattr(URC, "_pdflip_anchor_secured_holds", staticmethod(lambda self, n: False))
    assert URC._pdflip_l3_drop(tree, node, {}) is True
    assert calls == ["e1", "save", "ud_drop"], calls


def test_kvfree_1112_a_proven_arena_slot_counts_as_secured(monkeypatch, form_a_plan):
    URC, tree, calls = _anchor_save_setup(monkeypatch, form_a_plan, "saved")
    node = _drop_leaf(anchor=True)
    monkeypatch.setattr(URC, "_s25_kv_in_store", staticmethod(lambda n: True))
    monkeypatch.setattr(URC, "_pdflip_anchor_secured_holds", staticmethod(lambda self, n: True))
    assert URC._pdflip_l3_drop(tree, node, {}) is True
    assert calls == ["e1", "ud_drop"], calls


def test_kvfree_1112_with_arena_room_the_anchored_leaf_is_still_demoted_not_saved_or_dropped(monkeypatch, form_a_plan):
    URC, tree, calls = _anchor_save_setup(monkeypatch, form_a_plan, "saved")
    from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache as U

    monkeypatch.setattr(U, "_pdflip_l3_drop_under_pressure", staticmethod(lambda self, n: calls.append("e1") or False))
    assert URC._pdflip_l3_drop(tree, _drop_leaf(anchor=True), {}) is False
    assert calls == ["e1"], calls                          # E1: the room is there -- the claim demotes the node (L2 hit stays), as before


def test_kvfree_1112_mutant_the_old_bare_mark_secured_function_drops_the_leaf_with_its_only_anchor(monkeypatch, form_a_plan):
    """MUTANT (V1 as first committed): ``_l3drop_anchor_secured`` that trusts the bare mark. With the stale mark the leaf is dropped WITHOUT a save -- exactly the loss the
    stale-mark test above forbids (that test is the guard; this one shows the mutant red against it)."""
    URC, tree, calls = _anchor_save_setup(monkeypatch, form_a_plan, "saved")
    monkeypatch.setattr(URC, "_l3drop_anchor_secured", staticmethod(lambda self, n: bool(getattr(n, "pdflip_anchor_secured", False))))
    node = _drop_leaf(anchor=True)
    node.pdflip_anchor_secured = True
    assert URC._pdflip_l3_drop(tree, node, {}) is True
    assert calls == ["e1", "ud_drop"], "the mutant skips the save (the data loss); the real code runs it (stale-mark test)"


# -- review 97 I1-I3 -------------------------------------------------------------------------------------------------------------
def _solo_line(t):
    t[0] += 61.0
    lines = [x for x in fe.tick() if "name=solo-e1" in x]
    assert len(lines) == 1, lines
    return dict(re.findall(r"(\w+)=(\S+)", lines[0]))


@pytest.fixture
def solo_window(monkeypatch):
    from flliper.srt import formhp_detach as fd
    from flliper.srt import formhp_solo_e1 as se1

    t = [100.0]
    monkeypatch.setattr(fe, "_clock", lambda: t[0])
    monkeypatch.setattr(fd, "_HOST_DETACHED", True)
    fe.tick()
    return se1, t


def test_i1_the_metric_is_the_windows_refused_pages_not_an_unobserved_zero(solo_window):
    se1, t = solo_window
    se1.note_arena_refusal("arena_claim", types.SimpleNamespace(hash_value=["a", "b", "c"]))
    se1.note_arena_refusal("arena_room:kv", types.SimpleNamespace(hash_value=["d", "e"]))
    f = _solo_line(t)
    assert float(f["p50"]) == float(f["p90"]) == float(f["max"]) == 5.0 and f["n"] == "1" and f["arena_refused_pages"] == "5"


def test_i2_refusals_are_counted_with_the_switch_off_and_the_switch_is_named(solo_window, monkeypatch):
    se1, t = solo_window
    monkeypatch.setenv("FLLIPER_FORMHP_SOLO_L3DROP_E1", "0")
    se1.note_arena_refusal("arena_claim", types.SimpleNamespace(hash_value=["a"]))
    f = _solo_line(t)
    assert f["e1_switch"] == "0" and f["arena_refusals"] == "1" and float(f["p90"]) == 1.0


def test_i3_impl_gap_only_when_the_demoted_pages_cover_the_refused_ones(solo_window):
    se1, t = solo_window
    se1.note_arena_refusal("arena_claim", types.SimpleNamespace(hash_value=["a", "b", "c", "d"]))
    se1.note_evict_write(types.SimpleNamespace(l3_present=True, hash_value=["x", "y"]), 5.0, 128)
    f = _solo_line(t)
    assert f["verdict"] == "OK"                          # 2 demoted pages do not cover 4 refused pages
    se1.note_arena_refusal("arena_claim", types.SimpleNamespace(hash_value=["a", "b"]))
    se1.note_route("demote", types.SimpleNamespace(hash_value=list("abcdef")))  # no copy recorded: the demote pages count
    f = _solo_line(t)
    assert f["verdict"] == "IMPL_GAP" and f["demote_pages"] == "6"


def test_i3_protected_counts_each_node_once(solo_window):
    se1, t = solo_window
    a = _Node(hash_value=["p"])
    b = _Node(hash_value=["q"])
    for n in (a, a, a, b):
        se1.note_route("protected", n)
    f = _solo_line(t)
    assert f["protected"] == "2"
