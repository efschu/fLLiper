"""formhp-anchorl3-1101 (formb230p, rid c72050d4): a 207K-token agent session was re-prefilled from 0 although its anchors were in L3.

Scenario of the boot: the session's anchors (206080 / 206144 / 206208) left the host pool by turn-end spills with their L3 copy proven
(``DISPLACE why=turn_end_spill``, ``pdflip_anchor_secured``); a sibling's turn end then extended the KV path to 207616, a node no turn ever anchored;
the anchor-only read asked L3 for exactly that depth (``store_miss_unsecured``), ``best_value_len=0``, 207827 tokens recomputed.

Pinned (CPU, a real UnifiedRadixCache over stub nodes, the harness of test_anchor_only_read_e1_1014):
  * resume: the read at the KV end finds nothing -> the deepest L3-secured ancestor anchor is read and attached (resume THERE: MAMBA-HOST-RESUME /
    load_back take it from the host value), bounded, only secured anchors, never one that already carries a state, Notaus FALLBACK_READ=0;
  * the full scenario: turn end -> pressure (the anchor leaves the host pool with its copy) -> a sibling extends the path -> the next turn resumes
    from L3, no re-prefill from zero;
  * every anchor drop names its copy state (``copy=L3`` / ``writing`` / ``unknown``): the obligation (no drop without an L3 copy) holds in the
    spills' victim choice and in the H19 drop's write-first (test_anchor_drop_l3_257ii) -- it is now visible in the log;
  * the order: the last-resort victim is an intermediate anchor before any turn-end (END) anchor, whatever their depths; END_LAST=0 = the old order.
"""

import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from flliper.srt.environ import envs
from flliper.srt.managers import cache_controller as ccmod
from flliper.srt.mem_cache import l3_secured as l3s
from flliper.srt.mem_cache import unified_radix_cache as urc
from flliper.srt.mem_cache.hicache_storage import PoolName
from flliper.srt.mem_cache.radix_cache import RadixKey
from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType
from flliper.srt.pdflip import mamba_arena_displace as mad

PAGE = 64
TOKENS = list(range(5 * PAGE))


class _Lru:
    def __init__(self):
        self.nodes = []

    def in_list(self, n):
        return n in self.nodes

    def insert_mru(self, n):
        self.nodes.append(n)


class _Pool:
    def alloc_read(self, n):
        return torch.tensor([100], dtype=torch.int64)

    def is_placeholder(self, i):
        return False

    def free(self, idx):
        pass


class _Store:
    """L3: holds the anchor blobs of the given last-page hashes only."""

    def __init__(self, held):
        self.held, self.calls = set(held), []

    def batch_get_v2(self, transfers):
        t = transfers[0]
        self.calls.append(t.keys[0])
        ok = t.keys[0] in self.held
        if ok:
            t.host_indices[0] = 2
        return {PoolName.MAMBA: [ok]}


def _node(depth_pages, parent, secured=False, mamba=None):
    lo, hi = (0 if parent is None else parent._hi), depth_pages
    n = types.SimpleNamespace(
        key=RadixKey(token_ids=TOKENS[lo * PAGE:hi * PAGE]), parent=parent, children={}, _hi=hi,
        component_data={ComponentType.MAMBA: types.SimpleNamespace(value=None, host_value=mamba)},
        hash_value=[f"p{i}" for i in range(lo, hi)], pdflip_anchor_secured=secured)
    n.get_last_hash_value = lambda: n.hash_value[-1] if n.hash_value else None
    return n


def _tree(monkeypatch, store, chain):
    """root -> nodes at the given page depths ((pages, secured) ...); returns (tree, [nodes])."""
    t = object.__new__(urc.UnifiedRadixCache)
    t.page_size = PAGE
    t.is_eagle = False
    root = types.SimpleNamespace(children={}, parent=None, _hi=0)
    t.root_node = root
    parent, nodes = root, []
    for pages, secured in chain:
        n = _node(pages, None if parent is root else parent, secured=secured)
        n.parent = parent
        parent.children[n.key.child_key(PAGE)] = n
        parent = n
        nodes.append(n)
    t.components = {ComponentType.MAMBA: types.SimpleNamespace(_mamba_pool_host=_Pool())}
    t.cache_controller = types.SimpleNamespace(storage_backend=store)
    t.host_lru_lists = {ComponentType.MAMBA: _Lru()}
    monkeypatch.setattr(ccmod, "rank_holds_gdn_state", lambda cc: True)
    return t, nodes


def _req(kmd, sad=0, rid="c72050d4"):
    return types.SimpleNamespace(rid=rid, key_match_depth=kmd, state_anchor_depth=sad, full_untruncated_fill_ids=TOKENS, extra_key=None)


@pytest.fixture(autouse=True)
def _fresh_displace_counters():
    """test-leaks-1103 F5: ``_pdflip_displace_n`` is boot-wide process state (the DISPLACE line rate-limits itself on it: first 16,
    then every 64th, plus a named rid change). Alone this file is below those gates from the start; after other files it is not and
    the named-drop lines of ``test_every_drop_names_its_copy_state_...`` never appear. Zero the counters: every test sees the same
    starting point regardless of what ran before."""
    urc.UnifiedRadixCache._pdflip_displace_n = 0
    if "_anchor_copy_err_logged" in vars(urc.UnifiedRadixCache):
        del urc.UnifiedRadixCache._anchor_copy_err_logged
    yield


# ------------------------------------------------------------------------------------------------------------------------ resume
def test_the_read_at_the_kv_end_finds_nothing_so_the_deepest_secured_ancestor_resumes(monkeypatch, caplog):
    """KV to 4 pages, anchors secured at 1 and 2 pages (L3 holds both), none at 3 / 4: the resume is at 2 pages, not from zero."""
    store = _Store({"p1", "p0"})                      # last-page hashes of the nodes at 1 and 2 pages? node(2) ends at p1, node(1) ends at p0
    t, (n1, n2, n3, n4) = _tree(monkeypatch, store, [(1, True), (2, True), (3, False), (4, False)])
    with caplog.at_level(logging.INFO), envs.FLLIPER_PDFLIP_ANCHOR_ONLY_READ.override(True):
        got = t.pdflip_anchor_only_read(_req(4 * PAGE))
    assert got == 2 * PAGE and store.calls[0] == "p3" and store.calls[1] == "p1", (got, store.calls)      # the exact depth first, then the deepest secured
    assert int(n2.component_data[ComponentType.MAMBA].host_value[0]) == 2          # attached: the next match accepts it (MAMBA-HOST-RESUME)
    assert n1.component_data[ComponentType.MAMBA].host_value is None and n4.component_data[ComponentType.MAMBA].host_value is None
    assert any("ANCHOR-RESUME-L3" in r.getMessage() and "resume_depth=128" in r.getMessage() for r in caplog.records)


def test_only_secured_stateless_ancestors_are_tried_bounded_and_the_switch_is_off(monkeypatch):
    store = _Store({"p0"})
    t, nodes = _tree(monkeypatch, store, [(1, True), (2, False), (3, False), (4, False)])      # only the node at 1 page is L3-secured
    with envs.FLLIPER_PDFLIP_ANCHOR_ONLY_READ.override(True):
        assert t.pdflip_anchor_only_read(_req(4 * PAGE)) == PAGE
    assert store.calls == ["p3", "p0"], "unmarked ancestors are never read"
    # the switch
    store2 = _Store({"p0"})
    t2, _ = _tree(monkeypatch, store2, [(1, True), (2, True), (3, False), (4, False)])
    with envs.FLLIPER_PDFLIP_ANCHOR_ONLY_READ.override(True), envs.FLLIPER_PDFLIP_ANCHOR_FALLBACK_READ.override(False):
        assert t2.pdflip_anchor_only_read(_req(4 * PAGE)) == 0
    assert store2.calls == ["p3"], "FALLBACK_READ=0: the exact read only, as before"
    # a node that already carries a state is no candidate; the resumable depth bounds from below
    store3 = _Store({"p0", "p1"})
    t3, ns = _tree(monkeypatch, store3, [(1, True), (2, True), (3, False), (4, False)])
    ns[1].component_data[ComponentType.MAMBA].host_value = torch.tensor([9], dtype=torch.int64)
    with envs.FLLIPER_PDFLIP_ANCHOR_ONLY_READ.override(True):
        assert t3.pdflip_anchor_only_read(_req(4 * PAGE, sad=0)) == PAGE            # the stateful node at 2 is skipped, 1 is read
    store4 = _Store({"p0"})
    t4, _ = _tree(monkeypatch, store4, [(1, True), (2, False), (3, False), (4, False)])
    with envs.FLLIPER_PDFLIP_ANCHOR_ONLY_READ.override(True):
        assert t4.pdflip_anchor_only_read(_req(4 * PAGE, sad=PAGE)) == 0            # nothing below the resumable depth is worth a read


def test_the_fallback_tries_at_most_the_bounded_number_of_ancestors(monkeypatch):
    store = _Store(set())                              # L3 holds none
    t, _ = _tree(monkeypatch, store, [(1, True), (2, True), (3, True), (4, True), (5, False)])
    with envs.FLLIPER_PDFLIP_ANCHOR_ONLY_READ.override(True):
        assert t.pdflip_anchor_only_read(_req(5 * PAGE)) == 0
    assert len(store.calls) == 1 + urc.UnifiedRadixCache.ANCHOR_FALLBACK_MAX


def test_scenario_turn_end_pressure_displacement_next_turn_resumes_from_l3(monkeypatch, caplog):
    """The boot's story on the real tree object. (1) the session's turn ends: its anchors sit on the nodes at 3 and 4 pages. (2) pressure: the host
    pool needs slots, the anchors are released WITH their L3 copy (the node keeps the secured mark, loses the host value). (3) a sibling's turn end
    extends the KV path by a node nobody anchored. (4) the next turn of the session: the read at the new end finds nothing -> the L3-secured
    anchor below is read back: resume there, 1 page recomputed instead of 5."""
    store = _Store({"p3", "p2"})                      # L3 holds the anchors released in step (2): the nodes ending at p2 (3 pages), p3 (4 pages)
    t, (n1, n2, n3, n4, n5) = _tree(monkeypatch, store, [(1, False), (2, False), (3, False), (4, False), (5, False)])
    for n, held in ((n3, True), (n4, True)):          # (1)
        n.component_data[ComponentType.MAMBA].host_value = torch.tensor([7], dtype=torch.int64)
    # (2): the displacement drops the host value and marks the copy (what _s25_mark_released_anchor_secured does after anchor_held)
    for n in (n3, n4):
        n.component_data[ComponentType.MAMBA].host_value = None
        n.pdflip_anchor_secured = True
    # (3): n5 exists since the sibling finished -- no anchor there, none in L3 (the KV end of the next turn's walk is 5 pages)
    with caplog.at_level(logging.INFO), envs.FLLIPER_PDFLIP_ANCHOR_ONLY_READ.override(True):
        resumed = t.pdflip_anchor_only_read(_req(5 * PAGE, sad=0))
    assert resumed == 4 * PAGE, resumed               # the deepest L3-secured anchor (4 pages), not 0 and not 5 pages
    assert n4.component_data[ComponentType.MAMBA].host_value is not None                # the host value the next match accepts and load_back moves
    assert any("ANCHOR-RESUME-L3" in r.getMessage() and "tail=64" in r.getMessage() for r in caplog.records)


# ------------------------------------------------------------------------------------------------------------------------ obligation
def _release_harness(monkeypatch, secured: str):
    """``_pdflip_release_anchor`` over a stub tree: a victim whose slots the L3 record reports as ``secured`` ('all' / 'none')."""
    t = object.__new__(urc.UnifiedRadixCache)
    detached = []
    t.components = {ComponentType.MAMBA: object()}
    t._evict_component_and_detach_lru = lambda node, c, target=None, tracker=None: detached.append(node)
    t._update_evictable_leaf_sets = lambda node: None
    mp = types.SimpleNamespace(arena=object(), _backend=object(), drop_unreferenced=lambda slots: len(slots))
    monkeypatch.setattr(l3s, "secured", lambda arena, slots, backend=None, evicting_ok=False: np.array([secured == "all"] * len(slots)))
    base = urc.BASE_COMPONENT_TYPE
    node = types.SimpleNamespace(id=7, evicted=False, children={}, component_data={base: types.SimpleNamespace(host_value=None)},
                                 _pdflip_end_anchor=True)
    victim = mad.OwnedAnchor(node=node, depth=128, rid="r1", slots=(3, 4))
    st = types.SimpleNamespace(displaced_share=0, displaced_full=0, dropped=0)
    return t, victim, mp, st, detached


def test_every_drop_names_its_copy_state_l3_or_writing_or_unknown(monkeypatch, caplog):
    """The L3 obligation (as #1427 ARENA-DROP / #257 for KV) holds already -- the spills choose L3-secured victims, the H19 drop writes before it frees
    (test_anchor_drop_l3_257ii); what was missing is that the log says so: the DISPLACE line carries ``copy=`` and ``end_anchor=``."""
    seen = {}
    for secured, want, why in (("all", "copy=L3", "turn_end_spill"), ("none", "copy=writing", "full")):   # (a spill without a copy is refused: below)
        t, v, mp, st, detached = _release_harness(monkeypatch, secured)
        with caplog.at_level(logging.INFO):
            caplog.clear()
            assert t._pdflip_release_anchor(v, mp, st, why=why, for_rid="turn_end") == 2
        seen[secured] = [r.getMessage() for r in caplog.records if "MAMBA-ARENA DISPLACE" in r.getMessage()]
        assert detached == [v.node] and want in seen[secured][0] and "end_anchor=1" in seen[secured][0], seen
    t, v, mp, st, detached = _release_harness(monkeypatch, "all")
    mp.arena = None                                                                                 # no record on this form
    with caplog.at_level(logging.INFO):
        caplog.clear()
        assert t._pdflip_release_anchor(v, mp, st, why="full", for_rid="r1") == 2
    assert any("copy=unknown" in r.getMessage() for r in caplog.records)


# ------------------------------------------------------------------------------------------------------------------------ order
def _oa(node_id, depth, end, rid=""):
    node = types.SimpleNamespace(id=node_id, _pdflip_end_anchor=end)
    return mad.OwnedAnchor(node=node, depth=depth, rid=rid, slots=(node_id,))


def test_intermediate_anchors_leave_the_host_pool_before_any_turn_end_anchor():
    """formb230p: 264 turn-end spills picked by depth alone ('the shallowest settled anchor, END too'): a shallow turn-end anchor (the next turn's
    resume point of its session) went before deeper intermediates."""
    cands = [_oa(1, 100, end=True), _oa(2, 5000, end=False), _oa(3, 9000, end=False), _oa(4, 50, end=True)]
    assert mad.pick_last_resort_victim(cands, chain_ids=set()).node.id == 2          # the shallowest INTERMEDIATE, though two END anchors are shallower
    only_end = [_oa(1, 300, end=True), _oa(4, 50, end=True)]
    assert mad.pick_last_resort_victim(only_end, chain_ids=set()).node.id == 4        # END anchors only when nothing else is left: shallowest first
    assert mad.pick_last_resort_victim([], chain_ids=set()) is None
    # ties inside a class: the node id (the ranks' trees are replicas)
    assert mad.pick_last_resort_victim([_oa(9, 10, end=False), _oa(8, 10, end=False)], chain_ids=set()).node.id == 8
    # the Notaus: the old order, depth only
    with envs.FLLIPER_PDFLIP_ANCHOR_END_LAST.override(False):
        assert mad.pick_last_resort_victim(cands, chain_ids=set()).node.id == 4
    # the park chain is still protected and a pinned anchor (slots None) is no victim
    pinned = mad.OwnedAnchor(node=types.SimpleNamespace(id=5, _pdflip_end_anchor=False), depth=1, rid="", slots=None)
    assert mad.pick_last_resort_victim([pinned], chain_ids=set()) is None
    assert mad.pick_last_resort_victim(cands, chain_ids={id(cands[1].node)}).node.id == 3


def test_the_switches_are_registered_and_default_on():
    for name in ("FLLIPER_PDFLIP_ANCHOR_FALLBACK_READ", "FLLIPER_PDFLIP_ANCHOR_END_LAST"):
        assert bool(getattr(envs, name).get()) is True, name


# ------------------------------------------------------------------------------------------------------------------------ (a) prime
def _prime_tree(monkeypatch, secured_ids):
    """A tree of anchors (depth, end?) whose slots are secured for the node ids in ``secured_ids``; returns (tree, queued slots list)."""
    t = object.__new__(urc.UnifiedRadixCache)
    root = types.SimpleNamespace(children={}, parent=None)
    t.root_node = root
    spec = [(1, 64, False), (2, 128, True), (3, 192, False), (4, 256, False), (5, 320, True), (6, 384, False), (7, 448, False)]
    parent, nodes = root, {}
    for nid, depth, end in spec:
        n = types.SimpleNamespace(id=nid, key=list(range(64)), children={}, parent=parent, pdflip_anchor_rid=None, _pdflip_end_anchor=end)
        parent.children[nid] = n
        nodes[nid] = n
        parent = n
    t._pdflip_anchor_of = lambda n, mp, allow_end=False: (True, (n.id * 10,))
    mp = types.SimpleNamespace(arena=object(), _backend=object())
    t._pdflip_mamba_pool = lambda: mp
    queued = []
    monkeypatch.setattr(l3s, "secured", lambda arena, slots, backend=None, evicting_ok=False: np.array([(int(s) // 10) in secured_ids for s in slots]))
    monkeypatch.setattr(l3s, "request", lambda arena, slots: (queued.extend(int(s) for s in slots), len(list(slots)))[1])
    return t, queued


def test_a_deferred_turn_end_anchor_primes_the_next_pending_anchors_intermediates_first(monkeypatch, caplog):
    """(a): the turn end deferred an anchor because no victim was L3-secured; the write-behind is asked, NOW, to secure the next pending anchors in
    displacement order -- intermediates before turn-end anchors, shallowest first, at most ANCHOR_PRIME_MAX -- so the retry finds one."""
    t, queued = _prime_tree(monkeypatch, secured_ids={1})                 # node 1 is secured already; 2..7 are pending (nodes 2 and 5 are END anchors)
    with caplog.at_level(logging.INFO):
        assert t._s108_prime_anchor_victims() == 4
    assert queued == [30, 40, 60, 70]                                       # the intermediates 3, 4, 6, 7 (END anchors 2 and 5 after all of them)
    assert any("ANCHOR-PRIME" in r.getMessage() and "pending tree anchors" in r.getMessage() for r in caplog.records)
    t2, q2 = _prime_tree(monkeypatch, secured_ids={1, 3, 4, 6, 7})          # only the END anchors are pending: they are queued last-resort, shallowest first
    assert t2._s108_prime_anchor_victims() == 2 and q2 == [20, 50]
    t3, q3 = _prime_tree(monkeypatch, secured_ids={1, 2, 3, 4, 5, 6, 7})    # nothing pending: nothing asked
    assert t3._s108_prime_anchor_victims() == 0 and q3 == []
    t4, q4 = _prime_tree(monkeypatch, secured_ids=set())
    with envs.FLLIPER_PDFLIP_ANCHOR_PRIME.override(False):
        assert t4._s108_prime_anchor_victims() == 0 and q4 == []             # the Notaus


def test_the_prime_never_raises_into_the_turn_end(monkeypatch):
    t, _ = _prime_tree(monkeypatch, secured_ids=set())
    t._pdflip_mamba_pool = lambda: (_ for _ in ()).throw(RuntimeError("no pool"))
    assert t._s108_prime_anchor_victims() == 0


# ------------------------------------------------------------------------------------------------------------------------ (a) turn-end anchors first
def _pump_tree(monkeypatch, secured_by_slot):
    t = object.__new__(urc.UnifiedRadixCache)
    mp = types.SimpleNamespace(arena=object(), _backend=object())
    t._pdflip_mamba_pool = lambda: mp
    asked = []
    monkeypatch.setattr(l3s, "secured", lambda arena, slots, backend=None, evicting_ok=False: np.array([bool(secured_by_slot.get(int(s))) for s in slots]))
    monkeypatch.setattr(l3s, "request", lambda arena, slots: (asked.append([int(x) for x in slots]), len(list(slots)))[1])
    return t, mp, asked


def test_a_new_turn_end_anchor_is_requested_first_at_every_turn_end_until_its_copy_is_recorded(monkeypatch, caplog):
    sec = {}
    t, mp, asked = _pump_tree(monkeypatch, sec)
    node = types.SimpleNamespace(id=42)
    t._anchor_l3_track(mp, torch.tensor([5, 6]), node)
    with caplog.at_level(logging.INFO):
        assert t._anchor_l3_pump() == 2 and asked == [[5, 6]]                       # not COMPLETE/secured yet: asked again, never dropped
        assert t._anchor_l3_pump() == 2 and asked[-1] == [5, 6]
        sec[5] = True                                                                 # slot 5 secured by the write-behind
        assert t._anchor_l3_pump() == 1 and asked[-1] == [6]
        sec[6] = True
        assert t._anchor_l3_pump() == 0
    assert not t._anchor_l3_pending                                                   # both secured: tracking ends
    assert any("ANCHOR-L3" in r.getMessage() and "secured=1" in r.getMessage() for r in caplog.records)
    assert t._anchor_l3_pump() == 0                                                   # nothing tracked: nothing asked


def test_an_anchor_not_secured_after_120s_is_asked_slowly_not_abandoned_and_given_up_only_after_half_an_hour(monkeypatch, caplog):
    t, mp, asked = _pump_tree(monkeypatch, {})
    C = urc.UnifiedRadixCache
    t._anchor_l3_track(mp, torch.tensor([9]), types.SimpleNamespace(id=1))
    t0 = t._anchor_l3_pending[9][1]
    t._anchor_l3_pending[9] = (1, t0 - C.ANCHOR_L3_TRACK_S - 1, 0.0)
    assert t._anchor_l3_pump() == 1 and asked[-1] == [9]                    # past 120 s: still asked (backoff, not abandoned)
    assert t._anchor_l3_pump() == 0                                         # ... but not at every turn end
    assert 9 in t._anchor_l3_pending
    t._anchor_l3_pending[9] = (1, t0 - C.ANCHOR_L3_GIVEUP_S - 1, 0.0)
    with caplog.at_level(logging.INFO):
        assert t._anchor_l3_pump() == 0
    assert not t._anchor_l3_pending and any("gave_up=1" in r.getMessage() for r in caplog.records)


def test_the_turn_end_anchor_tracking_has_a_notaus_and_never_raises(monkeypatch):
    t, mp, asked = _pump_tree(monkeypatch, {})
    with envs.FLLIPER_PDFLIP_ANCHOR_TURNEND_L3.override(False):
        t._anchor_l3_track(mp, torch.tensor([5]), types.SimpleNamespace(id=1))
    assert not t.__dict__.get("_anchor_l3_pending")
    t._pdflip_mamba_pool = lambda: (_ for _ in ()).throw(RuntimeError("x"))
    t._anchor_l3_pending = {5: (1, 0.0, 0.0)}
    assert t._anchor_l3_pump() == 0


def test_the_turn_end_claims_track_their_slots_in_the_source():
    import inspect

    src = inspect.getsource(urc.UnifiedRadixCache._pdflip_direct_claim)
    assert src.count("_anchor_l3_track(") == 2
    assert "_anchor_l3_pump(self)" in inspect.getsource(urc.UnifiedRadixCache)


# ------------------------------------------------------------------------------------------------------------------------ (b) hard drop refusal
def test_a_spill_drop_without_an_l3_copy_is_refused_and_changes_nothing(monkeypatch, caplog):
    for why in ("turn_end_spill", "flush_spill", "park_first"):
        t, v, mp, st, detached = _release_harness(monkeypatch, "none")
        with caplog.at_level(logging.WARNING):
            caplog.clear()
            assert t._pdflip_release_anchor(v, mp, st, why=why, for_rid="x") == 0
        assert detached == [] and st.dropped == 0                                   # state untouched, slot stays
        assert any("DROP-REFUSED" in r.getMessage() and "copy=writing" in r.getMessage() and "end_anchor=1" in r.getMessage() for r in caplog.records)


def test_the_h19_write_first_paths_the_unknown_form_and_a_copied_anchor_still_drop(monkeypatch):
    for why in ("share", "full"):                                                    # drop_unreferenced writes first
        t, v, mp, st, detached = _release_harness(monkeypatch, "none")
        assert t._pdflip_release_anchor(v, mp, st, why=why, for_rid="x") == 2 and detached == [v.node]
    t, v, mp, st, detached = _release_harness(monkeypatch, "all")
    assert t._pdflip_release_anchor(v, mp, st, why="turn_end_spill", for_rid="x") == 2
    t, v, mp, st, detached = _release_harness(monkeypatch, "none")
    mp.arena = None                                                                  # no record on this form: not judged
    assert t._pdflip_release_anchor(v, mp, st, why="turn_end_spill", for_rid="x") == 2
    t, v, mp, st, detached = _release_harness(monkeypatch, "none")
    with envs.FLLIPER_PDFLIP_ANCHOR_DROP_NEEDS_L3.override(False):                   # Notaus
        assert t._pdflip_release_anchor(v, mp, st, why="turn_end_spill", for_rid="x") == 2


def test_the_new_switches_default_on():
    for name in ("FLLIPER_PDFLIP_ANCHOR_PRIME", "FLLIPER_PDFLIP_ANCHOR_TURNEND_L3", "FLLIPER_PDFLIP_ANCHOR_DROP_NEEDS_L3", "FLLIPER_PDFLIP_DEVLEAF_HOSTLOCK",
                 "FLLIPER_PDFLIP_HOST_INSERT_DETACHED_GUARD"):
        assert bool(getattr(envs, name).get()) is True, name


def test_a_raising_record_refuses_a_spill_drop_but_a_form_without_a_record_is_not_judged(monkeypatch, caplog):
    t, v, mp, st, detached = _release_harness(monkeypatch, "all")
    monkeypatch.setattr(l3s, "secured", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("record")))
    with caplog.at_level(logging.WARNING):
        assert t._pdflip_release_anchor(v, mp, st, why="turn_end_spill", for_rid="x") == 0
    assert detached == [] and any("DROP-REFUSED" in r.getMessage() and "copy=error" in r.getMessage() for r in caplog.records)
    t, v, mp, st, detached = _release_harness(monkeypatch, "all")
    monkeypatch.setattr(l3s, "secured", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("record")))
    assert t._pdflip_release_anchor(v, mp, st, why="full", for_rid="x") == 2      # H19 write-first path: unchanged
    t, v, mp, st, detached = _release_harness(monkeypatch, "none")
    mp.arena = None
    assert t._pdflip_release_anchor(v, mp, st, why="turn_end_spill", for_rid="x") == 2   # no arena = no L3 record on this form: justified


def test_a_raising_record_is_reported_once_as_an_error_with_the_exception_text(monkeypatch, caplog):
    urc.UnifiedRadixCache.__dict__  # noqa: B018
    monkeypatch.setattr(urc.UnifiedRadixCache, "_anchor_copy_err_logged", False, raising=False)
    monkeypatch.setattr(l3s, "secured", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("record file gone")))
    t, v, mp, st, detached = _release_harness(monkeypatch, "all")
    monkeypatch.setattr(l3s, "secured", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("record file gone")))
    with caplog.at_level(logging.ERROR):
        for _ in range(3):
            t._pdflip_release_anchor(v, mp, st, why="turn_end_spill", for_rid="x")
    errs = [r for r in caplog.records if r.levelno == logging.ERROR and "RAISED" in r.getMessage()]
    assert len(errs) == 1 and "record file gone" in errs[0].getMessage() and "RuntimeError" in errs[0].getMessage()


# ------------------------------------------------------------------------------------------------------------------------ anchor read retry
def test_the_anchor_read_is_re_armed_by_an_anchor_release_bounded_and_with_a_notaus(caplog):
    """NF 230t 23:52 (81c6a95d / 2f8ddd1e, ~374k tokens re-prefilled): the once-per-depth memo blocked the second read after a turn-end spill took the anchor
    the request had just re-read."""
    t = object.__new__(urc.UnifiedRadixCache)
    req = types.SimpleNamespace(rid="81c6a95d")
    due = lambda d=372224: t._anchor_read_due(req, "_pdflip_aor_tried", d)          # noqa: E731
    assert due() is True and due() is False and due() is False                       # no release in between: once, as before
    assert due(100) is True                                                          # another depth is its own memo
    with caplog.at_level(logging.INFO):
        t.__dict__["_anchor_release_gen"] = 1                                        # an anchor left the host pool
        assert due() is True and due() is False
    assert any("ANCHOR-RETRY" in r.getMessage() and "81c6a95d" in r.getMessage() for r in caplog.records)
    for g in range(2, 12):                                                           # bounded: 1 + 3 retries
        t.__dict__["_anchor_release_gen"] = g
        due()
    t.__dict__["_anchor_release_gen"] = 99
    assert due() is False and req._pdflip_aor_tried[372224][1] == urc.UnifiedRadixCache.ANCHOR_READ_RETRY_MAX
    req2 = types.SimpleNamespace(rid="x")
    with envs.FLLIPER_PDFLIP_ANCHOR_RETRY.override(False):                           # Notaus: the old memo
        assert t._anchor_read_due(req2, "_pdflip_aor_tried", 5) is True
        t.__dict__["_anchor_release_gen"] = 200
        assert t._anchor_read_due(req2, "_pdflip_aor_tried", 5) is False
    req3 = types.SimpleNamespace(rid="old", _pdflip_aor_tried=372224)                # the int memo of the pre-retry form still counts as tried
    t.__dict__["_anchor_release_gen"] = 300
    assert t._anchor_read_due(req3, "_pdflip_aor_tried", 372224) is False            # ... taken as tried at the current generation
    t.__dict__["_anchor_release_gen"] = 301
    assert t._anchor_read_due(req3, "_pdflip_aor_tried", 372224) is True             # a release since: re-armed


def test_a_displacement_bumps_the_release_generation_and_the_next_read_finds_the_anchor_again(monkeypatch):
    t, v, mp, st, detached = _release_harness(monkeypatch, "all")
    req = types.SimpleNamespace(rid="r")
    assert t._anchor_read_due(req, "_pdflip_aor_tried", 7) is True and t._anchor_read_due(req, "_pdflip_aor_tried", 7) is False
    assert t._pdflip_release_anchor(v, mp, st, why="turn_end_spill", for_rid="other") == 2     # another request's turn end takes the slot
    assert t.__dict__["_anchor_release_gen"] == 1
    assert t._anchor_read_due(req, "_pdflip_aor_tried", 7) is True
