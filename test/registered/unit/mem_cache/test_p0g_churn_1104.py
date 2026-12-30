"""p0g-churn (root fix, review anchorshare-review-1104): the turn end does not CLAIM into L2 the anchors the L3 path cap would take within a minute.

230bh: a finished turn writes its whole chain to L2 (S108 TURN-END-L2, chain up to 179 nodes, up to 7 anchors on one path), the write-behind copies every anchor to L3 and
the path cap (<= 4 per path) takes the shallowest ones again -- 251 of 500 sampled mamba evictions younger than 60 s, ~0.7 GB/min of 115 MB copies. The chain is known at the
turn end: the shallowest ``len - cap`` NEW anchors are marked ``l3_thin_dropped`` and left out of the L2 arena (the node goes KV-only, the device state stays a resume point).
Never dropped: the deepest, a fork, an end anchor, a running request's anchor. CPU only.
"""
from __future__ import annotations

import inspect
import os
import re
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt.mem_cache import l3_anchor_policy as ap  # noqa: E402
from flliper.srt.mem_cache import unified_radix_cache as urc  # noqa: E402

from test_s108_d_turn_end_l2_1020 import (  # noqa: E402,F401
    CUT, PAGE, SyncCounter, _controller, _real_tree, _slots, _wait_copier, card, dev)

U = urc.UnifiedRadixCache
M = urc.ComponentType.MAMBA
B = urc.BASE_COMPONENT_TYPE


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    ap.BOOK.__init__()
    fe.reset_for_tests()
    monkeypatch.setenv(ap.MAX_PER_PATH_ENV, "4")
    monkeypatch.delenv(ap.THIN_TURNEND_ENV, raising=False)
    yield
    ap.BOOK.__init__()
    fe.reset_for_tests()


# ----------------------------------------------------------------------------- the pure rule
def _items(n, cand=None, prot=()):
    cand = set(range(n)) if cand is None else set(cand)
    return [(i in cand, i in prot) for i in range(n)]


def test_1_below_or_at_the_cap_nothing_is_doomed_and_no_cap_dooms_nothing():
    assert ap.thin_turnend_doomed(_items(4), 4) == []
    assert ap.thin_turnend_doomed(_items(3), 4) == []
    assert ap.thin_turnend_doomed(_items(9), 0) == []


def test_2_a_candidate_with_cap_unprotected_anchors_deeper_is_doomed_and_the_deepest_never():
    assert ap.thin_turnend_doomed(_items(7), 4) == [0, 1, 2]
    assert ap.thin_turnend_doomed(_items(5), 4) == [0]
    assert ap.thin_turnend_doomed(_items(3), 1) == [0, 1]       # a cap of 1 keeps only the leaf


def test_3_a_fork_or_a_protected_anchor_is_never_doomed_and_does_not_count_as_deeper():
    # protected anchors do not count toward the deeper count (conservative: a subset of the evictor's set)
    assert ap.thin_turnend_doomed(_items(6, prot=(0,)), 4) == [1]
    assert ap.thin_turnend_doomed(_items(6, prot=(0, 3)), 4) == []
    assert ap.thin_turnend_doomed([(True, True)] * 6, 4) == []
    # everything above the deepest is protected: the deepest is the leaf and never goes
    assert ap.thin_turnend_doomed([(True, True)] * 5 + [(True, False)], 4) == []


def test_3b_the_anchors_with_a_copy_count_as_deeper_but_are_never_candidates():
    assert ap.thin_turnend_doomed(_items(7, cand=(0, 1, 2)), 4) == [0, 1, 2]
    assert ap.thin_turnend_doomed(_items(7, cand=(2, 3, 4)), 4) == [2]


# ----------------------------------------------------------------------------- the chain walk
def _fake_chain(n, backed=(), forks=(), rid_at=None):
    root = types.SimpleNamespace(children={}, parent=None)
    parent, out = root, []
    for i in range(n):
        node = types.SimpleNamespace(
            id=100 + i, parent=parent, children={}, key=list(range(PAGE)), hash_value=["h%d" % i], evicted=False,
            l3_thin_dropped=False, _pdflip_end_anchor=False, pdflip_anchor_rid=("rid" if rid_at == i else None),
            component_data={B: types.SimpleNamespace(value=1, host_value=None), 1: None,
                            M: types.SimpleNamespace(value=1, host_value=(torch.arange(1) if i in backed else None))})
        parent.children[i] = node
        if i in forks:
            node.children["x"] = object()
        parent = node
        out.append(node)
    return out


def _stub():
    return types.SimpleNamespace(tree_components=(B, M))


def test_4_the_turn_end_marks_the_shallowest_new_anchors_beyond_the_cap():
    chain = _fake_chain(7)
    t = _stub()
    assert U._l3anchor_thin_chain(t, chain) == 3
    assert [n.l3_thin_dropped for n in chain] == [True, True, True, False, False, False, False]
    assert t._l3anchor_thinned == 3


def test_5_anchors_with_a_host_copy_count_as_deeper_forks_and_running_requests_stay():
    # nodes 0,1 already carry an L2 copy (an earlier turn): not candidates, but anchors of the path. Node 2 is a fork: protected, not counted as deeper. Candidates 2..6:
    # node 3 has only 3 unprotected deeper (4,5,6) -> nothing is doomed
    chain = _fake_chain(7, backed=(0, 1), forks=(2,))
    assert U._l3anchor_thin_chain(_stub(), chain) == 0
    assert not any(n.l3_thin_dropped for n in chain)
    chain = _fake_chain(8, backed=(0, 1), forks=(2,))     # one more anchor at the end: node 3 now has 4 deeper
    assert U._l3anchor_thin_chain(_stub(), chain) == 1
    assert [n.l3_thin_dropped for n in chain] == [False, False, False, True, False, False, False, False]
    chain = _fake_chain(7, rid_at=0)                      # node 0 belongs to a request still in the scheduler: protected
    assert U._l3anchor_thin_chain(_stub(), chain) == 2    # node 1: 5 unprotected deeper, node 2: 4, node 3: 3
    assert [n.l3_thin_dropped for n in chain] == [False, True, True, False, False, False, False]


def test_6_a_short_chain_the_switch_and_the_policy_off_mark_nothing(monkeypatch):
    short = _fake_chain(4)
    assert U._l3anchor_thin_chain(_stub(), short) == 0
    monkeypatch.setenv(ap.THIN_TURNEND_ENV, "0")
    chain = _fake_chain(7)
    assert U._l3anchor_thin_chain(_stub(), chain) == 0 and not any(n.l3_thin_dropped for n in chain)
    monkeypatch.delenv(ap.THIN_TURNEND_ENV)
    monkeypatch.setenv(ap.POLICY_ENV, "0")
    assert U._l3anchor_thin_chain(_stub(), chain) == 0


def test_7_a_dropped_node_that_became_a_fork_is_released():
    n = _fake_chain(1)[0]
    n.l3_thin_dropped = True
    assert U._l3anchor_thin_dropped(_stub(), n) is True
    n.children = {1: object(), 2: object()}
    assert U._l3anchor_thin_dropped(_stub(), n) is False and n.l3_thin_dropped is False


def test_8_the_demand_does_not_count_a_dropped_anchor():
    chain = _fake_chain(2)
    for n in chain:
        n.backuped = False
        n.l3_present = False
    chain[0].l3_thin_dropped = True
    t = types.SimpleNamespace(tree_components=(B, M), _pdflip_anchor_only_candidate=lambda n: False)
    assert U._s108_room_demand(t, chain) == {"kv": 2, "mamba": 1}


# ----------------------------------------------------------------------------- the real turn end -> claim
def _real_chain(c, n, mamba_room=True):
    """The real turn end -> publish_unbacked_sweep -> write_backup -> _pdflip_direct_claim on a chain of ``n`` nodes."""
    t, first = _real_tree(c, mamba_room=mamba_room)
    root = first.parent
    nodes, parent = [], root
    root.children.clear()
    for i in range(n):
        node = types.SimpleNamespace(
            id=900 + i, parent=parent, children={}, key=list(range(PAGE)), hash_value=["h90%d" % i], evicted=False,
            backuped=False, l3_present=False, write_through_pending_id=None, l3_thin_dropped=False,
            component_data={B: types.SimpleNamespace(value=dev(_slots(1, seed=20 + i)), host_value=None), 1: None,
                            M: types.SimpleNamespace(value=dev(torch.tensor([5 + i])), host_value=None)})
        parent.children[i] = node
        parent = node
        nodes.append(node)
    t._pdflip_chain_nodes = lambda key: list(nodes)
    return t, nodes


_BASE = {}


@pytest.mark.parametrize("switch", ["0", "1"])
def test_9_the_real_turn_end_claims_kv_for_every_node_and_an_anchor_only_for_the_ones_the_cap_keeps(card, monkeypatch, switch):
    monkeypatch.setattr(urc._r12, "note_backup_ok", lambda tree, node: None)
    monkeypatch.setenv(ap.THIN_TURNEND_ENV, switch)
    c = _controller(CUT[0])
    t, nodes = _real_chain(c, 7)
    urc.UnifiedRadixCache._s108_turn_end_l2(t, types.SimpleNamespace(rid="rid-thin"), radix_key=object())
    assert all(x.write_through_pending_id is not None for x in nodes)      # every node's KV goes out either way
    assert t.refusals == []
    if switch == "1":
        assert 0 < t.calls["m_alloc"] < _BASE["0"]                        # three of the seven never claimed an arena slot
        assert [x.component_data[M].host_value is None for x in nodes] == [True, True, True, False, False, False, False]
        assert not t.__dict__.get("_s108_anchor_deferred")                # nothing deferred, nothing retried
        assert [x.l3_thin_dropped for x in nodes][:3] == [True, True, True]
    else:
        _BASE["0"] = t.calls["m_alloc"]
        assert _BASE["0"] > 0 and not any(x.l3_thin_dropped for x in nodes)
        assert all(x.component_data[M].host_value is not None for x in nodes)
    _wait_copier(c)


def test_10_a_dropped_anchor_is_not_retried_by_the_anchor_only_backup(monkeypatch):
    monkeypatch.setenv("FLLIPER_PDFLIP_ANCHOR_ONLY_BACKUP", "1")
    src = inspect.getsource(U._pdflip_anchor_only_candidate)
    assert "_l3anchor_thin_dropped(self, node)" in src
    chain = _fake_chain(1)
    n = chain[0]
    n.l3_thin_dropped = True
    t = types.SimpleNamespace(root_node=object(), tree_components=(B, M), _s104_byteless_anchor_rank=lambda: False,
                              _pdflip_anchor_secured_holds=lambda node: False)
    n.backuped, n.l3_present, n.write_through_pending_id = True, False, None
    assert U._pdflip_anchor_only_candidate(t, n) is False
    n.l3_thin_dropped = False
    assert U._pdflip_anchor_only_candidate(t, n) is True       # the same node without the mark is a candidate (the mark alone decides)


# ----------------------------------------------------------------------------- every claim site books its anchor
def test_11_every_mamba_claim_site_notes_the_anchor_at_the_claim_or_names_the_caller_that_does():
    """The K15 eviction-save claim (``mp.alloc_write([hashes[-1]])`` after ``_pdflip_evict_spill_room``) was the one node-bound site that never noted: its anchor reached L3
    unbooked and was adopted at the commit without lineage. Pinned: each ``alloc_write`` of a mamba pool is followed by ``_l3anchor_note`` (or is in a function whose caller
    notes the result)."""
    src = inspect.getsource(urc)
    lines = src.splitlines()
    caller_notes = {"_pdflip_mamba_claim_h19", "_pdflip_dual_claim_retry", "_k2b_anchor_claim", "_pdflip_mamba_claim", "_s108_mamba_free_claim"}
    cur, bad = None, []
    for i, ln in enumerate(lines):
        m = re.match(r"\s+def (\w+)\(", ln)
        if m:
            cur = m.group(1)
        if re.search(r"\bmp\.alloc_write\(", ln) and cur not in caller_notes:
            if not any("_l3anchor_note(" in x for x in lines[i:i + 6]):
                bad.append((cur, i + 1, ln.strip()))
    assert not bad, bad


# ----------------------------------------------------------------------------- FEATURE-EFFECT
def test_12_the_counter_line_names_written_thinned_and_the_copies_taken_again_within_a_minute():
    from flliper.srt.mem_cache.storage.file import lru_file_evictor as lfe

    ap.churn_fe()
    fe.count("p0g-churn", "written", 10)
    fe.count("p0g-churn", "thinned", 4)
    lfe._p0d_note_evict(time.time() - 3, "h.mamba_sfx", 115 * 2 ** 20)           # an anchor copy taken again after 3 s
    lfe._p0d_note_evict(time.time() - 50_000, "g.mamba_sfx", 115 * 2 ** 20)       # an old one: not churn
    lfe._p0d_note_evict(time.time() - 3, "h.kvpage_sfx", 1 << 20)                  # not an anchor
    fe._STATE["t0"] = fe._clock() - 1e6
    line = [x for x in fe.tick() if "name=p0g-churn" in x][0]
    assert "anchors_written=10 thinned=4 released=0 immediately_evicted=1 wasted_gb_per_min=" in line and "verdict=OK" in line, line
    fe.reset_for_tests()
    ap.churn_fe()
    fe.count("p0g-churn", "written", 4)
    for _ in range(3):
        lfe._p0d_note_evict(time.time() - 1, "h.mamba_sfx", 115 * 2 ** 20)
    fe._STATE["t0"] = fe._clock() - 1e6
    line = [x for x in fe.tick() if "name=p0g-churn" in x][0]
    assert "verdict=IMPL_GAP" in line and "immediately_evicted=3" in line, line


def test_13_the_turn_end_counts_thinned_into_the_feature_effect():
    chain = _fake_chain(6)
    U._l3anchor_thin_chain(_stub(), chain)
    fe._STATE["t0"] = fe._clock() - 1e6
    line = [x for x in fe.tick() if "name=p0g-churn" in x][0]
    assert "thinned=2" in line, line


# ----------------------------------------------------------------------------- v3: end anchor, multi-rank trees, release
def test_14_an_old_never_copied_end_anchor_in_the_chain_is_never_dropped():
    """An end anchor of an earlier round still has its device state and no host copy: it is in ``cand`` and shallower than the new anchors -- the shallowest rule
    would take it first. It stays (``_pdflip_end_anchor``), the next shallowest go instead."""
    chain = _fake_chain(7)
    chain[0]._pdflip_end_anchor = True
    assert U._l3anchor_thin_chain(_stub(), chain) == 2     # node 0 protected and not counted: node 1 has 5 unprotected deeper, node 2 has 4, node 3 has 3
    assert [n.l3_thin_dropped for n in chain] == [False, True, True, False, False, False, False]


@pytest.mark.parametrize("pp,tp,role,blocked", [(2, 1, None, True), (1, 3, "host", True), (1, 3, "worker", True), (1, 3, None, False), (1, 1, None, False)])
def test_15_a_multi_rank_tree_is_never_thinned_on_a_rank_local_verdict(monkeypatch, caplog, pp, tp, role, blocked):
    """Review: the candidate filter reads ``cd.host_value`` (Form A: TP0 holds arena slots, the workers byteless shadow rows; a PP stage its own slots), so the drop list
    could differ per rank (R12 / spill-diverged class). pp_size > 1, or tp_world_size > 1 with an R12 role: no thinning, named once. TP > 1 without R12 (replicas) and
    single rank (NF Form B) thin as before."""
    import logging

    monkeypatch.setattr(urc._r12, "role", lambda: role)
    t = types.SimpleNamespace(tree_components=(B, M), pp_size=pp, tp_world_size=tp)
    chain = _fake_chain(7)
    with caplog.at_level(logging.INFO):
        got = U._l3anchor_thin_chain(t, chain)
        U._l3anchor_thin_chain(t, _fake_chain(7))
    if blocked:
        assert got == 0 and not any(n.l3_thin_dropped for n in chain)
        assert sum("THIN-TURNEND BLOCKED why=multi_rank_tree" in r.getMessage() for r in caplog.records) == 1     # once
    else:
        assert got == 3 and not any("BLOCKED" in r.getMessage() for r in caplog.records)


def test_16_a_dropped_node_that_is_no_longer_beyond_the_cap_is_released_and_claims_its_copy():
    chain = _fake_chain(7)
    t = _stub()
    assert U._l3anchor_thin_chain(t, chain) == 3                       # nodes 0,1,2 dropped
    for n in chain[4:]:                                                # the deeper anchors left the card
        n.component_data[M].value = None
    assert U._l3anchor_thin_chain(t, chain) == 0                       # 3 candidates left (0..3), cap 4: nobody beyond the cap
    assert [n.l3_thin_dropped for n in chain] == [False] * 7
    assert t._l3anchor_thin_released == 3


def test_17_the_real_turn_end_on_a_multi_rank_tree_claims_every_anchor_as_before(card, monkeypatch):
    monkeypatch.setattr(urc._r12, "note_backup_ok", lambda tree, node: None)
    monkeypatch.setattr(urc._r12, "role", lambda: "host")
    monkeypatch.setenv(ap.THIN_TURNEND_ENV, "0")
    c0 = _controller(CUT[0])
    t0, n0 = _real_chain(c0, 7)
    urc.UnifiedRadixCache._s108_turn_end_l2(t0, types.SimpleNamespace(rid="rid-base"), radix_key=object())
    base = t0.calls["m_alloc"]
    _wait_copier(c0)
    monkeypatch.delenv(ap.THIN_TURNEND_ENV)
    c = _controller(CUT[0])
    t, nodes = _real_chain(c, 7)
    t.__dict__["tp_world_size"] = 3
    urc.UnifiedRadixCache._s108_turn_end_l2(t, types.SimpleNamespace(rid="rid-tp3"), radix_key=object())
    assert base > 0 and t.calls["m_alloc"] == base                      # the switch is ON, the tree is multi-rank: nothing thinned
    assert not any(x.l3_thin_dropped for x in nodes)
    assert all(x.component_data[M].host_value is not None for x in nodes)
    _wait_copier(c)


# ----------------------------------------------------------------------------- v4: the count is over every copy state
def _new_leaf(last, nid=999):
    new = types.SimpleNamespace(id=nid, parent=last, children={}, key=list(range(PAGE)), hash_value=["hn"], evicted=False, l3_thin_dropped=False,
                                _pdflip_end_anchor=False, pdflip_anchor_rid=None,
                                component_data={B: types.SimpleNamespace(value=1, host_value=None), 1: None, M: types.SimpleNamespace(value=1, host_value=None)})
    last.children["n"] = new
    return new


def test_18_the_next_short_turn_does_not_release_the_dropped_while_the_kept_anchors_carry_their_copy():
    """Review of v3 (probe): turn N drops 0,1,2 and claims 3..6; after the claims 3..6 carry an L2 copy and fell out of the candidate count, so the next short turn (one
    new anchor) released 0,1,2 -- claimed, copied, taken by the L3 path cap within a minute. The count is over every anchor in any copy state."""
    chain = _fake_chain(7)
    t = _stub()
    assert U._l3anchor_thin_chain(t, chain) == 3
    for n in chain[3:]:
        n.component_data[M].host_value = torch.arange(1)                # the kept ones now carry their L2 copy
    chain2 = chain + [_new_leaf(chain[-1])]                             # turn N+1: a short turn, one new anchor
    assert U._l3anchor_thin_chain(t, chain2) == 0
    assert [n.l3_thin_dropped for n in chain2[:3]] == [True, True, True]
    assert t.__dict__.get("_l3anchor_thin_released", 0) == 0


def test_19_a_booked_live_l3_record_counts_as_a_deeper_anchor_a_dead_one_does_not():
    chain = _fake_chain(7)
    for n in chain[3:]:                                                 # 3..6: the card state is gone, the L3 record stays in the book
        n.component_data[M].value = None
    for i in range(3, 7):
        ap.BOOK.note("h%d" % i, 1000 * (i + 1), "h%d" % (i - 1) if i > 3 else None)
    t = _stub()
    assert U._l3anchor_thin_chain(t, chain) == 3                        # 0,1,2 have 6,5,4 deeper anchors (3..6 booked) -- candidates only 0..2
    assert [n.l3_thin_dropped for n in chain] == [True, True, True, False, False, False, False]
    for n in chain:
        n.l3_thin_dropped = False
    for i in range(3, 7):
        ap.BOOK._recs["h%d" % i].dead = True                            # dead records do not count: 0..2 have no deeper anchor at all
    assert U._l3anchor_thin_chain(_stub(), chain) == 0


def test_20_thinned_counts_only_newly_marked_nodes_and_released_is_counted_and_named(caplog):
    import logging

    chain = _fake_chain(7)
    t = _stub()
    with caplog.at_level(logging.INFO):
        assert U._l3anchor_thin_chain(t, chain) == 3
        assert U._l3anchor_thin_chain(t, chain) == 0                    # the same chain again: nothing new
        assert t._l3anchor_thinned == 3                                 # not counted twice
        chain[6].component_data[M].value = None                         # the deepest anchor leaves the card without a copy: node 2 is free, 0 and 1 stay doomed
        assert U._l3anchor_thin_chain(t, chain) == 0                    # a release without a drop, while other nodes stay dropped
        assert [n.l3_thin_dropped for n in chain[:3]] == [True, True, False]
        fe._STATE["t0"] = fe._clock() - 1e6
        line = [x for x in fe.tick() if "name=p0g-churn" in x][0]
        assert "thinned=3 released=1" in line, line                     # the nodes that stay dropped are not counted again
        for n in chain[4:6]:
            n.component_data[M].value = None
        assert U._l3anchor_thin_chain(t, chain) == 0
    assert t._l3anchor_thin_released == 3 and t._l3anchor_thinned == 3
    lines = [r.getMessage() for r in caplog.records if "THIN-TURNEND n=" in r.getMessage()]
    assert len(lines) == 3 and "dropped=3 released=0" in lines[0] and "dropped=0 released=1" in lines[1] and "dropped=0 released=2" in lines[2], lines


@pytest.mark.parametrize("tp,role,gate", [(1, None, "single_rank"), (3, "host", "blocked")])
def test_21_the_first_turn_end_writes_the_on_line_with_the_cap_and_the_gate_state_once(monkeypatch, caplog, tp, role, gate):
    import logging

    monkeypatch.setattr(urc._r12, "role", lambda: role)
    t = types.SimpleNamespace(tree_components=(B, M), pp_size=1, tp_world_size=tp)
    with caplog.at_level(logging.INFO):
        U._l3anchor_thin_chain(t, _fake_chain(2))
        U._l3anchor_thin_chain(t, _fake_chain(2))
    on = [r.getMessage() for r in caplog.records if "THIN-TURNEND ON " in r.getMessage()]
    assert len(on) == 1 and "cap=4" in on[0] and "gate=%s" % gate in on[0], on


def test_22_the_real_follow_up_turn_end_claims_one_anchor_and_keeps_the_dropped_ones_dropped(card, monkeypatch):
    monkeypatch.setattr(urc._r12, "note_backup_ok", lambda tree, node: None)
    c = _controller(CUT[0])
    t, nodes = _real_chain(c, 7)
    urc.UnifiedRadixCache._s108_turn_end_l2(t, types.SimpleNamespace(rid="rid-n"), radix_key=object())
    _wait_copier(c)
    assert [x.l3_thin_dropped for x in nodes][:3] == [True, True, True]
    first = t.calls["m_alloc"]
    assert all(x.component_data[M].host_value is not None for x in nodes[3:])      # the kept ones carry their copy now
    new = types.SimpleNamespace(
        id=950, parent=nodes[-1], children={}, key=list(range(PAGE)), hash_value=["h950"], evicted=False,
        backuped=False, l3_present=False, write_through_pending_id=None, l3_thin_dropped=False,
        component_data={B: types.SimpleNamespace(value=dev(_slots(1, seed=77)), host_value=None), 1: None,
                        M: types.SimpleNamespace(value=dev(torch.tensor([50])), host_value=None)})
    nodes[-1].children[99] = new
    chain2 = nodes + [new]
    t._pdflip_chain_nodes = lambda key: list(chain2)
    urc.UnifiedRadixCache._s108_turn_end_l2(t, types.SimpleNamespace(rid="rid-n1"), radix_key=object())
    _wait_copier(c)
    assert [x.l3_thin_dropped for x in nodes][:3] == [True, True, True]               # still dropped
    assert all(x.component_data[M].host_value is None for x in nodes[:3])               # never claimed
    assert t.calls["m_alloc"] > first and new.component_data[M].host_value is not None   # the new anchor was claimed


# ----------------------------------------------------------------------------- v5: the claim-time check (230bl live form)
def _backed_chain(n):
    """A long chain whose KV is backed and whose device anchors are all still unclaimed -- what the BG sweep finds after the arena was full while the chain grew."""
    chain = _fake_chain(n)
    for x in chain:
        x.backuped, x.l3_present, x.write_through_pending_id = True, False, None
    return chain


def _sweep_stub():
    return types.SimpleNamespace(root_node=object(), tree_components=(B, M), _s104_byteless_anchor_rank=lambda: False,
                                 _pdflip_anchor_secured_holds=lambda node: False)


def test_23_the_bg_sweep_backlog_of_a_long_chain_claims_only_the_anchors_the_cap_keeps(monkeypatch):
    """230bl: ``THIN-TURNEND chain=131 anchors=123 dropped=27`` -- 96 of the chain's anchors had been claimed by the anchor-only backup BEFORE the turn end looked at the chain
    (ANCHOR-ONLY-BACKUP n=64 -> 128 in 21 s, 72 FLUSH-SPILL victims in 5 s: the sweep claims the backlog as the spills make room), the cap then took them (62 files evicted
    within 2 s of their write). The candidate predicate of the sweep now answers for the chain it finds: only the anchors with fewer than ``cap`` deeper ones are candidates."""
    monkeypatch.setenv("FLLIPER_PDFLIP_ANCHOR_ONLY_BACKUP", "1")
    chain = _backed_chain(40)
    t = _sweep_stub()
    got = [i for i, n in enumerate(chain) if U._pdflip_anchor_only_candidate(t, n)]
    assert got == [36, 37, 38, 39]                                     # the cap (4) keeps the 4 deepest; 0..35 have >= 4 deeper anchors
    assert all(chain[i].l3_thin_dropped for i in range(36)) and not any(chain[i].l3_thin_dropped for i in range(36, 40))
    assert t._l3anchor_thin_at_claim == 36 and t._l3anchor_thinned == 36


def test_24_the_chain_growing_under_a_running_sweep_the_leaf_is_claimed_the_doomed_ones_are_not(monkeypatch):
    monkeypatch.setenv("FLLIPER_PDFLIP_ANCHOR_ONLY_BACKUP", "1")
    chain = _backed_chain(12)
    t = _sweep_stub()
    for n in chain[:8]:                                                # the first 8 were claimed while they were leaves (copy states set)
        n.component_data[M].host_value = torch.arange(1)
    got = [i for i, n in enumerate(chain) if U._pdflip_anchor_only_candidate(t, n)]
    assert got == [8, 9, 10, 11]                                       # 8..11 have 3,2,1,0 deeper -> kept: claimed; the copied ones are never candidates


def test_25_the_claim_site_leaves_a_doomed_anchor_out_even_when_no_turn_end_looked_at_the_chain(card, monkeypatch):
    """The real turn end -> sweep -> write_backup -> _pdflip_direct_claim with the turn-end chain evaluation OFF (the claim before the turn end sees the chain first):
    the claim site asks the predicate, so the doomed anchors are not claimed. RED without the claim-time check."""
    monkeypatch.setattr(urc._r12, "note_backup_ok", lambda tree, node: None)
    monkeypatch.setattr(U, "_l3anchor_thin_chain", lambda self, chain: 0)
    c = _controller(CUT[0])
    t, nodes = _real_chain(c, 7)
    urc.UnifiedRadixCache._s108_turn_end_l2(t, types.SimpleNamespace(rid="rid-claim"), radix_key=object())
    assert all(x.write_through_pending_id is not None for x in nodes)           # the KV of every node went out
    assert [x.component_data[M].host_value is None for x in nodes] == [True, True, True, False, False, False, False]
    assert [x.l3_thin_dropped for x in nodes][:3] == [True, True, True]
    _wait_copier(c)


def test_26_protected_anchors_forks_and_sparse_chains_are_not_doomed_at_the_claim():
    t = _stub()
    chain = _backed_chain(10)
    chain[2].children["x"] = object()                                  # a fork: never doomed, stops the descent of the nodes above it
    assert U._l3anchor_doomed_now(t, chain[2], 4) is False
    assert U._l3anchor_doomed_now(t, chain[1], 4) is False             # the descent ends at the fork: 1 anchor deeper only
    chain[5]._pdflip_end_anchor = True
    assert U._l3anchor_doomed_now(t, chain[5], 4) is False
    chain = _backed_chain(200)
    for n in chain:
        n.component_data[M].value = None                               # a sparse chain
    for i in (0, 20, 40, 60, 80):                                      # 4 anchors deeper than node 0, but the 4th lies 80 steps down: beyond the descent bound
        chain[i].component_data[M].value = 1
    assert U._l3anchor_doomed_now(t, chain[0], 4) is False


def test_27_the_claim_time_check_obeys_the_switch_the_policy_and_the_multi_rank_gate(monkeypatch):
    chain = _backed_chain(12)
    t = _stub()
    assert U._l3anchor_thin_dropped(t, chain[0]) is True               # 11 deeper anchors
    for n in chain:
        n.l3_thin_dropped = False
    monkeypatch.setenv(ap.THIN_TURNEND_ENV, "0")
    assert U._l3anchor_thin_dropped(t, chain[0]) is False
    monkeypatch.delenv(ap.THIN_TURNEND_ENV)
    monkeypatch.setenv(ap.POLICY_ENV, "0")
    assert U._l3anchor_thin_dropped(t, chain[0]) is False
    monkeypatch.delenv(ap.POLICY_ENV)
    monkeypatch.setattr(urc._r12, "role", lambda: "host")
    tp = types.SimpleNamespace(tree_components=(B, M), pp_size=1, tp_world_size=3)
    assert U._l3anchor_thin_dropped(tp, chain[0]) is False             # a multi-rank tree: no rank-local verdict
    assert U._l3anchor_thin_dropped(types.SimpleNamespace(tree_components=(B, M), pp_size=2, tp_world_size=1), chain[0]) is False


def test_28_a_claimed_or_non_anchor_node_is_never_marked_and_the_marked_one_is_counted_and_named(caplog):
    import logging

    chain = _backed_chain(12)
    chain[0].component_data[M].host_value = torch.arange(1)            # already claimed: nothing left to leave out
    chain[1].component_data[M].value = None                            # no device anchor at all
    t = _stub()
    with caplog.at_level(logging.INFO):
        assert U._l3anchor_thin_dropped(t, chain[0]) is False
        assert U._l3anchor_thin_dropped(t, chain[1]) is False
        assert U._l3anchor_thin_dropped(t, chain[2]) is True
    assert t._l3anchor_thin_at_claim == 1
    assert sum("L3ANCHOR THIN-CLAIM n=" in r.getMessage() for r in caplog.records) == 1
    fe._STATE["t0"] = fe._clock() - 1e6
    line = [x for x in fe.tick() if "name=p0g-churn" in x][0]
    assert "thinned=1" in line and "at_claim=1" in line, line


def test_29_the_claim_time_count_sees_every_copy_state_and_leaves_protected_anchors_uncounted():
    t = _stub()
    # deeper anchors that live only as an L2 copy (device state gone) or only as a booked live L3 record count: node 0 has 4 of them
    chain = _backed_chain(5)
    chain[1].component_data[M].value = None
    chain[1].component_data[M].host_value = torch.arange(1)             # L2 copy only
    chain[2].component_data[M].value = None
    chain[2].component_data[M].host_value = torch.arange(1)
    chain[3].component_data[M].value = None                              # booked L3 record only
    ap.BOOK.note("h3", 3000, None)
    chain[4].component_data[M].value = None
    ap.BOOK.note("h4", 4000, "h3")
    assert U._l3anchor_doomed_now(t, chain[0], 4) is True
    ap.BOOK._recs["h4"].dead = True                                       # a dead record is no anchor of the path any more
    assert U._l3anchor_doomed_now(t, chain[0], 4) is False
    # a protected anchor below is not counted: 3 unprotected deeper + 1 end anchor = not doomed
    chain = _backed_chain(5)
    chain[2]._pdflip_end_anchor = True
    assert U._l3anchor_doomed_now(t, chain[0], 4) is False
    chain = _backed_chain(6)
    chain[2]._pdflip_end_anchor = True
    assert U._l3anchor_doomed_now(t, chain[0], 4) is True                # 4 unprotected deeper (1, 3, 4, 5)


# ----------------------------------------------------------------------------- v5.1: one counting rule with the evictor (branchanchor v2)
_HAS_FORK_MARK = "fork_mark" in getattr(ap._Rec, "__slots__", ())
needs_fork_book = pytest.mark.skipif(not _HAS_FORK_MARK, reason="needs the branchanchor fork booking (fork_mark)")


def _mark(key, depth=1000):
    ap.BOOK.note(key, depth, None)
    ap.BOOK._recs[key].fork_mark = True


def test_30_without_the_fork_booking_a_booked_record_counts_as_an_unprotected_anchor_and_the_state_has_no_mark():
    ap.BOOK.note("h3", 3000, None)
    assert ap.BOOK.booked_state("h3") == (True, False) and ap.BOOK.booked_state("zz") == (False, False)
    assert ap.BOOK.booked_state_many(["h3", "zz"]) == [(True, False), (False, False)]
    ap.BOOK._recs["h3"].dead = True
    assert ap.BOOK.booked_state("h3") == (False, False)


@needs_fork_book
def test_31_a_booked_fork_takes_no_cap_slot_in_thin_either_the_one_rule_of_the_evictor_and_thin():
    """branchanchor v2: the evictor gives a fork (lineage or tree-booked) no cap slot, so thin must not count it as a deeper UNPROTECTED anchor -- otherwise thin would drop an
    anchor the evictor keeps (and the two rules would move the cap onto different anchors)."""
    chain = _fake_chain(7)
    for i in (3, 4):                                                    # 3 and 4: booked L3 records, device state gone
        chain[i].component_data[M].value = None
        ap.BOOK.note("h%d" % i, 1000 * i, None)
    assert U._l3anchor_thin_chain(_stub(), chain) == 3                  # unmarked: 0,1,2 have 6,5,4 deeper anchors
    for n in chain:
        n.l3_thin_dropped = False
    _mark("h3")
    _mark("h4")                                                         # the tree booked them as forks: they take no slot
    t = _stub()
    assert U._l3anchor_thin_chain(t, chain) == 1                        # unprotected: 0,1,2,5,6 -> node 0 has 4 deeper, node 1 has 3
    assert [n.l3_thin_dropped for n in chain] == [True, False, False, False, False, False, False]


@needs_fork_book
def test_32_the_claim_time_descent_does_not_count_a_booked_fork_below_it():
    chain = _backed_chain(6)
    t = _stub()
    assert U._l3anchor_doomed_now(t, chain[0], 4) is True               # 5 deeper anchors
    _mark("h2")
    _mark("h3")
    assert U._l3anchor_doomed_now(t, chain[0], 4) is False              # 3 unprotected deeper (1, 4, 5): the marked 2 and 3 are forks


# ----------------------------------------------------------------------------- v5.2: the evictor's protected set, one verdict per node and sweep
def _book_chain(n, cap_unused=None):
    """n device anchors h0..h(n-1) on a single-child chain, all booked with their lineage and bound to a stem (what the evictor sees)."""
    chain = _fake_chain(n)
    prev = None
    for i, nd in enumerate(chain):
        k = nd.hash_value[-1]
        ap.BOOK.note(k, 1000 * (i + 1), prev)
        ap.BOOK.bind_stem(k, k + ".mamba_s")
        prev = k
    return chain


def test_33_a_lineage_fork_of_the_book_is_protected_in_thin_too_the_review_probe():
    """Review of v5: n2 is a fork in the BOOK (a side branch left the device), the device chain has one child there. thin said doomed(n0)=True, the evictor plan=[] -- thin left
    n0 out of L2 and L3 although the cap would keep it. booked_state reports the evictor's protected set (fork of the lineage, tree mark, hard pin)."""
    chain = _book_chain(5)
    ap.BOOK.note("side", 2500, chain[2].hash_value[-1])
    ap.BOOK.bind_stem("side", "side.mamba_s")
    t = _stub()
    plan = ap.BOOK.excess_plan(lambda s: True, 4)
    assert U._l3anchor_doomed_now(t, chain[0], 4) is False and "h0.mamba_s" not in plan
    assert ap.BOOK.booked_state(chain[2].hash_value[-1]) == (True, True)
    assert ap.BOOK.booked_state_many([chain[2].hash_value[-1], chain[3].hash_value[-1], "zz"]) == [(True, True), (True, False), (False, False)]


def test_34_a_hard_pinned_anchor_is_protected_in_thin_too():
    chain = _book_chain(6)
    t = _stub()
    for nd in chain:
        nd.component_data[M].value = 1
    assert U._l3anchor_doomed_now(t, chain[0], 4) is True                  # 5 deeper unprotected anchors (the evictor: 6 slots - 4 -> n0 taken)
    assert "h0.mamba_s" in ap.BOOK.excess_plan(lambda s: True, 4)
    ap.BOOK.pin_live("rid-a", chain[2].hash_value[-1])
    ap.BOOK.pin_live("rid-b", chain[3].hash_value[-1])                     # a running request and a prefetch in flight
    assert ap.BOOK.booked_state(chain[2].hash_value[-1]) == (True, True)
    assert U._l3anchor_doomed_now(t, chain[0], 4) is False                 # 3 unprotected deeper (n1, n4, n5)
    assert "h0.mamba_s" not in ap.BOOK.excess_plan(lambda s: True, 4)
    assert U._l3anchor_doomed_now(t, chain[2], 4) is False                 # a pinned node itself is never doomed


def test_35_property_what_thin_dooms_the_evictor_takes_forks_marks_and_pins_in_every_mix():
    import random

    rng = random.Random(1104)
    for trial in range(300):
        ap.BOOK.__init__()
        n, cap = rng.randint(5, 12), rng.choice((2, 3, 4))
        chain = _book_chain(n)
        keys = [nd.hash_value[-1] for nd in chain]
        for i in range(n - 1):
            r = rng.random()
            if r < 0.15:
                ap.BOOK._recs[keys[i]].fork_mark = True                    # a tree mark
            elif r < 0.30:
                ap.BOOK.note("side%d" % i, 1000 * (i + 1) + 1, keys[i])      # a lineage fork
                ap.BOOK.bind_stem("side%d" % i, "side%d.mamba_s" % i)
            elif r < 0.42:
                ap.BOOK.pin_live("rid%d" % i, keys[i])                      # a hard pin
            elif r < 0.50:
                chain[i].children["dev"] = object()                         # a fork on the device only
        plan = set(ap.BOOK.excess_plan(lambda s: True, cap))
        t = _stub()
        for i, nd in enumerate(chain):
            if U._l3anchor_doomed_now(t, nd, cap):
                assert keys[i] + ".mamba_s" in plan, (trial, n, cap, i, sorted(plan))
    ap.BOOK.__init__()


def test_36_a_negative_verdict_stands_for_a_while_and_ends_with_a_booked_anchor_or_the_ttl(monkeypatch):
    chain = _backed_chain(4)                                            # n0 has 3 deeper anchors, cap 4: not doomed
    t = _stub()
    calls = {"n": 0}
    real = ap.BOOK.booked_state

    def counting(key):
        calls["n"] += 1
        return real(key)

    monkeypatch.setattr(ap.BOOK, "booked_state", counting)
    assert U._l3anchor_thin_dropped(t, chain[0]) is False
    first = calls["n"]
    assert first > 0
    for _ in range(5):                                                   # the sweep, the room demand and the claim ask again: no new descent
        assert U._l3anchor_thin_dropped(t, chain[0]) is False
    assert calls["n"] == first
    last = chain[-1]
    new = types.SimpleNamespace(id=777, parent=last, children={}, key=list(range(PAGE)), hash_value=["hn7"], evicted=False, l3_thin_dropped=False,
                                _pdflip_end_anchor=False, pdflip_anchor_rid=None,
                                component_data={B: types.SimpleNamespace(value=1, host_value=None), 1: None, M: types.SimpleNamespace(value=1, host_value=None)})
    last.children["n"] = new                                             # a 4th deeper anchor appears (no note): the verdict stands until the TTL ...
    assert U._l3anchor_thin_dropped(t, chain[0]) is False and calls["n"] == first
    t._l3anchor_gen = 1                                                  # ... or until an anchor is booked
    assert U._l3anchor_thin_dropped(t, chain[0]) is True and calls["n"] > first


def test_37_the_negative_verdict_ends_with_its_ttl(monkeypatch):
    import time as _time

    chain = _backed_chain(4)
    t = _stub()
    assert U._l3anchor_thin_dropped(t, chain[0]) is False
    last = chain[-1]
    new = types.SimpleNamespace(id=778, parent=last, children={}, key=list(range(PAGE)), hash_value=["hn8"], evicted=False, l3_thin_dropped=False,
                                _pdflip_end_anchor=False, pdflip_anchor_rid=None,
                                component_data={B: types.SimpleNamespace(value=1, host_value=None), 1: None, M: types.SimpleNamespace(value=1, host_value=None)})
    last.children["n"] = new
    assert U._l3anchor_thin_dropped(t, chain[0]) is False
    real = _time.monotonic
    monkeypatch.setattr(urc.time, "monotonic", lambda: real() + U.THIN_NEG_TTL_S + 1.0)
    assert U._l3anchor_thin_dropped(t, chain[0]) is True


def test_38_a_booked_node_is_not_evaluated_and_a_thin_chain_is_not_walked_again_each_pass(monkeypatch):
    chain = _book_chain(8)
    for nd in chain:
        nd.component_data[M].value = 1
    t = _stub()
    assert U._l3anchor_thin_dropped(t, chain[0]) is False                # booked already: it has (had) a copy -- nothing to leave out, no mark, no cache entry
    assert not chain[0].l3_thin_dropped and getattr(chain[0], "l3_thin_neg", None) is None
    ap.BOOK.__init__()
    sparse = _backed_chain(1000)
    for nd in sparse:
        nd.component_data[M].value = None
    for i in range(0, 1000, 32):
        sparse[i].component_data[M].value = 1
    calls = {"n": 0}
    real = ap.BOOK.booked_state
    monkeypatch.setattr(ap.BOOK, "booked_state", lambda k: (calls.__setitem__("n", calls["n"] + 1), real(k))[1])
    for nd in sparse:
        U._l3anchor_thin_dropped(t, nd)
    first = calls["n"]
    for _ in range(3):
        for nd in sparse:
            U._l3anchor_thin_dropped(t, nd)
    assert calls["n"] == first                                           # the later passes of the sweep cost nothing (review: 1.9 ms each on this chain)


def test_39_a_booked_anchor_voids_the_negative_verdicts_the_generation_moves():
    root = types.SimpleNamespace(children={}, parent=None, key=(), hash_value=None)
    node = types.SimpleNamespace(parent=root, children={}, key=tuple(range(PAGE)), hash_value=["hq1"])
    root.children[1] = node
    t = types.SimpleNamespace(root_node=root)
    assert t.__dict__.get("_l3anchor_gen", 0) == 0
    U._l3anchor_note(t, node)
    assert t._l3anchor_gen == 1
    U._l3anchor_note(t, node)
    assert t._l3anchor_gen == 2


def test_40_the_turn_end_chain_does_not_count_a_hard_pinned_or_lineage_fork_record_as_deeper():
    """The evictor's protected set in the turn-end walk (``booked_state_many``): records 3 and 4 live only in the book; one is pinned by a request, the other is a lineage fork."""
    chain = _fake_chain(7)
    for i in (3, 4):
        chain[i].component_data[M].value = None
        ap.BOOK.note("h%d" % i, 1000 * i, None)
    assert U._l3anchor_thin_chain(_stub(), chain) == 3                   # unprotected: all 7 -> nodes 0,1,2 have 6,5,4 deeper
    for n in chain:
        n.l3_thin_dropped = False
    ap.BOOK.pin_live("rid-x", "h3")                                       # a running request
    ap.BOOK.note("side", 4001, "h4")
    ap.BOOK.note("side2", 4002, "h4")                                     # h4 gets two children: a lineage fork
    t = _stub()
    assert U._l3anchor_thin_chain(t, chain) == 1                          # unprotected: 0,1,2,5,6 -> node 0 has 4 deeper, node 1 has 3
    assert [n.l3_thin_dropped for n in chain] == [True, False, False, False, False, False, False]
