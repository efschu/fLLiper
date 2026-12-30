"""formhp-outofrun-1108 B-3 / B-1 (review): the RUN-end flush does no whole-tree walk on the scheduler
thread, and every deferred anchor gets its L2 backup.

B-3: 33e4f531b deferred the in-RUN turn end's anchor spill / prime to the RUN-end flush -- which runs on the scheduler thread while the card stands.
There each deferred anchor's spill walked the WHOLE tree twice (``_pdflip_flush_spill_room`` -> ``tree_anchors``, ``_pdflip_last_resort_victim``
-> ``tree_anchors``) and the prime a third time. Fixed: one census per turn end on the copier thread (posted as an event), the scheduler thread picks
victims from it (O(anchors)), victim releases capped per window. B-1: the retry took only the newest 64 at a turn end outside a RUN; now
``s108_anchor_serve`` serves every deferred anchor oldest first at the RUN-end flush, the turn end outside a RUN and the idle tick.

Here the REAL ``_leave_close`` -> ``run_end_flush`` -> ``ReleaseList.flush_all`` -> ``_s108_turn_end_l2`` -> ``s108_anchor_serve`` ->
``_pdflip_mamba_claim`` -> ``_s108_mamba_free_claim`` -> ``_s108_anchor_spill`` -> ``_pdflip_flush_spill_room`` -> ``_pdflip_last_resort_victim``
-> ``_pdflip_release_anchor`` run on a CPU tree of 20000 nodes; only the pool, the L3 record, R12's transport, the controller write and the
sweep's tree part are stubs. Every node a whole-tree walk visits calls ``children.values()`` once: that call is counted per thread.
CPU only.
"""

from __future__ import annotations

import collections
import inspect
import logging
import os
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.mem_cache import l3_secured as L3S  # noqa: E402
from flliper.srt.mem_cache import unified_radix_cache as urc  # noqa: E402
from flliper.srt.pdflip import anchor_census as ac  # noqa: E402
from flliper.srt.pdflip import d_turn_end_l2 as te  # noqa: E402
from flliper.srt.pdflip import mamba_arena_displace as mad  # noqa: E402
from flliper.srt.speculative import formhp_decodeown as do  # noqa: E402
from flliper.srt.speculative import formhp_round_run_sched as rs  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

U = urc.UnifiedRadixCache
M = urc.ComponentType.MAMBA
B = urc.BASE_COMPONENT_TYPE
L3_ASYNC_REAL = True   # this module sets the L3 record itself

#: thread id -> children.values() calls == nodes a whole-tree walk visited on that thread
VIS: "collections.Counter[int]" = collections.Counter()


class CDict(dict):
    def values(self):
        VIS[threading.get_ident()] += 1
        return super().values()


class Key(list):
    """A node key with the radix tree's child key (``key.child_key(page_size)``: the dict key the node is hung under)."""

    def child_key(self, page_size):
        return self.ck


class _Arena:
    slot_bytes = 58834944

    def __init__(self, refs):
        self.refs = refs

    def slot_refs(self, slots):
        return [self.refs.get(int(s), 0) for s in slots]


class _Pool:
    """Full mamba arena (no FREE slot, stage (i) frees nothing); ``drop_unreferenced`` frees a slot only our reference held."""

    def __init__(self, refs):
        self.arena = _Arena(refs)
        self._backend = types.SimpleNamespace(arena_secure_to_disk=lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("a turn end never writes to L3")))
        self.free, self.dropped, self.claimed = 0, [], []
        self.l3_index = set()

    def claim_needs_room(self, hashes):
        return len(hashes) > self.free

    def make_secured_room(self, need):
        return 0

    def alloc_write(self, hashes):
        assert len(hashes) <= self.free
        self.free -= len(hashes)
        self.claimed.append(list(hashes))
        return torch.arange(len(hashes))

    def drop_unreferenced(self, slots):
        n = 0
        for s in slots:
            if self.arena.refs.get(int(s), 0) <= 1:
                self.arena.refs[int(s)] = 0
                self.dropped.append(int(s))
                n += 1
        self.free += n
        return n

    def is_arena_id(self, i):
        return True

    def settled_anchor_slots(self, hv):
        return [int(x) for x in hv.tolist()]

    def anchor_held(self, last_hash):
        return last_hash in self.l3_index


def _node(nid, parent, tokens, slot=None, device_anchor=False, backuped=True):
    cds = [None] * (max(int(M), int(B)) + 1)
    cds[int(B)] = types.SimpleNamespace(value=torch.arange(4), host_value=torch.arange(4) if backuped else None)
    cds[int(M)] = types.SimpleNamespace(value=torch.arange(1) if (device_anchor or slot is not None) else None,
                                        host_value=None if slot is None else torch.tensor([slot]), host_lock_ref=0)
    key = Key([0] * tokens)
    key.ck = nid
    n = types.SimpleNamespace(id=nid, parent=parent, key=key, children=CDict(), component_data=cds, pdflip_anchor_rid=None,
                              _pdflip_end_anchor=False, write_through_pending_id=None, evicted=False, backuped=backuped, l3_present=False,
                              hash_value=["h%d" % nid], pdflip_anchor_secured=False, pdflip_lane=0)
    parent.children[nid] = n
    return n


class _Grab(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.msgs = []

    def emit(self, record):
        self.msgs.append(record.getMessage())


@pytest.fixture(autouse=True)
def te_raised():
    """Warnings of the radix module (the turn end swallows its own exception into ``S108 TURN-END-L2 raised``): read directly at its logger."""
    h = _Grab()
    urc.logger.addHandler(h)
    yield h.msgs
    urc.logger.removeHandler(h)


def _raised(msgs):
    return [m for m in msgs if "TURN-END-L2 raised" in m or "ANCHOR-SERVE" in m and "raised" in m]


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv(ac.ENV, raising=False)
    monkeypatch.delenv(ac.CAP_ENV, raising=False)
    monkeypatch.delenv(do.TURNEND_OUTOFRUN_ENV, raising=False)
    monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", "D")            # the S108 turn end is group D's (d_turn_end_l2.turn_end_on)
    monkeypatch.delenv("FLLIPER_PDFLIP_DUAL_LAYOUT", raising=False)
    monkeypatch.setattr(urc._r12, "role", lambda: "host")
    monkeypatch.setattr(urc._r12, "record_state", lambda tree, node, why="": None)
    monkeypatch.setattr(urc._r12, "worker_nodelete_keys", lambda tree: set())
    monkeypatch.setattr(urc._r12, "node_key", lambda n: n.id)
    monkeypatch.setattr(urc._r12, "kept_note", lambda key, n=1: None)
    monkeypatch.setattr(urc.envs.FLLIPER_PDFLIP_MAMBA_SPILL_LAST_RESORT, "get", lambda: True)
    monkeypatch.setattr(urc._mad, "ancestor_path", lambda target, root: ([], 0))
    do.reset_for_tests()
    ac.reset_for_tests()
    VIS.clear()
    yield
    for cc in _CCS:          # no census job of this test runs on into the next one's counters
        cop = cc.__dict__.get("_s108_copier")
        if cop is not None:
            cop.join(10.0)
    _CCS.clear()
    do.reset_for_tests()
    ac.reset_for_tests()


_CCS: list = []


def _build(monkeypatch, n_filler=20000, n_victims=72, n_deferred=64):
    """A wide tree: ``n_filler`` nodes without anchors (2 levels), ``n_victims`` L3-secured, ref-free tree anchors (untagged, as on group D),
    ``n_deferred`` nodes whose KV is backed and whose anchor is on the device only, deferred by name (the in-RUN turn ends' anchors)."""
    root = types.SimpleNamespace(id=0, children=CDict(), key=Key(), parent=None)
    nid = 1
    tops = []
    for _ in range(max(1, n_filler // 50)):
        tops.append(_node(nid, root, 64))
        nid += 1
    while nid <= n_filler:
        _node(nid, tops[nid % len(tops)], 64)
        nid += 1
    victims, secured, refs = [], set(), {}
    for i in range(n_victims):
        slot = 10_000 + i
        v = _node(nid, tops[i % len(tops)], 2688, slot=slot)
        victims.append(v)
        secured.add(slot)
        refs[slot] = 1
        nid += 1
    mp = _Pool(refs)
    mp.l3_index |= {v.hash_value[-1] for v in victims}
    cc = types.SimpleNamespace(_s108_submit=lambda: None, _s108_ops_submitted=0)
    _CCS.append(cc)
    backed = []
    t = types.SimpleNamespace(root_node=root, page_size=1, _pdflip_direct_mamba_rows={}, _pdflip_flush_spill=False, components={M: object()},
                              tp_world_size=1, pp_size=1, park=set(), enable_storage=True, cache_controller=cc, tree_components=(B, M),
                              _pdflip_anchor_ledger=types.SimpleNamespace(of=lambda rid: types.SimpleNamespace(
                                  displaced_share=0, displaced_full=0, dropped=0)))
    t._pdflip_mamba_pool = lambda: mp
    t._pdflip_direct_pool = lambda: object()
    t._pdflip_claim_lane = lambda node, park=False: None
    t._pdflip_park_chain = lambda: set(t.park)
    t._evict_component_and_detach_lru = lambda node, comp, target=None, tracker=None: setattr(node.component_data[int(M)], "host_value", None)
    t._update_evictable_leaf_sets = lambda node: None
    t._pdflip_anchor_only_candidate = lambda n, kv_on_device=False: (
        not n.evicted and (n.backuped or n.l3_present) and n.component_data[int(M)].value is not None
        and n.component_data[int(M)].host_value is None and n.write_through_pending_id is None)

    def _wbao(n, kv_on_device=False):
        # write_backup_anchor_only without the controller: the REAL claim (free room / stage (i) / the turn-end spill), then the commit
        mrows = t._pdflip_mamba_claim(n, mp, n.hash_value[-1])
        if mrows is None:
            return 0
        n.component_data[int(M)].host_value = torch.tensor([20_000 + n.id])
        backed.append(n.id)
        return 1
    t.write_backup_anchor_only = _wbao

    def _sweep(max_issue=64, clock=None, first=None, chain_only=False, **kw):
        # publish_unbacked_sweep's anchor-only branch over ``first`` (chain_only: the tree part is not walked)
        st = {"issued": 0, "refused": 0}
        for n in first or ():
            if t._pdflip_anchor_only_candidate(n) and st["issued"] < max_issue:
                if t.write_backup_anchor_only(n) > 0:
                    st["issued"] += 1
                else:
                    st["refused"] += 1
        return st
    t.publish_unbacked_sweep = _sweep
    for name in ("_pdflip_anchor_of", "_pdflip_last_resort_victim", "_r12_anchor_deletable", "_pdflip_release_anchor", "_s108_mamba_free_claim",
                 "_pdflip_mamba_claim", "_s108_in_tree", "_s108_prime_anchor_victims"):
        setattr(t, name, types.MethodType(getattr(U, name), t))
    for name in ("s108_anchor_serve", "_s108_hung_under"):
        if hasattr(U, name):
            setattr(t, name, types.MethodType(getattr(U, name), t))

    def _sec(arena, slots, backend=None, evicting_ok=False):
        return np.array([int(s) in secured for s in slots], dtype=bool)
    monkeypatch.setattr(L3S, "secured", _sec)
    monkeypatch.setattr(L3S, "check", lambda arena, slots, backend=None, writer="": _sec(arena, slots))
    monkeypatch.setattr(L3S, "request", lambda arena, slots: len(list(slots)))
    deferred = []
    for i in range(n_deferred):
        d = _node(nid, tops[(7 * i) % len(tops)], 4096, device_anchor=True)
        nid += 1
        deferred.append(d)
        if hasattr(U, "_s108_anchor_defer_add"):
            U._s108_anchor_defer_add(t, d)
        else:   # pre-fix: the defer site's own dict
            t.__dict__.setdefault("_s108_anchor_deferred", {})[d.id] = d
    return t, mp, cc, victims, deferred, backed


def _run_end(t):
    """One RUN end with leave-in-RUN: the release list holds one finished request's turn end; ``_leave_close`` flushes it (and, with the fix, serves
    the deferred anchors inside the flush window)."""
    req = types.SimpleNamespace(rid="r%d" % len(VIS), origin_input_ids=[1])
    rl = do.ReleaseList()
    rl.add(req, lambda: U._s108_turn_end_l2(t, req))
    rl.seal(0)
    st = types.SimpleNamespace(leave_on=True, rel=rl, comps=[], dead={}, plan=None)
    end = types.SimpleNamespace(next_round=1)
    if "sched" in inspect.signature(rs._leave_close).parameters:
        rs._leave_close(st, end, types.SimpleNamespace(tree_cache=t))
    else:   # the pre-fix signature (the red run on 33e4f531b)
        rs._leave_close(st, end)


def _drain(t, cc, max_ends=40):
    """RUN ends until every deferred anchor is backed. Returns (RUN ends, scheduler-thread visits during the RUN ends). The test waits for the copier
    between two RUN ends (production never waits: the next window simply picks from the census that is ready by then)."""
    main = threading.get_ident()
    sched_visits = 0
    ends = 0
    while (t.__dict__.get("_s108_anchor_deferred") or {}) and ends < max_ends:
        v0 = VIS[main]
        _run_end(t)
        sched_visits += VIS[main] - v0
        ends += 1
        cop = cc.__dict__.get("_s108_copier")
        if cop is not None:
            assert cop.join(10.0)
    return ends, sched_visits


# ---- acceptance -----------------------------------------------------------------------------------------------------------------------

def test_run_end_flush_walks_nothing_on_the_scheduler_thread_and_every_anchor_is_backed(monkeypatch, te_raised):
    """20000-node tree, 64 deferred anchors, 72 secured victims. RED before the fix (33e4f531b): the RUN-end flush's turn end retries the 64 deferred
    anchors, each spill walks the whole tree on the scheduler thread (2 x 20000+ visits per spill) and the prime once more."""
    t, mp, cc, victims, deferred, backed = _build(monkeypatch)
    ends, sched_visits = _drain(t, cc)
    assert sched_visits == 0, f"the RUN-end flush walked {sched_visits} tree nodes on the scheduler thread"
    assert sorted(backed) == sorted(d.id for d in deferred), "a deferred anchor got no L2 backup"
    assert not t._s108_anchor_deferred
    assert all(d.component_data[int(M)].host_value is not None for d in deferred)
    assert ac.C["lost"] == 0 and ac.C["walks_sched"] == 0
    assert ac.C["walks_side"] >= 2 and ac.C["done"] >= 1          # the census ran -- on the copier
    assert do.FLUSH["n"] == ends and do.FLUSH["walks"] == 0
    assert do.FLUSH["spills"] == len(deferred) and do.FLUSH["served"] == len(deferred)
    assert ends >= -(-len(deferred) // ac.cap())                  # capped: at most cap() victim releases per RUN-end window
    assert not _raised(te_raised), _raised(te_raised)[:3]


def test_scheduler_thread_work_does_not_depend_on_the_tree_size(monkeypatch):
    """The same 64 deferred anchors on a 200-node and a 20000-node tree: the scheduler thread visits 0 nodes in both and needs the same RUN ends."""
    out = []
    for size in (200, 20000):
        VIS.clear()
        ac.reset_for_tests()
        do.reset_for_tests()
        t, mp, cc, victims, deferred, backed = _build(monkeypatch, n_filler=size)
        ends, sched_visits = _drain(t, cc)
        out.append((ends, sched_visits, len(backed)))
    assert out[0] == out[1] and out[0][1] == 0 and out[0][2] == 64, out


def test_cap_per_window_and_nothing_dropped(monkeypatch):
    """One RUN end releases at most ``FLLIPER_FORMHP_ANCHOR_SPILL_CAP`` victims; the rest stay deferred by name for the next window."""
    monkeypatch.setenv(ac.CAP_ENV, "2")
    t, mp, cc, victims, deferred, backed = _build(monkeypatch, n_filler=500, n_deferred=10)
    _run_end(t)                       # no census yet: posted, nothing released
    cc._s108_copier.join(10.0)
    assert backed == [] and ac.C["miss"] >= 1 and ac.C["posts"] >= 1
    _run_end(t)
    assert len(backed) == 2 and len(t._s108_anchor_deferred) == 8
    ends, _v = _drain(t, cc)
    assert len(backed) == 10 and ac.C["lost"] == 0


def test_in_run_turn_end_posts_the_census_and_serves_nothing(monkeypatch, te_raised):
    """Inside ``ReleaseList.due`` the turn end neither walks nor serves: it posts the census (O(1)); the prime runs in the census job."""
    t, mp, cc, victims, deferred, backed = _build(monkeypatch, n_filler=2000, n_deferred=4)
    main = threading.get_ident()
    req = types.SimpleNamespace(rid="in", origin_input_ids=[2])
    rl = do.ReleaseList()
    rl.add(req, lambda: U._s108_turn_end_l2(t, req))
    rl.seal(3)
    v0 = VIS[main]
    assert rl.due(3) == 1
    assert VIS[main] == v0 and backed == []
    assert not _raised(te_raised), _raised(te_raised)[:3]
    assert ac.C["posts"] == 1
    cc._s108_copier.join(10.0)
    assert ac.C["done"] == 1 and VIS[main] == v0


def test_idle_serve_backs_the_anchors(monkeypatch):
    """The idle tick (``Scheduler.on_idle``, nothing running or waiting) serves in its own window."""
    t, mp, cc, victims, deferred, backed = _build(monkeypatch, n_filler=500, n_deferred=6)
    main = threading.get_ident()
    v0 = VIS[main]
    assert t.s108_anchor_serve("idle") == 0      # posts the census
    cc._s108_copier.join(10.0)
    n = 0
    while t._s108_anchor_deferred and n < 10:
        t.s108_anchor_serve("idle")
        cc._s108_copier.join(10.0)
        n += 1
    assert len(backed) == 6 and VIS[main] == v0


def test_switch_off_is_the_old_path(monkeypatch):
    """``FLLIPER_FORMHP_ANCHOR_CENSUS_SIDE=0``: the turn end retries the deferred anchors itself and walks on the scheduler thread (as before)."""
    monkeypatch.setenv(ac.ENV, "0")
    t, mp, cc, victims, deferred, backed = _build(monkeypatch, n_filler=300, n_deferred=3)
    main = threading.get_ident()
    v0 = VIS[main]
    _run_end(t)
    assert len(backed) == 3 and VIS[main] > v0 and ac.C["posts"] == 0


# ---- B-1: no cap drops a deferred anchor, a lost one is counted ------------------------------------------------------------------------

def test_defer_list_has_no_dropping_cap(monkeypatch):
    t, mp, cc, victims, deferred, backed = _build(monkeypatch, n_filler=50, n_victims=1, n_deferred=0)
    root = t.root_node
    for i in range(5000):
        U._s108_anchor_defer_add(t, _node(900_000 + i, root, 64, device_anchor=True))
    assert len(t._s108_anchor_deferred) == 5000 and ac.C["lost"] == 0


def test_an_anchor_evicted_without_backup_is_counted_lost(monkeypatch):
    t, mp, cc, victims, deferred, backed = _build(monkeypatch, n_filler=50, n_deferred=2)
    deferred[0].evicted = True
    t.s108_anchor_serve("idle")
    assert ac.C["lost"] == 1 and deferred[0].id not in t._s108_anchor_deferred


# ---- B-4: walks counted while any RUN is live; B-5: the instrument is an argument of the line -------------------------------------------

def test_b4_walk_counted_while_a_run_is_live_outside_due():
    root = types.SimpleNamespace(id=0, children=CDict(), key=Key(), parent=None)
    do.register_run(types.SimpleNamespace(batch=object()))
    mad.tree_anchors(root=root, anchor_of=lambda n: (False, None))
    assert do.IN_RUN["walks"] == 1 and ac.C["walks_sched"] == 1
    do.register_run(types.SimpleNamespace(batch=None))
    mad.tree_anchors(root=root, anchor_of=lambda n: (False, None))
    assert do.IN_RUN["walks"] == 1 and ac.C["walks_sched"] == 2


def test_b5_outofrun_text_is_a_format_argument():
    src = inspect.getsource(rs.loop_step)
    assert "+ _outofrun_str(st)" not in src and '"formhp-outofrun-1108: %s)"' in src
    st = types.SimpleNamespace()
    s = rs._outofrun_str(st)
    for k in ("run_end_flush=n:", "anchor_census=jobs=", "walks_sched="):
        assert k in s, (k, s)


# ---- danger direction "wrong release": a stale census never releases an anchor that came into use after it was taken -------------------

@pytest.mark.parametrize("guard", ["write_pending", "host_lock", "claimed_rows"])
def test_stale_census_never_releases_an_anchor_in_use(monkeypatch, guard):
    """The census is taken; afterwards every victim comes into use (a write in flight, a load-back host lock, rows claimed this sweep). The
    scheduler thread re-validates each census candidate (``_pdflip_anchor_of``): nothing is released, the deferred anchor stays named.
    Mutant "candidates without re-validation" (the census's slots taken as they were): red."""
    t, mp, cc, victims, deferred, backed = _build(monkeypatch, n_filler=200, n_victims=3, n_deferred=1)
    assert t.s108_anchor_serve("idle") == 0          # posts the census
    cc._s108_copier.join(10.0)
    assert ac.result(t) is not None and len(ac.result(t)["lr"]) == 3
    for v in victims:
        if guard == "write_pending":
            v.write_through_pending_id = 77
        elif guard == "host_lock":
            v.component_data[int(M)].host_lock_ref = 1
        else:
            t._pdflip_direct_mamba_rows[v.id] = torch.tensor([0])
    t.__dict__.setdefault("_asc_state", {})["inflight"] = True    # no fresh census in between: the stale one is what the spill reads
    t.s108_anchor_serve("idle")
    assert mp.dropped == [] and backed == []
    assert all(v.component_data[int(M)].host_value is not None for v in victims)
    assert deferred[0].id in t._s108_anchor_deferred


def test_turn_end_outside_run_serves_a_deferred_anchor(monkeypatch, te_raised):
    """Census on: a turn end outside a RUN serves the deferred anchors in its own window (``s108_anchor_serve``) -- the anchor comes back at the
    next turn end and leaves the list once backed (the census-off form of this contract: test_turn_end_tp0_tails_1022.py)."""
    t, mp, cc, victims, deferred, backed = _build(monkeypatch, n_filler=500, n_deferred=2)
    U._s108_turn_end_l2(t, types.SimpleNamespace(rid="te1"))      # no census yet: posted, nothing released
    cc._s108_copier.join(10.0)
    main = threading.get_ident()
    v0 = VIS[main]
    U._s108_turn_end_l2(t, types.SimpleNamespace(rid="te2"))
    assert sorted(backed) == sorted(d.id for d in deferred) and not t._s108_anchor_deferred
    assert VIS[main] == v0 and not _raised(te_raised)


# ---- B-3a (Nachprüfung): the idle serve runs on EVENTS only, never once per idle-loop pass ---------------------------------------------

def test_b3a_idle_loop_without_event_serves_nothing_again(monkeypatch):
    """Edge into idle -> one serve (posts the census); census done -> one serve (4, capped -> a fresh census as the continuation); its end -> one
    serve (the last 2, not capped -> no continuation). Then 200 idle passes without an event: no further serve. RED before B-3a (every pass served)."""
    t, mp, cc, victims, deferred, backed = _build(monkeypatch, n_filler=300, n_deferred=6)
    owner = types.SimpleNamespace()
    calls = []
    real = t.s108_anchor_serve
    t.s108_anchor_serve = lambda where: calls.append(where) or real(where)
    ac.idle_pass(owner, t)                       # the edge
    assert calls == ["idle"] and backed == []
    for _ in range(3):
        cc._s108_copier.join(10.0)
        ac.idle_pass(owner, t)
    assert len(backed) == 6 and not t._s108_anchor_deferred
    n = len(calls)
    for _ in range(200):
        ac.idle_pass(owner, t)
    assert len(calls) == n, "the idle loop served again without an event"


def test_b3a_open_anchors_without_progress_are_not_served_per_pass(monkeypatch):
    """Every victim in use: the serve fails, its spill asks a census ("spill_none") -- whose end is NOT an event (no serve -> spill_none -> census
    -> serve chain). Open anchors stay, 200 idle passes serve nothing."""
    t, mp, cc, victims, deferred, backed = _build(monkeypatch, n_filler=300, n_victims=2, n_deferred=3)
    for v in victims:
        v.write_through_pending_id = 77
    owner = types.SimpleNamespace()
    calls = []
    real = t.s108_anchor_serve
    t.s108_anchor_serve = lambda where: calls.append(where) or real(where)
    ac.idle_pass(owner, t)
    for _ in range(4):
        cc._s108_copier.join(10.0)
        ac.idle_pass(owner, t)
    n = len(calls)
    assert n <= 3 and backed == [] and len(t._s108_anchor_deferred) == 3
    for _ in range(200):
        cc._s108_copier.join(10.0)
        ac.idle_pass(owner, t)
    assert len(calls) == n, (n, len(calls))
    owner.__dict__["_anchor_idle_edge"] = True   # work came and went: the next edge is an event again
    ac.idle_pass(owner, t)
    assert len(calls) == n + 1


def test_b3a_anchor_ack_marks_the_serve_due(monkeypatch):
    t, mp, cc, victims, deferred, backed = _build(monkeypatch, n_filler=50, n_deferred=1)
    t._asc_serve_due = False
    t._pdflip_anchor_only_ids = {deferred[0].id}
    t._pdflip_anchor_only_detached = {deferred[0].id}
    assert U._pdflip_direct_complete(t, deferred[0]) is True
    assert t._asc_serve_due is True


def test_b3a_one_serve_looks_at_a_bounded_number_of_entries(monkeypatch):
    """500 deferred anchors whose KV is not backed yet (no candidates): one serve looks at ANCHOR_SERVE_VISIT_MAX of them, rotating them to the back
    -- the RUN-end window is not linear in the open anchors; the next serve looks at the next ones."""
    t, mp, cc, victims, deferred, backed = _build(monkeypatch, n_filler=50, n_deferred=500)
    for d in deferred:
        d.backuped = False
    seen = []
    base = t._pdflip_anchor_only_candidate
    t._pdflip_anchor_only_candidate = lambda n, kv_on_device=False: seen.append(n.id) or base(n)
    t.s108_anchor_serve("run_end")
    assert len(seen) == U.ANCHOR_SERVE_VISIT_MAX and len(t._s108_anchor_deferred) == 500
    first = list(seen)
    seen.clear()
    t.s108_anchor_serve("run_end")
    assert len(seen) == U.ANCHOR_SERVE_VISIT_MAX and not set(first) & set(seen)
