"""formhp-parkmark-1101 (NF 230t): Form B has no park ("PDFLIP-LANES skipped under FLLIPER_FORMHP: no flip, no lane, no park"), yet 14 ``PARK-END-ANCHOR-FIRST MARK``
lines -- ALL of them one second after a client ``ABORT RECEIVED`` + ``D-EXT-HALT`` (the RETAIN path: the aborted request's span is inserted, the node it ended at is marked
as the park's resume anchor). The aborted request never resumes (its session continues in a new rid), the mark never expired (dropped only when its node leaves the tree), and
a turn end's last-resort spill excludes every anchor on a marked chain HARD: chains of 27..1158 nodes from the root. Pinned: an abort mark expires, a real park mark never does
(TURNEND-1022 R1-R4 stay), the switch, the log lines, and the spill that finds no victim under the marks finds one after they expired."""
from __future__ import annotations

import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np

from flliper.srt.environ import envs
from flliper.srt.mem_cache import l3_secured as l3s
from flliper.srt.mem_cache import unified_radix_cache as urc


def _chain(t, n):
    parent, nodes = t.root_node, []
    for i in range(1, n + 1):
        nd = types.SimpleNamespace(id=i, key=list(range(64)), children={}, parent=parent, pdflip_anchor_rid=None, _pdflip_end_anchor=False,
                                   pdflip_lane=0, pdflip_park_end=False)
        parent.children[i] = nd
        nodes.append(nd)
        parent = nd
    return nodes


def _tree(n=6):
    t = object.__new__(urc.UnifiedRadixCache)
    t.root_node = types.SimpleNamespace(children={}, parent=None)
    nodes = _chain(t, n)
    t._pdflip_park_end_nodes = []
    t._pdflip_park_end_exp = {}
    t.pdflip_park_first_on = lambda: True
    t.pdflip_lane_rank_on = lambda: False
    t.pdflip_node_depth = lambda nd: 64 * nd.id
    t._pdflip_chain_nodes_strict = lambda key: list(nodes)
    return t, nodes


def _req(aborted: bool):
    """The REAL order of ``Scheduler._pdflip_halt_retain``: PARK_REQ_ATTR and PARK_HALT_ATTR are set, the retaining insert marks the park end, and
    ``prepare_abort`` (finished_reason) only comes AFTER -- so ``finished_reason`` is None at the mark in both cases (review)."""
    from flliper.srt.pdflip import mamba_arena_displace as mad

    r = types.SimpleNamespace(rid="aaaabbbbccccdddd0000", finished_reason=None)
    setattr(r, mad.PARK_REQ_ATTR, True)
    if aborted:
        setattr(r, mad.PARK_HALT_ATTR, True)
    return r


def _clock(monkeypatch, start=1000.0):
    now = [start]
    monkeypatch.setattr(urc.time, "monotonic", lambda: now[0])
    return now


def test_an_abort_mark_expires_a_real_park_mark_never_does(monkeypatch, caplog):
    now = _clock(monkeypatch)
    t, nodes = _tree()
    with caplog.at_level(logging.INFO):
        t._pdflip_mark_park_end(_req(True), None)
    assert any("MARK" in r.getMessage() and "kind=abort" in r.getMessage() and "expires_in=60s" in r.getMessage() for r in caplog.records)
    assert len(t._pdflip_park_chain()) == 6 and nodes[-1].pdflip_park_end is True            # the chain is marked while the abort is fresh
    now[0] += 59
    assert len(t._pdflip_park_chain()) == 6
    caplog.clear()
    now[0] += 2                                                                              # 61 s: gone
    with caplog.at_level(logging.INFO):
        assert t._pdflip_park_chain() == set()
    assert nodes[-1].pdflip_park_end is False and t._pdflip_park_end_nodes == []
    assert any("EXPIRED" in r.getMessage() for r in caplog.records)
    t2, nodes2 = _tree()
    t2._pdflip_mark_park_end(_req(aborted=False), None)                                      # a real park (retraction / flip): the request is not finished
    now[0] += 10 ** 6
    assert len(t2._pdflip_park_chain()) == 6 and nodes2[-1].pdflip_park_end is True          # TURNEND-1022 R1-R4: hard while really parked


def test_a_remark_by_a_real_park_removes_the_expiry_and_the_switch_zero_keeps_the_old_behaviour(monkeypatch):
    now = _clock(monkeypatch)
    t, nodes = _tree()
    t._pdflip_mark_park_end(_req(True), None)
    t._pdflip_mark_park_end(_req(False), None)                                               # the same end node, now a real park
    now[0] += 10 ** 6
    assert len(t._pdflip_park_chain()) == 6
    with envs.FLLIPER_PDFLIP_PARK_MARK_ABORT_S.override(0.0):                                # 0 = no expiry (the old behaviour)
        t3, _n = _tree()
        t3._pdflip_mark_park_end(_req(True), None)
        now[0] += 10 ** 6
        assert len(t3._pdflip_park_chain()) == 6 and not t3._pdflip_park_end_exp
    assert float(envs.FLLIPER_PDFLIP_PARK_MARK_ABORT_S.get()) == 60.0                        # default on


def test_a_turn_end_with_every_anchor_on_aborted_marked_chains_gets_a_victim_once_they_expired(monkeypatch):
    """The 230t shape: 64 anchors, all L3-secured and unshared, all on chains of aborted requests -> ``victim=none`` for the turn end's own anchor."""
    now = _clock(monkeypatch)
    t, nodes = _tree(6)
    claimer = types.SimpleNamespace(id=99, key=list(range(64)), children={}, parent=nodes[-1], pdflip_anchor_rid=None, _pdflip_end_anchor=True,
                                    pdflip_lane=0, pdflip_park_end=False)
    t._pdflip_anchor_of = lambda n, mp, allow_end=False: ((n.id <= 6), (n.id * 10,))
    t._shared_slot_spill_skipped = lambda node, site: False
    t._pdflip_claim_lane = lambda node, park=False: 0
    rec = []
    t._pdflip_release_anchor = lambda victim, mp, st, why, for_rid: (rec.append(victim), 1)[1]
    t._pdflip_anchor_ledger = types.SimpleNamespace(of=lambda rid: None)
    mp = types.SimpleNamespace(arena=object(), _backend=object())
    monkeypatch.setattr(l3s, "secured", lambda arena, slots, backend=None, evicting_ok=False: np.array([True] * len(list(slots))))
    monkeypatch.setattr(l3s, "check", lambda arena, slots, backend=None, writer="x": np.array([True] * len(list(slots))))
    t._pdflip_mark_park_end(_req(True), None)                                                # the client aborted: the whole chain is "parked"
    info = {}
    assert t._pdflip_flush_spill_room(claimer, mp, why="turn_end_spill", info=info) is False and not rec
    assert info["park_out"] == 6                                                              # named: the park chain emptied the pool
    now[0] += 61
    info = {}
    assert t._pdflip_flush_spill_room(claimer, mp, why="turn_end_spill", info=info) is True and rec    # the marks expired: a victim, the turn end's anchor gets its slot
    assert info.get("park_out") == 0


def test_the_halt_retain_sets_the_abort_attribute_before_the_retaining_insert():
    import inspect

    from flliper.srt.managers import scheduler as S

    src = inspect.getsource(S.Scheduler._pdflip_halt_retain) if hasattr(S.Scheduler, "_pdflip_halt_retain") else open(S.__file__).read()
    i_halt, i_rel, i_abort = src.index("PARK_HALT_ATTR"), src.index("d_park_runtime._release_outside_chunk(self, req)"), src.index('prepare_abort(req, "Aborted")')
    assert i_halt < i_rel < i_abort                       # the mark is made inside the release (the insert); the abort is prepared after it


def test_an_abort_never_puts_an_expiry_on_a_node_a_real_park_already_marked(monkeypatch):
    now = _clock(monkeypatch)
    t, nodes = _tree()
    t._pdflip_mark_park_end(_req(aborted=False), None)       # a real park marks the end node first
    t._pdflip_mark_park_end(_req(aborted=True), None)        # an abort of another request ends at the same node
    now[0] += 10 ** 6
    assert len(t._pdflip_park_chain()) == 6 and not t._pdflip_park_end_exp      # TURNEND-1022 R1-R4: the real park stays hard on forms with parks
    t2, nodes2 = _tree()
    t2._pdflip_mark_park_end(_req(aborted=True), None)       # abort first, then a real park on the same node: the expiry goes
    t2._pdflip_mark_park_end(_req(aborted=False), None)
    now[0] += 10 ** 6
    assert len(t2._pdflip_park_chain()) == 6


def test_the_expiry_entries_of_removed_nodes_are_dropped(monkeypatch):
    _clock(monkeypatch)
    t, nodes = _tree()
    t._pdflip_mark_park_end(_req(aborted=True), None)
    assert len(t._pdflip_park_end_exp) == 1
    nodes[-1].parent = None                                   # the end node left the tree
    assert t._pdflip_park_chain() == set()
    assert t._pdflip_park_end_exp == {}
