"""P0G "grid and stop anchors always written" (decision 03.11., after 230bc -> 230bb).

THE METAL (230bc). The 64-slot L2 mamba arena was full of tree anchors (tree=64, none unreferenced): the grid anchor of a prefill chunk claimed FREE
room only and was deferred 122 times of 144 (``K2B CHUNK-PUBLISH anchor_deferred=1``), and the SIGTERM pre-drain said ``stop_anchors candidates=4 issued=0
no_room=4``. A conversation in prefill then had KV in L3 but no state anchor -- after the restart ``REFUSING resume ... NONE-ON-THIS-PATH`` and a full
re-prefill.

THE FIX. No free slot -> the claim makes room the way the turn end does (``_pdflip_flush_spill_room`` via ``_k2b_anchor_make_room``): one L3-secured, ref-free
tree anchor leaves L2 (its bytes stay in L3), the slot is claimed; time-boxed (<= 8 attempts per 10 s on the scheduler thread, 1 s back-off after a failure; the
stop path on the drain thread always tries). DANGER DIRECTIONS: (a) scheduler-thread time (the turn end's spill measured 7-18 ms; bounded per window); (b) the
anchor must match the KV depth exactly (the claim, the donated slot and the copy are untouched); (c) PP stages and TP groups without the R12 host plan never
spill. Mutants: spill never tried, throttle gone, stop throttled, guards gone, a failed spill counted as room.
"""
from __future__ import annotations

import logging
import time
import types

import pytest

from test_k2b_chunk_anchor_1102 import (  # noqa: F401,E402  (fixtures)
    ARig, M, U, _clean_book, _publish_chunks, arig, ap, base, k2b)
from flliper.srt import feature_effect as fe  # noqa: E402


@pytest.fixture(autouse=True)
def _fe():
    fe.reset_for_tests()
    yield
    fe.reset_for_tests()


def _spill_stub(arig, monkeypatch, frees=True, calls=None, secured=5, refuse_reserve=False):
    """The turn end's ``_pdflip_flush_spill_room`` replaced by a stub that frees (or fails to free) the slot; ``calls`` gets ``(why, reserve)``."""
    calls = [] if calls is None else calls

    def fake(self, node, mp, why="flush_spill", info=None, reserve=0):
        calls.append((why, reserve))
        if info is not None:
            info["secured"] = secured
        if refuse_reserve:
            if info is not None:
                info["reserve_refused"] = True
            return False
        if frees:
            arig.room = True
            if info is not None:
                info["victim"] = None
        return frees

    monkeypatch.setattr(U, "_pdflip_flush_spill_room", fake)
    return calls


def test_1_a_grid_anchor_with_no_free_slot_makes_room_and_is_written(arig, monkeypatch):
    calls = _spill_stub(arig, monkeypatch)
    arig.room = False
    stats, nodes = _publish_chunks(arig, 4)
    assert stats[3].get("anchors", 0) == 1 and stats[3]["anchor_deferred"] == 0, stats[3]
    assert calls == [("grid_anchor_spill", 3)], calls
    assert arig.copier().join(10.0)
    assert nodes[3].component_data[M].host_value is not None, "the anchor must be at exactly the KV depth of the chunk node"
    assert len(arig.mp.claims) == 1 and not arig.t._s108_anchor_deferred


def test_2_a_failed_spill_defers_as_before_and_backs_off_for_a_second(arig, monkeypatch):
    calls = _spill_stub(arig, monkeypatch, frees=False)
    arig.room = False
    stats, nodes = _publish_chunks(arig, 4)
    assert stats[3]["anchor_deferred"] == 1 and stats[3].get("anchors", 0) == 0
    assert arig.t._s108_anchor_deferred.get(nodes[3].id) is nodes[3]
    assert arig.mp.claims == [] and len(calls) == 1
    n5 = arig.chunk()
    U._k2b_publish_chunk(arig.t, arig.req)                     # still due: asks again, but the 1 s back-off holds
    assert len(calls) == 1, "a failed tree walk was repeated within a second"
    arig.t._k2b_spill_fail_at = time.monotonic() - 2.0
    n6 = arig.chunk()
    U._k2b_publish_chunk(arig.t, arig.req)
    assert len(calls) == 2


def test_3_the_scheduler_thread_work_is_bounded_per_window(arig, monkeypatch):
    monkeypatch.setattr(U, "_K2B_SPILL_PER_WINDOW", 3)
    calls = _spill_stub(arig, monkeypatch, frees=False)
    arig.room = False
    arig.t._k2b_spill_fail_at = -1e9
    for _ in range(40):
        arig.t._k2b_spill_fail_at = -1e9                      # no back-off: only the window cap is under test
        arig.chunk()
        U._k2b_publish_chunk(arig.t, arig.req)
    assert len(calls) <= 3, "more tree walks than the window allows: %d" % len(calls)
    assert arig.t._k2b_room_stats["skipped"] >= 1


def test_4_the_stop_path_always_tries_and_issues_every_candidate(arig, monkeypatch):
    """SIGTERM: ``candidates=1 issued=0 no_room=1`` before; now the slot is made and the stop anchor issued -- not throttled (the drain thread)."""
    _publish_chunks(arig, 4)
    arig.chunk()
    U._k2b_publish_chunk(arig.t, arig.req)                     # chunk 5: KV only, a stop candidate
    calls = _spill_stub(arig, monkeypatch)
    arig.room = False
    arig.t._k2b_spill_win = [time.monotonic(), 99]             # the scheduler window is exhausted ...
    arig.t._k2b_spill_fail_at = time.monotonic()               # ... and a failure was just seen: neither may hold the stop path
    out = U._k2b_stop_anchors(arig.t, time.monotonic() + 2.0)
    assert out["candidates"] == 1 and out["issued"] == 1 and out["no_room"] == 0, out
    assert out["spilled"] == 1 and out["spill_ms"] >= 0.0, out   # review: the stop spills are visible in SIGTERM-FLUSH ``stop_anchors=``
    assert calls == [("stop_anchor_spill", 0)], calls          # its own why, and no reserve: a stop anchor is the last chance of a conversation


def test_5_no_spill_on_a_pp_stage_or_a_tp_group_without_the_host_plan(arig, monkeypatch):
    calls = _spill_stub(arig, monkeypatch)
    arig.room = False
    arig.t.pp_size = 2
    stats, _ = _publish_chunks(arig, 4)
    assert calls == [] and stats[3]["anchor_deferred"] == 1
    arig.t.pp_size = 1
    arig.t.tp_world_size = 2
    monkeypatch.setattr(base.urc._r12, "role", lambda: None)
    arig.chunk()
    U._k2b_publish_chunk(arig.t, arig.req)
    assert calls == [], "a TP group without the R12 host plan must not choose a victim rank-locally"


def test_6_the_switch_off_is_the_old_deferral(arig, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_K2B_ANCHOR_SPILL", "0")
    calls = _spill_stub(arig, monkeypatch)
    arig.room = False
    stats, _ = _publish_chunks(arig, 4)
    assert calls == [] and stats[3]["anchor_deferred"] == 1


def test_7_live_line_and_feature_effect(arig, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    _spill_stub(arig, monkeypatch)
    arig.room = False
    _publish_chunks(arig, 4)
    assert any("K2B ANCHOR-ROOM ON fn=anchor_room" in r.getMessage() for r in caplog.records)
    fe._STATE["t0"] = fe._clock() - 1e6
    line = [x for x in fe.tick() if "name=p0g-anchor-room" in x][0]
    assert "verdict=OK" in line and "spilled=1" in line, line
    print("LIVE-LINE", line[:300])
    fe.reset_for_tests()
    _spill_stub(arig, monkeypatch, frees=False)
    arig.room = False
    arig.t._k2b_room_stats = None
    arig.t._k2b_spill_fail_at = -1e9
    _publish_chunks(arig, 4)                                  # the next grid point
    fe._STATE["t0"] = fe._clock() - 1e6
    line = [x for x in fe.tick() if "name=p0g-anchor-room" in x][0]
    assert "verdict=IMPL_GAP" in line and "deferred=1" in line, line


def test_8_a_spill_that_freed_nothing_is_not_room(arig, monkeypatch):
    """The stub reports True but the slot stays taken: the claim must not allocate (the probe decides), and the node is deferred."""
    def liar(self, node, mp, why="flush_spill", info=None, reserve=0):   # (review: without ``reserve`` the call raised and the test ran through the except branch)
        return True

    monkeypatch.setattr(U, "_pdflip_flush_spill_room", liar)
    arig.room = False
    stats, _ = _publish_chunks(arig, 4)
    assert stats[3]["anchor_deferred"] == 1 and arig.mp.claims == []


def test_9_a_grid_spill_leaves_a_reserve_of_secured_victims_for_the_k15_save_and_the_turn_end(arig, monkeypatch):
    """Review L3stop: the real ``_pdflip_flush_spill_room`` refuses a grid spill unless ``reserve`` L3-secured, ref-free candidates remain after it; the stop path
    (reserve 0) and the turn end (no reserve) are not held back."""
    import numpy as np
    from flliper.srt.mem_cache import l3_secured as l3s
    from test_spill_protect_1102 import _spill_tree

    class MP:
        pass

    for n_anchors, expect in ((3, False), (4, True), (6, True)):
        t, mp, nodes, claimer, rec = _spill_tree(monkeypatch, n_anchors=n_anchors)
        info = {}
        got = t._pdflip_flush_spill_room(claimer, mp, why="grid_anchor_spill", info=info, reserve=3)
        assert got is expect, (n_anchors, info)
        assert bool(rec) is expect
        assert info.get("reserve_refused", False) is (not expect)
    t, mp, nodes, claimer, rec = _spill_tree(monkeypatch, n_anchors=3)
    assert t._pdflip_flush_spill_room(claimer, mp, why="stop_anchor_spill", info={}, reserve=0) is True      # the stop path
    t, mp, nodes, claimer, rec = _spill_tree(monkeypatch, n_anchors=3)
    assert t._pdflip_flush_spill_room(claimer, mp, why="turn_end_spill", info={}) is True                    # the turn end: unchanged


def test_10_the_line_names_secured_left_and_a_reserve_refusal_is_a_named_deferral(arig, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    _spill_stub(arig, monkeypatch, secured=7)
    arig.room = False
    _publish_chunks(arig, 4)
    assert arig.t._k2b_room_stats["secured_left"] == 6
    assert any("secured_left=6" in r.getMessage() for r in caplog.records if "K2B ANCHOR-ROOM" in r.getMessage())
    fe.reset_for_tests()
    arig.t._k2b_room_stats = None
    arig.t._k2b_spill_fail_at = -1e9
    _spill_stub(arig, monkeypatch, secured=2, refuse_reserve=True)
    arig.room = False
    _publish_chunks(arig, 4)
    st = arig.t._k2b_room_stats
    assert st["reserve"] == 1 and st["deferred"] >= 1 and st["secured_left"] == 2
    fe._STATE["t0"] = fe._clock() - 1e6
    line = [x for x in fe.tick() if "name=p0g-anchor-room" in x][0]
    assert "reserve_refused=1" in line and "verdict=OK" in line, line      # a deliberate refusal is not an IMPL_GAP


def test_11_the_reserve_counts_the_victims_the_turn_end_may_take_not_the_park_chain(monkeypatch):
    """Review probe: 6 secured anchors, 5 of them on a park chain (a hard exclusion even for the turn end): ``secured`` says 6, the pool the turn end may take is 1.
    The grid spill must NOT take that one; the turn end afterwards still has its victim."""
    from test_spill_protect_1102 import _spill_tree

    t, mp, nodes, claimer, rec = _spill_tree(monkeypatch, n_anchors=6)
    t._pdflip_park_chain = lambda: {id(nodes[i]) for i in (2, 3, 4, 5, 6)}
    info = {}
    assert t._pdflip_flush_spill_room(claimer, mp, why="grid_anchor_spill", info=info, reserve=3) is False
    assert info["secured"] == 6 and info["secured_pool"] == 1 and info["reserve_refused"] and not rec, info
    assert t._pdflip_flush_spill_room(claimer, mp, why="turn_end_spill", info={}) is True and [v.node.id for v in rec] == [1]


def test_12_the_reserve_counts_only_ref_free_anchors_on_the_form_a_host(monkeypatch):
    """Review: a shared slot (another process references it) is no victim on the Form A host. These anchors are UNTAGGED, so the first walk is empty and the
    choice runs through the LAST RESORT (``pick="last_resort"``): its census is already taken after the ref-free filter -- the pool differs from ``secured`` only by the park
    chain (test 11). The tagged walk's own pool, counted after the ref-free filter, is test 14."""
    from flliper.srt.mem_cache import unified_radix_cache as urc
    from test_spill_protect_1102 import _spill_tree

    shared_ids = set()
    for n_anchors, expect in ((6, False), (7, True)):
        t, mp, nodes, claimer, rec = _spill_tree(monkeypatch, n_anchors=n_anchors)
        shared_ids = {id(nodes[i]) for i in (2, 3, 4)}
        monkeypatch.setattr(urc._r12, "role", lambda: "host")
        monkeypatch.setattr(urc.UnifiedRadixCache, "_k15c_ref_free_filter", staticmethod(lambda arena, s=shared_ids: (lambda a: id(a.node) not in s)))
        info = {}
        got = t._pdflip_flush_spill_room(claimer, mp, why="grid_anchor_spill", info=info, reserve=3)
        assert got is expect, (n_anchors, info)
        assert info["secured_pool"] == n_anchors - 3, info      # (the last resort's own census is already after the ref-free filter)


def test_13_the_stop_spills_together_are_capped_so_the_drain_keeps_its_window(arig, monkeypatch):
    calls = _spill_stub(arig, monkeypatch)
    arig.room = False
    arig.t._k2b_stop_spill = {"n": 0, "ms": U._K2B_STOP_SPILL_CAP_MS + 1.0}     # the stop spills have used their share already
    probe = arig.mp.claim_needs_room
    assert U._k2b_anchor_make_room(arig.t, types.SimpleNamespace(id=1), arig.mp, probe, "h", stop=True) is False
    assert calls == [], "a stop spill ran past the cap"
    arig.t._k2b_stop_spill = {"n": 0, "ms": 0.0}
    assert U._k2b_anchor_make_room(arig.t, types.SimpleNamespace(id=1), arig.mp, lambda h: False if arig.room else True, "h", stop=True) is True
    assert calls == [("stop_anchor_spill", 0)] and arig.t._k2b_stop_spill["n"] == 1


def test_14_tagged_walk_pool_is_counted_after_the_ref_free_filter_too(monkeypatch):
    """Review: with rid-tagged anchors (group P / tagged trees) the pool is the tagged walk's after the ref-free filter, not ``len(_sec_ok)``."""
    from flliper.srt.mem_cache import unified_radix_cache as urc
    from test_spill_protect_1102 import _spill_tree

    t, mp, nodes, claimer, rec = _spill_tree(monkeypatch, n_anchors=6)
    for i, n in nodes.items():
        n.pdflip_lane = 0                                      # the lane rule (hard for the tagged walk) keeps all
        n.pdflip_anchor_rid = "r%d" % ((i + 1) // 2)           # tagged, two anchors per request: the shallower one is a foreign victim for the first walk
    shared = {id(nodes[i]) for i in (2, 3, 4)}
    monkeypatch.setattr(urc._r12, "role", lambda: "host")
    monkeypatch.setattr(urc.UnifiedRadixCache, "_k15c_ref_free_filter", staticmethod(lambda arena: (lambda a: id(a.node) not in shared)))
    info = {}
    got = t._pdflip_flush_spill_room(claimer, mp, why="grid_anchor_spill", info=info, reserve=3)
    assert info.get("pick") != "last_resort" and info["secured"] == 6 and info["secured_pool"] == 3, info
    assert got is False and info["reserve_refused"]
