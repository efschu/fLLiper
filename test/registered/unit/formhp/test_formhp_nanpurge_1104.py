# SPDX-License-Identifier: Apache-2.0
"""formhp-nanpurge-1104 (Fix D): a RESOLVED nan incident aborts its requests and takes their poisoned nodes out of every match.

The 230bn chain (04.11.) on a REAL UnifiedRadixCache (FULL + MAMBA, CPU):
request f2e8044d chunk-publishes its nodes past the poison depth (pass 20 started at 299840), the twin 545949f8 matches them,
pass 24 is non-finite from the MoE INPUT on -> HALT. Pinned:
  * the guard's hit carries the extend starts; the incident keeps the smallest one per request (the poison depth);
  * RESOLVED queues the purge; the scheduler tick aborts the poisoned request through ``abort_request`` (503, by name,
    ``skip_radix_cache_insert`` first), marks its nodes from the poison depth on (subtree included), drops them once released;
  * the twin's match stops in front of the marks (red without the fix: it matches the poisoned span); a running twin that already
    holds the poisoned nodes is aborted as a consumer; a WAITING one is not (it re-matches);
  * nodes below the poison depth and other branches survive and still match; an unrelated request is not aborted;
  * a locked marked node is not dropped until released; hits of purged requests are absorbed (no second incident / HALT);
  * an insert whose path meets a mark is skipped by the funnel (no adoption of poisoned rows); a mark survives a split;
  * L3 closes at the first hit; switch off = the old behaviour; a TP tree refuses by name.
CPU only, one file, plain pytest (never -n).
"""

from __future__ import annotations

import importlib.util
import os
import sys
import time
from array import array
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt import formhp_wrong_sum as WS  # noqa: E402
from flliper.srt.layers.moe import formhp_nan_purge as P  # noqa: E402
from flliper.srt.layers.moe import formhp_nan_response as NR  # noqa: E402
from flliper.srt.mem_cache.base_prefix_cache import DecLockRefParams, InsertParams, MatchPrefixParams  # noqa: E402
from flliper.srt.mem_cache.radix_cache import RadixKey  # noqa: E402
from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from flliper.test.request_fields import req_with  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

_BUILDER = os.path.join(os.path.dirname(__file__), "..", "mem_cache", "_hybrid_tree_builder.py")
_spec = importlib.util.spec_from_file_location("_t_build_nanpurge1104", _BUILDER)
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)
MC = ComponentType.MAMBA

R_RID = "f2e8044d0960404f"      # the poisoned request of 230bn
TWIN = "545949f823164b1e"       # its twin
CHUNK = 64
D0 = 2 * CHUNK                  # pass 20's extend start (299840 in the boot, scaled)


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_NAN_PURGE", raising=False)
    NR._reset_for_tests()
    P._reset_for_tests()
    yield
    NR._reset_for_tests()
    P._reset_for_tests()


def _toks(n, start=1000):
    return list(range(start, start + n))


def _chain(n_chunks=4, start=1000):
    """The request's chunk publishes: prefixes of 1..n chunks inserted one by one, each node with its own GDN (mamba) state."""
    cache, pool, kalloc = T._build()
    toks = _toks(n_chunks * CHUNK, start)
    for k in range(1, n_chunks + 1):
        slot = pool.mamba_allocator.alloc(1)
        n = k * CHUNK
        cache.insert(InsertParams(key=RadixKey(array("q", toks[:n])), value=kalloc.alloc(n), mamba_value=slot.reshape(1)))
    return cache, pool, kalloc, toks


def _node_at(cache, toks, depth):
    for n, _s, e in P.path_nodes(cache, _req("x", toks)):
        if e == depth:
            return n
    raise AssertionError(f"no node ending at {depth}")


def _req(rid, toks, last_node=None, finished=False):
    r = SimpleNamespace(rid=rid, full_untruncated_fill_ids=array("q", toks), extra_key=None, origin_input_ids=list(toks),
                        output_ids=[], last_node=last_node, req_pool_idx=0, to_finish=None, skip_radix_cache_insert=False,
                        kv_spill_state=None, _fin=finished)
    r.finished = lambda r=r: r._fin
    return r


class _Sched:
    """The scheduler surface the purge reads: the tree, the request holders, ``abort_request`` (recorded; a running request gets
    ``FINISH_ABORT`` like the real path)."""

    def __init__(self, tree, chunked=None, running=(), waiting=()):
        from flliper.srt.managers.schedule_batch import FINISH_ABORT

        self._FA = FINISH_ABORT
        self.tree_cache = tree
        self.chunked_req = chunked
        self.running_batch = SimpleNamespace(reqs=list(running))
        self.last_batch = None
        self.waiting_queue = list(waiting)
        self.aborts = []

    def abort_request(self, recv):
        self.aborts.append(recv)
        for r in self.running_batch.reqs:
            if r.rid.startswith(recv.rid):
                r.to_finish = self._FA()


def _match_len(cache, toks):
    return len(cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", toks)))).device_indices)


def _record(rids, start):
    inc = SimpleNamespace(rids=set(rids), kind="expert", why="nan-guard mlp_out layer 43")
    P.collect(inc, [(43, 1.0, "mlp_out", tuple(rids), tuple(start[r] for r in rids))])
    P.note_resolved(inc, now=10.0)


# ------------------------------------------------------------------ the 230bn chain: the twin's match is blocked
def test_230bn_twin_match_on_the_poisoned_chunks_is_blocked_and_the_request_aborted(caplog):
    cache, pool, kalloc, toks = _chain(4)
    twin_toks = toks + _toks(40, 9000)                   # the twin shares the whole prompt and goes on
    assert _match_len(cache, twin_toks) == 4 * CHUNK     # before: the twin matches the poisoned chunks (230bn: 300800 tokens)
    R = _req(R_RID, toks, last_node=_node_at(cache, toks, 4 * CHUNK))
    sched = _Sched(cache, chunked=R)
    _record([R_RID], {R_RID: D0})
    kv_free0, mb_free0 = kalloc.available_size(), pool.mamba_allocator.available_size()
    with caplog.at_level("ERROR"):
        P.scheduler_tick(sched, now=11.0)
    # the twin now stops at the poison depth -- it recomputes from there
    assert _match_len(cache, twin_toks) == D0
    # the poisoned request: aborted through the scheduler's own path, 503 by name, no further insert
    assert [a.rid for a in sched.aborts] == [R_RID]
    fr = sched.aborts[0].finished_reason
    assert fr["type"] == "abort" and int(fr["status_code"]) == 503 and "FORMHP-NAN-PURGE" in fr["message"]
    assert R.skip_radix_cache_insert is True
    # its two poisoned nodes (KV + GDN state) are dropped -- nothing held them
    assert kalloc.available_size() == kv_free0 + 2 * CHUNK
    assert pool.mamba_allocator.available_size() == mb_free0 + 2
    line = next(r.getMessage() for r in caplog.records if "purged rids=" in r.getMessage())
    assert "nodes=2" in line and "tokens=128" in line and f"{R_RID[:8]}@{D0}(hit)" in line and "dropped=2" in line, line
    assert "healthy_tokens_lost=0" in line and "consumers_aborted(twins)=0" in line, line
    assert cache._nan_marks_live == 0
    assert P.pending() and not any("DONE" in r.getMessage() for r in caplog.records)   # the request is not released yet
    R._fin = True                                         # the pending chunked abort landed
    with caplog.at_level("ERROR"):
        P.scheduler_tick(sched, now=12.0)
    assert any("DONE" in r.getMessage() for r in caplog.records) and not P.pending()


def test_without_the_purge_the_twin_matches_the_poisoned_span(monkeypatch):
    """Red form: switch off -> the resolved incident leaves everything (the 230bn HALT path)."""
    monkeypatch.setenv("FLLIPER_FORMHP_NAN_PURGE", "0")
    cache, _pool, _kalloc, toks = _chain(4)
    sched = _Sched(cache, chunked=_req(R_RID, toks))
    _record([R_RID], {R_RID: D0})
    assert not P.pending()
    P.scheduler_tick(sched, now=11.0)
    assert sched.aborts == [] and _match_len(cache, toks + [1]) == 4 * CHUNK


# ------------------------------------------------------------------ healthy nodes / requests survive
def test_nodes_below_the_poison_depth_and_other_branches_survive_and_unrelated_requests_run():
    cache, pool, kalloc, toks = _chain(4)
    other = toks[:CHUNK] + _toks(CHUNK, 5000)           # a sibling branch after the first chunk (another agent)
    slot = pool.mamba_allocator.alloc(1)
    cache.insert(InsertParams(key=RadixKey(array("q", other)), value=kalloc.alloc(len(other)), mamba_value=slot.reshape(1)))
    U = _req("cafe0000aaaa", other, last_node=_node_at(cache, other, 2 * CHUNK))
    R = _req(R_RID, toks)
    sched = _Sched(cache, chunked=R, running=[U])
    _record([R_RID], {R_RID: D0})
    P.scheduler_tick(sched, now=11.0)
    assert [a.rid for a in sched.aborts] == [R_RID]          # the unrelated request is not touched
    assert _match_len(cache, other + [7]) == 2 * CHUNK       # its branch still matches whole
    assert _match_len(cache, toks[:D0] + [7]) == D0          # the clean head of R's path still matches
    assert not any(getattr(n, "_nan_poisoned", False) for n in cache._collect_all_nodes()
                   if n is not cache.root_node and getattr(n, "parent", None) is not None
                   and n.parent.children.get(n.key.child_key(1)) is n)


def test_a_poison_depth_inside_a_node_takes_the_whole_node_and_names_the_healthy_tokens(caplog):
    cache, _pool, _kalloc, toks = _chain(4)
    sched = _Sched(cache, chunked=_req(R_RID, toks))
    _record([R_RID], {R_RID: D0 + 10})                       # pass started inside the third chunk node
    with caplog.at_level("ERROR"):
        P.scheduler_tick(sched, now=11.0)
    assert _match_len(cache, toks + [1]) == D0               # the node holding position D0+10 is gone whole
    line = next(r.getMessage() for r in caplog.records if "purged rids=" in r.getMessage())
    assert "healthy_tokens_lost=10" in line and "nodes=2" in line, line


def test_the_subtree_below_a_poisoned_node_is_purged_too():
    """A branch another request hung below a poisoned node extends the poisoned prefix: marked and dropped with it."""
    cache, pool, kalloc, toks = _chain(3)
    below = toks + _toks(CHUNK, 7000)
    slot = pool.mamba_allocator.alloc(1)
    cache.insert(InsertParams(key=RadixKey(array("q", below)), value=kalloc.alloc(len(below)), mamba_value=slot.reshape(1)))
    alt = toks[:D0 + CHUNK // 2] + _toks(CHUNK, 8000)       # a branch splitting the poisoned third node
    slot = pool.mamba_allocator.alloc(1)
    cache.insert(InsertParams(key=RadixKey(array("q", alt)), value=kalloc.alloc(len(alt)), mamba_value=slot.reshape(1)))
    sched = _Sched(cache, chunked=_req(R_RID, toks))
    _record([R_RID], {R_RID: D0})
    P.scheduler_tick(sched, now=11.0)
    assert _match_len(cache, below + [1]) == D0 and _match_len(cache, alt + [1]) == D0
    assert len(cache._collect_all_nodes()) == 3              # root + the two clean chunk nodes


# ------------------------------------------------------------------ twins: consumer (running) vs waiting
def test_a_running_twin_holding_the_poisoned_nodes_is_aborted_and_the_drop_waits_for_its_release(caplog):
    cache, _pool, kalloc, toks = _chain(4)
    deep = _node_at(cache, toks, 4 * CHUNK)
    cache.inc_lock_ref(deep)                                  # the twin matched the poisoned chunks and holds them
    twin = _req(TWIN, toks + [5], last_node=deep)
    R = _req(R_RID, toks)
    sched = _Sched(cache, chunked=R, running=[twin])
    _record([R_RID], {R_RID: D0})
    kv0 = kalloc.available_size()
    with caplog.at_level("ERROR"):
        P.scheduler_tick(sched, now=11.0)
    assert sorted(a.rid for a in sched.aborts) == sorted([R_RID, TWIN])
    assert twin.skip_radix_cache_insert is True and "FORMHP-NAN-PURGE" in twin.to_finish.message
    assert kalloc.available_size() == kv0                     # held: nothing dropped under the lock
    assert _match_len(cache, toks + [1]) == D0                # but no match reaches the marks
    line = next(r.getMessage() for r in caplog.records if "purged rids=" in r.getMessage())
    assert "consumers_aborted(twins)=1" in line and "held=2" in line and "held_by=" in line, line
    cache.dec_lock_ref(deep, DecLockRefParams())              # the abort lands: the twin releases
    twin._fin = True
    R._fin = True
    with caplog.at_level("ERROR"):
        P.scheduler_tick(sched, now=12.0)
    assert kalloc.available_size() == kv0 + 2 * CHUNK
    assert any("DONE" in r.getMessage() for r in caplog.records) and not P.pending()


def test_a_waiting_twin_is_not_aborted_it_rematches_short():
    cache, _pool, _kalloc, toks = _chain(4)
    waiting_twin = _req(TWIN, toks + [5], last_node=_node_at(cache, toks, 4 * CHUNK))   # a stale match from the last round
    sched = _Sched(cache, chunked=_req(R_RID, toks), waiting=[waiting_twin])
    _record([R_RID], {R_RID: D0})
    P.scheduler_tick(sched, now=11.0)
    assert [a.rid for a in sched.aborts] == [R_RID]
    assert _match_len(cache, waiting_twin.full_untruncated_fill_ids.tolist()) == D0


# ------------------------------------------------------------------ the insert funnel: no adoption of poisoned rows
def test_an_insert_whose_path_meets_a_mark_is_skipped_by_the_funnel(monkeypatch):
    from flliper.srt.mem_cache import common as C

    cache, _pool, _kalloc, toks = _chain(4)
    deep = _node_at(cache, toks, 4 * CHUNK)
    cache.inc_lock_ref(deep)                                  # still held: the marks stay in the tree
    sched = _Sched(cache, chunked=_req(R_RID, toks))
    _record([R_RID], {R_RID: D0})
    P.scheduler_tick(sched, now=11.0)
    assert cache._nan_marks_live == 2
    clean = _req("b0b0b0b0", toks + [3])                       # computed the same span itself (matched only to D0)
    assert C._nan_mark_on_path(clean, cache, 3 * CHUNK) is True
    assert C._nan_mark_on_path(clean, cache, D0) is False      # its insert up to the poison depth meets no mark
    other = _req("c1c1c1c1", _toks(3 * CHUNK, 4000))
    assert C._nan_mark_on_path(other, cache, 3 * CHUNK) is False
    # the funnel takes the no-insert branch for it (the rows stay the request's own; the tree is not touched)
    seen = []
    monkeypatch.setattr(cache, "cache_unfinished_req", lambda req, **kw: seen.append(req))
    clean.extend_range = SimpleNamespace(end=3 * CHUNK)
    clean.req_pool_idx = 0
    C.maybe_cache_unfinished_req(clean, cache, chunked=True)
    assert seen == [] and len(clean.prefix_indices) == 3 * CHUNK
    cache._nan_marks_live = 0                                  # no mark in the tree: the funnel inserts as before
    C.maybe_cache_unfinished_req(clean, cache, chunked=True)
    assert seen == [clean]


def test_an_insert_into_a_mark_is_flagged_and_a_split_keeps_the_mark():
    cache, pool, kalloc, toks = _chain(4)
    third = _node_at(cache, toks, 3 * CHUNK)
    third._nan_poisoned = True
    cache._nan_adopt_hit = False
    alt = toks[:D0 + 8] + _toks(CHUNK, 6000)                  # splits the marked node
    cache.insert(InsertParams(key=RadixKey(array("q", alt)), value=kalloc.alloc(len(alt)),
                              mamba_value=pool.mamba_allocator.alloc(1).reshape(1)))
    assert cache._nan_adopt_hit is True
    upper = _node_at(cache, alt, D0 + 8)
    assert upper is not third and upper._nan_poisoned is True
    cache._nan_match_through = True
    try:
        assert _match_len(cache, toks + [1]) == 4 * CHUNK      # the re-match after an insert walks through
    finally:
        cache._nan_match_through = False
    assert _match_len(cache, toks + [1]) == D0


# ------------------------------------------------------------------ the NaN response side
def _resolving_driver(nr, monkeypatch):
    drv = SimpleNamespace()
    monkeypatch.setattr(nr, "_candidates", lambda d, layer: [(6, 0, 51)])
    monkeypatch.setattr(nr, "_scan_scales", lambda d, layer, c: [(layer, 6, 0, 51, "5090 slot scale non-finite")])

    def _resc(d, inc):
        inc.rescued = [(c[0], c[1]) for c in inc.confirmed]
        return True

    monkeypatch.setattr(nr, "_rescue", _resc)
    return drv


def test_resolved_incident_queues_the_purge_with_the_smallest_extend_start(monkeypatch):
    drv = _resolving_driver(NR, monkeypatch)
    NR.arm(drv)
    assert not NR.kv_l3_blocked()
    NR.note_hit(43, "mlp_out", rids=(R_RID,), starts=(300160,))     # pass 21 read first (lagged)
    assert NR.kv_l3_blocked()                                      # L3 closes at the first hit
    NR.note_hit(43, "mlp_out", rids=(R_RID,), starts=(299840,))     # pass 20
    NR.tick(drv, now=5.0)
    assert P.pending()
    rec = P._ST["records"][0]
    assert rec["rids"] == {R_RID} and rec["start"] == {R_RID: 299840}


def test_hits_of_a_purged_request_are_absorbed_not_a_new_incident(monkeypatch):
    halted = []
    monkeypatch.setattr(NR, "_halt", lambda why: halted.append(why))
    drv = SimpleNamespace()
    NR.arm(drv)
    P._ST["purged"][R_RID] = 100.0
    P._ST["purged"][TWIN] = 100.0          # the twin consumed the poisoned nodes: the purge aborted it as a consumer (s1: ALL rids)
    NR.note_hit(44, "mlp_in", rids=(R_RID, TWIN), starts=(300480, 300160))   # 230bn pass 24, after the purge
    for t in (101.0, 101.5, 104.0, 105.0):
        NR.tick(drv, now=t)
    assert getattr(drv, "_nan_incident", None) is None and halted == [] and P._ST["absorbed"] == 1
    NR.note_hit(44, "mlp_in", rids=("dead0000beef",), starts=(10,))        # an unrelated request: a real incident
    NR.tick(drv, now=106.0)                      # (this bare driver cannot scan: the incident fails at once and halts)
    assert len(halted) == 1 and "rids=dead0000" in halted[0]
    NR._reset_for_tests()
    P._ST["purged"][R_RID] = 100.0
    assert P.absorb([(1, 0.0, "mlp_in", (R_RID,), None)], now=100.0 + P.absorb_s() + 1) != []   # the window closes


def test_the_guard_hit_carries_the_extend_starts():
    import collections

    import torch

    from flliper.srt.layers import nan_guard as G

    class _Ev:
        def query(self):
            return True

    NR.arm(object())
    G._reset_for_tests(True)
    G._ASYNC["q"] = collections.deque([(_Ev(), torch.tensor([False]), "mlp_out", 43, 100, "EXTEND", 320, 300160,
                                        [R_RID], [299840])])
    G._drain()
    assert list(NR._HITS)[-1][3:] == ((R_RID,), (299840,))
    fb = SimpleNamespace(rids=[R_RID, TWIN], extend_prefix_lens_cpu=[299840, 300160])
    assert G._starts_of(fb) is fb.extend_prefix_lens_cpu and G._starts_of(SimpleNamespace()) is None


def test_a_hit_without_a_start_falls_back_to_the_prompt_end(caplog):
    cache, _pool, _kalloc, toks = _chain(4)
    R = _req(R_RID, toks)
    R.origin_input_ids = toks[:3 * CHUNK]                     # a decoding request: its outputs are the poisoned part
    sched = _Sched(cache, running=[R])
    inc = SimpleNamespace(rids={R_RID}, kind="expert", why="w")
    P.collect(inc, [(5, 0.0, "mlp_out", (R_RID,), None)])
    P.note_resolved(inc, now=1.0)
    with caplog.at_level("ERROR"):
        P.scheduler_tick(sched, now=2.0)
    assert _match_len(cache, toks + [1]) == 3 * CHUNK
    assert any(f"{R_RID[:8]}@{3 * CHUNK}(prompt_end)" in r.getMessage() for r in caplog.records)


def test_unresolved_rid_is_named_and_a_tp_tree_refuses(caplog):
    cache, _pool, _kalloc, toks = _chain(2)
    _record(["gone0000"], {"gone0000": 0})
    with caplog.at_level("ERROR"):
        P.scheduler_tick(_Sched(cache), now=1.0)
    assert any("no longer held by the scheduler" in r.getMessage() for r in caplog.records)
    assert _match_len(cache, toks + [1]) == 2 * CHUNK          # nothing located, nothing touched
    P._reset_for_tests()
    cache.tp_world_size = 2
    _record([R_RID], {R_RID: 0})
    with caplog.at_level("ERROR"):
        P.scheduler_tick(_Sched(cache, chunked=_req(R_RID, toks)), now=1.0)
    assert any("refused" in r.getMessage() for r in caplog.records) and not P.pending()


def test_on_line_and_round_tick_gate(caplog, monkeypatch):
    with caplog.at_level("INFO"):
        P.on_line()
    assert any("FORMHP-NAN-PURGE ON" in r.getMessage() for r in caplog.records)
    from flliper.srt import formhp_scheduler_hooks as H

    called = []
    monkeypatch.setattr(P, "scheduler_tick", lambda s: called.append(s))
    monkeypatch.setattr(H, "_TICK_MODS", ())    # the bound body: nothing else runs
    monkeypatch.setattr(H, "_round_tick_bound", lambda self, mods: None)
    s = SimpleNamespace()
    H.round_tick(s)
    assert called == []                          # nothing pending: one truth test
    P._ST["records"].append({"applied": True})
    H.round_tick(s)
    assert called == [s]



def test_rv4_k4_a_hit_without_rids_is_never_absorbed():
    """Review v4 pin (mutant C4): a hit that names no request (a forward without rids) is never explained by a purge."""
    P._ST["purged"]["aaaa0000purged00"] = 100.0
    hits = [(10, 0.0, "mlp_out", (), None)]
    assert P.absorb(list(hits), now=100.5) == hits


def test_v3_h1_a_mixed_hit_is_absorbed_and_its_foreign_request_queued_for_purge():
    """Review v5 h1 (replaces v4 s1): purged rid + a co-batched rid in one hit -> absorbed (no incident without a corrupt expert); the
    co-batched request gets its own queued purge record from its start and is a suspect until it lands."""
    P._ST["purged"]["aaaa0000purged00"] = 100.0
    got = P.absorb([(10, 0.0, "mlp_in", ("aaaa0000purged00", "cccc0000cobatch0"), (5000, 70))], now=100.5)
    assert got == []
    rec = P._ST["records"][-1]
    assert rec["rids"] == {"cccc0000cobatch0"} and rec["start"] == {"cccc0000cobatch0": 70} and not rec["applied"]
    assert P.is_suspect("cccc0000cobatch0", now=100.5)
    P.absorb([(11, 0.0, "mlp_in", ("aaaa0000purged00", "cccc0000cobatch0"), (5000, 70))], now=100.6)
    assert len(P._ST["records"]) == 1                    # queued once
    assert P.absorb([(10, 0.0, "mlp_out", ("dead0000beef0000",), None)], now=100.5) != []   # no purged rid: not absorbed


def test_v3_suspects_are_cleared_when_the_record_is_done():
    P.note_suspect(["cccc0000cobatch0"], now=time.monotonic())
    rec = {"rids": {"cccc0000cobatch0"}, "reqs": [], "t": time.monotonic(), "n": 1, "dropped": 0}
    P._ST["records"].append(rec)
    P._done_check(SimpleNamespace(), rec, time.monotonic(), 0)
    assert not P._ST["records"] and not P.is_suspect("cccc0000cobatch0")


def test_v2_s3_a_suspect_request_inserts_nothing_until_it_expires():
    from flliper.srt.mem_cache import common as C

    NR.arm(SimpleNamespace())
    NR.note_hit(43, "mlp_out", rids=("ffff0000finished",), starts=(128,))
    tree = SimpleNamespace(_nan_marks_live=0)
    assert C._nan_mark_on_path(SimpleNamespace(rid="ffff0000finished"), tree, 256)
    assert not C._nan_mark_on_path(SimpleNamespace(rid="eeee0000other000"), tree, 256)
    assert not P.is_suspect("ffff0000finished", now=time.monotonic() + P.max_s() + 1)



def test_a_same_pass_hit_read_after_resolved_but_before_the_purge_landed_is_absorbed(monkeypatch):
    """formhp-nanlong-1104 v4, 230bu: pass 209 (768 rows, depth 130880) -- L46 hit read lagged, RESOLVED (46,5) / (46,6);
    the SAME pass's L47 hit was read one boundary later, before a round_tick applied the queued purge -> before: a second incident
    (confirmed=0 audited=98) and HALT. Now the queued record's requests absorb it; an unrelated request still opens an incident."""
    halted = []
    monkeypatch.setattr(NR, "_halt", lambda why: halted.append(why))
    drv = _resolving_driver(NR, monkeypatch)
    NR.arm(drv)
    NR.note_hit(46, "mlp_out", rids=(R_RID,), starts=(130112,))
    NR.tick(drv, now=10.0)                                    # RESOLVED: the purge is queued, not applied (no round_tick yet)
    assert P._ST["records"] and not P._ST["records"][0]["applied"] and not P._ST["purged"]
    NR.note_hit(47, "mlp_out", rids=(R_RID,), starts=(130112,))   # the same pass's L47, read lagged
    for t in (10.5, 11.0, 13.0):
        NR.tick(drv, now=t)
    assert getattr(drv, "_nan_incident", None) is None and halted == [] and P._ST["absorbed"] == 1



def test_sollfix_v3_pin_an_old_unfinished_record_gets_no_second_record():
    """Review nanpurge v3 (mutant V3): a rid whose record is older than ``absorb_s`` but not DONE (GAVE-UP phase, held nodes) is NOT
    queued a second time when it shows up again as the co-batched rid of an absorbed hit -- exactly one record per rid."""
    now = 1000.0
    P._ST["purged"]["aaaa0000purged00"] = now
    P._ST["records"].append({"rids": {"dddd0000cobatch0"}, "start": {"dddd0000cobatch0": 64}, "why": "x", "kind": "co-batched",
                             "t": now - P.absorb_s() - 5.0, "applied": True, "paths": [], "marked": [], "reqs": [], "n": 1})
    assert P.absorb([(12, 0.0, "mlp_in", ("aaaa0000purged00", "dddd0000cobatch0"), (300, 128))], now=now) == []
    assert sum(1 for rec in P._ST["records"] if "dddd0000cobatch0" in rec["rids"]) == 1
    assert P.is_suspect("dddd0000cobatch0", now=now)


def test_sollfix_depth_without_starts_is_the_committed_length_minus_the_last_extend():
    """Review nanpurge v3 SOLL: a hit without extend starts -- the poison depth is the committed length minus the last pass's extend
    (never above the prompt end), not the prompt end: a chunk inserted below the prompt end is marked too."""
    chunked = req_with(origin_input_ids=list(range(10000)), kv_committed_len=6000, chunk=(4976, 1024))
    assert P._fallback_depth(chunked) == (4976, "committed-last_extend")
    decode = req_with(origin_input_ids=list(range(500)), kv_committed_len=640, chunk=(499, 1))
    assert P._fallback_depth(decode) == (500, "committed-last_extend")          # capped at the prompt end
    bare = SimpleNamespace(origin_input_ids=list(range(300)))
    assert P._fallback_depth(bare) == (300, "prompt_end")
    taken_back = req_with(origin_input_ids=list(range(300)), kv_committed_len=0, extend_range=None)
    assert P._fallback_depth(taken_back) == (0, "committed-last_extend")         # it holds nothing
    via_prefix = req_with(origin_input_ids=list(range(300)), kv_committed_len=None, prefix_indices=list(range(200)), chunk=(150, 50))
    assert P._fallback_depth(via_prefix) == (150, "committed-last_extend")


# ------------------------------------------------------------------ a step that breaks off
def _gone(*_a):
    raise AttributeError("no such thing")


def _said(caplog, what):
    return sum(what in r.getMessage() for r in caplog.records)


def test_a_step_that_breaks_off_is_not_tried_again_and_the_whole_cache_goes(monkeypatch, caplog):
    """Nobody knows who stands on the wrong rows then: every answer ends, nothing is found, and the cache is emptied once nobody computes. What is found wrong meanwhile goes the same way."""
    cache, pool, kalloc, toks = _chain(4)
    sched, emptied = _Sched(cache, chunked=_req(R_RID, toks), running=[_req("other", _toks(64, 5000))]), []
    sched.is_fully_idle, sched.flush_cache = (lambda: not sched.running_batch.reqs), (lambda: emptied.append(1) or True)
    monkeypatch.setattr(P, "drop", _gone)
    _record([R_RID], {R_RID: D0})
    assert WS.status() == {"on": True, "found": 0, "restart_server": False, "why": "", "disk": "open"}
    with caplog.at_level("ERROR"):
        for k in range(20):
            P.scheduler_tick(sched, now=11.0 + k)
        assert _match_len(cache, toks) == 0 and not emptied and P.pending() and {a.rid for a in sched.aborts} == {R_RID, "other"}
        new = _toks(CHUNK, 7000)
        cache.insert(InsertParams(key=RadixKey(array("q", new)), value=kalloc.alloc(CHUNK), mamba_value=pool.mamba_allocator.alloc(1).reshape(1)))
        assert _match_len(cache, new) == CHUNK
        _record(["late"], {"late": 0})
        P.scheduler_tick(sched, now=40.0)
        assert _match_len(cache, new) == 0 and not emptied
        sched.running_batch.reqs = []
        for k in range(5):
            P.scheduler_tick(sched, now=41.0 + k)
    assert emptied == [1] and not P.pending() and _said(caplog, "FAILED") == 1 == _said(caplog, "the whole cache is empty") and not WS.status()["restart_server"]


def test_where_the_host_cache_knows_its_pages_by_name_it_is_left_as_it_is(monkeypatch, caplog):
    """Emptying the tree would first write into the host cache what is not there yet, marks and all, and what is there stays, under names anybody may ask for."""
    cache, _pool, _kalloc, toks = _chain(4)
    for k, n in enumerate(P._all_nodes(cache)):
        n.hash_value = [f"page{k}"]
    sched = _Sched(cache, chunked=_req(R_RID, toks))
    sched.is_fully_idle, sched.flush_cache = (lambda: True), _gone
    monkeypatch.setattr(P, "_forgets", lambda _tree: lambda names, draft=None: [])
    monkeypatch.setattr(P, "_text_pages", lambda _tree, _req, _d0: ["of the text"])
    _record([R_RID], {R_RID: D0})
    with caplog.at_level("ERROR"):
        with monkeypatch.context() as m:
            m.setattr(P, "drop", _gone)
            P.scheduler_tick(sched, now=11.0)
        assert not P.pending() and _match_len(cache, toks) == 0 and _said(caplog, "RESTART THE SERVER") == 1
        said = WS.status()
        assert said["restart_server"] and "no such thing" in said["why"], "whoever watches the server does not see it"
        _record(["nobody"], {"nobody": 0})                    # (the next finding brings nothing of it back)
        P.scheduler_tick(sched, now=12.0)
    assert _match_len(cache, toks) == 0 and cache._nan_marks_live > 0 and all(P.takes_out([x]) for x in ("page0", "page3", "of the text")) and not P.takes_out(["somebody else's"])


def test_whoever_watches_the_server_sees_every_way_something_wrong_stays(monkeypatch):
    """A node nobody lets go of, a group of ranks whose tree nobody touches, and a server that takes nothing out."""
    cache, _pool, _kalloc, toks = _chain(2)
    R = _req(R_RID, toks, last_node=_node_at(cache, toks, 2 * CHUNK))
    cache.inc_lock_ref(R.last_node)
    sched = _Sched(cache, running=[R])
    _record([R_RID], {R_RID: 0})
    P.scheduler_tick(sched, now=11.0)
    assert P.pending() and not WS.status()["restart_server"]
    P.scheduler_tick(sched, now=11.0 + P.max_s())
    assert not P.pending() and WS.status()["restart_server"] and "still held" in WS.status()["why"]
    P._reset_for_tests()
    _record(["x"], {"x": 0})
    P.scheduler_tick(_Sched(SimpleNamespace(root_node=object(), tp_world_size=3)), now=11.0)
    assert WS.status()["restart_server"] and "still found" in WS.status()["why"]
    P._reset_for_tests()
    monkeypatch.setenv("FLLIPER_FORMHP_NAN_PURGE", "0")
    late = req_with(rid="late", origin_input_ids=array("q", toks), output_ids=[], extra_key=None, finished_reason=object())
    WS._end(sched, WS.Found(0.0, "a tally", 5, 1, {0}, WS.Entry(5, 0.0, (WS.Who(late),), (1,), 0), lambda *_a, **_k: None))
    assert WS.status()["restart_server"] and "FLLIPER_FORMHP_NAN_PURGE=0" in WS.status()["why"]
    WS.reset_for_tests()
