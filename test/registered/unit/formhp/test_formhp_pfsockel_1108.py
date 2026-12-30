# SPDX-License-Identifier: Apache-2.0
"""formhp-pfsockel-1108: the Form B host's prefill-pass scheduler lead (FORMHP-PFGAP sched_ms ~72 ms mean) -- its two readings checked.

Read (A) ``sched_ms`` by reqs 1 -> 69 ms, 2 -> 251 ms, 3 -> 513 ms as "a match per waiting request"
(super-linear) and (B) ``other_ms`` ~25 ms p50 as "gloo-MIN collectives per pass + an empty ack scan". Pinned here, CPU only, plain
pytest, never -n:

* the PFGAP line now counts per pass: radix matches (match_n / match_ms), the detached host's collectives (collectives_n /
  coll_skipped), the HiCache reduces that really ran (hc_ar_n), the check_hicache_events wall (hc_ms), the skipped empty ack scans;
* SOLO COLLECTIVE SKIP: on a single-rank gloo group the identity collectives are answered without gloo (counted), a multi-rank
  group still raises, another backend still runs, switch off = gloo as before;
* ACK EMPTY SKIP: writing_check / loading_check on an empty queue return the scan's result without the scan;
* the micro-benchmark: the per-pass planning work of 1 / 2 / 3 / 6 waiting requests (2n + 1 radix matches -- calc_priority over
  the queue, the head match, the adder's init_next_round_input -- plus uncached_rows and the pass forecasts): the CALL counts are
  exactly linear, the times are printed (documented, not bounded);
* the collective-per-request mutant: a pass that issues one collective per request is caught (red), the real pass is constant.
"""

from __future__ import annotations

import os
import time
import types
from array import array
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_detach as d  # noqa: E402
from flliper.srt import formhp_pfgap as G  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


def _batch(rows=64, reqs=()):
    fm = types.SimpleNamespace(is_extend=lambda: True)
    return types.SimpleNamespace(forward_mode=fm, reqs=list(reqs), extend_num_tokens=rows)


def _fake_dist(sizes, backend="gloo"):
    fd = SimpleNamespace(group=SimpleNamespace(WORLD="WORLD"), ran=[])
    fd.get_world_size = lambda group=None: sizes[group]
    fd.get_backend = lambda group=None: backend

    def ar(t, op=None, group=None, async_op=False):
        fd.ran.append(("all_reduce", group))
        return "work" if async_op else None

    fd.all_reduce = ar
    fd.broadcast = lambda t, src=0, group=None, async_op=False: fd.ran.append(("broadcast", group))
    fd.barrier = lambda group=None, async_op=False, device_ids=None: fd.ran.append(("barrier", group))
    fd.all_gather_object = lambda out, obj, group=None: fd.ran.append(("all_gather_object", group))
    return fd


def _guard(fd, poisoned=("old",)):
    g = d.DetachedCollectiveGuard(list(poisoned), dist=fd)
    g.poisoned_ids = {id(p) for p in poisoned}
    g._is_pg = lambda obj: obj in ("old", "own", "twin", "twin2")  # strings stand in for ProcessGroups
    return g.install()


# ----------------------------------------------------------------------------- (B) solo collective skip
def test_solo_skip_answers_single_rank_gloo_identity_and_counts(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_SOLO_COLL_SKIP", raising=False)
    fd = _fake_dist({"old": 3, "own": 3, "twin": 1})
    g = _guard(fd)
    try:
        assert g.solo_skip is True
        t = torch.full((3,), 7.0)
        assert fd.all_reduce(t, group="twin") is None and t.tolist() == [7.0, 7.0, 7.0]
        w = fd.all_reduce(t, None, "twin", True)  # positional async_op
        assert w.is_completed() and w.wait() and w.get_future().done()
        fd.broadcast(t, 0, group="twin")
        fd.barrier(group="twin")
        assert fd.ran == []  # nothing entered gloo
        fd.all_gather_object([None], {"x": 1}, group="twin")  # not an identity op: runs
        assert fd.ran == [("all_gather_object", "twin")]
        assert (g.calls, g.skipped) == (5, 4) and d.collective_counts() == (5, 4)
        assert g.by_name == {"all_reduce": 2, "broadcast": 1, "barrier": 1, "all_gather_object": 1}
        # rank agreement: a multi-rank group (old or own) and WORLD still raise -- the skip never answers for a peer
        for grp, why in (("old", "pre-detach"), ("own", "3-rank group"), (None, "WORLD")):
            with pytest.raises(d.FormhpDetachedCollective, match=why):
                fd.all_reduce(t, group=grp)
        assert g.skipped == 4
    finally:
        g.uninstall()
    assert d.collective_counts() is None


def test_solo_skip_off_and_other_backends_run(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SOLO_COLL_SKIP", "0")
    fd = _fake_dist({"old": 3, "twin": 1})
    g = _guard(fd)
    try:
        assert g.solo_skip is False
        assert fd.all_reduce(torch.ones(1), group="twin") is None and fd.ran == [("all_reduce", "twin")]
        assert (g.calls, g.skipped) == (1, 0)
    finally:
        g.uninstall()
    monkeypatch.delenv("FLLIPER_FORMHP_SOLO_COLL_SKIP", raising=False)
    fd = _fake_dist({"old": 3, "twin": 1}, backend="nccl")  # a one-rank NCCL group orders streams: never answered here
    g = _guard(fd)
    try:
        assert fd.all_reduce(torch.ones(1), group="twin", async_op=True) == "work"
        assert g.skipped == 0
    finally:
        g.uninstall()


# ----------------------------------------------------------------------------- (B) ack empty skip
def _tree(write_q, load_q):
    from flliper.srt.mem_cache import unified_radix_cache as U

    scans = []
    cc = SimpleNamespace(ack_write_queue=write_q, ack_load_queue=load_q)
    tree = SimpleNamespace(cache_controller=cc, ongoing_write_through={},
                           _count_ready_acks=lambda q, label: scans.append(label) or 0)
    return U, tree, scans


def test_ack_empty_skip_same_result_without_the_scan(monkeypatch):
    from flliper.srt.mem_cache import unified_radix_cache as U

    monkeypatch.setitem(U._ACK_SKIP, "on", None)
    monkeypatch.delenv("FLLIPER_FORMHP_ACK_EMPTY_SKIP", raising=False)
    U, tree, scans = _tree([], [])
    w0, l0 = U._ACK_SKIP["write"], U._ACK_SKIP["load"]
    U.UnifiedRadixCache.writing_check(tree)
    U.UnifiedRadixCache.loading_check(tree)
    assert scans == [] and (U._ACK_SKIP["write"] - w0, U._ACK_SKIP["load"] - l0) == (1, 1)
    # a queued ack: the scan runs as before (0 ready -> nothing popped)
    U, tree, scans = _tree([("s", "f", [1])], [("s", "f", [2])])
    U.UnifiedRadixCache.writing_check(tree)
    U.UnifiedRadixCache.loading_check(tree)
    assert scans == ["writing_check", "loading_check"]
    assert len(tree.cache_controller.ack_write_queue) == 1 and len(tree.cache_controller.ack_load_queue) == 1


def test_ack_empty_skip_off_scans_as_before(monkeypatch):
    from flliper.srt.mem_cache import unified_radix_cache as U

    monkeypatch.setitem(U._ACK_SKIP, "on", None)
    monkeypatch.setenv("FLLIPER_FORMHP_ACK_EMPTY_SKIP", "0")
    U, tree, scans = _tree([], [])
    U.UnifiedRadixCache.writing_check(tree)
    U.UnifiedRadixCache.loading_check(tree)
    assert scans == ["writing_check", "loading_check"]


# ----------------------------------------------------------------------------- the PFGAP line
def test_match_clock_counts_every_match_also_a_raising_one():
    from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    n0 = G._MATCH[0]
    ok = SimpleNamespace(_match_prefix_body=lambda p: "result")
    assert UnifiedRadixCache.match_prefix(ok, None) == "result"

    def boom(p):
        raise RuntimeError("x")

    with pytest.raises(RuntimeError):
        UnifiedRadixCache.match_prefix(SimpleNamespace(_match_prefix_body=boom), None)
    assert G._MATCH[0] - n0 == 2


def test_pfgap_line_carries_the_pass_counters(monkeypatch):
    from flliper.srt.managers.scheduler_components import host_round_cost as H
    from flliper.srt.mem_cache import unified_radix_cache as U

    monkeypatch.delenv("FLLIPER_FORMHP_PFGAP", raising=False)
    monkeypatch.setitem(G._P, "said_on", False)
    logged = []
    monkeypatch.setattr(G.logger, "info", lambda msg, *a: logged.append(msg % a if a else msg))
    fd = _fake_dist({"old": 3, "twin": 1})
    g = _guard(fd)
    try:
        G.begin()
        for _ in range(3):
            G.match_done(time.perf_counter())
        fd.all_reduce(torch.ones(1), group="twin")
        fd.all_gather_object([None], 1, group="twin")
        monkeypatch.setattr(H.COUNTERS, "ar_n", H.COUNTERS.ar_n + 1)
        monkeypatch.setitem(U._ACK_SKIP, "write", U._ACK_SKIP["write"] + 2)
        sched = SimpleNamespace(chunked_req=None, waiting_queue=[1, 2, 3, 4])
        line = G.emit(sched, _batch(reqs=[SimpleNamespace(rid="r1")]), 47.0)
    finally:
        g.uninstall()
    assert line is not None
    assert "waiting=4 match_n=3 match_ms=" in line
    assert "collectives_n=2 coll_skipped=1 hc_ar_n=1 hc_ms=0.0 ack_skip=2" in line
    on = [m for m in logged if "FORMHP-PFGAP ON" in m]
    assert len(on) == 1 and "FLLIPER_FORMHP_SOLO_COLL_SKIP=1" in on[0] and "FLLIPER_FORMHP_ACK_EMPTY_SKIP=1" in on[0]
    # without a guard (not the detached host): '-' -- never a zero that was not counted
    G.begin()
    line = G.emit(SimpleNamespace(chunked_req=None, waiting_queue=[]), _batch(), 5.0)
    assert "collectives_n=- coll_skipped=-" in line and "match_n=0" in line


# ----------------------------------------------------------------------------- (A) micro-benchmark: the per-pass work by request count
PROMPT = 16384
SHARED = 8192
TURN = 512


def _tree_with_turns(n_agents=6):
    """A simulated radix tree shaped like the agents' load: one shared system prefix, per agent a growing conversation inserted
    turn by turn (every turn splits a node -- the many-small-nodes walk of the production tree)."""
    from flliper.srt.mem_cache.base_prefix_cache import InsertParams
    from flliper.srt.mem_cache.radix_cache import RadixCache, RadixKey

    tree = RadixCache.create_simulated()
    g = torch.Generator().manual_seed(1108)
    shared = torch.randint(10, 150000, (SHARED,), generator=g).tolist()
    prompts = []
    for a in range(n_agents):
        own = torch.randint(10, 150000, (PROMPT - SHARED,), generator=g).tolist()
        full = shared + own
        for end in range(SHARED + TURN, PROMPT + 1, TURN):
            ids = array("q", full[:end])
            tree.insert(InsertParams(key=RadixKey(token_ids=ids, extra_key=None), value=torch.empty(len(ids), dtype=torch.bool)))
        prompts.append(full + [11] * 300)  # the new turn: 300 uncached tokens behind the cached conversation
    return tree, prompts


def _plan_pass(tree, waiting, calls, issue=None):
    """One prefill pass's per-request planning, the scheduler's order: calc_priority matches EVERY waiting request, the head match,
    the room sum (uncached_rows per seatable request) and the pass forecasts, then the adder's init_next_round_input match."""
    from flliper.srt import formhp_scheduler_hooks as Hk
    from flliper.srt.formhp_chunk_fit import uncached_rows
    from flliper.srt.mem_cache.base_prefix_cache import MatchPrefixParams
    from flliper.srt.mem_cache.radix_cache import RadixKey

    def match(req):
        calls["match"] += 1
        r = tree.match_prefix(MatchPrefixParams(key=RadixKey(token_ids=req.key, extra_key=None)))
        req.prefix_indices = r.device_indices
        if issue is not None:
            issue()

    for r in waiting:            # calc_priority (FCFS + fast match / LPM: the whole queue)
        match(r)
    match(waiting[0])            # the head match before the reduce (scheduler.py _apply_uniform_head_order inputs)
    rem_sum = 0
    for r in waiting:            # the room for the sum (formhp_scheduler_hooks.chunk_fit_width)
        calls["uncached"] += 1
        rem_sum += uncached_rows(r)
    sched = SimpleNamespace(chunked_req=None, waiting_queue=waiting, running_batch=None,
                            get_num_allocatable_reqs=lambda bs: 64)
    first, more = Hk.pass_shape_forecast(sched)
    behind = Hk.pass_more_rows(sched)
    staging = Hk.pass_staging_forecast(sched)
    for r in waiting:            # the adder: init_next_round_input per request
        match(r)
    return rem_sum, first, more, behind, staging


def _reqs(prompts, n):
    out = []
    for i in range(n):
        p = prompts[i]
        out.append(SimpleNamespace(rid=f"r{i}", origin_input_ids=p, output_ids=[], key=array("q", p), prefix_indices=[],
                                   host_hit_length=0, num_matched_prefix_tokens=0))
    return out


def test_microbenchmark_per_pass_work_is_linear_in_requests(capsys):
    tree, prompts = _tree_with_turns()
    rows = []
    for n in (1, 2, 3, 6):
        waiting = _reqs(prompts, n)
        calls = {"match": 0, "uncached": 0}
        _plan_pass(tree, waiting, calls)  # warm
        calls = {"match": 0, "uncached": 0}
        reps = 20
        t0 = time.perf_counter()
        for _ in range(reps):
            rem_sum, first, more, behind, staging = _plan_pass(tree, waiting, calls)
        ms = (time.perf_counter() - t0) * 1e3 / reps
        # the planning saw the right shape: every request has its 300 new rows, the prefix came from the tree
        assert rem_sum == 300 * n and first == 300 and more == (n >= 2) and behind == [300] * (n - 1)
        assert len(staging) == n and all(int(len(r.prefix_indices)) == PROMPT for r in waiting)
        # exactly linear work: 2n + 1 matches (calc_priority, head, adder) and n uncached_rows per pass
        assert calls == {"match": (2 * n + 1) * reps, "uncached": n * reps}
        rows.append((n, ms, ms / n))
    print("\nFORMHP-PFSOCKEL-BENCH reqs ms_per_pass ms_per_req (simulated radix tree, 16k-token prompts, 32 turns each)")
    for n, ms, per in rows:
        print(f"FORMHP-PFSOCKEL-BENCH reqs={n} ms_per_pass={ms:.2f} ms_per_req={per:.2f}")
    # documented, not bounded: the per-request cost of 6 requests against 1 (O(n^2) would show ~6x)
    print(f"FORMHP-PFSOCKEL-BENCH per_req_ratio_6_vs_1={rows[-1][2] / rows[0][2]:.2f}")


# ----------------------------------------------------------------------------- (A/B) the collective-per-request mutant
def _collectives_per_pass(mutant: bool):
    fd = _fake_dist({"old": 3, "twin": 1})
    g = _guard(fd)
    tree, prompts = _tree_with_turns(n_agents=3)
    out = {}
    try:
        issue = (lambda: fd.all_reduce(torch.zeros(1), group="twin")) if mutant else None
        for n in (1, 2, 3):
            c0 = g.calls
            _plan_pass(tree, _reqs(prompts, n), {"match": 0, "uncached": 0}, issue=issue)
            out[n] = g.calls - c0
    finally:
        g.uninstall()
    return out


def _constant(counts) -> bool:
    return len(set(counts.values())) == 1


def test_no_collective_per_request_in_the_pass():
    counts = _collectives_per_pass(mutant=False)
    assert _constant(counts), counts


def test_mutant_collective_per_request_is_caught():
    counts = _collectives_per_pass(mutant=True)
    assert not _constant(counts), counts  # the mutant (one collective per match) turns the constant-count check red
    assert counts == {1: 3, 2: 5, 3: 7}


# ----------------------------------------------------------------------------- rank agreement on real processes (3 gloo ranks)
def test_processes_solo_skip_keeps_the_world_in_lockstep(tmp_path):
    """Host + two detached peers on a real gloo world (the detach kit): the host's one-rank twin collectives are answered without
    gloo (identity, counted), the old 3-rank group still raises, the peers serve and exit on the host's shutdown -- no rank waits on
    a collective the skip answered. The price of one gloo one-rank collective is printed against the skip."""
    from test_formhp_peer_detach_t1025 import _run_procs

    res, codes = _run_procs("shutdown", tmp_path)
    h = res[0]
    sk = h["solo_skip"]
    assert sk["backend"] == "gloo" and sk["values"] == [3.0, 3.0, 3.0, 3.0]
    assert sk["calls"] == 401 and sk["skipped"] == 401  # 200 x (all_reduce + barrier) + one async all_reduce
    assert "pre-detach multi-rank group" in h["guard"] and "default WORLD group" in h["guard_world"]
    assert h["twin_pg_all_reduce"] == [1.0, 1.0] and h["peer_states_final"] == [d.STATE_EXITED, d.STATE_EXITED]
    assert codes == [0, 0, 0]
    print(f"\nFORMHP-PFSOCKEL-BENCH one-rank gloo collective us={sk['us_gloo']:.1f} skipped us={sk['us_skip']:.2f}")
