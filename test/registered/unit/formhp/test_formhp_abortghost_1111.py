# SPDX-License-Identifier: Apache-2.0
"""formhp-abortghost-1111 (Prefill-V100-Kopplung, decision 11.11.): an abort removes the request from the waiting
queue AT ONCE, frees its seat and its KV, and ends a running chunk at the next safe boundary -- on every rank alike.

Background (int9 boot d78f04f825, log ..._1111_065038.D.log): 15-25 requests waited while ~10 agents sent. The question was
whether aborted requests are ghosts that keep being prefilled. The log answer is NO: 573 "#801 ABORT RECEIVED" lines
(517 distinct rids, 0 deferred), and a prefix-aware scan over EVERY rid-bearing line shape finds 0 aborted rids with a later
prefill / admit / LOADBACK line. The queue drops after each abort burst. The waiting depth is the loadback_no_room +
STARVE-GUARD capacity wedge (running>0, so H1's STUCK-HEAD never fires), not ghosts. These tests PIN the cleanup invariant so
a regression cannot re-introduce a ghost:

* a waiting request is popped from waiting_queue and echoed to the tokenizer (the front drops its state);
* a request that holds a mamba slot has its KV/seat released through release_kv_cache (which calls formhp_seats.note_request_end);
* a RETRACTED waiting request is NOT released a second time (retract already ran release_kv_cache -- a double free would be a
  CUDA illegal access);
* a running request is finished with FINISH_ABORT (its seat frees at the next safe boundary via the finish path);
* abort_all clears the whole waiting queue.

Mutant: skip the waiting-queue pop -> the queue-empty tests go red.
"""
from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt.managers import scheduler as S  # noqa: E402
from flliper.srt.disaggregation.utils import DisaggregationMode  # noqa: E402
from flliper.srt.managers.schedule_batch import FINISH_ABORT  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _Req(types.SimpleNamespace):
    # the running-batch abort builds a SET of reqs (scheduler.py:26337): identity hash/eq, like a real Req object
    __hash__ = object.__hash__
    __eq__ = object.__eq__


def _req(rid, *, req_pool_idx=None, mamba_pool_idx=None, is_retracted=False):
    r = _Req(
        rid=rid,
        req_pool_idx=req_pool_idx,
        mamba_pool_idx=mamba_pool_idx,
        kv_spill_state=None,
        is_retracted=is_retracted,
        to_finish=None,
        finished_reason=None,
        pending_bootstrap=False,
        time_stats=None,
    )
    r.finished = lambda: r.to_finish is not None or r.finished_reason is not None
    return r


def _sched(waiting, running=None):
    echoed = []
    s = types.SimpleNamespace(
        waiting_queue=list(waiting),
        chunked_req=None,
        anchor_tails=[],
        ps=types.SimpleNamespace(pp_size=1, pp_rank=0),
        disaggregation_mode=DisaggregationMode.NULL,
        enable_hicache_storage=False,
        tree_cache=object(),
        running_batch=types.SimpleNamespace(reqs=list(running)) if running is not None else None,
        last_batch=None,
        kv_session_offload=None,
        grammar_manager=types.SimpleNamespace(abort_requests=lambda recv_req: None),
        ipc_channels=types.SimpleNamespace(
            send_to_tokenizer=types.SimpleNamespace(send_output=lambda out, req: echoed.append(out.rid))
        ),
        # the two park cleanups are exercised by their own suites; here they are no-ops so the waiting-queue path is isolated
        _pdflip_abort_dormant_hold=lambda recv_req: 0,
        _pdflip_d_park_abort=lambda recv_req: 0,
    )
    return s, echoed


@pytest.fixture(autouse=True)
def _stub_side_effects(monkeypatch):
    # bookkeeping helpers with their own suites: neutralise so the test isolates the waiting-queue / running cleanup
    monkeypatch.setattr(S.pdflip_store_told, "forget_left_queue", lambda *a, **k: None)
    monkeypatch.setattr(S._lanes_p, "forget_aborted_told", lambda *a, **k: None)
    yield


def _abort(s, rid, abort_all=False):
    recv = types.SimpleNamespace(rid=rid, abort_all=abort_all, finished_reason=None)
    S.Scheduler._abort_request_now(s, recv)


def test_a_waiting_request_is_popped_and_echoed(monkeypatch):
    released = []
    monkeypatch.setattr(S, "release_kv_cache", lambda req, tc, is_insert=True: released.append(req.rid))
    r = _req("rid-wait")
    s, echoed = _sched([r])
    _abort(s, "rid-wait")
    assert s.waiting_queue == []                 # the ghost invariant: nothing left behind
    assert echoed == ["rid-wait"]                # the front is told, so it drops its rid_to_state
    assert released == []                        # a fresh waiting request holds no KV/seat: nothing to release


def test_a_retracted_waiting_request_is_not_double_released(monkeypatch):
    # retract already ran release_kv_cache (schedule_batch.retract_decode) and reset_for_retract left req_pool_idx set but
    # mamba_pool_idx None. The abort must pop it WITHOUT a second release (a double free of the req row is a CUDA illegal access).
    released = []
    monkeypatch.setattr(S, "release_kv_cache", lambda req, tc, is_insert=True: released.append(req.rid))
    r = _req("rid-retracted", req_pool_idx=7, mamba_pool_idx=None, is_retracted=True)
    s, echoed = _sched([r])
    _abort(s, "rid-retracted")
    assert s.waiting_queue == []
    assert echoed == ["rid-retracted"]
    assert released == []                        # no second release: retract already freed it


def test_a_mamba_waiting_request_frees_kv_and_seat(monkeypatch):
    released = []
    monkeypatch.setattr(S, "release_kv_cache", lambda req, tc, is_insert=True: released.append((req.rid, is_insert)))
    r = _req("rid-mamba", mamba_pool_idx=object())
    s, echoed = _sched([r])
    _abort(s, "rid-mamba")
    assert s.waiting_queue == []
    assert released == [("rid-mamba", False)]    # the mamba branch releases with is_insert=False (an abort is not cached)


def test_the_seat_shrink_is_reached_through_the_real_release(monkeypatch):
    # end-to-end "Sitz frei": the waiting-abort mamba branch calls the REAL release_kv_cache, whose first act is
    # formhp_seats.note_request_end (the seat runtime shrinks at the next iteration). Pin that the seat note fires.
    from flliper.srt import formhp_seats as FSEATS
    from flliper.srt.mem_cache import common as MC

    noted = []
    monkeypatch.setattr(FSEATS, "note_request_end", lambda req=None: noted.append(getattr(req, "rid", None)))
    freed = []
    fake_mamba = types.SimpleNamespace(unsqueeze=lambda dim: "idx")
    tree = types.SimpleNamespace(
        supports_mamba=lambda: True,
        req_to_token_pool=types.SimpleNamespace(
            mamba_allocator=types.SimpleNamespace(free=lambda idx: freed.append(idx))
        ),
    )
    r = _req("rid-seat", req_pool_idx=None, mamba_pool_idx=fake_mamba)
    s, echoed = _sched([r])
    s.tree_cache = tree
    _abort(s, "rid-seat")
    assert s.waiting_queue == []
    assert noted == ["rid-seat"]                 # the seat was noted free
    assert freed == ["idx"]                      # the mamba slot was freed


def test_a_running_request_is_finished_with_abort_at_the_safe_boundary(monkeypatch):
    monkeypatch.setattr(S, "release_kv_cache", lambda req, tc, is_insert=True: None)
    r = _req("rid-run")
    s, _ = _sched([], running=[r])
    _abort(s, "rid-run")
    assert isinstance(r.to_finish, FINISH_ABORT)  # the finish path frees its seat/KV at the next safe boundary


def test_abort_all_clears_the_whole_waiting_queue(monkeypatch):
    monkeypatch.setattr(S, "release_kv_cache", lambda req, tc, is_insert=True: None)
    s, echoed = _sched([_req("a"), _req("b"), _req("c")])
    _abort(s, "", abort_all=True)
    assert s.waiting_queue == []
    assert sorted(echoed) == ["a", "b", "c"]


def test_only_the_named_rid_leaves_the_queue(monkeypatch):
    monkeypatch.setattr(S, "release_kv_cache", lambda req, tc, is_insert=True: None)
    keep = _req("rid-keep")
    s, echoed = _sched([_req("rid-gone"), keep])
    _abort(s, "rid-gone")
    assert s.waiting_queue == [keep]
    assert echoed == ["rid-gone"]
