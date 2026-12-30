# SPDX-License-Identifier: Apache-2.0
"""An abort in a P group of several cards: every stage takes the same request out, and no other one.

* The first stage says with the abort whether it ever admitted the request (``pdflip_pp0_admitted``). If not, it has popped it at receipt, and so does every other stage, also where a told of an earlier list stands there. Held
  instead, the request stayed in the queue of a stage that gets no frames; when the front sent the next instance under the same id, one pass took the id twice, and the group died (SCHEDULER_RULES v2 R11: one stage decides).
* The front numbers its requests, and an abort hit whatever begins with its id: the one of request 2 took 20 to 29 with it (``pdflip/abort_match``).

Through the real entry (``Scheduler.abort_request``, ``pp_abort.hold_waiting_abort``, ``_abort_request_now``) on a stand-in for a stage, with the real stamp of the first one."""
from __future__ import annotations

import os
import types
import unittest.mock as mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt.managers import scheduler as SC  # noqa: E402
from flliper.srt.managers.io_struct import AbortReq  # noqa: E402
from flliper.srt.pdflip import abort_match, p_row_authority, pp_abort  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

S = SC.Scheduler
RID = "pdflip-0-28"
PP = 3
DUAL_P_ENV = {"FLLIPER_PDFLIP_DUAL_LAYOUT": "1", "FLLIPER_PDFLIP_GROUP": "P", "FLLIPER_PDFLIP_DUAL_P_KV_MAX_TOKENS": "196608",
              # the stamp is under test, not the two nets below it
              "FLLIPER_PDFLIP_DUAL_LATER_TOLD_DROP": "0", "FLLIPER_PDFLIP_DUAL_POP_KEEPS_TWIN": "0"}


class _FReq(types.SimpleNamespace):
    __hash__ = object.__hash__
    __eq__ = object.__eq__


def _freq(rid=RID):
    return _FReq(
        rid=rid, to_finish=None, finished_reason=None, mamba_pool_idx=None,
        req_pool_idx=None, is_retracted=False, kv_committed_freed=True, finished=lambda: False,
        time_stats=types.SimpleNamespace(trace_ctx=types.SimpleNamespace(abort=lambda **k: None)),
    )


def _stage(monkeypatch, pp_rank):
    monkeypatch.setattr(SC, "prepare_abort", lambda req, why: setattr(req, "aborted_why", why))
    monkeypatch.setattr(SC, "release_kv_cache", lambda *a, **k: None)
    monkeypatch.setattr(p_row_authority, "applies", lambda s: True)
    sent = []
    st = types.SimpleNamespace(
        ps=types.SimpleNamespace(pp_rank=pp_rank, pp_size=PP, tp_size=1),
        chunked_req=None, _pending_chunked_abort_req=None, _pending_chunked_abort_delay=0,
        _pp_scheduled_extents=lambda: None, _791c_pp0_drained=False,
        waiting_queue=[], running_mbs=[None] * PP, mbs=[None] * PP,
        running_batch=None, last_batch=None, kv_session_offload=None,
        disaggregation_mode=None, enable_hicache_storage=False,
        grammar_manager=types.SimpleNamespace(abort_requests=lambda r: None),
        _pdflip_abort_dormant_hold=lambda r: 0, _pdflip_d_park_abort=lambda r: 0,
        tree_cache=types.SimpleNamespace(supports_mamba=lambda: False),
        ipc_channels=types.SimpleNamespace(send_to_tokenizer=types.SimpleNamespace(
            send_output=lambda obj, r: sent.append(obj.rid))),
        pp_group=object(), _pp_row_chain_owed=False, _pp_flip_epoch=lambda: 1,
        _pdflip_store_told_armed=True, _pdflip_store_told={}, _pdflip_store_held={},
        _pdflip_force_waiting_abort=set(), sent=sent,
    )
    st._abort_request_now = lambda r: S._abort_request_now(st, r)
    st._pdflip_resolve_waiting_aborts = (
        lambda pp0_drained=False: S._pdflip_resolve_waiting_aborts(st, pp0_drained=pp0_drained)
        if hasattr(S, "_pdflip_resolve_waiting_aborts") else 0)
    st.process_pending_chunked_abort = lambda: S.process_pending_chunked_abort(st)
    return st


@pytest.fixture
def dual_p_env():
    with mock.patch.dict(os.environ, DUAL_P_ENV):
        yield


def _specimen(monkeypatch, stamp):
    """PP0 reads the abort of a request that was granted and told on the wire: not admitted -> stamp False, admitted in a launched frame -> True, no stamp -> None. The last stage still queues the first
    instance and holds its told from that EARLIER list."""
    pp0 = _stage(monkeypatch, 0)
    if stamp is True:
        pp0._pp_launched_batches = {1: types.SimpleNamespace(reqs=[_freq()])}
    fol = _stage(monkeypatch, 2)
    inst1 = _freq()
    fol.waiting_queue = [inst1]
    fol._pdflip_store_told[RID] = 36352
    abort = AbortReq(rid=RID)
    wire = pp_abort.pp0_stamp_aborts(pp0, [abort]) if stamp is not None else [abort]
    assert wire[0].pdflip_pp0_admitted is stamp
    S.abort_request(fol, wire[0])
    return fol, inst1


def _resume(fol):
    """The front sends the next instance under the SAME rid, with a told of its own; PP0's next frames name the rid (for the second one); the follower's step of every pass runs."""
    inst2 = _freq()
    fol.waiting_queue.append(inst2)
    fol._pdflip_store_told[RID] = 36352
    fol._pp_scheduled_extents = lambda: {RID: (36352, 1024)}
    S._pdflip_process_waiting_aborts(fol)
    return inst2


def test_what_pp0_never_admitted_goes_at_receipt_on_every_stage(monkeypatch, dual_p_env):
    """RED before: held here, and the rid stood twice in the queue once the front sent it again."""
    fol, inst1 = _specimen(monkeypatch, False)
    assert inst1 not in fol.waiting_queue
    assert not getattr(fol, "_pdflip_pending_waiting_aborts", None)
    assert not getattr(fol, pp_abort.HELD_ATTR, None)
    inst2 = _resume(fol)
    assert [r for r in fol.waiting_queue if r.rid == RID] == [inst2], "exactly the new instance"
    assert inst2.to_finish is None


def test_what_pp0_admitted_waits_for_its_plan(monkeypatch, dual_p_env):
    fol, inst1 = _specimen(monkeypatch, True)
    assert fol.waiting_queue == [inst1]
    assert RID in (getattr(fol, pp_abort.HELD_ATTR, None) or {})
    assert not getattr(fol, "_pdflip_pending_waiting_aborts", None), "K14, not #1180-W"


def test_an_abort_without_a_stamp_is_held_as_before(monkeypatch, dual_p_env):
    fol, inst1 = _specimen(monkeypatch, None)
    assert fol.waiting_queue == [inst1]
    assert sorted(fol._pdflip_pending_waiting_aborts) == [RID]
    assert not getattr(fol, pp_abort.HELD_ATTR, None)


# ------------------------------------------------- one rule for the id of an abort


@pytest.fixture
def exact_default(monkeypatch):
    monkeypatch.delenv(abort_match.ENV, raising=False)
    abort_match._reset_for_tests()
    yield
    abort_match._reset_for_tests()


def test_the_rule(exact_default):
    assert abort_match.rid_hit("pdflip-0-2", "pdflip-0-2")
    assert not abort_match.rid_hit("pdflip-0-20", "pdflip-0-2")
    assert not abort_match.rid_hit("pdflip-0-200", "pdflip-0-2")
    assert abort_match.rid_hit("pdflip-0-2_1", "pdflip-0-2"), "n>1 child rid (io_struct _normalize_rid)"
    assert not abort_match.rid_hit("pdflip-0-3", "pdflip-0-2")
    assert abort_match.rid_hit("abcdef12", "abcd"), "other rid shapes: upstream prefix rule"
    assert abort_match.rid_hit("anything", "")
    assert pp_abort._matches("pdflip-0-2", "pdflip-0-2", False)
    assert not pp_abort._matches("pdflip-0-20", "pdflip-0-2", False)


def test_the_abort_of_request_2_leaves_request_20_alone(monkeypatch, exact_default):
    """RED before: the abort of pdflip-0-2 also took the live pdflip-0-20."""
    st = _stage(monkeypatch, 0)
    mine, child, foreign = _freq("pdflip-0-2"), _freq("pdflip-0-2_1"), _freq("pdflip-0-20")
    st.waiting_queue = [mine, child, foreign]
    S.abort_request(st, AbortReq(rid="pdflip-0-2"))
    assert st.waiting_queue == [foreign]


def test_switched_off_it_is_the_prefix_rule(monkeypatch):
    monkeypatch.setenv(abort_match.ENV, "0")
    abort_match._reset_for_tests()
    try:
        assert abort_match.rid_hit("pdflip-0-20", "pdflip-0-2")
    finally:
        abort_match._reset_for_tests()
