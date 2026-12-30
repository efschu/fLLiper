# SPDX-License-Identifier: Apache-2.0
"""formhp-readcredit-1102: the callers of ``formhp_chunk_fit.uncached_rows`` count a request whose store read the adder already TOOK
(or that was declined) by its stamped span -- ``_prefetch_span_tokens`` / ``_prefetch_registered_prefix_len`` are never revised --
so a waiting 180k-row prompt read as 0 rows: no room held for it, PF-BUNDLE took it for a short prefill (hold up to the chunk's fixed
cost), the pass forecast gave the pool price the whole prompt as context and no even-chunk plan. Credit now exists only while the
read is in flight (probe claim), finished and not popped (loaded tokens) or owed a re-issue (deferral mark)."""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import types

import pytest

from flliper.srt import formhp_chunk_fit as CF
from flliper.srt import formhp_scheduler_hooks as H
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

N = 60000  # prompt
HEAD = 10000  # device prefix + host hit (the load-back already in the match)


class _Tc:
    def __init__(self, ongoing=None, loaded=None):
        self.ongoing_prefetch = ongoing or {}
        self.prefetch_loaded_tokens_by_reqid = loaded or {}


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PF_BUNDLE", raising=False)
    monkeypatch.setattr(CF, "chunk_fixed_ms", lambda points=None: 744.0)
    monkeypatch.setitem(CF._TREE_CACHE, "tc", _Tc())  # nothing tracked: the read was taken / declined
    yield
    CF._TREE_CACHE["tc"] = None


def _taken(rid="long1", deferred=None):
    """a waiting prompt of N tokens, HEAD rows cached, its read span stamped to the prompt's end, the record popped"""
    return types.SimpleNamespace(rid=rid, origin_input_ids=list(range(N)), prefix_indices=list(range(HEAD)),
                                 host_hit_length=HEAD, num_matched_prefix_tokens=HEAD,
                                 _prefetch_span_tokens=N - HEAD, _prefetch_registered_prefix_len=HEAD,
                                 prefetch_deferred=deferred)


def _sched(queue, chunked=None, running=3, seats=6):
    s = types.SimpleNamespace(waiting_queue=queue, chunked_req=chunked,
                              running_batch=types.SimpleNamespace(reqs=[object()] * running))
    s.get_num_allocatable_reqs = lambda bs: seats
    return s


def test_uncached_rows_of_a_taken_read_is_the_rest():
    assert CF.uncached_rows(_taken()) == N - HEAD


def test_a_deferred_read_still_counts_its_span():
    assert CF.uncached_rows(_taken(deferred="store_prefix_short")) == 0


def test_in_flight_and_finished_reads_are_credited_as_before():
    r = _taken()
    op = types.SimpleNamespace(probed_hit_tokens=30000)
    CF._TREE_CACHE["tc"] = _Tc(ongoing={r.rid: types.SimpleNamespace(operation=op)})
    assert CF.uncached_rows(r) == N - HEAD - 30000
    CF._TREE_CACHE["tc"] = _Tc(loaded={r.rid: 20000})
    assert CF.uncached_rows(r) == N - HEAD - 20000


def test_pf_bundle_long_release_sees_the_taken_read_as_long():
    """RED before: rows 0 -> 'short' -> hold up to the fixed cost for a 50k-row prompt"""
    s = _sched([_taken()])
    assert H.pf_bundle_hold(s, 6720, now=100.0) is False
    assert H._pf_bundle_reason(s, s.waiting_queue, 6720, 100.0)[0] == "long"


def test_long_prefill_waiting_counts_the_taken_read():
    """RED before: 0 -> the room is not held for it"""
    assert H.long_prefill_waiting(_sched([_taken()]), gate=None) == 1


def test_pass_forecast_of_the_first_waiting_request_is_the_rest():
    s = _sched([_taken()])
    s.get_num_allocatable_reqs = lambda bs: 6
    first_rem, _more = H.pass_shape_forecast(s)
    assert first_rem == N - HEAD
    assert H.pass_prefix_forecast(s) == HEAD  # the pool price's context is the real prefix, not the whole prompt
