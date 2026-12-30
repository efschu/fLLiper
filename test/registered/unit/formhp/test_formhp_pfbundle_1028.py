# SPDX-License-Identifier: Apache-2.0
"""formhp-pfbundle-1028: a small prefill waits for company while the host decodes, at most the measured fixed cost of a chunk.

formb155 under agent load (179 prefill
batches): 170 carried one new request, 9 two; median 957 new tokens; the next new request came within 1 s in 76 of
178 gaps. A chunk costs a = ~744 ms fixed + ~121 ms per 1k tokens (the ChunkFit line over FORMHP-PREFILLCLOCK), so two 1k
prompts cost ~1.73 s apart and ~0.99 s together.

Pinned here (CPU only, one file, plain pytest):
  (1) a small prefill beside a decode holds while the chunk's fixed cost is measured;
  (2) a prompt that fills the chunk alone starts at once (long);
  (3) nothing decodes: no wait (nodecode); fixed cost not measured: no wait (unmeasured); a chunked prefill runs: no wait;
  (4) release when the gathered rows fill the chunk (full), when the queue takes every free seat (seat), when the wait
      reaches the fixed cost (timeout) -- one named FORMHP-PF-BUNDLE line per release after a hold;
  (5) the minute summary; switch off; default on.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import logging
import types

import pytest

from flliper.srt import formhp_chunk_fit as CF
from flliper.srt import formhp_scheduler_hooks as H
from flliper.srt.environ import envs
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

A_MS = 744.0


@pytest.fixture(autouse=True)
def _env(monkeypatch, request):
    monkeypatch.delenv("FLLIPER_FORMHP_PF_BUNDLE", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PF_BUNDLE_ADAPTIVE", raising=False)
    monkeypatch.setattr(CF, "chunk_fixed_ms", lambda points=None: A_MS)
    if "measured_rate" not in request.keywords:
        # formhp-pfbundle2-1103: the conditions pinned below run with a dense measured arrival rate (lambda x fixed >> 1) and no
        # check-interval history -- the rate gate and the predicted release have their own tests (test_formhp_k4_pfbundle2_1103)
        monkeypatch.setattr(H._PfArrivals, "rate_per_ms", lambda self, t: 1.0)
        monkeypatch.setattr(H._PfArrivals, "next_check_ms", lambda self: 0.0)


def _req(new: int, cached: int = 0):
    return types.SimpleNamespace(origin_input_ids=list(range(cached + new)), prefix_indices=list(range(cached)),
                                 rid=f"r{new}")


def _sched(queue, running: int = 5, seats: int = 6, chunked=None):
    s = types.SimpleNamespace(waiting_queue=queue, chunked_req=chunked,
                              running_batch=types.SimpleNamespace(reqs=[object()] * running))
    s.get_num_allocatable_reqs = lambda bs: seats
    return s


def test_small_prefill_beside_decode_holds():
    s = _sched([_req(957, cached=30000)])
    assert H.pf_bundle_hold(s, 6720, now=100.0) is True


def test_prompt_filling_the_chunk_starts_at_once():
    s = _sched([_req(8000, cached=1000)])
    assert H.pf_bundle_hold(s, 6720, now=100.0) is False


def test_no_decode_no_wait():
    s = _sched([_req(957)], running=0)
    assert H.pf_bundle_hold(s, 6720, now=100.0) is False


def test_unmeasured_fixed_cost_no_wait(monkeypatch):
    monkeypatch.setattr(CF, "chunk_fixed_ms", lambda points=None: None)
    s = _sched([_req(957)])
    assert H.pf_bundle_hold(s, 6720, now=100.0) is False


def test_running_chunked_prefill_no_wait():
    s = _sched([_req(957)], chunked=_req(4000))
    assert H.pf_bundle_hold(s, 6720, now=100.0) is False


def test_timeout_at_the_fixed_cost_releases_and_names_it(caplog):
    s = _sched([_req(957, cached=30000)])
    assert H.pf_bundle_hold(s, 6720, now=100.0) is True
    assert H.pf_bundle_hold(s, 6720, now=100.0 + (A_MS - 1.0) / 1000.0) is True
    with caplog.at_level(logging.INFO, logger="flliper.srt.managers.scheduler"):
        assert H.pf_bundle_hold(s, 6720, now=100.0 + (A_MS + 0.5) / 1000.0) is False
    line = [r.getMessage() for r in caplog.records if "FORMHP-PF-BUNDLE release" in r.getMessage()]
    assert line and "reason=timeout" in line[0] and "reqs=1" in line[0] and "fixed_ms=744" in line[0]


def test_gathered_rows_fill_the_chunk_release_full(caplog):
    s = _sched([_req(3000)])
    assert H.pf_bundle_hold(s, 6720, now=100.0) is True
    s.waiting_queue.append(_req(4000))
    with caplog.at_level(logging.INFO, logger="flliper.srt.managers.scheduler"):
        assert H.pf_bundle_hold(s, 6720, now=100.2) is False
    line = [r.getMessage() for r in caplog.records if "FORMHP-PF-BUNDLE release" in r.getMessage()]
    assert line and "reason=full" in line[0] and "reqs=2" in line[0]


def test_queue_takes_every_free_seat_release_seat():
    s = _sched([_req(500)], seats=2)
    assert H.pf_bundle_hold(s, 6720, now=100.0) is True
    s.waiting_queue.append(_req(500))
    assert H.pf_bundle_hold(s, 6720, now=100.1) is False


def test_wait_starts_again_after_a_release():
    s = _sched([_req(500)])
    assert H.pf_bundle_hold(s, 6720, now=100.0) is True
    assert H.pf_bundle_hold(s, 6720, now=101.0) is False          # timeout
    s.waiting_queue[:] = [_req(600)]
    assert H.pf_bundle_hold(s, 6720, now=102.0) is True           # a new wait, not the old clock


def test_minute_summary(caplog):
    s = _sched([_req(500)])
    with caplog.at_level(logging.INFO, logger="flliper.srt.managers.scheduler"):
        H.pf_bundle_hold(s, 6720, now=100.0)
        H.pf_bundle_hold(s, 6720, now=101.0)
        s.waiting_queue[:] = [_req(9000)]
        H.pf_bundle_hold(s, 6720, now=161.0)
    lines = [r.getMessage() for r in caplog.records if "FORMHP-PF-BUNDLE minute" in r.getMessage()]
    assert lines and "bundles=1" in lines[0] and "timeout=1" in lines[0]


def test_switch_off(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF_BUNDLE", "0")
    s = _sched([_req(957)])
    assert H.pf_bundle_hold(s, 6720, now=100.0) is False


def test_default_on():
    assert envs.FLLIPER_FORMHP_PF_BUNDLE.get() is True
