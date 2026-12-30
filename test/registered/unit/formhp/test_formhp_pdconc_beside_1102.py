# SPDX-License-Identifier: Apache-2.0
"""formhp-pdconc-beside-1102: why ``beside`` never fired in 230t (54 chunks of 3392 rows of a 262k-token prompt back to
back, two seats waiting, no ``mode=beside`` line, no side read): the read size the gate and the side launch used was
``formhp_chunk_fit.uncached_rows`` -- the ADMISSION estimate of a waiting request, which counts a registered store read's whole span
as cached. A prompt admitted with a store read (span 208573 from 53376 of 261949 tokens, outcome taken -> ``_read_credit`` returns
the span) read as 0 rows to prefill, so every real long read counted as <= kReadAlone. The fix reads the exact rest the scheduler's own
forecast uses for a chunked request: prompt less the device prefix."""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import formhp_chunk_fit as CF
from flliper.srt import formhp_pdconc as P
from flliper.test.ci.ci_register import register_cpu_ci
from flliper.srt.utils.common import Range  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in list(os.environ):
        if k.startswith("FLLIPER_FORMHP_PDCONC"):
            monkeypatch.delenv(k, raising=False)
    P.reset_for_tests()
    CF.register_tree_cache(None)  # no read tracked: _read_credit returns the span (the 230t state: outcome taken)
    yield
    P.reset_for_tests()


class Req:
    """e250893e of 230t after its first chunk: prompt 261949, prefix 55552 (53376 loaded + 2176), a store read of the tail
    registered (start 53376, span 208572 = the rest of the prompt), the read taken (PREFETCH-DEFER-FALLBACK)."""

    def __init__(self, n=261949, prefix=55552, chunk=3392, start=53376, span=208573):
        self.rid = "e250893e"
        self.origin_input_ids = [0] * n
        self.prefix_indices = list(range(prefix))
        self.extend_range = Range(prefix - chunk, prefix)
        self._prefetch_registered_prefix_len = start
        self._prefetch_span_tokens = span


def test_the_admission_estimate_reads_the_whole_prompt_as_cached():
    r = Req()
    # the trap: the helper the gate used says there is nothing left to prefill
    assert CF.uncached_rows(r) == 0
    assert P.is_beside(0 + r.extend_range.length) is False


def test_exact_rest_is_prompt_less_prefix_and_matches_the_schedulers_forecast():
    r = Req()
    assert P.exact_rest_rows(r) == 261949 - 55552 == 206397  # FORMHP-CHUNK-EVEN rest=206397 in 230t
    assert P.read_total_rows(r) == 206397 + 3392
    assert P.read_launch_rows(r) == 206397
    assert P.is_beside(P.read_total_rows(r))


def test_no_prefetch_attributes_and_none_prefix():
    class Bare:
        origin_input_ids = [0] * 20000
        prefix_indices = None
        extend_range = None

    assert P.read_total_rows(Bare()) == 20000
    assert P.exact_rest_rows(object()) == 0


def test_a_read_that_ends_inside_kreadalone_is_still_alone():
    r = Req(n=60000, prefix=50000, chunk=3392, start=40000, span=20000)
    assert P.read_total_rows(r) == 10000 + 3392 <= P.read_alone_rows()
    assert not P.is_beside(P.read_total_rows(r))


class _FM:
    def __init__(self, extend):
        self.e = extend

    def is_extend(self):
        return self.e

    def is_decode(self):
        return not self.e


class _Batch:
    def __init__(self, reqs, extend, chunked_req=None):
        self.reqs = list(reqs)
        self.forward_mode = _FM(extend)
        self.is_prefill_only = False
        self.chunked_req = chunked_req

    def is_empty(self):
        return not self.reqs


def test_gate_holds_after_the_first_chunk_of_a_read_admitted_with_a_store_read():
    """The 230t case through the gate itself: chunk, then the seats decode (before: no hold at all)."""
    t = [0.0]
    P.reset_for_tests(lambda: t[0])
    P._STATE.selftested = True
    sched = type("S", (), {})()
    r = Req()
    sched.chunked_req = None
    seats = _Batch([object(), object()], extend=False)
    assert P.decode_turn(sched, seats, None) is False  # nothing chunked yet: the first chunk goes
    sched.chunked_req = r
    t[0] += 1.9
    last = _Batch([], extend=True, chunked_req=r)  # the chunk, filtered out of reqs like get_next_batch_to_run does
    assert P.decode_turn(sched, seats, last) is True  # the seats decode for half the chunk's time
    assert P.state().read.beside is True and P.state().stats["held"] == 1
    t[0] += 0.1
    assert P.decode_turn(sched, seats, _Batch(seats.reqs, extend=False)) is True  # budget 0.95 s not spent
    t[0] += 1.0
    assert P.decode_turn(sched, seats, _Batch(seats.reqs, extend=False)) is False  # spent: the next chunk goes


def test_side_eligibility_does_not_skip_the_read_as_alone():
    class Worker:
        def forward_extend_prepare(self):
            pass

        forward_extend_target = forward_extend_finish = forward_extend_prepare

    class Sched:
        _formhp_solo = True
        enable_overlap = True
        enable_unified_memory = False
        model_worker = Worker()
        chunked_req = None
        running_batch = _Batch([object()], extend=False)

    r = Req()
    d = P.SideDriver(Sched(), None)
    kind, why = d.eligible(_Batch([r], extend=True))
    assert not (kind == "skip" and "kReadAlone" in why), (kind, why)
