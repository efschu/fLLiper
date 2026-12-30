# SPDX-License-Identifier: Apache-2.0
"""§87 (review of §85, faeee3930; torch release/2.11 c10/cuda/CUDACachingAllocator.cpp): the OOM retry of formhp_pfpool.context_buffer under a pool route.

  A  the retry was useless inside the kept pass pool: _cuda_beginAllocateCurrentStreamToPool fills captures_underway (cca.cpp:2652) and release_cached_blocks
     frees the general cache only when it is empty (cca.cpp:3446) -> 75 s of polling on the scheduler thread, then the same OOM.
       A1 the CAUSE: the general cache goes back BEFORE the route starts when the kept pool holds no free block for the pass's QSA logits class
          (``empty_decision`` -> ``request_empty(.., "ctx")`` -> ``_empty_before``); mutant: no such request -> red
       A2 the retry asks for the exact bytes, not the power-of-two class block
       A3 under a route empty_cache is skipped (named) and the wait is the short route budget (0.25 s), not budget_s()
  B  the retry reached the captured decode graph (qsa/mqa.py tilelang_qsa_mqa_decode -> context_buffer): cudaFree / sync during a capture invalidates it and
     the poll sits in the round path (section 3c). Retry only when routes_here() and not capturing; else the original OOM at once. Mutant: a retry in the
     capture -> red
  C  one OOM was counted twice (alloc() called fn() once more before the wait): ``first_exc`` -> attempts are class, exact (not class, class, exact)
  D  the census line takes ``memory_snapshot(include_traces=False)``; only the pickle keeps traces

CPU only, plain pytest, never -n."""

from __future__ import annotations

import logging
import os
import re

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import formhp_oom_retry as OR
from flliper.srt import formhp_pfpool as PP
from flliper.srt import formhp_pool_census as PCS
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20


class FakeOOM(RuntimeError):
    pass


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    OR.reset_for_tests()
    PP.STATS.pop("ctx_empty_wanted", None)
    monkeypatch.setattr(OR, "_is_oom", lambda e: isinstance(e, FakeOOM))
    monkeypatch.setattr(OR, "_empty", lambda: None)
    monkeypatch.delenv("FLLIPER_FORMHP_OOM_RETRY_S", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_OOM_RETRY_ROUTE_S", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_OOM_CTX_EMPTY", raising=False)
    yield
    OR.reset_for_tests()


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


# ---- A1: the cause -------------------------------------------------------------------------------------------------------------
class _FakePool:
    def __init__(self, free_blocks_mib, ident=(7, 1)):
        self.id = ident
        self.free = free_blocks_mib

    def snapshot(self, include_traces=True):
        assert include_traces is False
        return [{"total_size": 512 * MIB, "blocks": [{"state": "inactive", "size": m * MIB} for m in self.free] + [{"state": "active_allocated", "size": 8 * MIB}]}]


def _kept(monkeypatch, free_blocks_mib):
    monkeypatch.setattr(PP, "_KEPT", {"pass": _FakePool(free_blocks_mib)})


def _qsa(monkeypatch, need_mib):
    monkeypatch.setattr(PP, "qsa_logits_bytes", lambda rows, ctx: need_mib * MIB)
    monkeypatch.setattr(PP, "pass_prefix", lambda: 0)
    monkeypatch.setattr(PP, "on", lambda: True)
    monkeypatch.setattr(PP, "pool_pass_rows", lambda rows: True)
    monkeypatch.setattr(PP, "outside_available", lambda: False)      # §92: with the outside route the kept pool's block is not needed; these tests pin the fallback path


def test_kept_max_free_block_reads_the_inactive_blocks(monkeypatch):
    _kept(monkeypatch, [64, 300, 5])
    assert PP.kept_max_free_block() == 300 * MIB
    _kept(monkeypatch, [])
    assert PP.kept_max_free_block() == 0


def test_empty_decision_asks_for_the_empty_when_the_kept_pool_has_no_block_for_the_logits(monkeypatch):
    _qsa(monkeypatch, 128)
    _kept(monkeypatch, [64, 100])                     # nothing >= 128 MiB in the kept pool
    assert PP.empty_decision(4096, general=2000 * MIB, pool_book=0, short=False) == (True, "ctx")
    assert PP.STATS["ctx_empty_wanted"] == 1
    _kept(monkeypatch, [64, 256])                     # a block serves it: no empty
    assert PP.empty_decision(4096, general=2000 * MIB, pool_book=0, short=False) == (False, "")
    _kept(monkeypatch, [])
    assert PP.empty_decision(4096, general=0, pool_book=0, short=False) == (False, "")   # no general cache: nothing to return
    # the 1030 rule is unchanged and wins (no "ctx" label)
    assert PP.empty_decision(4096, general=2000 * MIB, pool_book=100 * MIB, short=True) == (True, "")
    # not a pool pass: never
    monkeypatch.setattr(PP, "pool_pass_rows", lambda rows: False)
    assert PP.empty_decision(4096, general=2000 * MIB, pool_book=0, short=True) == (False, "")


def test_no_empty_when_the_driver_can_serve_the_class_block(monkeypatch):
    """87-2: without a kept pool kept_max_free_block() is 0 -- an empty_cache (device sync + new cudaMalloc) before every pass under load. Only when the driver-free bytes
    do not cover the class block + near-OOM."""
    _qsa(monkeypatch, 128)
    _kept(monkeypatch, [])
    near = 400 * MIB
    assert PP.empty_decision(4096, general=2000 * MIB, pool_book=0, short=False, free_bytes=4000 * MIB, near_oom_bytes=near) == (False, "")
    assert PP.STATS["ctx_empty_free_enough"] == 1
    assert PP.empty_decision(4096, general=2000 * MIB, pool_book=0, short=False, free_bytes=500 * MIB, near_oom_bytes=near) == (True, "ctx")
    assert PP.empty_decision(4096, general=2000 * MIB, pool_book=0, short=False) == (True, "ctx")      # no reading: the safe side


def test_mutant_free_bytes_ignored_is_red(monkeypatch):
    _qsa(monkeypatch, 128)
    _kept(monkeypatch, [])
    real = PP.ctx_empty_wanted
    monkeypatch.setattr(PP, "ctx_empty_wanted", lambda rows, free_bytes=None, near_oom_bytes=0: real(rows))
    # the mutant empties although the card has 4 GiB free
    assert PP.empty_decision(4096, general=2000 * MIB, pool_book=0, short=False, free_bytes=4000 * MIB, near_oom_bytes=400 * MIB) == (True, "ctx")


def test_chunk_fit_passes_the_driver_free_reading():
    src = open(os.path.join(os.path.dirname(PP.__file__), "formhp_chunk_fit.py")).read()
    assert "free_bytes=int(free), near_oom_bytes=NEAR_OOM_MIB * MIB" in src


def test_knob_off_requests_no_ctx_empty(monkeypatch):
    _qsa(monkeypatch, 128)
    _kept(monkeypatch, [])
    monkeypatch.setenv("FLLIPER_FORMHP_OOM_CTX_EMPTY", "0")
    assert PP.empty_decision(4096, general=2000 * MIB, pool_book=0, short=False) == (False, "")


def _pre_route_empty_happens(monkeypatch):
    """The whole A1 chain: the decision, request_empty, and the empty_cache _empty_before runs before the route starts."""
    calls = []

    class T:
        class cuda:
            @staticmethod
            def empty_cache():
                calls.append("empty")

    _qsa(monkeypatch, 128)
    _kept(monkeypatch, [10])
    want, why = PP.empty_decision(4096, general=2000 * MIB, pool_book=0, short=False)
    PP.request_empty(want, why)
    PP._empty_before(T)
    return bool(calls), why


def test_the_empty_runs_before_the_route_and_is_counted(monkeypatch):
    PP.STATS.pop("emptied_ctx", None)
    n0 = int(PP.STATS.get("emptied_ctx", 0))
    ran, why = _pre_route_empty_happens(monkeypatch)
    assert ran and why == "ctx" and int(PP.STATS["emptied_ctx"]) == n0 + 1


def test_mutant_no_empty_before_the_route_is_red(monkeypatch):
    monkeypatch.setattr(PP, "ctx_empty_wanted", lambda rows, free_bytes=None, near_oom_bytes=0: False)     # the retry without the cause fixed
    ran, _why = _pre_route_empty_happens(monkeypatch)
    assert not ran


def test_chunk_fit_uses_the_decision():
    src = open(os.path.join(os.path.dirname(PP.__file__), "formhp_chunk_fit.py")).read()
    assert "_pp.empty_decision(" in src and "_pp.request_empty(_want, _why)" in src


# ---- A2 / A3 / B / C: context_buffer under a route ----------------------------------------------------------------------------
def _ctx_buffer(monkeypatch, *, routed=True, capturing=False, alloc_capturing=None, exact_ok=True, class_bytes=256 * MIB, free=10 * 1024 * MIB):
    """Run context_buffer([nbytes/4]) with a recorded allocation log; returns (result_or_exc, log, alloc_calls)."""
    import torch

    log = []

    def fake_alloc(shape, dtype, device, fill, numel, item, cb, nbytes):
        log.append("class" if cb != nbytes else "exact")
        if log[-1] == "class" or not exact_ok:
            raise FakeOOM("out of memory")
        return ("tensor", nbytes)

    monkeypatch.setattr(PP, "_context_alloc", fake_alloc)
    monkeypatch.setattr(PP, "class_bytes", lambda n: class_bytes)
    monkeypatch.setattr(PP, "routes_here", lambda: routed)
    monkeypatch.setattr(PP, "_capturing", lambda: capturing)
    monkeypatch.setattr(OR, "_driver_free", lambda d: free)
    monkeypatch.setattr(OR, "_capturing", lambda: capturing if alloc_capturing is None else alloc_capturing)
    spy = []
    real = OR.alloc

    def alloc_spy(*a, **k):
        spy.append((a, k))
        return real(*a, **k)

    monkeypatch.setattr(OR, "alloc", alloc_spy)
    try:
        out = PP.context_buffer((130 * MIB // 4,), torch.float32, "cpu")
    except BaseException as exc:  # noqa: BLE001
        out = exc
    return out, log, spy


def test_routed_retry_is_exact_bytes_at_once_without_a_driver_free_condition(monkeypatch):
    """87-1: the exact size may come out of a free block of the kept pool -- tried ONCE at once, even though the driver has no free byte."""
    empties = []
    monkeypatch.setattr(OR, "_empty", lambda: empties.append(1))
    out, log, spy = _ctx_buffer(monkeypatch, free=0)
    assert out == ("tensor", 130 * MIB)
    assert log == ["class", "exact"]                                   # C: not class, class, exact
    assert spy == []                                                   # no wait, no polling: the helper was not needed
    assert empties == [] and OR.STATS["exact_fallback"] == 1 and OR.STATS["exact_immediate"] == 1 and OR.STATS["caught"] == 0


def test_when_the_exact_size_fails_too_the_helper_waits_with_that_oom(monkeypatch):
    empties = []
    monkeypatch.setattr(OR, "_empty", lambda: empties.append(1))
    out, log, spy = _ctx_buffer(monkeypatch, exact_ok=False)
    assert isinstance(out, FakeOOM)
    assert log[:2] == ["class", "exact"] and set(log[2:]) <= {"exact"}      # the helper retries the EXACT size, never the class again
    assert spy[0][0][1] == 130 * MIB and spy[0][0][2] == "qsa-context-buffer"      # A2: the exact bytes, not the 256 MiB class
    assert spy[0][1]["first_exc"] is not None and spy[0][1]["route_active"] is True
    assert empties == []                                               # A3: empty_cache is a no-op under a route: skipped
    assert OR.STATS["route_noop"] == 1 and OR.STATS["failed"] == 1


def test_no_second_attempt_before_the_wait_and_the_mutant_is_red(monkeypatch):
    """C: with the room not back (driver free < need) the helper must not call the allocation again at once; the old alloc() (no first_exc) did."""
    out, log, _spy = _ctx_buffer(monkeypatch, free=0, exact_ok=False)
    assert isinstance(out, FakeOOM) and log == ["class", "exact"]      # the caller's own attempt + the one exact try (87-1); the helper does not repeat either before the wait
    real = OR.alloc
    monkeypatch.setattr(OR, "alloc", lambda *a, **k: real(*a, **{**k, "first_exc": None}))     # the mutant: the old alloc() semantics
    import torch

    n = []

    def fake_alloc(shape, dtype, device, fill, numel, item, cb, nbytes):
        n.append(cb != nbytes)
        raise FakeOOM("out of memory")

    monkeypatch.setattr(PP, "_context_alloc", fake_alloc)
    monkeypatch.setattr(PP, "class_bytes", lambda x: 256 * MIB)
    monkeypatch.setattr(PP, "routes_here", lambda: True)
    monkeypatch.setattr(PP, "_capturing", lambda: False)
    monkeypatch.setattr(OR, "_driver_free", lambda d: 0)
    monkeypatch.setattr(OR, "_capturing", lambda: False)
    with pytest.raises(FakeOOM):
        PP.context_buffer((130 * MIB // 4,), torch.float32, "cpu")
    assert len(n) == 3                                                 # class + exact (87-1) + the mutant's immediate repeat: the C test above is red for it


def test_the_route_wait_is_short(monkeypatch):
    clk = _Clock()
    n = []

    def fn():
        n.append(1)
        raise FakeOOM("out of memory")

    first = FakeOOM("out of memory")
    with pytest.raises(FakeOOM):
        OR.alloc(fn, 128 * MIB, "x", None, free_fn=lambda d: 1 << 40, first_exc=first, route_active=True, clock=clk, sleep=clk.sleep,
                 capturing_fn=lambda: False)
    assert clk.t <= OR.ROUTE_BUDGET_S + 0.01 and OR.budget_s() > 10 * OR.ROUTE_BUDGET_S      # 0.25 s, not budget_s()
    assert OR.STATS["failed"] == 1
    # without a route the long budget is still the budget
    clk2 = _Clock()
    OR.reset_for_tests()
    with pytest.raises(FakeOOM):
        OR.alloc(fn, 128 * MIB, "x", None, free_fn=lambda d: 1 << 40, first_exc=first, route_active=False, budget=3.0, clock=clk2, sleep=clk2.sleep,
                 capturing_fn=lambda: False)
    assert 2.9 <= clk2.t <= 3.1


def test_no_retry_while_capturing_and_none_outside_a_route(monkeypatch):
    out, log, spy = _ctx_buffer(monkeypatch, capturing=True)
    assert isinstance(out, FakeOOM) and spy == [] and log == ["class"]        # B: the original OOM at once, no wait, no free, no second attempt
    assert OR.STATS["capture_skipped"] == 1 and OR.STATS["caught"] == 0
    out, log, spy = _ctx_buffer(monkeypatch, routed=False)
    assert isinstance(out, FakeOOM) and spy == [] and OR.STATS["unrouted_skipped"] == 1


def test_mutant_retry_in_the_capture_is_red(monkeypatch):
    """A guard removed from context_buffer (capturing reads False there while the stream IS capturing) lets the retry start: the check above would fail."""
    out, log, spy = _ctx_buffer(monkeypatch, capturing=False, alloc_capturing=True, exact_ok=False)         # context_buffer's own guard blind (the mutant)
    # ... alloc() is called, so a capture guard that lives only in context_buffer would have been the only protection; alloc's own guard stops it
    assert spy, "the mutant (no guard in context_buffer) reaches alloc"
    assert isinstance(out, FakeOOM) and OR.STATS["capture_skipped"] == 1 and log == ["class", "exact"]       # the second guard holds: no cudaFree / wait


def test_alloc_itself_never_touches_a_capturing_stream():
    clk = _Clock()
    called = []
    with pytest.raises(FakeOOM):
        OR.alloc(lambda: called.append(1), 1, "x", None, first_exc=FakeOOM("oom"), capturing_fn=lambda: True, clock=clk, sleep=clk.sleep)
    assert called == [] and clk.t == 0.0 and OR.STATS["capture_skipped"] == 1


def test_old_callers_keep_their_behaviour():
    """§78's gather_rows path: no first_exc -> the first fn() runs, an OOM waits and retries as before (not capturing, no route)."""
    state = {"n": 0}

    def fn():
        state["n"] += 1
        if state["n"] < 3:
            raise FakeOOM("out of memory")
        return "got"

    assert OR.alloc(fn, 10 * MIB, "gather", None, free_fn=lambda d: 1 << 40, budget=1.0, capturing_fn=lambda: False) == "got"
    assert state["n"] == 3 and OR.STATS["recovered"] == 1


def test_the_on_line_and_fe_feature(caplog):
    from flliper.srt import feature_effect as fe

    fe.reset_for_tests()
    with caplog.at_level(logging.INFO):
        OR.say_on()
        OR.say_on()
    on = [r for r in caplog.records if "FORMHP-OOM-RETRY ON=" in r.getMessage()]
    assert len(on) == 1 and "route_budget_s=0.25" in on[0].getMessage() and "name=oom-retry" in on[0].getMessage()
    OR._fe("recovered", 12.0)
    OR._fe("failed", 250.0)
    f = fe._FEATURES.get(OR.FE_NAME)
    assert f is not None
    with fe._LOCK:
        fe._merge_locked()
    assert f.samples["metric"] == [12.0, 250.0]
    label, why, extra = OR._fe_verdict(f, 60.0)
    assert label == "IMPL_GAP" and "recovered=1 failed=1" in extra
    fe.reset_for_tests()


# ---- D: the census --------------------------------------------------------------------------------------------------------------
class _T:
    calls = []

    class cuda:
        class memory:
            dumped = []

            @staticmethod
            def _dump_snapshot(path):
                _T.cuda.memory.dumped.append(path)

        @staticmethod
        def memory_snapshot(mempool_id=None, include_traces=True):
            _T.calls.append(include_traces)
            return [{"total_size": 512 * MIB, "active_size": 8 * MIB, "allocated_size": 8 * MIB, "device": 0, "stream": 1,
                     "blocks": [{"state": "inactive", "size": 100 * MIB}, {"state": "active_allocated", "size": 8 * MIB}]}]


def test_census_line_takes_no_traces_the_pickle_keeps_its_own(tmp_path, monkeypatch):
    PCS.reset_for_tests()
    _T.calls.clear()
    _T.cuda.memory.dumped.clear()
    monkeypatch.setenv("FLLIPER_PDFLIP_EVIDENCE_DIR", str(tmp_path))
    v = PCS.on_oom(0, 128 * MIB, kept_ids=(), torch_mod=_T)
    assert v is not None and _T.calls == [False]
    assert len(_T.cuda.memory.dumped) == 1                                  # the pickle (own snapshot with traces) is still written
    PCS.reset_for_tests()


def test_census_old_torch_without_the_argument_still_works(monkeypatch):
    PCS.reset_for_tests()

    class T2:
        class cuda:
            class memory:
                @staticmethod
                def _dump_snapshot(path):
                    pass

            @staticmethod
            def memory_snapshot():
                return [{"total_size": 512 * MIB, "active_size": 0, "allocated_size": 0, "device": 0, "stream": 1}]

    assert PCS.on_oom(0, 128 * MIB, kept_ids=(), torch_mod=T2) is not None
    PCS.reset_for_tests()


def test_standard_instruments_are_untouched():
    """The section 85 / 78 lines are still produced (CAUGHT / FAILED / POOLS / OOM-POOLS marks stay in the sources)."""
    d = os.path.dirname(PP.__file__)
    assert "CAUGHT what=" in open(os.path.join(d, "formhp_oom_retry.py")).read()
    assert 'MARK_OOM = "FORMHP-OOM-POOLS"' in open(os.path.join(d, "formhp_pool_census.py")).read()
