# SPDX-License-Identifier: Apache-2.0
"""§92 (230ej died, 01b895a8a): the QSA logits context buffer is allocated OUTSIDE the kept pass pool's route.

``FORMHP-OOM-POOLS need=128 MiB: unallocated 3688 = general 1132 (whole 22, largest block 426) + kept pass pool 677 (largest block 71) + graph/tag 1878 | serves general=True
kept=False ... a pass routed into the kept pool cannot use it`` -- then ``FORMHP-OOM-RETRY CAUGHT ... route=active(empty_cache is a no-op)`` and FAILED after 250 ms. The
128 MiB class block is persistent in the sense that matters (one block at a time, 24 allocations a pass, freed after its top-k); in the kept pool it fragments what the pass's
activations need and cannot be served from the general pool's free blocks; a failed cudaMalloc inside the route does not flush the general cache (torch: only while
``captures_underway`` is empty).

Pinned (CPU only, a fake stream-route API, plain pytest, never -n):

  * a routed pass's big (>= 10 MiB) context buffer: end + release of the route's entry, THEN the allocation, THEN the route is begun again -- even when the allocation raises;
    counted `ctx_outside`, FEATURE-EFFECT pf-ctx-buffer sample 0 (from_pool must stay 0); small buffers, an unrouted call and a capturing stream never suspend;
  * an OOM outside the route: the class block, then the exact size once (87-1), then the §78 helper with a WORKING empty_cache (route_active False) for the short ctx budget;
  * a failed re-entry is named and never an exception; no nesting;
  * 87-2 becomes moot: with the outside route `ctx_empty_wanted` is False (no empty_cache before the pass for this buffer); without it the old rule stands;
  * mutants: the allocation inside the route (knob off / no suspension) -> red; the verdict names buffers cut from the pool.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt import formhp_oom_retry as OR
from flliper.srt import formhp_pfpool as PP
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20


class FakeOOM(RuntimeError):
    pass


class Pool:
    id = (0, 9)


@pytest.fixture()
def route(monkeypatch):
    log = []
    api = (lambda dev, pid: log.append("begin"), lambda dev, pid: log.append("end"), lambda dev, pid: log.append("release"))
    monkeypatch.setattr(PP, "_stream_api", lambda t: api)
    monkeypatch.setattr(PP, "shared_on", lambda: True)
    monkeypatch.setattr(PP, "routes_here", lambda: True)
    monkeypatch.setattr(PP, "_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(OR, "_is_oom", lambda e: isinstance(e, FakeOOM))
    monkeypatch.setattr(OR, "_driver_free", lambda d: 1 << 40)
    monkeypatch.setattr(OR, "_capturing", lambda: False)
    monkeypatch.delenv("FLLIPER_FORMHP_CTX_OUTSIDE_ROUTE", raising=False)
    OR.reset_for_tests()
    saved = (dict(PP._PASS), dict(PP._KEPT), dict(PP.STATS))
    PP._PASS.update(active=True, stream=5, suspended=False)
    PP._KEPT.clear()
    PP._KEPT["pass"] = Pool()
    PP._SUSPEND_SAID[0] = False
    yield log
    PP._PASS.clear()
    PP._PASS.update(saved[0])
    PP._KEPT.clear()
    PP._KEPT.update(saved[1])
    OR.reset_for_tests()


def _alloc_logger(route, monkeypatch, fail_first=0, fail_kind=FakeOOM):
    calls = []

    def fake(shape, dtype, device, fill, numel, item, cb, nbytes):
        calls.append(("class" if cb != nbytes else "exact", bool(PP._PASS.get("suspended")), list(route)))
        route.append("alloc")
        if len(calls) <= fail_first:
            raise fail_kind("out of memory" if fail_kind is FakeOOM else "boom")
        return ("buf", cb)

    monkeypatch.setattr(PP, "_context_alloc", fake)
    return calls


def _buf():
    return PP.context_buffer((130 * MIB // 4,), torch.float32, "cpu", None)


def test_the_big_buffer_is_allocated_with_the_route_suspended_and_the_route_comes_back(route, monkeypatch):
    calls = _alloc_logger(route, monkeypatch)
    out = _buf()
    assert out == ("buf", 256 * MIB)
    assert route == ["end", "release", "alloc", "begin"]
    assert calls[0][1] is True and PP._PASS["suspended"] is False
    assert PP.STATS["ctx_outside"] >= 1


def test_the_route_is_re_entered_even_when_the_allocation_raises(route, monkeypatch):
    _alloc_logger(route, monkeypatch, fail_first=1, fail_kind=ValueError)
    with pytest.raises(ValueError):
        _buf()
    assert route[-1] == "begin" and PP._PASS["suspended"] is False


def test_small_unrouted_and_capturing_never_suspend(route, monkeypatch):
    _alloc_logger(route, monkeypatch)
    PP.context_buffer((4 * MIB // 4,), torch.float32, "cpu", None)          # 4 MiB < CLASS_MIN
    assert "end" not in route
    monkeypatch.setattr(PP, "routes_here", lambda: False)
    _buf()
    assert "end" not in route
    monkeypatch.setattr(PP, "routes_here", lambda: True)
    PP._PASS["stream"] = 0                                                    # the per-thread route: the old path, no suspension
    _buf()
    assert "end" not in route


def test_an_oom_outside_the_route_tries_the_exact_size_then_waits_with_a_working_empty_cache(route, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CTX_OUTSIDE_POOL_FALLBACK", "0")      # formhp-ctxpost-1112: the old wait is the named fallback contract
    empties = []
    monkeypatch.setattr(OR, "_empty", lambda: empties.append(1))
    calls = _alloc_logger(route, monkeypatch, fail_first=2)               # the class block and the exact try lose; the helper's retry fits
    out = _buf()
    assert out == ("buf", 130 * MIB)
    assert [c[0] for c in calls][:2] == ["class", "exact"] and all(c[1] for c in calls)       # all of it while the route is suspended
    assert empties == [1] and OR.STATS["recovered"] == 1 and OR.STATS["route_noop"] == 0
    assert route[-1] == "begin"
    # the exact try at once is enough when it fits
    route.clear()
    OR.reset_for_tests()
    calls = _alloc_logger(route, monkeypatch, fail_first=1)
    assert _buf() == ("buf", 130 * MIB) and OR.STATS["exact_immediate"] == 1 and OR.STATS["caught"] == 0


def test_a_failed_re_entry_is_named_not_raised(route, monkeypatch):
    _alloc_logger(route, monkeypatch)

    def boom(dev, pid):
        raise RuntimeError("begin failed")

    monkeypatch.setattr(PP, "_stream_api", lambda t: (boom, lambda d, p: None, lambda d, p: None))
    n0 = int(PP.STATS.get("outside_failed", 0))
    assert _buf() == ("buf", 256 * MIB)
    assert int(PP.STATS["outside_failed"]) == n0 + 1 and PP._PASS["suspended"] is False


def test_no_nesting(route, monkeypatch):
    calls = _alloc_logger(route, monkeypatch)
    PP._PASS["suspended"] = True                     # an allocation inside an allocation of the same stream
    _buf()
    assert "end" not in route


def test_87_2_is_moot_with_the_outside_route(monkeypatch):
    monkeypatch.setattr(PP, "qsa_logits_bytes", lambda r, c: 128 * MIB)
    monkeypatch.setattr(PP, "pass_prefix", lambda: 0)
    monkeypatch.setattr(PP, "_KEPT", {})
    monkeypatch.setattr(PP, "outside_available", lambda: True)
    assert PP.ctx_empty_wanted(4096) is False                           # no empty_cache before the pass for this buffer any more
    monkeypatch.setattr(PP, "outside_available", lambda: False)
    assert PP.ctx_empty_wanted(4096) is True                            # the old rule when the buffer still comes from the kept pool


def _from_pool(route, monkeypatch):
    calls = _alloc_logger(route, monkeypatch)
    _buf()
    return not calls[0][1]          # True = the allocation ran with the route still active (in the pool)


def test_the_allocation_is_not_in_the_pool(route, monkeypatch):
    assert _from_pool(route, monkeypatch) is False


def test_mutant_knob_off_is_red(route, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CTX_OUTSIDE_ROUTE", "0")
    assert _from_pool(route, monkeypatch) is True


def test_mutant_no_suspension_is_red(route, monkeypatch):
    import contextlib

    @contextlib.contextmanager
    def never():
        yield False

    monkeypatch.setattr(PP, "_outside_route", never)
    assert _from_pool(route, monkeypatch) is True


def test_fe_feature_and_verdict(route, monkeypatch):
    from flliper.srt import feature_effect as fe

    fe.reset_for_tests()
    _alloc_logger(route, monkeypatch)
    _buf()
    _buf()
    f = fe._FEATURES.get("pf-ctx-buffer")
    assert f is not None
    with fe._LOCK:
        fe._merge_locked()
    assert f.samples["metric"] == [0.0, 0.0]
    label, why, extra = PP._ctx_verdict(f, 60.0)
    assert label == "OK" and "from_pool=0" in extra
    PP._fe_ctx(True)
    with fe._LOCK:
        fe._merge_locked()
    assert PP._ctx_verdict(f, 60.0)[0] == "IMPL_GAP"
    fe.reset_for_tests()


def test_the_only_caller_is_the_qsa_logits_buffer():
    mqa = open(os.path.join(os.path.dirname(PP.__file__), "layers", "attention", "qsa", "mqa.py")).read()
    assert "_pp.context_buffer((rows, cols), torch.float32, device, fill)" in mqa


# ---------------------------------------------------------------------------------------------------------------------------------------------------
# formhp-ctxpost-1112 (hf7d3 boot on the 5090: ``OOM-RETRY FAILED what=qsa-context-buffer need 126 free 107 waited 2000.8 ms route=none``; the pool price carried
# ``ctx term 126 MiB`` but ``outside 0``, the ROOM_ALIAS lend had raised no driver-free)
# ---------------------------------------------------------------------------------------------------------------------------------------------------

def _short_outside_logger(route, monkeypatch, pool_fails=0):
    """The card has no driver-free bytes: every allocation with the route suspended (outside) raises an OOM; one inside the route (the pool) fits."""
    calls = []

    def fake(shape, dtype, device, fill, numel, item, cb, nbytes):
        outside = bool(PP._PASS.get("suspended"))
        calls.append(("class" if cb != nbytes else "exact", outside))
        route.append("alloc-out" if outside else "alloc-pool")
        if outside or sum(1 for c in calls if not c[1]) <= pool_fails:
            raise FakeOOM("out of memory")
        return ("buf", cb)

    monkeypatch.setattr(PP, "_context_alloc", fake)
    return calls


def test_15_51_40_no_driver_free_the_buffer_is_cut_in_the_pool_not_waited_for(route, monkeypatch):
    slept = []
    monkeypatch.setattr(OR.time, "sleep", lambda s: slept.append(s))
    calls = _short_outside_logger(route, monkeypatch)
    n0 = int(PP.STATS.get("ctx_outside_short", 0))
    out = _buf()
    assert out == ("buf", 256 * MIB)                                   # the class block, from the pool
    assert [c[1] for c in calls] == [True, True, False]                # class + exact lost outside, then in the route
    assert route == ["end", "release", "alloc-out", "alloc-out", "begin", "alloc-pool"]
    assert PP._PASS["suspended"] is False
    assert not slept and OR.STATS["caught"] == 0 and OR.STATS.get("failed", 0) == 0     # no 2 s wait, no FAILED
    assert int(PP.STATS["ctx_outside_short"]) == n0 + 1
    assert PP.CTX_SHORT["n"] >= 1 and PP.CTX_SHORT["bytes"] == 130 * MIB


def test_the_pool_losing_too_goes_the_old_in_route_path(route, monkeypatch):
    slept = []
    monkeypatch.setattr(OR.time, "sleep", lambda s: slept.append(s))
    calls = _short_outside_logger(route, monkeypatch, pool_fails=1)   # the class block in the pool loses once, the exact size fits (review 87-1)
    assert _buf() == ("buf", 130 * MIB)
    assert [c[1] for c in calls] == [True, True, False, False]
    assert OR.STATS["exact_immediate"] >= 1


def test_mutant_fallback_off_waits_and_dies(route, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CTX_OUTSIDE_POOL_FALLBACK", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_OOM_RETRY_CTX_S", "0.05")
    monkeypatch.setattr(OR.time, "sleep", lambda s: None)
    _short_outside_logger(route, monkeypatch)
    with pytest.raises(FakeOOM):
        _buf()
    assert route[-1] == "alloc-out" or route[-1] == "begin"


def _price_env(monkeypatch, outside=True, ctx_mib=128):
    monkeypatch.setattr(PP, "qsa_logits_bytes", lambda r, c: ctx_mib * MIB)
    monkeypatch.setattr(PP, "pass_prefix", lambda: 0)
    monkeypatch.setattr(PP, "outside_available", lambda: outside)
    monkeypatch.setattr(PP, "on", lambda: True)
    monkeypatch.setattr(PP, "_outside_price_learned", lambda rows, fresh=None: 0)


def test_the_unmeasured_outside_is_priced_at_the_context_class_block(monkeypatch):
    _price_env(monkeypatch)
    assert PP.ctx_outside_floor_bytes(9536) == 128 * MIB
    assert PP.outside_price_bytes(9536) == 128 * MIB                  # the hf7d3 line said ``outside 0``


def test_the_floor_is_a_floor_not_a_term_on_top(monkeypatch):
    _price_env(monkeypatch)
    monkeypatch.setattr(PP, "_outside_price_learned", lambda rows, fresh=None: 500 * MIB)
    assert PP.outside_price_bytes(9536) == 500 * MIB                  # a measured outside already contains the buffer
    monkeypatch.setattr(PP, "_outside_price_learned", lambda rows, fresh=None: 60 * MIB)
    assert PP.outside_price_bytes(9536) == 128 * MIB


def test_no_floor_without_the_route_or_below_the_class_minimum(monkeypatch):
    _price_env(monkeypatch, outside=False)
    assert PP.outside_price_bytes(9536) == 0                          # the buffer comes from the pool then: the pool term carries it
    _price_env(monkeypatch, outside=True, ctx_mib=4)
    assert PP.outside_price_bytes(9536) == 0


def test_source_pins_ctxpost():
    src = open(PP.__file__).read()
    assert "raise _OutsideShort(exc, nbytes)" in src and "except _OutsideShort as short:" in src
    assert "def outside_price_bytes(rows: int, fresh: Optional[bool] = None) -> int:\n    \"\"\"formhp-ctxpost-1112" in src
