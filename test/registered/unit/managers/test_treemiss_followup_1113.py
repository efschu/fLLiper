# SPDX-License-Identifier: Apache-2.0
"""formhp-treemiss-1113 follow-up (review of 158ef732b7): (1) a request eligible only by its host backup, while the prefetch budget is full, gets the store-presence term through the EXISTING eligibility term (vote / store_absent exit), a probe ERROR is no "empty",
(2) ``_rp_rate_stalled`` is consumed like ``_rp_yarn``, (3) a head held by a rate / store-short mark is no full uncached head of the KV census, (4) the #1317k line names floor_s and the exit.
Second review (13.11.): the mark-time rank-local skip and the pass back-off are gone (the first violated the vote invariant, the second the "never re-check by polling" rule)."""
from __future__ import annotations

import logging
import os
import sys
import types
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "formhp"))

import pytest  # noqa: E402

import test_prefetch_deferral_1068 as PD  # noqa: E402
from flliper.srt.managers import scheduler as sch  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _gates():
    PD.PREFETCH_GATE_COUNTS.clear() if hasattr(PD, "PREFETCH_GATE_COUNTS") else None
    yield


# -------------------------------------------------------------------------------------- 1. the presence term of an eligible request
class _Probe:
    def __init__(self, pages=0, boom=False):
        self.pages, self.boom, self.calls = pages, boom, []

    def __call__(self, span, last_hash, prefix_keys, page_keys=None, extra_key=None, raise_on_error=False):
        self.calls.append(raise_on_error)
        if self.boom:
            if raise_on_error:
                raise RuntimeError("store down")
            return 0                                    # the real probe's answer to an error
        return self.pages


def _sched(limited=True, probe=None):
    cc = types.SimpleNamespace(prefetch_rate_limited=lambda: limited, store_presence_pages=probe)
    return types.SimpleNamespace(tree_cache=types.SimpleNamespace(cache_controller=cc), page_size=64)


def _term(s, probe, monkeypatch):
    real = sch._pdflip_store_presence

    def fake(sched, req, p, tokens, last_hash, prefix_keys, matched_len, generation, strict=False):
        pages = p([1], last_hash, prefix_keys, **({"raise_on_error": True} if strict else {}))
        return bool(pages)

    monkeypatch.setattr(sch, "_pdflip_store_presence", fake)
    return sch._pdflip_rate_presence_term(s, types.SimpleNamespace(rid="r"), [1, 2, 3], "h", None, 0)


def test_the_term_is_false_only_when_the_budget_is_full_and_the_store_holds_nothing(monkeypatch):
    p = _Probe(pages=0)
    assert _term(_sched(True, p), p, monkeypatch) is False and p.calls == [True], "asked strictly"
    p = _Probe(pages=7)
    assert _term(_sched(True, p), p, monkeypatch) is True
    p = _Probe(pages=0)
    assert _term(_sched(False, p), p, monkeypatch) is None and p.calls == [], "budget not full: not asked, the term stays"


def test_a_probe_error_is_unknown_never_empty(monkeypatch):
    p = _Probe(boom=True)
    assert _term(_sched(True, p), p, monkeypatch) is None, "the strict probe raises, the term stays as it was"
    assert p.calls == [True]


def test_no_probe_no_controller_or_the_switch_off_leave_the_term(monkeypatch):
    p = _Probe(pages=0)
    assert sch._pdflip_rate_presence_term(types.SimpleNamespace(tree_cache=types.SimpleNamespace(cache_controller=None)), types.SimpleNamespace(rid="r"), [1], "h", None, 0) is None
    assert sch._pdflip_rate_presence_term(_sched(True, None), types.SimpleNamespace(rid="r"), [1], "h", None, 0) is None
    with mock.patch.dict(os.environ, {"FLLIPER_PDFLIP_PREFETCH_RATE_PRESENCE": "0"}):
        assert _term(_sched(True, p), p, monkeypatch) is None and p.calls == []


def test_the_controller_probe_raises_on_error_only_when_asked_to_and_returns_zero_otherwise():
    from flliper.srt.managers.cache_controller import HiCacheController as CC

    fake = types.SimpleNamespace()                       # any failure inside the probe: no storage backend at all
    assert CC.store_presence_pages(fake, [1, 2], "h") == 0, "the old contract: an error reads 0"
    with pytest.raises(Exception):
        CC.store_presence_pages(fake, [1, 2], "h", raise_on_error=True)


def test_the_real_presence_function_passes_the_strict_kw_and_caches_nothing_on_an_error(monkeypatch):
    from flliper.srt.pdflip import presence_fetch_key as pfk

    monkeypatch.setattr(sch, "_pdflip_presence_keys", lambda sched, req, matched_len, n: (None, "own"))
    monkeypatch.setattr(pfk, "span_key", lambda tree, req, tokens: tokens)
    req = types.SimpleNamespace(rid="r", extra_key=None)
    sched = types.SimpleNamespace(tree_cache=None)
    ok = _Probe(pages=3)
    assert sch._pdflip_store_presence(sched, req, ok, [1, 2], "h", None, 0, 1, strict=True) is True and ok.calls == [True]
    ok2 = _Probe(pages=3)
    req2 = types.SimpleNamespace(rid="r2", extra_key=None)
    assert sch._pdflip_store_presence(sched, req2, ok2, [1, 2], "h", None, 0, 1) is True and ok2.calls == [False], "non-strict: the old call"
    boom = _Probe(boom=True)
    req3 = types.SimpleNamespace(rid="r3", extra_key=None)
    with pytest.raises(RuntimeError):
        sch._pdflip_store_presence(sched, req3, boom, [1, 2], "h", None, 0, 1, strict=True)
    assert getattr(req3, "_pp_store_presence_cache", None) is None, "an error is cached as nothing"


def test_the_term_feeds_the_existing_eligibility_term_and_makes_no_decision_of_its_own():
    import inspect

    src = inspect.getsource(sch.Scheduler._prefetch_kvcache)
    i = src.index("_pdflip_rate_presence_term(")
    block = src[i - 400:i + 900]
    assert "if _rp_term is False:\n                locally_eligible = False" in block and "return" not in block.split("_pdflip_rate_presence_term(")[1].split("if not locally_eligible and not group_decides")[0], \
        "no early return and no new collective of its own: the existing exit / vote decides"
    assert "_pdflip_rate_mark_store_empty" not in inspect.getsource(sch.Scheduler._apply_prefetch_deferral), "the rank-local mark-time skip is gone"


# ----------------------------------------------------------------------------------------------- 2. the mark is consumed
def test_the_rate_stalled_mark_is_consumed_like_the_yarn_mark():
    from flliper.srt import formhp_reprefill as rp

    ids = [(7 * i) % 150000 for i in range(6000)]
    rp._MEMO.clear()
    rp._SET.clear()
    req = types.SimpleNamespace(rid="a", origin_input_ids=list(ids), cached_tokens=0, cached_tokens_device=0, cached_tokens_host=0, cached_tokens_storage=0,
                                retracted_stain=False, _rp_rate_stalled=True)
    rp.note_prefill_end(types.SimpleNamespace(rid="twin", origin_input_ids=list(ids), cached_tokens=5 * rp.BLOCK, cached_tokens_device=0, cached_tokens_host=0,
                                              cached_tokens_storage=0, retracted_stain=False))
    first = rp.note_prefill_end(req)
    assert first["cause"] == "prefetch_rate_stalled" and req._rp_rate_stalled is False
    second = rp.note_prefill_end(req)                                 # a later re-prefill of the same request
    assert second["cause"] != "prefetch_rate_stalled"


# --------------------------------------------------------------------------------------------------- 3. the KV census
def test_a_head_held_by_a_rate_or_store_short_mark_is_no_full_uncached_head_of_the_census(monkeypatch):
    import test_formhp_demandheads_1102 as DH
    from flliper.srt import formhp_kv_elastic as ke

    w, _caps = DH._world(monkeypatch)
    hold = DH._r("held", 600, base=10**6)
    ok = DH._r("ok", 700, base=2 * 10**6)
    s = DH._s(waiting=[hold, ok], seats=6, chunk=2000)                # both heads fit one pass: both are counted
    assert ke.demand_census(s).queued_raw == 1300
    hold.prefetch_deferred = "rate_limited"
    assert ke.demand_census(s).queued_raw == 700, "the held head is not counted"
    hold.prefetch_deferred = "store_prefix_short"
    assert ke.demand_census(s).queued_raw == 700
    hold.prefetch_deferred = "host_pool_shortfall"
    assert ke.demand_census(s).queued_raw == 1300, "another mark keeps its old behaviour"
    hold.prefetch_deferred = "rate_limited"
    ok.prefetch_deferred = "store_prefix_short"
    assert ke.demand_census(s).queued_raw == 0


# ------------------------------------------------------------------------------------------------------ 4. the line
def test_the_stalled_line_names_the_floor_and_the_exit(caplog):
    import types as _t

    s = PD._Intake(lambda req: "declined:rate_limited")
    s._pdflip_prefetch_stall_passes = _t.MethodType(sch.Scheduler._pdflip_prefetch_stall_passes, s)
    s._pdflip_note_prefetch_progress = s._stall_witness
    r = PD._Req("slow", seq=1)
    with mock.patch.dict(os.environ, {"FLLIPER_PDFLIP_PREFETCH_STALL_PASSES": "3", "FLLIPER_PDFLIP_PREFETCH_RATE_STALL_MIN_S": "20"}):
        s._add_request_to_queue(r)
        for _ in range(2):
            s._retry_deferred_prefetches()
        with caplog.at_level(logging.WARNING):
            for _ in range(8):
                s._retry_deferred_prefetches()
                if r.prefetch_deferred is None:
                    break
    lines = [rec.getMessage() for rec in caplog.records if "#1317k PREFETCH DEFER STALLED" in rec.getMessage()]
    assert len(lines) == 1 and "floor_s=20" in lines[0] and "exit=passes_and_floor" in lines[0], lines


# ------------------------------------------------------------------------- 5. second review (13.11.): A1 prescribed reads, A2 strict key, A3 one count
def test_a1_a_prescribed_read_bounded_by_a_told_never_gets_the_rate_presence_term(monkeypatch):
    """A1: follower / told reads (``limit_tokens``) are taken out of the rate brake on purpose (S90 ``prescribed``); with a full budget and a probe of 0 the term must not make them 'store holds nothing'."""
    p = _Probe(pages=0)
    real = sch._pdflip_store_presence

    def fake(sched, req, pr, tokens, last_hash, prefix_keys, matched_len, generation, strict=False):
        return bool(pr([1], last_hash, prefix_keys, **({"raise_on_error": True} if strict else {})))

    monkeypatch.setattr(sch, "_pdflip_store_presence", fake)
    s = _sched(True, p)
    r = types.SimpleNamespace(rid="r")
    assert sch._pdflip_rate_presence_term(s, r, [1, 2, 3], "h", None, 0, limit_tokens=2048) is None and p.calls == [], "told read: not asked, the term stays"
    assert sch._pdflip_rate_presence_term(s, r, [1, 2, 3], "h", None, 0, limit_tokens=0) is None and p.calls == [], "a told of 0 is a told too"
    assert sch._pdflip_rate_presence_term(s, r, [1, 2, 3], "h", None, 0) is False and p.calls == [True], "an ordinary read: the term as before"
    assert sch._pdflip_rate_presence_term(s, r, [1, 2, 3], "h", None, 0, limit_tokens=None) is False
    del real


def test_a1_the_call_site_passes_the_told_on(monkeypatch):
    import inspect

    src = inspect.getsource(sch.Scheduler._prefetch_kvcache)
    assert "_pdflip_rate_presence_term(self, req, _new_input_tokens, _last_hash, _prefix_keys, _matched_len, limit_tokens)" in src


def test_a2_a_nonstrict_zero_that_was_an_error_is_not_read_back_as_empty_by_the_strict_ask(monkeypatch):
    from flliper.srt.pdflip import presence_fetch_key as pfk

    monkeypatch.setattr(sch, "_pdflip_presence_keys", lambda sched, req, matched_len, n: (None, "own"))
    monkeypatch.setattr(pfk, "span_key", lambda tree, req, tokens: tokens)
    sched = types.SimpleNamespace(tree_cache=None)
    req = types.SimpleNamespace(rid="r", extra_key=None)
    boom = _Probe(boom=True)
    assert sch._pdflip_store_presence(sched, req, boom, [1, 2], "h", None, 0, 1) is False, "the #950 path: an error reads 0 = absent (as before)"
    assert boom.calls == [False]
    with pytest.raises(RuntimeError):
        sch._pdflip_store_presence(sched, req, boom, [1, 2], "h", None, 0, 1, strict=True)
    assert boom.calls == [False, True], "the strict ask went to the probe, it did not read the non-strict error back from the cache"
    ok = _Probe(pages=2)
    assert sch._pdflip_store_presence(sched, req, ok, [1, 2], "h", None, 0, 1, strict=True) is True
    assert sch._pdflip_store_presence(sched, req, ok, [1, 2], "h", None, 0, 1, strict=True) is True and ok.calls == [True], "the same strict ask is cached"


def test_a3_the_rate_empty_exit_is_counted_once_by_the_existing_exit_not_by_a_gate_of_its_own():
    import inspect

    src = inspect.getsource(sch.Scheduler._prefetch_kvcache)
    block = src.split("_pdflip_rate_presence_term(")[1].split("if not locally_eligible and not group_decides")[0]
    assert "_note_prefetch_gate(" not in block, "the request leaves through store_absent / the vote, which count it"
    assert "rate_store_empty" not in src
