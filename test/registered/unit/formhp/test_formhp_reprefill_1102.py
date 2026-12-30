"""FORMHP-REPREFILL (the complaint no. 1): one line per request at the prefill end -- tokens computed again that the server had computed before, and why.
Pinned: the arithmetic (matched / computed / lost), the three 'known' sources (hwm of the queue reach, the session memo of earlier prompts, both), the causes from
the marks the other modules leave (L2-LOST verdicts, ANCHOR-ONLY-READ misses), the one-minute sum, the switch, rank gating, that nothing raises into the scheduler,
and that the three call sites are wired (prefill end, L2-LOST line, anchor read)."""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import inspect
import types

import pytest

from flliper.srt import formhp_reprefill as rp
from flliper.test.pace import pace  # noqa: E402


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    rp._MEMO.clear()
    rp._SET.clear()
    rp._AGG.update(t0=None, reqs=0, computed=0, lost=0, lost_reqs=0, ms=0.0, by={})
    monkeypatch.delenv("FLLIPER_FORMHP_REPREFILL", raising=False)
    yield


def _req(rid, ids, cached=0, **kw):
    r = types.SimpleNamespace(rid=rid, origin_input_ids=list(ids), cached_tokens=cached, cached_tokens_device=0, cached_tokens_host=0, cached_tokens_storage=0,
                              retracted_stain=False)
    for k, v in kw.items():
        setattr(r, k, v)
    return r


def _prompt(seed, n):
    return [(seed * 7919 + i * 31) % 150000 for i in range(n)]


def test_a_fully_cached_continuation_loses_nothing():
    lines = []
    r = rp.note_prefill_end(_req("a", _prompt(1, 5000), cached=4096), log=lambda *a: lines.append(a))
    assert (r["matched"], r["computed"], r["lost"], r["cause"]) == (4096, 904, 0, "-")
    assert lines and lines[0][1] == rp.MARK


def test_the_session_memo_names_a_prefix_computed_before_and_the_tree_no_longer_had(monkeypatch):
    base = _prompt(2, 6000)
    rp.note_prefill_end(_req("turn1", base, cached=0))                       # turn 1: all new
    turn2 = base + _prompt(3, 2500)                                          # turn 2: the same session, grown
    r = rp.note_prefill_end(_req("turn2", turn2, cached=0))                  # the tree lost it: matched 0
    assert r["session"] == 5 * rp.BLOCK and r["lost"] == 5 * rp.BLOCK and r["computed"] == len(turn2)
    assert r["cause"] == "tree_miss_known_session"
    r3 = rp.note_prefill_end(_req("turn3", turn2 + _prompt(4, 1500), cached=7 * rp.BLOCK))   # partly cached: only the rest counts
    assert r3["matched"] == 7 * rp.BLOCK and r3["lost"] == max(0, r3["session_prefix_known"] - 7 * rp.BLOCK)


def test_a_different_text_is_new_text_not_a_loss():
    rp.note_prefill_end(_req("a", _prompt(5, 5000)))
    r = rp.note_prefill_end(_req("b", _prompt(6, 5000)))
    assert r["session"] == 0 and r["lost"] == 0 and r["cause"] == "-"


def test_the_queue_reach_high_water_mark_is_a_known_source_with_its_causes():
    r = rp.note_prefill_end(_req("q", _prompt(7, 9000), cached=1000, _l2l_hwm=6000, _rp_l2lost=("reread", "declined:store_absent/None")))
    assert (r["lost"], r["cause"]) == (5000, "l2lost_declined:store_absent")
    r = rp.note_prefill_end(_req("q2", _prompt(8, 9000), cached=0, _l2l_hwm=3000, _rp_l2lost=("reread", "issued/deferred")))
    assert (r["lost"], r["cause"]) == (3000, "l2lost_read_short")
    r = rp.note_prefill_end(_req("q3", _prompt(9, 9000), cached=0, _l2l_hwm=3000, _rp_l2lost=("scope", "-")))
    assert r["cause"] == "l2lost_scope"
    r = rp.note_prefill_end(_req("q4", _prompt(10, 9000), cached=0, _l2l_hwm=3000))
    assert r["cause"] == "lost_while_queued"
    r = rp.note_prefill_end(_req("q5", _prompt(11, 9000), cached=0, _l2l_hwm=3000, _rp_anchor=("match-shallower", "store_absent", 2048, 0)))
    assert r["cause"] == "anchor_miss:store_absent"
    r = rp.note_prefill_end(_req("q6", _prompt(12, 9000), cached=0, _l2l_hwm=3000, _rp_anchor=("match-shallower", "attach", 2048, 1)))
    assert r["cause"] == "lost_while_queued"                                  # an attached anchor is not a miss


def test_lost_is_never_more_than_computed_and_a_short_prompt_has_no_block_chain():
    r = rp.note_prefill_end(_req("s", _prompt(13, 500), cached=0, _l2l_hwm=90000))
    assert r["lost"] == 500 and rp.block_chain(list(range(500))) == []


def test_the_one_minute_sum_lists_the_causes_and_resets():
    lines = []
    log = lambda *a: lines.append(a[0] % a[1:])   # noqa: E731
    rp.note_prefill_end(_req("a", _prompt(14, 9000), cached=0, _l2l_hwm=4000), now=100.0, log=log)
    rp.note_prefill_end(_req("b", _prompt(15, 9000), cached=1000), now=130.0, log=log)
    assert not any("-MIN" in l for l in lines)
    rp.note_prefill_end(_req("c", _prompt(16, 9000), cached=0, _l2l_hwm=2000, _rp_l2lost=("reread", "declined:store_absent/None")), now=161.0, log=log)
    mins = [l for l in lines if "FORMHP-REPREFILL-MIN" in l]
    assert len(mins) == 1 and "reqs=3" in mins[0] and "lost=6000" in mins[0] and "lost_reqs=2" in mins[0]
    assert "lost_while_queued:4000" in mins[0] and "l2lost_declined:store_absent:2000" in mins[0]
    assert rp._AGG["reqs"] == 0


def test_the_chain_is_a_prefix_hash_the_memo_is_bounded_and_bisection_finds_the_shared_blocks():
    a = _prompt(20, 9 * rp.BLOCK + 17)
    ca = rp.block_chain(a)
    assert len(ca) == 9 and len(set(ca)) == 9
    b = list(a[:4 * rp.BLOCK]) + _prompt(21, 5 * rp.BLOCK)     # shares exactly the first four blocks
    cb = rp.block_chain(b)
    assert ca[:4] == cb[:4] and ca[4] != cb[4]
    rp.remember(ca)
    assert rp.session_known(cb) == 4 * rp.BLOCK and rp.session_known(ca) == 9 * rp.BLOCK and rp.session_known(rp.block_chain(_prompt(22, 8192))) == 0
    for i in range(rp.MEMO_MAX + 5):                            # bounded: the oldest prompts leave the memo and the set
        rp.remember(rp.block_chain(_prompt(100 + i, 2 * rp.BLOCK)))
    assert len(rp._MEMO) == rp.MEMO_MAX and rp.session_known(ca) == 0
    assert sum(rp._SET.values()) == sum(len(c) for c in rp._MEMO.values())


def test_the_census_costs_under_2_ms_at_one_million_tokens_and_a_non_zero_rank_does_no_work():
    import time

    from array import array

    ids = _prompt(30, 1_000_000)
    rp.block_chain(ids)                                          # weights built once
    rp.block_chain_exact(array("q", ids))                        # l3 (Befund C): the session memo's exact chain too
    best = 1e9
    for k in range(5):                                           # best of 5: a stray garbage collection over the 1M-token list is not the census
        rq = _req("big%d" % k, ids, cached=0)                    # (the request is built outside the clock: _req copies the list)
        rq.origin_input_ids = array("q", ids)                    # the scheduler's form of the prompt (Req.origin_input_ids is an array('q')): a zero-copy view
        t = time.perf_counter()
        r = rp.note_prefill_end(rq, log=lambda *a: None)
        best = min(best, (time.perf_counter() - t) * 1e3)
    assert r["prompt"] == 1_000_000 and best < 2.0 * pace(), best
    seq = rp._SEQ[0]
    rq = _req("big2", ids, cached=0)
    t = time.perf_counter()
    assert rp.note_prefill_end(rq, rank0=False) is None
    assert (time.perf_counter() - t) * 1e3 < 0.5 and rp._SEQ[0] == seq   # returned before any work, nothing remembered


def test_the_switch_rank_gating_and_robustness(monkeypatch):
    lines = []
    monkeypatch.setenv("FLLIPER_FORMHP_REPREFILL", "0")
    assert rp.note_prefill_end(_req("x", _prompt(17, 5000)), log=lambda *a: lines.append(a)) is None and not lines and not rp._MEMO
    monkeypatch.delenv("FLLIPER_FORMHP_REPREFILL")
    assert rp.note_prefill_end(_req("y", _prompt(18, 5000)), rank0=False, log=lambda *a: lines.append(a)) is None and not lines   # a non-zero rank: no work
    assert rp.note_prefill_end(types.SimpleNamespace(rid="broken")) is None   # no origin_input_ids: swallowed


def test_the_call_sites_are_wired():
    from flliper.srt.managers.scheduler_components import batch_result_processor as brp
    from flliper.srt.mem_cache import unified_radix_cache as urc
    from flliper.srt.pdflip import l2_lost_reread as l2l

    assert "_formhp_reprefill.note_prefill_end(req" in inspect.getsource(brp.BatchResultProcessorMixin.process_batch_result_prefill) \
        if hasattr(brp, "BatchResultProcessorMixin") else "_formhp_reprefill.note_prefill_end(req" in inspect.getsource(brp)
    assert "req._rp_l2lost = (kind, str(verdict))" in inspect.getsource(l2l._line)
    assert "req._rp_anchor = (site, how, int(depth), int(ok))" in inspect.getsource(urc.UnifiedRadixCache._pdflip_aor_read_attach_body)
    req = types.SimpleNamespace(rid="r", prefix_indices=[], host_hit_length=0)
    l2l._line("reread", req, 100, "declined:store_absent/None", hwm=500)
    assert req._rp_l2lost == ("reread", "declined:store_absent/None")


def test_a_rate_stalled_admission_is_named_not_filed_under_tree_miss():
    """formhp-treemiss-1113 (B4 rid daa75f5c: prompt 123 223, matched 0, lost 122 880, ``#1317k PREFETCH DEFER STALLED arm=rate``): the mark the scheduler leaves names the cause"""
    base = _prompt(5, 6000)
    rp.note_prefill_end(_req("twin", base, cached=base and 5 * rp.BLOCK))      # the twin that WAS served from the store
    r = rp.note_prefill_end(_req("stalled", base, cached=0, _rp_rate_stalled=True))
    assert r["lost"] == 5 * rp.BLOCK and r["cause"] == "prefetch_rate_stalled"
    r = rp.note_prefill_end(_req("plain", base, cached=0))
    assert r["cause"] == "tree_miss_known_session", "without the mark the generic cause is unchanged"
    assert rp.classify(0, 0, 0, 0, None, None, rate_stalled=True) == "-", "no loss, no cause"
    assert rp.classify(4096, 0, 0, 4096, None, None, None, True, True) == "yarn_stage", "the wanted stage change still wins"
    assert rp.classify(4096, 0, 0, 4096, ("m", "store_miss", 0, 0), None, None, False, True) == "prefetch_rate_stalled", "the named scheduler mark wins over the generic anchor class"
