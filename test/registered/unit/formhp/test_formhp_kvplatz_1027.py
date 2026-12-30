# SPDX-License-Identifier: Apache-2.0
"""formhp-kvplatz-1027: GiB on the 5090 for KV or for experts, decided by tokens/s. CPU only.

Pinned:
  (a) the Form B census counts a prompt prefix that another request holds in tree pages on the card ONCE (formb71: 62 new
      tokens priced as 168766 grew 458752->524288 and demoted 432 host experts); the credit is bounded by both requests'
      committed tree prefix; an unmatched queued request is credited only against a RUNNING holder; the NO_TOKEN guard takes
      the credit back only for a request that fit by the census; ``FLLIPER_FORMHP_KV_SHARE=0`` is the old count;
  (b) the demotion's price per window (heat share -> distinct-touch probability x TIER-COST), the tokens/s verdict
      ``n x d <= T``, the gate in ``scheduler_tick``: the running requests' part always grows, the queue's part waits when it
      does not pay and goes after ``FLLIPER_FORMHP_KV_GROW_DEFER_S``; ``admit_watch`` compares a request's own new tokens.
"""

from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest

import test_formhp_kv_elastic_1026 as kt
from flliper.srt import formhp_kv_elastic as ke
from flliper.srt.pdflip import d_mem_share as dms
from flliper.srt.pdflip import d_seat_vram as V
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _reset():
    ke.set_boot_tokens(None)
    ke.install(None)
    yield
    ke.set_boot_tokens(None)
    ke.install(None)


def _r(rid, prompt, prot=0, out=0):
    return types.SimpleNamespace(rid=rid, origin_input_ids=list(prompt), output_ids=[1] * out, cache_protected_len=prot)


def _s(running=(), waiting=(), page=1, seats=6):
    return types.SimpleNamespace(
        running_batch=types.SimpleNamespace(reqs=list(running), batch_is_full=True), waiting_queue=list(waiting),
        chunked_req=None, page_size=page, token_to_kv_pool_allocator=object(),
        server_args=types.SimpleNamespace(max_running_requests=seats, chunked_prefill_size=0, speculative_algorithm=None))


# ------------------------------------------------------------------------------------------------------------------------------
# (a) the census
# ------------------------------------------------------------------------------------------------------------------------------
def test_pair_credit_bounds():
    # running holder, queued twin matched: min(LCP, P_a, P_b), page-floored
    assert ke.pair_credit(168766, True, 168704, False, 168704, 64) == 168704
    # queued twin not matched yet: credited against a RUNNING holder only (its tree prefix is locked on the card)
    assert ke.pair_credit(168766, True, 168704, False, 0, 64) == 168704
    assert ke.pair_credit(168766, False, 168704, False, 0, 64) == 0
    # a holder without a committed prefix, or a queued holder without a match: nothing
    assert ke.pair_credit(5000, True, 0, False, 5000, 64) == 0
    # two running: both prefixes bound it
    assert ke.pair_credit(107423, True, 107392, True, 99456, 64) == 99456


def test_repro_formb71_twin_of_a_running_request_is_counted_once():
    # FORMHP-KVELASTIC waiting rid=8e3b23f price=172926 used=384114 ... -> grow 458752->524288;
    # #969 EXTENT ('8e3b23f...', 168704, 168766, 168704, 62): 62 new tokens, the prefix the running 169fa4a3's locked pages
    p = list(range(168766))
    a = _r("169fa4a3", p, prot=168704, out=175)
    twin_a, twin_b = list(range(10**6, 10**6 + 107289)), list(range(10**6, 10**6 + 107264)) + [7] * 159
    b1 = _r("1bd4207f", twin_a, prot=107264)
    b2 = _r("f14af0b7", twin_b, prot=107264)
    q = _r("8e3b23f1", p, prot=168704)
    s = _s(running=[a, b1, b2], waiting=[q], page=64)
    c = ke.census(s, [a, b1, b2], [q], 64)
    assert c.used_raw == 168766 + 175 + 107289 + 107423 and c.queued_raw == 168766
    assert c.credits == {"f14af0b7": 107264, "8e3b23f1": 168704}
    assert c.used == c.used_raw - 107264 and c.queued == 62


def test_switch_off_counts_every_prompt_whole(monkeypatch):
    p = list(range(5000))
    s = _s(page=64)
    monkeypatch.setenv("FLLIPER_FORMHP_KV_SHARE", "0")
    c = ke.census(s, [_r("a", p, prot=4992)], [_r("b", p, prot=4992)], 64)
    assert (c.used, c.queued, c.credits) == (5000, 5000, {})


def test_other_extra_key_is_another_tree_path():
    p = list(range(5000))
    a, b = _r("a", p, prot=4992), _r("b", p, prot=4992)
    b.extra_key = "lora-x"
    c = ke.census(_s(page=64), [a], [b], 64)
    assert c.queued == 5000


def _tick_world(monkeypatch, defer_s=0.0):
    """The fake card of the kv_elastic tests; ``defer_s`` 0 = the (b) gate off (the (a) tests count tokens only)."""
    monkeypatch.setattr(ke, "grow_defer_s", lambda: defer_s)
    w = kt._world()
    ke.install(w.ex)
    caps = []
    monkeypatch.setattr(V, "_engage_kv_cap", lambda alloc, tokens, page: caps.append(tokens) or tokens)
    monkeypatch.setattr(V, "max_live_page", lambda alloc: 0)
    monkeypatch.setattr(ke, "resolved_stage_tokens", lambda env=None: (1000, 4000, 7000))
    return w, caps


def test_repro_formb71_scheduler_tick_does_not_grow_for_a_shared_prefix(monkeypatch):
    w, caps = _tick_world(monkeypatch)
    p = list(range(3000))
    run = _r("run", p, prot=3000)
    s = _s(running=[run])
    ke.scheduler_tick(s)  # the running request's own KV: the mandatory grow
    assert w.ex.tokens == 4000 and caps == [4000]
    s.waiting_queue = [_r("twin", p, prot=0)]  # arrives, not matched yet: its whole prompt is the running one's prefix
    ke.scheduler_tick(s)
    assert w.ex.tokens == 4000 and w.ex.counters["grow"] == 1 and caps == [4000]
    # the guard: the admission refused it NO_TOKEN although it fit by the census -> credit 0 from the next tick, it grows
    dms.note_refused(s, s.waiting_queue[0])
    ke.scheduler_tick(s)
    assert w.ex.tokens == 7000 and caps == [4000, 7000]


def test_refusal_of_a_request_that_did_not_fit_keeps_its_credit(monkeypatch):
    w, caps = _tick_world(monkeypatch)
    p = list(range(3000))
    s = _s(running=[_r("run", p, prot=3000)])
    ke.scheduler_tick(s)
    q = _r("q", p + list(range(10**6, 10**6 + 3500)), prot=3000)  # 3500 new tokens: does not fit 4000 beside 3000
    s.waiting_queue = [q]
    w.state["busy"] = "a round is in flight"  # the grow is refused this tick: the request waits, NO_TOKEN expected
    ke.scheduler_tick(s)
    assert w.ex.tokens == 4000 and s._formhp_kvplatz_share.fit["q"] is False
    dms.note_refused(s, q)
    w.state["busy"] = None
    ke.scheduler_tick(s)
    assert w.ex.tokens == 7000 and "q" not in s._formhp_kvplatz_share.guard
    c = ke.census(s, [s.running_batch.reqs[0]], [q], 1)
    assert c.credits.get("q") == 3000


def test_switch_off_grows_for_the_twin(monkeypatch):
    w, caps = _tick_world(monkeypatch)
    monkeypatch.setenv("FLLIPER_FORMHP_KV_SHARE", "0")
    p = list(range(3000))
    s = _s(running=[_r("run", p, prot=3000)])
    ke.scheduler_tick(s)
    s.waiting_queue = [_r("twin", p, prot=3000)]
    ke.scheduler_tick(s)
    assert w.ex.tokens == 7000  # the old count: 3000 + 3000 > 4000


# ------------------------------------------------------------------------------------------------------------------------------
# (b) the price of a demotion and the tokens/s verdict
# ------------------------------------------------------------------------------------------------------------------------------
def test_expert_cost_prices_distinct_touches_by_tier_cost():
    H, P1, C = ke.TIER_HOST, ke.TIER_PEER1, ke.TIER_CPU
    tier = np.array([[H, H, H, P1, P1, C]], np.uint8)
    heat = np.array([[50, 30, 10, 6, 3, 1]], np.float64)  # shares .5 .3 .1 .06 .03 .01
    costs = {"host": 4.0, "peer": 10.0, "cpu": 104.0}
    lookups = 10.0
    steady, imm, n = ke.expert_cost_ms(heat, tier, [(0, 1)], lookups, costs)
    p = lambda s: 1 - np.exp(-s * lookups)
    assert n == 1
    assert imm == pytest.approx(p(0.1) * 100.0 / 1e3)  # the coldest host expert goes to the CPU: cpu - host
    # steady: the coldest GPU expert (a 3080's, share .03) ends on the CPU, the victim's host role goes to a 3080 slot
    assert steady == pytest.approx((p(0.03) * 94.0 + p(0.1) * 6.0) / 1e3)
    assert ke.expert_cost_ms(heat, tier, [(1, 1)], lookups, costs)[2] == 0


def test_grow_verdict():
    assert ke.grow_verdict(0, 30.0, 99.0, 0.0, 10.0)[0]  # nothing decodes
    assert ke.grow_verdict(3, 30.0, 10.0, 0.0, 10.0)[0]  # 3 x 10 <= 30: (n+1) T >= n (T + d)
    ok, why = ke.grow_verdict(3, 30.0, 10.5, 0.0, 10.0)
    assert not ok and "waits for a turn end" in why
    assert ke.grow_verdict(3, 30.0, 10.5, 10.0, 10.0)[0]  # never longer than the bound
    assert ke.grow_verdict(3, 30.0, 99.0, 0.0, 0.0)[0]  # 0 = off
    assert ke.grow_verdict(3, None, 99.0, 0.0, 10.0)[0]  # no round time yet


def test_gate_defers_the_queue_part_grows_the_running_part_and_ends_at_the_bound(monkeypatch, caplog):
    w, caps = _tick_world(monkeypatch, defer_s=10.0)
    w.ex.top_k = 4
    w.heat[:, 6:9] = 20.0  # the 3080s hold hot experts: a host victim's steady place is the CPU tier
    monkeypatch.setattr(ke, "tier_costs_us", lambda ex=None: {"host": 4.0, "peer": 10.0, "cpu": 50000.0, "source": "t"})
    run = _r("run", list(range(2500)), prot=2500)
    s = _s(running=[run])
    ke.scheduler_tick(s)
    assert w.ex.tokens == 4000
    clk = ke._RoundClock()
    clk.ema = 10.0  # 1 seat x ~20 ms of demotion > a 10 ms round
    w.ex._round_clock = clk
    s.waiting_queue = [_r("new", list(range(10**6, 10**6 + 3000)))]
    with caplog.at_level("INFO", logger=ke.logger.name):
        ke.scheduler_tick(s)
    assert w.ex.tokens == 4000 and caps == [4000] and w.ex.counters["kvplatz_defer"] == 1
    assert "KVPLATZ verdict=defer" in caplog.text and w.ex.last_refusal.startswith("KVPLATZ")
    assert s._formhp_mem_sched.stage == 1  # rolled back to the mapped stage
    # the bound: after FLLIPER_FORMHP_KV_GROW_DEFER_S the grow goes
    w.ex._kvplatz["since"] -= 11.0
    ke.scheduler_tick(s)
    assert w.ex.tokens == 7000 and caps == [4000, 7000]


def test_gate_never_defers_what_the_running_requests_need(monkeypatch):
    w, caps = _tick_world(monkeypatch, defer_s=10.0)
    w.ex.top_k = 4
    monkeypatch.setattr(ke, "tier_costs_us", lambda ex=None: {"host": 4.0, "peer": 10.0, "cpu": 50000.0, "source": "t"})
    s = _s(running=[_r("run", list(range(2500)), prot=2500)])
    ke.scheduler_tick(s)
    clk = ke._RoundClock()
    clk.ema = 30.0
    w.ex._round_clock = clk
    s.running_batch.reqs[0].output_ids = [1] * 2000  # decode grew it past the mapped stage
    ke.scheduler_tick(s)
    assert w.ex.tokens == 7000


def test_round_clock_counts_only_busy_intervals():
    c = ke._RoundClock()
    c.tick(True, 0.0)
    c.tick(True, 0.030)
    assert c.ema == pytest.approx(30.0)
    c.tick(False, 0.060)
    c.tick(True, 5.0)  # an idle gap is no round
    c.tick(True, 5.040)
    assert c.ema == pytest.approx(0.8 * 30.0 + 0.2 * 40.0)


def test_admit_watch_compares_own_new_tokens(monkeypatch):
    w = kt._world()
    ms = types.SimpleNamespace(stage_tokens=(1000, 4000), stage=1, air_tokens=0)
    w.ex.tokens = 4000
    monkeypatch.setattr(ke, "_admit_wait_s", lambda: 60.0)
    s = _s(running=[_r("run", [0] * 3000)])
    s.page_size = 1
    req = kt._req("twin", 3000, max_new=0, entry=1.0)
    s.waiting_queue = [req]
    s.ipc_channels = kt._Ipc()
    # raw: 3000 used + 3001 > 4000 at the top after 70 s -> waits WITHOUT a deadline (formhp-qmadmit-503-1111: never
    # refused for waiting, only the LONG-WAIT line names it); credited it fits the mapped stage right away: no answer
    assert ke.admit_watch(s, w.ex, ms, used=3000, now=70.0, credits={"twin": 3000}) == []
    assert ke.admit_watch(s, w.ex, ms, used=3000, now=70.0) == []
    assert s.waiting_queue == [req] and s.ipc_channels.sent == []


def _admit_world(monkeypatch, deadline=60.0):
    """A card whose ladder tops out at 4000 KV tokens with the stage AT the top; ``deadline`` replaces the env."""
    w = kt._world()
    ms = types.SimpleNamespace(stage_tokens=(1000, 4000), stage=1, air_tokens=0)
    w.ex.tokens = 4000
    monkeypatch.setattr(ke, "_admit_wait_s", lambda: deadline)
    return w, ms


def _admit_sched(w, ms, running, rid, prompt, entry):
    s = _s(running=running)
    req = kt._req(rid, prompt, max_new=0, entry=entry)
    s.waiting_queue = [req]
    s.ipc_channels = kt._Ipc()
    return s, req


def test_admit_watch_waits_past_the_deadline_and_is_never_refused(monkeypatch):
    # hf6t: two waiting requests (price 473388 / 334236, top 2097152) hit the 120 s deadline at 128.6 s and
    # were refused with 503 while everything they waited for was about to end. Past the naming threshold they WAIT on.
    w, ms = _admit_world(monkeypatch)
    s, req = _admit_sched(w, ms, [_r("run", [0] * 3000)], "twin", 3000, entry=1.0)
    assert ke.admit_watch(s, w.ex, ms, used=3000, now=501.0) == []  # waited 500 s > the 60 s threshold: waits on
    assert s.waiting_queue == [req] and s.ipc_channels.sent == []


def test_admit_watch_waits_with_nothing_running_too(monkeypatch):
    # same squeeze, but no running request: still no refusal -- the adder's own eviction path admits it (ADMIT-DEFECT)
    w, ms = _admit_world(monkeypatch)
    s, req = _admit_sched(w, ms, [], "twin", 3000, entry=1.0)
    assert ke.admit_watch(s, w.ex, ms, used=3000, now=501.0) == []
    assert s.waiting_queue == [req] and s.ipc_channels.sent == []


def test_admit_watch_still_answers_400_when_price_never_fits(monkeypatch):
    w, ms = _admit_world(monkeypatch)
    s, req = _admit_sched(w, ms, [_r("run", [0] * 100)], "big", 6000, entry=1.0)
    assert ke.admit_watch(s, w.ex, ms, used=100, now=10.0) == ["big"]  # price 6001 > top 4000: never fits
    assert s.waiting_queue == [] and s.ipc_channels.sent[-1][0].finished_reason["status_code"] == 400


def test_admit_long_wait_is_named_once_per_rid(monkeypatch, caplog):
    w, ms = _admit_world(monkeypatch)
    s, req = _admit_sched(w, ms, [_r("run", [0] * 3000)], "twin", 3000, entry=1.0)
    with caplog.at_level("INFO", logger=ke.logger.name):
        assert ke.admit_watch(s, w.ex, ms, used=3000, now=70.0) == []   # waited 69 s > 60 s: named once
        assert ke.admit_watch(s, w.ex, ms, used=3000, now=130.0) == []
        assert ke.admit_watch(s, w.ex, ms, used=3000, now=200.0) == []
    assert caplog.text.count("ADMIT-LONG-WAIT rid=twin") == 1
    assert "still waiting by event, never refused (price <= top)" in caplog.text


def test_admit_watch_admits_when_the_census_drops(monkeypatch, caplog):
    # a running request ends -> used drops -> it fits the mapped stage: the FORMHP-KV-WAIT line ends the wait, no refusal
    w, ms = _admit_world(monkeypatch)
    s, req = _admit_sched(w, ms, [_r("run", [0] * 3000)], "twin", 3000, entry=1.0)
    with caplog.at_level("INFO", logger=ke.logger.name):
        assert ke.admit_watch(s, w.ex, ms, used=3000, now=70.0) == []   # LONG-WAIT once
        assert ke.admit_watch(s, w.ex, ms, used=500, now=80.0) == []    # the request ended: fits now, no refusal
    assert caplog.text.count("ADMIT-LONG-WAIT rid=twin") == 1
    assert "kind=admit rid=twin" in caplog.text and w.ex._admit_wait == {}
    assert s.ipc_channels.sent == []


def test_admit_defect_is_named_once_when_nothing_can_end(monkeypatch, caplog):
    # nothing runs, nothing chunks, yet the census holds used=5000 > top 4000 (a census error, a leak, held room):
    # without an end event the wait could stick -- named once as ADMIT-DEFECT, handed to the adder, never refused
    w, ms = _admit_world(monkeypatch)
    s, req = _admit_sched(w, ms, [], "q1", 2000, entry=1.0)
    assert ke.admit_watch(s, w.ex, ms, used=5000, now=10.0) == []
    assert ke.admit_watch(s, w.ex, ms, used=5000, now=30.0) == []
    assert caplog.records  # (at_level below keeps the two kinds apart)
    with caplog.at_level("INFO", logger=ke.logger.name):
        assert ke.admit_watch(s, w.ex, ms, used=5000, now=40.0) == []
    assert caplog.text.count("ADMIT-DEFECT rid=q1") == 1
    assert "never refused" in caplog.text and s.waiting_queue == [req] and s.ipc_channels.sent == []


def test_admit_watch_empty_census_needs_no_marks(monkeypatch, caplog):
    # the real shape with an evictable tree behind it: running empty, chunked None, census used=0 -> the request fits
    # the mapped stage right away, so no waiting branch and no named line of any kind
    w, ms = _admit_world(monkeypatch)
    s, req = _admit_sched(w, ms, [], "q2", 2000, entry=1.0)
    with caplog.at_level("INFO", logger=ke.logger.name):
        assert ke.admit_watch(s, w.ex, ms, used=0, now=10.0) == []
    assert "ADMIT-DEFECT" not in caplog.text and "ADMIT-LONG-WAIT" not in caplog.text
    assert w.ex._admit_wait == {} and s.waiting_queue == [req]


def test_admit_watch_a_chunked_request_is_an_end_event(monkeypatch, caplog):
    # running is empty but a chunked prefill is in flight: its chunk end IS the event -- no DEFECT name, it just waits
    w, ms = _admit_world(monkeypatch)
    s, req = _admit_sched(w, ms, [], "q3", 2000, entry=1.0)
    s.chunked_req = object()
    assert ke.admit_watch(s, w.ex, ms, used=5000, now=10.0) == []
    assert "ADMIT-DEFECT" not in caplog.text and s.waiting_queue == [req]


def test_repro_formb74_queued_probes_on_one_prefix_are_counted_once():
    # formhp-hostslots2-1027, formb74 "KVPLATZ verdict=grow kv 234816->458752 ... running=0 ... queued=404531": four
    # probe prompts on one 117k prefix, none admitted -- the first is admitted first (FCFS) and commits its prompt to tree pages
    pre = list(range(117696))
    qs = [_r(f"q{i}", pre + list(range(10**6 * (i + 1), 10**6 * (i + 1) + 1000))) for i in range(4)]
    c = ke.census(_s(waiting=qs, page=64), [], qs, 64)
    assert c.queued_raw == 4 * 118696
    assert c.queued == 118696 + 3 * 1000  # the prefix once (page-floored LCP 117696), each tail whole
    # an unrelated queued prompt keeps its whole count
    other = _r("o", list(range(5 * 10**7, 5 * 10**7 + 9000)))
    assert ke.census(_s(waiting=qs + [other], page=64), [], qs + [other], 64).queued == c.queued + 9000
