# SPDX-License-Identifier: Apache-2.0
"""formhp-demandheads-1102: the KV census counts the queue heads the NEXT prefill pass can start. CPU only.

230t: ``KVPLATZ verdict=grow kv 786432->917504 slots_per_layer 113->42 ... queued=542138`` for one 367k head and a second
175k head while the first alone fitted the mapped stage; the adder fills one pass in queue order and the head behind a pass-filling
prefill sees ``trunc_len_zero rem_chunk=0`` until that prefill ended. Pinned (fake card of test_formhp_kv_elastic_1026: stages
1000/4000/7000 tokens, 6/4/3 host slots per layer):
  * heads behind a head that fills the pass budget are not counted; the first head always is; short heads all are up to the one that
    crosses the budget; a running chunked request uses the budget first; an unknown budget or the switch off = the queue as it is;
  * scheduler_tick: two long heads no longer grow the stage when the first alone fits, with the switch off they do.
"""

from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

import test_formhp_kv_elastic_1026 as kt
from flliper.srt import formhp_kv_elastic as ke
from flliper.srt import formhp_kv_floor as kf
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


def _r(rid, n, base=0, out=0, prefix=0):
    return types.SimpleNamespace(rid=rid, origin_input_ids=list(range(base, base + n)), output_ids=[1] * out,
                                 cache_protected_len=prefix, prefix_indices=list(range(prefix)))


def _s(running=(), waiting=(), chunk=2000, chunked=None, seats=6):
    return types.SimpleNamespace(
        running_batch=types.SimpleNamespace(reqs=list(running), batch_is_full=True), waiting_queue=list(waiting),
        chunked_req=chunked, page_size=1, token_to_kv_pool_allocator=object(),
        server_args=types.SimpleNamespace(max_running_requests=seats, chunked_prefill_size=chunk, speculative_algorithm=None))


def _world(monkeypatch, on=True):
    monkeypatch.setattr(ke, "grow_defer_s", lambda: 0.0)
    monkeypatch.setattr(ke, "floor_on", lambda: False)
    monkeypatch.setattr(kf, "heads_on", lambda: on)
    w = kt._world()
    ke.install(w.ex)
    caps = []
    monkeypatch.setattr(V, "_engage_kv_cap", lambda alloc, tokens, page: caps.append(tokens) or tokens)
    monkeypatch.setattr(V, "max_live_page", lambda alloc: 0)
    monkeypatch.setattr(ke, "resolved_stage_tokens", lambda env=None: (1000, 4000, 7000))
    return w, caps


def test_a_head_behind_a_pass_filling_prefill_is_not_counted(monkeypatch, caplog):
    w, _ = _world(monkeypatch)
    q = [_r("h0", 2400, base=10**6), _r("h1", 2400, base=2 * 10**6), _r("h2", 100, base=3 * 10**6)]
    with caplog.at_level("INFO", logger=kf.logger.name):
        got = kf.next_tick_heads(_s(waiting=q), w.ex, q)
    assert [r.rid for r in got] == ["h0"]  # h0 (2400 > 2000) fills the pass; h1/h2 start after it
    assert "FORMHP-KV-HEADS counted 1 of 3 free-seat head(s)" in caplog.text and w.ex.counters["heads_cut"] == 1


def test_short_heads_all_count_up_to_the_one_that_crosses_the_budget(monkeypatch):
    w, _ = _world(monkeypatch)
    q = [_r("a", 300), _r("b", 300), _r("c", 1500), _r("d", 300), _r("e", 300)]
    got = kf.next_tick_heads(_s(waiting=q), w.ex, q)
    assert [r.rid for r in got] == ["a", "b", "c"]  # 300 + 300 + 1500 = 2100 >= 2000: c crosses, d/e wait


def test_the_first_head_always_counts_even_behind_a_running_chunked_request(monkeypatch):
    w, _ = _world(monkeypatch)
    ch = _r("ch", 90000, prefix=10000)  # 80000 left: it takes the whole next pass
    q = [_r("h0", 300), _r("h1", 300)]
    got = kf.next_tick_heads(_s(waiting=q, chunked=ch), w.ex, q)
    assert [r.rid for r in got] == ["h0"]


def test_matched_prefix_does_not_use_the_pass(monkeypatch):
    w, _ = _world(monkeypatch)
    q = [_r("h0", 50000, prefix=49800), _r("h1", 600), _r("h2", 5000)]  # 200 + 600 < 2000; h2 crosses
    got = kf.next_tick_heads(_s(waiting=q), w.ex, q)
    assert [r.rid for r in got] == ["h0", "h1", "h2"]


def test_unknown_budget_and_switch_off_keep_the_queue(monkeypatch):
    w, _ = _world(monkeypatch)
    q = [_r("h0", 2400), _r("h1", 2400)]
    assert kf.next_tick_heads(_s(waiting=q, chunk=0), w.ex, q) == q
    monkeypatch.setattr(kf, "heads_on", lambda: False)
    assert kf.next_tick_heads(_s(waiting=q), w.ex, q) == q


def test_demand_census_counts_the_first_head_only(monkeypatch):
    w, _ = _world(monkeypatch)
    run = _r("run", 1500, base=5 * 10**6, out=10, prefix=1500)
    s = _s(running=[run], waiting=[_r("h0", 2400, base=10**6), _r("h1", 2400, base=2 * 10**6)])
    c = ke.demand_census(s)
    assert c.used == 1510 and c.queued == 2400 and c.queued_raw == 2400


def test_tick_no_grow_for_a_second_head_the_first_alone_fits(monkeypatch):
    # running 1510 + head 2400 + air < 4000 (mapped): no grow; the second head (2400) would need stage 7000 (6 -> 3 slots)
    w, caps = _world(monkeypatch)
    run = _r("run", 1500, base=5 * 10**6, out=10, prefix=1500)
    s = _s(running=[run])
    ke.scheduler_tick(s)
    assert w.ex.tokens == 4000
    s.waiting_queue = [_r("h0", 2400, base=10**6), _r("h1", 2400, base=2 * 10**6)]
    ke.scheduler_tick(s)
    assert w.ex.tokens == 4000 and caps == [4000] and w.ex.k == 4


def test_tick_switch_off_grows_for_both_heads(monkeypatch):
    w, caps = _world(monkeypatch, on=False)
    run = _r("run", 1500, base=5 * 10**6, out=10, prefix=1500)
    s = _s(running=[run])
    ke.scheduler_tick(s)
    s.waiting_queue = [_r("h0", 2400, base=10**6), _r("h1", 2400, base=2 * 10**6)]
    ke.scheduler_tick(s)
    assert w.ex.tokens == 7000
