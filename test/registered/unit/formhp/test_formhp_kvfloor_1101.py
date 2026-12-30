# SPDX-License-Identifier: Apache-2.0
"""formhp-kvfloor-1101: the KV stage follows the running seats; the queue head never takes the expert slots below the floor. CPU only.

Pinned (fake card of test_formhp_kv_elastic_1026: stages 1000/4000/7000 tokens give 6/4/3 host slots per layer):
  * 6 sessions x 250k shape, scaled: 2 run, 4 wait -- the machine steps on the RUNNING need, the head is held, the slots
    stay above the floor; the resting (queued) sessions are no need;
  * the hold ends at a turn end (the running set shrinks, the head fits) and at the bound (granted for good);
  * a lone request (the 1M case) is admitted although it takes the slots below the floor; the running requests' own grow
    is never held; a head that fits the mapped stage is never held;
  * ``FLLIPER_FORMHP_KV_FLOOR=0`` is the pre-1101 form (the head grows the stage at once); an unreachable floor stays off.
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


def _r(rid, n, base=0, out=0, prot=0):
    return types.SimpleNamespace(rid=rid, origin_input_ids=list(range(base, base + n)), output_ids=[1] * out,
                                 cache_protected_len=prot)


def _s(running=(), waiting=(), seats=6):
    return types.SimpleNamespace(
        running_batch=types.SimpleNamespace(reqs=list(running), batch_is_full=True), waiting_queue=list(waiting),
        chunked_req=None, page_size=1, token_to_kv_pool_allocator=object(),
        server_args=types.SimpleNamespace(max_running_requests=seats, chunked_prefill_size=0, speculative_algorithm=None))


def _world(monkeypatch, floor=4, wait=30.0, on=True):
    monkeypatch.setattr(ke, "grow_defer_s", lambda: 0.0)
    monkeypatch.setattr(kf, "floor_slots", lambda: floor)
    monkeypatch.setattr(kf, "wait_s", lambda: wait)
    monkeypatch.setattr(kf, "on", lambda: on)
    monkeypatch.setattr(ke, "floor_on", lambda: on)
    monkeypatch.setattr(kf, "_head_price", lambda sched, head, credit: len(head.origin_input_ids) - credit + 100)
    w = kt._world()
    ke.install(w.ex)
    caps = []
    monkeypatch.setattr(V, "_engage_kv_cap", lambda alloc, tokens, page: caps.append(tokens) or tokens)
    monkeypatch.setattr(V, "max_live_page", lambda alloc: 0)
    monkeypatch.setattr(ke, "resolved_stage_tokens", lambda env=None: (1000, 4000, 7000))
    return w, caps


def test_slot_arithmetic_of_the_fake_card(monkeypatch):
    w, _ = _world(monkeypatch)
    assert [w.ex.k_for(t) for t in (1000, 4000, 7000)] == [6, 4, 3]


def test_six_sessions_two_running_the_queue_head_is_held_and_slots_stay(monkeypatch, caplog):
    w, caps = _world(monkeypatch, floor=4)
    running = [_r("a1", 1500, base=0, out=10), _r("a2", 1500, base=10**6, out=10)]  # ~3000 tokens: stage 4000, k=4
    s = _s(running=running)
    ke.scheduler_tick(s)
    assert w.ex.tokens == 4000 and caps == [4000]
    k_before = w.ex.k
    # four resting sessions come back one by one: the head would need 3000 + 2600 + air -> stage 7000, k=3 < floor 4
    s.waiting_queue = [_r(f"q{i}", 2500, base=(i + 3) * 10**6) for i in range(4)]
    with caplog.at_level("INFO", logger=kf.logger.name):
        ke.scheduler_tick(s)
        ke.scheduler_tick(s)
    assert w.ex.tokens == 4000 and caps == [4000] and w.ex.k == k_before == 4  # no grow, no slot taken
    assert w.ex.counters["kvfloor_hold"] == 1
    assert "FORMHP-KV-FLOOR hold rid=q0" in caplog.text and "slots_per_layer 4 -> 3 < floor 4" in caplog.text
    assert "running=2 rids=a1,a2" in caplog.text
    assert w.ex.last_refusal.startswith("KV-FLOOR")
    assert kf.is_held(w.ex, s.waiting_queue[0]) and not kf.is_held(w.ex, s.waiting_queue[1])
    # the machine did not take the held request into its need: the stage the running seats need stays the mapped one
    assert s._formhp_mem_sched.stage == 1


def test_turn_end_releases_the_head_without_a_grow(monkeypatch, caplog):
    w, caps = _world(monkeypatch, floor=4)
    running = [_r("a1", 1500, out=10), _r("a2", 1500, base=10**6, out=10)]
    s = _s(running=running)
    ke.scheduler_tick(s)
    s.waiting_queue = [_r("q0", 2300, base=5 * 10**6)]
    ke.scheduler_tick(s)
    assert w.ex.counters["kvfloor_hold"] == 1
    s.running_batch.reqs = [running[0]]  # a2's turn ended: the head (2400) + a1 (1510) + air fits the mapped 4000 (1510 + 2400 + air)
    with caplog.at_level("INFO", logger=kf.logger.name):
        ke.scheduler_tick(s)
    assert w.ex.tokens == 4000 and caps == [4000]
    assert "FORMHP-KV-FLOOR release rid=q0" in caplog.text and "fits the mapped stage" in caplog.text
    assert not kf.is_held(w.ex, s.waiting_queue[0])


def test_the_bound_grants_the_head_for_good(monkeypatch, caplog):
    w, caps = _world(monkeypatch, floor=4, wait=30.0)
    running = [_r("a1", 1500, out=10), _r("a2", 1500, base=10**6, out=10)]
    s = _s(running=running)
    ke.scheduler_tick(s)
    s.waiting_queue = [_r("q0", 2500, base=5 * 10**6)]
    ke.scheduler_tick(s)
    assert w.ex.tokens == 4000
    w.ex._kvfloor["first"]["q0"] -= 31.0
    with caplog.at_level("INFO", logger=kf.logger.name):
        ke.scheduler_tick(s)
    assert w.ex.tokens == 7000 and caps == [4000, 7000]  # the grow goes: the floor is a plan target
    assert w.ex.counters["kvfloor_bound"] == 1 and "plan target" in caplog.text
    assert "q0" in w.ex._kvfloor["granted"]


def test_the_wait_budget_is_one_per_request_across_episodes(monkeypatch, caplog):
    # 230t: the head flapped (another head / a tick that fits) and the 30 s timer restarted ("0.0/30 s" thrice)
    w, caps = _world(monkeypatch, floor=4, wait=30.0)
    running = [_r("a1", 1500, out=10), _r("a2", 1500, base=10**6, out=10)]
    s = _s(running=running)
    ke.scheduler_tick(s)
    q0, q1 = _r("q0", 2500, base=5 * 10**6), _r("q1", 2500, base=6 * 10**6)
    s.waiting_queue = [q0, q1]
    ke.scheduler_tick(s)
    assert w.ex.counters["kvfloor_hold"] == 1
    t0 = w.ex._kvfloor["first"]["q0"]
    s.waiting_queue = [q1, q0]  # the order flips: q1 is the head
    ke.scheduler_tick(s)
    assert w.ex.counters["kvfloor_hold"] == 2
    s.waiting_queue = [q0, q1]  # and back: q0's budget was NOT restarted
    ke.scheduler_tick(s)
    assert w.ex._kvfloor["first"]["q0"] == t0 and w.ex.counters["kvfloor_hold"] == 2  # per request, not per episode
    w.ex._kvfloor["first"]["q0"] -= 31.0
    w.ex._kvfloor["first"]["q1"] -= 31.0
    with caplog.at_level("INFO", logger=kf.logger.name):
        ke.scheduler_tick(s)
    assert "q0" in w.ex._kvfloor["granted"] and w.ex.tokens == 7000
    # granted for good: no second hold for q0 even if the picture changes again
    assert not kf.is_held(w.ex, q0)


def test_a_release_by_fit_does_not_refill_the_budget(monkeypatch):
    w, caps = _world(monkeypatch, floor=4, wait=30.0)
    running = [_r("a1", 1500, out=10), _r("a2", 1500, base=10**6, out=10)]
    s = _s(running=running)
    ke.scheduler_tick(s)
    q0 = _r("q0", 2300, base=5 * 10**6)
    s.waiting_queue = [q0]
    ke.scheduler_tick(s)
    t0 = w.ex._kvfloor["first"]["q0"]
    s.running_batch.reqs = [running[0]]  # fits for a tick (a2 ended)
    ke.scheduler_tick(s)
    assert not kf.is_held(w.ex, q0)
    s.running_batch.reqs = list(running)  # a new neighbour: held again, from the FIRST hold
    ke.scheduler_tick(s)
    assert kf.is_held(w.ex, q0) and w.ex._kvfloor["first"]["q0"] == t0 and w.ex.counters["kvfloor_hold"] == 1


def test_k_is_a_transient_value_and_never_writes_the_room(monkeypatch):
    w, _ = _world(monkeypatch)
    w.ex.transient = 777  # a chunk room is lent
    seen = []
    real = type(w.ex).k_at
    monkeypatch.setattr(type(w.ex), "k_at", lambda self, t, g, x: seen.append((self.transient, x)) or real(self, t, g, x))
    got = kf._k(w.ex, 4000)
    assert w.ex.transient == 777 and seen == [(777, 0)]  # explicit room 0, the field untouched
    w.ex.transient = 0
    assert got == w.ex.k_for(4000)
    w.ex.transient = 777
    assert w.ex.k_for(4000) == real(w.ex, 4000, None, 777)  # k_for keeps judging with the lent room


def test_a_lone_request_may_go_below_the_floor(monkeypatch):
    # the 1M case, scaled: nothing runs, the head needs stage 7000 (k=3 < floor 4) -- admitted, the stage goes below the floor
    w, caps = _world(monkeypatch, floor=4)
    s = _s(running=[], waiting=[_r("big", 6000)])
    ke.scheduler_tick(s)
    assert w.ex.tokens == 7000 and "kvfloor_hold" not in w.ex.counters
    assert not kf.is_held(w.ex, s.waiting_queue[0])


def test_the_running_requests_own_grow_is_never_held(monkeypatch):
    w, caps = _world(monkeypatch, floor=4)
    run = _r("a1", 1500, out=10)
    s = _s(running=[run], waiting=[_r("q0", 2500, base=10**6)])
    ke.scheduler_tick(s)
    assert w.ex.tokens == 4000
    run.output_ids = [1] * 4500  # decode grew a1 past the stage: its own KV, even below the floor
    ke.scheduler_tick(s)
    assert w.ex.tokens == 7000 and w.ex.k == 3


def test_a_head_above_the_floor_is_charged(monkeypatch):
    w, caps = _world(monkeypatch, floor=3)
    s = _s(running=[_r("a1", 1500, out=10)], waiting=[_r("q0", 2500, base=10**6)])
    ke.scheduler_tick(s)
    assert w.ex.tokens == 7000 and "kvfloor_hold" not in w.ex.counters  # k=3 >= floor 3


def test_switch_off_is_the_old_form(monkeypatch):
    w, caps = _world(monkeypatch, floor=4, on=False)
    running = [_r("a1", 1500, out=10), _r("a2", 1500, base=10**6, out=10)]
    s = _s(running=running)
    ke.scheduler_tick(s)
    s.waiting_queue = [_r("q0", 2500, base=5 * 10**6)]
    ke.scheduler_tick(s)
    assert w.ex.tokens == 7000 and "kvfloor_hold" not in w.ex.counters


def test_an_unreachable_floor_stays_off_and_is_named_once(monkeypatch, caplog):
    w, caps = _world(monkeypatch, floor=100)  # the first stage gives 6 slots
    running = [_r("a1", 1500, out=10)]
    s = _s(running=running, waiting=[])
    ke.scheduler_tick(s)
    s.waiting_queue = [_r("q0", 2500, base=10**6)]
    with caplog.at_level("INFO", logger=kf.logger.name):
        ke.scheduler_tick(s)
        ke.scheduler_tick(s)
    assert w.ex.tokens == 7000 and caplog.text.count("is not reachable") == 1


def test_verdict_pure():
    assert kf.verdict(0, 2, 4, 0.0, 30.0, False)[0]
    assert kf.verdict(3, 2, 4, 0.0, 30.0, True)[0]
    assert kf.verdict(3, 4, 4, 0.0, 30.0, False)[0]
    assert not kf.verdict(3, 3, 4, 0.0, 30.0, False)[0]
    assert kf.verdict(3, 3, 4, 30.0, 30.0, False)[0]
    assert kf.verdict(3, 3, 4, 0.0, 0.0, False)[0]


# ------------------------------------------------------------------------------------------------------------------------------
# formhp-stagefallback-1101 (230t rid 8c0515ca: 128 x "stage 917504 needs more KV + GDN anchor bytes than every host slot frees")
# ------------------------------------------------------------------------------------------------------------------------------
def _room_world(monkeypatch, room_bytes, stages=(1000, 4000, 7000)):
    w, caps = _world(monkeypatch, floor=0, on=False)  # the floor is not the subject here
    monkeypatch.setattr(ke, "resolved_stage_tokens", lambda env=None: tuple(stages))

    armed = [False]

    def book(sched, ex):  # the pending chunk room the stage grow books with it (formhp-ackroom-1028); from the 2nd stage on
        if not armed[0] or not ex.tokens > 1000:
            armed[0] = True
            return None
        x0 = int(ex.transient)
        ex.transient = int(room_bytes)
        return x0

    monkeypatch.setattr(ke, "stage_takes_pending_room", book)
    return w, caps


def test_stage_with_a_room_nobody_pays_grows_alone(monkeypatch, caplog):
    # fake card: stage 7000 needs 600 B (3 slots), freed(k) = (6-k)*200; a 500 B room on top needs 1100 > freed(1) = 1000
    w, caps = _room_world(monkeypatch, room_bytes=500)
    s = _s(running=[_r("a1", 1500, out=10), _r("a2", 1500, base=10**6, out=10)])
    ke.scheduler_tick(s)
    assert w.ex.tokens == 4000
    s.waiting_queue = [_r("q0", 2500, base=5 * 10**6)]
    with caplog.at_level("INFO", logger=ke.logger.name):
        ke.scheduler_tick(s)
    assert w.ex.tokens == 7000 and w.ex.k == 3 and caps[-1] == 7000  # the stage alone, the room was NOT booked into it
    assert int(w.ex.transient) == 0
    assert "FORMHP-KVELASTIC stage-fallback 4000->7000 (asked 7000): the stage alone" in caplog.text
    assert w.ex.counters["stage_fallback"] == 1


def test_off_switch_keeps_the_old_refusal(monkeypatch):
    w, caps = _room_world(monkeypatch, room_bytes=500)
    monkeypatch.setattr(ke, "stage_fallback_on", lambda: False)
    s = _s(running=[_r("a1", 1500, out=10), _r("a2", 1500, base=10**6, out=10)])
    ke.scheduler_tick(s)
    s.waiting_queue = [_r("q0", 2500, base=5 * 10**6)]
    ke.scheduler_tick(s)
    assert w.ex.tokens == 4000 and w.ex.counters["refused"] >= 1 and "stage_fallback" not in w.ex.counters


def _refuse_from(monkeypatch, w, lo):
    """``grow`` refuses every stage >= ``lo`` as no host slot count paying it (the real cause: KV + GDN anchor bytes beyond the arena)."""
    real = type(w.ex).grow

    def grow(self, tokens_to, **kw):
        if int(tokens_to) >= lo:
            raise ke.ElasticUnpayable(f"stage {int(tokens_to)} needs more KV + GDN anchor bytes than every host slot frees")
        return real(self, tokens_to, **kw)

    monkeypatch.setattr(type(w.ex), "grow", grow)


def test_two_heads_unpayable_falls_to_the_stage_the_first_head_needs(monkeypatch, caplog):
    # stages 1000/4000/5500/7000; the machine asks for 7000 (two heads), 7000 is unpayable even alone -> 5500 holds running + head 1
    w, caps = _room_world(monkeypatch, room_bytes=500, stages=(1000, 4000, 5500, 7000))
    s = _s(running=[_r("a1", 1500, out=10)])
    ke.scheduler_tick(s)
    assert w.ex.tokens == 4000
    _refuse_from(monkeypatch, w, 7000)
    s.waiting_queue = [_r("q0", 2400, base=5 * 10**6), _r("q1", 2400, base=6 * 10**6)]
    with caplog.at_level("INFO", logger=ke.logger.name):
        ke.scheduler_tick(s)
    assert w.ex.tokens == 5500 and caps[-1] == 5500
    assert "stage-fallback 4000->5500 (asked 7000): the lower stage 5500" in caplog.text
    assert s._formhp_mem_sched.stage == 2  # the machine knows where it stands, the next tick asks for the rest again
    assert w.ex.last_refusal and "needs more KV + GDN anchor bytes" in w.ex.last_refusal


def test_a_lower_stage_that_cannot_hold_the_head_is_not_taken(monkeypatch):
    # head 3400 + running 1510 = 4910 > 4000 mapped: stage 5500 holds it, 4000 does not; with 5500+ refused nothing is payable
    w, caps = _room_world(monkeypatch, room_bytes=500, stages=(1000, 4000, 5500, 7000))
    s = _s(running=[_r("a1", 1500, out=10)])
    ke.scheduler_tick(s)
    _refuse_from(monkeypatch, w, 5500)
    s.waiting_queue = [_r("q0", 3400, base=5 * 10**6)]
    ke.scheduler_tick(s)
    assert w.ex.tokens == 4000 and w.ex.counters["refused"] >= 1 and "stage_fallback" not in w.ex.counters
    assert "needs more KV + GDN anchor bytes" in w.ex.last_refusal


def test_only_the_unpayable_subclass_triggers_the_fallback():
    assert ke.is_unpayable_refusal(ke.ElasticUnpayable("stage 7000 needs more KV + GDN anchor bytes than every host slot frees"))
    assert not ke.is_unpayable_refusal(ke.ElasticRefused("stage 7000 needs more KV + GDN anchor bytes than every host slot frees"))
    assert issubclass(ke.ElasticUnpayable, ke.ElasticRefused)  # every `except ElasticRefused` still takes it
