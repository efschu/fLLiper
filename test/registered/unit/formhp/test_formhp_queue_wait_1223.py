"""FORMHP-QUEUE-WAIT (nemochonk-1223): the line that says how long a request waited beside a free seat, and why.

Device, 23.12.2026 (4ced88539f): eight short requests at once, two of them waited eight seconds with two seats open. The passes are the scheduler's own
(``_get_new_batch_prefill_raw`` on the holder of the #962b tests), the call from the round loop is ``get_next_batch_to_run`` itself; only the clock is the test's.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import types

import pytest

from flliper.srt import formhp_queue_wait as qw
from flliper.srt import formhp_scheduler_hooks as hooks
from flliper.srt import formhp_seats as fs
from flliper.srt.managers import scheduler as sm
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def _load(name, *rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(os.path.abspath(__file__)), *rel))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


FF = _load("_queue_wait_fullflag", "test_formhp_fullflag_1108.py")


class _Req:
    def __init__(self, rid, entry=0.001, new=46, forward=0.0):
        self.rid, self.origin_input_ids, self.req_pool_idx, self.extend_range = rid, [0] * new, None, None
        self.time_stats = types.SimpleNamespace(wait_queue_entry_time=entry, forward_entry_time=forward)

    def finished(self):
        return False


def _batch(n):
    return FF._Batch([_Req(f"r{i}") for i in range(n)])


class _Host:
    """The scheduler's admission on the #962b holder; ``free`` = what the seat book gives a pass, ``seats`` = what is mapped."""

    def __init__(self, monkeypatch, seats=6, running=6, queued=2, free=0):
        self.seats, self.free, self.batch = seats, free, _batch(running)
        monkeypatch.setattr(fs, "granted_seats", lambda: self.seats)
        h = self.h = FF.G._gate_holder(waiting_queue=[_Req(f"q{i}") for i in range(queued)], allocatable=0)
        h.min_free_slots_delayer = None
        h.get_num_allocatable_reqs = lambda running_bs=0: self.free
        h._maybe_yield_parked_carrier = types.MethodType(sm.Scheduler._maybe_yield_parked_carrier, h)

        def past(*a, **k):
            raise FF._PastTheCountGate()

        h.policy = types.SimpleNamespace(calc_priority=past)

    def look(self, now):
        """A pass that takes nobody: the scheduler's own gates say why, the round loop hands it on."""
        try:
            self.h._get_new_batch_prefill_raw(None, self.batch)
            past = False
        except FF._PastTheCountGate:
            past = True
        qw.note_pass(self.h, None, self.batch, now=now)
        return past

    def take(self, now, n=None):
        """A pass that takes the first ``n`` waiting requests."""
        q = self.h.waiting_queue
        got, self.h.waiting_queue = q[:n], (q[n:] if n is not None else [])
        self.h._admission_decline_note = None
        qw.note_pass(self.h, FF._Batch(got), self.batch, now=now)


@pytest.fixture
def lines(caplog):
    caplog.set_level("INFO", logger=qw.logger.name)
    return lambda: [r.getMessage() for r in caplog.records if r.getMessage().startswith(qw.MARK)]


def _f(line):
    return dict(x.split("=", 1) for x in line.split(" (")[0].split()[1:])


def test_the_two_requests_of_the_device_run_get_a_line_that_names_the_memo(monkeypatch, lines):
    monkeypatch.setattr(sm, "_formhp_seats_grew_since_full", lambda sched: False, raising=False)      # the way before q10: the memo waits for a finished request
    s = _Host(monkeypatch)
    assert s.look(0.5) is False                                                                      # six seats, six running: no seat is free
    s.seats, s.free = 8, 2                                                                           # the third pair lands
    assert s.look(1.0) is False and s.look(4.7) is False
    s.batch = _batch(5)                                                                              # the first one has finished: the memo falls, both go in
    s.take(8.9)
    got = [_f(x) for x in lines()]
    assert [g["rid"] for g in got] == ["q0", "q1"]
    for g in got:
        assert g["beside_a_free_seat_s"] == "7.90" and g["why"] == "full(no_allocatable_reqs_gate):7.90" and g["end"] == "admitted" and g["new"] == "46"
        assert g["seats"] == "8" and g["running"] == "5" and g["queue"] == "0"


def test_a_pass_that_lets_them_in_at_once_writes_nothing(monkeypatch, lines):
    s = _Host(monkeypatch)
    s.look(0.5)
    s.seats, s.free = 8, 2
    s.take(1.0)
    assert lines() == []


def test_waiting_for_a_taken_seat_is_no_case(monkeypatch, lines):
    s = _Host(monkeypatch, seats=8, running=8)
    for t in range(1, 60):
        s.look(float(t))
    s.batch = _batch(6)
    s.take(60.0)
    assert lines() == []


def test_a_prompt_being_read_holds_its_seat(monkeypatch, lines):
    s = _Host(monkeypatch, seats=8, running=7, queued=1)
    s.h.chunked_req = _Req("long")
    for t in range(1, 30):
        qw.note_pass(s.h, None, s.batch, now=float(t))
    s.h.chunked_req = None
    s.take(30.0)
    assert lines() == []


def test_the_adders_own_gate_is_named(monkeypatch, lines):
    from flliper.srt.pdflip.d_admit_refusal import STAMP_ATTR

    monkeypatch.setattr(hooks, "_release_pass_price_on_refusal", lambda *a: None)
    s = _Host(monkeypatch, seats=8, running=3, queued=1)
    q0, adder = s.h.waiting_queue[0], types.SimpleNamespace(can_run_list=[])
    setattr(adder, STAMP_ATTR, ("q0", "lifetime", "NO_TOKEN", {"price": 19979}))
    qw.note_pass(s.h, None, s.batch, now=0.5)
    for t in (1.0, 2.0, 3.5):
        s.h._admission_decline_note = "loop=clean"
        hooks.note_admit_refused(s.h, q0, None, adder)
        qw.note_pass(s.h, None, s.batch, now=t)
    s.take(4.0)
    g = _f(lines()[0])
    assert g["why"] == "refused:lifetime:3.00,no_word:0.50" and g["beside_a_free_seat_s"] == "3.50"


@pytest.mark.parametrize("note, word", [("gate=vramhaus_wait", "vramhaus_wait"), ("gate=pf_bundle", "pf_bundle"), ("loop_skips(lora=1(first=a),prefetch_deferred=2(first=b))", "skipped:lora+prefetch_deferred"),
                                        ("loop=clean", "loop:clean"), (None, "no_word")])
def test_every_word_of_a_pass_is_readable(monkeypatch, lines, note, word):
    s = _Host(monkeypatch, seats=8, running=3, queued=1)
    s.h._admission_decline_note = note
    qw.note_pass(s.h, None, s.batch, now=0.5)
    s.take(3.0)
    assert f"{word}:2.50" in _f(lines()[0])["why"]


def test_a_held_head_keeps_the_reason_it_was_refused_for(monkeypatch, lines):
    s = _Host(monkeypatch, seats=8, running=3, queued=1)
    for t, note in ((0.5, "gate=vramhaus_wait"), (1.0, "gate=pdflip_d_head_hold"), (2.0, "gate=pdflip_d_head_hold")):
        s.h._admission_decline_note = note
        qw.note_pass(s.h, None, s.batch, now=t)
    s.take(3.0)
    assert _f(lines()[0])["why"].startswith("held_after:vramhaus_wait:2.00,vramhaus_wait:0.50")


def test_a_request_no_pass_looked_at_for_seconds(monkeypatch, lines):
    s = _Host(monkeypatch, seats=8, running=3, queued=0)
    s.look(0.5)                                                                                      # nobody waits, five seats free; then a decode run that nothing ends
    s.h.waiting_queue = [_Req("late", entry=1.0), _Req("quick", entry=3.9)]
    s.take(4.2)
    assert [(_f(x)["rid"], _f(x)["why"]) for x in lines()] == [("late", "no_pass_yet:3.20")]


def test_the_later_chunks_of_a_prompt_are_no_wait(monkeypatch, lines):
    s = _Host(monkeypatch, seats=8, running=3, queued=0)
    s.look(0.5)
    s.h.waiting_queue = [_Req("long", entry=1.0, forward=1.1)]                                       # it ran already: its entry lies one read behind it
    s.take(30.0)
    assert lines() == []


def test_one_that_nobody_takes_is_said_while_it_waits_and_once_more_at_its_end(monkeypatch, lines):
    s = _Host(monkeypatch, seats=8, running=3, queued=1)
    for t in range(1, 40):
        s.h._admission_decline_note = "gate=vramhaus_wait"
        qw.note_pass(s.h, None, s.batch, now=float(t))
    s.h.waiting_queue = []                                                                           # the client went away
    qw.note_pass(s.h, None, s.batch, now=40.0)
    assert [_f(x)["end"] for x in lines()] == ["still_waiting", "gone"]


def test_off_is_off_and_the_switch_is_registered(monkeypatch, lines):
    from flliper.srt.environ import envs

    monkeypatch.delenv("FLLIPER_FORMHP_QUEUE_WAIT_S", raising=False)
    assert envs.FLLIPER_FORMHP_QUEUE_WAIT_S.get() == 1.0 == qw.limit_s()                              # on by itself
    monkeypatch.setenv("FLLIPER_FORMHP_QUEUE_WAIT_S", "0")
    s = _Host(monkeypatch, seats=8, running=3, queued=1)
    s.look(0.5)
    s.take(30.0)
    assert lines() == [] and not s.h.__dict__[qw.ATTR].open


def test_without_a_seat_ladder_the_servers_seats_count(monkeypatch, lines):
    s = _Host(monkeypatch, seats=None, running=7, queued=1)
    s.h.max_running_requests = 8
    s.look(0.5)
    s.take(2.0)
    assert _f(lines()[0])["seats"] == "8"


def test_it_never_stops_the_scheduler(monkeypatch, caplog):
    s = _Host(monkeypatch, seats=8, running=3, queued=1)
    broken = types.SimpleNamespace(reqs=5)
    for t in (1.0, 2.0, 3.0):
        qw.note_pass(s.h, None, broken, now=t)
    assert len([r for r in caplog.records if "FORMHP-QUEUE-WAIT failed" in r.getMessage()]) == 1 and s.h.__dict__[qw.ATTR].errors == 3


def test_the_round_loop_hands_every_decision_on(monkeypatch):
    """The real ``Scheduler.get_next_batch_to_run`` as the Form B host: a pass that takes nobody, and a round in which the pass is held back."""
    C = _load("_queue_wait_loop", "..", "managers", "test_scheduler_chunked_req_gate.py")
    pool = C._make_req_to_token_pool(8, 64)
    s = C._scheduler_for_get_next_batch(tree_cache=C._make_chunk_cache(pool), chunked_req=None)
    s._formhp_solo = True
    s.pdflip_d_head_hold = types.SimpleNamespace(note_pass=lambda **k: None)                         # newer than the borrowed holder
    monkeypatch.setattr(s, "_pdflip_d_head_fingerprint", lambda *a: None, raising=False)
    seen = []
    monkeypatch.setattr(sm._formhp_queue_wait, "note_pass", lambda sched, new, run: seen.append((sched is s, new, run is s.running_batch)))
    for name in ("round_tick",):
        monkeypatch.setattr(sm._formhp_hooks, name, lambda *a, **k: None)
    monkeypatch.setattr(s, "_pdflip_dqh_holds", lambda rb: False, raising=False)
    sm.Scheduler.get_next_batch_to_run(s, running_batch=s.running_batch, last_batch=None)
    monkeypatch.setattr(s, "_pdflip_dqh_holds", lambda rb: True, raising=False)
    monkeypatch.setattr(s, "_pdflip_dqh_held_side", lambda: None, raising=False)
    sm.Scheduler.get_next_batch_to_run(s, running_batch=s.running_batch, last_batch=None)
    assert seen == [(True, None, True), (True, None, True)]
    s._formhp_solo = False
    sm.Scheduler.get_next_batch_to_run(s, running_batch=s.running_batch, last_batch=None)
    assert len(seen) == 2
