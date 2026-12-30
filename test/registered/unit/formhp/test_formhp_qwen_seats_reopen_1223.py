"""qwen-uebertrag-1223 (q10): a batch that was full because the seats ran out is looked at again when the seat ladder maps another pair.

Device, 23.12.2026 (run 5): eight short requests at once. Six seats were open, the pass filled them and wrote ``batch_is_full``. The third seat pair landed
(``SEATS MAP pair=[2] ... seats_granted=8``), the C++ run ended twice for ``new_request`` -- and both waiting requests stayed until the first one had finished: 10.3 s.
The REAL admission gate of the scheduler (the harness of test_formhp_fullflag_1108).
"""

from __future__ import annotations

import importlib.util
import os
import sys

import pytest

from flliper.srt import formhp_seats as fs
from flliper.srt.managers import scheduler as sm
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(os.path.abspath(__file__)), rel))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


FF = _load("_seats_reopen_fullflag", "test_formhp_fullflag_1108.py")


@pytest.fixture
def seats(monkeypatch):
    n = {"granted": 6}
    monkeypatch.setattr(fs, "granted_seats", lambda: n["granted"])
    return n


def _holder(running, allocatable, queued=2):
    """The scheduler's own method on the holder of the #962b tests, kept over several passes (the flag's note lives on it)."""
    import types

    h = FF.G._gate_holder(waiting_queue=[FF.G._Req(f"q{i}") for i in range(queued)], allocatable=allocatable)
    h.min_free_slots_delayer = None
    h._maybe_yield_parked_carrier = types.MethodType(sm.Scheduler._maybe_yield_parked_carrier, h)

    def past(*a, **k):
        raise FF._PastTheCountGate()

    h.policy = types.SimpleNamespace(calc_priority=past)
    return h


def _pass(h, running):
    try:
        h._get_new_batch_prefill_raw(None, running)
    except FF._PastTheCountGate:
        return "past"
    return h._admission_decline_note


def _batch(n, full=False):
    return FF._Batch([FF._Req(f"r{i}") for i in range(n)], batch_is_full=full)


def test_a_new_seat_pair_lets_the_waiting_requests_in_at_the_next_pass(seats, caplog):
    b = _batch(6)
    free = {"n": 0}
    h = _holder(b, 0)
    h.get_num_allocatable_reqs = lambda running_bs=0: free["n"]
    assert _pass(h, b) == "gate=no_allocatable_reqs(running_bs=6)" and b.batch_is_full is True          # six seats, six running: full, by the seats
    for _ in range(3):
        assert _pass(h, b).startswith("gate=batch_full_or_empty_queue(batch_is_full=1")                 # nothing changed: the cheap answer, as before
    seats["granted"], free["n"] = 8, 2                                                                  # the third pair landed
    with caplog.at_level("INFO", logger=sm.logger.name):
        assert _pass(h, b) == "past" and b.batch_is_full is False
    assert "the batch was full with 6 seats, 8 are open now: the waiting requests (2)" in caplog.text


def test_the_seat_book_still_decides(seats):
    b = _batch(6)
    h = _holder(b, 0)
    assert _pass(h, b) == "gate=no_allocatable_reqs(running_bs=6)"
    seats["granted"] = 8                                                                                # more seats, but the book gives none for this pass
    assert _pass(h, b) == "gate=no_allocatable_reqs(running_bs=6)" and b.batch_is_full is True
    assert _pass(h, b).startswith("gate=batch_full_or_empty_queue(batch_is_full=1")                     # full with eight: no second look


def test_a_flag_the_seats_did_not_write_stays(seats):
    b = _batch(4, full=True)                                                                            # the K/V ran out in an earlier pass
    h = _holder(b, 2)
    h._formhp_full_at_seats = None
    seats["granted"] = 8
    assert _pass(h, b).startswith("gate=batch_full_or_empty_queue(batch_is_full=1") and b.batch_is_full is True


def test_without_the_seat_ladder_nothing_changes(monkeypatch):
    monkeypatch.setattr(fs, "granted_seats", lambda: None)
    b = _batch(6)
    h = _holder(b, 0)
    assert _pass(h, b) == "gate=no_allocatable_reqs(running_bs=6)"
    assert _pass(h, b).startswith("gate=batch_full_or_empty_queue(batch_is_full=1")


def test_every_place_that_writes_the_flag_says_whether_the_seats_did():
    import inspect
    import re

    src = inspect.getsource(sm.Scheduler._get_new_batch_prefill_raw)
    sets = [m.start() for m in re.finditer(r"self\._pp_batch_full_setter = \"", src)]
    assert len(sets) == 4
    for at in sets:
        near = src[max(0, at - 260): at]
        name = src[at: at + 80].split('"')[1]
        if name in ("count_arm", "no_allocatable_reqs_gate"):
            assert "_formhp_note_full_by_seats(self)" in near, name
        else:
            assert "self._formhp_full_at_seats = None" in near, name


def test_counter_check_the_way_before_waits_for_a_finished_request(seats, monkeypatch):
    monkeypatch.setattr(sm, "_formhp_seats_grew_since_full", lambda sched: False)
    b = _batch(6)
    free = {"n": 0}
    h = _holder(b, 0)
    h.get_num_allocatable_reqs = lambda running_bs=0: free["n"]
    _pass(h, b)
    seats["granted"], free["n"] = 8, 2
    assert _pass(h, b).startswith("gate=batch_full_or_empty_queue(batch_is_full=1")
