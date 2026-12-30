"""formhp-fullflag-1108: ``batch_is_full`` latched across a C++-RUN shrink.

Live 08.11. (f2579097c, boot ..._1108_043624): a pass filled the 6 seats (count arm -> ``batch_is_full = True``), then 5 rows left INSIDE the RUN
(DECODEOWN leave=5, switch=4). The leave switch's successor is ``copy.copy(batch)`` + ``filter_batch(keep_indices)``: it carried the flag, and
``update_running_batch`` read ``initial_bs`` on the already-shrunk object, so its ``batch_size() < initial_bs`` clear never fired. Every pass then
declined at the admission gate (``gate=batch_full_or_empty_queue``, scheduler.py ~18338) for 168 s with 13 queued, running 1, KV 3 % -- until
running = 0. The same with 4 running / 2 free seats (198 s).

The fix clears the flag where the RUN path builds / filters the shrunk batch anyway (switch successor, abort filter) -- one field write, nowhere else. These tests drive the REAL
successor composer and the REAL admission gate (the #962b harness).
"""

from __future__ import annotations

import importlib.util
import inspect
import os
import sys
import types

import pytest

from flliper.srt.speculative import formhp_df_switch as sw  # noqa: E402
from flliper.srt.speculative import formhp_round_run as rr  # noqa: E402
from flliper.srt.speculative import formhp_round_run_sched as rs  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=15, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


def _load(name, rel):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), rel)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


G = _load("_fullflag_962b_gate", os.path.join("..", "managers", "test_batch_full_empty_invariant_962b.py"))


@pytest.fixture(autouse=True)
def _fresh():
    rr.reset_for_tests()
    yield
    rr.reset_for_tests()


class _Req:
    def __init__(self, rid, finished=False):
        self.rid = rid
        self._fin = finished
        self.req_pool_idx = None
        self.extend_range = None

    def finished(self):
        return self._fin

    def set_finish_with_abort(self, why):
        self._abort = why

    def update_finish_state(self):
        self._fin = True


class _Batch:
    """The fields successor_batch / the abort filter / the admission gate touch."""

    def __init__(self, reqs, batch_is_full=False):
        self.reqs = list(reqs)
        self.batch_is_full = batch_is_full
        self.multimodal_inputs = None
        self.sampling_info = None
        self.spec_info = None

    def is_empty(self):
        return len(self.reqs) == 0

    def filter_batch(self, chunked_req_to_exclude=None, keep_indices=None):
        if keep_indices is None:
            keep_indices = [i for i, r in enumerate(self.reqs) if not r.finished()]
        self.reqs = [self.reqs[i] for i in keep_indices]

    def merge_batch(self, other):
        self.reqs.extend(other.reqs)


def _full6():
    return _Batch([_Req(f"r{i}") for i in range(6)], batch_is_full=True)


def _gate(running_batch, queued=13, allocatable=None):
    """The REAL _get_new_batch_prefill_raw up to the gate (the #962b holder): 'admitted' = the pass went past the gate."""
    if allocatable is None:
        allocatable = 6 - len(running_batch.reqs)
    holder = G._gate_holder(waiting_queue=[G._Req(f"q{i}") for i in range(queued)], allocatable=allocatable)
    # Form B decodes (no phase prohibition): the #888b re-derive stays inert, as in the live boot (0 "#888b" lines)
    assert holder._decode_forbidden_this_phase() is False
    return G._run_gate(holder, running_batch)


# ------------------------------------------------------------------------------------------------------------------------- the live state
def test_the_live_state_declines_at_the_gate_with_a_latched_flag():
    # the specimen itself: 1 running, 13 queued, 5 seats free, flag latched -> the real gate declines (what the boot did for 168 s)
    verdict, note = _gate(_Batch([_Req("r0")], batch_is_full=True))
    assert verdict == "declined" and "gate=batch_full_or_empty_queue(batch_is_full=1" in note


@pytest.mark.parametrize("survivors", [[3], [0, 2, 4, 5]], ids=["6to1_live_0737", "6to4_two_free_seats_0742"])
def test_the_switch_successor_of_a_full_batch_clears_the_flag_and_the_gate_lets_the_queue_through(survivors):
    b = _full6()
    new = sw.successor_batch(b, survivors, None)
    assert len(new.reqs) == len(survivors)
    assert new.batch_is_full is False                         # the survivors have free seats
    assert b.batch_is_full is True                            # the running object (the consumer's snapshot) is untouched
    assert rr.FULL_FLAG_CLEARED == {"switch": 1}
    verdict, note = _gate(new)
    assert verdict == "admitted", note


def test_mutant_no_reset_keeps_the_flag_and_the_gate_declines(monkeypatch):
    # mutant "kein Ruecksetzen": the helper does nothing -> the successor keeps the copied flag and the real gate declines again (this test goes red on it)
    monkeypatch.setattr(rr, "clear_full_flag_on_shrink", lambda *a, **k: False)
    new = sw.successor_batch(_full6(), [3], None)
    assert new.batch_is_full is True
    verdict, note = _gate(new)
    assert verdict == "declined" and "batch_full_or_empty_queue" in note


def test_no_shrink_keeps_the_flag():
    # all six survive (a join-only switch / no leave): the seats are still taken -- the flag stays, nothing counted
    b = _full6()
    new = sw.successor_batch(b, list(range(6)), None)
    assert new.batch_is_full is True and rr.FULL_FLAG_CLEARED == {}


def test_leave_plus_join_clears_and_the_next_pass_decides_by_the_seat_test():
    # 6 -> 5 survivors + 1 join = 6 rows: cleared (update_running_batch's rule); the real gate then goes on to the seat test (no decline at the flag)
    new = sw.successor_batch(_full6(), [0, 1, 2, 3, 4], _Batch([_Req("j")]))
    assert len(new.reqs) == 6 and new.batch_is_full is False
    verdict, note = _gate(new, allocatable=1)
    assert verdict == "admitted", note


def test_the_abort_filter_clears_the_flag_when_rows_leave():
    b = _Batch([_Req("a", finished=True), _Req("b"), _Req("c", finished=True), _Req("d")], batch_is_full=True)
    sched = types.SimpleNamespace(draft_worker=None, model_worker=None, tree_cache=None, output_streamer=None)
    b2 = _Batch([_Req("x", finished=True), _Req("y", finished=True)], batch_is_full=True)
    # the abort finishes every open row; the filter then empties both batches
    n = rs._abort_open(sched, [b, b2], "test", empty=True)
    assert n == 2 and b.is_empty() and b.batch_is_full is False and b2.batch_is_full is False
    assert rr.FULL_FLAG_CLEARED == {"abort": 2}


class _PastTheCountGate(Exception):
    """Raised by the stand-in policy: ``calc_priority`` is the first call BELOW the count gate (the queue's radix match)."""


def _gate_through_the_count_gate(running_batch, allocatable, queued=13):
    """F1 (review d0d053bb7): the REAL _get_new_batch_prefill_raw past the delayer, through the count gate (``get_num_allocatable_reqs <= 0`` ->
    ``batch_is_full = True``, ``gate=no_allocatable_reqs``) up to the queue. Returns ('declined', note, setter) or ('past', note, setter)."""
    from flliper.srt.managers.scheduler import Scheduler

    holder = G._gate_holder(waiting_queue=[G._Req(f"q{i}") for i in range(queued)], allocatable=allocatable)
    assert holder._decode_forbidden_this_phase() is False
    holder.min_free_slots_delayer = None                                  # no delayer: the pass goes on to the count gate
    holder._maybe_yield_parked_carrier = types.MethodType(Scheduler._maybe_yield_parked_carrier, holder)

    def _prio(*a, **k):
        raise _PastTheCountGate()

    holder.policy = types.SimpleNamespace(calc_priority=_prio)
    try:
        holder._get_new_batch_prefill_raw(None, running_batch)
    except _PastTheCountGate:
        return "past", holder._admission_decline_note, holder._pp_batch_full_setter
    return "declined", holder._admission_decline_note, holder._pp_batch_full_setter


def test_f1_cleared_flag_with_zero_free_seats_the_count_gate_declines_and_sets_the_flag_again():
    # 6 -> 5 survivors + 1 join = 6 rows: the switch cleared the flag, but no seat is free -- the count gate (scheduler.py ~18418) re-derives it:
    # no_allocatable_reqs, batch_is_full = True again. The clear admits nothing by itself.
    new = sw.successor_batch(_full6(), [0, 1, 2, 3, 4], _Batch([_Req("j")]))
    assert new.batch_is_full is False
    verdict, note, setter = _gate_through_the_count_gate(new, allocatable=0)
    assert verdict == "declined" and note == "gate=no_allocatable_reqs(running_bs=6)" and setter == "no_allocatable_reqs_gate"
    assert new.batch_is_full is True


@pytest.mark.parametrize("survivors,free", [([3], 5), ([0, 2, 4, 5], 2)], ids=["6to1", "6to4"])
def test_f1_cleared_flag_with_free_seats_goes_through_the_count_gate_to_the_queue(survivors, free):
    new = sw.successor_batch(_full6(), survivors, None)
    verdict, note, setter = _gate_through_the_count_gate(new, allocatable=free)
    assert verdict == "past", note                    # through the flag gate AND the count gate: the queue is matched
    assert new.batch_is_full is False and setter is None


def test_f1_mutant_no_reset_never_reaches_the_count_gate(monkeypatch):
    monkeypatch.setattr(rr, "clear_full_flag_on_shrink", lambda *a, **k: False)
    new = sw.successor_batch(_full6(), [3], None)
    verdict, note, _setter = _gate_through_the_count_gate(new, allocatable=5)
    assert verdict == "declined" and "gate=batch_full_or_empty_queue(batch_is_full=1" in note


def test_the_helper_clears_only_a_shrunk_flagged_batch():
    shrunk = _Batch([_Req("r0")], batch_is_full=True)
    assert rr.clear_full_flag_on_shrink(shrunk, 6, "switch") is True and shrunk.batch_is_full is False
    same = _Batch([_Req(f"r{i}") for i in range(6)], batch_is_full=True)       # finished rows still inside: update_running_batch's own rule handles it
    assert rr.clear_full_flag_on_shrink(same, 6, "switch") is False and same.batch_is_full is True
    assert rr.clear_full_flag_on_shrink(None, 6, "switch") is False
    assert rr.FULL_FLAG_CLEARED == {"switch": 1} and rr.full_flag_cleared_str() == "switch:1"


def test_no_new_coupling_the_clear_sits_only_in_the_two_builders_and_nowhere_in_the_run_loop():
    # The fix may not couple / brake the decode -- no new RUN end reason, no per-round check, no Python work in the RUN
    assert "clear_full_flag_on_shrink" in inspect.getsource(sw.successor_batch)
    assert "clear_full_flag_on_shrink" in inspect.getsource(rs._abort_open)
    for fn in (rs.loop_step, rs._leave_step, rs._take_switch, rs._relay_end, rs._end_unseen_switch):
        assert "clear_full_flag_on_shrink" not in inspect.getsource(fn), fn.__name__
    assert "batch_is_full =" not in inspect.getsource(rs.loop_step) and "batch_is_full =" not in inspect.getsource(rs._leave_step)


def _simulate(ends_until_the_survivor_finishes, survivors=(3,)):
    """The live loop around the stall, with the REAL successor composer and the REAL admission gate: a full composition of 6, ``leave`` -> the successor
    becomes the running batch, 13 queued. Every RUN end with a free seat and a queue (NEWREQ by_src=seat) is followed by ONE admission pass; the
    survivor's own end (running = 0, update_running_batch's empty-batch clear) comes after ``ends_until_the_survivor_finishes`` such ends.
    Returns (RUN ends until the first admission, declined passes, rows running at the admission)."""
    running = sw.successor_batch(_full6(), list(survivors), None)
    ends = declined = 0
    while True:
        ends += 1
        if ends >= ends_until_the_survivor_finishes:
            running.reqs, running.batch_is_full = [], False      # all_retired -> the empty-batch clear (scheduler.py:21401)
        verdict, _note = _gate(running)
        if verdict == "admitted":
            return ends, declined, len(running.reqs)
        declined += 1


def test_one_run_end_per_admission_instead_of_dozens_live_numbers():
    # live, 166 s: newreq_ends 523 -> 662 = 139 RUN ends (~50/min), every one followed by a declined pass, then 6 admitted at running 0
    ends, declined, running_at_admit = _simulate(139)
    assert (ends, declined, running_at_admit) == (1, 0, 1)            # with the fix: the FIRST free-seat end admits, beside the decoding survivor
    ends4, declined4, running4 = _simulate(139, survivors=(0, 2, 4, 5))
    assert (ends4, declined4, running4) == (1, 0, 4)                   # the 07:42 case: 4 running, 2 free seats


def test_mutant_no_reset_the_same_simulation_needs_every_end_until_running_is_zero(monkeypatch):
    monkeypatch.setattr(rr, "clear_full_flag_on_shrink", lambda *a, **k: False)
    ends, declined, running_at_admit = _simulate(139)
    assert (ends, declined, running_at_admit) == (139, 138, 0)         # the live shape: 138 declined passes, admission only once the survivor finished


def test_the_sched_line_carries_full_flag_cleared_and_the_decline_note():
    src = inspect.getsource(rs.loop_step)
    assert "full_flag_cleared=%s decline=%s" in src
    assert "rr.full_flag_cleared_str()" in src and '"_admission_decline_note"' in src
