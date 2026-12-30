"""formhp-exl3-1121 seat 2: mapped seats re-open the admission gate.

MEASURED boot X3A40 (22.11., eight requests at once after a minute's idle): "7 seats wanted, 2 granted", the admission filled the two standing seats while the
seat map ran (450 ms, seats_granted=8); ``batch_is_full`` stayed latched at two rows: running 2 / queue 6 for 55 s with six mapped seats free, ended by a request's end.

main-1224: two lines had mended it, each in its own place. What stands is the admission's own look (qwen-uebertrag-1223 q10, ``Scheduler._get_new_batch_prefill_raw``: tested with the scheduler's gate in
test_formhp_qwen_seats_reopen_1223): it remembers of how many seats the batch was full and looks again when there are more, and it leaves a batch alone that was full for another reason. Here with the seat
ladder itself: a map that runs beside the pass, one that has nothing to say, an ask nobody served.
"""
from __future__ import annotations

import os
import types
from unittest import mock

from flliper.srt import formhp_seats as FS
from flliper.srt.managers import scheduler as SM
from test_formhp_seats_cap8_1109 import _RealBoss, _grow, _runtime


def _sched(running: int, queue: int):
    return types.SimpleNamespace(running_batch=types.SimpleNamespace(batch_is_full=True, reqs=[object()] * running), waiting_queue=[object()] * queue)


def _ladder(monkeypatch, free: float):
    rt = _runtime(8, _RealBoss(free=free))
    monkeypatch.setattr(FS, "_RT", rt)
    monkeypatch.setattr(rt, "engaged", True, raising=False)
    return rt


def test_a_map_that_lands_re_opens_a_latched_batch_full_gate(monkeypatch):
    rt = _ladder(monkeypatch, 4000.0)                 # the seats fit the free VRAM over the plan line (rule "free", as in X3A40)
    before, sched = FS.granted_seats(), _sched(running=2, queue=6)
    SM._formhp_note_full_by_seats(sched)              # the pass before the map filled the standing seats and latched the gate
    assert not SM._formhp_seats_grew_since_full(sched)
    _grow(rt, 8)                                      # the ask, the map job, the tick that reads it
    assert before < 8 == FS.granted_seats()
    assert SM._formhp_seats_grew_since_full(sched), "the mapped seats are free: the gate of the pass before no longer holds"
    assert not SM._formhp_seats_grew_since_full(sched), "once a latch"


def test_a_batch_that_was_full_for_another_reason_is_left_alone(monkeypatch):
    rt = _ladder(monkeypatch, 4000.0)
    sched = _sched(running=2, queue=3)
    sched._formhp_full_at_seats = None                # (the K/V ran out: another seat pair changes nothing)
    _grow(rt, 8)
    assert not SM._formhp_seats_grew_since_full(sched)


def test_only_a_served_map_re_opens_the_gate(monkeypatch):
    """A refused ask maps nothing: the latch of a full batch stands (the next request end clears it, as before)."""
    rt = _ladder(monkeypatch, 1100.0)                 # 76 MiB over the plan line: seats above the base need victims
    _grow(rt, 6)                                      # Bestandsschutz
    sched = _sched(running=6, queue=2)
    SM._formhp_note_full_by_seats(sched)
    with mock.patch.dict(os.environ, {"FLLIPER_FORMHP_SEAT_EXPLORE_UNMEASURED": "0"}):
        assert rt.want(7) == 6                        # nothing measured, the rule of before: the ask waits, no map
        rt.tick(7)
    assert FS.granted_seats() == 6 and not SM._formhp_seats_grew_since_full(sched)
