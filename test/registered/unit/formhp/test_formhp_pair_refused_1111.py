"""formhp-pairrefused-1111 A2: a PAIR job whose halves exceed a lane / the seat's slots is refused BY NAME at the build
(BuildRefusedError from ``_build_items`` inside ``_launch``) -- caught at the end of ``_plan_body`` like the ring's
``_ring_launch``: counted in ``prewait_stats["pair_build_refused"]``, named at the 1st and every 64th refusal, NOTHING
launched (``_launch`` builds the items first), no ``_disable`` -- the cascade stays on, the next boundary plans afresh.
Plus the planner's per-seat caps book (``_used_with_slotq``): the lane slots MINUS the seat's active quarantined DOWN
slots (the B2 count), zero without a quarantine. Mutant: no catch -> the raise escapes ``_plan`` / a second warning.
"""
from __future__ import annotations

import os
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


def _driver():
    """The driver double of test_formhp_backlog_1027.py (the pair path of _plan / _plan_body); ``job`` starts None: the
    refused launch must not assign it."""
    d = sc.CascadeSwapDriver.__new__(sc.CascadeSwapDriver)
    d.state, d.disabled, d.skips = d.IDLE, None, {}
    d._done, d._tick_ev = threading.Event(), threading.Event()
    d._urgent_until = 0.0
    d.urgent_jobs = 0
    d.job = None
    return d


def _pair_driver(refuse_msg: str):
    """A full pair plan (the template's 432 chosen pairs) whose BUILD refuses with the named admission error."""
    d = _driver()
    d._idle = False
    d.settings = types.SimpleNamespace(idle_push=True, background=True, lfu=True)
    d._pre, d.prewait_stats = None, {"plans": 0, "used": 0, "stale": 0, "ms": 0.0, "ms_max": 0.0}
    d.next_job, d.ticks = 7, 100
    d.executor = types.SimpleNamespace()
    d.mailbox = types.SimpleNamespace(xfer={})
    d.control = types.SimpleNamespace(acked=lambda: False)
    chosen = [object()] * 432
    d._plan_compute = lambda unbounded: (chosen, {0: 432}, 0, 2406, float("nan"), float("nan"))
    # formhp-noinline-1107: the production driver takes the finished plan (like the backlog template's test)
    d._take_pre = lambda unb: d._plan_compute(unb)
    d._pre_flip = False
    d._aux_step = lambda cause="boundary": (False, None, None)
    d._build_items = lambda job: (_ for _ in ()).throw(sc.BuildRefusedError(refuse_msg))
    started = []
    d._run_bg = lambda fn: started.append(fn)
    d._flip_ready, d._flip_on, d.ahead_due = (lambda: None), (lambda: False), (lambda: False)
    d.holder, d._overlap_ok = None, (lambda job: False)
    d.store = types.SimpleNamespace(mover=types.SimpleNamespace())
    return d


def test_a_full_pair_job_with_a_quarantined_slot_is_refused_by_name_not_disabled(caplog):
    d = _pair_driver("seat 0: 4 down items exceed the lane's 3 slots (admission)")
    caplog.set_level("INFO", sc.logger.name)
    d._plan()   # must NOT raise: the build refusal is caught by name at the end of _plan_body
    assert d.job is None and d.disabled is None   # nothing was launched, the cascade stays on
    assert d.prewait_stats["pair_build_refused"] == 1
    said = [r.getMessage() for r in caplog.records if "REFUSED at the build" in r.getMessage()]
    assert len(said) == 1 and "pair job" in said[0]
    d._plan()   # the next boundary plans afresh; the refusal counts, the warning does not repeat
    assert d.prewait_stats["pair_build_refused"] == 2
    assert len([r.getMessage() for r in caplog.records if "REFUSED at the build" in r.getMessage()]) == 1


def test_the_planner_caps_subtract_the_quarantined_slots_per_seat():
    sc._mb_slotq_reset_for_tests()
    try:
        assert sc._mb_slotq_book(0, 0, (0, 0)) and sc._mb_slotq_book(0, 1, (0, 1))   # seat 0: two DOWN slots quarantined
        caps = {"down": 4, "up": 4, "bdown": 0, "bup": 0}
        u = sc._used_with_slotq([0, 1], caps)
        assert u[0]["down"] == 2 and u[1]["down"] == 0   # seat 0 starts at its quarantine count, seat 1 at zero
        assert set(u) == {0, 1} and set(u[0]) == set(caps)
        for s in (0, 1):
            for k in ("up", "bdown", "bup"):
                assert u[s][k] == 0
    finally:
        sc._mb_slotq_reset_for_tests()


def test_without_a_quarantine_the_used_book_starts_empty():
    sc._mb_slotq_reset_for_tests()
    caps = {"down": 4, "up": 4, "bdown": 0, "bup": 0}
    u = sc._used_with_slotq([0, 1], caps)   # no booking: exactly the old dict.fromkeys(caps, 0) book
    assert all(v == 0 for s in (0, 1) for v in u[s].values())
