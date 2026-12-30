# SPDX-License-Identifier: Apache-2.0
"""§48 (reviews s36 M1/L1, s33 M2/M3/M4, §42 note 6): the idle wait leaves a pending pause alone, a refused wait is named once, the seat gate
decides only on the Form B host and not where the admission passes it by other ways, the free-seat asks / unknown reads / unjudged burst
rounds are counted where they happen."""

import logging
import types

import pytest

from flliper.srt.speculative import formhp_round_run_sched as rs


class _RW:
    """formhp-runwake-1109: the process's RunWake stands in as a recorder (the idle wait of a RUN sleeps in a poller, no seq-word wait any more)."""
    attached = True

    def __init__(self):
        self.waits = 0

    def wait(self, timeout_s=None, **kw):
        self.waits += 1
        return ("pub",)

    def note_sched(self, iters, rounds):
        pass

    def attach(self, sched=None):
        return True


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    rs._SAID.pop("runwake_nowake", None)
    rw = _RW()
    monkeypatch.setattr(rs._runwake, "get", lambda: rw)
    yield rw


def _drv(req=0, at=0, resume=1 << 62, consumed=3):
    from flliper.srt.speculative import formhp_round_loop as rl

    p = rl.PauseC()
    p.req, p.at, p.resume = req, at, resume
    return types.SimpleNamespace(pause=p, consumed=types.SimpleNamespace(value=consumed),
                                 ring=types.SimpleNamespace(seq_host=lambda r: 0x1000 + 8 * r), L=None, wake_capable=True)


def test_the_pause_word_reached_requested_and_served():
    d = _drv(at=41, consumed=40)
    assert rs._pause_word(d) == "now"                                  # a round waits at its pause, all before it consumed: serve at once
    assert rs._pause_word(_drv(at=41, consumed=38)) == "inflight"     # §48c: reached, but rounds 38-39 still in flight
    d = _drv(req=40, resume=0, consumed=38)
    assert rs._pause_word(d) is None                                  # rounds before the pause still publish: the seq word
    d = _drv(req=40, resume=0, consumed=40)
    addr, want = rs._pause_word(d)                                    # all before it consumed: wait for the engine to reach it
    import ctypes
    assert addr == ctypes.addressof(d.pause) + type(d.pause).at.offset and want == 1
    assert rs._pause_word(_drv(req=0, at=0, resume=41, consumed=60)) is None   # served (the engine cleared req, resume cleared at)
    assert rs._pause_word(types.SimpleNamespace()) is None


def test_the_idle_wait_waits_after_a_served_pause_and_on_the_at_word_before_it(_env, caplog):
    """formhp-runwake-1109: the pause words decide only WHETHER the RUN's scheduler thread sleeps (the engine's wake fd carries the events): a boundary that is
    servable at once is no wait; a requested pause whose earlier rounds are consumed waits for the engine's ``at`` store; after a served pause the next round."""
    rw = _env
    st = rs.SchedRun(types.SimpleNamespace())
    rs._idle_wait(st, _drv(at=41, consumed=40))
    assert rw.waits == 0 and st.idle_pause_skips == 1
    rs._idle_wait(st, _drv(req=40, resume=0, consumed=40))
    assert rw.waits == 1 and st.idle_pause_waits == 1
    rs._idle_wait(st, _drv(req=0, at=0, resume=41, consumed=60))      # after the served pause: the next round's event
    assert rw.waits == 2 and st.idle_waits == 2
    # a driver without the engine's wake fd (a stub) never sleeps: counted, named once
    caplog.set_level(logging.INFO)
    d = _drv()
    d.wake_capable = False
    rs._idle_wait(st, d)
    rs._idle_wait(st, d)
    assert rw.waits == 2 and st.idle_nowake == 2
    assert sum(1 for m in caplog.messages if "RUNWAKE no wait" in m) == 1


def _sched(solo=True, **kw):
    s = types.SimpleNamespace(running_batch=types.SimpleNamespace(reqs=[object()] * 6), **kw)
    s.get_num_allocatable_reqs = lambda n, slot_held=0: max(0, 6 - int(n))
    if solo:
        s._formhp_solo = True
    return s


def test_the_seat_gate_decides_only_on_the_form_b_host_and_not_beside_other_admission_ways():
    st = rs.SchedRun(types.SimpleNamespace())
    assert rs._seat_free(_sched(), st) is False and st.seat_unknown == 0     # every seat taken: a known answer
    for sched in (_sched(solo=False), _sched(enable_priority_preemption=True), _sched(chunked_req=object()),
                  _sched(anchor_tails=[1]), _sched(_pp_scheduled_extents=lambda: {'rid': (0, 1)})):   # §61: the bypass is a FORWARDED schedule (no own count veto)
        st.rounds += 1
        assert rs._seat_free(sched, st) is True
    assert st.seat_unknown == 5


def test_burst_rounds_past_the_dqh_cap_are_counted():
    st = rs.SchedRun(types.SimpleNamespace())
    sched = types.SimpleNamespace(running_batch=None, _formhp_run_held_pass=lambda rb: True)
    st.dqh_round, st.dqh_last = 0, "wait"
    st.rounds = rs.DQH_MAX_ROUNDS_PER_STEP + 5
    assert rs._dqh_round(sched, st) is True
    assert st.dqh_held == rs.DQH_MAX_ROUNDS_PER_STEP and st.dqh_unjudged == 5
