# SPDX-License-Identifier: Apache-2.0
"""§48c (230dy, 09744a415: FORMHP-CXXRUN sched idle_pause_skips=227402, idle_pause_waits=0, scheduler CPU 10.6 ms a round against 6.9 on 230dw):
the engine sets the pause's ``at`` word as soon as it ISSUED every round before the paused one -- with ``lag`` of them still on the card. §48b took
``at`` set as "serve now" and returned without a wait, but loop_step serves the boundary only once those rounds are consumed (consumed >= paused
round): until they published, every idle iteration spun (up to lag x a round per pause; the swap commits pause every few rounds). Now the idle
iteration waits for the next seq word while the paused round's predecessors are in flight, and serves at once only when the boundary is servable."""

import types

import pytest

from flliper.srt.speculative import formhp_round_loop as rl
from flliper.srt.speculative import formhp_round_run_sched as rs


class _RW:
    """formhp-runwake-1109: a recorder in place of the process's RunWake (the idle wait sleeps in a poller; the engine's pause loop writes the wake fd for every
    in-flight round, formhp_rl_host_pause)."""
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
    rw = _RW()
    monkeypatch.setattr(rs._runwake, "get", lambda: rw)
    yield rw


class _Drv:
    """The engine reached its pause at round 41 (at = 42) with rounds 39 and 40 still on the card (lag 2)."""

    def __init__(self):
        self.pause = rl.PauseC()
        self.pause.at = 42
        self.consumed = types.SimpleNamespace(value=39)
        self.ring = types.SimpleNamespace(seq_host=lambda r: 0x1000 + 8 * r)
        self.L = None
        self.wake_capable = True


def test_an_idle_iteration_waits_for_the_in_flight_rounds_then_serves(_env):
    st = rs.SchedRun(types.SimpleNamespace())
    d = _Drv()
    rs._idle_wait(st, d)
    assert _env.waits == 1 and st.idle_pause_inflight == 1 and st.idle_pause_skips == 0   # rounds 39 / 40 publish first: the engine's pause loop wakes for each
    d.consumed.value = 40
    rs._idle_wait(st, d)
    assert _env.waits == 2 and st.idle_pause_inflight == 2
    d.consumed.value = 41                                              # every round before the paused one consumed: the boundary is due, no wait
    rs._idle_wait(st, d)
    assert _env.waits == 2 and st.idle_pause_skips == 1 and st.idle_waits == 2


def test_the_sched_line_names_the_inflight_waits():
    import inspect

    src = inspect.getsource(rs.loop_step)
    # formhp-fullflag-1108: full_flag_cleared / decline follow dqh_wall_ends in the same line
    assert "idle_pause_inflight=%d" in src and "st.idle_pause_inflight, st.dqh_errors, st.dqh_wall_ends," in src


# -- review s42 M1 / M2 / M3 (same area, bundled) ------------------------------------------------------------------------------------
def _dqh_sched(fn):
    st = rs.SchedRun(types.SimpleNamespace())
    sched = types.SimpleNamespace(running_batch=None, _formhp_run_held_pass=fn)
    st.dqh_round, st.dqh_last = 0, "wait"
    return st, sched


def test_a_held_streak_ends_after_its_wall_bound(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(rs.time, "monotonic", lambda: now[0])
    monkeypatch.delenv("FLLIPER_FORMHP_CXXRUN_DQH_HELD_WALL_MS", raising=False)
    st, sched = _dqh_sched(lambda rb: True)
    st.rounds = 1
    assert rs._dqh_round(sched, st) is True and st.dqh_hold_t0 == 100.0
    now[0] += 0.06
    st.rounds = 2
    assert rs._dqh_round(sched, st) is True
    now[0] += 0.05                                                     # 110 ms held: the pass gets the round (its round_tick)
    st.rounds = 3
    assert rs._dqh_round(sched, st) is False and st.dqh_wall_ends == 1 and st.dqh_evals == 1 and st.dqh_hold_t0 is None
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_DQH_HELD_WALL_MS", "0")
    st2, sched2 = _dqh_sched(lambda rb: True)
    for r in range(1, 40):
        now[0] += 0.05
        st2.rounds = r
        assert rs._dqh_round(sched2, st2) is True                     # 0 = rounds only (§42)


def test_a_raising_held_pass_is_named_and_counted(caplog):
    import logging

    def boom(rb):
        raise RuntimeError("FormhpDetachedCollective")

    st, sched = _dqh_sched(boom)
    st.rounds = 1
    with caplog.at_level(logging.WARNING):
        assert rs._dqh_round(sched, st) is None
    assert st.dqh_errors == 1 and "held pass raised RuntimeError" in caplog.text
    src = __import__("inspect").getsource(rs.loop_step)
    assert "dqh_errors=%d dqh_wall_ends=%d" in src
