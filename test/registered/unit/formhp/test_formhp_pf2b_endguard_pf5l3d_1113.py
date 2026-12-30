# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-pf5l3d-1113: the third review of PF5L3c (468539e428; B1 ok, two new blockers from the B2 fix and four risks).

  a   DEADLOCK: the guard passed ``PlaceSwap.step()`` on 1:1 (True while not idle) and ``_advance`` returns at once on True, before any job branch (formhp_swap_cascade.py:15059-15063) -- a cascade job IN FLIGHT
      never reached IDLE, while the swap's END commits wait for an EMPTY cascade (``commit_ready`` "the cascade has a job in flight", xfer.py:595-596; ``cascade_idle`` = driver.state == IDLE, swapbuild.py:396).
      Waiting raises nothing: no STUCK, the cascade planned never again. Now: a job in flight -> ``step()`` False and the swap is not stepped; IDLE -> the swap is stepped and True (nothing planned).
  b   DENSE-FREE (default on, formhp_pf2b_densefree.py:46): the hold is gone at C1 (``_release_sent`` -> ``_pb.end(part="hold")``), the swap stays ACTIVE until C3 (``swap_end_due``) and was neither attached nor
      listed: the cascade planned beside it. Now: the guard is attached at C1.
  c   a STUCK guard is DETACHED from ``driver._pf2b_swap`` (edit_ahead / drop_for_room read it for ever otherwise)
  d   NO PROGRESS BOUND: an unlend that is NACKed for ever / a commit that waits for an ack raises nothing: ONE bound (steps without a change of state) -> STUCK + detach, the rows booking stays held
  e   risk 4: a peer room (``_peer_room_start``) is not started on the 3080 tails while the swap writes back (``_peer_tail_for`` reads the live mirror: the vacated slots and the tails with the dense bytes are free)

MUTANTS (each scenario must fail on its own): the guard passing the swap's True through while a job runs (the deadlock), no attach at C1, no detach at STUCK, no bound, no peer-room refusal."""

from __future__ import annotations

import importlib.util
import logging
import os
import pathlib
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_formhp_pf2b_xfer_1108 as X108  # noqa: E402
from test_formhp_pf2b_endlock_pf5l3c_1113 import _driver, _ending, _clean, _mutant  # noqa: E402,F401
from test_formhp_pf2b_rowsbook_pf5l2_1113 import _env  # noqa: E402,F401
from test_formhp_pf2b_end2_1109 import _end2_reset  # noqa: E402,F401  (the END2 / executor harness fixtures of the dense-free scenario)
from test_formhp_pf2b_exec_1109 import _reset  # noqa: E402,F401
from test_formhp_pf2b_rowsorder_pf5l3b_1113 import _Rec, _swap, _unpatch_boss  # noqa: E402,F401

from flliper.srt import formhp_pf2b_exec as EX  # noqa: E402
from flliper.srt import formhp_pf2b_gate as G  # noqa: E402
from flliper.srt import formhp_pf2b_xfer as X  # noqa: E402
from flliper.srt import formhp_vram_haus as VH  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

CAUGHT = (AssertionError, pytest.fail.Exception, AttributeError)


def _sc():
    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    return SC


def _job_driver(job_ends_after=3):
    """A driver with a cascade job IN FLIGHT: the state is not IDLE, ``_bg_finished`` (the first thing the STAGING_UP branch of ``_advance`` asks) counts the calls and ends the job (state -> IDLE) at the
    ``job_ends_after``-th. The swap's ``commit_ready`` is tied to it exactly like swapbuild.py:396: ``cascade_idle = driver.state == IDLE``."""
    SC = _sc()
    me = _driver()
    me.state, me.bg_calls, me._cancel = SC.CascadeSwapDriver.STAGING_UP, 0, False
    me.job = types.SimpleNamespace(room=None)

    def bg():
        me.bg_calls += 1
        if me.bg_calls >= job_ends_after:
            me.state, me._cancel = SC.CascadeSwapDriver.IDLE, True        # the job ended; what _advance does next at IDLE is the sentinel (``_cancel`` -> yield_to_kv)
        return False

    me._bg_finished = bg
    me.yield_to_kv = lambda: me.jobs.append("job")
    return me


# ---------------------------------------------------------------------------------------------------------------------------------------------- a
def scenario_job_in_flight(mod=EX):
    SC = _sc()
    me = _job_driver()
    sw, ops, run = _ending(driver=me, mod=mod)
    g = mod._ENDING_SWAPS[0]

    class Idle:                                             # the swap's cascade_idle, tied to the real driver (swapbuild.py:396)
        pass

    real_commit_ready = ops.commit_ready
    ops.commit_ready = lambda: None if me.state == me.IDLE else "the cascade has a job in flight"
    ops.busy = None
    log0 = list(ops.log)
    for i in range(40):
        SC.CascadeSwapDriver._advance(me)
        if me.state != me.IDLE:
            assert ops.log == log0 and g.swap_state == sw.state and me.jobs == [], f"the swap was stepped / a job planned while a cascade job was in flight (step {i})"
        if sw.state == "idle":
            break
    assert me.bg_calls >= 1, "the cascade's job branch never ran: the guard blocked a job in flight (deadlock)"
    assert me.state == me.IDLE and sw.state == "idle", (me.state, sw.state, me.bg_calls)
    assert me.jobs == [] or set(me.jobs) == {"job"}
    return ops.log


def test_a_a_job_in_flight_runs_to_its_end_then_the_swap_ends_and_nothing_is_planned_between():
    log = scenario_job_in_flight()
    assert "restore" in log and "release" in log


def test_mutant_a_the_guard_passing_the_swaps_true_through_while_a_job_runs_is_the_deadlock_and_is_caught():
    mut = _mutant("formhp_pf2b_exec.py", "        run = self._cascade_idle()\n        err = None", "        run = True\n        err = None", "a")
    with pytest.raises(CAUGHT):
        scenario_job_in_flight(mut)


def test_mutant_a_the_guard_returning_true_for_a_running_job_is_caught():
    mut = _mutant("formhp_pf2b_exec.py", "        return r if run else False\n", "        return True\n", "a2")
    with pytest.raises(CAUGHT):
        scenario_job_in_flight(mut)


def test_a_the_cascade_facing_state_is_idle_while_a_job_runs_and_the_swaps_when_the_cascade_is_idle():
    SC = _sc()
    me = _job_driver(job_ends_after=99)
    me._cancel = False
    sw, ops, run = _ending(driver=me)
    g = EX._ENDING_SWAPS[0]
    assert g.state == "idle"                                 # what edit_ahead / the room drop read: a job's own edits are not blocked by the swap
    me.state = me.IDLE
    assert g.state == sw.state and sw.state not in ("idle", "active") and SC.CascadeSwapDriver.edit_ahead(me) is True


# ---------------------------------------------------------------------------------------------------------------------------------------------- b
def _dense_free_episode(monkeypatch, mod=EX):
    import test_formhp_pf2bdensepeer_1110 as DP

    class ActiveSwap(DP.PeerSwap):
        """Active until its END is requested; then in flight until one step ran on an empty cascade."""

        def __init__(self):
            super().__init__(peers=True)
            self.state = "active"

        def request_end(self):
            super().request_end()
            self.state = "intra_back"

        def step(self):
            self.n += 1
            if self.state == "intra_back":
                self.state = "idle"
            return self.state != "idle"

    drv = _driver()
    sw = ActiveSwap()
    ex, ep, ctl, run, df, haus = _episode_with_driver(monkeypatch, DP, sw, drv)
    return ex, ep, ctl, run, df, haus, sw, drv, DP


def _episode_with_driver(monkeypatch, DP, swap, drv):
    E2T, XT, EV = DP.E2T, DP.XT, DP.EV
    E2T._record_book(monkeypatch)
    cfgs, ctl, pg = E2T._host_world(monkeypatch)
    ex, ep, ctl, holder, finals, haus = XT.make([("5090", 0, 4), ("3080a", 4, 8)], swap=swap, control=ctl, boot=cfgs[0])
    env = ex.env_factory()
    env.cascade = drv
    assert XT._drive(ex, XT.batch([8])) is not None
    run = ex.run
    c, ts, _o = DP._card_with_layers()
    df = DP.DF.DenseFree(DP.FakeOps(c))
    run.env.dense_free, run.env.dense_sources = df, (lambda plan, mr: ts)
    run._dense_release(None)
    assert not df.resident and run.end2
    EV.clear()
    ep.ended = True
    ex._on_forward(XT.MR, XT.batch([5]))      # the END goes out (C1)
    ep.pf2b_deferred = True
    return ex, ep, ctl, run, df, haus


def scenario_dense_free_c1(monkeypatch, mod=EX):
    SC = _sc()
    import test_formhp_pf2b_exec_1109 as XT

    old_x = XT.X
    XT.X = mod                                             # the harness builds the executor from the module under test (a mutant copy too)
    try:
        ex, ep, ctl, run, df, haus, sw, drv, DP = _dense_free_episode(monkeypatch, mod)
        assert run.swap_end_due and sw.end_calls == 0 and sw.state == "active", "C1 must leave the swap active (the reload's source)"
        assert drv._pf2b_swap is not None and drv._pf2b_swap.swap is sw, "C1: the hold is gone but the swap is not attached to the cascade (it plans beside the active swap)"
        assert [g.swap for g in mod._ENDING_SWAPS] == [sw]
        drv.yield_to_kv = lambda: drv.jobs.append("job")
        for _ in range(3):
            SC.CascadeSwapDriver._advance(drv)                 # between C1 and C3: the cascade must plan nothing
        assert drv.jobs == [] and sw.state == "active"
        return ex, run, sw, drv, df, DP, ctl
    finally:
        XT.X = old_x


def test_b_dense_free_c1_attaches_the_guard_and_the_cascade_plans_nothing_until_the_swap_ended(monkeypatch):
    SC = _sc()
    ex, run, sw, drv, df, DP, ctl = scenario_dense_free_c1(monkeypatch)
    DP._finish(ctl, run)                                    # C2 -> C3
    EX._EX["ex"] = ex
    assert ex.tick("ack") == 0 and run.close_phase == "done"        # C3: the reload read the stage copies, THEN the swap's end
    assert sw.end_calls == 1 and sw.state == "intra_back" and not run.swap_end_due
    assert drv.jobs == []
    for _ in range(8):
        SC.CascadeSwapDriver._advance(drv)                  # the cascade steps the END and plans only when it is idle
        if sw.state == "idle":
            break
    assert sw.state == "idle" and drv._pf2b_swap is None and EX.live_ending_swaps() == [], "the guard of the ended swap stays attached"
    SC.CascadeSwapDriver._advance(drv)
    assert drv.jobs and set(drv.jobs) == {"job"}


def test_mutant_b_no_attach_at_c1_is_caught(monkeypatch):
    mut = _mutant("formhp_pf2b_exec.py", "            self._guard_swap()      # pf5l3d-1113 (review 3, B2-b)", "            pass      # pf5l3d-1113 (review 3, B2-b)", "b")
    with pytest.raises(CAUGHT):
        scenario_dense_free_c1(monkeypatch, mut)


# ---------------------------------------------------------------------------------------------------------------------------------------------- c / d
class _NackOps(X108.FakeOps):
    """An unlend the stage NACKs for ever ("still holds N MiB": xfer.py:390-395 asks again at a later event, formhp_pf2b_xfer.unlend_result False)."""

    busy = None

    def unlend(self):
        return None

    def unlend_result(self):
        return False


def _unlending():
    arenas, heat, mem, cells, fields = X108._setup()
    need = {1: [("a/w", 150), ("a/b", 20), ("c/w", 64)], 2: [("d/w", 90)]}
    plan = X.plan_xfer(arenas, heat, need, {l: list(range(100, 110)) for l in range(X108.L)}, host_tier=X108.HOST, align=16)
    ops = _NackOps(mem, cells, fields)
    sw = X.PlaceSwap(plan, ops)
    sw.state = "active"
    sw.committed["lent"] = True                             # the swap lent rows to the stage: its END must unlend first
    return sw, ops


def scenario_nack_bound(mod=EX, monkeypatch=None):
    monkeypatch.setenv(mod.ENDING_SWAP_MAX_STEPS_ENV, "5")
    me = _driver()
    sw, ops = _unlending()
    sw.request_end()
    assert sw.state == "unlend"
    g = mod._EndingSwap(sw, me, 3)
    mod._ENDING_SWAPS.append(g)
    me._pf2b_swap = g
    rec = _Rec([])
    VH.BOSS.pf2b_rows_release = rec
    ep = types.SimpleNamespace(rows_episode=9, rows_swap=sw)
    sw.on_returned = lambda: G.rows_release(ep, force=True)
    seen = [g.step() for _ in range(5)]
    assert all(seen) and sw.state == "unlend" and me._pf2b_swap is g, "no exception, no state change: the guard waits (True) until the bound"
    assert g.step() is False and g.stuck, "the NACK loop has no bound: the guard never says STUCK"
    assert me._pf2b_swap is None, "STUCK must detach the guard from the real driver object"
    assert rec.calls == [] and G.rows_release(ep) is False and ep.rows_release_due is True        # the booking stays HELD
    assert mod.live_ending_swaps() == [g]                  # no new PF2b episode this boot
    return me, g


def test_d_an_unlend_that_is_nacked_for_ever_reaches_stuck_is_detached_and_keeps_the_booking(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    me, g = scenario_nack_bound(monkeypatch=monkeypatch)
    assert any("ENDING place swap STUCK" in r.getMessage() and "without a change of state" in r.getMessage() for r in caplog.records)


def test_mutant_d_no_bound_is_caught(monkeypatch):
    mut = _mutant("formhp_pf2b_exec.py", "        if self.still >= _end_swap_bound():", "        if False:", "d")
    with pytest.raises(CAUGHT):
        scenario_nack_bound(mut, monkeypatch)


def test_mutant_c_a_stuck_guard_that_stays_attached_is_caught(monkeypatch):
    mut = _mutant("formhp_pf2b_exec.py", "                     \"for it stay HELD (the ceiling is not lowered under experts the swap may still hold)\", MARK, self.episode, self.swap_state, why)\n        self.detach()",
                  "                     \"for it stay HELD (the ceiling is not lowered under experts the swap may still hold)\", MARK, self.episode, self.swap_state, why)", "c")
    with pytest.raises(CAUGHT):
        scenario_nack_bound(mut, monkeypatch)


def test_c_after_stuck_edit_ahead_and_drop_for_room_read_no_swap(monkeypatch):
    SC = _sc()
    monkeypatch.setattr(SC, "_cw_safepoint_on", lambda: True)
    monkeypatch.setattr(SC, "_room_preempt_on", lambda: True)
    monkeypatch.setattr(SC.CascadeSwapDriver, "yield_to_kv", lambda self, protect=False: None)
    me, g = scenario_nack_bound(monkeypatch=monkeypatch)
    me.state = SC.CascadeSwapDriver.STAGING_UP
    me.job, me.disabled, me.skips, me._in_commit, me._cancel = types.SimpleNamespace(room=None, flip=False, land_sent=False), None, {}, False, False
    me.COMMITTING, me.STAGING_UP = SC.CascadeSwapDriver.COMMITTING, SC.CascadeSwapDriver.STAGING_UP
    me.jobs = []
    assert SC.CascadeSwapDriver.drop_for_room(me) is True, "a stuck swap still blocks the room drop"
    me.state = me.IDLE
    assert SC.CascadeSwapDriver.edit_ahead(me) is False


# ---------------------------------------------------------------------------------------------------------------------------------------------- e
def scenario_peer_room(mod=EX):
    SC = _sc()
    me = _driver()
    me.__dict__.setdefault("_peer_room_req", {})
    sw, ops, run = _ending(driver=me, mod=mod)
    why = SC.CascadeSwapDriver._peer_room_start(me, 1, {0: 4}, 512.0)
    assert why is not None and "PF2b" in why, f"a peer room was started while the swap writes back ({why!r})"
    me._pf2b_swap = None
    why2 = SC.CascadeSwapDriver._peer_room_start(me, 1, {0: 4}, 512.0)
    assert not (why2 and "PF2b" in why2), why2


def test_e_no_peer_room_while_the_swap_writes_back():
    scenario_peer_room()


def test_mutant_e_no_peer_room_refusal_is_caught(monkeypatch):
    SC = _sc()
    path = pathlib.Path(SC.__file__)
    src = path.read_text()
    old = '        if _pf is not None and getattr(_pf, "live", False):'
    assert src.count(old) == 1
    name = "_mutant_pf5l3d_e"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(path)
    sys.modules[name] = m
    exec(compile(src.replace(old, "        if False:"), str(path), "exec"), m.__dict__)
    me = _driver()
    me.__dict__.setdefault("_peer_room_req", {})
    sw, ops, run = _ending(driver=me)
    try:
        why = m.CascadeSwapDriver._peer_room_start(me, 1, {0: 4}, 512.0)
    except Exception:  # noqa: BLE001 -- the mutant runs on past the refusal into the rest of the method: any outcome but the PF2b refusal is "caught"
        why = None
    with pytest.raises(CAUGHT):
        assert why is not None and "PF2b" in why
