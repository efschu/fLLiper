# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-pf5l3c-1113: the second review of PF5L3b (788a126c59; boot 55084d1b60 aborted before READY).

  B1  a NEW episode / rows booking starts while the previous episode's place-swap END is still running (``_ENDING_SWAPS``): exec ``_on_forward`` locked only ``self.closing``. Its swap would be built on
      arenas the old one still writes back, and ``pf2b_rows_release(A)`` would lower the ceiling under B's experts (``ex._pf2b_rows`` is ONE slot). Fix: no new attempt while a swap is live
      (``live_ending_swaps``); one rows booking at a time (gate ``rows_booking_standing`` + household refusal).
  B2  the END runs over several boundaries after the cascade hold is gone and nothing stepped / guarded it: ``driver._pf2b_swap`` (the cascade's own seat: formhp_swap_cascade.py:15059 steps it and plans
      NOTHING while it is in flight; ``edit_ahead`` 13970; room drop 17560) is attached, through a guard that catches a failing step (an exception out of ``_advance`` would disable the cascade).
      Chosen over "hold only after idle": the hold is a time-bounded lendack want (formhp_pf2b_book.py:525 ``bound=2*episode_s``), is released at three places (book.end callers: exec 945, 976, gate 895), and
      never stopped a job already in flight; ``_pf2b_swap`` is the existing mechanism, reads at three cascade sites, one assignment on our side.
  R1  a failing swap step: counted, named, tried again; after ENDING_SWAP_MAX_FAILS "STUCK" once, the swap stays listed (no new episode), the booking stays HELD (nothing unmapped under experts)
  R2  a release that comes after the episode end says so and measures the delay (``DELAYED <ms> ms``)

MUTANTS (each scenario must fail on its own): the start lock without the ending swaps, the swap not attached to the cascade, a booking while another stands, the guard without the catch."""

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

import test_formhp_pf2b_rowsorder_pf5l3b_1113 as O  # noqa: E402
from test_formhp_pf2b_rowsbook_pf5l2_1113 import F2, _acct, _env  # noqa: E402,F401
from test_formhp_pf2b_rowsorder_pf5l3b_1113 import _Rec, _swap, _unpatch_boss  # noqa: E402,F401

from flliper.srt import formhp_pf2b_exec as EX  # noqa: E402
from flliper.srt import formhp_pf2b_gate as G  # noqa: E402
from flliper.srt import formhp_vram_haus as VH  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

SRT = pathlib.Path(G.__file__).parent
CAUGHT = (AssertionError, pytest.fail.Exception, AttributeError)
_N = [0]


def _mutant(fname, old, new, tag):
    path = SRT / fname
    src = path.read_text()
    assert src.count(old) == 1, (fname, old)
    _N[0] += 1
    name = f"_mutant_pf5l3c_{tag}_{_N[0]}"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(path)
    sys.modules[name] = m
    exec(compile(src.replace(old, new), str(path), "exec"), m.__dict__)
    return m


@pytest.fixture(autouse=True)
def _clean():
    EX._ENDING_SWAPS.clear()
    G._ROWS_LIVE.clear()
    yield
    EX._ENDING_SWAPS.clear()
    G._ROWS_LIVE.clear()
    EX._EX["ex"] = None


def _ending(driver=None, ops_busy="an ack is out", mod=EX):
    """A swap whose END is requested and not over (the fake device holds the commit's ack)."""
    sw, ops = _swap()
    ops.busy = ops_busy
    run = object.__new__(mod.EpisodeRun)
    run.swap, run.swap_ended, run.swap_end_due, run.episode = sw, False, False, 1
    run.env = types.SimpleNamespace(cascade=driver)
    run._swap_end()
    assert sw.state != "idle"
    return sw, ops, run


class _Cascade:
    """The part of CascadeSwapDriver._advance the test drives: it plans ('job') only when the attached swap does not own the channel -- the real ``_advance`` is run below."""


# ---------------------------------------------------------------------------------------------------------------------------------------------- B1
def scenario_start_lock(mod=EX):
    sw, ops, run = _ending()                                     # the guard is in EX's list; the module under test gets the same guard
    mod._ENDING_SWAPS[:] = list(EX._ENDING_SWAPS)
    ex = object.__new__(mod.HostPassExecutor)
    ex.closing, ex.run, ex.today_rate, ex.lines, ex.n_episodes = [], None, {}, [], 0
    ex.ep_source = lambda: types.SimpleNamespace(ended=False)
    ex.tick = lambda src="tick": 0
    started = []

    class _Boom:
        def __init__(self, *a, **k):
            started.append(1)
            raise RuntimeError("a new attempt was started")

    old_run, old_warm = mod.EpisodeRun, mod.warm_batch
    mod.EpisodeRun, mod.warm_batch = _Boom, (lambda fb: False)
    try:
        out = ex._on_forward(types.SimpleNamespace(), types.SimpleNamespace(rids=[]))
        assert out is None and not started and ex.run is None, "a new attempt started while the previous place swap's END is not over"
    finally:
        mod.EpisodeRun, mod.warm_batch = old_run, old_warm


def test_b1_no_new_attempt_while_the_previous_swap_end_is_running():
    scenario_start_lock()


def test_mutant_b1_the_lock_without_the_ending_swaps_is_caught():
    mut = _mutant("formhp_pf2b_exec.py", "        if run is None and not self.closing and live_ending_swaps():", "        if False:", "b1")
    with pytest.raises(CAUGHT + (RuntimeError,)):
        scenario_start_lock(mut)


def test_control_b1_an_unchanged_reload_passes():
    old = "        if run is None and not self.closing and live_ending_swaps():"
    scenario_start_lock(_mutant("formhp_pf2b_exec.py", old, old, "b1c"))


def test_b1_the_lock_ends_with_the_swap_and_prunes_it():
    sw, ops, run = _ending()
    assert [g.swap for g in EX.live_ending_swaps()] == [sw]
    ops.busy = None
    for _ in range(64):
        sw.step()
        if sw.state == "idle":
            break
    assert sw.state == "idle" and EX.live_ending_swaps() == [] and EX._ENDING_SWAPS == []


def test_b1_one_rows_booking_at_a_time(monkeypatch):
    G.reset_for_tests()
    assert G.rows_book_mib(100_000) == 4096.0
    G._ROWS_LIVE[7] = types.SimpleNamespace()                    # episode 7's booking stands (its swap has not returned the rows)
    assert G.rows_booking_standing() == "7" and G.rows_book_mib(100_000) == 0.0
    G._ROWS_LIVE.clear()
    # the household refuses a second booking by itself (ex._pf2b_rows and the raised levels belong to ONE episode)
    b = VH.BOSS
    _acct(900.0)
    ex = b.surplus_exec = F2.FakeCeiling(k_max=160)
    b.surplus_probe = F2.probe(6000.0)
    assert b.pf2b_rows_book(7, 2048.0)[0] is True
    k1 = ex.arena.k_cap
    ok, note = b.pf2b_rows_book(8, 2048.0)
    assert ok is False and "still booked" in note and ex.arena.k_cap == k1 and 8 not in b._pf2b_rows
    assert ex._pf2b_rows["episode"] == 7                          # the slot still belongs to the first booking
    assert G.rows_booking_standing() == "7"


def test_mutant_b1_a_booking_while_another_stands_is_caught():
    mut = _mutant("formhp_pf2b_gate.py", "        if other:   # pf5l3c-1113 (B1)", "        if False:   # pf5l3c-1113 (B1)", "b1g")
    mut._ROWS_LIVE[7] = types.SimpleNamespace()
    with pytest.raises(CAUGHT):
        assert mut.rows_book_mib(100_000) == 0.0
    mut2 = _mutant("formhp_vram_haus.py", "            if self._pf2b_rows:   # pf5l3c-1113 (B1)", "            if False:   # pf5l3c-1113 (B1)", "b1h")
    h = mut2.arm(0, 32607.0)
    h.measure(free_mib=900.0, src={"frei": "test"})
    b = mut2.BOSS
    b.surplus_exec = F2.FakeCeiling(k_max=160)
    b.surplus_probe = F2.probe(6000.0)
    b.pf2b_rows_book(7, 2048.0)
    with pytest.raises(CAUGHT):
        assert b.pf2b_rows_book(8, 2048.0)[0] is False


# ---------------------------------------------------------------------------------------------------------------------------------------------- B2
def _driver():
    """The object the cascade's ``_advance`` / ``edit_ahead`` read AND the executor attaches to: ONE object (review 3: a copy of the guard hid a detach bug)."""
    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    C = SC.CascadeSwapDriver
    return types.SimpleNamespace(state=C.IDLE, IDLE=C.IDLE, STAGING_DOWN=C.STAGING_DOWN, PREPARED=C.PREPARED, STAGING_UP=C.STAGING_UP, COMMITTING=C.COMMITTING, _pf2b_swap=None, skips={},   # skips: the TICKWHY counters of formhp-advcount-1118 (every return of _advance is counted)
                                
                                 _commit_fence=lambda: None, _prerow=None, _cancel=True, jobs=[], yield_to_kv=lambda: None)


def scenario_cascade_waits(mod=EX):
    """The REAL ``CascadeSwapDriver._advance`` over an ending swap: while the swap is in flight it plans nothing (the sentinel ``yield_to_kv`` = the first thing _advance does after it), it steps the swap,
    and once the swap is idle the cascade goes on."""
    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    me = _driver()
    me.yield_to_kv = lambda: me.jobs.append("job")
    sw, ops, run = _ending(driver=me, mod=mod)
    guard = mod._ENDING_SWAPS[0]
    assert me._pf2b_swap is guard, "the ending swap is not attached to the cascade"
    ops.busy = "the moved-back record is out"
    for _ in range(3):
        SC.CascadeSwapDriver._advance(me)
    assert me.jobs == [] and sw.state != "idle", (me.jobs, sw.state)          # no cascade job planned between the END's steps
    ops.busy = None
    ops.slow = 0
    for _ in range(64):
        assert me.jobs == [], "the cascade planned while the swap was not idle"
        SC.CascadeSwapDriver._advance(me)
        if sw.state == "idle":
            break
    assert sw.state == "idle", sw.state
    SC.CascadeSwapDriver._advance(me)
    assert me.jobs and set(me.jobs) == {"job"}, "the cascade did not go on after the swap was idle"
    assert mod.live_ending_swaps() == [] and me._pf2b_swap is None, "the idle swap stays attached to the REAL driver object"


def test_b2_the_cascade_steps_the_ending_swap_and_plans_nothing_until_it_is_idle():
    scenario_cascade_waits()


def test_mutant_b2_a_swap_not_attached_to_the_cascade_is_caught():
    mut = _mutant("formhp_pf2b_exec.py", "                g.driver._pf2b_swap = g\n", "                pass\n", "b2")
    with pytest.raises(CAUGHT):
        scenario_cascade_waits(mut)


def test_b2_edit_ahead_reports_the_live_edit_while_the_swap_is_in_flight():
    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    me = _driver()
    me._cancel = False
    sw, ops, run = _ending(driver=me)
    assert sw.state not in ("idle", "active") and SC.CascadeSwapDriver.edit_ahead(me) is True


def test_b2_a_driver_that_takes_no_attribute_falls_back_to_the_ack_tick():
    class _Slots:
        __slots__ = ()

    sw, ops, run = _ending(driver=_Slots())
    g = EX._ENDING_SWAPS[0]
    assert g.driver is None
    ex = object.__new__(EX.HostPassExecutor)
    ex.closing = []
    ops.busy = None
    for _ in range(64):
        ex.tick("ack")
        if sw.state == "idle":
            break
    assert sw.state == "idle"


# ---------------------------------------------------------------------------------------------------------------------------------------------- R1
def scenario_stuck(mod=EX, monkeypatch=None):
    """The bound: a swap that WAITS (its commit's ack never comes -- no exception) and a swap whose step RAISES both end in STUCK after the bound, DETACHED from the real driver object."""
    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    monkeypatch.setenv(mod.ENDING_SWAP_MAX_STEPS_ENV, "5")
    me = _driver()
    sw, ops, run = _ending(driver=me, mod=mod)
    g = mod._ENDING_SWAPS[0]
    ops.busy = "the previous record is not acked yet"
    rec = _Rec([])
    VH.BOSS.pf2b_rows_release = rec
    ep = types.SimpleNamespace(rows_episode=7, rows_swap=sw)
    sw.on_returned = lambda: G.rows_release(ep, force=True)
    for _ in range(5):
        assert g.step() is True and me._pf2b_swap is g
    assert g.step() is False and g.stuck is True, "after the bound the guard says STUCK and lets the cascade go on"
    assert me._pf2b_swap is None, "a STUCK guard stays attached: edit_ahead / the room drop would read a swap for ever"
    me._cancel = False
    assert SC.CascadeSwapDriver.edit_ahead(me) is False
    assert rec.calls == [], "the rows booking must stay HELD after a swap that did not come back"
    assert G.rows_release(ep) is False and ep.rows_release_due is True        # the sweep keeps deferring: nothing is unmapped under experts the swap may hold
    assert mod.live_ending_swaps() == [g], "a stuck swap stays listed: no new PF2b episode this boot"


def test_r1_a_swap_that_waits_without_an_exception_reaches_stuck_and_is_detached(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    scenario_stuck(monkeypatch=monkeypatch)
    assert any("ENDING place swap STUCK" in r.getMessage() and "without a change of state" in r.getMessage() for r in caplog.records)


def test_mutant_r1_a_bound_that_never_fires_is_caught(monkeypatch):
    mut = _mutant("formhp_pf2b_exec.py", "        if self.still >= _end_swap_bound():", "        if False:", "r1")
    with pytest.raises(CAUGHT):
        scenario_stuck(mut, monkeypatch)


def test_r1_a_failing_step_is_named_tried_again_and_ends_in_stuck_too(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    monkeypatch.setenv(EX.ENDING_SWAP_MAX_STEPS_ENV, "3")
    me = _driver()
    sw, ops, run = _ending(driver=me)
    g = EX._ENDING_SWAPS[0]
    sw.step = lambda: (_ for _ in ()).throw(ValueError("the control channel is gone"))
    assert [g.step() for _ in range(3)] == [True, True, True], "an exception out of the swap must not leave the guard (it would disable the cascade)"
    assert g.step() is False and g.stuck and me._pf2b_swap is None
    assert any("ENDING place swap step raised ValueError" in r.getMessage() for r in caplog.records)


def test_mutant_r1_a_guard_without_the_catch_is_caught(monkeypatch):
    mut = _mutant("formhp_pf2b_exec.py", "            except Exception as exc:  # noqa: BLE001 -- an exception out of ``_advance`` would disable the cascade", "            except KeyError as exc:  # noqa: BLE001", "r1c")
    monkeypatch.setenv(EX.ENDING_SWAP_MAX_STEPS_ENV, "3")
    me = _driver()
    sw, ops, run = _ending(driver=me, mod=mut)
    g = mut._ENDING_SWAPS[0]
    sw.step = lambda: (_ for _ in ()).throw(ValueError("x"))
    with pytest.raises(ValueError):
        g.step()


# ---------------------------------------------------------------------------------------------------------------------------------------------- R2
def test_r2_a_release_after_the_episode_end_says_delayed_and_measures_it(monkeypatch):
    seen = []
    VH.BOSS.pf2b_rows_release = lambda e, why="x": seen.append(why) or 0.0
    sw, ops = _swap()
    ep = types.SimpleNamespace(rows_episode=7, rows_swap=sw)
    t = [100.0]
    monkeypatch.setattr(G.time, "monotonic", lambda: t[0])
    assert G.rows_release(ep) is False                      # the episode ended, the swap still holds experts: deferred, timestamped
    t[0] = 100.25
    assert G.rows_release(ep, force=True) is True           # the swap returned its rows 250 ms later
    assert len(seen) == 1 and seen[0].startswith("DELAYED 250 ms after the episode end"), seen
    seen.clear()
    ep2 = types.SimpleNamespace(rows_episode=8)             # no swap: released at once, the plain reason
    assert G.rows_release(ep2) is True and seen == ["gate episode end"], seen
