# SPDX-License-Identifier: Apache-2.0
"""formhp-shadow-1110 S5a (swap T1): the FILL job of the shadow book. ``CascadeSwapDriver.shadow_fill``
launches a ring-shaped job that lands the bytes of each expert into a FREE spare home of a Marlin peer and ENDS at the LAND receipt
(``fill_only``: ``_fill_step`` reads the ack, ``_fill_finish`` books READY shadows -- the tables keep their owners, no COMMIT record goes
out). Refusals are NAMED in ``skips["shadow_refused_<grund>"]``; ``_shadow_stale_homes`` drops the shadow of every home a REAL commit
filled; ``window_line`` speaks fills / fill_moves beside the pending counters. CPU only (object.__new__ drivers, SimpleNamespace jobs).

Pinned: every named refusal counts ``skips["shadow_refused_<grund>"]``, answers False and touches NO cascade state (cascade_disabled, busy
by job or by state, empty, dest_not_marlin_peer for a NON-peer destination, dest_v100_no_discard for a V100 seat (review D4, until the discard record of T1.6b), dest_is_shadow,
src_not_home / dest_not_spare through a raising ``_check_flip``, k_full, build_refused); ``FLLIPER_FORMHP_SHADOW=0`` answers False WITHOUT any
counter; the success path builds ONE job (fill_only / ring / flip, trigger "shadow-fill", moves + ring_cells, next_job +1, ONE ``_launch``,
True) whose id carries ``formhp_shadow.FILL_JOB_BIT`` while the counter stays plain; the
fill_only guards of ``edit_ahead`` (STAGING_DOWN and STAGING_UP) answer False where the pair-job formula answers True, and a job without
fill_only keeps the old answers; ``_fill_step`` maps ack / nack / ok to publish_busy / plain drop / booking; ``_fill_finish`` books READY
shadows (``lookup`` answers), counts fills_done / fill_moves / shadow_fill_jobs, keeps jobs_done, resets job / state / _cancel / _in_commit
and sends NO control record; ``_commit_body`` with fill_only never asks ``_run_held``, never counts ``edit_defer`` and ends in
``_fill_step`` after the LAND -- WITHOUT fill_only ``_run_held`` is asked again (mutant check); ``_shadow_stale_homes`` drops the committed
home only -- another home of the same expert stays, nothing happens under the off switch, and its ``_commit_finish`` call site stands in
the source exactly once; the FORMHP-SWAP-SHADOW line carries fills=<n>(+<delta>), fill_moves and ``refused=grund:n,...`` with deltas since
the last line, stays silent under the switch, and ``ShadowState.prev`` holds seven fields (fills + flips pairs since T1.4); the three S5a source pins stand in
``formhp_swap_cascade.py`` exactly once each.
"""

from __future__ import annotations

import logging
import os
import types

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt.layers.moe import formhp_shadow as sh  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402

D = sc.CascadeSwapDriver
PEER = 1        # TIER_PEER1 -- only Marlin peers take a shadow
CPU = 3         # TIER_CPU -- the V100-side rule of the docstring: refused by name here


def _drv(**kw):
    """The minimal plan-thread driver of the fill path (plain attrs, like the real one; every test reads its own subset)."""
    d = object.__new__(D)
    d.disabled = None
    d.executor = types.SimpleNamespace()
    d.ticks = 0
    d.next_job = 10
    d.skips = {}
    d.job = None
    d.state = D.IDLE
    d.mailbox = None
    d.external_seats = ()
    d.seat_of_tier = None
    d.control = types.SimpleNamespace(acked=lambda: True, send=lambda *a, **k: None)
    for k, v in kw.items():
        setattr(d, k, v)
    return d


def _ahead_job(**kw):
    """A job for ``edit_ahead``: no halves, a flip whose LAND is already out (the first STAGING_UP branch stays quiet)."""
    return _drv_job(**kw)


def _drv_job(**kw):
    j = types.SimpleNamespace(id=5, flip=True, land_sent=True, room=None, path={}, up=[], bup=[], fill_only=False)
    for k, v in kw.items():
        setattr(j, k, v)
    return j


# ------------------------------------------------------------------------------------------------- the named refusals
def test_every_named_refusal_counts_and_changes_no_state(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SHADOW", "1")
    mv = [(0, 7, CPU, 0, PEER, 11)]

    d = _drv(disabled="swap stood down")                                   # cascade_disabled
    assert d.shadow_fill(mv) is False
    assert d.skips == {"shadow_refused_cascade_disabled": 1} and d.job is None and d.state == D.IDLE

    d = _drv(job=object())                                                 # busy: a job is in flight
    assert d.shadow_fill(mv) is False
    assert d.skips == {"shadow_refused_busy": 1} and d.job is not None

    d = _drv(state=D.STAGING_DOWN)                                         # busy: the machine is mid-transition
    assert d.shadow_fill(mv) is False
    assert d.skips == {"shadow_refused_busy": 1} and d.state == D.STAGING_DOWN

    d = _drv()                                                             # empty
    assert d.shadow_fill([]) is False
    assert d.skips == {"shadow_refused_empty": 1}

    d = _drv()                                                             # dest_not_marlin_peer: a CPU destination
    assert d.shadow_fill([(0, 7, PEER, 0, CPU, 5)]) is False
    assert d.skips == {"shadow_refused_dest_not_marlin_peer": 1}

    d = _drv(external_seats={1})                                           # review D4: a V100 seat (tier 2 on seat 1) is refused by name again
    launched_v = []
    d._launch = lambda job: launched_v.append(job)
    d._check_flip = lambda moves: None
    assert d.shadow_fill([(0, 7, PEER, 0, 2, 5)]) is False                 # ... until a discard record answers the owed rows (open point T1.6b)
    assert d.skips == {"shadow_refused_dest_v100_no_discard": 1} and launched_v == [] and d.job is None
    d = _drv()                                                             # the same tier on a v2 rig (no external seats) still fills
    launched_v2 = []
    d._launch = lambda job: launched_v2.append(job)
    d._check_flip = lambda moves: None
    sh.book_of(d.executor).shadow.add(0, PEER, 5, 7)
    sh.book_of(d.executor).shadow.mark_ready(0, PEER, 5)
    assert d.shadow_fill([(0, 7, PEER, 0, PEER, 5)]) is True and len(launched_v2) == 1

    d = _drv()                                                             # dest_is_shadow: another expert holds the home
    sh.book_of(d.executor).shadow.add(0, PEER, 11, 7)
    assert d.shadow_fill([(0, 9, CPU, 0, PEER, 11)]) is False
    assert d.skips == {"shadow_refused_dest_is_shadow": 1}
    assert sh.book_of(d.executor).shadow.homes_of(0, PEER) == {11: 7}      # the refusal changed no booking

    def raise_home(moves):
        raise ValueError("expert 7 sits in 9, its move starts at 4")

    def raise_spare(moves):
        raise ValueError("home 5 is taken")

    d = _drv()                                                             # src_not_home: _check_flip names the source
    d._check_flip = raise_home
    assert d.shadow_fill(mv) is False
    assert d.skips == {"shadow_refused_src_not_home": 1} and d.job is None

    d = _drv()                                                             # dest_not_spare: every other _check_flip refusal
    d._check_flip = raise_spare
    assert d.shadow_fill(mv) is False
    assert d.skips == {"shadow_refused_dest_not_spare": 1}

    monkeypatch.setenv("FLLIPER_FORMHP_SHADOW_K", "2")                     # k_full: the (layer, tier) supply bound
    d = _drv()
    d._check_flip = lambda moves: None                                     # the flip check itself is the next pin's pair
    st = sh.book_of(d.executor)
    st.shadow.add(5, PEER, 20, 31)
    st.shadow.add(5, PEER, 21, 32)
    assert d.shadow_fill([(5, 33, CPU, 0, PEER, 22)]) is False
    assert d.skips == {"shadow_refused_k_full": 1}
    assert st.shadow.homes_of(5, PEER) == {20: 31, 21: 32}                 # nothing was added on the refused path


def test_the_off_switch_answers_false_without_a_counter(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SHADOW", "0")
    assert sh.enabled() is False
    d = _drv()
    assert d.shadow_fill([(0, 7, CPU, 0, PEER, 11)]) is False              # off: nothing to fill, nothing to count
    assert d.skips == {} and d.job is None and d.state == D.IDLE


# ------------------------------------------------------------------------------------------------- the launched fill job
def test_a_successful_fill_launches_one_fill_only_job(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SHADOW", "1")
    d = _drv()
    seen = []
    d._launch = lambda job: seen.append(job)
    d._check_flip = lambda moves: None                                     # the spare/source check runs in its own real boot
    mv = [(0, 7, CPU, 0, PEER, 11), (0, 8, CPU, 0, PEER, 12)]
    assert d.shadow_fill(mv) is True
    assert len(seen) == 1 and d.skips == {}                                # one job, no refusal beside it
    job = seen[0]
    assert job.fill_only is True and job.ring is True and job.flip is True
    assert job.trigger == "shadow-fill" and job.moves == list(mv)
    assert tuple(job.ring_cells.shape) == (2, 5)                           # the ring's COMMIT cells over the same moves
    assert job.id == (10 | sh.FILL_JOB_BIT) and d.next_job == 11           # the id carries the FILL marker; the counter itself moved on plain
    assert sh.is_fill_job(job.id) and not sh.is_fill_job(d.next_job)       # the marker reads back through is_fill_job only


def test_a_refused_build_counts_by_name_and_leaves_the_machine_idle(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SHADOW", "1")

    def boom(job):
        raise sc.BuildRefusedError("no BAR1 lanes")

    d = _drv()
    d._check_flip = lambda moves: None
    d._launch = boom
    assert d.shadow_fill([(0, 7, CPU, 0, PEER, 11)]) is False
    assert d.skips == {"shadow_refused_build_refused": 1} and d.job is None and d.state == D.IDLE


# ------------------------------------------------------------------------------------------------- the fill_only guards of edit_ahead
def test_a_fill_job_never_asks_for_a_live_edit_at_either_staging_path():
    d = _drv(state=D.STAGING_DOWN, job=_ahead_job(fill_only=True))
    d._up_idle = lambda: True
    assert d.edit_ahead() is False                             # the pair-job formula would answer True here (no up/bup halves)
    d2 = _drv(state=D.STAGING_UP, job=_ahead_job(fill_only=True))
    d2._up_idle = lambda: True
    assert d2.edit_ahead() is False                            # the rest of a fill is the ack read + the books, not an edit
    d3 = _drv(state=D.STAGING_DOWN, job=_ahead_job())          # regression: WITHOUT fill_only the old answers stand ...
    d3._up_idle = lambda: True
    assert d3.edit_ahead() is True                             # ... the straight-to-commit answer of a job without halves
    d4 = _drv(state=D.STAGING_UP, job=_ahead_job())
    d4._up_idle = lambda: True
    assert d4.edit_ahead() is True                             # ... and the pair job's busy-step edit


# ------------------------------------------------------------------------------------------------- _fill_step
def test_fill_step_waits_on_the_ack_and_drops_on_a_nack_without_booking(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SHADOW", "1")
    d = _drv()
    done = []
    monkeypatch.setattr(D, "_fill_finish", lambda drv, job: done.append("finish"))
    job = _drv_job(id=1, moves=[(0, 7, CPU, 0, PEER, 11)])

    d._ack_ok = lambda: False                                  # not receipted: ask again at the next boundary
    D._fill_step(d, job)
    assert d.skips == {"publish_busy": 1} and done == []

    d._ack_ok = lambda: True                                   # a NACK ends the job itself -- no booking after it
    monkeypatch.setattr(D, "_nack_drop", lambda drv, j, where: True)
    D._fill_step(d, job)
    assert done == [] and sh.book_of(d.executor).fills_done == 0

    monkeypatch.setattr(D, "_nack_drop", lambda drv, j, where: False)
    D._fill_step(d, job)
    assert done == ["finish"]                                  # receipted: the booking half runs


# ------------------------------------------------------------------------------------------------- _fill_finish
def test_fill_finish_books_ready_shadows_and_ends_the_job_without_a_commit_record(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SHADOW", "1")
    sends = []
    d = _drv(control=types.SimpleNamespace(acked=lambda: True, send=lambda *a, **k: sends.append(1)))
    d.jobs_done = 7
    d.job = _drv_job()
    d.state = D.COMMITTING
    d._in_commit = True
    d._cancel = True
    job = _drv_job(id=4, moves=[(3, 7, CPU, 0, PEER, 10), (3, 8, CPU, 0, PEER, 11)])
    D._fill_finish(d, job)
    st = sh.book_of(d.executor)
    assert st.shadow.lookup(3, PEER, 7) == 10 and st.shadow.lookup(3, PEER, 8) == 11   # add + mark_ready (lookup only finds READY)
    assert st.fills_done == 1 and st.fill_moves == 2           # the fills counters -- NOT jobs_done ...
    assert d.jobs_done == 7                                    # ... which counts swaps and stayed put
    assert d.skips == {"shadow_fill_jobs": 1}
    assert d.job is None and d.state == D.IDLE and d._cancel is False and d._in_commit is False
    assert job.staged == [] and job.dev_land == []
    assert sends == []                                         # no bookkeep, no COMMIT record over the control


# ------------------------------------------------------------------------------------------------- _commit_body with fill_only
def test_commit_body_holds_a_fill_job_to_the_land_ack_without_run_hold_or_edit_defer(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SHADOW", "1")
    calls = []
    monkeypatch.setattr(D, "_run_held", lambda drv: calls.append("held") or True)
    monkeypatch.setattr(D, "_fill_step", lambda drv, job: calls.append("fill_step"))

    d = _drv(state=D.COMMITTING, _dev_busy=True, job=_drv_job(fill_only=True))
    d._send_land = lambda: calls.append("land") or True
    d._commit_flip = lambda: calls.append("flip")
    d._commit_body()
    assert calls == ["land", "fill_step"]                      # _run_held was never asked; the busy-step edit defer never bit
    assert d.skips == {}                                       # neither edit_defer nor anything else counted

    calls2 = []                                                # mutant check: WITHOUT fill_only the RUN hold is asked again
    monkeypatch.setattr(D, "_run_held", lambda drv: calls2.append("held") or True)
    monkeypatch.setattr(D, "_fill_step", lambda drv, job: calls2.append("fill_step"))
    d2 = _drv(state=D.COMMITTING, job=_drv_job(fill_only=False))
    d2._send_land = lambda: calls2.append("land") or True
    D._commit_body(d2)
    assert calls2 == ["held"]                                  # the halt returns before the LAND send of a pair job


# ------------------------------------------------------------------------------------------------- _shadow_stale_homes
def test_a_committed_home_drops_its_shadow_and_other_homes_stay(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SHADOW", "1")
    d = _drv()
    st = sh.book_of(d.executor)
    st.shadow.add(3, PEER, 10, 7)                              # the home the REAL commit fills
    st.shadow.add(4, PEER, 20, 7)                              # the same expert's shadow at another home
    D._shadow_stale_homes(d, _drv_job(moves=[(3, 7, CPU, 0, PEER, 10)]))
    assert st.shadow.homes_of(3, PEER) == {} and st.shadow.homes_of(4, PEER) == {20: 7}
    src = open(sc.__file__, encoding="utf-8").read()           # the call site of _commit_finish stands (the drop rides every commit)
    assert src.count("CascadeSwapDriver._shadow_stale_homes(self, job)") == 3
    monkeypatch.setenv("FLLIPER_FORMHP_SHADOW", "0")           # off: nothing leaves the book
    st.shadow.add(4, PEER, 21, 8)
    D._shadow_stale_homes(d, _drv_job(moves=[(4, 8, CPU, 0, PEER, 21)]))
    assert st.shadow.homes_of(4, PEER) == {20: 7, 21: 8}


# ------------------------------------------------------------------------------------------------- the window line
def test_the_window_line_counts_fills_moves_and_named_refusals_with_deltas(caplog, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SHADOW", "1")
    lines = lambda: [r.getMessage() for r in caplog.records if "FORMHP-SWAP-SHADOW window" in r.getMessage()]  # noqa: E731
    ex = types.SimpleNamespace()
    st = sh.book_of(ex)
    st.fills_done, st.fill_moves = 2, 5
    caplog.set_level(logging.INFO, logger=sh.logger.name)
    sh.window_line(ex, 60.0, {"shadow_refused_busy": 3, "shadow_refused_k_full": 1, "no_spare": 7})
    assert len(lines()) == 1
    assert "fills=2(+2) fill_moves=5 refused=busy:3,k_full:1" in lines()[0]
    assert "no_spare" not in lines()[0]                        # only the shadow_refused_* entries speak
    st.fills_done, st.fill_moves = 3, 9
    sh.window_line(ex, 120.0, {})
    assert len(lines()) == 2
    assert "fills=3(+1) fill_moves=9" in lines()[1]            # delta against the previous line; fill_moves stays cumulative
    assert "refused=" not in lines()[1]                        # an empty skips dict adds nothing
    monkeypatch.setenv("FLLIPER_FORMHP_SHADOW", "0")
    sh.window_line(ex, 180.0, {"shadow_refused_busy": 9})
    assert len(lines()) == 2                                   # off: no further line
    fresh = sh.ShadowState()                                   # the five-field prev the deltas ride on
    assert fresh.prev == (0, 0, 0, 0, 0, 0, 0) and len(fresh.prev) == 7


# ------------------------------------------------------------------------------------------------- the source pins
def test_the_three_s5a_call_sites_stand_in_the_cascade_source():
    with open(sc.__file__, encoding="utf-8") as fh:
        src = fh.read()
    assert src.count("_shadow.window_line(self.executor, dt, self.skips)") == 1        # the skips book rides on the summary line
    assert src.count("CascadeSwapDriver._shadow_stale_homes(self, job)") == 3          # committed homes drop their stale shadows
    assert src.count("CascadeSwapDriver._fill_step(self, job)") == 1                   # the fill ends at the LAND ack
