# SPDX-License-Identifier: Apache-2.0
"""formhp-shadow-flip-1111 (swap T1.4): the FLIP job FROM the shadow book. Every moved expert already
has a READY copy on its destination home (the fill job of S5a landed it, T1.3 kept it valid over jobs), so ``D.shadow_flip``
needs NO PREPARE, NO staging half and NO LAND: :meth:`_launch` opens the job straight in STAGING_UP and ONE COMMIT record (:meth:`_commit_flip`)
flips the cells onto the shadows -- one record, one RUN pause per job (the gate_run_hold lever). The job id stays plain (this job publishes;
the FILL bit marks the surviving copies). Refusals name themselves in ``skips["shadow_flip_refused_<grund>"]``. Safety at launch: ANY other
job's landing overwrites its named homes, so their shadows leave the host ``ShadowBook`` at the launch itself (``shadow_dropped_at_launch``),
not at some later COMMIT. CPU only (stub drivers + a tiny TierTables, like the S5a file).

Pinned: every named refusal counts and changes no state (cascade_disabled, busy by job and by state, empty, not_ready for a RAW / missing
shadow, dest_not_peer for the CPU tier, src_not_home / dest_not_spare through a raising ``_check_flip``, build_refused); the switch off answers
False WITHOUT a counter; the launched job: PLAIN id (``is_fill_job`` False), shadow_flip / ring / flip True, land_sent True, trigger
"shadow-flip", flip_dst over the moves, empty staging lists, ring_cells the cells of the moves, next_job +1; the real :meth:`_launch` early
return sets STAGING_UP + the staging event WITHOUT ``_build_items`` / ``_assign_k``; the commit sends EXACTLY ONE KIND_COMMIT record (no
PREPARE, no LAND) with the shadow cells and flips the mirror rows (old peer home spare again); after the commit ``_shadow_stale_homes`` drops
the moved expert's shadow (another home of it stays); ``_commit_flip_after`` counts flips_done / flip_moves / shadow_flip_jobs and leaves
jobs_done alone; ``_drop_launch_shadows`` clears a plain job's target homes at once and spares the fill and the shadow flip; the FORMHP-SWAP-SHADOW
line carries flips=n(+d) flip_moves=m behind the refused list and ``ShadowState.prev`` holds seven fields; the source pins stand once each.
"""

from __future__ import annotations

import logging
import os
import threading
import types

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402

from flliper.srt.layers.moe import formhp_shadow as sh  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.srt.layers.moe.formhp_swaps import TierTables  # noqa: E402

D = sc.CascadeSwapDriver
HOST, PEER, CPU = sc.TIER_HOST, sc.TIER_PEER1, sc.TIER_CPU


def _drv(**kw):
    """Minimal plan-thread driver (same shape as the S5a file; ``settings.background`` True keeps the inline advance out)."""
    d = object.__new__(D)
    d.disabled = None
    d.executor = types.SimpleNamespace()
    d.ticks = 0
    d.next_job = 7
    d.skips = {}
    d.job = None
    d.state = D.IDLE
    d.mailbox = None
    d.settings = types.SimpleNamespace(background=True)
    d._done = threading.Event()
    d.holder = None
    for k, v in kw.items():
        setattr(d, k, v)
    return d


def _mv(l=0, e=2, d_a=3):
    """One move of the tiny world: expert ``e`` of layer ``l`` from its PEER home (slot 0) to the spare home ``d_a``."""
    return (l, e, PEER, 0, PEER, d_a)


def _seed(ex, l=0, e=2, d_a=3, ready=True):
    st = sh.book_of(ex)
    st.shadow.add(l, PEER, d_a, e)
    if ready:
        st.shadow.mark_ready(l, PEER, d_a)
    return st


# --------------------------------------------------------------------------------- the named refusals
def test_every_named_refusal_counts_and_changes_no_state(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SHADOW", "1")

    d = _drv(disabled="swap stood down")                                   # cascade_disabled
    assert d.shadow_flip([_mv()]) is False
    assert d.skips == {"shadow_flip_refused_cascade_disabled": 1} and d.job is None and d.state == D.IDLE

    d = _drv(job=object())                                                 # busy: a job is in flight
    assert d.shadow_flip([_mv()]) is False
    assert d.skips == {"shadow_flip_refused_busy": 1} and d.job is not None

    d = _drv(state=D.STAGING_DOWN)                                         # busy: mid-transition
    assert d.shadow_flip([_mv()]) is False
    assert d.skips == {"shadow_flip_refused_busy": 1} and d.state == D.STAGING_DOWN

    d = _drv()                                                             # empty
    assert d.shadow_flip([]) is False
    assert d.skips == {"shadow_flip_refused_empty": 1}

    d = _drv()                                                             # dest_not_peer: a CPU destination
    assert d.shadow_flip([(0, 2, PEER, 0, CPU, 5)]) is False
    assert d.skips == {"shadow_flip_refused_dest_not_peer": 1}

    d = _drv()                                                             # not_ready: NO shadow at all
    assert d.shadow_flip([_mv()]) is False
    assert d.skips == {"shadow_flip_refused_not_ready": 1}

    d = _drv()                                                             # not_ready: the shadow is still RAW (lookup only counts READY)
    _seed(d.executor, ready=False)
    assert d.shadow_flip([_mv()]) is False
    assert d.skips == {"shadow_flip_refused_not_ready": 1} and sh.book_of(d.executor).shadow.lookup(0, PEER, 2) is None

    def raise_home(moves):
        raise ValueError("expert 2 sits in 0, its move starts at 1")

    def raise_spare(moves):
        raise ValueError("home 3 is taken")

    d = _drv()                                                             # src_not_home: _check_flip names the source
    _seed(d.executor)
    d._check_flip = raise_home
    assert d.shadow_flip([_mv()]) is False
    assert d.skips == {"shadow_flip_refused_src_not_home": 1}

    d = _drv()                                                             # dest_not_spare: every other _check_flip refusal
    _seed(d.executor)
    d._check_flip = raise_spare
    assert d.shadow_flip([_mv()]) is False
    assert d.skips == {"shadow_flip_refused_dest_not_spare": 1}

    d = _drv()                                                             # build_refused: the launch refuses

    def boom(job):
        raise sc.BuildRefusedError("no lanes")

    _seed(d.executor)
    d._check_flip = lambda moves: None
    d._launch = boom
    assert d.shadow_flip([_mv()]) is False
    assert d.skips == {"shadow_flip_refused_build_refused": 1} and d.job is None


def test_the_off_switch_answers_false_without_a_counter(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SHADOW", "0")
    d = _drv()
    assert d.shadow_flip([_mv()]) is False
    assert d.skips == {} and d.job is None and d.state == D.IDLE


# --------------------------------------------------------------------------------- the launched job + the launch bypass
def test_a_successful_flip_launches_one_plain_job_beyond_the_staging_machine(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SHADOW", "1")
    d = _drv()
    _seed(d.executor)
    seen = []
    d._launch = lambda job: seen.append(job)
    d._check_flip = lambda moves: None
    assert d.shadow_flip([_mv()]) is True
    assert len(seen) == 1 and d.skips == {}
    job = seen[0]
    assert job.shadow_flip is True and job.ring is True and job.flip is True
    assert job.land_sent is True                                   # nothing to land: the COMMIT entry flips at once (mutant M2)
    assert job.trigger == "shadow-flip" and job.moves == [_mv()]
    assert job.flip_dst == {(0, 2): (PEER, 3)} and job.flip_cpu == [] and job.zero_copy == ()
    assert tuple(job.ring_cells.shape) == (1, 5)
    assert job.id == 7 and not sh.is_fill_job(job.id)              # PLAIN id: this job publishes (mutant M5)
    assert d.next_job == 8


def test_the_launch_of_a_shadow_flip_bypasses_the_staging_machine(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SHADOW", "1")
    calls = []
    monkeypatch.setattr(D, "_build_items", lambda drv, job: calls.append("items"))
    monkeypatch.setattr(sc, "_assign_k", lambda job: calls.append("assign"))
    d = _drv()
    _seed(d.executor)
    d._check_flip = lambda moves: None
    assert d.shadow_flip([_mv()]) is True                          # the REAL _launch runs (mutant M4 without it)
    assert calls == []                                             # no items, no k assignment
    assert d.state == D.STAGING_UP and d._done.is_set()            # straight at the commit entry, staging done by construction
    assert d.job is not None and d.job.shadow_flip is True


# --------------------------------------------------------------------------------- the commit: exactly ONE COMMIT record
def _commit_drv():
    """Driver over a REAL TierTables (1 layer, 4 experts: two on the host, two on PEER1) with the record path stubbed to a counter."""
    CAP = {HOST: 2, PEER: 2, sc.TIER_PEER2: 0, CPU: 0}                    # GPU_TIERS + CPU all carry a share; the experts deal HOST 0,1 / PEER 2,3
    tabs = TierTables.initial(1, 4, CAP, order=np.array([[0, 1, 2, 3]]))
    ex = types.SimpleNamespace(tables=tabs)
    sends = []

    def send(cells, fp, kind=None, job=None):
        sends.append((kind, np.asarray(cells, np.int64).reshape(-1, 5).tolist()))

    d = _drv(executor=ex)
    d.control = types.SimpleNamespace(acked=lambda: True, acked_nowait=lambda: True, send=send,
                                      preflight=lambda n: None, verify=lambda block=False: None, take_nacks=lambda j: [])
    d.live_map = types.SimpleNamespace(tier_of=np.zeros((1, 4), np.uint8), slot_of=np.zeros((1, 4), np.int16), cpu_row=np.zeros((1, 4), np.int32))
    d.store = types.SimpleNamespace(cpu={})
    d._commit_pending = []
    d._events_ok = lambda: False
    d.flip_totals = {"jobs": 0, "ring_jobs": 0, "ring_moves": 0, "moves": 0, "zero_copy": 0, "flip_ms_max": 0.0}
    d._flip_cpu_scales = lambda job: []
    d._note_record = lambda: None
    d._lookups = lambda: (0, 0)
    return d, sends


def test_the_flip_commit_sends_exactly_one_commit_record_and_moves_the_mirror(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SHADOW", "1")
    monkeypatch.setattr(sc, "tier_map_digest", lambda m, prefer_host=False: b"\0" * 8)
    monkeypatch.setattr(sc, "apply_cells", lambda *a, **k: None)
    monkeypatch.setattr(D, "_nack_drop", lambda drv, job, where: False)
    monkeypatch.setattr(D, "_stale_drop", lambda drv, job: False)
    monkeypatch.setattr(D, "_note_commit_reads", lambda drv, job: None)
    monkeypatch.setattr(sc, "_ring_back_on", lambda: False)
    monkeypatch.setattr(D, "_pingpong_note", lambda drv, job, kind: None)
    done = []
    monkeypatch.setattr(D, "_commit_finish", lambda drv, job: done.append(job))
    d, sends = _commit_drv()
    _seed(d.executor)
    d._check_flip = lambda moves: None
    assert d.shadow_flip([_mv()]) is True                          # the real launch path ran (STAGING_UP)
    d._commit_flip()
    assert [k for k, _c in sends] == [sc.KIND_COMMIT]              # EXACTLY one COMMIT: no PREPARE, no LAND
    assert sends[0][1] == [[0, 2, PEER, 3, -1]]                    # the shadow home of expert 2, named as the row
    tt = d.executor.tables
    assert int(np.asarray(tt.tier_of)[0, 2]) == PEER and int(np.asarray(tt.slot_of)[0, 2]) == 3     # flipped onto the shadow home
    row_t, row_s = np.asarray(tt.tier_of)[0], np.asarray(tt.slot_of)[0]
    assert int(((row_t == PEER) & (row_s == 0)).sum()) == 0        # the old peer home is a spare again: no PEER expert references slot 0
    assert done == [d.job] and sh.book_of(d.executor).flips_done == 1 and d.job in done[:1]   # the job finishes; the flip counts on the shadow state


def test_after_the_commit_the_moved_shadow_is_gone_and_another_home_stays(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SHADOW", "1")
    d = _drv()
    st = _seed(d.executor)                                         # READY shadow of (0, 2) on home 3
    st.shadow.add(1, PEER, 6, 2)                                   # the same expert's shadow at another layer's home
    st.shadow.mark_ready(1, PEER, 6)
    job = types.SimpleNamespace(id=7, moves=[_mv()], shadow_flip=True)
    assert st.shadow.lookup(0, PEER, 2) == 3
    D._shadow_stale_homes(d, job)         # what _commit_finish calls after this COMMIT
    assert st.shadow.lookup(0, PEER, 2) is None                    # the filled home carries the expert itself now
    assert st.shadow.lookup(1, PEER, 2) == 6                       # the other home keeps its valid shadow


def test_commit_flip_after_counts_the_flip_on_the_shadow_state_not_on_jobs_done(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SHADOW", "1")
    monkeypatch.setattr(sc, "_ring_back_on", lambda: False)
    monkeypatch.setattr(D, "_pingpong_note", lambda drv, job, kind: None)
    finished = []
    monkeypatch.setattr(D, "_commit_finish", lambda drv, job: finished.append(job))
    d = _drv()
    st = _seed(d.executor)
    d.jobs_done = 4
    d.flip_totals = {"jobs": 0, "ring_jobs": 0, "ring_moves": 0, "moves": 0, "zero_copy": 0, "flip_ms_max": 0.0}
    job = types.SimpleNamespace(id=7, moves=[_mv(), (0, 3, PEER, 1, PEER, 4)], ring=True, flip=True, shadow_flip=True, room=None,
                                programs=[], planned={}, link=0, deferred=0, xfer_bytes=0, commit_records=0, commit_ms_sum=0.0,
                                commit_ms_max=0.0, commit_parts=None, stage_down_ms=0.0, stage_up_ms=0.0, t_plan=0.0, zero_copy=(),
                                step=lambda *a, **k: None)
    D._commit_flip_after(d, job, 0.0, 0.0)
    assert st.flips_done == 1 and st.flip_moves == 2               # the flips counters (mutant M6)
    assert d.skips == {"shadow_flip_jobs": 1} and d.jobs_done == 4  # jobs_done still counts swaps only
    assert finished == [job]                                        # the job ends like every flip commit
    monkeypatch.setattr(D, "_commit_finish", lambda drv, job: None)


# --------------------------------------------------------------------------------- the safety drop at the launch
def _plain_job(**kw):
    j = types.SimpleNamespace(id=3, shadow_flip=False, fill_only=False, flip_dst={(0, 2): (PEER, 3)}, moves=[(0, 2, HOST, 0, PEER, 3)])
    for k, v in kw.items():
        setattr(j, k, v)
    return j


def test_a_plain_launch_drops_the_target_shadows_at_once_and_spares_fill_and_flip(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SHADOW", "1")
    d = _drv()
    st = _seed(d.executor)
    D._drop_launch_shadows(d, _plain_job())
    assert st.shadow.homes_of(0, PEER) == {}                       # the home a REAL job lands into loses its shadow NOW
    assert d.skips == {"shadow_dropped_at_launch": 1}
    D._drop_launch_shadows(d, _plain_job(id=3 | sh.FILL_JOB_BIT))   # the fill job books its own homes -- spared
    st.shadow.add(0, PEER, 3, 2)
    st.shadow.mark_ready(0, PEER, 3)
    D._drop_launch_shadows(d, _plain_job(id=3 | sh.FILL_JOB_BIT))
    assert st.shadow.homes_of(0, PEER) == {3: 2}                   # even when its id carries the FILL bit: nothing cleared
    D._drop_launch_shadows(d, _plain_job(shadow_flip=True))
    assert st.shadow.homes_of(0, PEER) == {3: 2}                   # the shadow flip keeps its own target shadows
    assert d.skips == {"shadow_dropped_at_launch": 1}              # only the plain launch counted


# --------------------------------------------------------------------------------- the window line + the source pins
def test_the_window_line_carries_the_flip_counters_and_seven_field_prev(caplog, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SHADOW", "1")
    ex = types.SimpleNamespace()
    st = sh.book_of(ex)
    st.flips_done, st.flip_moves = 2, 5
    caplog.set_level(logging.INFO, logger=sh.logger.name)
    sh.window_line(ex, 60.0, {"shadow_refused_busy": 1})
    ln = [r.getMessage() for r in caplog.records if "FORMHP-SWAP-SHADOW window" in r.getMessage()][0]
    assert "fills=0(+0) fill_moves=0 refused=busy:1 flips=2(+2) flip_moves=5" in ln     # the flip tail rides behind the refused list
    assert len(sh.ShadowState().prev) == 7 and sh.ShadowState().prev == (0, 0, 0, 0, 0, 0, 0)


def test_the_t14_call_sites_stand_in_the_cascade_source():
    src = open(sc.__file__, encoding="utf-8").read()
    assert src.count('job.trigger = "shadow-flip"') == 1
    assert src.count("CascadeSwapDriver._drop_launch_shadows(self, job)") == 1          # the launch-side safety drop
    assert src.count('if getattr(job, "shadow_flip", False):') == 1                     # the commit-entry counters (shadow flips only)
    assert src.count('if getattr(job, "shadow_flip", False) or getattr(job, "bufswap", False):') == 1   # the launch bypass (formhp-buffer-swap-1119 S5b: the executor's switch too)
    assert src.count("CascadeSwapDriver._shadow_stale_homes(self, job)") == 3            # after every COMMIT: the filled home keeps the expert (_commit_finish, _batch_books, and a switch whose counts failed behind its record)
    assert src.count("job.shadow_flip = True") == 1


def test_bufswap_flip_opens_at_the_commit_entry_with_a_5090_destination_and_counts_nothing_on_the_shadow_book(monkeypatch):
    """formhp-buffer-swap-1119 S5b: the executor's switch -- a 5090 destination is allowed (the host wrote the row), no host ShadowBook readiness is asked,
    the job opens in STAGING_UP with its event set and carries ONE record's cells; busy / a failed flip check refuse by name."""
    import flliper.srt.formhp_v100_room as vr
    d = _drv()
    d._check_flip = lambda mv: None
    monkeypatch.setattr(vr, "cells_of", lambda mv: [(m[0], m[1], m[4], m[5], -1) for m in mv])
    monkeypatch.setattr(sc._rev, "begin_job", lambda drv, job: None)
    assert d.bufswap_flip([(0, 2, PEER, 0, sc.TIER_HOST, 9), (0, 5, sc.TIER_HOST, 9, PEER, 4)]) is True
    j = d.job
    assert j.bufswap and not getattr(j, "shadow_flip", False) and j.land_sent and j.flip and d.state == D.STAGING_UP and d._done.is_set()
    assert j.ring_cells == [(0, 2, sc.TIER_HOST, 9, -1), (0, 5, PEER, 4, -1)] and d.skips["bufswap_flips"] == 1
    assert d.bufswap_flip([(0, 3, PEER, 1, PEER, 6)]) is False and d.skips["bufswap_flip_busy"] == 1
    d2 = _drv()
    d2._check_flip = lambda mv: (_ for _ in ()).throw(sc.FormhpControlError("flip job: layer 0 expert 3 is at (1, 1), its move starts at (1, 0)"))
    assert d2.bufswap_flip([(0, 3, PEER, 0, PEER, 6)]) is False and d2.skips["bufswap_flip_refused"] == 1 and d2.job is None
