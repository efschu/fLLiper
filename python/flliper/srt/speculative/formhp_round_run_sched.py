# SPDX-License-Identifier: Apache-2.0
"""FORMHP-CXXRUN S3 (cxx-dauerschleife-1105): the RUN mode of ``Scheduler.event_loop_overlap`` -- while the C++ round engine runs a
steady decode batch round after round, the scheduler thread does NOT plan rounds; it only takes requests (events), consumes the result
ring (lagged) and keeps its side jobs. Plan.

Two hook points in ``event_loop_overlap`` (nothing per round when no RUN is possible: one dict read + one decode test):
  * :func:`try_start` right before ``run_batch(batch)`` of a decode batch: the worker offers a RUN (``cxxrun_offer(batch)`` -> a
    :class:`formhp_round_run.RunDriver` with an installed program, the first round, the grant -- its KV reservation for the granted
    rounds is the worker's part) or names why not; True = the engine took the batch (no result is queued for it: its rounds come
    through the ring). The previous round's result is still popped by the loop as usual (overlap kept: the run's first round is
    ordered behind it on the device through the engine's order event).
  * :func:`loop_step` right after ``process_input_requests``: while a RUN owns the batch -> new requests in the waiting queue become
    the ``new_request`` event, the ring is consumed (each round -> ``worker.cxxrun_result`` -> ``process_batch_result``: output ids,
    finish state, stop strings, streaming -- the scheduler's own code), a request finished by Python (stop string, abort, max tokens)
    becomes the ``finish`` event; True = skip the rest of the iteration (no ``get_next_batch_to_run``, no ``run_batch``). When the
    run ended: ``worker.cxxrun_end(batch, end)`` (the batch's host / device lengths from the ring, the reservation's unused rounds
    back), ``last_batch = None`` (no result is queued) -> False, today's loop takes over in the same iteration.

Named fallback (``FORMHP-CXXRUN OFF by=..`` once per reason, counted): stage off, not a decode batch, grammar, logprob, a worker
without ``cxxrun_offer`` (``worker_no_offer``), the worker's own reason (formhp_df_run.REFUSALS: ``key_unarmed``, ``no_chain``,
``chain_dtype``, ``length``, ``track_boundary``, ``swap_busy``, ...), the driver's (``first_round``, ``disabled``, ...).

S2b (3): the offer and the start run inside the scheduler's forward stream context behind the schedule stream (like run_batch); the
start holds round F-1's ring slot until the RUN's first round is consumed (``hold_prev=1``: that result is popped after the start);
the RUN end relays the last round's next draft input through the scheduler's own ``_relay_forward_payload`` and sets it as the batch's
spec_info (today's next round resolves from it). A grant end with nothing changed starts the next RUN in the same iteration (no Python
round between, the worker's offer checks the same invariants again).

Instruments: the RunDriver's lines (ON / run / FEATURE-EFFECT ``cxxloop-run`` / DSTEP on RUN rounds); here one
``FORMHP-CXXRUN sched starts=.. ends=.. rounds=.. fallbacks=..`` line every ``FLLIPER_FORMHP_CXXRUN_EVERY`` ends.
"""

from __future__ import annotations

import collections
import contextlib
import ctypes
import logging
import math
import os
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
from time import perf_counter as _perf_counter   # formhp-seatbundle-1108: the held_work instrument's own clock (never the loop's ``time``)

from flliper.srt import formhp_dstep as _dstep
from flliper.srt import formhp_runwake as _runwake   # formhp-runwake-1109: the RUN's scheduler thread is woken by events, not by a tick
from flliper.srt import formhp_statuspage as _sps   # tuisignal-1109 S2: put_seats (seat block at a composition event)
from flliper.srt.speculative import formhp_pyshare as _pys   # formhp-pyshare-1109: stdlib-only counters
from flliper.srt.speculative import formhp_round_loop as rl
from flliper.srt.speculative import formhp_round_run as rr

logger = logging.getLogger(__name__)

MARK = rr.MARK
_SAID: Dict[str, bool] = {}
_NO_QSIG = object()   # SchedRun.start_qsig: not recorded (a state built without try_start)


class SchedRun:
    def __init__(self, worker: Any):
        self.worker = worker
        self.driver: Optional[Any] = None
        self.batch: Optional[Any] = None
        self.starts = 0
        self.ends = 0
        self.rounds = 0
        self.fallbacks: Dict[str, int] = {}
        self.warm_fallbacks: Dict[str, int] = {}   # §62: Python rounds of the CXXWARM phases themselves (not defects)
        self.last_end: Optional[Any] = None
        self.boundaries = 0
        # §28b: the waiting / running state when a RUN last ended for "new_request" (None = none pending): while it stands, a waiting
        # request the scheduler could not admit does not end the next RUN again (it is asked again at a change or every NEWREQ_REEVAL_S)
        self.nr_sig: Optional[tuple] = None
        # formhp-startrefused-1110 (7xc4e: starts=10144 rounds_per_run=1.6 newreq_held=0, seat_events start=10051 of 10144, Prefill batches 1789 for ~10.9k RUN switches): the
        # restart after a pass that admitted NOBODY (same waiting queue, same running rows as when the RUN ended for "new_request") is no seat event -- the refused
        # situation is asked again by a leave / an arrival / a landing, never by the restart itself. ``switch_clean`` (no forward between) did not see it.
        self.end_state: Any = None      # (queue sig, rids of the ended composition) when the last RUN ended for "new_request"
        self.start_refused = 0          # RUN starts that held the start event because the pass changed nothing
        self.start_asked = 0            # RUN starts that made the start event (the pass changed the queue / the rows, or the switch is off)
        # formhp-admitready-1110 FORMHP-PRELOAD: a head's prefix load is in flight -- the arrival's seat ask waits for its ack (polled per consumed round)
        self.preload_wait = False
        self.preload_holds = 0          # arrivals whose seat ask the preload held
        self.nr_t = 0.0
        self.nr_ends = 0
        self.nr_skipped = 0
        # §33: the seat answer of the last consumed round (``_seat_free``), and the rounds a free seat asked for the pass
        self.seat_round = -1
        self.seat_free: Optional[bool] = None
        # §48 (review s33 M4): rounds whose free seat ASKED for the pass (counted at the ask), and seat reads that were unknown (read as free)
        self.seat_free_rounds = 0
        self.seat_unknown = 0
        # §48 (review §42 note 6): consumed rounds of a burst beyond DQH_MAX_ROUNDS_PER_STEP that DQH did not judge; §48 (review s36 M1):
        # idle waits skipped because a pause was pending
        self.dqh_unjudged = 0
        self.dqh_errors = 0      # review s42 M3: held-pass exceptions (the RUN ended as §33 -- named, counted)
        self.dqh_wall_ends = 0   # review s42 M1: held streaks ended by the wall-clock bound (the pass's round_tick runs)
        self.dqh_hold_t0: Optional[float] = None
        self.idle_pause_skips = 0
        self.idle_pause_waits = 0  # §48b: idle waits on the pause's ``at`` word (every round before a requested pause consumed)
        self.idle_pause_inflight = 0  # §48c: idle waits on the next seq word while a round waits at its pause but rounds before it are in flight
        # §36: scheduler iterations inside RUNs, the GIL-free idle waits for the next round's publish and their time, and whether this
        # iteration consumed a round / served a boundary (the round side's hand-over is due then, never per idle iteration)
        self.iters = 0
        self.idle_waits = 0
        self.idle_wait_ns = 0
        self.side_due = False
        # formhp-runwake-1109: ``park`` = the iteration ended in a state the loop may sleep after (the side hand-over done): the scheduler loop calls
        # :func:`park` right after it. ``idle_iters`` = iterations that consumed nothing, served no boundary and took no request (a spurious wake / the
        # RUN's first iteration); ``idle_nowake`` = parks that could not sleep (a driver without the engine's wake fd, no eventfd) -- counted, named once
        self.park = False
        self.idle_iters = 0
        self.idle_nowake = 0
        # §42: the last consumed round DQH judged inside the RUN, its answer, and the counts (held rounds, evaluations that ended the RUN)
        self.dqh_round = -1
        self.dqh_last: Any = "wait"
        self.dqh_held = 0
        self.dqh_evals = 0
        # §37 RUNGAP: the last RUN end's stamps (why, end arrival, drained, end done, end processed, forward_ct) until the next RUN starts
        self.gap: Optional[Dict[str, Any]] = None
        self.gaps = RunGap()
        # §69 (230eb/230ec RUNGAP: 78-87 % of all RUN ends were "new_request", 61 of 64 in a window with running = 6 = every seat taken and a
        # queue of 7 -- the pass admitted nobody, ~28 ms of card idle each): with every seat taken a pass can admit nothing, so a waiting-set
        # change or the 0.5 s re-ask no longer ends the RUN; the pass's own per-iteration work (prefetch progress, HiCache service, deferred
        # prefetches) runs as a held round INSIDE the RUN, and one slow safety end per FULL_REEVAL_S keeps the room levers' cadence.
        self.full_round = -1            # the consumed-round count the held round last ran at (-1 = not yet in this RUN)
        self.full_last: Any = None      # its answer (True held / None not applicable -> the §28b rule)
        self.full_held = 0              # rounds that ran the held work inside a RUN instead of ending it
        self.full_t0: Optional[float] = None   # when the full-seat hold began (the safety end counts from here; reset at every RUN end)
        self.full_errors = 0
        self.full_look = 0.0           # §72: when the safety interval was last looked at (re-armed while the room gate's state key is unchanged)
        self.full_key: Any = None      # §72: the room gate's state key when the hold began (None = unreadable: the interval ends the RUN as §69)
        self.full_skipped = 0          # §72: safety ends skipped because nothing a pass could price had changed
        self.ask_src: Optional[str] = None     # who asked for the new_request end in flight (named when the end arrives)
        self.nr_src: Dict[str, int] = {}       # ends for new_request by source: seat (free seat: DQH / no DQH), full_reeval, sig, reeval
        self.nr_avoided: Dict[str, int] = {}   # ends the §28b rule WOULD have made while every seat was taken, by its reason (sig / reeval)
        # §82 REFUSAL MEMO (230ef: DQH evaluated 1533 passes in 378 s, held 1 -- ~1350 admitted nobody and each ended a RUN, ~36 ms of card idle): a free seat whose
        # last pass admitted nobody (the RUN restarted with no forward between) does not end the RUN again for the SAME situation -- the waiting signature (count,
        # head, tail, running count) and the room gate's state key (§72) unchanged -- until one of them changes (a fresh pass at once) or the measured cap runs out
        self.end_seat = False                  # the last RUN end was this ask's own ("seat": a free seat's evaluation)
        self.memo: Optional[Dict[str, Any]] = None
        self.memo_skips = 0                    # consumed rounds the memo held (each would have asked for the pass)
        self.memo_round = -1                   # the consumed-round count a skip was last counted at (the loop spins several iterations per round)
        self.memo_changed = 0                  # memos ended by a change of the key (a fresh pass at once)
        self.memo_expired = 0                  # memos ended by the cap
        self.memo_starve_max = 0.0             # the longest an unchanged refused situation waited without a fresh pass (s)
        self.memo_gaps: List[float] = []       # measured: how long a memo stood before its key changed (s), newest 32
        # S-E1 B2/B3/B4 (Zielbild entkopplung-zielbild-1107.md): leave / join without a RUN end. ``comps`` = [(first round, batch)] of the RUN's
        # compositions (the consumer maps every round to its composition's batch), ``dead`` = finished rows of the LATEST composition, ``rel`` = the
        # release list (KV release of a finished request waits until the card completed its row's last round), ``plan`` = the asked switch
        self.leave_on = False
        self._t_last_consume: Optional[float] = None   # ZP-20: the consumer's pause instrument (reset at every RUN start)
        self.comps: List[Tuple[int, Any]] = []
        # formhp-mergeassert-1108: the adopt flag of every composition _take_switch registered, aligned with comps[1:] (comps[0] is the RUN's own
        # start batch, never adopted) -- an unseen successor's revert restores the flag of the composition that is current again
        self.adopt_hist: List[bool] = []
        self.dead: Dict[int, int] = {}
        self.rel: Any = None
        self.plan: Any = None
        self.n_comps_seen = 0
        self.adopt = False                     # v100-1224: read by _end_unseen_switch; before, only a switch that was taken or a RUN's end set it (the first RUN of a process had none)
        self.leaves = 0
        self.joins = 0
        self.leave_refused: Dict[str, int] = {}
        self.gl5_holds = 0
        # formhp-seatbundle-1108 Fix 1 (FLLIPER_FORMHP_CXXRUN_SEAT_EVENTS): the seat is read on the RUN's COMPOSITION (``st.batch``) at events only --
        # ``seat_ev`` = the pending event (start / leave / arrival; None = none), ``ev_seat`` = the seat answer of the last event (None = not read in this RUN)
        self.seat_ev: Optional[str] = None
        self.ev_seat: Optional[bool] = None
        self.seat_events: Dict[str, int] = {}  # events that read the seat, by kind
        self.seat_asks = 0                     # seat asks they made (each the existing new_request end)
        # review A-1/A-2 (review-seatbundle-outofrun-1108.md): the switches read ONCE per RUN (try_start; None = not read yet), the waiting queue's signature at the
        # RUN start (A-2: a queue that changed without recv is a seat event; _NO_QSIG = not recorded), the landing bell's arm of this RUN and its counters
        self.ev_mode: Optional[bool] = None
        self.land_mode: Optional[bool] = None
        self.start_qsig: Any = _NO_QSIG
        self.land_arm: Optional[Dict[str, Any]] = None
        self.land_arms = 0                     # RUNs armed for a landing (a free seat, a queue, the last pass refused it)
        self.land_asks: Dict[str, int] = {}    # the RUN ends a landing / an ack asked, by kind
        self.land_wait_max = 0                 # the most rounds an armed (refused) situation waited inside one RUN
        self.land_window = 0                   # A-5: asks of a landing in the window between the pass's harvest and the arm
        self.land_idle = 0                     # A-5: land asks after which the pass admitted nobody (the next RUN started switch_clean); target ~0
        self.land_last = False                 # the last RUN end was a land ask (judged at the next start)
        self.land_seats_window = 0             # formhp-zulassung-1109 N4: seats asks of the window (a map that ended between the seat read and the arm); apart from ``land_window``
        self.land_seats_arms = 0               # formhp-zulassung-1109 F2: RUNs armed for the end of a seat MAP job (seats read as full while a map was in flight); not in ``arms``
        # formhp-zulassung-1109 F1/F3: RUN ends that took dead rows out of the running batch (the seats are free for the pass that follows), of them with a waiting queue, of
        # those the next start saw a FORWARD between (the pass admitted: prefill-first); end_dead_pend = the last end was such a one, judged at the next start
        self.end_dead = 0
        self.end_dead_q = 0
        self.end_dead_fwd = 0
        self.end_dead_pend = False
        # held_work = the scheduler-thread time of the per-round admission work inside RUNs (§69 full round, §42 DQH held pass, §82 memo compare)
        self.held_work_ns = 0
        self.held_work_n = 0

    def active(self) -> bool:
        return self.batch is not None

    def fallback(self, by: str, warm: bool = False) -> bool:
        if warm:
            # §62: a round of the boot's own CXXWARM phases is the recording / capturing round of its key (a Python round BY DESIGN, before READY, counted
            # apart) -- no DEFECT of the service (230ea: 126 "selacc_capture" + 71 "key_unarmed" of the warm phases read as defects)
            self.warm_fallbacks[by] = self.warm_fallbacks.get(by, 0) + 1
            return False
        self.fallbacks[by] = self.fallbacks.get(by, 0) + 1
        n = sum(self.fallbacks.values())
        if not _SAID.get(by):
            _SAID[by] = True
            logger.info("%s OFF by=%s (scheduler: today's path for this batch)", MARK, by)
        # formhp-cxxnopy-1105: a decode round outside the RUN is a DEFECT, never silent (first of every reason, then every 64th)
        if self.fallbacks[by] == 1 or n % 64 == 0:
            try:   # §56: the detail(s) behind the reason, most frequent first, each with its count (formhp_df_run.NO_DETAILS) -- never only the first
                from flliper.srt.speculative import formhp_df_run as _dfr

                _det = _dfr.no_detail_text(by)
            except Exception:  # noqa: BLE001 -- an instrument
                _det = "-"
            logger.error("%s DEFECT not_in_run reason=%s n=%d total=%d by=%s detail=[%s] (a decode round outside the RUN; no fallback)",
                         MARK, by, self.fallbacks[by], n, ",".join(f"{k}:{v}" for k, v in sorted(self.fallbacks.items())), _det)
        return False

    def batch_for(self, round_no: int) -> Any:
        """The batch of the composition that issued round ``round_no`` (S-E1: a switch changes it inside the RUN)."""
        b = self.batch
        for first, bt in self.comps:
            if round_no >= first:
                b = bt
        drv = self.driver
        if self.plan is not None and drv is not None and len(drv.comps) > self.n_comps_seen and round_no >= int(drv.comps[-1][0]):
            return self.plan.batch     # the driver has seen the switch; ``_leave_step`` registers it right after this poll
        return b

    def _consume(self, sched: Any, out: Any) -> None:
        if self.__dict__.get("_void"):
            _decodeown("round_dropped_after_void")      # rounds still in flight after a round_batch_mismatch: their requests are aborted, nothing is delivered
            return
        t_c0 = time.perf_counter()
        gap = None if self._t_last_consume is None else (t_c0 - self._t_last_consume) * 1e3
        batch = self.batch_for(int(out.round)) if self.comps else self.batch
        n_out, n_b = int(getattr(out, "rows", 0) or 0), len(getattr(batch, "reqs", ()))
        if self.driver is not None and n_out and n_b and n_out != n_b and getattr(out, "gen", 0):
            # 230v7j: the round's outputs (the slot's composition: n_out rows) do not fit the batch the scheduler maps the round to: processing them would attribute tokens to the wrong
            # requests. Named, the round is DISCARDED (its tokens are not delivered), the RUN ends -- no crash, no wrong token.
            # review A2: discarding alone is not enough -- the card has computed the round (KV, seq_len, bonus, the draft state), the requests would miss its tokens while their state contains it
            # (a hole in the text). The requests of the batch are ABORTED by name and every round still in flight is dropped the same way (``_void``).
            _decodeown("round_batch_mismatch")
            self.__dict__["_void"] = True
            if self.__dict__.get("_rbm_named", 0) < 8:
                self.__dict__["_rbm_named"] = self.__dict__.get("_rbm_named", 0) + 1
                logger.error("%s DEFECT round_batch_mismatch round=%d gen=%d out_rows=%d batch_rows=%d (the batch's open requests are aborted by name, the round and the rounds still in "
                             "flight are dropped, the RUN ends)", MARK, int(out.round), int(getattr(out, "gen", 0)), n_out, n_b)
            # review A2': the union of EVERY composition of the RUN (a joiner of a later composition has the discarded rounds in KV and draft state, too)
            _all = [batch, self.batch, *[b for _f, b in self.comps], getattr(self.plan, "batch", None) if self.plan is not None else None]
            _abort_open(sched, _all, f"{MARK} round_batch_mismatch: round {int(out.round)} has {n_out} rows, its batch {n_b}")
            if self.driver is not None:
                self.driver.request("finish")
            return
        result = self.worker.cxxrun_result(batch, out)
        sched.process_batch_result(batch, result)
        self.rounds += 1
        _pys.note_run_round()    # formhp-pyshare-1109: one integer add per consumed RUN round (the denominator of FE cxxloop-python's share)
        if len(self.comps) > 1 and int(out.round) >= int(self.comps[-1][0]):
            _decodeown("switch_round")       # review M5: rounds computed in a successor composition (the merge gate separates them from the leave ends)
        try:
            from flliper.srt.speculative import formhp_decodeown as _do

            _do.note_consume(int(getattr(out, "rows", 0) or len(getattr(batch, "reqs", ()))), (time.perf_counter() - t_c0) * 1e3, gap)
            self._t_last_consume = time.perf_counter()
            _do.note_round()
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        if self.driver is None:
            return
        reqs = getattr(batch, "reqs", ())
        if not self.leave_on:
            if any(_finished(r) for r in reqs):
                self.driver.request("finish")
                return
            xs = _cross_rows(reqs)
            if xs:
                # formhp-yarnstage-run-1108: a row at its staged-YaRN crossing threshold -- without leave-in-run the RUN ends and update_running_batch
                # crosses it at once (the request flag), never a round past its block end
                from flliper.srt.speculative import formhp_yarn_run as _yr

                for i in xs:
                    _yr.on_cross_in_run(sched, self, reqs[i], i, int(out.round))
                self.driver.request("finish")
            return
        if batch is not self.batch:
            return   # a round of a composition that is already gone: its finished rows left with it (the survivors carry on in the new one)
        for i, r in enumerate(reqs):
            if i in self.dead:
                continue
            if _finished(r):
                self.dead[i] = int(out.round)
                self.driver.retire(i)
                _decodeown("finish_in_run")
            elif getattr(r, "_rope_cross_at", None) is not None and _cross_now(r):
                # formhp-yarnstage-run-1108: the row reached its staged-YaRN crossing threshold (set at the offer / join; one int compare) -- it LEAVES
                # like a finished row; its retract (stage + 1, re-prefill) runs from the release list once the card completed its last round
                from flliper.srt.speculative import formhp_yarn_run as _yr

                self.dead[i] = int(out.round)
                self.driver.retire(i)
                _yr.on_cross_in_run(sched, self, r, i, int(out.round))
                _decodeown("rope_cross_in_run")
        if reqs and len(self.dead) >= len(reqs):
            self.driver.request("finish")      # nothing left to compute: the RUN ends (the gate would name it all_retired)


def _cross_now(req: Any) -> bool:
    """formhp-yarnstage-run-1108: ``req`` reached its in-RUN crossing threshold (host length; formhp_yarn_run.crossing_now)."""
    ca = getattr(req, "_rope_cross_at", None)
    return ca is not None and len(getattr(req, "origin_input_ids", None) or ()) + len(getattr(req, "output_ids", None) or ()) >= int(ca)


def _cross_rows(reqs: Any) -> List[int]:
    return [i for i, r in enumerate(reqs) if not _finished(r) and _cross_now(r)]


def _finished(req: Any) -> bool:
    try:
        return bool(req.finished())
    except Exception:  # noqa: BLE001
        return False


def _worker_of(sched: Any) -> Any:
    for name in ("draft_worker", "model_worker", "tp_worker"):
        w = getattr(sched, name, None)
        if w is not None and callable(getattr(w, "cxxrun_offer", None)):
            return w
    return None


def _state(sched: Any) -> Optional[SchedRun]:
    st = sched.__dict__.get("_cxxrun")
    if st is None:
        if sched.__dict__.get("_cxxrun_none"):
            return None
        w = _worker_of(sched)
        if w is None:
            sched.__dict__["_cxxrun_none"] = True
            if not _SAID.get("worker_no_offer"):
                _SAID["worker_no_offer"] = True
                logger.info("%s OFF by=worker_no_offer (the decode worker offers no full-round program yet: S2b)", MARK)
            return None
        st = sched.__dict__["_cxxrun"] = SchedRun(w)
        try:   # formhp-runwake-1109: the poller + the TP doorbell are built before the first RUN (every rank passes here in the same iteration: lock-step)
            _runwake.get().attach(sched)
        except Exception as exc:  # noqa: BLE001 -- named once; the RUN's idle iterations then do not wait (counted idle_nowake)
            if not _SAID.get("runwake_attach"):
                _SAID["runwake_attach"] = True
                logger.warning("%s RUNWAKE attach failed (%s: %s): idle iterations in a RUN do not wait", MARK, type(exc).__name__, exc)
        try:   # formhp-outofrun-1108 B-4: the walk instrument counts whole-tree walks while this RUN is live (not only inside ReleaseList.due)
            from flliper.srt.speculative import formhp_decodeown as _do_reg

            _do_reg.register_run(st)
        except Exception:  # noqa: BLE001 -- an instrument
            pass
    return st


def _warm_batch(batch: Any) -> bool:
    """§62: the batch carries a request of the boot's own CXXWARM phases (their recording / capturing rounds run in Python on purpose)."""
    try:
        from flliper.srt import formhp_cxxwarm as _cw

        return any(_cw.is_warm_rid(getattr(r, "rid", None)) for r in (getattr(batch, "reqs", None) or ()))
    except Exception:  # noqa: BLE001
        return False


def try_start(sched: Any, batch: Any) -> bool:
    """Right before ``run_batch(batch)``: True = the C++ round engine runs this decode batch as a RUN (no result is queued)."""
    t_offer = time.monotonic_ns()
    pass_spans = _pass_take()   # §75: the scheduler pass's spans since the last RUN end (closes the collection whatever happens below)
    if batch is None or sched.__dict__.get("_cxxrun_none") or not rr.stage_on():
        return False
    try:
        if not batch.forward_mode.is_decode():
            return False
    except Exception:  # noqa: BLE001
        return False
    st = _state(sched)
    if st is None or st.active():
        return False
    if getattr(batch, "has_grammar", False):
        return st.fallback("grammar")
    if getattr(batch, "return_logprob", False):
        return st.fallback("logprob")
    # S2b (3): the offer and the start run on the FORWARD stream, behind the schedule stream's writes of this batch (prepare_for_decode's
    # req_to_token rows, the RUN's KV reservation) -- exactly what run_batch does before a forward
    try:   # review M2: with requests waiting the offer's grant stays at the former 64 rounds (the held stock lowers the admission's available_size)
        from flliper.srt.speculative import formhp_decodeown as _dod

        _dod.set_demand(bool(getattr(sched, "waiting_queue", None)))
    except Exception:  # noqa: BLE001
        pass
    with _forward_ctx(sched):
        offer = st.worker.cxxrun_offer(batch)
        if isinstance(offer, str):
            return st.fallback(offer, warm=_warm_batch(batch))
        driver, pid, first_round, grant = offer
        t_off_done = time.monotonic_ns()   # §75: the offer (worker contract: refusals, program composition, KV reservation) ends here; driver.start follows
        driver.on_round = lambda out, _s=sched, _st=st: _st._consume(_s, out)
        st.batch = batch
        st.driver = driver
        _leave_arm(st, driver, first_round, batch, sched)
        before = dict(driver.fallbacks)
        # §45: the card's idle before this RUN's first round is a RUN-switch sample only when no forward ran since the last RUN's end
        g = st.gap
        driver.switch_clean = bool(g is not None and g.get("fct") is not None and g.get("fct") == getattr(sched, "forward_ct", None))
        # §74: a switch with a forward in between whose requests CONTINUE (some request of the ended RUN's batch is in this batch): the card's idle there holds the
        # prefill pass -- HOSTIDLE books it apart (pf_switch_ms); a batch with no request in common (an idle server in between) is no switch sample
        driver.switch_pf = bool(not driver.switch_clean and g is not None and _rids_common(g.get("rids"), batch))
        # §82: a refused situation is memoed (the next free-seat evaluation waits for a change); formhp-seatbundle-1108: in the seat-event mode the restart after a
        # refused pass makes no seat event at all (try_start below), so no memo is armed
        st.ev_mode = seat_events_on()          # review A4 (Niedrig): the switches once per RUN, not per iteration
        st.land_mode = land_events_on()
        memo_arm(sched, st, bool(driver.switch_clean) and not st.ev_mode)
        _land_reset(st)   # A-5 (Niedrig): an arm an exception end left behind never asks this RUN
        # hold_prev=1: round F-1's result (today's path) is popped by this very iteration after the start -- its ring slot stays
        # untouched until the RUN's first round is consumed
        grant = _haus_grant(grant)   # formhp-vramhaus-1108 S2-B: a held prefill's deadline caps the RUN (no clock, no poll)
        _runwake.drain_engine()      # review B4: the previous RUN's undrained END must not wake (and ring the peers for) this RUN's first park
        if not driver.start(pid, first_round, grant=grant, hold_prev=1):
            _leave_disarm(st)
            st.batch = None
            by = next((k for k, v in driver.fallbacks.items() if v > before.get(k, 0)), "unknown")
            cancel = getattr(st.worker, "cxxrun_cancel", None)
            if callable(cancel):
                cancel(batch)  # the worker's open offer is void (nothing ran, nothing to relay)
            return st.fallback(f"driver_{by}")
    # tuisignal-1109 S2: the RUN's composition event -> the status page's seat block (row i = batch.reqs[i], generation = the gate's, set by start()).
    # Once per RUN start (a composition event, not a round and not a timer); put_seats never raises and returns at once without a page
    _sps.put_seats(getattr(getattr(driver, "gate", None), "gen", 0), getattr(batch, "reqs", ()))
    st.starts += 1
    try:   # formhp-refillfix-1112 (condition 1): a C++ RUN started -- the decode begins without a gate: the decision of a pass that has not run expires, its hold is released
        from flliper.srt import formhp_chunk_fit as _cf_rs

        _cf_rs.note_decode_start("C++ RUN start")
    except Exception:  # noqa: BLE001 -- an instrument on the decode start
        pass
    st.__dict__["_void"] = False      # review A2'': a stale void flag must never swallow the next RUN's rounds
    st.__dict__["_skip_sig"] = None   # the near-end judgement belongs to one RUN
    st.dqh_round, st.dqh_last = st.rounds, "wait"  # §42: DQH judges this RUN's consumed rounds, from its first one on
    st.full_round, st.full_last = -1, None         # §69: the held round of a full-seat RUN runs from the RUN's first iteration on
    # formhp-seatbundle-1108 Fix 1: the RUN start is a seat event -- unless no forward ran since the last RUN end (the pass between admitted nobody: that refused
    # situation is asked again only by the next leave / arrival, never by the restart itself; the job §82's memo did per round)
    st.ev_seat = None
    refused = _pass_changed_nothing(sched, st, batch)
    st.seat_ev = None if (bool(getattr(st.driver, "switch_clean", False)) or refused) else "start"
    if refused:
        st.start_refused += 1
    elif st.seat_ev is not None:
        st.start_asked += 1
    _end_dead_judge(st)   # formhp-zulassung-1109 F3: the pass behind an end that freed seats -- did a forward run between that end and this start (the head was admitted)?
    if st.land_last:      # A-5 instrument: the land ask's pass admitted nobody (no forward since that end)
        st.land_last = False
        if bool(getattr(st.driver, "switch_clean", False)):
            st.land_idle += 1
    st.start_qsig = _queue_sig(getattr(sched, "waiting_queue", None))   # review A-2: the queue this RUN started with (once per RUN)
    # P1-C (review 1111): the head's prefix load is in flight -> this RUN polls it from its FIRST round
    # (preload_wait holds the seat ask for the ack), not only after an event. A load-only deferral is not a refusal.
    _pl_head = sys.modules.get("flliper.srt.formhp_preload")
    _pw = bool(_pl_head is not None and _pl_head.head_loading(sched))
    if _pw:
        # (b, review zu c6064e26b8): preload_wait only pays off when a seat is actually free -- with every
        # seat of the composition taken the §69 full branch holds the head anyway, so holding the seat ask for
        # the ack is pointless. Same composition read as the seat-event block below (~line 560), no second seat
        # count. Unreadable -> old behaviour (preload_wait as before).
        try:
            _pw = _seat_free_at(sched, st, _comp_batch(sched, st), slot_held=_pending_release_slots(st))
        except Exception:  # noqa: BLE001 -- unreadable: keep the previous preload_wait value
            pass
    st.preload_wait = _pw
    if st.gap is not None:  # §37 RUNGAP: the end -> this start, split
        st.gap["spans"], st.gap["t_off"] = pass_spans, t_off_done
        st.gaps.close(st.gap, t_offer, time.monotonic_ns(), getattr(sched, "forward_ct", None))
        st.gap = None
    return True


def _forward_ctx(sched: Any):
    """The scheduler's forward stream context with the forward stream waiting on the schedule stream (run_batch's own preamble); a
    null context where the scheduler has none (CPU tests)."""
    ctx = getattr(sched, "forward_stream_ctx", None)
    fs, ss = getattr(sched, "forward_stream", None), getattr(sched, "schedule_stream", None)
    if ctx is None:
        return contextlib.nullcontext()

    @contextlib.contextmanager
    def _cm():
        with ctx:
            if fs is not None and ss is not None and callable(getattr(fs, "wait_stream", None)):
                fs.wait_stream(ss)
            yield

    return _cm()


def loop_step(sched: Any, recv_n: int = 0) -> bool:
    """Right after ``process_input_requests``: True = a RUN still owns the batch (skip the rest of the iteration). ``recv_n`` = the requests
    this iteration received (§36: an iteration that received one never waits idle)."""
    st = sched.__dict__.get("_cxxrun")
    if st is None or not st.active():
        return False
    drv = st.driver
    st.iters += 1
    st.side_due = False
    st.park = False
    if recv_n:
        _runwake.took_requests()   # an arrival wake took its request from the intake: the socket is no hot loop
    r0 = st.rounds
    _np = sys.modules.get("flliper.srt.formhp_handback_nopause")
    if _np is not None and _np.PENDING["ex"] is not None:
        _np.iteration()   # formhp-handbacknopause-1108: the posted commit / land's books follow the iteration its card event completed
    _hb_ex = _handback_wanted()
    if _hb_ex is not None:
        # formhp-handbacknopause-1108 (the return is a COPY at the prefill end, the decode never stops for it): the ready step (map-up commit,
        # land, fill start) runs HERE beside the running rounds and its device edit goes into the round-head post the engine issues at its next round
        # head -- no pause. Only a step the post cannot carry (the side result, a map-up with guard rows, the switch off, ...) asks the pause as before.
        _served, _why = _handback_nopause(_hb_ex, drv)
        if not _served:
            _ro = getattr(_hb_ex, "return_open", None)
            if _ro is not None and not _ro():
                # formhp-stepwait-1110 (L2 / L3): the waited step is NOT a return's (a stage map-up's commit, an owed fill) and the post cannot carry it -- never a pause for it (one pause costs more
                # than the tick's wait): the marks are dropped and counted, the RUN's end / the tick serves it as before
                _hb_ex.step_wait_deferred(_why)
            else:
                # formhp-handback-gate-1107 / T1: a thread flagged a ready step of the hand-back's return (map-up done, copy end, side result) -- the engine
                # pauses at its next round boundary (the swap commit's way, one pause for every asker) and the step is served THERE, not at the RUN's end
                _ask_pause_for_handback(drv)
                st.__dict__["_hb_ask"] = True    # formhp-outofrun-1108: the next pause is (also) the hand-back's
                st.__dict__["_hb_np_why"] = _why  # formhp-handbacknopause-1108: named at the pause that serves it
    if _seats_read() and not st.ev_seat and st.seat_ev is None:
        st.seat_ev = "seats"       # (a seat has gone or come beside the rounds: whoever waits for one asks again)
    wq = getattr(sched, "waiting_queue", None)
    ev_mode = st.ev_mode
    if ev_mode is None:     # a state that did not pass try_start (read once, then held)
        ev_mode = st.ev_mode = seat_events_on()
    if ev_mode and recv_n and st.seat_ev is None:
        st.seat_ev = "arrival"     # formhp-seatbundle-1108 Fix 1: an arrival is a seat event (kept through a GL-5 hold below)
    if wq and st.leave_on and st.rel is not None and st.rel.matches(wq):
        # S-E1 GL-5: a waiting request that may hit the prefix of a request whose release (and radix insert) is still in the list is not admitted
        # before the insert -- the RUN goes on (at most ``lag`` rounds), the loop never waits; the list runs it as soon as the card completed its last round
        st.gl5_holds += 1
        _decodeown("gl5_hold")
        wq = None
    elif ev_mode and not wq:
        st.seat_ev = None          # nothing waits: the event has nobody to seat (the next arrival is its own event)
        st.preload_wait = False
    if wq and ev_mode:
        # formhp-seatbundle-1108 Fix 1 (230v7m: the RUN held 7.5 s with 4 -> 1 rows of 6 and 5-10 queued -- ``_seat_free`` counted the RUN-start batch
        # ``sched.running_batch`` 6/6, the composition after the leaves is ``st.batch``; full_held_rounds 0 -> 354, full_skipped 2): the seat is counted on the
        # COMPOSITION, and only at an event (RUN start, a leave switch taken, an arrival); a free seat then makes ONE ask -- the existing new_request end. Between
        # events nothing runs per round for a free seat (no seat read, no DQH held pass, no memo compare); with every seat of the composition taken the §69 hold
        # below runs as before, its keys read from the composition too.
        rb = _comp_batch(sched, st)
        ev = st.seat_ev
        if st.preload_wait and ev is None:
            # formhp-admitready-1110: the head's prefix is coming back beside the decode; the seat ask goes out when the ack landed (no ask, no pass, no new match before)
            if not _preload_hold(sched, st):
                # A5 (review 1111): like the event branch below -- if the head is HELD for a physical room
                # precondition (gate=vramhaus_wait), a seat ask would end the RUN after one round into a pass that
                # holds it again (1-round RUNs). The landing bell waits for the household's event instead.
                if _haus_held():
                    _land_arm(st, sched, drv, wq, vh=True)
                else:
                    _ask(st, drv, "seat")
                    st.seat_asks += 1
        elif ev is not None or st.ev_seat is None:
            if ev is None and st.start_qsig is not _NO_QSIG and st.start_qsig != _queue_sig(wq):
                # review A-2: the first read of this RUN without an event, and the queue is not the one the RUN started with -- it came without recv
                # (pdflip wake / settle, retract): a seat event like an arrival (once: the read below sets ev_seat)
                ev = "queue"
            st.ev_seat = _seat_free_at(sched, st, rb, slot_held=_pending_release_slots(st))
            if st.ev_seat and _seats_take_mark() and ev is None:
                # formhp-zulassung-1109 A1: a seat MAP ended since the last pass read it (between the pass and this RUN's first read, or while no arm stood) and this read found the seat
                # free -- the map's end is a seat event like an arrival: one ask (the mark is spent either way, under the bell's lock)
                ev = "seats"
            if ev is not None:
                st.seat_ev = None
                st.seat_events[ev] = st.seat_events.get(ev, 0) + 1
            if st.ev_seat:
                st.full_t0 = None
                _pce_seat_free()    # formhp-zulassung-1109 F3: a seat is free and a head waits -- the phase-choice instrument's stamp (an event, not a round)
                if ev is not None and _haus_held():
                    # formhp-vramhaus-1108 review S2-B: the free seat's head is HELD for a physical room precondition (gate=vramhaus_wait) -- a seat ask would end
                    # this RUN after one round and the next pass would hold it again (1-round RUNs, rounds on Python). The landing bell waits for the event
                    # instead (the household's ring: ack / map-up / victims); the RUN's grant is capped at the hold's deadline (try_start)
                    _land_arm(st, sched, drv, wq, vh=True)
                elif ev is not None:
                    if not _preload_hold(sched, st):     # formhp-admitready-1110: a prefix still in L2/L3 is loaded first, the ask waits for the ack
                        _ask(st, drv, "seat")
                        st.seat_asks += 1
                elif _land_mode(st):
                    # review A-1: a free seat, a queue, no event -- the last pass refused this queue (DQH on a prefetch in flight, KV funds). It is
                    # asked again at its LANDING: the producer thread (read end / copier ack) rings this RUN's armed board request; nothing per round
                    _land_arm(st, sched, drv, wq, vh=_haus_held())
            elif _land_mode(st) and seats_bell_on() and _seats_wait_pending():
                # formhp-zulassung-1109 F2: every seat is taken but the head waits for a seat EVENT (a map job in flight, or a refused ask no event re-opened) -- its end is a landing
                # for this RUN (the bell, seats-only)
                _pce_seat_full()    # N1: no free seat now -- a stamp of an earlier free seat is void (the next freed seat is a new moment)
                _land_arm_seats(st, sched, drv)
            else:
                _pce_seat_full()
                _land_disarm(st)    # every seat taken: a landing seats nobody (the §69 held round below serves the drain)
        if not st.ev_seat and not st.preload_wait:
            if _seats_waiter_due():
                _ask(st, drv, "seat_again")     # qwen-sitzraum-1223: a request waits for a REFUSED seat -- the pass asks for it again, at most once a second (SCHEDULER_RULES R2)
            else:
                _full_branch(sched, st, drv, _wait_sig(sched, wq, rb), rb)
    elif wq:
        # §28b (230dl bs6: running 6 = max_running_requests with ONE request waiting (PDFLIP D-HEAD-HOLD held it): every
        # RUN ended after 1 round for "new_request", the pass admitted nothing, the next RUN started -- 1200 RUN starts in 93 s, 63.8 vs
        # 45.1 ms per round): a waiting set the last "new_request" end did not change (same waiting head / tail / count, same running count)
        # asks for no boundary; a change, or NEWREQ_REEVAL_S since that end, asks again
        # §33 (230dn 06:15-06:20 under 6 agents: phase-choice HARM queue_wait p50 17.2 s, free_seat_waits, newreq_held 606986): the hold is
        # only for a waiting set NO pass can admit -- every seat taken. With a free seat the pass is what admits the head (PDFLIP D-HEAD-HOLD
        # re-prices it per pass: its 16-pass bound, the landed prefetches, the KV funds and the HiCache service run on scheduler passes,
        # and a held RUN made one pass per RUN end, ~1 s) -> every round asks again, exactly as before §28b
        sig = _wait_sig(sched, wq)
        if _seat_free(sched, st):
            st.full_t0 = None
            # §82: the same refused situation as the last pass -- the RUN goes on (the held round's work ran inside it)
            # §42: a free seat -- the RUN ends only when the pass would EVALUATE the head (DQH on the same inputs, one held iteration per
            # consumed round, as before §28b); a held round keeps the RUN and does the held iteration's work here
            if _haus_held():
                # review A12 (seat events off, the per-round fallback): a head held for a physical room precondition arms the landing bell instead of a seat ask
                # every round -- no 1-round RUNs in this mode either; nothing per round once the arm stands (``_land_arm`` returns at an existing arm)
                _land_arm(st, sched, drv, wq, vh=True)
            elif not _memo_round(sched, st, wq) and _dqh_round(sched, st) is not True:
                _ask(st, drv, "seat")
                st.seat_free_rounds += 1  # §48 (review s33 M4): counted where the free seat asks
        else:
            _full_branch(sched, st, drv, sig, None)
    end = drv.step()
    if st.leave_on and st.plan is not None and len(drv.comps) > st.n_comps_seen:
        _take_switch(st, drv, ended=end is not None)       # review H-A: BEFORE the end is handled
    if end is None and st.leave_on:
        _leave_step(sched, st, drv)
    if end is None:
        # §14: a round waits at its pause and every round before it is consumed -> the boundary's work (the swap commit, on the engine's
        # stream: the forward stream), then the run goes on -- no run end, no new offer
        p = drv.paused_round() if callable(getattr(drv, "paused_round", None)) else None
        if p is not None and int(drv.consumed.value) >= p:
            bnd = getattr(st.worker, "cxxrun_boundary", None)
            t_b = time.perf_counter()
            try:
                with _forward_ctx(sched):
                    if getattr(drv, "post", None) is not None:
                        # formhp-handbacknopause-1108: a posted commit / land not issued yet goes out FIRST (the engine waits at its pause op, before the
                        # post op) and its books follow -- the swap commit below edits the map behind it, never under it
                        from flliper.srt import formhp_handback_nopause as _hbnp_b

                        _hbnp_b.at_boundary(drv, "pause")
                    if callable(bnd):
                        bnd(st.batch, p)
                    t_h = time.perf_counter()
                    _serve_handback_at_pause(sched, st)  # formhp-handback-gate-1107 / T1: the return's ready steps, engine paused
                    _note_in_run_pause(st, t_b, t_h, time.perf_counter())
            finally:
                drv.resume_pause(p)
                note = getattr(drv, "note_boundary", None)
                if callable(note):  # §24: lat_ms / bnd_ms of FORMHP-SWAP-RUNCAD
                    note(t_b, time.perf_counter())
            st.boundaries += 1
            st.side_due = True
            return True
        if st.rounds != r0:
            st.side_due = True
        elif not recv_n:
            st.idle_iters += 1
        _kvfree_tick(sched)     # formhp-kvfree-1110: the free KV rows topped up in the scheduler thread's idle time (rate limited, budgeted, never raises)
        # formhp-runwake-1109: nothing is left to do in this iteration -- the scheduler loop sleeps after the side hand-over (:func:`park`) until the
        # next EVENT (the engine's wake fd, the intake, the bell, the TP doorbell) instead of iterating on a 2 ms tick
        st.park = not recv_n
        return True
    t_end_done = time.monotonic_ns()
    # review A-1: the bell belongs to this RUN -- disarmed at once, before the end's flush (its turn-end copies ack on the copier thread) and before the
    # next RUN's start (a later landing never asks the next RUN)
    land_kind = _land_disarm(st)
    _end_unseen_switch(sched, st, end)
    batch = st.batch
    try:   # formhp-startrefused-1110: the situation the pass starts from (only an end for "new_request" is a pass that may refuse)
        st.end_state = ((_queue_sig(getattr(sched, "waiting_queue", None)), tuple(getattr(r, "rid", None) for r in (getattr(batch, "reqs", None) or ())))
                        if "new_request" in (getattr(end, "events", None) or ()) or str(getattr(end, "why", "")) == "new_request" else None)
    except Exception:  # noqa: BLE001 -- unreadable: the start event is made as before
        st.end_state = None
    if getattr(st, "adopt", False) and getattr(sched, "running_batch", None) is not batch:
        sched.running_batch = batch      # S-E1 step 2: the composition that ended the RUN is the scheduler's running batch (the old object is only the consumer's snapshot)
    st.adopt = False
    dead_at_end = bool(st.dead)
    _leave_close(st, end, sched)    # S-E1 B3: seal + run the release list (the drain is over: every row's last round is complete) BEFORE cxxrun_end, as the inline release was
    st.batch = None
    st.ends += 1
    try:     # 230v7k: rows the GATE retired at their logical length end (no RUN end for them) -- the effect of S-E1 "finished without a RUN end"
        _lr = int(getattr(drv.gate, "len_retired", 0))
        if _lr > int(st.__dict__.get("_len_ret_seen", 0)):
            _decodeown("length_retired_in_run", _lr - int(st.__dict__.get("_len_ret_seen", 0)))
            st.__dict__["_len_ret_seen"] = _lr
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    st.__dict__["_void"] = False      # every round of the RUN was drained before this point
    try:
        from flliper.srt.speculative import formhp_decodeown as _do

        _do.note_end("+".join(sorted(getattr(end, "events", None) or ())) if str(getattr(end, "why", "")) == "boundary" and getattr(end, "events", None)
                     else str(getattr(end, "why", "-") if str(getattr(end, "status", "")) == "declined" else getattr(end, "status", "-")))
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    st.last_end = end
    if dead_at_end:
        _decodeown("end_after_leave")      # review M5: a finished row's end (the switch could not take it) apart from the switch rounds
    st.seat_free = None  # §33: the pass after this end changes the running set -- the next RUN reads the seats afresh
    st.preload_wait = False   # formhp-admitready-1110: the pass after this end finds the prefix resident or loads it as before
    st.ev_seat, st.seat_ev = None, None   # formhp-seatbundle-1108 Fix 1: the next RUN's start event reads it afresh
    st.start_qsig = _NO_QSIG
    if land_kind is not None and "new_request" in (getattr(end, "events", None) or ()):
        st.land_asks[land_kind] = st.land_asks.get(land_kind, 0) + 1   # a bell that came after the engine's own end (grant) asked nothing
        st.land_last = True
        if st.ask_src is None:
            st.ask_src = "landed"
    st.end_seat = False  # §82: set below when this end is a free seat's own ask
    st.full_t0 = None   # §69: a pass follows every RUN end -- the safety interval counts from the next full-seat round
    if "new_request" in (getattr(end, "events", None) or ()):
        st.nr_sig = _wait_sig(sched, wq) if wq else None
        st.nr_t = time.monotonic()
        st.nr_ends += 1
        src = st.ask_src or "other"
        st.end_seat = src == "seat"
        st.nr_src[src] = st.nr_src.get(src, 0) + 1
    st.ask_src = None
    with _forward_ctx(sched):
        ndi = st.worker.cxxrun_end(batch, end)
        if ndi is not None:
            # S2b (3): the last RUN round's next draft input goes through the scheduler's own relay, as run_batch does after a forward
            # (FutureMap stash of the bonus; the recorded publish already wrote the lengths) -> today's next round resolves from it
            batch = _relay_end(sched, batch, ndi)
        else:
            _end_without_relay(sched, batch, end)
    _end_drop_dead(sched, st, batch, end)   # formhp-zulassung-1109 F1: the rows that finished in the RUN leave BEFORE the admission pass (outside the forward ctx, as update_running_batch ran)
    sched.last_batch = None  # the run queued no result: today's loop starts clean
    st.gap = _gap_open(sched, drv, end, t_end_done, batch)
    if st.gap is not None:
        _pass_open()   # §75: the pass up to the next offer is split by the scheduler's own marks (RUNGAP pass_split)
    ev = rr.every()
    if st.ends <= 4 or (ev and st.ends % ev == 0) or end.error:
        logger.info("%s sched starts=%d ends=%d rounds=%d boundaries=%d last=%s/%s fallbacks=%s warm_fallbacks=%s iters_per_round=%.1f idle_waits=%d "
                    "idle_wait_ms_per_round=%.2f rounds_per_run=%.1f newreq_ends=%d "
                    "newreq_held=%d seat_free_rounds=%d seat_unknown=%d dqh_held=%d dqh_evals=%d dqh_unjudged=%d idle_pause_skips=%d idle_pause_waits=%d idle_pause_inflight=%d dqh_errors=%d dqh_wall_ends=%d full_flag_cleared=%s decline=%s end_dead=%s seat_mode=%s seat_events=%s seat_asks=%d held_work_ms_per_round=%.3f held_work_n=%d land=%s (§28b: newreq_held = scheduler iterations an unchanged waiting set did not end the RUN, "
                    "held only while every seat is taken (§33); seat_free_rounds = rounds a free seat asked the RUN to end for the pass, seat_unknown = seat "
                    "reads that could not be read / did not apply (read as free, §48); dqh_unjudged = burst rounds beyond the per-iteration DQH cap; "
                    "idle_pause_skips = idle iterations that served a reached pause at once, idle_pause_waits = waits on the pause's at word (§48b), idle_pause_inflight = seq waits while the paused round's predecessors were still in flight (§48c); dqh_errors = held passes that "
                    "raised (the RUN ended as §33), dqh_wall_ends = held streaks ended by FLLIPER_FORMHP_CXXRUN_DQH_HELD_WALL_MS (review s42 M1/M3); "
                    "FLLIPER_FORMHP_CXXRUN_NEWREQ_REEVAL_S; §36 iters_per_round = scheduler iterations inside RUNs per consumed round, "
                    "idle_waits / idle_wait_ms_per_round = the poller waits of the RUN's scheduler thread for its next event (formhp-runwake-1109: the engine's "
                    "eventfd, the intake sockets, the bell, the TP doorbell -- no tick; runwake= its counters, wakes_by_timeout is a FINDING, target ~0); §42 dqh_held = consumed rounds with a free seat DQH held inside the RUN (no RUN end), "
                    "dqh_evals = DQH evaluations that ended the RUN for the pass; formhp-fullflag-1108: full_flag_cleared = batch_is_full cleared by site because the RUN shrank the batch (switch / abort), decline = the last admission pass's gate note (_admission_decline_note); formhp-zulassung-1109: end_dead = RUN ends that took dead rows out of the running batch / of them with a waiting queue / of those the next start saw a forward between (the pass admitted), target: queue case = forward case; formhp-seatbundle-1108: seat_mode = events (the seat on the composition at RUN start / leave / arrival, FLLIPER_FORMHP_CXXRUN_SEAT_EVENTS) or rounds, seat_events = events that read it, seat_asks = the asks they made (the existing new_request end), held_work_ms_per_round = scheduler-thread ms of the per-round admission work inside RUNs (§69 full round, §42 DQH held pass, §82 memo) per consumed round, held_work_n = its calls; review A-1/A-2: land = the landing bell -- on/off, arms = RUNs armed with a free seat and a refused queue, asks = RUN ends a landing asked by kind [prefetch = a store read ended, ack = the turn-end copier acked], seen = landings rung by kind, window = asks of a landing between the pass's harvest and the arm, idle_after = land asks whose pass admitted nobody (target ~0), filtered = landings an arm saw that did not concern its refused queue (A-5: prefetch of another rid, ack without a KV-funds refusal or below its margin), wait_rounds_max = the most rounds an armed RUN waited; seat_events queue = a queue that came without recv; "
                    "formhp-outofrun-1108: %s)", MARK, st.starts, st.ends, st.rounds,
                    st.boundaries, end.status, end.why, ",".join(f"{k}:{v}" for k, v in sorted(st.fallbacks.items())) or "-",
                    ",".join(f"{k}:{v}" for k, v in sorted(st.warm_fallbacks.items())) or "-",
                    st.iters / max(1, st.rounds), st.idle_waits, st.idle_wait_ns / 1e6 / max(1, st.rounds),
                    st.rounds / max(1, st.ends), st.nr_ends, st.nr_skipped, st.seat_free_rounds, st.seat_unknown, st.dqh_held, st.dqh_evals,
                    st.dqh_unjudged, st.idle_pause_skips, st.idle_pause_waits, st.idle_pause_inflight, st.dqh_errors, st.dqh_wall_ends,
                    rr.full_flag_cleared_str(), str(getattr(sched, "_admission_decline_note", None) or "-")[:120],
                    f"{st.end_dead}/{st.end_dead_q}/{st.end_dead_fwd}",
                    "events" if st.ev_mode else "rounds", ",".join(f"{k}:{v}" for k, v in sorted(st.seat_events.items())) or "-", st.seat_asks,
                    st.held_work_ns / 1e6 / max(1, st.rounds), st.held_work_n, _land_str(st), _outofrun_str(st))
        logger.info("%s STARTHOLD start_refused=%d start_asked=%d (formhp-startrefused-1110: RUN starts after a pass that admitted nobody and changed no row make no start "
                    "event; start_asked = the starts that did; the 7xc4e baseline was start_asked ~ every start, rounds_per_run 1.6)", MARK, st.start_refused, st.start_asked)
        logger.info("%s NEWREQ ends=%d by_src=%s avoided=%s full_held_rounds=%d full_errors=%d full_skipped=%d full_hold=%s full_reeval_s=%.1f hard_s=%.0f memo=%s:skips=%d,changed=%d,expired=%d,starve_max_ms=%.0f,cap_ms=%.0f,gaps=%d (§69: new_request ends by who asked "
                    "[seat = a free seat's DQH / no DQH, full_reeval = the slow safety end with every seat taken, sig / reeval = the §28b rule where the "
                    "held round does not apply (warm requests, FLLIPER_FORMHP_CXXRUN_FULL_HOLD=0)]; avoided = ends the §28b rule (waiting-set change "
                    "/ %.1f s re-ask) WOULD have made while every seat was taken -- each ~28 ms of card idle in 230eb; full_held_rounds = rounds whose "
                    "held work (prefetch progress, HiCache service, deferred prefetches) ran inside the RUN; §72 full_skipped = safety ends skipped because the room "
                    "gate's state key had not changed, hard_s = the unconditional bound; §82 memo = the refusal memo: skips = rounds a refused, unchanged situation asked "
                    "for no pass, changed = memos ended by a key change (fresh pass at once), expired = ended by the measured cap, starve_max_ms = the longest such "
                    "situation waited without a fresh pass, cap_ms = the cap now (%d x the median gap, >= the re-ask interval, n = gaps measured))", MARK, st.nr_ends,
                    ",".join(f"{k}:{v}" for k, v in sorted(st.nr_src.items())) or "-",
                    ",".join(f"{k}:{v}" for k, v in sorted(st.nr_avoided.items())) or "-", st.full_held, st.full_errors,
                    st.full_skipped, "on" if full_hold_on() else "off", full_reeval_s(), full_reeval_hard_s(),
                    "on" if memo_on() else "off", st.memo_skips, st.memo_changed, st.memo_expired, st.memo_starve_max * 1e3,
                    memo_cap_s(st) * 1e3, len(st.memo_gaps), newreq_reeval_s(), int(MEMO_CAP_FACTOR))
    return False


def _handback_wanted() -> Any:
    """formhp-handback-gate-1107 / T1: the KV-elastic executor when a thread flagged a ready step of the hand-back's return
    (``HostKvElastic.request_safe_point``), else None. Per scheduler iteration inside a RUN: a module lookup and two dict reads."""
    m = sys.modules.get("flliper.srt.formhp_kv_elastic")
    if m is None:
        return None
    ex = m.installed()
    if ex is None:
        return None
    # the flag is a hint; the readiness is derived from the state (a flag cleared too early, a map thread that finished before the flag lost nothing)
    if ex.sp_flag_valid() or ex.safe_point_ready():   # formhp-onepause-1107: a stale half-step hint asks no pause
        from flliper.srt import formhp_scheduler_hooks as _hh

        if _hh.side_read_live():
            return None  # no pause beside a side read (the room is that chunk's); the step is served after the read
        return ex
    return None


def _handback_nopause(ex: Any, drv: Any) -> Tuple[bool, str]:
    """formhp-handbacknopause-1108: ``formhp_handback_nopause.try_serve`` -- (True, what) = handled without a pause, (False, why) = the pause way. A failure is
    the pause way (named once)."""
    try:
        from flliper.srt import formhp_handback_nopause as _hbnp

        if not _hbnp.on():
            return False, "off"
        return _hbnp.try_serve(ex, drv)
    except Exception as exc:  # noqa: BLE001 -- the pause way serves it as before
        _HB_NP_FAILS[0] += 1
        if _HB_NP_FAILS[0] == 1:
            logger.warning("%s HANDBACK-NOPAUSE serve failed (%s: %s): the pause way serves it (named once; then counted)", MARK, type(exc).__name__, exc)
        return False, f"error {type(exc).__name__}"


_HB_NP_FAILS = [0]


def _note_np_pause(ex: Any, why: str) -> None:
    try:
        from flliper.srt import formhp_handback_nopause as _hbnp

        _hbnp.note_pause(ex, why)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _ask_pause_for_handback(drv: Any) -> None:
    """The flagged step asks for the engine's round-boundary pause through the swap commit's own asker (a pause already asked and not
    resumed is not asked again). A driver without a pause protocol: the flag stays and the RUN's end serves it (the gate / the tick)."""
    try:
        from flliper.srt.speculative import formhp_df_run as _dfr

        if callable(getattr(drv, "request_pause", None)):
            _dfr._ask_pause(drv)
    except Exception:  # noqa: BLE001 -- the RUN's end serves it as before
        pass


_HB_SERVED: Dict[str, int] = {"pauses": 0, "served": 0}


def _note_in_run_pause(st: "SchedRun", t_b: float, t_h: float, t_e: float) -> None:
    """formhp-outofrun-1108: one paused boundary inside the RUN, by reason -- ``handback`` when the hand-back asked for it (its serve ms apart), else ``swap``
    (the commit / mapper). Two dict bumps."""
    d = st.__dict__.setdefault("_pauses", {"handback": [0, 0.0], "swap": [0, 0.0], "hb_serve_ms": 0.0})
    why = "handback" if st.__dict__.pop("_hb_ask", False) else "swap"
    d[why][0] += 1
    d[why][1] += (t_e - t_b) * 1e3
    d["hb_serve_ms"] += (t_e - t_h) * 1e3


def _outofrun_str(st: "SchedRun") -> str:
    """formhp-outofrun-1108 instrument text: in_run_pauses n/ms per reason (handback / swap; the hand-back serve's own ms), where the hand-back records closed
    (at the prefill end's safe points outside the RUN / at an in-RUN pause), room() 0-row skips / refused 0-row grows, and the turn ends released inside the
    RUN (releases n/ms, whole-tree walks there -- Soll 0 --, anchor spills / primes deferred to the next turn end outside the RUN)."""
    try:
        d = st.__dict__.get("_pauses") or {"handback": [0, 0.0], "swap": [0, 0.0], "hb_serve_ms": 0.0}
        out = (f"in_run_pauses=handback:{d['handback'][0]}/{d['handback'][1]:.0f}ms,swap:{d['swap'][0]}/{d['swap'][1]:.0f}ms "
               f"hb_serve_ms={d['hb_serve_ms']:.0f}")
        hh = sys.modules.get("flliper.srt.formhp_scheduler_hooks")
        if hh is not None and getattr(hh, "OUTOFRUN", None) is not None:
            out += (f" handback_at_prefill_end_n={hh.OUTOFRUN['handback_at_prefill_end_n']} "
                    f"handback_closed_in_run_n={hh.OUTOFRUN['handback_closed_in_run_n']}")
        cf = sys.modules.get("flliper.srt.formhp_chunk_fit")
        if cf is not None and getattr(cf, "ZERO_ROW", None) is not None:
            out += f" room_zero_row_skips={cf.ZERO_ROW['skips']} room_zero_row_grow_refused={cf.ZERO_ROW['grow_refused']}"
        do = sys.modules.get("flliper.srt.speculative.formhp_decodeown")
        if do is not None and callable(getattr(do, "in_run_str", None)):
            out += " turn_end_in_run=" + do.in_run_str()
        if do is not None and callable(getattr(do, "flush_str", None)):
            out += " " + do.flush_str()       # formhp-outofrun-1108 B-3: the RUN-end flush on the scheduler thread (us, walks Soll 0)
        ac = sys.modules.get("flliper.srt.pdflip.anchor_census")
        if ac is not None and callable(getattr(ac, "census_str", None)):
            out += " anchor_census=" + ac.census_str()
        out += " formhp-runwake-1109: " + _runwake_str(st)   # the wake counters ride the same text (one line, one format argument)
        return out
    except Exception:  # noqa: BLE001 -- an instrument
        return "-"


def _serve_handback_at_pause(sched: Any, st: "SchedRun") -> None:
    """At a paused boundary: the hand-back's ready steps (``formhp_scheduler_hooks.handback_serve``; nothing blocks, nothing is skipped
    for a step that is not ready -- its thread asks again). Counted: FORMHP-CXXRUN sched line's boundaries include these pauses."""
    if _handback_wanted() is None:
        try:  # formhp-onepause-1107 (review): the engine paused for a hint that is gone by now: an EMPTY pause, counted
            from flliper.srt import formhp_kv_elastic as _KE0

            _KE0.note_pause(True)
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        return
    from flliper.srt import formhp_scheduler_hooks as _hh

    _HB_SERVED["pauses"] += 1
    _why = st.__dict__.pop("_hb_np_why", None)
    if _why is not None:
        _note_np_pause(_handback_wanted(), _why)  # formhp-handbacknopause-1108: way=pause by reason, on the hand-back (decode_pauses)
    t0 = time.perf_counter()
    did = _hh.handback_serve(sched)
    if did:
        _HB_SERVED["served"] += 1
    try:  # formhp-onepause-1107 (review): every pause counts, the empty ones apart (FE handback-return pauses / empty_pauses)
        from flliper.srt import formhp_kv_elastic as _KE

        _KE.note_pause(not did)
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    if _HB_SERVED["pauses"] <= 3 or _HB_SERVED["pauses"] % 32 == 0:
        logger.info("%s HANDBACK-PAUSE n=%d served=%s ms=%.1f (a hand-back step was ready inside the RUN: the engine paused at a round boundary, the step "
                    "ran there -- no wait for the RUN's end; formhp-handback-gate-1107)", MARK, _HB_SERVED["pauses"], did or "-",
                    (time.perf_counter() - t0) * 1e3)


def _pass_open() -> None:
    try:
        from flliper.srt import formhp_roundgap as _rg

        _rg.pass_open()
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _pass_take() -> Dict[str, float]:
    try:
        from flliper.srt import formhp_roundgap as _rg

        return _rg.pass_take()
    except Exception:  # noqa: BLE001 -- an instrument
        return {}


def _rids_common(rids: Any, batch: Any) -> bool:
    """§74: does ``batch`` hold a request whose rid is in ``rids`` (the ended RUN's batch)?"""
    if not rids:
        return False
    try:
        return any(getattr(r, "rid", None) in rids for r in (getattr(batch, "reqs", None) or ()))
    except Exception:  # noqa: BLE001 -- an instrument
        return False


def _leave_env_on() -> bool:
    return str(os.environ.get("FLLIPER_FORMHP_CXXRUN_LEAVE", "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def _leave_unsafe(sched: Any) -> str:
    """review d575f3e81 A3: a row that LEAVES (stop id or length end) keeps being computed for a few rounds while its request is already finished. That is radix-safe only with overlap
    scheduling (finished requests are skipped in the result processor) and, with a radix cache, mamba extra_buffer (the tracked state is inserted, not the running one). Returns the reason
    this is NOT given ("" = safe). Form B runs overlap + extra_buffer, so it does not trigger there."""
    if sched is None:
        return ""
    try:
        if not getattr(sched, "enable_overlap", True):
            return "overlap_off"
        from flliper.srt.runtime_context import get_server_args

        sa = get_server_args()
        strat = getattr(sa, "mamba_radix_cache_strategy", None)
        if strat is not None and getattr(sa, "disable_radix_cache", True) is False and strat not in ("extra_buffer", "extra_buffer_lazy"):
            return f"mamba_radix_cache_strategy={strat}"
    except Exception:  # noqa: BLE001 -- the check must never take the RUN down; unknown = as before
        return ""
    return ""


def _leave_arm(st: "SchedRun", drv: Any, first_round: int, batch: Any, sched: Any = None) -> None:
    """S-E1: leave / join inside the RUN where the worker can compose a successor program (``cxxrun_switch``); else today's RUN end (named once)."""
    can = callable(getattr(st.worker, "cxxrun_switch", None))
    unsafe = _leave_unsafe(sched) if can else ""
    if unsafe and not _SAID.get("leave_unsafe"):
        _SAID["leave_unsafe"] = True
        logger.warning("%s WARN LEAVE not armed by=%s (a leaving row is computed for a few more rounds after its request finished: radix-safe only with overlap scheduling and mamba "
                       "extra_buffer; a finished row ends the RUN as before)", MARK, unsafe)
    st.leave_on = bool(can and not unsafe and _leave_env_on())
    drv.leave_on = st.leave_on
    st.comps, st.dead, st.plan, st.n_comps_seen = [(int(first_round), batch)], {}, None, 0
    st.adopt_hist = []
    st._t_last_consume = None
    if not can and not _SAID.get("leave_off"):
        _SAID["leave_off"] = True
        logger.info("%s LEAVE off by=worker_no_switch (S-E1: the worker composes no successor program yet -- a finished request ends the RUN as before)", MARK)
    if st.leave_on:
        from flliper.srt.speculative import formhp_decodeown as _do

        live = {id(r) for r in getattr(batch, "reqs", ())}
        st.rel = _do.ReleaseList(covers=lambda req, _st=st: _st.leave_on and id(req) in _st_live(_st))
        _do.DEFER["list"] = st.rel
        if not _SAID.get("leave_on"):
            _SAID["leave_on"] = True
            logger.info("%s LEAVE on (S-E1: a finished row leaves and a prepared request joins by a program switch inside the RUN; the KV release waits "
                        "in the release list until the card completed the row's last round; FLLIPER_FORMHP_CXXRUN_LEAVE)", MARK)
        del live


def _st_live(st: "SchedRun") -> set:
    """ids of every request of the RUN's compositions (the release list's scope)."""
    ids = set()
    for _f, b in st.comps:
        ids.update(id(r) for r in getattr(b, "reqs", ()))
    if st.plan is not None:      # review H1: the composed, not yet seen successor: its rows (survivors and the joined) are in the release list's scope too
        ids.update(id(r) for r in getattr(st.plan.batch, "reqs", ()))
    return ids


def _leave_disarm(st: "SchedRun") -> None:
    try:
        from flliper.srt.speculative import formhp_decodeown as _do

        if _do.DEFER["list"] is st.rel:
            _do.DEFER["list"] = None
    except Exception:  # noqa: BLE001
        pass
    st.leave_on, st.rel, st.plan = False, None, None


def _leave_close(st: "SchedRun", end: Any, sched: Any = None) -> None:
    if not st.leave_on or st.rel is None:
        _leave_disarm(st)
        return
    try:
        st.rel.seal(int(getattr(end, "next_round", 0)) - 1)
        from flliper.srt.speculative import formhp_decodeown as _do_fl

        # formhp-outofrun-1108 B-3: the RUN-end flush is timed (us), its anchor spills pick from the copier's census (no tree walk here) and are capped
        # per window; the anchors the RUN deferred get their L2 backup here -- oldest first, within the same cap (B-1) -- the rest at the next window
        with _do_fl.run_end_flush() as _fl:
            st.__dict__["_rel_final"] = True     # formhp-yarnstage-run-1108: the final flush (a crossing retract no longer waits for a successor round)
            try:
                _fl.rel = int(st.rel.flush_all() or 0)
            finally:
                st.__dict__["_rel_final"] = False
            _serve_deferred_anchors(sched, "run_end")
        try:  # formhp-kvs-oob-1111: name the requests of the ended RUN when append counted rows past the pool limit
            from flliper.srt import formhp_kvstream as _kvs

            reqs = []
            for _f, b in st.comps:
                reqs.extend(getattr(b, "reqs", ()) or ())
            msg = _kvs.append_oob_context(reqs)
            if msg is not None:
                logger.error("%s", msg)
        except Exception:  # noqa: BLE001 -- an instrument, never the RUN end
            pass
    finally:
        _leave_disarm(st)
        st.comps, st.dead = [], {}
        st.adopt_hist = []


_ANCHOR_SERVE_FAILS: Dict[str, int] = {"n": 0}


def _serve_deferred_anchors(sched: Any, where: str) -> int:
    """formhp-outofrun-1108 B-1/B-3: the tree's deferred anchors, served inside the open census window (``UnifiedRadixCache.s108_anchor_serve``: O(deferred),
    no tree walk, victim releases capped). 0 when the tree has no such service."""
    fn = getattr(getattr(sched, "tree_cache", None), "s108_anchor_serve", None)
    if not callable(fn):
        return 0
    try:
        return int(fn(where) or 0)
    except Exception as _e:  # noqa: BLE001 -- the next window serves them; named once per boot, then counted
        _ANCHOR_SERVE_FAILS["n"] += 1
        if _ANCHOR_SERVE_FAILS["n"] == 1:
            logger.warning("%s anchor serve at %s raised %s: %s (the anchors stay deferred by name)", MARK, where, type(_e).__name__, _e)
        return 0


def _take_switch(st: "SchedRun", drv: Any, ended: bool = False) -> bool:
    """Register the asked switch once the engine reported it (``drv.comps`` grew): the composition's batch becomes the RUN's batch, the rows that left are sealed in the release
    list, a row that finished meanwhile is retired again. Called by ``_leave_step`` while the RUN goes on AND by ``loop_step`` right after ``drv.step()`` BEFORE the end is handled
    (review H-A: a switch seen and the RUN's end in the SAME step used to drop the plan and end with the old batch object). ``ended``: the RUN's end is in this step -- then only a
    switch whose FIRST round was really consumed counts (a successor that never ran a round is no composition: DfRun.end builds its next draft input from the previous one's outputs).
    True = registered."""
    plan = st.plan
    if plan is None or len(drv.comps) <= st.n_comps_seen:
        return False
    S = int(drv.comps[-1][0])
    if ended and S >= int(drv.consumed.value):
        return False
    rel = st.rel
    lag = None
    if getattr(plan, "at_round", None) is not None:
        lag = S - int(plan.at_round)
    old_rows = len(getattr(st.batch, "reqs", ()))
    st.plan, st.n_comps_seen = None, len(drv.comps)
    st.comps.append((S, plan.batch))
    n_sw = int(st.__dict__.get("_sw_logged", 0)) + 1
    st.__dict__["_sw_logged"] = n_sw
    if n_sw <= 16 or n_sw % 16 == 0:     # 230v7j: the cause could only be inferred from window counters -- one line per switch (throttled after 16)
        logger.info("%s SWITCH n=%d at_round=%s taken_at=%d lag_rounds=%s rows %d->%d consumed=%d next_round=%d comps=%s (S = the first round of the new composition as the ENGINE reported it)",
                    MARK, n_sw, getattr(plan, "at_round", None), S, lag, old_rows, len(getattr(plan.batch, "reqs", ())), int(drv.consumed.value),
                    int(drv.engine.next_round()) if getattr(drv, "engine", None) is not None else -1, [c[0] for c in st.comps][-3:])
    st.batch = plan.batch
    if getattr(plan, "left", None) != [] or getattr(plan, "joined", None):
        st.seat_ev = "leave"     # formhp-seatbundle-1108 Fix 1: the composition changed -- a seat event (read once by the next loop_step, if a request waits); v100-1224: the same rows are no seat event
    st.adopt = bool(getattr(plan, "adopt", False))   # the real worker's successor is a NEW batch object: the scheduler's running batch becomes it at the RUN's end
    st.__dict__.setdefault("adopt_hist", []).append(st.adopt)   # formhp-mergeassert-1108: restored by _end_unseen_switch when a LATER successor is reverted
    st.taken_join, st.plan_join = getattr(st, "plan_join", None), None
    left = getattr(plan, "left", None)
    if left is None:
        # review H1: a plan without ``left`` cannot say which rows left -- nothing is sealed (the open entries are released at the RUN's end, never early), named
        logger.error("%s DEFECT switch_plan_without_left (the worker's plan carries no 'left': no release is sealed at the switch)", MARK)
        left = ()
    if rel is not None:
        rel.seal(S - 1, only=left)   # review H1: ONLY the rows that left (their last round is S - 1); a row still in plan.batch stays open until its own row leaves / the RUN's end
    st.dead = {}
    st.__dict__["_skip_sig"] = None   # a new composition: its finished rows are judged afresh
    for i, r in enumerate(getattr(plan.batch, "reqs", ())):    # a row that finished while the plan was composed rides into the new program: retire it again
        # formhp-yarnstage-run-1108: so does a row that reached its crossing meanwhile (its release-list entry stays open until it leaves)
        if _finished(r) or getattr(r, "_rope_cross_due", False) is True:
            st.dead[i] = S
            drv.retire(i)
    st.leaves += len(getattr(plan, "left", ()))
    st.joins += len(getattr(plan, "joined", ()))
    _decodeown("leave", len(getattr(plan, "left", ())))
    _decodeown("join", len(getattr(plan, "joined", ())))
    _decodeown("switch")
    try:
        from flliper.srt.speculative import formhp_decodeown as _do

        _do.note_switch(None, lag)
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    return True


def _ndi_rows(ndi: Any) -> int:
    try:
        return int(ndi.new_seq_lens.shape[0])
    except Exception:  # noqa: BLE001
        return -1


def _abort_open(sched: Any, batches: Any, why: str, empty: bool = False) -> int:
    """Abort every unfinished request of the given batches (deduplicated) by name AND finish it in the same step (review A1' / A2'): ``finished_reason`` from the abort, the KV released
    WITHOUT a radix insert (the state of an aborted request is not trusted), the draft worker told, the output streamed -- through the release list while a RUN still has rows in flight.
    ``empty``: the (post-RUN) batch is filtered so no batch with rows and without ``spec_info`` is left for the next merge or decode. Never raises; returns how many were aborted."""
    seen, reqs = set(), []
    for b in batches:
        for req in (getattr(b, "reqs", ()) if b is not None else ()):
            if id(req) not in seen:
                seen.add(id(req))
                reqs.append(req)
    done = []
    wq_ids = None
    for req in reqs:
        try:
            if req.finished():
                continue
            if getattr(req, "req_pool_idx", 0) is None:
                # review yarnstage-run-1108 (3): a row retracted INSIDE this RUN (staged-YaRN crossing: KV released, stage + 1, re-queued) still
                # sits in an earlier composition's batch (comps[0] = the scheduler's running batch until the end). It holds nothing of the RUN
                # (its rounds were delivered before the retract ran) and waits for its re-prefill: never aborted / released a second time here
                if wq_ids is None:
                    wq_ids = {id(w) for w in (getattr(sched, "waiting_queue", None) or ())}
                if id(req) in wq_ids:
                    _decodeown("abort_skip_requeued")
                    continue
            req.set_finish_with_abort(why)
            req.update_finish_state()          # to_finish -> finished_reason
            if not req.finished():
                continue
            done.append(req)
            dw = getattr(sched, "draft_worker", None)
            if callable(getattr(dw, "note_request_finished", None)):
                dw.note_request_finished(rid=req.rid, natural_stop=False)
            prepare_release = getattr(getattr(sched, "model_worker", None), "prepare_for_kv_cache_release", None)
            tc = getattr(sched, "tree_cache", None)

            def _release(req=req, prepare_release=prepare_release, tc=tc):
                if callable(prepare_release):
                    prepare_release(req)
                if tc is not None:
                    from flliper.srt.mem_cache.common import release_kv_cache

                    release_kv_cache(req, tc, is_insert=False)

            from flliper.srt.speculative import formhp_decodeown as _fdo

            _deferred = _fdo.DEFER["list"]
            if _deferred is not None and _deferred.covers(req):
                _deferred.add(req, _release)       # rows still in flight on the card: released with the RUN's release list
            else:
                _release()
        except Exception as exc:  # noqa: BLE001 -- the abort path must not take the server down
            logger.error("%s DEFECT abort_open_failed rid=%s %s: %s", MARK, getattr(req, "rid", "?"), type(exc).__name__, exc)
    try:
        st = getattr(sched, "output_streamer", None)
        if done and st is not None:
            st.stream_output(done, False)
    except Exception as exc:  # noqa: BLE001
        logger.error("%s DEFECT abort_stream_failed %s: %s", MARK, type(exc).__name__, exc)
    if empty:
        for b in batches:
            try:
                if b is not None:
                    b.spec_info = None
                    n_before = len(getattr(b, "reqs", ()) or ())
                    b.filter_batch()
                    rr.clear_full_flag_on_shrink(b, n_before, "abort")   # formhp-fullflag-1108: the aborted rows' seats are free
            except Exception as exc:  # noqa: BLE001
                logger.error("%s DEFECT abort_filter_failed %s: %s", MARK, type(exc).__name__, exc)
    return len(done)


def _end_without_relay(sched: Any, batch: Any, end: Any) -> None:
    """formhp-mergeassert-1108 (review MITTEL): ``cxxrun_end`` relayed no draft input (an engine error, or a RUN whose gate declined round F before
    it counted: rounds = 0, almost always on new_request, i.e. right before a prefill). The batch's spec_info is still the one update_running_batch
    and the offer PREPARED (``nxt_kv_lens_cpu`` set); a run's relay would have replaced it. Left as it is, the next prefill's merge dies on
    ``DFlashDraftInputV2.merge_batch``'s assert (the same class as the unseen-switch revert of 230v7m).
      * error: DfRun.end only set the aborts (to_finish) -- they are finished in THIS step and the batch is emptied, as the relay_rows path does
        (the device state of the failing round is unknown, no further round of these rows);
      * no round ran: the offer's preparation is withdrawn (two attribute writes). prepare_for_decode only WRITES these fields (from the requests'
        kv_allocated_len, the high-water mark that keeps the reservation), and every decode prepares again before its forward.
    O(1) host work at a RUN end: no device read, no wait, nothing in the round path."""
    if batch is None:
        return
    if getattr(end, "error", None):
        _decodeown("end_error_aborted")
        _abort_open(sched, [batch], f"{MARK} engine error in a RUN round: {end.error}", empty=True)
        return
    si = getattr(batch, "spec_info", None)
    if si is not None and getattr(si, "nxt_kv_lens_cpu", None) is not None:
        si.nxt_kv_lens_cpu, si.nxt_kv_lens_sum = None, None
        _decodeown("end_no_round_unprepared")


def _relay_end(sched: Any, batch: Any, ndi: Any) -> Any:
    """The last RUN round's draft input goes through the scheduler's relay -- for the batch the OUTPUTS belong to (230v7j: the scheduler's own batch had one row, the run state's two; the relay's
    stash then raised a shape error and killed the scheduler). The draft input names its batch (``formhp_relay_batch``, set by DfRun.end from the run state): a different one is a named DEFECT
    and the relay follows the outputs; if even that does not fit the rows of the draft input the relay is NOT run (DEFECT relay_rows, the error is raised for the owner: a wrong token is worse
    than a loud stop). Returns the batch that was relayed (the caller adopts it as the running batch)."""
    relay = getattr(sched, "_relay_forward_payload", None)
    own = getattr(ndi, "formhp_relay_batch", None)
    if own is not None and own is not batch:
        _decodeown("relay_batch_mismatch")
        logger.error("%s DEFECT relay_batch_mismatch rows %d vs %d (the scheduler's batch is not the composition the outputs belong to: the relay follows the outputs' batch)", MARK,
                     len(getattr(batch, "reqs", ())), len(getattr(own, "reqs", ())))
        batch = own
        if getattr(sched, "running_batch", None) is not None:
            sched.running_batch = batch
    fi = batch.req_pool_indices
    n_out = _ndi_rows(ndi)
    if n_out >= 0 and int(getattr(fi, "shape", [n_out])[0]) != n_out:
        # review A1: no relay and NO raise (a raise kills the server): the open requests of the batch are aborted by name (as DfRun does for an engine error), the draft input is dropped,
        # the server stays up. Only reachable if the run state is inconsistent in itself (te rows != batch rows): a new bug, loud.
        _decodeown("relay_rows")
        logger.error("%s DEFECT relay_rows batch=%d draft_input=%d (no relay: a draft input of another row count would be written over this batch's FutureMap rows; the batch's open requests "
                     "are aborted by name)", MARK, int(fi.shape[0]), n_out)
        _abort_open(sched, [batch], f"{MARK} relay_rows: the RUN's last draft input has {n_out} rows, the batch {int(fi.shape[0])}", empty=True)   # review A1': finished in THIS step, the batch emptied
        return batch
    if callable(relay):
        relay(fi, _relay_result(ndi))
    batch.spec_info = ndi
    ndi.future_indices = fi
    return batch


def _survivors_near_end(st: Any, drv: Any) -> bool:
    """True when EVERY row of the running batch that has not finished is within 2 x (lag + 3) tokens of its max_new_tokens (O(rows), only evaluated when a row has left and a switch would be asked)."""
    try:
        lag = int(getattr(drv, "lag", 2))
        left = 2 * (lag + 3)
        n = 0
        for i, r in enumerate(getattr(st.batch, "reqs", ())):
            if i in st.dead or _finished(r):
                continue
            mx = getattr(getattr(r, "sampling_params", None), "max_new_tokens", None)
            if mx is None or int(mx) - len(getattr(r, "output_ids", ()) or ()) > left:
                return False
            n += 1
        return n > 0
    except Exception:  # noqa: BLE001
        return False


def _end_unseen_switch(sched: Any, st: "SchedRun", end: Any) -> None:
    """The RUN ended while a switch was asked / reported but its successor never ran a round: no composition (review H-A). The batch stays the previous composition's, the prepared
    join goes back to the head of the queue (it was taken at the ask; its KV reservation stays with it), counted and named."""
    nxt = int(getattr(end, "next_round", 0))
    join = None
    revert = False      # formhp-mergeassert-1108 review: branch B (a registered successor reverted) apart from branch A (asked, never reported)
    if st.plan is not None:
        join, st.plan = getattr(st, "plan_join", None), None
        st.plan_join = None
    elif len(st.comps) > 1 and int(st.comps[-1][0]) >= nxt:
        st.comps.pop()
        hist = st.__dict__.get("adopt_hist") or []
        if len(hist) >= len(st.comps):
            hist.pop()                                 # the reverted successor's flag
        st.batch = st.comps[-1][1]
        # formhp-mergeassert-1108 (230v7m, AssertionError in DFlashDraftInputV2.merge_batch): the composition that is current again keeps the
        # adopt flag it was registered with. Only the RUN's start batch (comps[0]) is not adopted; a successor that ran rounds (a switch EARLIER in this
        # RUN, a NEW batch object) still is -- forcing False left the scheduler's running batch on the start batch: its spec_info prepared by the offer
        # (nxt_kv_lens_cpu set, never replaced by a relay -- the relay went to the successor) and its rows that had left; the next prefill's merge hit
        # the assert. Host bookkeeping only (a list pop, a bool): no device read, no wait, nothing in the round path.
        if len(st.comps) > 1:
            st.adopt = bool(hist[len(st.comps) - 2]) if len(hist) >= len(st.comps) - 1 else True
        else:
            st.adopt = False
        join = getattr(st, "taken_join", None)
        st.taken_join = None
        revert = True
    else:
        return
    _decodeown("switch_unseen")
    if revert and st.adopt:
        _decodeown("switch_unseen_revert_keeps_successor")   # formhp-mergeassert-1108: a REVERT (branch B) landed on an earlier successor (adopted at the end), not on the start batch
    if join is not None:
        q = sched.__dict__.setdefault("_cxxrun_join_q", collections.deque())
        q.appendleft(join)
    logger.info("%s switch unseen at the RUN's end (next_round %d, end %s/%s events=%s row=%s): the successor never ran a round -- batch stays the previous composition's%s "
                "(revert=%d comps=%d adopt=%s: revert = a registered successor was taken back, 0 = the asked switch was never reported; adopt = the scheduler's running batch "
                "becomes that composition at the end; formhp-mergeassert-1108)", MARK, nxt,
                getattr(end, "status", "-"), getattr(end, "why", "-"), ",".join(sorted(getattr(end, "events", None) or ())) or "-", getattr(end, "why_row", "-"),
                ", the join is queued again" if join is not None else "", int(revert), len(st.comps), bool(st.adopt))


def _leave_step(sched: Any, st: "SchedRun", drv: Any) -> None:
    """S-E1 B2/B3/B4, once per scheduler iteration while the RUN goes on: run the due releases (the card completed the row's last round), take a switch
    the engine reported, and ask for the next one -- finished rows leave, a prepared request (``sched._cxxrun_join_q``, filled by the builder; S-E2)
    joins. The successor program is composed and installed by the WORKER (``cxxrun_switch``: a new batch object, never the old one -- the consumer
    still maps the rounds before the switch to it); a refusal is named and counted and a finished row then ends the RUN as before."""
    rel = st.rel
    if rel is not None:
        rel.due(int(drv.consumed.value) - 1)
    if st.plan is not None:
        _take_switch(st, drv)
        return
    if len(st.comps) > 1 and int(drv.consumed.value) <= int(st.comps[-1][0]):
        # review A1 (MITTEL-1): the registered successor has not run its first round for the consumer yet (``_activate`` happens on the first consumed round >= S), so
        # DfRun still sits in the previous composition: composing the NEXT switch now would be refused (switch_no_run) and end the RUN for nothing. O(1), no work.
        return
    q = sched.__dict__.get("_cxxrun_join_q")
    join = q[0] if q else None
    further = False
    if not st.dead and join is None:
        # v100-1224: nobody leaves, nobody comes -- but a row is about to end the RUN at its second checkpoint: a switch to the same rows carries it on (once a composition: a refusal leaves the end as it was)
        due = getattr(st.worker, "cxxrun_bounds_due", None)
        if due is None or st.__dict__.get("_bounds_refused") is st.batch or not due(st.batch):
            return
        further = True
    reqs = getattr(st.batch, "reqs", ())
    if join is None and len(st.dead) >= len(reqs):
        return                                    # every row finished: the RUN ends (finish / all_retired)
    if join is None:
        _sk = tuple(sorted(st.dead))
        if st.__dict__.get("_skip_sig") == _sk:
            return                                   # review A2: the same set of finished rows was judged near-end already (the survivors' remainder only shrinks): no O(rows) pass again
        if _survivors_near_end(st, drv):
            # 230v7k: every surviving row ends within ~lag + 3 rounds anyway -- composing a switch (1,5 ms of this thread) would only be an unseen switch; the RUN ends by itself (all_retired)
            st.__dict__["_skip_sig"] = _sk
            _decodeown("switch_skipped_near_end")
            return
    sig = (tuple(sorted(st.dead)), id(join))
    last = getattr(st, "refuse_last", None)
    if last is not None and last[0] == sig and time.monotonic() - last[1] < 0.25 and join is not None:
        return      # S-E1 step 2: the same refused ask (named once): not again every loop iteration -- a changed ask, or 0.25 s, is asked afresh
    with _forward_ctx(sched):    # the successor batch's filter / merge kernels and the joined request's reservation run on the forward stream the engine waits (order event)
        plan = st.worker.cxxrun_switch(st.batch, sorted(st.dead), join)
    if isinstance(plan, str):
        st.refuse_last = (sig, time.monotonic())
        st.leave_refused[plan] = st.leave_refused.get(plan, 0) + 1
        _decodeown("leave_refused:" + plan.split(":")[0])
        if st.leave_refused[plan] == 1:
            logger.info("%s LEAVE refused by=%s (the RUN ends for the finished row as before%s)", MARK, plan, "; the prepared join stays queued" if join is not None else "")
        if further:
            st.__dict__["_bounds_refused"] = st.batch
        elif join is None:
            drv.request("finish")
        return
    at_round = None
    if getattr(plan, "at_round", None) is not None:
        # review M1: the bound the plan was composed against is the one of round ``at_round`` (S_est); the engine kept running meanwhile -- the switch takes the first round
        # >= max(S_est, next + 2) and the template's mapper bound is corrected by the rounds that passed since (rounds in flight booked their share)
        at_round = max(int(plan.at_round), int(drv.engine.next_round()) + 2)
        shift = at_round - int(plan.at_round)
        tm = getattr(plan, "template", None)
        if tm is not None and shift > 0:
            tm.mapper_lb = int(tm.mapper_lb) - shift * int(getattr(plan, "per_old", 0))
    asked = drv.switch(plan.pid, plan.rows, at_round=at_round, keep=getattr(plan, "keep", None), order=bool(getattr(plan, "order", False)))
    if asked is None:
        st.leave_refused["switch_busy"] = st.leave_refused.get("switch_busy", 0) + 1
        if join is None and not further:
            drv.request("finish")
        return
    if further:
        _decodeown("bounds_fresh")
    if join is not None and q:
        q.popleft()
    st.plan = plan
    st.plan_join = join       # review H-A: put back at the queue's head when the RUN ends before the engine reports the switch


def _decodeown_idle(ms: float) -> None:
    try:
        from flliper.srt.speculative import formhp_decodeown as _do

        _do.note_idle(ms)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _decodeown(name: str, n: int = 1) -> None:
    try:
        from flliper.srt.speculative import formhp_decodeown as _do

        _do.note(name, n)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _gap_open(sched: Any, drv: Any, end: Any, t_end_done: int, batch: Any = None) -> Optional[Dict[str, Any]]:
    """§37: the stamps of a RUN end for its RUNGAP sample (None when the driver kept none)."""
    et = getattr(drv, "end_t", None)
    if not et:
        return None
    ev = list(getattr(end, "events", None) or ())
    why = str(getattr(end, "why", "-"))
    if why == "boundary" and ev:
        why = "+".join(sorted(ev))
    return {"why": why, "t0": int(et[0]), "t1": int(et[1]), "t2": int(t_end_done), "t3": time.monotonic_ns(),
            "fct": getattr(sched, "forward_ct", None), "bs": int(getattr(drv, "rows", 0) or 0),
            "rids": frozenset(getattr(r, "rid", None) for r in (getattr(batch, "reqs", None) or ())) - {None}}


class RunGap:
    """§37 FORMHP-CXXRUN RUNGAP (230do py-spy: 18 % of the MainThread samples in ``RunDriver._end``'s wait for the last issued round; the card is
    busy then -- it idles AFTER: the end's processing, the scheduler pass, the next offer and start). Per RUN end -> next RUN start (no forward
    between them; a forward between them (a prefill, a fallback round) is counted apart, ``with_forward``): drain = end seen -> last round published (the card still works),
    end = the rest of ``_end`` (consume, gate clear), proc = ``cxxrun_end`` + relay, pass = the scheduler iteration up to the offer (input,
    pass, batch build), start = offer + engine start; idle = drained -> started (the card has no round of this batch). p50 / p90 per window and
    the idle p50 per end reason; one line every ``EVERY`` samples."""

    EVERY = 64

    def __init__(self) -> None:
        self.rows: List[Tuple[str, float, float, float, float, float]] = []
        # §75: per row (aligned with ``rows``): the offer's own ms (the start_ms part before driver.start) and the scheduler pass's named spans (ms)
        self.ex: List[Tuple[float, Dict[str, float]]] = []
        self.with_forward = 0
        self.lines = 0

    def close(self, g: Dict[str, Any], t_offer: int, t_started: int, fct: Any) -> None:
        if g.get("fct") is not None and fct is not None and int(fct) != int(g["fct"]):
            self.with_forward += 1  # a forward ran between the end and this start (prefill-first): not a RUN-switch gap
            rr.HOSTIDLE.note_lost()  # review s41-s45 M1: its idle never reaches the HOSTIDLE number -- counted (windows_lost)
            return
        ms = lambda a, b: max(0, int(b) - int(a)) / 1e6  # noqa: E731
        self.rows.append((str(g["why"]), ms(g["t0"], g["t1"]), ms(g["t1"], g["t2"]), ms(g["t2"], g["t3"]), ms(g["t3"], t_offer),
                          ms(t_offer, t_started)))
        self.ex.append((ms(t_offer, g["t_off"]) if g.get("t_off") else 0.0, dict(g.get("spans") or {})))
        _decodeown_idle(ms(g["t1"], t_started))   # S-E1: the merge gate's number (host idle ms per minute), FE decodeown
        rr.HOSTIDLE.gap(int(g.get("bs", 0) or 0), ms(g["t1"], t_started))  # §41: the switch's idle (end + proc + pass + start) per bs
        if len(self.rows) >= self.EVERY:
            self.emit()

    #: §75: the scheduler pass's top-level marks (``formhp_roundgap`` spans, nested ``s_*`` parts of ``sched`` apart)
    PASS_TOP = ("lane", "ext", "war", "side", "sched", "post")

    def emit(self) -> Optional[str]:
        rows, self.rows = self.rows, []
        ex, self.ex = self.ex, []
        if not rows:
            return None

        def pq(xs: List[float]) -> str:
            v = sorted(xs)
            return f"{v[len(v) // 2]:.2f}/{v[min(len(v) - 1, int(0.9 * len(v)))]:.2f}"

        idle = [r[2] + r[3] + r[4] + r[5] for r in rows]
        by: Dict[str, List[float]] = {}
        for r, i in zip(rows, idle):
            by.setdefault(r[0], []).append(i)
        by_s = ",".join(f"{k}:{len(v)}/{sorted(v)[len(v) // 2]:.2f}" for k, v in sorted(by.items(), key=lambda kv: -len(kv[1])))
        pass_by: Dict[str, List[float]] = {}
        for r in rows:
            pass_by.setdefault(r[0], []).append(r[4])
        pass_why = ",".join(f"{k}:{sorted(v)[len(v) // 2]:.2f}" for k, v in sorted(pass_by.items(), key=lambda kv: -len(kv[1])))
        have = [(r, e) for r, e in zip(rows, ex) if e[1]]
        names: Dict[str, List[float]] = {}
        for r, (_o, sp) in have:
            tops = 0.0
            for k, v in sp.items():
                if k in self.PASS_TOP or k.startswith("s_"):
                    names.setdefault(k, []).append(v)
                    if k in self.PASS_TOP:
                        tops += v
            names.setdefault("other", []).append(max(0.0, r[4] - tops))   # the pass minus its named top-level marks (loop_step's tail, the hooks between the marks)
            if "s_admit" in sp and any(k.startswith("s_admit_") for k in sp):
                # §79: the admission less its marks (the gates before the first mark, the tail after the last, an early return)
                names.setdefault("s_admit_rest", []).append(max(0.0, sp["s_admit"] - sum(v for k, v in sp.items() if k.startswith("s_admit_"))))
        split = ",".join(f"{k}:{pq(v)}" for k, v in sorted(names.items(), key=lambda kv: -sorted(kv[1])[len(kv[1]) // 2])) or "-"
        line = (f"{MARK} RUNGAP n={len(rows)} with_forward={self.with_forward} idle_ms={pq(idle)} drain_ms={pq([r[1] for r in rows])} "
                f"end_ms={pq([r[2] for r in rows])} proc_ms={pq([r[3] for r in rows])} pass_ms={pq([r[4] for r in rows])} "
                f"start_ms={pq([r[5] for r in rows])} offer_ms={pq([e[0] for e in ex])} by_why={by_s} pass_by_why={pass_why} "
                f"pass_split[n={len(have)}]={split} (§37: RUN end -> next RUN start without a forward between, p50/p90; idle = "
                "last round published -> next RUN started = end + proc + pass + start, the card has no round of the batch; drain = end seen "
                "-> last round published, the card still works; by_why = reason:n/idle p50; §75: offer_ms = the part of start_ms before driver.start "
                "(the worker's offer: refusals, program composition, KV reservation), pass_by_why = reason:pass p50, pass_split = the scheduler pass "
                "by its marks (lane / ext / war / side / sched [with its s_pre s_tick s_merge s_ticks s_admit s_decode] / post / other = the rest; §79: s_admit_* = the admission by its marks -- prio = the priority/match, "
                "l2lost, order = head order + park + skip-first, bundle = pf_bundle_hold, fit_fc / fit_decide / fit = chunk_fit_width (forecasts / ChunkFit.decide / the room + converge), adder = adder setup, loop = the adder loop over the queue (an empty one returns after it), accept = the admitted set's checks, "
                "batch = ScheduleBatch.init_new + prepare_for_extend; s_admit_rest = s_admit less the marks), p50/p90)")
        self.with_forward = 0
        self.lines += 1
        logger.info("%s", line)
        try:   # formhp-pyshare-1109: FE card-wait-python books the window's switch idle by the SAME numbers the line prints (merge_tor's end_<why> / pass)
            _pys.note_rungap(by, pass_by)
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        try:
            self._emit_why(rows, ex)
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        return line

    def _emit_why(self, rows: List[Tuple[str, float, float, float, float, float]], ex: List[Tuple[float, Dict[str, float]]]) -> Optional[str]:
        """S-E1 M-b: the scheduler pass by its marks PER END REASON (RUNGAP's pass_split is per window).
        One line per RUNGAP window: why:n[pass p50: mark p50,...] with the five largest marks of that reason -- it says which part of the 86-140 ms of a
        new_request / grant / stop_id end is admission (s_admit*), the round tick (s_tick), the decode update (s_decode) or the rest (other)."""
        groups: Dict[str, List[Tuple[float, Dict[str, float]]]] = {}
        for r, (_o, sp) in zip(rows, ex):
            if sp:
                groups.setdefault(r[0], []).append((r[4], sp))
        if not groups:
            return None
        parts = []
        for why, items in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            names: Dict[str, List[float]] = {}
            for pas, sp in items:
                tops = 0.0
                for k, v in sp.items():
                    if k in self.PASS_TOP or k.startswith("s_"):
                        names.setdefault(k, []).append(v)
                        if k in self.PASS_TOP:
                            tops += v
                names.setdefault("other", []).append(max(0.0, pas - tops))
            med = lambda xs: sorted(xs)[len(xs) // 2]  # noqa: E731
            top = sorted(((med(v), k) for k, v in names.items()), reverse=True)[:5]
            parts.append(f"{'grant=stock_empty' if why == 'grant' else why}:{len(items)}[pass={med([i[0] for i in items]):.1f} " + ",".join(f"{k}={m:.1f}" for m, k in top) + "]")
        line = f"{MARK} RUNGAP-WHY {' '.join(parts)} (S-E1 M-b: per end reason n[pass p50 ms, its five largest marks p50]; marks as RUNGAP pass_split)"
        logger.info("%s", line)
        return line


def note_recv(sched: Any, dt_s: float) -> None:
    """Review B1 instrument: the time ``recv_requests`` took inside a RUN (the TP broadcast = how long this rank waited for the others) -> ``blocked_recv_ms`` of the
    runwake line and of the timeout finding. Two int adds; never raises."""
    try:
        rw = _runwake._RW[0]
        if rw is not None:
            rw.note_recv(int(dt_s * 1e9))
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def park(sched: Any) -> None:
    """formhp-runwake-1109: called by ``Scheduler.event_loop_overlap`` right after the (due) side hand-over of an iteration :func:`loop_step` kept (True): the
    scheduler thread sleeps until the next EVENT -- no tick. One dict read when nothing is to wait for."""
    st = sched.__dict__.get("_cxxrun")
    if st is None or not st.park:
        return
    st.park = False
    drv = st.driver
    if drv is not None and st.active():
        _idle_wait(st, drv, sched)


def _idle_wait(st: "SchedRun", drv: Any, sched: Any = None) -> None:
    """formhp-runwake-1109 (replaces §36's 2 ms tick -- 230dn bs6: ~17 iterations
    a round): the scheduler thread of a RUN sleeps in the process's poller (:mod:`flliper.srt.formhp_runwake`: the engine's eventfd, the intake sockets, the
    bell, the TP doorbell, ONE long safety timeout counted as a finding). A driver without the engine's wake fd (tests) or a platform without eventfd
    leaves the loop as it was before §36 -- counted (``idle_nowake``), named once. The §48 pause words only decide whether the wait is needed: a round
    that waits at its pause with every earlier round consumed is served at once (no wait)."""
    if not getattr(drv, "wake_capable", False):
        st.idle_nowake += 1
        if st.idle_nowake == 1 and not _SAID.get("runwake_nowake"):
            _SAID["runwake_nowake"] = True
            logger.info("%s RUNWAKE no wait: the driver has no engine wake fd (a test driver / eventfd missing) -- idle iterations poll as before §36", MARK)
        return
    word = _pause_word(drv)
    if word == "now":
        # a round waits at its pause and every round before it is consumed -- the boundary is served at once, no wait
        st.idle_pause_skips += 1
        return
    if word == "inflight":
        st.idle_pause_inflight += 1   # the rounds before the paused one publish first: the engine's pause loop writes the wake fd for each of them
    elif word is not None:
        st.idle_pause_waits += 1      # a pause is requested and every round before it consumed: the engine's ``at`` store writes the wake fd
    rw = _runwake.get()
    if not rw.attached and not rw.attach(sched):
        st.idle_nowake += 1
        return
    t0 = time.monotonic_ns()
    at = int(getattr(getattr(drv, "pause", None), "at", 0) or 0)   # review B1: this rank's engine waits at a pause -> every wake rings the peers
    rw.wait(ring_extra=bool(at), at=at)
    dt = time.monotonic_ns() - t0
    st.idle_waits += 1
    st.idle_wait_ns += dt
    rw.note_sched(st.iters, st.rounds)
    _dstep.note_idle_wait(dt)  # §38: DSTEP keeps the deliberate wait apart from GIL / device blocking (blocked_ms)


def _runwake_str(st: "SchedRun") -> str:
    try:
        rw = _runwake.get()
        return rw.line() + f" idle_iters={st.idle_iters} idle_nowake={st.idle_nowake}" if rw.attached else f"runwake=off idle_nowake={st.idle_nowake}"
    except Exception:  # noqa: BLE001 -- an instrument
        return "-"


def _pause_word(drv: Any) -> Any:
    """§48b: what an idle iteration waits on with the round-boundary pause (``formhp_rl_host_pause``: the first round >= req clears req, sets
    at = round + 1 and waits until resume >= round + 1; ``resume_pause`` clears at): "now" = a round waits at its pause (serve the boundary,
    no wait); (address of ``at``, 1) = a pause is requested and every round before it is consumed (its seq word comes only after the resume:
    wait until the engine reaches the pause); None = no pause in the way (the next round's seq word)."""
    p = getattr(drv, "pause", None)
    if p is None:
        return None
    try:
        req, at = int(p.req), int(p.at)
        if at:
            # §48c (230dy: idle_pause_skips 227402, idle_pause_waits 0, sched CPU 10.6 ms a round against 6.9 on 230dw): the engine REACHED the
            # pause (at = paused round + 1) as soon as it issued every round before it -- with lag rounds still on the card. The boundary is
            # servable only once those are consumed (loop_step: consumed >= paused round); until then the next seq word is what to wait for,
            # not "now" (which spun the idle loop for the whole in-flight time, up to lag x a round per pause)
            if int(drv.consumed.value) >= at - 1:
                return "now"
            return "inflight"
        if req and int(drv.consumed.value) >= req:
            return (ctypes.addressof(p) + type(p).at.offset, 1)
    except Exception:  # noqa: BLE001 -- unreadable: the seq word, as before §48
        return None
    return None


def round_side_due(sched: Any) -> bool:
    """§36: the round side's hand-over (``formhp_round_side.round_boundary``: build + publish the boundary state, apply the finished results)
    runs after an iteration that consumed a round or served a boundary -- between two rounds, as its contract says -- not per idle iteration."""
    st = sched.__dict__.get("_cxxrun")
    return st is None or bool(getattr(st, "side_due", True))


def _full_branch(sched: Any, st: "SchedRun", drv: Any, sig: Any, rb: Any) -> None:
    """Every seat taken (the old block's elif chain, unchanged; formhp-seatbundle-1108: ``rb`` = the batch the keys read -- the RUN's composition in the
    seat-event mode, None = ``sched.running_batch`` as before)."""
    if full_hold_on() and newreq_reeval_s() > 0 and _full_round(sched, st, rb) is True:
        # §69: every seat taken -- no pass can admit, so the waiting set's changes and the 0.5 s re-ask end nothing; the held round's work
        # ran inside the RUN (_full_round). The §28b rule is only counted (newreq_avoided: the ends it would have made), and one slow
        # safety end per FULL_REEVAL_S gives the pass's room levers (round_tick: KV-elastic, chunk-room give-back, swap idle tick) a pass
        now = time.monotonic()
        if sig != st.nr_sig or now - st.nr_t >= newreq_reeval_s():
            why = "sig" if sig != st.nr_sig else "reeval"
            st.nr_avoided[why] = st.nr_avoided.get(why, 0) + 1
            st.nr_sig, st.nr_t = sig, now   # as if the end had happened: the next would-be end is counted from here
        if st.full_t0 is None:
            st.full_t0 = st.full_look = now
            st.full_key = (_room_key(sched) if rb is None else _room_key(sched, rb))
        lim = full_reeval_s()
        if lim > 0 and now - st.full_look >= lim:
            # §72 (230ed: 65 of 94 new_request ends were this safety end, and with every seat taken it admits nobody): the end is for a pass that
            # could price something differently -- the room gate's state key (running set, chunk, admission limiter seats, mapped KV stage: what
            # DQH's verdict reads) changed since the hold began; unchanged, the interval re-arms (counted: full_skipped). A hard bound
            # (FULL_REEVAL_HARD_S, default 30 s) keeps the pass's own cadence for what the key does not see (queue timeouts, levers that move
            # without a state change).
            hard = full_reeval_hard_s()
            if st.full_key is None or (_room_key(sched) if rb is None else _room_key(sched, rb)) != st.full_key or (hard > 0 and now - st.full_t0 >= hard):
                _ask(st, drv, "full_reeval")
            else:
                st.full_skipped += 1
                st.full_look = now
    elif sig != st.nr_sig or time.monotonic() - st.nr_t >= newreq_reeval_s():
        _ask(st, drv, "sig" if sig != st.nr_sig else "reeval")
    else:
        st.nr_skipped += 1


def end_drop_dead_on() -> bool:
    """formhp-zulassung-1109 F1 ``FLLIPER_FORMHP_END_DROP_DEAD`` (default on): the RUN end takes its dead rows out of the batch before the admission pass (0 = update_running_batch does it
    after the pass, as before)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_END_DROP_DEAD.get())
    except Exception:  # noqa: BLE001 -- env layer not up: the variable itself
        raw = str(os.environ.get("FLLIPER_FORMHP_END_DROP_DEAD", "") or "").strip().lower()
        return True if not raw else raw not in ("0", "false", "off", "no")


def _end_dead_judge(st: "SchedRun") -> None:
    """formhp-zulassung-1109 F3 (try_start): the start after an end that took dead rows out beside a waiting queue -- a forward between that end and this start = the pass admitted
    (prefill-first), counted in ``end_dead`` field 3 (``switch_clean`` = no forward since the end). No gap record (an end without stamps): not judged."""
    if st.end_dead_pend:
        st.end_dead_pend = False
        if st.gap is not None and not bool(getattr(st.driver, "switch_clean", False)):
            st.end_dead_fwd += 1


def _end_drop_dead(sched: Any, st: "SchedRun", batch: Any, end: Any) -> None:
    """formhp-zulassung-1109 F1 (zulassung-freie-sitze-1109.md D1; vLLM v1 ``update_from_output`` frees a finished request before the next ``schedule()``): the RUN's end takes the rows
    that finished in the RUN out of the batch that is (or becomes) ``sched.running_batch``, BEFORE the admission pass. Without it the pass counted the dead rows' seats as taken
    (the latched ``batch_is_full``, ``running_bs`` with dead rows -> gate=batch_full_or_empty_queue / no_allocatable_reqs), declined, and ``update_running_batch`` filtered them right
    after; the next RUN asked nothing (no forward since the end: ``switch_clean``) and the head waited for a foreign event (125 of 205 armed RUNs in the 22:12-22:30 log).
    The same ``filter_batch`` that ``update_running_batch`` runs (spec_info / future_indices filtered with it) and its ``batch_is_full`` rule (``clear_full_flag_on_shrink``, site
    "end") -- moved in front of the pass, no work added: between the RUN's end and the filter of the pass no forward runs, the dead rows' KV is released already (``_leave_close``
    ran before ``cxxrun_end``). Called after the relay (the draft input is rebound to the relayed rows first); an error end emptied the batch in ``_end_without_relay``. O(rows),
    once per RUN end -- nothing in a round."""
    if batch is None or getattr(end, "error", None) or not end_drop_dead_on():
        return
    reqs = getattr(batch, "reqs", None)
    if not reqs or not callable(getattr(batch, "filter_batch", None)) or not any(_finished(r) for r in reqs):
        return      # (a ScheduleBatch always has filter_batch; a stand-in without one -- a test double of an older harness -- has nothing to filter)
    n_before = len(reqs)
    try:
        batch.filter_batch()
    except Exception as exc:  # noqa: BLE001 -- named, then re-raised: a half-filtered batch must not run on (update_running_batch's own filter would have raised the same)
        logger.error("%s DEFECT end_filter_failed rows=%d %s: %s", MARK, n_before, type(exc).__name__, exc)
        raise
    rr.clear_full_flag_on_shrink(batch, n_before, "end")   # formhp-fullflag-1108: the freed seats (update_running_batch's ``batch_size() < initial_bs`` rule)
    st.end_dead += 1
    _decodeown("end_dead_dropped", n_before - len(getattr(batch, "reqs", ()) or ()))
    if getattr(sched, "waiting_queue", None):
        st.end_dead_q += 1
        st.end_dead_pend = True      # the next start judges: did a forward (the pass that seated the head) run between this end and it
        _pce_seat_free()             # F3: the freed seat + a waiting head -- the seat-free stamp of the phase-choice instrument (an event)


def _pce_seat_free() -> None:
    """formhp-zulassung-1109 F3: the seat-free stamp of the phase-choice instrument (``formhp_phase_choice_effect.note_seat_free``): a seat is free and a head waits. At an event
    only; one dict check; never raises."""
    try:
        from flliper.srt import formhp_phase_choice_effect as _pce

        _pce.note_seat_free()
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def seat_events_on() -> bool:
    """formhp-seatbundle-1108 Fix 1 ``FLLIPER_FORMHP_CXXRUN_SEAT_EVENTS`` (default on): the seat on the composition, read at events only (0 = per round as before)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_CXXRUN_SEAT_EVENTS.get())
    except Exception:  # noqa: BLE001 -- env layer not up: the variable itself
        raw = str(os.environ.get("FLLIPER_FORMHP_CXXRUN_SEAT_EVENTS", "") or "").strip().lower()
        return True if not raw else raw not in ("0", "false", "off", "no")


def land_events_on() -> bool:
    """review A-1 ``FLLIPER_FORMHP_CXXRUN_LAND_EVENTS`` (default on): a landing / an ack asks an armed RUN's end (0 = the refused queue waits for the next
    leave / arrival / the grant end, the 19c4a681e behaviour)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_CXXRUN_LAND_EVENTS.get())
    except Exception:  # noqa: BLE001 -- env layer not up: the variable itself
        raw = str(os.environ.get("FLLIPER_FORMHP_CXXRUN_LAND_EVENTS", "") or "").strip().lower()
        return True if not raw else raw not in ("0", "false", "off", "no")


def seats_bell_on() -> bool:
    """formhp-zulassung-1109 F2 ``FLLIPER_FORMHP_SEATS_BELL`` (default on): a RUN that read its seats as full while a seat map was in flight arms the bell for that map's end."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_SEATS_BELL.get())
    except Exception:  # noqa: BLE001 -- env layer not up: the variable itself
        raw = str(os.environ.get("FLLIPER_FORMHP_SEATS_BELL", "") or "").strip().lower()
        return True if not raw else raw not in ("0", "false", "off", "no")


def _seats_take_mark() -> bool:
    """formhp-zulassung-1109 A1: take the 'a seat map ended and no pass read it' mark (True once; the bell's lock orders it against ``note_landing``). A plain read while it is clear."""
    if not _LAND_SEATS["rung"]:
        return False
    with _LAND_LOCK:
        if not _LAND_SEATS["rung"]:
            return False
        _LAND_SEATS["rung"] = False
    return True


def _pce_seat_full() -> None:
    """formhp-zulassung-1109 N1: a seat read found every seat taken -- the phase-choice instrument's seat-free stamp is void. At an event only; never raises."""
    try:
        from flliper.srt import formhp_phase_choice_effect as _pce

        _pce.note_seat_full()
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _seats_waiter_due() -> bool:
    """qwen-sitzraum-1223: ``formhp_seats.waiter_due`` without an import (O(1), one attribute read while nobody waits for a refused seat)."""
    m = sys.modules.get("flliper.srt.formhp_seats")
    try:
        return bool(m is not None and m.waiter_due())
    except Exception:  # noqa: BLE001 -- unreadable: the run goes on as before
        return False


def _seats_wait_pending() -> bool:
    """formhp-zulassung-1109 F2: the head waits for a seat EVENT -- a seat MAP job in flight, or a refused ask nothing re-opened yet (``SeatRuntime.seat_wait_pending``; O(1), a module
    lookup, no import)."""
    try:
        m = sys.modules.get("flliper.srt.formhp_seats")
        return bool(m is not None and m.seat_wait_pending())
    except Exception:  # noqa: BLE001 -- unreadable: no seats arm (the §69 hold and the hard limit as before)
        return False


_SEATS_READ_FAILS = [0]


def _seats_read() -> bool:
    """``formhp_seats.read_in_run`` without an import. A few attribute reads while the page thread has finished nothing. A failure is named as in the round tick, and the RUN goes on."""
    m = sys.modules.get("flliper.srt.formhp_seats")
    try:
        return bool(m is not None and m.read_in_run())
    except Exception as exc:  # noqa: BLE001
        if type(exc).__name__ == "SeatsFallbackFailed":
            raise                                       # (a hard stop there as well)
        _SEATS_READ_FAILS[0] += 1
        if _SEATS_READ_FAILS[0] <= 8 or _SEATS_READ_FAILS[0] % 1024 == 0:
            logger.warning("FORMHP-SEATS read beside a RUN failed (n=%d): %s: %s", _SEATS_READ_FAILS[0], type(exc).__name__, exc)
        return False


def _land_mode(st: "SchedRun") -> bool:
    m = st.land_mode
    if m is None:          # a state that did not pass try_start (read once, then held)
        m = st.land_mode = land_events_on()
    return bool(m)


def start_refused_on() -> bool:
    """formhp-startrefused-1110 ``FLLIPER_FORMHP_START_REFUSED_HOLD`` (default on; 0 = every restart after a forward-less pass is a start event as before)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_START_REFUSED_HOLD.get())
    except Exception:  # noqa: BLE001 -- env layer not up: the variable itself
        raw = str(os.environ.get("FLLIPER_FORMHP_START_REFUSED_HOLD", "") or "").strip().lower()
        return True if not raw else raw not in ("0", "false", "off", "no")


def _pass_changed_nothing(sched: Any, st: "SchedRun", batch: Any) -> bool:
    """formhp-startrefused-1110: True = the pass between the last RUN end (a "new_request" ask) and this start admitted nobody and changed no row: the waiting
    queue (count, head, tail) and the running rows are those the RUN ended with. The restart then makes no start event (the situation was refused; a leave, an
    arrival or a landing asks again). One tuple compare per RUN start; never raises."""
    es, st.end_state = st.end_state, None
    if es is None or es[0] is None or not st.ev_mode or not start_refused_on():
        return False
    # P1-C (review 1111): a deferral ONLY because the head's prefix is loading is NOT a refusal -- the
    # load is progressing beside the decode, the situation changed. The restart makes a start event (polls the load).
    _pl = sys.modules.get("flliper.srt.formhp_preload")
    if _pl is not None and _pl.head_loading(sched):
        return False
    try:
        cur = (_queue_sig(getattr(sched, "waiting_queue", None)), tuple(getattr(r, "rid", None) for r in (getattr(batch, "reqs", None) or ())))
    except Exception:  # noqa: BLE001
        return False
    return cur == es


def _kvfree_tick(sched: Any) -> None:
    """formhp-kvfree-1110 FORMHP-KVFREE: one keeper step (a time compare when it is not due). The free rows of the KV pool are kept at
    chunked_prefill_size + margin beside the running decode, so the admission and the preload find room instead of making it (formhp_kvfree)."""
    try:
        from flliper.srt import formhp_kvfree as _kf

        _kf.step(sched)
    except Exception:  # noqa: BLE001 -- the old path: the pass makes its room
        pass
    try:
        # formhp-lean-evict-1111 (re-review (6)): the lean shrink's eviction walk runs HERE on the scheduler thread, budgeted
        # beside KVFREE -- never a side thread (a second writer on the free list / radix tree is the boot-08:25 data race)
        from flliper.srt import formhp_kv_elastic as _ke

        _ke.lean_evict_step(sched)
    except Exception:  # noqa: BLE001 -- the shrink stays held; the next pass asks again
        pass
    try:  # formhp-lockcensus-1111: LOCK-OWNER-CENSUS beside KVFREE -- the refusals came at 7 of 8 seats, where only this tick runs
        # (scheduler._formhp_run_full_pass only runs with EVERY seat taken, §69); the module throttles itself to one line per >= 30 s,
        # checks the solo host and its switch, skips an empty queue with an empty tree, and never raises
        from flliper.srt.mem_cache import lock_owner_census as _loc

        _loc.log_if_due(sched)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _queue_sig(wq: Any) -> Any:
    """review A-2: the waiting queue's identity (count, head rid, tail rid); None = empty."""
    if not wq:
        return None
    try:
        return (len(wq), getattr(wq[0], "rid", id(wq[0])), getattr(wq[-1], "rid", id(wq[-1])))
    except Exception:  # noqa: BLE001 -- an exotic queue: never equal (a read counts it as changed -> one ask, the safe side)
        return (object(),)


# review A-1 (review-seatbundle-outofrun-1108.md): the LANDING BELL. A RUN whose free seat has a queue the last pass refused (no event made a read) arms it on the
# scheduler thread, once per RUN; the PRODUCER thread of a landing -- the store read's end (``pdflip_told_ack_early.note_read_end``, the prefetch read thread) or a
# turn-end copy's ack (``d_turn_end_l2.DoneEvent.set_done``, the copier thread, after its own wait for the copy) -- takes the arm (one-shot) and asks the RUN's end
# through ``drv.request("new_request")``: the C++ gate's boundary word (an atomic fetch-or), which the engine reads at its next round start. The pass after that
# end drains the landing (prefetch harvest, HiCache ack service, DQH re-pricing) exactly as every pass does. Nothing runs per round or per iteration for it (no
# poll, no tick, no GPU->host edge, nothing a decode round waits on); the producer pays one dict read when nothing is armed. ``_LAND_LOCK`` is taken only by the
# arm, the disarm (RUN end), a producer that found an arm and the ack row books: a producer that took the arm finishes its request before the disarm returns, so
# the next RUN's start (``formhp_rl_boundary_clear``) always comes after it -- a late landing never ends the next RUN.
#
# review A-5 (Nachpruefung A-1): the bell rings only for a landing that can change THIS refused queue's pricing -- else every turn-end ack (B-3's flush copies
# 130-214 ms after a RUN end) ended the next armed RUN after 3-4 rounds into an empty pass (a tick made of acks):
#   * ``prefetch``: only a store read of a request IN the refused queue (the arm carries its rid set, built once per RUN);
#   * ``ack``: only when the last evaluated pass refused on KV FUNDS (``formhp_dqh_funds`` armed with its smallest refusal margin, tokens) and the acked,
#     not yet harvested KV rows exceed that margin (an anchor-only copy, kv_rows=0, never rings; strict like ``funds_rose``).
# The window between the pass's harvest and the arm loses nothing: a landing that is "landed, not harvested" (``_PF_PENDING`` rid / ``_ACK`` done - harvested
# rows) rings at the arm itself. Each landing rings at most once (consumed when it rings, dropped when a pass harvests it) -- no re-ring, no ping-pong.
_LAND: Dict[str, Any] = {"arm": None}
#: formhp-zulassung-1109 F2: a seat MAP job ended and no armed RUN took it yet (the window between a RUN's seat read and its arm: ``_land_arm_seats`` asks at once, as the vramhaus ring mark
#: does for ``_land_arm``); cleared at every RUN start (the RUN's first seat read drains a map that ended before it)
_LAND_SEATS: Dict[str, bool] = {"rung": False}
_LAND_N: Dict[str, int] = {}    # landings rung, by kind (any thread; an instrument -- a racing increment may lose one count)
_LAND_F: Dict[str, int] = {}    # landings an arm saw that did not concern its refused queue (A-5 filtered), by kind (an instrument)
_LAND_LOCK = threading.Lock()
_PF_PENDING: Dict[str, None] = {}   # rids whose store read ended and that no drain harvested / no bell consumed yet (insertion order = age)
_PF_PENDING_MAX = 4096
_ACK: Dict[str, int] = {"done": 0, "harvested": 0, "rung": 0}   # turn-end ack KV rows: acked by the copier / harvested by an ack drain / consumed by a ring


def note_landing(kind: str, rid: Any = None, rows: int = 0) -> bool:
    """Any thread: a landing / an ack (``kind``; ``rid`` = the store read's request, ``rows`` = the acked KV rows). True = it asked an armed RUN's end at the
    engine's next round start."""
    try:
        _LAND_N[kind] = _LAND_N.get(kind, 0) + 1
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    rid = None if rid is None else str(rid)
    if kind == "seats":
        _LAND_SEATS["rung"] = True      # BEFORE the locked arm read (the household's ring marks before its bell the same way): ``_land_arm_seats`` reads the mark under the same lock
    if kind == "prefetch" and rid is not None:
        _PF_PENDING[rid] = None
        if len(_PF_PENDING) > _PF_PENDING_MAX:
            try:
                _PF_PENDING.pop(next(iter(_PF_PENDING)), None)
            except Exception:  # noqa: BLE001 -- a racing pop: the bound holds next time
                pass
    elif kind == "ack" and rows > 0:
        with _LAND_LOCK:
            _ACK["done"] += int(rows)
    if _LAND["arm"] is None and kind not in ("vramhaus", "seats"):
        # review-vramhaus-s1-1108 Nachtrag W1: never for a vramhaus ring -- formhp_vram_haus.ring marks _RING["rung"] BEFORE it gets here, and _land_arm reads
        # that mark and publishes the arm under _LAND_LOCK. Only the locked read orders the two: a ring between the arm's mark check and its publish saw
        # no arm here unlocked and was lost (the hold sat until its deadline although the event came)
        return False
    with _LAND_LOCK:
        a = _LAND["arm"]
        if a is None:
            return False
        if kind == "seats":
            if not a.get("seats"):      # formhp-zulassung-1109 F2: only an arm whose RUN read its seats as full while a map was in flight
                _LAND_F[kind] = _LAND_F.get(kind, 0) + 1
                return False
            _LAND_SEATS["rung"] = False   # consumed: this end rang
        elif a.get("seats_only"):
            # F2: an arm of a full-seat RUN: a store read's end / an ack / a vramhaus ring seats nobody (every seat is taken) -- only the map's end does
            _LAND_F[kind] = _LAND_F.get(kind, 0) + 1
            return False
        elif kind == "prefetch":
            if rid is None or rid not in a["rids"]:
                _LAND_F[kind] = _LAND_F.get(kind, 0) + 1
                return False
            _PF_PENDING.pop(rid, None)          # consumed: this landing rang
        elif kind == "vramhaus":
            if not a.get("vh"):        # formhp-vramhaus-1108: only an arm whose head is held for a physical room precondition
                _LAND_F[kind] = _LAND_F.get(kind, 0) + 1
                return False
        elif kind == "ack":
            m = a["margin"]
            if m is None or _ACK["done"] - a["ack_base"] <= m:
                _LAND_F[kind] = _LAND_F.get(kind, 0) + 1
                return False
            _ACK["rung"] = _ACK["done"]          # consumed: these rows rang
        _LAND["arm"] = None
        a["kind"] = kind
        try:
            a["drv"].request("new_request")
        except Exception:  # noqa: BLE001 -- the producer thread never raises; the RUN ends by its grant as before
            a["kind"] = None
            return False
    return True


def note_harvest_prefetch(verdicts: Dict[Any, Any]) -> None:
    """Scheduler thread (``_drain_prefetch_progress``): the drain took these landings (verdict True) -- no bell rings for them any more."""
    for rid, done in verdicts.items():
        if done:
            _PF_PENDING.pop(str(rid), None)


def note_harvest_ack(rows: int) -> None:
    """Scheduler thread (an ack drain, ``_s108_ack``): a turn-end copy's KV rows were harvested (the funds see them now)."""
    if rows > 0:
        with _LAND_LOCK:
            _ACK["harvested"] += int(rows)


def _funds_margin(sched: Any) -> Optional[float]:
    """The smallest KV-funds refusal margin of the last evaluated pass that built nothing (``formhp_dqh_funds`` armed), None = not a funds refusal."""
    f = getattr(sched, "__dict__", {}).get("_formhp_dqh_funds")
    armed = getattr(f, "armed", None)
    try:
        return None if armed is None else float(armed[1])
    except Exception:  # noqa: BLE001 -- unreadable: no ack relevance
        return None


def _haus_held() -> bool:
    """formhp-vramhaus-1108 S2-B: a prefill is held for a physical room precondition (formhp_scheduler_hooks.HAUS_HOLD, its deadline not passed). Module lookup."""
    try:
        m = sys.modules.get("flliper.srt.formhp_scheduler_hooks")
        return bool(m is not None and m.haus_hold_active())
    except Exception:  # noqa: BLE001 -- as before (a seat ask)
        return False


def _haus_grant(grant: Any) -> Any:
    """formhp-vramhaus-1108 S2-B: the RUN's grant while a prefill is held -- at most the rounds until the hold's deadline (remaining ms / the measured effective
    round, formhp_dstep.EFF_ROUND), so the RUN ends at the deadline at the latest without a clock or a poll. Unchanged otherwise."""
    try:
        if not _haus_held():
            return grant
        m = sys.modules.get("flliper.srt.formhp_scheduler_hooks")
        rem = m.haus_hold_remaining_ms() if m is not None else None
        ds = sys.modules.get("flliper.srt.formhp_dstep")
        eff = float(((getattr(ds, "EFF_ROUND", None) or {}).get("ms")) or 0.0) if ds is not None else 0.0
        if eff <= 0 and ds is not None:
            # review A13: no effective round measured yet (fewer than one DSTEP window) -- the median of the rounds the open window measured (the last RUN's)
            walls = sorted(float(w) for w in (getattr(getattr(ds, "_ACTIVE", None), "_wall", None) or ()))
            eff = walls[len(walls) // 2] if walls else 0.0
        if rem is None or eff <= 0 or grant is None:
            if m is not None and rem is not None:
                m.HAUS_WAIT["grant_uncapped"] = int(m.HAUS_WAIT.get("grant_uncapped", 0)) + 1   # A13: named, not silent
            return grant
        cap = max(1, int(math.ceil(float(rem) / eff)))
        return min(int(grant), cap)
    except Exception:  # noqa: BLE001 -- the grant as offered
        return grant


def _land_arm(st: "SchedRun", sched: Any, drv: Any, wq: Any, vh: bool = False) -> None:
    """Scheduler thread: arm the bell for this RUN (once per RUN) with what the refused queue waits for; a landing of the window since the pass's harvest asks at once.
    ``vh`` (formhp-vramhaus-1108 S2-B): the queue's head is held for a physical room precondition -- a ``vramhaus`` ring (ack / map-up / victims) asks the end."""
    a0 = st.land_arm
    if a0 is not None and not (a0.get("seats_only") and a0.get("kind") is None):
        return
    try:
        rids = frozenset(str(getattr(r, "rid", "")) for r in (wq or ()))
    except Exception:  # noqa: BLE001 -- an exotic queue: no prefetch relevance
        rids = frozenset()
    if a0 is not None:
        if a0.get("seats_only") and a0.get("kind") is None:
            # formhp-zulassung-1109 N2: a seats-only arm (every seat was taken) meets a seat that came free -- it now also carries this queue's landings (the map's end still rings it)
            with _LAND_LOCK:
                if a0.get("kind") is None:
                    a0["seats_only"], a0["rids"], a0["margin"], a0["vh"] = False, rids, _funds_margin(sched), bool(vh)
                    a0["ack_base"] = max(_ACK["harvested"], _ACK["rung"])
        return
    a: Dict[str, Any] = {"drv": drv, "kind": None, "r0": st.rounds, "rids": rids, "margin": _funds_margin(sched), "ack_base": 0, "vh": bool(vh)}
    st.land_arm = a
    st.land_arms += 1
    with _LAND_LOCK:
        hit = None
        pend = [r for r in rids if r in _PF_PENDING]
        if pend:
            hit = "prefetch"
            for r in pend:
                _PF_PENDING.pop(r, None)
        a["ack_base"] = max(_ACK["harvested"], _ACK["rung"])
        if hit is None and a["margin"] is not None and _ACK["done"] - a["ack_base"] > a["margin"]:
            hit = "ack"
            _ACK["rung"] = _ACK["done"]
        if hit is None and vh:
            vm = sys.modules.get("flliper.srt.formhp_vram_haus")
            if vm is not None and vm._RING["rung"]:
                hit = "vramhaus"   # the held prefill's event rang between the pass and this arm
        if hit is None:
            _LAND["arm"] = a
            return
        a["kind"] = hit                       # the window's landing: asked now, never published
    st.land_window += 1
    try:
        drv.request("new_request")
    except Exception:  # noqa: BLE001 -- the RUN ends by its grant as before
        a["kind"] = None


def _land_arm_seats(st: "SchedRun", sched: Any, drv: Any) -> None:
    """formhp-zulassung-1109 F2 (zulassung-freie-sitze-1109.md D2), scheduler thread, at a seat EVENT that read every seat taken while a seat MAP job is in flight (the head waits
    for it: ``admission_cap`` booked the map and refused): the end of that map is the event the pass is waiting for, and it is no event of the RUN (the cascade wake's fd is not in the
    engine's poller; the §72 key does not hold the mapped seats). Arms the bell for ``note_landing("seats")`` -- the map thread's end asks the RUN's end (the engine's boundary word), the
    pass drains the map and seats the head. An existing arm of this RUN (a free-seat read before the seats went taken) becomes seats-only: a prefetch / ack / vramhaus ring seats
    nobody now. A map that ended between the seat read and this arm asks at once (``_LAND_SEATS``). Once per RUN; nothing per round."""
    a = st.land_arm
    if a is not None and a.get("kind") is not None:
        return                                  # this RUN's end is asked already
    new = a is None
    if new:
        a = {"drv": drv, "kind": None, "r0": st.rounds, "rids": frozenset(), "margin": None, "ack_base": 0, "vh": False}
        st.land_arm = a
        st.land_seats_arms += 1
    with _LAND_LOCK:
        if a["kind"] is not None:               # a producer rang this arm between the check above and the lock: it asked already, never publish it again
            return
        a["seats"], a["seats_only"] = True, True
        if _LAND_SEATS["rung"]:
            _LAND_SEATS["rung"] = False
            a["kind"] = "seats"                 # the window's end: asked now, never published
            if _LAND["arm"] is a:
                _LAND["arm"] = None
            hit = True
        else:
            _LAND["arm"] = a
            hit = False
    if hit:
        st.land_seats_window += 1
        try:
            drv.request("new_request")
        except Exception:  # noqa: BLE001 -- the RUN ends by its grant as before
            a["kind"] = None


def _land_reset(st: "SchedRun") -> None:
    """Scheduler thread, before a RUN's start: an arm a RUN left behind (an exception end skipped its disarm) is void -- it never asks the new RUN."""
    st.land_arm = None
    # formhp-zulassung-1109 A1: ``_LAND_SEATS`` is NOT cleared here -- it means "a seat map ended and no pass has read it" and is spent only by a pass's drain (``formhp_seats._clear_seats_mark``)
    # or by this RUN's own seat read (``_seats_take_mark``): a map that ended between the pass and this RUN's first read asks there
    if _LAND["arm"] is not None:
        with _LAND_LOCK:
            _LAND["arm"] = None


def _land_disarm(st: "SchedRun") -> Optional[str]:
    """Scheduler thread: the arm ends (RUN end / every seat taken). Returns the kind that rang it (None = none)."""
    a = st.land_arm
    if a is None:
        return None
    st.land_arm = None
    with _LAND_LOCK:
        if _LAND["arm"] is a:
            _LAND["arm"] = None
    st.land_wait_max = max(st.land_wait_max, int(st.rounds) - int(a.get("r0", st.rounds)))
    return a.get("kind")


def _land_str(st: "SchedRun") -> str:
    """The FORMHP-CXXRUN sched line's ``land=`` field (its own %s argument; no '%' in it)."""
    def kv(d: Dict[str, int]) -> str:
        return "|".join(f"{k}:{v}" for k, v in sorted(d.items())) or "-"

    on = "on" if (st.land_mode if st.land_mode is not None else land_events_on()) else "off"
    return (f"{on}:arms={st.land_arms},asks={kv(st.land_asks)},window={st.land_window},idle_after={st.land_idle},seen={kv(dict(_LAND_N))},"
            f"filtered={kv(dict(_LAND_F))},wait_rounds_max={st.land_wait_max},seats_arms={st.land_seats_arms},seats_window={st.land_seats_window}")


def _comp_batch(sched: Any, st: "SchedRun") -> Any:
    """The RUN's composition: ``st.batch`` (a leave switch makes the successor the RUN's batch at once, ``_take_switch``); ``sched.running_batch`` becomes it only at
    the RUN's end (S-E1 step 2)."""
    return st.batch if st.batch is not None else getattr(sched, "running_batch", None)


def _pending_release_slots(st: "SchedRun") -> int:
    """Request slots of finished rows whose release is still in the release list (S-E1 B3: ``release_kv_cache`` -> ``req_to_token_pool.free`` runs when the card completed
    the row's last round, at the latest in the RUN end's flush -- BEFORE the pass that would seat the waiting request). They are the pass's free slots: given back to
    ``get_num_allocatable_reqs`` as ``slot_held`` (its ``available_size()`` bound)."""
    rel = st.rel
    try:
        return len(rel) if rel is not None else 0
    except Exception:  # noqa: BLE001
        return 0


def full_hold_on() -> bool:
    """§69 ``FLLIPER_FORMHP_CXXRUN_FULL_HOLD`` (default on): with every seat taken a waiting-set change / the §28b re-ask ends no RUN (0 = §28b as before;
    ``FLLIPER_FORMHP_CXXRUN_NEWREQ_REEVAL_S=0`` = every round asks, as before §28b, also switches it off)."""
    from flliper.srt.environ import envs

    if str(os.environ.get("FLLIPER_FORMHP_CXXRUN_FULL_HOLD", "") or "").strip().lower() == "off":
        return False   # the old spelling: EnvBool does not parse "off"
    return bool(envs.FLLIPER_FORMHP_CXXRUN_FULL_HOLD.get())


def full_reeval_s() -> float:
    """§69 ``FLLIPER_FORMHP_CXXRUN_FULL_REEVAL_S`` (default 3.0): with every seat taken and a request waiting, the RUN ends for the pass at most this
    often (the room levers of ``round_tick`` -- KV-elastic grow, chunk-room give-back, swap idle tick -- run on passes; a seat frees through a
    finish, which ends the RUN anyway). 3 s of 50-ms rounds = ~0.5 ms of card idle per round at 28 ms per end; 0 = no safety end."""
    from flliper.srt.environ import envs

    return max(0.0, float(envs.FLLIPER_FORMHP_CXXRUN_FULL_REEVAL_S.get()))


def full_reeval_hard_s() -> float:
    """§72 ``FLLIPER_FORMHP_CXXRUN_FULL_REEVAL_HARD_S`` (default 30.0): with every seat taken the RUN ends for a pass at the latest this long after the hold
    began, whatever the room gate's state key says (0 = no hard bound)."""
    from flliper.srt.environ import envs

    return max(0.0, float(envs.FLLIPER_FORMHP_CXXRUN_FULL_REEVAL_HARD_S.get()))


def _room_key(sched: Any, rb: Any = None) -> Any:
    """§72: what a refused head's verdict waits on (formhp_room_gate.state_key); None when unreadable. ``rb`` (formhp-seatbundle-1108): the running set to key on
    (the RUN's composition), None = ``sched.running_batch``."""
    try:
        from flliper.srt import formhp_room_gate as _rg

        return _rg.state_key(sched) if rb is None else _rg.state_key(sched, rb=rb)
    except Exception:  # noqa: BLE001 -- unreadable: the safety interval ends the RUN as §69
        return None


def _ask(st: "SchedRun", drv: Any, src: str) -> None:
    """The ``new_request`` ask, with the name of who asked (FORMHP-CXXRUN NEWREQ by_src)."""
    if st.ask_src is None:
        st.ask_src = src
    drv.request("new_request")


def _full_round(sched: Any, st: "SchedRun", rb: Any = None) -> Any:
    """§69: the held round of a RUN whose every seat is taken -- ``sched._formhp_run_full_pass`` once per consumed round (the pass's per-iteration
    work that does not depend on a seat). True = done, the RUN goes on; None = not applicable (not the Form B host, a CXXWARM request queued or
    running, an error): the caller applies the §28b rule. Never twice for the same round."""
    if st.full_round == st.rounds:
        return st.full_last
    st.full_round = st.rounds
    fn = getattr(sched, "_formhp_run_full_pass", None)
    res: Any = None
    if callable(fn):
        _t_hw = _perf_counter()
        try:
            res = fn(rb if rb is not None else getattr(sched, "running_batch", None))
        except Exception as exc:  # noqa: BLE001 -- the §28b rule decides (a named, counted fallback)
            if getattr(exc, "stops_the_server", False):
                raise                                          # (as _preload_hold)
            res = None
            st.full_errors += 1
            if st.full_errors == 1 or st.full_errors % 64 == 0:
                logger.warning("%s full-seat held round raised %s: %s -- §28b rule for this RUN (full_errors=%d)", MARK, type(exc).__name__, exc,
                               st.full_errors)
        finally:
            _held_work(st, _t_hw)
    st.full_last = res
    if res is True:
        st.full_held += 1
    return res


def _preload_hold(sched: Any, st: "SchedRun") -> bool:
    """formhp-admitready-1110 FORMHP-PRELOAD: True = the head's prefix load is in flight, the RUN goes on and the seat ask waits (re-polled every consumed round
    through ``st.preload_wait``); False = nothing to wait for (off, not applicable, nothing to load, or landed): the caller asks as before. Raises only what has to stop the server."""
    fn = getattr(sched, "_formhp_preload_step", None)
    if not callable(fn):
        st.preload_wait = False
        return False
    try:
        r = fn()
    except Exception as exc:  # noqa: BLE001 -- the old path (the pass loads the prefix) is always right
        if getattr(exc, "stops_the_server", False):
            raise                                              # (formhp_preload.LoadBroken: the tree holds what has not come)
        r = None
        logger.warning("%s FORMHP-PRELOAD hold raised %s: %s -- the seat ask goes out as before", MARK, type(exc).__name__, exc)
    held = r == "pending"
    if held and not st.preload_wait:
        st.preload_holds += 1
    st.preload_wait = held
    return held


def _held_work(st: "SchedRun", t0: float) -> None:
    """formhp-seatbundle-1108 instrument: the per-round admission work inside a RUN (FORMHP-CXXRUN sched held_work_ms_per_round)."""
    st.held_work_ns += int(max(0.0, _perf_counter() - float(t0)) * 1e9)
    st.held_work_n += 1


def memo_on() -> bool:
    """§82 ``FLLIPER_FORMHP_CXXRUN_REFUSAL_MEMO`` (default on; 0 / off = a free seat's evaluation ends the RUN at every round as §42)."""
    from flliper.srt.environ import envs

    if str(os.environ.get("FLLIPER_FORMHP_CXXRUN_REFUSAL_MEMO", "") or "").strip().lower() == "off":
        return False   # the old spelling: EnvBool does not parse "off"
    return bool(envs.FLLIPER_FORMHP_CXXRUN_REFUSAL_MEMO.get())


MEMO_CAP_FACTOR = 8.0   # the cap is this many times the measured median of how long a memo stood before its key changed
MEMO_MIN_GAPS = 3       # gaps measured before the cap leaves its start value (the §28b re-ask interval)


def memo_cap_s(st: "SchedRun") -> float:
    """§82: the HARD cap (s) on how long one refused situation stands without a fresh pass -- MEASURED, not fixed: ``MEMO_CAP_FACTOR`` x the median of
    the gaps after which earlier memos' keys changed (a fresh pass was due then), at least the §28b re-ask interval (``newreq_reeval_s``), at most the
    §72 hard bound (``FULL_REEVAL_HARD_S``). Before ``MEMO_MIN_GAPS`` gaps were seen: the re-ask interval itself."""
    base = max(0.05, newreq_reeval_s())
    g = sorted(st.memo_gaps)
    cap = base
    if len(g) >= MEMO_MIN_GAPS:
        cap = max(base, MEMO_CAP_FACTOR * g[len(g) // 2])
    hard = full_reeval_hard_s()
    return min(cap, hard) if hard > 0 else cap


def _memo_note_gap(st: "SchedRun", age: float) -> None:
    st.memo_gaps.append(float(age))
    if len(st.memo_gaps) > 32:
        del st.memo_gaps[0]
    st.memo_starve_max = max(st.memo_starve_max, float(age))


def _memo_round(sched: Any, st: "SchedRun", wq: Any) -> bool:
    """§82 REFUSAL MEMO: True = the situation is the one the last pass REFUSED (it admitted nobody, the RUN restarted with no forward between;
    ``memo_arm`` at the start) -- the waiting signature and the room gate's state key unchanged, the measured cap (``memo_cap_s``) not run out -- so
    this round asks for no pass; the held round's work (prefetch progress, HiCache service, deferred prefetches: ``_full_round``) runs inside the RUN.
    A change of either key ends the memo (False: the free seat evaluates at once, as §42) and teaches the cap; the cap ends it too (counted:
    memo_expired, starve_max_ms). Unreadable keys / not the Form B host / a CXXWARM request: no memo (False). Raises only what has to stop the server."""
    m = st.memo
    if m is None or not memo_on():
        return False
    try:
        now = time.monotonic()
        _t_hw = _perf_counter()
        sig, room = _wait_sig(sched, wq), _room_key(sched)
        _held_work(st, _t_hw)   # formhp-seatbundle-1108 instrument: the compare (the held round below books its own)
        age = now - m["t0"]
        if room is None or sig != m["sig"] or room != m["room"]:
            _memo_note_gap(st, age)
            st.memo = None
            st.memo_changed += 1
            return False
        if age >= memo_cap_s(st):
            st.memo_starve_max = max(st.memo_starve_max, age)
            st.memo = None
            st.memo_expired += 1
            return False
        if _full_round(sched, st) is not True:
            st.memo = None   # no held round here (warm request, not the Form B host, an error): the §42 evaluation as before
            return False
        if st.memo_round != st.rounds:
            st.memo_round = st.rounds
            st.memo_skips += 1
        return True
    except Exception as exc:  # noqa: BLE001 -- never a reason to hold a head: the §42 evaluation decides
        if getattr(exc, "stops_the_server", False):
            raise                                              # (as _preload_hold: _full_round runs the preload's step)
        st.memo = None
        return False


def memo_arm(sched: Any, st: "SchedRun", clean: bool) -> None:
    """§82: at a RUN's START. ``clean`` = no forward ran since the last RUN's end (the pass between them admitted nobody) and that end was a free seat's
    own ask (``st.end_seat``): the situation the pass just REFUSED is memoed (waiting signature + room gate key + now). Anything else clears it."""
    st.memo = None
    if not clean or not st.end_seat or not memo_on():
        return
    try:
        wq = getattr(sched, "waiting_queue", None)
        room = _room_key(sched)
        if wq and room is not None:
            st.memo = {"sig": _wait_sig(sched, wq), "room": room, "t0": time.monotonic()}
    except Exception:  # noqa: BLE001 -- no memo
        st.memo = None


def newreq_reeval_s() -> float:
    """§28b ``FLLIPER_FORMHP_CXXRUN_NEWREQ_REEVAL_S`` (default 0.5): an unchanged waiting set ends a RUN for "new_request" at most this
    often (the held head's other inputs -- landed prefetches, the binding generation -- get their pass at that rate); 0 = every round
    (the behaviour before §28b)."""
    try:
        return max(0.0, float(os.environ.get("FLLIPER_FORMHP_CXXRUN_NEWREQ_REEVAL_S", "0.5") or 0.5))
    except ValueError:
        return 0.5


DQH_MAX_ROUNDS_PER_STEP = 8


def dqh_held_wall_s() -> float:
    """Review s42 M1 ``FLLIPER_FORMHP_CXXRUN_DQH_HELD_WALL_MS`` (100): a streak of DQH-held rounds inside a RUN ends after this long -- the pass
    then runs the iteration's room levers (round_tick: KV-elastic scheduler_tick, chunk-room give-back, hand-back, swap idle tick) that move
    DQH's fingerprint (room_gate.state_key: kv_elastic.tokens); a held round runs none of them, so a head waiting for KV growth waited for
    the 16-round bound (~0.8 s) instead of <= 1 round. 0 = no bound (rounds only, as §42)."""
    try:
        return max(0.0, float(os.environ.get("FLLIPER_FORMHP_CXXRUN_DQH_HELD_WALL_MS", "100") or 100.0)) / 1e3
    except ValueError:
        return 0.1


def _dqh_round(sched: Any, st: "SchedRun") -> Any:
    """§42: DQH's answer for the rounds consumed since it last judged -- one held iteration per consumed round (``sched._formhp_run_held_pass``),
    until one says "evaluate". True = every new round held (the RUN goes on); False = evaluate (the RUN ends for the pass); None = no DQH
    decision (the caller ends the RUN, as §33); "wait" = no round consumed yet in this RUN (nothing to judge, the RUN goes on)."""
    fn = getattr(sched, "_formhp_run_held_pass", None)
    if not callable(fn):
        return None
    new = int(st.rounds) - int(st.dqh_round)
    if new <= 0:
        return True if st.dqh_last == "wait" else st.dqh_last
    st.dqh_round = int(st.rounds)
    _t_hw = _perf_counter()
    try:
        return _dqh_judge(sched, st, fn, new)
    finally:
        _held_work(st, _t_hw)


def _dqh_judge(sched: Any, st: "SchedRun", fn: Any, new: int) -> Any:
    if new > DQH_MAX_ROUNDS_PER_STEP:
        st.dqh_unjudged += new - DQH_MAX_ROUNDS_PER_STEP  # §48 (review §42 note 6): a burst's rounds past the cap stay unjudged -- counted
    res: Any = True
    for _ in range(min(new, DQH_MAX_ROUNDS_PER_STEP)):
        try:
            res = fn(getattr(sched, "running_batch", None))
        except Exception as exc:  # noqa: BLE001 -- unreadable: the pass decides (§33)
            res = None
            st.dqh_errors += 1
            if st.dqh_errors == 1 or st.dqh_errors % 64 == 0:   # review s42 M3: never silent
                logger.warning("%s held pass raised %s: %s -- this RUN ends for the pass as §33 (dqh_errors=%d)", MARK, type(exc).__name__,
                               exc, st.dqh_errors)
        if res is not True:
            break
        st.dqh_held += 1
    now = time.monotonic()
    if res is True:
        if st.dqh_hold_t0 is None:
            st.dqh_hold_t0 = now
        wall = dqh_held_wall_s()
        if wall > 0 and now - st.dqh_hold_t0 >= wall:
            # review s42 M1: the streak's wall bound -- the RUN ends for the pass (its round_tick moves the room levers DQH reads)
            st.dqh_wall_ends += 1
            st.dqh_hold_t0 = None
            res = False
    else:
        st.dqh_hold_t0 = None
    if res is False:
        st.dqh_evals += 1
    st.dqh_last = res
    return res


def _count_veto_bypass(sched: Any) -> bool:
    """§61 (review s48-s50 M1: ``getattr(sched, "_count_veto", None)`` read an attribute that does not exist -- the veto is a local of the admission pass): the
    seat gate is the rank's own only where ``rank_local_count_veto_applies`` is True (PP0 / every pp_size <= 1 boot: the normal case, no bypass); on a
    FORWARDED schedule (it is False) the admission seats the told rids and this rank's seat count is no verdict -- the RUN's seat gate steps aside (free)."""
    try:
        from flliper.srt.managers.pp_admission_congruence import rank_local_count_veto_applies as _veto

        return not bool(_veto(sched._pp_scheduled_extents()))
    except Exception:  # noqa: BLE001 -- unknown: the veto applies (the seat gate stays as it is)
        return False


def _seat_free(sched: Any, st: "SchedRun") -> bool:
    """§33: can a pass admit a waiting request at all -- the scheduler's own seat count (``get_num_allocatable_reqs`` of the running set, the
    predicate the admission and FEATURE-EFFECT phase-choice ``free_seat_waits`` use) > 0. Read once per consumed RUN round (the loop spins
    between rounds; a seat frees only through a round's finish). Unknown (no such method, an error) = free: the RUN ends and the pass decides,
    the behaviour before §28b -- a starved head is worse than a short RUN."""
    if st.seat_round == st.rounds and st.seat_free is not None:
        return st.seat_free
    free = _seat_free_at(sched, st, getattr(sched, "running_batch", None))
    st.seat_round, st.seat_free = st.rounds, free
    return free


def _seat_free_at(sched: Any, st: "SchedRun", rb: Any, slot_held: int = 0) -> bool:
    """§33's seat answer on the batch ``rb`` (formhp-seatbundle-1108: the RUN's composition in the seat-event mode), uncached; ``slot_held`` = request slots the release
    list frees before the pass (``_pending_release_slots``)."""
    free = True
    known = False
    fn = getattr(sched, "get_num_allocatable_reqs", None)
    if getattr(sched, "_formhp_solo", False) is not True:
        pass  # §48 (review s33 M2): a rank-local seat count is no group decision -- free (every round asks, the behaviour before §28b)
    elif (getattr(sched, "enable_priority_preemption", False) or getattr(sched, "chunked_req", None) is not None
          or getattr(sched, "anchor_tails", None) or _count_veto_bypass(sched)):
        pass  # §48 (review s33 M3): the admission passes the seat gate by other ways here (preemption, a chunk's own slot) -- free
    elif callable(fn):
        # formhp-seats-1109 (review A3): this question is asked INSIDE a RUN -- the seat runtime reads only a finished MAP then (no ring word, no unmap / redistribute)
        from flliper.srt import formhp_seats as _fseats

        _fseats.IN_RUN[0] = True
        try:
            reqs = getattr(rb, "reqs", None) or ()
            free = int(fn(len(reqs), int(slot_held)) if slot_held else fn(len(reqs))) > 0
            known = True
        except Exception:  # noqa: BLE001 -- unknown: free (see above)
            free = True
        finally:
            _fseats.IN_RUN[0] = False
    if not known:
        st.seat_unknown += 1
    return free


def _wait_sig(sched: Any, wq: Any, rb: Any = None) -> tuple:
    """The waiting / running state a scheduler pass reads for admission: waiting count, head and tail rid, running count (``rb``: formhp-seatbundle-1108, the
    RUN's composition; None = ``sched.running_batch``)."""
    def rid(r: Any) -> Any:
        return getattr(r, "rid", id(r))

    if rb is None:
        rb = getattr(sched, "running_batch", None)
    reqs = getattr(rb, "reqs", None)
    try:
        return (len(wq), rid(wq[0]), rid(wq[-1]), len(reqs) if reqs is not None else -1)
    except Exception:  # noqa: BLE001 -- an exotic queue: no signature, every round asks (the old behaviour)
        return (object(),)


def _relay_result(ndi: Any) -> Any:
    try:
        from flliper.srt.managers.utils import GenerationBatchResult

        return GenerationBatchResult(next_draft_input=ndi)
    except Exception:  # noqa: BLE001 -- bare unit context
        import types

        return types.SimpleNamespace(next_draft_input=ndi, has_sampled_token_ids=False)


def reset_for_tests() -> None:
    _SAID.clear()
    _LAND["arm"] = None
    _LAND_SEATS["rung"] = False
    _LAND_N.clear()
    _LAND_F.clear()
    _PF_PENDING.clear()
    _ACK.update(done=0, harvested=0, rung=0)
    m = sys.modules.get("flliper.srt.formhp_pool_rebuild")      # (a RUN whose first round did not lie right closes the disk and the door of the free lists for the rest of the process)
    if m is not None:
        m.reset_for_tests()
