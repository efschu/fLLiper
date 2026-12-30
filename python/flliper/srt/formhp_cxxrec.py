# SPDX-License-Identifier: Apache-2.0
"""FORMHP-CXXREC (cxxrec-1111): the C++ recording phases run INSIDE the scheduler loop, no HTTP, no tokenizer.
``formhp_cxxwarm`` drives the same phases from outside over ``/generate``; this module drives them from the scheduler side: a boot
posts ONE small GO request (rid prefix ``formhp-cxxwarm-rec-go-``), the scheduler's loop then walks the phase plan once the GO
request is through. EVERY phase goes through the real queue intake (``process_input_requests``, like the old HTTP phases -- only
without HTTP and without a tokenizer); the decode-join side-channel is gone (Form B's page_size 64 rounds the radix hit to 2048,
the prefix check never held there, and the missing ``inc_lock_ref`` opened a corruption window). Every access to the scheduler goes
through a swappable ``Hooks`` object, so the machine is pure-CPU testable with fakes.

One ``step(sched)`` per scheduler-loop iteration, never blocking, at most one transition per call, no timer of its own: the next
thing that happens IS the next loop iteration. Each phase has two sub-states -- ``seat`` (a non-blocking seat ask through
``Hooks.seat_ask``; the main distributor's ``want``/``drain`` book is already event-driven) then ``wait`` (the phase's rids left the
live lists). Seats and feed decide through ``Hooks.agree`` (the group MIN over ``_pdflip_group_min_flags``, R11: every rank runs the
same two votes per seat pass); the wall clock only ever flips through that vote, every 64th step. The module-level flag
``ACTIVE[0]`` makes every hook site (scheduler loops, streamer filter) a single list read while no recording runs. An ABORT rid
(``formhp-cxxwarm-rec-abort-``) ends the run as a named BOOT FAIL; GO and ABORT rids always reach the tokenizer (``is_ctl_rid``).

A missed phase or a dead key ends the state in ``failed`` with a named reason and a ``fail_kind`` (seats / feed / timeout / dead_key
/ abort / error); the FAIL log lines keep the FORMHP-CXXWARM BOOT FAIL format so the existing acceptance reader keeps working. A
phase whose batch never formed (no tail key of its bs in a non-empty status) is named by a NO-KEY line and collected in
``status()["nokey"]`` -- a finding only, the verdict names it later.

Fremdprojekte: the CUDA-graph capture per batch size with a dummy batch (sglang ``CudaGraphRunner.capture``, vLLM ``_dummy_run``) is
the pattern -- run every shape once on purpose, here through the real scheduler intake instead of a side-channel; the shape, no code.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from flliper.srt import formhp_cxxwarm as _cw

logger = logging.getLogger(__name__)

MARK = "FORMHP-CXXREC"
#: starts with the OLD warm prefix on purpose: every existing exemption (formhp_seats.warm_hold, pyshare, is_warm_rid) keeps working
REC_PREFIX = _cw.RID_PREFIX + "rec-"
GO_PREFIX = REC_PREFIX + "go-"
ABORT_PREFIX = REC_PREFIX + "abort-"
WAIT_PREFIX = REC_PREFIX + "wait-"

#: the cheap flag every hook site reads first (a list so other modules can bind it once and read ACTIVE[0] without a getter)
ACTIVE = [False]
#: enabled() is evaluated once and cached (switches are boot-time values); reset_for_tests() clears the cache
_ENABLED: List[Optional[bool]] = [None]


def enabled() -> bool:
    """Vorgabe AN: on unless ``FLLIPER_FORMHP_CXXREC`` says off AND the old warm switch is on (same gate as formhp_cxxwarm). Cached."""
    if _ENABLED[0] is None:
        _ENABLED[0] = bool(_cw._on("FLLIPER_FORMHP_CXXREC") and _cw.enabled())
    return _ENABLED[0]


def is_rec_rid(rid: Any) -> bool:
    return isinstance(rid, str) and rid.startswith(REC_PREFIX)


def is_go_rid(rid: Any) -> bool:
    return isinstance(rid, str) and rid.startswith(GO_PREFIX)


def is_abort_rid(rid: Any) -> bool:
    return isinstance(rid, str) and rid.startswith(ABORT_PREFIX)


def is_wait_rid(rid: Any) -> bool:
    return isinstance(rid, str) and rid.startswith(WAIT_PREFIX)


def is_ctl_rid(rid: Any) -> bool:
    """The steering rids (GO / ABORT / WAIT): their answers must reach the tokenizer manager, they are never dropped."""
    return is_go_rid(rid) or is_abort_rid(rid) or is_wait_rid(rid)


class Refused(RuntimeError):
    """A named refusal (the reason sits in the text): seats above the cap, a feed that threw."""


@dataclass
class RecPhase:
    name: str
    bs: int
    prompt_len: int
    max_new: int
    temperature: Optional[float] = 0.0
    top_p: Optional[float] = None
    per_req: Optional[List[Dict]] = None
    prompt_base: int = 0
    seats: Optional[int] = None      # None -> bs (set in __post_init__); prewarm / grow / prime ask for 1
    narrow: bool = False

    def __post_init__(self) -> None:
        if self.seats is None:
            self.seats = int(self.bs)


def from_cw_phase(ph: Any) -> RecPhase:
    """The same phase as ``_cw.Phase``: names, lengths and sampling sets stay the plan's single source."""
    return RecPhase(str(ph.name), int(ph.bs), int(ph.prompt_len), int(ph.max_new), temperature=ph.temperature, top_p=ph.top_p,
                    per_req=ph.per_req, prompt_base=int(ph.prompt_base or 0),
                    seats=1 if ph.name in ("prewarm", "grow") else int(ph.bs), narrow=bool(ph.narrow))


def build_phases(max_bs: int, window: int, block: int, chunk: int) -> List[RecPhase]:
    """The warm phases of ``formhp_cxxwarm.plan`` plus ONE ``prime`` phase directly after ``grow``: parallel, FULL prompts (the same
    prompts the follow-up phases use, so the radix tree keeps them), max_new 1, one seat -- it grows the serving-size workspaces at
    the seat count without serializing."""
    base = _cw.plan(max_bs, window, block, chunk)
    prime = RecPhase("prime", int(max_bs), int(window) + 64, 1, seats=1)
    out: List[RecPhase] = []
    inserted = False
    for ph in base:
        rp = from_cw_phase(ph)
        out.append(rp)
        if ph.name == "grow":
            out.append(prime)
            inserted = True
    if not inserted:  # only in tests: a plan without a "grow" phase -> prime goes behind prewarm, else to the front
        at = max((i for i, rp in enumerate(out) if rp.name in ("prewarm", "grow")), default=-1)
        out.insert(at + 1, prime)
    return out


def phase_specs(ph: RecPhase, vocab: int, seq: int = 0) -> List[Dict]:
    """The request descriptions of one phase: ``{"rid", "ids", "sp"}`` per request, ALL of them fed in ONE inject_queue call. The rid
    carries the phase name and ``seq``; it starts with REC_PREFIX, so every warm-rid exemption still applies."""
    specs: List[Dict] = []
    for i in range(int(ph.bs)):
        if ph.name == "prime":
            ids = _cw.prompt_ids(i, int(ph.prompt_len), vocab)
            sp: Dict[str, Any] = {"max_new_tokens": 1, "ignore_eos": True, "temperature": 0.0}
        else:
            ids = _cw.prompt_ids(int(ph.prompt_base) + i, int(ph.prompt_len), vocab)
            sp = {"max_new_tokens": ph.max_new, "ignore_eos": True}
            if ph.per_req:
                sp.update(dict(ph.per_req[i] if i < len(ph.per_req) else {}))
            else:
                if ph.temperature is not None:
                    sp["temperature"] = ph.temperature
                if ph.top_p is not None:
                    sp["top_p"] = ph.top_p
        rid = f"{REC_PREFIX}{ph.name}{'-narrow-' if ph.narrow else '-'}{i}-{seq}"
        specs.append({"rid": rid, "ids": ids, "sp": sp})
    return specs


class Hooks:
    """Everything the state machine touches on the outside, behind one swappable object (CPU-testable with fakes)."""

    def live_rids(self, sched: Any) -> set:
        """The rids that are still in flight: running_batch, waiting_queue, chunked_req, ``_pdflip_join_ready`` (replicated state)."""
        raise NotImplementedError

    def inject_queue(self, sched: Any, specs: List[Dict]) -> None:
        """The normal intake: ALL of a phase's requests in ONE call, through the admission."""
        raise NotImplementedError

    def seat_ask(self, sched: Any, n: int) -> bool:
        """NON-blocking seat ask: True = n seats are mapped now, False = not yet (the next loop iteration asks again). Raises
        ``Refused`` only for a hard, never-recoverable refusal (wanted above the cap)."""
        raise NotImplementedError

    def seat_exit(self, sched: Any, token: Any) -> None:
        """Return the seats of one phase (the token is ``("seat", n)``); the shrinking itself happens at the request end."""
        raise NotImplementedError

    def cxx_status(self, sched: Any) -> Optional[dict]:
        """The round-engine status of this scheduler (``formhp_cxxwarm.status``)."""
        raise NotImplementedError

    def agree(self, sched: Any, local_ok: bool) -> bool:
        """Group MIN over the TP ranks: True only when EVERY rank says True; world size 1 -> ``local_ok``."""
        raise NotImplementedError

    def agree_flags(self, sched: Any, flags: List[bool]) -> List[bool]:
        """Element-wise MIN over the TP ranks for a fixed-length flag vector."""
        raise NotImplementedError

    def abort_rids(self, sched: Any, rids: List[str]) -> None:
        """End these in-flight recording requests through the scheduler's own abort path (the same call on every rank)."""
        raise NotImplementedError

    def now(self) -> float:
        """A monotonic clock reading (the fake bumps it per call)."""
        raise NotImplementedError


class SchedHooks(Hooks):
    """The real hooks. Imports stay lazy: ``flliper.srt`` must stay importable on a CPU box and torch only inside functions."""

    def live_rids(self, sched: Any) -> set:
        live = set()

        def _add(reqs: Any) -> None:
            if reqs is None:
                return
            if isinstance(reqs, (list, tuple)):
                for r in reqs:
                    live.add(getattr(r, "rid", None))
            else:  # chunked_req is a single req
                live.add(getattr(reqs, "rid", None))

        def _add_unfinished(reqs: Any) -> None:
            for r in reqs or ():
                fin = getattr(r, "finished", None)
                try:
                    done = bool(fin()) if callable(fin) else False
                except Exception:  # noqa: BLE001 -- unreadable: count it live (the phase waits one more iteration, never ends early)
                    done = False
                if not done:
                    live.add(getattr(r, "rid", None))

        rb = getattr(sched, "running_batch", None)
        _add(getattr(rb, "reqs", None))
        _add(getattr(sched, "waiting_queue", None))
        _add(getattr(sched, "chunked_req", None))
        for jb in getattr(sched, "_pdflip_join_ready", None) or []:
            _add(getattr(jb, "reqs", None))
        # CX1B3 (BS16F boot greedy-bs8 ``wall_s=1.0`` for 96 new tokens, the next phase's prefill saw ``#running-req: 8``): the step runs at the head of the loop iteration; a request
        # whose prefill batch ran in the previous iteration sits in ``last_batch`` (and, in the overlap loop, in ``result_queue``) until get_next_batch_to_run merges it into the running
        # batch -- in none of the lists above. The phase then ended after its prefill and the next phase's rows decoded beside it (bs drift: bs16 variants during bs8 phases).
        _add_unfinished(getattr(getattr(sched, "last_batch", None), "reqs", None))
        for item in getattr(sched, "result_queue", None) or ():
            try:
                _add_unfinished(getattr(item[0], "reqs", None))
            except Exception:  # noqa: BLE001 -- a foreign item shape: not ours
                continue
        live.discard(None)
        return live

    def _recv(self, sched: Any, spec: Dict) -> Any:
        """The same TokenizedGenerateReqInput the tokenizer manager would send, built without HTTP and without a tokenizer."""
        from array import array

        from flliper.srt.managers.io_struct import TokenizedGenerateReqInput
        from flliper.srt.sampling.sampling_params import SamplingParams

        sp = SamplingParams(**spec["sp"])
        # the same two steps the tokenizer manager runs before the send
        sp.normalize(getattr(sched, "tokenizer", None))
        sp.verify(sched.model_config.vocab_size)
        return TokenizedGenerateReqInput(rid=spec["rid"], input_text=None, input_ids=array("q", spec["ids"]), input_embeds=None,
                                         mm_inputs=None, token_type_ids=None, sampling_params=sp, return_logprob=False,
                                         logprob_start_len=-1, top_logprobs_num=0, token_ids_logprob=None, stream=False)

    def inject_queue(self, sched: Any, specs: List[Dict]) -> None:
        recv_reqs = [self._recv(sched, spec) for spec in specs]
        sched.process_input_requests(recv_reqs)

    def seat_ask(self, sched: Any, n: int) -> bool:
        """One pass on the Hauptverteiler's book: drain finished MAP jobs, post the ask, read the granted count. No sleep, no loop:
        an unanswered ask simply rides the next loop iteration (formhp_seats.want is idempotent, O(1), event-driven)."""
        from flliper.srt import formhp_seats as fs

        rt = fs.runtime()
        if rt is None or not getattr(rt, "engaged", False):
            return True  # no seat runtime: nothing to book
        cap = int(getattr(getattr(rt, "zp", None), "cap_seats", n) or n)
        if n > cap:
            raise Refused(f"seats: wanted {n} above the cap {cap}")
        rt._warm_sched = sched  # like formhp_seats.admission_cap: the distributor sees the CXXWARM hold on THIS scheduler
        rt.drain()
        rt.want(int(n))
        rt.drain()
        return int(getattr(rt, "granted", 0)) >= int(n)

    def seat_exit(self, sched: Any, token: Any) -> None:
        # the token ("seat", n) carries nothing to release: the seats shrink at the existing request end over formhp_seats.scheduler_tick
        try:
            if token is None:
                return
            if hasattr(token, "__exit__"):
                token.__exit__(None, None, None)
        except Exception as exc:  # noqa: BLE001 -- never throw out of the scheduler loop
            logger.warning("%s seat release failed: %s: %s", MARK, type(exc).__name__, exc)

    def cxx_status(self, sched: Any) -> Optional[dict]:
        from flliper.srt.speculative import formhp_round_run_sched as rs

        w = rs._worker_of(sched)
        if w is None:
            return None
        return _cw.status(w)

    def agree(self, sched: Any, local_ok: bool) -> bool:
        tp = getattr(sched, "tp_size", None)
        if tp is None:
            tp = getattr(getattr(sched, "server_args", None), "tp_size", 1)
        if int(tp or 1) <= 1:
            return bool(local_ok)
        return bool(sched._pdflip_group_min_flags([bool(local_ok)])[0])

    def agree_flags(self, sched: Any, flags: List[bool]) -> List[bool]:
        # scheduler._pdflip_group_min_flags: element-wise MIN over the TP group, falls back to the local flags without a group
        if not flags:
            return []
        return [bool(x) for x in sched._pdflip_group_min_flags([bool(f) for f in flags])]

    def abort_rids(self, sched: Any, rids: List[str]) -> None:
        from flliper.srt.managers.io_struct import AbortReq

        for rid in rids:
            try:
                sched.abort_request(AbortReq(rid=rid))
            except Exception as exc:  # noqa: BLE001 -- best effort per rid: a request that cannot be aborted ends by itself (max_new is bounded)
                logger.warning("%s abort of %s failed: %s: %s", MARK, rid, type(exc).__name__, str(exc)[:200])

    def now(self) -> float:
        return time.monotonic()


class _RecState:
    """The module singleton's data (states: idle -> armed -> run -> done/failed; phases: seat -> wait)."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.state = "idle"
        self.pstate = ""
        self.go_rid = ""
        self.cw_phases: List[Any] = []
        self.phases: List[RecPhase] = []
        self.idx = 0
        self.cur: Optional[RecPhase] = None
        self.cur_rids: List[str] = []
        self.token: Any = None
        self.t_start = 0.0
        self.t_all = 0.0
        self.seq = 0
        self.iter = 0
        self.attempt = 0
        self.vocab = 32000
        self.max_bs = 1
        self.fail = ""
        self.fail_kind = ""
        self.nokey: List[int] = []
        self.ok = False
        self.draining = False          # failed, but the phase's requests still live: ACTIVE (the output filter) stays until they are gone
        self.drain_rids: List[str] = []
        self.drain_aborted = False
        self.drain_iter = 0
        self.held: List[Any] = []      # the boot's WAIT request(s), parked on this side list until the run is over (done / failed + drained)
        self.held_sched: Any = None
        self.dims = (2048, 8, 8192)    # CX1B3: (window, block, chunk) of this run -- the catch-up builds the fallback phases from them
        self.ladder: Optional[tuple] = None   # CX1B3: the rungs this run records (None = every bs)
        self.pad_checked = False       # CX1B3: the padcheck vote ran
        self.pad_fallback = False      # CX1B3: the padding was not live -> every bs was recorded
        self.seg_checked = False       # CX1B3: the vote on the sweep's variants ran
        self.sweep = False             # CX1B3: the group's sweep decision (voted at the start)
        self.census: dict = {}         # CX1B3: the key census of the plan (keys_expected)
        self.t_feed = 0.0              # CX1B3: when the current phase's requests were fed (seat wait = t_feed - t_start)
        self.plog: List[tuple] = []    # CX1B3: (name, bs, seat_s, run_s) per finished phase -- the KEYS line's fit
        self.appended = {"pad": 0, "seg": 0, "catchup": 0}   # CX1B3: phases the gates / the catch-up added
        self.hooks: Any = None
        self.sched: Any = None
        self.keys_said = False


_REC = _RecState()


def note_request_in(rid: Any) -> None:
    """Called from ``handle_generate_request`` for EVERY incoming rid: GO arms the machine, ABORT ends a running one, everything else
    is two cheap string checks. Never throws."""
    try:
        if is_go_rid(rid):
            if enabled() and _REC.state == "idle":
                _REC.state = "armed"
                _REC.go_rid = str(rid)
                ACTIVE[0] = True
                try:   # formhp-cxxreckeep-1117: the reserved bytes at the recording's start (RECMEM at DONE)
                    import torch

                    _REC._rsv0 = int(torch.cuda.memory_reserved()) if torch.cuda.is_available() else 0
                except Exception:  # noqa: BLE001
                    _REC._rsv0 = 0
        elif is_abort_rid(rid) and _REC.state in ("armed", "run"):
            _fail("aborted by the boot", "abort")
    except Exception as exc:  # noqa: BLE001 -- recording only; never a refused request
        logger.warning("%s note_request_in: %s: %s", MARK, type(exc).__name__, exc)


def step(sched: Any, hooks: Optional[Hooks] = None) -> None:
    """One call per scheduler-loop iteration; never blocks; at most one transition. Never throws into the loop."""
    if not ACTIVE[0]:
        return
    st = _REC.state
    if st == "failed":
        if _REC.draining:
            _drain_step(sched, hooks if hooks is not None else SchedHooks())
        return
    if st in ("idle", "done"):
        return
    if hooks is None:
        hooks = SchedHooks()
    _REC.hooks, _REC.sched = hooks, sched
    try:
        if st == "armed":
            _from_armed(sched, hooks)
        else:
            _run_step(sched, hooks)
    except Exception as exc:  # noqa: BLE001 -- any unexpected error is a named BOOT FAIL, never a loop interruption
        _give_back_seat(sched, hooks)
        logger.error("%s BOOT FAIL by=%s: %s", MARK, type(exc).__name__, str(exc)[:300], exc_info=True)
        _fail(f"{type(exc).__name__}: {exc}", "error")


def status() -> dict:
    cur = _REC.cur
    return {"state": _REC.state, "done": _REC.state in ("done", "failed"), "ok": _REC.state == "done",
            "phase": cur.name if cur is not None else "", "pstate": _REC.pstate, "phase_idx": _REC.idx, "phases": len(_REC.phases),
            "fail": _REC.fail, "fail_kind": _REC.fail_kind, "nokey": list(_REC.nokey), "go": bool(_REC.go_rid), "draining": _REC.draining}


def drop_rec_outputs(reqs: list) -> list:
    """The batch WITHOUT the recording phases' requests; steering rids (GO / ABORT) PASS THROUGH -- their answers must reach the
    tokenizer manager or every boot dies with BOOT FAIL phase=go. The SAME list object when nothing has to be dropped."""
    if not ACTIVE[0]:
        return reqs
    kept = [r for r in reqs if not (is_rec_rid(getattr(r, "rid", None)) and not is_ctl_rid(getattr(r, "rid", None)))]
    return kept if len(kept) != len(reqs) else reqs


def reset_for_tests() -> None:
    _REC.reset()
    _cw.set_warm_ladder(None)
    _cw.set_sweep_group(None)
    _ENABLED[0] = None
    ACTIVE[0] = False


def _give_back_seat(sched: Any, hooks: Hooks) -> None:
    if _REC.token is not None:
        try:
            hooks.seat_exit(sched, _REC.token)
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s seat return: %s: %s", MARK, type(exc).__name__, exc)
        _REC.token = None


#: a drain that never sees its requests leave stops after this many loop iterations (the filter then ends anyway; named in the log)
DRAIN_MAX_ITERS = 100000


def _fail(msg: str, kind: str) -> None:
    """The one way into ``failed``. The phase's requests that are still in flight are NOT left to run beside the served traffic: the
    machine drains (abort on every rank, then wait until none lives), and ``ACTIVE`` (the output filter) stays until then."""
    _REC.fail = msg
    _REC.fail_kind = kind
    _REC.state = "failed"
    _emit_keys("FAILED kind=%s" % kind)
    rids = list(_REC.cur_rids)
    _REC.cur_rids = []
    if rids:
        _REC.draining = True
        _REC.drain_rids = rids
        _REC.drain_aborted = False
        _REC.drain_iter = 0
    else:
        ACTIVE[0] = False
        _release_held()


def hold_wait_req(sched: Any, req: Any) -> bool:
    """Called from ``Scheduler._add_request_to_queue`` ONLY while ``ACTIVE[0]``: the boot's WAIT request (rid ``WAIT_PREFIX``) is parked on a
    side list while the recording runs (armed / run / draining) and released into the queue by the run's end -- its HTTP answer is the
    event "the recording is over", so the HTTP side needs no poll. Every other request answers False at once and enters the queue as
    always (also while a WAIT is held). Never throws."""
    try:
        if is_wait_rid(getattr(req, "rid", None)) and (_REC.state in ("armed", "run") or _REC.draining):
            _REC.held.append(req)
            _REC.held_sched = sched
            return True
    except Exception as exc:  # noqa: BLE001 -- a failing hold only means the WAIT is queued now: the HTTP side then reads the status
        logger.warning("%s hold_wait_req: %s: %s", MARK, type(exc).__name__, exc)
    return False


def _release_held() -> None:
    """The run is over (``ACTIVE[0]`` is already False): the parked WAIT request(s) go into the queue and answer normally."""
    held, sched = _REC.held, _REC.held_sched
    _REC.held, _REC.held_sched = [], None
    for req in held:
        try:
            sched._add_request_to_queue(req)
        except Exception as exc:  # noqa: BLE001 -- the HTTP side's own timeout covers a request that could not be released
            logger.error("%s release of the held WAIT request %s failed: %s: %s", MARK, getattr(req, "rid", "?"), type(exc).__name__, exc)


def _drain_step(sched: Any, hooks: Hooks) -> None:
    """One loop iteration of the drain: the first one aborts the phase's requests (the same call on every rank, replicated rid list),
    every one reads the live lists; the filter ends -- and the parked WAIT request enters the queue -- when no recording request lives any
    more ON EVERY RANK: the end is a GROUP decision (``agree`` in every drain iteration, R11), because the release below puts a request
    into the waiting queue, and a rank that did it one iteration before another would form different batches (TP hang)."""
    _REC.drain_iter += 1
    gone_local = False
    try:
        if not _REC.drain_aborted:
            _REC.drain_aborted = True
            hooks.abort_rids(sched, list(_REC.drain_rids))
        live = hooks.live_rids(sched)
        gone_local = not any(rid in live for rid in _REC.drain_rids)
    except Exception as exc:  # noqa: BLE001 -- the drain never raises into the loop; it ends by the iteration cap at the latest
        logger.warning("%s drain: %s: %s", MARK, type(exc).__name__, str(exc)[:200])
    gone = hooks.agree(sched, gone_local)  # on EVERY rank in EVERY drain iteration, also after a local failure above
    if gone or _REC.drain_iter >= DRAIN_MAX_ITERS:
        if not gone:
            logger.warning("%s drain gave up after %d iterations: %d request(s) still live", MARK, _REC.drain_iter, len(_REC.drain_rids))
        _REC.draining = False
        ACTIVE[0] = False
        logger.info("%s drained after a failed recording (kind=%s): %d request(s) ended", MARK, _REC.fail_kind, len(_REC.drain_rids))
        _release_held()


def _group_form(sched: Any, hooks: Hooks, sa: Any, max_bs: int) -> tuple:
    """CX1B3 (review d): the FORM of the recording is decided ONCE by the group, never by a rank-local reading that could differ (env, ``cuda_graph_bs``): two votes, on every rank, in every case.
    Rungs: the flag vector 'bs is a rung' (a rank without a rung form says every bs is one), MIN over the ranks -> the group's rungs; all rungs = no ladder. Sweep: every rank must say on.
    The local readings are guarded with the safe default (dense / sweep off): a failed reading never skips a vote. -> (ladder or None, sweep)."""
    n = int(max_bs)
    flags = [True] * n
    local_sweep = False
    try:
        lad = _cw.ladder_for(sa, n)
        if lad:
            flags = [(b + 1) in lad for b in range(n)]
    except Exception as exc:  # noqa: BLE001
        logger.warning("%s ladder reading failed: %s: %s -- this rank votes 'every bs'", MARK, type(exc).__name__, str(exc)[:200])
    try:
        local_sweep = bool(_cw.sweep_local())
    except Exception as exc:  # noqa: BLE001
        logger.warning("%s sweep reading failed: %s: %s -- this rank votes 'sweep off'", MARK, type(exc).__name__, str(exc)[:200])
    agreed = hooks.agree_flags(sched, flags)
    sweep = bool(hooks.agree(sched, local_sweep))
    group = tuple(b + 1 for b, ok in enumerate(agreed) if ok)
    ladder = group if (0 < len(group) < n and n in group) else None
    return ladder, sweep


def _from_armed(sched: Any, hooks: Hooks) -> None:
    if _REC.go_rid in hooks.live_rids(sched):
        return  # the GO request is still in flight
    sa = getattr(sched, "server_args", None)
    max_bs = int(getattr(sa, "max_running_requests", None) or 1)
    window = int(getattr(sa, "speculative_draft_window_size", None) or 2048)
    block = int(getattr(sa, "speculative_num_draft_tokens", None) or 8)
    chunk = int(getattr(sa, "chunked_prefill_size", None) or 8192)
    if chunk <= 0:
        chunk = 8192
    _REC.max_bs = max_bs
    _REC.vocab = int(getattr(getattr(sched, "model_config", None), "vocab_size", None) or 32000)
    _REC.dims = (window, block, chunk)
    _REC.ladder, _REC.sweep = _group_form(sched, hooks, sa, max_bs)
    _cw.set_warm_ladder(_REC.ladder)   # CX1B3: before the plan -- the rungs only while ROUNDPAD proves itself at the padcheck phase
    _cw.set_sweep_group(_REC.sweep)
    _REC.cw_phases = list(_cw.plan(max_bs, window, block, chunk))
    _REC.phases = build_phases(max_bs, window, block, chunk)
    _REC.state = "run"
    _REC.idx = 0
    _REC.t_all = hooks.now()
    if _REC.ladder is None and max_bs > 8:
        # CX4B5: above 8 seats the explicit ladder (formhp_rows.seat_ladder, handed to --cuda-graph-bs-decode by tools/profiles/profconv/nf-nvfp4-b.env:171/215) is what makes the rung form work; none ->
        # every bs 1..max_bs is recorded (about twice the keys at 32 seats) -- named, so a start without the ladder is no surprise
        logger.warning("%s LADDER none at %d seats (cuda_graph_bs_decode=%s, group vote %s): every bs 1..%d is recorded (no ROUNDPAD rungs); NF_FORMB_SEATS=%d derives seat_ladder(%d) in the profile "
                       "unless the image's formhp_rows.py lacks it", MARK, max_bs, getattr(sa, "cuda_graph_bs_decode", None), "on" if _cw.rungs_on() else "rungs off (FLLIPER_FORMHP_CXXWARM_RUNGS / ROUNDPAD)", max_bs, max_bs, max_bs)
    cen = _REC.census = _cw.key_census(max_bs, _REC.ladder)
    logger.info("%s ON: %d phases (bs up to %d, greedy / model-default sampling / variants / narrow, queue intake) "
                "(scheduler-side, no HTTP) -- distinct keys %d (rungs %d: tail %d, prep %d, chain %d, selacc variants %d, sweep %s), bound %.0f s, rungs=%s",
                MARK, len(_REC.phases), max_bs, cen["keys"], cen["rungs"], cen["tail"], cen["prep"], cen["chain"], cen["variants"],
                "on" if _cw.sweep_on() else "off", _cw.budget_s(), ",".join(str(b) for b in _cw.warm_bs(max_bs)))


def _start_phase(sched: Any, hooks: Hooks) -> None:
    ph = _REC.phases[_REC.idx]
    _REC.seq += 1
    _REC.t_start = hooks.now()
    _REC.cur = ph
    _REC.cur_rids = []
    _REC.token = None
    _REC.pstate = "seat"  # the feed happens in the seat pass, once the seats are mapped


def _seat_pass(sched: Any, hooks: Hooks, ph: RecPhase) -> None:
    """Exactly one non-blocking ask + BOTH votes per loop iteration (the same number of collectives on every rank, R11)."""
    ready = False
    hard = False
    why = ""
    try:
        ready = bool(hooks.seat_ask(sched, ph.seats))
    except Exception as exc:  # noqa: BLE001 -- ANY exception is a hard refusal: both votes below must run on every rank, or the others hang in the all_reduce
        hard = True
        why = str(exc) if isinstance(exc, Refused) else f"{type(exc).__name__}: {exc}"
    ok_hard = hooks.agree(sched, not hard)
    all_ready = hooks.agree(sched, ready)
    if not ok_hard:
        name = ph.name
        _REC.cur = None
        _REC.cur_rids = []
        _REC.pstate = ""
        _fail(f"phase {name}: seats refused ({why if why else 'not all ranks agree'})", "seats")
        return
    if all_ready:
        _REC.token = ("seat", ph.seats)
        _feed_phase(sched, hooks, ph)
        return
    _timeout_check(sched, hooks, ph, seats_wait=True)


def _feed_phase(sched: Any, hooks: Hooks, ph: RecPhase) -> None:
    """ALL of the phase's requests in ONE inject_queue call -- one loop iteration, one process_input_requests."""
    specs: List[Dict] = []
    ok = True
    why2 = ""
    try:
        specs = phase_specs(ph, _REC.vocab, _REC.seq)  # inside the try: the vote below runs on every rank in every case
        hooks.inject_queue(sched, specs)
    except Exception as exc:  # noqa: BLE001 -- a throwing intake is a named BOOT FAIL through the vote
        ok = False
        why2 = f"{type(exc).__name__}: {exc}"
    if not hooks.agree(sched, ok):  # voted on EVERY rank, in every case
        name = ph.name
        _give_back_seat(sched, hooks)
        _REC.cur = None
        _REC.cur_rids = []
        _REC.pstate = ""
        _fail(f"phase {name}: feed failed ({why2 if why2 else 'not all ranks agree'})", "feed")
        return
    _REC.cur_rids = [s["rid"] for s in specs]
    _REC.pstate = "wait"
    try:
        _REC.t_feed = hooks.now()
    except Exception:  # noqa: BLE001 -- an instrument only
        _REC.t_feed = _REC.t_start


def _timeout_check(sched: Any, hooks: Hooks, ph: RecPhase, seats_wait: bool) -> None:
    """Every 64th step, the wall clock flips ONLY through the group vote (R11: never a rank-local clock decision)."""
    if _REC.iter % 64 != 0:
        return
    elapsed = 0.0  # a rank-local reading BEFORE the vote: a failed clock reads "not expired", the vote runs on every rank in every case
    timed_out = False
    try:
        elapsed = hooks.now() - _REC.t_start
        timed_out = elapsed > _cw.phase_timeout_s()
    except Exception as exc:  # noqa: BLE001
        logger.warning("%s timeout reading in phase %s failed: %s: %s", MARK, ph.name, type(exc).__name__, exc)
        elapsed, timed_out = 0.0, False
    if hooks.agree(sched, not timed_out):
        return
    name = ph.name
    _give_back_seat(sched, hooks)
    if seats_wait:
        _fail(f"phase {name}: seats not granted after {elapsed:.0f} s (FLLIPER_FORMHP_CXXWARM_PHASE_S)", "timeout")
    else:
        _fail(f"phase {name}: timeout after {elapsed:.0f} s (FLLIPER_FORMHP_CXXWARM_PHASE_S)", "timeout")
    logger.error("FORMHP-CXXWARM BOOT FAIL phase=%s by=timeout", name)


def _finish_phase(sched: Any, hooks: Hooks) -> None:
    ph = _REC.cur
    assert ph is not None
    _give_back_seat(sched, hooks)
    try:
        st = hooks.cxx_status(sched)
    except Exception as exc:  # noqa: BLE001 -- the per-phase check is a belt; the verdict reads the status again
        logger.warning("%s status after phase %s unavailable: %s: %s", MARK, ph.name, type(exc).__name__, exc)
        st = None
    try:  # a rank-local reading BEFORE a vote: a failure must leave a safe default, the vote below runs on every rank in every case
        dead = _cw.dead_keys(st)
    except Exception as exc:  # noqa: BLE001
        logger.warning("%s dead-key reading after phase %s failed: %s: %s", MARK, ph.name, type(exc).__name__, exc)
        dead = []
    for key, by in dead:
        # the FORMHP-CXXWARM prefix on purpose: the acceptance reader greps exactly this line format
        logger.error("FORMHP-CXXWARM BOOT FAIL key=%s by=%s (after phase %s)", key, by, ph.name)
    # the DEAD decision is group-wide (only the host rank holds keys, shadow ranks read None -> the local lists differ);
    # the vote runs on EVERY rank in EVERY phase end -- same number of collectives (R11), the log lines above stay local
    dead_ok = hooks.agree(sched, not dead)
    try:  # log line AFTER the vote: a rank-local failure of the clock must never skip the vote above
        t_end = hooks.now()
        seat_s = max(0.0, _REC.t_feed - _REC.t_start) if _REC.t_feed >= _REC.t_start else 0.0
        _REC.plog.append((ph.name, int(ph.bs), seat_s, max(0.0, t_end - _REC.t_start - seat_s)))   # the KEYS line's fit: seat wait and run per phase
        logger.info("%s phase=%s bs=%d seats=%d new=%d wall_s=%.1f", MARK, ph.name, ph.bs, ph.seats, ph.max_new, t_end - _REC.t_start)
    except Exception as exc:  # noqa: BLE001
        logger.warning("%s phase %s wall-time line failed: %s: %s", MARK, ph.name, type(exc).__name__, exc)
    try:  # log / status only
        _nokey_check(st, ph)
    except Exception as exc:  # noqa: BLE001
        logger.warning("%s no-key check after phase %s failed: %s: %s", MARK, ph.name, type(exc).__name__, exc)
    _REC.cur = None
    _REC.cur_rids = []
    _REC.pstate = ""
    _REC.idx += 1
    if (not dead_ok) and _cw.strict():
        _fail(f"dead key {dead[0][0]}" if dead else "dead key on another rank", "dead_key")


def _nokey_check(st: Optional[dict], ph: RecPhase) -> None:
    """NO-KEY finding (rang-local reading is harmless here, the verdict names it): a greedy / model-default / variant phase whose
    batch size has NO tail key at all in a non-empty status -- the batch of that size never formed."""
    if not st or not ph.name.startswith(("greedy-", "default-", "var")):
        return
    tail = st.get("tail") or {}
    if not tail:
        return
    for key in tail:
        if _cw._key_bs_narrow(key)[0] == int(ph.bs):
            return
    logger.error("%s phase=%s bs=%d NO-KEY: the batch of %d never formed (no tail key bs%d in the status; the verdict names it)",
                 MARK, ph.name, ph.bs, ph.bs, ph.bs)
    if ph.bs not in _REC.nokey:
        _REC.nokey = sorted(set(_REC.nokey) | {int(ph.bs)})


def _run_step(sched: Any, hooks: Hooks) -> None:
    _REC.iter += 1
    if _REC.cur is None:
        if _REC.idx >= len(_REC.phases):
            _catchup_or_done(sched, hooks)
        else:
            _start_phase(sched, hooks)
        return
    ph = _REC.cur
    if _REC.pstate == "seat":
        _seat_pass(sched, hooks, ph)
        return
    # the phase END is a GROUP decision (ONE agree vote per iteration, the same form as the drain end): a rank that ended the phase one
    # iteration before another would start the next phase / release requests earlier and the batches would differ (TP hang)
    gone_local = False
    try:
        live = hooks.live_rids(sched)
        gone_local = not any(rid in live for rid in _REC.cur_rids)
    except Exception as exc:  # noqa: BLE001 -- a failed reading votes "not gone"; the vote below runs on every rank in every case
        logger.warning("%s live-list reading in phase %s failed: %s: %s", MARK, ph.name, type(exc).__name__, str(exc)[:200])
    if hooks.agree(sched, gone_local):
        _finish_phase(sched, hooks)
        return
    _timeout_check(sched, hooks, ph, seats_wait=False)


def _more_phases(extra: List[Any], why: str = "catchup") -> None:
    _REC.appended[why] = _REC.appended.get(why, 0) + len(extra)
    for ph in extra:
        _REC.phases.append(from_cw_phase(ph))  # idx runs on into the appended phases


def _pad_gate(sched: Any, hooks: Hooks) -> bool:
    """CX1B3: ONE vote, once, when the planned phases are over and a rung ladder was recorded: is the padded round live (the padcheck phase's rounds ran padded)? Not live ->
    every bs the rungs left out gets its phases (package (a)); the boot does not go READY with in-between sizes that would learn live. True = phases were appended."""
    _REC.pad_checked = True
    local_ok = True  # no ladder / a rank without the worker (shadow rank) never vetoes; a reading that fails does not veto either (the verdict names what is missing)
    try:
        if _REC.ladder:   # the GROUP's ladder (voted at the start), never a rank-local reading
            st = hooks.cxx_status(sched)
            if st is not None:
                local_ok = _cw.padding_live(st)
    except Exception as exc:  # noqa: BLE001
        logger.warning("%s padcheck reading failed: %s: %s", MARK, type(exc).__name__, str(exc)[:200])
    if hooks.agree(sched, local_ok):   # EVERY rank votes, ladder or not (review d: an early return before the vote leaves the other ranks in the collective)
        return False
    if not _REC.ladder:
        return False
    ladder = tuple(_REC.ladder or ())
    window, block, chunk = _REC.dims
    logger.error("%s ROUNDPAD NOT LIVE after the padcheck phase (rounds not padded or switched off): the rungs %s alone would leave the in-between sizes to learn live -> every bs 1..%d is recorded",
                 MARK, ",".join(str(b) for b in ladder), _REC.max_bs)
    _cw.set_warm_ladder(None)
    _REC.ladder = None
    _REC.cw_phases = list(_cw.plan(_REC.max_bs, window, block, chunk))
    _REC.pad_fallback = True
    extra = [ph for ph in _REC.cw_phases if ph.bs not in ladder and not ph.name.startswith("padcheck")]
    if not extra:
        return False
    _more_phases(extra, "pad")
    return True


def _seg_gate(sched: Any, hooks: Hooks) -> bool:
    """CX1B3: ONE vote, once: does every warm rung hold all the selector-accept variants the sweep plans? A rung that does not gets its variant phases (real rows; the first real round of a
    variant captures it). True = phases were appended."""
    _REC.seg_checked = True
    flags = [True] * int(_REC.max_bs)   # sweep off (the group's decision) = nothing to check: this rank votes all-True, but it VOTES
    try:
        if _REC.sweep:
            st = hooks.cxx_status(sched)
            for bs, _have, _want in _cw.missing_variants(st, _REC.max_bs):
                if 1 <= int(bs) <= int(_REC.max_bs):
                    flags[int(bs) - 1] = False
    except Exception as exc:  # noqa: BLE001 -- a failed reading votes "complete"; the verdict names what is missing
        logger.warning("%s sweep-variant reading failed: %s: %s", MARK, type(exc).__name__, str(exc)[:200])
        flags = [True] * int(_REC.max_bs)
    agreed = hooks.agree_flags(sched, flags)
    miss = [i + 1 for i, ok in enumerate(agreed) if not ok]
    if not miss:
        return False
    window, block, _chunk = _REC.dims
    n = int(window) + 64
    logger.info("%s SWEEP left selacc variants out at bs %s -> their variant phases run", MARK, ",".join(str(b) for b in miss))
    extra: List[Any] = []
    for bs in miss:
        extra.extend(_cw.variant_phases(bs, n, block))
    _more_phases(extra, "seg")
    return True


def _catchup_or_done(sched: Any, hooks: Hooks) -> None:
    if not _REC.pad_checked and _pad_gate(sched, hooks):
        return
    if not _REC.seg_checked and _seg_gate(sched, hooks):
        return
    if _REC.attempt >= _cw.CATCHUP_ATTEMPTS:
        _done(hooks, sched)
        return
    try:
        st = hooks.cxx_status(sched)
    except Exception as exc:  # noqa: BLE001
        logger.warning("%s status for catch-up unavailable: %s: %s", MARK, type(exc).__name__, exc)
        st = None
    # rank agreement (R11): the SAME fixed vector on every rank -- four slots per bs 1..max_bs (tail wide, tail narrow, prep, tail with a penalty),
    # voted as an element-wise MIN over the inverted flags (OR over the ranks); EVERY catch-up pass votes, even a locally empty one.
    # The local reading before the vote is guarded: a failure leaves an all-False vector (safe default), the vote still runs.
    slots = [[False] * 4 for _ in range(int(_REC.max_bs))]
    try:
        warm = _cw.warm_keys(st) + _cw.missing_families(st, _REC.max_bs)
        warm, skipped = _cw.skip_ungranted(warm, st)
        if skipped:  # the seats-peak reading is local by design; it only trims THIS rank's vector
            logger.info("%s CATCHUP skipped bs%s: seats not granted", MARK, ",".join(str(b) for b in skipped))
        for kind, key in warm:
            bs, narrow = _cw._key_bs_narrow(key)
            if bs is None or not 1 <= int(bs) <= int(_REC.max_bs):
                continue
            slots[int(bs) - 1][2 if kind == "prep" else 3 if key.startswith(_cw.PEN) else (1 if narrow else 0)] = True
    except Exception as exc:  # noqa: BLE001
        logger.warning("%s catch-up reading failed: %s: %s -- this rank votes 'nothing warm'", MARK, type(exc).__name__, exc)
        slots = [[False] * 4 for _ in range(int(_REC.max_bs))]
    agreed = hooks.agree_flags(sched, [not f for row in slots for f in row])
    group = [not a for a in agreed]
    warm_g: List[Any] = []
    for i in range(int(_REC.max_bs)):
        bs = i + 1
        if group[4 * i]:
            warm_g.append(("tail", f"bs{bs}/track=True/interval=256"))
        if group[4 * i + 1]:
            warm_g.append(("tail", f"bs{bs}/track=True/interval=256/narrow"))
        if group[4 * i + 2]:
            warm_g.append(("prep", f"bs{bs}/block8/x"))
        if group[4 * i + 3]:
            warm_g.append(("tail", f"{_cw.PEN}bs{bs}/track=True/interval=256/narrow"))
    if not warm_g:
        _done(hooks, sched)
        return
    _REC.attempt += 1
    extra = _cw.catchup_phases(_REC.cw_phases, warm_g, _REC.attempt)
    logger.info("%s CATCHUP attempt=%d/%d warm=%d -> %d phase(s)", MARK, _REC.attempt, _cw.CATCHUP_ATTEMPTS, len(warm_g), len(extra))
    if not extra:
        _done(hooks, sched)
        return
    _more_phases(extra)


_FIXED = ("prewarm", "grow", "prime", "padcheck")


def _emit_keys(tag: str, wall: Optional[float] = None) -> None:
    """CX1B3 (review e): the boot's Soll line, ONCE, at the end of the recording -- done, failed or timed out: keys expected / found, the time split (fixed phases, seat wait, run, per rung), the
    sweep (ms, MiB), the catch-up, the phases the gates / the catch-up appended, the evictions, and a linear projection to 32 seats from the measured phases. Never raises, never
    reads the status of a machine that has no hooks yet. ``prefill_s`` / ``decode_s`` per rung: UNMEASURED -- no instrument splits them; ``seat_s`` + ``run_s`` are given."""
    if _REC.keys_said:
        return
    hooks, sched = _REC.hooks, _REC.sched
    if hooks is None or sched is None:
        return
    _REC.keys_said = True
    try:
        st = hooks.cxx_status(sched)
        if st is None:
            return
        tail, prep = len(st.get("tail") or {}), len(st.get("prep") or {})
        variants = sum(int(v) for v in (st.get("selacc_variants") or {}).values())
        found = tail + prep + (1 if st.get("chain") == "armed" else 0) + variants
        expected = int((_REC.census or {}).get("keys", 0))
        w = (hooks.now() - _REC.t_all) if wall is None else wall
        bound = _cw.budget_s()
        fixed = sum(a + b for n, _bs, a, b in _REC.plog if n.startswith(("prewarm", "grow", "padcheck")) and not n.startswith("growbs"))   # constant in the seat count
        scaling = sum(a + b for n, _bs, a, b in _REC.plog if n.startswith(("prime", "growbs")))                                          # grows with the seats (CX4B5)
        seat = sum(a for _n, _bs, a, _b in _REC.plog)
        run = sum(b for _n, _bs, _a, b in _REC.plog)
        catch = sum(a + b for n, _bs, a, b in _REC.plog if n.startswith("catchup"))
        per: dict = {}
        for n, bs, a, b in _REC.plog:
            if n.startswith(_FIXED) or n.startswith(("growbs", "catchup")):
                continue
            per[bs] = per.get(bs, 0.0) + a + b
        proj = None
        try:
            from flliper.srt import formhp_rows as _fr

            proj = _cw.project_s(sorted(per.items()), fixed, _fr.seat_ladder(32), scaling, 32.0 / max(1, int(_REC.max_bs)))
        except Exception:  # noqa: BLE001
            proj = None
        rungs = ",".join(str(b) for b in _cw.warm_bs(_REC.max_bs))
        app = _REC.appended
        logger.info("%s KEYS %s tail=%d prep=%d chain=%s selacc_variants=%d keys_found=%d keys_expected=%d wall_s=%.1f per_key_s=%.2f bound_s=%.0f %s fixed_s=%.1f seat_scaling_s=%.1f seat_wait_s=%.1f run_s=%.1f "
                    "prefill_decode=UNMEASURED rung_s=%s sweep_ms_sum=%.0f sweep_mib=%.1f catchup_s=%.1f appended=pad:%d,seg:%d,catchup:%d evicted=%d cap=%s families=%s max_per_bs=%s%s sweep_refused=%d proj_s32=%s rungs=%s padding=%s sweep=%s",
                    MARK, tag, tail, prep, st.get("chain"), variants, found, expected, w, w / max(1, found), bound, "WITHIN" if w <= bound else "OVER", fixed, scaling, seat, run,
                    ",".join(f"{b}:{t:.1f}" for b, t in sorted(per.items())), float(st.get("selacc_sweep_ms", 0.0) or 0.0), float(st.get("selacc_sweep_mib", 0.0) or 0.0), catch,
                    app.get("pad", 0), app.get("seg", 0), app.get("catchup", 0), int(st.get("selacc_evicted", 0) or 0), st.get("selacc_cap", "-"),
                    st.get("selacc_families", "-"), st.get("selacc_families_max_per_bs", "-"),
                    " FAMILIES_ABOVE_THE_CAP_ASSUMPTION_OF_2" if int(st.get("selacc_families_max_per_bs", 0) or 0) > 2 else "", int(st.get("selacc_sweep_refused", 0) or 0),
                    "n/a" if proj is None else "%.0f%s(%s)" % (proj, "[OVER %.0f s bound]" % bound if proj > bound else "[within]", "linear fit of %d rung(s), a projection over seat_ladder(32) = the 15 rungs tools/profiles/profconv/nf-nvfp4-b.env:166/171/215 derives from NF_FORMB_SEATS=32" % len(per)), rungs,
                    "fallback-every-bs" if _REC.pad_fallback else ("rungs" if _REC.ladder else "off"), "on" if _REC.sweep else "off")
    except Exception as exc:  # noqa: BLE001 -- a log line only
        logger.warning("%s KEYS line failed: %s: %s", MARK, type(exc).__name__, str(exc)[:200])


def keep_bytes() -> int:
    """formhp-cxxreckeep-1117 (P2B22 a399b444bc: 67x ``CXXWARM BOOT FAIL ... recording failed: OutOfMemoryError ... 19 MiB free`` + a SEGGRAPH
    selacc capture OOM, CXXREC 242 s instead of 120 s, 7 selacc variants missing -- the give-back of the prefill room handed the card's last bytes to the
    expert rows while the recordings still allocated their graph pools, an allocation no book carried): the recordings' booked need while the boot's
    recording runs -- ``FLLIPER_FORMHP_CXXREC_KEEP_MIB`` (default 1024; 0 = nothing booked) -- the give-back keeps it free. 0 once the recording is done /
    failed / not running. The measured growth is named at DONE (``RECMEM``) so the posten follows the measurement."""
    try:
        if not ACTIVE[0] or _REC.state in ("idle", "done", "failed"):
            return 0
        return max(0, int(os.environ.get("FLLIPER_FORMHP_CXXREC_KEEP_MIB", "1024") or 0)) << 20
    except Exception:  # noqa: BLE001
        return 0


def _recmem_line() -> None:
    """formhp-cxxreckeep-1117: the recording's measured device growth (reserved now - reserved at the start, and the peak) -- the posten's measurement."""
    try:
        import torch

        if not torch.cuda.is_available():
            return
        r0 = int(getattr(_REC, "_rsv0", 0) or 0)
        r1 = int(torch.cuda.memory_reserved())
        pk = int(torch.cuda.max_memory_reserved())
        logger.info("%s RECMEM reserved_start_mib=%.0f reserved_end_mib=%.0f growth_mib=%.0f peak_mib=%.0f booked_keep_mib=%d (FLLIPER_FORMHP_CXXREC_KEEP_MIB)", MARK,
                    r0 / 2**20, r1 / 2**20, (r1 - r0) / 2**20, pk / 2**20, int(os.environ.get("FLLIPER_FORMHP_CXXREC_KEEP_MIB", "1024") or 0))
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _done(hooks: Hooks, sched: Any = None) -> None:
    _recmem_line()
    _REC.state = "done"
    _REC.ok = True
    ACTIVE[0] = False
    _release_held()
    wall = hooks.now() - _REC.t_all
    logger.info("%s DONE phases=%d wall_s=%.1f", MARK, len(_REC.phases), wall)
    _emit_keys("DONE", wall)
