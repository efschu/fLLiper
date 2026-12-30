# SPDX-License-Identifier: Apache-2.0
"""FORMHP-CXXRUN (cxx-dauerschleife-1105, stage S1): the decode round as a RUN of the C++ round engine -- K rounds back to back without
Python, Python only at EVENTS.
Plan.

What it is. The Python half of the engine's RUN mode (formhp_round_loop.h: ``formhp_rl_submit(run=1)``, the built-in steady gate
``formhp_rl_gate_steady``, ``formhp_rl_boundary_request``) -- the part the module docstring of formhp_round_loop.py lists as "Stage 3 --
ROUND RUN, NOT WIRED YET (c)". The engine thread runs round R, R+1, ... of ONE program on its own; between two rounds it does only C++:

  HOST   run.pause          §14: the round-boundary pause (``request_pause`` / ``paused_round`` / ``resume_pause``): the first round >=
                            the request waits HERE, before any op -- the scheduler thread's boundary work (the swap COMMIT) is queued on
                            the engine's stream between round R - 1 and R, and the run goes on (no run end)
  SPIN64 run.backpressure   the slot round R writes is free: Python consumed round R - ring (the only wait on Python, and only when the
                            consumer is ring - lag rounds behind -- physics: a slower consumer than card cannot be buffered forever)
  SPIN64 run.lag            round R - lag is published (seq word): at most ``lag`` rounds in flight, the gate can read R - lag
  GATE   gate.steady        boundary word (an EVENT from any thread) / stop id in round R - lag's committed tokens / a row's length
                            bound (KV reservation, max_new_tokens) / the draft-window mapper's free bound / the grant -> DECLINE before
                            any stream op of round R: the RUN ends cleanly at a round boundary
  <body>                    the round's stream ops (the recorded program of the round: stage S2 composes verify + tail; the CPU tests
                            a host-simulated round) -- device-resident: round R + 1's inputs are round R's device outputs
  ring copies + WRITE64     the round's results into the mapped RESULT RING (formhp_cxx_tail.ResultRing), seq word last, fenced

Python (the scheduler thread, whenever it has the GIL) consumes the ring LAGGED and never blocks the engine: :meth:`RunDriver.poll`
takes every published slot (seq == round + 1), hands a copy to ``on_round`` (stage S3: the decode result processing -- output ids,
finish state, stop strings, streaming, radix/KV bookkeeping) and moves the consumer word. An event (new request, abort, finish by stop
string, room change, swap flip, retract, KV step, grammar, adaptive-K change) is :meth:`request` -> the boundary word -> the gate
declines at the NEXT round start; :meth:`step` / :meth:`finish` drain every issued round and return a :class:`RunEnd` naming why.
Overshoot: a stop id is seen ``lag`` rounds late (the gate reads R - lag), so up to lag - 1 rounds run past it -- exactly the
overlap scheduler's own one-round overshoot at lag 2; their tokens for the finished row are dropped by the consumer (the scheduler
does that today: ``req.finished()`` in process_batch_result_decode).

Named fallback (``by=``), never silent: stage off (``FLLIPER_FORMHP_CXXLOOP_RUN=0`` or ``FLLIPER_FORMHP_CXXLOOP=0``), disabled after an
engine error, rows / stop ids beyond the gate's arrays, a first round below ``lag``, no program, a busy engine. Any of them = today's
path (the Python round, or the armed CXXLOOP tail command) for that round.

Instruments (design rules §3b/§3c): ``FORMHP-CXXRUN ON spec=.. lag=.. ring=.. grant=..`` / ``FORMHP-CXXRUN OFF by=..`` once;
``FORMHP-CXXRUN rank=.. spec=.. run=.. first=.. rounds=.. end=.. why=.. row=.. value=.. events=.. period_ms=p50/p90(n=..,unseen=..)
host_ms=p50/max spin_ms=p50 issue_ms=p50 lag_max=.. fallbacks=.. slow_ops=name:rounds/ms`` per run (§14: period = the CARD's round from the
seq-word publish times the lag spin observed, issue = the host's issue period; §27 slow_ops = per op name the rounds >= SLOWOP_MS host and
their slowest op's ms; ``FORMHP-CXXRUN SLOWOP round host_ms op kind name op_ms rest_ms`` per such round, at most SLOWOP_PER_S a second) (every ``FLLIPER_FORMHP_CXXRUN_EVERY`` runs, errors and the first four always); FEATURE-EFFECT
``cxxloop-run`` (S2b (4): metric = the effective round (the card's round, publish to publish -- §14) MINUS the best round of that batch size,
formb-bestwerte.md bs1 17.5 / bs6 37.9 ms, between them linear; target 0.5 ms, physics 0; components period_ms_bs<n>, host_ms (engine
issue outside its waits, target 0.5 = ROUNDGAP), spin_ms); FORMHP-DSTEP keeps writing on RUN rounds (one begin/end per consumed round,
rows = bs x block like the Python round, values ``run_period`` / ``run_host`` / ``run_lag``); DECODE-HOST-SPLIT (``tag=run``) and
FORMHP-ROUNDGAP (``tag=run``: the engine's gap from the trace) per consumed round. No device sync and no host step other than the gate
in the round program (tested).

Switches (default ON): ``FLLIPER_FORMHP_CXXLOOP_RUN`` (under ``FLLIPER_FORMHP_CXXLOOP``), ``FLLIPER_FORMHP_CXXRUN_LAG``
(2), ``FLLIPER_FORMHP_CXXRUN_GRANT`` (256 rounds: the KV STOCK of a RUN -- S-E1 B1, nothing in the scheduler thread extends it; the offer reserves it once, the engine consumes it round by round, an empty stock ends the RUN by name ``stock_empty``),
``FLLIPER_FORMHP_CXXRUN_EVERY`` (16), ``FLLIPER_FORMHP_CXXRUN_SLOWOP_MS`` (§27: 20 ms; 0 = no SLOWOP line).
formhp-runstall-1108: ``FLLIPER_FORMHP_RUNSTALL`` (default on) / ``_MS`` (50) / ``_PER_MIN`` (12): one ``FORMHP-RUNSTALL`` line per in-RUN card
idle above the threshold (class from the round's own spins, spin split bp / lag / after-lag, commit lists, inflight, consumer gap, swap
job), SUMMARY for the capped rest; the op ahead of the bp spin carries TAG_PRE and the RUN program clears the reserved tags 1-3 on the
recorded body segments (they had overwritten the spins' stamps: every lag wait read as back-pressure).

Fremdprojekte: Basalt (MIT, Basalt @b9f9b125) generate.cpp:9994-10457 (the decode loop in C++, cancel / EOS checked at
the round boundary: ``halted()`` 6452, an atomic ``stop_req``), the stdin reader + ``try_next_line`` (admission at window boundaries,
7152) -- the shape; Basalt still syncs the host every round (verify.cpp:4027 run_end) -- here the accept is device-resident and the
gate reads the ring lagged. In-house: formhp_round_loop (engine, RUN, steady gate, HostSimDriver), formhp_cxx_tail.ResultRing.
"""

from __future__ import annotations

import ctypes
import itertools
import logging
import os
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from dataclasses import replace as _dc_replace
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

from flliper.srt import formhp_anlauf as _anlauf_mod
from flliper.srt.speculative import formhp_pyshare as _pys   # formhp-pyshare-1109: stdlib-only counters
from flliper.srt.speculative import formhp_round_loop as rl

logger = logging.getLogger(__name__)

MARK = "FORMHP-CXXRUN"

#: tuisignal-1109 A1: the process-wide composition generation counter (RunDriver.new_gen); next() on an itertools.count is atomic under the GIL
_GEN = itertools.count(1)
FE_NAME = "cxxloop-run"
#: §14 (230cz: ``period_ms=0.48`` / FE ``cxxloop-run p50=-17.0`` against a ~20 ms card round): the engine trace's ``t_begin_ns`` difference is
#: the HOST's issue period -- the first ``lag`` rounds of a run issue back to back. The card's round comes from the publish times of the
#: seq words, observed by the engine's own lag spin (``run.lag`` spins on round R - lag's seq word): the two spins carry these trace tags,
#: and a lag spin that WAITED (> WAIT_NS after the back-pressure spin) ended at round R - lag's publish (within the spin's pause).
TAG_BP, TAG_LAG = 1, 2
#: formhp-runstall-1108: the op right BEFORE the back-pressure spin (the commit's host op, else the pause) carries TAG_PRE -- its end is the bp
#: spin's start, so the bp spin's OWN wait is t_bp - t_pre (no longer derived as "all spin minus the lag spin").
TAG_PRE = 3
#: formhp-runstall-1108 (230v7t: FORMHP-HOSTIDLE rest_ms 0 in every line, DECODEOWN bp_ms_per_min p50 26309 = 44 % of the minute "back-pressure"):
#: the recorded body segments carry tag = their segment number (formhp_round_record._end_seg ``tag=min(seg, 15)``), so seg1 / seg2 overwrote
#: tag_ns[TAG_BP] / tag_ns[TAG_LAG] with body launch times -- t_lag - t_bp measured two graph launches, bp_wait = the whole lag spin. The RUN
#: program clears these reserved tags on every op it does not own (nobody reads segment tags of a RUN round).
RESERVED_TAGS = frozenset((TAG_BP, TAG_LAG, TAG_PRE))
WAIT_NS = 2000
#: qwen-1224: a lag spin that took less than this part of the back-pressure wait in front of it did not wait, it was only passed through, slowly behind a long nap (:func:`classify_idle`)
LAG_PART = 0.05
TARGET_HOST_MS = 0.5
U64 = 0xFFFFFFFFFFFFFFFF
#: S2b (4): the yardstick of the RUN -- the effective round against the best round ever measured (formb-bestwerte.md:
#: bs1 17.5 ms, bs6 37.9 ms, Image 230bw / 04.11. clean measurement); other batch sizes linear between the two (interpolated, named so)
BEST_ROUND_MS = {1: 17.5, 6: 37.9}
#: the FE metric's target: the engine may add at most the ROUNDGAP target over the best round (physics: 0 -- the card's round itself)
TARGET_EXCESS_MS = 0.5


def best_round_ms(rows: int) -> float:
    """The best effective decode round of ``rows`` requests (formb-bestwerte.md); between / beyond bs1 and bs6 linear (interpolated)."""
    r = max(1, int(rows))
    if r in BEST_ROUND_MS:
        return BEST_ROUND_MS[r]
    a, b = BEST_ROUND_MS[1], BEST_ROUND_MS[6]
    return a + (b - a) * (r - 1) / 5.0

#: formhp-pauseresume-1108: ``formhp_rl_host_pause`` found no resume within its timeout (ENGINE_ERRORS -1006)
PAUSE_TIMEOUT_CODE = -1006
#: op kinds that queue no stream work (formhp_round_loop.cpp round_once: they do not set ``issued``) -- ahead of the pause they leave a clean boundary
_NO_ISSUE_KINDS = frozenset((rl.OP_HOST, rl.OP_GATE, rl.OP_SPIN64, rl.OP_SYNC, rl.OP_STAMP, rl.OP_NOP, rl.OP_STAGE64))

WHY = {0: "-", 1: "boundary", 2: "stop_id", 3: "length", 4: "mapper", 5: "grant", 6: "ring", 7: "all_retired"}
#: event name -> boundary bit (requester mask in FormhpRlSteadyGate.boundary)
EVENTS: Tuple[str, ...] = ("new_request", "abort", "finish", "room", "swap", "retract", "kv_step", "grammar", "adaptk", "user", "zc",
                           "window")
EVENT_BIT: Dict[str, int] = {name: 1 << i for i, name in enumerate(EVENTS)}

_SAID: Dict[str, bool] = {}
_FE_REG = {"done": False}


def _num(name: str, default: float) -> float:
    try:
        return float(rl._env(name, str(default)))
    except ValueError:
        return float(default)


def stage_on() -> bool:
    """``FLLIPER_FORMHP_CXXLOOP_RUN`` under ``FLLIPER_FORMHP_CXXLOOP`` (both default on)."""
    return rl.stage_on("run")


def default_lag() -> int:
    return max(1, int(_num("FLLIPER_FORMHP_CXXRUN_LAG", 2)))


def default_grant() -> int:
    return max(1, int(_num("FLLIPER_FORMHP_CXXRUN_GRANT", 256)))


def every() -> int:
    return max(0, int(_num("FLLIPER_FORMHP_CXXRUN_EVERY", 16)))


def events_of(mask: int) -> List[str]:
    return [name for name, bit in EVENT_BIT.items() if mask & bit] + ([f"0x{mask & ~((1 << len(EVENTS)) - 1):x}"]
                                                                       if mask & ~((1 << len(EVENTS)) - 1) else [])


def _say_once(key: str, msg: str, *args: Any) -> None:
    if not _SAID.get(key):
        _SAID[key] = True
        logger.info(msg, *args)


def stamp_on() -> bool:
    """formhp-round-stamp-1111 step 2: ``FLLIPER_FORMHP_ROUND_STAMP`` (default ON; ``0/false/off/no`` = off). The registration stands in
    ``formhp_environ`` (step 1); this reader keeps the round-loop module free of the control import. Off: ``post_submit`` ignores the stamp
    (the post rides the next head = today's pause way), counted ``stamp_fallback`` and named -- never a silent coherence break."""
    return str(os.environ.get("FLLIPER_FORMHP_ROUND_STAMP", "1")).strip().lower() not in ("0", "false", "off", "no")


def engine_to_cursor(r: int, plan_base: int) -> int:
    """Engine round -> cursor round: the SAME offset ``formhp_df_run`` computes at the plan (``plan_base = rt._cursor.round - F``, df_run §
    the window plan's round_base); one conversion for both worlds, no second formula."""
    return int(r) + int(plan_base)


def at_rest(drv: Any) -> bool:
    """No round of this driver is on its way: it runs none, or a round waits at its pause and every round in front of it is consumed. A pause that is reached (``paused_round``) says only that those are LAUNCHED: up to
    ``lag`` of them still run, and the last ones may not have begun on the other cards. Only at rest may a change of the expert table hold "from the next round on": before that the next round differs from card to card.

    The first round of a RUN is no exception, though ``consumed`` names it from the start while the round in front of it, launched from Python, may still run: a switch is announced behind a consumed round of the RUN at the
    earliest, and the scheduler's loop has taken that other round's result by then."""
    if getattr(drv, "running", None) is None:
        return True
    p = drv.paused_round()
    return p is not None and int(drv.consumed.value) >= int(p)


def post_issue_rule(round_head: int, at_round: int, seq: int, done: int) -> str:
    """The decision table of the round-head post (the Python reference of ``rl_post_issue`` in ``formhp_round_loop.cpp`` -- the C++ mirrors
    it one by one; review B1). ``round_head`` is the engine's head marker (its round + 1; 0 = Python's own apply, no stamp rule), ``at_round``
    the stamp WORD ``R | (strict << 63)`` (0 = none). -> ``idle`` for ``seq == done`` (nothing pending), ``issue`` for no stamp / Python apply
    / the head exactly on R, ``defer`` for heads BEFORE R (pending, nothing else), past R: an UNSTRICT post is issued anyway and only counted
    (``issue_late`` -- a missed head never strands a plain post, review B1), a STRICT one is held for the Python fallback (``late``; strict is
    for the coupled COMMITs of step 3)."""
    if int(seq) == int(done):
        return "idle"
    w = int(at_round)
    if w & rl.POST_VOID:
        return "void"                    # formhp-nohalt-1120: withdrawn by Python -- dropped at any look (done = seq, nothing issued)
    strict = bool(w >> 63)
    held = bool(w & rl.POST_HELD)
    at = w & rl.POST_ROUND_MASK
    rh = int(round_head)
    if at == 0 or rh == 0:
        return "held" if held else "issue"   # a held post is never issued by Python's own apply (rh == 0): its peer record is not out
    if rh < at:
        return "defer"
    if rh == at:
        return "wait" if held else "issue"   # formhp-nohalt-1120: AT the head a held post waits for the release (then issues), or is voided
    return "late" if strict else "issue_late"


def _fe_verdict(f: Any, win_s: float) -> Tuple[str, str, str]:
    """S2b (4): the effective RUN round per batch size against the best round (formb-bestwerte.md), not against the previous boot."""
    parts, worst = [], None
    for key in sorted(k for k in f.samples if k.startswith("period_ms_bs")):
        vals = f.samples.get(key) or []
        if not vals:
            continue
        rows = int(key[len("period_ms_bs"):] or 1)
        p50, best = _pq(vals, 0.5), best_round_ms(rows)
        parts.append(f"bs{rows} p50 {p50:.2f} ms vs best {best:.1f} ({p50 - best:+.2f})")
        worst = max(worst if worst is not None else -1e9, p50 - best)
    if worst is None:
        return "OK", "no RUN round in the window", ""
    verdict = "OK" if worst <= TARGET_EXCESS_MS else "BELOW_BEST"
    return verdict, "; ".join(parts) + f" (target <= best + {TARGET_EXCESS_MS} ms)", ""


def _fe() -> None:
    if _FE_REG["done"]:
        return
    try:
        from flliper.srt import feature_effect as fe

        # S2b (4): the metric is the user's quantity -- the effective round (round start to round start on the engine) minus the best
        # round of that batch size; components: period_ms_bs<n> (the effective round itself), host_ms (engine issue time outside its
        # waits, target 0.5 = ROUNDGAP), spin_ms (engine waits on the card / the consumer: > 0 = the card is the bound, wanted)
        fe.register(FE_NAME, "eff_round_minus_best_ms", TARGET_EXCESS_MS, 0.0, cost="engine thread: gate + op issue per round",
                    physics_src="the card's round itself (formb-bestwerte.md bs1 17.5 / bs6 37.9 ms)", verdict_fn=_fe_verdict)
        _FE_REG["done"] = True
    except Exception:  # noqa: BLE001 -- an instrument never breaks its caller
        pass


def _fe_observe(value: float, key: str) -> None:
    try:
        from flliper.srt import feature_effect as fe

        fe.observe(FE_NAME, value, key)
    except Exception:  # noqa: BLE001
        pass


SLOWOP_PER_S = 4
#: §31: rounds per FORMHP-CXXRUN GAPSPLIT line
GAPSPLIT_EVERY = 256


_SLOWOP_MS: List[float] = []


def slowop_ms() -> float:
    """§27 ``FLLIPER_FORMHP_CXXRUN_SLOWOP_MS`` (default 20): a RUN round with at least this much engine host time (issue outside the card
    waits) names its slowest op (FORMHP-CXXRUN SLOWOP); 0 = off. Read once per process (review s27 L4: called every RUN round;
    ``reset_for_tests`` / ``_SLOWOP_MS.clear()`` reads it again)."""
    if _SLOWOP_MS:
        return _SLOWOP_MS[0]
    try:
        v = float(os.environ.get("FLLIPER_FORMHP_CXXRUN_SLOWOP_MS", "20") or 20.0)
    except ValueError:
        v = 20.0
    _SLOWOP_MS.append(v if v > 0 else float("inf"))
    return _SLOWOP_MS[0]


#: kind numbers of the engine ops -> names (review s27 L2: the engine module's own table)
_KIND_NAMES = rl.OP_NAMES


def _fe_count(key: str) -> None:
    try:
        from flliper.srt import feature_effect as fe

        fe.count(FE_NAME, key)
    except Exception:  # noqa: BLE001
        pass


def _split_run(round_no: int, period_ms: Optional[float], host_ms: float, spin_ms: float) -> None:
    """S2b (4): DECODE-HOST-SPLIT keeps writing on RUN rounds -- tagged ``run``, values from the engine trace (the Python spans of the
    round do not exist: no Python runs per round)."""
    try:
        from flliper.srt.managers.scheduler_components import decode_host_split as h58

        sp = h58.active_split()
        if sp is not None and callable(getattr(sp, "run_round", None)):
            sp.run_round(round_id=round_no, period_ms=period_ms, host_ms=host_ms, spin_ms=spin_ms)
    except Exception:  # noqa: BLE001
        pass


def _beside_the_writer(end_ns: Optional[int], ms: float) -> None:
    """FORMHP-L3-PASS-FIRST: its line of the minute says how long the rounds of answers are while the disk store's writer works, and in its pauses."""
    pf = sys.modules.get("flliper.srt.mem_cache.l3_pass_first")        # (loaded with the scheduler. To load it here would hold a round up, and without it there is no writer)
    if pf is not None:
        try:
            pf.answer_round(end_ns, ms)
        except Exception:  # noqa: BLE001 -- an instrument
            pass


def _roundgap_run(gap_ms: float) -> None:
    """S2b (4): FORMHP-ROUNDGAP keeps measuring under RUN -- the ENGINE's gap between two rounds (trace), tagged ``run``."""
    try:
        from flliper.srt import formhp_roundgap as rg

        rg.run_gap(gap_ms)
    except Exception:  # noqa: BLE001
        pass


def _decodeown_bp(rows: int, ms: float, lag_ms: float = 0.0, probe: Any = None) -> None:
    try:
        from flliper.srt.speculative import formhp_decodeown as _do

        _do.note_bp(int(rows), float(ms or 0.0), float(lag_ms or 0.0))
        if probe is not None:
            n = _do.probe_due()
            if n:
                _do.bp_probe(n, *probe())  # the 8-tuple is built only on a sampled round
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _decodeown_note(name: str, n: int = 1) -> None:
    try:
        from flliper.srt.speculative import formhp_decodeown as _do

        _do.note(name, n)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _dstep_round(rows: int, period_ms: Optional[float], host_ms: Optional[float], lag: int) -> None:
    """FORMHP-DSTEP keeps writing on RUN rounds (§3b): one begin/end per consumed round + the run's own values. ``rows`` = bs x block
    (the DFlash round's own DSTEP rows: evaluators take bs = rows / 8)."""
    try:
        from flliper.srt import formhp_dstep as ds

        ds.begin(rows)
        if period_ms is not None:
            ds.value("run_period", period_ms)
        if host_ms is not None:
            ds.value("run_host", host_ms)
        ds.value("run_lag", float(lag))
        ds.end()
    except Exception:  # noqa: BLE001
        pass


def _pq(vals: List[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return s[min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))]


@dataclass
class RoundOut:
    """One consumed round (copies: the slot is reused after the consumer word moves)."""

    round: int
    tokens: Any   # [rows * block] (ring tok dtype)
    commit: Any   # [rows] int32
    bonus: Any    # [rows] int32
    nsl: Any      # [rows] int64
    rows: int = 0  # S-E1: the rows of the composition that issued this round (0 = the RUN's own)
    epoch: int = 0  # S-E1 step 1: E of the round (the engine's commit epoch when it issued it; 0 = not stamped)
    gen: int = 0    # S-E1 step 1: the generation of the row table the round was composed from (0 = not stamped)


@dataclass
class RunEnd:
    status: str              # done / declined / error / stopped
    why: str                 # WHY name (declined), "-" otherwise
    why_row: int
    why_value: int
    events: List[str]        # the boundary requesters (declined by boundary)
    first_round: int
    rounds: int              # rounds fully issued by the engine (all consumed when the RunEnd is returned)
    next_round: int          # the round today's path takes next
    error: Optional[str] = None
    payloads: List[Any] = field(default_factory=list)


class RunDriver:
    """One RUN-capable round program per key on one :class:`formhp_round_loop.Engine` + its :class:`ResultRing`.

    ``on_round(RoundOut)`` runs on the caller's thread inside :meth:`poll` (the scheduler thread in S3), never on the engine thread.
    """

    def __init__(self, engine: Any, ring: Any, *, rows: int, block: int, on_round: Callable[[RoundOut], None], lag: Optional[int] = None,
                 grant: Optional[int] = None, stop_ids: Sequence[int] = (), max_len: Optional[Sequence[int]] = None,
                 reserve: Optional[int] = None, mapper_lb: int = 0, mapper_per_round: int = 0, live_event: int = 0, spec: str = "dflash",
                 rank: int = 0, L: Optional[ctypes.CDLL] = None):
        self.engine = engine
        self.ring = ring
        self.L = L or engine.lib
        # §45: the card's own begin / end of every RUN round (%globaltimer; the sim stream's clock in CPU tests) -- None = not armed
        self.stamps: Optional[CardStamps] = card_stamps_for(engine)
        self.switch_clean = False
        self.rows = int(rows)
        self.rows0 = int(rows)   # S-E1: the rows of the program the RUN started with (``rows`` follows the composition from a switch on)
        self.comps: List[Tuple[int, int]] = []     # (first round, rows) of every program switch of this RUN, in order
        self.pending_switch: Optional[Tuple[int, int, Any]] = None   # (pid, rows, keep) asked of the engine, not yet seen done
        self.switches = 0
        self.leave_on = False   # S-E1: the scheduler sets it before a start when the worker can compose a successor (``cxxrun_switch``)
        self.block = int(block)
        self.on_round = on_round
        self.lag = int(lag if lag is not None else default_lag())
        self.grant_n = int(grant if grant is not None else default_grant())
        self.spec = str(spec)
        self.rank = int(rank)
        self.live_event = int(live_event)
        self.disabled: Optional[str] = None
        if int(getattr(engine, "ring", ring.ring)) != int(ring.ring):
            self.disabled = f"engine ring {engine.ring} != result ring {ring.ring}"
        if self.lag >= int(ring.ring):
            self.disabled = f"lag {self.lag} >= ring {ring.ring}"
        self.gate = rl.SteadyGateC()
        self.commit: Optional[rl.Commit] = None   # S-E1 step 3: attach_commit()
        g = self.gate
        g.ring_host, g.slot_bytes, g.ring_n = int(ring.host), int(ring.slot_bytes), int(ring.ring)
        g.off_tokens, g.off_commit, g.off_nsl = int(ring.off_tokens), int(ring.off_commit), int(ring.off_nsl)
        # S-E1 step 1: the gate stamps E and the composition's generation into every issued round's slot (a ring without header room: no stamp, the old mapping)
        self.stamped = hasattr(ring, "off_epoch") and hasattr(ring, "gen") and hasattr(ring, "epoch")
        if self.stamped:
            g.off_epoch, g.off_gen, g.slot_stamp = int(ring.off_epoch), int(ring.off_gen), 1
        self.gen_rows: Dict[int, int] = {}   # generation -> rows of that composition (the consumer maps a consumed round by its slot's generation)
        self.gen_unknown = 0                 # consumed rounds whose slot carried no known generation (mapped by the switch word as before)
        self.gen_mismatch = 0                # consumed rounds whose slot generation disagreed with the switch-word mapping (DEFECT, the slot wins)
        g.rows, g.block, g.lag = self.rows, self.block, self.lag
        self.set_stop_ids(stop_ids)
        self.set_max_len(max_len if max_len is not None else [1 << 62] * self.rows)
        g.reserve = int(reserve if reserve is not None else self.block * (self.lag + 1))
        g.mapper_lb, g.mapper_per_round = int(mapper_lb), int(mapper_per_round)
        self.consumed = ctypes.c_uint64(0)   # the next round Python will consume
        # the engine's back-pressure word = consumed + ring (offset so the spin's value round + 1 never wraps below round ring)
        self._bp_word = ctypes.c_uint64(0)
        self.payloads: Deque[Any] = deque()  # event payloads (append / popleft are atomic)
        self.programs: Dict[int, rl.Program] = {}
        self.running: Optional[Tuple[int, int]] = None  # (pid, first_round)
        self.n_runs = 0
        self.stale_events: Dict[str, int] = {}    # S-E1 M-a: runs ended for ``why`` while a boundary bit was pending (cleared with the run)
        self.stale_by_event: Dict[str, int] = {}
        self.fallbacks: Dict[str, int] = {}
        self._period: List[float] = []
        self._host: List[float] = []
        self._spin: List[float] = []
        self._lag_max = 0
        self._last_begin: Optional[int] = None
        self._last_end: Optional[int] = None
        self._issue: List[float] = []        # the host's issue period (t_begin difference) -- NOT the round
        # §14: the round-boundary pause (formhp_rl_host_pause, the first op of every RUN round): the scheduler thread's boundary work
        # (the swap COMMIT) inside a run, without its end
        self.pause = rl.PauseC()
        self.pause.timeout_ns = int(float(os.environ.get("FLLIPER_FORMHP_CXXRUN_PAUSE_TIMEOUT_S", "30")) * 1e9)
        # formhp-runwake-1109: the pause writes the engine's wake fd when a round reaches it and, while it waits there, for every round before it that gets
        # published (the geometry of the result ring + the address of ``consumed``); fd + 1 (0 = none)
        self.pause.wake_fd1 = int(getattr(engine, "wake_fd", -1)) + 1
        self.pause.ring_host, self.pause.slot_bytes, self.pause.ring_n = int(ring.host), int(ring.slot_bytes), int(ring.ring)
        self.pause.consumed = ctypes.addressof(self.consumed)
        if self.pause.wake_fd1:   # review B1: the pause rings the TP peers' doorbells itself (the engine thread; this rank's Python thread may block in the TP broadcast)
            from flliper.srt import formhp_runwake as _rwk

            self.pause.door = ctypes.addressof(_rwk.door())
        self.pauses = 0
        self.pause_ms: List[float] = []
        self._paused_rounds: Dict[int, float] = {}
        # §24 the pause's price split (FORMHP-SWAP-RUNCAD): card_ms = the card's loss over the 7 rounds around a pause against the median
        # issue period before it (the engine's wait pause_ms also holds the rounds in flight the card computes meanwhile); lat_ms = the
        # last round before the pause consumed -> the boundary's start; bnd_ms = the boundary's work (the swap commit)
        self.pause_card_ms: List[float] = []
        self.pause_card_rounds: List[int] = []   # formhp-nospare-b5-1113 (review A1): the pause round of each ``pause_card_ms`` sample (the cascade tags a round with the commit form it landed)
        self.pause_lat_ms: List[float] = []
        self.pause_bnd_ms: List[float] = []
        self._t_ready: Optional[float] = None
        # formhp-handbacknopause-1108: the round-head post (the hand-back's commit + land issued by the engine at a round head, no pause); None = off
        self.post: Optional[rl.PostC] = None
        self._post_ev: Any = None
        self._post_query: Any = None
        self.post_flushes: Dict[str, int] = {}
        #: formhp-round-stamp-1111 step 2: posts submitted WITH a stamp while the switch was off (they ride the next head like today)
        self.stamp_fallback = 0
        #: review B3: the 'late' word is cumulative over the boot -- post_late compares against the value this post was submitted at
        self.late_at_submit = 0
        self._post_init(engine)
        self._cl_rows: Deque[Tuple[int, float]] = deque(maxlen=32)
        self._cl_pending: List[int] = []
        self._pub: Dict[int, int] = {}       # round -> publish time (ns) seen by a waiting lag spin
        self._unseen = 0                     # rounds whose publish the lag spin did not wait for (the host was behind the card)
        _fe()
        if self.disabled:
            self._off(self.disabled)

    # -- configuration (between runs) --------------------------------------------------------------------------------------------
    def set_stop_ids(self, stop_ids: Sequence[int]) -> None:
        ids = [int(t) for t in stop_ids]
        if len(ids) > rl.GATE_MAX_STOP:
            raise ValueError(f"{len(ids)} stop ids > gate capacity {rl.GATE_MAX_STOP}")
        self.gate.n_stop = len(ids)
        for i, t in enumerate(ids):
            self.gate.stop_ids[i] = t

    def set_max_len(self, max_len: Sequence[int], max_phys: Sequence[int] = ()) -> None:
        """The rows' LOGICAL length bound (``max_len``) and, optionally, their PHYSICAL one (``max_phys``; empty / 0 = none known: the logical bound declines as before)."""
        for r in range(min(len(max_len), rl.GATE_MAX_ROWS)):
            self.gate.max_len[r] = int(max_len[r])
        for r in range(rl.GATE_MAX_ROWS):
            self.gate.max_phys[r] = int(max_phys[r]) if r < len(max_phys) else 0

    def _off(self, why: str) -> None:
        _say_once(f"off:{why}", "%s OFF spec=%s by=%s (today's path)", MARK, self.spec, why)

    def install(self, pid: int, body: Sequence[rl.Op], keep: Sequence[Any] = (), pre: Sequence[rl.Op] = (), live: bool = False) -> rl.Program:
        """The RUN program of one key: back-pressure + lag spins, the steady gate, ``body`` (must end with the ring copies + seq). ``pre`` (S-E1: a
        successor program's FIRST_ONLY gate load) comes before everything; ``live`` installs while a RUN goes on (``Engine.set_program_live``)."""
        p = rl.Program(keep=[self.gate, self.consumed, self._bp_word, self.pause, *keep], rows=self.rows, kind=rl.PK_DECODE)
        ring = self.ring
        stripped = 0
        for op in pre:
            if op.tag in RESERVED_TAGS:
                op, stripped = _retag(op, 0), stripped + 1
            p.add(op)
        cm = getattr(self, "commit", None)
        # §14: the round-boundary pause FIRST -- a round that pauses has issued nothing (no spin, no gate, no stream op)
        # formhp-runstall-1108: the last op ahead of the bp spin carries TAG_PRE (its end = the bp spin's start)
        p.add(_retag(rl.pause_op(self.pause, self.L), TAG_PRE if cm is None else 0))
        if cm is not None:
            # S-E1 step 3, BEHIND the pause (re-review 07.11.): while the pause exists the cascade changes the map inside it (its D2D on the engine's stream); a commit
            # AHEAD of the pause would snapshot-H2D the OLD map over that edit. Behind it the mirrors (written by the pause's cascade + mark_dirty) are the newest.
            p.keep.append(cm)
            p.add(_retag(cm.host_op(), TAG_PRE))
        # slot R % ring is free once round R - ring was consumed: consumed >= R - ring + 1 <=> consumed + ring >= R + 1
        p.add(rl.Op(rl.OP_SPIN64, a=ctypes.addressof(self._bp_word), b=1, flags=rl.F_ROUND_VALUE, name="run.backpressure", tag=TAG_BP))
        # round R - lag published (its seq word >= R - lag + 1): <= lag rounds in flight, the gate may read slot R - lag
        # formhp-runwake-1109: F_WAKE -- the engine writes its wake fd the moment it SAW round R - lag published: the scheduler thread sleeps in a poller
        # for exactly that event (no 2 ms tick); the round is consumable then
        p.add(rl.Op(rl.OP_SPIN64, a=int(ring.host), b=(1 - self.lag) & U64, flags=rl.F_ROUND_VALUE | rl.F_RING_A | rl.F_WAKE,
                    ring_stride=int(ring.slot_bytes), user=int(ring.ring), shift=-self.lag, n=self.live_event, name="run.lag", tag=TAG_LAG))
        p.add(rl.steady_gate_op(self.gate, self.L))
        if cm is not None:
            p.add(cm.apply_op())  # behind the gate (a declined round issues nothing): the map snapshot H2D + the GL-1 stream waits
        if self.post is not None:
            # formhp-handbacknopause-1108: behind the gate (a declined round issues nothing) and behind the commit's map snapshot (a commit snapshot
            # never lands over a posted cell edit): a complete post goes out on the engine's stream at this round's head, else two loads
            p.keep.append(self.post)
            p.add(rl.post_op(self.post, self.L))
        builtin = {rl.affine_store_fn(self.L), rl.pause_fn(self.L), rl.gate_load_fn(self.L)}  # S2a: whitelisted C++ host steps (no sync, no Python)
        st = getattr(self, "stamps", None)
        if st is not None and body and body[-1].kind == rl.OP_WRITE64:
            # §45: the card's begin stamp before the round's first stream op, its end stamp + the stamps' copy into the round's slot
            # right before the seq word (the host reads the slot once the word is published: the copy is complete then)
            body = list(st.ops_start) + list(body[:-1]) + list(st.ops_end) + [body[-1]]
            p.keep.extend(st.keep)
        for op in body:
            if op.kind in (rl.OP_SYNC, rl.OP_GATE) or (op.kind == rl.OP_HOST and int(op.a) not in builtin):
                raise rl.RoundLoopUnavailable(f"RUN body op {op.name or rl.OP_NAMES.get(op.kind)}: no device sync / host step in the round path")
            if op.tag in RESERVED_TAGS:   # formhp-runstall-1108: a recorded segment's tag 1..3 would overwrite the spins' stamps (copy, the recording keeps its op)
                op, stripped = _retag(op, 0), stripped + 1
            p.add(op)
        self.tags_stripped = int(getattr(self, "tags_stripped", 0)) + stripped
        _runstall_on_line(stripped)
        if live:
            self.engine.set_program_live(int(pid), p)
        else:
            self.engine.set_program(int(pid), p)
        self.programs[int(pid)] = p
        return p

    # -- the run ------------------------------------------------------------------------------------------------------------------
    def _fallback(self, by: str) -> bool:
        self.fallbacks[by] = self.fallbacks.get(by, 0) + 1
        _fe_count(f"python_{by}")
        self._off(by)
        return False

    def eligible(self, pid: int, first_round: int) -> Optional[str]:
        if not stage_on():
            return "stage_off"
        if self.disabled:
            return "disabled"
        if self.running is not None:
            return "running"
        if int(pid) not in self.programs:
            return "no_program"
        if self.rows < 1 or self.rows > rl.GATE_MAX_ROWS:
            return "rows"
        if int(first_round) < self.lag:
            return "first_round"
        return None

    def start(self, pid: int, first_round: int, grant: Optional[int] = None, hold_prev: int = 0) -> bool:
        """Submit a RUN from ``first_round`` (every earlier round is done and consumed by today's path). False = named fallback.
        ``hold_prev`` (S2b): the ring slots of the last ``hold_prev`` rounds before ``first_round`` stay untouched until the RUN's first
        round is consumed (today's path may still read round F-1's slot -- its result is popped after the RUN started)."""
        if self.post_pending():
            # formhp-handbacknopause-1108: every RUN end issues its post (_end); one still pending here is a defect -- issued now, before this RUN's rounds and
            # (review A3) before a Python fallback's rounds alike
            _say_once("post_stale", "%s DEFECT post_stale_at_start: a round-head post outlived its RUN -- issued from Python before the next rounds", MARK)
            self.post_flush("stale_at_start")
        by = self.eligible(pid, first_round)
        if by is not None:
            return self._fallback(by)
        F = int(first_round)
        # prime: the slots of F - lag .. F - 1 count as published (today's path owned those rounds; the gate reads no slot < F + lag)
        for r in range(F - self.lag, F):
            ctypes.c_uint64.from_address(self.ring.seq_host(r)).value = r + 1
        self.consumed.value = F
        self._bp_word.value = F + int(self.ring.ring) - max(0, min(int(hold_prev), self.lag))
        self.L.formhp_rl_boundary_clear(ctypes.byref(self.gate))
        self.gate.first_round = F
        self.gate.stop_round = F + int(grant if grant is not None else self.grant_n)
        self.gate.why = self.gate.why_row = self.gate.why_value = 0
        self.gate.rows = self.rows0                # S-E1: a switch's gate load changed the live gate; every RUN starts from its own composition
        self.gate.gen = self.new_gen(self.rows0)   # step 1: the RUN's own composition is a new generation (the slot stamp of its rounds)
        self.set_leave(self.leave_on, self.rows0)  # (before the submit: the engine reads the gate from its first round on)
        self.engine.set_stop(1 << 62)  # the engine's own (monotone) stop word: the gate's grant bounds the run
        self.pause.req, self.pause.at, self.pause.resume = 0, 0, 0
        self.engine.order()
        rc = self.engine.submit(int(pid), F, run=True)
        if rc != 0:
            return self._fallback(f"submit_{rl.SUBMIT_ERRORS.get(rc, rc)}")
        self.running = (int(pid), F)
        # §74 (230ee minute 6, stamps +12.14 ms against +0.4 ms by the log -- a prefill pass between two RUNs sits in the switch's idle): a
        # switch with a forward in between whose batch CONTINUES (the scheduler names it: ``switch_pf``) keeps the previous RUN's end stamp and its first round's
        # idle is booked apart (``pf_switch`` -> ``pf_switch_ms`` / ``pf_switches``), never into ``idle_ms``; a switch without a continuing batch (an idle
        # server, no RUN before) is no sample as before
        self._first_kind = "switch"
        if not getattr(self, "switch_clean", False):
            if getattr(self, "switch_pf", False) and _LAST_END["ns"] is not None:
                self._first_kind = "pf_switch"
            else:
                _LAST_END["ns"] = None  # §45: a forward ran between the RUNs (or no RUN before): no switch idle sample
            HOSTIDLE.note_lost()    # review s41-s45 M1: counted, so the idle number's coverage can be read (windows_lost = windows without a CLEAN sample)
        self.switch_clean = False
        self.switch_pf = False
        self.rows = self.rows0
        self.comps, self.pending_switch = [], None
        self._last_begin = None
        self._last_end = None
        self._pub = {}
        self._paused_rounds = {}
        self._t_ready = None  # review s24 L2: no predecessor stamp of an earlier run survives into this one
        self._cl_pending = []
        self.n_runs += 1
        try:
            from flliper.srt.speculative import formhp_decodeown as _do_r

            _do_r.note_ring(int(self.ring.ring), int(self.lag))
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        _say_once("on", "%s ON spec=%s lag=%d ring=%d grant=%d (FLLIPER_FORMHP_CXXLOOP_RUN)", MARK, self.spec, self.lag, int(self.ring.ring),
                  int(self.gate.stop_round - F))
        _fe_count("runs")
        return True

    @property
    def wake_capable(self) -> bool:
        """formhp-runwake-1109: the engine writes a wake fd (the scheduler thread of a RUN sleeps in a poller for it) -- a stub engine / a platform
        without eventfd has none and the RUN's idle iterations do not wait."""
        try:
            return int(getattr(self.engine, "wake_fd", -1)) >= 0
        except (TypeError, ValueError):
            return False

    def grant(self, n: int) -> None:
        """Grant ``n`` more rounds (the scheduler, while its KV reservation covers them). A u64 store the gate reads next round."""
        self.gate.stop_round = int(self.gate.stop_round) + int(n)

    # -- §14: the round-boundary pause (the scheduler thread only) ------------------------------------------------------------------
    def request_pause(self) -> Optional[int]:
        """Ask the engine to stop at the next round it has not begun (the first round >= its next round waits before any op). Returns
        that round; None without a running run.

        formhp-pauseresume-1108: the ask writes ``req`` ONLY. Inside a RUN ``resume`` is monotone and ``at`` is the engine's (cleared by
        ``resume_pause``, the engine's own timeout and ``_pause_clear``). Before, the ask reset ``at = 0, resume = 0``: an ask right after
        ``resume_pause(p)`` (the hand-back's "land busy" re-ask in the next scheduler iteration, a swap commit) overwrote the resume word
        before the engine thread -- napping 20 us per test in ``formhp_rl_host_pause`` -- had read it. Round p kept waiting, ``at`` read 0
        (no paused round for the scheduler to serve), the armed ``req`` read as a pending pause: nobody resumed it until the 30 s timeout
        (-1006, RUN off; boot _1108_115411, 26-36 s without a decode round). A new pause still waits: the engine waits
        until resume >= its round + 1, and every later round is above the last resume; the RUN's start resets the words."""
        r = self._first_unfinished_round()
        if r is None:
            return None
        self.pause.req = r
        return r

    def _first_unfinished_round(self) -> Optional[int]:
        """formhp-round-stamp-1111 step 2: ONE formula for both holders of the round-head semantics -- :meth:`request_pause` and
        :meth:`post_stamp_horizon`: the engine's next round, never below the first round of a RUN still in flight."""
        r = self.running
        if r is None:
            return None
        return max(int(self.engine.next_round()), int(r[1]))

    def paused_round(self) -> Optional[int]:
        """The round waiting at its pause (all rounds before it are issued; none of its ops are), or None."""
        at = int(self.pause.at)
        return at - 1 if at else None

    def resume_pause(self, r: int) -> None:
        """Let round ``r`` go on (its boundary work is done and queued on the engine's stream before it)."""
        self.pause.at = 0
        self._paused_rounds[int(r)] = 0.0
        self.pause.resume = int(r) + 1
        self.pauses += 1

    def _pause_clear(self) -> None:
        """No pause outstanding (a run start / end, or a stop): a waiting round goes on."""
        self._t_ready = None  # review s24 L2: a stamp of a pause that never reached its boundary is no latency sample
        self.pause.req = 0
        self.pause.resume = 1 << 62
        self.pause.at = 0

    # -- formhp-handbacknopause-1108: the round-head post ---------------------------------------------------------------------------
    def _post_init(self, engine: Any) -> None:
        """The post words + the event recorded behind every post, when FLLIPER_FORMHP_HANDBACK_NOPAUSE is on and the engine has a driver (a stub engine
        of a test: no post, the pause way)."""
        try:
            from flliper.srt import formhp_handback_nopause as _np

            if not _np.on():
                return
            drv = getattr(engine, "driver", None)
            ops = getattr(drv, "ops", None)
            cfg = getattr(engine, "cfg", None)
            if drv is None or ops is None or cfg is None or not callable(getattr(drv, "event", None)):
                return
            ev, h = drv.event()
            post = rl.PostC()
            post.ops = ctypes.addressof(ops)
            post.stream = int(cfg.stream or 0)
            post.event = int(h)
            self._post_query = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)(int(ops.event_query))
            self._post_ev = ev
            self.post = post
        except Exception as exc:  # noqa: BLE001 -- the pause way stays (named)
            self.post = None
            _say_once("post_off", "%s POST off (%s: %s): the hand-back's commit / land keep the round-boundary pause", MARK, type(exc).__name__, exc)

    def post_pending(self) -> bool:
        """A post is complete and not issued yet (the engine issues it at its next round head)."""
        p = self.post
        return p is not None and int(p.seq) != int(p.done)

    def post_landed(self) -> bool:
        """The last issued post has completed on the card (its event): its pinned blocks may be written again, the host mirrors may follow. No wait."""
        p = self.post
        if p is None or int(p.seq) != int(p.done):
            return False
        if not int(p.event) or self._post_query is None:
            return True
        return int(self._post_query(ctypes.c_void_p(int(p.event)))) == 0

    def post_stamp_horizon(self, margin: int = 1) -> int:
        """formhp-round-stamp-1111 step 2: the stamp for the NEXT post, in ENGINE units: the horizon of the first unfinished round
        (:meth:`_first_unfinished_round` -- the formula of :meth:`request_pause`) plus ``margin`` rounds of slack. Without a running RUN:
        Python's consumed word plus the margin (the engine is behind Python there anyway)."""
        base = self._first_unfinished_round()
        if base is None:
            base = int(self.consumed.value)
        return base + max(0, int(margin))

    def post_late(self) -> bool:
        """The CURRENT post ran past its stamped head (the engine counted ``late`` -- issued anyway when unstRICT, held for this fallback when
        strict). Review B3: the word is cumulative over the boot, so it reads against the basis taken at this post's submit."""
        p = self.post
        return bool(p is not None and int(p.late) > int(getattr(self, "late_at_submit", 0)))

    def post_submit(self, items: Sequence[Tuple[int, int, int, int]], at_round: int = 0, strict: bool = False) -> Optional[int]:
        """Python (the scheduler thread, beside the running decode): a complete post of ``items`` = [(device dst, pinned src, bytes, graph exec)]. Only
        when the previous one has landed (its pinned blocks are free again). Returns its seq, or None (refused: nothing written).

        formhp-round-stamp-1111 step 2 + review B1: ``at_round`` > 0 stamps the FIRST head whose issue belongs to this post (ENGINE units, see
        :meth:`post_stamp_horizon`); earlier heads leave it pending (deferred), the head on R gives it out, a head PAST R gives an UNSTRICT post
        out too (counted late only -- a missed head never strands a plain post) and holds a STRICT one for the boundary fallback
        (:meth:`post_flush` -- strict is for posts coupled to a peer record, step 3). The stamp word is ``R | (strict << 63)`` and is written
        BEFORE the seq store -- the same release order as the items and ``n``: one sight of the new seq carries items, count and stamp together.
        With the switch off the field stays 0 (next head, today's way) and a passed stamp counts ``stamp_fallback``, named."""
        p = self.post
        if p is None or not items or len(items) > rl.POST_ITEMS or not self.post_landed():
            return None
        for i, (dst, src, nb, g) in enumerate(items):
            it = p.item[i]
            it.dst, it.src, it.bytes, it.graph = int(dst), int(src), int(nb), int(g)
        p.n = len(items)
        self.late_at_submit = int(p.late)                    # review B3: this post's 'late' reads against THIS basis, not against the boot
        if stamp_on():
            p.at_round = int(at_round) | ((1 << 63) if strict else 0)
        else:
            p.at_round = 0                                   # off: no stamp on the post word at all -- every head may issue
            if int(at_round) > 0:
                self.stamp_fallback = int(getattr(self, "stamp_fallback", 0)) + 1
                n_fb = self.stamp_fallback
                if n_fb <= 3 or n_fb % 32 == 0:              # named, not silent: the first three, then every 32nd
                    logger.info("%s stamp off: at_round=%d ignored -- the post rides the next head (pause fallback), stamp_fallback=%d "
                                "(FLLIPER_FORMHP_ROUND_STAMP=0)", MARK, int(at_round), n_fb)
        p.seq = int(p.seq) + 1      # LAST: the engine reads the items once it sees the new seq (x86: stores in program order)
        return int(p.seq)

    # -- formhp-nohalt-1120: the HELD post (a table flip coupled to a stamped peer record, issued at the head of round R without a pause) ---------------
    def post_submit_held(self, items: Sequence[Tuple[int, int, int, int]], at_round: int) -> Optional[Tuple[int, int]]:
        """Publish a STRICT + HELD post for the head ``at_round`` (ENGINE head units, :meth:`post_stamp_horizon`): the engine defers it at earlier heads and
        WAITS at that head until :meth:`post_release` (or drops it on :meth:`post_void`). -> ``(seq, head)``: ``head`` = the last head the engine looked at,
        read behind the seq store in one seq-cst order with the engine's own head store (``formhp_rl_post_publish``). ``head >= at_round`` = the engine may
        be past the stamped head -- the caller voids and sends nothing. None = refused (nothing written): no post words, the stamp switch off, no library
        entry, the previous post not landed, too many items."""
        p = self.post
        pub = getattr(self.L, "formhp_rl_post_publish", None) if getattr(self, "L", None) is not None else None
        if p is None or pub is None or not items or len(items) > rl.POST_ITEMS or not stamp_on() or int(at_round) <= 0 or not self.post_landed():
            return None
        for i, (dst, src, nb, g) in enumerate(items):
            it = p.item[i]
            it.dst, it.src, it.bytes, it.graph = int(dst), int(src), int(nb), int(g)
        p.n = len(items)
        self.late_at_submit = int(p.late)
        p.at_round = (int(at_round) & rl.POST_ROUND_MASK) | rl.POST_STRICT | rl.POST_HELD
        seq = int(p.seq) + 1
        head = int(pub(ctypes.c_void_p(ctypes.addressof(p)), seq))     # LAST: seq (seq-cst), then the engine's head word
        self.held_posts = int(getattr(self, "held_posts", 0)) + 1
        return seq, head

    def post_release(self) -> None:
        """The held post's peer record is out: clear HELD (one 64-bit store) -- the engine issues it at its head (or at once when it waits there)."""
        p = self.post
        if p is not None and int(p.at_round) & rl.POST_HELD:
            p.at_round = int(p.at_round) & ~rl.POST_HELD

    def post_void(self) -> None:
        """Withdraw the pending post (nothing went to the peers): the engine drops it at its next look -- also when it waits at the head. Outside a
        running round (no RUN, or a pause) Python drops it itself, so the post words are free at once."""
        p = self.post
        if p is None or int(p.seq) == int(p.done):
            return
        p.at_round = int(p.at_round) | rl.POST_VOID
        self.voided_posts = int(getattr(self, "voided_posts", 0)) + 1
        if self.running is None or self.paused_round() is not None:
            rl.post_apply(p, self.L)      # no engine op can run: the void is taken now (done = seq, nothing issued)

    def post_held(self) -> bool:
        p = self.post
        return bool(p is not None and int(p.seq) != int(p.done) and int(p.at_round) & rl.POST_HELD)

    def post_flush(self, why: str) -> bool:
        """Issue a pending post from Python -- only where no engine op of this driver's RUN can run: no RUN, or a round waits at its pause (the pause is
        the round's first op, the post comes behind the gate). True = issued now. A refusal / driver error is named (the next RUN end issues it).
        A post that is coupled to the other cards' record goes out here only :func:`at_rest`."""
        p = self.post
        if p is None or int(p.seq) == int(p.done):
            return False
        if self.running is not None and self.paused_round() is None:
            _say_once("post_flush_refused", "%s DEFECT post_flush %s while the engine runs a round (no pause): not issued from Python", MARK, why)
            return False
        hook = self.__dict__.get("post_coupled")
        if hook is not None and not at_rest(self):
            # rounds are still on their way in front of the pause. Made due now, the record would hold on another card from the round that card begins next -- one the 5090 launched with the old table: an expert that
            # changes places is nobody's in it. The post keeps its head; the pause issues it once those rounds are in (formhp_round_run_sched), else the engine does
            self.post_flush_waits = int(getattr(self, "post_flush_waits", 0)) + 1
            return False
        if hook is not None:
            # formhp-nohalt-1120: this post is coupled to a STAMPED peer record (the exchange's flip for the head of round R) and the boundary came
            # first -- the record is made due NOW before the host's edit goes out, so host and peers flip before the same next round
            try:
                hook(why)
            except Exception as exc:  # noqa: BLE001 -- never a host flip the peers do not follow: not issued, named
                logger.error("%s DEFECT post_flush %s: the coupled record could not be made due (%s: %s) -- the post stays pending", MARK, why,
                             type(exc).__name__, exc)
                return False
        rc = rl.post_apply(p, self.L)
        if rc < 0:
            logger.error("%s DEFECT post_flush %s rc=%d (the round-head post did not reach the engine's stream)", MARK, why, rc)
            return False
        if rc == 1:
            self.post_flushes[why] = self.post_flushes.get(why, 0) + 1
        return rc == 1

    # -- S-E1 step 3: the COMMIT op --------------------------------------------------------------------------------------------------
    def attach_commit(self, **tables: Any) -> "rl.Commit":
        """Create the COMMIT op's handle on this driver's gate + engine (programs installed AFTER this carry the op). ``tables``: see :class:`rl.Commit`."""
        if self.commit is not None:
            return self.commit
        if int(self.lag) + 1 > rl.CM_SNAPS:
            # the snapshot slot is round % CM_SNAPS: a slot is free again when the engine issues round + lag (it waits round - lag published) -- needs lag + 1 <= slots
            raise rl.RoundLoopUnavailable(f"commit: lag {self.lag} + 1 > {rl.CM_SNAPS} snapshot slots")
        self.commit = rl.Commit(self.engine, self.gate, self.engine.driver.ops, L=self.L, **tables)
        _say_once("commit", "%s COMMIT op ON (S-E1 step 3: commands applied at the round head, no pause; cmd ring %d, snapshots %d)", MARK, 64, rl.CM_SNAPS)
        return self.commit

    def add_retire_hook(self, fn: Callable[[int], None]) -> None:
        """``fn(ret_gen)`` runs (scheduler thread, from :meth:`commit_events`) when return list ``ret_gen`` is finished or superseded and every lend that met it
        has been reported: the copier's ``retire`` (job + chunk events of the list may go)."""
        self.__dict__.setdefault("retire_hooks", []).append(fn)

    def flush_commit(self) -> bool:
        """A RUN ended with the COMMIT op's decision not yet issued (its round was declined by the gate, e.g. the stop that ended the RUN): the map snapshot H2D and the
        GL-1 stream waits go out NOW as a one-op COMMAND on the engine's stream, before any Python round reads the device tables. True = something was flushed."""
        cm = getattr(self, "commit", None)
        if cm is None or self.running is not None or not cm.pending():
            return False
        p = rl.Program(keep=[cm])
        p.add(cm.apply_op())
        self.engine.set_program(rl.COMMIT_FLUSH_PID, p)
        r = self.engine.run_command(rl.COMMIT_FLUSH_PID, int(self.engine.next_round()), timeout_s=10.0)
        _decodeown_note("commit_flush")
        if int(r.status) != rl.DONE:
            logger.error("%s DEFECT commit_flush %s (the map snapshot of the last commit did not reach the device)", MARK, self.engine.describe_error(r))
            return False
        return True

    def commit_events(self) -> List[Any]:
        """Drain the COMMIT op's events (the scheduler thread, O(events)): books the instrument, names a refused command a DEFECT."""
        cm = getattr(self, "commit", None)
        if cm is None:
            return []
        evs = cm.events()
        seen = self.__dict__.setdefault("commit_seen", [])    # every drained event (the tests and the instruments read it; bounded)
        seen.extend(evs)
        if len(seen) > 1024:
            del seen[:512]
        for e in evs:
            name = rl.EV_NAMES.get(int(e.type), str(int(e.type)))
            _decodeown_note("commit_" + name.lower())
            if int(e.type) == rl.EV_ERROR:
                typ = {rl.CMD_SWITCH: "switch", rl.CMD_LEND: "lend", rl.CMD_RETURN: "return", rl.CMD_MAP: "map"}.get(int(e.b), str(int(e.b)))
                _code = int(e.a) - (1 << 64) if int(e.a) >= (1 << 63) else int(e.a)
                if _code == -1016:
                    typ = "decode_during_lease"   # not a command's error: a round head met an open lease (the DEFECT name the owners asked for)
                    _decodeown_note("decode_during_lease")
                logger.error("%s DEFECT %s code=%d seq=%d round=%d (the command is dropped / the round ends with an error; S-E1 step 3: a refused commit "
                             "is never silent)", MARK, typ if typ == "decode_during_lease" else "commit_" + typ, int(e.a), int(e.seq), int(e.round))
            elif int(e.type) == rl.EV_WARN:
                logger.error("%s DEFECT commit_claim_slow chunk=%d spun_ns=%d round=%d (the copier's claim window is microseconds: a chunk 'claimed' past 200 us means the issuer "
                             "thread is stalled; the commit keeps spinning, 50 ms is the last brake)", MARK, int(e.b), int(e.c), int(e.round))
            elif int(e.type) == rl.EV_LENT:
                _decodeown_note("commit_chunks_discarded", int(e.c) & 0xFFFFFFFF)
                _decodeown_note("commit_chunk_waits", int(e.c) >> 32)
            elif int(e.type) == rl.EV_RETURNED:
                _decodeown_note("commit_return_applied", int(e.b))
                # Sitz C (Kopierer v2): the copier keeps job and event of list G until ``Copier.retire(G)`` -- the COMMIT side calls it after RETURNED(G) AND after the LENT event of
                # every lend that touched G. The event ring is FIFO: every LENT of the lends that met list G was emitted (and drained) BEFORE its RETURNED -- a superseded list
                # (pending = all ones) ends the same way
                for fn in list(getattr(self, "retire_hooks", ())):
                    try:
                        fn(int(e.a))
                    except Exception as exc:  # noqa: BLE001 -- the copier's own error; named
                        logger.error("%s DEFECT commit_retire hook raised %s: %s", MARK, type(exc).__name__, exc)
        return evs

    # -- S-E1 step 1: generations of the row table ---------------------------------------------------------------------------------
    def new_gen(self, rows: int) -> int:
        """A fresh generation (never 0, only growing, unique over ALL drivers of the process, wraps nowhere in a process lifetime) for a composition of ``rows`` rows."""
        g = next(_GEN)     # tuisignal-1109 A1: PROCESS-wide (up to 12 drivers share one engine and one status page; a per-driver counter repeated 1, 2, ..)
        self.gen_rows[g] = int(rows)
        if len(self.gen_rows) > 4096:     # a RUN's compositions are few; the oldest of a long-running driver go
            for k in sorted(self.gen_rows)[:2048]:
                del self.gen_rows[k]
        return g

    # -- S-E1 B2/B4: leave mode and program switch inside the RUN ------------------------------------------------------------------
    def set_leave(self, on: bool, live_rows: Optional[int] = None) -> None:
        """leave mode: a stop id of one row retires THAT row instead of declining the batch (the gate, formhp_round_loop.h)."""
        g = self.gate
        g.leave_mode = 1 if on else 0
        rows = int(live_rows if live_rows is not None else self.rows)
        g.live_mask = (1 << rows) - 1 if on else 0
        g.retired = 0
        g.retire_new = 0

    def set_row_stops(self, stops: Sequence[Sequence[int]]) -> None:
        """Per-row stop ids (one request's EOS + stop_token_ids): rows with a list use it, the others the union (``set_stop_ids``)."""
        for r in range(rl.GATE_MAX_ROWS):
            ids = [int(t) for t in stops[r]][: rl.GATE_ROW_STOP] if r < len(stops) and stops[r] else []
            self.gate.n_row_stop[r] = len(ids)
            for i, t in enumerate(ids):
                self.gate.row_stop[r][i] = t

    def retire(self, row: int) -> None:
        """Python finished ``row`` itself (stop string, abort, max_new): the gate stops reading its stop ids. In leave mode the row's LOGICAL length bound no longer declines either (the
        gate retires a row at it); only the PHYSICAL bound ``max_phys`` still does (formhp_round_loop.h) -- the row keeps being computed, inside its KV reservation, until the successor takes over."""
        self.L.formhp_rl_gate_retire(ctypes.byref(self.gate), 1 << int(row))

    def retired_mask(self) -> int:
        return int(self.gate.retired)

    def take_retired(self) -> List[int]:
        """The rows the GATE retired (a stop id in a lagged slot) since the last take."""
        m = int(self.L.formhp_rl_gate_take_retired(ctypes.byref(self.gate)))
        return [r for r in range(rl.GATE_MAX_ROWS) if m >> r & 1]

    def composition(self, rows: int, *, max_len: Sequence[int], max_phys: Sequence[int] = (), stops: Sequence[Sequence[int]] = (), union_stops: Sequence[int] = (),
                    reserve: Optional[int] = None, mapper_lb: int = 0, mapper_per_round: int = 0, leave: bool = True) -> Tuple[Any, Any]:
        """The gate parameters of a successor composition as a template + the load struct the successor program's first op copies over the live
        gate (``rl.gate_load_op``). Returns (template, gate_load); both must live as long as the program (``keep``)."""
        t = rl.SteadyGateC()
        t.rows, t.block, t.lag = int(rows), self.block, self.lag
        ids = [int(x) for x in union_stops][: rl.GATE_MAX_STOP]
        t.n_stop = len(ids)
        for i, v in enumerate(ids):
            t.stop_ids[i] = v
        for r in range(min(len(max_len), rl.GATE_MAX_ROWS)):
            t.max_len[r] = int(max_len[r])
        for r in range(min(len(max_phys), rl.GATE_MAX_ROWS)):
            t.max_phys[r] = int(max_phys[r])
        for r in range(rl.GATE_MAX_ROWS):
            lst = [int(x) for x in stops[r]][: rl.GATE_ROW_STOP] if r < len(stops) and stops[r] else []
            t.n_row_stop[r] = len(lst)
            for i, v in enumerate(lst):
                t.row_stop[r][i] = v
        t.reserve = int(reserve if reserve is not None else self.block * (self.lag + 1))
        t.mapper_lb, t.mapper_per_round = int(mapper_lb), int(mapper_per_round)
        t.leave_mode = 1 if leave else 0
        t.live_mask = (1 << int(rows)) - 1
        t.gen = self.new_gen(int(rows))   # step 1: the successor's generation; the gate load copies it, its rounds' slots carry it
        gl = rl.GateLoadC()
        gl.dst = ctypes.cast(ctypes.byref(self.gate), ctypes.c_void_p)
        gl.src = ctypes.cast(ctypes.byref(t), ctypes.c_void_p)
        return t, gl

    def switch(self, pid: int, rows: int, at_round: Optional[int] = None, keep: Any = None, order: bool = False) -> Optional[int]:
        """Ask the engine to continue with the (live-installed) program ``pid`` of ``rows`` rows from the first round >= ``at_round`` (default: the
        next round it has not begun, +1). Returns the asked round, or None (a switch already pending / engine refusal -- the caller ends the RUN)."""
        if self.running is None or self.pending_switch is not None:
            return None
        r = int(at_round if at_round is not None else int(self.engine.next_round()) + 1)
        done0 = int(self.engine.switch_done())      # 230v7j: the engine's "round + 1 of the last switch" survives to the next switch of the same RUN -- remember it, a NEW switch is seen only when it CHANGES
        rc = self.engine.switch(int(pid), r, order=order)
        if rc != 0:
            return None
        self._switch_done0 = done0
        self.pending_switch = (int(pid), int(rows), keep)
        return r

    def switch_cmd(self, pid: int, rows: int, at_round: int = 0, keep: Any = None, order: bool = False) -> Optional[int]:
        """S-E1 step 3: the same switch as :meth:`switch`, but as a COMMAND of the COMMIT op (the ring, applied at the head of a round with E counted, no
        engine-side word set by this thread). Returns the command's seq, or None (no commit op / a switch pending / ring full)."""
        if self.running is None or self.pending_switch is not None or getattr(self, "commit", None) is None:
            return None
        done0 = int(self.engine.switch_done())
        seq = self.commit.push_switch(int(pid), 1 if order else 0, int(at_round))
        if seq < 0:
            return None
        self._switch_done0 = done0
        self.pending_switch = (int(pid), int(rows), keep)
        return int(seq)

    def switch_seen(self) -> Optional[int]:
        """The round the last asked switch took effect at (the first round of the new composition), once the engine reports it; else None."""
        if self.pending_switch is None:
            return None
        done = int(self.engine.switch_done())
        if done == 0 or done == int(self.__dict__.get("_switch_done0", 0)):
            return None      # nothing (new) done: the previous switch's word is NOT this switch's report (230v7j root cause: a stale S registered the second switch at the first one's round)
        return done - 1

    def _sync_switch(self) -> None:
        S = self.switch_seen()
        if S is None:
            return
        pid, rows, _keep = self.pending_switch  # type: ignore[misc]
        self.comps.append((S, rows))
        self.pending_switch = None
        self.switches += 1
        self.rows = rows
        _fe_count("switches")

    def rows_of(self, r: int) -> int:
        rows = self.rows0
        for fr, rw in self.comps:
            if r >= fr:
                rows = rw
        return rows

    def request(self, event: str, payload: Any = None) -> None:
        """Any thread: end the run at the next round start (lock-free). ``payload`` comes back in :class:`RunEnd`."""
        if payload is not None:
            self.payloads.append(payload)
        self.L.formhp_rl_boundary_request(ctypes.byref(self.gate), EVENT_BIT.get(event, EVENT_BIT["user"]))

    def poll(self) -> int:
        """Consume every published round (never waits). Returns the count."""
        n = 0
        if getattr(self, "commit", None) is not None:
            self.commit_events()
        ring = self.ring
        while True:
            r = int(self.consumed.value)
            if ring.seq(r) != r + 1:
                break
            if getattr(self, "pending_switch", None) is not None:
                self._sync_switch()   # S-E1: round r may be the first round of a new composition (the engine reports the switch before it issues it)
            rows = self.rows_of(r) if getattr(self, "comps", None) else self.rows
            epoch = gen = 0
            if getattr(self, "stamped", False) and self.running is not None:
                # step 1: the slot says which composition issued the round -- it wins over the switch-word mapping (the engine wrote it with the round)
                epoch, gen = int(ring.epoch(r)), int(ring.gen(r))
                g_rows = self.gen_rows.get(gen) if gen else None
                if g_rows is None:
                    self.gen_unknown += 1
                    _decodeown_note("slot_gen_unknown")
                else:
                    if g_rows != rows:
                        self.gen_mismatch += 1
                        _decodeown_note("slot_gen_mismatch")
                        if self.gen_mismatch <= 8 or self.gen_mismatch % 64 == 0:
                            logger.error("%s DEFECT slot_gen_mismatch round=%d gen=%d slot_rows=%d switch_word_rows=%d n=%d comps_tail=%s pending_switch=%s next_round=%d "
                                         "(S-E1 step 1: the slot's generation wins -- the tokens come from the slot's rows; the switch-word bookkeeping was behind for this round)",
                                         MARK, r, gen, g_rows, rows, self.gen_mismatch, list(self.comps)[-2:], "yes" if getattr(self, "pending_switch", None) is not None else "no",
                                         int(self.engine.next_round()) if self.running is not None else -1)
                    rows = g_rows
            self.rows = rows
            out = RoundOut(r, ring.tokens(r, rows).clone(), ring.commit(r, rows).clone(), ring.bonus(r, rows).clone(),
                           ring.nsl(r, rows).clone(), rows, epoch, gen)
            nxt = self.engine.next_round() if self.running is not None else r + 1
            self._lag_max = max(self._lag_max, int(nxt) - r - 1)
            self._nxt = int(nxt)  # the probe reads it (no second ctypes call per round)
            self.consumed.value = r + 1
            self._bp_word.value = r + 1 + int(ring.ring)  # the slot may be overwritten from here on (back-pressure releases)
            # §24: the paused round's predecessor is consumed now. review s24 L3: a pause the engine reaches only AFTER this consumption
            # (the engine behind the card) gets no stamp -> no lat_ms sample for it (bnd_ms still); lat_ms n < bnd_ms n is no defect
            if self._t_ready is None and int(self.pause.at) == r + 2:
                self._t_ready = time.perf_counter()
            if self.running is not None:  # a RUN round (today's path writes its own instruments)
                self._instrument(r)
            self.on_round(out)
            n += 1
        return n

    def card_period(self, t: Any) -> Optional[float]:
        """§14: the card's round period (ms) of round ``t.round - lag`` from this trace: its publish time (a lag spin that waited ends there)
        minus the previous round's; None when either publish was not observed (the spin did not wait: the host was behind the card)."""
        if self.lag < 1:
            return None
        t_bp, t_lag = int(t.tag_ns[TAG_BP]), int(t.tag_ns[TAG_LAG])
        k = int(t.round) - self.lag
        if t_lag - t_bp <= WAIT_NS:
            self._unseen += 1
            return None
        pub = int(t.t_begin_ns) + t_lag
        self._pub[k] = pub
        prev = self._pub.pop(k - 1, None)
        for old in [x for x in self._pub if x < k - 1]:
            del self._pub[old]
        return None if prev is None else (pub - prev) / 1e6

    def _instrument(self, r: int) -> None:
        period = host = None
        spin = 0.0
        for t in self.engine.trace(r, 1):
            if int(t.round) != r:
                continue
            host = max(0, int(t.wall_ns) - int(t.spin_ns)) / 1e6
            spin = int(t.spin_ns) / 1e6
            paused_ms = 0.0
            if self._paused_rounds.pop(r, None) is not None:
                # §14: this round waited at its pause while the scheduler thread did the boundary work -- that wait is no engine host
                # time (named as pause_ms instead)
                w_ns = int(self.pause.wait_ns)
                dt = max(0, w_ns - int(getattr(self, "_pause_wait_seen", 0))) / 1e6
                self._pause_wait_seen = w_ns
                self.pause_ms.append(dt)
                host = max(0.0, host - dt)
                paused_ms = dt
                _fe_observe(dt, "pause_ms")
                self._cl_pending.append(r)
            self._host.append(host)
            self._spin.append(spin)
            if host >= slowop_ms():
                self._slowop(r, t, host)
            gap = host
            inter = None
            # §41 FORMHP-HOSTIDLE: this round's issue period (same RUN), its card period when the host waited for the card, the engine's
            # back-pressure wait (the consumer behind: the ring had no free slot), the pause
            _iss = (int(t.t_begin_ns) - self._last_begin) / 1e6 if self._last_begin is not None else None
            _bp_ms = bp_wait_ms(t)  # §45: spin_ns - (t_lag - t_bp) -- the back-pressure spin's own wait
            if self._last_begin is not None:
                self._issue.append((int(t.t_begin_ns) - self._last_begin) / 1e6)
                self._cl_rows.append((r, self._issue[-1]))
                if self._cl_pending:
                    self._card_loss(r)
                if self._last_end is not None:  # the engine's own time between the previous round's issue end and this round's start
                    inter = max(0, int(t.t_begin_ns) - self._last_end) / 1e6
                    gap += inter
            self._gapsplit(t, host, inter, spin, paused_ms)
            period = self.card_period(t)
            if period is not None:
                self._period.append(period)
                _beside_the_writer(self._pub.get(r - self.lag), period)
            _lag_ms = max(0, int(t.tag_ns[TAG_LAG]) - int(t.tag_ns[TAG_BP])) / 1e6
            _decodeown_bp(self.rows, _bp_ms, _lag_ms, lambda: (r, int(t.spin_ns) / 1e6, int(t.tag_ns[TAG_BP]) / 1e6, int(t.tag_ns[TAG_LAG]) / 1e6, _lag_ms, _bp_ms,
                                                               int(self.consumed.value), int(getattr(self, "_nxt", r + 1))))
            HOSTIDLE.round(self.rows, _iss, period, _bp_ms, 0.0)  # §43: the pause term comes from the card loss (pause_loss), not the wait
            if getattr(self, "stamps", None) is not None:
                self._stamp_sample(r, t, paused_ms)
            self._last_begin = int(t.t_begin_ns)
            self._last_end = int(t.t_begin_ns) + int(t.wall_ns)
            _fe_observe(host, "host_ms")
            if period is not None:
                _fe_observe(period - best_round_ms(self.rows), "metric")
                _fe_observe(period, f"period_ms_bs{self.rows}")
                _fe_observe(period, "period_ms")
            _fe_observe(spin, "spin_ms")
            _roundgap_run(gap)
        _dstep_round(self.rows * self.block, period, host, self._lag_max)
        _split_run(r, period, host if host is not None else 0.0, spin)

    def _stamp_sample(self, r: int, t: Any, paused_ms: float) -> None:
        """§45: round ``r``'s card time (end - begin) and the card's idle before it (begin - the previous round's end), classified: the
        RUN's first round after a clean switch = ``switch``, a round that paused = ``pause``, else by the round's own spins
        (formhp-runstall-1108, :func:`classify_idle`): ``cardside`` (the lag spin waited) / ``bp`` (the back-pressure spin itself waited) /
        ``bodyspin`` / ``rest``. An in-RUN idle above ``FLLIPER_FORMHP_RUNSTALL_MS`` is one FORMHP-RUNSTALL line (one comparison per round)."""
        try:
            s_ns, e_ns = self.stamps.read(int(r))
            if not (e_ns > s_ns > 0):
                return
            card = (e_ns - s_ns) / 1e6
            idle = None
            kind = "rest"
            prev = _LAST_END["ns"]
            if prev is not None and s_ns >= prev:
                idle = (s_ns - prev) / 1e6
                if self.running is not None and int(r) == int(self.running[1]):
                    kind = getattr(self, "_first_kind", "switch")   # §74: "pf_switch" = a forward (a prefill pass) sat between the two RUNs
                elif paused_ms > 0:
                    kind = "pause"
                else:
                    kind = classify_idle(t)
                if idle > RUNSTALL["thr"] and kind not in ("switch", "pf_switch"):
                    self._runstall(int(r), t, idle, card, kind, paused_ms)
            _LAST_END["ns"] = e_ns
            HOSTIDLE.exact(self.rows, card, idle, kind)
        except Exception:  # noqa: BLE001 -- an instrument
            pass

    def _runstall(self, r: int, t: Any, idle: float, card: float, kind: str, paused_ms: float) -> None:
        """formhp-runstall-1108 FORMHP-RUNSTALL: one in-RUN card idle above the threshold (the rare case -- everything here runs only then): the
        round, bs, idle, its class, the round's spin split (bp / lag / after the lag), the engine's host-op time, the issue after the lag spin,
        the open commit lists (RET / LEND held until their event), the rounds issued and not consumed, the consumer's gap since its last
        consume, the swap cascade's job state. At most ``per_min`` lines a minute; the rest is counted (SUMMARY line when the minute closes).
        No sync, no device read, no lock: trace fields, Python attributes, one atomic load (``next_round``)."""
        try:
            rs = RUNSTALL
            now = time.monotonic()
            rs["n"] += 1
            rs["ms_sum"] += idle
            b = rs["by"].setdefault(kind, [0, 0.0])
            b[0] += 1
            b[1] += idle
            if rs["win_t"] is None:
                rs["win_t"] = now
            elif now - rs["win_t"] >= 60.0:
                if rs["win_dropped"]:
                    logger.warning("%s SUMMARY rank=%d window_s=%.0f stalls=%d stall_ms=%.0f lines=%d dropped=%d %s (the per-minute cap "
                                   "FLLIPER_FORMHP_RUNSTALL_PER_MIN held the rest)", RUNSTALL_MARK, self.rank, now - rs["win_t"], rs["win_n"],
                                   rs["win_ms"], rs["win_lines"], rs["win_dropped"], runstall_str())
                rs["win_t"], rs["win_lines"], rs["win_dropped"], rs["win_n"], rs["win_ms"] = now, 0, 0, 0, 0.0
            rs["win_n"] += 1
            rs["win_ms"] += idle
            if rs["win_lines"] >= rs["per_min"]:
                rs["win_dropped"] += 1
                rs["dropped"] += 1
                return
            rs["win_lines"] += 1
            rs["lines"] += 1
            bp, lag, after = spin_split(t)
            tg = t.tag_ns
            t_pre, t_lag = int(tg[TAG_PRE]), int(tg[TAG_LAG])
            post_lag = max(0, int(t.wall_ns) - t_lag) / 1e6 if t_lag > 0 else -1.0
            ret = lend = peak = -1
            cm = getattr(self, "commit", None)
            if cm is not None:
                keys = list(getattr(cm, "_keep", {}) or {})
                ret = sum(1 for k in keys if k and k[0] == "ret")
                lend = sum(1 for k in keys if k and k[0] == "lend")
                peak = int(getattr(cm, "keep_peak", -1))
            try:
                inflight = int(self.engine.next_round()) - int(self.consumed.value)
            except Exception:  # noqa: BLE001
                inflight = -1
            first = int(self.running[1]) if self.running is not None else r
            logger.warning("%s rank=%d round=%d run_round=%d bs=%d idle_ms=%.1f kind=%s card_ms=%.1f spin_ms=%.2f bp_ms=%.2f lag_ms=%.2f after_lag_ms=%.2f "
                           "host_ms=%.2f pre_ms=%.2f post_lag_ms=%.2f paused_ms=%.1f commit_open=ret:%d,lend:%d,peak:%d inflight=%d ring=%d %s %s "
                           "(formhp-runstall-1108: the card idled idle_ms before this round; kind from the round's own spins -- cardside = the lag spin "
                           "waited (the card published round R-lag late: a stream wait / another stream), bp = the back-pressure spin itself waited (the "
                           "consumer ring-lag behind), bodyspin = a spin behind the lag spin, rest = nothing waited (the host issued late); pre_ms = round "
                           "begin -> the bp spin (pause + commit host op), post_lag_ms = issue after the lag spin; inflight = rounds issued, not consumed)",
                           RUNSTALL_MARK, self.rank, r, r - first, int(self.rows), idle, kind, card, int(t.spin_ns) / 1e6, bp, lag, after,
                           int(t.host_ns) / 1e6, t_pre / 1e6, post_lag, paused_ms, ret, lend, peak, inflight, int(getattr(self.ring, "ring", 0)),
                           _runstall_side(), runstall_str())
        except Exception:  # noqa: BLE001 -- an instrument
            pass

    def _slowop(self, r: int, t: Any, host_ms: float) -> None:
        """§27 (230dk bs6: 12 RUN rounds with 93-162 ms of engine host time against p50 1.2 ms, all 3-4 rounds after a
        pause; the native driver calls hold no GIL, so a blocked driver call or a host op is the suspect): the round's slowest issue op by
        the engine's own clock -- index, kind, name, its ms -- and per op name a count / ms sum for the run line. At most SLOWOP_PER_S
        lines a second (the counts keep everything)."""
        so = int(getattr(t, "slow_op", -1))
        sms = int(getattr(t, "slow_ns", 0)) / 1e6
        prog = self.programs.get(int(getattr(t, "program", -1))) if isinstance(getattr(self, "programs", None), dict) else None
        name = "-"
        if prog is not None and 0 <= so < len(prog.ops):
            name = str(getattr(prog.ops[so], "name", "") or "-")
        seen = self.__dict__.setdefault("_slowop_rounds", set())
        if int(r) in seen:
            return
        seen.add(int(r))
        if len(seen) > 4096:
            seen.clear()
        # §43 (230dr from 07:30: 38 of 41 SLOWOPs were ``run.pause`` with op_ms = host_ms 101-217, each line twice): the pause op WAITS -- for the
        # rounds in flight before it and the boundary work (FORMHP-SWAP-RUNCAD pause_ms; the card's loss is card_ms, p50 ~0) -- it is no issue
        # time. Its wait is taken off; only what the round's other ops took past the line is a SLOWOP. Each round is named once.
        if name == PAUSE_OP:
            self.__dict__.setdefault("slow_ops", {}).setdefault(PAUSE_OP + "(wait)", [0, 0.0])
            a = self.slow_ops[PAUSE_OP + "(wait)"]
            a[0] += 1
            a[1] += sms
            host_ms = max(0.0, host_ms - sms)
            if host_ms < slowop_ms():
                return
            so, sms, name = -1, 0.0, PAUSE_OP + "(wait excluded)"
        kind = "-" if so < 0 else _KIND_NAMES.get(int(getattr(t, "slow_kind", -1)), str(getattr(t, "slow_kind", "?")))  # review s27 L5
        st = self.__dict__.setdefault("slow_ops", {})
        a = st.setdefault(name, [0, 0.0])
        a[0] += 1
        a[1] += sms
        _fe_count("slowop")
        now = time.monotonic()
        w = self.__dict__.setdefault("_slowop_win", [now, 0])
        if now - w[0] >= 1.0:
            w[0], w[1] = now, 0
        if w[1] >= SLOWOP_PER_S:
            return
        w[1] += 1
        logger.warning("%s SLOWOP rank=%d round=%d host_ms=%.1f op=%d kind=%s name=%s op_ms=%.1f rest_ms=%.1f (the round's slowest issue op "
                       "outside the card waits, by the engine's clock; FLLIPER_FORMHP_CXXRUN_SLOWOP_MS)", MARK, self.rank, int(r), host_ms, so,
                       kind, name, sms, max(0.0, host_ms - sms))

    def _gapsplit(self, t: Any, host_ms: float, inter_ms: Optional[float], spin_ms: float, paused_ms: float = 0.0) -> None:
        """§31 FORMHP-CXXRUN GAPSPLIT every GAPSPLIT_EVERY consumed rounds: the round gap (FORMHP-ROUNDGAP tag=run = engine host + the time
        between two rounds) split into its parts -- the engine's issue time per op kind (graph launches, copies, host steps: steady gate,
        pause, zc announce), the rest of the host time no op covers (the loop itself, preemption), the inter-round time -- p50 / p90 per
        round; spin (the card / consumer waits) beside it."""
        g = self.__dict__.setdefault("_gs", {"n": 0, "host": [], "inter": [], "spin": [], "kind": {}, "rest": []})
        g["n"] += 1
        g["host"].append(host_ms)
        g["spin"].append(spin_ms)
        if inter_ms is not None:
            g["inter"].append(inter_ms)
        ku = getattr(t, "kind_us", None)
        covered = 0.0
        if ku is not None:
            for k in range(16):
                v = int(ku[k]) / 1e3
                if k == rl.OP_HOST and paused_ms > 0:
                    v = max(0.0, v - paused_ms)  # the pause op's wait is pause_ms, not issue time
                if v > 0:
                    g["kind"].setdefault(k, []).append(v)
                    covered += v
        g["rest"].append(max(0.0, host_ms - covered))
        if g["n"] < GAPSPLIT_EVERY:
            return
        q = lambda xs, p: (sorted(xs)[min(len(xs) - 1, int(p * (len(xs) - 1) + 0.999))] if xs else 0.0)  # noqa: E731
        kinds = ",".join(f"{rl.OP_NAMES.get(k, k)}:{q(v, 0.5):.3f}/{q(v, 0.9):.3f}" for k, v in
                         sorted(g["kind"].items(), key=lambda kv: -sum(kv[1])))
        logger.info("%s GAPSPLIT rank=%d n=%d host_ms=%.3f/%.3f inter_ms=%.3f/%.3f spin_ms=%.2f/%.2f uncovered_ms=%.3f/%.3f by_kind_ms=%s "
                    "(§31: the round gap = engine host + inter-round; host per op kind by the engine's clock, uncovered = host no op covers "
                    "-- the loop, preemption; p50/p90 per round over n rounds)", MARK, self.rank, g["n"], q(g["host"], 0.5), q(g["host"], 0.9),
                    q(g["inter"], 0.5), q(g["inter"], 0.9), q(g["spin"], 0.5), q(g["spin"], 0.9), q(g["rest"], 0.5), q(g["rest"], 0.9),
                    kinds or "-")
        self._gs = {"n": 0, "host": [], "inter": [], "spin": [], "kind": {}, "rest": []}

    def _end_slowop(self, r: int) -> None:
        """review s27 M1: the round the run ended on (a gate declined it, or an op failed) never reaches the consumer -- its engine trace
        (written since s27 M1 on those paths too) names its slowest op when its host time reaches SLOWOP_MS."""
        try:
            for t in self.engine.trace(int(r), 1):
                if int(t.round) != int(r):
                    continue
                host = max(0, int(t.wall_ns) - int(t.spin_ns)) / 1e6
                if host >= slowop_ms():
                    self._slowop(int(r), t, host)
        except Exception:  # noqa: BLE001 -- an instrument
            pass

    def _card_loss(self, r: int) -> None:
        """§24: a pause at round p, once round p + 4 is in: (t_begin(p + 4) - t_begin(p - 3)) - 7 x the median issue period of up to 10
        rounds before p - 2 (the card's loss of the pause; rounds missing from the window -> no sample).
        review s24 L4: pauses whose windows overlap (k_debt = 3: a pause every few rounds) form ONE cluster -- the window runs from the
        first pause - 2 to the last pause + 4, the base from the 10 rounds before it without pause rounds, and the cluster's loss is shared
        equally by its pauses (one sample each), instead of every pause's window counting its neighbours' waits again. A cluster is
        closed when round last + 6 is in (a later pause can no longer join it)."""
        pend = sorted(set(self._cl_pending))
        if not pend:
            return
        clusters: List[List[int]] = [[pend[0]]]
        for q in pend[1:]:
            if q - 2 <= clusters[-1][-1] + 4:
                clusters[-1].append(q)
            else:
                clusters.append([q])
        d = dict(self._cl_rows)
        done: List[int] = []
        for cl in clusters:
            first, last = cl[0], cl[-1]
            if r < last + 6:
                break
            done.extend(cl)
            span = [d.get(k) for k in range(first - 2, last + 5)]
            base = sorted(d[k] for k in range(first - 12, first - 2) if k in d)
            if any(v is None for v in span) or len(base) < 5:
                continue
            share = (sum(span) - len(span) * base[len(base) // 2]) / len(cl)
            self.pause_card_ms.extend([share] * len(cl))
            self.__dict__.setdefault("pause_card_rounds", []).extend(int(x) for x in cl)   # (setdefault: a RunDriver built without __init__ -- the cxxrun tests' double -- has none)
            HOSTIDLE.pause_loss(int(getattr(self, "rows", 0) or 0), max(0.0, share) * len(cl))  # §43: the pauses' CARD loss (not the engine's wait) for HOSTIDLE
        if done:
            self._cl_pending = [x for x in self._cl_pending if x not in done]
        if len(self.pause_card_ms) > 256:
            del self.pause_card_ms[:128]
            del self.__dict__.setdefault("pause_card_rounds", [])[:128]
        if len(self._cl_pending) > 16:
            del self._cl_pending[:-16]

    def note_boundary(self, t_begin: float, t_end: float) -> None:
        """§24: the scheduler thread's boundary at a pause ran from ``t_begin`` to ``t_end`` (perf_counter s)."""
        if self._t_ready is not None:
            self.pause_lat_ms.append(max(0.0, t_begin - self._t_ready) * 1e3)
        self.pause_bnd_ms.append(max(0.0, t_end - t_begin) * 1e3)
        self._t_ready = None
        for lst in (self.pause_lat_ms, self.pause_bnd_ms):
            if len(lst) > 256:
                del lst[:128]

    def step(self) -> Optional[RunEnd]:
        """The scheduler's per-iteration call: consume, and if the run ended, drain it and return its :class:`RunEnd`."""
        self.poll()
        if self.running is None:
            return None
        res = self.engine.wait(0.0)
        if res is None:
            return None
        return self._end(res)

    def finish(self, timeout_s: float = 30.0) -> RunEnd:
        """Wait (consuming meanwhile) until the run ends by itself (decline / grant / error), drain it."""
        if self.running is None:
            raise RuntimeError("no run")
        self._pause_clear()  # a round waiting at its pause goes on (to the gate, which ends the run on the requested event)
        t_end = time.monotonic() + timeout_s
        while True:
            self.poll()
            res = self.engine.wait(0.002)
            if res is not None:
                return self._end(res)
            if time.monotonic() > t_end:
                self.engine.halt()
                res = self.engine.wait(5.0)
                if res is None:
                    raise rl.RoundLoopUnavailable(f"{MARK}: run did not end within {timeout_s} s")
                return self._end(res, forced="timeout")

    def stop(self, event: str = "user", payload: Any = None, timeout_s: float = 30.0) -> RunEnd:
        self.request(event, payload)
        return self.finish(timeout_s)

    def _pause_lost_at_boundary(self, res: Any) -> bool:
        """formhp-pauseresume-1108 (B, review M1): is this engine error a pause without its resume at a clean round boundary? The error
        code is the pause's (-1006), the failing op is THIS driver's pause op (HOST op over ``self.pause``) -- whatever its index: a switch's
        successor program has ``pre`` ops ahead of it (formhp_df_switch: the FIRST_ONLY gate load, the pause is op 1) -- and every op ahead
        of it is a kind that queues no stream work (formhp_round_loop.cpp round_once: host / gate / spin / sync / stamp / nop / stage64 do
        not set ``issued``). Unknown program (a stub engine): only op 0 qualifies."""
        if int(getattr(res, "error_code", 0) or 0) != PAUSE_TIMEOUT_CODE:
            return False
        i = int(getattr(res, "error_op", -1))
        progs = getattr(self.engine, "programs", None)
        prog = progs.get(int(getattr(res, "program", -1))) if isinstance(progs, dict) else None
        if prog is None:
            return i == 0 and int(getattr(res, "error_kind", rl.OP_HOST)) == rl.OP_HOST
        ops = list(getattr(prog, "ops", ()) or ())
        if not 0 <= i < len(ops):
            return False
        op = ops[i]
        if int(op.kind) != rl.OP_HOST or int(op.b) != ctypes.addressof(self.pause):
            return False
        return all(int(o.kind) in _NO_ISSUE_KINDS for o in ops[:i])

    def _end(self, res: Any, forced: Optional[str] = None) -> RunEnd:
        pid, F = self.running  # type: ignore[misc]
        self._pause_clear()
        status = rl.STATUS_NAMES.get(int(res.status), str(int(res.status)))
        issued = int(res.rounds)
        last = F + issued - 1
        err = None
        pause_lost: Optional[str] = None
        if int(res.status) == rl.ERROR:
            err = self.engine.describe_error(res)
            if self._pause_lost_at_boundary(res):
                # formhp-pauseresume-1108 (B): the failing op is THIS driver's pause and nothing ahead of it queues stream work -- nothing of
                # round F + issued was queued (formhp_round_loop.cpp round_once: such an error neither counts the round nor advances it,
                # exactly as a gate decline). The device state is the one of a boundary end: the RUN ends there, its rows go on, the engine
                # stays on (counted, named); only a drain / consume defect below still turns the RUN off
                pause_lost, err = err, None
        t_end0 = time.monotonic_ns()
        if issued > 0:
            ok, _ = rl.wait_u64(self.ring.seq_host(last), last + 1, timeout_s=10.0, L=self.L)  # GIL released; only at a boundary
            if not ok:
                err = (err + "; " if err else "") + f"round {last} never published"
        self.end_t = (t_end0, time.monotonic_ns())  # §37 RUNGAP: the end's arrival on the host and the last round's publish seen (drain)
        self.poll()
        if int(self.consumed.value) != F + issued and err is None:
            err = f"consumed {int(self.consumed.value)} != issued end {F + issued}"
        why = WHY.get(int(self.gate.why), str(int(self.gate.why))) if int(res.status) == rl.DECLINED else "-"
        if pause_lost is not None and err is None:
            status, why = "declined", "pause_timeout"
            self.pause_timeouts = int(getattr(self, "pause_timeouts", 0) or 0) + 1
            _fe_count("pause_timeouts")
            logger.error("%s rank=%d spec=%s PAUSE-TIMEOUT n=%d %s -- the RUN ends at that boundary (rounds %d..%d consumed, nothing of round %d "
                         "queued), its rows go on and the engine stays ON for the next RUN (formhp-pauseresume-1108; the timeout is the net, a lost "
                         "resume is a defect)", MARK, self.rank, self.spec, self.pause_timeouts, pause_lost, F, F + issued - 1, F + issued)
        mask = self.L.formhp_rl_boundary_clear(ctypes.byref(self.gate))
        if int(mask) and why not in ("boundary", "pause_timeout"):
            # S-E1 M-a (does a stop_id end and the Python finish end the same request twice?): a boundary bit that arrived while the
            # gate ended the run for another reason is cleared HERE with the run -- it never reaches the next run (start() clears too). Counted, so a boot
            # shows how often the two coincide (``stale_events`` of the FORMHP-CXXRUN line) instead of a log reading.
            self.stale_events[why] = self.stale_events.get(why, 0) + 1
            for _ev in events_of(int(mask)):
                self.stale_by_event[_ev] = self.stale_by_event.get(_ev, 0) + 1
        payloads = []
        while self.payloads:
            payloads.append(self.payloads.popleft())
        end = RunEnd(status=status if forced is None else f"{status}/{forced}", why=why, why_row=int(self.gate.why_row),
                     why_value=int(self.gate.why_value), events=events_of(int(mask)) if why in ("boundary", "pause_timeout") else [], first_round=F,
                     rounds=issued, next_round=F + issued, error=err, payloads=payloads)
        self.running = None
        try:
            self.commit_events()
            self.flush_commit()   # S-E1 step 3: the commit decision of the declined last round reaches the device tables before any Python round reads them
        except Exception as exc:  # noqa: BLE001 -- named, never the end's
            logger.error("%s DEFECT commit_flush raised %s: %s", MARK, type(exc).__name__, exc)
        if self.post is not None:
            # formhp-handbacknopause-1108: a post the engine did not reach a round head for goes out NOW, before any Python edit of the map, and the
            # hand-back's books / host mirrors follow at once (every issued round is consumed: nothing on the card reads the old host mirrors)
            from flliper.srt import formhp_handback_nopause as _hbnp

            _hbnp.at_boundary(self, "run_end")
        if int(res.status) in (rl.DECLINED, rl.ERROR):
            self._end_slowop(F + issued)  # review s27 M1: the declined / failed round is traced by the engine -- its stall gets named too
        if err is not None:
            self.disabled = f"error: {err}"
            logger.error("%s rank=%d spec=%s ERROR %s -- the RUN is off for the process (today's path); rounds %d..%d consumed", MARK, self.rank,
                         self.spec, err, F, F + issued - 1)
            _fe_count("errors")
        _fe_count(f"end_{why if why != '-' else status}")
        self._line(end)
        return end

    def _line(self, e: RunEnd) -> None:
        ev = every()
        # qwen-1224: a RUN of three rounds and less that ends by a row's length is what a RUN on another request's length looks like (FORMHP-RUN-WRONG-ROW) -- every one of them has its line,
        # or a log could not say that a start had none
        if not (e.error or self.n_runs <= 4 or (ev and self.n_runs % ev == 0) or (str(e.why) == "length" and 0 < int(e.rounds) <= 3)):
            self._period, self._host, self._spin, self._issue, self._unseen = [], [], [], [], 0
            return
        so = self.__dict__.get("slow_ops") or {}
        logger.info("%s rank=%d spec=%s run=%d first=%d rounds=%d end=%s why=%s row=%d value=%d events=%s period_ms=%s host_ms=%.3f/%.3f "
                    "spin_ms=%.2f issue_ms=%.2f lag_max=%d fallbacks=%s slow_ops=%s stale_events=%s (S-E1 M-a: boundary bits that were pending when the gate ended a run for another reason, name:count by end reason / event, cleared with the run; period = the card's round from the seq-word publish times, n = "
                    "observed rounds, unseen = the host was behind the card; issue = the host's issue period; slow_ops = §27 name:rounds/ms "
                    "of the slowest issue op in rounds >= FLLIPER_FORMHP_CXXRUN_SLOWOP_MS host, process total)", MARK, self.rank, self.spec,
                    self.n_runs, e.first_round, e.rounds, e.status, e.why, e.why_row, e.why_value, ",".join(e.events) or "-",
                    (f"{_pq(self._period, 0.5):.2f}/{_pq(self._period, 0.9):.2f}(n={len(self._period)},unseen={self._unseen})" if self._period
                     else f"-(n=0,unseen={self._unseen})"), _pq(self._host, 0.5),
                    max(self._host) if self._host else 0.0, _pq(self._spin, 0.5), _pq(self._issue, 0.5), self._lag_max,
                    ",".join(f"{k}:{v}" for k, v in sorted(self.fallbacks.items())) or "-",
                    ",".join(f"{k}:{v[0]}/{v[1]:.0f}" for k, v in sorted(so.items(), key=lambda kv: -kv[1][1])[:6]) or "-",
                    (",".join(f"{k}:{v}" for k, v in sorted(self.stale_events.items())) + "/" + ",".join(f"{k}:{v}" for k, v in sorted(self.stale_by_event.items()))) if self.stale_events else "-")
        self._period, self._host, self._spin, self._issue, self._unseen = [], [], [], [], 0

    def close(self) -> None:
        if self.running is not None:
            try:
                self.stop("user", timeout_s=5.0)
            except Exception:  # noqa: BLE001
                pass


def full_round_body(window_plan: Optional[Dict[str, Any]], verify_ops: Sequence[rl.Op], tail_ops: Sequence[rl.Op]) -> Tuple[List[rl.Op], List[Any]]:
    """S2: one round as ONE body -- the window's pre ops (round word, zc announce), the recorded verify stretch (segments + the verify
    graph as a nested op), the window's post ops (replay-done event, stats copies, heat zero), the recorded tail (accept .. chained
    draft of N+1, ring copies, seq word last). ``window_plan`` = :meth:`FormhpGraphRuntime.run_plan` (None: no Form B window)."""
    wp = window_plan or {}
    body: List[rl.Op] = [*wp.get("pre", ()), *verify_ops, *wp.get("post", ()), *tail_ops]
    if not tail_ops or tail_ops[-1].kind != rl.OP_WRITE64:
        raise rl.RoundLoopUnavailable("full round: the tail must end with the ring's seq word (WRITE64)")
    return body, list(wp.get("keep", ()))


#: formhp-fullflag-1108: ``batch_is_full`` cleared because the RUN path shrank a batch (switch successor / abort filter), by site (FORMHP-CXXRUN sched ``full_flag_cleared``)
FULL_FLAG_CLEARED: Dict[str, int] = {}


def clear_full_flag_on_shrink(batch: Any, rows_before: int, site: str) -> bool:
    """formhp-fullflag-1108 (queue-stau-1108.md): a batch that lost rows has free seats -- its ``batch_is_full`` memo (written by the adder's count arm / NO_TOKEN
    for the PASS that filled the seats) no longer holds. The same rule as ``Scheduler.update_running_batch`` (``batch_size() < initial_bs -> batch_is_full = False``),
    applied exactly where the RUN path builds / filters the shrunk batch anyway: the leave switch's successor (``copy.copy`` carried the flag) and the abort
    filter -- nowhere else (no RUN end reason, no per-round check, no work in the RUN; the relay's own composition is such a successor). Live 08.11.: 6 -> 1 rows by leave=5, 13 queued, every pass declined at the admission gate
    (``gate=batch_full_or_empty_queue``) for 168 s until running = 0. Re-derives nothing and admits nothing: the next pass's seat test decides, and sets the
    flag again if the seats are really taken. One field write, no work between RUNs. True = cleared."""
    try:
        if batch is None or not getattr(batch, "batch_is_full", False):
            return False
        if len(getattr(batch, "reqs", ()) or ()) >= int(rows_before):
            return False
        batch.batch_is_full = False
    except Exception:  # noqa: BLE001 -- never takes the RUN down
        return False
    FULL_FLAG_CLEARED[site] = FULL_FLAG_CLEARED.get(site, 0) + 1
    return True


def full_flag_cleared_str() -> str:
    return ",".join(f"{k}:{v}" for k, v in sorted(FULL_FLAG_CLEARED.items())) or "0"


def reset_for_tests() -> None:
    FULL_FLAG_CLEARED.clear()
    _SAID.clear()
    _STAMPS.clear()
    try:
        from flliper.srt.speculative import formhp_decodeown as _do

        _do.reset_for_tests()
    except Exception:  # noqa: BLE001
        pass
    _SLOWOP_MS.clear()
    _FE_REG["done"] = False
    RUNSTALL.clear()
    RUNSTALL.update(_runstall_cfg())


#: §43: the round-boundary pause's engine op (its wait is no issue time)
PAUSE_OP = "run.pause"


class HostIdle:
    """§41 FORMHP-HOSTIDLE (decouple -- nothing may slow the round; THE acceptance number from now on, target <= 0.5 ms per round): the
    card's idle time per round caused by the host, per bs, every ``EVERY`` consumed RUN rounds:

    * ``card_ms`` = the card's round period where the HOST WAITED FOR THE CARD (the lag spin observed the publish: the card always had the next
      round queued, so that period is pure card time; median) -- ``best_round_ms(bs)`` when the window had no such round (``card_src=best``);
    * ``issue_ms`` = the mean issue period of consecutive rounds of one RUN (the engine's round begins); in-RUN idle = issue - card;
    * split: ``bp_ms`` (the engine's back-pressure wait: no free ring slot, the consumer behind), ``pause_ms`` (a round waited at its pause for
      the boundary work), ``rest_ms`` = in-RUN idle - bp - pause; ``rungap_ms`` = the idle of the RUN switches (§37 RUNGAP: last round
      published -> next RUN started, no forward between) per consumed round;
    * ``idle_ms`` = in-RUN idle + rungap -- per round, against the target."""

    EVERY = 64
    TARGET_MS = 0.5

    def __init__(self) -> None:
        self.w: Dict[int, Dict[str, Any]] = {}
        self.lines = 0
        #: review s41-s45 M1: switch windows whose idle sample is missing (a forward ran between the RUNs: the start was not clean, or the gap closed with a forward in
        #: between) since the last line -- the exact and the estimating line both divide by ALL rounds, so a lost window biases the idle low exactly under RUN churn
        self.lost = 0

    def note_lost(self) -> None:
        self.lost += 1

    def _b(self, bs: int) -> Dict[str, Any]:
        return self.w.setdefault(int(bs), {"n": 0, "issue": [], "card": [], "bp": 0.0, "pause": 0.0, "gap": 0.0, "gaps": 0,
                                           "xn": 0, "xcard": [], "xidle": {"switch": 0.0, "pause": 0.0, "bp": 0.0, "rest": 0.0, "pf_switch": 0.0,
                                                                            "cardside": 0.0, "bodyspin": 0.0}, "xsw": 0, "xpf": 0})

    def exact(self, bs: int, card_ms: float, idle_ms: Optional[float], kind: str) -> None:
        """§45: one round's card time and the card's idle before it from the card's own stamps (classified by cause)."""
        _anlauf_mod.CUR_BS["bs"] = int(bs)       # §95
        try:
            b = self._b(bs)
            b["xn"] += 1
            b["xcard"].append(float(card_ms))
            if idle_ms is not None and kind == "pf_switch":
                # §74: a switch with a prefill pass between the RUNs -- its card idle holds the prefill's own time: booked apart, not in idle_ms / idle_probed
                b["xidle"]["pf_switch"] += max(0.0, float(idle_ms))
                b["xpf"] = int(b.get("xpf", 0)) + 1
            elif idle_ms is not None:
                b["xp"] = int(b.get("xp", 0)) + 1   # rounds WITH an idle sample (review s41-s45 M1: the coverage of the idle number)
                b["xidle"][kind if kind in b["xidle"] and kind != "pf_switch" else "rest"] += max(0.0, float(idle_ms))
                if kind == "switch":
                    b["xsw"] += 1
        except Exception:  # noqa: BLE001
            pass

    def round(self, bs: int, issue_ms: Optional[float], card_ms: Optional[float], bp_ms: float, pause_ms: float) -> Optional[str]:
        _anlauf_mod.CUR_BS["bs"] = int(bs)       # §95: the batch width the decode's cold lookups are priced per
        try:
            b = self._b(bs)
            b["n"] += 1
            if issue_ms is not None:
                b["issue"].append(float(issue_ms))
            if card_ms is not None:
                b["card"].append(float(card_ms))
            b["bp"] += float(bp_ms or 0.0)
            b["pause"] += float(pause_ms or 0.0)
            if b["n"] >= self.EVERY:
                return self.emit(bs)
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        return None

    def pause_loss(self, bs: int, ms: float) -> None:
        """§43: the card's loss of the pauses (the §24 cluster share, the 7 rounds around a pause against the base period) -- the pause term;
        the engine's wait at the pause includes the rounds in flight the card still runs and is no card idle."""
        try:
            self._b(bs)["pause"] += max(0.0, float(ms))
        except Exception:  # noqa: BLE001
            pass

    def gap(self, bs: int, idle_ms: float) -> None:
        """A RUN switch's idle (§37), booked to the bs of the batch that ended."""
        try:
            b = self._b(bs)
            b["gap"] += max(0.0, float(idle_ms))
            b["gaps"] += 1
        except Exception:  # noqa: BLE001
            pass

    def emit(self, bs: int) -> Optional[str]:
        b = self.w.pop(int(bs), None)
        if not b or not b["n"]:
            return None
        n = int(b["n"])
        if b.get("xn", 0) >= max(1, n // 2):
            return self._emit_exact(bs, b)
        if b["card"]:
            v = sorted(b["card"])
            card, src = v[len(v) // 2], "waited"
        else:
            card, src = float(best_round_ms(int(bs))), "best"
        issue = sum(b["issue"]) / len(b["issue"]) if b["issue"] else None
        in_run = max(0.0, issue - card) if issue is not None and card > 0 else 0.0
        bp, pause, gap = b["bp"] / n, b["pause"] / n, b["gap"] / n
        rest = max(0.0, in_run - bp - pause)
        idle = in_run + gap
        line = (f"FORMHP-HOSTIDLE bs={int(bs)} n={n} idle_ms={idle:.2f} target_ms={self.TARGET_MS} card_ms={card:.2f} card_src={src} "
                f"issue_ms={'-' if issue is None else format(issue, '.2f')} rungap_ms={gap:.2f} bp_ms={bp:.2f} pause_ms={pause:.2f} rest_ms={rest:.2f} "
                f"switches={int(b['gaps'])} windows_lost={self.lost} (§41: the card's idle per round caused by the host = in-RUN idle (issue period - card period of the "
                "rounds the host waited for the card) + the RUN switches' idle per round; in-RUN split into back-pressure (the consumer behind), "
                "pause (the pauses' card loss, §43) and rest; the acceptance number, target <= 0.5 ms)")
        self.lines += 1
        logger.info("%s", line)
        _pys.note_card_wait("decode", max(0.0, idle - gap) * n)   # formhp-pyshare-1109: merge_tor's ``decode`` = (idle_ms - rungap_ms) x n of this line
        if src == "waited":      # a "best" card (the table value, nothing measured) is no reading
            self._anlauf(bs, card)
        return line

    @staticmethod
    def _anlauf(bs: int, card: float) -> None:
        """§95: the line's card median into FORMHP-ANLAUF (one append; a line event, not a round)."""
        try:
            from flliper.srt import formhp_anlauf as _an

            _an.note_card(int(bs), float(card))
        except Exception:  # noqa: BLE001 -- an instrument
            pass

    def _emit_exact(self, bs: int, b: Dict[str, Any]) -> str:
        n = int(b["xn"])
        v = sorted(b["xcard"])
        card = v[len(v) // 2]
        x = b["xidle"]
        sw, pa, bp, rest = (x["switch"] / n, x["pause"] / n, x["bp"] / n, x["rest"] / n)
        cs, bs_ = x.get("cardside", 0.0) / n, x.get("bodyspin", 0.0) / n   # formhp-runstall-1108: new classes, in idle_ms (merge_tor reads idle_ms - rungap_ms)
        idle = sw + pa + bp + rest + cs + bs_
        npf = int(b.get("xpf", 0))
        pf = x.get("pf_switch", 0.0)
        lost, self.lost = self.lost, 0
        line = (f"FORMHP-HOSTIDLE bs={int(bs)} n={n} idle_ms={idle:.2f} target_ms={self.TARGET_MS} card_ms={card:.2f} card_src=stamps "
                f"rungap_ms={sw:.2f} bp_ms={bp:.2f} pause_ms={pa:.2f} rest_ms={rest:.2f} switches={int(b['xsw'])} "
                f"pf_switch_ms={pf / n:.2f} pf_switches={npf} pf_each_ms={(pf / npf) if npf else 0.0:.1f} "
                f"idle_probed={int(b.get('xp', 0))}/{n} windows_lost={lost} cardside_ms={cs:.2f} bodyspin_ms={bs_:.2f} runstalls={RUNSTALL['n']} "
                "(formhp-runstall-1108: bp_ms = only the back-pressure spin's own wait; cardside_ms = idle while the lag spin waited (the card published "
                "late), bodyspin_ms = spins behind the lag spin, rest_ms = nothing waited; before 1108 the recorded segments' tags 1/2 made every lag wait "
                "read as bp) (§74: idle_ms is WITHOUT the RUN switches that had a prefill pass between them; those are "
                "pf_switch_ms (per round, like idle_ms; the card was busy with the prefill for most of it) / pf_switches (their count) / pf_each_ms (mean per such switch); "
                "windows_lost counts every switch window without a CLEAN sample, the pf ones among them) (review s41-s45: idle_probed = rounds that carry an idle sample, windows_lost = RUN-switch windows "
                "without one since the last line (a forward ran between the RUNs) -- the idle is divided by ALL rounds, so a high windows_lost means the number reads LOW; "
                "pause_ms = the pause window INCLUDING the boundary commit's card time (the swap commit kernels on the engine stream), not pure idle) (§45: from the card's own "
                "%globaltimer stamps per round -- card = end - begin (median), idle = begin(r) - end(r-1) per round, split by the round: the "
                "RUN's first round after a clean switch / a paused round / the back-pressure spin's own wait (t_bp - t_pre) / cardside / bodyspin / rest; target <= 0.5 ms)")
        self.lines += 1
        logger.info("%s", line)
        _pys.note_card_wait("decode", max(0.0, idle - sw) * n)   # formhp-pyshare-1109: merge_tor's ``decode`` = (idle_ms - rungap_ms) x n of this line
        self._anlauf(bs, card)
        return line


HOSTIDLE = HostIdle()


def bp_wait_ms(t: Any) -> float:
    """§45: the back-pressure spin's own wait of one round. formhp-runstall-1108: t_bp - t_pre (the op ahead of the bp spin carries TAG_PRE);
    a trace without that stamp (a program installed before the tag) keeps the old estimate: the engine's spin time minus the lag spin
    (t_lag - t_bp, the lag op follows the back-pressure op)."""
    return spin_split(t)[0]


def spin_split(t: Any) -> Tuple[float, float, float]:
    """formhp-runstall-1108: one round's engine spin (ms) split by the op that spun -- ``(bp, lag, after)``: bp = the back-pressure spin's own
    wait (t_bp - t_pre), lag = the lag spin (t_lag - t_bp: the card publishing round R - lag), after = every spin behind the lag spin (body /
    gate; none today) = spin_ns - bp - lag. Pure attribute reads of the trace already copied for the round."""
    try:
        tg = t.tag_ns
        t_pre, t_bp, t_lag = int(tg[TAG_PRE]), int(tg[TAG_BP]), int(tg[TAG_LAG])
        spin = int(t.spin_ns)
        lag = max(0, t_lag - t_bp)
        if t_pre > 0 and t_bp >= t_pre:
            bp = t_bp - t_pre
            return bp / 1e6, lag / 1e6, max(0, spin - bp - lag) / 1e6
        return max(0, spin - lag) / 1e6, lag / 1e6, 0.0
    except Exception:  # noqa: BLE001
        return 0.0, 0.0, 0.0


def classify_idle(t: Any) -> str:
    """formhp-runstall-1108: the cause of the card's idle before a round (not its first, not paused) from that round's own spins. The lag spin
    WAITED = the host was ahead (round R - lag not yet published when it got there; R is issued within ~0.5 ms after that publish while
    the card still runs R - 1): the card idled on its own side (a stream wait of the round's pre-body ops, another stream holding the
    card) -> ``cardside``, even when the bp spin waited before it (that wait ended before the card was free). Else the bp spin waited
    -> ``bp`` (the consumer was ring - lag behind); else a spin behind the lag spin -> ``bodyspin``; else nothing waited -> ``rest`` (the
    host issued late: host ops, the loop, preemption).

    qwen-1224: behind a long nap at the back-pressure spin the step to the next op alone takes more than ``WAIT_NS``. Start 16f, 24.12.: idle 627.6 ms, bp 644.43, lag 0.00, called
    ``cardside`` -- 14 of that start's 48 lines sent the reader to the card although the host had not kept up. The lag spin counts as waited from ``LAG_PART`` of the back-pressure wait on."""
    bp, lag, after = spin_split(t)
    w = WAIT_NS / 1e6
    if lag > w and lag > LAG_PART * bp:
        return "cardside"
    if bp > w:
        return "bp"
    if after > w:
        return "bodyspin"
    return "rest"


def _retag(op: Any, tag: int) -> Any:
    """A copy of ``op`` with trace tag ``tag`` (rl.Op is a dataclass; a stand-in without the field is returned as it is)."""
    try:
        return op if int(getattr(op, "tag", 0) or 0) == int(tag) else _dc_replace(op, tag=int(tag))
    except Exception:  # noqa: BLE001
        return op


RUNSTALL_MARK = "FORMHP-RUNSTALL"


def _runstall_cfg() -> Dict[str, Any]:
    """formhp-runstall-1108 switches (default ON): ``FLLIPER_FORMHP_RUNSTALL`` (0 = no line; the classifier fix stays),
    ``FLLIPER_FORMHP_RUNSTALL_MS`` (50: an in-RUN card idle above it is one line), ``FLLIPER_FORMHP_RUNSTALL_PER_MIN`` (12 lines a minute,
    the rest counted + one SUMMARY line when the minute closes)."""
    on = (os.environ.get("FLLIPER_FORMHP_RUNSTALL") or "1").strip().lower() not in ("0", "false", "off", "no", "n")
    try:
        ms = float(os.environ.get("FLLIPER_FORMHP_RUNSTALL_MS") or 50.0)
    except ValueError:
        ms = 50.0
    try:
        per = max(0, int(float(os.environ.get("FLLIPER_FORMHP_RUNSTALL_PER_MIN") or 12)))
    except ValueError:
        per = 12
    return {"on": on, "ms": ms, "thr": ms if on else float("inf"), "per_min": per, "n": 0, "ms_sum": 0.0, "by": {}, "win_t": None, "win_lines": 0,
            "win_dropped": 0, "win_n": 0, "win_ms": 0.0, "lines": 0, "dropped": 0}


RUNSTALL: Dict[str, Any] = _runstall_cfg()


def _runstall_on_line(stripped: int) -> None:
    if RUNSTALL["on"]:
        _say_once("runstall_on", "%s ON thresh_ms=%.0f per_min=%d tags_stripped=%d (FLLIPER_FORMHP_RUNSTALL, default on: one line per in-RUN card idle above the "
                  "threshold, classified by the round's own spins -- bp = the back-pressure spin's own wait (t_bp - t_pre), cardside = the lag spin waited (the "
                  "card published late), bodyspin = spins after the lag spin, rest = none waited; the reserved trace tags 1-3 were cleared on %d op(s) of "
                  "this program)", RUNSTALL_MARK, RUNSTALL["ms"], int(RUNSTALL["per_min"]), int(stripped), int(stripped))
    else:
        _say_once("runstall_off", "%s OFF (FLLIPER_FORMHP_RUNSTALL=0: no stall lines; the classifier and the tag cleanup stay; tags_stripped=%d)",
                  RUNSTALL_MARK, int(stripped))


def runstall_str() -> str:
    """The counters for other lines / tests: total stalls, ms, per class n/ms, lines written, lines dropped by the rate cap."""
    by = ",".join(f"{k}:{v[0]}/{v[1]:.0f}" for k, v in sorted(RUNSTALL["by"].items())) or "-"
    return f"runstalls={RUNSTALL['n']} runstall_ms={RUNSTALL['ms_sum']:.0f} runstall_by={by} runstall_lines={RUNSTALL['lines']} runstall_dropped={RUNSTALL['dropped']}"


def _runstall_side() -> str:
    """The rare-case context that lives OUTSIDE the driver, read without work: the consumer's last consume (SchedRun._t_last_consume via
    formhp_decodeown.RUN_LIVE) and the swap cascade driver's job state (``state`` / ``job.room``: a V100 'back' / 'out' room job, a ring flip
    ...). sys.modules lookups only -- nothing imported, no lock, no device."""
    import sys

    gap = "-"
    try:
        do = sys.modules.get("flliper.srt.speculative.formhp_decodeown")
        st = do.RUN_LIVE.get("st") if do is not None else None
        tl = getattr(st, "_t_last_consume", None) if st is not None else None
        if tl is not None:
            gap = f"{(time.perf_counter() - float(tl)) * 1e3:.1f}"
    except Exception:  # noqa: BLE001
        pass
    swap = "-"
    try:
        sc = sys.modules.get("flliper.srt.layers.moe.formhp_swap_cascade")
        d = getattr(sc, "_INSTALLED", None) if sc is not None else None
        if d is not None:
            job = getattr(d, "job", None)
            swap = f"{getattr(d, 'state', '?')}/{getattr(job, 'room', None) or ('job' if job is not None else '-')}"
            if getattr(d, "_in_commit", False):
                swap += "/in_commit"
    except Exception:  # noqa: BLE001
        pass
    return f"consume_gap_ms={gap} swap={swap}"


class CardStamps:
    """§45: the card's begin / end stamp of every RUN round. ``ops_start`` (first stream op of the round) and ``ops_end`` (before the seq word:
    the end stamp + one 16-byte copy into the round's slot of a host ring, ``F_RING_A``). On a card: two one-node graphs of the one-thread
    ``%globaltimer`` stamp kernel (formhp_hostsplit.launch_stamp); on the CPU sim stream: two registered callables (its clock)."""

    def __init__(self, ring_n: int, start_exec: int, end_exec: int, dev_ptr: int, host: Any, host_ptr: int, keep: Sequence[Any], reader):
        self.ring_n = int(ring_n)
        self.ops_start = [rl.Op(rl.OP_GRAPH, a=int(start_exec), name="run.stamp.begin")]
        self.ops_end = [rl.Op(rl.OP_GRAPH, a=int(end_exec), name="run.stamp.end"),
                        rl.Op(rl.OP_D2H, a=int(host_ptr), b=int(dev_ptr), n=16, flags=rl.F_RING_A, ring_stride=16, user=self.ring_n,
                              name="run.stamp.copy")]
        self.keep = list(keep)
        self._read = reader

    def read(self, r: int) -> Tuple[int, int]:
        return self._read(int(r) % self.ring_n)


def _ring_depth_env() -> int:
    try:
        return max(4, min(1024, int(float(os.environ.get("FLLIPER_FORMHP_CXXLOOP_RING_DEPTH", "64") or 64))))
    except ValueError:
        return 64


#: Re-review (07.11.): the card-stamp ring must be at least TWICE the result ring -- the back-pressure word releases round r's slot when r is consumed, before the
#: consumer reads r's stamp (_instrument / _stamp_sample); with a full backlog round r + RING would overwrite the stamp of r (the HOSTIDLE merge-gate instrument)
STAMP_RING = 2 * max(32, _ring_depth_env())
#: §45: the card's end stamp of the last consumed RUN round, process-wide (one engine stream; every key's driver writes the same ring)
_LAST_END: Dict[str, Optional[int]] = {"ns": None}
_STAMPS: Dict[int, Any] = {}   # id(engine) -> (weakref(engine) | None, CardStamps | None)


def cardstamp_on() -> bool:
    """§45 ``FLLIPER_FORMHP_CXXRUN_CARDSTAMP`` (default on): the RUN rounds carry the card's begin / end stamps (0 = HOSTIDLE estimates)."""
    return os.environ.get("FLLIPER_FORMHP_CXXRUN_CARDSTAMP", "1").strip().lower() not in ("0", "false", "off", "no")


def card_stamps_for(engine: Any) -> Optional[CardStamps]:
    """The stamps for ``engine``'s stream: the CPU sim stream's callables, else (a card) two captured stamp graphs; None when off or refused
    (named once)."""
    if not cardstamp_on():
        return None
    k = id(engine)
    ent = _STAMPS.get(k)
    if ent is not None and (ent[0] is None or ent[0]() is engine):   # the cache is keyed by id(): a later engine at a freed engine's address must not meet its stamps
        return ent[1]
    st = _make_card_stamps(engine)
    try:
        import weakref

        ref = weakref.ref(engine)
    except TypeError:
        ref = None
    _STAMPS[k] = (ref, st)
    return st


def _make_card_stamps(engine: Any) -> Optional[CardStamps]:
    try:
        drv = getattr(engine, "driver", None)
        if isinstance(drv, rl.HostSimDriver):
            dev = (ctypes.c_int64 * 2)()
            host = (ctypes.c_int64 * (2 * STAMP_RING))()

            def _s0(d=dev):
                d[0] = time.monotonic_ns()

            def _s1(d=dev):
                d[1] = time.monotonic_ns()

            h0, h1 = drv.register(_s0), drv.register(_s1)
            return CardStamps(STAMP_RING, h0, h1, ctypes.addressof(dev), host, ctypes.addressof(host), [dev, host, _s0, _s1],
                              lambda i, hh=host: (int(hh[2 * i]), int(hh[2 * i + 1])))
        import torch

        if not torch.cuda.is_available():
            return None
        from flliper.srt.formhp_capture_gate import CAPTURE_GATE, gated_pin
        from flliper.srt.layers.moe.formhp_hostsplit import launch_stamp
        from flliper.srt.speculative.formhp_round_record import graph_exec

        devt = torch.zeros(2, dtype=torch.int64, device=torch.cuda.current_device())
        host = gated_pin(torch.zeros, (STAMP_RING, 2), dtype=torch.int64, what="run.cardstamp")
        launch_stamp(devt, 0)  # the Triton JIT before any capture
        launch_stamp(devt, 1)
        torch.cuda.current_stream().synchronize()
        graphs = []
        side = torch.cuda.Stream()
        with CAPTURE_GATE.capture():
            with torch.cuda.stream(side):
                for off in (0, 1):
                    g = torch.cuda.CUDAGraph()
                    g.capture_begin(capture_error_mode="thread_local")
                    launch_stamp(devt, off)
                    g.capture_end()
                    graphs.append(g)
        hv = host.numpy()
        return CardStamps(STAMP_RING, graph_exec(graphs[0]), graph_exec(graphs[1]), devt.data_ptr(), host, host.data_ptr(),
                          [devt, host, side, *graphs], lambda i, hv=hv: (int(hv[i, 0]), int(hv[i, 1])))
    except Exception as exc:  # noqa: BLE001 -- the estimate stays (named)
        _say_once("cardstamp", "%s CARDSTAMP off (%s: %s): FORMHP-HOSTIDLE estimates from the issue / card periods", MARK, type(exc).__name__, exc)
        return None
