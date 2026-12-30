"""ADMISSION STARVATION GUARD (formhp-admission-giants-1107): aging for the oldest request the KV budget keeps out, without blocking the small.

THE METAL (boot 230v7d / 230v7c, D TP0, rids a7a852a0 uncached 6793 and 1df59d86 uncached 6628, both a 761481-token context, KV pool 1048576
rows): 802 ``D-ADMIT-REFUSED`` in one boot (lifetime 298, lifetime_locked 344, loadback_no_room 133); the two waited 145 s .. 657 s and were
aborted by their client, never admitted. The arithmetic of the gate is right: ``price`` (extend + max_new + page) against ``budget`` (pool -
the running requests' rows - the request's own locked prefix): one 460k request running leaves 1048576 - 461312 - 197056 = 390k for a price
of 568k. A 761k context and a 460k context do not fit one 1M pool TOGETHER. What is wrong is the ORDER: the D-HOL backfill
(``pdflip/hol_overtake.py``: "no clock, no FIFO fallback") lets every later request that fits the free rows run past the refused head, forever,
and the SEAT-AGE displacement that is meant to protect the oldest (``d_park_runtime.displace_for_age``) exists only on the flip form -- on
Form B nobody ever gets the pool back to the head. Each time the running request ended, the next agent request was admitted first.

THE RULE (aging, no new ordering of the small). A request that has waited ``FLLIPER_ADMIT_STARVE_AGE_S`` (20 s) since its first refusal, whose
refusals are all KV gates (lifetime, lifetime_locked, loadback_no_room) and whose whole footprint (context + decode reserve) fits the pool when
it runs ALONE, becomes the HEAD (the first such request of the queue). While a head stands, a request behind it is admitted only if

  * it is TINY (footprint <= ``FLLIPER_ADMIT_STARVE_TINY_ROWS``, 16384 rows: it holds its rows for one short decode), or
  * it CO-FITS: head footprint + the footprint of everything already running or admitted this pass + its own footprint <= pool rows
    (it cannot delay the head: the head would fit beside it).

Everything else is refused for this pass with the gate ``starve_hold`` (named, counted, a deferral like ``lbv_unreleased`` -- the loop goes
on, nothing stops, nothing is parked).

BACKFILL LANE (formhp-admit-backfill-1109, third lane: tiny -> co-fit -> backfill -> hold). In the boots' hold phases the co-fit is often
structurally dead (the example episode: head_need 366282 + running 736159 = 1102441 > pool 1048576 -- nothing fits beside the head until
the running set drains). The lane (checked AFTER the co-fit: what fits beside the head is the co-fit's, never a backfill) admits a held
request when ``foot <= pool - running`` (fits the rows free RIGHT NOW) AND it is GONE before the head could start: its rows stay taken
until its LAST decode token, so the time compared is its RESIDENCY ``T_klein + decode_rows x eff_round`` (review admit-backfill-1109 B1:
the extend alone let a 132k-row request with a 4096-token reserve hold its rows for minutes past the head's crossing -- exactly the
delay the guard exists to stop). ``T_klein`` from the prefill lines the scheduler already measures (chunk_fit / layerpf / PREFILLCLOCK
median), the decode round from DSTEP's effective round (``formhp_dstep.EFF_ROUND``, one token per round = an upper bound). The head's
runway is a SHADOW time (Slurm's term): ``head_need + running - pool`` rows over the dqh-funds rising rate plus the head's load-back
progress, with the rows of this phase's own backfills taken OUT of running and put back into the funds (B2: else every backfill
lengthens the runway that justifies the next one). One runway sample per admission pass (B5). Without any estimate: not through.
Residency rows are the UNCLIPPED rest ``max_new - out`` (review A3: the footprint's decode reserve is clipped at 4096, a 32k request decodes
longer); the extends of ONE pass run one after the other, so each candidate's residency carries the extend seconds of the backfills this pass
already let through (A4). Everything the lane needs per pass (the prefill line, the median) is computed ONCE in ``pass_begin`` (A5,
between RUNs only O(1) from precomputed values); ``verdict`` walks the running set once, ``would_hold`` reads the precomputed values.
Bounded by the overtake's ``MAX_SCAN`` distinct backfills per phase (B4: a rid the adder refuses after the lane is not counted again
every pass) and the extend ceiling of the phase's SUMMED extend seconds (B3: every backfill extend pauses the decode the head
waits for -- that delay is real and is capped per phase, not per chunk; own switch ``FLLIPER_ADMIT_STARVE_BACKFILL_EXTEND_S``, 30 s); counters ``backfill_pass`` and one ``backfill_refused_<why>``
per reason (no_room / no_eta / too_long / cap; counted per evaluation = candidate x pass, not per request), ``backfill_lend_then_hold``
(``verdict`` holds a rid the chunk room was lent for this pass -- the room asked ``would_hold`` first and the lane let it through; review
A6a), one printout per phase on the RELEASE line (with the backfills still running and ``bf_overrun_s``, the head's wait past its shadow
crossing, review A6b). Switch ``FLLIPER_ADMIT_STARVE_BACKFILL``
(default ON; ``0`` = the two-lane path). Concept: Slurm's sched/backfill rule ("start lower priority jobs if doing so does not delay the
expected start time of any higher priority job") and HTCondor's backfill slots, as a concept only. The head waits only for what already
runs; the rows its load-back evicts are not taken from it.
The guard is bounded: it ends when the head is admitted or leaves the queue (abort), and after ``FLLIPER_ADMIT_STARVE_MAX_S`` (300 s) it
expires for that head, which then sits out ``FLLIPER_ADMIT_STARVE_COOLDOWN_S`` (60 s) -- a head the guard cannot get in for another
reason cannot hold the queue forever, and the small ones get their window. A request whose footprint exceeds the pool is NEVER a head
(``STARVE-INFEASIBLE``, once): no order could ever admit it, that is a capacity statement, not starvation.

INSTRUMENT (ARCHITECT-REGELN section 3b): ``ADMIT-STARVED`` (a request waited > ``FLLIPER_ADMIT_STARVE_X_S`` (30 s): gate, why, numbers, the
load-back's progress rows free/needed, the guard's state; throttled per rid), ``STARVE-GUARD ENGAGE / RELEASE / EXPIRE`` and the feature effect
``admission_wait`` (wait seconds of every admitted request that had been refused: p50/p90/max, the open waits' age, holds).

Switch ``FLLIPER_ADMIT_STARVE_GUARD`` (default ON; ``0`` = the old HOL backfill). Group D with the HOL overtake only (``HolPass.on``).
"""
from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

logger = logging.getLogger(__name__)

ENV = "FLLIPER_ADMIT_STARVE_GUARD"
#: third lane inside ``verdict`` (formhp-admit-backfill-1109): a small request may run DURING a hold phase when it fits the rows that are
#: free RIGHT NOW and finishes before the head could start. Default ON; ``0`` = the old two-lane behaviour (tiny / co-fit only).
BF_ENV = "FLLIPER_ADMIT_STARVE_BACKFILL"
#: the lane's own ceiling of the phase's summed extend seconds (review A-gering: it used to share ``LOG_S``, the ADMIT-STARVED log throttle)
BF_EXTEND_ENV = "FLLIPER_ADMIT_STARVE_BACKFILL_EXTEND_S"
#: formhp-h1-1111: a head that cannot start by itself while NOTHING serves (its last refusal is its own load-back / lifetime gate, or the group's
#: no-fund counter runs) does not hold the others: they pass (capacity still counts). Default ON; ``0`` = the guard as before.
STUCK_ENV = "FLLIPER_ADMIT_STARVE_STUCK_HEAD"
AGE_ENV = "FLLIPER_ADMIT_STARVE_AGE_S"
TINY_ENV = "FLLIPER_ADMIT_STARVE_TINY_ROWS"
MAX_ENV = "FLLIPER_ADMIT_STARVE_MAX_S"
COOLDOWN_ENV = "FLLIPER_ADMIT_STARVE_COOLDOWN_S"
X_ENV = "FLLIPER_ADMIT_STARVE_X_S"
LOG_ENV = "FLLIPER_ADMIT_STARVE_LOG_S"
DEFAULTS = {AGE_ENV: 20.0, TINY_ENV: 16384.0, MAX_ENV: 300.0, COOLDOWN_ENV: 60.0, X_ENV: 30.0, LOG_ENV: 30.0, BF_EXTEND_ENV: 30.0}
_OFF = ("0", "off", "false", "no")
STATE_ATTR = "_admit_starve_state"
FE_NAME = "admission_wait"
GATE = "starve_hold"
#: refusals the guard answers: the KV gates (a request refused for any other reason is not waiting for rows)
KV_GATES = ("lifetime", "lifetime_locked", "loadback_no_room", "starve_hold")
MARK = "STARVE-GUARD"
MARK_STARVED = "ADMIT-STARVED"


def _now() -> float:
    return time.monotonic()


def enabled(env=None) -> bool:
    e = os.environ if env is None else env
    return str(e.get(ENV, "1") or "1").strip().lower() not in _OFF


def bf_enabled(env=None) -> bool:
    """The backfill lane of ``verdict`` (formhp-admit-backfill-1109): ON by default, ``FLLIPER_ADMIT_STARVE_BACKFILL=0`` = the old path."""
    e = os.environ if env is None else env
    return str(e.get(BF_ENV, "1") or "1").strip().lower() not in _OFF


def stuck_enabled(env=None) -> bool:
    """formhp-h1-1111: see ``STUCK_ENV``."""
    e = os.environ if env is None else env
    return str(e.get(STUCK_ENV, "1") or "1").strip().lower() not in _OFF


def _num(name: str, env=None) -> float:
    e = os.environ if env is None else env
    try:
        v = float(str(e.get(name, "") or "").strip() or DEFAULTS[name])
    except ValueError:
        v = DEFAULTS[name]
    return max(0.0, v)


class _State:
    __slots__ = ("head", "t_engaged", "head_foot", "held", "held_total", "cooldown", "infeasible", "logged", "engaged_n",
                 "pool", "holds_by_rid", "bf_n", "bf_eta", "bf_ref", "bf_rids", "bf_t", "bf_pass", "bf_eta_pass", "bf_rates",
                 "bf_cost", "bf_pass_t", "bf_pass_ids", "bf_cross_t", "stuck_n", "stuck_counted", "k_begin", "k_idle", "run0")

    def __init__(self) -> None:
        self.head: Optional[str] = None
        self.t_engaged = 0.0
        self.head_foot = 0
        self.held = 0                      # holds since this head engaged
        self.held_total = 0
        self.cooldown: Dict[str, float] = {}   # rid -> time until which it is not a head again
        self.infeasible: set = set()
        self.logged: Dict[str, float] = {}     # rid -> last ADMIT-STARVED time
        self.engaged_n = 0
        self.pool: Optional[int] = None
        self.holds_by_rid: Dict[str, int] = {}
        self.bf_n = 0                      # DISTINCT rids the lane let through since this head engaged (bounded like HolPass.MAX_SCAN)
        self.bf_eta: List[Tuple[float, int, Optional[float], Optional[float]]] = []   # phase samples (now, running rows, funds_now, lb free)
        self.bf_ref: Dict[str, int] = {}   # refusal reasons of this phase (printed once, on RELEASE)
        self.bf_rids: Dict[str, Tuple[int, float]] = {}   # rid -> (footprint, T_klein) of every request the lane let through this phase
        self.bf_t = 0.0                    # their summed T_klein: the extend seconds this phase's backfills pause the decode for
        self.bf_pass = 0                   # admission pass counter (pass_begin): one runway sample per pass
        self.bf_eta_pass = -1              # the pass whose sample ``bf_rates`` holds
        self.bf_rates: Tuple[Optional[float], Optional[float], Optional[float]] = (None, None, None)   # (rows/s, lb rows/s, lb rows left)
        self.bf_cost: Optional["_BfCost"] = None   # the prefill-cost lines, computed ONCE per pass in ``pass_begin`` (review A5)
        self.bf_pass_t = 0.0               # extend seconds of the backfills THIS pass already let through (their extends run in series, A4)
        self.bf_pass_ids: Dict[str, float] = {}   # rid -> T_klein of those
        self.stuck_n = 0                   # formhp-h1-1111 review: passes of this head in which the stuck release was used (bounded by the no-fund reroute N)
        self.stuck_counted = -1            # the pass (bf_pass) the last count was taken in
        self.k_begin = 0                   # the head's refusal count (book ``k``) when this pass opened: a larger one = refused IN this pass
        self.run0 = False                  # this pass opened with nothing serving (no running request, no chunked request)
        self.k_idle = None                 # the refusal count of the head's last refusal that came from a pass with nothing running (set by pass_end)
        self.bf_cross_t: Optional[float] = None   # first lane sample at which the head's shadow runway was 0 (its rows could start: bf_overrun_s)


#: rid -> first-refusal time of every request still waiting (the open waits of the feature effect)
_OPEN: Dict[str, float] = {}
STATS: Dict[str, int] = {"engaged": 0, "released": 0, "expired": 0, "holds": 0, "tiny_pass": 0, "cofit_pass": 0, "starved_lines": 0,
                         "infeasible": 0,
                         "backfill_pass": 0, "backfill_refused_no_room": 0, "backfill_refused_no_eta": 0,
                         "backfill_refused_too_long": 0, "backfill_refused_cap": 0, "backfill_lend_then_hold": 0,
                         "stuck_head_pass": 0}
#: heads whose STUCK-HEAD line was said (one line per head and reason)
_STUCK_SAID: set = set()
#: formhp-h1-1111 review 2: head rid -> passes of its stuck release, kept ACROSS release / expiry / re-engagement (MAX_S, cooldown): a steady inflow of
#: heavy followers would otherwise restart the bound at every engagement and W50 never fires. Cleared when the rid leaves the queue.
_STUCK_N: Dict[str, int] = {}


def state_of(sched: Any) -> _State:
    d = sched.__dict__
    st = d.get(STATE_ATTR)
    if st is None:
        st = d[STATE_ATTR] = _State()
    return st


def _book(sched: Any) -> dict:
    from flliper.srt.pdflip import d_admit_refusal as DAR

    return sched.__dict__.get(DAR.STATE_ATTR) or {}


# --------------------------------------------------------------------------------------------------------------------------
# feature effect: how long an admitted request had waited
# --------------------------------------------------------------------------------------------------------------------------
def _fe():
    try:
        from flliper.srt import feature_effect as fe

        if FE_NAME not in fe._FEATURES:
            fe.register(FE_NAME, "wait_s_of_a_refused_request_until_admitted", _num(X_ENV), None,
                        cost="one_dict_read_per_waiting_request_per_pass;_one_footprint_sum_per_held_request;_backfill_lane:_prefill_line_fits_and_median_once_"
                             "per_pass_in_pass_begin,_O(1)_per_candidate,_one_funds_read_per_pass",
                        lower_is_better=True, physics_src="the_longest_decode_already_running(a_head_waits_for_what_runs)",
                        verdict_fn=_verdict)
        return fe
    except Exception:  # noqa: BLE001 -- an instrument never stops the admission
        return None


def _verdict(f, win_s: float):
    from flliper.srt import feature_effect as fe

    w = f.samples.get("metric", [])
    c = f.counters
    now = _now()
    ages = [now - t0 for t0 in list(_OPEN.values())]
    omax = max(ages) if ages else 0.0
    wmax = max(max(w) if w else 0.0, omax)
    extra = (f"admitted_after_wait={len(w)} wait_s_p50={fe.fmt(fe.pct(w, 0.5)) if w else '-'} "
             f"wait_s_p90={fe.fmt(fe.pct(w, 0.9)) if w else '-'} wait_s_max={fe.fmt(wmax)} open={len(ages)} open_age_s_max={fe.fmt(omax)} "
             f"holds={int(c.get('holds', 0))} engaged={int(c.get('engaged', 0))} expired={int(c.get('expired', 0))} "
             f"starved_lines={int(c.get('starved_lines', 0))} backfill_admitted={int(c.get('backfill_pass', 0))} "
             f"backfill_refused_no_room={int(c.get('backfill_refused_no_room', 0))} "
             f"backfill_refused_no_eta={int(c.get('backfill_refused_no_eta', 0))} "
             f"backfill_refused_too_long={int(c.get('backfill_refused_too_long', 0))} "
             f"backfill_refused_cap={int(c.get('backfill_refused_cap', 0))} "
             f"backfill_lend_then_hold={int(c.get('backfill_lend_then_hold', 0))} "
             f"x_s={fe.fmt(_num(X_ENV))} age_s={fe.fmt(_num(AGE_ENV))}")
    if wmax > _num(X_ENV):
        return "HARM", f"a_request_waited_{wmax:.1f}_s_>_{_num(X_ENV):.0f}_s_in_the_admission", extra
    if not w and not ages:
        return "NO_EFFECT", "no_refused_request_in_the_window", extra
    p90 = fe.pct(w, 0.9) if w else 0.0
    return "OK", f"max_wait_{wmax:.1f}_s_<=_{_num(X_ENV):.0f}_s_(p90_{fe.fmt(p90)})", extra


def _count(key: str, n: float = 1.0) -> None:
    STATS[key] = STATS.get(key, 0) + int(n)
    fe = _fe()
    if fe is not None:
        try:
            fe.count(FE_NAME, key, n)
        except Exception:  # noqa: BLE001
            pass


def note_admitted_wait(sched: Any, rid: str, waited_s: float) -> None:
    """``rid`` was admitted after ``waited_s`` of refusals (called by ``d_admit_refusal.note_admitted``): the wait sample; if it was the
    head, the guard is released."""
    try:
        fe = _fe()
        if fe is not None:
            fe.observe(FE_NAME, float(waited_s))
        _OPEN.pop(str(rid), None)
        st = state_of(sched)
        if st.head == str(rid):
            _release(st, "admitted", waited_s, sched)
        st.logged.pop(str(rid), None)
        st.holds_by_rid.pop(str(rid), None)
    except Exception:  # noqa: BLE001
        pass


# --------------------------------------------------------------------------------------------------------------------------
# the guard
# --------------------------------------------------------------------------------------------------------------------------
def _bf_running_n(st: _State, sched: Any, running_batch: Any = None) -> int:
    """How many of this phase's backfills still stand in the running batch (review A6b: the lane's possible damage to the head)."""
    if not st.bf_rids:
        return 0
    try:
        rb = running_batch if running_batch is not None else getattr(sched, "running_batch", None)
        return sum(1 for r in (getattr(rb, "reqs", None) or ()) if str(getattr(r, "rid", "")) in st.bf_rids)
    except Exception:  # noqa: BLE001 -- an instrument
        return 0


def _release(st: _State, why: str, waited_s: float = 0.0, sched: Any = None, running_batch: Any = None) -> None:
    if st.head is None:
        return
    key = "released" if why != "expired" else "expired"
    _count(key)
    now = _now()
    overrun = 0.0 if st.bf_cross_t is None else max(0.0, now - st.bf_cross_t)
    logger.info("%s %s head=%s why=%s head_waited_s=%.1f holds=%d backfill_pass=%d backfill_refused={%s} backfill_running=%d "
                "bf_overrun_s=%.1f (the backfills still in the running batch; the head's wait past its shadow crossing as the lane saw it) "
                "(since engage %.1f s)",
                MARK, "RELEASE" if why != "expired" else "EXPIRE",
                st.head[:8], why, waited_s, st.held, st.bf_n,
                ",".join(f"{k}:{v}" for k, v in sorted(st.bf_ref.items())), _bf_running_n(st, sched, running_batch), overrun,
                now - st.t_engaged)
    for k in [k for k in _STUCK_SAID if k[0] == str(st.head)]:
        _STUCK_SAID.discard(k)         # formhp-h1-1111 review: a head that comes back says its STUCK-HEAD line again
    st.head = None
    st.held = 0
    st.bf_rates = (None, None, None)   # review A1: a rate of this phase never answers ``would_hold`` of the next one
    st.bf_cost = None


def pass_begin(sched: Any, running_batch: Any, waiting: Iterable[Any], *, on: bool = True) -> Optional[str]:
    """Start of an admission pass: set the decode-idle flag the load-back budget reads, drop / expire the head, pick the head.
    Returns the head rid (or None). Never raises."""
    try:
        tree = getattr(sched, "tree_cache", None)
        if tree is not None:
            try:
                tree._p0e_decode_idle = bool(running_batch is None or running_batch.is_empty())
            except Exception:  # noqa: BLE001 -- a slotted double
                pass
        st = state_of(sched)
        now = _now()
        queue = list(waiting)
        rids = {str(getattr(q, "rid", "")) for q in queue}
        book = _book(sched)
        for r in [r for r in _STUCK_N if r not in rids]:
            _STUCK_N.pop(r, None)            # formhp-h1-1111 review 2: the head left the queue -- its bound starts afresh if it ever returns
        # the open waits (feature effect; independent of the guard's switch): queued requests with a refusal on the book
        for r in list(_OPEN):
            if r not in rids:
                _OPEN.pop(r, None)
        for q in queue:
            r = str(getattr(q, "rid", ""))
            ent = book.get(r)
            if ent is not None:
                _OPEN[r] = ent["t0"]
        if not on or not enabled():
            if st.head is not None:
                _release(st, "off")
            return None
        if st.head is not None:
            if st.head not in rids:
                _release(st, "left_the_queue", now - st.t_engaged, sched, running_batch)
            elif now - st.t_engaged > _num(MAX_ENV):
                st.cooldown[st.head] = now + _num(COOLDOWN_ENV)
                _release(st, "expired", now - st.t_engaged, sched, running_batch)
        if st.head is None:
            _pick(sched, st, queue, book, now)
        elif bf_enabled():
            st.pool = _pool_now(sched, st.pool)   # the pool can grow (allocator grow_size) -- the lane's room and runway read it fresh
        st.bf_pass += 1
        if st.head is not None:   # formhp-h1-1111 review: the head's refusal count when this pass opened / whether this pass opened with nothing serving
            ent_h = book.get(st.head) or {}
            st.k_begin = int(ent_h.get("k", 0) or 0)
            st.run0 = _nothing_serves(sched, running_batch)
        st.bf_pass_t, st.bf_pass_ids = 0.0, {}     # the extends of ONE pass run in series (review A4)
        if st.head is not None and bf_enabled():
            st.bf_cost = _bf_precompute()          # review A5: the fits and the median ONCE per pass, never per candidate / per ``would_hold``
        return st.head
    except Exception:  # noqa: BLE001 -- an instrument/guard never stops the admission
        return None


def _pick(sched: Any, st: _State, queue: List[Any], book: dict, now: float) -> None:
    from flliper.srt.managers import admission_budget as AB

    age = _num(AGE_ENV)
    tiny = int(_num(TINY_ENV))
    pool = AB.pool_rows(sched)
    st.pool = pool
    for q in queue:
        rid = str(getattr(q, "rid", ""))
        ent = book.get(rid)
        if ent is None or now - ent["t0"] < age:
            continue
        if st.cooldown.get(rid, 0.0) > now:
            continue
        gates = ent.get("gates") or {}
        kv_n = sum(n for g, n in gates.items() if g in KV_GATES)
        last = (ent.get("last") or ("",))[0]
        if not gates or last not in KV_GATES or 2 * kv_n < sum(gates.values()):
            continue   # what refuses it is not mostly the KV rows: holding the others would not help it
        _ctx, foot = AB.footprint_rows(q)
        if foot <= tiny:
            continue
        if pool is None or foot > pool:
            if rid not in st.infeasible:
                st.infeasible.add(rid)
                _count("infeasible")
                logger.info("%s INFEASIBLE rid=%s footprint=%d pool=%s: it does not fit the pool even alone -- no order admits it, "
                            "not a starvation (no guard)", MARK, rid[:8], foot, pool)
            continue
        st.head, st.t_engaged, st.head_foot, st.held = rid, now, foot, 0
        st.bf_n, st.bf_eta, st.bf_ref, st.bf_rids, st.bf_t, st.bf_eta_pass = 0, [], {}, {}, 0.0, -1   # per-phase backfill state
        st.stuck_n, st.stuck_counted, st.k_begin, st.k_idle = int(_STUCK_N.get(rid, 0)), -1, 0, None
        st.bf_rates, st.bf_cost, st.bf_cross_t = (None, None, None), None, None   # review A1: nothing of the previous head's phase survives
        st.engaged_n += 1
        _count("engaged")
        logger.info("%s ENGAGE head=%s waited_s=%.1f footprint=%d pool=%s tiny_rows=%d gates=%s: from now a request behind it is "
                    "admitted only if it is tiny or fits beside the head (head + running + its own <= pool); everything else "
                    "waits as gate=%s (n=%d)", MARK, rid[:8], now - ent["t0"], foot, pool, tiny,
                    ",".join(f"{g}:{n}" for g, n in sorted(gates.items())), GATE, st.engaged_n)
        return


def _pool_now(sched: Any, old: Optional[int]) -> Optional[int]:
    from flliper.srt.managers import admission_budget as AB

    p = AB.pool_rows(sched)
    return old if p is None else int(p)


def _running_rows(sched: Any, adder: Any, req: Any, running_batch: Any) -> int:
    return _running_split(sched, adder, req, running_batch)[0]


def _credit_prot(req: Any) -> int:
    """The committed tree prefix of ``req`` -- the Form-B equivalent of ``formhp_kv_elastic._protected``:
    ``cache_protected_len``, or the arrival match's ``prefix_indices`` while nothing is committed yet."""
    try:
        p = int(getattr(req, "cache_protected_len", 0) or 0)
        if p > 0:
            return p
        return len(getattr(req, "prefix_indices", None) or ())
    except (TypeError, ValueError):
        return 0


def distinct_rows_credit(sched: Any, reqs: Iterable[Any]) -> int:
    """The rows the counted members share with EACH OTHER, counted once: the same trie arithmetic as
    ``formhp_kv_elastic.census`` (formhp-kvplatz-1027) -- member j keeps ``max_{i<j} pair_credit(LCP(i, j), ...)``, one
    page-floored credit per member, never one per pair. The LCPs ride on D-MEM-SHARE's cached book
    (``d_mem_share.book(sched).lcp_of``, replicated token ids); the protection lengths are ``cache_protected_len`` resp.
    the matched ``prefix_indices``; pairs only inside one ``extra_key``. Running status is True for every member (this
    walk sees only what runs or was admitted THIS pass), the page comes from ``d_seat_vram._page_size``. PURE READ: no
    census state is touched (the book's ``refused`` set and the share-guard stay untouched -- the census keeps its own
    guard), never raises (anything odd -> 0), and active on the Form-B solo host only
    (``getattr(sched, "_formhp_solo", False) is True``) and while D-MEM-SHARE's own switch is on
    (``formhp_kv_elastic.share_on()`` -- off: credit 0, the book is not even opened); everywhere else it returns 0 and
    the sums are exactly the old ones. The result is remembered per admission pass (guard counter ``bf_pass`` + the
    member ids), so the walk runs once per pass, not once per candidate. Boot hf6v: three twins on one prompt ran as ``running=2516649`` over a pool of 2097152 -- the prefix
    sits ONCE on the card but counted three times, so neither the co-fit nor the backfill room check could ever be met
    and a small request waited 189 s on ``starve_hold``."""
    try:
        if getattr(sched, "_formhp_solo", False) is not True:
            return 0
        from flliper.srt import formhp_kv_elastic as KE

        if not KE.share_on():
            return 0        # review A-1: D-MEM-SHARE off -> the census itself counts whole -- same reading here, and the
                            # book stays uncalled: its lcp cache does not grow behind a switched-off share
        members = [r for r in reqs if r is not None]
        if len(members) < 2:
            return 0
        # review A-2: the O(n^2) credit is computed ONCE per admission pass -- key: the guard's own pass counter
        # (``bf_pass``, raised in ``pass_begin``; no own clock, no tick) + the ids of the counted members. A grown
        # ``can_run_list`` (new ids) or the next pass recomputes; the lane reads the SAME numbers every candidate.
        st_c = sched.__dict__.get(STATE_ATTR)
        memo_key = (int(getattr(st_c, "bf_pass", 0) or 0), tuple(id(r) for r in members))
        memo = getattr(sched, "_admit_starve_credit_memo", None)
        if isinstance(memo, tuple) and len(memo) == 2 and memo[0] == memo_key:
            return int(memo[1])
        from flliper.srt.managers import admission_budget as AB
        from flliper.srt.pdflip import d_mem_share as dms
        from flliper.srt.pdflip.d_seat_vram import _page_size

        bk = dms.book(sched)
        page = max(1, int(_page_size(sched)))
        rids = [str(getattr(r, "rid", "") or id(r)) for r in members]
        prots = [_credit_prot(r) for r in members]
        keys = [getattr(r, "extra_key", None) for r in members]
        total_credit = 0
        for j in range(len(members)):
            cr = 0
            for i in range(j):
                if keys[i] != keys[j]:
                    continue
                n = bk.lcp_of(rids[i], rids[j], members[i], members[j])
                if n < page:
                    continue
                # every member counts as running: what this walk sees is admitted already
                cr = max(cr, KE.pair_credit(n, True, prots[i], True, prots[j], page))
            if cr:
                ctx = AB.footprint_rows(members[j])[0]   # a credit never exceeds the member's own context rows
                total_credit += min(cr, int(ctx))
        try:
            setattr(sched, "_admit_starve_credit_memo", (memo_key, int(total_credit)))
        except Exception:  # noqa: BLE001 -- a slotted double: recompute per call, still bounded by the member count
            pass
        return int(total_credit)
    except Exception:  # noqa: BLE001 -- the distinct count is a bonus; without it the sums stand as before
        return 0


def _running_split(sched: Any, adder: Any, req: Any, running_batch: Any, bf_rids: Optional[Dict[str, Any]] = None) -> Tuple[int, int]:
    """``(rows of what runs, the part of it this phase's backfills hold)`` -- one walk; the second term only when ``bf_rids`` is given."""
    from flliper.srt.managers import admission_budget as AB

    seen = set()
    total = 0
    bf = 0
    counted: List[Any] = []
    pools: List[Iterable[Any]] = [getattr(running_batch, "reqs", None) or (), getattr(adder, "can_run_list", None) or ()]
    cr = getattr(sched, "chunked_req", None)
    if cr is not None:
        pools.append([cr])
    for pool in pools:
        for r in pool:
            if r is req or id(r) in seen:
                continue
            seen.add(id(r))
            counted.append(r)
            f = AB.footprint_rows(r)[1]
            total += f
            if bf_rids and str(getattr(r, "rid", "")) in bf_rids:
                bf += f
    # formhp-starve-distinct-1111 (boot hf6v): a prompt prefix two members hold is ONE set of tree pages on the
    # card -- subtract the census credit so the co-fit and the backfill room check see the DISTINCT rows (never below 0).
    # ``bf`` stays the RAW footprint sum of this phase's backfills (no credit): it only ever SUBTRACTS from the runway's
    # ``running`` (review B2), so the uncredited sum keeps the lane conservative. Contract ``(total, bf)`` unchanged.
    total = max(0, total - distinct_rows_credit(sched, counted))
    return total, bf


def _bf_cap() -> int:
    """Backfills per hold phase, bounded like the HOL overtake's scan cap (same ``MAX_SCAN``, pdflip/hol_overtake.py)."""
    try:
        from flliper.srt.pdflip.hol_overtake import MAX_SCAN

        return int(MAX_SCAN)
    except Exception:  # noqa: BLE001 -- the cap constant is a nicety, 8 is its own value
        return 8


def _bf_uncached(req: Any) -> Optional[int]:
    """The request's own uncached token count -- the work its extend actually does -- from the REFUSED-parts the X-gate leaves on the Req
    (``pdflip/d_admit_refusal.XGATE_ATTR``); None when it never was priced (then the lane falls back to the context size)."""
    try:
        from flliper.srt.pdflip import d_admit_refusal as DAR

        xg = getattr(req, DAR.XGATE_ATTR, None)
        if isinstance(xg, tuple) and len(xg) == 2:
            return max(0, int(xg[0]))
    except Exception:  # noqa: BLE001
        pass
    return None


class _BfCost:
    """The prefill-cost readings of ONE admission pass, computed in ``pass_begin`` (review A5): the wide-pass line and the all-pass line (a, b),
    the fitted knee model, the FORMHP-PREFILLCLOCK median tok/s. ``finish_s(n)`` is O(1) -- no fit, no sort, no list copy."""

    __slots__ = ("wide", "line", "wide_min", "model", "med")

    def __init__(self, wide, line, wide_min, model, med) -> None:
        self.wide, self.line, self.wide_min, self.model, self.med = wide, line, int(wide_min), model, med

    def finish_s(self, tokens: int) -> Optional[float]:
        n = int(tokens)
        if n <= 0:
            return 0.0       # a full cache hit costs no extend (its residency is then its decode alone)
        ln = self.wide if (n >= self.wide_min and self.wide is not None) else self.line
        if ln is not None:
            ms = float(ln[0]) + float(ln[1]) * n
            return ms / 1000.0 if ms > 0 else None
        if self.model is not None:
            ms = self.model.wall_ms(n)
            return ms / 1000.0 if ms > 0 else None
        if self.med is not None and self.med > 0:
            return n / self.med
        return None


def _bf_precompute() -> "_BfCost":
    """Predicted seconds of an extend, from the rates the scheduler already carries -- no new sensor (review 09.11. (3)): the size-aware
    ``formhp_chunk_fit`` wide-pass line (tokens >= WIDE_PASS_MIN_ROWS), else its all-pass ``chunk_line`` least-squares line, else the fitted
    knee model ``formhp_layerpf.learned_model``, else the FORMHP-PREFILLCLOCK median of ``formhp_pdconc.plain_rounds``. Each source that has
    not measured yet is None; without any, ``finish_s`` is None -- the lane does NOT let through (it stays a bonus, never a duty). Run ONCE per
    pass (``pass_begin``): the fits are least-squares over <= 64 points and the median a sort -- never in ``verdict`` / ``would_hold``."""
    wide = line = model = med = None
    wide_min = 1 << 62
    try:
        from flliper.srt import formhp_chunk_fit as CF

        wide_min = int(CF.WIDE_PASS_MIN_ROWS)
        wide = CF.wide_pass_line()
        line = CF.chunk_line()
    except Exception:  # noqa: BLE001 -- next source
        pass
    try:
        from flliper.srt import formhp_layerpf as LP

        model = LP.learned_model()
    except Exception:  # noqa: BLE001 -- next source
        pass
    try:
        from flliper.srt import formhp_pdconc as pdc

        rates = sorted(t / (w / 1000.0) for t, w in pdc.plain_rounds() if int(t) > 0 and float(w) > 0.0)
        k = len(rates)
        if k:
            mid = k // 2
            med = rates[mid] if k % 2 else (rates[mid - 1] + rates[mid]) / 2.0
    except Exception:  # noqa: BLE001 -- no instrument reads at all
        pass
    return _BfCost(wide, line, wide_min, model, med)


def _bf_finish_s(tokens: int, cost: Optional["_BfCost"]) -> Optional[float]:
    """Seconds of one ``tokens``-token extend on this pass's precomputed readings (``_bf_precompute``); None = no estimate."""
    return None if cost is None else cost.finish_s(tokens)


def _bf_resident_s(t_klein: Optional[float], decode_rows: int) -> Optional[float]:
    """Seconds ``req`` HOLDS its footprint once admitted (review admit-backfill-1109 B1): its rows stay taken until its last decode token,
    not until its extend ends -- ``T_klein + decode_rows x eff_round``. ``decode_rows`` = footprint - context (the remaining, clipped
    decode reserve the footprint carries); the round = DSTEP's effective decode round (``formhp_dstep.EFF_ROUND['ms']``, the window EMA
    the CHUNK-ROOM hold price reads too), at ONE token per round -- an upper bound (a speculative round emits >= 1 token), so the lane errs
    toward holding. None = no decode round measured yet (then the lane does not let through)."""
    if t_klein is None:
        return None
    n = max(0, int(decode_rows))
    if n == 0:
        return float(t_klein)
    try:
        from flliper.srt import formhp_dstep as DS

        ms = DS.eff_round().get("ms")
    except Exception:  # noqa: BLE001 -- no round reading: no estimate
        return None
    if ms is None or float(ms) <= 0.0:
        return None
    return float(t_klein) + n * float(ms) / 1000.0


def _bf_sample(st: _State, sched: Any, running_ex: int, bf_hold: int, now: float) -> None:
    """ONE runway sample per admission pass (review admit-backfill-1109 B5: not one ``funds_now`` per held candidate): the funds and the
    head's load-back free rows with this phase's backfills put BACK (their rows are assumed gone before the head starts -- Slurm's shadow
    time ignores the backfilled jobs), the running rows without them (B2). Rates over the oldest and the newest sample of the phase."""
    st.bf_eta_pass = st.bf_pass
    funds: Optional[float] = None
    try:
        from flliper.srt import formhp_room_gate as RG

        funds = RG.funds_now(sched)
    except Exception:  # noqa: BLE001 -- the running-drain reading is the fallback
        pass
    if funds is not None:
        funds += bf_hold
    lb_free: Optional[float] = None
    lb_left: Optional[float] = None
    try:
        from flliper.srt.mem_cache import lb_evict_budget as LBB

        lb = LBB.progress_of(st.head) if st.head else None
        if lb is not None:
            lb_left = max(0.0, float(lb[0]) - float(lb[1]) - bf_hold)
            lb_free = float(lb[1]) + bf_hold
    except Exception:  # noqa: BLE001 -- no load-back book entry: the funding term alone decides
        pass
    if st.bf_cross_t is None and st.pool is not None and int(st.head_foot) + int(running_ex) <= int(st.pool):
        st.bf_cross_t = now               # the head's rows are free by running alone from here on: the wait past this is the lane's (A6b)
    st.bf_eta.append((now, int(running_ex), funds, lb_free))
    if len(st.bf_eta) > 2:
        st.bf_eta[:] = [st.bf_eta[0], st.bf_eta[-1]]   # oldest and newest: the rate over the whole phase, not the last two passes
    rate: Optional[float] = None
    rate_lb: Optional[float] = None
    if len(st.bf_eta) == 2:
        (t0, run0, fun0, free0), (t1, run1, fun1, free1) = st.bf_eta
        dt = t1 - t0
        if dt > 0:
            if fun0 is not None and fun1 is not None and fun1 > fun0:
                rate = (fun1 - fun0) / dt                # dqh-funds: the funds rise toward the crossing
            elif run0 > run1:
                rate = (run0 - run1) / dt                # seats ended: running rows fall toward the crossing
            if free0 is not None and free1 is not None and free1 > free0:
                rate_lb = (free1 - free0) / dt
    st.bf_rates = (rate, rate_lb, lb_left)


def _bf_head_eta_s(st: _State, running_ex: int, pool: int) -> Optional[float]:
    """The head's SHADOW runway in seconds from this pass's sample (``_bf_sample``): ``head_left = max(0, head_need + running_ex - pool)``
    rows must still idle out (``running_ex`` = what runs WITHOUT this phase's backfills, B2) AND its load-back must have its rows. A
    phase without observed progress has no estimate (None)."""
    rate, rate_lb, lb_left = st.bf_rates
    parts: List[float] = [0.0]
    left = max(0, int(st.head_foot) + int(running_ex) - int(pool))
    if left > 0:
        if rate is None or rate <= 0:
            return None
        parts.append(left / rate)
    if lb_left is not None and lb_left > 0:
        if rate_lb is None or rate_lb <= 0:
            return None
        parts.append(lb_left / rate_lb)
    return max(parts)


def _bf_refuse(st: _State, why: str) -> None:
    st.bf_ref[why] = st.bf_ref.get(why, 0) + 1
    _count("backfill_refused_" + why)


def _bf_decode_rows(req: Any, foot: int, ctx: int) -> int:
    """The rows ``req`` keeps taking while it decodes: the UNCLIPPED rest ``max_new - out`` (review A3: ``foot - ctx`` is the reserve clipped at
    FLLIPER_CLIP_MAX_NEW_TOKENS_ESTIMATION, 4096 -- a 32k request decodes longer and the residency would not be an upper bound)."""
    clipped = max(0, int(foot) - int(ctx))
    mx = getattr(getattr(req, "sampling_params", None), "max_new_tokens", None)
    if mx is None:
        return clipped
    try:
        return max(clipped, int(mx) - len(getattr(req, "output_ids", None) or ()))
    except (TypeError, ValueError):
        return clipped


def _bf_check(st: _State, sched: Any, req: Any, ctx: int, foot: int, pool: Optional[int], running: int, bf_hold: int,
              sample: bool = True) -> Tuple[bool, str, float]:
    """The lane's rule, without counters: ``(admit, refusal reason, T_klein)``. ``sample=False`` = read-only (no runway sample taken;
    the last pass's rates decide) -- for a predicate that must not change state."""
    rid = str(getattr(req, "rid", ""))
    known = st.bf_rids.get(rid)
    if pool is None or foot > int(pool) - int(running):
        return False, "no_room", 0.0      # beside what runs there is no room even for a short stay: capacity, not this lane's kind
    if known is None and st.bf_n >= _bf_cap():
        return False, "cap", 0.0
    tokens = _bf_uncached(req)
    t_klein = _bf_finish_s(tokens if tokens is not None else ctx, st.bf_cost)
    t_res = _bf_resident_s(t_klein, _bf_decode_rows(req, foot, ctx))
    # review-Befund 5: ``running`` counts DISTINCT rows (shared prefixes once) while ``bf_hold`` is the RAW sum of the
    # phase's backfills -- subtracting the raw part from the distinct total can undershoot; clamp at the source so the
    # runway's ``head_left`` never sees a negative running.
    running_ex = max(0, int(running) - int(bf_hold))
    if sample and st.bf_eta_pass != st.bf_pass:
        _bf_sample(st, sched, running_ex, int(bf_hold), _now())
    eta = _bf_head_eta_s(st, running_ex, int(pool))
    if t_klein is None or t_res is None or eta is None:
        return False, "no_eta", 0.0       # without the estimates the lane cannot promise "gone before the head" -- stay held
    spent = st.bf_t - (known[1] if known is not None else 0.0)
    pending = st.bf_pass_t - st.bf_pass_ids.get(rid, 0.0)   # the extends of the backfills this pass already let through run BEFORE this one (A4)
    if spent + t_klein > _num(BF_EXTEND_ENV) or not t_res + pending < eta:
        return False, "too_long", float(t_klein)   # the phase's extend budget is spent, or it is still resident when the head could start
    return True, "", float(t_klein)


def _backfill_lane(st: _State, sched: Any, req: Any, ctx: int, foot: int, pool: Optional[int], running: int, bf_hold: int = 0) -> bool:
    """The third lane after the tiny window and the co-fit (formhp-admit-backfill-1109; Slurm sched/backfill / HTCondor backfill as
    concept): a held request runs during a hold phase when its footprint fits the rows free RIGHT NOW (``foot <= pool - running``) AND
    its RESIDENCY (extend + decode, ``_bf_resident_s``) ends before the head's shadow runway, bounded by ``MAX_SCAN`` distinct backfills
    per phase and ``LOG_S`` summed extend seconds per phase. Without the estimates: not through. Returns True = admit."""
    ok, why, t_klein = _bf_check(st, sched, req, ctx, foot, pool, running, bf_hold, sample=True)
    if not ok:
        _bf_refuse(st, why)
        return False
    rid = str(getattr(req, "rid", ""))
    known = st.bf_rids.get(rid)
    if known is None:
        st.bf_n += 1                      # a rid the adder refuses after the lane is re-judged next pass, never re-counted (B4)
        _count("backfill_pass")
        st.bf_t += t_klein
    else:
        st.bf_t += t_klein - known[1]
    st.bf_rids[rid] = (int(foot), float(t_klein))
    if rid not in st.bf_pass_ids:
        st.bf_pass_ids[rid] = float(t_klein)
        st.bf_pass_t += float(t_klein)
    return True


def _bf_note_lend_then_hold(sched: Any, rid: str) -> None:
    """Review A6a: ``verdict`` holds ``rid`` although the chunk room was lent for it this pass (``RoomGate.grow_for``): the room's read-only
    ``would_hold`` let it through on the lane's last-pass rates and the admission, with this pass's sample / the adder's rows, held it. The
    count says how often (if it is noticeable the read is made more conservative). Never raises."""
    try:
        from flliper.srt import formhp_room_gate as RG

        if rid in RG.get(sched).grow_for:
            _count("backfill_lend_then_hold")
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _nothing_serves(sched: Any, running_batch: Any) -> bool:
    """No running request and no chunked request: what ran BEFORE this pass (the requests the adder takes in this very pass do not count)."""
    rb = running_batch if running_batch is not None else getattr(sched, "running_batch", None)
    return not list(getattr(rb, "reqs", None) or ()) and getattr(sched, "chunked_req", None) is None


def _stuck_limit() -> int:
    """The bound of the stuck release per head: the group's no-fund reroute N (``D-NOFUND-HEAD`` answers W50 after that many passes of the head's own
    refusals with nothing admitted -- admissions through this release reset that counter, so the release stops after N passes and lets the counter run).
    0 = no reroute configured: no bound."""
    try:
        from flliper.srt.pdflip.d_wall_head import nofund_reroute_n

        return int(nofund_reroute_n())
    except Exception:  # noqa: BLE001
        return 0


def _head_stuck(sched: Any, st: _State, running_batch: Any) -> Optional[str]:
    """formhp-h1-1111 (boot 034501 and the wedge: 4..7 queued, 0 running, 30 s..300 s without a first token): the guard
    held every request behind a head that could NOT start by itself -- its own refusal was ``loadback_no_room`` (the eviction short of the
    load-back rows), ``D-NOFUND-HEAD`` fired, nothing ran -- and the backfill lane answered ``no_eta`` 183 times (no runway estimate without
    anything running): ``STARVE-GUARD RELEASE ... backfill_pass=0 backfill_refused={no_eta:183}``. Holding the others cannot help a head that
    does not wait for the running set to end. Returns the reason when NOTHING serves (no running request, no chunked request: what ran BEFORE
    this pass) and the head's own refusal is the cause: its last book gate is ``loadback_no_room`` (a ``lifetime`` head keeps the guard: the
    followers would refill the pool it waits for) AND that refusal is current -- the head was refused IN this pass (its book count grew since the
    pass opened) or the last refusal came from a pass that also ran with nothing serving (review: in the first pass after the running set drained
    the followers must not fill the pool before the head tried itself) -- or the ``D-NOFUND-HEAD`` counter runs (it only counts passes with nothing
    running and the head refused). Bounded per head by ``_stuck_limit`` passes (review: admissions through this release reset the no-fund counter,
    so a steady inflow would otherwise keep the head from W50 for ever). Never raises."""
    try:
        if not stuck_enabled() or st.head is None:
            return None
        if not _nothing_serves(sched, running_batch):
            return None
        lim = _stuck_limit()
        if lim > 0 and st.stuck_n >= lim:
            return None
        ent = _book(sched).get(st.head) or {}
        last = (ent.get("last") or ("",))[0]
        k = int(ent.get("k", 0) or 0)
        if last == "loadback_no_room" and (k > st.k_begin or (st.k_idle is not None and st.k_idle == k)):
            return last
        if int(getattr(sched, "_pdflip_nofund_head_state", None) or 0) > 0:
            return "nofund"
        return None
    except Exception:  # noqa: BLE001 -- unreadable: the guard as before
        return None


def _stuck_pass(sched: Any, st: _State, running_batch: Any, req: Any, foot: int, running: int, pool: Optional[int]) -> bool:
    """True = ``req`` passes because the head is stuck and ``req`` fits the pool beside what runs (capacity is not waived: the adder would
    fail it anyway). One line per head and reason."""
    why = _head_stuck(sched, st, running_batch)
    if why is None or pool is None or int(foot) > int(pool) - int(running):
        return False
    if st.stuck_counted != st.bf_pass:   # one count per pass: the bound is in passes of the head, not in followers
        st.stuck_counted = st.bf_pass
        st.stuck_n += 1
        _STUCK_N[str(st.head)] = st.stuck_n
    key = (str(st.head), why)
    if key not in _STUCK_SAID:
        _STUCK_SAID.add(key)
        logger.info("%s STUCK-HEAD head=%s why=%s: nothing runs and the head cannot start by itself (its own gate, not the running set) -- "
                    "the requests behind it pass (capacity still counts); %d held so far", MARK, str(st.head)[:8], why, st.held)
    return True


def _judge(sched: Any, st: _State, adder: Any, req: Any, running_batch: Any) -> Tuple[str, int, int, Optional[int], int, int]:
    """The guard's rule for ``req`` against the standing head, without side effects: ``(kind, footprint, running, pool, bf_hold, ctx)`` with kind
    ``"head"`` (it IS the head), ``"tiny"``, ``"cofit"`` (admitted) or ``"hold"``. ONE rule for the admission's ``verdict`` and the chunk room's
    ``would_hold``. The running set is walked ONCE (review A5): ``running`` is its total, ``bf_hold`` the part this phase's backfills hold (only
    with the lane on), ``ctx`` the request's context rows -- the lane needs all three."""
    rid = str(getattr(req, "rid", ""))
    if rid == st.head:
        return "head", 0, 0, None, 0, 0
    from flliper.srt.managers import admission_budget as AB

    ctx, foot = AB.footprint_rows(req)
    if foot <= int(_num(TINY_ENV)):
        return "tiny", int(foot), 0, None, 0, int(ctx)
    pool = st.pool if st.pool is not None else AB.pool_rows(sched)
    running, bf_hold = _running_split(sched, adder, req, running_batch, st.bf_rids if bf_enabled() else None)
    if pool is not None and st.head_foot + running + foot <= pool:
        return "cofit", int(foot), int(running), pool, int(bf_hold), int(ctx)
    return "hold", int(foot), int(running), pool, int(bf_hold), int(ctx)


def would_hold(sched: Any, req: Any, running_batch: Any = None) -> Optional[dict]:
    """formhp-longctx-1109 (230v7w2: 259 of 341 chunk-room grows went back without a forward -- lent for short turns the guard then held,
    ``D-ADMIT-REFUSED gate=starve_hold head=a86570c4 head_need=353422 running=804879 pool=1048576``): READ-ONLY -- would the admission's ``verdict`` hold
    ``req`` right now? Asked by the chunk room BEFORE the adder (formhp_room_gate), so it counts nothing and changes no state. A head that left the queue or
    outlived ``MAX_S`` is released by the admission's own ``pass_begin`` later in the same iteration: then nothing is held here (the room errs toward the
    lend, the behaviour before). The adder adds the requests it admitted earlier in its pass to ``running`` -- a superset: whatever this holds, ``verdict``
    holds too. None = not held (or the guard is off / no head); else the numbers of the hold."""
    try:
        if not enabled():
            return None
        st = state_of(sched)
        if st.head is None:
            return None
        if _now() - st.t_engaged > _num(MAX_ENV):
            return None
        rids = {str(getattr(q, "rid", "")) for q in (getattr(sched, "waiting_queue", None) or ())}
        if st.head not in rids:
            return None
        rb = running_batch if running_batch is not None else getattr(sched, "running_batch", None)
        kind, foot, running, pool, bf_hold, ctx = _judge(sched, st, None, req, rb)
        if kind != "hold":
            return None
        if _stuck_pass(sched, st, rb, req, foot, running, pool):
            return None   # formhp-h1-1111: verdict lets it through (read-only here: only the one line per head is said)
        if bf_enabled():
            # the backfill lane would let it through: not held (READ-ONLY -- sample=False takes no runway sample, counts nothing, moves no
            # bf_n / bf_t / bf_rids / STATS; the last pass's rates and this pass's precomputed cost lines decide, O(1) -- review A5). Same order
            # as ``verdict``: tiny -> cofit -> backfill -> hold. No memo here (read-only).
            ok, _why, _t = _bf_check(st, sched, req, ctx, foot, pool, running, bf_hold, sample=False)
            if ok:
                return None
        return dict(head=st.head[:8], price=int(foot), running=int(running), head_need=int(st.head_foot), pool=-1 if pool is None else int(pool))
    except Exception:  # noqa: BLE001 -- unreadable: no verdict (the room as before)
        return None


def verdict(sched: Any, adder: Any, req: Any, running_batch: Any) -> Optional[Tuple[str, dict]]:
    """None = admit as before; ``(GATE, numbers)`` = hold ``req`` for this pass (the guard's head would wait longer if it ran)."""
    try:
        st = state_of(sched)
        if st.head is None:
            return None
        kind, foot, running, pool, bf_hold, ctx = _judge(sched, st, adder, req, running_batch)
        rid = str(getattr(req, "rid", ""))
        if kind == "head":
            return None
        if kind == "tiny":
            _count("tiny_pass")
            return None
        if kind == "cofit":
            _count("cofit_pass")
            return None
        # tiny -> cofit -> backfill -> hold (review admit-backfill-1109 B4): the lane comes after a failed co-fit. ``_judge`` walked the running
        # set once and gave the total and the part this phase's backfills hold (B2).
        if _stuck_pass(sched, st, running_batch, req, foot, running, pool):
            _count("stuck_head_pass")   # formhp-h1-1111: the head cannot start by itself and nothing serves -- no hold, no estimate needed
            return None
        bf_on = bf_enabled()
        if bf_on and _backfill_lane(st, sched, req, ctx, foot, pool, running, bf_hold):
            return None
        if bf_on:
            _bf_note_lend_then_hold(sched, rid)
        st.held += 1
        st.held_total += 1
        st.holds_by_rid[rid] = st.holds_by_rid.get(rid, 0) + 1
        _count("holds")
        return GATE, dict(head=st.head[:8], price=int(foot), running=int(running), head_need=int(st.head_foot),
                          pool=-1 if pool is None else int(pool),
                          head_waited_s=round(_now() - st.t_engaged, 1))
    except Exception:  # noqa: BLE001 -- the guard never stops the admission
        return None


_WHY = {
    "lifetime": "price>budget: the pool minus the running requests' rows (and the request's own locked prefix) is smaller than the "
                "request's whole footprint; it runs when what runs has ended",
    "lifetime_locked": "price>budget after the lock of its own prefix: same as lifetime, the pool is held by running requests",
    "loadback_no_room": "the host hit needs free rows and the eviction is still short of them (see lb=free/need)",
    "starve_hold": "held behind the starving head: it would not fit beside it",
}


def pass_end(sched: Any, waiting: Iterable[Any]) -> None:
    """After the pass: one ``ADMIT-STARVED`` line per request waiting longer than X s (throttled per rid, ``LOG_S``). Never raises."""
    try:
        if not enabled():
            return
        book = _book(sched)
        if not book:
            return
        now = _now()
        x = _num(X_ENV)
        st = state_of(sched)
        if st.head is not None and st.run0:   # formhp-h1-1111 review: a refusal of the head in a pass that ran with nothing serving is "current" for the next one
            ent_h = book.get(st.head) or {}
            if int(ent_h.get("k", 0) or 0) > st.k_begin:
                st.k_idle = int(ent_h["k"])
        logs = _num(LOG_ENV)
        from flliper.srt.mem_cache import lb_evict_budget as LBB
        from flliper.srt.managers import admission_budget as AB

        for q in waiting:
            rid = str(getattr(q, "rid", ""))
            ent = book.get(rid)
            if ent is None:
                continue
            waited = now - ent["t0"]
            if waited < x or now - st.logged.get(rid, -1e18) < logs:
                continue
            st.logged[rid] = now
            gate = (ent.get("last") or ("?", "-"))[0]
            nums = ent.get("nums") or {}
            lb = LBB.progress_of(q.rid)
            lb_s = "-" if lb is None else f"{lb[1]}/{lb[0]}@{lb[2]:.0f}s"
            _ctx, foot = AB.footprint_rows(q)
            _count("starved_lines")
            logger.info(
                "%s rid=%s waited_s=%.1f refusals=%d gate=%s gates={%s} why=\"%s\" price=%s budget=%s footprint=%d lb=%s "
                "head=%s guard=%s held=%d holds_this_rid=%d lb_waited_s=%.1f "
                "(X=%.0f s; the wait of a request the KV budget keeps out, with the gate that refused it last)",
                MARK_STARVED, rid[:8], waited, ent["k"], gate, ",".join(f"{g}:{n}" for g, n in sorted(ent["gates"].items())),
                _WHY.get(gate, "see the gate"), nums.get("price", "-"), nums.get("budget", "-") if not isinstance(
                    nums.get("budget"), float) else int(nums["budget"]), foot, lb_s,
                int(st.head == rid), (st.head[:8] if st.head else "-"), st.held, st.holds_by_rid.get(rid, 0), LBB.waited_s(q.rid), x)
    except Exception:  # noqa: BLE001
        return


def reset_for_tests() -> None:
    _STUCK_SAID.clear()
    _STUCK_N.clear()
    _OPEN.clear()
    for k in list(STATS):
        STATS[k] = 0
