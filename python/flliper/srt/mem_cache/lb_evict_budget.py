"""P0E LB-EVICT-BUDGET (Paket 0e, 03.11.): the load-back's room eviction gets a closed scheduler-thread budget per pass.

THE METAL (boot 230bc, D log ..._959850371a_1103_194759, TP0). ``add_one_req`` -> ``init_load_back`` -> ``load_back`` made the room for a
host hit ON THE SCHEDULER THREAD, twice per refused request and pass:

  1. ``pp_slot_fidelity.local_pp_room`` evicts the shortfall (``min(kv_tokens - avail, evictable)``);
  2. when that ends short (``SF LOADBACK-ROOM PP-RESIDUAL``), the xsn285 drain evicts ``num_tokens = evictable_size()`` -- a request
     that can never be paid (``PDFLIP-LOADBACK-EVICT ... requested=249600 evicted=6720``), so every fallback pass of the peel runs
     (UD-LAST pass 2, the evict-nowait pass 3 with its blocking joins) and ``evict()`` ends in the blocking drain of EVERY in-flight
     write (``#1465 WRITE-BACK DRAIN own=all``, 118-125 ms each: 50 waited drains, 3.4 s).

  Pass 230: sched_ms=3104, other_ms=2295, three requests refused ``gate=loadback_no_room`` after their evictions, three
  admitted; stack ``load_back:11760 -> evict -> drive_eviction -> _peel -> _peel_heap -> ... -> free -> torch.unique`` at 2076 ms.
  The refused pass pays the whole drain and loads nothing -- the next pass decides from the next floor anyway.

THE RULE. On the Form B solo host (``formhp_detach.host_is_detached``: a world of one -- a time-based stop is rank-local, so never in a
group) and on the local-PP floor without an agreed room (``pp_slot_fidelity``: the tree is this rank's own), the load-back room
eviction of ONE pass (one ``PrefillAdder`` = one ``get_new_batch_prefill``) may spend ``FLLIPER_P0E_LB_EVICT_BUDGET_MS`` (default 20,
``0`` = off, the old path byte for byte):

  * the peel walks leaves in its unchanged LRU order and stops at the deadline (the first leaf of a walk always runs: progress);
  * a walk that would block on a drain of all in-flight writes (xsn184 in ``_evict_device_leaf``) stops there instead -- the writes land
    through the scheduler's ordinary ack poll and the next pass continues;
  * the fallback passes of the peel (UD-LAST pass 2, evict-nowait pass 3, the EF census retry) do not run after a stop;
  * ``evict()`` ends in the non-blocking ack poll instead of the blocking drain of every write;
  * the xsn285 full drain does not run on top of the shortfall eviction (the shortfall is what the load needs; the rest of the device
    tree stays a cache hit for the other conversations);
  * once the pass's budget is spent, a further load-back that needs room is refused WITHOUT a walk (``deferred``) -- it waits like a
    floor refusal (``_h105e_floor_refused``) and the next pass evicts on.

What never changes: the order of the evictions (LRU, the same heap), which leaf may be evicted, the A2 / #1424 chain proof, the
host-copy write path, the lock order (no lock is taken here). Fewer leaves per pass is the only difference -- the safe direction of
every caller (the peel already ends short whenever the arena refuses a backup).

FEATURE-EFFECT ``p0e_lb_budget``: metric = scheduler-thread ms of one admission's load-back (``init_load_back`` wall, one sample per
attempt under the budget), target 20; physics = the window's p50 of ONE leaf eviction (the indivisible unit a walk cannot cut);
HARM when a load-back refused under the budget has waited longer than ``FLLIPER_P0E_LB_DEFER_HARM_S`` (default 30 s) since its FIRST
refusal (``t_first``, never reset), or an emergency walk took longer than 500 ms.

EMERGENCY EXIT (v3, review p0e-v2-p0f-review-1103): the PROCESS takes at most one unbudgeted walk per ``FLLIPER_P0E_LB_ESCAPE_S``
(3 s) and at most one per pass, for the request still being refused that has waited longest since its first refusal or its last
emergency walk (entries refused again within two windows only, so an aborted request cannot hold the exit; rotation, so a hopeless
one cannot either). That walk is the shortfall walk without the budget (xsn184 drain,
fallback passes) -- NEVER the xsn285 full drain, which was the seconds item. Its time is booked into the pass's budget.

AGE SCALING (formhp-admission-giants-1107, boot 230v7d): a load-back of ~530k rows under a flat 20 ms freed ~640 rows per pass
(``SF LOADBACK-ROOM PP-RESIDUAL ... evicted=640``, ~30 ms per 1k rows) -- 830 passes for one giant, and every small request that
fit the budget ran before it (a7a852a0 / 1df59d86 waited 145-657 s, ``p0e_lb_budget verdict=HARM ... starved``). A request refused
under the budget for ``FLLIPER_P0E_LB_SCALE_AFTER_S`` (5 s) gets a DOUBLING budget (one doubling per further 5 s of its wait, since its
FIRST refusal), capped at ``FLLIPER_P0E_LB_CAP_BUSY_MS`` (250 ms) while decode runs and at ``FLLIPER_P0E_LB_CAP_IDLE_MS`` (1500 ms)
while the running batch is empty (nothing to stall; ``tree._p0e_decode_idle``, set by ``admission_starvation.pass_begin``). The walk
is still the unchanged LRU peel, the deadline is still checked per leaf; only the per-pass deadline of a starving request moves.
The eviction stays on the scheduler thread on purpose: ``evict()`` mutates the radix tree, the allocator and the host backup state, all
single-owner (no lock protects them against a second thread); a side-thread walk would be a new concurrency design, not a budget. What
the side thread would buy -- the round path never pays -- the cap does within a bound (<= 250 ms per pass while decode runs, one
doubling ladder, and the freed rows are the request's because the admission guard (``admission_starvation``) keeps the non-tiny
overtakers from taking them).

WIRKHYPOTHESE (scheduler-thread time per pass from load-back room eviction): <= 20 ms + <= 1 drain (~120 ms, the walk's first leaf
may take the xsn184 drain) per pass, plus at most one emergency walk per 3 s for the whole process. bs6 worst case (6 starving
requests, 60 ms rounds): per pass <= 20 ms + one leaf (incl. its drain) + at most one emergency walk; over any 3 s at most ONE emergency
walk (before v3: up to 6 x 0.7-2 s per 3 s).
"""
from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

ENV = "FLLIPER_P0E_LB_EVICT_BUDGET_MS"
DEFAULT_MS = 20.0
HARM_ENV = "FLLIPER_P0E_LB_DEFER_HARM_S"
DEFAULT_HARM_S = 30.0
#: v2 (review 0e (i)): a request refused under the budget for this long gets ONE unbudgeted walk (the old path: xsn184 drain,
#: fallback passes, xsn285 full drain) -- then its clock restarts. 3 s = ~1-2 prefill passes of 230bc (PREFILLCLOCK wall 1.7-2.5
#: s) or ~50 decode rounds: a big load-back waits at most that long for its guaranteed progress, and the old path's price
#: (0.7-2 s, 230bc pass 230) is paid at most once per 3 s per request instead of every pass.
ESCAPE_ENV = "FLLIPER_P0E_LB_ESCAPE_S"
DEFAULT_ESCAPE_S = 3.0
#: v3: an emergency walk longer than this is HARM (the old path's seconds came back)
ESCAPE_HARM_MS = 500.0
#: v3: the process-wide clock of the emergency exit (one per ESCAPE_S, oldest first)
_ESC: Dict[str, float] = {"last": float("-inf")}
#: an open entry not refused again for this long belongs to an aborted / finished-elsewhere request: dropped (counted)
STALE_S = 120.0
#: formhp-admission-giants-1107: the age scaling of the per-pass budget of a request that keeps being refused
SCALE_ENV = "FLLIPER_P0E_LB_SCALE"
SCALE_AFTER_ENV = "FLLIPER_P0E_LB_SCALE_AFTER_S"
DEFAULT_SCALE_AFTER_S = 5.0
CAP_BUSY_ENV = "FLLIPER_P0E_LB_CAP_BUSY_MS"
DEFAULT_CAP_BUSY_MS = 250.0
CAP_IDLE_ENV = "FLLIPER_P0E_LB_CAP_IDLE_MS"
DEFAULT_CAP_IDLE_MS = 1500.0
#: rid -> (rows the load-back needs, free rows at its last refusal, time) -- the background progress of a waiting giant
_PROG: Dict[Any, tuple] = {}
MARK = "P0E LB-EVICT-BUDGET"
FE_NAME = "p0e_lb_budget"
_OFF = ("0", "off", "false", "no")

#: the sentinel ``walk_begin`` returns when the pass's budget is spent: no walk, the load-back refuses this pass
DEFER = "DEFER"

N: Dict[str, float] = {"walks": 0, "deferred": 0, "stopped_deadline": 0, "stopped_drain": 0, "drain_skipped": 0,
                       "tail_polls": 0, "leaves": 0, "skipped_fallback": 0, "escapes": 0, "refused": 0, "pruned": 0,
                       "first_leaf_drains": 0}
_SAID: Dict[str, bool] = {"on": False, "off": False}
#: formhp-kvfree-1110: the KEEPER's own counters (FORMHP-KVFREE reads them) -- keeper walks never touch ``N`` / the p0e_lb_budget feature-effect
K: Dict[str, float] = {"walks": 0, "leaves": 0, "stopped_deadline": 0, "stopped_drain": 0, "first_leaf_drain_stops": 0, "drain_stops": 0,
                       "tail_polls": 0, "skipped_fallback": 0, "ms_sum": 0.0, "ms_max": 0.0, "room_holds": 0, "room_hold_pages": 0,
                       "room_checks": 0, "room_shortcuts": 0, "room_ms_sum": 0.0, "room_ms_max": 0.0}
#: rid -> [escape clock (restarted at an escape), refusals since, last refusal, t_first (first refusal, NEVER reset)]
_DEFER_T0: Dict[Any, list] = {}
_DEFER_T0_MAX = 4096


def budget_ms(env=None) -> float:
    e = os.environ if env is None else env
    raw = str(e.get(ENV, "") or "").strip().lower()
    if raw in _OFF:
        return 0.0
    if not raw:
        return DEFAULT_MS
    try:
        v = float(raw)
    except ValueError:
        return DEFAULT_MS
    return max(0.0, v)


def _num(name: str, default: float, env=None) -> float:
    e = os.environ if env is None else env
    try:
        return max(0.0, float(str(e.get(name, "") or "").strip() or default))
    except ValueError:
        return default


def escape_s(env=None) -> float:
    return _num(ESCAPE_ENV, DEFAULT_ESCAPE_S, env)


def harm_s(env=None) -> float:
    e = os.environ if env is None else env
    try:
        return max(0.0, float(str(e.get(HARM_ENV, "") or "").strip() or DEFAULT_HARM_S))
    except ValueError:
        return DEFAULT_HARM_S


def scale_on(env=None) -> bool:
    e = os.environ if env is None else env
    return str(e.get(SCALE_ENV, "1") or "1").strip().lower() not in _OFF


#: formhp-h2-1111: the idle start of the ladder (the rule 24.10. soft-at-runtime line: nothing runs, nothing to stall)
IDLE_START_ENV = "FLLIPER_FORMHP_LB_IDLE_START"


def idle_start_on(env=None) -> bool:
    """``FLLIPER_FORMHP_LB_IDLE_START`` (default AN): while the running batch is empty (``tree._p0e_decode_idle``, the same reading the
    idle cap uses), the per-pass budget of a refused load-back starts AT ``FLLIPER_P0E_LB_CAP_IDLE_MS`` right away -- the seven doubling
    steps of a boot (20 -> 1500 ms, ~35 s) only exist to protect a running decode; with nothing running they just keep the head out.
    Running (decode live): the ladder with the busy cap, unchanged. 0 = the old ladder for both."""
    e = os.environ if env is None else env
    return str(e.get(IDLE_START_ENV, "1") or "1").strip().lower() not in _OFF


def scaled_budget_ms(tree, rid, env=None) -> float:
    """The per-pass budget for ``rid``: the flat budget until it has waited ``SCALE_AFTER_S`` since its FIRST refusal, then doubling
    per further ``SCALE_AFTER_S`` up to the busy cap (decode running) or the idle cap (running batch empty). Never below the flat
    budget; the flat budget alone when the scaling is off or the request is not in the refusal book."""
    base = budget_ms(env)
    if base <= 0.0 or rid is None or not scale_on(env):
        return base
    e = _DEFER_T0.get(rid)
    if e is None:
        return base
    after = _num(SCALE_AFTER_ENV, DEFAULT_SCALE_AFTER_S, env) or DEFAULT_SCALE_AFTER_S
    age = time.perf_counter() - e[3]
    idle = bool(getattr(tree, "_p0e_decode_idle", False))
    cap = _num(CAP_IDLE_ENV if idle else CAP_BUSY_ENV, DEFAULT_CAP_IDLE_MS if idle else DEFAULT_CAP_BUSY_MS, env)
    if idle and idle_start_on(env):
        # formhp-h2-1111: nothing runs -> the idle cap is the FIRST pass's budget (the ladder protected the decode; there is none)
        return max(base, cap)
    if age < after:
        return base
    k = int((age - after) / after) + 1
    return max(base, min(cap, base * (2.0 ** min(k, 16))))


def rows_budget_expected(rid=None, idle=False, env=None) -> int:
    """The rows the NEXT pass of ``rid`` is expected to free: the pass budget it will get (idle start: ``CAP_IDLE_MS`` right away; busy:
    the age ladder) over the measured ms per 1k rows of the walks -- 30 ms/1k floor when nothing is measured yet (the boot's own ratio:
    ~640 rows per 20 ms pass). The room gate (:mod:`formhp_room_gate`) folds this into its ``free + budget >= need`` lift so a head with an
    unpaid load-back is not skipped in front of the adder on the measured rise alone."""
    b = budget_ms(env)
    if b <= 0.0:
        return 0
    if idle and idle_start_on(env):
        b = max(b, _num(CAP_IDLE_ENV, DEFAULT_CAP_IDLE_MS, env))
    elif rid is not None:
        e = _DEFER_T0.get(rid)
        if e is not None and scale_on(env):
            after = _num(SCALE_AFTER_ENV, DEFAULT_SCALE_AFTER_S, env) or DEFAULT_SCALE_AFTER_S
            age = time.perf_counter() - e[3]
            if age >= after:
                cap = _num(CAP_BUSY_ENV, DEFAULT_CAP_BUSY_MS, env)
                k = int((age - after) / after) + 1
                b = max(b, min(cap, b * (2.0 ** min(k, 16))))
    rows = float(N.get("rows", 0.0))
    ms = float(N.get("rows_ms", 0.0))
    per_k = (ms * 1000.0 / rows) if rows > 0 and ms > 0 else 30.0   # ms per 1k rows; the measured mean, the boot floor otherwise
    if per_k <= 0.0:
        per_k = 30.0
    return int(b / per_k * 1000.0)                                  # rows the budget frees at that wall


def progress_of(rid) -> Optional[tuple]:
    """``(rows needed, free rows at the last refusal, seconds since that refusal)`` of a refused load-back, else None."""
    p = _PROG.get(rid)
    if p is None:
        return None
    return p[0], p[1], time.perf_counter() - p[2]


def waited_s(rid) -> float:
    """Seconds since the FIRST refusal of ``rid``'s load-back under the budget (0 = not in the book)."""
    e = _DEFER_T0.get(rid)
    return 0.0 if e is None else time.perf_counter() - e[3]


def _solo_state() -> Optional[bool]:
    """The Form B solo host: True / False, None = unknown (formhp_detach not readable; review B-6: the line says unknown)."""
    try:
        from flliper.srt import formhp_detach as _fd

        return bool(_fd.host_is_detached())
    except Exception:  # noqa: BLE001
        return None


def _solo() -> bool:
    return bool(_solo_state())   # unknown form: no budget (the old path)


def eligible(tree) -> bool:
    """The budget applies: switch on, the Form B solo host, the local-PP floor (this rank's own tree), no agreed room (an agreed
    room raises ``AgreedRoomShort`` on a short eviction -- a stop by time must never turn into a named group stop)."""
    if budget_ms() <= 0.0 or not _solo():
        return False
    try:
        from flliper.srt.pdflip import pp_slot_fidelity as _sf

        if not (_sf.enabled() and getattr(tree, _sf.FLOOR_LOCAL_PP_ATTR, False)):
            return False
        return _sf.agreed_room(tree) is None
    except Exception:  # noqa: BLE001 -- the old path
        return False


class _Pass:
    """The budget record of ONE pass (lives on the ``PrefillAdder``: a new adder = a new pass)."""

    __slots__ = ("budget_ms", "spent_ms", "walks", "deferred", "escaped")

    def __init__(self, budget: float) -> None:
        self.budget_ms = float(budget)
        self.spent_ms = 0.0
        self.walks = 0
        self.deferred = 0
        self.escaped = False


class _Walk:
    __slots__ = ("t0", "deadline", "leaves", "stopped", "t_last", "rec", "fb_counted", "avail0", "keeper", "rid", "room_held")

    def __init__(self, rec: _Pass, now: float, avail0: Optional[int] = None, rid: Any = None) -> None:
        self.rec = rec
        self.avail0 = avail0
        self.rid = rid
        self.keeper = False     # formhp-kvfree-1110: a walk of the free-room KEEPER (own counters, stops at a drain even at the first leaf)
        self.t0 = now
        self.deadline = now + max(0.0, rec.budget_ms - rec.spent_ms) / 1000.0
        self.leaves = 0
        self.stopped: Optional[str] = None
        self.t_last = now
        self.fb_counted = False
        self.room_held = False  # formhp-kvfree-1112: the keeper held a leaf whose backup would have to MAKE room (no fallback pass takes it)


def _fe():
    try:
        from flliper.srt import feature_effect as fe

        if FE_NAME not in fe._FEATURES:
            fe.register(FE_NAME, "loadback_sched_ms_per_admission", budget_ms() or DEFAULT_MS, None,
                        cost="<=budget+<=1_drain(~120ms)_per_pass+<=1_emergency_walk_per_escape_s;_one_dict_read+perf_counter_per_leaf", lower_is_better=True,
                        physics_src="p50_of_one_leaf_eviction_in_the_window(the_unit_a_walk_cannot_cut)",
                        verdict_fn=_verdict, physics_fn=_physics)
        return fe
    except Exception:  # noqa: BLE001 -- an instrument never breaks the load-back
        return None


def _physics(f, win_s: float):
    from flliper.srt import feature_effect as fe

    leaf = f.samples.get("leaf_ms", [])
    if not leaf:
        return None, "no_leaf_evicted_in_the_window"
    return fe.pct(leaf, 0.5), "p50_one_leaf_ms_measured"


def _verdict(f, win_s: float):
    from flliper.srt import feature_effect as fe

    c = f.counters
    m = f.samples.get("metric", [])
    p90 = fe.pct(m, 0.9) if m else 0.0
    wait = f.samples.get("defer_wait_s", [])
    # v2 (review 0e (iii)): the age of every entry still OPEN at the window's end counts too -- a request starved for good never
    # reaches the success sample above
    now = time.perf_counter()
    open_ages = [now - e[3] for e in list(_DEFER_T0.values())]   # v3: since the FIRST refusal (an escape does not reset it)
    oage = max(open_ages) if open_ages else 0.0
    wmax = max(max(wait) if wait else 0.0, oage)
    extra = (f"walks={int(c.get('walks', 0))} deferred={int(c.get('deferred', 0))} leaves={int(c.get('leaves', 0))} "
             f"stopped_deadline={int(c.get('stopped_deadline', 0))} stopped_drain={int(c.get('stopped_drain', 0))} "
             f"skipped_fallback={int(c.get('skipped_fallback', 0))} drain_skipped={int(c.get('drain_skipped', 0))} "
             f"tail_polls={int(c.get('tail_polls', 0))} walk_ms_p90={fe.fmt(fe.pct(f.samples.get('walk_ms', []), 0.9))} "
             f"leaf_ms_p50={fe.fmt(fe.pct(f.samples.get('leaf_ms', []), 0.5))} "
             f"leaf_ms_max={fe.fmt(max(f.samples.get('leaf_ms', []) or [0.0]))} defer_wait_s_max={fe.fmt(wmax)} "
             f"open={len(open_ages)} open_age_s_max={fe.fmt(oage)} refused={int(c.get('refused', 0))} "
             f"escapes={int(c.get('escapes', 0))} escape_ms_p90={fe.fmt(fe.pct(f.samples.get('escape_ms', []), 0.9))} "
             f"first_leaf_drains={int(c.get('first_leaf_drains', 0))} pruned={int(c.get('pruned', 0))} "
             f"escape_ms_max={fe.fmt(max(f.samples.get('escape_ms', []) or [0.0]))} "
             f"budget_ms={fe.fmt(budget_ms())} escape_s={fe.fmt(escape_s())} scaled={int(c.get('scaled', 0))} "
             f"rows={int(c.get('rows', 0))} rows_per_s={fe.fmt(1000.0 * c.get('rows', 0) / max(1e-9, c.get('rows_ms', 0)) if c.get('rows_ms', 0) else 0.0)} "
             f"ms_per_krow_p50={fe.fmt(fe.pct(f.samples.get('ms_per_krow', []), 0.5))} "
             f"ms_per_krow_p90={fe.fmt(fe.pct(f.samples.get('ms_per_krow', []), 0.9))} "
             f"progress={_progress_str()}")
    if wmax > harm_s():
        return "HARM", f"a_load-back_refused_under_the_budget_waited_{wmax:.1f}_s_>_{harm_s():.0f}_s_(starved)", extra
    esc = f.samples.get("escape_ms", [])
    if esc and max(esc) > ESCAPE_HARM_MS:
        return "HARM", f"an_emergency_walk_took_{max(esc):.0f}_ms_>_{ESCAPE_HARM_MS:.0f}_ms", extra
    if not m:
        # formhp-fewirkung-1108b (6, review B-1/B-3): a window without any activity grades nothing (FINDING labels, not the
        # graded NO_EFFECT): inactive when the boot form rules the budget out (switch off / not the Form B solo host), idle
        # (window scope) when the budget could act. Only the plain no-sample case with activity keeps the old wording.
        if not any(c.get(k, 0.0) for k in ("walks", "refused", "escapes", "deferred")):
            if budget_ms() <= 0.0:
                return "inactive", f"inactive: {ENV}=0 (no load-back budget: the old path)", extra
            solo = _solo_state()
            if solo is False:
                return "inactive", "inactive: not the Form B solo host (formhp_detach.host_is_detached() is False)", extra
            if solo is None:
                return "idle", "idle: no budgeted load-back in this window (boot form unknown: formhp_detach not readable)", extra
            return "idle", "idle: no budgeted load-back was needed in this window", extra
        return "NO_EFFECT", "no_budgeted_load-back_in_the_window", extra
    if p90 <= f.hyp.target:
        return "OK", f"p90_{fe.fmt(p90)}_<=_target_{fe.fmt(f.hyp.target)}", extra
    phys, _src = _physics(f, win_s)
    if phys is not None and p90 <= phys * 1.25 + f.hyp.target:
        return "AT_PHYSICS", f"p90_{fe.fmt(p90)}_=_one_leaf_({fe.fmt(phys)})_+_budget:_the_leaf_itself_is_the_cost", extra
    return "IMPL_GAP", f"p90_{fe.fmt(p90)}_>_target_{fe.fmt(f.hyp.target)}", extra


def _progress_str() -> str:
    """Background progress of every refused load-back still open: rid:free/need (rows) -- the line a starving giant is read by."""
    now = time.perf_counter()
    parts = [f"{str(r)[:8]}:{p[1]}/{p[0]}@{now - p[2]:.0f}s" for r, p in list(_PROG.items())[:6]]
    return ",".join(parts) if parts else "-"


#: formhp-fewirkung-1108b (6): the once-flag of the boot marker. The Soll/Ist line of this feature must appear at least once
#: per boot -- also when the budget path never ran -- and say why (switch off / another boot form); silence must not mean two
#: things. The counters themselves are booked by :func:`_count` / :func:`_observe` per intervention (that stays); the collector
#: only books the boot marker ONCE per process (review B-2: not per collector run -- an idle boot does not write a line every
#: 60 s, and no p90=0 line per window dilutes the boot median of feature_effect_eval). No new thread, no timer.
_BOOT_SAID = [False]


def _collect() -> None:
    """FEATURE-EFFECT collector (side thread every ``collect_s`` / inline close): the boot marker, once; afterwards a no-op."""
    if _BOOT_SAID[0]:
        return
    try:
        fe = _fe()
        if fe is None or not fe.on():
            return
        _BOOT_SAID[0] = True
        fe.count(FE_NAME, "boot_status")         # the boot's first window closes a line even without load-backs
    except Exception:  # noqa: BLE001 -- an instrument never breaks the close
        pass


def _arm() -> None:
    """Attach :func:`_collect` to the existing FEATURE-EFFECT close: at module import (once) and by :func:`reset_for_tests`
    (a fresh process)."""
    try:
        from flliper.srt import feature_effect as fe

        if fe.on():
            fe.add_collector(_collect)
    except Exception:  # noqa: BLE001 -- an instrument never breaks the import
        pass


def _count(key: str, n: float = 1.0) -> None:
    N[key] = N.get(key, 0) + n
    fe = _fe()
    if fe is not None:
        try:
            fe.count(FE_NAME, key, n)
        except Exception:  # noqa: BLE001
            pass


def _observe(value: float, key: str = "metric") -> None:
    fe = _fe()
    if fe is not None:
        try:
            fe.observe(FE_NAME, float(value), key=key)
        except Exception:  # noqa: BLE001
            pass


def _say_on(tree) -> None:
    if _SAID["on"]:
        return
    _SAID["on"] = True
    logger.info(
        "%s ON fn=load_back(local_pp_room + xsn285 drain) inputs: budget_ms=%.1f solo=%d local_pp_floor=1 agreed_room=None "
        "harm_s=%.0f escape_s=%.1f (hypothesis: <= budget + <= 1 drain (~120 ms) per pass, plus <= 1 emergency walk per escape_s "
        "for the whole process; the peel stops at the deadline in its LRU order and never blocks on an all-writes drain after its "
        "first leaf, the full drain never runs on top of the shortfall; a spent pass defers the next load-back; the oldest request "
        "refused for escape_s gets ONE unbudgeted shortfall walk without the full drain, booked into the pass)",
        MARK, budget_ms(), int(_solo()), harm_s(), escape_s())


class pass_scope:
    """``with pass_scope(tree, adder, req):`` around ``init_load_back`` in ``PrefillAdder.add_one_req``: the pass's budget is visible
    to ``load_back`` while this admission runs; one metric sample per admission attempt that ran under the budget."""

    __slots__ = ("tree", "adder", "req", "t0", "prev", "rec")

    def __init__(self, tree, adder, req=None) -> None:
        self.tree = tree
        self.adder = adder
        self.req = req
        self.t0 = 0.0
        self.prev = None
        self.rec = None

    def __enter__(self):
        try:
            b = budget_ms()
            if b <= 0.0:
                if not _SAID["off"]:
                    _SAID["off"] = True
                    logger.info("%s OFF (%s=0): the load-back room eviction runs unbudgeted (the old path)", MARK, ENV)
                return self
            d = getattr(self.adder, "__dict__", None)
            rec = d.get("_p0e_lb_pass") if d is not None else None
            if rec is None:
                rec = _Pass(b)
                if d is not None:
                    d["_p0e_lb_pass"] = rec
            self.rec = rec
            self.prev = getattr(self.tree, "_p0e_lb_pass", None)
            self.tree._p0e_lb_pass = rec
            self.t0 = time.perf_counter()
        except Exception:  # noqa: BLE001 -- no budget: the old path
            self.rec = None
        return self

    def __exit__(self, *exc) -> bool:
        if self.rec is None:
            return False
        try:
            self.tree._p0e_lb_pass = self.prev
            ran = bool(getattr(self.tree, "_p0e_lb_ran", False))
            self.tree._p0e_lb_ran = False
            if ran:
                _observe((time.perf_counter() - self.t0) * 1000.0)
            rid = getattr(self.req, "rid", None)
            if rid is not None and rid in _DEFER_T0 and exc[0] is None \
                    and getattr(self.req, "_h105e_floor_refused", False) is False:
                _observe(time.perf_counter() - _DEFER_T0.pop(rid)[3], key="defer_wait_s")   # v3: since the FIRST refusal
                _PROG.pop(rid, None)
        except Exception:  # noqa: BLE001
            pass
        return False


def walk_begin(tree, rid=None):
    """None = no budget here (the old path); ``DEFER`` = the pass's budget is spent: no walk, refuse this pass; else the walk
    (``walk_end`` must follow)."""
    rec = getattr(tree, "_p0e_lb_pass", None)
    if rec is None or not eligible(tree):
        return None
    _say_on(tree)
    tree._p0e_lb_ran = True
    # formhp-admission-giants-1107: a request that keeps being refused raises THIS pass's budget (never lowers it)
    _sb = scaled_budget_ms(tree, rid)
    if _sb > rec.budget_ms:
        if rec.budget_ms < _sb:
            _count("scaled")
        rec.budget_ms = _sb
    _a0 = _avail(tree)
    e = _DEFER_T0.get(rid) if rid is not None else None
    if e is not None and _escape_due(rec, rid, e):
        # v3 (review p0e-v2-p0f): the emergency exit -- ONE unbudgeted shortfall walk (xsn184 drain + fallback passes, NEVER the
        # xsn285 full drain) for the oldest refused request, at most one per escape_s for the process and one per pass; booked
        now = time.perf_counter()
        e[0], e[1] = now, 0
        _ESC["last"] = now
        rec.escaped = True
        rec.walks += 1   # the pass made its progress: later load-backs of this pass defer once the budget is spent
        _count("escapes")
        return _Escape(rec, now, _a0, rid)
    if rec.walks > 0 and rec.spent_ms >= rec.budget_ms:
        rec.deferred += 1
        _count("deferred")
        return DEFER
    w = _Walk(rec, time.perf_counter(), _a0, rid)
    tree._p0e_walk = w
    rec.walks += 1
    _count("walks")
    return w


def keeper_walk_begin(tree, budget_ms_value: float):
    """formhp-kvfree-1110 FORMHP-KVFREE: a budgeted walk for the free-room KEEPER (no PrefillAdder, no request): the same peel, the same stops (deadline,
    drain -> stop, no fallback passes, non-blocking ack poll at the end) with ITS OWN deadline -- ``walk_begin`` raises a pass to the flat
    ``FLLIPER_P0E_LB_EVICT_BUDGET_MS`` and knows the refusal book, neither of which a keeper has. None = not the budgeted form (not the Form B solo host / no
    local floor / the P0E switch off): the keeper evicts NOTHING then. The caller sets ``tree._p0e_lb_pass`` (any record) around the ``evict`` call and
    ends with :func:`walk_end`."""
    if float(budget_ms_value) <= 0.0 or not eligible(tree):
        return None
    rec = getattr(tree, "_p0e_lb_pass", None)
    if rec is None:
        return None
    rec.budget_ms = float(budget_ms_value)
    w = _Walk(rec, time.perf_counter(), _avail(tree))
    w.keeper = True
    tree._p0e_walk = w
    rec.walks += 1
    K["walks"] += 1
    return w


class _Escape:
    """v3: the emergency walk's record -- not a _Walk (no deadline, no stop: tree._p0e_walk stays None), but not None either (the
    caller skips the xsn285 full drain and books the time)."""

    __slots__ = ("rec", "t0", "avail0", "rid")

    def __init__(self, rec: _Pass, now: float, avail0: Optional[int] = None, rid: Any = None) -> None:
        self.rec = rec
        self.t0 = now
        self.avail0 = avail0
        self.rid = rid


def _escape_due(rec: _Pass, rid, e) -> bool:
    """Oldest first (longest wait since the first refusal or the last emergency walk), one per escape_s for the whole process, one per
    pass, and only after this request's own escape clock ran."""
    now = time.perf_counter()
    esc = escape_s()
    if rec.escaped or now - _ESC["last"] < esc or now - e[0] < esc:
        return False
    # the requests still waiting (refused again within two windows, or this one): the one waiting longest since its first refusal
    # or its last emergency walk (e[0]) goes first -- oldest first, and a hopeless one cannot hold the exit for the others
    live = [(v[0], r) for r, v in _DEFER_T0.items() if r == rid or now - v[2] <= 2.0 * esc]
    return min(live, key=lambda x: x[0])[1] == rid


def walk_end(tree, w) -> None:
    if w is None or w is DEFER:
        return
    if isinstance(w, _Escape):
        ms = (time.perf_counter() - w.t0) * 1000.0
        w.rec.spent_ms += ms   # v3: the emergency walk is booked into the pass
        _observe(ms, key="escape_ms")
        _book_rows(tree, w, ms)
        return
    if getattr(w, "keeper", False):
        try:
            ms = (time.perf_counter() - w.t0) * 1000.0
            w.rec.spent_ms += ms
            K["ms_sum"] += ms
            K["ms_max"] = max(K["ms_max"], ms)
            if w.stopped is not None:
                K["stopped_" + w.stopped] = K.get("stopped_" + w.stopped, 0) + 1
        finally:
            if getattr(tree, "_p0e_walk", None) is w:
                tree._p0e_walk = None
        return
    try:
        now = time.perf_counter()
        ms = (now - w.t0) * 1000.0
        w.rec.spent_ms += ms
        _observe(ms, key="walk_ms")
        _book_rows(tree, w, ms)
        if w.stopped is not None:
            _count("stopped_" + w.stopped)
    finally:
        if getattr(tree, "_p0e_walk", None) is w:
            tree._p0e_walk = None


def _avail(tree) -> Optional[int]:
    try:
        return int(tree.token_to_kv_pool_allocator.available_size())
    except Exception:  # noqa: BLE001 -- no reading: no rows booked
        return None


#: formhp-h2-1111: throttle of the load-back-evict measure line (at most one per 2 s or per head change)
_LB_LINE = {"t": float("-inf"), "rid": None}
LB_LINE_S = 2.0


def _lb_line(rid: Any, requested: int, evicted: int, ms: float) -> None:
    """``PDFLIP-LOADBACK-EVICT requested=N evicted=M backup_wall=K`` -- one line per pass, throttled (at most one per ``LB_LINE_S``
    seconds or on a head change), so the next boot can read whether the backup wall (arena_pinned, WRITE-BACK drain: the ms per 1k rows
    K of THIS walk) cuts the idle cap off. Never raises."""
    try:
        now = time.monotonic()
        if rid == _LB_LINE["rid"] and now - _LB_LINE["t"] < LB_LINE_S:
            return
        _LB_LINE["t"], _LB_LINE["rid"] = now, rid
        wall = ms / (evicted / 1000.0) if evicted > 0 else ms
        logger.info("PDFLIP-LOADBACK-EVICT requested=%d evicted=%d backup_wall=%.1f ms/1k rid=%s "
                    "(the head's own rows-per-pass climb; idle start %d, escape last %.1f s ago)",
                    int(requested), int(evicted), wall, str(rid)[:8], int(idle_start_on()),
                    now - _ESC["last"] if _ESC["last"] > float("-inf") else -1.0)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _book_rows(tree, w, ms: float) -> None:
    """Rows this walk freed (allocator free rows after - before), their cost per 1k rows and the running rows/s: the instrument of the
    load-back eviction (``rows``, ``rows_ms`` counters; ``ms_per_krow`` sample) + the throttled PDFLIP-LOADBACK-EVICT line."""
    a0 = getattr(w, "avail0", None)
    a1 = _avail(tree)
    if a0 is None or a1 is None:
        return
    rows = max(0, a1 - a0)
    _count("rows_ms", ms)
    if rows > 0:
        _count("rows", float(rows))
        _observe(ms / (rows / 1000.0), key="ms_per_krow")
    rid = getattr(w, "rid", None)
    if rid is not None:
        e = _PROG.get(rid)
        requested = int(e[0]) if e is not None else rows
        _lb_line(rid, requested, rows, ms)


def _walk_of(cache) -> Optional[_Walk]:
    w = getattr(cache, "_p0e_walk", None)
    return w if isinstance(w, _Walk) else None


def expired(cache) -> bool:
    """``_peel_heap``: stop BEFORE the next leaf? Never before the walk's first leaf (progress); after a stop always."""
    w = _walk_of(cache)
    if w is None:
        return False
    if w.stopped is not None:
        return True
    if w.leaves >= 1 and time.perf_counter() >= w.deadline:
        w.stopped = "deadline"
        return True
    return False


def note_leaf(cache) -> None:
    w = _walk_of(cache)
    if w is None:
        return
    now = time.perf_counter()
    w.leaves += 1
    if w.keeper:
        K["leaves"] += 1
        w.t_last = now
        return
    _count("leaves")
    _observe((now - w.t_last) * 1000.0, key="leaf_ms")
    w.t_last = now


def stopped(cache) -> bool:
    """The walk was stopped (deadline / drain / room): the peel's fallback passes do not run. A keeper walk that HELD a leaf for its room cost is stopped in this sense too:
    UD-LAST's pass 2 would take exactly that leaf again, in the old order, with the expensive claim."""
    w = _walk_of(cache)
    if w is None or (w.stopped is None and not w.room_held):
        return False
    if not w.fb_counted:   # v2 (review 0e): once per walk, not once per caller
        w.fb_counted = True
        if w.keeper:
            K["skipped_fallback"] += 1
        else:
            _count("skipped_fallback")
    return True


def stop_instead_of_drain(cache) -> bool:
    """``_evict_device_leaf`` (xsn184): instead of the blocking drain of every in-flight write, stop the walk -- the leaf stays as
    it is (nothing touched), the writes land through the scheduler's ordinary ack poll, the next pass continues."""
    w = _walk_of(cache)
    if w is None:
        return False
    if w.keeper:
        # formhp-kvfree-1110 (review kvfree-a HOCH): the KEEPER stops at a drain even at its first leaf -- its walk runs on the scheduler thread INSIDE a RUN, where the
        # blocking drain of every in-flight write (xsn184: ~120 ms to seconds) must never run; the leaf stays as it is, the pass (or a later keeper step, after the
        # write-through landed) evicts it. No progress this step is acceptable: the room is made on demand by the pass as before.
        K["first_leaf_drain_stops" if w.leaves == 0 else "drain_stops"] += 1
        w.stopped = "drain"
        return True
    if w.leaves == 0:
        # v2 (review 0e (ii)): the walk's FIRST leaf may take the old drain -- a walk always frees at least one leaf
        _count("first_leaf_drains")
        return False
    w.stopped = "drain"
    return True


_ROOM_HOLD_SAID = [0]


def room_hold_on() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_KVFREE_ROOM_HOLD.get())
    except Exception:  # noqa: BLE001 -- no env layer: on
        return str(os.environ.get("FLLIPER_FORMHP_KVFREE_ROOM_HOLD", "1") or "1").strip().lower() not in _OFF


def keeper_room_hold(cache, node) -> bool:
    """formhp-kvfree-1112 (hf6w FORMHP-KVFREE walk_ms_avg 28.9 / p99 147 / max 186 at a 5 ms budget; the budget is checked BETWEEN leaves, the first leaf always runs):
    the KEEPER's walk runs beside the decode on the scheduler thread, so a leaf whose backup would have to MAKE arena room (``claim_needs_room``: absent pages > free
    slots -- the W3 spill walk of 37 ms p50, 79% of them fruitless, plus the ARENA-DROP stages) is not the keeper's work: it is HELD (UD-LAST's pass-1 list: the walk goes on
    with the next, cheaper leaf; the walk's fallback passes do not take it) and the admission pass, which has the head waiting and the right to spend, makes that room as before.
    ``claim_needs_room`` reads the slot states of the node's pages only (no claim, no reap, no eviction, no disk I/O). True = the leaf stays untouched. Never raises.
    ``FLLIPER_FORMHP_KVFREE_ROOM_HOLD=0``: the old keeper (first leaf always runs)."""
    try:
        w = _walk_of(cache)
        if w is None or not w.keeper or not room_hold_on():
            return False
        pool = cache._pdflip_direct_pool()
        hashes = list(getattr(node, "hash_value", None) or ())
        top, root = node, getattr(cache, "root_node", None)
        for _ in range(256):   # write_backup claims the topmost un-backed ancestor's chain first (the parent rule): ask for the whole claim
            par = getattr(top, "parent", None)
            if par is None or par is root or getattr(par, "backuped", False) or getattr(par, "l3_present", False):
                break
            hashes = list(getattr(par, "hash_value", None) or ()) + hashes
            top = par
        if pool is None or not hashes:
            return False
        try:   # shortcut: absent pages <= len(hashes) <= free slots -> the claim cannot need room; no slot-state read at all (event-driven, no clock)
            from flliper.srt.mem_cache.pool_host.arena_pool import _arena_free_slots

            if len(hashes) <= _arena_free_slots(pool.arena):
                K["room_shortcuts"] += 1
                return False
        except Exception:  # noqa: BLE001 -- no arena stats readable: ask claim_needs_room
            pass
        _t0 = time.perf_counter()
        needs = pool.claim_needs_room(hashes)
        _ms = (time.perf_counter() - _t0) * 1000.0
        K["room_checks"] += 1
        K["room_ms_sum"] += _ms
        if _ms > K["room_ms_max"]:
            K["room_ms_max"] = _ms
        if not needs:
            return False
        K["room_holds"] += 1
        K["room_hold_pages"] += len(hashes)
        from flliper.srt.pdflip import ud_last as _udl

        if _udl.hold(cache, node):
            w.room_held = True
        else:
            w.stopped = "room"      # no first pass open to park it in: this walk ends here, cheaply
        k = _ROOM_HOLD_SAID[0] = _ROOM_HOLD_SAID[0] + 1
        if k <= 16 or (k & (k - 1)) == 0:
            logger.info("KEEPER-ROOM-HOLD n=%d node=%s pages=%d (the free-room keeper left a leaf whose backup would have to make arena room to the admission pass; "
                        "held=%s: the walk goes on with cheaper leaves; total pages held=%d)", k, getattr(node, "id", "?"), len(hashes), w.room_held, int(K["room_hold_pages"]))
        return True
    except Exception:  # noqa: BLE001 -- the old keeper
        return False


def keeper_note_held(cache) -> None:
    """A leaf was parked in UD-LAST's pass-1 list during a KEEPER walk for a cost / policy reason other than the room question (the L3-drop route's anchored giant): the keeper
    walk runs no pass 2 either -- pass 2 is where the save and the drop of such a leaf happen, and the keeper beside the decode does neither. Never raises."""
    try:
        w = _walk_of(cache)
        if w is not None and w.keeper:
            w.room_held = True
    except Exception:  # noqa: BLE001
        pass


def tail_poll(cache) -> bool:
    """``evict()``'s tail: inside a budgeted walk the non-blocking ack poll replaces the blocking drain of every write."""
    w = _walk_of(cache)
    if w is None:
        return False
    if w.keeper:
        K["tail_polls"] += 1
    else:
        _count("tail_polls")
    return True


def note_drain_skipped() -> None:
    _count("drain_skipped")


def note_refused(rid, need: Optional[int] = None, free: Optional[int] = None) -> None:
    """v2 (review 0e (iii)): EVERY refusal under the budget (deferred or a short walk) starts / advances the request's clock.
    ``need`` / ``free`` (rows the load-back needs / free rows after the walk) are the background progress of the waiting request."""
    _count("refused")
    if rid is None:
        return
    now = time.perf_counter()
    if need is not None and free is not None:
        if len(_PROG) >= _DEFER_T0_MAX and rid not in _PROG:
            _PROG.pop(next(iter(_PROG)))
        _PROG[rid] = (int(need), int(free), now)
    e = _DEFER_T0.get(rid)
    if e is None:
        _prune(now)
        if len(_DEFER_T0) >= _DEFER_T0_MAX:
            return
        _DEFER_T0[rid] = [now, 1, now, now]
    else:
        e[1] += 1
        e[2] = now


def _prune(now: float) -> None:
    """Entries of requests not refused again for STALE_S (aborted, finished on another path) leave the book (counted)."""
    stale = [r for r, e in _DEFER_T0.items() if now - e[2] > STALE_S]
    for r in stale:
        _DEFER_T0.pop(r, None)
        _PROG.pop(r, None)
    if stale:
        _count("pruned", float(len(stale)))


def reset_for_tests() -> None:
    for k in list(N):
        N[k] = 0
    for k in list(K):
        K[k] = 0.0
    _BOOT_SAID[0] = False
    _SAID["on"] = _SAID["off"] = False
    _DEFER_T0.clear()
    _PROG.clear()
    _ESC["last"] = float("-inf")
    _LB_LINE["t"], _LB_LINE["rid"] = float("-inf"), None
    _arm()                                       # a fresh process: armed like the import


# formhp-fewirkung-1108b (6): the module is imported by the cache component itself (unified_cache_components.full_component),
# i.e. before the first load-back -- attach the window collector once at import so the line exists even in boots where the
# budget path never runs. attach is a list-append on the existing feature-effect side thread; no thread, no timer here.
_arm()
