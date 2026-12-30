# SPDX-License-Identifier: Apache-2.0
"""formhp-roundside-B2-1105: the KV-elastic grow's layer plans and the room RAM copy's adoption leave the round path
(design rules §3c; stage 2 of part B).

Two side jobs on the ``formhp_round_side.SideWorker`` interface (the worker ``formhp_side_mem`` installs: part A's frame when merged,
else the local stand-in with the same interface):

* ``eplan`` -- the 48 layer plans of the predicted grow (roomchg H4, ``plan_ahead``; 230ci: plan 28 ms per grow, on the round path). The round
  boundary only takes the inputs (``HostKvElastic.plan_snapshot``: copies of the mirror rows, the holders, the heat, the swap job's homes, the
  fill's locked slots, the copy's busy rows -- at most every ``plan_ahead_min_s``); the side thread plans them (``plan_compute``, pure on the
  snapshot); the boundary installs the result (one store). The grow takes a layer's plan only when every input is equal (``_plan_cached``):
  the decision is bit-identical to planning in the grow.
* ``rpump`` -- the room RAM copy's adoption (roomchg H5): the store half of each finished expert (``_adopt_row``: scales, write window closed,
  filled mark, pin, door register; 230ci: up to 500 ms in one grow's ``pre``) runs on the side thread; the boundary only claims the rows
  (holder dict) -- ``RoomRamCopy.side_adopt`` / ``side_apply``. The side and the round path never adopt the same item (the job's lock, taken
  without waiting on the round side).

Switches (default on): ``FLLIPER_FORMHP_SIDE_EPLAN``, ``FLLIPER_FORMHP_SIDE_RPUMP``. 0 = the job on the round path as before. Lines:
``FORMHP-SIDE-ELASTIC ON`` once, FEATURE-EFFECT ``side_elastic`` (round-path ms saved = the plan / adoption time the side thread spent, the
boundary's own snapshot / claim ms).
"""
from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-SIDE-ELASTIC"
RPUMP_SLICE_MS = 5.0

STATS: Dict[str, float] = {"plans": 0, "plan_ms": 0.0, "snap_ms": 0.0, "installs": 0, "stale": 0, "adopted": 0, "adopt_ms": 0.0,
                           "claimed": 0, "claim_ms": 0.0, "plan_cpu_ms": 0.0, "adopt_cpu_ms": 0.0, "rpump_held": 0,
                           "scans": 0, "scan_cpu_ms": 0.0, "scan_snap_ms": 0.0, "scan_apply_ms": 0.0,
                           "eplan_ticks": 0, "rpump_ticks": 0, "rscan_ticks": 0}


def _events_on(mod: str) -> bool:
    """formhp-a2-polls-1108 (Auflage A2): the job ``mod`` is registered EVENT-only -- it wakes on its kick, never on a period
    (default on). ``FLLIPER_FORMHP_<MOD>_EVENTS=0`` = the old form with a period (asked 2 ms, floored to the worker's 20 ms
    minimum: ~2480 wakes/min while idle)."""
    return _switch(f"FLLIPER_FORMHP_{mod}_EVENTS")


def _kick(name: str, after_s: Optional[float] = None) -> None:
    """formhp-a2-polls-1108: the job's event: wake ONE job on the side worker (flag + ``Event.set``, O(1), no lock; kicks merge
    while the side thread runs). ``after_s``: a ONE-SHOT kick that far ahead for work deferred behind a window end -- never a
    period. Without part A's worker (the local stand-in of ``formhp_side_mem``, which polls on its own floor) this is a no-op."""
    w = _worker()
    kick = getattr(w, "kick", None) if w is not None else None
    if callable(kick):
        try:
            if after_s is None:
                kick(name)
            else:
                kick(name, after_s=after_s)
        except Exception:  # noqa: BLE001 -- the offer sits in the inbox; the next event takes it
            pass
#: formhp-roundside-B3-1105: the room pump's CPU budget on the side thread (thread time per wall second, %): the adoption's store half is
#: Python under the GIL (230cv: adopt_side_ms 1823 in 60 s) -- above the budget a tick waits for the next window (the backlog is adopted
#: later or by the grow's own adopt_done). FLLIPER_FORMHP_SIDE_RPUMP_BUDGET_PCT (default 1.5).
RPUMP_BUDGET_WIN_S = 1.0
_RPUMP_WIN: Dict[str, float] = {"t0": -1e18, "cpu_ms": 0.0, "hold_until": 0.0}
#: one-slot inbox of the eplan job: (ex, snapshot) -- the newest wins
_EPLAN_IN: List[Optional[Tuple[Any, Dict[str, Any]]]] = [None]
#: formhp-roundside-B4-1105: one-slot inbox of the rscan job: (room copy, snapshot)
_RSCAN_IN: List[Optional[Tuple[Any, Dict[str, Any]]]] = [None]
_STATE: Dict[str, Any] = {"installed": False, "ex": None, "said": False,
                          # formhp-a2-review-1108: the event switches read ONCE at install (a kick never reads the environment;
                          # with a switch at 0 no kick fires at all -- the old period form exactly)
                          "ev": {"eplan": False, "rpump": False, "rscan": False}}


def _switch(name: str, default: bool = True) -> bool:
    raw = str(os.environ.get(name, "1" if default else "0") or "").strip().lower()
    return raw not in ("0", "false", "off", "no")


def rpump_budget_pct() -> float:
    try:
        return max(0.0, float(os.environ.get("FLLIPER_FORMHP_SIDE_RPUMP_BUDGET_PCT", "") or 1.5))
    except ValueError:
        return 1.5


def eplan_on() -> bool:
    return _switch("FLLIPER_FORMHP_SIDE_EPLAN")


def rpump_on() -> bool:
    return _switch("FLLIPER_FORMHP_SIDE_RPUMP")


def _worker() -> Any:
    from flliper.srt import formhp_side_mem as _sm

    w = _sm._W["w"]
    return w if (w is not None and _sm._worker_running()) else None


def rscan_on() -> bool:
    return _switch("FLLIPER_FORMHP_SIDE_RSCAN")


def rscan_running() -> bool:
    return bool(_STATE["installed"] and rscan_on() and _worker() is not None and _STATE.get("rscan"))


def offer_scan(rc: Any, snap: Dict[str, Any]) -> None:
    """Round path (``RoomRamCopy.pump``): the scan's inputs for the side thread (one slot, the newest wins)."""
    STATS["scan_snap_ms"] = float(STATS.get("scan_snap_ms", 0.0)) + float(snap.get("snap_ms", 0.0))
    _RSCAN_IN[0] = (rc, snap)
    if _STATE["ev"]["rscan"]:
        _kick("rscan")  # formhp-a2-polls-1108: the offered snapshot IS the job's event (before: a 20 ms period found it)


def _rscan_tick(state: Any) -> Optional[Tuple[Any, Dict[str, Any]]]:
    """Side thread: the band + row plan of the newest snapshot (thread CPU counted; the plan is one walk per offered scan, at most every
    SCAN_MIN_S)."""
    STATS["rscan_ticks"] += 1
    item = _RSCAN_IN[0]
    if item is None:
        return None
    _RSCAN_IN[0] = None
    rc, snap = item
    c0 = time.thread_time()
    out = rc.scan_compute(snap)
    STATS["scan_cpu_ms"] = float(STATS.get("scan_cpu_ms", 0.0)) + (time.thread_time() - c0) * 1e3
    STATS["scans"] = int(STATS.get("scans", 0)) + 1
    return rc, out


def _rscan_apply(result: Any) -> None:
    if not result:
        return
    rc, out = result
    t0 = time.perf_counter()
    rc.scan_apply(out)
    STATS["scan_apply_ms"] = float(STATS.get("scan_apply_ms", 0.0)) + (time.perf_counter() - t0) * 1e3


def eplan_running() -> bool:
    return bool(_STATE["installed"] and eplan_on() and _worker() is not None)


def rpump_running() -> bool:
    return bool(_STATE["installed"] and rpump_on() and _worker() is not None)


def kick_rpump() -> None:
    """formhp-a2-polls-1108: the room copy lane's event -- ``job["done"]`` grew by one finished row, wake the rpump job
    (formhp-room-copy ``_lane``). No-op when the job does not run; the round path then adopts as before.

    formhp-a2-review-1108: also the release points of the job's lock call it when finished rows are left unclaimed (``side_apply``,
    ``_adopt_items``: a side tick that found the lock taken returned without work and without a further wake). No kick while a
    budget hold is armed: its one-shot at the window end takes the backlog (a copy job finishes a row every ~2.5-3 ms, 230v7t --
    without this every row woke the side thread for a hold check, up to ~350 empty wakes/s against the old 50/s floor). Not in the
    old form (switch at 0)."""
    if not _STATE["ev"]["rpump"] or time.monotonic() < _RPUMP_WIN["hold_until"]:
        return
    if _STATE["installed"]:   # ev["rpump"] was set at install with rpump_on(); _kick is a no-op without a running worker
        _kick("rpump")


def _rpump_backlog(job: Any) -> bool:
    """Finished rows neither adopted nor claimed by the side yet."""
    try:
        done = job.get("done", ())
        return max(int(job.get("adopted_i", 0)), int(job.get("side_claim", 0))) < len(done)
    except Exception:  # noqa: BLE001
        return False


# ---------------------------------------------------------------------------------------------------------------------------------------
# eplan
# ---------------------------------------------------------------------------------------------------------------------------------------
def offer_plan(ex: Any, now: Optional[float] = None) -> Optional[str]:
    """Round path (``ahead_tick``): with the side job running, take the plan inputs when a plan is due (``plan_snapshot``) and hand them to the
    side thread; else plan here as before (``plan_ahead``). Returns what it did."""
    if not eplan_running():
        return ex.plan_ahead(now=now)
    snap = ex.plan_snapshot(now)
    if snap is None:
        return None
    STATS["snap_ms"] += float(snap.get("snap_ms", 0.0))
    _EPLAN_IN[0] = (ex, snap)
    if _STATE["ev"]["eplan"]:
        _kick("eplan")  # formhp-a2-polls-1108: the offer IS the job's event (before: a 2 ms period, floored to 20 ms, found it)
    return f"plans k={snap['k']} offered to the side thread snap_ms={float(snap.get('snap_ms', 0.0)):.2f}"


def _eplan_tick(state: Any) -> Optional[Tuple[Any, Dict[str, Any], Dict[int, Any], int, int, float]]:
    """Side thread: plan the newest snapshot on top of the cache the executor holds now (read as a reference; never modified)."""
    STATS["eplan_ticks"] += 1
    item = _EPLAN_IN[0]
    if item is None:
        return None
    _EPLAN_IN[0] = None
    ex, snap = item
    from flliper.srt import formhp_kv_elastic as KE

    c0 = time.thread_time()
    cache, made, kept, ms = KE.plan_compute(snap, ex.__dict__.get("_plan_cache") or {})
    STATS["plan_cpu_ms"] += (time.thread_time() - c0) * 1e3
    STATS["plans"] += 1
    STATS["plan_ms"] += ms
    return ex, snap, cache, made, kept, ms


def _eplan_apply(result: Any) -> None:
    """Round boundary: the plans become the executor's cache (one store). A snapshot older than the cache the round path installed meanwhile
    (a grow popped / replaced it) is installed all the same: every entry is validated at the grow (bit-identical by signature)."""
    if not result:
        return
    ex, snap, cache, made, kept, ms = result
    ex.plan_install(snap, cache, made, kept, ms)
    STATS["installs"] += 1


# ---------------------------------------------------------------------------------------------------------------------------------------
# rpump
# ---------------------------------------------------------------------------------------------------------------------------------------
def _rpump_tick(state: Any) -> Optional[Dict[str, Any]]:
    STATS["rpump_ticks"] += 1
    ex = _STATE["ex"]
    rc = getattr(ex, "room_copy", None) if ex is not None else None
    if rc is None or not callable(getattr(rc, "side_adopt", None)):
        return None
    job = getattr(rc, "job", None)
    if job is None or int(job.get("adopted_i", 0)) >= len(job.get("done", ())) or int(job.get("side_claim", 0)) >= len(job.get("done", ())):
        return None  # nothing finished and not yet in hand: no lock, no work
    now = time.monotonic()
    if now - _RPUMP_WIN["t0"] >= RPUMP_BUDGET_WIN_S:
        _RPUMP_WIN["t0"], _RPUMP_WIN["cpu_ms"] = now, 0.0
    budget_ms = rpump_budget_pct() / 100.0 * RPUMP_BUDGET_WIN_S * 1e3
    if _RPUMP_WIN["cpu_ms"] >= budget_ms:
        STATS["rpump_held"] += 1
        # formhp-a2-polls-1108: a held backlog has exactly one further event -- the budget window's end. Arm ONE kick there
        # (one-shot, at most RPUMP_BUDGET_WIN_S ahead; without it the backlog would wait for the next row or job end).
        # This is the end of a hold, not a cadence: every arm is caused by one counted hold.
        if _STATE["ev"]["rpump"]:
            _rpump_hold(now)
        return None
    c0 = time.thread_time()
    t0 = time.perf_counter()
    out = rc.side_adopt(min(RPUMP_SLICE_MS, max(0.5, budget_ms - _RPUMP_WIN["cpu_ms"])))
    cpu = (time.thread_time() - c0) * 1e3
    _RPUMP_WIN["cpu_ms"] += cpu
    STATS["adopt_cpu_ms"] += cpu
    if out:
        STATS["adopted"] += int(out.get("n", 0))
        STATS["adopt_ms"] += (time.perf_counter() - t0) * 1e3
        out["rc"] = rc
    # formhp-a2-review-1108: the slice ended (RPUMP_SLICE_MS) with finished rows left -- before, the next 20 ms poll took them; in
    # the event form only a further finished row would, and after the job's LAST row none comes: the tail went to the round path
    # (the job end's ``_adopt`` runs the store half on the scheduler thread). The side continues itself: at once while the budget
    # lasts, else one kick at the budget window's end. Continuation of pending work, not a cadence (it stops with the backlog).
    if out and _STATE["ev"]["rpump"] and _rpump_backlog(job):
        if _RPUMP_WIN["cpu_ms"] >= budget_ms:
            _rpump_hold(time.monotonic())
        else:
            _kick("rpump")
    return out


def _rpump_hold(now: float) -> None:
    """formhp-a2-polls-1108: a held backlog has exactly one further event -- the budget window's end. Arm ONE kick there (one-shot, at
    most RPUMP_BUDGET_WIN_S ahead). The end of a hold, not a cadence: every arm is caused by one hold. formhp-a2-review-1108: while
    it stands, row / release kicks are dropped (``kick_rpump``) -- the arm takes the backlog."""
    left = max(0.001, RPUMP_BUDGET_WIN_S - (now - _RPUMP_WIN["t0"]))
    _RPUMP_WIN["hold_until"] = now + left
    _kick("rpump", after_s=left)


def _rpump_apply(out: Any) -> None:
    if not out:
        return
    t0 = time.perf_counter()
    n = out["rc"].side_apply(out)
    STATS["claimed"] += int(n)
    STATS["claim_ms"] += (time.perf_counter() - t0) * 1e3


# ---------------------------------------------------------------------------------------------------------------------------------------
# install / boundary
# ---------------------------------------------------------------------------------------------------------------------------------------
def install(ex: Any) -> bool:
    """Register both jobs on the side worker once (host scheduler, after ``formhp_side_mem.install``). False = no worker (the jobs stay on
    the round path)."""
    _STATE["ex"] = ex
    if _STATE["installed"]:
        return True
    from flliper.srt import formhp_side_mem as _sm

    w = _sm._W["w"]
    if w is None or not (eplan_on() or rpump_on()):
        return False
    _STATE["ev"] = {m: _events_on(m.upper()) for m in ("eplan", "rpump", "rscan")}
    try:
        if eplan_on():
            # formhp-a2-polls-1108: event-only wakes; the old form polled on a 2 ms period floored to 20 ms (~2480 wakes/min)
            if _STATE["ev"]["eplan"]:
                w.register("eplan", _eplan_tick, _eplan_apply, None, event_only=True)
            else:
                w.register("eplan", _eplan_tick, _eplan_apply, 0.002)
        if rpump_on():
            # formhp-a2-polls-1108: event-only wakes (finished rows kick via RoomRamCopy._lane; a budget hold arms one kick at the window end)
            if _STATE["ev"]["rpump"]:
                w.register("rpump", _rpump_tick, _rpump_apply, None, event_only=True)
            else:
                w.register("rpump", _rpump_tick, _rpump_apply, 0.002)
        if rscan_on():
            # formhp-a2-polls-1108: event-only wakes; the old form polled on a 20 ms period (~2480 wakes/min idle)
            if _STATE["ev"]["rscan"]:
                w.register("rscan", _rscan_tick, _rscan_apply, None, event_only=True)
            else:
                w.register("rscan", _rscan_tick, _rscan_apply, 0.02)
            _STATE["rscan"] = True
    except TypeError:
        _STATE["ev"] = {"eplan": False, "rpump": False, "rscan": False}   # a worker without event_only: no kicks (it polls)
        if eplan_on():
            w.register("eplan", _eplan_tick, _eplan_apply)
        if rpump_on():
            w.register("rpump", _rpump_tick, _rpump_apply)
        if rscan_on():
            w.register("rscan", _rscan_tick, _rscan_apply)
            _STATE["rscan"] = True
    _STATE["installed"] = True
    logger.info("%s ON: eplan=%s (the grow's 48 layer plans on the side thread from a boundary snapshot, validated bit-identically at the "
                "grow) rpump=%s (the room RAM copy's adoption store half on the side thread, the boundary claims the rows) "
                "wake=%s (formhp-a2-polls-1108: the jobs run on their events -- an offer / a finished row kicks them, before: periods "
                "floored to the worker's 20 ms; FLLIPER_FORMHP_<MOD>_EVENTS=0 = the old form) "
                "(formhp-roundside-B2-1105; FLLIPER_FORMHP_SIDE_EPLAN=0 / FLLIPER_FORMHP_SIDE_RPUMP=0 = on the round path)", MARK,
                eplan_on(), rpump_on(),
                ",".join(f"{m}:{'event' if _events_on(m.upper()) else 'period'}" for m in ("eplan", "rpump", "rscan")))
    return True


def effect() -> None:
    """FEATURE-EFFECT ``side_elastic``: ms off the round path (the side thread's plan and adoption time) against the boundary's own cost
    (snapshot + claims)."""
    try:
        from flliper.srt import feature_effect as fe
    except Exception:  # noqa: BLE001
        return
    name = "side_elastic"
    if name not in fe._FEATURES:
        def verdict(f: Any, win_s: float) -> Tuple[str, str, str]:
            c = f.counters
            saved = float(c.get("plan_ms", 0.0)) + float(c.get("adopt_ms", 0.0))
            cost = float(c.get("snap_ms", 0.0)) + float(c.get("claim_ms", 0.0))
            cpu = float(c.get("plan_cpu_ms", 0.0)) + float(c.get("adopt_cpu_ms", 0.0)) + float(c.get("scan_cpu_ms", 0.0))
            pct = 100.0 * cpu / max(1.0, float(win_s) * 1e3)
            extra = (f"side_cpu_ms={cpu:.1f} side_cpu_pct={pct:.2f} plan_cpu_ms={float(c.get('plan_cpu_ms', 0.0)):.1f} adopt_cpu_ms="
                     f"{float(c.get('adopt_cpu_ms', 0.0)):.1f} rpump_held={int(c.get('rpump_held', 0))} scans_side={int(c.get('scans', 0))} "
                     f"scan_cpu_ms={float(c.get('scan_cpu_ms', 0.0)):.1f} scan_boundary_ms={float(c.get('scan_snap_ms', 0.0)) + float(c.get('scan_apply_ms', 0.0)):.1f} "
                     f"saved_round_ms={saved:.1f} boundary_ms={cost:.1f} plans_side={int(c.get('plans', 0))} plan_side_ms="
                     f"{float(c.get('plan_ms', 0.0)):.1f} adopted_side={int(c.get('adopted', 0))} adopt_side_ms={float(c.get('adopt_ms', 0.0)):.1f}"
                     f" claimed={int(c.get('claimed', 0))}")
            # formhp-a2-polls-1108 (Auflage A2): wakes per minute PER JOB -- event form: ticks ~= offers; old form: the worker's
            # 20 ms floor (~2480/min while idle). Both forms are counted the same way (calls of the tick), so boots compare.
            per_min = 60.0 / max(1e-9, float(win_s))
            extra += (f" eplan_wakes_per_min={float(c.get('eplan_ticks', 0.0)) * per_min:.1f}"
                      f" eplan_events={'on' if _events_on('EPLAN') else 'off (period)'}"
                      f" rpump_wakes_per_min={float(c.get('rpump_ticks', 0.0)) * per_min:.1f}"
                      f" rpump_events={'on' if _events_on('RPUMP') else 'off (period)'}"
                      f" rscan_wakes_per_min={float(c.get('rscan_ticks', 0.0)) * per_min:.1f}"
                      f" rscan_events={'on' if _events_on('RSCAN') else 'off (period)'}")
            from flliper.srt import formhp_side_mem as _sm

            if pct > _sm.SIDE_CPU_PCT_MAX:
                return "HARM", f"side thread CPU {pct:.2f} % of the window > {_sm.SIDE_CPU_PCT_MAX:.0f} % (GIL taken from the scheduler thread)", extra
            if saved <= cost and (saved or cost):
                return "NO_EFFECT", f"boundary {cost:.1f} ms >= side {saved:.1f} ms", extra
            return "OK", f"{saved - cost:.1f} ms net off the round path in the window", extra

        try:
            fe.register(name, "round_ms_saved", 0.0, None, cost="side_thread", lower_is_better=False,
                        physics_src="plan / adoption time moved to the side thread", verdict_fn=verdict)
        except TypeError:
            fe.register(name, "round_ms_saved", 0.0, None)
    prev = getattr(effect, "_prev", None) or {}
    cur = dict(STATS)
    for k, v in cur.items():
        d = float(v) - float(prev.get(k, 0.0))
        if d:
            fe.count(name, k, d)
    d_saved = (cur["plan_ms"] + cur["adopt_ms"]) - (float(prev.get("plan_ms", 0.0)) + float(prev.get("adopt_ms", 0.0)))
    if d_saved > 0:
        fe.observe(name, d_saved)
    effect._prev = cur
    mapup_effect()  # formhp-roundside-B3b-1105
    mapup_driver_effect()  # formhp-mapup-fast-1107


#: formhp-mapup-fast-1107: the map-up's target. (65-518 ms measured, 230v7d p50 186 / p90 433 / max 1072 ms over 438 map-ups).
#: Not a measured floor: with one cuMemCreate / cuMemMap / cuMemSetAccess per 2-MiB cell the driver time is per mapping (access ~65 us, create ~13 us,
#: map ~1.3 us per cell on the 5090 / driver 595); the floor of a design without cell handles is bounded by the 192 allocations (~0.1 ms each = ~20 ms).
MAPUP_TARGET_MS = 20.0
_DRV_KEYS = ("new", "kept", "create_calls", "map_calls", "access_calls", "release_calls", "create_ms", "map_drv_ms", "access_ms", "map_cpu_ms", "room_ms",
             "spans_ms")


def mapup_driver_effect() -> None:
    """formhp-mapup-fast-1107 FEATURE-EFFECT ``mapup_driver``: the committed map-ups' map-thread ms (p50 / p90 / max by the feature record) against
    ``MAPUP_TARGET_MS`` and, per map-up, the driver calls by class (create / map / access / release), the handles made NEW against the extents KEPT,
    the saver's microseconds per new handle by class, and the driver-room check's share. Always on, no switch."""
    try:
        from flliper.srt import feature_effect as fe
        from flliper.srt import formhp_kv_elastic as KE
    except Exception:  # noqa: BLE001
        return
    name = "mapup_driver"
    if name not in fe._FEATURES:
        def verdict(f: Any, win_s: float) -> Tuple[str, str, str]:
            c = f.counters
            n = int(c.get("n", 0))
            if not n:
                return "OK", "no map-up in the window", "mapups=0"
            new = float(c.get("new", 0.0))
            us = lambda k: (float(c.get(k, 0.0)) * 1e3 / new) if new else 0.0  # noqa: E731
            extra = (f"mapups={n} calls_per_mapup=create:{c.get('create_calls', 0) / n:.0f},map:{c.get('map_calls', 0) / n:.0f},"
                     f"access:{c.get('access_calls', 0) / n:.0f},release:{c.get('release_calls', 0) / n:.0f} handles_new_per_mapup={new / n:.0f} "
                     f"handles_kept_per_mapup={float(c.get('kept', 0.0)) / n:.0f} handles_reused_pool=0 create_us={us('create_ms'):.1f} "
                     f"map_us={us('map_drv_ms'):.1f} access_us={us('access_ms'):.1f} access_share={float(c.get('access_ms', 0.0)) / max(1e-9, float(c.get('map_ms_sum', 0.0))):.2f} "
                     f"create_share={float(c.get('create_ms', 0.0)) / max(1e-9, float(c.get('map_ms_sum', 0.0))):.2f} "
                     f"room_ms_per_mapup={float(c.get('room_ms', 0.0)) / n:.1f} map_cpu_ms_per_mapup={float(c.get('map_cpu_ms', 0.0)) / n:.1f}")
            mean = float(c.get("map_ms_sum", 0.0)) / n
            if mean > MAPUP_TARGET_MS:
                return "IMPL_GAP", f"mean {mean:.1f} ms per map-up on the map thread (target <= {MAPUP_TARGET_MS:.0f}; per-cell handles: the driver cost is per mapping)", extra
            return "OK", f"mean {mean:.1f} ms per map-up (target <= {MAPUP_TARGET_MS:.0f})", extra

        try:
            fe.register(name, "mapup_ms", MAPUP_TARGET_MS, None, cost="map_thread", lower_is_better=True,
                        physics_src="unmeasured_on_595(per-mapping_driver_cost;devtools/vmm_cost_bench.py)", verdict_fn=verdict)
        except TypeError:
            fe.register(name, "mapup_ms", MAPUP_TARGET_MS, None)
    seen = int(getattr(mapup_driver_effect, "_seen", 0))
    total = int(KE.MAPUP_SAMPLES_TOTAL[0])
    if total <= seen:
        return
    fresh = list(KE.MAPUP_SAMPLES)[-min(len(KE.MAPUP_SAMPLES), total - seen):]
    mapup_driver_effect._seen = total
    for smp in fresh:
        fe.count(name, "n", 1.0)
        fe.count(name, "map_ms_sum", float(smp.get("map_ms", 0.0)))
        for k in _DRV_KEYS:
            v = float(smp.get(k, 0.0))
            if v > 0:
                fe.count(name, k, v)
        fe.observe(name, float(smp.get("map_ms", 0.0)))


def effect_handover() -> None:
    """formhp-fe-side-1106 (230dg: py-spy put the round tick's MainThread inside :func:`effect`):
    the round path no longer reads the stats or books the
    deltas -- :func:`effect` becomes a collector of the FEATURE-EFFECT side thread (``feature_effect.start_side``; it reads STATS / MAPUP_STATS
    every second and before each window close). The round path's cost is one liveness check. Without the side thread (switch off, failed
    start): :func:`effect` inline as before."""
    if _HANDED["on"] and _HANDED["fe"] is not None and _HANDED["fe"].side_alive():
        return
    try:
        from flliper.srt import feature_effect as fe

        if fe.start_side():
            fe.add_collector(effect)
            _HANDED.update(on=True, fe=fe)
            return
    except Exception:  # noqa: BLE001 -- the instrument stays inline
        pass
    _HANDED["on"] = False
    effect()


_HANDED: Dict[str, Any] = {"on": False, "fe": None}


def mapup_effect() -> None:
    """formhp-roundside-B3b-1105 FEATURE-EFFECT ``mapup_side``: the room give-back's map-up -- ms on the map thread (off the round path) against
    the round path's own part (phase-1 submit + phase-2 commit), map-ups done / failed / arena changes refused meanwhile."""
    try:
        from flliper.srt import feature_effect as fe
        from flliper.srt import formhp_kv_elastic as KE
    except Exception:  # noqa: BLE001
        return
    name = "mapup_side"
    if name not in fe._FEATURES:
        def verdict(f: Any, win_s: float) -> Tuple[str, str, str]:
            c = f.counters
            side, rnd = float(c.get("map_ms", 0.0)), float(c.get("submit_ms", 0.0)) + float(c.get("commit_ms", 0.0))
            n = int(c.get("done", 0))
            extra = (f"rows_map_side_ms={side:.1f} map_cpu_ms={float(c.get('map_cpu_ms', 0.0)):.1f} round_path_ms={rnd:.2f} "
                     f"round_path_ms_per_mapup={(rnd / n) if n else 0.0:.3f} mapups={n} failed={int(c.get('failed', 0))} "
                     f"wait_to_commit_ms={float(c.get('wait_ms', 0.0)):.1f}")
            if n and rnd / n > 1.0:
                return "IMPL_GAP", f"{rnd / n:.2f} ms per map-up on the round path (target < 1)", extra
            return "OK", f"{side:.1f} ms of map-up off the round path ({rnd:.2f} ms on it)", extra

        try:
            fe.register(name, "round_ms_saved", 0.0, None, cost="map_thread", lower_is_better=False,
                        physics_src="the saver's map-up moved to the map thread", verdict_fn=verdict)
        except TypeError:
            fe.register(name, "round_ms_saved", 0.0, None)
    st = KE.MAPUP_STATS
    prev = getattr(mapup_effect, "_prev", None) or {}
    for k in ("done", "failed", "map_ms", "map_cpu_ms", "wait_ms", "commit_ms", "submit_ms"):
        d = float(st.get(k, 0.0)) - float(prev.get(k, 0.0))
        if d:
            fe.count(name, k, d)
    d_saved = float(st.get("map_ms", 0.0)) - float(prev.get("map_ms", 0.0))
    if d_saved > 0:
        fe.observe(name, d_saved)
    mapup_effect._prev = dict(st)


def _reset_for_tests() -> None:
    try:  # Part A's process-wide worker keeps running: take our jobs off it
        from flliper.srt import formhp_side_mem as _sm

        w = _sm._W["w"]
        if w is not None and callable(getattr(w, "unregister", None)):
            for n in ("eplan", "rpump", "rscan"):
                w.unregister(n)
    except Exception:  # noqa: BLE001
        pass
    _EPLAN_IN[0] = None
    _RSCAN_IN[0] = None
    _STATE.update({"installed": False, "ex": None, "said": False, "rscan": False,
                   "ev": {"eplan": False, "rpump": False, "rscan": False}})
    _RPUMP_WIN.update({"t0": -1e18, "cpu_ms": 0.0, "hold_until": 0.0})
    for k in STATS:
        STATS[k] = 0 if isinstance(STATS[k], int) else 0.0
    if hasattr(effect, "_prev"):
        del effect._prev
    if hasattr(mapup_driver_effect, "_seen"):
        del mapup_driver_effect._seen
    _HANDED.update(on=False, fe=None)
