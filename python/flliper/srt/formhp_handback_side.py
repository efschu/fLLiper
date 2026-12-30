# SPDX-License-Identifier: Apache-2.0
"""formhp-handbackside-1105 (FORMHP-HANDBACK-SIDE, order A2 item 5): the chunk room's hand-back runs its ``empty_cache`` on the side thread
-- two phases instead of ``stream_sync`` + ``empty_cache`` + residency snapshot on the scheduler thread (230cq / CHUNK-ROOM lines: the
give-back's "empty_cache sync" up to 244 ms, the round behind it waits).

  phase 1 (round path, ``formhp_chunk_fit.ChunkFit.room``): the prefill-done drops (kept pools, the cold ring, the PLE stages EVENT-ORDERED:
           ``record_stream`` on the round's stream instead of a sync), one ``Event.record()`` on the round's stream, :func:`post` --
           then ``room()`` returns WITHOUT a map-back (the rows stay lent one boundary longer, nothing is mapped onto bytes the driver has
           not got back yet).
  side     (``formhp_round_side`` job ``handback-ec``): ``event.synchronize()`` (only the side thread waits for the round), ``empty_cache``
           (its cudaFree's device sync is the side thread's), ``formhp_side_mem.invalidate`` (part B: no older side sample is used after
           it), then the residency snapshot and the general cache -- the two values the old block measured right after its empty_cache.
  phase 2 (a later boundary, the next ``room()`` call): :func:`take` hands the result over; ``room()`` computes the credit with its own
           keep parts and continues exactly as after the old block (``mem_get_info``, budget, fit, map-back) -- the decision's inputs are
           the old block's inputs, read one or more boundaries later.

A result is used only while it is younger than ``MAX_AGE_S`` (the general cache it measured is the decode's steady cache; a result older
than that is dropped, counted ``stale``, and the next ``room()`` posts again; three stale results in a row run the block once on the round
path as before). Beside a side read (pdconc) the side job
waits (as the side trim does). Never more than one request in flight (one-slot request box + ``pending``).

Switch ``FLLIPER_FORMHP_HANDBACK_SIDE`` (default on; 0 or no side worker = the block on the round path as before). Lines: one
``FORMHP-HANDBACK-SIDE ON`` line, FEATURE-EFFECT ``handback-side``: metric = round-path ms of the hand-back block (Soll 0.2; 230cq: sync +
empty + snapshot up to 244 ms), counters posted / applied / stale / side_ms.

formhp-a2-handback-ec-1108 (Auflage A2 aus): the re-look of a pending result runs on EVENTS -- a
posted give-back (``post``), a consumer ask (``take`` / ``wait_result`` / ``result_for_pending``) and the end of a pdconc side read
(``side_read_ended``, called by formhp_pdconc beside formhp_side_mem's hook of the same name) each kick the job once; while nothing asks,
nothing wakes. The old form kept the whole side worker awake on the ``RELOOK_S`` (50 ms) period. Switch
``FLLIPER_FORMHP_HANDBACK_EC_EVENTS`` (default on; 0 = the old period). FEATURE-EFFECT ``handback-side`` names the window's
``wakes_per_min``, their kick sources (post / ask / readend) and the mode -- the same shape as side_mem's effect fields. The pause/resume
and safe-point gate semantics (``result_for_pending`` / ``wait_result`` return values) are unchanged; only the trigger of the re-look is.

Fremdprojekte: PyTorch's own ``Tensor.record_stream`` + the caching allocator's event-deferred free (``synchronize_and_free_events`` in
``empty_cache``) are the ordering; the side worker is ``formhp_round_side`` (this tree); Basalt's conversation_state.cpp:245 worker
(the expensive copy on a worker thread, ``finish()`` takes it) is the pattern. Nothing ported.
"""

from __future__ import annotations

import collections
import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

ENV = "FLLIPER_FORMHP_HANDBACK_SIDE"
MARK = "FORMHP-HANDBACK-SIDE"
JOB = "handback-ec"
FE_NAME = "handback-side"
TARGET_MS = 0.2
MAX_AGE_S = 0.5
RELOOK_S = 0.05
#: formhp-a2-handback-ec-1108: event form of the re-look (default on; 0 = the old RELOOK_S period)
ENV_EC = "FLLIPER_FORMHP_HANDBACK_EC_EVENTS"

_on: Optional[bool] = None
_REQ: "collections.deque" = collections.deque(maxlen=1)
_RES: "collections.deque" = collections.deque(maxlen=1)
#: formhp-handback-gate-1107: set by the side thread the moment a result is measured (a hand-back that waits at a safe point parks on it, never on a tick)
_DONE = threading.Event()
#: 7xb integration (H6): the one WARN line of ``available()``'s broad except was said (once per process)
_AVAIL_WARNED = [False]

_S: Dict[str, Any] = {"pending": None, "registered": False, "said": False, "posted": 0, "applied": 0, "stale": 0, "side_ms": 0.0,
                      "side_waits": 0, "stale_run": 0, "refreshed": 0, "delay_ms_sum": 0.0, "delay_ms_max": 0.0, "last_res": None,
                      # formhp-a2-handback-ec-1108: the job's wakes and what drove them (mirrored per FEATURE-EFFECT window in note_path_ms)
                      "wakes": 0, "kick_ask": 0, "kick_readend": 0, "defer": 0, "deferred": False,
                      # formhp-a2-review-1108: the event switch as registered (no kick in the old form), one outstanding ask kick, asks seen
                      "ev": False, "ask_out": False, "asks": 0}


def on() -> bool:
    global _on
    if _on is None:
        _on = str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")
    return _on


def events_on() -> bool:
    """formhp-a2-handback-ec-1108: the handback-ec job runs on kicks (events) instead of its RELOOK_S period. Default on;
    0 = old form: the period keeps the side worker awake every 50 ms while the job lives."""
    return str(os.environ.get(ENV_EC, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _rs():
    from flliper.srt import formhp_round_side as rs

    return rs


def available() -> bool:
    """The switch and a live side worker (formhp_round_side on, already started by the host's side jobs -- the scheduler loop's
    ``round_boundary`` drives it). Registers the job once."""
    if not on():
        return False
    try:
        rs = _rs()
        if not rs.enabled() or rs._W[0] is None:
            return False   # no side worker started by the host's jobs (FORMHP-SIDE-MEM / kv-floor): the round path as before
        if not _S["registered"]:
            # formhp-a2-handback-ec-1108: the event form runs on kicks only (post(), a consumer ask, the side read's end -- an idle look
            # is a deque pop that never runs when nothing asked); the old form keeps RELOOK_S as the job's period (the side worker wakes
            # every >= 50 ms while the job lives, whether or not anything changed)
            evs = events_on()
            if not rs.register(JOB, _tick, _apply, RELOOK_S, on_result=_on_result, event_only=evs):
                return False
            _S["registered"] = True
            _S["ev"] = bool(evs)
        st = rs.stats().get(JOB) or {}
        return not st.get("disabled")
    except Exception as exc:  # noqa: BLE001 -- no side worker: the block on the round path
        # 7xb integration (review leasecut-r3 finding c / H6): the broad except hid a changed ``register`` signature (the tiercost ``info_fn``) as "no side worker"
        # -- say it ONCE per process with the exception type and text; the return value is unchanged
        if not _AVAIL_WARNED[0]:
            _AVAIL_WARNED[0] = True
            logger.warning("%s available() failed, the round path is used: %s: %s", MARK, type(exc).__name__, exc)
        return False


def pending() -> bool:
    return _S["pending"] is not None


def _demand() -> None:
    """formhp-a2-handback-ec-1108: one consumer ask = one demand kick for the job (O(1): a flag + an Event.set on the worker; its next
    look re-measures the pending result). Nothing pending = nothing to re-look at = no wake -- that is the whole point against the old
    period, which woke the side worker every 50 ms whether or not anything asked.

    formhp-a2-review-1108: the asks come from ``safe_point_ready`` once PER SCHEDULER ITERATION inside a RUN (and from pause_reason /
    take) -- a kick per ask made the side thread spin: beside a side read every kick ran a defer (pop, active?, push back), after a
    result every kick re-measured it (``_refresh_tick``), as fast as the scheduler iterates, the GIL taken from the RUN. An ask kicks
    only when it can bring something new: not in the old form (its period looks), not while a look is deferred beside a side read
    (the read's end kicks), not while an ask kick is still unserved, and not while the standing result of the pending request is
    younger than RELOOK_S (the freshness the old period gave -- at most one re-measure per RELOOK_S, and none while nothing asks)."""
    pend = _S["pending"]
    if pend is None or not _S["ev"]:
        return
    _S["asks"] = int(_S.get("asks", 0)) + 1
    if _S["deferred"] or _S["ask_out"]:
        return
    r0 = _S.get("last_res")
    if r0 is not None and r0.get("seq") == pend.get("t_post") and time.monotonic() - float(r0.get("t", 0.0)) < RELOOK_S:
        return
    try:
        _S["ask_out"] = True
        _rs().kick(JOB)
        _S["kick_ask"] += 1
    except Exception:  # noqa: BLE001 -- the next ask or the next post asks again
        pass


def side_read_ended() -> None:
    """formhp-a2-handback-ec-1108: ``formhp_pdconc`` calls this at a side read's end beside formhp_side_mem's hook of the same name --
    the end of the read IS the event a handback look deferred beside it waits for (no retry timer). O(1), any thread; a spurious call
    finds no deferred look and does nothing."""
    if not _S.get("deferred"):
        return
    _S["deferred"] = False
    if not _S["ev"]:
        return   # formhp-a2-review-1108: the old form's period looks again (no kick on top of it)
    try:
        _rs().kick(JOB)
        _S["kick_readend"] += 1
    except Exception:  # noqa: BLE001 -- a consumer ask kicks as well
        pass


def post(req: Dict[str, Any]) -> None:
    """Phase 1: hand the request to the side job (O(1); ``req`` carries ``ev`` (recorded Event or None), ``dev``, ``stream``,
    ``need_resident``, ``why``)."""
    req = dict(req)
    req["t_post"] = time.monotonic()
    _S["pending"] = req
    _DONE.clear()
    _REQ.append(req)
    _S["posted"] += 1
    if not _S["said"]:
        _S["said"] = True
        logger.info("%s ON: the chunk room's hand-back runs empty_cache + the residency snapshot on the side thread (event-ordered, no "
                    "stream sync on the scheduler thread); the map-back follows at a later round boundary (%s=0 = on the round path); "
                    "the refresh re-looks on events -- one kick per ask, no wake while idle "
                    "(%s=0 = old form: a %.0f ms period keeps the side worker awake)",
                    MARK, ENV, ENV_EC, RELOOK_S * 1e3)
    try:
        _rs().kick(JOB)  # formhp-roundside-ondemand-1105: demand -- the side thread runs this job at its next look (nothing polls)
    except Exception:  # noqa: BLE001 -- its own tick finds it
        pass


def _tick(state: Any) -> Optional[Dict[str, Any]]:
    """Side thread: wait for the round's event, empty_cache, invalidate, snapshot."""
    _S["wakes"] = int(_S.get("wakes", 0)) + 1
    _S["ask_out"] = False   # formhp-a2-review-1108: the ask kick is served by this look (a later ask may kick again)
    # formhp-a2-review-1108 (vorbestehend): the request is only LOOKED AT here and taken when the look goes on. Before, it was popped
    # and, beside a side read, pushed back with appendleft -- on the full deque(maxlen=1) a newer post that landed in between
    # (post() on the scheduler thread) was dropped from the right end, the old request stood again while ``pending`` already named
    # the newer one: every result of it was stale (seq != pending) until starved() ran the block on the round path. Now nothing is
    # pushed back; a newer post simply replaces the older one in the slot (deque ops are atomic, no lock).
    if not _REQ:
        return _refresh_tick()
    try:
        from flliper.srt import formhp_pdconc as _pdc

        # formhp-a2-review-1108: the flag goes up BEFORE the read is asked about. Set after (as drafted), a read ending between the
        # question and the flag found no deferred look (side_read_ended returned) and the look stayed parked until the next ask --
        # at the next RUN boundary (~3 s since §69) or, with the ask kicks damped, later. Now either this look sees the read ended
        # or the read's end sees the flag.
        _S["deferred"] = True
        if _pdc.side_read_active():
            # never beside a side read: deferred until the read ends -- side_read_ended kicks this job on that event
            # (formhp-a2-handback-ec-1108; the old form waited for the next look of the RELOOK_S period). The request stays in the slot.
            _S["side_waits"] += 1
            _S["defer"] += 1
            return None
        _S["deferred"] = False
    except Exception:  # noqa: BLE001 -- no pdconc: no side read
        _S["deferred"] = False
    try:
        req = _REQ.popleft()   # the newest request in the slot (a post since the look above replaced the older one)
    except IndexError:         # taken meanwhile (starved() clears the slot): nothing new to measure
        return _refresh_tick()
    import torch

    from flliper.srt import formhp_chunk_fit as cf

    t0 = time.perf_counter()
    ev = req.get("ev")
    if ev is not None:
        ev.synchronize()
    t1 = time.perf_counter()
    torch.cuda.empty_cache()
    try:
        from flliper.srt import formhp_side_mem as sm

        sm.invalidate("give-back empty_cache (side)")
    except Exception:  # noqa: BLE001
        pass
    t2 = time.perf_counter()
    resident = None
    if req.get("need_resident"):
        resident = cf.resident_cache_free_bytes(device=req.get("dev"), stream=req.get("stream"))
    gc1 = cf._host_general_cache()
    t3 = time.perf_counter()
    res = {"seq": req["t_post"], "t": time.monotonic(), "resident": resident, "gc1": gc1,
           "sync_ms": (t1 - t0) * 1e3, "empty_ms": (t2 - t1) * 1e3, "snap_ms": (t3 - t2) * 1e3, "why": req.get("why", ""),
           # §84: what the refresh below needs to re-read the two cheap values for the same request
           "dev": req.get("dev"), "stream": req.get("stream"), "need_resident": bool(req.get("need_resident")), "t_first": time.monotonic()}
    _S["side_ms"] += (t3 - t0) * 1e3
    if ev is not None:
        # formhp-handback-gate-1107: the GPU end of the forward the event was recorded behind = when ev.synchronize() returned (the honest start
        # of the return; the tick's time is earlier by the forward still running)
        res["t_gpu_end"] = time.monotonic() - (t3 - t1)
    _S["last_res"] = res
    return res


def refresh_on() -> bool:
    """§84 ``FLLIPER_FORMHP_HANDBACK_SIDE_REFRESH`` (default ON; 0 = a result is measured once, as before)."""
    return str(os.environ.get("FLLIPER_FORMHP_HANDBACK_SIDE_REFRESH", "1") or "1").strip().lower() not in ("0", "false", "no", "off")


#: a pending request's result is re-measured for at most this long (a request nobody takes within it ends stale as before)
REFRESH_MAX_S = 15.0


def _refresh_tick() -> Optional[Dict[str, Any]]:
    """Side thread, nothing new requested: a result whose request is still pending (the scheduler has not reached its second phase yet) is measured
    AGAIN -- the general cache left and the resident free blocks, the two values the age rule protects -- so the result the next boundary applies is
    never older than one look (RELOOK_S).

    §84 (plan-1106 item 3 step 2, "Rückgabe 5,5-15,5 s"; 230ed post -> give-back): the side
    thread answers in tens of ms, but the scheduler's boundaries are ~3 s apart since the C++ RUN (§69, 19 rounds per RUN) and a result is applied at
    a boundary: every result was older than MAX_AGE_S (0.5 s) at the next one -- stale, posted again, stale, posted again, stale -> ``starved()``
    -> the block on the round path after THREE boundaries (~10 s; 11 of 42 give-backs of that boot ran inline). The empty_cache (the device sync)
    stays done; only the two cheap readings repeat, on the side thread (design rules §3c: nothing moves to the round path). The age rule stays
    as the safety net (a result applied and not taken within MAX_AGE_S is still dropped)."""
    if not refresh_on():
        return None
    pend, r0 = _S["pending"], _S.get("last_res")
    if pend is None or r0 is None or r0.get("seq") != pend.get("t_post"):
        return None
    now = time.monotonic()
    if now - float(r0.get("t_first", now)) > REFRESH_MAX_S:
        return None
    try:
        from flliper.srt import formhp_pdconc as _pdc

        _S["deferred"] = True   # formhp-a2-review-1108: a refresh held beside a side read waits for the read's end too (flag first)
        if _pdc.side_read_active():
            return None
        _S["deferred"] = False
    except Exception:  # noqa: BLE001 -- no pdconc: no side read
        _S["deferred"] = False
    from flliper.srt import formhp_chunk_fit as cf

    t0 = time.perf_counter()
    res = dict(r0)
    res["gc1"] = cf._host_general_cache()
    if r0.get("need_resident"):
        res["resident"] = cf.resident_cache_free_bytes(device=r0.get("dev"), stream=r0.get("stream"))
    res["t"] = time.monotonic()
    res["snap_ms"] = (time.perf_counter() - t0) * 1e3
    _S["refreshed"] = int(_S.get("refreshed", 0)) + 1
    _S["side_ms"] += res["snap_ms"]
    _S["last_res"] = res
    _DONE.set()
    return res


def _on_result(res: Any) -> None:
    """Side thread, AFTER the result is in the job's box: wake a safe point that waits for it (:func:`wait_result`) and flag the first result of a
    request for the RUN's pause (formhp-handback-gate-1107; never raises). A re-measured result of the same request wakes only."""
    _DONE.set()
    try:
        if _S.get("notified") == res.get("seq"):
            return
        _S["notified"] = res.get("seq")
        import sys

        ke = sys.modules.get("flliper.srt.formhp_kv_elastic")
        ex = ke.installed() if ke is not None else None
        if ex is not None and hasattr(ex, "request_safe_point"):
            ex.request_safe_point("handback-side result")
    except Exception:  # noqa: BLE001 -- the next safe point finds it as before
        pass


def pending_post() -> Any:
    """The id (``t_post``) of the pending request, None = none pending."""
    pr = _S["pending"]
    return None if pr is None else pr.get("t_post")


def result_for_pending() -> bool:
    """A result for THE PENDING request waits in the hand-over slot (a left-over result of an older request -- a refresh racing ``take()``, a rest
    after ``starved()`` -- is none: it must not keep a safe point 'ready' for ever). No result yet: the ask itself demands one (formhp-a2-handback-ec-1108)."""
    pp = pending_post()
    if pp is None:
        return False
    if result_seq() == pp:
        return True
    _demand()
    return False


def result_seq() -> Any:
    """The request id of the result waiting in the hand-over slot (None = none): the state a safe point derives its readiness from."""
    try:
        return _RES[0].get("seq")
    except IndexError:
        return None


def wait_result(timeout_s: float) -> bool:
    """formhp-handback-gate-1107 (scheduler thread, at a safe point -- no round in flight): wait for the pending request's result and hand it over
    (the round side's ``apply_ready``, O(us)); True = it is there for :func:`take`. Parks on the side thread's event, which the side thread sets AFTER
    the result is in the job's box (``_on_result``) -- no poll, no cap. ``timeout_s`` 0 = look once. False = no request pending / the job is off /
    out of time."""
    if _S["pending"] is None:
        return bool(_RES)
    _demand()   # formhp-a2-handback-ec-1108: THIS ask is the event the re-look waits for (events form; the old form covered it by its period)
    end = time.monotonic() + max(0.0, float(timeout_s))
    rs = _rs()
    while True:
        if not available():
            _S["pending"] = None   # no side worker answers it any more: room() takes the block on the round path (as without the side form)
            return bool(_RES)
        _DONE.clear()
        try:
            rs.apply_ready()
        except Exception:  # noqa: BLE001 -- the job named its own failure
            pass
        if _RES:
            return True
        rem = end - time.monotonic()
        if rem <= 0.0:
            return False
        _DONE.wait(rem)


def _apply(res: Any) -> None:
    """Round boundary: the result into the room's slot (one store)."""
    if res is not None:
        _RES.append(res)


def take() -> Optional[Dict[str, Any]]:
    """Phase 2 (round path, O(1)): the result of the pending request, or None (not there yet). A result measured before a later VMM change
    or older than MAX_AGE_S is dropped (``stale``) and the pending request ends -- the caller posts again."""
    try:
        res = _RES.popleft()
    except IndexError:
        _demand()   # boundary ask without a result yet: the side thread re-looks on this event (formhp-a2-handback-ec-1108)
        return None
    req = _S["pending"]
    _S["pending"] = None
    _S["last_res"] = None
    if req is None or res.get("seq") != req.get("t_post") or time.monotonic() - res["t"] > MAX_AGE_S:
        _S["stale"] += 1
        _S["stale_run"] += 1
        return None
    _S["applied"] += 1
    _S["stale_run"] = 0
    try:  # formhp-handback-gate-1107: the GPU end of the last prefill forward -> the open hand-back (return_gpu_ms, GATE timestamps)
        import sys

        _ke = sys.modules.get("flliper.srt.formhp_kv_elastic")
        _ex = _ke.installed() if _ke is not None else None
        _hb = getattr(_ex, "_handback", None) if _ex is not None else None
        if isinstance(_hb, dict) and res.get("t_gpu_end") is not None and _hb.get("t_gpu_end") is None:
            _hb["t_gpu_end"] = float(res["t_gpu_end"])
            _hb["t_side_take"] = time.monotonic()
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    # §84 FEATURE-EFFECT handback-side: post -> take = how long the give-back waited for its second phase (Soll: one boundary, not three)
    delay_ms = (time.monotonic() - float(req.get("t_post", time.monotonic()))) * 1e3
    _S["delay_ms_sum"] += delay_ms
    _S["delay_ms_max"] = max(_S["delay_ms_max"], delay_ms)
    try:
        from flliper.srt import feature_effect as fe

        fe.observe(FE_NAME, float(delay_ms), key="post_to_take_ms")
        if _S["applied"] <= 3 or _S["applied"] % 32 == 0:
            logger.info("%s TAKE: post -> take %.0f ms (side sync %.1f + empty %.1f ms; the result was re-measured %d time(s) while it waited, age at take "
                        "%.0f ms); applied=%d stale=%d refreshed=%d (§84 side refresh; FLLIPER_FORMHP_HANDBACK_SIDE_REFRESH=0 = measured once)",
                        MARK, delay_ms, float(res.get("sync_ms", 0.0)), float(res.get("empty_ms", 0.0)), int(_S["refreshed"]),
                        (time.monotonic() - res["t"]) * 1e3, _S["applied"], _S["stale"], _S["refreshed"])
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    return res


def starved() -> bool:
    """Three results in a row came too late (the boundaries were further apart than MAX_AGE_S): the caller runs the block on the round
    path once (as before) and the side form again afterwards."""
    if _S["stale_run"] >= 3:
        _S["stale_run"] = 0
        _S["pending"] = None
        _REQ.clear()
        return True
    return False


#: formhp-a2-handback-ec-1108: baselines of the wake/kick counters for the FEATURE-EFFECT window (per-window deltas)
_EC_WIN: Dict[str, float] = {}


def _ec_verdict(f: Any, win_s: float):
    """formhp-a2-handback-ec-1108 Wirkungszeile (side_mem's events fields): the handback-ec job's
    wakes/min in the window, the kicks that drove them, and the mode. Compare with a boot of the old form (period 50 ms = >= 1200 wakes/min
    of the side worker while the job lives)."""
    c = f.counters
    per_min = 60.0 / max(1e-9, float(win_s))
    wakes = float(c.get("ec_wakes", 0.0))
    posts = float(c.get("ec_posted", 0.0))
    ask = float(c.get("ec_kick_ask", 0.0))
    rend = float(c.get("ec_kick_readend", 0.0))
    defer = float(c.get("ec_defer", 0.0))
    kicks = posts + ask + rend
    asks = float(c.get("ec_asks", 0.0))
    extra = (f"wakes_per_min={wakes * per_min:.1f} kicks=post:{int(posts)},ask:{int(ask)},readend:{int(rend)} asks={int(asks)} defer={int(defer)} "
             f"events={'on' if events_on() else 'off (period %.0f ms)' % (RELOOK_S * 1e3)}")
    if wakes > kicks + 2.0:
        return "IMPL_GAP", f"{int(wakes)} job wakes against {int(kicks)} kicks in the window -- something still drives a cadence", extra
    return "OK", f"{wakes * per_min:.0f} handback-ec wakes/min, each on a kick (post / ask / read-end)", extra


def note_path_ms(ms: float) -> None:
    """FEATURE-EFFECT: the round-path ms of the hand-back block (phase 1 or phase 2 here, the whole block on the old path)."""
    try:
        from flliper.srt import feature_effect as fe

        try:
            fe.register(FE_NAME, "path_ms", TARGET_MS, 0.0, cost="one event record per give-back",
                        physics_src="the round path only records an event; the device sync belongs to the side thread",
                        verdict_fn=_ec_verdict)
        except TypeError:  # an older register without verdict_fn: the default verdict stays
            fe.register(FE_NAME, "path_ms", TARGET_MS, 0.0)
        fe.observe(FE_NAME, float(ms))
        for k in ("posted", "applied", "stale", "side_waits"):
            fe.count(FE_NAME, k, 0.0)
        # formhp-a2-handback-ec-1108: wakes/kicks of THIS window as deltas since the last mirror (the window sums them; wakes_per_min reads that)
        for k in ("posted", "kick_ask", "kick_readend", "defer", "wakes", "asks"):
            cur = float(_S.get(k, 0) or 0)
            d = cur - _EC_WIN.get(k, 0.0)
            if d > 0:
                fe.count(FE_NAME, "ec_" + k, d)
                _EC_WIN[k] = cur
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def stats() -> Dict[str, Any]:
    d = dict(_S)
    d["pending"] = _S["pending"] is not None
    d["last_res"] = None
    d["delay_ms_mean"] = _S["delay_ms_sum"] / max(1, int(_S["applied"]))
    return d


def reset_for_tests() -> None:
    global _on
    _on = None
    _AVAIL_WARNED[0] = False
    _REQ.clear()
    _RES.clear()
    _DONE.clear()
    _S.update(pending=None, notified=None, registered=False, said=False, posted=0, applied=0, stale=0, side_ms=0.0, side_waits=0, stale_run=0, refreshed=0, delay_ms_sum=0.0, delay_ms_max=0.0, last_res=None, wakes=0, kick_ask=0, kick_readend=0, defer=0, deferred=False, ev=False, ask_out=False, asks=0)
    _EC_WIN.clear()
