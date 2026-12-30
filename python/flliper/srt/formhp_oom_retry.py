# SPDX-License-Identifier: Apache-2.0
"""§78 (crash 230ee): a CUDA OOM in a prefill pass's own allocation must not kill the rank when the room is on its way back.

230ee: ``torch.OutOfMemoryError ... Tried to allocate 206 MiB ... 119 MiB is free`` in ``formhp_kvstream.LayerStream.gather_rows`` (the per-call staging after
the persistent stage buffer's allocation had failed too) -> scheduler exception -> RANK-DEATH. The hand-back / chunk-room give-back of the same second returns
room to the driver from side threads (``empty_cache ON THE SIDE THREAD``, the fill thread's batches); the allocation that lost the race did not wait for it.

:func:`alloc` runs an allocation ``fn``; on an OOM it reports a CAUGHT OOM to the VRAM ledger (``formhp_vram_ledger.oom_caught``: the OOM-step of the ledger's rule
stays, it is rescinded only by its own 60-s grace), hands this process's cached segments back (``torch.cuda.empty_cache``) and polls the driver-free bytes until
the request fits, retrying ``fn`` each time it could, for at most ``budget_s()`` -- a quarter of the peer deadline (``formhp_exchange.PEER_DEADLINE_S``: the peers
wait for this host's next window; the host never holds them longer than that), 0 = off (``FLLIPER_FORMHP_OOM_RETRY_S``). Out of budget: the ORIGINAL exception is
raised (the wall stands), counted ``failed``. Counters ``oom_retry=caught/recovered/failed`` ride :func:`stats_text`; the first and every 16th event log
``FORMHP-OOM-RETRY``. Bit-identical: only the time of the allocation moves."""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Callable, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-OOM-RETRY"
STATS: Dict[str, float] = {"caught": 0, "recovered": 0, "failed": 0, "wait_ms": 0.0, "off": 0, "capture_skipped": 0, "route_noop": 0,
                           "exact_fallback": 0, "unrouted_skipped": 0}
POLL_S = 0.002
#: §87 (review of §85): under an active pool route (the kept pass pool) ``empty_cache`` frees nothing -- torch releases the general cache only when
#: ``captures_underway`` is empty (CUDACachingAllocator.cpp release_cached_blocks; ``_cuda_beginAllocateCurrentStreamToPool`` fills it) -- so the only room that
#: can come back is what a side thread returns to the driver: a short wait, not a quarter of the peer deadline (75 s on the scheduler thread)
ROUTE_BUDGET_S = 0.25
_ON_SAID = [False]


def route_budget_s() -> float:
    raw = (os.environ.get("FLLIPER_FORMHP_OOM_RETRY_ROUTE_S", "") or "").strip()
    if raw:
        try:
            return max(0.0, float(raw))
        except ValueError:
            pass
    return ROUTE_BUDGET_S


def ctx_budget_s() -> float:
    """§92: the wait of a context-buffer OOM outside the route (empty_cache works there): ``FLLIPER_FORMHP_OOM_RETRY_CTX_S`` (2.0 s) -- never the quarter of the peer deadline."""
    raw = (os.environ.get("FLLIPER_FORMHP_OOM_RETRY_CTX_S", "") or "").strip()
    if raw:
        try:
            return max(0.0, float(raw))
        except ValueError:
            pass
    return 2.0


def say_on() -> None:
    """The ON line, once per process (first CHUNK-FIT decision): the §78 / §85 / §87 retry and what it does under a route."""
    if _ON_SAID[0]:
        return
    _ON_SAID[0] = True
    try:
        logger.info("%s ON=%d budget_s=%.2f route_budget_s=%.2f (§87: a context-buffer OOM is retried only inside a routed pass and never while capturing; "
                    "exact bytes first; under a route empty_cache is a no-op so the wait is short; the cause is attacked before the pass: FORMHP-PFPOOL "
                    "ctx_empty). Effect: FEATURE-EFFECT name=oom-retry", MARK, 1 if budget_s() > 0 else 0, budget_s(), route_budget_s())
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _capturing() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001
        return False


FE_NAME = "oom-retry"


def _fe_verdict(f, win_s):
    from flliper.srt import feature_effect as fe

    c = f.counters
    rec, fail = int(c.get("recovered", 0)), int(c.get("failed", 0))
    extra = (f"recovered={rec} failed={fail} capture_skipped={int(c.get('capture_skipped', 0))} unrouted_skipped={int(c.get('unrouted_skipped', 0))} "
             f"route_noop={int(c.get('route_noop', 0))} exact_fallback={int(c.get('exact_fallback', 0))} route_exit={int(c.get('route_exit', 0))} "
             f"route_exit_failed={int(c.get('route_exit_failed', 0))} stage1_ok={int(c.get('stage1_ok', 0))} stage1_fail={int(c.get('stage1_fail', 0))} "
             f"stage2_slot_ok={int(c.get('stage2_slot_ok', 0))} stage2_none={int(c.get('stage2_none', 0))} stage3={int(c.get('stage3', 0))}")
    if fail and not rec:
        return "IMPL_GAP", f"{fail} caught OOMs, none recovered: the room did not come back in the route budget", extra
    if fail:
        return "IMPL_GAP", f"{fail} of {rec + fail} caught OOMs did not recover", extra
    return "OK", f"{rec} caught OOMs recovered, none failed", extra


def _fe(kind: str, wait_ms: Optional[float] = None) -> None:
    try:
        from flliper.srt import feature_effect as fe

        fe.register(FE_NAME, "wait_ms_per_caught_oom", ROUTE_BUDGET_S * 1e3, None, cost="scheduler-thread time waiting for room after a context-buffer OOM",
                    physics_src="unknown(the allocator decides)", verdict_fn=_fe_verdict)
        fe.count(FE_NAME, kind)
        if wait_ms is not None:
            fe.observe(FE_NAME, float(wait_ms))
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def budget_s() -> float:
    """Seconds an OOM'd allocation may wait for room: ``FLLIPER_FORMHP_OOM_RETRY_S`` if set, else a quarter of the peer deadline."""
    raw = (os.environ.get("FLLIPER_FORMHP_OOM_RETRY_S", "") or "").strip()
    if raw:
        try:
            return max(0.0, float(raw))
        except ValueError:
            pass
    try:
        from flliper.srt.layers.moe import formhp_exchange as _fx

        return max(0.0, float(_fx.PEER_DEADLINE_S) / 4.0)
    except Exception:  # noqa: BLE001 -- no exchange module (bare context)
        return 2.5


def _is_oom(exc: BaseException) -> bool:
    try:
        from flliper.srt import formhp_vram_ledger as _fvl

        return bool(_fvl.is_oom(exc))
    except Exception:  # noqa: BLE001
        return "out of memory" in str(exc).lower()


def route_exit_on() -> bool:
    """§98 ``FLLIPER_FORMHP_OOM_ROUTE_EXIT`` (default ON): a routed allocation the pass pool cannot serve gets one attempt outside the route before the wait."""
    return str(os.environ.get("FLLIPER_FORMHP_OOM_ROUTE_EXIT", "1")).strip().lower() not in ("0", "false", "no", "off")


def _routes_here() -> bool:
    try:
        from flliper.srt import formhp_pfpool as _pp

        return bool(_pp.routes_here()) and not bool(_pp._PASS.get("suspended"))   # a suspended route (the context buffer's outside allocation) is no route
    except Exception:  # noqa: BLE001 -- no pass pool module: not routed
        return False


def _try_outside_route(fn: Callable[[], Any], what: str, nbytes: int) -> "tuple[bool, Any]":
    """``(True, value)`` when ``fn()`` succeeded with the pass's stream route suspended (``formhp_pfpool._outside_route``: the block comes from the general pool); ``(False, None)``
    when the route could not be suspended or the allocation lost outside as well (the caller goes on with its wait)."""
    try:
        from flliper.srt import formhp_pfpool as _pp

        with _pp._outside_route() as ok:
            if not ok:
                return False, None
            try:
                out = fn()
            except BaseException as exc:  # noqa: BLE001 -- only an OOM is handled
                if not _is_oom(exc):
                    raise
                STATS["route_exit_failed"] = STATS.get("route_exit_failed", 0) + 1
                _fe("route_exit_failed")
                return False, None
    except BaseException as exc:  # noqa: BLE001
        if _is_oom(exc):
            return False, None
        raise
    STATS["route_exit"] = STATS.get("route_exit", 0) + 1
    _fe("route_exit")
    n = int(STATS["route_exit"])
    if n == 1 or n % 16 == 0:
        logger.warning("%s ROUTE-EXIT what=%s need_mib=%.0f: the pass pool had no block, the allocation came from the general pool (n=%d; §98: not an OOM step, the rank lives)",
                       MARK, what, nbytes / 2**20, n)
    return True, out


def _driver_free(device: Any) -> Optional[int]:
    try:
        import torch

        return int(torch.cuda.mem_get_info(device)[0])
    except Exception:  # noqa: BLE001
        return None


def alloc_text() -> str:
    """The allocator's own figures at an OOM (MiB): allocated, reserved, the free blocks pinned inside segments that hold live blocks (``inactive_split`` -- a request
    larger than the biggest of them cannot use them), active in private pools / the retries the allocator itself already made. Named so the next OOM shows WHAT
    held the card (230ee had only the exception text). Never raises."""
    try:
        import torch

        st = torch.cuda.memory_stats()
        mib = lambda k: int(st.get(k, 0)) // 2**20  # noqa: E731
        return (f"allocator[allocated={mib('allocated_bytes.all.current')} reserved={mib('reserved_bytes.all.current')} "
                f"inactive_split={mib('inactive_split_bytes.all.current')} max_allocated={mib('allocated_bytes.all.peak')} "
                f"alloc_retries={int(st.get('num_alloc_retries', 0))} ooms={int(st.get('num_ooms', 0))} MiB]")
    except Exception:  # noqa: BLE001
        return "allocator[-]"


def _empty() -> None:
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def alloc(fn: Callable[[], Any], nbytes: int, what: str, device: Any = None, *, budget: Optional[float] = None, free_fn: Optional[Callable[[Any], Optional[int]]] = None,
          empty_fn: Optional[Callable[[], None]] = None, sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic,
          first_exc: Optional[BaseException] = None, route_active: bool = False, capturing_fn: Optional[Callable[[], bool]] = None) -> Any:
    """``fn()`` (an allocation of ``nbytes``); on an OOM wait up to the budget for room and retry; the original exception when the room does not come.

    §87: ``first_exc`` = the OOM the caller already caught from its own first attempt (``fn`` is then NOT called a second time at once: one OOM was counted
    twice by the allocator's observer and used up OOM_MAX_DUMPS); ``route_active`` = the allocation lands in a pool route (empty_cache cannot free the general
    cache then: it is skipped, named, and the wait is the short ``route_budget_s``); a stream in CUDA graph capture is never touched (cudaFree / the sync
    would invalidate the capture): the original OOM at once."""
    if first_exc is None:
        try:
            return fn()
        except BaseException as exc:  # noqa: BLE001 -- only an OOM is handled; the rest re-raises at once
            if not _is_oom(exc):
                raise
            first = exc
    else:
        first = first_exc
    if (capturing_fn or _capturing)():
        STATS["capture_skipped"] += 1
        _fe("capture_skipped")
        raise first
    if not route_active:
        route_active = _routes_here()    # §98: a caller that did not say (gather_rows, the stage buffers) is routed all the same while a pass stands
    if route_active and route_exit_on():
        # §98 (vram-budget-5090-1106.md Fix 4; 230ej "serves general=True kept=False": the kept pass pool had no block, the general pool a 426 MiB one, and a routed
        # allocation goes to cudaMalloc, never to the general pool): ONE attempt outside the route -- the pool of the pass cannot serve it, the general pool's free block can,
        # and a cudaMalloc that still fails there flushes the general cache itself. Not an OOM step (the allocation lived); the old wait stays when this fails too.
        ok, out = _try_outside_route(fn, what, nbytes)
        if ok:
            return out
    b = budget_s() if budget is None else float(budget)
    if route_active and budget is None:
        b = min(b, route_budget_s())
    if b <= 0.0:
        STATS["off"] += 1
        raise first
    STATS["caught"] += 1
    n = int(STATS["caught"])
    try:
        from flliper.srt import formhp_vram_ledger as _fvl

        _fvl.oom_caught(f"FORMHP-OOM-RETRY {what}", first)
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    free_of = free_fn or _driver_free
    if n == 1 or n % 16 == 0:   # the allocator's figures BEFORE the cache goes back: what held the card when the request lost (230ee had only the exception text)
        _f = free_of(device)
        logger.warning("%s CAUGHT what=%s need_mib=%.0f free_mib=%s budget_s=%.2f route=%s %s %s (n=%d; the allocation waits for the room coming back, then retries)",
                       MARK, what, nbytes / 2**20, "-" if _f is None else f"{_f / 2**20:.0f}", b,
                       "active(empty_cache is a no-op: torch frees the general cache only with no captures_underway)" if route_active else "none",
                       alloc_text(), stats_text(), n)
    if route_active:
        STATS["route_noop"] += 1
        _fe("route_noop")
    else:
        (empty_fn or _empty)()
    t0 = clock()
    free0 = free_of(device)
    last = first
    attempts = 0
    while True:
        free = free_of(device)
        if free is None or free >= int(nbytes):
            attempts += 1
            try:
                out = fn()
            except BaseException as exc2:  # noqa: BLE001
                if not _is_oom(exc2):
                    raise
                last = exc2
            else:
                ms = (clock() - t0) * 1e3
                STATS["recovered"] += 1
                STATS["wait_ms"] += ms
                _fe("recovered", ms)
                if n == 1 or n % 16 == 0:
                    logger.warning("%s RECOVERED what=%s need_mib=%.0f free_mib=%s->%s waited_ms=%.1f attempts=%d %s (the allocation lost the race with the room "
                                   "coming back; the rank lives)", MARK, what, nbytes / 2**20, "-" if free0 is None else f"{free0 / 2**20:.0f}",
                                   "-" if free is None else f"{free / 2**20:.0f}", ms, attempts, stats_text())
                return out
        if clock() - t0 >= b:
            break
        sleep(POLL_S)
    ms = (clock() - t0) * 1e3
    STATS["failed"] += 1
    STATS["wait_ms"] += ms
    _fe("failed", ms)
    logger.error("%s FAILED what=%s need_mib=%.0f free_mib=%s waited_ms=%.1f of budget %.2f s attempts=%d route=%s %s %s (the room did not come back in time: the "
                 "original OOM stands)", MARK, what, nbytes / 2**20, "-" if free_of(device) is None else f"{(free_of(device) or 0) / 2**20:.0f}", ms, b, attempts,
                 "active" if route_active else "none", stats_text(), alloc_text())
    raise last


# -- oomfix-1109 F4: the staged retry of the device collect's landing buffer ----------------------------------------------------------------------
_STAGE_KEYS = ("stage1_ok", "stage1_fail", "stage2_slot_ok", "stage2_none", "stage3")
def _card_of(device: Any) -> str:
    try:
        import torch

        if device is None:
            return str(torch.cuda.current_device()) if torch.cuda.is_available() else "-"
        idx = torch.device(device).index
        return "-" if idx is None else str(idx)
    except Exception:  # noqa: BLE001
        return "-"


def _poll_pendfree() -> int:
    """Hand back the payloads PendFree holds whose events every stream passed (``query``, never a wait). Bytes freed."""
    try:
        from flliper.srt import formhp_pendfree as _pf

        return int(_pf.get().poll())
    except Exception:  # noqa: BLE001
        return 0


def _stage_attempt(fn: Callable[[], Any], poll_fn: Callable[[], Any], empty_fn: Callable[[], None], outside_fn: Optional[Callable[[], Any]]) -> "Tuple[bool, Any, bool, int]":
    """One attempt INSIDE an interruption of the pass route: (ok, value | the OOM, route_exited, pendfree_freed_bytes). Poll first (the blocks PendFree gives back
    become cached blocks), then ``empty_cache`` (it flushes the general cache only while ``captures_underway`` is empty -- i.e. only now), then ``fn`` once."""
    if outside_fn is None:
        from flliper.srt import formhp_pfpool as _pp

        outside_fn = lambda: _pp._outside_route(any_stream=True)  # noqa: E731
    exited = False
    freed = 0
    with outside_fn() as ok:
        exited = bool(ok)
        freed = int(poll_fn() or 0)
        empty_fn()
        try:
            return True, fn(), exited, freed
        except BaseException as exc:  # noqa: BLE001 -- only an OOM is handled
            if not _is_oom(exc):
                raise
            return False, exc, exited, freed


def alloc_staged(fn: Callable[[], Any], nbytes: int, what: str, device: Any = None, *, fallback_fn: Optional[Callable[[], Any]] = None,
                 poll_fn: Optional[Callable[[], Any]] = None, empty_fn: Optional[Callable[[], None]] = None,
                 outside_fn: Optional[Callable[[], Any]] = None) -> Any:
    """``fn()`` (an allocation of ``nbytes``, e.g. the device collect's landing ``rows.clone()``); on an OOM, up to THREE stages -- each at most once, no waiting:

    1. interrupt the standing pass route (``formhp_pfpool._outside_route(any_stream=True)``: from the seat chain's stream too -- :func:`alloc` only broke the route
       when the allocation's own stream was the routed one), poll PendFree, ``empty_cache``, retry. (Torch parks frees and does not flush the general cache while the
       pass pool stands in ``captures_underway``; empty again for the moment of the interruption, the parked blocks come back at the next malloc.)
    2. ``fallback_fn()``: the caller's pre-booked emergency (the device collect's per-seat landing slot: the landing WITHOUT any allocation). No new allocation attempt, no
       hook, no waiting (the caller runs on the scheduler thread; the household's events run on that thread too). ``fallback_fn`` answers None when it cannot land: named
       ``via=none``. Not given: ``via=none``.
    3. the ORIGINAL OOM.

    Every stage logs one ``FORMHP-OOM-RETRY`` line (card, MiB, stage, ok) and counts into STATS / FEATURE-EFFECT ``oom-retry``; the ledger sees a CAUGHT OOM (never an OOM
    step). Never while capturing (cudaFree would invalidate the capture); ``FLLIPER_FORMHP_OOM_RETRY_S=0`` = the plain allocation (the retry off)."""
    try:
        return fn()
    except BaseException as exc:  # noqa: BLE001 -- only an OOM is handled; the rest re-raises at once
        if not _is_oom(exc):
            raise
        first = exc
    if _capturing():
        STATS["capture_skipped"] += 1
        _fe("capture_skipped")
        raise first
    if budget_s() <= 0.0:
        STATS["off"] += 1
        raise first
    STATS["caught"] += 1
    t0 = time.monotonic()
    try:
        from flliper.srt import formhp_vram_ledger as _fvl

        _fvl.oom_caught(f"FORMHP-OOM-RETRY {what}", first)
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    card = _card_of(device)
    mib = nbytes / 2**20
    poll = poll_fn or _poll_pendfree
    empty = empty_fn or _empty

    def done(out: Any) -> Any:
        ms = (time.monotonic() - t0) * 1e3
        STATS["recovered"] += 1
        STATS["wait_ms"] += ms
        _fe("recovered", ms)
        return out

    # stage 1: interrupt the route, poll PendFree, empty the cache, once more
    ok, val, exited, freed = _stage_attempt(fn, poll, empty, outside_fn)
    if exited:
        STATS["route_exit"] = STATS.get("route_exit", 0) + 1
        _fe("route_exit")
    k1 = "stage1_ok" if ok else "stage1_fail"
    STATS[k1] = STATS.get(k1, 0) + 1
    _fe(k1)
    logger.warning("%s STAGE what=%s card=%s need_mib=%.0f stage=1 (route-exit + pendfree poll + empty_cache) ok=%d route=%s pendfree_freed_mib=%.0f %s %s",
                   MARK, what, card, mib, 1 if ok else 0, "exited" if exited else "none", freed / 2**20, alloc_text(), stats_text())
    if ok:
        return done(val)
    # stage 2: the caller's pre-booked emergency landing (no allocation)
    out2 = None
    if fallback_fn is not None:
        try:
            out2 = fallback_fn()
        except BaseException as exc:  # noqa: BLE001 -- a fallback bug never replaces the original OOM
            logger.error("%s STAGE what=%s card=%s: the stage-2 fallback raised %s: %s (the original OOM stands)", MARK, what, card, type(exc).__name__, exc)
            out2 = None
    if out2 is not None:
        STATS["stage2_slot_ok"] = STATS.get("stage2_slot_ok", 0) + 1
        _fe("stage2_slot_ok")
        logger.warning("%s STAGE what=%s card=%s need_mib=%.0f stage=2 (the seat's pre-booked landing slot, no allocation) ok=1 via=slot %s", MARK, what, card, mib,
                       stats_text())
        return done(out2)
    STATS["stage2_none"] = STATS.get("stage2_none", 0) + 1
    _fe("stage2_none")
    logger.warning("%s STAGE what=%s card=%s need_mib=%.0f stage=2 ok=0 via=none (%s) %s", MARK, what, card, mib,
                   "the fallback could not land" if fallback_fn is not None else "no fallback given", stats_text())
    # stage 3: the original exception
    ms = (time.monotonic() - t0) * 1e3
    STATS["failed"] += 1
    STATS["stage3"] = STATS.get("stage3", 0) + 1
    STATS["wait_ms"] += ms
    _fe("failed", ms)
    _fe("stage3")
    logger.error("%s STAGE what=%s card=%s need_mib=%.0f stage=3 ok=0 (stage 1 and 2 lost: the original OOM stands) %s %s", MARK, what, card, mib, alloc_text(), stats_text())
    raise first


def stats_text() -> str:
    return f"oom_retry={int(STATS['caught'])}/{int(STATS['recovered'])}/{int(STATS['failed'])} route_exit={int(STATS.get('route_exit', 0))}"


def reset_for_tests() -> None:
    STATS.update(caught=0, recovered=0, failed=0, wait_ms=0.0, off=0, capture_skipped=0, route_noop=0, exact_fallback=0, unrouted_skipped=0)
    STATS.pop("exact_immediate", None)
    STATS.pop("route_exit", None)
    STATS.pop("route_exit_failed", None)
    for k in _STAGE_KEYS:
        STATS.pop(k, None)
    _ON_SAID[0] = False
