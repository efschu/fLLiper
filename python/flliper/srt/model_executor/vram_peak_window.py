"""PDFLIP-VRAM-PEAK: the allocator peak of EVERY P chunk, D round window and flip leg (fnFL2 H55).

What existed before and why it is not enough. ``[vram-peak]`` and
``PDFLIP-GRAPH-POOL`` read ``max_memory_allocated`` as the peak SINCE THE POOLS
(one reset at ``after pools``) and print only on a new high-water of
>= 0.25 GiB. So the planner's chunk transient (3697 MiB on PP0) is the worst
chunk of all boots it was measured on, and no line says which chunk, how the
chunks differ, or what ``reserved`` did. The per-forward tracker
(``forward_peak.py``) is off unless ``FLLIPER_FORWARD_PEAK_PATH`` is set and
writes a JSON file at exit, not a timed line.

This module closes ONE window at a time and prints it:

    PDFLIP-VRAM-PEAK rank=0 phase=chunk rows=16384 n=1 t0_unix_ms=.. t_unix_ms=..
      window_ms=.. peak_allocated_mib=.. peak_reserved_mib=.. start_allocated_mib=..
      transient_mib=.. allocated_mib=.. reserved_mib=.. card_free_start_mib=..
      card_free_mib=.. card_total_mib=.. alloc_retries=.. ooms=.. alloc_retries_total=..

``alloc_retries`` / ``ooms`` (H59): the window's delta of the caching
allocator's cumulative ``num_alloc_retries`` / ``num_ooms`` -- ``na`` for the
first window (no start reading) or a backend without the counters.

* ``phase=chunk`` -- every extend forward of the target runner (P: one line
  per chunk; D: its extend after a flip).
* ``phase=round`` -- decode/verify forwards, ``n`` of them per line
  (``FLLIPER_PDFLIP_VRAM_PEAK_ROUNDS``, default 64, or 5 s, whichever first).
* ``phase=flip leg=release|resume`` -- one flip RPC on this rank, both groups.
  Before the leg the open window is closed as ``phase=round`` (if it holds
  rounds) or ``phase=idle``.

A window runs from the previous record to this one (``t0_unix_ms`` ..
``t_unix_ms``, wall clock in ms so the NVML probe ``pdflip/tools/vram_hires.py``
can lay it on its 5-ms trace). ``transient_mib = peak_allocated -
start_allocated``: what the window added on top of what was allocated when it
opened (the planner's ``peak - allocated``).

COST. One ``memory_stats()`` read, one ``reset_peak_memory_stats()`` (host-side
counter re-base, no device sync) and one ``cudaMemGetInfo`` (driver call, no
sync) per record. Per decode round only a counter increment and a clock read.
The allocator peak is exact for torch allocations even though the forward is
asynchronous: the caching allocator books every block at launch time on the
host, which is the order the peak is taken over.

THE CUMULATIVE PEAK STAYS WHAT IT WAS. Re-basing the counter per window would
silently turn ``[vram-peak]``'s and ``PDFLIP-GRAPH-POOL``'s ``peak_mib`` ("since
the pools", read by ``planner.graph_pool_ledger`` and the KARTE) into "since
the last window". So every re-base first folds the counter into a shadow, and
those two readers take ``cum_peak_allocated()`` = max(shadow, counter). The
``after pools`` reset clears the shadow with the counter.

WHAT IT CANNOT SEE. Memory outside torch's caching allocator (CUDA context,
NCCL, TMS-unmapped tag regions, cuMemMap'd arenas) and anything that happens
between two driver reads. ``card_free_*`` are the two boundary reads of the
window, not its minimum; the minimum is the NVML probe's job.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

MARKER = "PDFLIP-VRAM-PEAK"
MIB = float(1 << 20)
#: A round window closes after this many seconds even with fewer rounds.
ROUND_WINDOW_MAX_S = 5.0

_STATE: Dict[str, Any] = {
    "shadow_alloc": 0,       # folded allocator peak since the pools
    "shadow_reserved": 0,
    "t0": None,              # window start, unix seconds
    "start_alloc": None,     # allocated bytes at window start
    "free_start": None,      # card free bytes at window start
    "rounds": 0,
    "rank": None,
    # H59: the allocator's cumulative retry/OOM counters at window start
    # (``memory_stats()`` ``num_alloc_retries`` / ``num_ooms``; neither
    # ``reset_peak_memory_stats`` nor this module resets them)
    "retries0": None,
    "ooms0": None,
    # VRAM-Vertrag M2: the largest batch (seats n) a window saw -- an int
    # compare per forward, the window end hands it to pdflip/vram_actual
    "seats": 0,
}

#: H59: the two cumulative allocator counters the line reports as a delta per
#: window. ``num_alloc_retries`` counts ``release_cached_blocks`` + retry in
#: the caching allocator's malloc path (cudaMalloc failed at the card limit:
#: device sync, every unsplit cached block freed, allocation retried) --
#: fnFL2x166 PP0 lost ~0.6 s per 16k chunk to it in chunks 4-6, and fnFL2x164
#: died on the same path (the retry freed too little). ``num_ooms`` counts the
#: allocations that failed even after that.
RETRY_KEYS = ("num_alloc_retries", "num_ooms")


def _enabled() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_PDFLIP_VRAM_PEAK.get())
    except Exception:  # noqa: BLE001 -- an instrument never kills a forward
        return False


def _round_every() -> int:
    try:
        from flliper.srt.environ import envs

        return max(1, int(envs.FLLIPER_PDFLIP_VRAM_PEAK_ROUNDS.get()))
    except Exception:  # noqa: BLE001
        return 64


def _peaks(cuda):
    """(peak_alloc, peak_reserved, alloc_now, reserved_now) in bytes, one
    ``memory_stats()`` read."""
    return _stats(cuda)[:4]


def _stats(cuda):
    """``_peaks`` plus the cumulative ``num_alloc_retries`` / ``num_ooms``
    (``None`` when the backend does not report them) -- the same single
    ``memory_stats()`` read."""
    st = cuda.memory_stats()
    counters = tuple(
        (int(st[k]) if k in st and st[k] is not None else None) for k in RETRY_KEYS
    )
    return (
        int(st.get("allocated_bytes.all.peak", 0)),
        int(st.get("reserved_bytes.all.peak", 0)),
        int(st.get("allocated_bytes.all.current", 0)),
        int(st.get("reserved_bytes.all.current", 0)),
    ) + counters


def cum_peak_allocated(cuda) -> int:
    """The allocator peak since the pools, in bytes, across every window
    re-base this module made. Replaces a bare ``max_memory_allocated()``."""
    # UNIFY S7: the 27B fast read (FLLIPER_VRAM_PEAK_FAST_READ, ff3d9ccfc3)
    # reads the same allocator key without memory_stats()'s flatten.
    from flliper.srt.model_executor.vram_family_census import _max_allocated_bytes

    return max(int(_STATE["shadow_alloc"]), int(_max_allocated_bytes(cuda)))


def fold_and_rebase(cuda) -> int:
    """VISION-WEIGHTS (09.10.): a caller that opens its OWN peak window (the
    vision encode) folds the counter into the shadow first, so
    ``cum_peak_allocated`` keeps "since the pools"; returns the allocated
    bytes now (the window's start)."""
    pa, pr, a, _r = _peaks(cuda)
    _STATE["shadow_alloc"] = max(int(_STATE["shadow_alloc"]), pa)
    _STATE["shadow_reserved"] = max(int(_STATE["shadow_reserved"]), pr)
    cuda.reset_peak_memory_stats()
    return a


def fold_foreign_rebase(cuda) -> None:
    """formhp-w64-1103: another component re-bases the counter NOW (formhp_pfpool's pass-peak watch at a pool pass start): the counter's peaks go into
    the shadow (``cum_peak_allocated`` keeps "since the pools"), into the open window's carry (its close keeps the peak it had, as a decode turn's
    re-base does) and into an open turn's carry. Host counters, no device sync, no re-base here. Never raises."""
    try:
        pa, pr, _a, _r = _peaks(cuda)
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.debug("%s foreign re-base fold skipped: %s", MARKER, exc)
        return
    _STATE["shadow_alloc"] = max(int(_STATE["shadow_alloc"]), int(pa))
    _STATE["shadow_reserved"] = max(int(_STATE["shadow_reserved"]), int(pr))
    if _STATE.get("t0") is not None:
        _STATE["carry_alloc"] = max(int(_STATE.get("carry_alloc") or 0), int(pa))
        _STATE["carry_reserved"] = max(int(_STATE.get("carry_reserved") or 0), int(pr))
    sub = _STATE.get("sub")
    if sub is not None:
        sub["carry"] = max(int(sub.get("carry", 0) or 0), int(pa))


def open_extend_window(cuda, rank: int) -> bool:
    """LEND-COST A1 (21.10., review nf-rc30-tp0lend-review-1021): a target extend is about to run -- make the
    allocator peak counter start at the extend, so the extend's own peak is READ, never masked by the decode
    rounds since the last record. With rounds open (``FLLIPER_PDFLIP_VRAM_PEAK`` on) the round window is
    closed and printed NOW (it holds the decode rounds only; ``_close`` re-bases), and the forward-end hook
    then closes the extend as its own ``phase=chunk`` window -- before this, the forward end closed the round
    window FIRST, with the extend's peak inside it, and the chunk record held 0..5 ms and ``transient_mib=0``
    (rc30 D 1021_063252 TP0: 2202 of 2893 chunk records, review B1). Without open rounds, or with the
    instrument off, the counter is folded into the shadow and re-based (``cum_peak_allocated`` keeps "since
    the pools"). True when the counter now starts at the current allocation; False on a backend without a
    peak reset (the caller then keeps the inherited peak as the bound). Never raises."""
    try:
        if not callable(getattr(cuda, "reset_peak_memory_stats", None)):
            return False
        if _enabled() and int(_STATE["rounds"] or 0) > 0:
            return _close(cuda, int(rank), "round") is not None
        fold_and_rebase(cuda)
        return True
    except Exception as exc:  # noqa: BLE001 -- an instrument never kills a forward
        logger.debug("%s extend open skipped: %s", MARKER, exc)
        return False


def reset_since_pools() -> None:
    """``after pools`` re-based the counter: the shadow starts over with it,
    and the first window opens now."""
    _STATE["shadow_alloc"] = 0
    _STATE["shadow_reserved"] = 0
    _STATE["t0"] = None
    _STATE["start_alloc"] = None
    _STATE["free_start"] = None
    _STATE["rounds"] = 0
    _STATE["retries0"] = None
    _STATE["ooms0"] = None
    _STATE["gaps"] = []
    _STATE["head_gap"] = None
    _STATE["last_tick"] = None
    _STATE["open_tick"] = None
    _STATE.pop("sub", None)
    _STATE.pop("carry_alloc", None)
    _STATE.pop("carry_reserved", None)
    _STATE.pop("pass_dirty", None)
    _STATE.pop("foreign_before", None)
    _STATE.pop("last_clean", None)
    _STATE.pop("last_clean_val", None)
    _STATE.pop("dirty_min", None)
    _STATE.pop("starve_logged", None)


#: formhp-roundclean2-1102: fewer rounds in a closed window = not a decode-round measurement
#: formhp-roundforeign-1102: 8 -> 3. With foreign work now MARKED (note_foreign_work), a short window is no longer
#: primarily excluded by its length -- the mark names the disturber -- so the length gate only needs to catch the
#: still-unmarked remainder (a boot's first rounds). 3 rounds x ~20 ms decode carry a real round transient;
#: 1-2 rounds are dominated by whatever opened the window (the 230z2 case: ONE round, 2211 MiB).
#: The gate runs under the same switch as before: round_clean_on() only (FLLIPER_FORMHP_ROUND_CLEAN=0 -> no length gate).
ROUND_CLEAN_MIN_N = 3


def round_clean_on() -> bool:
    """formhp-roundclean-1102 ``FLLIPER_FORMHP_ROUND_CLEAN`` (default ON; 0 = only the close-time side-read check)."""
    import os

    raw = str(os.environ.get("FLLIPER_FORMHP_ROUND_CLEAN", "") or "").strip().lower()
    return True if not raw else raw not in ("0", "false", "off", "no")


#: review 40: mark only when the foreign work actually ALLOCATED -- fills into booked staging leave the allocator
#: counter alone and must keep the turn clean, or almost every turn goes dirty and the meter starves.
FOREIGN_ALLOC_MIN_MIB = 64


def _starve_after_s() -> float:
    """``FLLIPER_FORMHP_ROUND_CLEAN_ALARM_S`` (default 30): how long seats may decode with only dirty turns before
    the alarm fires and the booking falls back to the smallest dirty transient of the stretch."""
    import os

    raw = str(os.environ.get("FLLIPER_FORMHP_ROUND_CLEAN_ALARM_S", "") or "").strip()
    try:
        return max(1.0, float(raw)) if raw else 30.0
    except ValueError:
        return 30.0


def _mem_allocated():
    """The caching allocator's current bytes (host-side counter read, no device sync); ``None`` without a backend."""
    try:
        import torch

        if torch.cuda.is_available():
            if _fast_memstat_on():
                # formhp-h3-1105 (H3 part M): the SAME allocator counter without torch's Python flattening of every stat
                # (``memory_allocated`` -> ``memory_stats`` -> ``_recurse_add_to_result`` over the whole nested dict; the sched
                # stack sampler caught handback_tick -> note_foreign_* -> memory_stats 17 times in 400 slow spans)
                try:
                    return int(torch.cuda.memory_stats_as_nested_dict()["allocated_bytes"]["all"]["current"])
                except Exception:  # noqa: BLE001 -- another torch layout: the public reading
                    pass
            return int(torch.cuda.memory_allocated())
        return int(torch.total_size())  # CPU caching allocator
    except Exception:  # noqa: BLE001
        return None


#: formhp-h3-1105: ``FLLIPER_FORMHP_FAST_MEMSTAT`` (default on; 0/false/no/off = ``torch.cuda.memory_allocated()`` as before)
_FAST_MEMSTAT: list = []


def _fast_memstat_on() -> bool:
    if not _FAST_MEMSTAT:
        import os

        _FAST_MEMSTAT.append(str(os.environ.get("FLLIPER_FORMHP_FAST_MEMSTAT", "1") or "1").strip().lower()
                             not in ("0", "false", "no", "off"))
        logger.info("FORMHP-FAST-MEMSTAT %s: the round window's allocator reading takes allocated_bytes.all.current from the nested "
                    "stats (no Python flattening of every stat)%s", "ON" if _FAST_MEMSTAT[0] else "OFF",
                    "" if _FAST_MEMSTAT[0] else " -- FLLIPER_FORMHP_FAST_MEMSTAT=0: torch.cuda.memory_allocated() as before")
    return _FAST_MEMSTAT[0]


def note_foreign_begin() -> None:
    """Take the allocator reading that a later bare ``note_foreign_work()`` compares against (for stretches whose
    work spans several statements; single calls pass their callable instead)."""
    try:
        _STATE["foreign_before"] = _mem_allocated()
    except Exception:  # noqa: BLE001
        _STATE["foreign_before"] = None


def note_foreign_work(fn=None) -> None:
    """formhp-roundforeign-1102 (review 40): NON-decode work ran inside the open round window -- a chunk-room
    hand-back, a KV grow / fill / shrink, the swap staging's flip commit, a HiCache load-back. It marks the window
    (same ``side_dirty`` flag the round tick uses, popped at close) ONLY when its allocator delta exceeds
    ``FOREIGN_ALLOC_MIN_MIB``: fills into booked staging allocate nothing and keep the turn clean. Shapes:
    ``note_foreign_work(fn)`` runs ``fn`` between two readings; ``note_foreign_begin()`` + ``note_foreign_work()``
    brackets a stretch; a bare call without begin marks directly (no reading available). Never raises; ``fn``
    still runs when a reading fails. The reading is PROCESS-WIDE: a concurrent side/swap allocation also raises the
    delta and marks the window -- the starvation guard catches a stretch of false marks; per-stream attribution
    (allocator OUTSTANDING_BYTES, names streams) would be the refinement."""
    before = None
    try:
        before = _STATE.pop("foreign_before", None) if fn is None else _mem_allocated()
    except Exception:  # noqa: BLE001
        before = None
    res = None
    try:
        if fn is not None:
            res = fn()
    finally:
        try:
            after = _mem_allocated()
            grew = None if before is None else after - before
            if grew is None or grew >= FOREIGN_ALLOC_MIN_MIB * MIB:
                _STATE["side_dirty"] = True
                _sub = _STATE.get("sub")
                if _sub is not None and not _sub["dirty"]:
                    _sub["dirty"] = "foreign work ran inside the turn"
        except Exception:  # noqa: BLE001 -- an instrument never breaks the mover
            pass
    return res


#: formhp-k4-deadline-1102: a round window whose rounds did not run back to back held other work in its gaps -- the allocator peak
#: is process-wide, so that work's transient (room converge / lend / hand-back / KV grow / staging on the scheduler thread) lands in
#: the "decode round" figure. boot: n=14 rounds, then 20 s without a round until a chunk closed the window, peak
#: 30081 - end 28159 = 1922 MiB booked as "decode round beside the side read" (clean windows of that boot: 12-253 MiB). A gap
#: counts as foreign when it exceeds max(ROUND_GAP_FLOOR_MS, ROUND_GAP_K x the window's median round-to-round gap) -- slow rounds
#: (200-240 ms beside cold experts, 230z5) stay clean, a pause of other work does not.
ROUND_GAP_FLOOR_MS = 500.0
ROUND_GAP_K = 4.0


def round_gap_clean_on() -> bool:
    """formhp-k4-deadline-1102 ``FLLIPER_FORMHP_ROUND_GAP_CLEAN`` (default ON; 0 = windows with gaps are noted as before)."""
    import os

    raw = str(os.environ.get("FLLIPER_FORMHP_ROUND_GAP_CLEAN", "") or "").strip().lower()
    return True if not raw else raw not in ("0", "false", "off", "no")


def _now() -> float:
    return time.time()


def _round_gap_tick() -> None:
    """At a decode/verify round end: the gap since the last round (or since the window opened, for its first round)."""
    now = _now()
    prev = _STATE.get("last_tick")
    if prev is not None:
        _STATE.setdefault("gaps", []).append(now - prev)
    elif _STATE.get("open_tick") is not None:
        _STATE["head_gap"] = now - float(_STATE["open_tick"])
    _STATE["last_tick"] = now
    sub = _STATE.get("sub")
    if sub is not None:  # formhp-k4-turnmeter-1102: the decode turn's own gaps
        if sub["last"] is not None:
            sub["gaps"].append(now - sub["last"])
        else:
            sub["head"] = now - sub["t0"]
        sub["last"] = now
        sub["rounds"] += 1


def _gap_verdict(gaps, head, tail) -> Tuple[bool, float, float]:
    s = sorted(gaps)
    med = s[len(s) // 2] if s else 0.0
    thr = max(ROUND_GAP_FLOOR_MS / 1e3, ROUND_GAP_K * med)
    worst = max([g for g in list(gaps) + [head, tail] if g is not None] or [0.0])
    return worst > thr, worst, thr


def turn_meter_on() -> bool:
    """formhp-k4-turnmeter-1102 ``FLLIPER_FORMHP_ROUND_TURN_METER`` (default ON; 0 = the round windows alone feed the meter)."""
    import os

    raw = str(os.environ.get("FLLIPER_FORMHP_ROUND_TURN_METER", "") or "").strip().lower()
    return True if not raw else raw not in ("0", "false", "off", "no")


def begin_sub_window(cuda) -> Optional[int]:
    """formhp-k4-turnmeter-1102 (review 27 MUST): a decode TURN of the serial gate (formhp_pdconc) measures its own transient.
    Between two serial prefill passes every round window holds ~1 s gaps / a pass / a few rounds, so no window of a serial read
    is clean -- and the side lane waits for a clean measurement: a long read that starts while seats decode stayed serial for
    good. The turn is a bracket of decode rounds only (no prefill pass is built while it holds): fold the counter into the shadow
    AND into a carry the open window reads at its close (its peak is kept), re-base it, record the allocation now. Host counters,
    no device sync. Returns the allocation (None: no backend reset / unreadable)."""
    try:
        if not callable(getattr(cuda, "reset_peak_memory_stats", None)):
            return None
        pa, pr, a, _r = _peaks(cuda)
        _STATE["carry_alloc"] = max(int(_STATE.get("carry_alloc") or 0), pa)
        _STATE["carry_reserved"] = max(int(_STATE.get("carry_reserved") or 0), pr)
        _STATE["shadow_alloc"] = max(int(_STATE["shadow_alloc"]), pa)
        _STATE["shadow_reserved"] = max(int(_STATE["shadow_reserved"]), pr)
        cuda.reset_peak_memory_stats()
        _STATE["sub"] = {"t0": _now(), "a0": int(a), "last": None, "gaps": [], "head": None, "rounds": 0, "carry": 0,
                         "dirty": ""}
        return int(a)
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.debug("%s turn window open skipped: %s", MARKER, exc)
        _STATE.pop("sub", None)
        return None


def end_sub_window(cuda) -> Optional[Dict[str, Any]]:
    """Close the decode turn's bracket: {transient (peak - end, the roundclean2 rule), rounds, dirty (why, '' = clean), worst gap s,
    threshold s}. The counter is not re-based here (the open round window goes on reading it). None without an open bracket."""
    sub = _STATE.pop("sub", None)
    if sub is None:
        return None
    try:
        pa, _pr, a, _r = _peaks(cuda)
        pa = max(int(pa), int(sub["carry"]))
        now = _now()
        tail = (now - sub["last"]) if sub["last"] is not None else None
        gapped, worst, thr = _gap_verdict(sub["gaps"], sub["head"], tail)
        why = sub["dirty"] or (f"gap {worst * 1e3:.0f} ms > {thr * 1e3:.0f} ms" if gapped else "")
        return {"transient": max(0, pa - int(a)), "rounds": int(sub["rounds"]), "dirty": why, "worst": worst, "thr": thr,
                "a0": int(sub["a0"]), "end": int(a)}
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.debug("%s turn window close skipped: %s", MARKER, exc)
        return None


def _round_gap_take() -> Tuple[bool, float, float]:
    """At a window close: (foreign gap inside the window, the largest gap s, the threshold s); re-bases the gap state for the next
    window (it opens now)."""
    now = _now()
    gaps = list(_STATE.get("gaps") or ())
    head = _STATE.get("head_gap")
    last = _STATE.get("last_tick")
    tail = (now - float(last)) if last is not None else None
    _STATE["gaps"] = []
    _STATE["head_gap"] = None
    _STATE["last_tick"] = None
    _STATE["open_tick"] = now
    s_ = sorted(gaps)
    _STATE["last_gap_med"] = s_[len(s_) // 2] if s_ else 0.0  # formhp-k5-sideslice-1102: the window's median round-to-round wall
    return _gap_verdict(gaps, head, tail)


def round_wall_ms() -> Optional[float]:
    """formhp-k5-sideslice-1102: the decode round's measured wall (ms) -- the median round-to-round gap of the last CLEAN round window that fed
    the decode-transient meter (rounds back to back, no side read, no pass inside); None until one closed."""
    v = _STATE.get("round_wall_ms")
    return float(v) if v else None


def _side_busy() -> bool:
    """A side read or a side chunk runs now (formhp_pdconc; a classic boot never imported it: False). Never raises."""
    try:
        import sys as _sys

        pdc = _sys.modules.get("flliper.srt.formhp_pdconc")
        return bool(pdc is not None and (pdc.side_read_active() or pdc.side_chunk_in_flight()))
    except Exception:  # noqa: BLE001 -- an instrument
        return False


def _delta(now: Optional[int], start: Optional[int]) -> str:
    """Counter delta over the window, ``na`` without a start or a reading."""
    return "na" if now is None or start is None else str(max(0, int(now) - int(start)))


def _close(cuda, rank: int, phase: str, extra: str = "", clock=time.time, *,
           rows: int = 0, leg: Optional[str] = None) -> Optional[str]:
    """Close the open window: read, fold, re-base, print. Returns the line.
    VRAM-Vertrag M2: the window's peaks also go to the rank's RankState
    ``vram`` block (max per state key, written only on a change)."""
    try:
        pa, pr, a, r, retries, ooms = _stats(cuda)
    except Exception as exc:  # noqa: BLE001
        logger.debug("%s skipped: %s", MARKER, exc)
        return None
    # formhp-k4-turnmeter-1102: a decode turn re-based the counter inside this window -- the window keeps the peak it had then;
    # an open turn keeps the peak the re-base below takes from it
    _sub = _STATE.get("sub")
    if _sub is not None:
        _sub["carry"] = max(int(_sub["carry"]), int(pa))  # the raw counter: since the turn's re-base or a later window's
    pa = max(int(pa), int(_STATE.pop("carry_alloc", 0) or 0))
    pr = max(int(pr), int(_STATE.pop("carry_reserved", 0) or 0))
    _STATE["shadow_alloc"] = max(int(_STATE["shadow_alloc"]), pa)
    _STATE["shadow_reserved"] = max(int(_STATE["shadow_reserved"]), pr)
    try:
        cuda.reset_peak_memory_stats()
    except Exception as exc:  # noqa: BLE001 -- then the next window is cumulative, and says nothing wrong
        logger.debug("%s reset failed: %s", MARKER, exc)
    try:
        free, total = cuda.mem_get_info()
        free, total = int(free), int(total)
    except Exception:  # noqa: BLE001
        free = total = -1
    now = clock()
    t0 = _STATE["t0"]
    start_alloc = _STATE["start_alloc"]
    free_start = _STATE["free_start"]
    retries0, ooms0 = _STATE["retries0"], _STATE["ooms0"]
    n = int(_STATE["rounds"])
    _STATE["t0"] = now
    _STATE["start_alloc"] = a
    _STATE["free_start"] = free
    _STATE["rounds"] = 0
    _STATE["retries0"] = retries
    _STATE["ooms0"] = ooms

    def mib(x):
        return "na" if x is None or x < 0 else f"{x / MIB:.0f}"

    # H59: appended AFTER card_total_mib, so every existing reader of the line
    # (vram_hires_report, p_card_chunk.chunk_windows) parses it unchanged
    line = (
        f"{MARKER} rank={rank} phase={phase}{extra} n={n if phase == 'round' else 1 if phase == 'chunk' else 0} "
        f"t0_unix_ms={'na' if t0 is None else int(t0 * 1000)} t_unix_ms={int(now * 1000)} "
        f"window_ms={'na' if t0 is None else f'{(now - t0) * 1000:.0f}'} "
        f"peak_allocated_mib={mib(pa)} peak_reserved_mib={mib(pr)} "
        f"start_allocated_mib={mib(start_alloc)} "
        f"transient_mib={'na' if start_alloc is None else mib(pa - start_alloc)} "
        f"allocated_mib={mib(a)} reserved_mib={mib(r)} "
        f"card_free_start_mib={mib(free_start)} card_free_mib={mib(free)} card_total_mib={mib(total)} "
        f"alloc_retries={_delta(retries, retries0)} ooms={_delta(ooms, ooms0)} "
        f"alloc_retries_total={'na' if retries is None else retries}"
    )
    logger.info(line)
    try:  # formhp-segcensus-1102: a reserved step at a flat allocated names the new allocator segments (read only, rank 0 chunk windows)
        from flliper.srt import formhp_segcensus

        formhp_segcensus.note(a, r, phase, rank)
    except Exception as exc:  # noqa: BLE001 -- an instrument never kills a forward
        logger.debug("FORMHP-SEGCENSUS skipped: %s", exc)
    seats = int(_STATE.get("seats") or 0)
    _STATE["seats"] = 0
    side_dirty = bool(_STATE.pop("side_dirty", False))  # formhp-roundclean-1102: a side read / chunk ran inside this window
    # formhp-k4-turnmeter-1102 (review 27 item 2): a serial prefill pass ended inside this round window (no
    # open_extend_window before it) -- its transient is in the window's peak
    side_dirty = bool(_STATE.pop("pass_dirty", False)) or side_dirty
    try:  # formhp-k4-deadline-1102: other work in the window's gaps (every close re-bases the gap state)
        gap_dirty, gap_worst, gap_thr = _round_gap_take()
    except Exception:  # noqa: BLE001 -- an instrument
        gap_dirty, gap_worst, gap_thr = False, 0.0, 0.0
    from flliper.srt.pdflip import vram_actual

    vram_actual.on_window(phase, peak_alloc=pa, peak_reserved=pr, start_alloc=start_alloc,
                          rows=rows, leg=leg, seats=seats)
    if phase == "round" and start_alloc is not None:
        # formhp-sideread-1102: the decode round's measured transient (the chunk fit books it beside a side read)
        # only a CLEAN round: the allocator peak is process-wide, so a window that closes while a chunk runs beside the seats on the
        # side thread holds that chunk's allocations too -- noted, the booking would count the chunk twice (and narrow the next ones)
        try:
            import sys as _sys

            from flliper.srt import formhp_round_transient as _frt

            _pdc_rt = _sys.modules.get("flliper.srt.formhp_pdconc")  # a classic boot never imported it: no side read
            # formhp-roundclean-1102 (230y restart: one window of 20 rounds held a 4565-row side chunk -- transient 1783
            # MiB against 109-281 for every clean window; with < 8 values for 6 seats the booking took that max, CHUNK-FIT booked 1782
            # MiB "decode round beside the side read", avail fell to 0 and every pass ran at 64 rows): the close-time check alone
            # misses a side chunk that ran INSIDE the window and ended before its close -- the round tick marks the window instead
            # formhp-roundclean2-1102 (230z2 boot_..._1102_082738: one window of ONE round in 5 s, start 33139 peak 35350 end
            # 33183 -> 2211 MiB: 64 rounds, start 32930 peak 34964 end 34367 -> 2035 MiB of which 1437 stayed (a KV stage
            # grow). Windows of 34-64 decode rounds otherwise take 22-661 MiB): the transient is what the window gave back (peak -
            # max(start, end)), and a window of fewer than ROUND_CLEAN_MIN_N rounds is dominated by other work (a hand-back, a KV
            # fill, swap staging after a side read) -- it is no decode-round measurement
            _clean = round_clean_on()
            # review 11: end < start (bytes freed inside the window, the peak may come after the free) -> peak - min(start, end);
            # end > start (permanent growth) -> peak - end. Never under-measures, never counts what stayed.
            _tr = (int(pa) - (int(a) if int(a) >= int(start_alloc) else min(int(start_alloc), int(a)))) if _clean \
                else (int(pa) - int(start_alloc))
            _gapped = gap_dirty and round_gap_clean_on()
            _ok = ((_pdc_rt is None or not _pdc_rt.side_read_active()) and not (side_dirty and _clean)
                   and not (_clean and n < ROUND_CLEAN_MIN_N) and not _gapped)
            if _ok:
                _frt.note(max(0, _tr), seats)
                if float(_STATE.get("last_gap_med") or 0.0) > 0.0:  # formhp-k5-sideslice-1102: the clean round's wall
                    _STATE["round_wall_ms"] = float(_STATE["last_gap_med"]) * 1e3
                _STATE["last_clean"] = now
                _STATE["last_clean_val"] = max(0, int(_tr))
                _STATE["dirty_min"] = None
                _STATE.pop("starve_logged", None)
            elif _gapped and _tr >= 256 * MIB:
                logger.info("FORMHP-ROUND-TRANSIENT window not noted: n=%d rounds with a gap of %.0f ms (threshold %.0f ms) -- other "
                            "work ran inside it; its transient %d MiB is no decode round (formhp-k4-deadline-1102)", n,
                            gap_worst * 1e3, gap_thr * 1e3, _tr // MIB)
            if _clean and seats > 0 and not _ok and not _STATE.get("starve_logged", False):
                # review 40: starvation guard -- fills/hand-backs that allocate keep turns dirty under load; when seats decode for
                # _starve_after_s() without ONE clean turn, say so and book from the smallest dirty transient of the stretch (the
                # meter must not starve; without dirty values the last measurement simply stands)
                if not _ok and _tr > 0:
                    dm0 = _STATE.get("dirty_min")
                    _STATE["dirty_min"] = int(_tr) if dm0 is None else min(int(dm0), int(_tr))
                last = _STATE.get("last_clean")
                if last is None:
                    _STATE["last_clean"] = now
                elif now - float(last) >= _starve_after_s():
                    _STATE["starve_logged"] = True
                    dm, fl = _STATE.get("dirty_min"), _STATE.get("last_clean_val")
                    # review 40b: the fallback never undershoots the last CLEAN value -- a short dirty window (a free inside
                    # it) can measure BELOW the true decode transient and an underestimate risks the next OOM
                    parts = [x for x in (dm, fl) if x]
                    book = max(int(x) for x in parts) if parts else None
                    if book:
                        _frt.note(book, seats)
                    logger.warning(
                        "FORMHP-ROUND-TRANSIENT starved: no clean turn for %.0f s while %d seats decode -- booked %s MiB "
                        "(max of smallest dirty %s MiB and last clean %s MiB; formhp-roundforeign-1102 review 40b)",
                        now - float(last), seats, "-?" if book is None else book // MIB,
                        "?" if dm is None else int(dm) // MIB, "?" if fl is None else int(fl) // MIB)
        except Exception as exc:  # noqa: BLE001 -- an instrument never breaks the forward
            logger.debug("FORMHP round transient skipped: %s", exc)
    if phase == "chunk":
        # formhp-planer-rig-1026 FORMHP-BOOT-MEASURE: the Form B host keeps this rig's own chunk transient + allocator
        # cache for the next plan (armed by the plan on the host rank only; a no-op everywhere else)
        try:
            from flliper.srt import formhp_boot_measure as _fbm

            _fbm.on_chunk(int(rows), pa, start_alloc, pr)
        except Exception as exc:  # noqa: BLE001 -- an instrument never breaks the forward
            logger.debug("FORMHP-BOOT-MEASURE skipped: %s", exc)
        try:  # qwen-1223 FORMHP-CHUNK-SHORT: what a pass of the decode window takes -- the next one's price
            import sys as _sys_cs

            _cf_cs = _sys_cs.modules.get("flliper.srt.formhp_chunk_fit")
            if _cf_cs is not None and start_alloc is not None:
                _cf_cs.note_short_pass(int(rows), int(pa) - int(start_alloc))
        except Exception as exc:  # noqa: BLE001 -- the formula's price stays
            logger.debug("FORMHP-CHUNK-SHORT skipped: %s", exc)
    return line


def _capturing(cuda) -> bool:
    from flliper.srt.model_executor.vram_family_census import _capturing as cap

    return cap(cuda)


def on_forward_end(runner, forward_batch, cuda) -> Optional[str]:
    """Called at every forward end (``maybe_log_vram_peak``). Extend of the
    target runner -> ``phase=chunk``; decode/verify -> count, close as
    ``phase=round`` every N rounds or 5 s. The draft runner never closes a
    window (it shares the allocator; its forwards belong to the round)."""
    if not _enabled() or getattr(runner, "is_draft_model_runner", False):
        return None
    mode = getattr(forward_batch, "forward_mode", None)
    if mode is None or _capturing(cuda):
        return None
    from flliper.srt.model_executor.vram_family_census import _rank_of

    rank = _rank_of(runner)
    _STATE["rank"] = rank
    is_verify = bool(getattr(mode, "is_target_verify", lambda: False)())
    bs = getattr(forward_batch, "batch_size", 0) or 0
    if mode.is_extend() and not is_verify:
        ids = getattr(forward_batch, "input_ids", None)
        rows = int(ids.shape[0]) if ids is not None else -1
        _sub = _STATE.get("sub")
        if _sub is not None and not _sub["dirty"]:
            _sub["dirty"] = "a prefill pass ran inside the turn"
        if _STATE["rounds"]:
            _STATE["pass_dirty"] = True  # formhp-k4-turnmeter-1102: the pass is inside the round window it closes
            _close(cuda, rank, "round")
        _STATE["seats"] = int(bs)
        return _close(cuda, rank, "chunk", f" rows={rows}", rows=max(0, rows))
    if mode.is_decode() or is_verify:
        _STATE["rounds"] += 1
        try:  # formhp-k4-deadline-1102: the gap since the last round
            _round_gap_tick()
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        if _side_busy():  # formhp-roundclean-1102: a side chunk's allocations land in this process-wide window
            _STATE["side_dirty"] = True
            _sub = _STATE.get("sub")
            if _sub is not None and not _sub["dirty"]:
                _sub["dirty"] = "a side read / chunk ran inside the turn"
        if bs > _STATE["seats"]:
            _STATE["seats"] = int(bs)
        t0 = _STATE["t0"]
        if _STATE["rounds"] >= _round_every() or (t0 is not None and time.time() - t0 >= ROUND_WINDOW_MAX_S):
            return _close(cuda, rank, "round")
    return None


def _scheduler_rank(owner) -> int:
    """Rank of the leg's owner -- the weight-updater manager (``.tp_worker``,
    ``.scheduler``) or a scheduler (``.ps``): the same index the forward
    records print (``_rank_of`` of the target runner), else the PP rank on a
    PP group and the TP rank otherwise, else the last forward's rank."""
    runner = getattr(getattr(owner, "tp_worker", None), "model_runner", None)
    if runner is not None:
        try:
            from flliper.srt.model_executor.vram_family_census import _rank_of

            return int(_rank_of(runner))
        except Exception:  # noqa: BLE001
            pass
    ps = getattr(owner, "ps", None) or getattr(getattr(owner, "scheduler", None), "ps", None)
    try:
        if ps is not None:
            if int(getattr(ps, "pp_size", 1) or 1) > 1:
                return int(ps.pp_rank)
            return int(getattr(ps, "tp_rank", 0) or 0)
    except Exception:  # noqa: BLE001
        pass
    r = _STATE.get("rank")
    return int(r) if r is not None else -1


def _leg_cuda():
    """``torch.cuda`` when the instrument is on and CUDA is up in this
    process, else ``None`` (never initializes CUDA)."""
    if not _enabled():
        return None
    if _STATE.get("cuda_override") is not None:  # hermetic tests
        return _STATE["cuda_override"]
    try:
        import torch

        return torch.cuda if torch.cuda.is_initialized() else None
    except Exception:  # noqa: BLE001
        return None


def flip_leg(leg: str):
    """Decorator for the scheduler's release/resume RPC handlers: close the
    open window before the leg (``round`` or ``idle``), then the leg's own
    window after it (``phase=flip leg=<leg> ms=<rpc>``), even when the leg
    raises. Off (``FLLIPER_PDFLIP_VRAM_PEAK=0``) = a plain call."""

    def deco(fn):
        import functools

        @functools.wraps(fn)
        def wrapper(self, *args, **kwargs):
            cuda = _leg_cuda()
            if cuda is None:
                # off, or no CUDA in this process (hermetic tests, CPU tools):
                # nothing to read, and a read must not initialize it
                return fn(self, *args, **kwargs)
            rank = -1
            try:
                rank = _scheduler_rank(self)
                _close(cuda, rank, "round" if _STATE["rounds"] else "idle")
            except Exception as exc:  # noqa: BLE001 -- the leg runs regardless
                logger.debug("%s pre-leg skipped: %s", MARKER, exc)
            t = time.perf_counter()
            ok = "raised"
            try:
                out = fn(self, *args, **kwargs)
                ok = "ok"
                return out
            finally:
                try:
                    _close(cuda, rank, "flip",
                           f" leg={leg} rpc_ms={(time.perf_counter() - t) * 1000:.0f} rpc={ok}",
                           leg=leg)
                except Exception as exc:  # noqa: BLE001
                    logger.debug("%s leg skipped: %s", MARKER, exc)

        return wrapper

    return deco
