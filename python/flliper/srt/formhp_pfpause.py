# SPDX-License-Identifier: Apache-2.0
"""formhp-pfpause-1104 FORMHP-PFPAUSE: what sits between two prefill passes. Log only, counts from existing stamps.

Finding (boot sw311040758_471ffa260e_1104_075820): the pause between two prefill
passes is the largest per-pass item (mean 3036 ms, 58 % of the cycle against a ~970 ms forward). The Basalt decode deadline
(0.5 x the measured chunk time, deadline_ms 1000) promises ~0.5 s, not 3 s, and no existing line splits the pause: PFGAP
names only the pass's own scheduler time, PREFILLCLOCK since_prev ends at the round start, DSTEP prints every 64 decode
rounds, FORMHP-D-DECODE-GAP only catches gaps with a cause word. This module closes the window between two extend passes
into named pieces with host perf_counter reads on the scheduler thread -- no sync, no new host wait.

The overlap loop (event_loop_overlap) interleaves two things per iteration: planning + launch of THIS batch, and the
result handling of the PREVIOUS batch (pop_and_process, which absorbs the previous forward's wait inside
process_batch_result). A plain begin->begin span would file that wait under the FOLLOWING batch's kind -- an extend's
~1 s result wait would land in the decode round behind it. So the result part is timed separately inside pop_and_process
(one extra perf_counter read per pop) and filed under the kind of the batch it PROCESSES; the iteration bucket keeps only
the planning/launch part of the span.

One line per extend (prefill) pass, at the pass's planning end (where FORMHP-PFGAP closes):

  FORMHP-PFPAUSE pass=N rows=R prev_rows=P cycle_ms=C queue_ms=Q deadline_ms=D bound_ms=B dec_iters=I dec_ms=S
  idle_iters=H idle_ms=T other_iters=J other_ms=U extend_ms=E res_extend_ms=RE res_decode_ms=RD res_other_ms=RO
  running_ms=RT sched_this_ms=ST sched_prev_ms=SP rest_ms=X

``cycle_ms`` = begin of the previous extend pass -> now. It closes into: the finished iterations in between without their
result part, filed by kind (``extend_ms`` / ``dec_ms`` / ``idle_ms`` / ``other_ms``, counts included -- planning, launch,
housekeeping), the result parts under the kind of the PROCESSED batch (``res_extend_ms`` carries a finished chunk's
forward/result wait even when a later decode round processes it), and ``running_ms`` = this iteration's span so far
minus its result part. ``sched_this_ms`` / ``sched_prev_ms`` are the planning ms of the two extend passes (context for
FORMHP-PFGAP); ``queue_ms`` repeats the waiting request's arrival -> pickup span (same clock and field as FORMHP-PFGAP;
it overlaps the cycle, it is not added); ``deadline_ms`` / ``bound_ms`` are the pdconc deadline and the last priced bound
-- the context that judges whether the decode turn inside the cycle matched its promise (decode_share x measured chunk
time, Basalt). ``rest_ms`` = cycle minus the summed pieces: with the begin->begin tiling it is an identity and stays at
rounding noise; it does NOT prove the window had no gaps -- gaps show as a res_* part smaller than the result it covers
(compared against PREFILLCLOCK wall_ms / FORMHP-PDCONC turn_ms), not in rest_ms. Never raises; off:
FLLIPER_FORMHP_PFPAUSE=0. Lines appear only in event_loop_overlap (Form B solo host); --disable-overlap-schedule
(event_loop_normal) produces none.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

MARK = "FORMHP-PFPAUSE"
_KINDS = ("extend", "decode", "idle", "other")
_RESK = ("res_extend", "res_decode", "res_other")


def _fresh() -> Dict[str, Any]:
    d: Dict[str, Any] = {k: 0 for k in _KINDS}
    d.update({f"{k}_ms": 0.0 for k in _KINDS})
    d.update({f"{k}_ms": 0.0 for k in _RESK})
    return d


_P: Dict[str, Any] = _fresh()
_P.update({"t": None, "kind": None, "t_ref": None, "rows": None, "sched": None, "n": 0,
           "res_in": 0.0, "said_off": False})
# formhp-a0-srest-1104 (forward-paketplan-v7 §A0-b): monotonic copies of the per-kind counters, never reset by ``emit``.
# FORMHP-DSTEP deltas two snapshots to split its ``s_rest`` window by batch kind without adding any clock reads of its own.
_L: Dict[str, float] = _fresh()


def lifetime() -> Dict[str, float]:
    """Copy of the lifetime per-kind counters (iterations and ms, plain kinds and res_*)."""
    return dict(_L)


def on() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_PFPAUSE.get())
    except Exception:  # noqa: BLE001 -- env layer not up: the variable itself
        raw = str(os.environ.get("FLLIPER_FORMHP_PFPAUSE", "") or "").strip().lower()
        return not raw or raw not in ("0", "false", "off", "no")


def begin() -> None:
    """One scheduler iteration starts: close the previous iteration's span under its kind, without the result part that
    pop_and_process already filed under the processed batch (two reads, no sync)."""
    try:
        now = time.perf_counter()
        t_prev = _P["t"]
        kind_prev = _P["kind"] if _P["kind"] is not None else "idle"
        if t_prev is not None:
            span = max(0.0, (now - t_prev) * 1e3 - _P["res_in"])
            _P[kind_prev] += 1
            _P[f"{kind_prev}_ms"] += span
            _P["res_in"] = 0.0
            _L[kind_prev] += 1
            _L[f"{kind_prev}_ms"] += span
        _P["t"] = now
        _P["kind"] = None
    except Exception:  # noqa: BLE001 -- an instrument never breaks the loop
        pass


def observe(batch: Any, ms: float) -> None:
    """One scheduler iteration planned ``batch`` (None = idle pass): remember its kind for the span filing."""
    try:
        if _P["t"] is None:
            return
        fm = getattr(batch, "forward_mode", None)
        if batch is None or fm is None:
            _P["kind"] = "idle"
        elif fm.is_extend():
            _P["kind"] = "extend"
        elif fm.is_decode():
            _P["kind"] = "decode"
        else:
            _P["kind"] = "other"
    except Exception:  # noqa: BLE001 -- an instrument never breaks the loop
        pass


def note_result(batch: Any, ms: float) -> None:
    """pop_and_process finished with ``batch``'s result in ``ms``: file it under THAT batch's kind, out of the
    following iteration's span (called from inside pop_and_process; two perf_counter reads per pop)."""
    try:
        v = float(ms)
        fm = getattr(batch, "forward_mode", None)
        if batch is None or fm is None:
            key = "res_other"
        elif fm.is_extend():
            key = "res_extend"
        elif fm.is_decode():
            key = "res_decode"
        else:
            key = "res_other"
        _P[key + "_ms"] += v
        _P["res_in"] += v
        _L[key + "_ms"] += v
    except Exception:  # noqa: BLE001 -- an instrument never breaks the loop
        pass


def _req_queue(req: Any, now: float) -> str:
    ts = getattr(req, "time_stats", None)
    if ts is None:
        return "queue_ms=-"
    q = float(getattr(ts, "wait_queue_entry_time", 0.0) or 0.0)
    return f"queue_ms={(now - q) * 1e3:.1f}" if q > 0 else "queue_ms=-"


def _deadline_ctx() -> str:
    try:
        from flliper.srt import formhp_pdconc as _pd

        # formhp-prefill-first-1104: no deadline is in force while the pdconc line is off (prefill-first, the default) -- 0, not
        # the module constant 1000 the line printed under FLLIPER_FORMHP_PDCONC=0 (230br / 230bs)
        d = float(_pd.deadline_ms()) if _pd.deadline_on() else 0.0
        lb = _pd._LAST_BOUND[0]
        b = float(lb[1]) if lb else 0.0
        return f"deadline_ms={d:.0f} bound_ms={b:.0f}"
    except Exception:  # noqa: BLE001 -- an instrument
        return "deadline_ms=- bound_ms=-"


def _pass_depth(reqs) -> int:
    """The depth a pass starts at: the cached prefix of its largest extend (the live D curve) -- 0 when unreadable."""
    best, depth = -1, 0
    for r in reqs:
        try:
            n = int(r.extend_range.length)
            if n > best:
                pre = getattr(r, "prefix_indices", None)
                best, depth = n, (0 if pre is None else int(len(pre)))
        except Exception:  # noqa: BLE001 -- an instrument
            continue
    return depth


def emit(sched: Any, batch: Any, sched_ms: float) -> Optional[str]:
    """Closes the cycle when an extend pass finishes planning: one line (tests) or None."""
    try:
        fm = getattr(batch, "forward_mode", None) if batch is not None else None
        if fm is None or not fm.is_extend():  # cheap first: decode rounds should not pay the env read
            return None
        if not on():
            return None
        now = time.perf_counter()
        t_iter = _P["t"] if _P["t"] is not None else now  # begin stamp of this iteration
        st = float(sched_ms)
        rows = int(getattr(batch, "extend_num_tokens", 0) or 0)
        reqs = list(getattr(batch, "reqs", None) or ())
        first = reqs[0] if reqs else None
        depth = _pass_depth(reqs)
        t_ref = _P["t_ref"]
        if t_ref is None:  # first extend: remember its begin, no window to split yet
            _P["t_ref"] = t_iter
            _P["rows"] = rows
            _P["depth"] = depth
            _P["sched"] = st
            return None
        cycle = (now - t_ref) * 1e3
        running = max(0.0, (now - t_iter) * 1e3 - _P["res_in"])
        summed = sum(_P[f"{k}_ms"] for k in _KINDS) + sum(_P[f"{k}_ms"] for k in _RESK)
        rest = cycle - summed - running
        line = (f"{MARK} pass={_P['n'] + 1} rows={rows} prev_rows={_P['rows'] if _P['rows'] is not None else '-'} "
                f"cycle_ms={cycle:.1f} {_req_queue(first, now) if first is not None else 'queue_ms=-'} {_deadline_ctx()} "
                f"dec_iters={_P['decode']} dec_ms={_P['decode_ms']:.1f} idle_iters={_P['idle']} "
                f"idle_ms={_P['idle_ms']:.1f} other_iters={_P['other']} other_ms={_P['other_ms']:.1f} "
                f"extend_ms={_P['extend_ms']:.1f} res_extend_ms={_P['res_extend_ms']:.1f} "
                f"res_decode_ms={_P['res_decode_ms']:.1f} res_other_ms={_P['res_other_ms']:.1f} "
                f"running_ms={running:.1f} sched_this_ms={st:.1f} "
                f"sched_prev_ms={_P['sched'] if _P['sched'] is not None else 0.0:.1f} rest_ms={rest:.1f} "
                "(cycle = previous extend begin -> here; tiles into iterations minus their result part, filed by kind, "
                "plus res_* under the PROCESSED batch's kind and running_ms; a chunk's forward wait sits in "
                "res_extend_ms even when a later decode round pops it; queue_ms overlaps the cycle and is not added; "
                "rest_ms is the tiling identity, rounding only)")
        logger.info(line)
        try:  # formhp-vramhaus-1108 S2: the previous pass (its rows, its extend ms) for the household's relocation cost -- one call, O(1), module lookup only
            import sys as _sys

            _vh = _sys.modules.get("flliper.srt.formhp_vram_haus")
            _h = _vh.get(0) if _vh is not None else None
            if _h is not None and _P["rows"]:
                _h.note_prefill_pass(int(_P["rows"]), float(_P["extend_ms"]))
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        try:  # (the live D curve): the previous pass (rows, extend ms, the depth it started at) for the V100
            # group's F2 / F1 price of D -- one call, O(1), module lookup only (the adopt module is loaded where the group runs)
            import sys as _sys

            _ad = _sys.modules.get("flliper.srt.formhp_pdv100_adopt")
            if _ad is not None and _P["rows"]:
                _ad.note_d_pass(int(_P["rows"]), float(_P["extend_ms"]), int(_P.get("depth") or 0))
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        for k in _KINDS:
            _P[k] = 0
            _P[f"{k}_ms"] = 0.0
        for k in _RESK:
            _P[f"{k}_ms"] = 0.0
        _P["res_in"] = 0.0
        _P["n"] += 1
        _P["t_ref"] = t_iter  # next cycle starts at this iteration's begin; its span finishes in the next begin()
        _P["rows"] = rows
        _P["depth"] = depth
        _P["sched"] = st
        return line
    except Exception as exc:  # noqa: BLE001 -- an instrument never breaks the loop
        if not _P["said_off"]:
            _P["said_off"] = True
            logger.warning("%s emit failed (%s: %s); the instrument keeps quiet after this", MARK, type(exc).__name__, exc)
        return None
