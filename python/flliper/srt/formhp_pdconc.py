# SPDX-License-Identifier: Apache-2.0
"""formhp-pdconc-1029: decode rounds beside a long prompt read on the Form B host -- Basalt's variant, ported.

Prefill and decode run at the same time, in Basalt's
variant. Reference: Basalt @ b9f9b125 (MIT, Basalt), ``src/program/generate.cpp``. Design and every
deviation.

SUPERSEDED AS THE DEFAULT (formhp-prefill-first-1104, plan v8 P-0): as in SGLang the prefill goes
first. A new request has a prefill batch or chunk computed (chunked_prefill_size), and the running decodes stand
still that long. FLLIPER_FORMHP_PREFILL_FIRST (default ON, formhp_prefill_first.py) switches this whole
line off like FLLIPER_FORMHP_PDCONC=0 (:func:`on` is False); =0 keeps it as the A/B reference. The decode share / deadline is not to
be reintroduced as a default.

What it ports (each rule with its Basalt place):

* ``READ_ALONE_ROWS = 16384`` (generate.cpp:4964-4967 ``kReadAlone``): a read of at most this many uncached tokens runs alone
  while seats decode -- they wait for it, as today. A longer read goes BESIDE them.
* beside, stage 1 = Basalt's own fallback for a read that cannot run on a side thread (generate.cpp:9013-9018, 9667-9714):
  between two chunks of the read the seats decode for ``DECODE_SHARE`` (0.5) of the time the chunk took, at least one round.
  Form B has ONE window channel between host and peers (one cursor, one round counter, one slot set:
  formhp_worker_forward.py:798-833, formhp_exchange.py:367-388), and a decode replay may only start at a round boundary --
  a prefill chunk IS a round, so the chunk boundary is the only place a decode round fits until the second lane exists
  (stage 1b, :class:`SideRead` + the design's section 4). Basalt's fallback also cuts the read into 1024-token chunks
  (``live_chunk``); that is NOT ported: a Form B chunk pays ~840 ms of cold streaming whatever its width.
* ``LEND_CAP_DECODING_ROWS = 1216`` (generate.cpp:4962, 8930-8946): while seats decode beside the read, the chunk room grows to
  at most 1216 lent expert-layer rows (a Basalt slot is one expert-layer blob of 2 764 816 B, a Form B arena row 2 764 800 B,
  the same model) -- counted in ROWS through the arena's ladder, never in bytes (a stage frees ~100 MiB, not 126.6). An
  existing loan is never shrunk by the cap (generate.cpp:8969 "its loan covers this").
* stage 2, least routed (generate.cpp:6867-6915 ``move_routed_below``, 8989-8993): the room's victims while seats decode
  beside the read are the experts the DECODE routes least (per layer: share of the decode-only fresh heat), the old victim heat
  only breaks ties.
* the decode windows win the SMs (generate.cpp:5412, verify.cpp:1840-1843, 3286): the host's decode graphs are captured on a
  greatest-priority stream (torch instantiates with UseNodePriority: a node keeps its CAPTURE stream's priority).

* stage 1b-S (formhp-pdconc-1b-1029, Basalt's main path generate.cpp:9535-9666): a read beside the seats runs each chunk's
  TARGET forward on a side thread (:class:`SideDriver` / :class:`SideLane`, wired into the overlap loop); the scheduler thread
  keeps running decode rounds, and the chunk's draft KV / FutureMap / copy-out run as its mailbox job between two rounds.
  It needs the second protocol lane (part L) and the side-thread context + prefill backend (part T), asked through the
  adapters (:func:`lane_ready`, :func:`side_thread_context`, :func:`side_prefill_backend`, :func:`register_side_adapters`);
  without them stage 1 stays, named once (``FORMHP-PDCONC side=off why=...``).

Switches (default ON): FLLIPER_FORMHP_PDCONC (kill switch for all of it except _PRIO), _READ_ALONE, _DECODE_SHARE,
_LEND_CAP_ROWS, _ROUTED, _PRIO (its own switch since formhp-prio-entkoppeln-1104, see :func:`prio_on`), _SIDE (environ; 0 = stage 1), _SIDE_YIELD (thread B's GIL yield between its layers). Self-test: :func:`selftest` at the first gate call on the live scheduler (named; a failure
switches the gate off by name -- the scheduler then is prefill-first as before).
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
import math
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from flliper.srt import formhp_prefill_first as _prefill_first  # formhp-prefill-first-1104 (stdlib only, no cycle)

logger = logging.getLogger("flliper.srt.managers.scheduler")

READ_ALONE_ROWS = 16384  # generate.cpp:4967 kReadAlone
LEND_CAP_DECODING_ROWS = 1216  # generate.cpp:4962 kLendCapDecoding
DECODE_SHARE = 0.5  # generate.cpp:9018 decode_share
RING_DECODING = 64  # generate.cpp:4963 kRingDecoding (stage 1b: the cold ring beside decode)
LOG_TAG = "FORMHP-PDCONC"


# ---------------------------------------------------------------------------------------------------------------------------
# switches
# ---------------------------------------------------------------------------------------------------------------------------
def _env(name: str, default: str) -> str:
    v = os.environ.get(name)
    return default if v is None or str(v).strip() == "" else str(v).strip()


def _env_bool(name: str, default: bool) -> bool:
    return _env(name, "1" if default else "0").lower() not in ("0", "false", "no", "off", "n")


def on() -> bool:
    """The pdconc line runs: FLLIPER_FORMHP_PDCONC (default on) AND NOT prefill-first (FLLIPER_FORMHP_PREFILL_FIRST, default ON since
    formhp-prefill-first-1104 -- as SGLang does it: prefill first, the running decodes
    pause that long; formhp_prefill_first.py) and not switched off by a failed self-test. Under
    the code default this is False: no decode turn between chunks, no deadline, no side read, no lane D."""
    return _prefill_first.pdconc_env_on() and not _STATE.disabled


def read_alone_rows() -> int:
    try:
        return max(0, int(_env("FLLIPER_FORMHP_PDCONC_READ_ALONE", str(READ_ALONE_ROWS))))
    except ValueError:
        return READ_ALONE_ROWS


#: Q1 review 759fc483b SOLL (a): the decode share is clamped -- a turn never holds the read longer than this x its chunk
DECODE_SHARE_MAX = 2.0


def decode_share() -> float:
    try:
        v = float(_env("FLLIPER_FORMHP_PDCONC_DECODE_SHARE", str(DECODE_SHARE)))
    except ValueError:
        return DECODE_SHARE
    return min(DECODE_SHARE_MAX, max(0.0, v)) if v == v else DECODE_SHARE


def lend_cap_rows() -> int:
    try:
        return max(0, int(_env("FLLIPER_FORMHP_PDCONC_LEND_CAP_ROWS", str(LEND_CAP_DECODING_ROWS))))
    except ValueError:
        return LEND_CAP_DECODING_ROWS


def routed_on() -> bool:
    return on() and _env_bool("FLLIPER_FORMHP_PDCONC_ROUTED", True)


def prio_on() -> bool:
    """FLLIPER_FORMHP_PDCONC_PRIO (default on): the Form B host's decode graphs are captured on a greatest-priority stream
    (:func:`capture_stream`). formhp-prio-entkoppeln-1104: NOT under the pdconc kill switch FLLIPER_FORMHP_PDCONC any more.
    The priority is a property of the decode graph itself, not of the decode-beside-prefill gate: the graph forks side streams
    of default priority INSIDE the captured verify round (FORMHP-L2PF formhp_l2pf.py:273-276 at every window end, the late shared
    expert formhp_graph_window._shared_stream). With the main chain at priority 0 too (PDCONC=0, boots 230br / 230bs), the next
    layer waited for the 32 MiB prefetch -- HYPOTHESIS for the mechanism (review prio-p0-1104 a3): the stock capture Stream() and the
    pooled L2PF / shared-side streams share torch's priority-0 pool, so the L2PF stream could BE the capture stream (wait_stream a
    no-op); formhp-l2pf-privstream-1105 makes those side streams private and logs both cuda_stream handles: DENSECLOCK hc_comb (an event-only segment, qwen4_exp.py:2688) 26.6 us per layer against
    0.4-1.1 us in every boot up to 230bq (230bq: same image, PDCONC on, priority=-3). Without the gate nothing runs beside the decode
    graph on the SMs except the host's eager staging (refill / fill kernels), which the priority already outranked before; the
    priority changes no kernel, no value, no graph topology and no exchange round (rank 0 only, peers keep the stock stream)."""
    return _env_bool("FLLIPER_FORMHP_PDCONC_PRIO", True)


def is_beside(total_rows: int, resumed: bool = False) -> bool:
    """Basalt generate.cpp:8919 / 9527: a read beside the decoding seats is one longer than kReadAlone (or the rest of a read
    that gave way -- not ported, ``resumed`` stays False in Form B)."""
    return int(total_rows) > read_alone_rows() or bool(resumed)


# ---------------------------------------------------------------------------------------------------------------------------
# formhp-k4-deadline-1102 (strand 4): chunk rows by the decode DEADLINE
# ---------------------------------------------------------------------------------------------------------------------------
#: the longest a decoding seat waits for its next round behind ONE prefill pass that runs serially (on the scheduler thread)
DEADLINE_MS = 1000.0
#: serial prefill rounds (rows, wall ms) the deadline's line reads -- side chunks (thread B, beside decode) are kept out: they ran
#: 1.7 ms/row against the serial 0.19 ms/row and would turn every deadline into a few hundred rows
SERIAL_ROUNDS_KEEP = 64
_SERIAL_ROUNDS: List[Tuple[int, float]] = []
_SIDE_ROUNDS: List[Tuple[int, float]] = []
#: formhp-pfpool-drop-1102 (review 47b): every round that passed the plain-round exclusions, serial or side (the fallback line)
_PLAIN_ROUNDS: List[Tuple[int, float]] = []
_deadline_said: List[Any] = [None]


def deadline_ms() -> float:
    """FLLIPER_FORMHP_PDCONC_DEADLINE_MS (default 1000; 0 = off, the old order: the gate turns only after chunks of a read
    beside the seats, a chunk takes the width memory gives)."""
    try:
        v = float(_env("FLLIPER_FORMHP_PDCONC_DEADLINE_MS", str(DEADLINE_MS)))
    except ValueError:
        return DEADLINE_MS
    return max(0.0, v) if v == v else DEADLINE_MS


def deadline_on() -> bool:
    return on() and deadline_ms() > 0.0 and decode_share() > 0.0


def on_side_thread_now() -> bool:
    """The calling thread is thread B running a side chunk's target forward."""
    d = _SIDE_LIVE[0]
    try:
        return d is not None and d.lane.on_side_thread()
    except Exception:  # noqa: BLE001
        return False


#: rounds kept out of the serial line, by reason (named in the FORMHP-PDCONC-DEADLINE line)
_SERIAL_SKIPS: Dict[str, int] = {}
#: formhp-k5-line-1102: rounds IN the serial line that carried activity, by class (named beside the skips)
_SERIAL_IN_LINE: Dict[str, int] = {}

#: formhp-k5-line-1102 (strand 5): the activity classes whose rounds ENTER the serial line. Boot 145213
#: (26a8d41081, SIDE=0, expert streaming): of 993 deadline-bound passes in 80 min NOT ONE was plain -- swap 610, fill 192, graph 195 --
#: so the line never left the seed (a=290) and set 1920-row chunks that ran 1.2-1.3 s with a 69 % fixed share. A swap job / an expert fill
#: is the NORMAL state of a serial pass under expert streaming, and those passes lie on one line (swap 618 rows 966 ms, 1408 -> 1277,
#: 1920 -> 1231; fill 758 -> 1010, 1512 -> 1269, 1920 -> 1206; robust line a=847 ms b=0.2105 ms/row, n=829; the unbound 14-16k-row chunks
#: of the same boot ~4 s sit on it too). What the deadline must price IS that pass, so they feed the line; the single slow rounds that
#: motivated their exclusion (review 27b: 64 rows 4140.9 ms, 7552 rows 12.85 s) are what the robust line (Theil-Sen slope, median
#: intercept) is built for. Still OUT, each for its own reason:
#:   graph   -- a prefill-graph replay of a captured bucket (< 256 rows) has another cost form than an eager chunk of the widths the deadline
#:              chooses; on 145213 its pairs with the eager rounds give 0.86 ms/row and the line over all rounds becomes a=604 b=0.343
#:   layerpf -- a K-range layer-prefill window runs the MoE K times per chunk (another a and b), and only at widths the deadline never sets
#:   room    -- an expert-arena grow / shrink / convert in flight costs its own seconds, independent of the chunk's rows
SERIAL_LINE_CLASSES = ("swap", "fill")


def _line_takes(why: str) -> bool:
    """A round of activity class ``why`` ('' = plain) enters the serial line. FLLIPER_FORMHP_PDCONC_LINE_ACTIVE=0 = the review-27b rule
    (plain rounds only)."""
    if not why:
        return True
    if _env("FLLIPER_FORMHP_PDCONC_LINE_ACTIVE", "1").strip().lower() in ("0", "false", "off", "no"):
        return False
    return why in SERIAL_LINE_CLASSES


def _swap_sig() -> Tuple[bool, int]:
    """(a swap job between plan and commit now, the cascade's job counter ``next_job``) -- (False, -1) without a cascade."""
    try:
        from flliper.srt.layers.moe import formhp_swap_cascade as SC

        d = getattr(SC, "_INSTALLED", None)
        if d is None:
            return False, -1
        return str(getattr(d, "state", "idle")) != "idle", int(getattr(d, "next_job", -1))
    except Exception:  # noqa: BLE001
        return False, -1


def _fill_sig() -> Tuple[bool, int]:
    """(an expert fill holds / is owed VRAM now, the hand-back's completed fill count)."""
    try:
        from flliper.srt import formhp_chunk_fit as _cf
        from flliper.srt import formhp_kv_elastic as _ke

        ex = _ke.installed()
        hb = getattr(ex, "_handback", None) if ex is not None else None
        n = int(hb.get("fills", 0)) if isinstance(hb, dict) else -1
        return _cf.fill_transient_bytes() > 0, n
    except Exception:  # noqa: BLE001
        return False, -1


def _room_sig() -> Tuple[bool, Tuple[int, ...]]:
    """(the chunk room owes rows now, the expert arena's grow / shrink / convert counters)."""
    try:
        from flliper.srt import formhp_kv_elastic as _ke

        ex = _ke.installed()
        if ex is None:
            return False, ()
        c = getattr(ex, "counters", {}) or {}
        return bool(getattr(ex, "room_owed", False)), tuple(int(c.get(k, 0)) for k in ("grow", "shrink", "converted"))
    except Exception:  # noqa: BLE001
        return False, ()


#: formhp-k4-latch-1102 (review 27c): the activity state at the start of the open PREFILLCLOCK round
_ROUND_LATCH: Dict[str, Any] = {}


def note_round_begin() -> None:
    """FORMHP-PREFILLCLOCK ``begin_window``: latch swap / fill / room at the round's start -- the round end alone missed a job that ran
    during the round and ended just before, and excluded one that started right after it."""
    try:
        _ROUND_LATCH.clear()
        _ROUND_LATCH.update(swap=_swap_sig(), fill=_fill_sig(), room=_room_sig())
    except Exception:  # noqa: BLE001 -- an instrument
        _ROUND_LATCH.clear()


def _not_plain_serial(tokens: int) -> str:
    """formhp-k4-robust-1102 (review 27b): why this PREFILLCLOCK round is no plain serial chunk ('' = it is one). A layer-prefill
    window (K ranges), a prefill-graph replay, a round with a swap job between plan and commit, or with a room grow / expert fill in
    flight costs something else than ``a + b x rows`` (tokens=64 wall_ms=4140.9; pass id=21 13 s for 7552 rows).
    formhp-k4-latch-1102 (review 27c): swap / fill / room count when seen DURING the round -- active at its start (latched by
    :func:`note_round_begin`) or a counter moved between start and end (a job planned, a fill done, a grow / shrink / convert run);
    activity that only shows at the round's end started after it. Without a latch (no begin seen): the end state, as before."""
    try:
        from flliper.srt import formhp_pfgraph as _pg

        if _pg.active():
            return "graph"
    except Exception:  # noqa: BLE001 -- no graph module: no replay
        pass
    try:
        from flliper.srt import formhp_layerpf as _lp

        lp = _lp.last_pass()
        if int(lp.get("k", 1) or 1) > 1 and int(lp.get("rows", -1)) == int(tokens):
            return "layerpf"
    except Exception:  # noqa: BLE001
        pass
    start = dict(_ROUND_LATCH)
    _ROUND_LATCH.clear()
    sw, fi, ro = _swap_sig(), _fill_sig(), _room_sig()
    if not start:
        return "swap" if sw[0] else "fill" if fi[0] else "room" if ro[0] else ""
    if start["swap"][0] or sw[1] != start["swap"][1]:
        return "swap"
    if start["fill"][0] or fi[1] != start["fill"][1]:
        return "fill"
    if start["room"][0] or ro[1] != start["room"][1]:
        return "room"
    return ""


#: Paket 2a: the last round's (tokens, exclusion reason, side lane) -- read by formhp_cold_stream.PrefillClock.end_window for the price table
LAST_ROUND: Dict[str, Any] = {}


def note_prefill_round(tokens: int, wall_ms: float) -> None:
    """FORMHP-PREFILLCLOCK's (tokens, wall ms) of one prefill round, split by where it ran (the serial line is the deadline's); only
    plain serial chunks enter the serial line."""
    try:
        t, w = int(tokens), float(wall_ms)
    except (TypeError, ValueError):
        return
    if t <= 0 or not w > 0.0:
        return
    side = on_side_thread_now() or side_chunk_in_flight()
    depth, stage_ms = _round_depth()  # formhp-pdcurve-1103: consumed every round (a side round's depth never reaches the next serial one)
    rmode = _round_mode(t)            # Paket 2b: ... and its cold-stream mode
    why = _not_plain_serial(t)  # the plain-round exclusions (graph / layerpf / swap / fill / room), for every round
    LAST_ROUND.update(tokens=t, why=why, side=bool(side), depth=int(depth), price=bool((not side) and _line_takes(why)))  # Paket 2a: the stream-all policy's price table reads whether this round was plain
    if not why:  # formhp-pfpool-drop-1102 (review 47b): every plain PREFILLCLOCK round, serial and side -- the robust fallback line
        _PLAIN_ROUNDS.append((t, w))
        del _PLAIN_ROUNDS[:-SERIAL_ROUNDS_KEEP]
    if side:
        ring = _SIDE_ROUNDS
    else:
        _pass_vs_promise(t, w, why)
        _LAST_SERIAL[0] = (t, w)  # formhp-pdcurve-1103: the pass the coming decode turn waited behind (FEATURE-EFFECT pdconc-curve)
        if not _line_takes(why):
            _SERIAL_SKIPS[why] = _SERIAL_SKIPS.get(why, 0) + 1
            return
        if why:
            _SERIAL_IN_LINE[why] = _SERIAL_IN_LINE.get(why, 0) + 1
        ring = _SERIAL_ROUNDS
        note_curve_round(t, w, depth, stage_ms, rmode)  # formhp-pdcurve-1103: the same rounds the line takes, kept per width bucket and mode
    ring.append((t, w))
    del ring[:-SERIAL_ROUNDS_KEEP]


def plain_rounds() -> List[Tuple[int, float]]:
    """formhp-pfpool-drop-1102: every PREFILLCLOCK round that passed the plain-round exclusions (serial and side lane)."""
    return list(_PLAIN_ROUNDS)


#: formhp-k4-promise-1102 (review 27c): the width the deadline set for the coming serial pass, and what it promised
_PROMISE: Dict[str, Any] = {}


def _pass_vs_promise(tokens: int, wall_ms: float, excluded: str) -> None:
    """A serial pass whose width the deadline bound: its measured wall against the deadline, one line per pass (``over_ms`` > 0 = the
    decode waited longer than promised)."""
    p = dict(_PROMISE)
    _PROMISE.clear()
    if not p or int(tokens) > int(p["rows"]):
        return
    # Package 2 (Plan v4, 230ba: pred_err 48-66 % at the median): ``pred`` prices the WIDTH the decision allowed (the cap, e.g. 4160 rows) -- a pass of 225 rows
    # (the whole request, the cap never bound: rows/cap p50 0.08) ran 639 ms against 1922 predicted. The check prices the pass that RAN: the curve (or the
    # line) at ``tokens`` + the reserved short picks. For the passes that did fill the cap the error was 11 % (n=7).
    p["pred_cap"] = float(p.get("pred", 0.0) or 0.0)
    if int(tokens) < int(p["rows"]) or p.get("rule") == "nocap":
        try:
            if p.get("pts"):
                w_run = curve_cost(p["pts"], float(tokens), float(max(int(p.get("cap", p["rows"])), int(tokens))))
            else:
                w_run = float(p.get("a", 0.0)) + float(p.get("b", 0.0)) * float(tokens)
            p["pred"] = w_run + float(p.get("reserved", 0.0) or 0.0)
        except Exception:  # noqa: BLE001 -- the capped prediction stays
            pass
    if p.get("rule") == "nocap":
        p["bound"] = float(p["pred"])        # nothing bound the width: the 'bound' is the curve's prediction for the pass that ran (+ the 25 % band)
    _LAST_BOUND[0] = (int(tokens), float(p.get("bound", 0.0) or 0.0))
    over = float(wall_ms) - float(p["deadline"])
    if over > 0.0:
        _STATE.stats["deadline_over"] += 1
    if not excluded:
        cls = ""
    elif _line_takes(excluded):
        cls = f" class={excluded} (in the line)"
    else:
        cls = f" excluded_from_line={excluded}"
    # formhp-k5-line-1102: per pass the rule that set the width and the line it used (a, b, n, source)
    w = f" weight={p['weight']}" if p.get("weight") else ""
    r = f" reserved_ms={float(p['reserved']):.0f}" if float(p.get("reserved", 0.0) or 0.0) > 0.0 else ""
    logger.info("%s-DEADLINE pass rows=%d wall_ms=%.0f predicted_ms=%.0f (cap %d rows: %.0f ms) deadline_ms=%.0f bound_ms=%.0f over_ms=%.0f rule=%s%s a=%.0f "
                "b=%.4f n=%d src=%s%s%s", LOG_TAG, int(tokens), float(wall_ms), float(p["pred"]), int(p["rows"]), float(p["pred_cap"]), float(p["deadline"]), float(p["bound"]),
                over, p.get("rule", "-"), w, float(p.get("a", 0.0)), float(p.get("b", 0.0)), int(p.get("n", 0)), p.get("src", "-"), r, cls)
    try:  # formhp-feffect-1102 (strand 6): FEATURE-EFFECT name=pdconc-deadline
        from flliper.srt import feature_effect_lines as _fel

        _fel.pdconc_pass(int(tokens), float(wall_ms), p, float(over))
        if p.get("curve"):   # formhp-pdcurve-1103: the curve's own prediction error, per curve-priced pass
            _fel.pdconc_curve_pass(float(wall_ms), float(p.get("pred", 0.0) or 0.0))
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    try:  # formhp-tailsum-1103 v2/v3: FEATURE-EFFECT tail-sum -- a joined pass's measured wall against its bound's base, a plain
        # deadline pass's residual against its prediction (the joined passes' overrun is measured against the plain passes' residual)
        from flliper.srt import formhp_tailsum_effect as _tsfx

        if int(p.get("tailsum", 0) or 0) > 0:
            _tsfx.note_pass(float(wall_ms), float(p.get("tailsum_base", p["deadline"])), float(p["deadline"]), int(p["tailsum"]))
        elif not excluded:
            _tsfx.note_plain(float(wall_ms), float(p.get("pred", 0.0) or 0.0), float(p["deadline"]))
    except Exception:  # noqa: BLE001 -- an instrument
        pass


#: robust line: pairs of rounds at least this far apart in width give a slope
ROBUST_PAIR_SPREAD = 1.5
#: robust line: the intercept is this quantile of the residuals y - b x -- the MEDIAN (review 27c: the deadline is a promise to the
#: decode; the lower quartile under-priced a typical pass by median - q25 and every pass overshot by that). A slow round still moves
#: the median by at most one rank.
ROBUST_A_QUANTILE = 0.5


def robust_line(points: Sequence[Tuple[int, float]]) -> Optional[Tuple[float, float]]:
    """formhp-k4-robust-1102 (review 27b): (a ms, b ms/row) of the serial prefill, robust against slow rounds. The slope is the
    Theil-Sen median over pairs at least ``ROBUST_PAIR_SPREAD`` apart in width, the intercept the ``ROBUST_A_QUANTILE`` residual.
    Least squares let one 4140 ms 64-row round lift a -> the a/b floor -> every serial pass ~2a long exactly when the host is slow.
    Same gate as ChunkFit's line (``PREFILL_FIT_MIN_ROUNDS`` rounds, ``PREFILL_FIT_MIN_SPREAD`` width spread); None otherwise."""
    from flliper.srt import formhp_chunk_fit as _CF

    pts = [(float(t), float(w)) for t, w in points if t > 0]
    if len(pts) < _CF.PREFILL_FIT_MIN_ROUNDS:
        return None
    xs = [x for x, _y in pts]
    if min(xs) <= 0 or max(xs) / min(xs) < _CF.PREFILL_FIT_MIN_SPREAD:
        return None
    slopes = []
    for i in range(len(pts)):
        xi, yi = pts[i]
        for j in range(i + 1, len(pts)):
            xj, yj = pts[j]
            if max(xi, xj) >= ROBUST_PAIR_SPREAD * min(xi, xj):
                slopes.append((yj - yi) / (xj - xi))
    if not slopes:
        return None
    slopes.sort()
    n = len(slopes)
    b = slopes[n // 2] if n % 2 else 0.5 * (slopes[n // 2 - 1] + slopes[n // 2])
    if not b > 0.0:
        return None
    res = sorted(y - b * x for x, y in pts)
    q = ROBUST_A_QUANTILE * (len(res) - 1)
    lo = int(q)
    a = res[lo] + (res[min(lo + 1, len(res) - 1)] - res[lo]) * (q - lo)
    return max(0.0, float(a)), float(b)


def serial_rounds() -> List[Tuple[int, float]]:
    return list(_SERIAL_ROUNDS)


#: formhp-k5-line-1102: the last MEASURED serial line [a, b] -- once there is one the deadline never falls back to the seed
_LINE_KEPT: List[float] = []


def side_rounds() -> List[Tuple[int, float]]:
    return list(_SIDE_ROUNDS)


def reset_serial_rounds_for_tests() -> None:
    _SERIAL_ROUNDS.clear()
    _SIDE_ROUNDS.clear()
    _PLAIN_ROUNDS.clear()
    _SERIAL_SKIPS.clear()
    _SERIAL_IN_LINE.clear()
    _LINE_KEPT.clear()
    _ROUND_LATCH.clear()
    _PROMISE.clear()
    _deadline_said[0] = None
    _CURVE.clear()
    _CURVE_WHY[0] = ""
    _CURVE_DETAIL[0] = ""
    _curve_n[0] = 0
    _curve_said[0] = ""
    _FIT_UNKNOWN[0] = 0
    _FIT_UNSETTLED[0] = 0
    _SIGMA_KEPT.clear()
    _DECISION_DEPTH[0] = 0
    _LAST_SERIAL[0] = None
    _LAST_BOUND[0] = None


def serial_line() -> Tuple[float, float, str]:
    """(a ms, b ms/row, source) of the serial prefill: the robust line (:func:`robust_line`, Theil-Sen slope, lower-quartile intercept)
    over the plain serial rounds; until that is a measurement ChunkFit's seed line (COPY_WAIT_SEED_LINE, formb196 64-row chunks)
    anchored on the rounds measured so far, named as seed."""
    from flliper.srt import formhp_chunk_fit as _CF

    pts = list(_SERIAL_ROUNDS)
    line = robust_line(pts)
    if line is not None:
        _LINE_KEPT[:] = [float(line[0]), float(line[1])]
        return float(line[0]), float(line[1]), f"measured n={len(pts)} robust"
    if _LINE_KEPT:
        # formhp-k5-line-1102: once measured, never the seed again. The ring lost its width spread (145213: at 75 % of the boot all 64
        # rounds were the 1920-row deadline width -> robust_line None): the slope stays the last measured one, the intercept follows the
        # current rounds (their median residual, the same rule as robust_line's) -- a slower or faster host moves a, a gate that only
        # sees one width cannot move b.
        b = _LINE_KEPT[1]
        if len(pts) >= _CF.PREFILL_FIT_MIN_ROUNDS:
            res = sorted(float(w) - b * float(t) for t, w in pts if t > 0)
            q = ROBUST_A_QUANTILE * (len(res) - 1)
            lo = int(q)
            a = res[lo] + (res[min(lo + 1, len(res) - 1)] - res[lo]) * (q - lo)
            return max(0.0, float(a)), float(b), f"measured a n={len(pts)} + kept b (no width spread)"
        return float(_LINE_KEPT[0]), float(b), f"kept (n={len(pts)} since)"
    a, b = _CF.COPY_WAIT_SEED_LINE
    if pts:
        # no line yet (fewer than 8 rounds, or widths within 2x of each other -- the serial rounds before were all
        # 6592-9423 rows): the seed's fixed cost, the slope from the measured rounds (median (wall - a) / rows), never below the
        # seed's slope -- the bare seed (b 0.15) put a 1000 ms deadline at 4672 rows, 1.4 s on that boot's line (a 528, b 0.19)
        per = sorted((float(w) - float(a)) / float(t) for t, w in pts if t > 0)
        b_m = per[len(per) // 2] if per else float(b)
        return float(a), max(float(b), b_m), f"seed a + measured b (serial rounds n={len(pts)}, no line yet)"
    return float(a), float(b), "seed (no serial round yet)"


#: formhp-k5-line-1102 (review 52): the POLICY weighting of the two relative losses the efficiency rule balances, (decode, prefill).
#: The width follows the MEASURED a and b; HOW MUCH a unit of decode stall counts against a unit of prefill rate is a choice, not a
#: measurement -- 1:1 (equal) is the line's choice, named in every decision / pass line beside the deadline and decode_share for the user
#: to set. General form: w_d x W / a = w_p x W / (W - a) -> W = a x (1 + w_p / w_d), rows = a x (w_p / w_d) / b; 1:1 -> W = 2a.
EFFICIENCY_WEIGHT: Tuple[float, float] = (1.0, 1.0)


def efficiency_weight_label() -> str:
    wd, wp = EFFICIENCY_WEIGHT
    return f"{'equal' if wd == wp else 'set'}(decode:prefill {wd:g}:{wp:g})"


def deadline_rows(deadline: float, a: float, b: float, page: int, cap: int, reserved_ms: float = 0.0) -> Tuple[int, str]:
    """The serial chunk width for ``deadline`` ms on the line ``a + b x rows``, in pages, at most ``cap``; the reason starts with the
    rule that decided: ``deadline`` or ``efficiency``. ``reserved_ms`` (formhp-k5-reserve-1102, strand 6): fixed ms the same pass carries
    beyond the chunk (the short picks' fixed cost R): the deadline rule fits ``a + R + b x rows`` into the deadline; the efficiency width is
    the long chunk's own (independent of R, review 52b) and the pass wall adds R once.

    DEADLINE rule: the widest chunk whose predicted wall stays within the deadline, ``(deadline - a) / b`` rows.
    EFFICIENCY rule (formhp-k5-line-1102, replaces the unexplained "floor"): every chunk pays ``a`` whatever its width (Form B streams the
    cold experts once per chunk), so the decode can never wait less than ``a`` and the prefill keeps the share ``1 - a / W`` of its row
    rate in a chunk of wall ``W``. Narrowing the chunk trades one for the other: the decode's stall against its unavoidable minimum is
    ``W / a``, the prefill's rate against its best ``W / (W - a)``. Weighted by :data:`EFFICIENCY_WEIGHT` (a POLICY, review 52: 1:1 =
    neither side loses more, relative, than the other) the balance ``w_d W / a = w_p W / (W - a)`` gives ``W = a (1 + w_p / w_d)``; at 1:1
    ``W = 2a``, ``a / b`` rows. The width follows the MEASURED ``a`` and ``b`` (boot 145213: a=847 ms, b=0.2105 ms/row -> 4022 rows,
    ~1.7 s, where the deadline rule gives 728 rows at an 85 % fixed share). The deadline rule decides while its width is at least the
    efficiency width (at 1:1: ``a <= deadline / 2``); the two meet there, so the width is continuous in ``a``. A floor on narrowing, never a
    cap on width."""
    page = max(1, int(page))
    cap = max(page, int(cap))
    if not b > 0.0:
        return cap, "line flat"
    res_ms = max(0.0, float(reserved_ms))
    wd, wp = EFFICIENCY_WEIGHT
    r_dead = (float(deadline) - float(a) - res_ms) / float(b)
    # Review 52b: the short picks' fixed cost R belongs to the SHORTS, not to the long chunk's efficiency point -- the long chunk keeps
    # its own balance width (independent of R) and the pass wall adds R once (W = a (1 + w_p / w_d) + R); widening the long chunk by R / b
    # would make the decode wait 2 (a + R), R counted twice
    r_eff = float(a) * (float(wp) / float(wd)) / float(b)
    res = f" (+ reserved {res_ms:.0f} ms of short picks)" if res_ms > 0.0 else ""
    why = "deadline" + (f": a + reserved = {float(a) + res_ms:.0f} ms{res}" if res else "")
    r = r_dead
    if r_dead < r_eff:
        r = r_eff
        w_ms = float(a) * (1.0 + float(wp) / float(wd)) + res_ms
        why = (f"efficiency weight={efficiency_weight_label()}: fixed part a={float(a):.0f} ms{res} -> W={w_ms:.0f} ms, the width where the "
               f"decode's stall over its minimum and the prefill's rate loss balance at that weight (the deadline width "
               f"{max(0.0, r_dead):.0f} rows would pay {100.0 * min(1.0, (float(a) + res_ms) / max(float(deadline), 1e-9)):.0f} % fixed)")
    rows = int(r) // page * page
    return max(page, min(cap, rows)), why


# ---------------------------------------------------------------------------------------------------------------------------
# formhp-pdcurve-1103: the deadline / efficiency width priced on the MEASURED pass curve (per width bucket, per prefix depth)
# ---------------------------------------------------------------------------------------------------------------------------
#: Why (boot 230au, boot_weg2_..._bae6650708_1103_051439.D.log): a Form B pass's wall is NOT a + b x rows. Its fixed floor (dense layers,
#: host orchestration, the whole-prefix KV staging, the experts every chunk routes to) is ~0.5 s even at 64 rows (496-562 ms),
#: the cold-expert ramp makes it steep up to ~700 rows (256 rows ~670 ms, 576-704 rows ~1290 ms at 236-262k, 05:47-05:49)
#: and it flattens once every cold expert streams anyway (8192 rows 2.0-2.4 s, 05:41-05:45; Basalt generate.cpp:8922-8924 "past a few
#: thousand tokens a chunk's cost per token stops falling (its experts stream once whatever its size)"). The robust LINE over a ring
#: the deadline itself fills with narrow chunks is the secant of the ramp: a fell 1149 -> 70 ms and b rose 0.17 -> 1.92 ms/row between
#: 05:22 and 05:49 (FORMHP-PDCONC-DEADLINE lines), so the rule priced 128 rows at 316 ms (real 440-720 ms) and 8192 rows at 15.8 s
#: (real 2.4 s) -- it chose ever narrower chunks that still missed the deadline, and the efficiency rule (W = 2a) collapsed with a.
#: The curve: serial rounds (the same rounds the line takes) kept per log2 width bucket (wide measurements are not flushed by narrow
#: ones), a measured depth term depth x (s + q x rows) (s = the KV staging card ms per staged cell, measured per round; q = the rest,
#: which grows with the chunk: Theil-Sen over same-bucket, similar-width round pairs at different depths -- depth_model), bucket
#: medians made non-decreasing (pool adjacent violators), linear between points, flat below the narrowest point (no claimed saving
#: below a measurement), the last segment's slope beyond the widest (an over-estimate on a concave curve). The width rule is the line
#: rule generalised, decision for decision: the DEADLINE width = the widest chunk whose predicted wall S + f(r) + R stays within the
#: deadline; the EFFICIENCY width minimises (w_d + w_p) ln W(r) - w_p ln r (= the w_d W / a = w_p W / (W - a) balance of deadline_rows:
#: on a line it is exactly r = a w_p / (w_d b)); the wider of the two. No precision effect: only the chunk width changes.
CURVE_KEEP = 8
#: rounds a bucket needs before it is a curve point (its median then survives one slow round)
CURVE_MIN_N = 3
#: points the curve needs, and the width spread between its narrowest and widest point
CURVE_MIN_POINTS = 2
CURVE_MIN_SPREAD = 2.0
#: two same-bucket rounds at least this many prefix cells apart give a depth slope (formhp-pdcurve-1103 depth_model)
DEPTH_MIN_SPREAD = 32768
#: per width bucket: (rows, wall ms, staged prefix cells, staging card ms, mode) -- mode = the cold stream's mode the round RAN in
#: ('routed' / 'stream_all', formhp_cold_stream.StreamAllPolicy.begin_round) or None = unknown (a unit context)
_CURVE: Dict[int, List[Tuple[int, float, int, float, Optional[str]]]] = {}
_SIGMA_KEPT: List[float] = []
#: the prefix depth of the last curve-priced decision (the FEATURE-EFFECT physics reads the curve there)
_DECISION_DEPTH: List[int] = [0]
#: the serial round the coming decode turn follows (rows, wall ms) -- read by the FEATURE-EFFECT line in _close_turn
_LAST_SERIAL: List[Optional[Tuple[int, float]]] = [None]
#: (tokens, bound ms) of the last pass the deadline rule bound -- read once by ``_close_turn`` (the turn that follows it)
_LAST_BOUND: List[Optional[Tuple[int, float]]] = [None]
#: tolerance of a pass against its bound (the curve's own error band, = feature_effect_lines.PD_PRED_TOL)
BOUND_TOL = 0.25
#: decisions whose riding picks could not be told (``short_fitting_ms`` None): the planned reservation was kept
_FIT_UNKNOWN: List[int] = [0]
#: reserve-fit decisions that did not settle within RESERVE_FIT_STEPS (the planned reservation's width stood)
_FIT_UNSETTLED: List[int] = [0]
#: Package 2 (review M2): steps of the reserve-fit fixpoint
RESERVE_FIT_STEPS = 3
#: why the last ``pass_curve`` returned None ("" = it priced); said once per change on the DEADLINE decision
_CURVE_WHY: List[str] = [""]
#: the inputs behind the last reason (counts change every round: they are said with the reason, never part of it)
_CURVE_DETAIL: List[str] = [""]
#: decisions since the reason was last said (said again every CURVE_WHY_EVERY)
_curve_n: List[int] = [0]
CURVE_WHY_EVERY = 256
_curve_said: List[str] = [""]


def deadline_caps_width() -> bool:
    """FLLIPER_FORMHP_DEADLINE_CAPS_WIDTH (default OFF since Plan v4 / the rule 03.11., Basalt 1:1): the decode deadline does NOT cap the chunk width.
    Basalt's chunk is the fewest equal parts of at most the memory cap (generate.cpp:8922-8926, ``read_cap``); the decode runs AFTER the chunk for
    decode_share (0.5) x its measured time (generate.cpp:9018) -- one longer pause instead of many short ones (24k new tokens).
    With a fixed cost a ~ 800 ms per pass every cap to 1-2k rows multiplies it (230ba: 105 passes
    with > 20k pending ran at a median of 1473 rows, 1367 tok/s against 4578 tok/s in 230az). 1 = the capping rules of d74c0e751 (deadline / efficiency width
    on the measured curve, tail, reserve fit) -- the A/B reference. The curve stays: it PRICES the pass the prediction check and the turn report
    (``pdconc-curve``, ``pdconc-deadline``) use, it is no ceiling."""
    return _env("FLLIPER_FORMHP_DEADLINE_CAPS_WIDTH", "0").strip().lower() in ("1", "true", "yes", "on")


def curve_on() -> bool:
    """FLLIPER_FORMHP_PDCONC_CURVE (default on, formhp-pdcurve-1103): 0 = the robust serial line prices the width (the old rule)."""
    return _env("FLLIPER_FORMHP_PDCONC_CURVE", "1").strip().lower() not in ("0", "false", "off", "no")


def reserve_fit_on() -> bool:
    """FLLIPER_FORMHP_PDCONC_RESERVE_FIT (default on, formhp-pdcurve-1103): the short picks' fixed cost counts only for the picks that fit
    the width it yields (formhp_short_first.fitting_reserved_ms); 0 = every planned pick counts (the old reservation)."""
    return _env("FLLIPER_FORMHP_PDCONC_RESERVE_FIT", "1").strip().lower() not in ("0", "false", "off", "no")


def _round_mode(tokens: int) -> Optional[str]:
    """Paket 2b: the cold-stream mode the round that just ended RAN in (``formhp_cold_stream.take_round_mode``: set at the round's first window by
    StreamAllPolicy.begin_round, consumed here); None = unknown / no policy."""
    try:
        import sys as _sys

        cs = _sys.modules.get("flliper.srt.layers.moe.formhp_cold_stream")
        fn = getattr(cs, "round_mode_for", None) if cs is not None else None
        return None if fn is None else fn(tokens)
    except Exception:  # noqa: BLE001
        return None


def _round_depth() -> Tuple[int, float]:
    """(staged prefix depth in cells, staging card ms or -1) of the round that just ended (formhp_kvstream.ATT_LAST, consumed); (0, 0.0) =
    none staged / no take."""
    try:
        import sys as _sys

        kv = _sys.modules.get("flliper.srt.formhp_kvstream")
        last = getattr(kv, "ATT_LAST", None) if kv is not None else None
        if not last:
            return 0, 0.0
        d, st = int(last.get("n_max", 0) or 0), float(last.get("stage_card_ms", -1.0))
        last.clear()
        return max(0, d), st
    except Exception:  # noqa: BLE001
        return 0, 0.0


def note_curve_round(tokens: int, wall_ms: float, depth: int, stage_ms: float = 0.0, mode: Optional[str] = None) -> None:
    t = int(tokens)
    if t <= 0 or not float(wall_ms) > 0.0:
        return
    ring = _CURVE.setdefault(t.bit_length() - 1, [])
    ring.append((t, float(wall_ms), max(0, int(depth)), float(stage_ms), mode))
    del ring[:-CURVE_KEEP]


def mode_of_rows(rows: float) -> Optional[str]:
    """Paket 2b (curve per mode): the cold-stream mode a pass of ``rows`` rows runs in under the threshold in force
    (``formhp_cold_stream.mode_for_rows``: the active StreamAllPolicy's threshold, else the fixed FLLIPER_FORMHP_COLD_STREAM_ALL_MIN); None = unknown."""
    try:
        import sys as _sys

        cs = _sys.modules.get("flliper.srt.layers.moe.formhp_cold_stream")
        fn = getattr(cs, "mode_for_rows", None) if cs is not None else None
        return None if fn is None else fn(float(rows))
    except Exception:  # noqa: BLE001
        return None


def curve_view(curve: Optional[Dict[int, List[Tuple]]] = None, mode_of: Optional[Any] = None) -> Tuple[Dict[int, List[Tuple[int, float, int, float]]], int]:
    """Paket 2b: the curve rounds per width bucket as 4-tuples, each bucket restricted to the rounds that ran in the mode its width would run in NOW
    (``mode_of(median rows of the bucket)``: below the stream-all threshold routed, above it stream-all -- the two modes have different price curves,
    230au: 448-640 rows routed 824 ms against stream-all 1285 ms at the same width). A bucket with fewer than CURVE_MIN_N rounds of its mode keeps
    all its rounds (counted as ``mixed`` = the second value); a round of unknown mode (None) counts for either."""
    cv = _CURVE if curve is None else curve
    mo = mode_of_rows if mode_of is None else mode_of
    out: Dict[int, List[Tuple[int, float, int, float]]] = {}
    mixed = 0
    for b, ring in cv.items():
        want = mo(_median([e[0] for e in ring])) if ring else None
        sel = [e for e in ring if want is None or len(e) < 5 or e[4] in (None, want)]
        if len(sel) < CURVE_MIN_N and len(ring) >= CURVE_MIN_N:
            sel, mixed = list(ring), mixed + 1
        out[b] = [tuple(e[:4]) for e in sel]
    return out, mixed


def _median(v: Sequence[float]) -> float:
    s = sorted(float(x) for x in v)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


#: two rounds of one bucket give a depth slope only when their widths are this close (inside a bucket the width may differ 2x)
DEPTH_PAIR_ROWS = 1.25
#: rounds this deep (cells) or deeper give a staging cost per cell
DEPTH_STAGE_MIN = 8192


def _plain(curve: Dict[int, List[Tuple]]) -> Dict[int, List[Tuple[int, float, int, float]]]:
    return {b: [tuple(e[:4]) for e in ring] for b, ring in curve.items()}


def depth_model(curve: Optional[Dict[int, List[Tuple[int, float, int, float]]]] = None) -> Tuple[float, float, str]:
    """(s ms per staged cell, q ms per staged cell and row, source) of the depth term ``depth x (s + q x rows)``:

    * ``s`` -- the whole-prefix KV staging, MEASURED per round (formhp_kvstream staging card ms / staged cells), the median;
    * ``q`` -- the rest of the depth cost, which grows with the chunk (attention rows x depth): Theil-Sen over pairs of rounds of the same
      width bucket, within DEPTH_PAIR_ROWS in width and DEPTH_MIN_SPREAD cells apart, each ``(d wall / d depth - s) / rows``.

    230au: 7616 rows 2525 ms at 251k, 7744 rows 3525 ms at 440k (~5.3 ms per 1k cells) with staging 380-495 card ms at
    393-525k (~0.5-0.95 ms per 1k cells); 832 rows ~1230 ms at 125k, ~1700 ms at 520k (~1.2 ms per 1k cells, staging 247 ms at 520k).
    Kept once measured; (0, 0) 'unmeasured' before (then f keeps the rounds' own depths)."""
    cv = _plain(_CURVE if curve is None else curve)   # the depth term is mode-independent: every round counts
    per = [st / d for ring in cv.values() for _t, _w, d, st in ring if d >= DEPTH_STAGE_MIN and st >= 0.0]
    s_stage = max(0.0, _median(per)) if per else None
    qs = []
    for ring in cv.values():
        for i in range(len(ring)):
            for j in range(i + 1, len(ring)):
                (ti, wi, di, _si), (tj, wj, dj, _sj) = ring[i], ring[j]
                if abs(dj - di) >= DEPTH_MIN_SPREAD and max(ti, tj) <= DEPTH_PAIR_ROWS * min(ti, tj):
                    qs.append(((wj - wi) / float(dj - di) - (s_stage or 0.0)) / (0.5 * (ti + tj)))
    q = max(0.0, _median(qs)) if qs else None
    kept = curve is None and len(_SIGMA_KEPT) == 2
    if s_stage is None and kept:
        s_stage = _SIGMA_KEPT[0]
    if q is None and kept:
        q = _SIGMA_KEPT[1]
    src = (f"staging {'measured n=%d' % len(per) if per else ('kept' if kept and s_stage else 'unmeasured')}, "
           f"rows-term {'measured pairs=%d' % len(qs) if qs else ('kept' if kept and q else 'unmeasured')}")
    s_stage, q = float(s_stage or 0.0), float(q or 0.0)
    if curve is None and (per or qs):
        _SIGMA_KEPT[:] = [s_stage, q]
    return s_stage, q, src


def _pav(points: List[List[float]]) -> List[Tuple[float, float]]:
    """Pool adjacent violators: [rows, y, n] sorted by rows -> non-decreasing y (n-weighted); every width keeps its own x."""
    blocks: List[List[Any]] = []   # [y_sum_w, w, rows list]
    for r, y, n in points:
        blocks.append([y * n, n, [r]])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            b = blocks.pop()
            blocks[-1][0] += b[0]
            blocks[-1][1] += b[1]
            blocks[-1][2] += b[2]
    out: List[Tuple[float, float]] = []
    for blk in blocks:
        for r in blk[2]:
            out.append((float(r), blk[0] / blk[1]))
    return out


def pass_curve(depth: int = 0, curve: Optional[Dict[int, List[Tuple[int, float, int, float]]]] = None) -> Optional[Dict[str, Any]]:
    """The measured pass curve AT ``depth`` (staged prefix cells): {points [(rows, W ms)], s, q, sigma_src, n, depth} or None (too few
    buckets / spread). Per bucket: rows median, f = median(wall - round depth x (s + q x round rows)), W = f + depth x (s + q x rows); then
    non-decreasing in width (PAV). The depth term is linear in rows, so W stays piecewise linear through the bucket points."""
    cv, mixed = curve_view() if curve is None else (_plain(curve), 0)   # Paket 2b: per bucket the rounds of the mode its width runs in
    buckets = [b for b in sorted(cv) if len(cv[b]) >= CURVE_MIN_N]
    if len(buckets) < CURVE_MIN_POINTS:
        _CURVE_WHY[0] = "too_few_buckets"
        _CURVE_DETAIL[0] = (f"{len(buckets)} width buckets with >= {CURVE_MIN_N} rounds (need {CURVE_MIN_POINTS}); rounds per bucket "
                            + ",".join(f"2^{b}:{len(r)}" for b, r in sorted(cv.items())))
        return None
    s_stage, q, src = depth_model(curve)
    dep = max(0, int(depth))
    pts, n_all = [], 0
    for b in buckets:
        ring = cv[b]
        r = _median([t for t, _w, _d, _s in ring])
        f = _median([w - d * (s_stage + q * t) for t, w, d, _s in ring])
        pts.append([r, f + dep * (s_stage + q * r), float(len(ring))])
        n_all += len(ring)
    merged: List[List[float]] = []   # neighbouring buckets whose widths sit within DEPTH_PAIR_ROWS are one width class (7876 / 8192 rows)
    for p in pts:
        if merged and p[0] <= DEPTH_PAIR_ROWS * merged[-1][0]:
            m, w = merged[-1], merged[-1][2] + p[2]
            merged[-1] = [(m[0] * m[2] + p[0] * p[2]) / w, (m[1] * m[2] + p[1] * p[2]) / w, w]
        else:
            merged.append(list(p))
    pts = merged
    if len(pts) < CURVE_MIN_POINTS or pts[0][0] <= 0 or pts[-1][0] / pts[0][0] < CURVE_MIN_SPREAD:
        _CURVE_WHY[0] = "width_spread_too_small"
        _CURVE_DETAIL[0] = (f"{len(pts)} width class(es), narrowest {pts[0][0]:.0f} widest {pts[-1][0]:.0f} rows "
                            f"(need {CURVE_MIN_POINTS} classes spread >= x{CURVE_MIN_SPREAD:g})")
        return None
    _CURVE_WHY[0] = ""
    return {"points": _pav(pts), "s": s_stage, "q": q, "sigma_src": src, "n": n_all, "depth": dep, "mixed": mixed}


def _segments(points: Sequence[Tuple[float, float]], cap: float) -> List[Tuple[float, float, float, float]]:
    """(r_lo, r_hi, alpha, beta) pieces of W on [0, cap]: flat below the first point, linear between points, beyond the widest point the
    chord over its last halving (from rows/2 to rows, interpolated) -- two neighbouring points a few hundred rows apart would make that slope
    noise; on a concave curve the chord over-estimates the marginal cost beyond."""
    segs = []
    r0, f0 = points[0]
    segs.append((0.0, r0, f0, 0.0))
    for (ra, fa), (rb, fb) in zip(points, points[1:]):
        if rb <= ra:
            continue
        beta = max(0.0, (fb - fa) / (rb - ra))
        segs.append((ra, rb, fa - beta * ra, beta))
    rl, fl = points[-1]
    if cap > rl:
        half = 0.5 * rl
        f_half = f0
        for lo, hi, al, be in segs:
            if lo <= half <= hi:
                f_half = al + be * half
                break
        beta = max(0.0, (fl - f_half) / max(rl - half, 1e-9)) if rl > r0 else 0.0
        segs.append((rl, float(cap), fl - beta * rl, beta))
    return segs


def curve_cost(points: Sequence[Tuple[float, float]], r: float, cap: float = 1e12) -> float:
    for lo, hi, al, be in _segments(points, max(cap, r)):
        if lo <= r <= hi:
            return al + be * r
    return points[-1][1]


def curve_rows(deadline: float, curve: Dict[str, Any], page: int, cap: int,
               reserved_ms: float = 0.0) -> Tuple[int, str, float, float, float]:
    """(rows, why, predicted pass wall incl. reserved, a_loc, b_loc) on the measured curve; see the block comment. a_loc / b_loc = the curve's
    chord from rows to 2 x rows (the price the tail rules extend by -- an over-estimate beyond on a concave curve)."""
    page = max(1, int(page))
    cap = max(page, int(cap))
    pts = curve["points"]
    s_ms = 0.0   # the depth term is inside the points (pass_curve(depth))
    res = max(0.0, float(reserved_ms))
    wd, wp = EFFICIENCY_WEIGHT
    segs = _segments(pts, float(cap))

    def w0(r: float) -> float:
        for lo, hi, al, be in segs:       # the pieces are built ONCE per decision (``curve_cost`` rebuilt them in each of ~30 calls)
            if lo <= r <= hi:
                return s_ms + al + be * r
        return s_ms + pts[-1][1]

    # DEADLINE width: the widest r with S + f(r) + R <= deadline (f non-decreasing: the last piece that admits it decides)
    r_dead = 0.0
    for lo, hi, al, be in segs:
        lo_c, hi_c = max(lo, float(page)), min(hi, float(cap))
        if hi_c < lo_c:
            continue
        if s_ms + al + be * lo_c + res > deadline:
            continue
        r_dead = max(r_dead, hi_c if be <= 0.0 else min(hi_c, (deadline - res - s_ms - al) / be))
    # EFFICIENCY width: argmin (wd + wp) ln W0(r) - wp ln r, per piece exact (stationary point r* = wp (S + alpha) / (wd beta))
    cands = {float(page), float(cap)}
    for lo, hi, al, be in segs:
        lo_c, hi_c = max(lo, float(page)), min(hi, float(cap))
        if hi_c < lo_c:
            continue
        cands.update((lo_c, hi_c))
        if be > 0.0 and s_ms + al > 0.0:
            cands.add(min(hi_c, max(lo_c, wp * (s_ms + al) / (wd * be))))

    def j(r: float) -> float:
        return (wd + wp) * math.log(max(w0(r), 1e-9)) - wp * math.log(max(r, 1.0))

    r_eff = min(sorted(cands), key=lambda r: (round(j(r), 12), -r))
    r = r_dead
    pts_txt = ",".join(f"{int(x)}:{y:.0f}" for x, y in pts)   # W at this depth
    dep = (f"depth {int(curve.get('depth', 0))} cells x (s {float(curve['s']) * 1e3:.3f} + q {float(curve['q']) * 1e6:.4f}e-3 x rows) "
           f"ms/1k cells ({curve['sigma_src']})")
    rr = f" + reserved {res:.0f} ms of short picks" if res > 0.0 else ""
    why = f"deadline (curve): S + f(r){rr} <= {float(deadline):.0f} ms; {dep}; curve rows:ms {pts_txt} n={int(curve['n'])} mixed_buckets={int(curve.get('mixed', 0))}"
    if r_dead < r_eff:
        r = r_eff
        why = (f"efficiency (curve) weight={efficiency_weight_label()}: argmin (w_d+w_p) ln W - w_p ln r -> W={w0(r_eff):.0f} ms{rr} "
               f"(the deadline width {int(r_dead)} rows would pay W={w0(max(r_dead, float(page))):.0f} ms for {int(r_dead)} rows); {dep}; "
               f"curve rows:ms {pts_txt} n={int(curve['n'])} mixed_buckets={int(curve.get('mixed', 0))}")
    rows = max(page, min(cap, int(r) // page * page))
    r2 = float(min(cap, max(rows + page, 2 * rows)))
    b_loc = max(0.0, (w0(r2) - w0(float(rows))) / (r2 - rows)) if r2 > rows else segs[-1][3]
    a_loc = w0(float(rows)) - b_loc * rows
    return rows, why, w0(float(rows)) + res, a_loc, b_loc


def curve_rate_best(limit_rows: Optional[int] = None) -> float:
    """The best prefill rows/s the measured curve offers at the last decision's depth (0.0 = no curve) -- the physics of the FEATURE-EFFECT line: no pass
    reads faster than its own curve. Package 2 (Plan v4): ``limit_rows`` = the rows the pass really had (a 225-row request cannot ride a 3158-row point's
    rate; 230ba compared its p50 of 178 rows/s with the best point's 1384 and read IMPL_GAP for a request-size limit): the best of the points up to
    ``limit_rows`` and of the pass's own size on the curve."""
    try:
        cv = pass_curve(_DECISION_DEPTH[0])
        if cv is None:
            return 0.0
        pts = [(r, f) for r, f in cv["points"] if f > 0.0]
        if limit_rows is not None and int(limit_rows) > 0:
            lim = float(limit_rows)
            own = curve_cost(cv["points"], lim)
            cands = [r / f * 1e3 for r, f in pts if r <= lim]
            if own > 0.0:
                cands.append(lim / own * 1e3)
            return max(cands) if cands else 0.0
        return max(r / f * 1e3 for r, f in pts)
    except Exception:  # noqa: BLE001
        return 0.0


def curve_on_line() -> str:
    """The ON line's text (selftest): the switches and the curve's input constants."""
    return (f"width_cap={'ON (A/B)' if deadline_caps_width() else 'off (Basalt 1:1: memory fit + equal parts, decode 0.5 x chunk time)'} "
            f"curve={'on' if curve_on() else 'off'} reserve_fit={'on' if reserve_fit_on() else 'off'} "
            f"curve_per_mode=on deadline_ms={deadline_ms():.0f} "
            f"weight={efficiency_weight_label()} decode_share={decode_share():.2f} keep/bucket={CURVE_KEEP} min_n={CURVE_MIN_N} "
            f"min_points={CURVE_MIN_POINTS} min_spread={CURVE_MIN_SPREAD:g} depth_min_spread={DEPTH_MIN_SPREAD} depth_pair_rows={DEPTH_PAIR_ROWS:g} "
            f"depth_stage_min={DEPTH_STAGE_MIN} depth term=depth x (staging/cell measured + q x rows) "
            f"buckets=log2(rows) "
            f"source=serial PREFILLCLOCK rounds (swap/fill in, graph/layerpf/room out) + staged prefix depth (formhp_kvstream)")


def short_reserved_ms(sched: Any, cap: int, page: int) -> float:
    """formhp-k5-reserve-1102 (review 52, the interface with strand 6 (e)): the measured fixed cost the coming serial pass's SHORT picks
    add to its wall (``formhp_short_first.reserved_ms``: sum of their short_fixed_ms; their rows are inside ``b x rows``), so the pass wall
    ``a + reserved + b x rows`` stays within the bound. Asked by :func:`pass_deadline_rows` only when the deadline applies (decoding seats,
    serial pass). 0.0 when the module is missing (import guard), raises, or reports nothing -- never raises."""
    try:
        from flliper.srt import formhp_short_first as _sf

        v = float(_sf.reserved_ms(sched, int(cap), int(page)))
    except Exception:  # noqa: BLE001 -- no short-first module / no picks known: the deadline as it is
        return 0.0
    return v if v > 0.0 and v == v else 0.0


def side_takes_chunk(sched, rest_rows: int) -> bool:
    """The coming chunk runs on the side lane beside the decoding seats (stage 1b-S): the seats then keep decoding while it runs
    and the deadline does not narrow it. Mirrors :meth:`SideDriver.eligible` on the facts known before the pass is built."""
    try:
        if not side_overlap_expected(sched, int(rest_rows)):
            return False
        if not getattr(sched, "enable_overlap", False):
            return False
        d = sched.__dict__.get("_formhp_pdconc_side") if hasattr(sched, "__dict__") else None
        if d is not None and getattr(d, "last_kind", "side") == "off":
            return False  # the lane declined its last chunk (a missing adapter, a switch): this one runs serially too
        from flliper.srt import formhp_round_transient as _frt

        return not (_frt.switch_on() and not _frt.measured())
    except Exception:  # noqa: BLE001 -- unreadable: the chunk is treated as serial (the deadline holds)
        return False


_seed_cap_said = [False]


def seed_cap_off() -> bool:
    """formhp-noseedcap-1102: True (default) = a seed serial line never caps a pass beside a decode. FLLIPER_FORMHP_PDCONC_SEED_CAP=1
    restores the seeded cap."""
    return _env("FLLIPER_FORMHP_PDCONC_SEED_CAP", "0").strip().lower() in ("0", "false", "off", "no", "")


#: formhp-pdtail-1103 (decision 03.11.):
#: the share of the decode deadline a tail may add on top of the deadline chunk
TAIL_OVERRUN_FRAC = 0.10
#: decisions that took the whole remainder by the tail rule (named on the DEADLINE line)
_TAIL_N = [0]


def tail_on() -> bool:
    """formhp-pdtail-1103: FLLIPER_FORMHP_PDCONC_TAIL (default on, rule 14.10.) -- 0 = the remainder is split at the deadline width
    whatever its size."""
    return _env("FLLIPER_FORMHP_PDCONC_TAIL", "1").strip().lower() not in ("0", "false", "off", "no")


def tail_rows(rest: int, rows: int, cap: int, page: int, d: float, a: float, b: float, reserved: float) -> Optional[Tuple[int, str]]:
    """formhp-pdtail-1103: the whole remainder as ONE chunk when the tail it absorbs overruns the decode deadline by at most
    ``TAIL_OVERRUN_FRAC`` x deadline -- measured against what the deadline chunk itself already costs (a chunk whose fixed part alone
    passes the deadline is not charged for that again). Splitting a small tail only multiplies the fixed part a: 230ao3
     a 104-row turn ran as 64 + 40 rows and a 355-row turn as 320 + 35, each tail behind a decode turn (PDCONC turn 292 /
    244 ms) and a second fixed cost (~1 s). None = split as the deadline says."""
    rest, rows, pg = int(rest), int(rows), max(1, int(page))
    if rest <= rows:
        return None
    whole = min(int(cap), -(-rest // pg) * pg)
    if whole <= rows:
        return None
    cost_whole = float(a) + float(reserved) + float(b) * whole
    cost_chunk = float(a) + float(reserved) + float(b) * rows
    over = cost_whole - max(float(d), cost_chunk)
    if over > TAIL_OVERRUN_FRAC * float(d):
        return None
    return whole, (f"tail: the remainder {rest} rows as one chunk -- {max(0.0, over):.0f} ms over the deadline <= "
                   f"{100.0 * TAIL_OVERRUN_FRAC:.0f} % of {float(d):.0f} ms (b x {whole - rows} tail rows = {float(b) * (whole - rows):.0f} ms; "
                   f"a split would pay a = {float(a):.0f} ms again)")


def tail_sum_rows(head: int, rows: int, rows0: int, more_rows: Sequence[int], cap: int, page: int, d: float, a: float, b: float,
                  reserved: float) -> Optional[Tuple[int, str, int, float]]:
    """formhp-tailsum-1103 (GO 03.11.): when the pass's head ends in it (its rest fits the width as it is
    or by the tail rule), the waiting small requests behind it ride along in queue order while the summed rows overrun the decode
    deadline by at most ``TAIL_OVERRUN_FRAC`` x deadline -- the same measurement and bound as :func:`tail_rows`, against the deadline width
    ``rows0`` the tail rule started from. The adder seats them in the chunk's rest after the head (bundling WITHOUT holding: each
    joined request spares a pass, its fixed part a and a decode turn). 230aq: a 156-row tail ran alone at "rest for the sum:
    327 rows", the 171-row prompt waited 2653 ms behind its pass and a decode turn. -> (rows, why, joined, overrun ms) or None."""
    head, rows, rows0 = int(head), int(rows), int(rows0)
    if head > rows or not more_rows:
        return None
    tot, best = head, None
    for i, r in enumerate(more_rows):
        r = int(r)
        if r <= 0 or r >= int(cap):
            break
        tot += r
        if tot <= rows:
            continue            # fits the width as it is: the adder seats it anyway, no extension needed
        tl = tail_rows(tot, rows0, int(cap), int(page), d, a, b, reserved)
        if tl is None:
            break               # queue order: the next one would not ride either
        best = (tl[0], i + 1, tot)
    if best is None:
        return None
    whole, joined, tot = best
    over = max(0.0, float(a) + float(reserved) + float(b) * whole - max(float(d), float(a) + float(reserved) + float(b) * rows0))
    return whole, (f"tail-sum: head {head} rows + {joined} waiting request(s), {tot} rows as one pass -- {over:.0f} ms over the deadline <= "
                   f"{100.0 * TAIL_OVERRUN_FRAC:.0f} % of {float(d):.0f} ms; {joined} pass(es) and a = {float(a):.0f} ms each spared"), joined, over


def _ts_gate(why: str) -> None:
    """formhp-tailsum-1103 v2 (formb230as showed NO tail-sum line -- the line registered only at the first join): every
    pass decision counts where the tail-sum rule stood (deadline_off / no_decode / side_lane / seed_line / deadline_not_binding / tail_off /
    no_waiting / not_joined / joined), so the FEATURE-EFFECT line appears every window with prefill passes -- active=0 with the gates named
    tells the rule not applying apart from the line missing. Returns None (the callers' early returns)."""
    try:
        from flliper.srt import formhp_tailsum_effect as _tsfx

        _tsfx.note_gate(why)
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    return None


def short_fitting_ms(sched: Any, width: int, page: int) -> Optional[float]:
    """formhp-pdcurve-1103: the fixed cost of the planned short picks that fit a pass of ``width`` rows
    (``formhp_short_first.fitting_reserved_ms``). Paket 2b (review G4): ``None`` = cannot tell (module missing, raises, no plan, side lane) -- the
    caller keeps the PLANNED reservation, an unknown never becomes a free width; ``0.0`` = a plan exists and no pick rides this width."""
    try:
        from flliper.srt import formhp_short_first as _sf

        v = _sf.fitting_reserved_ms(sched, int(width), int(page))
    except Exception:  # noqa: BLE001
        return None
    if v is None:
        return None
    v = float(v)
    return v if v >= 0.0 and v == v else None


def _pass_depth(sched: Any) -> int:
    """formhp-pdcurve-1103: the prefix the coming pass's first request already holds (``formhp_scheduler_hooks.pass_prefix_forecast``)."""
    try:
        from flliper.srt import formhp_scheduler_hooks as _sh

        return max(0, int(_sh.pass_prefix_forecast(sched)))
    except Exception:  # noqa: BLE001
        return 0


def pass_deadline_rows(sched, rest_rows: int, cap: int, page: int, more_rows: Sequence[int] = ()) -> Optional[int]:
    """formhp-k4-deadline-1102: the chunk width this prefill pass may take so the decoding seats get their round within the
    deadline, or None (no decoding seat -> the full width; the chunk runs beside the seats on the side lane; switch off; the
    deadline does not bind). Called by ``formhp_scheduler_hooks.chunk_fit_width`` before the decide: the width then is
    min(memory, deadline). The short picks' fixed cost of the same pass (:func:`short_reserved_ms`, strand 6) is part of its fixed part.
    Never raises."""
    try:
        if not deadline_on():
            return _ts_gate("deadline_off")
        seats = decode_seats(getattr(sched, "running_batch", None))
        if seats <= 0:
            return _ts_gate("no_decode")
        if side_takes_chunk(sched, int(rest_rows or 0)):
            return _ts_gate("side_lane")
        d = deadline_ms()
        reserved, who = short_reserved_ms(sched, int(cap), int(page)), "short_first"  # formhp-k5-reserve-1102: strand 6's short picks
        a, b, src = serial_line()
        depth = _pass_depth(sched) if curve_on() else 0
        cv = pass_curve(depth) if curve_on() else None   # formhp-pdcurve-1103: the measured pass curve prices the width when it exists
        if curve_on() and cv is None:
            _curve_n[0] += 1
            if _curve_said[0] != _CURVE_WHY[0] or _curve_n[0] % CURVE_WHY_EVERY == 0:
                _curve_said[0] = _CURVE_WHY[0]   # Paket 2b: a gate says WHY (reason + the inputs it saw): on a change of reason, then every 256th decision
                logger.info("%s-CURVE not priced: the serial line prices this pass (%s: %s; depth %d cells, reserve_fit=%s; %d decision(s) so far)", LOG_TAG,
                            _CURVE_WHY[0] or "unknown", _CURVE_DETAIL[0], depth, "on" if reserve_fit_on() else "off", _curve_n[0])
        if cv is None and src.startswith("seed") and seed_cap_off():
            # formhp-noseedcap-1102 (230al: 'a=290 b=1.9499 n=1 src=seed_a_+_measured_b' capped every pass beside a
            # decode at 128-320 rows for 8+ minutes, 140 tok/s, 778k tokens pending): no deadline cap from a SEED line (no
            # seeds). The memory width applies until the robust line exists -- and only varied widths let that line form at all
            # (with a decode always running the line stayed at n=1 forever). FLLIPER_FORMHP_PDCONC_SEED_CAP=1 = the old seeded cap.
            if not _seed_cap_said[0]:
                _seed_cap_said[0] = True
                logger.warning("%s-DEADLINE no cap from a seed line (a=%.0f ms b=%.4f ms/row %s): the memory width applies until the "
                               "robust line is measured (formhp-noseedcap-1102)", LOG_TAG, a, b, src)
            return _ts_gate("seed_line")
        if not deadline_caps_width():
            # Plan v4 / the rule 03.11. (Basalt 1:1): NO width cap -- the width is the memory fit in equal parts (CHUNK-EVEN); the decode turn after the pass
            # is decode_share x its MEASURED time (_open_turn). The decision only leaves the promise the pass-vs-prediction check needs: the curve (or
            # the line) prices the pass that runs, whatever width the fit gives it.
            _PROMISE.clear()
            _PROMISE.update(rows=int(cap), cap=int(cap), pts=(cv["points"] if cv is not None else None), deadline=d, bound=0.0,
                            pred=0.0, rule="nocap", a=a, b=b, n=len(_SERIAL_ROUNDS), src="curve" if cv is not None else src.split(" (")[0].replace(" ", "_"),
                            weight="", reserved=0.0, curve=1 if cv is not None else 0)
            said = ("nocap", seats, "curve" if cv is not None else src.split(" ")[0])
            if _deadline_said[0] != said:
                _deadline_said[0] = said
                logger.info("%s-DEADLINE %d seat(s) decode, the pass runs serially -> NO width cap (the deadline does not cap the chunk: Basalt 1:1; "
                            "the width is the memory fit in equal parts, the decode turn after the pass is decode_share %.2f x its measured time); the %s "
                            "prices the pass for the prediction check: %s; serial line a=%.0f ms + b=%.4f ms/row %s", LOG_TAG, seats, decode_share(),
                            "pass curve" if cv is not None else "serial line",
                            (f"curve rows:ms {','.join(f'{int(x)}:{y:.0f}' for x, y in cv['points'])} at depth {depth} cells" if cv is not None else "no curve"),
                            a, b, src)
            try:  # FEATURE-EFFECT pdconc-curve: which model priced the decision
                from flliper.srt import feature_effect_lines as _fel

                _fel.pdconc_curve_decision("nocap", cv is not None, 0.0)
            except Exception:  # noqa: BLE001 -- an instrument
                pass
            return _ts_gate("no_cap")
        line_a, line_b = a, b

        def _width(res_ms: float) -> Tuple[int, str, float, float]:
            if cv is not None:
                r_, w_, _pred, al_, bl_ = curve_rows(d, cv, int(page), int(cap), reserved_ms=res_ms)
                return r_, w_, al_, bl_
            r_, w_ = deadline_rows(d, line_a, line_b, int(page), int(cap), reserved_ms=res_ms)
            return r_, w_, line_a, line_b

        rows, why, a, b = _width(reserved)
        planned = reserved
        if reserve_fit_on() and reserved > 0.0:
            # formhp-pdcurve-1103 (reserve fit): only the picks that ride this width add their fixed cost -- the plan was made on the width
            # hint and before_chunk refunds every pick the narrowed width cannot hold (230au: refunded 13 -> 211).
            # Package 2 (review M2): the fit is a FIXPOINT, not one step -- a wider width lets more picks ride, which cost more, which narrows the
            # width again (a=200, b=1, d=1000, planned 600 ms: 200 rows -> fit 100 -> 700 rows -> riding 500 -> 1400 ms against the 1000 ms deadline).
            # Iterate ``fit_k -> width_k -> riding_k`` while riding_k > fit_k (the width only narrows with a larger reserve, the riding only grows with
            # a larger width: it is monotone, MAX 3 steps); if it does not settle the PLANNED reservation's width stands (the safe one).
            fit = short_fitting_ms(sched, rows, int(page))
            if fit is None:
                _FIT_UNKNOWN[0] += 1   # cannot tell which picks ride: the planned reservation stays (named on the DEADLINE line)
            elif fit < reserved:
                cand = (rows, why, a, b)
                use, settled = fit, False
                for _ in range(RESERVE_FIT_STEPS):
                    cand = _width(use)
                    riding = short_fitting_ms(sched, cand[0], int(page))
                    if riding is None or riding <= use + 1e-9:
                        settled = riding is not None
                        if settled:
                            reserved = riding     # unknown (None): not settled, the PLANNED reservation stays with the planned width (review v2)
                        break
                    use = min(riding, planned)
                if settled:
                    rows, why, a, b = cand
                else:
                    _FIT_UNSETTLED[0] += 1   # keep the planned reservation's (narrower) width
            if reserved != planned:
                who = f"short_first (planned {planned:.0f} ms, riding {reserved:.0f} ms)"
        rows0 = rows
        _ts_joined = 0   # formhp-tailsum-1103 v2: the joined requests of this pass (the promise carries them to the measured wall)
        if rows >= int(cap):
            _ts_gate("deadline_not_binding")
        elif not tail_on():
            _ts_gate("tail_off")
        if rows < int(cap) and tail_on():
            tl = tail_rows(int(rest_rows or 0), rows, int(cap), int(page), d, a, b, reserved)
            if tl is not None:
                rows, why = tl
                _TAIL_N[0] += 1
            sm = tail_sum_rows(int(rest_rows or 0), rows, rows0, more_rows, int(cap), int(page), d, a, b, reserved)
            if sm is None:
                _ts_gate("no_waiting" if not more_rows else "not_joined")
            if sm is not None:
                rows, why, _joined, _over = sm
                _ts_joined = int(_joined)
                _ts_gate("joined")
                try:  # formhp-tailsum-1103: FEATURE-EFFECT tail-sum (passes and fixed ms saved)
                    from flliper.srt import formhp_tailsum_effect as _tsfx

                    _tsfx.note_join(_joined, a, _over, d)
                except Exception:  # noqa: BLE001 -- an instrument
                    pass
            if rows >= int(cap):
                return None
        rule = ("tail" if why.startswith("tail") else "efficiency" if why.startswith("efficiency")
                else ("deadline" if why.startswith("deadline") else why.split(":")[0]))
        said = (rows, int(cap), seats, "curve" if cv is not None else src.split(" ")[0], round(reserved))
        if _deadline_said[0] != said:
            _deadline_said[0] = said
            ctxt = (f"; priced on the pass curve (formhp-pdcurve-1103): W(rows) = a_loc {a:.0f} ms + b_loc {b:.4f} ms/row x rows, depth "
                    f"{depth}" if cv is not None else "")
            logger.info("%s-DEADLINE %d seat(s) decode, the pass runs serially -> chunk <= %d rows (deadline %.0f ms, %s; serial line "
                        "a=%.0f ms + b=%.4f ms/row %s%s%s -> %.0f ms a pass; cap %d; rounds in the line with activity %s, kept out %s)",
                        LOG_TAG, seats, rows, d, why, line_a, line_b, src, ctxt,
                        f"; reserved {reserved:.0f} ms by {who}" if (reserved > 0.0 or planned > 0.0) else "",
                        a + reserved + b * rows, int(cap), dict(_SERIAL_IN_LINE) or "{}", dict(_SERIAL_SKIPS) or "{}")
        try:  # formhp-pdcurve-1103: FEATURE-EFFECT pdconc-curve (which model priced the width, the reserve the fit removed)
            from flliper.srt import feature_effect_lines as _fel

            _fel.pdconc_curve_decision(rule, cv is not None, max(0.0, planned - reserved))
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        if rows < int(cap):
            _PROMISE.clear()
            if cv is not None:   # formhp-pdcurve-1103: the curve's own prediction is the bound outside the deadline rule
                _bound = d if rule == "deadline" else max(d, a + reserved + b * rows)
            else:
                _bound = max(d, a * (1.0 + EFFICIENCY_WEIGHT[1] / EFFICIENCY_WEIGHT[0]) + reserved)
            if rule == "tail":   # formhp-pdtail-1103: the promise carries the bounded tail share it allowed
                _bound = max(_bound, a + reserved + b * rows)
            _PROMISE.update(rows=rows, cap=int(cap), pts=(cv["points"] if cv is not None else None), deadline=d, bound=_bound, pred=a + reserved + b * rows, rule=rule, a=a, b=b,
                            n=len(_SERIAL_ROUNDS), src="curve" if cv is not None else src.split(" (")[0].replace(" ", "_"),
                            weight=efficiency_weight_label() if rule == "efficiency" else "", reserved=reserved,
                            curve=1 if cv is not None else 0)
            if _ts_joined > 0:
                # formhp-tailsum-1103 v2 (delta review LOW): the tail-sum line judges the MEASURED wall of this pass (_pass_vs_promise)
                # against the base the bound was taken from -- the estimated overrun is <= 10 % by construction and could never say HARM
                _PROMISE.update(tailsum=_ts_joined, tailsum_base=max(float(d), a + reserved + b * rows0))
            return rows
        return None
    except Exception as e:  # noqa: BLE001 -- the width as memory gives it, named once
        if not getattr(pass_deadline_rows, "_named", False):
            pass_deadline_rows._named = True  # type: ignore[attr-defined]
            logger.warning("%s-DEADLINE failed: %s: %s (memory width for this pass; named once)", LOG_TAG, type(e).__name__, e)
        return None


# ---------------------------------------------------------------------------------------------------------------------------
# batch facts (duck-typed: the scheduler's ScheduleBatch, or the tests' stand-ins)
# ---------------------------------------------------------------------------------------------------------------------------
def decode_seats(running_batch) -> int:
    """Seats that decode this round: the running batch's requests (0 for None / empty / prefill-only)."""
    if running_batch is None:
        return 0
    try:
        if running_batch.is_empty() or bool(getattr(running_batch, "is_prefill_only", False)):
            return 0
    except Exception:  # noqa: BLE001 -- a batch without is_empty(): its request list
        pass
    return len(getattr(running_batch, "reqs", None) or ())


def _is_extend(batch) -> bool:
    try:
        return batch is not None and bool(batch.forward_mode.is_extend())
    except Exception:  # noqa: BLE001
        return False


def _decode_ran(batch) -> bool:
    """The batch run last was a decode round (not an extend, not nothing)."""
    if batch is None:
        return False
    try:
        fm = batch.forward_mode
        if fm.is_extend():
            return False
        return bool(fm.is_decode()) if hasattr(fm, "is_decode") else True
    except Exception:  # noqa: BLE001
        return False


def _chunk_of(batch, req) -> bool:
    """The batch run last was a chunk of ``req``'s read. Q1 review 759fc483b MUSS 1: ``get_next_batch_to_run`` FILTERS the chunked
    request out of ``last_batch.reqs`` (scheduler.py ``last_batch.filter_batch(chunked_req_to_exclude=...)``) before the gate
    runs, so the request list cannot say it; the batch's own ``chunked_req`` (set at ``ScheduleBatch.init_new``, never touched
    by ``filter_batch``) does. The request list stays a second witness (a batch built without the field)."""
    if not _is_extend(batch):
        return False
    if getattr(batch, "chunked_req", None) is req:
        return True
    return any(r is req for r in (getattr(batch, "reqs", None) or ()))


def exact_rest_rows(req) -> int:
    """formhp-pdconc-beside-1102: the rows a request being read STILL has to prefill = its prompt less the device prefix it holds
    (after a chunk's stash the prefix contains that chunk). The scheduler's own forecast for a chunked request is this exact term
    (``formhp_scheduler_hooks.pass_shape_forecast`` / FORMHP-CHUNK-EVEN ``rest=``), never ``uncached_rows``: that one is the
    ADMISSION estimate of a WAITING request and counts a registered store read's whole span as cached (formb143, ``_read_credit``
    returns the span once the read's outcome is taken). A prompt that was admitted with a store read (every fresh agent prompt
    here: ``PREFETCH-DEFER-FALLBACK`` span=208572 from 53376 of a 261949-token prompt) therefore read as 0 rows to prefill, the
    read counted as <= kReadAlone and neither the gate nor the side launch ever treated a real 180k-row read as beside the seats
    (230t: 54 chunks of 3392 rows back to back, no decode round, no ``mode=beside`` line)."""
    ids = getattr(req, "origin_input_ids", None)
    n = len(ids) if ids is not None else 0
    try:
        pre = len(req.prefix_indices) if getattr(req, "prefix_indices", None) is not None else 0
    except TypeError:
        pre = 0
    return max(0, n - pre)


def chunk_rows(req) -> int:
    """The rows of the request's last chunk (``Req.extend_range``); 0 = it was in no pass since it was last taken back."""
    ran = req.extend_range
    return 0 if ran is None else int(ran.length)


def read_total_rows(req) -> int:
    """The uncached rows of the whole read, seen after its first chunk: what is still to prefill plus that chunk."""
    return exact_rest_rows(req) + chunk_rows(req)


# ---------------------------------------------------------------------------------------------------------------------------
# the gate (stage 1)
# ---------------------------------------------------------------------------------------------------------------------------
@dataclass
class _Read:
    rid: Any
    total: int
    beside: bool
    t0: float
    chunks: int = 0
    turns: int = 0
    gap_max_ms: float = 0.0
    decode_ms: float = 0.0
    nodecode: int = 0


@dataclass
class PdConcState:
    disabled: bool = False
    disabled_why: str = ""
    selftested: bool = False
    read: Optional[_Read] = None
    t_allow: Optional[float] = None  # the last gate call that let a prefill pass build (the chunk's start)
    turn_open: bool = False
    turn_t0: float = 0.0
    turn_budget_s: float = 0.0
    turn_chunk_ms: float = 0.0
    turn_iters: int = 0
    turn_decodes: int = 0
    turn_seats: int = 0
    held_last: bool = False
    #: Package 2 (review M4): the turn's REAL decode rounds (ms each, start of one hold to the next), the running batch and the seats' output tokens at the
    #: turn's start -- K2 is judged on rounds and tokens per seat, not on turn means
    turn_round_t: float = 0.0
    turn_rounds: List[float] = field(default_factory=list)
    turn_rb: Any = None
    turn_tok0: int = 0
    #: Package 2 (review M4c): the seats' decode token rate OUTSIDE any prefill (tokens / s / seat, exponential average over >= REF_MIN_S stretches of
    #: decode-only iterations) -- the reference a beside-prefill turn is judged against
    ref_rates: Dict[int, float] = field(default_factory=dict)   # seats -> EWMA tokens/s/seat (review v2: a 1-seat rate is no reference for 3 seats)
    ref_t0: Optional[float] = None
    ref_tok0: int = 0
    ref_seats: int = 0
    #: Q1 review MUSS 2: a decode turn really ran decode rounds between two chunks in THIS process (the gate works in the live
    #: scheduler). The lend cap and the routed victims are armed only from then on -- an inert gate costs no TTFT.
    proven: bool = False
    #: formhp-k4-deadline-1102: "beside" = a turn after a chunk of a read beside the seats (stage 1), "deadline" = a turn after any
    #: other prefill pass while seats decode (a read <= kReadAlone, a whole-request pass)
    turn_kind: str = "beside"
    turn_after: Any = None  # the extend batch the last deadline turn followed (one turn per pass)
    stats: Dict[str, int] = field(default_factory=lambda: {"reads_alone": 0, "reads_beside": 0, "turns": 0, "held": 0,
                                                           "nodecode": 0, "cap_binds": 0, "routed": 0, "deadline_turns": 0,
                                                           "deadline_over": 0})


_STATE = PdConcState()
_clock: Callable[[], float] = time.monotonic


def state() -> PdConcState:
    return _STATE


def reset_for_tests(clock: Optional[Callable[[], float]] = None) -> PdConcState:
    global _STATE, _clock
    _STATE = PdConcState()
    _GREEN.update(split=None, tried=False, why="", selftest_fail=None)
    _clock = clock or time.monotonic
    return _STATE


def beside_live() -> bool:
    """A read runs beside the decoding seats now (its rest is chunked) AND the gate proved it lets decode rounds run between
    chunks (Q1 review MUSS 2): only then do the chunk room's cap and the routed victims apply."""
    r = _STATE.read
    return bool(on() and _STATE.proven and r is not None and r.beside)


def cap_armed(remaining: int) -> bool:
    """The 1216-row cap / routed victims / the lend's longer price apply to a read with ``remaining`` rows: the gate is proven
    and the read is (or, for its first chunk, will be) beside the seats."""
    return bool(on() and _STATE.proven and (beside_live() or is_beside(int(remaining))))


def lend_time_factor(remaining: int) -> float:
    """Q1 review SOLL (d): a room lent to a read beside decoding seats is held across the decode turns -- about (1 + share) x
    the read's prefill time. ``decode_balance`` prices the decode's cold share over that span; 1.0 when no turn runs."""
    return 1.0 + decode_share() if cap_armed(remaining) else 1.0


def _end_read(st: PdConcState, now: float, why: str) -> None:
    r = st.read
    st.read = None
    if r is None:
        return
    if r.beside:
        logger.info("%s read rid=%s mode=beside total=%d chunks=%d turns=%d gap_max_ms=%.0f decode_ms=%.0f read_ms=%.0f "
                    "nodecode=%d end=%s", LOG_TAG, r.rid, r.total, r.chunks, r.turns, r.gap_max_ms, r.decode_ms,
                    (now - r.t0) * 1e3, r.nodecode, why)


_IN_SELFTEST: List[bool] = [False]  # the stand-in simulation (selftest) never touches the live meter


def _turn_meter_begin() -> None:
    """formhp-k4-turnmeter-1102 (review 27 MUST): the decode turn brackets its own transient (vram_peak_window sub-window) --
    a serial read's round windows are never clean (gaps, passes, few rounds), and the side lane waits for a measurement."""
    if _IN_SELFTEST[0]:
        return
    try:
        from flliper.srt.model_executor import vram_peak_window as _vpw

        if not _vpw.turn_meter_on():
            return
        cuda = _vpw._leg_cuda()
        if cuda is not None:
            _vpw.begin_sub_window(cuda)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _turn_meter_end(seats: int, decodes: int) -> str:
    """Read the turn's bracket; a clean turn with at least one decode round is one ``formhp_round_transient`` value. Returns the
    turn line's field."""
    if _IN_SELFTEST[0]:
        return ""
    try:
        from flliper.srt import formhp_round_transient as _frt
        from flliper.srt.model_executor import vram_peak_window as _vpw

        cuda = _vpw._leg_cuda()
        m = _vpw.end_sub_window(cuda) if cuda is not None else None
        if m is None:
            return ""
        why = m["dirty"]
        if not why and int(decodes) <= 0:
            why = "no decode round"
        if not why and (side_read_active() or side_chunk_in_flight()):
            why = "side read live"
        if not why:
            _frt.note(int(m["transient"]), int(seats))
        return f" round_tr_mib={int(m['transient']) >> 20} noted={0 if why else 1}" + (f" why={why.replace(' ', '_')}" if why else "")
    except Exception:  # noqa: BLE001 -- an instrument
        return ""


def _close_turn(st: PdConcState, now: float, reason: str, seats: int) -> None:
    r = st.read
    turn_ms = (now - st.turn_t0) * 1e3
    if r is not None:
        r.turns += 1
        r.decode_ms += turn_ms
        if reason == "no-decode":
            r.nodecode += 1
    st.stats["turns"] += 1
    if st.turn_decodes > 0 and not st.proven:
        st.proven = True
        logger.info("%s proven%s: a decode turn ran %d decode round(s) between two chunks -> lend cap %d rows and routed victims "
                    "armed", LOG_TAG, " (selftest stand-in state only; the live state proves itself on its first real turn)"
                    if r is not None and r.rid == "selftest" else "", st.turn_decodes, lend_cap_rows())
    if reason == "no-decode":
        st.stats["nodecode"] += 1
    # formhp-k4-deadline-1102: the pass before the turn against the deadline (bound = max(deadline, 2a): below 2a no width meets
    # it, :func:`deadline_rows`); over=1 = the seats waited longer than that bound for this round
    # package 2 (Plan v4): the old accounting judged every pass against max(deadline, 2a) of the SEED line.
    # A pass the deadline rule bound has its own BOUND (the promise ``_pass_vs_promise`` took: the curve's prediction, or the deadline);
    # over = the chunk took more than that bound + the model's tolerance. A pass nobody bound (memory width, no priced curve) has no bound: bound_ms=0, over=0.
    dl, bound, over = deadline_ms(), 0.0, 0
    try:
        lb, _LAST_BOUND[0] = _LAST_BOUND[0], None
        if lb is not None:
            bound = float(lb[1])
            over = 1 if (bound > 0.0 and st.turn_chunk_ms > bound * (1.0 + BOUND_TOL)) else 0
            st.stats["deadline_over"] += over
    except Exception:  # noqa: BLE001 -- a log field
        pass
    meter = _turn_meter_end(max(int(seats), int(st.turn_seats)), st.turn_decodes)
    try:  # formhp-pdcurve-1103: FEATURE-EFFECT pdconc-curve -- prefill rows/s of the pass + this turn, the decode-round gaps they made
        last, _LAST_SERIAL[0] = _LAST_SERIAL[0], None
        if last is not None and int(st.turn_seats) > 0 and not _IN_SELFTEST[0]:
            from flliper.srt import feature_effect_lines as _fel

            tok = max(0, _out_tokens(st.turn_rb) - int(st.turn_tok0)) if st.turn_rb is not None else -1
            _fel.pdconc_curve_turn(int(last[0]), float(st.turn_chunk_ms), float(turn_ms), int(st.turn_decodes), curve_rate_best(int(last[0])), reason=reason,
                                   rounds_ms=tuple(st.turn_rounds), tokens_per_seat=(tok / float(max(1, int(st.turn_seats))) if tok >= 0 else None),
                                   ref_tok_s=float(st.ref_rates.get(int(st.turn_seats), 0.0)))
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    logger.info("%s turn rid=%s chunk=%d read=%s/%d chunk_ms=%.0f budget_ms=%.0f turn_ms=%.0f iters=%d decodes=%d seats=%d "
                "reason=%s kind=%s deadline_ms=%.0f bound_ms=%.0f over=%d%s", LOG_TAG, None if r is None else r.rid,
                0 if r is None else r.chunks,
                "?" if r is None else str(max(0, r.total - _rest_guess(r))), 0 if r is None else r.total,
                st.turn_chunk_ms, st.turn_budget_s * 1e3, turn_ms, st.turn_iters, st.turn_decodes, seats, reason,
                st.turn_kind, dl, bound, over, meter)
    st.turn_open = False
    st.held_last = False


def _rest_guess(r: _Read) -> int:
    return int(getattr(r, "_rest", 0) or 0)


def decode_turn(sched, running_batch, last_batch=None) -> bool:
    """The scheduler's gate, called once per pass right before the prefill pass would be built (Form B host only). True =
    hold the prefill this pass: no prefill batch is built, the running batch decodes. Never raises (False on any error).

    Basalt generate.cpp:9667-9714 (stage 1): after each chunk of a read beside the seats, the seats decode for
    ``decode_share`` x the chunk's time (at least one round); a hold that produced no decode round ends the turn (no livelock).

    Stage 1b-S: while a chunk of a side read is in flight (thread B) the prefill is ALWAYS held -- before every switch and
    the self-test, and on any error: a prefill pass built then would take the chunked request a second time."""
    drv = _side_of(sched)
    if drv is not None and drv.batch is not None:
        try:
            return drv.hold(running_batch, last_batch)
        except Exception:  # noqa: BLE001 -- the hold itself must hold
            return True
    try:
        return _decode_turn(sched, running_batch, last_batch)
    except Exception as e:  # noqa: BLE001 -- the gate never stops a pass; named once
        if not getattr(decode_turn, "_named", False):
            decode_turn._named = True  # type: ignore[attr-defined]
            logger.warning("%s gate failed: %s: %s (prefill-first for this pass; named once)", LOG_TAG, type(e).__name__, e)
        return False


def _side_of(sched):
    d = getattr(sched, "__dict__", None)
    return d.get("_formhp_pdconc_side") if d is not None else None


def _decode_turn(sched, running_batch, last_batch) -> bool:
    st = _STATE
    if not on():
        return False
    if not st.selftested:
        st.selftested = True
        ok, why = selftest(sched)
        if not ok:
            st.disabled, st.disabled_why = True, why
            logger.error("%s SELFTEST FAILED: %s -> the gate is OFF for this boot (prefill-first as before)", LOG_TAG, why)
            return False
        logger.info("%s SELFTEST ok: read_alone=%d decode_share=%.2f lend_cap_rows=%d routed=%s prio=%s deadline_ms=%.0f", LOG_TAG,
                    read_alone_rows(), decode_share(), lend_cap_rows(), routed_on(), prio_on(),
                    deadline_ms() if deadline_on() else 0.0)
        logger.info("%s-CURVE ON: %s (formhp-pdcurve-1103: the deadline / efficiency width priced on the measured pass curve)", LOG_TAG,
                    curve_on_line())
    now = _clock()
    if last_batch is None:
        last_batch = getattr(sched, "last_batch", None)
    st.turn_rb = running_batch
    drv = _side_of(sched)
    cr = getattr(sched, "chunked_req", None)
    if cr is None and not st.turn_open:
        _ref_note(st, now, running_batch, last_batch, decode_seats(running_batch))
    elif st.turn_open is False:
        st.ref_t0 = None
    if cr is None:
        if st.read is not None:
            if st.turn_open and st.turn_kind == "beside":
                _close_turn(st, now, "read-done", decode_seats(running_batch))
            _end_read(st, now, "done")
        # formhp-k4-deadline-1102: a whole-request pass (or a read's last chunk) while seats decode -> their round comes next
        return _deadline_gate(st, now, running_batch, last_batch, drv)
    if st.read is None or st.read.rid != getattr(cr, "rid", id(cr)):
        if st.read is not None:
            _end_read(st, now, "replaced")
        total = read_total_rows(cr)
        st.read = _Read(rid=getattr(cr, "rid", id(cr)), total=total, beside=is_beside(total), t0=st.t_allow or now)
        st.stats["reads_beside" if st.read.beside else "reads_alone"] += 1
        st.turn_open = False
    r = st.read
    try:
        r._rest = exact_rest_rows(cr)  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        pass
    if not r.beside or decode_share() <= 0.0:
        # formhp-k4-deadline-1102: a read <= kReadAlone no longer holds the seats for all its chunks (Basalt lets them wait "a few
        # seconds at most", prompt.cpp kReadAlone; the rule 02.11. says no multi-second stall) -- a turn after each chunk
        return _deadline_gate(st, now, running_batch, last_batch, drv)
    seats = decode_seats(running_batch)
    if st.turn_open:
        return _turn_step(st, now, seats, last_batch)
    if drv is not None and last_batch is not None and drv.completed is last_batch:
        # stage 1b-S: the seats decoded WHILE this chunk ran (side thread) -- the next chunk goes at once, no decode turn
        r.chunks += 1
        st.held_last = False
        st.t_allow = now
        return False
    if _chunk_of(last_batch, cr) and st.t_allow is not None:
        r.chunks += 1
        chunk_ms = (now - st.t_allow) * 1e3
        r.gap_max_ms = max(r.gap_max_ms, chunk_ms)
        if seats > 0:
            _open_turn(st, now, chunk_ms, seats, "beside")
            return True
    st.held_last = False
    st.t_allow = now
    return False


#: a decode-only stretch must last this long (s) to give a reference rate sample; the average weight of a new sample
REF_MIN_S = 1.0
REF_EWMA = 0.3


def _out_tokens(rb: Any) -> int:
    """Output tokens of the running batch's requests (0 when unreadable)."""
    try:
        return int(sum(len(getattr(r, "output_ids", None) or ()) for r in (getattr(rb, "reqs", None) or ())))
    except Exception:  # noqa: BLE001
        return 0


def _ref_note(st: PdConcState, now: float, running_batch: Any, last_batch: Any, seats: int) -> None:
    """Package 2 (review M4c): the seats' decode rate with NO prefill in between, sampled from the decode-only iterations the gate sees (a prefill pass, a
    turn, a changed seat count or no seat restarts the stretch)."""
    try:
        if seats <= 0 or st.turn_open or not _decode_ran(last_batch):
            st.ref_t0 = None
            return
        tok = _out_tokens(running_batch)
        if st.ref_t0 is None or seats != st.ref_seats or tok < st.ref_tok0:
            st.ref_t0, st.ref_tok0, st.ref_seats = now, tok, seats
            return
        if now - st.ref_t0 >= REF_MIN_S:
            rate = (tok - st.ref_tok0) / (now - st.ref_t0) / float(seats)
            if rate > 0.0:
                old_r = st.ref_rates.get(int(seats), 0.0)
                st.ref_rates[int(seats)] = rate if old_r <= 0.0 else (1.0 - REF_EWMA) * old_r + REF_EWMA * rate
            st.ref_t0, st.ref_tok0, st.ref_seats = now, tok, seats
    except Exception:  # noqa: BLE001 -- an instrument
        st.ref_t0 = None


def _open_turn(st: PdConcState, now: float, chunk_ms: float, seats: int, kind: str) -> None:
    """A decode turn after a prefill pass of ``chunk_ms``: the seats decode for ``decode_share`` x that (Basalt prompt_read.cpp
    :187-192), at least one round (the first hold)."""
    st.turn_open, st.turn_t0, st.turn_chunk_ms = True, now, chunk_ms
    st.turn_budget_s = decode_share() * chunk_ms / 1e3
    st.turn_iters, st.turn_decodes, st.turn_seats = 1, 0, seats
    st.turn_kind = kind
    st.held_last = True
    st.stats["held"] += 1
    st.turn_round_t, st.turn_rounds = now, []
    st.turn_tok0 = _out_tokens(st.turn_rb)
    _turn_meter_begin()


def _turn_step(st: PdConcState, now: float, seats: int, last_batch) -> bool:
    """An open turn: count the round the last hold produced; hold again within the budget; a hold that produced no decode ends
    the turn (no livelock)."""
    if st.held_last:
        if _decode_ran(last_batch):
            st.turn_decodes += 1
            if len(st.turn_rounds) < 256:
                st.turn_rounds.append((now - st.turn_round_t) * 1e3)   # one REAL decode round (hold to hold), not the turn's mean
            st.turn_round_t = now
        elif st.turn_iters > 0:
            _close_turn(st, now, "no-decode", seats)
            st.t_allow = now
            return False
    if seats > 0 and (now - st.turn_t0) < st.turn_budget_s:
        st.turn_iters += 1
        st.held_last = True
        st.stats["held"] += 1
        return True
    _close_turn(st, now, "budget" if seats > 0 else "no-seats", seats)
    st.t_allow = now
    return False


def _same_batch(ref: Any, batch) -> bool:
    if ref is None or batch is None:
        return False
    try:
        return ref() is batch  # weakref: a freed batch never matches a new one at the same address
    except TypeError:
        return ref == id(batch)


def _batch_ref(batch) -> Any:
    import weakref

    try:
        return weakref.ref(batch)
    except TypeError:
        return id(batch)


def _deadline_gate(st: PdConcState, now: float, running_batch, last_batch, drv) -> bool:
    """formhp-k4-deadline-1102: after ANY serial prefill pass while seats decode (a whole-request pass, a chunk of a read <=
    kReadAlone, a read's last chunk) the seats get their decode turn before the next pass -- with the pass's width bounded by the
    deadline (:func:`pass_deadline_rows`) no seat waits longer than one deadline for its round. A chunk that ran on the side lane
    needs no turn (the seats decoded beside it)."""
    if not deadline_on():
        st.t_allow = now
        st.held_last = False
        return False
    seats = decode_seats(running_batch)
    if st.turn_open:
        return _turn_step(st, now, seats, last_batch)
    if drv is not None and last_batch is not None and drv.completed is last_batch:
        st.t_allow = now
        st.held_last = False
        return False
    if seats > 0 and _is_extend(last_batch) and st.t_allow is not None and not _same_batch(st.turn_after, last_batch):
        st.turn_after = _batch_ref(last_batch)
        _open_turn(st, now, (now - st.t_allow) * 1e3, seats, "deadline")
        st.stats["deadline_turns"] += 1
        return True
    st.held_last = False
    st.t_allow = now
    return False


# ---------------------------------------------------------------------------------------------------------------------------
# the lend cap (stage 1)
# ---------------------------------------------------------------------------------------------------------------------------
def loan_rows(rows_of: Callable[[int, int], int], layers: Sequence[int], k0: int, k: int) -> int:
    """Expert-layer rows a room at level ``k`` lends beyond level ``k0`` (all layers)."""
    return sum(max(0, int(rows_of(l, k0)) - int(rows_of(l, k))) for l in layers)


def loan_cap_bytes(need0: int, freed: Callable[[int], int], rows_of: Callable[[int, int], int], layers: Sequence[int],
                   slots_boot: int, rows_cap: int, min_slots: int = 1) -> Tuple[int, int, int, int]:
    """(cap_bytes, k0, k, rows): the largest room (bytes on top of the KV stage's ``need0``) whose loan stays within
    ``rows_cap`` expert-layer rows. k0 = the level the KV stage alone takes (``slots_for_stage``), k = the deepest level within
    the cap. Basalt generate.cpp:8935-8946 counts the loan in cache slots; one slot = one Form B arena row."""
    k0 = None
    for kk in range(int(slots_boot), int(min_slots) - 1, -1):
        if int(freed(kk)) >= int(need0):
            k0 = kk
            break
    if k0 is None:
        return 0, int(min_slots), int(min_slots), 0
    best = k0
    for kk in range(k0 - 1, int(min_slots) - 1, -1):
        if loan_rows(rows_of, layers, k0, kk) > int(rows_cap):
            break
        best = kk
    return max(0, int(freed(best)) - int(need0)), int(k0), int(best), loan_rows(rows_of, layers, k0, best)


def _need0(ex) -> int:
    need = ex.kv.need(int(ex.tokens), int(ex.boot_tokens)) if getattr(ex, "kv", None) is not None else 0
    gdn = getattr(ex, "gdn", None)
    if gdn is not None:
        need += int(gdn.need(int(gdn.tokens)))
    return int(need)


_cap_said: List[Any] = [None]


def room_cap_bytes(ex, decode_live: Optional[bool], remaining: int, held: int) -> Optional[int]:
    """``ChunkFit.room``'s cap while seats decode beside a long read, or None (no cap). Only the GROWTH is capped: an existing
    loan is kept (``max(held, cap)``, generate.cpp:8969). ``remaining`` decides a read whose first chunk is being priced (the
    gate has not seen it yet): the rest is the read."""
    if not on() or not decode_live:
        return None
    rows = lend_cap_rows()
    if rows <= 0:
        return None
    # formhp-lendcap-decoding-1102 (230z5: "give 11632 MiB ... for a 16384-row chunk (remaining 249495) ... lend cap 11632
    # MiB: ceiling" while 3-4 seats decoded -> 11286 cold lookups per round, 200-240 ms rounds): Basalt caps the loan whenever slots
    # decode (generate.cpp:7267 ``if (batch_on()) r = min(r, kLendCapDecoding)``), not only for a read proven beside them. With
    # FLLIPER_FORMHP_PDCONC_CAP_ON_DECODE (default ON) a live decode alone arms the cap; 0 = only an armed beside read (old).
    # The proven gate (``cap_armed``) arrives only after the first real turn -- until then the old rule let the loan grow without
    # bound while seats decoded. A read longer than kReadAlone with seats decoding is capped from its first chunk; a short read
    # (<= kReadAlone) still runs alone, uncapped, as in Basalt.
    if not cap_armed(int(remaining)) and not (_env_bool("FLLIPER_FORMHP_PDCONC_CAP_ON_DECODE", True)
                                               and is_beside(int(remaining))):
        return None
    arena = ex.arena
    layers = sorted(getattr(arena, "layer_rows", {}) or range(int(getattr(ex, "L", 0) or 0)))
    try:
        from flliper.srt.formhp_kv_elastic import MIN_HOST_SLOTS as _min
    except Exception:  # noqa: BLE001
        _min = 1
    cap, k0, k, lent = loan_cap_bytes(_need0(ex), arena.freed, arena.rows_of, layers, int(arena.slots_boot), rows, _min)
    out = max(int(held), int(cap))
    said = (k0, k)
    if _cap_said[0] != said:
        _cap_said[0] = said
        logger.info("FORMHP-CHUNK-ROOM pdconc cap: seats decode beside a %d-row read -> the room lends at most %d rows "
                    "(%d MiB, level %d->%d, Basalt kLendCapDecoding=%d); held %d MiB", int(remaining), lent, cap >> 20, k0, k,
                    rows, int(held) >> 20)
    return out


# ---------------------------------------------------------------------------------------------------------------------------
# stage 2: least routed
# ---------------------------------------------------------------------------------------------------------------------------
def routed_order_heat(decode_heat, victim_heat, tie: float = 1e-6):
    """Per layer: the share of the decode's routed lookups, ties broken by the old victim heat (normalised per layer, scaled
    by ``tie`` so it only orders experts the decode routes equally -- mostly the unrouted ones). The coldest of this order are
    the experts the decoding seats route least (Basalt ``move_routed_below``: the routed ones stay, the least routed go,
    ties by the profile's coldest)."""
    import numpy as np

    d = np.asarray(decode_heat, dtype=np.float64)
    t = d.sum(axis=-1, keepdims=True)
    share = np.divide(d, t, out=np.zeros_like(d), where=t > 0)
    v = np.asarray(victim_heat, dtype=np.float64)
    vt = v.max(axis=-1, keepdims=True)
    vn = np.divide(v, vt, out=np.zeros_like(v), where=vt > 0)
    return share + float(tie) * vn


def routed_heat(ex, heat):
    """``HostKvElastic._grow``'s victim heat for a chunk-room lend: replaced by :func:`routed_order_heat` while seats decode
    beside a long read (stage 2), else unchanged. Never raises."""
    try:
        if not routed_on() or not beside_live() or not getattr(ex, "_lending", False):
            return heat
        fn = getattr(ex, "decode_heat", None)
        if fn is None:
            return heat
        dec = fn()
        if dec is None:
            return heat
        _STATE.stats["routed"] += 1
        if _STATE.stats["routed"] == 1 or _STATE.stats["routed"] % 100 == 0:
            logger.info("%s routed: the room's victims are the least DECODE-routed host experts (Basalt move_routed_below); "
                        "grows=%d", LOG_TAG, _STATE.stats["routed"])
        return routed_order_heat(dec, heat)
    except Exception as e:  # noqa: BLE001
        logger.warning("%s routed heat failed: %s: %s (the victim heat as before)", LOG_TAG, type(e).__name__, e)
        return heat


# ---------------------------------------------------------------------------------------------------------------------------
# decode windows win the SMs
# ---------------------------------------------------------------------------------------------------------------------------
_prio_named: List[bool] = [False]
#: device index -> the stream of :func:`branch_stream`
_BRANCH: Dict[int, Any] = {}
_DECODE_CAPTURE = contextvars.ContextVar("formhp_pdconc_decode_capture", default=False)


@contextlib.contextmanager
def decode_capture_scope():
    """Q1 review SOLL (c): ONLY the decode runner's captures (target verify + draft, ``DecodeCudaGraphRunner``) take the
    priority stream; prefill graphs and every other capture on rank 0 keep the stock stream, so the conversions / copy-down /
    fill kernels are not starved by prefill graphs."""
    tok = _DECODE_CAPTURE.set(True)
    try:
        yield
    finally:
        _DECODE_CAPTURE.reset(tok)


def in_decode_capture() -> bool:
    return bool(_DECODE_CAPTURE.get())


def branch_first_on() -> bool:
    """FLLIPER_FORMHP_BRANCH_FIRST (default on, read when a graph is recorded): what a recorded decode round runs BESIDE its main chain and then waits for (the attention's cell selection beside its own
    projections, :func:`branch_stream`) has the greatest priority, the chain one below it -- still in front of prefill, refill and read-ahead, which stay at the least. Basalt ranks them so
    (deepseek41/ops_kernels.cpp:21 "the branches can hold the chain up (the compressor, the selection): the top priority", session.cpp:147-151); here it was the other way round, chain -3 and branch 0, and
    the selection's first small kernel got onto the card when the projections had handed out their last block -- or in front of them, as its own kernel happened to be built: the start's race over that
    product ended either way (six of ten starts of 23.12. / four), the attention waited 4 - 7 us a layer or 16 - 18. Card probe 23.12. (8 rows, 13312 x 2560 beside 640 x 2560 and four small
    kernels, us from the fork until the attention can begin): cuBLAS beside cuBLAS 68.6, beside the split-K tile 48.1; with the ranks turned round 49.4 and 48.2, whichever serves."""
    return prio_on() and _env_bool("FLLIPER_FORMHP_BRANCH_FIRST", True)


def _ranks() -> Tuple[Optional[int], Optional[int], str]:
    """(the chain's priority, its branches', why) on this device; the branches' None = they stay with the caller's stream."""
    import torch

    from flliper.srt.pdflip.dual_share import pick_capture_priority

    span = tuple(torch.cuda.Stream.priority_range())
    top, why = pick_capture_priority(span)
    if top is None or not branch_first_on():
        return top, None, why
    if top + 1 >= int(span[0]):                                  # a level between the branches and the prefill is needed
        return top, None, why + ", too few levels for a rank of the branches' own"
    return top + 1, top, why


def branch_stream(device) -> Any:
    """The stream for a branch of a decode round that is being recorded, or warmed up for it: one a card, the driver's own (``formhp_devorder.own_stream``: never one of torch's pool, rule
    formhp-capstream-1102), at the greatest priority. None = the chain this is called on does not run at :func:`capture_stream`'s priority one below it -- a prefill graph, a peer, switched off, a device
    without the levels -- and the caller takes its own stream."""
    if not branch_first_on() or not _env_bool("FLLIPER_FORMHP", False):
        return None
    try:
        import torch

        chain, top, why = _ranks()
        if top is None or int(getattr(torch.cuda.current_stream(), "priority", 0) or 0) != chain:
            return None
        key = int(device.index if getattr(device, "index", None) is not None else torch.cuda.current_device())
        if key not in _BRANCH:
            from flliper.srt.formhp_devorder import own_stream

            _BRANCH[key] = own_stream(torch.device("cuda", key), priority="high")
            logger.info("%s BRANCH-FIRST the branches of a recorded decode round run at priority %d, its chain at %d (%s; FLLIPER_FORMHP_BRANCH_FIRST=0 = the chain first, as before)", LOG_TAG, top, chain, why)
        return _BRANCH[key]
    except Exception as e:  # noqa: BLE001 -- never stops a capture
        logger.warning("%s no stream for a round's branches (%s: %s): they stay on their old one", LOG_TAG, type(e).__name__, e)
        return None


def capture_stream(rank: Optional[int]):
    """``parallel_state.graph_capture``'s stream on the Form B host (rank 0): greatest priority (Basalt verify.cpp:1840-1843,
    generate.cpp:5412) -- one below it where the round's branches come first (:func:`branch_first_on`) --, else None (the stock stream). torch instantiates every graph with UseNodePriority, so the
    priority must be the CAPTURE stream's (pdflip/dual_share.d_capture_stream, same reasoning)."""
    if (not prio_on() or not _env_bool("FLLIPER_FORMHP", False) or (rank is not None and int(rank) != 0)
            or not in_decode_capture()):
        return None
    try:
        import torch

        prio, _branches, why = _ranks()
        if prio is None:
            if not _prio_named[0]:
                _prio_named[0] = True
                logger.warning("%s decode capture stays on the default-priority stream: %s", LOG_TAG, why)
            return None
        if green_decode_on() and side_ready()[0]:
            gs = green_split()
            if gs is not None:
                # FLLIPER_FORMHP_PDCONC_GREEN_DECODE=1 only: the decode graphs are captured IN the decode partition (a graph keeps
                # its capture context) -- for EVERY round of the boot, also without a side read
                return gs[1]
        if not _prio_named[0]:
            _prio_named[0] = True
            logger.info("%s decode graphs captured on a HIGH-priority stream priority=%d (%s; Basalt set_main_priority; pdconc gate=%s, "
                        "FLLIPER_FORMHP_PDCONC_PRIO alone decides)", LOG_TAG, prio, why, "on" if on() else "off")
        return torch.cuda.Stream(priority=prio)
    except Exception as e:  # noqa: BLE001 -- never stops a capture
        logger.warning("%s priority capture stream unavailable: %s: %s", LOG_TAG, type(e).__name__, e)
        return None


# ---------------------------------------------------------------------------------------------------------------------------
# stage 1b: green-context partitions (f micro-bench 29.10.: decode
# graph 25 ms/round beside a 16k prefill with 12.9 GB H2D -- no priority f=26, stream
# priority alone f=3.3 / g=1.32, green context prefill 88 SM / decode 82 SM f=1.6 / g=2.1, prefill 48 SM f=1.7 / g=3.4; card at
# its 400 W limit). Stream priority alone is not enough beside a real prefill: 1b captures the decode graphs IN the decode
# partition and runs the side read on the prefill partition. Only while the side path (1b) is ready -- stage 1 (decode between
# chunks) never runs both at once and keeps the whole card for each.
# ---------------------------------------------------------------------------------------------------------------------------
PREFILL_SM = 88


def green_on() -> bool:
    return on() and _env_bool("FLLIPER_FORMHP_PDCONC_GREEN", True)


def green_decode_on() -> bool:
    """Q1 review pdconc1b MUSS 2 (30.10.): the decode graphs stay on the WHOLE card (primary context, greatest priority) by
    default; only the side read's stream is a green-context partition. Measured (fbench_20261029_230134Z.json, decode alone):
    whole card 25.02 ms, 82-SM partition 30.45 ms (+22 %), 122-SM partition 37.02 ms -- a decode graph captured in the partition
    pays that on every round of the boot, side read or not. ``FLLIPER_FORMHP_PDCONC_GREEN_DECODE=1`` captures them in the decode
    partition (the f-bench S3/S4 layout, f 1.6) for an A/B; the default layout (P partition, D whole card + priority) is the
    f-bench setting S3b/S4b (added 30.10., fbench.py) -- measure it before the
    first 1b boot."""
    return green_on() and _env_bool("FLLIPER_FORMHP_PDCONC_GREEN_DECODE", False)


def prefill_sm() -> int:
    try:
        return max(8, int(_env("FLLIPER_FORMHP_PDCONC_PREFILL_SM", str(PREFILL_SM))))
    except ValueError:
        return PREFILL_SM


_SIDE_READY: List[Callable[[], Tuple[bool, str]]] = [lambda: (False, "stage 1b (lane + thread safety + side thread) not wired")]


def set_side_ready(fn: Callable[[], Tuple[bool, str]]) -> None:
    """1b wiring: the predicate that says the side read can run (lane D built, decode graph on lane D, thread-safe forwards)."""
    _SIDE_READY[0] = fn


def side_ready() -> Tuple[bool, str]:
    try:
        ok, why = _SIDE_READY[0]()
        return bool(ok) and on(), str(why)
    except Exception as e:  # noqa: BLE001
        return False, f"side-ready check failed: {type(e).__name__}: {e}"


_GREEN: Dict[str, Any] = {"split": None, "tried": False, "why": ""}


def green_event_selftest(p_stream: Any, device: Any) -> Tuple[bool, str]:
    """Q1 pdconc1b S12 (30.10.): the side path's two event joins across the green-context boundary, on the card at boot --
    the forward stream (primary context) records ``ev_in``, the PARTITION stream waits on it, reads the value and writes a
    result, records ``ev_out``; the forward stream waits on ``ev_out`` and reads. Exactly SideDriver's ``pre -> target ->
    finish`` ordering (s.wait_event(ev_in) ... forward_stream.wait_event(ev_out)). (ok, line). Never raises."""
    try:
        import torch

        cur = torch.cuda.current_stream()
        a = torch.full((1024,), 3.0, device=device)
        ev_in = torch.cuda.Event()
        ev_in.record(cur)
        p_stream.wait_event(ev_in)
        with torch.cuda.stream(p_stream):
            b = a * 2.0 + 1.0
            ev_out = torch.cuda.Event()
            ev_out.record(p_stream)
        cur.wait_event(ev_out)
        b.record_stream(cur)
        got = float(b.sum().item())
        want = 7.0 * 1024
        if got != want:
            return False, f"sum {got} != {want}: the join across the green-context boundary did not order the streams"
        return True, f"ev_in/ev_out across the boundary ordered (sum {got:.0f})"
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {e}"


def green_selftest_failed() -> Optional[str]:
    """Why the boot self-test refused the partition (the side path then stays on stage 1), or None."""
    return _GREEN.get("selftest_fail")


def green_split(device: Any = None, splitter: Optional[Callable[..., Any]] = None,
                selftest: Optional[Callable[[Any, Any], Tuple[bool, str]]] = None):
    """``(prefill_stream, decode_stream)`` on two green-context partitions of the host card (prefill ``prefill_sm()`` SMs,
    rounded to the device granularity -- 8 on sm_120 --, decode the rest), built once; None when switched off or refused
    (named). ``flashinfer.green_ctx.split_device_green_ctx_by_sm_count`` (Apache-2.0, in the image, used by the f bench)."""
    if not green_on():
        return None
    if _GREEN["tried"]:
        return _GREEN["split"]
    _GREEN["tried"] = True
    try:
        if splitter is None:
            from flashinfer.green_ctx import split_device_green_ctx_by_sm_count as splitter  # type: ignore[no-redef]
        import torch

        dev = device if device is not None else torch.device("cuda", torch.cuda.current_device())
        streams, res = splitter(dev, [prefill_sm()])
        sms = [int(getattr(getattr(r, "sm", r), "smCount", -1)) for r in res]
        ok, line = (selftest or green_event_selftest)(streams[0], dev)
        logger.info("%s green selftest %s: %s", LOG_TAG, "OK" if ok else "FAIL", line)
        if not ok:
            # S12: FAIL = no partition AND no side read (stage 1): an unordered join would corrupt a side chunk silently
            _GREEN["selftest_fail"] = line
            _GREEN["why"] = f"selftest FAIL: {line}"
            return None
        _GREEN["split"] = (streams[0], streams[1])
        logger.info("%s green contexts: prefill %d SM / decode %d SM (asked %d; f bench 23:01Z: 88/82 -> f 1.6)", LOG_TAG,
                    sms[0] if sms else -1, sms[1] if len(sms) > 1 else -1, prefill_sm())
    except Exception as e:  # noqa: BLE001 -- named; the priority stream stays
        _GREEN["why"] = f"{type(e).__name__}: {e}"
        logger.warning("%s green contexts refused: %s (the decode capture keeps the priority stream)", LOG_TAG, _GREEN["why"])
    return _GREEN["split"]


def prefill_side_stream():
    """The side read's stream (1b): the prefill partition, or None (the caller's own stream)."""
    gs = green_split() if side_ready()[0] else None
    return None if gs is None else gs[0]


# ---------------------------------------------------------------------------------------------------------------------------
# stage 1b building block: the read on a side thread, the decode windows here, a mailbox between them
# ---------------------------------------------------------------------------------------------------------------------------
@dataclass
class SideReadStats:
    windows: int = 0
    window_ms: float = 0.0
    window_max_ms: float = 0.0
    jobs: int = 0
    job_ms: float = 0.0
    job_max_ms: float = 0.0
    windows_during_read: int = 0


class SideRead:
    """Basalt generate.cpp:9535-9666, the read beside the seats: ``read(post, should_stop)`` runs on a side thread; every step
    that touches decode state (draft KV of the prompt, radix / mamba anchor, first token, room grow) it hands to ``post(job)``,
    which blocks until THIS thread ran ``job`` between two decode windows and returns its result. This thread meanwhile runs
    ``decode_step()`` while ``batch_on()``, else waits 2 ms for a job or the end. A failed window aborts the read
    (``should_stop()`` turns True) and the result is (False, None, stats). The blocking form (Basalt's own loop); the overlap
    loop uses the non-blocking :class:`SideLane` / :class:`SideDriver` (stage 1b-S)."""

    def __init__(self, decode_step: Callable[[], bool], batch_on: Callable[[], bool], idle_wait_s: float = 0.002):
        self.decode_step = decode_step
        self.batch_on = batch_on
        self.idle_wait_s = float(idle_wait_s)
        self._cv = threading.Condition()
        self._job: Optional[Callable[[], Any]] = None
        self._job_done = False
        self._job_out: Any = None
        self._fin = False
        self._abort = threading.Event()
        self.reading = threading.Event()

    def should_stop(self) -> bool:
        return self._abort.is_set()

    def post(self, job: Callable[[], Any]) -> Any:
        with self._cv:
            self._job, self._job_done, self._job_out = job, False, None
            self._cv.notify_all()
            self._cv.wait_for(lambda: self._job_done)
            return self._job_out

    def run(self, read: Callable[[Callable[[Callable[[], Any]], Any], Callable[[], bool]], Any]) -> Tuple[bool, Any, SideReadStats]:
        st = SideReadStats()
        box: Dict[str, Any] = {"ok": False, "out": None, "err": None}

        def side() -> None:
            self.reading.set()
            try:
                box["out"] = read(self.post, self.should_stop)
                box["ok"] = True
            except BaseException as e:  # noqa: BLE001 -- handed to the caller
                box["err"] = e
            finally:
                self.reading.clear()
                with self._cv:
                    self._fin = True
                    self._cv.notify_all()

        th = threading.Thread(target=side, name="formhp-pdconc-read", daemon=True)
        th.start()
        fatal = False
        while True:
            job = None
            with self._cv:
                if self._job is not None and not self._job_done:
                    job = self._job
                elif self._fin:
                    break
            if job is not None:
                t = time.perf_counter()
                out = job()
                ms = (time.perf_counter() - t) * 1e3
                st.jobs += 1
                st.job_ms += ms
                st.job_max_ms = max(st.job_max_ms, ms)
                with self._cv:
                    self._job, self._job_done, self._job_out = None, True, out
                    self._cv.notify_all()
                continue
            if not fatal and self.batch_on():
                t = time.perf_counter()
                during = self.reading.is_set()
                ok = bool(self.decode_step())
                ms = (time.perf_counter() - t) * 1e3
                st.windows += 1
                st.windows_during_read += 1 if during else 0
                st.window_ms += ms
                st.window_max_ms = max(st.window_max_ms, ms)
                if not ok:
                    fatal = True
                    self._abort.set()
            else:
                with self._cv:
                    self._cv.wait_for(lambda: self._fin or (self._job is not None and not self._job_done),
                                      timeout=self.idle_wait_s)
        th.join()
        if box["err"] is not None and not fatal:
            raise box["err"]
        return (box["ok"] and not fatal), box["out"], st


# ---------------------------------------------------------------------------------------------------------------------------
# stage 1b-S: the read's chunk forward on a side thread, decode rounds on the scheduler thread, a mailbox between them
# ---------------------------------------------------------------------------------------------------------------------------
# Basalt generate.cpp:9535-9666 runs the whole read on a std::thread and keeps the main thread in a loop of decode windows
# (batch_step) and mailbox jobs (``Mail``: job / job_done / fin; on_chunk 5703-5743 = the prompt's draft KV, progress,
# checkpoint). Form B's main loop IS the scheduler's overlap loop, so the mailbox is non-blocking here: every iteration asks
# "job there? -> run it" and "chunk done? -> process its result like any prefill result, build the next chunk, hand it over".
# Thread B runs ONLY the chunk's target forward (DFlashWorkerV2.forward_extend_target) on its own default-priority stream with
# its own prefill backend; the batch is built, allocated and priced on the scheduler thread as before, and the draft KV
# (prefill_after_target), FutureMap publish / relay, copy-out and the isolation restore run as the chunk's mailbox job on the
# scheduler thread between two decode rounds. Beside the read (Basalt 7505-7520, 7635-7640, ``ov_active``): no adapt swaps
# (the cascade's idle tick and the zero-copy re-placement pause in formhp_scheduler_hooks.round_tick, the room is never
# handed back mid-read) and the seats' KV grows only from free VRAM (formhp_kv_elastic.scheduler_tick asks
# :func:`kv_grow_refusal`). Needs the second protocol lane (part L) and the side-thread context (part T); each is asked
# through an ADAPTER below -- when one is missing the read runs stage 1 (decode between the chunks), named once.

#: where the other parts are looked up when nobody registered them (module, attribute); the first hit wins
LANE_READY_AT: Tuple[Tuple[str, str], ...] = (("flliper.srt.layers.moe.formhp_lane", "ready"),)
LANE_ABORT_AT: Tuple[Tuple[str, str], ...] = (("flliper.srt.layers.moe.formhp_lane", "abort"),)
SIDE_CONTEXT_AT: Tuple[Tuple[str, str], ...] = (("flliper.srt.formhp_side_thread", "side_context"),
                                                ("flliper.srt.runtime_context", "side_context"))
SIDE_BACKEND_AT: Tuple[Tuple[str, str], ...] = (("flliper.srt.formhp_side_thread", "side_prefill_backend"),
                                                ("flliper.srt.layers.attention.flashinfer_backend", "side_prefill_backend"))
SIDE_LAYER_CODES_AT: Tuple[Tuple[str, str], ...] = (("flliper.srt.formhp_side_thread", "side_layer_codes"),)
IDLE_WAIT_S = 0.002  # generate.cpp:9640 mail.cv.wait_for(2 ms)

_ADAPTERS: Dict[str, Optional[Callable]] = {}  # registered by L / T (register_side_adapters) -- wins over the lookup
_LOOKED: Dict[str, Tuple[Optional[Callable], str]] = {}  # lookup results, once per process


def side_on() -> bool:
    """FLLIPER_FORMHP_PDCONC_SIDE (environ, default on) under the pdconc kill switch."""
    if not on():
        return False
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_PDCONC_SIDE.get())
    except Exception:  # noqa: BLE001 -- standalone: the raw variable
        return _env_bool("FLLIPER_FORMHP_PDCONC_SIDE", True)


def side_yield_on() -> bool:
    return _env_bool("FLLIPER_FORMHP_PDCONC_SIDE_YIELD", True)


def register_side_adapters(**fns: Optional[Callable]) -> None:
    """The integration line for the other parts. Keys: ``lane_ready`` () -> (bool, why) and ``lane_abort`` (why) -> None
    (part L); ``side_context`` () -> context manager entered on thread B, ``side_prefill_backend`` (model_runner) -> context
    manager under which a forward on the CURRENT thread uses the prefill backend instance, ``side_layer_codes``
    (model_runner) -> code objects of the prefill forward's per-layer Python (the GIL yield) (part T). None removes one."""
    for k, v in fns.items():
        if k not in ("lane_ready", "lane_abort", "side_context", "side_prefill_backend", "side_layer_codes"):
            raise KeyError(f"unknown side adapter {k!r}")
        if v is None:
            _ADAPTERS.pop(k, None)
        else:
            _ADAPTERS[k] = v


def reset_adapters_for_tests() -> None:
    _ADAPTERS.clear()
    _LOOKED.clear()


def _lookup(places: Sequence[Tuple[str, str]]) -> Tuple[Optional[Callable], str]:
    import importlib

    misses = []
    for mod, attr in places:
        try:
            m = importlib.import_module(mod)
        except Exception as e:  # noqa: BLE001 -- not there (yet): named
            misses.append(f"{mod} not importable ({type(e).__name__})")
            continue
        fn = getattr(m, attr, None)
        if callable(fn):
            return fn, f"{mod}.{attr}"
        misses.append(f"{mod}.{attr} missing")
    return None, "; ".join(misses)


def _adapter(key: str, places: Sequence[Tuple[str, str]]) -> Tuple[Optional[Callable], str]:
    fn = _ADAPTERS.get(key)
    if fn is not None:
        return fn, f"registered {key}"
    if key not in _LOOKED:
        _LOOKED[key] = _lookup(places)
    return _LOOKED[key]


def lane_ready() -> Tuple[bool, str]:
    """Part L's second protocol lane (design section 4 #1-#6): ``ready() -> (bool, why)``. Missing = (False, why)."""
    fn, where = _adapter("lane_ready", LANE_READY_AT)
    if fn is None:
        return False, f"no second protocol lane ({where})"
    try:
        r = fn()
        ok, why = r if isinstance(r, tuple) else (bool(r), "")
    except Exception as e:  # noqa: BLE001
        return False, f"lane ready() raised {type(e).__name__}: {e}"
    return (True, f"lane ready ({where})") if ok else (False, f"lane not ready: {why or '?'}")


def side_thread_context() -> Tuple[Optional[Callable[[], Any]], str]:
    """Part T's ``side_context()`` (ContextVars, phase scope, process globals for thread B): a factory of the context manager
    thread B enters around the chunk's forward, or (None, why)."""
    fn, where = _adapter("side_context", SIDE_CONTEXT_AT)
    return (fn, where) if fn is not None else (None, f"no side-thread context ({where})")


def side_prefill_backend(sched) -> Tuple[Optional[Callable[[], Any]], str]:
    """Part T's ``side_prefill_backend(model_runner)``: the prefill backend instance thread B forwards with (FlashInfer
    workspace / forward_metadata of its own, design section 4 #8), or (None, why)."""
    fn, where = _adapter("side_prefill_backend", SIDE_BACKEND_AT)
    if fn is None:
        return None, f"no side prefill backend ({where})"
    mr = _model_runner(sched)
    return (lambda: fn(mr)), where


def _model_runner(sched):
    for path in (("tp_worker", "model_runner"), ("model_worker", "target_worker", "model_runner"),
                 ("model_worker", "model_runner")):
        o = sched
        for a in path:
            o = getattr(o, a, None)
            if o is None:
                break
        if o is not None:
            return o
    return None


def tsafe_ready() -> Tuple[bool, str]:
    """Q1 pdconc1b S1: 1b-T's switch -- off means thread B's context and backend refuse (SideThreadRefused), so the side path is
    not ready and the read runs on stage 1 (named), never a refused side chunk that aborts the request."""
    try:
        from flliper.srt import formhp_pdconc_tsafe as T

        return (True, "tsafe on") if T.enabled() else (False, "FLLIPER_FORMHP_PDCONC_TSAFE=0 (thread-safe second forward off)")
    except Exception as e:  # noqa: BLE001
        return False, f"formhp_pdconc_tsafe not importable: {type(e).__name__}: {e}"


def adapters_ready(sched) -> Tuple[bool, str]:
    """The parts thread B needs: T's switch, L's lane, T's thread context, T's prefill backend. (False, why) names the first gap."""
    ok, why = tsafe_ready()
    if not ok:
        return False, why
    ok, why = lane_ready()
    if not ok:
        return False, why
    ctx, why = side_thread_context()
    if ctx is None:
        return False, why
    be, why = side_prefill_backend(sched)
    if be is None:
        return False, why
    return True, "ready"


_CAPTURE_READY: List[Optional[Tuple[bool, str]]] = [None]  # side_path_ready() as the decode capture saw it (first call there)


def side_path_ready() -> Tuple[bool, str]:
    """The predicate registered with :func:`set_side_ready` (module end): the side path can run -- switch on, L's lane ready,
    T's side-thread context and prefill backend present. Asked by ``capture_stream`` INSIDE the decode capture (the boot's
    DecodeCudaGraphRunner capture: decode_cuda_graph_runner.py ``with _pdc_decode_capture(), graph_capture()`` ->
    parallel_state.graph_capture -> capture_stream), so the decode graphs land in the decode partition only when the side read
    will really run; the answer seen there is kept (:data:`_CAPTURE_READY`) and named at the first side launch."""
    if not side_on():
        from flliper.srt import formhp_prefill_first as _pf

        r: Tuple[bool, str] = (False, "FLLIPER_FORMHP_PDCONC_SIDE=0" if on() else (_pf.pdconc_off_why() or "pdconc self-test failed"))
    elif not tsafe_ready()[0]:
        r = (False, tsafe_ready()[1])
    elif green_selftest_failed():
        r = (False, f"green-context event self-test FAIL ({green_selftest_failed()}) -> stage 1")
    else:
        ok, why = lane_ready()
        if not ok:
            r = (False, why)
        else:
            ctx, why = side_thread_context()
            fn, where = _adapter("side_prefill_backend", SIDE_BACKEND_AT)
            if ctx is None:
                r = (False, why)
            elif fn is None:
                r = (False, f"no side prefill backend ({where})")
            else:
                r = (True, "lane + side-thread context + prefill backend")
    if _CAPTURE_READY[0] is None and in_decode_capture():
        _CAPTURE_READY[0] = r
        logger.info("%s side path at the decode capture: ready=%s (%s)%s", LOG_TAG, r[0], r[1],
                    " -> decode graphs in the decode partition" if r[0] else " -> decode graphs on the whole card")
    return r


def side_stream_for(own: List[Any]):
    """Thread B's stream: the prefill green-context partition (:func:`prefill_side_stream`, f bench:
    priority alone f=3.3, partitions 88/82 SM f=1.6), else an own default-priority stream (built once into ``own[0]``)."""
    # Q1 pdconc1b R2-4 (30.10.): the SAME stream prepare_side warmed thread B's cuBLAS workspace for (formhp_pdconc_tsafe.
    # side_stream: the partition when there is one, else its one named default-priority stream) -- before, GREEN=0 / a refused
    # partition ran on an own stream whose cuBLAS workspace came lazily (unbooked, ~32 MiB) at the first side GEMM
    try:
        from flliper.srt import formhp_pdconc_tsafe as T

        if T.enabled():
            return T.side_stream()
    except Exception:  # noqa: BLE001 -- no tsafe: the own stream below
        pass
    s = prefill_side_stream()
    if s is not None:
        return s
    if own[0] is None:
        import torch

        own[0] = torch.cuda.Stream(priority=0)
    return own[0]


def _lane_abort(why: str, rows: Optional[int] = None, device: Any = None) -> None:
    fn, _where = _adapter("lane_abort", LANE_ABORT_AT)
    if fn is not None:
        try:
            if rows:
                try:
                    fn(why, rows=rows, device=device)  # Q1 pdconc1b R2-3: lets the lane complete a mid-way P round
                    return
                except TypeError:
                    pass  # an adapter without the keywords (tests / older lane): the plain abort
            fn(why)
        except Exception as e:  # noqa: BLE001
            logger.warning("%s side lane abort failed: %s: %s", LOG_TAG, type(e).__name__, e)


class SideAborted(RuntimeError):
    """The side read was aborted while thread B waited on the mailbox."""


class SideLane:
    """Basalt's ``Mail`` (generate.cpp:9542-9548) with the main loop turned inside out: thread B runs ``work(post,
    should_stop)``; ``post(job)`` blocks thread B until the scheduler thread ran ``job`` in :meth:`pump` (once per overlap-loop
    iteration, between two decode rounds) and returns its result (or raises its exception on thread B). :meth:`finished`
    says thread B is done, :meth:`take` joins it and returns (ok, out, err). Never blocks the scheduler thread except in
    :meth:`wait` (bounded, Basalt's 2 ms)."""

    def __init__(self, name: str = "formhp-pdconc-side"):
        self.name = name
        self._cv = threading.Condition()
        self._job: Optional[Callable[[], Any]] = None
        self._job_done = False
        self._job_out: Any = None
        self._job_err: Optional[BaseException] = None
        self._fin = True
        self._th: Optional[Any] = None  # the running chunk's _Done on the persistent worker (None = idle)
        self._own: Optional[Any] = None
        self._worker_thread: Optional[threading.Thread] = None
        self._ident: Optional[int] = None
        self._abort = threading.Event()
        self._box: Dict[str, Any] = {}
        self.jobs = 0
        self.job_ms = 0.0
        self.job_ms_max = 0.0

    def busy(self) -> bool:
        return self._th is not None

    def should_stop(self) -> bool:
        return self._abort.is_set()

    def on_side_thread(self) -> bool:
        return self._th is not None and threading.get_ident() == self._ident

    def _worker(self):
        """Q1 pdconc1b MUSS 4 (30.10.): thread B is ONE long-lived thread, not a new one per chunk -- formhp_pdconc_tsafe's
        persistent worker (the thread ``prepare_side`` warmed cuBLAS on at construction) while TSAFE is on, else this lane's own
        persistent worker (formhp_pf_overlap._ChildWorker)."""
        try:
            from flliper.srt import formhp_pdconc_tsafe as T

            if T.enabled():
                st = T._side_thread()
                return st.worker, st
        except Exception:  # noqa: BLE001 -- no tsafe module: the lane's own worker
            pass
        if self._own is None:
            from flliper.srt.formhp_pf_overlap import _ChildWorker

            self._own = _ChildWorker(-2)
            self._own.thread.name = self.name
        return self._own, None

    def start(self, work: Callable[[Callable[[Callable[[], Any]], Any], Callable[[], bool]], Any], ctx=None) -> None:
        if self._th is not None:
            raise RuntimeError("side lane busy: one chunk at a time")
        self._abort.clear()
        self._fin = False
        self._box = {"ok": False, "out": None, "err": None}
        started = threading.Event()
        worker, side_state = self._worker()

        def side() -> None:
            self._ident = threading.get_ident()
            if side_state is not None:
                with side_state.lock:  # S3: formhp_pdconc_tsafe.side_inflight() sees the side chunk
                    side_state.inflight += 1
            started.set()
            try:
                self._box["out"] = ctx.run(work, self.post, self.should_stop) if ctx is not None else work(
                    self.post, self.should_stop)
                self._box["ok"] = True
            except BaseException as e:  # noqa: BLE001 -- handed to the scheduler thread
                self._box["err"] = e
            finally:
                if side_state is not None:
                    with side_state.lock:
                        side_state.inflight -= 1
                with self._cv:
                    self._fin = True
                    self._cv.notify_all()

        self._th = worker.call(side)  # the chunk's _Done on the persistent worker (busy() / take() key off it)
        self._worker_thread = worker.thread
        started.wait()

    def post(self, job: Callable[[], Any]) -> Any:
        if not self.on_side_thread():
            return job()  # the scheduler thread itself (or a harness): run in place
        with self._cv:
            if self._abort.is_set():
                raise SideAborted("the side read was aborted")
            self._job, self._job_done, self._job_out, self._job_err = job, False, None, None
            self._cv.notify_all()
            self._cv.wait_for(lambda: self._job_done or self._abort.is_set())
            if not self._job_done:
                self._job = None
                raise SideAborted("the side read was aborted while its job waited")
            if self._job_err is not None:
                raise self._job_err
            return self._job_out

    def pump(self) -> int:
        """Scheduler thread: run the waiting job (if any). Returns the number of jobs run (0/1)."""
        with self._cv:
            job = self._job if (self._job is not None and not self._job_done) else None
        if job is None:
            return 0
        t = time.perf_counter()
        out, err = None, None
        try:
            out = job()
        except BaseException as e:  # noqa: BLE001 -- raised again on thread B, which ends the read
            err = e
        ms = (time.perf_counter() - t) * 1e3
        self.jobs += 1
        self.job_ms += ms
        self.job_ms_max = max(self.job_ms_max, ms)
        with self._cv:
            self._job, self._job_done, self._job_out, self._job_err = None, True, out, err
            self._cv.notify_all()
        return 1

    def finished(self) -> bool:
        with self._cv:
            return self._th is not None and self._fin

    def take(self) -> Tuple[bool, Any, Optional[BaseException]]:
        th = self._th
        if th is None:
            return False, None, RuntimeError("side lane: nothing to take")
        th.wait()  # the chunk's _Done: the persistent worker lives on
        self._th = None
        self._ident = None
        return bool(self._box.get("ok")), self._box.get("out"), self._box.get("err")

    def abort(self) -> None:
        self._abort.set()
        with self._cv:
            self._cv.notify_all()

    def wait(self, timeout_s: float = IDLE_WAIT_S) -> None:
        """Scheduler thread, nothing to run: wait for a job or the end, at most ``timeout_s`` (Basalt 2 ms)."""
        with self._cv:
            self._cv.wait_for(lambda: self._fin or (self._job is not None and not self._job_done), timeout=timeout_s)

    def reset_counts(self) -> None:
        self.jobs, self.job_ms, self.job_ms_max = 0, 0.0, 0.0


@dataclass
class SideOps:
    """What a side chunk does, step by step (the scheduler's in :func:`scheduler_side_ops`, the tests' stand-ins):
    ``pre(batch) -> ticket`` scheduler thread (run_batch up to the target forward), ``target(batch, ticket) -> out`` thread B
    (the target forward only), ``finish(batch, ticket, out) -> result`` scheduler thread as the chunk's mailbox job (draft KV,
    FutureMap, copy-out, isolation restore), ``fail(batch, ticket, err)`` scheduler thread (the read is abandoned, its request
    aborted, named), ``contexts() -> [context managers]`` entered on thread B around ``target``."""

    pre: Callable[[Any], Any]
    target: Callable[[Any, Any], Any]
    finish: Callable[[Any, Any, Any], Any]
    fail: Callable[[Any, Any, BaseException], None]
    contexts: Callable[[], List[Any]] = field(default=lambda: [])
    layer_codes: Callable[[], Sequence[Any]] = field(default=lambda: ())


@dataclass
class _SideReadStat:
    rid: Any
    t0: float
    chunks: int = 0
    windows: int = 0  # scheduler iterations held beside an in-flight chunk (decode rounds there)
    decodes: int = 0
    jobs: int = 0
    job_ms_max: float = 0.0
    gap_max_ms: float = 0.0
    chunk_ms_max: float = 0.0
    last_hold: Optional[float] = None
    yield_waits: int = 0
    yield_ms: float = 0.0
    over_deadline: int = 0  # formhp-k4-deadline-1102: scheduler iterations beside the chunk more than one deadline apart


_SIDE_LIVE: List[Any] = [None]  # the driver whose read is live (side_read_active), one scheduler per process
_off_said: Dict[str, int] = {}


def _note_off(why: str) -> None:
    n = _off_said.get(why, 0)
    _off_said[why] = n + 1
    if n == 0:
        logger.info("%s side=off why=%s (stage 1: the seats decode between the chunks; named once per reason)", LOG_TAG, why)


def _side_request_rows(sched, given_rows: int) -> int:
    """formhp-sideread-1102 (review B1): the rows the READ ahead of this pass still has to prefill, from the request itself --
    the chunked request, else the first waiting one -- as :func:`exact_rest_rows` (prompt less the device prefix; before the prefix
    match the whole prompt: the safe side). The caller's ``given_rows`` is the scheduler's ADMISSION forecast
    (``pass_shape_forecast`` = ``uncached_rows``), which reads ~0 for a prompt with a registered store read -- the first, widest side
    chunk would be launched (``SideDriver.eligible`` uses ``exact_rest_rows``) with no round booked. The larger of both counts."""
    rows = int(given_rows or 0)
    try:
        req = getattr(sched, "chunked_req", None)
        if req is None:
            wq = list(getattr(sched, "waiting_queue", None) or ())
            req = wq[0] if wq else None
        if req is not None:
            rows = max(rows, int(exact_rest_rows(req)))
    except Exception:  # noqa: BLE001 -- unreadable: the caller's figure
        pass
    return rows


def side_overlap_expected(sched, rest_rows: int) -> bool:
    """formhp-sideread-1102: this pass's chunk runs (or will run) beside the decoding seats on the side thread -- a side read is live,
    or the read it belongs to is beside (:func:`is_beside` of its rest), seats decode, the side path is on and not disabled for the
    boot. The chunk fit books the decode round's measured transient only then. Never raises."""
    try:
        if not side_on():
            return False
        d = sched.__dict__.get("_formhp_pdconc_side")
        if d is not None and d.disabled_why:
            return False
        # formhp-k4-deadline-1102 (boot: ``#running-req: 0`` while the side read stayed live -- 1922 MiB booked
        # for a decode round nobody ran, every pass 64 rows): a decode round runs beside the chunk only while a seat decodes
        # (Basalt prompt_read.cpp:109 ``if (!fatal && runtime_.batch_on()) batch_step()``)
        if decode_seats(getattr(sched, "running_batch", None)) <= 0:
            return False
        if side_read_active():
            return True
        return is_beside(_side_request_rows(sched, int(rest_rows)))
    except Exception:  # noqa: BLE001 -- unreadable: nothing booked, the old width
        return False


def side_round_book_bytes(sched, rest_rows: int) -> int:
    """formhp-sideread-1102: the bytes CHUNK-FIT adds to its books for this pass: the measured p90 of the decode round's transient
    while the chunk overlaps the seats on the side thread (:mod:`formhp_round_transient`), else 0."""
    from flliper.srt import formhp_round_transient as _frt

    return _frt.book_bytes(side_overlap_expected(sched, rest_rows), decode_seats(getattr(sched, "running_batch", None)))


def side_read_active() -> bool:
    """A prompt read runs beside the seats on the side thread now (Basalt ``ov_active``, generate.cpp:9584): from its first
    side chunk until its last chunk's result is in. The round tick pauses the cascade's adapt / re-placement then, the room
    is not handed back, and the seats' KV grows only from free VRAM (:func:`kv_grow_refusal`). For the swap cascade:
    ask this before an adapt swap or a tier-map publish."""
    d = _SIDE_LIVE[0]
    return d is not None and d.read is not None


def side_chunk_in_flight() -> bool:
    d = _SIDE_LIVE[0]
    return d is not None and d.batch is not None


def run_on_scheduler(job: Callable[[], Any]) -> Any:
    """For code on thread B (part T / L): a step that touches scheduler state runs on the scheduler thread between two decode
    rounds (Basalt's mailbox) -- called anywhere else it runs in place."""
    d = _SIDE_LIVE[0]
    if d is not None and d.lane.on_side_thread():
        return d.lane.post(job)
    return job()


def kv_grow_refusal(ex, want_tokens: int) -> Optional[str]:
    """``formhp_kv_elastic.scheduler_tick`` before a stage grow: beside a side read the seats' KV grows only from free VRAM
    (Basalt generate.cpp:7506-7520 ``kv_fit(..., !ov_active, ...)``) -- a grow that would demote host experts (the arena's
    level drops) waits until the read ends: the chunk's forward on thread B reads that arena. None = the grow may run."""
    if not side_read_active():
        return None
    try:
        gdn = getattr(ex, "gdn", None)
        g = int(want_tokens) if gdn is None else max(int(want_tokens), int(gdn.tokens))
        k = ex.k_for(int(want_tokens), g)
        k_now = int(ex.k)
    except Exception as e:  # noqa: BLE001 -- unreadable: wait (the read ends within a chunk)
        return f"{LOG_TAG} side read live: KV grow {getattr(ex, 'tokens', '?')}->{want_tokens} waits (fit unreadable: " \
               f"{type(e).__name__})"
    if k is None or int(k) < k_now:
        return (f"{LOG_TAG} side read live: the seats' KV grows only from free VRAM beside the read (Basalt kv_fit !ov_active); "
                f"{getattr(ex, 'tokens', '?')}->{want_tokens} needs host expert slots ({k_now}->{k}) -- waits for the read")
    return None


class _LayerYield:
    """GIL hand-over for thread B between its layers (FORMHP-PFPY: ~322 ms Python per chunk vs ~16.5 ms CPU per decode round):
    ``sys.monitoring`` PY_START on the per-layer code objects of the prefill forward; on thread B it calls
    ``formhp_round_gate.wait_outside`` (sleeps while the scheduler thread is in its pre-replay stretch, bounded 15 ms), on any
    other thread it returns at once. Process-global registration only while a chunk is in flight; nothing in the model's
    files changes. Free-threading (3.14t + PYTHON_GIL=0) would make this moot."""

    TOOL_IDS = (3, 4)  # free ids (0 debugger, 1 coverage, 2 profiler, 5 optimizer)

    def __init__(self):
        self.tool: Optional[int] = None
        self.codes: List[Any] = []
        self.ident: Optional[int] = None
        self.waits = 0
        self.waited_s = 0.0
        self.why = ""

    def begin(self, codes: Sequence[Any], ident: int) -> bool:
        mon = getattr(__import__("sys"), "monitoring", None)
        codes = [c for c in (codes or ()) if c is not None]
        if mon is None:
            self.why = "no sys.monitoring (Python < 3.12)"
            return False
        if not codes:
            self.why = "no per-layer code objects (side_layer_codes)"
            return False
        tool = next((i for i in self.TOOL_IDS if mon.get_tool(i) is None), None)
        if tool is None:
            self.why = "no free sys.monitoring tool id"
            return False
        mon.use_tool_id(tool, "formhp-pdconc-side-yield")
        self.tool, self.codes, self.ident = tool, [], ident
        try:
            mon.register_callback(tool, mon.events.PY_START, self._cb)
            for c in codes:
                mon.set_local_events(tool, c, mon.events.PY_START)
                self.codes.append(c)
        except Exception as e:  # noqa: BLE001 -- undo, named
            self.end()
            self.why = f"sys.monitoring refused: {type(e).__name__}: {e}"
            return False
        self.why = ""
        return True

    def _cb(self, code, offset):  # noqa: ARG002
        if threading.get_ident() != self.ident:
            return None
        try:
            from flliper.srt import formhp_round_gate as _rg

            w = _rg.wait_outside()
        except Exception:  # noqa: BLE001
            return None
        if w > 0:
            self.waits += 1
            self.waited_s += w
        try:  # formhp-k5-sideslice-1102: the layer boundary is where the chunk parks for a decode round
            _SLICE.boundary()
        except Exception:  # noqa: BLE001 -- the gate never stops the chunk
            pass
        return None

    def end(self) -> None:
        if self.tool is None:
            return
        mon = __import__("sys").monitoring
        try:
            for c in self.codes:
                mon.set_local_events(self.tool, c, 0)
            mon.register_callback(self.tool, mon.events.PY_START, None)
        finally:
            mon.free_tool_id(self.tool)
            self.tool, self.codes, self.ident = None, [], None


def side_slice_on() -> bool:
    """formhp-k5-sideslice-1102 ``FLLIPER_FORMHP_PDCONC_SIDE_SLICE`` (default ON; acts only with the side lane on, FLLIPER_FORMHP_PDCONC_SIDE): the
    side chunk and the decode rounds take turns on the card at thread B's layer boundaries instead of running at once."""
    return _env_bool("FLLIPER_FORMHP_PDCONC_SIDE_SLICE", True)


class _SliceGate:
    """formhp-k5-sideslice-1102: Basalt's time share (b9f9b125 generate.cpp:9018 ``decode_share``, :9670 the read between decode windows) on ONE card
    with TWO threads. 230z5: a 7552-row side chunk beside a seat decoding ran 12819 ms (589 tok/s; cold_compute 5214 ms against 450,
    host_tier 1220 against 88, moe_card 11131 against 1563 for a serial 9024-row chunk) and the rounds beside it took ~100 ms (bs1 best 18.7): the
    chunk and the round fought for the SMs, the copy engine and the uplink at once. Here they take turns: thread B runs its chunk layer by layer for
    a SLICE, then parks at a layer boundary (an event ``e_b`` recorded on its stream); the decode round's stream waits for ``e_b`` -- the round runs
    alone, at its own speed -- and thread B's stream waits for the round's event ``e_d`` before its next layer. CUDA events only: no host sync.
    The slice is ``measured round wall / decode_share`` (Basalt's share of the read's time given to the windows, here the chunk's time per round);
    until a clean round wall is measured (vram_peak_window.round_wall_ms) the chunk parks at EVERY layer boundary -- the decode side of the trade, no
    assumed number. Every wait is bounded: the scheduler waits for a park at most 1.5 x the measured layer interval (else the round runs beside the
    chunk and is counted), thread B waits for a release at most PARK_MAX_S (else it continues and is counted)."""

    PARK_MAX_S = 0.25
    PARK_BOUND_MIN_S = 0.005
    PARK_BOUND_MAX_S = 0.25
    PARK_BOUND_SEED_S = 0.05  # before any layer interval is measured: the bound of the scheduler's wait only, never a slice length

    def __init__(self, cuda: Any = None, clock: Optional[Callable[[], float]] = None):
        self.cuda = cuda
        self.clock = clock or time.perf_counter
        self.lock = threading.Lock()
        self.parked = threading.Event()
        self.release = threading.Event()
        self.reset()

    def reset(self) -> None:
        self.active = False
        self.want = False
        self.parked.clear()
        self.release.set()
        self.e_b = None
        self.e_d = None
        self.in_round = False
        self.t_slice0 = 0.0
        self.budget_s = 0.0
        self.t_boundary: Optional[float] = None
        self.layer_s: List[float] = []
        self.stats = {"slices": 0, "rounds_alone": 0, "rounds_beside": 0, "b_timeouts": 0, "b_park_ms_max": 0.0, "d_wait_ms_max": 0.0,
                      "budget_ms": 0.0, "park_max_ms": 0.0}

    def _torch_cuda(self):
        if self.cuda is not None:
            return self.cuda
        import torch

        return torch.cuda

    def _budget(self) -> float:
        try:
            from flliper.srt.model_executor import vram_peak_window as _vpw

            r = _vpw.round_wall_ms()
        except Exception:  # noqa: BLE001
            r = None
        sh = decode_share()
        b = (float(r) / 1e3 / sh) if (r and sh > 0.0) else 0.0
        self.stats["budget_ms"] = b * 1e3
        return b

    def activate(self, want: bool) -> None:
        with self.lock:
            self.reset()
            self.active, self.want = True, bool(want)
            self.t_slice0 = self.clock()
        self.budget_s = self._budget()
        try:
            from flliper.srt import formhp_round_gate as _rg

            _rg.set_round_hooks(self.before_round, self.after_round)
        except Exception:  # noqa: BLE001 -- no gate module: the rounds run beside the chunk (counted)
            pass

    def deactivate(self) -> None:
        with self.lock:
            self.active = False
            self.release.set()
        try:
            from flliper.srt import formhp_round_gate as _rg

            _rg.set_round_hooks(None, None)
        except Exception:  # noqa: BLE001
            pass

    def set_want(self, want: bool) -> None:
        self.want = bool(want)
        if not self.want:
            self.release.set()

    # -- thread B, at each layer start (formhp_pdconc._LayerYield) -------------------------------------------------------------------------
    def boundary(self) -> None:
        if not self.active:
            return
        now = self.clock()
        if self.t_boundary is not None:
            self.layer_s.append(now - self.t_boundary)
            del self.layer_s[:-64]
        self.t_boundary = now
        if not self.want or now - self.t_slice0 < self.budget_s:
            return
        cuda = self._torch_cuda()
        try:
            e = cuda.Event()
            e.record()
        except Exception:  # noqa: BLE001 -- no event: the round cannot queue behind the chunk; it waits on the park alone
            e = None
        with self.lock:
            self.e_b = e
            self.release.clear()
            self.parked.set()
        t0 = self.clock()
        pmax = self.park_max_s()
        self.stats["park_max_ms"] = pmax * 1e3
        ok = self.release.wait(pmax)
        with self.lock:
            self.parked.clear()
            e_d, self.e_d = self.e_d, None
        if not ok:
            self.stats["b_timeouts"] += 1
        if e_d is not None:
            try:
                cuda.current_stream().wait_event(e_d)
            except Exception:  # noqa: BLE001
                pass
        self.stats["b_park_ms_max"] = max(self.stats["b_park_ms_max"], (self.clock() - t0) * 1e3)
        self.stats["slices"] += 1
        self.t_slice0 = self.clock()
        self.t_boundary = self.t_slice0
        self.budget_s = self._budget()

    def park_max_s(self) -> float:
        """How long thread B waits for a release: 2 x the measured decode round wall (a round that ran alone ends by then), PARK_MAX_S until a
        round wall is measured (review 53)."""
        try:
            from flliper.srt.model_executor import vram_peak_window as _vpw

            r = _vpw.round_wall_ms()
        except Exception:  # noqa: BLE001
            r = None
        return 2.0 * float(r) / 1e3 if r else self.PARK_MAX_S

    def holds_prefetch(self) -> bool:
        """formhp-k5-sideslice-1102 (review 53 SHOULD 3): thread B's chunk is parked or parks at its next layer boundary -- its cold-expert
        prefetch issues no new copies then (they would run on the copy engine beside the decode round's own cold copies: 230z5 the
        side chunk's h2d ran 11.9 GB/s against 22.5 serial). Copies already queued stay; the next layer streams its own after the release."""
        if not self.active or not self.want or not on_side_thread_now():
            return False
        return self.parked.is_set() or (self.clock() - self.t_slice0) >= self.budget_s

    def _park_bound(self) -> float:
        if not self.layer_s:
            return self.PARK_BOUND_SEED_S
        s = sorted(self.layer_s)
        return max(self.PARK_BOUND_MIN_S, min(self.PARK_BOUND_MAX_S, 1.5 * s[len(s) // 2]))

    # -- scheduler thread, formhp_round_gate.enter / leave ----------------------------------------------------------------------------------
    def before_round(self) -> None:
        if not self.active or not self.want or on_side_thread_now() or self.t_boundary is None:
            return  # (t_boundary None: thread B's layer hook never ran -- no park can come, the round runs beside the chunk)
        cuda = self._torch_cuda()
        try:
            if cuda.is_current_stream_capturing():
                return
        except Exception:  # noqa: BLE001
            pass
        t0 = self.clock()
        ok = self.parked.is_set() or self.parked.wait(self._park_bound())
        self.stats["d_wait_ms_max"] = max(self.stats["d_wait_ms_max"], (self.clock() - t0) * 1e3)
        with self.lock:
            e_b = self.e_b if ok else None
        if ok:
            if e_b is not None:
                try:
                    cuda.current_stream().wait_event(e_b)
                except Exception:  # noqa: BLE001
                    pass
            self.in_round = True
            self.stats["rounds_alone"] += 1
        else:
            self.in_round = False
            self.stats["rounds_beside"] += 1

    def after_round(self) -> None:
        if not self.in_round or on_side_thread_now():
            return
        self.in_round = False
        cuda = self._torch_cuda()
        try:
            e = cuda.Event()
            e.record()
        except Exception:  # noqa: BLE001
            e = None
        with self.lock:
            self.e_d = e
            self.release.set()

    def fold_into(self, acc: Dict[str, float]) -> Dict[str, float]:
        """The chunk's counters added (maxima kept) into a read's accumulator."""
        for k, v in self.stats.items():
            if k.endswith("_max") or k in ("budget_ms", "park_max_ms"):
                acc[k] = max(float(acc.get(k, 0.0)), float(v))
            else:
                acc[k] = acc.get(k, 0) + v
        return acc

    @staticmethod
    def text(st: Dict[str, float]) -> str:
        return (f" slice=on rounds_alone={int(st.get('rounds_alone', 0))} rounds_beside={int(st.get('rounds_beside', 0))} "
                f"slices={int(st.get('slices', 0))} budget_ms={float(st.get('budget_ms', 0.0)):.0f} "
                f"b_park_ms_max={float(st.get('b_park_ms_max', 0.0)):.0f} d_wait_ms_max={float(st.get('d_wait_ms_max', 0.0)):.0f} "
                f"b_timeouts={int(st.get('b_timeouts', 0))} park_max_ms={float(st.get('park_max_ms', 0.0)):.0f}")


_SLICE = _SliceGate()


class SideDriver:
    """The scheduler's side read (one per scheduler, created at the first eligible chunk). Overlap loop contract:
    :meth:`poll` at the top of every iteration (pumps the mailbox; returns ``(batch, result)`` of a chunk whose forward and
    mailbox job are done -- the loop queues it as the iteration's ``last_batch`` result), :meth:`try_launch` instead of
    ``run_batch`` for an extend batch (True = it went to thread B, the iteration launched nothing here), :meth:`hold` from
    the gate while a chunk is in flight (no prefill pass is built), :meth:`idle` when the iteration had no batch."""

    def __init__(self, sched, ops: SideOps, clock: Optional[Callable[[], float]] = None):
        self.sched = sched
        self.ops = ops
        self.lane = SideLane()
        self.clock = clock or time.perf_counter
        self.batch = None
        self.ticket = None
        self.t_launch = 0.0
        self.read: Optional[_SideReadStat] = None
        self.completed = None  # the last batch completed on the side: the stage-1 gate opens no decode turn after it
        self.yielder = _LayerYield()
        self.disabled_why = ""
        self.last_kind = "side"  # formhp-k4-deadline-1102: the last eligibility verdict ("side" / "off") of try_launch
        self.chunk_decodes = 0  # decode rounds beside the chunk in flight (Q1 MUSS 2: proven)
        self.capture_named = False
        self.stats = {"launches": 0, "completed": 0, "failed": 0, "reads": 0}

    # -- state --------------------------------------------------------------------------------------------------------------
    def in_flight(self) -> bool:
        return self.batch is not None

    def _read_req(self, batch):
        reqs = getattr(batch, "reqs", None) or ()
        return reqs[0] if len(reqs) == 1 else None

    # -- eligibility ----------------------------------------------------------------------------------------------------------
    def eligible(self, batch) -> Tuple[str, str]:
        """('side', why) / ('off', why: a switch or a missing part, named once) / ('skip', why: this chunk is not a read beside
        the seats -- stage 1 as before, not named)."""
        if self.disabled_why:
            return "off", self.disabled_why
        if not side_on():
            return "off", "FLLIPER_FORMHP_PDCONC_SIDE=0" if on() else (_prefill_first.pdconc_off_why() or "pdconc self-test failed")
        s = self.sched
        if getattr(s, "_formhp_solo", False) is not True:
            return "off", "not the Form B host"
        # formhp-sideread-1102: no side read before a decode round's transient is measured (no seed): the serial decode turns
        # (stage 1) run until the first ``phase=round`` window closed; the booking then starts at the max seen
        try:
            from flliper.srt import formhp_round_transient as _frt

            if _frt.switch_on() and not _frt.measured():
                # the meter is fed by the PDFLIP-VRAM-PEAK round windows: with them off it never measures, so name THAT
                from flliper.srt.model_executor import vram_peak_window as _vpw

                if not _vpw._enabled():
                    return "off", ("decode round transient cannot be measured: FLLIPER_PDFLIP_VRAM_PEAK=0 turns the round windows "
                                   "off (stage 1 serial for the whole boot; switch the windows on, or FLLIPER_FORMHP_SIDE_ROUND_BOOK=0 "
                                   "to start side reads with no round booked)")
                return "off", "decode round transient not measured yet (stage 1 serial until the first decode window closes)"
        except Exception:  # noqa: BLE001 -- no meter: as before
            pass
        if not getattr(s, "enable_overlap", False):
            return "off", "overlap loop off"
        if getattr(s, "enable_unified_memory", False):
            return "off", "unified memory pool (its compaction moves rows the side forward reads)"
        w = getattr(s, "model_worker", None)
        if not all(callable(getattr(w, a, None)) for a in ("forward_extend_prepare", "forward_extend_target",
                                                           "forward_extend_finish")):
            return "off", "the model worker has no split extend (DFlashWorkerV2 only)"
        m = getattr(getattr(getattr(s, "tp_worker", None), "model_runner", None), "model", None)
        if getattr(m, "rounds_ahead", None) is not None:
            return "off", "the model sends its rounds ahead of the scheduler (formhp_rounds_ahead): this pass would not wait for the one that is out"
        if not _is_extend(batch):
            return "skip", "not an extend"
        fm = batch.forward_mode
        for flag in ("is_mixed", "is_split_prefill", "is_prebuilt"):
            f = getattr(fm, flag, None)
            if callable(f) and f():
                return "skip", flag
        if getattr(batch, "pdflip_skip_extend", False):
            return "skip", "skip extend"
        req = self._read_req(batch)
        if req is None:
            return "skip", "not a single read"
        rid = getattr(req, "rid", id(req))
        if self.read is None or self.read.rid != rid:
            if decode_seats(getattr(s, "running_batch", None)) <= 0:
                return "skip", "no seat decodes"
            total = read_launch_rows(req)
            if not is_beside(total):
                return "skip", f"read {total} <= kReadAlone"
        ok, why = adapters_ready(s)
        if not ok:
            return "off", why
        return "side", "ok"

    # -- the loop's calls -------------------------------------------------------------------------------------------------------
    def try_launch(self, batch) -> bool:
        if self.batch is not None:
            logger.error("%s side launch while a chunk is in flight (the gate should have held the prefill): serial", LOG_TAG)
            return False
        try:
            kind, why = self.eligible(batch)
        except Exception as e:  # noqa: BLE001 -- the chunk runs serially, named
            kind, why = "off", f"eligibility check raised {type(e).__name__}: {e}"
        if kind in ("side", "off"):
            self.last_kind = kind  # formhp-k4-deadline-1102: side_takes_chunk reads it (an "off" lane runs the next chunk serially)
        if kind != "side":
            if kind == "off":
                _note_off(why)
            if self.read is not None:
                self._end_read(f"serial ({why})")
            return False
        req = self._read_req(batch)
        rid = getattr(req, "rid", id(req))
        now = self.clock()
        if self.read is None or self.read.rid != rid:
            if self.read is not None:
                self._end_read("replaced")
            self.read = _SideReadStat(rid=rid, t0=now)
            self.stats["reads"] += 1
            self.lane.reset_counts()
        if not self.capture_named:
            self.capture_named = True
            cr = _CAPTURE_READY[0]
            if cr is not None and not cr[0]:
                logger.warning("%s side read runs, but the decode graphs were captured on the whole card (side path at the "
                               "capture: %s) -- beside the read the decode only has the priority stream (f bench: 3.3 vs "
                               "1.6 in the partition)", LOG_TAG, cr[1])
        ticket = self.ops.pre(batch)
        self.batch, self.ticket, self.t_launch = batch, ticket, now
        self._overdue_n = 0
        self.chunk_decodes = 0
        self.stats["launches"] += 1
        _SIDE_LIVE[0] = self
        import contextvars

        self.slicing = side_slice_on()
        if self.slicing:  # formhp-k5-sideslice-1102: the chunk and the decode rounds take turns at its layer boundaries
            _SLICE.activate(decode_seats(getattr(self.sched, "running_batch", None)) > 0)
        self.lane.start(self._work(batch, ticket), contextvars.copy_context())
        return True

    def _work(self, batch, ticket):
        ops = self.ops

        def work(post, should_stop):
            from contextlib import ExitStack

            with ExitStack() as stack:
                for cm in ops.contexts() or ():
                    stack.enter_context(cm)
                try:
                    yielding = side_yield_on() and self.yielder.begin(ops.layer_codes(), threading.get_ident())
                except Exception as e:  # noqa: BLE001 -- no yield for this chunk, named in the side line
                    self.yielder.why = f"begin raised {type(e).__name__}: {e}"
                    yielding = False
                try:
                    out = ops.target(batch, ticket)
                finally:
                    if yielding:
                        self.yielder.end()
            if should_stop():
                raise SideAborted("the side read was aborted after its forward")
            return post(lambda: ops.finish(batch, ticket, out))

        return work

    def _overdue_check(self) -> None:
        """Q1 pdconc1b S14: a side chunk running longer than FLLIPER_FORMHP_PDCONC_SIDE_OVERDUE_S (default 30 s; a 16k chunk takes
        1-3 s) is NAMED once per chunk and then every further period -- report only (watchdog rule 27.10.: the watchdog never
        kills); admission stays held while it runs."""
        try:
            lim = float(_env("FLLIPER_FORMHP_PDCONC_SIDE_OVERDUE_S", "30"))
        except ValueError:
            lim = 30.0
        if lim <= 0:
            return
        age = self.clock() - self.t_launch
        n = int(age // lim)
        if n >= 1 and n > getattr(self, "_overdue_n", 0):
            self._overdue_n = n
            self.overdue_named = getattr(self, "overdue_named", 0) + 1
            logger.warning("%s side chunk overdue: running %.1f s (limit %.0f s), jobs=%d -- admission held; report only",
                           LOG_TAG, age, lim, self.lane.jobs)

    def poll(self):
        """Top of an overlap-loop iteration: run the mailbox job; a chunk whose forward and job are done comes back as
        ``(batch, result)``. A read whose request vanished without a chunk in flight (abort) ends here."""
        if self.batch is None:
            if self.read is not None and not self._read_alive():
                self._end_read("gone")
            return None
        if self.lane.pump() and not self.lane.finished():
            self.lane.wait(IDLE_WAIT_S)  # thread B's rest after its job is a return: take the chunk this iteration
        if not self.lane.finished():
            self._overdue_check()
            return None
        if getattr(self, "slicing", False):
            r0 = self.read
            if r0 is not None:
                r0.slice_acc = _SLICE.fold_into(dict(getattr(r0, "slice_acc", None) or {}))
            _SLICE.deactivate()  # formhp-k5-sideslice-1102: the chunk's forward is done -- nothing to park
        ok, out, err = self.lane.take()
        batch, ticket = self.batch, self.ticket
        self.batch = self.ticket = None
        r = self.read
        if r is not None:
            r.chunks += 1
            r.chunk_ms_max = max(r.chunk_ms_max, (self.clock() - self.t_launch) * 1e3)
            r.jobs = self.lane.jobs
            r.job_ms_max = self.lane.job_ms_max
            r.yield_waits = self.yielder.waits
            r.yield_ms = self.yielder.waited_s * 1e3
        if not ok:
            self._fail(batch, ticket, err)
            return None
        self.stats["completed"] += 1
        self.completed = batch
        if self.chunk_decodes > 0 and not _STATE.proven:
            # Q1 review MUSS 2 for the side read: decode rounds really ran beside a chunk on thread B -> cap / routed armed
            _STATE.proven = True
            logger.info("%s proven: %d decode round(s) ran beside a side chunk -> lend cap %d rows and routed victims armed",
                        LOG_TAG, self.chunk_decodes, lend_cap_rows())
        if not self._read_alive():
            self._end_read("done")
        return batch, out

    def hold(self, running_batch, last_batch) -> bool:
        """The gate while a chunk is in flight: no prefill pass this iteration, the running batch decodes."""
        if getattr(self, "slicing", False):
            _SLICE.set_want(decode_seats(running_batch) > 0)  # formhp-k5-sideslice-1102: the chunk parks only while a seat decodes
        r = self.read
        now = self.clock()
        if r is not None:
            r.windows += 1
            if _decode_ran(last_batch):
                r.decodes += 1
                self.chunk_decodes += 1
            if r.last_hold is not None:
                gap_ms = (now - r.last_hold) * 1e3
                r.gap_max_ms = max(r.gap_max_ms, gap_ms)
                dl = deadline_ms()
                if dl > 0.0 and gap_ms > dl:
                    r.over_deadline += 1
                    _STATE.stats["deadline_over"] += 1
            r.last_hold = now
        return True

    def idle(self) -> bool:
        """The iteration ran no batch: with a chunk in flight wait for its job or its end (Basalt 2 ms) and run the job; no
        idle housekeeping (its pool checks would see the chunk's allocation outside every batch). False = not busy."""
        if self.batch is None:
            return False
        if self.lane.pump() == 0 and not self.lane.finished():
            self.lane.wait(IDLE_WAIT_S)
            self.lane.pump()
        sl = getattr(self.sched, "idle_sleeper", None)
        if sl is not None:
            try:
                sl.reset()
            except Exception:  # noqa: BLE001
                pass
        return True

    # -- ends -------------------------------------------------------------------------------------------------------------------
    def _read_alive(self) -> bool:
        r = self.read
        cr = getattr(self.sched, "chunked_req", None)
        return r is not None and cr is not None and getattr(cr, "rid", id(cr)) == r.rid

    def _fail(self, batch, ticket, err: Optional[BaseException]) -> None:
        _SLICE.deactivate()  # formhp-k5-sideslice-1102
        self.stats["failed"] += 1
        why = f"{type(err).__name__}: {err}" if err is not None else "unknown"
        logger.error("%s side read FAILED rid=%s: %s -- the read is abandoned (its request aborted), the seats decode on",
                     LOG_TAG, None if self.read is None else self.read.rid, why)
        _lane_abort(why, rows=_chunk_rows(batch), device=(ticket or {}).get("device") if isinstance(ticket, dict) else None)
        try:
            self.ops.fail(batch, ticket, err if err is not None else RuntimeError(why))
        except Exception as e:  # noqa: BLE001 -- named; the loop goes on
            logger.error("%s side read cleanup failed: %s: %s", LOG_TAG, type(e).__name__, e)
        self._end_read(f"failed ({why})")

    def _end_read(self, why: str) -> None:
        if self.batch is None:
            _SLICE.deactivate()  # formhp-k5-sideslice-1102: no chunk in flight any more
        r = self.read
        self.read = None
        if _SIDE_LIVE[0] is self and self.batch is None:
            _SIDE_LIVE[0] = None
        if r is None:
            return
        try:  # formhp-sidemem-events-fix-1108: the read's end is the event a trim deferred beside it waits for (no retry timer)
            from flliper.srt import formhp_side_mem as _sm

            _sm.side_read_ended()
        except Exception:  # noqa: BLE001
            pass
        try:  # formhp-a2-handback-ec-1108: the same event wakes a handback look deferred beside the read (review A4: new consumers hook here)
            from flliper.srt import formhp_handback_side as _hbs

            _hbs.side_read_ended()
        except Exception:  # noqa: BLE001
            pass
        logger.info("%s side rid=%s chunks=%d windows=%d decodes=%d jobs=%d job_ms_max=%.1f gap_max_ms=%.0f chunk_ms_max=%.0f "
                    "read_ms=%.0f yield_waits=%d yield_ms=%.0f%s deadline_ms=%.0f over_deadline=%d end=%s", LOG_TAG, r.rid, r.chunks,
                    r.windows, r.decodes, r.jobs, r.job_ms_max, r.gap_max_ms, r.chunk_ms_max, (self.clock() - r.t0) * 1e3,
                    r.yield_waits, r.yield_ms, (f" yield=off({self.yielder.why})" if self.yielder.why else "") + (_SliceGate.text(r.slice_acc) if getattr(r, "slice_acc", None) else ""),
                    deadline_ms(),
                    r.over_deadline, why)


def _chunk_rows(batch) -> Optional[int]:
    """The token rows of a side chunk (``extend_num_tokens``, else the sum of ``extend_lens``), None when unreadable."""
    try:
        n = getattr(batch, "extend_num_tokens", None)
        if n is None:
            n = sum(int(x) for x in (getattr(batch, "extend_lens", None) or ()))
        return int(n) or None
    except Exception:  # noqa: BLE001
        return None


def read_launch_rows(req) -> int:
    """The uncached rows of a read at the launch of a chunk (before the chunk is stashed): the rest including this chunk
    (:func:`exact_rest_rows` -- never the admission estimate ``uncached_rows``, see there)."""
    return exact_rest_rows(req)


def side_driver(sched, create: bool = False) -> Optional[SideDriver]:
    d = sched.__dict__.get("_formhp_pdconc_side")
    if d is None and create:
        d = SideDriver(sched, scheduler_side_ops(sched))
        ok, why = lane_selftest()
        if not ok:
            d.disabled_why = f"side lane self-test failed: {why}"
            logger.error("%s SIDE SELFTEST FAILED: %s -> stage 1 for this boot", LOG_TAG, why)
        sched._formhp_pdconc_side = d
    return d


def lane_selftest() -> Tuple[bool, str]:
    """The live process: a thread B posts one job, this thread pumps it, the result comes back, thread B ends."""
    lane = SideLane("formhp-pdconc-selftest")
    try:
        lane.start(lambda post, stop: post(lambda: threading.get_ident()) + 0)
        me = threading.get_ident()
        t_end = time.perf_counter() + 2.0
        while not lane.finished() and time.perf_counter() < t_end:
            if lane.pump() == 0:
                lane.wait(0.001)
        if not lane.finished():
            lane.abort()
            return False, "thread B did not end within 2 s"
        ok, out, err = lane.take()
        if not ok:
            return False, f"thread B raised {err!r}"
        if out != me:
            return False, "the mailbox job did not run on the scheduler thread"
        return True, "ok"
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {e}"


# -- the overlap loop's entry points (scheduler.py calls these; each never raises into the loop except a pre-forward error) --
def side_poll(sched):
    d = sched.__dict__.get("_formhp_pdconc_side")
    return None if d is None else d.poll()


def side_try_launch(sched, batch) -> bool:
    if not side_on():
        if sched.__dict__.get("_formhp_pdconc_side") is None:
            _note_off("FLLIPER_FORMHP_PDCONC_SIDE=0" if on() else (_prefill_first.pdconc_off_why() or "pdconc self-test failed"))
            return False
    d = side_driver(sched, create=True)
    return d.try_launch(batch)


def side_idle(sched) -> bool:
    d = sched.__dict__.get("_formhp_pdconc_side")
    return False if d is None else d.idle()


# ---------------------------------------------------------------------------------------------------------------------------
# the scheduler's side ops: run_batch's overlap branch for a spec-v2 extend, split at the target forward
# ---------------------------------------------------------------------------------------------------------------------------
# Mirrors managers/scheduler.py run_batch -> _run_batch_forward (overlap, generation, spec): the bookkeeping before the forward
# is the SAME code (_run_batch_forward(..., _formhp_preamble_only=True)); the steps around the worker call are listed in MIRRORED_RUN_BATCH_CALLS and checked against the
# scheduler source by test_formhp_pdconc_side_1029 (a new call there fails the test until this mirror names it).
MIRRORED_RUN_BATCH_CALLS = (
    "_prefix_lens_check.resolve_deferred", "_formhp_preamble_only", "future_map.resolve_seq_lens_cpu",
    "_confidence_budget_prepare", "forward_stream.wait_stream", "_pdflip_rearm_defer_tick", "resolve_forward_inputs",
    "_forward_isolation", "_projection.before_batch", "model_worker.forward_batch_generation", "batch_record_buf", "_srest.copy_done_ring",
    "_relay_forward_payload", "copy_stream.wait_stream", "copy_to_cpu", "_pdflip_d_ext_arm_done", "pfdense_end",
    "_pdflip_d_decode_gap.on_run_end",
)
#: run_batch steps a side chunk never takes, with the reason (eligibility excludes their case)
NOT_MIRRORED_RUN_BATCH_CALLS = {
    "_d_hostgap.defer_eligible": "decode batches only (pdflip_d_hostgap.defer_eligible)",
    "_pending_lens.complete": "decode batches only",
    "_formhp_rounds_ahead.step": "it answers a decode step, or waits for a round that is out; a model with such rounds takes no side chunk (SideDriver.eligible), for every other one it is a look",
    "set_latest_forward_done_event": "unified memory pool: not eligible",
    "set_inflight_forward": "unified memory pool: not eligible",
    "future_map.publish": "spec v2 publishes through on_publish (forward_extend_finish)",
    "_d_hostgap.snapshot_lower_bound": "decode batches only",
    "_d_hostgap.meter": "decode rounds only",
    "_dgap.end_round": "decode rounds only",
    "_gguf_path_census.census": "decode rounds only",
    "_gpc.end_round": "decode rounds only",
    "_run_batch_prebuilt": "prebuilt batches: not eligible",
    "maybe_send_cached_prefix_chunk": "PD prefill disaggregation: not Form B",
}


def _sched_mod(sched):
    import sys

    return sys.modules.get(type(sched).__module__)


def _ring_swap(sched, side: bool) -> None:
    """The 2-slot keep-alive ring of the overlap loop assumes one forward per iteration (scheduler.init_overlap); a side chunk
    lives across many decode iterations, so it pins into its own ring (the spill lane's pattern, _dispatch_concurrent_spill)."""
    if side:
        if not hasattr(sched, "_formhp_side_record_buf"):
            sched._formhp_side_record_buf, sched._formhp_side_record_ct = [None] * 2, 0
        sched._formhp_ring_saved = (sched.batch_record_buf, sched.batch_record_ct)
        sched.batch_record_buf, sched.batch_record_ct = sched._formhp_side_record_buf, sched._formhp_side_record_ct
    else:
        sched._formhp_side_record_buf, sched._formhp_side_record_ct = sched.batch_record_buf, sched.batch_record_ct
        sched.batch_record_buf, sched.batch_record_ct = sched._formhp_ring_saved
        sched._formhp_ring_saved = None


def _record_streams(obj, streams) -> None:
    """Tensors thread B produced on its stream are read later on the forward / copy streams: tell the caching allocator."""
    import torch

    seen = set()

    def rec(x, depth=0):
        if x is None or depth > 2 or id(x) in seen:
            return
        seen.add(id(x))
        if isinstance(x, torch.Tensor):
            if x.is_cuda:
                for s in streams:
                    if s is not None:
                        x.record_stream(s)
            return
        if isinstance(x, (list, tuple)):
            for y in x:
                rec(y, depth + 1)
            return
        d = getattr(x, "__dict__", None)
        if d:
            for y in list(d.values()):
                rec(y, depth + 1)

    rec(obj)


SIDE_ZEROED: Dict[str, int] = {"chunks": 0, "buffers": 0}


def zero_side_workspaces_here() -> int:
    """Q1 pdconc1b MUSS 3 (30.10.): thread B zeroes the side lane's flashinfer float workspaces (formhp_pdconc_tsafe.
    zero_side_workspaces, the #50 contract the scheduler's request-finish zeroing does not reach: it zeroes lane None only) on its
    own stream before EVERY side chunk -- a memset of the 384 MiB workspace (~0.2 ms at the 5090's bandwidth) beside a 1-3 s
    chunk; 'before the first chunk of each read' would need a read boundary on thread B, every chunk is the same contract and
    simpler. Returns the buffers zeroed; never raises (named once)."""
    try:
        from flliper.srt import formhp_pdconc_tsafe as T

        n = int(T.zero_side_workspaces())
        SIDE_ZEROED["chunks"] += 1
        SIDE_ZEROED["buffers"] += n
        return n
    except Exception as e:  # noqa: BLE001
        if not getattr(zero_side_workspaces_here, "_named", False):
            zero_side_workspaces_here._named = True  # type: ignore[attr-defined]
            logger.warning("%s side workspace zeroing failed: %s: %s (named once)", LOG_TAG, type(e).__name__, e)
        return 0


SIDE_PREPARED: Dict[str, Any] = {"done": False, "why": "not prepared"}


#: thread B's cuBLAS state on the HOST card, as the plan books it on EVERY rank: cublasCreate's raw pool on sm90+ (56 MiB,
#: formhp_pf_overlap.CUBLAS_HANDLE_DRV_BYTES_SM90) + torch's workspace for one stream on sm 9/10/12 (32 MiB) -- the 5090 floor
#: formhp_pf_overlap documents ("3 x (56 + 32)"). A CONSTANT, not formhp_pf_overlap.cublas_children_mib(): that one reads THIS
#: rank's device (sm86 on a 3080: 4 + 8 MiB) and the host's measurement -- formb202pdb (36f0282bf) died in
#: check_declarations, every rank solving the host's slots with its own figure (tier_map 98d1e715.. vs fbf3b149..).
SIDE_CUBLAS_HOST_MIB = 56 + 32


def _env_on(name: str, default: bool = True) -> bool:
    return _env_bool(name, default)


def side_booking_mib() -> int:
    """formhp_plan's host post for thread B (attention workspace + cuBLAS handle/workspace), RANK-UNIFORM: every rank solves the
    same boot plan (host slots -> tier map, agreed in check_declarations), so the figure reads only the environment the launcher
    hands every rank alike -- FLLIPER_FORMHP_PDCONC / _SIDE / _TSAFE (raw env, no runtime state) and
    FLLIPER_FLASHINFER_WORKSPACE_SIZE -- plus the host-card constant :data:`SIDE_CUBLAS_HOST_MIB`. Booked while the switches are
    on (then :func:`prepare_side_at_construction` allocates it on the host); 0 otherwise (the kill switches leave the plan
    bit-identical)."""
    from flliper.srt import formhp_prefill_first as _pf

    # formhp-prefill-first-1104: the master switch as every rank reads it (FLLIPER_FORMHP_PDCONC and not prefill-first, raw env)
    if not (_pf.pdconc_env_on() and _env_on("FLLIPER_FORMHP_PDCONC_SIDE") and _env_on("FLLIPER_FORMHP_PDCONC_TSAFE")):
        return 0
    try:
        ws = int(_env("FLLIPER_FLASHINFER_WORKSPACE_SIZE", str(384 * 1024 * 1024)))
    except ValueError:
        ws = 384 * 1024 * 1024
    return int(-(-ws // (1 << 20))) + SIDE_CUBLAS_HOST_MIB + SIDE_EAGER_INPUT_MIB


#: formhp-sideeager-1102: thread B's own eager input registry (EagerRunner.ensure_lane_registry under SIDE_LANE_ID, built with the side
#: backend before READY): 48 B per row (input_ids + positions + out_cache_loc int64, mrope_positions 3 x int64) at the side chunk cap --
#: 0.75 MiB at 16384 rows; 1 MiB covers caps up to 21845 rows (a larger chunk grows the registry, named in the log). A CONSTANT, rank-uniform.
SIDE_EAGER_INPUT_MIB = 1


def _runner_device_index(mr) -> Optional[int]:
    """formhp-pdconcfix-1030: the CUDA device index of a model runner. ``ModelRunner.device`` is the STRING "cuda" (a torch.device
    only in some callers): ``getattr("cuda", "index")`` is ``str.index`` -- the bound method went to torch as the device (boot
    2eab684f82 1030_071049 L1780: "side thread NOT prepared at construction: ValueError: Expected a torch.device with a specified
    index or an integer, but got:<built-in method index of str object ...>", every long read stayed on stage 1). An int index of
    a torch.device first, then ``gpu_id``, then None (the thread's current device)."""
    import torch

    d = getattr(mr, "device", None)
    if isinstance(d, torch.device) and d.index is not None:
        return int(d.index)
    if isinstance(d, int) and not isinstance(d, bool):
        return int(d)
    if isinstance(d, str) and ":" in d:
        try:
            return int(d.split(":", 1)[1])
        except ValueError:
            pass
    g = getattr(mr, "gpu_id", None)
    if isinstance(g, int) and not isinstance(g, bool):
        return int(g)
    return None


def prepare_side_at_construction(sched) -> Tuple[bool, str]:
    """Q1 pdconc1b MUSS 4 (30.10.): called on the Form B host at construction, before READY (formhp_detach, right after the
    scheduler is marked solo): thread B's attention backend is built and its cuBLAS handle/workspace warmed for its stream ON the
    persistent thread B (formhp_side_thread.prepare_side), the allocation formhp_plan booked (:func:`side_booking_mib`). The side
    driver never builds it later (a missing backend = stage 1, named). Never raises."""
    if not side_on() or not tsafe_ready()[0]:
        SIDE_PREPARED.update(done=False, why="side path switched off")
        return False, SIDE_PREPARED["why"]
    try:
        from flliper.srt import formhp_side_thread as ST

        mr = _model_runner(sched)
        if mr is None:
            raise RuntimeError("no model runner on the scheduler")
        got = ST.prepare_side(mr, _runner_device_index(mr))
        SIDE_PREPARED.update(done=True, why=str(got))
        logger.info("%s side thread prepared at construction (booked %d MiB): %s", LOG_TAG, side_booking_mib(), got)
        return True, "prepared"
    except Exception as e:  # noqa: BLE001 -- named; the side path then stays on stage 1
        SIDE_PREPARED.update(done=False, why=f"{type(e).__name__}: {e}")
        logger.warning("%s side thread NOT prepared at construction: %s -> long reads stay on stage 1", LOG_TAG,
                       SIDE_PREPARED["why"])
        return False, SIDE_PREPARED["why"]


# ---------------------------------------------------------------------------------------------------------------------------
# formhp-sidelens-1102: the side chunk's host lengths are checked against the batch's own prefix + extend lists
# ---------------------------------------------------------------------------------------------------------------------------
_LENS_SAID = [0]


def side_lens_truth(batch) -> Optional[List[int]]:
    """The extend batch's sequence lengths from the HOST lists ``prepare_for_extend`` wrote (prefix + extend per request): what ``seq_lens`` of an
    extend batch IS by construction; None when the lists are not there."""
    try:
        pl, el = getattr(batch, "prefix_lens", None), getattr(batch, "extend_lens", None)
        if pl is None or el is None or len(pl) != len(el) or len(pl) == 0:
            return None
        return [int(p) + int(e) for p, e in zip(pl, el)]
    except Exception:  # noqa: BLE001
        return None


def side_lens_host(batch) -> Optional[List[int]]:
    try:
        t = getattr(batch, "seq_lens_cpu", None)
        return None if t is None else [int(x) for x in t.tolist()]
    except Exception:  # noqa: BLE001
        return None


def side_lens_guard(batch, where: str, expect: Optional[List[int]] = None) -> Optional[List[int]]:
    """formhp-sidelens-1102 (230v: ``QSA-PREFIX-GRAIN rid=a0a37fde prefix=427291 row=0``: the side chunk's own prefix is 149312 -- grain
    aligned -- but ``seq_lens_cpu[0]`` read 427355, the length of a running DECODE seat (rid 8ff37cda, prompt 427326 + 29) = a shared / overwritten
    host buffer, not an off-grain chunk end; the read was lost after 161 ms and lane P closed). The batch's host lengths are compared with its own
    prefix + extend lists; a difference is NAMED (row, both values, rids, where) and REPAIRED from the lists (host tensor and device ``seq_lens``,
    in place when the tensor is shared with a ForwardBatch) -- an extend batch's lengths are prefix + extend by construction. ``expect`` = the
    snapshot taken at the earlier stage: a change since then is named and restored the same way. Returns the lengths the batch carries now.
    Never raises."""
    try:
        import torch

        truth = expect if expect is not None else side_lens_truth(batch)
        cur = side_lens_host(batch)
        if truth is None or cur is None or cur == truth:
            return truth if truth is not None else cur
        _LENS_SAID[0] += 1
        if _LENS_SAID[0] <= 8:
            rids = [str(getattr(r, "rid", "?"))[:12] for r in (getattr(batch, "reqs", None) or ())]
            bad = [(i, c, t) for i, (c, t) in enumerate(zip(cur, truth)) if c != t][:4]
            logger.warning("%s side lens guard (%s): seq_lens_cpu differs from the batch's own %s -- rows (row, carried, expected) %s, rids %s: a "
                           "host length buffer shared with a decode batch? REPAIRED from the lists before the forward (n=%d)", LOG_TAG, where,
                           "snapshot" if expect is not None else "prefix + extend lists", bad, rids, _LENS_SAID[0])
        host = batch.seq_lens_cpu
        host.copy_(torch.tensor(truth, dtype=host.dtype))
        dev = getattr(batch, "seq_lens", None)
        if isinstance(dev, torch.Tensor) and dev.numel() == len(truth):
            dev.copy_(torch.tensor(truth, dtype=dev.dtype, device=dev.device))
        if getattr(batch, "seq_lens_sum", None) is not None:
            batch.seq_lens_sum = int(sum(truth))
        return truth
    except Exception as exc:  # noqa: BLE001 -- a guard never stops a chunk
        logger.warning("%s side lens guard (%s) failed: %s: %s", LOG_TAG, where, type(exc).__name__, exc)
        return None


def scheduler_side_ops(sched) -> SideOps:
    import torch

    own_stream: List[Any] = [None]

    def stream():
        return side_stream_for(own_stream)  # the prefill partition, else an own default-priority stream

    def pre(batch):
        mod = _sched_mod(sched)
        plc = getattr(mod, "_prefix_lens_check", None)
        if plc is not None and plc.has_deferred() and not getattr(batch, "pdflip_skip_extend", False):
            plc.resolve_deferred()
        sched._run_batch_forward(batch, None, _formhp_preamble_only=True)  # the same bookkeeping, up to the forward
        from flliper.srt import projection as _projection
        from flliper.srt.managers.overlap_utils import resolve_forward_inputs

        sched.future_map.resolve_seq_lens_cpu(batch)
        if getattr(sched, "_confidence_budget_prepare", None) is not None:
            sched._confidence_budget_prepare(batch, sched.future_map)
        _lens = side_lens_guard(batch, "pre")  # formhp-sidelens-1102: the host lengths are the batch's own prefix + extend, before anything reads them
        t: Dict[str, Any] = {"iso": None, "device": torch.cuda.current_device(), "stream": stream(), "lens": _lens}
        with sched.forward_stream_ctx:
            sched.forward_stream.wait_stream(sched.schedule_stream)
            sched._pdflip_rearm_defer_tick(batch)
            resolve_forward_inputs(batch, sched.future_map)
            _ring_swap(sched, True)
            try:
                iso = sched._forward_isolation(batch, overlap=True)
                iso.__enter__()
                t["iso"] = iso
                t["ring_ct"] = sched.batch_record_ct
            finally:
                _ring_swap(sched, False)
            t["future_indices"] = batch.req_pool_indices
            _projection.before_batch(batch)   # FORMHP-PROJECTION: this chunk's strength, before ev_in; the rounds beside it read the seats' buffer
            sched.model_worker.forward_extend_prepare(batch)
            ev = torch.cuda.Event()
            ev.record(sched.forward_stream)
            t["ev_in"] = ev
        return t

    def contexts():
        cms = []
        ctx, _ = side_thread_context()
        if ctx is not None:
            cms.append(ctx())
        be, _ = side_prefill_backend(sched)
        if be is not None:
            cms.append(be())
        return cms

    def target(batch, t):
        side_lens_guard(batch, "target start (thread B)", expect=t.get("lens"))  # formhp-sidelens-1102: unchanged since pre, else named + restored
        torch.cuda.set_device(t["device"])
        s = t["stream"]
        s.wait_event(t["ev_in"])
        with torch.cuda.stream(s):
            zero_side_workspaces_here()  # Q1 pdconc1b MUSS 3: the #50 contract for thread B's own workspaces, every side chunk
            out = sched.model_worker.forward_extend_target(batch)
            ev = torch.cuda.Event()
            ev.record(s)
        t["ev_out"] = ev
        return out

    def _close_iso(t):
        iso = t.get("iso")
        if iso is not None:
            t["iso"] = None
            iso.__exit__(None, None, None)  # the snapshot restore (its finally) -- the same on success and failure

    def finish(batch, t, out):
        from functools import partial

        mod = _sched_mod(sched)
        fi = t["future_indices"]
        try:
            with sched.forward_stream_ctx:
                sched.forward_stream.wait_event(t["ev_out"])
                _record_streams(out, (sched.forward_stream, sched.copy_stream))
                out = sched.model_worker.forward_extend_finish(batch, out, on_publish=partial(sched.future_map.publish, fi),
                                                               bind_owner=True)
                if out.extra_keep_alive_refs:
                    buf = sched._formhp_side_record_buf[t["ring_ct"]]
                    if buf is not None:
                        buf.extend(out.extra_keep_alive_refs)
                srest = getattr(mod, "_srest", None)
                ring = srest.copy_done_ring(sched) if srest is not None and out.delay_sample_func is None else None
                out.copy_done = sched.device_module.Event() if ring is None else ring.acquire()
                if out.delay_sample_func is None:
                    sched._relay_forward_payload(fi, out)
                    sched.copy_stream.wait_stream(sched.forward_stream)
                    with sched.copy_stream_ctx:
                        out.copy_to_cpu(return_logprob=batch.return_logprob, return_hidden_states=batch.return_hidden_states)
                else:
                    out.future_indices = fi
        finally:
            _close_iso(t)
        batch.input_ids = None
        batch.spec_info = out.next_draft_input
        batch.spec_info.future_indices = fi
        if getattr(sched, "pdflip_d_ext_beacon", None) is not None:
            sched._pdflip_d_ext_arm_done(batch)
        if batch.return_logprob:
            out.extend_input_len_per_req = [r.extend_range.length if r.extend_range is not None else 0 for r in batch.reqs]
            out.extend_logprob_start_len_per_req = batch.extend_logprob_start_lens
        else:
            out.extend_input_len_per_req = None
            out.extend_logprob_start_len_per_req = None
        hooks = getattr(mod, "_formhp_hooks", None)
        if hooks is not None:
            hooks.pfdense_end(sched, batch)
        gap = getattr(mod, "_pdflip_d_decode_gap", None)
        if gap is not None:
            gap.on_run_end(sched, batch)
        return out

    def fail(batch, t, err):
        try:
            if t is not None:
                ev = t.get("ev_out")
                with sched.forward_stream_ctx:
                    if ev is not None:
                        sched.forward_stream.wait_event(ev)
                    elif t.get("stream") is not None:
                        sched.forward_stream.wait_stream(t["stream"])
                _close_iso(t)
        finally:
            abort_reqs(sched, batch, f"{LOG_TAG} side read failed: {type(err).__name__}: {err}")

    def layer_codes():
        fn, _ = _adapter("side_layer_codes", SIDE_LAYER_CODES_AT)
        if fn is not None:
            try:
                return list(fn(_model_runner(sched)) or ())
            except Exception:  # noqa: BLE001
                return ()
        return default_layer_codes(_model_runner(sched))

    return SideOps(pre=pre, target=target, finish=finish, fail=fail, contexts=contexts, layer_codes=layer_codes)


def default_layer_codes(model_runner) -> List[Any]:
    """The decoder layer's forward code object of the target model (one class for all layers), or []."""
    import inspect

    try:
        layers = model_runner.model.model.layers
        f = inspect.unwrap(type(layers[0]).forward)
        return [f.__code__]
    except Exception:  # noqa: BLE001
        return []


def abort_reqs(sched, batch, msg: str) -> None:
    """A failed side chunk: its requests are finished with an abort (FINISH_ABORT, named), their KV released WITHOUT a tree
    insert (the chunk's rows were never written), the chunked request cleared, the abort streamed to the client."""
    reqs = list(getattr(batch, "reqs", None) or ())
    for req in reqs:
        if getattr(sched, "chunked_req", None) is req:
            sched.chunked_req = None
        try:
            req.set_finish_with_abort(msg)
            req.finished_reason, req.to_finish = req.to_finish, None
        except Exception as e:  # noqa: BLE001
            logger.error("%s abort of rid=%s failed: %s: %s", LOG_TAG, getattr(req, "rid", "?"), type(e).__name__, e)
        try:
            from flliper.srt.mem_cache.common import release_kv_cache

            release_kv_cache(req, sched.tree_cache, is_insert=False)
        except Exception as e:  # noqa: BLE001
            logger.error("%s KV release of rid=%s failed: %s: %s", LOG_TAG, getattr(req, "rid", "?"), type(e).__name__, e)
    try:
        if reqs:
            # formhp-pdconc-abortout-1102 (FAB0: "abort output failed: AttributeError: 'Scheduler' object has no attribute 'stream_output'" -- the client of
            # the aborted read never heard of it): the Scheduler streams through its OutputStreamer component (scheduler.py abort paths:
            # ``self.output_streamer.stream_output([req], req.return_logprob)``); an aborted request carries no logprobs, so False
            streamer = getattr(sched, "output_streamer", None)
            if streamer is None:
                raise AttributeError("the scheduler has no output_streamer")
            streamer.stream_output(reqs, False)
    except Exception as e:  # noqa: BLE001
        logger.error("%s abort output failed: %s: %s", LOG_TAG, type(e).__name__, e)


# ---------------------------------------------------------------------------------------------------------------------------
# self-test in the real path
# ---------------------------------------------------------------------------------------------------------------------------
class _FM:
    def __init__(self, extend: bool):
        self._e = extend

    def is_extend(self) -> bool:
        return self._e

    def is_decode(self) -> bool:
        return not self._e


class _B:
    def __init__(self, reqs, extend: bool, chunked_req=None):
        self.reqs = list(reqs)
        self.forward_mode = _FM(extend)
        self.is_prefill_only = False
        self.chunked_req = chunked_req  # ScheduleBatch.init_new(chunked_req=self.chunked_req)

    def filter_out(self, req) -> None:
        """The exact effect of ``ScheduleBatch.filter_batch(chunked_req_to_exclude=[req])`` on the fields the gate reads: the
        request leaves ``reqs``; ``chunked_req`` and ``forward_mode`` stay."""
        self.reqs = [r for r in self.reqs if r is not req]

    def is_empty(self) -> bool:
        return not self.reqs


def _simulate(clock_steps: Sequence[float], chunks: int, total: int, seats: int) -> List[str]:
    """Drives the gate through one read on a stand-in scheduler; returns the pass kinds ('P' chunk / 'D' decode)."""
    saved = (_STATE, _clock)
    t = [0.0]
    reset_for_tests(lambda: t[0])
    _STATE.selftested = True
    _IN_SELFTEST[0] = True
    try:
        class _R:
            rid = "selftest"
            origin_input_ids = [0] * total
            prefix_indices: List[int] = []
            extend_range = None

        from flliper.srt.utils.common import Range

        req = _R()
        sched = type("S", (), {})()
        sched.chunked_req = None
        run = _B([object() for _ in range(seats)], extend=False)
        out: List[str] = []
        last = None
        done = 0
        step = iter(clock_steps)
        width = -(-total // chunks)
        for _ in range(4 * chunks + 64):
            if last is not None and sched.chunked_req is not None and last.forward_mode.is_extend():
                last.filter_out(sched.chunked_req)  # get_next_batch_to_run's merge filter, BEFORE the gate
            if decode_turn(sched, run, last):
                out.append("D")
                last = _B(run.reqs, extend=False)
            else:
                if done >= total:
                    break
                n = min(width, total - done)
                req.extend_range = Range(done, done + n)
                done += n
                req.prefix_indices = list(range(done))  # the stash after the chunk (scheduler.py stash_chunked_request)
                sched.chunked_req = req if done < total else None
                out.append("P")
                last = _B([req], extend=True, chunked_req=sched.chunked_req)
            t[0] += next(step, 0.1)
        return out
    finally:
        _IN_SELFTEST[0] = False
        globals()["_STATE"], globals()["_clock"] = saved


def selftest(sched) -> Tuple[bool, str]:
    """Run once at the first gate call on the live scheduler: the attributes the gate reads exist, and the state machine on a
    stand-in read of 3 chunks beside 2 seats yields chunk / decode turn / chunk / decode turn / chunk (a decode round between
    every two chunks, none before the first), and a read <= kReadAlone holds nothing."""
    for a in ("chunked_req", "running_batch", "last_batch"):
        if not hasattr(sched, a):
            return False, f"scheduler has no {a!r}"
    ra = read_alone_rows()
    seq = _simulate([1.0] * 64, chunks=3, total=ra + 3 * 1024, seats=2)
    s = "".join(seq)
    if not s.startswith("PD") or s.count("P") != 3 or "PP" in s.rstrip("D"):
        return False, f"stand-in read beside 2 seats ran {s!r} (want P, D.., P, D.., P)"
    seq2 = _simulate([1.0] * 64, chunks=2, total=max(2, ra), seats=2)
    s2 = "".join(seq2)
    if deadline_on():
        # formhp-k4-deadline-1102: a read <= kReadAlone gives the seats their round after each chunk too (no multi-second stall)
        if not s2.startswith("PD") or s2.count("P") != 2 or "PP" in s2:
            return False, f"stand-in read of {ra} rows (<= kReadAlone) beside 2 seats ran {s2!r} (want P, D.., P, D..: deadline turns)"
    elif "D" in s2:
        return False, f"a read of {ra} rows (<= kReadAlone) held the prefill: {s2!r}"
    return True, "ok"


# 1b wiring: the decode capture asks this predicate -- registered at import, i.e. before the boot's first
# decode capture (DecodeCudaGraphRunner imports this module inside its capture, then parallel_state.graph_capture asks
# capture_stream -> side_ready)
set_side_ready(side_path_ready)
