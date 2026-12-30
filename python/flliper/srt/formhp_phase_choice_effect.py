"""formhp-phase-choice-effect-1102 v3 (reviews 85 + delta): the FEATURE-EFFECT line of the grey decision node 'phase-choice' -- does this pass run a
Prefill chunk or decode. Decision-free and exception-safe: counts and one line per window only; cost a few us per call; every helper catches internally.

  FEATURE-EFFECT name=phase-choice metric=queue_wait_ms ... physics=<p50 wall_ms> physics_src=p50_FORMHP-DSTEP_wall_ms_same_window
                 cost=decode_runde_oder_prefill_serie_haelt_zulassung_auf verdict=... waited= no_stamp_fallback= free_seat_waits= free_seat_waits_prefill= free_seat_wait_s= target_live= round_p50= round_n=
(formhp-dqhsoft-1106: a pass that runs ANOTHER request's prefill chunk holds a head with a free seat back as well -- free_seat_waits_prefill, and the stall time in seconds)

What the reviews fixed:
* B1 -- queue_wait_ms is the WAIT alone: ``time_stats.forward_entry_time`` (set once at admission: set_forward_entry_time, scheduler.py:20500/:20687 via
  set_time_batch; the setter ignores a second call) minus ``Req.wedge_arrival_time`` (arrival clock of the admission-wedge instrument, invariant_checker.py:
  1407). The stats LINE prints after the first chunk's forward, so 'now minus arrival' would add the chunk's compute time (~1.3 s of an 8k chunk on an empty
  server). Missing entry stamp -> arrival->now remains as fallback, counted in ``no_stamp_fallback`` and visible in the line. Named, not fixed: a pdflip
  resubmit carries its time_stats and ``reset_prefill_retry_time`` (observability/req_time_stats.py:745) clears the entry stamp while wedge_arrival_time
  keeps the ORIGINAL arrival -- such a req reads an inflated wait once more (first chunk after the retry).
* B2 -- the stall count runs AFTER the pass's admission (scheduler calls round_side right behind get_next_batch_to_run) AND only when the phase-choice node
  itself held the head back: the pass ran a DECODE round or no batch at all. A pass that runs a prefill chunk (extend/mixed) chose prefill visibly -- the
  head waits exactly one round more, that is the design, not a stall. A head admitted in exactly this pass carries its forward-entry stamp already and does
  not count either. Counted = head still queued without entry stamp, older than the judgement line, seats allocatable. Bound = TARGET: FACTOR x the window's
  round p50 (registered fallback while unmeasured).
* B3 -- every call site wraps its import + call in try (scheduler.py / metrics_reporter.py / formhp_dstep.py hunks).

Physics: a waiting request whose seats are free starts at the NEXT round boundary (prefill immediately, RULES R2); the window's own FORMHP-DSTEP wall_ms
median (``physics_fn``) is that bound live. Target = FACTOR x that median, named in the line (target= / target_live=). Verdict ladder: NO_EFFECT (nothing
waiting fed), OK (p90 <= target), AT_PHYSICS (inside 1.15 x one round), HARM (>= HARM_STALLS counted stalls), IMPL_GAP otherwise. The kv_budget half of
the stall check stays readable on the FORMHP-ROOM-GATE / D-ADMIT lines; the counter here is the seat half.

formhp-zulassung-1109 F3: the verdict judges ``seat_free_ms`` -- the wait FROM THE MOMENT A SEAT WAS FREE with a queue -- and not the
queue wait (``queue_wait_ms``, which stays the line's head metric): 74-87 % of the queue wait is capacity (6 seats, 7-12 clients), a time no admission rule can shorten, and
a verdict over it called every loaded minute HARM. ``seat_free_ms = forward_entry - max(arrival, stamp)``; the stamp (``_SEATFREE['t']``) is set only at EVENTS (a seat event of
the RUN with a queue, a RUN end that took dead rows out of the batch, the post-pass seat read) and reset when no seat is allocatable or nobody waits. The line names
``verdict_basis=seat_free_ms``, ``seat_free_p50/p90/n``, ``seat_full_share`` (= 1 - sum seat_free / sum queue_wait: the capacity part of the wait), ``by_gate=`` (the admission
gate note that held a head back beside a free seat) and ``after_end=`` (the last RUN's end reason at that moment). Decision-free, counts only, nothing per round."""
from __future__ import annotations

import time
from typing import Any, Optional, Tuple

NAME = "phase-choice"
#: fallback while the window has no FORMHP-DSTEP median yet; the live target is FACTOR x the measured round p50
TARGET_FALLBACK = 110.0
FACTOR = 2.0
#: the AT_PHYSICS band above one round (a wait still sitting on the boundary of immediate start)
AT_TOL = 1.15
#: counted stalls (head waits past the bound beside free seats, never admitted) before the window says HARM
HARM_STALLS = 5


def _fe() -> Optional[Any]:
    try:
        from flliper.srt import feature_effect as fe

        if NAME not in fe._FEATURES:
            fe.register(NAME, "queue_wait_ms", TARGET_FALLBACK, None, cost="decode_runde_oder_prefill_serie_haelt_zulassung_auf", lower_is_better=True,
                        physics_src="p50_FORMHP-DSTEP_wall_ms_same_window(prefill_sofort_an_der_naechsten_Rundengrenze)",
                        physics_fn=_physics, verdict_fn=_verdict)
        return fe
    except Exception:  # noqa: BLE001 -- an instrument
        return None


def _stamp(x: Any) -> float:
    try:
        f = float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else 0.0
    except (TypeError, ValueError):
        f = 0.0
    return f if f > 0.0 else 0.0


def _arrival(req: Any) -> float:
    """The arrival stamp (wedge clock, perf_counter-based), 0.0 when unreadable."""
    return _stamp(getattr(req, "wedge_arrival_time", None)) or _stamp(getattr(getattr(req, "time_stats", None), "scheduler_recv_time", None))


def _entry(req: Any) -> float:
    """First-forward-entry stamp of the request (set once at admission), 0.0 while it never entered a batch."""
    return _stamp(getattr(getattr(req, "time_stats", None), "forward_entry_time", None))


def _bound(f: Any) -> float:
    """The window's judgement line: FACTOR x the measured round p50, else the registered fallback."""
    try:
        from flliper.srt import feature_effect as fe

        rounds = f.samples.get("round_ms", []) if f is not None else []
        phys = fe.pct(rounds, 0.5) if rounds else 0.0
        return FACTOR * phys if phys > 0 else float(f.hyp.target or TARGET_FALLBACK)
    except Exception:  # noqa: BLE001
        return float(TARGET_FALLBACK)


def _physics(f: Any, win_s: float) -> Tuple[Optional[float], str]:
    rounds = f.samples.get("round_ms", [])
    if not rounds:
        return None, "unknown(kein_FORMHP-DSTEP_im_Fenster)"
    from flliper.srt import feature_effect as fe

    return fe.pct(rounds, 0.5), "p50_FORMHP-DSTEP_wall_ms_same_window"


def _top(counters: Any, prefix: str, n: int = 5) -> str:
    """``a:3,b:2`` -- the counters named ``<prefix><name>`` of the window, the most frequent first ('-' = none)."""
    try:
        items = sorted(((k[len(prefix):], int(v)) for k, v in counters.items() if k.startswith(prefix) and v), key=lambda kv: (-kv[1], kv[0]))
        return ",".join(f"{k}:{v}" for k, v in items[:n]) or "-"
    except Exception:  # noqa: BLE001
        return "-"


def _verdict(f: Any, win_s: float) -> Tuple[str, str, str]:
    from flliper.srt import feature_effect as fe

    ms = f.samples.get("metric", [])
    sf = f.samples.get("seat_free_ms", [])
    rounds = f.samples.get("round_ms", [])
    stalls = int(f.counters.get("free_seat_waits", 0)) + int(f.counters.get("free_seat_waits_prefill", 0))   # a prefill series holds the head back too
    phys = fe.pct(rounds, 0.5) if rounds else None
    tgt = _bound(f)
    f.hyp.target = tgt  # the live target: named in the line through hyp.target (review 85)
    wait_sum, sf_sum = float(f.counters.get("queue_wait_ms_sum", 0.0)), float(f.counters.get("seat_free_ms_sum", 0.0))
    share = f"{max(0.0, min(1.0, 1.0 - sf_sum / wait_sum)):.2f}" if wait_sum > 0 else "-"
    extra = (f"waited={int(f.counters.get('waited', 0))} no_stamp_fallback={int(f.counters.get('no_stamp_fallback', 0))} "
             f"free_seat_waits={stalls} free_seat_waits_prefill={int(f.counters.get('free_seat_waits_prefill', 0))} "
             f"free_seat_wait_s={float(f.counters.get('free_seat_wait_s', 0.0)):.1f} target_live={tgt:.1f} round_p50={f'{phys:.1f}' if rounds else '-'} "
             f"round_n={len(rounds)} verdict_basis=seat_free_ms seat_free_p50={fe.fmt(fe.pct(sf, 0.5)) if sf else '-'} seat_free_p90={fe.fmt(fe.pct(sf, 0.9)) if sf else '-'} "
             f"seat_free_n={len(sf)} seat_free_nostamp={int(f.counters.get('seat_free_nostamp', 0))} seat_full_share={share} "
             f"by_gate={_top(f.counters, 'stall_gate:')} after_end={_top(f.counters, 'stall_end:')}")
    if not ms:
        return "NO_EFFECT", "keine_wartende_Anfrage_mit_erstem_Chunk_im_Fenster", extra
    p90 = fe.pct(sf if sf else ms, 0.9)    # formhp-zulassung-1109 F3: the wait from the free seat on (queue_wait only where no seat sample exists)
    if p90 <= tgt:
        return "OK", f"p90_{fe.fmt(p90)}_ms_<=_{fe.fmt(tgt)}_ms_(2_x_gemessene_Runde)_seat_free", extra
    if phys is not None and p90 <= phys * AT_TOL:
        return "AT_PHYSICS", f"p90_{fe.fmt(p90)}_ms_am_Band_{fe.fmt(phys * AT_TOL)}_(1.15_x_Runde_{fe.fmt(phys)})_seat_free", extra
    if stalls >= HARM_STALLS:
        return "HARM", f"{stalls}_Stalls_kopflang_warten_ohne_Zulassung_bei_freien_Sitzen_im_Decode_Pass", extra
    return "IMPL_GAP", f"p90_{fe.fmt(p90)}_ms_ueber_Ziel_und_Band_{fe.fmt(phys * AT_TOL) if phys is not None else 'ohne_Runde_gemessen'}_seat_free", extra


#: formhp-dqhsoft-1106 (item 15a): a smoothed decode round (ms) kept across the windows -- the soft time a held head with a free seat may wait before DQH prices
#: it again (``formhp_dqh_funds.seat_free_due``); None until the first FORMHP-DSTEP median
ROUND_EWMA: dict = {"ms": None}


def round_ewma_ms() -> float:
    """The decode round the soft time is one of: the EWMA of the FORMHP-DSTEP wall medians, else the registered fallback's round (TARGET_FALLBACK / FACTOR)."""
    v = ROUND_EWMA.get("ms")
    return float(v) if v else float(TARGET_FALLBACK) / FACTOR


def round_ms(med_ms: float) -> None:
    """Feed of the FORMHP-DSTEP line's own wall median (one call per emitted line)."""
    try:
        if med_ms and float(med_ms) > 0:
            old = ROUND_EWMA.get("ms")
            ROUND_EWMA["ms"] = float(med_ms) if old is None else 0.7 * float(old) + 0.3 * float(med_ms)
    except Exception:  # noqa: BLE001
        pass
    try:
        fe = _fe()
        if fe is not None and med_ms and float(med_ms) > 0:
            fe.observe(NAME, float(med_ms), key="round_ms")
    except Exception:  # noqa: BLE001
        pass


#: formhp-zulassung-1109 F3: the moment a seat was free while a head waited (perf_counter), None = no such moment since the last reset. Set ONLY by events
#: (``note_seat_free``): never by a poll, never per round.
_SEATFREE: dict = {"t": None}


def note_seat_free(now: Optional[float] = None) -> None:
    """EVENT (scheduler thread): a seat of the composition is free and someone waits -- a seat event of a RUN (RUN start / leave / arrival with a queue), a RUN end that took
    dead rows out of the batch, the seat read behind a pass. Stamps the FIRST moment only (a later event keeps it: the head waits from the first free seat on). O(1)."""
    try:
        if _SEATFREE["t"] is None:
            _SEATFREE["t"] = time.perf_counter() if now is None else float(now)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def note_seat_full() -> None:
    """formhp-zulassung-1109 N1, EVENT (scheduler thread): a seat read found every seat taken -- the stamp of an EARLIER free seat is void (it would charge the whole capacity wait to the
    next head). The next freed seat stamps afresh. O(1)."""
    _SEATFREE["t"] = None


def _seat_free_ms(arr: float, ent: float) -> Optional[float]:
    """The wait from the free seat on: entry - max(arrival, stamp); None = no stamp (no event saw a free seat with a queue during this wait: 0 by the instrument's definition,
    counted apart as seat_free_nostamp)."""
    t = _SEATFREE.get("t")
    if t is None:
        return None
    return max(0.0, (ent - max(arr, float(t))) * 1000.0)


def _stamp_admitted(batch: Any) -> None:
    """Right behind the pass's admission (``round_side``): a request that entered its first batch in this pass takes its seat_free_ms NOW -- the stats line comes after the
    chunk's forward, when the post-pass read has reset the stamp. Once per request (``_pc_sf``)."""
    for r in getattr(batch, "reqs", None) or ():
        if getattr(r, "_pc_sf", None) is not None:
            continue
        arr, ent = _arrival(r), _entry(r)
        if arr <= 0.0 or ent <= 0.0:
            continue
        sf = _seat_free_ms(arr, ent)
        try:
            setattr(r, "_pc_sf", -1.0 if sf is None else sf)     # -1 = no stamp
        except Exception:  # noqa: BLE001 -- a frozen Req: note_batch reads the stamp itself
            pass


def note_batch(batch: Any) -> None:
    """Queue wait per request entering its FIRST prefill batch: arrival stamp -> FIRST forward-entry stamp (B1; the stats line itself
    would add the chunk's compute time). Fed once per request; arrival->now only as fallback, counted in no_stamp_fallback.
    formhp-zulassung-1109 F3: plus ``seat_free_ms`` (the wait from the first free seat with a queue on; see the module docstring) and the two sums for ``seat_full_share``."""
    try:
        reqs = getattr(batch, "reqs", None) or ()
        now = time.perf_counter()
        fe = None
        for r in reqs:
            arr = _arrival(r)
            if arr <= 0.0 or getattr(r, "_phase_choice_fed", False):
                continue
            try:
                setattr(r, "_phase_choice_fed", True)
            except Exception:  # noqa: BLE001 -- a frozen Req still gets its value fed once per window (the window is short)
                pass
            ent = _entry(r)
            wait_ms = (ent if ent > 0.0 else now) - arr
            sf = getattr(r, "_pc_sf", None)
            sf = (None if sf < 0.0 else sf) if isinstance(sf, (int, float)) and not isinstance(sf, bool) else _seat_free_ms(arr, ent if ent > 0.0 else now)
            if fe is None:
                fe = _fe()
                if fe is None:
                    return
            wait_ms_f = max(0.0, wait_ms * 1000.0)
            fe.observe(NAME, wait_ms_f)
            fe.count(NAME, "waited")
            fe.count(NAME, "queue_wait_ms_sum", wait_ms_f)
            sfv = 0.0 if sf is None else min(wait_ms_f, sf)    # the seat-free part is a part of the wait
            fe.observe(NAME, sfv, key="seat_free_ms")
            fe.count(NAME, "seat_free_ms_sum", sfv)
            if sf is None:
                fe.count(NAME, "seat_free_nostamp")
            if ent <= 0.0:
                fe.count(NAME, "no_stamp_fallback")
    except Exception:  # noqa: BLE001 -- an instrument never breaks the stats line
        pass


#: time of the last counted stall pass (seconds of a free-seat wait are the gaps between counted passes)
_SIDE: dict = {"t": None}


def _held_by_decode(batch: Any) -> bool:
    """The phase-choice question itself (review delta): the head was held back by a DECODE round (or by no batch at all) when this pass is
    decode or empty; a pass running a prefill chunk (extend/mixed) chose prefill visibly -- one round more is the design, not a stall."""
    try:
        if batch is None:
            return True
        fm = getattr(batch, "forward_mode", None)
        if fm is None:
            return True
        for name in ("is_extend", "is_mixed"):
            fn = getattr(fm, name, None)
            if callable(fn) and fn():
                return False
        return True
    except Exception:  # noqa: BLE001
        return True


def _gate_name(sched: Any) -> str:
    """formhp-zulassung-1109 F3: the prefix of the last admission pass's decline note (``gate=batch_full_or_empty_queue(...)`` -> ``batch_full_or_empty_queue``), '-' = none."""
    try:
        note = str(getattr(sched, "_admission_decline_note", None) or "-")
        if note.startswith("gate="):
            note = note[5:]
        for ch in ("(", " ", ","):
            k = note.find(ch)
            if k >= 0:
                note = note[:k]
        return note[:40] or "-"
    except Exception:  # noqa: BLE001
        return "-"


def _after_end(sched: Any) -> str:
    """formhp-zulassung-1109 F3: the last RUN's end reason, named like the DECODEOWN ``ends_total`` keys (``finish`` / ``length`` / ``grant`` / ``new_request`` ...), '-' = no RUN."""
    try:
        st = sched.__dict__.get("_cxxrun") if hasattr(sched, "__dict__") else None
        end = getattr(st, "last_end", None)
        if end is None:
            return "-"
        why = str(getattr(end, "why", "-"))
        ev = getattr(end, "events", None) or ()
        if why == "boundary" and ev:
            return "+".join(sorted(str(e) for e in ev))
        return (why if str(getattr(end, "status", "")) == "declined" else str(getattr(end, "status", "-")))[:32]
    except Exception:  # noqa: BLE001
        return "-"


def round_side(sched: Any, batch: Any = None) -> None:
    """One round's stall count AFTER this pass's admission (scheduler calls it right behind get_next_batch_to_run), and only when the pass ran a
    DECODE round or nothing (B2-rest): the waiting head has no forward-entry stamp yet (nothing was admitted for it this pass), is older than the
    judgement line, and seats are allocatable.
    formhp-zulassung-1109 F3: this call is also where the seat-free stamp lives for the passes outside a RUN: the requests this pass admitted take their ``seat_free_ms`` first
    (``_stamp_admitted``), then the seat read (only for a head past the line, as before) sets the stamp if no event set it (a seat is allocatable and a head waits) or resets it
    (no seat), and an empty queue resets it. The stall count names the gate that held the head (``by_gate``) and the last RUN's end (``after_end``)."""
    try:
        by_decode = _held_by_decode(batch)
        fe = _fe()
        if fe is None:
            return
        if not by_decode:
            _stamp_admitted(batch)      # a prefill (extend / mixed) pass: its newly admitted requests (O(requests of the batch), once each)
        q = getattr(sched, "waiting_queue", None) or ()
        if not q:
            _SIDE["t"] = None
            _SEATFREE["t"] = None
            return
        head = q[0]
        arr = _arrival(head)
        if arr <= 0.0 or _entry(head) > 0.0:
            _SIDE["t"] = None
            return
        f = fe._FEATURES.get(NAME)
        now = time.perf_counter()
        age_ms = (now - arr) * 1000.0
        if age_ms <= _bound(f):
            return    # decision-free: the seat read below (``get_num_allocatable_reqs`` books seats at its admission cap) runs only for a head past the line, as shipped since 1102
        running = getattr(getattr(sched, "running_batch", None), "reqs", None) or ()
        try:
            seats = int(sched.get_num_allocatable_reqs(len(running)))
        except Exception:  # noqa: BLE001
            return
        if seats <= 0:
            _SIDE["t"] = None
            _SEATFREE["t"] = None      # no seat: the next free one is a new moment (two heads, one seat: the second measures from the next free seat)
            return
        if _SEATFREE["t"] is None:
            _SEATFREE["t"] = now       # the first moment a read saw a free seat with a waiting head (the events -- RUN seat event, RUN end -- stamp earlier where they ran)
        # review queue-wartezeit-1106 (b): a pass that runs a PREFILL chunk of ANOTHER request holds the head back as well (the 147 s chunk series of one
        # request beside a free seat) -- counted apart (free_seat_waits_prefill), and the stall time in SECONDS (free_seat_wait_s: the time since the
        # previous counted pass, at most 30 s) instead of passes only
        fe.count(NAME, "free_seat_waits" if by_decode else "free_seat_waits_prefill")
        fe.count(NAME, "stall_gate:" + _gate_name(sched))
        fe.count(NAME, "stall_end:" + _after_end(sched))
        t0 = _SIDE.get("t")
        if t0 is not None:
            fe.count(NAME, "free_seat_wait_s", min(30.0, max(0.0, now - float(t0))))
        _SIDE["t"] = now
    except Exception:  # noqa: BLE001
        pass
