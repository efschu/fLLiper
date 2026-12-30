# SPDX-License-Identifier: Apache-2.0
"""formhp-pfgaps-1029 FORMHP-PFGAP: what the Form B host's scheduler pass spends before a prefill chunk runs. Log only.

Finding (formb183l ``boot_..._f49a81e1a6_1029_065234.D.log``, the latte 32k rep1, unix-ms stamps of PDFLIP-VRAM-PEAK and
LOOP-ITER-SLOW): the 16384-row first chunk's iteration (iter 21990) began at 1793257619198 and spent sched_ms=612.9 before its
run (KV-WAIT 390 ms = the chunk room's KV-elastic grow), the request's previous 408 ms are not named at all; between the chunks
of the SAME request the scheduler pass took sched_ms=202.2 (iter 21991) and ~259 ms (the 1123-row chunk), plus ~180 ms of run
before the first MoE window (FORMHP-PREFILLCLOCK since_prev_ms 378 / 251). Basalt reads every chunk of a prompt in one
``Prefill::run`` (src/prefill/prefill.cpp) -- no scheduler between them, the loan laid out once. None of the NF instruments
splits a prefill pass's scheduler time (DECODE-HOST-SPLIT / FORMHP-HOSTCLOCK are decode clocks), so the ~200 ms per chunk and the
~620 ms before the first one have no owner.

One line per prefill pass of the detached Form B host, at the end of ``get_next_batch_to_run``:

  FORMHP-PFGAP pass=N rows=R reqs=K first=<rid> chunked=0|1 sched_ms=S tick_ms fit_ms room_ms grow_ms refit_ms prep_ms other_ms
  queue_ms=<the pass's request: wait-queue entry -> now> wait_ms=<entry -> its first forward: the real wait> run_ms=<first forward -> now: its own prefill time on a continuation> recv_ms=<tokenizer create -> scheduler recv, same host clock>
  intake_ms=<scheduler recv -> wait-queue entry: the scheduler's own share of taking the request in>

formhp-drainwait-1108: ``drain_host_wait_ms`` (the pass's blocking write-back drains that really waited on the scheduler thread --
a part of prep/other, not a span of its own; target ~0) and ``drain_pinned_n`` (open write-backs the eviction tail left
write-through-locked for the ordinary ack poll instead -- no host wait, no card edge).

``parts=<name>:<ms>[,...]`` (FORMHP-PFGAP parts): the stretches of the pass that took :data:`PART_MS` and more, the longest first -- the marks ``formhp_roundgap`` has in it already: the round tick's hooks
``rt_*`` (inside tick_ms) and the pass's own ``s_*`` (inside other_ms and fit / room / prep, where they overlap). A pass behind a decode RUN has no gap line that names them.

``other_ms`` = sched_ms minus the named spans (the adder, tree-cache inserts, the HiCache L2 claims / ARENA-DROP / WRITE-BACK
DRAIN, PDFLIP bookkeeping). Every span is a host perf_counter difference on the scheduler thread. Never raises; off:
FLLIPER_FORMHP_PFGAP=0.

tuisignal-1109 S3: the line ends (before its prose) with ``rid_rows=<rid8>:<tokens>[,...]`` -- the pass's prefill tokens per request
(``batch.extend_lens``, at most 8 entries, ``rid_rows_rest=<n>:<tokens>`` for the remainder; the sum of all entries == ``rows=``). The server TUI pairs the
line with the next ``FORMHP-PREFILLCLOCK rank=0`` and splits that pass's tok/s over its rids. No new line, one join per prefill pass.

formhp-pfsockel-1108 (other_ms ~25 ms p50 read as "gloo-MIN collectives + empty ack scan", sched_ms by
reqs 1 -> 69 ms, 2 -> 251 ms, 3 -> 513 ms read as "a match per waiting request"): the line also counts, per pass and NOT subtracted from
``other`` (they nest inside the named spans as well):
  waiting=<queue length after the pass> match_n=<radix matches (UnifiedRadixCache.match_prefix) in the pass> match_ms=<their wall>
  collectives_n=<torch.distributed collectives the detached host's guard saw in the pass, '-' without a guard> coll_skipped=<of them
  answered without gloo, FLLIPER_FORMHP_SOLO_COLL_SKIP> hc_ar_n=<HiCache group reduces that really ran (_all_reduce_attn_groups)>
  hc_ms=<check_hicache_events wall in the pass> ack_skip=<empty ack scans skipped in the pass, FLLIPER_FORMHP_ACK_EMPTY_SKIP>
One ``FORMHP-PFGAP ON`` line at the first prefill pass names the fields and the two switches.
"""

from __future__ import annotations

import importlib
import logging
import os
import sys
import time
from typing import Any, Dict, Optional

from flliper.srt import formhp_f2gil as _f2gil  # formhp-f2gil-1109: other_gil_ms / gil_lo_ms / other_l3wb_ms (measurement only)

logger = logging.getLogger(__name__)

MARK = "FORMHP-PFGAP"
SPANS = ("tick", "fit", "room", "grow", "refit", "prep")
#: a part shorter than this (ms) is not named
PART_MS = 0.5
_P: Dict[str, Any] = {"t0": None, "spans": {}, "parts": {}, "n": 0, "said_off": False, "base": None, "said_on": False, "pf2b_armed": False, "f2": None}
#: formhp-pfsockel-1108: monotone radix-match clock of this process [count, ms] (``match_done``); FORMHP-PFGAP prints a pass's delta
_MATCH = [0, 0.0]


def match_done(t0: float) -> None:
    """formhp-pfsockel-1108: one radix match (``UnifiedRadixCache.match_prefix``) began at ``t0`` and returned now. Two adds; never raises."""
    _MATCH[0] += 1
    _MATCH[1] += (time.perf_counter() - t0) * 1e3


def _counters() -> tuple:
    """(match_n, match_ms, coll_calls|None, coll_skipped|None, hc_ar_n|None, hc_ms|None, ack_skip|None) -- monotone, read at begin and emit."""
    coll = sk = ar = hc = None
    d = sys.modules.get("flliper.srt.formhp_detach")
    if d is not None:
        g = d._GUARD.get("g")
        if g is not None:
            coll, sk = g.calls, g.skipped
    h = sys.modules.get("flliper.srt.managers.scheduler_components.host_round_cost")
    if h is not None:
        c = h.COUNTERS
        ar, hc = c.ar_n, c.hc_ms
    u = sys.modules.get("flliper.srt.mem_cache.unified_radix_cache")
    ack = None
    if u is not None:
        a = u._ACK_SKIP
        ack = int(a["write"]) + int(a["load"])
    return (_MATCH[0], _MATCH[1], coll, sk, ar, hc, ack)


def _delta(now: tuple, base: Optional[tuple]) -> str:
    if base is None:
        return "counters=-"

    def d(i, fmt="{:d}"):
        a, b = now[i], base[i]
        if a is None or b is None:
            return "-"
        return fmt.format(type(a)(a - b))

    return (f"match_n={d(0)} match_ms={d(1, '{:.1f}')} collectives_n={d(2)} coll_skipped={d(3)} "
            f"hc_ar_n={int(now[4] - base[4]) if now[4] is not None and base[4] is not None else '-'} "
            f"hc_ms={d(5, '{:.1f}')} ack_skip={d(6)}")


def _companion(name: str) -> Any:
    """formhp-pfcppenv-1105: the per-iteration companion module ``flliper.srt.<name>`` -- a ``sys.modules`` lookup once it is
    imported (a ``from flliper.srt import x`` inside the function ran importlib's ``_handle_fromlist`` in Python on EVERY scheduler
    iteration, decode rounds included); the same module object the import statement gave, also after a test swapped it."""
    m = sys.modules.get("flliper.srt." + name)
    if m is None:
        m = importlib.import_module("flliper.srt." + name)
    return m


def on() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_PFGAP.get())
    except Exception:  # noqa: BLE001 -- env layer not up: the variable itself
        raw = str(os.environ.get("FLLIPER_FORMHP_PFGAP", "") or "").strip().lower()
        return not raw or raw not in ("0", "false", "off", "no")


def begin(sched: Any = None) -> None:
    """The scheduler pass starts (``get_next_batch_to_run``): the spans of the last pass are dropped. Also the FEATURE-EFFECT window clock
    (one clock read; the lines once a window -- formhp-feffect-1102).

    formhp-f2gil-1109 (review P3): ``sched`` lets the GIL / write-behind stamp (an on-CPU syscall + the gil clock) be taken only in an iteration that
    can form an extend -- a waiting request or a chunked one (two attribute reads); a decode / idle iteration pays the check only. No ``sched``
    (tests, old callers) = stamped."""
    _P["t0"] = time.perf_counter()
    _P["f2"] = None
    if sched is not None:
        _companion("formhp_pfgap_where").front(sched)
    try:  # formhp-f2gil-1109 MP-B: the stamp right next to t0 (before ``_counters``): the scheduler thread's on-CPU ns and the gil clock
        if _f2gil.on() and (sched is None or getattr(sched, "waiting_queue", None) or getattr(sched, "chunked_req", None) is not None):
            _P["f2"] = _f2gil.pass_begin()
    except Exception:  # noqa: BLE001 -- an instrument
        _P["f2"] = None
    _P["spans"], _P["parts"] = {}, {}
    try:  # formhp-pfsockel-1108: the monotone counters at the pass start (a few attribute reads)
        _P["base"] = _counters()
    except Exception:  # noqa: BLE001 -- an instrument
        _P["base"] = None
    try:  # formhp-majflt-1102: the previous pass's major faults (cold_stream_major_faults) -- EVERY iteration (decode_faults / passes)
        _companion("formhp_majflt_effect").on_begin()
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    try:  # the only caller of the FEATURE-EFFECT window clock: EVERY iteration, a decode-only window closes here as well
        _companion("feature_effect").tick()
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def add(name: str, ms: float) -> None:
    """``ms`` more for span ``name`` of the pass in flight (no pass in flight: ignored)."""
    if _P["t0"] is None:
        return
    sp = _P["spans"]
    sp[name] = sp.get(name, 0.0) + float(ms)


def span(name: str, t0: float) -> None:
    add(name, (time.perf_counter() - t0) * 1e3)


def part(name: str, ms: float) -> None:
    """A mark inside the pass in flight (:mod:`formhp_roundgap` hands every one of its own on); no pass in flight: ignored."""
    if _P["t0"] is not None:
        p = _P["parts"]
        p[name] = p.get(name, 0.0) + ms


def _parts_text() -> str:
    """The parts worth a name; ``s_tick`` is tick_ms itself."""
    got = sorted(((v, k) for k, v in _P["parts"].items() if v >= PART_MS and k != "s_tick"), reverse=True)
    return "parts=" + (",".join(f"{k}:{v:.1f}" for v, k in got) or "-")


def _switch_text(name: str) -> str:
    try:
        from flliper.srt.environ import envs

        return "1" if bool(getattr(envs, name).get()) else "0"
    except Exception:  # noqa: BLE001
        raw = str(os.environ.get(name, "") or "").strip().lower()
        return "0" if raw in ("0", "false", "off", "no") else "1"


def _req_clock(req: Any, now: float) -> str:
    ts = getattr(req, "time_stats", None)
    if ts is None:
        return "queue_ms=- recv_ms=- intake_ms=-"
    q = float(getattr(ts, "wait_queue_entry_time", 0.0) or 0.0)
    r = float(getattr(ts, "scheduler_recv_time", 0.0) or 0.0)
    c = float(getattr(ts, "created_time", 0.0) or 0.0)
    fe = float(getattr(ts, "forward_entry_time", 0.0) or 0.0)
    qt = f"{(now - q) * 1e3:.1f}" if q > 0 else "-"
    rt = f"{(r - c) * 1e3:.1f}" if r > 0 and c > 0 and r >= c else "-"
    # review queue-wartezeit-1106: queue_ms is entry -> NOW, which for a chunk continuation includes the request's OWN prefill time (a 500k prompt read 100 s)
    # -- not a wait. wait_ms = entry -> the first forward (the real wait; for a first pass it is queue_ms), run_ms = first forward -> now (own prefill time)
    wt = f"{(fe - q) * 1e3:.1f}" if (q > 0 and fe >= q) else (qt if q > 0 else "-")
    ru = f"{(now - fe) * 1e3:.1f}" if (fe > 0 and now >= fe) else "-"
    # nemochonk-1222 (v100): recv_ms ends where the scheduler makes its request object, queue_ms begins where it stands in the queue -- what lies between (the
    # images' pad values, the arrival's look at tree and disk) was in neither: 103-139 ms at 446-549k tokens in c11. A request put back in the queue: "-"
    it = f"{(q - r) * 1e3:.1f}" if (q >= r > 0 and (fe <= 0 or fe >= q)) else "-"
    return f"queue_ms={qt} wait_ms={wt} run_ms={ru} recv_ms={rt} intake_ms={it}"


_RID_ROWS_MAX = 8   # tuisignal-1109 S3: entries in rid_rows=; the rest of the pass goes to rid_rows_rest= so the sum always equals rows=


def rid_rows_text(reqs: Any, extend_lens: Any, rows: int) -> str:
    """tuisignal-1109 S3: ``rid_rows=<rid8>:<tokens>[,...]`` -- the pass's prefill tokens per request (``batch.extend_lens``, row i = ``reqs[i]``), at
    most ``_RID_ROWS_MAX`` entries; requests beyond them are summed in ``rid_rows_rest=<n>:<tokens>``. The TUI pairs the PFGAP line with the next
    ``FORMHP-PREFILLCLOCK rank=0`` and splits that pass over its rids by these token counts. An unknown length reads ``-`` (never a guess)."""
    lens = list(extend_lens) if extend_lens is not None else []
    parts = []
    rest_n, rest_t = 0, 0
    for i, r in enumerate(reqs):
        try:
            t = int(lens[i]) if i < len(lens) else int(r.extend_range.length)
        except (AttributeError, TypeError, ValueError):
            t = -1
        rid = "".join(c if (c.isalnum() or c in "_.-") else "_" for c in str(getattr(r, "rid", "-"))[:8]) or "-"
        if i < _RID_ROWS_MAX:
            parts.append(f"{rid}:{t if t >= 0 else '-'}")
        else:
            rest_n += 1
            rest_t += max(0, t)
    out = "rid_rows=" + (",".join(parts) if parts else "-")
    if rest_n:
        out += f" rid_rows_rest={rest_n}:{rest_t}"
    return out


#: formhp-chainpark-1110: prefill passes that ran with rows > 0 and NO width decision (CHUNK-FIT did not run: no ``fit`` span) on a host that has a ChunkFit
#: -- the pass the planner never priced (7xc3 pass=456: rows=15761 fit_ms=0.0 room_ms=0.0, the OOM). ``n`` passes, ``rows`` their sum, ``lines`` said.
UNPRICED: Dict[str, int] = {"n": 0, "rows": 0, "lines": 0}


def note_unpriced(sched: Any, sp: Dict[str, float], rows: int, reqs: Any = ()) -> Optional[str]:
    """formhp-chainpark-1110: names (and counts) an extend pass of the Form B host that ran without a CHUNK-FIT decision. ``FORMHP-PFGAP UNPRICED rows=... why=...``
    the 1st and every 64th time. An effect line, not a gate: nothing is refused here. A host without a ChunkFit (no Form B width decision exists) is not asked.
    Returns the line (tests) or None."""
    if int(rows) <= 0 or "fit" in sp or getattr(sched, "_formhp_chunk_fit", None) is None:
        return None
    hk = sys.modules.get("flliper.srt.formhp_scheduler_hooks")
    park = bool(hk is not None and hk.HAUS_CHAIN.get("park"))
    why = "chain_park" if park else "fit_not_run"
    UNPRICED["n"] += 1
    UNPRICED["rows"] += int(rows)
    n = UNPRICED["n"]
    if n != 1 and n % 64 != 0:
        return None
    UNPRICED["lines"] += 1
    first = reqs[0] if reqs else None
    line = (f"{MARK} UNPRICED rows={int(rows)} reqs={len(reqs)} first={getattr(first, 'rid', '-')} why={why} park={int(park)} room_ran={int('room' in sp)} "
            f"n={n} rows_sum={UNPRICED['rows']} (no CHUNK-FIT width decision ran for this pass: nothing priced its transient; formhp-chainpark-1110, "
            "an effect line, no gate)")
    logger.warning(line)
    return line


def emit(sched: Any, batch: Any, sched_ms: float) -> Optional[str]:
    """Closes the pass: one line when it is an extend (prefill) pass; returns the line (tests) or None.

    formhp-pfcppenv-1105: a decode / idle iteration only books its kind (majflt) and closes the pass -- the extend check comes before
    the switch (an env read through the registry) and before the span copy, so a decode round reads no environment here (the
    same order as formhp_pfpause.emit); the line, its numbers and the FEATURE-EFFECT feed are those of the extend passes as before."""
    try:  # formhp-majflt-1102 (review 84): every iteration's batch kind (idle / decode / prefill rows) for the overlap-shifted booking
        _companion("formhp_majflt_effect").note_batch(batch)
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    t0 = _P["t0"]
    _P["t0"] = None
    f2base = _P.get("f2")
    _P["f2"] = None
    if t0 is None or batch is None:
        return None
    try:
        fm = getattr(batch, "forward_mode", None)
        if fm is None or not fm.is_extend():
            return None
        if not on():
            return None
        sp = dict(_P["spans"])
        reqs = list(getattr(batch, "reqs", None) or ())
        rows = int(getattr(batch, "extend_num_tokens", 0) or 0)
        cr = getattr(sched, "chunked_req", None)
        first = reqs[0] if reqs else None
        try:   # formhp-chainpark-1110: a pass nobody priced is named (an instrument; never breaks the line below)
            note_unpriced(sched, sp, rows, reqs)
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        now = time.perf_counter()
        cpu_end = time.thread_time_ns() if f2base is not None else 0   # formhp-f2gil-1109: back to back with ``now`` (the pass window's end)
        _P["n"] += 1
        try:   # formhp-pfjoin-1106: the pass formed after a join reserve -- how many requests ran in it
            _companion("formhp_scheduler_hooks").pf_join_pass_done(len(reqs), rows)
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        named = sum(sp.get(k, 0.0) for k in SPANS)
        # the grow runs inside the room call: it is named, not counted twice in ``other``
        named -= min(sp.get("grow", 0.0), sp.get("room", 0.0))
        parts = " ".join(f"{k}_ms={sp.get(k, 0.0):.1f}" for k in SPANS)
        f2 = None
        f2sp = ""
        if f2base is not None:   # formhp-f2gil-1109: the GIL / write-behind fields (switch FLLIPER_FORMHP_F2GIL; off = the line as before)
            try:
                f2 = _f2gil.pass_fields(t0, f2base, now, cpu_end)
                f2sp = _f2gil.pass_text(f2) + " " if f2 is not None else ""
            except Exception:  # noqa: BLE001 -- an instrument
                f2 = None
                f2sp = ""
                _f2gil.observe_err()   # formhp-f2gil-1109 (review H6): counted as f2_err in the FEATURE-EFFECT window, not lost
        try:  # formhp-pfsockel-1108: the pass's counter deltas (match / collectives / HiCache), not subtracted from other
            cnt = _delta(_counters(), _P.get("base"))
        except Exception:  # noqa: BLE001 -- an instrument
            cnt = "counters=-"
        try:
            waiting = len(getattr(sched, "waiting_queue", None) or ())
        except Exception:  # noqa: BLE001
            waiting = -1
        line = (f"{MARK} pass={_P['n']} rows={rows} reqs={len(reqs)} first={getattr(first, 'rid', '-')} "
                f"chunked={int(cr is not None and any(r is cr for r in reqs))} sched_ms={float(sched_ms):.1f} {parts} "
                f"other_ms={max(0.0, float(sched_ms) - named):.1f} {_parts_text()} waiting={waiting} {cnt} {f2sp}"
                f"{_req_clock(first, now) if first is not None else ''} "
                f"drain_host_wait_ms={sp.get('drain_host_wait', 0.0):.1f} drain_pinned_n={int(sp.get('drain_pinned', 0.0))} "
                f"{rid_rows_text(reqs, getattr(batch, 'extend_lens', None), rows)} "
                "(scheduler-thread ms of this prefill pass before its run; grow_ms inside room_ms; other = adder, tree "
                "cache, L2 claims / ARENA-DROP / WRITE-BACK DRAIN, bookkeeping; match/collectives/hc counts nest in the spans; "
                "drain_host_wait_ms = blocking write-back drains that waited, inside prep/other, target ~0; drain_pinned_n = open "
                "write-backs the eviction tail left locked for the ordinary ack poll)")
        if not _P["said_on"]:
            _P["said_on"] = True
            logger.info("%s ON fields=sched,tick,fit,room,grow,refit,prep,other,waiting,match_n,match_ms,collectives_n,coll_skipped,"
                        "hc_ar_n,hc_ms,ack_skip switches: FLLIPER_FORMHP_PFGAP=1 FLLIPER_FORMHP_SOLO_COLL_SKIP=%s "
                        "FLLIPER_FORMHP_ACK_EMPTY_SKIP=%s (formhp-pfsockel-1108; collectives_n '-' = no detach guard in "
                        "this process)", MARK, _switch_text("FLLIPER_FORMHP_SOLO_COLL_SKIP"),
                        _switch_text("FLLIPER_FORMHP_ACK_EMPTY_SKIP"))
        logger.info(line)
        if f2base is None and _f2gil.on():
            _f2gil.observe_ungated()   # an extend pass that was not stamped at begin: counted (FEATURE-EFFECT f2_ungated), never swallowed
        if f2 is not None:
            _f2gil.say_on()
            _f2gil.observe_pass(float(sched_ms), max(0.0, float(sched_ms) - named), sp.get("tick", 0.0), f2)
        try:   # formhp-pyshare-1109: FE card-wait-python books this pass's sched_ms (merge_tor's ``pf``, the same PFGAP line)
            from flliper.srt.speculative import formhp_pyshare as _pys

            _pys.note_card_wait("pf", float(sched_ms))
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        try:   # formhp-feffect-1102: the sched-plan FEATURE-EFFECT line (target <= 10 ms a pass, components <= 1 ms)
            from flliper.srt import feature_effect as _fe

            _fe.observe_plan(sp, float(sched_ms), max(0.0, float(sched_ms) - named))
        except Exception:  # noqa: BLE001
            pass
        if not _P.get("pf2b_armed"):   # formhp-fewirkung-1108b (8, review B-5): ONLY the first extend pass arms the window collector of
            _P["pf2b_armed"] = True  # pf2b-owners-price (event-driven, no timer, no thread); later passes: this one dict read
            try:
                from flliper.srt import formhp_pf2b_effect as _pf2b

                _pf2b._arm()
            except Exception:  # noqa: BLE001
                pass
        try:   # formhp-roomsmall-1104 (R price measurement 1104): the grow share and room share per pass for FEATURE-EFFECT room-small.
               # review RS-5: "priced" is the EFFECTIVE price in force -- the hull below the old price at this pass's width, not merely a hull existing
            from flliper.srt import feature_effect_lines as _fel
            from flliper.srt import formhp_chunk_fit as _cf

            _fel.room_small_pass(rows, float(sched_ms), float(sp.get("room", 0.0)), float(sp.get("grow", 0.0)),
                                 _cf.small_effective(getattr(sched, "_formhp_chunk_fit", None), rows))
        except Exception:  # noqa: BLE001
            pass
        return line
    except Exception as exc:  # noqa: BLE001 -- an instrument never breaks the loop
        if not _P["said_off"]:
            _P["said_off"] = True
            logger.warning("%s emit failed (%s: %s); the instrument keeps quiet after this", MARK, type(exc).__name__, exc)
        return None
