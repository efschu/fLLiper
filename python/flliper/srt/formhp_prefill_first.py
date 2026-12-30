# SPDX-License-Identifier: Apache-2.0
"""formhp-prefill-first-1104 (forward-paketplan-v8 §4 P-0): prefill-first as the CODE default -- SGLang's order -- and the instrument
line "longest decode pause per prefill episode".

THE RULE (04.11.), as in SGLang:
  the prefill goes first. A new request has a prefill batch or chunk computed
  (chunked_prefill_size), and the running decodes stand still that long.
The way decode and prefill took turns before it was slower:

230bq LONGREST END -- a 65 s episode with 35 s of forward; 140 decode rounds between the chunks cost
~30 s (the room had lent 10.7 GiB of experts, every round ran 4.2x colder). The Basalt decode share / deadline (formhp_pdconc,
29.10.) is superseded and is NOT to be reintroduced.

SWITCH. ``FLLIPER_FORMHP_PREFILL_FIRST`` (default ON). On, the whole pdconc decode-beside-prefill line is off exactly as under
``FLLIPER_FORMHP_PDCONC=0`` (boots 230br / 230bs ran that env): the scheduler gate ``formhp_pdconc.decode_turn`` (decode share,
decode deadline / K4 chunk rows), the 1216-row lend cap, the least-routed room victims, the green partitions, the side thread
(stage 1b), lane D and thread B's VRAM booking. One predicate, :func:`pdconc_env_on`, is what every reader of the master switch asks
(formhp_pdconc.on / side_booking_mib, formhp_pdconc_tsafe.enabled, formhp_lane.enabled / ready, formhp_plan.pdconc_lane_bytes). It
reads the RAW environment only: lane geometry and the boot plan are solved on every rank and must agree across processes. NOT part
of it: the decode graphs' greatest-priority capture stream (formhp_pdconc.prio_on, ``FLLIPER_FORMHP_PDCONC_PRIO``,
formhp-prio-entkoppeln-1104). ``FLLIPER_FORMHP_PREFILL_FIRST=0`` gives the Basalt line back as the A/B reference
(``FLLIPER_FORMHP_PDCONC=0`` still switches it off as well); the boot scripts' ``FLLIPER_FORMHP_PDCONC=0`` stays harmless.
No cap on the decode pause is introduced (the maximum pause is REPORTED, never bounded).

INSTRUMENT (plan v8 §4 P-0 "max. Decode-Pause je Episode"), one line per prefill episode that kept decoding seats waiting::

  FORMHP-PREFILL-FIRST-PAUSE episode=N mode=prefill_first|pdconc passes=K rows=R seats=S pauses=G max_pause_ms=M
      first_pf_to_decode_ms=F dec_inside=D boot_max_pause_ms=B (legend)

* an EPISODE opens at the first extend (prefill) pass and closes at the first decode round planned with no chunked request open
  (``sched.chunked_req is None``) -- or, without a decode round, at an idle pass with no seats left and no chunk open;
* a PAUSE is the distance between two decode rounds with at least one extend pass between them, counted only when decoding seats
  were waiting at that extend (``running_batch`` not empty): what a seat feels between two of its rounds. Planning stamp to planning
  stamp, so a pause CONTAINS the run of the last decode round before the prefill (+1 round, ~25-60 ms; review prio-p0-1104 c). Under prefill-first one
  episode has one pause; under the Basalt line one per decode turn (``max_pause_ms`` = the longest of them);
* ``first_pf_to_decode_ms`` = first extend of the episode -> the closing decode round; ``dec_inside`` = decode rounds planned while a
  chunked request was open (under prefill-first the acceptance is 0: no decode round between two chunks of a read);
* ``boot_max_pause_ms`` = the largest pause of this process so far.
Stamps are host ``time.perf_counter()`` reads on the scheduler thread at the planning end of each iteration (one read per pass, no
CUDA sync, no device read, no lock). Off: ``FLLIPER_FORMHP_PREFILL_FIRST_PAUSE_LINE=0``. Never raises.

Fremdprojekte: SGLang ``Scheduler.get_next_batch_to_run`` (Apache-2.0) -- prefill-first with chunked_prefill_size, the ORDER adopted
(no code: the fork's scheduler already is SGLang's; this module only switches the Basalt gate off by default). vLLM V1 scheduler
(Apache-2.0) runs decode-first with a token budget -- the opposite order, not adopted. Basalt (MIT) generate.cpp
decode share -- superseded.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from typing import Any, Dict, Mapping, Optional

logger = logging.getLogger("flliper.srt.managers.scheduler")

ENV = "FLLIPER_FORMHP_PREFILL_FIRST"
PDCONC_ENV = "FLLIPER_FORMHP_PDCONC"
LINE_ENV = "FLLIPER_FORMHP_PREFILL_FIRST_PAUSE_LINE"
MARK = "FORMHP-PREFILL-FIRST-PAUSE"
_OFF = ("0", "false", "no", "off", "n")


def _raw_on(name: str, env: Optional[Mapping[str, str]] = None) -> bool:
    v = (os.environ if env is None else env).get(name)
    return True if v is None or not str(v).strip() else str(v).strip().lower() not in _OFF


def prefill_first_on(env: Optional[Mapping[str, str]] = None) -> bool:
    """``FLLIPER_FORMHP_PREFILL_FIRST`` (default ON)."""
    return _raw_on(ENV, env)


def pdconc_env_on(env: Optional[Mapping[str, str]] = None) -> bool:
    """The pdconc master switch as every rank reads it (raw env, no runtime state): ``FLLIPER_FORMHP_PDCONC`` (default on) AND
    NOT prefill-first. False under the code default."""
    return _raw_on(PDCONC_ENV, env) and not prefill_first_on(env)


def pdconc_off_why(env: Optional[Mapping[str, str]] = None) -> str:
    """The name of the switch that keeps the pdconc line off ('' when it is on)."""
    if not _raw_on(PDCONC_ENV, env):
        return f"{PDCONC_ENV}=0"
    if prefill_first_on(env):
        return f"{ENV}=1 (prefill-first)"
    return ""


# ---------------------------------------------------------------------------------------------------------------------------
# instrument: the longest decode pause per prefill episode
# ---------------------------------------------------------------------------------------------------------------------------
def _fresh() -> Dict[str, Any]:
    return {"last_dec": None, "gap_t0": None, "open": False, "t_pf0": None, "passes": 0, "rows": 0, "seats": 0, "pauses": 0,
            "max_pause": 0.0, "dec_inside": 0, "n": 0, "boot_max": 0.0, "abandoned": 0, "said_on": False, "said_err": False,
            "line": None}


_E: Dict[str, Any] = _fresh()


def reset_for_tests() -> None:
    _E.clear()
    _E.update(_fresh())


def line_on() -> bool:
    return _raw_on(LINE_ENV)


def _kind(batch: Any) -> str:
    fm = getattr(batch, "forward_mode", None) if batch is not None else None
    if fm is None:
        return "idle"
    if fm.is_extend():
        return "extend"
    if fm.is_decode():
        return "decode"
    return "other"


def _seats(sched: Any) -> int:
    rb = getattr(sched, "running_batch", None)
    if rb is None:
        return 0
    try:
        if rb.is_empty():
            return 0
    except Exception:  # noqa: BLE001 -- a stand-in without is_empty: count the reqs
        pass
    return len(getattr(rb, "reqs", None) or ())


def _chunk_open(sched: Any) -> bool:
    return getattr(sched, "chunked_req", None) is not None


def on_line() -> str:
    """The ON line (named once at the first planned pass): the code default and what it switches."""
    try:
        from flliper.srt import formhp_pdconc as _pdc

        prio = "on" if _pdc.prio_on() else "off"
    except Exception:  # noqa: BLE001
        prio = "?"
    pf = prefill_first_on()
    return (f"FORMHP-PREFILL-FIRST on={int(pf)} pdconc_line={'on' if pdconc_env_on() else 'off'}"
            f"{'' if pdconc_env_on() else ' why=' + pdconc_off_why().split(' ')[0]} decode_prio={prio} pause_line={int(line_on())} "
            "(prefill-first like SGLang -- a new request's chunks run back to back, decoding seats wait; "
            "no decode-share / deadline turn between chunks; the pause is reported in FORMHP-PREFILL-FIRST-PAUSE, never capped; "
            f"{ENV}=0 = the Basalt line as A/B reference)")


def _close(now: float) -> Optional[str]:
    e = _E
    line = None
    if e["pauses"] > 0:
        e["n"] += 1
        mode = "pdconc" if pdconc_env_on() else "prefill_first"
        line = (f"{MARK} episode={e['n']} mode={mode} passes={e['passes']} rows={e['rows']} seats={e['seats']} pauses={e['pauses']} "
                f"max_pause_ms={e['max_pause']:.1f} first_pf_to_decode_ms={(now - e['t_pf0']) * 1e3:.1f} dec_inside={e['dec_inside']} "
                f"boot_max_pause_ms={e['boot_max']:.1f} "
                "(episode = first extend pass -> first decode round with no chunk open; pause = decode round -> next decode round "
                "with >= 1 extend pass between them while seats waited, host stamps at planning end, so it includes the run of the "
                "last decode round before the prefill (+1 round, ~25-60 ms); dec_inside = decode rounds "
                "while a chunked request was open, prefill-first: 0; reported, never capped)")
        logger.info(line)
    e.update(open=False, t_pf0=None, passes=0, rows=0, seats=0, pauses=0, max_pause=0.0, dec_inside=0)
    return line


def note_iteration(sched: Any, batch: Any, now: Optional[float] = None) -> Optional[str]:
    """One scheduler iteration planned ``batch`` (None = idle). Called once per pass on the Form B host after planning. Returns the
    episode line when one closes here (tests), else None. One perf_counter read; never raises."""
    e = _E
    try:
        if not e["said_on"]:
            e["said_on"] = True
            logger.info(on_line())
        # formhp-pfcppenv-1105: the line switch once per process (was a raw env read on EVERY iteration, decode rounds included);
        # reset_for_tests forgets it
        ln = e["line"]
        if ln is None:
            ln = e["line"] = line_on()
        if not ln:
            return None
        t = time.perf_counter() if now is None else float(now)
        k = _kind(batch)
        if k == "extend":
            if not e["open"]:
                e.update(open=True, t_pf0=t, passes=0, rows=0, seats=0, pauses=0, max_pause=0.0, dec_inside=0)
            e["passes"] += 1
            e["rows"] += int(getattr(batch, "extend_num_tokens", 0) or 0)
            if e["gap_t0"] is None:
                s = _seats(sched)
                if s > 0 and e["last_dec"] is not None:
                    e["gap_t0"] = e["last_dec"]
                    e["seats"] = max(e["seats"], s)
            return None
        if k == "decode":
            if e["gap_t0"] is not None:
                p = (t - e["gap_t0"]) * 1e3
                e["pauses"] += 1
                e["max_pause"] = max(e["max_pause"], p)
                e["boot_max"] = max(e["boot_max"], p)
                e["gap_t0"] = None
            e["last_dec"] = t
            if e["open"]:
                if _chunk_open(sched):
                    e["dec_inside"] += 1
                    return None
                return _close(t)
            return None
        # idle / other pass: a gap whose seats are all gone measures nothing any more
        if _seats(sched) == 0:
            if e["gap_t0"] is not None:
                e["gap_t0"] = None
                e["abandoned"] += 1
            e["last_dec"] = None
            if e["open"] and not _chunk_open(sched):
                return _close(t)
        return None
    except Exception as exc:  # noqa: BLE001 -- an instrument never breaks the loop
        if not e["said_err"]:
            e["said_err"] = True
            logger.warning("%s failed (%s: %s); the instrument keeps quiet after this", MARK, type(exc).__name__, exc)
        return None


# ---- FORMHP-FIRST-TOKEN-NOW -------------------------------------------------------------------------------------------
#: (plan 4 (b)): a short request beside a long prompt gets its first token after at most one pass of waiting. Device
#: 787479362f: each of three was in D's NEXT pass (FORMHP-SHORTFIRST, no pass started without it), and still its first token came
#: after 1.49 / 1.69 / 1.79 s = three passes of 0.57 s: the overlap loop processes a batch's result behind the NEXT batch's launch, and a prefill
#: launch holds the host for the whole pass (extend_ms 533-623 ms: the expert doors are collected on the way) -- the finished token lay one pass
#: long. Processing a prefill's result costs 0.6 ms (median of 29 consecutive passes, max 1.8). So: a pass that finished some request's
#: prompt is processed BEFORE the next prefill is launched -- upstream's own switch does it for every pair of prefills
#: (FLLIPER_DISABLE_CONSECUTIVE_PREFILL_OVERLAP, SGLang, Apache-2.0: "to improve the TTFT of the first batch"), here only where a first token
#: waits; a long prompt's middle chunks stay overlapped. FLLIPER_FORMHP_FIRST_TOKEN_NOW=0: as before.
FTN_ENV = "FLLIPER_FORMHP_FIRST_TOKEN_NOW"
FTN_MARK = "FORMHP-FIRST-TOKEN-NOW"
_FTN = {"n": 0}


#: FORMHP-FIRST-TOKEN-AT-ONCE. The loop takes a pass's result behind the next iteration's planning and launch. For a prompt that ended in the pass that is its first token, done on the card and waiting for the plan
#: of its own decode: the tick of the exchange, host rows given back, the RUN's start. The Qwen, 24.12.2026, 256 lone questions: 50 to 90 ms (medians by width) from the end of the pass on the card to the token
#: at the client, sampling, the draft's own pass and the output included. So: a pass that ended a prompt hands its first token over in the iteration that launched it. A long prompt's middle chunks and the decode
#: rounds keep their overlap. FLLIPER_FORMHP_FIRST_TOKEN_AT_ONCE=0 (also the switch file): behind the planning, as before.
FTA_ENV = "FLLIPER_FORMHP_FIRST_TOKEN_AT_ONCE"


def _ended(sched: Any, batch: Any) -> list:
    """The requests whose prompt ended in that pass: all of it but the long one that goes on."""
    open_ = [r for r in (getattr(batch, "chunked_req", None), getattr(sched, "chunked_req", None)) if r is not None]
    return [r for r in (getattr(batch, "reqs", None) or ()) if not any(r is o for o in open_)]


def first_token_at_once(sched: Any, batch: Any, batch_result: Any) -> bool:
    """True = the pass just launched ended a prompt: its result is taken now, in front of the next iteration's planning. The Form B solo host only (a world of one: no rank decides differently).

    This thread waits for the card then. Where recorded rounds have read the prompt, the experts the last one's scan has loaded switch meanwhile (``formhp_graph_window.look_reading``): on the rounds' own stream, for the
    table is edited there, behind the round that reads it. (The scheduler's loop stands on another one.)"""
    ended = _ends_a_prompt(sched, batch, batch_result)
    gw = sys.modules.get("flliper.srt.formhp_graph_window")
    if gw is not None and gw.BESIDE["over_at"] is not None:
        rounds = getattr(sched, "forward_stream_ctx", None)
        if ended and rounds is not None:
            with rounds:
                gw.look_reading()
        gw.BESIDE["over_at"] = None                  # (nobody looks: a later prompt's time is another)
    return ended


def _ends_a_prompt(sched: Any, batch: Any, batch_result: Any) -> bool:
    try:
        if getattr(sched, "_formhp_solo", None) is not True or batch is None or batch_result is None or not _raw_on(FTA_ENV):
            return False
        if not batch.forward_mode.is_extend() or getattr(batch_result, "delay_sample_func", None) is not None:
            return False
        return bool(_ended(sched, batch))
    except Exception:  # noqa: BLE001 -- unreadable: the overlap as before
        return False


def first_token_waits(sched: Any, batch: Any, last_batch: Any) -> bool:
    """True = ``last_batch`` (a prefill pass, its result still queued) finished the prompt of at least one request and ``batch`` is the next
    prefill pass: the result goes first. The Form B solo host only (a world of one: no rank decides differently)."""
    try:
        if getattr(sched, "_formhp_solo", None) is not True or not _raw_on(FTN_ENV):
            return False
        if batch is None or last_batch is None or not getattr(sched, "result_queue", None):
            return False
        if not batch.forward_mode.is_extend() or not last_batch.forward_mode.is_extend():
            return False
        done = _ended(sched, last_batch)
        if not done:
            return False
        _FTN["n"] += 1
        if _FTN["n"] <= 8 or _FTN["n"] % 64 == 0:
            logger.info("%s n=%d rids=%s: their prompts ended in the pass before -- its result is processed before the next prefill pass "
                        "(%s rows) is launched", FTN_MARK, _FTN["n"], [str(getattr(r, "rid", "?"))[:12] for r in done[:4]],
                        getattr(batch, "extend_num_tokens", "?"))
        return True
    except Exception:  # noqa: BLE001 -- unreadable: the overlap as before
        return False
