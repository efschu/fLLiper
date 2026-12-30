# SPDX-License-Identifier: Apache-2.0
"""FORMHP-ANLAUF (§95, plan-1106 item 3: the card time of the first minutes after a boot, 84-104 ms a round against 55-65 steady): the time from the first decode
round line after READY until the card time of a batch width STAYS at its steady level -- measured in the boot, per minute and per batch width, with the lent-room
share of every minute beside it (which cause stands in the minute: a lent room, or not).

Feed: every FORMHP-HOSTIDLE line (one per 64 rounds of a batch width; ``card_ms`` = the card's own %globaltimer span median, the number the gate reads) calls
:func:`note_card` -- one append, no wait, nothing in the round itself (design rules §3c). The minute line is written when a minute is complete (a line
event), never from a round.

Steady level (per bs): the median of the per-minute medians of the minutes >= STEADY_FROM_MIN once STEADY_MIN_BUCKETS of them exist; before that the LOWEST
per-minute median seen so far (>= MIN_N_BUCKET lines in it), marked ``provisional``. ``anlauf_s`` = the start of the first minute from which every later
minute's median is <= SLACK x steady (0 = no start-up excess); ``not_reached`` while the last complete minute is still above the line.

FEATURE-EFFECT ``anlauf`` (metric ``anlauf_s``, bs 6 -- the production width): target TARGET_S, physics 0 s. ``FLLIPER_FORMHP_ANLAUF`` (default ON).

Fremdprojekte: gesucht warm-up / time-to-steady-state detectors for serving (vLLM/SGLang benchmark scripts, MBPP-style "ramp-up" cuts, Prometheus recording rules);
gefunden: benchmark harnesses cut a fixed warm-up and report steady state only (Apache-2.0); übernommen: nein -- none measures the ramp itself inside the
running server, and the cut is the very quantity wanted here.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-ANLAUF"
NAME = "anlauf"
BUCKET_S = 60.0
STEADY_FROM_MIN = 8
STEADY_MIN_BUCKETS = 3
MIN_N_BUCKET = 2
SLACK = 1.15
TARGET_S = 180.0
PRODUCTION_BS = 6


#: the batch width (rows per request x requests = the C++ RUN's bs) of the latest decode round -- written by ``HostIdle.round`` / ``exact`` (one store a round, the
#: round already books there), read by ``formhp_chunk_fit.note_round_cold`` to price the decode's cold lookups PER BATCH WIDTH (§95)
CUR_BS: Dict[str, int] = {"bs": 0}


def enabled() -> bool:
    return str(os.environ.get("FLLIPER_FORMHP_ANLAUF", "1")).strip().lower() not in ("0", "false", "off", "no")


def _med(v: List[float]) -> float:
    s = sorted(v)
    return s[len(s) // 2] if s else 0.0


class Anlauf:
    def __init__(self) -> None:
        self.t0: Optional[float] = None
        #: bs -> minute -> [card_ms ...] and [lent flags]
        self.cards: Dict[int, Dict[int, List[float]]] = {}
        self.lent: Dict[int, Dict[int, List[int]]] = {}
        self._lock = threading.Lock()
        self._said_minute = -1
        self.lines = 0

    # -- feed -------------------------------------------------------------------------------------------------------
    def note(self, bs: int, card_ms: float, lent: bool, now: Optional[float] = None) -> Optional[str]:
        """One HOSTIDLE line's card median. Returns the minute line when this note completed a minute (the caller logs nothing: it is logged here)."""
        t = time.monotonic() if now is None else float(now)
        with self._lock:
            if self.t0 is None:
                self.t0 = t
            m = int((t - self.t0) // BUCKET_S)
            self.cards.setdefault(int(bs), {}).setdefault(m, []).append(float(card_ms))
            self.lent.setdefault(int(bs), {}).setdefault(m, []).append(1 if lent else 0)
            if m <= self._said_minute:
                return None
            done = self._said_minute
            self._said_minute = m
        if done < 0:
            return None                      # the first minute is still open
        return self._line(m - 1)

    # -- evaluation -------------------------------------------------------------------------------------------------
    def series(self, bs: int, upto: Optional[int] = None) -> List[Tuple[int, float, int, float]]:
        """``[(minute, median card ms, n lines, lent share)]`` of the COMPLETE minutes (<= ``upto``)."""
        with self._lock:
            c = {k: list(v) for k, v in self.cards.get(int(bs), {}).items()}
            l = {k: list(v) for k, v in self.lent.get(int(bs), {}).items()}
        out = []
        for m in sorted(c):
            if upto is not None and m > upto:
                break
            out.append((m, _med(c[m]), len(c[m]), (sum(l.get(m, [])) / len(l[m])) if l.get(m) else 0.0))
        return out

    def evaluate(self, bs: int, upto: Optional[int] = None) -> Dict[str, Any]:
        ser = [r for r in self.series(bs, upto)]
        res: Dict[str, Any] = {"bs": int(bs), "minutes": len(ser), "steady": None, "provisional": True, "anlauf_s": None, "state": "no_data"}
        if not ser:
            return res
        late = [r[1] for r in ser if r[0] >= STEADY_FROM_MIN and r[2] >= MIN_N_BUCKET]
        if len(late) >= STEADY_MIN_BUCKETS:
            steady, prov = _med(late), False
        else:
            cand = [r[1] for r in ser if r[2] >= MIN_N_BUCKET] or [r[1] for r in ser]
            steady, prov = min(cand), True
        line = SLACK * steady
        k = len(ser)
        for i in range(len(ser) - 1, -1, -1):
            if ser[i][1] <= line:
                k = i
            else:
                break
        # k = index of the first minute of the settled tail; the tail must be at least the last minute to count as reached
        reached = ser[-1][1] <= line
        res.update(steady=steady, provisional=prov, state="reached" if reached else "not_reached",
                   anlauf_s=(ser[k][0] * BUCKET_S if reached and k < len(ser) else None))
        if reached and ser[0][1] <= line:
            res["anlauf_s"] = 0.0
        return res

    def _line(self, minute: int) -> str:
        parts = []
        for bs in sorted(self.cards):
            ev = self.evaluate(bs, minute)
            ser = self.series(bs, minute)
            curve = ",".join(f"{m}:{med:.0f}({n}|{ls * 100:.0f}%)" for m, med, n, ls in ser[-12:])
            parts.append(f"bs={bs} steady_ms={'-' if ev['steady'] is None else format(ev['steady'], '.1f')}{'(provisional)' if ev['provisional'] else ''} "
                         f"anlauf_s={'-' if ev['anlauf_s'] is None else format(ev['anlauf_s'], '.0f')} state={ev['state']} minutes[min:card_ms(lines|lent share)]={curve}")
        line = (f"{MARK} t=+{minute + 1}min since the first decode round line after READY; " + " || ".join(parts)
                + f" (§95: the card time of a batch width against its own steady level, per minute; anlauf_s = start of the first minute from which every later minute is "
                  f"<= {SLACK:g} x steady; target <= {TARGET_S:.0f} s; lent share = HOSTIDLE lines of the minute written while a chunk room was lent; FLLIPER_FORMHP_ANLAUF=0 = off)")
        self.lines += 1
        logger.info("%s", line)
        try:
            ev = self.evaluate(PRODUCTION_BS, minute)
            if ev["anlauf_s"] is not None:
                _fe_observe(float(ev["anlauf_s"]), ev)
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        return line


def _fe_observe(anlauf_s: float, ev: Dict[str, Any]) -> None:
    try:
        from flliper.srt import feature_effect as fe

        if NAME not in fe._FEATURES:
            fe.register(NAME, "anlauf_s", TARGET_S, 0.0, cost="none: one append per HOSTIDLE line, the minute line is a line event", lower_is_better=True,
                        physics_src="steady-state card time reached from the first decode round (0 s)")
        fe.observe(NAME, float(anlauf_s))
        if ev.get("steady") is not None:
            fe.observe(NAME, float(ev["steady"]), key="steady_ms")
    except Exception:  # noqa: BLE001 -- an instrument
        pass


_A = Anlauf()


def instance() -> Anlauf:
    return _A


def reset_for_tests() -> None:
    global _A
    _A = Anlauf()
    FREE_CARD.clear()


def _lent_now() -> bool:
    try:
        from flliper.srt import formhp_kv_elastic as KE

        ex = KE.installed()
        return ex is not None and bool(KE.room_in_use(ex))
    except Exception:  # noqa: BLE001 -- no executor: nothing lent
        return False


#: formhp-handback-nowait-1107: the card's round period per bs in HOSTIDLE windows with the room NOT lent and no return open -- ``bs -> [EWMA ms, windows]``.
#: The hand-back gate prices the cold rounds of a decode that starts before the return has landed against this free round (``free_card_ms``).
FREE_CARD: Dict[int, List[float]] = {}
FREE_CARD_EWMA = 0.3


def _return_open_now() -> bool:
    try:
        from flliper.srt import formhp_kv_elastic as KE

        ex = KE.installed()
        return ex is not None and bool(ex.return_open())
    except Exception:  # noqa: BLE001 -- no executor: no return
        return False


def free_card_ms(bs: int) -> Optional[float]:
    """The measured card round period (ms) at width ``bs`` with the room not lent and no return open; None before the first such window."""
    c = FREE_CARD.get(int(bs))
    return float(c[0]) if c and c[1] > 0 else None


def note_card(bs: int, card_ms: float) -> None:
    """Called per FORMHP-HOSTIDLE line (64 rounds); never raises."""
    if not enabled():
        return
    try:
        lent = _lent_now()
        _A.note(int(bs), float(card_ms), lent)
        if not lent and float(card_ms) > 0.0 and not _return_open_now():  # formhp-handback-nowait-1107: the free round of the hand-back gate's price
            c = FREE_CARD.setdefault(int(bs), [0.0, 0])
            c[0] = float(card_ms) if c[1] == 0 else (1.0 - FREE_CARD_EWMA) * c[0] + FREE_CARD_EWMA * float(card_ms)
            c[1] += 1
    except Exception:  # noqa: BLE001 -- an instrument
        pass
