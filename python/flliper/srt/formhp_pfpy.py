# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PFPY: where the HOST THREAD's time goes inside a prefill round's MoE windows, per Python section (formhp-pfcpp-1026).

(26.10.) -- Basalt's prefill is eager C++ (reference
Basalt @31aacda2, src/prefill/prefill.cpp, MIT). Before anything moves to C++ this line names, per prefill round
(= one chunk through the 48 MoE windows), the host-thread ms of every Python section of the window -- on the host AND on each
peer -- so the C++ etappes replace what is measured hot, and the same line shows afterwards what they replaced.

The ms are ``perf_counter`` on the issuing thread: Python + launch cost of a section, plus any host sync inside it (a ``.item()``,
``.cpu()``, a CUDA ``bincount``). They are NOT card time (``FORMHP-PREFILLCLOCK`` has that). Sections are classed:

* ``wait`` -- spinning on the other side (request / partial / credit flags, the inbox copy's event): not orchestration cost;
* ``opaque`` -- the cold stream (host: ``formhp_cold_stream``; peer: ``formhp_peer_cold`` staging) and the CPU part of the split:
  timed from outside only (other strands own those modules);
* everything else is orchestration Python of the window (the C++ target).

``py_ms`` = sum of the orchestration sections, ``wait_ms`` and ``opaque_ms`` the other two classes, ``cover_pct`` = all
sections / the MoE windows' host span (what the sections do not cover is the window's own glue). ``cpp=`` names the sections
that ran in the C++ extension this round (``formhp_pfcpp``), ``-`` = none. One line per prefill round per rank; decode rounds
emit nothing. ``FLLIPER_FORMHP_PFPY=0`` = off.
"""

from __future__ import annotations

import logging
import time
from typing import Callable, Dict, Iterable, List, Optional

logger = logging.getLogger(__name__)

MARK = "FORMHP-PFPY"

#: formhp-v100prefdec-1107: listeners of a finished HOST prefill round -- ``fn(info)`` with ``info`` = {round, tokens, windows, chunks, wall_ms,
#: seat_ms: {seat: {key: ms / count}}} (a copy). An EVENT at the chunk end (the line is emitted there anyway), no timer; no subscriber = no call.
ROUND_LISTENERS: List[Callable[[Dict[str, object]], None]] = []

#: host sections in window order
HOST_SECTIONS = ("wire", "classify", "tiers", "cpusplit", "door", "assign", "putsetup", "put_credit", "put_pack", "put_xfer",
                 "put_flag", "put_other", "host_tier", "cold", "light", "coll_spin", "coll_hdr", "coll_inbox", "coll_add",
                 "coll_flag", "coll_other", "fail", "tail", "flush", "instr")
#: peer sections in serve order
PEER_SECTIONS = ("await_spin", "await_hdr", "unpack", "await_flag", "await_other", "todev", "classify", "tiers", "cold_begin",
                 "resident", "cold_apply", "send_credit", "send_pack", "send_xfer", "send_flag", "send_other", "instr")
WAIT_SECTIONS = frozenset(("put_credit", "coll_spin", "coll_inbox", "await_spin", "send_credit"))
OPAQUE_SECTIONS = frozenset(("cold", "light", "cold_begin", "cold_apply"))


class PfPyClock:
    """Accumulates section ms over one prefill round; ``end`` emits the line. Cheap when inactive (``add`` is one dict add)."""

    def __init__(self, rank: int, role: str, sections: Iterable[str], emit: Optional[Callable[[str], None]] = None,
                 gil: Optional[object] = None):
        self.rank = int(rank)
        #: formhp-pfgil-1028: the round's GIL fields + the round-scoped switch interval (formhp_gilclock.RoundGil), None = off
        self.gil = gil
        self.role = role
        self.sections = tuple(sections)
        self.emit = emit if emit is not None else logger.info
        self.active = False
        self.n = 0
        self.last_line = ""
        self.cpp: List[str] = []
        self._reset()

    def _reset(self) -> None:
        self.ms: Dict[str, float] = {s: 0.0 for s in self.sections}
        self.windows = 0
        self.span_ms = 0.0
        self.tokens = 0
        self.round_no = -1
        self.chunks = 0
        self._w0 = 0.0
        self.t0 = 0.0
        #: formhp-pfbal-1026: per seat (0, 1) host-thread ms until its partial's flag (spin) and of its BAR1 read (pull), and the
        #: ms both seats' reads were in flight together (seat -1: overlap) -- the arrival-order collect
        self.seat_ms: Dict[int, Dict[str, float]] = {}
        #: formhp-pfcollect-1107: chunk windows of this round collected in "arrival" (ready) order / in "serial" seat order (host only)
        self.collect_n: Dict[str, int] = {}
        #: formhp-pfcollect-1107: per collected chunk window (host): the window's start on the perf_counter clock (ms), per seat the ms from that
        #: start until the host SAW the seat's flag (+ whether the host was BLOCKED waiting for it = the arrival is exact, else it was already in
        #: when the host looked = an upper bound), and the seat seen last (the critical seat). Lists of floats, copied into the round's info.
        self.arr_t0: List[float] = []
        self.arr_seat: Dict[int, List[List[float]]] = {}
        self.arr_last: List[int] = []
        #: formhp-classcost-lookup-1107: how the collect served the seats this round -- ``"serial"`` (seats 0, 1, 2, 3 in order: a seat's spin is only the wait
        #: BEYOND the earlier seats) or ``"arrival"`` (completion order, credit at once: a spin is only the gap to the previous ARRIVAL). The collect that serves
        #: them sets it (``pf.collect_order = "arrival"``; default serial) and notes per seat ``arr_ms`` -- the seat's flag-seen time relative to the collect's
        #: t0, SUMMED over the chunk windows (the INTERFACE the per-seat prefill price reads: the last arrival is the critical seat)
        self.collect_order = "serial"   # formhp-pfcollect-1107: reset every round; ``note_collect`` sets "arrival" when the round's windows ran in ready order

    def begin(self, round_no: int, tokens: int, census: bool = True) -> None:
        """``census`` False (nemochonk-1222): the line goes without the census of every thread (run_ms / rq_ms / sleep_ms / thr say "-"); all else as ever."""
        self._reset()
        self.active = True
        self.round_no = int(round_no)
        self.tokens = int(tokens)
        if self.gil is not None:   # formhp-h4-order-1109: the GIL clock's /proc census BEFORE the wall stamp (it is not part of this round's wall)
            try:
                self.gil.begin() if census else self.gil.begin(census=False)
            except Exception:  # noqa: BLE001 -- an instrument never breaks the round
                logger.exception("FORMHP-PFPY: the GIL clock could not begin")
        self.t0 = time.perf_counter()

    def cancel(self) -> None:
        """The round turned out a decode round (or its line failed): no line; the round-scoped switch interval is restored."""
        self.active = False
        if self.gil is not None:
            try:
                self.gil.cancel()
            except Exception:  # noqa: BLE001
                logger.exception("FORMHP-PFPY: the GIL clock could not cancel")

    def add(self, section: str, ms: float) -> None:
        if self.active:
            self.ms[section] = self.ms.get(section, 0.0) + float(ms)

    def window_start(self) -> None:
        if self.active:
            self._w0 = time.perf_counter()

    def window_end(self, chunks: int = 0) -> None:
        if self.active and self._w0:
            self.span_ms += (time.perf_counter() - self._w0) * 1000.0
            self.windows += 1
            self.chunks += int(chunks)
            self._w0 = 0.0

    def seat_note(self, seat: int, **ms: float) -> None:
        if self.active:
            d = self.seat_ms.setdefault(int(seat), {})
            for k, v in ms.items():
                d[k] = d.get(k, 0.0) + float(v)

    def note_collect(self, order: str) -> None:
        """One collected prefill chunk window: ``order`` = "arrival" (``_collect_chunk_ready``) or "serial" (the seat-order loop). Sets
        ``collect_order`` -- the round's collect definition for the planner's per-seat cost: "arrival" only when EVERY collected window of the round ran in ready
        order (a mixed round is "serial": the per-seat sums would blend the two definitions), else "serial" (the default). Serial: the LAST seat carries the whole wait, the others a
        marginal of 0; arrival: each seat its own gap to the previous arrival."""
        if self.active:
            n = self.collect_n[order] = self.collect_n.get(order, 0) + 1
            a, b = self.collect_n.get("arrival", 0), self.collect_n.get("serial", 0)
            self.collect_order = "arrival" if (a > 0 and b == 0) else "serial"   # a MIXED round is serial: its sums would blend two definitions

    def note_arrivals(self, t0_s: float, seats: Iterable[int], arr_ms: Iterable[float], exact: Iterable[bool], last_seat: int) -> None:
        """One collected prefill chunk window: ``t0_s`` = perf_counter at the window's collect start; per seat (aligned lists) ``arr_ms`` = ms from
        it until the host saw the seat's flag, ``exact`` = the host was blocked waiting for that flag (so ``arr_ms`` is the arrival itself; False =
        the flag was already in when the host looked, ``arr_ms`` an upper bound); ``last_seat`` = the seat seen last (the critical seat)."""
        if not self.active:
            return
        self.arr_t0.append(float(t0_s) * 1000.0)
        for seat, a, ex in zip(seats, arr_ms, exact):
            d = self.arr_seat.setdefault(int(seat), [[], []])
            d[0].append(float(a))
            d[1].append(1.0 if ex else 0.0)
        self.arr_last.append(int(last_seat))

    def arrivals(self) -> Dict[str, object]:
        """The round's arrivals as a copy: ``{"win_t0_ms": [...], "arr_ms": {seat: [...]}, "exact": {seat: [...]}, "last_seat": [...]}``
        (index = the collected chunk window of the round; seats' lists are as long as the windows they were collected in)."""
        return {"win_t0_ms": list(self.arr_t0), "arr_ms": {k: list(v[0]) for k, v in self.arr_seat.items()},
                "exact": {k: [bool(x) for x in v[1]] for k, v in self.arr_seat.items()}, "last_seat": list(self.arr_last)}

    def _seat_text(self) -> str:
        if not self.seat_ms:
            return ""
        parts = [f"seat{s}=spin:{d.get('spin_ms', 0.0):.1f},pull:{d.get('pull_ms', 0.0):.1f}"
                 + (f",rows:{int(d['hit_rows'])}/{int(d.get('dense_rows', 0.0))}" if "hit_rows" in d else "")   # a COMPACT seat: its hit rows / dense rows
                 for s, d in sorted(self.seat_ms.items()) if s >= 0]
        parts.append(f"pull_overlap_ms={self.seat_ms.get(-1, {}).get('overlap_ms', 0.0):.1f}")
        fr = [f"{s}:{int(d['full_rows'])}" for s, d in sorted(self.seat_ms.items()) if s >= 0 and d.get("full_rows")]
        if fr:   # formhp-cost-store-1107: the dense rows a FULL seat was sent (a token of its own: the seatN=spin:..,pull:.. text is parsed as it is)
            parts.append("full_rows=" + ",".join(fr))
        ar = [f"{s}:{d['arr_ms']:.1f}" for s, d in sorted(self.seat_ms.items()) if s >= 0 and "arr_ms" in d]
        if ar:   # formhp-pfcollect-1107: per seat the ms (summed over the pass's collected windows) from the collect's start until its flag was SEEN
            parts.append("arr_ms=" + ",".join(ar))
        if self.collect_n:   # formhp-pfcollect-1107: the collect definition of this round (the cost seat reads it from the info)
            parts.append(f"collect_order={self.collect_order}")
        a = self.seat_ms.get(-2)
        if a is not None:  # formhp-pfcollect-1027 FORMHP-PULL-AHEAD: reads queued before their collect / retired by then
            parts.append(f"pull_ahead=hit:{int(a.get('hit', 0.0))},ready:{int(a.get('ready', 0.0))},"
                         f"reads:{int(a.get('reads', 0.0))},head_ms:{a.get('head_ms', 0.0):.1f}")
        return " ".join(parts)

    def note_cpp(self, section: str) -> None:
        if section not in self.cpp:
            self.cpp.append(section)

    def end(self, extra: str = "", ended: Optional[float] = None) -> str:
        """``ended`` = when the round was over (time.perf_counter), if that was not now."""
        if not self.active:
            return ""
        self.active = False
        self.n += 1
        wall = ((time.perf_counter() if ended is None else ended) - self.t0) * 1000.0
        ms = self.ms
        py = sum(v for k, v in ms.items() if k not in WAIT_SECTIONS and k not in OPAQUE_SECTIONS)
        wait = sum(v for k, v in ms.items() if k in WAIT_SECTIONS)
        opaque = sum(v for k, v in ms.items() if k in OPAQUE_SECTIONS)
        cover = 100.0 * (py + wait + opaque) / self.span_ms if self.span_ms > 0 else 0.0
        top = sorted(((v, k) for k, v in ms.items() if k not in WAIT_SECTIONS and k not in OPAQUE_SECTIONS), reverse=True)[:4]
        per_layer = (py / self.windows) if self.windows else 0.0
        secs = " ".join(f"{k}_ms={ms[k]:.1f}" for k in self.sections)
        if self.gil is not None:  # formhp-pfgil-1028
            try:
                g = self.gil.end(wall)
            except Exception:  # noqa: BLE001 -- an instrument never breaks the round
                logger.exception("FORMHP-PFPY: the GIL clock could not end")
                g = ""
            if g:
                extra = (extra + " " + g) if extra else g
        seat = self._seat_text()
        if seat:
            extra = (extra + " " + seat) if extra else seat
        line = (f"{MARK} rank={self.rank} role={self.role} round={self.round_no} tokens={self.tokens} windows={self.windows} "
                f"chunks={self.chunks} wall_ms={wall:.1f} moe_span_ms={self.span_ms:.1f} py_ms={py:.1f} py_layer_ms={per_layer:.2f} "
                f"wait_ms={wait:.1f} opaque_ms={opaque:.1f} cover_pct={cover:.0f} "
                f"top={','.join(f'{k}:{v:.1f}' for v, k in top)} cpp={','.join(self.cpp) if self.cpp else '-'} {secs}"
                f"{(' ' + extra) if extra else ''} n={self.n} (host-thread perf_counter ms of the Python sections of one prefill "
                f"round's MoE windows; py = orchestration (the C++ target), wait = spins on the other side, opaque = cold stream / "
                f"CPU part timed from outside; cover = all sections / the windows' host span; cpp = sections run by formhp_pfcpp; "
                f"gil = ms waited for the GIL back after the C++ flag waits, baton = the wavefront's range hand-overs, run/rq/sleep = "
                f"the round's thread on CPU / in the run queue / off CPU, thr = other threads' on-CPU ms, switch_us = the round's "
                f"switch interval (- = the process's own), formhp_gilclock)")
        self.last_line = line
        self.cpp = []
        self.emit(line)
        if self.role == "host" and ROUND_LISTENERS:   # formhp-v100prefdec-1107: the chunk-end event for the per-seat prefill clock
            info = {"round": self.round_no, "tokens": self.tokens, "windows": self.windows, "chunks": self.chunks, "wall_ms": wall,
                    "seat_ms": {int(k): dict(v) for k, v in self.seat_ms.items()},
                    "collect_order": str(self.collect_order), "arrivals": self.arrivals()}
            for fn in list(ROUND_LISTENERS):
                try:
                    fn(info)
                except Exception:  # noqa: BLE001 -- a consumer never breaks the round
                    pass
        if self.role == "host":  # formhp-pf1-1107: FEATURE-EFFECT pf1-v100-flag (put_flag / coll_flag ms of a >= 8k pass vs the Soll)
            try:
                from flliper.srt import formhp_pf1_effect as _pf1fx

                _pf1fx.note_round(role=self.role, tokens=self.tokens, put_flag_ms=ms.get("put_flag", 0.0),
                                  coll_flag_ms=ms.get("coll_flag", 0.0), put_xfer_ms=ms.get("put_xfer", 0.0), wall_ms=wall)
            except Exception:  # noqa: BLE001 -- an instrument never breaks the round
                pass
        if self.role == "host":  # formhp-pf2-1107: FEATURE-EFFECT pf2-prefill (prefill tok/s of the pass against the Soll per size class)
            try:
                from flliper.srt import formhp_pf2_effect as _pf2fx

                _pf2fx.note_round(role=self.role, tokens=self.tokens, wall_ms=wall)
            except Exception:  # noqa: BLE001 -- an instrument never breaks the round
                pass
        return line


def pfpy_enabled() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_PFPY.get())
    except Exception:  # noqa: BLE001 -- a stub env (tests): on
        return True


def _gil_from_env():
    try:
        from flliper.srt.formhp_gilclock import round_gil_from_env

        return round_gil_from_env()
    except Exception:  # noqa: BLE001 -- the GIL clock is an instrument: without it the line has no gil fields
        logger.exception("FORMHP-PFPY: the GIL clock is unavailable")
        return None


def host_pfpy_from_env(rank: int) -> Optional[PfPyClock]:
    return PfPyClock(rank, "host", HOST_SECTIONS, gil=_gil_from_env()) if pfpy_enabled() else None


def peer_pfpy_from_env(rank: int) -> Optional[PfPyClock]:
    return PfPyClock(rank, "peer", PEER_SECTIONS, gil=_gil_from_env()) if pfpy_enabled() else None
