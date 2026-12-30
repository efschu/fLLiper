# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223 FORMHP-PEER-PFTIME of a card that serves a prompt's wide passes without graphs (the Qwen's 3080s): where the CARD's time goes, per phase of a piece.

WHY. The 5090 waits for the slowest card, so the work of a pass can only be
shared out by what each card really needs. The V100s say it (their piece kernels keep the times, formhp_peer_pfpieces); the 3080s run wide passes piece by piece from the serve thread
(FormhpPeerRuntime._serve), and what their log had was that THREAD's time (FORMHP-PFPY rank=1/2: launches), not the card's.

WHAT. A CUDA event behind each phase of a piece on the stream the pieces run on; two neighbours give the phase. Read once behind the pass's last answer, where this card has nothing to do until the
next pass. The same line and fields as the V100s', plus ``relief_ms`` = the experts taken over from a slow-link card. ``recv_ms`` is 0: the 5090 writes the request into this card's memory itself (the
copy out of the slot, ~0.02 ms a piece, lies in ``req``). Multi-chunk windows only, as there. ``FLLIPER_FORMHP_PEER_CARDCLOCK=0`` = no events, no line.

Fremdprojekte: torch.cuda.Event is the tool; nothing to take over."""
from __future__ import annotations

import logging
import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from flliper.srt import formhp_pf_line as _pf_line
from flliper.srt.layers.moe.formhp_peer_pfpieces import PFTIME_MARK

logger = logging.getLogger(__name__)

ENV = "FLLIPER_FORMHP_PEER_CARDCLOCK"
#: the phases in the order of a piece; the ones this card waits in are not its own time
PHASES = ("req0", "req", "gap", "recv", "mid", "relief", "credit", "send", "flag")
OWN = ("gap", "recv", "mid", "relief", "send", "flag")
LATE_MS = 0.02
LEGEND = ("(CUDA events around the phases of the pieces this card served without a graph, summed over the pass, in ms: req0 = wait for chunk 0 of a layer (the host's dense layers lie in it); req = wait "
          "for the request of a later chunk (the HOST is late); gap = the stream between two pieces; mid = classify + the card's own experts; relief = the experts taken over from a slow-link card (and this card's share of the cold ones); "
          "credit = wait until the host consumed the slot's previous partial (the HOST is late); send = the partial into the slot; aside = the same on a stream of its own, no part of own_ms; recv, flag = 0 here (the host writes the rows itself); load = the borrowed experts' copies on the copy stream, load_wait = this card's compute stream standing until a window's copies had landed (part of relief); late = pieces "
          "that really waited (> 20 us); us_per_piece: req over the chunks k > 0, the others over all)")


def on() -> bool:
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


class CardClock:
    """One card's clock, one pass at a time. Every method is called by the serve thread; events are kept from pass to pass."""

    def __init__(self, rank: int, seat: Any, cuda: bool, emit: Optional[Callable[[str], None]] = None):
        self.rank, self.seat, self.cuda, self.emit = int(rank), seat, bool(cuda), emit or logger.info
        self._pool: List[Any] = []
        self._used = 0
        self._marks: List[Tuple[str, Any, float]] = []
        self.last_line = ""
        self.ex: Any = None                   # the exchange whose ``aside_spans`` this clock opens and reads (FORMHP-PFSEND-ASIDE)
        self.loads: Any = None                # the relief's executor on this card (formhp_pf_relief.PfReliefPeer), whose ``spans`` this clock opens and reads
        self.cold: Any = None                 # the executor of the experts it streams from host RAM (formhp_peer_cold.PeerColdExecutor), whose clock it reads for a pass that is written down

    def _now(self) -> Any:
        if not self.cuda:
            return time.perf_counter()
        if self._used == len(self._pool):
            import torch

            self._pool.append(torch.cuda.Event(enable_timing=True))
        ev = self._pool[self._used]
        self._used += 1
        ev.record()
        return ev

    def open(self, round_no: int, bucket: int, chunks: int) -> "CardClock":
        """The first request of the pass is in: the clock starts (the wait before the pass is nobody's)."""
        self._used, self._marks = 0, []
        if self.ex is not None:
            self.ex.aside_spans = []          # qwen-uebertrag-1223: the answers that leave on a stream of their own are no part of the marks below
        if self.loads is not None:
            self.loads.spans = {"load": [], "wait": []}
        self.round_no, self.bucket, self.chunks = int(round_no), int(bucket), int(chunks)
        self.dump = int(bucket) * int(chunks) >= _pf_line.WIDE_ROWS and _pf_line.dump_next()          # this pass is written down, on the host card, too (formhp_pf_line)
        self._marks.append(("", self._now(), 0.0))
        return self

    def mark(self, phase: str, waited_ms: float = 0.0) -> None:
        """The stretch since the last mark was ``phase``; ``waited_ms`` of it (the thread's own spin) was a wait for the host's credit."""
        self._marks.append((phase, self._now(), float(waited_ms)))

    def _ms(self, a: Any, b: Any) -> float:
        return float(a.elapsed_time(b)) if self.cuda else (b - a) * 1e3

    def _aside(self) -> Optional[float]:
        """What the pass's answers took on the stream of their own, beside the card's work; None = they left on the compute stream (``send``)."""
        spans, ex = getattr(self.ex, "aside_spans", None), self.ex
        if ex is not None:
            ex.aside_spans = None
        if not spans:
            return None
        if self.cuda:
            spans[-1][1].synchronize()
        return sum(self._ms(a, b) for a, b in spans)

    def _borrowed(self) -> str:
        """the borrowed experts of the pass on their way: how long their loads took on the copy stream (and how fast they were), and how long the card stood until a window's share had landed."""
        rp, spans = self.loads, getattr(self.loads, "spans", None)
        if rp is not None:
            rp.spans = None
        if not spans or not spans["load"]:
            return ""
        if self.cuda:
            for part in spans.values():
                if part:
                    part[-1][1].synchronize()
        load = sum(self._ms(a, b) for a, b, _n in spans["load"])
        waits = [self._ms(a, b) for a, b, _n in spans["wait"]]
        mb = sum(n for _a, _b, n in spans["load"]) / 1e6
        return (f"load_ms={load:.1f} load_mb={mb:.0f} load_gbs={mb / 1e3 / max(1e-9, load / 1e3):.1f} load_wait_ms={sum(waits):.1f} load_late={sum(w > LATE_MS for w in waits)}/{len(waits)} "
                f"load_wait_max_ms={max(waits, default=0.0):.2f} ")

    def close(self) -> str:
        """Behind the pass's last answer: wait for it (this card has nothing else to do), read, say it."""
        m, self._marks = self._marks, []
        if len(m) < 2:
            return ""
        if self.cuda:
            m[-1][1].synchronize()
        if getattr(self, "dump", False):
            self._write(m)
        t: Dict[str, float] = {p: 0.0 for p in PHASES}
        late, top, pieces, later = {"req": 0, "credit": 0}, {"req": 0.0, "credit": 0.0}, 0, 0
        for (_p, a, _w), (phase, b, waited) in zip(m, m[1:]):
            ms = self._ms(a, b)
            w = min(ms, waited) if phase == "send" else 0.0
            t[phase] += ms - w
            t["credit"] += w
            pieces, later = pieces + (phase == "send"), later + (phase == "req")
            for k, v in (("req", ms if phase == "req" else 0.0), ("credit", w)):
                late[k] += v > LATE_MS
                top[k] = max(top[k], v)
        n, own = max(1, pieces), sum(t[p] for p in OWN)
        aside = "" if (a_ := self._aside()) is None else f"aside_ms={a_:.1f} "
        aside += self._borrowed()
        per = ",".join(f"{p}:{t[p] * 1e3 / (max(1, later) if p == 'req' else n):.0f}" for p in PHASES if p != "req0")
        self.last_line = (f"{PFTIME_MARK} rank={self.rank} seat={self.seat} round={self.round_no} bucket={self.bucket} chunks={self.chunks} pieces={pieces} empty=0 win_ms={self._ms(m[0][1], m[-1][1]):.1f} "
                          f"req0_ms={t['req0']:.1f} req_ms={t['req']:.1f} req_late={late['req']}/{max(1, later)} req_max_ms={top['req']:.2f} gap_ms={t['gap']:.1f} recv_ms={t['recv']:.1f} "
                          f"mid_ms={t['mid']:.1f} relief_ms={t['relief']:.1f} credit_ms={t['credit']:.1f} credit_late={late['credit']}/{n} credit_max_ms={top['credit']:.2f} send_ms={t['send']:.1f} "
                          f"{aside}flag_ms={t['flag']:.1f} own_ms={own:.1f} waits_for_host_ms={t['req'] + t['credit']:.1f} us_per_piece={per} {LEGEND}")
        self.emit(self.last_line)
        return self.last_line


    def _write(self, m: List[Tuple[str, Any, float]]) -> None:
        """The pass mark by mark, ms since its first: the phases in the order of the pieces, beside them the answers on their own stream and the relief's loads."""
        self.dump = False
        try:
            beside = {"send": list(getattr(self.ex, "aside_spans", None) or ()), **{k: list(v) for k, v in (getattr(getattr(self, "loads", None), "spans", None) or {}).items()}}
            # ds41-1228: when this card's share of the experts in host RAM was on the link (formhp_peer_cold.stage_copy's own pairs; a lane's copies have a length only, no place in time)
            spans = getattr(getattr(self.cold, "clock", None), "spans", None)
            loads = [(a, b) for kind, a, b in getattr(spans, "pending", ()) if kind == "h2d" and a is not b]
            if loads:
                beside["load"] = [*beside.get("load", ()), *loads]
            if self.cuda:
                for v in beside.values():
                    if v:
                        v[-1][1].synchronize()
            at = lambda ev: round(self._ms(m[0][1], ev), 4)  # noqa: E731
            _pf_line.write(self.rank, self.round_no, {"rank": self.rank, "seat": self.seat, "round": self.round_no, "bucket": self.bucket, "chunks": self.chunks,
                                                      "marks": [[p, at(ev)] for p, ev, _w in m], "beside": {k: [[at(x[0]), at(x[1])] for x in v] for k, v in beside.items()}})
        except Exception as exc:  # noqa: BLE001 -- an instrument
            logger.warning("%s rank=%d: the pass could not be written down (%s: %s)", PFTIME_MARK, self.rank, type(exc).__name__, exc)


def of(rt: Any, layer: int) -> Optional[CardClock]:
    """The clock of the pass that is running on this runtime, None = none (a decode round, a one-chunk window, switched off)."""
    if layer == 0:
        rt._cardclock = None
    return rt.__dict__.get("_cardclock")


def start(rt: Any, round_no: int, bucket: int, chunks: int) -> Optional[CardClock]:
    """Chunk 0 of layer 0 of a prompt's window is in. An instrument: whatever goes wrong here costs its line, never the pass."""
    if int(chunks) < 2 or not on():
        return None
    try:
        kept = rt.__dict__.get("_cardclock_kept")
        if kept is None:
            ex = rt.exchange
            kept = rt._cardclock_kept = CardClock(ex.rank, ex.geometry.seat_of(ex.rank), getattr(rt.device, "type", str(rt.device)) == "cuda")
            kept.ex = ex
        kept.loads, kept.cold = getattr(rt, "pf_relief_peer", None), getattr(rt, "cold", None)
        rt._cardclock = kept.open(round_no, bucket, chunks)
        return rt._cardclock
    except Exception as exc:  # noqa: BLE001 -- see above
        _gone(rt, exc)
        return None


def done(rt: Any, cc: CardClock) -> None:
    rt._cardclock = None
    try:
        cc.close()
    except Exception as exc:  # noqa: BLE001
        _gone(rt, exc)


def _gone(rt: Any, exc: BaseException) -> None:
    from flliper.srt import formhp_swallowed as sw

    rt._cardclock = None
    sw.note("peer_cardclock", exc, "this pass has no FORMHP-PEER-PFTIME line of this card")
