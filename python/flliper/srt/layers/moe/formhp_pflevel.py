# SPDX-License-Identifier: Apache-2.0
"""nemochonk-422b-1225 (FORMHP-PFLEVEL): in a ROUTED prompt window (a follow-up question: a few dozen to about 1 700 new rows) the CPU and every card
are done with their share of the experts in host RAM at one time.

WHAT IT REPLACES. Two rules, one after the other: ``PrefillCpuSplit`` gave the CPU as many experts as fit into the link time of the rest (one price an
expert, whatever card loads it), then ``PfBal`` split the rest over the cards by prices made for wide windows, where the copies hide behind the work.
Device (422B, 8.3 MB an expert, several sessions; ``FORMHP-PFBAL`` / ``FORMHP-PFSEAT`` / ``FORMHP-PREFILLCLOCK``):

  * a copy cost a partner card 0.02 to 0.2 ms in the price and 1.2 to 3 ms on the link (its stall is learnt from rounds of 512 rows on: hidden there);
  * the x4 card paid its whole copy only while it was 2.5 x slower than the fastest partner. With the 5090 loading much, the 3080s' own copies slow down,
    the x4 card no longer counts as slow and got its whole ring: 230 to 570 experts a pass instead of 36, 1.6 s of copies. ``marg_ms`` of that seat: 0.2 to
    1.27 s of passes of 0.9 to 2.6 s, 10 of 10 short passes in a row. 220 rows took 1 409 ms, 222 rows 2 162;
  * without that the 3080s still ended 7 ms a layer behind the CPU while the 5090's link had been idle for 18 of 26 ms;
  * the CPU's part began 4.5 to 9 ms a layer after it was known: behind the requests, the 5090's own experts and its copies, on the same thread.

THE RULE (Basalt: ``include/basalt/prefill/cpu_split.hpp`` "the count at which the two priced times end together", "each rate is the one measured with the
other side running", and its CPU part beside the window, ``cpu_experts.cpp``; MIT -- here for any number of cards): every side has a time at which it is
done with its k-th expert, ``lead + k x per`` for a card, ``lead + the k cheapest experts`` for the CPU. The window's N experts go where the N earliest of
all these times are (identical jobs on uniform machines: no split ends earlier). The CPU gets the experts with the fewest rows, this card the ones with
the most, the slowest link the lightest of the loaded ones.

THE PRICES ARE ARRIVALS, measured in the same kind of window: for a partner the moment its partial is in, for this card the end of its own work (two events
on its stream), both counted from the moment the split was known; per round one line ``lead + per x n`` through the windows of the round, with the prices
of before as a few windows of their own (:func:`refit`). So they hold what the shared link and the shared RAM do to each other at just this split. A card that
got nothing for a round goes back towards its published copy time, else a price once too high would never be measured again.

A PRICE FOR THE NEXT PASS (``FLLIPER_FORMHP_PF_LEVEL_BESIDE``, 0 = as before). "At just this split" was the split of the pass before, and the next one's is another. Two things made this card's price wrong by 9 ms a window
in the middle of 216 passes of DeepSeek-V4.1 (3 in 375 of the 422B), nearly always too low, so everybody waited for it:

  * a pass of 20 rows gives it an expert or two a window. That says when it starts, not what the thirtieth expert costs, and still set the price of one to 0.43 ms where the next prompt found 1.2: 493 rows took 2.1 s instead
    of 1.6. What an expert takes is therefore remembered with the size of the windows it was learned from (:func:`refit`, ``size2``), and smaller ones move it by so much less. :data:`SIZE_MOST` experts say as much as any
    more, so a card that has one or two in every window goes on learning from those;
  * the 3080s load 40 experts a window in one prompt and 10 in the next (their large ring was not back in time), over the same uplink. It took 0.39 and 0.55 ms longer for each of them, about what such a copy keeps the uplink
    busy (``floor``). That is taken off what a window measured and put on again for the experts they get in the window that is planned. A card that takes more than :data:`SLOW_X` times as long for one hardly slows this one.

Replayed over the same passes with the function itself: 4.8 ms a window instead of 8.6, and 1.3 instead of 2.7. The second without the first is worse than neither. A price by the width of the pass, or one that grows with
its rows, added nothing.

One ``FORMHP-PFLEVEL`` line a round: ``last=`` which side ended a window last (balanced = spread over the sides), ``idle_pct`` how long the sides waited for the last
one. ``FLLIPER_FORMHP_PF_LEVEL=0`` = the two rules of before; ``FLLIPER_FORMHP_PF_LEVEL_CPU_ASIDE=0`` = the CPU's part on the host thread, as before; ``FLLIPER_FORMHP_PF_LEVEL_COPY_AHEAD=1`` = copies
ahead in such a pass, as before (:func:`ahead_on`). All are read at a round's first window, also from the switch file.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

MARK = "FORMHP-PFLEVEL"
ENV = "FLLIPER_FORMHP_PF_LEVEL"
ENV_ASIDE = "FLLIPER_FORMHP_PF_LEVEL_CPU_ASIDE"
ENV_WAVE = "FLLIPER_FORMHP_PF_LEVEL_WAVE"
ENV_AHEAD = "FLLIPER_FORMHP_PF_LEVEL_COPY_AHEAD"
ENV_BESIDE = "FLLIPER_FORMHP_PF_LEVEL_BESIDE"
#: MiB of experts this card loads at a time in such a window (two buffers of that size): some 5 ms on the link, so it computes the ones that are there while the next are under way. 16 experts of
#: the 422B; where an expert has 2.8 MB that is more than the wave of the wide windows, which stays
WAVE_MIB = 128
#: ms from the split to the first byte of a card's copies, until a round measured it (request, landing, launch)
LEAD_SEED_MS = 3.0
#: a price is refitted with the one of before as this many windows of its own
PRIOR_WINDOWS = 4.0
#: .. of as many experts as the windows had it was learned from, this many at the most
SIZE_MOST = 8.0
#: a window counts at most this often its expected time (a page fault or a stalled thread is no price)
CLIP_X, CLIP_MS = 2.0, 5.0
#: more than this is not a start any more but copies the others were in the way of: it belongs to the price of an expert (a card once at 30 ms + 0.4 an expert got nothing in a short pass, ever)
LEAD_MAX_MS, PER_MAX_MS = 12.0, 50.0
#: a card that took nothing for a round goes this share of the way back to its published copy time and the first lead
BACK = 0.3
#: a partner whose expert takes more than SLOW_X times the fastest partner's counts MARGIN times its price: one expert too many there is several ms at the end of the window, one
#: too few costs the others tenths (link and RAM are shared: the cards beside it load as much more). Replayed on 27 short passes with every arrival 10 % off: 0.7 % less time
SLOW_X, MARGIN = 1.5, 1.25
HOST = 0


def _flag(name: str, default: str = "1") -> bool:
    return str(os.environ.get(name, "") or default).strip().lower() not in ("0", "false", "off", "no")


def on() -> bool:
    return _flag(ENV)


def aside_on() -> bool:
    return _flag(ENV_ASIDE)


def ahead_on() -> bool:
    """Copies ahead (``formhp_copy_ahead``: the next layer's experts by an estimate) in a leveled pass: 0 unless asked for. 18 short passes: 255 ms of host thread for 220 ms of
    copying saved on the 5090's link -- of which a window whose sides end together gains half, for the RAM is what they share -- and 760 MiB of slots, for which lent levels went back in front of a pass."""
    return _flag(ENV_AHEAD, "0")


def beside_on() -> bool:
    """Do the prices hold for a pass of another size, and this card's for another share of the partner cards (module doc, A PRICE FOR THE NEXT PASS)?"""
    return _flag(ENV_BESIDE)


def _expert_bytes() -> int:
    from flliper.srt import formhp_plan as P

    return int(P.expert_layer_bytes())


def wave_slots(default: int = 0) -> int:
    """The experts of one buffer of this card in a routed window: :data:`WAVE_MIB` of them (``FLLIPER_FORMHP_PF_LEVEL_WAVE``: that many), never more than ``default``, the wave of the wide windows
    -- which it is with the rule off. Asked by the call that allocates and by the price of the pass (``formhp_chunk_fit.ring_parts``)."""
    if not on():
        return int(default)
    try:
        v = int(os.environ.get(ENV_WAVE, "") or 0)
        v = v if v > 0 else (WAVE_MIB << 20) // max(1, _expert_bytes())
    except Exception:  # noqa: BLE001 -- no number, no format: as in the wide windows
        return int(default)
    return max(1, min(int(default), v) if default else v)


def _name(card: int) -> str:
    return "host" if int(card) == HOST else f"peer{int(card)}"


class Plan(NamedTuple):
    cpu_rows: List[int]                  # the CPU rows (experts) the CPU computes
    split: Dict[int, List[int]]          # card -> the CPU rows it loads
    cpu_ms: float                        # what the CPU's part is priced at
    end_ms: float                        # when the last side is done, from the split on


def first_done(cpu_cum: np.ndarray, cpu_lead: float, lead: Sequence[float], per: Sequence[float], caps: Sequence[int], n: int) -> Tuple[np.ndarray, float]:
    """How many of ``n`` equal jobs each side takes -- [CPU, card 0, card 1, ...] -- and when the last is done: of all the times at which a side would be
    done with its k-th job the ``n`` earliest. ``cpu_cum[k - 1]`` = ms of the CPU's k cheapest jobs. Card 0 has no cap (it can always go on loading)."""
    nc = len(per)
    if n <= 0:
        return np.zeros(1 + nc, dtype=np.int64), 0.0
    times, side = [np.asarray(cpu_cum[:n], dtype=np.float64) + float(cpu_lead)], [np.zeros(min(n, len(cpu_cum)), dtype=np.int64)]
    for c in range(nc):
        m = n if c == HOST else max(0, min(n, int(caps[c])))
        times.append(float(lead[c]) + float(per[c]) * np.arange(1, m + 1, dtype=np.float64))
        side.append(np.full(m, 1 + c, dtype=np.int64))
    t, s = np.concatenate(times), np.concatenate(side)
    idx = np.argpartition(t, n - 1)[:n]
    return np.bincount(s[idx], minlength=1 + nc), float(t[idx].max())


def refit(lead: float, per: float, pts: Sequence[Tuple[float, float]], *, floor: float = 1e-3, prior: float = PRIOR_WINDOWS, size2: float = 1.0) -> Tuple[float, float]:
    """``(lead, per)`` after a round's windows ``(experts taken, ms until done)``: the line through them, the prices of before weighing as much as ``prior`` windows. Windows
    of nearly one size cannot tell the two apart -- then each takes its half of what was off, neither goes to a value nobody measured. ``size2`` = the mean square of the experts in the windows ``per``
    was learned from: smaller windows say less about it than those did."""
    if not pts:
        return float(lead), float(per)
    n = np.asarray([p[0] for p in pts], dtype=np.float64)
    a = np.asarray([p[1] for p in pts], dtype=np.float64)
    a = np.minimum(np.maximum(a, 0.0), CLIP_X * (float(lead) + float(per) * n) + CLIP_MS)
    nn = max(1.0, float((n * n).mean()), float(size2))
    s1, sn, snn = len(n) + prior, float(n.sum()), float((n * n).sum()) + prior * nn
    sa, sna = float(a.sum()) + prior * float(lead), float((n * a).sum()) + prior * nn * float(per)
    det = s1 * snn - sn * sn
    l_, g_ = (sa * snn - sn * sna) / det, (s1 * sna - sn * sa) / det
    if l_ < 0.0:
        l_, g_ = 0.0, sna / snn
    if l_ > LEAD_MAX_MS:
        l_, g_ = LEAD_MAX_MS, (sna - LEAD_MAX_MS * sn) / snn
    if g_ < floor:
        g_, l_ = floor, max(0.0, (sa - floor * sn) / s1)
    return float(min(LEAD_MAX_MS, l_)), float(min(PER_MAX_MS, g_))


class Level:
    """``HostPeerCold.level``: the prices of the CPU and the cards, the split of a window (:meth:`plan`), what the round measured (:meth:`note`, :meth:`end_round`)."""

    def __init__(self, n_cards: int, *, emit: Optional[Callable[[str], None]] = None):
        self.nc = int(n_cards)
        self.emit = emit if emit is not None else logger.info
        self.lead = [LEAD_SEED_MS] * self.nc
        self.per: List[Optional[float]] = [None] * self.nc      # None = its published copy time (no round measured it here)
        self.seed = [1.0] * self.nc
        self.size2 = [1.0] * self.nc                            # the mean square of the experts in the windows it was learned from
        self.floor = 1e-3
        self.cpu_lead = 0.5
        self.round_no = -1
        self.active = False
        self.aside = False
        #: module doc, A PRICE FOR THE NEXT PASS: ms this card takes longer for an expert one of the partner cards ``near`` loads beside it, 0 = off
        self.beside = 0.0
        self.near: List[int] = []
        self.rounds = 0
        self.last_line = ""
        self._win: List[Dict[str, Any]] = []
        #: ds41-1228 (FORMHP-LEVEL-KEEP): the prices outlive the process; None = they do not
        self.keep: Any = None

    # -- the round ----------------------------------------------------------------------------------------------------------------------------------
    def begin_round(self, round_no: int, published_ms: Sequence[float], floor_ms: float = 1e-3) -> bool:
        """A round's first routed window: the switches as they stand now, the cards' published copy times (``ST_H2D`` + ``ST_CONV``), the least a copy can take."""
        self.round_no = int(round_no)
        self._win = []
        self.active = on()
        self.aside = self.active and aside_on()
        self.floor = max(1e-3, float(floor_ms))
        self.seed = [min(PER_MAX_MS, max(self.floor, float(v))) for v in published_ms][: self.nc]
        while len(self.seed) < self.nc:
            self.seed.append(self.seed[-1] if self.seed else 1.0)
        self.beside = self.floor if self.active and beside_on() else 0.0
        fast = min((self.price(c) for c in range(1, self.nc)), default=0.0)
        self.near = [c for c in range(1, self.nc) if self.price(c) <= SLOW_X * fast]
        return self.active

    def price(self, card: int) -> float:
        v = self.per[card]
        return float(self.seed[card] if v is None else v)

    def plan(self, rows: np.ndarray, cnt: np.ndarray, cost_ms: np.ndarray, caps: Sequence[int], *, readable: Optional[np.ndarray] = None,
             here: Optional[Sequence[int]] = None) -> Plan:
        """The split of one window's routed CPU rows ``rows`` with ``cnt`` token rows each. ``cost_ms`` = what the CPU takes for each, ``caps`` = the most a card
        can take, ``readable`` = a partner card can load the row, ``here`` = rows whose bytes are on this card already (copied ahead: they cost no link)."""
        rows, cnt = np.asarray(rows, dtype=np.int64), np.asarray(cnt, dtype=np.int64)
        split: Dict[int, List[int]] = {c: [] for c in range(self.nc)}
        at_hand = np.isin(rows, np.asarray(list(here), dtype=np.int64)) if here is not None and len(here) else np.zeros(rows.shape[0], dtype=bool)
        order = np.lexsort((rows, cnt))
        order = order[~at_hand[order]]                                     # fewest token rows first
        n = int(order.size)
        cum = np.cumsum(np.asarray(cost_ms, dtype=np.float64)[order]) if n else np.zeros(0)
        per, lead = [self.price(c) for c in range(self.nc)], list(self.lead)
        fast = min(per[1:], default=0.0)
        for c in range(1, self.nc):
            if per[c] > SLOW_X * fast:
                per[c], lead[c] = MARGIN * per[c], MARGIN * lead[c]
        others = 0.0
        if self.beside and n:                                              # (as many as go by the prices alone; what they get depends on what this card does beside them: settled in one or two steps)
            each = 1.0 / np.asarray(per)
            others = sum(min(float(caps[c]), n * each[c] / (each.sum() + n / max(1e-9, float(cum[-1])))) for c in self.near)
        for _ in range(3):
            lead[HOST] = self.lead[HOST] + self.beside * others
            took, end = first_done(cum, self.cpu_lead, lead, per, caps, n)
            before, others = others, float(sum(int(took[1 + c]) for c in self.near))
            if not self.beside or abs(others - before) <= 1.0:
                break
        k = int(took[0])
        rest = order[k:][::-1]                                             # most token rows first
        share = [int(v) for v in took[1:]]
        if readable is not None and rest.size:
            ok = np.asarray(readable, dtype=bool)[rest]
            rest = np.concatenate((rest[~ok], rest[ok]))                   # what only this card can load comes first in its share
            for _ in range(max(0, int((~ok).sum()) - share[HOST])):
                c = max((c for c in range(1, self.nc) if share[c] > 0), key=lambda c: per[c])
                share[c] -= 1
                share[HOST] += 1
        at = 0
        for c in [HOST] + sorted(range(1, self.nc), key=lambda c: per[c]):
            split[c] = sorted(rows[rest[at : at + share[c]]].tolist())
            at += share[c]
        if at_hand.any():
            split[HOST] = sorted(split[HOST] + rows[at_hand].tolist())
        return Plan(sorted(rows[order[:k]].tolist()), split, float(cum[k - 1]) if k else 0.0, end)

    # -- what the windows measured ----------------------------------------------------------------------------------------------------------------------
    def note(self, *, n: Sequence[int], cpu_n: int, here: int = 0, end_ms: float = 0.0, arrivals: Optional[Mapping[int, Tuple[float, bool]]] = None,
             host: Optional[Tuple[float, Any, Any]] = None, cpu: Optional[Tuple[float, float]] = None) -> None:
        """One window, everything in ms from the split on: ``n`` = experts loaded per card (``n[0]`` without the ``here`` ones), ``arrivals`` = card -> (its partial was
        in, seen at its arrival or already in when the host looked), ``host`` = (its work was launched, the two events around it), ``cpu`` = (its part began, ended)."""
        if len(self._win) < 4096:
            self._win.append({"n": [int(v) for v in n], "cpu_n": int(cpu_n), "here": int(here), "end": float(end_ms), "arr": dict(arrivals or {}), "host": host, "cpu": cpu})

    def end_round(self, tokens: int, ms: Optional[Callable[[Any, Any], float]] = None, extra: str = "") -> str:
        """The round is over and this card has caught up (``ms(a, b)`` reads two events): the prices for the next one and the round's line."""
        wins, self._win = self._win, []
        if not self.active or not wins:
            return ""
        pts: List[List[Tuple[float, float]]] = [[] for _ in range(self.nc)]
        got = [0] * self.nc
        last: Dict[str, int] = {}
        end = idle = plan = 0.0
        leads: List[float] = []
        cpu_n = here = 0
        for w in wins:
            f: Dict[str, float] = {}
            for c in range(1, self.nc):
                a = w["arr"].get(c)
                if a is None:
                    continue
                f[_name(c)] = float(a[0])
                want = self.lead[c] + self.price(c) * w["n"][c]
                if w["n"][c] > 0 and (a[1] or float(a[0]) < want):          # already in when the host looked: known only that it took no longer
                    pts[c].append((w["n"][c], float(a[0])))
            if w["host"] is not None and ms is not None:
                try:
                    f["host"] = float(w["host"][0]) + float(ms(w["host"][1], w["host"][2]))
                    if w["n"][HOST] > 0:
                        pts[HOST].append((w["n"][HOST], max(0.0, f["host"] - self.beside * sum(w["n"][c] for c in self.near))))
                except Exception:  # noqa: BLE001 -- an unreadable pair of events: this window says nothing about this card
                    pass
            if w["cpu"] is not None and w["cpu_n"] > 0:
                f["cpu"] = float(w["cpu"][1])
                leads.append(float(w["cpu"][0]))
            for c in range(self.nc):
                got[c] += w["n"][c]
            cpu_n += w["cpu_n"]
            here += w["here"]
            plan += w["end"]
            if f:
                e = max(f.values())
                k = max(f, key=lambda x: f[x])
                last[k] = last.get(k, 0) + 1
                end += e
                idle += sum(e - v for v in f.values()) / (max(1e-9, e) * len(f))
        for c in range(self.nc):
            if pts[c]:
                held = self.size2[c] if self.beside else 1.0
                self.lead[c], self.per[c] = refit(self.lead[c], self.price(c), pts[c], floor=self.floor, size2=held)
                n2 = np.square([p[0] for p in pts[c]])
                old, new = PRIOR_WINDOWS * held, float(n2.sum())
                self.size2[c] = min(SIZE_MOST ** 2, (old * held + new * float(n2.mean())) / (old + new))
            elif got[c] == 0 and self.per[c] is not None:
                self.per[c] = float(self.per[c]) + BACK * (self.seed[c] - float(self.per[c]))
                self.lead[c] += BACK * (LEAD_SEED_MS - self.lead[c])
                self.size2[c] += BACK * (1.0 - self.size2[c])
        if self.keep is not None:
            try:
                self.keep.note(self, pts)
            except Exception:  # noqa: BLE001 -- the next start learns anew
                logger.debug("%s: the prices were not kept", MARK, exc_info=True)
        if leads:
            self.cpu_lead = 0.5 * self.cpu_lead + 0.5 * float(np.median(leads))
        self.rounds += 1
        nw = len(wins)
        line = (f"{MARK} round={self.round_no} tokens={int(tokens)} windows={nw} experts=cpu:{cpu_n},"
                + ",".join(f"{_name(c)}:{got[c]}" for c in range(self.nc)) + (f",here:{here}" if here else "")
                + f" plan_ms={plan:.1f} end_ms={end:.1f} idle_pct={100.0 * idle / nw:.0f} last=" + ",".join(f"{k}:{v}" for k, v in sorted(last.items(), key=lambda x: -x[1]))
                + " price=" + ",".join(f"{_name(c)}:{self.lead[c]:.1f}+{self.price(c):.2f}{'' if self.per[c] is not None else '?'}" for c in range(self.nc))
                + f" cpu_lead={self.cpu_lead:.2f} aside={int(self.aside)}{f' beside={self.beside:.2f}' if self.beside else ''}{(' ' + extra) if extra else ''} n={self.rounds} "
                  "(the experts in host RAM of a routed prompt pass: every side ends at one time; "
                  "plan = the splits' own end, end = the last side's measured one, both from the split on, summed over the windows; idle = the mean share of that time a side waited "
                  "for the last one; last = windows a side ended last; price = ms until a card starts + ms an expert it loads, ? = its published copy time; beside = ms this card takes longer for an expert a partner card loads)")
        self.last_line = line
        try:
            self.emit(line)
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        return line
