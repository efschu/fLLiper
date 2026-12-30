# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PEERSKEW: the two 3080 partners PER LAYER against each other (formhp-peerskew-1104).

Why. The window clocks say the two partner cards are nearly equal load ON AVERAGE over a window (FORMHP-CARDLOAD card=peer1
compute_ms 4.13 vs card=peer2 3.98 at bs1); what they never showed is the SKEW WITHIN a layer: the 5090 waits per layer for the
SLOWER partner (``peer_rtt`` = request stored -> BOTH partials in), so a layer where one partner computes 100 us while the other
computes 200 us costs the host the 200 -- perfect balancing per layer would win the 100 us difference. Per round the host pays
``max(a,b) - (a+b)/2 = 1/2 x |a - b|`` per layer, so the upper bound of the gain is ``1/2 x SUM_l mean |a - b|``
(``gapdyn_mean_ms``); ``(max - mittel)`` of the per-layer MEDIANS (``gapsum_med_ms``) is only the gain of a STATIC
redistribution and cancels alternating partners (review 1105 FIX 1). Nothing in-tree could state either, because every
existing line aggregates its per-layer vectors into one med/max over all layers (GRAPHCLOCK ``seat0_us``/``seat1_us``/``skew_us``)
or per-rank medians (PEERGRAPH ``compute_layer_us``). This module only AGGREGATES vectors the clocks already hold -- no new
stamp, no sync in the hot path.

Two producers, one line name (the log joins them like GRAPHCLOCK/PEERGRAPH are joined by ``devtools/formhp_peerrtt_join.py``):

* ``FORMHP-PEERSKEW rank=0`` (host, from the GRAPHCLOCK seat stamps ``legs_from_trace``: request stored -> that partner's partial
  flag seen, per layer per sampled replay, plus the TierCostRecorder's distinct active experts per partner per layer)::

    FORMHP-PEERSKEW rank=0 layers=48 lines=<k> samples_med=<n> seat0_med_us=<48 vals> seat1_med_us=<48 vals>
        seat0_p90_us=<..> seat1_p90_us=<..> absgap_med_us=<|seat1-seat0| per layer ..> absgap_p90_us=<..>
        gapsum_med_ms=<static redistribution, from the medians> gapdyn_mean_ms=<UPPER BOUND, 1/2 x SUM mean|seat1-seat0|>
        gapdyn_p90_ms=<the same on the p90 of |seat1-seat0|> count1_med=<48 vals> count2_med=<48 vals>

  Two different questions, two fields (review formhp-peerskew-1105 FIX 1). ``gapdyn_mean_ms = 1/2 x SUM_l mean|seat1-seat0|``
  is the UPPER BOUND of what balancing the partners can win per round: the host pays ``1/2 x |a-b|`` in EVERY round, the mean
  sums over rounds (expectation of a sum). ``gapsum_med_ms = SUM_l (max - mittel)`` of the per-layer MEDIANS measures a
  STATIC per-layer redistribution only: partners that alternate who is later cancel in the medians
  (``|E a - E b| <= E|a - b|``, Jensen), so gapsum <= gapdyn and gapsum is NOT the bound -- read it as
  "what moving experts between the two cards statically would win".

* ``FORMHP-PEERSKEW rank=<1|2> seat=<s>`` (the peer itself, from its PEERGRAPH trace ``compute`` = copy end -> put start per
  layer per sampled round -- the peer's OWN clock, without the host's flight time)::

    FORMHP-PEERSKEW rank=1 seat=0 layers=48 lines=<k> compute_med_us=<48 vals> compute_p90_us=<48 vals> compute_sum_med_ms=<SUM med>

  The two peer lines join by their timestamps (both peers run the same round cadence); the host line already carries the
  cross-partner terms, the peer lines say whether the arrival skew IS compute or queue/flight.

formhp-roundclock-1107 (N > 2 partners): the trace's second seat word is the LATEST of seats 1..N-1, so the two-seat form cannot say which
later seat binds. With the N-partner endpoint's per-seat seen table (``FLLIPER_FORMHP_SEAT_TRACE``, formhp_graphclock.seat_legs_from_trace)
the host line takes its N-seat form: ``seats=N seat0..seat<N-1>_med_us / _p90_us`` (each seat ALONE), ``seat_sum_med_ms`` (per seat SUM of
its per-layer medians), ``last_share`` (per seat the share of stamped layer samples in which the host waited for THAT seat last),
``seatrest_*`` (the old second word), ``absgap`` = max - min over the seats, ``gapdyn_mean_ms`` = SUM_l mean(max_s - mean_s) (= 1/2 |a-b| for
two). Two partners: no table, the line above byte for byte.

A layer missing from the seat stamps (a tier-skip layer with no entries on one seat) is ``n`` in that layer's slot; the summaries
skip such layers. The deques hold the last :data:`WINDOW_MAX` samples per layer and EMPTY after every emitted line, so consecutive
lines cover disjoint windows. One line per ``FLLIPER_FORMHP_PEERSKEW_LINES`` GRAPHCLOCK / PEERGRAPH lines (default 8: ~1024 decode
rounds, ~64 per-layer samples -> a p90 that is not just the max).

Switch ``FLLIPER_FORMHP_PEERSKEW`` (default on; off = no accumulator, no line). CPU-only cost: one append per
stamped layer per sampled replay + one sort of <=WINDOW_MAX values per layer per line (48 x 256 sorts every ~1024 rounds).

Fremdprojekte: none adopted -- the per-layer vectors are the in-tree seat stamps (formhp-peerrtt-1026 legs) and the in-tree
TierCostRecorder expert counts; this file only keeps their layer alignment over more lines than one med/max line can carry.
"""

from __future__ import annotations

import logging
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

__all__ = ["WINDOW_MAX", "WINDOW_LISTENERS", "subscribe_window", "unsubscribe_window", "LayerSkew", "LayerVec", "pctile", "fmt_vec", "peerskew_from_env", "skewvec_from_env"]

#: samples kept per layer (decode rounds of one skew window are far below this; the bound only caps memory under stamp storms)
WINDOW_MAX = 256


def pctile(xs: Sequence[float], q: float) -> Optional[float]:
    """Nearest-rank percentile (q in 0..1); None for an empty sequence. Pure, no numpy: the instrument runs on the emit path."""
    if not xs:
        return None
    s = sorted(xs)
    idx = min(len(s) - 1, max(0, int(q * len(s) + 0.999999) - 1)) if q < 1.0 else len(s) - 1
    return s[idx]


def fmt_vec(vals: Sequence[Optional[float]], fmt: str = "{:.1f}") -> str:
    """``vals`` comma-joined with ``fmt``; None and NaN render as ``n`` (the layer was never stamped in this window)."""
    return ",".join(("n" if v is None or v != v else fmt.format(v)) for v in vals)


def _q(s: Sequence[float], q: float) -> Optional[float]:
    """Quantile of an ALREADY-sorted list (review 1105 nit: sort each deque once, read med and p90 from it). q=0.5 uses the
    tree's upper-middle convention (``len//2``); q>0.5 the nearest rank; empty -> None."""
    if not s:
        return None
    if q <= 0.5:
        return s[len(s) // 2]
    return s[min(len(s) - 1, int(q * len(s) + 0.999999) - 1)]


def _med(xs: Sequence[float]) -> Optional[float]:
    """Median with the tree's ``_med_max`` convention (``sorted[len//2]``, upper of the two middles for an even count), so this
    line's ``_med`` fields are comparable with the GRAPHCLOCK / PEERGRAPH medians they sit next to."""
    if not xs:
        return None
    return sorted(xs)[len(xs) // 2]


#: formhp-p1v100class-1107: listeners of the N-seat window -- ``fn(meds, info)`` with ``meds`` = per seat the per-layer median arrival (us, None where
#: unstamped) and ``info`` = {"seat_sum_med_ms", "last_share", "samples"} of the line just built. Every LayerSkew calls them (module level, so a consumer
#: needs no handle on the graph clock's instance) and its own ``on_window`` list; no subscriber = no call, the line byte for byte as before.
WINDOW_LISTENERS: List[Any] = []


def subscribe_window(fn: Any) -> None:
    if fn not in WINDOW_LISTENERS:
        WINDOW_LISTENERS.append(fn)


def unsubscribe_window(fn: Any) -> None:
    if fn in WINDOW_LISTENERS:
        WINDOW_LISTENERS.remove(fn)


class LayerSkew:
    """Host side (:class:`flliper.srt.formhp_graphclock.FormhpGraphClock`): per layer, both partners' arrival times
    (``seat0``/``seat1`` of :func:`formhp_graphclock.legs_from_trace`) against each other, med/p90 over the window, plus the
    per-partner active-expert counts of the same layers (TierCostRecorder)."""

    def __init__(self, layers: int, *, rank: int = 0, every_lines: int = 8,
                 emit: Optional[Any] = None) -> None:
        self.layers = int(layers)
        self.rank = int(rank)
        self.every_lines = max(1, int(every_lines))
        self.emit = emit if emit is not None else logger.info
        self._a: List[Deque[float]] = [deque(maxlen=WINDOW_MAX) for _ in range(self.layers)]
        self._b: List[Deque[float]] = [deque(maxlen=WINDOW_MAX) for _ in range(self.layers)]
        self._d: List[Deque[float]] = [deque(maxlen=WINDOW_MAX) for _ in range(self.layers)]  # |seat1 - seat0|
        self._c1: List[Deque[float]] = [deque(maxlen=WINDOW_MAX) for _ in range(self.layers)]
        self._c2: List[Deque[float]] = [deque(maxlen=WINDOW_MAX) for _ in range(self.layers)]
        # formhp-roundclock-1107 (A): EVERY seat per layer from the N-partner endpoint's per-seat table (legs ``seat_n``); None until a
        # record carries it (two partners: never -- the line keeps its two-seat form byte for byte)
        self._sv: Optional[List[List[Deque[float]]]] = None   # [seat][layer]
        self._sp: List[Deque[float]] = []                      # per layer: max_s - mean_s of one sample (what the host loses)
        self._rg: List[Deque[float]] = []                      # per layer: max_s - min_s of one sample
        self._last: List[List[int]] = []                       # [seat][layer]: samples in which this seat answered last
        #: v100-1225 (FORMHP-SEEN-THERE): per layer [samples, samples in which the host waited for the last answer], where the stamps say it: a layer whose answers all lay there has no last seat (their
        #: stamps are one look of the host's), so it counts for none in ``last_share``
        self._w: List[List[int]] = [[0, 0] for _ in range(self.layers)]
        self.lines = 0
        self.emitted = 0
        #: formhp-p1v100class-1107: this instance's window listeners (``fn(meds, info)``, see WINDOW_LISTENERS)
        self.on_window: List[Any] = []

    def _note_wait(self, l: int, waited: bool) -> None:
        self._w[l][0] += 1
        self._w[l][1] += 1 if waited else 0

    def _waited(self) -> str:
        """The line's part of it, '' where no stamp said so. Empties the counts."""
        w, self._w = self._w, [[0, 0] for _ in range(self.layers)]
        n = sum(a for a, _b in w)
        if not n:
            return ""
        return f"waited_share={fmt_vec([b / a if a else None for a, b in w], '{:.2f}')} waited_mean={sum(b for _a, b in w) / n:.2f} "

    def _feed_seats(self, lay: Sequence[int], vals: Sequence[Sequence[Optional[float]]], there: Optional[Sequence[Sequence[Optional[bool]]]] = None) -> None:
        if not lay:
            return
        n = max((len(v) for v in vals), default=0)
        if n <= 0:
            return
        if self._sv is None or len(self._sv) < n:
            old = self._sv or []
            self._sv = old + [[deque(maxlen=WINDOW_MAX) for _ in range(self.layers)] for _ in range(n - len(old))]
            self._last = (self._last or []) + [[0] * self.layers for _ in range(n - len(self._last or []))]
            if not self._sp:
                self._sp = [deque(maxlen=WINDOW_MAX) for _ in range(self.layers)]
                self._rg = [deque(maxlen=WINDOW_MAX) for _ in range(self.layers)]
        for i, (l, vs) in enumerate(zip(lay, vals)):
            if not 0 <= int(l) < self.layers:
                continue
            l = int(l)
            got = [(s_, float(v)) for s_, v in enumerate(vs) if v is not None and v == v]
            for s_, v in got:
                self._sv[s_][l].append(v)
            if there is not None and got:
                self._note_wait(l, not there[i][max(got, key=lambda t: (t[1], -t[0]))[0]])
            if len(got) >= 2:
                xs = [v for _, v in got]
                hi = max(xs)
                self._sp[l].append(hi - sum(xs) / len(xs))
                self._rg[l].append(hi - min(xs))
                last = max(got, key=lambda t: (t[1], -t[0]))[0]  # ties: the lower seat (the v2 rule)
                self._last[last][l] += 1 if there is None or not there[i][last] else 0

    def feed(self, recs: Sequence[Dict[str, Any]], counts: Optional[Tuple[Sequence[float], Sequence[float]]]) -> None:
        """One GRAPHCLOCK line's interval: every sampled replay's layer-aligned seat legs + (optional) the TierCostRecorder's
        per-layer mean active-expert counts of the same interval (peer1, peer2). Never raises on ragged input."""
        for r in recs:
            legs = r.get("legs") or {}
            if legs.get("seat_n_layers"):  # formhp-roundclock-1107: N > 2 partners with the per-seat table
                self._feed_seats(legs.get("seat_n_layers") or [], legs.get("seat_n") or [], legs.get("seat_there"))
            elif legs.get("waited"):
                for l, waited in zip(legs.get("seat_layers") or [], legs["waited"]):
                    if 0 <= l < self.layers:
                        self._note_wait(int(l), bool(waited))
            lay = legs.get("seat_layers") or []
            s0 = legs.get("seat0") or []
            s1 = legs.get("seat1") or []
            for i, l in enumerate(lay):
                if 0 <= l < self.layers and i < len(s0) and i < len(s1):
                    a, b = float(s0[i]), float(s1[i])
                    self._a[l].append(a)
                    self._b[l].append(b)
                    self._d[l].append(abs(b - a))
        if counts is not None:
            c1, c2 = counts
            for l in range(min(self.layers, len(c1), len(c2))):
                v1, v2 = float(c1[l]), float(c2[l])
                if v1 == v1 and v2 == v2:
                    self._c1[l].append(v1)
                    self._c2[l].append(v2)
        self.lines += 1

    @staticmethod
    def _sum_gapsum(med_a: Sequence[Optional[float]], med_b: Sequence[Optional[float]]) -> Tuple[Optional[float], int]:
        tot, n = 0.0, 0
        for a, b in zip(med_a, med_b):
            if a is None or b is None or a != a or b != b:
                continue
            tot += max(a, b) - 0.5 * (a + b)
            n += 1
        return (tot / 1e3 if n else None), n

    def line(self) -> Optional[str]:
        """The window's line, or None when no layer was stamped since the last line. Empties the deques (disjoint windows).
        Each deque is sorted ONCE (review 1105 nit); med = the tree's upper-middle convention, p90 the nearest rank."""
        n = self.lines
        self.lines = 0
        sa = [sorted(d) for d in self._a]
        sb = [sorted(d) for d in self._b]
        sd = [sorted(d) for d in self._d]
        med_a = [_q(s, 0.5) for s in sa]
        med_b = [_q(s, 0.5) for s in sb]
        if not any(v is not None for v in med_a):
            for d in self._a + self._b + self._d + self._c1 + self._c2:
                d.clear()
            self._clear_seats()
            return None
        p90_a = [_q(s, 0.9) for s in sa]
        p90_b = [_q(s, 0.9) for s in sb]
        gap_med, _ = self._sum_gapsum(med_a, med_b)
        # review 1105 FIX 1: the DYNAMIC terms. What the host loses per round is 1/2 x |a - b| per layer, so the upper bound of
        # a per-round balancing is 1/2 x SUM_l mean|seat1-seat0| (mean over the window's rounds -- expectation of a sum = sum of
        # expectations). gapsum_med alone is NOT that bound: partners that ALTERNATE who is later cancel in the medians
        # (|E a - E b| <= E|a - b|, Jensen), exactly the cancellation the signed skew_us field shows one level up.
        dyn = [0.5 * (sum(s) / len(s)) for s in sd if s]
        gap_dyn = (sum(dyn) / 1e3) if dyn else None
        dyn_p90 = [0.5 * _q(s, 0.9) for s in sd if s]
        gap_dyn_p90 = (sum(dyn_p90) / 1e3) if dyn_p90 else None
        samples = int(_med([len(d) for d in self._a if d]) or 0)
        if self._sv is not None and any(d for d in self._sp):  # formhp-roundclock-1107 (A): the N-seat form
            out = self._line_n(n, samples, med_a, med_b, p90_a, p90_b)
            for d in self._a + self._b + self._d + self._c1 + self._c2:
                d.clear()
            self.emitted += 1
            return out
        out = (f"FORMHP-PEERSKEW rank={self.rank} layers={self.layers} lines={n} samples_med={samples} "
               f"seat0_med_us={fmt_vec(med_a)} seat1_med_us={fmt_vec(med_b)} "
               f"seat0_p90_us={fmt_vec(p90_a)} seat1_p90_us={fmt_vec(p90_b)} "
               f"{self._waited()}absgap_med_us={fmt_vec([_q(s, 0.5) for s in sd])} absgap_p90_us={fmt_vec([_q(s, 0.9) for s in sd])} "
               f"gapsum_med_ms={'-' if gap_med is None else f'{gap_med:.3f}'} "
               f"gapdyn_mean_ms={'-' if gap_dyn is None else f'{gap_dyn:.3f}'} "
               f"gapdyn_p90_ms={'-' if gap_dyn_p90 is None else f'{gap_dyn_p90:.3f}'} "
               f"count1_med={fmt_vec([_med(d) for d in self._c1], '{:.2f}')} count2_med={fmt_vec([_med(d) for d in self._c2], '{:.2f}')}"
               " (per layer, med/p90 over the samples of this window; seat<i>_us = request stored -> that partner's partial flag "
               "seen (host clock, both share the request store, so seat1-seat0 is the partners' difference incl. their queues); "
               "gapdyn_mean_ms = 1/2 x SUM_l mean|seat1-seat0| = UPPER BOUND of a per-round balancing gain; gapsum_med_ms = the "
               "gain of a STATIC per-layer redistribution (max - mittel of the per-layer medians, Jensen <= gapdyn -- alternating "
               "partners cancel here, never in gapdyn); count<i> = TierCostRecorder distinct active experts of peer<i> per layer, "
               "mean per GRAPHCLOCK line)")
        for d in self._a + self._b + self._d + self._c1 + self._c2:
            d.clear()
        self._clear_seats()  # review 817a1eca3: per-seat samples without a pair (no spread) must not leak into the next window
        self.emitted += 1
        return out

    def _line_n(self, n: int, samples: int, med_a, med_b, p90_a, p90_b) -> str:
        """formhp-roundclock-1107 (A): the N-seat line. ``seat<k>_med_us`` / ``_p90_us`` = seat k ALONE (per-seat table), ``seatrest_*`` =
        the old second word (the latest of seats 1..N-1), ``seat_sum_med_ms`` = per seat SUM over layers of its medians (the seat's
        request -> partial time per round), ``last_share`` = per seat the share of stamped layer samples in which the host waited for
        THIS seat last (the bottleneck card), ``absgap`` = max - min over the seats, ``gapdyn_mean_ms`` = SUM_l mean(max_s - mean_s) =
        the upper bound of a per-round balancing over N seats (= 1/2 x |a - b| for two), ``gapsum_med_ms`` = SUM_l (max - mean) of the
        per-seat medians (static redistribution). Empties every per-seat deque (disjoint windows). Also feeds FEATURE-EFFECT
        peerskew-seats (metric seat_imbalance_ms = slowest - fastest seat_sum_med_ms)."""
        sv = self._sv or []
        ns = len(sv)
        meds = [[_q(sorted(d), 0.5) for d in sv[k]] for k in range(ns)]
        p90s = [[_q(sorted(d), 0.9) for d in sv[k]] for k in range(ns)]
        sums = [sum(v for v in meds[k] if v is not None) / 1e3 if any(v is not None for v in meds[k]) else None for k in range(ns)]
        tot = [sum(self._last[k]) for k in range(ns)]
        all_last = sum(tot)
        share = [(t / all_last) if all_last else None for t in tot]
        gs, gn = 0.0, 0
        for l in range(self.layers):
            ms = [meds[k][l] for k in range(ns) if meds[k][l] is not None]
            if len(ms) >= 2:
                gs += max(ms) - sum(ms) / len(ms)
                gn += 1
        gap_med = gs / 1e3 if gn else None
        sp = [sorted(d) for d in self._sp]
        rg = [sorted(d) for d in self._rg]
        dyn = [sum(x) / len(x) for x in sp if x]
        gap_dyn = (sum(dyn) / 1e3) if dyn else None
        dyn_p90 = [_q(x, 0.9) for x in sp if x]
        gap_dyn_p90 = (sum(dyn_p90) / 1e3) if dyn_p90 else None
        f3 = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
        seat_fields = " ".join(f"seat{k}_med_us={fmt_vec(meds[k])}" for k in range(ns))
        seat_p90 = " ".join(f"seat{k}_p90_us={fmt_vec(p90s[k])}" for k in range(ns))
        out = (f"FORMHP-PEERSKEW rank={self.rank} layers={self.layers} lines={n} samples_med={samples} seats={ns} "
               f"{seat_fields} {seat_p90} "
               f"seat_sum_med_ms={','.join(f3(v) for v in sums)} "
               f"last_share={','.join('-' if v is None else f'{v:.3f}' for v in share)} last_n={all_last} {self._waited()}"
               f"seatrest_med_us={fmt_vec(med_b)} seatrest_p90_us={fmt_vec(p90_b)} "
               f"absgap_med_us={fmt_vec([_q(x, 0.5) for x in rg])} absgap_p90_us={fmt_vec([_q(x, 0.9) for x in rg])} "
               f"gapsum_med_ms={f3(gap_med)} gapdyn_mean_ms={f3(gap_dyn)} gapdyn_p90_ms={f3(gap_dyn_p90)} "
               f"count1_med={fmt_vec([_med(d) for d in self._c1], '{:.2f}')} count2_med={fmt_vec([_med(d) for d in self._c2], '{:.2f}')}"
               " (per layer, med/p90 over the samples of this window; seat<k>_us = request stored -> seat k's partial flag seen, from the "
               "N-partner endpoint's per-seat table (seat k alone); seatrest = the latest of seats 1..N-1 (the trace's second word); "
               "seat_sum_med_ms = per seat SUM over layers of its medians; last_share = per seat the share of stamped layer samples in "
               "which the host waited for that seat last; absgap = max - min over the seats; gapdyn_mean_ms = SUM_l mean(max_s - mean_s) "
               "= UPPER BOUND of a per-round balancing; gapsum_med_ms = the static redistribution's gain (medians); count<i> = "
               "TierCostRecorder distinct active experts of peer<i> per layer)")
        try:  # FEATURE-EFFECT peerskew-seats: the instrument's own effect line (which seat binds, by how much per round)
            from flliper.srt import feature_effect as _fe

            _fe.register("peerskew-seats", "seat_imbalance_ms", 1.0, 0.0, lower_is_better=True,
                         cost="NP VRAM stores per layer (thread 0) + one [L, 6] D2H per sampled replay (the C++ RUN: per round, "
                              "the ring copy behind every replay)",
                         physics_src="equal_partner_turns_per_round")
            _fe.set_active("peerskew-seats", ns)
            have = [v for v in sums if v is not None]
            if len(have) >= 2:
                _fe.observe("peerskew-seats", max(have) - min(have))
            for k in range(ns):
                if sums[k] is not None:
                    _fe.observe("peerskew-seats", float(sums[k]), key=f"seat{k}_sum_med_ms")
                if share[k] is not None:
                    _fe.observe("peerskew-seats", float(share[k]), key=f"seat{k}_last_share")
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        if WINDOW_LISTENERS or self.on_window:
            info = {"seat_sum_med_ms": sums, "last_share": share, "samples": samples}
            for fn in list(WINDOW_LISTENERS) + list(self.on_window):
                try:
                    fn(meds, info)
                except Exception:  # noqa: BLE001 -- a consumer never breaks the instrument
                    pass
        self._clear_seats()
        return out

    def _clear_seats(self) -> None:
        for k, dq in enumerate(self._sv or []):
            for d in dq:
                d.clear()
            self._last[k] = [0] * self.layers
        for d in self._sp + self._rg:
            d.clear()

    def note_line(self) -> Optional[str]:
        """Called once per GRAPHCLOCK line after :meth:`feed`; builds and emits the line every ``every_lines`` calls."""
        if self.lines % self.every_lines:
            return None
        line = self.line()
        if line is not None:
            try:
                self.emit(line)
            except Exception:  # noqa: BLE001 -- an instrument never breaks the decode loop
                pass
        return line


class LayerVec:
    """Peer side (:class:`flliper.srt.formhp_peer_graph.PeerGraphClock`): this peer's OWN per-layer compute (PEERGRAPH ``compute``
    = copy end -> put start) med/p90 over the window; the cross-partner terms live on the host line."""

    def __init__(self, layers: int, *, rank: int = 0, seat: int = -1, every_lines: int = 8,
                 emit: Optional[Any] = None) -> None:
        self.layers = int(layers)
        self.rank = int(rank)
        self.seat = int(seat)
        self.every_lines = max(1, int(every_lines))
        self.emit = emit if emit is not None else logger.info
        self._v: List[Deque[float]] = [deque(maxlen=WINDOW_MAX) for _ in range(self.layers)]
        self.lines = 0
        self.emitted = 0

    def feed(self, recs: Sequence[Dict[str, Any]], key: str = "compute") -> None:
        """One PEERGRAPH line's sampled rounds: ``recs[i][key]`` is layer-aligned (peer_segments keeps one value per layer)."""
        for r in recs:
            vals = r.get(key) or []
            for l in range(min(self.layers, len(vals))):
                self._v[l].append(float(vals[l]))
        self.lines += 1

    def line(self) -> Optional[str]:
        n = self.lines
        self.lines = 0
        med = [_med(d) for d in self._v]
        if not any(v is not None for v in med):
            for d in self._v:
                d.clear()
            return None
        p90 = [pctile(d, 0.9) for d in self._v]
        tot = sum(v for v in med if v is not None) / 1e3
        samples = int(_med([len(d) for d in self._v if d]) or 0)
        out = (f"FORMHP-PEERSKEW rank={self.rank} seat={self.seat} layers={self.layers} lines={n} samples_med={samples} "
               f"compute_med_us={fmt_vec(med)} compute_p90_us={fmt_vec(p90)} compute_sum_med_ms={tot:.3f} "
               "(per layer, med/p90 over the sampled rounds of this window; compute = the peer's own clock, copy end -> put start; "
               "compute_sum_med_ms = SUM over layers of the per-layer medians = this card's busy expert time per round)")
        for d in self._v:
            d.clear()
        self.emitted += 1
        return out

    def note_line(self) -> Optional[str]:
        if self.lines % self.every_lines:
            return None
        line = self.line()
        if line is not None:
            try:
                self.emit(line)
            except Exception:  # noqa: BLE001 -- an instrument never breaks the serve loop
                pass
        return line


def _skew_every() -> int:
    try:
        from flliper.srt.environ import envs

        return max(1, int(envs.FLLIPER_FORMHP_PEERSKEW_LINES.get()))
    except Exception:  # noqa: BLE001 -- the registry is not importable (bare unit test): the default
        return 8


def _skew_on() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_PEERSKEW.get())
    except Exception:  # noqa: BLE001 -- the registry is not importable (bare unit test): default ON
        return True


def peerskew_from_env(*, layers: int, rank: int = 0, emit: Optional[Any] = None) -> Optional[LayerSkew]:
    """The host accumulator, or None when ``FLLIPER_FORMHP_PEERSKEW`` is off."""
    if not _skew_on():
        return None
    return LayerSkew(layers, rank=rank, every_lines=_skew_every(), emit=emit)


def skewvec_from_env(*, layers: int, rank: int = 0, seat: int = -1, emit: Optional[Any] = None) -> Optional[LayerVec]:
    """A peer's own-clock accumulator, or None when ``FLLIPER_FORMHP_PEERSKEW`` is off."""
    if not _skew_on():
        return None
    return LayerVec(layers, rank=rank, seat=seat, every_lines=_skew_every(), emit=emit)
