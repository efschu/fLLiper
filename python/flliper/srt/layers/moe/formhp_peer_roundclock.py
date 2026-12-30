# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PEER-ROUNDCLOCK: every partner process's own round, in one line format for every kind of card (formhp-roundclock-1107).

Why. Boot 230v5k (5 cards: 5090 host + 2x 3080 + 2x V100, bs6): the host's ``peer_rtt`` was ~20 ms per round, FORMHP-PEERSKEW put seat 0
(3080 A) at 12.9 ms (SUM of the per-layer medians) and "seat 1" at 19.8 ms -- the latest of seats 1..3, i.e. the 3080 B OR one of the V100s.
The V100 peers logged no round time at all, the 3080s only per-layer medians (FORMHP-PEERGRAPH): no line could say which card's OWN work
(expert pass, put) and which card's WAIT made the 20 ms. This module is that line, the same for every partner (generic per seat, no card
name in the logic):

    FORMHP-PEER-ROUNDCLOCK rank=<r> seat=<s> kind=<card> kernel=<expert kernel> rounds=<n> rows_p50=<..> rows_max=<..>
        replay_ms=<p50>/<p90> wait_ms=<p50>/<p90> idle_ms=<p50>/<p90> compute_ms=<p50>/<p90> put_ms=<p50>/<p90> span_ms=<p50>/<p90>
        trace_n=<sampled rounds> trace_invalid=<k> (legend)

* ``replay_ms`` -- EVERY round, the peer's host clock: round launched -> round done (the V100: graph replay -> its event; the 3080: the
  PEERGRAPH ``wall`` of the round). Includes the wait for the host's requests.
* from the peer kernels' ``%globaltimer`` trace (``FORMHP_TRACE_*`` of formhp_door_protocol.h, sampled rounds only -- the same stamps
  FORMHP-PEERGRAPH reads, ``formhp_peer_graph.peer_segments``; restated here because the V100 peer cannot import flliper, the test pins
  both): ``wait_ms`` = SUM over layers 1..L-1 of the request spin (WAIT_OK - WAIT_ENTER: the host's turn inside the round), ``idle_ms`` =
  layer 0's spin (the gap between two rounds), ``compute_ms`` = SUM (STORE_ENTER - COPY_END: the card's expert pass), ``put_ms`` = SUM
  (REQ_STORED - STORE_ENTER: the partial put incl. fence / read-back / flag), ``span_ms`` = layer 0 WAIT_OK -> last layer REQ_STORED.

The card that binds the host's round is the one whose ``compute_ms + put_ms`` is largest at the same ``rows`` (its ``wait_ms`` is then the
smallest): join with the host's FORMHP-PEERSKEW ``seat_sum_med_ms`` / ``last_share`` (formhp-roundclock-1107 (A)).

Cost on the round path: per round two clock reads and three list appends (< 5 us); per sampled round (every ``TRACE_EVERY``-th) one
[L, 8] int64 sum in Python (~50 us, after the round's event -- the peer waits there anyway); per line (every ``FLLIPER_FORMHP_PEER_ROUNDCLOCK``
rounds, default 256) a sort of <= 256 values per field. No device sync beyond the round's own event.

Plus one FEATURE-EFFECT-format line per emitted window (the V100 peer has no flliper feature_effect -- the same text format):
``FEATURE-EFFECT name=peer-roundclock rank=<r> seat=<s> active=1 metric=card_ms p50=<compute+put> ...`` -- metric = this card's own work per
round (compute + put, ms), target = the round's host budget share (none known on the peer: the verdict is the finding ``MEASURED``).

Stdlib only (imported by formhp_v100_peer.py and formhp_peer_graph.py alike: one module).

tuisignal-1109: ``cardload_card`` set (the V100 peer sets ``peer<seat+1>``) -> every window also writes ONE
``FORMHP-CARDLOAD card=peer3 rank=3 period_ms=.. busy_pct=.. spin_pct=.. outside_pct=.. compute_ms=.. xfer_ms=.. spin_ms=.. outside_ms=..`` line in the
SAME format as formhp_cardload.format_line (the server TUI's parser reads it unchanged) -- the real compute time of the peer graph as a share of the wall
clock, because nvidia-smi shows a V100 at 100 % (the spin kernels are resident). busy = compute + put (p50 of the sampled rounds' trace), period = the
window's wall time per round (flush to flush, via the clock already held; a window whose per-round wall exceeds 4x the replay p50 was a decode pause and
counts with its replay p50), outside = period - replay p50, spin = the rest. No new clock read per round, no stamp: one clock read per window.

Fremdprojekte: none adopted -- the stamps are the in-tree peer kernels' trace slots, the percentile is the tree's nearest-rank rule.
"""

from __future__ import annotations

import os
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

MARK = "FORMHP-PEER-ROUNDCLOCK"
ENV = "FLLIPER_FORMHP_PEER_ROUNDCLOCK"
DEFAULT_EVERY = 256
#: sampled rounds (device trace) every this many rounds
TRACE_EVERY = 16
#: ``FORMHP_TRACE_*`` of formhp_door_protocol.h (pinned against the header by the test)
STORE_ENTER, REQ_STORED, WAIT_ENTER, WAIT_OK, COPY_END = 0, 1, 2, 3, 4
TRACE_STRIDE = 8
FIELDS = ("replay", "wait", "idle", "compute", "put", "span")
#: formhp-v100-launches-1107: microseconds per kernel start on the V100 (measured by another seat): starts x this = the launch floor of a layer
US_PER_START = 7.4


def every_from_env(default: int = DEFAULT_EVERY) -> int:
    """``FLLIPER_FORMHP_PEER_ROUNDCLOCK`` (rounds per line, default 256; 0 = off). Read from the process env (the V100 peer has no registry;
    the flliper registry entry has the same name and default)."""
    raw = os.environ.get(ENV, "")
    try:
        return max(0, int(raw)) if raw.strip() else int(default)
    except ValueError:
        return int(default)


def pct(xs: Sequence[float], q: float) -> Optional[float]:
    """Nearest-rank percentile (the tree's rule); None for an empty sequence."""
    if not xs:
        return None
    s = sorted(xs)
    if q <= 0.5:
        return s[len(s) // 2]
    return s[min(len(s) - 1, int(q * len(s) + 0.999999) - 1)]


class PassSplit:
    """FORMHP-V100-ROUND: the peer's round time split by 'a stage pass runs beside the round loop' (on) or not (off). O(1) per round: ``note`` appends one float taken from
    stamps the loop already has (t_launch .. t_done) -- no sync, no clock read of its own. ``lines`` turns the collected rounds into one line per state and CLEARS them
    (called at a pass end / the loop's end, never inside a round)."""

    def __init__(self, cap: int = 4096):
        from collections import deque

        self._t = {True: deque(maxlen=int(cap)), False: deque(maxlen=int(cap))}

    def note(self, pass_on: bool, ms: float) -> None:
        self._t[bool(pass_on)].append(float(ms))

    def lines(self, rank: int, episode: Optional[int] = None) -> List[str]:
        out: List[str] = []
        for on in (True, False):
            xs = list(self._t[on])
            self._t[on].clear()
            if not xs:
                continue
            out.append("FORMHP-V100-ROUND rank=%d episode=%s pass=%s n=%d p50_ms=%.3f p90_ms=%.3f max_ms=%.3f" % (
                int(rank), "-" if episode is None else int(episode), "on" if on else "off", len(xs), pct(xs, 0.5), pct(xs, 0.9), max(xs)))
        return out


def trace_terms(trace: Any, layers: int) -> Optional[Dict[str, float]]:
    """The round's sums (ms) from the peer kernels' stamps ``trace`` ([L, 8] rows, nested lists or anything with ``tolist``), or None when
    the sample is not one complete ordered round (a zero stamp, a stamp running backwards -- an aborted / declined round)."""
    T = trace.tolist() if hasattr(trace, "tolist") else trace
    if layers <= 0 or len(T) < layers:
        return None
    acc = {"wait": 0, "idle": 0, "compute": 0, "put": 0}
    prev = None
    for l in range(layers):
        row = T[l]
        we, wo, ce, se, rs = (int(row[WAIT_ENTER]), int(row[WAIT_OK]), int(row[COPY_END]), int(row[STORE_ENTER]), int(row[REQ_STORED]))
        if min(we, wo, ce, se, rs) <= 0 or not (we <= wo <= ce <= se <= rs):
            return None
        if prev is not None and wo < prev:
            return None
        acc["idle" if l == 0 else "wait"] += wo - we
        acc["compute"] += se - ce
        acc["put"] += rs - se
        prev = rs
    out = {k: v / 1e6 for k, v in acc.items()}
    out["span"] = (int(T[layers - 1][REQ_STORED]) - int(T[0][WAIT_OK])) / 1e6
    return out


class RoundClock:
    """Per-partner accumulator. ``note_round`` every round (host clock), ``note_trace`` on a sampled round (device stamps); a line every
    ``every`` rounds through ``emit`` (default: print to stderr-free stdout of the caller's choice)."""

    def __init__(self, *, rank: int, seat: int, kind: str, every: int = DEFAULT_EVERY, layers: int = 0,
                 emit: Optional[Callable[[str], None]] = None, clock: Callable[[], float] = time.perf_counter, kernel: str = "-") -> None:
        self.rank, self.seat, self.kind, self.kernel = int(rank), int(seat), str(kind), str(kernel)
        self.every = max(1, int(every))
        self.layers = int(layers)
        self.emit = emit if emit is not None else (lambda s: print(s, flush=True))
        self.clock = clock
        self._v: Dict[str, List[float]] = {k: [] for k in FIELDS}
        self._rows: List[int] = []
        self.rounds = 0
        self.trace_n = 0
        self.trace_invalid = 0
        self.lines = 0
        self._said = False
        #: tuisignal-1109: the card name of the CARDLOAD line this clock also writes per window ("peer3"); None = no CARDLOAD line (the 3080 writes its own)
        self.cardload_card: Optional[str] = None
        self._t_prev = clock()      # the previous window's end (one clock read per WINDOW, not per round)
        #: formhp-v100-formats-1107 (§3b Nutzenmass): optional ``rows_p50 -> HBM-floor ms of this card's expert pass`` (formhp_v100_forms.physics_floor_ms)
        #: and a short label of how it is derived; None = the line as before (target=- physics=- verdict MEASURED)
        self.physics_fn: Optional[Callable[[int], Optional[float]]] = None
        self.physics_src = "-"
        #: formhp-v100-launches-1107: optional ``rows_p50 -> kernel starts per layer of the expert pass`` and the target (us per layer) printed with the
        #: measured ``us_per_layer`` (compute_ms p50 / layers) on the FE line; None = the line as before
        self.starts_fn: Optional[Callable[[int], Optional[int]]] = None
        self.us_target = "-"
        #: optional ``rows_p50 -> MEASURED us per layer of this mode at that bucket`` (a string, None = nothing measured there): the reference beside the live number
        self.ref_us_fn: Optional[Callable[[int], Optional[str]]] = None
        #: formhp-v100eager-1109: optional ``() -> "k=v k=v"`` appended LAST to the FEATURE-EFFECT line (the V100 peer's eager-round counters by
        #: cause); None = the line as before. Called at the flush only (a window edge), never on the round path.
        self.extra_fn: Optional[Callable[[], str]] = None

    def sample_due(self, round_no: int) -> bool:
        """True on the rounds whose device trace is read (every TRACE_EVERY-th protocol round)."""
        return int(round_no) % TRACE_EVERY == 0

    def note_round(self, rows: int, replay_ms: Optional[float]) -> Optional[str]:
        self.rounds += 1
        self._rows.append(int(rows))
        if replay_ms is not None and replay_ms == replay_ms:
            self._v["replay"].append(float(replay_ms))
        if self.rounds % self.every == 0:
            return self.flush()
        return None

    def note_trace(self, trace: Any, layers: Optional[int] = None) -> Optional[Dict[str, float]]:
        t = trace_terms(trace, int(layers if layers is not None else self.layers))
        if t is None:
            self.trace_invalid += 1
            return None
        self.trace_n += 1
        for k in ("wait", "idle", "compute", "put", "span"):
            self._v[k].append(t[k])
        return t

    def note_terms(self, terms: Dict[str, float]) -> None:
        """A sampled round whose sums someone else computed (the 3080: from PEERGRAPH's ``peer_segments``)."""
        self.trace_n += 1
        for k in ("wait", "idle", "compute", "put", "span"):
            v = terms.get(k)
            if v is not None:
                self._v[k].append(float(v))

    def on_line(self, where: str) -> str:
        return (f"{MARK} ON rank={self.rank} seat={self.seat} kind={self.kind} kernel={self.kernel} ({where}): one line every {self.every} rounds -- replay_ms every "
                f"round (host clock), wait / idle / compute / put / span ms from the peer kernels' trace every {TRACE_EVERY}th round; "
                f"FEATURE-EFFECT name=peer-roundclock metric=card_ms (compute + put per round) ({ENV}=0 = off)")

    def flush(self) -> Optional[str]:
        if not self._rows:
            return None
        f = lambda k: "-" if not self._v[k] else f"{pct(self._v[k], 0.5):.2f}/{pct(self._v[k], 0.9):.2f}"  # noqa: E731
        rows = sorted(self._rows)
        n = len(rows)
        line = (f"{MARK} rank={self.rank} seat={self.seat} kind={self.kind} kernel={self.kernel} rounds={n} rows_p50={rows[n // 2]} rows_max={rows[-1]} "
                + " ".join(f"{k}_ms={f(k)}" for k in FIELDS)
                + f" trace_n={self.trace_n} trace_invalid={self.trace_invalid} (p50/p90 per round; replay = round launched -> done on the "
                "peer's host clock, every round; from the peer kernels' stamps on the sampled rounds: wait = SUM request spin of layers "
                "1..L-1 (the host's turn), idle = layer 0's spin (between rounds), compute = SUM copy end -> put start (this card's expert "
                "pass), put = SUM put kernel, span = layer 0 request seen -> last partial flag)")
        card = [c + p for c, p in zip(self._v["compute"], self._v["put"])]
        g = lambda xs, q: "-" if not xs else "%.3f" % pct(xs, q)  # noqa: E731
        floor = None
        if self.physics_fn is not None and card:
            try:
                floor = self.physics_fn(rows[n // 2])
            except Exception:  # noqa: BLE001 -- an instrument never breaks the serve loop
                floor = None
        if floor is not None and floor > 0 and card:
            ratio = pct(card, 0.5) / floor
            verdict, why = ("AT_PHYSICS" if ratio <= 1.3 else "IMPL_GAP"), "card_ms_p50_is_x%.2f_of_the_hbm_floor_at_rows_p50" % ratio
            tgt, phy = "%.3f" % floor, self.physics_src.replace(" ", "_")
        else:
            verdict, why = ("MEASURED" if card else "NO_DATA"), ("this_card_own_work_per_round_compute_plus_put" if card else "no_sampled_round")
            tgt, phy = "-", "-"
        starts = us_layer = "-"
        if self.starts_fn is not None:
            try:
                st = self.starts_fn(rows[n // 2])
                starts = "-" if st is None else str(int(st))
            except Exception:  # noqa: BLE001 -- an instrument never breaks the serve loop
                starts = "-"
        if self._v["compute"] and self.layers > 0:
            us_layer = "%.1f" % (pct(self._v["compute"], 0.5) * 1000.0 / self.layers)
        fe = ("FEATURE-EFFECT name=peer-roundclock rank=%d seat=%d kind=%s kernel=%s active=1 metric=card_ms p50=%s p90=%s max=%s n=%d target=%s "
              "physics=%s cost=two_clock_reads_per_round verdict=%s why=%s wait_p50_ms=%s rows_p50=%d"
              % (self.rank, self.seat, self.kind, self.kernel, g(card, 0.5), g(card, 0.9), ("%.3f" % max(card)) if card else "-", len(card),
                 tgt, phy, verdict, why, g(self._v["wait"], 0.5), rows[n // 2]))
        if self.starts_fn is not None:  # appended LAST: a reader of the old fields is unaffected
            floor = "-" if starts == "-" else "%.0f" % (int(starts) * US_PER_START)
            ref = "-"
            if self.ref_us_fn is not None:
                try:
                    ref = self.ref_us_fn(rows[n // 2]) or "-"
                except Exception:  # noqa: BLE001 -- an instrument never breaks the serve loop
                    ref = "-"
            fe += (" starts_per_layer=%s us_per_layer=%s target_us_per_layer=%s start_floor_us_per_layer=%s ref_us_per_layer=%s"
                   % (starts, us_layer, self.us_target, floor, ref))
        cl = None
        t_now = self.clock()
        dt_s, self._t_prev = t_now - self._t_prev, t_now
        if self.cardload_card and card and self._v["replay"]:
            try:
                # busy = p50(compute + put) per sampled round -- the same number as the FEATURE-EFFECT line's card_ms p50
                cl = cardload_line(self.cardload_card, self.rank, n, dt_s * 1e3, pct(self._v["replay"], 0.5), pct(self._v["compute"], 0.5),
                                   pct(self._v["put"], 0.5), busy_ms=pct(card, 0.5))
            except Exception:  # noqa: BLE001 -- an instrument never breaks the serve loop
                cl = None
        if self.extra_fn is not None:  # appended LAST: a reader of the old fields is unaffected
            try:
                extra = self.extra_fn()
            except Exception:  # noqa: BLE001 -- an instrument never breaks the serve loop
                extra = ""
            if extra:
                fe += " " + extra
        for k in self._v:
            self._v[k] = []
        self._rows = []
        self.trace_n = 0
        self.trace_invalid = 0
        self.lines += 1
        try:
            self.emit(line)
            self.emit(fe)
            if cl is not None:
                self.emit(cl)
        except Exception:  # noqa: BLE001 -- an instrument never breaks the serve loop
            pass
        return line


PAUSE_FACTOR = 4.0   # formhp_cardload.PAUSE_FACTOR: a per-round wall beyond this multiple of the replay p50 is a decode pause, not a round period


def cardload_line(card: str, rank: int, rounds: int, window_ms: float, replay_ms: float, compute_ms: float, put_ms: float, busy_ms: Optional[float] = None) -> str:
    """tuisignal-1109: the FORMHP-CARDLOAD line of a partner that cannot import flliper (same key order / number formats as
    ``formhp_cardload.format_line``). ``window_ms`` = wall time of the ``rounds`` rounds just flushed; ``replay_ms`` = p50 round (launch -> done);
    ``compute_ms`` / ``put_ms`` = p50 of the sampled rounds' trace (the card's own expert pass / partial put)."""
    per_round = window_ms / rounds if rounds > 0 else 0.0
    period = per_round if replay_ms <= per_round <= PAUSE_FACTOR * replay_ms else replay_ms
    if period <= 0:
        raise ValueError("no round time")
    busy_ms = min(compute_ms + put_ms if busy_ms is None else busy_ms, replay_ms)
    outside_ms = max(period - replay_ms, 0.0)
    busy_pct = 100.0 * busy_ms / period
    outside_pct = 100.0 * outside_ms / period
    spin_ms_ = max(period - busy_ms - outside_ms, 0.0)
    spin_pct = 100.0 * spin_ms_ / period
    return ("FORMHP-CARDLOAD card=%s rank=%d period_ms=%.2f busy_pct=%.0f spin_pct=%.0f outside_pct=%.0f compute_ms=%.2f xfer_ms=%.2f spin_ms=%.2f "
            "outside_ms=%.2f (partner process: busy = compute + put p50 of the sampled rounds' kernel trace, period = wall per round of this window "
            "or the replay p50 after a pause, outside = period - replay p50, spin = the rest; the card's nvidia-smi 100 %% is its resident spin kernel)"
            % (card, int(rank), period, busy_pct, spin_pct, outside_pct, compute_ms, put_ms, spin_ms_, outside_ms))


def card_kind(device_name: Any) -> str:
    """The card as the line's ``kind`` (review 817a1eca3: the card, not its kernel): the device name without vendor words, lower case, no
    spaces -- "NVIDIA GeForce RTX 3080" -> "rtx3080", "Tesla V100-PCIE-16GB" -> "v100-pcie-16gb"; "" / None -> "cpu"."""
    n = str(device_name or "").strip().lower()
    if not n:
        return "cpu"
    for w in ("nvidia", "geforce", "tesla", "quadro"):
        n = n.replace(w, " ")
    return "".join(n.split()) or "cpu"


def from_env(*, rank: int, seat: int, kind: str, layers: int, emit: Optional[Callable[[str], None]] = None,
             kernel: str = "-") -> Optional[RoundClock]:
    """The accumulator, or None when ``FLLIPER_FORMHP_PEER_ROUNDCLOCK`` is 0. ``kind`` = the card (:func:`card_kind`), ``kernel`` = its expert
    kernel (an own field)."""
    every = every_from_env()
    if every <= 0:
        return None
    return RoundClock(rank=rank, seat=seat, kind=kind, every=every, layers=layers, emit=emit, kernel=kernel)
