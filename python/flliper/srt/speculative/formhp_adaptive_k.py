# SPDX-License-Identifier: Apache-2.0
"""FORMHP-ADAPTIVE-K: how many of the DFlash block's 8 rows each seat VERIFIES this window (formhp-adaptk-1028).

WHY. Form B bs6 is card-bound (meas169 F169b6: span 39.0 ms of a 40.5 ms window; dense 11.2, host_tier 9.4, peer_wait 9.6,
door_wait 4.0, 145 cold lookups a window) and verifies 6 x 8 = 48 rows a window for ~2.8 committed tokens a seat. Every row
routes to top_k experts; the MoE phase (host Marlin, peers, CPU door) grows with the DISTINCT experts the window's rows touch,
not with the useful tokens. Basalt verifies ~2-3 rows a window and picks that number per step by a cost model.

WHAT. The draft still proposes the full block (8 rows: the anchor + 7 drafts). Per window and
seat this module picks a verify WIDTH w in 1..8 (w = anchor + w-1 drafts); rows >= w are masked out of the MoE (no expert, no
cold lookup, no peer row -- see ``formhp_verify_rowmask``) and the accept stops at w-1 drafts. The committed output is exactly
spec decoding with a block of w (greedy: the target's argmax over rows < w, which are computed exactly as before because
attention / GDN are causal and the MoE is per row).

The choice is Basalt's ``Controller::choose`` (``src/spec/controller.cpp:36-56``, MIT, Copyright (c) 2026 Jesus Gulfo) lifted
from one sequence to the batch (SmartSpec/TurboSpec goodput, arXiv 2406.14066; TETRIS-style row allocation, arXiv 2502.15197):

    maximise   sum_s E_s(w_s) / T(N),   N = sum_s w_s
    E_s(w)     = 1 + sum_{i < w-1} prod_{j <= i} p_s[j]     (Basalt ``Controller::expected``: the verify always commits one)
    T(N)       = a_bs + b_bs * U(N),  U(N) = 1 - (1 - top_k/E)^N   (the WINDOW PERIOD of bs seats verifying N rows)

* E_s(w) is concave in w (each further row's gain is a survival product <= the previous one), so for a fixed N the best
  allocation takes the N - bs largest survival products over all seats (greedy marginal allocation is exact). The outer loop
  scans N = bs..8 bs and keeps the best rate; like Basalt's ``min_gain`` it keeps the incumbent (full width) unless the best
  beats it by ``min_gain``.
* p_s[j] -- conditional acceptance of draft position j -- is Basalt's ``Controller::observe`` EMA (``controller.cpp:58-73``)
  including its tail pull (a window that accepted everything it verified pulls the untested positions toward the deepest
  observed rate, else a narrow width could never grow back). One global model (seeded 0.86, Basalt's prior) and one per seat
  (request), seeded from the global model when the request first decodes.
* U(N) is the expected distinct-expert fraction of N rows (MoESD, arXiv 2505.19645: E (1 - (1 - k/E)^N)); Basalt's
  ``CostModel::step_ms`` carries the same term as ``distinct_ratio``. a_bs / b_bs are fitted ONLINE by exponentially weighted
  least squares from the measured WINDOW PERIOD (verify launch to the next verify launch, attributed to the earlier window's
  rows: the next round waits for that window's device work) -- the objective is committed tokens per wall ms, so a host-bound
  shape (bs1: period 18.1 ms > verify span 14.9 ms) whose period does not shrink with the rows fits b ~ 0 and keeps full width.
  The verify's own device span (CUDA event pair around the verify launch, ``query()`` later, no sync) is fitted the same way
  for the log line only.
* The lesson of ``adaptive_chain.py`` (27B A/B 2026-09-20: a regulator that measures its incumbent and ASSUMES its
  alternatives keeps its incumbent) and Basalt's ``draft_policy.cpp`` probes: until a bs has spans at two different N the
  controller probes (every ``PROBE_EVERY``-th window a narrow width), and it re-measures full width every ``FULL_EVERY``-th
  window, so both ends of the fit stay measured.

Rank uniformity: the choice reads host-only state. It is used only where the host is a world of one (Form B after the peer
detach); anywhere else the controller stays at full width (``enabled=False``) -- a rank-local width would mask different rows
on different ranks.

Fremdprojekte: Basalt controller.cpp / draft_policy.cpp (MIT) -- adopted: choose/expected/observe and the probe idea, ported
line by line where they map; SmartSpec goodput (paper) -- adopted as the batch objective; TETRIS (paper) -- greedy row
allocation across sequences; MoESD (paper) -- U(N) prior shape; vLLM dynamic SD #32374 (Apache-2.0) -- same mechanism (trim the
verified draft tokens, draft unchanged) but a hand table per bs, not adopted; SGLang adaptive (#21599/#24055, in-tree as
adaptive_spec_params.py) and adaptive_chain.py -- EAGLE chain length (draft steps), one k per batch, no expert term: not
applicable to a fixed 8-token DFlash block; SpecDec++/DISCO/BanditSpec/EAGLE-2 -- trained head / bs=1 / bandit / tree: not
adopted.
"""

from __future__ import annotations

import collections
import logging
import math
import os
from collections import deque
from typing import Any, Deque, Dict, Hashable, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

#: Basalt's MTP acceptance prior (controller.cpp:21: ``mtp_p_.fill(0.86)``) -- optimistic on purpose: the controller starts
#: wide and narrows only on evidence.
PRIOR_ACCEPT = 0.86
#: Basalt's default EMA (controller.hpp: ``ema = 0.05``) for the global model; a seat learns faster (one request).
EMA_GLOBAL = 0.05
EMA_SEAT = 0.12
#: Basalt's ``min_gain`` is 5 % against plain decoding; the incumbent here is full width (the measured path).
MIN_GAIN = 0.03
#: probe cadence (Basalt draft_policy: each unmeasured size is probed): a narrow probe while a bs has no fit, and full width
#: every FULL_EVERY-th window so the incumbent end of the fit never goes stale.
PROBE_EVERY = 8
#: §61: the idle-gap filter of the window period -- x times the EWMA / the floor, the accepted periods kept per bs, and the least needed before the floor is used
PERIOD_GAP_X = 4.0
PERIOD_FLOOR_KEEP = 256
PERIOD_FLOOR_MIN = 16
FULL_EVERY = 32
#: the probe width per seat (Basalt fahrt ~2-3 Zeilen je Fenster; 3 = anchor + 2 drafts).
PROBE_WIDTH = 3
#: spans needed per bs before the fit is used, and at least two N values apart by this many rows.
MIN_SPANS = 6
MIN_N_SPREAD = 4
#: forgetting factor of the weighted least squares (half-life ~ 34 spans).
FORGET = 0.98
#: one log line every LINE_EVERY windows.
LINE_EVERY = 256
#: §51 (230dw bs6: the window fit learned only from the rare eager Python windows, 44.7+127.9U -> optimum w~6, the controller ran w 2-4;
#: the card's own round time 38+60U -> full width ~290 vs ~245 tok/s): the RUN rounds' card time (§45 stamps: end - begin of the round,
#: frozen widths for the whole RUN) is the cost model of the widths a RUN verifies. Many samples per RUN (13-20 rounds) -> a slower
#: forgetting than the window fit (half-life ~140 rounds ~ 8 RUNs), one card line every CARD_LINE_EVERY RUN rounds.
FORGET_CARD = 0.995
CARD_LINE_EVERY = 512
#: §51 RUN-start cadence (the window cadence FULL_EVERY / PROBE_EVERY at RUN scale; full width every FLLIPER_FORMHP_AK_RUN_FULL_EVERY-th
#: start lives in the runtime): a narrow probe RUN at every RUN_PROBE_EVERY-th start while the narrow end is unmeasured, and every second
#: start while the bs has no card fit yet -- the card fit needs two widths MIN_N_SPREAD rows apart.
RUN_PROBE_EVERY = 8
#: §51 seat models (EMA 0.12 over ONE request, a handful of windows): a seat's p is shrunk toward the global model by its evidence,
#: p_eff = (n p_seat + K p_glob) / (n + K), n = windows that tested that position on this seat. A few unlucky windows of a new seat
#: (or the 1-2 windows a narrowed seat still tests) no longer cut its width below the batch's tok/s optimum; a seat whose low
#: acceptance is real keeps it after ~K tests. FLLIPER_FORMHP_AK_SEAT_SHRINK (0 = the plain seat model as before).
SEAT_SHRINK = 16.0


def survival(p: Sequence[float], drafts: int) -> List[float]:
    """prod_{j <= i} p[j] for i < drafts: the probability that drafts 1..i+1 are all accepted (= the gain of row i+2)."""
    out: List[float] = []
    run = 1.0
    for i in range(int(drafts)):
        run *= float(p[i])
        out.append(run)
    return out


def expected_tokens(p: Sequence[float], width: int) -> float:
    """Basalt ``Controller::expected`` (controller.cpp:27-34): committed tokens of a window verifying ``width`` rows
    (``width - 1`` drafts); the verify always commits one."""
    e = 1.0
    run = 1.0
    for i in range(max(0, int(width) - 1)):
        run *= float(p[i])
        e += run
    return e


class PositionAccept:
    """Per draft position conditional acceptance, Basalt ``Controller::observe`` (controller.cpp:58-73)."""

    __slots__ = ("p", "ema", "n")

    def __init__(self, drafts: int, prior: float = PRIOR_ACCEPT, ema: float = EMA_GLOBAL,
                 p: Optional[Sequence[float]] = None):
        self.p: List[float] = [float(x) for x in p] if p is not None else [float(prior)] * int(drafts)
        self.ema = float(ema)
        self.n: List[int] = [0] * len(self.p)  # §51: windows that tested each position (the seat shrink's evidence)

    def copy(self, ema: Optional[float] = None) -> "PositionAccept":
        return PositionAccept(len(self.p), ema=self.ema if ema is None else ema, p=self.p)

    def observe(self, width: int, correct: int) -> None:
        k = min(max(int(width) - 1, 0), len(self.p))  # drafts verified this window
        if k <= 0:
            return  # Basalt: nothing drafted -> nothing learned
        accepted = min(max(int(correct), 0), k)
        # positions 0..accepted-1 were accepted given their prefix; position `accepted` (if verified) was rejected
        seen = min(k, accepted + 1)
        for i in range(seen):
            hit = 1.0 if i < accepted else 0.0
            self.p[i] += self.ema * (hit - self.p[i])
            self.n[i] += 1
        # everything verified was accepted: pull the untested positions toward the deepest observed rate
        if accepted == k and k < len(self.p):
            for i in range(k, len(self.p)):
                self.p[i] += self.ema * (self.p[k - 1] - self.p[i])


def distinct_fraction(n: int, q: float) -> float:
    """U(N) = 1 - (1 - q)^N, q = top_k / num_experts (MoESD): the expected share of all experts N rows touch."""
    if q <= 0.0:
        return float(n)
    return 1.0 - (1.0 - q) ** max(0, int(n))


class SpanFit:
    """span(N) = a + b U(N), exponentially weighted least squares over the verify spans of ONE bs."""

    __slots__ = ("q", "forget", "sw", "su", "suu", "sy", "suy", "count", "recent")

    def __init__(self, q: float, forget: float = FORGET):
        self.q = float(q)
        self.forget = float(forget)
        self.sw = self.su = self.suu = self.sy = self.suy = 0.0
        self.count = 0
        #: §61 (review s48-s50 M2): the N of the samples inside this fit's own memory (1 / (1 - forget) of them). The narrowest / widest N used to be
        #: lifetime extremes: ONE narrow sample set ``n_min`` for ever, the probe branches (``fit.n_min > bs * PROBE_WIDTH``) never ran again and a
        #: slope clamped to 0 ended in a frozen full-width fixed point (live 230dy: fit bs6 65.6+0.0U -> 123.6+0.0U, probe=35 -> 5 per 256 windows)
        self.recent: Deque[int] = collections.deque(maxlen=max(2, int(round(1.0 / max(1e-9, 1.0 - self.forget)))))

    @property
    def n_min(self) -> Optional[int]:
        return min(self.recent) if self.recent else None

    @property
    def n_max(self) -> Optional[int]:
        return max(self.recent) if self.recent else None

    def observe(self, n: int, ms: float) -> None:
        if not (ms > 0.0) or math.isinf(ms):
            return
        f = self.forget
        u = distinct_fraction(n, self.q)
        self.sw = f * self.sw + 1.0
        self.su = f * self.su + u
        self.suu = f * self.suu + u * u
        self.sy = f * self.sy + ms
        self.suy = f * self.suy + u * ms
        self.count += 1
        self.recent.append(int(n))

    def ready(self) -> bool:
        return (
            self.count >= MIN_SPANS
            and self.n_min is not None
            and self.n_max is not None
            and self.n_max - self.n_min >= MIN_N_SPREAD
        )

    def coef(self) -> Optional[Tuple[float, float]]:
        """(a, b), or None while the fit is not identifiable. b < 0 (noise: cost falling with rows) is clamped to 0,
        which makes every width cost the same and the choice full width."""
        if not self.ready():
            return None
        mu = self.su / self.sw
        var = self.suu / self.sw - mu * mu
        if var <= 1e-12:
            return None
        cov = self.suy / self.sw - mu * (self.sy / self.sw)
        b = max(0.0, cov / var)
        a = self.sy / self.sw - b * mu
        return a, b

    def mean(self) -> Optional[float]:
        return self.sy / self.sw if self.sw > 0.0 else None

    def u_mean(self) -> Optional[float]:
        return self.su / self.sw if self.sw > 0.0 else None

    def predict(self, n: int) -> Optional[float]:
        c = self.coef()
        if c is None:
            return None
        return c[0] + c[1] * distinct_fraction(n, self.q)


def allocate(seat_p: Sequence[Sequence[float]], block: int, cost, min_gain: float = MIN_GAIN
             ) -> Tuple[List[int], float, float]:
    """The batch choice: widths per seat, their expected tokens (sum over seats) and the expected rate.

    ``cost(N)`` -> window ms for N verified rows (None: unknown -> full width). Greedy marginal allocation: every seat starts
    at width 1 (the bonus), each further row goes to the largest remaining survival product; per seat the products are
    non-increasing, so taking the global top-(N - bs) is the exact optimum for that N."""
    bs = len(seat_p)
    drafts = int(block) - 1
    full = [int(block)] * bs
    if bs == 0:
        return full, 0.0, 0.0
    gains: List[Tuple[float, int, int]] = []
    for s, p in enumerate(seat_p):
        for i, g in enumerate(survival(p, drafts)):
            gains.append((-g, i, s))
    gains.sort()
    e_full = bs + sum(-g for g, _, _ in gains)
    t_full = cost(bs * int(block))
    if t_full is None or not (t_full > 0.0):
        return full, e_full, 0.0
    rate_full = e_full / t_full
    best_n, best_rate, best_e = bs * int(block), rate_full, e_full
    e = float(bs)
    for extra in range(0, len(gains) + 1):
        n = bs + extra
        if extra > 0:
            e += -gains[extra - 1][0]
        t = cost(n)
        if t is None or not (t > 0.0):
            continue
        r = e / t
        if r > best_rate:
            best_n, best_rate, best_e = n, r, e
    if best_n == bs * int(block) or best_rate < rate_full * (1.0 + float(min_gain)):
        return full, e_full, rate_full
    widths = [1] * bs
    for _, _, s in gains[: best_n - bs]:
        widths[s] += 1
    return widths, best_e, best_rate


class AdaptiveK:
    """Host-side controller of one DFlash worker. ``choose`` before the verify launch, ``observe_result`` when the accept
    counts are on the CPU (result processor, in launch order), ``observe_span`` when the verify's event pair resolved."""

    def __init__(self, block: int, top_k: int, num_experts: int, *, enabled: bool = True, rank: int = 0,
                 min_gain: float = MIN_GAIN):
        self.block = int(block)
        self.drafts = self.block - 1
        self.q = (float(top_k) / float(num_experts)) if (top_k > 0 and num_experts > 0) else 10.0 / 512.0
        self.enabled = bool(enabled) and self.block > 1
        self.disabled_reason: Optional[str] = None if self.enabled else "off"
        self.rank = int(rank)
        self.min_gain = float(min_gain)
        self.glob = PositionAccept(self.drafts, ema=EMA_GLOBAL)
        self.seats: Dict[Hashable, PositionAccept] = {}
        self.fits: Dict[int, SpanFit] = {}  # verify device span per bs (log only)
        self.pfits: Dict[int, SpanFit] = {}  # window period per bs: the cost model
        self.period: Dict[int, float] = {}  # EMA window period per bs (idle-gap filter)
        self.period_hist: Dict[int, Deque[float]] = {}  # §61 (review s48-s50 M4): the accepted periods per bs (the absolute floor of the idle-gap filter)
        self.cfits: Dict[int, SpanFit] = {}  # §51: the RUN rounds' card time per bs (§45 stamps): the cost model of RUN widths
        try:
            self.seat_shrink = max(0.0, float(os.environ.get("FLLIPER_FORMHP_AK_SEAT_SHRINK", str(SEAT_SHRINK)) or SEAT_SHRINK))
        except (TypeError, ValueError):
            self.seat_shrink = SEAT_SHRINK
        self.round = 0
        #: (keys, widths, expected tokens, card ms of a RUN round or None) per launched window, launch order
        self.pending: Deque[Tuple[Any, ...]] = deque()
        self._reset_stats()
        self._reset_card_stats()

    # ------------------------------------------------------------------ decisions
    def disable(self, reason: str) -> None:
        if self.enabled:
            logger.warning("FORMHP-ADAPTIVE-K off: %s -- every seat verifies the full block (%d rows)", reason, self.block)
        self.enabled = False
        self.disabled_reason = reason

    def _fit(self, bs: int) -> SpanFit:
        f = self.fits.get(bs)
        if f is None:
            f = self.fits[bs] = SpanFit(self.q)
        return f

    def _pfit(self, bs: int) -> SpanFit:
        f = self.pfits.get(bs)
        if f is None:
            f = self.pfits[bs] = SpanFit(self.q)
        return f

    def _cfit(self, bs: int) -> SpanFit:
        f = self.cfits.get(bs)
        if f is None:
            f = self.cfits[bs] = SpanFit(self.q, forget=FORGET_CARD)
        return f

    def cost_fit(self, bs: int, run: bool = False) -> SpanFit:
        """§51: the fit that prices a choice -- a RUN's widths by the card time of RUN rounds (the window fit while no card fit is ready), a
        Python window's by the window period (the card fit while no window fit is ready: RUN-heavy traffic has few Python windows)."""
        c, p = self.cfits.get(bs), self.pfits.get(bs)
        first, second = (c, p) if run else (p, c)
        if first is not None and first.ready():
            return first
        if second is not None and second.ready():
            return second
        return first if first is not None else (second if second is not None else self._pfit(bs))

    def _cost(self, bs: int, run: bool = False):
        coef = self.cost_fit(bs, run).coef()
        if coef is None:
            return lambda n: None
        a, b = coef
        return lambda n: a + b * distinct_fraction(n, self.q)

    def seat_model(self, key: Hashable) -> PositionAccept:
        m = self.seats.get(key)
        if m is None:
            m = self.seats[key] = self.glob.copy(ema=EMA_SEAT)
        return m

    def seat_p(self, key: Hashable) -> List[float]:
        """§51: the seat's acceptance for the choice -- its own model shrunk toward the global one by its evidence per position."""
        m = self.seat_model(key)
        k = self.seat_shrink
        if k <= 0.0:
            return m.p
        g = self.glob.p
        return [(n * ps + k * pg) / (n + k) for ps, pg, n in zip(m.p, g, m.n)]

    def choose_full(self, seat_keys: Sequence[Hashable], reason: str = "other") -> List[int]:
        """A window that must verify the full block (grammar / logprob round, a verify group wider than one rank, controller off):
        recorded like a choice so the result queue stays in launch order, and its acceptance is learned (it tests every position).
        ``reason`` lands in the line's ``modes`` as ``forced:<reason>``."""
        return self.choose(seat_keys, force_full=True, reason=reason)

    def choose(self, seat_keys: Sequence[Hashable], force_full: bool = False, reason: str = "other",
               run_start: Optional[int] = None) -> List[int]:
        """Widths (1..block) per seat for this window; full width when off. Records the launch for ``observe_result``.
        ``run_start``: §51 -- the n-th RUN start of this bs (the widths hold for the whole RUN): priced by the card fit, the probe cadence
        counts RUN starts, and the card line records the chosen against the optimal rows."""
        bs = len(seat_keys)
        self.round += 1
        widths = [self.block] * bs
        expect = 0.0
        mode = "full" if not force_full else f"forced:{reason}"
        if self.enabled and bs > 0 and not force_full and run_start is not None:
            widths, mode = self._choose_run(list(seat_keys), int(run_start))
            expect = sum(expected_tokens(self.seat_p(k), w) for k, w in zip(seat_keys, widths))
        elif self.enabled and bs > 0 and not force_full:
            fit = self.cost_fit(bs)
            models = [self.seat_p(k) for k in seat_keys]
            if not fit.ready():
                if self.round % 2 == 0:  # no fit yet: alternate probe / full until both ends are measured
                    widths = [min(PROBE_WIDTH, self.block)] * bs
                    mode = "probe"
            elif self.round % FULL_EVERY == 0:
                mode = "full"
            elif self.round % PROBE_EVERY == 0 and fit.n_min is not None and fit.n_min > bs * PROBE_WIDTH:
                widths = [min(PROBE_WIDTH, self.block)] * bs
                mode = "probe"
            else:
                widths, _, _ = allocate(models, self.block, self._cost(bs), self.min_gain)
                mode = "model"
            expect = sum(expected_tokens(p, w) for p, w in zip(models, widths))
        else:
            expect = sum(expected_tokens(self.glob.p, w) for w in widths)
        self.pending.append((list(seat_keys), list(widths), expect))  # a Python window: no card time slot (§51: RUN rounds only)
        if len(self.pending) > 8:  # results never came back (e.g. an aborted round): never let the queue drift
            self.pending.popleft()
        st = self._st
        st["rounds"] += 1
        st["rows"] += sum(widths)
        st["full_rows"] += bs * self.block
        st["modes"][mode] = st["modes"].get(mode, 0) + 1
        for w in widths:
            st["k_hist"][w] = st["k_hist"].get(w, 0) + 1
        st["exp_tok"] += expect
        st["seats"] += bs
        return widths

    def _choose_run(self, keys: List[Hashable], n: int) -> Tuple[List[int], str]:
        """§51: a RUN's widths. No card fit (nor window fit) yet: a probe RUN every second start (the other starts full -- the fit needs
        both ends); ready: a probe RUN every RUN_PROBE_EVERY-th start while the fit's narrowest N is above the probe's, else the model."""
        bs = len(keys)
        fit = self.cost_fit(bs, run=True)
        models = [self.seat_p(k) for k in keys]
        probe = [min(PROBE_WIDTH, self.block)] * bs
        if not fit.ready():
            widths, mode = (probe, "run_probe") if n % 2 == 1 else ([self.block] * bs, "run_full")
        elif n % RUN_PROBE_EVERY == 1 and fit.n_min is not None and fit.n_min > bs * PROBE_WIDTH:
            widths, mode = probe, "run_probe"
        else:
            widths, _, _ = allocate(models, self.block, self._cost(bs, run=True), self.min_gain)
            mode = "run_model"
        self._note_run_choice(bs, models, widths)
        return list(widths), mode

    def _note_run_choice(self, bs: int, models: List[List[float]], widths: Sequence[int]) -> None:
        """Card line: the rows a RUN start chose against the card fit's tok/s optimum (min_gain 0) with the same seat models and with the
        global model only (the seat models' share of any cut)."""
        cost = self._cost(bs, run=True)
        if cost(bs * self.block) is None:
            return
        opt, _, _ = allocate(models, self.block, cost, 0.0)
        glob, _, _ = allocate([self.glob.p] * bs, self.block, cost, 0.0)
        acc = self._cst["choice"].setdefault(bs, [0, 0, 0, 0])
        acc[0] += 1
        acc[1] += sum(widths)
        acc[2] += sum(opt)
        acc[3] += sum(glob)

    def observe_card(self, bs: int, rows: int, ms: float) -> None:
        """§51: one RUN round of ``bs`` seats verifying ``rows`` rows took ``ms`` on the card (§45 stamps: end - begin)."""
        if bs <= 0 or rows <= 0 or not (ms > 0.0) or math.isinf(ms):
            return
        self._cfit(bs).observe(int(rows), float(ms))
        self._cst["rounds"] += 1
        if self.pending and len(self.pending[-1]) >= 4 and self.pending[-1][3] is None:
            k, w, e = self.pending[-1][:3]
            self.pending[-1] = (k, w, e, float(ms))  # the RUN round just queued (note_run_round): its tok/s once its accepts land

    def observe_result(self, correct: Sequence[int]) -> None:
        """Accept counts (correct drafts per seat, the bonus excluded) of the OLDEST launched window, in launch order."""
        if not self.pending:
            return
        ent = self.pending.popleft()
        keys, widths = ent[0], ent[1]
        card_ms = ent[3] if len(ent) >= 4 else None
        if len(keys) != len(correct):
            self.pending.clear()  # misaligned (a window without a result): drop rather than learn from the wrong widths
            self._st["misaligned"] += 1
            return
        st = self._st
        tok = 0
        for key, w, c in zip(keys, widths, correct):
            c = min(max(int(c), 0), max(int(w) - 1, 0))
            self.glob.observe(w, c)
            m = self.seats.get(key)
            if m is not None:
                m.observe(w, c)
            st["real_tok"] += c + 1
            st["real_seats"] += 1
            tok += c + 1
        if card_ms is not None and keys:
            bs = len(keys)
            acc = self._cst["eff"].setdefault(bs, {})
            k = int(round(sum(int(w) for w in widths) / bs))
            a = acc.setdefault(k, [0, 0.0, 0])
            a[0] += tok
            a[1] += float(card_ms)
            a[2] += 1

    def observe_span(self, bs: int, rows: int, ms: float) -> None:
        if bs <= 0 or not (ms > 0.0):
            return
        self._fit(bs).observe(int(rows), float(ms))
        w = int(round(rows / bs))
        acc = self._st["span_by_k"].setdefault(w, [0.0, 0])
        acc[0] += ms
        acc[1] += 1

    def observe_period(self, bs: int, rows: int, ms: float) -> None:
        """Window period of a window of ``bs`` seats verifying ``rows`` rows (its verify launch to the next verify launch of the same
        bs, no other forward between)."""
        if bs <= 0 or not (ms > 0.0):
            return
        old = self.period.get(bs)
        self.period[bs] = ms if old is None else old + 0.05 * (ms - old)
        h = self.period_hist.setdefault(bs, collections.deque(maxlen=PERIOD_FLOOR_KEEP))
        h.append(float(ms))
        self._pfit(bs).observe(int(rows), float(ms))
        acc = self._st["win_by_bs"].setdefault(bs, [0.0, 0])
        acc[0] += ms
        acc[1] += 1

    def period_plausible(self, bs: int, per: float) -> bool:
        """§61 (review s48-s50 M4: win_ms bs6 64.8 -> 118.8 -> 168.1 -> 109.8, every step < 4 x the EWMA that the steps themselves had pulled up): a window
        period counts as a window's own only when it stays below ``PERIOD_GAP_X`` times BOTH the EWMA and the smallest of the last PERIOD_FLOOR_KEEP
        accepted periods of this bs -- an absolute floor that slow inflation cannot drag (an idle gap / a RUN span is no window period)."""
        prev = self.period.get(bs)
        if prev is not None and not (per < PERIOD_GAP_X * prev):
            return False
        h = self.period_hist.get(bs)
        if h and len(h) >= PERIOD_FLOOR_MIN and not (per < PERIOD_GAP_X * min(h)):
            return False
        return True

    def forget_seat(self, key: Hashable) -> None:
        self.seats.pop(key, None)

    # ------------------------------------------------------------------ log line
    def _reset_stats(self) -> None:
        self._st: Dict[str, Any] = {
            "rounds": 0, "rows": 0, "full_rows": 0, "modes": {}, "k_hist": {}, "exp_tok": 0.0, "seats": 0,
            "real_tok": 0, "real_seats": 0, "span_by_k": {}, "win_by_bs": {}, "misaligned": 0,
        }

    def _reset_card_stats(self) -> None:
        self._cst: Dict[str, Any] = {"rounds": 0, "choice": {}, "eff": {}}

    def maybe_card_line(self) -> Optional[str]:
        if self._cst["rounds"] < CARD_LINE_EVERY:
            return None
        line = self.format_card_line()
        self._reset_card_stats()
        return line

    def format_card_line(self) -> str:
        """§51 FORMHP-AK-CARDCOST: per bs the card fit from the RUN rounds' stamps, the rows the RUN starts chose against the fit's tok/s
        optimum, and the effective tok/s of the RUN rounds (committed tokens / card ms) by mean verified rows per seat."""
        cs = self._cst
        parts = []
        for b in sorted(set(self.cfits) | set(cs["choice"]) | set(cs["eff"])):
            f = self.cfits.get(b)
            c = f.coef() if f is not None else None
            fit = "-" if c is None else f"{c[0]:.1f}+{c[1]:.1f}U(N={f.n_min}..{f.n_max})"
            ch = cs["choice"].get(b)
            chs = "-" if not ch else f"{ch[1] / ch[0] / b:.2f}/{ch[2] / ch[0] / b:.2f}/{ch[3] / ch[0] / b:.2f}({ch[0]})"
            pred = "-"
            if c is not None:
                cost = lambda n, a=c[0], s=c[1]: a + s * distinct_fraction(n, self.q)  # noqa: E731
                e_full = expected_tokens(self.glob.p, self.block) * b
                ow, oe, orate = allocate([self.glob.p] * b, self.block, cost, 0.0)
                pred = f"full={1000.0 * e_full / cost(b * self.block):.0f}@{self.block}/opt={1000.0 * orate:.0f}@{sum(ow) / b:.2f}"
            eff = cs["eff"].get(b, {})
            tot_t = sum(v[0] for v in eff.values())
            tot_ms = sum(v[1] for v in eff.values())
            byk = "|".join(f"{k}:{1000.0 * v[0] / v[1]:.0f}({v[2]})" for k, v in sorted(eff.items()) if v[1] > 0) or "-"
            tps = f"{1000.0 * tot_t / tot_ms:.0f}" if tot_ms > 0 else "-"
            parts.append(f"bs{b}:fit={fit} w_chosen/opt/glob={chs} tps_pred={pred} tps={tps} tps_by_k={byk}")
        return (
            f"FORMHP-AK-CARDCOST rank={self.rank} rounds={cs['rounds']} seat_shrink={self.seat_shrink:g} " + " ".join(parts)
            + " (legend: fit = card ms of a RUN round a+b*U(N) from the §45 stamps over its verified rows N; w = verified rows per seat: "
            "chosen by the RUN starts / the fit's tok/s optimum with the same seat models / with the global model only; tps_pred = "
            "committed tok/s by the fit and the global model at full width and at the optimum; tps = committed tokens / card ms of the "
            "RUN rounds, by_k = by rounded rows per seat)"
        )

    def maybe_line(self) -> Optional[str]:
        st = self._st
        if st["rounds"] < LINE_EVERY:
            return None
        line = self.format_line()
        self._reset_stats()
        return line

    def format_line(self) -> str:
        st = self._st
        r = max(1, st["rounds"])
        k_tot = max(1, sum(st["k_hist"].values()))
        k_hist = "|".join(f"{k}:{st['k_hist'][k] / k_tot:.2f}" for k in sorted(st["k_hist"]))
        exp_t = st["exp_tok"] / max(1, st["seats"])
        real_t = st["real_tok"] / max(1, st["real_seats"])
        span_k = "|".join(
            f"{k}:{v[0] / v[1]:.1f}({v[1]})" for k, v in sorted(st["span_by_k"].items()) if v[1] > 0
        ) or "-"
        win = "|".join(
            f"bs{b}:{v[0] / v[1]:.1f}({v[1]})" for b, v in sorted(st["win_by_bs"].items()) if v[1] > 0
        ) or "-"
        fits = []
        for b, f in sorted(self.pfits.items()):
            c = f.coef()
            sc = self.fits[b].coef() if b in self.fits else None
            fits.append(f"bs{b}:" + ("-" if c is None else f"{c[0]:.1f}+{c[1]:.1f}U")
                        + "/span:" + ("-" if sc is None else f"{sc[0]:.1f}+{sc[1]:.1f}U"))
        modes = ",".join(f"{m}={n}" for m, n in sorted(st["modes"].items()))
        p = "/".join(f"{x:.2f}" for x in self.glob.p)
        return (
            f"FORMHP-ADAPTIVE-K rank={self.rank} on={int(self.enabled)} windows={st['rounds']} "
            f"rows/win={st['rows'] / r:.1f}/{st['full_rows'] / r:.1f} k_hist={k_hist} "
            f"exp_tok/seat={exp_t:.2f} real_tok/seat={real_t:.2f} span_ms_by_k={span_k} win_ms={win} "
            f"fit={' '.join(fits) or '-'} p={p} modes={modes} misaligned={st['misaligned']}"
            + ("" if self.enabled else f" off_reason={self.disabled_reason}")
            + " (legend: k = verified rows per seat incl. the anchor; exp/real = committed tokens per seat and window; "
            "span = verify device ms by mean k of the window; win = window period by bs; fit = window period a+b*U(N) / verify span a+b*U(N), "
            "U(N) = expected distinct-expert share of N rows)"
        )
