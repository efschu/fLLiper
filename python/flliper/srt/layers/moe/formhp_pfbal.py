# SPDX-License-Identifier: Apache-2.0
"""Form B prefill: the cold experts of a window are WATER-FILLED over the three cards by their measured per-card terms, re-solved
for every window with that window's rows, so the cards finish together (formhp-pfbal-1026).

Per card ``i`` and window of ``T`` rows::

    t_i = fixed_i + sum over its cold experts of cost_i
    fixed_host = resident_host(T) + dense(T) x dense_overlap        (dense_overlap: the share of the host's dense layers that runs
                                                                     INSIDE the window -- 0 today, the chunk wavefront feeds it)
    fixed_peer = resident_peer(T) + rt(T)                            (rt: the measured round trip of the 3080's partial)
    cost_i     = convert_i + stall_i + compute_i(T)                  (stall: the compute stream waiting for a late copy, measured;
                                                                     FLLIPER_FORMHP_PFBAL_COPY=serial adds the whole copy instead)

and the experts go to the card with the smallest ``t_i + cost_i`` (descending cost; with equal costs -- a stream-all window --
that is water-filling exactly: ``n_i = (level - fixed_i) / cost_i``), within each 3080's ring. Every term is measured on this boot
(exponential averages on the shared board, RateModel), scaled with the window's own ``T``: per token-layer for the residents and
the dense layers, per expert-row for the compute, per expert for convert and stall; ``rt(T) = a + b T`` from the rounds' samples.

Why ``rt`` and why the stall, not the copy: formb52 (``boot_..._a8f5a899a3_1026_182710.D.log``,
fused FP4 on the 5090) has ``host_late=0 peer_late=48`` in EVERY round, ``collect_ms`` 1690-2036 (the host waiting for the
partials; ``door_collect_ms`` 1.7 is the CPU door, not the peers), the 3080s idle 60 % waiting for requests, and
``wait_copy_ms`` 4.5-14 on every card: the copies are hidden, the 3080s' partial is late by its round trip. A split that
balances SM clocks alone hands the late branch more work.

Moving RESIDENT experts between cards over P2P (Basalt ``src/prefill/prefill.cpp`` :1736-1747 / :2546-2565, MIT) is evaluated per
round, not executed (:func:`p2p_eval`): bytes, port time, gain, verdict.

One ``FORMHP-PFBAL`` line per prefill round on the host. ``FLLIPER_FORMHP_PFBAL`` (default on); 0 = the pfbw LPT split and no
line -- the named fallback. ``FLLIPER_FORMHP_PFBAL_RT`` (default on) prices the round trip; 0 = the peers' fixed term is their
residents only.

HOST-SIDE (formhp-prefill4-1027):
formb83 (``boot_..._9e47183c0e_1027_074714.D.log``) round 2677, 8384 rows: ``FORMHP-PFPY rank=0 ... cold_ms=426.0 ... coll_spin_ms=
603.3 ... seat0=spin:8.2,pull:516.9 seat1=spin:35.8,pull:564.5`` -- the 3080s' partials were IN when the host came to collect
(spin ~0); the host's thread first issued its own cold share (426 ms) and then READ the partials over its one ingress, which its
own cold stream shares (``FORMHP-PREFILLBW ... copy_gib=5.67 gbps=12.1``; alone the read runs 12.9 / 14.3 GB/s,
``FORMHP-PFPULL``). The old model booked all of that as the 3080s' round trip (``rt_ms=21.18``, ``rt_priced_ms=1007.5``), so
the split handed the host 95.8 % of the cold experts (``cold_split=host:4149,peer1:48,peer2:48`` in round 2640) -- which made
the host's thread and ingress even busier: a feedback to the 5090 (round 2631 47 %, 2633 91 %, 2640 98 %), the 3080s idle
73 % (``FORMHP-PREFILLCLOCK rank=1 ... wait_ms=1627.2`` of 2216). Now the costs sit where they are paid:

* a window whose partials were all in before the host looked (``peer_wait_ms`` <= eps, measured per chunk in the collect)
  is a BOUND for ``rt`` (arrival <= own), not a sample, whatever its ``late`` (that is the host's own read);
* a peer-late window's sample is ``own + late - pred - pull`` (the read after the later flag is the host's);
* the host's fixed term carries its read ``pull0(T) = a + b T`` per window, learnt from the measured read minus the ingress
  its own cold share took (``host_n x blob / ingress``);
* the host's per-expert cost carries its thread's issue ms per streamed expert (measured) and that expert's ingress
  ``blob / FLLIPER_FORMHP_PFBAL_INGRESS_GBPS`` (25.7 GB/s, bl/hw1027_cges3g, 27.10.).

Basalt names the same physics (``src/prefill/prefill.cpp`` :756-760, MIT): "copies on one link are served in the order they
were queued, and the peer's result rows, which the layer's end waits for, would otherwise queue behind the copies". Basalt's
peer holds few experts and stops at 5120 rows (:750-754); ours hold 2 x 163 of 512 per layer, so the partials must come back
and the cold copies go where the ingress is free: the 3080s. ``FLLIPER_FORMHP_PFBAL_HOSTSIDE`` (default on); 0 = the old
model (named in the line).
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

MARK = "FORMHP-PFBAL"
#: the measured barlink BAR1 switch-direct wire rate (p2p_rebar_1023_0909.B_switch_direct.json, 2026-10-23, 5090 + 3080, world 2,
#: fit residual max 0.064 ms) -- the rate a P2P copy of an expert blob would see on its receiving port; an instrument value
P2P_GBPS_DEFAULT = 20.45
#: a window whose compute stream waited at most this long for the partials counts as host-late (the collect's adds run in that span)
LATE_EPS_MS = 1.0
#: weight of a new round's point in the round-trip fit
LAT_EWMA = 0.5
#: offsets above this are not believed (a deadline-length stall is a fault, not a round trip)
LAT_MAX_MS = 500.0
#: round-trip points kept for the a + b T fit
RT_POINTS = 16
#: v100-1224: a line fitted through measured rounds is followed up to this many times the widest of them, no further; of the round trip's the last so many count (the older ones weigh nothing in its fit)
REACH, REACH_ROUNDS = 1.5, 4
#: seeds (until this boot measured a round) -- formb52 (a8f5a899a, fused FP4 on the 5090, 11k-row rounds): host cold compute 145 ms /
#: (6589 experts x 11200 rows), peers 213 / (1214 x 11648); convert host 0 (fused), peers 36.5 / 1214; dense 860 ms / (11200 x 48)
SEED_CET_MS = (145.0 / (6589 * 11200), 213.0 / (1214 * 11648), 213.0 / (1214 * 11648))
SEED_CONV_MS = (0.0, 36.5 / 1214, 36.5 / 1214)


def _seed(seq: Sequence[float], card: int) -> float:
    """formhp-npeer-1104: a per-card seed for any card -- the host's for card 0, a peer beyond the v2 board takes the 3080's (a seed, named as
    one, until its own round measures it)."""
    return float(seq[card]) if int(card) < len(seq) else float(seq[-1])
SEED_DENSE_MS_PER_TOKEN_LAYER = 860.0 / (11200 * 48)
#: weight of a new round in the dense average
DENSE_EWMA = 0.3
#: formhp-prefill-1027 (formb69 _215104): the dense layers have a FIXED part per layer -- dense_card_ms 105-156 ms for 64-row
#: rounds (2.2-3.2 ms per layer), 362 ms for 6272 rows. Learnt per token-layer, the 64-row rounds set ~0.04 ms/token-layer
#: and the next 6272-row stream-all round priced its dense at "dense_ms=6939.8" (FORMHP-PFBAL round=2492) instead of ~235:
#: the host's fixed term 7.4 s, every 3080 filled to its ring cap (cap_bound=48) and late in 48/48 windows. The dense term is
#: now a + b T per layer (weighted least squares over the last DENSE_POINTS rounds, a, b >= 0; one point: its fixed part
#: with the seed's slope; none: the seed per token-layer).
DENSE_POINTS = 16
DENSE_FIT_EWMA = 0.3
#: formhp-pfbal-1026 (formb59) RATE GUARD: a measured per-card term this many times its seed is not believed -- the seed prices
#: that card and the line names it (formb59: peer1's ST_CET 0.125 ms/expert-row = 8000x the seed, 940 ms per expert at 7424 rows)
RATE_SANE_FACTOR = 25.0
#: ds41-1227: the bytes of the expert the seeds were measured with; a larger one takes a card that many times as long, and so far reaches the guard. DeepSeek-V4.1's (11.1 MB) at 0.31 ms on the 5090 was 26
#: times the seed: rejected in every window, its price stayed 0.012 ms and the split filled the 5090
SEED_BLOB_BYTES = 2.76e6
#: the same for the per-token-layer residents (seed: the formb20 host tier, 92 ms / 4096 rows / 48 layers)
SEED_RES_MS_PER_TOKEN_LAYER = 92.0 / 4096 / 48
#: and an absolute bound for convert / stall per expert (ms): one 2.76-MB expert converts in ~0.03 ms, a late copy of it is ~0.14 ms
PER_EXPERT_MAX_MS = 2.0
#: a partner whose measured copy of one expert takes more than this many times the fastest partner's pays for the whole copy (``PfBal.terms``)
SLOW_LINK_FACTOR = 2.5
#: ... 1 = for the part of it that does not run beside the card's work (:func:`late_copy_ms`); 0 = the whole of it. Read at every window, also from the switch file
COPY_HIDES_ENV = "FLLIPER_FORMHP_PFBAL_COPY_HIDES"
#: formhp-pfbal-1026 (formb59): a 3080 whose split is empty is never measured again -- its rate freezes, whatever it is. Every
#: window gives each 3080 with ring room this many of its cold experts first (a probe; ~0.1 ms of work), so its rates stay live.
PROBE_PER_WINDOW = 1

#: formhp-prefill4-1027 HOST-SIDE: the 5090's ingress rate a streamed expert blob costs the host's partial reads
#: (bl/hw1027_cges3g, 27.10.: BAR1 5090<->3080 27.9 / 25.7 GB/s per direction; the lower one)
INGRESS_GBPS_DEFAULT = 25.7
#: issue ms per expert is folded only from windows that streamed this many experts on the host (launch costs of a tiny share)
MIN_ISSUE_EXPERTS = 8
#: weight of a new round in the issue-per-expert average
ISSUE_EWMA = 0.3
#: (T, pull0) points kept for the a + b T fit of the host's read per window
PULL_POINTS = 16
PULL_FIT_EWMA = 0.3

#: formhp-peerwall-1028 PEER PRICE SCALE: weight of a new round's measured / predicted ratio of a 3080's SM time, the scale's
#: bounds (never below 1: an over-prediction only keeps a few rows on the host; never above 3: an absurd ratio is not believed)
#: and the pending rounds kept until the 3080 published the measurement of that round on the board
PEER_WALL_EWMA = 0.3
PEER_WALL_MIN, PEER_WALL_MAX = 1.0, 3.0
PEER_WALL_PENDING = 4

CARD_HOST, CARD_P1, CARD_P2 = 0, 1, 2   # formhp-npeer-1104: names of the v2 cards; loops take the board's cards (``_peers(n)``)


def _peers(n: int) -> Tuple[int, ...]:
    """formhp-npeer-1104: the peer cards of an n-card table (1 .. n - 1)."""
    return tuple(range(1, int(n)))


def _name(card: int) -> str:
    return "host" if int(card) == CARD_HOST else f"peer{int(card)}"


def _prefer(n: int) -> Tuple[int, ...]:
    """formhp-npeer-1104: every peer card first, then the host -- (1, 2, 0) for three cards, the old default."""
    return _peers(n) + (CARD_HOST,)


def _env(name: str, default: Any) -> Any:
    try:
        from flliper.srt.environ import envs

        return getattr(envs, name).get()
    except Exception:  # noqa: BLE001 -- the knob missing (tests with a stub env): the default
        return default


def pfbal_enabled() -> bool:
    return bool(_env("FLLIPER_FORMHP_PFBAL", True))


def hostside_enabled() -> bool:
    return bool(_env("FLLIPER_FORMHP_PFBAL_HOSTSIDE", True))


def peer_wall_scale_enabled() -> bool:
    return bool(_env("FLLIPER_FORMHP_PF_PEER_WALL_SCALE", True))


#: nemochonk-422b-1224: how much of a new sample goes into a partner's extra time per cold expert, the passes it is learnt from and priced in, and the most it can say (ms an expert)
WORK_EWMA, WORK_MIN_ROWS, WORK_MAX_MS = 0.3, 2048, 50.0
#: nemochonk-422b-1225: an excess is shared by at least so many experts a window. Divided by the one expert a window the split had left the card, 15 ms of the window itself read as "15 ms an expert",
#: so the card kept its one: a V100 behind x4 stood at +9 to +18 ms an expert and 36 experts a pass through a prompt of 294 000 tokens, where 211 took it 3.2 ms each
WORK_SHARED_BY = 4.0


def peer_work_enabled() -> bool:
    return str(os.environ.get("FLLIPER_FORMHP_PFBAL_PEER_WORK", "") or "1").strip().lower() not in ("0", "false", "off", "no")      # (no EnvBool of its own: the raw text)


def copy_hides_on() -> bool:
    return str(os.environ.get(COPY_HIDES_ENV, "") or "1").strip().lower() not in ("0", "false", "off", "no")


def late_copy_ms(copy_ms: float, own_ms: float, work_ms: float, cap: float) -> float:
    """What the copy of one expert adds to a window of a partner whose link is slow (:data:`SLOW_LINK_FACTOR`): the part of it that is not through while the card works. ``own_ms`` = the window's own experts,
    ``work_ms`` = one staged expert's computing, ``cap`` = the most a window stages there.

    the whole copy was charged, a rule for the V100 that had two lanes (5.1 ms an expert). Since the V100s have sixteen their copies are still 2.4 ms an expert in a pass, five cards load over one
    uplink, but they run beside the card's work: 0.4 ms of a pass of 3 200 ms were waited for them. The split took an expert there for 3.6 ms, it was 1.2; the V100s were priced 3 387 ms and were through after
    2 137 (``peer_wall_scale`` r=0.63, which only ever raises a price), and the 5090, busy to the end of the pass, kept the rest."""
    if not copy_hides_on():
        return max(0.0, float(copy_ms))
    beside = float(work_ms) + (float(own_ms) / float(cap) if float(cap) > 0 else 0.0)
    return max(0.0, float(copy_ms) - beside)


def ingress_gbps() -> float:
    v = float(_env("FLLIPER_FORMHP_PFBAL_INGRESS_GBPS", INGRESS_GBPS_DEFAULT))
    return v if v > 0 else INGRESS_GBPS_DEFAULT


def _fit_ab(pts: Sequence[Tuple[float, float]], ewma: float) -> Tuple[float, float]:
    """``v = a + b T`` by exponentially weighted least squares (newest weighs most), a, b >= 0; one size seen: a constant."""
    n = len(pts)
    if n == 0:
        return 0.0, 0.0
    w = np.array([(1.0 - ewma) ** (n - 1 - i) for i in range(n)])
    t = np.array([p[0] for p in pts], dtype=np.float64)
    v = np.array([p[1] for p in pts], dtype=np.float64)
    if n >= 2 and t.max() >= 1.5 * max(1.0, t.min()):
        sw = w.sum()
        tm, vm = (w * t).sum() / sw, (w * v).sum() / sw
        var = (w * (t - tm) ** 2).sum()
        b = max(0.0, (w * (t - tm) * (v - vm)).sum() / var) if var > 0 else 0.0
        a = vm - b * tm
        if a < 0:
            a, b = 0.0, max(0.0, (w * t * v).sum() / max(1e-12, (w * t * t).sum()))
        return float(a), float(b)
    return float(max(0.0, (w * v).sum() / w.sum())), 0.0


def p2p_gbps() -> float:
    v = float(_env("FLLIPER_FORMHP_PFBAL_P2P_GBPS", P2P_GBPS_DEFAULT))
    return v if v > 0 else P2P_GBPS_DEFAULT


# ---------------------------------------------------------------------------------------------------------------------
# the round trip
# ---------------------------------------------------------------------------------------------------------------------
class RoundTripEstimator:
    """``rt(T)``: the ms between a 3080's modelled SM finish and the moment its partial is usable on the host, per window of ``T``
    rows.

    Per window the host observes on its own card: ``own_ms`` (window start -> its own MoE work done) and ``late_ms`` (own work
    done -> the last partial added: the compute stream stalled on the peers). With ``pred_peer_ms`` the split's SM finish of the
    later peer WITHOUT the round trip:

    * peer late (``late_ms > eps``): the arrival is seen -> sample ``own + late - pred_peer``;
    * host late: only ``arrival <= own`` is known -> bound ``own - pred_peer``.

    A round with at least half its windows peer-late adds its median sample as a point ``(T, rt)``; otherwise, when the median
    bound is below the current ``rt(T)``, the bound is added (an upper limit is the best that round knows). ``rt(T) = a + b T``
    by an exponentially weighted least-squares over the last points (``b`` = 0 until two clearly different ``T`` were seen);
    0 <= rt <= LAT_MAX_MS. Starts at 0 (= no round trip) until a round was observed."""

    def __init__(self, eps_ms: float = LATE_EPS_MS, ewma: float = LAT_EWMA, start_ms: float = 0.0):
        self.eps = float(eps_ms)
        self.ewma = float(ewma)
        self.points: List[Tuple[float, float]] = []
        self.a, self.b = max(0.0, float(start_ms)), 0.0
        self.rounds = 0
        self.measured = 0
        self.how = "seed"

    @property
    def lat_ms(self) -> float:
        """rt at the last observed ``T`` (the line's single number)."""
        return self.rt(self.points[-1][0]) if self.points else self.a

    @lat_ms.setter
    def lat_ms(self, v: float) -> None:  # a fixed offset (tests, an operator override): constant in T
        self.points = []
        self.a, self.b = max(0.0, float(v)), 0.0

    def rt(self, T: float) -> float:
        """The line at ``T`` rows, but never beyond :data:`REACH` times the widest of the last rounds: passes of 24, 30 and 41 rows took 0.9, 2.2 and 3.1 ms, their line said 338 for the 4 458 rows that
        came next (422B); the split sent 10 384 of 10 552 loaded experts to the 5090, the pass took 5.3 s instead of 3.4. Every start's first prompt had it from the warm-up's
        64 and 128 rows: 60 to 68 ms, 76 to 85 % on the 5090, 4.1 to 4.3 s a pass where the later ones take 2.5."""
        t = min(float(T), REACH * max(p[0] for p in self.points[-REACH_ROUNDS:])) if self.points else float(T)
        return float(min(LAT_MAX_MS, max(0.0, self.a + self.b * t)))

    def _fit(self) -> None:
        pts = self.points[-RT_POINTS:]
        n = len(pts)
        w = np.array([(1.0 - self.ewma) ** (n - 1 - i) for i in range(n)])
        t = np.array([p[0] for p in pts], dtype=np.float64)
        v = np.array([p[1] for p in pts], dtype=np.float64)
        if n >= 2 and t.max() >= 1.5 * max(1.0, t.min()):
            sw = w.sum()
            tm, vm = (w * t).sum() / sw, (w * v).sum() / sw
            var = (w * (t - tm) ** 2).sum()
            b = (w * (t - tm) * (v - vm)).sum() / var if var > 0 else 0.0
            b = max(0.0, b)
            a = vm - b * tm
            if a < 0:  # never a negative fixed part: through the origin
                a, b = 0.0, max(0.0, (w * t * v).sum() / max(1e-12, (w * t * t).sum()))
            self.a, self.b = float(a), float(b)
        else:
            self.a, self.b = float((w * v).sum() / w.sum()), 0.0

    #: nemochonk-422b-1223: rows within this share of each other are one size; a round counts as slower below SLOWER x the best; the rounds a best one is remembered
    BEST_ROWS, SLOWER, RT_OVER, BEST_AGE = 0.3, 0.93, 1.2, 400

    def back_to_best(self, T: float, tok_s: float) -> Optional[Tuple[float, float, float]]:
        """nemochonk-422b-1223: after :meth:`update`, with the round's own speed. -> (rt before, rt now, the best round's tok/s) when the rt was taken back, else None.

        WHY (device 23.12.2026, 293 750 tokens): the sample of a peer-late window holds what the HOST's own load did to the arrival (its copies share the
        uplink, its requests go out later): own 1450 -> 2050 ms with late unchanged at 1900. A larger rt gives the host more experts, which makes the next sample larger:
        two stable states on one prompt -- rt 25-30 ms / 2 100 host experts / 880-930 tok/s and rt 55-65 / 4 000 / 700-740, the second for 70 of 83 chunks. A higher rt that
        comes with a SLOWER round is no property of the peers: the rt of the fastest round of this size holds until a round with a higher one is as fast."""
        if str(os.environ.get("FLLIPER_FORMHP_PFBAL_BEST_RT", "1") or "1").strip().lower() in ("0", "false", "off", "no"):
            return None
        T, v, rt = float(T), float(tok_s), self.rt(T)
        if T <= 0 or v <= 0:
            return None
        used = self.__dict__.get("_rt_used", rt)                # what this round was split with (the update's value is the next one's)
        best = self.__dict__.setdefault("_best", [])
        best[:] = [b for b in best if self.rounds - b[3] <= self.BEST_AGE]
        near = max((b for b in best if abs(b[0] - T) <= self.BEST_ROWS * max(b[0], T)), key=lambda b: b[1], default=None)
        if near is None or v >= near[1]:
            if near is not None:
                best.remove(near)
            best.append((T, v, float(used), self.rounds))
            return None
        if v >= self.SLOWER * near[1] or rt <= self.RT_OVER * near[2] or rt - near[2] <= self.eps:
            return None
        self.points = [(T, near[2])]
        self._fit()
        self.how = "best"
        return rt, self.rt(T), near[1]

    def update(self, windows: Sequence[Mapping[str, float]], T: float = 0.0) -> Dict[str, Any]:
        old = self.rt(T)
        self._rt_used = old
        samples, bounds, late_ms, n_late, n_ready = [], [], 0.0, 0, 0
        for w in windows:
            own, late, pred = float(w["own_ms"]), float(w["late_ms"]), float(w["pred_peer_ms"])
            pw = w.get("peer_wait_ms")
            if pw is not None and float(pw) <= self.eps:
                # formhp-prefill4-1027 HOST-SIDE: every partial was in when the host looked -- arrival <= own; the window's
                # late is the host's own read (its cost, HostSide), not the 3080s' round trip
                n_ready += 1
                bounds.append(own - pred)
                continue
            if late > self.eps:
                n_late += 1
                late_ms += late
                samples.append(own + late - pred - float(w.get("pull_ms") or 0.0))
            else:
                bounds.append(own - pred)
        n = len(windows)
        how = "none"
        if n and 2 * n_late >= n and samples:
            self.points.append((float(T), min(LAT_MAX_MS, max(0.0, float(np.median(samples))))))
            self._fit()
            self.measured += 1
            how = "measured"
        elif bounds:
            bnd = max(0.0, float(np.median(bounds)))
            if bnd < self.rt(T):
                self.points.append((float(T), bnd))
                self._fit()
                if self.rt(T) > bnd:  # the fit still promises more than this round allows: shift it down
                    self.a = max(0.0, self.a - (self.rt(T) - bnd))
                how = "bound"
            else:
                how = "kept"
        self.points = self.points[-RT_POINTS:]
        self.rounds += 1
        self.how = how
        return {"old": old, "new": self.rt(T), "how": how, "late_windows": n_late, "windows": n, "late_ms": late_ms,
                "a": self.a, "b": self.b, "ready_windows": n_ready}


# ---------------------------------------------------------------------------------------------------------------------
# formhp-prefill4-1027 HOST-SIDE: the host card's own window costs (its read of the partials, its thread's issue, its ingress)
# ---------------------------------------------------------------------------------------------------------------------
class HostSide:
    """What the host card pays per window that the old model booked as the 3080s' round trip (module doc, HOST-SIDE).

    * ``pull_ms(T)``: the host's read of both 3080s' partials after the later flag, per window, WITHOUT its own cold share's
      ingress -- ``a + b T`` from the rounds' per-window medians of ``pull - host_n x ingress_pe``;
    * ``issue_pe``: host-thread ms per expert of its own cold share (copies + waves queued by this thread), exponential average
      over rounds that streamed at least ``MIN_ISSUE_EXPERTS`` per window on average;
    * ``ingress_pe(blob)``: one streamed blob on the 5090's ingress at ``ingress_gbps`` -- it delays the partials' read.

    Starts at zero (= the old model) until a round measured it."""

    def __init__(self, gbps: Optional[float] = None):
        self.gbps = float(gbps) if gbps else ingress_gbps()
        self.issue_pe = 0.0
        self.issue_rounds = 0
        self.points: List[Tuple[float, float]] = []
        self.a, self.b = 0.0, 0.0
        self.last: Dict[str, Any] = {}

    def ingress_pe(self, blob_bytes: int) -> float:
        return float(blob_bytes) / (self.gbps * 1e6) if blob_bytes > 0 and self.gbps > 0 else 0.0

    def pull_ms(self, T: float) -> float:
        return float(min(LAT_MAX_MS, max(0.0, self.a + self.b * float(T))))

    def update(self, windows: Sequence[Mapping[str, Any]], T: float, blob_bytes: int) -> Dict[str, Any]:
        ipe = self.ingress_pe(blob_bytes)
        pulls, issue, host_n, nw = [], 0.0, 0, 0
        for w in windows:
            p = w.get("pull_ms")
            if p is not None:
                pulls.append(max(0.0, float(p) - ipe * float(w.get("host_n") or 0)))
            if w.get("issue_ms") is not None:
                issue += float(w["issue_ms"])
                host_n += int(w.get("host_n") or 0)
                nw += 1
        how = "none"
        if pulls:
            self.points.append((float(T), float(np.median(pulls))))
            self.points = self.points[-PULL_POINTS:]
            self.a, self.b = _fit_ab(self.points, PULL_FIT_EWMA)
            how = "measured"
        if nw and host_n >= MIN_ISSUE_EXPERTS * nw:
            v = issue / host_n
            # formhp-issueguard-1101: a sample above PER_EXPERT_MAX_MS is a stall, not an issue cost -- formb230j NVFP4 round 1 (25 tokens,
            # cold boot): the host thread blocked on ring slots / its first copies, ~6.8 ms per expert, adopted as the FIRST value, then
            # never measured again (the host got share 0: host_n below MIN_ISSUE_EXPERTS a window) -- the host shunned in every
            # prefill, peer2 carrying up to 79 % (and the split changing per run: the greedy outputs differed run to run). Not folded.
            if v <= PER_EXPERT_MAX_MS:
                self.issue_pe = v if self.issue_rounds == 0 else (1 - ISSUE_EWMA) * self.issue_pe + ISSUE_EWMA * v
                self.issue_rounds += 1
            else:
                self.issue_rejected = getattr(self, "issue_rejected", 0) + 1
        self.last = {"how": how, "pull_windows": len(pulls), "pull_ms": self.pull_ms(T), "issue_pe": self.issue_pe,
                     "ingress_pe": ipe, "host_n": host_n}
        return self.last


# ---------------------------------------------------------------------------------------------------------------------
# the solve
# ---------------------------------------------------------------------------------------------------------------------
def _n_eligible(r: int, n: int, caps: Sequence[int], eligible: Optional[Callable[[int, int], bool]]) -> int:
    """formhp-pfsmall-1028: the cards that can take row ``r`` at all (a ring of 0 is no option); the sort key of
    most-constrained-first. Without ``eligible`` every row has the same count (the order is unchanged)."""
    if eligible is None:
        return 0
    return sum(1 for c in range(n) if int(caps[c]) > 0 and eligible(c, r))


def waterfill(rows: Sequence[int], fixed: Sequence[float], cost: Callable[[int, int], float], caps: Sequence[int],
              eligible: Optional[Callable[[int, int], bool]] = None,
              prefer: Optional[Sequence[int]] = None,
              probe: int = 0) -> Tuple[Dict[int, List[int]], List[float]]:
    """Rows in descending cost (on the host card), each to the card with the smallest ``t_c + cost(c, row)`` within its cap and
    eligibility; ties to ``prefer`` (the 3080s first, the tier rule). With equal costs per card this is water-filling: the cards
    end within one expert of a common level. Returns ({card: rows}, t per card)."""
    n = len(fixed)
    prefer = _prefer(n) if prefer is None else prefer
    t = [float(f) for f in fixed]
    taken = [0] * n
    out: Dict[int, List[int]] = {c: [] for c in range(n)}
    rank = {c: i for i, c in enumerate(prefer)}
    # formhp-pfsmall-1028: rows fewer cards can read go FIRST (most constrained first), the old order within that. formb138
    # round 2 (1728 rows): ~84 of a window's ~189 live cold rows are KV-elastic RESERVE rows (host-only, the trailing row
    # indices); in row order the host first took shared rows up to the 3080s' level and then every reserve row on top --
    # host 165 / 3080s 9 a window, the 3080s waiting 90 % (test_formhp_pfsmall_1028). An unconstrained window is unchanged.
    order = sorted(rows, key=lambda r: (_n_eligible(r, n, caps, eligible), -cost(CARD_HOST, r), r))
    if probe > 0:
        # every non-host card with ring room first takes ``probe`` of the CHEAPEST rows it can read (its rates stay measured)
        rest = list(order)
        for c in prefer:
            if c == CARD_HOST or c >= n:
                continue
            for r in reversed(list(rest)):
                if taken[c] >= min(int(probe), int(caps[c])):
                    break
                if eligible is not None and not eligible(c, r):
                    continue
                t[c] += cost(c, r)
                taken[c] += 1
                out[c].append(int(r))
                rest.remove(r)
        order = rest
    for r in order:
        best, best_key = -1, None
        for c in range(n):
            if taken[c] >= caps[c] or (eligible is not None and not eligible(c, r)):
                continue
            key = (round(t[c] + cost(c, r), 9), rank.get(c, n + c))
            if best_key is None or key < best_key:
                best, best_key = c, key
        if best < 0:  # nobody can take it (caps): the host always can
            best = CARD_HOST
        t[best] += cost(best, r)
        taken[best] += 1
        out[best].append(int(r))
    return out, t


def waterfill_mat(rows: Sequence[int], fixed: Sequence[float], cmat: Any, emat: Any, caps: Sequence[int],
                  prefer: Optional[Sequence[int]] = None,
                  probe: int = 0) -> Tuple[Dict[int, List[int]], List[float]]:
    """formhp-pfpy-1028: :func:`waterfill` on precomputed matrices -- ``cmat[c][i]`` = cost of ``rows[i]`` on card ``c``,
    ``emat[c][i]`` = card ``c`` can read it (None = every card) -- BIT-IDENTICAL to ``waterfill(rows, fixed, cost, caps,
    eligible, prefer, probe)`` (same sort keys, same probe walk, same ``round(t + cost, 9)`` ties, same summation order), without
    a Python call per (card, row). formb141 round 7439 (465 rows, routed): FORMHP-PFPY assign 76.8 ms a round; the split's
    Python was ~70 % of the host-side part (bench: 20.3 ms a round on 48 layers)."""
    n = len(fixed)
    prefer = _prefer(n) if prefer is None else prefer
    rl = [int(r) for r in rows]
    m = len(rl)
    t = [float(f) for f in fixed]
    taken = [0] * n
    out: Dict[int, List[int]] = {c: [] for c in range(n)}
    if m == 0:
        return out, t
    cm = np.asarray(cmat, dtype=np.float64).reshape(n, m)
    capl = [int(x) for x in caps]
    if emat is None:
        ell = None
        nel = np.zeros(m, dtype=np.int64)
    else:
        el = np.asarray(emat, dtype=bool).reshape(n, m)
        nel = (el & (np.asarray(capl) > 0)[:, None]).sum(axis=0)
        ell = el.tolist()
    order = np.lexsort((np.asarray(rl, dtype=np.int64), -cm[CARD_HOST], nel)).tolist()
    cl = cm.tolist()
    rank = {c: i for i, c in enumerate(prefer)}
    rk = [rank.get(c, n + c) for c in range(n)]
    if probe > 0:
        rest = list(order)
        for c in prefer:
            if c == CARD_HOST or c >= n:
                continue
            lim = min(int(probe), capl[c])
            for i in reversed(list(rest)):
                if taken[c] >= lim:
                    break
                if ell is not None and not ell[c][i]:
                    continue
                t[c] += cl[c][i]
                taken[c] += 1
                out[c].append(rl[i])
                rest.remove(i)
        order = rest
    rng_n = range(n)
    for i in order:
        best, bv, brk = -1, 0.0, 0
        for c in rng_n:
            if taken[c] >= capl[c] or (ell is not None and not ell[c][i]):
                continue
            v = round(t[c] + cl[c][i], 9)
            if best < 0 or v < bv or (v == bv and rk[c] < brk):
                best, bv, brk = c, v, rk[c]
        if best < 0:  # nobody can take it (caps): the host always can
            best = CARD_HOST
        t[best] += cl[best][i]
        taken[best] += 1
        out[best].append(rl[i])
    return out, t


class Terms:
    """The per-card terms of one window (ms): ``fixed[c]`` and ``cost(c, row)``; built by :meth:`PfBal.terms`."""

    def __init__(self, fixed: List[float], per_expert: List[float], comp: Optional[List[float]], counts: Optional[Mapping[int, float]],
                 rt: float, dense: float, seeded: Sequence[bool] = ()):
        self.fixed = fixed
        self.per_expert = per_expert  # convert + stall (+ copy when serial) + (stream-all: compute at T)
        self.comp = comp              # routed: compute per lookup
        self.counts = counts
        self.rt = rt
        self.dense = dense
        self.seeded = tuple(seeded)   # ds41-1227: the cards no wide pass of this boot measured yet: their price is the seeds', or a part of it
        self.extra: List[float] = [0.0] * len(fixed)      # what :meth:`PfBal._learn_work` has put on each card's price of an expert here (nothing in a narrow window)
        self.n: Optional[List[int]] = None                # the experts each card was handed at these prices (HostPeerCold._split)

    def cost(self, c: int, r: int) -> float:
        if self.comp is None or self.counts is None:
            return self.per_expert[c]
        return self.per_expert[c] + self.comp[c] * float(self.counts.get(r, 0.0))


# ---------------------------------------------------------------------------------------------------------------------
# P2P of resident experts: evaluated, not executed
# ---------------------------------------------------------------------------------------------------------------------
def p2p_eval(*, late_windows: int, windows: int, late_ms: float, host_own_ms: float, pred_peer_ms: float,
             host_ms_per_expert: float, peer_ms_per_expert: float, blob_bytes: int, gbps: float,
             host_ingress_ms: float, wall_ms: float, peers_cold: int, peers_cold_room: int, n_peers: int = 2) -> Dict[str, Any]:
    """What moving RESIDENT experts between cards over P2P would buy this round (every figure per round, ms).

    Peers late (at least half the windows): 5090 <- 3080 (Basalt's direction). Moving ``x`` ms of SM work off EACH peer shortens
    the late branch by ``x`` and costs the host ``n_peers * x * rho`` (``rho`` = host ms per expert / peer ms per expert); equal at
    ``x = late / (1 + n_peers * rho)``. The experts are ``x / peer_ms_per_expert`` per peer, their blobs land on the 5090's ONE
    ingress (already busy ``host_ingress_ms`` with cold stream + partials). The 3080s' cold share comes first (it moves to the host
    at zero extra bytes: the split does that), so the verdict is ``cold_first`` while they hold any.

    Host late: 5090 -> 3080. The gap ``host_own - pred_peer`` closes at ``x = gap / (1 + 1 / (n_peers *
    rho))`` ms off the host; ``cold_first`` while the 3080s have room for cold rows (zero extra bytes again).

    ``link_bound`` when the blobs' port time exceeds the gain or does not fit the round's idle ingress; ``would_pay`` otherwise --
    the copy itself is not built (this line is the measurement that would justify building it)."""
    out: Dict[str, Any] = {"dir": "none", "experts": 0, "bytes": 0, "link_ms": 0.0, "gain_ms": 0.0, "verdict": "balanced"}
    if windows <= 0 or host_ms_per_expert <= 0 or peer_ms_per_expert <= 0 or gbps <= 0:
        out["verdict"] = "no_rates"
        return out
    rho = host_ms_per_expert / peer_ms_per_expert
    ms_per_byte = 1.0 / (gbps * 1e6)  # GB/s -> bytes per ms = gbps * 1e6
    if 2 * late_windows >= windows and late_ms > 0:
        x = late_ms / (1.0 + n_peers * rho)
        n_e = int(np.ceil(x / peer_ms_per_expert)) * n_peers
        nbytes = n_e * int(blob_bytes)
        link = nbytes * ms_per_byte
        room = max(0.0, wall_ms - host_ingress_ms)
        out.update(dir="to_host", experts=n_e, bytes=nbytes, link_ms=link, gain_ms=x)
        if peers_cold > 0:
            out["verdict"] = "cold_first"
        elif link >= x or link > room:
            out["verdict"] = "link_bound"
        else:
            out["verdict"] = "would_pay"
        return out
    gap = host_own_ms - pred_peer_ms
    if gap <= 0:
        return out
    x = gap / (1.0 + 1.0 / (n_peers * rho))
    n_e = int(np.ceil(x / host_ms_per_expert))
    nbytes = n_e * int(blob_bytes)
    link = nbytes * ms_per_byte  # the blobs for BOTH 3080s pass ONE switch port (0e:08)
    out.update(dir="to_peers", experts=n_e, bytes=nbytes, link_ms=link, gain_ms=x)
    if peers_cold_room > 0:
        out["verdict"] = "cold_first"
    elif link >= x:
        out["verdict"] = "link_bound"
    else:
        out["verdict"] = "would_pay"
    return out


# ---------------------------------------------------------------------------------------------------------------------
# the host's side: terms, marks, the round's line
# ---------------------------------------------------------------------------------------------------------------------
class PfBal:
    """``HostPeerCold.bal``: builds each window's terms from the measured rates (:meth:`terms`), keeps per window three marks on the
    host card's compute stream (window start, own MoE work queued, last partial added) resolved once at the round end, learns the
    round trip and the dense layers' time, and prints the round's line."""

    def __init__(self, *, cuda: bool, gbps: Optional[float] = None, emit=None, estimator: Optional[RoundTripEstimator] = None,
                 rt_on: Optional[bool] = None, copy_mode: Optional[str] = None, dense_overlap: Optional[float] = None,
                 hostside: Optional[bool] = None, peer_wall: Optional[bool] = None):
        self.cuda = bool(cuda)
        self.gbps = float(gbps) if gbps else p2p_gbps()
        self.emit = emit if emit is not None else logger.info
        self.est = estimator if estimator is not None else RoundTripEstimator()
        self.rt_on = bool(_env("FLLIPER_FORMHP_PFBAL_RT", True)) if rt_on is None else bool(rt_on)
        mode = str(_env("FLLIPER_FORMHP_PFBAL_COPY", "stall")) if copy_mode is None else str(copy_mode)
        self.copy_mode = mode if mode in ("stall", "serial") else "stall"
        #: the share of the host's dense layers that runs INSIDE a window (0 = before it, today); the chunk wavefront sets it
        #: from its overlap instrument (``HostPeerCold.bal.dense_overlap = frac``)
        self.dense_overlap = float(_env("FLLIPER_FORMHP_PFBAL_DENSE_OVERLAP", 0.0)) if dense_overlap is None else float(dense_overlap)
        self.dense_ms_tl = SEED_DENSE_MS_PER_TOKEN_LAYER
        self.dense_measured = 0
        #: formhp-prefill-1027: (T, dense ms per layer) of the last rounds -> dense(T) = a + b T per layer (``dense_layer_ms``)
        self.dense_points: List[Tuple[float, float]] = []
        self.dense_a, self.dense_b = 0.0, SEED_DENSE_MS_PER_TOKEN_LAYER
        #: formhp-pfbal-1026: (card, term) -> how often the RATE GUARD rejected a measured term
        self.guarded: Dict[Tuple[int, str], int] = {}
        #: cold experts each 3080 takes first in every window (rates stay measured, PROBE_PER_WINDOW)
        self.probe = PROBE_PER_WINDOW
        #: formhp-prefill4-1027 HOST-SIDE (None = off, the old model): the host's read, issue and ingress in its own terms
        self.hs: Optional[HostSide] = HostSide() if (hostside_enabled() if hostside is None else bool(hostside)) else None
        #: one streamed expert blob (bytes): the construction sets it, every round's end refreshes it
        self.blob_bytes = 0
        #: formhp-peerwall-1028 PEER PRICE SCALE (False = off, the old prices): per card, the factor on a 3080's resident and
        #: per-expert terms (the host's entry stays 1), the last sample's ratio and the samples folded
        self.peer_wall_on = peer_wall_scale_enabled() if peer_wall is None else bool(peer_wall)
        self.peer_scale = [1.0, 1.0, 1.0]
        self.peer_ratio: List[Optional[float]] = [None, None, None]
        self.peer_scale_n = [0, 0, 0]
        #: per card: (rows, cold experts, predicted SM ms) of the last rounds, newest last -- the 3080 publishes its measurement
        #: of a round after the host's round end, the host reads it with the next round's frozen table
        self._pw_pending: List[List[Tuple[int, int, float]]] = [[], [], []]
        self._pw_seen = [0.0, 0.0, 0.0]
        #: formhp-npeer-1104: the cards these per-card lists cover (3 = the v2 board; ``_cards(n)`` grows them for a larger board)
        self.n_cards = 3
        #: nemochonk-422b-1224 PEER WORK: ms a cold expert takes on a partner beyond its price, learnt from its own stamps (:meth:`_learn_work`); round -> per card (the window's
        #: price without it, the cold experts it was handed a window)
        self.work_on = peer_work_enabled()
        self.work_extra = [0.0, 0.0, 0.0]
        self._work_pred: Dict[int, List[Tuple[float, float]]] = {}
        self._work_last = -1
        self._win: List[Dict[str, Any]] = []
        #: the windows of this pass another rule has split (:meth:`other_window`): layer -> each partner's price in ms, and the terms by a window's rows
        self._others: Dict[int, List[float]] = {}
        self._others_at: Optional[Dict[int, Terms]] = None
        self._t0: Optional[float] = None
        self.rounds = 0
        self.last_line = ""
        self.last: Dict[str, Any] = {}

    @property
    def lat_ms(self) -> float:
        return self.est.lat_ms

    def _cards(self, n: int) -> None:
        """formhp-npeer-1104: grow the per-card lists to ``n`` cards (a new card starts unscaled and unmeasured; never shrinks)."""
        n = int(n)
        while self.n_cards < n:
            self.peer_scale.append(1.0)
            self.peer_ratio.append(None)
            self.peer_scale_n.append(0)
            self._pw_pending.append([])
            self._pw_seen.append(0.0)
            self.work_extra.append(0.0)
            self.n_cards += 1

    def _learn_work(self) -> None:
        """nemochonk-422b-1224: what a partner's window takes by its OWN clock ("request seen" -> "answer out", formhp_rtsplit.LARGE_WORK) against what the split had priced for it.

        Device nacht35: the split saw every card done at 47 ms a window; the V100a's windows took 62 (its copies out of RAM at 3.2 GB/s are priced by the stall of its compute
        stream, which does not see them), it was given 12 cold experts a window at 2.5 ms each, the 5090 takes one in 0.6 -- and the 5090 stood 1.3 s of every 3.9-s pass waiting.
        The excess goes onto the partner's price per cold expert -- not onto its fixed time: an excess that shrinks with the share it was taken from made the split swing between
        everything and nothing (the test of this rule). Never below 0: a partner that is faster than its price keeps the price (a 3080's stamp is written when its last launch is out,
        not when the card is done)."""
        if not self.work_on:
            return
        try:
            from flliper.srt import formhp_rtsplit as _rt

            for rnd, work in list(_rt.LARGE_WORK):
                pred = self._work_pred.get(int(rnd))
                if int(rnd) <= self._work_last or pred is None:
                    continue
                self._work_last = int(rnd)
                for seat, ms in work.items():
                    c = int(seat) + 1
                    if 0 < c < len(pred) and pred[c] is not None and c < len(self.work_extra) and 0.0 < float(ms) < 60000.0 and pred[c][1] > 0:
                        want = min(WORK_MAX_MS, max(0.0, (float(ms) - pred[c][0]) / max(WORK_SHARED_BY, pred[c][1])))
                        self.work_extra[c] += WORK_EWMA * min(1.0, pred[c][1] / 4.0) * (want - self.work_extra[c])      # (one or two experts say little about an expert)
        except Exception:  # noqa: BLE001 -- no stamps: the prices as they are
            logger.debug("%s: the partners' own window times could not be read", MARK, exc_info=True)

    def _work_field(self) -> str:
        return "peer_work=" + (",".join(f"{_name(c)}:+{self.work_extra[c]:.2f}/e" for c in _peers(self.n_cards)) if self.work_on else "off")

    # -- the solve's inputs --------------------------------------------------------------------------------------------
    def terms(self, tab: np.ndarray, T: int, counts: Optional[Mapping[int, float]], *, rt_T: Optional[float] = None) -> Terms:
        """Per-card terms of a window of ``T`` rows from the rates table ``tab`` (RateModel.table(), frozen for the round)."""
        from flliper.srt.layers.moe.formhp_peer_cold import ST_CAP, ST_COMP, ST_CONV, ST_CET, ST_H2D, ST_N, ST_RES, ST_STALL, ST_VALID

        nc = int(tab.shape[0])   # formhp-npeer-1104: the board's cards (3 = the v2 board)
        self._cards(nc)

        rt = (self.est.rt(T) if rt_T is None else float(rt_T)) if self.rt_on else 0.0
        dense = self.dense_layer_ms(T) * max(0.0, min(1.0, self.dense_overlap))
        fixed, per, comp, more = [], [], [], []
        # nemochonk-422b-1223 SLOW LINK: "stall" prices a copy only by what the compute stream waited -- it hides behind the window's work. On a link far below
        # the other partners' it cannot (the x2 V100: 5.1 ms an expert, 523 of them = 2.7 s of a 4.25 s round; every other card waited for it): what is left of the copy itself (late_copy_ms)
        h2ds = [float(tab[c, ST_H2D]) for c in range(nc) if c != CARD_HOST and tab[c, ST_N] > 0 and tab[c, ST_H2D] > 0]
        slow = SLOW_LINK_FACTOR * min(h2ds) if h2ds else float("inf")
        for c in range(nc):
            measured = tab[c, ST_N] > 0
            conv = float(tab[c, ST_CONV]) if measured else _seed(SEED_CONV_MS, c)
            cet = float(tab[c, ST_CET]) if (measured and tab[c, ST_CET] > 0) else _seed(SEED_CET_MS, c)
            extra = float(tab[c, ST_H2D]) if self.copy_mode == "serial" else max(0.0, float(tab[c, ST_STALL]))
            res = float(tab[c, ST_RES])
            # formhp-pfbal-1026 RATE GUARD (formb59): an absurd measured term prices with its seed, by name
            if cet > RATE_SANE_FACTOR * max(1.0, float(self.blob_bytes) / SEED_BLOB_BYTES) * _seed(SEED_CET_MS, c):
                self._guard(c, "cet_ms_per_expert_row", cet, _seed(SEED_CET_MS, c))
                cet = _seed(SEED_CET_MS, c)
            if conv > PER_EXPERT_MAX_MS:
                self._guard(c, "convert_ms_per_expert", conv, _seed(SEED_CONV_MS, c))
                conv = _seed(SEED_CONV_MS, c)
            if extra > PER_EXPERT_MAX_MS and self.copy_mode != "serial":
                self._guard(c, "stall_ms_per_expert", extra, 0.0)
                extra = 0.0
            slow_copy = c != CARD_HOST and measured and float(tab[c, ST_H2D]) > slow
            if res > RATE_SANE_FACTOR * SEED_RES_MS_PER_TOKEN_LAYER:
                self._guard(c, "resident_ms_per_token_layer", res, SEED_RES_MS_PER_TOKEN_LAYER)
                res = SEED_RES_MS_PER_TOKEN_LAYER
            # formhp-peerwall-1028 PEER PRICE SCALE: a 3080's SM terms (residents, per expert) x its measured / predicted
            # factor; its round trip rt stays as learnt (RoundTripEstimator: the arrival beyond the predicted SM finish)
            if slow_copy:
                extra = max(extra, late_copy_ms(float(tab[c, ST_H2D]), res * float(T), conv + cet * float(T), float(tab[c, ST_CAP])))
            sc = self.peer_scale[c] if (self.peer_wall_on and c != CARD_HOST) else 1.0
            f = sc * res * float(T) + (dense if c == CARD_HOST else rt)
            more.append(self.work_extra[c] if c != CARD_HOST and self.work_on and int(T) >= WORK_MIN_ROWS else 0.0)
            extra += more[c] / max(1e-6, sc)
            # formhp-prefill4-1027 HOST-SIDE: the host's read of the partials is its own window time, each expert it streams
            # costs its thread the issue and its ingress the blob (which the read shares)
            hs_pe = 0.0
            if c == CARD_HOST and self.hs is not None:
                f += self.hs.pull_ms(T)
                ipe = float(self.hs.issue_pe)
                # formhp-issueguard-1101: the same RATE GUARD as convert / stall (formb59): an absurd issue cost prices with its seed (0)
                if ipe > PER_EXPERT_MAX_MS:
                    self._guard(c, "issue_ms_per_expert", ipe, 0.0)
                    ipe = 0.0
                hs_pe = ipe + self.hs.ingress_pe(self.blob_bytes)
            fixed.append(f)
            if counts is None:
                per.append(sc * (conv + extra + cet * float(T)) + hs_pe)
            else:
                per.append(sc * (conv + extra) + hs_pe)
                comp.append(sc * float(tab[c, ST_COMP]))
        tm = Terms(fixed, per, None if counts is None else comp, counts, rt, dense, seeded=[not tab[c, ST_N] > 0 or tab[c, ST_VALID] < 0 for c in range(nc)])
        tm.extra = more
        return tm

    def _guard(self, card: int, term: str, measured: float, seed: float) -> None:
        """Name a rejected measured term (first time per card and term, then every 4096th): ``FORMHP-PFBAL RATE-GUARD``."""
        key = (int(card), term)
        n = self.guarded.get(key, 0) + 1
        self.guarded[key] = n
        if n == 1 or n % 4096 == 0:
            logger.warning("%s RATE-GUARD card=%s term=%s measured=%.6g seed=%.6g n=%d (rejected: more than %gx the seed / %g ms "
                           "per expert -- a small-sample or unit error, the seed prices this card)", MARK,
                           _name(card) if card >= 0 else card, term, measured, seed, n,
                           RATE_SANE_FACTOR, PER_EXPERT_MAX_MS)

    def note_dense(self, dense_card_ms: float, tokens: int, layers: float) -> None:
        """The round's dense layers on the host card (PrefillClock dense_card_ms) -> the per-layer fit a + b T (formhp-prefill-1027)
        and, for the line, ms per token-layer (exponential average)."""
        if dense_card_ms > 0 and tokens > 0 and layers > 0:
            v = float(dense_card_ms) / (float(tokens) * float(layers))
            self.dense_ms_tl = v if self.dense_measured == 0 else (1 - DENSE_EWMA) * self.dense_ms_tl + DENSE_EWMA * v
            self.dense_measured += 1
            self.dense_points.append((float(tokens), float(dense_card_ms) / float(layers)))
            self.dense_points = self.dense_points[-DENSE_POINTS:]
            self._fit_dense()

    def _fit_dense(self) -> None:
        pts = self.dense_points
        n = len(pts)
        if n == 0:
            self.dense_a, self.dense_b = 0.0, SEED_DENSE_MS_PER_TOKEN_LAYER
            return
        t = np.array([p[0] for p in pts], dtype=np.float64)
        v = np.array([p[1] for p in pts], dtype=np.float64)
        w = np.array([(1.0 - DENSE_FIT_EWMA) ** (n - 1 - i) for i in range(n)])
        if n >= 2 and t.max() >= 1.5 * max(1.0, t.min()):
            sw = w.sum()
            tm, vm = (w * t).sum() / sw, (w * v).sum() / sw
            var = (w * (t - tm) ** 2).sum()
            b = max(0.0, (w * (t - tm) * (v - vm)).sum() / var) if var > 0 else 0.0
            a = vm - b * tm
            if a < 0:  # never a negative fixed part: through the origin
                a, b = 0.0, max(0.0, (w * t * v).sum() / max(1e-12, (w * t * t).sum()))
            self.dense_a, self.dense_b = float(a), float(b)
        else:  # one size seen: its fixed part with the seed's slope (a small round must not price a big one per token)
            b = SEED_DENSE_MS_PER_TOKEN_LAYER
            self.dense_a = float(max(0.0, (w * (v - b * t)).sum() / w.sum()))
            self.dense_b = b

    def dense_layer_ms(self, T: float) -> float:
        """ms of ONE dense layer for a ``T``-row chunk on the host card: a + b T (seed per token-layer until a round measured); beyond :data:`REACH` times the widest round of the fit it goes on with the seed's
        slope: sixteen questions of 20 to 45 rows would else price the next prompt by the noise between them."""
        t = min(float(T), REACH * max(p[0] for p in self.dense_points)) if self.dense_points else float(T)
        return float(max(0.0, self.dense_a + self.dense_b * t + SEED_DENSE_MS_PER_TOKEN_LAYER * (float(T) - t)))

    # -- the marks ------------------------------------------------------------------------------------------------------
    def mark(self) -> Any:
        if not self.cuda:
            return time.perf_counter()
        import torch

        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        return ev

    def _ms(self, a: Any, b: Any) -> float:
        if not self.cuda:
            return (float(b) - float(a)) * 1000.0
        return float(a.elapsed_time(b))

    def window(self, layer: int, m0: Any, m_own: Any, m_coll: Any, finish: Optional[Sequence[float]], lat_used: float,
               terms: Optional[Terms] = None, *, peer_wait_ms: Optional[float] = None, pull_ms: Optional[float] = None,
               issue_ms: Optional[float] = None, host_n: int = 0, hand: Sequence[Tuple[Any, Any]] = ()) -> None:
        """One split window: its marks and the split's projected finish per card (host, peer1, peer2; with ``lat_used`` in the
        peers' fixed term). formhp-prefill4-1027 HOST-SIDE (host-thread ms, None = not measured): ``peer_wait_ms`` the host
        waited for a 3080's flag in this window's collects, ``pull_ms`` its read after the later flag, ``issue_ms`` its thread
        on its own cold share of ``host_n`` experts. ds41-1227: ``hand`` = pairs of marks around what a wavefront does for an earlier range inside the window (it waits for the CPU's part, the
        card computes the range's dense of the next layer): no partner is late in there. Counted as theirs, the first wide pass of DeepSeek-V4.1's start 29 learnt a round trip of 85 ms a window, and
        the next one sent 5 202 of 6 129 loaded experts to the 5090: 4.9 s instead of 3.7."""
        if m0 is None or m_own is None or m_coll is None or not finish:
            return
        if len(self._win) >= 4096:  # nobody ended a round (instrument path broken): never grow without bound
            self._win.clear()
        if not self._win:
            self._t0 = time.perf_counter()
        self._win.append({"layer": int(layer), "m": (m0, m_own, m_coll), "fin": [float(v) for v in finish],
                          "lat": float(lat_used), "terms": terms, "peer_wait_ms": peer_wait_ms, "pull_ms": pull_ms,
                          "issue_ms": issue_ms, "host_n": int(host_n), "hand": tuple(hand)})

    # -- the windows this split has no part in -----------------------------------------------------------------------------
    def pass_begins(self, rows: int) -> None:
        """In front of a pass's first window: nothing of another pass is left. One of too few rows is no sample (:meth:`_peer_wall_update`), its windows are not priced."""
        from flliper.srt.layers.moe.formhp_peer_cold import MIN_RATE_ROWS

        self._others.clear()
        self._others_at = {} if (self.peer_wall_on or self.work_on) and int(rows) >= MIN_RATE_ROWS else None

    def other_window(self, layer: int, tab: np.ndarray, T: int, split: Mapping[int, Sequence[int]], counts: Optional[Mapping[int, float]]) -> None:
        """A window whose experts another rule has handed out (FORMHP-PFLEVEL), or that streams none: what it takes every partner, by this split's prices.

        A partner measures its time over the whole pass, so the prediction it is held against has to be the whole pass's, too. DeepSeek-V4.1 computes all rows of a prompt in the first half of its layers and a few in
        the second: of a short pass this split saw the 20 narrow windows only, foretold 22 ms, 170 were measured, and ``peer_wall_scale`` stood at its bound of 3 for the prompts that followed. The cards seemed to need three
        times as long as they do, so FORMHP-PFHYB found nothing that was better left to the processor.

        A price that cannot be made leaves the window out: the pass does not have all its windows then and is no sample."""
        if self._others_at is None:
            return
        try:
            tm = self._others_at.get(int(T))
            if tm is None:
                tm = self._others_at[int(T)] = self.terms(tab, int(T), {}, rt_T=0.0)
            ms = [0.0] * int(tab.shape[0])
            for c in _peers(len(ms)):
                mine = split.get(c, ())
                looks = sum(float(counts.get(r, 0.0)) for r in mine) if counts else 0.0
                ms[c] = float(tm.fixed[c]) + len(mine) * (float(tm.per_expert[c]) - tm.extra[c]) + float(tm.comp[c]) * looks      # (without what the learner has added: end_round)
            self._others[int(layer)] = ms
        except Exception:  # noqa: BLE001 -- an instrument never breaks the window
            logger.debug("%s: a window of another rule could not be priced", MARK, exc_info=True)

    def round_wall_ms(self) -> float:
        """Host-thread ms since the round's first split window was marked (0 before one was)."""
        return (time.perf_counter() - self._t0) * 1000.0 if (self._t0 is not None and self._win) else 0.0

    # -- formhp-peerwall-1028 PEER PRICE SCALE -------------------------------------------------------------------------
    def _peer_wall_update(self, rates: Any, tokens: int, split: Mapping[str, int], pred_sm: Optional[np.ndarray], seeded: Sequence[bool] = ()) -> None:
        """Fold each 3080's newest measured round into its price scale, then queue this round's prediction.

        The measurement is the 3080's own SM time of a round (resident + convert + compute + copy stall, CUDA events, ``ST_M_RES
        + ST_M_COLD`` on the board), the prediction the split's for the same terms: per window its finish minus the round trip
        it priced. The round trip is NOT in either: it is the arrival beyond the SM finish, which RoundTripEstimator learns
        from the host's own marks -- a scale on it would chase the same gap twice. Nor is the 3080's wall (``FORMHP-PREFILLCLOCK
        wall_ms``): it runs from its first request to its last partial and so carries the host's dense layers and its wait for
        the requests (formb154 ``boot_..._b9ac7eed6d_1028_160733``, round 1889, 1441 rows: wall 1214.1 ms, of it wait 1070.9,
        against pred 825.0 of which rt 664.7; over the boot's 168 sampled rounds the SM ratio is median 0.98, p10 0.76, p90 1.05
        -- the wall / pred ratio 1.47 is the round, not the 3080's price). The board row is the round the 3080 ran before this one (the table froze at this round's start); it is
        matched to its pending prediction by its rows. Of the windows another rule has split the prediction comes from :meth:`other_window`; a pass one of whose windows has none is no sample. Gates as the rate table's (MIN_RATE_ROWS rows, MIN_RATE_EXPERTS cold
        experts on that 3080). EWMA (``PEER_WALL_EWMA``) of the ratio, multiplicative (the prediction already carries the
        scale), within [PEER_WALL_MIN, PEER_WALL_MAX]. ds41-1227: a prediction from the seeds (``seeded``) is no sample: that round
        measures the rates themselves, and a scale learnt against another model's seeds lay on top of them for several prompts
        (start 29: r = 7.9 -> scale 3.0 after one round, 2.6 two rounds later)."""
        if not self.peer_wall_on:
            return
        from flliper.srt.layers.moe.formhp_peer_cold import MIN_RATE_EXPERTS, MIN_RATE_ROWS, ST_M_COLD, ST_M_N, ST_M_RES, ST_M_TOK

        self._cards(int(getattr(rates, "shape", (self.n_cards,))[0]))
        for c in _peers(self.n_cards):   # formhp-npeer-1104: every peer card (v2: peer1, peer2)
            name = _name(c)
            pend = self._pw_pending[c]
            try:
                n_meas = float(rates[c, ST_M_N])
                if n_meas > self._pw_seen[c]:
                    self._pw_seen[c] = n_meas
                    tok = int(round(float(rates[c, ST_M_TOK])))
                    meas = float(rates[c, ST_M_RES]) + float(rates[c, ST_M_COLD])
                    hit = next((i for i in range(len(pend) - 1, -1, -1) if pend[i][0] == tok), None)
                    if hit is not None:
                        rows, n_cold, pred = pend[hit]
                        del pend[: hit + 1]
                        if rows >= MIN_RATE_ROWS and n_cold >= MIN_RATE_EXPERTS and pred > 0 and meas > 0:
                            ratio = meas / pred
                            sc = self.peer_scale[c]
                            sc = (1.0 - PEER_WALL_EWMA) * sc + PEER_WALL_EWMA * sc * ratio
                            self.peer_scale[c] = min(PEER_WALL_MAX, max(PEER_WALL_MIN, sc))
                            self.peer_ratio[c] = ratio
                            self.peer_scale_n[c] += 1
            except Exception:  # noqa: BLE001 -- an unreadable board row keeps the scale, never breaks the round
                pass
            if pred_sm is not None and not (c < len(seeded) and seeded[c]):
                pend.append((int(tokens), int(split.get(name, 0)), float(pred_sm[c])))
                del pend[:-PEER_WALL_PENDING]

    def _pw_field(self) -> str:
        if not self.peer_wall_on:
            return "peer_wall_scale=off"
        parts = []
        for c in _peers(self.n_cards):
            name = _name(c)
            r = self.peer_ratio[c]
            parts.append(f"{name}:{self.peer_scale[c]:.3f}(r={'-' if r is None else f'{r:.2f}'},n={self.peer_scale_n[c]})")
        return "peer_wall_scale=" + ",".join(parts)

    def _hs_field(self, hsu: Optional[Mapping[str, Any]], upd: Mapping[str, Any]) -> str:
        if self.hs is None or hsu is None:
            return "host_side=off"
        return (f"host_side=pull_ms:{hsu['pull_ms']:.2f}({hsu['how']};a={self.hs.a:.2f},b={self.hs.b * 1000.0:.4f}/1k),"
                f"issue_pe_ms:{hsu['issue_pe']:.4f},ingress_pe_ms:{hsu['ingress_pe']:.4f},host_n:{hsu['host_n']},"
                f"ready:{upd.get('ready_windows', 0)}/{upd.get('windows', 0)}")

    # -- the round ------------------------------------------------------------------------------------------------------
    def end_round(self, *, round_no: int, tokens: int, wall_ms: float, mode: str, split: Mapping[str, int],
                  resident: Mapping[str, int], host_meas_ms: float, host_ingress_ms: float, rates: Any,
                  blob_bytes: int, peers_cold_room: int, cap_bound: int = 0, windows: int = 0) -> str:
        """Resolve the round's marks (the caller synchronized), update the round trip, emit the line. ``windows`` = the pass's windows: only a pass all of whose windows have a price says what a partner's
        time is over its price; 0 = the caller does not know."""
        from flliper.srt.layers.moe.formhp_peer_cold import CARD_HOST as _H, CARD_P1 as _P1, ST_CAP, ST_M_COLD, ST_M_N, ST_M_RES, ST_RES

        wins, self._win = self._win, []
        others, self._others = self._others, {}
        rows = []
        nc = int(rates.shape[0]) if hasattr(rates, "shape") else 3   # formhp-npeer-1104: the board's cards (3 = the v2 board)
        self._cards(nc)
        pred = np.zeros(nc, dtype=np.float64)
        fixed = np.zeros(nc, dtype=np.float64)
        per = np.zeros(nc, dtype=np.float64)
        rt_sum = dense_sum = 0.0
        pred_sm = np.zeros(nc, dtype=np.float64)  # formhp-peerwall-1028: each card's predicted SM ms (without the round trip)
        n_terms = 0
        for w in wins:
            try:
                m0, mo, mc = w["m"]
                own, late = self._ms(m0, mo), self._ms(mo, mc) - sum(self._ms(a, b) for a, b in w.get("hand", ()))
            except Exception:  # noqa: BLE001 -- an unreadable event pair drops that window, never the round
                continue
            fin = w["fin"]
            pp = max(fin[1:]) - w["lat"] if len(fin) > 1 else 0.0
            row = {"own_ms": own, "late_ms": max(0.0, late), "pred_peer_ms": pp}
            if self.hs is not None:  # formhp-prefill4-1027 HOST-SIDE: what the host's thread measured in this window
                row.update(peer_wait_ms=w.get("peer_wait_ms"), pull_ms=w.get("pull_ms"), issue_ms=w.get("issue_ms"),
                           host_n=w.get("host_n", 0))
            rows.append(row)
            pred[: min(len(fin), nc)] += np.asarray(fin[:nc], dtype=np.float64)
            tm = w.get("terms")
            if tm is not None:
                fixed[: min(len(tm.fixed), nc)] += np.asarray(tm.fixed[:nc], dtype=np.float64)
                per[: min(len(tm.per_expert), nc)] += np.asarray(tm.per_expert[:nc], dtype=np.float64)
                rt_sum += tm.rt
                dense_sum += tm.dense
                pred_sm[: min(len(fin), nc)] += np.asarray(fin[:nc], dtype=np.float64) - float(tm.rt)
                if tm.n is not None:      # (the scale below and the next sample both compare with the price WITHOUT the extra)
                    pred_sm -= np.asarray(tm.extra, dtype=np.float64) * np.asarray(tm.n, dtype=np.float64)
                n_terms += 1
        nw = len(rows)
        n_all = nw + len(others)
        priced = bool(nw) and n_terms == nw and n_all >= int(windows)
        for ms in others.values():
            pred_sm += np.asarray(ms[:nc], dtype=np.float64)
        if self.work_on and int(tokens) >= WORK_MIN_ROWS and priced:
            _n = [float(split.get(_name(c), 0)) for c in range(nc)]
            _sd = next((w["terms"].seeded for w in wins if w.get("terms") is not None), ())
            self._work_pred[int(round_no)] = [None if c < len(_sd) and _sd[c] else (float(v) / n_all, float(n) / n_all) for c, (v, n) in enumerate(zip(pred_sm, _n))]      # (ds41-1227: from the seeds: no sample)
            while len(self._work_pred) > 32:
                self._work_pred.pop(next(iter(self._work_pred)))
        self._learn_work()
        self._peer_wall_update(rates, int(tokens), split, pred_sm if priced else None,
                               next((w["terms"].seeded for w in wins if w.get("terms") is not None), ()))
        if blob_bytes > 0:
            self.blob_bytes = int(blob_bytes)
        upd = self.est.update(rows, float(tokens))
        if nw and wall_ms and float(wall_ms) > 0:
            took = self.est.back_to_best(float(tokens), float(tokens) * 1000.0 / float(wall_ms))
            if took is not None:
                upd["new"], upd["how"], upd["a"], upd["b"] = took[1], f"best:{took[0]:.1f}->{took[1]:.1f}@{took[2]:.0f}tok_s", self.est.a, self.est.b
        hsu = self.hs.update(rows, float(tokens), self.blob_bytes) if self.hs is not None else None
        own_sum = float(sum(r["own_ms"] for r in rows))
        pp_sum = float(sum(r["pred_peer_ms"] for r in rows))
        try:
            def per_expert(card: int, res: int) -> float:
                return float(rates[card, ST_RES]) * float(tokens) / max(1, int(res))

            h_pe = per_expert(_H, int(resident.get("host", 0)))
            p_pe = per_expert(_P1, int(resident.get("peer1", 0)))
        except Exception:  # noqa: BLE001
            h_pe = p_pe = 0.0
        ev = p2p_eval(late_windows=upd["late_windows"], windows=upd["windows"], late_ms=upd["late_ms"], host_own_ms=own_sum,
                      pred_peer_ms=pp_sum, host_ms_per_expert=h_pe, peer_ms_per_expert=p_pe, blob_bytes=int(blob_bytes),
                      gbps=self.gbps, host_ingress_ms=float(host_ingress_ms), wall_ms=float(wall_ms),
                      peers_cold=sum(int(split.get(_name(c), 0)) for c in _peers(nc)), peers_cold_room=int(peers_cold_room))
        self.rounds += 1
        self.last = {"update": upd, "eval": ev, "pred": pred.tolist(), "own_ms": own_sum, "windows": nw, "rt_priced_ms": float(rt_sum)}  # formhp-rtsplit-1106: FORMHP-RTSPLIT prints the split's priced rt beside the stamped one
        tot = sum(int(split.get(_name(c), 0)) for c in range(nc))

        def card(name: str, c: int, meas: str) -> str:
            n = int(split.get(name, 0))
            pe = per[c] / nw if nw else 0.0
            return (f"{name}=fixed_ms:{fixed[c]:.1f},per_expert_ms:{pe:.4f},cold:{n},share_pct:"
                    f"{100.0 * n / tot if tot else 0.0:.1f},res:{int(resident.get(name, 0))},pred_ms:{pred[c]:.1f},{meas}")

        def peer_meas(c: int) -> str:
            try:
                if float(rates[c, ST_M_N]) > 0:
                    return f"meas_ms:{float(rates[c, ST_M_RES]) + float(rates[c, ST_M_COLD]):.1f}(prev)"
            except Exception:  # noqa: BLE001
                pass
            return "meas_ms:-"

        # formhp-pfbal2-1031: the before / after of the balance in the line -- each 3080's busy share of the round (its measured SM ms of
        # the PREVIOUS round over this round's wall: wait = 100 - busy), the cold share it holds and its ring cap (ST_CAP); the host's
        # cold share before the stall fix is the formb227 14 % (peers) / 72 % (host) of round 9
        def _busy(c: int) -> str:
            try:
                if float(rates[c, ST_M_N]) > 0 and wall_ms > 0:
                    return f"{100.0 * (float(rates[c, ST_M_RES]) + float(rates[c, ST_M_COLD])) / float(wall_ms):.0f}"
            except Exception:  # noqa: BLE001
                pass
            return "-"

        def _cap(c: int) -> str:
            try:
                return str(int(rates[c, ST_CAP]))
            except Exception:  # noqa: BLE001
                return "-"

        try:
            from flliper.srt.layers.moe import formhp_peer_cold as _fpc

            pf2 = (f"pfbal2=peer_wave:{_fpc.peer_wave()},stall_fix:{'on' if _fpc.stall_fix_on() else 'off'},"
                   f"peer_busy_pct:{'/'.join(_busy(c) for c in _peers(nc))},peer_cap:{'/'.join(_cap(c) for c in _peers(nc))},peer_cold_pct:"
                   f"{100.0 * sum(int(split.get(_name(c), 0)) for c in _peers(nc)) / tot if tot else 0.0:.1f}")
        except Exception:  # noqa: BLE001 -- an instrument
            pf2 = "pfbal2=-"
        line = (f"{MARK} round={round_no} tokens={tokens} mode={mode} windows={nw} copy={self.copy_mode} "
                f"dense_overlap={self.dense_overlap:.2f} dense_ms={dense_sum:.1f} "
                f"dense_fit=a:{self.dense_a:.3f},b:{self.dense_b * 1000.0:.4f}/1k,n:{len(self.dense_points)} "
                f"rt={'on' if self.rt_on else 'off'} "
                f"{card('host', 0, f'own_ms:{own_sum:.1f},meas_ms:{host_meas_ms:.1f}')} "
                f"{' '.join(card(_name(c), c, peer_meas(c)) for c in _peers(nc))} cap_bound={int(cap_bound)} "
                f"rate_guard={sum(self.guarded.values())} probe={self.probe} {pf2} {self._pw_field()} {self._work_field()} "
                f"late_windows={upd['late_windows']}/{upd['windows']} late_ms={upd['late_ms']:.1f} "
                f"rt_ms={upd['old']:.2f}->{upd['new']:.2f}({upd['how']};a={upd['a']:.2f},b={upd['b'] * 1000.0:.4f}/1k) "
                f"rt_priced_ms={rt_sum:.1f} "
                f"{self._hs_field(hsu, upd)} "
                f"p2p=dir:{ev['dir']},experts:{ev['experts']},mib:{ev['bytes'] / 2**20:.0f},link_ms:{ev['link_ms']:.1f},"
                f"gain_ms:{ev['gain_ms']:.1f},verdict:{ev['verdict']},built:0 p2p_gbps={self.gbps:.2f} "
                f"(the round's cold experts water-filled over the cards: t = fixed + n x per_expert; fixed = residents (+ the "
                f"host's dense x dense_overlap, + a 3080's round trip rt); per_expert = convert + copy stall (copy=serial: the "
                f"whole copy) + compute at the round's rows; pred = the solve's ms incl. rt, own = the host card's own MoE branch "
                f"measured, meas = measured (peers: their previous round); peer_wall_scale = the factor on a 3080's resident and "
                f"per-expert terms, an average of its measured SM ms (resident + convert + compute + copy stall) over the split's "
                f"prediction of them (r = the last sample, n = samples; never below 1, never above 3; rt stays apart); late = "
                f"the host's compute stream waiting for the "
                f"3080s' partials; p2p = resident experts a P2P move would need to equalize -- evaluated, not executed; host_side = the "
                f"host's own read of the partials per window (pull, without its cold share's ingress), its thread's issue ms and "
                f"ingress ms per streamed expert, in ITS terms; ready = windows whose partials were in before the host looked: "
                f"a bound for rt, not a sample)")
        self.last_line = line
        try:
            self.emit(line)
        except Exception:  # noqa: BLE001
            pass
        return line
