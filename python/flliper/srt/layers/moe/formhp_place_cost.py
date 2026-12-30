# SPDX-License-Identifier: Apache-2.0
"""formhp-coldstart-1029 stage 1: the host <-> 3080 placement by a MEASURED cost model per card, not by hit count or datasheet bandwidth.

The placement is by bandwidth (29.10.), by that of the GEMM and not only by that of the
memory: the cards are weighted by a measured cost model, ``t(card, rows) = fixed + touched experts x t_expert(card, rows)``,
and the goal is ``min over placements of max over the cards of t`` per layer, for the decode classes bs1 and bs6 separately.

Physics: a decode round gives each expert 1-8 rows, so the expert kernels are latency / bandwidth bound: a 2.64 MiB expert is 1.5 us at
1792 GB/s (5090) and 3.5 us at 760 GB/s (3080), as long as the per-kernel fixed cost -- the seeds below: ~74-89 us per layer, the Marlin chain's
launch / sync chain (GRAPHCLOCK host_tier 110 us per layer at bs1 with host_experts_med=14) -- dominates. With hundreds of rows per expert (prefill)
the kernel is compute bound and the 3080's W4A16 (~60 TFLOPS) is far slower than the 5090's FP4/FP8 tensor cores: the 3080 share must be smaller
there (not modelled here: this model drives DECODE placement only).

What is measured and what is a SEED (``PlaceCost.seed``); every seed is replaced by a measured table through ``FLLIPER_FORMHP_PLACE_COST``:
  host fixed 89 us            seed: GRAPHCLOCK host_tier 110 us - 14 experts x 1.5 us (formb183l, host_experts_med=14)
  host t_expert 1.5 / 1.8 us  seed: 2.64 MiB / 1792 GB/s at 8 rows; 48 rows NOT MEASURED (kernel grows with rows)
  peer fixed 74 us            seed: ``MarlinTierExperts.call_bf16`` 73.7 us per layer at bs1 (formb178d)
  peer t_expert 3.5 / 4.2 us  seed: 2.64 MiB / 760 GB/s at 8 rows; 48 rows NOT MEASURED
  D2D exchange price          not in the model: a swap must beat ``min_gain_frac`` of the layer time (the price of a D2D BAR1 move is T4's)
Missing measurement points (named for the next boot): t_expert(rows) of the real kernels at 8 and 48 rows on both card types (HOSTSPLIT stamps
for the 5090, FORMHP-PEERGRAPH split_gemm1/act/gemm2/epilog for the 3080), the fixed cost split of host_tier and peer call.

Result with the seeds (unit tests): the per-expert part is small against the fixed part at decode, so the optimum moves a few experts only;
the controller acts when the predicted gain is above ``min_gain_frac`` and never worsens either decode class.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np

__all__ = ["CardCost", "PlaceCost", "expected_touched", "layer_times", "plan_cost_pairs", "place_cost_on"]


def place_cost_on() -> bool:
    """FLLIPER_FORMHP_PLACE_COST_ON (default on): host <-> 3080 exchanges are decided by the cost model (the strict 5090 > 3080 order is off)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_PLACE_COST_ON.get())
    except Exception:  # noqa: BLE001
        return os.environ.get("FLLIPER_FORMHP_PLACE_COST_ON", "1").strip().lower() not in ("0", "false", "off", "no", "")


@dataclass(frozen=True)
class CardCost:
    fixed_us: float
    per_expert_us: Tuple[Tuple[int, float], ...]  # (rows, us per touched expert), ascending rows

    def per_expert(self, rows: float) -> float:
        pts = self.per_expert_us
        if rows <= pts[0][0]:
            return pts[0][1]
        for (r0, v0), (r1, v1) in zip(pts, pts[1:]):
            if rows <= r1:
                return v0 + (v1 - v0) * (rows - r0) / max(1e-9, r1 - r0)
        return pts[-1][1]

    def time_us(self, touched: float, rows: float) -> float:
        return self.fixed_us + touched * self.per_expert(rows)


@dataclass(frozen=True)
class PlaceCost:
    host: CardCost
    peer1: CardCost
    peer2: CardCost
    rows: Tuple[int, ...] = (8, 48)  # the decode classes: bs1 (speculative window) and bs6
    top_k: int = 10

    @classmethod
    def seed(cls) -> "PlaceCost":
        host = CardCost(89.0, ((8, 1.5), (48, 1.8)))
        peer = CardCost(74.0, ((8, 3.5), (48, 4.2)))
        return cls(host, peer, peer)

    @classmethod
    def from_env(cls) -> "PlaceCost":
        """A measured table: FLLIPER_FORMHP_PLACE_COST = a JSON file or string ``{"host": {"fixed_us": f, "per_expert_us": {"8": a, "48": b}},
        "peer1": {...}, "peer2": {...}}`` (peer2 defaults to peer1). Unreadable: the seeds."""
        raw = os.environ.get("FLLIPER_FORMHP_PLACE_COST", "").strip()
        if not raw:
            return cls.seed()
        try:
            txt = open(raw).read() if os.path.exists(raw) else raw
            d = json.loads(txt)

            def card(x: dict) -> CardCost:
                pe = tuple(sorted((int(k), float(v)) for k, v in x["per_expert_us"].items()))
                return CardCost(float(x["fixed_us"]), pe)

            h = card(d["host"])
            p1 = card(d["peer1"])
            p2 = card(d["peer2"]) if "peer2" in d else p1
            rows = tuple(sorted({r for r, _ in h.per_expert_us} | {r for r, _ in p1.per_expert_us}))
            return cls(h, p1, p2, rows=rows or (8, 48), top_k=int(d.get("top_k", 10)))
        except Exception:  # noqa: BLE001 -- a bad table never takes the cascade down
            return cls.seed()

    def card(self, which: int, host_tier: int, peer1: int) -> CardCost:
        return self.host if which == host_tier else (self.peer1 if which == peer1 else self.peer2)


def expected_touched(p: np.ndarray, lookups: float) -> np.ndarray:
    """P(an expert with lookup share ``p`` is touched at least once among ``lookups`` independent lookups of one layer-round)."""
    return 1.0 - np.power(1.0 - np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0), float(lookups))


def layer_times(P: Dict[int, np.ndarray], tier_row: np.ndarray, model: PlaceCost, tiers: Tuple[int, ...]) -> Dict[int, Dict[int, float]]:
    """{rows: {tier: predicted layer time us}} for the GPU cards of one layer (``tiers`` = host, then the partners; formhp-v100-1106:
    any number -- the first partner prices as ``peer1``, every further one as ``peer2``)."""
    h, p1 = tiers[0], tiers[1]
    out: Dict[int, Dict[int, float]] = {}
    for R, PR in P.items():
        out[R] = {t: model.card(t, h, p1).time_us(float(PR[tier_row == t].sum()), R) for t in tiers}
    return out


def plan_cost_pairs(usage_row: np.ndarray, tier_row: np.ndarray, model: PlaceCost, tiers: Tuple[int, ...], *,
                    pinned: Optional[FrozenSet[int]] = None, exclude: Optional[FrozenSet[int]] = None, max_pairs: int = 2,
                    min_gain_frac: float = 0.01, top_n: int = 4, slack: float = 0.005) -> List[Tuple[int, int, int, int, float]]:
    """One layer's host <-> 3080 exchanges that lower max over the cards of the predicted layer time, summed over the decode classes.

    -> [(expert moving to the card of the other, its card, the other expert, ITS card, gain us)] -- each pair exchanges the two experts'
    homes. A pair is taken only when (a) the summed max time falls by >= ``min_gain_frac`` of itself and (b) NEITHER decode class' max time
    rises by more than ``slack`` of itself. Pure."""
    u = np.asarray(usage_row, dtype=np.float64).reshape(-1)
    tr = np.asarray(tier_row).astype(np.int64).reshape(-1)
    tot = float(u.sum())
    if tot <= 0.0 or u.size == 0:
        return []
    h = tiers[0]
    p = u / tot
    P = {R: expected_touched(p, R * model.top_k) for R in model.rows}
    blocked = set(pinned or ()) | set(exclude or ())
    out: List[Tuple[int, int, int, int, float]] = []
    tr = tr.copy()

    def cost(trow: np.ndarray) -> Tuple[float, Dict[int, float]]:
        lt = layer_times(P, trow, model, tiers)
        per = {R: max(d.values()) for R, d in lt.items()}
        return sum(per.values()), per

    for _ in range(max(0, int(max_pairs))):
        base, per0 = cost(tr)
        lt0 = layer_times(P, tr, model, tiers)
        # the slowest card by the summed time over the classes
        agg = {t: sum(lt0[R][t] for R in model.rows) for t in tiers}
        best: Optional[Tuple[float, int, int, float]] = None
        score = sum(P[R] for R in model.rows)  # the experts' touch weight
        for b in tiers:
            for a in tiers:
                if a == b or (a != h and b != h):
                    continue  # host <-> 3080 only (peer <-> peer stays with the load-per-bandwidth rule)
                if agg[a] <= agg[b]:
                    continue  # the exchange moves touch weight from the slower card a to the faster card b
                ia = [int(i) for i in np.nonzero(tr == a)[0] if int(i) not in blocked]
                ib = [int(i) for i in np.nonzero(tr == b)[0] if int(i) not in blocked]
                if not ia or not ib:
                    continue
                ia.sort(key=lambda i: (-float(score[i]), i))
                ib.sort(key=lambda i: (float(score[i]), i))
                for e_a in ia[:top_n]:
                    for e_b in ib[:top_n]:
                        if float(score[e_a]) <= float(score[e_b]):
                            continue
                        trial = tr.copy()
                        trial[e_a], trial[e_b] = b, a
                        tot_t, per = cost(trial)
                        if any(per[R] > per0[R] * (1.0 + slack) for R in model.rows):
                            continue
                        if best is None or tot_t < best[0]:
                            best = (tot_t, e_a, e_b, float(base - tot_t))
        if best is None or best[3] < min_gain_frac * base:
            break
        _tot, e_a, e_b, gain = best
        a, b = int(tr[e_a]), int(tr[e_b])
        out.append((e_a, a, e_b, b, gain))
        tr[e_a], tr[e_b] = b, a
        blocked.update((e_a, e_b))
    return out
