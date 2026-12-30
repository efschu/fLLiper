# SPDX-License-Identifier: Apache-2.0
"""Form B expert slots PER LAYER by measured heat (formhp-layerslots-1026).

WHY THIS EXISTS
---------------
Until this module every tier held the SAME number of experts on every layer (``deal_placement``: "one capacity table for
all layers", a slot = one expert on all 48 layers). The routed traffic is not uniform across layers: the formb20 live heat
(``formhp.heat.live/1``, 53.7 M lookups) needs 253 GPU experts to cover a concentrated late layer as well as 458 cover a
wide middle layer, and a live prefill round of formb20 counted ~91 distinct cold experts in layer 7 against 43 in layer 47.
With one count for all layers the wide layers stay cold-heavy while the concentrated layers hold GPU experts that are
almost never looked up.

THE ALLOCATION (marginal value, greedy over the sorted heat curves)
-------------------------------------------------------------------
Per layer l sort the heat row descending: ``v[l][0] >= v[l][1] >= ...``. Giving layer l its (n+1)-th slot on a tier pulls
``v[l][n]`` expected lookups up from the tier below. The objective (expected cold lookups per round) is a SUM of
per-layer terms, each a concave step function of the layer's count, so the greedy that hands every next slot to the layer
with the largest next ``v[l][n]`` is optimal for any budget (the classical marginal-allocation result for separable
concave resources; AdapMoE solves the same per-layer cache split with a DP, which the greedy matches here exactly).

Stage order 5090 > 3080 > CPU, both stages chosen by the same rule:

1. GPU total per layer ``g[l]``: greedy over the sum of every GPU card's capacity -- this alone fixes the cold set, so the
   cold lookups are minimal for the given bytes;
2. host per layer ``h[l] <= g[l]``: greedy over the host card's capacity on the same curves (the host's slots take the
   hottest lookups away from the peer round trip);
3. the peer block ``g[l] - h[l]`` is split over the peers by their capacity (cumulative rounding, every peer ends at its
   capacity exactly) and, inside the layer, by balanced heat (``formhp_placement.balance_peer_block``: the host waits for
   the slower peer on every layer, and per-lookup compute time is the heat on two identical cards).

Capacities are BYTES: one card buys ``floor(expert space / expert_layer_bytes)`` expert-layers (``FormHPPlan.expert_layers``),
not ``slots x layers`` -- a per-layer layout has no reason to round the card down to whole all-layer slots.

Structural floors (not tuning constants): every GPU tier keeps >= 1 expert on every layer (a Marlin arena of 0 rows, the
cascade's pairs and the KV elastic's ``MIN_HOST_SLOTS`` need one), and every layer keeps >= 1 CPU expert (the CPU tier
arena of a layer is never empty, as ``deal_placement`` always required).

The heat must be COUNTS (routed lookups), not a ranking: a ranking's values carry order only, a cross-layer comparison of
them means nothing. ``prior_is_counts`` accepts a prior whose ``.meta.json`` names the live schema, or whose per-layer sums
agree (every token visits every layer with top_k experts, so routed counts -- decayed or not -- have equal layer sums).
Anything else keeps the uniform counts, named.

The window objective (formhp-slotcost-1026): with measured costs (``BranchCosts``: per tier a fixed part per request + a part
per TOUCHED expert, at the boot's measured decode rows; ``formhp_tier_cost``) every layer's expected window is the race of the
GPU branches against the CPU tier (``WindowCurves.layer_times``: touched experts per contiguous tier range from the sorted
heat, the CPU's touched count Poisson). The cold set per layer minimises the sum (local search from the lookup greedy and from
the Lagrangian counts, ``optimise_window``); the host count per layer balances host and peers (Basalt ``spread_experts``'
"least load per speed", by measured time). The plan says where the CPU stays critical because of capacity, not placement.

By use (nemochonk-422b-1225, ``FLLIPER_FORMHP_SLOT_USE``): where experts change places with the host's RAM all the time, the heat of a whole boot says who was popular, not how many of a layer are
needed at a time. A server that did so counts it (``formhp_ram_rule.Recent``: how often the r-th best of the moment is used), writes it beside the heat, and the next boot's GPU rows per layer
are the greedy's over that curve (:func:`read_slot_use`); the host's rows per layer, every card's total and who sits where stay what they were.

Instrument: :func:`plan_lines` -> ``FORMHP-PLAN layer-slots`` lines: the counts per layer per tier and the expected cold
lookups of the prior BEFORE (uniform counts) and AFTER (per-layer counts): share of all lookups, cold lookups per token
round (top_k x layers x share) and the expected distinct cold experts of an N-row round (``1 - (1 - q)^N`` per expert,
q = top_k x heat / layer sum -- an upper bound under independent rows; FORMHP-ROUND ``cold_total`` is the live figure).

Fremdprojekte: AdapMoE (PKU-SEC-Lab/AdapMoE, ICCAD 2024, no licence file) -- per-layer expert cache sizes by DP; the idea
is the same, its code is Mixtral/HF-module specific and a DP is unnecessary for concave curves, so ~60 lines of numpy here.
SciPy (BSD-3) ``isotonic_regression`` makes the counted curves concave ones.
"""

from __future__ import annotations

import heapq
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from flliper.srt.formhp_placement import TIER_NAME as _TIER_NAME, gpu_tiers_of, tier_label

__all__ = [
    "LIVE_HEAT_SCHEMA",
    "LayerSlotError",
    "LayerSlotPlan",
    "prior_is_counts",
    "greedy_counts",
    "split_peer_counts",
    "allocate_layer_slots",
    "greedy_counts_bytes",
    "split_peer_counts_bytes",
    "check_layer_booking",
    "booked_bytes",
    "uniform_layer_slots",
    "expected_cold",
    "plan_lines",
    "prior_usage",
    "seed_cascade_prior",
    "BranchCosts",
    "branch_costs",
    "window_times",
    "refine_max_branch",
    "WindowCurves",
    "lagrange_gpu_counts",
    "optimise_window",
    "cpu_light_need",
    "with_peer_cards",
    "peer_cost_of",
    "cold_tiers_of",
    "rebudget_for_room",
    "falling",
    "read_slot_use",
    "write_slot_use",
    "slot_use_on",
]

LIVE_HEAT_SCHEMA = "formhp.heat.live/1"
TIER_HOST, TIER_PEER1, TIER_PEER2, TIER_CPU = 0, 1, 2, 3
#: formhp-v100-1106: the placement's names (host / peer1 / peer2 / cpu, and peer3, peer4, ... for further partner codes)
_NAME = _TIER_NAME


def rebalance_capped(pcounts: Sequence[np.ndarray], caps: Sequence[Optional[int]], floor: int = 1) -> List[np.ndarray]:
    """formhp-v100-1106 S5e: per layer a capped partner (``caps[p]`` set: the V100, 128) above
    its cap gives the excess to an uncapped partner (the 3080s) on that layer, and takes as many back from the same partner on a
    layer where it has room -- each partner's total over the layers is unchanged, the layer sums too. What cannot be swapped stays
    above the cap (the caller moves it to the CPU rest, named)."""
    c = [np.asarray(x, dtype=np.int64).copy() for x in pcounts]
    capped = [p for p, k in enumerate(caps) if k is not None]
    free = [p for p, k in enumerate(caps) if k is None]
    if not capped or not free:
        return c
    for p in capped:
        cap = int(caps[p])
        for a in np.flatnonzero(c[p] > cap).tolist():
            ex = int(c[p][a] - cap)
            while ex > 0:
                best = None
                for q in free:
                    cand = np.flatnonzero((c[p] < cap) & (c[q] > floor))
                    cand = cand[cand != a]
                    if cand.size:
                        b = int(cand[np.argmax((cap - c[p][cand]) * 100000 + c[q][cand])])
                        k = min(ex, int(cap - c[p][b]), int(c[q][b] - floor))
                        if best is None or k > best[0]:
                            best = (k, q, b)
                if best is None or best[0] <= 0:
                    break
                k, q, b = best
                c[p][a] -= k
                c[q][a] += k
                c[p][b] += k
                c[q][b] -= k
                ex -= k
    return c


def cap_layer_counts(plan: "LayerSlotPlan", layer_caps: Mapping[int, int]) -> "LayerSlotPlan":
    """formhp-v100-1106 S5e: no layer of tier t above ``layer_caps[t]`` experts (the V100 peer loads at most 128 per layer); the excess of
    a layer goes to that layer's CPU rest (allowed, named: metrics ``capped_to_cpu``). A plan within its caps is returned unchanged."""
    moved = 0
    for t, cap in layer_caps.items():
        if t not in plan.counts:
            continue
        c = np.asarray(plan.counts[t], dtype=np.int64)
        ex = np.maximum(0, c - int(cap))
        if int(ex.sum()):
            plan.counts[t] = c - ex
            plan.counts[TIER_CPU] = np.asarray(plan.counts[TIER_CPU], dtype=np.int64) + ex
            moved += int(ex.sum())
    if moved:
        plan.metrics["capped_to_cpu"] = float(moved)
    return plan


def _cpu_floor(gpu_capacity: int, all_experts: int) -> int:
    """formhp-v100-1106 (every expert in VRAM): the CPU experts every layer keeps. 1 (the structural floor of
    before) while the cards cannot hold every expert-layer; 0 once they can -- the CPU tier is then EMPTY but stays as a way (its
    code, its rows for swaps / KV-elastic demotions). A plan whose cards hold less than everything is unchanged."""
    return 0 if int(gpu_capacity) >= int(all_experts) else 1


def _peer_tiers(keys) -> List[int]:
    """The partner tiers among ``keys`` in seat order (formhp-v100-1106: any number; the v2 keys give [1, 2])."""
    return [t for t in gpu_tiers_of(keys) if t != TIER_HOST]


class LayerSlotError(ValueError):
    """An allocation that cannot hold (a capacity below the structural floors, a heat of the wrong shape)."""


def prior_is_counts(path: str, heat: Optional[np.ndarray] = None, *, rel_tol: float = 5e-3) -> Tuple[bool, str]:
    """(True, why) when the prior at ``path`` carries routed-lookup COUNTS: its ``<path>.meta.json`` names the live schema,
    or (no / other meta) its per-layer sums agree within ``rel_tol`` (routed counts: every token visits every layer)."""
    meta_path = f"{path}.meta.json"
    if path and os.path.exists(meta_path):
        try:
            with open(meta_path) as handle:
                meta = json.load(handle)
            if str(meta.get("schema", "")) == LIVE_HEAT_SCHEMA:
                return True, f"meta schema {LIVE_HEAT_SCHEMA} ({float(meta.get('lookups', 0.0)):.4g} lookups)"
        except (OSError, ValueError) as exc:
            meta_err = f"meta unreadable ({type(exc).__name__})"
        else:
            meta_err = f"meta schema {meta.get('schema')!r}"
    else:
        meta_err = "no meta"
    if heat is not None:
        sums = np.asarray(heat, dtype=np.float64).sum(axis=1)
        if sums.size and float(sums.min()) > 0.0 and (float(sums.max()) - float(sums.min())) <= rel_tol * float(sums.max()):
            return True, f"{meta_err}; per-layer sums agree (routed counts)"
        return False, f"{meta_err}; per-layer sums disagree ({float(sums.min()):.4g}..{float(sums.max()):.4g}): a ranking, not counts"
    return False, meta_err


# ---------------------------------------------------------------------------------------------------------------------
# nemochonk-422b-1225: how many places a layer needs, by what its rounds used
# ---------------------------------------------------------------------------------------------------------------------
#: ``FLLIPER_FORMHP_SLOT_USE`` (default ON): 0 at a boot = the cold set per layer by the long heat, as before; 0 in a running server = its file is not written
SLOT_USE_ENV = "FLLIPER_FORMHP_SLOT_USE"
SLOT_USE_FILE = "formhp-slot-use.json"
SLOT_USE_SCHEMA = "formhp.slot-use/1"
#: rounds looked at. Below the first number the file is not written and not believed (replayed: 200 come within 4 % of what 1,200 find, 25 are still better than the heat); a file is replaced by
#: a boot that has looked at as many as it, or at the second number
SLOT_USE_ENOUGH, SLOT_USE_PLENTY = 200, 600
_SLOT_USE_OWN: set = set()                # the files this process has written


def slot_use_on() -> bool:
    return str(os.environ.get(SLOT_USE_ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def slot_use_path(beside: str) -> str:
    """The file next to the heat's."""
    return os.path.join(os.path.dirname(os.path.abspath(beside)), SLOT_USE_FILE)


def _slot_use_file(path: str) -> Tuple[Optional[Dict[str, Any]], str]:
    try:
        with open(path) as fh:
            d = json.load(fh)
        if d.get("schema") != SLOT_USE_SCHEMA:
            return None, f"schema {d.get('schema')!r}"
        d["rounds"], d["use"] = np.asarray(d["rounds"], np.float64), np.asarray(d["use"], np.float64)
        if d["use"].shape != (d["layers"], d["experts"]) or d["rounds"].shape != (d["layers"],) or not np.isfinite(d["use"]).all() or (d["use"] < 0).any():
            return None, "its table is broken"
        return d, ""
    except FileNotFoundError:
        return None, "no file yet"
    except Exception as exc:  # noqa: BLE001 -- torn or foreign: the plan goes by the heat, named
        return None, f"unreadable ({type(exc).__name__}: {exc})"


def write_slot_use(path: str, use: np.ndarray, rounds: np.ndarray) -> str:
    """``use [L][E]``: in how many of a layer's ``rounds [L]`` the r-th best ranked expert was used, the lowest ranked one of the round left out. Written in one move, over an older file only by a
    boot that knows as much (nothing is added up over boots: it is the one or the other). -> the path, "" = kept back."""
    use, rounds = np.asarray(use), np.asarray(rounds, np.float64)
    n = float(rounds.min()) if rounds.size else 0.0
    old, _why = _slot_use_file(path)
    last_boots = old is not None and old["use"].shape == use.shape and path not in _SLOT_USE_OWN
    if n < max(SLOT_USE_ENOUGH, min(float(old["rounds"].min()), SLOT_USE_PLENTY) if last_boots else 0.0):
        return ""
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump({"schema": SLOT_USE_SCHEMA, "layers": int(use.shape[0]), "experts": int(use.shape[1]), "unix_s": time.time(),
                   "rounds": rounds.tolist(), "use": use.tolist()}, fh, separators=(",", ":"))
    os.replace(tmp, path)
    _SLOT_USE_OWN.add(path)
    return path


def read_slot_use(path: str, num_layers: int, num_experts: int) -> Tuple[Optional[np.ndarray], str]:
    """-> (``[L][E]``: the share of the rounds in which the r-th best ranked expert of the layer was used, as a falling curve; what to say). None = the heat decides, as before."""
    d, why = _slot_use_file(path)
    if d is None:
        return None, f"{path}: {why}"
    n = float(d["rounds"].min())
    if d["use"].shape != (int(num_layers), int(num_experts)):
        return None, f"{path}: written for {d['layers']} x {d['experts']} experts"
    if n < SLOT_USE_ENOUGH:
        return None, f"{path}: only {n:.0f} rounds looked at ({SLOT_USE_ENOUGH} say enough)"
    try:
        return falling(d["use"] / d["rounds"][:, None]), f"{n:.0f} rounds looked at, {path}"
    except ImportError as exc:
        return None, f"{path}: {exc}"


def falling(v: np.ndarray) -> np.ndarray:
    """Each row's nearest never-rising curve: a rank bin holds a handful of counts, the greedy needs the trend. SciPy's isotonic regression (least squares, BSD-3, since 1.12): no width to choose."""
    from scipy.optimize import isotonic_regression

    return np.stack([isotonic_regression(row, increasing=False).x for row in np.asarray(v, np.float64)])


def greedy_counts(curves: np.ndarray, budget: int, lo: Sequence[int], hi: Sequence[int]) -> np.ndarray:
    """Per-layer counts ``n[l]`` in ``[lo[l], hi[l]]`` with ``sum(n) <= budget`` maximising ``sum_l curves[l][:n[l]].sum()``.
    ``curves`` rows must be sorted descending (concave prefix sums); a tie goes to the layer holding FEWER so far, then to the
    lower layer id (deterministic; uniform heat therefore deals round robin, i.e. stays uniform)."""
    v = np.asarray(curves, dtype=np.float64)
    L, E = v.shape
    lo_a = np.asarray(lo, dtype=np.int64)
    hi_a = np.minimum(np.asarray(hi, dtype=np.int64), E)
    if (lo_a > hi_a).any():
        bad = int(np.flatnonzero(lo_a > hi_a)[0])
        raise LayerSlotError(f"layer {bad}: floor {int(lo_a[bad])} above its ceiling {int(hi_a[bad])}")
    n = lo_a.copy()
    rem = int(budget) - int(n.sum())
    if rem < 0:
        raise LayerSlotError(f"budget {int(budget)} is below the structural floors ({int(n.sum())} = sum over layers)")
    heap = [(-float(v[l, n[l]]), int(n[l]), l) for l in range(L) if n[l] < hi_a[l]]
    heapq.heapify(heap)
    while rem > 0 and heap:
        _neg, _held, l = heapq.heappop(heap)
        n[l] += 1
        rem -= 1
        if n[l] < hi_a[l]:
            heapq.heappush(heap, (-float(v[l, n[l]]), int(n[l]), l))
    return n


def greedy_counts_bytes(curves: np.ndarray, budget_bytes: int, lo: Sequence[int], hi: Sequence[int],
                        layer_bytes: Sequence[int]) -> np.ndarray:
    """formhp-expfmt-gguf-1030: :func:`greedy_counts` when a slot of layer l costs ``layer_bytes[l]`` (GGUF: the ggml types of
    the layer): ``sum(n[l] x b[l]) <= budget_bytes``, every next slot to the layer with the largest next lookups PER BYTE that
    still fits (a larger layer that no longer fits leaves the bytes to smaller ones). Same tie rule as greedy_counts. With one
    price for every layer the order and the stop are greedy_counts' -- but that case never comes here (allocate_layer_slots
    keeps the count path for it, bit-identical)."""
    v = np.asarray(curves, dtype=np.float64)
    L, E = v.shape
    b = np.asarray(layer_bytes, dtype=np.int64)
    if b.shape != (L,) or (b <= 0).any():
        raise LayerSlotError(f"layer bytes {b.shape} must be one positive price per layer ({L})")
    lo_a = np.asarray(lo, dtype=np.int64)
    hi_a = np.minimum(np.asarray(hi, dtype=np.int64), E)
    if (lo_a > hi_a).any():
        bad = int(np.flatnonzero(lo_a > hi_a)[0])
        raise LayerSlotError(f"layer {bad}: floor {int(lo_a[bad])} above its ceiling {int(hi_a[bad])}")
    n = lo_a.copy()
    rem = int(budget_bytes) - int((n * b).sum())
    if rem < 0:
        raise LayerSlotError(f"budget {int(budget_bytes)} B is below the structural floors ({int((n * b).sum())} B)")
    heap = [(-float(v[l, n[l]]) / float(b[l]), int(n[l]), l) for l in range(L) if n[l] < hi_a[l]]
    heapq.heapify(heap)
    while heap:
        _neg, _held, l = heapq.heappop(heap)
        if int(b[l]) > rem:
            continue  # this layer's next slot does not fit any more; cheaper layers may still take the rest
        n[l] += 1
        rem -= int(b[l])
        if n[l] < hi_a[l]:
            heapq.heappush(heap, (-float(v[l, n[l]]) / float(b[l]), int(n[l]), l))
    return n


def booked_bytes(counts: Sequence[int], layer_bytes: Sequence[int]) -> int:
    """Bytes a per-layer count books: sum over layers of n[l] x b[l] (each layer at ITS price -- never the cheapest)."""
    return int((np.asarray(counts, dtype=np.int64) * np.asarray(layer_bytes, dtype=np.int64)).sum())


def check_layer_booking(counts: Mapping[int, Sequence[int]], layer_bytes: Sequence[int], cap_bytes: Mapping[int, int]) -> None:
    """The plan never over-books a card: every GPU tier's per-layer counts at the layers' own prices fit its byte capacity,
    else :class:`LayerSlotError` naming the tier, the bytes and the capacity (the dangerous direction: an arena larger than
    booked is an unbooked VRAM peak)."""
    for t, cap in cap_bytes.items():
        if t not in counts:
            continue
        got = booked_bytes(counts[t], layer_bytes)
        if got > int(cap):
            raise LayerSlotError(f"{tier_label(t)}: per-layer counts book {got} B, the card's expert space is {int(cap)} B")


def split_peer_counts_bytes(block: Sequence[int], peer_caps: Sequence[int], layer_bytes: Sequence[int]) -> List[np.ndarray]:
    """formhp-expfmt-gguf-1030: :func:`split_peer_counts` by BYTES -- each layer's peer block over the peers in proportion to
    their byte capacities (cumulative byte targets), every peer >= 1 where the block allows it; a peer still above its capacity
    afterwards hands experts of its largest layers to the other peer while that one has room. The caller checks the result
    (check_layer_booking) -- what does not fit anywhere stays with the caller (it goes to the CPU tier)."""
    b = np.asarray(block, dtype=np.int64)
    lb = np.asarray(layer_bytes, dtype=np.int64)
    caps = [int(c) for c in peer_caps]
    P = len(caps)
    if P == 0:
        if int(b.sum()):
            raise LayerSlotError("a peer block without peers")
        return []
    tot = float(sum(caps))
    if tot <= 0:
        raise LayerSlotError(f"peer capacities {caps} hold nothing")
    out = [np.zeros_like(b) for _ in range(P)]
    cum_bytes = 0
    placed = [0] * P  # bytes per peer so far
    for l in range(b.size):
        cum_bytes += int(b[l]) * int(lb[l])
        want = [cum_bytes * c / tot - placed[p] for p, c in enumerate(caps)]  # bytes each peer should take on this layer
        got = [max(0, int(w // int(lb[l]))) for w in want]
        # hand the rest of the block (rounding) to the peers with the most byte room
        while sum(got) < int(b[l]):
            q = max(range(P), key=lambda x: (caps[x] - placed[x] - got[x] * int(lb[l]), -x))
            got[q] += 1
        while sum(got) > int(b[l]):
            q = max(range(P), key=lambda x: (got[x], -x))
            got[q] -= 1
        if int(b[l]) >= P:
            for p in range(P):
                while got[p] < 1:
                    q = max(range(P), key=lambda x: (got[x], -x))
                    got[q] -= 1
                    got[p] += 1
        for p in range(P):
            out[p][l] = got[p]
            placed[p] += got[p] * int(lb[l])
    # repair: a peer above its capacity gives its largest-layer experts to a peer with room
    for p in range(P):
        for l in sorted(range(b.size), key=lambda x: -int(lb[x])):
            while placed[p] > caps[p] and out[p][l] > (1 if int(b[l]) >= P else 0):
                q = next((x for x in range(P) if x != p and placed[x] + int(lb[l]) <= caps[x]), None)
                if q is None:
                    break
                out[p][l] -= 1
                out[q][l] += 1
                placed[p] -= int(lb[l])
                placed[q] += int(lb[l])
    return out


def even_counts(budget: int, hi: Sequence[int], price: Optional[Sequence[int]] = None) -> np.ndarray:
    """nemochonk-1219 (e18): ``budget`` spread over the layers as EVENLY as the bounds allow -- the same count on every layer
    (a water level), at most ``hi[l]``, the rest one more on the first layers that still have room; with ``price`` (bytes a slot of
    layer l) the budget is bytes. A card ends at its capacity (or at the bounds' sum): the fastest card is never left with unused
    rows because another tier's share was rounded."""
    h = np.asarray([max(0, int(x)) for x in hi], dtype=np.int64)
    pr = np.ones(h.size, np.int64) if price is None else np.asarray([int(x) for x in price], dtype=np.int64)
    if h.size == 0:
        return h
    lo_w, hi_w = 0, int(h.max())
    while lo_w < hi_w:                                   # the largest level whose counts fit the budget
        mid = (lo_w + hi_w + 1) // 2
        if int((np.minimum(h, mid) * pr).sum()) <= int(budget):
            lo_w = mid
        else:
            hi_w = mid - 1
    out = np.minimum(h, lo_w)
    rest = int(budget) - int((out * pr).sum())
    for l in range(h.size):
        if out[l] < h[l] and int(pr[l]) <= rest:
            out[l] += 1
            rest -= int(pr[l])
    return out


def split_peer_counts(block: Sequence[int], peer_units: Sequence[int]) -> List[np.ndarray]:
    """Split each layer's peer block over the peers in proportion to their capacities (cumulative rounding across the
    layers, so every peer ends at ``min(capacity, its share)`` exactly), every peer >= 1 on a layer whose block allows it."""
    b = np.asarray(block, dtype=np.int64)
    units = [int(u) for u in peer_units]
    P = len(units)
    if P == 0:
        if int(b.sum()):
            raise LayerSlotError("a peer block without peers")
        return []
    tot_u = sum(units)
    if tot_u <= 0:
        raise LayerSlotError(f"peer capacities {units} hold nothing")
    out = [np.zeros_like(b) for _ in range(P)]
    cum_b = np.cumsum(b)
    prev = [0] * P
    for l in range(b.size):
        target = [int(round(float(cum_b[l]) * u / tot_u)) for u in units]
        # the cumulative targets must add up to the cumulative block: hand the rounding rest to the peers with the most room
        diff = int(cum_b[l]) - sum(target)
        order = sorted(range(P), key=lambda p: (-(units[p] - target[p]), p))
        for i in range(abs(diff)):
            target[order[i % P]] += 1 if diff > 0 else -1
        got = [target[p] - prev[p] for p in range(P)]
        # floor: one expert per peer on this layer when the block has room for it
        if int(b[l]) >= P:
            for p in range(P):
                while got[p] < 1:
                    q = max(range(P), key=lambda x: (got[x], -x))
                    got[q] -= 1
                    got[p] += 1
                    target[q] -= 1
                    target[p] += 1
        for p in range(P):
            out[p][l] = got[p]
        prev = target
    # nemochonk-1220 (hotfix 3): the floor above lifts a peer to 1 on a layer, but the cumulative targets of the later layers are
    # recomputed from the capacity share and do not count that lift -- a peer that buys about one expert-layer per layer (v100b:
    # 28 units, 28 layers) ended one above its capacity and the boot died in allocate_layer_slots ("peer4: 29 expert-layers
    # placed, the card buys 28", 20.12., two boots). No peer ends above what its card buys: the excess
    # leaves the peer's fullest layer (the floor of one stays wherever the capacity pays for it) for a peer with room, on the
    # same layer -- every layer's block unchanged.
    _cap_peer_totals(out, units)
    return out


def _cap_peer_totals(out: List[np.ndarray], units: Sequence[int]) -> None:
    """Move every peer's expert-layers above its capacity ``units[p]`` to the peers with room, one at a time from the donor's
    fullest layer to the same layer of the peer with the most room (per-layer sums unchanged). Raises when the block holds
    more than all peers buy together (an over-full block is the caller's error, never a silent CPU rest)."""
    P = len(out)
    for p in range(P):
        excess = int(out[p].sum()) - int(units[p])
        while excess > 0:
            room = [q for q in range(P) if q != p and int(out[q].sum()) < int(units[q])]
            if not room:
                raise LayerSlotError(f"peer block {int(sum(int(o.sum()) for o in out))} expert-layers is above the peers' "
                                     f"capacities {[int(u) for u in units]}")
            q = max(room, key=lambda x: (int(units[x]) - int(out[x].sum()), -x))
            l = int(np.argmax(out[p]))
            out[p][l] -= 1
            out[q][l] += 1
            excess -= 1


@dataclass
class LayerSlotPlan:
    """Per-layer expert counts of every tier (``counts[tier][layer]``) and what they promise on the prior."""

    counts: Dict[int, np.ndarray]
    units: Dict[int, int]  # expert-layers each GPU tier's card buys (the byte capacity)
    num_experts: int
    source: str
    uniform_counts: Dict[int, int] = field(default_factory=dict)  # the all-layers slot counts this replaces (before)
    metrics: Dict[str, float] = field(default_factory=dict)
    costs: Optional[object] = None  # BranchCosts the window objective used (None = lookups only)
    #: F3 (hostslots-flach-1106): the lend-aware part of the plan -- ``note`` (where the lend came from, or why none), ``rows`` assumed,
    #: ``victims`` (per layer), ``loss_off_us`` / ``loss_on_us`` (the victims' expected window time under the OFF / ON plan), host spans
    lend: Dict[str, Any] = field(default_factory=dict)
    #: nemochonk-422b-1225: where the cold set per layer came from, when the rounds' use was asked (:func:`read_slot_use`); '' = it was not
    slot_use: str = ""
    #: nemochonk-1219 (e18): '' = the host/peer split per layer was made by heat and price, as ever; else why the card tiers' rows are
    #: in proportion to the cards on every layer (:func:`card_split_unpriced`) -- a plan line names it
    tier_split: str = ""
    #: qwen-v100-1223: '' = no bound asked for; else the bound on the host's experts per layer and what it moved -- a plan line
    host_floor: str = ""

    @property
    def num_layers(self) -> int:
        return int(next(iter(self.counts.values())).size)

    def layer_capacity(self) -> Dict[int, np.ndarray]:
        return {t: np.asarray(c, dtype=np.int64).copy() for t, c in self.counts.items()}

    def totals(self) -> Dict[int, int]:
        return {t: int(np.asarray(c).sum()) for t, c in self.counts.items()}

    @property
    def is_uniform(self) -> bool:
        return all(int(np.asarray(c).min()) == int(np.asarray(c).max()) for c in self.counts.values())


def uniform_layer_slots(slots: Mapping[int, int], num_layers: int, num_experts: int, source: str) -> LayerSlotPlan:
    """The classic layout as a LayerSlotPlan: the same count on every layer (``slots`` per GPU tier, CPU the rest)."""
    gpu = {t: int(slots[t]) for t in gpu_tiers_of(slots)}
    counts = {t: np.full(num_layers, c, np.int64) for t, c in gpu.items()}
    counts[TIER_CPU] = np.full(num_layers, num_experts - sum(gpu.values()), np.int64)
    return LayerSlotPlan(counts, {t: c * num_layers for t, c in gpu.items()}, num_experts, source, dict(gpu))


def expected_cold(heat: np.ndarray, gpu_per_layer: Sequence[int], *, top_k: int, rows: Sequence[int] = ()) -> Dict[str, float]:
    """The cold side of a per-layer GPU count on ``heat``: ``share`` of all lookups that land on the CPU tier, ``per_token``
    = cold lookups per token round (top_k x layers x share), and ``distinct@N`` = expected distinct cold experts of an
    N-row round under independent rows (``1 - (1 - q)^N``, q = top_k x heat / layer sum; an upper bound)."""
    h = np.asarray(heat, dtype=np.float64)
    s = -np.sort(-h, axis=1)
    L = s.shape[0]
    g = np.asarray(gpu_per_layer, dtype=np.int64)
    tot = float(s.sum())
    cold = float(sum(s[l, int(g[l]):].sum() for l in range(L)))
    out = {"share": cold / tot if tot > 0 else 0.0}
    out["per_token"] = out["share"] * int(top_k) * L
    lsum = s.sum(axis=1, keepdims=True)
    q = np.clip(np.divide(int(top_k) * s, lsum, out=np.zeros_like(s), where=lsum > 0), 0.0, 1.0)
    for n in rows:
        p = 1.0 - (1.0 - q) ** int(n)
        out[f"distinct@{int(n)}"] = float(sum(p[l, int(g[l]):].sum() for l in range(L)))
        out[f"distinct_max_layer@{int(n)}"] = float(max(p[l, int(g[l]):].sum() for l in range(L)))
    return out


def allocate_layer_slots(heat: np.ndarray, units: Mapping[int, int], *, num_experts: int,
                         uniform_slots: Optional[Mapping[int, int]] = None, top_k: int = 10,
                         rows: Sequence[int] = (), source: str = "heat prior",
                         costs: Optional["BranchCosts"] = None, layer_bytes: Optional[Sequence[int]] = None,
                         cap_bytes: Optional[Mapping[int, int]] = None, lend_rows_hint: int = 0,
                         lend_note: str = "", layer_caps: Optional[Mapping[int, int]] = None, host_floor: int = 1,
                         cold_use: Optional[np.ndarray] = None) -> LayerSlotPlan:
    """Per-layer counts of every tier from ``heat [L][E]`` (routed-lookup counts) and the byte capacity of every GPU card
    in expert-layers (``units[tier]``). ``uniform_slots`` (the all-layers counts the plan floor gives) only feeds the
    BEFORE figures of the instrument. F3 (hostslots-flach-1106): ``lend_rows_hint`` = the expert rows the chunk room is expected to lend
    (from the store's measured lends, ``formhp_tier_cost.plan_lend_rows``; 0 = none known -> the plan as before), ``lend_note`` = where it
    came from / why none (named in a plan line). ``host_floor`` (qwen-v100-1223) = the host keeps at least so many experts in every layer (:func:`lift_host`).

    nemochonk-422b-1225: ``cold_use [L][E]`` (falling rows) = how often a round uses, beyond the first cold expert of layer l, the one its n-th row would hold. Given, it decides the GPU rows per
    layer (the host's stay, the partners take the difference), because the experts change places with the RAM all the time: what counts is not how many lookups the n-th expert of the whole boot
    drew but how often the n-th best of the MOMENT is needed. Replayed on the 422B (three sessions, always the curve of another one): 35.5 -> 28.7, 38.7 -> 33.4 and 49.3 -> 48.8 cold experts a
    round beyond the first of each layer. The three curves ask for the same rows (r 0.98); the heat's plan is what varies -- a long boot over many topics flattens it, a short one hit it."""
    h = np.asarray(heat, dtype=np.float64)
    if h.ndim != 2 or h.shape[1] != int(num_experts):
        raise LayerSlotError(f"heat shape {h.shape} does not have {num_experts} experts per layer")
    zero = [t for t in _peer_tiers(units) if int(units[t]) <= 0]
    if zero:
        # formhp-v100-1106 S5d: a partner card that buys nothing (an external V100 when the 5090 / 3080s already hold every expert)
        # takes no part in the allocation; it keeps a tier of zero experts on every layer (an empty assignment, named in the plan)
        rest = {t: u for t, u in units.items() if t not in zero}
        cb = None if cap_bytes is None else {t: c for t, c in cap_bytes.items() if t not in zero}
        plan = allocate_layer_slots(heat, rest, num_experts=num_experts, uniform_slots=uniform_slots, top_k=top_k, rows=rows,
                                    source=source, costs=costs, layer_bytes=layer_bytes, cap_bytes=cb, lend_rows_hint=lend_rows_hint,
                                    lend_note=lend_note, layer_caps={t: c for t, c in (layer_caps or {}).items() if t not in zero} or None, host_floor=host_floor, cold_use=cold_use)
        for t in zero:
            plan.counts[t] = np.zeros(h.shape[0], np.int64)
            plan.units[t] = 0
        plan.metrics["zero_unit_tiers"] = float(len(zero))
        return plan
    L, E = h.shape
    curves = -np.sort(-h, axis=1)
    if layer_bytes is not None and len(set(int(x) for x in layer_bytes)) > 1:
        # formhp-expfmt-gguf-1030: the layers cost different bytes -- the byte allocation (one price for every layer keeps the
        # count path below untouched: NVFP4 / INT4 plans are bit-identical)
        plan_b = _allocate_by_bytes(h, curves, units, cap_bytes, layer_bytes, num_experts=E, uniform_slots=uniform_slots,
                                    top_k=top_k, rows=rows, source=source, costs=costs)
        if layer_caps:
            cap_layer_counts(plan_b, layer_caps)               # (a V100's library refuses a layer above its kernels' bound)
        if lend_rows_hint or lend_note:
            plan_b.lend = {"note": "the layers cost different bytes: the byte allocation does not price a lend"}  # F3: named, not silent
        return plan_b
    peers = _peer_tiers(units)
    host_u = int(units.get(TIER_HOST, 0))
    peer_u = [int(units[t]) for t in peers]
    n_gpu_tiers = (1 if TIER_HOST in units else 0) + len(peers)
    cpu_floor = _cpu_floor(host_u + sum(peer_u), L * E)
    # 1. the GPU total per layer: the cold set
    g = greedy_counts(curves, host_u + sum(peer_u), [n_gpu_tiers] * L, [E - cpu_floor] * L)
    # 2. the host's share of it: the hottest lookups away from the peer round trip
    split_why = card_split_unpriced(costs) if (TIER_HOST in units and peers) else ""
    if split_why:
        # nemochonk-1219 (e18): no measured slope for a card tier -> no priced split. The host holds the SAME count on every layer
        # (its capacity spread evenly, :func:`even_counts`; a layer's GPU experts less one a peer bound it), the peers share the rest
        # by capacity as ever; the heat decides only who sits where (deal_placement). The cold set above (the lookup greedy:
        # cold-minimal for these bytes) stands
        hcount = even_counts(host_u, [int(x) - len(peers) for x in g])
    elif TIER_HOST in units:
        hcount = greedy_counts(curves, host_u, [1] * L, [int(x) - len(peers) for x in g])
    else:
        hcount = np.zeros(L, np.int64)
    # 4. (before the peer split) the window objective: the layer waits for the SLOWEST of its branches (host / each peer /
    # CPU), so the expected sum over layers of that maximum -- at this rig's measured costs (fixed per request + per touched
    # expert at the measured decode rows, formhp_tier_cost) -- sets the cold set per layer, and the host/peer split balances
    # the GPU window (optimise_window)
    n_peers = len(peers)
    refused: Dict[str, float] = {}
    lend_v: Optional[np.ndarray] = None
    lend_state: Dict[str, Any] = {"note": str(lend_note or "")}
    if costs is not None and TIER_HOST in units and n_peers and not split_why:
        h_lookup, g_lookup = hcount, g
        lend = None
        if int(lend_rows_hint) > 0 and lend_aware_on():
            # F3: the victims of the expected lend, priced once on the start plan (the water level frozen: the term stays separable)
            lend_v, lend_gamma = lend_targets(lend_prob_matrix(curves, top_k), h_lookup, int(lend_rows_hint))
            if int(lend_v.sum()) > 0:
                lend = (lend_v, lend_gamma)
                h_off, g_off = optimise_window(curves, hcount, g, costs, n_peers=n_peers, cpu_floor=cpu_floor, top_k=top_k, host_floor=host_floor)
                lend_state.update(rows=int(lend_rows_hint), gamma=float(lend_gamma), victims=lend_v.copy())
        elif int(lend_rows_hint) > 0:
            lend_state["note"] = (lend_state["note"] + "; " if lend_state["note"] else "") + "off (FLLIPER_FORMHP_LEND_AWARE=0)"
        hcount, g = optimise_window(curves, hcount, g, costs, n_peers=n_peers, cpu_floor=cpu_floor, top_k=top_k, lend=lend, host_floor=host_floor)
        # formhp-pffp4decode-1030: the window objective may trade cold lookups for "CPU-light" layers -- but never beyond the
        # uniform counts. Its fixed-vs-per-expert split is one boot's tangent (FORMHP-TIER-COST): boot 0300084193da's cpu
        # 373.8+27.1 us made five boots in a row pile 250-327 CPU experts into 16 layers (host [51..509], expected cold +33..36 %
        # against uniform) and the measured bs6 went from 32.9 to 45.0 ms (door_wait 1.8 -> 9.3, cold 75 -> 206 per round) while
        # the model promised -26 %. A per-layer plan exists to LOWER the cold lookups (module docstring); one colder than the
        # uniform counts is an extrapolation of the cost model, and the lookup greedy (cold-minimal for these bytes) stands.
        # §70 (hostslots-flach-1106 F2): the reference is ALSO the lookup GREEDY, not only the uniform counts. The greedy is cold-minimal for these
        # bytes, so every window plan colder than it trades cold lookups for modelled window time -- and the uniform reference let that through
        # silently (230dz: +0.0079 pp against the greedy, "window plan REFUSED" 0 times in both logs). A trade beyond WINDOW_COLD_TOL (relative to
        # the greedy's cold share, default 5 %) is refused as the uniform one is; a smaller one stands but is NAMED (``window_trade_*``, a plan line).
        if uniform_slots or window_guard_vs_greedy():
            cold_w = expected_cold(h, g, top_k=top_k)["share"]
            cold_l = expected_cold(h, g_lookup, top_k=top_k)["share"]
            g_uni = np.full(L, sum(int(uniform_slots[t]) for t in uniform_slots if t != TIER_CPU), np.int64) if uniform_slots else None
            cold_u = expected_cold(h, g_uni, top_k=top_k)["share"] if g_uni is not None else float(cold_l)
            greedy_on = window_guard_vs_greedy()
            too_cold = (g_uni is not None and cold_w > cold_u) or (greedy_on and cold_w > cold_l * (1.0 + window_cold_tol()) + 1e-12)
            if too_cold:
                refused = {"window_refused_share": float(cold_w), "window_refused_uniform_share": float(cold_u),
                           "window_refused_greedy_share": float(cold_l),
                           "window_refused_host_max": float(np.max(hcount)), "window_refused_cpu_max": float(E - np.min(g))}
                hcount, g = h_lookup, g_lookup
                if lend is not None:
                    lend_state["dropped"] = "the window plan was refused (the lookup greedy stands, the lend is not priced)"
                    h_off, g_off = h_lookup, g_lookup
            elif greedy_on and cold_w > cold_l + 1e-12:
                refused = {"window_trade_share": float(cold_w), "window_trade_greedy_share": float(cold_l)}   # kept inside the tolerance: named
    floor_note = ""
    if TIER_HOST in units and int(host_floor) > 1:   # whatever way the counts came (window plan, refused window plan, lookup greedy): the bound holds
        was, floor = hcount, host_floor_of(host_u, L, host_floor)
        if floor > 1:
            hcount = lift_host(lambda hh: -np.array([curves[l, :int(hh[l])].sum() for l in range(L)]), hcount, g, floor, n_peers=n_peers)
            low = [l for l in range(L) if int(hcount[l]) < floor]
            floor_note = (f"at least {floor} experts of every layer on the host"
                          + (f"; lifted behind the search: {[(l, int(was[l]), int(hcount[l])) for l in range(L) if hcount[l] > was[l]]}" if (hcount > was).any() else "")
                          + (f"; NOT reached in layers {low} (their GPU total leaves no more)" if low else ""))
        else:
            floor_note = f"none: {int(host_floor)} a layer were asked, the card holds {host_u} in {L} layers -- too few to keep that and still follow the heat"
    by_use: Dict[str, float] = {}
    if cold_use is not None:
        u = np.asarray(cold_use, dtype=np.float64)
        if u.shape != (L, E):
            raise LayerSlotError(f"slot use {u.shape} is not {(L, E)}")
        g_heat, g = g, greedy_counts(u, int(g.sum()), [int(x) + len(peers) for x in hcount], [E - cpu_floor] * L)
        by_use = {f"slot_use_{k}": float(sum(u[l, int(c[l]):].sum() for l in range(L))) for k, c in (("before", g_heat), ("after", g))}
    # 3. the peers: capacity-proportional counts per layer (heat balance inside the layer is deal_placement's)
    block = g - hcount
    pcounts = split_peer_counts(block, peer_u)
    if layer_caps:
        # formhp-v100-1106 S5e: a capped tier (the V100: <= 128 per layer) hands a heavy layer's excess to the uncapped partners and
        # takes the same number back on layers where it has room -- every card's total unchanged, no CPU rest for the cap
        pcounts = rebalance_capped(pcounts, [layer_caps.get(t) for t in peers])
    counts: Dict[int, np.ndarray] = {}
    if TIER_HOST in units:
        counts[TIER_HOST] = hcount
    for t, c in zip(peers, pcounts):
        counts[t] = c
    counts[TIER_CPU] = E - g
    for t in (TIER_HOST, *peers):
        if t in counts and int(counts[t].sum()) > int(units[t]):
            raise LayerSlotError(f"{_NAME[t]}: {int(counts[t].sum())} expert-layers placed, the card buys {int(units[t])}")
    plan = LayerSlotPlan(counts, {t: int(units[t]) for t in units}, E, source,
                         dict(uniform_slots) if uniform_slots else {})
    plan.metrics.update(refused)
    plan.host_floor = floor_note
    plan.metrics.update(by_use)
    if split_why:
        plan.tier_split = split_why
        plan.metrics["tier_split_uniform"] = 1.0
        if int(lend_rows_hint) > 0:
            lend_state["note"] = (lend_state["note"] + "; " if lend_state["note"] else "") + "not priced (the card split is not priced)"
    if lend_state.get("victims") is not None:
        # F3 effect, on the plan: the victims' expected window time under the lend, the plan without the term (OFF) against with it (ON),
        # the same ``v`` and ``gamma`` on both; the static cold set is unchanged by construction (h-only term) -- measured, not claimed
        wcl = WindowCurves(curves, top_k=top_k, rows=costs.rows)
        vv, gm = lend_state["victims"], float(lend_state["gamma"])
        lend_state["loss_off_us"] = float(lend_loss(wcl, h_off, vv, costs, gm).sum())
        lend_state["loss_on_us"] = float(lend_loss(wcl, hcount, vv, costs, gm).sum())
        lend_state["host_off"] = (int(np.min(h_off)), int(np.max(h_off)))
        lend_state["host_on"] = (int(np.min(hcount)), int(np.max(hcount)))
        lend_state["cold_off"] = float(expected_cold(h, g_off, top_k=top_k)["share"])
        lend_state["cold_on"] = float(expected_cold(h, g, top_k=top_k)["share"])
    plan.lend = lend_state if (lend_state.get("note") or lend_state.get("victims") is not None) else {}   # a plan that never asked prints nothing
    if layer_caps:
        cap_layer_counts(plan, layer_caps)  # what the rebalance could not place stays a CPU rest (named: capped_to_cpu)
    after = expected_cold(h, g, top_k=top_k, rows=rows)
    plan.metrics.update({f"after_{k}": v for k, v in after.items()})
    if uniform_slots:
        g0 = np.full(L, sum(int(uniform_slots[t]) for t in uniform_slots if t != TIER_CPU), np.int64)
        before = expected_cold(h, g0, top_k=top_k, rows=rows)
        plan.metrics.update({f"before_{k}": v for k, v in before.items()})
        s = curves.sum()
        host0 = int(uniform_slots.get(TIER_HOST, 0))
        plan.metrics["before_host_share"] = float(curves[:, :host0].sum() / s) if s > 0 else 0.0
    s = curves.sum()
    plan.metrics["after_host_share"] = float(sum(curves[l, :int(hcount[l])].sum() for l in range(L)) / s) if s > 0 else 0.0
    if costs is not None and n_peers:
        plan.costs = costs
        wc = WindowCurves(curves, top_k=top_k, rows=costs.rows)
        tm, crit = window_times(curves, hcount, g, costs, n_peers=n_peers, top_k=top_k, wc=wc)
        plan.metrics["after_max_branch_us"] = float(tm.sum())
        plan.metrics["after_cpu_critical_layers"] = float(crit[TIER_CPU])
        plan.metrics["after_peer_critical_layers"] = float(crit[TIER_PEER1])
        plan.metrics["after_host_critical_layers"] = float(crit[TIER_HOST])
        need = cpu_light_need(curves, costs, top_k=top_k)
        plan.metrics["cpu_light_need_sum"] = float(need.sum())
        plan.metrics["cpu_light_need_min"] = float(need.min())
        plan.metrics["cpu_light_layers"] = float((g >= need).sum())
        plan.metrics["gpu_placed"] = float(g.sum())
        plan.metrics["gpu_max_layer"] = float(g.max())
        if uniform_slots:
            h0 = np.full(L, int(uniform_slots.get(TIER_HOST, 0)), np.int64)
            g0 = np.full(L, sum(int(uniform_slots[t]) for t in uniform_slots if t != TIER_CPU), np.int64)
            tm0, crit0 = window_times(curves, h0, g0, costs, n_peers=n_peers, top_k=top_k, wc=wc)
            plan.metrics["before_max_branch_us"] = float(tm0.sum())
            plan.metrics["before_cpu_critical_layers"] = float(crit0[TIER_CPU])
            plan.metrics["before_peer_critical_layers"] = float(crit0[TIER_PEER1])
            plan.metrics["before_host_critical_layers"] = float(crit0[TIER_HOST])
    return plan



def _allocate_by_bytes(h: np.ndarray, curves: np.ndarray, units: Mapping[int, int], cap_bytes: Optional[Mapping[int, int]],
                       layer_bytes: Sequence[int], *, num_experts: int, uniform_slots: Optional[Mapping[int, int]],
                       top_k: int, rows: Sequence[int], source: str, costs: Optional["BranchCosts"]) -> LayerSlotPlan:
    """formhp-expfmt-gguf-1030: allocate_layer_slots when a slot of layer l costs ``layer_bytes[l]``: the same stages (GPU
    total = the cold set, the host's share, the peers by capacity) by bytes. The window objective (optimise_window) moves slots
    one for one between layers, which moves BYTES here -- it is not run (named: metrics ``window_skipped_layer_bytes``)."""
    if not cap_bytes:
        raise LayerSlotError("per-layer bytes without the cards' byte capacities (FormHPPlan.expert_bytes)")
    L, E = h.shape
    lb = np.asarray([int(x) for x in layer_bytes], dtype=np.int64)
    if lb.shape != (L,):
        raise LayerSlotError(f"{lb.size} layer prices for {L} layers")
    peers = _peer_tiers(units)
    host_b = int(cap_bytes.get(TIER_HOST, 0)) if TIER_HOST in units else 0
    peer_b = [int(cap_bytes[t]) for t in peers]
    n_gpu_tiers = (1 if TIER_HOST in units else 0) + len(peers)
    cpu_floor = _cpu_floor(host_b + sum(peer_b), int(lb.sum()) * E)
    g = greedy_counts_bytes(curves, host_b + sum(peer_b), [n_gpu_tiers] * L, [E - cpu_floor] * L, lb)
    split_why = card_split_unpriced(costs) if (TIER_HOST in units and peers) else ""
    if split_why:
        # nemochonk-1219 (e18): as on the count path -- the host's BYTE capacity spread evenly over the layers
        hcount = even_counts(host_b, [int(x) - len(peers) for x in g], lb)
    elif TIER_HOST in units:
        hcount = greedy_counts_bytes(curves, host_b, [1] * L, [int(x) - len(peers) for x in g], lb)
    else:
        hcount = np.zeros(L, np.int64)
    pcounts = split_peer_counts_bytes(g - hcount, peer_b, lb)
    # what the peers cannot hold after the repair (rounding of the byte split) goes back to the CPU tier: never over-booked
    for p, t in enumerate(peers):
        for l in sorted(range(L), key=lambda x: -int(lb[x])):
            while booked_bytes(pcounts[p], lb) > peer_b[p] and pcounts[p][l] > 1:
                pcounts[p][l] -= 1
                g[l] -= 1
    counts: Dict[int, np.ndarray] = {}
    if TIER_HOST in units:
        counts[TIER_HOST] = hcount
    for t, c in zip(peers, pcounts):
        counts[t] = c
    counts[TIER_CPU] = E - g
    check_layer_booking(counts, lb, {t: int(cap_bytes[t]) for t in (TIER_HOST, *peers) if t in counts})
    plan = LayerSlotPlan(counts, {t: int(units[t]) for t in units}, E, source + " [bytes per layer]",
                         dict(uniform_slots) if uniform_slots else {})
    plan.metrics["window_skipped_layer_bytes"] = 1.0 if costs is not None else 0.0
    if split_why:
        plan.tier_split = split_why
        plan.metrics["tier_split_uniform"] = 1.0
    for t in (TIER_HOST, *peers):
        if t in counts:
            plan.metrics[f"booked_bytes_{tier_label(t)}"] = float(booked_bytes(counts[t], lb))
    after = expected_cold(h, g, top_k=top_k, rows=rows)
    plan.metrics.update({f"after_{k}": v for k, v in after.items()})
    if uniform_slots:
        g0 = np.full(L, sum(int(uniform_slots[t]) for t in uniform_slots if t != TIER_CPU), np.int64)
        plan.metrics.update({f"before_{k}": v for k, v in expected_cold(h, g0, top_k=top_k, rows=rows).items()})
        # formhp-gguf-boot-1031: plan_lines prints "host share before -> after" whenever before_* exists (the count path
        # sets it above); without it the first GGUF boot died in plan_lines with KeyError 'before_host_share'.
        s0 = curves.sum()
        host0 = int(uniform_slots.get(TIER_HOST, 0))
        plan.metrics["before_host_share"] = float(curves[:, :host0].sum() / s0) if s0 > 0 else 0.0
    s = curves.sum()
    plan.metrics["after_host_share"] = float(sum(curves[l, :int(hcount[l])].sum() for l in range(L)) / s) if s > 0 else 0.0
    return plan


@dataclass(frozen=True)
class BranchCosts:
    """Time of each branch of a MoE window, in microseconds (formhp-slotcost-1026): per TOUCHED expert (``*_us``: the
    distinct experts of that tier the window's rows route to -- a Marlin / AVX2 pass reads each one once for all rows) plus
    a FIXED part per request (``*_fixed_us``: a layer-window with at least one expert on that tier -- the peer's turn, BAR1
    and flag latency, the CPU door round trip). ``rows`` = the decode window rows these costs apply at (the boot's measured
    median); the planner prices every layer at that operating point. ``source`` names where the numbers came from,
    ``key`` the tier-cost store entry (``formhp_tier_cost``; '' = not from the store)."""

    host_us: float
    peer_us: float
    cpu_us: float
    host_fixed_us: float = 0.0
    peer_fixed_us: float = 0.0
    cpu_fixed_us: float = 0.0
    source: str = "unset"
    rows: int = 1
    key: str = ""
    #: formhp-v100-1106: per partner seat ``(compute_scale, fixed_scale)`` -- the multipliers of ``peer_us`` / ``peer_fixed_us``
    #: for that seat's card (``formhp_topology.seat_scales`` from its ``PeerCard``; the measured costs above are the reference
    #: card's). () or all (1, 1) = identical cards: the window model of before, bit for bit.
    seat_scale: Tuple[Tuple[float, float], ...] = ()
    #: formhp-v100-1106: per seat its share of the partners' capacity if it is a DECODE-ONLY card
    #: (``PeerCard.prefill`` False: dealt the coldest end of the GPU block, ``deal_placement(cold_tiers=...)``), else 0.0.
    #: () = no such card.
    seat_cold: Tuple[float, ...] = ()
    #: nemochonk-1219 (e18): the CARD tiers ("host" / "peer") whose per-expert term is NOT a measurement, each with its reason --
    #: ``(("host", "161.8+0/expert, n=17.9: no positive per-expert term"), ...)``. A model "fixed per request + per touched expert"
    #: without a measured slope cannot split a layer between cards: the split is all-or-nothing and turns on noise (see
    #: :func:`card_split_unpriced`). () = every card tier is priced (a measured entry, the operator's explicit costs, a prior's meta).
    unpriced: Tuple[Tuple[str, str], ...] = ()

    def uneven(self, n_peers: int) -> bool:
        """True when the seats' cards differ (a scale list for exactly ``n_peers`` seats, not all (1, 1), or a decode-only
        seat)."""
        sc = self.seat_scale
        if not (bool(sc) and len(sc) == int(n_peers)):
            return False
        return any((float(a), float(b)) != (1.0, 1.0) for a, b in sc) or any(float(c) > 0.0 for c in self.seat_cold)

    def describe(self) -> str:
        out = (f"host {self.host_fixed_us:.4g}+{self.host_us:.4g}/expert peer {self.peer_fixed_us:.4g}+{self.peer_us:.4g}/expert "
               f"cpu {self.cpu_fixed_us:.4g}+{self.cpu_us:.4g}/expert us at {int(self.rows)} rows")
        if self.uneven(len(self.seat_scale)):
            cold = tuple(self.seat_cold) or (0.0,) * len(self.seat_scale)
            out += " seats " + ",".join(f"x{float(a):.3g}/x{float(b):.3g}" + ("/cold" if float(c) > 0 else "")
                                        for (a, b), c in zip(self.seat_scale, cold))
        if self.unpriced:
            out += "; no measured slope: " + ", ".join(str(t) for t, _w in self.unpriced)
        return out


#: The per-lookup costs FORMHP-SWAP-TUNE measured on formb21 (26.10., note): host 0.9, peer 5.65, cpu 54 us. A SEED
#: only -- used until a measurement is handed in (``FLLIPER_FORMHP_TIER_COST_US``, this rig's tier-cost store
#: ``formhp_tier_cost``, or the prior's meta ``cost_lookup_us``).
SEED_COSTS_US = (0.9, 5.65, 54.0)


def branch_costs(prior_path: str = "", env: Optional[Mapping[str, str]] = None) -> BranchCosts:
    """Explicit costs first: ``FLLIPER_FORMHP_TIER_COST_US`` ("host,peer,cpu[,host_fixed,peer_fixed,cpu_fixed[,rows]]"), then
    the prior's ``.meta.json`` key ``cost_lookup_us`` ({host, peer, cpu[, *_fixed, rows]} -- what the boot that wrote the prior
    measured), else the formb21 seed (named). This rig's MEASURED store sits between the two (``formhp_tier_cost.plan_costs``)."""
    env = os.environ if env is None else env
    raw = str(env.get("FLLIPER_FORMHP_TIER_COST_US", "") or "").strip()
    if raw:
        try:
            v = [float(x) for x in raw.split(",") if x.strip()]
            if len(v) >= 3 and all(x >= 0 for x in v):
                fx = (v[3:6] + [0.0, 0.0, 0.0])[:3]
                rows = int(v[6]) if len(v) >= 7 and v[6] >= 1 else 1
                return BranchCosts(v[0], v[1], v[2], fx[0], fx[1], fx[2], "FLLIPER_FORMHP_TIER_COST_US", rows)
        except ValueError:
            pass
    meta_path = f"{prior_path}.meta.json" if prior_path else ""
    if meta_path and os.path.exists(meta_path):
        try:
            with open(meta_path) as handle:
                c = json.load(handle).get("cost_lookup_us")
            if isinstance(c, dict) and all(k in c for k in ("host", "peer", "cpu")):
                return BranchCosts(float(c["host"]), float(c["peer"]), float(c["cpu"]), float(c.get("host_fixed", 0.0)),
                                   float(c.get("peer_fixed", 0.0)), float(c.get("cpu_fixed", 0.0)),
                                   f"prior meta cost_lookup_us ({meta_path})", max(1, int(c.get("rows", 1))))
        except (OSError, ValueError, TypeError):
            pass
    fmt_seed = format_seed_costs()
    if fmt_seed is not None:
        return fmt_seed
    own, why = model_seed_costs()
    if own is not None:
        return BranchCosts(*own, source=f"seed: {why} (no measurement handed in)")
    if why:
        # nemochonk-1219 (e18): a model with its OWN plan profile and no tier-cost seed in it -- the formb21 numbers are the Qwen Form B
        # boots' measurement, not this model family's: they stay the numbers of the lines, and price NO card split
        return BranchCosts(*SEED_COSTS_US, source=f"seed: formb21 FORMHP-SWAP-TUNE (no measurement handed in); {why}",
                           unpriced=(("host", why), ("peer", why)))
    return BranchCosts(*SEED_COSTS_US, source="seed: formb21 FORMHP-SWAP-TUNE (no measurement handed in)")


#: nemochonk-1219 (e18): the model plan profile's key of a model family's OWN tier-cost seed -- "host,peer,cpu[,host_fixed,peer_fixed,
#: cpu_fixed]" in us as a sequence of 3 or 6 numbers, measured on that family (``formhp_plan.set_model_profile``)
PROFILE_SEED_KEY = "tier_cost_seed_us"


def model_seed_costs() -> Tuple[Optional[Tuple[float, ...]], str]:
    """nemochonk-1219 (e18): ``(costs, why)`` -- the SEED of the boot's model FAMILY. The formb21 seed (0.9 / 5.65 / 54 us) was
    measured on the Qwen Form B boots; it is the seed of every boot WITHOUT a model plan profile (``formhp_plan.model_profile()``
    empty: "the Qwen plan reads the tables as they are") -> ``(None, '')``: the caller's seed, as ever. A model with its own plan
    profile has a seed only if the profile carries one (:data:`PROFILE_SEED_KEY`) -> ``(that, its source)``; without ->
    ``(None, why)``: no seed for this family, the card split is not priced until this rig has measured the model."""
    try:
        from flliper.srt import formhp_plan as _fp

        prof = _fp.model_profile()
    except Exception:  # noqa: BLE001 -- no plan module (a stand-in): the seed as ever
        return None, ""
    if not prof:
        return None, ""
    raw = prof.get(PROFILE_SEED_KEY)
    try:
        v = tuple(float(x) for x in raw) if raw is not None else ()
    except (TypeError, ValueError):
        v = ()
    if len(v) in (3, 6) and all(x >= 0 for x in v) and v[0] > 0 and v[1] > 0:
        return v, f"the model plan profile's {PROFILE_SEED_KEY} ({prof.get('source', 'no source named')})"
    return None, (f"the formb21 seed is the Qwen Form B boots' measurement and this model's plan profile carries no {PROFILE_SEED_KEY} "
                  f"({prof.get('source', 'no source named')})")


def card_split_unpriced(costs: Optional["BranchCosts"]) -> str:
    """nemochonk-1219 (e18): '' = the split of a layer's GPU experts between the CARD tiers may be priced (every card tier has a
    measured per-expert term); else the plan line's reason -- ``tier host has no measured slope (...); tier peer ...``.

    WHY. The window model prices a tier's branch as ``fixed x P(the tier has an entry in the window) + per_expert x D`` and splits a
    layer by ``max(host, peer)``. A branch without experts costs nothing, so without a slope the split is ALL-OR-NOTHING per layer
    and flips with the sign of noise. Computed 20.12.2026 on Mistral Large 5 (three cards, every expert has a card row, heat prior
    of 19.12.; host places per layer / host share of the lookups):

        Qwen's seed                 0+0.9   / 0+5.65        27..509   84 %
        Qwen's entry of 18.12.      45.4+0.29 / 65.5+0.55   44..509   93 %
        this model's entry as is    161.8+0 / 148.5+0.86    71..190   97 %
        ... the host at +0.05       161.8+0.05 / 148.5+0.86  0..509   31 %
        ... the host at the seed    161.8+0.9 / 148.5+0.86   0..509   29 %

    and the device contradicts every one of them: the 5090 computes its experts as fast at 75 % of the lookups as at 48 %
    (host_marlin_ms 1.60 against 1.58, windows of 20.12.) -- at decode rows the card pays the kernel's launch, not the
    expert -- while the prefill, which this model does not see, ran at 2473 tok/s on host=[63..509] against 4849 on equal rows.
    Then the rows of the card tiers stay in proportion to the cards on every layer and the heat decides only WHO sits where; the
    cold set per layer by heat (the module's purpose) is untouched. ``costs`` None (a caller without costs): '' -- as before."""
    if costs is None:
        return ""
    bad = [(str(t), str(w)) for t, w in (getattr(costs, "unpriced", ()) or ()) if str(t) in ("host", "peer")]
    return "; ".join(f"tier {t} has no measured slope ({w})" for t, w in bad)


#: formhp-exl3-1121 (cost 1): what ExLlamaV3's expert kernels cost on THIS rig, measured in the boot gap of X3A20 (21.11., one decode tier
#: call of 8 rows as a recorded graph over an arena as wide as the host's, by lookups and distinct experts, test_time_of_a_decode_tier_call_...):
#: 5090 = 20.1 us + 1.70 a touched expert + 0.56 a lookup; 3080 = 35.2 + 4.68 + 0.67 (+ ~17 us request / answer); the CPU tier's fast kernel
#: 0.25-0.53 ms a lookup. As (host, peer, cpu per touched expert; host, peer, cpu fixed per request) at 8 rows.
SEED_COSTS_EXL3_US = (2.3, 5.4, 400.0, 20.0, 52.0, 200.0)
SEED_COSTS_EXL3_ROWS = 8


def format_seed_costs() -> Optional["BranchCosts"]:
    """The seed of the boot's expert FORMAT where one is measured (EXL3), else None (the formb21 seed). A seed is what a boot plans with before
    this rig's store has an entry of its own (``formhp_tier_cost.plan_costs``); it is named in the plan line like every other source."""
    try:
        from flliper.srt import formhp_expert_format as _ef

        name = str(getattr(_ef.current(), "name", "") or "")
    except Exception:  # noqa: BLE001 -- no boot format (a tool, a test): the general seed
        return None
    if name != "exl3":
        return None
    return BranchCosts(*SEED_COSTS_EXL3_US, source="seed: EXL3 kernels measured on this rig (boot gap X3A20: 5090 20.1 us + 1.70/expert + 0.56/lookup, "
                       "3080 35.2 + 4.68 + 0.67 + ~17 us round trip)", rows=SEED_COSTS_EXL3_ROWS)


def window_guard_vs_greedy() -> bool:
    """§70 ``FLLIPER_FORMHP_LAYERSLOTS_GUARD_GREEDY`` (default on): the window objective's refusal guard compares against the lookup greedy
    (cold-minimal for these bytes), not only against the uniform counts (0 = the formhp-pffp4decode-1030 guard as it was)."""
    from flliper.srt.environ import envs

    if str(os.environ.get("FLLIPER_FORMHP_LAYERSLOTS_GUARD_GREEDY", "") or "").strip().lower() == "off":
        return False   # the old spelling: EnvBool does not parse "off"
    return bool(envs.FLLIPER_FORMHP_LAYERSLOTS_GUARD_GREEDY.get())


def window_cold_tol() -> float:
    """§70 ``FLLIPER_FORMHP_LAYERSLOTS_WINDOW_COLD_TOL`` (default 0.05, RELATIVE to the lookup greedy's cold share): how much colder than the greedy
    a window plan may be and still stand. The pffp4decode incident was +33..36 % against uniform; 230dz's silent trade +0.16 %. A plan inside the
    tolerance but colder than the greedy is kept and NAMED (``window_trade_*`` metrics, a plan line), never silent; 0 = the greedy exactly."""
    from flliper.srt.environ import envs

    return max(0.0, float(envs.FLLIPER_FORMHP_LAYERSLOTS_WINDOW_COLD_TOL.get()))


def lend_aware_on() -> bool:
    """F3 (hostslots-flach-1106) ``FLLIPER_FORMHP_LEND_AWARE`` (default on): the plan prices the victims the chunk room's
    lend will take from the host's coldest end (0/off = the plan as it was, bit for bit)."""
    from flliper.srt.environ import envs

    if str(os.environ.get("FLLIPER_FORMHP_LEND_AWARE", "") or "").strip().lower() == "off":
        return False   # the old spelling: EnvBool does not parse "off"
    return bool(envs.FLLIPER_FORMHP_LEND_AWARE.get())


#: a layer counts as CPU-critical when its window waits for the CPU tier in at least this share of the windows -- the
#: definition of "critical" (the majority of windows), not a tuning knob
CRITICAL_SHARE = 0.5


class WindowCurves:
    """The sorted heat of every layer as the expected work of an R-row decode window: per expert the probability one token
    routes to it (``p = top_k x heat / layer sum``, clipped below 1), per prefix ``[0, n)`` the expected number of TOUCHED
    experts (``sum 1 - (1 - p)^R``) and the log probability that NONE of them is touched (``sum R log(1 - p)``) -- so any
    contiguous tier range [a, b) of the sorted order has its expected distinct experts and its chance to carry a request in
    O(1)."""

    def __init__(self, curves: np.ndarray, *, top_k: int = 1, rows: int = 1):
        v = np.asarray(curves, dtype=np.float64)
        self.L, self.E = v.shape
        lsum = v.sum(axis=1, keepdims=True)
        p = np.divide(float(top_k) * v, lsum, out=np.zeros_like(v), where=lsum > 0)
        p = np.clip(p, 0.0, 1.0 - 1e-12)
        R = max(1, int(rows))
        zero = np.zeros((self.L, 1))
        self.touch = np.concatenate([zero, np.cumsum(1.0 - (1.0 - p) ** R, axis=1)], axis=1)
        self.logmiss = np.concatenate([zero, np.cumsum(R * np.log1p(-p), axis=1)], axis=1)
        self.idx = np.arange(self.L)

    def branches(self, h: np.ndarray, g: np.ndarray, costs: BranchCosts, n_peers: int):
        """Per layer: host time, one peer's time (the block split evenly by heat, ``balance_peer_block``), the CPU tier's
        chance to carry a request ``pc`` and its expected touched experts ``dc``."""
        i = self.idx
        n = max(1, int(n_peers))
        dh = self.touch[i, h]
        ph = 1.0 - np.exp(self.logmiss[i, h])
        dp = (self.touch[i, g] - dh) / n
        pp = 1.0 - np.exp((self.logmiss[i, g] - self.logmiss[i, h]) / n)
        dc = self.touch[:, -1] - self.touch[i, g]
        pc = 1.0 - np.exp(self.logmiss[:, -1] - self.logmiss[i, g])
        th = ph * costs.host_fixed_us + costs.host_us * dh
        if costs.uneven(n):
            # formhp-v100-1106: unequal partner cards. The placement deals the peer block so that heat x (compute_scale x
            # fixed_scale) balances (``balance_peer_block`` with ``peer_cost_of``): seat s carries the share
            # w_s / sum(w), w_s = 1 / (compute_scale x fixed_scale), of the block's touched experts and of its log-miss mass.
            # The peer branch is the SLOWEST seat (the host waits for every partner): max_s (P_s x fixed_s + per_expert_s x d_s).
            tp = self._uneven_peer(h, g, dh, costs)
            return th, tp, pc, dc
        tp = pp * costs.peer_fixed_us + costs.peer_us * dp
        return th, tp, pc, dc

    def _uneven_peer(self, h: np.ndarray, g: np.ndarray, dh: np.ndarray, costs: BranchCosts) -> np.ndarray:
        """The slowest partner seat per layer. The peer block [h, g) of the sorted heat: the decode-only (cold) seats hold its
        coldest end [w, g), ``g - w = round(cold share x (g - h))``, the others the warm range [h, w); inside each range the
        seats share the touched experts and the log-miss mass by 1 / (compute_scale x fixed_scale)."""
        i = self.idx
        sc = [(float(a), float(b)) for a, b in costs.seat_scale]
        cold = [float(c) for c in costs.seat_cold] if len(costs.seat_cold) == len(sc) else [0.0] * len(sc)
        fc = sum(cold)
        if fc > 0.0:
            P = np.asarray(g, dtype=np.int64) - np.asarray(h, dtype=np.int64)
            w_ = np.asarray(g, dtype=np.int64) - np.rint(fc * P).astype(np.int64)
            if fc < 1.0:  # a warm partner keeps >= 1 expert where the block has room for one
                w_ = np.maximum(w_, np.minimum(np.asarray(h, dtype=np.int64) + 1, np.asarray(g, dtype=np.int64)))
        else:
            w_ = np.asarray(g, dtype=np.int64)
        ranges = ((False, self.touch[i, w_] - dh, self.logmiss[i, w_] - self.logmiss[i, h]),
                  (True, self.touch[i, g] - self.touch[i, w_], self.logmiss[i, g] - self.logmiss[i, w_]))
        tp = None
        for is_cold, D, LM in ranges:
            seats = [(a, b) for (a, b), c in zip(sc, cold) if (c > 0.0) == is_cold]
            if not seats:
                continue
            wts = [1.0 / (a * b) for a, b in seats]
            W = sum(wts)
            for (a, b), ws in zip(seats, wts):
                share = ws / W
                t = (1.0 - np.exp(share * LM)) * costs.peer_fixed_us * b + costs.peer_us * a * (share * D)
                tp = t if tp is None else np.maximum(tp, t)
        return tp

    def layer_times(self, h: np.ndarray, g: np.ndarray, costs: BranchCosts, n_peers: int):
        """Expected window time per layer (us): the GPU branches ``G = max(host, peer)`` race the CPU tier, whose touched
        experts ``k`` in one window are Poisson with the expected count ``dc`` (a sum of rare independent touches): ``E[max(G,
        cpu_fixed [k > 0] + cpu_us k)]`` -- a window without a CPU request waits for the GPUs only, one with a single cold
        expert may still be GPU-bound. Returns (time, host, peer, P(the CPU binds), pc = P(k > 0), dc)."""
        th, tp, _pc_exact, dc = self.branches(h, g, costs, n_peers)
        gpu = np.maximum(th, tp)
        lam = np.maximum(dc, 0.0)
        kmax = int(np.ceil(float(lam.max()) + 8.0 * np.sqrt(float(lam.max())) + 8.0)) if lam.size else 1
        k = np.arange(kmax + 1, dtype=np.float64)[:, None]
        # Poisson pmf by the recursion p_k = p_{k-1} lam / k (no factorials), the tail lumped into the last term
        pmf = np.empty((kmax + 1, lam.size))
        pmf[0] = np.exp(-lam)
        for i in range(1, kmax + 1):
            pmf[i] = pmf[i - 1] * lam / i
        pmf[-1] += np.maximum(0.0, 1.0 - pmf.sum(axis=0))
        tc = np.where(k > 0, costs.cpu_fixed_us + costs.cpu_us * k, 0.0)
        t = (pmf * np.maximum(gpu[None, :], tc)).sum(axis=0)
        bind = (pmf * (tc > gpu[None, :])).sum(axis=0)
        return t, th, tp, bind, 1.0 - pmf[0], dc


def window_times(curves: np.ndarray, h: Sequence[int], g: Sequence[int], costs: BranchCosts, *, n_peers: int,
                 top_k: int = 1, wc: Optional[WindowCurves] = None) -> Tuple[np.ndarray, Dict[int, int]]:
    """Per layer the expected time of ONE decode window of ``costs.rows`` rows (us, ``WindowCurves.layer_times``) -- and per
    branch the number of layers it is the critical one of: the CPU when the window waits for it in at least
    ``CRITICAL_SHARE`` of the windows, else the slower of host and peer."""
    wc = wc if wc is not None else WindowCurves(curves, top_k=top_k, rows=costs.rows)
    hh, gg = np.asarray(h, dtype=np.int64), np.asarray(g, dtype=np.int64)
    t, th, tp, bind, _pc, _dc = wc.layer_times(hh, gg, costs, n_peers)
    cpu_crit = bind >= CRITICAL_SHARE
    host_crit = ~cpu_crit & (th >= tp)
    peer_crit = ~cpu_crit & ~host_crit
    return t, {TIER_HOST: int(host_crit.sum()), TIER_PEER1: int(peer_crit.sum()), TIER_CPU: int(cpu_crit.sum())}


def _objective(wc: WindowCurves, costs: BranchCosts, n_peers: int, eps: float):
    """Per-layer objective: the expected window time + ``eps`` x (the GPU window ``max(host, peer)`` + the CPU's expected
    time). The tie-break keeps host and peers balanced where the CPU binds (the layout stays right when the CPU gets
    faster -- no tier left to dominate the GPU side), and a layer whose CPU is far below its critical branch still prefers
    fewer cold experts."""

    def cost(hh: np.ndarray, gg: np.ndarray) -> np.ndarray:
        t, th, tp, _bind, pc, dc = wc.layer_times(hh, gg, costs, n_peers)
        return t + eps * (np.maximum(th, tp) + pc * costs.cpu_fixed_us + costs.cpu_us * dc)

    return cost


def _gpu_balance(wc: WindowCurves, costs: BranchCosts, n_peers: int, eps: float, lend: Optional[Tuple[np.ndarray, float]] = None):
    """Per-layer objective of the HOST/PEER split: the GPU window ``max(host, peer)`` (Basalt ``spread_experts``: the least
    loaded tier per speed takes the next expert -- here by measured time, so neither GPU tier dominates its layer) + ``eps``
    x the expected window time. F3 (hostslots-flach-1106): with ``lend = (v, gamma)`` + the expected VICTIM loss of the chunk room's
    lend (``lend_loss``: the host's ``v[l]`` coldest experts fall to the CPU tier) -- separable per layer, ``v`` and ``gamma`` frozen from the
    start plan; None = bit for bit as before."""
    lv = None if lend is None else (np.asarray(lend[0], dtype=np.int64), float(lend[1]))

    def cost(hh: np.ndarray, gg: np.ndarray) -> np.ndarray:
        t, th, tp, _bind, _pc, _dc = wc.layer_times(hh, gg, costs, n_peers)
        out = np.maximum(th, tp) + eps * t
        if lv is not None:
            out = out + lend_loss(wc, hh, lv[0], costs, lv[1])
        return out

    return cost


def host_floor_of(host_units: int, n_layers: int, asked: int) -> int:
    """``asked``, where it takes at most three quarters of what the card holds in a layer on average; else 1: a card that small would have to spread its experts almost evenly for the bound, and
    the heat of the layers would no longer decide anything (the three-card reference: 65 a layer)."""
    return max(1, int(asked)) if 4 * int(asked) * max(1, int(n_layers)) <= 3 * int(host_units) else 1


def lift_host(loss: Any, h: np.ndarray, g: np.ndarray, floor: int, *, n_peers: int) -> np.ndarray:
    """qwen-v100-1223: the host counts ``h`` with at least ``floor`` in every layer that has room for it (``g`` - one expert per partner); each expert comes from the layer above the bound where
    ``loss(h)`` (per layer) grows least by giving it. The total stays. Counts that keep the bound come back as they are."""
    h = np.asarray(h, dtype=np.int64).copy()
    want = np.minimum(int(floor), np.asarray(g, dtype=np.int64) - int(n_peers))
    while True:
        short = np.nonzero(h < want)[0]
        rich = h > np.maximum(want, 1)
        if not short.size or not rich.any():
            return h
        d = np.where(rich, loss(np.where(rich, h - 1, h)) - loss(h), np.inf)
        h[int(np.argmin(d))] -= 1
        h[int(short[0])] += 1


def _local_search(cost: Any, h: np.ndarray, g: np.ndarray, *, n_peers: int, E: int, cpu_floor: int,
                  kinds: Sequence[str] = ("g", "h"), max_iter: int = 100000, host_floor: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """Move one expert-layer at a time -- ``g`` (the layer's GPU total, host count fixed) or ``h`` (the host count, the
    layer's GPU total fixed: its peer count moves the other way) -- from the layer where it costs least to the layer where
    it saves most, while the sum over layers of ``cost`` falls. Totals and floors are kept: host >= ``host_floor``, peers >= n_peers,
    cpu >= cpu_floor per layer."""
    h, g = np.asarray(h, dtype=np.int64).copy(), np.asarray(g, dtype=np.int64).copy()
    inf = np.inf
    for _ in range(int(max_iter)):
        base = cost(h, g)
        best = None
        for kind in kinds:
            if kind == "g":
                ok_m, ok_p = g - 1 >= h + n_peers, g + 1 <= E - cpu_floor
                dm = np.where(ok_m, cost(h, np.where(ok_m, g - 1, g)) - base, inf)
                dp = np.where(ok_p, cost(h, np.where(ok_p, g + 1, g)) - base, inf)
            else:
                ok_m, ok_p = h - 1 >= max(1, int(host_floor)), h + 1 <= g - n_peers
                dm = np.where(ok_m, cost(np.where(ok_m, h - 1, h), g) - base, inf)
                dp = np.where(ok_p, cost(np.where(ok_p, h + 1, h), g) - base, inf)
            order_m, order_p = np.argsort(dm, kind="stable"), np.argsort(dp, kind="stable")
            am, bp = int(order_m[0]), int(order_p[0])
            if am == bp:  # the same layer: take the second best of the cheaper side
                if dm.size < 2:
                    continue
                alt = [(dm[int(order_m[1])] + dp[bp], int(order_m[1]), bp), (dm[am] + dp[int(order_p[1])], am, int(order_p[1]))]
                gain, am, bp = min(alt)
            else:
                gain = dm[am] + dp[bp]
            if gain < -1e-12 and (best is None or gain < best[0]):
                best = (gain, kind, am, bp)
        if best is None:
            break
        _gain, kind, am, bp = best
        if kind == "g":
            g[am] -= 1
            g[bp] += 1
        else:
            h[am] -= 1
            h[bp] += 1
    return h, g


def refine_max_branch(curves: np.ndarray, h: np.ndarray, g: np.ndarray, costs: BranchCosts, *, n_peers: int,
                      cpu_floor: int = 1, max_iter: int = 100000, top_k: int = 1,
                      wc: Optional[WindowCurves] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Local search from a start layout on the expected window time (``_local_search`` over both kinds of move)."""
    v = np.asarray(curves, dtype=np.float64)
    L, E = v.shape
    wc = wc if wc is not None else WindowCurves(v, top_k=top_k, rows=costs.rows)
    # the tie-break weight: below the smallest change of the maximum one expert-layer can make (scale-free)
    cost = _objective(wc, costs, n_peers, 1.0 / (16.0 * max(1, L)))
    return _local_search(cost, h, g, n_peers=n_peers, E=E, cpu_floor=cpu_floor, max_iter=max_iter)


def lagrange_gpu_counts(wc: WindowCurves, h: np.ndarray, g: np.ndarray, costs: BranchCosts, *, n_peers: int,
                        cpu_floor: int = 1) -> np.ndarray:
    """The GPU total per layer ``g`` (sum kept, host counts ``h`` fixed) by Lagrangian relaxation over the WHOLE per-layer
    cost curve: for a price ``lam`` per expert-layer every layer takes ``argmin_g f_l(g) + lam g``; ``lam`` is bisected to
    the budget and the rest dealt by the smallest marginal cost. Unlike the one-unit local search this sees moves that pay
    only after many units (cleaning a layer of its CPU requests: each of the first experts raises the window, the last
    ones remove the CPU's fixed part) -- Everett's generalised Lagrange multipliers for a separable, non-convex allocation."""
    L, E = wc.L, wc.E
    h = np.asarray(h, dtype=np.int64)
    budget = int(np.asarray(g).sum())
    cols = np.arange(E + 1)
    f = np.empty((L, E + 1))
    for c in range(E + 1):  # column by column: one vectorised call per candidate count, every layer at once
        f[:, c] = wc.layer_times(h, np.full(L, c, np.int64), costs, n_peers)[0]
    f[(cols[None, :] < (h + n_peers)[:, None]) | (cols[None, :] > E - cpu_floor)] = np.inf

    def pick(lam: float) -> np.ndarray:
        return np.argmin(f + lam * cols[None, :], axis=1)

    lo = 0.0
    hi = float(np.nanmax(np.where(np.isfinite(f), f, 0.0))) + 1.0  # above any saving one expert-layer can bring
    if int(pick(lo).sum()) <= budget:
        hi = lo
    for _ in range(100):
        if hi - lo <= 1e-9 * max(1.0, hi):
            break
        mid = 0.5 * (lo + hi)
        if int(pick(mid).sum()) > budget:
            lo = mid
        else:
            hi = mid
    out = pick(hi).astype(np.int64)
    rem = budget - int(out.sum())
    while rem != 0:  # the multiplier lands on a plateau: deal the rest one unit at a time by the marginal cost
        step = 1 if rem > 0 else -1
        nxt = np.clip(out + step, 0, E)
        d = f[np.arange(L), nxt] - f[np.arange(L), out]
        d[nxt == out] = np.inf
        l = int(np.argmin(d))
        if not np.isfinite(d[l]):
            break
        out[l] += step
        rem -= step
    return out


def optimise_window(curves: np.ndarray, h: np.ndarray, g: np.ndarray, costs: BranchCosts, *, n_peers: int,
                    cpu_floor: int = 1, top_k: int = 1,
                    lend: Optional[Tuple[np.ndarray, float]] = None, host_floor: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """The layout of the window objective, in two roles: the GPU total per layer ``g`` (= the cold set, what the CPU sees)
    minimises the expected window time -- by local search from the lookup greedy and from the Lagrangian counts -- and the
    host count ``h`` balances the GPU window (``_gpu_balance``: host and peers by measured time, neither dominating its
    layer, also where the CPU hides them today). Of the start and the two candidates the one with the smaller expected
    window wins (never worse than the start). F3 (hostslots-flach-1106): ``lend = (v, gamma)`` (``lend_targets``) adds the expected victim loss
    of the chunk room's lend to the host/peer split and to the candidate choice -- the host slots pile up where the coldest host experts are
    cheap to lose; ``g`` (the static cold set) is not moved by the term itself. ``host_floor`` (qwen-v100-1223): the start is lifted to it (:func:`lift_host`), no move goes below."""
    v = np.asarray(curves, dtype=np.float64)
    L, E = v.shape
    wc = WindowCurves(v, top_k=top_k, rows=costs.rows)
    eps = 1.0 / (16.0 * max(1, L))
    cost = _objective(wc, costs, n_peers, eps)
    bal = _gpu_balance(wc, costs, n_peers, eps, lend=lend)
    h0, g0 = np.asarray(h, dtype=np.int64), np.asarray(g, dtype=np.int64)
    floor = host_floor_of(int(h0.sum()), L, host_floor)
    kw = dict(n_peers=n_peers, E=E, cpu_floor=cpu_floor, host_floor=floor)
    if floor > 1:
        h0 = lift_host(lambda hh: bal(hh, g0), h0, g0, floor, n_peers=n_peers)
    cands = [(h0, g0)]
    hb, _ = _local_search(bal, h0, g0, kinds=("h",), **kw)
    for gs in (g0, lagrange_gpu_counts(wc, hb, g0, costs, n_peers=n_peers, cpu_floor=cpu_floor)):
        if int(gs.sum()) != int(g0.sum()) or not (gs - hb >= n_peers).all():
            continue
        _, gc = _local_search(cost, hb, gs, kinds=("g",), **kw)
        hc, _ = _local_search(bal, hb, gc, kinds=("h",), **kw)
        cands.append((hc, gc))
    if lend is None:
        return min(cands, key=lambda hg: float(cost(*hg).sum()))
    lv, lg = np.asarray(lend[0], dtype=np.int64), float(lend[1])
    return min(cands, key=lambda hg: float(cost(*hg).sum()) + float(lend_loss(wc, hg[0], lv, costs, lg).sum()))


# ---------------------------------------------------------------------------------------------------------------------
# F3 (hostslots-flach-1106): the chunk room's lend in the objective
# ---------------------------------------------------------------------------------------------------------------------
#: the host tier keeps at least one slot per layer under the lend (``formhp_kv_elastic.MIN_HOST_SLOTS``; a test pins the equality -- this
#: module stays numpy-only)
LEND_HOST_FLOOR = 1


def lend_prob_matrix(curves: np.ndarray, top_k: int) -> np.ndarray:
    """``p[l][i]`` = expected lookups per token on the expert of rank ``i`` of layer ``l`` (``top_k x heat / layer sum``, clipped below 1) --
    the same q as ``expected_cold`` / ``WindowCurves``."""
    v = np.asarray(curves, dtype=np.float64)
    lsum = v.sum(axis=1, keepdims=True)
    return np.clip(np.divide(float(top_k) * v, lsum, out=np.zeros_like(v), where=lsum > 0), 0.0, 1.0 - 1e-12)


def lend_targets(p: np.ndarray, h: Sequence[int], rows: int, floor: int = LEND_HOST_FLOOR) -> Tuple[np.ndarray, float]:
    """The victims of a lend of ``rows`` expert rows -> ``(v per layer, gamma)``: the host gives up its coldest experts first, GLOBALLY by price
    (the HEAT-LADDER's rule, ``formhp_kv_elastic`` ``steps.sort()``: the cheapest prefix over all layers), every layer keeping ``floor``
    slots. The j-th victim of layer ``l`` costs ``m[l][j] = p[l][h[l] - 1 - j]`` (ascending in j: the sort falls downwards); ``gamma`` is the
    water level = the price of the last victim taken (0 when nothing is lent). The prior's heat prices them, the live heat shifts them by
    drift (the cascade straightens the rest)."""
    pm = np.asarray(p, dtype=np.float64)
    hh = np.asarray(h, dtype=np.int64)
    L = hh.size
    prices: List[float] = []
    layer_i: List[int] = []
    j_i: List[int] = []
    for l in range(L):
        n = max(0, int(hh[l]) - int(floor))
        if n:
            prices.append(pm[l, int(hh[l]) - 1 - np.arange(n)])
            layer_i.append(np.full(n, l, np.int64))
            j_i.append(np.arange(n, dtype=np.int64))
    v = np.zeros(L, np.int64)
    if not prices or int(rows) <= 0:
        return v, 0.0
    pr, li, ji = np.concatenate(prices), np.concatenate(layer_i), np.concatenate(j_i)
    order = np.lexsort((li, ji, pr))  # by price, ties: the lower j first (a prefix per layer), then the lower layer: deterministic
    take = order[:min(int(rows), order.size)]
    np.add.at(v, li[take], 1)
    return v, float(pr[take].max())


def lend_loss(wc: "WindowCurves", h: Sequence[int], v: Sequence[int], costs: "BranchCosts", gamma: float = 0.0) -> np.ndarray:
    """Per layer the expected window time (us) the lend's victims cost: the host's ``v[l]`` coldest experts [h - v, h) fall to the CPU tier --
    ``costs.cpu_us`` x their expected touched experts at the window's rows. A layer with fewer than ``v`` experts to give (host count h <=
    v + floor) gives what it has (``h - floor``) and the rest is charged at the water level ``gamma`` -- the marginal victim of the other
    layers -- so a smaller host count never makes the lend cheaper by running out of victims."""
    hh = np.asarray(h, dtype=np.int64)
    vv = np.asarray(v, dtype=np.int64)
    have = np.maximum(hh - LEND_HOST_FLOOR, 0)
    got = np.minimum(vv, have)
    i = wc.idx
    lost = wc.touch[i, hh] - wc.touch[i, hh - got]
    rows = max(1, int(costs.rows))
    t_gamma = 1.0 - (1.0 - min(max(float(gamma), 0.0), 1.0 - 1e-12)) ** rows
    return float(costs.cpu_us) * (lost + (vv - got) * t_gamma)


def with_peer_cards(costs: BranchCosts, cards: Sequence[Any], env: Optional[Mapping[str, str]] = None,
                    units: Optional[Sequence[int]] = None, seat_scale: Optional[Sequence[Tuple[float, float]]] = None) -> BranchCosts:
    """formhp-v100-1106: ``costs`` (measured on the reference card) with the per-seat scales of ``cards``
    (``formhp_topology.PeerCard``, seat order) and, for decode-only cards (``prefill`` False), their share of the partners'
    capacity (``units`` per seat, seat order; None = equal). Identical prefill-taking cards give all (1, 1) and no cold seat:
    the very same object back, the window model is the v2 one.

    ``seat_scale`` (formhp-p1v100class-1107): the MEASURED per-seat (compute_scale, fixed_scale) of the card CLASSES
    (``formhp_class_cost.ClassCosts.seat_scales``: each class's own fitted per-expert / fixed cost against the reference class, from
    FORMHP-TIER-COST ``peer`` / ``peer_classes``) in place of the link-rate / ``compute_x`` guess of ``formhp_topology.seat_scales``.
    None = the topology scales, byte for byte."""
    import dataclasses

    from flliper.srt import formhp_topology as _topo

    if seat_scale is not None:
        sc = tuple((float(a), float(b)) for a, b in seat_scale)
        if len(sc) != len(cards):
            raise LayerSlotError(f"{len(sc)} measured seat scales for {len(cards)} partner cards")
    else:
        sc = tuple(_topo.seat_scales(cards, env))
    cold_seats = set(_topo.cold_seats(cards))
    if all((float(a), float(b)) == (1.0, 1.0) for a, b in sc) and not cold_seats:
        return costs  # identical cards: the very same object (the v2 plan, its repr and its store key unchanged)
    u = [float(x) for x in units] if units is not None else [1.0] * len(cards)
    if len(u) != len(cards) or sum(u) <= 0:
        raise LayerSlotError(f"{len(u)} seat capacities for {len(cards)} partner cards")
    tot = sum(u)
    seat_cold = tuple((u[s] / tot) if s in cold_seats else 0.0 for s in range(len(cards)))
    return dataclasses.replace(costs, seat_scale=sc, seat_cold=seat_cold if cold_seats else ())


def cold_tiers_of(cards: Sequence[Any]) -> Tuple[int, ...]:
    """formhp-v100-1106: ``deal_placement``'s ``cold_tiers`` in heat order -- S5e: every card that is not a Marlin (3080-class) card
    or takes no prefill rows (the V100 x16, then the x4), in seat order, the decode-only ones last."""
    from flliper.srt import formhp_placement as _fp
    from flliper.srt import formhp_topology as _topo

    cold = [s for s, c in enumerate(cards) if c.kernel != _topo.KERNEL_MARLIN and c.prefill]
    cold += [s for s in _topo.cold_seats(cards)]
    # 230v5b: a compact-row V100 is BOTH a non-Marlin prefill card and a cold seat -> (4, 5, 5); the placement then dealt
    # its block twice (numpy shape mismatch). One entry per seat, first occurrence keeps the heat order (x16, then x4).
    return tuple(_fp.peer_tier(s) for s in dict.fromkeys(cold))


def rebudget_for_room(units: Mapping[int, int], caps: Mapping[int, int], *, num_experts: int, num_layers: int,
                      cpu_floor: Optional[int] = None) -> Tuple[Dict[int, int], Dict[str, Any]]:
    """formhp-v100-1106 (ROOM GAIN): the V100s have more room than the rest of the experts needs, so the
    expert budget of the 5090 / 3080s may be chosen SMALLER (their freed VRAM goes to Room: wider prefill chunks, KV).

    ``units`` = expert-layers every GPU tier's card buys; ``caps`` = the wanted upper budget of donor tiers (expert-layers).
    A donor is lowered towards its cap only as far as the cards together still hold every expert-layer the GPUs can hold at
    all (``num_layers x (num_experts - cpu_floor)``): the room gain never moves an expert to the CPU tier. Donors are lowered
    in the order of ``caps`` (pass the 3080s before the 5090 to keep the host's hot experts). Returns (new units, report):
    report ``freed`` per tier (expert-layers), ``spare_before`` / ``spare_after`` and ``capped`` (True = every cap held)."""
    if cpu_floor is None:  # the plan's own floor: 0 once the cards hold every expert-layer (the CPU tier empty)
        cpu_floor = _cpu_floor(sum(int(u) for u in units.values()), int(num_layers) * int(num_experts))
    need = int(num_layers) * (int(num_experts) - int(cpu_floor))
    out = {int(t): int(u) for t, u in units.items()}
    spare = sum(out.values()) - need
    report: Dict[str, Any] = {"need": need, "spare_before": int(spare), "freed": {}, "capped": True}
    for t, cap in caps.items():
        t = int(t)
        if t not in out:
            raise LayerSlotError(f"room cap for tier {tier_label(t)}, which buys no expert-layers here")
        want = max(0, out[t] - max(0, int(cap)))
        give = max(0, min(want, spare))
        if give < want:
            report["capped"] = False
        if give:
            out[t] -= give
            spare -= give
            report["freed"][t] = give
    report["spare_after"] = int(spare)
    return out, report


def peer_cost_of(peer_us: float, cards: Sequence[Any], env: Optional[Mapping[str, str]] = None) -> Dict[int, float]:
    """formhp-v100-1106: ``deal_placement``'s ``peer_cost`` for partner cards ``cards`` (seat order): the reference per-lookup
    cost times each seat's heat weight (``formhp_topology.peer_cost_scale``). Two reference cards give
    ``{1: peer_us, 2: peer_us}`` -- the table formhp_construct builds today."""
    from flliper.srt import formhp_placement as _fp
    from flliper.srt import formhp_topology as _topo

    return {_fp.peer_tier(s): float(peer_us) * float(x) for s, x in enumerate(_topo.peer_cost_scale(cards, env))}


def cpu_light_need(curves: np.ndarray, costs: BranchCosts, *, top_k: int = 1) -> np.ndarray:
    """Per layer the GPU experts it needs so that fewer than ``CRITICAL_SHARE`` of its windows carry a CPU request at
    ``costs.rows`` rows: the smallest ``g`` with ``pc < 0.5`` (the CPU cannot be critical below it)."""
    wc = WindowCurves(np.asarray(curves, dtype=np.float64), top_k=top_k, rows=costs.rows)
    pc = 1.0 - np.exp(wc.logmiss[:, -1:] - wc.logmiss)
    return np.argmax(pc < CRITICAL_SHARE, axis=1).astype(np.int64)


def _counts_str(c: np.ndarray) -> str:
    return ",".join(str(int(x)) for x in np.asarray(c).tolist())


def lend_plan_line(plan: LayerSlotPlan) -> str:
    """F3 §3b: the plan's lend-aware line ('' when the plan never asked): where the lend came from, the victims' expected loss OFF-PLAN ->
    ON-PLAN, the host spans, the static cold share (unchanged: g is not moved by the term), the predicted victims per layer."""
    d = getattr(plan, "lend", None) or {}
    if not d:
        return ""
    note = d.get("note", "")
    if d.get("victims") is None:
        return f"layer-slots LEND-AWARE off: {note or 'no lend assumed'} (the plan prices no victims; the chunk room still lends at run time)"
    off, on = float(d["loss_off_us"]), float(d["loss_on_us"])
    pct = 100.0 * (on / off - 1.0) if off > 0 else 0.0
    dc = 100.0 * (float(d["cold_on"]) - float(d["cold_off"]))
    txt = (f"layer-slots LEND-AWARE: {note}; lend assumed {int(d['rows'])} expert rows ({int(np.sum(d['victims']))} victims, water level "
           f"{float(d['gamma']):.3g} lookups/token); expected victim loss under that lend: OFF-PLAN {off:.1f} us -> ON-PLAN {on:.1f} us "
           f"({pct:+.1f}%) | host [{d['host_off'][0]}..{d['host_off'][1]}] -> [{d['host_on'][0]}..{d['host_on'][1]}] | static cold "
           f"{100 * float(d['cold_off']):.4f}% -> {100 * float(d['cold_on']):.4f}% ({dc:+.4f} pp"
           f"{'; UNCHANGED' if abs(dc) < 1e-9 else ''}) | predicted victims per layer: {_counts_str(d['victims'])}")
    if d.get("dropped"):
        txt += f" | DROPPED: {d['dropped']}"
    return txt


def plan_lines(plan: LayerSlotPlan) -> List[str]:
    """The ``FORMHP-PLAN layer-slots`` lines (without the FORMHP-PLAN prefix)."""
    tot = plan.totals()
    head = (f"layer-slots: {'UNIFORM' if plan.is_uniform else 'PER LAYER by heat'} source={plan.source}; totals "
            + " ".join(f"{_NAME[t]}={tot[t]}" + (f"/{plan.units[t]}" if t in plan.units else "")
                       + f" [{int(np.asarray(plan.counts[t]).min())}..{int(np.asarray(plan.counts[t]).max())}]"
                       for t in sorted(plan.counts)))
    out = [head]
    if getattr(plan, "tier_split", ""):
        # nemochonk-1219 (e18): said in the plan, not found in the counts
        out.append(f"layer slots: tier split uniform -- {plan.tier_split}; the host holds the same count on every layer, the partners share "
                   "the rest by capacity, the heat decides who sits where, the cold set per layer is the lookup greedy's (a split by price needs a measured "
                   "per-expert term of EVERY card tier: without one it is all-or-nothing per layer and turns on noise)")
    for t in sorted(plan.counts):
        out.append(f"layer-slots {_NAME[t]}: {_counts_str(plan.counts[t])}")
    if getattr(plan, "host_floor", ""):
        out.append(f"layer-slots host bound: {plan.host_floor}")
    m = plan.metrics
    if "after_share" in m:
        parts = []
        if "before_share" in m:
            parts.append(f"cold share {100 * m['before_share']:.2f}% -> {100 * m['after_share']:.2f}% "
                         f"({100 * (m['after_share'] / m['before_share'] - 1) if m['before_share'] else 0.0:+.1f}%)")
            parts.append(f"cold lookups per token round {m['before_per_token']:.2f} -> {m['after_per_token']:.2f}")
            parts.append(f"host share {100 * m['before_host_share']:.2f}% -> {100 * m['after_host_share']:.2f}%")
            for k in sorted(k for k in m if k.startswith("after_distinct@")):
                n = k.split("@", 1)[1]
                parts.append(f"distinct cold per {n}-row round {m['before_distinct@' + n]:.1f} -> {m[k]:.1f} "
                             f"(max layer {m['before_distinct_max_layer@' + n]:.1f} -> {m['after_distinct_max_layer@' + n]:.1f})")
        else:
            parts.append(f"cold share {100 * m['after_share']:.2f}%, cold lookups per token round {m['after_per_token']:.2f}")
        out.append("layer-slots expected cold (prior, uniform -> per layer): " + "; ".join(parts))
    if "window_trade_share" in m:
        out.append(f"layer-slots window plan TRADES cold lookups for window time (§70, inside FLLIPER_FORMHP_LAYERSLOTS_WINDOW_COLD_TOL): it expects "
                   f"{100 * m['window_trade_share']:.4f}% cold lookups, the lookup greedy {100 * m['window_trade_greedy_share']:.4f}%")
    if "window_refused_share" in m:
        gr = m.get("window_refused_greedy_share", m["window_refused_uniform_share"])
        out.append(f"layer-slots window plan REFUSED (formhp-pffp4decode-1030, §70 reference = the lookup greedy): it expects {100 * m['window_refused_share']:.2f}% "
                   f"cold lookups ({100 * (m['window_refused_share'] - gr):+.4f} pp against the lookup greedy {100 * gr:.2f}%), "
                   f"the uniform counts {100 * m['window_refused_uniform_share']:.2f}% (host up to "
                   f"{int(m['window_refused_host_max'])}, cpu up to {int(m['window_refused_cpu_max'])} per layer) -- the costs' "
                   f"fixed/per-expert split is extrapolated past the placement that measured it; the lookup greedy "
                   f"(cold-minimal for these bytes) stands")
    if plan.slot_use:
        out.append("layer-slots by use: " + (f"the rounds need {m['slot_use_before']:.1f} experts beyond the first cold one of each layer with the rows by the heat, {m['slot_use_after']:.1f} with "
                                             f"these ({plan.slot_use}; ranked by the last rounds, the exchange with the RAM a step behind; the cold share above is the long heat's)"
                                             if "slot_use_after" in m else f"not asked, the heat decides ({plan.slot_use})"))
    ln = lend_plan_line(plan)
    if ln:
        out.append(ln)
    if "after_max_branch_us" in m:
        c = plan.costs
        L = plan.num_layers
        head = (f"layer-slots window (expected sum over layers of the slowest branch of one {int(c.rows)}-row decode window; "
                f"costs fixed per request + per touched expert: {c.describe()}; {c.source}): ")
        crit_after = (f"{int(m['after_host_critical_layers'])}/{int(m['after_peer_critical_layers'])}/"
                      f"{int(m['after_cpu_critical_layers'])}")
        if "before_max_branch_us" in m:
            head += (f"{m['before_max_branch_us']:.1f} -> {m['after_max_branch_us']:.1f} us "
                     f"({100 * (m['after_max_branch_us'] / m['before_max_branch_us'] - 1):+.1f}%); CPU critical in "
                     f"{int(m['before_cpu_critical_layers'])} -> {int(m['after_cpu_critical_layers'])} of {L} layers; "
                     f"critical host/peer/cpu {int(m['before_host_critical_layers'])}/{int(m['before_peer_critical_layers'])}/"
                     f"{int(m['before_cpu_critical_layers'])} -> {crit_after}")
        else:
            head += (f"{m['after_max_branch_us']:.1f} us; CPU critical in {int(m['after_cpu_critical_layers'])} of {L} layers; "
                     f"critical host/peer/cpu {crit_after}")
        out.append(head)
        out.append(
            f"layer-slots cpu-light (a CPU request in < {int(100 * CRITICAL_SHARE)}% of the {int(c.rows)}-row windows): "
            f"{int(m['cpu_light_layers'])} of {L} layers; a layer needs >= {int(m['cpu_light_need_min'])} GPU experts (the plan "
            f"gives at most {int(m['gpu_max_layer'])}), all {L} need {int(m['cpu_light_need_sum'])} expert-layers, the cards hold "
            f"{int(m['gpu_placed'])} -- where the CPU stays critical it is capacity at these costs, not placement")
    return out


# ---------------------------------------------------------------------------------------------------------------------
# start placement == the cascade's target (formhp-layerslots-1026, part 1)
# ---------------------------------------------------------------------------------------------------------------------
def prior_usage(heat: np.ndarray, memory_lookups: float) -> np.ndarray:
    """The prior as the cascade's decayed usage: every layer scaled to ``memory_lookups`` (the usage's whole memory, what
    the decayed LFU holds in steady state). One per-layer positive factor: the ORDER inside a layer -- the only thing the
    placement deals on and the cascade's strict tier order (5090 > 3080s > CPU) compares -- is the prior's, ties included;
    a layer without heat stays zero (no order, no pair)."""
    h = np.asarray(heat, dtype=np.float64)
    sums = h.sum(axis=1, keepdims=True)
    scale = np.divide(float(memory_lookups), sums, out=np.zeros_like(sums), where=sums > 0)
    return h * scale


def seed_cascade_prior(executor, heat: Optional[np.ndarray]) -> str:
    """Seed the cascade executor's decayed usage with the SAME prior the boot placement was dealt on, so the cascade's
    target at boot IS the placement (no inversion of the strict tier order -> zero pairs; formb21 measured 1100-5800
    deferred pairs after every boot because the usage started at zero and the first prompt alone set the target). The
    seed weighs one memory of the usage (``tuner.seed_threshold``, the same scale a prompt is folded in at), so live
    traffic replaces it at the cascade's own measured decay. Returns the FORMHP-SWAP note (named when nothing is seeded)."""
    if heat is None:
        return "usage seed: none (no heat prior) -- the cascade's target forms from live traffic"
    h = np.asarray(heat, dtype=np.float64)
    use = getattr(executor, "heat", None)
    if use is None or tuple(use.shape) != tuple(h.shape):
        return (f"usage seed: NOT seeded (prior {tuple(h.shape)} vs usage "
                f"{None if use is None else tuple(use.shape)})")
    tuner = getattr(executor, "tuner", None)
    thr = getattr(tuner, "seed_threshold", None)
    mem = thr() if callable(thr) else None
    memory = float(getattr(mem, "value", 0.0) or 0.0)
    src = str(getattr(mem, "source", "?"))
    if memory <= 0.0:
        memory = float(h.sum(axis=1).max()) if h.size else 0.0
        src = "prior layer sum (no tuner memory)"
    use[...] = prior_usage(h, memory)
    return f"usage seed: prior, {memory:.4g} lookups per layer (memory {src})"
