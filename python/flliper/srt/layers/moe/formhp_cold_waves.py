# SPDX-License-Identifier: Apache-2.0
"""Form B WP9: prefill cold-wave planner (design nf-formb-design-1025.md sections 3.3 and 6 WP9).

In prefill the cold experts (the CPU tier, host RAM) are not computed on the CPU:
per layer and chunk they are STREAMED to a card in waves, computed there on
whichever card pulled them, and the partial sums go back through the inbox
(section 3.3). This module is the plan for that stream and nothing else. It is
pure (no torch in the planning path, no GPU, no I/O), so the numbers it prints
are the numbers a boot is compared against.

One layer of one chunk:

    cold set + routing counts  ->  which cold experts are TOUCHED (count > 0; an
                                   expert no token routed to is never fetched)
                               ->  split over the three PCIe links in proportion
                                   to the link weights of ``expert_compute_placement``
                                   (``solve_link_proportional_expert_vector``: the cold
                                   mass follows the links, so every link finishes
                                   together)
                               ->  cut into waves that fit each card's scratch
                                   (``ColdLink.wave_slots`` experts per wave)
                               ->  a time per wave, capped by host DRAM

Invariants (``validate_layer_waves``; property-tested):

* every touched cold expert is fetched EXACTLY ONCE per chunk and layer, by exactly
  one link, in exactly one wave; an untouched one is never fetched;
* no wave puts more experts on a link than that link's scratch holds;
* the quotas follow the link weights (largest remainder, the apportionment the
  placement module uses), the expert -> link dealing is deterministic (heaviest
  routing count first, ties by id), so every rank that re-derives the plan from the
  same ids and counts gets the same plan (Rang-Einigkeit, SCHEDULER_RULES R11 spirit).

HOST DRAM CAP and the CPU rule:
the 5950X's two CCDs read about half of the DRAM
bandwidth each. The aggregate stream of the three links can never exceed what the
host threads that stage the rows can read, so :class:`HostDram` carries the total
(planning value 40 GB/s, design section 3.3), the number of CCDs the LLM may use
(2 with no guest seat, 1 while a seat runs -> the budget halves) and the plan
spreads every wave's bytes evenly over the usable CCDs (``Wave.ccd_bytes``). When
the cap binds, every active link of a wave is slowed by the same factor.

Predicted chunk time: ``closed_form_chunk`` is the section 3.3 arithmetic
(chunk = max(stream, compute, peers)); ``predict_chunk`` replays the actual
per-layer plan through a one-layer prefetch pipeline (layer l+1 streams while layer
l computes), which adds the fill of the first layer and so sits slightly above the
closed form. Numbers are tagged: [design] = section 3.3 planning value, [calc] =
computed here, [guess] = nothing measured (post-switch link rates, DRAM GB/s).
"""

from __future__ import annotations

import dataclasses
import math
from typing import Dict, List, Optional, Sequence, Tuple

from flliper.srt.formhp_placement import (
    GPU_TIERS,
    TIER_CPU,
    TIER_HOST,
    TIER_NAME,
    TIER_PEER1,
    TIER_PEER2,
)
from flliper.srt.formhp_plan import expert_layer_bytes as _expert_layer_bytes  # formhp-expfmt-1030
from flliper.srt.layers.moe import expert_compute_placement as ecp

__all__ = [
    "ColdWaveError",
    "ColdLink",
    "HostDram",
    "ChunkComputeModel",
    "LayerDemand",
    "Wave",
    "LayerWaves",
    "ChunkPlan",
    "ChunkPrediction",
    "cold_link_weights",
    "default_links",
    "layer_demand",
    "layer_demand_from_routing",
    "plan_layer_waves",
    "plan_chunk",
    "validate_layer_waves",
    "closed_form_chunk",
    "predict_chunk",
]

_GIB = 1024.0**3
GB = 1e9

#: [guess] H2D rate per link after the switch (x16 Gen4), GiB/s; the old rig measured 13.3 and the design
#: carries 24 for the new one (section 3.3: "x16 after the switch", unmeasured).
DEFAULT_LINK_GIBPS = (24.0, 24.0, 24.0)
#: Experts of scratch per link and wave. 34 = the "< 1 expert slot" wave of the WP16 report (90 MiB of native
#: scratch); double buffering (prefetch of the next wave) is the caller's budget.
DEFAULT_WAVE_SLOTS = 34
#: [design] section 3.3: cold stream at ~40 GB/s host RAM.
DEFAULT_DRAM_GBPS = 40.0


class ColdWaveError(ValueError):
    """The inputs cannot be planned (named seam), or a plan violates its invariants."""


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ColdLink:
    """One PCIe link that pulls cold experts: the card that owns it computes what it pulled."""

    tier: int  # TIER_HOST / TIER_PEER1 / TIER_PEER2
    gibps: float  # H2D rate of this link, GiB/s (measured by the card probe, else a [guess])
    wave_slots: int = DEFAULT_WAVE_SLOTS  # experts of scratch per wave on this card; 0 = this card takes no cold experts

    def __post_init__(self):
        from flliper.srt.formhp_placement import is_peer_tier

        if self.tier not in GPU_TIERS and not is_peer_tier(self.tier):  # formhp-v100-1106: any partner code
            raise ColdWaveError(f"link tier {self.tier} is not a GPU tier {GPU_TIERS} (+ partner codes 4, 5, ...)")
        if not (self.gibps >= 0.0) or self.gibps != self.gibps or self.gibps == float("inf"):
            raise ColdWaveError(f"link {TIER_NAME[self.tier]}: gibps {self.gibps!r} must be finite and >= 0")
        if int(self.wave_slots) != self.wave_slots or self.wave_slots < 0:
            raise ColdWaveError(f"link {TIER_NAME[self.tier]}: wave_slots {self.wave_slots!r} must be an int >= 0")

    @property
    def name(self) -> str:
        return TIER_NAME[self.tier]

    @property
    def usable(self) -> bool:
        return self.gibps > 0.0 and self.wave_slots > 0

    @property
    def bytes_per_s(self) -> float:
        return self.gibps * _GIB


@dataclasses.dataclass(frozen=True)
class HostDram:
    """What the host side can read from DRAM while it feeds the links.

    ``total_gbps`` is the aggregate DRAM read bandwidth (GB/s, 1e9) with every CCD
    contributing; each CCD gets ``total / ccds_total`` ("about half" on the 5950X).
    ``ccds_usable`` is how many CCDs the LLM may use right now: 2 when no guest
    works on this machine, 1 while one does (guests own CCD1). ``other_gbps`` is bandwidth
    other host threads take in the same window (e.g. the PLE UVA gather), subtracted
    from the cap."""

    total_gbps: float = DEFAULT_DRAM_GBPS
    ccds_total: int = 2
    ccds_usable: int = 2
    other_gbps: float = 0.0

    def __post_init__(self):
        if not (self.total_gbps > 0.0):
            raise ColdWaveError(f"total_gbps {self.total_gbps!r} must be > 0")
        if not (1 <= self.ccds_usable <= self.ccds_total):
            raise ColdWaveError(f"ccds_usable {self.ccds_usable} must be in 1..{self.ccds_total}")
        if self.other_gbps < 0.0:
            raise ColdWaveError(f"other_gbps {self.other_gbps!r} must be >= 0")

    @classmethod
    def from_seat_state(cls, guest_seat_running: bool, total_gbps: float = DEFAULT_DRAM_GBPS, **kw) -> "HostDram":
        """Both CCDs while no guest seat runs, only CCD0 (half the bandwidth) while one does."""
        return cls(total_gbps=total_gbps, ccds_total=2, ccds_usable=1 if guest_seat_running else 2, **kw)

    @property
    def per_ccd_gbps(self) -> float:
        return self.total_gbps / self.ccds_total

    @property
    def cap_gbps(self) -> float:
        """Read bandwidth available to the cold stream, GB/s."""
        return max(0.0, self.per_ccd_gbps * self.ccds_usable - self.other_gbps)

    @property
    def cap_bytes_per_s(self) -> float:
        return self.cap_gbps * GB


@dataclasses.dataclass(frozen=True)
class ChunkComputeModel:
    """The compute terms of one chunk [design section 3.3, tokens = 8192]: dense 7.4 GFLOP/token at ~84 TF
    effective on the host card (0.72 s), each peer 9.2 TFLOP per 8192 tokens at ~55 TF (Marlin on the unlocked
    3080: 0.17 s), host experts in native FP4 ~0.10 s (overlap). Peer and host-expert terms scale with
    tokens/8192; the dense term is per token by definition."""

    tokens: int = 8192
    layers: int = 48
    dense_gflop_per_token: float = 7.4
    dense_tflops: float = 84.0
    peer_tflop_at_8192: float = 9.2
    peer_tflops: float = 55.0
    host_expert_s_at_8192: float = 0.10

    @property
    def dense_s(self) -> float:
        return self.tokens * self.dense_gflop_per_token * 1e9 / (self.dense_tflops * 1e12)

    @property
    def peer_s(self) -> float:
        return self.peer_tflop_at_8192 * (self.tokens / 8192.0) / self.peer_tflops

    @property
    def host_expert_s(self) -> float:
        return self.host_expert_s_at_8192 * (self.tokens / 8192.0)

    @property
    def compute_s(self) -> float:
        """The compute-side bound of the chunk: the slowest of the concurrent compute streams."""
        return max(self.dense_s, self.peer_s, self.host_expert_s)


@dataclasses.dataclass(frozen=True)
class LayerDemand:
    """The cold experts one layer of one chunk actually needs: ``ids`` ascending, ``counts`` the routed lookups
    per id (all > 0)."""

    layer: int
    ids: Tuple[int, ...]
    counts: Tuple[int, ...]

    def __post_init__(self):
        if len(self.ids) != len(self.counts):
            raise ColdWaveError(f"layer {self.layer}: {len(self.ids)} ids vs {len(self.counts)} counts")
        if any(c <= 0 for c in self.counts):
            raise ColdWaveError(f"layer {self.layer}: a demanded expert with count <= 0")
        if list(self.ids) != sorted(set(self.ids)):
            raise ColdWaveError(f"layer {self.layer}: ids must be unique and ascending")

    @property
    def n(self) -> int:
        return len(self.ids)


def layer_demand(layer: int, cold_ids: Sequence[int], counts_per_expert: Sequence[int]) -> LayerDemand:
    """From the cold set of the layer (all experts of the CPU tier) and the routing counts indexed by
    expert id (``counts_per_expert[e]``, length = num_experts). Untouched cold experts drop out."""
    ids = sorted({int(e) for e in cold_ids})
    touched = [e for e in ids if int(counts_per_expert[e]) > 0]
    return LayerDemand(layer=int(layer), ids=tuple(touched), counts=tuple(int(counts_per_expert[e]) for e in touched))


def layer_demand_from_routing(tier_map, layer: int, topk_ids) -> LayerDemand:
    """The runtime form: ``tier_map`` is a :class:`~flliper.srt.layers.moe.formhp_tier_map.ExpertTierMap`,
    ``topk_ids`` the router's [T, k] ids of this layer. One host sync (the counts of the cold tier)."""
    import torch

    cls = tier_map.classify(layer, topk_ids)
    flat = topk_ids.reshape(-1).long()
    cold = cls.masks[TIER_CPU].reshape(-1)
    counts = torch.bincount(flat[cold], minlength=tier_map.num_experts).tolist()
    ids = [e for e, c in enumerate(counts) if c > 0]
    return LayerDemand(layer=int(layer), ids=tuple(ids), counts=tuple(int(counts[e]) for e in ids))


# ---------------------------------------------------------------------------
# Link weights: reuse of expert_compute_placement
# ---------------------------------------------------------------------------


def cold_link_weights(
    links: Sequence[ColdLink],
    resident_slots: Optional[Sequence[int]] = None,
    num_experts: int = 512,
    traffic_coefficients: Optional[Sequence[float]] = None,
) -> Tuple[float, ...]:
    """Share of the cold mass each link takes, normalised to 1, from
    ``expert_compute_placement.solve_link_proportional_expert_vector``: the resident part
    (``resident_slots`` per card, held fixed -- VRAM neutral) is not on the clock, the cold part follows
    ``link / traffic`` so every link finishes together. Links that cannot take cold experts (unusable)
    get 0 and do not enter the solve. ``resident_slots`` default: one slot per card (the cold shares do not
    depend on it, only on the links; the placement solver just needs a non-degenerate base plan)."""
    n = len(links)
    if n == 0:
        raise ColdWaveError("no links")
    active = [i for i, l in enumerate(links) if l.usable]
    if not active:
        raise ColdWaveError("no usable link (every link has gibps 0 or wave_slots 0)")
    res = list(resident_slots) if resident_slots is not None else [1] * n
    if len(res) != n:
        raise ColdWaveError(f"resident_slots has {len(res)} entries for {n} links")
    total_res = sum(res[i] for i in active)
    if total_res >= num_experts:
        raise ColdWaveError(f"resident slots {total_res} >= num_experts {num_experts}: there is no cold tier")
    f = total_res / float(num_experts)  # resident_r = f * b_r = slots_r / num_experts  (b_r = slots_r / total_res)
    coeffs = None
    if traffic_coefficients is not None:
        coeffs = [float(traffic_coefficients[i]) for i in active]
    placement = ecp.solve_link_proportional_expert_vector(
        base_plan=[res[i] for i in active],
        resident_fractions=[f] * len(active),
        link_weights=[links[i].gibps for i in active],
        traffic_coefficients=coeffs,
        link_source="formhp_cold_waves",
        link_provenance="caller",
    )
    cold_total = sum(placement.cold_shares)
    out = [0.0] * n
    for k, i in enumerate(active):
        out[i] = placement.cold_shares[k] / cold_total
    return tuple(out)


def default_links(
    link_gibps: Sequence[float] = DEFAULT_LINK_GIBPS, wave_slots: Sequence[int] | int = DEFAULT_WAVE_SLOTS
) -> Tuple[ColdLink, ...]:
    """The Form B links (host 5090, then every partner in seat order -- formhp-v100-1106: one rate per card, the v2 three by
    default) with one scratch size or one per link."""
    from flliper.srt.formhp_placement import gpu_tiers

    if len(link_gibps) < 2:
        raise ColdWaveError(f"expected one link rate per card (host + >= 1 partner), got {len(link_gibps)}")
    tiers = gpu_tiers(len(link_gibps) - 1)
    ws = [wave_slots] * len(tiers) if isinstance(wave_slots, int) else list(wave_slots)
    if len(ws) != len(tiers):
        raise ColdWaveError(f"{len(ws)} wave scratch sizes for {len(tiers)} links")
    return tuple(ColdLink(t, float(g), int(w)) for t, g, w in zip(tiers, link_gibps, ws))


# ---------------------------------------------------------------------------
# Plan structures
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Wave:
    index: int
    per_link: Tuple[Tuple[int, ...], ...]  # expert ids each link pulls in this wave (index = position in `links`)
    bytes_per_link: Tuple[int, ...]
    ccd_bytes: Tuple[int, ...]  # the wave's bytes spread over the usable CCDs (balanced to one expert)
    dram_scale: float  # <= 1: how much the DRAM cap slows every active link in this wave
    time_s: float

    @property
    def n_experts(self) -> int:
        return sum(len(p) for p in self.per_link)

    @property
    def bytes(self) -> int:
        return sum(self.bytes_per_link)


@dataclasses.dataclass(frozen=True)
class LayerWaves:
    layer: int
    waves: Tuple[Wave, ...]
    quotas: Tuple[int, ...]  # experts per link for the whole layer
    n_experts: int
    bytes: int
    stream_s: float

    def fetched(self) -> List[int]:
        return [e for w in self.waves for p in w.per_link for e in p]


@dataclasses.dataclass(frozen=True)
class ChunkPlan:
    layers: Tuple[LayerWaves, ...]
    links: Tuple[ColdLink, ...]
    dram: HostDram
    expert_bytes: int

    @property
    def stream_s(self) -> float:
        return sum(l.stream_s for l in self.layers)

    @property
    def bytes(self) -> int:
        return sum(l.bytes for l in self.layers)

    @property
    def n_waves(self) -> int:
        return sum(len(l.waves) for l in self.layers)


@dataclasses.dataclass(frozen=True)
class ChunkPrediction:
    stream_s: float
    compute_s: float
    peer_s: float
    closed_form_s: float  # max(stream, compute): section 3.3
    pipelined_s: float  # layer l+1 streams while layer l computes (one-layer prefetch)
    serial_s: float  # no overlap at all: stream then compute, every layer
    bound: str  # "stream" | "compute"
    tokens: int
    tok_per_s_closed_form: float
    tok_per_s_pipelined: float


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------


def _apportion(n: int, weights: Sequence[float]) -> Tuple[int, ...]:
    """Split ``n`` experts over the links by weight, largest remainder (ties to the lower index). Zero weights get
    zero. Deterministic and pure."""
    k = len(weights)
    total = sum(weights)
    if n == 0:
        return tuple([0] * k)
    exact = [n * (w / total) for w in weights]
    q = [int(math.floor(x)) for x in exact]
    rest = n - sum(q)
    order = sorted((i for i in range(k) if weights[i] > 0), key=lambda i: (-(exact[i] - q[i]), i))
    for i in order[:rest]:
        q[i] += 1
    return tuple(q)


def _split_even(q: int, parts: int) -> List[int]:
    base, extra = divmod(q, parts)
    return [base + (1 if w < extra else 0) for w in range(parts)]


def plan_layer_waves(
    demand: LayerDemand,
    links: Sequence[ColdLink],
    dram: HostDram,
    weights: Optional[Sequence[float]] = None,
    expert_bytes: Optional[int] = None,
) -> LayerWaves:
    """Plan the cold waves of one layer of one chunk. ``weights``: per-link cold share (default
    :func:`cold_link_weights`)."""
    expert_bytes = int(expert_bytes) if expert_bytes is not None else _expert_layer_bytes()  # formhp-expfmt-1030
    links = tuple(links)
    if weights is None:
        weights = cold_link_weights(links)
    if len(weights) != len(links):
        raise ColdWaveError(f"weights has {len(weights)} entries for {len(links)} links")
    w = [float(x) if links[i].usable else 0.0 for i, x in enumerate(weights)]
    if demand.n and sum(w) <= 0.0:
        raise ColdWaveError("no usable link takes any cold expert")
    cap_bps = dram.cap_bytes_per_s
    if demand.n and cap_bps <= 0.0:
        raise ColdWaveError(f"host DRAM cap is {dram.cap_gbps} GB/s: nothing can be streamed")

    quotas = _apportion(demand.n, w)
    # Deal the experts: heaviest routing count first, ties by id; each goes to the link with the largest
    # remaining fraction of its quota (ties to the lower link index). Deterministic, and it interleaves heavy and
    # light experts over the links instead of giving one link all the heavy ones.
    order = sorted(range(demand.n), key=lambda i: (-demand.counts[i], demand.ids[i]))
    remaining = list(quotas)
    got: List[List[int]] = [[] for _ in links]
    for i in order:
        best, best_frac = -1, -1.0
        for r, qr in enumerate(quotas):
            if remaining[r] <= 0:
                continue
            frac = remaining[r] / qr
            if frac > best_frac:
                best, best_frac = r, frac
        got[best].append(demand.ids[i])
        remaining[best] -= 1

    n_waves = 0
    for r, qr in enumerate(quotas):
        if qr:
            n_waves = max(n_waves, -(-qr // links[r].wave_slots))
    waves: List[Wave] = []
    split = [_split_even(quotas[r], n_waves) if n_waves else [] for r in range(len(links))]
    cursor = [0] * len(links)
    usable_ccds = dram.ccds_usable
    for wi in range(n_waves):
        per_link: List[Tuple[int, ...]] = []
        for r in range(len(links)):
            take = split[r][wi]
            per_link.append(tuple(sorted(got[r][cursor[r] : cursor[r] + take])))
            cursor[r] += take
        bytes_per_link = tuple(len(p) * expert_bytes for p in per_link)
        active_bps = sum(links[r].bytes_per_s for r in range(len(links)) if per_link[r])
        scale = min(1.0, cap_bps / active_bps) if active_bps > 0 else 1.0
        time_s = max(
            (bytes_per_link[r] / (links[r].bytes_per_s * scale) for r in range(len(links)) if per_link[r]),
            default=0.0,
        )
        n_exp = sum(len(p) for p in per_link)
        base, extra = divmod(n_exp, usable_ccds)
        ccd_bytes = tuple((base + (1 if c < extra else 0)) * expert_bytes for c in range(usable_ccds))
        waves.append(Wave(wi, tuple(per_link), bytes_per_link, ccd_bytes, scale, time_s))
    plan = LayerWaves(
        layer=demand.layer,
        waves=tuple(waves),
        quotas=quotas,
        n_experts=demand.n,
        bytes=demand.n * expert_bytes,
        stream_s=sum(wv.time_s for wv in waves),
    )
    validate_layer_waves(plan, demand, links)
    return plan


def validate_layer_waves(plan: LayerWaves, demand: LayerDemand, links: Sequence[ColdLink]) -> None:
    """The invariants. Raises :class:`ColdWaveError` naming the first violation."""
    fetched = plan.fetched()
    if len(fetched) != len(set(fetched)):
        dup = sorted({e for e in fetched if fetched.count(e) > 1})
        raise ColdWaveError(f"layer {plan.layer}: expert(s) {dup} fetched more than once in the chunk")
    if sorted(fetched) != list(demand.ids):
        missing = sorted(set(demand.ids) - set(fetched))
        extra = sorted(set(fetched) - set(demand.ids))
        raise ColdWaveError(f"layer {plan.layer}: fetched set != demanded set (missing {missing}, extra {extra})")
    for wv in plan.waves:
        for r, ids in enumerate(wv.per_link):
            if len(ids) > links[r].wave_slots:
                raise ColdWaveError(
                    f"layer {plan.layer} wave {wv.index}: link {links[r].name} holds {len(ids)} experts, "
                    f"scratch is {links[r].wave_slots}"
                )
            if ids and not links[r].usable:
                raise ColdWaveError(f"layer {plan.layer} wave {wv.index}: unusable link {links[r].name} was given experts")


def plan_chunk(
    demands: Sequence[LayerDemand],
    links: Sequence[ColdLink],
    dram: HostDram,
    weights: Optional[Sequence[float]] = None,
    expert_bytes: Optional[int] = None,
) -> ChunkPlan:
    expert_bytes = int(expert_bytes) if expert_bytes is not None else _expert_layer_bytes()  # formhp-expfmt-1030
    links = tuple(links)
    if weights is None:
        weights = cold_link_weights(links)
    layers = tuple(plan_layer_waves(d, links, dram, weights, expert_bytes) for d in demands)
    return ChunkPlan(layers=layers, links=links, dram=dram, expert_bytes=expert_bytes)


# ---------------------------------------------------------------------------
# Predicted chunk time
# ---------------------------------------------------------------------------


def closed_form_chunk(
    *,
    layers: int,
    cold_experts_per_layer: float,
    links: Sequence[ColdLink],
    dram: HostDram,
    compute: ChunkComputeModel,
    expert_bytes: Optional[int] = None,
) -> Dict[str, float]:
    """Section 3.3 in closed form, independent of the wave plan: the cold stream of the whole chunk runs at
    min(sum of link rates, host DRAM cap); the chunk is max(stream, compute) (the peers' 0.17 s is inside
    ``compute.compute_s``). Design check: chunk 8192, 152 cold experts per layer -> 0.50 s stream, 0.72 s compute."""
    expert_bytes = int(expert_bytes) if expert_bytes is not None else _expert_layer_bytes()  # formhp-expfmt-1030
    cold_bytes = layers * cold_experts_per_layer * expert_bytes
    link_bps = sum(l.bytes_per_s for l in links if l.usable)
    rate = min(link_bps, dram.cap_bytes_per_s)
    stream_s = cold_bytes / rate
    comp = compute.compute_s
    chunk = max(stream_s, comp)
    return {
        "cold_bytes": cold_bytes,
        "stream_rate_gbps": rate / GB,
        "stream_s": stream_s,
        "dense_s": compute.dense_s,
        "peer_s": compute.peer_s,
        "compute_s": comp,
        "chunk_s": chunk,
        "tok_per_s": compute.tokens / chunk,
        "bound": "stream" if stream_s > comp else "compute",
    }


def predict_chunk(plan: ChunkPlan, compute: ChunkComputeModel) -> ChunkPrediction:
    """Replay the plan through the compute model. Per-layer compute is ``compute_s / layers``;
    ``pipelined``: layer 0's stream is exposed, then each layer costs max(its compute, the next layer's stream)."""
    s = [l.stream_s for l in plan.layers]
    n = len(s)
    if n == 0:
        raise ColdWaveError("empty chunk plan")
    c = compute.compute_s / n
    pipelined = s[0] + sum(max(c, s[i + 1] if i + 1 < n else 0.0) for i in range(n))
    serial = sum(s) + compute.compute_s
    stream = sum(s)
    closed = max(stream, compute.compute_s)
    return ChunkPrediction(
        stream_s=stream,
        compute_s=compute.compute_s,
        peer_s=compute.peer_s,
        closed_form_s=closed,
        pipelined_s=pipelined,
        serial_s=serial,
        bound="stream" if stream > compute.compute_s else "compute",
        tokens=compute.tokens,
        tok_per_s_closed_form=compute.tokens / closed,
        tok_per_s_pipelined=compute.tokens / pipelined,
    )
