# SPDX-License-Identifier: Apache-2.0
"""Form B hot/cold placement (design nf-formb-design-1025.md sections 4.1-4.2).

This module answers one question: given a heat table h[layer][expert] and the
residency capacities of the four tiers, WHICH experts live where. It is pure
numpy/pure-Python -- no device, no network -- so it runs at the desk, in a
test, and inside a boot.

The dealing rule (section 4.1) is deliberate about ORDER, not just counts,
and it is PER LAYER: expert e in layer 3 is a different expert than expert e
in layer 10 (unrelated weights, unrelated routing), so each layer is ranked
by its OWN heat row h[layer] and dealt on that ranking. Capacity is per-layer
UNIFORM IN COUNT (the same number of host/peer1/peer2 slots on every layer --
section 2.3/4.1, a slot is one expert on every layer), but WHICH experts fill
those slots differs per layer exactly as much as the heat rows disagree.
Within one layer: hottest first goes to the HOST card (its hot experts add no
round trip), the next block goes to the peers in heat order (a peer round trip
already exceeds the host's expert time, so peers hold mid-heat, not the
hottest; formhp-int19-1026: the block is split across the peers by BALANCED
heat, not in sequence -- ``balance_peer_block``), and the remainder is the COLD
tier in host RAM. Per-layer variable
COUNTS (hotter layers get more slots) remain the named later refinement of
this same table.

The tier encoding -- codes, dtypes and the two sentinels -- is exactly the
one the swap executor (layers/moe/formhp_swaps.py, branch wip/formhp-e-1025,
class TierTables) fixed for section 4.1, so the two modules merge into one
import without a translation layer:

    TIER_HOST=0  TIER_PEER1=1  TIER_PEER2=2  TIER_CPU=3
    tier_of  uint8 [layers][experts]
    slot_of  int16  row inside the GPU tier's arena, NO_SLOT (-1) for CPU experts
    cpu_row  int32  row inside the CPU layout,    NO_ROW  (-1) for GPU experts

Heat sources (section 4.2), in order:
  (a) this module: ``sglang.expert_stats/1`` dumps (``expert_activations``
      per layer) and expert-oracle dump files;
  (b) Basalt's ``profile`` section -- tools/formhp_basalt_profile.py (WP2b,
      separate, not required here);
  (c) fallback: uniform heat, which degrades the dealing to id order and
      leaves everything to the adaptive tier (WP12).

Output: ``expert_placement.json`` v1 (section 4.2): tier_of per layer,
validated as a bijection and against the capacities before it is written.
"""

from __future__ import annotations

import json
import math
import os
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "TIER_HOST",
    "TIER_PEER1",
    "TIER_PEER2",
    "TIER_CPU",
    "GPU_TIERS",
    "TIER_PEER_EXTRA_BASE",
    "peer_tier",
    "peer_seat",
    "is_peer_tier",
    "peer_tiers",
    "gpu_tiers",
    "gpu_tiers_of",
    "tier_name",
    "tier_of_name",
    "TIER_NAME",
    "tier_label",
    "NO_SLOT",
    "NO_ROW",
    "PLACEMENT_SCHEMA",
    "ExpertStatsHeatError",
    "PlacementError",
    "heat_from_expert_stats",
    "heat_from_oracle_dump",
    "heat_from_ranking_json",
    "deal_placement",
    "balance_peer_block",
    "tier_heat_shares",
    "PlacementTables",
    "write_placement_json",
    "read_placement_json",
]

# Section 4.1 tier codes: THE definition (einecode S2 C8) -- expert_heat_migration, formhp_cold_source, formhp_pfcpp, formhp_v100_room and the V100 peer
# import them from here.
TIER_HOST = 0   # the 5090 card that also runs attention (rank 0)
TIER_PEER1 = 1  # first 3080 (rank 1)
TIER_PEER2 = 2  # second 3080 (rank 2)
TIER_CPU = 3    # cold tier in host RAM (CPU layout)
#: the v2 GPU tiers (host + two 3080s). A world with more partner cards adds ``peer_tier(seat)`` for seat >= 2 (``gpu_tiers``).
GPU_TIERS: Tuple[int, ...] = (TIER_HOST, TIER_PEER1, TIER_PEER2)

# formhp-v100-1106 (S5, the rule 02.11.): the tier code of the k-th partner card
# (seat k - 1, ascending rank = the exchange's summing order) for ANY number of partners. Seats 0 / 1 keep the codes 1 / 2 and
# TIER_CPU keeps 3 (the C++/CUDA kernels and every placement file carry them); seat s >= 2 gets 2 + s, i.e. 4, 5, ... -- the
# code space skips the CPU tier's 3, so a third partner can never read as the CPU tier. tier_of is uint8: 253 partners fit.
TIER_PEER_EXTRA_BASE = 4  # the code of seat 2 (the first partner beyond the v2 pair)
MAX_PEERS = 255 - 2


def peer_tier(seat: int) -> int:
    """The tier code of partner seat ``seat`` (0-based): 1, 2, then 4, 5, ... (never TIER_CPU)."""
    s = int(seat)
    if not 0 <= s < MAX_PEERS:
        raise ValueError(f"partner seat {s} is outside 0..{MAX_PEERS - 1}")
    return TIER_PEER1 + s if s < 2 else TIER_PEER_EXTRA_BASE + (s - 2)


def lent_tier(n_peers: int) -> int:
    """formhp-pincopy-1107 (S-E3, LENT): the tier code of a LENT expert (a member of the lend band whose slot belongs to a prefill pass; its bytes come from the pinned
    copy). It is the FIRST code after the last partner's -- 4 with the two-3080 v2 pair (``TIER_CPU`` + 1), 6 in the five-card form (the V100s own 4 and 5) -- so it can
    never read as a partner and the classify kernels' per-tier rows (``n_tiers_of`` = highest code + 1) grow by exactly one row."""
    n = int(n_peers)
    return TIER_CPU + 1 if n <= 2 else peer_tier(n - 1) + 1


def peer_seat(tier: int) -> Optional[int]:
    """The partner seat of tier code ``tier``; None for the host, the CPU tier and anything that is not a partner code."""
    t = int(tier)
    if t in (TIER_PEER1, TIER_PEER2):
        return t - TIER_PEER1
    if TIER_PEER_EXTRA_BASE <= t < TIER_PEER_EXTRA_BASE + MAX_PEERS - 2:
        return 2 + (t - TIER_PEER_EXTRA_BASE)
    return None


def is_peer_tier(tier: int) -> bool:
    return peer_seat(tier) is not None


def peer_tiers(n_peers: int) -> Tuple[int, ...]:
    """The tier codes of ``n_peers`` partner cards in seat order."""
    return tuple(peer_tier(s) for s in range(int(n_peers)))


def gpu_tiers(n_peers: int = 2) -> Tuple[int, ...]:
    """Host + the partners' tier codes in seat order (``GPU_TIERS`` for the v2 pair)."""
    return (TIER_HOST, *peer_tiers(n_peers))


def gpu_tiers_of(keys: Iterable[int]) -> Tuple[int, ...]:
    """The GPU tiers among ``keys`` (a capacity table, a layer-count table), host first, then the partners in SEAT order --
    for the v2 keys exactly ``GPU_TIERS``' order."""
    ks = {int(k) for k in keys}
    peers = sorted((t for t in ks if is_peer_tier(t)), key=lambda t: peer_seat(t))
    return ((TIER_HOST,) if TIER_HOST in ks else ()) + tuple(peers)


def tier_name(tier: int) -> str:
    """'host' / 'peer<seat + 1>' / 'cpu' (the v2 names peer1 / peer2 unchanged)."""
    t = int(tier)
    if t == TIER_HOST:
        return "host"
    if t == TIER_CPU:
        return "cpu"
    s = peer_seat(t)
    if s is None:
        raise KeyError(t)
    return f"peer{s + 1}"


def tier_of_name(name: str) -> int:
    """The inverse of ``tier_name``; KeyError for anything else."""
    if name == "host":
        return TIER_HOST
    if name == "cpu":
        return TIER_CPU
    if isinstance(name, str) and name.startswith("peer") and name[4:].isdigit() and int(name[4:]) >= 1:
        return peer_tier(int(name[4:]) - 1)
    raise KeyError(name)


class _TierNames(dict):
    """``TIER_NAME`` keeps its four v2 entries (iteration, ``len``, ``items`` unchanged); a further partner's code is named
    on lookup (``TIER_NAME[4] == 'peer3'``) without being inserted. ``.get`` keeps dict semantics and misses it: a line that
    may meet a code without a name takes :func:`tier_label`."""

    def __missing__(self, key: int) -> str:
        try:
            return tier_name(int(key))
        except (KeyError, ValueError, TypeError):
            raise KeyError(key) from None


TIER_NAME = _TierNames({TIER_HOST: "host", TIER_PEER1: "peer1", TIER_PEER2: "peer2", TIER_CPU: "cpu"})


def tier_label(tier, other=None) -> str:
    """The name of any tier code for a log line or a message, a further partner's included (nemochonk-1222: ``TIER_NAME.get(4, 4)`` wrote "4" where ``TIER_NAME[4]`` is
    "peer3"); a code without a name: ``other``, or the code as it is. Never raises."""
    try:
        return TIER_NAME[int(tier)]
    except (KeyError, TypeError, ValueError):
        return str(tier) if other is None else str(other)


NO_SLOT = -1  # slot_of value of a CPU-resident expert
NO_ROW = -1   # cpu_row value of a GPU-resident expert

PLACEMENT_SCHEMA = "flliper.expert_placement/1"
_STATS_SCHEMA = "sglang.expert_stats/1"


class ExpertStatsHeatError(ValueError):
    """A heat source (expert_stats dump / oracle dump) is not what section 4.2
    says it is."""


class PlacementError(ValueError):
    """The dealing result violates a section 4.1 invariant (bijection,
    capacity, or the heat order the dealing is defined by)."""


# --------------------------------------------------------------------------
# (a) Heat priors from the existing recorders
# --------------------------------------------------------------------------
def heat_from_expert_stats(payloads: Iterable[Mapping] | Mapping | str) -> np.ndarray:
    """Per-layer routed-lookup counts [layers][experts] from one or more
    ``sglang.expert_stats/1`` dumps (path, dict, or list of either).

    Reads ``layers[i]["expert_activations"]`` (the activation grain: how many
    tokens routed to each expert). Dumps are SUMMED -- heat over a boot window
    is what the dealing ranks on, and two half-boots are more window than one.
    Raises ``ExpertStatsHeatError`` on a foreign schema rather than guessing.
    """
    if isinstance(payloads, (str, Mapping)):
        payloads = [payloads]
    acc: Optional[np.ndarray] = None
    seen = 0
    for payload in payloads:
        if isinstance(payload, str):
            try:
                with open(payload) as handle:
                    payload = json.load(handle)
            except (OSError, json.JSONDecodeError) as exc:
                raise ExpertStatsHeatError(f"{payload}: {exc}") from exc
        schema = payload.get("schema")
        if schema != _STATS_SCHEMA:
            raise ExpertStatsHeatError(
                f"expected schema {_STATS_SCHEMA!r}, got {schema!r} "
                f"(file: {payload.get('source', 'inline dict')})"
            )
        for entry in payload.get("layers", ()):
            layer = int(entry["layer_id"])
            counts = entry.get("expert_activations")
            if counts is None:
                raise ExpertStatsHeatError(
                    f"layer {layer} carries no expert_activations histogram"
                )
            row = np.asarray(counts, dtype=np.int64)
            if acc is None:
                acc = np.zeros((layer + 1, row.size), np.int64)
            if layer >= acc.shape[0]:
                grow = np.zeros((layer + 1 - acc.shape[0], acc.shape[1]), np.int64)
                acc = np.concatenate([acc, grow], axis=0)
            if row.size != acc.shape[1]:
                raise ExpertStatsHeatError(
                    f"layer {layer} has {row.size} experts, a previous layer had {acc.shape[1]}"
                )
            acc[layer] += row
            seen += 1
    if acc is None or seen == 0:
        raise ExpertStatsHeatError("no expert_stats layer entries found")
    return acc


def heat_from_oracle_dump(paths: Sequence[str]) -> np.ndarray:
    """Per-layer routed-lookup counts from expert-oracle dump files
    (layers/moe/expert_oracle_dump.py: torch-saved records with ``layer`` and
    int16 ``ids`` [T, k]). Requires torch; the file format is the recorder's,
    not ours. Raises on a record set with no ids rather than returning zeros.
    """
    try:
        import torch  # noqa: PLC0415  (heavy import on purpose: only oracle dumps need it)
    except ImportError as exc:  # pragma: no cover - torch is a serving dependency
        raise ExpertStatsHeatError(f"oracle dumps need torch: {exc}") from exc
    acc: Optional[np.ndarray] = None
    seen = 0
    for path in paths:
        for record in torch.load(path, map_location="cpu", weights_only=False):
            layer = int(record["layer"])
            ids = np.asarray(record["ids"].tolist() if hasattr(record["ids"], "tolist")
                             else record["ids"], dtype=np.int64).reshape(-1)
            if ids.size == 0:
                continue
            if acc is None:
                acc = np.zeros((layer + 1, int(ids.max()) + 1), np.int64)
            if layer >= acc.shape[0] or int(ids.max()) >= acc.shape[1]:
                grown = np.zeros(
                    (max(layer + 1, acc.shape[0]), max(int(ids.max()) + 1, acc.shape[1])),
                    np.int64,
                )
                grown[: acc.shape[0], : acc.shape[1]] = acc
                acc = grown
            np.add.at(acc[layer], ids, 1)
            seen += 1
    if acc is None or seen == 0:
        raise ExpertStatsHeatError("oracle dump produced no routed ids")
    return acc


#: heat-guard-1224: routed decode lookups a cell (layer, expert) from which a list ranks the experts: 50 a cell = some 2 560 decode rows at 36 x 512 experts and top-10. A thinner one is named by
#: the boot that plans with it, and is no good one to keep aside. (When a boot's own counts take an older file's place: ``formhp_swap_cascade.HeatRecorder._kept_back``)
HEAT_ENOUGH_PER_CELL = 50.0
#: the last file with enough counts, kept beside the prior whenever a later boot replaces it
HEAT_GOOD_SUFFIX = ".good.json"


def heat_lookups(path: str) -> Optional[float]:
    """The lookups a heat file's own meta names (the decode part where it has one); None = no file or no such meta (Basalt's ranking has none)."""
    try:
        with open(f"{path}.meta.json") as fh:
            m = json.load(fh)
        n = m.get("decode_lookups", m.get("lookups"))
        return None if n is None or not os.path.exists(path) else float(n)
    except Exception:  # noqa: BLE001 -- unreadable: nothing is known about it
        return None


def usable_heat_prior(path: str) -> Tuple[str, str]:
    """The prior a boot plans with: ``path``, or the last good file beside it when ``path`` says itself that it counted less (heat-guard-1224). -> (path, what to say; "" = nothing)

    On the 422B a list of 0 counts lay over one of 4.5 million after a boot that ended 90 s after its start: the next one dealt every layer alike (host 17 .. 17) and nobody was told."""
    n = heat_lookups(path) if path else None
    if n is None:
        return path, ""
    good = path + HEAT_GOOD_SUFFIX
    g = heat_lookups(good)
    try:
        with open(f"{path}.meta.json") as fh:
            m = json.load(fh)
        enough = HEAT_ENOUGH_PER_CELL * int(m.get("layers", 0)) * int(m.get("experts", 0))
    except Exception:  # noqa: BLE001 -- no shape: only an empty list is thin
        m, enough = {}, 1.0
    if n >= max(1.0, enough):
        return path, ""
    if g is not None and g > n:
        try:
            with open(f"{good}.meta.json") as fh:
                gm = json.load(fh)
            if (gm.get("layers"), gm.get("experts")) != (m.get("layers"), m.get("experts")):
                g = None                # another model's, in the same directory
        except Exception:  # noqa: BLE001 -- torn meanwhile
            g = None
    if g is not None and g > n:
        return good, f"the heat prior {path} holds {n:.0f} decode lookups ({enough:.0f} rank the experts): the last good one is taken, {good} with {g:.0f}"
    return path, (f"the heat prior {path} is EMPTY and no good one lies beside it: every layer gets the same share, the experts by their id" if n <= 0
                  else f"the heat prior {path} holds only {n:.0f} decode lookups ({enough:.0f} rank the experts) and no better one lies beside it")


def heat_from_ranking_json(path: str) -> np.ndarray:
    """Basalt-derived per-layer heat prior (WP2b output, e.g.
    tools/formhp_basalt_profile.py's ``formhp-d-1025-heat-basalt-nvfp4.json``).

    Schema: ``{"0": [512 floats], ..., "47": [...]}`` -- decimal layer index
    keys, finite floats >= 0, higher = hotter. CAVEAT carried over from the
    producer: Basalt stores a RANKING, not counts. The routed prefix carries
    the ordering; the fill tail is 0.0. Consume it for ORDERING only (the
    dealing rule needs exactly that); never treat a value as a frequency.
    Ties (the whole zero tail) break by expert id ascending, which
    ``deal_placement``'s stable sort already does."""
    with open(path) as handle:
        payload = json.load(handle)
    rows = {}
    for key, values in payload.items():
        try:
            layer = int(key)
        except ValueError as exc:
            raise ExpertStatsHeatError(f"{path}: layer key {key!r} is not a decimal index") from exc
        row = np.asarray(values, dtype=np.float64)
        if not np.isfinite(row).all():
            raise ExpertStatsHeatError(f"{path}: layer {key} has a non-finite heat")
        if (row < 0).any():
            raise ExpertStatsHeatError(f"{path}: layer {key} has a negative heat")
        rows[layer] = row
    if not rows:
        raise ExpertStatsHeatError(f"{path}: no layer entries")
    num_layers = max(rows) + 1
    widths = {row.size for row in rows.values()}
    if len(widths) != 1:
        raise ExpertStatsHeatError(f"{path}: ragged expert counts {sorted(widths)}")
    if sorted(rows) != list(range(num_layers)):
        raise ExpertStatsHeatError(f"{path}: layer keys not 0..{num_layers - 1}")
    out = np.zeros((num_layers, widths.pop()), np.float64)
    for layer, row in rows.items():
        out[layer] = row
    return out


def heat_prior_for(path: str, layers: int, experts: int) -> Tuple[Optional[np.ndarray], str]:
    """The heat prior of a model of ``layers`` x ``experts`` -> (heat, ""), or (None, why there is none): a list of another shape is another model's (two of them with one folder), and one that cannot be read
    ranks nobody. The start then deals the experts out as it does without a list."""
    try:
        heat = heat_from_ranking_json(path)
    except Exception as exc:  # noqa: BLE001 -- torn, not there, another schema: said by whoever plans
        return None, f"the heat prior {path} cannot be read ({type(exc).__name__}: {str(exc)[:200]})"
    if heat.shape != (int(layers), int(experts)):
        return None, f"the heat prior {path} is another model's: it counts {heat.shape[0]} layers of {heat.shape[1]} experts, this one has {int(layers)} of {int(experts)}"
    return heat, ""


# --------------------------------------------------------------------------
# (c) The dealing rule -> the placement tables
# --------------------------------------------------------------------------
class PlacementTables:
    """The section 4.1 data structure: tier_of uint8 [L][E], slot_of int16
    (NO_SLOT on CPU tier), cpu_row int32 (NO_ROW on GPU tiers). Row arrays,
    not tensors, so the module imports without torch."""

    def __init__(
        self,
        tier_of: np.ndarray,
        slot_of: np.ndarray,
        cpu_row: np.ndarray,
        capacity: Mapping[int, int],
        heat_source: str,
        layer_capacity: Optional[Mapping[int, Sequence[int]]] = None,
    ):
        self.tier_of = tier_of
        self.slot_of = slot_of
        self.cpu_row = cpu_row
        self.capacity = dict(capacity)
        self.heat_source = heat_source
        #: formhp-layerslots-1026: per-layer counts per tier (``formhp_layer_slots``); None = ``capacity`` on every layer
        self.layer_capacity: Optional[Dict[int, np.ndarray]] = (
            None if layer_capacity is None
            else {int(t): np.asarray(c, dtype=np.int64).copy() for t, c in layer_capacity.items()}
        )

    def cap(self, tier: int, layer: int) -> int:
        """The count of ``tier`` on ``layer``: the per-layer table when there is one, else the uniform capacity."""
        if self.layer_capacity is not None and int(tier) in self.layer_capacity:
            return int(self.layer_capacity[int(tier)][int(layer)])
        return int(self.capacity[int(tier)])

    @property
    def uniform(self) -> bool:
        if self.layer_capacity is None:
            return True
        return all(int(c.min()) == int(c.max()) for c in self.layer_capacity.values())

    def tier_totals(self) -> Dict[int, int]:
        """Expert-layers per tier summed over ALL layers (what a card's bytes hold: totals x expert_layer_bytes)."""
        return {t: int((self.tier_of == t).sum()) for t in self._count_tiers()}

    def layer_counts(self, tier: int) -> np.ndarray:
        return (self.tier_of == int(tier)).sum(axis=1).astype(np.int64)

    @property
    def num_layers(self) -> int:
        return int(self.tier_of.shape[0])

    @property
    def num_experts(self) -> int:
        return int(self.tier_of.shape[1])

    def tier_counts(self) -> Dict[int, int]:
        """Per-tier counts, measured on layer 0. Uniform placements: every
        layer's counts (``validate`` checks every layer against the same
        capacity). Per-layer placements (formhp-layerslots-1026): layer 0 only
        -- use ``tier_totals`` / ``layer_counts``; WHICH experts fill those
        counts is per-layer (use ``experts_of``)."""
        return {t: int((self.tier_of[0] == t).sum()) for t in self._count_tiers()}

    def _count_tiers(self) -> Tuple[int, ...]:
        """The v2 tiers (always, in their order) + any further partner tier the capacity names (formhp-v100-1106)."""
        extra = tuple(t for t in gpu_tiers_of(self.capacity) if t not in GPU_TIERS)
        return (TIER_HOST, TIER_PEER1, TIER_PEER2, TIER_CPU) + extra

    def experts_of(self, tier: int, layer: int = 0) -> List[int]:
        """Expert ids placed in ``tier`` ON LAYER ``layer`` (id ascending).
        Membership is a per-layer property: the same tier on a different layer
        generally holds a different set."""
        return [int(e) for e in np.flatnonzero(self.tier_of[layer] == tier)]

    def validate(self) -> None:
        """Bijection + capacities + sentinels, per layer. A placement that
        passes this is usable; one that fails raises ``PlacementError`` with
        the count that broke it."""
        if self.tier_of.dtype != np.uint8 or self.slot_of.dtype != np.int16 or self.cpu_row.dtype != np.int32:
            raise PlacementError(
                f"dtypes must be uint8/int16/int32, got {self.tier_of.dtype}/"
                f"{self.slot_of.dtype}/{self.cpu_row.dtype}"
            )
        _slot_tiers = GPU_TIERS + tuple(t for t in gpu_tiers_of(self.capacity) if t not in GPU_TIERS)
        for layer in range(self.num_layers):
            row = self.tier_of[layer]
            if not np.isin(row, list(self.capacity)).all():
                raise PlacementError(f"layer {layer}: tier code outside the capacity keys")
            for tier in self.capacity:
                cap = self.cap(tier, layer)
                got = int((row == tier).sum())
                if tier == TIER_CPU:
                    # The cpu tier is what the GPU capacities leave over; a
                    # larger cpu CAPACITY (bigger RAM) is allowed, more experts
                    # than the capacity are not.
                    if got > cap:
                        raise PlacementError(
                            f"layer {layer}: cpu tier holds {got}, its capacity is {cap}"
                        )
                elif got != cap:
                    raise PlacementError(
                        f"layer {layer}: tier {TIER_NAME[tier]} holds {got}, capacity is {cap}"
                    )
            cpu_mask = row == TIER_CPU
            if sorted(self.cpu_row[layer][cpu_mask].tolist()) != list(
                range(int(cpu_mask.sum()))
            ):
                raise PlacementError(f"layer {layer}: cpu_row is not 0..n-1 over the cpu tier")
            # formhp-v100-1106: a set comparison on an EMPTY selection is never equal to {sentinel} -- an empty tier is valid
            if (~cpu_mask).any() and set(self.cpu_row[layer][~cpu_mask].tolist()) != {NO_ROW}:
                raise PlacementError(f"layer {layer}: GPU-tier experts must carry NO_ROW")
            gpu_mask = ~cpu_mask
            for tier in _slot_tiers:
                m = row == tier
                if sorted(self.slot_of[layer][m].tolist()) != list(range(int(m.sum()))):
                    raise PlacementError(
                        f"layer {layer}: slot_of is not 0..n-1 over tier {TIER_NAME[tier]}"
                    )
            if cpu_mask.any() and set(self.slot_of[layer][cpu_mask].tolist()) != {NO_SLOT}:  # empty CPU tier: valid
                raise PlacementError(f"layer {layer}: CPU-tier experts must carry NO_SLOT")
        # COUNT per layer is enforced above against ``cap(tier, layer)`` (uniform
        # or the per-layer table of formhp-layerslots-1026). Membership is per-layer
        # on purpose (section 4.1 ranks each layer by its own heat), so the
        # sets may differ; there is deliberately NO cross-layer set-equality
        # check here.

    def summary(self) -> str:
        if self.uniform:
            counts = self.tier_counts()
            return (
                f"placement[{self.num_layers}x{self.num_experts}] "
                + " ".join(f"{TIER_NAME[t]}={counts[t]}/{self.cap(t, 0)}" for t in self.capacity)
                + f" source={self.heat_source}"
            )
        tot = self.tier_totals()
        return (
            f"placement[{self.num_layers}x{self.num_experts}] PER LAYER "
            + " ".join(f"{TIER_NAME[t]}={tot[t]} [{int(self.layer_counts(t).min())}..{int(self.layer_counts(t).max())}]"
                       for t in self.capacity)
            + f" source={self.heat_source}"
        )


def balance_peer_block(
    block: Sequence[int],
    row_heat: np.ndarray,
    peer_caps: Sequence[Tuple[int, int]],
    peer_cost: Optional[Mapping[int, float]] = None,
) -> Dict[int, List[int]]:
    """Split one layer's PEER block across the peer tiers by balanced heat.

    ``block`` is the layer's mid-heat block (the experts after the host's
    hottest prefix, ``sum(peer capacities)`` of them) in descending heat, ties
    by id ascending. ``peer_caps`` lists ``(tier, capacity)`` for every peer
    tier, in any number -- one, two, five; nothing here assumes two cards.

    Measured 26.10. (live Form B boot): the old sequential deal gave peer1 the
    hotter half of the block and peer2 the colder half -- peer1 carried 19.2 %
    of the expert traffic, peer2 6.9 %. The host waits for the SLOWER peer on
    every layer, so the layer time follows the heavier peer.

    Rule: walk the block hottest first; each expert goes to the peer with free
    capacity whose accumulated heat on this layer is lowest (greedy
    longest-processing-time under capacity). Ties break by the lower fill
    fraction, then by the tier's position in ``peer_caps`` -- so uniform heat
    (the no-prior fallback, all zero) deals round-robin, and the whole result
    stays a pure function of (heat, capacity). Capacities are exact: every
    peer ends with exactly its capacity. ``peer_cost`` (formhp-layerslots-1026):
    compute time per lookup per peer tier (default 1.0 each -- identical cards),
    so the balance is by compute time, not by raw heat. Members come back in descending heat
    (slot 0 = that peer's hottest), the deal-order convention of the arenas.
    """
    caps = [(int(t), int(c)) for t, c in peer_caps]
    if sum(c for _, c in caps) != len(block):
        raise PlacementError(
            f"peer block holds {len(block)} experts, the peer capacities sum to {sum(c for _, c in caps)}"
        )
    out: Dict[int, List[int]] = {t: [] for t, _ in caps}
    load = [0.0] * len(caps)
    for e in block:
        best = -1
        best_key = None
        for i, (tier, cap) in enumerate(caps):
            filled = len(out[tier])
            if filled >= cap:
                continue
            key = (load[i], filled / cap, i)
            if best_key is None or key < best_key:
                best, best_key = i, key
        tier = caps[best][0]
        out[tier].append(int(e))
        load[best] += float(row_heat[int(e)]) * (1.0 if peer_cost is None else float(peer_cost.get(tier, 1.0)))
    return out


def tier_heat_shares(tables: "PlacementTables", heat_by_layer: Optional[np.ndarray]) -> Dict[int, float]:
    """Share of the total heat (summed over all layers) that each tier holds,
    0..1 -- the traffic split the placement promises. Empty without heat."""
    if heat_by_layer is None:
        return {}
    heat = np.asarray(heat_by_layer, dtype=np.float64)
    rows = min(heat.shape[0], tables.num_layers)
    heat = heat[:rows]
    total = float(heat.sum())
    if total <= 0.0:
        return {}
    tiers = tables.tier_of[:rows]
    return {int(t): float(heat[tiers == t].sum()) / total for t in tables.capacity}


def _uneven_cost(peer_cost: Optional[Mapping[int, float]]) -> Optional[Mapping[int, float]]:
    """formhp-v100-1106: the uniform deal balances by raw heat (identical cards); unequal partner cards (``PeerCard`` speeds,
    ``formhp_topology.peer_cost_scale``) balance by heat x cost there too. Equal costs keep the raw-heat deal bit for bit."""
    if not peer_cost or len({float(v) for v in peer_cost.values()}) <= 1:
        return None
    return peer_cost


def deal_placement(
    heat_by_layer: np.ndarray | None,
    capacity: Mapping[int, int],
    num_experts: int,
    num_layers: int,
    heat_source: str = "unknown",
    layer_capacity: Optional[Mapping[int, Sequence[int]]] = None,
    peer_cost: Optional[Mapping[int, float]] = None,
    cold_tiers: Sequence[int] = (),
) -> PlacementTables:
    """Section 4.1: PER LAYER, rank that layer's experts by that layer's own
    heat, deal the hottest prefix to the host, the next block (the sum of the
    peer capacities) to the peers -- split across however many peer tiers the
    capacity names by balanced heat (``balance_peer_block``; formhp-int19-1026,
    the sequential host -> peer1 -> peer2 deal loaded peer1 with 19.2 % of the
    traffic and peer2 with 6.9 %) -- and the rest cold. Expert ids
    carry no cross-layer meaning (expert e in layer 3 is unrelated to expert e
    in layer 10), so each layer is dealt on its own ranking; the COUNTS stay
    identical on every layer (one capacity table for all layers, section 4.1).
    Ties break by LOWER id, so the placement is a pure function of (heat,
    capacity) -- two boots on the same table place identically.

    ``heat_by_layer=None`` is the section 4.2 fallback: uniform heat on every
    layer, dealt by id order, adaptive tiers do the rest. A heat table SHORTER
    than ``num_layers`` leaves the missing layers uniform (id order); a table
    with a different expert width refuses.

    ``layer_capacity`` (formhp-layerslots-1026, ``formhp_layer_slots``): per
    GPU tier one count PER LAYER (the CPU tier takes each layer's rest); the
    dealing rule per layer is unchanged, only its counts vary. ``capacity`` then
    keeps the plan's all-layer slot counts for the record.

    ``cold_tiers`` (formhp-v100-1106; S5e): the partner tiers dealt the COLD end of the GPU block IN THIS ORDER
    (the V100 x16, then the x4: hottest on the 5090, then the 3080s, then x16, then x4) -- after the other partners' block, right
    before the CPU tier; the other partners share the warmer block as before. Empty = the v2 deal.
    """
    cold_tiers = tuple(int(t) for t in cold_tiers)
    if len(set(cold_tiers)) != len(cold_tiers):
        raise PlacementError(f"cold_tiers {list(cold_tiers)} name a tier twice (each cold tier takes ONE block per layer)")
    for t in cold_tiers:
        if not is_peer_tier(t):
            raise PlacementError(f"cold tier {t} is not a partner tier")
    if layer_capacity is not None:
        return _deal_per_layer(heat_by_layer, capacity, layer_capacity, num_experts, num_layers, heat_source, peer_cost,
                               cold_tiers)
    gpu_caps = [(tier, int(capacity[tier])) for tier in gpu_tiers_of(capacity)]
    cpu_cap = int(capacity.get(TIER_CPU, num_experts - sum(c for _, c in gpu_caps)))
    capacity = {**{tier: cap for tier, cap in capacity.items()}, TIER_CPU: cpu_cap}
    total_gpu = sum(c for _, c in gpu_caps)
    if total_gpu > num_experts:
        # formhp-v100-1106: == is valid (every expert on a GPU, the CPU tier empty but kept as a way); more is not
        raise PlacementError(
            f"GPU capacities sum to {total_gpu} > {num_experts} experts; the cards would hold more experts than the model has."
        )

    heat = None
    if heat_by_layer is not None:
        heat = np.asarray(heat_by_layer, dtype=np.float64)
        if heat.shape[1] != num_experts:
            raise PlacementError(
                f"heat table has {heat.shape[1]} experts, geometry has {num_experts}"
            )
        if heat.shape[0] > num_layers:
            raise PlacementError(
                f"heat table has {heat.shape[0]} layers, geometry has {num_layers}"
            )
        if heat.shape[0] < num_layers:
            # Layers with no recorded heat are uniform heat, not borrowed
            # heat from a neighbour layer.
            padded = np.zeros((num_layers, num_experts), np.float64)
            padded[: heat.shape[0]] = heat
            heat = padded

    # formhp-int19-1026: the host block is the hottest prefix; the PEER block
    # (the next sum-of-peer-capacities experts) is split across ALL peer tiers
    # present in ``capacity`` by balanced heat, not in sequence (see
    # ``balance_peer_block``). Any number of peers; none is assumed.
    host_caps = [(tier, cap) for tier, cap in gpu_caps if tier == TIER_HOST]
    peer_caps = [(tier, cap) for tier, cap in gpu_caps if tier != TIER_HOST and tier not in cold_tiers]
    peer_total = sum(c for _, c in peer_caps)
    _gc = dict(gpu_caps)
    cold_caps = [(tier, _gc[tier]) for tier in cold_tiers if tier in _gc]  # S5e: in the given order (x16, then x4)
    cold_total = sum(c for _, c in cold_caps)

    tier_of = np.full((num_layers, num_experts), TIER_CPU, np.uint8)
    slot_of = np.full((num_layers, num_experts), NO_SLOT, np.int16)
    cpu_row = np.full((num_layers, num_experts), NO_ROW, np.int32)
    for layer in range(num_layers):
        # Heat descending, ties by id ascending: a stable sort on -heat is
        # exactly that (numpy's stable mergesort keeps the id order for equal
        # keys). PER LAYER -- this ranking drives layer ``layer`` only.
        row_heat = np.zeros(num_experts, np.float64) if heat is None else heat[layer]
        order = np.argsort(-row_heat, kind="stable")
        cursor = 0
        for tier, cap in host_caps:
            chunk = order[cursor: cursor + cap]
            tier_of[layer, chunk] = np.uint8(tier)
            # Slot rows in dealing order (the deal IS the row order: row 0 of
            # a tier arena is that layer's hottest member of the tier).
            slot_of[layer, chunk] = np.arange(cap, dtype=np.int16)
            cursor += cap
        block = order[cursor: cursor + peer_total]
        for tier, members in (balance_peer_block(block, row_heat, peer_caps, _uneven_cost(peer_cost)).items()
                              if peer_caps else ()):
            # members are in descending heat: slot 0 = the tier's hottest
            tier_of[layer, members] = np.uint8(tier)
            slot_of[layer, members] = np.arange(len(members), dtype=np.int16)
        cursor += peer_total
        for tier, cap in cold_caps:  # formhp-v100-1106 S5e: the cold tiers IN ORDER take the next colder blocks (x16, then x4)
            members = order[cursor: cursor + cap]
            tier_of[layer, members] = np.uint8(tier)
            slot_of[layer, members] = np.arange(len(members), dtype=np.int16)
            cursor += cap
        cold = order[cursor:]
        cpu_row[layer, cold] = np.arange(cold.size, dtype=np.int32)

    tables = PlacementTables(tier_of, slot_of, cpu_row, dict(capacity), heat_source)
    # capacities as counts must be <= expert count and the cpu tier takes the
    # remainder; validate() is the bijection check.
    expected = {tier: cap for tier, cap in gpu_caps}
    expected[TIER_CPU] = int(num_experts - total_gpu)
    got = tables.tier_counts()
    for tier, want in expected.items():
        if got[tier] != want:
            raise PlacementError(
                f"dealing placed {got[tier]} in {TIER_NAME[tier]}, expected {want}"
            )
    if cpu_cap < num_experts - total_gpu:
        raise PlacementError(
            f"cpu capacity {cpu_cap} is below the dealt cold count {num_experts - total_gpu}"
        )
    tables.validate()
    return tables


def _deal_per_layer(
    heat_by_layer: Optional[np.ndarray],
    capacity: Mapping[int, int],
    layer_capacity: Mapping[int, Sequence[int]],
    num_experts: int,
    num_layers: int,
    heat_source: str,
    peer_cost: Optional[Mapping[int, float]],
    cold_tiers: Sequence[int] = (),
) -> PlacementTables:
    """``deal_placement`` with one count per layer per GPU tier (formhp-layerslots-1026): per layer the hottest
    ``host[l]`` to the host, the next ``sum(peer[l])`` balanced over the peers, the rest cold."""
    gpu = list(gpu_tiers_of(layer_capacity))
    lc = {t: np.asarray(layer_capacity[t], dtype=np.int64) for t in gpu}
    for t, c in lc.items():
        if c.shape != (num_layers,):
            raise PlacementError(f"layer capacity of {TIER_NAME[t]} has shape {c.shape}, expected ({num_layers},)")
        if (c < 0).any():
            raise PlacementError(f"layer capacity of {TIER_NAME[t]} is negative on a layer")
    gpu_sum = sum(lc.values()) if lc else np.zeros(num_layers, np.int64)
    if (gpu_sum > num_experts).any():
        # formhp-v100-1106 (every expert in VRAM): an EMPTY CPU tier on a layer is valid; more GPU slots than
        # experts is not
        bad = int(np.flatnonzero(gpu_sum > num_experts)[0])
        raise PlacementError(f"layer {bad}: GPU counts sum to {int(gpu_sum[bad])} > {num_experts} experts")
    full_lc = dict(lc)
    full_lc[TIER_CPU] = num_experts - gpu_sum
    heat = None
    if heat_by_layer is not None:
        heat = np.asarray(heat_by_layer, dtype=np.float64)
        if heat.shape[1] != num_experts:
            raise PlacementError(f"heat table has {heat.shape[1]} experts, geometry has {num_experts}")
        if heat.shape[0] > num_layers:
            raise PlacementError(f"heat table has {heat.shape[0]} layers, geometry has {num_layers}")
        if heat.shape[0] < num_layers:
            padded = np.zeros((num_layers, num_experts), np.float64)
            padded[: heat.shape[0]] = heat
            heat = padded
    tier_of = np.full((num_layers, num_experts), TIER_CPU, np.uint8)
    slot_of = np.full((num_layers, num_experts), NO_SLOT, np.int16)
    cpu_row = np.full((num_layers, num_experts), NO_ROW, np.int32)
    peers = [t for t in gpu if t != TIER_HOST and t not in cold_tiers]
    colds = [t for t in cold_tiers if t in gpu]  # S5e: in the given order
    for layer in range(num_layers):
        row_heat = np.zeros(num_experts, np.float64) if heat is None else heat[layer]
        order = np.argsort(-row_heat, kind="stable")
        cursor = 0
        if TIER_HOST in lc:
            cap = int(lc[TIER_HOST][layer])
            chunk = order[cursor: cursor + cap]
            tier_of[layer, chunk] = np.uint8(TIER_HOST)
            slot_of[layer, chunk] = np.arange(cap, dtype=np.int16)
            cursor += cap
        caps = [(t, int(lc[t][layer])) for t in peers]
        ptot = sum(c for _, c in caps)
        block = order[cursor: cursor + ptot]
        live = [(t, c) for t, c in caps if c > 0]
        if live:
            for tier, members in balance_peer_block(block, row_heat, live, peer_cost).items():
                tier_of[layer, members] = np.uint8(tier)
                slot_of[layer, members] = np.arange(len(members), dtype=np.int16)
        cursor += ptot
        for t in colds:  # formhp-v100-1106 S5e: the cold tiers IN ORDER take the next colder blocks of this layer
            c = int(lc[t][layer])
            members = order[cursor: cursor + c]
            tier_of[layer, members] = np.uint8(t)
            slot_of[layer, members] = np.arange(c, dtype=np.int16)
            cursor += c
        cold = order[cursor:]
        cpu_row[layer, cold] = np.arange(cold.size, dtype=np.int32)
    cap0 = {t: int(capacity.get(t, int(full_lc[t][0]))) for t in (*gpu, TIER_CPU)}
    tables = PlacementTables(tier_of, slot_of, cpu_row, cap0, heat_source, layer_capacity=full_lc)
    tables.validate()
    return tables


def keep_cells_off_tiers(tables: PlacementTables, cells: Iterable[Tuple[int, int]], banned_tiers: Iterable[int],
                         heat_by_layer: Optional[np.ndarray] = None) -> Tuple[PlacementTables, List[Tuple[int, int, int, int, int]]]:
    """nemochonk-1220 (v100 S1): every (layer, expert) of ``cells`` that the deal put on a tier of ``banned_tiers`` (a card that cannot hold it without
    changing a value: the sm70 cards for the cells ``formhp_v100_experts_tm.sm70_refused_cells`` names) CHANGES PLACES with one expert of the same layer
    on an allowed tier -- tier, slot and CPU row trade over, every tier keeps its count on every layer (``validate`` holds). The partner, in this order
    (the deal's heat order: the banned cell sat in a block colder than the cards above it): the HOTTEST expert of the CPU tier (it would be the next one
    up), else the COLDEST expert of the allowed card tiers; a cell of ``cells`` never moves onto a banned tier itself. No allowed partner on the layer
    = a named PlacementError (never a silent wrong placement). -> (tables, [(layer, expert, from tier, partner expert, partner's tier)]); the tables
    are changed in place."""
    banned = {int(t) for t in banned_tiers}
    cells = sorted({(int(a), int(b)) for a, b in cells})
    if not banned or not cells:
        return tables, []
    L, E = tables.num_layers, tables.num_experts
    ban_set = set(cells)
    heat = None if heat_by_layer is None else np.asarray(heat_by_layer, dtype=np.float64)
    moved: List[Tuple[int, int, int, int, int]] = []
    for layer, e in cells:
        if not (0 <= layer < L and 0 <= e < E):
            raise PlacementError(f"cell (layer {layer}, expert {e}) outside the placement [{L}x{E}]")
        t = int(tables.tier_of[layer, e])
        if t not in banned:
            continue
        h = np.zeros(E, np.float64) if heat is None or layer >= heat.shape[0] else heat[layer]
        row = tables.tier_of[layer]
        allowed = [int(x) for x in range(E) if int(row[x]) not in banned and (layer, int(x)) not in ban_set]
        cpu = [x for x in allowed if int(row[x]) == TIER_CPU]
        cards = [x for x in allowed if int(row[x]) != TIER_CPU]
        if cpu:
            p = min(cpu, key=lambda x: (-float(h[x]), x))                 # the hottest CPU expert: the next one up in the deal's order
        elif cards:
            p = min(cards, key=lambda x: (float(h[x]), -x))               # the coldest expert of an allowed card
        else:
            raise PlacementError(f"layer {layer}: expert {e} may not sit on tier {TIER_NAME[t]} and no allowed tier holds an expert to change places with")
        tp = int(row[p])
        for arr in (tables.tier_of, tables.slot_of, tables.cpu_row):
            arr[layer, e], arr[layer, p] = arr[layer, p], arr[layer, e]
        moved.append((layer, e, t, int(p), tp))
    tables.validate()
    return tables, moved


# --------------------------------------------------------------------------
# expert_placement.json v1 (section 4.2 output)
# --------------------------------------------------------------------------
def write_placement_json(path: str, tables: PlacementTables) -> str:
    tables.validate()
    payload = {
        "schema": PLACEMENT_SCHEMA,
        "num_layers": tables.num_layers,
        "num_experts": tables.num_experts,
        "capacity": {TIER_NAME[t]: c for t, c in tables.capacity.items()},
        "tier_counts": {TIER_NAME[t]: c for t, c in tables.tier_counts().items()},
        "heat_source": tables.heat_source,
        "tier_of": [tables.tier_of[l].tolist() for l in range(tables.num_layers)],
    }
    if tables.layer_capacity is not None:
        payload["layer_capacity"] = {TIER_NAME[t]: [int(x) for x in c.tolist()] for t, c in tables.layer_capacity.items()}
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w") as handle:
        json.dump(payload, handle)
    os.replace(tmp, path)
    return path


def read_placement_json(path: str, expect_capacity: Optional[Mapping[int, int]] = None) -> PlacementTables:
    with open(path) as handle:
        payload = json.load(handle)
    if payload.get("schema") != PLACEMENT_SCHEMA:
        raise PlacementError(f"{path}: schema is {payload.get('schema')!r}, expected {PLACEMENT_SCHEMA!r}")
    tier_of = np.asarray(payload["tier_of"], np.uint8)
    num_layers = int(payload["num_layers"])
    num_experts = int(payload["num_experts"])
    if tier_of.shape != (num_layers, num_experts):
        raise PlacementError(
            f"{path}: tier_of shape {tier_of.shape} != ({num_layers}, {num_experts})"
        )
    capacity = {tier_of_name(k): int(v) for k, v in payload["capacity"].items()}
    if TIER_CPU not in capacity:
        capacity[TIER_CPU] = num_experts - sum(capacity[t] for t in gpu_tiers_of(capacity))
    if expect_capacity is not None and capacity != dict(expect_capacity):
        raise PlacementError(f"{path}: capacity {capacity} != expected {dict(expect_capacity)}")
    # Rebuild slot/cpu rows from the tier row: the file carries tier_of only
    # (section 4.2: "tier_of per layer"), the arenas are derived, dealing order
    # by id within a tier, which keeps the file small and the rows canonical.
    slot_of = np.full(tier_of.shape, NO_SLOT, np.int16)
    cpu_row = np.full(tier_of.shape, NO_ROW, np.int32)
    for layer in range(num_layers):
        for tier in gpu_tiers_of(capacity):
            m = tier_of[layer] == tier
            slot_of[layer, m] = np.arange(int(m.sum()), dtype=np.int16)
        m = tier_of[layer] == TIER_CPU
        cpu_row[layer, m] = np.arange(int(m.sum()), dtype=np.int32)
    layer_capacity = None
    if isinstance(payload.get("layer_capacity"), dict):
        layer_capacity = {tier_of_name(k): [int(x) for x in v] for k, v in payload["layer_capacity"].items()}
    tables = PlacementTables(
        tier_of, slot_of, cpu_row, capacity, str(payload.get("heat_source", "file")), layer_capacity=layer_capacity
    )
    tables.validate()
    return tables
