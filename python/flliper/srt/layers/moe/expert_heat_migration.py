# SPDX-License-Identifier: Apache-2.0
"""-- dynamic expert HEAT MIGRATION: re-rank the resident set at runtime.

The expert offload (#77) picks its resident set ONCE, at load time
(:func:`expert_offload.plan_load_time_staging`), and never revisits it. Stage-1
hot residency (``FLLIPER_MOE_HOT_RESIDENCY``) improves the *choice* but keeps the
*one-shot* shape: it calibrates over the first few forwards and then freezes for
the life of the process. Neither reacts to what the router actually sends an
hour into a serving session.

This module is the second stage: a decayed heat window per layer, a periodic
re-rank, and an EQUAL-COUNT swap of the resident set against the pinned host
pool. It is off by default (``FLLIPER_MOE_HEAT_MIGRATION``).

Desk evidence this exists at all (`scripts/dev/302a_heat_desk/`, run against the
recorded `expert_stats_*.json` of four independent boots):

* the recorded static hit rates 0.7623 / 0.8427 / 0.8463 are reproduced exactly
  from the JSONs, so the simulation measures the real placement;
* the ORACLE ceiling for the SAME resident-set size is 0.9836 / 0.9844 / 0.9850
  -- the static layout leaves 13.9 to 22.1 percentage points on the table;
* a ranking learned on a DIFFERENT boot on a DIFFERENT day still captures 40 to
  83 % of that ceiling, so the signal survives staleness and is not an artefact
  of scoring a ranking on the run it was learned from.

WHAT MOVES AND WHAT DOES NOT
----------------------------
Only WHICH physical expert occupies which GPU slot / host pool row changes. The
resident COUNT is invariant by construction: swaps are pairs, one expert in and
one expert out, so ``len(resident_ids)`` and the GPU buffer are byte-for-byte
the same size before and after. That is the sizing latch's invariant
(residency is held at the BASE plan) and this module must never break it -- a
migration that grew residency would silently re-price every VRAM figure the
ledger and the KV-regain path were computed from.

Output identity: a token's MoE result depends on its routed experts' weights and
the top-k reduction order, neither of which a slot permutation touches. The same
bytes are multiplied; only their address changes. This is the identical argument
:meth:`expert_offload.MoEExpertOffloadCache._apply_hotset_freeze` already makes
for the Stage-1 freeze.

Eviction doctrine: `DESIGN_407_memtier_registry.md` §8 puts cold experts at rung
3 of one global importance ladder, and within a class the order is coldest
first. :func:`plan_heat_swaps` implements exactly that within-class order and
owns no other victim policy -- when the registry grows its cut-4 victim
interface, the candidate list below is what registers against it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import (
    Dict,
    FrozenSet,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

__all__ = [
    "HeatMigrationConfig",
    "HeatMigrationStats",
    "HeatWindow",
    "TIER_HOST",
    "TIER_PEER1",
    "TIER_PEER2",
    "TIER_CPU",
    "DEFAULT_TIER_CLASS",
    "STATIC_CLASS",
    "tier_class_table",
    "cpu_class",
    "peer_classes",
    "neighbor_class_pairs",
    "dense_ranks",
    "TieredSwap",
    "plan_heat_swaps",
    "plan_tiered_swaps",
    "refuse_heat_migration_under_graph_capture",
]

# ---------------------------------------------------------------------------
# Form B (formhp) three-tier extension (WP12, design nf-formb-design-1025 §4.1,
# §4.3, with the change of 25.10.: STRICT heat order at runtime,
# 5090 host > 3080 peers > CPU, promotions peer -> host included).
#
# Tier CODES are the values stored in ``tier_of[layer][expert]`` (uint8). They
# are defined in ``formhp_placement`` (imported here under the same names).
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2  # noqa: E402,F401 -- the codes are the placement's (einecode S2 C8): one definition
# Tier -> ORDER CLASS. The strict order is between classes: class 0 (host) is
# hotter than class 1 (both peers) is hotter than class 2 (CPU). The two
# peers share one class: the design deals them "proportional to free slots",
# not by heat, so no swap is ever planned between peer1 and peer2.
DEFAULT_TIER_CLASS: Tuple[int, ...] = (0, 1, 1, 2)
#: formhp-v100-1106: the class of a partner tier that holds its experts STATICALLY (a card whose expert pass cannot take swaps
#: yet -- ``PeerCard.swaps`` False, the V100 seats of the first N=4 boot). It is outside every class pair (the planners only pair
#: real classes): its experts are never a candidate, a victim or a chain hop, and no inversion is counted against it. Nothing is
#: switched off -- the swap feature is missing on that card, the others swap as before.
#: formhp-peertier-1110 (decision 10.11.): a SENTINEL above every real class. It was 3, which is the class of the second V100 in the
#: five-class table (5090 0, 3080 1, v100a 2, v100b 3, CPU 4). Every "number of classes" is taken over the non-static classes only.
STATIC_CLASS = 99


def dense_ranks(keys: Sequence[float], tol: float) -> Tuple[int, ...]:
    """formhp-peertier-1110: dense speed ranks (0 = fastest) of ``keys`` (smaller = faster, e.g. ``formhp_topology.tier_rank_keys``: 1 / link rate); keys within the
    relative ``tol`` (for link rates ``formhp_topology.SAME_LINK``) of the previous rank's key share it (3080a = 3080b: one pool). Any key <= 0 / non-finite (no rate known) -> every seat rank 0 (counted as equal:
    a partial measurement must not rank the measured cards against unmeasured ones)."""
    ks = [float(k) for k in keys]
    if not ks or any(not (k > 0.0) or k != k or k == float("inf") for k in ks):
        return tuple(0 for _ in ks)
    out = [0] * len(ks)
    r, last = -1, None
    for i in sorted(range(len(ks)), key=lambda j: (ks[j], j)):
        if last is None or ks[i] > last * (1.0 + float(tol)):
            r += 1
            last = ks[i]
        out[i] = r
    return tuple(out)


def tier_class_table(n_peers: int = 2, static_seats: Sequence[int] = (), ranks: Optional[Sequence[int]] = None) -> Tuple[int, ...]:
    """formhp-v100-1106: the tier -> order-class table for ``n_peers`` partner cards, indexed by tier code (host 0, partners 1, 2,
    4, 5, ... = ``formhp_placement.peer_tier``, CPU 3). Partners in ``static_seats`` get ``STATIC_CLASS``. Two swapping partners:
    ``DEFAULT_TIER_CLASS`` exactly.

    formhp-peertier-1110: ``ranks`` = the speed rank of every SEAT (0 = fastest; :func:`dense_ranks` of the cards' link rates, ``formhp_topology.partner_speed_ranks``).
    The partner cards then get one order class per distinct rank among the SWAPPING seats -- ``1 + rank`` (dense) -- and the CPU tier the class after the last
    (5090 0, 3080a = 3080b 1, v100a 2, v100b 3, CPU 4). ``ranks`` None or one distinct rank: the table as before (every swapping partner class 1, CPU 2)."""
    n = int(n_peers)
    static = {int(s) for s in static_seats}
    codes = [1 + s if s < 2 else 4 + (s - 2) for s in range(n)]
    live = [s for s in range(n) if s not in static]
    cls_of: Dict[int, int] = {s: 1 for s in live}
    n_peer_cls = 1
    if ranks is not None and len(live) > 1:
        rk = [int(ranks[s]) for s in live]
        order = sorted(set(rk))
        if len(order) > 1:
            cls_of = {s: 1 + order.index(int(ranks[s])) for s in live}
            n_peer_cls = len(order)
    out = [0, 1, 1, 1 + n_peer_cls] + [STATIC_CLASS] * max(0, (max(codes) + 1 if codes else 0) - 4)
    for s, t in enumerate(codes):
        out[t] = STATIC_CLASS if s in static else cls_of[s]
    return tuple(out)


def cpu_class(tier_class: Sequence[int]) -> int:
    """formhp-peertier-1110: the order class of the CPU tier (2 in the v2 table, 4 in the five-class one)."""
    return int(tier_class[TIER_CPU])


def peer_classes(tier_class: Sequence[int]) -> Tuple[int, ...]:
    """formhp-peertier-1110: the swapping partner classes, fastest first -- the distinct non-static classes strictly between the host's 0 and the CPU's."""
    cc = cpu_class(tier_class)
    return tuple(sorted({int(c) for c in tier_class if 0 < int(c) < cc and int(c) != STATIC_CLASS}))


def neighbor_class_pairs(tier_class: Sequence[int]) -> Tuple[Tuple[int, int], ...]:
    """formhp-peertier-1110: the (better, worse) class pairs of ADJACENT classes of the order host > peers ... > CPU: ((0,1), (1,2)) for the v2 table, ((0,1), (1,2), (2,3), (3,4))
    for the five-class one -- the boundaries the heat order is restored across, hop by hop (no class skipped)."""
    order = (0,) + (peer_classes(tier_class) or (1,)) + (cpu_class(tier_class),)   # no live partner class (all static): the v2 shape (0, 1, cpu), nothing in class 1
    return tuple((order[i], order[i + 1]) for i in range(len(order) - 1))


@dataclass(frozen=True)
class HeatMigrationConfig:
    """Policy knobs. ``enabled=False`` is the default and changes nothing."""

    enabled: bool = False
    # Re-rank every N recorded forwards on this layer. Small values re-rank on
    # noise and pay H2D for it; large values track a drifting workload slowly.
    period_forwards: int = 512
    # Multiplied into every expert's accumulated count at each round boundary,
    # so the window is exponentially weighted rather than whole-run. 1.0 = never
    # forget (whole-run heat), 0.0 = only the last period counts.
    decay: float = 0.5
    # #516 LONGER-HORIZON MISS BUDGET. 0.0 = OFF, and off is byte-identical:
    # every swap the periodic policy would have made is still made.
    #
    # When > 0 it is the window MISS RATE below which the resident set is left
    # alone: placement that is already meeting the budget is not re-ranked, so
    # the swap is spent only where the miss rate says it is needed. This is the
    # principled form of the hazard the `period_forwards` comment above already
    # names -- "small values re-rank on noise and pay H2D for it" -- because a
    # window whose miss rate is fine is exactly a window whose top-R movement
    # is noise.
    #
    # Measured on the recorded series (see
    # scripts/dev/302a_heat_desk/simulate_miss_budget.py): at 0.04 the trigger
    # beat swap-every-window on ALL NINE recorded rank/series combinations,
    # worst case +0.0021 hit rate, mean +0.0052, at 26% of the swaps. Simulation
    # only -- it has not run on metal.
    miss_budget: float = 0.0
    # A candidate must be this much hotter than the victim it would displace.
    # Without it a pair whose heats differ by one activation swaps every round
    # and the migration pays PCIe forever for nothing.
    hysteresis: float = 0.25
    # Absolute companion to `hysteresis`, and the reason both exist. A purely
    # RELATIVE margin is scale-free: down in the tail of the routing
    # distribution, where a dozen near-identical cold experts each draw a
    # handful of activations per window, "40 % hotter" is three activations of
    # sampling noise and the resident set churns on it forever. The absolute
    # floor is the worth-it side of the same decision (`DESIGN_363` §20.1): a
    # swap costs one expert-row D2H plus one H2D, so it is only worth taking
    # when the observed heat difference is large enough that the next window
    # plausibly repeats it. Both conditions must hold.
    min_gain: float = 8.0
    # Upper bound on swaps per layer per round: the H2D burst is
    # ``swaps x expert_bytes`` and lands between two forwards.
    max_swaps: int = 4
    # Minimum total observed activations in the window before ranking at all.
    min_observations: int = 32

    @classmethod
    def from_env(cls) -> "HeatMigrationConfig":
        from flliper.srt.environ import envs

        return cls(
            enabled=bool(envs.FLLIPER_MOE_HEAT_MIGRATION.get()),
            period_forwards=max(1, int(envs.FLLIPER_MOE_HEAT_PERIOD.get())),
            miss_budget=max(0.0, float(envs.FLLIPER_MOE_HEAT_MISS_BUDGET.get())),
            decay=min(1.0, max(0.0, float(envs.FLLIPER_MOE_HEAT_DECAY.get()))),
            hysteresis=max(0.0, float(envs.FLLIPER_MOE_HEAT_HYSTERESIS.get())),
            min_gain=max(0.0, float(envs.FLLIPER_MOE_HEAT_MIN_GAIN.get())),
            max_swaps=max(0, int(envs.FLLIPER_MOE_HEAT_MAX_SWAPS.get())),
            min_observations=max(0, int(envs.FLLIPER_MOE_HEAT_MIN_OBS.get())),
        )


@dataclass
class HeatMigrationStats:
    """Counters, surfaced in the dump under ``"heat_migration"``."""

    rounds: int = 0  # re-rank decisions taken
    rounds_migrating: int = 0  # of those, rounds that moved at least one expert
    swaps: int = 0  # (promote, demote) pairs executed
    promoted: int = 0  # experts moved host pool -> GPU
    demoted: int = 0  # experts moved GPU -> host pool
    skipped_hysteresis: int = 0  # candidates rejected by the margin
    skipped_delegated: int = 0  # candidates a peer's tier owns
    skipped_cap: int = 0  # candidates dropped by max_swaps
    h2d_bytes: int = 0  # promote traffic
    d2h_bytes: int = 0  # demote traffic
    # Hit rate over the window that most recently triggered a re-rank, so a
    # reader can see whether the migrations are tracking anything.
    window_hit_activations: int = 0
    window_miss_activations: int = 0
    last_window_hit_rate: float = 0.0
    # Rounds where the miss budget held and no swap was planned.
    budget_held_rounds: int = 0

    def as_dict(self) -> dict:
        d = {
            "rounds": self.rounds,
            "rounds_migrating": self.rounds_migrating,
            "swaps": self.swaps,
            "promoted": self.promoted,
            "demoted": self.demoted,
            "skipped_hysteresis": self.skipped_hysteresis,
            "skipped_delegated": self.skipped_delegated,
            "skipped_cap": self.skipped_cap,
            "h2d_bytes": self.h2d_bytes,
            "d2h_bytes": self.d2h_bytes,
            "last_window_hit_rate": self.last_window_hit_rate,
            "budget_held_rounds": self.budget_held_rounds,
        }
        return d


def plan_heat_swaps(
    heat: Dict[int, float],
    resident_ids: Iterable[int],
    *,
    pinned: Optional[FrozenSet[int]] = None,
    delegated: Optional[FrozenSet[int]] = None,
    hysteresis: float = 0.25,
    min_gain: float = 8.0,
    max_swaps: int = 4,
    stats: Optional[HeatMigrationStats] = None,
) -> List[Tuple[int, int]]:
    """The whole policy, as a pure function -- ``[(promote, demote), ...]``.

    Invariants, each of which has its own test:

    * **equal counts.** The return value is a list of PAIRS, so applying it
      leaves ``len(resident_ids)`` unchanged. There is no code path that returns
      an unmatched promotion; VRAM-neutrality is structural, not checked.
    * **coldest-first victims** (`DESIGN_407` §8, within-class order): victims
      are drawn from the resident set in ascending heat.
    * **hottest-first candidates**: promotions are drawn from the non-resident
      set in descending heat.
    * **pinned experts never leave.** The #82 expert-dim pad expert at id E-1 is
      the reason: every foreign token collapses onto it, so demoting it would
      make the hottest expert in the layer a miss on every single forward.
    * **delegated experts are never promoted**. Their bytes live in a
      PEER's shared segment, so this rank has no local pool row to write the
      displaced victim into. Fetching them still works; only migration declines.
    * **deterministic.** Ties break by ascending expert id on both sides, so two
      ranks with identical heat produce identical plans.
    * **hysteresis, relative AND absolute.** A pair is only swapped when
      ``heat[promote] > heat[demote] * (1 + hysteresis)`` AND
      ``heat[promote] - heat[demote] >= min_gain``. Both are monotone in the
      same direction as the two sort orders, so the first pair that fails means
      every later pair fails too -- the loop stops there rather than continuing
      to test. See ``min_gain``'s field comment for why the relative term alone
      is not enough.
    """
    # ``None`` reaches here from the planner, whose ``delegated_ids`` is unset
    # on every launch without a shared cold tier -- which is every launch today.
    pinned = pinned or frozenset()
    delegated = delegated or frozenset()
    resident = [int(e) for e in resident_ids]
    resident_set = set(resident)
    if max_swaps <= 0:
        return []

    def h(e: int) -> float:
        return float(heat.get(e, 0.0))

    # Victims: resident, not pinned, coldest first.
    victims = sorted((e for e in resident if e not in pinned), key=lambda e: (h(e), e))
    # Candidates: known to the heat window, not resident, hottest first.
    candidates = sorted(
        (e for e in heat if e not in resident_set and h(e) > 0.0),
        key=lambda e: (-h(e), e),
    )

    swaps: List[Tuple[int, int]] = []
    vi = 0
    for cand in candidates:
        if len(swaps) >= max_swaps:
            if stats is not None:
                stats.skipped_cap += 1
            continue
        if cand in delegated:
            if stats is not None:
                stats.skipped_delegated += 1
            continue
        if vi >= len(victims):
            break
        victim = victims[vi]
        if h(cand) <= h(victim) * (1.0 + hysteresis) or h(cand) - h(victim) < min_gain:
            # Candidates descend, victims ascend: no later pair can pass.
            if stats is not None:
                stats.skipped_hysteresis += 1
            break
        swaps.append((cand, victim))
        vi += 1
    return swaps


@dataclass(frozen=True)
class TieredSwap:
    """One planned PAIR on one layer: ``promote`` goes to a better order class.

    ``promote`` currently lives in tier ``promote_from`` (the worse class) and
    ends up in ``demote_from``; ``demote`` does the opposite. Both tiers keep
    their resident count -- the pair exchanges positions, nothing grows.
    """

    promote: int
    demote: int
    promote_from: int
    demote_from: int
    gain: float


def plan_tiered_swaps(
    heat: Mapping[int, float],
    tier_of: Sequence[int],
    *,
    tier_class: Sequence[int] = DEFAULT_TIER_CLASS,
    pinned: Optional[FrozenSet[int]] = None,
    hysteresis: float = 0.25,
    min_gain: float = 8.0,
    max_swaps: int = 4,
    stats: Optional[HeatMigrationStats] = None,
    class_pairs: Optional[Sequence[Tuple[int, int]]] = None,
) -> List[TieredSwap]:
    """Three-tier ordered promotion planner -- :func:`plan_heat_swaps` generalised.

    ``tier_of`` is one layer's row (index = logical expert id, value = tier
    code). The target order is STRICT between order classes: hotter experts in
    a better class. Every returned swap exchanges one expert of a worse class
    with one of a better class, so per-TIER counts are invariant by
    construction (pairs only), exactly the :func:`plan_heat_swaps` rule.

    Each iteration looks at the three class pairs (host, peer), (host, cpu),
    (peer, cpu): candidate = hottest not-yet-touched member of the worse class,
    victim = coldest not-yet-touched, not-pinned member of the better class. A
    pair is admissible under the SAME hysteresis rule as the two-tier planner
    (relative AND absolute). The admissible pair with the largest heat gain is
    taken; an expert takes part in at most one swap per plan, so the swaps of
    one plan touch disjoint experts and disjoint slots and can be applied in
    any order or as any subset (the executor's byte cap relies on this).

    Chains (cpu -> peer -> host) therefore advance one hop per plan. Each
    swap strictly increases ``sum(heat * class_value)``, a bounded potential,
    so repeated planning on stable heat converges; at the fixed point no pair
    is admissible, i.e. for every better class u and worse class l:
    ``max_heat(l) <= min_heat(u) * (1 + hysteresis)`` or the gap is below
    ``min_gain`` (pinned experts excluded). Pinned experts never leave their
    tier and are never promoted. Deterministic: ties by pair order, then
    ascending id. Only experts with heat > 0 are promotion candidates.

    ``class_pairs`` (formhp-swaps-1026): the (better, worse) class pairs that may exchange; ``None`` = every pair.
    Form B passes the ADJACENT pairs ((host, peer), (peer, cpu)): the cascade promotes a hot CPU expert to a
    3080 (the 3080's coldest goes to the CPU) and a 3080 expert that out-heats the 5090's coldest to the 5090 -- a
    CPU expert reaches the 5090 in two hops, never in one.
    """
    if max_swaps <= 0:
        return []
    pinned = pinned or frozenset()
    n_cls = max(c for c in tier_class if c != STATIC_CLASS) + 1   # formhp-peertier-1110: STATIC_CLASS is a sentinel, not a count
    members: List[List[int]] = [[] for _ in range(n_cls)]
    for e, t in enumerate(tier_of):
        if e in pinned or tier_class[int(t)] == STATIC_CLASS:
            continue
        members[tier_class[int(t)]].append(e)

    def h(e: int) -> float:
        return float(heat.get(e, 0.0))

    hot = [sorted(m, key=lambda e: (-h(e), e)) for m in members]
    cold = [sorted(m, key=lambda e: (h(e), e)) for m in members]
    hot_ptr = [0] * n_cls
    cold_ptr = [0] * n_cls
    touched: set = set()

    def peek(lst: List[int], ptrs: List[int], k: int) -> Optional[int]:
        i = ptrs[k]
        while i < len(lst) and lst[i] in touched:
            i += 1
        ptrs[k] = i
        return lst[i] if i < len(lst) else None

    if class_pairs is None:
        # formhp-v100-1106: a static partner's class (STATIC_CLASS) is never paired
        pairs = [(u, l) for u in range(n_cls) for l in range(u + 1, n_cls) if l != STATIC_CLASS]
    else:
        pairs = [(int(u), int(l)) for u, l in class_pairs if 0 <= int(u) < int(l) < n_cls and STATIC_CLASS not in (int(u), int(l))]
    swaps: List[TieredSwap] = []
    while True:
        best = None  # (gain, cand, victim)
        any_candidate = False
        for u, l in pairs:
            cand = peek(hot[l], hot_ptr, l)
            victim = peek(cold[u], cold_ptr, u)
            if cand is None or victim is None or h(cand) <= 0.0:
                continue
            any_candidate = True
            hc, hv = h(cand), h(victim)
            if hc <= hv * (1.0 + hysteresis) or hc - hv < min_gain:
                continue
            gain = hc - hv
            if best is None or gain > best[0]:
                best = (gain, cand, victim)
        if best is None:
            if any_candidate and stats is not None:
                stats.skipped_hysteresis += 1
            break
        if len(swaps) >= max_swaps:
            if stats is not None:
                stats.skipped_cap += 1
            break
        gain, cand, victim = best
        touched.add(cand)
        touched.add(victim)
        swaps.append(
            TieredSwap(
                promote=cand,
                demote=victim,
                promote_from=int(tier_of[cand]),
                demote_from=int(tier_of[victim]),
                gain=gain,
            )
        )
    return swaps


class HeatWindow:
    """Per-layer decayed routing counts plus the "is a re-rank due" clock.

    Kept deliberately separate from the offload cache so the policy can be
    exercised hermetically -- no CUDA, no layer, no weights.
    """

    __slots__ = ("cfg", "heat", "forwards_since_round", "observations", "stats")

    def __init__(self, cfg: HeatMigrationConfig):
        self.cfg = cfg
        self.heat: Dict[int, float] = {}
        self.forwards_since_round = 0
        self.observations = 0
        self.stats = HeatMigrationStats()

    def observe(
        self,
        rows: Sequence[Sequence[int]],
        resident_ids: Optional[FrozenSet[int]] = None,
        resident_count: int = 0,
    ) -> None:
        """Fold one forward's ``topk_ids.tolist()`` into the window.

        The ids are already on the host at the offload path's fetch-decision
        point, so this adds no device synchronisation -- the same argument the
        instrument makes at the same call site.
        """
        heat = self.heat
        hit = 0
        miss = 0
        for row in rows:
            for e in row:
                if e < 0:
                    continue
                heat[e] = heat.get(e, 0.0) + 1.0
                if (
                    e in resident_ids
                    if resident_ids is not None
                    else e < resident_count
                ):
                    hit += 1
                else:
                    miss += 1
        self.observations += hit + miss
        self.stats.window_hit_activations += hit
        self.stats.window_miss_activations += miss
        self.forwards_since_round += 1

    def observe_counts(
        self,
        counts: Mapping[int, float],
        resident_ids: Optional[FrozenSet[int]] = None,
        resident_count: int = 0,
    ) -> None:
        """Fold one forward's per-expert lookup COUNTS (``{id: n}``) into the window.

        Same bookkeeping as :meth:`observe` for callers that already hold a
        histogram (the Form B tier map keeps one per layer on the device).
        """
        heat = self.heat
        hit = 0
        miss = 0
        for e, n in counts.items():
            if e < 0 or n <= 0:
                continue
            heat[e] = heat.get(e, 0.0) + float(n)
            if (
                e in resident_ids
                if resident_ids is not None
                else e < resident_count
            ):
                hit += int(n)
            else:
                miss += int(n)
        self.observations += hit + miss
        self.stats.window_hit_activations += hit
        self.stats.window_miss_activations += miss
        self.forwards_since_round += 1

    def due(self) -> bool:
        return (
            self.cfg.enabled
            and self.forwards_since_round >= self.cfg.period_forwards
            and self.observations >= self.cfg.min_observations
        )

    def close_round(self) -> None:
        """End the window: record its hit rate, decay the counts, reset clocks."""
        s = self.stats
        tot = s.window_hit_activations + s.window_miss_activations
        s.last_window_hit_rate = s.window_hit_activations / tot if tot else 0.0
        s.window_hit_activations = 0
        s.window_miss_activations = 0
        s.rounds += 1
        self.forwards_since_round = 0
        self.observations = 0
        decay = self.cfg.decay
        if decay >= 1.0:
            return
        if decay <= 0.0:
            self.heat.clear()
            return
        # Drop entries that have decayed into irrelevance so the dict cannot
        # grow to hold every expert forever at a negligible weight.
        self.heat = {e: v * decay for e, v in self.heat.items() if v * decay >= 1e-3}

    def budget_holds(self) -> bool:
        """True when the closing window's miss rate is within the budget.

        Pure and side-effect free, so the decision can be pinned without a
        window object's history. ``miss_budget <= 0`` disables it and this
        always returns False, which is what makes the OFF path byte-identical:
        a False here means "the budget has nothing to say", not "swap".

        Reads the CLOSING window's counters, i.e. the same numbers
        ``close_round`` is about to fold into ``last_window_hit_rate``. It must
        run BEFORE the round closes, which is where :meth:`plan` calls it.
        """
        budget = float(self.cfg.miss_budget)
        if budget <= 0.0:
            return False
        s = self.stats
        total = s.window_hit_activations + s.window_miss_activations
        if total <= 0:
            return False
        return (s.window_miss_activations / total) <= budget

    def plan(
        self,
        resident_ids: Iterable[int],
        *,
        pinned: Optional[FrozenSet[int]] = None,
        delegated: Optional[FrozenSet[int]] = None,
    ) -> List[Tuple[int, int]]:
        # spend the swap only where the miss rate says it is needed. A
        # window already inside the budget is left alone -- its top-R movement
        # is the noise the module's own period comment warns about paying for.
        if self.budget_holds():
            self.stats.budget_held_rounds += 1
            return []
        return plan_heat_swaps(
            self.heat,
            resident_ids,
            pinned=pinned,
            delegated=delegated,
            hysteresis=self.cfg.hysteresis,
            min_gain=self.cfg.min_gain,
            max_swaps=self.cfg.max_swaps,
            stats=self.stats,
        )

    def plan_tiered(
        self,
        tier_of: Sequence[int],
        *,
        tier_class: Sequence[int] = DEFAULT_TIER_CLASS,
        pinned: Optional[FrozenSet[int]] = None,
        max_swaps: Optional[int] = None,
        class_pairs: Optional[Sequence[Tuple[int, int]]] = None,
    ) -> List[TieredSwap]:
        """Three-tier plan from this window's heat (:func:`plan_tiered_swaps`).

        Unlike :meth:`plan` this does not consult ``miss_budget``: the budget
        gates "is a re-rank worth paying for" by the cold-lookup rate, but the
        strict-order contract (host > peer > cpu) must keep converging even
        when the cold rate is already low, because host<->peer promotions do
        not change it.
        """
        return plan_tiered_swaps(
            self.heat,
            tier_of,
            tier_class=tier_class,
            pinned=pinned,
            hysteresis=self.cfg.hysteresis,
            min_gain=self.cfg.min_gain,
            max_swaps=self.cfg.max_swaps if max_swaps is None else max_swaps,
            stats=self.stats,
            class_pairs=class_pairs,
        )


def refuse_heat_migration_under_graph_capture(cfg: HeatMigrationConfig) -> None:
    """Heat migration and a captured decode graph are mutually exclusive.

    Same structural reason the Stage-1 live calibration is refused there: the
    capturable path snapshots the residency layout into device LUTs and UVA pool
    views at capture time (``install_capturable_buffers``), and a migration
    after that point would leave those LUTs pointing at the previous occupant of
    a slot -- a silently wrong gather, not a crash. On the eager path the
    remap is rebuilt from ``planner.resident_slot`` on every forward, which is
    why migration is safe there and only there.
    """
    from flliper.srt.environ import envs

    if not cfg.enabled:
        return
    if bool(envs.FLLIPER_MOE_OFFLOAD_CUDA_GRAPH.get()):
        raise RuntimeError(
            "FLLIPER_MOE_HEAT_MIGRATION=1 cannot be combined with "
            "FLLIPER_MOE_OFFLOAD_CUDA_GRAPH=1: the capturable path freezes the "
            "residency layout into device LUTs at capture time, and a "
            "migration after that would move an expert out from under a "
            "captured gather. Use the eager offload path (the shipped one, see "
            "#452) or turn heat migration off."
        )
