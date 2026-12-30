# SPDX-License-Identifier: Apache-2.0
"""formhp-npeer-1104: ONE source for the Form B rank topology -- host rank 0, the partner cards (peers) on ranks 1 .. world - 1.

The rule 02.11.: everything about the 5090's partner cards works for N partners (2x V100 are coming:
up to 4 partners at the one switch); a 2-peer assumption is a defect. Before this module the construction spelled the topology as literals in
every call site (``peers=(1, 2)``, ``world=3``, ``("peer1", "peer2")``; altlast-2peer-literale-1104.md).

What is generic here: the peer ranks and roles of a world, the board cards (``formhp_peer_cold``: card = rank, seat = rank - 1).
What is NOT generic yet and therefore guarded BY NAME (``check_planned``): the boot plan's per-card budgets / slot counts (``BootInputs``: three
cards), the tier codes of the placement and of the C++/CUDA kernels (TIER_PEER1 = 1, TIER_PEER2 = 2, TIER_CPU = 3 -- card 3 would read as the CPU
tier) and the zero-copy owner codes (OWNER_PEER1 / OWNER_PEER2). A world with more peers stops at construction with that list, never boots with a
partner whose experts land in the CPU tier's code.
"""

from __future__ import annotations

import os
import dataclasses
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

HOST_RANK = 0
#: two cards whose link rates differ by no more than this are equally fast: one pool, no order between them. The ONE value, for the ranks of the partners, the distributor's pools and the exchange.
SAME_LINK = 0.15
#: formhp-v100-1106: how many partner cards each component that is NOT yet generic carries (name -> max partners). The Python side
#: of the boot plan, the tier codes, placement, tier map, layer slots, exchange geometry, peer runtime, board, swap cascade and
#: instruments is generic for N partners; a world beyond the smallest limit here stops by name with this list. Raise (or drop) an
#: entry in the commit that makes its component generic -- the guard then follows by itself.
PEER_LIMITS = {
    # formhp-v100-1106 S5 C++ (commits 3f3db60eb + 1e39f3196, part A): classify rows, batched swap plan, decode exchange kernels, peer
    # order and decode graph carry N <= 6 partners (two partners byte-identical)
    "tier codes TIER_PEER1/2 + TIER_CPU=3 in the C++/CUDA kernels (formhp_classify_kernel NT rows, formhp_pfcpp, csrc/formhp_plan.cpp, "
    "formhp_pf_common.h, formhp_xchg_kernels.cu; Python: formhp_placement.peer_tier = 1, 2, 4, 5, ...)": 6,
    "decode exchange kernels (formhp_csrc/formhp_xchg_kernels.cu peer_win[], host_part_*_off[]; formhp_window_launch.py)": 6,
    "peer order (formhp_peer_order.py: one credit per seat)": 6,
    "decode graph (formhp_graph_ops seats)": 6,
    # the owner code of seat s is 2 + s (formhp_zc.owner_of_seat) for every seat; a seat beyond formhp_zc.ZC_OWNER_SEATS (the 3080s) is
    # never READY for a zero-copy share (named once) -- the V100 seats take no ZC / CPU-tier share by design, never a wrong owner
    "zero-copy owner codes (formhp_zc.owner_of_seat; shares only for seats < ZC_OWNER_SEATS)": 6,
}
#: the partners every component carries (the smallest limit): host + up to MAX_PEERS partners, TP and external together
MAX_PEERS = min(PEER_LIMITS.values())
#: the TP peers of the rig's plan (the two 3080s: ``--tp-size 3``); external partners (the V100s) join on top of the TP world
PLANNED_PEERS = 2
#: what a world beyond MAX_PEERS partners still needs, named in the refusal
GAPS = tuple(k for k, v in PEER_LIMITS.items() if v <= MAX_PEERS)


#: formhp-v100-1106: partner processes OUTSIDE the TP group (no NCCL, no scheduler; the V100 peers on driver 580): how many, and how
#: long the host waits for them to join the detach board
EXTERNAL_PEERS_ENV = "FLLIPER_FORMHP_EXTERNAL_PEERS"
EXTERNAL_JOIN_ENV = "FLLIPER_FORMHP_EXTERNAL_JOIN_S"


def external_peers(env: Optional[Mapping[str, str]] = None) -> int:
    """The number of external partner processes of this boot (0 = the TP world only, the v2 boot)."""
    e = os.environ if env is None else env
    raw = str(e.get(EXTERNAL_PEERS_ENV, "") or "").strip()
    if not raw:
        return 0
    n = int(raw)
    if n < 0:
        raise ValueError(f"{EXTERNAL_PEERS_ENV}={raw}: must be >= 0")
    return n


def external_join_timeout_s(env: Optional[Mapping[str, str]] = None) -> float:
    e = os.environ if env is None else env
    return max(1.0, float(str(e.get(EXTERNAL_JOIN_ENV, "") or "300")))


def total_world(tp_world: int, env: Optional[Mapping[str, str]] = None) -> int:
    """Host + every partner: the TP world + the external partners (the exchange geometry's and the board's world)."""
    return int(tp_world) + external_peers(env)


def peer_ranks(world: int) -> Tuple[int, ...]:
    """The peer ranks of a world of ``world`` ranks: 1 .. world - 1 (rank order = seat order)."""
    w = int(world)
    if w < 2:
        raise ValueError(f"a Form B world needs a host and at least one peer, got world={w}")
    return tuple(range(1, w))


def role_of(rank: int) -> str:
    """'host' for rank 0, 'peer<rank>' for a peer (the v2 roles peer1 / peer2 for ranks 1 / 2)."""
    r = int(rank)
    if r < 0:
        raise ValueError(f"rank {r}")
    return "host" if r == HOST_RANK else f"peer{r}"


def rank_of_role(role: str) -> int:
    """The inverse of ``role_of``; ValueError for anything else."""
    if role == "host":
        return HOST_RANK
    if isinstance(role, str) and role.startswith("peer") and role[4:].isdigit() and int(role[4:]) >= 1:
        return int(role[4:])
    raise ValueError(f"{role!r} is not a Form B role")


def is_peer_role(role: str) -> bool:
    try:
        return rank_of_role(role) != HOST_RANK
    except ValueError:
        return False


def world_of(group: Any, default: int = 1 + PLANNED_PEERS) -> int:
    """The world of a TP group (its ``world_size``), the planned world without one."""
    try:
        return int(getattr(group, "world_size"))
    except Exception:  # noqa: BLE001 -- a stub group in tests
        return int(default)


def check_planned(world: int) -> str:
    """'' when a world of ``world`` ranks (host + every partner, TP and external) is covered by every component, else the named gap
    (callers raise it): the components whose ``PEER_LIMITS`` entry is below the partner count."""
    n = int(world) - 1
    short = [k for k, v in PEER_LIMITS.items() if n > int(v)]
    if not short:
        return ""
    return (f"Form B world of {int(world)} ranks = {n} peers; the plan covers {min(PEER_LIMITS[k] for k in short)} (formhp-npeer-1104 / "
            f"formhp-v100-1106: topology, exchange geometry, tier codes, placement, tier map, layer slots, peer runtime, boot plan, swap "
            f"cascade, instruments, detach board, decode exchange kernels -- each up to its limit). Limited: " + "; ".join(short))


def planned_world() -> int:
    """The world the plan is built for: the host + PLANNED_PEERS."""
    return 1 + PLANNED_PEERS


def check_world(world: int) -> str:
    """formhp-npeer-1104 (review: the ``tp_size != 3`` literal of formhp_prepare_process): '' when ``world`` is exactly the planned world (the
    plan's three-card tuples need all of it), else the named reason -- more peers: ``check_planned``'s gap list; fewer: the three-card plan."""
    w = int(world)
    if w == planned_world():
        # formhp-v100-1106: the external partners count against the components' limits too (host + TP peers + external peers)
        return check_planned(total_world(w)) if external_peers() else ""
    if w > planned_world():
        return check_planned(w)
    return (f"Form B world of {w} ranks: the plan is built for {planned_world()} (host + {PLANNED_PEERS} peers; BootInputs per-card tuples, "
            f"tier codes) -- --tp-size {planned_world()}")


# ---------------------------------------------------------------------------------------------------------------------
# formhp-v100-1106 (S5): what each partner card IS -- the data the placement weighs unequal partners by
# ---------------------------------------------------------------------------------------------------------------------
#: kernel kinds a partner card runs its expert pass with (the 3080s: Marlin W4A16 bf16; a V100: 1Cat-vLLM's sm70 NVFP4 MoE in fp16)
KERNEL_MARLIN = "marlin"
KERNEL_SM70_NVFP4_FP16 = "sm70_nvfp4_fp16"
#: the env knob that describes the partners (unset = every seat is the reference card: the v2 behaviour, bit for bit)
PEER_CARDS_ENV = "FLLIPER_FORMHP_PEER_CARDS"
#: kill switch of the weighting (default ON): 0 = every card counts as the reference
PEER_CARD_WEIGHTS_ENV = "FLLIPER_FORMHP_PEER_CARD_WEIGHTS"


@dataclass(frozen=True)
class PeerCard:
    """One partner card's properties (seat order = ascending rank = the exchange's summing order).

    ``compute_gbs``: the measured expert-pass rate of the card (GB/s of expert weights per second its kernel reaches);
    ``link_gbs``: the measured host <-> card link rate (GB/s, BAR1 put). 0 = unknown -- counted as EQUAL to every other card
    (Basalt ``TierRoom.gbps``' rule: "0: unknown, counted as equal"), so a boot without measurements keeps the v2 behaviour.
    ``prefill`` (a REQUIRED field of every described card): the card takes prefill rows.
    False = a slow-link card (the V100 at Gen3 x4, ~3.3 GB/s) serves decode only, takes NO prefill rows and is dealt only the
    COLDEST experts of each layer (``cold_seats`` -> ``deal_placement(cold_tiers=...)``); the prefill path must compute its
    experts elsewhere in a prefill window (a consumer of ``prefill_seats`` / ``cold_seats``).
    ``compute_x`` / ``link_x``: explicit multipliers of the reference card's per-expert / fixed per-request time (e.g. from a
    measured per-layer time against the 3080's at the same rows); 0 = derive them from ``compute_gbs`` / ``link_gbs``.
    ``kernel`` / ``act_dtype`` name its expert pass (the exchange wire stays bf16 rows / the geometry's partial dtype -- a fp16
    card converts on its own side)."""

    kernel: str = KERNEL_MARLIN
    act_dtype: str = "bf16"
    compute_gbs: float = 0.0
    link_gbs: float = 0.0
    prefill: bool = True
    name: str = ""
    compute_x: float = 0.0
    link_x: float = 0.0
    #: formhp-v100-1106: the card's expert pass can take swaps (the cascade's moves land in its arena). False =
    #: its experts stay where the boot placed them (the V100s of the first N=4 boot): the cascade plans no move from or to it
    #: (``expert_heat_migration.STATIC_CLASS``). The feature is missing on that card, nothing is switched off.
    swaps: bool = True
    #: formhp-v100-1106 (V100 peer v1): the card serves pdconc lane D (False: the host runs one lane -- no lane D
    #: work may go to a seat that does not serve it) and PULLED prefill partials (False: it pushes its partials into the host window;
    #: ``flags.pull_partials`` of its handshake is false)
    lane_d: bool = True
    pull: bool = True
    #: formhp-v100-1106 S5c: the card's VRAM total in MiB for the boot plan (BootInputs budget) -- REQUIRED for an external partner
    #: (it has no TP rank whose NVML total the plan gathers); 0 = a TP card (its budget comes from the gather)
    vram_mib: int = 0
    #: the external partner's PCI BDF (as its own driver sees it; the join log names it)
    bdf: str = ""
    #: formhp-pfcompact-1106 FORMHP-PFCOMPACT: "compact" = in a prefill window this card gets only the rows whose top-k hit ITS experts
    #: (layers/moe/formhp_prefill_compact.py); "full" = the whole chunk; "" = by link (compact below SLOW_LINK_GBS, the x4 V100)
    prefill_rows: str = ""
    #: FORMHP-PEER-LINK: ``link_gbs`` is what THIS start measured (entrypoints/foreign_rank_links), not the profile's number
    link_measured: bool = False

    def __post_init__(self) -> None:
        if not (float(self.compute_gbs) >= 0.0 and float(self.link_gbs) >= 0.0):
            raise ValueError(f"PeerCard {self.name or self.kernel}: rates must be >= 0 (0 = unknown), got compute "
                             f"{self.compute_gbs} link {self.link_gbs}")
        if not (float(self.compute_x) >= 0.0 and float(self.link_x) >= 0.0):
            raise ValueError(f"PeerCard {self.name or self.kernel}: compute_x / link_x must be >= 0 (0 = from the rates)")
        if self.act_dtype not in ("bf16", "fp16", "fp32"):
            raise ValueError(f"PeerCard {self.name or self.kernel}: act_dtype {self.act_dtype!r} is not bf16 / fp16 / fp32")

    def describe(self) -> str:
        c = f"{self.compute_gbs:.4g}" if self.compute_gbs > 0 else "?"
        k = f"{self.link_gbs:.4g}" if self.link_gbs > 0 else "?"
        return (f"{self.name or 'card'}[{self.kernel}/{self.act_dtype} compute={c}GB/s link={k}GB/s{' measured' if self.link_measured else ''} "
                f"prefill={'yes' if self.prefill else 'no'}]")


#: the v2 partner: a 3080 (Marlin, bf16, unmeasured = the reference every other card is relative to)
REFERENCE_CARD = PeerCard(name="rtx3080")


def reference_cards(n_peers: int) -> Tuple[PeerCard, ...]:
    return tuple(REFERENCE_CARD for _ in range(int(n_peers)))


def _relative(vals: Sequence[float]) -> Tuple[float, ...]:
    """Each rate relative to the fastest (1.0 = the fastest). Any unknown (0) rate -> every card 1.0 (equal): a partial
    measurement must not make the measured cards look slower than the unmeasured ones."""
    v = [float(x) for x in vals]
    if not v or any(x <= 0.0 for x in v):
        return tuple(1.0 for _ in v)
    top = max(v)
    return tuple(x / top for x in v)


def _weights_on(env: Optional[Mapping[str, str]] = None) -> bool:
    e = os.environ if env is None else env
    return str(e.get(PEER_CARD_WEIGHTS_ENV, "1")).strip() not in ("0", "false", "off", "no")


def seat_scales(cards: Sequence[PeerCard], env: Optional[Mapping[str, str]] = None) -> Tuple[Tuple[float, float], ...]:
    """Per seat ``(compute_scale, fixed_scale)``: the multiplier of the reference per-expert cost (1 / relative compute rate)
    and of the reference fixed per-request cost (1 / relative link rate: the fixed part is the BAR1 put, the flag latency and
    the partial's way back). Equal cards -> all (1.0, 1.0) exactly -- the v2 window model unchanged."""
    n = len(cards)
    if not _weights_on(env):
        return tuple((1.0, 1.0) for _ in range(n))
    rc = _relative([c.compute_gbs for c in cards])
    rl = _relative([c.link_gbs for c in cards])
    return tuple((float(c.compute_x) if c.compute_x > 0 else 1.0 / a, float(c.link_x) if c.link_x > 0 else 1.0 / b)
                 for c, a, b in zip(cards, rc, rl))


def peer_cost_scale(cards: Sequence[PeerCard], env: Optional[Mapping[str, str]] = None) -> Tuple[float, ...]:
    """Per seat the weight of one unit of HEAT on that card for the placement's balance (``balance_peer_block``'s
    ``peer_cost``): compute_scale x fixed_scale. [F] A lookup on a card costs its expert pass AND makes the layer window wait
    for that card's link; both slow the critical path the host waits on, so a slow-link card (the V100 at Gen3 x4) is dealt
    the COLD end of the peer block, a slow-kernel card less heat. Equal cards: all 1.0 (the v2 deal)."""
    return tuple(a * b for a, b in seat_scales(cards, env))


# ---------------------------------------------------------------------------------------------------------------------------
# formhp-classcost-lookup-1107: THE ONE SOURCE of the partner rank (5090 > 3080 pool > V100 x16 > V100 x4 > CPU): the card's static link rate
# ---------------------------------------------------------------------------------------------------------------------------
def tier_rank_keys(link_gbs: Mapping[int, float]) -> Dict[int, float]:
    """``{partner tier: 1 / its static lane link rate (GB/s)}`` -- smaller = faster. THE order of the partner tiers, FIXED by the measured link rate of the
    seat (``executor.peer_link_gbs``), never by a cost fit (230v7c / 230v7e: the class model priced the V100 below the 3080 and pushed hot experts onto it).
    The displacement ladder (``formhp_swap_cascade._ladder_rank``: ``1 / peer_link_gbs[tier]``) and the class cost model (:func:`class_rank_keys`) read the
    same number. A tier without a positive rate is absent (no order to read: the caller names it). Equal keys = one pool."""
    return {int(t): 1.0 / float(g) for t, g in link_gbs.items() if float(g or 0.0) > 0.0}


def partner_speed_ranks(cards: Sequence["PeerCard"], static_seats: Sequence[int] = (), tol: float = SAME_LINK) -> Tuple[int, ...]:
    """formhp-peertier-1110: the speed rank of every partner SEAT (0 = fastest), from the cards' link rates -- the same key as :func:`tier_rank_keys` (1 / link GB/s, smaller =
    faster), dense, seats within the relative ``tol`` (:data:`SAME_LINK`) one rank (3080a = 3080b). Only the swapping seats (not in ``static_seats``) are
    ranked; a swapping seat without a positive rate (counted as equal, :class:`PeerCard`) makes every seat rank 0 -- no order is read from a name. Input of
    ``expert_heat_migration.tier_class_table(ranks=...)``."""
    from flliper.srt.layers.moe.expert_heat_migration import dense_ranks

    static = {int(s) for s in static_seats}
    live = [i for i in range(len(cards)) if i not in static]
    keys = [(1.0 / float(cards[i].link_gbs)) if float(getattr(cards[i], "link_gbs", 0.0) or 0.0) > 0.0 else 0.0 for i in live]
    rk = dense_ranks(keys, tol)
    out = [0] * len(cards)
    for i, r in zip(live, rk):
        out[i] = int(r)
    return tuple(out)


def class_rank_keys(cards: Sequence[PeerCard], names: Sequence[str]) -> Dict[str, float]:
    """``{card class name: 1 / its link rate (GB/s)}`` for the partner ``cards`` (``names[i]`` = the class of ``cards[i]``, ``formhp_tier_cost.card_class``)
    -- the SAME key as :func:`tier_rank_keys`, per class (the mean of its seats). Smaller = faster. A class whose seats have no positive link rate is absent
    (the callers then fall back to the class NAME as a tie-breaker only: ``formhp_class_cost.speed_rank``). ``compute_gbs`` only breaks a tie of equal link
    rates (a fraction of a percent of the key). Generic: no card names."""
    by: Dict[str, List[float]] = {}
    for c, n in zip(cards, names):
        link = float(getattr(c, "link_gbs", 0.0) or 0.0)
        by.setdefault(str(n), []).append(link)
    out: Dict[str, float] = {}
    comp = {str(n): float(getattr(c, "compute_gbs", 0.0) or 0.0) for c, n in zip(cards, names)}
    for n, ls in by.items():
        if ls and all(v > 0.0 for v in ls):
            out[n] = 1.0 / (sum(ls) / len(ls)) * (1.0 + (1e-6 / max(comp.get(n, 0.0), 1.0) if comp.get(n, 0.0) > 0.0 else 0.0))
    return out


def prefill_seats(cards: Sequence[PeerCard]) -> Tuple[int, ...]:
    """The seats that take prefill rows."""
    return tuple(s for s, c in enumerate(cards) if c.prefill)


def prefill_mirrors(cards: Sequence[PeerCard]) -> Dict[int, Tuple[int, ...]]:
    """formhp-v100-1106 S5d (decision: PREFILL MIRROR): {holder seat: (mirrored seats)} -- every seat WITHOUT prefill rows
    (the x4 V100) is mirrored by the nearest PRECEDING prefill seat of the same kernel kind (the x16 V100): the holder keeps a copy of
    its experts and computes them in PREFILL windows; in decode each card computes its own tier. {} = no such seat (the v2 boot)."""
    out: Dict[int, List[int]] = {}
    for s, c in enumerate(cards):
        if c.prefill:
            continue
        h = next((p for p in range(s - 1, -1, -1) if cards[p].prefill and cards[p].kernel == c.kernel), None)
        if h is None:
            raise ValueError(f"{PEER_CARDS_ENV}: seat {s} ({c.name or c.kernel}) takes no prefill rows and no preceding prefill seat with "
                             f"kernel {c.kernel!r} can mirror it")
        out.setdefault(h, []).append(s)
    return {h: tuple(v) for h, v in out.items()}


def static_seats(cards: Sequence[PeerCard]) -> Tuple[int, ...]:
    """The seats whose card takes no swaps (``PeerCard.swaps`` False)."""
    return tuple(s for s, c in enumerate(cards) if not c.swaps)


def cold_seats(cards: Sequence[PeerCard]) -> Tuple[int, ...]:
    """The seats dealt the coldest experts of every layer: WITHOUT prefill rows (decode only) or with COMPACT prefill rows (the x4
    V100 either way -- formhp-pfcompact-1106: a compact seat pays its link only for its hit rows, so it must hold the coldest)."""
    from flliper.srt.layers.moe.formhp_prefill_compact import seat_prefill_rows

    return tuple(s for s, c in enumerate(cards) if not c.prefill or seat_prefill_rows(s, c) == "compact")


def parse_peer_cards(text: str, n_peers: int) -> Tuple[PeerCard, ...]:
    """``FLLIPER_FORMHP_PEER_CARDS``: one entry per seat, ';'-separated, each ``key=value`` pairs joined by ',' -- keys
    ``name kernel dtype compute link prefill swaps lane_d pull compute_x link_x``; ``prefill`` is REQUIRED in every non-empty entry. The first
    N=4 boot (06.11.): ``name=3080a,link=<L3080>,prefill=1;name=3080b,link=<L3080>,prefill=1;name=v100a,kernel=sm70_nvfp4_fp16,
    dtype=fp16,link=11.1,prefill=1;name=v100b,kernel=sm70_nvfp4_fp16,dtype=fp16,link=3.3,prefill=0`` (<L3080> = the measured
    5090 -> 3080 put rate; + compute / compute_x once the V100 kernel is measured against the 3080 at the same rows; a rate
    left 0 on any card makes that rate count equal on all of them). A seat without
    an entry, or an empty entry, is the reference card. More entries than seats refuse by name (a typo must not shift seats)."""
    n = int(n_peers)
    raw = [x.strip() for x in str(text or "").split(";")] if str(text or "").strip() else []
    if len(raw) > n:
        raise ValueError(f"{PEER_CARDS_ENV}: {len(raw)} entries for {n} partner seats")
    out = []
    for seat in range(n):
        item = raw[seat] if seat < len(raw) else ""
        kw: dict = {}
        for part in (p.strip() for p in item.split(",") if p.strip()):
            if "=" not in part:
                raise ValueError(f"{PEER_CARDS_ENV}: seat {seat} entry {part!r} is not key=value")
            k, v = (x.strip() for x in part.split("=", 1))
            if k == "name":
                kw["name"] = v
            elif k == "kernel":
                kw["kernel"] = v
            elif k == "dtype":
                kw["act_dtype"] = v
            elif k == "compute":
                kw["compute_gbs"] = float(v)
            elif k == "link":
                kw["link_gbs"] = float(v)
            elif k == "prefill":
                kw["prefill"] = v.lower() not in ("0", "false", "no", "off")
            elif k == "swaps":
                kw["swaps"] = v.lower() not in ("0", "false", "no", "off")
            elif k == "lane_d":
                kw["lane_d"] = v.lower() not in ("0", "false", "no", "off")
            elif k == "pull":
                kw["pull"] = v.lower() not in ("0", "false", "no", "off")
            elif k == "vram":
                kw["vram_mib"] = int(v)
            elif k == "bdf":
                kw["bdf"] = v
            elif k == "rows":
                if v not in ("compact", "full"):
                    raise ValueError(f"{PEER_CARDS_ENV}: seat {seat} rows={v!r} is not compact / full")
                kw["prefill_rows"] = v
            elif k == "compute_x":
                kw["compute_x"] = float(v)
            elif k == "link_x":
                kw["link_x"] = float(v)
            else:
                raise ValueError(f"{PEER_CARDS_ENV}: seat {seat} unknown key {k!r}")
        if kw and "prefill" not in kw:
            raise ValueError(f"{PEER_CARDS_ENV}: seat {seat} ({kw.get('name', '?')}) names no prefill=0|1 -- the prefill "
                             "participation is a required field of every described card")
        out.append(PeerCard(**kw) if kw else REFERENCE_CARD)
    return tuple(out)


_PF2_X4_SAID: list = []


def pf2_x4_prefill_on(env: Optional[Mapping[str, str]] = None) -> bool:
    """``FLLIPER_FORMHP_PF2_X4_PREFILL`` (default ON, formhp-pf2-1107): the slow-link external card takes prefill rows too."""
    e = os.environ if env is None else env
    return str(e.get("FLLIPER_FORMHP_PF2_X4_PREFILL", "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def pf2_x4_prefill(cards: Sequence[PeerCard]) -> Tuple[PeerCard, ...]:
    """formhp-pf2-1107 (plan 5k, PF2): in the prefill ALL cards compute at once -- also the slow-link V100 (the x4: ``prefill=0``, a "lazy seat" whose
    experts the S5d mirror or the CPU computed in prefill windows). A card of the external kind (sm70 kernel, a BDF) without prefill rows and with
    a known link below ``SLOW_LINK_GBS`` takes them COMPACT: only the rows whose top-k hit its experts cross its link (3.3 GB/s), i.e. its share
    follows its class cost -- it holds the coldest experts (``cold_seats``), so it gets the fewest rows and computes them in parallel to the others.
    The card string is otherwise as written (compute / link / name); nothing else changes."""
    from flliper.srt.layers.moe.formhp_prefill_compact import SLOW_LINK_GBS

    out = []
    for c in cards:
        if (not c.prefill and c.kernel != KERNEL_MARLIN and c.bdf and 0.0 < float(c.link_gbs) < SLOW_LINK_GBS):
            c = dataclasses.replace(c, prefill=True, pull=False, prefill_rows="compact")
            if not _PF2_X4_SAID:
                _PF2_X4_SAID.append(1)
                logging.getLogger(__name__).info(
                    "FORMHP-PF2 x4 prefill ON: card %s (link %.1f GB/s < %.1f) takes prefill rows COMPACT (only the rows whose top-k hit its experts; its "
                    "class cost = the coldest experts, the fewest rows) -- all cards compute in the prefill pipeline; FLLIPER_FORMHP_PF2_X4_PREFILL=0 = "
                    "the card string as written (decode-only seat, mirrored)", c.name or c.bdf, float(c.link_gbs), SLOW_LINK_GBS)
        out.append(c)
    return tuple(out)


def peer_cards_from_env(n_peers: int, env: Optional[Mapping[str, str]] = None) -> Tuple[PeerCard, ...]:
    e = os.environ if env is None else env
    cards = measured_links(parse_peer_cards(str(e.get(PEER_CARDS_ENV, "") or ""), n_peers), e)
    return pf2_x4_prefill(cards) if pf2_x4_prefill_on(e) else cards  # formhp-pf2-1107


def measured_links(cards: Sequence[PeerCard], env: Optional[Mapping[str, str]] = None) -> Tuple[PeerCard, ...]:
    """FORMHP-PEER-LINK: the link rates this start measured (``FLLIPER_FORMHP_PEER_LINKS``, the launcher's: every rank inherits the same text) over the profile's ``link=``, card by PCI address."""
    from flliper.srt.entrypoints.foreign_rank_links import ENV_LINKS, parse_links

    e = os.environ if env is None else env
    links = parse_links(str(e.get(ENV_LINKS, "") or ""))
    if not links:
        return tuple(cards)
    return tuple(dataclasses.replace(c, link_gbs=links[c.bdf.lower()], link_measured=True) if c.bdf.lower() in links else c for c in cards)


#: LA13B (boot 7ed743a318_1115_094359: ranks 3/4 came up as ``[v100rank`` / ``formhp_v100_peer.serve_rank`` because their
#: FLLIPER_FOREIGN_RANKS specs carry no ``mode`` and ``resolve_mode`` made every rank outside the (3-rank) TP world an external board peer): a spec WITHOUT an explicit mode (absent / "auto") is a world
#: MEMBER (the real run_scheduler_process of the rank, card profile sm70) -- default ON, ``FLLIPER_FORMHP_V100_AS_RANK=0`` = the old external-peer form (bisect only). An explicit "peer" stays a peer.
V100_AS_RANK_ENV = "FLLIPER_FORMHP_V100_AS_RANK"


def v100_as_rank_on(env: Optional[Mapping[str, str]] = None) -> bool:
    e = os.environ if env is None else env
    return str(e.get(V100_AS_RANK_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def promote_specs(specs: Any, env: Optional[Mapping[str, str]] = None) -> Any:
    """The ``FLLIPER_FOREIGN_RANKS`` list as the launch sees it: every dict spec with no explicit mode (absent / "auto") becomes ``"mode": "scheduler"`` and, when it names no interpreter, gets the one
    of the V100 cards' environment (``formhp_v100_home.python``); a spec with an explicit mode, a non-dict item and the whole list with the switch off are returned as they were.
    Pure: a new list, the input untouched."""
    if not isinstance(specs, list) or not v100_as_rank_on(env):
        return specs
    from flliper.srt import formhp_v100_home

    sched = formhp_v100_home.python(env)
    out = []
    for x in specs:
        if isinstance(x, dict) and x.get("mode") in (None, "", "auto"):
            y = dict(x)
            y["mode"] = "scheduler"
            y["python"] = str(y.get("python") or "") or sched
            out.append(y)
        else:
            out.append(x)
    return out


def world_member_count(env: Optional[Mapping[str, str]] = None) -> int:
    """How many ranks of the world are V100-kind world members (``FLLIPER_FOREIGN_RANKS`` entries with ``"mode": "scheduler"``); 0 = the world as before."""
    import json

    e = os.environ if env is None else env
    raw = str(e.get("FLLIPER_FOREIGN_RANKS", "") or "").strip()
    if not raw:
        return 0
    try:
        specs = json.loads(raw)
    except ValueError:
        return 0   # the launch names the malformed variable (foreign_rank.parse_specs); the planner sees "no members"
    specs = promote_specs(specs, e)
    return sum(1 for x in specs if isinstance(x, dict) and x.get("mode") == "scheduler")


def world_member_cards(n_host_ranks: int, env: Optional[Mapping[str, str]] = None, need_vram: bool = True) -> Tuple[PeerCard, ...]:
    """formhp-einecode 13.11. (V100 as rank-WORLD members, not external partners): the partner cards of the ranks named in ``FLLIPER_FOREIGN_RANKS`` with ``"mode": "scheduler"``. They are
    TP-world ranks whose card is NOT in this host's NVML (the V100 behind the second driver), so the launcher's card inventory (host cards only) lacks them while the rank world has them: the launcher
    plans over the host cards PLUS these. Their ranks must continue the world directly after the host's (``n_host_ranks``); the card of rank ``r`` is partner seat ``r - 1`` of
    ``FLLIPER_FORMHP_PEER_CARDS`` and must name its ``vram`` (the budget of the rank) -- ``need_vram=False`` (formhp-einecode LA10: the RANK side, ``formhp_construct`` boot plan) drops that demand:
    a member is a TP-world rank whose NVML total and reserve arrive in the plan's own gather (``_card_total_mib`` of every rank), so ``vram=`` is only the LAUNCHER's number for ``--rank-gpu-memory-mib``
    (the launcher has no NVML of the card behind the second driver). ``()`` when no spec asks for it (the world as before). ValueError by name otherwise."""
    import json

    e = os.environ if env is None else env
    raw = str(e.get("FLLIPER_FOREIGN_RANKS", "") or "").strip()
    if not raw:
        return ()
    try:
        specs = json.loads(raw)
    except ValueError as exc:
        raise ValueError(f"FLLIPER_FOREIGN_RANKS is not JSON: {exc}") from exc
    specs = promote_specs(specs, e)
    ranks = sorted(int(x["tp_rank"]) for x in specs if isinstance(x, dict) and x.get("mode") == "scheduler")
    if not ranks:
        return ()
    want = list(range(int(n_host_ranks), int(n_host_ranks) + len(ranks)))
    if ranks != want:
        raise ValueError(f"FLLIPER_FOREIGN_RANKS: world-member ranks {ranks} must continue the world directly after the {n_host_ranks} host rank(s): {want}")
    cards = peer_cards_from_env(int(n_host_ranks) - 1 + len(ranks), e)[int(n_host_ranks) - 1:]
    bad = [int(n_host_ranks) + i for i, c in enumerate(cards) if int(c.vram_mib) <= 0]
    if bad and need_vram:
        raise ValueError(f"{PEER_CARDS_ENV}: world-member ranks {bad} name no vram=<MiB> (the launcher's --rank-gpu-memory-mib has no NVML total for them)")
    return cards


def member_ranks(world: int, env: Optional[Mapping[str, str]] = None) -> Tuple[int, ...]:
    """formhp-einecode LA10 (plan E11): the ranks of a world of ``world`` ranks that are V100 WORLD MEMBERS -- the LAST ``world_member_count()`` ranks (``world_member_cards`` demands that the
    members continue the world directly after the host ranks). ``()`` when no ``FLLIPER_FOREIGN_RANKS`` entry asks for it: the world as before, every function below answers as it did."""
    n = world_member_count(env)
    w = int(world)
    if n <= 0:
        return ()
    if n >= w:
        raise ValueError(f"{n} world members in a world of {w} ranks: the host (rank {HOST_RANK}) is no member")
    return tuple(range(w - n, w))


def bar1_peer_ranks(world: int, env: Optional[Mapping[str, str]] = None) -> Tuple[int, ...]:
    """formhp-einecode LA10 (plan E11): the peers that take the BAR1-over-dma-buf routes and the born-arena swap lanes (the 3080s) -- every peer except the world members. A V100 (driver 580) can neither export a VMM allocation as a dma-buf nor be mapped that way, so it takes no part as a PEER of those collectives (it
    still calls them: every collective keeps one sequence on every rank). Without members this is ``peer_ranks(world)``."""
    skip = set(member_ranks(world, env))
    return tuple(r for r in peer_ranks(world) if r not in skip)


def external_cards(n_tp_peers: int, env: Optional[Mapping[str, str]] = None) -> Tuple[PeerCard, ...]:
    """formhp-v100-1106 S5c: the cards of the external partners (``FLLIPER_FORMHP_EXTERNAL_PEERS``), seats after the TP peers. Each
    must name its ``vram`` (MiB) -- ValueError by name otherwise."""
    n = external_peers(env)
    if not n:
        return ()
    cards = peer_cards_from_env(int(n_tp_peers) + n, env)[int(n_tp_peers):]
    bad = [int(n_tp_peers) + i for i, c in enumerate(cards) if int(c.vram_mib) <= 0]
    if bad:
        raise ValueError(f"{PEER_CARDS_ENV}: external partner seats {bad} name no vram=<MiB> (the boot plan has no NVML total for them)")
    return cards


def cards_line(cards: Sequence[PeerCard], env: Optional[Mapping[str, str]] = None) -> str:
    """The FORMHP-PEER-CARDS line body: every seat's card and the scales the placement uses (the feature names its effect)."""
    sc = seat_scales(cards, env)
    pc = peer_cost_scale(cards, env)
    on = _weights_on(env)
    return (f"seats={len(cards)} weights={'on' if on else 'off'} "
            + " ".join(f"seat{s}={c.describe()} compute_x={a:.3f} fixed_x={b:.3f} heat_cost_x={w:.3f}"
                       for s, (c, (a, b), w) in enumerate(zip(cards, sc, pc)))
            + f" prefill_seats={list(prefill_seats(cards))} cold_seats={list(cold_seats(cards))}"
            + f" static_seats={list(static_seats(cards))}"
            + f" no_lane_d={[s for s, c in enumerate(cards) if not c.lane_d]} push_only={[s for s, c in enumerate(cards) if not c.pull]}")
