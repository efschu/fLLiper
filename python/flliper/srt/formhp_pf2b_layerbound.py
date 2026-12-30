# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-layerbound-1121 (2): the placement of a LAYER-BOUND PF2b episode as plain arithmetic.

The PF2b (16.11. / 21.11.): every card computes its block of layers ALONE -- the dense of the block and
the MoE of these layers. For that the experts of ITS layers lie on the card,
the card loads / streams to itself, and room comes from the coldest experts it does not need;
experts already on the stage card are used in place, foreign ones are fetched card -> card ("fremde per P2P holen"), nothing moves
through the CPU that has a card source.

Where the decode leaves things (plan of the running boot, 21.11.): 512 experts x 48 layers, placed BY HEAT over all cards -- per LAYER the 5090 holds
~112, a 3080 ~138, the V100s ~86 / ~37 (together exactly 512: every expert is on a card, the CPU tier is empty). So the experts of ONE layer are spread
over all cards, and a card that is to compute a layer alone needs the ~3/4 of that layer it does not hold.

:func:`plan_episode` answers, for a stage split, WHAT that costs -- per card:

* ``keep``    experts of its layers that are resident already (used in place);
* ``fetch``   foreign experts of its layers brought here ONCE for the episode, hottest first, as many as its room takes (the episode pool);
* ``stream``  the rest of its layers, not kept: streamed per pass;
* ``leave``   its residents of OTHER layers that their stage card fetched (the row is free after the copy);
* ``stay``    its residents of other layers that stay (a stream source of their stage card, or simply left where room allows);
* ``drop``    its residents that had to go without a taker (coldest first).

THE PATH of a fetched / streamed expert:
card -> card (``p2p``) when the source card holds it AND computes in the
same expert format as the stage card (5090 <-> 3080: Marlin); host -> device (``h2d``) from the form copy in the stage card's own format in every
other case -- across formats (Marlin <-> the V100's), when the source gave the row up, or when the expert is on the CPU tier. That is how the heat
exchange loads every expert today (formhp_bufswap_exec: each card copies from the shared form rings).

No device, no torch: numpy over the tier table and the heat. The numbers are the price list the switch-over (place at the begin, put back at the end)
is measured against. Executing the plan is not here.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

MARK = "FORMHP-PF2B-LAYERBOUND"


@dataclasses.dataclass(frozen=True)
class CardPlan:
    card: str
    tier: int
    layers: Tuple[int, ...]
    rows: int                 # expert rows the card has (its residents now + ``extra_rows``)
    fixed_rows: int           # rows the block's dense weights + the stage transients take (ceil of their MiB)
    keep: np.ndarray          # [n, 2] (layer, expert)
    fetch: np.ndarray         # [n, 3] (layer, expert, source tier), hottest first
    stream_p2p: np.ndarray    # [n, 3] (layer, expert, source tier): a card of the same format keeps the row
    stream_h2d: np.ndarray    # [n, 2] (layer, expert): no card of this format holds it during the episode -- the form copy feeds the stream
    fetch_h2d: int            # of ``fetch``: experts that come host -> device (another format's card or the CPU tier holds them)
    leave: np.ndarray         # [n, 2] residents of other layers fetched by their stage card
    stay: np.ndarray          # [n, 2] residents of other layers kept as a stream source
    drop: np.ndarray          # [n, 2] residents given up without a taker (coldest first): host copy needed

    @property
    def used_rows(self) -> int:
        """Rows in use during the episode: kept + fetched + the sources that stay + the fixed part."""
        return int(len(self.keep) + len(self.fetch) + len(self.stay) + self.fixed_rows)

    @property
    def stream(self) -> int:
        return int(len(self.stream_p2p) + len(self.stream_h2d))

    def fetch_by_source(self) -> Dict[int, int]:
        out: Dict[int, int] = {}
        for t in self.fetch[:, 2].tolist() if len(self.fetch) else ():
            out[int(t)] = out.get(int(t), 0) + 1
        return out


@dataclasses.dataclass(frozen=True)
class EpisodePlan:
    cards: Tuple[CardPlan, ...]
    expert_mib: float
    n_layers: int
    n_experts: int

    def card(self, name: str) -> CardPlan:
        for c in self.cards:
            if c.card == name:
                return c
        raise KeyError(name)

    def totals(self) -> Dict[str, float]:
        """The switch-over's price list. ``place`` = experts copied card -> card at the begin; ``back`` = experts to restore at the end (the fetched ones
        return, the dropped ones reload); ``ram`` = host copies the episode needs; ``stream_*`` = experts NOT resident on their stage card (an upper
        bound of a pass's stream: a large chunk routes nearly every expert)."""
        gib = float(self.expert_mib) / 1024.0
        place = sum(len(c.fetch) for c in self.cards)
        place_h2d = sum(int(c.fetch_h2d) for c in self.cards)
        drop = sum(len(c.drop) for c in self.cards)
        p2p = sum(len(c.stream_p2p) for c in self.cards)
        h2d = sum(len(c.stream_h2d) for c in self.cards)
        cells = self.n_layers * self.n_experts
        return {"place": place, "place_gib": place * gib, "place_p2p": place - place_h2d, "place_h2d": place_h2d, "back": place + drop, "back_gib": (place + drop) * gib, "ram": h2d, "ram_gib": h2d * gib,
                "stream_p2p": p2p, "stream_h2d": h2d, "stream_gib": (p2p + h2d) * gib,
                "resident_pct": 100.0 * (cells - p2p - h2d) / max(1, cells)}

    def line(self, episode: Any = "-") -> str:
        t = self.totals()
        per = " ".join(f"{c.card}[L={len(c.layers)} keep={len(c.keep)} fetch={len(c.fetch)}({c.fetch_h2d} h2d) p2p={len(c.stream_p2p)} h2d={len(c.stream_h2d)} "
                       f"leave={len(c.leave)} stay={len(c.stay)} drop={len(c.drop)} rows={c.used_rows}/{c.rows}]" for c in self.cards)
        return (f"{MARK} PLAN episode={episode} place={t['place']:.0f} ({t['place_gib']:.1f} GiB: {t['place_p2p']:.0f} p2p + {t['place_h2d']:.0f} h2d) back={t['back']:.0f} "
                f"({t['back_gib']:.1f} GiB) resident={t['resident_pct']:.1f} % stream_p2p={t['stream_p2p']:.0f} stream_h2d={t['stream_h2d']:.0f} "
                f"({t['stream_gib']:.1f} GiB per pass at most) ram_copies={t['ram']:.0f} ({t['ram_gib']:.1f} GiB) | {per}")


def _segments(stages: Iterable[Any]) -> List[Tuple[str, int, int]]:
    out = []
    for s in stages:
        if isinstance(s, (tuple, list)):
            card, l0, l1 = s[0], s[1], s[2]
        else:
            card, l0, l1 = s.card, s.l0, s.l1
        out.append((str(card), int(l0), int(l1)))
    return out


def _cells(mask: np.ndarray, order: Optional[np.ndarray] = None) -> np.ndarray:
    ll, ee = np.nonzero(mask)
    c = np.stack([ll, ee], axis=1).astype(np.int64) if ll.size else np.zeros((0, 2), np.int64)
    if order is not None and len(c):
        c = c[order]
    return c


def _by_heat(cells: np.ndarray, heat: np.ndarray, *, hottest: bool) -> np.ndarray:
    """``cells`` ordered by heat (hottest or coldest first); ties in (layer, expert) order -- a plan is a function of its inputs, never of a sort's mood."""
    if not len(cells):
        return cells
    h = heat[cells[:, 0], cells[:, 1]]
    key = -h if hottest else h
    return cells[np.lexsort((cells[:, 1], cells[:, 0], key))]


def plan_episode(stages: Iterable[Any], tier_of: Any, heat: Any, tier_of_card: Mapping[str, int], *, cpu_tier: int, expert_mib: float,
                 dense_mib: Optional[Mapping[str, float]] = None, transient_mib: Optional[Mapping[str, float]] = None,
                 extra_rows: Optional[Mapping[str, int]] = None, want_pool: Optional[Mapping[str, int]] = None,
                 format_of_tier: Optional[Mapping[int, str]] = None) -> EpisodePlan:
    """The layer-bound placement of one episode.

    ``stages``: (card, l0, l1) or objects with these fields (several segments per card allowed); together they must cover every layer exactly once.
    ``tier_of`` [L, E]: where each expert is NOW (tier codes; ``cpu_tier`` = host RAM); ``heat`` [L, E]; ``tier_of_card``: the stage cards' tier codes.
    ``dense_mib`` / ``transient_mib`` per card: what the block's dense weights and the stage's transients take out of the card's expert rows;
    ``extra_rows``: expert rows the card has beyond its residents (free / unmapped); ``want_pool``: a cap on the experts fetched per card (None = as
    many as fit -- every fetched expert is one copy at the begin and one at the end, so the cap is the knob the measurement turns);
    ``format_of_tier``: the expert format a tier's card computes in (e.g. ``{0: "marlin", 1: "marlin", 4: "sm70"}``; a tier not named = its own
    format per tier, None = one format for all): card -> card only inside one format."""
    T = np.asarray(tier_of).astype(np.int64)
    H = np.asarray(heat, np.float64)
    if T.ndim != 2 or H.shape != T.shape:
        raise ValueError(f"{MARK}: tier_of {T.shape} and heat {H.shape} must be the same [layers, experts]")
    L, E = (int(x) for x in T.shape)
    segs = _segments(stages)
    owner: Dict[int, str] = {}
    order: List[str] = []
    for card, l0, l1 in segs:
        if not 0 <= l0 < l1 <= L:
            raise ValueError(f"{MARK}: stage {card}[{l0},{l1}) is outside the {L} layers")
        if card not in order:
            order.append(card)
        for l in range(l0, l1):
            if l in owner:
                raise ValueError(f"{MARK}: layer {l} belongs to two stages ({owner[l]} and {card})")
            owner[l] = card
    gap = [l for l in range(L) if l not in owner]
    if gap:
        raise ValueError(f"{MARK}: layer {gap[0]} belongs to no stage ({len(gap)} of {L} layers uncovered) -- a split covers every layer")
    tiers: Dict[str, int] = {}
    for c in order:
        if c not in tier_of_card:
            raise ValueError(f"{MARK}: stage card {c} has no tier code (known: {sorted(tier_of_card)})")
        t = int(tier_of_card[c])
        if t == int(cpu_tier) or t in tiers.values():
            raise ValueError(f"{MARK}: stage card {c} has tier code {t}: the CPU tier's or another stage card's")
        tiers[c] = t
    stage_tier = np.array([tiers[owner[l]] for l in range(L)], np.int64)[:, None].repeat(E, axis=1)
    dm, tm, xr, wp = dict(dense_mib or {}), dict(transient_mib or {}), dict(extra_rows or {}), dict(want_pool or {})
    codes = sorted(set(int(x) for x in np.unique(T).tolist()) | set(tiers.values()))
    fmt_of = {t: ("*" if format_of_tier is None else str(format_of_tier.get(t, f"tier{t}"))) for t in codes}
    fmt_id = {f: i for i, f in enumerate(sorted(set(fmt_of.values())))}
    FMT = np.full(max(codes) + 2, -1, np.int64)
    for t in codes:
        if t >= 0 and t != int(cpu_tier):
            FMT[t] = fmt_id[fmt_of[t]]              # the CPU tier and "nowhere" (-1) have no card format: never a card -> card source
    same = FMT[np.clip(T, -1, None)] == FMT[stage_tier]          # [L, E]: the cell's holder computes in its stage card's format
    same &= (T >= 0) & (T != int(cpu_tier))

    # -- pass 1, per stage card: what it keeps and what it fetches (its room alone decides) ---------------------------------------------------------
    first: Dict[str, Dict[str, Any]] = {}
    fetched = np.zeros((L, E), bool)
    for c in order:
        t = tiers[c]
        here = T == t
        mine = stage_tier == t
        rows = int(here.sum()) + int(xr.get(c, 0))
        fixed = int(math.ceil((float(dm.get(c, 0.0)) + float(tm.get(c, 0.0))) / float(expert_mib) - 1e-9))
        keep = _by_heat(_cells(here & mine), H, hottest=True)
        own_drop = np.zeros((0, 2), np.int64)
        avail = rows - fixed
        if avail < len(keep):                              # the card is too small even for its own residents beside the block's dense: the coldest go
            n = max(0, avail)
            keep, own_drop = keep[:n], _by_heat(keep[n:], H, hottest=False)
        foreign = _by_heat(_cells(mine & ~here), H, hottest=True)
        q = max(0, min(len(foreign), avail - len(keep), int(wp[c]) if c in wp and wp[c] is not None else len(foreign)))
        fetch, rest = foreign[:q], foreign[q:]
        fetched[fetch[:, 0], fetch[:, 1]] = True
        first[c] = {"tier": t, "rows": rows, "fixed": fixed, "keep": keep, "own_drop": own_drop, "fetch": fetch, "rest": rest,
                    "layers": tuple(l for l in range(L) if owner[l] == c)}

    # -- pass 2, per card as a SOURCE: its residents of other layers leave (fetched), stay (stream source) or are dropped (no room) ------------------
    dropped = np.zeros((L, E), bool)
    second: Dict[str, Dict[str, np.ndarray]] = {}
    for c in order:
        t, f = tiers[c], first[c]
        other = (T == t) & (stage_tier != t)
        leave = _cells(other & fetched)
        # what stays where room allows: first the rows a stage card of the SAME format streams from (hottest first), then the rest (another format's
        # stage card can not read them: they only save the reload at the end); what does not fit is given up, the idle ones first
        stay = np.concatenate([_by_heat(_cells(other & ~fetched & same), H, hottest=True), _by_heat(_cells(other & ~fetched & ~same), H, hottest=True)])
        may_stay = max(0, f["rows"] - f["fixed"] - len(f["keep"]) - len(f["fetch"]))
        stay, drop = stay[:may_stay], stay[may_stay:][::-1].copy()
        drop = np.concatenate([drop, f["own_drop"]]) if len(f["own_drop"]) else drop
        if len(drop):
            dropped[drop[:, 0], drop[:, 1]] = True
        second[c] = {"leave": leave, "stay": stay, "drop": drop}

    # -- the stream of every stage card by its source: a card that kept the row (p2p) or the host copy (h2d) ----------------------------------------
    cards: List[CardPlan] = []
    for c in order:
        f, s = first[c], second[c]
        rest = f["rest"]
        if len(f["own_drop"]):
            rest = np.concatenate([rest, f["own_drop"]])
        src = T[rest[:, 0], rest[:, 1]] if len(rest) else np.zeros((0,), np.int64)
        ram = (dropped[rest[:, 0], rest[:, 1]] | ~same[rest[:, 0], rest[:, 1]]) if len(rest) else np.zeros((0,), bool)
        p2p = np.concatenate([rest[~ram], src[~ram][:, None]], axis=1) if len(rest) else np.zeros((0, 3), np.int64)
        fsrc = T[f["fetch"][:, 0], f["fetch"][:, 1]] if len(f["fetch"]) else np.zeros((0,), np.int64)
        cards.append(CardPlan(card=c, tier=f["tier"], layers=f["layers"], rows=f["rows"], fixed_rows=f["fixed"], keep=f["keep"],
                              fetch=np.concatenate([f["fetch"], fsrc[:, None]], axis=1) if len(f["fetch"]) else np.zeros((0, 3), np.int64),
                              stream_p2p=p2p, stream_h2d=rest[ram] if len(rest) else np.zeros((0, 2), np.int64),
                              fetch_h2d=int((~same[f["fetch"][:, 0], f["fetch"][:, 1]]).sum()) if len(f["fetch"]) else 0,
                              leave=s["leave"], stay=s["stay"], drop=s["drop"]))
    return EpisodePlan(cards=tuple(cards), expert_mib=float(expert_mib), n_layers=L, n_experts=E)


def decode_like_tables(slots: Mapping[int, Sequence[int]], n_experts: int, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """A decode placement of the plan's SHAPE for the price list and the tests: ``slots[tier][l]`` experts of layer ``l`` on ``tier``, the hottest on
    the first tier given, the heat a fixed heavy-tailed draw per layer. -> (tier_of [L, E], heat [L, E]). Any expert no tier takes is left on -1."""
    L = len(next(iter(slots.values())))
    rng = np.random.default_rng(seed)
    heat = np.sort(rng.pareto(1.2, size=(L, int(n_experts))), axis=1)[:, ::-1].copy()
    tier_of = np.full((L, int(n_experts)), -1, np.int64)
    for l in range(L):
        a = 0
        for t, per in slots.items():
            n = int(per[l])
            tier_of[l, a: a + n] = int(t)
            a += n
    perm = np.stack([rng.permutation(int(n_experts)) for _ in range(L)])
    return np.take_along_axis(tier_of, np.argsort(perm, axis=1), axis=1), np.take_along_axis(heat, np.argsort(perm, axis=1), axis=1)
