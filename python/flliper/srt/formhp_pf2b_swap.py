"""formhp-pf2b-runner-1108 S1f (part 1): the PLACE SWAP of a stage episode -- which experts a
3080 hands to the 5090 so that the dense weights of its layer range fit, and the episode's owner table.

WHY. A 3080 that runs a stage needs its range's dense weights + transients + staging + state + inboxes (formhp_pf2b_stages.vram: 3.1-4.1 GiB),
but its VRAM is full of experts. It gives its COLDEST experts to the 5090 for the episode -- copied P2P into the room the 5090's own prefill
leaves (4096-row micro-batches need ~4.5 GiB instead of the ~12 GiB the chunk room lends today) -- and receives the dense weights of its range
from the 5090 in the freed slots. Nothing goes over the uplink, nothing turns cold, nothing is reserved outside the prefill;
at the episode's end the experts go back and the owner table flips back.

WHAT. Pure (numpy only): ``plan_swap`` picks, per swapping card, the experts with the fewest selections (the heat table, the same input the
boot placement uses) until the card's need is covered, refuses when the 5090's room cannot take them all, and returns the EPISODE OWNER TABLE
(the moved experts owned by the 5090) plus the moved list per card (the copy jobs, both directions) and the share of selections that moves
-- the 5090's extra owner work, which the stage planner adds to the 5090's rate. Ties are broken by (layer, expert) so every rank derives the
same plan from the same inputs (no determinism ACCEPTANCE is attached to it -- a stable tie-break is simply what keeps the ranks agreed).
"""

from __future__ import annotations

import dataclasses
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np

#: one NVFP4 expert (gate+up+down, FP8 scales), formhp_v100 / physik-5k: 2.765 MB
EXPERT_MIB = 2_764_824 / (1 << 20)


class SwapRefused(ValueError):
    pass


@dataclasses.dataclass
class SwapPlan:
    owner_episode: np.ndarray                  # int [L, E]: the card index owning each expert during the episode
    moved: Dict[int, List[Tuple[int, int]]]    # card -> [(layer, expert)] handed to the host, coldest first
    moved_mib: Dict[int, float]
    heat_share: Dict[int, float]               # card -> share of ALL selections its moved experts carry (the host's extra owner work)
    host_room_mib: float
    host: int

    @property
    def total_mib(self) -> float:
        return float(sum(self.moved_mib.values()))

    def restore(self, owner_today: np.ndarray) -> np.ndarray:
        """The table after the episode (the experts go back): today's table -- returned as a copy so callers never alias the live one."""
        return np.array(owner_today, copy=True)


def plan_swap(owner: np.ndarray, heat: np.ndarray, need_mib: Mapping[int, float], *, host: int = 0, host_room_mib: float,
              expert_mib: float = EXPERT_MIB) -> SwapPlan:
    """``owner`` int [L, E] = today's owner card per expert (formhp tier map), ``heat`` [L, E] = selections per expert (heat table), ``need_mib``
    = card -> MiB its stage needs freed (formhp_pf2b_stages.vram's swap), ``host_room_mib`` = what the 5090 can take. Raises SwapRefused naming
    the card / the room when it cannot be done."""
    owner = np.asarray(owner)
    heat = np.asarray(heat, dtype=np.float64)
    if owner.shape != heat.shape or owner.ndim != 2:
        raise SwapRefused(f"owner {owner.shape} and heat {heat.shape} must be the same [layers, experts] table")
    total_sel = float(heat.sum()) or 1.0
    out = owner.copy()
    moved: Dict[int, List[Tuple[int, int]]] = {}
    moved_mib: Dict[int, float] = {}
    share: Dict[int, float] = {}
    for card in sorted(int(c) for c in need_mib):
        need = float(need_mib[card])
        if need <= 0:
            continue
        if card == host:
            raise SwapRefused(f"card {card} is the host: it takes experts, it does not give them")
        ls, es = np.nonzero(owner == card)
        if ls.size == 0:
            raise SwapRefused(f"card {card} owns no experts to hand over (need {need:.0f} MiB)")
        order = np.lexsort((es, ls, heat[ls, es]))          # coldest first, ties by (layer, expert)
        k = int(np.ceil(need / expert_mib))
        if k > order.size:
            raise SwapRefused(f"card {card}: needs {k} experts ({need:.0f} MiB) but owns {order.size}")
        pick = order[:k]
        moved[card] = [(int(ls[i]), int(es[i])) for i in pick]
        moved_mib[card] = k * expert_mib
        share[card] = float(heat[ls[pick], es[pick]].sum()) / total_sel
        out[ls[pick], es[pick]] = host
    total = float(sum(moved_mib.values()))
    if total > float(host_room_mib):
        raise SwapRefused(f"the host room takes {host_room_mib:.0f} MiB, the swap needs {total:.0f} MiB "
                          f"({', '.join(f'card {c}: {m:.0f}' for c, m in sorted(moved_mib.items()))})")
    return SwapPlan(owner_episode=out, moved=moved, moved_mib=moved_mib, heat_share=share, host_room_mib=float(host_room_mib), host=host)


def host_rate_after_swap(host_rate_per_row: float, card_rate_per_row: Mapping[int, float], plan: SwapPlan,
                         card_share_of_work: Mapping[int, float]) -> float:
    """The 5090's owner rate (ms per micro-batch row) during the episode: its own + the work of the moved experts, priced at the 5090's speed.
    ``card_share_of_work[c]`` = the share of all selections card c owned before (its rate covers that share); the moved part of c's work runs on
    the host at the host's cost per selection."""
    host_share_before = max(1e-9, 1.0 - sum(card_share_of_work.values()))
    per_sel_host = host_rate_per_row / host_share_before
    return host_rate_per_row + sum(per_sel_host * s for s in plan.heat_share.values())
