"""One card inventory from TWO NVML sources (plan-v100-zwei-treiber-1023.md section 12).

After the V100 install the host NVML (driver 595) sees the RTX 5090 and the two RTX 3080; the two Tesla V100 are visible only
to the NVML of the 580 driver inside the legacy node (docker/v100).  The planner needs one list.  This module merges the two
lists by UUID and tags every card with its driver domain, its node and its rank order:

* node 0 = host image (cu130) ranks first, node 1 = legacy node (cu126) ranks after them, so the ranks of one node stay
  contiguous (the two-node start on one host needs that);
* a UUID seen by both sources, or a card whose arch does not belong to the domain of the source that reported it, is an
  error by name (a misconfigured node, never silently fixed);
* ``seat_uuids`` drops cards that are reserved for a seat (form TP4/PP4 without the 5090; form TP5/PP5 with it).

Pure stdlib; reads nothing itself.  Card entries are dicts with at least ``uuid``, ``name``, ``cc`` (tuple) and ``total_mib``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

DOMAIN_OPEN = "open-595"
DOMAIN_LEGACY = "closed-580-legacy"
#: archs that only the legacy (580) driver carries; everything else belongs to the open driver
LEGACY_ARCHS: Tuple[Tuple[int, int], ...] = ((7, 0),)


def domain_of_cc(cc: Sequence[int]) -> str:
    return DOMAIN_LEGACY if tuple(int(x) for x in cc) in LEGACY_ARCHS else DOMAIN_OPEN


@dataclass(frozen=True)
class InvCard:
    rank: int
    node: int
    domain: str
    source: str
    source_index: int
    uuid: str
    name: str
    cc: Tuple[int, int]
    total_mib: int


class InventoryError(ValueError):
    pass


def merge(host: Sequence[Mapping], legacy: Sequence[Mapping] = (), seat_uuids: Iterable[str] = ()) -> List[InvCard]:
    """``host`` = cards from the 595 NVML in rank order, ``legacy`` = cards from the 580 NVML in rank order."""
    seats = set(seat_uuids)
    seen: Dict[str, str] = {}
    out: List[InvCard] = []
    for node, (source, domain, cards) in enumerate((("host-595", DOMAIN_OPEN, host), ("legacy-580", DOMAIN_LEGACY, legacy))):
        for i, c in enumerate(cards):
            for key in ("uuid", "cc", "total_mib"):           # Review 23.10.: a missing field is a named error, never a silent 0 / KeyError
                if c.get(key) in (None, "", ()):
                    raise InventoryError("card %d of %s (%s) has no %s" % (i, source, c.get("uuid") or c.get("name") or "?", key))
            uuid = str(c["uuid"])
            cc = (int(c["cc"][0]), int(c["cc"][1]))
            if uuid in seen:
                raise InventoryError("card %s reported by both %s and %s" % (uuid, seen[uuid], source))
            seen[uuid] = source
            if domain_of_cc(cc) != domain:
                raise InventoryError("card %s (%s, cc %d.%d) belongs to %s but was reported by %s"
                                     % (uuid, c.get("name", "?"), cc[0], cc[1], domain_of_cc(cc), source))
            if uuid in seats:
                continue
            out.append(InvCard(rank=len(out), node=node, domain=domain, source=source, source_index=i, uuid=uuid,
                               name=str(c.get("name", "")), cc=cc, total_mib=int(c["total_mib"])))
    unknown = sorted(seats - set(seen))
    if unknown:                                                 # Review 23.10. (BUG): a seat UUID that hits no card is named, never ignored
        raise InventoryError("seat card(s) %s are not in the inventory (host %d, legacy %d cards): refusing rather than keeping the "
                             "seat card in the form" % (", ".join(unknown), len(host), len(legacy)))
    return out


def forms(host: Sequence[Mapping], legacy: Sequence[Mapping], seat_uuid: Optional[str]) -> Dict[str, List[InvCard]]:
    """Both forms the planner offers: all cards (seat free) and without the seat card."""
    full = merge(host, legacy)
    res = {"tp%d" % len(full): full}
    if seat_uuid:
        without = merge(host, legacy, seat_uuids=[seat_uuid])     # raises when the seat UUID hits no card
        if any(c.uuid == seat_uuid for c in without) or len(without) != len(full) - 1:
            raise InventoryError("seat card %s still in the form without it" % seat_uuid)
        res["tp%d" % len(without)] = without
    return res


def legacy_node_uuids(inv: Sequence[InvCard]) -> str:
    """The value of FLLIPER_LEGACY_NODE_UUIDS for this inventory (card_identity.arch_gate reads it)."""
    return ",".join(c.uuid for c in inv if c.domain == DOMAIN_LEGACY)


def peer_route(a: InvCard, b: InvCard) -> str:
    """How two ranks exchange data (plan section 5): inside the open domain barlink BAR1 as today; between the two V100 (same
    580 driver, Tesla) native CUDA P2P; across the driver boundary barlink with the export of the legacy side over
    nvidia_p2p_get_pages (no dma-buf in the 580 proprietary driver) and of the open side over dma-buf."""
    if a.domain == DOMAIN_OPEN and b.domain == DOMAIN_OPEN:
        return "barlink-bar1"
    if a.domain == DOMAIN_LEGACY and b.domain == DOMAIN_LEGACY:
        return "cuda-p2p"
    return "barlink-cross-driver"
