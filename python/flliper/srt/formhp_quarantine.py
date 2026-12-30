"""formhp-nanscale-1102 (review 61 (4) + review 63 (a)): ONE process-wide quarantine of experts that must not be planned.

An expert whose fresh copy / staging carried a non-finite global scale is refused where it was found (``rows_unadopted``, the staging
gate); here it is named once and kept out of every PLANNER until a fresh source read yields finite scales:
the KV-AHEAD victim selection, the room RAM copy's band, and the swap cascade's planner (as a PINNED expert: neither picked as a victim
nor swapped into a slot). ``HostKvElastic.quarantine`` IS this dict (one executor per process), so the three read the same set."""
from __future__ import annotations

import logging
from typing import Dict, FrozenSet, Optional, Tuple

logger = logging.getLogger(__name__)

#: {(layer, expert): why}
QUARANTINE: Dict[Tuple[int, int], str] = {}


def add(layer: int, expert: int, why: str) -> bool:
    """Quarantine ``(layer, expert)``. True when it is new (named by the caller once)."""
    key = (int(layer), int(expert))
    first = key not in QUARANTINE
    QUARANTINE[key] = str(why)[:200]
    return first


def release(layer: int, expert: int) -> None:
    QUARANTINE.pop((int(layer), int(expert)), None)


def of_layer(layer: int) -> Optional[FrozenSet[int]]:
    """The quarantined experts of ``layer`` (None when none -- the planners' ``pinned`` argument keeps its own value then)."""
    if not QUARANTINE:
        return None
    s = frozenset(e for (l, e) in list(QUARANTINE) if l == int(layer))
    return s or None
