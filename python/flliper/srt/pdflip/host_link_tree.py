"""The host->card link as a TREE with shared capacity (decision 23.10., decision).

Since the PCIe switch every card reaches the host through ONE Gen4 x16 uplink (CPU root -> uplink -> switch -> port -> card; the two RTX 3080 share one
downstream port as well).  Three consequences the old per-card model (nominal ``gen x width`` per card, or one single-card probe) cannot express:

* the host->device traffic of all cards that pull at the same time shares the uplink ceiling (~25 GB/s on Gen4 x16, ``DEFAULT_LINK_EFFICIENCY`` x nominal);
* the cards that share a downstream port share that port's ceiling too -- the measured 15.1 / 9.2 GB/s of the two 3080 (boot 1023_201915) are the
  arbitration of concurrent copies, not a card defect;
* card <-> card traffic (barlink BAR1, flip legs, all-reduce) stays inside the switch and does not load the uplink at all.

What a MoE expert MISS costs is therefore the copy time at the rate the card gets WHILE the other ranks miss as well: the rank-synchronous decode round makes
the misses concurrent by construction.

:func:`share_rates` is the max-min fair (progressive filling) share of every active card on the tree.  :func:`build_from_sysfs` reads the tree of the live
box, :func:`from_nodes` builds it from a hardware-profile document (``host_tree``).  Nothing here reads NVML, torch or a device at import; PURE (stdlib).

Peer comparison (:func:`miss_source_costs`): a missed row can come from the HOST (the shared tree) or from a PEER card that holds a REPLICA of that expert
resident (card -> card inside the switch, ``peer_gbs``).  Without a replica no peer can serve it: in Form A every expert is owned by exactly one rank, so
the peer path is a statement about replication, not about the owner's own misses.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

#: GB/s per lane of the PCIe generations (payload after encoding), the table the planner already uses (``propose_rules.PCIE_GBS_PER_LANE``)
LANE_GBPS: Mapping[int, float] = {1: 0.25, 2: 0.5, 3: 0.985, 4: 1.969, 5: 3.938}
#: share of the nominal rate a pinned host->device copy reaches on the wire (protocol overhead, DMA engine): 25 GB/s of a Gen4 x16 uplink (31.5 nominal), the
#: figure of the rig owner and the best single-card pinned rates seen (19.9 / 21.0 GB/s peak EM-FETCH in boot 1023_201915).  UNVERIFIED until the idle
#: measurement on the new topology writes ``uplink_gbs``; every consumer says so.
DEFAULT_LINK_EFFICIENCY = 0.80
EFFICIENCY_NOTE = "nominal gen x lanes x %.2f (unverified; an idle measurement of the uplink replaces it)" % DEFAULT_LINK_EFFICIENCY


@dataclass(frozen=True)
class LinkNode:
    """One PCIe link of the tree: ``name`` (bus id or label), ``parent`` (None = under the CPU root), ``cap_gbs`` (None = not limiting), ``card`` (the UUID of
    the card at the end of this link, else None)."""

    name: str
    parent: Optional[str]
    cap_gbs: Optional[float]
    card: Optional[str] = None


class LinkTree:
    def __init__(self, nodes: Iterable[LinkNode]):
        self.nodes: Dict[str, LinkNode] = {}
        for n in nodes:
            if n.name in self.nodes:
                raise ValueError("link node %r twice" % n.name)
            self.nodes[n.name] = n
        for n in self.nodes.values():
            if n.parent is not None and n.parent not in self.nodes:
                raise ValueError("link node %r names unknown parent %r" % (n.name, n.parent))
        self.cards: Dict[str, str] = {n.card: n.name for n in self.nodes.values() if n.card}

    def path(self, uuid: str) -> List[LinkNode]:
        """The links a copy of ``uuid`` crosses, card edge first, uplink last."""
        name = self.cards.get(uuid)
        if name is None:
            raise KeyError(uuid)
        out, seen = [], set()
        while name is not None:
            if name in seen:
                raise ValueError("cycle at %r" % name)
            seen.add(name)
            n = self.nodes[name]
            out.append(n)
            name = n.parent
        return out

    def single_rates(self) -> Dict[str, float]:
        """Every card ALONE: the smallest capacity on its path (None caps do not limit)."""
        res: Dict[str, float] = {}
        for u in self.cards:
            caps = [n.cap_gbs for n in self.path(u) if n.cap_gbs is not None]
            if caps:
                res[u] = min(caps)
        return res

    def shared_nodes(self) -> Dict[str, List[str]]:
        """``{node name: [card uuids below it]}`` for the nodes more than one card sits under (the contention points)."""
        below: Dict[str, List[str]] = {}
        for u in self.cards:
            for n in self.path(u):
                below.setdefault(n.name, []).append(u)
        return {k: v for k, v in below.items() if len(v) > 1}


def share_rates(tree: LinkTree, active: Optional[Sequence[str]] = None, demand: Optional[Mapping[str, float]] = None) -> Dict[str, float]:
    """Max-min fair host->device rate of every ``active`` card (GB/s) while ALL of them copy at once (progressive filling over the tree).

    ``demand`` = what a card can take at most (its own measured or nominal single rate; default: unlimited, the tree decides).  A card whose path has no
    capacity at all gets no entry (unknown, never invented)."""
    cards = [u for u in (active if active is not None else tree.cards) if u in tree.cards]
    paths = {u: tree.path(u) for u in cards}
    rate: Dict[str, float] = {}
    left = {n.name: n.cap_gbs for n in tree.nodes.values() if n.cap_gbs is not None}
    live = list(cards)
    for u in list(live):                                            # a card with no capacity anywhere on its path and no demand is unknown
        if not any(n.cap_gbs is not None for n in paths[u]) and not (demand and u in demand):
            live.remove(u)
    cap_of = {u: (float(demand[u]) if demand and u in demand else None) for u in live}
    while live:
        # the tightest fair share over all constraints: a node's remaining capacity over the live cards below it; a card's own demand
        best, best_set = None, []
        for name, cap in left.items():
            under = [u for u in live if any(n.name == name for n in paths[u])]
            if not under:
                continue
            share = cap / len(under)
            if best is None or share < best - 1e-12:
                best, best_set = share, ("node", name, under)
        for u in live:
            if cap_of[u] is not None and (best is None or cap_of[u] < best - 1e-12):
                best, best_set = cap_of[u], ("card", u, [u])
        if best is None:                                            # nothing limits the rest: unknown
            break
        _, _, frozen = best_set
        for u in frozen:
            rate[u] = best
            for n in paths[u]:
                if n.name in left:
                    left[n.name] = max(0.0, left[n.name] - best)
            live.remove(u)
    return rate


# ---------------------------------------------------------------------------------------------------------------------------------- building the tree
def _nominal(gen: Optional[int], width: Optional[int], eff: float = DEFAULT_LINK_EFFICIENCY) -> Optional[float]:
    if gen is None or width is None or int(gen) not in LANE_GBPS:
        return None
    return LANE_GBPS[int(gen)] * int(width) * eff


def from_nodes(doc: Sequence[Mapping[str, object]]) -> LinkTree:
    """A tree from a hardware-profile ``host_tree`` list: ``[{"name", "parent", "gen", "width", "cap_gbs"?, "card"?}]``.  ``cap_gbs`` (measured) wins over
    the nominal ``gen x width x efficiency``."""
    out = []
    for d in doc:
        cap = d.get("cap_gbs")
        if cap is None:
            cap = _nominal(d.get("gen"), d.get("width"))            # type: ignore[arg-type]
        out.append(LinkNode(str(d["name"]), None if d.get("parent") in (None, "") else str(d["parent"]), None if cap is None else float(cap),  # type: ignore[arg-type]
                            None if not d.get("card") else str(d["card"])))
    return LinkTree(out)


def _read(path: str) -> Optional[str]:
    try:
        with open(path, encoding="ascii", errors="replace") as fh:
            return fh.read().strip()
    except OSError:
        return None


def _speed_gen(text: Optional[str]) -> Optional[int]:
    """``16.0 GT/s PCIe`` -> 4; the sysfs ``current_link_speed``."""
    if not text:
        return None
    try:
        gt = float(text.split()[0])
    except (ValueError, IndexError):
        return None
    return {2.5: 1, 5.0: 2, 8.0: 3, 16.0: 4, 32.0: 5}.get(gt)


#: the PCI device directory of the live box (module constant so a test can point it at a fake tree)
SYSFS_PCI = "/sys/bus/pci/devices"


def norm_bus_id(bus: str) -> str:
    """``0000:bb:dd.f`` from any form NVML / nvidia-smi / a hardware profile prints: ``00000000:15:00.0`` (8-digit domain, NVML ``busId``),
    ``00000000:0A:00.0`` (upper case), ``0000:15:00.0`` (sysfs) or ``15:00.0`` (no domain).  Review 23.10. (3) P3a: the 8-digit NVML form made
    every live lookup miss, the tree stayed inert."""
    b = (bus or "").strip().lower()
    if not b:
        return ""
    parts = b.split(":")
    if len(parts) == 2:
        return "0000:" + b
    if len(parts) == 3:
        try:
            return "%04x:%s:%s" % (int(parts[0], 16) & 0xFFFF, parts[1], parts[2])
        except ValueError:
            return b
    return b


def _max_link(sysfs: str, bdf: str) -> Tuple[Optional[int], Optional[int]]:
    """``(gen, width)`` of a device's ``max_link_*`` (the link capability, independent of idle down-training)."""
    g = _speed_gen(_read(os.path.join(sysfs, bdf, "max_link_speed")))
    w = _read(os.path.join(sysfs, bdf, "max_link_width"))
    return g, (int(w) if w and w.isdigit() else None)


def nodes_from_sysfs(card_bus_ids: Mapping[str, str], sysfs: Optional[str] = None) -> Optional[List[Dict[str, object]]]:
    """The host tree of the live box as a hardware-profile ``host_tree`` list (``[{"name", "parent", "gen", "width", "card"?}]``, :func:`from_nodes` reads it):
    ``card_bus_ids`` = ``{uuid: bus id}`` in any NVML/sysfs form (:func:`norm_bus_id`).  Every PCI device on the way from the card to the root port becomes a node
    whose link is the TRAINABLE one, min(``max_link_*`` of the device, of the port above it) -- never the current link (an idle card sits at Gen1).  ``None`` when a
    card is not in sysfs (a replayed inventory of another machine: no tree is invented)."""
    sysfs = sysfs or SYSFS_PCI
    nodes: Dict[str, Dict[str, object]] = {}
    for uuid, bus in card_bus_ids.items():
        bus = norm_bus_id(bus)
        dev = os.path.join(sysfs, bus)
        if not bus or not os.path.exists(dev):
            return None
        chain = []
        real = os.path.realpath(dev)
        parts = real.split("/")
        for p in parts:                                              # .../pci0000:00/0000:00:03.1/0000:0d:00.0/0000:0e:08.0/0000:17:00.0/0000:18:00.0
            if p.count(":") == 2 and p[:4].isalnum() and "." in p:
                chain.append(p)
        if not chain:
            return None
        for i, bdf in enumerate(chain):
            card = uuid if i == len(chain) - 1 else None
            if bdf in nodes:
                # a shared node (port / uplink) is read ONCE: the first read stands, a later re-read during re-training cannot move its cap
                if card and not nodes[bdf].get("card"):
                    nodes[bdf]["card"] = card
                continue
            # a device's link capability describes the link on its upstream side, a port's the link it drives; the link between a device and the
            # port above it trains to the smaller of the two (review 23.10. (3) P3b).  The root port's link is the same wire as its child's.
            g_d, w_d = _max_link(sysfs, bdf)
            if i > 0:
                g_p, w_p = _max_link(sysfs, chain[i - 1])
                gens = [g for g in (g_d, g_p) if g]
                widths = [w for w in (w_d, w_p) if w]
            else:
                gens, widths = [g for g in (g_d,) if g], [w for w in (w_d,) if w]
            d: Dict[str, object] = {"name": bdf, "parent": chain[i - 1] if i > 0 else None,
                                    "gen": min(gens) if gens else None, "width": min(widths) if widths else None}
            if card:
                d["card"] = card
            nodes[bdf] = d
    return list(nodes.values())


def build_from_sysfs(card_bus_ids: Mapping[str, str], sysfs: Optional[str] = None) -> Optional[LinkTree]:
    """The host tree of the live box (:func:`nodes_from_sysfs` read into a :class:`LinkTree`), or ``None``."""
    nodes = nodes_from_sysfs(card_bus_ids, sysfs)
    return None if nodes is None else from_nodes(nodes)


def synchronous_rates(tree: LinkTree, single_gbs: Optional[Mapping[str, float]] = None) -> Dict[str, float]:
    """The rate of every card when ALL cards copy at the same time: the lower bound of the rank-synchronous decode round (every D rank misses in the same
    layer step, so the misses overlap by construction) -- the figure the owned solve prices against."""
    return share_rates(tree, None, demand=single_gbs)


def duty_rates(tree: LinkTree, overlap: float, single_gbs: Optional[Mapping[str, float]] = None) -> Dict[str, float]:
    """Per card between the two bounds: ``(1 - overlap) x alone + overlap x all-at-once``.  ``overlap`` (0..1) = the share of a card's copy time during which the
    other cards copy as well; a MEASURED figure of the boot (not an assumption of the tree), 1.0 = fully synchronous, 0.0 = never concurrent."""
    if not 0.0 <= float(overlap) <= 1.0:
        raise ValueError("overlap %r outside 0..1" % (overlap,))
    alone = {u: (min(r, float(single_gbs[u])) if single_gbs and u in single_gbs else r) for u, r in tree.single_rates().items()}
    sync = synchronous_rates(tree, single_gbs)
    return {u: (1.0 - float(overlap)) * alone[u] + float(overlap) * sync[u] for u in alone if u in sync}


def completion_times(tree: LinkTree, gb_by_card: Mapping[str, float], single_gbs: Optional[Mapping[str, float]] = None) -> Dict[str, float]:
    """Seconds until each card has copied its ``gb_by_card`` (GB) when all of them start together and share the tree max-min fair; a card that finishes
    releases its share to the others (event by event).  The model of ONE rank-synchronous miss burst (an extend copy of the D ranks)."""
    left = {u: float(g) for u, g in gb_by_card.items() if g and float(g) > 0 and u in tree.cards}
    t, done = 0.0, {u: 0.0 for u in gb_by_card}
    while left:
        rate = share_rates(tree, list(left), demand=single_gbs)
        if not all(u in rate and rate[u] > 0 for u in left):
            raise ValueError("no rate for %s" % sorted(u for u in left if u not in rate))
        dt = min(left[u] / rate[u] for u in left)
        t += dt
        for u in list(left):
            left[u] -= rate[u] * dt
            if left[u] <= 1e-9:
                done[u] = t
                del left[u]
    return done


# ------------------------------------------------------------------------------------------------------------------------------- pricing the miss
def concurrent_h2d(tree: LinkTree, active: Sequence[str], single_gbs: Optional[Mapping[str, float]] = None) -> Dict[str, float]:
    """The rate each ``active`` card gets while all of them copy: ``min(own single rate, fair share of the tree)``.  ``single_gbs`` = a card's own VALID
    single-card measurement (a probe taken at another link width is not valid: pass nothing for it)."""
    return share_rates(tree, active, demand=single_gbs)


def probe_is_current(probe_card: Mapping[str, object], gen_now: Optional[int], width_now: Optional[int]) -> bool:
    """A card probe entry holds ``pcie_gen_cur`` / ``pcie_width_cur`` of the moment it was measured; a rate measured at another link is stale."""
    g, w = probe_card.get("pcie_gen_cur"), probe_card.get("pcie_width_cur")
    if g is None or w is None or gen_now is None or width_now is None:
        return False
    return int(g) == int(gen_now) and int(w) == int(width_now)


def probe_link_verdict(probe_gen: Optional[int], probe_width: Optional[int], gen_now: Optional[int],
                       width_now: Optional[int]) -> Tuple[str, str]:
    """``(status, text)`` of a card probe against the link the card can train NOW (review hostlinktree 23.10.):

    * ``stale``   -- the probe was taken at another width, or (both known) at another PCIe generation; a Gen5 probe on a Gen4 link is optimistic;
    * ``unknown`` -- the probe entry carries no width (old format) or the link now is unknown: ACCEPTED, and the caller names it;
    * ``current`` -- same width and, where both are known, the same generation.

    ``gen_now`` / ``width_now`` must be the TRAINABLE link (:func:`trainable_link`), not NVML's current link: an idle card trains down (Gen1)."""
    if probe_width is None:
        return "unknown", "width unknown, accepted"
    if width_now is None:
        return "unknown", "link now unknown, accepted"
    if int(probe_width) != int(width_now):
        return "stale", "probe x%d vs link x%d" % (int(probe_width), int(width_now))
    if probe_gen is not None and gen_now is not None and int(probe_gen) != int(gen_now):
        return "stale", "probe gen%d vs link gen%d" % (int(probe_gen), int(gen_now))
    return "current", ""


def trainable_link(bus_id: str, card_max_gen: Optional[int] = None, card_max_width: Optional[int] = None,
                   sysfs: Optional[str] = None) -> Tuple[Optional[int], Optional[int]]:
    """The link a card can train: ``min(card maximum, maximum of the port above it)`` per generation and width.  The card maximum is NVML's
    (``card_max_*``) or, if absent, the card's own ``max_link_*`` in sysfs; the port's comes from the upstream bridge's ``max_link_*``.  Unknown parts are
    skipped; ``(None, None)`` when nothing is known.  Never the CURRENT link: an idle card trains down to Gen1 and would make every probe look stale."""
    sysfs = sysfs or SYSFS_PCI
    bus = norm_bus_id(bus_id)
    gens: List[int] = [int(card_max_gen)] if card_max_gen else []
    widths: List[int] = [int(card_max_width)] if card_max_width else []
    dev = os.path.join(sysfs, bus) if bus else ""
    if dev and os.path.exists(dev):
        if not card_max_gen:
            g = _speed_gen(_read(os.path.join(dev, "max_link_speed")))
            if g:
                gens.append(g)
        if not card_max_width:
            w = _read(os.path.join(dev, "max_link_width"))
            if w and w.isdigit():
                widths.append(int(w))
        parent = os.path.dirname(os.path.realpath(dev))
        pg = _speed_gen(_read(os.path.join(parent, "max_link_speed")))
        pw = _read(os.path.join(parent, "max_link_width"))
        if pg:
            gens.append(pg)
        if pw and pw.isdigit():
            widths.append(int(pw))
    return (min(gens) if gens else None, min(widths) if widths else None)


def miss_source_costs(row_bytes: int, host_gbs: float, peer_gbs: Optional[float], replica: bool) -> Dict[str, object]:
    """Cost (ms) of one missed expert row of ``row_bytes`` from each possible source.  ``host``: at the rank's concurrent host rate.  ``peer``: from a card
    that holds a replica, over card -> card inside the switch (``peer_gbs``, barlink BAR1 / NCCL pair rate); only offered when ``replica`` is True.
    ``cheaper``: the cheaper source name; ``peer_saves_ms`` the difference (0 when no peer is offered)."""
    host_ms = row_bytes / (host_gbs * 1e9) * 1e3
    out: Dict[str, object] = {"host_ms": host_ms, "peer_ms": None, "cheaper": "host", "peer_saves_ms": 0.0}
    if replica and peer_gbs and peer_gbs > 0:
        peer_ms = row_bytes / (peer_gbs * 1e9) * 1e3
        out["peer_ms"] = peer_ms
        if peer_ms < host_ms:
            out["cheaper"], out["peer_saves_ms"] = "peer", host_ms - peer_ms
    return out
