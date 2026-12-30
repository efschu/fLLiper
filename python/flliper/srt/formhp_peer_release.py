# SPDX-License-Identifier: Apache-2.0
"""formhp-v100lend-host-1110: the HOST side of a V100's "release" backend (§5.2, nachtrag 10.11.).

A 3080 lends rows into a stage POOL (its arena is bound into the 5090's BAR1 and cannot be unmapped, ``formhp_peer_rows``). A V100's arena is not bound to any
foreign device: the V100 peer lays its four big fields (w13, w2, c13, c2) on a VMM reservation and, at a LEND, UNMAPS the physical chunks of the lent tails
(the addresses stay, NVML-free rises by exactly those bytes; the stage window / tensors / graph pools are then allocated from free as usual). The host needs
three things of that, and this module is all three -- pure, no device, no flliper import beyond typing:

  * the **geometry** the peer reports once in its join (``vram.geometry``): per layer ``(ordinal, off_sub, cap)``, the VMM fields' ``per_sub`` bytes, the
    granule, ``expert_bytes`` (the V100's place price, NOT the 3080's);
  * the **yield** of a tail: the bytes that really leave the card when ``t`` slots of a layer are lent (whole granules inside the tail, rounded INWARD) --
    :func:`yield_bytes`, the same pure function the peer checks its measurement with (§5.2);
  * the **registry** (card -> geometry) the household reads: no registered geometry = the card lends nothing (``lend_ok`` False), named once.

The unit tests pin the yield cases; the peer's ``formhp_peer_rows.yield_bytes`` must give the same numbers on the same cases (a shared case set in the
contract nachtrag)."""
from __future__ import annotations

import dataclasses
import logging
import os
import threading
import time
from typing import Any, Dict, Mapping, Optional, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-V100-RELEASE"
MIB = 1 << 20


@dataclasses.dataclass(frozen=True)
class ReleaseGeometry:
    """One V100's geometry as its join reported it (``vram.geometry``, contract v2 §5.1)."""

    granule: int                           # bytes: the unit a decommit releases (2 MiB)
    nsh: int                               # sub-rows per expert
    fields: Tuple[Tuple[str, int], ...]    # ((name, per_sub bytes), ...) of the VMM fields only
    layers: Tuple[Tuple[int, int, int], ...]   # ((ordinal, off_sub, cap), ...) sorted by ordinal
    expert_bytes: int                      # the place price of this card
    demand: bool = False                   # S5b v3 (information): the arena's memory follows its occupants -- the yield of a tail is realised when its occupants are DISPLACED (the decommit is immediate), a LEND un-maps nothing
    yields: bool = False                   # formhp-pf2b-v100yield-1126 (246): the card lets a lent tail's residents yield for a PF2b episode and brings them home itself (``"yield": 1``)
    why: str = "registered"                # != "registered": the peer could not build the geometry (no-geometry, a named boot reason)

    def layer(self, ordinal: int) -> Optional[Tuple[int, int]]:
        for o, off, cap in self.layers:
            if int(o) == int(ordinal):
                return int(off), int(cap)
        return None

    def cap_of(self, ordinal: int) -> int:
        r = self.layer(ordinal)
        return 0 if r is None else int(r[1])


def yield_bytes(granule: int, nsh: int, fields: Tuple[Tuple[str, int], ...], off_sub: int, cap: int, tail: int) -> int:
    """The bytes a tail of ``tail`` slots at the top of one layer's cap-slot block gives back (contract §5.2). Per VMM field, relative to the field start (which
    lies on the granule): ``lo = (off_sub + kept * nsh) * per_sub``, ``hi = (off_sub + cap * nsh) * per_sub`` with ``kept = cap - tail``; only the granules
    that lie WHOLLY inside [lo, hi) leave: ``max(0, floor(hi / G) * G - ceil(lo / G) * G)``. Summed over the fields. Pure; a tail <= 0 or a tail past the layer
    gives 0 / is clamped to the layer."""
    g = max(1, int(granule))
    cap = int(cap)
    t = max(0, min(int(tail), cap))
    if t <= 0 or cap <= 0:
        return 0
    kept = cap - t
    total = 0
    for _name, p in fields:
        p = int(p)
        lo = (int(off_sub) + kept * int(nsh)) * p
        hi = (int(off_sub) + cap * int(nsh)) * p
        total += max(0, (hi // g) * g - (-(-lo // g)) * g)
    return int(total)


def layer_yield(geo: ReleaseGeometry, ordinal: int, tail: int) -> int:
    r = geo.layer(ordinal)
    if r is None:
        return 0
    # also for a demand arena: it is the VALUE of displacing that tail (what the victim run frees at the discard), not what the LEND moves
    return yield_bytes(geo.granule, geo.nsh, geo.fields, r[0], r[1], tail)


def parse_geometry(g: Any) -> Tuple[Optional[ReleaseGeometry], str]:
    """The join's ``vram.geometry`` dict -> (geometry, "") or (None, why). ``why != registered`` or a malformed dict = no-geometry (the card lends nothing)."""
    if not isinstance(g, Mapping):
        return None, "the join carries no vram.geometry"
    why = str(g.get("why", "registered"))
    if why != "registered":
        return None, f"the peer reports no geometry: {why}"
    try:
        if int(g.get("v", 0)) != 2:
            return None, f"geometry version {g.get('v')!r} != 2"
        if str(g.get("backend", "")) != "release":
            return None, f"geometry backend {g.get('backend')!r} is not 'release'"
        fields = tuple(sorted((str(n), int(d["per_sub"])) for n, d in dict(g["fields"]).items() if int(d.get("vmm", 0)) == 1))
        layers = tuple(sorted((int(o), int(off), int(cap)) for o, off, cap in g["layers"]))
        geo = ReleaseGeometry(int(g["granule"]), int(g["nsh"]), fields, layers, int(g["expert_bytes"]), demand=bool(int(g.get("demand", 0))),
                              yields=bool(int(g.get("yield", 0) or 0)))
    except (KeyError, TypeError, ValueError) as exc:
        return None, f"geometry malformed: {type(exc).__name__}: {exc}"
    if not geo.fields or not geo.layers or geo.granule <= 0 or geo.nsh <= 0 or geo.expert_bytes <= 0:
        return None, "geometry empty (no VMM field / layer / granule)"
    return geo, ""


#: card -> geometry (host process; written at the join, read by the household at its planning events)
_GEO: Dict[int, ReleaseGeometry] = {}
#: card -> why it lends nothing (named once per boot)
_NO_GEO: Dict[int, str] = {}
_LOCK = threading.Lock()


def register(card: int, g: Any) -> Tuple[bool, str]:
    """formhp_v100_host.register_v100_households: the join's geometry of V100 ``card`` (PF2b card index, v100a = 3). -> (registered, why)."""
    geo, why = parse_geometry(g)
    with _LOCK:
        if geo is None:
            _GEO.pop(int(card), None)
            _NO_GEO[int(card)] = why
        else:
            _GEO[int(card)] = geo
            _NO_GEO.pop(int(card), None)
    if geo is None:
        logger.warning("%s card=%d NO GEOMETRY: %s -- this card lends nothing this boot (the stage runs from its own free)", MARK, int(card), why)
        return False, why
    logger.info("%s card=%d geometry registered: %d layers, fields %s, granule %d, expert %d B (%.3f MiB), ceiling at full tails %.0f MiB", MARK, int(card),
                len(geo.layers), [n for n, _p in geo.fields], geo.granule, geo.expert_bytes, geo.expert_bytes / MIB,
                sum(layer_yield(geo, o, c) for o, _off, c in geo.layers) / MIB)
    return True, ""


def mark_bad(card: int, why: str) -> None:
    """The host's own check failed (a layer's ``cap`` is not the tier map's ``_cap``): the card lends nothing this boot, named once."""
    with _LOCK:
        had = int(card) in _GEO
        _GEO.pop(int(card), None)
        first = _NO_GEO.get(int(card)) != why
        _NO_GEO[int(card)] = why
    if had or first:
        logger.warning("%s card=%d NO GEOMETRY: %s -- this card lends nothing this boot", MARK, int(card), why)


# ------------------------------------------------------------------------------------------------- formhp-onecat-lend-1125 (221): the MEMBER seat's geometry
#: A V100 that is a MEMBER of the Form B group (the one-code form: formhp_onecat_tier, rank 3 / 4 of five cards) has no join and no join answer. Z1D24
#: (66e57a5681): "FORMHP-PEER-ROWS HOST card=3 lendable_mib=0 lend_ok=False" (card=4 alike), no "geometry registered" line -- the household then
#: refuses a V100 stage that needs more than the card's free bytes ("Peer-Leihweg fehlt"). The member's EXISTING reply for the host
#: (``<shm>/formhp-pf2b-member-r<rank>.json``, formhp_pf2b_stagesvc.write_member_reply: its ``vram`` section, the boot's tag) carries the SAME dict the join
#: carried (``vram.geometry``); the host registers it where it reads that reply (formhp_peer_vramask._member_seat) and at its first question about the card.
MEMBER_ENV = "FLLIPER_FORMHP_ONECAT_MEMBER_LEND"
#: a card without a reply is asked again at most this often (s); a card whose reply was read is not asked again
_MEMBER_RETRY_S = 2.0
_MEMBER: Dict[int, float] = {}          # card -> monotonic time of the last look (inf = settled)
#: card -> the member's reply (a dict with ``vram``) | None; None = formhp_peer_vramask._member_reply_of (tests set their own)
_MEMBER_SOURCE: list = [None]


def member_lend_on() -> bool:
    return str(os.environ.get(MEMBER_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def register_member(card: int, vram: Any) -> Optional[bool]:
    """HOST, where a member's reply is read: its ``vram.geometry`` -> the registry. None = the reply carries none (an older member image / the switch off):
    nothing changes; else ``register``'s verdict. Once per card."""
    c = int(card)
    g = vram.get("geometry") if isinstance(vram, Mapping) else None
    if c < 3 or not member_lend_on() or not isinstance(g, Mapping) or c in _GEO or c in _NO_GEO:
        return None
    with _LOCK:
        _MEMBER[c] = float("inf")
    ok, w = register(c, g)
    logger.info("%s card=%d MEMBER seat's geometry (its reply's vram.geometry): %s (formhp-onecat-lend-1125; %s=0 = the member lends nothing)", MARK, c,
                "registered" if ok else f"refused ({w})", MEMBER_ENV)
    return ok


def _member_look(card: int) -> None:
    """HOST, at a question about a card that has no geometry: read the member's reply (rate-limited; never raises)."""
    c = int(card)
    if c < 3 or not member_lend_on():
        return
    now = time.monotonic()
    with _LOCK:
        last = _MEMBER.get(c, -1.0e18)
        if now - last < _MEMBER_RETRY_S:
            return
        _MEMBER[c] = now
    try:
        src = _MEMBER_SOURCE[0]
        if src is None:
            import importlib

            src = importlib.import_module("flliper.srt.formhp_peer_vramask")._member_reply_of
        rep = src(c)
        if isinstance(rep, Mapping):
            register_member(c, rep.get("vram"))
    except Exception as exc:  # noqa: BLE001 -- a look never breaks the household's question
        logger.debug("%s card=%d member reply not readable: %s: %s", MARK, c, type(exc).__name__, exc)


def clamp_caps(card: int, caps: Mapping[int, int]) -> Optional[ReleaseGeometry]:
    """formhp-onecat-lend-1125 (221c): a DEMAND arena's ``cap`` is its ADDRESS capacity, not the slots the host may fill.

    Z1D27 (660442e3f8), the first boot with a member's geometry: "card=3 geometry registered: 48 layers ... ceiling at full tails 16080 MiB", then
    "card=3 NO GEOMETRY: layer 0: the peer's geometry says cap 128, the host's tier map 51 -- this card lends nothing this boot" (card 4: 128 against 70). The
    member's arena reserves 128 slots a layer on ONE VMM reservation and commits memory only under occupied slots ("demand: committed only for occupied slots");
    the host's tier map names how many of them can ever be occupied. For the host the layer ENDS at its own cap: a tail is ``[kept, host cap)`` at the SAME offset
    -- what lies above was never committed and yields nothing. So: per layer ``cap = min(the arena's, the host's)``, offsets untouched; a layer the host counts
    MORE slots for than the arena has stays as it is (the caller's equality check then refuses the card by name, as before). Only a demand geometry; the peer's
    own lender keeps the arena's figures (a LEND marks ``[kept, arena cap)`` LENT: a superset). -> the geometry now registered (None = none)."""
    c = int(card)
    with _LOCK:
        geo = _GEO.get(c)
        if geo is None or not geo.demand:
            return geo
        layers = tuple((int(o), int(off), min(int(cap), int(caps.get(int(o), cap)))) for o, off, cap in geo.layers)
        if layers == geo.layers:
            return geo
        new = dataclasses.replace(geo, layers=layers)
        _GEO[c] = new
    logger.info("%s card=%d DEMAND arena: the layers' caps follow the host's tier map (%d -> %d slots in all; the arena reserves addresses for more than the "
                "host fills) -- ceiling at full tails %.0f MiB (was %.0f)", MARK, c, sum(x[2] for x in geo.layers), sum(x[2] for x in layers),
                sum(layer_yield(new, o, cp) for o, _off, cp in new.layers) / MIB, sum(layer_yield(geo, o, cp) for o, _off, cp in geo.layers) / MIB)
    return new


def geometry(card: int) -> Optional[ReleaseGeometry]:
    g = _GEO.get(int(card))
    if g is None and int(card) not in _NO_GEO:
        _member_look(card)
        g = _GEO.get(int(card))
    return g


def why_not(card: int) -> str:
    return _NO_GEO.get(int(card), "no geometry registered (the peer's join did not carry vram.geometry, no member seat published one)")


def ready(card: int) -> bool:
    """The V100 peer reported a usable geometry and the host did not refuse it."""
    if int(card) not in _GEO and int(card) not in _NO_GEO:
        _member_look(card)
    return int(card) in _GEO


def reset_for_tests() -> None:
    with _LOCK:
        _GEO.clear()
        _NO_GEO.clear()
        _MEMBER.clear()
        _MEMBER_SOURCE[0] = None
