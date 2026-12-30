"""formhp-pf2b-runner-1108 REAL_RUNNER step 3: the PF2b REGIONS opened ONCE at boot (formhp_construct, every TP rank, collective) and the
views every stage process takes of them for one episode.

09.11.: BY DEFAULT NOTHING IS OPENED AT BOOT --
``boot_open`` installs a formhp_pf2b_epreg.EpisodeConfig (geometry, capacity, BDFs) and every episode opens its own regions per ARM out of a
lease (formhp_pf2b_epreg, formhp_pf2b_lease). The episode windows ARE a :class:`BootWindows` (same views, manifest, zeroing). The boot form
below stays as the emergency switch ``FLLIPER_FORMHP_PF2B_EPISODE_REGIONS=0``.

WHY AT BOOT. ``barlink_user_region.open_directed_region`` is COLLECTIVE over the TP group (allocation, dma-buf export, BAR1 bind, a byte
check with a group vote) -- nothing a stage episode may do between two scheduler passes. So the regions are opened once, sized by a
CAPACITY PLAN = an upper bound of every plan the planner may produce within the caps below; an episode's own region plan
(``formhp_pf2b_regions.plan_regions``) is then only a table of offsets INTO them, checked by :func:`fits` (a plan that does not fit is a
named refusal of the episode -- today's path --, never a re-open).

CAPACITY (env, read once at boot; the same on every rank):
  FLLIPER_FORMHP_PF2B_MAX_WIDTH        4096  micro-batch rows (the planner's widths 1024..4096)
  FLLIPER_FORMHP_PF2B_DEPTH            2     hand-off slots per inbox
  FLLIPER_FORMHP_PF2B_MAX_SEGS_CARD    3     segments one card can carry in one plan (inboxes side by side)
  FLLIPER_FORMHP_PF2B_KV_DEPTH         4     the 5090's KV landing ring per source segment
  FLLIPER_FORMHP_PF2B_STATE_REQS       2     requests whose GDN state crosses (STATE_IN / STATE_OUT) -- an episode with more refuses by fits()
  FLLIPER_FORMHP_PF2B_MAX_STAGE_GDN    18    GDN layers one non-host card can carry (state blocks)
  FLLIPER_FORMHP_PF2B_MAX_NONHOST_GDN  36    GDN layers all non-host segments together (the 5090's STATE_OUT)
  every rank is a SENDER and an OWNER (the multi-sender geometry over all owners: the largest owner windows / sender inboxes).

KINDS = the plan's five (req / part / hand / kv / state) + CREDIT (gap found while wiring: a hand-off sender's credit words -- the receiver
writes ``layout.consumed_flag(k)`` into the SENDER's window, formhp_pf2b_link.FlagHandoffSender ``credit`` -- live on the sender; the region
plan has no landing zone for them): ``formhp-pf2b-credit``, one CREDIT_STRIDE block per segment index on every TP rank, edges between every
TP pair; :func:`credit_route_of` gives the route of a hand-off's credit.

VIEWS (``BootWindows.view(route, side)``): side "dst" = the RECEIVER's own region at the route's offset (this rank must be route.dst);
side "src" = the WRITER's mapping of the receiver's region (this rank must be route.src, the edge bound at boot). A region name
``<name>@as:<card>`` is the TP region the receiver holds AS that V100 (:meth:`BootWindows.hold_as`: the dma-buf holder programs the BAR1
pages the V100 writes through -- formhp_v100_host._hold_inbox_for, the 5090 inbox mechanism of today). S5a (Ein Code, 10.11.): there is NO
external V100 window any more -- a V100 owner's windows are parts of the V100's own episode region (formhp_pf2b_epreg), viewed through the
mapping every other rank holds of it, exactly like a 3080's.

VRAM: the regions are boot memory of every TP card; their sizes are published to the VRAM household of each card as the owner
``pf2b-regions`` (a measurement, ``Haushalt.measure(owners=...)`` -- the household stays the one source of what is free; it decides nothing
here). Switch ``FLLIPER_FORMHP_PF2B_REGIONS`` (default ON); a failure to open = one ``FORMHP-PF2B-REGIONS`` line and PF2b stays off
(``get()`` None: every episode refuses with that reason), never a boot abort.
"""

from __future__ import annotations

import dataclasses
import logging
import os
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-PF2B-REGIONS"
MIB = 1 << 20
CREDIT_STRIDE = 64
CREDIT_REGION = "formhp-pf2b-credit"
MAX_SEGMENTS_TOTAL = 16
#: credit blocks per rank: four link bands of MAX_SEGMENTS_TOTAL, decided 09.11. (K2): hand = li, kv = 16 + li, aux = 32 + li, state = 48 + li
#: (formhp_pf2b_exec.credit_index); li = the route's index in the PADDED segment list (K1: formhp_pf2b_exec.link_segments, si + pad_in)
CREDIT_BLOCKS = 5 * MAX_SEGMENTS_TOTAL
#: F6: the fifth band = the V100 BULK lanes' credit words on the HOST (two u32 per V100 segment li: the V100 writes the consumed use of its
#: bulk slot k at offset + 4 k -- formhp_pf2b_compute_1cat StageSpec.bulk_credit = {"region": <host credit region>, "offset": bulk_credit_offset(li)})
BULK_BAND = 4 * MAX_SEGMENTS_TOTAL


def bulk_credit_offset(li: int) -> int:
    if not 0 <= int(li) < MAX_SEGMENTS_TOTAL:
        raise ValueError(f"bulk credit of li {li}: outside 0..{MAX_SEGMENTS_TOTAL - 1}")
    return (BULK_BAND + int(li)) * CREDIT_STRIDE
#: the DENSE MANIFEST area at the END of every non-host TP card's state region (the host writes it before ARM, the card reads it on ARM):
#: [len u32 | crc32 u32 | 8 B rsv | data]; the crc proves the bytes landed (a 3080 sees remote writes unordered -- Fix A)
MANIFEST_HDR = 16


def _env_int(name: str, default: int) -> int:
    try:
        return int(str(os.environ.get(name, "") or default).strip())
    except ValueError:
        return int(default)


def regions_on() -> bool:
    return str(os.environ.get("FLLIPER_FORMHP_PF2B_REGIONS", "1") or "1").strip().lower() not in ("0", "false", "no", "off")


@dataclasses.dataclass(frozen=True)
class Capacity:
    max_width: int = 4096
    depth: int = 2
    max_segs_card: int = 3
    kv_depth: int = 4
    state_reqs: int = 2
    max_stage_gdn: int = 18
    max_nonhost_gdn: int = 36
    max_aux: int = 8
    manifest_bytes: int = 256 * 1024
    kv_cell_bytes: int = 1088
    state_bytes: int = 3 * 1024 * 1024 + 61440
    hc_row_bytes: int = 4 * 2560 * 2

    @classmethod
    def from_env(cls) -> "Capacity":
        return cls(max_width=_env_int("FLLIPER_FORMHP_PF2B_MAX_WIDTH", 4096), depth=_env_int("FLLIPER_FORMHP_PF2B_DEPTH", 2),
                   max_segs_card=_env_int("FLLIPER_FORMHP_PF2B_MAX_SEGS_CARD", 3), kv_depth=_env_int("FLLIPER_FORMHP_PF2B_KV_DEPTH", 4),
                   state_reqs=_env_int("FLLIPER_FORMHP_PF2B_STATE_REQS", 2),
                   max_stage_gdn=_env_int("FLLIPER_FORMHP_PF2B_MAX_STAGE_GDN", 18),
                   max_nonhost_gdn=_env_int("FLLIPER_FORMHP_PF2B_MAX_NONHOST_GDN", 36),
                   max_aux=_env_int("FLLIPER_FORMHP_PF2B_MAX_AUX", 8),
                   manifest_bytes=_env_int("FLLIPER_FORMHP_PF2B_MANIFEST_KIB", 256) * 1024)


def _al(n: int) -> int:
    from flliper.srt.formhp_pf2b_regions import _al as ral

    return ral(n)


def capacity_specs(ms_all: Any, tp_world: int, *, host_rank: int = 0, cap: Optional[Capacity] = None) -> Dict[str, Any]:
    """kind -> RegionSpec of the boot regions (pure arithmetic). ``ms_all`` = MultiSenderGeometry over the live exchange geometry with EVERY
    owner a sender (the largest owner windows / sender inboxes any episode's subset can address)."""
    from flliper.srt import formhp_pf2b_program as P
    from flliper.srt import formhp_pf2b_regions as G

    c = cap or Capacity()
    W = int(tp_world)
    floor = W * G.CHECK_SLOT_BYTES
    tp = range(W)
    hr = int(host_rank)
    # req / part: exactly what plan_regions sizes for an all-sender geometry (segments do not matter for these two)
    rk = {f"r{r}": r for r in ms_all.owners}
    one = G.plan_regions(ms_all, [(f"r{hr}", 0, 1)], P.HandoffLayout(width=c.max_width, depth=c.depth),
                         ranks=rk, tp_world=W, host=f"r{hr}")
    framed = P.HandoffLayout(width=c.max_width, depth=c.depth, hc_row_bytes=c.hc_row_bytes, framed=True)
    plain = dataclasses.replace(framed, framed=False)
    inbox = max(_al(framed.required_bytes), _al(plain.required_bytes))
    # the host also receives the OUTPUT link of a remote last segment (formhp_pf2b_exec pads the chain with a zero-length host segment)
    hand = [(c.max_segs_card + (1 if r == hr else 0)) * inbox for r in tp]
    nonhost_tp = [r for r in tp if r != hr]
    # V100 segments land their KV / state / aux on the 5090 too -- counted over every seat of the geometry, owner service or not (pf2bswmm-1110)
    _base = getattr(ms_all, "base", None)
    n_nonhost_cards = max(1, (len((int(_base.host_rank), *_base.peers)) if _base is not None else len(ms_all.owners)) - 1)
    n_seg_nonhost = n_nonhost_cards * c.max_segs_card
    kv_one = _al(c.kv_depth * c.max_width * c.kv_cell_bytes)
    kv = [0] * W
    kv[hr] = n_seg_nonhost * kv_one
    st_seg = lambda n_gdn: _al(c.state_bytes * max(1, c.state_reqs) * n_gdn)   # noqa: E731
    state = [0] * W
    for r in nonhost_tp:   # STATE_IN of its GDN layers; a pure-QSA segment's KV_IN ring has the KV landing's size
        state[r] = st_seg(c.max_stage_gdn) + c.max_segs_card * (kv_one + 16) + _al(c.manifest_bytes)
    state[hr] = st_seg(c.max_nonhost_gdn) + n_seg_nonhost * 16
    aux = [0] * W
    if c.max_aux > 0:
        f0 = G.aux_route_bytes(0, c.max_width, depth=c.kv_depth)
        aux[hr] = G.aux_route_bytes(c.max_aux, c.max_width, depth=c.kv_depth) + n_seg_nonhost * (f0 + c.kv_depth * 512 + 32)
    credit = [CREDIT_BLOCKS * CREDIT_STRIDE for _ in tp]
    pairs = tuple((a, b) for a in tp for b in tp if a != b)

    def spec(name: str, sizes: Sequence[int], edges: Sequence[Tuple[int, int]]) -> Any:
        sz = tuple((max(int(x), floor) if int(x) > 0 else 0) for x in sizes)
        return G.RegionSpec(name, sz, tuple((a, b) for a, b in edges if sz[b] > 0))

    out = {"req": one.regions["req"], "part": one.regions["part"]}
    out["hand"] = spec(G.REGION["hand"], hand, pairs)
    out["kv"] = spec(G.REGION["kv"], kv, [(r, hr) for r in nonhost_tp])
    out["state"] = spec(G.REGION["state"], state, [(hr, r) for r in nonhost_tp] + [(r, hr) for r in nonhost_tp])
    out["aux"] = spec(G.REGION["aux"], aux, [(r, hr) for r in nonhost_tp])
    out["credit"] = spec(CREDIT_REGION, credit, pairs)
    return out


def planned_bytes(host: bool, *, n_owners: int = 5, exchange_window_bytes: Optional[int] = None, tp_world: int = 3,
                  cap: Optional[Capacity] = None) -> int:
    """The BOOKING of the PF2b regions on one TP card BEFORE anything is sized (formhp_plan: the host's runtime post + its post-pool
    reserve, the KV pool budget leaves it free; a TP peer's post) -- an upper bound of what ``capacity_specs`` opens there: req
    <= (owners - 1) x the exchange window (one block per foreign sender, a block = today's peer window), part <= one exchange
    window (today's host window over the seats), hand / kv / state / aux / credit exactly as ``capacity_specs``. 0 with the switch off.
    ``boot_open`` names any excess over this bound (an unbooked peak) in its line."""
    if not regions_on():
        return 0
    c = cap or Capacity.from_env()
    from flliper.srt import formhp_pf2b_program as P
    from flliper.srt import formhp_pf2b_regions as G

    if exchange_window_bytes is None:
        from flliper.srt.formhp_plan import EXCHANGE_REGION_PEER_BYTES as exchange_window_bytes
    xw = int(exchange_window_bytes)
    framed = P.HandoffLayout(width=c.max_width, depth=c.depth, hc_row_bytes=c.hc_row_bytes, framed=True)
    inbox = max(_al(framed.required_bytes), _al(dataclasses.replace(framed, framed=False).required_bytes))
    n_seg_nonhost = max(1, int(n_owners) - 1) * c.max_segs_card
    kv_one = _al(c.kv_depth * c.max_width * c.kv_cell_bytes)
    st = lambda n_gdn: _al(c.state_bytes * max(1, c.state_reqs) * n_gdn)   # noqa: E731
    n = (max(1, int(n_owners) - 1) * xw) + xw + (c.max_segs_card + (1 if host else 0)) * inbox + CREDIT_BLOCKS * CREDIT_STRIDE
    if host:
        n += n_seg_nonhost * kv_one + st(c.max_nonhost_gdn) + n_seg_nonhost * 16
        if c.max_aux > 0:
            f0 = G.aux_route_bytes(0, c.max_width, depth=c.kv_depth)
            n += G.aux_route_bytes(c.max_aux, c.max_width, depth=c.kv_depth) + n_seg_nonhost * (f0 + c.kv_depth * 512 + 32)
    else:
        n += st(c.max_stage_gdn) + c.max_segs_card * (kv_one + 16) + _al(c.manifest_bytes)
    return max(int(n), int(tp_world) * G.CHECK_SLOT_BYTES)


def credit_precondition_why(tp_world: int = 3, cap: Optional[Capacity] = None) -> str:
    """formhp-pfwidth-1109 F-A (a): the credit region's open precondition, evaluated BEFORE anything is sized -- a PURE function of the
    capacity plan. '' = the region can open; else the reason ``barlink_user_region.open_directed_region`` fails with at its precondition
    vote (``formhp-pf2b-credit: precondition``, 230v7xa on rank 0/1/2: ``credit=0.0/0.0/0.0``): every edge's destination holds
    ``tp_world x USER_REGION_CHECK_SLOT`` bytes, but ``capacity_specs`` sizes the credit region ``max(CREDIT_BLOCKS x CREDIT_STRIDE, tp_world x
    CHECK_SLOT_BYTES)`` = 12 KiB at TP=3 (the owner count does not enter: n_owners = 1 + PLANNED_PEERS + external_peers changes req / part / kv /
    state, never the credit words). Same rule, same code (``edges_precondition_why``) as the open itself."""
    from flliper.srt import formhp_pf2b_regions as G
    from flliper.srt.distributed.device_communicators.barlink_user_region import edges_precondition_why

    W = int(tp_world)
    floor = W * G.CHECK_SLOT_BYTES
    size = max(CREDIT_BLOCKS * CREDIT_STRIDE, floor)       # exactly capacity_specs' credit sizing (the floor lifts an owner of 0 to it)
    tp = range(W)
    pairs = [(a, b) for a in tp for b in tp if a != b]
    why = edges_precondition_why([size] * W, pairs, W)
    return f"{CREDIT_REGION}: precondition: {why} (credit region {size} B per rank)" if why else ""


def booking_blocked_why(tp_world: int = 3, cap: Optional[Capacity] = None) -> str:
    """formhp-pfwidth-1109 F-A: '' when the plan may BOOK the PF2b regions, else why not -- the booking follows what is HELD (the PF2b switch
    stays ON, FLLIPER_FORMHP_PF2B_REGIONS_BOOK / REGIONS stay as they are; this is only "do not reserve what cannot open or cannot be used"):
      (a) the credit precondition fails for the planned topology (``credit_precondition_why``) -- the regions would be closed again at boot;
      (b) the stage runner's device smoke is not given / not passed (``formhp_pf2b_gate._device_smoke_ok()`` None / False) -- the regions
          would sit unused behind an inactive runner (``FORMHP-PF2B-RUNNER ON ... active=0 reasons=['device_smoke not given']``).
    Without it 230v7xa booked 2146 MiB on the 5090 / 1058 MiB on each 3080 into the expert-space arithmetic (92 / 134 expert seats instead of
    109 / 142) and gave them back after the boot (REBOOK) -- too late for the seats (prefill-7xa-ursache-1109.md U3)."""
    why = credit_precondition_why(tp_world, cap)
    if why:
        return why
    try:
        from flliper.srt import formhp_pf2b_gate as _gate

        sm = _gate._device_smoke_ok()
    except Exception:  # noqa: BLE001 -- the gate is not importable (bare unit test): the runner cannot be proven active, nothing booked
        sm = None
    if sm is not True:
        return "device_smoke " + ("not given" if sm is None else "not passed") + f" ({os.environ.get('FLLIPER_FORMHP_PF2B_DEVICE_SMOKE') or 'env unset'})"
    return ""


def specs_line(specs: Mapping[str, Any]) -> str:
    per: Dict[int, int] = {}
    for s in specs.values():
        for r, n in enumerate(s.sizes):
            per[r] = per.get(r, 0) + int(n)
    kinds = " ".join(f"{k}={'/'.join(f'{int(n) / MIB:.1f}' for n in s.sizes)}" for k, s in specs.items())
    return f"mib_per_rank={','.join(f'{per[r] / MIB:.1f}' for r in sorted(per))} {kinds}"


def usable(specs: Mapping[str, Any], kind: str, rank: int, host_rank: int = 0, manifest_bytes: Optional[int] = None,
           manifest_ranks: Optional[Any] = None) -> int:
    """Bytes of a boot region an episode's routes may use: the state region of a non-host card ends with the dense manifest area (S5a:
    ``manifest_ranks`` names the cards that have one -- a V100 owner has none)."""
    s = specs.get(kind)
    if s is None or not 0 <= int(rank) < len(s.sizes):
        return 0
    n = int(s.sizes[int(rank)])
    if kind == "state" and int(rank) != int(host_rank) and n > 0 and (manifest_ranks is None or int(rank) in manifest_ranks):
        n -= _al(int(manifest_bytes if manifest_bytes is not None else Capacity().manifest_bytes))
    return max(0, n)


def fits(region_plan: Any, specs: Mapping[str, Any], *, host_rank: int = 0, manifest_bytes: Optional[int] = None) -> Optional[str]:
    """None when every route of the episode's plan lies inside the boot regions (offset + nbytes <= the boot size of the destination rank),
    else the first violation by name."""
    names = {s.name: k for k, s in specs.items()}
    for key, rt in sorted(region_plan.routes.items(), key=lambda kv: str(kv[0])):
        base = rt.region.split("@as:", 1)[0]
        kind = names.get(base)
        if kind is None:
            return f"route {key}: region {rt.region!r} was not opened at boot"
        size = usable(specs, kind, int(rt.dst), host_rank, manifest_bytes)
        if int(rt.offset) + int(rt.nbytes) > size:
            return (f"route {key}: [{rt.offset}, {rt.offset + rt.nbytes}) beyond the boot region {base} of rank {rt.dst} ({size} B; "
                    f"raise the FLLIPER_FORMHP_PF2B_* capacity or plan smaller)")
    for kind, rs in region_plan.regions.items():
        cap = specs.get(kind)
        if cap is None:
            continue
        for r, n in enumerate(rs.sizes):
            u = usable(specs, kind, r, host_rank, manifest_bytes) if r < len(cap.sizes) else 0
            # plan_regions raises every nonzero size to the opener's floor; a size at that floor holds no route bytes beyond it
            if int(n) > u and int(n) > len(rs.sizes) * 4096:
                return f"region {rs.name} rank {r}: the plan needs {int(n)} B, the boot opened {u} B usable"
    return None


def _credit(src: int, dst: int, segment: int, tp_world: int) -> Any:
    """The credit route of a hand-off (S5a: ``tp_world`` = the WORLD of the episode's regions -- every owner, the V100 owners too, has a credit part;
    the external-window / holder forms of before are gone)."""
    from flliper.srt.formhp_pf2b_regions import Route

    if not 0 <= int(segment) < CREDIT_BLOCKS:
        raise ValueError(f"credit block {segment}: outside 0..{CREDIT_BLOCKS - 1}")
    W = int(tp_world)
    off = int(segment) * CREDIT_STRIDE
    if not (0 <= src < W and 0 <= dst < W):
        raise ValueError(f"{MARK}: credit route {src} -> {dst}: a rank outside the {W}-rank world of the episode's regions has no credit part")
    # direction of the WRITE: the receiver (hand dst) writes into the sender (hand src)
    return Route("credit", dst, src, CREDIT_REGION, off, CREDIT_STRIDE, framed=False)


def credit_route_of(src: int, dst: int, segment: int, tp_world: int) -> Any:
    """The credit route of the hand-off ``src -> dst`` of ``segment`` (route.src = the receiver that writes, route.dst = the sender)."""
    return _credit(int(src), int(dst), int(segment), tp_world)


@dataclasses.dataclass
class BootWindows:
    """The opened regions of this rank (``regions[kind]`` = barlink DirectedRegion or a test fake with ``tensor``, ``peers``, ``sizes``)."""

    rank: int
    tp_world: int
    specs: Dict[str, Any]
    regions: Dict[str, Any]
    device: Any = None
    held: Dict[Tuple[str, str], Dict[str, Any]] = dataclasses.field(default_factory=dict)
    alias: Optional[Callable[[int, int, Any], Any]] = None
    #: the multi-sender geometry over ALL owners the capacity was planned with -- every rank plans an episode's regions with THIS one (the
    #: same offsets on every rank; formhp_pf2b_exec HostEnv.ms) -- and the capacity (state_reqs bounds the episode's requests)
    ms: Any = None
    capacity: Optional[Capacity] = None
    #: S5a: the ranks whose state part ends with the dense manifest (None = every rank but the host, the boot regions' reading; a V100 owner has
    #: none: its dense weights stream through the ``bulk`` lane)
    manifest_ranks: Optional[frozenset] = None

    def has_manifest(self, rank: int) -> bool:
        if int(rank) == 0:
            return False
        return True if self.manifest_ranks is None else int(rank) in self.manifest_ranks

    def own(self, kind: str) -> Any:
        reg = self.regions.get(kind)
        t = getattr(reg, "tensor", None) if reg is not None else None
        if t is None:
            raise KeyError(f"{MARK}: rank {self.rank} owns no {kind} region")
        return t

    def _kind_of(self, region: str) -> str:
        base = region.split("@as:", 1)[0]
        for k, s in self.specs.items():
            if s.name == base:
                return k
        raise KeyError(f"{MARK}: region {region!r} was not opened at boot")

    def view(self, route: Any, side: str) -> Any:
        """uint8 view of ``route``'s window bytes [offset, offset + nbytes) -- side "dst": this rank's own region (it must be route.dst),
        side "src": this rank's mapping of the destination's region (it must be route.src)."""
        if side not in ("dst", "src"):
            raise ValueError(f"side {side!r}")
        me = int(self.rank)
        # the route's bytes live in the DESTINATION's window: this rank sees them as its own (it is route.dst) or through its mapping (it
        # is route.src); ``side`` is accepted in both spellings the builders use (A: this rank's role, B: whose window) -- a rank that
        # is neither end has no view
        if me not in (int(route.dst), int(route.src)):
            raise ValueError(f"{MARK}: rank {me} is not the {side} of route {route.kind} {route.src}->{route.dst}")
        side = "dst" if me == int(route.dst) else "src"
        kind = self._kind_of(str(route.region))
        size = int(self.specs[kind].sizes[int(route.dst)])
        if int(route.offset) + int(route.nbytes) > size:
            raise ValueError(f"{MARK}: route {route.kind} {route.src}->{route.dst} [{route.offset}, +{route.nbytes}) beyond {size} B")
        reg = self.regions[kind]
        if side == "dst":
            return self.own(kind)[int(route.offset): int(route.offset) + int(route.nbytes)]
        z = getattr(reg, "peers", {}).get(int(route.dst))
        if z is None:
            raise KeyError(f"{MARK}: rank {me} has no bound edge into rank {route.dst} of {kind}")
        if hasattr(z, "dev_ptr"):
            alias = self.alias or _default_alias
            return alias(int(z.dev_ptr) + int(route.offset), int(route.nbytes), self.device)
        return z[int(route.offset): int(route.offset) + int(route.nbytes)]   # a test fake: the peer's tensor itself

    def window(self, kind: str, rank: int) -> Any:
        """The WHOLE boot region of ``kind`` of ``rank`` as this rank sees it (own tensor, or its mapping of a bound edge)."""
        if int(rank) == int(self.rank):
            return self.own(kind)
        from flliper.srt.formhp_pf2b_regions import Route

        n = int(self.specs[kind].sizes[int(rank)])
        return self.view(Route(kind, self.rank, int(rank), self.specs[kind].name, 0, n), "src")

    def credit_view(self, route: Any) -> Any:
        """The credit block of a hand-off ``route`` (route.segment names it): own when this rank is the SENDER (route.src: its credit words
        live in its window), the mapping of the sender's block when it is the receiver (it writes them)."""
        seg = int(getattr(route, "segment", -1))
        if seg < 0:
            raise ValueError(f"{MARK}: route {route.kind} {route.src}->{route.dst} names no segment (plan_regions sets it on hand / kv / state / aux)")
        cr = credit_route_of(int(route.src), int(route.dst), seg, self.tp_world)
        return self.view(cr, "dst" if int(self.rank) == int(cr.dst) else "src")

    # -- the dense manifest (host writes it into the card's state region tail before ARM; the card reads it on ARM) --------------------------
    def _manifest_view(self, rank: int) -> Any:
        mb = _al(int((self.capacity or Capacity()).manifest_bytes))
        n = int(self.specs["state"].sizes[int(rank)])
        if n < mb:
            raise KeyError(f"{MARK}: rank {rank} has no manifest area")
        w = self.window("state", int(rank))
        return w[n - mb: n]

    def write_manifest(self, rank: int, data: bytes) -> int:
        """HOST: ``data`` into ``rank``'s manifest area ([len | crc32 | rsv | data]; the header last). -> bytes written."""
        import zlib

        import torch

        v = self._manifest_view(int(rank))
        b = bytes(data)
        if MANIFEST_HDR + len(b) > int(v.numel()):
            raise ValueError(f"{MARK}: manifest of {len(b)} B beyond the area of {int(v.numel()) - MANIFEST_HDR} B (FLLIPER_FORMHP_PF2B_MANIFEST_KIB)")
        if b:
            v[MANIFEST_HDR: MANIFEST_HDR + len(b)].copy_(torch.frombuffer(bytearray(b), dtype=torch.uint8).to(v.device))
        hdr = len(b).to_bytes(4, "little") + (zlib.crc32(b) & 0xFFFFFFFF).to_bytes(4, "little") + bytes(8)
        v[:MANIFEST_HDR].copy_(torch.frombuffer(bytearray(hdr), dtype=torch.uint8).to(v.device))
        return MANIFEST_HDR + len(b)

    def manifest(self, rank: Optional[int] = None) -> Optional[bytes]:
        """CARD: its own manifest -> bytes, None when empty; a crc mismatch (the bytes not all landed yet) raises ValueError by name."""
        import zlib

        r = int(self.rank if rank is None else rank)
        v = self._manifest_view(r).cpu()
        n = int.from_bytes(bytes(v[:4].tolist()), "little")
        if n == 0:
            return None
        crc = int.from_bytes(bytes(v[4:8].tolist()), "little")
        if MANIFEST_HDR + n > int(v.numel()):
            raise ValueError(f"{MARK}: manifest header says {n} B, the area holds {int(v.numel()) - MANIFEST_HDR} B")
        b = bytes(v[MANIFEST_HDR: MANIFEST_HDR + n].numpy().tobytes())
        if zlib.crc32(b) & 0xFFFFFFFF != crc:
            raise ValueError(f"{MARK}: manifest of rank {r} fails its crc ({n} B) -- not all bytes landed yet")
        return b

    def zero_own(self, rank: Optional[int] = None, *, sync: bool = True) -> int:
        """Zero this rank's own PF2b regions (an episode starts on clean flag words), all but the dense manifest area. -> bytes zeroed.

        SYNCHRONOUS before the ARM is acked / sent (review H2): the zeros have LANDED before any partner may write the episode's first word.
        On a card the zeroing runs on a SIDE STREAM of its own and only that stream is waited on (``sync``) or its event kept in
        ``self.zero_event`` (``sync=False``: the host polls it, never blocks its forward thread) -- never ``torch.cuda.synchronize(device)``
        and never the current stream: a peer's round stream may sit in a flag wait, and waiting on it from the stage would deadlock (H1)."""
        if rank is not None and int(rank) != int(self.rank):
            raise ValueError(f"{MARK}: rank {self.rank} can only zero its own regions, not rank {rank}'s")
        n = 0
        mb = _al(int((self.capacity or Capacity()).manifest_bytes))
        side: Dict[Any, Any] = {}
        self.zero_event = None
        for kind, reg in self.regions.items():
            t = getattr(reg, "tensor", None)
            if t is None:
                continue
            if kind == "state" and self.has_manifest(int(self.rank)) and int(t.numel()) >= mb:
                t = t[: int(t.numel()) - mb]          # the manifest the host wrote for THIS episode's ARM stays
            if t.is_cuda:
                import torch

                s = side.get(t.device)
                if s is None:
                    s = side[t.device] = torch.cuda.Stream(device=t.device)
                with torch.cuda.stream(s):
                    t.zero_()
            else:
                t.zero_()
            n += int(t.numel())
        if side:
            import torch

            evs = []
            for s in side.values():
                if sync:
                    s.synchronize()
                else:
                    ev = torch.cuda.Event()
                    ev.record(s)
                    evs.append(ev)
            if evs:
                self.zero_event = _AllEvents(evs)
        return n

    def hold_as(self, v100_card: str, v100_bdf: str, kinds: Sequence[str] = ("req", "part", "hand", "kv", "state", "aux", "credit"),
                hold: Optional[Callable[[Any, str, int], Dict[str, Any]]] = None) -> Dict[str, Dict[str, Any]]:
        """Hold this rank's own regions AS the V100 ``v100_bdf`` (its BAR1 pages programmed for the V100's writes) -> kind -> descriptor
        ``{"kind": "bar1", bdf, bar1_offset, size}`` -- what the V100 peer needs to map them (handed over by the V100 join)."""
        if hold is None:
            from flliper.srt.layers.moe.formhp_v100_host import _hold_inbox_for as hold
        out: Dict[str, Dict[str, Any]] = {}
        for k in kinds:
            reg = self.regions.get(k)
            if reg is None or getattr(reg, "tensor", None) is None:
                continue
            d = hold(reg, str(v100_bdf), int(self.specs[k].sizes[self.rank]))
            self.held[(k, str(v100_card))] = d
            out[k] = d
        return out


def _default_alias(ptr: int, nbytes: int, device: Any) -> Any:
    import torch

    from flliper.srt.formhp_kv_elastic import _alias_bytes

    like = torch.empty(0, dtype=torch.uint8, device=device) if device is not None else torch.empty(0, dtype=torch.uint8)
    return _alias_bytes(int(ptr), int(nbytes), like)


_ST: Dict[str, Any] = {"bw": None, "why": "not opened"}


def install(bw: Optional[BootWindows], why: str = "") -> None:
    _ST["bw"] = bw
    _ST["why"] = why or ("-" if bw is not None else "not opened")


def get() -> Optional[BootWindows]:
    return _ST["bw"]


def why_not() -> str:
    return str(_ST["why"])


def reset_for_tests() -> None:
    install(None, "not opened")


def open_regions(cpu_group: Any, device: Any, specs: Mapping[str, Any], *, rank: int, tp_world: int, group_name: str = "",
                 opener: Optional[Callable[..., Any]] = None) -> Tuple[Optional[BootWindows], str]:
    """COLLECTIVE (every TP rank, same specs, same order): one directed region per kind with a nonzero size. -> (windows, '') or
    (None, reason). A region that does not open closes the ones before (the same verdict on every rank: the opener votes)."""
    if opener is None:
        from flliper.srt.distributed.device_communicators.barlink_user_region import open_directed_region as opener
    regs: Dict[str, Any] = {}
    why = ""
    for kind in ("req", "part", "hand", "kv", "state", "aux", "credit"):
        s = specs.get(kind)
        if s is None or not any(int(x) > 0 for x in s.sizes):
            continue
        rep: Dict[str, Any] = {}
        try:
            r = opener(cpu_group, device, list(s.sizes), list(s.edges), name=s.name, group=group_name, report=rep)
        except Exception as exc:  # noqa: BLE001 -- a local failure inside the collective: named
            r = None
            rep.setdefault("stage", "exception")
            rep.setdefault("reason", f"{type(exc).__name__}: {exc}")
        if r is None:
            why = f"{s.name}: {rep.get('stage', '?')}: {rep.get('reason', 'no reason reported')}"
            break
        regs[kind] = r
    if why:
        for r in regs.values():
            close = getattr(r, "close", None)
            if close is not None:
                try:
                    close()
                except Exception:  # noqa: BLE001
                    pass
        return None, why
    return BootWindows(rank=int(rank), tp_world=int(tp_world), specs=dict(specs), regions=regs, device=device), ""


class _AllEvents:
    """``query()`` True when every side-stream event of a zeroing has completed (the host polls it, formhp_pf2b_exec ARM)."""

    def __init__(self, evs: Sequence[Any]):
        self.evs = list(evs)

    def query(self) -> bool:
        return all(e.query() for e in self.evs)


def publish_household(specs: Mapping[str, Any], get_haus: Optional[Callable[[int], Any]] = None) -> Dict[int, float]:
    """The regions' bytes per card as the household owner ``pf2b-regions`` (a measurement; never decides). Card index = TP rank."""
    if get_haus is None:
        try:
            from flliper.srt import formhp_vram_haus as _vh

            get_haus = _vh.get if _vh.enabled() else (lambda _c: None)
        except Exception:  # noqa: BLE001
            return {}
    per: Dict[int, float] = {}
    for s in specs.values():
        for r, n in enumerate(s.sizes):
            per[r] = per.get(r, 0.0) + float(n) / MIB
    done: Dict[int, float] = {}
    for r, mib in per.items():
        try:
            h = get_haus(int(r))
        except Exception:  # noqa: BLE001
            h = None
        if h is not None:
            h.measure(owners={"pf2b-regions": float(mib)}, src={"pf2b-regions": "boot regions (formhp_pf2b_boot)"})
            done[r] = mib
    return done


#: formhp-haus3080-1109 PF2B-REGIONS-REBOOK: what the rebook did on this rank (the FEATURE-EFFECT line of the household reads ``mib``)
REBOOK: Dict[str, Any] = {"n": 0, "mib": 0.0, "old_mib": 0.0, "entry": "", "why": ""}
#: the ledger entry names of the regions' booking (formhp_plan: the host's runtime item, a TP peer's term)
LEDGER_NAMES = ("runtime: pf2b stage regions (formhp_pf2b_boot)", "pf2b stage regions")


def rebook_on() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_PF2B_REGIONS_REBOOK.get())
    except Exception:  # noqa: BLE001
        return str(os.environ.get("FLLIPER_FORMHP_PF2B_REGIONS_REBOOK", "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def rebook_ledger(rank: int, opened_bytes: int, why: str, ledger: Any = None) -> Optional[Tuple[float, float]]:
    """formhp-haus3080-1109 PF2B-REGIONS-REBOOK (booking = what is really allocated): the plan booked the regions BEFORE the pools were sized
    (``planned_bytes``); at boot_open this rank's entry is set to the bytes the regions really took -- 0 = released when they did not open. 230v7x6
    (4a0f9ca61): "FORMHP-PF2B-REGIONS NOT opened on rank 0/1/2" while the ledger booked 2146 MiB on the 5090 and 1058 MiB on each 3080 -> SELFTEST
    "booked=24104 used=21826 delta=-2279 over-booked" (3080: -1363), CHUNK-FIT "physical room 173 MiB = NVML total - booked ..." with 3088 MiB free, the
    household's free above the plan line 173 MiB -> 192-row chunks lent rows (victims) and ran 64-row passes. The KV pool keeps what it was sized to (the
    post-pool reserve stays free): the bytes go to the chunk room / experts through the household. -> (old MiB, new MiB) or None (no ledger / no entry /
    switch off). Never raises."""
    if not rebook_on():
        return None
    try:
        if ledger is None:
            from flliper.srt import formhp_vram_ledger as _fvl

            ledger = _fvl.current()
        if ledger is None:
            return None
        with ledger._lock:
            ent = next(((n, ledger.entries[n]) for n in LEDGER_NAMES if n in ledger.entries), None)
        if ent is None:
            return None
        name, e = ent
        old = float(e.mib)
        new = max(0.0, float(opened_bytes) / MIB)
        if abs(new - old) < 0.5:
            return old, new
        if new <= 0.0:
            ledger.release(name)
        else:
            ledger.book(name, new, e.phase, f"formhp_pf2b_boot: the regions opened ({why})")
        REBOOK.update(n=int(REBOOK["n"]) + 1, mib=float(old - new), old_mib=old, entry=name, why=str(why))
        logger.info("%s REBOOK rank=%d entry='%s' booked %.0f -> %.0f MiB (%s): the ledger books what the regions really hold -- %.0f MiB back to the "
                    "card's room (CHUNK-FIT physical room, household free); FLLIPER_FORMHP_PF2B_REGIONS_REBOOK=0 = the plan's booking stands",
                    MARK, int(rank), name, old, new, why, old - new)
        if int(rank) == 0 and old - new > 0.5:
            try:   # formhp-surplus-1109 F2: the REBOOK is an EVENT (bytes the plan booked were not taken) -- the host's freed bytes become expert rows (mode 7: no "household free")
                from flliper.srt import formhp_vram_haus as _vh

                _vh.BOSS.surplus_event("rebook", why=f"{old - new:.0f} MiB of the regions' booking")
            except Exception:  # noqa: BLE001 -- the bytes stay free; the next event takes them
                pass
        return old, new
    except Exception as exc:  # noqa: BLE001 -- an instrument of the booking: named, the plan's booking stands
        logger.warning("%s REBOOK rank=%d failed: %s: %s (the plan's booking stands)", MARK, int(rank), type(exc).__name__, exc)
        return None


def opened_bytes(bw: Any, specs: Mapping[str, Any], rank: int) -> int:
    """review-haus3080-1109 F1: the bytes the opened regions REALLY allocate on this rank -- each region's VMM allocation (``DirectedRegion.own``
    = (dptr, handle, size): ``vmm_alloc`` rounds every region up to the card's granularity, a non-owner rank holds a one-granule dummy), not the
    payload ``sizes[rank]`` (up to one 2 MiB granule less per region: the ledger would book less than is allocated). A region without ``own``
    (test fake) counts its payload size."""
    n = 0
    regions = getattr(bw, "regions", None) or {}
    for kind, reg in regions.items():
        own = getattr(reg, "own", None)
        try:
            sz = int(own[2]) if own is not None and len(own) >= 3 else -1
        except Exception:  # noqa: BLE001
            sz = -1
        if sz < 0:
            sp = specs.get(kind)
            sz = int(sp.sizes[int(rank)]) if sp is not None else 0
        n += max(0, sz)
    if not regions:
        n = int(sum(int(sp.sizes[int(rank)]) for sp in specs.values()))
    return int(n)


def _every_seat(ms_or_base: Any) -> Tuple[int, ...]:
    base = getattr(ms_or_base, "base", ms_or_base)
    return tuple(sorted((int(base.host_rank), *(int(p) for p in base.peers))))


def flag_set(rep: Any, key: str) -> bool:
    """A handshake reply flag (1 / True = set; absent / unreadable = not set)."""
    try:
        return int((rep or {}).get(key, 0) or 0) == 1
    except (TypeError, ValueError):
        return False


#: the handshake reply flag of a seat that runs an OWNER SERVICE during a PF2b stage episode (it reads the request rows senders write into its owner window and
#: answers with its tier's partial: formhp_pf2b_sender.make_owner_service). Same pattern as ``pf2b_stage`` / ``pf2b_lease`` / ``pf2b_end2``; set by the peer only
#: while its owner service runs (decision 10.11.: exactly this name).
OWNER_FLAG = "pf2b_owner"


def seatless_ranks(replies: Sequence[Any] = ()) -> frozenset:
    """z1b26-1115 (boot Z1B25 109cc2feee, D log ..._1116_031551.D.log Z.47908: ``episode=5 refused: regions not lent: ... card 3: household refused 323 MiB`` although "plan uses no V100; unused seats [3, 4]"): the ranks whose
    handshake is the SEATLESS reply of a world member PF2b names no stage on (formhp_pf2b_stagesvc.member_reply, LA14f: ``pf2b_stage`` 0, ``pf2b_owner`` 0, ``pf2b_lease`` 0, ``pf2b_unused_ok`` 1) -- an ordinary scheduler rank
    with no stage service, no owner service and no region. In the member world such a rank is a TP rank (``rank < tp_world``) and was made an owner for that alone."""
    out = set()
    for rep in replies or ():
        try:
            r = int((rep or {}).get("rank", -1))
        except (TypeError, ValueError):
            continue
        if r >= 0 and flag_set(rep, "pf2b_unused_ok") and not flag_set(rep, OWNER_FLAG) and not flag_set(rep, "pf2b_stage") and not flag_set(rep, "pf2b_lease"):
            out.add(r)
    return frozenset(out)


def episode_owner_ranks(ms_full: Any, tp_world: int, replies: Sequence[Any] = ()) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """(owners, excluded) of ONE stage episode: the ranks that own experts and send MoE windows. formhp-pf2bswmm-1110 (7xc4d, owners=(0,1,2,3,4)): every seat of the
    exchange geometry was made an owner AND a sender, the V100s too -- the plan then wrote request rows to the V100 seats (nobody reads them: ``OwnerService`` ran on
    the TP ranks only) and the 3080 ARM refused at "window views" (a window of the V100 without a provider). Now: every TP rank (rank < tp_world: the stage service
    runs the owner service) plus every partner seat whose handshake reply carries ``pf2b_owner`` = 1 (:data:`OWNER_FLAG`); no card is named here, a V100 joins
    by itself once it reports it. A seat that does not stays out: no window is planned for it, no row is written to it."""
    every = _every_seat(ms_full)
    declared = set()
    for rep in replies or ():
        try:
            r = int((rep or {}).get("rank", -1))
        except (TypeError, ValueError):
            r = -1
        if r >= 0 and flag_set(rep, OWNER_FLAG):
            declared.add(r)
    seatless = seatless_ranks(replies)   # z1b26-1115: a TP rank of the member world that runs no owner service (the unnamed V100 members) is no owner
    owners = tuple(r for r in every if (r < int(tp_world) and r not in seatless) or r in declared)
    return owners, tuple(r for r in every if r not in owners)


def restrict_owners(ms_full: Any, owners: Sequence[int]) -> Any:
    """``ms_full`` (every seat an owner and sender) restricted to ``owners``: the same base (window budget, sizes), the TP ranks' offsets unchanged (ascending order,
    the V100 blocks come last)."""
    import dataclasses as _dc

    every = _every_seat(ms_full)
    own = tuple(sorted(int(o) for o in owners))
    return _dc.replace(ms_full, senders=own, owner_ranks=None if own == every else own)


def boot_geometry(base_geometry: Any, tp_world: int) -> Tuple[Any, Any]:
    """(``ms_full``, ``ms_boot``): the geometry with every seat an owner (the budget lift of :func:`all_owner_geometry`) and the one the boot regions are sized with
    -- the TP ranks only; a partner seat joins an episode through its handshake flag (:func:`episode_owner_ranks`)."""
    ms_full = all_owner_geometry(base_geometry)
    try:
        tp = tuple(r for r in _every_seat(ms_full) if r < int(tp_world))
        return ms_full, (ms_full if tp == _every_seat(ms_full) else restrict_owners(ms_full, tp))
    except Exception:  # noqa: BLE001 -- a geometry without host / peers (a bare unit test): every seat, as before
        return ms_full, ms_full


def owners_line(ms: Any) -> str:
    """``owners=0,1,2 excluded=3,4(why=no_owner_service)`` of a geometry (the FORMHP-PF2B-REGIONS and FORMHP-PF2B-RUN lines name it)."""
    owners = tuple(int(o) for o in getattr(ms, "owners", ()))
    base = getattr(ms, "base", None)
    every = tuple(sorted((int(base.host_rank), *(int(p) for p in base.peers)))) if base is not None else owners
    ex = tuple(r for r in every if r not in owners)
    return (f"owners={','.join(map(str, owners)) or '-'} excluded=" + (f"{','.join(map(str, ex))}(why=no_owner_service)" if ex else "-"))


def uncovered_experts(ms: Any, live_map: Any) -> Optional[str]:
    """formhp-pf2bswmm-1110: a seat that serves no owner service (:func:`episode_owner_ranks`) gets no request row in a stage episode, so ITS tier's experts
    would be dropped from every MoE sum (a wrong answer, silent). None = every tier of the live map is covered by an owner; else the refusal text
    (the episode then runs today's path). ``live_map.host_tables()[0]`` = the tier of every (layer, expert)."""
    base = getattr(ms, "base", None)
    if base is None or live_map is None:
        return None
    owners = set(int(o) for o in getattr(ms, "owners", ()))
    peers = sorted(int(p) for p in base.peers)
    gone = [(i, r) for i, r in enumerate(peers) if r not in owners]
    if not gone:
        return None
    try:
        import numpy as _np

        from flliper.srt.formhp_placement import peer_tier

        tier_of = live_map.host_tables()[0]
        tier_of = _np.asarray(tier_of.cpu() if hasattr(tier_of, "cpu") else tier_of)
        held = [(r, int((tier_of == int(peer_tier(i))).sum())) for i, r in gone]
    except Exception as exc:  # noqa: BLE001 -- cannot tell: never claim coverage
        return f"owner coverage unknown ({type(exc).__name__}: {str(exc)[:80]})"
    bad = [(r, n) for r, n in held if n > 0]
    if not bad:
        return None
    return ("owner coverage: " + ", ".join(f"rank {r} holds {n} experts" for r, n in bad) + f" but serves no owner service ({owners_line(ms)}): a stage "
            "episode would drop their partials -- the seat joins by itself once its handshake carries pf2b_owner = 1 (its owner service runs)")


def stage_cards_without_role(ms: Any, ranks: Sequence[int]) -> Optional[str]:
    """formhp-pf2bswmm-1110: every card that runs a stage of the plan sends MoE windows to the owners, so it must be a sender of the geometry; a seat that serves no
    owner service is none (:func:`episode_owner_ranks`) -- its stage would write into windows nobody planned. None = all there; else the refusal text."""
    senders = set(int(x) for x in getattr(ms, "senders", ()) or ())
    if not senders:
        return None
    lack = sorted({int(r) for r in ranks} - senders)
    if not lack:
        return None
    return (f"stage card rank {','.join(map(str, lack))} is no sender of the stage geometry ({owners_line(ms)}): its seat serves no owner service "
            "(handshake pf2b_owner != 1) -- a plan that puts a stage there waits for the seat to report it")


def all_owner_geometry(base_geometry: Any) -> Any:
    """MultiSenderGeometry over the LIVE exchange geometry with EVERY seat an owner and a sender (the full set; :func:`restrict_owners` cuts an episode's subset out of
    it). Its windows live in the PF2b regions, not in the exchange window: the geometry's own budget check (each window <= base.window_bytes) is lifted to what four
    foreign senders need (measured: owner window 170.4 MB against the live 167.8 MB window at depth 4 -- the check would refuse every boot otherwise) -- for the
    full set, so every subset fits."""
    import dataclasses as _dc

    from flliper.srt.layers.moe.formhp_exchange_multi import MultiSenderGeometry

    owners = tuple(sorted((int(base_geometry.host_rank), *(int(p) for p in base_geometry.peers))))
    n_foreign = max(1, len(owners) - 1)
    need = max(int(base_geometry.window_bytes), n_foreign * int(base_geometry.required_peer_window_bytes),
               int(base_geometry.required_host_window_bytes))
    base = base_geometry if need <= int(base_geometry.window_bytes) else _dc.replace(base_geometry, window_bytes=need)
    try:
        return MultiSenderGeometry(base=base, senders=owners)
    except Exception:  # noqa: BLE001 -- a sender inbox larger still: lift to the larger of both, once
        big = max(need, 2 * need)
        return MultiSenderGeometry(base=_dc.replace(base_geometry, window_bytes=big), senders=owners)


def episode_regions_on() -> bool:
    """``FLLIPER_FORMHP_PF2B_EPISODE_REGIONS`` (default ON, 09.11.: the boot regions held ~2 GiB on the 5090 and ~1 GiB per 3080 for the whole
    run -- against and "VRAM zentral"): nothing is opened at boot; every episode opens its
    regions out of a lease of the central decider (formhp_pf2b_epreg / formhp_pf2b_lease) and frees them at its end. 0 = the boot regions of
    before (an emergency switch)."""
    return str(os.environ.get("FLLIPER_FORMHP_PF2B_EPISODE_REGIONS", "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _gather_bdfs(group: Any, device: Any, rank: int, tp_world: int, gather: Optional[Callable[[str], Sequence[str]]] = None) -> Dict[int, str]:
    """Every TP rank's BDF (ONE all_gather_object over the TP cpu group at boot -- the episodes need no collective). -> {rank: bdf}."""
    from flliper.srt import formhp_pf2b_epreg as EPR

    own = ""
    try:
        own = EPR.CudaDriver.bdf(device) if device is not None else ""
    except Exception:  # noqa: BLE001
        own = ""
    if gather is None:
        import torch.distributed as dist

        out: List[Any] = [None] * int(tp_world)
        dist.all_gather_object(out, own, group=getattr(group, "cpu_group", None))
        got = [str(x or "") for x in out]
    else:
        got = [str(x or "") for x in gather(own)]
    return {r: b for r, b in enumerate(got) if b}


def boot_open(group: Any, device: Any, base_geometry: Any, *, rank: int, tp_world: int, host_rank: int = 0,
              peer_cards: Sequence[Any] = (), opener: Optional[Callable[..., Any]] = None,
              gather: Optional[Callable[[str], Sequence[str]]] = None) -> Optional[Any]:
    """formhp_construct (every TP rank, after the exchange link); never raises.

    DEFAULT (``episode_regions_on``): NOTHING is allocated -- the all-owner geometry, the capacity limits and every TP rank's BDF (one boot
    gather) go into a formhp_pf2b_epreg.EpisodeConfig (``get()``); each episode opens its own regions. The plan's boot booking of the regions
    (formhp_plan.pf2b_regions_mib) is 0 in this mode; a ledger entry left from an older plan is released (rebook to 0).
    ``FLLIPER_FORMHP_PF2B_EPISODE_REGIONS=0``: the boot regions of before (collective open, held AS each external card)."""
    if int(rank) == int(host_rank):
        # formhp-pf2b-v100relay-1128 (300): the host's switch for the V100 hand-offs through pinned host memory, written before any episode
        # (behind a sweep of an earlier server's relay files); every end of an edge reads it at its ARM (formhp_pf2b_relay)
        try:
            from flliper.srt import formhp_pf2b_relay as _rl

            logger.info("%s", _rl.host_boot())
        except Exception as exc:  # noqa: BLE001 -- no switch file = no relay: the mapped slot as before
            logger.warning("%s relay switch not written (%s: %s)", MARK, type(exc).__name__, str(exc)[:160])
    if regions_on() and episode_regions_on():
        try:
            from flliper.srt import formhp_pf2b_epreg as EPR

            ms_full, ms_all = boot_geometry(base_geometry, tp_world)
            cap = Capacity.from_env()
            bdfs = _gather_bdfs(group, device, rank, tp_world, gather)
            cfg = EPR.EpisodeConfig(rank=int(rank), tp_world=int(tp_world), host_rank=int(host_rank), ms=ms_all, capacity=cap,
                                    device=device, bdfs=bdfs, ms_full=ms_full)
        except Exception as exc:  # noqa: BLE001 -- the same on every rank (same geometry, same env): PF2b stays off, named
            install(None, f"episode config: {type(exc).__name__}: {exc}")
            rebook_ledger(rank, 0, "episode config failed")
            logger.warning("%s NOT armed: episode config failed (%s: %s) -- PF2b stays off", MARK, type(exc).__name__, exc)
            return None
        install(cfg)
        rebook_ledger(rank, 0, "regions per episode (formhp_pf2b_epreg): nothing held at boot")
        logger.info("%s ON rank=%d per-episode (nothing opened at boot; every episode leases, opens, holds and frees its own region) %s "
                    "bdfs=%s state_reqs=%d manifest_kib=%d", MARK, rank, owners_line(ms_all),
                    ",".join(f"{r}:{b}" for r, b in sorted(bdfs.items())) or "-", int(cap.state_reqs), int(cap.manifest_bytes) // 1024)
        return cfg
    if not regions_on():
        rebook_ledger(rank, 0, "FLLIPER_FORMHP_PF2B_REGIONS=0")
        install(None, "FLLIPER_FORMHP_PF2B_REGIONS=0")
        logger.info("%s off (FLLIPER_FORMHP_PF2B_REGIONS=0): PF2b episodes refuse ('regions off')", MARK)
        return None
    try:
        from flliper.srt.layers.moe.formhp_exchange_multi import MultiSenderGeometry

        _ms_full, ms_all = boot_geometry(base_geometry, tp_world)
        cap = Capacity.from_env()
        specs = capacity_specs(ms_all, tp_world, host_rank=host_rank, cap=cap)
    except Exception as exc:  # noqa: BLE001 -- the same on every rank (same geometry, same env): nobody opens
        install(None, f"capacity: {type(exc).__name__}: {exc}")
        rebook_ledger(rank, 0, "capacity plan failed")
        logger.warning("%s NOT opened: capacity plan failed (%s: %s) -- PF2b stays off", MARK, type(exc).__name__, exc)
        return None
    bw, why = open_regions(getattr(group, "cpu_group", None), device, specs, rank=rank, tp_world=tp_world,
                           group_name=getattr(group, "unique_name", ""), opener=opener)
    if bw is None:
        install(None, why)
        rebook_ledger(rank, 0, f"not opened: {str(why)[:120]}")
        logger.warning("%s NOT opened on rank %d: %s (%s) -- PF2b stays off, every episode runs today's path", MARK, rank, why,
                       specs_line(specs))
        return None
    held = []
    for c in peer_cards or ():
        bdf = str(getattr(c, "bdf", "") or "")
        if not bdf:
            continue
        name = str(getattr(c, "name", "") or bdf)
        try:
            bw.hold_as(name, bdf)
            held.append(name)
        except Exception as exc:  # noqa: BLE001 -- that V100 cannot write into this rank's regions: its episodes refuse
            logger.warning("%s rank %d: regions not held as %s (%s): %s: %s", MARK, rank, name, bdf, type(exc).__name__, exc)
    bw.ms, bw.capacity = ms_all, cap
    try:   # the booking (formhp_plan, before the KV sizing) against what really opened: an excess is an unbooked peak, named
        n_own = len(ms_all.owners)
        mine = sum(int(sp.sizes[int(rank)]) for sp in specs.values())
        booked = planned_bytes(int(rank) == int(host_rank), n_owners=n_own, exchange_window_bytes=int(base_geometry.window_bytes),
                               tp_world=tp_world, cap=cap)
        if mine > booked:
            logger.warning("%s rank %d: the regions take %.1f MiB, the plan booked %.1f MiB -- %.1f MiB UNBOOKED (raise the booking: "
                           "formhp_pf2b_boot.planned_bytes)", MARK, rank, mine / MIB, booked / MIB, (mine - booked) / MIB)
        # formhp-pfwidth-1109 F-A: the plan books only what is held (booking_blocked_why). Regions that open although the plan did NOT book them
        # (e.g. the credit precondition got fixed but the device smoke is not given) are an unbooked peak -- named here, not hidden.
        blocked = booking_blocked_why(tp_world=int(tp_world), cap=cap)
        if blocked and str(os.environ.get("FLLIPER_FORMHP_PF2B_REGIONS_BOOK", "1") or "1").strip().lower() not in ("0", "false", "no", "off"):
            logger.warning("%s rank %d: the regions OPENED (%.1f MiB) but the plan did not book them (%s) -- UNBOOKED peak; give the smoke "
                           "(FLLIPER_FORMHP_PF2B_DEVICE_SMOKE) or close the regions", MARK, rank, mine / MIB, blocked)
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.warning("%s booking check failed: %s: %s", MARK, type(exc).__name__, exc)
    install(bw)
    try:
        rebook_ledger(rank, opened_bytes(bw, specs, rank), "opened")
    except Exception:  # noqa: BLE001 -- named inside
        pass
    pub = publish_household(specs) if int(rank) == int(host_rank) else {}
    logger.info("%s ON rank=%d %s held_as=%s household=%s (boot regions of the PF2b stage pipeline; an episode plan must fit them)",
                MARK, rank, specs_line(specs), ",".join(held) or "-", ",".join(f"{r}:{m:.0f}" for r, m in sorted(pub.items())) or "-")
    return bw


#: the host's episode context from formhp_construct (the cascade driver whose records an episode holds back, formhp_lendack "pf2b"); the
#: model facts the V100 offer carries (R3-2: DFLASH capture layers, rope theta), registered at the boot hook (before the V100 join)
_HOST: Dict[str, Any] = {"cascade": None, "control": None, "aux_ids": None, "rope_theta": None, "rope_type": None, "model_facts": None}

#: formhp-pf2b-v100gate-1126 (268): the model CONVENTIONS a V100 stage re-implements with its own kernels and must therefore be TOLD, never assume.
#: Z1D60 / Z1D61 (26.11.): the NF checkpoint's ``output_gate_type`` is "sigmoid" (the GDN's gated RMSNorm multiplies by sigmoid(z)); the V100 stage
#: called the wheel's norm kernel with the kernel's default "swish" (z * sigmoid(z)) -- every GDN layer on a V100 answered a different vector.
MODEL_FACT_KEYS = ("gdn_gate", "hidden_act", "norm_topk_prob", "rms_norm_eps")


def model_facts_of(inner: Any) -> Dict[str, Any]:
    """The conventions of the loaded model (``model_runner.model.model``): ``gdn_gate`` = the activation the GDN layers' gated norm REALLY uses
    (``linear_attn.norm.activation`` of the first GDN layer -- the module: what the 5090 / 3080 compute; on a rank without a GDN module the
    config's ``output_gate_type`` the module is built from), ``hidden_act``,
    ``norm_topk_prob``, ``rms_norm_eps`` from the text config. A fact that cannot be read is LEFT OUT (the V100 side names its default). Never raises."""
    out: Dict[str, Any] = {}
    try:
        for layer in (getattr(inner, "layers", None) or ()):
            la = getattr(layer, "linear_attn", None)
            norm = getattr(la, "norm", None)
            if norm is None:
                continue
            act = getattr(norm, "activation", None) or getattr(la, "output_gate_type", None)
            if act:
                out["gdn_gate"] = str(act).lower()
            break
    except Exception:  # noqa: BLE001
        pass
    cfg = getattr(inner, "config", None)
    if "gdn_gate" not in out:
        # (268b) a rank that holds no GDN module (a Form B expert peer, a V100 seat's process -- Z1D62: TP1..TP4 "gdn_gate NOT read",
        # and the V100 seats' boot spec is written from THEIR process: "GDN-GATE ... NOT told by the host") reads what the module would be built
        # from: the text config's ``output_gate_type`` (models/qwen3_5.py: RMSNormGated(activation=config.output_gate_type); None = the norm's "swish")
        try:
            if cfg is not None and hasattr(cfg, "output_gate_type"):
                out["gdn_gate"] = str(getattr(cfg, "output_gate_type") or "swish").lower()
        except Exception:  # noqa: BLE001
            pass
    for key, cast in (("hidden_act", str), ("norm_topk_prob", bool), ("rms_norm_eps", float)):
        try:
            v = getattr(cfg, key, None)
            if v is not None:
                out[key] = cast(v)
        except Exception:  # noqa: BLE001
            pass
    return out


def host_model_facts() -> Dict[str, Any]:
    """The registered model facts ({} before :func:`register_model` / when nothing could be read) -- the offer's and the boot spec's ``model``."""
    return dict(_HOST.get("model_facts") or {})


def register_host(*, cascade: Any = None, control: Any = None) -> None:
    """``control`` (z1b25-1115): the host's ``HostControl`` (``parts.host.control``) -- the record channel of the episode's LEND / ARM / GO / END records. ``FormhpHostRuntime`` has no ``control`` attribute
    and neither has the exchange, so ``formhp_pf2b_exec._default_env`` found None there for every episode (boot Z1B24 2950f06f4d, episode 5 = the first to get as far as ``lend``: "refused: no control channel")."""
    _HOST["cascade"] = cascade
    _HOST["control"] = control


def register_model(model_runner: Any) -> None:
    """formhp_construct (every TP rank, at the regions' boot hook -- the model is loaded, the V100 join comes later): the DFLASH capture ids
    (the model's ``_dflash_completed_layer_ids``) and rope theta for :func:`pf2b_offer`. Never raises."""
    try:
        inner = getattr(getattr(model_runner, "model", None), "model", None)
        ids = getattr(inner, "_dflash_completed_layer_ids", None)
        _HOST["aux_ids"] = sorted(int(i) for i in ids) if ids else []
    except Exception:  # noqa: BLE001
        _HOST["aux_ids"] = None
    try:
        hf = getattr(getattr(model_runner, "model_config", None), "hf_config", None)
        th = getattr(hf, "rope_theta", None)
        if th is None:
            rp = getattr(hf, "rope_parameters", None) or getattr(hf, "rope_scaling", None) or {}
            th = rp.get("rope_theta") if isinstance(rp, dict) else None
        _HOST["rope_theta"] = float(th) if th is not None else None
        # formhp-pf2b-qsarunner-1109 R4: the rope scaling kind (formhp_pf2b_qsa.rope_limit: a scaled rope that is not staged YaRN has no V100 port)
        _rs = getattr(hf, "rope_parameters", None) or getattr(hf, "rope_scaling", None) or {}
        _HOST["rope_type"] = (_rs.get("rope_type") or _rs.get("type")) if isinstance(_rs, dict) else None
    except Exception:  # noqa: BLE001
        _HOST["rope_theta"] = None
        _HOST["rope_type"] = None
    # formhp-pf2b-v100gate-1126 (268): the conventions a V100 stage has to be told (the GDN norm's gate first)
    facts = model_facts_of(getattr(getattr(model_runner, "model", None), "model", None))
    _HOST["model_facts"] = facts or None
    logger.info("FORMHP-PF2B-MODELFACTS host: %s (what a V100 stage is told about the model: the GDN norm's output gate, the MLP activation, the "
                "router's top-k renormalisation, the norm eps%s)", " ".join(f"{k}={facts[k]}" for k in MODEL_FACT_KEYS if k in facts) or "NONE READ",
                "" if "gdn_gate" in facts else " -- gdn_gate NOT read: the V100 stage takes its named default")


def pf2b_offer(geometry: Any, v100_rank: int) -> Dict[str, Any]:
    """R3-2 (formhp_v100_host.build_handshake, the STATIC part of the PF2b offer): ``layer_kinds`` (server_args.declared_layer_kinds: True = full
    attention / QSA), ``dflash_layers`` (the capture ids, None = not known at the join), ``rope_theta``, ``regions_per_episode``. S5a (H4, "VRAM fein
    nach Bedarf"): there is NO window size in the offer any more (no ``window_bytes``) -- a V100 owner's windows are sized per EPISODE from the layout
    (formhp_pf2b_epreg.layout), granted by the Hauptverteiler in the LEND and freed at the episode's END; nothing is pinned at the join. The
    REGIONS come with every ARM (the ARM's region / part cells) -- ``"regions_per_episode": 1`` says so."""
    kinds = None
    try:
        from flliper.srt.runtime_context import get_server_args

        lk = get_server_args().declared_layer_kinds()
        kinds = [bool(x) for x in lk] if lk is not None else None
    except Exception:  # noqa: BLE001 -- no global server args (unit test / early): None, the V100 takes its checkpoint's
        kinds = None
    offer = {"regions_per_episode": int(episode_regions_on()), "layer_kinds": kinds, "dflash_layers": _HOST.get("aux_ids"), "rope_theta": _HOST.get("rope_theta"),
             "lease_board": "LEND record (formhp_pf2b_order OP_LEND) -- answer it with an ack; the TP regions come in the ARM"}
    if _HOST.get("model_facts"):
        offer["model"] = host_model_facts()        # (268) the episode specs the peer builds carry the same facts as the boot spec below
    # pf2bspec-b2-1113: the seat's BOOT SPEC (its card's range of the fixed layer split) -- the peer reads it before its boot capture (V100Peer._start_stage ->
    # formhp_pf2b_compute_1cat.set_boot_spec); nobody wrote it before (boot E4b: "BOOT-SPEC none", "BOOT-CAPTURE refused: no boot spec"). No spec = no key: the peer's named refusal.
    from flliper.srt import formhp_pf2b_bootspec as _bs

    spec, why = _bs.boot_spec_for_rank(geometry, int(v100_rank))
    if spec is not None:
        offer["boot_spec"] = spec
    else:
        logger.info("FORMHP-PF2B-BOOTSPEC rank %d: the offer carries no boot_spec (%s)", int(v100_rank), why)
    return offer


def host_cascade() -> Any:
    return _HOST["cascade"]


def host_control() -> Any:
    return _HOST["control"]


def install_config(*, rank: int, tp_world: int, host_rank: int = 0, geometry: Any, device: Any = None,
                   bdfs: Optional[Dict[int, str]] = None, driver_factory: Optional[Callable[[], Any]] = None,
                   capacity: Optional[Capacity] = None) -> Any:
    """S5a (Ein Code, step 2): the per-episode region config of a process that has NO boot collective -- a V100 rank (its own process; ``boot_open``
    needs the TP group's all_gather). The same ``EpisodeConfig`` ``boot_open`` installs (default per-episode mode: nothing is opened, every episode
    leases / opens / holds / frees its own region), built from the handshake instead: ``geometry`` = the host's exchange geometry (a
    FormhpExchangeGeometry or a dict of its fields), ``bdfs`` = the BDFs this process knows ({its own rank: its own BDF}; the other ranks' BDFs come
    with the LEND / the ARM), ``driver_factory`` = the card profile's region driver (formhp_card_profile.CardProfile.make_region_driver).
    Installs it (``get()``) and returns it; raises by name (the caller refuses the stage service)."""
    import dataclasses as _dc

    from flliper.srt import formhp_pf2b_epreg as EPR

    if isinstance(geometry, dict):
        from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry

        names = {f.name for f in _dc.fields(FormhpExchangeGeometry)}
        d = {k: v for k, v in geometry.items() if k in names}
        d["peers"] = tuple(int(p) for p in d["peers"])
        geometry = FormhpExchangeGeometry(**d)
    ms_all = all_owner_geometry(geometry)
    cap = capacity or Capacity.from_env()
    cfg = EPR.EpisodeConfig(rank=int(rank), tp_world=int(tp_world), host_rank=int(host_rank), ms=ms_all, capacity=cap, device=device,
                            bdfs={int(r): str(b) for r, b in (bdfs or {}).items()}, driver_factory=driver_factory,
                            ms_full=ms_all)   # pf2bswmm: the seat's geometry IS the full one (every seat an owner); the ARM's owner cell cuts the episode's out of it (apply_order_owners)
    install(cfg)
    logger.info("%s ON rank=%d per-episode (seat config, no boot collective: nothing opened; every episode leases, opens, holds and frees its own region) "
                "owners=%s bdfs=%s state_reqs=%d manifest_kib=%d", MARK, int(rank), tuple(getattr(ms_all, "owners", ())),
                ",".join(f"{r}:{b}" for r, b in sorted(cfg.bdfs.items())) or "-", int(cap.state_reqs), int(cap.manifest_bytes) // 1024)
    return cfg
