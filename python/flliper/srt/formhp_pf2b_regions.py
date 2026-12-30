"""formhp-pf2b-runner-1108 S1e (part 1): the REGION PLAN of the stage pipeline -- which directed BAR1 regions every rank opens, how large, with which
edges, and which route a put of each kind takes.

Today (formhp_transport.select_exchange_link) the exchange opens two directed regions over the TP ranks (5090 + two 3080) with
``barlink_user_region.open_directed_region(cpu_group, dev, sizes, edges, name=...)``: "formhp-exchange" (host -> peer request windows, edges
(host, p)) and "formhp-exchange-up" (peer -> host partial inbox, edges (p, host)). The V100 sit behind another driver: the 5090 maps their BAR1
windows (formhp_v100_host.PeerBar1Mapping) and holds its inbox "as" the V100 (dmabuf holder).

The stage pipeline has up to three senders (every card with a segment) and stage hand-offs, so it needs (all sizes from the pure geometries,
``formhp_exchange_multi.MultiSenderGeometry`` and ``formhp_pf2b_program.HandoffLayout``; nothing here touches CUDA):

* ``formhp-pf2b-req``   OWNER windows (one block per foreign sender) on every TP owner; edges (sender, owner) for every TP sender != owner.
* ``formhp-pf2b-part``  SENDER inboxes (one slot set per seat) on every TP sender; edges (owner, sender) for every TP owner != sender.
* ``formhp-pf2b-hand``  STAGE inboxes: one HandoffLayout per segment that has a predecessor, on the segment's card; edges (card of segment s - 1,
                        card of segment s) when both are TP ranks. Several segments of one card sit side by side in its region (offsets in the plan).
* ``formhp-pf2b-kv``    the 5090's landing buffer for the new QSA cells of other TP cards' segments (ring of ``kv_depth`` per source); edges (card, 5090).
* ``formhp-pf2b-state`` GDN state blocks: on every non-host TP card (STATE_IN) and on the 5090 (STATE_OUT); edges (5090, card) and (card, 5090).

A region whose owner holds no bytes is left out of ``sizes`` (0); the opener requires every edge's destination to own at least
``world x check_slot`` bytes (its bring-up byte check), so every nonzero size is raised to that floor.

OWNERS (S5a, 10.11., Ein Code): the V100 is a region owner exactly like a 3080. ``owners`` (default: the TP ranks ``0..tp_world-1``) names every
rank that has a region this episode; the plan's world is ``max(owners) + 1``. A V100 owner's request window / stage inbox / state landing is a
REGION route of its own region (``dst`` = the V100 rank), written by the other ranks through their mapping of that region -- there is no
"external window" kind of route any more (REMOVED S5a: the per-card external table, the providers). A rank that is NOT an owner
(a V100 seat that did not announce per-episode regions) has no route at all. A V100's writes into a TP card's region stay the holder routes
(``@as:<card>``: the TP region is held for the V100's BDF); with an owner V100 they are plain region routes (the writer identity is the hold). FRAMED
(Fix A, Route.framed) is every hand-off into a receiver that does not see remote writes in order (a 3080: ordering NONE, no flush; a V100),
whoever writes; into the 5090 (OWNER) plain.

The ROUTE TABLE answers, per (src rank, dst rank, kind), which region and window offset a put lands at -- the runner (S1g) never computes an
address itself. Every offset is window-relative and 16 B aligned (the captured kernels' 16 B loads / stores).
"""

from __future__ import annotations

import os

import dataclasses
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

#: the opener's bring-up byte check per rank (barlink_user_region.USER_REGION_CHECK_SLOT); kept local so this stays importable without CUDA
CHECK_SLOT_BYTES = 64 * 1024   # = barlink_user_region.USER_REGION_CHECK_SLOT (09.11.: was 4096 -> every pf2b region below world x 64 KiB,
                               # the opener refused them all in serving -- 230v7x6; the test pins it to barlink's constant by source)
ALIGN = 16
KINDS = ("req", "part", "hand", "kv", "state", "aux")
REGION = {"req": "formhp-pf2b-req", "part": "formhp-pf2b-part", "hand": "formhp-pf2b-hand", "kv": "formhp-pf2b-kv",
          "state": "formhp-pf2b-state", "aux": "formhp-pf2b-aux"}
#: the DFLASH aux ring's rows: the model's hidden size (hyper-connection mixed stream, bf16) -- formhp_pf2b_exec.dflash_completed_layer_capture
AUX_HIDDEN = 2560


def _al(n: int) -> int:
    return -(-int(n) // ALIGN) * ALIGN


@dataclasses.dataclass(frozen=True)
class RegionSpec:
    name: str
    sizes: Tuple[int, ...]                 # bytes per TP rank (0 = no landing region)
    edges: Tuple[Tuple[int, int], ...]     # (src, dst): src writes into dst's region


@dataclasses.dataclass(frozen=True)
class Route:
    kind: str
    src: int
    dst: int
    region: str                            # a RegionSpec name (+ "@as:<card>" for a holder route) -- no relay, no external window (S5a)
    offset: int                            # window-relative base of the slot set this (src, dst, kind[, segment]) uses
    nbytes: int
    #: Fix A: the writer's posted writes are not seen in order by this receiver (a V100 writing into a 3080: ordering NONE, no flush) -- the
    #: slot content goes framed (trailer per 512-B tile, read-back fence at the sender, verify + re-read at the receiver; formhp_pf2b_frame)
    framed: bool = False
    #: REAL_RUNNER: the segment index of the route's key (-1 for req / part) -- a route alone names its credit block (formhp_pf2b_boot)
    segment: int = -1
    #: formhp-pf2b-kvdepth-1126 (255): the slots of the BYTE link over this route (kv: :func:`kv_link_depth`; (312) aux: :func:`aux_link_depth`;
    #: every other byte link 2, as before)
    depth: int = 2


@dataclasses.dataclass
class RegionPlan:
    regions: Dict[str, RegionSpec]
    routes: Dict[Tuple[str, int, int, int], Route]       # (kind, src, dst, segment or -1) -> route
    world: int                                           # max(owners) + 1: the rank space of the sizes
    owners: Tuple[int, ...] = ()                         # the ranks that have a region this episode (S5a: V100 owners included)
    tp_world: int = 0                                    # the TP ranks (0..tp_world-1): the dense manifest tail belongs to those only

    def route(self, kind: str, src: int, dst: int, segment: int = -1) -> Route:
        try:
            return self.routes[(kind, int(src), int(dst), int(segment))]
        except KeyError:
            raise KeyError(f"no {kind} route {src} -> {dst} (segment {segment}); routes: "
                           f"{sorted(k for k in self.routes if k[0] == kind)[:12]}") from None


LB_NO_EXCHANGE_ENV = "FLLIPER_FORMHP_PF2B_LB_NO_EXCHANGE"


def exchange_windows(owners: Sequence[int], tp_world: int, ranks: Optional[Mapping[str, int]] = None) -> bool:
    """formhp-pf2b-regions-1125 (201): does this episode's region plan carry the EXPERT EXCHANGE's windows (``req`` = an owner's request
    windows, ``part`` = a sender's inboxes for the partials)? Not in the layer-bound form with a V100 owner: there every stage card -- and the
    5090 -- computes its layers alone ("no window to another card"), nobody builds a view of them (the V100 build and the host skip them in
    that form; the 3080 build follows the plan), and they are most of a region: ``ms`` sizes them for every pair of owners, so five owners
    carry about twice the windows of three. Z1C96 (d47b3ae6ba): "grants_mib=1:506.5,2:506.5,3:530.4,4:524.3" at 206k against 262.6 / 265.7
    with three owners, and "card=3080b LEND refused: Bar1Unavailable: ... 450887680 B contiguous of 531108864 B in 0000:19:00.0's BAR1" --
    every 206k episode refused before it began. A plan WITHOUT a V100 owner is unchanged (the three-card form stands as it is); every rank
    computes the plan with this one function, so the layouts agree. ``FLLIPER_FORMHP_PF2B_LB_NO_EXCHANGE=0`` = the windows as before."""
    import os

    if str(os.environ.get(LB_NO_EXCHANGE_ENV, "1") or "1").strip().lower() in ("0", "false", "no", "off"):
        return True
    try:
        from flliper.srt import formhp_pf2b_lbpool as _LBP

        if not _LBP.on():
            return True
    except Exception:  # noqa: BLE001 -- no package (a peer loaded by path): the form of before
        return True
    # (201b) "a V100 owner" is the CARD, not a rank beyond the TP world: in a five-card launch the V100 are world MEMBERS (tp_world 5),
    # so ``r >= tp_world`` never held -- Z1D04 (8be705d24e), the image with (201): "REGION PARTS MiB ... 3080a: req 162.5,
    # part 160.0, hand 82.6, state 18.4 = 423.4", "grants_mib=1:423.9,..." unchanged, and both 3080 "VRAMLEDGER OOM rank=1 ... tried 642
    # MiB with 457 MiB free" in the first stage pass (their region is 161 MiB larger than in the three-card form).
    v100 = {int(r) for c, r in (ranks or {}).items() if str(c).lower().startswith("v100")}
    return not any(int(r) >= int(tp_world) or int(r) in v100 for r in owners)


def plan_regions(ms, segments: Sequence[Tuple[str, int, int]], handoff, *, ranks: Mapping[str, int], tp_world: int, host: str = "5090",
                 kv_cell_bytes: int = 1088, kv_rows: int = 4096, kv_depth: int = 4, state_bytes: int = 3 * 1024 * 1024 + 61440,
                 requests: int = 1, qsa: Optional[Sequence[bool]] = None,
                 owner_ordered: Optional[Mapping[int, bool]] = None, aux_layers: Sequence[int] = (), aux_hidden: int = AUX_HIDDEN,
                 aux_depth: Optional[int] = None, owners: Optional[Sequence[int]] = None, exchange: Optional[bool] = None) -> RegionPlan:
    """The regions and routes of one stage plan. ``ms`` = MultiSenderGeometry over all owners (ranks), ``segments`` = (card, l0, l1) in layer
    order, ``handoff`` = HandoffLayout of the micro-batch width, ``ranks`` = card -> rank (TP ranks are ``< tp_world``), ``qsa[l]`` = layer l is
    QSA (for the KV landing and the GDN state sizes; default every 4th), ``owner_ordered`` = ranks that consume remote writes in order (default:
    the 5090) -- every other receiver gets framed hand-offs. ``owners`` = every rank that has a region this episode (default the TP ranks; S5a: plus
    the V100 ranks that open their region at the LEND); ``tp_world`` is the number of TP ranks, the world of the sizes is ``max(owners) + 1``."""
    own_set = tuple(sorted({int(r) for r in (owners if owners is not None else range(int(tp_world)))}))
    W = max(int(tp_world), (own_set[-1] + 1) if own_set else 0)
    # NO relay anywhere (corrections 08.11., Fix A since 22.10.: read-back fence at the sender + trailer check / re-read at the receiver):
    # into a card whose GPUDirect RDMA writes ordering is OWNER (the 5090) plain; into a 3080 (NONE, no flush) and into a V100 FRAMED
    owner = dict(owner_ordered) if owner_ordered is not None else {int(ranks[host]): True}
    L = max(int(b) for _c, _a, b in segments)
    fam = list(qsa) if qsa is not None else [(l % 4) == 3 for l in range(L)]
    tp = lambda r: int(r) in own_set   # noqa: E731  -- "owner": the rank has a region this episode (a V100 owner is one, S5a)
    hr = int(ranks[host])
    floor = W * CHECK_SLOT_BYTES
    routes: Dict[Tuple[str, int, int, int], Route] = {}
    card_of = {v: k for k, v in ranks.items()}

    # -- requests (owner windows) and partials (sender inboxes): the multi-sender geometry's offsets ---------------------------------------
    req_sizes = [0] * W
    part_sizes = [0] * W
    req_edges: List[Tuple[int, int]] = []
    part_edges: List[Tuple[int, int]] = []
    exch = exchange_windows(own_set, tp_world, ranks) if exchange is None else bool(exchange)       # (201)
    for o in (ms.owners if exch else ()):
        if tp(o):
            req_sizes[o] = _al(ms.required_owner_window_bytes(o))
        for s in ms.foreign_senders(o):
            off, nb = ms.owner_req_slot(o, s, 0) - ms.base.peer_req_slot(0), ms.block_bytes
            if tp(o) and tp(s):
                req_edges.append((s, o))
                # S5a: a V100 owner's request window is a region of its own; the receiver checks the trailers (Fix A) unless it is the 5090
                routes[("req", s, o, -1)] = Route("req", s, o, REGION["req"], off, nb, framed=not owner.get(o, False) and int(o) >= int(tp_world))
            # a rank without a region (a V100 seat that does not open one): no route -- the exec refuses a plan that needs one by name
    for s in (ms.senders if exch else ()):
        if tp(s):
            part_sizes[s] = _al(ms.required_sender_window_bytes(s))
        for o in ms.seats_of(s):
            off = ms.sender_part_slot(s, o, 0)
            nb = ms.depth * int(ms.base.part_chunk_bytes)
            if tp(s) and tp(o):
                part_edges.append((o, s))
                # the writer is the owner o: framed unless the receiver s is the 5090 (OWNER order); the TP-only plan keeps today's plain slots
                routes[("part", o, s, -1)] = Route("part", o, s, REGION["part"], off, nb,
                                                   framed=(int(o) >= int(tp_world) or int(s) >= int(tp_world)) and not owner.get(s, False))

    # -- stage hand-offs: one inbox per segment with a predecessor, side by side on its card ------------------------------------------------
    hand_sizes = [0] * W
    hand_edges: List[Tuple[int, int]] = []
    hand_next: Dict[int, int] = {}
    for si in range(1, len(segments)):
        dst, src = int(ranks[segments[si][0]]), int(ranks[segments[si - 1][0]])
        base = hand_next.get(dst, 0)
        if not tp(dst) or not tp(src):
            continue   # a segment on a rank without a region (a V100 that does not open one): no route -- the exec refuses the plan by name
        framed = not owner.get(dst, False)   # into a 3080 or a V100 (an owner now, S5a): Fix A framing (larger slots); into the 5090 plain
        nb = _al(dataclasses.replace(handoff, framed=True).required_bytes if framed else handoff.required_bytes)
        hand_next[dst] = base + nb
        if (src, dst) not in hand_edges:
            hand_edges.append((src, dst))
        routes[("hand", src, dst, si)] = Route("hand", src, dst, REGION["hand"], base, nb, framed=framed, segment=si)
    for r, n in hand_next.items():
        hand_sizes[r] = n

    # -- KV landing (new QSA cells of other cards' segments), GDN state (+ KV_IN of pure-QSA segments), DFLASH aux rows -------------------------
    # REAL_RUNNER (exec's missing_routes): a V100 segment with QSA layers lands its KV through the holder the 5090 registers AS the V100; a
    # segment WITHOUT GDN layers still gets a STATE_IN route (it carries the prefix cells, KV_IN: a ring of the KV landing's size); STATE_OUT
    # only where GDN state exists. AUX (DFLASH capture layers inside a non-host segment): a ring on the 5090 per segment, key
    # ("aux", card, host, segment), slot = n_aux x W x aux_hidden x 2 B (+ the argument block), ``aux_depth`` slots (default kv_depth).
    kv_sizes = [0] * W
    kv_edges: List[Tuple[int, int]] = []
    state_sizes = [0] * W
    state_edges: List[Tuple[int, int]] = []
    aux_sizes = [0] * W
    aux_edges: List[Tuple[int, int]] = []
    kv_off = 0
    aux_off = 0
    st_in_off: Dict[int, int] = {}
    st_out_off = 0
    kv_ring = _al(kv_depth * kv_rows * kv_cell_bytes)
    aux_set = {int(l) for l in aux_layers}
    a_depth = int(aux_depth) if aux_depth is not None else int(kv_depth)
    for si, (card, l0, l1) in enumerate(segments):
        r = int(ranks[card])
        if r == hr or not tp(r):
            continue   # the host's own segment needs no landing; a rank without a region has none (the exec refuses such a plan by name)
        n_attn = sum(1 for l in range(l0, l1) if fam[l])
        n_gdn = (l1 - l0) - n_attn
        if n_attn:
            if (r, hr) not in kv_edges:
                kv_edges.append((r, hr))
            routes[("kv", r, hr, si)] = Route("kv", r, hr, REGION["kv"], kv_off, kv_ring, segment=si,
                                             depth=kv_link_depth(kv_ring, n_attn * (int(handoff.width) * int(kv_cell_bytes) + KV_LINK_TAIL_BYTES)))
            kv_off += kv_ring
        sb_out = _al(state_bytes * max(1, requests) * n_gdn)
        sb_in = sb_out if sb_out else (kv_ring if n_attn else 0)
        if sb_in:
            o_in = st_in_off.get(r, 0)
            state_sizes[r] = o_in + sb_in
            if (hr, r) not in state_edges:
                state_edges.append((hr, r))
            routes[("state", hr, r, si)] = Route("state", hr, r, REGION["state"], o_in, sb_in, segment=si)
            st_in_off[r] = o_in + sb_in
        if sb_out:
            if (r, hr) not in state_edges:
                state_edges.append((r, hr))
            routes[("state", r, hr, si)] = Route("state", r, hr, REGION["state"], st_out_off, sb_out, segment=si)
            st_out_off += sb_out
        n_aux = sum(1 for l in range(l0, l1) if l in aux_set)
        if n_aux:
            nb = aux_route_bytes(n_aux, int(handoff.width), depth=a_depth, hidden=aux_hidden)
            if (r, hr) not in aux_edges:
                aux_edges.append((r, hr))
            routes[("aux", r, hr, si)] = Route("aux", r, hr, REGION["aux"], aux_off, nb, segment=si,
                                              depth=aux_link_depth(nb, n_aux * int(handoff.width) * int(aux_hidden) * 2))
            aux_off += nb
    kv_sizes[hr] = kv_off
    state_sizes[hr] = max(state_sizes[hr], st_out_off)
    aux_sizes[hr] = aux_off

    def spec(kind: str, sizes: List[int], edges: List[Tuple[int, int]]) -> RegionSpec:
        sz = tuple((max(int(x), floor) if int(x) > 0 else 0) for x in sizes)
        for a, b in edges:
            if sz[b] <= 0:
                raise ValueError(f"{REGION[kind]}: edge {a} -> {b} into a rank without a landing region")
        return RegionSpec(REGION[kind], sz, tuple(edges))

    regions = {k: spec(k, sz, e) for k, sz, e in (("req", req_sizes, req_edges), ("part", part_sizes, part_edges),
                                                   ("hand", hand_sizes, hand_edges), ("kv", kv_sizes, kv_edges),
                                                   ("state", state_sizes, state_edges), ("aux", aux_sizes, aux_edges))}
    return RegionPlan(regions=regions, routes=routes, world=W, owners=own_set, tp_world=int(tp_world))


#: formhp-pf2b-kvdepth-1126 (255) -- BOOT-FIXED on purpose (not a FLLIPER_FORMHP_PF2B_* name: the switch file must not change it under a running
#: episode, sender and receiver compute the link from it). "auto" (default) = as deep as a block's K/V fits the route, at most
#: ``KV_LINK_DEPTH_MAX``; a number caps it; 2 / 0 / off = the link of before.
KV_LINK_DEPTH_ENV = "FLLIPER_FORMHP_KVLINK_DEPTH"
#: 8 d bytes of arrive / consumed words must fit the 64-B credit block (formhp_pf2b_boot.CREDIT_STRIDE; HandoffLayout.consumed_flag)
KV_LINK_DEPTH_MAX = 8
#: beside K / V / the compressed keys of a block's rows: the open end group's raw keys of a layer (a few rows), rounded up
KV_LINK_TAIL_BYTES = 4096


def kv_link_depth(nbytes: int, payload_bytes: int) -> int:
    """formhp-pf2b-kvdepth-1126 (255): how many blocks' K/V the byte link over a kv route of ``nbytes`` holds when ONE block's K/V is
    ``payload_bytes`` (a segment's attention layers x the hand-off width x the K/V cell): the largest depth whose row still takes the payload in
    one put. The same arithmetic on every card (``plan_regions`` is the one source of the routes; the depth rides the route).

    The link was 2 slots whatever the route's size (17.8 MiB for a block of 2.2 MiB). The host collects a block's K/V THREE blocks behind its
    hand-overs ((213), four stage cards): a stage's K/V of block n waited for the slot of block n - 2, freed when the host collected it -- after
    the hand-over of block n + 1. Every stage card stood at the end of every block until the 5090 had handed the NEXT one over. Z1D49
    (ba4ea04dd3), an attention layer on each V100, episode 3: "BLOCK-CLOCK rank=4 ... computed 54.2 | ... sent 100.1 | aux + K/V 226.5 = 439.2",
    rank 3 "aux + K/V 104.0", the 3080s "its puts 149.5" / "kv 101.1", 4349 tok/s; the same figures with 4 blocks behind (episode 27,
    "aux + K/V 219.4"), and with 5 the chain stood ("card=v100b episode=28 pass 0: ... a flag never came"): a stage holds block n, its inbox
    holds two more, the collect of block n - 2 comes behind the hand-over of block n + 3 -- which has no slot. 2 (K/V link) + 2 (inbox) = 4."""
    raw = str(os.environ.get(KV_LINK_DEPTH_ENV, "auto") or "auto").strip().lower()
    if raw in ("0", "off", "false", "no", "2"):
        return 2
    top = min(KV_LINK_DEPTH_MAX, int(raw)) if (raw.isdigit() and int(raw) >= 2) else KV_LINK_DEPTH_MAX
    from flliper.srt.formhp_pf2b_program import HandoffLayout      # as aux_route_bytes: nothing of the program at import time

    row = 16 * (-(-max(16, int(payload_bytes)) // 16))
    for d in range(int(top), 2, -1):
        if HandoffLayout(width=1, depth=d, hc_row_bytes=row, ple_row_bytes=0, ids_row_bytes=0, framed=False).required_bytes <= int(nbytes):
            return d
    return 2


AUX_LINK_DEPTH_ENV = "FLLIPER_FORMHP_AUXLINK_DEPTH"


def aux_link_depth(nbytes: int, payload_bytes: int) -> int:
    """formhp-pf2b-auxdepth-1128 (312): how many blocks' DFLASH capture the byte link over an aux route of ``nbytes`` holds when ONE block's
    capture is ``payload_bytes`` (the segment's capture layers x the hand-off width x hidden x 2 B): the largest depth whose FRAMED row still
    takes the payload in one put -- (255) :func:`kv_link_depth` for the aux ring. The same arithmetic on every card (the depth rides the route).

    The route was laid for ``aux_depth`` slots (:func:`aux_route_bytes`, default the K/V depth 4), the link over it used 2 whatever its size --
    the K/V link's stall of 26.11. again. Z1D81 (a12e156008) 28.11., the first cut with a capture layer (25) on a V100, v100b the
    stage right behind the 5090, 15 episodes alike: "BLOCK-CLOCK rank=4 ... computed 114.0 | ... sent 13.6 | aux + K/V 241.3 = 410.9 -- of the
    aux + K/V ...: aux + gather 240.5 | waited for the K/V link's credit 0.0 | payload, fence, arrive 0.8" -- the card stood 240 ms a block in
    the aux link's credit wait (the host collects a block's capture three blocks behind its hand-overs, the slot of block n - 2 was not free),
    the chain 423 ms a block instead of 254: 125k in 47-51 s instead of 26. ``FLLIPER_FORMHP_AUXLINK_DEPTH``: "auto" (default) / a number
    (the cap) / 0, off, 2 = two slots, as before."""
    raw = str(os.environ.get(AUX_LINK_DEPTH_ENV, "auto") or "auto").strip().lower()
    if raw in ("0", "off", "false", "no", "2"):
        return 2
    top = min(KV_LINK_DEPTH_MAX, int(raw)) if (raw.isdigit() and int(raw) >= 2) else KV_LINK_DEPTH_MAX
    from flliper.srt.formhp_pf2b_program import HandoffLayout      # as aux_route_bytes: nothing of the program at import time

    row = 16 * (-(-max(16, int(payload_bytes)) // 16))
    for d in range(int(top), 2, -1):
        # framed is the larger form (aux_route_bytes lays the ring framed): a link that fits framed fits plain as well
        if HandoffLayout(width=1, depth=d, hc_row_bytes=row, ple_row_bytes=0, ids_row_bytes=0, framed=True).required_bytes <= int(nbytes):
            return d
    return 2


def aux_route_bytes(n_aux: int, width: int, *, depth: int = 4, hidden: int = AUX_HIDDEN) -> int:
    """Bytes of one segment's DFLASH aux ring: ``depth`` framed slots of [argument block | n_aux x width x hidden x 2 B] (the byte link of
    formhp_pf2b_exec.byte_layout fits in it: framed is the larger form, so a plain link fits as well)."""
    from flliper.srt.formhp_pf2b_program import HandoffLayout

    L = HandoffLayout(width=1, depth=int(depth), hc_row_bytes=_al(int(n_aux) * int(width) * int(hidden) * 2), ple_row_bytes=0,
                      ids_row_bytes=0, framed=True)
    return _al(L.required_bytes)
