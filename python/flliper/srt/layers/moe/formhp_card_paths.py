"""nemochonk-422b-1223: every card reads every other card's expert slots straight over BAR1 -- the 3080s among each other AND the V100s.

``formhp_swap_direct`` opens the 5090 <-> 3080 lanes. This module adds, collectively and behind them (a failure here leaves those as they are):

  * the V100s' expert arenas (``born_library``) open to the other V100 (``formhp_card_direct``: the NVIDIA driver's own peer to peer) and, with GGUF experts, to the 5090; the 3080s' bound by the V100s;
  * the PULL: the card that gets an expert copies the rows out of the other card's slots on its own copy engine (``LN.RING_P2P_IN``) -- no RAM, no CPU, and the
    5090's copy engines are not in the way. Between cards whose rows are the same bytes: all of them with EXL3, the 3080s among each other with every format;
  * the LANDING AREAS of the V100s (``formhp_card_station``) for everybody else: the 5090 with EXL3 or where it has no room for their arenas, all cards where a V100 holds its experts in a form of its own (NVFP4);
  * a check of every directed pair at boot: whole experts read, compared with the owner's checksum, and the RATE. A pair that fails, or whose source hangs on a
    link much slower than the reader's best one (out of the x2 V100: 1.6 GB/s, RAM is 15 x faster), stays with the way over RAM.
  * the PUSH, for a V100 whose arena is not open: it writes the 3080s' slots itself (their regions' byte check has it write into every layer's allocation at every boot). ``formhp_card_push`` has the two commands of it; here is the copy and the boot's check: whole experts back into the slots they came from, the owner's checksum
    afterwards, and the rate."""

from __future__ import annotations

import logging
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from flliper.srt.layers.moe import formhp_swap_direct as sd

logger = logging.getLogger(__name__)
MARK = "FORMHP-CARD-PATHS"
HOST = -1                       # the 5090 in a (reader, source) pair; partner cards = their seats
CHECK_EXPERTS = 2
#: a pair is used when it reads at least this part of the reader's best pair
MIN_SHARE = 1.0 / 3.0


def on() -> bool:
    """``FLLIPER_FORMHP_CARD_PATHS`` (default ON). 0 at the start: nobody looks for a way. 0 in the switch file (asked before every exchange): from the next scan on what goes between two partner cards, or between the
    5090 and a V100, goes over the host's RAM; the 5090 and the 3080s have their own lanes (formhp_swap_direct)."""
    return sd._env_flag("FLLIPER_FORMHP_CARD_PATHS", True)


def push_on() -> bool:
    """``FLLIPER_FORMHP_CARD_PUSH`` (default ON; read at the boot): the V100s write the 3080s' slots. 0 = an expert that leaves a V100 for a 3080 goes over the host's RAM."""
    return sd._env_flag("FLLIPER_FORMHP_CARD_PUSH", True)


def born_library(lib_layers: Sequence[int], specs_of: Any, *, world: Optional[int] = None, alloc: Any = None) -> Optional[Dict[int, Any]]:
    """A V100 library's arena: its layers in one allocation the other cards can reach (``formhp_card_direct.Block``), else one exportable allocation a layer. ``specs_of(L)`` =
    [(field, shape [n, ...], dtype)] -> {L: module stand-in with the fields as attributes under the module parameters' names and its ``_formhp_direct_arena``}; None = refused (the
    caller allocates as before)."""
    names = dict(sd._field_params())
    if alloc is None:
        from flliper.srt.layers.moe import formhp_card_direct as cd

        alloc = cd.allocator([sd.born_layout(specs_of(L), world=int(world or sd.born_world())).size for L in lib_layers])
    out: Dict[int, Any] = {}
    for L in lib_layers:
        m = SimpleNamespace()
        got = sd.born_tensors(m, specs_of(L), world=int(world or sd.born_world()), alloc=alloc)
        if got is None:
            return None
        for f, t in got.items():
            setattr(m, names.get(f, f), t)                  # (a field no other card knows: what must stay zero behind the rows)
        m.views = got
        out[int(L)] = m
    return out


class CardPaths:
    """Hung on the direct lanes (``lanes.paths``) on every rank. ``gbps[(reader, source)]`` = the pairs that passed."""

    def __init__(self, lanes: Any, far: Any, copy: Any, seat: int):
        self.lanes, self._far, self._copy, self.seat = lanes, far, copy, int(seat)
        self.v100: set = set()                                 # the V100s' seats
        self.gbps: Dict[Tuple[int, int], float] = {}
        self.layouts: Dict[int, Dict[int, Dict[str, Tuple[int, int]]]] = {}
        self.off: set = set()
        self.pulled = 0
        #: (reader, source) -> why this pair goes over the host's RAM
        self.why: Dict[Tuple[int, int], str] = {}
        #: (writer, target) -> GB/s, the pairs of seats whose check passed; the pairs that failed later; what a push reads back behind its writes
        self.writes: Dict[Tuple[int, int], float] = {}
        self.writes_off: set = set()
        self.pushed = 0
        self._behind: Any = None
        #: the V100s' landing areas (formhp_card_station.Station) or None
        self.station: Any = None
        #: karten-1229 (formhp_card_leave): the seats whose cards are out or on their way, no expert goes to them or from them; {seat: what this card sees of its memory}, and what of it did not stand and would not
        #: close (formhp_card_direct.Still); {seat: the seats that see something of a V100's arena}, why that arena cannot be given back; a V100's own arena, and its layers: [(their memory, where in it the cards check their ways)]; this rank, its card and the driver; the changes so far
        self.away: set = set()
        self.regions: Dict[int, Any] = {}
        self.stuck: Dict[int, Any] = {}
        self.readers: Dict[int, set] = {}
        self.stays: Dict[int, str] = {}
        self.block: Any = None
        self.parts: List[Tuple[torch.Tensor, int]] = []
        self.here: Any = None
        #: .. and of the 3080s: the regions their memory was opened in at the start, {seat: its layers}, why their exports cannot be passed on while the server runs
        self.opened: List[Any] = []
        self.layers: Dict[int, int] = {}
        self.fetch = ""
        self.turn = 0

    def way(self, to: int, source: int) -> Optional[Tuple[str, float]]:
        """How an expert of ``source`` comes to ``to`` (seats, :data:`HOST` = the 5090): (what carries it, GB/s), None = over the host's RAM."""
        a, b, st = int(to), int(source), self.station
        if a == b or self.away and (a in self.away or b in self.away):
            return None
        far = b if a == HOST else a
        if HOST in (a, b) and getattr(self.lanes, "has_seat", None) is not None and self.lanes.has_seat(far):
            return "barlink", self.gbps.get((HOST, far), 0.0)
        if (a, b) in self.gbps and self.ok(a, b):
            return "nvidia" if {a, b} <= self.v100 else "barlink", self.gbps[(a, b)]
        if b != HOST and self.takes(b, a) or a != HOST and b == HOST and self.takes(HOST, a):
            return "barlink", self.writes[(b, a)]
        if st is not None and st.ok(a, b):
            return "nvidia" if {a, b} <= self.v100 else "barlink", st.gbps[(a, b)]
        return None

    def reason(self, to: int, source: int) -> str:
        """Why there is no way card to card between the two."""
        a, b = int(to), int(source)
        if not on():
            return "FLLIPER_FORMHP_CARD_PATHS=0"
        if self.away & {a, b}:
            return "the card is out (FORMHP-CARD-LEAVE)"
        if self.station is not None and (a, b) in self.station.gbps and not self.station.open_now():
            return "FLLIPER_FORMHP_V100_DIRECT=0"
        if (a, b) in self.off or (b, a) in self.writes_off or self.station is not None and (a, b) in self.station.off:
            return "it has failed and rests (FORMHP-BUFSWAP WAY OFF)"
        r = self.gbps.get((a, b))
        return (self.station.why.get((a, b)) if self.station is not None else "") or self.why.get((a, b)) or self.why.get((b, a)) or ("neither card can reach the other's rows" if r is None else f"{r:.1f} GB/s, below a third of this reader's best pair")

    def takes(self, writer: int, target: int) -> bool:
        """The host's question before it has ``writer`` put an expert into ``target``'s slot."""
        return (int(writer), int(target)) in self.writes and (int(writer), int(target)) not in self.writes_off and on() and not (self.away and (int(writer) in self.away or int(target) in self.away))

    def push(self, target: int, layer: int, slot: int, rows: Mapping[str, torch.Tensor]) -> None:
        """``rows[f]`` (one slot's tensor of this card) -> slot ``slot`` of ``target``; on torch's current stream. Behind them one word is read back over the same way: a read passes no write, so the bytes
        are there when the stream is through."""
        lay, last = self.layouts[int(target)][int(layer)], None
        for f, src in rows.items():
            per, n = lay[f]
            if not 0 <= int(slot) < int(n) or int(src.numel()) * int(src.element_size()) != int(per) or not src.is_contiguous():
                raise sd.SeatLaneError(int(target), f"card paths: layer {layer} slot {slot} field {f}: {int(src.numel()) * int(src.element_size())} B here, {per} B x {n} there")
            last = int(self._far(int(target), int(layer), f, int(slot)))
            self._copy(last, int(src.data_ptr()), int(per))
        if last is not None:
            if self._behind is None:
                self._behind = torch.zeros(1, dtype=torch.int32, device=next(iter(rows.values())).device)
            self._copy(int(self._behind.data_ptr()), last, 4)
        self.pushed += 1

    def ok(self, reader: int, source: int) -> bool:
        """The host's question before it plans a move ``source`` -> ``reader`` card to card."""
        r = self.gbps.get((int(reader), int(source)))
        if r is None or (int(reader), int(source)) in self.off or not on() or self.away and (int(reader) in self.away or int(source) in self.away):
            return False
        return r >= MIN_SHARE * max(v for (a, _b), v in self.gbps.items() if a == int(reader))

    def pull(self, source: int, layer: int, slot: int, rows: Mapping[str, torch.Tensor]) -> None:
        """``rows[f]`` (one slot's tensor of this card) <- slot ``slot`` of ``source``; on torch's current stream."""
        lay = self.layouts[int(source)][int(layer)]
        for f, dst in rows.items():
            per, n = lay[f]
            if not 0 <= int(slot) < int(n) or int(dst.numel()) * int(dst.element_size()) != int(per) or not dst.is_contiguous():
                raise sd.SeatLaneError(int(source), f"card paths: layer {layer} slot {slot} field {f}: {int(dst.numel()) * int(dst.element_size())} B here, {per} B x {n} there")
            self._copy(int(dst.data_ptr()), int(self._far(int(source), int(layer), f, int(slot))), int(per))
        self.pulled += 1


    def runs(self, source: int, layer: int, slot: int, places: Mapping[str, Tuple[int, int]]) -> List[Tuple[int, int, int]]:
        """formhp-pd-1228: what :meth:`pull` copies, as (to, from, bytes), for a caller that hands over the copies of many experts at once. ``places[f]`` = (address, bytes) of this card's slot."""
        lay, out = self.layouts[int(source)][int(layer)], []
        for f, (dst, nbytes) in places.items():
            per, n = lay[f]
            if not 0 <= int(slot) < int(n) or int(nbytes) != int(per):
                raise sd.SeatLaneError(int(source), f"card paths: layer {layer} slot {slot} field {f}: {int(nbytes)} B here, {per} B x {n} there")
            out.append((int(dst), int(self._far(int(source), int(layer), f, int(slot))), int(per)))
        self.pulled += 1
        return out


def pack_source(seat: int, row: int) -> int:
    return (int(seat) << 24) | int(row)


class Sources:
    """The loader's "ring" of a pull command: no bytes, the offset IS the source (:func:`pack_source`)."""

    def __len__(self) -> int:
        return 1 << 40

    def __getitem__(self, s: Any) -> Tuple[int, int]:
        v = int(s.start)
        return v >> 24, v & 0xFFFFFF


def _rows_of(mod: Any, slot: int) -> Dict[str, torch.Tensor]:
    return {f: getattr(mod, name).data[int(slot)] for f, name in sd._field_params()}


def open_paths(cpu_group: Any, device: Any, lanes: Any, *, rank: int, host_rank: int, peers: Sequence[int], members: Sequence[int], world: int,
               mods: Mapping[int, Any], host_blocks: Optional[Mapping[int, Any]] = None, group_name: str = "", lib: Any = None, coming: int = 0) -> Optional[CardPaths]:
    """COLLECTIVE, behind ``open_swap_direct`` (``lanes`` stands on every rank). ``peers`` = every partner rank in seat order, ``members`` = the V100 ranks among
    them, ``mods`` = {layer: this card's module / stand-in}, ``lib`` = a V100's expert library, ``coming`` = bytes of RAM the 5090 has still to register. Never raises for one rank's failure."""
    from flliper.srt.distributed.device_communicators import barlink_bar1 as bb
    from flliper.srt.distributed.device_communicators.barlink_user_region import AdoptedRegions, open_adopted_regions

    peers, members = [int(p) for p in peers], [int(m) for m in members]
    fast = [p for p in peers if p not in members]
    me = peers.index(rank) if rank in peers else HOST
    alike, offers_rows = False, fast
    arenas: Dict[int, Any] = {}
    why = ""
    cuda = None
    if not on():
        why = "FLLIPER_FORMHP_CARD_PATHS=0"
    else:
        try:
            cuda = bb._Cuda()
            alike = bool(sd._fmt().layout_identity)      # one form everywhere; else a V100's rows are other bytes than everybody else's (NVFP4) and only the 3080s' are taken as they lie there
            offers_rows = peers if alike else fast
            if rank in offers_rows:
                arenas = {int(l): getattr(m, "_formhp_direct_arena", None) for l, m in mods.items()}
                if not arenas or any(a is None for a in arenas.values()):
                    why = "this card's expert arena was not born in exportable allocations"
        except Exception as exc:  # noqa: BLE001
            why = f"{type(exc).__name__}: {exc}"
    told = sd._gather(cpu_group, why)
    if any(told):
        if rank == host_rank:
            _say_ram(CardPaths(lanes, None, None, me), peers, members, "; ".join(f"rank {r}: {w}" for r, w in enumerate(told) if w))
        return None
    order = sorted(arenas)
    own = [(a.handle[0], a.handle[1], a.handle[2], a.layout.check_off) for a in (arenas[l] for l in order)]
    regions: Dict[int, Any] = {}                 # owner rank -> the region that holds this rank's mapping of it
    main = getattr(lanes, "region", None)
    if rank in fast and main is not None and set(fast) <= set(getattr(main, "opt_sources", None) or ()):
        regions.update({p: main for p in fast if p != rank})
    if rank == host_rank and main is not None:
        regions.update({p: main for p in fast})
    shut: Dict[Tuple[int, int], str] = {}        # (reader rank, V100 rank) -> why the reader has no way to it
    offers: Dict[int, Any] = {}
    rm, still = None, None
    if members and alike:
        from flliper.srt.layers.moe import formhp_card_direct as cd

        rep: Dict[str, Any] = {}
        mine_o = cd.offered([arenas[l] for l in order]) if rank in members else None
        offers = {m: o for m, o in enumerate(sd._gather(cpu_group, mine_o)) if m in members and o is not None}
        rv = None
        if offers:
            still = cd.Still()
            direct, shut = cd.open_direct(cpu_group, device, offers, [arenas[l] for l in order] if rank in members else (), rank=rank, members=members, world=world, cuda=cuda,
                                          host_rank=host_rank, whole=True, coming=coming, still=still)
            regions.update(direct)
            lanes.__dict__.setdefault("path_regions", []).extend(direct.values())
        else:                                    # V100s whose driver exports (none so far): bound like the 3080s'
            rv = open_adopted_regions(cpu_group, device, own if rank in members else [], sources=[host_rank], name="formhp-arena-v", group=group_name, report=rep,
                                      optional_sources=peers)
        if rv is not None and (rank == host_rank or rank in (rv.opt_sources or ())):
            regions.update({m: rv for m in members if m != rank})
        rm = open_adopted_regions(cpu_group, device, own if rank in fast else [], sources=members, name="formhp-arena-m", group=group_name, report=rep)
        if rm is not None and rank in members:
            regions.update({p: rm for p in fast})
        for r in (rv, rm):
            if r is not None:
                lanes.__dict__.setdefault("path_regions", []).append(r)
    # layouts + two own experts' checksums, then every reader reads every source it has mapped
    mine: Any = None
    try:
        if rank in offers_rows:
            picks = sd.selftest_source_rows(order, CHECK_EXPERTS, lambda l: int(arenas[l].layout.fields["w13"][2]))
            sums = [sd.bytes_checksum(torch.cat([t.reshape(-1).view(torch.uint8) for t in _rows_of(mods[l], j).values()])) for l, j in picks]
            # (born_geometry: the global scales' rows as wide as they are, not as the allocation has room for)
            mine = ({l: (i, {f: tuple(int(x) for x in v) for f, v in sd.born_geometry(mods[l], arenas[l]).fields.items()}) for i, l in enumerate(order)}, picks, sums)
    except Exception as exc:  # noqa: BLE001 -- this card is nobody's source
        logger.warning("%s rank %d offers no rows: %s: %s", MARK, rank, type(exc).__name__, exc)
    every = sd._gather(cpu_group, mine)
    index = {r: (every[r][0] if every[r] is not None else {}) for r in range(world)}
    # a 3080's allocation index in the MAIN region follows that region's own order (one a layer, sorted) -- the same as here
    stream = lambda: torch.cuda.current_stream(device).cuda_stream if getattr(device, "type", "cpu") == "cuda" else 0   # noqa: E731

    def far(seat: int, layer: int, f: str, slot: int) -> int:
        if int(layer) < 0:                       # a place in a V100's landing area (formhp_card_station.Places.at)
            return p.station.address(int(seat), int(layer), f)
        r = peers[int(seat)]
        i, flds = index[r][int(layer)]
        off, per, _n = flds[f]
        return int(regions[r].ptr(r, i)) + int(off) + int(slot) * int(per)

    p = CardPaths(lanes, far, lambda d, s_, n: cuda.memcpy_async(int(d), int(s_), int(n), stream()), me)
    p.layouts = {peers.index(r): {l: {f: (v[1], v[2]) for f, v in flds.items()} for l, (_i, flds) in index[r].items()} for r in peers if index[r]}
    p.v100 = {peers.index(m) for m in members}
    got: Dict[Tuple[int, int], float] = {}
    seat = lambda r: peers.index(r) if r in peers else HOST   # noqa: E731
    p.here = SimpleNamespace(rank=rank, device=device, cuda=cuda, ranks={i: r for i, r in enumerate(peers)})
    p.regions = {seat(r): g for r, g in regions.items()}
    p.readers = {seat(m): {seat(r) for r in range(world) if r != m and ((r, m) not in shut or (r, m) in still.pairs)} for m in offers}
    p.stuck, p.stays = {seat(w): g for w, g in still.mine.items()} if still is not None else {}, {seat(m): str(o.get("stays", "")) for m, o in offers.items()}
    p.opened, p.layers, p.fetch = [g for g in (main, rm) if isinstance(g, AdoptedRegions)], {seat(r): len(index[r]) for r in fast}, _fetches(cpu_group)
    if rank in offers:
        p.block = cd.block_of([arenas[l] for l in order])
    elif rank in fast and p.opened and arenas:
        from flliper.srt.layers.moe.formhp_card_leave import Layers

        p.block = Layers(cuda, device, [arenas[l] for l in order], p.opened)
    if p.block is not None:
        p.parts = [(arenas[l].buf, int(arenas[l].layout.check_off)) for l in order]
    p.why = {(seat(a), seat(b)): w for (a, b), w in shut.items()}
    for reader in range(world):                  # one reader at a time: the rate is the pair's, not the switch's
        res: List[Tuple[int, float, str]] = []
        if rank == reader:
            for r in peers:
                if r == rank or r not in regions or not index[r]:
                    continue
                try:
                    res.append((peers.index(r), _check_pair(p, peers.index(r), every[r][1], every[r][2], device), ""))
                except Exception as exc:  # noqa: BLE001 -- this pair stays with RAM
                    res.append((peers.index(r), 0.0, f"{type(exc).__name__}: {exc}"[:200]))
        for s_, rate, bad in sd._gather(cpu_group, res)[reader]:
            a = peers.index(reader) if reader in peers else HOST
            if bad:
                p.why[(a, s_)] = bad
            else:
                got[(a, s_)] = rate
    p.gbps = got
    lanes.paths = p
    if push_on():
        p.writes = _check_writes(p, cpu_group, device, rank=rank, host_rank=host_rank, peers=peers, members=members if alike else (), fast=fast, regions=regions, every=every, mods=mods)
    _open_stations(p, cpu_group, device, rank=rank, host_rank=host_rank, peers=peers, members=members, world=world, alike=alike, mods=mods, lib=lib, cuda=cuda)
    logger.info("%s ON rank %d: GB/s reader<-source %s; writer->target %s", MARK, rank, {f"{a}<-{b}": round(v, 1) for (a, b), v in sorted(got.items())},
                {f"{a}->{b}": round(v, 1) for (a, b), v in sorted(p.writes.items())})
    if rank == host_rank:
        ways = {(a, b): p.way(a, b) for a in range(HOST, len(peers)) for b in range(HOST, len(peers)) if a != b}
        logger.info("%s an expert goes card to card: %s", MARK, "; ".join(f"{_name(a, peers, members)} <- {_name(b, peers, members)} {w[0]}{f' {w[1]:.1f} GB/s' if w[1] else ''}"
                                                                          for (a, b), w in ways.items() if w) or "between no two cards")
        if not _say_ram(p, peers, members):
            logger.info("%s every card swaps with every other one card to card, none over the host's RAM", MARK)
        _note(p, ways, [host_rank] + list(peers))
    return p


def _fetches(cpu_group: Any) -> str:
    """COLLECTIVE (karten-1229): does every process get a file of every other one while they run (``barlink_user_region.fetch_fd``)? A 3080's memory is opened by an export, and one that comes back has new ones. -> "" or why not."""
    import os

    from flliper.srt.distributed.device_communicators.barlink_user_region import fetch_fd

    fd, why = os.open(os.devnull, os.O_RDONLY), ""
    for pid, f in sd._gather(cpu_group, (os.getpid(), fd)):
        try:
            os.close(fetch_fd(pid, f))
        except Exception as exc:  # noqa: BLE001 -- told to everybody
            why = why or f"{type(exc).__name__}: {exc}"
    whys = sd._gather(cpu_group, why)
    os.close(fd)
    return next((f"rank {r}: {w}" for r, w in enumerate(whys) if w), "")


def _note(p: CardPaths, ways: Mapping[Tuple[int, int], Optional[Tuple[str, float]]], ranks: Sequence[int]) -> None:
    """Every pair, by rank, for the start's report of all ways between the cards (``formhp_way_guard``: FORMHP-WAY)."""
    try:
        from flliper.srt import formhp_way_guard as WG
    except ImportError:                          # (a tree without it: the lines above say the same)
        return
    for (a, b), w in ways.items():
        WG.note("swap", ranks[b + 1], ranks[a + 1], w[0] if w else WG.RAM, (w[1] or None) if w else None, "" if w else p.reason(a, b))


def _say_ram(p: CardPaths, peers: Sequence[int], members: Sequence[int], why: str = "") -> int:
    """One error line for every pair of cards that has no way of its own, with the reason. -> how many"""
    far = over_ram(p, len(peers))
    for (a, b), w in far.items():
        logger.error("%s %s <- %s goes over the host's RAM: %s", MARK, _name(a, peers, members), _name(b, peers, members), why or w)
    return len(far)


def _open_stations(p: CardPaths, cpu_group: Any, device: Any, *, rank: int, host_rank: int, peers: Sequence[int], members: Sequence[int], world: int, alike: bool, mods: Mapping[int, Any], lib: Any,
                   cuda: Any) -> None:
    """COLLECTIVE: the V100s' landing areas (``formhp_card_station``). What the fields are and how wide is asked of a card that holds the others' form (the 5090's and the 3080s' are the same: ``open_swap_direct``
    has compared them). Never raises for one rank's failure."""
    from flliper.srt.layers.moe import formhp_card_station as ST

    if not members:
        return
    n = 0
    try:
        n = ST.places()
    except Exception as exc:  # noqa: BLE001 -- the host's word counts
        logger.warning("%s rank %d: how many places a landing area has is not known here: %s: %s", MARK, rank, type(exc).__name__, exc)
    n = sd._gather(cpu_group, n)[host_rank]                                      # (a rank with other settings would stand alone at the next gather)
    if n <= 0:
        return
    mine: Any = None
    try:
        if rank not in members and mods:
            mine = {int(l): w for l, w in ((l, _widths(m)) for l, m in mods.items()) if w}
        picks = sd.selftest_source_rows(sorted(mods), CHECK_EXPERTS, lambda l: int(_first(mods[l]).shape[0])) if mods and (alike or rank not in members) else []
    except Exception as exc:  # noqa: BLE001 -- this card has nothing to check with: its pairs say so
        picks = []
        logger.warning("%s rank %d: no experts for the check of the landing areas: %s: %s", MARK, rank, type(exc).__name__, exc)
    geo: Dict[int, Dict[str, int]] = {}
    for g in sd._gather(cpu_group, mine):
        geo.update(g or {})
    p.station = ST.open_station(cpu_group, device, rank=rank, host_rank=host_rank, peers=peers, members=members, world=world, geo=geo, alike=alike, rows_of=lambda l, j: _rows_of(mods[l], j), picks=picks,
                                lib=lib, cuda=cuda, n=n)
    if p.station is not None:
        p.station.away = p.away
    if p.station is not None and rank == host_rank:
        for s in {s for ab in p.station.gbps for s in ab if s in p.v100}:
            p.layouts.setdefault(s, {}).update(p.station.geo.layouts())


def _first(mod: Any) -> torch.Tensor:
    return getattr(mod, sd._field_params()[0][1]).data


def _widths(mod: Any) -> Dict[str, int]:
    """{field: bytes of one expert} of a layer; {} = no expert of it has a row here."""
    n = int(_first(mod).shape[0])
    return {f: int(t.numel()) * int(t.element_size()) // n for f, t in ((f, getattr(mod, name).data) for f, name in sd._field_params())} if n else {}


def _name(seat: int, peers: Sequence[int], members: Sequence[int]) -> str:
    return "5090" if seat == HOST else f"{'V100' if peers[seat] in members else '3080'} (seat {seat})"


def over_ram(p: CardPaths, seats: int) -> Dict[Tuple[int, int], str]:
    """{(the card that gets the expert, the one that has him): the reason} of every pair without a way card to card."""
    return {(a, b): p.reason(a, b) for a in range(HOST, seats) for b in range(HOST, seats) if a != b and p.way(a, b) is None}


def _check_writes(p: CardPaths, cpu_group: Any, device: Any, *, rank: int, host_rank: int, peers: Sequence[int], members: Sequence[int], fast: Sequence[int], regions: Mapping[int, Any], every: Sequence[Any],
                  mods: Mapping[int, Any]) -> Dict[Tuple[int, int], float]:
    """COLLECTIVE: every V100 writes two whole experts of every 3080 back into the slots it has read them from, and the 5090 those of every V100 whose arena is open to it, one writer at a time; the owner
    has the same checksums afterwards. -> the pairs that passed ((:data:`HOST`, seat) = the 5090 into that V100). A slot that has not gets the bytes it had: they are its expert's."""
    out: Dict[Tuple[int, int], float] = {}
    keep: List[Dict[str, torch.Tensor]] = []
    lost = ""
    try:
        if rank in peers and every[rank] is not None:
            keep = [{f: t.detach().to("cpu", copy=True) for f, t in _rows_of(mods[l], j).items()} for l, j in every[rank][1]]
    except Exception as exc:  # noqa: BLE001 -- told to the others, who stand at the gather: nobody writes into a card that has not put its bytes by
        keep, lost = [], f"its owner could not put its bytes by: {type(exc).__name__}: {exc}"[:200]
    shut = sd._gather(cpu_group, lost)                                         # (nobody writes before every owner has them)
    for writer, targets in [(m, fast) for m in members] + [(host_rank, members)]:
        res: List[Tuple[int, float, str]] = []
        if rank == writer:
            for r in targets:
                if r not in regions or every[r] is None:
                    continue
                s = peers.index(r)
                if shut[r]:
                    res.append((s, 0.0, shut[r]))
                    continue
                try:
                    res.append((s, max(_write_back(p, s, int(l), int(j), device) for l, j in every[r][1]), ""))
                except Exception as exc:  # noqa: BLE001 -- this pair stays with RAM
                    res.append((s, 0.0, f"{type(exc).__name__}: {exc}"[:200]))
                    try:
                        sd._cur_sync(device)                                   # (what it has begun is through before the slot is looked at)
                    except Exception as again:  # noqa: BLE001 -- the same failure once more: the others stand at the gather, they are told the first
                        logger.warning("%s rank %d: behind the refused write: %s: %s", MARK, rank, type(again).__name__, again)
        told = sd._gather(cpu_group, res)[writer]
        bad = ""
        if rank in targets and every[rank] is not None:
            try:
                sd._cur_sync(device)
                for (l, j), want, had in zip(every[rank][1], every[rank][2], keep):
                    rows = _rows_of(mods[l], j)
                    if tuple(sd.bytes_checksum(torch.cat([t.reshape(-1).view(torch.uint8) for t in rows.values()]))) != tuple(want):
                        bad = f"layer {l} slot {j} had another checksum afterwards; its bytes are put back"
                        for f, t in rows.items():
                            t.copy_(had[f])
                sd._cur_sync(device)
            except Exception as exc:  # noqa: BLE001
                bad = f"{type(exc).__name__}: {exc}"[:200]
        after = sd._gather(cpu_group, bad)
        w = peers.index(writer) if writer in peers else HOST
        for s, rate, why in told:
            why = why or after[peers[s]]
            if why:
                logger.warning("%s write of seat %d into seat %d refused: %s", MARK, w, s, why)
            else:
                out[(w, int(s))] = float(rate)
    p.pushed = 0
    return out


def _write_back(p: CardPaths, target: int, l: int, j: int, device: Any) -> float:
    lay = p.layouts[int(target)][int(l)]
    buf = {f: torch.zeros(int(lay[f][0]), dtype=torch.uint8, device=device) for f, _n in sd._field_params()}
    p.pull(target, l, j, buf)
    sd._cur_sync(device)
    t0 = time.perf_counter()
    p.push(target, l, j, buf)
    sd._cur_sync(device)
    return sum(int(t.numel()) for t in buf.values()) / max(1e-9, time.perf_counter() - t0) / 1e9


def _check_pair(p: CardPaths, source: int, picks: Sequence[Tuple[int, int]], sums: Sequence[Any], device: Any) -> float:
    best = 0.0
    for (l, j), want in zip(picks, sums):
        lay = p.layouts[source][int(l)]
        buf = {f: torch.zeros(int(lay[f][0]), dtype=torch.uint8, device=device) for f, _n in sd._field_params()}
        n = sum(int(t.numel()) for t in buf.values())
        for _ in range(2):
            sd._cur_sync(device)
            t0 = time.perf_counter()
            p.pull(source, l, j, buf)
            sd._cur_sync(device)
            best = max(best, n / max(1e-9, time.perf_counter() - t0) / 1e9)
        if tuple(sd.bytes_checksum(torch.cat(list(buf.values())))) != tuple(want):
            raise RuntimeError(f"layer {l} slot {j} reads with another checksum than its owner's")
    p.pulled = 0
    return best
