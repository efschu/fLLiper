# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PD, the store of the Form B host's card (``formhp_pd_supply.Store``): where every expert stands by the tier map of this moment, and how it gets into the ring.

  own rows       the kernel reads them where they stand
  RAM            the shared cold file (``layers/moe/formhp_peer_cold.ColdShare``): one copy a row's two runs of bytes, straight from the file. A row whose pages are not registered with CUDA (``FLLIPER_FORMHP_COLD_
                 PAGED_GIB``: such a copy holds its caller for 5 ms) goes through :class:`Landing`, a thread copies it there
  a 3080         ``formhp_card_paths.CardPaths.pull``: out of its arena over the switch, the RAM's link does not see it
  a V100         nobody has its arena mapped. On its lane's thread it lays the row into a place of its landing area (``layers/moe/formhp_card_station``, :class:`Area`), this card's engine copies it out of there:
                 the RAM's link does not see it. Without such an area it sends the row into :class:`Landing` (``formhp_bufswap_lanes.RING_LANDING``), over the host's RAM: FORMHP-WAY says that as an error

All of them hold the same bytes: a format whose rows differ from card to card has no such store (:func:`unfit`). The tables stand still while a prompt's pass runs: whoever moves an expert does so on the
scheduler's thread, between two passes; they are read anew for every piece."""

from __future__ import annotations

import contextlib
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from flliper.srt.formhp_pd_form import as_block, no_kernel, row
from flliper.srt.formhp_pd_supply import CARD, OWN, PUSH, RAM, Coming, Source
from flliper.srt.layers.moe.formhp_landing import HERE, LOCK, Landing, Sent, landing_path, moved

logger = logging.getLogger(__name__)
MARK = "FORMHP-PD"
#: seconds a card has to send an expert
SEND_S = 10.0
#: s a piece waits for ALL places of a V100's landing area while the exchange's last experts leave them; behind that it takes those that are free, if there is one
ALL_S = 0.02
#: ``FLLIPER_FORMHP_PD_LANES``: streams the waves are copied on in turn, read whenever a ring is opened: what one copy costs besides its bytes passes while another's bytes come
ENV_LANES, LANES = "FLLIPER_FORMHP_PD_LANES", 2


def lanes() -> int:
    try:
        return max(1, min(4, int(os.environ.get(ENV_LANES, "").strip() or LANES)))
    except ValueError:
        return LANES


#: how an expert's bytes come over the card's link: out of another card's arena, out of a V100's landing area, out of the landing place, out of the shared file. In this order a wave's copies are handed to the card: what
#: comes from card to card first
KINDS = ("card", "area", "landed", "RAM")


def covered(spans: Sequence[Tuple[float, float]]) -> float:
    """How long at least one of the ``spans`` lasted."""
    out, end = 0.0, float("-inf")
    for s, e in sorted(spans):
        out += max(0.0, e - max(s, end))
        end = max(end, e)
    return out


class Held:
    """A place of a landing area that is somebody's for a while (``formhp_card_station.Pool`` asks): the next one gets it once that is over and nobody writes there any more."""

    def __init__(self) -> None:
        self.over, self.writes = False, []

    def ended(self) -> bool:
        return self.over and not any(w() for w in self.writes)


class Area(Landing):
    """The landing area of the V100 on ``seat`` (``formhp_card_station.Station``) with the books of :class:`Landing`: whoever has an expert lays him into a place, this card copies him out of it into the ring, and the place
    is free again when that copy is through.

    The exchange between the cards uses the same places. No expert moves while a prompt's pass runs: for the length of a piece all of them that nobody has are this one's (:meth:`begin`), then they go back
    (:meth:`give`). ``mine`` = places that are this one's without asking.

    HOW MANY, reckoned. A V100 looks at its lane every 0.2 ms and says so when the row lies there; the copy takes 0.8 ms (DeepSeek-V4.1: 11 MB, 13.9 GB/s). That is 1.3 ms an expert with one place, 8.7 GB/s;
    of two one is filled while the other is read. The most a piece has asked for is 14.7 GB in 6 s (33 654 tokens): 2.5 GB/s."""

    def __init__(self, station: Any, seat: int, mine: Optional[Sequence[int]] = None):
        self.station, self.seat, self.lent, self.held = station, int(seat), mine is None, {}
        self.stream: Any = None                              # (of the copies out of it, :meth:`HomeStore.ahead`)
        self._books(int(station.geo.n), () if mine is None else mine)

    def begin(self, coming: Sequence[Any]) -> None:
        super().begin(())                                    # (behind this nobody copies out of a place)
        if self.lent:
            self.give()
            if coming:
                self.mine = self.places = self._hold()
        if coming and not self.places:
            raise RuntimeError(f"{MARK}: somebody still writes into every place of seat {self.seat}'s landing area that is this card's")
        self.coming = list(coming)

    def _hold(self) -> List[int]:
        """The places the exchange has left. Its last experts are still on their way through the others, and nobody but this loop brings them to their end: the exchange goes on behind the pass only.

        ONE THREAD. The exchange and the prompt are computed by the same thread here, the scheduler's, so nobody else asks these experts at the same moment. Were it two, the places and what is copied through them have
        locks of their own (``formhp_card_station.Pool``, ``Job``); only the thread that has begun a copy sends it, so this one would wait for the other's next boundary."""
        pool, t0 = self.station.pool, time.monotonic()
        while (free := pool.free(self.seat)) < pool.n:
            if time.monotonic() - t0 > (ALL_S if free else SEND_S):
                break
            pool.urge(self.seat)
            time.sleep(1e-4)
        if not free:
            raise RuntimeError(f"{MARK}: no place of seat {self.seat}'s landing area came free within {SEND_S:.0f} s")
        while pool.free(self.seat):
            pool.hold(self.seat, lambda k: self.held.setdefault(k, Held()))
        return sorted(self.held)

    def give(self) -> None:
        """What was the exchange's is the exchange's again; a place somebody may still write into, once he has."""
        for k, h in self.held.items():
            h.over, h.writes = True, self.kept.get(k, [])
        self.held, self.kept, self.mine, self.places = {}, {}, [], []

    def like(self, layer: int) -> int:
        """The layer by whose measures an expert lies in a place: his own, or, where he is asked for by a number that is no layer, any (all experts of a pass have one form; :meth:`runs` looks at the sizes)."""
        return int(layer) if int(layer) in self.station.geo.off else min(self.station.geo.off)

    def runs(self, place: int, layer: int, slot: Mapping[str, Tuple[int, int]]) -> List[Tuple[int, int, int]]:
        """(to, from, bytes) of every field of the expert of ``layer`` in ``place``. ``slot[f]`` = (address, bytes) of his slot in the ring."""
        st, out = self.station, []
        layer = self.like(layer)
        at, there = st.geo.at(layer, int(place)), st.geo.off[layer][0]
        for f, (to, n) in slot.items():
            if int(there[f][1]) != int(n):
                raise RuntimeError(f"{MARK}: layer {layer} field {f}: {there[f][1]} bytes in seat {self.seat}'s landing area, {n} in the ring")
            out.append((int(to), int(st.address(self.seat, at, f)), int(n)))
        return out


class HomeStore:
    """``bytes`` = of an expert's two runs in RAM, ``as_block(gu, down)`` = ring rows as the kernel reads them."""

    #: whose store this is: 0 = the host's card, 1 + s = the partner card of seat s
    me = 0

    def __init__(self, *, device: Any, tier_map: Any, share: Any, own: Callable[[int], Any], bytes: Tuple[int, int], as_block: Callable[[torch.Tensor, torch.Tensor], Any], paths: Any = None,
                 board: Any = None, landing: Optional[Landing] = None, copy: Optional[Callable[[int, int, int], None]] = None):
        self.device, self.map, self.share, self.own, self.bytes, self.as_block = torch.device(device), tier_map, share, own, bytes, as_block
        self.paths, self.board, self.landing = paths, board, landing
        #: the landing areas experts come through, by whose they are; of the piece's experts those that go through a place on their way, and where it is; what FORMHP-WAY has been told
        self.areas: Dict[int, Area] = {}
        self.lands: Dict[Coming, Optional[Landing]] = {}
        self._said_way: Dict[int, Tuple[str, str]] = {}      # (by the card they come from)
        self.streams = [torch.cuda.Stream(self.device)] if self.device.type == "cuda" else []
        self._copy, self._given, self._turn = copy or self._cuda_copy(), copy is not None, 0
        self.ring = self.gu = self.down = self._here = None
        self.threads = ThreadPoolExecutor(3, thread_name_prefix="formhp-pd-landing")
        #: over all pieces, ms of the loader's thread: waiting for a free landing place, for rows of the RAM no card may read by itself, for a V100's, for a free place in a landing area, for the V100 to lay its row
        #: there, and in the copy calls; ms any copy was under way on the
        #: card, and ms and MB of each kind; pages that came back from the swap device
        self.clock: Dict[str, float] = {"landing busy ms": 0.0, "paged rows ms": 0.0, "V100 ms": 0.0, "area busy ms": 0.0, "area sent ms": 0.0, "calls ms": 0.0, "copies ms": 0.0, **{f"{k} {u}": 0.0 for k in KINDS for u in ("ms", "MB")},
                                       "paged rows": 0, "swapped pages": 0, "in one call": 0}
        #: (in front of them, which way they come, bytes, behind them, the card they come from or None) of some copies handed over together
        self._marks: List[Tuple[Any, str, int, Any, Optional[int]]] = []
        #: {card: [MB, ms at least one copy from it was under way]}, 0 = the RAM; and of all of them together, over all pieces
        self.came: Dict[int, List[float]] = {}
        self.all_came = [0.0, 0.0]
        #: the V100s' seats, and a stream of its own for each of them whose arena this card reads: its link is half as fast as this card's, and nothing else waits behind it
        self.v100, self.beside = frozenset(getattr(paths, "v100", None) or ()), {}
        self._wave = 0                                       # (where the copies of the wave that came last begin in them)
        from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, peer_seat

        self.HOST, self.CPU, self.seat = TIER_HOST, TIER_CPU, peer_seat

    def _cuda_copy(self) -> Callable[[int, int, int], None]:
        from flliper.srt.distributed.device_communicators import barlink_bar1 as bb

        cuda = bb._Cuda()
        return lambda dst, src, n: cuda.memcpy_async(dst, src, n, int(torch.cuda.current_stream(self.device).cuda_stream))

    def open_ring(self, slots: int) -> None:
        """Its memory, out of whatever pool is current: it is there for a prompt's pieces only."""
        self.gu, self.down = (torch.empty((int(slots), n), dtype=torch.uint8, device=self.device) for n in self.bytes)
        self.ring = self.as_block(self.gu, self.down)
        while self.streams and len(self.streams) < lanes():
            self.streams.append(torch.cuda.Stream(self.device))
        self._places: Dict[int, Dict[str, Tuple[int, int]]] = {}

    def close_ring(self) -> None:
        self.ring = self.gu = self.down = None
        self._places = {}

    # -- where
    def sources(self, block: int) -> List[Source]:
        tier, slot, row = (t[int(block)].tolist() for t in self.map.host_tables())
        here = self._in_place()[int(block)]
        out = []
        for e, t in enumerate(tier):
            if t == self.HOST:
                out.append(Source(OWN, (slot[e],)))
            elif t == self.CPU:
                out.append(Source(RAM, (int(block), row[e], int(bool(here[row[e]])))))
            else:
                seat = self.seat(t)
                if seat is None:
                    raise RuntimeError(f"{MARK}: block {block} expert {e} stands in tier {t}, which is no card and not the RAM")
                straight = self.paths is not None and self.paths.ok(-1, seat)
                out.append(Source(CARD if straight else PUSH, (int(block), int(seat), slot[e])))
        return out

    def _in_place(self) -> Any:
        """bool [blocks, rows] of the cold file: this card copies the row straight out of it. Looked at once a piece (:meth:`ahead` ends the asking for one)."""
        if self._here is None:
            self._here = self.share.rows_here()
        return self._here

    # -- how
    def _through_landing(self, c: Coming) -> bool:
        return c.source.way == PUSH or c.source.way == RAM and not c.source.at[2]

    def may_skip(self, c: Coming) -> bool:
        """May an expert be left out that was announced (:meth:`ahead`)? One that comes through the landing memory is sent for already, and they are taken in their order."""
        return not self._through_landing(c)

    def _area(self, seat: int) -> Optional[Area]:
        """The landing area that what card ``seat`` sends comes through; None = there is none, or the check of the pair at the start did not pass."""
        st = getattr(self.paths, "station", None)
        if st is None or not st.ok(-1, seat):
            return None
        if seat not in self.areas:
            self.areas[seat] = Area(st, seat)
        return self.areas[seat]

    def ahead(self, coming: Sequence[Coming]) -> None:
        self._here = None
        via = {a: self._area(a) for a in {c.source.at[1] for c in coming if c.source.way == PUSH}}              # (asked anew every piece: it can be switched off and fail in service)
        self.lands = {c: (via[c.source.at[1]] if c.source.way == PUSH else None) or self.landing for c in coming if self._through_landing(c)}
        none = sum(land is None for land in self.lands.values())
        if none:
            raise RuntimeError(f"{MARK}: {none} experts have to come through page-locked memory, and there is none")
        try:
            for land in ([self.landing] if self.landing is not None else []) + list(self.areas.values()):
                land.begin([c for c in coming if self.lands.get(c) is land])                    # (every time he comes: an order that names a block again brings him into the same slot some pieces later, alike in all he is)
        except BaseException:                                # (a piece that does not begin has no end: the exchange gets its places back here)
            for area in self.areas.values():
                area.give()
            raise
        for area in self.areas.values():                     # (one a V100: its link is half as fast as this card's, both are read at once)
            if self.streams and area.stream is None:
                area.stream = torch.cuda.Stream(self.device)
        for seat in {c.source.at[1] for c in coming if c.source.way == CARD} & self.v100:
            if self.streams and seat not in self.beside:
                self.beside[seat] = torch.cuda.Stream(self.device)
        for card, land in {self._from(c): self.lands.get(c) for c in coming if c.source.way in (CARD, PUSH)}.items():
            if card not in (None, self.me):
                self._say_way(card, land)

    def _from(self, c: Coming) -> Optional[int]:
        """The card that has him, as :attr:`me` counts; None = none has."""
        return c.source.at[1] + 1

    def _say_way(self, card: int, land: Optional[Landing]) -> None:
        """For the report of all ways between the cards (``formhp_way_guard``): how ``card``'s experts come to this one, whenever that is new. ``land`` = whose places they go through, None = they are read where they
        stand."""
        pair, why = (self.me - 1, card - 1), ""
        way, rate = getattr(self.paths, "way", lambda *_a: None)(*pair) or ("barlink", None)
        if isinstance(land, Area):
            way, rate = "barlink", land.station.gbps.get(pair)
        elif land is not None:
            way, rate, why = "ram", None, getattr(self.paths, "reason", lambda *_a: "")(*pair) or "neither card reaches a landing area of the other: page-locked memory"
        if self._said_way.get(card) == (way, why):
            return
        self._said_way[card] = way, why
        try:
            from flliper.srt.formhp_way_guard import note
        except ImportError:                                  # (a tree without it)
            if why:
                logger.error("%s what card %d has comes to card %d over the host's RAM: %s", MARK, card, self.me, why)
            return
        note("supply", card, self.me, way, rate or None, why)

    def _send(self, c: Coming, slot: int) -> Callable[[], None]:
        land = self.landing
        if c.source.way == RAM:
            l, row, _h = c.source.at
            base, at = int(self.share.base_ptr()), [int(v) for v in self.share.offs[l, row]]
            to = land.ptr + slot * land.per
            jobs = [self.threads.submit(moved, to + off, base + o, n) for o, off, n in zip(at, (0, self.bytes[0]), self.bytes)]
            return Sent(lambda: sum(j.result() for j in jobs), lambda: not all(j.done() for j in jobs), lambda: [j.cancel() for j in jobs] and None)
        from flliper.srt.layers.moe import formhp_bufswap_lanes as LN

        l, seat, there = c.source.at
        ask = (LN.RING_LANDING, slot * land.per, land.per, 0) if self.lands.get(c) is land else None
        if ask is None:
            from flliper.srt.layers.moe.formhp_card_station import pack

            ask = LN.RING_STATION_GIVE, pack(seat, slot), 0, 0
        t0 = time.monotonic()
        while not self.board.can_post(seat, 1):
            if time.monotonic() - t0 > SEND_S:
                raise RuntimeError(f"{MARK}: seat {seat} answers nothing on its lane")
            time.sleep(1e-4)
        seq = self.board.post(seat, [(l, c.expert, there, *ask)])[0]

        def there_now() -> None:
            t0 = time.monotonic()
            while True:
                got, aux = self.board.status(seat, seq)
                if got == LN.DONE:
                    return
                if got != LN.PENDING or time.monotonic() - t0 > SEND_S:
                    raise RuntimeError(f"{MARK}: seat {seat} did not send block {l} expert {c.expert}" + (f" (refused, {aux})" if got == LN.FAIL else " (what it answered is not kept)" if got != LN.PENDING else f" within {SEND_S:.0f} s"))
                time.sleep(5e-5)

        return Sent(there_now, lambda: not self.board.answered(seat, seq))             # (a card answers behind its last byte, or that it sends none)

    def bring(self, wave: Sequence[Coming], after: Any) -> Any:
        if not self.streams:
            self._bring(wave, None)
            return None
        torch.cuda.set_device(self.device)                   # (the supply's own thread)
        stream = self.streams[self._turn % min(lanes(), len(self.streams))]
        self._turn, self._wave = self._turn + 1, len(self._marks)
        with torch.cuda.stream(stream):
            if after is not None:
                stream.wait_event(after)
                for area in self.areas.values():
                    area.stream.wait_event(after)
                for other in self.beside.values():
                    other.wait_event(after)
            used, ev = self._bring(wave, stream)
        for s in used:
            self.landing.busy[s] = ev
        return ev

    def copied(self) -> List[Tuple[Any, str, Any]]:
        """The copies of the wave that was brought last: (the mark in front of them, which way they come, the mark behind them) each."""
        return [(was, kind, ev) for was, kind, _n, ev, _card in self._marks[self._wave:]]

    def over(self) -> None:
        """The piece is over, or given up. Its copies are through behind this, those of a wave that broke off in the middle too: nothing comes late into a ring that is somebody else's memory by then. How long they took
        on the card."""
        for stream in self.streams + [area.stream for area in self.areas.values() if area.stream is not None] + list(self.beside.values()):
            stream.synchronize()
        if self._marks:
            base, spans, of = self._marks[0][0], [], {}
            for a, kind, nbytes, b, card in self._marks:
                s, e = base.elapsed_time(a), base.elapsed_time(b)
                spans.append((s, e))
                self.clock[f"{kind} ms"] += e - s
                self.clock[f"{kind} MB"] += nbytes / 1e6
                if card is not None:
                    of.setdefault(card, []).append((s, e, nbytes))
            self.clock["copies ms"] += covered(spans)
            for card, some in of.items():
                got = self.came.setdefault(card, [0.0, 0.0])
                got[0] += sum(n for _s, _e, n in some) / 1e6
                got[1] += covered([(s, e) for s, e, _n in some])
            self.all_came[0] += sum(m[2] for m in self._marks) / 1e6
            self.all_came[1] += covered(spans)
        self._marks = []
        if self.landing is not None:
            self.clock["swapped pages"] += self.landing.swapped
            self.landing.swapped = 0
        for area in self.areas.values():                     # (nobody writes there for this piece any more, or the place is kept from everybody else)
            area.begin(())

    def _out_of_areas(self, some: Sequence[Coming], last: Dict[int, Any], wait: bool) -> List[Coming]:
        """Experts of a wave that come through a landing area, each of them as soon as he stands there, on that area's stream: his place is free again when his copy alone is through, and what comes out of RAM or of
        another V100 runs beside it. ``last`` gets the event behind the last copy out of each area. ``wait`` False: whoever would have to wait until a place is free is left -> those."""
        left, full, k, t = [], set(), self.clock, time.perf_counter
        for area in self.areas.values():                     # (as far ahead as there are places)
            area.ask(self._send)
        for c in some:
            area, t0 = self.lands[c], t()
            if area.taken >= area.asked:                     # (all of them are being read, or their readers wait for the ring's slots: the first one that is through)
                if not wait:
                    full.add(area.seat)
                else:
                    area.ask(self._send, 1)
            if area.seat in full:                            # (they are taken in their order)
                left.append(c)
                continue
            t1 = t()
            place = area.take(c)
            t2 = t()
            runs = area.runs(place, c.source.at[0], self.places(c.slot))
            with torch.cuda.stream(area.stream) if area.stream is not None else contextlib.nullcontext():
                was = self._mark(area.stream)
                self._hand_over(runs)
                ev = area.busy[place] = self._mark(area.stream)
            if ev is not None:
                self._marks.append((was, "area", sum(n for _to, _at, n in runs), ev, area.seat + 1))
                last[area.seat] = ev
            area.ask(self._send)
            for what, ms in (("area busy ms", t1 - t0), ("area sent ms", t2 - t1), ("calls ms", t() - t2)):
                k[what] += 1e3 * ms
        return left

    def _bring(self, wave: Sequence[Coming], stream: Any) -> Tuple[List[int], Any]:
        far, beside = [c for c in wave if isinstance(self.lands.get(c), Area)] if self.areas else [], {}
        if self.areas:                                       # (from card to card first, and nobody waits for a place while there is something else to launch)
            wave, far = [c for c in wave if not isinstance(self.lands.get(c), Area)], self._out_of_areas(far, beside, False)
        used, runs, k, t = [], {n: [] for n in KINDS if n != "card"}, self.clock, time.perf_counter
        cards: Dict[int, List[Tuple[int, int, int]]] = {}    # (the source's seat -> its copies: a card's come in one call, and their rate stands in the log)
        gu, down, (ng, nd) = int(self.gu.data_ptr()), int(self.down.data_ptr()), self.bytes
        t0 = t()
        if self.landing is not None:
            self.landing.ask(self._send, sum(self._through_landing(c) for c in wave))
        k["landing busy ms"] += 1e3 * (t() - t0)
        t0, waited = t(), 0.0

        def go() -> Any:
            """What has been gathered so far goes to the card's queue -> the event behind it."""
            for seat in [s for s in cards if s in self.beside]:
                some, own = cards.pop(seat), self.beside[seat]
                was = self._mark(own)
                with torch.cuda.stream(own):
                    self._hand_over(some)
                beside[-1 - seat] = got = self._mark(own)
                self._marks.append((was, "card", sum(n for _to, _at, n in some), got, seat + 1))
            ev = self._mark(stream)
            for kind, card, some in [("card", s + 1, r) for s, r in cards.items()] + [(n, 0 if n == "RAM" else None, r) for n, r in runs.items()]:
                if some:
                    under_way = self._turn_for(kind)
                    self._hand_over(some)
                    was, ev = ev, self._mark(stream)
                    under_way(ev)
                    if stream is not None:
                        self._marks.append((was, kind, sum(n for _to, _at, n in some), ev, card))
            cards.clear()
            for some in runs.values():
                some.clear()
            return ev

        for c in wave:
            to_g, to_d = gu + c.slot * ng, down + c.slot * nd
            if self._through_landing(c):
                t1 = t()
                if self.landing.taken >= self.landing.asked:           # (more of them in this wave than there are places: the first ones' are used again)
                    behind = go()
                    for s in used:
                        self.landing.busy[s] = behind
                    used.clear()
                    self.landing.ask(self._send, 1)
                s = self.landing.take(c)
                t1 = t() - t1
                k["V100 ms" if c.source.way == PUSH else "paged rows ms"] += 1e3 * t1
                k["paged rows"] += c.source.way == RAM
                waited += t1
                at = self.landing.ptr + s * self.landing.per
                runs["landed"] += [(to_g, at, ng), (to_d, at + ng, nd)]
                used.append(s)
            elif c.source.way == RAM:
                l, row, _h = c.source.at
                base, (og, od) = int(self.share.base_ptr()), (int(v) for v in self.share.offs[l, row])
                runs["RAM"] += [(to_g, base + og, ng), (to_d, base + od, nd)]
            else:
                l, seat, there = c.source.at
                cards.setdefault(seat, []).extend(self.paths.runs(seat, l, there, self.places(c.slot)))
        ev = go()
        k["calls ms"] += 1e3 * (t() - t0 - waited)
        if far:
            self._out_of_areas(far, beside, True)
        if beside:                                           # (the wave is there when all of them are)
            for other in beside.values():
                stream.wait_event(other)
            ev = self._mark(stream)
        return used, ev

    def rates(self, since: Optional[Tuple[Mapping[int, Sequence[float]], Sequence[float]]] = None) -> str:
        """What this card's link brought while anything was on it, and what came from every card by itself, in one line of the log ("" = nothing). A pair's rate counts the time in which at least one copy from that card
        was under way, also behind another card's in this one's copy engine: the link's own is the first figure. ``since`` = (:attr:`came`, :attr:`all_came`) as they were."""
        was, all_was = since or ({}, (0.0, 0.0))
        mb, ms = (a - b for a, b in zip(self.all_came, all_was))
        if mb <= 0:
            return ""
        rate = lambda a, b: f"{a / 1e3:.1f} GB at {a / max(b, 1e-6):.1f} GB/s"  # noqa: E731   (MB a ms)
        some = {c: [a - b for a, b in zip(now, was.get(c, (0.0, 0.0)))] for c, now in sorted(self.came.items())}
        return (f"{MARK} LINK card {self.me}: {rate(mb, ms)} while anything came, {ms / 1e3:.2f} s; "
                + ", ".join(f"{'out of RAM' if c == 0 else f'from card {c}'} {rate(*v)}" for c, v in some.items() if v[0] > 0))

    def _turn_for(self, kind: str) -> Callable[[Any], None]:
        """Called in front of a wave's copies of a kind -> what is told the event behind them."""
        return lambda _ev: None

    @staticmethod
    def _mark(stream: Any) -> Any:
        if stream is None:
            return None
        ev = torch.cuda.Event(enable_timing=True)
        ev.record(stream)
        return ev

    def _hand_over(self, runs: Sequence[Tuple[int, int, int]]) -> None:
        """A wave's copies, (to, from, bytes) each, on this card's stream: one call of the swap engine (``formhp_swap_engine.submit_copies``, C++), which nobody holds the interpreter's lock for. A hundred calls
        a wave from here took milliseconds beside a compute that launches meanwhile."""
        if not self._given:
            from flliper.srt.layers.moe import formhp_swap_engine as se

            ops = se.copy_ops(len(runs))
            ops["dst"], ops["src"], ops["width"] = np.array(runs, dtype=np.uint64).T
            if se.submit_copies(self.device, torch.empty(0), ops, "pd_ring"):
                self.clock["in one call"] += 1
                return
        for to, at, n in runs:                               # (no engine, or it paused: the same copies one by one)
            self._copy(to, at, n)

    def places(self, slot: int) -> Dict[str, Tuple[int, int]]:
        """(address, bytes) of every field of a slot of the ring."""
        got = self._places.get(slot)
        if got is None:
            rows = {f: getattr(self.ring, f)[slot] for f in row()}
            if not all(t.is_contiguous() for t in rows.values()):
                raise RuntimeError(f"{MARK}: the ring's rows are no runs of bytes")
            got = self._places[slot] = {f: (int(t.data_ptr()), int(t.numel()) * int(t.element_size())) for f, t in rows.items()}
        return got


# ---- of this process ----------------------------------------------------------------------------------------------------------------------------


def unfit() -> Optional[str]:
    """Why this process's card has no such store; None = it has one."""
    from flliper.srt import formhp_pf2b_boot as _boot
    from flliper.srt.formhp_worker_forward import get_formhp_host_runtime
    from flliper.srt.layers.moe import formhp_swap_direct as _sd
    from flliper.srt.layers.moe.formhp_peer_cold import SHARE

    try:
        get_formhp_host_runtime()
    except Exception as exc:  # noqa: BLE001
        return f"no Form B host here ({type(exc).__name__})"
    if not _sd._fmt().layout_identity:
        return "the experts' rows differ from card to card"
    if (why := no_kernel()) is not None:
        return why
    share = SHARE["share"]
    if share is None or not share.active:
        return "the experts in RAM lie in no shared file"
    drv = _boot.host_cascade()
    if getattr(drv, "_bufswap", None) is None:
        return "no exchange with lanes to the partner cards"
    return None


def home_store(device: Any, own: Callable[[int], Any], blocks: Sequence[int]) -> HomeStore:
    """The store over what this process has. The experts of all ``blocks`` are of one kind and one size (raises otherwise)."""
    from flliper.srt import formhp_pf2b_boot as _boot
    from flliper.srt.formhp_worker_forward import get_formhp_host_runtime
    from flliper.srt.layers.moe import formhp_bufswap_peer as _bp
    from flliper.srt.layers.moe.formhp_peer_cold import SHARE

    share, drv, rt = SHARE["share"], _boot.host_cascade(), get_formhp_host_runtime()
    shapes = {share.geometry_of(b) for b in blocks}
    if len(shapes) != 1:
        raise RuntimeError(f"{MARK}: the blocks' rows have {len(shapes)} different sizes")
    gu_shape, down_shape, _pitch, _off = next(iter(shapes))
    ng, nd = (int(torch.Size(s).numel()) for s in (gu_shape, down_shape))
    mailbox = getattr(drv, "mailbox", None)
    bar, path = getattr(mailbox, "bar", None), str(getattr(mailbox, "path", "") or "")
    with LOCK:
        land = HERE["landing"]
        if land is None or land.per != ng + nd:
            land = HERE["landing"] = Landing(landing_path(_bp.paths_for(path)["lanes"]), ng + nd)
            from flliper.srt.formhp_host_konto import note_shared

            note_shared("pd_landing", land.slots * land.per, f"{MARK}: {land.slots} experts on their way to the 5090 through page-locked memory")
            import atexit

            atexit.register(lambda p=land.path: os.path.exists(p) and os.unlink(p))
    return HomeStore(device=device, tier_map=rt.tier_map, share=share, own=own, bytes=(ng, nd), as_block=as_block(blocks),
                     paths=getattr(bar, "paths", None), board=drv._bufswap.board, landing=land)


def helpers(store: HomeStore, hidden: int, routes: int, experts: int, blocks: int, rows: int) -> Any:
    """The cards that compute the experts they hold for this one's pieces of up to ``rows`` rows (``formhp_pd_help.Help``): the 3080s, in their lent rows. None = there are none, said why. Asked once."""
    if "help" in _STATE:
        return _STATE["help"]
    _STATE["help"] = None
    try:
        _STATE["help"] = _helpers(store, hidden, routes, experts, blocks, rows)
    except Exception as exc:  # noqa: BLE001 -- their experts come over to this card
        logger.warning("%s HELP none: %s: %s -- the partner cards' experts come over to this card", MARK, type(exc).__name__, str(exc)[:300])
    return _STATE["help"]


def _helpers(store: HomeStore, hidden: int, routes: int, experts: int, blocks: int, rows: int) -> Any:
    from flliper.srt import formhp_partner_lend as PL
    from flliper.srt import formhp_pd_help as PH
    from flliper.srt import formhp_peerwake as PW
    from flliper.srt import formhp_pf2b_boot as _boot
    from flliper.srt.distributed.device_communicators import barlink_bar1 as bb
    from flliper.srt.formhp_pd_here import help_path
    from flliper.srt.formhp_placement import peer_tier
    from flliper.srt.layers.moe import formhp_bufswap_lanes as LN
    from flliper.srt.layers.moe import formhp_bufswap_peer as BP
    from flliper.srt.layers.moe import formhp_formstore as FS
    from flliper.srt.layers.moe import formhp_swap_direct as sd

    lend, mailbox = PL.installed(), getattr(_boot.host_cascade(), "mailbox", None)
    lanes = getattr(mailbox, "bar", None)
    if lend is None or lanes is None or lanes.ptr is None:
        raise RuntimeError("no lent rows, or no lanes straight into the partner cards' arenas")
    places, most = {}, int(rows)
    for seat in sorted(lanes.layouts):
        some = sorted((l, r) for (t, l), r in lend.rows.items() if t == peer_tier(seat))[:2]
        if len(some) == 2:
            places[seat] = [(l, r.start) for l, r in some]
            most = min([most] + [len(r) * int(lanes.layouts[seat][l]["w13"][0]) // a_row for (l, r), a_row in zip(some, (2 * hidden + PH.routing_bytes(1, routes), 2 * hidden))])        # (rows and routing, sums)
    most = most // 8 * 8
    if not places or most < 8192:
        raise RuntimeError(f"the partner cards' lent rows hold {most} rows of a piece")
    seats, path = sorted(places), help_path(BP.paths_for(str(mailbox.path))["lanes"])
    dims = (len(seats), int(blocks), int(experts), most, int(routes))
    block = FS.PinnedBlock(PH.Shared.nbytes(*dims), shm_path=path)
    import atexit

    atexit.register(lambda: os.path.exists(path) and os.unlink(path))
    shared = PH.Shared(block.t, dims)
    shared.block = block
    shared.head[PH.HIDDEN] = int(hidden)
    shared.head[PH.SEATS: PH.SEATS + len(seats)] = seats
    at = {s: [int(lanes.ptr(s, l, "w13", first)) for l, first in places[s]] for s in seats}
    for s in seats:
        for a, more in zip(at[s], (PH.routing_bytes(most, routes), 0)):                                 # (a hole in the mapping is a refusal here, not a fault in the middle of a prompt)
            sd.check_range_known(f"seat {s}: the lent rows as this card sees them", a, 2 * most * int(hidden) + more)
        store.board.post(s, [(0, 0, 0, LN.RING_HELP, 0, 0, 0)])
    t0 = time.monotonic()
    while not all(int(shared.words[c][PH.THERE]) for c in range(len(seats))):
        if time.monotonic() - t0 > SEND_S:
            raise RuntimeError(f"seat {[s for c, s in enumerate(seats) if not int(shared.words[c][PH.THERE])]} did not open its part within {SEND_S:.0f} s")
        time.sleep(1e-3)
    none = [f"seat {s}: {shared.said(c)}" for c, s in enumerate(seats) if int(shared.words[c][PH.STATE]) < 0]
    if none:
        raise RuntimeError("; ".join(none))
    cuda, device = bb._Cuda(), store.device
    wire = PH.Wire({c: at[s][0] for c, s in enumerate(seats)}, {c: at[s][0] + 2 * most * int(hidden) for c, s in enumerate(seats)}, {c: at[s][1] for c, s in enumerate(seats)},
                   lambda to, frm, n: cuda.memcpy_async(to, frm, n, int(torch.cuda.current_stream(device).cuda_stream)), lambda c: lanes._fence(seats[c]))
    logger.info("%s HELP ON: seats %s compute the experts they hold in this card's wide pieces, in goes of up to %d rows; rows, routing and sums go straight between the cards", MARK, seats, shared.half)
    try:
        from flliper.srt.formhp_way_guard import note
    except ImportError:                                      # (a tree without the report of all ways between the cards)
        note = None
    for s in seats if note is not None else ():
        note("routing", 0, s + 1, "barlink")
    return PH.Help(shared, wire, seats, hidden, device, lambda on: (PW.ring_idle if on else PW.ring_busy)())


_STATE: Dict[str, Any] = {}
