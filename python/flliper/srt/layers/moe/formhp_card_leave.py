# SPDX-License-Identifier: Apache-2.0
"""karten-1229 (FORMHP-CARD-LEAVE): a partner card gives the memory of its experts back to its driver while the server runs, and has it again later: the user wants a card for something else for a while.

WHO SEES WHOSE MEMORY. The 5090 maps every layer of a V100's arena, and its landing area, out of its BAR1 (``formhp_card_direct``, ``formhp_card_station``); the other V100 has the arena open through the NVIDIA driver. None
of them notices when that memory goes: a pin ends with it, and what the 5090 writes from then on lands in whoever gets the place in BAR1 next. A 3080's memory is mapped by all the others, and every process was given its exports
at the start (``barlink_user_region.open_adopted_regions``), those that map nothing of it, too: as long as one is open somewhere, the driver keeps the memory. So there is an order, the same for both, and no deadline behind which
it goes on without an answer:

    1. nobody puts an expert on that card or takes one from it (the caller's; from :func:`unbind` on no card has a way to it either, ``CardPaths.away``)
    2. every READER, :func:`unbind`, asked again until nothing is left: copies that wait are called back, the ones that have begun are asked for, then the mappings go. The addresses stay that process's own, empty
    3. the CARD, :func:`give_back`, with every reader's last word. One is missing, or has something left: it raises, and the memory stays
       ..
    4. the CARD, :func:`take_again`: memory at the address it had, zeros, pinned as it was, and an offer for the readers
    5. every READER, :func:`rebind`: mapped where it was, a pattern read and one written in every layer
    6. the CARD, :func:`settled`, and every rank, :func:`joined`: the ways stand again

A change that is given up between 2 and 3 goes on with 4: the card still has its memory, and :func:`take_again` leaves that alone, and what lies in it. A card that is out is a reader all the same: its process
lives, and has the others' memory open until one of them is to go (``formhp_cards.Cards._not_open``). It sees that one again when it comes back itself, by the offer of a card that may never have gone (``_sees_the_others``).

WHERE IT RUNS. Each in its card's own process. The driver takes a registration, an opened handle or memory back only when the card is EMPTY, and holds up what other threads launch meanwhile (measured: the list at
``formhp_blocking_sync.nothing_owed``, which is asked here in front of every such call). So on a partner card no round may be armed: that is a kernel that waits on the card for the next request, in an idle server for ever. On the 5090
the rounds under way end first; the first piece waits for them, and the rest go at once. :func:`unbinding` and :func:`rebinding` are the same in steps, for a caller who wants a round in between.

WHY THE ADDRESSES STAY. The fields of every layer, the tables of a prompt's kernels and the recorded rounds of the card point into its arena, the plans of the 5090's engine into its mapping of it. The recorded rounds of a partner card
hold no other card's arena, only the exchange windows (``formhp_peer_graph.peer_endpoint``), and those stay.

Third-party projects: cuda-checkpoint takes a whole process off its card (no exported memory, cuIpc from driver 610 on, a V100 ends at 580); vLLM's and SGLang's sleep mode puts the whole server to sleep, their elastic
expert parallelism makes the groups anew over cards that are all alike. None lets go of ONE card's memory with the others reading on."""

from __future__ import annotations

import ctypes as C
import logging
import os
import time
from typing import Any, Dict, Iterator, List, Mapping, Sequence, Tuple

import torch

from flliper.srt.formhp_swallowed import note_poison
from flliper.srt.layers.moe import formhp_card_direct as cd

logger = logging.getLogger(__name__)
MARK = "FORMHP-CARD-LEAVE"
HOST = -1                           # the 5090 among the seats
ARENA, AREA = "arena", "landing area"
#: bytes of the pattern a way is proven with, in every layer and direction
CHECK = 4096


#: this process's ways to the other cards, or who gives them (``formhp_cards``): how much its driver has to take when cards come back (:func:`owed`)
HERE: Dict[str, Any] = {"paths": None}


class StillSeen(RuntimeError):
    """Somebody still has the card's memory mapped, or has not said that he has not: it stays."""


def _who(seat: int) -> str:
    return "the 5090" if int(seat) == HOST else f"seat {int(seat)}"


def why_not(p: Any, seat: int) -> str:
    """Why the card of ``seat`` cannot leave this server, "" = it can. ``p`` = the card paths (``lanes.paths``), here and everywhere below."""
    if p is None or p.here is None:
        return "the cards have no ways to each other in this start (FORMHP-CARD-PATHS)"
    if int(seat) in p.v100:
        if int(seat) not in p.readers:
            return "its experts do not lie in one piece the other cards open"
        why = p.stays.get(int(seat)) or (p.station.stays.get(int(seat)) if p.station is not None else "")
        return f"its memory would not come back to its addresses: {why}" if why else ""
    if not p.opened or not p.layers.get(int(seat)):
        return "its experts do not lie in memory of their own"
    return f"its memory could not be opened again, no process gets a file of another one: {p.fetch}" if p.fetch else ""


def readers(p: Any, seat: int) -> set:
    """The seats (:data:`HOST` = the 5090) that see something of that card's memory, cards that are out among them: :func:`give_back` wants a word of each. Of a 3080's everybody has the exports."""
    st = p.station
    if int(seat) not in p.v100:
        return ({HOST} | set(p.here.ranks)) - {int(seat)}
    return set(p.readers.get(int(seat), ())) | set(st.readers.get(int(seat), ()) if st is not None else ())


class _Adopted:
    """A 3080's memory as this process has it, by one of the regions it was opened in at the start: what :class:`formhp_card_direct.Reach` is for a V100's."""

    def __init__(self, region: Any, owner: int, n: int):
        self.region, self.owner, self.which = region, int(owner), range(int(n))

    def ptr(self, owner: int, i: int) -> int:
        return self.region.ptr(owner, i)

    def spans(self) -> List[Tuple[int, int]]:
        got = [(i, self.region.peers.get((self.owner, i))) for i in self.which]
        return [(int(m.dev_ptr), int(m.dev_ptr) + int(self.region.sizes[self.owner][i])) for i, m in got if m is not None]

    def pieces(self) -> int:
        return self.region.pieces(self.owner, self.which)

    def going(self) -> Iterator[int]:
        return self.region.going(self.owner, self.which)

    def coming(self, o: Mapping[str, Any]) -> Iterator[int]:
        return self.region.coming(self.owner, {i: (int(o["pid"]), int(fd)) for i, fd in enumerate(o["fds"])})


class Layers:
    """A 3080's arena: an allocation a layer, each at its own address, exported to the other processes (``barlink_user_region``). It is given back and taken again like a V100's :class:`formhp_card_direct.Block`; the addresses stay
    reserved, so nothing has to be asked for twice."""

    def __init__(self, cuda: Any, device: Any, arenas: Sequence[Any], regions: Sequence[Any]):
        self.cuda, self.arenas, self.regions = cuda, list(arenas), list(regions)
        self.ordinal = int(getattr(device, "index", None) or 0)
        self.total, self.out, self.have = sum(int(a.handle[2]) for a in self.arenas), False, set(range(len(self.arenas)))

    def give_back(self) -> int:
        """Its exports are closed, then the memory goes, layer by layer. The driver has it when nobody else has an export open. -> its bytes, 0 = it has none. The card is empty first: unlike cuMemFree, cuMemUnmap does not
        wait for whoever still writes there (the zeros of a :meth:`take_again` that found no room for the next layer), and that would be a fault of the card."""
        n = 0
        if self.have:
            self.cuda._d("cuCtxSynchronize")
        for g in self.regions:
            g.withdraw(range(len(self.arenas)))
        self.out = True
        for i in sorted(self.have):
            at, handle, size = self.arenas[i].handle
            self.cuda._d("cuMemUnmap", C.c_ulonglong(int(at)), C.c_size_t(int(size)))
            self.have.discard(i)
            self.cuda._d("cuMemRelease", C.c_ulonglong(int(handle)))
            n += int(size)
        return n

    def take_again(self) -> None:
        """Memory for every layer at its address, zeros, exported anew. Raises, and has none, where the card has no room for all of it."""
        if not self.out:
            return
        try:
            for i, a in enumerate(self.arenas):
                at, _old, size = (int(x) for x in a.handle)
                a.handle = self.cuda.vmm_alloc_at(self.ordinal, size, at)
                self.have.add(i)
                self.cuda.memset_d8(at, 0, size)
            self.cuda._d("cuCtxSynchronize")
            for i, a in enumerate(self.arenas):
                at, handle, size = (int(x) for x in a.handle)
                fd, keep, _route = self.cuda.dmabuf_fd(at, handle, size, self.ordinal)
                for k, g in enumerate(self.regions):
                    g.renew(i, handle, (fd, *keep) if k == 0 else ())                       # (one export a layer for everybody; the first region closes it)
        except Exception:
            self.give_back()
            raise
        self.out = False

    def offer(self) -> Dict[str, Any]:
        return {"pid": os.getpid(), "fds": [self.regions[0].lent[i][0] for i in range(len(self.arenas))], "sizes": [int(a.handle[2]) for a in self.arenas], "why": ""}


def _seen(p: Any, seat: int) -> List[Tuple[str, Any]]:
    """What this process has, or had, of that card's memory: [(what, :class:`formhp_card_direct.Reach` or :class:`_Adopted`)]."""
    st, rank = p.station, p.here.ranks[int(seat)]
    if int(seat) not in p.v100:
        return [(ARENA, _Adopted(g, rank, p.layers.get(int(seat), 0))) for g in p.opened]
    got = [(ARENA, p.regions.get(int(seat))), (AREA, st.regions.get(rank) if st is not None else None)]
    return [(what, r) for what, r in got if isinstance(r, cd.Reach)]


def registers(p: Any, seat: int) -> int:
    """Bytes of that card's memory this process's driver knows, while this process sees it; the same while the card is out. 0 = it sees nothing of it, or through the driver both cards run on, which registers nothing."""
    n = 0
    for _what, r in _seen(p, seat):
        if isinstance(r, _Adopted):
            n += sum(int(r.region.sizes[r.owner][i]) for i in r.which if (r.owner, i) in r.region.peers or (r.owner, i) in r.region.gone)
        elif isinstance(r.way, cd._Slices):
            n += sum(r.sizes)
    return n


def _to_come_back(out: Mapping[Any, Tuple[int, int]]) -> int:
    """``out`` = {card: (bytes of its memory a driver has to take when it is back, bytes of the RAM its experts have borrowed that this driver has)}. What the driver has to have free so that all of them can come back, whoever is
    first: one behind the other, and each gives that RAM back before the next one comes. One that needs more than it gives back leaves the later ones less."""
    lacks = {s: max(0, m - r) for s, (m, r) in out.items()}
    return max((m + sum(lacks.values()) - lacks[s] for s, (m, _r) in out.items()), default=0)


def _out(p: Any, ram: Mapping[int, int]) -> Dict[int, Tuple[int, int]]:
    return {int(s): (registers(p, s), int(ram.get(int(s), 0))) for s in p.away if int(s) != int(p.seat)}


def owed(p: Any, seats: Sequence[int], ram: Mapping[int, int] = {}) -> int:
    """The cards of ``seats`` are to go as well. How much more than what goes with them this process's driver has to take when the cards that are out come back, in whatever order. ``ram`` = {seat: bytes it has of the RAM the
    experts of that card have borrowed}; of those that go now none is counted: :func:`may_borrow` says how much there may be."""
    out = _out(p, ram)
    go = {int(s): (registers(p, s), 0) for s in seats if int(s) != int(p.seat) and int(s) not in out}
    return _to_come_back({**out, **go}) - sum(m for m, _r in go.values())


def may_borrow(p: Any, seat: int, free: int, ram: Mapping[int, int]) -> int:
    """That card is to go, and this process's driver takes ``free`` bytes more now: how much of them may be RAM for its experts, so that every card that is out then comes back in whatever order. A row it is not told of is only
    slower. Never more than what the others lack of that; and beyond the card's own memory, which goes, no more than all the others together leave."""
    out = {s: x for s, x in _out(p, ram).items() if s != int(seat)}
    mine = registers(p, seat) if int(seat) != int(p.seat) else 0
    if int(seat) in p.away:                                  # (it has gone, and what the driver had of it is in ``free``: this process was out itself, and is told of the RAM now)
        free -= mine
    return min(free - sum(max(0, m - r) for m, r in out.values()), max(mine, free + mine - _to_come_back(out)))


def _stuck(p: Any, seat: int) -> List[Tuple[str, Any]]:
    """.. and what of it was opened at the start, did not stand and would not close (:class:`formhp_card_direct.Still`): it has to go too, and does not come back."""
    st = p.station
    got = [(ARENA, p.stuck.get(int(seat))), (AREA, st.stuck.get(p.here.ranks[int(seat)]) if st is not None else None)]
    return [(what, r) for what, r in got if r is not None]


def _own(p: Any) -> List[Tuple[str, Any, List[Tuple[torch.Tensor, int]]]]:
    """This card's own memory: [(what, :class:`formhp_card_direct.Block` or :class:`Layers`, [(a part, where in it the cards check their ways)])]."""
    st, out = p.station, []
    if p.block is not None:
        out.append((ARENA, p.block, p.parts))
    if st is not None and st.block is not None:
        out.append((AREA, st.block, [(st.own, st.geo.check)]))
    return out


def names(p: Any, seat: int) -> List[str]:
    """Whose business with that card's memory is not over here, in words; [] = nobody's. Never waits. (The commands on the lane board, and the groups of the exchange, are the exchange's to know.)"""
    from flliper.srt.layers.moe import formhp_swap_engine as se

    out, st = [], p.station
    if st is not None:
        k = st.pool.n - st.pool.free(int(seat))
        if k:
            out.append(f"{k} of {st.pool.n} places of its landing area are somebody's")
    n = len(se.naming([s for _what, r in _seen(p, seat) for s in r.spans()]))
    if n:
        out.append(f"{n} jobs of this card's copy engine name its memory")
    return out


def own_spans(p: Any) -> List[Tuple[int, int]]:
    """[(from, behind)] of this card's own memory that goes with it."""
    out = []
    for _what, b, _parts in _own(p):
        out += [(int(a.handle[0]), int(a.handle[0]) + int(a.handle[2])) for a in b.arenas] if isinstance(b, Layers) else [(int(b.base), int(b.base) + int(b.total))]
    return out


def still_used(p: Any) -> List[str]:
    """THE CARD about its own memory, once it computes no round any more and its lane rests (``formhp_card_out.PeerSeat``): who may still send a copy or a kernel there from a thread of his own, in words; [] = nobody. Never waits.
    What stands on its streams already is not in it, that is waited for behind this. ``p`` None = no ways to the others, such a card never gives its memory away."""
    from flliper.srt.layers.moe import formhp_lent_stage as LS
    from flliper.srt.layers.moe import formhp_swap_engine as se

    out, stage = [], LS.HERE["stage"]
    if stage is not None:
        with stage.lock:                                       # (whoever asks for the rows from now on hears that the card is parked: ``LentStage.take``)
            if stage.taken:
                out.append("a wide piece of the host's card still has the rows it lends")
    n = len(se.naming(own_spans(p))) if p is not None else 0
    if n:
        out.append(f"{n} jobs of its own copy engine name its memory")
    return out


def _empty_soon() -> List[str]:
    """May this thread wait until the card is empty? [] = yes."""
    from flliper.srt.formhp_blocking_sync import nothing_owed

    return [] if nothing_owed() else ["a kernel on this card waits for a word of this process"]


def unbind(p: Any, seat: int) -> List[str]:
    """A READER lets go of everything it has of that card. -> what is not done yet, in words; [] = nothing of it is mapped here. Asked again until then: what it has let go of stays that way. It waits for nobody's copy (a list comes back
    while one is under way), only for the rounds on this card, in front of the first piece."""
    return cd.ended(unbinding(p, seat))


def unbinding(p: Any, seat: int) -> Iterator[int]:
    """:func:`unbind` in steps: behind every piece how many are left of that part; what :func:`unbind` returns is the generator's value (``StopIteration.value``, or ``yield from``)."""
    seat, st = int(seat), p.station
    p.away.add(seat)
    if st is not None:
        st.call_back(seat)
    busy = names(p, seat) or _empty_soon()
    if busy:
        return busy
    seen = _seen(p, seat) + _stuck(p, seat)
    n = sum(r.pieces() for _what, r in seen)
    took, left, t0 = 0.0, [], time.perf_counter()
    if n and getattr(p.here.device, "type", "cpu") == "cuda":
        torch.cuda.synchronize(p.here.device)                  # (a copy ordered on a stream is in nobody's book)
    for what, r in seen:
        steps = r.going()
        while True:
            try:
                k = next(steps)
            except StopIteration as end:
                left += [f"its {what}, {w}" for w in end.value]
                break
            took += time.perf_counter() - t0
            yield k
            t0 = time.perf_counter()
            busy = _empty_soon()
            if busy:
                return busy
    if st is not None and seat in st.base:
        st.base[seat] = cd._Away(p.here.ranks[seat])
    if n:
        logger.log(logging.ERROR if left else logging.INFO, "%s %s has let go of the memory of seat %d: %d pieces in %.0f ms%s", MARK, _who(p.seat), seat, n - len(left), (took + time.perf_counter() - t0) * 1e3,
                   f"; still mapped, the card keeps its memory: {'; '.join(left)}" if left else "")
    return left


def give_back(p: Any, said: Mapping[int, Sequence[str]]) -> Dict[str, int]:
    """THE CARD: its arena and its landing area are the driver's. ``said`` = {seat: what that reader's :func:`unbind` returned last}, one entry for each of :func:`readers`. -> {"bytes": given back, "free", "total": of the card, as the
    driver has it now}. Raises :class:`StillSeen` and keeps everything as long as one of them sees any of it."""
    said = {int(s): w for s, w in said.items()}                # (a message may have made words of the seats)
    bad = {s: "; ".join(said[s]) if s in said else "it has not said that it has let go" for s in readers(p, p.seat) if s not in said or said[s]}
    if bad:
        raise StillSeen(f"{MARK} seat {p.seat} keeps its memory: " + "; ".join(f"{_who(s)}: {w}" for s, w in sorted(bad.items())))
    own, t0 = _own(p), time.perf_counter()
    if not own:
        raise RuntimeError(f"{MARK} seat {p.seat} has no memory in one piece to give back")
    busy = _empty_soon()
    if busy:
        raise RuntimeError(f"{MARK} seat {p.seat} keeps its memory: {busy[0]}")
    p.away.add(p.seat)
    before = _driver(p)[0]
    n = sum(b.give_back() for _what, b, _parts in own)
    free, total = _driver(p)
    kept = n - (free - before) if total else 0                 # (somebody nobody knows of has it open, or has taken it already)
    logger.log(logging.WARNING if kept > n // 64 else logging.INFO, "%s seat %d is out: %d MiB are its driver's again in %.0f ms, %d of %d MiB of the card are free%s", MARK, p.seat, n >> 20, (time.perf_counter() - t0) * 1e3,
               free >> 20, total >> 20, f"; {kept >> 20} MiB did not become free" if kept > n // 64 else "")
    return {"bytes": n, "free": free, "total": total}


def _driver(p: Any) -> Tuple[int, int]:
    """(free, all) bytes of this card, behind torch's own store."""
    if getattr(p.here.device, "type", "cpu") != "cuda":
        return 0, 0
    torch.cuda.empty_cache()
    return tuple(int(x) for x in torch.cuda.mem_get_info(p.here.device))


def _pattern(turn: int, part: int) -> torch.Tensor:
    from flliper.srt.distributed.device_communicators.barlink_user_region import user_region_check_pattern

    return user_region_check_pattern(int(turn), int(part), CHECK)


def _slot(rank: int) -> int:
    from flliper.srt.distributed.device_communicators.barlink_user_region import USER_REGION_CHECK_SLOT

    return int(rank) * USER_REGION_CHECK_SLOT


def take_again(p: Any) -> Dict[str, Any]:
    """THE CARD: its memory again, at the addresses it had; what it never gave back stays as it is. -> the offer for :func:`rebind`: numbers, words, lists and dicts with words for keys. Raises, and has as much as before, where the driver
    has no room for it, or not at that address, or does not pin it."""
    from flliper.srt.layers.moe.formhp_swap_direct import _cur_sync

    own, new, out, t0 = _own(p), [], {}, time.perf_counter()
    if not own:
        raise RuntimeError(f"{MARK} seat {p.seat} has no memory in one piece to take")
    p.turn = p.turn % 200 + 1                                  # (what a change before this one has laid there proves nothing)
    try:
        for what, b, parts in own:
            if b.out:
                b.take_again()
                new.append(b)
            for i, (t, c) in enumerate(parts):
                t[c + _slot(p.here.rank):][:CHECK].copy_(_pattern(p.turn, i))
            o = b.offer()
            out[what] = dict(o, ipc=o["ipc"].hex() if o.get("ipc") else "", check=[int(c) for _t, c in parts], turn=p.turn)
        _cur_sync(p.here.device)
    except Exception:
        for b in new:
            b.give_back()
        raise
    st = p.station
    if st is not None and st.own is not None and int(p.seat) in st.base:
        st.base[int(p.seat)] = int(st.own.data_ptr())          # (where it sees its own area: taken off when it was asked to let go like every reader, and no way of its own brings it back)
    logger.info("%s seat %d %s in %.0f ms", MARK, p.seat, f"has {sum(b.total for b in new) >> 20} MiB again, at the addresses it had," if new else "never gave its memory back and offers it again", (time.perf_counter() - t0) * 1e3)
    return out


def rebind(p: Any, seat: int, offer: Mapping[str, Any]) -> str:
    """A READER sees that card's memory again: at the addresses it had, and a pattern goes both ways in every layer. -> "" = proven, else why not, and this card has let go again. The ways stay shut until :func:`joined`."""
    return cd.ended(rebinding(p, seat, offer))


def rebinding(p: Any, seat: int, offer: Mapping[str, Any]) -> Iterator[int]:
    """:func:`rebind` in steps, as :func:`unbinding`."""
    seat, st, took, t0 = int(seat), p.station, 0.0, time.perf_counter()
    seen = _seen(p, seat)
    try:
        for what, r in seen:
            if what not in offer:
                raise RuntimeError(f"its {what} is not in the offer")
            o = dict(offer[what], ipc=bytes.fromhex(offer[what]["ipc"]))
            for k in r.coming(o):
                took += time.perf_counter() - t0
                yield k
                t0 = time.perf_counter()
            if r.spans():
                _prove(p, r, o)
            if what == AREA:
                st.base[seat] = r.ptr(r.owner, 0)
    except Exception as exc:  # noqa: BLE001 -- told to the caller, who decides for the card
        note_poison("formhp_card_leave, the way back to a card", exc)
        left = [w for _what, r in seen for w in cd.ended(r.going())]
        if st is not None and seat in st.base:
            st.base[seat] = cd._Away(p.here.ranks[seat])
        why = f"{type(exc).__name__}: {exc}"[:400] + (f"; and still mapped: {'; '.join(left)}" if left else "")
        logger.error("%s %s does not see seat %d again: %s", MARK, _who(p.seat), seat, why)
        return why
    if seen:
        logger.info("%s %s sees the memory of seat %d again: %.1f GiB in %.0f ms, a pattern read and written in every layer", MARK, _who(p.seat), seat, sum(b - a for _what, r in seen for a, b in r.spans()) / 2**30,
                    (took + time.perf_counter() - t0) * 1e3)
    return ""


def _prove(p: Any, r: Any, o: Mapping[str, Any]) -> None:
    """What the owner has laid into every part is read over the way just opened, and what this card lays there comes back; then it takes its own out again. A read passes no write: behind the last one everything is there. On
    the caller's stream, like the buffers it needs."""
    from flliper.srt.distributed.device_communicators.barlink_user_region import pending_cuda_error
    from flliper.srt.layers.moe.formhp_swap_direct import _cur_sync

    h, n = p.here, len(o["check"])
    card = getattr(h.device, "type", "cpu") == "cuda"
    mine, none = _pattern(h.rank, r.owner).to(h.device), torch.zeros(CHECK, dtype=torch.uint8, device=h.device)
    got = torch.zeros((3, n, CHECK), dtype=torch.uint8, device=h.device)
    stream = int(torch.cuda.current_stream(h.device).cuda_stream) if card else 0
    copy = lambda to, of: h.cuda.memcpy_async(int(to), int(of), CHECK, stream)   # noqa: E731
    for i, c in enumerate(o["check"]):
        at = r.ptr(r.owner, i) + int(c)
        copy(got[0, i].data_ptr(), at + _slot(r.owner))
        copy(at + _slot(h.rank), mine.data_ptr())
        copy(got[1, i].data_ptr(), at + _slot(h.rank))
        copy(at + _slot(h.rank), none.data_ptr())
        copy(got[2, i].data_ptr(), at + _slot(h.rank))
    _cur_sync(h.device)
    bad = pending_cuda_error(h.cuda, h.device) if card else ""     # (consumed: it must not surface in somebody's next allocation)
    if bad:
        raise RuntimeError(f"CUDA error pending behind the copies: {bad}")
    got, mine = got.cpu(), mine.cpu()
    for i in range(n):
        if not torch.equal(got[0, i], _pattern(o["turn"], i)):
            raise RuntimeError(f"part {i} of {n} reads other bytes than its owner has laid there")
        if not torch.equal(got[1, i], mine) or bool(got[2, i].any()):
            raise RuntimeError(f"part {i} of {n}: what this card writes there does not come back")


def settled(p: Any) -> None:
    """THE CARD, when every reader has proven its way: the patterns go, before the first expert comes."""
    from flliper.srt.layers.moe.formhp_swap_direct import _cur_sync

    for _what, _b, parts in _own(p):
        for t, c in parts:
            t[c + _slot(p.here.rank):][:CHECK].zero_()
    _cur_sync(p.here.device)


def joined(p: Any, seat: int) -> None:
    """EVERY rank, behind :func:`settled` of the card: experts go to it and come from it again, over the ways and at the rates of the start."""
    p.away.discard(int(seat))
