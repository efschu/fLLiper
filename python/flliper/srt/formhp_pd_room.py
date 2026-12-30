# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PD, the room of a stage on a partner card: where the weights, the streams, the ring and the working memory of its blocks lie while a long prompt runs through the cards.

A partner card is full of experts. What a stage needs, 2 to 4 GiB, it takes from them, for the length of a prompt:

* WHOSE PLACES. Whole layers, from the last one down (39, 38, ...). A prompt's pieces do not run through the upper blocks, so nobody asks for their experts until its end is computed; and the end asks for the last
  layers last. The card's lent rows (``formhp_partner_lend``: empty while a prompt is read) come first, for whatever fits into them.
* NOTHING IS MAPPED, NOTHING IS FREED. The arenas of a card's layers lie one behind the other in one range of addresses (``formhp_swap_direct``, the born region): neighbouring layers are one piece of memory, as large
  as one likes. The other cards have it mapped already, so they write a piece's streams straight into it (:meth:`Room.spans`). Taking the room is a list of who lives there, and a sum over his bytes.
* WHERE THE EXPERTS WAIT (:class:`Shelf`). First on a card: every layer of an arena has an empty row for the exchange, which rests meanwhile, so some 35 of them wait on the card they live on; then what the host's card
  has free beside its own part of the prompt (:class:`Guests`: it fetches them out of this card's arena and writes them back there, card to card); then RAM that is there and idle, the ring of the exchange; then RAM nobody
  uses, for the length of the prompt (:class:`InRam`; registered with no driver), if the pieces ask for them meanwhile. Where nobody does, that would cost the opening more than it saves: they are read back while the
  other cards still compute. Who finds no place is written over: his bytes are the checkpoint's own, and he is read back from there. Nothing is ever written to a
  disk.
* RAM KEPT FOR THEM (:class:`Stock`). A stage whose experts stay with it for the length of a prompt takes most of what a card has above the pipeline, 6 to 10 GiB: from the disk that comes back in 3 seconds, out of
  page-locked RAM in half a one. So a card's process keeps as much, from its start on, as its driver takes and the host has to spare, and gives it back when the host's RAM runs short. Only whoever stands where the
  stage begins leaves before the room is handed out; the others leave behind it, in the order in which somebody comes into their rows (:meth:`Room.clear`).
* EVERYBODY COMES HOME behind the stage's last piece, the lowest layer first. The sums over every row, taken before and compared behind it, say so (:class:`RoomLost` if not: such a card must not compute another round).
* THE TABLES DO NOT CHANGE. They go on naming the rows, so between :func:`rooms` and :func:`give_back` no round may run on this card and nobody may move or read these experts: the service keeps the rounds off, the
  host its exchange (:func:`host_open`), and here the card's lane takes no load into these layers, a V100's rows are marked as lent, as in a PF2b episode.
* IN THE BOOKS. The room is lent out of the card's post "experts" and used by the stage: both are booked, and they cancel. What torch takes beside it (segments of 2 MiB, at most :data:`SMALL_CAP`) is asked for as any
  other memory. Without a room that is large enough nothing is taken: :class:`RoomRefused`, with the width that would fit where the sizes are given as a function of it.

``FLLIPER_FORMHP_PD_ROOM_READERS`` = threads that read experts back; ``FLLIPER_FORMHP_PD_GUESTS`` = 0: the host's card and the ring in RAM take no experts (read at every prompt);
``FLLIPER_FORMHP_PD_STOCK_GIB`` = the most a card keeps in RAM for them (not set: what they take, 0: nothing); ``FLLIPER_FORMHP_PD_SHELF`` = 0: no RAM is filled for a prompt; ``FLLIPER_FORMHP_PD_SHELF_LEAVES_GIB`` (0) = GiB of it that stay nobody's.

Third-party projects: the C allocator is ``formhp_peer_rows.ALLOC_SRC`` through ``formhp_room_alias`` (own), over PyTorch's pluggable allocator (BSD). Basalt (MIT): the idea that a prompt lives in the expert cache; no code."""

from __future__ import annotations

import contextlib
import ctypes
import gc
import logging
import os
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Container, Dict, Iterable, Iterator, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple, Union

import torch

from flliper.srt.formhp_pd_form import Files
from flliper.srt.formhp_pd_form import row as row_fields

logger = logging.getLogger(__name__)
MARK = "FORMHP-PD ROOM"
#: two blocks of 256 values, the larger ones. Behind an expert it finds the next one, or zeros: any two bytes are a block's factor to it, one pair in thirty is no number, and that stays one times nothing
READS_ON = 2 * 66
#: the two names in the card's books: what the experts give (``formhp_vram_ledger.ROOM_SCOPE_PREFIX``: a room, taken off their post), what the stage uses of it; and what torch takes beside it
LENT, USED, BESIDE = "chunk room lent (FORMHP-PD)", "a stage of the pipeline (FORMHP-PD)", "small segments of a stage (FORMHP-PD)"
#: a region of this name (or one that begins with it) holds what torch allocates inside :meth:`Room.work`
WORK = "work"
#: a region begins at a multiple of it
ALIGN = 4096
#: torch's segments for tensors up to 1 MiB, and how many bytes of them come from the driver: what a module keeps for good at its first use is small, and must not lie where experts live
SMALL, SMALL_CAP = 2 << 20, 32 << 20
#: torch asks for more than 1 MiB in multiples of PIECE; what a room's working memory keeps for tensors of another stream than the stage's (at most an eighth of it)
PIECE, APART = 2 << 20, 64 << 20
ENV_READERS, READERS = "FLLIPER_FORMHP_PD_ROOM_READERS", 8
ENV_GUESTS, ENV_SHELF, ENV_LEAVES = "FLLIPER_FORMHP_PD_GUESTS", "FLLIPER_FORMHP_PD_SHELF", "FLLIPER_FORMHP_PD_SHELF_LEAVES_GIB"
ENV_STOCK = "FLLIPER_FORMHP_PD_STOCK_GIB"
#: of :class:`Stock`: a piece of it (a call of the driver lasts some 40 ms then); GiB of the host's RAM that are left when it is made, and below which it is given back; GiB the card's driver is left for whatever registers later
STOCK_PIECE, STOCK_LEAVES, STOCK_ENDS, STOCK_AIR = 256 << 20, 8.0, 3.0, 4.5
#: s between two looks at the host's RAM
STOCK_LOOK_S = 2.0
#: s the driver may take to forget a piece, before a kernel that waits on the card for a request is let go
STOCK_FORGET_S = 0.3
#: s a stage waits for the rows its next experts come into to be empty
CLEAR_S = 10.0
#: s the taking waits for loads that are under way into a layer, before the layer is left out
BUSY_S = 0.3
PAGE = 4096

Sizes = Union[Mapping[str, int], Callable[[int], Mapping[str, int]]]


class RoomRefused(RuntimeError):
    """There is no such room now; nothing is taken. ``width`` = tokens of a piece it would do for, 0 = not known, or none; ``out`` = the layers that could not make room at the moment."""

    def __init__(self, why: str, width: int = 0, out: Iterable[int] = ()):
        super().__init__(why)
        self.width, self.out = int(width), frozenset(out)


class RoomLost(RuntimeError):
    """Experts did not come home. Their rows hold something else, and the tables name them: this card must not compute another round."""


# ---- where things lie: arithmetic, for the card and for whoever plans ------------------------------------------------------------------------------------
class Run(NamedTuple):
    ptr: int
    nbytes: int

    @property
    def end(self) -> int:
        return self.ptr + self.nbytes


class Layer(NamedTuple):
    """The arena of one layer. ``fields[f]`` = (offset, bytes a row, rows)."""
    layer: int
    ptr: int
    nbytes: int
    fields: Mapping[str, Tuple[int, int, int]]

    @property
    def rows(self) -> int:
        return max(n for _o, _p, n in self.fields.values())


class Laid(NamedTuple):
    places: Dict[str, Run]
    layers: Tuple[int, ...]                                  # those that give way, in the order they were asked
    lent: Tuple[int, ...]                                    # those whose lent rows are used


def joined(runs: Sequence[Run]) -> List[Run]:
    out: List[Run] = []
    for r in sorted(runs):
        if out and out[-1].end == r.ptr:
            out[-1] = Run(out[-1].ptr, out[-1].nbytes + r.nbytes)
        elif r.nbytes > 0:
            out.append(r)
    return out


def _fill(ranges: Sequence[Run], sizes: Mapping[str, int], lent: Sequence[Run] = (), stays: Sequence[str] = ()) -> Optional[Dict[str, Run]]:
    """Every region in one piece, the largest first, each where it leaves least; None = they do not fit. Those that ``stays`` come before the others, into the ``lent`` rows if they can: no expert waits for them there."""
    free, out = [Run(-(-r.ptr // ALIGN) * ALIGN, r.end - -(-r.ptr // ALIGN) * ALIGN) for r in (*lent, *ranges)], {}
    for name, n in sorted(sizes.items(), key=lambda kv: (kv[0] not in stays, -kv[1], kv[0])):
        n = -(-int(n) // ALIGN) * ALIGN
        if n <= 0:
            out[name] = Run(0, 0)
            continue
        i = min((i for i, r in enumerate(free) if r.nbytes >= n), key=lambda i: (name in stays and i >= len(lent), free[i].nbytes, free[i].ptr), default=None)
        if i is None:
            return None
        out[name], free[i] = Run(free[i].ptr, n), Run(free[i].ptr + n, free[i].nbytes - n)
    return out


def lay(layers: Mapping[int, Layer], may: Sequence[int], lent: Mapping[int, Sequence[Run]], sizes: Mapping[str, int], stays: Sequence[str] = ()) -> Optional[Laid]:
    """The fewest layers of ``may``, in this order, that hold the regions together with the ``lent`` rows of the others. None = all of them do not."""
    for k in range(len(may) + 1):
        gone = [layers[l] for l in may[:k]]
        ranges = joined([Run(a.ptr, a.nbytes) for a in gone])
        beside = {l: [r for r in runs] for l, runs in lent.items() if l not in may[:k]}
        places = _fill(ranges, sizes, [r for runs in beside.values() for r in runs], stays)
        if places is not None:
            used = tuple(l for l, runs in sorted(beside.items()) if any(r.ptr <= p.ptr < r.end for r in runs for p in places.values() if p.nbytes))
            return Laid(places, tuple(may[:k]), used)
    return None


def widest(layers: Mapping[int, Layer], may: Sequence[int], lent: Mapping[int, Sequence[Run]], sizes: Callable[[int], Mapping[str, int]], most: int, step: int = 512) -> int:
    """The widest piece up to ``most`` tokens (a multiple of ``step``) whose regions fit; 0 = none."""
    lo, hi = 0, int(most) // step
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if lay(layers, may, lent, sizes(mid * step)) is not None else (lo, mid - 1)
    return lo * step


def giving(plan: Any, layers: Sequence[int], rank: Optional[int] = None, of: Callable[[int], Sequence[int]] = lambda block: (block,), home: int = 0) -> List[int]:
    """The layers whose experts nobody asks for while the plan's pieces run, the last one first. ``of(block)`` = the arena's layers behind a block of the plan (a model may have blocks without experts).
    With ``rank``: behind them those that other cards compute, whose experts are asked for wherever they wait meanwhile (:meth:`Room.moved`): the home card's first, because most of them wait there."""
    who = {int(l): s.rank for s in plan.cut for b in range(s.first, s.end) for l in of(b)}
    idle = sorted((l for l in layers if l not in who), reverse=True)
    return idle if rank is None else idle + sorted((l for l in layers if who.get(l, rank) != rank), key=lambda l: (who[l] != home, -l))


def born(rows: Mapping[int, Mapping[str, Tuple[int, int]]], world: int, granule: int = 2 << 20) -> Dict[int, Layer]:
    """The arena of another card as whoever plans for it knows it (``CardPaths.layouts[seat]``: {layer: {field: (bytes a row, rows)}}), its layers one behind the other. The addresses are none."""
    from flliper.srt.layers.moe.formhp_swap_direct import CHECK_SLOT

    out, at = {}, granule
    for l in sorted(l for l in rows if int(l) >= 0):         # (below zero: the places of a V100's landing area)
        off, fields = 0, {}
        for f, (per, n) in rows[l].items():
            fields[f] = (off, int(per), int(n))
            off = -(-(off + int(per) * int(n)) // PAGE) * PAGE
        size = -(-(off + int(world) * CHECK_SLOT) // granule) * granule
        out[int(l)] = Layer(int(l), at, size, fields)
        at += size
    return out


class Outlook(NamedTuple):
    """What a card would give, for whoever plans. ``width`` = the widest piece up to the one asked for that has room, 0 = none; for that one ``experts`` make room, and ``gib`` of them have to be read back."""
    width: int
    experts: int
    gib: float


def outlook(rows: Mapping[int, Mapping[str, Tuple[int, int]]], lent: Mapping[int, range], may: Union[int, Sequence[int]], sizes: Callable[[int], Mapping[str, int]], width: int, world: int = 5, stays: Sequence[str] = ()) -> Outlook:
    """HOST. ``rows`` = the card's arena (:func:`born`: ``CardPaths.layouts[seat]``), ``lent[layer]`` = its lent rows (``PartnerLend.rows``), ``may`` = the layers that may make room in this order (:func:`giving`), or the first one no piece runs through. Every layer has one empty
    row; the card itself looks when it is asked, so it may still say no."""
    layers = born(rows, world)
    runs = {int(l): [Run(layers[l].ptr + off + r.start * per, len(r) * per) for off, per, _n in (layers[l].fields[f] for f in ("w13", "w2"))] for l, r in lent.items()}
    may = sorted((l for l in layers if l >= may), reverse=True) if isinstance(may, int) else list(may)
    n = int(width) if lay(layers, may, runs, sizes(int(width)), stays) is not None else widest(layers, may, runs, sizes, int(width))
    if n <= 0:
        return Outlook(0, 0, 0.0)
    gone = lay(layers, may, runs, sizes(n), stays).layers
    who = sum(layers[l].rows - 1 - len(lent.get(l, ())) for l in gone)
    return Outlook(n, who, max(0, who - (len(layers) - len(gone))) * row_bytes(next(iter(layers.values()))) / 2**30)


class Gives(NamedTuple):
    """What a partner card says of itself for the host's plan (:meth:`said`; numbers alone, so that they go through a file). ``above`` = of every layer no piece runs through, the last one first: its bytes, and those of the experts who
    live there; ``stock`` = bytes of RAM kept for them (:class:`Stock`); ``stage`` = {"first:end": bytes a stage of these blocks takes beside those who stay, for no tokens, more a token of a piece, more a token of the prompt, more
    a token in front of the prompt's first piece}."""
    above: Sequence[Tuple[int, int]]
    stock: int
    stage: Mapping[str, Tuple[float, float, float, float]]

    def said(self) -> str:
        import json

        return json.dumps(self._asdict())

    @classmethod
    def read(cls, text: str) -> "Gives":
        import json

        return cls(**json.loads(text))

    def needs(self, segs: Sequence[Any], width: int, tokens: int, before: int) -> Optional[int]:
        """Bytes of a stage; None = the card has not said. (Several runs of blocks: the room of the largest, and the weights of all are its own to add: a plan gives a card one.)"""
        some = [self.stage.get(f"{s.first}:{s.end}") for s in segs]
        if None in some:
            return None
        return int(max(a + b * width + c * tokens + d * before for a, b, c, d in some) + sum(a for a, *_x in some) - max(a for a, *_x in some))

    def places(self, needs: int, expert: int) -> int:
        """Experts of ``expert`` bytes that can stay beside a stage of so many bytes, negative = it does not fit (the arithmetic of :func:`places`)."""
        at = out = 0
        first: Optional[int] = None
        for n, live in self.above:
            if first is not None and out + live > self.stock + first:
                break
            at, out = at + n, out + live
            if first is None and at >= needs:
                first = out
        return -1 if first is None else (at - needs) // expert

    def leaves(self, nbytes: int) -> int:
        """Bytes of those who make room for ``nbytes``."""
        at = out = 0
        for n, live in self.above:
            if at >= nbytes:
                break
            at, out = at + n, out + live
        return out


# ---- memory by its address -------------------------------------------------------------------------------------------------------------------------------
def view(ptr: int, nbytes: int, device: Any) -> torch.Tensor:
    """uint8 over memory that somebody else owns."""
    if torch.device(device).type != "cuda":
        return torch.frombuffer((ctypes.c_uint8 * int(nbytes)).from_address(int(ptr)), dtype=torch.uint8)
    from flliper.srt.distributed.device_communicators.barlink_user_region import _CudaArrayView

    return torch.as_tensor(_CudaArrayView(int(ptr), int(nbytes)), device=device)


def sums(a: Layer, device: Any) -> List[int]:
    """One number a row over all of its bytes, for every row of the layer. Nothing is copied: some 5 ms for 3 GiB on a 3080. (Which of two blocks of 8 KiB comes first counts, the order inside a block does not.)"""
    total = None
    for k, (off, per, n) in enumerate(a.fields.values()):
        t = view(a.ptr + off, per * n, device)
        if per % 8 or (a.ptr + off) % 8:
            t = t.view(n, per).to(torch.int64)
        else:
            t = t.view(torch.int64).view(n, per // 8)
        whole = int(t.shape[1]) // 1024 * 1024
        parts = torch.cat([t[:, :whole].view(n, whole // 1024, 1024).sum(2), t[:, whole:].sum(1, keepdim=True)], 1)          # (views: a copy of a layer has no room on a full card)
        odd = torch.arange(int(parts.shape[1]), dtype=torch.int64, device=t.device) * 2 * (2654435761 + 2 * k) + 1
        one = (parts * odd).sum(1)
        total = one if total is None else total * 31 + one
    return total.tolist()


# ---- where experts wait ----------------------------------------------------------------------------------------------------------------------------------
def row_at(a: Layer, row: int) -> Dict[str, int]:
    """{field: its address} of a row."""
    return {f: a.ptr + off + int(row) * per for f, (off, per, _n) in a.fields.items()}


def flat(ptr: int, a: Layer) -> Dict[str, int]:
    """... of a row whose fields lie back to back from ``ptr`` on (:func:`row_bytes` long, in the order ``formhp_pd_form.row``): a place in RAM, in another card's memory."""
    out, at = {}, int(ptr)
    for f in row_fields():
        out[f], at = at, at + a.fields[f][1]
    return out


def row_bytes(a: Layer) -> int:
    return sum(per for _off, per, _n in a.fields.values())


class Spots(NamedTuple):
    """Free places of one kind, a row each: {field: address}, or one address where whoever waits there lies in one piece (:func:`flat`, by his own layer's sizes), as the card that empties its rows reaches them. ``kind`` for the log ("this card", "RAM"). Whoever hands them in keeps them free until the room is back, or as
    long as ``stand()`` says so."""
    kind: str
    at: List[Union[Dict[str, int], int]]
    stand: Callable[[], bool] = lambda: True
    #: how others find a place: (:data:`IN_ROW`, layer, row of this card) or (:data:`IN_RING`, bytes from the ring's beginning, 0); () = nobody else reads there
    names: Sequence[Tuple[int, int, int]] = ()


#: where an expert stands whose own row is out: another row of the same card, a place on the host's card, a place in the exchange's ring in RAM, only in the checkpoint, on this card's shelf in RAM (:func:`from_shelf`)
IN_ROW, WITH_HOST, IN_RING, IN_FILE, IN_SHELF = 1, 2, 3, 4, 5


#: who waits: his layer, row and number
Who = Tuple[Layer, int, int]


class Moved(NamedTuple):
    """An expert's place while a room stands (``what`` = :data:`IN_ROW` ..). ``a``, ``b`` = layer and row; the place with the host, -; bytes from the ring's beginning, -; bytes from the
    shelf's beginning, the card whose shelf it is."""
    layer: int
    expert: int
    what: int
    a: int = 0
    b: int = 0


class Shelf:
    """Where experts wait. ``put(who)`` -> how many of them, the first ones, have a place now, their bytes in it; ``back([(place, who)])`` writes them into their rows -> those that did not come (they are read back then).
    Behind both nobody copies any more."""
    kind = ""

    def name(self, i: int) -> Tuple[int, int, int]:
        """How others find place ``i``: (:data:`IN_ROW` .., a, b)."""
        raise NotImplementedError

    def put(self, who: Sequence[Who]) -> int:
        raise NotImplementedError

    def back(self, some: Sequence[Tuple[int, Who]]) -> List[Who]:
        raise NotImplementedError

    def close(self) -> None:
        """The room is given back: nobody waits here any more."""

    def rest(self) -> None:
        """Whoever has not left his row yet stays there."""


class Near(Shelf):
    """:class:`Spots`: this card copies by itself. ``move([(to, from, bytes)])``."""

    def __init__(self, spots: Spots, move: Callable[[Sequence[Tuple[int, int, int]]], None]):
        self.kind, self.at, self.stand, self.names, self.move = spots.kind, spots.at, spots.stand, spots.names, move

    def _at(self, i: int, a: Layer) -> Dict[str, int]:
        return flat(self.at[i], a) if isinstance(self.at[i], int) else self.at[i]

    def name(self, i: int) -> Tuple[int, int, int]:
        return self.names[i]

    def put(self, who: Sequence[Who]) -> int:
        some = [(self._at(i, w[0]), w) for i, w in enumerate(who[: len(self.at)])]
        self.move([(at[f], p, a.fields[f][1]) for at, (a, row, _e) in some for f, p in row_at(a, row).items()])
        return len(some)

    def back(self, some: Sequence[Tuple[int, Who]]) -> List[Who]:
        if not self.stand():
            return [w for _i, w in some]
        self.move([(p, self._at(i, a)[f], a.fields[f][1]) for i, (a, row, _e) in some for f, p in row_at(a, row).items()])
        return []


# ---- the way home ----------------------------------------------------------------------------------------------------------------------------------------
class Part(NamedTuple):
    """A stretch of a file, and where its pieces go: (offset in the stretch, bytes, field, offset in the field)."""
    path: str
    at: int
    nbytes: int
    goes: Tuple[Tuple[int, int, str, int], ...]


class Checkpoint:
    """Where the bytes of an expert's row stand in his files (``formhp_pd_form.Files``: a row IS the bytes of the checkpoint's tensors; ``formhp_formstore.checkpoint_extents`` says the same of a whole record)."""

    #: tensors so close behind one another are read in one go
    NEAR = 64 << 10

    def __init__(self, ckpt: str, layers: Sequence[int] = ()):
        self.ckpt, self.files = str(ckpt), Files(str(ckpt))
        self.want(layers)

    def want(self, layers: Sequence[int]) -> None:
        """The headers of the files are read once, for all layers (``formhp_pd_form.Files.want``)."""
        self.files.want(layers)

    def parts(self, layer: int, expert: int, fields: Mapping[str, Tuple[int, int, int]]) -> List[Part]:
        some = self.files.runs(layer, expert)
        if some is None:
            raise RoomRefused(f"layer {layer} expert {expert} is not in {self.ckpt}")
        for field in row_fields():
            n = sum(r[2] for r in some if r[3] == field)
            if n != fields[field][1]:
                raise RoomRefused(f"layer {layer} expert {expert}: {n} B of {field} in the checkpoint, {fields[field][1]} B a row on the card")
        out: List[Part] = []
        for path, off, n, field, at in sorted(some):
            last = out[-1] if out else None
            if last is not None and last.path == path and 0 <= off - (last.at + last.nbytes) <= self.NEAR:
                out[-1] = Part(path, last.at, off + n - last.at, (*last.goes, (off - last.at, n, field, at)))
            else:
                out.append(Part(path, off, n, ((0, n, field, at),)))
        return out


class Home:
    """Reads experts into their rows: some threads, each with a buffer of page-locked memory one expert long, from the disk past the page cache (O_DIRECT; a file system without it: through the cache, its pages handed
    back at once)."""

    def __init__(self, source: Any, device: Any, threads: int = 0):
        self.source, self.device = source, torch.device(device)
        self.threads = int(threads) or readers()
        self.blocks: List[Any] = []
        self.stream = torch.cuda.Stream(self.device) if self.device.type == "cuda" else None
        self.copy = self._copy_of()
        self.fds: Dict[str, Tuple[int, bool]] = {}
        self.lock = threading.Lock()

    def _copy_of(self) -> Callable[[int, int, int], None]:
        if self.stream is None:
            return lambda to, at, n: ctypes.memmove(to, at, n) and None
        from flliper.srt.distributed.device_communicators import barlink_bar1 as bb

        cuda, handle = bb._Cuda(), int(self.stream.cuda_stream)
        return lambda to, at, n, on=None: cuda.memcpy_async(to, at, n, handle if on is None else int(on.cuda_stream))

    @staticmethod
    def need(parts: Sequence[Part]) -> int:
        return sum(-(-p.nbytes // PAGE) * PAGE + 2 * PAGE for p in parts)

    def ready(self, nbytes: int) -> None:
        """The buffers, once: they stay (page-locked memory is slow to get)."""
        if self.blocks and self.blocks[0].nbytes >= nbytes:
            return
        from flliper.srt.layers.moe.formhp_formstore import PinnedBlock

        self.blocks = [PinnedBlock(-(-nbytes // (2 << 20)) * (2 << 20)) for _ in range(self.threads)]

    def _open(self, path: str) -> Tuple[int, bool]:
        with self.lock:
            got = self.fds.get(path)
            if got is None:
                try:
                    got = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECT", 0)), True
                except OSError:
                    got = os.open(path, os.O_RDONLY), False
                self.fds[path] = got
            return got

    def _read(self, block: Any, p: Part, at: int) -> int:
        """The stretch into the buffer from ``at`` on (a page's beginning) -> where its first byte stands there."""
        (fd, direct), first = self._open(p.path), p.at // PAGE * PAGE
        off, want = p.at - first, p.at - first + p.nbytes
        whole, got = -(-want // PAGE) * PAGE, 0
        while got < want:
            n = os.preadv(fd, [block.view(at + got, whole - got)], first + got)
            if n <= 0 or (n % PAGE and got + n < want):
                raise OSError(f"{p.path}: {got + max(0, n)} of {want} B at {first}")
            got += n
        if not direct:
            os.posix_fadvise(fd, first, whole, os.POSIX_FADV_DONTNEED)
        return at + off

    def _one(self, block: Any, a: Layer, row: int, expert: int) -> int:
        at, done = 0, 0
        for p in self.source.parts(a.layer, expert, a.fields):
            begin = self._read(block, p, at)
            for o, n, field, inside in p.goes:
                off, per, _rows = a.fields[field]
                self.copy(a.ptr + off + row * per + inside, block.ptr + begin + o, n)
                done += n
            at += -(-(p.nbytes + PAGE) // PAGE) * PAGE
        self.through()                                       # (the buffer is the next one's once the card has read it)
        return done

    def through(self) -> None:
        """What this thread has copied is there."""
        if self.stream is not None:
            ev = torch.cuda.Event()
            ev.record(self.stream)
            ev.synchronize()

    def move(self, runs: Sequence[Tuple[int, int, int]]) -> None:
        """[(to, from, bytes)] between places this card reaches by address; they are there when it comes back."""
        for to, at, n in runs:
            self.copy(to, at, n)
        if self.stream is not None and runs:
            self.stream.synchronize()

    def bring(self, jobs: Sequence[Tuple[Layer, int, int]]) -> Tuple[int, List[Tuple[Tuple[Layer, int, int], str]]]:
        """[(layer, row, expert)] in this order. -> (bytes that came, who did not, and why)."""
        if not jobs:
            return 0, []
        a, _row, e = jobs[0]
        self.ready(self.need(self.source.parts(a.layer, e, a.fields)) + 8 * PAGE)
        came, failed = self.each(jobs, lambda block, job: self._one(block, *job))
        return sum(came), failed

    def each(self, jobs: Sequence[Any], do: Callable[[Any, Any], Any]) -> Tuple[List[Any], List[Tuple[Any, str]]]:
        """``do(buffer, job)`` for every job, begun in this order, by all threads. -> (what it said, which jobs failed, and why)."""
        turn, came, failed = iter(list(jobs)), [], []

        def work(block: Any) -> None:
            if self.stream is not None:
                torch.cuda.set_device(self.device)
            while True:
                with self.lock:
                    job = next(turn, None)
                if job is None:
                    return
                try:
                    came.append(do(block, job))
                except Exception as exc:  # noqa: BLE001 -- told; the others go on
                    failed.append((job, f"{type(exc).__name__}: {str(exc)[:200]}"))

        with ThreadPoolExecutor(len(self.blocks), thread_name_prefix="formhp-pd-room") as pool:
            for f in [pool.submit(work, b) for b in self.blocks]:
                f.result()
        return came, failed


class InRam(Shelf):
    """RAM nobody uses, for the length of a prompt: a file in the shared memory, a place an expert, filled and read through this card's own page-locked buffers. It is registered with no driver: what the host's card has
    registered is near the most its driver takes. Another card's process reads it by number, too (:func:`from_shelf`)."""
    kind = "RAM nobody uses"

    def __init__(self, path: str, rank: int, home: Home, free: Callable[[], int]):
        self.path, self.rank, self.home, self.free, self.step, self.fd = path, int(rank), home, free, 0, -1

    def name(self, i: int) -> Tuple[int, int, int]:
        return IN_SHELF, i * self.step, self.rank

    def _claim(self, want: int) -> int:
        """-> places, at most ``want``. The cards ask one after the other, each has what it needs while there is some: the file's length says what a card will fill, before its pages are there (:func:`shelf_free`)."""
        import fcntl

        lock = os.open(os.path.join(os.path.dirname(self.path), SHELF_LOCK), os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
            free = self.free()
            n = max(0, min(want, free // self.step))
            os.ftruncate(self.fd, n * self.step)
        finally:
            os.close(lock)
        logger.info("%s card %d: %.1f GiB of RAM are free, %d of %d experts take %.1f of them for this prompt", MARK, self.rank, free / 2**30, n, want, n * self.step / 2**30)
        return n

    def put(self, who: Sequence[Who]) -> int:
        self.step = -(-max(row_bytes(a) for a, _r, _e in who) // PAGE) * PAGE
        some, failed = [], []
        try:
            some = list(enumerate(who[: self._claim(len(who))]))
            if some:
                self.home.ready(self.step)
                _came, failed = self.home.each(some, self._out)
        except OSError as exc:
            some, failed = [], [((0, who[0]), f"{type(exc).__name__}: {exc}")]
        if failed:                                           # (the memory was somebody's after all: whoever stands behind the first gap is read back)
            logger.warning("%s card %d: %d of %d experts found no place in RAM: %s", MARK, self.rank, len(failed), max(len(some), 1), failed[0][1])
        return min((i for (i, _w), _why in failed), default=len(some))

    def back(self, some: Sequence[Tuple[int, Who]]) -> List[Who]:
        _came, failed = self.home.each(some, self._in)
        return [w for (_i, w), _why in failed]

    def _out(self, block: Any, job: Tuple[int, Who]) -> None:
        i, (a, row, _e) = job
        at = flat(int(block.ptr), a)
        for f, p in row_at(a, row).items():
            self.home.copy(at[f], p, a.fields[f][1])
        self.home.through()
        n, put = row_bytes(a), 0
        while put < n:
            put += os.pwrite(self.fd, block.view(put, n - put), i * self.step + put)

    def _in(self, block: Any, job: Tuple[int, Who]) -> None:
        i, (a, row, _e) = job
        _exactly(self.fd, block.view(0, row_bytes(a)), i * self.step)
        at = flat(int(block.ptr), a)
        for f, p in row_at(a, row).items():
            self.home.copy(p, at[f], a.fields[f][1])
        self.home.through()

    def close(self) -> None:
        if self.fd >= 0:
            os.ftruncate(self.fd, 0)                         # (its pages are free again)
            os.close(self.fd)
            self.fd = -1


def _host_free() -> int:
    from flliper.srt.formhp_room_copy import _mem_avail_mib

    return int(_mem_avail_mib() * 2**20)


def _driver_free() -> int:
    """Bytes this card's driver registers beside what it has and what is still to come."""
    from flliper.srt import formhp_registered as reg

    return int(reg.limit() * (1 - reg.UNSURE)) - sum(reg.look().values()) - sum(reg.to_come().values())


def registered() -> str:
    """For the log: what this card's driver has registered in all, and how much it takes."""
    from flliper.srt import formhp_registered as reg

    have, come = sum(reg.look().values()), sum(reg.to_come().values())
    return f" has registered {have / 2**30:.1f} GiB in all, {come / 2**30:.1f} are still to come, it takes {reg.limit() / 2**30:.1f} at the most ({reg.limit() * (1 - reg.UNSURE) / 2**30:.1f} are planned with)"


class Stock:
    """RAM a partner card's process keeps page-locked for whoever makes room, in pieces of :data:`STOCK_PIECE`: private memory of that process, registered with its own card's driver and no other, for no other card reads it. A
    piece the driver refuses is the end of it (what there is stays, the others are read back from the checkpoint). ``make(bytes)`` -> a block (``ptr``, ``nbytes``, ``pinned``, ``release()``); ``free()``, ``driver()`` = bytes the host has
    to spare, the driver registers. The processes make theirs one after the other (``lock`` = a file), so each sees what those before it have left.

    It is there only while prompts go through all cards at all (``wanted()``: a switch of the running server). Behind the start it comes and goes a piece at a time, and only while nobody computes (``rests()``): a round
    waits while the driver registers a piece, and the driver waits for an empty card before it forgets one."""

    def __init__(self, make: Callable[[int], Any], free: Callable[[], int] = _host_free, driver: Callable[[], int] = _driver_free, lock: str = "", told: Callable[[], None] = lambda: None,
                 wanted: Callable[[], bool] = lambda: True, rests: Callable[[], bool] = lambda: True, loosen: Callable[[], None] = lambda: None):
        self.make, self.free, self.driver, self.path, self.told, self.wanted, self.rests, self.loosen = make, free, driver, lock, told, wanted, rests, loosen
        self.blocks: List[Any] = []
        self.want = 0
        #: does a room stand on it; nobody takes it back then
        self.lent = False
        #: a card is out of the running server, or is to leave (FORMHP-CARDS): its experts need the RAM, and no prompt goes through all cards
        self.off = False
        self.lock = threading.Lock()
        self.thread: Optional[threading.Thread] = None

    @property
    def nbytes(self) -> int:
        return sum(b.nbytes for b in self.blocks)

    def fill(self, want: int, most: int = 0) -> int:
        """Up to ``want`` bytes, ``most`` pieces a call (0 = all). -> bytes there are."""
        import fcntl

        self.want, n = int(want), 0
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600) if self.path else -1
        try:
            if fd >= 0:
                fcntl.flock(fd, fcntl.LOCK_EX)
            with self.lock:
                room = min(self.free() - int(STOCK_LEAVES * 2**30), self.driver() - int(STOCK_AIR * 2**30))
                while not self.off and self.nbytes < self.want and room >= STOCK_PIECE and (not most or n < most) and self.rests():        # (asked behind the file's lock: another card's piece may have taken a while)
                    b, why = None, "the driver registers no more"
                    try:
                        b = self.make(STOCK_PIECE)
                    except Exception as exc:  # noqa: BLE001 -- as good as a refusal
                        why = f"{type(exc).__name__}: {str(exc)[:200]}"
                    if b is None or not getattr(b, "pinned", True):
                        if b is not None:
                            b.release()
                        logger.warning("%s %.2f GiB of RAM are kept for experts that make room, not %.2f: %s; the others are read from the checkpoint behind a long prompt", MARK, self.nbytes / 2**30, self.want / 2**30, why)
                        self.want = self.nbytes              # (it is not asked again)
                        break
                    self.blocks.append(b)
                    room, n = room - STOCK_PIECE, n + 1
        finally:
            if fd >= 0:
                os.close(fd)
        return self.nbytes

    def drop(self) -> int:
        """All of it goes back, unless a room stands on it. -> bytes."""
        with self.lock:
            if self.lent:
                return 0
            n, some, self.blocks = self.nbytes, self.blocks, []
            self._let_go(some)
        return n

    def _let_go(self, some: Sequence[Any]) -> None:
        """Back to the driver, which waits for an empty card. A kernel that was launched ahead of a request ends with the request; and should the host wait, in front of that, for something another thread of this process has
        to ask the driver for, nobody would end it. So it is let go (``loosen()``, no call of the driver's) for as long as this takes; a round that computes does not notice."""
        over = threading.Event()

        def loosen() -> None:
            while not over.wait(STOCK_FORGET_S):
                try:
                    self.loosen()
                except Exception as exc:  # noqa: BLE001 -- the next time
                    logger.warning("%s the kernel that waits for a request is not let go: %s: %s", MARK, type(exc).__name__, exc)

        t = threading.Thread(target=loosen, name="formhp-pd-stock-loosen", daemon=True)
        t.start()
        try:
            for b in some:
                b.release()
        finally:
            over.set()
            t.join()

    def stands(self, on: bool) -> Iterator[None]:
        """Shall it be there at all? Off: all of it goes back, a piece a step (the driver forgets one only when the card is empty: the round loop's thread, between two rounds); while a room stands on it that is waited for,
        and none comes behind it. On: it comes again as after a shortage. Its value: bytes that went."""
        self.off, n = not on, 0
        while self.off:
            with self.lock:                                  # (a piece that is just being made is in the list by then)
                if not self.blocks:
                    break
                b = None if self.lent else self.blocks.pop()
                if b is not None:
                    n += b.nbytes
                    b.release()
            yield
        self.told()
        return n

    def look(self) -> str:
        """The host's RAM runs short: it goes back. There is enough again: it comes, a piece at a time. No prompt goes through all cards: it goes, a piece at a time. -> what was done."""
        if self.off:
            return ""
        free = self.free()
        if self.blocks and free < STOCK_ENDS * 2**30:
            n = self.drop()
            if n:
                logger.warning("%s the host has %.1f GiB of RAM left: the %.1f GiB kept for experts that make room go back, the next long prompt's are read from the checkpoint", MARK, free / 2**30, n / 2**30)
                return "dropped"
        elif not self.wanted():
            with self.lock:
                if self.blocks and not self.lent and self.rests():
                    self._let_go([self.blocks.pop()])
                    return "less"
        elif self.nbytes < self.want and not self.lent and free > (STOCK_LEAVES + (0 if self.blocks else STOCK_ENDS)) * 2**30 and self.rests():
            have = self.nbytes
            if self.fill(self.want, 1) > have:
                return "grown"
        return ""

    def watch(self, enter: Callable[[], None] = lambda: None) -> None:
        def run() -> None:
            enter()
            did, said, more = "", -1, True
            while True:                                      # (one piece behind the other for as long as nobody computes, which is asked in front of each)
                time.sleep(0.0 if more else STOCK_LOOK_S)
                try:
                    did = self.look()
                    more = did in ("grown", "less")
                    if not more and self.nbytes != said:     # (it goes no further now)
                        said = self.nbytes
                        logger.info("%s %.2f GiB of RAM are kept page-locked for experts that make room for a long prompt, %.2f were asked for%s; the host has %.1f to spare; this card's driver%s", MARK,
                                    said / 2**30, self.want / 2**30, "" if self.wanted() else ", and no prompt goes through all cards now", self.free() / 2**30, registered())
                        self.told()
                except Exception as exc:  # noqa: BLE001 -- it stands, or it is not there: a room asks
                    more = False
                    logger.warning("%s the RAM kept for experts: %s: %s", MARK, type(exc).__name__, str(exc)[:200])

        if self.thread is None:
            self.thread = threading.Thread(target=run, name="formhp-pd-stock", daemon=True)
            self.thread.start()

    def places(self, sizes: Sequence[int]) -> List[int]:
        """Addresses for the first of rows of these sizes, one behind the other."""
        out, blocks, at, end = [], iter(self.blocks), 0, 0
        for n in sizes:
            n = -(-int(n) // PAGE) * PAGE
            if at + n > end:
                b = next(blocks, None)
                if b is None or n > b.nbytes:
                    break
                at, end = int(b.ptr), int(b.ptr) + int(b.nbytes)
            out.append(at)
            at += n
        return out


#: nobody comes into this row
NEVER = 1 << 60


class Untouched(Shelf):
    """The rows of a layer that makes room in which nobody comes: whoever lives there stays."""
    kind = "their own rows"

    def name(self, i: int) -> Tuple[int, int, int]:
        return (IN_FILE, 0, 0)

    def put(self, who: Sequence[Who]) -> int:
        return len(who)

    def back(self, some: Sequence[Tuple[int, Who]]) -> List[Who]:
        return []


class Leaving(Shelf):
    """:class:`Stock`, for one room. ``due`` = {who: when somebody comes into his row}: 0 = the stage begins there, else the number :meth:`clear` is asked for. ``put`` comes back when the first of these have left, the
    others leave on a thread."""
    kind = "RAM kept for them"
    #: experts between two looks at the card
    SOME = 8

    def __init__(self, stock: Stock, home: Home, due: Mapping[Tuple[int, int, int], int]):
        self.stock, self.home, self.due = stock, home, due
        self.who: List[Tuple[int, Who]] = []                 # (his address in RAM)
        self.left = 0                                        # (so many have left, the first ones)
        self.failed: Optional[BaseException] = None
        self.over = False
        self.cv = threading.Condition()
        self.thread: Optional[threading.Thread] = None
        self.stream = torch.cuda.Stream(home.device) if home.device.type == "cuda" else None
        #: when it began, s until everybody had left, s the stage has waited for it
        self.t0, self.took, self.waited = time.perf_counter(), 0.0, 0.0

    def name(self, i: int) -> Tuple[int, int, int]:
        return (IN_FILE, 0, 0)                               # (this process's own memory; the checkpoint has his bytes too)

    def _when(self, i: int) -> int:
        a, r, e = self.who[i][1]
        return self.due.get((a.layer, r, e), 0)

    def put(self, who: Sequence[Who]) -> int:
        due = [self.due.get((a.layer, r, e), 0) for a, r, e in who]
        if due != sorted(due):
            raise ValueError(f"{MARK}: whoever leaves first has to stand in front")
        with self.stock.lock:                                # (whoever looks after the host's RAM may take it back until here)
            self.who = list(zip(self.stock.places([row_bytes(a) for a, _r, _e in who]), who))
            self.stock.lent = bool(self.who)
        now = sum(1 for i in range(len(self.who)) if self._when(i) == 0)
        self._go(now)
        if self.failed is not None:
            why, self.failed = self.failed, None
            logger.warning("%s experts did not find their way into the RAM kept for them: %s: %s", MARK, type(why).__name__, str(why)[:200])
            self.who = self.who[: self.left]
            if self.stream is not None:                      # (copies that had begun still write there)
                self.stream.synchronize()
            with self.stock.lock:
                self.stock.lent = bool(self.who)
            return self.left
        if now < len(self.who):
            self.thread = threading.Thread(target=self._rest, args=(now,), name="formhp-pd-leaving", daemon=True)
            self.thread.start()
        return len(self.who)

    def _copy(self, to: int, at: int, n: int) -> None:
        self.home.copy(to, at, n) if self.stream is None else self.home.copy(to, at, n, self.stream)

    def _go(self, end: int) -> None:
        """Those in front of ``end`` leave, some at a time; :attr:`left` moves on when their bytes are out."""
        try:
            marks: List[Tuple[int, Any]] = []
            for i in range(self.left, end, self.SOME):
                if self.over:
                    break
                for ptr, (a, row, _e) in self.who[i: min(end, i + self.SOME)]:
                    to = flat(ptr, a)
                    for f, p in row_at(a, row).items():
                        self._copy(to[f], p, a.fields[f][1])
                marks.append((min(end, i + self.SOME), self._mark()))
                if len(marks) > 2:
                    self._gone(*marks.pop(0))
            for m in marks:
                self._gone(*m)
        except BaseException as exc:  # noqa: BLE001 -- whoever waits for the rows says it
            with self.cv:
                self.failed = exc
                self.cv.notify_all()

    def _mark(self) -> Any:
        if self.stream is None:
            return None
        ev = torch.cuda.Event()
        ev.record(self.stream)
        return ev

    def _gone(self, n: int, ev: Any) -> None:
        if ev is not None:
            ev.synchronize()
        with self.cv:
            self.left = n
            self.cv.notify_all()

    def _rest(self, begin: int) -> None:
        if self.stream is not None:
            torch.cuda.set_device(self.home.device)
        self._go(len(self.who))
        self.took = time.perf_counter() - self.t0

    def clear(self, end: int, over: Callable[[], bool]) -> None:
        """Comes back when everybody has left who stands in front of ``end``."""
        t0 = time.perf_counter()
        with self.cv:
            while self.left < len(self.who) and self._when(self.left) < end:
                if self.failed is not None:
                    raise RuntimeError(f"{MARK}: experts did not make room: {type(self.failed).__name__}: {str(self.failed)[:200]}") from self.failed
                if over():
                    return
                if self.over:                                # (nobody may come into these rows any more: silence would read as leave to)
                    raise RuntimeError(f"{MARK}: the room is on its way back")
                if time.perf_counter() - t0 > CLEAR_S:
                    raise TimeoutError(f"{MARK}: experts have not made room for {CLEAR_S:.0f} s")
                self.cv.wait(0.01)
        self.waited += time.perf_counter() - t0

    def rest(self) -> None:
        """(In front of the way home. Who has left is known then, and nobody leaves any more.)"""
        self.over = True
        t, self.thread = self.thread, None
        if t is not None:
            t.join()
        if self.stream is not None:                          # (of one that broke off in the middle some copies may be under way)
            self.stream.synchronize()

    def back(self, some: Sequence[Tuple[int, Who]]) -> List[Who]:
        self.rest()
        for i, (a, row, _e) in some:
            if i < self.left:                                # (the others have never left: nobody comes into a row before :meth:`clear` has said so)
                at = flat(self.who[i][0], a)
                for f, p in row_at(a, row).items():
                    self._copy(p, at[f], a.fields[f][1])
        if self.stream is not None:
            self.stream.synchronize()
        return []

    def close(self) -> None:
        self.rest()
        with self.stock.lock:
            self.stock.lent = False


def stock_most() -> Optional[int]:
    """Bytes a card may keep at the most; None = as many as its experts take."""
    try:
        text = os.environ.get(ENV_STOCK, "").strip()
        return None if not text else int(max(0.0, float(text)) * 2**30)
    except ValueError:
        return None


def _exactly(fd: int, into: Any, at: int) -> None:
    into, got = memoryview(into).cast("B"), 0
    while got < len(into):
        n = os.preadv(fd, [into[got:]], at + got)
        if n <= 0:
            raise OSError(f"{got} of {len(into)} B at {at}: the shelf is empty")
        got += n


_SHELVES: Dict[int, int] = {}


def from_shelf(rank: int, at: int, into: Any) -> None:
    """In any process, while card ``rank``'s room stands: an expert's row, its fields as ``formhp_pd_form.row`` names them, one behind the other (``Moved.a`` = ``at``) -> ``into`` (a writable buffer). Raises OSError when the room is
    given back: the expert is in his row then."""
    fd = _SHELVES.get(int(rank))
    if fd is None:
        fd = _SHELVES[int(rank)] = os.open(shelf_path(rank), os.O_RDONLY)
    _exactly(fd, into, int(at))


def shelf_path(rank: int) -> str:
    from flliper.srt.formhp_pd_stage import board_path

    return f"{board_path()}-shelf-{int(rank)}"


SHELF_LOCK = "formhp-pd-shelf-lock"


def shelf_free(path: str) -> int:
    """Bytes of RAM a card may fill for a prompt: what nobody uses, this container's limit and the shared memory's looked at too, less what the other cards have claimed and not filled yet. Nothing is held back unless
    somebody says so (:data:`ENV_LEAVES`), and nothing is refused for want of it: who finds no place is read back."""
    import glob

    from flliper.srt.formhp_room_copy import _mem_avail_mib

    v, coming = os.statvfs(os.path.dirname(path)), 0
    for other in glob.glob(glob.escape(path.rpartition("-")[0]) + "-[0-9]*"):
        if other != path:
            with contextlib.suppress(FileNotFoundError):
                st = os.stat(other)
                coming += max(0, st.st_size - 512 * st.st_blocks)
    return max(0, min(int(_mem_avail_mib() * 2**20), v.f_bavail * v.f_frsize) - coming - int(shelf_leaves() * 2**30))


def shelf_on() -> bool:
    return str(os.environ.get(ENV_SHELF, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def shelf_leaves() -> float:
    try:
        return max(0.0, float(os.environ.get(ENV_LEAVES, "") or 0.0))
    except ValueError:
        return 0.0


def shelf(c: "Card") -> List[Shelf]:
    import atexit

    if not shelf_on():
        return []
    path = shelf_path(c.rank)
    if path not in _HERE["files"]:
        _HERE["files"].add(path)
        atexit.register(lambda: os.path.exists(path) and os.unlink(path))
    return [InRam(path, c.rank, c.home, lambda: shelf_free(path))]


def readers() -> int:
    try:
        return max(1, min(32, int(os.environ.get(ENV_READERS, "").strip() or READERS)))
    except ValueError:
        return READERS


# ---- what torch allocates in it --------------------------------------------------------------------------------------------------------------------------
class Pool:
    """torch's allocations inside the room's working memory: a pool over ``formhp_room_alias``'s allocator (a library of this module's own, its ranges are nobody else's). Nothing spills: what does not fit is an
    out-of-memory of the stage, not a piece of the card that nobody has booked. torch gives a pool's empty segments back only when the pool itself goes, and one that goes with a tensor in it ends the process: so every
    prompt has its own, and one with a tensor in it is kept."""

    def __init__(self) -> None:
        from flliper.srt import formhp_room_alias as RA

        path, how = RA.build_allocator(os.path.join(os.environ.get("FLLIPER_CACHE_DIR", os.path.join(tempfile.gettempdir(), "flliper-cache")), "pd_room"))
        if path is None:
            raise RoomRefused(f"no allocator for the room: {how}")
        self.alias = RA.RoomAlias(path)
        self.alias.lib.fhpr_set_topdown(0)
        self.alias.lib.fhpr_set_stage_small.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
        self.alias.lib.fhpr_set_stage_small(SMALL, SMALL_CAP)
        self.allocator = torch.cuda.memory.CUDAPluggableAllocator(path, "fhpr_malloc", "fhpr_free")
        self.pool: Any = None
        self.kept: List[Any] = []
        #: of the last room's working memory (MiB): how much it was, at most taken by torch at a time, at most in tensors, the largest piece torch asked for (of all rooms so far), and how often it asked in vain
        self.took: Dict[str, float] = {}
        self._since: Tuple[Any, int, float] = (None, 0, 0.0)
        self.whole: Sequence[Run] = ()                       # (of a new room, until a stage goes in)

    def stand_in(self, runs: Sequence[Run]) -> None:
        if self.alias.set_ranges([tuple(r) for r in runs]):
            raise RoomRefused(f"{self.alias.live_blocks()} block(s) of an earlier stage still stand in the room")
        self.took = {}
        self._watch()
        self.pool = torch.cuda.MemPool(self.allocator.allocator())
        self.whole = joined(runs)

    def _watch(self) -> None:
        from flliper.srt import formhp_peak_watch as W

        if self._since[0] is not None:
            W.close(self._since[0])
        self._since = W.open_watch(torch.cuda), int(torch.cuda.memory_allocated()), self.alias.stats()["fails"]

    def _seen(self) -> Dict[str, float]:
        from flliper.srt import formhp_peak_watch as W

        (watch, stood, fails), n = self._since, self.alias.stats()
        peak, _reserved = W.read(watch, torch.cuda)
        W.close(watch)
        return {"work_mib": n["range_mib"], "work_taken_mib": n["peak_mib"], "work_tensors_mib": max(0, peak - stood) / 2**20, "work_piece_mib": n["maxreq_mib"], "work_fails": n["fails"] - fails}

    @contextlib.contextmanager
    def inside(self, device: Any) -> Iterator[None]:
        with torch.cuda.use_mem_pool(self.pool, device):
            whole, self.whole = self.whole, ()
            for r in whole:
                self._in_one(r.nbytes, device)
            if whole:                                        # (that piece is no tensor of the stage's)
                self._watch()
            yield

    @staticmethod
    def _in_one(nbytes: int, device: Any) -> None:
        """torch gets the memory in one piece, for the stream that is set here. It cuts a tensor out of a free piece and joins what is freed beside each other again, but never beyond a piece it once asked for: asked
        tensor by tensor it ends with many that are free, none of them large enough, and a private pool's go back to nobody. :data:`APART` stays out: a piece belongs to one stream, others find that much."""
        n = (nbytes - min(APART, nbytes // 8)) // PIECE * PIECE
        with contextlib.suppress(torch.cuda.OutOfMemoryError):       # (then it asks tensor by tensor)
            if n >= PIECE:
                torch.empty(n, dtype=torch.uint8, device=device)

    def left(self) -> int:
        """The pool goes, and its segments with it -> bytes that a tensor (or a workspace of cuBLAS, which torch keeps where it was born) still holds."""
        from flliper.srt.formhp_pfpool import _pool_has_live_blocks

        if self.pool is not None:                            # (the next room's ranges clear the allocator's own peak)
            self.took = self._seen()
        for last in (False, True):
            if self.pool is None:
                break
            if not _pool_has_live_blocks(self.pool):
                self.pool = None
            elif last:
                self.kept.append(self.pool)
                self.pool = None
            else:
                gc.collect()
                torch._C._cuda_clearCublasWorkspaces()
        return int(self.alias.live_bytes())


# ---- the card --------------------------------------------------------------------------------------------------------------------------------------------
class Card:
    """What a partner card's process has for a room. ``live(layer)`` -> [(row, expert)] by its tables; ``stage`` = its lent rows (``formhp_lent_stage.LentStage``); ``lane`` = its loader (``SeatLoader``), ``data`` its
    book of landed copies, ``ing`` a V100's arena with the states of its rows, asked for at every room if ``states()`` is given; ``quiet()`` comes back once nothing runs on the card; ``spots()`` -> places beyond this card's own, the best first; ``ram()`` -> those in RAM that has to be filled first; ``alone()`` = what is
    held while the card computes the rows' sums, some ms (for whoever wants the V100s to compute one at a time)."""

    #: (formhp_arena_1cat: FREE, LANDED, LIVE, LENT)
    FREE, OUT = 0, 3

    def __init__(self, *, rank: int, device: Any, layers: Mapping[int, Layer], live: Callable[[int], List[Tuple[int, int]]], home: Home, lock: Any, stage: Any = None, lane: Callable[[], Any] = lambda: None,
                 data: Any = None, ing: Any = None, quiet: Callable[[], None] = lambda: None, pool: Callable[[], Any] = lambda: None, spots: Callable[[], Sequence[Union[Spots, Shelf]]] = lambda: (), alone: Callable[[], Any] = contextlib.nullcontext,
                 states: Optional[Callable[[], Any]] = None, ram: Callable[[], Sequence[Shelf]] = lambda: ()):
        self.states, self.ram = states, ram
        #: {layer: the zeros behind its last row}: a GGUF kernel of a V100 reads up to 511 values past the end of a row (``formhp_v100_experts_gguf``), :data:`READS_ON` bytes
        self.tails: Dict[int, Run] = {}
        self.rank, self.device, self.layers, self.live, self.home, self.lock = int(rank), torch.device(device), dict(layers), live, home, lock
        self.stage, self.lane, self.data, self.ing, self.quiet, self._pool, self.spots, self.alone = stage, lane, data, ing, quiet, pool, spots, alone
        self.pool: Any = None
        self.out: Optional["Room"] = None
        self.off = ""
        #: the RAM this process keeps for whoever makes room (:func:`stock`)
        self.stock: Optional[Stock] = None

    # -- who is there
    def lent(self) -> Dict[int, List[Run]]:
        return {} if self.stage is None else {int(a.layer): [Run(int(t.data_ptr()), int(t.numel())) for t in (a.w13, a.w2)] for a in self.stage.areas}

    def busy(self, layer: int) -> str:
        """(Under the lock.) Why the layer's rows are not to be had: somebody is on his way into one."""
        lo = self.lane()
        if lo is not None:
            if any(int(c.layer) == layer for c, _ev in lo.inflight):
                return "a load is under way"
            for q in range(int(lo.next_seq), int(lo.board.head(lo.seat)) + 1):
                c = lo.board.read(lo.seat, q)
                if c is not None and int(c.layer) == layer and self._loads(c):
                    return "a load is ordered"
        if any(int(l) == layer for l, _e in (getattr(self.data, "_coming", None) or {})):
            return "a copy is on its way"
        return ""

    def copies(self, layer: int) -> List[Tuple[int, int]]:
        """[(row, expert)] of the copies that are whole and that no table names, by the card's book (``PeerSwapData._shadow``): of experts that have landed and wait for their switch, or whose home the 5090 has lent. They live there as
        any other: they make room, and are back when the room goes, so whatever the host does with them later holds. (Nobody can wait for them to go. The exchange comes to rest in front of a prompt, and drops the groups that have
        landed: with seven answers under way five to eight of twenty layers had such a copy, and a card refused prompt after prompt.)"""
        homes, at = {r for r, _e in self.live(layer)}, getattr(self.data, "_shadow_at", None) or {}
        some = {r: e for r, e in self._book_of(layer) if at.get((layer, r), e) == e}
        return sorted((r, e) for r, e in some.items() if r not in homes)

    def _book_of(self, layer: int) -> List[Tuple[int, int]]:
        return [(int(r), int(e)) for (l, e), r in list((getattr(self.data, "_shadow", None) or {}).items()) if int(l) == layer]

    def there(self, layer: int) -> List[Tuple[int, int]]:
        """[(row, expert)] of everybody whose bytes a room has to bring back."""
        return sorted([*self.live(layer), *self.copies(layer)])

    def forget(self, layer: int, row: int, expert: int) -> None:
        """(Under the lock.) What lies in that row is no copy of the expert any more: no switch may make it his home. (The arena of a V100 has the row back.)"""
        discard = getattr(self.data, "discard", None)
        if callable(discard):
            discard(layer, expert)
        for book, k, v in ((getattr(self.data, "_shadow", None), (layer, expert), row), (getattr(self.data, "_shadow_at", None), (layer, row), expert)):
            if book and book.get(k) == v:
                del book[k]

    def empty(self, layers: Sequence[int]) -> Spots:
        """(Under the lock.) The rows of ``layers`` nobody lives in, no copy lies in, nobody is on his way into, and no prompt's window stages in."""
        lent, out = {int(a.layer): range(int(a.first), int(a.first) + int(a.rows)) for a in getattr(self.stage, "areas", ())}, []
        for l in layers:
            a, taken = self.layers[l], {r for r, _e in self.there(l)}
            state = None if self.ing is None else self.ing.state.get(l)
            if self.busy(l) or getattr(getattr(self.ing, "x", None), "vmm", None) is not None:           # (rows without memory of their own until somebody lands there)
                continue
            out += [(l, r) for r in range(a.rows) if r not in taken and r not in lent.get(l, ()) and (state is None or int(state[r]) == self.FREE)]
        return Spots("this card", out)

    @staticmethod
    def _loads(c: Any) -> bool:
        """Does the command write into this card's arena (those that only have it send, or serve, name a row they read)?"""
        from flliper.srt.layers.moe import formhp_bufswap_lanes as LN

        return int(c.ring_id) not in (LN.RING_LANDING, LN.RING_HELP)

    def take(self, sizes: Mapping[str, int], may: Sequence[int], stays: Sequence[str] = (), asked: bool = False, late: Optional["Late"] = None) -> "Room":
        """Raises :class:`RoomRefused`, and then nothing is taken. ``stays`` = regions that will be given back later than the others (:meth:`Room.back`); ``asked`` = somebody asks for who makes room while it stands;
        ``late`` = a region that is filled bit by bit: who stands there leaves behind the taking (:meth:`Room.clear`)."""
        if self.off:
            raise RoomRefused(f"this card gives no room any more: {self.off}")
        if self.out is not None:
            raise RoomRefused("the room of an earlier prompt still stands")
        self.ing = self.states() if self.states is not None else self.ing
        t0, room = time.perf_counter(), Room(self)
        self.quiet()
        try:
            until = time.monotonic() + BUSY_S
            while True:
                with self.lock:
                    left_out = {l: why for l in may if (why := self.busy(l))}
                    if not left_out or time.monotonic() > until:
                        got = self._choose(sizes, [l for l in may if l not in left_out], room, stays)
                        if got is None:
                            raise RoomRefused(f"{sum(sizes.values()) / 2**20:.0f} MiB do not fit into the {self.most(may, left_out) / 2**20:.0f} MiB of {len(may) - len(left_out)} layers of card {self.rank}" + (
                                f"; {len(left_out)} of {len(may)} are left out: {left_out}" if left_out else ""), out=left_out)
                        room.laid = got
                        own = self.empty([l for l in sorted(self.layers) if l not in got.layers and self._alike(l, got.layers)])
                        self._mark(room, own)
                        break
                time.sleep(5e-4)
            self._book(room)
            room.away = {l: self.there(l) for l in got.layers}
            for l in got.layers:
                homes, kept = {r for r, _e in self.live(l)}, dict(self.copies(l))
                room.copies |= {(l, r, e) for r, e in kept.items()}
                room.spoilt += [(l, r, e) for r, e in self._book_of(l) if r not in homes and kept.get(r) != e]         # (words of the book that contradict it: nobody brings those bytes back)
            with self.alone():
                room.sums = {l: sums(self.layers[l], self.device) for l in got.layers}
            due = {} if asked else self._due(room, late)
            kept = [Leaving(self.stock, self.home, due)] if due and self.stock is not None and self.stock.blocks else []
            self._shelve(room, [Spots(own.kind, [row_at(self.layers[l], r) for l, r in own.at], names=[(IN_ROW, l, r) for l, r in own.at]), *self.spots(), *kept, *(self.ram() if asked else ())], due)
            some = [r for n, r in got.places.items() if n.startswith(WORK) and r.nbytes]
            if some and self.device.type == "cuda":
                self.pool = self.pool or self._pool()
                self.pool.stand_in(some)
        except BaseException:
            room.away, room.laid, room.copies, room.spoilt = {}, Laid({}, (), ()), set(), []   # (nobody has written a byte: everybody is where he was)
            room.back()
            raise
        room.took_ms = 1e3 * (time.perf_counter() - t0)
        logger.info("%s card %d gives %.0f MiB for %s: %d experts of layers %s make room (%s)%s, in %.1f ms", MARK, self.rank, room.mib, ", ".join(f"{n} {r.nbytes / 2**20:.0f}" for n, r in sorted(got.places.items())),
                    room.experts, list(got.layers), room.where() + (f", {len(room.copies)} of them copies no table names" if room.copies else ""), f", the lent rows of {list(got.lent)} help" if got.lent else "", room.took_ms)
        return room

    def _alike(self, layer: int, others: Sequence[int]) -> bool:
        """Has a row of the layer the same fields as those of ``others``?"""
        per = lambda l: {f: p for f, (_o, p, _n) in self.layers[l].fields.items()}  # noqa: E731
        return all(per(layer) == per(l) for l in others)

    def _due(self, room: "Room", late: Optional["Late"]) -> Dict[Tuple[int, int, int], int]:
        """{(layer, row, expert): when somebody comes into his row}, of everybody who makes room: see :class:`Leaving`."""
        r = room.laid.places.get(late.name, Run(0, 0)) if late is not None else Run(0, 0)
        others, out = [p for n, p in room.laid.places.items() if p.nbytes and p is not r], {}
        for l, some in room.away.items():
            a = self.layers[l]
            for row, e in some:
                when = NEVER
                for f, p in row_at(a, row).items():
                    end = p + a.fields[f][1]
                    if any(p < o.end and o.ptr < end for o in others):
                        when = 0
                    elif p < r.end and r.ptr < end:
                        when = min(when, late.when(max(p, r.ptr) - r.ptr, min(end, r.end) - r.ptr))
                out[l, row, e] = when
        return out

    def _shelve(self, room: "Room", kinds: Sequence[Union[Spots, Shelf]], due: Mapping[Tuple[int, int, int], int] = {}) -> None:
        """Who finds a place waits there, those of the lowest layers first: they are asked for first, and from here they come back at once. (With ``due`` first whoever has to leave first.)"""
        todo = sorted(((self.layers[l], r, e) for l in sorted(room.away) for r, e in room.away[l]), key=lambda w: due.get((w[0].layer, w[1], w[2]), 0))
        stay = [w for w in todo if due.get((w[0].layer, w[1], w[2]), 0) == NEVER]
        if stay:
            s, todo = Untouched(), todo[: len(todo) - len(stay)]
            room.shelves.append(s)
            room.kept.update({(a.layer, r, e): (s, i) for i, (a, r, e) in enumerate(stay)})
        for s in kinds:
            if not todo:
                break
            s = Near(s, self.home.move) if isinstance(s, Spots) else s
            room.shelves.append(s)
            n = s.put(todo)
            for i, (a, r, e) in enumerate(todo[:n]):
                room.kept[(a.layer, r, e)] = s, i
            todo = todo[n:]

    def most(self, may: Sequence[int], out: Container[int] = ()) -> int:
        """Bytes of the layers ``may`` that are not ``out``, and of the lent rows of all others."""
        may = [l for l in may if l not in out]
        return sum(self.layers[l].nbytes for l in may) + sum(r.nbytes for l, runs in self.lent().items() if l not in may for r in runs)

    def _choose(self, sizes: Mapping[str, int], may: Sequence[int], room: "Room", stays: Sequence[str]) -> Optional[Laid]:
        """(Under the lock's owner: ``LentStage.take`` asks for it, so it is asked through :meth:`_lent_mine`.)"""
        lent = self.lent()
        why = self._lent_mine() if lent else ""
        room.stage = bool(lent) and not why
        if why:                                              # (experts live in the lent rows, or a round stages there: neither these rows nor the layers they lie in)
            lent, may = {}, [l for l in may if l not in lent]
        return lay(self.layers, may, lent, sizes, stays)

    def _lent_mine(self) -> str:
        """``LentStage.take``, by somebody who has the lock."""
        st = self.stage
        why = "a round stages there" if st.staging else st._why_not()
        st.taken = st.taken or not why
        return why

    # -- nobody else writes, reads or looks there
    def _mark(self, room: "Room", own: Spots) -> None:
        self.out = room
        if self.ing is not None:
            room.states = {l: self.ing.state[l].copy() for l in {*room.laid.layers, *(l for l, _r in own.at)} if l in self.ing.state}
            for l in room.laid.layers:
                self.ing.state[l][:] = self.OUT
            for l, r in own.at:
                self.ing.state[l][r] = self.OUT
        lo, look = self.lane(), getattr(self.data, "_bytes", None)
        if lo is not None:
            before = lo.hold
            lo.hold = lambda cmd: self._loads(cmd) or bool(before is not None and before(cmd))
            room.undo.append(lambda: setattr(lo, "hold", before))
        if look is not None:                                 # (a V100's look at its rows, one at a time: it asks for the next one under this lock)
            look.next_home = lambda: None
            room.undo.append(lambda: look.__dict__.pop("next_home", None))

    def _unmark(self, room: "Room") -> None:
        for l, was in room.states.items():
            self.ing.state[l][:] = was
        for undo in reversed(room.undo):
            undo()
        room.states, room.undo, self.out = {}, [], None

    # -- the books
    def _book(self, room: "Room") -> None:
        from flliper.srt import formhp_vram_ledger as ledger

        room.booked = True
        try:
            if self.device.type == "cuda" or ledger.current() is not None:
                ledger.hold(BESIDE, SMALL_CAP / 2**20)
        except Exception as exc:
            raise RoomRefused(f"{type(exc).__name__}: {str(exc)[:200]}") from exc
        self._book_mib(room.mib)

    @staticmethod
    def _book_mib(mib: float) -> None:
        from flliper.srt import formhp_vram_ledger as ledger

        ledger.hold(LENT, mib, lent=True)
        ledger.hold(USED, mib, lent=True, reserved=True)

    def _unbook(self) -> None:
        from flliper.srt import formhp_vram_ledger as ledger

        for name in (USED, LENT, BESIDE):
            ledger.hold(name, 0)


def places(c: Card, may: Sequence[int], sizes: Callable[[int], Mapping[str, int]], want: int) -> int:
    """How many slots, at most ``want``, a region gets that ``sizes(slots)`` says the bytes of: as many as ``may`` holds, if no more experts have to be read back from the checkpoint for them than without any. (Nobody asks for the
    experts of these layers while they are out, :func:`giving`: what they cost is their way back.)"""
    lent, bytes_ = c.lent(), {l: row_bytes(c.layers[l]) * len(c.live(l)) for l in may}
    kept = 0 if c.stock is None else c.stock.nbytes

    def out(n: int) -> Optional[int]:
        got = lay(c.layers, may, lent, sizes(n))
        return None if got is None else sum(bytes_[l] for l in got.layers)

    first = out(0)
    if first is None:
        return 0
    lo, hi = 0, max(0, int(want))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        gone = out(mid)
        lo, hi = (mid, hi) if gone is not None and gone <= kept + first else (lo, mid - 1)
    return lo


class Late(NamedTuple):
    """The region ``name`` is filled in an order of its own: ``when(first byte, end)`` of a stretch of it = 0: at once, or the number below which :meth:`Room.clear` is asked for these bytes."""
    name: str
    when: Callable[[int, int], int]


class Room:
    """The regions, by their names. ``room["streams"]`` = its bytes, one piece; :meth:`tensor` cuts one out of a region; inside ``with room.work():`` torch allocates in the regions named ``work``."""

    def __init__(self, card: Card):
        self.card, self.laid = card, Laid({}, (), ())
        self.away: Dict[int, List[Tuple[int, int]]] = {}     # {layer: [(row, expert)]}: who lived there
        #: (layer, row, expert) of those among them that are copies (:meth:`Card.copies`), and of the ones that did not come back as they had been: they are forgotten as soon as the card's marks are off
        self.copies: Set[Tuple[int, int, int]] = set()
        self.spoilt: List[Tuple[int, int, int]] = []
        self.sums: Dict[int, List[int]] = {}
        #: {(layer, row, expert): (the shelf, his place there)}: who waits in memory; the others are read back
        self.kept: Dict[Tuple[int, int, int], Tuple[Shelf, int]] = {}
        self.shelves: List[Shelf] = []
        self.states: Dict[int, Any] = {}
        self.undo: List[Callable[[], None]] = []
        self.stage = self.booked = self.over = False
        self.left = 0                                        # (bytes torch had not given back when the experts came)
        self.took_ms = 0.0
        #: what the way home took (:meth:`back`): experts, kept = those that had waited in memory, gib = read from the checkpoint, seconds, gib_s, read_s, at = ``time.monotonic()`` when everybody was there
        self.home: Dict[str, float] = {}
        self._views: Dict[str, torch.Tensor] = {}
        #: the regions, the layers that are given back already
        self.gone: set = set()
        self.done: set = set()

    @property
    def mib(self) -> float:
        """Of the card that is not the experts' meanwhile."""
        gone = set(self.laid.layers) - self.done
        return (sum(self.card.layers[l].nbytes for l in gone) + sum(r.nbytes for l, runs in self.card.lent().items() if l in self.laid.lent for r in runs)) / 2**20

    @property
    def experts(self) -> int:
        return sum(len(v) for v in self.away.values())

    @property
    def owes(self) -> int:
        """Bytes that :meth:`back` reads from the checkpoint: of everybody who waits nowhere else."""
        return sum(row_bytes(self.card.layers[l]) for l, some in self.away.items() for r, e in some if (l, r, e) not in self.kept)

    def where(self) -> str:
        n: Dict[str, int] = {}
        for shelf, _i in self.kept.values():
            n[shelf.kind] = n.get(shelf.kind, 0) + 1
        return ", ".join([f"{v} wait on {k}" for k, v in n.items()] + [f"{self.experts - len(self.kept)} are read back"])

    def moved(self) -> List[Moved]:
        """Where everybody is whose row is out, for whoever asks for him while the room stands. (Nobody does where only layers make room that no piece runs through. Nor for a copy: he lives where the
        tables say.)"""
        return [Moved(l, e, *(self.kept[(l, r, e)][0].name(self.kept[(l, r, e)][1]) if (l, r, e) in self.kept else (IN_FILE,))) for l in sorted(self.away) for r, e in self.away[l] if (l, r, e) not in self.copies]

    def __contains__(self, name: str) -> bool:
        return name in self.laid.places

    def __getitem__(self, name: str) -> torch.Tensor:
        if self.over or name in self.gone:
            raise RuntimeError(f"{MARK}: the room is given back")
        got = self._views.get(name)
        if got is None:
            r = self.laid.places[name]
            got = self._views[name] = view(r.ptr, r.nbytes, self.card.device) if r.nbytes else torch.empty(0, dtype=torch.uint8, device=self.card.device)
        return got

    def tensor(self, name: str, shape: Sequence[int], dtype: torch.dtype, at: int = 0) -> torch.Tensor:
        n = int(torch.Size(shape).numel()) * torch.empty((), dtype=dtype).element_size()
        if at < 0 or at + n > self.laid.places[name].nbytes:
            raise ValueError(f"{MARK}: {n} B at {at} of {name}, which has {self.laid.places[name].nbytes}")
        return self[name][at: at + n].view(dtype).view(*shape)

    def spans(self, name: str, at: int = 0, nbytes: Optional[int] = None) -> List[Tuple[int, int, int]]:
        """[(layer, offset in the layer's arena, bytes)] of a stretch of a region: how another card names it, which has every layer mapped for itself (:func:`reach`)."""
        r = self.laid.places[name]
        lo, hi = r.ptr + int(at), r.ptr + (r.nbytes if nbytes is None else int(at) + int(nbytes))
        if not r.ptr <= lo <= hi <= r.end:
            raise ValueError(f"{MARK}: {nbytes} B at {at} of {name}, which has {r.nbytes}")
        return [(a.layer, max(lo, a.ptr) - a.ptr, min(hi, a.ptr + a.nbytes) - max(lo, a.ptr)) for a in sorted(self.card.layers.values(), key=lambda a: a.ptr) if a.ptr < hi and lo < a.ptr + a.nbytes]

    def work(self) -> Any:
        pool = self.card.pool
        if self.over or any(n.startswith(WORK) for n in self.gone):
            raise RuntimeError(f"{MARK}: the room is given back")
        return contextlib.nullcontext() if pool is None or pool.pool is None else pool.inside(self.card.device)

    def clear(self, end: int, over: Callable[[], bool] = lambda: False) -> None:
        """Comes back when nobody lives any more in what is asked for below ``end`` (:class:`Late`), or ``over()`` says that nobody asks."""
        for s in self.shelves:
            if isinstance(s, Leaving):
                s.clear(end, over)

    # -- home
    def back(self, keep: Sequence[str] = ()) -> None:
        """Everybody goes home, the lowest layer first (the prompt's end asks for that one first); the books, the marks and the lent rows are as they were. Twice is once. Raises :class:`RoomLost`.
        ``keep`` = regions other cards still use when this one's stage is through: they stand until :meth:`back` is called without them, with the layers they lie in (none, where they lie in lent rows)."""
        if self.over:
            return
        card, t0, keep = self.card, time.perf_counter(), [n for n in keep if n in self.laid.places and self.laid.places[n].nbytes]
        stay = {l for n in keep for l, _o, _n in self.spans(n)} & set(self.laid.layers)
        self.gone.update(n for n in self.laid.places if n not in keep)
        self.over = not keep
        for name in self.gone:
            self._views.pop(name, None)
        for shelf_ in self.shelves:
            shelf_.rest()
        some = {l: self.away.pop(l) for l in list(self.away) if l not in stay}
        lost: List[Tuple[int, int, int]] = []
        try:
            if some or self.over:                            # (a room in the lent rows alone has a pool as well)
                card.quiet()
                self.left += card.pool.left() if card.pool is not None else 0
            if some:
                lost = self._bring(some, t0)
            self.done.update(some)
        except BaseException:
            lost = lost or [(l, r, e) for l, who in some.items() for r, e in who]
            raise
        finally:
            if lost:
                card.off = f"{len(lost)} expert(s) did not come home"
            if self.over:
                for shelf_ in self.shelves:
                    shelf_.close()
                for l in self.laid.lent:                     # (what stands in front of a lent row is read on into it as well)
                    if l in card.tails:
                        for r in card.lent()[l]:
                            view(r.ptr, min(READS_ON, r.nbytes), card.device).zero_()
                with card.lock:
                    card._unmark(self)
                    try:
                        for l, r, e in self.spoilt:
                            card.forget(l, r, e)
                    except Exception as exc:  # noqa: BLE001 -- a switch could still make other bytes an expert's home
                        logger.exception("%s card %d: a copy that is none any more", MARK, card.rank)
                        lost = lost or [self.spoilt[0]]
                        card.off = card.off or f"a copy with other bytes is still in the book: {type(exc).__name__}"
                if self.stage:
                    card.stage.give(card.home.stream)
            if self.booked:
                card._unbook() if self.over else card._book_mib(self.mib)
        if self.over and card.pool is not None and card.pool.took:
            t = card.pool.took
            logger.info("%s card %d: work: at most %.0f of %.0f MiB, %.0f of them tensors; the largest piece torch has asked for so far %.0f MiB; asked in vain %d time(s)", MARK, card.rank, t["work_taken_mib"],
                        t["work_mib"], t["work_tensors_mib"], t["work_piece_mib"], int(t["work_fails"]))
        if self.left:                                        # (a tensor of the stage outlived it: its bytes are an expert's now. Nobody writes there any more, but another stage would not know where it may)
            card.off = card.off or f"{self.left} B of an earlier stage were still in use when its experts came home"
            logger.error("%s card %d: %s -- it gives no room until the next start", MARK, card.rank, card.off)
        if lost:
            raise RoomLost(f"{MARK}: card {card.rank}: {len(lost)} expert(s) did not come home (layer, row, expert): {lost[:6]}")

    def _bring(self, some: Mapping[int, List[Tuple[int, int]]], t0: float) -> List[Tuple[int, int, int]]:
        """``some`` = {layer: who lived there} -> who did not come home."""
        card, now = self.card, {l: self.card.there(l) for l in some}
        moved = [(l, r, e) for l in now for r, e in now[l] if (r, e) not in set(some[l])]
        if moved:                                            # (nobody may move an expert meanwhile; whoever is named there now is read, his sum is not known)
            logger.error("%s card %d: the tables of the room's layers changed while it was out: %s", MARK, card.rank, moved[:6])
        for l in some:
            if l in card.tails:                              # (the stage wrote there, and into the rows nobody comes home to: what stands in front of them is read on into theirs)
                view(card.tails[l].ptr, card.tails[l].nbytes, card.device).zero_()
                a, there = card.layers[l], {r for r, _e in now[l]}
                for off, per, n in a.fields.values():
                    empty = [r for r in range(n) if r not in there]
                    view(a.ptr + off, per * n, card.device).view(n, per)[:, :READS_ON].index_fill_(0, torch.tensor(empty, dtype=torch.int64, device=card.device), 0)
        todo = [(card.layers[l], r, e) for l in sorted(now) for r, e in sorted(now[l])]
        shelves: Dict[int, Tuple[Shelf, List[Tuple[int, Who]]]] = {}
        for a, r, e in todo:
            if (a.layer, r, e) in self.kept:
                shelf, i = self.kept[(a.layer, r, e)]
                shelves.setdefault(id(shelf), (shelf, []))[1].append((i, (a, r, e)))
        near: Dict[Tuple[int, int, int], bool] = {}
        for shelf, some_there in shelves.values():
            not_come = {(a.layer, r, e) for a, r, e in shelf.back(some_there)}
            near.update({(a.layer, r, e): True for _i, (a, r, e) in some_there if (a.layer, r, e) not in not_come})
            if not_come:
                logger.warning("%s card %d: %d expert(s) did not come back from %s, they are read", MARK, card.rank, len(not_come), shelf.kind)
        got, bad, read_s = 0, todo, 0.0
        for again in range(2):                               # (whoever did not come, or came with other bytes, is read once more: the checkpoint has everybody)
            t1 = time.perf_counter()
            came, failed = card.home.bring([j for j in bad if again or (j[0].layer, j[1], j[2]) not in near])
            got, read_s = got + came, read_s + time.perf_counter() - t1
            card.quiet()
            with card.alone():
                have = {a.layer: sums(a, card.device) for a in {a.layer: a for a, _r, _e in bad}.values()}
            fresh, away = set(moved), self.sums
            wrong = [(a, r, e) for a, r, e in bad if (a.layer, r, e) not in fresh and have[a.layer][r] != away[a.layer][r]]
            why = {(a.layer, r, e): w for (a, r, e), w in failed}
            bad = [j for j in bad if j in wrong or (j[0].layer, j[1], j[2]) in why]
            if not bad:
                break
            logger.error("%s card %d: %d expert(s) are not as they were: %s", MARK, card.rank, len(bad), [(a.layer, r, e, why.get((a.layer, r, e), "other bytes")) for a, r, e in bad[:6]])
        homes = {(l, r, e) for l in some for r, e in card.live(l)}                            # (asked now: a copy that has become somebody's home meanwhile is none, and with other bytes he is lost)
        gone = [(a.layer, r, e) for a, r, e in bad if (a.layer, r, e) in self.copies - homes]
        if gone:                                             # (nobody computes with a copy, and nobody will: the word leaves the book)
            self.spoilt += gone
            bad = [j for j in bad if (j[0].layer, j[1], j[2]) not in gone]
            logger.warning("%s card %d: %d copies no table names did not come back as they had been and are given up: %s. A switch that names one of them from now on, as when the 5090 gives a lent expert back, finds no bytes: a V100 reads "
                           "them again, an RTX 3080 ends with \"no DOWN slot carries its bytes\"", MARK, card.rank, len(gone), gone[:6])
        self.spoilt += sorted(c for c in self.copies if c[0] in some and c[1:] not in set(now[c[0]]))                  # (somebody else lives in that row by now)
        s, n = time.perf_counter() - t0, len(todo) - len(bad)
        self.home = {"experts": float(n), "kept": float(len(near)), "gib": got / 2**30, "seconds": s, "gib_s": got / 2**30 / max(1e-9, read_s), "read_s": read_s, "at": time.monotonic()}
        logger.info("%s card %d: %d of %d experts of layers %s are home in %.2f s: %d out of memory, %.2f GiB from the checkpoint at %.2f GiB/s by %d threads; every row's sum compared", MARK, card.rank, n, len(todo),
                    sorted(now), s, len(near), got / 2**30, self.home["gib_s"], card.home.threads)
        return [(a.layer, r, e) for a, r, e in bad]


def reach(ptr: Callable[[int, str, int], int], spans: Sequence[Tuple[int, int, int]]) -> List[Tuple[int, int]]:
    """[(address, bytes)] of :meth:`Room.spans` as another card sees them. ``ptr(layer, "w13", 0)`` = where it has the beginning of the layer's arena (the 5090: ``lanes.ptr(seat, ...)``; a 3080 and a V100:
    ``lanes.paths._far(seat, ...)``): the first field lies at offset 0."""
    return [(int(ptr(l, "w13", 0)) + off, n) for l, off, n in spans]


# ---- guests on the host's card ---------------------------------------------------------------------------------------------------------------------------
#: experts one card may leave with the host, at the most
MOST = 256
_MAGIC, _HEAD, _WORDS = 0x5044_4755_4553_54, 8, 16
#: the head: whose memory this is, how many cards, the number of the opening (0 = the host takes nobody)
_IS, _CARDS, _OPEN = 0, 1, 2
#: a card's words. The host's: places for it in the memory of his card, the first of them, places in the ring in RAM; the card's: number of its question, what it wants, for how many; the host's answer (number * 4 + state)
_PLACES, _FIRST, _RAM, _ASK, _WHAT, _N, _SAID = 0, 1, 2, 8, 9, 10, 11
FETCH, BRING = 1, 2
DONE, FAIL = 1, 2
#: s a card waits until the host has its experts (they are read back otherwise), and until he has written them back (nothing else may be written there before he says so)
FETCH_S, BRING_S = 2.0, 20.0
#: s between two looks at the words, while the host takes guests, and else
LOOK_S, IDLE_S = 2e-4, 2e-2


class Words:
    """What the cards and the host tell each other about guests, in memory all of them map (int64). Every word has one writer."""

    def __init__(self, a: Any, cards: int = 0):
        if cards:
            a[:] = 0
            a[_CARDS], a[_IS] = cards, _MAGIC
        if int(a[_IS]) != _MAGIC:
            raise RuntimeError(f"{MARK}: these are no words about guests")
        self.head, n = a[:_HEAD], int(a[_CARDS])
        self.card = a[_HEAD: _HEAD + n * _WORDS].reshape(n, _WORDS)
        at = _HEAD + n * _WORDS
        #: [card, i]: (layer, row, place) of a question; where the card's places in the ring begin (bytes)
        self.who = a[at: at + 3 * n * MOST].reshape(n, MOST, 3)
        self.ring = a[at + 3 * n * MOST: at + 4 * n * MOST].reshape(n, MOST)

    @staticmethod
    def size(cards: int) -> int:
        return _HEAD + cards * (_WORDS + 4 * MOST)


class WithHost(Shelf):
    """The host's card, as partner card ``rank`` leaves experts there: he copies them, out of this card's arena and into it."""

    def __init__(self, words: Words, rank: int, kind: str = "the host's card"):
        self.w, self.me, self.kind = words, words.card[int(rank)], kind
        self.who, self.opening = words.who[int(rank)], int(words.head[_OPEN])

    def name(self, i: int) -> Tuple[int, int, int]:
        return WITH_HOST, int(self.me[_FIRST]) + i, 0

    def _ask(self, what: int, some: Sequence[Tuple[int, Who]], seconds: float) -> Optional[bool]:
        """-> has he done it? None = he has not said so."""
        for k, (i, (a, row, _e)) in enumerate(some):
            self.who[k] = a.layer, row, int(self.me[_FIRST]) + i
        self.me[_WHAT], self.me[_N] = what, len(some)
        n = self.me[_ASK] = int(self.me[_ASK]) + 1           # (the last word)
        t0 = time.monotonic()
        while int(self.me[_SAID]) >> 2 != n:
            if time.monotonic() - t0 > seconds:
                return None
            time.sleep(LOOK_S)
        return int(self.me[_SAID]) & 3 == DONE

    def put(self, who: Sequence[Who]) -> int:
        some = list(enumerate(who[: min(int(self.me[_PLACES]), MOST)]))
        return len(some) if some and self.opening and self._ask(FETCH, some, FETCH_S) else 0

    def back(self, some: Sequence[Tuple[int, Who]]) -> List[Who]:
        if int(self.w.head[_OPEN]) != self.opening:          # (he has given their places away)
            return [w for _i, w in some]
        got = self._ask(BRING, some, BRING_S)
        if got is None:                                      # (he may write into these rows whenever he comes to it: nobody else may, and no round may read them)
            raise RoomLost(f"{MARK}: the host has not said for {BRING_S:.0f} s whether {len(some)} experts are back in their rows")
        return [] if got else [w for _i, w in some]


class Guests:
    """HOST. ``row(card, layer, field, row)`` = where his card has a row of a partner card's arena, ``fields(card, layer)`` = {field: bytes a row}, ``move([(to, from, bytes)])`` copies on his card and comes back when the
    bytes are there; ``settle()`` = when nothing it has begun is under way any more. Questions are answered on a thread of its own: the one that computes the prompt has no time."""

    def __init__(self, words: Words, row: Callable[[int, int, str, int], int], fields: Callable[[int, int], Mapping[str, int]], move: Callable[[Sequence[Tuple[int, int, int]]], None],
                 enter: Callable[[], None] = lambda: None, settle: Callable[[], None] = lambda: None):
        self.w, self.row, self.fields, self.move, self.enter, self.settle = words, row, fields, move, enter, settle
        self.unsaid: set = set()                             # (questions that stay without an answer: whether bytes are still on their way nobody can tell)
        self.lock = threading.Lock()                         # (held while he copies: :meth:`shut` comes back when he does not)
        self.memory: Optional[torch.Tensor] = None
        self.per = 0                                         # (bytes of a place: whoever is smaller lies at its beginning)
        self.slots: List[int] = []
        self.store: Any = None
        self.thread: Optional[threading.Thread] = None
        self.stop, self.openings = False, 0
        self.count = {"fetched": 0, "brought": 0, "refused": 0}

    def open(self, cards: Sequence[int], memory: Optional[torch.Tensor], per: int, store: Any = None, near: Optional[Sequence[int]] = None) -> Tuple[int, int]:
        """What is free goes to ``cards``, to all of them alike. ``memory`` = uint8 on his card, ``per`` = bytes of a row, the largest one of the cards' layers, ``near`` = those of the cards whose arenas he copies from by himself (None = all); ``store`` = the
        exchange's ring (``formhp_formstore.FormStore``), which rests. -> (places on his card, in the ring)."""
        self.shut()
        near = [int(c) for c in (cards if near is None else near)]
        n, k = 0 if memory is None or not near else int(memory.numel()) // int(per), len(cards)
        self.memory, self.per, self.store, self.slots = memory if n else None, int(per), store, taken(store, MOST)
        w = self.w.card
        w[:, [_PLACES, _FIRST, _RAM]] = 0
        for i, c in enumerate(int(c) for c in cards):
            mine = self.slots[len(self.slots) * i // k: len(self.slots) * (i + 1) // k]
            self.w.ring[c, : len(mine)] = [s * int(store.stride) for s in mine]
            w[c, _RAM] = len(mine)
        for i, c in enumerate(near):
            w[c, _FIRST], w[c, _PLACES] = n * i // len(near), min(MOST, n * (i + 1) // len(near) - n * i // len(near))
        self.openings += 1
        self.w.head[_OPEN] = self.openings
        if self.thread is None:
            self.thread = threading.Thread(target=self._run, name="formhp-pd-guests", daemon=True)
            self.thread.start()
        return n, len(self.slots)

    def shut(self) -> None:
        """Behind the last card's leave. Nobody copies out of the memory, or into it, when this comes back; the ring is the exchange's again."""
        self.w.head[_OPEN] = 0
        with self.lock:
            self.memory = None
        given(self.store, self.slots)
        self.store, self.slots = None, []

    def look(self) -> bool:
        """-> was there a question."""
        some = False
        for c, w in enumerate(self.w.card):
            n = int(w[_ASK])
            if n != int(w[_SAID]) >> 2 and (c, n) not in self.unsaid:
                some, said = True, FAIL
                with self.lock:
                    try:
                        if self.memory is not None and int(self.w.head[_OPEN]):
                            self._copy(c, int(w[_WHAT]), self.w.who[c, : int(w[_N])].tolist())
                            said = DONE
                    except Exception as exc:  # noqa: BLE001 -- the card reads them back then
                        logger.warning("%s the host cannot %s experts of card %d: %s: %s", MARK, "fetch" if int(w[_WHAT]) == FETCH else "bring back", c, type(exc).__name__, str(exc)[:200])
                        try:                                 # (behind his answer the card writes into these rows itself)
                            self.settle()
                        except Exception as lost:  # noqa: BLE001 -- he says nothing: the card gives nobody these rows (:meth:`WithHost.back`)
                            logger.error("%s the host cannot tell whether bytes are still on their way to or from card %d: %s: %s", MARK, c, type(lost).__name__, str(lost)[:200])
                            self.unsaid.add((c, n))
                            continue
                self.count["refused"] += said == FAIL
                w[_SAID] = 4 * n + said
        return some

    def arena(self, shapes: Mapping[str, Tuple[Tuple[int, ...], torch.dtype]]) -> Dict[str, torch.Tensor]:
        """His memory as an arena of experts: {field: [places, ...]}, row = place (:attr:`Moved.a`). ``shapes`` = of one row (``exl3_arena.field_shapes``). While he takes guests in; {} = he has no memory for them."""
        out: Dict[str, torch.Tensor] = {}
        if self.memory is None:
            return out
        size = {f: int(torch.Size(s).numel()) * torch.empty((), dtype=dt).element_size() for f, (s, dt) in shapes.items()}
        rows, at = self.memory[: int(self.memory.numel()) // self.per * self.per].view(-1, self.per), 0
        for f in row_fields():
            (shape, dtype), n = shapes[f], int(rows.shape[0])
            out[f], at = rows[:, at: at + size[f]].view(dtype).view(n, *shape), at + size[f]
        return out

    def _copy(self, card: int, what: int, who: Sequence[Tuple[int, int, int]]) -> None:
        runs, base = [], int(self.memory.data_ptr())
        for layer, row, place in who:
            per = self.fields(card, layer)
            if not 0 <= place < int(self.memory.numel()) // self.per or sum(per.values()) > self.per:
                raise RuntimeError(f"an expert of {sum(per.values())} B for place {place} of {int(self.memory.numel()) // self.per}, {self.per} B each")
            at = base + place * self.per
            for f in row_fields():
                far, n = self.row(card, layer, f, row), per[f]
                runs.append((at, far, n) if what == FETCH else (far, at, n))
                at += n
        self.move(runs)
        self.count["fetched" if what == FETCH else "brought"] += len(who)

    def _run(self) -> None:
        self.enter()
        while not self.stop:
            time.sleep(0.0 if self.look() else LOOK_S if int(self.w.head[_OPEN]) else IDLE_S)


def taken(store: Any, most: int, leave: int = 4) -> List[int]:
    """Places of the exchange's ring that hold nothing anybody needs, and nobody gets until :func:`given`; ``leave`` stay with it. What they held is read from the checkpoint again when it is asked for."""
    out: List[int] = []
    if store is None or getattr(store, "inflight", None):    # (somebody reads into it in the background)
        return out
    with store.lock:
        while len(out) < min(int(most), int(store.n_slots) - int(leave)):
            try:
                out.append(int(store._victim()))
            except Exception:  # noqa: BLE001 -- the others are in use
                break
    return out


def given(store: Any, slots: Sequence[int]) -> None:
    if store is not None and slots:
        with store.lock:
            store.free_slots.extend(int(s) for s in slots)


# ---- of this process -------------------------------------------------------------------------------------------------------------------------------------
_HERE: Dict[str, Any] = {"card": None, "lock": threading.Lock(), "files": set()}


def _made(rank: int) -> Card:
    """The card of this process, out of what stands since the boot (``formhp_lent_stage.attach`` notes the arenas and the tables)."""
    from flliper.srt.layers.moe import formhp_bufswap_peer as BP
    from flliper.srt.layers.moe import formhp_lent_stage as LS

    mods, tables, data = LS.HERE.get("mods"), LS.HERE.get("map"), LS.HERE.get("data")
    if not mods or tables is None:
        raise RoomRefused("this process has no partner card's arena")
    layers, tails = {}, {}
    for l, m in mods.items():
        a = getattr(m, "_formhp_direct_arena", None)
        if a is None:
            raise RoomRefused(f"layer {l}: the arena was not born in one allocation")
        layers[int(l)] = Layer(int(l), int(a.handle[0]), int(a.handle[2]), {f: tuple(int(v) for v in a.layout.fields[f]) for f in row_fields()})
        if "tail" in a.layout.fields:
            off, per, n = (int(v) for v in a.layout.fields["tail"])
            tails[int(l)] = Run(int(a.handle[0]) + off, per * n)
    device, tier = next(iter(mods.values()))._formhp_direct_arena.buf.device, int(LS.HERE["tier"])
    old = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] < 8

    def states() -> Any:
        ing = getattr(getattr(data, "io", None), "ing", None) or getattr(BP._PEER.get(id(data)) or None, "ing", None)
        if ing is None and old:                              # (nobody could be told that the rows are out, and which of them are empty)
            raise RoomRefused("the states of this V100's rows are not to be had (yet)")
        return ing

    def live(layer: int) -> List[Tuple[int, int]]:
        t, s = (v[layer] for v in tables.host_tables()[:2])
        e = (t == tier).nonzero().reshape(-1)
        return sorted(zip(s[e].tolist(), e.tolist()))

    ckpt = getattr(getattr(states(), "x", None), "ckpt", None)
    if not ckpt:
        from flliper.srt.runtime_context import get_server_args

        ckpt = get_server_args().model_path
    home = Home(Checkpoint(str(ckpt)), device)
    quiet = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else (lambda: None)
    loader = lambda: BP._PEER.get(id(data)) or None          # noqa: E731
    c = Card(rank=rank, device=device, layers=layers, live=live, home=home, lock=BP._PEER_LOCK, stage=LS.HERE.get("stage"), lane=lambda: getattr(loader(), "loader", None), data=data, states=states,
                quiet=quiet, pool=Pool)
    c.tails = tails
    c.spots, c.ram = lambda: offered(rank, getattr(loader(), "_ring_block", None)), lambda: shelf(c)
    return c


def card(rank: int) -> Card:
    """Made once; a boot's rehearsal does it in front of the first prompt: the checkpoint's index of the upper half of the layers and the page-locked buffers take a second, and the card is idle then."""
    with _HERE["lock"]:
        if _HERE["card"] is None:
            c = _made(rank)
            ready(c, sorted(c.layers)[len(c.layers) // 2:])
            _HERE["card"] = c
        return _HERE["card"]


def _nobody_computes() -> bool:
    """The host has said that nothing is under way, and no round has begun since. True as well where it cannot say so, as before this card's first round."""
    from flliper.srt import formhp_peerwake as PW

    w = PW.peer_wake()
    return w is None or not w.armed or w.idle_signalled()


def _loosen() -> None:
    """What the word that nothing is under way does to a kernel that waits on the card for a request (``PeerWake.on_idle``)."""
    from flliper.srt import formhp_peerwake as PW

    w = PW.peer_wake()
    if w is not None and w.on_idle is not None:
        w.on_idle()


def keep_stock(c: Card, layers: Sequence[int], told: Callable[[], None] = lambda: None) -> Optional[Stock]:
    """Once, at the start: this process begins to keep RAM for the experts of ``layers`` (:class:`Stock`), on a thread; the card goes on. ``told()`` whenever there is more of it, or none any more. While no prompt goes through
    all cards (``formhp_pd_tools.level``, a switch of the running server) it keeps none."""
    if c.stock is not None:
        return c.stock
    most = stock_most()
    want = sum(-(-row_bytes(c.layers[l]) // PAGE) * PAGE * len(c.live(l)) for l in layers)
    want += want // STOCK_PIECE * max([row_bytes(c.layers[l]) for l in layers], default=0)     # (at the end of every piece what is no whole expert)
    want = want if most is None else min(want, most)
    if want < STOCK_PIECE // 2:
        return None
    from flliper.srt import formhp_pd_tools as T
    from flliper.srt.layers.moe.formhp_formstore import PinnedBlock

    c.stock = Stock(PinnedBlock, lock=os.path.join(os.path.dirname(shelf_path(c.rank)), SHELF_LOCK), told=told, wanted=lambda: T.level() > 0, rests=_nobody_computes, loosen=_loosen)
    c.stock.want = -(-want // STOCK_PIECE) * STOCK_PIECE
    c.stock.watch(lambda: torch.cuda.set_device(c.device) if c.device.type == "cuda" else None)
    return c.stock


def ready(c: Card, layers: Sequence[int]) -> None:
    """Can whoever lives in ``layers`` be read back? Raises :class:`RoomRefused` if not; nothing is taken yet."""
    c.home.source.want(layers)
    for l in layers:
        for _row, e in c.live(l)[:1]:
            c.home.ready(c.home.need(c.home.source.parts(l, e, c.layers[l].fields)) + 8 * PAGE)


def rooms(plan: Any, sizes: Sizes, rank: Optional[int] = None, *, here: Optional[Card] = None, alone: Optional[Callable[[], Any]] = None, stays: Sequence[str] = (),
          of: Callable[[int], Sequence[int]] = lambda block: (block,), tell: Optional[Callable[[List[Moved]], None]] = None, late: Optional[Late] = None) -> Room:
    """The room of card ``rank``'s stage in this process: ``sizes`` = {region: bytes} for pieces of ``plan.width``, or a function of the width. Everything is booked, or nothing is taken (:class:`RoomRefused`).
    ``alone()``: :class:`Card`; ``stays``: :meth:`Card.take`. ``of(block)`` = the arena's layers behind a block of the plan. ``tell(moved)``: given, layers other cards compute may make room too. It is called with :meth:`Room.moved` before the
    room is handed out, and nobody may ask for an expert of such a layer before every card has told: his row holds something else, and nothing would say so. ``late``: :meth:`Card.take`."""
    c = here if here is not None else card(-1 if rank is None else int(rank))
    c.alone = alone or c.alone
    may = giving(plan, sorted(c.layers), None if tell is None else c.rank if rank is None else int(rank), of)
    need = {k: int(v) for k, v in (sizes(int(plan.width)) if callable(sizes) else sizes).items()}
    try:
        ready(c, may)
        room = c.take(need, may, stays, asked=tell is not None, late=late)
    except RoomRefused as exc:
        if callable(sizes) and not exc.width:
            exc.width = widest(c.layers, [l for l in may if l not in exc.out], c.lent(), sizes, int(plan.width))
        raise RoomRefused(f"{exc}" + (f"; {exc.width} tokens would fit" if exc.width else ""), exc.width) from exc
    if tell is not None:
        try:
            tell(room.moved())
        except BaseException:
            room.back()
            raise
    return room


def give_back(room: Optional[Room], keep: Sequence[str] = ()) -> None:
    """:meth:`Room.back`; None and a room that is back already are fine."""
    if room is not None:
        room.back(keep)


# ---- the host --------------------------------------------------------------------------------------------------------------------------------------------
_HOST: Dict[str, Any] = {"open": False}


#: s the exchange has to come to rest in front of a prompt, and s after which a card that owes it an answer is woken once more
REST_S, REWAKE_S = 1.0, 0.05


def host_rest(drv: Any, seconds: float = REST_S) -> Tuple[str, float]:
    """HOST, between two passes: the exchange of experts between the cards comes to rest and stays there until its hold is taken off (``hold_for_pf2b(False)``). -> ("" or what was still open, ms it took).

    It is brought there, waiting alone does not do it. From here on it begins nothing new. What is under way arrives: the partner cards serve their copies while the ring says idle, and a group that has landed is dropped,
    its copies lie in rows nobody goes to. And a switch that is published, so that its rows are free in the tables only, goes through the steps the scheduler takes for it between two rounds
    (``CascadeSwapDriver.idle_tick``): a prompt comes right behind the last round, nobody else takes them now. In the middle of a pass nobody may: the pass goes by the tables."""
    from flliper.srt import formhp_peerwake as PW
    from flliper.srt.formhp_lend_rows import _wake_again

    bx, t0, woken = getattr(drv, "_bufswap", None), time.perf_counter(), 0
    if bx is not None:
        bx.hold_for_pf2b(True, "a prompt through all cards")

    def open_() -> bool:
        return bx is not None and not bx.idle_for_pf2b() or getattr(drv, "job", None) is not None

    if not open_():
        return "", 0.0
    PW.ring_idle()
    try:
        while open_():
            took = time.perf_counter() - t0
            if took > seconds:
                n, m = (len(getattr(bx, a, None) or ()) for a in ("flights", "switched"))
                return f"experts are still on their way between the cards after {took * 1e3:.0f} ms: {n} group(s) under way, {m} published, {'a' if getattr(drv, 'job', None) is not None else 'no'} switch open", took * 1e3
            if took > REWAKE_S * (woken + 1):
                _wake_again(drv, woken)                      # (the cards that owe the open record their answer)
                PW.ring_ctrl()
                woken += 1
            drv.idle_tick(running=False, safe=True)
            if bx is not None and getattr(drv, "job", None) is None and not bx.idle_for_pf2b():
                bx.tick()                                    # (the driver may have something else first, or nothing to plan, and then it does not come to the exchange; under the hold this reads the answers and begins nothing)
            if open_():
                time.sleep(5e-4)
    finally:
        PW.ring_busy()
    return "", 1e3 * (time.perf_counter() - t0)


def host_open(drv: Any, poll: Callable[[], None] = lambda: None, seconds: float = 1.0) -> str:
    """HOST, before the cards are asked for their rooms: nobody is on his way between the cards, and nobody looks at a partner card's rows until :func:`host_close` (the live audit would find other bytes than an
    expert's, and put him right). ``poll()`` lets the exchange go on. -> "" or why not (then nothing has to be closed)."""
    from flliper.srt import formhp_pf2b_lbswap as LB

    bx, until = getattr(drv, "_bufswap", None), time.monotonic() + float(seconds)
    while (bx is not None and bx.busy()) or getattr(drv, "job", None) is not None:
        if time.monotonic() > until:
            return f"experts are still on their way between the cards after {seconds:.1f} s"
        poll()
        time.sleep(5e-4)
    if not _HOST["open"]:
        _HOST["open"] = True
        LB._PLACING["n"], LB._PLACING["gen"] = LB._PLACING["n"] + 1, LB._PLACING["gen"] + 1
        LB._readers_clear(0)
    return ""


def host_close() -> None:
    """Every card has everything back."""
    if _HOST["open"]:
        from flliper.srt import formhp_pf2b_lbswap as LB

        _HOST["open"] = False
        LB._PLACING["n"] = max(0, LB._PLACING["n"] - 1)


def words_path() -> str:
    from flliper.srt.formhp_pd_stage import board_path

    return board_path() + "-guests"


def guests_most() -> int:
    """Experts the host may take in on his card, 0 = switched off."""
    return 0 if str(os.environ.get(ENV_GUESTS, "1") or "1").strip().lower() in ("0", "false", "off", "no") else MOST


def guests_open(plan: Any, spare: Optional[torch.Tensor], drv: Any, device: Any, cards: int = 5, everybody: bool = False) -> Tuple[int, int]:
    """HOST, once he has his own memory for a prompt and before the cards open: ``spare`` = what is left of it (uint8), for experts of the card that is through last (what it
    does not have to read back nobody waits for), or (``everybody``: where the pieces ask for the
    experts that make room) of all cards alike. Never raises: without it they are read back."""
    if not guests_most():
        return 0, 0
    try:
        g = _HOST.get("guests")
        if g is None:
            g = _HOST["guests"] = _guests(drv, torch.device(device), int(cards))
        order = list(dict.fromkeys(int(s.rank) for s in reversed(plan.cut) if s.rank != 0))                 # (who is through last comes first)
        near = [c for c in order if g.reaches(c)]            # (a V100's rows nobody else reads)
        some, near = (sorted(order), sorted(near)) if everybody else (order[:1], near[:1])
        per = max(sum(g.fields(c, l).values()) for c in some for l in g.layers(c))              # (the layers that make room may have larger experts than the pieces run through)
        store = (getattr(getattr(drv, "_bufswap", None), "rings", None) or {}).get(0)          # (formhp_bufswap_lanes.RING_MARLIN)
        store = None if store is not None and int(getattr(store, "stride", per)) < per else store
        n = g.open(some, spare, per, store, near)
        logger.info("%s card(s) %s may leave %d experts on the host's card, card(s) %s %d in the ring of the exchange", MARK, near, n[0], some, n[1])
        return n
    except Exception as exc:  # noqa: BLE001
        logger.warning("%s the host takes no guests: %s: %s", MARK, type(exc).__name__, str(exc)[:300])
        return 0, 0


def guests_shut() -> None:
    """HOST, when every card has given its room back, before ``spare`` goes."""
    g = _HOST.get("guests")
    if g is not None:
        g.shut()


def _guests(drv: Any, device: Any, cards: int) -> Guests:
    import atexit

    import numpy as np

    from flliper.srt.distributed.device_communicators import barlink_bar1 as bb
    from flliper.srt.formhp_pd_store import _map

    paths, path = drv.mailbox.bar.paths, words_path()
    with contextlib.suppress(FileNotFoundError):
        os.unlink(path)
    mm = _map(path, 8 * Words.size(cards), True)
    atexit.register(lambda: os.path.exists(path) and os.unlink(path))
    words = Words(np.frombuffer(mm, np.int64), cards)
    words.keep = mm
    cuda, stream, word = bb._Cuda(), torch.cuda.Stream(device), torch.zeros(1, dtype=torch.int32, device=device)

    def move(runs: Sequence[Tuple[int, int, int]]) -> None:
        for to, at, n in runs:
            cuda.memcpy_async(to, at, n, int(stream.cuda_stream))
        if runs:                                             # (a read passes no write: what went to the other card is there behind it)
            cuda.memcpy_async(int(word.data_ptr()), runs[-1][0], 4, int(stream.cuda_stream))
        stream.synchronize()

    fields = lambda card, layer: {f: int(paths.layouts[card - 1][layer][f][0]) for f in row_fields()}   # noqa: E731
    g = Guests(words, lambda card, layer, f, row: int(paths._far(card - 1, layer, f, row)), fields, move, lambda: torch.cuda.set_device(device), stream.synchronize)
    g.layers = lambda card: [l for l in paths.layouts[card - 1] if int(l) >= 0]                 # (below zero: the places of a V100's landing area)
    straight = getattr(drv.mailbox.bar, "layouts", None) or {}                                 # (the seats his own lanes write into, tried at the boot)
    g.reaches = lambda card: paths.ok(-1, card - 1) and (card - 1 in straight or paths.takes(-1, card - 1))
    return g


def offered(rank: int, ring: Any) -> List[Union[Spots, Shelf]]:
    """In a partner card's process: what the host offers it now. ``ring`` = the exchange's ring as this process has it page-locked (``PinnedBlock``), None = it has not."""
    import numpy as np

    from flliper.srt.formhp_pd_store import _map

    w = _HERE.get("words")
    if w is None:
        path = words_path()
        if not os.path.exists(path):
            return []
        mm = _map(path, os.path.getsize(path), False)
        w = _HERE["words"] = Words(np.frombuffer(mm, np.int64))
        w.keep = mm
    return offers(w, rank, None if ring is None else int(ring.ptr))


def offers(w: Words, rank: int, ring: Optional[int]) -> List[Union[Spots, Shelf]]:
    """``ring`` = the address of the exchange's ring here."""
    now, me = int(w.head[_OPEN]), w.card[int(rank)]
    if not now:
        return []
    out: List[Union[Spots, Shelf]] = [WithHost(w, rank)] if int(me[_PLACES]) else []
    if ring is not None and int(me[_RAM]):
        at = [int(at) for at in w.ring[int(rank), : int(me[_RAM])]]
        out.append(Spots("RAM", [ring + b for b in at], lambda: int(w.head[_OPEN]) == now, [(IN_RING, b, 0) for b in at]))
    return out


def told(cards: Mapping[int, Mapping[str, float]], ended: float) -> str:
    """HOST: the line of a prompt. ``cards[rank]`` = :attr:`Room.home`, ``ended`` = ``time.monotonic()`` when the last piece was computed (one clock for all processes of a machine)."""
    some = {r: h for r, h in sorted(cards.items()) if h}
    if not some:
        return f"{MARK} nobody had to come home"
    gib, last = sum(h["gib"] for h in some.values()), max(h["at"] for h in some.values())
    near = int(sum(h.get("kept", 0.0) for h in some.values()))
    began = min(h["at"] - h["seconds"] for h in some.values())
    each = "; ".join(f"card {r} {h['gib']:.2f} GiB in {h['seconds']:.2f} s, there {h['at'] - ended:+.2f} s from the end" for r, h in some.items())
    return f"{MARK} back: {gib:.2f} GiB in {last - began:.2f} s ({gib / max(1e-9, last - began):.2f} GiB/s), {max(0.0, last - ended):.2f} s of it behind the prompt's last piece; {near} experts had waited in memory ({each})"
