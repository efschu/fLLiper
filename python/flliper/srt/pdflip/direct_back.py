# SPDX-License-Identifier: Apache-2.0
"""The way back: what lies on group D's cards of a conversation goes to group P's from card to card, in the change that wakes P (27B, D -> P). The change itself, the lanes, the parcels and the places
are those of the way there (pdflip/direct_handover.py, pdflip/direct_legs.py); this module has what is the other way round.

WHO HAS WHAT. A rank of D holds the K/V rows of its own tokens, for every layer, and its part of every layer of a state. A stage of P holds every token and whole states, for its own layers. So a
parcel from rank r to stage t is r's rows in the tables of t's layers, then r's part of the states of these layers.

WHERE IT GOES. P's rows are nobody's yet, and the order of the tokens in them is free: P lays rank 0's tokens into its first rows, rank 1's behind them, then rank 2's, each in the order of the text.
So a parcel's rows of a table go to one place in one piece, and the loads find them through a list of places (:meth:`Taker._lies_at`). Which rank held which token D's rank 0 says, two bits a token.
The part of a state goes to one stretch a layer in the table of the recurrent states and to three in the convolution's: a piece of its own each. One copy with a stride through all layers is refused where
the table lies in several allocations, as on a card whose room was in pieces when it was mapped.

WHICH CONVERSATIONS. A change that somebody waits for carries what they go on with (:func:`note`): D has looked it up when their request came. One that nobody waits for carries the conversations that
were used last, the first of them whatever its length, more up to FLLIPER_PDFLIP_DIRECT_BACK_TOKENS; of each its last three states, because the next question may begin at the end of the last answer,
or of the last prompt, or before that.

NOBODY ASKS BY NAME. The next request of a conversation has another name. P knows it by its content: the key of its last page, which has the whole chain and the namespace in it, is what the item is
called, and a load of the tree that ends on a node with this key takes the rows and the state as they lie (:meth:`Taker.offer_node`). P's stages do not vote: each has layers of its own, takes the
same number of rows either way, and reads from the arena what did not come."""
from __future__ import annotations

import base64
import dataclasses
import functools
import zlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from flliper.srt.pdflip import direct_count
from flliper.srt.pdflip import direct_handover as DH

SWITCH = "FLLIPER_PDFLIP_DIRECT_BACK"
TOKENS = "FLLIPER_PDFLIP_DIRECT_BACK_TOKENS"
#: how many states of one conversation come along
STATES = 3
#: which requests' conversations are remembered from their look-up to the change
_NOTED = 64


def name_of(key: Any) -> str:
    """What a conversation is called here and in the log; the whole key is compared where it is taken."""
    return f"/{str(key)[:14]}"


# ---------------------------------------------------------------------------------------------------------------------------------------------------
# which conversations
# ---------------------------------------------------------------------------------------------------------------------------------------------------
def note(tree, rid: str, node) -> None:
    """The look-up for request ``rid`` ended on ``node``: the deepest one it could go on from with what lies on these cards."""
    noted = tree.__dict__.setdefault("_direct_back_noted", {})
    noted.pop(str(rid), None)
    noted[str(rid)] = node
    while len(noted) > _NOTED:
        noted.pop(next(iter(noted)))


def _kinds():
    from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType

    return ComponentType.FULL, ComponentType.MAMBA


def _chain(tree, node) -> List[Any]:
    out = []
    while node is not None and node is not tree.root_node:
        out.append(node)
        node = node.parent
    return out[::-1]


def _with_state(tree, node) -> List[Any]:
    """The nodes from ``node`` up that have a state on the card, the deepest first."""
    _full, mamba = _kinds()
    return [x for x in reversed(_chain(tree, node)) if x.component_data[mamba].value is not None]


def chosen(tree, rids: Sequence[str], more: int) -> Tuple[List[Any], List[Tuple[str, int, str]]]:
    """(the nodes on which the conversations end that go along, [(request, 0, why its does not)])."""
    noted, left, out = tree.__dict__.pop("_direct_back_noted", None) or {}, [], []
    if rids:
        for rid in rids:
            ends = [] if noted.get(str(rid)) is None else _with_state(tree, noted[str(rid)])
            if ends and not any(ends[0] is x for x in out):
                out.append(ends[0])
            elif not ends:
                left.append((str(rid), 0, "nothing of it lies on the cards" if str(rid) in noted else "not looked up"))
        return out, left
    _full, mamba = _kinds()
    used_last, seen, tokens = tree.lru_lists[mamba], set(), 0
    node = used_last.head.lru_next[used_last._pt]
    while node is not used_last.tail:
        if not any(node is x for x in out):
            new = [x for x in _chain(tree, node) if id(x) not in seen]
            n = sum(len(x.key) for x in new)
            if out and tokens + n > int(more):
                break
            if new:                                  # (the state of a conversation that goes along already, further up: it had its three)
                seen.update(id(x) for x in new)
                tokens += n
                out += [x for x in _with_state(tree, node)[:STATES] if not any(x is y for y in out)]
        node = node.lru_next[used_last._pt]
    return out, left


def lay(tree, nodes: Sequence[Any], left: List[Tuple[str, int, str]], mine=lambda _rows: None) -> Tuple[List[DH.Item], Optional[torch.Tensor], List[int]]:
    """(the conversations that end on these nodes, their rows in this pool in the order of the places, the slot of each one's state); what is not whole on the card is told to ``left``."""
    full, mamba = _kinds()
    items: List[DH.Item] = []
    rows: List[torch.Tensor] = []
    slots: List[int] = []
    seen: Dict[int, Tuple[int, int]] = {}
    at = 0
    for node in nodes:
        chain = _chain(tree, node)
        values, key, n = [x.component_data[full].value for x in chain], node.get_last_hash_value(), sum(len(x.key) for x in chain)
        if not key or any(v is None or int(v.numel()) != len(x.key) for x, v in zip(chain, values)):
            left.append((name_of(key), n, "its last page has no key" if not key else "its rows are not all on the cards"))
            continue
        path: List[Tuple[int, int]] = []
        for x, v in zip(chain, values):
            if id(x) not in seen:
                seen[id(x)] = (at, at + int(v.numel()))
                rows.append(v)
                at += int(v.numel())
            a, b = seen[id(x)]
            if path and path[-1][1] == a:
                path[-1] = (path[-1][0], b)
            else:
                path.append((a, b))
        items.append(DH.Item(name_of(key), n, str(key), path, DH.older_in_ram(tree, chain, mine)))
        slots.append(int(node.component_data[mamba].value.reshape(-1)[0]))
    return items, torch.cat([r.to(torch.int64).reshape(-1) for r in rows]) if items else None, slots


# ---------------------------------------------------------------------------------------------------------------------------------------------------
# the sheet
# ---------------------------------------------------------------------------------------------------------------------------------------------------
def pack_owners(owners: torch.Tensor) -> str:
    """Two bits a token."""
    x = owners.to(torch.uint8).cpu()
    if int(x.numel()) and int(x.max()) > 3:
        raise DH.Refused(f"{int(x.max()) + 1} ranks, and two bits for each token")
    x = torch.cat((x, x.new_zeros(-int(x.numel()) % 4))).view(-1, 4)
    return base64.b64encode(zlib.compress((x[:, 0] | x[:, 1] << 2 | x[:, 2] << 4 | x[:, 3] << 6).numpy().tobytes(), 1)).decode("ascii")


def unpack_owners(wire: str, n: int) -> torch.Tensor:
    if int(n) <= 0:
        return torch.empty(0, dtype=torch.uint8)
    x = torch.frombuffer(bytearray(zlib.decompress(base64.b64decode(wire))), dtype=torch.uint8)
    return torch.stack([x >> k & 3 for k in (0, 2, 4, 6)], 1).reshape(-1)[: int(n)]


@dataclasses.dataclass
class Sheet(DH.Sheet):
    """``givers``: every rank of D, by the card it is on ("stage", as on the way there); ``takers``: what every stage of P said of itself. The names it uses for the pieces are the same on both sides."""

    @functools.cached_property
    def owners(self) -> torch.Tensor:
        """The rank that held each token, of all that were packed."""
        got = unpack_owners(self.givers[0]["owners"], DH.places(self.givers[0]["items"]))
        if zlib.crc32(got.numpy().tobytes()) != int(self.givers[0]["crc"]):
            raise DH.Refused("which rank held which token did not come as it was sent")
        return got

    def count(self, stage: int, packed: bool = False) -> int:
        """How many of the tokens that come, or were packed, rank ``stage`` held."""
        return int(((self.owners if packed else self.owners[: self.rows]) == int(stage)).sum())

    def at(self, stage: int) -> int:
        """Where its rows begin among those that come."""
        return sum(self.count(x) for x in range(int(stage)))

    def owned(self, r: int, device) -> torch.Tensor:
        return torch.arange(self.rows)

    def state_runs(self, giver: Dict[str, Any], t: int) -> List[Tuple[str, int, int]]:
        """(table, first byte in a layer's row there, bytes) of the rank's part of a state of stage ``t``; the same in every layer."""
        return [(str(part), int(a), int(n)) for part, a, n in giver["runs"][int(t)]]

    def pieces(self, giver: Dict[str, Any], r: int, count: int = 0) -> List[Tuple[str, int]]:
        t, mine = self.takers[int(r)], self.count(giver["stage"])
        return [(name, size) for name, size in self._listed(giver, r, [f"{layer}.{x}" for layer in t["layers"] for x in ("k", "v")], mine, self.n) if size]

    def parcel(self, giver: Dict[str, Any], r: int, tables: Sequence[str], whole: int, states: bool) -> List[Tuple[str, int]]:
        return self._listed(giver, r, tables, whole, len(giver["items"]) if states else 0)

    def _listed(self, giver: Dict[str, Any], r: int, tables: Sequence[str], rows: int, states: int) -> List[Tuple[str, int]]:
        lo, hi = self.takers[int(r)]["gdn"]
        return [(f"kv.{t}", int(rows) * int(giver["cell"])) for t in tables] + \
            [(f"state.{i}.{e}.{layer}", n) for i in range(states) for e, (_part, _a, n) in enumerate(self.state_runs(giver, r)) for layer in range(int(hi) - int(lo))]


# ---------------------------------------------------------------------------------------------------------------------------------------------------
# group D gives
# ---------------------------------------------------------------------------------------------------------------------------------------------------
class Giver(DH.Giver):
    """One rank of D in one change, from the flush to the last byte on the lanes. ``owners``: the rank that holds each of the places, ``mine``: the rows of this rank's tables, in the order of the
    places it holds; ``asked``: the requests the front named."""

    def __init__(self, rank: int, items, rows, slots, left, store: DH.Store, owners: torch.Tensor, mine: torch.Tensor, ops=None, ran: int = 0, asked: Sequence[str] = ()):
        super().__init__(rank, items, rows, slots, left, store, ops, ran)
        self.owners, self.mine, self.asked = owners, mine, list(asked)
        self.crc = zlib.crc32(owners.numpy().tobytes()) if items else 0

    def _shares(self, takers: Sequence[Dict[str, Any]]) -> List[DH.Share]:
        at = {layer: i for i, layer in enumerate(self.store.layers)}
        want = [{at.get(int(x), -1) for x in t["layers"]} for t in takers]
        if sorted(x for w in want for x in w) != list(range(len(self.store.layers))):
            raise DH.Refused(f"the stages want the layers {[t['layers'] for t in takers]}, here are {self.store.layers}")
        self.runs = [self._runs_for(t) for t in takers]
        return [DH.Share(self.mine, w.__contains__, len(self.slots) * (int(t["gdn"][1]) - int(t["gdn"][0])) * sum(n for _p, _a, n in runs),
                         functools.partial(self._put_states, (int(t["gdn"][0]), int(t["gdn"][1])))) for t, w, runs in zip(takers, want, self.runs)]

    def _runs_for(self, taker: Dict[str, Any]) -> List[Tuple[str, int, int]]:
        """(table, first byte in the row of a layer there, bytes) of this rank's part of a layer, the recurrent state and the three parts of the convolution's."""
        lo, hi = (int(x) for x in taker["gdn"])
        here, there, runs = self.store.extents()[lo:hi], taker["ext"], set()
        if lo == hi and not there:                   # a stage without a state
            return []
        for mine, its in zip(here, there):
            at, run = 0, []
            for j, ((o, n), (off, ln)) in enumerate(zip(mine, its)):
                if not (off <= o and o + n <= off + ln):
                    raise DH.Refused(f"this rank's part [{o}, {o + n}) of a state is not in the stage's [{off}, {off + ln})")
                run.append(("t" if j == 0 else "c", int(at + o - off), int(n)))
                at = 0 if j == 0 else at + ln        # as DH.Giver._cuts_for: the convolution's three parts share a table
            runs.add(tuple(run))
        if len(here) != len(there) or len(here) != hi - lo or len(runs) != 1:
            raise DH.Refused("the layers of a state are not cut alike")
        return list(runs.pop())

    def _put_states(self, layers: Tuple[int, int], out: torch.Tensor) -> None:
        lo, hi = layers
        sizes = [int(n) for _off, n in self.store.extents()[lo]] if hi > lo else []
        at = 0
        for slot in self.slots:
            c = 0
            for j, n in enumerate(sizes):            # part by part, each through all layers: a piece on the lane is one part
                a = 0 if j == 0 else c
                part = self.store.state_of("t" if j == 0 else "c", slot)[lo:hi, a: a + n]
                out[at: at + (hi - lo) * n].view(hi - lo, n).copy_(part)
                at += (hi - lo) * n
                c = 0 if j == 0 else c + n

    def answer(self, free: int, line: int, weights: Dict[str, int], stays: Optional[Dict[str, int]] = None, tags: Sequence[str] = ()) -> Dict[str, Any]:
        """What this rank has packed, and what the front needs to count the room on its card, as in :meth:`flliper.srt.pdflip.direct_handover.Giver.answer`. ``tags``: the pieces of the weights this
        rank has for another card."""
        out = {"stage": self.stage, "cell": self.store.cell, "crc": self.crc, "items": [], "left": [list(x) for x in self.left], "why": self.why, "short": self.short, "own": [], "bytes": self.bytes,
               "free": int(free), "line": int(line), "gives": {str(t): int(n) for t, n in weights.items()}, "stays": None if stays is None else {str(t): int(n) for t, n in stays.items()},
               "tags": [str(t) for t in tags], "lay": [it.rid for it in self.items], "older": DH.older(self.items)}
        if self.why:
            return out
        out["items"] = [{"rid": it.rid, "n": it.n, "key": it.key, "path": [list(p) for p in it.path]} for it in self.items]
        if self.short or not self.parcels:
            return out
        out.update(runs=[[list(x) for x in runs] for runs in self.runs], own=[[self.ops.ipc_get_handle(p["ptr"]).hex(), p["bytes"], p["tables"]] for p in self.parcels.get(self.stage, ())])
        if self.stage == 0:
            out["owners"] = pack_owners(self.owners)
        return out

    def descs(self, sheet: Sheet, r: int) -> List[Any]:
        me, whole, at = sheet.givers[self.stage], int(self.mine.numel()), {}
        mine = self.parcels.get(r, [])
        for p in mine:
            ptr = int(p["ptr"])
            for name, size in sheet.parcel(me, r, p["tables"], whole, p is mine[-1]):
                at[name] = ptr
                ptr += size
        return [DH._flat(name, n, self.stage, r, src_ptr=at[name]) for name, n in sheet.pieces(me, r)]


def collect(tree, rank: int, store: DH.Store, order_of, owned_rows, rids: Sequence[str], more: int, ran: int = 0) -> Giver:
    """What goes along, noted before the tree is emptied. ``order_of()``: how D's rows have their owners (:class:`flliper.srt.pdflip.direct_handover.RowOrder`)."""
    from flliper.srt.pdflip.d_token_placement import class_of

    nodes, left = chosen(tree, rids, more)
    items, rows, slots = lay(tree, nodes, left, lambda rows: owned_rows(rows)[0])
    if not items:
        return Giver(rank, [], None, [], left, store, torch.empty(0, dtype=torch.uint8), torch.empty(0, dtype=torch.int64), ran=ran, asked=rids)
    order = order_of()
    owners = class_of(rows, order.mod, order.prefix).to(torch.uint8).cpu()
    mask, mine = owned_rows(rows)
    if mask is None or int(mask.sum()) != int((owners == int(rank)).sum()):
        raise DH.Refused("this rank does not hold the rows the owner vector gives it")
    return Giver(rank, items, rows, slots, left, store, owners, mine, ran=ran, asked=rids)


# ---------------------------------------------------------------------------------------------------------------------------------------------------
# group P takes
# ---------------------------------------------------------------------------------------------------------------------------------------------------
def say(stage: int, store: DH.Store, allocator, pages: DH.Pages, whole: int, slots: int, weights: Dict[str, int]) -> Dict[str, Any]:
    """What a stage of P says of itself when it goes to sleep, for the change that wakes it (:func:`flliper.srt.pdflip.direct_handover.say`)."""
    if pages.held():
        raise DH.Refused("the pool keeps rows over the sleep")
    if int(getattr(allocator, "page_size", 0) or 0) != 1:
        raise DH.Refused(f"pages of {getattr(allocator, 'page_size', None)} tokens")
    ext = store.extents()
    lo = int(ext[0][0][0]) // int(ext[0][0][1])      # every stage holds whole layers (DH.Giver._first_layer)
    return {"rank": int(stage), "layers": store.layers, "cell": store.cell, "ext": ext, "gdn": [lo, lo + len(ext)], "bufs": len(store.k) + len(store.v), "granule": pages.g,
            "small": pages.small(whole), "states": [pages.state_bytes(n) for n in range(1, int(slots) + 1)], "rows": int(allocator.size),
            "weights": {str(tag): int(n) for tag, n in weights.items() if int(n) > 0}}


class Taker(DH.Taker):
    """One stage of P in one change, from the first places mapped to the last conversation taken."""

    sheet: Sheet

    @functools.cached_property
    def _where(self) -> torch.Tensor:
        """The row each place's token lies in, counted from the first."""
        order = torch.argsort(self.sheet.owners[: self.sheet.rows].to(torch.int64), stable=True)
        out = torch.empty_like(order)
        out[order] = torch.arange(int(order.numel()))
        return out

    def _lies_at(self, place: torch.Tensor) -> torch.Tensor:
        return self._where.index_select(0, place)

    def find(self, rows_of, states_of, owned_rows) -> None:
        """The first rows of the one free list, the last slots of the other; every row is this stage's own."""
        self.owned_rows = lambda rows: (None, rows)
        self.rows = rows_of.free_pages[: self.sheet.rows]
        if int(self.rows.numel()) != self.sheet.rows or int(rows_of.page_size) != 1:
            raise DH.Refused(f"{int(self.rows.numel())} rows are free, in pages of {rows_of.page_size}, for {self.sheet.rows} tokens")
        self._where                                  # (what came of the owners is looked at before anything is mapped)
        self._one_behind_the_other(self.rows)
        self._last_slots(states_of)

    def _packed_rows(self, giver: Dict[str, Any]) -> int:
        return self.sheet.count(giver["stage"], packed=True)

    def descs(self, giver: Dict[str, Any]) -> List[Any]:
        listed = self.sheet.pieces(giver, self.rank)
        piece = functools.partial(DH._flat, src_rank=giver["stage"], dst_rank=self.rank)
        if self.store is None:
            return [piece(name, n) for name, n in listed]
        at = {layer: i for i, layer in enumerate(self.store.layers)}
        first = self.first + self.sheet.at(giver["stage"])
        slots, runs, out = self.state_slots or [0] * self.sheet.n, self.sheet.state_runs(giver, self.rank), []         # (a stage that has refused writes none of it)
        for name, n in listed:
            kind, a, b, *layer = name.split(".")
            if kind == "kv":
                table = (self.store.k if b == "k" else self.store.v)[at[int(a)]]
                out.append(piece(name, n, dst_ptr=int(table.data_ptr()) + first * self.store.cell))
                continue
            part, inside, _n = runs[int(b)]
            out.append(piece(name, n, dst_ptr=self.store.state_ptr(int(layer[0]), part, slots[int(a)]) + inside))
        return out

    def offer_node(self, rid: str, node, root, tokens: int, extra: Sequence[Any]) -> Optional[DH.Offer]:
        """By what the prefix is, not by who asks."""
        key = node.get_last_hash_value()
        return None if key is None else super().offer_node(name_of(key), node, root, tokens, extra)


class Count(direct_count.Count):
    """What came to a stage of P out of the host's RAM although it lay on one of D's cards."""

    def by(self, req, node) -> str:
        return name_of(node.get_last_hash_value())
