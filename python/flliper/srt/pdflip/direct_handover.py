# SPDX-License-Identifier: Apache-2.0
"""What lies on a card when a change begins and is needed on a card behind it goes from card to card: the K/V rows and the GDN states of the prompts that
group P has just read, to the ranks of group D (27B, prefill in three stages, decode in three ranks on the same three cards).

Before, all of it went through host RAM: P writes it to the L2 arena (it still does, that is the store), and an awake D read its part back from there.

ONE CHANGE, P -> D
1. NOTE. P knows the node a finished prompt ends on (:func:`note`). Before the flush that empties its tree it writes down the rows of the node's path and
   the slot of the state there (:func:`collect`). The flush gives both back; the rows it does not touch, the slots are spared when the states are zeroed.
2. PACK. Before the pool is unmapped P makes one parcel per rank of D (:meth:`Giver.pack`): the rows that rank will own, layer by layer, then its part of the
   states. A parcel is raw device memory of its own. The pool goes as before, and a process on the same card can open the parcel (CUDA IPC).
3. AGREE. The answer to that request carries what every stage has and what its card can give (:meth:`Giver.answer`). The front knows the order in which the
   pieces of the weights go, counts on every card how many conversations have room beside them, and hands the answers, with the smallest number, to both legs
   of the change (:func:`flliper.srt.pdflip.direct_sheet.sheet_of`): no rank decides for itself.
4. CARRY. The parcels are the first piece on the lanes of the weights (:meth:`Giver.send`, :mod:`flliper.srt.pdflip.bar1_lanes`). D maps only the places they
   go to: the rows at the beginning of its K/V tables and the last slots of its pool of states (:class:`Pages`), and takes them off (:class:`Taker`). The
   parcel of its own card it copies out of P's memory. All of it runs beside the weights: only a lane that carries both has an order.
5. TAKE. An awake D maps the rest of its pool and clears it around those places. They count as free and are given out last: the rows go to the END of the free
   list (:meth:`Taker.settle`), the slots stand there already. The load of such a conversation takes them as they are (:meth:`Taker.offer`) and copies nothing.

WHICH TOKEN GOES WHERE. A rank of D owns a token by the number of the row it lies in, and rows are handed out in the order of the free list. Behind a clear that
order is a pure function of four values (:class:`RowOrder`), so P works out for itself which tokens each rank will own.

ROOM. A parcel and the places it goes to together stay below what P's pool held on that card, and the pool is gone before D maps anything; the places are D's
own, so nothing is allocated for this and nothing is kept free. Where the parcels do not fit beside the pool, P packs table by table and unmaps each behind it.
The reserve that is set for a card stays free all the while; where not even one table fits beside it, the arena has the conversations. Both the parcels and the
places stand in the card's book for as long as they are neither in the weights' way nor out of it (:meth:`flliper.srt.managers.pdflip_memory_saver.VramCredit.hold`):
whoever takes anything else on this card in the change sees them.

NOTHING HERE CAN MAKE AN ANSWER WRONG. A conversation that does not come this way, or whose places somebody else was given in between, is read from the arena
as before; what that cost is counted (:attr:`Taker.count`) and named in the log.
"""
from __future__ import annotations

import bisect
import ctypes
import dataclasses
import functools
import logging
import math
import threading
import time
import zlib
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from flliper.srt.formhp_swallowed import note_poison
from flliper.srt.pdflip.direct_sheet import ROWS_GONE, STATE_GONE
from flliper.srt.pdflip.host_pause import ended, until

logger = logging.getLogger(__name__)

MARK = "PDFLIP-DIRECT"
SWITCH = "FLLIPER_PDFLIP_DIRECT_HANDOVER"
#: a check: what came is compared, row by row, with what the RAM holds of it (:meth:`Offer.compare`)
CHECK = "FLLIPER_PDFLIP_DIRECT_CHECK"
TAG = "kv_direct"
#: its place in a lane's order: in front of the first piece of the weights (which count from 0)
TURN = -1
_BIG = 8 << 20                   # an allocation of the pool's tag that is smaller is mapped whole with the first rows


class Refused(RuntimeError):
    """This change, or this conversation, cannot go directly; the arena has it."""


class NoRoom(Refused):
    """Not even the first of it fits beside what stays free on a card. The conversations are named all the same: as those that did not fit."""


# ---------------------------------------------------------------------------------------------------------------------------------------------------
# which rank of D owns which token
# ---------------------------------------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class RowOrder:
    """The order in which D's allocator hands out its rows behind a clear, and who owns each: the owner vector's modulus and prefix sums, the pool's size,
    the placement (:class:`flliper.srt.pdflip.d_token_placement.PlacementSpec` as JSON, None = by number)."""

    mod: int
    prefix: Tuple[int, ...]
    size: int
    spec: Optional[str]

    @classmethod
    def of(cls, allocator) -> "RowOrder":
        from flliper.srt.pdflip.d_token_placement import installed_prefix

        prefix = installed_prefix()
        if prefix is None or int(getattr(allocator, "page_size", 0) or 0) != 1:
            raise Refused(f"no owner vector ({prefix}) or pages of {getattr(allocator, 'page_size', None)} tokens")
        placement = getattr(allocator, "_owner_placement", None)
        return cls(int(prefix[-1]), tuple(int(x) for x in prefix), int(allocator.size), None if placement is None else placement.spec.to_json())

    def wire(self) -> List[Any]:
        return [self.mod, list(self.prefix), self.size, self.spec]

    @classmethod
    def from_wire(cls, w: Sequence[Any]) -> "RowOrder":
        return cls(int(w[0]), tuple(int(x) for x in w[1]), int(w[2]), None if w[3] is None else str(w[3]))

    def rows(self, device) -> torch.Tensor:
        """The free list behind a clear."""
        from flliper.srt.pdflip.d_token_placement import OwnerPlacement, PlacementSpec

        pages = torch.arange(1, self.size + 1, dtype=torch.int64, device=device)
        if self.spec is not None:
            pages, _ = OwnerPlacement(PlacementSpec.from_json(self.spec), prefix_fn=lambda: self.prefix).apply(pages, self.size)
        return pages

    def owners(self, device) -> torch.Tensor:
        """The owner of every place in that list, uint8 on the host; worked out once a process."""
        got = _OWNERS.get(self)
        if got is None:
            from flliper.srt.pdflip.d_token_placement import class_of

            got = _OWNERS[self] = class_of(self.rows(device), self.mod, self.prefix).to(torch.uint8).cpu()
        return got


_OWNERS: Dict[RowOrder, torch.Tensor] = {}


def forget(order: RowOrder) -> None:
    """The owners of an order that nobody has."""
    _OWNERS.pop(order, None)


# ---------------------------------------------------------------------------------------------------------------------------------------------------
# a group's own memory
# ---------------------------------------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class Store:
    """The K/V rows and GDN states of this process: the full-attention pool by GLOBAL layer, the pool of states, and which bytes of a whole state each of its
    layers holds (the arena's own layout, ``ArenaMambaPoolHost._layout``: per layer the recurrent state, then the three parts of the convolution's, which lie
    one behind the other in the pool's row)."""

    layers: List[int]
    k: List[torch.Tensor]
    v: List[torch.Tensor]
    states: Any                                   # MambaPool.mamba_cache
    layout: Dict[str, Any]

    @classmethod
    def of(cls, sched) -> "Store":
        from flliper.srt.pdflip.l15_bind import live_host_pools
        from flliper.srt.pdflip.l15_shadow import kv_pool_of

        pool = sched.tp_worker.model_runner.token_to_kv_pool
        ids = getattr(pool, "full_attention_layer_id_mapping", None)
        inner = kv_pool_of(pool)
        host = live_host_pools(sched.tree_cache)[1]
        layout = getattr(host, "_layout", None)
        states = getattr(getattr(sched.req_to_token_pool, "mamba_pool", None), "mamba_cache", None)
        if not ids or layout is None or states is None or len(states.conv) != 1:
            raise Refused("no hybrid pool with a bound arena of states")
        if not (states.temporal.is_contiguous() and states.conv[0].is_contiguous()):
            raise Refused("the states lie in another form than [layer, slot, ...]")
        order = sorted(ids, key=ids.get)
        return cls([int(x) for x in order], [inner.k_buffer[ids[x]] for x in order], [inner.v_buffer[ids[x]] for x in order], states, layout)

    @property
    def device(self) -> torch.device:
        return self.k[0].device

    @property
    def cell(self) -> int:
        """The bytes of one row of K (or V) of one layer."""
        sizes = {int(t[0].numel()) * int(t.element_size()) for t in (*self.k, *self.v)}
        if len(sizes) != 1:
            raise Refused(f"rows of different sizes {sorted(sizes)}")
        return sizes.pop()

    def extents(self) -> List[List[Tuple[int, int]]]:
        """Per layer its four (offset, bytes) in the whole state."""
        return [[tuple(self.layout["t_ext"][l]), *(tuple(e) for e in self.layout["c_ext"][l])] for l in range(int(self.layout["L"]))]

    def state_table(self, part: str) -> Tuple[torch.Tensor, int]:
        """The recurrent states ("t") or the convolution's ("c") of all layers and slots, and the bytes of one."""
        t = self.states.temporal if part == "t" else self.states.conv[0]
        return t, int(t[0, 0].numel()) * int(t.element_size())

    def state_ptr(self, layer: int, part: str, slot: int) -> int:
        t, row = self.state_table(part)
        return int(t.data_ptr()) + (int(layer) * int(t.shape[1]) + int(slot)) * row

    def state_of(self, part: str, slot: int) -> torch.Tensor:
        """The state in ``slot`` as [layer, byte], a view."""
        t = self.state_table(part)[0][:, int(slot)]
        return t.view(t.shape[0], -1).view(torch.uint8)


def tensor_at(ptr: int, nbytes: int, device: torch.device) -> torch.Tensor:
    """Memory torch does not own, as bytes."""
    if device.type == "cpu":
        return torch.frombuffer((ctypes.c_char * int(nbytes)).from_address(int(ptr)), dtype=torch.uint8)
    from flliper.srt.layers.moe.formhp_v100_peer import device_tensor

    return device_tensor(int(ptr), int(nbytes), device)


#: How far a row that was computed twice may be off, against how far the row of the next token is from it. Two computations of one row part at a rounding and drift apart: a number of BF16 is rounded by up to 2^-9
#: of itself, 0.11 % on average, twice in each of up to 64 layers and otherwise in either computation: sqrt(2 * 2 * 64) * 0.11 % = 1.8 % in the last layer if no layer makes it larger. A row in a wrong place is as
#: far off as the next one, that is the measure. A quarter of it is 14 times the one and a fourth of the other.
AS_FAR = 0.25


def ranges(mask: torch.Tensor) -> List[Tuple[int, int]]:
    """Where it says yes, as [first, end)."""
    none = torch.zeros(1, dtype=torch.int8)
    edge = torch.diff(mask.cpu().to(torch.int8), prepend=none, append=none)
    return list(zip((edge == 1).nonzero(as_tuple=True)[0].tolist(), (edge == -1).nonzero(as_tuple=True)[0].tolist()))


def older_in_ram(tree, chain: Sequence[Any], mine: Callable[[torch.Tensor], Any] = lambda _rows: None) -> List[Tuple[int, int]]:
    """Of which tokens of this prefix the RAM has an earlier computation than the one on this card: a complete page is never written again, and a prompt that is read from the deepest state on computes the rows behind
    it a second time. Both are right, and they are rounded differently. The check alone asks (:data:`CHECK`). ``mine(rows)``: which of them are this rank's, None for all: the page of a token that another rank
    holds is complete, too."""
    from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType
    from flliper.srt.pdflip import change_switches
    from flliper.srt.pdflip.l15_bind import live_host_pools

    ram_kv = live_host_pools(tree)[0] if change_switches.on(CHECK, False) else None
    if not hasattr(ram_kv, "older_than_mine"):
        return []
    out = []
    for x in chain:
        kv = x.component_data[ComponentType.FULL]
        whole = getattr(kv, "host_value", None)
        older = torch.zeros(len(x.key), dtype=torch.bool) if whole is None or int(whole.numel()) != len(x.key) else ram_kv.older_than_mine(whole)
        its = mine(kv.value) if bool(older.any()) else None
        out.append(older if its is None else older & its.cpu())
    return ranges(torch.cat(out)) if out else []


def _bytes(rows: torch.Tensor) -> torch.Tensor:
    """[row, byte], on the host."""
    return rows.cpu().reshape(int(rows.shape[0]), -1).contiguous().view(torch.uint8)


def _wide(t: torch.Tensor) -> torch.Tensor:
    """Rows as elements of 16 bytes: a card picks rows element by element."""
    t = t.view(t.shape[0], -1).view(torch.uint8)
    return t.view(torch.complex128) if int(t.shape[1]) % 16 == 0 and int(t.data_ptr()) % 16 == 0 else t


# ---------------------------------------------------------------------------------------------------------------------------------------------------
# the sheet: what the change carries, the same for both groups
# ---------------------------------------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class Sheet:
    """What the front hands to both legs. ``givers``: every stage's answer; ``takers``: what every rank of D said of itself when it went to sleep;
    ``n``: how many of the conversations come this way (every card has room for them)."""

    givers: List[Dict[str, Any]]
    takers: List[Dict[str, Any]]
    n: int
    #: per card the place, in the order of the weights' pieces, behind which its parcels go onto its lanes; empty, or -1: in front of all of them
    behind: Sequence[int] = ()

    def older(self, rid: str, n: int) -> torch.Tensor:
        """Which of the first ``n`` tokens of this conversation the RAM has as they were computed earlier (:func:`older_in_ram`), by what any of the givers says."""
        out = torch.zeros(int(n), dtype=torch.bool)
        for a, b in (x for g in self.givers for x in (g.get("older") or {}).get(str(rid), ())):
            out[int(a): int(b)] = True
        return out

    def comes_behind(self, stage: int) -> int:
        return int(self.behind[int(stage)]) if self.behind else -1

    def turn(self, stage: int) -> float:
        """The parcels' place in the order of the lanes from this card (the weights' pieces count from 0)."""
        at = self.comes_behind(stage)
        return TURN if at < 0 else at + 0.5

    @property
    def items(self) -> List[Dict[str, Any]]:
        return self.givers[0]["items"][: self.n]

    @property
    def rows(self) -> int:
        return places(self.items)

    def order(self) -> RowOrder:
        return RowOrder.from_wire(self.takers[0]["order"])

    def owned(self, r: int, device) -> torch.Tensor:
        """The places of the list that rank ``r`` owns, of those the sheet fills."""
        return (self.order().owners(device)[: self.rows] == int(r)).nonzero(as_tuple=True)[0]

    def state_pieces(self, giver: Dict[str, Any], r: int, n: int) -> List[Tuple[Tuple[int, int, str], int]]:
        """((conversation, layer, part), bytes) of rank ``r``'s share of the first ``n`` conversations' states in this stage, as they lie in a parcel."""
        lo, hi = giver["gdn"]
        parts = [(layer, part, size) for layer in range(lo, hi) for part, size in
                 (("t", int(self.takers[r]["ext"][layer][0][1])), ("c", sum(int(ln) for _off, ln in self.takers[r]["ext"][layer][1:])))]
        return [((i, layer, part), size) for i in range(n) for layer, part, size in parts]

    def pieces(self, giver: Dict[str, Any], r: int, count: int) -> List[Tuple[str, int]]:
        """(name, bytes) of what goes from this stage to rank ``r``, in the order it goes; ``count`` = the rows ``r`` owns."""
        out = [(f"kv.{layer}.{x}", count * int(giver["cell"])) for layer in giver["layers"] for x in ("k", "v")]
        out += [(state_name(*k), size) for k, size in self.state_pieces(giver, r, self.n)]
        return [(name, size) for name, size in out if size]

    def parcel(self, giver: Dict[str, Any], r: int, tables: Sequence[str], whole: int, states: bool) -> List[Tuple[str, int]]:
        """(name, bytes) of all that lies in one parcel, one behind the other: rows of ``tables`` ("12.k"), the states behind the last ones; ``whole`` = the rows of
        rank ``r`` among ALL conversations' that were packed."""
        out = [(f"kv.{t}", whole * int(giver["cell"])) for t in tables]
        return out + ([(state_name(*k), size) for k, size in self.state_pieces(giver, r, len(giver["items"]))] if states else [])


def state_name(i: int, layer: int, part: str) -> str:
    return f"state.{i}.{layer}.{part}"


def places(items: Sequence[Dict[str, Any]]) -> int:
    """How many places of the list these conversations fill."""
    return max([0, *(int(b) for it in items for _a, b in it["path"])])


def sheet_from(wire: Optional[Dict[str, Any]]) -> Optional[Sheet]:
    """The sheet of a change in either direction (the way back: pdflip/direct_back.py)."""
    if not wire:
        return None
    if wire.get("back"):
        from flliper.srt.pdflip import direct_back

        return direct_back.Sheet(list(wire["givers"]), list(wire["takers"]), int(wire["n"]), list(wire.get("behind") or ()))
    return Sheet(list(wire["givers"]), list(wire["takers"]), int(wire["n"]), list(wire.get("behind") or ()))


# ---------------------------------------------------------------------------------------------------------------------------------------------------
# group P: note, collect, pack, send
# ---------------------------------------------------------------------------------------------------------------------------------------------------
def note(tree, rid: str, node, tokens: int) -> None:
    """A finished prompt ends on ``node``, ``tokens`` deep, with a state there."""
    noted = tree.__dict__.setdefault("_direct_noted", {})
    noted.pop(str(rid), None)
    noted[str(rid)] = (node, int(tokens))
    while len(noted) > 64:
        noted.pop(next(iter(noted)))


@dataclasses.dataclass
class Item:
    rid: str
    n: int                                        # tokens up to the state
    key: str                                      # the page key of the last one: the whole chain, and the namespace, is in it
    path: List[Tuple[int, int]]                   # its tokens as ranges of the places the change fills; the beginning may be an earlier conversation's
    older: Sequence[Tuple[int, int]] = ()         # which of its tokens the RAM has as they were computed earlier (older_in_ram)


def collect(tree, rids: Sequence[str]) -> Tuple[List[Item], Optional[torch.Tensor], List[int], List[Tuple[str, int, str]]]:
    """(conversations, their rows in this pool in the order of the places, the slot of each one's state, [(rid, tokens, why not)]). Asked before the tree is
    emptied; a prefix two of them share is handed over once."""
    from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType

    noted = tree.__dict__.pop("_direct_noted", None) or {}
    items: List[Item] = []
    left: List[Tuple[str, int, str]] = []
    rows, slots, seen = [], [], {}
    at = 0
    for rid in rids:
        got = noted.get(str(rid))
        if got is None:
            left.append((str(rid), 0, "not noted"))
            continue
        node, n = got
        state = node.component_data[ComponentType.MAMBA].value
        chain, x = [], node
        while x is not None and x is not tree.root_node:
            chain.append(x)
            x = x.parent
        chain.reverse()
        values = [c.component_data[ComponentType.FULL].value for c in chain]
        key = node.get_last_hash_value() if chain else None
        if not chain or any(v is None for v in values) or sum(int(v.numel()) for v in values) != n:
            left.append((str(rid), int(n), ROWS_GONE))
            continue
        if state is None:
            left.append((str(rid), int(n), STATE_GONE))
            continue
        if not key:
            left.append((str(rid), int(n), "its last page has no key"))
            continue
        path: List[Tuple[int, int]] = []
        for c, v in zip(chain, values):
            if id(c) not in seen:
                seen[id(c)] = (at, at + int(v.numel()))
                rows.append(v)
                at += int(v.numel())
            a, b = seen[id(c)]
            if path and path[-1][1] == a:
                path[-1] = (path[-1][0], b)
            else:
                path.append((a, b))
        items.append(Item(str(rid), int(n), str(key), path, older_in_ram(tree, chain)))
        slots.append(int(state.reshape(-1)[0]))
    return items, torch.cat([r.to(torch.int64) for r in rows]) if items else None, slots, left


def older(items: Sequence[Item]) -> Dict[str, List[List[int]]]:
    """For the answer: every stage's own, it is no part of what they have to name alike."""
    return {it.rid: [list(x) for x in it.older] for it in items if it.older}


def walk(mine: Dict[str, int], its: Dict[str, int]) -> int:
    """What a card has to have free for the weights alone, in whatever order the pieces go: a piece is mapped for D (``its``) when P has given up all of the
    ones before it (``mine``) and holds the rest."""
    more = {tag: max(0, int(n) - int(mine.get(tag, 0))) for tag, n in its.items()}
    return max((sum(more.values()) - more[tag] + int(n) for tag, n in its.items()), default=0)


def _flat(name: str, nbytes: int, src_rank: int, dst_rank: int, **ptr) -> Any:
    from flliper.srt.pdflip.weight_exchange import FLAT, XchgDesc

    return XchgDesc(tag=TAG, src_rank=int(src_rank), dst_rank=int(dst_rank), param_name=name, kind=FLAT, nbytes=int(nbytes), rows=1, run_bytes=int(nbytes),
                    spitch=0, dpitch=0, **ptr)


@dataclasses.dataclass
class Share:
    """What one rank of the other group gets of what lies here."""

    pick: torch.Tensor                            # rows of this pool, in the order that rank has them
    tables: Callable[[int], bool]                 # of which K/V tables, by their number here
    states: int                                   # the bytes of its part of all states
    put: Callable[[torch.Tensor], None]           # puts that part into so many bytes


class Giver:
    """One stage of P in one change, from the flush to the last byte on the lanes."""

    def __init__(self, stage: int, items: List[Item], rows, slots: List[int], left, store: Store, ops=None, ran: int = 0):
        self.stage, self.items, self.rows, self.slots, self.left = int(stage), items, rows, slots, left
        self.store, self.ops, self.device, self.ran = store, ops, store.device, ran       # ran: the group's passes when this was noted
        self.parcels: Dict[int, List[Dict[str, Any]]] = {}   # rank of D -> [{"ptr", "bytes", "tables"}], the states behind the last ones
        self.why, self.short, self.pack_ms, self.rounds = "", "", 0.0, 0      # short: there is no room for it here
        self.least: Optional[int] = None             # of the room there was for the parcels, what was left when most of them stood beside the pool
        self.booked: Optional[Any] = None            # their bytes in the card's book, from before the first one until the last one is gone
        self.over: Dict[int, threading.Event] = {}   # rank of D -> its lane has carried the parcel, or never will
        self.turns: Dict[int, threading.Event] = {}  # rank of D -> what goes over its lane before the parcel is through; without one, nothing does
        self.cut: List[torch.Tensor] = []            # the pool's tables whose pages went one by one

    # -- before the pool goes ---------------------------------------------------------------------------------------------------------------------
    def pack(self, takers: Sequence[Dict[str, Any]], room: Callable[[int], int], unmap: Callable[[List[torch.Tensor]], None],
             more: Callable[[], None] = lambda: None, book: Callable[[int], Any] = lambda n: None) -> None:
        """Every rank's parcel. ``room(need)``: the bytes this may take on the card beside the pool, asked anew before every round, which needs ``need`` of them at
        least. What does not fit into them is packed table by table, each unmapped (``unmap``) as soon as all ranks' rows of it lie in their parcels; before
        that, ``more()`` gives back whatever else goes in this change. Where not even one table fits then: :class:`NoRoom`. ``book(n)``: the bytes of all of
        them, before the first one."""
        t0 = time.perf_counter()
        self.takers = list(takers)
        if not self.items:
            return
        if any(int(t["cell"]) != self.store.cell for t in takers):
            raise Refused(f"rows of {self.store.cell} bytes here, of {[t['cell'] for t in takers]} there")
        shares, cell, layers = self._shares(self.takers), self.store.cell, range(len(self.store.layers))
        per_table = max(sum(int(s.pick.numel()) for s in shares if s.tables(l)) for l in layers) * cell
        extra, ends = sum(s.states for s in shares), len(takers) * int(takers[self.stage]["granule"])      # ends: a parcel takes whole pages
        todo = [(l, x) for l in layers for x in ("k", "v")]
        behind = bool(extra)                         # the states are still to come
        self.booked = book(len(todo) * per_table + extra)
        if room(0) - ends < len(todo) * per_table + extra:
            more()
        while todo or behind:
            left = room(ends + (per_table if todo else extra)) - ends
            fits = min(len(todo), max(0, left) // per_table)
            last = fits == len(todo) and left - fits * per_table >= extra
            if not fits and not last:
                raise NoRoom(f"{per_table if todo else extra} bytes do not fit beside what stays free on this card ({left} are left)")
            now, todo, behind = todo[:fits], todo[fits:], behind and not last
            for r, share in enumerate(shares):
                its = [t for t in now if share.tables(t[0])]
                size = len(its) * int(share.pick.numel()) * cell + (share.states if last else 0)
                if size:
                    self._parcel(r, size, its, share.pick, share.put if last else None)
            self.rounds += 1
            left = room(0)
            self.least = left if self.least is None else min(self.least, left)
            if todo or behind:
                self._sync()
                gone = [self._table(l, x) for l, x in now]
                self.cut += gone
                unmap(gone)
        self._sync()
        if self.booked is not None:
            self.booked.live()
        self.pack_ms = (time.perf_counter() - t0) * 1000.0

    def _shares(self, takers: Sequence[Dict[str, Any]]) -> List[Share]:
        """A rank of D gets the rows it will own, of every table here, and its part of every layer of the states."""
        order = RowOrder.from_wire(takers[0]["order"])
        n = int(self.rows.numel())
        if n > order.size:
            raise Refused(f"{n} tokens for a pool of {order.size}")
        owners = order.owners(self.device)[:n]
        self.crc = zlib.crc32(owners.numpy().tobytes())
        self.lo = self._first_layer()
        out = []
        for r, taker in enumerate(takers):
            cuts, mine = self._cuts_for(taker), (owners == r).nonzero(as_tuple=True)[0]
            out.append(Share(self.rows.index_select(0, mine.to(self.rows.device)), lambda _l: True,
                             len(self.slots) * len(self.store.extents()) * sum(b - a for _part, a, b in cuts), functools.partial(self._put_states, cuts)))
        return out

    def _put_states(self, cuts: List[Tuple[str, int, int]], out: torch.Tensor) -> None:
        box = out.view(len(self.slots), len(self.store.extents()), -1)
        for i, slot in enumerate(self.slots):
            c = 0
            for part, a, b in cuts:
                box[i, :, c: c + b - a].copy_(self.store.state_of(part, slot)[:, a:b])
                c += b - a

    def _table(self, l: int, x: str) -> torch.Tensor:
        return (self.store.k if x == "k" else self.store.v)[l]

    def _first_layer(self) -> int:
        """Which layer of the whole state this stage's first one is: every stage holds whole layers."""
        off, ln = self.store.extents()[0][0]
        return int(off) // int(ln)

    def _cuts_for(self, taker: Dict[str, Any]) -> List[Tuple[str, int, int]]:
        """(table, from, to): which bytes of a layer's state here are the rank's, in the order it holds them; the same in every layer."""
        here = self.store.extents()
        there = taker["ext"][self.lo: self.lo + len(here)]
        cuts = set()
        for mine, its in zip(here, there):
            at, cut = 0, []
            for j, ((off, ln), (o, n)) in enumerate(zip(mine, its)):
                if not (off <= o and o + n <= off + ln):
                    raise Refused(f"a rank's part [{o}, {o + n}) of a state is not in the stage's [{off}, {off + ln})")
                cut.append(("t" if j == 0 else "c", at + o - off, at + o - off + n))
                at = 0 if j == 0 else at + ln        # the recurrent state is a table of its own, the convolution's three parts share one
            cuts.add(tuple(cut))
        if len(there) != len(here) or len(cuts) != 1:
            raise Refused("the layers of a state are not cut alike")
        return list(cuts.pop())

    def _parcel(self, r: int, size: int, tables: Sequence[Tuple[int, str]], pick: torch.Tensor, put: Optional[Callable[[torch.Tensor], None]]) -> None:
        cell = self.store.cell
        ptr = int(self.ops.raw_malloc(int(self.device.index or 0), int(size)))
        self.parcels.setdefault(r, []).append({"ptr": ptr, "bytes": int(size), "tables": [f"{self.store.layers[l]}.{x}" for l, x in tables]})
        out, at, count = tensor_at(ptr, size, self.device), 0, int(pick.numel())
        if count:
            for l, x in tables:
                src = _wide(self._table(l, x))
                dst = out[at: at + count * cell].view(count, cell)
                torch.index_select(src, 0, pick.to(src.device), out=dst.view(src.dtype))
                at += count * cell
        if put is not None:
            put(out[at:])

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()

    # -- the answer -------------------------------------------------------------------------------------------------------------------------------
    def answer(self, free: int, line: int, weights: Dict[str, int], stays: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
        """What this stage has, and what the front needs to count the room on its card (:func:`flliper.srt.pdflip.direct_sheet.lacks`): ``free`` = the card's free bytes with the pool gone and the
        parcels standing, ``line`` = what of them stays free, ``weights`` = the pieces P holds of them here, ``stays`` = what of each stays on this card, None where that is not known yet;
        ``want`` = the most that the places of the first conversation may take of the rank on this card, those of the first two, and so on."""
        base = {"stage": self.stage, "layers": self.store.layers, "cell": self.store.cell, "crc": 0, "gdn": [0, 0], "own": [], "bytes": 0, "items": [], "left": [list(x) for x in self.left],
                "why": self.why, "short": self.short, "free": int(free), "line": int(line), "gives": {str(t): int(n) for t, n in weights.items()},
                "stays": None if stays is None else {str(t): int(n) for t, n in stays.items()}, "want": [], "older": older(self.items)}
        items = [{"rid": it.rid, "n": it.n, "key": it.key, "path": [list(p) for p in it.path]} for it in self.items]
        if self.short:
            return {**base, "crc": self.crc, "items": items}
        if self.why or not self.parcels:
            return base
        its = self.takers[self.stage]
        owners = RowOrder.from_wire(its["order"]).owners(self.device)
        want = []
        for n in range(1, 1 + min(len(items), *(len(t["states"]) for t in self.takers))):
            rows = int((owners[: places(items[:n])] == self.stage).sum())
            want.append(int(its["bufs"]) * ((rows + 1) * self.store.cell + int(its["granule"])) + int(its["small"]) + int(its["states"][n - 1]))
        own = [[self.ops.ipc_get_handle(p["ptr"]).hex(), p["bytes"], p["tables"]] for p in self.parcels.get(self.stage, ())]
        return {**base, "crc": self.crc, "gdn": [self.lo, self.lo + len(self.store.extents())], "own": own, "want": want, "bytes": self.bytes, "items": items}

    @property
    def bytes(self) -> int:
        return sum(p["bytes"] for ps in self.parcels.values() for p in ps)

    # -- on the lanes -----------------------------------------------------------------------------------------------------------------------------
    def descs(self, sheet: Sheet, r: int) -> List[Any]:
        """The pieces for rank ``r`` with their addresses in the parcels. A parcel holds every conversation, the change may carry fewer: the rows of the
        first ones lie at the beginning of each layer's."""
        me = sheet.givers[self.stage]
        whole = int((sheet.order().owners(self.device)[: places(me["items"])] == int(r)).sum())
        at: Dict[str, int] = {}
        mine = self.parcels.get(r, [])
        for p in mine:
            ptr = int(p["ptr"])
            for name, size in sheet.parcel(me, r, p["tables"], whole, p is mine[-1]):
                at[name] = ptr
                ptr += size
        return [_flat(name, n, self.stage, r, src_ptr=at[name]) for name, n in sheet.pieces(me, r, int(sheet.owned(r, self.device).numel()))]

    def send(self, sheet: Sheet, carry: Callable[..., None], own_done: Callable[[], bool], turn_s: float = 20.0) -> Dict[str, Any]:
        """Every parcel on its lane at once; -> the numbers for the log. ``carry(stage, rank, pieces, failed)`` runs one lane and leaves it clean whatever
        happens, ``own_done()`` waits until the rank on this card has done with its own, which it says whatever became of it. What goes wrong is said here and
        heard there: the parcels go, the change goes on, and the arena has the conversations. Only a parcel somebody may still read stays, and that is raised. A parcel whose turn on its lane does not
        come within ``turn_s`` does not go."""
        t0 = time.perf_counter()
        why: List[str] = []

        def failed(text: str) -> None:
            why.append(text)
            logger.error("%s ERROR stage %d: %s", MARK, self.stage, text)

        def one(r: int) -> None:
            turn = self.turns.get(r)
            came = turn is None or until(turn.wait, turn_s, f"{MARK} stage {self.stage}: the parcel for rank {r}, for its turn on the lane")

            def pieces() -> List[Any]:
                if not came:
                    raise Refused(f"its turn on the lane, behind a piece of the weights, has not come within {turn_s:.0f} s")
                return self.descs(sheet, r)
            try:
                carry(self.stage, r, pieces, failed)
            finally:
                self.over.setdefault(r, threading.Event()).set()              # the weights behind it on this lane go on

        threads = [threading.Thread(target=one, args=(r,), name=f"pdflip-direct-give-{r}", daemon=True) for r in range(len(sheet.takers)) if r != self.stage]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if not own_done():
            raise RuntimeError(f"{MARK}: rank {self.stage} did not say that it has done with its parcel")
        gone = self.free()
        return {"ms": (time.perf_counter() - t0) * 1000.0, "bytes": gone, "why": why}

    def free(self) -> int:
        """The parcels go; -> their bytes."""
        n = 0
        for ps in self.parcels.values():
            for p in ps:
                self.ops.raw_free(p["ptr"])
                n += int(p["bytes"])
        self.parcels, self.rows = {}, None
        if self.booked is not None:
            self.booked()
            self.booked = None
        return n


# ---------------------------------------------------------------------------------------------------------------------------------------------------
# group D: say, map, take off, settle, offer
# ---------------------------------------------------------------------------------------------------------------------------------------------------
def reach(t: torch.Tensor) -> Tuple[int, int]:
    """[first byte, end) of what a tensor can touch, however it is strided."""
    at = int(t.data_ptr())
    return at, at + (sum((int(n) - 1) * int(s) for n, s in zip(t.shape, t.stride())) + 1) * int(t.element_size())


def stretches(d) -> List[Tuple[int, int]]:
    """[first byte, end) of every stretch of memory a piece is written to: one, or one a row."""
    return [(int(d.dst_ptr) + k * int(d.dpitch), int(d.dst_ptr) + k * int(d.dpitch) + int(d.run_bytes)) for k in range(int(d.rows))]


class Pages:
    """The pool's memory, mapped in two steps: first the pages of the places a change fills, behind it the rest. ``tables``: its K/V tables, filled from their
    beginning; ``states``: (table, bytes of one row) of [layer, slot, ...], filled in their last slots; ``others``: what else of the tag is large and not
    needed yet, by the name of where it was found. ``spans``: :class:`flliper.srt.pdflip.d_seat_vram.TmsSpans`. No memory may be named by two of them: each
    has another part of it mapped, and the last word would be the only one. Two looks at the same bytes, both among ``others``, are one table (the windows of
    the convolution are a view of theirs for each draft, memory_pool.MambaPool); bytes shared in part, or with a table that is filled, are refused.

    A small table has no allocation of its own: torch puts it with others into one block of 20 MiB. On the cards of group P that hold few layers the
    convolutions' inputs lie so, 13 and 9 MiB behind the table that says which row a request's token is in. Such a block is nobody's to cut: it is mapped
    whole in the first step, as everything small is, and goes with the tag when the group sleeps."""

    def __init__(self, spans, tables: Sequence[torch.Tensor], states: Sequence[Tuple[torch.Tensor, int]], others: Dict[str, Sequence[torch.Tensor]], granule: int):
        self.spans, self.g = spans, int(granule)
        self.shared: List[Tuple[int, int]] = []  # [first byte, end) of each table that has no allocation of its own
        self.tables = [(int(t.data_ptr()), int(t[0].numel()) * int(t.element_size())) for t in tables if self._own(t)]
        self.states = [(int(t.data_ptr()), int(t.shape[0]), int(t.shape[1]), int(row)) for t, row in states if self._own(t)]
        self.others: List[int] = []
        self.sizes: Dict[int, int] = {}          # and their bytes
        named: List[Tuple[int, int, str]] = []
        for whose, found in (("the K/V rows", tables), ("the states", [t for t, _row in states]), *others.items()):
            for at, end in dict.fromkeys(reach(t) for t in found):
                twin = next((x for x in named if at < x[1] and x[0] < end), None)
                if twin is None:
                    named.append((at, end, whose))
                    if whose in others:
                        self.others.append(at)
                        self.sizes[at] = end - at
                elif twin[:2] != (at, end) or whose not in others or twin[2] not in others:
                    raise Refused(f"one memory is named twice, as part of {twin[2]} and of {whose}" + ("" if twin[:2] == (at, end) else
                                  f", {min(end, twin[1]) - max(at, twin[0])} bytes of {end - at} and {twin[1] - twin[0]}"))
        self.cut: Dict[int, int] = {}            # base -> the allocation's bytes, for each one that is not mapped whole
        self.first: Dict[int, List[Tuple[int, int]]] = {}      # base -> what the first step maps of it

    def _own(self, t: torch.Tensor) -> bool:
        """Whether this table can be mapped in parts, which takes an allocation of its own; one that has none is noted as :attr:`shared`."""
        at, end = reach(t)
        info = self.spans.info(at)
        if info is None or int(info.size) >= end - at + self.g:
            self.shared.append((at, end))
            return False
        return True

    def _info(self, ptr: int):
        info = self.spans.info(ptr)
        if info is None:
            raise Refused("a table of the pool is no allocation of its own")
        return info

    def large(self) -> List[int]:
        """Of ``others`` what is worth leaving out."""
        known = [(ptr, self.spans.info(ptr)) for ptr in self.others]
        return [ptr for ptr, info in known if info is not None and int(info.size) >= _BIG and self._alone(ptr, int(info.size))]

    def _alone(self, ptr: int, size: int) -> bool:
        """Whether this allocation holds nothing but ``others``: a block of 20 MiB may have two or three of them, and one that has something else is not to be cut."""
        return size - sum(n for at, n in self.sizes.items() if ptr <= at < ptr + size) < self.g

    def of_rows(self, size: int, row: int, rows: int) -> List[Tuple[int, int]]:
        return [(0, min(int(size), max(1, -(-int(rows) * row // self.g)) * self.g))]

    def of_slots(self, size: int, layers: int, slots: int, row: int, first: int, end: int) -> List[Tuple[int, int]]:
        """The pages under slots [first, end) of every layer, as ranges one behind the other."""
        out: List[Tuple[int, int]] = []
        for layer in range(layers):
            a = (layer * slots + first) * row // self.g * self.g
            b = min(int(size), -(-(layer * slots + end) * row // self.g) * self.g)
            if out and a <= out[-1][1]:
                out[-1] = (out[-1][0], b)
            else:
                out.append((a, b))
        return out

    def state_bytes(self, n: int) -> int:
        """The bytes under the last ``n`` slots, of the tables that are mapped in parts."""
        return sum(b - a for ptr, layers, slots, row in self.states for a, b in self.of_slots(self._info(ptr).size, layers, slots, row, slots - n, slots))

    def held(self) -> int:
        """The bytes of the tables that are mapped now: of a pool asleep, the rows it keeps over its sleep."""
        return sum(int(self._info(ptr).mapped) for ptr, *_ in (*self.tables, *self.states))

    def small(self, whole: int) -> int:
        """What is mapped in the first step whatever comes: all of the tag's bytes (``whole``) that no table holds, and a page of everything large."""
        held = [ptr for ptr, *_ in (*self.tables, *self.states)] + self.large()
        return max(0, int(whole) - sum(int(self._info(ptr).size) for ptr in held)) + len(self.large()) * self.g

    def plan(self, rows: int, n: int, spare: Callable[[int], int] = lambda need: 0) -> int:
        """What the next resume of the tag maps: the first ``rows`` rows, the last ``n`` slots, everything small; -> the bytes of the tables among it.
        ``spare(need)``: so many bytes more than these ``need`` may go at once. The tables of the states are mapped whole then, and what else is large, as far as
        they fit: a table that is mapped in pieces is unmapped in pieces when the group sleeps, and one of the states has two a layer (96 of them cost a 3080
        some 50 ms of every change, the whole pool in one piece a table 45)."""
        want = {ptr: self.of_rows(self._info(ptr).size, row, rows) for ptr, row in self.tables}
        want.update({ptr: self.of_slots(self._info(ptr).size, layers, slots, row, slots - n, slots) for ptr, layers, slots, row in self.states})
        want.update({ptr: [(0, self.g)] for ptr in self.large()})
        need = sum(b - a for ranges in want.values() for a, b in ranges)
        room = int(spare(need))
        for ptr in [*(ptr for ptr, *_ in self.states), *self.large()]:
            size = int(self._info(ptr).size)
            more = size - sum(b - a for a, b in want[ptr])
            if more <= room:
                want[ptr], room, need = [(0, size)], room - more, need + more
        for ptr, ranges in want.items():
            info = self._info(ptr)
            if info.active or int(info.mapped):
                raise Refused("a table of the pool is mapped already")
            if ranges != [(0, int(info.size))]:
                rc = self.spans.set_spans(ptr, ranges, now=False)
                if rc:
                    raise Refused(f"the pool's pages cannot be planned (rc {rc})")
                self.cut[ptr] = int(info.size)
        self.first = want
        return need

    def pieces(self) -> Tuple[int, int, int]:
        """(in how many pieces the tables of the first step lie when all of them are mapped, how many tables these are, how many of them are of the states and cut)"""
        n = 0
        for ptr, ranges in self.first.items():
            at = 0
            for a, b in ranges:
                n += 1 + (a > at)
                at = b
            n += at < int(self._info(ptr).size)
        return n, len(self.first), sum(ptr in self.cut for ptr, *_ in self.states)

    def behind(self, pieces: Sequence[Any], probe: Callable[[int], Tuple[int, int, int]]) -> int:
        """Every byte of every place in ``pieces`` has a page behind it. Three looks that complete each other: the saver has mapped as many bytes of every table
        as were planned, the place lies inside what was planned, and the driver knows the address, asked once a page (``probe``:
        weight_exchange_transport.dst_pointer_probe), however many places lie on it: twelve states of a conversation are thousands of places on some hundred
        pages, and every question gives the interpreter away once. The first two both go by the plan (:attr:`first`): a saver that has mapped as many pages as
        were planned, but others, is seen by the driver alone. -> how many pages were asked for."""
        for ptr, ranges in self.first.items():
            have, planned = int(self._info(ptr).mapped), sum(b - a for a, b in ranges)
            if have != planned:
                raise Refused(f"{have} bytes of a table are mapped, not the {planned} that were planned")
        known, bases = set(), sorted(self.first)
        for d in pieces:
            for at, end in stretches(d):
                base = 0
                if not any(a <= at and end <= b for a, b in self.shared):              # (these are mapped whole, and the driver says below whether they are)
                    base = bases[bisect.bisect_right(bases, at) - 1]
                    if not any(a <= at - base and end - base <= b for a, b in self.first[base]):
                        raise Refused(f"{d.param_name}: its {d.nbytes} bytes do not lie inside what was planned")
                for x in (*range(at, end, self.g), end - 1):
                    page = base, (x - base) // self.g
                    if page not in known:
                        if int(probe(x)[1]) != 2:
                            raise Refused(f"{d.param_name}: {d.nbytes} bytes, and the driver knows no page behind byte {x - int(d.dst_ptr)}")
                        known.add(page)
        return len(known)

    def missing(self) -> int:
        """The bytes :meth:`rest` maps."""
        return sum(size - int(self._info(ptr).mapped) for ptr, size in self.cut.items())

    def whole(self) -> None:
        """Nothing is filled after all: what is asleep is mapped whole by the next resume, what is mapped in part already waits for :meth:`rest`."""
        for ptr in [ptr for ptr in self.cut if not self._info(ptr).active]:
            self.spans.set_spans(ptr, [], now=False)
            del self.cut[ptr]

    def rest(self) -> str:
        """Everything that is not mapped yet; "" or why not."""
        for ptr in list(self.cut):
            rc = self.spans.set_spans(ptr, [], now=True)
            if rc:
                return f"rc {rc} with {self.missing() >> 20} MiB of the pool to go"
            del self.cut[ptr]
        return ""


def say(rank: int, store: Store, allocator, pages: Pages, whole: int, slots: int, weights: Dict[str, int]) -> Dict[str, Any]:
    """What a rank of D says of itself when it goes to sleep. ``whole``: the bytes of the pool's tag, ``slots``: how many states its pool gives out,
    ``weights``: the bytes of each of its pieces. Asked with the pool unmapped."""
    if pages.held():
        raise Refused("the pool keeps rows over the sleep")
    return {"rank": int(rank), "order": RowOrder.of(allocator).wire(), "layers": store.layers, "cell": store.cell, "ext": store.extents(),
            "bufs": len(store.k) + len(store.v), "granule": pages.g, "small": pages.small(whole), "states": [pages.state_bytes(n) for n in range(1, int(slots) + 1)],
            "weights": {str(tag): int(n) for tag, n in weights.items() if int(n) > 0}}


def said_way(src: int, dst: int, nbytes: int, seconds: float, way: str) -> None:
    logger.info("%s way card %d -> card %d: %.1f MB in %.1f ms, %.1f GB/s, %s", MARK, src, dst, nbytes / 1e6, seconds * 1e3, nbytes / 1e9 / max(seconds, 1e-9), way)


def one_state(extra: Sequence[Any]) -> bool:
    """What a load of the tree asks for beside its rows (``mamba_component``): the node's state, which has no slot yet, and the request's own, which has, both
    from one slot of the host."""
    if not extra or any(x.host_indices is None or int(x.host_indices.numel()) != 1 for x in extra):
        return False
    first, *own = extra
    return first.device_indices is None and all(
        x.name == first.name and int(x.host_indices) == int(first.host_indices) and x.device_indices is not None and int(x.device_indices.numel()) == 1 for x in own)


class Taker:
    """One rank of D in one change, from the first places mapped to the last conversation taken."""

    def __init__(self, rank: int, sheet: Sheet, store: Optional[Store] = None, ops=None, log=logger.info):
        """Nothing in here can go wrong: a rank that cannot go on refuses, takes the bytes off its lanes all the same and votes with the others, and all of that is a
        taker's. ``store`` None (:meth:`have`): it cannot say where anything goes."""
        self.rank, self.sheet, self.log = int(rank), sheet, log
        self.have(store, ops)
        self.why = ""
        self.settled = False
        self.placed = threading.Event()                       # not while the first step is under way: the pool is nobody else's then
        self.placed.set()
        self.pages: Optional[Pages] = None
        self.pieces: Dict[int, List[Any]] = {}                # stage -> its pieces with the places they go to
        self.threads: List[threading.Thread] = []
        self.first = 0                                        # its first row
        self.rows: Optional[torch.Tensor] = None              # the row of the pool each place stands for
        self.state_slots: List[int] = []                      # one slot of the pool of states per conversation
        self.owned_rows: Optional[Callable] = None            # which of a list of rows are this rank's, and where they lie in its tables
        self.rows_of = self.states_of = None                  # the two allocators, and their tables of what was given out since
        self.drawn: Tuple[Optional[torch.Tensor], Optional[torch.Tensor]] = (None, None)
        self.t0 = time.perf_counter()
        #: tokens that came directly / that the arena had to give although they lay on a card
        self.count = {"direct": 0, "arena": 0}
        self.open = {it["rid"]: i for i, it in enumerate(sheet.items)}

    def have(self, store: Optional[Store], ops) -> None:
        self.store, self.ops = store, ops
        self.device = torch.device("cpu") if store is None else store.device

    @functools.cached_property
    def owned(self) -> torch.Tensor:
        """The places of the list this rank owns."""
        return self.sheet.owned(self.rank, self.device)

    @property
    def keep(self) -> int:
        """The rows of this rank's tables that must not be zeroed: up to the last one filled."""
        return 0 if self.why or not int(self.owned.numel()) else self.first + int(self.owned.numel())

    # -- asleep -----------------------------------------------------------------------------------------------------------------------------------
    def find(self, rows_of, states_of, owned_rows: Callable[[torch.Tensor], Tuple[Optional[torch.Tensor], torch.Tensor]]) -> None:
        """Where it goes: the first rows of the one free list, the last slots of the other. This rank must own the rows P has worked out for it, and its own
        must lie one behind the other."""
        n, self.owned_rows = self.sheet.rows, owned_rows
        giver = self.sheet.givers[0]
        if zlib.crc32(self.sheet.order().owners(self.device)[: places(giver["items"])].numpy().tobytes()) != int(giver["crc"]):
            raise Refused("the two groups do not work out the same owners")
        self.rows = rows_of.free_pages[:n]
        mask, rows = owned_rows(self.rows)
        if int(self.rows.numel()) != n or mask is None or not torch.equal(mask.nonzero(as_tuple=True)[0].cpu(), self.owned):
            raise Refused("this rank does not own the rows P has packed for it")
        self._one_behind_the_other(rows)
        self._last_slots(states_of)

    def _one_behind_the_other(self, rows: torch.Tensor) -> None:
        """``rows`` of this rank's own tables: what comes for them comes in one piece a table."""
        if int(rows.numel()):
            self.first = int(rows[0])
            if not torch.equal(rows.cpu(), torch.arange(self.first, self.first + int(rows.numel()))):
                raise Refused("this rank's rows do not lie one behind the other")

    def _last_slots(self, states_of) -> None:
        last = [int(x) for x in states_of.free_slots[-self.sheet.n:].tolist()]
        slots = self.store.state_table("t")[0].shape[1]
        if last != list(range(slots - self.sheet.n, slots)):
            raise Refused(f"the pool of states gives out {last} last, not its last {self.sheet.n} of {slots - 1}")
        self.state_slots = last

    def places(self, probe) -> int:
        """Where every piece goes, looked at before the first one comes: each place has its pages. -> how many were asked for."""
        self.pieces = {int(g["stage"]): self.descs(g) for g in self.sheet.givers}
        if probe is None:
            raise Refused("nobody can say whether the places have their pages")
        return self.pages.behind([d for ds in self.pieces.values() for d in ds], probe)

    def descs(self, giver: Dict[str, Any]) -> List[Any]:
        """The pieces of one stage with the places they go to; without them where the rank has no store to name one of."""
        if self.store is None:
            return [_flat(name, n, giver["stage"], self.rank) for name, n in self.sheet.pieces(giver, self.rank, int(self.owned.numel()))]
        at = {layer: i for i, layer in enumerate(self.store.layers)}
        dst = {f"kv.{layer}.{x}": int(tab[at[layer]].data_ptr()) + self.first * self.store.cell
               for layer in giver["layers"] for x, tab in (("k", self.store.k), ("v", self.store.v))}
        slots = self.state_slots or [0] * self.sheet.n        # a rank that has refused writes none of it
        dst.update({state_name(i, layer, part): self.store.state_ptr(layer, part, slots[i])
                    for (i, layer, part), _size in self.sheet.state_pieces(giver, self.rank, self.sheet.n)})
        return [_flat(name, n, giver["stage"], self.rank, dst_ptr=dst[name]) for name, n in self.sheet.pieces(giver, self.rank, int(self.owned.numel()))]

    def names(self) -> set:
        return {name for g in self.sheet.givers for name, _n in self.sheet.pieces(g, self.rank, int(self.owned.numel()))}

    def failed(self, why: str, trace: bool = False) -> None:
        """Said when it happens; the group hears it at the kv resume (direct_legs.agreed) and leaves these rows to the arena."""
        logger.error("%s ERROR rank %d: %s", MARK, self.rank, why, exc_info=trace)
        self.refuse(why)

    def start(self, carry: Callable[..., None], own_done: Callable[[], None], places: Optional[Callable[[], None]] = None) -> None:
        """``places()``, which maps the pages the pieces go to and looks at them, then every lane at once, all of it beside whatever the caller does. A rank that
        has refused, before or in there, takes the bytes off all the same (the lanes are the weights' too) and writes none of them; what goes wrong on a lane is
        :meth:`failed`, and leaves it clean."""
        def one(giver: Dict[str, Any]) -> None:
            s = int(giver["stage"])
            if s != self.rank:
                carry(s, self.rank, lambda: self.pieces.get(s) or self.descs(giver), self.failed)
                return
            try:
                if not self.why:
                    t0 = time.perf_counter()
                    n, spent = self._own(giver)
                    said_way(s, self.rank, n, time.perf_counter() - t0, "on the card, CUDA IPC: opened in {:.1f} ms, copied in {:.1f}, closed in {:.1f}".format(*spent))
            except Exception as exc:  # noqa: BLE001 -- the arena has it
                note_poison(f"{MARK} rank {self.rank}, the parcel on this card", exc)
                self.failed(f"the parcel on this card: {type(exc).__name__}: {exc}")
            finally:
                own_done()                                # whatever became of it, nobody here reads it any more

        def run() -> None:
            try:
                if places is not None and not self.why:
                    places()
            except Exception as exc:  # noqa: BLE001 -- the arena has it
                note_poison(f"{MARK} rank {self.rank}, the places", exc)
                self.failed(f"{type(exc).__name__}: {exc}")
            finally:
                self.placed.set()
            lanes = [threading.Thread(target=one, args=(g,), name=f"pdflip-direct-take-{g['stage']}", daemon=True) for g in self.sheet.givers]
            for t in lanes:
                t.start()
            for t in lanes:
                t.join()

        self.placed.clear()
        self.threads = [threading.Thread(target=run, name="pdflip-direct-take", daemon=True)]
        self.threads[0].start()

    def _packed_rows(self, giver: Dict[str, Any]) -> int:
        """How many rows a table has in the parcel for this rank: of all conversations that were packed, not only of those that come."""
        return int((self.sheet.order().owners(self.device)[: places(giver["items"])] == self.rank).sum())

    def _own(self, giver: Dict[str, Any]) -> Tuple[int, List[float]]:
        """The parcel of this card: P's memory, opened here. -> (the bytes copied, the ms for opening, copying and closing it)."""
        whole = self._packed_rows(giver)
        want = {d.param_name: d for d in self.pieces.get(int(giver["stage"])) or self.descs(giver)}
        dev = int(self.device.index or 0)
        self.ops.set_device(dev)
        stream = self.ops.create_stream(dev)
        opened: List[int] = []
        t, ms = time.perf_counter(), [0.0, 0.0, 0.0]
        try:
            for k, (handle, _size, tables) in enumerate(giver["own"]):
                t1 = time.perf_counter()
                at = int(self.ops.ipc_open_handle(bytes.fromhex(handle)))
                ms[0] += (time.perf_counter() - t1) * 1e3
                opened.append(at)
                for name, size in self.sheet.parcel(giver, self.rank, tables, whole, k == len(giver["own"]) - 1):
                    if name in want:
                        d = want[name]
                        self.ops.memcpy_async(int(d.dst_ptr), at, int(d.nbytes), stream)
                    at += size
        finally:
            self.ops.synchronize(stream)                  # behind a failure too: what was issued before it still reads the parcel
            t2 = time.perf_counter()
            for ptr in opened:
                self.ops.ipc_close_handle(ptr)
            ms[1:] = [(t2 - t) * 1e3 - ms[0], (time.perf_counter() - t2) * 1e3]
            self.ops.destroy_stream(stream)
        return sum(int(d.nbytes) for d in want.values()), ms

    def join(self, budget_s: float = 180.0) -> float:
        """Until every byte is there, or is known not to come; -> the ms waited. Neither after ``budget_s``: ``TimeoutError``, and somebody still writes into the pool."""
        t0 = time.perf_counter()
        if not until(ended(*self.threads), budget_s, f"{MARK} rank {self.rank}: the pool, for what comes from card to card"):
            raise TimeoutError(f"{MARK} rank {self.rank}: what comes from card to card is not through after {time.perf_counter() - t0:.0f} s, and is still written into the pool")
        self.threads = []
        return (time.perf_counter() - t0) * 1000.0

    def refuse(self, why: str) -> None:
        """Nothing of this change is taken; the arena has it."""
        self.why = self.why or str(why)
        self.state_slots = []

    # -- awake ------------------------------------------------------------------------------------------------------------------------------------
    def settle(self, rows_of, states_of) -> int:
        """Behind the clear: these rows are given out last, and both allocators note from here on what they give out. -> the rows of this rank's tables that
        must not be zeroed."""
        if self.why:
            return 0
        n = self.sheet.rows
        if not torch.equal(rows_of.free_pages[:n], self.rows) or states_of.free_slots[-self.sheet.n:].tolist() != self.state_slots:
            self.refuse("a free list came back in another order")
            return 0
        for t in (*self.store.k, *self.store.v):
            t[: self.first].zero_()
        self.rows_of, self.states_of = rows_of, states_of
        self.drawn = rows_of.put_last(self.rows), states_of.watch(self.sheet.n)
        return self.keep

    def offer(self, rid: str, end: int, tokens: int, key: Optional[str]) -> Optional["Offer"]:
        """The places of tokens [end - tokens, end) and of the state of conversation ``rid``, if nobody was ever given them; None: the arena has them."""
        i = self.open.get(str(rid))
        if i is None:
            return None
        it, why = self.sheet.items[i], self.why
        if not why and (int(end) != int(it["n"]) or str(key) != it["key"]):
            why = f"asked for {end} tokens with key {str(key)[:12]}, brought were {it['n']} with {it['key'][:12]}"
        if not why and not self._watched():
            why = "the pools were cleared in between"
        if not why:
            place = torch.cat([torch.arange(a, b) for a, b in it["path"]])[int(end) - int(tokens): int(end)]
            rows = self.rows.index_select(0, self._lies_at(place).to(self.rows.device))
            slot = torch.tensor([self.state_slots[i]], dtype=torch.int64, device=self.states_of.drawn.device)
            if bool(self.rows_of.drawn.index_select(0, rows).any()):
                why = "some of its rows were given out in between"
            elif bool(self.states_of.drawn.index_select(0, slot).any()):
                why = "the slot of its state was given out in between"
        if why:
            self.lost(rid, tokens, why)
            return None
        return Offer(self, str(rid), rows, slot, int(end), self.sheet.older(it["rid"], int(end))[int(end) - int(tokens):])

    def _lies_at(self, place: torch.Tensor) -> torch.Tensor:
        """Which of :attr:`rows` the tokens of these places lie in."""
        return place

    def offer_node(self, rid: str, node, root, tokens: int, extra: Sequence[Any]) -> Optional["Offer"]:
        """:meth:`offer` for a load of the tree: ``tokens`` of the prefix that ends on ``node`` are missing on the card, ``extra`` = what is loaded with them."""
        if str(rid) not in self.open:
            return None
        if not one_state(extra):
            self.lost(rid, tokens, "the load asks for something else than its rows and one state")
            return None
        # (an error in here is the rank's end: caught on one rank alone, it would load the conversation into other rows than the others, and nobody would notice)
        end, x = 0, node
        while x is not None and x is not root:
            end += len(x.key)
            x = x.parent
        return self.offer(rid, end, tokens, node.get_last_hash_value())

    def lost(self, rid: str, tokens: int, why: str) -> None:
        self.count["arena"] += int(tokens)
        logger.error("%s ERROR rank %d: %s: %d tokens and a state come out of the host's RAM although they lay on a card: %s", MARK, self.rank, rid, tokens, why)
        self._closed(rid)

    def _closed(self, rid: str) -> None:
        self.open.pop(str(rid), None)
        if not self.open:
            self._unwatch()

    def _watched(self) -> bool:
        return self.rows_of is not None and self.rows_of.drawn is self.drawn[0] is not None and self.states_of.drawn is self.drawn[1] is not None

    def _unwatch(self) -> None:
        if self._watched():
            self.rows_of.drawn = self.states_of.drawn = None

    def over(self) -> str:
        """The phase is over: what it was, for the log."""
        left = ", ".join(self.open)
        self.open = {}
        self._unwatch()
        return (f"{self.count['direct']} tokens taken as they lay on the card, {self.count['arena']} from the arena"
                + (f"; nobody asked for {left}" if left else "") + (f"; not taken at all: {self.why}" if self.why else ""))


@dataclasses.dataclass
class Offer:
    """One conversation's rows, in the order of the text, and its state's slot: filled, and still free."""

    taker: Taker
    rid: str
    rows: torch.Tensor
    slot: torch.Tensor
    end: int                                      # tokens up to the state
    older: torch.Tensor                           # which of the rows the RAM has as they were computed earlier (older_in_ram)

    def claim(self) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Both leave their free lists; None: the arena has them after all."""
        t = self.taker
        if not t.states_of.claim_free_slots(self.slot):
            t.lost(self.rid, int(self.rows.numel()), f"slot {self.slot.tolist()} was never given out and is not free")
            return None
        rows = t.rows_of.withdraw(self.rows) if int(self.rows.numel()) else self.rows
        t.count["direct"] += int(rows.numel())
        t.log("%s rank %d: %s: %d tokens and the state behind them taken as they lie on the card", MARK, t.rank, self.rid, int(rows.numel()))
        t._closed(self.rid)
        return rows, self.slot

    # -- the check --------------------------------------------------------------------------------------------------------------------------------
    def compare(self, there: torch.Tensor, card: torch.Tensor, ram_kv, ram_states, state_row: int) -> bool:
        """What came against what the RAM holds of it, said for every conversation. It only reads: both stay as they are, and the group goes on with what came. ``there`` and ``card``: this rank's rows of it in the RAM and
        here, in the order of the text; ``ram_kv`` and ``ram_states``: the pools of the RAM, ``state_row``: the state's row in the second.

        A row that was computed once was copied and nothing else: it is the same to the bit. A row of which the RAM has an earlier computation (:attr:`older`) may be rounded otherwise, and no more (:data:`AS_FAR`)."""
        t, n = self.taker, int(self.rows.numel())
        mask = t.owned_rows(self.rows)[0] if n else None
        at = torch.arange(n) if mask is None else mask.cpu().nonzero(as_tuple=True)[0]
        if not int(there.numel()) == int(card.numel()) == int(at.numel()):
            raise ValueError(f"{there.numel()} rows of the RAM and {card.numel()} of the card for {at.numel()} tokens")
        twice, at = self.older.index_select(0, at), at + self.end - n
        wrong, near = [], []                         # what is not as it has to be; per table with rows that were rounded otherwise: (how far the farthest is off, its token, how far the next one is)
        for i, layer in enumerate(t.store.layers):
            for x, table in (("K", t.store.k[i]), ("V", t.store.v[i])):
                other = [torch.empty(0, dtype=torch.int64)]
                for j in range(0, int(at.numel()), 4096):
                    a, b = _bytes(table.index_select(0, card[j: j + 4096])), _bytes(ram_kv.cells(there[j: j + 4096], i, x))
                    if not torch.equal(a, b):
                        other.append((a != b).any(1).nonzero(as_tuple=True)[0] + j)
                other = torch.cat(other)
                if not int(other.numel()):
                    continue
                off, step = self._how_far(table, card, lambda rows: ram_kv.cells(there[rows], i, x), other)
                again = twice[other]
                far = ~again | (off > AS_FAR * step)
                if bool(far.any()):
                    tokens = at[other[far]].tolist()
                    wrong.append(f"{x}{layer} tokens {tokens[0]} to {tokens[-1]} ({len(tokens)} rows, {int((~again).sum())} of them computed once; up to {float(off[far].max()):.2%} off, the next token's row is {float(step):.0%} off)")
                else:
                    k = int(off.argmax())
                    near.append((float(off[k]), int(at[other[k]]), f"{x}{layer}", float(step), int(other.numel())))
        slot = int(self.slot[0])
        for part, name in (("t", "recurrent"), ("c", "convolution")):
            a, b = t.store.state_of(part, slot).cpu(), ram_states.state_of(part, state_row)
            bad = (a != b).any(1).nonzero(as_tuple=True)[0].tolist() if a.shape == b.shape else [*range(int(a.shape[0]))]
            wrong += [f"{name} {x}" for x in bad]
        parts = 2 * len(t.store.layers) * bool(n) + sum(int(t.store.state_table(part)[0].shape[0]) for part in "tc")
        both, again, rounded = (MARK, t.rank, self.rid, n, parts), at[twice], ""
        if int(again.numel()):
            rounded = f"; {int(again.numel())} of its rows, tokens {int(again[0])} to {int(again[-1])}, were computed twice"
            if near:
                off, token, table, step, _k = max(near)
                rounded += f": rounded otherwise in {len(near)} of {2 * len(t.store.layers)} tables, up to {max(x[4] for x in near)} rows of one, at most {off:.2%} off ({table} token {token}), where the next token's row is {step:.0%} off"
            elif not wrong:
                rounded += ": all the same"
        if wrong:
            logger.error("%s CHECK ERROR rank %d: %s: %d tokens, of %d tables and states %d are not the RAM's: %s%s", *both, len(wrong), "; ".join(wrong[:12]), rounded)
            return False
        logger.info("%s CHECK rank %d: %s: %d tokens, all %d tables and states are the RAM's%s", *both, rounded)
        return True

    def _how_far(self, table: torch.Tensor, card: torch.Tensor, ram: Callable[[torch.Tensor], torch.Tensor], rows: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """(for each of these rows how far the card's is from the RAM's, for all of them how far the RAM's row of the next token is), both against the size of the RAM's row."""
        last = int(card.numel()) - 1
        a, b, c = (x.reshape(int(rows.numel()), -1).to(torch.float32) for x in (table.index_select(0, card[rows.to(card.device)]).cpu(), ram(rows), ram(torch.where(rows < last, rows + 1, rows - 1).clamp_min(0))))
        size = b.norm(dim=1).clamp_min(torch.finfo(torch.float32).tiny)
        off = torch.nan_to_num((a - b).norm(dim=1) / size, nan=math.inf, posinf=math.inf)
        return off, (torch.nan_to_num((c - b).norm(dim=1) / size, nan=0.0, posinf=0.0).median() if last else torch.ones(()))
