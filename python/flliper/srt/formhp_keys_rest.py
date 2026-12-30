# SPDX-License-Identifier: Apache-2.0
"""FORMHP-KEYS-REST: the index keys of a conversation that rests leave the card, and are back before anybody reads them.

A sparse-attention layer of Mistral Large 5 reads, for every token it computes, one key of every token before it. Its K and V stream from host RAM; the keys of every slot stay on the card (formhp_kv_index_vmm), 1.5 GiB for a
full pool of a million tokens -- also those of conversations nobody computes at the moment. They need no memory there meanwhile: experts do.

WHERE A KEY IS does not change. The search reads the slots' rows of one buffer a layer, at addresses that stand in the recorded rounds. Only the memory behind the rows comes and goes, in units of
:data:`formhp_kv_index_vmm.UNIT_ROWS` rows in every layer. Its bytes are copied to host RAM first and back afterwards, as they are.

WHO MAY REST. A unit whose every row belongs to a node of the prefix tree that nobody holds, or to nobody. Whoever reads rows of the tree holds its nodes (a request, the disk tier, the prompt pass on other cards): without that
they could be evicted under him today already. So no list of readers is kept here: :meth:`KeysRest.look` takes what is not locked, and :meth:`KeysRest.locked` sees every lock. The free ids of such a unit are out of
circulation while it rests (:meth:`KeysRest.supply` brings them back when the pool runs short), so nobody writes there either.

WHEN. As soon as another conversation computes, not before: the last one keeps its keys, and a single conversation never waits for them. What is still being written to disk is held, and rests when that has ended.

BACK. A request that waits is asked for its prefix in front of its admission (:meth:`KeysRest.admission`). If the card has room, its keys are there before the pass is built, some 6 ms a 100 000 tokens; if experts have it, the
lend gives it back first (``IndexArena.off_wanted``) and the request waits for that alone, if somebody is being answered meanwhile: what his answer may still take stays free (:meth:`KeysRest._room_for`). The card adds up every row of a unit before it leaves (:meth:`KeysRest._sums`) and again behind the copy back. If the sums differ it
is said, the unit is copied once more, and if that does not help its nodes leave the tree: their text is computed anew.

THE MEMORY GOES only behind an event on every stream that computes for the server (``fence``): the last round of the conversation has read its rows then. A load of a slot behind a request's end, whose value the search throws
away, is not made any more (kernels.ops.attention.dsa_index_score).

Third-party projects: none does this. Basalt v0.10.0 (MIT) keeps the index keys of its one sequence on the card (src/core/kv_pool.cpp); vLLM and SGLang swap whole requests to host RAM and give them other slots when they
return, which the rows' fixed addresses rule out. The reservation, its ledger and the lend are this tree's."""

from __future__ import annotations

import contextlib
import logging
import math
import os
import threading
import time
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

import torch

from flliper.srt import formhp_kv_index_vmm as _kiv
from flliper.srt import formhp_vram_rest as _rest
from flliper.srt.formhp_seat_pages import OwnersPart, unused_back
from flliper.srt.mem_cache import home_stream as _home
from flliper.srt.mem_cache.allocator.base import LISTENER_ROLE_CAP_FILTER, mark_listener, note_drawn

logger = logging.getLogger(__name__)
MARK = "FORMHP-KEYS-REST"
ENV = "FLLIPER_FORMHP_KEYS_REST"
MIB = float(1 << 20)
#: while this file exists nothing goes to rest and what rests comes back: with and without can be compared in one start
HOLD_ENV, HOLD_DEFAULT = "FLLIPER_FORMHP_KEYS_REST_HOLD", "/var/lib/htsglang/evidence/keys-rest.hold"
#: below this the card is near its end: room is asked of the lend first (formhp_seat_pages.NEAR_MIB)
NEAR_MIB = 400.0
#: between two looks beside running requests
LOOK_S = 0.25
#: so long a request waits for the lend; then its keys take the free room there is, but for what the answers under way may still take .. (The lend looks once a round, some 0.1 s; a give-back took 0.05 to 0.6 s from its
#: launch to its end, and the request asks again in the next round: 0.8.)
HOLD_S = 1.0
#: .. and from here on that as well: nobody waits for ever because of a line
MOST_S = 3.0
#: a way back of so many MiB is always in the log, with what was free in front of it and behind it
SAY_MIB = 200.0
#: so long between two times that the pool, short of rows, has experts leave at once and waits for them
ASK_S = 1.0
#: so often the log says how often a pass was taken back and the owner's part was used, and how much: both are 0 on a server that keeps nothing free, or something is not booked
TALLY_S = 60.0
#: so long others may pass a request that waits for its keys (ours; the images' line has the same rule with the same figure)
PASS_S = 60.0


def on() -> bool:
    """``FLLIPER_FORMHP_KEYS_REST`` (default ON; 0/false/off/no: every key of a live slot stays on the card)."""
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def _torn(exc: BaseException) -> bool:
    """The cards' tables disagree (asking the lend for room can end so): the server has to end, nobody here goes on."""
    from flliper.srt.formhp_scheduler_hooks import tables_torn

    return tables_torn(exc)


class Unit:
    """A unit at rest: ``live`` of its rows belong to the tree, ``free`` ids are out of circulation; ``block`` = its bytes [layers, rows, width] in host RAM, ``sums`` = what the card made of them before they left."""

    __slots__ = ("live", "free", "block", "sums")

    def __init__(self, live: int, free: int):
        self.live, self.free = int(live), int(free)
        self.block = self.sums = None


class Lane:
    """A stream of its own for one direction, and the place its sums are made in."""

    def __init__(self, dev: torch.device, words: int):
        self.stream = torch.cuda.Stream(dev) if dev.type == "cuda" else None
        self.work = torch.empty(int(words), dtype=torch.int32, device=dev)

    def on(self) -> Any:
        return contextlib.nullcontext() if self.stream is None else torch.cuda.stream(self.stream)

    def settle(self) -> None:
        if self.stream is not None:
            self.stream.synchronize()


class Job:
    def __init__(self, units: List[int], fence: Any):
        self.units, self.fence = units, fence
        self.cancel, self.gone, self.exc, self.bytes = False, False, None, 0
        self.done_ev, self.t0, self.ms = threading.Event(), time.perf_counter(), 0.0


class KeysRest:
    """The scheduler thread's side; a thread of its own copies out and gives back. ``bufs`` = the keys, a buffer a layer [rows, width]."""

    def __init__(self, tree: Any, alloc: Any, arena: Any, bufs: Sequence[torch.Tensor], *, fence: Optional[Callable[[], Any]] = None, free_mib: Optional[Callable[[], Optional[float]]] = None,
                 lent: Optional[Callable[[], int]] = None, clock: Callable[[], float] = time.monotonic, submit: Optional[Callable[[Callable[[], None]], Any]] = None,
                 make_room: Optional[Callable[[float], Any]] = None, reserve: Callable[[], float] = lambda: 0.0,
                 level_mib: Callable[[], float] = lambda: 1.0, giving: Callable[[], bool] = lambda: False, others: Callable[[], bool] = lambda: False,
                 needs: Callable[[], Optional[float]] = lambda: None):
        self.needs = needs                                  # MiB the answers under way may still take; None = not known: NEAR_MIB
        self.tree, self.alloc, self.arena, self.bufs = tree, alloc, arena, list(bufs)
        self.fence, self.free_mib, self.lent, self.clock = fence or (lambda: None), free_mib or (lambda: None), lent or (lambda: 0), clock
        self.dev = self.bufs[0].device
        words = arena.unit_rows * arena.width // 4
        self.out, self.back = Lane(self.dev, words), Lane(self.dev, words)       # (the thread's way out, the scheduler's way back: neither waits for the other)
        #: an odd factor a word: no single word of a layer can change without its sum
        self.factor = (torch.randint(-2 ** 31, 2 ** 31 - 1, (words,), dtype=torch.int32, generator=torch.Generator().manual_seed(1228)) | 1).to(self.dev)
        self._submit, self.make_room = submit, make_room or (lambda mib: None)
        self.owner = OwnersPart(reserve, lambda: self.lent(), level_mib, giving, lambda: self.clock(), "a conversation that comes back", others)
        #: who has waited PASS_S: nobody behind him in the queue passes him any more. Under a steady load the server would never be still, and where experts cannot go that is what he waits for (OwnersPart)
        self.nobody_past: Optional[str] = None
        self.asked_t = float("-inf")
        self.pool_asks = False                              # the pool has asked for free rows at rest since the last look, and the card had no room for them (:meth:`supply`)
        self._worker: Any = None
        self.land: Optional[torch.Tensor] = None
        self.units: Dict[int, Unit] = {}
        self.held = torch.empty((0,), dtype=torch.int64, device=alloc.free_pages.device)
        self.mask = torch.zeros(-(-arena.rows // arena.unit_rows), dtype=torch.bool, device=self.held.device)
        self.job: Optional[Job] = None
        #: a request that waits -> the units of its prefix; those of them that are not back yet -> since when
        self.paths: Dict[str, Set[int]] = {}
        self.waits: Dict[str, float] = {}
        #: a request that cannot be served -> why (:meth:`_end_of`; the scheduler's tick answers it); the one whose turn it is alone
        self.ends: Dict[str, str] = {}
        self.alone: Optional[str] = None
        #: (:meth:`prefix_units`) a request -> the rows of its prompt the card has not; those it has. And units at rest it needs for the former (:meth:`_units_for_rows`)
        self.rows: Dict[str, Tuple[int, int]] = {}
        self.extra: Dict[str, Set[int]] = {}
        self.room: Dict[str, int] = {}                      # what is asked for next (:func:`_room`), as of the last look at it
        #: a pass is being put together, and can be taken back; units its requests hold and that got no memory; units taken for an answer that has to end; how often a request's pass was taken back for it
        self.letting = False
        self.unserved: Set[int] = set()
        self.broken: Set[int] = set()
        self.borrowed: Dict[int, float] = {}                # .. until their memory is the owner's again: since when
        self.card, self.tally_t = str(getattr(bufs[0], "device", "?")), float("-inf")
        self.back_n: Dict[str, int] = {}
        self.short: Dict[str, Tuple[int, float]] = {}       # (:func:`no_rows`)
        self.half: Optional[str] = None                     # the request whose prompt is half read
        self.owed = self.promised = 0                       # rows of a prompt that is half read; and with them those that whom this admission has let in will take
        self.epoch, self.dirty, self.next_look = 0, True, 0.0
        self.hold_file, self.hold, self.hold_t = os.environ.get(HOLD_ENV, HOLD_DEFAULT), False, 0.0
        self.count = {"rested": 0, "woken": 0, "late": 0, "tight": 0, "faults": 0, "differs": 0, "lost": 0, "cancelled": 0, "waited": 0, "refused": 0, "taken": 0, "taken_mib": 0.0, "passes back": 0, "passes_mib": 0.0, "supplied": 0, "frees": 0, "free_ms": 0.0, "look_ms_max": 0.0, "wake_ms_max": 0.0}
        alloc.register_free_listener(mark_listener(lambda ids: self.freed(ids), LISTENER_ROLE_CAP_FILTER, self), mark_listener(lambda: self.cleared(), LISTENER_ROLE_CAP_FILTER, self))

    # -- the books
    def unit_bytes(self, units: Iterable[int]) -> int:
        return sum(b - a for a, b in map(self.arena.unit_span, units)) * self.arena.width * self.arena.layers

    def ram_bytes(self) -> int:
        return sum(int(u.block.numel()) for u in self.units.values() if u.block is not None)

    def _changed(self) -> None:
        """The units at rest are others now: who asks for a unit by its number, and the allocator's account."""
        n = -(-self.arena.rows // self.arena.unit_rows)
        m = torch.zeros(n, dtype=torch.bool)
        if self.units:
            m[sorted(self.units)] = True
        self.mask = m.to(self.held.device)
        self.epoch += 1
        setattr(self.alloc, _kiv.HELD_ATTR, int(self.held.numel()))
        _kiv.publish_withheld(self.alloc)

    @_home.at_home_call("KeysRest._take")
    def _take(self) -> Optional[List[int]]:
        """The free ids of the units at rest leave the free lists. -> how many, a unit (None: none)."""
        a, u, got = self.alloc, self.arena.unit_rows, []
        for name in ("free_pages", "release_pages"):
            ids = getattr(a, name, None)
            if ids is None or not ids.numel():
                continue
            hit = self.mask[ids // u]
            some = ids[hit]
            if some.numel():
                got.append(some)
                setattr(a, name, ids[~hit])
        if not got:
            return None
        new = torch.cat(got)
        note_drawn(a, new)
        self.held = torch.cat((self.held, new.to(self.held.dtype)))
        setattr(a, _kiv.HELD_ATTR, int(self.held.numel()))
        _kiv.publish_withheld(a)
        return torch.bincount(new // u, minlength=int(self.mask.numel())).tolist()

    @_home.at_home_call("KeysRest._put_back")
    def _put_back(self, units: Sequence[int]) -> int:
        """The free ids of these units circulate again."""
        if not self.held.numel():
            return 0
        m = torch.zeros(int(self.mask.numel()), dtype=torch.bool)
        m[list(units)] = True
        hit = m.to(self.held.device)[self.held // self.arena.unit_rows]
        some, self.held = self.held[hit], self.held[~hit]
        fp = self.alloc.free_pages
        self.alloc.free_pages = torch.cat((fp, some.to(fp.dtype)))
        return int(some.numel())

    def rehearse(self) -> None:
        """Every kernel of this module once, in front of the first request: a kernel's first launch loads its module and stands until the card is empty (formhp_blocking_sync), beside rounds and in the middle of a wait."""
        u = self.arena.unit_rows
        ids = torch.arange(1, 9, dtype=torch.int64, device=self.held.device)
        hit = self.mask[ids // u]
        bool(hit.any())
        some = torch.cat((ids[hit], ids[~hit]))
        torch.stack([torch.bincount(x // u, minlength=2)[:2] for x in (some, ids)]).tolist()
        self.units_of([some])
        for lane in (self.out, self.back):
            with lane.on():
                self._sums(0, lane).cpu()
                lane.settle()

    # -- the allocator's events
    def freed(self, ids: torch.Tensor) -> None:
        """Ids came back to the free list (an evicted prefix): those of a unit at rest are not handed out."""
        if not self.units:
            return
        t0 = time.perf_counter()
        if bool(self.mask[ids // self.arena.unit_rows].any()):
            for k, n in enumerate(self._take() or ()):
                if n:
                    u = self.units[k]
                    u.live, u.free = u.live - n, u.free + n
                    if u.live <= 0 and (self.job is None or k not in self.job.units):
                        u.block = u.sums = None              # nobody's any more: nothing to bring back
        self.count["frees"] += 1
        self.count["free_ms"] += (time.perf_counter() - t0) * 1e3

    def cleared(self) -> None:
        """The pool was emptied: every id is free, and the units at rest hold nothing."""
        self.paths.clear()
        self.waits.clear()
        self.dirty = True
        if not self.units:
            return
        self.held = self.held[:0]
        got = self._take() or [0] * int(self.mask.numel())
        for k, u in self.units.items():
            u.live, u.free = 0, int(got[k])
            if self.job is None or k not in self.job.units:
                u.block = u.sums = None

    def on_lists_rewritten(self) -> None:
        """The free lists were put back to an earlier state, without a free."""
        if self.units:
            self._take()
            self.held = torch.unique(self.held)
            setattr(self.alloc, _kiv.HELD_ATTR, int(self.held.numel()))
            _kiv.publish_withheld(self.alloc)

    # -- the tree
    def _value(self, node: Any) -> Optional[torch.Tensor]:
        from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType

        v = node.component_data[ComponentType.FULL].value
        return None if v is None or not v.numel() else v.reshape(-1)

    def units_of(self, values: Sequence[torch.Tensor]) -> Set[int]:
        if not values:
            return set()
        return set(torch.unique(torch.cat([v.to(torch.int64) for v in values]) // self.arena.unit_rows).tolist())

    def _unlocked(self) -> List[torch.Tensor]:
        """The rows of every node nobody holds."""
        from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType

        out, stack = [], list(self.tree.root_node.children.values())
        while stack:
            node = stack.pop()
            stack.extend(node.children.values())
            if node.component_data[ComponentType.FULL].lock_ref == 0:
                v = self._value(node)
                if v is not None:
                    out.append(v.to(torch.int64))
        return out

    def prefix_units(self, req: Any) -> Set[int]:
        """The units of what the card has of a request's prompt. (The tree is not touched.)"""
        from flliper.srt.formhp_l3d import _device_walk, _match_units
        from flliper.srt.mem_cache.unified_radix_cache import bigram_anchor_key

        ids, tree = getattr(req, "origin_input_ids", None), self.tree
        if not ids:
            return set()
        n = _match_units(tree, req, len(ids))
        self.rows[str(req.rid)] = (len(ids), 0)
        if n <= 0:
            return set()
        key = bigram_anchor_key(ids, n, getattr(req, "extra_key", None), is_bigram=bool(getattr(tree, "is_eagle", False)), exact=bool(getattr(tree, "bigram_anchor_exact", False)), page_size=1)
        path = _device_walk(tree, key, False)[2]
        there = [v[:n] for v, n in ((self._value(node), n) for node, n in path) if v is not None]
        have = sum(int(v.numel()) for v in there)
        self.rows[str(req.rid)] = (max(0, len(ids) - have), have)
        return self.units_of(there)

    def locked(self, node: Any) -> None:
        """Somebody holds this node and all above it, and will read their rows. Their keys are there: the admission saw to it. If it did not, they are fetched here."""
        if not self.units:
            return
        vals, root = [], self.tree.root_node
        while node is not None and node is not root:
            v = self._value(node)
            if v is not None:
                vals.append(v)
            node = node.parent
        self.need(vals, held=True)

    def need(self, values: Sequence[torch.Tensor], held: bool = False) -> None:
        """These rows are read or written next, whoever asks; ``held``: not before a pass that is being put together has started (:func:`letting_in`)."""
        some = self.units_of(values) & set(self.units) if self.units else set()
        if not some:
            return
        self.count["late"] += 1
        if self.count["late"] <= 8 or self.count["late"] % 64 == 0:
            logger.warning("%s %d units are fetched where they are read (n=%d): nobody had asked for them in front of it", MARK, len(some), self.count["late"])
        if self._fits(some, must=True):
            try:
                self._wake_now(some)
                return
            except Exception as exc:  # noqa: BLE001 -- the card has none, whoever has left
                if _torn(exc) or not (held and self.letting):
                    raise
        if held and self.letting:
            self.unserved |= some                                                # (nothing of the owner's part is taken: the pass is taken back in front of its start, :func:`before_the_pass`)
            return
        mib, kept, free = self.unit_bytes(some & set(self.arena.off)) / MIB, self.owner.kept(), self.free_mib()
        short = min(mib, max(0.0, kept + mib - (0.0 if free is None else free)))
        self.count["taken"] += 1
        self.count["taken_mib"] += short
        self.broken |= some
        self.borrowed.update({k: self.clock() for k in some if k not in self.borrowed})
        logger.error("%s RESERVE-USED n=%d card=%s mib=%.0f: %d units are read by an answer that is being written, and there is no room for them beside the %.0f MiB the owner of the card keeps free: taken until that answer has "
                     "ended, with HTTP 503", MARK, self.count["taken"], self.card, short, len(some), kept)
        self._wake_now(some)

    def _wake_now(self, units: Set[int]) -> None:
        """:meth:`wake` for somebody who cannot go on without: has the card no room, experts leave at once, and are waited for. A second refusal is his."""
        try:
            self.wake(units, must=True)
        except Exception as exc:  # noqa: BLE001
            if _torn(exc):
                raise
            self.make_room(self.unit_bytes(units) / MIB)
            self.wake(units, must=True)

    def held_by(self, req: Any) -> Set[int]:
        """The units a request's prefix stands on, as the tree has it locked for him."""
        vals, node, root = [], getattr(req, "last_node", None), self.tree.root_node
        while node is not None and node is not root:
            v = self._value(node)
            if v is not None:
                vals.append(v)
            node = node.parent
        return self.units_of(vals)

    def _fits(self, units: Set[int], must: bool = False) -> bool:
        """Is there room for these units beside what the owner of the card keeps free, experts having left for it?"""
        kept, need = self.owner.kept(), self.unit_bytes(set(units) & set(self.arena.off)) / MIB
        room = lambda: (free := self.free_mib()) is None or free - need >= kept  # noqa: E731
        if kept <= 0.0 or need <= 0.0 or room():
            return True
        now = self.clock()
        if self.lent() > 0 and (must or now - self.asked_t >= ASK_S):            # (it is waited for: not in every round)
            self.asked_t = now
            self.make_room(need + kept)
        return room()

    # -- away
    @_home.at_home_call("KeysRest.look")
    def look(self, need: int = 0, air: int = 0, must: Iterable[int] = ()) -> int:
        """What rests now leaves the card (``must``: these alone, whoever would like to have them). ``need`` tokens are asked for next, and half of ``air`` stays free beside them (below that the cap grows): free ids are never taken from who waits, an older prefix would be evicted for
        him. -> units."""
        if self.job is not None or self.held_up():
            return 0
        t0 = time.perf_counter()
        self.dirty, self.next_look = False, self.clock() + LOOK_S
        a, u = self.arena, self.arena.unit_rows
        n = int(a.mapped) // u
        vals = self._unlocked()
        free = [x.to(torch.int64) for x in (self.alloc.free_pages, getattr(self.alloc, "release_pages", None)) if x is not None and x.numel()]
        if n <= 1 or not vals and not free:
            return 0
        none = self.held[:0].to(torch.int64)
        live, idle = torch.stack([torch.bincount(torch.cat(x or [none]) // u, minlength=n)[:n] for x in (vals, free)]).tolist()
        spare = int(self.alloc.available_size()) - int(need) - int(air) // 2
        alone = self.turn_of()
        keep = set().union(*(u for w in (self.paths, self.extra) for r, u in w.items() if alone is None or r == alone)) if self.paths else set()
        # where memory does not come back whenever it is needed, the rows of the next prompt stay backed: it evicts who rests, and has their rows at once
        rows = None if self._back_at_need() else self.rows_here() - int(need)
        some: List[int] = []
        for k in sorted(range(1, n), key=lambda k: (live[k] == 0, -k)):          # (unit 0 has the slot padded rows go to; the highest free ones first, the pool hands out the lowest)
            lo, hi = a.unit_span(k)
            if k in must and k not in self.units and live[k] + idle[k] == hi - lo:       # (:meth:`_give_back`)
                some.append(k)
                continue
            if must or k in self.units or k in keep or live[k] + idle[k] != hi - lo:
                continue
            if idle[k] > max(0, spare if live[k] else spare - int(air) // 2):    # (its free rows are wanted; a unit nobody has a row in stays as long as it is the air itself. One without a free row costs nobody any)
                continue
            if rows is not None:
                if rows < hi - lo:
                    continue
                rows -= hi - lo
            spare -= idle[k]
            some.append(k)
        if some:
            for k in some:
                self.units[k] = Unit(live[k], idle[k])
            self._changed()
            self._take()
            self.job = Job(some, self.fence())
            self._run(self.job)
        self.count["look_ms_max"] = max(self.count["look_ms_max"], (time.perf_counter() - t0) * 1e3)
        return len(some)

    def held_up(self) -> bool:
        """Is the hold file there? (Looked at once a second.)"""
        now = self.clock()
        if self.hold_file and now - self.hold_t >= 1.0:
            self.hold_t, was, self.hold = now, self.hold, os.path.exists(self.hold_file)
            if was != self.hold:
                self.dirty = True
                logger.info("%s %s", MARK, f"on hold ({self.hold_file}): nothing goes to rest, what rests comes back" if self.hold else "goes on: the hold file is gone")
        return self.hold

    def _run(self, job: Job) -> None:
        if self._submit is None:
            from flliper.srt.formhp_hostkv import HostKvWorker

            self._worker = HostKvWorker(inline=False)
            self._submit = self._worker.run
        self._submit(lambda: self._away(job))

    def _landing(self, rows: int) -> torch.Tensor:
        """(the thread) Where a unit lands on its way out: one buffer, page-locked, made once. What rests lies in plain memory behind it: a card's driver registers only so much, and the last of it belongs to the
        copies of a pass."""
        if self.land is None:
            shape = (self.arena.layers, int(self.arena.unit_rows), self.arena.width)
            if self.out.stream is None:
                self.land = torch.empty(shape, dtype=torch.uint8)
            else:
                from flliper.srt.formhp_capture_gate import gated_pin            # (never beside another thread's recording)

                self.land = gated_pin(torch.empty, shape, dtype=torch.uint8, what="formhp_keys_rest.landing")
        return self.land[:, :int(rows)]

    def _sums(self, unit: int, lane: Lane) -> torch.Tensor:
        """A number a layer for every byte of the unit, made on the card, on the lane's stream. (Two launches a layer over 2 MiB; the place for them is made at the start.)"""
        lo, hi = self.arena.unit_span(unit)
        n = (hi - lo) * self.arena.width // 4
        some = []
        for b in self.bufs:
            torch.mul(b[lo:hi].reshape(-1).view(torch.int32), self.factor[:n], out=lane.work[:n])
            some.append(lane.work[:n].sum(dtype=torch.int64))
        return torch.stack(some)

    def _away(self, job: Job) -> None:
        """(the thread) Behind the last reader: the bytes to host RAM, then the memory to the driver."""
        try:
            f = job.fence
            if f is not None:
                f.synchronize()
            sums = {}
            with self.out.on():
                for k in job.units:
                    u = self.units[k]
                    if job.cancel:
                        return
                    if u.live <= 0:
                        continue
                    lo, hi = self.arena.unit_span(k)
                    land = self._landing(hi - lo)
                    for l, b in enumerate(self.bufs):
                        land[l].copy_(b[lo:hi], non_blocking=True)
                    sums[k] = self._sums(k, self.out)
                    self.out.settle()                                            # (the next unit lands in the same place)
                    u.block = land.clone(memory_format=torch.contiguous_format)
                if sums:
                    for k, x in zip(sums, torch.stack(list(sums.values())).cpu()):
                        self.units[k].sums = x
                self.out.settle()
            if job.cancel:
                return
            job.bytes = self.arena.rest(job.units, f)
            job.gone = True
        except BaseException as exc:  # noqa: BLE001 -- told on the scheduler thread; the units stay on the card
            job.exc = exc
        finally:
            job.ms = (time.perf_counter() - job.t0) * 1e3
            job.done_ev.set()
            job.fence = None

    def drain(self, wait: bool = False, cancel: bool = False) -> None:
        """What the thread has finished takes effect. ``cancel``: it need not finish, and is waited for."""
        job = self.job
        if job is None:
            return
        if cancel:
            job.cancel = True
        if wait or cancel:
            job.done_ev.wait()
        if not job.done_ev.is_set():
            return
        self.job = None
        if job.gone:
            for k in job.units:
                u = self.units.get(k)
                if u is not None and u.live <= 0:
                    u.block = u.sums = None
            self.count["rested"] += len(job.units)
            self._say(f"{len(job.units)} units at rest: {job.bytes / MIB:.0f} MiB of the card are free in {job.ms:.1f} ms")
        else:                                                                    # their memory never left
            self._put_back(job.units)
            for k in job.units:
                self.units.pop(k, None)
            self._changed()
            self.count["cancelled"] += 1
            if job.exc is not None:
                logger.warning("%s %d units stay on the card (%s: %s)", MARK, len(job.units), type(job.exc).__name__, str(job.exc)[:200])
        self.arena.book_if_moved()

    # -- back
    def wake(self, units: Iterable[int], must: bool = False, since: Optional[float] = None) -> None:
        """The keys of these units are on the card when this returns. The card's refusal is raised, nothing is changed then. ``since`` = a request has waited for them from then on."""
        some = set(units) & set(self.units)
        if self.job is not None and some & set(self.job.units):
            self.drain(cancel=True)
            some &= set(self.units)
        if not some:
            return
        t0, back = time.perf_counter(), sorted(some)
        mib = self.unit_bytes(back) / MIB
        free = self.free_mib() if mib >= SAY_MIB else None
        try:
            self.arena.wake(back)
        except Exception:  # noqa: BLE001 -- the driver has no room; torch may hold some it does not use
            if not unused_back("index keys at rest", must):
                raise
            self.arena.wake(back)
        bad = self._fill([k for k in back if self.units[k].block is not None])
        if bad:
            self.count["differs"] += len(bad)
            logger.error("%s units %s are not on the card as they left it: copied once more (n=%d)", MARK, bad, self.count["differs"])
            bad = self._fill(bad)
        lost = [k for k in back if self.units[k].live > 0 and (k in bad or self.units[k].block is None)]
        if lost:
            self._lose(lost)
        n = self._put_back(back)
        for k in back:
            del self.units[k]
        self._changed()
        self.arena.off_wanted = 0
        self.arena.book_if_moved()
        self.count["woken"] += len(back)
        ms = (time.perf_counter() - t0) * 1e3
        self.count["wake_ms_max"] = max(self.count["wake_ms_max"], ms)
        self._say(f"{len(back)} units back, {mib:.0f} MiB in {ms:.1f} ms, {n} free rows among them")
        if free is not None:
            left, needs = self.free_mib(), self.needs()
            logger.info("%s BACK %d units, %.0f MiB in %.1f ms: %.0f MiB of the card were free in front of it, %s are behind it, beside %d lent levels; %s; it has waited %.2f s", MARK, len(back), mib, ms, free,
                        "?" if left is None else f"{left:.0f}", self.lent(), "nobody is being answered" if not self.owner.others() else "answers under way may still take " + ("?" if needs is None else f"{needs:.0f}"),
                        0.0 if since is None else self.clock() - since)

    def _fill(self, units: Sequence[int]) -> List[int]:
        """The bytes of these units back to their rows. -> the units that do not add up to what they were."""
        if not units:
            return []
        with self.back.on():
            now = []
            for k in units:
                lo, hi = self.arena.unit_span(k)
                for l, b in enumerate(self.bufs):
                    b[lo:hi].copy_(self.units[k].block[l], non_blocking=True)
                now.append(self._sums(k, self.back))
            have = torch.stack(now).cpu()
            self.back.settle()
        return [k for k, x in zip(units, have) if not torch.equal(x, self.units[k].sums)]

    def _lose(self, units: Sequence[int]) -> None:
        """Rows that cannot be brought back: no request may stand on them. Their nodes leave the tree (formhp_nan_purge), their text is computed anew."""
        from flliper.srt.layers.moe import formhp_nan_purge as _purge

        want, nodes, stack = set(units), [], list(self.tree.root_node.children.values())
        while stack:
            node = stack.pop()
            v = self._value(node)
            if v is not None and self.units_of([v]) & want:
                nodes.append(node)                                               # (the marks take what is below it along)
            else:
                stack.extend(node.children.values())
        self.count["lost"] += len(want)
        logger.error("%s the keys of units %s are lost: %d nodes leave the tree, their text is computed anew", MARK, sorted(want), len(nodes))
        _purge.queue_nodes(self.tree, nodes, "index keys that did not come back from host RAM", "page-again")

    def _room_for(self, units: Set[int], since: Optional[float]) -> bool:
        """May these units take their memory now? If experts have it, the lend hears of it and gives it back on its next look.

        ``since`` = a request waits for them, from then on. Is nobody being answered, it does not wait for the lend at all: nothing else takes memory, and in front of its pass the lent rows make room. Beside an answer the
        lend has HOLD_S to bring what is free up to NEAR_MIB; then what the answer may still take is enough (:attr:`needs`), and after MOST_S whatever the driver has.

        WHY. The 422B behind 400,000 tokens: 643 MiB free, 552 for the keys, and 91 were left beside 21 lent levels until the lend looked again."""
        away = units & set(self.arena.off)
        free = self.free_mib() if away else None
        left = None if free is None else free - self.unit_bytes(away) / MIB
        kept, waited = self.owner.kept(), -1.0 if since is None else self.clock() - since
        late = waited >= HOLD_S
        beside = left is None or kept <= 0.0 or left >= kept                     # (the owner's part stays; who keeps nothing free has the driver say what is there)
        if left is None or left >= max(NEAR_MIB, kept) or beside and (self.lent() <= 0 or waited >= 0.0 and not self.owner.others()):
            return True
        if beside and late:
            needs = self.needs()
            needs = NEAR_MIB if needs is None else min(NEAR_MIB, needs)
            if left - kept >= needs:
                return True
            if waited >= MOST_S:
                self.count["tight"] += 1
                logger.warning("%s TIGHT n=%d: %.0f MiB come back beside answers under way that may still take %.0f, and %.0f are left: %d lent levels made no more room in %.1f s", MARK, self.count["tight"],
                               self.unit_bytes(away) / MIB, needs, left - kept, self.lent(), waited)
                return True
        if not beside and late:
            self.owner.may(left)                                                 # (it may not: the lend is told how many levels may stand)
        self.arena.off_wanted = max(int(self.arena.off_wanted), len(away))
        return False

    def rows_here(self) -> int:
        """The rows a new prompt can be written to: free ones and those of prefixes nobody holds, WITH their memory. (The admission's budget counts a resting conversation's rows as well: it may be evicted. Its rows have no
        memory, though, and beside what the owner of the card keeps free they may get none.)"""
        try:
            evictable = int(self.tree.deliverable_evictable_size())
        except Exception:  # noqa: BLE001 -- a tree without the census
            evictable = int(self.tree.evictable_size())
        return int(self.alloc.available_size()) + max(0, evictable - sum(u.live for u in self.units.values())) + _kiv.rows_above_the_cap(self.alloc)

    def _back_at_need(self) -> bool:
        """Can units at rest have memory whenever somebody needs their rows? Experts leave for it at the allocation itself, unless none are lent; and nobody may go below what the owner keeps free."""
        return self.owner.kept() <= 0.0 and self.lent() > 0

    def _units_for_rows(self, rid: str) -> Set[int]:
        """The units at rest without which this request's prompt has no rows, where they cannot have their memory at once; none = its rows are there, or will be at the allocation: the pool grows, or units come back."""
        if not self.units or self._back_at_need():
            return set()
        new, have = self.rows.get(rid, (0, 0))
        short = new + have + self.promised - self.rows_here()                 # (its own prefix is no room for it)
        if short <= 0:
            return set()
        free, step = self.free_mib(), int(self.arena.chunk_rows)                 # (the pool grows by whole chunks)
        if free is None or free - -(-short // step) * step * int(self.arena.width) * int(self.arena.layers) / MIB >= max(NEAR_MIB, self.owner.kept()):
            return set()
        some: Set[int] = set()
        for k in sorted(self.units, key=lambda k: (self.units[k].live > 0, -self.units[k].free, k)):
            if short <= 0:
                break
            some.add(k)
            short -= self.units[k].free + self.units[k].live
        return some

    def _fault(self, exc: BaseException) -> None:
        """What looked like the card's refusal and is none: whoever asked waits all the same (the server goes on), and the log says at once what broke and where. The first three times; the count stands in every line."""
        if isinstance(exc, (TypeError, AttributeError, NameError, LookupError, AssertionError)):
            self.count["faults"] += 1
            if self.count["faults"] <= 3:
                logger.error("%s FAULT n=%d: an error of the server's own, no refusal of the card's; whoever asked waits as if there were no room", MARK, self.count["faults"], exc_info=exc)

    def supply(self, tokens: int, must: bool, now: bool = False) -> bool:
        """The pool is ``tokens`` ids short: free ids of units at rest circulate again. Units that hold nothing else first; ``must``: the others too, there are no more; ``now``: at an allocation, which fails without them. -> did any."""
        order = sorted((k for k, u in self.units.items() if u.free > 0 and (must or u.live <= 0)), key=lambda k: (self.units[k].live > 0, -self.units[k].free, k))
        some: Set[int] = set()
        for k in order:
            if tokens <= 0:
                break
            some.add(k)
            tokens -= self.units[k].free
        if not some:
            return False
        if not must and not self._room_for(some, None) or must and not self._fits(some, must=now):      # (what the owner keeps free is no room: the pool is as full as it would be on a smaller card)
            self.pool_asks = True
            return False
        try:
            self._wake_now(some) if must else self.wake(some)
        except Exception as exc:  # noqa: BLE001 -- the card has no room yet: asked again
            if _torn(exc):
                raise
            self._fault(exc)
            self.arena.off_wanted, self.pool_asks = max(int(self.arena.off_wanted), len(some)), True
            logger.info("%s %d units wait for room (%s: %s)", MARK, len(some), type(exc).__name__, str(exc)[:160])
            return False
        self.count["supplied"] += len(some)
        return True

    def _fetch(self, rid: str) -> bool:
        """The prefix of a request that waits: is it there now?"""
        some = self.paths.get(rid, set()) & set(self.units)
        rows = self._units_for_rows(rid)
        if rows:
            self.extra[rid] = rows
            some |= rows
        else:
            self.extra.pop(rid, None)
        if some and self.turn_of() not in (None, rid):
            self.waits.setdefault(rid, self.clock())                             # (the room that is made is for the one whose turn it is alone)
            self.count["waited"] += 1
            return False
        if some:
            now = self.clock()
            since = self.waits.setdefault(rid, now)
            if self.job is not None and not some & set(self.job.units) and not self._room_for(some, None):
                self.drain(wait=True)                                            # (what leaves the card at the moment is the room for what comes)
            if not self._room_for(some, since):
                self.count["waited"] += 1
                self._end_of(rid, some)
                return False
            try:
                self.wake(some, since=since)
            except Exception as exc:  # noqa: BLE001
                if _torn(exc):
                    raise
                self._fault(exc)
                self.arena.off_wanted = max(int(self.arena.off_wanted), len(some))
                if self.count["waited"] % 64 == 0:
                    logger.warning("%s the card has no room for %d units yet (%s: %s): the request waits", MARK, len(some), type(exc).__name__, str(exc)[:160])
                self.count["waited"] += 1
                self._end_of(rid, some)
                return False
        self.ends.pop(rid, None)
        if self.waits.pop(rid, None) is not None:
            self.epoch += 1
            self.owner.over()
        return True

    def turn_of(self) -> Optional[str]:
        """Whose turn it is alone (:meth:`_end_of`), as long as he waits."""
        if self.alone is not None and self.alone not in self.waits:
            self.alone, self.dirty = None, True
        return self.alone

    def _end_of(self, rid: str, units: Set[int]) -> None:
        """This request is not served. Does nobody run, every key that is not its own leaves the card at once (a conversation that is over, others who wait); does no expert go any more either and there is still no room, it is
        refused: with what is missing."""
        if rid != next(iter(self.waits), rid):
            return
        moves = self.owner.moves() or self.job is not None
        if not self.owner.others() and self.alone != rid and self.job is None:
            self.alone, self.dirty, self.owner.still = rid, True, None           # (:meth:`look` keeps this one's alone. With nobody running no look comes by itself)
            self.look(need=self.rows.get(rid, (0, 0))[0])
            return
        if moves or not self.owner.hopeless():
            return
        free, kept, need = self.free_mib(), self.owner.kept(), self.unit_bytes(units & set(self.arena.off)) / MIB
        short = max(1, math.ceil(need + kept - (0.0 if free is None else free)))
        lent = int(self.lent())
        if lent > 0:
            logger.error("%s %d levels of experts are lent and did not go for a conversation that comes back", MARK, lent)
        self.ends[rid] = _rest.no_room(sum(self.rows.get(rid, (0, 0))) or None, short, kept)
        self.count["refused"] += 1

    def admission(self, reqs: Sequence[Any], seats: Optional[int] = None, owed: int = 0, nxt: Optional[Sequence[Any]] = None, **room: Any) -> "Waits":
        """In front of an admission: ``reqs`` = the queue, ``nxt`` = who of it waits for a pass (None = all: not one whose picture waits for room), of which ``seats`` may be let in at the most (None = all of them), ``owed`` = the rows of a prompt that is half read. What none of the first stands on rests, what they
        stand on is fetched. -> who has to wait. Who stands further behind is looked at when the admission comes to him (:class:`Waits`): nobody is let in without."""
        self.drain()
        rids = {str(r.rid): r for r in reqs}
        self.room = {k: int(v) for k, v in room.items()}
        some = list(rids) if nxt is None else [str(r.rid) for r in nxt if str(r.rid) in rids]
        first, some = some[: len(rids) if seats is None else max(1, int(seats))], set(some)
        for r in [r for r in self.paths if r not in some]:                       # (who does not read next holds nobody's room meanwhile)
            self.forget(r)
        new = [r for r in first if r not in self.paths]
        for r in new:
            self.paths[r] = self.prefix_units(rids[r])
        if new and self.dirty:
            self.look(**room)
        self.owed = self.promised = int(owed)
        out = Waits(self, rids)
        for r in first:
            out.ask(r)
        now, was = self.clock(), self.nobody_past
        self.nobody_past = next((r for r in rids if r in self.waits and now - self.waits[r] >= PASS_S), None)
        if self.nobody_past is not None:
            if self.nobody_past != was:
                logger.warning("%s a request has waited %.0f s for its index keys: nobody behind it is admitted before it", MARK, now - self.waits[self.nobody_past])
            order = list(rids)
            out.update(order[order.index(self.nobody_past):])
        return out

    def forget(self, rid: str) -> None:
        """This request is in the queue no more. (Half of its prompt may be read, and the rest be refused: ``half``.)"""
        for w in (self.paths, self.waits, self.rows, self.extra) + (() if rid == self.half else (self.ends, self.back_n, self.short)):
            w.pop(rid, None)

    def nobody_waits(self) -> None:
        """Then the lend has back what it was told to do without. (What the pool asks for stays wanted until it has asked no more for a whole round.)"""
        if self.waits:
            return
        self.owner.over()
        self.alone = None
        if not self.pool_asks:
            self.arena.off_wanted = 0
        self.pool_asks = False

    def tick(self, running: int, **room: Any) -> None:
        """Every round, in front of the lend's look."""
        self.drain()
        self.promised = self.owed                           # (whom the last admission let in has his rows)
        for r in list(self.waits):
            self._fetch(r)
        self.nobody_waits()
        if self.units and self.job is None and self.held_up() and self._room_for(set(self.units), None):
            self.wake(set(self.units))
            logger.info("%s on hold: 0 at rest", MARK)
        if self.borrowed:
            self._give_back()
        if self.dirty and running > 0 and self.job is None and self.clock() >= self.next_look:
            self.look(**room)
        if self.clock() - self.tally_t >= TALLY_S:
            self.tally_t, c = self.clock(), self.count
            logger.info("%s TALLY card=%s: passes taken back %d (%.0f MiB), the owner's part used %d (%.0f MiB, %.0f MiB at the moment), fetched where they are read %d, refused %d", MARK, self.card, c["passes back"], c["passes_mib"],
                        c["taken"], c["taken_mib"], self.unit_bytes(self.borrowed) / MIB, c["late"], c["refused"])

    def _give_back(self) -> None:
        """Memory of the owner's part was taken for rows an answer was reading. That answer ends; then they rest at once, whoever runs or nobody, and whatever the pool would like to keep."""
        since, free = min(self.borrowed.values()), self.free_mib()
        for k in [k for k in self.borrowed if k in self.arena.off]:
            del self.borrowed[k]
        if not self.borrowed or free is None or free >= self.owner.kept():
            self.borrowed.clear()
            logger.warning("%s RESERVE-USED over: the owner of the card has his %.0f MiB again after %.1f s", MARK, self.owner.kept(), self.clock() - since)
        elif self.job is None:
            self.look(must=set(self.borrowed))

    def _say(self, what: str) -> None:
        n = self.count["rested"] + self.count["woken"]
        self._said = getattr(self, "_said", 0) + 1
        if self._said <= 24 or self._said % 64 == 0:
            c = self.count
            logger.info("%s %s; %d at rest, %.0f MiB of host RAM, %d free rows out of circulation (so far %d: rested %d, back %d, late %d, waited %d, differed %d, lost %d; a look %.1f ms at most, a way back %.1f; "
                        "%d frees looked at in %.1f ms)", MARK, what, len(self.units), self.ram_bytes() / MIB, int(self.held.numel()), n, c["rested"], c["woken"], c["late"], c["waited"], c["differs"], c["lost"],
                        c["look_ms_max"], c["wake_ms_max"], c["frees"], c["free_ms"])


class Waits(set):
    """Who has to wait for index keys, asked by the admission for one after the other (``rid in waits``). Only as many as seats are free are looked at in front of it; is one of them passed over, for his keys or for any reason of the
    admission's own, the next one is looked at here, before he is let in."""

    def __init__(self, rt: KeysRest, reqs: Dict[str, Any]):
        super().__init__()
        self.rt, self.reqs, self.asked = rt, reqs, set()

    def ask(self, rid: str) -> bool:
        """-> does he wait. (In the middle of the admission's loop: an error of ours is said and he goes on, as in front of it; what he lacks is looked for at his lock.)"""
        self.asked.add(rid)
        rt = self.rt
        try:
            if rid not in rt.paths:
                rt.paths[rid] = rt.prefix_units(self.reqs[rid])
            waits = not rt._fetch(rid)
        except Exception as exc:  # noqa: BLE001
            if _torn(exc):
                raise
            logger.warning("%s a request could not be looked at: %s: %s", MARK, type(exc).__name__, exc)
            return False
        if not waits:
            rt.promised += sum(rt.rows.get(rid, (0, 0)))                      # (his prompt's rows are nobody's behind him, and his prefix no room for another)
            return False
        self.add(rid)
        return True

    def __contains__(self, rid: Any) -> bool:
        return set.__contains__(self, rid) or rid in self.reqs and rid not in self.asked and self.ask(rid)

    def __bool__(self) -> bool:
        return len(self) > 0 or bool(self.rt.units)                              # (nothing at rest: nobody waits)


# -- the scheduler's hooks -------------------------------------------------------------------------------------------------------------------
_RT: Dict[str, Any] = {"rt": None, "tried": False}


def runtime() -> Optional[KeysRest]:
    return _RT["rt"]


def most_levels() -> Optional[int]:
    """The levels of experts that may stand at the most while a conversation waits for its keys (formhp_seat_pages.OwnersPart); None = as many as the lend's own reckoning allows."""
    rt = _RT["rt"]
    return None if rt is None else rt.owner.most


def _off(why: str) -> None:
    logger.info("%s OFF: %s", MARK, why)


def _begin(sched: Any) -> Optional[KeysRest]:
    """Once, when the host computes for itself and the index cap runs."""
    if getattr(sched, "_formhp_solo", False) is not True or not isinstance(_kiv._STATE.get("ctl"), _kiv.KvIndexCtl):
        return None
    _RT["tried"] = True
    arena, tree, alloc = _kiv.arena(), getattr(sched, "tree_cache", None), getattr(sched, "token_to_kv_pool_allocator", None)
    pool = _kiv.kv_pool_of(sched)
    bufs = list(getattr(pool, "index_k_buffer_pool", None) or ())
    if not on():
        return _off(f"{ENV}=0")
    if arena is None or not bufs or type(tree).__name__ != "UnifiedRadixCache":
        return _off(f"no reservation of index keys, or a tree of another kind ({type(tree).__name__})")
    if type(alloc).__name__ != "TokenToKVPoolAllocator" or int(getattr(alloc, "page_size", 1) or 1) != 1:
        return _off(f"slots handed out by {type(alloc).__name__}")
    from flliper.srt import formhp_seats as _fs
    from flliper.srt.formhp_lend_rows import decode_needs_mib, driver_free_mib
    from flliper.srt.formhp_scheduler_hooks import lend_give_room
    from flliper.srt.formhp_seat_pages import _giving_back, _lent_levels, _level_mib
    from flliper.srt.formhp_vram_rest import user_reserve_mib

    rt = _RT["rt"] = KeysRest(tree, alloc, arena, bufs, fence=lambda: _fs._stream_fence(sched), free_mib=lambda: _beside_what_comes(driver_free_mib()), lent=_lent_levels, make_room=lambda mib: lend_give_room(mib, MARK), reserve=user_reserve_mib,
                              level_mib=_level_mib, giving=_giving_back, others=lambda: _fs._live_count(sched) > 0, needs=decode_needs_mib)
    _book_place(rt)
    try:
        rt.rehearse()
    except Exception as exc:  # noqa: BLE001 -- a rehearsal
        logger.warning("%s its kernels were not rehearsed (%s: %s)", MARK, type(exc).__name__, str(exc)[:200])
    logger.info("%s ON: %d layers, %d rows a unit = %.1f MiB; the keys of a conversation that rests wait in host RAM, every row is added up on the card when it leaves and when it is back", MARK, arena.layers,
                arena.unit_rows, rt.unit_bytes([1]) / MIB)
    return rt


def _book_place(rt: KeysRest) -> None:
    """The places the sums are made in stay on the card: the ledger knows them."""
    try:
        from flliper.srt import formhp_vram_ledger as _fvl

        _fvl.hold("index keys at rest: where they are added up (FORMHP-KEYS-REST)", 3 * rt.factor.numel() * 4 / MIB)
    except Exception:  # noqa: BLE001 -- a book
        pass


def _beside_what_comes(free: Optional[float]) -> Optional[float]:
    """The driver's free MiB less the pages that are being laid at the moment, for seats and for the pool's rows: nobody else may count on them."""
    from flliper.srt import formhp_seat_pages as _sp

    return None if free is None else free - _sp.pending_mib() - _kiv.laying_mib()


def _room(sched: Any) -> Dict[str, Any]:
    ctl = _kiv._STATE["ctl"]
    return {"need": _kiv._need_tokens(sched), "air": int(ctl.air_tokens)}


def scheduler_tick(sched: Any) -> None:
    rt = _RT["rt"]
    if rt is None:
        rt = None if _RT["tried"] else _begin(sched)
        if rt is None:
            return
    queue, half = getattr(sched, "waiting_queue", None), getattr(sched, "chunked_req", None)
    rt.half = None if half is None else str(half.rid)
    if not queue:
        for rid in set().union(rt.paths, rt.waits, rt.rows, rt.extra, rt.ends, rt.back_n, rt.short):
            rt.forget(rid)                                                       # (who has left the queue holds what it reads)
    elif rt.waits:                                                               # (somebody who waited for his keys is gone, others are still there)
        here = {str(r.rid) for r in queue}
        for rid in [r for r in rt.waits if r not in here]:
            rt.forget(rid)
            rt.owner.over()                                                      # (what the lend was told, and since when, was his: who waits on begins anew)
            if not rt.pool_asks:
                rt.arena.off_wanted = 0                                          # (.. and says in this tick how much it is)
    if rt.broken:
        _end_the_broken(rt, sched)
    if not rt.waits and rt.job is None and not rt.dirty and not rt.ends and not rt.borrowed and not (rt.units and rt.held_up()):
        rt.nobody_waits()                                                        # (the lend hears of it now, not with the next request)
        return
    from flliper.srt.formhp_seats import _live_count

    n = _live_count(sched)
    for rid, why in list(rt.ends.items()):
        del rt.ends[rid]
        req = next((r for r in queue or () if str(r.rid) == rid), None)
        if req is None and half is not None and str(half.rid) == rid:            # (half of its prompt is read already)
            from flliper.srt.layers.moe.formhp_nan_purge import _abort

            _abort(sched, half, why, MARK)
        if req is not None:
            _rest.refuse(sched, req, why, MARK)
            rt.forget(rid)
            rt.dirty = True                                  # (what he had asked for is wanted no more: ``nobody_waits``, in the tick)
    rt.tick(n, **(_room(sched) if rt.dirty and n > 0 else {}))


def admission(sched: Any) -> Set[str]:
    """In front of the admission loop: the requests that wait for their keys. Never raises: whoever is admitted without them fetches them at his lock."""
    rt, queue = _RT["rt"], getattr(sched, "waiting_queue", None)
    if rt is None or not queue:
        return set()
    from flliper.srt.formhp_seats import _live_count

    seats, half = max(1, int(getattr(sched, "max_running_requests", 0) or 1) - _live_count(sched)), getattr(sched, "chunked_req", None)
    rt.half = None if half is None else str(half.rid)
    try:
        from flliper.srt.formhp_scheduler_hooks import reads_next

        return rt.admission(queue, seats, nxt=reads_next(sched), owed=0 if half is None else _kiv.slots_needed(half), **_room(sched))
    except Exception as exc:  # noqa: BLE001
        if _torn(exc):
            raise
        logger.warning("%s admission failed: %s: %s", MARK, type(exc).__name__, exc)
        return set()


@contextlib.contextmanager
def letting_in(sched: Any) -> Iterator[None]:
    """Around the putting together of a prompt's pass (``Scheduler._get_new_batch_prefill_raw``): what its requests hold is read when it starts, and before that it can be taken back."""
    from flliper.srt.pdflip import prefill_oom_retreat as _back

    rt = _RT["rt"]
    if rt is None:
        yield
        return
    rt.letting = _back.formhp_solo_host(sched) and _back._formhp_applies(sched)[0]
    try:
        yield
    finally:
        rt.letting = False
        left, rt.unserved = rt.unserved & set(rt.units), set()
        if left:                                                                 # (no pass came of it. Whoever holds them still reads them some time)
            free = rt.units_of(rt._unlocked())
            some = [k for k in left if k not in free]
            if some:
                lo = rt.arena.unit_rows
                rt.need([torch.tensor([k * lo for k in some], dtype=torch.int64)])


def before_the_pass(sched: Any, adder: Any, reqs: Sequence[Any]) -> None:
    """The pass is put together. Hold its requests keys that got no memory (the admission had not seen that they need them)? It is taken back where it asks for its pages (:func:`check`); cannot it be, they go the way of an answer
    that is being written."""
    from flliper.srt.pdflip import prefill_oom_retreat as _back

    rt = _RT["rt"]
    units = set() if rt is None else rt.unserved & set(rt.units)
    if units and not _back._formhp_applies(sched, adder)[0]:
        rt.unserved = set()
        lo = rt.arena.unit_rows
        rt.need([torch.tensor([k * lo for k in units], dtype=torch.int64)])


def check(tree: Any, reqs: Sequence[Any]) -> None:
    """Where a pass asks for its pages (mem_cache/common.alloc_for_extend), its requests having their lines of the request table: the way back releases them by these, and with them the lock on their prefix. Raises what a full pool
    raises (``PrefillOutOfPages``): they stand in front of the queue again, and are looked at anew: they wait, or are refused. One it happens to for the third time is refused."""
    rt = _RT["rt"]
    if rt is None or rt.tree is not tree or not rt.unserved:
        return
    from flliper.srt.mem_cache.common import PrefillOutOfPages

    units, rt.unserved = rt.unserved & set(rt.units), set()
    if not units:
        return
    mib, kept = rt.unit_bytes(units) / MIB, rt.owner.kept()
    rt.count["passes back"] += 1
    rt.count["passes_mib"] += mib
    for r in reqs:
        rid = str(r.rid)
        if rt.held_by(r) & units:
            n = rt.back_n[rid] = rt.back_n.get(rid, 0) + 1
            if n >= 3:
                free = rt.free_mib()
                rt.ends[rid] = _rest.no_room(len(getattr(r, "origin_input_ids", None) or ()) or None, mib + kept - (0.0 if free is None else free), kept)
    rt.paths.clear(), rt.rows.clear(), rt.extra.clear()                          # (whatever they were looked at with has missed it)
    logger.error("%s PASS-BACK n=%d card=%s mib=%.0f: a pass is taken back in front of its start: its requests hold %d units that get no memory beside the %.0f MiB the owner of the card keeps free. The admission should have seen to "
                 "it", MARK, rt.count["passes back"], rt.card, mib, len(units), kept)
    exc = PrefillOutOfPages(f"{MARK}: {len(units)} units of index keys have no memory", need=0, free=0)
    exc.reason = "keys_at_rest"
    raise exc


def no_rows(sched: Any, exc: Any, reqs: Sequence[Any]) -> None:
    """A prompt's pass was taken back for want of rows (``PrefillOutOfPages`` of the pool): its requests are tried again, without an end. Beside others that is waiting; does nobody answer and has it gone on for GIVE_UP_S, the
    admission is wrong about them, and the first is refused."""
    rt = _RT["rt"]
    if rt is None or not reqs or getattr(exc, "reason", None) == "keys_at_rest":
        return
    rid, now = str(reqs[0].rid), rt.clock()
    n, since = rt.short.get(rid, (0, now))
    if rt.owner.others():
        n, since = 0, now
    rt.short = {rid: (n + 1, since)}
    rt.paths.pop(rid, None)                                                      # (looked at anew)
    if n + 1 >= 3 and now - since >= _rest.GIVE_UP_S:
        rows = max(1, int(getattr(exc, "need", 0)) - int(getattr(exc, "free", 0)))
        rt.ends[rid] = _rest.no_room(len(getattr(reqs[0], "origin_input_ids", None) or ()) or None, rows * int(rt.arena.width) * int(rt.arena.layers) / MIB, rt.owner.kept())
        logger.error("%s the pool had no rows for the prompt of %s, %d times in %.1f s with nobody else served, though the admission had seen them", MARK, rid, n + 1, now - since)


def _sitting(sched: Any) -> List[Any]:
    """Whose answer is being written, or is about to be: the round's requests, those of the prompt's pass that ran last (they join the round behind this tick), the one whose prompt is half read."""
    last, half = getattr(sched, "last_batch", None), getattr(sched, "chunked_req", None)
    mode = getattr(last, "forward_mode", None)
    out: List[Any] = []
    for r in [*(getattr(getattr(sched, "running_batch", None), "reqs", None) or ()), *((getattr(last, "reqs", None) or ()) if mode is not None and mode.is_extend() else ()), *([] if half is None else [half])]:
        if not any(r is x for x in out):
            out.append(r)
    return out


def _end_the_broken(rt: KeysRest, sched: Any) -> None:
    """Memory of the owner's part was taken for keys an answer was reading (:meth:`KeysRest.need`): that answer ends. Looked for in every round until it is told so, or the memory is the owner's again."""
    from flliper.srt.layers.moe.formhp_nan_purge import _abort

    left = set()
    for r in _sitting(sched):
        mine = rt.held_by(r) & rt.broken
        if not mine or getattr(r, "to_finish", None) is not None or callable(getattr(r, "finished", None)) and r.finished():
            continue
        _abort(sched, r, f"its index keys have no room beside the RESERVE_MIB={int(rt.owner.kept())} the owner of the card keeps free", MARK)
        if getattr(r, "to_finish", None) is None:
            left |= mine                                                         # (nobody has heard: again in the next round)
    seen = set().union(*(rt.held_by(r) for r in _sitting(sched))) if rt.broken else set()
    rt.broken = left | {k for k in rt.broken if k not in seen and k in rt.borrowed}      # (.. nor is whoever holds these seen yet)


def locked(tree: Any, node: Any) -> None:
    rt = _RT["rt"]
    if rt is not None and rt.units and rt.tree is tree:
        rt.locked(node)


def unlocked() -> None:
    rt = _RT["rt"]
    if rt is not None:
        rt.dirty = True


def need(*rows: torch.Tensor) -> None:
    rt = _RT["rt"]
    if rt is not None and rt.units:
        rt.need([r.reshape(-1) for r in rows if r.numel()])


def hold_epoch() -> int:
    """Moves when a request that waited for its keys need not wait any more (formhp_room_gate.state_key)."""
    rt = _RT["rt"]
    return 0 if rt is None else rt.epoch


def reset_for_tests() -> None:
    _RT.update(rt=None, tried=False)
