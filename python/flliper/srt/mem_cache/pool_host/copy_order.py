# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1224 (FORMHP-ACK-BY-WRITE): one claimed slot, one order to fill it, one acknowledgement that may finish it.

THE METAL (24.12., the Qwen, 15d 66d275a49b). 11 of 803 recurrent states written held another prefix's state under their key:
208 192 tokens carried the bytes of 208 640, 208 768 those of 192 064. Both are ends of prompts of a short answer. A chunk's K/V was
acknowledged, its completion put off until the QSA index is stored (66..473 ms); in that time the turn end ordered the copy of the same
node's state into a freshly claimed slot. The late word about the K/V was looked up by node, taken for the state's own, and the slot was
declared COMPLETE. The copier came afterwards, found no open claim on the slot and left the copy out without a word. The last tenant's
bytes went to L2 readers and, with a checksum of their own, to the disk.

THE RULE. The slot knows the order that is to fill it: node, running number, the claim's generation, the times. The order travels with the
transfer to the copier and is kept by the tree's receipt for the acknowledgement.
  * the copier writes only what its order still holds (freed, taken by another order, finished by somebody: not written, named);
  * an acknowledgement finishes only the slot of its own order, and only once that order has copied (else: the claim goes back, named);
  * a slot whose copy has begun is not given back before that write's acknowledgement: the card may still write into it, and a page read from
    the disk into a new claim would be written over (pd-v100's question). The tree keeps its hands off such a node (``write_through_pending_id``
    until the acknowledgement); here the slot itself says so.
Nothing raises; a refused state is an anchor without a host copy, which the publish sweep offers again. Dict work on one row per node.
"""
from __future__ import annotations

import itertools
import logging
import threading
import time
from typing import Any, List, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

_NO = itertools.count(1)
#: refusals by place ("copy": the copier left a row out, "ack": an acknowledgement did not finish a slot)
REFUSED = {"copy": 0, "ack": 0}


def _clock(t: float) -> str:
    return "-" if not t else time.strftime("%H:%M:%S", time.gmtime(t)) + ".%03d" % int((t % 1.0) * 1000.0)


class CopyOrder:
    """The order to copy one node's state into one claimed slot."""

    __slots__ = ("no", "slot", "gen", "node", "t_order", "t_begin", "t_copy", "t_end", "end")

    def __init__(self, slot: int, gen: int, node: int):
        self.no, self.slot, self.gen, self.node = next(_NO), int(slot), int(gen), int(node)
        self.t_order, self.t_begin, self.t_copy, self.t_end, self.end = time.time(), 0.0, 0.0, 0.0, ""

    def __repr__(self) -> str:
        return "no=%d node=%d slot=%d gen=%d ordered=%s copied=%s %s" % (
            self.no, self.node, self.slot, self.gen, _clock(self.t_order), _clock(self.t_copy),
            "%s=%s" % (self.end, _clock(self.t_end)) if self.end else "open")


class CopyOrders:
    """The order book of a pool that keeps its open claims in ``_pending`` (slot -> (generation, fresh, ...)), one state per row."""

    # -- the order (scheduler thread, HybridCacheController.write) ----------------------------------------------------------------
    def order_copy(self, host_indices: torch.Tensor, node_id: int) -> List[Optional[CopyOrder]]:
        """The copy of ``node_id``'s state into these rows is ordered. None for a row nothing is copied into: a staging row, or a slot
        the claim found complete under this very key."""
        book = self.__dict__.setdefault("_order_book", {})
        out: List[Optional[CopyOrder]] = []
        for r in host_indices.reshape(-1).tolist():
            s = int(r) - self.staging_rows
            p = self._pending.get(s)
            if p is None:
                out.append(None)
                continue
            o = book[s] = CopyOrder(s, p[0], node_id)
            out.append(o)
        return out

    def _order_holds(self, order: CopyOrder) -> bool:
        p = self._pending.get(order.slot)
        return (p is not None and not order.end and int(p[0]) == order.gen
                and self.__dict__.get("_order_book", {}).get(order.slot) is order)

    def _order_mutex(self) -> threading.Lock:
        """Between the copier's "may I write" and the scheduler's "give it back": one of them is first."""
        return self.__dict__.setdefault("_order_mu", threading.Lock())

    def orders_of(self, host_indices: torch.Tensor) -> List[Optional[CopyOrder]]:
        """The open orders of these rows: what the tree's receipt keeps."""
        book = self.__dict__.get("_order_book") or {}
        got = [book.get(int(r) - self.staging_rows) for r in host_indices.reshape(-1).tolist()]
        return [o if o is not None and self._order_holds(o) else None for o in got]

    # -- the copy (copier thread) -------------------------------------------------------------------------------------------------
    def order_rows(self, at: Sequence[Tuple[int, int]], orders: Optional[Sequence[Optional[CopyOrder]]]) -> List[Tuple[int, int]]:
        """Of the arena rows ``(slot, row index)`` those this copy writes. Without orders (a caller outside the controller) every open
        claim, as ever."""
        if orders is None:
            return [(s, i) for s, i in at if s in self._pending]
        out = []
        for s, i in at:
            o = orders[i]
            if o is None:
                continue
            with self._order_mutex():
                mine = self._order_holds(o)
                if mine:
                    o.t_begin = time.time()     # from here to the write's acknowledgement the slot stays claimed
            if mine:
                out.append((s, i))
            else:
                self._order_refuse("copy", s, o)
        return out

    def order_copied(self, pairs: Sequence[Tuple[int, int]], orders: Optional[Sequence[Optional[CopyOrder]]]) -> None:
        now, book = time.time(), self.__dict__.get("_order_book") or {}
        for s, i in pairs:
            o = orders[i] if orders is not None else book.get(s)
            if o is not None:
                o.t_copy = now

    # -- the acknowledgement (scheduler thread) -----------------------------------------------------------------------------------
    def orders_to_finish(self, host_indices: torch.Tensor, orders: Optional[Sequence[Optional[CopyOrder]]]) -> torch.Tensor:
        """The rows this acknowledgement may finish. ``orders`` = its receipt; None = a caller without one, who is held to "the copy was
        made" alone. A slot nobody ordered a copy into (filled by other means) is finished as ever."""
        self._orders_refused = []
        book = self.__dict__.get("_order_book")
        if not book:
            return host_indices
        rows, keep = host_indices.reshape(-1).tolist(), []
        for i, r in enumerate(rows):
            s = int(r) - self.staging_rows
            held = book.get(s)
            if held is not None and not self._order_holds(held):
                held = None
            mine = orders[i] if orders is not None else held
            if mine is None and held is None:
                keep.append(r)
            elif mine is not None and mine.end == "finished":
                keep.append(r)
            elif mine is not None and mine is held and mine.t_copy:
                mine.end, mine.t_end = "finished", time.time()
                keep.append(r)
            else:
                self._orders_refused.append(s)
                self._order_refuse("ack", s, mine)
                if mine is held and not self.orders_begun([s], "dropped"):   # ordered and not even begun: nobody will fill the slot any more
                    self._order_give_back(s, "dropped")
        return host_indices if len(keep) == len(rows) else torch.tensor(keep, dtype=torch.int64)

    def take_refused_orders(self) -> list:
        """The slots the last ``complete_write`` refused, handed out once: the tree lets go of these copies."""
        got, self._orders_refused = list(self.__dict__.get("_orders_refused") or ()), []
        return got

    # -- a claim that ends without its acknowledgement ----------------------------------------------------------------------------
    def order_end(self, slots: Sequence[int], how: str) -> None:
        book = self.__dict__.get("_order_book") or {}
        with self._order_mutex():
            for s in slots:
                o = book.get(int(s))
                if o is not None and self._order_holds(o):
                    o.end, o.t_end = how, time.time()

    def orders_begun(self, slots: Sequence[int], how: str = "freed") -> set:
        """Those of these claimed slots a copy is being made into. The others' orders end here (``how``): the copier will not touch them."""
        book, out = self.__dict__.get("_order_book") or {}, set()
        with self._order_mutex():
            for s in slots:
                o = book.get(int(s))
                if o is None or not self._order_holds(o):
                    continue
                if o.t_begin:
                    out.add(int(s))
                else:
                    o.end, o.t_end = how, time.time()
        return out

    def orders_let_go(self, orders: Optional[Sequence[Optional[CopyOrder]]]) -> None:
        """The write these orders travelled with is over and the tree does not hold their rows any more: what is still claimed goes back."""
        for o in orders or ():
            if o is not None and self._order_holds(o):
                self._order_give_back(o.slot, "let_go")

    def _order_give_back(self, s: int, how: str) -> None:
        from flliper.srt.mem_cache.pool_host.arena_pool import _release_fresh

        self.order_end([s], how)
        p = self._pend_pop(s)
        if p is None:
            return
        try:
            if p[1]:
                _release_fresh(self.arena, [s], [p[0]], "copy_order_" + how)
            elif hasattr(self.arena, "unclaim"):
                self.arena.unclaim([s], [p[0]])
        except Exception as exc:  # noqa: BLE001 -- the slot stays claimed; the stale-claim reaper takes it
            logger.warning("FORMHP-ACK-BY-WRITE slot %d: the claim could not be given back: %r", s, exc)

    def _order_refuse(self, where: str, slot: int, mine: Optional[CopyOrder]) -> None:
        REFUSED[where] = n = REFUSED.get(where, 0) + 1
        if n > 32 and n & (n - 1):
            return
        now: Any = (self.__dict__.get("_order_book") or {}).get(slot)
        twin = now is not None and mine is not None and now is not mine and now.gen == mine.gen   # one claim (one key), ordered twice: harmless
        logger.log(
            logging.WARNING if twin else logging.ERROR,
            "FORMHP-ACK-BY-WRITE REFUSED at=%s n=%d slot=%d order=[%s] slot_holds=[%s] claim_open=%d: %s -- the state is dropped from the "
            "cache, the sweep offers it again", where, n, int(slot), mine if mine is not None else "none",
            "the same" if now is mine and mine is not None else (now if now is not None else "nothing"), int(slot in self._pending),
            "a second order for the same claim took over" if twin else
            "the copier did not write a slot its order no longer holds" if where == "copy" else
            ("the slot's copy was never made" if now is mine else "this acknowledgement belongs to another write"))
