# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1: the way of a conversation's compressed rows and keys between the card and host RAM.

On the card they lie in eight tables (deepseek_v41_step.Fixed), each of them in one piece. In host RAM they lie the same way (formhp_talks_ram.Store: one plane a table, page n is row n of every plane), so pages that follow one
another on both sides are one copy a table, whatever their number: 1 040 bytes a token, 104 MB for 100 000 tokens, eight copies. Nothing is gathered on the card for it and nothing taken from its memory.

Pages that lie scattered in host RAM -- the store gives the lowest free places first, so that is what other conversations have left between them -- go by way of two page-locked buffers of :data:`PIECE` pages: the host
gathers into one while the bus empties the other. So do all pages where the store is ordinary memory (``Store.direct``), which is the rule: what a driver page-locks for a card has an end, and the experts need it.

Everything goes through :meth:`Home.out` and :meth:`Home.into`, by one thread at a time; they return when the last byte is there. They have a stream of their own, so the card would run them beside a round that is still on
its way: a round nobody waits for any more writes behind its conversation, where the next one's rows may be about to stand. ``behind`` = events of whatever has to be over first; nobody waits for them on the host."""

from __future__ import annotations

import time
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
import torch
from flliper.srt.formhp_capture_gate import gated_pin_if

#: pages that are gathered at once (17 MiB) where they lie scattered
PIECE = 8192
#: pages of a run at the least, on the average of a piece, for a copy of its own a table
RUN = 512
#: ... for a stretch of its own in the host's half of a piece
STRETCH = 64


def runs(at: np.ndarray, to: np.ndarray) -> List[Tuple[int, int]]:
    """[(first, end)] of the stretches in which both go up by one."""
    n = len(at)
    if not n:
        return []
    cut = np.flatnonzero((np.diff(at) != 1) | (np.diff(to) != 1)) + 1
    return list(zip([0, *cut.tolist()], [*cut.tolist(), n]))


class Home:
    """``tables``: on the card, [uint8 [pages, bytes a page]] in the order of ``store.rows``. ``beside``: the way of another place's tables that the same thread goes: stream, buffers and counts are one."""

    def __init__(self, tables: Sequence[torch.Tensor], store: Any, beside: Optional["Home"] = None):
        self.tables, self.store = list(tables), store
        self.planes = [torch.from_numpy(r) for r in store.rows]
        self.width = sum(int(t.shape[1]) for t in self.tables)
        self.dev = self.tables[0].device
        #: a card copies from the store by itself
        self.direct = bool(getattr(store, "direct", True)) or self.dev.type != "cuda"
        self.stream = beside.stream if beside is not None else torch.cuda.Stream(self.dev) if self.dev.type == "cuda" else None
        self._bounce: List[List[torch.Tensor]] = [] if beside is None else beside._bounce
        self._rings: List[torch.Tensor] = [] if beside is None else beside._rings
        #: what the ways have taken: pages, seconds, copies
        self.there, self.back = ([0, 0.0, 0], [0, 0.0, 0]) if beside is None else (beside.there, beside.back)

    # -- the two ways
    def out(self, at: np.ndarray, to: np.ndarray, behind: Sequence[Any] = ()) -> float:
        """The pages at the places ``at`` of the tables into the places ``to`` of the store. -> seconds"""
        return self._go(np.asarray(at, np.int64), np.asarray(to, np.int64), self.there, True, behind)

    def into(self, at: np.ndarray, to: np.ndarray, behind: Sequence[Any] = ()) -> float:
        """The pages in the places ``at`` of the store to the places ``to`` of the tables. -> seconds"""
        return self._go(np.asarray(to, np.int64), np.asarray(at, np.int64), self.back, False, behind)

    def _go(self, card: np.ndarray, host: np.ndarray, count: List[Any], out: bool, behind: Sequence[Any]) -> float:
        t0, n = time.perf_counter(), len(card)
        if len(host) != n:
            raise ValueError(f"{n} pages on the card and {len(host)} in host RAM")
        if n:
            self._comes_behind(behind)
            with torch.inference_mode(), torch.cuda.stream(self.stream):           # (no stream: nothing)
                some = runs(card, host)
                if self.direct and (n >= RUN * len(some) or len(some) == 1):
                    for a, e in some:
                        self._run(int(card[a]), int(host[a]), e - a, out)
                        count[2] += len(self.tables)
                    self._wait()
                else:
                    self._scattered(card, host, count, out)
        took = time.perf_counter() - t0
        count[0], count[1] = count[0] + n, count[1] + took
        return took

    def _run(self, c: int, h: int, n: int, out: bool) -> None:
        for t, p in zip(self.tables, self.planes):
            there, here = t[c: c + n], p[h: h + n]
            (here if out else there).copy_(there if out else here, non_blocking=True)

    def _scattered(self, card: np.ndarray, host: np.ndarray, count: List[Any], out: bool) -> None:
        """A piece at a time; the host's half of the next one beside the bus's half of this one."""
        if not self._bounce:
            pin = self.stream is not None
            self._bounce[:] = [[gated_pin_if(pin, torch.empty, (PIECE, int(t.shape[1])), dtype=torch.uint8, what="DS41 rows on their way home") for t in self.tables] for _ in range(2)]
        under_way: List[Any] = [None, None]

        def end(i: int) -> None:
            job, under_way[i] = under_way[i], None
            if job is not None:
                self._until(job[0])
                if out:
                    self._host_s(job[1], self._bounce[i], out)

        for k, a in enumerate(range(0, len(card), PIECE)):
            c, h, i = card[a: a + PIECE], host[a: a + PIECE], k % 2
            end(i)
            if not out:
                self._host_s(h, self._bounce[i], out)
            for x, e in runs(c, c):                                               # (on the card a conversation's pages follow one another, but for some that are there already)
                for t, b in zip(self.tables, self._bounce[i]):
                    there, here = t[int(c[x]): int(c[x]) + e - x], b[x:e]
                    (here if out else there).copy_(there if out else here, non_blocking=True)
                    count[2] += 1
            under_way[i] = (self._event(), h)
        for i in ((k + 1) % 2, k % 2):
            end(i)

    def _host_s(self, h: np.ndarray, buf: Sequence[torch.Tensor], out: bool) -> None:
        """The host's half of a piece: the places ``h`` of the store out of the buffer (``out``) or into it, those that follow one another as one stretch a table. (Numpy lets the other threads run meanwhile, also where the kernel
        has to fetch a page of the store from the swap device first.)"""
        some = runs(h, h)
        long = len(some) == 1 or len(h) >= STRETCH * len(some)
        for r, t in zip(self.store.rows, buf):
            b = t.numpy()
            if long:
                for x, e in some:
                    at = slice(int(h[x]), int(h[x]) + e - x)
                    if out:
                        r[at] = b[x:e]
                    else:
                        b[x:e] = r[at]
            elif out:
                r[h] = b[: len(h)]
            else:
                np.take(r, h, axis=0, out=b[: len(h)], mode="clip")               # ("raise" goes by way of a buffer; the places are the store's own)

    def rings(self, some: Sequence[torch.Tensor], behind: Sequence[Any] = ()) -> List[torch.Tensor]:
        """These tensors as they stand on the card, in page-locked memory of the way's own, until this is asked again: nothing is made on the card for it."""
        if [tuple(t.shape) for t in self._rings] != [tuple(t.shape) for t in some]:
            self._rings[:] = [gated_pin_if(self.stream is not None, torch.empty, tuple(t.shape), dtype=t.dtype, what="DS41 windows on their way home") for t in some]
        self._comes_behind(behind)
        with torch.inference_mode(), torch.cuda.stream(self.stream):
            for to, t in zip(self._rings, some):
                to.copy_(t, non_blocking=True)
            self._wait()
        return self._rings

    # -- the card
    def _comes_behind(self, events: Sequence[Any]) -> None:
        for e in events:
            e.synchronize() if self.stream is None else self.stream.wait_event(e)

    def _event(self) -> Any:
        return None if self.stream is None else self.stream.record_event()

    @staticmethod
    def _until(event: Any) -> None:
        if event is not None:
            event.synchronize()

    def _wait(self) -> None:
        self._until(self._event())

    def said(self) -> str:
        def one(what: str, c: List[Any]) -> str:
            mb = c[0] * self.width / 1e6
            return f"{what} {mb:.0f} MB in {c[1] * 1e3:.1f} ms ({mb / 1e3 / c[1] if c[1] else 0:.1f} GB/s, {c[2]} copies)"

        return one("into host RAM", self.there) + ", " + one("back", self.back)
