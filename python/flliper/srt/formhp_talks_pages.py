# SPDX-License-Identifier: Apache-2.0
"""FORMHP-TALKS, whose page it is: the memory of the conversations' regions and that of lent expert rows are the same pages, and only their owner changes.

A page the driver takes back and makes anew costs about 0.15 ms, and a conversation of 100 000 tokens has fifty of them: that was most of the time experts took to make room. So the pages of the region stay on the card when
the conversation leaves. An expert row that needs memory gets one of them mapped at its own address as well, once; from then on it is a matter of a word here who may write to it.

    nobody   the conversation has left. What it wrote is still there
    rows     experts are in it, or may come at any moment
    talk     the conversation's

:attr:`Pages.written` counts how often experts were let into a page, and it counts BEFORE any of them can write. A conversation that comes back claims its pages first and looks at the count afterwards: where it is what it was
when the conversation left, its rows are still there and nothing is copied. Where it is not, the page is zeroed as any new one, and :attr:`Pages.made` says so.

The other way round it is the wait in :meth:`_Rows.decommit_span`: the page is nobody's when the last copy into the row has come to its end, not before. What the conversation still reads or saves is waited for by whoever
releases it (formhp_talks).

WHEN EXPERTS COME. As soon as another conversation computes (:attr:`Pages.lend`); between two questions of one conversation nobody does, and nothing is overwritten. No region is a special one: whoever is over last finds its
rows, whichever it was given. The lend takes what the driver has first and these pages last (:meth:`Pages.order`): what an open conversation has no use for, then those of the conversation that has been over for the longest time,
of each the ones it needs last at first. So they lie in the rows it gives back first, the beginning of the youngest one in the topmost.

THE OTHER ADDRESS. Where a page is mapped twice, the address of the one who does not own it shows the owner's bytes, not the 0xFF of an address without memory. Nobody computes there: a closed conversation is in no round, and
a row above the lend's cut is in no table. The fields a broken row is recognized by (formhp_row_guard looks at the scales) take no part: they have memory of their own and show 0xFF without it.

Third-party projects: CUDA programming guide, "Virtual aliasing support" (two addresses of one page, in order by events). formhp_room_va does the same for a prompt's buffers. Basalt v0.10.0 (MIT) has one allocation for both and
moves a pointer (prefill/lifecycle.cpp); that needs expert rows and tables of one layout. No code taken."""

from __future__ import annotations

import logging
import threading
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np

from flliper.srt.formhp_blocking_sync import may_empty_card

logger = logging.getLogger(__name__)
MARK = "FORMHP-TALKS"
NOBODY, TALK, ROWS = 0, 1, 2


class _Past:
    """What is waited for has happened already."""

    def synchronize(self) -> None:
        pass


PAST = _Past()


class _Side:
    """What a ledger (formhp_arena_vmm.ChunkLedger) calls its arena: the pages both know go through :class:`Pages`, the others straight to the arena."""

    def __init__(self, pages: "Pages", vf: Any):
        self.p, self.vf, self.arena = pages, vf, vf.arena

    def __getattr__(self, name: str) -> Any:
        return getattr(self.arena, name)


class _Talk(_Side):
    def commit_span(self, offset: int, lo: int, hi: int) -> int:
        with self.p.lock:
            i = self.p.page(offset, lo)
            return self.arena.commit_span(offset, lo, hi) if i is None else self.p.come(i)

    def decommit_span(self, offset: int, lo: int, hi: int, *, after: Any = None) -> int:
        self.p.wait(after)
        with self.p.lock:
            if self.p.page(offset, lo) is None:
                return self.arena.decommit_span(offset, lo, hi, after=PAST)
            for i in range(lo // self.p.g, hi // self.p.g):
                self.p.leave(i)
            return hi - lo

    def zero(self, offset: int, n: int) -> None:
        i = self.p.page_at(offset)
        if i is None or self.p.dirty[i]:
            self.vf._zero_va(offset, n)
            self.p.ordered.append(i)

    def settle(self) -> None:
        if self.p.ordered:
            self.vf._zero_through()
        for i in self.p.ordered:                                            # (only what the card took the order for: a page it refused is still what it was)
            if i is not None:
                self.p.dirty[i] = False
        self.p.ordered.clear()


class _Rows(_Side):
    def commit_span(self, offset: int, lo: int, hi: int) -> int:
        with self.p.lock:
            i = self.p.enter((offset, lo // self.p.g))
            return self.arena.commit_span(offset, lo, hi) if i is None else self.p.g

    def decommit_span(self, offset: int, lo: int, hi: int, *, after: Any = None) -> int:
        self.p.wait(after)                                                  # (no copy into these rows is under way behind this)
        g, out, own = self.p.g, 0, []
        with self.p.lock:
            for c in range(lo // g, hi // g):
                if self.p.exit((offset, c)):
                    out += g
                elif own and own[-1][1] == c:
                    own[-1][1] = c + 1
                else:
                    own.append([c, c + 1])
            still = after is None and may_empty_card()
            for a, b in own:
                # None: the card stands still, and says so again at once; only behind that the arena gives pages side by side back in one step. A page thread must not ask it here: the scheduler's thread may have launched a
                # round meanwhile that waits for its word, and stand at this lock (:meth:`Pages.free_bytes`)
                out += self.arena.decommit_span(offset, a * g, b * g, after=None if still and b - a > 1 else PAST)
        return out


class Pages:
    """The pages of ``field`` of the reservation ``talk`` (``talks`` regions of ``len(rank)`` pages, one behind the other; ``rank[i]`` = how early a conversation needs page i of its own, 0 = as soon as it is open), which rows
    of ``rows`` (the reservation of the expert rows) may use in its ``fields``. Both are formhp_arena_vmm.VmmFields. ``lend()``: may an expert have a page nobody owns now."""

    def __init__(self, talk: Any, field: str, rank: Sequence[int], rows: Any, fields: Sequence[str], lend: Callable[[], bool] = lambda: True, wait: Optional[Callable[[], None]] = None, talks: int = 1):
        if talk.granule != rows.granule:
            raise ValueError(f"{MARK}: pages of {talk.granule} and of {rows.granule} bytes")
        self.per = len(rank)
        n = self.per * int(talks)
        self.g, self.off, self.rank, self.lend = int(talk.granule), int(talk.offsets[field]), list(rank), lend
        #: per region when its conversation was over, a number that only grows; 0 = it is open, or never was: nothing there is worth keeping but what it holds
        self.age = [0] * int(talks)
        self._card, self._home, self._expert, self._rows = wait, talk.arena, rows.arena, rows
        #: the part of a level of lent rows that lies in ``fields``
        self.share = sum(rows.sizes[f] for f in fields) / max(1, sum(rows.sizes.values()))
        self.lock = threading.RLock()                                       # behind the ledgers' own, never the other way round
        self.who, self.there = [NOBODY] * n, [False] * n
        self.idle: Set[int] = set()                                         # on the card and nobody's (asked for in every round)
        #: how often experts were let in; that number when the conversation left (-1: whatever is there is not its own)
        self.written, self.left = [0] * n, [-1] * n
        #: it was given to the conversation and is not zero yet
        self.dirty = [False] * n
        #: when what it held was replaced, a number that only grows (:attr:`now`)
        self.made, self.now = [0] * n, 0
        #: page -> (field's offset, page there) where it is mapped a second time, and back
        self.twin: List[Optional[Tuple[int, int]]] = [None] * n
        self.of: Dict[Tuple[int, int], int] = {}
        self.may = frozenset(int(rows.offsets[f]) for f in fields)
        #: pages a conversation is about to take: no expert comes in, and one that leaves gives them back to it
        self.hold: FrozenSet[int] = frozenset()
        #: nothing that is still there is believed any more (:class:`Watch`)
        self.doubt = False
        self.ordered: List[Optional[int]] = []                              # pages the card was told to zero and nobody has waited for (None: of another region); the ledger's lock is held
        self.stats = {"kept": 0, "zeroed": 0, "let_in": 0, "mapped": 0, "split": 0, "made": 0, "to_driver": 0}
        for i in range(n):                                                  # an open conversation has pages already
            if (field, i) in talk.ledger.ref:
                self.there[i], self.who[i], self.made[i], self.now = True, TALK, 1, 1
        side = _Talk(self, talk)
        talk.ledger.arena, talk.ledger.zero, talk.ledger.settle = side, side.zero, side.settle
        rows.ledger.arena = _Rows(self, rows)

    # -- which one
    def page(self, offset: int, lo: int) -> Optional[int]:
        i = lo // self.g
        return i if offset == self.off and 0 <= i < len(self.who) else None

    def page_at(self, at: int) -> Optional[int]:
        return self.page(self.off, at - self.off) if at >= self.off else None

    def wait(self, after: Any) -> None:
        if after is not None:
            after.synchronize()
        elif self._card is not None:
            self._card()
        else:
            import torch

            torch.cuda.synchronize()

    # -- the conversation's side (``lock`` held)
    def come(self, i: int) -> int:
        """The conversation takes page ``i``."""
        if self.there[i] and self.who[i] == ROWS:
            # Experts live there and nobody has asked them to go: the page is theirs from now on, the conversation's address gets another one
            self._split(i)
        if self.there[i]:
            self.who[i] = TALK                                              # (first: from here on nobody is let in. Then the count)
            self.idle.discard(i)
            if self.left[i] == self.written[i] and not self.doubt:
                self.stats["kept"] += 1
                return self.g
        else:
            self._home.commit_span(self.off, i * self.g, (i + 1) * self.g)
            self.there[i], self.who[i] = True, TALK
            self.stats["made"] += 1
        self.now += 1
        self.dirty[i], self.made[i] = True, self.now
        self.stats["zeroed"] += 1
        return self.g

    def leave(self, i: int) -> None:
        """The conversation has left it, and nothing reads or writes it any more."""
        self.who[i], self.left[i], self.dirty[i] = NOBODY, -1 if self.dirty[i] else self.written[i], False
        self.idle.add(i)

    def _split(self, i: int) -> None:
        """What page ``i`` is stays with the rows, the address of the conversation has no memory any more."""
        self.of.pop(self.twin[i], None)
        self._home.decommit_span(self.off, i * self.g, (i + 1) * self.g, after=PAST)
        self.twin[i], self.there[i], self.who[i], self.left[i] = None, False, NOBODY, -1
        self.stats["split"] += 1

    # -- the rows' side (``lock`` held)
    def enter(self, at: Tuple[int, int]) -> Optional[int]:
        """Page ``at`` of the rows needs memory. -> which of ours it has now; None: it needs one of its own."""
        i = self.of.get(at)
        if i is None and at[0] in self.may and self.lend() and self._turn():
            i = min((j for j in self.idle - self.hold if self.twin[j] is None), key=self.order, default=None)
            if i is not None:
                handle, _n = self._home.handle_at(self.off, i * self.g)
                self._expert.commit_span(at[0], at[1] * self.g, (at[1] + 1) * self.g, handle=handle)
                self.twin[i], self.of[at] = at, i
                self.stats["mapped"] += 1
        if i is None:
            return None
        if self.who[i] != NOBODY or i in self.hold or not self.lend():
            self._untwin(i)
            return None
        self.written[i] += 1                                                # (before anybody can write)
        self.who[i] = ROWS
        self.idle.discard(i)
        self.stats["let_in"] += 1
        return i

    def order(self, i: int) -> Tuple[int, int, int]:
        """The smaller, the sooner page ``i`` goes to somebody else."""
        return self.age[i // self.per], -self.rank[i % self.per], -i

    def _turn(self) -> bool:
        """Is what the lend still wants no more than these pages can give? (``coming`` = bytes from here to its target, said by formhp_lend_vmm level by level.)"""
        coming = getattr(self._rows, "coming", None)
        return coming is None or coming * self.share <= self.free_bytes()

    def exit(self, at: Tuple[int, int]) -> bool:
        """No expert is in page ``at`` of the rows any more. -> it was one of ours."""
        i = self.of.get(at)
        if i is None:
            return False
        self.who[i] = NOBODY
        self.idle.add(i)
        if i not in self.hold:
            self._to_driver(i)                                              # (the rows gave it back because the driver needs memory)
        return True

    def _untwin(self, i: int) -> None:
        at = self.twin[i]
        if at is not None:
            self._expert.decommit_span(at[0], at[1] * self.g, (at[1] + 1) * self.g, after=PAST)
            self.of.pop(at)
            self.twin[i] = None

    def _to_driver(self, i: int) -> None:
        self._untwin(i)
        self._home.decommit_span(self.off, i * self.g, (i + 1) * self.g, after=PAST)
        self.there[i], self.left[i] = False, -1
        self.idle.discard(i)
        self.stats["to_driver"] += 1

    # -- asked and told by the conversations (formhp_talks)
    def give(self, nbytes: Optional[int] = None) -> int:
        """Pages nobody owns and nobody is about to take go to the driver (:meth:`order`), until ``nbytes`` have (None = all). -> bytes."""
        out = 0
        with self.lock:
            some = sorted(self.idle - self.hold, key=self.order)
        for i in some:
            if nbytes is not None and out >= nbytes:
                break
            with self.lock:                                                 # (page by page: nobody waits for all of them)
                if i in self.idle and i not in self.hold:
                    self._to_driver(i)
                    out += self.g
        return out

    def free_bytes(self, held: bool = False) -> int:
        """On the card and nobody's. ``held``: only those a conversation is about to take; else only the others."""
        with self.lock:
            n = len(self.idle & self.hold)
            return (n if held else len(self.idle) - n) * self.g

    def missing(self, pages: Sequence[int]) -> int:
        """How many of these the driver has to make for a conversation: they are not there, or experts live in them (:meth:`come`)."""
        with self.lock:
            return sum(1 for i in pages if not self.there[i] or self.who[i] == ROWS)

    def there_in(self, talk: int) -> bool:
        """Has the region pages on the card that are nobody's?"""
        with self.lock:
            return any(i // self.per == talk for i in self.idle)

    def last(self, pages: Sequence[int]) -> int:
        """When what one of these held was replaced last (:attr:`made`)."""
        with self.lock:
            return max((self.made[i] for i in pages), default=0)

    def line(self) -> str:
        with self.lock:
            w = [sum(1 for x, t in zip(self.who, self.there) if t and x == k) for k in (TALK, ROWS, NOBODY)]
        s = self.stats
        return (f"pages {w[0]} the conversation's, {w[1]} with experts, {w[2]} nobody's; taken back unchanged {s['kept']}, zeroed {s['zeroed']}, experts let in {s['let_in']}, mapped twice {s['mapped']}, made anew {s['made']}, "
                f"left to experts for good {s['split']}, to the driver {s['to_driver']}")


class Watch:
    """Are the rows that were taken back without a copy the ones that were saved? A few of each conversation are fetched from the card beside its first round and held against those in host RAM. Nobody waits for it."""

    #: rows looked at each time
    SAMPLE = 64

    def __init__(self, pages: Optional[Pages], event: Callable[[], Any], say: Callable[[], None] = lambda: None):
        self.pages, self.event, self.say = pages, event, say
        self.open: List[Tuple[Any, Any, np.ndarray, str, Optional[np.ndarray], Sequence[Tuple[str, int]]]] = []
        #: ``passed``: rows whoever asks has left out because what is saved is not a copy of these (he counts them)
        self.looked = self.rows = self.wrong = self.passed = 0

    @classmethod
    def sample(cls, n: int, seed: int) -> np.ndarray:
        """int64, ascending: so many of ``n`` rows, others each time, the first and the last always."""
        if n <= cls.SAMPLE:
            return np.arange(n)
        return np.unique(np.concatenate([[0, n - 1], np.random.default_rng(seed).integers(0, n, cls.SAMPLE - 2)]))

    def look(self, on_card: Any, saved: np.ndarray, what: str, at: Any = None, parts: Optional[Sequence[Tuple[Any, int]]] = None) -> None:
        """``on_card``: uint8 [rows, bytes], gathered on the card in front of the first round; ``saved``: the same rows from host RAM (they are copied: the store may give them away). For the line about a wrong one: ``at`` = the
        place of each row, ``parts`` = (name, bytes) of what lies in a row, in this order."""
        host = on_card.to("cpu", non_blocking=True)
        self.open.append((host, self.event(), np.array(saved, np.uint8, copy=True), what, None if at is None else np.array(at, np.int64, copy=True), list(parts or ())))

    def tick(self) -> int:
        """What has arrived is compared. -> so many conversations were wrong."""
        bad = 0
        while self.open and self.open[0][1].query():
            host, _e, saved, what, at, parts = self.open.pop(0)
            got = host.numpy().reshape(saved.shape)
            self.looked, self.rows = self.looked + 1, self.rows + len(saved)
            if not np.array_equal(got, saved):
                bad += 1
                self.wrong += 1
                if self.pages is not None:
                    self.pages.doubt = True
                logger.error("%s WATCH: %d of %d rows of %s that were still on the card are not the ones that were saved (no. %d in %d looks): from now on every conversation is copied from host RAM%s", MARK,
                             int((got != saved).any(1).sum()), len(saved), what, self.wrong, self.looked, self._which(got, saved, at, parts))
        return bad

    #: wrong rows a line names, and bytes it shows of each side
    NAMED, SHOWN = 4, 8

    def _which(self, got: np.ndarray, saved: np.ndarray, at: Optional[np.ndarray], parts: Sequence[Tuple[Any, int]]) -> str:
        """Which rows, where in them, and what stands there: whether they are the first or the last ones, one table's or all of them, a few bits off or somebody else's says who it was. Never raises."""
        try:
            if at is None and not parts:
                return ""
            ends = np.cumsum([0, *(int(n) for _name, n in parts)]) if parts else np.array([0, saved.shape[1]])
            if int(ends[-1]) != saved.shape[1] or (at is not None and len(at) != len(saved)):
                return f" | (a row has {saved.shape[1]} bytes and there are {len(saved)}, the parts named have {int(ends[-1])}, the places are {None if at is None else len(at)})"
            out = []
            rows = np.flatnonzero((got != saved).any(1))
            for r in rows[: self.NAMED].tolist():
                bad = []
                for k, (a, b) in enumerate(zip(ends[:-1].tolist(), ends[1:].tolist())):
                    off = np.flatnonzero(got[r, a:b] != saved[r, a:b])
                    if len(off):
                        f = a + int(off[0])
                        bad.append(f"{parts[k][0] if parts else 'row'} {len(off)} of {b - a} B from byte {int(off[0])} on, card {got[r, f: f + self.SHOWN].tobytes().hex()} saved {saved[r, f: f + self.SHOWN].tobytes().hex()}")
                out.append(f"{'row' if at is None else 'place'} {r if at is None else int(at[r])}: " + ", ".join(bad))
            more = f"; and {len(rows) - self.NAMED} more" if len(rows) > self.NAMED else ""
            span = "" if at is None else f" (looked at {int(at.min())} .. {int(at.max())})"
            return f" | {'; '.join(out)}{more}{span}"
        except Exception as exc:  # noqa: BLE001 -- the verdict stands, only its details are missing
            return f" | (which ones cannot be said: {type(exc).__name__}: {exc})"

    def line(self) -> str:
        return f"watched {self.looked} conversations, {self.rows} rows, wrong {self.wrong}" + (f", {self.passed} rows left out, their copy is another conversation's" if self.passed else "")
