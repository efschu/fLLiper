# SPDX-License-Identifier: Apache-2.0
"""FORMHP-TALKS: what the conversations of a server have on the card, as much of it as each of them needs at the moment.

A recorded round knows its buffers by their addresses. So every conversation a server may have gets a region of addresses at the start, all of one shape, one behind the other: a buffer of conversation c lies c times
:attr:`Talks.step` bytes behind that of conversation 0, and that never changes. Memory is behind an address only while the conversation needs it: it is laid when the conversation is opened, grows with its tokens in chunks,
one of them ahead, and goes back when it is shorter or over. The first conversation is no exception.

A region is made of :class:`Part` s: rows of some bytes, one a so many tokens, and a last row that is written whatever the conversation's length is; or of a fixed size, whole as long as the conversation is open.

WHEN IT IS OVER. :meth:`Talks.save` puts it into host RAM (the model knows how), :meth:`Talks.close` gives its memory back as soon as that has ended and the card is through with its last round. Nothing waits for a clock, and
no round waits for it: a thread of its own does. Whoever asks for the same conversation before that simply keeps it.

ITS PAGES stay on the card when it is over (:meth:`Talks.share`, formhp_talks_pages): experts move into them as soon as another conversation computes, and until then its rows are still there, in whichever region it was.
:meth:`Talks.lost` names the tokens whose rows are not.

THE ROOM OF THE OTHERS. What the plan has booked (``booked`` bytes) and no conversation needs is room for experts: the lend of the 5090's rows (formhp_lend_rows) asks formhp_kv_index_vmm for it, and gives it back when a
conversation wants it. What several take beyond the plan's post is said to the ledger as such. What is on its way to a conversation is free by the driver's word and spoken for (:meth:`Talks.owed_bytes`): the lend, the
prices of the prompts and the pipeline take it off.

WHEN SEVERAL GROW BEYOND THE PLAN'S POST the experts give way first: the lend hears of what they are about to need (:meth:`Talks.over_bytes`) a chunk of tokens before it is needed. When that is not enough either, whoever runs
the conversations says who waits: :meth:`Talks.short` names a conversation that is about to reach the end of its memory without the next chunk having come, :meth:`Talks.fits` says whether one may come (back) without taking
that chunk from anybody. One conversation alone needs neither: the plan has it whole.

WHAT THE OWNER OF THE CARD KEEPS FREE for others (``--rank-user-reserve-mib``; a game, say) is not there for anybody here, not ahead of time, not for a round that needs it now and not for a conversation alone
(:meth:`Talks._lay`, :class:`Kept`). Experts go first; who comes waits as long as somebody else is served, and is refused when he does not fit alone either (formhp_places); an answer that cannot grow ends in front of the end
of its memory.

WHO MAY TOUCH WHAT IS NOT THERE. Nobody. Every address without memory shows one shared page of 0xFF bytes: a read finds no numbers, a write would be lost and seen by all. While a chunk gets its memory its addresses are
nobody's for a moment: a kernel must not load them even if it throws the values away. :meth:`Talks.there` says how far a conversation's memory goes.

WHO WAITS. :meth:`Talks.open` does, for a prompt, before its first piece writes; ``wait=False`` only asks. :meth:`Talks.grow` does not: every round goes through it, one comparison, and when a conversation enters its last
chunk but one the page thread lays the next beside the rounds. The lend has as long as a chunk of tokens takes to make room for it, minutes. A round that finds no memory all the same waits and is counted (``late``): a
defect, not a way. It waits for what the others are giving back as well, before it says that the card has none.

Third-party projects: Basalt v0.10.0 (MIT), include/basalt/core/elastic_array.hpp and kv_pool.hpp: a reserved range whose next pages are mapped as it grows, the K/V takes first and the experts yield. No code; the
reservation, its ledger and the lend are this tree's (formhp_arena_vmm, formhp_kv_index_vmm, formhp_lend_rows)."""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import torch

from flliper.srt.formhp_blocking_sync import wait_done
from flliper.srt.mem_cache.kv_vmm_backing import blocks_wanted, give_blocks, leaving

logger = logging.getLogger(__name__)
MARK, FIELD = "FORMHP-TALKS", "talks"
#: calls of :meth:`Talks.grow` between two looks whether a chunk the card had no room for has some now
AGAIN = 64
#: the ledger's name of what several conversations take beyond what the plan has booked
MORE_NAME = "conversations beyond the plan's post (FORMHP-TALKS)"


class Kept(RuntimeError):
    """The driver has it, and it is what the owner of the card keeps free for others."""


class Part(NamedTuple):
    """One buffer of a conversation: ``rows`` rows of ``width`` bytes, one of them a ``ratio`` tokens; the last row has memory as long as the conversation is open. ``ratio`` 0: all of it has. ``kept``: it belongs to the
    conversation and is saved with it (no: a place to work in)."""

    name: Any
    rows: int
    width: int
    ratio: int
    dtype: torch.dtype
    kept: bool = True


def size_of(parts: Sequence[Part]) -> int:
    """Bytes of a conversation at full length. The parts lie one behind the other: the last row of each beside the first of the next one, which has memory whenever the conversation is open."""
    return sum(p.rows * p.width for p in parts)


def step_of(parts: Sequence[Part], granule: int) -> int:
    """From one conversation to the next: whole pages, so that none of them holds a page of another one."""
    return -(-size_of(parts) // granule) * granule


class Talks:
    """``vf``: the reservation (formhp_arena_vmm.VmmFields) of ``talks`` times :func:`step_of` bytes; ``most`` = the positions a conversation may have, ``chunk`` = tokens that get memory at once, ``booked`` = bytes the plan
    has for them (None = one conversation at full length). Everything but the laying of a chunk ahead happens on the scheduler's thread."""

    def __init__(self, vf: Any, parts: Sequence[Part], most: int, talks: int, chunk: int, booked: Optional[int] = None, worker: Any = None):
        if any(p.ratio and chunk % p.ratio for p in parts):
            raise ValueError(f"{MARK}: a chunk of {chunk} tokens ends inside a row")
        self.vf, self.parts, self.most, self.talks, self.chunk = vf, list(parts), int(most), int(talks), int(chunk)
        #: bytes of one conversation at full length; from one to the next
        self.size, self.step = size_of(parts), step_of(parts, int(getattr(vf, "granule", 1)))
        self.booked = self.size if booked is None else int(booked)
        self._at, at = [], 0
        for p in self.parts:
            self._at.append(at)
            at += p.rows * p.width
        #: tokens a conversation has memory for; that it is to have; None = it is not open
        self.upto: List[Optional[int]] = [None] * self.talks
        self.want = [0] * self.talks
        #: tokens of a prompt that waits for its turn, and whose region it will take
        self.asked: Tuple[int, int] = (0, 0)
        self.late = self.refused = self.laid = self.given = 0
        self.rounds = 0
        #: ``_lock``: whoever lays memory or gives it back, for as long as that takes; ``_tell``: the figures, never longer than it takes to write them. The scheduler's thread takes the first one in :meth:`open` alone
        self._lock, self._tell, self._worker, self._booked = threading.Lock(), threading.Lock(), worker, None
        #: what the page thread lays at the moment, and what it lays behind that: conversation -> {"talk", "tokens", "cancel", "done"}
        self._job: Optional[Dict[str, Any]] = None
        self._todo: Dict[int, Dict[str, Any]] = {}
        self._works = False
        #: rounds of the scheduler since the memory laid for a request that waited has been nobody's
        self._nobodys = 0
        #: who gives memory back beside the rounds; bytes that wait for it; per conversation what has to happen before its region is another one's
        self._out, self.leaving = worker, 0
        self.ends: List[Optional[threading.Event]] = [None] * self.talks
        #: (conversation, tokens, extra key) -> formhp_talks_ram.Saved: how the model puts it into host RAM
        self.saver: Optional[Callable[[int, int, Any], Any]] = None
        #: the pages of the regions are those of lent expert rows as well (:meth:`share`)
        self.pages: Any = None
        #: per conversation: the chunks laid since :meth:`lost` was asked last, and for each chunk what :attr:`Pages.now` was then
        self._fresh: List[set] = [set() for _ in range(self.talks)]
        self._known: Dict[Tuple[int, int], int] = {}
        self._of_chunk: Dict[Tuple[int, int], List[int]] = {}
        #: how many conversations are over, and per region which of them was in it last
        self.over, self._last = 0, [0] * self.talks
        #: bytes: the driver has free at this moment, None = nobody can say; the owner of the card keeps free for others; the largest allocation that gets no second try; the lend gives back when it is asked. (On a card:
        #: :meth:`on_a_card`)
        self.driver: Callable[[], Optional[int]] = lambda: None
        self.kept: Callable[[], int] = lambda: 0
        self.sacred: Callable[[], int] = lambda: 0
        self.lent: Callable[[], int] = lambda: 0
        #: no round is in flight and a prompt lacks so many bytes: experts go now, and are waited for (formhp_scheduler_hooks.lend_give_room)
        self.experts_go: Callable[[int], Any] = lambda _nbytes: None
        #: so many tokens in front of the end of its memory a conversation is :meth:`short`
        self.reach = self.chunk // 8
        #: a round has to have memory now: whoever is over gives his back before this returns, as far as the model holds it up
        self.hurry: Callable[[], None] = lambda: None
        #: a waiting request -> the region its conversation was in, if the model knows; None = any
        self.region_of: Callable[[Any], Optional[int]] = lambda _req: None

    # -- where they are
    def of(self, talk: int, name: Any) -> torch.Tensor:
        """The buffer ``name`` of a conversation, [rows, values a row]."""
        p, at = next((p, at) for p, at in zip(self.parts, self._at) if p.name == name)
        return self.vf.tensor(FIELD, talk * self.step + at, (p.rows, p.width // torch.empty((), dtype=p.dtype).element_size()), p.dtype)

    def all(self, name: Any) -> torch.Tensor:
        """The buffer ``name`` of every conversation, [conversations, rows, values a row]: for a round of several, whose rows carry their conversation. Only what an open one has memory for may be touched."""
        p, at = next((p, at) for p, at in zip(self.parts, self._at) if p.name == name)
        size = torch.empty((), dtype=p.dtype).element_size()
        flat = self.vf.tensor(FIELD, at, (((self.talks - 1) * self.step + p.rows * p.width) // size,), p.dtype)
        return flat.as_strided((self.talks, p.rows, p.width // size), (self.step // size, p.width // size, 1))

    def there(self, talk: int) -> int:
        """So many tokens of the conversation have memory."""
        return self.upto[talk] or 0

    def covers(self, tokens: int) -> int:
        """What a conversation of so many tokens has memory for: whole chunks, and the next one."""
        return min(self.most, (-(-int(tokens) // self.chunk) + 1) * self.chunk)

    def bytes_of(self, tokens: Optional[int]) -> int:
        return 0 if tokens is None else sum((min(int(tokens) // p.ratio, p.rows - 1) + 1 if p.ratio else p.rows) * p.width for p in self.parts)

    def _spans(self, talk: int, a: int, b: int) -> List[Tuple[str, int, int]]:
        """The rows of the tokens [``a``, ``b``) in every part."""
        out = []
        for p, at in zip(self.parts, self._at):
            if not p.ratio:
                continue
            lo, hi, at = a // p.ratio, p.rows - 1 if b >= self.most else b // p.ratio, at + talk * self.step
            if lo < hi:
                out.append((FIELD, at + lo * p.width, at + hi * p.width))
        return out

    def _last_rows(self, talk: int) -> List[Tuple[str, int, int]]:
        """What has memory as soon as the conversation is open: the last rows, and the parts of a fixed size."""
        return [(FIELD, at + talk * self.step + (p.rows - 1 if p.ratio else 0) * p.width, at + talk * self.step + p.rows * p.width) for p, at in zip(self.parts, self._at)]

    def _pages_of(self, spans: Sequence[Tuple[str, int, int]]) -> List[int]:
        g = self.pages.g
        return sorted({i for _f, lo, hi in spans for i in range(lo // g, -(-hi // g))})

    def share(self, rows: Any, fields: Sequence[str], wait: Optional[Callable[[], None]] = None) -> Any:
        """The pages of the regions and those of the expert rows of the reservation ``rows`` (its ``fields``) are the same ones from now on; what an open one has already is among them. -> formhp_talks_pages.Pages"""
        from flliper.srt import formhp_talks_pages as TP

        self._end_jobs()
        g = int(self.vf.granule)
        rank = [self.most] * (self.step // g)
        for a in range(0, self.most, self.chunk):
            for _f, lo, hi in self._spans(0, a, min(self.most, a + self.chunk)):
                for i in range(lo // g, -(-hi // g)):
                    rank[i] = min(rank[i], a)
        for _f, lo, hi in self._last_rows(0):
            for i in range(lo // g, -(-hi // g)):
                rank[i] = 0
        with self._lock:
            self.pages = TP.Pages(self.vf, FIELD, rank, rows, fields, lend=lambda: any(u is not None for u in self.upto), wait=wait, talks=self.talks)
            self._known = {(t, a): self.pages.now for t in range(self.talks) for a in range(0, self.upto[t] or 0, self.chunk) if a not in self._fresh[t]}
        self._hold()
        return self.pages

    def _hold(self) -> None:
        """What the conversations have and are about to need: no expert comes in there."""
        if self.pages is None:
            return
        spans: List[Tuple[str, int, int]] = []
        for t in range(self.talks):
            tokens = max(self.upto[t] or 0, self._wanted(t))
            if tokens:
                spans += self._last_rows(t)
            for a in range(0, tokens, self.chunk):
                spans += self._spans(t, a, min(self.most, a + self.chunk))
            self.pages.age[t] = 0 if self.upto[t] is not None else self._last[t]
        self.pages.hold = frozenset(self._pages_of(spans))

    def lost(self, talk: int) -> List[Tuple[int, int]]:
        """The tokens [a, b) whose rows on the card are not the ones that stood there when this was asked last, whole chunks joined. Who reads a conversation back asks behind :meth:`open`; all the others are still there. On any
        thread. (Asked at the end of an answer it forgets the chunks that came with it: their rows are the conversation's own.)"""
        with self._tell:
            return self._lost(talk)

    def _lost(self, talk: int) -> List[Tuple[int, int]]:
        out: List[Tuple[int, int]] = []
        for a in sorted(self._fresh[talk]):
            if self.pages is not None:
                at = talk, a
                if at not in self._of_chunk:
                    self._of_chunk[at] = self._pages_of(self._spans(talk, a, min(self.most, a + self.chunk)))
                known, last = self._known.get(at, 0), self.pages.last(self._of_chunk[at])
                self._known[at] = last
                if last <= known:
                    continue
            b = min(self.most, a + self.chunk)
            out[-1:] = [(out[-1][0], b)] if out and out[-1][1] == a else [*out[-1:], (a, b)]
        self._fresh[talk].clear()
        return out

    # -- memory
    def _lay(self, talk: int, tokens: int, stop: Optional[Dict[str, Any]] = None) -> Optional[Exception]:
        """Memory up to ``tokens`` (a chunk's end), chunk by chunk (``_lock`` held; ``stop``: another thread's). -> why not, None = it is there."""
        try:
            if stop is not None and stop["cancel"]:
                return None
            if self.upto[talk] is None:
                self._claim(self._last_rows(talk), False)
                self.upto[talk] = 0
            while self.upto[talk] < tokens and not (stop is not None and stop["cancel"]):
                a = self.upto[talk]
                b = min(self.most, a + self.chunk)
                beyond = stop is not None and self.talks > 1 and sum(self.bytes_of(u) for u in self.upto) + self.bytes_of(b) - self.bytes_of(a) > self.booked
                self._claim(self._spans(talk, a, b), beyond)             # (all of it or nothing)
                with self._tell:
                    self.upto[talk] = b
                    self._fresh[talk].add(a)
                    self.laid += 1
            return None
        except Exception as exc:  # noqa: BLE001 -- the card has no room: who needs it says so
            self.refused += 1
            return exc

    def _claim(self, spans: List[Tuple[str, int, int]], beyond: bool) -> None:
        """Memory for ``spans``, all of it or nothing. What the owner of the card keeps free is not taken, whoever asks. ``beyond``: it is laid ahead of time and beyond the plan's post, and leaves what no allocation of the rounds gets
        a second try for as well. Pages nobody is in lie in other regions, for experts, and the driver has not got them: they go to it first."""
        kept, free = self.kept() + (self.sacred() if beyond else 0), None
        if kept > 0:
            free = self.driver()
        if free is not None:
            short = self._from_driver(spans) + kept - free
            if short > 0:
                short -= self.make_room(short)
            if short > 0:
                raise Kept(f"{short:,} bytes of what has to stay free would be taken, {self.kept() >> 20:,} MiB of it kept free for other programs by the owner of the card")
        try:
            with leaving(kept):                                          # (and nobody else of the card's lays a page between this look and ours)
                self.vf.claim_many(spans)
        except Exception:
            if not self.make_room(self._from_driver(spans)):
                raise
            with leaving(kept):
                self.vf.claim_many(spans)

    def _from_driver(self, spans: Sequence[Tuple[str, int, int]]) -> int:
        """Bytes the driver has to give for ``spans``: whole pages, those that are not there or that experts live in."""
        if self.pages is not None:
            return self.pages.missing(self._pages_of(spans)) * self.pages.g
        ref, g = getattr(getattr(self.vf, "ledger", None), "ref", None), int(getattr(self.vf, "granule", 1))
        if ref is None:
            return sum(hi - lo for _f, lo, hi in spans)
        return sum(1 for at in {(f, i) for f, lo, hi in spans for i in range(lo // g, -(-hi // g))} if not ref.get(at)) * g

    def lacks(self, talk: int, tokens: int) -> int:
        """Bytes a conversation of ``tokens`` positions lacks in region ``talk`` until it can be read, what the owner of the card keeps free left alone; 0 = it is there, there is room for it, or nobody can say."""
        have, end = self.upto[talk], min(self.most, -(-int(tokens) // self.chunk) * self.chunk)
        if have is not None and have >= end:
            return 0
        free = self.driver()
        spans = (self._last_rows(talk) if have is None else []) + self._spans(talk, have or 0, end)
        return 0 if free is None else max(0, self._from_driver(spans) + self.kept() - free - (0 if self.pages is None else self.pages.free_bytes()))

    def spare(self, lent: bool) -> Optional[int]:
        """Bytes the card still has for the conversations, at this moment or (``lent``) once the lend has given back what it has: the driver's and the pages nobody is in, less what has to stay free. None = nobody can say. The plan line
        is none of it: it is what a plan aims at, and memory that is free is there to be used."""
        free = self.driver()
        if free is None:
            return None
        lying = 0 if self.pages is None else self.pages.free_bytes() + self.pages.free_bytes(held=True)
        return free + lying - self.kept() - self.sacred() + (self.lent() if lent else 0)

    def short(self, talk: int, end: int) -> bool:
        """Its next rounds, from position ``end`` on, are about to reach the end of its memory: the chunk behind has been asked for long ago, and the card had no room."""
        return self.upto[talk] is not None and self.upto[talk] < min(self.most, int(end) + self.reach)

    def again(self, talk: int) -> None:
        """What was refused is asked for once more, if there is room by now."""
        have = self.upto[talk]
        if have is None or have >= self._wanted(talk):
            return
        room = self.spare(False)
        if room is None or room >= self.bytes_of(min(self.most, have + self.chunk)) - self.bytes_of(have):
            self._ahead(talk)

    def fits(self, talk: int, tokens: int, beside: int = 0) -> bool:
        """There is memory for a conversation of ``tokens`` in region ``talk``, behind that for the next chunk of everybody, and ``beside`` bytes for the pass that reads it: who comes takes nobody's place, and stays for a chunk
        of tokens at least. What the lend has counts: it gives it back when it is asked. Within the plan's post nothing is asked, the pass has one of its own there; one conversation alone always fits."""
        others = [t for t in range(self.talks) if t != talk and self.upto[t] is not None]
        if not others:
            return True
        more = lambda t: min(self.most, max(self.upto[t], self.want[t]) + self.chunk)  # noqa: E731
        will = self.bytes_of(self.covers(tokens)) + sum(self.bytes_of(more(t)) for t in others)
        if will + self.leaving <= self.booked:
            return True
        room = self.spare(True)
        return room is None or will - sum(self.bytes_of(u) for u in self.upto) + int(beside) <= room

    def _end_job(self, talk: int) -> None:
        """Nothing is laid for ``talk`` any more when this returns. What is laid for others goes on, and nobody waits for it."""
        with self._tell:
            job = self._job
            self._todo.pop(talk, None)
        if job is not None and job["talk"] == talk:
            job["cancel"] = True                                         # (it ends behind the chunk in hand)
            wait_done(job["done"])

    def _end_jobs(self) -> List[int]:
        """Nothing is laid for anybody when this returns: who asks waits for memory itself. -> whose has not been laid yet."""
        with self._tell:
            job, left = self._job, list(self._todo)
            self._todo.clear()
        if job is not None:
            job["cancel"] = True
            wait_done(job["done"])
            left.insert(0, job["talk"])
        return left

    def _ahead(self, talk: int) -> None:
        """What is wanted for ``talk`` gets its memory beside the rounds, behind what the page thread is at."""
        tokens = self._wanted(talk)
        with self._tell:
            job = self._job
            if job is not None and job["talk"] == talk and not job["cancel"] and job["tokens"] >= tokens:
                return
            if talk in self._todo:
                self._todo[talk]["tokens"] = tokens
                return
            self._todo[talk] = {"talk": talk, "tokens": tokens, "cancel": False, "done": threading.Event()}
            if self._works:
                return
            self._works = True
        if self._worker is None:
            from flliper.srt.formhp_hostkv import HostKvWorker

            self._worker = HostKvWorker()
        self._worker.run(self._lay_all)

    def _lay_all(self) -> None:
        """The page thread: whatever somebody wants, one conversation behind the other."""
        dev = getattr(self.vf, "dev", None)
        with torch.cuda.device(dev) if dev is not None and torch.device(dev).type == "cuda" else contextlib.nullcontext():                     # (the thread's own current device: the pages are zeroed on it)
            while True:
                with self._tell:
                    job = self._job = self._todo.pop(next(iter(self._todo))) if self._todo else None
                    self._works = job is not None
                if job is None:
                    return
                try:
                    with self._lock:
                        t0, laid = time.perf_counter(), self.laid
                        self._lay(job["talk"], job["tokens"], stop=job)
                        ms, laid = (time.perf_counter() - t0) * 1e3, self.laid - laid
                    if laid:
                        self._say(job["talk"], f"{laid} chunks laid beside the rounds in {ms:.1f} ms")
                except Exception:  # noqa: BLE001 -- a figure or a line; what is wanted is asked for again
                    logger.exception("%s the page thread at conversation %d", MARK, job["talk"])
                finally:
                    job["done"].set()

    def open(self, talk: int, tokens: int, wait: bool = True, beside: bool = False) -> int:
        """There is memory for ``tokens`` positions of ``talk`` when this returns, for the chunk behind them if the card has room; ``wait`` False: the page thread is asked for it. ``beside``: rounds are in flight, no expert can be
        waited for. -> :meth:`there`."""
        have = self.upto[talk]
        if have is not None and have >= min(self.most, tokens) and self.want[talk] >= self.covers(tokens):
            return have
        need = min(self.most, -(-int(tokens) // self.chunk) * self.chunk)
        self.want[talk] = max(self.want[talk], self.covers(tokens))
        self._hold()
        if not wait:
            self.book()
            self._ahead(talk)
            return self.there(talk)
        others = [t for t in self._end_jobs() if t != talk]
        try:
            self._lay_now(talk, tokens, need, beside)
        finally:
            for t in others:
                if self._wanted(t) > (self.upto[t] or 0):
                    self._ahead(t)
        return self.there(talk)

    def _lay_now(self, talk: int, tokens: int, need: int, beside: bool = False) -> None:
        t0 = time.perf_counter()
        with self._lock:
            before = self.upto[talk] or 0
            why = self._lay(talk, self.want[talk])
            if why is not None and (self.upto[talk] or 0) < need:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()                             # (what torch keeps for later is counted as room for a prompt, but no page comes out of it)
                why = self._lay(talk, need)
        if why is not None and (self.upto[talk] or 0) < need:            # (what the others are giving back is on its way: the page thread needs the lock for it)
            self.hurry()
            for end in [e for t, e in enumerate(self.ends) if e is not None and t != talk]:
                wait_done(end)
            with self._lock:
                why = self._lay(talk, need)
            if why is not None and not beside:
                self.experts_go(self.bytes_of(need) - self.bytes_of(self.upto[talk]))
                with self._lock:
                    why = self._lay(talk, need)
            if why is not None:
                raise torch.OutOfMemoryError(f"{MARK}: no memory for a conversation of {tokens} tokens, {self.bytes_of(need) - self.bytes_of(self.upto[talk]):,} bytes are missing ({type(why).__name__}: {str(why)[:200]}): "
                                             "CUDA out of memory")
        self.book()
        if self.upto[talk] > before:
            self._say(talk, f"for {tokens} tokens in {(time.perf_counter() - t0) * 1e3:.1f} ms")

    def take(self, mine: Optional[int] = None) -> Optional[int]:
        """A region that is nobody's: not open, and what was there has left. None = who comes now waits. ``mine``: the one the conversation was in, whose rows may still be there. Else the one whose memory has been laid already
        for the request that waits (:meth:`tick`); else one whose pages are on the card, of the conversation that has been over for the longest time: no expert has to go for them, and the others keep their rows."""
        free = [t for t in range(self.talks) if not self.want[t] and self.closed(t)]
        if mine is not None and mine in free:
            return mine
        return min(free, key=lambda t: (0 if self.asked[1] and self.asked[0] == t else 1, 0 if self.upto[t] is not None else 1, 0 if self.pages is not None and self.pages.there_in(t) else 1, self._last[t], t), default=None)

    def closed(self, talk: int) -> bool:
        """Nothing reads the region of a conversation that is over any more: another one may have it."""
        return self.ends[talk] is None or self.ends[talk].is_set()

    def save(self, talk: int, tokens: int, extra_key: Any = None) -> Any:
        """The conversation goes into host RAM, for whoever goes on with the same tokens and the same ``extra_key``. -> formhp_talks_ram.Saved, at once. What cannot be saved is said there; its memory is released all the same."""
        from flliper.srt.formhp_talks_ram import Saved, all_kept

        if self.saver is None or not tokens:
            return all_kept()
        try:
            return self.saver(talk, int(tokens), extra_key)
        except Exception as exc:  # noqa: BLE001 -- the next question reads it anew
            logger.exception("%s conversation %d of %d tokens is not kept", MARK, talk, tokens)
            bad = Saved()
            bad.done(f"{type(exc).__name__}: {str(exc)[:200]}")
            return bad

    def close(self, talk: int, saved: Any = None, fence: Any = None) -> None:
        """The conversation is over: its memory goes back as soon as ``saved`` has ended and ``fence`` has passed (an event behind its last round, or several). Returns at once. None = whatever the card has been given by then: who
        knows the event says it, for the rounds run on a stream of their own and only the whole card is behind all of them."""
        self.shrink(talk, 0, saved, fence)

    def shrink(self, talk: int, tokens: int, saved: Any = None, fence: Any = None) -> None:
        """``talk`` is a conversation of ``tokens`` positions now (0 = :meth:`close`) and nobody needs what stood behind them: that memory goes back, beside the rounds. No round of it is launched any more that goes there. The
        rounds of the others go on meanwhile, and nothing here waits for them, for their pages or for the card."""
        if not self.want[talk] and not self._is_anything(talk):
            return
        keep = self.covers(tokens) if tokens else 0
        self._end_job(talk)
        had = self.upto[talk]
        self.want[talk] = keep
        if had is None:                                                  # (asked for, and nothing of it was there yet, or the card had no room: nobody wants it any more, the region is free and the room the experts')
            self._hold()
            self.book()
            return
        if had > keep or not keep:
            spans: List[Tuple[str, int, int]] = []
            for a in range(keep, had, self.chunk):
                spans += self._spans(talk, a, min(had, a + self.chunk))              # (as they came: a page two chunks share is counted for each)
            if not keep:
                spans += self._last_rows(talk)
            if not keep:
                self.over += 1
                self._last[talk] = self.over
            self.upto[talk] = keep or None                               # (from here on it is not the conversation's. Asked for again before it has left, it is counted twice and stays)
            n, end = self.bytes_of(had) - self.bytes_of(keep or None), threading.Event()
            with self._tell:
                self.leaving += n
            before, self.ends[talk] = self.ends[talk], end
            self._leave(lambda: self._gone(talk, spans, n, keep, had, saved, fence, before, end))
        self._hold()
        self.book()

    def _is_anything(self, talk: int) -> bool:
        """Memory lies there, or the page thread has been asked for it or is at it."""
        with self._tell:
            job = self._job
            return self.upto[talk] is not None or talk in self._todo or job is not None and job["talk"] == talk and not job["done"].is_set()

    def _leave(self, f: Callable[[], None]) -> None:
        if self._out is None:
            from flliper.srt.formhp_hostkv import HostKvWorker

            self._out = HostKvWorker()
        self._out.run(f)

    def _gone(self, talk: int, spans: Any, n: int, keep: int, had: int, saved: Any, fence: Any, before: Any, end: threading.Event) -> None:
        """Beside the rounds: waits for what still reads the memory, then gives it back."""
        from flliper.srt.formhp_talks_pages import PAST

        try:
            if saved is not None:
                saved.wait()
            for e in fence if isinstance(fence, (list, tuple)) else () if fence is None else (fence,):
                e.synchronize()
            if fence is None and torch.cuda.is_available():
                torch.cuda.synchronize(self.vf.dev)
            if before is not None:
                before.wait()
            with self._lock:
                t0 = time.perf_counter()
                self.vf.release_many(spans, fence=PAST)
                ms = (time.perf_counter() - t0) * 1e3                    # (of the pages alone: not what was waited for in front of them)
                with self._tell:
                    self.leaving -= n
                    self.given += len(range(keep, had, self.chunk))
            why = "" if saved is None or saved.kept() else f", NOT kept ({saved.why})"
            self._say(talk, f"were for {had} before, given back in {ms:.1f} ms{why}")
        except Exception:  # noqa: BLE001 -- the memory stays the region's: it is there for the next conversation, and in the books
            logger.exception("%s the memory of conversation %d was not given back", MARK, talk)
        finally:
            end.set()

    def grow(self, talk: int, end: int) -> None:
        """In front of every round: it writes and reads rows of the positions below ``end``."""
        self.rounds += 1
        have = self.upto[talk]
        if self.covers(end) > self.want[talk]:
            self.want[talk] = self.covers(end)
            self._hold()
            self.book()                                                  # (from here on the lend knows that this room goes)
            self._ahead(talk)
        elif have is not None and have < self.want[talk] and self.rounds % AGAIN == 0:
            self._ahead(talk)
        if have is None or have < end:
            self.late += 1
            if self.late <= 8 or self.late % 256 == 0:
                logger.error("%s a round up to position %d found memory for %s only and waits for it (no. %d): a chunk ahead was asked for %d tokens ago", MARK, end, have, self.late, self.chunk)
            self.open(talk, end, beside=True)

    # -- told by the scheduler, asked by the lend, the prompts' prices and the ledger
    def tick(self, sched: Any) -> None:
        """Every turn of the scheduler (formhp_kv_index_vmm.tick), in front of the lend's: a prompt that waits while no request runs is the next one here. What it needs is no room for experts any more, and its memory is on the
        way before its price is worked out."""
        if blocks_wanted() and give_blocks():                            # (the page thread could not do it itself; what it was refused is asked for again)
            for t in range(self.talks):
                self.again(t)
        asked, at = 0, 0
        waiting, running = getattr(sched, "waiting_queue", None), getattr(getattr(sched, "running_batch", None), "reqs", None)
        if waiting:
            at = self.take(self.region_of(waiting[0])) if self.talks > 1 else None if running else 0
            asked = 0 if at is None else len(getattr(waiting[0], "origin_input_ids", None) or ()) + len(getattr(waiting[0], "output_ids", None) or ())
        if (at or 0, asked) != self.asked:
            at = at or 0
            self.asked = (at, asked)
            self._nobodys = 0
            self._hold()
            if self.pages is not None and asked and not running and self.pages.free_bytes():
                self._leave(self.pages.give)                             # (of others that were here before: the prompt's passes need the driver's memory, no expert can come now)
        elif self.talks > 1:
            self._nobodys += 1
            if self._nobodys == AGAIN:                                   # (the request went away, or into another region: what was laid for it is room again)
                for t in range(self.talks):
                    if not self.want[t] and self._is_anything(t) and not (asked and t == at):
                        last = self._last[t]
                        self.shrink(t, 0, fence=())                      # (nothing has been launched there)
                        self._last[t] = last
        if asked and self._wanted(at or 0) > (self.upto[at or 0] or 0):
            self._ahead(at or 0)                                         # (in every turn: what was refused in one has room in another, when experts have gone)
        if self._booked != self._held():
            self.book()

    def _wanted(self, talk: int) -> int:
        return max(self.want[talk], self.covers(self.asked[1]) if self.asked[1] and self.asked[0] == talk else 0)

    def _held(self) -> int:
        """Bytes that are taken or as good as taken."""
        return sum(self.bytes_of(max(self.upto[t] or 0, self._wanted(t))) for t in range(self.talks) if self.upto[t] is not None or self._wanted(t))

    def idle_bytes(self) -> int:
        """What the plan has booked for the conversations and none of them needs: room for experts."""
        return max(0, self.booked - self._held() - self.leaving)

    def over_bytes(self) -> int:
        """What several conversations have, or are about to get, beyond the plan's post: the lend has so much less than the posts it was planned with (formhp_kv_index_vmm.idle_mib_for_lend)."""
        return max(0, self._held() + self.leaving - self.booked) if self.talks > 1 else 0

    def owed_bytes(self) -> int:
        """What is on its way to the card: free by the driver's word, or about to be, and somebody's."""
        return max(0, self._held() - sum(self.bytes_of(u) for u in self.upto) - (0 if self.pages is None else self.pages.free_bytes(held=True)))

    def parked_bytes(self) -> int:
        """On the card, not free by the driver's word, and an expert may have it now."""
        return 0 if self.pages is None or not self.pages.lend() else self.pages.free_bytes()

    def make_room(self, nbytes: int) -> int:
        """A prompt's pass is about to be launched and the driver is short of so much: pages nobody owns go to it. -> bytes."""
        return 0 if self.pages is None or nbytes <= 0 else self.pages.give(int(nbytes))

    def device_bytes(self) -> int:
        """What the reservation has of the card."""
        return int(self.vf.committed_bytes()) + (0 if self.pages is None else self.pages.free_bytes() + self.pages.free_bytes(held=True))

    def book(self) -> None:
        """The room that is lent, or what goes beyond the plan's post, in the ledger."""
        self._booked = held = self._held()
        try:
            from flliper.srt import formhp_kv_index_vmm as KI
            from flliper.srt import formhp_vram_ledger as L

            L.hold(KI.ROOM_NAME, max(0, self.booked - held) / KI.MIB, lent=True)
            if self.talks > 1:
                L.hold(MORE_NAME, max(0, held - self.booked) / KI.MIB, lent=True)
        except Exception:  # noqa: BLE001 -- the books follow, they do not decide
            logger.debug("%s not booked", MARK, exc_info=True)

    def on_a_card(self) -> "Talks":
        """Who says what the card has: the driver, and formhp_vram_rest and the lend by their own reckoning."""
        from flliper.srt import formhp_kv_index_vmm as KI
        from flliper.srt import formhp_lend_rows as LR
        from flliper.srt import formhp_vram_rest as R

        def driver() -> Optional[int]:
            try:
                return int(torch.cuda.mem_get_info(self.vf.dev)[0])
            except Exception:  # noqa: BLE001 -- nobody can say: the driver refuses what it has not got
                logger.debug("%s the driver does not say what it has", MARK, exc_info=True)
                return None

        self.driver, self.kept, self.sacred = driver, lambda: int(R.user_reserve_mib() * 2**20), lambda: int(R.no_second_try_mib() * 2**20)
        self.lent = lambda: max(0, LR.returnable_bytes() - KI.room_bytes())
        return self

    def _say(self, talk: int, why: str) -> None:
        if self.pages is not None:
            why = f"{why}; {self.pages.line()}"
        logger.info("%s conversation %d has memory for %d of %d tokens (%.0f MiB), %s; %.0f MiB are room for experts; so far %d chunks laid, %d given back, %d refused, %d rounds waited", MARK, talk, self.upto[talk] or 0,
                    self.most, self.bytes_of(self.upto[talk]) / 2**20, why, self.idle_bytes() / 2**20, self.laid, self.given, self.refused, self.late)
