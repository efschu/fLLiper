# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1: what a conversation leaves behind, so that the next question reads only its own new tokens.

A conversation's state stands in the model (:class:`deepseek_v41.V41State`, on a card :class:`deepseek_v41_step.Fixed`). Two kinds of it are kept:

* The compressed rows and index keys, 1 040 bytes a token. They only ever grow at the end, so the ones in front of any place are right for every conversation that begins with the same tokens. They go to
  host RAM as soon as an answer is over (:meth:`Keeper.leave`), beside whoever comes next, and once they are there the conversation's place on the card is free. The next question brings back what no
  longer stands there while the scheduler is still at it (:meth:`Keeper.expects`), or in front of its first block. There is as much host RAM for them as the runtime's tree has tokens;
  ``FLLIPER_DS41_KEEP_ROWS_MIB`` = no more than that, and what was used longest ago goes first.
* The small rest at one place (:class:`Anchor`): the raw rows of every block's window, the drafter's. Written over with every token, so it is copied at places a later prompt is likely to share: the end
  of a prompt, the end of an answer, now and then between the pieces of a long prompt. 2.9 MiB, made when it is copied and not before. ``FLLIPER_DS41_KEEP_ANCHORS`` (512, 1.5 GiB if there are so many):
  the conversation used longest ago goes with its own for more of them, and one conversation has :data:`OWN` at the most. The rows are numbers of
  the model's own format (fp8 e4m3 times a power of two a 32 values) and are kept as that; that they come back bit for bit is looked at every time, one that does not is kept in bf16 or as it is.

Which tokens the rows of a place belong to is the runtime's business: its radix tree (:class:`flliper.srt.mem_cache.state_radix_cache.StateRadixCache`) knows them by its pages of two tokens, a compressed
group each. A prompt is taken up at the last place in front of its end that has an anchor on its path in the tree. The chat template turns the ``<think>`` at a prompt's end into ``</think>`` in the
next one, so an anchor carries :data:`BACK` rows more than the window and serves every page of its last tokens, not only its end. Between two pieces of a prompt the upper blocks have computed nothing
yet: such an anchor serves only where at least the tokens they need are still to come (:meth:`deepseek_v41.V41Text.owed`).

What the card has to have for it. The rows, the windows between two pieces and the drafter's stand from the start on, in the plan's posts (:func:`deepseek_v41_step.standing_rows`). The rows go straight from
the tables and into them, nothing is made on the card for that (deepseek_v41_home). Every copy of the small state is made inside a prompt's pass, :meth:`Keeper.begin` in front of its first block and
:meth:`Keeper.piece` behind its last one, 8 MiB at once at the most: its memory is empty then, and what it takes is the piece's price. Nothing is made beside it, and nothing made in it stays.
The tree's lists of places are a post beside a pass (``formhp_chunk_fit.tree_lists_bytes``), those it keeps 8 bytes a token in the plan.

What holds the answers right: a place is used only if the model's own record of the tokens it has computed says the same as the tree, by number and by checksum, and if every row in front of it is there.
Anything else -- a prompt given up half-way, a pass that failed -- is a prompt read from an earlier place, or from its first token. A beginning may break off at any step (the card has no room for a copy)
and be tried again, or somebody else may come next: a page counts as kept when all of it is, the tables are nobody's while they are written over, and a request has a state here only once it is whole.
SEVERAL CONVERSATIONS AT ONCE. Each has a place on the card (:class:`Seat`): its tables, its rings, what the keeper knows of it. Whatever is done here is done about one of them (:meth:`Keeper.about`), and nothing that is done for one
waits for another one's copies: a job nobody has begun yet is taken back and done at once, on a way of its own. A prompt gets its place in front of its admission (:meth:`Keeper.room`): the first one if nobody computes, the one its conversation still stands in, or
the one that has rested longest; while others compute it stays in the queue until its memory and its rows are there. Rows that stand in another place are copied from there, on the card.
WHEN THE CARD HAS NO ROOM for the next chunk of somebody's rows, and the experts have given what they have to give, a prompt that waits gives its memory back, and then the conversation that began last waits (:meth:`Keeper.pauses`): its
rows go to host RAM like those of an answer that is over, and the runtime reads it again, first of all, when it fits with room to go on (formhp_places). That is decided some thousand tokens before anybody's memory ends, and
its copies run beside the others' rounds. Until then nobody's rows take the place of its own in host RAM, however full that gets (:attr:`Keeper.paused`): it is an answer that is being given, and would be read from its beginning.

Rows are copied by one thread of the keeper's own, one job at a time; the books are the scheduler's thread's alone, and it writes a job into them when it finds it ended (:meth:`Keeper._land`).

Fremdprojekte: the tree is SGLang's (Apache-2.0, in this repository), the anchors follow its Mamba tree and FORMHP-GDN. How others keep this very model (read, nothing taken): DeepSeek's own
deployment (DeepInfer, doc/inference_deployment_qa.md) stores the compressed rows and, in host RAM, the windows of the lower 20 blocks at every 128th token, 528 bytes a row as here; where they are
missing it computes the last 128 tokens anew, and the upper blocks compute the last 128 tokens of every prompt only. Both are approximations (2 560 would be exact). SGLang keeps no window and computes
128 tokens anew at every hit, switched off by default. Here the upper blocks' windows are kept, too: nothing is approximated and nothing computed twice. llama.cpp keeps checkpoints of a slot's state
(``--ctx-checkpoints``), one conversation a slot."""

from __future__ import annotations

import contextlib
import logging
import os
import threading
import time
import types
import zlib
from math import lcm
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch

from flliper.srt import formhp_places
from flliper.srt.formhp_talks_pages import Watch
from flliper.srt.formhp_talks_ram import NoRoom, Saved, Store, pinned
from flliper.srt.models.deepseek_v41_home import Home, runs

logger = logging.getLogger(__name__)

ENV, ENV_ROWS, ENV_ANCHORS = "FLLIPER_DS41_KEEP", "FLLIPER_DS41_KEEP_ROWS_MIB", "FLLIPER_DS41_KEEP_ANCHORS"
#: 0 (read every time) = a conversation that has its answer keeps its place on the card until somebody else comes
ENV_LEAVES = "FLLIPER_DS41_KV_LEAVES"
#: tokens in front of an anchor's end at which it serves as well
BACK = 8
#: positions the rings of a round need more for that at the end of an answer (what the rounds behind it have written is theirs: deepseek_v41_step.standing_rows), and it may end inside a page
SPARE = BACK + 2
#: between the pieces of a prompt: tokens from one anchor to the next, at least, and at least a quarter of what lies in front of it
APART = 4096
#: blocks whose windows go over the bus at once
BLOCKS = 8
#: anchors one conversation has at the most, the one used longest ago goes first
OWN = 48
#: addresses in host RAM for the rows of so many conversations at full length (memory comes with the rows: what the tree does not keep takes none), at the least: twice as many as there may be at once
TALKS = 8
#: ``FLLIPER_DS41_KEEP_PINNED`` (0): 1 = the rows in host RAM are pages of the driver's, which the card copies from by itself, as before. A 5090's driver takes 122 to 123 GiB of page-locked memory in all, the experts in RAM and the
#: other cards' memory stand at 119 of them, and these rows may be 10 GB: ordinary memory instead, by way of two page-locked buffers (``deepseek_v41_home``). 100 000 tokens come back in some 10 ms more than the 4 they took.
ENV_PINNED = "FLLIPER_DS41_KEEP_PINNED"


#: this process's store of rows (:func:`bytes_to_come`)
_STORES: List[Any] = []


def bytes_to_come() -> int:
    """What the rows in host RAM may still ask the driver for (``formhp_registered.to_come``): nothing, unless they are its pages (:func:`page_locked`), then all the places there may be."""
    return sum(max(0, sum(s.sizes) - s.nbytes()) for s in _STORES if s.direct)


def page_locked() -> bool:
    return os.environ.get(ENV_PINNED, "").strip().lower() in ("1", "true", "on", "yes")


#: seconds a prompt's rows wait for their memory on the card at the most before its beginning sees to them itself
PATIENCE = 2.0
#: turns of the scheduler until a prompt the card had no room for is asked about again
LOOK_AGAIN = 8
#: what the runtime's tree has on the card of a token for as long as it keeps it: its place in the token pool (int64)
LIST_BYTES = 8
_E4M3 = 32                                                          # values that share a scale


def on() -> bool:
    return os.environ.get(ENV, "1").strip().lower() not in ("0", "false", "off", "no")


def leaves_on() -> bool:
    return os.environ.get(ENV_LEAVES, "1").strip().lower() not in ("0", "false", "off", "no")


# ---- a window's rows ------------------------------------------------------------------------------------------------------------------------------
def pack_e4m3(x: torch.Tensor) -> torch.Tensor:
    """uint8 [.., 33 a 32 values] of fp32 [.., D]: fp8 e4m3 and the exponent of their scale, the smallest that holds the largest of them."""
    y = x.unflatten(-1, (-1, _E4M3))
    m, e = torch.frexp(y.abs().amax(-1, keepdim=True))                    # the largest = m 2^e, m in [0.5, 1); 448 = 0.875 2^9 is the largest e4m3
    k = torch.where(m == 0, torch.zeros_like(e), torch.where(m <= 0.875, e - 9, e - 8)).clamp(-127, 127)
    return torch.cat([torch.ldexp(y, -k).to(torch.float8_e4m3fn).view(torch.uint8).flatten(-2), k.squeeze(-1).to(torch.int8).view(torch.uint8)], -1)


def unpack_e4m3(p: torch.Tensor) -> torch.Tensor:
    n = int(p.shape[-1]) * _E4M3 // (_E4M3 + 1)
    codes = p[..., :n].contiguous().view(torch.float8_e4m3fn).float().unflatten(-1, (-1, _E4M3))
    return torch.ldexp(codes, p[..., n:].contiguous().view(torch.int8).int()[..., None]).flatten(-2)


FORMS = {"fp8": (pack_e4m3, unpack_e4m3), "bf16": (lambda x: x.to(torch.bfloat16), lambda x: x.float()), "fp32": (lambda x: x.clone(), lambda x: x)}


class Stopped(Exception):
    """Somebody else has something more urgent for the keeper's thread."""


def freeze(blocks: Sequence[torch.Tensor], at: Optional[torch.Tensor] = None, stop: Callable[[], bool] = lambda: False) -> Tuple[str, torch.Tensor]:
    """The rows (``at``: these of them) of some blocks, as many of each, on the host [blocks, rows, ..]: in the smallest form all of them come back from bit for bit. (:data:`BLOCKS` blocks at a time, 6.9 MiB of
    the card meanwhile.)"""
    for form, (there, back) in FORMS.items():
        got, same = [], []
        for a in range(0, len(blocks), BLOCKS):
            if stop():
                raise Stopped
            x = torch.stack([(w if at is None else w.index_select(0, at)).float() for w in blocks[a: a + BLOCKS]])
            p = there(x)
            same.append((back(p).view(torch.int32) == x.view(torch.int32)).all())
            got.append(p.cpu())
        if form == "fp32" or bool(torch.stack(same).all()):
            return form, torch.cat(got)
    raise AssertionError


class Anchor:
    """The small state of a conversation behind its first ``at`` tokens. ``sums``: the places it serves -> the checksum of the tokens in front of them. ``rows``: every block's raw rows of the positions from
    ``low`` on; ``whole`` = the upper blocks', too. ``rows`` None: it is the end of the last answer and still stands in the rings on the card. ``marks``: how many places of the tree point here."""

    __slots__ = ("at", "low", "whole", "sums", "form", "rows", "drafts_form", "drafts", "marks", "dead")

    def __init__(self, at: int, low: int, whole: bool, sums: Dict[int, int]):
        self.at, self.low, self.whole, self.sums = int(at), int(low), bool(whole), sums
        self.form, self.drafts_form = "fp8", "fp8"
        self.rows: Optional[torch.Tensor] = None                            # [blocks, rows, ..] in ``form``
        self.drafts: Optional[torch.Tensor] = None                          # [the drafter's stages, rows, ..]
        self.marks, self.dead = 0, False

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.rows, self.drafts) if t is not None)


class _Past:
    """An event that is over (no card)."""

    @staticmethod
    def query() -> bool:
        return True


class _Job:
    """Rows on their way: the pages ``pages``, on the card at ``at``, in host RAM at ``to``; ``back`` = from there. ``lost``: the tokens [a, b) whose rows on the card are not what they were.
    ``memory``, ``seconds``: what the wait for memory on the card and the copy took. ``anchor``: no rows, but the end of an answer out of the rings, ``got`` = (its rows' form, they, the drafter's form, they)."""

    __slots__ = ("pages", "at", "to", "back", "lost", "saved", "error", "memory", "seconds", "stop", "anchor", "got", "go", "turn")

    def __init__(self, pages: np.ndarray, at: np.ndarray, back: bool):
        self.pages, self.at, self.back = pages, at, back
        self.to: Optional[np.ndarray] = None
        self.lost: List[Tuple[int, int]] = []
        self.saved, self.error, self.memory, self.seconds, self.stop = Saved(), None, 0.0, 0.0, False
        self.anchor: Optional[Anchor] = None
        self.got: Any = None
        #: what is to be done, by the way it is given; who has this first does it (the keeper's thread, or whoever cannot wait for it)
        self.go: Callable[[Home], None] = lambda _home: None
        self.turn = threading.Lock()

    def run(self, home: Home) -> None:
        try:
            self.go(home)
        except Exception as exc:  # noqa: BLE001 -- who finds the job ended says so
            self.error = exc
        self.saved.done("" if self.error is None else f"{type(self.error).__name__}: {str(self.error)[:200]}")


class Seat:
    """A place on the card (``talk``: which one) and the conversation that has it, or had it last."""

    __slots__ = ("talk", "ids", "n", "card", "n_card", "stood", "fresh", "end", "req", "st", "was", "last", "left", "may_close", "fetched", "waited", "took", "closed", "came", "whose", "same", "job", "asker", "used")

    def __init__(self, talk: int, positions: int, pages: int):
        self.talk = int(talk)
        #: the tokens the conversation is made of, as the model has computed them
        self.ids, self.n = np.zeros(positions, np.int64), 0
        self.card, self.n_card = np.full(pages, -1, np.int32), 0            # place in the tables -> the page whose rows stand there
        self.stood = np.full(1, -1, np.int32)                               # page of the runtime's pool -> where it stood here (``card`` says whether it still does)
        self.fresh: List[Anchor] = []                                       # not in the tree yet
        self.end: Optional[Anchor] = None                                   # the one that still stands in the rings
        self.req = self.st = self.was = None                                # ``was``: the state a pass under way began on
        self.last = 0
        #: it has said its answer; its place may go back; whom rows were fetched for; ms the last beginning waited for rows
        self.left, self.may_close, self.fetched, self.waited = False, False, None, 0.0
        #: of the rows fetched for the prompt at hand: seconds for memory, for the copy
        self.took = (0.0, 0.0)
        #: its place has been given back since; the places on the card whose rows have come from host RAM since
        self.closed, self.came = False, np.zeros(0, np.int64)
        #: of the conversation that has left: its tokens, extra key and pages (for ``on_anchor``)
        self.whose: Any = None
        #: place in the tables -> its rows are, byte for byte, the ones in host RAM: they went there from here, or came from there. (A page two conversations begin with is kept once, as the first of them has computed it. The
        #: second one computes it anew if it has no place to go on from, in passes of another width, and some of its values round the other way: both are right, and nothing is to be learnt from comparing them)
        self.same = np.zeros(pages, bool)
        #: its rows on their way; the waiting request that will have the place; when a conversation began here last
        self.job: Optional[_Job] = None
        self.asker: Any = None
        self.used = 0

    def runs(self) -> bool:
        """A request has it that is not over."""
        return self.req is not None and not self.left


class Keeper:
    """``m``: the model (deepseek_v41_server) with its fixed buffers. The runtime's tree asks and tells (:meth:`serves`, :meth:`there`, :meth:`stands`, :meth:`anchors`, :meth:`forget`), the model
    begins its prompts here (:meth:`begin`) and says what it has computed (:meth:`heard`, :meth:`piece`)."""

    def __init__(self, m: Any, rows_mib: Optional[float] = None, anchors: Optional[int] = None, worker: Any = None):
        c, f = m.text.cfg, m.fixed
        #: conversations there may be at once
        self.talks = int(getattr(f, "talks", 1))
        self.several = self.talks > 1
        self.m, self.fixed, self.cfg, self.tree = m, f, c, None
        self.most = max(2, int(os.environ.get(ENV_ANCHORS, "512") if anchors is None else anchors))
        #: tokens of a page: whole groups of every source
        self.page = lcm(*(c.ratios[s] for s in c.kv_sources))
        #: (source, its groups a page, bytes of a row, of a key)
        self.parts = [(s, self.page // c.ratios[s], int(f.rows[s].shape[1]), int(f.keys[s].shape[1])) for s in c.kv_sources]
        self.width = sum(g * (r + k) for _s, g, r, k in self.parts)
        mib, pages = os.environ.get(ENV_ROWS, "").strip() if rows_mib is None else rows_mib, (f.ctx + f.wide) // self.page
        #: pages host RAM has places for
        self.places = max(TALKS, 2 * self.talks) * pages if mib == "" else int(float(mib) * 2**20) // self.width
        cuda = f.window.device.type == "cuda"
        store = Store(max(1, self.places), [w for _s, g, r, k in self.parts for w in (g * r, g * k)], driver=pinned(f.window.device.index or 0) if cuda and page_locked() else None)
        _STORES[:] = [store]
        laid = lambda rows, keys: [t.view(torch.uint8)[: pages * g].view(pages, -1) for s, g, _r, _k in self.parts for t in (rows[s], keys[s])]  # noqa: E731
        self.home = Home(laid(f.rows, f.keys), store)
        #: per place the way of the keeper's thread, and that of the scheduler's (with one place nobody is ever on both)
        self.homes, self.near = [self.home], [self.home]
        if self.several:
            kinds = lambda t, k: {s: f._all[k, s][t] for s in c.kv_sources}  # noqa: E731
            sets = [laid(kinds(t, "rows"), kinds(t, "keys")) for t in range(self.talks)]
            self.home = Home(sets[0], store)
            self.homes = [self.home] + [Home(x, store, self.home) for x in sets[1:]]
            first = Home(sets[0], store)
            self.near = [first] + [Home(x, store, first) for x in sets[1:]]
        #: who runs the jobs (a card: a thread of its own; None there = made when it is asked for first)
        self.worker = worker
        #: where the passes and rounds run (a card)
        self.stream: Any = None
        #: told on the scheduler's thread what is in host RAM now, for whoever takes it further (the disk tier): (pages, their places in the store); (an anchor of the tree with its rows, the tokens in front of it, their
        #: extra key, their pages). An anchor's tensors are never written again
        self.on_rows: Optional[Callable[[np.ndarray, np.ndarray], None]] = None
        self.on_anchor: Optional[Callable[[Anchor, np.ndarray, Any, np.ndarray], None]] = None
        self.seats = [Seat(t, f.ctx + f.wide, f.ctx // self.page + 1) for t in range(self.talks)]
        #: turns of the scheduler; the waiting request the card had no room for, and in which of them it was asked
        self.turns, self.denied = 0, (None, 0)
        #: who runs the turns: it knows what a pass takes
        self.sched: Any = None
        #: somebody who computes is about to reach the end of his memory (:meth:`pauses`)
        self.tight = False
        #: whose answers wait: [request, the end of its path in the tree, which is held; None = the tree has not got it yet]
        self.paused: List[List[Any]] = []
        if self.several and f.tables is not None:
            f.tables.hurry, f.tables.reach = self._hurry, max(f.tables.reach, 4 * f.wide)          # (no fewer than the rounds that may be under way write)
        #: the one everything here is about at the moment (:meth:`about`)
        self.now = self.seats[0]
        self.count = {k: 0 for k in ("prompts", "taken_up", "tokens", "kept", "saved", "loaded", "ahead", "beside", "stood", "unlike", "refused", "paused", *FORMS)}
        #: where a conversation may find its rows on the card as it left them (formhp_talks_pages), some of them are looked at each time
        shared = getattr(f.tables, "pages", None)
        self.watch = None if shared is None else Watch(shared, lambda: torch.cuda.current_stream().record_event() if cuda else _Past())
        self.reset()

    def reset(self) -> None:
        """Nothing is kept of anybody."""
        for a in getattr(self, "held", ()):
            a.dead, a.rows, a.drafts = True, None, None
        for s in self.seats:
            with self.about(s):
                if self.job is not None:
                    self._land(True)
        if hasattr(self, "place"):
            self.home.store.back(self.place[self.place >= 0])
        self.place = np.full(1, -1, np.int32)                               # page of the runtime's pool -> where it stands in the store
        self.held: Dict[Anchor, None] = {}                                  # (the one used last at the end)
        self.asked, self.began, self.paused = None, 0, []
        self.seats[:] = [Seat(s.talk, len(s.ids), len(s.card)) for s in self.seats]
        self.now = self.seats[self.now.talk]

    # -- whose place it is
    @contextlib.contextmanager
    def about(self, seat: Seat) -> Iterator[Seat]:
        """What is done in here is about the conversation in ``seat``. (The scheduler's thread.)"""
        was, self.now = self.now, seat
        try:
            yield seat
        finally:
            self.now = was

    def of(self, req: Any) -> Optional[Seat]:
        """The place whose conversation is this request's; None = the model has not begun it, or it has left."""
        return next((s for s in self.seats if s.req is req and req is not None and not s.left), None)

    def talk_of(self, req: Any) -> int:
        """The place a request has, or gets now."""
        if not self.several:
            return 0
        s = self.of(req) or self._promised(req) or self._choose(req) or next((s for s in self.seats if not s.runs()), None)          # (the last: promised to one the queue has put behind this one, who gets another)
        if s is None:
            raise RuntimeError(f"DeepSeek-V4.1: all {self.talks} places on the card are taken, and a prompt was admitted")
        if s.req is not req:
            s.asker = req
        return s.talk

    def _promised(self, req: Any) -> Optional[Seat]:
        return next((s for s in self.seats if s.asker is req and req is not None), None)

    def seat_of(self, req: Any) -> Optional[Seat]:
        """The place a waiting prompt has been promised."""
        return self._promised(req)

    def _choose(self, req: Any) -> Optional[Seat]:
        """For a prompt that has none: the first place if nobody computes (whoever is alone there has rounds that ask for no index, deepseek_v41_step), else where most of its conversation still stands, else the place that has
        rested longest. None = every one is taken, or is just being given back."""
        t, free = self.fixed.tables, [s for s in self.seats if s.asker is None and not s.runs()]
        if not free:
            return None
        if free[0].talk == 0 and not any(s.runs() for s in self.seats):
            return free[0]                                                  # (what stands in another one is copied from there, on the card)
        pages = self.tree.known(req)

        def same(s: Seat) -> int:
            n = min(len(pages), s.n_card)
            eq = s.card[:n] == pages[:n]
            n = n if eq.all() else int(eq.argmin())
            return n if 2 * n >= s.n_card else 0                            # (a system prompt many begin with is nobody's place)

        mine = max(free, key=same)
        if same(mine):
            return mine
        free = [s for s in free if t is None or t.closed(s.talk)]
        return min(free, key=lambda s: s.used, default=None)

    def room(self, req: Any) -> Optional[int]:
        """The place a waiting prompt may be read into now; None = it stays in the queue. It is asked again every turn of the scheduler. While others compute, memory and rows come beside their rounds, and only then it is admitted:
        its pass holds everybody up."""
        if not self.several:
            return 0
        s = self._promises(req)
        if s is None:
            return None
        if not any(o.runs() for o in self.seats) and (self.fixed.tables is None or not self.fixed.tables.kept()):
            return s.talk                                                   # (alone it is read at once, and its beginning waits for its memory; where somebody keeps memory free for others that has to have come)
        with self.about(s):
            self._land(False, True)
            t, need = self.fixed.tables, length(req)
            if self.job is not None and self.job.anchor is None:
                return None
            if t is not None and t.there(s.talk) < min(t.most, need):
                t.open(s.talk, need, wait=False)
                return None
        return s.talk

    def _promises(self, req: Any) -> Optional[Seat]:
        """The place that is promised to the next prompt, from now on or already. None = there is none, or the card has no room for it beside those who compute."""
        s = self._promised(req)
        if s is not None:
            return s
        t, free, beside = self.fixed.tables, [o for o in self.seats if o.asker is None and not o.runs()], any(o.runs() for o in self.seats)
        fits = lambda some: t is None or not beside or not self.tight and any(t.fits(o.talk, length(req), need) for o in some)  # noqa: E731
        if not free or beside and self.denied[0] is req and self.turns - self.denied[1] < LOOK_AGAIN:
            return None
        need = formhp_places.pass_bytes(self.sched, req) if beside and t is not None and not self.tight else 0
        if not fits(free):                                                  # (the card is asked first: the tree's answer about a long conversation takes longer than a turn may)
            self.denied = req, self.turns
            return None
        s = self._choose(req)
        if s is None:
            return None
        need = formhp_places.pass_bytes(self.sched, req, now=True) if beside and t is not None else 0
        if not fits([s]):
            self.denied = req, self.turns
            return None
        s.asker, self.denied = req, (None, 0)
        self._comes_to(s, req)
        return s

    def comes(self, req: Any) -> bool:
        """The next prompt has a place, and is read as soon as its memory and its rows are there."""
        return self._promised(req) is not None or not any(s.runs() for s in self.seats)

    def _comes_to(self, s: Seat, req: Any) -> None:
        """Memory for the prompt, and the rows of its conversation: as soon as the place is its own."""
        if self.fixed.tables is not None:
            self.fixed.tables.open(s.talk, max(1, length(req)), wait=False)
        self.tree.look(req)                                                 # (the tree finds what it goes on from and says so: :meth:`expects`)

    # -- when the card is full
    def pauses(self, reqs: Sequence[Any]) -> List[Any]:
        """In front of every round of ``reqs``: whose answer waits from now on, for the others' rows. Mostly nobody: the next chunk has been asked for when the last one but one was begun, and the lend has made room for it."""
        t = self.fixed.tables
        if not self.several or t is None:
            return []
        runs = [s for s in self.seats if s.runs()]
        short = lambda: [s for s in runs if t.short(s.talk, length(s.req))]  # noqa: E731
        self.tight = bool(short())
        if not self.tight:
            return []
        waited = [s for s in self.seats if s.asker is not None and not s.runs() and t.want[s.talk]]
        for s in waited:
            self._stands_back(s)
        for s in short():
            t.again(s.talk)
        self.tight = bool(short())
        if any(getattr(s.req, "to_finish", None) is not None for s in runs):
            return []                                                       # (his client has hung up: the next round is his last, and his memory is on its way. Whoever waited for a place in his stead would be first in the queue)
        mine = [s for s in runs if any(s.req is r for r in reqs)]
        if not self.tight or waited or t.leaving or len(runs) < 2 or not mine or leaves_on() and any(s.left and not s.closed for s in self.seats):
            return []                                                       # (it is there; or it is on its way; or there is nobody who could wait for anybody)
        last = max(mine, key=lambda s: s.req._places_born).req
        self.paused.append([last, None])
        return [last]

    def room_said(self) -> str:
        """The card's room for conversations, for a line."""
        t = self.fixed.tables
        now, lent = (None, None) if t is None else (t.spare(False), t.spare(True))
        have = "" if t is None else ", ".join(f"{t.there(s.talk)} tokens" if s.runs() else "none" for s in self.seats)
        return f"{'its driver says how much' if now is None else f'{now / 2**20:.0f} MiB free for conversations, {(lent or 0) / 2**20:.0f} with what the experts can give'}, the places have memory for {have}"

    def _stands_back(self, s: Seat) -> None:
        """Whoever was promised this place has none again, and what has come for him goes."""
        with self.about(s):
            if self.job is not None and self.job.back:
                self._land(True)
        s.asker, s.fetched = None, None
        s.may_close = not s.runs()

    def _hurry(self) -> None:
        """A round stands still for memory: whoever is over gives his back now."""
        for s in self.seats:
            with self.about(s):
                for _ in range(4):                                          # (his rows, the end of his answer, his memory; or what had come for one who stands back)
                    if s.runs() or s.asker is not None or self.fixed.tables.upto[s.talk] is None:
                        break
                    if s.job is not None:
                        s.job.saved.wait()
                    self._turn(False)

    # -- told by the model
    def heard(self, at: int, tokens: Sequence[int], talk: Optional[int] = None) -> None:
        """These tokens have been computed from ``at`` on: what stood there and behind is gone."""
        s, n = self.now if talk is None else self.seats[talk], at + len(tokens)
        s.ids[at:n] = tokens
        s.n = n

    def continues(self, req: Any, st: Any, first: int) -> bool:
        """The piece that begins at ``first`` follows the one computed last. (A pass that failed has computed nothing, but the blocks it came through had taken its tokens' rows into their windows already:
        they get back what they had.)"""
        if self.several:
            s = self.of(req)
            if s is None:
                return False
            self.now = s
        if self.was is not None and self.was[0] is st:
            st.__dict__.update(self.was[1])
        self.was = None
        return first > 0 and st is not None and self.req is req and st.pos == first == self.n

    def begin(self, req: Any, first: int) -> Any:
        """A new conversation, or one that is taken up at ``first``: the state its next tokens are computed on."""
        n, a, ids = first // self.page, None, None
        pages = np.zeros(0, np.int32)
        if first:
            ids = tokens_of(req)
            a = self.tree.anchor(ids, getattr(req, "extra_key", None), first) if first % self.page == 0 else None
            pages = self.tree.pages(req.prefix_indices[:first])
            if a is None or len(pages) != n:
                raise RuntimeError(f"DeepSeek-V4.1: a prompt is to go on at {first}, and nothing is kept there")
        self.now = s = self.seats[self.talk_of(req)]
        self.began += 1
        s.asker, s.used = None, self.began
        if self.several and not hasattr(req, "_places_born"):
            req._places_born = self.began                                   # (whoever began last waits for the others, and one that has waited is no newcomer)
        if self.fixed.window.device.type == "cuda":
            self.stream = torch.cuda.current_stream(self.fixed.window.device)
        t0 = time.perf_counter()
        self._land(True)                                                    # (the end of the last answer stands in the rings until it is copied: whoever does that is asked to stop, or has done it)
        waited = time.perf_counter() - t0
        for o in self.seats:                                                # (what it goes on from may stand in the rings of another place)
            if o is s or a is not None and o.end is a:
                with self.about(o):
                    if o is not s:
                        self._land(True, True)
                    self._catch_end(a)
        t0 = time.perf_counter() - waited
        self._lost()
        saved = self.count["saved"]
        self._save(pages)
        # From here on the tables are written over: of what stood there the pages both share still count, and nobody's conversation is on the card until the new one is whole
        self.req = self.st = self.was = None
        self.fresh, self.last, self.n = [], 0, 0
        self._look(req, pages)
        self.left = self.may_close = self.closed = False
        self.whose = None
        new, self.came = self._load(pages), np.zeros(0, np.int64)
        self.waited = (time.perf_counter() - t0) * 1e3
        st = self.fixed.state()
        if a is not None:
            self.held.pop(a, None)
            self.held[a] = None
            self.ids[:first] = ids[:first]
            self._stand(st, a, first)
        self.req, self.st, self.last, self.n = req, st, first, first
        self._say(req, first, new, self.count["saved"] - saved, a)
        formhp_places.goes_on(req, self, length(req), first)
        self.fetched, self.took = None, (0.0, 0.0)
        return st

    def before(self, st: Any, tokens: np.ndarray) -> None:
        """A pass begins that computes ``tokens`` behind ``st``."""
        self._turn_to(st)
        self.was = (st, dict(vars(st), window=list(st.window), open=dict(st.open), tapped=dict(st.tapped)))
        self.ids[st.pos: st.pos + len(tokens)] = tokens                     # (they count once they are computed: ``n``)

    def moved(self, st: Any) -> None:
        """The standing windows of ``st`` have been written over (``V41State.keep``): what stood there in front of the pass under way is gone, and who runs that pass once more takes the conversation up at a kept place, or
        from its first token."""
        self._turn_to(st)
        if self.was is not None and self.was[0] is st:
            self.was = None

    def _turn_to(self, st: Any) -> None:
        """What the model says of its pass is about the conversation whose state is ``st``."""
        if self.several and self.now.st is not st:
            self.now = next((s for s in self.seats if s.st is st), self.now)

    def piece(self, st: Any, whole: bool) -> None:
        """It has computed them, ``st`` is behind them, and its memory is still the pass's own; ``whole`` = the prompt is over, the upper blocks have their windows."""
        self._turn_to(st)
        at, a = st.pos, None
        if whole or at - self.last >= max(APART, self.last // 4):
            rows = st.window if whole else st.window[: max(self.cfg.kv_sources)]
            n = min(0 if w is None else int(w.shape[0]) for w in rows)
            a = self._anchor(at, at - n, whole)
        if a is not None and self._spared("a place to go on from", lambda: self._freeze(a, [w[-n:] for w in rows])):
            self.fresh.append(a)
            self.last = at
        self.n, self.was = at, None

    def rounds_read(self, st: Any) -> None:
        """:meth:`piece` of a whole prompt whose last tokens recorded rounds have computed (deepseek_v41_read): its windows stand in the rings, and the end of it is kept from there."""
        self._turn_to(st)
        at, window = st.pos, self._rings()[0]
        a = self._anchor(at, max(self._low(), at - (self.cfg.window - 1) - BACK), True)
        if a is not None and self._spared("a place to go on from", lambda: self._freeze(a, window, torch.arange(a.low, at, device=window.device) % int(window.shape[1]))):
            self.fresh.append(a)
            self.last = at
        self.n, self.was = at, None

    def leave(self, seat: Optional[Seat] = None) -> None:
        """The answer of the conversation on the card is over and the tree has its pages: its rows go to host RAM now, and its place is free once they are there (:meth:`tick`). Rounds that still run write behind them."""
        with self.about(seat or self.now):
            t = self.fixed.tables
            if t is not None:
                t.lost(self.talk)                                           # (what came while it was read and answered has its rows by now)
            self.left, self.may_close = True, False
            if self.several and self.st is not None:
                self.st.gone = True                                         # (nobody goes on from it: what of it still lies where prompts are read has not to be brought into its rings)
            for p in self.paused:
                if p[0] is self.req and p[1] is None:
                    p[1] = self.tree.end_of(self.ids[: self.n_card * self.page], getattr(self.req, "extra_key", None))
                    self.tree.inc_lock_ref(p[1])
            self.whose = None if self.on_anchor is None else (self.ids[: self.n_card * self.page].copy(), getattr(self.req, "extra_key", None), self.card[: self.n_card].copy())
            self._land(True, True)
            self._send(np.zeros(0, np.int32), True)
            self.may_close = self.job is None and not len(self._to_save(np.zeros(0, np.int32)))

    def expects(self, req: Any, pages: np.ndarray) -> None:
        """The tree has found the ``pages`` a waiting prompt goes on from. The scheduler has a good deal to do before its first pass: its rows come meanwhile, if what stands on the card is over and kept. (With several places: into the one it has been promised.)"""
        s = self._promised(req) if self.several else self.now
        if s is not None and len(pages) and s.fetched is not req and (s.left or self.several and s.req is None):
            with self.about(s):
                self._expects(req, pages)

    def _expects(self, req: Any, pages: np.ndarray) -> None:
        if self.job is not None and (self.job.anchor is not None or self.job.saved.ended()):
            self._land(True, True)                                          # (the end of an answer has time)
        if self.job is not None or len(self._to_save(pages)) or not self.several and (self._where(pages) < 0).any():
            return
        t, n, talk = self.fixed.tables, len(pages), self.talk
        if t is None and not (self._wrong(pages)).any():
            return
        self.fetched, self.may_close = req, False
        if t is not None:
            t.open(talk, max(n * self.page, length(req)), wait=False)
        job, wrong, behind = _Job(pages.copy(), np.zeros(0, np.int64), True), self._wrong(pages), self._behind()
        job.to = self.place[pages].astype(np.int64)
        kept = job.to >= 0                                                  # (the others stand in another place, and are copied on the card in front of the first block)
        gone = np.flatnonzero(wrong[: self.n_card])
        self.card[gone] = -1                                                # (from here on nobody may take what stood there for his own: another place copies from this one)

        def go(home: Home) -> None:
            t0 = time.perf_counter()
            while t is not None and t.there(talk) < n * self.page:
                if job.stop or time.perf_counter() - t0 > PATIENCE:
                    raise NoRoom("the rows' memory on the card has not come")
                time.sleep(0.0003)
            job.memory = time.perf_counter() - t0
            if t is not None:
                job.lost = t.lost(talk)
            for a, b in job.lost:
                wrong[a // self.page: -(-b // self.page)] = True
            job.at = np.flatnonzero(wrong & kept)
            job.seconds = home.into(job.to[job.at], job.at, behind)

        self._run(job, go)

    def tick(self, sched: Any) -> None:
        """Every turn of the scheduler, in front of the lend's (formhp_kv_index_vmm.tick)."""
        t, waiting = self.fixed.tables, getattr(sched, "waiting_queue", None) or ()
        self.turns, self.sched = self.turns + 1, sched
        for p in [p for p in self.paused if not any(r is p[0] for r in waiting)]:                  # (it goes on, and holds them itself; or its client has gone)
            self.paused.remove(p)
            if p[1] is not None:
                self.tree.dec_lock_ref(p[1])
        for s in self.seats:
            if s.asker is not None and not (waiting and waiting[0] is s.asker):
                if s.job is not None and s.job.back:
                    s.job.stop = True                                       # (his rows may still wait for memory that does not come: nobody waits for them any more, and the place is held until they are through)
                s.asker, s.fetched = None, None                             # (he has gone, or somebody else is to be read before him; who was admitted has begun by now)
                s.may_close = not s.runs()                                  # (and the memory that came for him goes)
            with self.about(s):
                self._turn(bool(waiting) if not self.several else s.asker is not None)
        if self.watch is not None:
            self.watch.tick()
        if t is None:
            return
        if not self.several:
            t.tick(sched)
            return
        s = self._promises(waiting[0]) if waiting else None
        # (where its memory lies is said here, not guessed there; with nobody computing the pages of the others go to the driver, for the prompt's pass)
        t.tick(types.SimpleNamespace(waiting_queue=None, running_batch=getattr(sched, "running_batch", None)))
        if s is not None and t.pages is not None and not any(o.runs() for o in self.seats):
            t.make_room(t.pages.free_bytes())

    def _turn(self, waits: bool) -> None:
        """... for one place; ``waits``: somebody is about to have it."""
        if self._land(False, True) or self.several and self.left and self.job is None and not (self.may_close or self.closed):
            self._send(np.zeros(0, np.int32), True)
            if self.several and self.left and self.job is None:
                self.may_close = True                                       # (host RAM has no room for the rest, whatever goes for it: that is read anew, and the place is free all the same)
        t = self.fixed.tables
        if self.job is None and self.end is not None and not waits and (self.may_close or self.closed):
            self._end_leaves()
        if t is None or not self.may_close or waits or not leaves_on() or self.job is not None and self.job.anchor is None:          # (who waits takes the place as it is)
            return
        if self.several and (self.end is not None or self.job is not None):          # (the rings are the place's own: what stands in them has to be out first, and a copy out of them reads them to its end, also one nobody wants
            return                                                          #  any more because its anchor has gone for another one meanwhile)
        self.may_close, self.closed = False, True
        self.card[self._to_save(np.zeros(0, np.int32))] = -1                # (rows nobody could keep are nowhere from here on)
        fence = self._fence()
        if self.several and hasattr(self.fixed, "over"):
            self.fixed.over(self.talk)
        t.close(self.talk, None, fence)

    def _end_leaves(self) -> None:
        """The rows are in host RAM; the end of the answer, still in the rings, follows: over the bus as it is, packed by the host (22 to 67 ms). Whoever comes meanwhile does not wait for that: it is given up, and copied in front
        of his first block as ever (:meth:`_catch_end`)."""
        a, d = self.end, self.m.drafter
        low = self._end_from(a)
        if low is None:
            return
        window, drafts = self._rings()
        ring, some = int(window.shape[1]), [window] + ([] if drafts is None else [drafts])
        job, behind = _Job(np.zeros(0, np.int32), np.zeros(0, np.int64), False), self._fence() or ()
        job.anchor = a

        def go(home: Home) -> None:
            raw = home.rings(some, behind)
            form, rows = freeze(raw[0], torch.arange(low, a.at) % ring, lambda: job.stop)
            said = ("fp8", None) if d is None else freeze(raw[1], self._drafts_at(a.at, low, int(raw[1].shape[1]), raw[1].device), lambda: job.stop)
            job.got = (form, rows, *said, low)

        self._run(job, go)

    def _rings(self) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """The windows of this place, the rounds' and the drafter's."""
        d = self.m.drafter
        if not self.several:
            return self.fixed.window, None if d is None else d.window
        return self.fixed._all["window"][self.talk], None if d is None else d._all[self.talk]

    def _low(self) -> int:
        """The first position whose raw rows its ring still has."""
        return self.fixed.low(self.talk) if self.several else self.fixed.low()

    @staticmethod
    def _drafts_at(at: int, low: int, ring: int, device: Any) -> torch.Tensor:
        return torch.arange(max(low, at - ring), at, device=device) % ring

    def tell(self, a: Anchor, whose: Any = None) -> None:
        """``a`` is in host RAM, all of it, and has a place in the tree. ``whose``: (tokens, extra key, pages); None = the conversation on the card's."""
        if self.on_anchor is None or a.dead or a.rows is None or not a.marks:
            return
        ids, key, pages = whose or (self.ids, getattr(self.req, "extra_key", None), self.card)
        self._hook(self.on_anchor, a, ids[: a.at].copy(), key, pages[: max(a.sums) // self.page].copy())

    @staticmethod
    def _hook(f: Callable[..., None], *a: Any) -> None:
        try:
            f(*a)
        except Exception:  # noqa: BLE001 -- the tier behind this one: a conversation is not kept there, and goes on here
            logger.exception("DS41 prefix: what is in host RAM could not be handed on")

    # -- from the disk tier
    def lend(self, n: int) -> Optional[np.ndarray]:
        """``n`` places of the store for rows that are read from elsewhere (:meth:`bring` or :meth:`unlend` takes them back); what was used longest ago goes for them. None = there is no room."""
        store = self.home.store
        while True:
            if n <= self.places - store.n:
                try:
                    return store.take(n)
                except NoRoom:
                    pass
            if not self._drop(True):
                return None

    def unlend(self, places: np.ndarray) -> None:
        self.home.store.back(places)

    def bring(self, ids: np.ndarray, extra_key: Any, places: np.ndarray, a: Anchor, known: int = 0) -> bool:
        """A conversation of the whole pages ``ids`` whose rows stand in ``places`` of the store, one a page, and that can go on from ``a``: in the books and in the tree, as if its answer had just been kept. -> it is. The places
        are not the caller's any more either way. ``known``: so many leading pages have their rows here already, on the card or in host RAM (:meth:`there`), and none in ``places``."""
        return self.tree.bring(np.asarray(ids, np.int64), extra_key, np.asarray(places, np.int64), a, int(known))

    def adopt(self, pages: np.ndarray, places: np.ndarray) -> np.ndarray:
        """The rows of ``pages`` stand in ``places``; the places of those that are in host RAM already are given back. -> bool: which were not"""
        new = self._where(pages) < 0
        self.place[pages[new]] = places[new]
        self.home.store.back(places[~new])
        return new

    def _behind(self) -> List[Any]:
        """Events behind everything the card has been given of passes and rounds: a round that was sent ahead of an answer's end may still be on its way."""
        return [] if self.stream is None else [self.stream.record_event()]

    def _fence(self) -> Optional[List[Any]]:
        """... and behind the drafter; None = whoever waits has to wait for all of the card."""
        ahead = getattr(self.m, "rounds_ahead", None)
        if self.several:
            return [*self._behind(), *(() if ahead is None else ahead.fence(self.talk))] or None
        return [*self._behind(), *(r.told for r in (() if ahead is None else (ahead.now, ahead.out)) if r is not None and r.told is not None)] or None

    # -- asked and told by the tree
    def serves(self, a: Anchor, at: int, ids: np.ndarray, plain: bool) -> Optional[str]:
        """Why the prompt ``ids`` cannot go on at ``at`` from this anchor; None = it can. ``plain`` = only the row behind its last token is asked for."""
        if a.dead or at not in a.sums:
            return "gone"
        if a.rows is None:
            s = next((s for s in self.seats if s.end is a), None)
            if s is None:
                return "its rows are written over"
            with self.about(s):
                if not self._reaches(at, self._low()):
                    return "its rows are written over"
        if not a.whole and (not plain or len(ids) - at < self.m.text.owed(max(self.cfg.kv_sources))):
            return f"the anchor at {a.at} lies between two pieces of a prompt and needs {self.m.text.owed(max(self.cfg.kv_sources))} tokens behind it"
        if a.sums[at] != zlib.crc32(ids[:at]):
            self.count["unlike"] += 1
            return f"the anchor at {a.at} belongs to other tokens"
        return None

    def there(self, pages: np.ndarray) -> int:
        """So many of the leading ``pages`` have their rows on the card, at their place, or in host RAM."""
        there = self._where(pages) >= 0
        for s in self.seats:
            n = min(len(pages), s.n_card)
            there[:n] |= s.card[:n] == pages[:n]
        return len(pages) if there.all() else int(there.argmin())

    def agrees(self, ids: np.ndarray) -> int:
        """So many of the leading tokens ``ids`` are the ones the conversation on the card is made of."""
        r = self.m._round
        if r is not None and (not self.several or self.fixed.talk == self.talk):                                                   # (the last round of a request whose rounds the scheduler launches)
            self.heard(int(r[0]), r[1][: int(r[2])])
        n = min(len(ids), self.n)
        same = self.ids[:n] == ids[:n]
        return n if same.all() else int(same.argmin())

    def stands(self, pages: np.ndarray) -> None:
        """The tables on the card hold the rows of these pages, in this order (-1: of nobody)."""
        n, real = len(pages), np.flatnonzero(pages >= 0)
        self.card[:n], self.card[n: self.n_card], self.n_card = pages, -1, n
        most = int(pages.max()) if n else -1
        if most >= len(self.stood):
            self.stood = np.concatenate([self.stood, np.full(most + 1 - len(self.stood) + 65536, -1, np.int32)])
        self.stood[pages[real]] = real

    def anchors(self, good: int, over: bool) -> List[Anchor]:
        """The new ones of the conversation on the card, up to ``good`` tokens; ``over`` = its answer has ended there."""
        # (wide pieces of a prompt's middle are ahead of the runtime, deepseek_v41_pd: their anchors wait for it)
        out, self.fresh = [a for a in self.fresh if a.at <= good], [] if over else [a for a in self.fresh if a.at > good]
        middle = getattr(self.m, "middle", None)
        if over and middle is not None and (not self.several or getattr(middle, "req", None) in (None, self.req)):
            middle.over()
        if over and good // self.page * self.page > self.last and self.st is not None and self._decodes():          # (it has decoded: its rows stand in the rings)
            a = self._anchor(good // self.page * self.page, self._low(), True)
            if a is not None:
                self.end = a
                out.append(a)
        for a in out:
            self.held[a] = None
        return out

    def _decodes(self) -> bool:
        """The windows of this conversation stand in the rounds' rings."""
        return (self.fixed._stands[self.talk].owner if self.several else self.fixed.owner) is self.st

    def trim(self, mine: Sequence[Anchor] = ()) -> None:
        """The new ones have their places (and have taken those of older ones there): not more than so many, and of one conversation (``mine``: those on the path at hand) not more than :data:`OWN`."""
        path = set(mine)
        own = [a for a in self.held if a in path]
        for a in own[: max(0, len(own) - OWN)]:
            self.drop(a)
        while len(self.held) > self.most:
            if not self._drop(True):                                        # (a conversation goes with its anchors: without them its rows serve nobody)
                needed = {a for _req, node in self.paused if node is not None for *_at, a in self.tree._places(node, 0)}
                self.drop(next((a for a in self.held if a not in needed), next(iter(self.held))))

    def drop(self, a: Anchor) -> None:
        a.dead, a.rows, a.drafts = True, None, None
        self.held.pop(a, None)
        for s in self.seats:
            if s.end is a:
                s.end = None

    def let_go(self, a: Anchor) -> None:
        """A place of the tree that pointed to it is gone."""
        a.marks -= 1
        if a.marks <= 0 and not a.dead:
            self.drop(a)

    def forget(self, pages: np.ndarray) -> None:
        """The runtime gives these pages to somebody else: their rows are nobody's."""
        for s in self.seats:
            if s.job is not None and np.isin(pages, s.job.pages).any():
                with self.about(s):
                    self._land(True)
        at = self._where(pages)
        self.home.store.back(at[at >= 0])
        self.place[pages] = -1
        for s in self.seats:
            some = pages[pages < len(s.stood)]
            stood = s.stood[some]
            s.card[stood[(stood >= 0) & (s.card[stood] == some)]] = -1

    def nothing(self, req: Any, why: str) -> None:
        """Nothing serves this prompt (for its line)."""
        self.asked = (req, why)

    # -- the rows of the tables
    def _where(self, pages: np.ndarray) -> np.ndarray:
        if len(pages) and int(pages.max()) >= len(self.place):
            more = np.full(int(pages.max()) + 1 - len(self.place) + 65536, -1, np.int32)
            self.place = np.concatenate([self.place, more])
        return self.place[pages]

    def _wrong(self, pages: np.ndarray) -> np.ndarray:
        """bool: which of these ``pages`` do not stand at their place on the card."""
        wrong, n = np.ones(len(pages), bool), min(len(pages), self.n_card)
        wrong[:n] = self.card[:n] != pages[:n]
        return wrong

    def _to_save(self, pages: np.ndarray) -> np.ndarray:
        """Places on the card with a page of the tree that is not in host RAM and that will not stand there any more once ``pages`` do."""
        here, n = self.card[: self.n_card], min(len(pages), self.n_card)
        goes = here >= 0
        goes[:n] &= here[:n] != pages[:n]
        return np.flatnonzero(goes & (self._where(np.maximum(here, 0)) < 0))

    def _lost(self) -> None:
        """The memory of the tables has come and gone: what no longer stands there. Of a conversation that is being read or answered all that came has been written since; of a place that has none, whether one has left it or it never
        had any (rows were fetched into it for a prompt that went away), nobody has written anything."""
        t = self.fixed.tables
        if t is not None:
            lost = t.lost(self.talk)
            self._gone([] if self.now.runs() else lost)

    def _look(self, req: Any, pages: np.ndarray) -> None:
        """Rows that are taken as they stand although the place was given back meanwhile: a few of them are held against host RAM, beside the pass."""
        if self.watch is None or not self.closed:
            return
        still = ~self._wrong(pages) & (self._where(pages) >= 0)
        still[self.came[self.came < len(pages)]] = False
        self.watch.passed += int(np.count_nonzero(still & ~self.same[: len(pages)]))
        at = np.flatnonzero(still & self.same[: len(pages)])
        if len(at):
            at = at[self.watch.sample(len(at), self.count["prompts"])]
            here, there = torch.from_numpy(at).to(self.fixed.window.device), self._where(pages[at])
            self.watch.look(torch.cat([t.index_select(0, here) for t in self.homes[self.talk].tables], 1), np.concatenate([r[there] for r in self.home.store.rows], 1), f"{len(still) * self.page} tokens of {getattr(req, 'rid', None)}",
                            at, [((kind, s), g * w) for s, g, r, k in self.parts for kind, w in (("rows", r), ("keys", k))])

    def _gone(self, tokens: Sequence[Tuple[int, int]]) -> None:
        for a, b in tokens:
            self.card[a // self.page: min(self.n_card, -(-b // self.page))] = -1

    def _spared(self, what: str, copy: Callable[[], None]) -> bool:
        """``copy`` is for a later question alone: where the card has no room for it, it is not kept, and the prompt at hand goes on. (An allocation nobody has booked all the same: it is named.)"""
        try:
            copy()
            return True
        except Exception as exc:  # noqa: BLE001 -- only an OOM is handled
            from flliper.srt.formhp_vram_ledger import is_oom

            if not is_oom(exc):
                raise
            self.count["refused"] += 1
            logger.warning("DS41 prefix: the card had no room for the copy of %s, it is not kept (no. %d so far): %s", what, self.count["refused"], str(exc)[:200])
            return False

    def _run(self, job: _Job, go: Callable[[Home], None]) -> None:
        """``go`` on the keeper's thread (one job at a time); its end is written into the books by :meth:`_land`."""
        job.go, self.job, home = go, job, self.homes[self.talk]

        def run() -> None:
            if job.turn.acquire(blocking=False):                            # (else somebody could not wait for this thread, and has done it or does not want it any more)
                job.run(home)

        if self.worker is None:
            from flliper.srt.formhp_hostkv import HostKvWorker

            self.worker = HostKvWorker(inline=self.fixed.window.device.type != "cuda")
        self.worker.run(run)

    def _drop(self, stays: bool) -> bool:
        """What was used longest ago goes, for the room in host RAM. ``stays``: but nothing whose rows stand on the card alone: it is as good there."""
        if not stays:
            return self.tree.drop_oldest(None)
        alone = [here[(here >= 0) & (self._where(np.maximum(here, 0)) < 0)] for here in (s.card[: s.n_card] for s in self.seats)]
        return self.tree.drop_oldest(np.concatenate(alone))

    def _send(self, pages: np.ndarray, stays: bool = False) -> None:
        """What stands on the card, is not in host RAM and not one of ``pages`` goes there: as much of it as there are places for, when what was used longest ago has gone."""
        store, out = self.home.store, self._to_save(pages)
        while len(out) > self.places - store.n and self._drop(stays):          # (a conversation that is written over is the newest: its own end goes when nothing older is left)
            out = self._to_save(pages)
        out = out[: max(0, self.places - store.n)]
        if not len(out):
            return
        job, behind = _Job(self.card[out].copy(), out, False), self._behind()

        def go(home: Home) -> None:
            job.to = store.take(len(out))
            job.seconds = home.out(out, job.to, behind)

        self._run(job, go)

    def _save(self, pages: np.ndarray) -> None:
        """Whatever ``pages`` will be written over is in host RAM when this returns, or cannot be kept."""
        while True:
            self._send(pages)
            if self.job is None or not self._land(True):
                return

    def _land(self, wait: bool, stays: bool = False) -> bool:
        """The job under way is over (``wait``: or is waited for): into the books with it. A page is there when ``place`` says so, and that is written here, behind all of its bytes. -> the host had no room, and something
        older has gone for it (:meth:`_drop`): once more."""
        job = self.job
        if job is None or not (wait or job.saved.ended()):
            return False
        job.stop = True
        if not job.saved.ended() and job.turn.acquire(blocking=False):      # (it has not begun: the thread is at another conversation's)
            if job.back or job.anchor is not None:
                self.job, self.may_close = None, self.may_close if job.anchor is not None else self.left or self.several and self.req is None
                return False
            job.run(self.near[self.talk])
        job.saved.wait()
        self.job = None
        if job.anchor is not None:
            a = job.anchor
            if job.error is None and not a.dead and self.end is a:
                a.form, a.rows, a.drafts_form, a.drafts, a.low = job.got
                self.count[a.form] += 1
                self.end = None
                self.tell(a, self.whose)
            elif job.error is not None and not isinstance(job.error, Stopped):
                logger.warning("DS41 prefix: the end of an answer %s: %s", "is not kept" if self.several else "stays in the rings until the next prompt begins", job.saved.why)
                if self.several and self.end is a:
                    self.drop(a)                                            # (its place goes back)
            return False
        if job.back:
            self._gone(job.lost)
            if job.error is None:
                self.count["loaded"], self.count["ahead"], self.came = self.count["loaded"] + len(job.at), self.count["ahead"] + len(job.at), np.union1d(self.came, job.at)
                self.took = (job.memory, job.seconds)
                wrong = self._wrong(job.pages)
                wrong[job.at] = False
                self.stands(np.where(wrong, -1, job.pages))
                self.same[job.at] = True
            else:                                                           # (its beginning brings them)
                self._gone([(0, len(job.pages) * self.page)] if len(job.at) or not isinstance(job.error, NoRoom) else [])
                if not isinstance(job.error, NoRoom):
                    logger.warning("DS41 prefix: rows were not brought back ahead of their prompt: %s", job.saved.why)
            self.may_close = self.left or self.several and self.req is None                    # (if that prompt never comes)
            return False
        if job.error is None:
            new = self.adopt(job.pages, job.to)                             # (another place may have had some of them, too, and was faster)
            self.same[job.at[new]] = True
            self.count["saved"] += len(job.at)
            self.may_close = self.left and not len(self._to_save(np.zeros(0, np.int32)))
            if self.on_rows is not None:
                self._hook(self.on_rows, job.pages, job.to)
            return False
        if job.to is not None:
            self.home.store.back(job.to)
        if isinstance(job.error, NoRoom) and self._drop(stays):
            return True
        self.count["refused"] += 1
        logger.warning("DS41 prefix: %d tokens' rows are not kept (no. %d so far): %s", len(job.at) * self.page, self.count["refused"], job.saved.why)
        # With one place on the card the conversation stays there: its next question goes on, and anybody else takes the place as it is. With several somebody may be waiting for a free one: it goes
        self.may_close = self.left and self.several
        return False

    def _load(self, pages: np.ndarray) -> int:
        """The rows of ``pages`` stand in the tables when this returns, each at its place. -> so many had to come from host RAM"""
        at = np.flatnonzero(self._wrong(pages))
        self.card[at] = -1                                                  # (from here on they are written over, those from beside first: should the others not come, nobody finds rows of his own there)
        if self.several and len(at):
            at = self._from_beside(pages, at)
        places = self._where(pages[at])
        if (places < 0).any():                                              # (:meth:`there` has seen them, and the tree holds them for this prompt: never someone else's rows in their stead)
            raise RuntimeError("DeepSeek-V4.1: rows of this prompt's beginning are nowhere, neither on the card nor in host RAM")
        self.card[at], self.card[len(pages): self.n_card], self.n_card = -1, -1, len(pages)
        self.near[self.talk].into(places, at, self._behind())
        self.stands(pages)
        self.same[at], self.same[len(pages):] = True, False                 # (what is computed behind them is this conversation's own)
        self.count["loaded"] += len(at)
        return len(at)

    def _from_beside(self, pages: np.ndarray, at: np.ndarray) -> np.ndarray:
        """Rows that stand in another place are copied from there, on the card, in front of whatever its stream is given next. -> those of ``at`` that do not"""
        for o in self.seats:
            if o is self.now or o.closed or not o.n_card or not len(at):
                continue
            there = np.zeros(len(at), bool)
            near = at < o.n_card
            there[near] = o.card[at[near]] == pages[at[near]]
            some = at[there]
            for a, e in runs(some, some):
                for to, frm in zip(self.homes[self.talk].tables, self.homes[o.talk].tables):
                    to[int(some[a]): int(some[a]) + e - a].copy_(frm[int(some[a]): int(some[a]) + e - a])
            self.same[some] = o.same[some]
            self.count["beside"] += len(some)
            at = at[~there]
        return at

    # -- the small state
    def _reaches(self, at: int, low: int) -> bool:
        """With the raw rows from ``low`` on a conversation can go on at ``at``."""
        return low <= 0 or at - (self.cfg.window - 1) >= low

    def _anchor(self, at: int, low: int, whole: bool) -> Optional[Anchor]:
        """At the pages' edges among the last tokens in front of ``at``."""
        end = at // self.page * self.page
        places = [p for p in range(end, max(0, at - BACK - 1), -self.page) if self._reaches(p, low)]
        if not places:
            return None
        sums, crc, was = {}, 0, 0
        for p in reversed(places):
            crc, was = zlib.crc32(self.ids[was:p], crc), p
            sums[p] = crc
        return Anchor(at, max(0, low), whole, sums)

    def _freeze(self, a: Anchor, blocks: Sequence[torch.Tensor], at: Optional[torch.Tensor] = None) -> None:
        """The blocks' rows into the anchor, and the drafter's of the same positions (it lives on them alone; wrong ones cost proposals, no answer): both or none."""
        d, drafts = self.m.drafter, ("fp8", None)
        form, rows = freeze(blocks, at)
        if a.whole and d is not None:
            held = self._rings()[1]
            drafts = freeze(held, self._drafts_at(a.at, a.low, int(held.shape[1]), held.device))
        (a.form, a.rows), (a.drafts_form, a.drafts) = (form, rows), drafts
        self.count[form] += 1

    def _end_from(self, a: Anchor) -> Optional[int]:
        """The first position of the end of the last answer the rings still have, its places that need an earlier one are gone; None = all of them, and the anchor with them."""
        low = max(self._low(), a.at - (self.cfg.window - 1) - BACK)
        for p in [p for p in a.sums if not self._reaches(p, low)]:
            del a.sums[p]
        if not a.sums:
            self.drop(a)
            return None
        return max(0, low)

    def _catch_end(self, needed: Optional[Anchor]) -> None:
        """The end of the last answer out of the rings, before anybody writes there; it stands in them until the copy is whole. ``needed``: what the prompt at hand goes on from."""
        a = self.end
        low = None if a is None else self._end_from(a)
        if low is None:
            return
        window, _drafts = self._rings()
        a.low, ring = low, int(window.shape[1])

        def copy() -> None:
            self._freeze(a, window, torch.arange(a.low, a.at, device=window.device) % ring)

        if a is needed:
            copy()
        elif not self._spared("the end of an answer", copy):
            self.drop(a)
        self.end = None
        self.tell(a, self.whose)

    def _stand(self, st: Any, a: Anchor, first: int) -> None:
        """``st`` and the drafter as they were behind the first ``first`` tokens."""
        dev, back, n = self.fixed.window.device, FORMS[a.form][1], first - a.low
        for l in range(0, len(a.rows), BLOCKS):
            here = st.place[0][l: min(l + BLOCKS, len(a.rows)), :n]
            st.window[l: l + len(here)] = list(here.copy_(back(a.rows[l: l + BLOCKS, :n].contiguous().to(dev))).unbind(0))
        st.pos = first
        e = self.m.text.engram
        if e is not None:
            last = e.mapped(self.ids[max(0, first - e.n + 1): first])
            st.ngram = torch.from_numpy(np.concatenate([np.full(e.n - 1 - len(last), e.pad, np.int64), last]))
        held = self._rings()[1]
        if held is not None and a.drafts is not None:
            lo, ring = a.at - int(a.drafts.shape[1]), int(held.shape[1])
            at = torch.arange(lo, first, device=dev) % ring
            for w, r in zip(held, a.drafts[:, : first - lo].contiguous().to(dev)):
                w.index_copy_(0, at, FORMS[a.drafts_form][1](r))

    # -- said
    def nbytes(self) -> Tuple[int, int]:
        """(of the anchors, of the rows) in host RAM."""
        return sum(a.nbytes() for a in self.held if a.rows is not None), self.home.store.n * self.width

    def _say(self, req: Any, first: int, loaded: int, saved: int, a: Optional[Anchor]) -> None:
        """One line a prompt."""
        n = self.count
        whole = len(tokens_of(req)) if req is not None else 0
        n["prompts"], n["taken_up"], n["tokens"], n["kept"] = n["prompts"] + 1, n["taken_up"] + bool(first), n["tokens"] + whole, n["kept"] + first
        asked, self.asked = self.asked, None
        why = "" if first else asked[1] if asked is not None and asked[0] is req else "nothing is kept"
        anchors, rows = self.nbytes()
        ahead = n["ahead"] - n["stood"]                                     # (fetched since the last line)
        n["stood"] = n["ahead"]
        logger.info("DS41 prefix rid=%s%s: prompt %d, cached %d, read %d, %s; %d tokens' rows from host RAM while it waited (%.1f ms for their memory, %.1f ms for the copy) and %d in front of its first block, %d into it, %.1f ms of the pass; so far %s; kept: %d anchors "
                    "%.0f MiB (%d in bf16, %d in fp32), rows %.0f MiB in %.0f of host RAM; so far %d of %d prompts taken up, %d of %d tokens, %d anchors of other tokens, %d copies there was no room for%s",
                    getattr(req, "rid", None), f" (place {self.talk + 1} of {self.talks})" if self.several else "", whole, first, whole - first,
                    f"taken up at {first} by the anchor at {a.at} ({'the end of an answer or a prompt' if a.whole else 'between two pieces'})" if a is not None else f"from the beginning: {why}",
                    ahead * self.page, self.took[0] * 1e3, self.took[1] * 1e3, loaded * self.page, saved * self.page, self.waited, self.home.said(), len(self.held), anchors / 2**20, n["bf16"], n["fp32"], rows / 2**20, self.home.store.nbytes() / 2**20,
                    n["taken_up"], n["prompts"], n["kept"], n["tokens"], n["unlike"], n["refused"], "" if self.watch is None else "; " + self.watch.line())


def _of(name: str) -> property:
    return property(lambda self: getattr(self.now, name), lambda self, v: setattr(self.now, name, v), doc=f":attr:`Seat.{name}` of the place at hand (:meth:`Keeper.about`)")


for _name in Seat.__slots__:
    setattr(Keeper, _name, _of(_name))


def ids_of(req: Any) -> Any:
    """The tokens a prompt pass of this request reads, as the runtime has them; None = nobody says."""
    if getattr(req, "origin_input_ids", None) is None:
        return None
    ids, said = getattr(req, "full_untruncated_fill_ids", None), getattr(req, "output_ids", None)
    if ids is not None and len(ids) >= len(req.origin_input_ids) + len(said or ()) and len(ids):
        return ids
    return req.origin_input_ids + said if said else req.origin_input_ids    # (an answer that waits is read again with what it has said)


def over(req: Any, at: int) -> bool:
    """A prompt pass of this request that ends in front of ``at`` is its last."""
    return req is None or at >= length(req)


def length(req: Any) -> int:
    """How many :func:`tokens_of` are; 0 = nobody says."""
    if getattr(req, "origin_input_ids", None) is None:
        return 0
    return max(len(getattr(req, "full_untruncated_fill_ids", None) or ()), len(req.origin_input_ids) + len(getattr(req, "output_ids", None) or ()))          # (asked in front of every round: nothing is put together for it)


def tokens_of(req: Any) -> np.ndarray:
    """int64: the tokens a prompt pass of this request reads, from the first on."""
    ids = ids_of(req)
    return np.frombuffer(ids, np.int64).copy() if hasattr(ids, "typecode") else np.asarray(ids, np.int64)          # (an array somebody looks into cannot grow)
