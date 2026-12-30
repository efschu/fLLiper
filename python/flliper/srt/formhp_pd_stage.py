# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PD, a stage: the service in the process of a partner card that computes whole blocks of a long prompt, piece by piece, between its neighbours in the pipeline (``formhp_pd_plan``: which card has which).

A prompt on a card. The host says who computes what (:class:`StageOrder`). The card opens: its waiting round leaves it, it takes the room, the dense weights of its blocks, the ring for the experts that come and
the links to its neighbours. Then it takes its turns (:func:`turns`): a piece comes over a link, the model computes the segment, the streams go on to the next card, and with them what the prompt's state needs at home
(``home.*``: every card hands on what came under such a name). Behind its last turn it closes, unasked, and gives everything back: right afterwards it computes experts for the decode again.

FOUR RULES, each paid for by a predecessor (``formhp_pf2b_stagesvc``, ``formhp_pdv100_load``, ``formhp_pd_help``):

* What needs an empty card happens in front of the first piece or behind the last: first launches, ``empty_cache``, giving page-locked memory back, waiting for all of a card. While a prompt runs NO round of the card's
  own waits on it (:func:`free_of_rounds`; the host's word ``rest``), and between two pieces only marks on the stage's own stream are waited for. :func:`rehearse` runs a whole prompt for nobody at the boot, so every
  kernel has been launched.
* Every step has a name and a time it may take (:meth:`Service.step`), both on the board. Who computes cannot watch himself, a call into the driver may never come back: a second thread does, and says it for him. It also
  watches the host's word that the prompt is off, the other cards, the host itself and the server's end; it frees whoever waits at a link (``Link.drop``). A segment is left between two of its blocks.
* A card's memory is given back when nobody writes there any more. A neighbour may have a copy on its way when a prompt breaks off, and an expert would live in those bytes next. So every card says when its last copy
  is out (``QUIET``), and before it gives its room back a card whose prompt broke off waits for that word of those who write to it, or their end, however long: a card that keeps its room is slow, one
  that gives it back too early answers wrongly.
* The two V100s compute when they have something to compute (``formhp_pdv100_load``, mode ``free``). Whoever asks for ``alone`` (both share one supply) has one of them at a time: a V100 begins a piece when it has the one
  lock they share (:class:`Aside`), and lets go of it when its CARD is through, not when its host is. The lock is the kernel's: whoever dies does not keep it.

GIVING BACK IS IN TWO PARTS. The room goes back as soon as the card's own last piece has left it: home computes on for some seconds, time enough to have the card's experts where they were. But the others read this card's
experts until the last segment of all is through; so what serves them (:meth:`Tools.leave`) goes behind that, and only then the card says that it is free.

The words lie in a small file every process of the boot maps (:class:`Board`): plain memory, no card reads it. The host's side is :class:`Stages`. A card that fails says why; the host takes the prompt back and it goes
today's way. After a defect the card is not asked again; after a refusal (no room just now), or where somebody was too slow this once, it is, with the next prompt.

Nothing here knows a model, a link or a store: they are :class:`Tools`."""

from __future__ import annotations

import contextlib
import fcntl
import gc
import json
import logging
import mmap
import os
import queue
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Mapping, NamedTuple, Optional, Protocol, Sequence, Tuple

import numpy as np

from flliper.srt.formhp_pd_plan import Plan, Segment, beats

logger = logging.getLogger(__name__)
MARK = "FORMHP-PD STAGE"

#: s a step may take: a round leaves the card, it opens (room, links, ring; the dense weights), a piece comes or a place for it gets free (as long as the cards in front and behind may take: whoever hangs there is over
#: his own time long before), one block is computed, a step of closing; and how long nothing may be heard of a card's watching thread
FREE_S, OPEN_S, WEIGHTS_S, PIECE_S, BLOCK_S, CLOSE_S, BEAT_S = 2.0, 10.0, 20.0, 60.0, 10.0, 15.0, 10.0
#: MB/s of a slow disk, which all cards of a prompt share when they read their experts back at its end: that time comes on top of CLOSE_S (:func:`home_s`)
DISK_MB_S = 100.0
#: s the host waits for a card's service to be there, for a card to begin with an order
THERE_S, TAKEN_S = 5.0, 2.0
#: s a V100 waits at the most until the other one does not compute
ASIDE_S = 60.0
#: s a card whose prompt broke off waits for the others' last copies out of its experts (nobody reads what they copied)
LEAVE_S = 1.0
#: ... of a wait that only the others can end
FOREVER = 1e8
#: s between two looks at the board while a prompt runs, and while none does (the host's ring ends that one early)
LOOK_S, IDLE_S = 2e-3, 5e-2


#: how the names of what goes home begin, on its way through the cards
HOME = "home."


class StageFailed(RuntimeError):
    """The pipeline does not compute this prompt. ``rank`` = the card it began with (-1 = none), ``again`` = the next prompt may be tried."""

    def __init__(self, why: str, rank: int = -1, again: bool = True):
        super().__init__(why)
        self.rank, self.again = int(rank), bool(again)


class StageRefused(RuntimeError):
    """A card cannot take part in this prompt; nothing is broken."""


class Halted(RuntimeError):
    """The prompt is off, for a reason that is not this card's."""


# ---- the order -----------------------------------------------------------------------------------------------------------------------------------------
class StageOrder(NamedTuple):
    plan: Plan
    width: int                                               # tokens of a piece at the most
    ring: int                                                # experts of a stage's ring
    prompt: int                                              # its number, larger than the one before
    pieces: Tuple[Tuple[int, int, int], ...] = ()            # of every piece: tokens in front of it, its tokens, those of them that are the prompt's end


def order_text(o: StageOrder) -> bytes:
    p = o.plan
    return json.dumps({"cut": [list(s) for s in map(_segment, p.cut)], "width": p.width, "seconds": p.seconds, "parts": dict(p.parts), "order": [o.width, o.ring, o.prompt], "pieces": [list(x) for x in o.pieces]}).encode()


def order_of(text: bytes) -> StageOrder:
    d = json.loads(text)
    return StageOrder(Plan(tuple(Segment(*s) for s in d["cut"]), d["width"], d["seconds"], d["parts"]), *d["order"], tuple(tuple(x) for x in d["pieces"]))


def _segment(s: Segment) -> Tuple[int, int, int]:
    return int(s.rank), int(s.first), int(s.end)


def handed_on(came: Mapping[str, Any], on: Mapping[str, Any], home: Mapping[str, Any]) -> Dict[str, Any]:
    """What goes to the next card: the streams, what this segment's blocks leave for the state at home, and what those in front left for it."""
    return {**{n: t for n, t in came.items() if n.startswith(HOME)}, **{HOME + n: t for n, t in home.items()}, **on}


def turns(cut: Sequence[Segment], pieces: int, rank: int, home: int = 0, lag: int = 0) -> List[Tuple[int, int]]:
    """[(piece, segment)] of a card, in the order it computes them; one rule for every card, home too. A piece begins a beat behind the one before, and a segment as many beats behind the piece's first as other cards than
    home have had it; in a beat a card does what is furthest on first. The order is not a matter of taste: a card has ONE place for a piece, computes it there and has the place back when the next card has the streams.
    Home, which has several segments, must therefore not begin a piece while the places in front of its later segments are full. (Where home fetches what comes to it, all cards stand still after some pieces with what is
    furthest on last, or with home's own segments counted as beats.)

    With more than one place a card home may do its later segments a beat later than that: ``lag`` (``formhp_pd_plan.beats``), the plan's (``parts["lag"]``), which has walked the line with it
    (``formhp_pd_plan.with_lag``). A card with one segment does piece after piece, whatever the lag."""
    beat = beats(cut, home, lag)
    return sorted(((k, s) for k in range(int(pieces)) for s, seg in enumerate(cut) if seg.rank == rank), key=lambda t: (t[0] + beat[t[1]], -t[1]))


def writers(cut: Sequence[Segment], rank: int, home: int) -> List[int]:
    """The cards that write into this one's room: those in front of its segments."""
    return sorted({(cut[s - 1].rank if s else home) for s, seg in enumerate(cut) if seg.rank == rank} - {rank})


# ---- the board -----------------------------------------------------------------------------------------------------------------------------------------
MAGIC = 0x46485044535431
WORDS, TEXT, TURNS, ORDER = 64, 512, 2048, 1 << 17
#: the host's words: how many orders there have been, the prompt that is off, the host's process (pid, start), bytes of the order; the dimensions
SEQ, HALT, PID, BORN, SIZE, CARDS, TURNS_AT = 1, 2, 3, 4, 5, 6, 7
#: a card's: the last order it has taken, its state and the prompt that is about, what became of it (0 = nothing yet, 1 = all turns done, -1 = failed, -2 = given up because of others), when that was; may it be asked again;
#: its process; when its watching thread was last there; its step: since when, until when; turns done; the last prompt of which its copies to others are out; since when it waits to compute alone; when its room was given
#: back. (PID, BORN: as above.)
TAKEN, STATE, PROMPT, RESULT, WHEN, AGAIN, BEAT, SINCE, UNTIL, DONE, QUIET, WANTS, BACK = 1, 2, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
#: states: everything is given back; it opens, computes, closes; it could not give everything back; its experts are not all where they were
FREE, OPENS, RUNS, CLOSES, KEPT, LOST = 0, 1, 2, 3, 4, 5
#: a card's texts: its step, why it failed (the host's: why the prompt is off), what its room says of the way back ({name: number})
STEP, WHY, NOTE = 0, 1, 2
#: ms of a turn: the card stood until the piece was there; the blocks' dense parts; their experts; it stood in a segment (for experts, for its host); it stood aside for the other V100; its host waited for a place at the next card; its host launched the segment
#: ... ; and when its piece had come, on the clock all processes of the machine share
COLUMNS = ("received", "dense", "experts", "waited", "aside", "sent", "launched", "began")


class Board:
    """``at`` = the file's path, or the bytes themselves (one process: a rehearsal). A card has the row of its rank, home too."""

    def __init__(self, at: Any, cards: Optional[int] = None):
        if isinstance(at, (str, os.PathLike)):
            with open(at, "r+b") as f:
                self.memory: Any = mmap.mmap(f.fileno(), 0)
                self.file = os.fstat(f.fileno()).st_ino
        else:
            self.memory, self.file = at, 0
        a = np.frombuffer(self.memory, np.uint8)
        self.head = a[: 8 * WORDS].view(np.int64)
        if cards is not None:
            self.head[CARDS], self.head[TURNS_AT], self.head[0] = cards, TURNS, MAGIC
        if int(self.head[0]) != MAGIC:
            raise ValueError(f"{MARK}: {at} is no board of this kind")
        n, k, p = int(self.head[CARDS]), int(self.head[TURNS_AT]), 8 * WORDS
        self.cards = n
        self.words, p = a[p: p + 8 * WORDS * n].view(np.int64).reshape(n, WORDS), p + 8 * WORDS * n
        self.clock, p = a[p: p + 8 * n * k * len(COLUMNS)].view(np.float64).reshape(n, k, len(COLUMNS)), p + 8 * n * k * len(COLUMNS)
        self.text, p = a[p: p + 3 * TEXT * n].reshape(n, 3, TEXT), p + 3 * TEXT * n
        self.order = a[p: p + ORDER]

    @staticmethod
    def nbytes(cards: int) -> int:
        return 8 * WORDS * (1 + cards) + 8 * cards * TURNS * len(COLUMNS) + 3 * TEXT * cards + ORDER

    @classmethod
    def create(cls, path: str, cards: int) -> "Board":
        """The host's, once a boot, for as long as this process lives. One of a boot before it goes: whoever has that one mapped sees its host is gone."""
        with open(f"{path}.{os.getpid()}", "wb") as f:
            f.truncate(cls.nbytes(cards))
        b = cls(f.name, cards)
        b.head[PID], b.head[BORN] = os.getpid(), born(os.getpid())
        os.replace(f.name, path)
        return b

    def say(self, card: int, which: int, what: str) -> None:
        raw = what.encode(errors="replace")[: TEXT - 1]
        self.text[card, which, : len(raw)], self.text[card, which, len(raw)] = np.frombuffer(raw, np.uint8), 0

    def said(self, card: int, which: int) -> str:
        return bytes(self.text[card, which]).split(b"\0")[0].decode(errors="replace")

    def step(self, card: int) -> Tuple[str, float, float]:
        """(name, s it has taken, s it is over its time: less than 0 = it is not) of the card's step; ("", 0, -1) = none."""
        w = self.words[card]
        for _ in range(3):
            since, until, name = int(w[SINCE]), int(w[UNTIL]), self.said(card, STEP)
            if since == int(w[SINCE]):
                break
        now = time.monotonic_ns()
        return (name, (now - since) / 1e9, (now - until) / 1e9) if since else ("", 0.0, -1.0)

    def there(self, card: int) -> bool:
        """Does the process of the card's service live? (Card -1: the host's.)"""
        w = self.head if card < 0 else self.words[card]
        return bool(w[PID]) and born(int(w[PID])) == int(w[BORN])

    def newest(self, path: str) -> bool:
        """Is this still the file at ``path``? (A host makes its board once; but it may be another host by now.)"""
        try:
            return os.stat(path).st_ino == self.file
        except OSError:
            return False


def born(pid: int) -> int:
    """When a process began (clock ticks since the machine's boot); 0 = it is gone, or a corpse. A number that is used again has another one."""
    try:
        with open(f"/proc/{int(pid)}/stat", "rb") as f:
            rest = f.read().rsplit(b")", 1)[1].split()
        return 0 if rest[0] in (b"Z", b"X") else int(rest[19])
    except (OSError, IndexError, ValueError):
        return 0


def board_path(env: Optional[Mapping[str, str]] = None) -> str:
    """The same in every process of a boot, the V100s' too (``formhp_peerwake.wake_key``)."""
    from flliper.srt import formhp_peerwake as PW

    e = os.environ if env is None else env
    return os.path.join(e.get("FLLIPER_FORMHP_SHM_DIR") or "/dev/shm", f"formhp-pd-stage-{PW.wake_key(e)}")


# ---- what a stage is made of ---------------------------------------------------------------------------------------------------------------------------
def home_s(nbytes: int, cards: int) -> float:
    """s a card has to give its room back when ``nbytes`` of its experts are read from the disk, and ``cards`` read at the same time."""
    return CLOSE_S + int(nbytes) * max(1, int(cards)) / (DISK_MB_S * 1e6)


class Tools(Protocol):
    """Of one card. ``stream`` / ``device``: what it computes on, None on a machine without. All on the thread that computes; ``alone()`` = around what a V100 launches outside a turn (:meth:`_Prompt.alone`)."""

    def room(self, order: StageOrder, blocks: Sequence[int], alone: Callable[[], Any]) -> Any:
        """The memory for it, booked. Raises (:class:`StageRefused`, an error for want of memory: this time not) and has taken nothing then."""

    def inside(self, room: Any) -> Any:
        """Around everything the stage allocates: it comes out of the room."""

    def give_back(self, room: Any) -> None:
        """The room is what it was. Nothing of the stage lives in it any more. (``owes(room)``, where there is one: how many bytes are read from the disk for it.)"""

    def links(self, order: StageOrder, room: Any) -> Dict[int, Any]:
        """This card's ends of the links it hangs on, by the number a packet has on them (``formhp_pd_link``)."""

    def weights(self, order: StageOrder, blocks: Sequence[int], room: Any) -> Any:
        """The model with these blocks' dense weights on the card: ``run(segment, packet, parts, supply)`` -> (on, home), ``close()``. What an opening that failed has taken is given back by itself."""

    def supply(self, order: StageOrder, blocks: Sequence[int], room: Any) -> Any:
        """``begin(blocks)``, ``add(..)``, ``end()``, ``close()``, ``clock`` (``formhp_pd_supply.Supply`` with its ring). From here on the card also gives the others the experts they ask it for ..."""

    def leave(self) -> None:
        """... until here: no card asks any more. Called behind every prompt, whatever has been opened."""


class _Watched:
    """A supply as the model sees it: between two blocks the card may be told to stop, and a block's time begins."""

    def __init__(self, supply: Any, block: Callable[[int], None]):
        self._supply, self._block = supply, block
        self.took = 0.0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._supply, name)

    def add(self, block: int, *a: Any, **k: Any) -> Any:
        self._block(block)
        t0 = time.perf_counter()
        try:
            return self._supply.add(block, *a, **k)
        finally:
            self.took += 1e3 * (time.perf_counter() - t0)


#: where a name of the supply's clock (``CardClock``) belongs; every other one is a dense part's
_OF = {"received": "received", "experts": "experts", "the others": "experts", "waiting": "waited", "host": "waited", "aside": "aside"}


def sorted_out(went: Mapping[str, float]) -> Dict[str, float]:
    out = dict.fromkeys(COLUMNS[:5], 0.0)
    for name, ms in went.items():
        out[_OF.get(name, "dense")] += ms
    return out


def shapes(parts: Mapping[str, Any]) -> Tuple[Tuple[str, Tuple[int, ...], str], ...]:
    return tuple((name, tuple(int(x) for x in t.shape), str(t.dtype).replace("torch.", "")) for name, t in parts.items())


# ---- the card's side -----------------------------------------------------------------------------------------------------------------------------------
class Aside:
    """Cards that must not compute at the same time, each in a process of its own. ``path`` = the file whose lock they share. ``board``: who has waited longer goes first (a piece that is further on would wait for one
    that has just begun). ``free()`` = the user has allowed it."""

    def __init__(self, path: str, rank: int, free: Callable[[], bool] = lambda: False):
        self.path, self.rank, self.free = path, int(rank), free
        self.file: Any = None
        self.has = False

    def take(self, board: Board, check: Callable[[], None], seconds: float) -> None:
        if self.free():
            return
        if self.file is None:
            self.file = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
        w, t0 = board.words, time.monotonic_ns()
        w[self.rank][WANTS] = t0
        try:
            while True:
                check()
                now = time.monotonic_ns()
                first = any(0 < int(o[WANTS]) < t0 and now - int(o[BEAT]) < 1e9 for r, o in enumerate(w) if r != self.rank)
                if not first:
                    try:
                        fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        self.has = True
                        return
                    except BlockingIOError:
                        pass
                if now - t0 > 1e9 * seconds:
                    raise TimeoutError(f"another V100 computes, for {seconds:.0f} s now, and the two must not at the same time")
                time.sleep(2e-4)
        finally:
            w[self.rank][WANTS] = 0

    def leave(self) -> None:
        if self.has:
            self.has = False
            fcntl.flock(self.file, fcntl.LOCK_UN)


def aside_of(path: str, rank: int, card: Any) -> Optional[Aside]:
    """The lock of a V100; None = another card. In mode ``free`` (``formhp_pdv100_load``: its switch and its word file, asked at every piece) nobody takes it; ``soft`` cuts pieces while they run, which a stage cannot: it
    stands aside as in ``alone``."""
    if card is None:
        return None
    import torch

    from flliper.srt import formhp_pdv100_load as LO

    return None if torch.cuda.get_device_capability(card)[0] >= 8 else Aside(path + "-alone", rank, lambda: LO.mode_of(os.path.dirname(path)) == "free")


class _Prompt:
    """One prompt on this card, on the thread that computes; :meth:`halt` comes from the one that watches."""

    def __init__(self, service: "Service", order: StageOrder):
        self.service, self.order, self.cut = service, order, order.plan.cut
        self.mine = [s for s, seg in enumerate(self.cut) if seg.rank == service.rank]
        self.blocks = [b for s in self.mine for b in range(self.cut[s].first, self.cut[s].end)]
        self.off: Optional[Exception] = None                 # why it is off (never raised itself: it would hold the tensors of whoever raised it)
        self.room = self.model = self.supply = None
        self.links: Dict[int, Any] = {}
        self.kept: List[Tuple[int, List[float], Any]] = []   # (turn, ms known on the host, the card's marks)
        self.at, self.closing = "", False                    # the step in which it failed; does it close
        self.ring = ""                                       # why somebody may still write into the ring
        self.lost = False                                    # has opening moved experts and not brought them back
        self.once = False                                    # are all the prompt's experts sent for at its beginning, or a piece's when it has come

    # -- from the watching thread
    def halt(self, why: Exception) -> None:
        self.off = self.off or why                           # (first the word, then the links: one that is made in between is asked for the word in :meth:`open`)
        for link in list(self.links.values()):
            with contextlib.suppress(Exception):
                link.drop(str(self.off))

    def check(self) -> None:
        if self.off is not None:
            raise Halted(str(self.off))

    # -- the thread that computes
    def go(self) -> None:
        s, why = self.service, None
        try:
            self.open()
            s.state(RUNS)
            with s.tools.inside(self.room):
                mine = list(turns(self.cut, len(self.order.pieces), s.rank, s.home))
                self.once = getattr(self.supply, "places", (0, 0))[1] > 0
                if self.once:                                # (who stays for the prompt comes from here on, in front of the first piece: the whole prompt's list is one)
                    with s.step("its experts are sent for", BLOCK_S):
                        self.supply.begin([b for _k, seg in mine for b in range(self.cut[seg].first, self.cut[seg].end)])
                try:
                    for i, (k, seg) in enumerate(mine):
                        self.turn(i, k, seg)
                        s.words[DONE] = i + 1
                finally:
                    if self.once:
                        self._no_more("the last piece")
            self._out()
            s.through()
        except BaseException as exc:  # noqa: BLE001 -- said on the board; the host takes the prompt back
            why = self._why(exc)
        if why is not None:                                  # (out here: the exception held the piece's tensors, and with them their memory)
            s.fail(why)
            self.halt(why)
        self.close(why is not None)

    def noted(self) -> None:
        """An error comes through here: the first one to ask says in which step it was."""
        self.at = self.at or self.service.board.said(self.service.rank, STEP)

    def _why(self, exc: BaseException) -> Exception:
        self.noted()
        s, self.lost = self.service, self.lost or _loses(exc)
        self.off = self.off or s._wrong(self)                # (a neighbour that gives up drops the link at once: his word may not have been read yet)
        if self.off is not None:                             # (an error behind the word that it is off is that word's work)
            return self.off
        if _dropped(exc):                                    # (another card's work, whose word will come)
            return Halted(f"{self.at}: {exc}")
        if isinstance(exc, StageRefused):
            return StageRefused(f"{self.at}: {exc}")
        if isinstance(exc, _Told):
            return _Told(f"{self.at}: {exc}", exc.again)
        if type(exc).__name__ == "RoomRefused":              # (it says itself what is missing, nothing has been taken: no fault of the program's, and no stack)
            logger.warning("%s card %d has no room for prompt %d: %s", MARK, s.rank, self.order.prompt, exc)
            fits = int(getattr(exc, "width", 0) or 0)        # (in front: the host goes by it, and the reasons may be long)
            return _Told(f"{self.at}: {type(exc).__name__}: " + (f"{fits} tokens would fit: " if fits else "") + str(exc)[:250], passes(exc))
        where = ""
        if isinstance(exc, TimeoutError):                    # (it waited for somebody else: where are they?)
            where = "".join(f"; card {r}: {name} for {took:.1f} s" for r in sorted({seg.rank for seg in self.cut} - {s.rank}) for name, took, _over in (s.board.step(r),) if name)
        logger.exception("%s card %d failed in prompt %d, %s%s", MARK, s.rank, self.order.prompt, self.at, where)
        return _Told(f"{self.at}: {type(exc).__name__}: {str(exc)[:250]}{where}", passes(exc))

    def open(self) -> None:
        s, t = self.service, self.service.tools
        with s.step("the round leaves the card", FREE_S + 1):
            s.free(FREE_S)
        with s.step("room", OPEN_S):
            self.check()
            self.room = t.room(self.order, self.blocks, lambda: self.alone("the card"))
        with s.step("links", OPEN_S):
            self.check()
            self.links = dict(t.links(self.order, self.room))
        self.check()                                         # (the word may have come while there was no link to drop)
        with t.inside(self.room):
            with self.alone("the dense weights"), s.step("dense weights", WEIGHTS_S):                           # (they are unpacked on the card)
                self.model = t.weights(self.order, self.blocks, self.room)
            with s.step("ring", OPEN_S):
                self.check()
                self.supply = t.supply(self.order, self.blocks, self.room)
                s.settle()                                   # (whatever opening has launched is through: the first piece finds an empty card)
        self.check()

    @contextlib.contextmanager
    def alone(self, who: str) -> Iterator[None]:
        """What a V100 computes inside, it computes while the other one does not. (Never around a wait for another card's piece: the other V100 may be what that one waits for.)"""
        s = self.service
        if s.aside is None or s.aside.has:
            yield
            return
        with s.step(f"{who}: until the other V100 does not compute", ASIDE_S + 1):
            s.aside.take(s.board, self.check if self.at == "" and not self.closing else lambda: None, ASIDE_S)
        try:
            yield
        except BaseException:
            self.noted()
            raise
        finally:
            try:
                with s.step(f"{who}: until this V100 is through", BLOCK_S):
                    s.settle()
            finally:
                s.aside.leave()

    def _no_more(self, what: str) -> None:
        with self.service.step(f"{what}: nobody writes into the ring any more", BLOCK_S):
            try:
                self.supply.end()
            except Exception as exc:                         # (other cards write there: said again in :meth:`close`, whatever becomes of this one)
                self.ring = f"{type(exc).__name__}: {str(exc)[:200]}"
                raise

    def turn(self, i: int, k: int, s: int) -> None:
        svc, seg, want = self.service, self.cut[s], self.order.pieces[k]
        clock, mark = getattr(self.supply, "clock", None), lambda _name: None
        self.read(wait=False)
        if clock is not None:
            clock.marks, clock.inside, mark = [], ["dense"], clock.mark
        mark("")
        t = [time.perf_counter()]
        with svc.step(f"piece {k} comes for blocks [{seg.first}, {seg.end})", PIECE_S + 1):
            self.check()
            packet, parts, there = self.links[s].get(k, s, PIECE_S)
        got = (int(packet.piece), int(packet.segment), int(packet.first), int(packet.n), int(packet.tail))
        if got != (k, s, *want):
            raise RuntimeError(f"piece {k} for segment {s} should be {(k, s, *want)}, {got} came")
        svc.behind(there)
        mark("received")
        t.append(time.perf_counter())
        total = getattr(self.supply, "total", {})
        try:
            if not self.once:
                with svc.step(f"piece {k}: its experts are sent for", BLOCK_S):
                    self.supply.begin(range(seg.first, seg.end))                                # (they come in from here on, while a V100 may still stand aside)
            with self.alone(f"piece {k}"):
                mark("aside")
                t.append(time.perf_counter())
                before = float(total.get("wait_ms", 0.0))
                with svc.step(f"piece {k}, in front of block {seg.first}", BLOCK_S) as step:

                    def block(b: int) -> None:
                        self.check()
                        step(f"piece {k}, block {b}")

                    watched = _Watched(self.supply, block)
                    on, home = self.model.run(seg, packet, parts, watched)
                    mark("dense")
                    done = svc.event()
                    t.append(time.perf_counter())
        except BaseException:
            self.noted()
            raise
        finally:
            if not self.once:
                self._no_more(f"piece {k}")
        self.check()
        waited = float(total.get("wait_ms", 0.0)) - before
        with svc.step(f"piece {k} goes on behind block {seg.end - 1}", PIECE_S + 1):
            out = handed_on(parts, on, home)
            t.append(time.perf_counter())
            sent = self.links[s + 1].put(packet._replace(segment=s + 1, parts=shapes(out)), out, done, seconds=PIECE_S) if out else None
            t.append(time.perf_counter())
            self.links[s].done(k, s, after=[e for e in (done, sent) if e is not None])         # (the streams are computed where they came: their place is free when they are out)
        came, aside, ran, _behind, went = (1e3 * (b - a) for a, b in zip(t, t[1:]))
        self.kept.append((i, [came, max(0.0, ran - watched.took), max(0.0, watched.took - waited), waited, aside, went, ran, 1e3 * t[1]], clock.marks if clock is not None else None))

    def read(self, wait: bool = True) -> None:
        """The turns' times go on the board, those whose last mark the card has passed; ``wait``: it has passed them all."""
        clock, to = getattr(self.supply, "clock", None), self.service.board.clock[self.service.rank]
        while self.kept and (wait or not self.kept[0][2] or self.kept[0][2][-1][1].query()):
            i, ms, marks = self.kept.pop(0)
            if marks:                                        # (by the card's own marks; without a card the host's are its own)
                clock.marks, clock.inside = marks, ["dense"]
                ms = [*sorted_out(clock.read()).values(), *ms[5:]]
            to[i] = ms

    def _out(self) -> None:
        """The card's last piece is out, and nobody's memory is written by this card any more. (The next card takes it when it is through with the one before.)"""
        s = self.service
        with s.step("the last piece leaves the card", PIECE_S + 1):
            self.check()
            s.settle()
            for link in list(self.links.values()):
                link.close(PIECE_S)
        s.words[QUIET] = self.order.prompt

    def close(self, broken: bool) -> None:
        """Everything goes back, in this order, whatever happens on the way."""
        s, t, w, n, wrong = self.service, self.service.tools, self.service.words, self.order.prompt, []
        self.closing = True

        def do(name: str, call: Callable[[], Any], seconds: float = 0.0, note: str = "") -> None:
            with s.step(f"closing: {name}{note}", seconds or CLOSE_S):
                try:
                    call()
                except Exception as exc:  # noqa: BLE001 -- named; what is behind it is given back all the same
                    logger.exception("%s card %d, closing: %s", MARK, s.rank, name)
                    wrong.append(f"{name}: {type(exc).__name__}: {str(exc)[:200]}")

        s.state(CLOSES)
        do("the card is through", s.settle)
        if broken:
            for number in list(self.links):
                do("links", lambda: self._quiet(self.links[number]))                            # noqa: B023 -- (called at once)
            if not wrong:
                w[QUIET] = n
            if self.room is not None:
                do("the others' copies", self._others_out, FOREVER)
        else:
            do("times", self.read)
        theirs = bool(wrong) and broken                      # (somebody may still write into the room: whoever got it would find other bytes than his own one day, and nobody would know)
        if self.supply is not None:
            do("ring", getattr(self.supply, "close", lambda: None))
        if self.model is not None:
            do("dense weights", self.model.close)
        self.links, self.supply, self.model, self.kept = {}, None, None, []
        room, self.room, lost = self.room, None, self.lost
        if lost:
            wrong.append("room: its experts are not where they were")
        if room is not None:
            if broken:
                do("what an error held", gc.collect)         # (frames in a circle with their exception: no tensor of the room outlives it)
            before = len(wrong)
            if theirs:
                wrong.append("room: its experts stay out")
            else:
                owes, t0 = self._owes(room), time.monotonic()
                allowed = home_s(owes, len({seg.rank for seg in self.cut} - {s.home}))
                do("room", lambda: t.give_back(room), allowed, f" ({owes / 2**30:.2f} GiB to read)" if owes else "")
                if owes:
                    logger.info("%s card %d: its room went back in %.2f s, %.2f GiB were to be read, %.0f s were allowed", MARK, s.rank, time.monotonic() - t0, owes / 2**30, allowed)
            lost = lost or len(wrong) > before
        w[BACK] = time.monotonic_ns()
        do("the others are through with this card's experts", lambda: self._others_through(broken), FOREVER)
        do("the card is as it was", lambda: (t.leave(), s.tidy()))
        home, room = getattr(room, "home", None), None
        if home:
            s.board.say(s.rank, NOTE, json.dumps({k: round(float(v), 4) for k, v in home.items()}))
        if wrong:
            s.not_back("; ".join(wrong))
        w[SINCE] = 0
        s.now = None                                         # (from here on the board may be put away)
        w[STATE] = LOST if lost else KEPT if wrong else FREE

    def _owes(self, room: Any) -> int:
        try:
            return max(0, int(getattr(self.service.tools, "owes", lambda _room: 0)(room)))
        except Exception:  # noqa: BLE001 -- the time every step has, then
            logger.exception("%s card %d: how much is read for its room", MARK, self.service.rank)
            return 0

    def _quiet(self, link: Any) -> None:
        """No copy of this card's is under way on the link."""
        try:
            link.close(CLOSE_S)
        except Exception as exc:  # noqa: BLE001
            if not _dropped(exc):                            # (that the prompt was given up is known here)
                raise

    def _others_out(self) -> None:
        """No copy of anybody's is under way to this card: the neighbours' (their word, or their end: a process takes its copies with it), the experts others write into its ring. There is no time after which this is true
        by itself."""
        s, over = self.service, getattr(getattr(self.supply, "store", None), "over", None)
        left = writers(self.cut, s.rank, s.home)
        links = {id(x): x for x in (getattr(link, "links", None) for link in self.links.values()) if hasattr(x, "untouched")}
        while left or self.ring or not all(x.untouched() for x in links.values()):
            left = [r for r in left if int(s.board.words[r][QUIET]) < self.order.prompt and s.board.there(-1 if r == s.home else r)]
            if self.ring:
                if not callable(over):
                    raise RuntimeError(self.ring)
                try:
                    over()
                    self.ring = ""
                except RuntimeError as exc:
                    if "nobody else's" not in str(exc):      # (it does not say that somebody writes, it says that nobody knows)
                        raise
            time.sleep(LOOK_S)

    def _others_through(self, broken: bool) -> None:
        """Every other card has computed its last piece, home too. (Of a prompt that broke off nobody reads what a card copies out of this one now: it is waited for as long as it does not matter.)"""
        s, n = self.service, self.order.prompt
        left, t0 = sorted({seg.rank for seg in self.cut} - {s.rank}), time.monotonic()
        while left:
            if broken or self.off is not None:
                if time.monotonic() - t0 > LEAVE_S:
                    return
            left = [r for r in left if int(s.board.words[r][QUIET]) < n and s.board.there(-1 if r == s.home else r)]
            time.sleep(LOOK_S)


class _Told(RuntimeError):
    """A failure in words. ``again``: the next prompt may be tried."""

    def __init__(self, why: str, again: bool):
        super().__init__(why)
        self.again = again


def passes(exc: BaseException) -> bool:
    """Is nothing broken, so that the next prompt may be tried? There was no memory just now, or somebody was slower than a wait lasts (or the error says it itself: ``again``). A card that stands for good does not give its
    room back, and a process that is gone is seen as such: neither is asked again."""
    return _is_oom(exc) or isinstance(exc, TimeoutError) or bool(getattr(exc, "again", False))


def _dropped(exc: BaseException) -> bool:
    return type(exc).__name__ == "LinkDropped"


def _loses(exc: BaseException) -> bool:
    """A room that could not be taken, and not be left as it was either (``formhp_pd_room.RoomLost``, the exchange's ``NotBack``)."""
    return type(exc).__name__ in ("RoomLost", "NotBack")


def _is_oom(exc: BaseException) -> bool:
    return "out of memory" in str(exc).lower() or type(exc).__name__ in ("OutOfMemoryError", "RoomRefused")


class Service:
    """Of one process and card. ``free(seconds)`` comes back when no round of the card's own waits on it, or raises; ``stream`` None = no card, everything is done when a call comes back; ``wake()`` -> the host's bell
    (``formhp_peerwake.PeerWake``) or None; ``path`` = where the host will put the board (or the board itself); ``aside``: this card does not compute while another one does."""

    def __init__(self, path: Any, rank: int, tools: Tools, free: Callable[[float], None] = lambda _s: None, stream: Any = None, wake: Callable[[], Any] = lambda: None, home: int = 0,
                 aside: Optional[Aside] = None):
        self.path, self.rank, self.tools, self.free, self.stream, self.wake, self.home, self.aside = path, int(rank), tools, free, stream, wake, int(home), aside
        self.board: Any = path if isinstance(path, Board) else None
        self.now: Optional[_Prompt] = None
        self.stop = False
        self.lock, self.work = threading.Lock(), queue.Queue()
        self.threads: List[threading.Thread] = []
        self._host_seen = 0.0
        self._steps: List[Tuple[Callable[[str], None], str]] = []

    @property
    def words(self) -> np.ndarray:
        return self.board.words[self.rank]

    # -- said on the board
    def state(self, what: int) -> None:
        self.words[STATE] = what

    @contextlib.contextmanager
    def step(self, name: str, seconds: float) -> Iterator[Callable[[str], None]]:
        """What is done inside has ``seconds``. What comes in is called to begin the time anew under another name. A step inside a step has its own time, and the one around it begins anew behind it."""

        def begin(name: str) -> None:
            w = self.words
            w[SINCE] = 0
            self.board.say(self.rank, STEP, name)
            now = time.monotonic_ns()
            w[UNTIL] = now + int(1e9 * seconds)
            w[SINCE] = now                                   # (the last word: who reads the same one twice has read what belongs to it)

        self._steps.append((begin, name))
        begin(name)
        try:
            yield begin
        except BaseException:
            self._steps.pop()
            self.words[UNTIL] = np.iinfo(np.int64).max       # (the name stays, for who asks where it was)
            raise
        self._steps.pop()
        self.words[UNTIL] = np.iinfo(np.int64).max
        if self._steps:
            again, name = self._steps[-1]
            again(name)

    def through(self) -> None:
        with self.lock:
            self.words[RESULT] = self.words[RESULT] or 1

    def fail(self, why: Exception) -> None:
        """The prompt is off here, said once: the first reason is the reason."""
        with self.lock:
            w = self.words
            if int(w[RESULT]) >= 0:
                self._failed(str(why), getattr(why, "again", True), -2 if isinstance(why, Halted) else -1)

    def not_back(self, what: str) -> None:
        with self.lock:
            before = f"{self.board.said(self.rank, WHY)}; " if int(self.words[RESULT]) < 0 else ""
            self._failed(f"{before}not given back: {what}", False, -1)

    def _failed(self, why: str, again: bool, result: int) -> None:
        w = self.words
        self.board.say(self.rank, WHY, why)
        w[AGAIN], w[WHEN] = int(again), int(w[WHEN]) or time.monotonic_ns()
        w[RESULT] = result

    # -- the card
    def settle(self) -> None:
        if self.stream is not None:
            self.stream.synchronize()

    def tidy(self) -> None:
        """Nothing of a prompt stays in torch's own keeping. (Its cache waits for the card: no round waits there before the host has read that this one is closed.)"""
        if self.stream is not None:
            import torch

            self.stream.synchronize()
            torch.cuda.empty_cache()

    def behind(self, ev: Any) -> None:
        if ev is not None and self.stream is not None:
            self.stream.wait_event(ev)

    def event(self) -> Any:
        return None if self.stream is None else self.stream.record_event()

    # -- the thread that watches
    def look(self) -> bool:
        """At the board, once. -> is a prompt under way?"""
        if self.board is None and not self._attach():
            return False
        w, h = self.words, self.board.head
        w[BEAT] = time.monotonic_ns()
        now = self.now
        if now is not None:
            why = self._wrong(now)
            if why is not None:
                self.fail(why)                               # (first the word, then the links, by which the others hear of it. And who computes may not come back to say it himself)
                now.halt(why)
            return True
        seq = int(h[SEQ])
        if seq != int(w[TAKEN]):
            self._take(seq)
            return self.now is not None
        if not self._host_there():                           # (its board is of no use any more; another host brings another one)
            self.board = None if not isinstance(self.path, Board) else self.board
        return False

    def _attach(self) -> bool:
        try:
            b = Board(self.path)
        except (OSError, ValueError):
            return False
        if not b.there(-1):
            return False
        w = b.words[self.rank]
        w[BORN], w[TAKEN], w[STATE], w[BEAT] = born(os.getpid()), int(b.head[SEQ]), FREE, time.monotonic_ns()
        w[PID], self.board = os.getpid(), b
        return True

    def _host_there(self) -> bool:
        t = time.monotonic()
        if t - self._host_seen < 0.5:
            return True
        if not isinstance(self.path, Board) and not (self.board.there(-1) and self.board.newest(self.path)):
            return False
        self._host_seen = t
        return True

    def _take(self, seq: int) -> None:
        w, h, now = self.words, self.board.head, None
        w[RESULT] = w[WHEN] = w[DONE] = w[BACK] = 0
        w[AGAIN] = 1
        self.board.clock[self.rank][:] = 0.0
        self.board.say(self.rank, NOTE, "")
        try:
            order = order_of(bytes(self.board.order[: int(h[SIZE])]))
            w[PROMPT] = order.prompt
            now = _Prompt(self, order)
            if len(self.board.words) <= max(s.rank for s in now.cut):
                raise ValueError(f"{len(self.board.words)} cards on the board, {order.plan.text()}")
        except Exception as exc:  # noqa: BLE001
            now = None
            self.fail(_Told(f"the order cannot be read: {type(exc).__name__}: {str(exc)[:200]}", False))
        if now is not None and now.mine:
            self.state(OPENS)
            self.now = now
        else:                                                # (nothing of it is this card's: it writes nowhere)
            w[QUIET] = max(int(w[QUIET]), int(w[PROMPT]))
        w[TAKEN] = seq                                       # (from here on the words above are this order's)
        if self.now is not None:
            self.work.put(self.now)

    def _wrong(self, now: _Prompt) -> Optional[Exception]:
        """Why the prompt that is under way is off; None = it is not, or it has been said."""
        b, w, n = self.board, self.words, now.order.prompt
        if now.off is not None:
            return None
        if int(w[SINCE]) and time.monotonic_ns() > int(w[UNTIL]):
            name, took, over = b.step(self.rank)
            if over > 0:
                return _Told(f"{name}: not done after {took:.1f} s", True)
        if int(b.head[HALT]) == n:
            return Halted(f"the host has called prompt {n} off: {b.said(self.home, WHY)}")
        for s in now.cut:
            if s.rank != self.rank and int(b.words[s.rank][RESULT]) == -1 and int(b.words[s.rank][PROMPT]) == n:
                return Halted(f"card {s.rank} gave prompt {n} up")
        if not self._host_there():
            return Halted("the host is gone")
        if self.stop or getattr(self.wake(), "stop_pending", False):
            return Halted("the server ends")
        return None

    def watch(self) -> None:
        while not self.stop or self.now is not None:
            wake = self.wake()
            mark = wake.mark() if wake is not None else 0
            try:
                busy = self.look()
            except Exception:  # noqa: BLE001 -- the one thread that says what is wrong does not end of it
                logger.exception("%s card %d: the board", MARK, self.rank)
                busy = False
            if busy or wake is None:
                time.sleep(LOOK_S)
            else:
                wake.still(mark, IDLE_S)

    def compute(self) -> None:
        with _on(self.stream):
            while True:
                now = self.work.get()
                if now is None:
                    return
                try:
                    now.go()
                except Exception:  # noqa: BLE001 -- the board itself failed: nobody is told, the host sees a card that has not closed
                    logger.exception("%s card %d", MARK, self.rank)
                now = None

    def start(self) -> "Service":
        self.threads = [threading.Thread(target=f, name=f"formhp-pd-stage-{n}", daemon=True) for f, n in ((self.watch, "watch"), (self.compute, "compute"))]
        for t in self.threads:
            t.start()
        return self

    def end(self, seconds: float = CLOSE_S) -> bool:
        """The process ends: a prompt that is under way is left, and what it had is given back. -> has it been, in time?"""
        self.stop = True
        self.work.put(None)
        until = time.monotonic() + seconds
        for t in self.threads:
            t.join(max(0.0, until - time.monotonic()))
        return not any(t.is_alive() for t in self.threads)


@contextlib.contextmanager
def _on(stream: Any) -> Iterator[None]:
    """Whatever this thread launches goes to ``stream``."""
    try:
        import torch
    except ImportError:                                      # (the words need none)
        yield
        return
    with torch.inference_mode():
        if stream is None:
            yield
            return
        torch.cuda.set_device(stream.device)
        with torch.cuda.stream(stream):
            yield


def free_of_rounds(seconds: float) -> None:
    """The host has said that no round comes (``formhp_peerwake``) and this card's own, that waited for one, is off it. From that word on none stays there. Raises after ``seconds``."""
    from flliper.srt.formhp_pd_here import _free

    _free(seconds)


# ---- the host's side ----------------------------------------------------------------------------------------------------------------------------------
class Report(NamedTuple):
    """Of a prompt. ``ms[rank]`` = [turn of the card][:data:`COLUMNS`]; ``failed`` = why it did not go through ("" = it did); ``silent`` = cards that have not given everything back: they may still write to this one;
    ``back[rank]`` = s from the prompt's end until the card had its room given back (less than 0: before it), ``home[rank]`` = what its room says of that; ``lost`` = cards whose experts are not all where the tables name
    them, or that died before they were: they must not compute another round, and what they had exchanged for the prompt is wrong elsewhere too."""
    ms: Dict[int, np.ndarray]
    failed: str
    silent: List[int]
    back: Dict[int, float] = {}
    home: Dict[int, Dict[str, float]] = {}
    lost: Tuple[int, ...] = ()


class Stages:
    """``rest(True)`` = no round comes, the cards need not wait for one; ``rest(False)`` = one may. One prompt: :meth:`open`, then :meth:`check` wherever the host waits, :meth:`halt` if it is off, and in any case
    :meth:`close`: before that has come back no round may come, and nothing of the host's that others write into is given back (:attr:`Report.silent`)."""

    def __init__(self, board: Board, rest: Callable[[bool], None] = lambda _on: None, home: int = 0):
        self.board, self.rest, self.home = board, rest, int(home)
        self.order: Optional[StageOrder] = None
        self.off = ""                                        # why no card is asked any more
        self.last = 0                                        # the last prompt's number
        self.owed = False                                    # is a round of the partner cards due, because one of them may stand until it comes? (whoever sends one takes this back)
        self.count = {"prompts": 0, "failed": 0}
        self._seen: Dict[int, float] = {}                    # when a card's process was last looked for

    def ranks(self) -> List[int]:
        return sorted({s.rank for s in self.order.plan.cut} - {self.home}) if self.order is not None else []

    def open(self, order: StageOrder, wait: bool = True) -> None:
        """The cards of the plan open. ``wait`` = come back when all stand (else :meth:`stands` says so, and the host computes its first piece meanwhile). Raises :class:`StageFailed`; :meth:`close` follows all the same."""
        if self.off:
            raise StageFailed(self.off, again=False)
        if self.order is not None:
            raise RuntimeError(f"{MARK}: prompt {self.order.prompt} is not over")
        text, b = order_text(order), self.board
        if order.prompt <= self.last or len(text) > ORDER or len(order.pieces) * len(order.plan.cut) > TURNS:
            raise ValueError(f"{MARK}: prompt {order.prompt} behind {self.last}, {len(order.pieces)} pieces, an order of {len(text)} bytes")
        ranks = {s.rank for s in order.plan.cut} - {self.home}
        for r in sorted(ranks):                              # (one that has not come out of the prompt before: nothing is written over what it reads)
            t0 = time.monotonic()
            while not b.there(r):
                if int(b.words[r][PID]) or time.monotonic() - t0 > THERE_S:
                    self.off = f"card {r} has no service"
                    raise StageFailed(self.off, r, False)
                time.sleep(1e-3)
            if int(b.words[r][STATE]) != FREE or int(b.words[r][TAKEN]) != int(b.head[SEQ]):
                raise StageFailed(f"card {r} is still {self._where(r)}", r)
        self.order, self.last = order, order.prompt
        self.count["prompts"] += 1
        b.order[: len(text)] = np.frombuffer(text, np.uint8)
        b.words[self.home][RESULT], b.head[SIZE] = 0, len(text)
        b.head[SEQ] += 1
        self.rest(True)                                      # (behind the order: the bell wakes who looks for one)
        t0 = time.monotonic()
        while True:
            late = [r for r in sorted(ranks) if int(b.words[r][TAKEN]) != int(b.head[SEQ])]
            if not late:
                break
            if time.monotonic() - t0 > TAKEN_S:
                raise StageFailed(f"card {late[0]} has not taken the order for {TAKEN_S:.0f} s", late[0])
            time.sleep(1e-4)
        while wait and not self.stands():
            time.sleep(1e-4)

    def stands(self) -> bool:
        """Have all cards opened? Raises as :meth:`check`. (First the states: a card may fail and be done with closing between the two looks.)"""
        stand = all(int(self.board.words[r][STATE]) != OPENS for r in self.ranks())
        self.check()
        return stand

    def _in_time(self, r: int) -> bool:
        """Is the card in a step that has a time, and is it not over? (Then its own second thread says so when it is.)"""
        name, _took, over = self.board.step(r)
        return bool(name) and -FOREVER / 2 < over < 0

    def _where(self, r: int) -> str:
        name, took, _over = self.board.step(r)
        return f"in prompt {int(self.board.words[r][PROMPT])}, " + (f"{name} for {took:.1f} s" if name else "in no step")

    def _wrong(self) -> Optional[StageFailed]:
        """In this order: a card that has failed (the first one), one that cannot say so any more, those that gave up because of others."""
        b, own, late = self.board, [], []
        for r in self.ranks():
            w = b.words[r]
            if int(w[TAKEN]) == int(b.head[SEQ]) and int(w[RESULT]) < 0:
                (own if int(w[RESULT]) == -1 else late).append((int(w[WHEN]), r))
        said = lambda some: StageFailed(f"card {min(some)[1]}: {b.said(min(some)[1], WHY)}", min(some)[1], bool(b.words[min(some)[1]][AGAIN]))          # noqa: E731
        if own:
            return said(own)
        for r in self.ranks():
            w = b.words[r]
            if int(w[TAKEN]) != int(b.head[SEQ]) or int(w[STATE]) == FREE:
                continue
            if late or time.monotonic() - self._seen.get(r, 0.0) > 0.2:
                if not b.there(r):
                    return StageFailed(f"card {r}: its process is gone, {self._where(r)}", r, False)
                self._seen[r] = time.monotonic()
            silent = (time.monotonic_ns() - int(w[BEAT])) / 1e9
            if silent > BEAT_S:
                return StageFailed(f"card {r} says nothing for {silent:.0f} s, {self._where(r)}", r, False)
        return said(late) if late else None

    def check(self) -> None:
        """Raises :class:`StageFailed` if the prompt does not go through any more. Some µs a card: for every loop in which the host waits, and between its own blocks."""
        wrong = self._wrong()
        try:
            if wrong is not None:
                raise wrong
        finally:                                             # (it holds this frame, and this frame would hold it: a circle, with every tensor of the frames around until Python looks for circles)
            wrong = None

    def halt(self, why: str) -> None:
        """The prompt is off (the user has broken it off, the host's own part has failed): no card begins another block of it. The first reason stays."""
        if self.order is not None and int(self.board.head[HALT]) != self.order.prompt:
            self.board.say(self.home, WHY, why)
            self.board.head[HALT] = self.order.prompt

    def close(self, quiet: Callable[[], None] = lambda: None, seconds: float = 2 * CLOSE_S) -> Report:
        """The prompt is over, or given up (then :meth:`halt` first, or a card has failed): wait until every card has given everything back. ``quiet()`` = the host's own copies to the cards are out and none follows
        (its links' ends are closed). Never raises for a card's sake. ``seconds``: a card that is in the middle of a step whose own time is not over has that time as well (its experts come from a slow disk)."""
        if self.order is None:                               # (no card has been asked)
            return Report({}, self.off, [])
        b, order, wrong, ranks = self.board, self.order, None, self.ranks()
        taken, ended = (lambda r: int(b.words[r][TAKEN]) == int(b.head[SEQ])), time.monotonic_ns()
        try:
            quiet()
            b.words[self.home][QUIET] = order.prompt
        except Exception as exc:  # noqa: BLE001 -- the cards behind the host keep their room then: they are silent below
            logger.exception("%s the host's own links", MARK)
            wrong = StageFailed(f"the host's own links: {type(exc).__name__}: {exc}", self.home, False)
        until = time.monotonic() + seconds
        while True:
            wrong = wrong or self._wrong()
            if wrong is not None:
                self.halt(str(wrong))
            left = [r for r in ranks if b.there(r) and not (taken(r) and int(b.words[r][STATE]) in (FREE, KEPT, LOST))]
            if any(self._in_time(r) for r in left):
                until = max(until, time.monotonic() + CLOSE_S)                                 # (and what a card does behind that step)
            if not left or time.monotonic() > until:
                break
            time.sleep(1e-3)
        wrong = wrong or self._wrong()                       # (a card may fail in closing: the prompt is through, but it is not asked again)
        failed = b.said(self.home, WHY) if int(b.head[HALT]) == order.prompt else str(wrong or "")
        left = sorted(left + [r for r in ranks if taken(r) and int(b.words[r][STATE]) in (KEPT, LOST)])
        report = Report({r: np.array(b.clock[r][: len(turns(order.plan.cut, len(order.pieces), r, self.home))]) for r in ranks if taken(r)}, failed, left,
                        {r: (int(b.words[r][BACK]) - ended) / 1e9 for r in ranks if taken(r) and int(b.words[r][BACK])},
                        {r: json.loads(b.said(r, NOTE)) for r in ranks if taken(r) and b.said(r, NOTE)}, tuple(r for r in ranks if taken(r) and (int(b.words[r][STATE]) == LOST or int(b.words[r][STATE]) not in (FREE, KEPT) and not b.there(r))))
        for r in left:
            logger.error("%s card %d has not given everything back: %s", MARK, r, self._where(r))
        self.order = None
        self.owed = self.owed or bool(left)
        self.rest(False)
        if report.failed:
            self.count["failed"] += 1
        if wrong is not None and not wrong.again or left:
            self.off = self.off or report.failed or f"card {left[0]} has not given everything back"
            logger.error("%s OFF: %s -- long prompts go the way without the pipeline", MARK, self.off)
        logger.log(logging.WARNING if report.failed else logging.INFO, "%s", told(order, report))
        return report


def told(order: StageOrder, report: Report) -> str:
    """A prompt's line: of every card the ms a turn, by :data:`COLUMNS` (when each one began the host's line says)."""
    cards = []
    for r, ms in sorted(report.ms.items()):
        done = ms[ms.any(1)] if len(ms) else ms
        if len(done):
            cards.append(f"card {r} " + " ".join(f"[{s.first}, {s.end})" for s in order.plan.cut if s.rank == r) + f" {len(done)} turns: " + ", ".join(f"{c} {v:.0f}" for c, v in zip(COLUMNS[:-1], done.mean(0))))
    n = sum(p[1] for p in order.pieces)
    return (f"{MARK} prompt {order.prompt}, {n} tokens in {len(order.pieces)} pieces" + (f" GIVEN UP: {report.failed}" if report.failed else "") + ("; ms a turn: " + "; ".join(cards) if cards else "")
            + ("; rooms given back, s from the end: " + ", ".join(f"card {r} {v:+.2f}" for r, v in sorted(report.back.items())) if report.back else ""))


# ---- of this process ----------------------------------------------------------------------------------------------------------------------------------
#: what this process computes stages with (:func:`wanted`), why its card is no stage ("" = it is one), its service
_HERE: Dict[str, Any] = {"tools": None, "rank": None, "why": "it was not rehearsed at the boot", "service": None}
#: tokens of the piece that is rehearsed
REHEARSED = 2048


def wanted(tools: Callable[[], Tools], rank: int) -> None:
    """This process's model has stages: its card is rehearsed at the boot and stands by. ``tools()`` is called then."""
    _HERE["tools"], _HERE["rank"] = tools, int(rank)


class _Loop:
    """In a link's place while a card is alone: ``give(piece, segment)`` -> what comes; what is put goes nowhere."""

    def __init__(self, give: Callable[[int, int], Tuple[Any, Dict[str, Any]]]):
        self.give = give

    def get(self, piece: int, segment: int, _seconds: float) -> Tuple[Any, Dict[str, Any], Any]:
        return (*self.give(piece, segment), None)

    def put(self, _p: Any, _parts: Dict[str, Any], _after: Any, seconds: float = 0.0) -> Any:
        return None

    def done(self, *_a: Any, **_k: Any) -> None: ...

    def drop(self, _why: str) -> None: ...

    def close(self, _seconds: float = 0.0) -> None: ...


class _Packet(NamedTuple):
    piece: int
    segment: int
    first: int
    n: int
    tail: int
    parts: Tuple[Tuple[str, Tuple[int, ...], str], ...]


class _Alone:
    """The tools of a card, for a prompt nobody reads: no neighbours, the pieces are the model's own samples."""

    def __init__(self, tools: Any, n: int):
        self.tools, self.n, self.model = tools, n, None

    def __getattr__(self, name: str) -> Any:
        return getattr(self.tools, name)

    def weights(self, order: StageOrder, blocks: Sequence[int], room: Any) -> Any:
        self.model = self.tools.weights(order, blocks, room)
        return self.model

    def links(self, order: StageOrder, room: Any) -> Dict[int, Any]:
        def give(k: int, s: int) -> Tuple[Any, Dict[str, Any]]:
            parts = self.model.sample(order.plan.cut[s], self.n, getattr(self.tools, "device", None))
            return _Packet(k, s, *order.pieces[k], shapes(parts)), parts

        loop = _Loop(give)
        return {s: loop for s in range(len(order.plan.cut) + 1)}


def rehearse() -> Optional[str]:
    """In front of the card's first waiting round (``formhp_peer_warm``): a whole prompt of short pieces through the shortest runs of blocks that launch every kernel, opened and closed as a real one; then the service begins.
    -> None = no model here has stages, "" = done, else why the card is none (its service says so to whoever asks). Never raises."""
    if _HERE["tools"] is None:
        return None
    t0, aside = time.perf_counter(), None
    try:
        tools = _HERE["tools"]()
        aside = aside_of(board_path(), _HERE["rank"], getattr(tools, "device", None))
        _HERE["why"] = _rehearse(tools, _HERE["rank"], REHEARSED, aside)
    except Exception as exc:  # noqa: BLE001 -- long prompts go another way
        tools, _HERE["why"] = None, f"{type(exc).__name__}: {str(exc)[:300]}"
    logger.log(logging.WARNING if _HERE["why"] else logging.INFO, "%s card %d rehearsed in %.0f ms, before its first round: %s", MARK, _HERE["rank"], 1e3 * (time.perf_counter() - t0),
               _HERE["why"] or "every kernel of a stage has been launched")
    begin(board_path(), _HERE["rank"], tools, aside)
    if not _HERE["why"] and callable(getattr(tools, "begins", None)):
        tools.begins()
    return _HERE["why"]


def _rehearse(tools: Any, rank: int, n: int, aside: Optional[Aside] = None) -> str:
    """Two pieces (the second one ends the prompt) on the calling thread. The stretches need not touch: nobody is behind them."""
    import torch

    cut = tuple(Segment(rank, int(a), int(e)) for a, e in tools.probes())
    order = StageOrder(Plan(cut, n), n, int(getattr(tools, "ring", 0)), 1, ((0, n, 0), (n, n, min(n, 64))))
    b = Board(bytearray(Board.nbytes(rank + 1)), rank + 1)
    s = Service(b, rank, _Alone(tools, n), stream=getattr(tools, "stream", None), home=rank, aside=aside)
    with _on(s.stream):
        _Prompt(s, order).go()
    if s.stream is not None:
        torch.cuda.empty_cache()                             # (the last time: from its first round on this card frees nothing beside one)
    return "" if int(s.words[RESULT]) == 1 and int(s.words[STATE]) == FREE else b.said(rank, WHY)


class _None:
    """The tools of a card that is no stage: every order is refused, with the reason."""

    def __init__(self, why: str):
        self.why = why

    def room(self, *_a: Any) -> Any:
        raise _Told(self.why, False)

    def leave(self) -> None: ...


def begin(path: Any, rank: int, tools: Any, aside: Optional[Aside] = None) -> Service:
    """The card's service, for as long as the process lives."""
    import atexit

    from flliper.srt import formhp_peerwake as PW

    why = _HERE["why"]
    s = _HERE["service"] = Service(path, rank, _None(why) if why or tools is None else tools, free_of_rounds if not why else lambda _s: None, getattr(tools, "stream", None), PW.peer_wake,
                                  aside=aside).start()
    atexit.register(s.end)
    return s


def here() -> bool:
    """Is a prompt's stage open in this process? (For whoever would use its room.)"""
    s = _HERE["service"]
    return s is not None and s.now is not None
