# SPDX-License-Identifier: Apache-2.0
"""v100-direkt-qwen-1228: the landing area of a V100, a few places the other cards reach, so that its experts change places card to card whatever its arena is: card to card goes before the host's RAM.

WHY NOT THE ARENA ITSELF
  * Qwen (NVFP4): a V100 holds its experts in a form of its own, and its arena's memory comes and goes with every expert (``formhp_arena_vmm``): nothing to pin into BAR1, nothing to open with cuIpc.
  * EXL3 (DeepSeek, the 422B): one form everywhere and an arena in one piece, but the 5090 has no room for its addresses (``formhp_card_direct``: 127 GiB a card).

THE WAY. ``places`` experts' room in ONE allocation of the V100 (``formhp_card_direct.Block``: pinned into its BAR1), mapped once at the start by the cards that need it. In a place an expert lies in the form of
the 5090 and the 3080s, field behind field. The V100 alone changes the form (``formhp_card_reform``), so nobody else needs a kernel, a table or memory for it, and what the others copy goes straight between the
place and their own row:

    5090 -> V100   the 5090's copy engine writes the place, then TAKE: the V100 puts it into its row
    V100 -> 5090   GIVE: the V100 puts its row into the place, then the 5090's copy engine reads it into its own
    3080 <-> V100  the same with the 3080's lane instead of the 5090's engine
    (both parts are ordered at once, the second waits for the first on the lane board, no round of the host in between: a card's lane asks there with its next look, for the 5090 a thread of its engine does, :class:`Job`)
    V100 -> V100   where the arenas cannot be opened: its row as it is into its own place, the other one takes it from there over the NVIDIA driver

Who gets an expert writes his row himself, behind his own rounds, as with every load. Where both cards have one form and the V100 can reach the other's arena, it does so without a place (``formhp_card_paths``).

A PLACE is one expert's from the launch until both parts are through (:class:`Pool`): until the round after the launch. No place free = the exchange goes a round later,
never over the host's RAM. ``FLLIPER_FORMHP_V100_STATION_PLACES`` sets their number; booked in the main distributor's plan (``formhp_plan.V100_STATION_ITEM``). ``FLLIPER_FORMHP_V100_DIRECT=0`` = none, at the start
or in the switch file (:func:`open_now`).

Third-party projects: none moves experts between cards that hold them in different forms (Basalt, llama.cpp: one card and RAM; NCCL / UCX: both ends in one job, no arenas with a book). Pin, mapping, lanes and engine are
this tree's."""

from __future__ import annotations

import collections
import logging
import os
import threading
import time
from types import SimpleNamespace
from typing import Any, Callable, Deque, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from flliper.srt.formhp_placement import TIER_HOST
from flliper.srt.layers.moe import formhp_bufswap_lanes as LN
from flliper.srt.layers.moe import formhp_card_direct as cd
from flliper.srt.layers.moe import formhp_swap_direct as sd

logger = logging.getLogger(__name__)
MARK = "FORMHP-CARD-STATION"
HOST = -1                           # the 5090 in a pair of cards; partner cards = their seats
ENV_PLACES = "FLLIPER_FORMHP_V100_STATION_PLACES"
#: s until a card, or the 5090's engine, gives up waiting for the other card's part. A card that is late is not one that fails: a copy may stand behind the rounds, a command behind another one whose row a prompt has just
#: then, for as long as a pass takes. Three failures send a pair's experts over the host's RAM for a minute, so nobody is given up for being late; the exchange names who is waited for after 30 s (``BufSwapHost._say_late``)
WAIT_S = 600.0
#: s a wait counts as short, some rounds of a decode: the lane looks every 0.2 ms, behind that every 2 (``formhp_bufswap_peer._start_poller``)
SOON_S = 0.05
CHECK_EXPERTS = 2


# ------------------------------------------------------------------------------------------------------------------------------------------------- how large
def places(fmt: Any = None) -> int:
    """How many experts a V100's landing area holds in this boot; 0 = none (switched off, or a form no V100 can hand over).
    A form of its own: eight. Every exchange of the V100 goes over it, two places a pair, and they come many at once: with four, three or four of a scan found none free (the Qwen's first run). One form
    everywhere: four. Only the 5090's exchange does, one pair at a time (DeepSeek-V4.1: 673 pairs in 16 minutes) -- but the wide pieces of a long prompt fetch the V100s' experts through them as well, for
    two cards at once (FORMHP-PD)."""
    fmt = fmt if fmt is not None else sd._fmt()
    if not cd.on() or not (bool(getattr(fmt, "layout_identity", False)) or str(getattr(fmt, "name", "")) == "nvfp4"):
        return 0
    try:
        n = int(os.environ.get(ENV_PLACES, "") or 0)
    except ValueError:
        n = 0
    return min(64, n) if n > 0 else 4 if fmt.layout_identity else 8


def open_now() -> bool:
    """Asked before every exchange: ``FLLIPER_FORMHP_V100_DIRECT=0`` in the switch file (or ``FLLIPER_FORMHP_CARD_PATHS=0``) ends it while the server runs, from the next scan on; what is on its way arrives."""
    return cd.on() and sd._env_flag("FLLIPER_FORMHP_CARD_PATHS", True)


def area_bytes(n: int, expert_bytes: int, world: int = 5) -> int:
    return -(-(int(n) * _al(int(expert_bytes) + 4 * 64) + int(world) * sd.CHECK_SLOT) // cd.GRANULE) * cd.GRANULE if n else 0


#: MiB of torch's pool a V100 changes the form in (formhp_card_reform): the three copies of the larger code matrix (1.6 MiB each) make its pool take a piece of 20 MiB from the driver, what is below 1 MiB two of 2 MiB
REFORM_MIB = 24


def post_mib() -> int:
    """What the main distributor books on a V100 for it (``formhp_plan.v100_member_posts_mib``): the area, and what changing the form needs beside it."""
    from flliper.srt import formhp_plan as fp

    n = places()
    return (area_bytes(n, fp.expert_layer_bytes()) >> 20) + (REFORM_MIB if n and not sd._fmt().layout_identity else 0)


def _al(n: int) -> int:
    return -(-int(n) // 64) * 64


class Places:
    """Where the fields of an expert lie in a landing area: place ``k`` begins at ``k * stride``, a field on 64 bytes. An expert of layer ``l`` in place ``k`` has a number of its own below zero (:meth:`at`):
    for the 5090's engine it is a layer with one row."""

    def __init__(self, geo: Mapping[int, Mapping[str, int]], n: int, world: int):
        self.n, self.layers, self.off = int(n), sorted(int(l) for l in geo), {}
        for l in self.layers:
            o, d = 0, {}
            for f, b in geo[l].items():
                d[f] = (o, int(b))
                o = _al(o + int(b))
            self.off[l] = (d, o)
        self.stride = max(_al(o) for _d, o in self.off.values())
        self.check = -(-self.n * self.stride // sd.CHECK_SLOT) * sd.CHECK_SLOT
        self.size = self.check + int(world) * sd.CHECK_SLOT

    def at(self, layer: int, k: int) -> int:
        return -(1 + int(layer) * self.n + int(k))

    def find(self, at: int, f: str) -> int:
        l, k = divmod(-1 - int(at), self.n)
        return k * self.stride + self.off[l][0][f][0]

    def layouts(self) -> Dict[int, Dict[str, Tuple[int, int]]]:
        return {self.at(l, k): {f: (b, 1) for f, (_o, b) in self.off[l][0].items()} for l in self.layers for k in range(self.n)}


# ------------------------------------------------------------------------------------------------------------------------------------------------- one word of a command
def pack(owner: int, k: int, by: int = 0, seq: int = 0, raw: bool = False) -> int:
    """Place ``k`` in the landing area of seat ``owner``; ``seq`` > 0: behind command ``seq`` of seat ``by``; ``raw``: in the V100s' own form."""
    if not (0 <= int(owner) < 64 and 0 <= int(k) < 256 and 0 <= int(by) < 64 and 0 <= int(seq) < 1 << 32):
        raise LN.LaneError(f"place {k} of seat {owner} behind command {seq} of seat {by} does not fit one word")
    return (int(raw) << 52) | (int(owner) << 46) | (int(by) << 40) | (int(k) << 32) | int(seq)


class Words:
    """The loader's "ring" of the two commands: no bytes, the offset IS the place (:func:`pack`)."""

    def __len__(self) -> int:
        return 1 << 62

    def __getitem__(self, s: Any) -> Tuple[int, int, int, int, bool]:
        v = int(s.start)
        return (v >> 46) & 63, (v >> 32) & 255, (v >> 40) & 63, v & 0xFFFFFFFF, bool(v >> 52)


class After:
    """A card's part that begins when the other card's is through, asked by the lane's poll. ``begin()`` issues the copies -> their event (None = they are through)."""

    def __init__(self, board: Any, by: int, seq: int, begin: Callable[[], Any]):
        self.board, self.by, self.seq, self.begin, self.ev, self.gone, self.why, self.aux = board, int(by), int(seq), begin, None, False, "", 0
        self.t0 = time.monotonic()

    def query(self) -> bool:
        if self.why:
            return True
        if self.gone:
            return self.ev is None or bool(self.ev.query())
        st = self.board.said(self.by, self.seq)
        if st == LN.DONE:
            try:
                self.ev = self.begin()
            except LN.NotThrough as exc:
                self.ev = LN.Never(exc)
            except Exception as exc:  # noqa: BLE001 -- answered FAIL, by name
                self.why, self.aux = f"{type(exc).__name__}: {exc}", int(getattr(exc, "aux", 0) or 0)
                return True
            self.gone = True
            return self.ev is None
        if st == LN.FAIL:
            self.why = f"seat {self.by} did not bring it"
        elif time.monotonic() - self.t0 > WAIT_S:
            self.why = f"seat {self.by} has not brought it after {WAIT_S:.0f} s"
        return bool(self.why)

    def soon(self) -> bool:
        """There is something to be seen before long."""
        return self.gone or bool(self.why) or time.monotonic() - self.t0 < SOON_S


class There:
    """What a card waits for is there already (``formhp_card_push.Kept`` keeps one of these a command)."""

    why = ""


# ------------------------------------------------------------------------------------------------------------------------------------------------- what a card has of it
class Station:
    """On every rank, hung on the card paths (``CardPaths.station``). ``base[seat]`` = where this card sees that seat's landing area; ``own`` = its own one (a V100)."""

    def __init__(self, geo: Places, alike: bool, copy: Callable[[int, int, int], None], base: Mapping[int, int], own: Optional[torch.Tensor] = None):
        self.geo, self.alike, self._copy, self.base, self.own = geo, bool(alike), copy, dict(base), own
        #: (to, from) -> GB/s of the pairs whose check passed; why the others do not stand; the pairs that failed too often since
        self.gbps: Dict[Tuple[int, int], float] = {}
        self.why: Dict[Tuple[int, int], str] = {}
        self.off: set = set()
        self.ref: Any = None                                   # a V100 with a form of its own: formhp_card_reform.Reform
        self.pool = Pool(self.geo.n)
        self._behind: Any = None
        #: karten-1229 (formhp_card_leave): the seats whose cards are out or on their way (the card paths' own set); {rank: what this card sees of its area}, and what of it did not stand and would not close
        #: (formhp_card_direct.Still); {seat: the seats that see something of it}, why it cannot be given back; a V100's own block
        self.away: set = set()
        self.regions: Dict[int, Any] = {}
        self.stuck: Dict[int, Any] = {}
        self.readers: Dict[int, set] = {}
        self.stays: Dict[int, str] = {}
        self.block: Any = None

    open_now = staticmethod(open_now)

    def ok(self, to: int, source: int) -> bool:
        return (int(to), int(source)) in self.gbps and (int(to), int(source)) not in self.off and open_now() and not (self.away and (int(to) in self.away or int(source) in self.away))

    def call_back(self, seat: int) -> int:
        """karten-1229: the card of ``seat`` goes. The jobs of the 5090's engine at its places that still wait for its answer do not begin any more, whatever it answers later (they would for ten minutes, :data:`WAIT_S`). -> how
        many places are somebody's yet: a job has begun, or is still to go out (on the thread that made it), or the card has not answered his command. It never waits: what has begun stands behind the rounds under way, those may
        wait for a word of the scheduler's thread, and that one wants this lock for the places of the other cards."""
        with self.pool.lock:
            for x in self.pool.held.get(int(seat), ()):
                if isinstance(x, Trip):
                    x.job.call_back()
        return self.pool.n - self.pool.free(seat)

    def address(self, seat: int, at: int, f: str) -> int:
        return int(self.base[int(seat)]) + self.geo.find(at, f)

    def fields(self, layer: int, k: int) -> Dict[str, torch.Tensor]:
        """An expert's fields in place ``k`` of this V100's own area, as bytes."""
        at = self.geo.at(layer, k)
        return {f: self.own[self.geo.find(at, f):][:b] for f, (_o, b) in self.geo.off[int(layer)][0].items()}

    def ready(self, device: Any) -> None:
        """The word a write is followed by (:meth:`put`), made once: two threads of one process may write for the first time at the same moment."""
        if self._behind is None:
            self._behind = torch.zeros(1, dtype=torch.int32, device=device)

    def _pairs(self, seat: int, layer: int, k: int, rows: Mapping[str, torch.Tensor]) -> List[Tuple[int, int, int]]:
        """(there, here, bytes) of every field. A V100's own form has other names for four of them and the same places: as wide, or as wide as what is kept free up to the next field."""
        at, there = self.geo.at(layer, k), self.geo.off[int(layer)][0]
        out = []
        for f, name in zip(there, there if set(there) == set(rows) else rows):
            t, room = rows[name], there[f][1]
            n = int(t.numel()) * int(t.element_size())
            if len(there) != len(rows) or not t.is_contiguous() or (n != room if f == name else _al(n) != _al(room)):
                raise LN.LaneError(f"layer {layer}: {name} of {n} B does not lie like {f} of {room} B in a landing area")
            out.append((self.address(seat, at, f), int(t.data_ptr()), n))
        return out

    def put(self, seat: int, layer: int, k: int, rows: Mapping[str, torch.Tensor]) -> None:
        """``rows`` of this card into place ``k`` of ``seat``, on torch's current stream; behind them a word comes back the same way: a read passes no write, so they are there when the stream is through."""
        for there, here, n in self._pairs(seat, layer, k, rows):
            self._copy(there, here, n)
        self.ready(next(iter(rows.values())).device)
        self._copy(int(self._behind.data_ptr()), int(self.base[int(seat)]), 4)

    def get(self, seat: int, layer: int, k: int, rows: Mapping[str, torch.Tensor]) -> None:
        for there, here, n in self._pairs(seat, layer, k, rows):
            self._copy(here, there, n)


# ------------------------------------------------------------------------------------------------------------------------------------------------- the host: whose place it is
def pending(board: Any, seat: int, seq: int) -> bool:
    """That card has not answered yet. (A line is used again only behind its answer: a command whose line is another's by now was answered, also where nobody has kept what it said.)"""
    return not board.answered(seat, seq)


class Commands:
    """Two commands to two cards: the place is theirs until both have answered."""

    def __init__(self, board: Any, cmds: Sequence[Tuple[int, int]]):
        self.board, self.cmds = board, list(cmds)

    def ended(self) -> bool:
        self.cmds = [c for c in self.cmds if pending(self.board, *c)]
        return not self.cmds


class Whole:
    """A scan's :class:`Job` as the event of whoever broke off on his way into it: over when all of it is."""

    failed = False

    def __init__(self, job: Any):
        self.job = job

    def query(self) -> bool:
        return self.job.look()

    def synchronize(self) -> None:
        self.job.leave()


class Pool:
    """The exchange asks for places and so do the pieces of a prompt; no two threads are ever in here at once, or both would be given the same place."""

    def __init__(self, n: int):
        self.n, self.held, self.lock = int(n), {}, threading.RLock()

    def _of(self, seat: int) -> List[Any]:
        h = self.held.setdefault(int(seat), [None] * self.n)
        for k, x in enumerate(h):
            if x is not None and x.ended():
                h[k] = None
        return h

    def free(self, seat: int) -> int:
        with self.lock:
            return self._of(seat).count(None)

    def urge(self, seat: int) -> None:
        """Somebody waits for the places of ``seat``, and no scan of the exchange ends meanwhile: what the end of a scan sends goes out here, once it has been asked for some times (:meth:`Job.look`)."""
        with self.lock:
            for x in self.held.get(int(seat), ()):
                if isinstance(x, Trip):
                    x.query()

    def hold(self, seat: int, make: Callable[[int], Any], left: Optional[Callable[[], Any]] = None) -> Any:
        """``make(k)`` starts what uses place ``k`` and returns what says when it has ended. Where it breaks off, ``left()`` says when that has ended which it had started by then: the place is nobody else's before."""
        with self.lock:
            h = self._of(seat)
            k = h.index(None)
            try:
                h[k] = make(k)
            except BaseException:
                h[k] = None if left is None else left()
                raise
            return h[k]


class Settled:
    """Who has been in his row of the 5090 since before the rounds under way. A copy stands behind everything the card had been given when it was ordered. One that only READS a row needs that for nothing but what was still
    being written there when its expert moved in: the rounds read him, too. So who had moved in at an earlier look, where all the card had been given by then is through, is copied at once, beside the rounds.
    :meth:`look` at every boundary; ``mark()`` = an event behind everything the card has been given so far (None = nothing is under way)."""

    def __init__(self) -> None:
        self.forget()

    def forget(self) -> None:
        """Somebody else has had the rows (a PF2b episode, a prompt that goes through all cards: they write into them and put everybody back, and no table says so): everybody begins anew."""
        self.key: Any = None
        self.row: Any = None                                   # [layer, expert] -> his row of the 5090, -1 = he is not there; since which look
        self.since: Any = None
        self.n, self.over = 0, 0
        self.marks: Deque[Tuple[int, Any]] = collections.deque()

    def changes(self, tables: Any) -> Optional[int]:
        """How many changes of the tables there have been since the last look; None = that cannot be said."""
        at, gen = self.key if self.key is not None else (None, None), getattr(tables, "gen", None)
        return int(gen) - int(at[1]) if at[0] == id(tables.tier_of) and gen is not None and at[1] is not None else None

    def look(self, tables: Any, mark: Callable[[], Any]) -> None:
        since = self.changes(tables)
        if since == 0:
            return
        key = (id(tables.tier_of), getattr(tables, "gen", None))
        row = np.where(np.asarray(tables.tier_of) == TIER_HOST, np.asarray(tables.slot_of), -1)
        self.n += 1
        if since == 1 and row.shape == self.row.shape:         # (more than one: somebody may have gone and come back into the same row)
            self.since[row != self.row] = self.n
        else:
            self.since = np.full(row.shape, self.n, np.int64)
        self.key, self.row = key, row
        self.marks.append((self.n, mark()))

    def long(self, tables: Any, layer: int, expert: int, row: int) -> bool:
        """He has been in that row long enough. The tables may have changed once since the last look, one change does not bring anybody back; behind more than one nobody knows."""
        while self.marks and (self.marks[0][1] is None or self.marks[0][1].query()):
            self.over = self.marks.popleft()[0]
        return self.changes(tables) in (0, 1) and int(self.row[layer, expert]) == int(row) and int(self.since[layer, expert]) <= self.over


class Job:
    """What ONE scan copies between the 5090's rows and one V100's landing area in one direction: a moves job of the 5090's engine, tied to the V100's commands on the lane board (``formhp_swap_engine.submit_moves_async``).
    Out of a V100: it begins when that card has answered its GIVEs. Into one: when it is through the engine says so on a line of the 5090's own (:attr:`line`), and the TAKEs begin. The host orders both at once, behind the
    rounds it has launched or (``beside``, into a V100: :class:`Settled`) beside them, and only looks what has become of it; the engine's thread starts copies and writes that line, no table.

    Whoever wants a place asks what has become of it, too (:class:`Pool`), and he may be on another thread. One is at it at a time, the others hear "not yet"; ``over`` is said last, behind everything it is asked for with; and
    it goes out on the thread that has made it, behind the stream that one computes on."""

    def __init__(self, lanes: Any, blocks: Any, board: Any, seat: int, down: bool, beside: bool = False):
        self.lanes, self.blocks, self.board, self.seat, self.down, self.beside = lanes, blocks, board, int(seat), bool(down), bool(down and beside)
        self.items: List[Tuple[int, int, int, int, int]] = []
        self.after: List[int] = []                             # the numbers of the V100's GIVEs
        self.line = (board.own_seat, board.post(board.own_seat, [(-1, -1, -1, LN.RING_STATION_GIVE, 0, 0, 0)])[0]) if down else (0, 0)
        self.hd: Optional[int] = None
        #: ``over``: nothing is copied any more, ``failed``: not everything was; ``back``: because the host has called it back
        self.sent, self.over, self.failed, self.back, self.why, self.looks = False, False, False, False, "", 0
        self.one, self.maker = threading.RLock(), threading.get_ident()

    def send(self) -> bool:
        """Out with it, not waited for. False = the engine has not taken it: nothing was copied, the V100 hears it."""
        with self.one:
            return self._send()

    def _send(self) -> bool:
        if self.sent:
            return not self.failed
        self.sent = True
        tie = {"tell": self.board.line(*self.line)} if self.down else {"after": [self.board.line(self.seat, q) for q in self.after], "wait_s": WAIT_S}
        if self.beside:
            tie["beside"] = True
        try:
            self.hd = self.lanes.cross_async(self.seat, self.items, self.blocks, down=self.down, **tie)
        except Exception as exc:  # noqa: BLE001 -- a refused plan, by name
            self.why = f"{type(exc).__name__}: {exc}"
        if self.hd is None:
            self.failed, self.why = True, self.why or f"seat {self.seat} {'down' if self.down else 'up'}: the moves job was not taken"
            if self.down:
                self.board.answer(*self.line, LN.FAIL, LN.AUX_COPY)
            self.over = True
        return not self.failed

    def look(self) -> bool:
        """Is it over? (The end of the scan sends it. Asked again and again without one: somebody waits for this copy, a prompt for the row, and no scan comes.)"""
        if self.over:
            return True
        if not self.one.acquire(blocking=False):
            return False
        try:
            return self._look()
        finally:
            self.one.release()

    def _look(self) -> bool:
        from flliper.srt.layers.moe import formhp_swap_engine as se

        if not self.sent and threading.get_ident() == self.maker:
            self.looks += 1
            if self.looks > 2:
                self._send()
        if self.over or not self.sent:
            return self.over
        r = se.async_done(self.hd)
        if r is None:
            return False
        if r:
            try:
                from flliper.srt.layers.moe.formhp_bufswap_exec import STATS

                STATS["xchg_p2p_bytes"] = int(STATS.get("xchg_p2p_bytes", 0)) + int(self.lanes.cross_note(self.seat, self.down, None, se.async_info(self.hd)))
            except Exception:  # noqa: BLE001 -- an instrument
                pass
        else:
            self.failed, self.why = True, "called back" if self.back else f"the 5090's copy failed, or seat {self.seat} has not answered within {WAIT_S:.0f} s"
            se.async_wait(self.hd)
        se.async_release(self.hd)
        self.over = True                                       # (last: whoever sees it sees ``failed`` and ``why`` as they stay)
        return True

    def call_back(self) -> None:
        """One that has gone out and still waits does not begin any more. Never waits; what has begun, or is somebody else's at this moment, stays as it is."""
        from flliper.srt.layers.moe import formhp_swap_engine as se

        if self.one.acquire(blocking=False):
            try:
                if self.sent and not self.over and se.async_call_back(self.hd):
                    self.back = True
                    self._look()
            finally:
                self.one.release()

    def leave(self, back: bool = True) -> None:
        """The 5090's rows it reads or writes are somebody else's from now on: it is through when this returns, or (``back``) never begins."""
        from flliper.srt.layers.moe import formhp_swap_engine as se

        with self.one:
            self._send()
            if not self.over:
                self.back = bool(back) and se.async_call_back(self.hd)
                se.async_wait(self.hd)
                self._look()


class Trip:
    """One expert between the 5090 and a V100, as the event of its load (``query`` / ``failed`` / ``synchronize``): his part of the scan's :class:`Job` and the V100's command, both ordered here. The 5090's row he comes out of or
    goes into is asked for until the job is over, which is longer than the scan: :meth:`at_5090` says it to everybody who takes rows away."""

    def __init__(self, bx: Any, ctx: Any, geo: Places, seat: int, k: int, down: bool, layer: int, expert: int, src: int, dst: int, gid: int):
        self.board, self.seat, self.down, self.key = bx.board, int(seat), bool(down), (int(layer), int(expert))
        #: ``failed`` only once nothing is written for him any more; ``bad`` = he did not arrive, and not because he was called back; ``here`` = it was the 5090's part; ``lost`` = the V100 is through, and nobody has
        #: kept what it said: he does not count as arrived, and the way has nothing on its account for it
        self.failed, self.over, self.bad, self.here, self.lost, self.why, self.aux = False, False, False, False, False, "", 0
        self.job = bx._area_job(ctx, seat, down, down and bx._long_at_home(layer, expert, src))
        with self.job.one:                                     # (nobody is told of a job that has the one half of an expert)
            by, first = self.job.line
            self.seq = self.board.post(seat, [(layer, expert, dst if down else src, LN.RING_STATION_TAKE if down else LN.RING_STATION_GIVE, pack(seat, k, by, first), 0, gid)])[0]
            self.job.items.append((layer, expert, src, geo.at(layer, k), 0) if down else (geo.at(layer, k), expert, 0, layer, dst))
            if not down:
                self.job.after.append(self.seq)

    def query(self) -> bool:
        if self.over:
            return not self.failed
        if not self.job.look() or pending(self.board, self.seat, self.seq):
            return False
        st, aux = self.board.status(self.seat, self.seq)
        here = self.job.failed
        failed = here or st != LN.DONE
        if failed:
            self.lost = not here and st == LN.UNKNOWN
            self.bad, self.aux = not (self.job.back or self.lost), 0 if st == LN.DONE else int(aux)
            self.why = self.job.why if here else f"what seat {self.seat} answered is not kept" if self.lost else f"seat {self.seat} answered FAIL ({aux})"
        self.here, self.failed = here, failed
        self.over = True                                       # (last: another thread that sees it goes by ``failed``)
        return not failed

    def ended(self) -> bool:
        if not self.over and self.job.sent:
            self.query()
        return self.over

    def at_5090(self) -> bool:
        """A row of the 5090 is read or written for this expert, or will be."""
        return not self.job.look()

    def leave_5090(self) -> None:
        """The row he is copied out of is somebody else's from now on: it has been read when this returns, and he goes on."""
        self.job.leave(back=False)

    def synchronize(self) -> None:
        """The 5090's row is somebody else's from now on: its copy is through when this returns, or never begins."""
        self.job.leave()
        self.query()


# ------------------------------------------------------------------------------------------------------------------------------------------------- the start
def _sum(rows: Mapping[str, torch.Tensor]) -> Tuple[int, int]:
    return tuple(sd.bytes_checksum(torch.cat([t.reshape(-1).view(torch.uint8) for t in rows.values()])))


def _timed(device: Any, n: int, fn: Callable[[], None]) -> float:
    """ms of one ``fn`` on the card, the best of ``n``."""
    best = float("inf")
    for _ in range(n):
        sd._cur_sync(device)
        t0 = time.perf_counter()
        fn()
        sd._cur_sync(device)
        best = min(best, (time.perf_counter() - t0) * 1e3)
    return best


def _like(rows: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {f: torch.empty_like(t) for f, t in rows.items()}


class _Own:
    """This card's own experts for the check: ``rows[i]`` in the form the others know, ``raw[i]`` as a V100 with a form of its own holds them, and the sums of both."""

    def __init__(self) -> None:
        self.at: List[Tuple[int, int]] = []
        self.rows: List[Dict[str, torch.Tensor]] = []
        self.raw: List[Dict[str, torch.Tensor]] = []
        self.sums: List[Tuple[int, int]] = []
        self.raw_sums: List[Tuple[int, int]] = []
        self.ms: Dict[str, float] = {}


def _own_of_v100(lib: Any, st: Station, device: Any) -> _Own:
    """A V100 with a form of its own: two of its experts, proven against the checkpoint, and what changing the form takes against a record out of the host's RAM (what this way replaces)."""
    from flliper.srt.layers.moe import formhp_card_reform as RF

    if str(getattr(lib, "form", "")) != "fast":
        raise RuntimeError(f"nobody changes an expert into this card's form ({getattr(lib, 'fmt', '?')} {getattr(lib, 'form', '?')}) and back")
    st.ref = RF.Reform(device, interleaved=bool(getattr(lib, "interleaved", False)), perm13=getattr(lib, "perm13", None), perm2=getattr(lib, "perm2", None))
    own = _Own()
    for l in sorted(lib.experts):
        for j, e in enumerate(lib.experts[l]):
            if int(e) >= 0 and len(own.at) < CHECK_EXPERTS:
                own.at.append((int(l), j))
    if len(own.at) < CHECK_EXPERTS:
        raise RuntimeError(f"this card holds {len(own.at)} experts, the check needs {CHECK_EXPERTS}")
    room = RF.record_room(device)
    rec = RF.fields_of(room)
    for l, j in own.at:
        why = RF.prove(st.ref, lib, l, j, int(lib.experts[l][j]), room)
        if why:
            raise RuntimeError(why)
        v = lib.view(l)
        own.raw.append({f: v[f][j * RF.NSH: (j + 1) * RF.NSH] for f in RF.ONECAT})
        st.ref.to_marlin(own.raw[-1], rec)
        own.sums.append(_sum(rec))
        own.raw_sums.append(_sum(own.raw[-1]))
    row, pair = RF.row_like(lib.view(own.at[0][0])), torch.stack([own.raw[0]["g13"].reshape(-1)[0], own.raw[0]["g2"].reshape(-1)[0]])
    own.ms["changes into the others' form"] = _timed(device, 4, lambda: st.ref.to_marlin(own.raw[0], rec))
    own.ms["into its own"] = _timed(device, 4, lambda: st.ref.to_onecat(rec, row, pair))
    if getattr(device, "type", "cpu") == "cuda":
        ram = {f: t.cpu().pin_memory() for f, t in row.items()}
        own.ms["came out of the RAM's ring"] = _timed(device, 4, lambda: [row[f].copy_(t, non_blocking=True) for f, t in ram.items()])
    return own


def open_station(cpu_group: Any, device: Any, *, rank: int, host_rank: int, peers: Sequence[int], members: Sequence[int], world: int, geo: Mapping[int, Mapping[str, int]], alike: bool,
                 rows_of: Callable[[int, int], Dict[str, torch.Tensor]], picks: Sequence[Tuple[int, int]], lib: Any, cuda: Any, n: Optional[int] = None) -> Optional[Station]:
    """COLLECTIVE, never raises for one rank's failure. ``geo`` = {layer: {field: bytes of one expert}} in the 5090's form (the same on every rank); ``rows_of(layer, row)`` = this card's row in that form (a V100
    with a form of its own: ``lib``), ``picks`` = its rows for the check. Every pair of cards that goes over a landing area carries two whole experts each way and is held against their owner's sums."""
    n = places() if n is None else int(n)
    if n <= 0 or not members or not geo:
        return None
    seat = lambda r: peers.index(r) if r in peers else HOST   # noqa: E731
    pl = Places(geo, n, world)
    own_t, offer, b = None, None, None
    if rank in members:
        try:
            b = cd.Block([pl.size], device, pin=True)
            own_t = b.alloc(pl.size)[1]
            offer = dict(b.offer(), check=[pl.check])
        except Exception as exc:  # noqa: BLE001 -- told to the others, who stand at the gather
            offer = cd._nothing(f"{type(exc).__name__}: {exc}")
    offers = {m: o for m, o in enumerate(sd._gather(cpu_group, offer)) if m in members and o is not None}

    def no(why: str) -> Callable:
        def way(_w: int, _o: Any) -> Any:
            raise RuntimeError(why)
        return way

    ways = (cd.over_barlink if rank == host_rank or not alike else no("the V100 reads and writes this card itself"),
            (lambda w, o: cd.over_nvidia(w, o, device)) if not alike else no("the V100s open each other's arenas"))
    area = [SimpleNamespace(buf=own_t, layout=SimpleNamespace(check_off=pl.check))] if own_t is not None else []
    still = cd.Still()
    reach, shut = cd.open_direct(cpu_group, device, offers, area, rank=rank, members=members, world=world, cuda=cuda, host_rank=host_rank, ways=ways, still=still)
    stream = lambda: torch.cuda.current_stream(device).cuda_stream if getattr(device, "type", "cpu") == "cuda" else 0   # noqa: E731
    st = Station(pl, alike, lambda d, s, k: cuda.memcpy_async(int(d), int(s), int(k), stream()), {seat(w): r.ptr(w, 0) for w, r in reach.items()}, own_t)
    if own_t is not None:
        st.base[seat(rank)] = int(own_t.data_ptr())
    st.regions = reach                                         # (the mappings live as long as this)
    st.stays = {seat(m): str(o.get("stays", "")) for m, o in offers.items()}
    st.block, st.stuck, st.readers = b, still.mine, {seat(m): {seat(r) for r in range(world) if r != m and ((r, m) not in shut or (r, m) in still.pairs)} for m in offers}
    own, why = _Own(), ""
    try:
        st.ready(device)
        if rank in members and not alike:
            own = _own_of_v100(lib, st, device)
        else:
            own.at = [(int(l), int(j)) for l, j in picks][:CHECK_EXPERTS]
            own.rows = [rows_of(l, j) for l, j in own.at]
            own.sums = [_sum(r) for r in own.rows]
        if len(own.at) < min(CHECK_EXPERTS, n):
            raise RuntimeError(f"{len(own.at)} experts to check with")
    except Exception as exc:  # noqa: BLE001 -- this card's pairs do not stand, by name
        why = f"{type(exc).__name__}: {exc}"[:300]
    told = sd._gather(cpu_group, (why, own.at, own.sums, own.raw_sums))
    t = _Check(cpu_group, device, st, rank, told, own, seat)
    for m in members:
        for c in [host_rank] + ([r for r in peers if r not in members] if not alike else []):
            bad = shut.get((c, m)) or next((f"rank {r}: {told[r][0]}" for r in (m, c) if told[r][0]), "")
            t.pair(m, c, bad, min(CHECK_EXPERTS, n))
        for c in members if not alike else ():
            if c != m:
                t.pair(m, c, shut.get((c, m)) or next((f"rank {r}: {told[r][0]}" for r in (m, c) if told[r][0]), ""), min(CHECK_EXPERTS, n), raw=True)
    # (from here on no rank waits for another one)
    if rank in members:
        logger.info("%s seat %d ON: %d places of %.2f MiB, %d MiB in one piece, open to %s%s", MARK, seat(rank), n, pl.stride / 2**20, (own_t.numel() if own_t is not None else 0) >> 20,
                    ", ".join("the 5090" if c == HOST else f"seat {c}" for c in sorted({c for ab in st.gbps if seat(rank) in ab for c in ab} - {seat(rank)})) or "nobody",
                    ("; an expert " + ", ".join(f"{k} in {v:.2f} ms" for k, v in own.ms.items())) if own.ms else "")
    own.rows, own.raw = [], []
    if getattr(device, "type", "cpu") == "cuda":
        try:
            torch.cuda.empty_cache()                           # (the check's experts beside the arena: a few MiB nobody has booked)
        except Exception as exc:  # noqa: BLE001 -- they stay in torch's pool
            logger.warning("%s seat %d: the check's memory is not given back: %s: %s", MARK, seat(rank), type(exc).__name__, exc)
    return st


class _Check:
    """The pairs one after the other, so that a rate is the pair's own. The V100's place stands in the middle: what a card has written there is looked at by the V100, what the V100 has laid there by the card."""

    def __init__(self, cpu_group: Any, device: Any, st: Station, rank: int, told: Sequence[Any], own: _Own, seat: Callable[[int], int]):
        self.g, self.dev, self.st, self.rank, self.told, self.own, self.seat = cpu_group, device, st, rank, told, own, seat

    def _on(self, who: int, fn: Callable[[], Any]) -> Tuple[Any, str]:
        """``fn`` on rank ``who`` -> (its result, '' or why not), the same on every rank."""
        got, why = None, ""
        if self.rank == who:
            try:
                got = fn()
            except Exception as exc:  # noqa: BLE001 -- this pair's verdict
                why = f"{type(exc).__name__}: {exc}"[:300]
                try:
                    sd._cur_sync(self.dev)
                except Exception:  # noqa: BLE001
                    pass
        return sd._gather(self.g, (got, why))[who]

    def _rate(self, k: int, rows: Sequence[Mapping[str, torch.Tensor]], fn: Callable[[int], None]) -> float:
        ms = [_timed(self.dev, 2, lambda i=i: fn(i)) for i in range(k)]
        return max(sum(int(t.numel()) * int(t.element_size()) for t in rows[i].values()) / max(1e-9, m) / 1e6 for i, m in enumerate(ms))

    def pair(self, m: int, c: int, bad: str, k: int, raw: bool = False) -> None:
        """Rank ``c`` and the landing area of rank ``m``, both ways; ``raw``: two V100s, the other one only takes."""
        s, o, st, own = self.seat(m), self.seat(c), self.st, self.own
        if bad:
            st.why.update({(s, o): bad, (o, s): bad} if not raw else {(o, s): bad})
            return
        if not raw:
            at, sums = self.told[c][1], self.told[c][2]
            rate, why = self._on(c, lambda: self._rate(k, own.rows, lambda i: st.put(s, at[i][0], i, own.rows[i])))

            def look() -> None:
                sd._cur_sync(self.dev)
                for i in range(k):
                    here = st.fields(at[i][0], i)
                    if _sum(here) != tuple(sums[i]):
                        raise RuntimeError(f"layer {at[i][0]} row {at[i][1]} arrived with another check sum")
                    if st.ref is not None:
                        self._there_and_back(at[i][0], here)

            said = self._on(m, look)[1] if not why else why
            if said:
                st.why[(s, o)] = said
            else:
                st.gbps[(s, o)] = float(rate)
        at, sums = self.told[m][1], self.told[m][3 if raw else 2]

        def lay() -> None:
            for i in range(k):
                if raw or st.ref is None:
                    st.put(s, at[i][0], i, own.raw[i] if raw else own.rows[i])
                else:
                    st.ref.to_marlin(own.raw[i], typed(st.fields(at[i][0], i)))
            sd._cur_sync(self.dev)

        _n, why = self._on(m, lay)

        def fetch() -> float:
            to = [_like(own.raw[0]) if raw else {f: torch.empty(b, dtype=torch.uint8, device=self.dev) for f, (_o, b) in st.geo.off[at[i][0]][0].items()} for i in range(k)]
            rate = self._rate(k, to, lambda i: st.get(s, at[i][0], i, to[i]))
            for i in range(k):
                if _sum(to[i]) != tuple(sums[i]):
                    raise RuntimeError(f"layer {at[i][0]} row {at[i][1]} of rank {m} reads with another check sum")
            return rate

        rate, said = self._on(c, fetch) if not why else (None, why)
        if said:
            st.why[(o, s)] = said
        else:
            st.gbps[(o, s)] = float(rate)

    def _there_and_back(self, layer: int, here: Mapping[str, torch.Tensor]) -> None:
        """Another card's expert into this card's form and back: the same bytes, but for the rounded globals, which come from the checkpoint when it is landed."""
        from flliper.srt.layers.moe import formhp_card_reform as RF

        st, rec = self.st, typed(here)
        row = _like(self.own.raw[0])
        g = torch.stack([st.ref.nl.global_scale_marlin_to_f32(rec["gs13"])[0], st.ref.nl.global_scale_marlin_to_f32(rec["gs2"])[0]])
        st.ref.to_onecat(rec, row, g)
        if any(bool(RF.no_scale(row[f]).any()) for f in ("c13", "c2")):
            return                                             # (a free row of that card: its bytes have arrived, but they are nobody's scales)
        back = RF.fields_of(RF.record_room(self.dev))
        st.ref.to_marlin(row, back)
        why = RF.differ(back, rec)
        if why:
            raise RuntimeError(f"an expert of layer {layer} does not come back as he was: {why}")


def typed(fields: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """The Marlin fields of a place with their own types and shapes."""
    from flliper.srt.layers.moe.formhp_arena_1cat import marlin_shapes

    return {f: fields[f].view(dt).view(shape) for f, (shape, dt) in marlin_shapes().items()}
