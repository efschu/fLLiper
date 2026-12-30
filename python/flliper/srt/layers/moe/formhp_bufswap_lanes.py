# SPDX-License-Identifier: Apache-2.0
"""formhp-buffer-swap-1119 S2b -- the LOAD LANES of the buffer-swap executor: one command queue and one done board per card in shared memory.

Every card loads its new experts ITSELF, over its OWN link, straight from the shared form ring into its buffer row -- no mailbox, no
staging over the 5090, NO control record (a load into a buffer row changes no table: nobody routes to that row). Only the switch is a record (one COMMIT).

Layout (one file in ``/dev/shm``, created by the host, mapped by every card's process by its path -- the same discipline as the swap mailbox)::

    header   int64[8]                     magic, version, n_seats, capacity, 1 = the last seat is the host's own (LaneBoard.own_seat), ...
    per seat:
      head   int64[8]                     [0] = the last command seq the host published (monotone; written AFTER the command)
      cmds   int64[capacity][CMD_WORDS]   ring of commands, slot = seq % capacity:
                                          (seq, layer, expert, dst_row, ring_id, src_off, nbytes, group)
      done   int64[capacity][DONE_WORDS]  the card's answer per command slot: (seq, status, t_ns, aux)

The host never reuses a command slot before the card answered the seq it holds (``post`` refuses -- the capacity is the card's in-flight bound).
A card answers ``DONE`` only after its copy completed AND its own scale gate passed; ``FAIL`` with an aux code otherwise. One failed load concerns one
command (one group waits / is re-planned), never a whole batch.

:class:`RemoteHold` lets the host's form ring keep a slot until the card's board says the copy out of it finished (``FormStore.hold``).
:class:`SeatLoader` is the card side: ``poll()`` (called at the card's round boundary or by its loader thread, never blocking) takes the new commands,
issues each copy on the card's copy stream (``land(layer, expert, row, src_u8, ring_id) -> event``), and answers every command whose event completed.
"""

from __future__ import annotations

import collections
import logging
import os
import struct
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

MAGIC = 0x5357504C414E4531   # "SWPLANE1"
VERSION = 1
HDR_WORDS = 8
HEAD_WORDS = 8
CMD_WORDS = 8
DONE_WORDS = 4
#: command fields
C_SEQ, C_LAYER, C_EXPERT, C_ROW, C_RING, C_OFF, C_NBYTES, C_GROUP = range(8)
#: done fields
D_SEQ, D_STATUS, D_TNS, D_AUX = range(4)
#: a command's fields behind its seq, and an answer line nobody has written yet
_FIELDS, _NO_ANSWER = struct.Struct(f"{CMD_WORDS - 1}q"), struct.Struct(f"{DONE_WORDS}q")
PENDING, DONE, FAIL = 0, 1, 2
#: on the host's side: the card has answered, and nobody has kept what it said (:attr:`LaneBoard.ARCHIVE_MAX`). Certain is only that it is through with the command. Whoever wants to know whether that went well takes it for "no"
UNKNOWN = 3
#: ring ids
RING_MARLIN, RING_ONECAT = 0, 1
#: formhp-pf2b-layerbound-1121 (3): the Marlin ring again, for a RAW landing -- the record at ``src_off`` goes into row ``dst_row`` of the arena of ``layer``
#: and NOTHING is booked: the row does not become a copy of ``(layer, expert)`` (no shadow entry, no switch can flip to it). ``layer`` is only the
#: destination arena; the record may be an expert of ANOTHER layer (``expert`` is carried for the log). Two users, one mechanism: a layer-bound PF2b
#: episode fills the rows of the layers a stage card does not compute with the experts of the layers it does (its episode pool), and puts the rows'
#: own experts back before the first decode round after it (the decode's tables never changed -- only the content of these rows did, for the episode).
RING_MARLIN_RAW = 2
#: nemochonk-1220 (v13): a load WITHOUT host bytes -- the card lands the expert from its OWN checkpoint into ``dst_row`` (the V100 members of
#: a raw-format checkpoint, mailbox mode 'ckpt' of v9: the grouped MXFP4 / FP8 form has no record ring). The command carries offset 0 and 0 bytes; a card maps an
#: empty view for it (``formhp_bufswap_peer.V100CkptLoader``), a card without that loader answers FAIL AUX_RING by name.
RING_CKPT = 3
#: nemochonk-1221 (k46e; device 21.12., d3f4d42647: TP1 / TP2 died at the first flip -- "COMMIT job 1: expert (4, 4) enters slot 150 of this
#: peer but no DOWN slot carries its bytes [shadow(l,e)=None ...]"): a BOOKING without bytes -- the host already wrote the expert into ``dst_row`` card to
#: card over BAR1 (the exchange's moves job, done before this command is posted); the card books the row as a ready copy of ``(layer, expert)`` in its
#: shadow book (the switch then flips it like a row its own loader landed). Offset 0, 0 bytes, an empty mapped view.
RING_P2P_BOOK = 4
#: formhp-422b-1222: the OTHER way -- the card copies its arena row ``dst_row`` (it holds ``(layer, expert)``) into the host's RAM: ``src_off`` = the byte offset of
#: the CPU row's gate / up part in the shared cold file, ``nbytes`` its length (the card has that file mapped and page-locked). Nothing is booked on the card.
RING_RAM_OUT = 5
#: nemochonk-422b-1223: straight UP -- ``(layer, expert)`` from its CPU row in the shared cold file (``src_off`` / ``nbytes`` as above) into arena row ``dst_row``;
#: booked like a load from the ring. No record ring between RAM and card (Basalt copies ``blob(layer, in)`` straight into the slot).
RING_RAM_IN = 6
#: nemochonk-422b-1223: out of ANOTHER PARTNER CARD's arena row over BAR1 (``src_off`` = ``formhp_card_paths.pack_source(seat, row)``, no bytes) into arena row
#: ``dst_row`` of this card, copied by this card; booked like a load from the ring. The source row stays routed until the switch.
RING_P2P_IN = 7
#: formhp-pd-1227 (FORMHP-PD): the card copies its arena row ``dst_row`` (it holds ``(layer, expert)``) into a place of the host's landing memory (``formhp_landing.Landing``: a page-locked file of its own,
#: attached at the first such command): ``src_off`` / ``nbytes`` = that place, the row's gate / up part first, its down part behind it, as in the cold file. Nothing is booked, the row stays what it is.
RING_LANDING = 8
#: formhp-pd-1228 (FORMHP-PD): the card opens its part in the host card's wide pieces (``formhp_pd_help``: a thread of its own beside this lane). No bytes, nothing is booked
RING_HELP = 9
#: FORMHP-CARD-PUSH (formhp_card_push): straight out of a card nobody can read (a V100: its arena cannot be exported) into another partner card's row, as TWO commands that know each other. OUT goes to the
#: card that holds ``(layer, expert)`` in its row ``dst_row``: it writes the row into the other card's, over that card's BAR1; nothing is booked there. TAKE goes to the card that gets it into ``dst_row``: it
#: says when no round of its own reads that row any more, and is done when the other command is; booked like a load. ``src_off`` = :func:`formhp_card_push.pack`, no bytes
RING_P2P_OUT, RING_P2P_TAKE = 10, 11
#: FORMHP-CARD-STATION (formhp_card_station): an expert by way of a V100's landing area, in the form of the 5090 and the 3080s. GIVE = the card lays its arena row ``dst_row`` (it holds ``(layer, expert)``) into a
#: place there; nothing is booked. TAKE = the card takes ``(layer, expert)`` out of a place into its row ``dst_row``, behind another card's GIVE where the command names one; booked like a load. The V100 changes
#: the form on its side of the place. ``src_off`` = :func:`formhp_card_station.pack`, no bytes
RING_STATION_GIVE, RING_STATION_TAKE = 12, 13
#: FAIL aux codes
AUX_COPY, AUX_GATE, AUX_RING, AUX_ROW = 1, 2, 3, 4
#: v100-direkt-qwen-1228: this one expert cannot be taken into the other form (his gate and his up scale differ, or nobody knows them): the way is as good as before, he goes over the rings
AUX_EXPERT = 5
RAW_ISSUE_ENV = "FLLIPER_FORMHP_BUFSWAP_RAW_ISSUE"


def raw_issue() -> int:
    """formhp-pf2b-rawissue-1124 (135): the RAW commands a card issues in ONE poll (default 64; 0 = the lane's ``max_issue``, as before).

    The card's load thread issues at most FLLIPER_FORMHP_BUFSWAP_PEER_THREAD_ISSUE = 8 commands a poll: the poll runs under the lock the card's
    decode round takes, and 8 copies bound what a round can wait for it. A RAW command belongs to a layer-bound PF2b episode -- its placement and
    its put-back, in which the card computes no decode round at all -- and the 8 a poll made the lane's rate the limit: Z1C42 / Z1C47, every
    episode: "FILL card=rank1 ... rows=1109 ... gib_s=7.53-8.71", "BACK(episode end) card=rank1 ... rows=4049 ... wall_ms=1167-1290 gib_s=6.99-
    8.32" on a link that carries 13-14 GB/s (and 21 GiB/s card -> card: "3080<->3080 2451 ... 300 ms") -- the put-back's 1.2-1.5 s are most
    of an episode's end, the fill's 0.5-0.6 s a third of its placement."""
    try:
        return max(0, int(float(os.environ.get(RAW_ISSUE_ENV, "") or 64)))
    except ValueError:
        return 64


class LaneError(RuntimeError):
    """A refusal by name (full queue, foreign file, a seq out of order). ``aux``: the reason's number the host is to hear instead of the place where it came up."""

    def __init__(self, *args: Any, aux: int = 0):
        super().__init__(*args)
        self.aux = int(aux)


class NotThrough(LaneError):
    """A copy has failed half way, and whether those before it are through cannot be told (:func:`wait_through`). The row or the place they go to is nobody's from then on: the command stays unanswered."""


class NotKept(LaneError):
    """A card has answered a command, long ago, and what it said is not kept any more (:data:`UNKNOWN`). It is through with the command: nothing of it is under way."""


class Never:
    """The event of copies nobody can wait for."""
    failed = False

    def __init__(self, why: Any):
        self.why = str(why)

    def query(self) -> bool:
        return False

    def synchronize(self) -> None:
        raise NotThrough(self.why)


def wait_through(stream: Any, what: str) -> None:
    """Called where a copy has failed half way: comes back when those that had begun on ``stream`` (None = there is no card) are through. Whoever hears of the failure gives the row to somebody else, and a late byte would make
    him another one. Raises :class:`NotThrough`, with an error line, where it cannot be told."""
    if stream is None:
        return
    try:
        stream.synchronize()
    except Exception as lost:
        why = f"{what}: a copy failed half way, and the ones before it cannot be waited for ({type(lost).__name__}: {str(lost)[:200]})"
        logger.error("FORMHP-BUFSWAP %s -- that row is nobody's from here on", why)
        raise NotThrough(why) from lost


def bytes_needed(n_seats: int, capacity: int) -> int:
    per = HEAD_WORDS + capacity * (CMD_WORDS + DONE_WORDS)
    return 8 * (HDR_WORDS + n_seats * per)


@dataclass
class Cmd:
    seq: int
    layer: int
    expert: int
    dst_row: int
    ring_id: int
    src_off: int
    nbytes: int
    group: int


class LaneBoard:
    """The shared queues + boards over one int64 array (a numpy view of the shared file, or of plain memory in a test)."""

    ARCHIVE_MAX = 1 << 16

    def __init__(self, words: np.ndarray, n_seats: int, capacity: int, create: bool, own: bool = False):
        """``own`` (at the creation; the header keeps it): the last seat is no card's. The host posts there what its own copy engine is ordered to do, and the engine answers it, so that a card's command can wait for it
        like for another card's (:attr:`own_seat`, ``formhp_card_station.Job``)."""
        if words.dtype != np.int64:
            raise LaneError("the lane board needs an int64 view")
        need = bytes_needed(n_seats, capacity) // 8
        if words.size < need:
            raise LaneError(f"lane board has {words.size} words, needs {need}")
        # formhp-buffer-swap-1119 (P2B71, py-spy TP0: the prefill's form stream in FormStore._victim -> RemoteHold.query -> status -> memmap
        # __getitem__ / __array_finalize__ -- every slice of a np.memmap builds a new memmap object): a plain ndarray view of the same pages
        self.w = words.view(np.ndarray) if isinstance(words, np.memmap) else words
        #: the same words for who reads or writes one at a time: a third of what a numpy index takes
        self.m = memoryview(self.w)
        self.n_seats = int(n_seats)
        self.cap = int(capacity)
        if create:
            self.w[:need] = 0
            self.w[0:5] = (MAGIC, VERSION, self.n_seats, self.cap, int(own))
        elif int(self.w[0]) != MAGIC or int(self.w[1]) != VERSION or int(self.w[2]) != self.n_seats or int(self.w[3]) != self.cap:
            raise LaneError(f"lane board header {self.w[0:4].tolist()} does not match (seats {self.n_seats}, capacity {self.cap})")
        #: whose lines the host's own engine answers; -1 = nobody's
        self.own_seat = self.n_seats - 1 if int(self.w[4]) else -1
        self._per = HEAD_WORDS + self.cap * (CMD_WORDS + DONE_WORDS)
        self._next_seq = {s: int(self._head(s)[0]) + 1 for s in range(self.n_seats)}
        #: (seat, seq) -> (status, aux) of answered commands whose slot the host reused (host side only; bounded)
        self._archive: "collections.OrderedDict[Tuple[int, int], Tuple[int, int]]" = collections.OrderedDict()

    # -- addressing -------------------------------------------------------------------------------------------------------------
    def _base(self, seat: int) -> int:
        if not 0 <= int(seat) < self.n_seats:
            raise LaneError(f"seat {seat} out of 0..{self.n_seats - 1}")
        return HDR_WORDS + int(seat) * self._per

    def _head(self, seat: int) -> np.ndarray:
        b = self._base(seat)
        return self.w[b:b + HEAD_WORDS]

    def _cmd(self, seat: int, k: int) -> np.ndarray:
        b = self._base(seat) + HEAD_WORDS + int(k) * CMD_WORDS
        return self.w[b:b + CMD_WORDS]

    def _done(self, seat: int, k: int) -> np.ndarray:
        b = self._base(seat) + HEAD_WORDS + self.cap * CMD_WORDS + int(k) * DONE_WORDS
        return self.w[b:b + DONE_WORDS]

    # -- the host side ----------------------------------------------------------------------------------------------------------
    def free_slots(self, seat: int) -> int:
        """How many commands the host may post to ``seat`` now (slots whose previous command was answered or never used).
        nemochonk-1223: one pass over the two seq columns (a loop over the 128 slots took 0.39 ms on the round thread, asked before every booking)."""
        b = self._base(seat) + HEAD_WORDS
        old = self.w[b + C_SEQ:b + self.cap * CMD_WORDS:CMD_WORDS]
        b += self.cap * CMD_WORDS
        held = np.flatnonzero((old != 0) & (self.w[b + D_SEQ:b + self.cap * DONE_WORDS:DONE_WORDS] != old))
        return self.cap if held.size == 0 else int(((held - self._next_seq[int(seat)]) % self.cap).min())

    def can_post(self, seat: int, n: int = 1) -> bool:
        """``free_slots(seat) >= n``, read from the next ``n`` slots alone (nemochonk-422b-1225: every expert that changes places asks four times)."""
        b, m, cap, s = self._base(seat) + HEAD_WORDS, self.m, self.cap, self._next_seq[int(seat)]
        if int(n) > cap:
            return False
        for i in range(int(n)):
            k = (s + i) % cap
            old = m[b + k * CMD_WORDS + C_SEQ]
            if old and m[b + cap * CMD_WORDS + k * DONE_WORDS + D_SEQ] != old:
                return False
        return True

    def post(self, seat: int, cmds: Sequence[Tuple[int, int, int, int, int, int, int]]) -> List[int]:
        """Publish commands ``(layer, expert, dst_row, ring_id, src_off, nbytes, group)`` to ``seat`` -> their seqs. Every command is written
        before the head moves (a card never reads a half-written command). Raises when the card has not answered enough slots."""
        if not self.can_post(seat, len(cmds)):
            raise LaneError(f"seat {seat}: {len(cmds)} commands but only {self.free_slots(seat)} answered slots (in-flight bound {self.cap})")
        seqs, seat, m, cap, archive = [], int(seat), self.m, self.cap, self._archive
        head = self._base(seat)
        at0 = head + HEAD_WORDS
        done0 = at0 + cap * CMD_WORDS
        for c in cmds:                                  # (by the word, without a view a field: every expert that changes places comes through here twice)
            seq = self._next_seq[seat]
            at, d = at0 + (seq % cap) * CMD_WORDS, done0 + (seq % cap) * DONE_WORDS
            old = m[at + C_SEQ]
            if old:
                # formhp-buffer-swap-1119 (P2B74: in_flight stuck at 3569, the board all answered): the slot's previous command was answered,
                # but its group may not have read the answer yet -- once the slot is reused, status(old) read PENDING for ever and the group held its rows.
                # The answer moves to the host's archive first.
                archive[(seat, old)] = (m[d + D_STATUS], m[d + D_AUX])
                if len(archive) > self.ARCHIVE_MAX:
                    archive.popitem(last=False)
            _FIELDS.pack_into(m, 8 * at + 8, *map(int, c))
            _NO_ANSWER.pack_into(m, 8 * d, 0, 0, 0, 0)
            m[at + C_SEQ] = seq     # the seq last: a card that sees it sees the fields
            seqs.append(seq)
            self._next_seq[seat] = seq + 1
        if seqs:
            m[head] = seqs[-1]
        return seqs

    def post_rows(self, seat: int, cmds: np.ndarray) -> int:
        """nemochonk-1223: :meth:`post` for ``[n, 7]`` commands at once -> the first of their n consecutive seqs. Same order: every field, then the seqs, then the head."""
        n, seat = int(cmds.shape[0]), int(seat)
        free = self.free_slots(seat)
        if n > free or n <= 0:
            raise LaneError(f"seat {seat}: {n} commands but only {free} answered slots (in-flight bound {self.cap})")
        first = self._next_seq[seat]
        seqs = np.arange(first, first + n, dtype=np.int64)
        k = seqs % self.cap
        b = self._base(seat) + HEAD_WORDS
        c = self.w[b:b + self.cap * CMD_WORDS].reshape(self.cap, CMD_WORDS)
        d = self.w[b + self.cap * CMD_WORDS:b + self.cap * (CMD_WORDS + DONE_WORDS)].reshape(self.cap, DONE_WORDS)
        for old, st, aux in zip(c[k, C_SEQ].tolist(), d[k, D_STATUS].tolist(), d[k, D_AUX].tolist()):
            if old:
                self._archive[(seat, old)] = (st, aux)
        while len(self._archive) > self.ARCHIVE_MAX:
            self._archive.popitem(last=False)
        c[k, 1:] = cmds
        d[k] = 0
        c[k, C_SEQ] = seqs            # the seqs last: a card that sees one sees its fields
        self._next_seq[seat] = first + n
        self._head(seat)[0] = first + n - 1
        return first

    def answers(self, seat: int, first: int, n: int) -> Tuple[int, int]:
        """nemochonk-1223: of the ``n`` commands from ``first`` on: (not answered yet, answered FAIL or something nobody has kept)."""
        seqs = np.arange(int(first), int(first) + int(n), dtype=np.int64)
        b = self._base(seat) + HEAD_WORDS + self.cap * CMD_WORDS
        d = self.w[b:b + self.cap * DONE_WORDS].reshape(self.cap, DONE_WORDS)[seqs % self.cap]
        if bool((d[:, D_SEQ] == seqs).all()):
            return 0, int((d[:, D_STATUS] == FAIL).sum())
        got = [self.status(seat, int(q))[0] for q in seqs]       # (a slot already used again: its answer is in the archive)
        return got.count(PENDING), got.count(FAIL) + got.count(UNKNOWN)

    def status(self, seat: int, seq: int) -> Tuple[int, int]:
        """(status, aux) of command ``seq`` on ``seat``: PENDING until the card answered THIS seq. A line is used again only behind its answer (:meth:`can_post`), so a command whose line is another's by now was answered:
        what it said stands in the archive, or it is :data:`UNKNOWN` -- never PENDING, for which somebody would wait for ever."""
        b = self._base(seat) + HEAD_WORDS + self.cap * CMD_WORDS + (int(seq) % self.cap) * DONE_WORDS
        m = self.m
        if m[b + D_SEQ] != int(seq):
            got = self._archive.get((int(seat), int(seq)))
            return got if got is not None else (UNKNOWN if self._next_seq[int(seat)] > int(seq) + self.cap else PENDING, 0)
        return m[b + D_STATUS], m[b + D_AUX]

    def answered(self, seat: int, seq: int) -> bool:
        """formhp-pd-1228: has the card answered command ``seq``, whatever it said? A line is used again only behind its answer, so a command whose line is another's by now was answered, even where nobody kept what it said."""
        return self.status(seat, seq)[0] != PENDING

    # -- the card side ----------------------------------------------------------------------------------------------------------
    def head(self, seat: int) -> int:
        return int(self._head(seat)[0])

    def read(self, seat: int, seq: int) -> Optional[Cmd]:
        c = self._cmd(seat, int(seq) % self.cap)
        if int(c[C_SEQ]) != int(seq):
            return None
        v = [int(x) for x in c.tolist()]
        return Cmd(v[C_SEQ], v[C_LAYER], v[C_EXPERT], v[C_ROW], v[C_RING], v[C_OFF], v[C_NBYTES], v[C_GROUP])

    def answer(self, seat: int, seq: int, status: int, aux: int = 0) -> None:
        d = self._done(seat, int(seq) % self.cap)
        d[D_STATUS] = int(status)
        d[D_AUX] = int(aux)
        d[D_TNS] = time.monotonic_ns()
        d[D_SEQ] = int(seq)     # last: the host that sees the seq sees the status

    # -- between two cards ------------------------------------------------------------------------------------------------------
    def note(self, seat: int, seq: int, word: int) -> None:
        """A word about a command that is not answered yet, for the card that works with this one (:meth:`noted`); the host does not read it."""
        self._done(seat, int(seq) % self.cap)[D_AUX] = int(word)

    def noted(self, seat: int, seq: int) -> int:
        """The word of ``seat`` about command ``seq``; 0 = none, or it is answered."""
        k = int(seq) % self.cap
        d = self._done(seat, k)
        return int(d[D_AUX]) if int(self._cmd(seat, k)[C_SEQ]) == int(seq) and int(d[D_SEQ]) != int(seq) else 0

    def said(self, seat: int, seq: int) -> int:
        """What ``seat`` has answered to command ``seq``, asked by another card: PENDING, DONE or FAIL; FAIL as well where its line is another command's by now (nobody here keeps the answers)."""
        k = int(seq) % self.cap
        now = int(self._cmd(seat, k)[C_SEQ])
        d = self._done(seat, k)
        if int(d[D_SEQ]) == int(seq):
            st = int(d[D_STATUS])
            return st if int(self._cmd(seat, k)[C_SEQ]) == int(seq) else FAIL
        return FAIL if now > int(seq) else PENDING

    def line(self, seat: int, seq: int) -> Tuple[int, int]:
        """(address, number) of the answer to command ``seq`` of ``seat``, for the thread of the swap engine that waits for it or writes it (``formhp_swap_engine.submit_moves_async``)."""
        return int(self.w.ctypes.data) + 8 * (self._base(seat) + HEAD_WORDS + self.cap * CMD_WORDS + (int(seq) % self.cap) * DONE_WORDS), int(seq)

    def next_seq(self, seat: int) -> int:
        """(The host.) The number the next command to ``seat`` gets."""
        return int(self._next_seq[int(seat)])

    def numbers(self) -> Dict[int, int]:
        """(The host.) :meth:`next_seq` of every seat: what has been posted since then has a number from there on."""
        return dict(self._next_seq)


def create_shared(path: str, n_seats: int, capacity: int, own: bool = False) -> LaneBoard:
    """The host creates the board file (kept until the boot ends: the cards map it by path); ``own`` = with one seat more, for its own engine (``LaneBoard.own_seat``)."""
    n_seats = int(n_seats) + int(own)
    n = bytes_needed(n_seats, capacity)
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.ftruncate(fd, n)
    finally:
        os.close(fd)
    return LaneBoard(np.memmap(path, dtype=np.int64, mode="r+", shape=(n // 8,)), n_seats, capacity, create=True, own=own)


def attach_shared(path: str, n_seats: int, capacity: int) -> LaneBoard:
    n = bytes_needed(n_seats, capacity)
    return LaneBoard(np.memmap(path, dtype=np.int64, mode="r+", shape=(n // 8,)), n_seats, capacity, create=False)


class RemoteHold:
    """A form-ring slot holder: ``query()`` is True once ``seat`` answered ``seq`` (DONE or FAIL -- either way the copy out of the ring is over). Nobody may ask for a long time, and the board keeps no answer
    for ever (:attr:`LaneBoard.ARCHIVE_MAX`): what tells is :meth:`LaneBoard.answered`. By the status alone such a place was held for good, and whoever needed one more place than were left waited ``wait_s`` for it."""

    def __init__(self, board: LaneBoard, seat: int, seq: int, wait_s: float = 5.0):
        self.board, self.seat, self.seq, self.wait_s = board, int(seat), int(seq), float(wait_s)
        self._done = False

    def query(self) -> bool:
        if not self._done:
            self._done = self.board.answered(self.seat, self.seq)
        return self._done

    def synchronize(self) -> None:
        t0 = time.monotonic()
        while not self.query():
            if time.monotonic() - t0 > self.wait_s:
                raise LaneError(f"seat {self.seat} did not answer load {self.seq} within {self.wait_s:.1f} s (a form-ring slot stays held)")
            time.sleep(0.0005)


class SeatLoader:
    """The card side of one lane. ``rings`` = ring_id -> uint8 tensor/array of the mapped shared ring; ``land(layer, row, src, ring_id)`` issues the copy of
    ``src`` (the record) into the card's row on its copy stream and returns an object with ``query()`` (a CUDA event; None = done synchronously);
    ``gate(layer, row) -> bool`` the card's own scale check of the landed row (False = FAIL, never routed). ``poll()`` never blocks."""

    def __init__(self, board: LaneBoard, seat: int, rings: Mapping[int, Any], land: Callable[[int, int, int, Any, int], Any],
                 gate: Optional[Callable[[int, int], bool]] = None, max_issue: int = 64, booked: Optional[Callable[[Cmd], None]] = None):
        self.board, self.seat = board, int(seat)
        self.rings = dict(rings)
        self.land, self.gate = land, gate
        #: formhp-buffer-swap-1119 S5: called for every command answered DONE (the card books its landed copy -- the switch then flips without a copy)
        self.booked = booked
        self.max_issue = int(max_issue)
        #: (135) RAW commands (a layer-bound episode's fill / put-back: the card runs no decode round then) have their own, larger budget a poll
        self.raw_issue = raw_issue()
        # every command still in the ring is served -- a card that attaches after the host posted must not skip them (the host never posts more than the
        # capacity unanswered, so nothing older than head - capacity + 1 can be waiting)
        self.next_seq = max(1, board.head(seat) - board.cap + 1)
        #: nemochonk-422b-1225 (FORMHP-PARTNER-LEND): ``hold(cmd)`` True = the card is using that row itself: this command and the ones behind it wait for the next poll
        self.hold: Optional[Callable[[Cmd], bool]] = None
        #: ``gives_way()`` True = a round of this card stands at the lock this look is made under: the commands not begun yet wait for the next look
        self.gives_way: Optional[Callable[[], bool]] = None
        #: ``word()``: a number of this card's as it is when a copy begins; the DONE carries it (the aux of :meth:`LaneBoard.status`). None = 0
        self.word: Optional[Callable[[], int]] = None
        self._words: Dict[int, int] = {}
        #: formhp-pd-1227: asked once for a ring this card has not attached yet (``ring_id`` -> its bytes, None = there is none)
        self.open_ring: Optional[Callable[[int], Any]] = None
        self.inflight: List[Tuple[Cmd, Any]] = []
        #: the command ``land`` is called for (:mod:`formhp_card_push` has to know its number)
        self.cmd: Optional[Cmd] = None
        self.stats = {"issued": 0, "done": 0, "fail": 0, "polls": 0}

    def _name_fail(self, where: str, cmd: Cmd, exc: Optional[BaseException]) -> None:
        """formhp-buffer-swap-1119 (P2B71: 45 V100 loads FAILed with AUX_COPY, the reason was swallowed): the first failures of each kind are logged by name."""
        k = "fail_" + where
        self.stats[k] = self.stats.get(k, 0) + 1
        if self.stats[k] <= 8:
            import logging
            logging.getLogger(__name__).warning(
                "FORMHP-BUFSWAP load FAILED seat=%d at %s (#%d): seq=%d layer %d expert %d -> row %d ring %d: %s", self.seat, where, self.stats[k],
                cmd.seq, cmd.layer, cmd.expert, cmd.dst_row, cmd.ring_id, "gate said no" if exc is None else f"{type(exc).__name__}: {exc}"[:400])

    def poll(self) -> int:
        """Answer the finished copies, then issue the new commands (at most ``max_issue``). -> commands answered in this call."""
        self.stats["polls"] += 1
        answered = 0
        keep: List[Tuple[Cmd, Any]] = []
        for cmd, ev in self.inflight:
            if ev is not None and not ev.query():
                keep.append((cmd, ev))
                continue
            ok, aux = True, AUX_GATE
            try:
                ok = self.gate(cmd.layer, cmd.dst_row) if self.gate is not None else True
                if not ok:
                    self._name_fail("gate", cmd, None)
            except Exception as exc:  # noqa: BLE001 -- a gate that raises is a failed gate (named by the aux code)
                self._name_fail("gate", cmd, exc)
                ok = False
            if ok and self.booked is not None:
                try:
                    self.booked(cmd)   # BEFORE the answer: the host switches only what the card has booked
                except Exception as exc:  # noqa: BLE001 -- an unbooked copy is never switched to
                    self._name_fail("book", cmd, exc)
                    ok, aux = False, getattr(exc, "aux", 0) or AUX_GATE
            word = self._words.pop(cmd.seq, 0)
            self.board.answer(self.seat, cmd.seq, DONE if ok else FAIL, word if ok else aux)
            self.stats["done" if ok else "fail"] += 1
            answered += 1
        self.inflight = keep
        head = self.board.head(self.seat)
        issued = 0
        cap_raw = max(int(self.max_issue), int(getattr(self, "raw_issue", 0) or 0))
        while self.next_seq <= head and issued < cap_raw and not (self.gives_way is not None and self.gives_way()):
            cmd = self.board.read(self.seat, self.next_seq)
            if issued >= self.max_issue and (cmd is None or cmd.ring_id != RING_MARLIN_RAW):
                break              # (135) beyond the lane's own budget only RAW commands go on; this one waits for the next poll
            if self.hold is not None and cmd is not None and self.hold(cmd):
                break
            self.next_seq += 1
            if cmd is None:
                continue   # overwritten before we read it: the host only reuses answered slots, so this seq was answered already
            if self.board.status(self.seat, cmd.seq)[0] != PENDING:
                continue   # answered already (a loader that attached late re-reads the ring once)
            ring = self.rings.get(cmd.ring_id)
            if ring is None and self.open_ring is not None:
                try:
                    ring = self.open_ring(cmd.ring_id)
                except Exception as exc:  # noqa: BLE001 -- answered FAIL below
                    self._name_fail("ring", cmd, exc)
                if ring is not None:
                    self.rings[cmd.ring_id] = ring
            if ring is None or cmd.src_off < 0 or cmd.src_off + cmd.nbytes > len(ring):
                self.board.answer(self.seat, cmd.seq, FAIL, AUX_RING)
                self.stats["fail"] += 1
                answered += 1
                continue
            self.cmd = cmd
            if self.word is not None:
                self._words[cmd.seq] = int(self.word())
            try:
                ev = self.land(cmd.layer, cmd.expert, cmd.dst_row, ring[cmd.src_off:cmd.src_off + cmd.nbytes], cmd.ring_id)
            except NotThrough as exc:                         # (never answered: the host keeps the row for this command, the card asks for its end for good)
                self.inflight.append((cmd, Never(exc)))
                continue
            except Exception as exc:  # noqa: BLE001 -- this one load failed: named on the board, the others go on
                self._name_fail("copy", cmd, exc)
                self._words.pop(cmd.seq, None)
                self.board.answer(self.seat, cmd.seq, FAIL, getattr(exc, "aux", 0) or AUX_COPY)
                self.stats["fail"] += 1
                answered += 1
                continue
            self.inflight.append((cmd, ev))
            self.stats["issued"] += 1
            issued += 1
        return answered
