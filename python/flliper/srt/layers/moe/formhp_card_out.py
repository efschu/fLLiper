# SPDX-License-Identifier: Apache-2.0
"""FORMHP-CARD-OUT: a partner card leaves the group and comes back while the server runs. Here: who computes which round, and what the cards tell each other about it. Whose experts lie where, and whose memory goes back to the
driver, is for the caller (formhp_cards); nobody but him decides that a card goes.

OUT, in two records (formhp_control.KIND_SEATS). A round that is named beforehand would not do: if the card's answer is late, the host would have to launch that round without knowing whether the card computes it.
  1. ``ask_to_leave``: "be ready". The card answers, or refuses and says why. It still computes every round it is given, only launches nothing ahead of a request any more, so the host may change its mind for nothing (:meth:`HostSeats.stay`).
  2. ``leave_now``: with that answer in hand the round R is the next one the host launches. On the stream of the rounds, behind R - 1 and in front of R, the 5090 is told that the seat is missing (``backend.gone``), and the card
     that it is missing since R. It stands in front of R by then, nobody has asked it for anything. It lets all its work run out, PARKS and says so (:meth:`HostSeats.parked`): only from then on its memory may go. If it never does,
     the server goes on without it, and its memory stays what it is.
Parked = no kernel, no copy, no look at the card's memory from this process's round loop; whoever else has a thread there asks :func:`parked` first, or is stopped by :data:`ON_PARK`.

IN. Its memory, windows and views are back (the caller's work).
  1. ``ask_to_join``: the whole table goes onto the board, with the number of the last record. No record goes out until the card has taken it over (``HostControl.held``); one that has to, all the same, ends the attempt and
     nothing else, and so does a card that takes longer than :data:`TABLE_S`.
  2. ``join_now``: the 5090 is told, on the stream of the rounds, that the seat is there from the next round R on, and the card gets the number R.

HOW LONG A CARD MAY BE AWAY: for ever. The words by which two cards know a request or an answer count on with the rounds, and are compared modulo 2^32: some 840 000 rounds later (4 to 8 hours) an old one looks NEWER than the one
that is waited for, and old bytes would be taken for a request. So before the card has a part in a round again, every such word of its seat, in its window and in the host's, is set to what the round in front of R leaves there.

THE BOARD is a file in shared memory (:func:`board_path`), a page a seat and one table: a parked card reads no window. A side writes its own words only, the one that counts last.

Third-party projects: looked for (vLLM and SGLang elastic expert parallelism, cuda-checkpoint: plan karten-schalten-1229): they rebuild the group, or stop the whole process. Nothing taken over."""

from __future__ import annotations

import contextlib
import logging
import mmap
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from flliper.srt.layers.moe import formhp_control as FC

logger = logging.getLogger(__name__)
MARK = "FORMHP-CARD-OUT"
#: what a cell of a SEATS record asks of the seat it names
READY, STAY, GONE = 1, 2, 3
#: the host's word on the board, and the card's
NOTHING, LOAD, SERVE, ABORT = range(4)
IN, PARKED, LOADED, REFUSED = range(4)
#: seconds a card has to take the table over; no record goes out meanwhile
TABLE_S = 2.0
#: how often a parked card looks at the board (its processor, host memory), and one that could not rest tries again
LOOK_S, AGAIN_S = 0.005, 1.0
PAGE, WHY = 4096, 512
#: words of a seat's page: the host's (what, for which question, record, round, cells, map) and the card's (state, of which question, record, round, us it took)
H_WHAT, H_ASK, H_REC, H_ROUND, H_CELLS, H_MAP = range(6)
C_STATE, C_ASK, C_REC, C_ROUND, C_US = range(64, 69)

#: called by the card when it is about to park, on its round loop's thread, nothing of the rounds runs any more: each comes back when its own threads leave the card alone. One that raises is named, the card then does not say that it is parked,
#: and asks all of them again after :data:`AGAIN_S`
ON_PARK: List[Callable[[], None]] = []
#: ... and before it computes again
ON_RETURN: List[Callable[[], None]] = []
_PARKED = threading.Event()

#: errands: what has to be done by the thread of this card's round loop, between two rounds and with nothing launched ahead (the driver waits for an empty card where memory or another card's rows are let go: behind a kernel that waits for a
#: request it would wait for ever). (``due()``: is there something? a look at a field, asked at every boundary; ``turn()``: ONE step of it, some ms. -> is there more?) of whoever has any, on every partner card, in the group or parked
ERRANDS: List[Tuple[Callable[[], bool], Callable[[], bool]]] = []


def errand() -> bool:
    """One step of every errand that is due. -> is something left? An errand that fails is named; whoever gave it finds out by himself that nothing has come of it."""
    left = False
    for due, turn in ERRANDS:
        try:
            left = bool(due() and (turn() or due())) or left
        except Exception:  # noqa: BLE001 -- no reason for a card not to compute
            logger.exception("%s an errand of the card failed", MARK)
    return left


def parked() -> bool:
    """Is THIS process's card out of the group, or on its way out? Whoever has a thread that touches the card leaves it alone then, until this is False again. (Any thread; no lock.)"""
    return _PARKED.is_set()


def board_path(env: Any = None) -> str:
    from flliper.srt import formhp_peerwake as PW

    e = os.environ if env is None else env
    return os.path.join(e.get("FLLIPER_FORMHP_SHM_DIR") or "/dev/shm", f"formhp-card-out-{PW.wake_key(e)}")


class Board:
    """``seats`` pages and a table of ``cells`` cells. The host makes it when the first card is asked to leave, a card opens it when it is."""

    def __init__(self, path: str, seats: int, cells: int, make: bool = False):
        self.path, size = path, PAGE * int(seats) + 4 * FC.CELL_WORDS * int(cells)
        if make:
            tmp = f"{path}.{os.getpid()}"
            with open(tmp, "wb") as f:
                f.truncate(size)
            os.replace(tmp, path)                            # (whoever opens it finds all of it, zeroed)
        with open(path, "r+b") as f:
            if os.fstat(f.fileno()).st_size != size:
                raise RuntimeError(f"{MARK}: {path} has {os.fstat(f.fileno()).st_size} bytes, {size} are expected for {seats} seats and {cells} cells")
            self.map = mmap.mmap(f.fileno(), size)
        self.words = np.frombuffer(self.map, np.uint64, seats * PAGE // 8).reshape(seats, PAGE // 8)
        self.table = np.frombuffer(self.map, np.int32, FC.CELL_WORDS * int(cells), seats * PAGE).reshape(int(cells), FC.CELL_WORDS)

    def reason(self, seat: int, text: Optional[str] = None) -> str:
        """The card's words about itself; ``text`` = it writes them."""
        a = PAGE * int(seat) + PAGE - WHY
        if text is not None:
            raw = str(text).encode("utf-8", "replace")[: WHY - 1]
            self.map[a: a + WHY] = raw + bytes(WHY - len(raw))
            return text
        return bytes(self.map[a: a + WHY]).split(b"\0")[0].decode("utf-8", "replace")


def whole_table(tier_map: Any) -> np.ndarray:
    """int32 [layers x experts, 5]: a map as the cells of a record, by its copy in host memory."""
    tier, slot, row = (t.numpy() for t in tier_map.host_tables())
    l, e = np.indices(tier.shape)
    return np.stack([x.reshape(-1).astype(np.int32) for x in (l, e, tier, slot, row)], 1)


def _last_use(ex: Any, round_no: int) -> int:
    """What the last window of the round in front of ``round_no`` leaves in a word that counts requests or answers: older than every use of a later round, and no older than that."""
    g = ex.geometry
    return ex._counter_base % FC.SEQ_MODULUS if int(round_no) <= 0 else ex._use(int(round_no) - 1, int(g.layers_per_round) - 1, 0)


def _set_words(ex: Any, offsets: Sequence[int], value: int) -> None:
    """Words of this process's OWN window."""
    import torch

    word = torch.tensor([int(value) % FC.SEQ_MODULUS], dtype=torch.uint32).view(torch.uint8)
    for off in offsets:
        ex.window[off: off + 4] = word


class HostSeats:
    """The host's side. Every call is made at a round boundary, by the thread that launches the rounds, and comes back at once: ("open", why) = ask again at the next one."""

    def __init__(self, control: Any, live_map: Any, gone: Optional[Callable[[int], Any]], *, tier_of_seat: Callable[[int], int], exchanges: Sequence[Any] = (), busy: Callable[[int], str] = lambda _seat: "",
                 path: Optional[str] = None, clock: Callable[[], float] = time.monotonic, behind: Callable[[], Any] = contextlib.nullcontext):
        #: ``with behind():`` what is written onto the cards in it stands on the stream of the rounds, behind the last one that was launched. This thread has a stream of its own, on which it would be there at once, in the middle
        #: of a round: the 5090 does the rest of that one without the card, which waits for its next layer for good; and the pulse of a record (``HostControl._wake_idle_peers``) lands on a request of the round
        self.behind = behind
        #: ``gone(mask)``: the 5090's rounds from the next one on do without these seats (bit s = seat s); raises, or gives a reason, when nothing has changed. ``busy(seat)``: why the caller's books say this card is not empty
        self.control, self.map, self.gone, self.tier_of_seat, self.busy = control, live_map, gone, tier_of_seat, busy
        self.exchanges = list(exchanges) or [control.ex]
        self.path, self.clock, self.board = path or board_path(), clock, None
        #: seat -> "asked" | "ready" | "leaving" | "out" | "reading" | "read"; a seat that is not here is in the group
        self.state: Dict[int, str] = {}
        self.of: Dict[int, Dict[str, Any]] = {}              # (of each: the record's number, the round, since when, the question on the board)
        self.asks = 0

    # -- helpers
    def _peers(self) -> List[int]:
        return sorted(int(p) for p in self.control.ex.geometry.peers)

    def _open(self) -> Board:
        if self.board is None:
            tier = self.map.host_tables()[0]
            self.board = Board(self.path, len(self._peers()), int(tier.numel()), make=True)
        return self.board

    def _send(self, seat: int, op: int, round_no: int = 0) -> Tuple[Optional[int], str]:
        """(the record's number, "" or what broke off behind the moment it was counted: a card may have it); (None, why) = nothing has gone out. Raises nothing: this thread launches the rounds."""
        sent = int(self.control.n_sent)
        try:
            cells = np.array([[int(seat), op, int(round_no) & 0x7FFFFFFF, int(round_no) >> 31, 0]], np.int32)
            with self.behind():
                return int(self.control.send(cells, FC.tier_map_digest(self.map, prefer_host=True), kind=FC.KIND_SEATS, stamp=int(round_no))), ""
        except Exception as exc:  # noqa: BLE001
            why, n = f"{type(exc).__name__}: {exc}", int(self.control.n_sent)
            if n > sent:
                logger.error("%s seat %d: record %d broke off while it was sent (%s)", MARK, seat, n, why)
            return (n if n > sent else None), why

    def _why_not_now(self) -> Optional[str]:
        return self.control.preflight(1, kind=FC.KIND_SEATS)

    def _mask(self, away: Any) -> int:
        return sum(1 << int(s) for s in away)

    def _tell(self, away: Any) -> str:
        """The 5090's word; "" = it holds from the next round on."""
        if self.gone is None:
            return "this server's round kernels know no missing seat"
        try:
            with self.behind():
                why = self.gone(self._mask(away))
        except Exception as exc:  # noqa: BLE001 -- nothing has changed: the caller says why the card stays
            why = f"{type(exc).__name__}: {exc}"
        return str(why) if why not in (None, 0, True, "") else ""

    def _without(self, away: Any, round_no: int) -> None:
        """Everybody else on this side who goes by the cards of the group, from round ``round_no`` on."""
        self.control.away = frozenset(int(s) for s in away)
        ranks = [self._peers()[s] for s in sorted(self.control.away)]
        for ex in self.exchanges:
            ex.set_away(ranks)
        from flliper.srt import formhp_round_tally as RT

        RT.without(ranks, round_no)                          # (a round is judged by the cards that had a part in it, and these rounds are looked at, every one)

    def _refusal(self, n: int, seat: int) -> Optional[str]:
        """Has the seat refused record ``n``? What it said (its log has it, the board as well)."""
        for k in list(self.control.nacks):
            if int(k["seq"]) == n and int(k["kind"]) == FC.KIND_SEATS:
                self.control.nacks.remove(k)
                if int(k["seat"]) == seat:
                    return self._open().reason(seat) or "the card refused, its log says why"
        return None

    def _answered(self, n: int) -> bool:
        """Has every card of the group answered record ``n``? (One record is out at a time: a later one proves it.)"""
        c = self.control
        if c.n_sent == n:
            if not c.acked_nowait():
                return False
            c.verify(block=False)
        return c.n_sent > n or c.expected_fp is None

    # -- out
    def ask_to_leave(self, seat: int) -> Tuple[str, str]:
        """("ready" | "refused" | "open", why). Until :meth:`leave_now` nothing is lost by :meth:`stay`."""
        seat, st = int(seat), self.state.get(int(seat))
        if st == "ready":
            return "ready", ""
        if st == "asked":
            n = self.of[seat]["record"]
            if not self._answered(n):
                return "open", f"record {n} is not answered yet"
            why = self._refusal(n, seat)
            if why is None:
                self.state[seat] = "ready"
                return "ready", ""
            del self.state[seat], self.of[seat]
            return "refused", why
        if st is not None:
            return "refused", f"seat {seat} is {st}"
        if not 0 <= seat < len(self._peers()):
            return "refused", f"there is no seat {seat}"
        if self.gone is None:
            return "refused", "this server's round kernels know no missing seat"
        if len(self.control.here()) - sum(s in ("asked", "ready") for s in self.state.values()) <= 1:
            return "refused", "it is the last partner card: one at the least stays"
        why = self._why_not_now()
        if why:
            return "open", why
        self._open().reason(seat, "")
        from flliper.srt import formhp_round_tally as RT

        RT.look_at_all(max(0, self.control._round_from()), 32)
        n, why = self._send(seat, READY)
        if n is None:
            return "open", why
        self.of[seat] = {"record": n}
        self.state[seat] = "asked"
        return "open", "asked"

    def stay(self, seat: int) -> bool:
        """The host has changed its mind before :meth:`leave_now`: the card launches ahead again. False = ask again at the next boundary."""
        seat = int(seat)
        if self.state.get(seat) not in ("asked", "ready"):
            return True
        if not self._answered(self.of[seat]["record"]) or self._why_not_now():
            return False
        self._refusal(self.of[seat]["record"], seat)
        if self._send(seat, STAY)[0] is None:
            return False
        del self.state[seat], self.of[seat]
        return True

    def leave_now(self, seat: int) -> Tuple[bool, str]:
        """The next round is the first one without this card. (False, why) = nothing has changed."""
        seat = int(seat)
        if self.state.get(seat) != "ready":
            return False, f"seat {seat} has not said that it is ready"
        why = self._why_not_now()
        if why:
            return False, why
        left = int((self.map.host_tables()[0] == int(self.tier_of_seat(seat))).sum())
        why = f"{left} experts still belong to it" if left else self.busy(seat)
        if why:
            return False, f"seat {seat} is not empty: {why}"
        round_no = self.control._round_from()
        if round_no <= 0:
            return False, "nobody can say which round comes next"
        if round_no < int(self._open().words[seat][C_ROUND]):
            return False, f"round {round_no} comes next, and the card was in front of {int(self.board.words[seat][C_ROUND])} already"
        was, t0 = self.control.away, time.perf_counter()
        why = self._tell(was | {seat})
        if why:
            return False, why
        n, why = self._send(seat, GONE, round_no)            # (behind the 5090's word, on the same stream: both hold from this round on)
        ms = 1e3 * (time.perf_counter() - t0)                # (a round's time and not one or two: the driver has made this thread wait for the rounds that are out)
        if n is None and not self._tell(was):                # (nothing went out, and the 5090 has the seat back)
            return False, why
        if why:                                              # (the card may have the record and leave a round that waits for it: so the rounds go on without it, as the 5090 has been told. Whether it has parked it says itself, or never)
            logger.error("%s seat %d: the rounds go on without the card (%s), its memory stays its own until it says that it is parked", MARK, seat, why)
        self._without(was | {seat}, round_no)
        self.state[seat] = "leaving"
        self.of[seat] = {"record": n, "round": round_no, "since": self.clock()}
        logger.info("%s seat %d (rank %d) computes no round from %d on (word and record given in %.1f ms); its memory is its own until it says that it is parked", MARK, seat, self._peers()[seat], round_no, ms)
        return True, ""

    def parked(self, seat: int) -> Tuple[bool, str]:
        """Has the card let everything run out? From True on, and no sooner, its memory may go. There is no time after which it may go all the same."""
        seat, st = int(seat), self.state.get(int(seat))
        if st in ("reading", "read") and self.of[seat]["left"]:
            return False, "it is on its way back"
        if st in ("out", "reading", "read"):
            return True, ""
        if st != "leaving":
            return False, f"seat {seat} is {st or 'in the group'}"
        o, w = self.of[seat], self._open().words[seat]
        if int(w[C_STATE]) == PARKED and int(w[C_ROUND]) == int(o["round"]):
            self.state[seat] = "out"
            logger.info("%s seat %d is parked in front of round %d, %.0f ms after it was told", MARK, seat, o["round"], 1e3 * (self.clock() - o["since"]))
            return True, ""
        said = self._open().reason(seat) if int(w[C_STATE]) == REFUSED else ""
        return False, said or f"seat {seat} has not parked {self.clock() - o['since']:.1f} s after it was told"

    def stands(self, seat: int) -> bool:
        """Has the card, which has no part in the rounds, come out of its last one? Then it can compute again (:meth:`ask_to_join`), also while something still runs on it that keeps it from parking."""
        seat, st = int(seat), self.state.get(int(seat))
        w = self.board.words[seat] if self.board is not None else None
        return st in ("out", "reading", "read") or st == "leaving" and int(w[C_STATE]) in (PARKED, REFUSED) and int(w[C_ROUND]) == int(self.of[seat]["round"])

    # -- in
    def ask_to_join(self, seat: int) -> Tuple[str, str]:
        """("ready" | "refused" | "open", why): the card takes the whole table over. No other record begins meanwhile; from "ready" on :meth:`join_now` is owed at once, or :meth:`leave_it`."""
        seat, st, c = int(seat), self.state.get(int(seat)), self.control
        if st == "read":
            return "ready", ""
        if st == "reading":
            o, w = self.of[seat], self.board.words[seat]
            if o["broken"]:
                return self._not_this_time(seat, o["broken"])
            if int(w[C_ASK]) == o["ask"] and int(w[C_STATE]) in (LOADED, REFUSED):
                if int(w[C_STATE]) == REFUSED:
                    return self._not_this_time(seat, self.board.reason(seat) or "the card refused")
                if FC.seq_not_older(c.ex._read_u32(c.layout.ack_flag(seat)), c.want):
                    self.state[seat] = "read"
                    logger.info("%s seat %d holds the table as of record %d (%.1f ms by the card, %.1f by the host)", MARK, seat, o["record"], int(w[C_US]) / 1e3, 1e3 * (self.clock() - o["since"]))
                    return "ready", ""
            if self.clock() - o["since"] > TABLE_S:
                return self._not_this_time(seat, f"the card has not taken the table over in {TABLE_S:.0f} s")
            return "open", "the card reads the table"
        if st != "out" and not self.stands(seat):
            return "refused", f"seat {seat} is {st or 'in the group'}"
        if c.held:
            return "open", c.held
        why = self._why_not_now()
        if why:
            return "open", why
        round_no = c._round_from()
        if round_no <= 0:
            return "refused", "nobody can say which round comes next"
        cells, b = whole_table(self.map), self.board
        self.asks += 1
        left = self.of[seat] if st == "leaving" else None    # (it has never parked: that is what it goes back to, and its memory stays, if nothing comes of this)
        self.of[seat] = {"record": int(c.n_sent), "round": round_no, "since": self.clock(), "ask": self.asks, "broken": "", "left": left}
        for ex in self.exchanges:                            # (nobody writes or reads these while the card is away)
            _set_words(ex, [ex.geometry.host_part_arrive_flag(seat, k) for k in range(int(ex.geometry.buffer_depth))], _last_use(ex, round_no))
        b.table[: len(cells)] = cells
        w = b.words[seat]
        w[H_REC], w[H_ROUND], w[H_CELLS] = int(c.n_sent), round_no, len(cells)
        w[H_MAP] = int.from_bytes(FC.tier_map_digest(self.map, prefer_host=True), "little")
        w[H_WHAT] = LOAD
        w[H_ASK] = self.asks                                 # (last: with it the question stands)
        c.held, c.sent_through = f"seat {seat} reads the whole table on its way back", self._broken
        self.state[seat] = "reading"
        return "open", "asked"

    def _broken(self, n: int) -> None:
        for seat, st in self.state.items():
            if st in ("reading", "read"):
                self.of[seat]["broken"] = f"table record {n} went out while the card was on its way back"

    def _not_this_time(self, seat: int, why: str) -> Tuple[str, str]:
        w = self.board.words[seat]
        w[H_WHAT] = ABORT
        self.control.held, self.control.sent_through = "", None
        left = self.of[seat]["left"]
        self.state[seat] = "leaving" if left else "out"
        self.of[seat] = left or self.of[seat]
        logger.warning("%s seat %d stays out this time: %s", MARK, seat, why)
        return "refused", why

    def leave_it(self, seat: int) -> None:
        """Not after all: a card that has taken the table over stays parked."""
        if self.state.get(int(seat)) in ("reading", "read"):
            self._not_this_time(int(seat), "the caller has changed its mind")

    def join_now(self, seat: int) -> Tuple[bool, str]:
        """The next round is the first one with this card again; it has no expert yet. (False, why): it stays parked."""
        seat = int(seat)
        if self.state.get(seat) != "read":
            return False, f"seat {seat} has not taken the table over"
        o, w = self.of[seat], self.board.words[seat]
        round_no = self.control._round_from()
        if o["broken"] or round_no <= 0:
            return False, self._not_this_time(seat, o["broken"] or "nobody can say which round comes next")[1]
        away = self.control.away - {seat}
        why = self._tell(away)
        if why:
            return False, self._not_this_time(seat, why)[1]
        self._without(away, round_no)
        w[H_ROUND] = round_no
        w[H_WHAT] = SERVE                                    # (last: with it the card goes on)
        self.control.held, self.control.sent_through = "", None
        del self.state[seat], self.of[seat]
        logger.info("%s seat %d (rank %d) computes again from round %d on, without an expert so far", MARK, seat, self._peers()[seat], round_no)
        return True, ""


class PeerSeat:
    """The card's side: ``rt`` = its round loop (formhp_worker_forward.FormhpPeerRuntime), which asks :attr:`leaving` before it launches ahead, and :meth:`due` at every boundary."""

    def __init__(self, rt: Any, *, control: Any = None, path: Optional[str] = None, settle: Optional[Callable[[], None]] = None):
        self.rt, self.path, self.settle, self.board = rt, path, settle, None
        self.control = rt.control if control is None else control                             # (the PeerControl of the card's round loop)
        self.leaving, self.gone_at, self.rests = False, None, False                            # type: bool, Optional[int], bool
        #: how many times it could not rest, since it is to
        self.tried = 0
        #: why this card computes no round any more until the next start (:meth:`given_up`)
        self.broke = ""
        self.control.seat_record = self.record

    @property
    def seat(self) -> int:
        return int(self.control.seat)

    def _open(self) -> Board:
        if self.board is None:
            t = self.rt.tier_map.tier_of
            self.board = Board(self.path or board_path(), len(self.rt.exchange.geometry.peers), int(t.numel()))
        return self.board

    def _why_not(self) -> str:
        if getattr(self.rt, "lanes", None) is not None:
            return "this server computes prompts and answers in two lanes"
        return ""

    def record(self, cells: np.ndarray) -> Optional[str]:
        """What a SEATS record asks of this card; why not = it is refused, and nothing has changed here."""
        op = int(cells[0, 1])
        if op == READY:
            why = self._why_not()
            self._open()                                     # (a card that cannot read the board could not come back)
            if why:
                return self.board.reason(self.seat, why)
            self.leaving = True
            self.board.words[self.seat][C_ROUND] = int(self.rt._cursor.round)                  # (nothing of this round or a later one has begun here: a boundary)
            return None
        if op == STAY:
            self.leaving = False
            return None
        if op == GONE:
            round_no, here = int(cells[0, 2]) | (int(cells[0, 3]) << 31), int(self.rt._cursor.round)
            if not self.leaving or here != round_no:
                return self._open().reason(self.seat, f"it is told that it is missing since round {round_no}, and stands in front of {here}" + ("" if self.leaving else ", without having said that it is ready"))
            self.gone_at = round_no
            return None
        return self._open().reason(self.seat, f"a SEATS record with the unknown word {op}")

    def due(self) -> bool:
        return self.gone_at is not None

    def _told_off(self) -> Optional[int]:
        """The round from which on the host goes on without this card, where that stands in the control inbox and has not been read: the card has not come to the boundary at which it would."""
        c, now = self.control, int(self.rt._cursor.round)
        if not FC.seq_not_older(c.ex._read_u32(c.layout.inbox_flag), c.next_want):
            return None
        words = FC.hdr_words(c.ex, c.layout.inbox_header)
        if int(words[2]) & FC.KIND_MASK != FC.KIND_SEATS:
            return None
        n = int(words[1])
        cells = FC._host_np(c.ex.window[c.layout.inbox_cells: c.layout.inbox_cells + 4 * n * FC.CELL_WORDS], np.int32).reshape(n, FC.CELL_WORDS)
        rounds = [lo | hi << 31 for seat, op, lo, hi, _x in cells.tolist() if seat == self.seat and op == GONE]
        return rounds[0] if rounds and rounds[0] > now else None

    def given_up(self, exc: BaseException) -> bool:
        """A round of this card has broken off, for want of a request (``exc``). -> is it one the server does without it? If the host has told it off meanwhile, nobody waits for it, and nothing is lost but the card: it parks, its
        memory can be had, and the process goes on doing what the others need of it. It computes again after the next start: what a round that broke off leaves on the card is nobody's to say. False: the error is the server's."""
        try:
            round_no = self._told_off()
        except Exception as more:  # noqa: BLE001 -- then nobody knows, and the error stands
            logger.warning("%s rank %s: whether it is still wanted cannot be read: %s: %s", MARK, self.rt.exchange.rank, type(more).__name__, more)
            return False
        if round_no is None:
            return False
        cur = self.rt._cursor
        self.broke = f"its round {cur.round} broke off, {type(exc).__name__}: {str(exc)[:200]}"
        logger.error("%s rank %s: %s. The rounds go on without it since %d; it computes again after the next start", MARK, self.rt.exchange.rank, self.broke, round_no)
        self.control.n_applied += 1                          # (the record has been read here)
        cur.broken, cur.next_layer, cur._pos, cur.round = None, 0 if cur._range is None else cur._range[0], 0, round_no
        self.leaving, self.gone_at = True, round_no
        return True

    # -- parked
    def park(self, stop: Optional[Callable[[], bool]] = None) -> bool:
        """At a boundary, on the round loop's thread. -> True: the card computes again, from the round its cursor names; False: ``stop()``."""
        b = self._open()
        w = b.words[self.seat]
        b.reason(self.seat, "")
        self.tried = 0
        _PARKED.set()                                        # (every thread that asks rests from here on; what they have begun ends in _rest)
        self._rest(w)
        seen, again = int(w[H_ASK]), time.monotonic() + AGAIN_S
        while not (stop is not None and stop()):
            if int(w[H_ASK]) != seen:
                seen = int(w[H_ASK])
                back = self._come_back(w, seen, stop)
                if back:
                    return True
            if self.rests and int(w[C_STATE]) == REFUSED and int(w[H_WHAT]) == ABORT:
                w[C_STATE] = PARKED                          # (it could not come back, and the host has read why: it rests as before, and a host that has not heard that yet waits for it)
            if not self.rests and time.monotonic() > again:
                self._rest(w)
                again = time.monotonic() + AGAIN_S
            if not errand():                                 # (its memory goes and comes back here, and it lets go of other cards' rows as they do of its own)
                time.sleep(LOOK_S)
        return False

    def _rest(self, w: np.ndarray) -> None:
        """Everything on the card ends, and the host hears that it is parked; or why it is not: the server goes on without the card all the same, and nobody touches its memory."""
        b, rank, round_no = self.board, self.rt.exchange.rank, int(self.gone_at)
        try:
            self._books()
            for fn in list(ON_PARK):
                fn()
            self._settled()
        except Exception as exc:  # noqa: BLE001 -- said, and tried again
            was, why = b.reason(self.seat), f"something still runs on the card: {type(exc).__name__}: {exc}"[: WHY - 1]
            self.tried += 1
            if why != was or self.tried == 2:                  # (a moment's wait is no error; one that is not over behind AGAIN_S is)
                logger.log(logging.WARNING if self.tried == 1 else logging.ERROR, "%s rank %s: %s", MARK, rank, b.reason(self.seat, why))
            w[C_ROUND], w[C_STATE] = round_no, REFUSED
            return
        self.rests = True
        b.reason(self.seat, "")
        w[C_ROUND], w[C_STATE] = round_no, PARKED
        logger.info("%s rank %s is parked in front of round %d", MARK, rank, round_no)

    def _books(self) -> None:
        """The lane by which experts are loaded into this card, and its book of copies that are no homes; and whoever has a thread of his own there. (A round that broke off leaves copies with the engine's thread, a piece of a
        prompt the host has given up may still be computed here: both would come late, into memory that is not there or somebody else's.)"""
        data = getattr(self.control, "data", None)
        if data is not None:
            from flliper.srt.layers.moe.formhp_bufswap_peer import card_paths, lay_down
            from flliper.srt.layers.moe.formhp_card_leave import still_used

            n = lay_down(data)
            if n:
                logger.info("%s rank %s: %d copies of experts who live elsewhere are given up with its memory", MARK, self.rt.exchange.rank, n)
            busy = still_used(card_paths(data))
            if busy:
                raise RuntimeError("; ".join(busy))

    def _settled(self) -> None:
        if self.settle is not None:
            self.settle()
            return
        dev = getattr(self.rt, "device", None)
        if getattr(dev, "type", "cpu") == "cuda":
            import torch

            torch.cuda.synchronize(dev)

    def _come_back(self, w: np.ndarray, ask: int, stop: Optional[Callable[[], bool]]) -> bool:
        t0 = time.perf_counter()
        try:
            if self.broke:
                raise RuntimeError(f"{self.broke}; it computes again after the next start")
            self._take_over(int(w[H_REC]), int(w[H_ROUND]), int(w[H_CELLS]), int(w[H_MAP]).to_bytes(8, "little"))
        except Exception as exc:  # noqa: BLE001 -- it stays parked, the host hears why
            self.board.reason(self.seat, f"{type(exc).__name__}: {exc}")
            logger.exception("%s rank %s cannot come back", MARK, self.rt.exchange.rank)
            w[C_STATE] = REFUSED
            w[C_ASK] = ask
            return False
        w[C_REC], w[C_US] = w[H_REC], int(1e6 * (time.perf_counter() - t0))
        w[C_STATE] = LOADED
        w[C_ASK] = ask
        while not (stop is not None and stop()):
            what = int(w[H_WHAT])
            if int(w[H_ASK]) != ask or what == ABORT:
                w[C_STATE] = PARKED if self.rests else REFUSED
                return False
            if what == SERVE:
                self.rt._cursor.round = int(w[H_ROUND])
                self.leaving, self.gone_at, self.rests = False, None, False
                _PARKED.clear()
                w[C_STATE] = IN
                for fn in list(ON_RETURN):
                    try:
                        fn()
                    except Exception:  # noqa: BLE001 -- an aid of its own, the rounds do not wait for it
                        logger.exception("%s rank %s: something that rested beside the card does not go on", MARK, self.rt.exchange.rank)
                logger.info("%s rank %s computes again from round %d on", MARK, self.rt.exchange.rank, self.rt._cursor.round)
                return True
            time.sleep(0)
        return False

    def _take_over(self, record: int, round_no: int, n: int, digest: bytes) -> None:
        """The table as of ``record``; every word of this card's window that counts with the rounds as the round in front of ``round_no`` leaves it; the answer to that record at the host."""
        rt, c = self.rt, self.control
        FC.apply_cells(rt.tier_map, np.array(self.board.table[:n]))
        mine = FC.tier_map_digest(rt.tier_map)
        if mine != digest:
            raise RuntimeError(f"its table is {mine.hex()} behind record {record}, the host's {digest.hex()}")
        ex = rt.exchange
        g = ex.geometry
        words = [f(k) for k in range(int(g.buffer_depth)) for f in (g.peer_req_arrive_flag, g.peer_part_consumed_flag)]
        if getattr(ex, "pull", False):                       # (the host fetches this card's answers to a prompt itself: its word that a place has been read)
            words += [g.peer_out_consumed_flag(k) for k in range(int(g.pull_depth))]
        _set_words(ex, words, _last_use(ex, round_no))
        self._settled()                                      # (before the host may write a request there)
        c.n_applied, c._inflight = record, None
        c._fp_cache = None
        c._ack((c.counter_base + record) % FC.SEQ_MODULUS, digest, digest=mine, kind="SEATS")
