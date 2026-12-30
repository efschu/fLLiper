# SPDX-License-Identifier: Apache-2.0
"""FORMHP-ROUND-TALLY: a recorded round checks itself -- every expert a row asked for has to be computed once, by one card or the processor. The counterpart of FORMHP-PASS-TALLY for rounds without Python.

WHY. Decode rounds, and the pieces of a prompt no longer than one, run from recordings on every card. Each card looks up by itself which experts of a row are its own: in the tier table, which a switch of two
experts rewrites between rounds, and in the table of the rows in host RAM that a card reads itself. When a card's round began with an older table than the others', an expert is missing in the sum or is in it
twice, and nothing shows it but the answer.

WHAT. Behind the calls it stands for, a small kernel of the recording (formhp_csrc/formhp_round_tally.cuh) counts the tables those calls were handed: digit j, base 4, of a row's number = how often the row's
j-th expert is computed, the router's weight of it beside. The 5090 counts once a round, for all layers, before it waits for the last layer's answers: what the router asked for, its own experts, the rows
in host RAM it reads itself, the ones handed to the processor. A partner counts behind each layer's answer: its own experts and the rows it reads itself. Each writes into its own part of the shared folder
(``formhp-round-tally-r<rank>.ring``); a thread of the host adds up (in C, without Python's lock). Every digit has to be 1, the weights' sum the router's.

NOT COUNTED. What the processor makes of what it was handed. A round that a partner did not serve from its recording has no counts of that card and is left out (the line says how many).

``FLLIPER_FORMHP_ROUND_TALLY=n`` (also in the switch file, read by the host's thread): every n-th round (default 1; 0 = none) and, unless n is 0, every short piece of a prompt and the round a change of the
tier table becomes due at (:func:`look_at`). A wrong sum is an ERROR with the round, the layer, the row, the lookup and what each card counted, and ends the answers of its rows (formhp_wrong_sum).
``FLLIPER_FORMHP_ROUND_TALLY_NODES=0`` (start): the recordings hold no counting kernel.

COST. In a round that is not looked at a launch reads a few words and ends: one of them a round on the 5090, under the last layer's wait; on a partner one a layer, behind its answer."""
from __future__ import annotations

import ctypes
import logging
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

MARK, ENV, NODES_ENV = "FORMHP-ROUND-TALLY", "FLLIPER_FORMHP_ROUND_TALLY", "FLLIPER_FORMHP_ROUND_TALLY_NODES"
#: every round. In ten starts of DeepSeek-V4.1 with every 17th, 676 of the 5 769 lines of the graph clock had a counted round in them: the end of a round, where the counting is, was as long in both to 0.01 ms, and the partners'
#: answers, over the round, to 0.1. The host's thread takes half a millisecond of a second either way
EVERY = 1
#: formhp_round_tally.cuh (:func:`bind` holds the library against them): tables a layer, layers a launch, records kept, u32 in front of a record's entries, u32 the host writes
PARTS, LAYERS, RECENT, HEAD, ASK = 4, 60, 32, 128, 65
#: the file: a page of words (:data:`ASK` of them the host's, behind them the records' form), then the records
PAGE, MAGIC, META = 4096, 0x54414C59, 100
OF_HOST, OF_PARTNER = ("want", "own", "door", "zc"), ("own", "zc")
#: the host's thread looks this often: before a round of 10 ms sixteen later writes over a record; waits this long for a partner's counts of a round; names wrong rounds at most this often; says so often what it has
#: looked at, while there is something new to say
LOOK_S, WAIT_S, WRONG_S, SAY_S = 0.1, 2.0, 10.0, 20.0
#: a round asked for by its number that nobody has judged so long behind it was not looked at
ASKED_S = 10.0
#: so many rounds without a single one that could be judged: said once
MUTE = 64
#: the rhythm has been due so many times since a round was judged last: said, and again when it has been due twice as many times
BLIND = 20
#: where every round is looked at: of so many it is reckoned how many were not (written over before anybody looked, or a card had no counts of them), and said where it is more than one in twenty
SHARE = 2000
WEIGHT_TOL = 1e-3

_vp, _i32, _u32, _u64 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint64


class RowC(ctypes.Structure):  # FormhpRoundTallyRow
    _fields_ = [("slots", _vp * PARTS), ("w", _vp * PARTS)]


class TallyC(ctypes.Structure):  # FormhpRoundTally
    _fields_ = [("round", _vp), ("abort", _vp), ("ask", _vp), ("ring", _vp), ("memo", _vp), ("lut", _vp), ("n_lut", _u32), ("lut_part", _u32), ("rec_words", _u32), ("max_rows", _u32),
                ("first", _u32), ("rows", _u32), ("topk", _u32), ("parts", _u32), ("ids_at", _u32), ("pad", _u32)]


class PassCallC(ctypes.Structure):  # FormhpPassTallyCall (FORMHP-PASS-TALLY, whose windows are counted by this library, too)
    _fields_ = [("slots", _vp), ("w", _vp), ("part", _u32), ("first", _u32), ("rows", _u32), ("topk", _u32)]


class PassC(ctypes.Structure):  # FormhpPassTally
    _fields_ = [("out", _vp), ("ids", _vp), ("want", _vp), ("n_calls", _u32), ("parts", _u32), ("rows", _u32), ("ids_topk", _u32)]


#: the calls one launch counts (formhp_round_tally.cuh FORMHP_PT_CALLS)
PASS_CALLS = 64
#: this process's exchange library, once somebody here had it in hands (:func:`remember`)
_LIB: Any = None


def remember(lib: Any) -> None:
    """This card's exchange library, if it can count a window of a wide pass (:func:`pass_kernel`)."""
    global _LIB
    if lib is None or not hasattr(lib, "formhp_pass_tally_launch"):
        return
    out = (_u64 * 3)()
    lib.formhp_pass_tally_abi.argtypes, lib.formhp_pass_tally_abi.restype = [_vp, ctypes.c_int], ctypes.c_int
    if lib.formhp_pass_tally_abi(ctypes.addressof(out), 3) != 3 or list(out) != [ctypes.sizeof(PassC), ctypes.sizeof(PassCallC), PASS_CALLS]:
        return
    lib.formhp_pass_tally_launch.argtypes, lib.formhp_pass_tally_launch.restype = [_vp, _vp, _i32, _vp], ctypes.c_int
    _LIB = lib


def pass_kernel() -> Any:
    return _LIB


class CardC(ctypes.Structure):  # FormhpRoundTallyCard
    _fields_ = [("ring", _vp), ("rec_words", _u32), ("max_rows", _u32), ("parts", _u32), ("own", _u32)]


def every(env: Optional[Dict[str, str]] = None) -> int:
    text = str((os.environ if env is None else env).get(ENV, "") or EVERY).strip().lower()
    if text in ("off", "no", "false"):
        return 0
    try:
        return max(0, int(text))
    except ValueError:
        return EVERY


def nodes_on(env: Optional[Dict[str, str]] = None) -> bool:
    return str((os.environ if env is None else env).get(NODES_ENV, "1") or "1").strip().lower() not in ("0", "off", "no", "false")


def _folder() -> str:
    return str(os.environ.get("FLLIPER_FORMHP_SHM_DIR", "") or "").strip()


def _path(rank: int) -> str:
    return os.path.join(_folder(), f"formhp-round-tally-r{int(rank)}.ring")


def bind(lib: Any) -> Optional[str]:
    """Declares the library's functions; the reason why it cannot serve, or None."""
    if not hasattr(lib, "formhp_round_tally_launch"):
        return "a library from before it"
    out = (_u64 * 8)()
    lib.formhp_round_tally_abi.argtypes, lib.formhp_round_tally_abi.restype = [_vp, ctypes.c_int], ctypes.c_int
    n = lib.formhp_round_tally_abi(ctypes.addressof(out), 8)
    want = [ctypes.sizeof(TallyC), TallyC.n_lut.offset, ctypes.sizeof(RowC), PARTS, LAYERS, RECENT, HEAD, ASK]
    if n != 8 or list(out) != want:
        return f"the library's layout {list(out)} is not this module's {want}"
    lib.formhp_round_tally_launch.argtypes, lib.formhp_round_tally_launch.restype = [_vp, _vp, _i32, _i32, _vp], ctypes.c_int
    lib.formhp_round_tally_rounds.argtypes, lib.formhp_round_tally_rounds.restype = [_vp, _i32, _vp], ctypes.c_int
    lib.formhp_round_tally_judge.argtypes, lib.formhp_round_tally_judge.restype = [_vp, _i32, _i32, _u32, _u32, ctypes.c_float, _vp, _i32, _vp], ctypes.c_int
    return None


class Ring:
    """One card's file: the words the host writes, and the records."""

    def __init__(self, words: Any, key: Any = None):
        self.u, self.key = np.asarray(words), key
        self.ask = self.u[:ASK]
        self.layers, self.parts, self.max_rows, self.topk, self.rec_words, self.ids_at = (int(v) for v in self.u[META + 1:META + 7])
        self.records = self.u[PAGE // 4:PAGE // 4 + RECENT * self.rec_words].reshape(RECENT, self.rec_words)

    @staticmethod
    def size(layers: int, parts: int, max_rows: int, topk: int, ids: bool) -> Tuple[int, int, int]:
        """(u32 a record, where its experts begin or 0, bytes of the file)."""
        at = HEAD + 2 * layers * parts * max_rows
        words = at + (layers * max_rows * ((topk + 1) // 2) if ids else 0)
        words = -(-words // 16) * 16
        return words, (at if ids else 0), PAGE + 4 * RECENT * words

    @staticmethod
    def sign(words: Any, layers: int, parts: int, max_rows: int, topk: int, ids: bool) -> None:
        rec, at, _n = Ring.size(layers, parts, max_rows, topk, ids)
        words[META + 1:META + 7] = (layers, parts, max_rows, topk, rec, at)
        words[META] = MAGIC

    @staticmethod
    def key_of(rank: int) -> Any:
        try:
            st = os.stat(_path(rank))
        except OSError:
            return None
        return st.st_dev, st.st_ino

    @classmethod
    def open(cls, rank: int) -> Optional["Ring"]:
        """A partner's file, None while there is none. What was in it before is forgotten: it may be an earlier start's."""
        try:
            with open(_path(rank), "r+b") as f:
                st = os.fstat(f.fileno())
                words = np.memmap(f, dtype=np.uint32, mode="r+")
        except (OSError, ValueError):
            return None
        if words.size <= META + 7 or int(words[META]) != MAGIC:
            return None
        ring = cls(words, (st.st_dev, st.st_ino))
        ring.records[:, :64] = 0
        return ring

    def card(self, own: int) -> CardC:
        return CardC(ring=self.records.ctypes.data, rec_words=self.rec_words, max_rows=self.max_rows, parts=self.parts, own=own)

    def record(self, index: int, round_no: int) -> Optional[Dict[str, Any]]:
        """The entries of ``round_no``, copied; None = not (or no longer) whole."""
        rec, stamp = np.array(self.records[int(index)]), (int(round_no) + 1) & 0xFFFFFFFF
        if not bool((rec[:self.layers] == stamp).all()) or not bool((self.records[int(index), :self.layers] == stamp).all()):
            return None
        rows, topk = int(rec[64]), int(rec[66])
        e = rec[HEAD:HEAD + 2 * self.layers * self.parts * self.max_rows].reshape(self.layers, self.parts, self.max_rows, 2)[:, :, :rows]
        out = dict(rows=rows, topk=topk, digits=e[..., 0], w=np.ascontiguousarray(e[..., 1]).view(np.float32))
        if self.ids_at:
            half = (topk + 1) // 2
            x = rec[self.ids_at:self.ids_at + self.layers * self.max_rows * half].reshape(self.layers, self.max_rows, half)[:, :rows]
            out["ids"] = np.stack([x & 0xFFFF, x >> 16], -1).reshape(self.layers, rows, 2 * half)[..., :topk].astype(np.uint16).view(np.int16)
        return out


class Counter:
    """One card's side: its file, registered with the card, and the kernel's launch."""

    #: the simulation's threads (tests); 0 = as on the card
    threads = 0

    def __init__(self, lib: Any, rank: int, *, layers: int, parts: int, max_rows: int, topk: int, ids: bool, round_ptr: int, abort_ptr: int, stream_fn: Callable[[], int], device: Any = None):
        from flliper.srt.formhp_pdv100_kvshm import Region

        why = bind(lib)
        if why is not None:
            raise RuntimeError(why)
        if not 1 <= layers <= 64 or not 1 <= topk <= 16:
            raise RuntimeError(f"{layers} layers of {topk} experts a row do not fit the records")
        self.lib, self.rank, self.layers, self.parts, self.max_rows, self.topk = lib, int(rank), int(layers), int(parts), int(max_rows), int(topk)
        rec, at, size = Ring.size(self.layers, self.parts, self.max_rows, self.topk, ids)
        path = _path(rank)
        if os.path.exists(path):
            os.unlink(path)
        self.region = Region(path, size, create=True)
        dev = self.region.register() or self.region.ptr
        words = self.region.t.numpy().view(np.uint32)
        words[0] = every()
        Ring.sign(words, self.layers, self.parts, self.max_rows, self.topk, ids)
        self.ring = Ring(words)
        self.memo = None
        if device is not None:               # a launch a layer: only the first reads the host's words
            import torch

            self.memo = torch.zeros(1, dtype=torch.int32, device=device)
        self.c = TallyC(round=round_ptr, abort=abort_ptr, ask=dev, ring=dev + PAGE, memo=None if self.memo is None else self.memo.data_ptr(), lut=None, n_lut=0, lut_part=0, rec_words=rec,
                        max_rows=self.max_rows, first=0, rows=0, topk=self.topk, parts=self.parts, ids_at=at)
        self.stream_fn = stream_fn

    def launch(self, first: int, tables: Sequence[Sequence[Tuple[Any, ...]]]) -> None:
        """One kernel behind the calls it stands for: per layer from ``first`` on, per part (places ``[rows, k]`` int32 or None, weights fp32 alike), all contiguous. A part of a launch of one layer may
        name a third table: then its entries are no places, that table has the places of them (experts -> places on the card)."""
        rows = (RowC * len(tables))()
        c = TallyC.from_buffer_copy(self.c)
        shape = None
        for row, parts in zip(rows, tables):
            for p, (slots, w, *lut) in enumerate(parts):
                if slots is None:
                    continue
                if lut:
                    if c.lut or str(lut[0].dtype) != "torch.int32" or not lut[0].is_contiguous():
                        raise RuntimeError(f"part {p}: the table of its places does not fit ({lut[0].dtype})")
                    c.lut, c.n_lut, c.lut_part = lut[0].data_ptr(), int(lut[0].numel()), p
                now = tuple(slots.shape)
                if shape not in (None, now) or str(slots.dtype) != "torch.int32" or str(w.dtype) != "torch.float32" or tuple(w.shape) != now or not (slots.is_contiguous() and w.is_contiguous()):
                    raise RuntimeError(f"part {p}: places {slots.dtype} {now}, weights {w.dtype} {tuple(w.shape)}, the parts before {shape}")
                shape = now
                row.slots[p], row.w[p] = slots.data_ptr(), w.data_ptr()
        if shape is None or shape[0] > self.max_rows or shape[1] != self.topk:
            raise RuntimeError(f"tables of {shape}, the records hold {self.max_rows} rows of {self.topk}")
        c.first, c.rows = int(first), shape[0]
        rc = self.lib.formhp_round_tally_launch(ctypes.addressof(c), ctypes.addressof(rows), len(tables), self.threads, ctypes.c_void_p(self.stream_fn()))
        if rc != 0:
            raise RuntimeError(f"the kernel was refused: {rc}")


class HostCounter:
    """The host's side of a round: the tables of its layers are kept and counted at the last one. (While a graph is recorded, memory that is held is not handed out again: they are what the calls read.)"""

    def __init__(self, counter: Counter, partners: Sequence[int]):
        self.counter, self.held = counter, []
        self.watch = Watch(counter.lib, counter.ring, partners)

    def layer(self, layer: int, tables: Sequence[Tuple[Any, Any]]) -> None:
        if layer == 0:
            self.held = []
        self.held.append(tables)
        if layer == self.counter.layers - 1:
            held, self.held = self.held, []
            if len(held) == self.counter.layers:
                for first in range(0, len(held), LAYERS):
                    self.counter.launch(first, held[first:first + LAYERS])

    def name(self, round_no: int) -> None:
        """This round, too, whatever its number: said to every card before its first request goes out."""
        if self.watch.n:
            self.watch.name(round_no)


class Watch:
    """The host's thread: adds up what the cards wrote."""

    def __init__(self, lib: Any, own: Ring, partners: Sequence[int]):
        self.lib, self.own, self.ranks = lib, own, tuple(int(r) for r in partners)
        self.rings: Dict[int, Ring] = {}
        self.n, self.last_every = every(), None
        self.seen = [0] * RECENT                                    # the stamp last taken from each record
        self.waiting: List[Tuple[float, int, int]] = []             # (since, index, stamp): a partner's counts are still to come
        self.good = self.wrong = self.alone = 0
        self.lacking: Dict[int, int] = {}                           # rank -> rounds left out because its counts did not come
        self.last_wrong, self.unsaid = 0.0, 0
        self.ran: Callable[[], int] = lambda: 0                     # the rounds that have run (:func:`for_host`), looked at or not
        self.last_good, self.said, self.said_at = (0, 0), (0, 0, 0), 0.0
        self.judged_at, self.blind = (0, 0), BLIND                  # (rounds judged, how many had run when the last of them was)
        self.share_at = (0, 0)                                      # (rounds judged, how many had run) when the share was reckoned last
        self.asked: Dict[int, float] = {}                           # the rounds asked for by their number, and since when: looked at, or not (it was no recorded round, or a card's counts did not come)
        self.at_change = self.not_at_change = 0
        self._stamps, self._bad, self._rows = (_u32 * RECENT)(), (_u32 * 4096)(), _u32()
        self._cards: Any = None
        #: cards that are out of the group (formhp_card_out): (from which round on, which ranks), the newest last; a round is judged by the cards that had a part in it
        self.gone: List[Tuple[int, frozenset]] = [(0, frozenset())]
        self.thread: Optional[threading.Thread] = None
        #: somebody waits for the next look; the looks begun, those ended, when the last of them began
        self.asks, self.begun, self.ended, self.at = threading.Event(), 0, 0, 0.0

    def up_to_here(self) -> Callable[[], bool]:
        """-> says whether every round the cards are through with by now has been judged, or will not be. One look comes at once; what a partner still owes then is waited for in the usual rhythm."""
        n, seen = self.begun, []

        def over() -> bool:
            if not seen and self.ended > n:                         # (a look that began behind the question has seen them all; for some a partner's counts may still be to come)
                seen.append(self.at)
            if not seen and self.begun == n:
                self.asks.set()
            return bool(seen) and not any(t <= seen[0] for t, _index, _stamp in self.waiting)

        return over

    def without(self, ranks: Sequence[int], round_no: int) -> None:
        """From this round on these cards count nothing, and all others do."""
        self.gone = [*[g for g in self.gone if g[0] < int(round_no)][-15:], (int(round_no), frozenset(int(r) for r in ranks))]

    def counted(self, round_no: int) -> Tuple[int, ...]:
        """The partner cards that had a part in this round."""
        gone = next((ranks for since, ranks in reversed(self.gone) if since <= int(round_no)), frozenset())
        return tuple(r for r in self.ranks if r not in gone) if gone else self.ranks

    def start(self) -> None:
        self.thread = threading.Thread(target=self._run, name="formhp-round-tally", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        said = False
        while True:
            self.asks.wait(LOOK_S)
            self.asks.clear()
            try:
                self.look()
            except Exception as exc:  # noqa: BLE001 -- an instrument
                if not said:
                    said = True
                    logger.warning("%s: a look failed (%s: %s), named once", MARK, type(exc).__name__, exc)

    def name(self, round_no: int) -> None:
        r = int(round_no)
        self.asked[r] = time.monotonic()
        for ring in (self.own, *self.rings.values()):
            ring.ask[1 + (r & 63)] = (r + 1) & 0xFFFFFFFF

    def _open(self) -> None:
        for rank in self.ranks:
            ring = self.rings.get(rank)
            if ring is None or ring.key != Ring.key_of(rank):
                new = Ring.open(rank)
                if new is not None:
                    self.rings[rank], self.last_every, self._cards = new, None, None

    def look(self) -> None:
        """One turn: what the cards wrote meanwhile, and what there is to say of it. A count that looks at nothing must not look like one that finds nothing."""
        self.begun, at = self.begun + 1, time.monotonic()
        self._take()
        self.at, self.ended = max(at, *(t for t, _index, _stamp in self.waiting)) if self.waiting else at, self.begun
        now, ran, n = time.monotonic(), int(self.ran()), self.good + self.wrong
        if n != self.judged_at[0] or not self.n:
            self.judged_at, self.blind = (n, ran), BLIND
        elif ran - self.judged_at[1] > self.blind * self.n:
            self.blind *= 2
            logger.warning("%s: nobody has checked a round for %d rounds, and every %d-th was to be looked at (rounds looked at: %s)", MARK, ran - self.judged_at[1], self.n, self._counts())
        # (A round without a recording is one of them: of a size nobody has recorded, or whose recording failed. It goes through the same window, whose kernel counts it all the same, and is asked for by its number, whatever the
        #  rhythm: formhp_graph_window._eager_window)
        of = ran - self.share_at[1]
        lacks = of - (n - self.share_at[0])
        if self.n != 1 or of >= SHARE:
            self.share_at = (n, ran)
            if self.n == 1 and lacks > of // 20:
                logger.warning("%s: %d of the last %d rounds were not judged, and every one was to be looked at: they come faster than this thread looks (every %.1f s, a card keeps 16), or a card had no counts of them (rounds "
                               "looked at: %s)", MARK, lacks, of, LOOK_S, self._counts())
        if self.good and self.said != (self.good, self.wrong, self.alone) and now - self.said_at >= SAY_S:
            self._say()

    def _take(self) -> None:
        """The switch, new files, new records, the ones a partner still owed."""
        self._open()
        self.n = every()
        if self.n != self.last_every:
            for ring in (self.own, *self.rings.values()):
                ring.ask[0] = self.n
            self.last_every = self.n
        if self._cards is None:
            self._cards = (CardC * (1 + len(self.ranks)))(self.own.card(1), *(self.rings[r].card(0) for r in self.ranks if r in self.rings))
        now = time.monotonic()
        for r, t in list(self.asked.items()):
            if now - t > ASKED_S and self.asked.pop(r, None) is not None:
                self.not_at_change += 1
        self.lib.formhp_round_tally_rounds(ctypes.addressof(self._cards), self.own.layers, ctypes.addressof(self._stamps))
        for index, stamp in enumerate(self._stamps):
            if stamp and stamp != self.seen[index]:
                self.seen[index] = stamp
                self.waiting.append((now, index, stamp))
        if not self.waiting:
            return
        left, cards_of = [], {}
        for t, index, stamp in self.waiting:
            ranks = self.counted(stamp - 1)
            if ranks not in cards_of:
                cards_of[ranks] = self._cards if ranks == self.ranks else (CardC * (1 + len(ranks)))(self.own.card(1), *(self.rings[r].card(0) for r in ranks if r in self.rings))
            all_there = all(r in self.rings for r in ranks)
            bad = self.lib.formhp_round_tally_judge(ctypes.addressof(cards_of[ranks]), 1 + len(ranks), self.own.layers, index, stamp, WEIGHT_TOL, ctypes.addressof(self._bad), len(self._bad),
                                                    ctypes.addressof(self._rows)) if all_there else -2
            if bad >= 0 or bad <= -1000:
                self.judged(index, stamp - 1, bad)
            elif bad != -1 and now - t < WAIT_S:
                left.append((t, index, stamp))
            else:
                self.alone += 1
                for rank in ([r for r in ranks if r not in self.rings] if not all_there else [ranks[-2 - bad]] if bad < -1 else ()):
                    self.lacking[rank] = self.lacking.get(rank, 0) + 1
                if self.alone == MUTE and not self.good + self.wrong:
                    logger.warning("%s: none of the first %d rounds could be judged%s", MARK, self.alone, self._lacking())
        self.waiting = left

    def _lacking(self) -> str:
        return " (" + ", ".join(f"rank {r}: {n} times no counts" for r, n in sorted(self.lacking.items())) + ")" if self.lacking else ""

    def _counts(self) -> str:
        return f"{self.good} good, {self.wrong} wrong, {self.alone} left out{self._lacking()}"

    def _say(self) -> None:
        self.said, self.said_at = (self.good, self.wrong, self.alone), time.monotonic()
        logger.info("%s round=%d rows=%d: every lookup computed once (rounds looked at: %s, of %d that have run; every %d-th round and those asked for by their number, the short pieces of a prompt and the first "
                    "round behind a change of the table: %d of these looked at, %d not -- a prompt's pass is FORMHP-PASS-TALLY's)", MARK, *self.last_good, self._counts(), int(self.ran()), self.n, self.at_change,
                    self.not_at_change)

    def judged(self, index: int, round_no: int, bad: int) -> None:
        rows = int(self._rows.value)
        self.at_change += self.asked.pop(round_no, None) is not None
        if bad == 0:
            self.good, self.last_good = self.good + 1, (round_no, rows)
            if self.good == 1:
                self._say()
            return
        self.wrong += 1
        now = time.monotonic()
        where = [(int(x) >> 16, int(x) & 0xFFFF) for x in self._bad[:max(0, min(bad, len(self._bad)))]]
        from flliper.srt import formhp_wrong_sum as _sums           # (the host's; the partners' processes never come here)

        _sums.found(MARK, round_no, rows, {row for _layer, row in where} if 0 < bad <= len(self._bad) else None)
        if self.wrong > 1 and now - self.last_wrong < WRONG_S:
            self.unsaid += 1
            return
        layers = sorted({layer for layer, _row in where})
        logger.error("%s WRONG SUM round=%d rows=%d: %s do not come out at one computation a lookup (rounds looked at: %d good, %d wrong, %d of them not named) | %s", MARK, round_no, rows,
                     "the cards' numbers of rows" if bad < 0 else f"{bad} rows in {len(layers)} of {self.own.layers} layers ({','.join(map(str, layers[:12]))}{',..' if len(layers) > 12 else ''})", self.good, self.wrong, self.unsaid,
                     self.told(index, round_no, where[:4]))
        self.last_wrong, self.unsaid = now, 0

    def told(self, index: int, round_no: int, where: Sequence[Tuple[int, int]]) -> str:
        """What each card counted for these rows, in words."""
        there = self.counted(round_no)
        own, theirs = self.own.record(index, round_no), {rank: ring.record(index, round_no) for rank, ring in self.rings.items() if rank in there}
        if own is None or any(x is None for x in theirs.values()):
            return "overwritten before it could be read"
        if not where:
            return "rows by card: r0=%d %s" % (own["rows"], " ".join(f"r{rank}={x['rows']}" for rank, x in theirs.items()))
        return " | ".join(told(own, theirs, layer, row) for layer, row in where)


def digit(n: int, j: int) -> int:
    return int(n) >> (2 * j) & 3


def told(own: Dict[str, Any], theirs: Dict[int, Dict[str, Any]], layer: int, row: int) -> str:
    counts = {name: (own, p) for p, name in enumerate(OF_HOST) if p and p < own["digits"].shape[1]}
    counts.update({f"r{rank}.{name}": (x, p) for rank, x in theirs.items() for p, name in enumerate(OF_PARTNER) if p < x["digits"].shape[1]})
    got = {name: int(x["digits"][layer, p, row]) for name, (x, p) in counts.items()}
    weight = sum(float(x["w"][layer, p, row]) for x, p in counts.values())
    k, want = own["topk"], int(own["digits"][layer, 0, row])
    each = [sum(digit(v, j) for v in got.values()) for j in range(k)]
    bad = [f"lookup {j}" + (f" (expert {int(own['ids'][layer, row, j])})" if "ids" in own else "") + f" {n} times (" + (",".join(name for name, v in got.items() if digit(v, j)) or "nobody") + ")"
           for j, n in enumerate(each) if n != digit(want, j)]
    return (f"layer={layer} row={row} counted={sum(each)} expected={sum(digit(want, j) for j in range(k))}: {', '.join(bad) or 'the weights'}; weights {weight:.5f} of "
            f"{float(own['w'][layer, 0, row]):.5f}; by card: " + " ".join(f"{name}={sum(digit(v, j) for j in range(k))}" for name, v in got.items()))


#: this process's host side (:func:`for_host`)
_HOST: Optional[HostCounter] = None


def look_at(round_no: Any) -> None:
    """The host, before that round's first request goes out: this one, too. (The round a change of the tier table becomes due at: if a card did not take it over in time, it is that one.)"""
    if _HOST is not None:
        try:
            _HOST.name(int(round_no() if callable(round_no) else round_no))
        except Exception:  # noqa: BLE001 -- an instrument
            pass


def up_to_here() -> Callable[[], bool]:
    """:meth:`Watch.up_to_here` of this process's; nobody counts rounds: there is nothing to wait for."""
    return _HOST.watch.up_to_here() if _HOST is not None else lambda: True


def without(ranks: Sequence[int], round_no: int, watch: int = 32) -> None:
    """The host, before round ``round_no`` goes out: from it on these cards are out of the group (() = all are in it). It and the ``watch`` rounds behind it are looked at, every one."""
    if _HOST is not None:
        _HOST.watch.without(ranks, round_no)
        look_at_all(round_no, watch)


def look_at_all(round_no: int, n: int) -> None:
    for r in range(int(round_no), int(round_no) + int(n)):
        look_at(r)


# -- the two sides, before their recordings are made ----------------------------------------------------------------------------------
def broke(rank: int, why: str) -> None:
    """A card's counter is gone though nobody switched it off, at the start or in a round. An ERROR: the round goes on without it, but no recorded round can be judged any more, and FORMHP-WRONG-SUM, which ends the answers
    of a wrong one, sees none."""
    logger.error("%s OFF rank=%d: %s -- nobody switched it off: no recorded round is judged from here on, and FORMHP-WRONG-SUM sees no wrong one", MARK, rank, why)


def _make(rank: int, what: str, fn: Callable[[], Any]) -> Any:
    if not nodes_on():
        logger.info("%s OFF rank=%d: %s=0", MARK, rank, NODES_ENV)
        return None
    if not _folder():
        return broke(rank, "no shared folder (FLLIPER_FORMHP_SHM_DIR)")
    try:
        got = fn()
    except Exception as exc:  # noqa: BLE001 -- an instrument: the rounds are recorded without it
        return broke(rank, f"{type(exc).__name__}: {str(exc)[:200]}")
    logger.info("%s ON rank=%d: %s", MARK, rank, what)
    return got


def for_host(graph: Any) -> Optional[HostCounter]:
    """The host's graph runtime (formhp_graph_window.FormhpGraphRuntime), before its first recording."""
    ex, be, st = graph.rt.exchange, graph.backend, graph.state
    lib = getattr(be, "lib", None)
    if lib is None:
        return None
    remember(lib)

    def make() -> HostCounter:
        g = ex.geometry
        h = HostCounter(Counter(lib, ex.rank, layers=g.layers_per_round, parts=len(OF_HOST), max_rows=graph.window.max_rows, topk=g.top_k, ids=True, round_ptr=st.ptr, abort_ptr=st.ptr + 8,
                                stream_fn=getattr(be, "stream_fn", None) or (lambda: 0)), g.peers)
        h.watch.ran = lambda: int(getattr(graph, "rounds_replayed", 0)) + int(getattr(graph, "rounds_eager", 0))
        h.watch.start()
        global _HOST
        _HOST = h
        return h

    return _make(ex.rank, "one counting kernel a round, all layers' tables at the last one", make)


def for_partner(rank: int, lib: Any, *, layers: int, max_rows: int, topk: int, parts: int, state: Any, stream_fn: Callable[[], int]) -> Optional[Counter]:
    """A partner's rounds, before they are recorded: ``state`` = its device words (the round, the abort word), ``parts`` = 1 (its own experts) or 2 (the rows in host RAM it reads itself, too)."""
    if lib is None:
        return None
    remember(lib)
    at = int(state.data_ptr())
    return _make(rank, "one counting kernel a layer, behind its answer", lambda: Counter(lib, rank, layers=layers, parts=parts, max_rows=max_rows, topk=topk, ids=False, round_ptr=at, abort_ptr=at + 8,
                                                                                         stream_fn=stream_fn, device=state.device))
