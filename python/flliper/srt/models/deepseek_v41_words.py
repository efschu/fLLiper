# SPDX-License-Identifier: Apache-2.0
"""DS41-WORDS-BEHIND: a round of DeepSeek-V4.1 is launched as soon as it is decided how many tokens it has, and its words and rows come behind the launch.

WHY. Between the drafter's word and the next round the card waits for this process: 240 us for the tokens, their mapped neighbours, the rows of the tables and the round's words, 120 for what the runtime does in front of a launch, and 155 more
until the first kernel runs behind the call (a trace of one conversation, 13 ms a round). The call gives the interpreter back and returns after 1.5 ms. Of all this a launch needs to know one thing, which recording. So the rest is laid by a
thread of its own while the launch is on its way: it begins 10 to 25 us behind the call, and is through when the card gets to the round's first kernel, or the card waits there.

WHO WAITS. A recording begins with a gate of the words' own (:meth:`Words.wait`). The words end with their round's number, and behind it stands another one, ``late``. Are the two the same, the round's words come late: the card waits until the
host says it has laid them, and takes them out of the host's memory. Else they stand there already, and it goes on. Only the launch that goes first writes both (:meth:`Words.of`), every other one its words with their number, as before, and
leaves the other one what it was: a number no later round has, also where the launch it was written for never came. So all other ways to launch the same recordings need not know of this, and the switch turns a server that runs.

THE CARD WAITS FOR THE HOST AT A NEW PLACE by this, in every round that follows another. The thread it waits for calls nothing that waits for the card, and the launch does not keep the interpreter, so it always gets there. If it does not, the
card goes on after :data:`LOOKS` looks, 4 to 8 s, and counts it: no token of such a round is given to anybody, as with the rows of the tables (deepseek_v41_step.Gate). That holds for each gate by itself: a host that says nothing at all is
waited for at this one and at that of the Engram rows, 8 to 16 s in all, and a partner card may have given the round up before (after 10).

WHOSE WORDS. The card takes them if they have the number it waits for. The host writes the next round's when the card is through with this one, as it does with the tables' rows.

``FLLIPER_DS41_WORDS_BEHIND`` = 1 (default) | 0, read in front of every round. Only for a round that follows another one, where the Engram rows have a gate and a reader of the library's own fetches them (deepseek_v41_ahead._launch)."""

from __future__ import annotations

import _thread
import contextlib
import itertools
import logging
import os
import queue
import threading
from typing import Any, Callable, Optional

import torch

logger = logging.getLogger(__name__)
MARK, ENV = "DS41-WORDS-BEHIND", "FLLIPER_DS41_WORDS_BEHIND"


def on() -> bool:
    return os.environ.get(ENV, "1").strip().lower() not in ("0", "false", "off", "no")


#: looks at the host's word before a round goes on without its words (as :attr:`deepseek_v41_step.Gate.LOOKS`)
LOOKS = 4_000_000


class Words:
    """A round's words in the host's memory (``rows``, numpy), as ``card`` int64 has them on the card: the last one is the round's number. ``late`` = one place more behind them (:func:`room`)."""

    def __init__(self, both: torch.Tensor):
        from flliper.srt.formhp_capture_gate import gated_pin_if

        cuda = bool(both.is_cuda)
        self.card, self.late, self._tail = both[:-1], both[-1:], both[-2:]
        self.host, self.word, self._numbers = (gated_pin_if(cuda, torch.zeros, s, dtype=torch.int64, what="deepseek_v41_words.Words") for s in (tuple(self.card.shape), (1,), (2,)))
        self.rows, self._word, self._from = self.host.numpy(), self.word.numpy(), self.host
        #: by the card, as a gate's: rounds whose words came, rounds that went on without
        self.count = torch.zeros(3, dtype=torch.int32, device=both.device)
        self.at = torch.tensor([int(self.word.data_ptr())], dtype=torch.int64, device=both.device)
        if cuda:
            if not (self.host.is_pinned() and self.word.is_pinned() and self._numbers.is_pinned()):
                raise RuntimeError("no pinned memory for a round's words")
            from flliper.srt.layers.moe.formhp_zc import mapped_view

            self._from = mapped_view(int(self.host.data_ptr()), (self.host.numel() * 8,), (1,), both.device).view(torch.int64)

    # -- the host
    def of(self, number: int) -> None:
        """In front of the launch: the round of this number comes next, and its words behind it."""
        self._numbers.fill_(number)                              # (the last copy ran long ago: its round is over)
        self._tail.copy_(self._numbers, non_blocking=True)

    def open(self, number: int) -> None:
        """``rows`` has the words of round ``number``, all of them."""
        if int(self.rows[-1]) != number:
            raise RuntimeError(f"DeepSeek-V4.1: the words of round {number} are said to be there, those of round {int(self.rows[-1])} are")
        self._word[0] = number

    # -- the recorded part
    def wait(self) -> None:
        """Behind this the round's words stand on the card, or it has been counted."""
        if self.card.is_cuda:
            from flliper.srt.models import deepseek_v41_kernels as K

            K.hold(self.card[-1:], self.late, self.at, self.count, LOOKS)
            K.fetch(self.card, self._from, self.late)            # (a launch of its own: only then is the waiting over, and all of the host's memory read anew)
        elif int(self.late) == int(self.card[-1]):
            if int(self._word[0]) < int(self.late):
                raise RuntimeError(f"the words of round {int(self.late)} are not there, those of round {int(self._word[0])} are")
            if int(self.host[-1]) == int(self.late):
                self.card.copy_(self.host)


def room(words: torch.Tensor) -> torch.Tensor:
    """``words`` and one place more behind them, for the number of a round whose words come late: that of none."""
    return torch.cat([words, torch.full_like(words[:1], -1)])


def open_(both: torch.Tensor) -> Optional[Words]:
    """``both`` = :func:`room` of a round's words."""
    try:
        return Words(both)
    except Exception as exc:  # noqa: BLE001 -- named; the words then stand on the card before a round is launched
        logger.warning("%s NOT IN USE (%s: %s): a round's words are copied in front of its launch", MARK, type(exc).__name__, str(exc)[:200])
        return None


def hand_for(late: Optional[Words], gate: Any, reader: Any) -> Optional["Hand"]:
    """Who lays the words behind a launch, and a line that says whether anybody does. ``gate``, ``reader``: of the Engram rows, which come the same way."""
    why = "" if late is not None else "they have no place in the host's memory the card reads"
    why = why or ("the Engram rows have no gate of their own" if gate is None else "nobody of the library's own reads the Engram rows" if reader is None else "")
    if why:
        logger.warning("%s NOT IN USE: %s. A round's words are copied in front of its launch", MARK, why)
        return None
    logger.info("%s right: a round that follows another goes out in front of its words, a thread of its own lays them while the launch is on its way (%s=0: in front of the launch%s)", MARK, ENV, "" if on() else "; it is 0 now")
    return Hand("ds41-words")


class Given:
    """Something a :class:`Hand` does."""

    __slots__ = ("job", "exc", "_over")

    def __init__(self, job: Callable[[], Any]):
        self.job, self.exc, self._over = job, None, _thread.allocate_lock()
        self._over.acquire()

    def result(self) -> None:
        """Waits for it; what broke it off is raised here."""
        with self._over:
            pass
        if self.exc is not None:
            raise self.exc


class Hand:
    """A thread that does what it is given, one after the other. It begins sooner than a pool's, whose ``submit`` alone takes longer than what is to be done.

    It runs among the server's helpers (formhp_bg_pin), but in front of them: not on the processors that compute experts, whose threads give them to nobody, and not on the scheduler's own core (formhp_sched_core), which is in the launch
    meanwhile and would take longer to the first kernel with somebody on its other half. Looked at every :data:`LOOK` jobs: which these are is said while the server starts."""

    LOOK = 1024

    def __init__(self, name: str):
        self._todo: "queue.SimpleQueue[Optional[Given]]" = queue.SimpleQueue()
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def give(self, job: Callable[[], Any]) -> Given:
        g = Given(job)
        self._todo.put(g)
        return g

    def close(self) -> None:
        self._todo.put(None)
        self._thread.join(5)

    def _place(self) -> None:
        from flliper.srt import formhp_bg_pin as bg

        if set(os.sched_getaffinity(0)) & set(bg.reserved_cpus()):
            bg.pin_background_thread(self._thread.name, nice=0)

    def _run(self) -> None:
        for n in itertools.count():
            g = self._todo.get()
            if g is None:
                return
            if n % self.LOOK == 0:
                with contextlib.suppress(Exception):             # (wherever it runs, it lays the words)
                    self._place()
            try:
                g.job()
            except BaseException as exc:  # noqa: BLE001 -- the one who gave it raises it (:meth:`Given.result`)
                g.exc = exc
            finally:
                g.job = None
                g._over.release()
