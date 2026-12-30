# SPDX-License-Identifier: Apache-2.0
"""FORMHP-TEXT-REPEAT: proposals for a round out of the text itself. Where the end of a conversation has stood in it before, what followed then is proposed again.

An agent's answers are full of such places: the lines of a file it changes, a script it writes once more, a path. Counted on a recorded session of a coding agent (108,000 tokens, 18,500 of them answers): at four of ten places of
an answer its last 16 tokens or more stood in the text already, and the next 15 to 24 were those that had followed there.

A drafter stays what it was; this comes beside it in three ways, all of them Basalt's:

* :meth:`Repeats.extend`: behind proposals the drafter is sure of, where they themselves go along a place of the text, the text goes on: a round can be wider than the drafter's block.
* :meth:`Repeats.alone`: what the text goes on with behind the known token, for a round that has this instead of the drafter's proposals: where the drafter is less sure of its later ones than so long a repeat is.
* :meth:`Repeats.instead`: where a long repeat fills the whole next round, that round need not wait for the drafter at all.

How sure such a proposal is follows from how many of the last ones stood. What tells them apart best is whether the other places of the text with the same end go on with the same token (:attr:`Match.alike`): the names in a list of
records stand in every one of them, a record's number in none. 200 records of JSON (6,460 tokens): where all other places agreed 2,149 of 2,149 stood, where they did not 0 of 8; a recorded session of a coding agent: 97 and 59 of 100, and
93 where there was no other place. Those are rates of their own, the last by how long the repeat is (:attr:`Repeats.told`). A round's width is chosen from that and the drafter's own word, as before: it ends in front of the token that is
about to be another one. With one rate for every token of a copy (:attr:`Repeats.rate`) rounds of sixteen were half full in such a list, and no quicker than rounds of eight. The round computes every proposal as it computes the
drafter's: a wrong one costs time, never an answer.

Adapted from Basalt v0.10.0 (MIT, Copyright (c) 2026 Jesús Gulfo, licenses/basalt-MIT.txt): src/spec/suffix_drafter.cpp (layers/moe/formhp_csrc/formhp_text_repeat.cpp), of src/spec/draft_policy.cpp the rates by the length
of a repeat, of src/program/serve/slot_window.cpp when the text goes on behind a drafter's proposals and when it replaces them.

``FLLIPER_FORMHP_TEXT_REPEAT`` (default ON, read at every round, also in the switch file); 0 = the drafter's proposals alone. ``FLLIPER_FORMHP_TEXT_ALIKE`` (the same); 0 = a copy's tokens are all as sure as its length says. (Both
ways are taught by every round, whichever is asked.)"""

from __future__ import annotations

import ctypes
import logging
import os
from typing import Any, Iterable, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

MARK, ENV, ENV_ALIKE = "FORMHP-TEXT-REPEAT", "FLLIPER_FORMHP_TEXT_REPEAT", "FLLIPER_FORMHP_TEXT_ALIKE"
#: the shortest repeat that counts, the longest that is measured
LEAST, MOST = 3, 32
#: lengths from which on a repeat is of the next class, and what is taken for the rate of each before anything is known, as if :data:`SEEN` proposals had said so; what older rounds have said fades
CLASSES, FIRST, SEEN, FADE = (6, 12, 24), (0.75, 0.88, 0.93, 0.96), 4.0, 0.97
#: of a token of a copy: the other places with the same end have not all got it; there is no other place; all of them have it. What is taken for the rates of the first and the last before anything is known (of the one between:
#: :data:`FIRST`); what older tokens have said fades by the token, not by the round
SOME, ONE, ALL, FIRST_SOME, FIRST_ALL, FADE_TOKEN = 0, 1, 2, 0.40, 0.97, 0.985
#: behind so many proposals of the drafter at the least, all of them together as likely as this, and a repeat of this length across them, the text goes on. (Basalt asks for a repeat of six. Two rows more cost a round of six what 0.6
#: tokens are worth, and what short repeats are worth is learned: 200 objects of JSON, 6,460 tokens, played with this library: 6.45 tokens a round of eight at the most with six, 7.75 with three)
DRAFTS, TOGETHER, ACROSS = 4, 0.60, 3
#: a repeat this long, whose class has stood this often, takes the place of the drafter's proposals
LONG, TRUST = 16, 0.90
#: where the text goes on with another token than the drafter names, the repeat has to be this long and the drafter less sure of its first proposal than this; a round of the text's tokens has to bring so much more
OTHER, UNSURE, MARGIN = 8, 0.85, 1.03

_LIB: List[Any] = [None]


def on(name: str = ENV) -> bool:
    return str(os.environ.get(name, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def _lib() -> Any:
    """The library, built once per source (some 1 s) into the folder of the others. Raises where it cannot be: a caller asks for it when the server starts."""
    if _LIB[0] is None:
        import fcntl
        import hashlib
        import subprocess

        from flliper.srt.layers.moe import formhp_pfcpp

        csrc, h = os.path.join(os.path.dirname(os.path.abspath(formhp_pfcpp.__file__)), "formhp_csrc"), hashlib.sha256()
        for name in ("formhp_text_repeat.cpp", "formhp_text_repeat.mk"):
            with open(os.path.join(csrc, name), "rb") as f:
                h.update(f.read())
        folder = formhp_pfcpp._cache_dir()
        so = os.path.join(folder, f"libformhp_text_repeat_{h.hexdigest()[:16]}.so")
        if not os.path.exists(so):
            with open(os.path.join(folder, ".build.lock"), "w") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if not os.path.exists(so):
                    tmp = f"{so}.{os.getpid()}.tmp"
                    r = subprocess.run(["make", "-C", csrc, "-f", "formhp_text_repeat.mk", f"REPEAT_SO={tmp}", tmp], capture_output=True, text=True)
                    if r.returncode != 0:
                        raise RuntimeError(f"{MARK}: build failed: {(r.stdout + r.stderr)[-800:]}")
                    os.replace(tmp, so)
        lib, P, I, L = ctypes.CDLL(so), ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
        for name, args, res in (("new", [I, I, I], P), ("free", [P], None), ("size", [P], L), ("append", [P, P, L], None), ("cut", [P, L], None), ("common", [P, P, L], L), ("follow", [P, P, L, I, P, P, P], I)):
            f = getattr(lib, "formhp_text_" + name)
            f.argtypes, f.restype = args, res
        if int(lib.formhp_text_repeat_abi()) != 3:
            raise RuntimeError(f"{MARK}: ABI drift")
        _LIB[0] = lib
    return _LIB[0]


def _ids(tokens: Any) -> np.ndarray:
    return np.ascontiguousarray(tokens, dtype=np.int32)


class Match(int):
    """How long a repeat is. ``alike``: of every token behind it, what the other places with the same end say: :data:`SOME`, :data:`ONE`, :data:`ALL`."""

    alike: Tuple[int, ...] = ()

    @classmethod
    def of(cls, n: int, alike: Sequence[int]) -> "Match":
        m = cls(n)
        m.alike = tuple(alike)
        return m


class Repeats:
    """The text of ONE conversation: the prompt, then every token of the answer that stands. One thread at a time asks it. ``vocab`` = how many rows the model's embedding has: a proposal ends in front of the first number that is
    not one of them. (Where an image stands the text has numbers far above, one that says the same words again must not bring them into a round: the card would read outside of the table. Host RAM: 200 to 400 bytes a token.)"""

    def __init__(self, vocab: int) -> None:
        self._l = _lib()
        self._t = self._l.formhp_text_new(LEAST, MOST, int(vocab))
        if not self._t:
            raise MemoryError(MARK)
        self._out, self._alike = (ctypes.c_int32 * 256)(), (ctypes.c_int32 * 256)()
        self._match = ctypes.c_int(0)
        #: class of a repeat's length -> [proposals that stood, rounds one of them ended], the old ones faded
        self.rate = [[q * SEEN, (1.0 - q) * SEEN] for q in FIRST]
        #: what the other places say of a token -> the same; where there is none by the classes again
        self.told = [[[q * SEEN, (1.0 - q) * SEEN] for q in first] for first in ((FIRST_SOME,), FIRST, (FIRST_ALL,))]
        #: since the start: proposals out of the text, those that stood
        self.proposed = self.stood = 0

    def __del__(self) -> None:
        t, self._t = self.__dict__.get("_t"), None
        if t:
            self._l.formhp_text_free(t)

    # -- the text
    def __len__(self) -> int:
        return int(self._l.formhp_text_size(self._t))

    def append(self, tokens: Any) -> None:
        a = _ids(tokens)
        self._l.formhp_text_append(self._t, a.ctypes.data, a.size)

    def cut(self, n: int) -> None:
        """Back to its first ``n`` tokens: what a round has brought that is thrown away, a request that goes on from an earlier place."""
        self._l.formhp_text_cut(self._t, int(n))

    def become(self, tokens: Any) -> int:
        """The text is ``tokens`` now (the next prompt of the conversation): what it has in common with the one before stays as it is. -> how many tokens were new. (Some 1 us each on a busy machine, the
        interpreter's lock is not held: a long prompt is taken in beside its pass.)"""
        a = _ids(tokens)
        same = int(self._l.formhp_text_common(self._t, a.ctypes.data, a.size))
        self.cut(same)
        self.append(a[same:])
        return a.size - same

    # -- what it proposes
    def follow(self, more: Sequence[int], want: int) -> Tuple[List[int], int]:
        """What came behind the longest repeat of the end of the text with ``more`` behind it -- tokens nobody has taken in yet, and that nothing here remembers. -> (at most ``want`` tokens, how long the repeat is)"""
        a, want = _ids(more), min(int(want), len(self._out))
        k = self._l.formhp_text_follow(self._t, a.ctypes.data, a.size, want, ctypes.addressof(self._out), ctypes.addressof(self._match), ctypes.addressof(self._alike))
        return self._out[:k], Match.of(self._match.value, self._alike[:k])

    def _of(self, match: int, n: int) -> List[List[float]]:
        """The rate each of ``n`` tokens behind such a repeat goes by."""
        c, a = sum(match >= x for x in CLASSES), getattr(match, "alike", ())[:n]
        return [self.told[x][c if x == ONE else 0] for x in (*a, *[ONE] * (n - len(a)))]

    def sure(self, match: int, n: int) -> List[float]:
        """How likely each of ``n`` tokens behind a repeat of ``match`` is to stand when those before it do."""
        return [good / (good + bad) for good, bad in (self._of(match, n) if on(ENV_ALIKE) else [self.rate[sum(match >= c for c in CLASSES)]] * n)]

    def extend(self, known: int, ids: List[int], sure: List[float], most: int) -> Tuple[List[int], List[float], int]:
        """The drafter's proposals ``ids`` behind the token ``known`` (which is not in the text yet), each as likely as ``sure`` says, and behind them what the text goes on with, up to ``most`` in all; untouched where the drafter
        is not sure enough or its proposals go along nothing. -> (proposals, how sure of each, how long the repeat behind the drafter's is: 0 = they are the drafter's alone)"""
        if len(ids) < DRAFTS or len(ids) >= most or not on():
            return ids, sure, 0
        together = 1.0
        for x in sure:
            together *= x
        if together < TOGETHER:
            return ids, sure, 0
        more, match = self.follow([known, *ids], most - len(ids))
        if match < ACROSS or not more:
            return ids, sure, 0
        return ids + more, sure + self.sure(match, len(more)), match

    def alone(self, got: List[int], match: int, ids: List[int], sure: List[float]) -> Tuple[List[int], List[float]]:
        """``got`` behind a repeat of ``match`` tokens (:meth:`follow` of the known token) as a round's only proposals, how sure of each. ([], []) = the drafter, which says ``ids``, knows better: it names another first token and is
        sure of it, or the repeat is short. (Whether such a round is worth more than the drafter's is not said here: :data:`MARGIN`.)"""
        if not got or not on() or ids and got[0] != ids[0] and not (match >= OTHER and sure[0] < UNSURE):
            return [], []
        return got, self.sure(match, len(got))

    def unseen(self, got: List[int], match: int) -> List[float]:
        """:meth:`alone` for proposals of the drafter that nobody may look at yet: how sure ``got`` is, [] = the repeat is too short to stand against a drafter that may name another token."""
        return self.sure(match, len(got)) if got and on() and match >= OTHER else []

    def instead(self, tokens: Sequence[int], most: int) -> Tuple[Optional[int], List[int], List[float], int]:
        """Asked when a round of ``tokens`` (none of them in the text yet) goes out: if all of them stand and a long repeat goes on behind them, the token the round will name and ``most`` proposals behind it, how sure of each,
        how long the repeat is. The next round then needs no drafter. (None, [], [], 0) = it does; so does a round whose token turns out to be another one."""
        if most < 1 or not on():
            return None, [], [], 0
        more, match = self.follow(tokens, most + 1)
        if match < LONG or len(more) < most + 1:
            return None, [], [], 0
        how = self.sure(match, len(more))
        return (None, [], [], 0) if min(how) < TRUST else (more[0], more[1:], how[1:], Match.of(match, match.alike[1:]))

    def passed(self, match: int) -> None:
        """A repeat of ``match`` tokens went on behind a round, and none of its proposals was asked for: how sure its class is goes back towards what was taken for it before anything was known. (A class that has said nonsense is not
        asked again, and what it is worth by now nobody would hear.)"""
        c = sum(match >= x for x in CLASSES)
        self._back(self.rate[c], FIRST[c])
        self._unheard(match, set(getattr(match, "alike", ())) or {ONE})

    @staticmethod
    def _back(r: List[float], q: float) -> None:
        r[0], r[1] = FADE * r[0] + (1.0 - FADE) * q * SEEN, FADE * r[1] + (1.0 - FADE) * (1.0 - q) * SEEN

    def _unheard(self, match: int, said: Iterable[int]) -> None:
        """Of what other places have ``said`` of a token, none was computed."""
        c = sum(match >= x for x in CLASSES)
        for a in said:
            self._back(self.told[a][c if a == ONE else 0], (FIRST_SOME, FIRST[c], FIRST_ALL)[a])

    def heard(self, match: int, n: int, k: int) -> None:
        """A round had ``n`` proposals out of the text behind a repeat of ``match`` tokens, and everything in front of them stood: ``k`` of them did. (What came behind the first that did not says nothing.) A round that ends in
        front of a token the places do not agree on never hears of it: what it goes by comes back as in :meth:`passed`. A list of records brings that rate to nothing, and the program behind it has 59 such tokens of 100 standing."""
        if n < 1:
            return
        self.proposed, self.stood = self.proposed + n, self.stood + k
        r = self.rate[sum(match >= c for c in CLASSES)]
        r[0], r[1] = FADE * r[0] + k, FADE * r[1] + (k < n)
        for i, r in enumerate(self._of(match, min(n, k + 1))):
            r[0], r[1] = FADE_TOKEN * r[0] + (i < k), FADE_TOKEN * r[1] + (i >= k)
        alike = getattr(match, "alike", ())
        self._unheard(match, set(alike[n:]) - set(alike[:n]))
