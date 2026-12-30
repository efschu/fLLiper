# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1224 (FORMHP-STATE-TWICE): a recurrent state belongs to one text -- the same bytes under another text's key are not written.

THE METAL (24.12., the Qwen, 15d). 37 of 4 525 states on the disk since 23.12. held the state of another prefix. The checksum beside each
file is taken from the bytes in the slot, so it blesses them, and a return to that key continues from a foreign memory without a sign of it.
Two ways led there, both closed at their source (``formhp_df_run._lengths``; ``pool_host/copy_order``). This is the last look before the
disk, for a way nobody knows yet: the checksum is computed there anyway, so the question is one dict lookup per state.

SAME BYTES CAN BE RIGHT. The key of a page covers pairs of tokens, so it also names the token AFTER the page, and a ``cache_salt`` is part of
it: two branches that part exactly at a page's edge, or one text under two salts, share the state and not the key. The TEXT decides: depth and
the tokens of the last page, noted by the tree when it orders the copy. Same text: written as ever. Another text: not written, named with both
keys, depths, slots and times. A text nobody noted: written, counted.
"""
from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from typing import Any, NamedTuple, Optional, Sequence

logger = logging.getLogger(__name__)

TEXTS_MAX = 65536
CONTENTS_MAX = 8192


class Seen(NamedTuple):
    page: str              # the key's page hash
    slot: int
    t: float
    text: Optional[tuple]  # (depth, hash of the last page's tokens); None = nobody noted it


def _clock(t: float) -> str:
    return time.strftime("%H:%M:%S", time.gmtime(t))


def page_of(stem: str) -> str:
    return str(stem).split(".", 1)[0]


class StateTwice:
    def __init__(self, clock=time.time):
        self._clock = clock
        self._lock = threading.Lock()                       # the tree notes in the scheduler thread, the writers ask in theirs
        self._texts: "OrderedDict[str, tuple]" = OrderedDict()
        self._seen: "OrderedDict[tuple, Seen]" = OrderedDict()
        self._bad: "OrderedDict[str, tuple]" = OrderedDict()   # page -> (crc, total): not asked again, its slot is not read again
        self.asked = self.refused = self.same_text = self.unknown = 0

    def note_text(self, page: Optional[str], depth: int, tail: Sequence[Any]) -> None:
        """The state whose copy is ordered under ``page`` stands behind ``depth`` tokens, the last of them ``tail``."""
        if not page:
            return
        toks = tuple(int(t[0]) if isinstance(t, (tuple, list)) else int(t) for t in tail)
        with self._lock:
            self._texts[page] = (int(depth), hash(toks))
            self._texts.move_to_end(page)
            self._bad.pop(page, None)                       # ordered anew: a new copy, a new question
            while len(self._texts) > TEXTS_MAX:
                self._texts.popitem(last=False)

    def bad_of(self, stems: Sequence[str]) -> set:
        """The indexes of the stems refused before."""
        return {k for k, s in enumerate(stems) if page_of(s) in self._bad} if self._bad else set()

    def ask(self, crc: int, total: int, page: str, slot: int) -> Optional[Seen]:
        """The other text's state these bytes are, or None: they may be written under ``page``."""
        with self._lock:
            self.asked += 1
            key, text, now = (int(crc), int(total)), self._texts.get(page), self._clock()
            old = self._seen.get(key)
            if old is None or old.page == page:
                self._seen[key] = Seen(page, int(slot), now, text)
                self._seen.move_to_end(key)
                while len(self._seen) > CONTENTS_MAX:
                    self._seen.popitem(last=False)
                return None
            if text is None or old.text is None:
                self.unknown += 1
                return None
            if text == old.text:
                self.same_text += 1
                return None
            self.refused += 1
            self._bad[page] = key
            while len(self._bad) > CONTENTS_MAX:
                self._bad.popitem(last=False)
            return old

    def say(self, page: str, slot: int, site: str, old: Seen) -> None:
        n = self.refused
        if n > 32 and n & (n - 1):
            return
        mine = self._texts.get(page)
        logger.error("FORMHP-STATE-TWICE n=%d site=%s: the state for %s (depth=%s slot=%d at %s) is byte for byte the one written for %s "
                     "(depth=%s slot=%d at %s) -- another text's; NOT written to the disk (asked=%d same_text=%d unknown=%d)",
                     n, site, page[:16], mine[0] if mine else "?", int(slot), _clock(self._clock()), old.page[:16],
                     old.text[0] if old.text else "?", old.slot, _clock(old.t), self.asked, self.same_text, self.unknown)


BOOK = StateTwice()
