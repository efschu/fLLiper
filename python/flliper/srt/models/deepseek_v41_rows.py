# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1, the Engram rows of a prompt that goes through all cards (``formhp_pd_line``): read in the order in which the host's card needs them.

A token has 24 rows of each table, out of some 100 GB on a drive. The host's card needs a piece's rows for block 1 when it begins it, and those for block 14 some beats later, when it has the piece again. Asked for piece
by piece (``deepseek_v41.Ahead``) both went out together, in front of the next piece's: while that card does one beginning after the other, a prompt's first 20 s, it stood 1 to 2 s a piece for rows behind rows nobody
needed yet, 8 s of 54.

Here the whole prompt is known from the start, and so is the order of that card's turns (``formhp_pd_stage.turns``). One thread works out who needs which rows, piece by piece, and sends for them in that order,
:data:`BESIDE` portions ahead of the card at the most (130 MiB of RAM each for 32 000 tokens); the readers' two threads fetch codes and scales side by side, as ever. Every row of a portion is read once, and stands on
the card once: where a token's rows are says a number a row. The host's thread, which launches for the card, hashes nothing any more."""
from __future__ import annotations

import contextlib
import logging
import threading
import time
import types
from concurrent.futures import Future, InvalidStateError
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from flliper.srt.models import deepseek_v41 as D

logger = logging.getLogger(__name__)
MARK = "DS41 Engram"
#: portions (a piece's rows for one block) that are read ahead of the one the card needs next, and rows a reader fetches before it looks whether anybody still wants them
BESIDE, LOOK_ROWS = 7, 1 << 16


def needs(cut: Sequence[Any], pieces: int, layers: Sequence[int], home: int = 0, lag: int = 0) -> List[Tuple[int, int]]:
    """[(piece, block)] in the order in which the host's card comes to the blocks with Engram rows."""
    from flliper.srt.formhp_pd_stage import turns

    return [(k, l) for k, s in turns(cut, pieces, home, home, lag) for l in layers if cut[s].first <= l < cut[s].end]


class _Portion:
    """A piece's rows for one block: the codes and the scales of its distinct rows, and which of them every token has."""

    def __init__(self) -> None:
        self.parts, self.at = [Future(), Future()], Future()

    def fails(self, exc: BaseException) -> None:
        for f in (*self.parts, self.at):
            with contextlib.suppress(InvalidStateError):     # (it has come, or comes this very moment)
                f.set_exception(exc)


class Rows:
    """``tokens`` = the whole prompt's (int64), ``pieces`` = [(first, how many, ..)], ``need`` = :func:`needs`. ``ahead`` = what has been read for the prompt's beginning already (``deepseek_v41.Ahead``)."""

    def __init__(self, engram: Any, tokens: Any, pieces: Sequence[Sequence[int]], need: Sequence[Tuple[int, int]], ahead: Any = None):
        self.engram, self.tokens, self.pieces, self.need, self.ahead = engram, np.asarray(tokens, dtype=np.int64), [(int(p[0]), int(p[1])) for p in pieces], [(int(k), int(l)) for k, l in need], ahead
        self.layers = [int(l) for l in engram.cfg.engram_layers]
        if sorted(self.need) != sorted((k, l) for k in range(len(self.pieces)) for l in self.layers):
            raise ValueError(f"{MARK}: {len(self.need)} portions for {len(self.pieces)} pieces and blocks {self.layers}")
        per = int(engram.hashes(torch.from_numpy(self.tokens[:1]), types.SimpleNamespace(ngram=None)).shape[2])
        #: by these names a table finds what has been read for a piece (``_Fp8Table.under_way``)
        self.names = {(k, l): torch.empty((self.pieces[k][1], per), device="meta") for k, l in self.need}
        self.come: Dict[Tuple[int, int], _Portion] = {q: _Portion() for q in self.need}
        #: ... at least all that the card needs between two pieces it begins, and behind the last one: :meth:`take` is what lets the reading go on
        begins = [i for i, (_k, l) in enumerate(self.need) if l == self.layers[0]]
        self.beside = max([BESIDE, *(b - a for a, b in zip(begins, [*begins[1:], len(self.need)]))])
        self.cv = threading.Condition()
        self.at, self.stop = 0, False                        # (the portion the card needs next)
        self.count = {"rows": 0, "read": 0, "ms": 0.0}       # (rows the tokens have, distinct ones; ms from the first request until the last one had come)
        self.stood = self._stood()
        self.born = time.perf_counter()
        self.thread = threading.Thread(target=self._run, name="ds41-engram-rows", daemon=True)
        self.thread.start()

    def _stood(self) -> List[float]:
        """Of all tables: ``_Fp8Table.stood``."""
        return [sum(some) for some in zip(*(getattr(self.engram.table[l], "stood", (0.0, 0.0, 0)) for l in self.layers))]

    # -- the card's side
    def take(self, k: int) -> Tuple[List[torch.Tensor], Optional[torch.Tensor]]:
        """The card begins the piece ``k``: -> (what ``_Fp8Table.load`` takes for it, a block each; ``V41State.ngram`` behind it). Nothing here waits for the drive."""
        out = []
        for l in self.layers:
            name, p = self.names.pop((k, l)), self.come[k, l]
            self.engram.table[l].under_way[id(name)] = name, p.parts, p.at
            out.append(name)
        with self.cv:
            self.at = max(self.at, self.need.index((k, self.layers[0])))
            for q in self.need[: self.at]:                   # (the card is past them)
                self.come.pop(q, None)
            self.cv.notify_all()
        return out, self.engram.behind(self.tokens, sum(self.pieces[k]))

    def close(self) -> None:
        """The prompt is through, or goes on another way: nobody reads any more, and the memory goes."""
        with self.cv:
            self.stop = True
            self.cv.notify_all()
        self.thread.join(5.0)
        for p in list(self.come.values()):
            p.fails(RuntimeError(f"{MARK}: nobody reads for this prompt any more"))
        for t in self.engram.table.values():
            for name in [n for n, v in list(t.under_way.items()) if len(v) > 2]:
                t.under_way.pop(name, None)
        self.come, self.names, self.ahead = {}, {}, None
        if self.count["read"]:
            come, over, n = (b - a for a, b in zip(self.stood, self._stood()))
            logger.info("%s: %d rows of %d tokens, %d of them read, in %.1f s; at %d blocks the card's host stood %.0f ms until they had been read and %.0f until they were on their way", MARK, self.count["rows"],
                        sum(n for _a, n in self.pieces), self.count["read"], self.count["ms"] / 1e3, n, come, over)

    # -- the thread
    def _run(self) -> None:
        hashed: Dict[int, Any] = {}
        for j, (k, l) in enumerate(self.need):
            with self.cv:
                while j > self.at + self.beside and not self.stop:
                    self.cv.wait(0.5)
                p = self.come.get((k, l))
                if self.stop:
                    return
            if p is None:                                    # (the card has gone past it)
                continue
            try:
                first, n = self.pieces[k]
                if k not in hashed:
                    hashed[k] = self.engram.hashes(torch.from_numpy(self.tokens[first: first + n]), types.SimpleNamespace(ngram=self.engram.behind(self.tokens, first))).numpy()
                rows, at = np.unique(hashed[k][:, self.layers.index(l)], return_inverse=True)
                p.at.set_result(torch.from_numpy(at.reshape(-1).astype(np.int32)))
                came = None
                if k == 0 and self.ahead is not None:
                    self.ahead.over = True                   # (it stops there: the rest is read here)
                    came = self.ahead.table.get(l)
                self.count["rows"] += len(at.reshape(-1))
                self.count["read"] += len(rows)
            except BaseException as exc:  # noqa: BLE001 -- raised where the card asks for them
                p.fails(exc)
                continue
            if all(q != (k, o) for q in self.need[j + 1:] for o in self.layers):
                hashed.pop(k, None)
            for part in (0, 1):
                D._readers().submit(self._read, p.parts[part], l, part, rows, came)

    def _read(self, to: Future, l: int, part: int, rows: Any, came: Any) -> None:
        try:
            t, out = self.engram.table[l], None
            for a in range(0, len(rows), LOOK_ROWS):
                if self.stop:
                    raise RuntimeError(f"{MARK}: nobody reads for this prompt any more")
                got = t._fetch(part, rows[a: a + LOOK_ROWS], came)
                out = torch.empty((len(rows), int(got.shape[1])), dtype=torch.uint8) if out is None else out
                out[a: a + int(got.shape[0])] = got
            self.count["ms"] = max(self.count["ms"], 1e3 * (time.perf_counter() - self.born))
            with contextlib.suppress(InvalidStateError):     # (:meth:`close` was faster)
                to.set_result(out)
        except BaseException as exc:  # noqa: BLE001 -- raised where the card asks for them
            with contextlib.suppress(InvalidStateError):
                to.set_exception(exc)
