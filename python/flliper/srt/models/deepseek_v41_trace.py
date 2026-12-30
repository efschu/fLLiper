# SPDX-License-Identifier: Apache-2.0
"""What every block of a prompt was given and what its routed experts gave back, for two readings of the same text to be held against each other: ``FLLIPER_DS41_BLOCK_TRACE=<folder>`` (read at every piece of a prompt, also
from the switch file). A tool for a measurement, unset in operation; nothing is made alike by it.

Two readings differ: a card or the processor sums a little differently, and where that turns the router's choice of one expert the row is another one from there on. Or a part of the sum was not there. From the last row alone
nobody can tell. Here every piece of at most :data:`MOST` tokens leaves ``trace-<n>.npz``:

* ``ids`` [T], ``first``: the tokens and where the piece begins;
* ``route`` [blocks, T, k]: the experts chosen;
* ``x``, ``y`` [blocks, T, :data:`WIDTH`]: the rows the experts read and what the routed ones (without the shared one) gave back, each through the same random map: the length of a difference of two rows comes through it to
  some 10 %; ``nx``, ``ny`` [blocks, T]: the rows' own lengths;
* ``tier`` [blocks, experts]: where every expert lay when the piece began (0 = this card, then the partners, last the processor);
* ``held``: 0, or with ``FLLIPER_DS41_BLOCK_TRACE_HELD=<key>`` beside the folder 1 for the first reading of a text of at most :data:`HELD_MOST` tokens, whose rows stay in host RAM, and 2 for one that was given those: every
  block's router and experts read the FIRST reading's rows, bit for bit, whatever has come out of the blocks before. A difference is then that block's own, and every block can be judged; the difference of two free readings
  is soon larger than what is looked for. What such a reading answers is of no use, and so are its K/V rows: only a request whose ``extra_key`` begins with <key> (at least :data:`KEY` characters, made up for the measurement)
  is touched, and nobody else finds its rows. -1 = the rows did not match the first reading's. One text is held, until the switch is off;
* ``fault`` [block, tier, factor, rows]: the test of the test. A held reading whose ``extra_key`` goes on with ``fault=<block>:<tier>:<factor>`` has the weights of that block's experts that lie on that tier multiplied by
  the factor (0 = that card's part of the sum is missing) in ``rows`` rows. There is no switch for it: without <key> nobody can ask for it. Every such reading is a warning in the log.

A block the piece's rows do not go through (deepseek_v41.V41Text.spared) has zeros for the rows it did not compute. Same experts, same rows, another answer: a part was missing, and its length and the table say whose."""

from __future__ import annotations

import contextlib
import logging
import os
import re
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)
ENV, MARK = "FLLIPER_DS41_BLOCK_TRACE", "DS41 BLOCK-TRACE"
HELD = ENV + "_HELD"
MOST, WIDTH, HELD_MOST, KEY = 4096, 64, 1024, 16
FAULT = re.compile(r"fault=(\d+):(\d+):(\d+(?:\.\d+)?)")
_N = [0]
#: the text whose first reading is kept: {"key": (the measurement's key, its tokens), "rows": {block: [T', hidden] on the host}}
_FIRST: Dict[str, Any] = {}


def folder() -> str:
    return os.environ.get(ENV, "").strip()


def holds() -> str:
    """The measurement's key, "" = off (or too short to be nobody else's)."""
    k = os.environ.get(HELD, "").strip()
    return k if len(k) >= KEY else ""


def begin(model: Any, tokens: int) -> Optional["Trace"]:
    """In front of a piece. None = nobody asked, it is too long, or somebody else listens to the blocks already."""
    d = folder()
    if _FIRST and not (d and holds() == _FIRST["key"][0]):
        _FIRST.clear()
    if not d or not getattr(model, "host", True) or int(tokens) > MOST or model.text.tap is not None:
        return None
    return Trace(model, d)


@contextlib.contextmanager
def over(model: Any, ids: torch.Tensor, first: int, req: Any = None) -> Iterator[None]:
    """Around a piece of ``req``'s prompt (``ids`` on the host). One that fails leaves nothing, and nobody goes on listening behind it: what is gathered lies on the card."""
    t = begin(model, int(ids.shape[0]))
    if t is not None:
        key, whose = holds(), getattr(req, "extra_key", None)
        if key and isinstance(whose, str) and whose.startswith(key) and int(first) == 0 and int(ids.shape[0]) <= HELD_MOST:
            t.hold((key, ids.numpy().tobytes()), whose[len(key):])
    try:
        yield
    except BaseException:
        if t is not None:
            model.text.tap, t.got, t.keep = None, {}, None
        raise
    if t is not None:
        t.end(ids, first)


class Trace:
    def __init__(self, model: Any, to: str):
        self.model, self.dir, self.map = model, to, None
        #: per block the pieces of it as they come (a wide one runs in ranges, one behind the other): [route, x, |x|, y, |y|]
        self.got: Dict[int, List[List[Optional[torch.Tensor]]]] = {}
        self.tier = _tiers()
        #: ``held`` as the file says it; the first reading's rows while they are gathered, or to be given; how far every block has come in them
        self.held, self.key, self.keep, self.at = 0, None, None, {}
        self.fault: Optional[Tuple[int, int, float]] = None
        self.hit = 0
        model.text.tap = self.tap

    def hold(self, key: Tuple[str, bytes], more: str = "") -> None:
        if not _FIRST:
            self.held, self.key, self.keep = 1, key, {}
        elif _FIRST["key"] == key:
            self.held, self.key, self.keep = 2, key, _FIRST["rows"]
        m = FAULT.search(more)
        if m and self.held == 2 and self.tier is not None:       # (never in the reading the others are given)
            self.fault = int(m[1]), int(m[2]), float(m[3])
            logger.warning("%s FAULT ON PURPOSE: in this reading the part of the experts of block %d that lie on tier %d counts %.3g times; its answer is wrong (%s, a request with the measurement's key)", MARK, *self.fault, HELD)
        if self.held:
            logger.warning("%s HELD: reading %d of the measurement's text %s; its answer is of no use (%s)", MARK, self.held, "keeps its rows" if self.held == 1 else "is given the first one's rows", HELD)

    def _weights(self, l: int, ids: torch.Tensor, w: torch.Tensor) -> Optional[torch.Tensor]:
        if self.fault is None or self.held != 2 or l != self.fault[0]:
            return None
        there = torch.from_numpy(self.tier[l] == self.fault[1]).to(ids.device)[ids.long()]
        self.hit += int(there.any(-1).sum())
        return torch.where(there, w * self.fault[2], w)

    def _read(self, l: int, x: torch.Tensor) -> Optional[torch.Tensor]:
        if self.held == 1:
            self.keep.setdefault(l, []).append(x.detach().cpu())
        elif self.held == 2:
            a = self.at.get(l, 0)
            b = self.at[l] = a + int(x.shape[0])
            rows = self.keep.get(l)
            if rows is None or b > int(rows.shape[0]) or rows.shape[1:] != x.shape[1:] or rows.dtype != x.dtype:
                self.held = -1                                   # (this block and those behind it read their own)
                return None
            return rows[a:b].to(x.device)
        return None

    def _short(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = x.detach().float()
        if self.map is None:
            self.map = (torch.randn((x.shape[-1], WIDTH), generator=torch.Generator().manual_seed(1229)) / WIDTH ** 0.5).to(x.device)
        return x @ self.map, x.norm(dim=-1)

    def tap(self, kind: str, l: int, x: Any) -> Any:
        if kind == "read":
            return self._read(l, x)
        if kind == "weights":
            return self._weights(l, *x)
        if kind == "route":
            self.got.setdefault(l, []).append([x.detach().to(torch.int16), None, None, None, None])
            return self.got[l][-1]
        if kind == "rows":
            at, rows = x
            at[1:3] = self._short(rows)
        elif kind == "experts":
            at, rows = x
            at[3:5] = self._short(rows)
        return None

    def end(self, ids: torch.Tensor, first: int) -> Optional[str]:
        """Behind the piece: it goes to disk. Never raises."""
        self.model.text.tap = None
        try:
            if self.held == 1 and self.got:
                _FIRST.update(key=self.key, rows={l: torch.cat(v) for l, v in self.keep.items()})
            elif self.held == 2 and any(self.at.get(l, 0) != int(v.shape[0]) for l, v in self.keep.items()):
                self.held = -1
            self.keep = None
            T, n = int(ids.shape[0]), 1 + max(self.got, default=-1)
            k = next((int(p[0].shape[-1]) for v in self.got.values() for p in v), 0)
            out = dict(route=np.full((n, T, k), -1, np.int16), x=np.zeros((n, T, WIDTH), np.float32), nx=np.zeros((n, T), np.float32), y=np.zeros((n, T, WIDTH), np.float32), ny=np.zeros((n, T), np.float32))
            for l, parts in self.got.items():
                for i, name in enumerate(("route", "x", "nx", "y", "ny")):
                    if any(p[i] is None for p in parts):
                        continue
                    v = torch.cat([p[i] for p in parts]).cpu().numpy()
                    out[name][l, T - len(v):] = v                # (the rows a block leaves out are the first ones)
            os.makedirs(self.dir, exist_ok=True)
            path = os.path.join(self.dir, f"trace-{os.getpid()}-{_N[0]:04d}.npz")
            with open(path + ".tmp", "wb") as f:
                np.savez(f, ids=ids.cpu().numpy(), first=int(first), held=self.held, fault=np.array([] if self.fault is None else [*self.fault, self.hit], np.float64), tier=np.zeros(0, np.int8) if self.tier is None else self.tier, **out)
            os.replace(path + ".tmp", path)
            _N[0] += 1
            logger.info("%s %s: %d tokens from %d on, %d blocks, held=%d (%s)", MARK, path, T, int(first), n, self.held, ENV)
            return path
        except Exception as exc:  # noqa: BLE001 -- a measurement: the prompt has been read
            logger.warning("%s not written: %s: %s", MARK, type(exc).__name__, exc)
            return None


def _tiers() -> Optional[np.ndarray]:
    try:
        from flliper.srt import formhp_worker_forward as wf

        return np.asarray(wf.get_formhp_host_runtime().tier_map.host_tables()[0]).astype(np.int8).copy()
    except Exception:  # noqa: BLE001 -- one card, or a test: nobody else computes
        return None
