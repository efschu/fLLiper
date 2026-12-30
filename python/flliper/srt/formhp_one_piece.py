# SPDX-License-Identifier: Apache-2.0
"""FORMHP-ONE-PIECE: what one request needs of the recurrent states lies in one piece, all layers behind one another, on pages of its own.

A pool of recurrent states has a tensor ``[layers, slots, ...]``: the slot of a request is as many small pieces as there are layers, 0.75 MiB each (NemoChonk 95B), on pages shared with seven other slots. Nobody can give the slot
of one request back, or back another one, without the other seven. Here the slot comes first and the layer second: one mapping holds a whole slot (28 MiB; 422B: 58), another one the row of a request in the check of
drafted tokens (104 MiB; 422B: 216). The tensors everybody works with keep their shape ``[layers, slots, ...]``, only the distances in them are others; the kernels take those as they are.

This module is the geometry (:class:`Entry`) and the pages of the check's rows (:class:`Rows`; :class:`SeatRows` for Qwen3.8-Flash-Next, whose requests keep theirs and whose seats are FORMHP-SEATS'). The slots' pages are FORMHP-STATECACHE's (formhp_statecache.born_slots: those of a running request on the card, every other state in host
RAM), who decides how many there are is formhp_seat_pages.

Fremdprojekte: the page-major layouts of this repository (mem_cache/layout/page_major.py, one entry a slot, without room up to a page and without the check's rows); Basalt (MIT): a session's state is one buffer of its own."""
from __future__ import annotations

import logging
import math
import os
import threading
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

MARK = "FORMHP-ONE-PIECE"
#: 0 = the layers first, every seat's pages for good, as before
ENV = "FLLIPER_FORMHP_ONE_PIECE"
MIB = 1 << 20
#: every tensor of an entry begins on such a boundary
ALIGN = 256
FIELD = "row"


def on(env: Optional[Mapping[str, str]] = None) -> bool:
    env = os.environ if env is None else env
    return str(env.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def _up(n: int, to: int) -> int:
    return -(-int(n) // int(to)) * int(to)


class Entry:
    """What one slot (or one row of the check) holds: ``parts`` = (name, shape in one layer, dtype) in the order they lie, each with all its ``layers`` behind one another; rounded up to whole ``granule`` s."""

    def __init__(self, layers: int, parts: Sequence[Tuple[str, Sequence[int], torch.dtype]], granule: int):
        self.layers, self.parts, at = int(layers), {}, 0
        for name, shape, dtype in parts:
            shape = tuple(int(x) for x in shape)
            self.parts[name] = (at, shape, dtype)
            at = _up(at + self.layers * math.prod(shape) * dtype.itemsize, ALIGN)
        self.used, self.bytes = at, _up(at, granule)

    def layer_bytes(self, name: str) -> int:
        _at, shape, dtype = self.parts[name]
        return math.prod(shape) * dtype.itemsize

    def view(self, raw: torch.Tensor, n: int, name: str) -> torch.Tensor:
        """``[layers, n, *shape]`` of the ``n`` entries that lie in ``raw`` (bytes)."""
        at, shape, dtype = self.parts[name]
        size = dtype.itemsize
        if self.bytes % size or raw.numel() < int(n) * self.bytes:
            raise ValueError(f"{MARK}: {n} entries of {self.bytes} B do not lie in {raw.numel()} B of {dtype}")
        inner: List[int] = []
        for k in range(len(shape)):
            inner.append(math.prod(shape[k + 1:]))
        t = raw.reshape(-1).view(dtype)
        return t.as_strided((self.layers, int(n), *shape), (math.prod(shape), self.bytes // size, *inner), t.storage_offset() + at // size)


def slot_entry(layers: int, ssm: Sequence[int], ssm_dtype: torch.dtype, conv: Sequence[Sequence[int]], conv_dtype: torch.dtype, granule: int) -> Entry:
    """A slot: the recurrent state first (the pool's address is the address of its first slot), then the convolutions' last inputs."""
    return Entry(layers, [("ssm", ssm, ssm_dtype)] + [(f"conv{i}", c, conv_dtype) for i, c in enumerate(conv)], granule)


def row_entry(layers: int, steps: int, ssm: Sequence[int], ssm_dtype: torch.dtype, conv: Sequence[Sequence[int]], conv_dtype: torch.dtype, granule: int) -> Entry:
    """A row of the check of ``steps`` tokens: the state behind each of them, and the convolutions' inputs, whose windows overlap (``[dim, steps + window - 1]``, mem_cache/memory_pool)."""
    return Entry(layers, [("ssm", (int(steps), *ssm), ssm_dtype)] + [(f"conv{i}", (d, int(steps) + int(w) - 1), conv_dtype) for i, (d, w) in enumerate(conv)], granule)


#: what a row holds that keeps the updates and not the states (:func:`list_entry`), by the names of the pool's own fields
LISTS = ("replayssm_d", "replayssm_k", "replayssm_g", "replayssm_rawv", "replayssm_rawk")


def list_entry(layers: int, steps: int, ring: int, ssm: Sequence[int], key_heads: int, conv: Sequence[Sequence[int]], conv_dtype: torch.dtype, granule: int) -> Entry:
    """A row of a check that keeps no states: of every head the last ``ring`` updates and keys, their decays, what the first two lost in rounding (ReplaySSM: Qwen3.8), and the convolutions' inputs as in :func:`row_entry`."""
    hv, v, k = (int(x) for x in ssm)
    update, key = (hv, int(ring), v), (int(key_heads), int(ring), k)
    parts = [(LISTS[0], update, conv_dtype), (LISTS[1], key, conv_dtype), (LISTS[2], (hv, int(ring)), torch.float32)]
    if conv_dtype != torch.float32:
        parts += [(LISTS[3], update, conv_dtype), (LISTS[4], key, conv_dtype)]
    return Entry(layers, parts + [(f"conv{i}", (d, int(steps) + int(w) - 1), conv_dtype) for i, (d, w) in enumerate(conv)], granule)


def entries_of(params: Any, steps: int, granule: int, ring: int = 0) -> Tuple[Entry, Optional[Entry]]:
    """(a slot, a row or None where nothing is drafted) of a pool with these ``BaseLinearStateParams``. ``ring`` > 0: the check keeps so many updates of a head and no states."""
    s, d, n = params.shape, params.dtype, len(list(params.layers))
    of = (tuple(s.temporal), d.temporal, [tuple(c) for c in s.conv], d.conv, int(granule))
    if int(steps or 0) <= 0:
        return slot_entry(n, *of), None
    if int(ring or 0) > 0:
        return slot_entry(n, *of), list_entry(n, int(steps), int(ring), s.temporal, int(getattr(s, "num_k_heads_per_tp", s.temporal[0])), of[2], d.conv, int(granule))
    return slot_entry(n, *of), row_entry(n, int(steps), *of)


class Rows:
    """The rows of the check, ``n`` of ``entry``, on one reservation: the pages of the first ``mapped`` rows stand. A round of b requests works in the first b rows, whoever they are."""

    def __init__(self, vf: Any, entry: Entry, n: int):
        self.vf, self.entry, self.n, self.mapped = vf, entry, int(n), 0
        self.raw = vf.tensor(FIELD, 0, (self.n * entry.bytes,), torch.uint8, fill=None)
        self._lock = threading.Lock()

    @property
    def row_bytes(self) -> int:
        return self.entry.bytes

    def set_mapped(self, rows: int, fence: Any = None) -> int:
        """Pages for exactly the first ``rows`` rows; a page is zero when this returns. ``fence``: behind everything that worked in the rows that go. Any thread. Raises when the card has no room (nothing changed then)."""
        rows = max(0, min(int(rows), self.n))
        with self._lock:
            b = self.entry.bytes
            if rows > self.mapped:
                self.vf.claim_many([(FIELD, k * b, (k + 1) * b) for k in range(self.mapped, rows)])
            elif rows < self.mapped:
                self.vf.release_many([(FIELD, k * b, (k + 1) * b) for k in range(rows, self.mapped)], fence)
            self.mapped = rows
        return rows

    def device_bytes(self) -> int:
        return int(self.vf.committed_bytes())


class SeatRows:
    """The rows of a check that a request keeps from one round to the next (its lists of updates): ``n`` of ``entry``, row 0 is nobody's, a request's is the one of its place in the request pool. They lie on the table the seats'
    K/V ring grows on (formhp_seats.PrefixArena, a mapping a row) and their pages follow the seats there: all of them stand for the recordings of the start, then those of the seats that are open."""

    def __init__(self, entry: Entry, n: int, device: Any, **kw: Any):
        from flliper.srt.formhp_seats import PrefixArena

        self.entry, self.n = entry, int(n)
        self.arena = PrefixArena(self.n, entry.bytes, device, chunk_rows=1, **kw)

    @property
    def row_bytes(self) -> int:
        return self.entry.bytes

    @property
    def mapped(self) -> int:
        return self.arena.mapped_rows()

    def set_mapped(self, rows: int, zero: Any = None) -> int:
        """Pages for exactly the first ``rows`` rows, the new ones through ``zero(ptr, nbytes)``. The caller has waited for everybody who worked in the rows that go. -> bytes added (< 0: given back)."""
        rows = max(0, min(int(rows), self.n))
        return self.arena.map_to(rows, zero) if rows >= self.mapped else -self.arena.unmap_to(rows)

    def device_bytes(self) -> int:
        return sum(self.arena.mapped) * self.arena.chunk_bytes


#: this process's rows (the host's; there is one pool)
_ROWS: Dict[str, Any] = {"rows": None}


def rows() -> Optional[Rows]:
    return _ROWS["rows"]


def rows_device_bytes() -> int:
    """What the check's rows take on the card outside torch: the state post has them booked, the ledger's measured rest leaves them out."""
    r = rows()
    return 0 if r is None else r.device_bytes()


def born_rows(entry: Entry, n: int, seats: int, device: Any, **kw: Any) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """(the states behind each token ``[layers, n, steps, ...]``, the convolutions' inputs ``[layers, n, dim, steps + window - 1]``) with the pages of the first ``seats`` rows, all zero. ``kw`` reaches ``open_fields`` (tests)."""
    from flliper.srt.layers.moe import formhp_arena_vmm as _av

    vf, why = _av.open_fields(torch.device(device), {FIELD: int(n) * entry.bytes}, logger.info, **{"demand": True, **kw})
    if vf is None:
        raise RuntimeError(f"{MARK}: no reservation for the rows of the check ({why}) -- {ENV}=0 starts with the old pool")
    r = Rows(vf, entry, n)
    r.set_mapped(seats)
    _ROWS["rows"] = r
    logger.info("%s rows of the check: %d of %.0f MiB each (%d layers in one piece), the first %d with pages", MARK, n, entry.bytes / MIB, entry.layers, r.mapped)
    return entry.view(r.raw, n, "ssm"), [entry.view(r.raw, n, k) for k in entry.parts if k != "ssm"]


def born_seat_rows(entry: Entry, n: int, device: Any, **kw: Any) -> Dict[str, torch.Tensor]:
    """``{part: [layers, n, ...]}`` of :class:`SeatRows`, every row with its pages, all zero. ``kw`` reaches the table (tests)."""
    r = _ROWS["rows"] = SeatRows(entry, n, device, **kw)
    logger.info("%s rows of the check: %d of %.0f MiB each (%d layers in one piece; %.2f MiB used), row 0 is nobody's; their pages follow the seats", MARK, n, entry.bytes / MIB, entry.layers, entry.used / MIB)
    return {k: entry.view(r.arena.t, n, k) for k in entry.parts}


def rows_standing() -> Optional[int]:
    """How many rows of the check, from the first on, have pages, where those follow the seats (:class:`SeatRows`); a job of the mapping thread is awaited first. None = every row can be written (no such rows, or a page stands in for
    those without)."""
    r = _ROWS["rows"]
    if not isinstance(r, SeatRows):
        return None
    from flliper.srt.formhp_seats import pages_settled

    pages_settled()
    return r.mapped


def reset_for_tests() -> None:
    _ROWS["rows"] = None
