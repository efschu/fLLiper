# SPDX-License-Identifier: Apache-2.0
"""v100-1225 (FORMHP-V100-BYTES): the bytes in a V100's rows are its experts' own, looked at on the card itself.

The host's audit of the live experts (formhp_live_audit) reads a row of the 5090 or of a 3080 back and holds it against host storage. A V100's rows have a form of their own and the host reads no such row: every one
of them was counted "skipped". The minute's look (formhp_v100_copies) holds tables against tables; a row with a wrong byte in it is in order there. So the card looks itself:
one home at a time goes back over its own link into host memory and is compared, field by field, with the expert's record -- the form file's where the card has one, else the checkpoint's where a row IS the
checkpoint's bytes (EXL3). A form without either is not looked at, and says so once.

  WHO       every other time whoever came with the last records, the newest first; else round through all homes of the card.
  HOW OFTEN every home once in ``FLLIPER_FORMHP_V100_BYTES_S`` seconds (7200, as the host's audit does it for a partner card; 0 = none). In the switch file, too: 60 = the whole card within a minute, for a search.
  NO RACE   a row is read while records and loads are held off (``formhp_bufswap_peer._PEER_LOCK``): nobody gives it up, writes it or takes its memory meanwhile. Only the copy holds them off, 0.2 ms behind
            sixteen lanes and 1.7 ms behind two; the record is read and compared behind it. The copy runs on a stream made by the driver: one of torch's pool may be the rounds' own, and a round armed ahead would
            hold it.
  THEN      a difference is an ERROR line -- who, which field, how many bytes, where -- and, where the card reads its missing experts again (formhp_v100_copies.mend), the expert is read again at the next round
            boundary. A record that does not fit its own check sum is no witness against a card: that is said instead."""

from __future__ import annotations

import contextlib
import logging
import os
import threading
import time
import zlib
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)
MARK = "FORMHP-V100-BYTES"
ENV, EVERY_S = "FLLIPER_FORMHP_V100_BYTES_S", 7200.0
#: the thread looks at the switch this often while nothing is due (s)
NAP_S = 1.0
LIVE = 2                                                     # (formhp_arena_1cat: FREE, LANDED, LIVE, LENT)


def every() -> float:
    """Seconds for one look at every home of the card; 0 = none."""
    try:
        return max(0.0, float(os.environ.get(ENV, "") or EVERY_S))
    except ValueError:
        return EVERY_S


def row(ing: Any, layer: int, r: int) -> Dict[str, torch.Tensor]:
    """{field: this row's part of it, on the card}."""
    fn = getattr(ing.x, "read_slot", None)                   # a card whose rows are the checkpoint's bytes (formhp_v100_experts_exl3)
    if fn is not None:
        return dict(fn(int(layer), int(r)))
    n = int(ing.X.NSH)
    return {k: v[int(r) * n:(int(r) + 1) * n] for k, v in ing.x.view(int(layer)).items()}


def record(ld: Any, layer: int, expert: int) -> Optional[Tuple[Dict[str, torch.Tensor], Callable[[], Optional[str]]]]:
    """(the expert's bytes as his row holds them, in host memory, ``why()`` = why this record is no witness (None: it is one)). None: no such record. From the file itself: the card's ring of records is the loads'."""
    form = getattr(getattr(ld.data, "io", None), "form", None)
    l, e = int(layer), int(expert)
    if form is not None:
        if not form.has(l, e):
            return None
        rec, at, fd = torch.empty(form.rec_bytes, dtype=torch.uint8), form.data_off + (l * form.E + e) * form.stride, os.open(form.path, os.O_RDONLY)
        try:
            n = os.preadv(fd, [memoryview(rec.numpy())], at)
            os.posix_fadvise(fd, at, form.rec_bytes, os.POSIX_FADV_DONTNEED)      # (the host's RAM holds experts, not files)
        finally:
            os.close(fd)

        def why() -> Optional[str]:
            got, want = zlib.crc32(rec.numpy()) & 0xFFFFFFFF, int(form.crc[l * form.E + e])
            return None if got == want else f"its record in {form.path} has check sum {got:08x}, the file names {want:08x}"

        return (form.views(rec), why) if n == form.rec_bytes else None
    fn = getattr(ld.ing, "checkpoint_row", None)
    got = fn(l, e) if fn is not None else None
    return None if got is None else (got, lambda: None)


def witness(ld: Any) -> bool:
    """Has this card records to hold its rows against?"""
    return getattr(getattr(ld.data, "io", None), "form", None) is not None or bool(getattr(ld.ing, "rows_are_records", False))


def differs(got: Mapping[str, torch.Tensor], want: Mapping[str, torch.Tensor]) -> List[Tuple[str, int, int]]:
    """(field, bytes that differ, the first of them) of every field of the record that the row holds otherwise. (-1, -1): the field is not there, or of another size."""
    out: List[Tuple[str, int, int]] = []
    for k, w in want.items():
        if k not in got or got[k].numel() * got[k].element_size() != w.numel() * w.element_size():
            out.append((k, -1, -1))
            continue
        a, b = (t.contiguous().reshape(-1).view(torch.uint8) for t in (got[k], w))
        if not torch.equal(a, b):
            at = np.flatnonzero(a.numpy() != b.numpy())
            out.append((k, int(at.size), int(at[0])))
    return out


class Look:
    """One V100's look at its rows. ``ld`` = its lane loader (formhp_bufswap_peer: ``ing``, ``data``), ``lock`` = what holds its records and loads off."""

    def __init__(self, ld: Any, lock: Any, clock: Callable[[], float] = time.monotonic):
        self.ld, self.lock, self.clock = ld, lock, clock
        self.layer, self.at, self.turn = 0, -1, False        # where the way round stands, and whose turn it is
        self.due, self.stage, self.stream = 0.0, {}, None
        self.looked, self.differ, self.rounds, self.said, self.copy_ms = 0, 0, 0, set(), 0.0
        ld.data._bytes = self

    def homes(self) -> int:
        return sum(int((st == LIVE).sum()) for st in self.ld.ing.state.values())

    def next_home(self) -> Optional[Tuple[int, int, int]]:
        """(layer, expert, row) of a home: whoever came last, or the next one of the way round."""
        ing, came = self.ld.ing, getattr(self.ld.data, "_came", None)
        self.turn = not self.turn
        while self.turn and came:
            l, e = came.pop()
            r = ing.local_of(l, e)
            if r is not None and int(ing.state[l][int(r)]) == LIVE:
                return l, e, int(r)
        ls = sorted(ing.owner)
        for k in range(len(ls) + 1):
            i = (self.layer + k) % len(ls)
            lo = self.at + 1 if k == 0 else 0
            r = np.flatnonzero((ing.state[ls[i]][lo:] == LIVE) & (ing.owner[ls[i]][lo:] >= 0))
            if r.size:
                self.rounds += int(self.layer + k >= len(ls))
                self.layer, self.at = i, lo + int(r[0])
                return ls[i], int(ing.owner[ls[i]][self.at]), self.at
        return None

    def fetch(self, parts: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """The row in host memory. The lock is held: the thread waits for the copy, nothing else."""
        if all(v.device.type != "cuda" for v in parts.values()):
            return {k: v.clone() for k, v in parts.items()}
        from flliper.srt.formhp_capture_gate import CAPTURE_GATE

        with CAPTURE_GATE.foreign("v100_bytes"):
            if self.stream is None:
                from flliper.srt.layers.moe.formhp_onecat_tier import _driver_stream

                self.stream = _driver_stream(next(iter(parts.values())).device)
            with torch.cuda.stream(self.stream):
                for k, v in parts.items():
                    s = self.stage.get(k)
                    if s is None or s.shape != v.shape or s.dtype != v.dtype:
                        from flliper.srt.formhp_pin_fallback import alloc_pinned_or_pageable

                        s = self.stage[k] = alloc_pinned_or_pageable(torch.empty, (v.shape,), {"dtype": v.dtype}, "v100_bytes.stage")
                    s.copy_(v, non_blocking=True)
            self.stream.synchronize()
        return self.stage

    def look(self) -> Optional[bool]:
        """One home. -> are its bytes its own? None: there was nobody to look at, or no record of him"""
        from flliper.srt.layers.moe.formhp_card_out import parked

        with self.lock:
            home = None if parked() else self.next_home()    # (out of the group: nobody lives here, and nobody touches the card's memory)
            if home is None:
                return None
            l, e, r = home
            t0 = time.perf_counter()
            got = self.fetch(row(self.ld.ing, l, r))
            self.copy_ms = max(self.copy_ms, (time.perf_counter() - t0) * 1e3)
        rec = record(self.ld, l, e)
        if rec is None:
            return None
        want, why = rec
        bad = differs(got, want)
        self.looked += 1
        if not bad:
            return True
        no = why()
        if no is not None:
            logger.error("%s layer %d expert %d in row %d: %s -- no word about the card", MARK, l, e, r, no)
            return None
        self.differ += 1
        logger.error("%s WRONG BYTES seat=%s: layer %d expert %d in row %d differs from its record: %s -- every sum he had a part in since he lies there was wrong", MARK, getattr(self.ld.data, "seat", "?"), l, e, r,
                     ", ".join(f"{k}: {n} bytes from byte {at} on" if n >= 0 else f"{k}: another size" for k, n, at in bad))
        with self.lock:                                      # (the next round boundary reads him again: formhp_v100_copies.at_boundary)
            self.ld.data.__dict__.setdefault("_wrong", []).append((l, e, r))
            self.ld.data._to_mend = True
        return False

    def step(self) -> float:
        """A look when one is due. -> seconds the thread may sleep"""
        s, now = every(), self.clock()
        if s <= 0:
            return NAP_S
        if now >= self.due:
            n = self.homes()
            self.look()
            self.due = max(now + s / max(1, n), self.clock()) if n else now + NAP_S
        return min(NAP_S, max(0.0, self.due - self.clock()))

    def told(self) -> str:
        """For the minute's line, and from here on anew."""
        n, d, ms = self.looked, self.differ, self.copy_ms
        self.looked, self.differ, self.copy_ms = 0, 0, 0.0
        return "" if not n and every() <= 0 else f"; the bytes of {n} homes held against their records, {d} differ ({ms:.1f} ms a row at the most, {self.rounds} times round the card)"

    def run(self) -> None:
        dev = torch.device(self.ld.ing.dev)
        with contextlib.suppress(Exception):                 # (where a thread runs is no reason to look at nothing)
            from flliper.srt.layers.moe.formhp_cpu_tier import pin_background_thread

            pin_background_thread("formhp-v100-bytes", nice=10)
        if dev.type == "cuda":
            torch.cuda.set_device(dev)
        while not getattr(self.ld, "_stop", False):
            try:
                nap = self.step()
            except Exception as exc:  # noqa: BLE001 -- named once a kind; a look that cannot be done is no error of the card
                nap, k = NAP_S, type(exc).__name__
                if k not in self.said:
                    self.said.add(k)
                    logger.warning("%s a look failed: %s: %s", MARK, k, str(exc)[:300])
            time.sleep(nap)


def start(ld: Any, lock: Any) -> Optional[Look]:
    """The lane's loader is there: its card's rows are looked at from here on, on a thread of their own."""
    if ld.data is None or torch.device(ld.ing.dev).type != "cuda":
        return None
    if not witness(ld):
        logger.info("%s seat=%s: this card's form has no record to hold its rows against, its bytes are not looked at", MARK, getattr(ld.data, "seat", "?"))
        return None
    lk = Look(ld, lock)
    threading.Thread(target=lk.run, name="formhp-v100-bytes", daemon=True).start()
    logger.info("%s seat=%s ON: every home of this card is held against its record once in %.0f s (%s, also in the switch file; 0 = none)", MARK, getattr(ld.data, "seat", "?"), every(), ENV)
    return lk
