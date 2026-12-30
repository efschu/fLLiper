# SPDX-License-Identifier: Apache-2.0
"""qwen-uebertrag-1223 (FORMHP-CHUNK-NEED): what a wide prompt pass takes of the host card, as THIS server measured it lately -- with the cold experts it was measured with, and handed to the next boot.

WHY (device 23.12., start 12b, 73bcc007f2). ``ChunkFit.sample`` was the worst pass of the boot, for good. The first wide pass came four seconds after the boot: priced by a 2 752-row pass scaled up
(11.2 GiB for 11 392 rows), it lent 12 GiB of expert rows, so nearly every expert of the 5090 was cold (3 738 a pass) and the pass took 5 438 MiB at 13 504 rows. The thirty fresh pools behind it took
0.27 .. 0.32 MiB a row with 1 070 .. 2 050 cold experts and 0.24 .. 0.25 with none -- but every prompt was priced, and lent for, at the first one's 0.40: 6.8 GiB instead of 5.2, 1 698 cold experts a
pass instead of 945, 4 - 5 % slower. No later pass could correct it.

WHAT A PASS TAKES is a line: rows x a + cold experts x b (the 5090 gathers and converts what it streams). So

* a pass that measured its WHOLE need (a pool of its own from the start) is remembered with its cold experts; the price is the dearest of the last :data:`KEEP` of them whose cold experts are
  comparable (at most :data:`NEAR` times the newest one's), with :data:`ALONE` on top while there are fewer than :data:`SURE` of them;
* a pass that took more than the price counts at once, whatever it was (as before);
* the dearest pass with MORE cold experts stays known: where a decision expects that many again, the price goes up to it along the line between the two;
* the last price that held goes to a small file, and the next boot of the same model, card and seats begins with it (+ :data:`SEED`) instead of a small pass scaled up.

``FLLIPER_FORMHP_CHUNK_NEED`` (default on): 0 = the worst pass of the boot, nothing from the boot before. Pure but for the file; every caller may ignore it when it raises.

Fremdprojekte: vLLM and SGLang size a prefill once, by a profiling forward or a memory fraction, and never again; nothing there prices a pass by what is streamed beside it."""
from __future__ import annotations

import collections
import json
import logging
import os
import tempfile
import threading
import time
from typing import Any, Deque, Dict, NamedTuple, Optional, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-CHUNK-NEED"
KEEP, SURE = 6, 3
#: cold experts count as comparable up to this many times the newest pass's (and always up to FEW: a handful more or less moves nothing)
NEAR, FEW = 1.5, 600
#: on top: of a price only one or two passes stand for; of the price the boot before handed over
ALONE, SEED = 1.05, 1.10
#: a pass narrower than this share of the remembered one says nothing about the wide ones (ChunkFit's SAMPLE_KEEP_FRAC)
WIDE = 0.75
#: a cold expert's bytes in a pass where only one kind of pass was measured (device: 0.5 - 0.6 MiB)
PER_COLD = 0.7 * (1 << 20)


class Point(NamedTuple):
    rows: int
    took: int
    cold: int

    @property
    def per_row(self) -> float:
        return self.took / max(1, self.rows)


#: the cold experts the host card streamed in the last prompt pass: (its rows, how many) -- written by the prefill clock at the pass's end
LAST_COLD: Dict[str, int] = {"rows": 0, "cold": 0}


def note_cold(rows: int, cold: int) -> None:
    LAST_COLD.update(rows=int(rows), cold=int(cold))


def cold_of(rows: int) -> Optional[int]:
    return int(LAST_COLD["cold"]) if int(LAST_COLD["rows"]) == int(rows) else None


def on() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_CHUNK_NEED.get())
    except Exception:  # noqa: BLE001 -- a bare unit context
        return str(os.environ.get("FLLIPER_FORMHP_CHUNK_NEED", "1")).strip().lower() not in ("0", "false", "off", "no")


class NeedMemory:
    def __init__(self, seed: Optional[Point] = None):
        self.points: Deque[Point] = collections.deque(maxlen=KEEP)
        self.dear: Optional[Point] = None              # the dearest whole pass with more cold experts than the comparable ones
        self.now: Optional[Point] = seed
        self.seeded = seed is not None
        self.lowered = 0

    def note(self, rows: int, took: int, cold: Optional[int], whole: bool) -> Optional[Point]:
        """One measured pass. ``whole``: its pool was its own from the start, so ``took`` is all it needed; else ``took`` is a floor. -> the point the price stands on now."""
        cur, p = self.now, Point(int(rows), int(took), int(cold if cold is not None else (self.now.cold if self.now is not None else 0)))
        if p.took <= 0 or p.rows <= 0:
            return cur
        wide = cur is None or p.rows >= WIDE * cur.rows
        if whole and wide:
            self.points.append(p)
            near = self._near(p.cold)
            for q in self.points:
                if q not in near and (self.dear is None or q.per_row >= self.dear.per_row):
                    self.dear = q
            top = max(near, key=lambda q: q.per_row)
            took_ = int(top.took * (ALONE if len(near) < SURE else 1.0))
            new = Point(top.rows, took_, max(q.cold for q in near))
            if cur is None or new.per_row != cur.per_row or new.cold != cur.cold:
                if cur is not None and new.per_row < cur.per_row:
                    self.lowered += 1
                self.now, self.seeded = new, False
        elif cur is None or (wide and p.per_row > cur.per_row) or (p.rows > cur.rows and p.took > cur.took):
            self.now, self.seeded = Point(p.rows, p.took, max(p.cold, 0 if cur is None else cur.cold)), False
        return self.now

    def _near(self, cold: int):
        return [q for q in self.points if q.cold <= max(FEW, NEAR * cold)]

    def price(self, cold: Optional[int] = None) -> Optional[Tuple[int, int]]:
        """``(rows, bytes)`` as ``ChunkFit.sample``; ``cold``: how many cold experts the coming pass is expected to stream (None = as many as the passes the price stands on)."""
        cur = self.now
        if cur is None:
            return None
        more = 0 if cold is None else int(cold) - max(FEW, int(NEAR * cur.cold))
        if more <= 0:
            return cur.rows, cur.took
        each = PER_COLD
        if self.dear is not None and self.dear.cold > cur.cold:
            each = max(0.0, self.dear.per_row * cur.rows - cur.took) / (self.dear.cold - cur.cold)
        return cur.rows, int(cur.took + each * (int(cold) - cur.cold))

    def line(self) -> str:
        c, d = self.now, self.dear
        f = lambda q: "-" if q is None else f"{q.took >> 20} MiB at {q.rows} rows with {q.cold} cold experts ({q.per_row / (1 << 20):.3f} MiB/row)"  # noqa: E731
        return f"{MARK} price={f(c)} whole_passes={len(self.points)} dearest_with_more_cold={f(d)} lowered={self.lowered}{' (from the boot before)' if self.seeded else ''}"


# ------------------------------------------------------------------------------------------------------------------------------- from boot to boot
_WRITE = threading.Lock()


def store_path() -> str:
    base = str(os.environ.get("FLLIPER_PDFLIP_EVIDENCE_DIR", "") or "").strip() or tempfile.gettempdir()
    return os.path.join(base, "formhp-chunk-need.json")


def load_seed(key: Optional[str], path: Optional[str] = None) -> Optional[Point]:
    """What the last boot of this model, card and seats paid for a wide pass, with :data:`SEED` on top."""
    if not key:
        return None
    try:
        with open(path or store_path(), "rb") as fh:
            e = json.load(fh).get(key)
        p = Point(int(e["rows"]), int(int(e["took"]) * SEED), int(e["cold"]))
        return p if p.rows >= 1024 and p.took > 0 and p.cold >= 0 else None
    except Exception:  # noqa: BLE001 -- no file, another format: no seed
        return None


def save(key: Optional[str], p: Point, path: Optional[str] = None, wait: bool = False) -> None:
    """On a thread of its own: the scheduler does not wait for a disk."""
    if not key:
        return

    def write() -> None:
        dst = path or store_path()
        with _WRITE:
            try:
                try:
                    with open(dst, "rb") as fh:
                        data = json.load(fh)
                except (OSError, ValueError):
                    data = {}
                data = data if isinstance(data, dict) else {}
                data[key] = {"rows": p.rows, "took": p.took, "cold": p.cold, "t": int(time.time())}
                fd, tmp = tempfile.mkstemp(prefix=".formhp-chunk-need-", dir=os.path.dirname(dst) or ".")
                with os.fdopen(fd, "w") as fh:
                    json.dump(data, fh)
                os.replace(tmp, dst)
            except OSError as exc:
                logger.warning("%s: %s not written: %s", MARK, dst, exc)

    t = threading.Thread(target=write, name="formhp-chunk-need", daemon=True)
    t.start()
    if wait:
        t.join()
