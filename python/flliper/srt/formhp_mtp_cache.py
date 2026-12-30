# SPDX-License-Identifier: Apache-2.0
"""nemochonk-422b-1225 (FORMHP-MTP-CACHE: a part of the MTP head's experts, the room to the target's): the head keeps ``FLLIPER_ML5_MTP_KEEP`` of its experts on the card and follows the text.

Counted: the most used 256 of 512 took 88 - 96 % of the uses, but WHICH ones depends on the text. So: every pass adds its rows' experts to a table on the card (the router asks for the absent
ones too); behind a prompt pass the table is read without waiting, and up to :data:`SWAP` of the least used experts make room for the most wanted absent ones, read from the head's file by a thread.
An absent expert adds nothing to a row. The target checks every token, so a missing expert, or a swap beside a running round, costs acceptance and never a token. The ranking is kept in
``formhp-mtp-use.json`` (512 numbers) for the next start. Never raises into a pass: a fault stops the swapping, the experts on the card stay."""
from __future__ import annotations

import json
import logging
import os
import queue
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)
MARK, KEEP_ENV, FILE_ENV = "FORMHP-MTP-CACHE", "FLLIPER_ML5_MTP_KEEP", "FLLIPER_ML5_MTP_USE_FILE"
FILE_DEFAULT = "/var/lib/htsglang/evidence/formhp-mtp-use.json"
SWAP = 16                       #: experts a prompt pass exchanges at most (16 x 4.6 MB)
MARGIN = 1.25                   #: an absent expert must be wanted this much more than the one that goes
DECODE_ROWS, DECODE_WEIGHT = 8, 8   #: rows of a decode round propose the tokens; prompt rows outnumber them by far
FULL_USES = 20000.0             #: uses a look needs to count fully in the running ranking
NEW_SHARE = 0.3
SAVE_S = 60.0


def keep_of(have: int) -> int:
    """How many of a file's ``have`` experts stay on the card (0 / unset / too many = all; never fewer than 16)."""
    try:
        n = int(os.environ.get(KEEP_ENV, "") or 0)
    except ValueError:
        n = 0
    return int(have) if n <= 0 or n >= int(have) else max(16, n)


def _use_file() -> str:
    return str(os.environ.get(FILE_ENV, "") or FILE_DEFAULT)


def saved_ranking(experts: int, path: Optional[str] = None) -> Optional[List[float]]:
    try:
        with open(path or _use_file()) as fh:
            v = [float(x) for x in json.load(fh)["use"]]
        return v if len(v) == int(experts) and all(0.0 <= x < float("inf") for x in v) and sum(v) > 0 else None
    except Exception:  # noqa: BLE001 -- none yet
        return None


def choose(have: Sequence[int], keep: int, use: Optional[Sequence[float]]) -> List[int]:
    """The experts that start on the card: the most used ones of the last run; without a ranking spread evenly."""
    have = list(have)
    if keep >= len(have):
        return have
    if use is None:
        return [have[i * len(have) // keep] for i in range(keep)]
    return sorted(sorted(have, key=lambda e: -use[e])[:keep])


def plan(use: Sequence[float], owner: Sequence[int], have: Sequence[int], limit: int = SWAP) -> List[Tuple[int, int]]:
    """-> [(slot, expert that comes)]: the most wanted absent experts against the least used on the card."""
    on = set(owner)
    out = sorted((e for e in have if e not in on), key=lambda e: -use[e])[:limit]
    low = sorted(range(len(owner)), key=lambda s: use[owner[s]])[:limit]
    return [(s, e) for s, e in zip(low, out) if use[e] > 0 and use[e] > MARGIN * use[owner[s]]]


def on_host(t: torch.Tensor, pinned: bool) -> torch.Tensor:
    """A copy of ``t`` for the way onto the card. The page-lock goes through the capture gate: the reader thread locked memory beside the main thread's graph recording, the recording was
    invalid ("operation failed due to a previous error during capture") and the start failed."""
    if not pinned:
        return t.clone()
    from flliper.srt.formhp_capture_gate import gated_pin

    out = gated_pin(torch.empty, tuple(t.shape), dtype=t.dtype, what="FORMHP-MTP-CACHE read")
    out.copy_(t)
    return out


class MtpCache:
    """``read(expert)`` -> its tensors on the CPU; ``write(slot, tensors)`` puts them into the block; ``slot`` [E] = the table the pass reads (-1 = absent)."""

    def __init__(self, experts: int, owner: Sequence[int], have: Sequence[int], slot: torch.Tensor, read: Callable[[int], Any], write: Callable[[int, Any], None], use: Optional[Sequence[float]] = None,
                 path: Optional[str] = None):
        self.slot, self.owner, self.have, self.read, self.write = slot, [int(e) for e in owner], [int(e) for e in have], read, write
        dev = slot.device
        self.count = torch.zeros(int(experts), dtype=torch.int64, device=dev)
        self.one = torch.ones((), dtype=torch.int64, device=dev)
        self.eight = torch.full((), DECODE_WEIGHT, dtype=torch.int64, device=dev)
        self.host = torch.zeros(int(experts), dtype=torch.int64, pin_memory=dev.type == "cuda")
        self.seen = torch.zeros(int(experts), dtype=torch.int64)
        s = sum(use) if use is not None else 0.0
        self.use: List[float] = [x / s for x in use] if s else [0.0] * int(experts)
        self.path = path or _use_file()
        self.event: Any = None
        self.looking, self.busy, self.dead = False, False, False
        self.ready: "queue.Queue[Any]" = queue.Queue()
        self.jobs: "queue.Queue[Any]" = queue.Queue()
        self.stats: Dict[str, float] = {"swaps": 0, "looks": 0, "hit": 0.0}
        self.saved_t = time.monotonic()
        threading.Thread(target=self._reader, name="formhp-mtp-cache", daemon=True).start()

    def routed(self, ids: torch.Tensor) -> None:
        """In every pass of the head, captured ones too: one add on the card."""
        i = ids.reshape(-1).long()
        self.count.scatter_add_(0, i, (self.eight if int(ids.shape[0]) <= DECODE_ROWS else self.one).expand(i.shape[0]))

    def _reader(self) -> None:
        while True:
            kind, what = self.jobs.get()
            try:
                if kind == "save":
                    tmp = f"{self.path}.{os.getpid()}.tmp"
                    with open(tmp, "w") as fh:
                        json.dump({"use": what}, fh)
                    os.replace(tmp, self.path)
                else:
                    self.ready.put([(s, e, self.read(e)) for s, e in what])
            except Exception as exc:  # noqa: BLE001
                if kind == "save":
                    logger.warning("%s ranking not saved: %s: %s", MARK, type(exc).__name__, str(exc)[:160])
                else:
                    self.dead = True
                    logger.warning("%s swapping off, the %d experts on the card stay: %s: %s", MARK, len(self.owner), type(exc).__name__, str(exc)[:160])

    def turn(self) -> int:
        """Behind a prompt pass, on the thread that runs it: what was read goes onto the card, a finished look is judged, the next one starts. Waits for nothing. -> experts exchanged."""
        if self.dead:
            return 0
        try:
            n = self._put()
            if self.looking and (self.event is None or self.event.query()):
                self.looking = False
                self._judge()
            if not self.looking and not self.busy:
                self.host.copy_(self.count, non_blocking=True)
                if self.count.device.type == "cuda":
                    self.event = torch.cuda.Event()
                    self.event.record()
                self.looking = True
            return n
        except Exception as exc:  # noqa: BLE001
            self.dead = True
            logger.warning("%s swapping off, the %d experts on the card stay: %s: %s", MARK, len(self.owner), type(exc).__name__, str(exc)[:160])
            return 0

    def _put(self) -> int:
        try:
            got = self.ready.get_nowait()
        except queue.Empty:
            return 0
        out = torch.tensor([self.owner[s] for s, _e, _t in got], dtype=torch.int64, device=self.slot.device)
        self.slot[out] = -1
        for s, _e, t in got:
            self.write(s, t)
        self.slot[torch.tensor([e for _s, e, _t in got], dtype=torch.int64, device=self.slot.device)] = torch.tensor([s for s, _e, _t in got], dtype=self.slot.dtype, device=self.slot.device)
        for s, e, _t in got:
            self.owner[s] = e
        self.busy = False
        self.stats["swaps"] += len(got)
        return len(got)

    def _judge(self) -> None:
        now = self.host.clone()
        new = (now - self.seen).tolist()
        self.seen = now
        n = float(sum(new))
        if n <= 0:
            return
        on = set(self.owner)
        self.stats["looks"] += 1
        self.stats["hit"] = 100.0 * sum(x for e, x in enumerate(new) if e in on) / n
        a = NEW_SHARE * min(1.0, n / FULL_USES) if any(self.use) else 1.0
        self.use = [(1 - a) * u + a * x / n for u, x in zip(self.use, new)]
        want = plan(self.use, self.owner, self.have)
        if want:
            self.busy = True
            self.jobs.put(("read", want))
        k = int(self.stats["looks"])
        if k <= 4 or k % 32 == 0:
            logger.info("%s look %d: %.1f %% of %d uses found their expert among the %d on the card; %d exchanged so far, %d on their way", MARK, k, self.stats["hit"], int(n), len(self.owner),
                        int(self.stats["swaps"]), len(want))
        if time.monotonic() - self.saved_t >= SAVE_S:
            self.saved_t = time.monotonic()
            self.jobs.put(("save", list(self.use)))
