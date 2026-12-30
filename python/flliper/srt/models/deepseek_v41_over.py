# SPDX-License-Identifier: Apache-2.0
"""A prompt's table rows on their way from the host to its card, while the card's experts come (DeepSeek-V4.1: the Engram blocks' rows, the embedding's).

WHY. They went over by ``Tensor.to`` out of ordinary memory: the driver takes them through a buffer of its own, and the host stands until the card has come to that place and has them. In a pipeline of all cards block 1 took 125 ms
a piece of 10 251 tokens and block 14 took 99, and a piece of 32 503 tokens was through block 14 in 74: most of it is no work that grows with the piece. And a host that has stood is no longer ahead of its card: what it launches
next, some 100 products a block, comes one by one.

WHAT IT DOES. The bytes go into page-locked memory (:data:`BYTES`, a ring, one memcpy of this thread) and a kernel on the card reads them there, in the stream that computes, as a round's gate does it (deepseek_v41_step.Gate): no copy
that has to wait its turn behind the experts' copies, and nobody stands. The card has the memory when it had it before, not sooner. Only where the ring is full of rows the card has not read yet the host waits for the oldest.

WHAT IT SAYS. :attr:`Over.count`; the pipeline's line about the Engram rows tells for how long its host stood until the rows had been read, and until they were on their way (``deepseek_v41_rows.Rows.close``).

Where the embedding stands in page-locked memory as a whole (a start with the experts of a GGUF set), the card reads it there and only the Engram rows come this way.

Third-party projects: none; ``formhp_kvstream.alloc_pinned``, ``formhp_zc.mapped_view`` and ``formhp_landing.moved`` are this one's.

``FLLIPER_DS41_ROWS_OVER=0`` (the ring is made at the start; also in the switch file, for the next piece) = ``Tensor.to``, as before."""

from __future__ import annotations

import collections
import logging
import os
import threading
import time
from typing import Any, Deque, Dict, Optional, Tuple

import torch

from flliper.srt.layers.moe.formhp_landing import moved

logger = logging.getLogger(__name__)
MARK, ENV = "DS41-ROWS-OVER", "FLLIPER_DS41_ROWS_OVER"
#: the ring: the rows of 20 000 tokens for one block even if no gram came twice; what a launch reads at the most, and where its bytes begin
BYTES, PART, ALIGN = 128 << 20, 16 << 20, 256


def on() -> bool:
    return os.environ.get(ENV, "1").strip().lower() not in ("0", "false", "off", "no")


class Over:
    def __init__(self, device: Any, nbytes: int = BYTES, part: int = PART):
        self.device, self.n, self.part = torch.device(device), int(nbytes) // ALIGN * ALIGN, int(part) // ALIGN * ALIGN
        if not 0 < self.part <= self.n:
            raise ValueError(f"{MARK}: launches of {part} bytes out of a ring of {nbytes}")
        if self.device.type == "cuda":
            from flliper.srt.formhp_kvstream import alloc_pinned
            from flliper.srt.layers.moe.formhp_zc import mapped_view

            self.host, at = alloc_pinned((self.n,))
            self.card = mapped_view(at, (self.n,), (1,), self.device)
        else:
            self.host = self.card = torch.empty(self.n, dtype=torch.uint8)
        #: the next place; what the card has not been seen to have read: (from, to, the event behind the launch), the oldest first
        self.at, self.out = 0, collections.deque()           # type: int, Deque[Tuple[int, int, Any]]
        self.lock = threading.Lock()
        #: bytes that went over; ms the host stood because the ring was full
        self.count: Dict[str, float] = {"bytes": 0, "full ms": 0.0}

    def _launch(self, a: int, out: torch.Tensor) -> None:
        """A kernel over the bits (``copy_`` would be a copy again): it reads the ring from ``a`` on."""
        torch.add(self.card[a: a + int(out.numel())].view(torch.int64), 0, out=out.view(torch.int64))

    def _event(self) -> Any:
        if self.device.type != "cuda":
            return None
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream(self.device))
        return ev

    def _place(self, k: int) -> int:
        """``k`` bytes one behind the other that nobody reads any more."""
        a = self.at if self.at + k <= self.n else 0
        while any(b < a + k and a < e for b, e, _ev in self.out):
            _b, _e, ev = self.out.popleft()
            if ev is not None and not ev.query():
                t0 = time.perf_counter()
                ev.synchronize()
                self.count["full ms"] += 1e3 * (time.perf_counter() - t0)
        self.at = a + k
        return a

    def __call__(self, t: torch.Tensor) -> torch.Tensor:
        """``t`` on the card, as ``t.to(device)`` gives it, for whoever computes in the current stream from here on. ``t`` may go, or change, as soon as this comes back."""
        raw = t.contiguous().view(-1).view(torch.uint8)
        n = int(raw.numel())
        out = torch.empty(-(-n // 8) * 8, dtype=torch.uint8, device=self.device)
        with self.lock:
            for x in range(0, n, self.part):
                k = min(self.part, n - x)
                whole = -(-k // 8) * 8                       # (eight bytes a value; the last ones may be anybody's)
                a = self._place(-(-k // ALIGN) * ALIGN)
                moved(self.host.data_ptr() + a, raw.data_ptr() + x, k)                         # (by this thread and no other: ``copy_`` would wake torch's, on the cores of the experts that are computed in RAM)
                self._launch(a, out[x: x + whole])
                self.out.append((a, a + k, self._event()))
            self.count["bytes"] += n
        return out[:n].view(t.dtype).view(t.shape)


    def right(self) -> bool:
        """Does the card read what the host writes? Some rows at the ring's end and its beginning, compared; the host waits for them. (At the start: other bytes would be an answer that is wrong, and no error.)"""
        n, was = min(self.part, (1 << 20) + 24), self.at
        t, last = torch.arange(n // 8, dtype=torch.int64) * 0x9E3779B97F4A7C1, self.n - -(-n // ALIGN) * ALIGN
        ok = True
        for i, at in enumerate((last, 0, last, 0)):          # (each place twice: the second time other bytes stand where the card has read before)
            self.at = at
            ok = torch.equal(self(t + i).cpu(), t + i) and ok
        self.at, self.count = was, {"bytes": 0, "full ms": 0.0}
        return ok


def of(device: Any) -> Optional[Over]:
    """The ring for the host's card, made at the start; None = the rows go over as before."""
    if not on():
        return None
    try:
        t0 = time.perf_counter()
        over = Over(device)
        if not over.right():
            raise RuntimeError("the card has read other bytes there than the host has written")
        logger.info("%s a prompt's table rows go to the card through %d MiB of page-locked memory, read there by a kernel (%.0f ms to make; %s=0: by Tensor.to)", MARK, over.n >> 20, 1e3 * (time.perf_counter() - t0), ENV)
        return over
    except Exception as exc:  # noqa: BLE001 -- said; the plain way is slower, not wrong
        from flliper.srt.formhp_registered import refused

        logger.warning("%s no page-locked memory for a prompt's table rows (%s: %s)", MARK, type(exc).__name__, str(exc)[:200])
        refused("a prompt's table rows", BYTES, 2, "they go over by Tensor.to, the host stands meanwhile")
        return None


def send(over: Optional[Over], t: torch.Tensor, device: Any) -> torch.Tensor:
    """``t.to(device)``, through ``over`` where there is one for this card."""
    to = torch.device(device)
    mine = over is not None and to.type == over.device.type and (None in (to.index, over.device.index) or to.index == over.device.index)
    return over(t) if mine and on() and t.numel() and t.device.type == "cpu" else t.to(device)              # (what stands on a card has no address this thread may read)
