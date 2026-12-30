# SPDX-License-Identifier: Apache-2.0
"""FORMHP-ADAPTIVE-K row mask: which rows of the DFlash verify window touch experts (formhp-adaptk-1028).

Every Form B graph window (``FormhpGraphWindow``) owns one int8 [max_rows] mask at a FIXED address, made here at construction and baked
into the captured verify graph through the window-prep kernel (``layers/moe/formhp_window_prep.py``, ROW MASK). It is all ones at rest --
bitwise the unmasked window. The DFlash worker arms it right before the verify launch (one H2D from a pinned ring on the current stream,
the stream the replay runs on), reads the live view for its accept, and resets it to ones right after the accept (one fill per mask on the
same stream), so no other forward ever sees a masked row.

Layout: verify row ``s * block + j`` (seat s, block position j; j = 0 is the anchor) is live iff ``j < width[s]``; rows beyond
``bs * block`` (the graph bucket's padding seats) are masked -- padding rows compute garbage that nobody reads, they must not cost experts.
"""

from __future__ import annotations

import logging
from typing import List, Optional, Sequence

import torch

logger = logging.getLogger(__name__)

#: the masks of this process's graph windows (normally one: the Form B host window)
_WINDOW_MASKS: List[torch.Tensor] = []


def enabled() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_ADAPTIVE_K.get())
    except Exception:  # noqa: BLE001
        return False


def make_window_mask(max_rows: int, device) -> Optional[torch.Tensor]:
    """The window's mask (all ones), registered for the worker; None when the switch is off."""
    if not enabled() or int(max_rows) <= 0:
        return None
    t = torch.ones(int(max_rows), dtype=torch.int8, device=device)
    _WINDOW_MASKS.append(t)
    return t


def window_masks() -> List[torch.Tensor]:
    return list(_WINDOW_MASKS)


def fill_host_mask(out: torch.Tensor, widths: Sequence[int], block: int) -> None:
    """Host bytes: row s*block + j live iff j < widths[s]; every row past the seats masked."""
    out.zero_()
    view = out.numpy() if out.device.type == "cpu" else None
    b = int(block)
    for s, w in enumerate(widths):
        w = min(max(int(w), 1), b)
        if view is not None:
            view[s * b : s * b + w] = 1
        else:
            out[s * b : s * b + w] = 1


class RowMaskArm:
    """The worker's side: pinned staging ring, arm / live view / reset. Single-threaded (the scheduler thread)."""

    RING = 4

    def __init__(self, block: int, masks: Optional[List[torch.Tensor]] = None):
        self.block = int(block)
        self.masks = list(masks) if masks is not None else window_masks()
        if not self.masks:
            raise RuntimeError("no Form B graph window registered a row mask")
        self.rows = min(int(m.numel()) for m in self.masks)
        dev = self.masks[0].device
        pin = dev.type == "cuda"
        self._ring = [torch.zeros(self.rows, dtype=torch.int8, pin_memory=pin) for _ in range(self.RING)]
        self._events: List[Optional[torch.cuda.Event]] = [None] * self.RING
        self._slot = 0
        self.armed = False

    def arm(self, widths: Sequence[int], bs: int) -> bool:
        """Write the mask for this verify; True when it masks anything. Full width writes nothing (the mask is all ones at rest: the
        default path bit for bit); a narrowed window also masks every row past the seats (the bucket's padding)."""
        bs = int(bs)
        if bs * self.block > self.rows:
            return False  # a window bigger than the mask: never captured with it (the window refuses > max_rows rows)
        if all(int(w) >= self.block for w in widths):
            return False  # full width: the default path, the mask stays all ones (padding seats keep their old cost)
        slot = self._slot
        self._slot = (slot + 1) % self.RING
        ev = self._events[slot]
        if ev is not None and not ev.query():
            ev.synchronize()  # the H2D of 4 windows ago still reads this staging slot (never seen: a window waits for its predecessor)
        host = self._ring[slot]
        fill_host_mask(host, widths, self.block)
        for m in self.masks:
            m[: self.rows].copy_(host, non_blocking=True)
        if self.masks[0].is_cuda:
            e = torch.cuda.Event()
            e.record()
            self._events[slot] = e
        self.armed = True
        return True

    def live(self, bs: int) -> torch.Tensor:
        """bool [bs, block] device view of the armed mask (for the accept)."""
        return self.masks[0][: int(bs) * self.block].view(int(bs), self.block) != 0

    def reset(self, force: bool = False) -> None:
        """Back to all ones. ``force`` (§15 narrow as data): the masked accept form fills every round -- a recording of it carries the
        fill, a wide round fills ones over ones (the mask is all ones at rest)."""
        if not self.armed and not force:
            return
        for m in self.masks:
            m.fill_(1)
        self.armed = False
