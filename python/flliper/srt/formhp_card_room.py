# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223: what a card can REALLY still give -- one figure for everybody who takes memory beside the plan.

WHY. Is wrong by everything torch holds and cannot give:
  * a free block beside a live one stays in its segment: empty_cache returns whole free segments only, and a block serves only its own stream;
  * the free bytes of the recorded graphs' pools and of the kept pass pools belong to those pools.
On the Qwen's 5090 that was 1 600 MiB of "cache" of which 83 could go back (run 7, cbfa805182, 23.12.: "general 523 (whole 83 returnable, split 439 pinned beside live blocks) + private free 950"). A seat
pair that opened on it left 15 MiB; the boot looks at four new kernels sized their trial widths by it.

:func:`available_bytes` = the driver's free + the whole free segments of the general pool (torch gives them back by itself when a cudaMalloc fails), less what a map thread is about to lay (the experts' rows,
a seat's pages: booked, the driver's free has not dropped yet). Whoever asks takes his own margin off (the 400-MiB line and his headroom).

Who sizes a prompt's pass asks ChunkFit (it prices the same bytes one by one). ``test_formhp_card_room_1223`` finds a new "reserved - allocated" anywhere in this tree.

Fremdprojekte: torch.cuda.memory_snapshot / memory_stats (BSD-3; the figures), vLLM sizes by ``mem_get_info`` after ``empty_cache`` (Apache-2.0): right before anything is recorded, blind to pools after."""
from __future__ import annotations

from typing import Any, Callable, Optional


def _index(torch: Any, device: Any) -> int:
    if device is None:
        return int(torch.cuda.current_device())
    d = torch.device(device)
    return int(torch.cuda.current_device() if d.index is None else d.index)


def whole_free_bytes(device: Any = None, exact: bool = True) -> Optional[int]:
    """The general pool's wholly free segments on ``device``: what empty_cache returns. ``exact``: from the list of segments (2-6 ms on a full 5090; a boot look, a seat); else from torch's counters
    (~0.1 ms) less what the graphs' and the kept pass pools hold -- where this process keeps no record of those (the 3080s, the V100s) every free block beside a live one is taken off. None = unreadable."""
    try:
        import torch

        i = _index(torch, device)
        if exact:
            try:
                segs = torch.cuda.memory_snapshot(include_traces=False)
            except TypeError:                                   # a torch without the keyword
                segs = torch.cuda.memory_snapshot()
            return sum(int(s["total_size"]) for s in segs if int(s.get("device", i)) == i and tuple(s.get("segment_pool_id", (0, 0)) or (0, 0)) == (0, 0) and int(s.get("active_size", 0) or 0) == 0
                       and all(b.get("state") == "inactive" for b in s.get("blocks", ())))
        try:                                                    # one raw call: memory_stats flattens the whole nested dict in Python (formhp-memstat-1028)
            raw = torch._C._cuda_memoryStats(i)
            now = lambda k: int(raw[k]["all"]["current"])  # noqa: E731
            cache, split = now("reserved_bytes") - now("allocated_bytes"), now("inactive_split_bytes")
        except Exception:  # noqa: BLE001 -- a torch without the raw reader
            st = torch.cuda.memory_stats(i)
            cache, split = int(st["reserved_bytes.all.current"]) - int(st["allocated_bytes.all.current"]), int(st["inactive_split_bytes.all.current"])
        private = private_split = 0
        try:
            from flliper.srt import formhp_pfpool as pp
            from flliper.srt.planner import graph_pool_ledger as gpl

            rec = gpl.last_private_free_or_none()
            if rec is not None:
                private = int(rec) + int(pp.kept_free_bytes())
                private_split = int(gpl.last_graph_split_free_bytes()) + int(pp.kept_split_free_bytes())
        except Exception:  # noqa: BLE001 -- no record in this process
            private = private_split = 0
        return max(0, cache - private - max(0, split - private_split))
    except Exception:  # noqa: BLE001 -- unreadable: said, not guessed
        return None


def on_the_way_bytes(device: Any = None) -> int:
    """What a map thread of this process is about to take from the driver (the experts' rows, a seat's pages)."""
    try:
        import sys

        cf = sys.modules.get("flliper.srt.formhp_chunk_fit")
        if cf is None:
            return 0
        # (this tree has no seat map thread: a figure that does not exist must not take the other one with it)
        return sum(max(0, int(fn())) for fn in (getattr(cf, n, None) for n in ("ceiling_mapup_pending_bytes", "seat_map_pending_bytes")) if callable(fn))
    except Exception:  # noqa: BLE001 -- nothing known to be on its way
        return 0


def available_bytes(device: Any = None, exact: bool = True) -> Optional[int]:
    """Bytes a new allocation on ``device`` finds, whoever makes it (torch on any stream, the driver). None off a card or when the driver cannot be asked."""
    try:
        import torch

        if device is not None and torch.device(device).type != "cuda" or not torch.cuda.is_available():
            return None
        i = _index(torch, device)
        return max(0, int(torch.cuda.mem_get_info(i)[0]) + int(whole_free_bytes(i, exact) or 0) - on_the_way_bytes(i))
    except Exception:  # noqa: BLE001 -- the caller decides without a figure
        return None


class Trial:
    """The room of a boot's look at its own kernels, width by width.

    A width gives its rows back to torch's cache, and the next one finds blocks there that are too small for it and asks the driver. :func:`available_bytes` counts that cache as free, which it is for torch and for nobody else: with
    3.2 GiB of room, 1.9 of them cache of the test in front, a width that needed 1.0 more left the driver 13 MiB, and the 1 104 that were to stay free stood in the cache. So the cache goes back in front of every width, the room is
    asked anew, and a width that took more than it was reckoned at makes the next one dearer."""

    #: MiB the allocator's rounding may come to in one width (2 MiB and 20 MiB at a time)
    ROUNDING_MIB = 128

    def __init__(self, device: Any, bytes_per_row: float, stays_free: int, ask: Callable[[], int]):
        self.device, self.per_row, self.stays_free, self.ask = device, float(bytes_per_row), int(stays_free), ask
        self.reckoned = self.before = 0

    def _reserved(self) -> int:
        import torch

        return int(torch.cuda.memory_reserved(self.device)) if torch.device(self.device).type == "cuda" and torch.cuda.is_available() else 0

    def refuses(self, rows: int, beside: int = 0) -> str:
        """Why ``rows`` rows (and ``beside`` bytes that do not grow with them) are not timed; "" = there is room, and only they are in the cache from here on."""
        import torch

        if torch.device(self.device).type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.reckoned, room = int(int(rows) * self.per_row) + int(beside), int(self.ask())
        if self.reckoned + self.stays_free > room:
            return f"rows={rows} not timed ({self.reckoned + self.stays_free >> 20} MiB needed, {room >> 20} there)"
        self.before = self._reserved()
        return ""

    def took(self) -> str:
        """Behind a width: what it took of the driver, for the line. More than it was reckoned at: every later one is reckoned by that."""
        got = self._reserved() - self.before
        if got <= 0:
            return ""
        if got <= self.reckoned + (self.ROUNDING_MIB << 20):
            return f" [{got >> 20} MiB]"
        self.per_row *= got / max(1, self.reckoned)
        return f" [{got >> 20} MiB, RECKONED AT {self.reckoned >> 20}]"
