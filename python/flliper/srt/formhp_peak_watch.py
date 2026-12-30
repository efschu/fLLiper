# SPDX-License-Identifier: Apache-2.0
"""A caching-allocator peak that survives every other component's ``reset_peak_memory_stats`` (formhp-oomab2-1027).

Finding (formb81, boot_..._bd65fa8266_1027_071702.D.log): the first 16384-row prefill chunk peaked at 40490 MiB allocated
(PDFLIP-GRAPH-POOL line 8247 ``peak_mib=40490``, [vram-peak] line 8248 "allocator peak since pools 39.54 GiB"), but
FORMHP-CHUNK-FIT booked it as "measured 2438 MiB at 16384 rows" (line 8257): ``max_memory_reserved() - allocated at the
decision`` read AFTER PDFLIP-VRAM-PEAK had re-based the global counter at the chunk's end (line 8250 ``window_ms=0
peak_reserved_mib=38312``; 38312 - 35874 = 2438). The torch peak counter is ONE process-wide value and at least five components
re-base it (``vram_peak_window`` at every extend start and window end, the DFlash draft KV producers mid-forward,
``forward_peak``, the census). The next 16384-row chunk was then priced at 2438 MiB on 2969 MiB of avail (line 8335) and died
(line 8341ff, "Tried to allocate 144.00 MiB ... 71.06 MiB free").

What this module does: ``open_watch(cuda)`` wraps ``cuda.reset_peak_memory_stats`` once (idempotent) so that EVERY re-base,
whoever calls it, first folds the counter's current peaks into each open watch; ``read(watch, cuda)`` is then the true peak
since the watch opened = max(folded, counter now). Cost: two counter reads per re-base while a watch is open (host-side, no
device sync), nothing otherwise.

Fremdprojekte: PyTorch offers no "peak since a mark" next to the global counter (``torch.cuda.memory_stats`` /
``reset_peak_memory_stats`` only; ``_record_memory_history`` records every allocation -- far too heavy per chunk). The same
fold-before-rebase idea is ``vram_peak_window``'s shadow (fLLiper's own, H55), which only covers its own re-bases.
"""

from __future__ import annotations

import threading
import weakref
from typing import Any, Tuple

_LOCK = threading.Lock()
_WATCHES: "weakref.WeakSet[PeakWatch]" = weakref.WeakSet()
_MARK = "_formhp_peak_watch"


class PeakWatch:
    __slots__ = ("alloc", "reserved", "open", "active", "track_active", "__weakref__")

    def __init__(self, track_active: bool = False) -> None:
        self.alloc = 0
        self.reserved = 0
        self.open = True
        #: formhp-paketr-1103 (Paket 10 instrument I1): the ``active_bytes.all.peak`` folded the same way (allocated + blocks freed but still held by a
        #: record_stream event = "pending free"); read only when a watch asks for it (one ``memory_stats`` call per re-base while such a watch is open)
        self.active = 0
        self.track_active = bool(track_active)


def _raw_peaks(cuda: Any, *args: Any, **kw: Any) -> Any:
    """formhp-smallgraph-1108 review A2: (peak allocated, peak reserved) from ONE raw stats read for the real ``torch.cuda`` -- the public
    ``max_memory_*`` readers each flatten the whole nested stats dict in Python (~92 us each, measured build machine; formhp-memstat-1028). None for a
    stand-in ``cuda`` (tests) or an unreadable counter: the public readers then."""
    import sys

    torch = sys.modules.get("torch")
    if torch is None or cuda is not getattr(torch, "cuda", None):
        return None
    try:
        dev = args[0] if args else kw.get("device")
        idx = int(torch.cuda.current_device()) if dev is None else int(torch.cuda._utils._get_device_index(dev, optional=True))
        st = torch._C._cuda_memoryStats(idx)
        return int(st["allocated_bytes"]["all"]["peak"]), int(st["reserved_bytes"]["all"]["peak"])
    except Exception:  # noqa: BLE001
        return None


def _counter(cuda: Any, *args: Any, **kw: Any) -> Tuple[int, int]:
    raw = _raw_peaks(cuda, *args, **kw)
    if raw is not None:
        return raw
    try:
        return int(cuda.max_memory_allocated(*args, **kw)), int(cuda.max_memory_reserved(*args, **kw))
    except TypeError:  # a backend without the device argument
        return int(cuda.max_memory_allocated()), int(cuda.max_memory_reserved())


def _active_peak(cuda: Any) -> int:
    """formhp-paketr-1103 I1: torch's ``active_bytes.all.peak`` (0 when unreadable)."""
    try:
        return int((cuda.memory_stats() or {}).get("active_bytes.all.peak", 0) or 0)
    except Exception:  # noqa: BLE001
        return 0


def _fold(cuda: Any, *args: Any, **kw: Any) -> None:
    with _LOCK:
        live = [w for w in _WATCHES if w.open]
    if not live:
        return
    try:
        a, r = _counter(cuda, *args, **kw)
    except Exception:  # noqa: BLE001 -- a fold never breaks the caller's re-base
        return
    act = _active_peak(cuda) if any(w.track_active for w in live) else 0
    with _LOCK:
        for w in live:
            w.alloc = max(w.alloc, a)
            w.reserved = max(w.reserved, r)
            if w.track_active:
                w.active = max(w.active, act)


def install(cuda: Any) -> bool:
    """Wrap ``cuda.reset_peak_memory_stats`` (and ``cuda.memory.reset_peak_memory_stats`` when it is the same function) so a
    re-base folds into the open watches first. Idempotent; False when there is nothing to wrap."""
    orig = getattr(cuda, "reset_peak_memory_stats", None)
    if orig is None or not callable(orig):
        return False
    if getattr(orig, _MARK, False):
        return True

    def reset_peak_memory_stats(*args: Any, **kw: Any) -> Any:
        _fold(cuda, *args, **kw)
        return orig(*args, **kw)

    setattr(reset_peak_memory_stats, _MARK, True)
    reset_peak_memory_stats.__wrapped__ = orig  # type: ignore[attr-defined]
    cuda.reset_peak_memory_stats = reset_peak_memory_stats
    mem = getattr(cuda, "memory", None)
    if mem is not None and getattr(mem, "reset_peak_memory_stats", None) is orig:
        try:
            mem.reset_peak_memory_stats = reset_peak_memory_stats
        except Exception:  # noqa: BLE001 -- the attribute route is enough
            pass
    return True


def open_watch(cuda: Any, track_active: bool = False) -> PeakWatch:
    """Re-base the counter (folding every OTHER open watch first) and open a watch from now. ``track_active`` (formhp-paketr-1103 I1): the watch also
    folds torch's active-bytes peak (:func:`read_active`)."""
    install(cuda)
    cuda.reset_peak_memory_stats()
    w = PeakWatch(track_active)
    with _LOCK:
        _WATCHES.add(w)
    return w


def read(w: PeakWatch, cuda: Any) -> Tuple[int, int]:
    """(peak allocated, peak reserved) in bytes since ``w`` opened, across every re-base in between."""
    a, r = _counter(cuda)
    return max(w.alloc, a), max(w.reserved, r)


def read_active(w: PeakWatch, cuda: Any) -> int:
    """formhp-paketr-1103 I1: the active-bytes peak since ``w`` opened, across every re-base (0 = not tracked / unreadable)."""
    if not w.track_active:
        return 0
    return max(int(w.active), _active_peak(cuda))


def close(w: PeakWatch) -> None:
    w.open = False
    with _LOCK:
        _WATCHES.discard(w)
