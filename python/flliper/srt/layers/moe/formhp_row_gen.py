# SPDX-License-Identifier: Apache-2.0
"""formhp-rmcp3-1104 (P-e H2 v3): the CPU row GENERATION -- an integer that changes whenever a CPU-tier row's bytes or scales are
(being) rewritten, so a cache that keys on it can never serve the convert of a previous occupant.

Why (r-h2h3-review-1104, H2 v1 NEIN): a CPU row is an ADDRESS, not an expert -- a swap commit, the LIVE-CORRUPT re-fill, the flip's
adoption and the room-RAM-copy adoption rewrite it IN PLACE with another expert, often with equal scales (GGUF / INT4 carry none).
H2 v2 added the row's ``_written_at`` plus a content probe; the probe costs 0.59 ms per expert on the scheduler thread (7200 values
through ``tolist``). The probe is gone: the generation alone is the key, so it must be stamped by EVERY write path.

Protocol (one attribute, ``_row_gen`` on the row object):
  * ``busy(row)``  -- a write WINDOW opens (``HostSwapStore._row_seq_move`` parity 1, the reserve release): gen = ``BUSY`` (-1).
    A reader that sees a non-positive generation does not use the cache (bytes may be mid-write / undefined).
  * ``stamp(row)`` -- a complete expert (bytes AND scales) is in the row (``HostSwapStore._row_written``, the foreign-store
    fallbacks ``mark_row_written``): gen = a NEW positive number from ONE process-wide counter, never reused, never repeated across
    rows. Equal generation of the same row object therefore means: no write window opened and no complete write landed since.
  * a row with no ``_row_gen`` at all (a peer's view of the shared file, a foreign store, a test row) has generation 0 = unknown:
    not cacheable. The peers see the host's bytes through shared memory and no generation travels with them.

``gen(row)`` is read at COPY time by the cold stream (``GpuStreamColdWave._copy_wave``) and compared at CONVERT time: a row that
moved in between is not cached (the DMA may have read either generation).
"""

from __future__ import annotations

import threading
from typing import Any

#: generation of a row whose write window is open / whose content is undefined (a released reserve row)
BUSY = -1
ATTR = "_row_gen"

_LOCK = threading.Lock()
_NEXT = [0]


def _new() -> int:
    with _LOCK:  # one counter for the whole process; a lock, not itertools.count: free-threaded builds
        _NEXT[0] += 1
        return _NEXT[0]


def stamp(row: Any) -> int:
    """A complete expert is in ``row``: a fresh positive generation. Never raises (a row type without attributes is no cache key)."""
    g = _new()
    try:
        setattr(row, ATTR, g)
    except Exception:  # noqa: BLE001
        return 0
    return g


def busy(row: Any) -> None:
    """A write window of ``row`` opens (or its content is dropped): no cache may use it until the next :func:`stamp`."""
    try:
        setattr(row, ATTR, BUSY)
    except Exception:  # noqa: BLE001
        pass


def gen(row: Any) -> int:
    """The generation, 0 = unknown, ``BUSY`` = being written; usable only when > 0."""
    g = getattr(row, ATTR, 0)
    return g if isinstance(g, int) and not isinstance(g, bool) else 0
