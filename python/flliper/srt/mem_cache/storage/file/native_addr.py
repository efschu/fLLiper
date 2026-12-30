"""formhp-segv2-1108: the address of a Python-owned mapping, handed to native code, held as long as the native side may use it.

Befund: ``ctypes.addressof(ctypes.c_char.from_buffer(mm))`` keeps NOTHING -- the
``c_char`` export is a temporary, so ``mm.close()`` (or the last reference) unmaps the pages while the native side still holds
the integer address. arena.c / l3idx write int64 -1 (``arena_slot_gens``) and 16 x 0xFF (``l3idx_del_stems`` TOMB) through
that address; after an unmap the range can be re-mmapped as a pymalloc arena (1 MiB anonymous mmap), and such a write turns
a free block's link into 0xFFFFFFFFFFFFFFFF -- the exact value of the 230v7v freelist break.

The form here:
* :class:`NativeAddr` keeps the export (the anchor). While it lives, ``mmap.close()`` refuses (BufferError) and no GC can
  unmap: the pages stay until the owner itself dies -- and an owner inside a native call is alive (the bound method holds it).
* :func:`disarm` is the native sign-off: the owner's library handle is swapped for :class:`ReleasedLib`; every later native
  call through that owner is REFUSED with one named ``FORMHP-NATIVE-ADDR DEFECT`` line (per owner and function) and raises
  :class:`NativeAddrReleased` instead of writing into a released mapping. The mapping itself is freed at the owner's death,
  never under a running call. Zero cost on the normal path (no check per call; the swap happens once, at close).
* ``FLLIPER_FORMHP_NATIVE_ADDR_HOLD`` (Vorgabe AN): 0 = the old temporary export (A/B, bisect only).

stdlib only (this package is also imported by the L3 workers).
"""

from __future__ import annotations

import ctypes
import logging
import os
import threading
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-NATIVE-ADDR"
ENV_HOLD = "FLLIPER_FORMHP_NATIVE_ADDR_HOLD"

_lock = threading.Lock()
#: counters of this process (the ON line and the DEFECT lines read them)
STATS: Dict[str, int] = {"held": 0, "temporary": 0, "disarmed": 0, "refused": 0}
_said_on = False
_defects_named: set = set()


def hold_on() -> bool:
    raw = str(os.environ.get(ENV_HOLD, "1") or "1").strip().lower()
    return raw not in ("0", "false", "off", "no")


class NativeAddrReleased(RuntimeError):
    """A native call through an owner whose mapping was signed off (close): refused, not executed."""


class NativeAddr:
    """``addr`` of ``buf`` (a writable buffer: mmap, bytearray, ...) for native code; ``anchor`` is the held export."""

    __slots__ = ("buf", "anchor", "addr", "owner")

    def __init__(self, buf: Any, owner: str):
        self.buf = buf
        self.owner = str(owner)
        anchor = ctypes.c_char.from_buffer(buf)
        self.addr = ctypes.addressof(anchor)
        if hold_on():
            self.anchor: Optional[Any] = anchor
            key = "held"
        else:
            self.anchor = None   # switch 0: the old temporary export -- the mapping can go while the address lives
            key = "temporary"
        with _lock:
            STATS[key] += 1
        _say_on()

    def c_void_p(self) -> ctypes.c_void_p:
        return ctypes.c_void_p(self.addr)


def _say_on() -> None:
    global _said_on
    if _said_on:
        return
    _said_on = True
    logger.info("%s %s: arena/L3-index mappings handed to native code (arena.c, l3idx) keep their buffer export until the "
                "owner dies -- no unmap under a native address; close() signs off and refuses later native calls with a "
                "named DEFECT line instead of writing into a released mapping (switch %s, 0 = the old temporary export)",
                MARK, "ON" if hold_on() else "OFF", ENV_HOLD)


class ReleasedLib:
    """Stand-in for a ctypes library after :func:`disarm`: any attribute is a function that names and refuses the call."""

    def __init__(self, owner: str, path: str):
        self._owner = owner
        self._path = path

    def __getattr__(self, name: str):
        if name.startswith("__"):
            raise AttributeError(name)
        owner, path = self._owner, self._path

        def _refused(*_a: Any, **_k: Any) -> Any:
            with _lock:
                STATS["refused"] += 1
                first = (owner, path, name) not in _defects_named
                _defects_named.add((owner, path, name))
            if first:
                logger.error("%s DEFECT owner=%s path=%s call=%s after close(): the native side would use an address of a "
                             "released mapping -- refused (named once per owner+call; refused=%d)", MARK, owner, path, name,
                             STATS["refused"])
            raise NativeAddrReleased(f"{owner} {path}: {name} after close()")

        return _refused


def disarm(obj: Any, owner: str, path: str) -> bool:
    """The native sign-off of ``obj`` (an owner with ``_lib`` and ``_base``): later native calls are refused and named.
    The mapping and its anchor stay referenced by ``obj`` (freed at its death). True = signed off now."""
    if isinstance(obj.__dict__.get("_lib"), ReleasedLib):
        return False
    obj._lib = ReleasedLib(owner, path)
    with _lock:
        STATS["disarmed"] += 1
    logger.info("%s close owner=%s path=%s: native calls signed off; the mapping is released with its owner (disarmed=%d)",
                MARK, owner, path, STATS["disarmed"])
    return True


def is_closed(obj: Any) -> bool:
    """The owner is gone for native work: signed off (:func:`disarm`) or its mapping closed (switch 0 / old path)."""
    try:
        if isinstance(getattr(obj, "__dict__", {}).get("_lib"), ReleasedLib):
            return True
        return bool(getattr(getattr(obj, "_mm", None), "closed", False))
    except Exception:  # noqa: BLE001 -- unknown: not closed
        return False


def stats() -> Tuple[int, int, int, int]:
    with _lock:
        return STATS["held"], STATS["temporary"], STATS["disarmed"], STATS["refused"]


__all__ = ["MARK", "ENV_HOLD", "NativeAddr", "NativeAddrReleased", "ReleasedLib", "disarm", "hold_on", "is_closed", "stats"]
