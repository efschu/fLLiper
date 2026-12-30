# SPDX-License-Identifier: Apache-2.0
"""FORMHP-WAYS (v100-1224): parts of a recorded decode round turned off and on again while the server runs, to measure a round against itself.

A recorded round keeps what it was recorded with. What a part of a few tenths of a millisecond is worth can then only be read off two servers, on two texts and two placements -- and that says nothing
(below 0.5 ms only on / off / on in one run counts). A second recording costs memory on every card. These parts live in the exchange's own kernels, which read a few words of the card's memory at
their first step anyway: one word more says which of them goes the way of before. No second recording, from the next round on.

  FLLIPER_FORMHP_DOOR_EARLY    0 = the put asks the CPU's door when it comes to it (it still asks at its first step, too, and does not use it)
  FLLIPER_FORMHP_TAIL_QUICK    0 = the tail's first block reads the words one behind the other and tells the rest
  empty / 1                    as the boot armed it. A part the boot did not arm stays off, and the line says so.

The other two parts of that day cannot be had this way: FLLIPER_FORMHP_TAIL_SHARED removes a kernel start, and FLLIPER_QSA_VERIFY_UNION is another kernel. Both are judged by the boot or by the card probe in
one process, and by their own part of the clock (GRAPHCLOCK host_add_ms, DENSECLOCK-FINE attn_us)."""
from __future__ import annotations

import ctypes
import logging
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-WAYS"
#: switch -> (bit of g_formhp_ways, the backend's flag of the part, its name in the lines)
PARTS: Dict[str, Tuple[int, str, str]] = {
    "FLLIPER_FORMHP_DOOR_EARLY": (1, "door_early", "door_early"),
    "FLLIPER_FORMHP_TAIL_QUICK": (2, "tail_quick", "tail_quick"),
}


def bind(lib: Any) -> bool:
    """argtypes of the word's setter; False = an older library."""
    fn = getattr(lib, "formhp_xchg_ways", None)
    if fn is None:
        return False
    fn.argtypes, fn.restype = [ctypes.c_uint32, ctypes.c_void_p], ctypes.c_int
    return True


def _off(value: str) -> bool:
    return value.strip().lower() in ("0", "off", "false", "no")


class Ways:
    """The word and what the switches said last. :meth:`tick` once a round: three lookups in the environment."""

    def __init__(self, backend: Any, stream_fn: Callable[[], int]):
        self.backend, self.stream_fn = backend, stream_fn
        self.seen = self._read()
        self.word = 0

    @staticmethod
    def _read() -> Tuple[str, ...]:
        return tuple(str(os.environ.get(k, "")) for k in PARTS)

    def off(self) -> List[str]:
        """The parts that are turned off now, by name."""
        return [name for bit, _flag, name in PARTS.values() if self.word & bit]

    def tick(self) -> Optional[str]:
        now = self._read()
        if now == self.seen:
            return None
        self.seen = now
        word, dead = 0, []
        for value, (bit, flag, name) in zip(now, PARTS.values()):
            if not _off(value):
                continue
            if getattr(self.backend, flag, False):
                word |= bit
            else:
                dead.append(name)
        if word == self.word and not dead:
            return None
        try:
            rc = int(self.backend.lib.formhp_xchg_ways(word, self.stream_fn()))
        except Exception as exc:  # noqa: BLE001 -- a round goes on as it was
            rc = f"{type(exc).__name__}: {exc}"
        if rc != 0:
            logger.warning("%s stays as it is (%s): the library said %s", MARK, ",".join(self.off()) or "nothing off", rc)
            return None
        self.word = word
        line = f"{MARK} from the next round on turned off: {','.join(self.off()) or 'nothing'}"
        if dead:
            line += f"; not armed in this server, so there is nothing to turn off: {','.join(dead)}"
        logger.info("%s", line)
        return line


def arm(backend: Any) -> Optional[Ways]:
    """Behind the binding of the exchange's kernels: the word set to nothing off. None = an older library (the switches then act at the boot only)."""
    try:
        if not bind(backend.lib):
            return None
        w = Ways(backend, backend.stream_fn)
        rc = int(backend.lib.formhp_xchg_ways(0, backend.stream_fn()))
        if rc != 0:
            raise RuntimeError(f"formhp_xchg_ways returned {rc}")
        return w
    except Exception as exc:  # noqa: BLE001 -- a measuring aid never ends a boot
        logger.warning("%s not to be had (%s: %s): the switches act at the boot only", MARK, type(exc).__name__, exc)
        return None
