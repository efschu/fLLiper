"""WAECHTER-SCHALTER 06.10. (27B line): reading aids for the thresholds and mode words
of the watchdogs in the server code.

Rules, built in one place instead of in every watchdog:

* A threshold is a number; ``<= 0`` (also the unset sentinel -1 of the EnvFloat fields), an unreadable value
  or a non-finite value = the PREVIOUS constant (the caller's default). A watchdog that fires at
  threshold 0 on EVERY poll is not a "configuration", but a typo (the same reading as
  ``invariant_checker._admission_wedge_recovery_threshold``).
* A mode is a word from a fixed set; an unknown word yields the default (with ONE warning per
  field and word) -- a typo in the mode may neither silently switch off a watchdog nor silently
  switch on a hard stop.
* Nothing here raises. A watchdog whose configuration throws on read would be worse than one without a switch.

Pure functions over ``flliper.srt.environ.envs``; the default path (everything unset) returns exactly the old
constants.
"""

from __future__ import annotations

import logging
import math
from typing import Iterable

logger = logging.getLogger(__name__)

MODE_OFF = "off"
MODE_LOG = "log"
MODE_ACT = "act"

_warned: set = set()


def positive_float(field, default: float) -> float:
    """``field.get()`` as a float > 0, else ``default``. Never raises."""
    try:
        v = float(field.get())
    except Exception:  # noqa: BLE001 - a bad value reads as unset
        return float(default)
    if not math.isfinite(v) or v <= 0.0:
        return float(default)
    return v


def positive_int(field, default: int, minimum: int = 1) -> int:
    """``field.get()`` as an int >= ``minimum``, else ``default``. Never raises."""
    try:
        v = int(field.get())
    except Exception:  # noqa: BLE001
        return int(default)
    return v if v >= int(minimum) else int(default)


def mode_of(field, allowed: Iterable[str], default: str) -> str:
    """The mode word of ``field`` (stripped, lower-cased), else ``default``.

    A word outside ``allowed`` is logged ONCE (per field and word) and reads as ``default``.
    """
    allowed = tuple(allowed)
    try:
        v = field.get()
        raw = str(v if v is not None else "").strip().lower()
    except Exception:  # noqa: BLE001
        return default
    if not raw:
        return default
    if raw in allowed:
        return raw
    key = (getattr(field, "name", "?"), raw)
    if key not in _warned:
        _warned.add(key)
        logger.warning(
            "%s=%r is not one of %s -- using the default %r", key[0], raw, "/".join(allowed), default
        )
    return default


def flag_on(field, default: bool = True) -> bool:
    """An AN/AUS switch: ``on/1/true/yes`` = True, ``off/0/false/no`` = False (case-insensitive). Empty = ``default``.
    An unknown word reads as ``default`` with ONE warning -- for the host guards (default AN) a typo therefore never
    switches a guard off."""
    word = mode_of(field, ("on", "1", "true", "yes", "off", "0", "false", "no"), "on" if default else "off")
    return word in ("on", "1", "true", "yes")
