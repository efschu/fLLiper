# SPDX-License-Identifier: Apache-2.0
"""The switches of a change between the phases, read from a file when the change asks: on and off in the same start.

``FLLIPER_PDFLIP_SWITCH_FILE`` names a JSON object, by default ``pdflip-switches.json`` in the evidence folder, which a container shares with its host:
``{"FLLIPER_PDFLIP_DEPOSIT_LANE_LOOKAHEAD": "0"}``. Only the names in :data:`NAMES` are taken, any other one is named in the log once and ignored.

A name the file does not carry has its own value: the environment's, else the model's default. The same without a file, with an empty
``FLLIPER_PDFLIP_SWITCH_FILE``, or while the file cannot be read. Nobody polls: :func:`value` looks when it is asked, once a change, and says it when the
answer is another than the last time.

What both groups have to do alike is asked once, by the front, and goes to the ranks with the change (never read by each rank for itself: between two
looks the file may have changed).
"""
from __future__ import annotations

import json
import logging
import os
import threading
from typing import Dict, Optional

logger = logging.getLogger(__name__)

MARK = "PDFLIP-SWITCHES"
FILE_ENV = "FLLIPER_PDFLIP_SWITCH_FILE"
FILE_NAME = "pdflip-switches.json"
NAMES = ("FLLIPER_PDFLIP_DEPOSIT_LANE_LOOKAHEAD", "FLLIPER_PDFLIP_DIRECT_HANDOVER", "FLLIPER_PDFLIP_DIRECT_CHECK",
         "FLLIPER_PDFLIP_DIRECT_BESIDE", "FLLIPER_PDFLIP_WAKE_STATES_WHOLE", "FLLIPER_PDFLIP_WAKE_STACK_FIRST", "FLLIPER_PDFLIP_WAKE_READS_FROM",
         "FLLIPER_PDFLIP_DEPOSIT_LANE_OWN_PIECES", "FLLIPER_PDFLIP_STATIC_STASH_KEPT",
         "FLLIPER_PDFLIP_ONCARD_STAGE_KEPT", "FLLIPER_PDFLIP_ONCARD_OFF_RAM", "FLLIPER_PDFLIP_DEPOSIT_LANE_LOOKAHEAD_D", "FLLIPER_PDFLIP_WAKE_RESERVE_LINE", "FLLIPER_PDFLIP_WAKE_ROOM_CHECK",
         "FLLIPER_PDFLIP_DIRECT_BACK", "FLLIPER_PDFLIP_DIRECT_BACK_TOKENS")

_LOCK = threading.Lock()
_ST: Dict[str, object] = {"sig": None, "obj": {}, "said": {}, "refused": frozenset(), "why": ""}


def path() -> str:
    got = os.environ.get(FILE_ENV)
    if got is not None:
        return got.strip()
    from flliper.srt.compat_shims import product_path

    base = (os.environ.get("FLLIPER_PDFLIP_EVIDENCE_DIR") or "").strip() or product_path("/var/lib/flliper/evidence")
    return os.path.join(base, FILE_NAME)


def _read(p: str) -> Dict[str, str]:
    """The names of the file that are taken; {} without one. Read again only when it is another file than the last time (inode, time, size)."""
    try:
        st = os.stat(p)
    except OSError:
        _ST.update(sig=None, obj={}, why="")
        return {}
    sig = (int(st.st_ino), int(st.st_mtime_ns), int(st.st_size))
    if sig == _ST["sig"]:
        return _ST["obj"]  # type: ignore[return-value]
    why, got = "", {}
    try:
        with open(p, encoding="utf-8") as f:
            raw = json.load(f)
        if not isinstance(raw, dict):
            raise ValueError("not a JSON object")
        got = {k: str(raw[k]) for k in NAMES if raw.get(k) is not None}
        other = frozenset(str(k) for k in raw if k not in NAMES and k != "label")
        if other - _ST["refused"]:  # type: ignore[operator]
            logger.warning("%s %s: not taken: %s (known: %s)", MARK, p, ", ".join(sorted(other)), ", ".join(NAMES))
            _ST["refused"] = other
    except (OSError, ValueError) as exc:
        why = f"{type(exc).__name__}: {str(exc)[:80]}"
        if why != _ST["why"]:
            logger.warning("%s %s cannot be read (%s): every switch has its own value", MARK, p, why)
    _ST.update(sig=sig, obj=got, why=why)
    return got


def value(name: str) -> Optional[str]:
    """What the file says of ``name`` now, or None: its own value holds. Never raises."""
    if name not in NAMES:
        raise KeyError(f"{name} is no switch of the change ({', '.join(NAMES)})")
    try:
        with _LOCK:
            p = path()
            got = _read(p).get(name) if p else None
            said: Dict[str, Optional[str]] = _ST["said"]  # type: ignore[assignment]
            if said.get(name) != got:
                said[name] = got
                logger.info("%s %s=%s (%s)", MARK, name, "its own value" if got is None else got, p)
            return got
    except Exception:  # noqa: BLE001 -- a test aid never stops a change
        logger.warning("%s %s could not be asked", MARK, name, exc_info=True)
        return None


def on(name: str, own: bool) -> bool:
    """``name`` as a yes or no for this change; ``own`` = its own value."""
    got = value(name)
    return bool(own) if got is None else got.strip().lower() not in ("0", "false", "no", "off", "")


def reset_for_tests() -> None:
    with _LOCK:
        _ST.update(sig=None, obj={}, said={}, refused=frozenset(), why="")
