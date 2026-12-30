# SPDX-License-Identifier: Apache-2.0
"""CHAT-TOOLS: why does a conversation come back with another beginning? One line whenever the tools or the system text of a chat request differ from those of the request before.

Tools and system text stand in front of every conversation: where they change, no cache knows what stands behind. The line says WHAT changed -- a tool missing, a new one, the same one with another definition, the system
text -- and never what it says: counts and check values only. The check values are salted by the process: nobody can look up a name with them, and they compare within one start of the server.

    CHAT-TOOLS rid=... set=3 new tools=41 all=9f3c21aa system=11d0c2b7/18211 | against set 2: missing=[5e01aa42] added=[] changed=[77aa01c4:0b1c22d3->91fe0a77] system=same

A set that was seen before is named by its number only. ``FLLIPER_TOOLS_SEEN=0``: no lines.
"""

from __future__ import annotations

import collections
import hashlib
import json
import logging
import os
import threading
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)
MARK = "CHAT-TOOLS"
KEEP = 64      # sets remembered
_SALT = os.urandom(16)


def _check(text: str) -> str:
    return hashlib.blake2s(text.encode("utf-8", "surrogatepass"), key=_SALT, digest_size=4).hexdigest()


def _system_text(messages: Any) -> str:
    """The text of the system messages in front of the first other one."""
    out: List[str] = []
    for m in messages or []:
        get = m.get if isinstance(m, dict) else lambda k, d=None, m=m: getattr(m, k, d)
        if get("role") not in ("system", "developer"):
            break
        c = get("content")
        out.append(c if isinstance(c, str) else json.dumps(c, ensure_ascii=False, default=lambda o: o.model_dump() if hasattr(o, "model_dump") else str(o)))
    return "\n".join(out)


class Seen:
    """The sets of this process; ``look`` -> the line of a request, None = like the one before."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.sets: "collections.OrderedDict[str, Tuple[int, Dict[str, str], str]]" = collections.OrderedDict()
        self.last: Optional[str] = None
        self.n = 0

    def look(self, rid: Any, tools: Any, messages: Any) -> Optional[str]:
        each: Dict[str, str] = {}
        for t in tools:
            name = _check(t.function.name)
            while name in each:                         # (two tools of one name: both stay)
                name += "+"
            each[name] = _check(json.dumps(t.model_dump(), ensure_ascii=False, default=str))
        system = _system_text(messages)
        sys_check, every = f"{_check(system)}/{len(system)}", _check(json.dumps(sorted(each.items())))
        key = every + sys_check
        with self.lock:
            if key == self.last:
                return None
            before, self.last = self.sets.get(self.last or ""), key
            known = self.sets.get(key)
            if known is None:
                self.n += 1
                self.sets[key] = known = (self.n, each, sys_check)
                fresh = True
                if len(self.sets) > KEEP:
                    self.sets.popitem(last=False)
            else:
                fresh = False
                self.sets.move_to_end(key)
        line = f"{MARK} rid={rid} set={known[0]} {'new' if fresh else 'known'} tools={len(each)} all={every} system={sys_check}"
        if before is not None:
            old = before[1]
            line += (f" | against set {before[0]}: missing=[{' '.join(sorted(old.keys() - each.keys()))}] added=[{' '.join(sorted(each.keys() - old.keys()))}] "
                     f"changed=[{' '.join(f'{k}:{old[k]}->{each[k]}' for k in sorted(old.keys() & each.keys()) if old[k] != each[k])}] system={'same' if before[2] == sys_check else 'other'}")
        return line


_SEEN = Seen()


def note(rid: Any, tools: Any, messages: Any) -> None:
    """Never raises: it is an instrument."""
    try:
        line = _SEEN.look(rid, tools, messages)
        if line is not None:
            logger.info("%s", line)
    except Exception as exc:  # noqa: BLE001
        logger.warning("%s this request was not looked at (%s)", MARK, type(exc).__name__)
