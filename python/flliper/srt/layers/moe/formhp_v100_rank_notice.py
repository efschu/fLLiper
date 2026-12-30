# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode-rangstart-b (12.11.2026, Linie A stage b): the one place where a V100 rank tells the SERVER that it reached a state.

The server starts the V100 ranks itself (``entrypoints/foreign_rank.py``, stage a) and waits for their ready message on a pipe like for every
rank (``Engine._wait_for_scheduler_ready``). The peer (``formhp_v100_peer``) knows the moment it serves; the rank entry
(``formhp_v100_container/v100_rank.py``) owns the pipe. This module is the event line between them -- no polling, no timer: the peer calls
:func:`fire` ``("serving")`` at the moment it enters its serve loop, the entry has registered what happens then (:func:`on`).

The peer file runs as ``__main__`` (``runpy``, the container path) while the entry registers through the NORMAL import of this module; both see ONE
instance through ``sys.modules`` -- that is why the hooks live here and not in the peer module. stdlib only (lean hull of the V100 interpreter).

A hook that raises never stops the peer: :func:`fire` logs it by name and goes on (a notification is not the serve loop).
"""

from __future__ import annotations

import logging
import threading
from typing import Callable, Dict, List

logger = logging.getLogger(__name__)

MARK = "FORMHP-V100-RANK-NOTICE"
SERVING = "serving"

_LOCK = threading.Lock()
_HOOKS: Dict[str, List[Callable[..., None]]] = {}


def on(event: str, fn: Callable[..., None]) -> None:
    with _LOCK:
        _HOOKS.setdefault(event, []).append(fn)


def clear(event: str = "") -> None:
    """Tests (and a restart of the entry in the same process): drop the hooks of one event, or of all."""
    with _LOCK:
        if event:
            _HOOKS.pop(event, None)
        else:
            _HOOKS.clear()


def fire(event: str, **info) -> int:
    """Run the hooks of ``event`` in registration order with ``info`` as keyword arguments. Returns how many ran without raising."""
    with _LOCK:
        hooks = list(_HOOKS.get(event, ()))
    ok = 0
    for fn in hooks:
        try:
            fn(**info)
            ok += 1
        except Exception as exc:  # noqa: BLE001 -- a notification never stops the serve loop
            logger.warning("%s hook %r of event %r raised %s: %s", MARK, getattr(fn, "__name__", fn), event, type(exc).__name__, exc)
    return ok
