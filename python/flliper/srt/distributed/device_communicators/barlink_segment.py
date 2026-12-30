"""The NAME of a barlink host segment lives only as long as the rendezvous.

``BarlinkHostTransport`` and ``BarlinkShmTransport`` share one host segment
between the ranks: rank 0 creates a POSIX shared-memory object, broadcasts its
name, the other ranks map it by that name. The name used to stay in
``/dev/shm`` until ``close()`` -- and ``close()`` does not run when the server
is stopped (``docker stop``: SIGTERM to the launcher, SIGKILL to the ranks and
to the resource tracker). Every boot therefore left its segments behind
(nemochonk-1219: 2 x 452 988 928 B per Form B boot; ``/dev/shm`` of the host
ran full on 19.12. and rank 0 of the next boot died with a bus error in
``formhp_detach.open_board``).

A mapping does not need its name. So the name is dropped as soon as every
rank holds its mapping (after the bring-up barrier): the kernel frees the
pages when the last process unmaps them, whatever ends those processes.

Three calls, used by both transports:

* :func:`create`   rank 0: create the segment; remembered until released, so a
  bring-up that raises does not leave the name behind either.
* :func:`attach`   every other rank: map it WITHOUT telling this process'
  resource tracker. Python < 3.13 registers an attached segment like a created
  one, and a tracker that outlives its rank would then unlink a name it does
  not own (https://github.com/python/cpython/issues/82300; the same patch is
  in ``shm_broadcast.py`` and ``parallel_state.py``).
* :func:`release_name`   rank 0, after the bring-up barrier.
"""

from __future__ import annotations

import atexit
import logging
from multiprocessing import shared_memory
from multiprocessing import util as _mp_util
from unittest.mock import patch

logger = logging.getLogger(__name__)

#: name -> segment, for every segment this process created and whose name is
#: still in ``/dev/shm``.
_PENDING: dict = {}
_HOOKED = False


def pending_names() -> tuple:
    """Names this process created and has not released yet (tests, logs)."""
    return tuple(_PENDING)


def _release_pending_at_exit() -> None:
    for name in list(_PENDING):
        shm = _PENDING.pop(name, None)
        if shm is None:
            continue
        try:
            shm.unlink()
        except Exception:
            pass


def _arm_exit_hook() -> None:
    global _HOOKED
    if _HOOKED:
        return
    _HOOKED = True
    # A rank is a multiprocessing child: it leaves through os._exit after
    # multiprocessing's own finalizers, so atexit alone would not run there.
    _mp_util.Finalize(None, _release_pending_at_exit, exitpriority=0)
    atexit.register(_release_pending_at_exit)


def create(size: int) -> shared_memory.SharedMemory:
    """Rank 0: a fresh segment of ``size`` bytes, its name pending release."""
    shm = shared_memory.SharedMemory(create=True, size=int(size))
    _PENDING[shm.name] = shm
    _arm_exit_hook()
    return shm


def attach(name: str) -> shared_memory.SharedMemory:
    """Any other rank: map the segment rank 0 created, untracked."""
    with patch(
        "multiprocessing.resource_tracker.register",
        lambda *args, **kwargs: None,
    ):
        return shared_memory.SharedMemory(name=name)


def release_name(shm, *, rank: int, what: str, why: str) -> bool:
    """Drop the segment's name from ``/dev/shm``; the mappings stay.

    Rank 0 only (the creator); a no-op that returns False on every other
    rank and when the name is already gone. Never raises: a name that cannot
    be dropped is the old behaviour, not a reason to fail a bring-up.
    """
    if rank != 0 or shm is None:
        return False
    name = getattr(shm, "name", None)
    if name not in _PENDING:
        return False
    try:
        shm.unlink()
    except FileNotFoundError:
        _PENDING.pop(name, None)
        return False
    except Exception as e:  # noqa: BLE001
        logger.warning(
            "%s: the segment name %s could not be released (%s: %s) -- it "
            "stays in /dev/shm until close().",
            what, name, type(e).__name__, e,
        )
        return False
    _PENDING.pop(name, None)
    logger.info(
        "%s: segment name %s released (%s) -- the mapping lives until the "
        "last rank unmaps it, nothing of it stays in /dev/shm whatever ends "
        "the process.",
        what, name, why,
    )
    return True
