# SPDX-License-Identifier: Apache-2.0
"""Where the ranks of a group wait for each other in a change, with an end for each of them.

gloo's collectives wait as long as their process group may, two hours where nobody has said otherwise. A monitored barrier bounds rank 0 alone, so that one can name who is missing: the others wait for
rank 0, and where it is rank 0 that does not come they wait as long as they would without it. (Two processes, a monitored barrier of 2 s, rank 0 silent for 15 s: rank 1 waited 15.1 s.)"""
from __future__ import annotations

import logging
import threading
from datetime import timedelta
from typing import Callable, List, Sequence

import torch

from flliper.srt.pdflip.host_pause import ended, until

logger = logging.getLogger(__name__)

MARK = "PDFLIP-VOTES"
#: so much longer than rank 0, which can say who is missing, the others wait for it
_BEHIND_RANK_0_S = 15.0


def _over(work, s: float) -> bool:
    """Whether this work has come to its end within ``s`` seconds; the error it ended with is raised."""
    try:
        work.wait(timeout=timedelta(seconds=max(0.001, float(s))))
    except RuntimeError:                             # not yet, or never because a peer is gone
        if not work.is_completed():
            return False
        work.wait()                                  # it ended in this very moment, and this says how
    return True


def votes(group, mine: bool, what: str, budget_s: float, aborted: Callable[[], str] = lambda: "") -> List[bool]:
    """What every rank of ``group`` says to ``what``, yes or no, in the order of the ranks (:func:`words`)."""
    return [bool(x) for (x,) in words(group, [int(bool(mine))], what, budget_s, aborted)]


def words(group, mine: Sequence[int], what: str, budget_s: float, aborted: Callable[[], str] = lambda: "") -> List[List[int]]:
    """The numbers that every rank of ``group`` has for ``what``, as many on each, in the order of the ranks. Each word goes round by itself, so a rank that waits knows for whom: after ``budget_s`` it raises
    and names the first whose word has not come. ``aborted()``: that another rank has ended this change meanwhile, in words; then nobody waits for the budget. A rank that raises here has said its own word. One
    that comes later finds it, goes on, and hears of the end at the fence of its leg (``_pdflip_leg_failed``)."""
    dist = torch.distributed
    world, rank = dist.get_world_size(group=group), dist.get_rank(group=group)
    said = [torch.tensor([int(x) if r == rank else 0 for x in mine], dtype=torch.int64) for r in range(world)]
    works = [dist.broadcast(said[r], src=dist.get_global_rank(group, r) if group is not None else r, group=group, async_op=True) for r in range(world)]
    left, name = list(range(world)), f"{MARK} rank {rank} of {world}, {what}"

    def there(s: float) -> bool:
        while left:
            if not _over(works[left[0]], s):
                why = aborted()
                if why:
                    raise RuntimeError(f"{name}: not waited for any longer, another rank has ended this change: {why}")
                return False
            left.pop(0)
        return True

    if not until(there, budget_s, f"{name}: the other ranks' words"):
        missing = [r for r in left if r != rank and not _over(works[r], 0.0)]        # (its own is not over either as long as somebody has not asked for it)
        if missing:                                  # (the last of them may have come since)
            # a gloo group works on two of these at a time: behind one that hangs, and this rank's own, the next may not have had its turn
            why = f"{name}: no word from rank {missing[0]} within {float(budget_s):.0f} s" + (f" (of rank {', '.join(map(str, missing[1:]))} nothing is known, the word would come behind that)" if missing[1:] else "")
            logger.error("%s ERROR %s", MARK, why)
            raise TimeoutError(why)
    return [[int(x) for x in t.tolist()] for t in said]


def meet(group, what: str, budget_s: float) -> None:
    """Every rank of ``group`` has come. After ``budget_s`` rank 0 raises and names those that have not (a monitored barrier); a little later the others give up on rank 0."""
    def barrier() -> None:
        torch.distributed.monitored_barrier(group=group, timeout=timedelta(seconds=float(budget_s)), wait_all_ranks=True)

    rank, failed = torch.distributed.get_rank(group=group), []
    if rank == 0:
        barrier()
        return

    def run() -> None:
        try:
            barrier()
        except BaseException as exc:  # noqa: BLE001 -- raised below, on the caller's thread
            failed.append(exc)

    waits = threading.Thread(target=run, name="pdflip-meet", daemon=True)
    waits.start()
    if not until(ended(waits), float(budget_s) + _BEHIND_RANK_0_S, f"{MARK} rank {rank}, {what}: rank 0"):
        why = f"{MARK} rank {rank}, {what}: rank 0 has not answered within {float(budget_s) + _BEHIND_RANK_0_S:.0f} s; where it was there itself, its own line says who was missing"
        logger.error("%s ERROR %s", MARK, why)
        raise TimeoutError(why)
    if failed:
        raise failed[0]
