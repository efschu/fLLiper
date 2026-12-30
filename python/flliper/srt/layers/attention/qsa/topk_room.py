# SPDX-License-Identifier: Apache-2.0
"""FORMHP-QSA-TOPK: how often the selection has more candidates in one bin than room (jit_kernel/csrc/elementwise/fast_topk.cuh).

A row reads the 512 of its blocks that score highest. The first pass sorts the scores into bins a quarter of a power of two wide and takes up to 4 096 blocks of the bin the 512th score lies in. Until the
kernel was made exact it forgot the others of that bin without a word and chose among those it had. Now it looks at all of them; how often that made a difference it counts here, for the prompt and for the
decode apart: rows that were long enough for it, rows it happened to, how short the shortest of them was, and how many of their 512 best the kernel before would have missed (on average, had the 4 096 been any).

A row of 12 288 blocks or more takes its candidates by a sample and one scan (the kernel's head): scores that lie close together cost it nothing, and the bins above are not looked at. Counted for it:
how many went that way, and how many the sample did not serve -- those went the way of the shorter rows.

The words lie on the card, one tensor for the whole run (a recorded round keeps its address), made with the K/V pool and never while a graph is recorded. A long row adds one, a row it happened to four more;
nobody waits for that. The K/V stream's own thread copies them over a stream of its own and writes a line when they changed, at most every :data:`EVERY_S` seconds and once more when the server
falls idle."""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Tuple

import torch

from flliper.srt.layers.attention.qsa.oob_door import _capturing, _key

logger = logging.getLogger(__name__)

MARK = "FORMHP-QSA-TOPK"
#: fast_topk.cuh kSeenWords: [0] rows with more blocks than the room [1] of them, rows whose bin had more [2] blocks among the best the room would have cost them, about
#: [3] kSeenLength - the shortest such row [4] the most blocks in a bin [5] rows that looked at a sample first [6] of them, rows it did not serve
WORDS, LENGTH = 8, 1 << 40
PREFILL, DECODE = 0, 1
NAMES = ("prefill", "decode")
EVERY_S = 30.0

_COUNTERS: Dict[Tuple[str, int], torch.Tensor] = {}
_SIDE: Dict[Tuple[str, int], Tuple[Any, torch.Tensor]] = {}
_STATE: Dict[str, Any] = {"at": float("-inf"), "said": {}, "ratio": 4}


def prepare(device: Any) -> None:
    """The words, the side stream and the host's copy: with the pool, outside every recording."""
    k = _key(device)
    if k not in _COUNTERS and not _capturing():
        _COUNTERS[k] = torch.zeros((len(NAMES), WORDS), dtype=torch.int64, device=device)
    if k in _COUNTERS and k[0] == "cuda" and k not in _SIDE:
        _SIDE[k] = (torch.cuda.Stream(device=torch.device(device)), torch.zeros((len(NAMES), WORDS), dtype=torch.int64).pin_memory())


def counts(device: Any, phase: int, ratio: int = 4) -> Dict[str, torch.Tensor]:
    """``seen=`` for the selection's call: where its kernel counts; nothing where no words were made (a rank without a pool, the processor)."""
    c = _COUNTERS.get(_key(device))
    if c is None:
        return {}
    _STATE["ratio"] = int(ratio)
    return {"seen": c[phase]}


def words(k: Tuple[str, int]) -> List[List[int]]:
    """The words now, without waiting for a pass: a copy on a stream of its own."""
    c = _COUNTERS[k]
    if k not in _SIDE:
        return c.tolist()
    side, host = _SIDE[k]
    with torch.cuda.stream(side):
        host.copy_(c, non_blocking=True)
    side.synchronize()
    return host.tolist()


def told(w: List[int], ratio: int) -> str:
    rows, over, missed, short, most, sampled, unserved = w[:7]
    by = f"; {sampled} of them by a sample, {unserved} of those looked at everything after all" if sampled else ""
    if not over:
        return f"0 of {rows} long rows{by}"
    return (f"{over} of {rows} long rows ({100.0 * over / max(1, rows):.2f} %), the shortest {(LENGTH - short) * ratio} tokens, up to {most} blocks in a bin; without the look at all of them they had missed about "
            f"{missed} of their best blocks ({missed / over:.1f} of 512 a row)")


def tick(now: Optional[float] = None, last: bool = False) -> Optional[str]:
    """The K/V stream's thread, every pass: a line when something was counted since the last one. ``last``: the server stands idle and this thread goes to sleep behind this pass -- what was counted
    since the last look is said now, or nobody says it before the next question."""
    now = time.monotonic() if now is None else now
    if not last and now - _STATE["at"] < EVERY_S:
        return None
    _STATE["at"] = now
    line = None
    for k in list(_COUNTERS):
        w = words(k)
        if w != _STATE["said"].get(k) and any(x[0] for x in w):
            _STATE["said"][k] = w
            line = (f"{MARK} more blocks in the bin of the 512th score than the 4096 there is room for, since the start (long: above {4096 * _STATE['ratio']} tokens): "
                    + " | ".join(f"{name}: {told(x, _STATE['ratio'])}" for name, x in zip(NAMES, w)))
            logger.info("%s", line)
    return line
