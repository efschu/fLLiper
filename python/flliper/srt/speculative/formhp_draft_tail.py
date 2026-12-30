# SPDX-License-Identifier: Apache-2.0
"""qwen-uebertrag-1223 (FORMHP-DRAFT-TAIL): of a prompt the draft is told only the rows it will ever read.

Under the window pool (FLLIPER_DFLASH_WINDOW_POOL=1) DFlash2 looks back over the last W = 2 048 rows of a request (--speculative-draft-window-size); the pool has room for those of every running
request and one piece of a prompt, whatever is older goes as least recently used. Yet every piece of a prompt handed ALL its rows over: 71 601 of them captured behind five layers (25.6 KB a row,
367 MB of a pass of 14 336 rows, joined twice at its end), projected, turned into K/V, given draft slots -- 10 264 older ones reclaimed a pass -- and dropped again by the next piece (run 10,
23.12.2026: "DFLASH small solo pool: LRU reclaim of 10264 draft slots").

Now a piece hands over the rows that lie within the last ``FLLIPER_FORMHP_DRAFT_TAIL`` (default 2) windows of the PROMPT: none at all while more than that is still to come. Two windows, not one:
a next turn that finds the prompt cached up to an anchor a little before its end, and adds only a few tokens, looks back over rows in front of the last window. 0 = every row, as before (also in the
switch file). The draft reads nothing else, so what it proposes behind a prompt does not change."""
from __future__ import annotations

import logging
import os
from typing import Any, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)
MARK, ENV, WINDOWS = "FORMHP-DRAFT-TAIL", "FLLIPER_FORMHP_DRAFT_TAIL", 2
#: the attribute of the ScheduleBatch (worker -> its own finish) and of the ForwardBatch (worker -> the layer loop): (lo, hi) of the forward's rows, None = all
ATTR = "_draft_rows"
STATS = {"passes": 0, "rows": 0, "handed": 0, "said": 0}


def windows() -> int:
    try:
        from flliper.srt.environ import envs

        return max(0, int(envs.FLLIPER_FORMHP_DRAFT_TAIL.get()))
    except Exception:  # noqa: BLE001 -- a bare unit context
        try:
            return max(0, int(os.environ.get(ENV, "") or WINDOWS))
        except ValueError:
            return WINDOWS


def span(batch: Any, window: int) -> Optional[Tuple[int, int]]:
    """The rows [lo, hi) of this extend the draft may read one day; None = all of them (a prompt whose rest fits, the switch). Behind a long prompt's piece there may be short requests: theirs all count
    (qwen-1224: before, one of them made the draft take every row of the pass)."""
    k, prefix, extend, reqs = windows() * int(window or 0), getattr(batch, "prefix_lens", None), getattr(batch, "extend_lens", None), getattr(batch, "reqs", None) or ()
    if k <= 0 or not prefix or not extend or not len(prefix) == len(extend) == len(reqs):
        return None
    lo = 0
    for req, p, n in zip(reqs, prefix, extend):
        skip = max(len(req.origin_input_ids), int(p) + int(n)) - k - int(p)          # this request's rows in front of its last windows
        lo += min(max(0, skip), int(n))
        if skip < int(n):
            break
    return None if lo <= 0 else (lo, int(sum(int(n) for n in extend)))


def note(batch: Any, window: int) -> Optional[Tuple[int, int]]:
    """The worker, before the target's forward: the batch carries the span to :func:`of` and to the worker's own finish."""
    rows = span(batch, window)
    setattr(batch, ATTR, rows)
    if rows is not None:
        st = STATS
        st["passes"], st["rows"], st["handed"] = st["passes"] + 1, st["rows"] + rows[1], st["handed"] + rows[1] - rows[0]
        if st["passes"] == 1 or st["passes"] % 256 == 0:
            logger.info("%s on: a prompt's piece hands the draft the rows within the last %d windows of %d rows of the prompt: %d of %d rows so far in %d piece(s) (%s=0 = every row)", MARK, windows(),
                        int(window), st["handed"], st["rows"], st["passes"], ENV)
    return rows


def of(forward_batch: Any) -> Optional[Tuple[int, int]]:
    return getattr(forward_batch, ATTR, None)


def children(parent: Any, kids: Sequence[Any], bounds: Sequence[int]) -> None:
    """The ranges ``bounds[i] .. bounds[i + 1]`` of a wavefront each get their part of the parent's span, counted from their own first row."""
    rows = of(parent)
    for kid, a, b in zip(kids, bounds[:-1], bounds[1:]):
        setattr(kid, ATTR, None if rows is None else (min(max(rows[0] - int(a), 0), int(b) - int(a)), int(b) - int(a)))


def select(rows: Optional[Tuple[int, int]], hidden: Any, *per_row: Any) -> List[Any]:
    """``hidden`` and the forward's per-row tensors cut to the span. ``hidden`` is the span already, or every row of the forward (a recorded body captures them all)."""
    if rows is None:
        return [hidden, *per_row]
    lo, hi = rows
    n = int(hidden.shape[0])
    if n not in (hi - lo, hi):
        raise RuntimeError(f"{MARK}: {n} rows of features for the rows {lo}..{hi} of a forward")
    return [hidden[lo:hi] if n == hi and lo else hidden, *(t[lo:hi] for t in per_row)]
