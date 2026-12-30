# SPDX-License-Identifier: Apache-2.0
"""FORMHP-ROUTE-EDGE: by how little a row chose its last expert, in the files of FORMHP-PASS-SKETCH; and FORMHP-ROUTE-SWAP: one such choice turned round on purpose.

WHY. A row is computed by the experts the router gives the largest numbers. Where the last one chosen and the first one left out lie closer together than two passes over the same prompt agree, one pass takes
the one and the next pass the other. Neither is computed wrongly, and the answer behind it may still be another one: from outside such a pass cannot be told from one with a wrong number in it. The sketch holds
whom every row chose. How near the choice was it did not hold.

WHAT IS KEPT, a row and layer of every pass that leaves a sketch: ``edge.ids`` (the last expert chosen, the first one left out) and ``edge.logits`` (the router's own numbers for the two, as the top-k read them; the
ratio of their weights is exp of the difference). One gather, one scatter and two reductions a layer behind the top-k.

``FLLIPER_FORMHP_ROUTE_SWAP=<layer>:<row, counted from the pass's last one = 0>:<expert out>:<expert in>`` (several with commas; the switch file, read at every layer of a prompt's pass): in front of the top-k the two
experts' numbers change places in that row (the one to go has the smaller of the two then); where they are equal, his goes down by one step of BF16. The rest of the pass is untouched, so what it answers is what the choice alone does. Only a pass whose
requests are all called ``probe-..`` is touched: nobody else's answer ever is. Empty (default): nothing.
``..=edge``: the request's name says which choice: ``probe-edge-<layer>-<row from the end>-..`` -- the last expert that row would choose there and the first it would leave out. So every layer's last choice can be turned
round one after the other without the switch file: which of them is the one an answer hangs on.

THE BLOCKS OF A SPARSE LAYER are chosen the same way, the ones with the largest numbers, and are turned round the same way: ``b<layer>:<row from the end>:<block out>:<block in>``, or by name ``probe-block-<layer>-<row
from the end>-..``. That needs a pass that leaves a sketch (it says whose pass it is): the indexer knows no request."""
from __future__ import annotations

import logging
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import torch

from flliper.srt import formhp_pass_tally as T

logger = logging.getLogger(__name__)

MARK, ENV, SKETCH_ENV = "FORMHP-ROUTE-SWAP", "FLLIPER_FORMHP_ROUTE_SWAP", "FLLIPER_FORMHP_PASS_SKETCH"
#: requests whose choice may be turned round
PROBES = "probe-"
EDGE = "edge"
_READ: Dict[str, Any] = {"text": "", "swaps": [], "blocks": [], "n": 0}


def swaps(blocks: bool = False) -> List[Tuple[int, int, int, int]]:
    """(layer, row from the end, expert out, expert in) of the switch, or its blocks; what is not understood is said once and does nothing."""
    text = str(os.environ.get(ENV, "") or "").strip()
    if text != _READ["text"]:
        _READ["text"], got, of_blocks = text, [], []
        for part in filter(None, (p.strip() for p in (text if text != EDGE else "").split(","))):
            try:
                layer, back, out, into = (int(x) for x in part.removeprefix("b").split(":"))
                if min(layer, back, out, into) < 0 or out == into:
                    raise ValueError
                (of_blocks if part.startswith("b") else got).append((layer, back, out, into))
            except ValueError:
                logger.warning("%s %r is not <layer>:<row from the end>:<expert out>:<expert in>: left out", MARK, part)
        _READ["swaps"], _READ["blocks"] = got, of_blocks
    return _READ["blocks" if blocks else "swaps"]


def on() -> bool:
    """Two reads of the environment: is there anything to do behind this layer's router?"""
    return bool(os.environ.get(ENV)) or os.environ.get(SKETCH_ENV, "0") not in ("", "0")


def _of_a_prompt(fb: Any) -> bool:
    mode = getattr(fb, "forward_mode", None)
    return mode is not None and bool(mode.is_plain_prefill()) and not T.recording()


def _change(row: torch.Tensor, pair: torch.Tensor, only: Optional[torch.Tensor] = None) -> None:
    """``pair`` = (expert out, expert in): the first gets the smaller of the two numbers, the second the larger (``only``: a truth on the card, nothing changes without it). Nothing is read on the host."""
    v = row.index_select(0, pair)
    lo, hi = v.amin(), v.amax()
    lo = torch.where(lo == hi, lo - lo.abs() * 2.0 ** -7, lo)            # (equal: a step of BF16 decides, whatever the top-k does with a tie)
    new = torch.stack([lo, hi]).to(row.dtype)
    row.index_copy_(0, pair, new if only is None else torch.where(only, new, v))


def turn(layer: Any, logits: torch.Tensor, fb: Any, k: Optional[int] = None) -> int:
    """In front of the top-k (of ``k``) of a prompt's pass: the asked experts' numbers change places. -> rows touched"""
    want, edge = swaps(), _READ["text"] == EDGE
    if not (want or edge) or layer is None or not _of_a_prompt(fb):
        return 0
    rids, (rows, experts), n = [str(r) for r in getattr(fb, "rids", None) or ()], logits.shape, 0
    if not rids or not all(r.startswith(PROBES) for r in rids):
        return 0
    if edge:
        m = re.match(PROBES + r"edge-(\d+)-(\d+)(?:-|$)", rids[-1])
        if m is None or int(m[1]) != int(layer) or int(m[2]) >= rows or not k or k >= experts:
            return 0
        r = rows - 1 - int(m[2])
        _change(logits[r], logits[r].float().topk(k + 1).indices[k - 1:])
        _READ["n"] += 1
        logger.info("%s layer %d row %d of %d (%s): the last expert chosen and the first left out change places (no. %d)", MARK, int(layer), r, rows, ",".join(rids), _READ["n"])
        return 1
    for at, back, out, into in want:
        if at != int(layer) or back >= rows or max(out, into) >= experts:
            continue
        r, n = rows - 1 - back, n + 1
        _change(logits[r], torch.tensor([out, into], device=logits.device))
        _READ["n"] += 1
        logger.info("%s layer %d row %d of %d (%s): the router's numbers of expert %d and expert %d change places (no. %d)", MARK, at, r, rows, ",".join(rids), out, into, _READ["n"])
    return n


def turn_block(layer: int, scores: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor, first: int, rows: int, k: int, rids: Any) -> int:
    """In front of a sparse layer's choice of ``k`` blocks a row (``scores`` ``[some rows, blocks]``, the pass's rows from ``first`` on of ``rows``). -> rows touched"""
    want, edge, n = swaps(blocks=True), _READ["text"] == EDGE, 0
    if not (want or edge) or not rids or not all(str(r).startswith(PROBES) for r in rids):
        return 0
    if edge:
        m = re.match(PROBES + r"block-(\d+)-(\d+)(?:-|$)", str(rids[-1]))
        want = [(int(m[1]), int(m[2]), -1, -1)] if m is not None else []
    for at, back, out, into in want:
        r = int(rows) - 1 - back - int(first)
        if at != int(layer) or not 0 <= r < int(scores.shape[0]) or max(out, into) >= int(scores.shape[1]):
            continue
        row, only = scores[r], None
        if out < 0:
            if int(row.shape[0]) <= k:
                continue                                            # (every block is taken: there is no choice)
            at_, only = torch.arange(int(row.shape[0]), device=row.device), ends[r] - starts[r] > k      # (a row that sees no more than it may choose has no choice)
            pair = row.float().masked_fill((at_ < starts[r]) | (at_ >= ends[r]), float("-inf")).topk(int(k) + 1).indices[int(k) - 1:]
        else:
            pair = torch.tensor([out, into], device=row.device)
        _change(row, pair, only)
        n, _READ["n"] = n + 1, _READ["n"] + 1
        logger.info("%s layer %d row %d of %d (%s): %s change places (no. %d)", MARK, at, int(rows) - 1 - back, int(rows), ",".join(map(str, rids)),
                    "the last block chosen and the first left out" if out < 0 else f"the numbers of block {out} and block {into}", _READ["n"])
    return n


def keep(logits: torch.Tensor, ids: torch.Tensor, fb: Any) -> None:
    """Behind the top-k of a prompt's pass, for the sketch its window may belong to."""
    T._HERE.edge = None
    least = T._number(SKETCH_ENV, 0)
    if least <= 0 or int(ids.shape[0]) < 1 or not _of_a_prompt(fb):
        return
    try:
        at = ids.long().clamp_min(0)
        last, j = logits.gather(1, at).min(1)
        first, other = logits.scatter(1, at, float("-inf")).max(1)
        T._HERE.edge = (torch.stack([at.gather(1, j[:, None])[:, 0], other], 1).to(torch.int16), torch.stack([last, first], 1).to(torch.float32))
    except Exception as exc:  # noqa: BLE001 -- an instrument
        T._say_once(f"FORMHP-ROUTE-EDGE: a pass without its edges: {type(exc).__name__}: {str(exc)[:200]}")


def take(rows: int) -> Any:
    """(ids ``[rows, 2]``, logits ``[rows, 2]``) of the router that ran last on this thread, for the window of ``rows`` rows that opens behind it; None where it was another number of rows (a pass in several ranges
    routes them one by one). The reader holds the ids against the ones the window asked for."""
    got, T._HERE.edge = getattr(T._HERE, "edge", None), None
    return got if got is not None and int(got[0].shape[0]) == int(rows) else None
