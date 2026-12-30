# SPDX-License-Identifier: Apache-2.0
"""qwen-v100-1223 (FORMHP-QSA-UNION), an instrument: how much NEIGHBOURING prompt rows share of the cells they attend to.

The rows kernel of a prompt pass loads every row's own 2051 cells of K and V: 2.2 MB a row and layer, 373 GB in a pass of 14336 rows, 193 ms of card time in every such pass of 23.12. whatever the
prefix (PREFILLCLOCK attn_launch) -- 45 TFLOPS of products behind 1.9 TB/s of loads. A kernel in which a tile of neighbouring rows walks the UNION of its cells once (Basalt's qsa_prompt_union after
NInfer's block_union: eight rows; written for 16 query heads, we have 24) pays exactly if that union is much smaller than the rows' sum. Nobody has measured it. This says it, from live passes:

    FORMHP-QSA-UNION rows=8192 k=2051 calls=65 | 8 rows: 1.62x (max 2.10) = 4.9 of 8 shared | 16 rows: ... | 32 rows: ...

``x`` = cells of the union / cells of one row, over 8 tiles spread over the pass. One call in ``EVERY`` is sampled; the counts stay on the card and are read when a later call finds them done.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import torch

logger = logging.getLogger(__name__)

TAG = "FORMHP-QSA-UNION"
MIN_ROWS = 1024
EVERY = 64
TILES = 8      # the widest count sorts 8 x 32 x 2051 cells: ~12 MB for a moment, out of what the pass holds anyway
WIDTHS = (8, 16, 32)

_ST: Dict[str, Any] = {"calls": 0, "open": None, "failed": False}


def union_cells(rows: torch.Tensor, width: int, tiles: int = TILES) -> torch.Tensor:
    """[tiles] int64: how many different cells ``width`` neighbouring rows of ``rows`` [Tq, k] (-1 = none) use together, for tiles spread evenly over the rows."""
    tq = int(rows.shape[0])
    at = torch.linspace(0, tq - width, tiles, device=rows.device).long()
    s = rows[(at[:, None] + torch.arange(width, device=rows.device)[None, :]).reshape(-1)].reshape(tiles, -1).sort(-1).values
    return ((s[:, 1:] != s[:, :-1]) & (s[:, 1:] >= 0)).sum(-1) + (s[:, 0] >= 0).long()


def line(rows: int, k: int, calls: int, counts: List[List[int]], widths=WIDTHS) -> str:
    out = []
    for w, c in zip(widths, counts):
        mean = sum(c) / len(c) / k
        out.append(f"{w} rows: {mean:.2f}x (max {max(c) / k:.2f}) = {w / max(mean, 1e-9):.1f} rows a loaded cell")
    return f"{TAG} rows={rows} k={k} calls={calls} | " + " | ".join(out)


def note(rows: torch.Tensor) -> Optional[str]:
    """One launch of the rows kernel over ``rows`` [Tq, k]. Never raises into a pass."""
    st = _ST
    if st["failed"] or int(rows.shape[0]) < MIN_ROWS:
        return None
    try:
        if rows.is_cuda and torch.cuda.is_current_stream_capturing():
            return None
        said = None
        if st["open"] is not None:
            host, done, tq, k, calls = st["open"]
            if done is None or done.query():
                said = line(tq, k, calls, host.tolist())
                st["open"] = None
                logger.info(said)
        st["calls"] += 1
        if st["calls"] % EVERY == 1 and st["open"] is None:
            with torch.no_grad():
                got = torch.stack([union_cells(rows, w) for w in WIDTHS])
            if rows.is_cuda:
                from flliper.srt.formhp_capture_gate import gated_pin

                host = gated_pin(torch.empty, got.shape, dtype=got.dtype, what="qsa.union_probe")
                host.copy_(got, non_blocking=True)
                done = torch.cuda.Event()
                done.record()
            else:
                host, done = got, None
            st["open"] = (host, done, int(rows.shape[0]), int(rows.shape[1]), st["calls"])
        return said
    except Exception as exc:  # noqa: BLE001 -- an instrument
        st["failed"] = True
        logger.warning("%s off: %s: %s", TAG, type(exc).__name__, exc)
        return None
