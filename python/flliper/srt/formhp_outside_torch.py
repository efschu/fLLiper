"""FORMHP-OUTSIDE-TORCH (strand 4, formhp-outtorch-1103): a decision-free instrument -- the card's bytes OUTSIDE the torch allocator
(``cudaMemGetInfo`` used - ``torch.cuda.memory_reserved``; the ledger's ``outside-torch``) before and after each of the first
ROUNDS prefill rounds of the process (rank 0, the host card).

Why: the 5090 hit NEAR-OOM at round 0 in three boots in a row with the
same unbooked spike -- 230an free 267 MiB delta +1542 outside-torch 1438; 230ao3 free 213 delta +1597 outside 1324;
230ap2 free 123 delta +1686 outside 1292 -- before any WIDEN-PEAK sample exists. Hypothesis: lazy CUDA module loading
(CUDA 12 default, no CUDA_MODULE_LOADING in the boot env) + first-call workspaces of the prefill kernels. This line measures the
growth per round; with it, (a) books the first prefill's outside-torch growth from the previous boot of the same form/card.

No device sync, no decision: one cudaMemGetInfo + one allocator read per window edge, three rounds, then off. Switch
``FLLIPER_FORMHP_OUTSIDE_TORCH_LOG`` (default on)."""

from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

ROUNDS = 3
MIB = 1 << 20
_ST: Dict[str, object] = {"seen": 0, "before": None, "rows": [], "begun": 0}


def enabled() -> bool:
    return str(os.environ.get("FLLIPER_FORMHP_OUTSIDE_TORCH_LOG", "1")).strip().lower() not in ("0", "false", "off", "no")


def _read() -> Optional[tuple]:
    try:
        import torch

        free, total = torch.cuda.mem_get_info()
        reserved = int(torch.cuda.memory_reserved())
        return int(total) - int(free), reserved, int(free)
    except Exception:  # noqa: BLE001 -- no device: nothing to log
        return None


def _host(rank: object) -> bool:
    """formhp-outtorch-1103 v5 (review A4): the docstring's "rank 0, the host card" is checked, not assumed -- a peer's clock
    (rank 1 / 2) neither logs nor uses up the three rounds."""
    try:
        return int(rank) == 0
    except Exception:  # noqa: BLE001 -- an unreadable rank is not the host
        return False


def begin(round_no: int, rank: object = 0) -> None:
    if not _host(rank):
        return
    _ST["begun"] = int(_ST["begun"]) + 1   # v6: the host's prefill rounds so far (read by in_first_rounds, also with the log off)
    if not enabled() or int(_ST["seen"]) >= ROUNDS:
        return
    _ST["before"] = (int(round_no), _read())


def end(round_no: int, tokens: int, rank: object = 0) -> Optional[str]:
    if not enabled() or not _host(rank) or int(_ST["seen"]) >= ROUNDS or _ST["before"] is None:
        return None
    r0, b = _ST["before"]
    _ST["before"] = None
    a = _read()
    if b is None or a is None:
        return None
    _ST["seen"] = int(_ST["seen"]) + 1
    out_b, out_a = (b[0] - b[1]) / MIB, (a[0] - a[1]) / MIB
    rows: List = _ST["rows"]  # type: ignore[assignment]
    rows.append((int(round_no), out_b, out_a))
    line = (f"FORMHP-OUTSIDE-TORCH round={int(round_no)} n={_ST['seen']}/{ROUNDS} tokens={int(tokens)} outside_before={out_b:.0f} "
            f"outside_after={out_a:.0f} grow={out_a - out_b:+.0f} MiB torch_reserved {b[1] / MIB:.0f}->{a[1] / MIB:.0f} free "
            f"{b[2] / MIB:.0f}->{a[2] / MIB:.0f} MiB (outside-torch = cudaMemGetInfo used - torch reserved, the ledger's figure; "
            f"formhp-outtorch-1103: the first rounds' non-torch growth -- decision-free)")
    logger.info("%s", line)
    return line


def in_first_rounds() -> bool:
    """formhp-widenfit-1103 v6 (review of v5, 3): the host card is in one of its first ROUNDS prefill rounds (or none began yet) --
    the window whose outside-torch spike (lazy module loads, first-call workspaces: 230an / 230ao3 / 230ap2 round 0) this line measures.
    The chunk-width line does not count a NEAR-OOM there as the width's HARM."""
    return int(_ST["begun"]) <= ROUNDS


def reset_for_tests() -> None:
    _ST["seen"], _ST["before"], _ST["rows"], _ST["begun"] = 0, None, [], 0
