# SPDX-License-Identifier: Apache-2.0
"""qwen-v100-1223 (FORMHP-QSA-BESIDE): the attention's cell selection beside its projections -- on which stream it runs, which kernels may serve there, and the line that says what the attention waits.

WHAT WENT WRONG (ten starts of 23.12.2026, FORMHP-DENSECLOCK-FINE ``attn_block.indexer_join``): the attention waited 4 - 7 us a layer for its cells in six of them, 16 - 18 us in four, every layer and every
round of a start alike. The start's race over the selection's first product (its q and k, 640 x 2560: FORMHP-BF16-GEMV) had ended "no winner, cuBLAS keeps serving" in exactly those four: half a microsecond
apart alone, twenty beside the projections (card probe 23.12.). cuBLAS's kernel for it does not get onto the card before the projections have handed out their last block.
Two rules:
  * the selection goes first (:func:`stream`): it runs at the greatest priority, the chain one below it, as in Basalt (deepseek41/ops_kernels.cpp:21). Then it does not matter which kernel won the race.
  * the projections keep the kernel that was timed BESIDE a selection (:func:`projections`): the streaming one (FORMHP-BF16-ROWS) is the faster alone, 40.7 us against 44.2, but its blocks hold all of the
    card until they are through. From the fork until the attention can begin, 8 rows, weights from memory: cuBLAS 48.2 - 49.4 us, the streaming kernel 58.4 - 61.6 with these ranks, 61.1 - 68.1 with the old.
    ``FLLIPER_FORMHP_BF16_ROWS_BESIDE=1`` lets it serve there all the same.

``FORMHP-QSA-BESIDE fast|SLOW``: at the start's first timed round and whenever it changes -- what the attention waits, by which ranks and kernels."""
from __future__ import annotations

import contextlib
import logging
import time
from typing import Any, Dict, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

MARK = "FORMHP-QSA-BESIDE"
#: the wait counts as slow from this share of the projections' own time on. The ten starts above, 8 rows, projections 34 us: 4 - 7 us the fast ones, 16 - 18 the slow ones
SLOW_SHARE = 0.35
SAY_AGAIN_S = 60.0


class _State:
    def __init__(self) -> None:
        self.ranks: Optional[Tuple[int, int]] = None              # (chain, selection) of the graphs recorded last
        self.shapes: Dict[str, Tuple[int, int]] = {}              # "projections" / "selection" -> the weight's (rows, columns)
        self.rows = 0                                             # of the widest window recorded
        self.card = 0
        self.slow: Optional[bool] = None
        self.said_t = -1e18


_S = _State()


def reset_for_tests() -> None:
    global _S
    _S = _State()


def _shape(linear: Any) -> Optional[Tuple[int, int]]:
    w = getattr(linear, "weight", None)
    return (int(w.shape[0]), int(w.shape[1])) if w is not None and w.dim() == 2 else None


def stream(layer: Any, hidden_states: torch.Tensor) -> Any:
    """The stream the selection of ``layer`` runs on beside the chain (``layer.alt_stream`` where the round has no ranks of its own)."""
    from flliper.srt import formhp_pdconc

    st = formhp_pdconc.branch_stream(hidden_states.device) or layer.alt_stream
    try:
        _S.ranks = tuple(int(getattr(s, "priority", 0) or 0) for s in (torch.cuda.current_stream(), st))
        _S.rows, _S.card = max(_S.rows, int(hidden_states.shape[0])), int(hidden_states.device.index or 0)
        for name, lin in (("projections", getattr(layer, "qkv_proj", None)), ("selection", getattr(getattr(layer, "indexer", None), "index_qk_proj", None))):
            shape = _shape(lin)
            if shape is not None:
                _S.shapes[name] = shape
    except Exception:  # noqa: BLE001 -- only what the line says
        pass
    return st


@contextlib.contextmanager
def projections(beside: bool):
    """Around the layer's projections: with a selection beside them they keep the kernel that is the faster there."""
    if not beside:
        yield
        return
    from flliper.srt.layers.quantization import formhp_bf16_gemv as gemv

    before, gemv.BRANCH_BESIDE[0] = gemv.BRANCH_BESIDE[0], True
    try:
        yield
    finally:
        gemv.BRANCH_BESIDE[0] = before


def note(qkv_us: float, join_us: float, *, now: Optional[float] = None) -> None:
    """The timed rounds' medians (FORMHP-DENSECLOCK-FINE): the projections, and what the attention waited behind them. Never raises."""
    try:
        t, slow = time.monotonic() if now is None else now, join_us > SLOW_SHARE * qkv_us
        if slow is _S.slow or (_S.slow is not None and t - _S.said_t < SAY_AGAIN_S):
            return
        _S.slow, _S.said_t = slow, t
        from flliper.srt.layers.quantization import formhp_bf16_gemv as gemv

        by = []
        for name, (n, k) in sorted(_S.shapes.items()):
            with projections(name == "projections"):
                by.append(f"{name} {n} x {k}: " + ", ".join(f"{gemv.served(n, k, r, _S.card)} at {r} rows" for r in (8, 64) if r <= max(8, _S.rows)))
        logger.log(logging.WARNING if slow else logging.INFO, "%s %s: the attention waits %.1f us for its cells behind %.1f us of projections (priorities: chain %s, selection %s; %s)", MARK,
                   "SLOW" if slow else "fast", join_us, qkv_us, *(_S.ranks or ("?", "?")), "; ".join(by) or "kernels unknown")
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.debug("%s: %s: %s", MARK, type(exc).__name__, exc)


__all__ = ["stream", "projections", "note", "MARK"]
