# SPDX-License-Identifier: Apache-2.0
"""FORMHP-ROUTER-F32 (qwen-1226): the ten experts of a row are picked from the router's scores in float32, not from scores rounded to BF16.

WHAT IT IS ABOUT. The router's scores are a BF16 GEMM: summed in float32, written in BF16. Near the border that is coarse. Of the choices between the tenth and the eleventh expert of a layer 23 % are exact ties and another 50 %
lie one step of BF16 apart (94602ccf9b, 1 717 rows), and which of two such neighbours gets in then hangs on roundings far in front of the router: between two runs of the same prompt a row takes another expert in 19 of 48 layers.
In float32 the border is as fine as the sums are.

WHAT IT CHANGES. The weights stay what they are, BF16 as in the checkpoint; only the rounding behind the sum falls away. That is MORE exact than the published model code, which writes the scores in the model's dtype (BF16),
takes the softmax of them in float32 and picks behind it -- and it changes which experts compute. So it is OFF until it was measured and wanted: ``FLLIPER_FORMHP_ROUTER_F32=1`` (live, the switch file). A tie goes to the expert
with the lowest number, as everywhere here.

WHERE. The router runs in two places of the host card, and both follow the switch as the server runs:

* a prompt's pass from Python (:func:`logits`, asked by the host's route step);
* the fused read of the hyper-connection (``hc_read_fused``, up to 64 rows: the recorded rounds of an answer and the short rests of a prompt). It reads a word in the card's memory (``set_router_f32``), so a recorded round
  follows without being recorded again. :func:`follow` writes it in front of the next pass.

A recorded PROMPT pass (``formhp_pfgraph``, 96 and 128 rows) has its router recorded with it: it is replayed while the switch stands as it stood then, else such a pass runs from Python. A PF2b stage has a router of its own and
rounds as before."""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional

import torch

logger = logging.getLogger(__name__)

MARK, ENV = "FORMHP-ROUTER-F32", "FLLIPER_FORMHP_ROUTER_F32"
_ST: Dict[str, Any] = {"told": False, "recorded": None, "wrong": ""}


def on() -> bool:
    return not _ST["wrong"] and str(os.environ.get(ENV, "") or "0").strip().lower() not in ("0", "off", "false", "no")


def note_selftest(wrong: str) -> None:
    """The fused read's boot self-test ran with unrounded scores, too: '' or what was wrong. Then the switch does nothing, in neither of the two places: they must pick alike."""
    if wrong and not _ST["wrong"]:
        logger.error("%s SELFTEST FAILED (%s): the scores stay rounded to BF16, whatever %s says", MARK, wrong, ENV)
    _ST["wrong"] = str(wrong or "")


def logits(gate: Any, h: torch.Tensor) -> Optional[torch.Tensor]:
    """The scores as they were summed; None: this router is none of ours (no plain BF16 matrix without a bias)."""
    w = getattr(gate, "weight", None)
    if not isinstance(w, torch.Tensor) or w.dim() != 2 or w.dtype != torch.bfloat16 or h.dtype != torch.bfloat16 or getattr(gate, "bias", None) is not None:
        return None
    x = h.reshape(-1, h.shape[-1])
    return torch.mm(x, w.t(), out_dtype=torch.float32) if x.is_cuda else torch.mm(x.float(), w.t().float())


def _capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def scores(gate: Any, h: torch.Tensor) -> torch.Tensor:
    """The route step's: what the ten are picked from. A pass that is being recorded keeps in mind how the switch stood."""
    if _capturing():
        _ST["recorded"] = on()
    got = logits(gate, h) if on() else None
    return gate(h)[0] if got is None else got


def replays() -> bool:
    """Does what was recorded pick like the switch says?"""
    return _ST["recorded"] is None or _ST["recorded"] == on()


def follow() -> bool:
    """The scheduler's thread, in front of a pass or a round it launches: a change of the switch reaches the recorded rounds. -> True: it changed. (While a C++ RUN is under way it reaches them with the next launch from here.)"""
    want = on()
    if want == _ST["told"]:
        return False
    from flliper.srt.layers import hc_read_fused as hr

    n, _ST["told"] = hr.set_router_f32(want), want
    logger.info("%s %s: the experts are picked from the router's scores %s (%d workspaces of the recorded rounds told%s)", MARK, "ON" if want else "OFF", "in float32, as they were summed" if want else "rounded to BF16, as in the "
                "published code", n, "" if replays() else "; the recorded prompt passes are not replayed: their router was recorded the other way")
    return True
