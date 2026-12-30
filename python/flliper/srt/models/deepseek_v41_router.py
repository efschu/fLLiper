# SPDX-License-Identifier: Apache-2.0
"""What DeepSeek-V4.1's routers add to their scores before they pick (``layers.N.ffn.gate.bias``), as the model was published.

The published checkpoint has it in F32, its EXL3 export in F16. The values of a block lie close together and far from zero -- 9.6 to 9.9 in the first block, 57.2 to 57.6 in the last --, so F16 rounds them by up to 0.004, in the last
block by up to 0.015, and the sixth and the seventh expert of a token are 0.014 (block 9) and 0.023 (block 20) apart in the median. Counted over 240 tokens of real text, the rounded values pick another expert at 15 and 14 of 1 440
places of these two blocks, in one token of eighteen. So the exact ones are kept here, 61 KiB (``deepseek_v41_router_bias.safetensors``, MIT), and stand in for a checkpoint's wherever its own are exactly these, rounded to F16."""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional

import torch

logger = logging.getLogger(__name__)

#: fp32 = the published values (default); fp16 = the checkpoint's own, as every version before had them
ENV = "FLLIPER_DS41_ROUTER_BIAS"
FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "deepseek_v41_router_bias.safetensors")
_TABLE: Dict[str, torch.Tensor] = {}
#: what became of the biases this process has loaded: (published, as they were in F16, as they were in F32)
_SEEN = {"exact": 0, "rounded": 0, "own": 0}


def _table() -> Dict[str, torch.Tensor]:
    if not _TABLE:
        from safetensors.torch import load_file

        _TABLE.update(load_file(FILE))
    return _TABLE


def is_bias(name: str) -> bool:
    return name.startswith("layers.") and name.endswith(".ffn.gate.bias")


def wanted() -> bool:
    v = str(os.environ.get(ENV, "") or "fp32").strip().lower()
    if v not in ("fp32", "fp16"):
        raise ValueError(f"{ENV}={v!r} (fp32: the published values | fp16: the checkpoint's own)")
    return v == "fp32"


def exact(name: str, t: torch.Tensor) -> torch.Tensor:
    """``t`` = the checkpoint's tensor ``name`` -> what the model reads instead: the published values in fp32 where ``t`` is a router's bias in F16 that is exactly them, rounded; else ``t``."""
    if not is_bias(name):
        return t
    if t.dtype != torch.float16:
        _SEEN["own"] += 1
        return t
    if wanted():
        own = _table().get(name)
        if own is not None and own.shape == t.shape and torch.equal(own.to(torch.float16), t.cpu()):
            _SEEN["exact"] += 1
            return own.to(t.device)
    _SEEN["rounded"] += 1
    return t


class Turned:
    """The host's biases follow :data:`ENV` while the server runs (the switch file), from the next prompt on: ``plain`` = the text model's tensors by name, whose published values this process has put in place. The recorded rounds
    read these very tensors, so they are written over where they lie, with no round under way."""

    def __init__(self, plain: Dict[str, torch.Tensor]):
        table = _table() if any(is_bias(n) for n in plain) else {}
        self.mine = [(t, table[n].to(t.device)) for n, t in plain.items() if is_bias(n) and n in table and t.dtype == torch.float32 and t.shape == table[n].shape
                     and torch.equal(t.to(torch.float16), table[n].to(t.device, torch.float16))]
        self.now, self.said = wanted(), ""

    def look(self) -> bool:
        """In front of a prompt; -> it has been turned, and the log says to what."""
        try:
            want = wanted()
        except ValueError as exc:                                # (a word nobody knows in the switch file ends no prompt)
            want, said = self.now, str(exc)
            if said != self.said:
                self.said = said
                logger.warning("DS41 router bias: %s, as before: %s", "fp32" if want else "fp16", said)
        if want == self.now or not self.mine:
            return False
        with torch.no_grad():
            for t, exact_ in self.mine:
                t.copy_(exact_ if want else exact_.to(torch.float16))
        self.now = want
        n = len(self.mine)
        logger.info("%s", line({"exact": n, "rounded": 0, "own": 0} if want else {"exact": 0, "rounded": n, "own": 0}) + ", turned while the server runs")
        return True


def line(seen: Optional[Dict[str, int]] = None) -> str:
    """One line for the log. It begins with ``DS41 router bias: fp32`` or ``DS41 router bias: fp16`` -- measurements read that."""
    n: Dict[str, Any] = dict(_SEEN if seen is None else seen)
    if n["rounded"]:
        why = f"{ENV}=fp16" if not wanted() else "they are not the published values rounded: another model's"
        return f"DS41 router bias: fp16, {n['rounded']} blocks as the checkpoint has them ({why})" + (f", {n['exact'] + n['own']} in fp32" if n["exact"] + n["own"] else "")
    return f"DS41 router bias: fp32, {n['exact']} blocks with the published values, {n['own']} as the checkpoint has them ({ENV}=fp16 = the rounded ones)"
