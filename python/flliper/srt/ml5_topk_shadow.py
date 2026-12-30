# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223 (v100): the finished top-k kernels beside this tree's own, on the scores a RUNNING
server has just computed.

Since c14 two equal runs at temperature 0 no longer give equal logits. Allowed are another pick where the k-th score is tied and another order of the same picks (the attention
then sums in another order); not allowed is another VALUE. A selection computes nothing, so its values are compared exactly, without a tolerance.

OFF unless FLLIPER_ML5_TOPK_SHADOW is set (the runtime switch file carries it): ``N`` or ``N:<any text>`` = the next N steps of a staged prefill above 8192 keys are looked at, then it
ends by itself; another text starts it again. Of such a step, :data:`ROWS` rows spread over it:

  radix   the picks the server USES against the SDSA kernel's on the same scores
  cub     the kernel of the recorded decode rounds, over the page table's width as there, against the SDSA kernel's
  twice   each of the two a second time on the same scores: does it repeat its own set, its own order?
  tie     rows where more keys have the k-th score than were picked, and the most such keys

One line at the end, an ERROR when a value differs. Numbers only, no score leaves the card. The served picks are never touched. A look waits for the card (a measuring mode) and takes
about 25 MiB for its moment."""
from __future__ import annotations

import logging
import os
from typing import Any, Callable, Dict, List, Optional

import torch

logger = logging.getLogger(__name__)

NAME = "ML5-TOPK-SHADOW"
ENV = "FLLIPER_ML5_TOPK_SHADOW"
ROWS = 4
_KEYS = ("rows", "values", "set", "again_set", "again_order")
_ST: Dict[str, Any] = {"text": "0", "left": 0}


def _fresh(text: str, left: int) -> None:
    _ST.clear()
    _ST.update(text=text, left=left, looks=0, keys=[], tied=0, tie=0, radix=dict.fromkeys(_KEYS, 0), cub=dict.fromkeys(_KEYS, 0))


def due() -> bool:
    """One read of the environment a step while it is off."""
    text = str(os.environ.get(ENV, "0") or "0").strip()
    if text != _ST["text"]:
        if _ST["left"] > 0:
            say("taken out")
        n = text.partition(":")[0]
        _fresh(text, int(n) if n.isdigit() else 0)
    return _ST["left"] > 0


def _of(scores: torch.Tensor, picks: torch.Tensor) -> torch.Tensor:
    return scores.gather(1, picks.clamp_min(0).to(torch.int64)).masked_fill(picks < 0, float("-inf")).sort(dim=1, descending=True).values


def _differ(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a != b).any(1).sum()


@torch.no_grad()
def look(scores: torch.Tensor, lens: torch.Tensor, served: torch.Tensor, radix: Callable, width: int) -> None:
    """One step: ``scores`` [R, n], ``lens`` [R] and the served picks [R, k] (positions, -1 = none); ``radix`` = the served kernel, ``width`` = the page table's."""
    from flliper.kernels.ops.elementwise import topk_flashinfer as F
    from flliper.kernels.ops.elementwise.sdsa_topk import sdsa_topk_slots

    m, n, k = int(scores.shape[0]), int(scores.shape[1]), int(served.shape[1])
    idx = torch.tensor(sorted({(i * (m - 1)) // max(1, ROWS - 1) for i in range(ROWS)}), device=scores.device)
    s, l_ = scores.index_select(0, idx), lens.index_select(0, idx)
    ours = sdsa_topk_slots(s, l_ - 1, None, k)
    best = _of(s, ours)
    order = lambda p: p.sort(dim=1).values  # noqa: E731
    again = radix(scores, lens, torch.empty_like(served))
    got: List[Optional[torch.Tensor]] = [served.index_select(0, idx), again.index_select(0, idx), F.cub_once(s, l_, int(width), k), F.cub_once(s, l_, int(width), k)]
    nums = []
    for first, second in ((got[0], got[1]), (got[2], got[3])):
        if first is None:
            nums += [torch.zeros((), dtype=torch.int64, device=s.device)] * 4
            continue
        nums += [_differ(best, _of(s, first)), _differ(order(ours), order(first)), _differ(order(first), order(second)),
                 ((first != second).any(1) & ~(order(first) != order(second)).any(1)).sum()]
    picked = (ours >= 0).sum(1, keepdim=True).clamp_min(1)
    last = best.gather(1, picked - 1)
    keys = torch.arange(n, device=s.device)[None] < l_[:, None]
    left = ((s == last) & keys).sum(1) - (best == last).sum(1)
    nums += [(left > 0).sum(), left.max()]
    v = torch.stack([x.to(torch.int64) for x in nums]).tolist()
    for i, name in enumerate(("radix", "cub")):
        if got[2 * i] is not None:
            for key, x in zip(_KEYS, [len(idx)] + v[4 * i: 4 * i + 4]):
                _ST[name][key] += x
    _ST["tied"] += v[8]
    _ST["tie"] = max(_ST["tie"], v[9])
    _ST["keys"].append(n)
    _ST["looks"] += 1
    _ST["left"] -= 1
    if _ST["left"] <= 0:
        say("done")


def say(how: str) -> str:
    part = lambda n: (f"{n} rows={_ST[n]['rows']} other_values={_ST[n]['values']} other_set={_ST[n]['set']} "  # noqa: E731
                      f"twice_other_set={_ST[n]['again_set']} twice_other_order={_ST[n]['again_order']}")
    keys = _ST["keys"] or [0]
    bad = _ST["radix"]["values"] + _ST["cub"]["values"]
    line = (f"{NAME} {how}: looks={_ST['looks']} keys={min(keys)}..{max(keys)} | {part('radix')} | {part('cub')} | tied_at_the_kth={_ST['tied']} most_left_out={_ST['tie']} "
            + ("(OTHER VALUES than the SDSA kernel's on the same scores)" if bad else "(rows of real scores against the SDSA kernel's: the picked values are equal, exactly; another set only "
               "at a tie, another order of the same picks changes the order the attention sums in)"))
    logger.log(logging.ERROR if bad else logging.INFO, line)
    _ST["left"] = 0
    return line


_fresh("0", 0)
