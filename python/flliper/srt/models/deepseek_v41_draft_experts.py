# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1's drafter with a part of its experts: a block keeps those of its 128 on the card that are asked for, its router picks among them, and what the others took goes to experts of the text model. Every
token is still decided by the text model's own round (its drafts stand or fall there): the answers are the same, only how many drafts stand can differ.

WHICH ONES. The routers' picks are counted while the server runs, over all 128 (:class:`Picks`), and the count goes into a file for the next start (``ds41-draft-experts.json`` beside the other learned values, under the
checkpoint's fingerprint; formhp_stream_learn.Shelf). Each block keeps the least experts that hold 99 % of its picks. From :data:`ENOUGH` picks a block on: one text alone does not get there soon (:data:`TEXT`), old
counts fade (:data:`FULL`).

WITHOUT A FILE more of them stay (:data:`FIRST`), in the order of :data:`SEEN` and :data:`RANKING`. One start had the first 32 of Basalt's ranking alone, and that does not fit this checkpoint: they held
54 / 56 / 49 % of 236,745 picks, the 32 most picked ones 78 / 86 / 96 %, and a round gave 1.93 tokens where all of them gave 2.50. Texts differ: of a stretch of code the best 32 of what came before hold
61 / 68 / 95 % at the most.

Third-party: Basalt v0.10.0 (MIT, Copyright (c) 2026 Jesus Gulfo): the idea and the ranking below (``--draft-experts 32``, docs/models/deepseek41.md; data/profiles/deepseek41-dspark-3x128.prof)."""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Hashable, List, Mapping, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

#: what a block of the drafter keeps: "99%" = the least experts that hold so much of its picks, a number = so many, 0 or as many as there are = all. Read where the plan is made and while the weights are loaded
ENV, DEFAULT = "FLLIPER_DS41_DRAFT_EXPERTS", "99%"
#: picks a block of one conversation that count in full (512 rounds; what comes behind them counts less and less), from how many on the count decides, how many are remembered
TEXT = 7680
ENOUGH, FULL = 4 * TEXT, 64 * TEXT
#: experts a block without a count, and what that start asked for and did not have (its lines "DS41 drafter experts", the last one first)
FIRST = (96, 80, 48)
SEEN: Tuple[Tuple[int, ...], ...] = (
    (86, 99, 124, 34, 109, 31, 15, 38, 74, 88, 63, 11, 79, 54, 83, 21, 102, 45, 108, 23, 115, 20, 56, 42, 77),
    (6, 53, 55, 27, 38, 45, 37, 111, 31, 97, 64, 118, 77, 36, 7, 41, 110, 123, 51, 18, 71, 108, 43, 34, 116),
    (20, 79, 119, 110, 48, 13, 67, 47, 11, 59, 21, 66, 85, 94),
)
#: a block's experts as Basalt ranks them, the most routed first
RANKING: Tuple[Tuple[int, ...], ...] = (
    (97, 8, 19, 33, 85, 43, 36, 117, 68, 47, 67, 93, 92, 17, 72, 5, 95, 123, 3, 61, 2, 101, 121, 110, 62, 27, 14, 65, 71, 24, 73, 70, 23, 63, 64, 115, 59, 34, 96, 109, 11, 124, 15, 79, 58,
     26, 39, 113, 66, 51, 99, 54, 77, 57, 13, 49, 100, 74, 35, 21, 88, 60, 4, 126, 20, 89, 106, 46, 76, 98, 108, 6, 31, 87, 118, 75, 48, 112, 119, 111, 50, 83, 90, 22, 105, 38, 42, 102, 52,
     30, 78, 80, 82, 114, 125, 120, 53, 28, 0, 56, 55, 107, 16, 122, 86, 69, 7, 45, 9, 29, 41, 104, 32, 37, 1, 10, 12, 18, 25, 40, 44, 81, 84, 91, 94, 103, 116, 127),
    (121, 98, 109, 61, 113, 126, 58, 78, 24, 56, 114, 82, 26, 79, 63, 62, 29, 100, 25, 52, 10, 66, 76, 49, 89, 122, 115, 90, 32, 19, 28, 11, 45, 97, 27, 36, 1, 68, 22, 111, 53, 123, 21, 39,
     30, 77, 101, 41, 37, 107, 64, 110, 18, 31, 47, 80, 118, 102, 124, 23, 43, 125, 116, 42, 55, 112, 60, 96, 120, 75, 12, 35, 20, 108, 51, 6, 7, 127, 57, 74, 70, 4, 44, 5, 103, 38, 46, 71,
     83, 3, 50, 95, 0, 2, 8, 9, 13, 14, 15, 16, 17, 33, 34, 40, 48, 54, 59, 65, 67, 69, 72, 73, 81, 84, 85, 86, 87, 88, 91, 92, 93, 94, 99, 104, 105, 106, 117, 119),
    (19, 101, 58, 98, 97, 81, 17, 103, 127, 78, 6, 80, 9, 122, 16, 53, 12, 39, 120, 102, 111, 27, 83, 82, 96, 84, 88, 14, 49, 15, 93, 51, 21, 20, 13, 114, 67, 87, 112, 77, 38, 118, 79, 91,
     47, 119, 110, 48, 94, 52, 69, 59, 1, 24, 54, 11, 35, 40, 46, 66, 0, 2, 3, 4, 5, 7, 8, 10, 18, 22, 23, 25, 26, 28, 29, 30, 31, 32, 33, 34, 36, 37, 41, 42, 43, 44, 45, 50, 55, 56, 57, 60,
     61, 62, 63, 64, 65, 68, 70, 71, 72, 73, 74, 75, 76, 85, 86, 89, 90, 92, 95, 99, 100, 104, 105, 106, 107, 108, 109, 113, 115, 116, 117, 121, 123, 124, 125, 126),
)


def asked() -> Tuple[Optional[float], int]:
    """(share of the picks, None = a number is asked for; that number)."""
    raw = os.environ.get(ENV, "").strip() or DEFAULT
    return (min(1.0, max(0.0, float(raw[:-1]) / 100.0)), 0) if raw.endswith("%") else (None, max(0, int(raw)))


def shelf(model_dir: str) -> Any:
    """The checkpoint's entry in the file (``read()``, ``put()``); None = no checkpoint to name."""
    from flliper.srt import formhp_tier_cost as tc
    from flliper.srt.layers.moe.formhp_stream_learn import Shelf

    key = tc.model_fingerprint(model_dir, experts=False) if model_dir else ""      # (its experts are the model folder's own, whatever folder the routed ones come from)
    return Shelf(key, path=tc.store_path_info(name="ds41-draft-experts.json", file_env="")[0]) if key else None


def learned(shelf: Any, blocks: int, n: int) -> List[List[float]]:
    """The picks of earlier starts, a row a block; zeros where there are none, or none of this form."""
    try:
        rows = [[float(v) for v in r] for r in ((None if shelf is None else shelf.read()) or {}).get("picks") or ()]
        if [len(r) for r in rows] == [n] * blocks and all(0.0 <= v < 1e12 for r in rows for v in r):                     # (far beyond FULL: no count)
            return rows
    except Exception as exc:  # noqa: BLE001 -- the list below serves
        logger.warning("DS41 drafter experts: what earlier starts counted is not read: %s: %s", type(exc).__name__, exc)
    return [[0.0] * n for _ in range(blocks)]


def places(row: Sequence[float], share: float) -> int:
    """The least experts that hold ``share`` of a block's picks."""
    left, k = share * sum(row), 0
    for v in sorted(row, reverse=True):
        if left <= 1e-6 * sum(row):
            break
        left, k = left - v, k + 1
    return k


def kept(settings: Mapping[str, Any], picks: Sequence[Sequence[float]] = ()) -> Tuple[Tuple[Tuple[int, ...], ...], str]:
    """Of every block of the drafter the experts that stand on the card, in ascending order (= their places there), and why these. ``settings`` = the checkpoint's ``text_config``; ``picks`` = :func:`learned`."""
    blocks, n = int(settings["num_nextn_predict_layers"]), int(settings.get("dspark_n_routed_experts", 0))
    (share, k), all_ = asked(), (tuple(range(n)),) * blocks
    if share is None and not 0 < k < n:
        return all_, f"{ENV}={k}"
    least, know = min((sum(r) for r in picks), default=0.0), (blocks, n) == (len(RANKING), len(RANKING[0]))
    if least >= ENOUGH:
        orders = [sorted(range(n), key=lambda e, r=r: -r[e]) for r in picks]
        many, why = [k if share is None else places(r, share) for r in picks], f"by {least:.0f} picks a block of earlier starts"
    elif know:
        orders, many = [list(dict.fromkeys(s + r)) for s, r in zip(SEEN, RANKING)], FIRST if share is None or share < 1.0 else (n,) * blocks
        many, why = [k] * blocks if share is None else many, f"the first list, {least:.0f} picks a block of earlier starts are too few"
    else:
        return all_, f"all until {ENOUGH} picks a block are counted, {least:.0f} so far"
    top = max(1, int(settings["dspark_num_experts_per_tok"]))
    return tuple(tuple(sorted(o[: max(top, m)])) for o, m in zip(orders, many)), f"{ENV}={k if share is None else f'{100 * share:g}%'}, {why}"


_CHOSEN: Dict[Tuple[str, str], Tuple[Tuple[Tuple[int, ...], ...], str]] = {}


def chosen(settings: Mapping[str, Any], model_dir: str) -> Tuple[Tuple[Tuple[int, ...], ...], str]:
    """:func:`kept` by the file, asked once a process: the plan books what the loader reads (the server writes the file while it runs)."""
    at = (str(model_dir), os.environ.get(ENV, ""))
    if at not in _CHOSEN:
        _CHOSEN[at] = kept(settings, learned(shelf(model_dir), int(settings["num_nextn_predict_layers"]), int(settings.get("dspark_n_routed_experts", 0))))
    return _CHOSEN[at]


def beside_bytes(settings: Mapping[str, Any], keep: Sequence[Sequence[int]]) -> int:
    """What stands on the card besides the drafter's own tensors: the routers' rows of those that stay, in fp32 (the whole routers stay for the count), and the count."""
    n = int(settings.get("dspark_n_routed_experts", 0))
    return sum(4 * len(k) * (int(settings["hidden_size"]) + 1) for k in keep if len(k) < n) + 8 * n * len(keep)


def expert_of(name: str) -> Optional[Tuple[int, int]]:
    """(block, expert) of a tensor of the drafter's routed experts, else None."""
    p = name.split(".")
    return (int(p[1]), int(p[4])) if len(p) > 5 and p[0] == "mtp" and p[2] == "ffn" and p[3] == "experts" else None


def stays(name: str, keep: Sequence[Sequence[int]]) -> bool:
    """Is a tensor of the drafter read at all?"""
    at = expert_of(name)
    return at is None or at[1] in keep[at[0]]


class Picks:
    """Which experts the drafter's routers would pick if all were there: counted on the card in every round (recorded with it), told with the proposals, kept for the next start (``shelf``)."""

    def __init__(self, keep: Sequence[Sequence[int]], experts: int, top_k: int, routers: Sequence[torch.Tensor], device: Any, shelf: Any = None):
        self.shelf, self.picks = shelf, learned(shelf, len(keep), int(experts))
        self._told, self._text = [[0] * int(experts) for _ in keep], (None, 0)
        self.keep, self.n, self.k = [list(k) for k in keep], int(experts), int(top_k)
        self.count = torch.zeros((len(self.keep), self.n), dtype=torch.int64, device=device)
        #: a block's whole router where a part of its experts is there; None = its own picks say it
        self.routers = [None if len(k) == self.n else w for k, w in zip(self.keep, routers)]
        self.even, self.ones = torch.zeros(self.n, dtype=torch.float32, device=device), torch.ones(64, dtype=torch.int64, device=device)

    def hear(self, block: int, x: torch.Tensor, ids: torch.Tensor) -> None:
        w = self.routers[block]
        if w is not None:
            from flliper.srt.models import deepseek_v41 as D
            from flliper.srt.models import deepseek_v41_kernels as K

            ids = K.route(K.score(x, w), self.even, self.k, 1.0)[0] if D.small(x) else (x.float() @ w.float().T).topk(self.k, -1).indices
        flat = ids.flatten()
        self.count[block].scatter_add_(0, flat, self.ones[: flat.numel()] if flat.numel() <= self.ones.numel() else torch.ones_like(flat))

    def rows(self, count: Sequence[float]) -> List[List[int]]:
        """The table as told, block after block."""
        return [[int(v) for v in count[b * self.n: (b + 1) * self.n]] for b in range(len(self.keep))]

    def learn(self, count: Sequence[float], text: Hashable = None) -> None:
        """What was picked since the last call goes to the picks of earlier starts and into the file; ``text`` = whose it is, as far as one can tell from the last round."""
        rows, was = self.rows(count), self._told
        new = [[max(0, v - w) for v, w in zip(r, q)] for r, q in zip(rows, was)]
        n, self._told = max(map(sum, new), default=0), rows
        if not n or self.shelf is None:
            return
        self._text = (text, n + (self._text[1] if self._text[0] == text else 0))
        w = min(1.0, TEXT / self._text[1])
        for r, q in zip(self.picks, new):
            more = [a + w * v for a, v in zip(r, q)]
            fade = min(1.0, FULL / max(1.0, sum(more)))
            r[:] = [v * fade for v in more]
        self.shelf.put({"picks": [[round(v, 1) for v in r] for r in self.picks]})

    def said(self, count: Sequence[float]) -> str:
        """The line of ``count`` (in front of :meth:`learn`: the picks since the last line are what that has not heard yet)."""
        rows = self.rows(count)
        total = sum(map(sum, rows))
        if not total:
            return ""
        new = [[max(0, v - w) for v, w in zip(r, q)] for r, q in zip(rows, self._told)]
        most = [sorted(range(self.n), key=lambda e, r=r: -r[e])[: len(k)] for r, k in zip(rows, self.keep)]
        share = lambda pick, of: " / ".join("%.1f" % (100.0 * sum(r[e] for e in p) / max(1, sum(r))) for r, p in zip(of, pick))  # noqa: E731
        need = ", ".join(f"{s} % {'/'.join(str(places(r, s / 100.0)) for r in rows)}" for s in (90, 95, 97, 99))
        lack = " | ".join(",".join(str(e) for e in m if r[e] and e not in set(k)) or "-" for r, m, k in zip(rows, most, self.keep))
        return (f"of {total} picks of the drafter's blocks: the {'/'.join(str(len(k)) for k in self.keep)} that stand here hold {share(self.keep, rows)} % ({share(self.keep, new)} % of the {sum(map(sum, new))} since the "
                f"last line), as many of the most picked {share(most, rows)} %; experts a block for {need} of the picks; among the most picked but not here: {lack}")


def cut_routers(plain: Dict[str, torch.Tensor], keep: Sequence[Sequence[int]]) -> List[torch.Tensor]:
    """The routers' rows of the experts that stay, in their places; -> the whole routers."""
    whole = []
    for i, k in enumerate(keep):
        w, b = (f"mtp.{i}.ffn.gate.{p}" for p in ("weight", "bias"))
        whole.append(plain[w])
        if len(k) < int(plain[w].shape[0]):
            at = torch.tensor(list(k), dtype=torch.int64, device=plain[w].device)
            plain[w], plain[b] = plain[w].index_select(0, at), plain[b].index_select(0, at)
    return whole
