# SPDX-License-Identifier: Apache-2.0
"""DS41-SAID: which of a round's tokens stand, which token comes behind them and where, for all of its conversations in one launch.

WHY. Behind every round of DeepSeek-V4.1 the card works this out by itself (deepseek_v41_server._name), and the drafter begins from it, so nothing else can run meanwhile. torch takes some twenty launches of 1 to 4 us for it, 30 us of a round of
one conversation and 50 of four (traces). It is a comparison of two rows of at most 24 numbers.

WHAT. Row r of a round has token ``ids[r]`` at place ``pos[r]`` and names ``best[r]``, the token behind it. A conversation's rows are neighbours from ``at`` on, ``many`` of them, the first token known and the others drafts. A draft stands if the row in
front of it names it and all drafts in front of it stand. The row of the last one that stands names the conversation's next token.

The start holds it against torch's launches on rounds of every shape; another answer, or an error, keeps those, with a line. ``FLLIPER_DS41_SAID`` = 1 (default) | 0. Recorded with the drafter's launches, so it is read once, at the start."""

from __future__ import annotations

import logging
import os
from typing import Any, List, Optional, Sequence

import torch

logger = logging.getLogger(__name__)
MARK, ENV = "DS41-SAID", "FLLIPER_DS41_SAID"
#: rows the launch looks at from a conversation's first one on: more than a round has (deepseek_v41_server.ROUND_ROWS)
BLOCK = 32
_KERNEL: Any = None


def on() -> bool:
    return os.environ.get(ENV, "1").strip().lower() not in ("0", "false", "off", "no")


def by_torch(alone: bool, best: torch.Tensor, ids: torch.Tensor, pos: torch.Tensor, many: torch.Tensor, at: torch.Tensor, lost: Sequence[torch.Tensor], token: torch.Tensor, place: torch.Tensor, named: torch.Tensor, wide: int) -> None:
    """``best``, ``ids``, ``pos`` int64 [rows]; ``many``, ``at`` int64 [conversations]; ``lost``: the gates' counts, whose second says how many rounds did not get their rows. Written: ``token``, ``place`` [conversations], and ``named`` = ``best``,
    these two and the sum of what was lost. ``alone``: the round is of the conversation in the first place, the others' stay. ``wide`` = tokens a conversation has at the most."""
    R, ahead = int(best.shape[0]), torch.arange(int(best.shape[0]), device=best.device)
    if alone:
        W = R if int(many.shape[0]) == 1 else wide
        k = ((best[: W - 1] == ids[1: W]) & (ahead[1: W] < many[:1])).to(torch.int64).cumprod(0).sum()[None]
        token[:1].copy_(best.index_select(0, k.clamp_max(W - 1)))
        place[:1].copy_(pos[:1] + k + 1)
    else:
        rows = (at[:, None] + ahead[:wide]).clamp_max(R - 1)                    # [conversations, wide]: the rows of each
        k = ((best[rows[:, :-1]] == ids[rows[:, 1:]]) & (ahead[1: wide] < many[:, None])).to(torch.int64).cumprod(1).sum(1)
        token.copy_(best[rows.gather(1, k[:, None])[:, 0]])
        place.copy_(pos[at] + k + 1)
    named.copy_(torch.cat([best, token, place, sum((g[1:2].to(torch.int64) for g in lost), torch.zeros_like(best[:1]))]))


def _kernel() -> Any:
    global _KERNEL
    if _KERNEL is None:
        import triton
        import triton.language as tl

        @triton.jit
        def _said(best, ids, pos, many, at, lost_a, lost_b, lost_c, token, place, named, R, P, ALONE: tl.constexpr, BLOCK: tl.constexpr):
            p = tl.program_id(0)
            i = tl.arange(0, BLOCK)
            if p == P:                                                          # what every row names, and what was lost
                tl.store(named + i, tl.load(best + i, mask=i < R, other=0), mask=i < R)
                tl.store(named + R + 2 * P, tl.load(lost_a + 1).to(tl.int64) + tl.load(lost_b + 1).to(tl.int64) + tl.load(lost_c + 1).to(tl.int64))
            else:
                if ALONE:
                    first = 0 * tl.load(at)
                else:
                    first = tl.load(at + p)
                n, r = tl.load(many + p), first + i
                stands = (tl.load(best + r, mask=r < R, other=-1) == tl.load(ids + r + 1, mask=r + 1 < R, other=-2)) & (i + 1 < n)
                k = tl.min(tl.where(stands, BLOCK, i), 0)                        # (the first draft that does not: there is one, for a round has fewer rows than the block)
                t, w = tl.load(best + first + k), tl.load(pos + first) + k + 1
                if ALONE:
                    mine = p == 0
                    t = tl.where(mine, t, tl.load(token + p))
                    w = tl.where(mine, w, tl.load(place + p))
                tl.store(token + p, t)
                tl.store(place + p, w)
                tl.store(named + R + p, t)
                tl.store(named + R + P + p, w)

        _KERNEL = _said
    return _KERNEL


def by_kernel(alone: bool, best: torch.Tensor, ids: torch.Tensor, pos: torch.Tensor, many: torch.Tensor, at: torch.Tensor, lost: Sequence[torch.Tensor], token: torch.Tensor, place: torch.Tensor, named: torch.Tensor, wide: int) -> None:
    """As :func:`by_torch`. ``lost``: three of them, those that are always zero where there are fewer."""
    R, P = int(best.shape[0]), int(many.shape[0])
    a, b, c = lost
    _kernel()[(P + 1,)](best, ids, pos, many, at, a, b, c, token, place, named, R, P, ALONE=int(alone), BLOCK=BLOCK, num_warps=1)


def rounds(R: int, P: int, wide: int, device: Any, n: int, seed: int = 0) -> List[tuple]:
    """``n`` rounds as they come and as they do not: (alone, the inputs, what stood in the three outputs before)."""
    g, out = torch.Generator().manual_seed(seed), []
    pick = lambda a, e: int(torch.randint(a, e + 1, (1,), generator=g))  # noqa: E731
    for j in range(n):
        alone = P == 1 or j % 3 == 0
        parts = 1 if alone else pick(1, P)
        most = min(wide, R // parts)
        many = [pick(1, most) for _ in range(parts)] + [0] * (P - parts)
        at = [sum(many[:p]) if p < parts else 0 for p in range(P)]
        ids = torch.randint(0, 9, (R,), generator=g)
        best = torch.where(torch.rand(R, generator=g, dtype=torch.float32) < (0.5, 0.9, 1.0)[pick(0, 2)], torch.cat([ids[1:], ids[:1]]), torch.randint(0, 9, (R,), generator=g))
        pos = torch.randint(0, 1 << 20, (R,), generator=g)
        lost = [torch.tensor([pick(0, 9), pick(0, 2), 0], dtype=torch.int32) for _ in range(3)]
        was = [torch.randint(0, 99, (k,), generator=g) for k in (P, P, R + 2 * P + 1)]
        to = lambda t: t.to(device)  # noqa: E731
        out.append((alone, tuple(map(to, (best, ids, pos, torch.tensor(many), torch.tensor(at)))), list(map(to, lost)), list(map(to, was))))
    return out


def differs(R: int, P: int, wide: int, device: Any, n: int = 120, seed: int = 0) -> str:
    """"" or the first round the launch names something else of than torch's."""
    for alone, args, lost, was in rounds(R, P, wide, device, n, seed):
        got, want = [t.clone() for t in was], [t.clone() for t in was]
        by_kernel(alone, *args, lost, *got, wide)
        by_torch(alone, *args, lost, *want, wide)
        if not all(torch.equal(a, b) for a, b in zip(got, want)):
            return f"{args[3].tolist()} tokens of {P} conversations{' (the first alone)' if alone else ''}: {[t.tolist() for t in got]} for {[t.tolist() for t in want]}"
    return ""


def settle(R: int, P: int, wide: int, device: Any) -> bool:
    """For the server's card, once, when it starts: may the launch take torch's place?"""
    dev = torch.device(device)
    if not on():
        logger.info("%s off (%s=0): torch's launches say which of a round's tokens stand", MARK, ENV)
        return False
    if dev.type != "cuda":
        return False
    try:
        if R >= BLOCK:
            raise ValueError(f"a round of {R} rows, the launch looks at {BLOCK}")
        why, us = differs(R, P, wide, dev), ""
        if not why:
            from flliper.srt.models.deepseek_v41_small import card_times

            _alone, args, lost, was = rounds(R, P, wide, dev, 2, 1)[1]
            one, many = card_times([lambda: by_kernel(P == 1, *args, lost, *was, wide), lambda: by_torch(P == 1, *args, lost, *was, wide)], dev)
            us = f"{one:.0f} us on the card in the place of {many:.0f}"
    except Exception as exc:  # noqa: BLE001 -- a start does not end for a faster way
        why = f"{type(exc).__name__}: {str(exc).strip()[:300]}"
    if why:
        logger.warning("%s NOT IN USE: %s. torch's launches say which of a round's tokens stand", MARK, why)
        return False
    logger.info("%s right: one launch says which of a round's tokens stand, %s (%s=0: torch's)", MARK, us, ENV)
    return True
