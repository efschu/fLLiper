# SPDX-License-Identifier: Apache-2.0
"""How many tokens each conversation has in the next round of DeepSeek-V4.1, where drafts were DRAWN (deepseek_v41_markov.Draws).

THE CONDITION. A drawn draft x is taken with min(1, p(x) / q(x)) and else replaced out of max(p - q, 0) (deepseek_v41_take), and the text has the distribution p only if the x that rides along came from q: whether it rides may not have
to do with which token it is. A draft that is left out because of what it is leaves behind it "q, but only the good ones". And a good deal says what it is: how sure the drafter is of draft i + 1 is reckoned from the token of draft i.
As long as drafts were the likeliest tokens and only compared, none of this mattered, and a round's width was chosen from the whole list (deepseek_v41_server.share_of).

THE RULE. A round grows, from one recorded size to the next, and never gets smaller:
* with n of a conversation's tokens in the round (the known one and drafts 0 .. n - 2) one may look at ``sure[0 .. n - 1]``: all of it hangs on drafts that ride whatever comes. Behind that stands what is usual in this conversation;
* if by these numbers any larger round brings more tokens a ms than this one, the next size is taken, with all its rows at once; among conversations each row goes where the next token is worth most, which is asked row by row, so that
  what a new draft says of the one behind it counts for the row after it;
* what is no drawn draft (the likeliest tokens, copies out of the text) may be looked at from the first moment, and the text behind the drafts as soon as all of them ride.
So a list of sizes has to be gone up; two drafts that come with one step (from 4 rows to 6) are decided on at the first of them.

WHAT IT COSTS: nothing that can be measured. Played with the drafter's own numbers (1,000 tokens each, prose and code at temperature 1, one and four conversations) the rule made 10.5 / 4.1 and 6.8 / 2.6 % more tokens a second than
likeliest drafts, and the choice from the whole list, which is not allowed, 10.7 / 4.0 and 6.7 / 2.7."""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Sequence


class Said:
    """The proposals of one conversation, and how far it has got with them. ``sure``: how likely each stands if the ones in front of it do; ``drawn``: so many, the first ones, were drawn; ``guess``: what is usual for each of these;
    ``more()``: asked once when all the drawn ones ride, -> ``sure`` with what follows behind them. ``n`` rows, ``stands`` = the tokens these are expected to bring."""

    __slots__ = ("sure", "drawn", "guess", "more", "n", "p", "stands")

    def __init__(self, sure: Sequence[float], drawn: int = 0, guess: Sequence[float] = (), more: Optional[Callable[[], List[float]]] = None):
        self.sure, self.drawn, self.guess, self.more = list(sure), int(drawn), list(guess), more
        self.n, self.p, self.stands = 1, 1.0, 1.0
        if not 0 <= self.drawn <= len(self.sure) or self.drawn and len(self.guess) < self.drawn:
            raise ValueError(f"DS41 widths: {self.drawn} drawn drafts of {len(self.sure)}, {len(self.guess)} guesses")

    def known(self) -> List[float]:
        """How sure of each proposal, by what may be looked at now."""
        return self.sure[: self.n] + self.guess[self.n: self.drawn] if self.drawn else self.sure

    def take(self) -> None:
        self.p *= self.sure[self.n - 1]
        self.stands += self.p
        self.n += 1
        if self.drawn and self.n - 1 == self.drawn:
            self.drawn = 0
            if self.more is not None:
                self.sure = list(self.more())


def _ahead(says: Sequence[Said], inv: Sequence[float], most: int, need: float = 0.0) -> List[float]:
    """What 1, 2, .. ``most`` further rows bring, by :meth:`Said.known`: each goes to the one who has the least as long as somebody has less than ``need``, then where it is worth most. [] = so many rows do not give everybody that."""
    out, total, heads = [], 0.0, []
    for s, v in zip(says, inv):
        k, j = s.known(), s.n - 1
        heads.append([s.p * k[j] * v if j < len(k) else -1.0, j, k, s.stands * v])
    for _ in range(most):                                        # (loops, not max(key=): the card waits while this is asked)
        b, x, least = None, 0.0, need
        for h in heads:
            if h[0] >= 0.0:
                if h[3] < least:
                    b, x, least = h, math.inf, h[3]
                elif h[0] >= x:
                    b, x = h, h[0]
        if b is None:
            break
        x = b[0]
        total += x
        out.append(total)
        b[1] = j = b[1] + 1
        b[3] += x
        b[0] = x * b[2][j] if j < len(b[2]) else -1.0
    return out if not need or min(h[3] for h in heads) >= need else []


def _alone(s: Said, sizes: Sequence[int], cost: Dict[int, float]) -> List[int]:
    """:func:`grow` of one conversation, which has nobody to share with: the usual case, and the card waits for it. Every size is looked at in one go through the proposals."""
    i = 0
    while True:
        k, x, stands, n, best = s.known(), s.p, s.stands, s.n, 0.0
        now, j, to = stands / cost[sizes[i]], n - 1, i + 1
        while to < len(sizes) and j < len(k):
            x *= k[j]
            stands += x
            j, n = j + 1, n + 1
            if n == sizes[to]:
                best, to = max(best, stands / cost[n]), to + 1
        if best <= now:
            return [s.n]
        i += 1
        while s.n < sizes[i]:
            s.take()


def grow(says: Sequence[Said], cost: Dict[int, float], inv: Sequence[float]) -> List[int]:
    """The rows of each conversation in the round that brings the most tokens a ms by the rule above; ``cost`` = {rows of a recorded round: ms}; a token of conversation i is worth ``inv[i]`` (1 / the tokens a ms it makes alone:
    deepseek_v41_server.share_of). Nobody gets less than half of its fair part, which is what it makes alone over their number, for the sake of the others: a size where one cannot have that is not taken. [] = one after the other is
    quicker (several conversations).

    Of five or seven conversations no round is recorded that has a row for each and none more: they begin there all the same, where every rule holds as it does at a recorded size, and that one is worth nothing. So the first step is
    taken whatever the drafts say, or, where they are too few for it, one conversation goes after the other."""
    P, sizes = len(says), sorted(cost)
    N, fair = P, (lambda k: 0.5 * cost[k] / P if P > 1 else 0.0)
    if P == 1 and N not in cost:
        raise ValueError(f"DS41 widths: no round of {P} tokens is recorded, only of {sizes}")
    if P == 1:
        return _alone(says[0], sizes, cost)
    first = True
    while True:
        bigger, value = [k for k in sizes if k > N], sum(s.stands * v for s, v in zip(says, inv))
        ahead = _ahead(says, inv, bigger[-1] - N) if bigger else []
        least, rates = min(s.stands * v for s, v in zip(says, inv)), []
        for k in bigger:
            brings = ahead if least >= fair(k) else _ahead(says, inv, k - N, fair(k))
            if k - N <= len(brings):
                rates.append((value + brings[k - N - 1]) / cost[k])
        now = value / cost[N] if N in cost and least >= fair(N) else 0.0
        if first and P > 1 and max(rates + [now]) < 1.0:
            return []
        first = False
        if not rates or max(rates) <= now:
            return [s.n for s in says]
        k = bigger[0]
        need = fair(k)
        for _ in range(k - N):                                   # (as :func:`_ahead` has it, by what is known by now)
            to, x, least = None, 0.0, need
            for s, v in zip(says, inv):
                if s.n - 1 < len(s.sure):
                    if s.stands * v < least:
                        to, x, least = s, math.inf, s.stands * v
                    elif s.p * s.sure[s.n - 1] * v >= x:
                        to, x = s, s.p * s.sure[s.n - 1] * v
            to.take()
        N = k


class Usual:
    """What the drafter usually says of its first, second .. draft, by what it said lately: of drafts whose round is chosen, so it may be used for the ones that come after them, and only for those. ``of`` = whose word it begins with."""

    #: how much the last one weighs; what is taken before anything is known (prose at temperature 1)
    NEW, FIRST = 0.08, 0.55

    __slots__ = ("mean",)

    def __init__(self, block: int, of: Optional["Usual"] = None):
        self.mean = [self.FIRST] * int(block) if of is None else list(of.mean)

    def heard(self, sure: Sequence[float]) -> None:
        for i, x in enumerate(sure[: len(self.mean)]):
            self.mean[i] += self.NEW * (float(x) - self.mean[i])

    def behind(self, sure: Sequence[float]) -> List[float]:
        """In front of any choice: the first one's own word, then what is usual."""
        return [float(sure[0]), *self.mean[1: len(sure)]] if len(sure) else []
