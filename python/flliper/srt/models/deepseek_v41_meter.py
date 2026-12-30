# SPDX-License-Identifier: Apache-2.0
"""DS41 DRAFT METER: would drafts that are drawn stand more often than the likeliest ones? An instrument, there only where a start asks for it (``FLLIPER_DS41_DRAFT_METER=1``).

THE QUESTION. The drafter proposes the likeliest token x* of its distribution q. A round with a temperature draws its token from the text model's p, and the draft stands if it is that one: with p(x*). A draft that is drawn from q
itself and accepted with min(1, p(x) / q(x)), the token behind a refusal out of max(p - q, 0), stands with sum(min(p, q)), and the text has the distribution p both ways (speculative sampling: Leviathan et al. 2023, Chen et al.
2023). The checkpoint's confidence head was trained to say just that number (DSpark, arXiv 2607.05147, eq. 8 and 11). Which is larger is another matter from place to place, and a rule may take the better one as long as it goes
by what is known before the token is.

WHAT IS MEASURED, a depth each, over the rows of rounds with a temperature that decide on a draft of the drafter's and in front of which every draft stood; p and q under the request's own temperature, top-k, top-p and min-p:

  A        p(x*), what the likeliest token stands with; beside it ``stood``, how often it did: the two have to agree
  B        sum(min(p, q)), a drawn one
  C(t)     the same for a sharpened q ~ q^(1/t), the likeliest token being the limit t = 0
  M        A where max(q) is at least what the confidence head says, else B: a choice made before the token is known
  best     the larger of A, B and all C, row by row: what no rule can pass
  sure     the confidence head's word
  right    the draft is the likeliest token of the row that is held against p: 1, or the line is worth nothing

One line every :data:`EVERY` rounds. No answer is changed. While it looks the drafter's rows are kept (four bytes a token and draft), its proposals take torch's launches and not deepseek_v41_markov's one, 0.3 ms a round, and the sums a
millisecond or two behind such a round. The drafter is recorded either way: while ``FLLIPER_DS41_DRAFT_METER=0`` stands in the switch file a round is what it is in a start without all this, but for the memory. ``ready`` at the start = the
same, until the switch file says 1."""
from __future__ import annotations

import logging
import os
from typing import Any, List, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

MARK, ENV = "DS41 DRAFT METER", "FLLIPER_DS41_DRAFT_METER"
SHARP = (0.3, 0.5, 0.7, 0.85)
#: rounds with such a row between two lines
EVERY = 256
NAMES = ("stood", "A", "B", *(f"C({t:g})" for t in SHARP), "M", "best", "sure", "right")
#: of the checkpoint, for the plan: tokens and drafts a round; rows of the vocabulary a look works in at the most (a row is looked at by itself)
VOCAB, BLOCK, WORK = 129280, 5, 24
#: rows of a round at the most (deepseek_v41_server.ROUND_TOKENS): kept as the round left them (:meth:`Meter.before`)
ROWS = 24


def on() -> bool:
    return os.environ.get(ENV, "0").strip().lower() not in ("", "0", "false", "off", "no")


#: MiB of the drafter's second recordings, 5 each (four more recordings of rounds, of 1,600 launches each, took 90; one of the drafter has 360)
RECORDINGS = 5


def booked_mib(talks: int) -> int:
    """What the plan books; 0 = nobody has asked."""
    return -(-4 * VOCAB * (max(1, int(talks)) * BLOCK + WORK + ROWS) // 2**20) + RECORDINGS * (max(1, int(talks)) + 1) if on() else 0


def filtered(logits: torch.Tensor, temp: torch.Tensor, top_k: torch.Tensor, top_p: torch.Tensor, min_p: torch.Tensor, cuts: bool) -> torch.Tensor:
    """fp32 [V]: the distribution of one row under its request's filters (each [1]); ``cuts`` = there may be one that takes tokens away. Nothing here is read by the host."""
    p = torch.softmax(logits.float() / temp, -1)
    if cuts:
        down, at = p.sort(descending=True)
        n = torch.arange(len(p), device=p.device)
        out = (top_k > 0) & (n >= top_k) | (down.cumsum(0) - down >= top_p) & (top_p < 1.0) | (down < min_p * down[:1])
        p = torch.zeros_like(p).scatter_(0, at, down.masked_fill_(out & (n > 0), 0.0))
        p /= p.sum()
    return p


class Meter:
    """``block`` drafts of each of ``talks`` conversations: the drafter's rows as it made them (:meth:`keep`, in its recording), held against the rows of the round that decides on them (:meth:`look`)."""

    def __init__(self, talks: int, block: int, vocab: int, device: Any, rows: int = ROWS):
        self.block, self.vocab = int(block), int(vocab)
        #: the round's rows of logits. The request's sampler writes its probabilities over them where they stand (layers/sampler.py), and it is through before anybody looks
        self.seen = torch.zeros((int(rows), self.vocab), dtype=torch.float32, device=device)
        self.rows = torch.zeros((int(talks) * self.block, self.vocab), dtype=torch.float32, device=device)
        self.sums, self.many = torch.zeros((self.block, len(NAMES)), dtype=torch.float64, device=device), torch.zeros(self.block, dtype=torch.float64, device=device)
        self.rounds = 0
        #: the drafter picks out of a short list when nobody measures (deepseek_v41_dspark.Drafter._chain): what it would have picked (-1 = it has no list), and what that would have cost: rounds, drafts that stood in them, those of
        #: them behind the first place where the list has another token, and how often that other token was the one the round drew
        self.picks, self.listed = torch.full((int(talks) * self.block,), -1, dtype=torch.int64, device=device), torch.zeros(4, dtype=torch.float64, device=device)

    @staticmethod
    def looks() -> bool:
        """Is it to look at the next round? (The switch file, for a start that has asked for it.)"""
        return on() and os.environ.get(ENV, "").strip().lower() != "ready"

    def keep(self, i: int, row: torch.Tensor, talk: Any, pick: Optional[torch.Tensor] = None) -> None:
        """The row draft ``i`` was picked from, of conversation ``talk`` (an int), or one of each of several (int64 [n]); ``pick`` = the token the drafter's short list has there."""
        if torch.is_tensor(talk):
            self.rows.index_copy_(0, talk * self.block + i, row)
            if pick is not None:
                self.picks.index_copy_(0, talk * self.block + i, pick)
        else:
            at = int(talk or 0) * self.block + i
            self.rows[at].copy_(row[0])
            if pick is not None:
                self.picks[at: at + 1].copy_(pick[:1])

    def before(self, logits: torch.Tensor) -> None:
        """Right behind the round, on its stream, in front of the sampler."""
        self.seen[: logits.shape[0]].copy_(logits)

    @torch.no_grad()
    def look(self, logits: torch.Tensor, best: torch.Tensor, parts: Sequence[Tuple[int, int, List[int], Sequence[float]]], filters: Tuple[Any, ...]) -> None:
        """A round is over, and the drafter has not run again. ``logits`` [rows, V], ``best`` [rows]: what its rows named; ``parts``: (conversation, its first row, its known token and the drafter's drafts, how sure the head was of
        each); ``filters``: the four numbers of :func:`filtered`, a row each, and whether they cut."""
        dev, cuts = logits.device, filters[4]
        for talk, first, tokens, sure in parts:
            there = torch.ones(1, dtype=torch.float64, device=dev)                        # every draft in front of this one stood
            alike = torch.ones_like(there)                                                # the short list has had the same tokens so far
            for i in range(min(len(tokens) - 1, self.block)):
                r = first + i
                f = [t[r: r + 1] for t in filters[:4]]
                x, s = (torch.tensor([v], dtype=dt).to(dev, non_blocking=True) for v, dt in ((tokens[i + 1], torch.int64), (float(sure[i]), torch.float32)))
                row, stood = self.rows[talk * self.block + i], (best[r: r + 1] == x).float()
                p, q = filtered(logits[r], *f, cuts), filtered(row, *f, cuts)
                a, b, top = p[x], torch.minimum(p, q).sum()[None], q.max()[None]
                c = [torch.minimum(p, filtered(row, f[0] * t, *f[1:], cuts)).sum()[None] for t in SHARP]
                got = torch.cat([stood, a, b, *c, torch.where(top >= s, a, b), torch.stack([a, b, *c]).amax(0), s, (row.argmax()[None] == x).float()]).double()
                counts = there * (f[1] != 1)                                              # (a row of temperature 0 says nothing: top-k 1)
                self.sums[i] += got * counts
                self.many[i: i + 1] += counts
                pick = self.picks[talk * self.block + i: talk * self.block + i + 1]
                same = ((pick == x) | (pick < 0)).double()
                self.listed += torch.cat([counts * (i == 0), counts * stood, counts * stood * (1 - alike * same), counts * alike * (1 - same) * (best[r: r + 1] == pick)])
                alike = alike * same
                there = there * stood
        self.rounds += 1
        if self.rounds % EVERY == 0:
            line = self.said()
            if line:
                logger.info("%s", line)

    def said(self) -> str:
        """The line, and the count begins anew. (The host waits for the card here.)"""
        many, sums = self.many.tolist(), self.sums.tolist()
        self.many.zero_(), self.sums.zero_()
        whole = sum(many)
        if not whole:
            return ""
        line = lambda n, row: f"{int(n)} rows: " + ", ".join(f"{name} {v / n:.3f}" for name, v in zip(NAMES, row))  # noqa: E731
        rounds, stood, lost, won = self.listed.tolist()
        self.listed.zero_()
        short = "" if not rounds or int(self.picks.max()) < 0 else (f" | out of the short list {lost / rounds:.4f} of the {stood / rounds:.3f} drafts that stood a round would not have, and {won / rounds:.4f} times a round its other "
                                                                    "token was the one that was drawn")
        return (f"{MARK}: {EVERY} rounds with a temperature, how often a draft stands behind drafts that did | all {line(whole, [sum(row[k] for row in sums) for k in range(len(NAMES))])} | "
                + " | ".join(f"draft {i + 1} {line(n, row)}" for i, (n, row) in enumerate(zip(many, sums)) if n) + short)


def open_(talks: int, block: int, vocab: int, device: Any, rows: int = ROWS) -> Optional[Meter]:
    if not on():
        return None
    logger.info("%s ON (%s=1; 0 in the switch file = it does not look): the drafter's rows are kept, %.1f MiB, and a round with a temperature takes the card longer while it looks", MARK, ENV, 4 * talks * block * vocab / 2**20)
    return Meter(talks, block, vocab, device, rows)
