# SPDX-License-Identifier: Apache-2.0
"""DS41-TAKE: the tokens a round of DeepSeek-V4.1 names where its requests have a temperature, in one go for all its rows.

WHAT WAS THERE. The server's sampler drew a token a row (softmax over [rows, 129 280], ``torch.multinomial`` with its checks: some 140 us on an RTX 5090, with the drafter waiting behind them), and a draft stood where the row had drawn
the same token. That is right whatever the draft is, and it wastes drafts: one that the drafter finds as likely as the model does stands with p(x) only, of 1,000 likeliest tokens 513 in prose at temperature 1.

NOW a draft is drawn from the drafter's own distribution q (deepseek_v41_markov.Draws), and its row takes it with min(1, p / q) (kernels/ops/sampling/row_taker: the rule, and that the text keeps the distribution p). It stands with
sum(min(p, q)): 567 of 1,000 there, 855 for 836 in code. The rows without such a draft, the last one of a conversation, the ones in front of a copy out of the text, are drawn from as ever, by the same launches.

THE ONE CONDITION: whether a draft rides along may not depend on which token it is, nor on what follows from that (deepseek_v41_widths).

WHO DOES IT: seven small launches on a card (none writes a row of the vocabulary); :func:`reference` in fp64 anywhere else. Decided when the server starts, by made-up rows of the serving vocabulary under every kind of parameter against
the reference (:func:`selftest`); without them the server's sampler goes on, and no draft is drawn.

``FLLIPER_DS41_TAKE`` = 1 (default) | 0: the server's sampler; every round, also in the switch file. With 0 no request that begins has its drafts drawn."""

from __future__ import annotations

import logging
import os
from typing import Any, Callable, Optional, Tuple

import torch

logger = logging.getLogger(__name__)
MARK, ENV = "DS41-TAKE", "FLLIPER_DS41_TAKE"
#: a draw this close (in units of the row's mass) to the border between two answers may fall on either side: sums in fp32 against the reference
CLOSE = 4e-5
#: what is left of p below which a draft stands: kernels/ops/sampling/row_taker.LITTLE
LITTLE = 1e-6


def on() -> bool:
    return os.environ.get(ENV, "1").strip().lower() not in ("0", "false", "off", "no")


def reference(logits: torch.Tensor, temps: Any, top_ks: Any, top_ps: Any, min_ps: Any, uniforms: torch.Tensor, at: torch.Tensor, token: torch.Tensor, sums: Any, heats: Any) -> Tuple[torch.Tensor, torch.Tensor]:
    """``row_taker.take`` row by row in fp64 on the host, with none of the kernels' steps: (tokens int64 [rows], how far each answer lies from another one, in units of the row's mass)."""
    from flliper.srt.speculative.formhp_row_sampler import kept

    said, near, n = [], [], int(logits.shape[0])
    temps, top_ks, top_ps, min_ps, uniforms, at, token = (t.reshape(-1).tolist() for t in (temps, top_ks, top_ps, min_ps, uniforms, at, token))
    heats = [] if heats is None else heats.tolist()
    for r in range(n):
        l, slack, d = logits[r].double().cpu(), 1.0, int(at[r])
        if int(top_ks[r]) == 1:
            w = torch.zeros_like(l)
            w[int(torch.nonzero(l == l.max())[0, 0])] = 1.0
        else:
            w, slack = kept(l, temps[r], int(top_ks[r]), top_ps[r], min_ps[r])
        p, u, v = w / w.sum(), uniforms[r], uniforms[n + r]
        if d >= 0 and heats[d] > 0.0:
            s, x = sums[d].double().cpu(), int(token[r])
            q = torch.softmax(s / heats[d], 0)
            left, px, qx = (p - q).clamp_min(0.0), float(p[x]), float(q[x])
            slack = min(slack, abs(u * qx - px) / max(px, qx, 1e-300))
            if u * qx < px or float(left.sum()) <= LITTLE:
                said.append(x), near.append(slack)
                continue
            p = left
        cdf = torch.cumsum(p, 0)
        goal = (0.0 if int(top_ks[r]) == 1 else v) * float(cdf[-1])
        t = int(torch.nonzero(cdf > goal)[0, 0]) if bool((cdf > goal).any()) else int(torch.nonzero(p)[-1, 0])
        lower = float(cdf[t - 1]) if t else 0.0
        said.append(t), near.append(min([slack, abs(float(cdf[t]) - goal)] + ([abs(goal - lower)] if goal > 0.0 else [])))
    return torch.tensor(said, dtype=torch.int64), torch.tensor(near, dtype=torch.float64)


#: the self-test's rows: (temperature, top_k, top_p, min_p, the drafter's temperature: 0 = its draft was not drawn, None = there is none behind the row)
CASES = ((1.0, 1 << 30, 1.0, 0.0, 1.0), (1.0, 1 << 30, 1.0, 0.0, None), (0.7, 1 << 30, 1.0, 0.0, 0.7), (1.5, 6, 1.0, 0.0, 1.5), (1.0, 1 << 30, 0.7, 0.0, 1.0), (0.9, 14, 0.9, 0.05, 0.9), (1.0, 1, 1.0, 0.0, None), (1.0, 1, 1.0, 0.0, 0.0),
         (0.3, -1, 0.95, 0.0, 0.3), (1.2, 1 << 30, 1.0, 0.3, 1.2), (1.0, 1 << 30, 1.0, 0.0, 0.0), (1.0, 1 << 30, 1.0, 0.005, 1.0))


def _made(vocab: int, seed: int) -> Tuple[torch.Tensor, ...]:
    """Rows as a language model's and a drafter's that has read the same text: a floor and 24 tokens far above it, which the drafter sees a little differently. Of the drafts every third is a token the row itself would not say."""
    from flliper.srt.speculative.formhp_row_sampler import _rows

    n, g = len(CASES), torch.Generator("cpu").manual_seed(seed)
    logits, order = _rows(vocab, n, seed), torch.randperm(n, generator=g)
    sums, heats = torch.empty_like(logits), torch.zeros(n, dtype=torch.float32)
    sums[order] = logits + torch.randn(logits.shape, generator=g, dtype=torch.float32) * 1.5
    at, token = torch.full((n,), -1, dtype=torch.int64), torch.zeros(n, dtype=torch.int64)
    for r, c in enumerate(CASES):
        if c[4] is not None:
            d = int(order[r])                                    # (a draft's row stands anywhere among the conversations')
            at[r], heats[d] = d, c[4]
            token[r] = int(torch.randint(0, vocab, (1,), generator=g)) if r % 3 == 2 else int(torch.multinomial(torch.softmax(sums[d] / max(c[4], 0.3), 0), 1, generator=g))
    return logits, sums, heats, at, token


def selftest(device: Any, vocab: int, seeds: int = 4, take: Optional[Callable[..., torch.Tensor]] = None) -> Tuple[bool, str]:
    """The kernels at the serving vocabulary against :func:`reference`, all of :data:`CASES` at once. The same rows with the random numbers exchanged, and as if no draft had been drawn, have to name other tokens, or the comparison proves
    nothing."""
    if take is None:
        from flliper.kernels.ops.sampling.row_taker import take
    dev, n = torch.device(device), len(CASES)
    row = [torch.tensor([c[i] for c in CASES], dtype=t) for i, t in enumerate((torch.float32, torch.int32, torch.float32, torch.float32))]
    temps, ks, ps, ms = row
    border = other = blind = taken = 0
    for s in range(seeds):
        logits, sums, heats, at, token = _made(vocab, 1229 + s)
        u = torch.rand(2 * n, generator=torch.Generator("cpu").manual_seed(41 + s), dtype=torch.float32)
        u[n], u[n + 1] = 0.0, 1.0 - 2.0 ** -24
        want, near = reference(logits, temps, ks, ps, ms, u, at, token, sums, heats)
        card = [t.to(dev) for t in (logits, temps, ks, ps, ms)]
        drafts = [t.to(dev) for t in (at, token, sums, heats)]
        got = take(*card, u.to(dev), *drafts).cpu()
        off = got != want
        border += int((off & (near < CLOSE)).sum())
        if bool((off & (near >= CLOSE)).any()):
            r = int(torch.nonzero(off & (near >= CLOSE))[0, 0])
            return False, f"row {r} (temperature, top-k, top-p, min-p, the draft's: {CASES[r]}) names {int(got[r])}, the reference {int(want[r])}"
        taken += int(((want == token) & (at >= 0)).sum())
        other += int((take(*card, u.flip(0).to(dev), *drafts).cpu() != want).sum())
        blind += int((take(*card, u.to(dev), drafts[0], drafts[1], drafts[2], torch.zeros_like(drafts[3])).cpu() != want).sum())
    if other < n * seeds // 5 or blind < seeds or not 0 < taken < n * seeds:
        return False, f"exchanged random numbers change {other} of {n * seeds} rows, drafts that were not drawn {blind}, and {taken} drafts are taken: the comparison proves nothing"
    return True, f"{n * seeds} made-up rows of {vocab} under {n} kinds of parameter name the reference's tokens ({border} on a border between two), {taken} of them the draft behind them"


def card_us(device: Any, vocab: int, rows: int, turns: int = 7) -> float:
    """us of the card for one go over ``rows`` rows, the middle of ``turns``; other work in front, so that it does not wait for the host."""
    import statistics

    from flliper.kernels.ops.sampling.row_taker import take

    dev, out = torch.device(device), []
    logits, sums = (torch.randn((rows, vocab), generator=torch.Generator(dev).manual_seed(s), dtype=torch.float32, device=dev) * 3 for s in (1, 2))
    one = [torch.full((rows,), v, dtype=t, device=dev) for v, t in ((1.0, torch.float32), (1 << 30, torch.int32), (1.0, torch.float32), (0.0, torch.float32))]
    at, token, heats, u = torch.arange(rows, device=dev), torch.arange(rows, device=dev) * 7, torch.ones(rows, dtype=torch.float32, device=dev), torch.rand(2 * rows, device=dev, dtype=torch.float32)
    block = torch.ones((2048, 2048), dtype=torch.float32, device=dev)
    for _ in range(turns):
        a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        for _ in range(12):
            block @ block
        a.record()
        take(logits, *one, u, at, token, sums, heats)
        b.record(), b.synchronize()
        out.append(1e3 * a.elapsed_time(b))
    return statistics.median(out)


class Taker:
    """``kernels`` = on the card; else by :func:`reference`."""

    def __init__(self, kernels: bool):
        self.kernels = bool(kernels)

    def __call__(self, logits: torch.Tensor, info: Any, at: torch.Tensor, token: torch.Tensor, draws: Any) -> torch.Tensor:
        """int64 [rows]: the tokens the rows ``logits`` [rows, V] name; ``info``: their requests' parameters, a row each (``SamplingBatchInfo``'s names); ``at``, ``token`` int64 [rows]: which draft lies behind each, -1 = none that
        was drawn, and what it is; ``draws``: deepseek_v41_markov.Draws, None = no draft is ever drawn here."""
        n, dev = int(logits.shape[0]), logits.device
        given = [getattr(info, k).reshape(-1) for k in ("temperatures", "top_ks", "top_ps", "min_ps")]
        u = torch.rand(2 * n, dtype=torch.float32, device=dev)
        if draws is None:
            sums, heats, at = logits[:1], torch.zeros(1, dtype=torch.float32, device=dev), torch.full((n,), -1, dtype=torch.int64, device=dev)
        else:
            sums, heats = draws.rows, draws.heat
        if self.kernels:
            from flliper.kernels.ops.sampling.row_taker import take

            return take(logits, *given, u, at, token, sums, heats)
        return reference(logits, *given, u, at, token, sums, heats)[0].to(dev)


def of(device: Any, vocab: int) -> Optional[Taker]:
    """For the server's card, asked once when it starts (never inside a recording); None = the server's sampler draws, as before."""
    dev = torch.device(device)
    if not on():
        logger.info("%s off (%s=0): the server's sampler draws the rounds' tokens, and no draft is drawn", MARK, ENV)
        return None
    if dev.type != "cuda":
        return Taker(False)
    try:
        ok, why = selftest(dev, vocab)
        if ok:
            why += f"; {card_us(dev, vocab, 4):.0f} / {card_us(dev, vocab, 16):.0f} us on the card for 4 / 16 rows"
    except Exception as exc:  # noqa: BLE001 -- a start does not end for a faster way
        ok, why = False, f"{type(exc).__name__}: {str(exc).strip()[:300]}"
    if not ok:
        logger.warning("%s NOT IN USE: %s. The server's sampler draws the rounds' tokens, and no draft is drawn", MARK, why)
        return None
    logger.info("%s right: %s (%s=0: the server's sampler)", MARK, why, ENV)
    return Taker(True)
