# SPDX-License-Identifier: Apache-2.0
"""The small arithmetic of a prompt's short piece in one launch where torch makes five to twenty-five.

A follow-up question has 50 to 300 new tokens. Its pass took 280 ms with every expert on a card, 2.4 ms a block of them in the dense part, and as long as the card this thread was busy: a block is some hundred launches,
most of them on tensors of a few KiB. The norms, the turn and the rounding of the window's rows, the router's choice and the gated unit's product have kernels that do each of them in one (deepseek_v41_kernels: a round's
rows go through them); they take any number of rows. A long piece is nothing for them: there the card is the slower one, and torch's launches are as good.

Up to which width they are quicker is not written down here. :func:`settle` times both ways at the start, for the host and the card together, at each of :data:`WIDTHS`; a piece takes what was quicker at the next width that
holds it. ``FLLIPER_DS41_SHORT_PIECES`` = 0: every piece as torch wrote it.

Third-party projects: ExLlamaV3 (MIT) settles its launches the same way, by timing them (gemm autotune); the timing is ours, the kernels are those of the rounds."""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Callable, Dict, Optional

import torch

logger = logging.getLogger(__name__)
MARK, ENV = "DS41 short pieces", "FLLIPER_DS41_SHORT_PIECES"
#: the widths that are timed
WIDTHS = (32, 64, 128, 256)
#: ... and one that is not a multiple of anything: Triton makes a kernel of its own for sizes that are one of 16, and it has to be there before the first prompt
ODD = 37
#: a width is timed so many times each way, in turn, over so many blocks' worth of work
TURNS, BLOCKS = 5, 4
#: two ways' results are nearer to each other than this, as a part of the largest value: the packed products read fp16
APART = 4e-3


def on() -> bool:
    return os.environ.get(ENV, "1").strip().lower() not in ("0", "false", "off", "no")


def quick(table: Dict[int, bool], rows: int) -> bool:
    """Does a piece of so many rows take the kernels, by what :func:`settle` found?"""
    return next((table[w] for w in sorted(table) if rows <= w), False)


def work(text: Any, T: int, seed: int = 1) -> Callable[[bool], list]:
    """The arithmetic of a block's short piece of ``T`` rows, the packed products left out, over made-up rows: ``way(quick)`` -> its results."""
    c, dev = text.cfg, text.device
    g = torch.Generator(device=dev).manual_seed(seed)
    of = lambda *shape: torch.randn(shape, generator=g, device=dev, dtype=torch.float32)  # noqa: E731
    l = next((l for l in range(c.layers) if c.ratios[l]), 0)
    x, a, kv, gate, up = of(T, c.hidden), of(T, int(text.get(f"layers.{l}.attn.q_norm.weight").shape[0])), of(T, c.head_dim), of(T, c.inter), of(T, c.inter)
    turn = text.rope[bool(c.ratios[l])].at(torch.arange(T, device=dev))

    def way(quick: bool) -> list:
        read = text.normed(f"layers.{l}.attn_norm.weight", x, quick)
        narrow, rows = text.narrow(l, a, quick), text.turned(l, kv, turn, quick)
        ids, w = text.picked(l, text.normed(f"layers.{l}.ffn_norm.weight", x, quick), None, quick)
        return [read, narrow, rows, ids, w, text.opened(gate, up, quick)]

    return way


def apart(was: list, now: list) -> float:
    """How far two ways' results are from each other, as a part of the largest value of each; the experts by their weights, whatever their order."""
    def table(ids: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return torch.zeros((int(ids.shape[0]), int(ids.max()) + 1), dtype=torch.float32, device=ids.device).scatter_(1, ids.long(), w.float())

    pairs = [(a, b) for i, (a, b) in enumerate(zip(was, now)) if i not in (3, 4)]
    a, b = table(was[3], was[4]), table(now[3], now[4])
    n = max(int(a.shape[1]), int(b.shape[1]))
    pairs.append(tuple(torch.nn.functional.pad(t, (0, n - int(t.shape[1]))) for t in (a, b)))
    return max(float((a.float() - b.float()).abs().max() / a.float().abs().max().clamp_min(1e-9)) for a, b in pairs)


def _clock(way: Callable[[bool], Any], quick: bool, device: torch.device) -> float:
    """ms of :data:`BLOCKS` blocks' work, from an empty card to an empty card."""
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(BLOCKS):
        way(quick)
    torch.cuda.synchronize(device)
    return (time.perf_counter() - t0) * 1e3 / BLOCKS


def settle(text: Any, clock: Optional[Callable[[Callable[[bool], Any], bool, torch.device], float]] = None) -> Dict[int, bool]:
    """``text.short`` = width -> are the kernels quicker there; {} = none, every piece as torch wrote it."""
    text.short = {}
    if not on() or (text.device.type != "cuda" and clock is None):
        return text.short
    clock, t0, said, table = clock or _clock, time.perf_counter(), [], {}
    try:
        with torch.inference_mode():
            for T in (ODD, *WIDTHS):
                way = work(text, T)
                far = apart(way(False), way(True))               # (and both ways' kernels are made and loaded by now)
                if not far < APART:
                    raise ValueError(f"at {T} rows the kernels' results are {far:.1e} from torch's")
                if T == ODD:
                    continue
                took = {q: sorted(clock(way, q, text.device) for _ in range(TURNS))[TURNS // 2] for q in (False, True)}
                table[T] = took[True] < took[False]
                said.append(f"{T}: {took[False]:.2f} -> {took[True]:.2f}{'' if table[T] else ' (stays)'}")
    except Exception as exc:  # noqa: BLE001 -- a start does not end for a faster way
        logger.error("%s NOT IN USE: %s: %s; a prompt's pieces go through torch's launches, as before", MARK, type(exc).__name__, str(exc).strip()[:300])
        return text.short
    text.short = table
    logger.info("%s: ms a block by the rows of the piece, torch's launches -> one launch each: %s | %.1f s (%s=0 = off)", MARK, ", ".join(said), time.perf_counter() - t0, ENV)
    return table
