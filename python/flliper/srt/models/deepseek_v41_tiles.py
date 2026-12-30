# SPDX-License-Identifier: Apache-2.0
"""A round's packed products of more tokens than the kernels for few rows win at (deepseek_v41_few_rows): which of the fixed launch's tiles is the fastest on this card.

ExLlamaV3 has its cooperative kernel (``exl3_gemm``) in several shapes, by the inputs and the columns of the answer a block takes at once (1.7.5 on an NVIDIA card, for up to 16 rows: 16 x 128, 32 x 128, 32 x 256, 16 x 512;
four more from 17 rows on). Its own tuner times them all, in the middle of the first call of every size; this tree launches with a fixed number of blocks, which keeps the tuner out (layers/quantization/exl3.gemm_force_sms) and leaves the shape to a rule of thumb by the card's generation and the matrix' size. On the 5090 the
two large products of a block (wq_b, wo_b: 26 MB each) take 25 to 27 us by the rule's shape at 6 to 12 tokens, and the card reads such a matrix in 20.

So the start times every shape that fits, behind other work of the card (deepseek_v41_small.card_times), and a round's launch names the fastest. The answers are compared first; the number of blocks stays the whole card. Only
products that are a launch of their own: a bundle shares the card out among its products by a rule that goes with the shape.

THE DRAFTER'S (:func:`settle_drafter`). Its matrices have three bits, for which there is no kernel for few rows, so every product of its own launch is such a one: 13 and the head's, 0.59 of the 1.3 ms it takes.
It reads as many rows as the widest round has, whatever the round, and proposes five for every conversation. Its three blocks' matrices all fit into the card's L2, where they do not stand in a round: before every timing the
head's 473 MiB go through it.

Third-party project: ExLlamaV3 1.7.5 (MIT, turboderp-org), the shapes in the library this tree ships; no code of it is here.

``FLLIPER_DS41_TILES`` = 1 (default) | 0: the rule's shape, as before. Read once, at the start; an error or another answer keeps the rule's shape, with a line that says so."""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from flliper.srt.models import deepseek_v41_few_rows as few_rows
from flliper.srt.models.deepseek_v41_small import card_times

logger = logging.getLogger(__name__)
MARK, ENV = "DS41-TILES", "FLLIPER_DS41_TILES"
#: columns of the widest shape, which takes 16 inputs at once: a product with such a tile for every block of the card has one of every shape for up to 16 rows (the 32 x 256 has as many, the others more)
WIDEST = 512


def on() -> bool:
    return os.environ.get(ENV, "1").strip().lower() not in ("0", "false", "off", "no")


def settle(trunk: Any, tokens: Sequence[int], shared: bool = True, times: Optional[Callable[..., List[float]]] = None) -> Dict[few_rows.Key, int]:
    """``trunk.tiles`` = the shape of each product that is faster by another one than the rule's, for rounds of ``tokens``. Behind few_rows.settle, before anything is recorded."""
    trunk.tiles = {}
    asks = [(what, blocks, tokens) for what, blocks, apart in few_rows.products(trunk.cfg, trunk.packed, shared) if not apart]
    return _settle(trunk, "a round's products", asks, times)


def settle_drafter(trunk: Any, block: int, talks: Sequence[int], reads: Sequence[int], times: Optional[Callable[..., List[float]]] = None) -> Dict[few_rows.Key, int]:
    """The same for the drafter, beside what the rounds have: ``block`` rows for each of so many conversations a launch (``talks``), ``reads`` = the rows it reads a round with. Before the drafter is recorded."""
    stages = lambda part: [(n,) for i in range(1 + max((int(n.split(".")[1]) for n in trunk.packed if n.startswith("mtp.")), default=-1)) if (n := f"mtp.{i}.{part}") in trunk.packed]  # noqa: E731
    rows = sorted({block * n for n in talks})
    asks = [("main_proj", stages("main_proj"), reads), ("wkv", stages("attn.wkv"), reads), ("wq_b", stages("attn.wq_b"), rows), ("wo_b", stages("attn.wo_b"), rows), ("w2", stages("ffn.shared_experts.w2"), rows),
            ("head", [("head",)] if "head" in trunk.packed else [], rows)]
    if times is None and "head" in trunk.packed and trunk.home.type == "cuda":
        k = int(trunk.packed["head"]["trellis"].shape[0]) * 16
        times = lambda ways, device, x=torch.zeros((1, k), dtype=torch.float16, device=trunk.home): card_times(ways, device, ahead=lambda: trunk.lin("head", x))  # noqa: E731
    return _settle(trunk, "the drafter's products", [a for a in asks if a[1]], times)


def _settle(trunk: Any, whose: str, asks: Sequence[Tuple[str, Sequence[Sequence[str]], Sequence[int]]], times: Optional[Callable[..., List[float]]]) -> Dict[few_rows.Key, int]:
    """:data:`asks` = (what it is called, its names block by block, tokens). What is found is put beside what ``trunk.tiles`` has already; an error leaves that as it was."""
    before = dict(trunk.tiles)
    if trunk.home.type != "cuda" and times is None:
        return trunk.tiles
    if not on():
        logger.info("%s off (%s=0): the shape of a packed product's launch goes by ExLlamaV3's rule", MARK, ENV)
        return trunk.tiles
    t0, said, found, looked = time.perf_counter(), [], {}, 0
    try:
        from flliper.srt.expfmt.kernel_impl import exl3_cuda
        from flliper.srt.layers.quantization import exl3

        ext, least = exl3_cuda.ext(), exl3.unpack_min_rows()
        if not exl3.gemm_force_sms(trunk.home):
            logger.info("%s off: the number of blocks is left open, so the library's own tuner chooses", MARK)
            return trunk.tiles
        for what, blocks, tokens in asks:
            if len(blocks[0]) != 1:
                continue
            line = []
            for T in tokens:
                key = few_rows.key_of(trunk.packed, blocks[0], T, False)
                k, (n,), words = key[:3]
                if trunk.few.get(key) or least and T >= least or k // 16 * (n // WIDEST) < exl3.gemm_force_sms(trunk.home) or any(few_rows.key_of(trunk.packed, names, T, False) != key for names in blocks):
                    continue
                shapes = [s for s in range(1, int(ext.exl3_gemm_num_kernel_shapes()) + 1) if ext.exl3_gemm_shape_compat(s, T, k, n, words // 16, words % 16 != 0)]
                got = _race(trunk, what, blocks, key, shapes, times or card_times)
                if not got:
                    continue
                looked += 1
                rule, best = next(iter(got)), min(got, key=got.get)                       # (the rule's comes first, so it wins where another is only as fast)
                if best != rule:
                    found[key] = best
                line.append(f"{T}: {rule}) {got[rule]:.1f}" + "".join(f", {s}) {us:.1f}" for s, us in got.items() if s != rule) + (f" -> {best}" if best != rule else " (stays)"))
            if line:
                said.append(f"{what} " + "; ".join(line))
    except Exception as exc:  # noqa: BLE001 -- a start does not end for a faster way
        trunk.tiles = before
        logger.error("%s NOT IN USE for %s: %s: %s; the shape goes by ExLlamaV3's rule, as before", MARK, whose, type(exc).__name__, str(exc).strip()[:300])
        return trunk.tiles
    trunk.tiles = {**before, **found}
    if looked:
        logger.info("%s %s, us a launch on the card by the number of tokens and the shape of its tiles, the rule's first: %s | %d of %d take another one, %.1f s (%s=0: none)", MARK, whose, " | ".join(said), len(found),
                    looked, time.perf_counter() - t0, ENV)
    return trunk.tiles


@torch.no_grad()
def _race(trunk: Any, what: str, blocks: Sequence[Sequence[str]], key: few_rows.Key, shapes: Sequence[int], times: Callable[..., List[float]]) -> Dict[int, float]:
    """us a launch by the rule's shape and by each of ``shapes``, whose answers have been compared; {} where there is no choice."""
    k, T = key[0], key[3]
    x = torch.randn((T, k), generator=torch.Generator("cpu").manual_seed(T), dtype=torch.float32, device="cpu").to(trunk.home, torch.float16)

    def way(shape: Optional[int], some: Sequence[Sequence[str]] = blocks) -> torch.Tensor:
        trunk.tiles = {} if shape is None else {key: shape}
        for names in some:
            y = trunk.lin(names[0], x)
        return y

    way(None, blocks[:1])
    rule = int(trunk.launched)
    others = [s for s in shapes if s != rule]
    if not others or rule not in shapes:
        return {}
    for names in blocks:
        want = way(None, [names]).float()
        for s in others:
            got = way(s, [names]).float()
            if int(trunk.launched) != s:
                raise ValueError(f"{what} for {T} tokens: asked for shape {s}, the library launched {trunk.launched!r}")
            far = float((got - want).norm() / want.norm())
            if not far <= few_rows.APART:
                raise ValueError(f"{what} for {T} tokens, {names[0]}: shape {s} is {far:.1e} off the rule's answer")
    us = times([lambda s=s: way(s) for s in (None, *others)], trunk.home)
    return {s: t / len(blocks) for s, t in zip((rule, *others), us)}
