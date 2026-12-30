# SPDX-License-Identifier: Apache-2.0
"""How many experts stand side by side in the grid of a round's launches (gguf_routed): what this card is fastest with, for as many as it gets.

WHY. The grid had eight, on every card and in every round. A V100 has 0.5 experts of a layer in a round of two to four tokens, a 3080 two (FORMHP-CARDLOAD, 29.12.): seven eighths of 3 584 blocks find nobody, and each has unpacked
its table before it knows. A V100 takes 50 us for a layer there and reads an expert in ten; the 5090 waits 1.3 to 2.0 ms of such a round for its partners. The 5090 itself has 9 to 20.

WHAT. Before anything is recorded, for every pair of types and every number of rows a round is recorded with, 8, 4, 2 and 1 are timed on this card over its own experts, in rounds drawn by how often the placement has everyone
asked for: whom this card holds decides who is computed, as in service. A layer that asks this card for nobody is left out: nobody waits for it. The answers are compared; the fastest is noted in ``gguf_routed.SIDE``, eight where
nothing is faster. No kernel is another one by it: with more experts than places a block has several, one behind the other.

BOTH WAYS IN ONE SERVER. A recording keeps its grid. ``FLLIPER_FORMHP_PEER_BOTH_ROWS=2,3,4`` at the start has the partner cards record these rounds a second time with eight (4 to 7 MiB each, booked with the others), and
``FLLIPER_FORMHP_PEER_ONE_START=0`` in the switch file takes them from the next round on.

``FLLIPER_FORMHP_GGUF_SIDE`` = auto (default) | 1 .. 8: so many in every recorded round, 8 = as before. Read once, at the start. An error leaves eight, with a line that says so."""

from __future__ import annotations

import contextlib
import logging
import math
import os
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from flliper.srt.expfmt.kernel_impl import gguf_routed as gr
from flliper.srt.expfmt.kernel_impl.gguf_tiles import Block, drawn

logger = logging.getLogger(__name__)
MARK, ENV = "GGUF-SIDE", "FLLIPER_FORMHP_GGUF_SIDE"
#: what is timed, that of before first: it stays where another is only as fast
WAYS = (gr.GROUPS, 4, 2, 1)
#: rounds of a layer a timing goes through, and draws after which a card that nobody asks is left alone
CALLS, DRAWS = 12, 400
#: how far one way's answer may be from another's: the sums are the same ones, in the same order
APART = 1e-6
POST = "GGUF-SIDE: made-up rounds at the start"


def _asked() -> int:
    """0 = the card is asked, else how many."""
    v = os.environ.get(ENV, "auto").strip().lower()
    if v in ("", "auto"):
        return 0
    if not v.isdigit() or not 1 <= int(v) <= gr.GROUPS:
        raise ValueError(f"{ENV}={v!r}: auto or 1 .. {gr.GROUPS}")
    return int(v)


def _need_mib(rows: int, top_k: int, hidden: int, inter: int) -> int:
    """MiB of the card a question takes: every call's rows, numbers and sums, and the work areas of two of them."""
    return math.ceil((CALLS * rows * (6 * hidden + 8 * top_k) + 2 * gr.work_bytes(rows, top_k, hidden, inter)) * 1.25 / 2 ** 20) + 2


def rounds_of(blocks: Sequence[Block], rows: int, top_k: int) -> List[Tuple[Block, torch.Tensor]]:
    """Up to :data:`CALLS` rounds of ``rows`` rows that ask this card for somebody: (the layer, int32 [rows, top_k] places here, -1 = another card's). One layer after the other, again from the first."""
    got = []
    for n in range(DRAWS):
        b = blocks[n % len(blocks)]
        ids = b[4].cpu().to(torch.int32)[drawn(b[5], rows, top_k, 1000 * rows + n)]
        if bool((ids >= 0).any()):
            got.append((b, ids))
            if len(got) == CALLS:
                break
    return got


@torch.no_grad()
def settle(blocks: Sequence[Block], rows: Sequence[int], top_k: int, limit: float, times: Optional[Callable[..., List[float]]] = None, sizes: Tuple[int, int] = (gr.HIDDEN, gr.INTER)) -> Dict[Tuple[int, int, int], int]:
    """(types of the two fields, rows of a launch) -> experts side by side, for recorded rounds of ``rows`` rows on this card. ``blocks`` as gguf_tiles.settle has them. Before anything is recorded."""
    blocks = [b for b in blocks if (int(b[1].shape[1]), int(b[0].shape[1])) == (sizes[0], 2 * sizes[1]) and bool((b[4] >= 0).any())]
    if not blocks or not rows:
        return {}
    device = blocks[0][0].device
    at = 0 if device.type != "cuda" else torch.cuda.current_device() if device.index is None else device.index
    for key in [k for k in gr.SIDE if k[0] == at]:
        del gr.SIDE[key]
    most = min(gr.ROWS, gr.LANES // top_k)                       # (a longer round goes in pieces of so many rows, and a rest)
    lengths = sorted({n for T in rows for n in ({int(T)} if T <= most else {most, int(T) % most or most})})
    pairs = [p for p in sorted({(int(b[2]), int(b[3])) for b in blocks}, reverse=True) if gr._CHECKED.get((at, *p), False)]
    chosen: Dict[Tuple[int, int, int], int] = {}
    try:
        fixed = _asked()
        if not pairs or not gr.on():
            logger.info("%s on %s: these launches do not serve here", MARK, device)
            return {}
        if fixed:
            chosen = {(*p, T): fixed for p in pairs for T in lengths}
            logger.info("%s on %s: %d expert(s) side by side in every recorded round (%s)", MARK, device, fixed, ENV)
        else:
            if times is None:
                from flliper.srt.models.deepseek_v41_small import card_times, held

                times = lambda ways, device: card_times(ways, device, ahead=held(device))  # noqa: E731 -- (behind these launches themselves no card ever was: the host needs longer for a layer's five)
            from flliper.srt import formhp_vram_ledger as ledger

            t0, said = time.perf_counter(), []
            with ledger.scope(POST, _need_mib(lengths[-1], top_k, *sizes)):
                for p in pairs:
                    line = []
                    for T in lengths:
                        got = _clock([b for b in blocks if (int(b[2]), int(b[3])) == p], at, p, T, top_k, limit, times)
                        if got is None:
                            line.append(f"{T}: nobody here is asked for (stays)")
                            continue
                        us, experts = got
                        chosen[(*p, T)] = best = min(us, key=us.__getitem__)
                        line.append(f"{T}: {' / '.join(f'{us[n]:.0f}' for n in WAYS)} -> {best} ({experts:.1f} experts)")
                    said.append(f"types {p[0]} / {p[1]} {', '.join(line)}")
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            logger.info("%s on %s: us a layer that asks this card, by the rows of a round, with %s experts side by side -> what is recorded: %s | %d of %d rounds have fewer than %d, %.1f s (%s=%d: all as before)", MARK, device,
                        " / ".join(map(str, WAYS)), " | ".join(said), sum(n != gr.GROUPS for n in chosen.values()), len(chosen), gr.GROUPS, time.perf_counter() - t0, ENV, gr.GROUPS)
    except Exception as exc:  # noqa: BLE001 -- a start does not end for a faster way
        logger.error("%s NOT IN USE on %s: %s: %s; %d experts side by side, as before", MARK, device, type(exc).__name__, str(exc).strip()[:400], gr.GROUPS)
        return {}
    gr.SIDE.update({(at, *k): n for k, n in chosen.items() if n != gr.GROUPS})
    return chosen


@contextlib.contextmanager
def _with(at: int, pair: Tuple[int, int], rows: int, n: int):
    key = (at, *pair, rows)
    had = gr.SIDE.get(key)
    gr.SIDE[key] = n
    try:
        yield
    finally:
        gr.SIDE.pop(key)
        if had is not None:
            gr.SIDE[key] = had


def _clock(blocks: Sequence[Block], at: int, pair: Tuple[int, int], rows: int, top_k: int, limit: float, times: Callable[..., List[float]]) -> Optional[Tuple[Dict[int, float], float]]:
    """({experts side by side: us a layer}, experts a layer) over rounds of these layers; None = nobody asks for one of them. An error if two ways' answers are not the same."""
    asked = rounds_of(blocks, rows, top_k)
    if not asked:
        return None
    g, device = torch.Generator("cpu").manual_seed(rows), blocks[0][0].device
    kind = torch.float16 if gr.kind_of(device) == "sm70" else torch.bfloat16                  # (as the card's rounds have them)
    x = torch.randn((rows, int(blocks[0][1].shape[1])), generator=g, dtype=torch.float32, device="cpu").to(device, kind)
    w = (torch.rand((rows, top_k), generator=g, dtype=torch.float32, device="cpu") + 0.1).to(device)
    calls = [(x, b[0], b[1], int(b[2]), int(b[3]), ids.to(device), w, limit) for b, ids in asked]

    def way(n: int) -> None:
        with _with(at, pair, rows, n):
            for c in calls:
                gr.run(*c)

    for c in calls:
        with _with(at, pair, rows, WAYS[0]):
            want = gr.run(*c).double()
        for n in WAYS[1:]:
            with _with(at, pair, rows, n):
                gr.run(c[0].flip(-1), *c[1:])                    # (the work area holds other sums now)
                far = float((gr.run(*c).double() - want).norm() / want.norm().clamp_min(1e-30))
            if not far <= APART:
                raise ValueError(f"types {pair[0]} / {pair[1]}, {rows} rows: {far:.1e} between {n} experts side by side and {WAYS[0]}")
    us = times([lambda n=n: way(n) for n in WAYS], device)
    return {n: t / len(calls) for n, t in zip(WAYS, us)}, sum(int(ids[ids >= 0].unique().numel()) for _b, ids in asked) / len(asked)


def at_construction(arenas: Optional[Mapping[int, Any]], experts: Any, places: Callable[[int], Any], often: Any, rows: Optional[Sequence[int]], top_k: int) -> Dict[Tuple[int, int, int], int]:
    """formhp_construct.construct_rank's one line, on every card, when its experts lie there and nothing is recorded: :func:`settle` for them. ``arenas`` {layer: GgufArenaBlock} with ``places``: a layer -> the place of every expert
    of the model here, -1 = none; or None, and ``experts`` = a V100's (formhp_v100_experts_gguf, as the rank has it), who knows both himself. ``often`` [layers, experts of the model] = how often the placement has them asked for, None = all alike.
    Nothing for other formats. Never raises."""
    try:
        fields = _v100(experts) if arenas is None else [(l, a.w13, a.w2, int(a.t1), int(a.t2), torch.as_tensor(places(l)).to(torch.int32)) for l, a in sorted(arenas.items())
                                                        if getattr(a, "w13", None) is not None and getattr(a, "t1", None) in gr.TYPES and getattr(a, "t2", None) in gr.TYPES and a.t1 == getattr(a, "t3", None)]
        if not fields or not rows:
            return {}
        from flliper.srt.expfmt.kernel_impl.gguf_arena import activation_limit

        blocks = [(gu, down, t1, t2, at, torch.ones(len(at), dtype=torch.float64) if often is None else torch.as_tensor(often[l], dtype=torch.float64)) for l, gu, down, t1, t2, at in fields]
        if often is None:
            logger.info("%s: there is no list of how often the experts are asked for; the rounds are drawn as if all were alike", MARK)
        return settle(blocks, [int(r) for r in rows], int(top_k), activation_limit())
    except Exception as exc:  # noqa: BLE001 -- eight are always right
        logger.error("%s: the rounds of this card could not be looked at (%s: %s); %d experts side by side, as before", MARK, type(exc).__name__, str(exc).strip()[:400], gr.GROUPS)
        return {}


def _v100(x: Any) -> List[Tuple[int, torch.Tensor, torch.Tensor, int, int, torch.Tensor]]:
    """(layer, its two fields, their types, the place of every expert of the model) of a V100's library, or of what stands around it (formhp_onecat_tier.OneCatTierExperts)."""
    x = getattr(x, "lib", x)
    if not getattr(x, "one", False) or not hasattr(x, "g2l") or getattr(x, "act", None) == "fp16":
        return []
    return [(l, x.f["w13"][l], x.w2[l], int(x.types[l][0]), int(x.types[l][2]), x.g2l[x.li[l]].to("cpu", torch.int32)) for l in x.layers if x.types[l][0] == x.types[l][1] and x.types[l][0] in gr.TYPES and x.types[l][2] in gr.TYPES]
