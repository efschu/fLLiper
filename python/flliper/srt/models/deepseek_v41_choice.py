# SPDX-License-Identifier: Apache-2.0
"""A round's router in two launches: the products, and the choice together with what the window of the experts makes of it (layers/moe/formhp_csrc/formhp_ds41_small.cuh: ``dots``, ``choose``).

WHY. Behind the router's products a round made its choice (9.3 us a block on a 5090, for one token as for sixteen: it reads 24 values one behind the other, each waited for) and then the window's tables of it
(layers/moe/formhp_window_prep.py: 3.5 to 4 us); a round of more than eight tokens had its products in two launches. All of it stands in front of the request to the other cards: 0.8 to 1.1 ms of a round
(traces of 29.12., one conversation with three tokens, four with twelve).

WHAT IT DOES. ``choose`` reads the scores at once, chooses by the same arithmetic in the same order, two equal ones the lower number first, looks up where the chosen are, and counts what the window counts. ``dots`` takes twelve
and sixteen tokens. On a card that can, ``choose`` begins while the products end. Recorded rounds alone (and their warm-up): any other window makes its tables as before.

THE START ASKS BOTH WAYS (:func:`settle`), before anything is recorded: every block's own matrix and bias, over the rows this model's routers read of a real text (:func:`states`; without the experts of other cards, which are not there
yet), over the same rows with experts made equal, and over scores that are no numbers. The experts have to be the same, in the same order, and the weights and tables the same bits; one that is not leaves everything as it was.
Then the clock decides for every number of tokens. What that takes of the card is booked while it lasts, and goes back to the driver behind it.

AND IN A RECORDING (:func:`_played`). Called one by one the products are long done when the choice is launched, so none of that sees a choice that reads a score before it is written. In a recorded round the two stand one right
behind the other: all of them are recorded as they serve, the scores overwritten with NaN in front of every play, and all that comes of them compared on the card. One that is another leaves the overlap out; one more, all of it.
(In service nobody else would notice: FORMHP-ROUND-TALLY counts whether the experts a router has named were computed, not whether they are the right ones.)

``FLLIPER_DS41_CHOICE`` = 1 (default) | late: the choice begins when the products have ended | 0: three or four launches, as before. Read once, at the start.

Third-party project: Basalt (MIT), src/kernels/cuda/router.cu and include/basalt/kernels/pdl.hpp: a warp a token, and launches that begin while the one ahead ends."""

from __future__ import annotations

import logging
import math
import os
import time
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import torch

from flliper.srt.models import deepseek_v41_small as S

logger = logging.getLogger(__name__)
MARK, ENV = "DS41-CHOICE", "FLLIPER_DS41_CHOICE"
#: blocks a clocked call goes through; tokens of the text at the most; what its memory is called in the card's books
BLOCKS, TOKENS, POST = 8, 256, "DS41-CHOICE: a text through the model at the start"
#: times the recording of all blocks and all numbers of tokens is played: 40 000 choices for 40 blocks and ten of them, some 20 us each; and launches of deepseek_v41_small.held beside every second one
PLAYS, BESIDE = 100, 8
#: what the routers read at the start: prose in two languages, code, numbers
TEXT = ("The lighthouse keeper had not expected visitors before spring, so when somebody knocked he let the kettle boil over. \"You are early,\" he said, and moved a chair to the stove.\n\n"
        "Im Mittelalter entstand ein Fenster aus vielen kleinen Scheiben, weil niemand eine große ohne Blasen gießen konnte; Blei hielt sie zusammen.\n\n"
        "def median(values: list[float]) -> float:\n    ordered = sorted(values)\n    n = len(ordered)\n    if n == 0:\n        raise ValueError(\"no values\")\n"
        "    return ordered[n // 2] if n % 2 else (ordered[n // 2 - 1] + ordered[n // 2]) / 2\n\n{\"id\": 4711, \"price\": 12.95, \"tags\": [\"new\", \"sale\"], \"stock\": null}\n\n"
        "Water boils at 100 °C at sea level, at 93 °C in a town 2000 m up, and at 71 °C on the summit of Mount Everest. Why?")


def on() -> bool:
    return os.environ.get(ENV, "1").strip().lower() not in ("0", "false", "off", "no")


def late() -> bool:
    return os.environ.get(ENV, "1").strip().lower() == "late"


class Chosen(NamedTuple):
    """What :meth:`FormhpGraphWindow._fused_prep` finds made: of this block, for these very tensors."""
    layer: int
    ids: torch.Tensor
    w: torch.Tensor
    prep: Tuple[torch.Tensor, ...]


class Choice:
    """``choice(l, scores, bias, k, scale)`` -> (ids int64 [T, k], weights fp32 [T, k]) as the router's kernel makes them, with the window's tables beside them; None = this is no round for it, nothing was launched."""

    def __init__(self, small: Any, quick: Dict[int, bool], window: Optional[Callable[[int], Any]] = None):
        if window is None:
            from flliper.srt.formhp_worker_forward import host_window_choice as window
        self.small, self.quick, self.window = small, dict(quick), window

    def __call__(self, l: int, scores: torch.Tensor, bias: torch.Tensor, k: int, scale: float) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        T = int(scores.shape[0])
        window = self.window(T) if self.quick.get(T) else None
        at = None if window is None else window.choice_tables(l, T)
        got = None if at is None else self.small.choose(scores, bias, k, scale, at)
        if got is None:
            return None
        window.chosen = Chosen(l, got[0], got[1], got[2:])
        return got[0], got[1]


# ---- the start
def spread(n: int, k: int) -> List[int]:
    """``k`` of the numbers 0 .. n - 1 from the first to the last, or all of them."""
    return list(range(n)) if n <= k else [i * (n - 1) // (k - 1) for i in range(k)]


def states(text: Any, embed: Any, model_dir: str) -> Dict[int, torch.Tensor]:
    """block -> rows its router reads (fp32 [:data:`deepseek_v41_small.CHOICES`, hidden]) of :data:`TEXT`, by the model itself on this card alone: the experts add nothing, everything else is there."""
    from tokenizers import Tokenizer

    from flliper.srt.models import deepseek_v41 as D

    if embed is None:
        raise ValueError("nobody gives the tokens' rows")
    ids = torch.tensor(Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json")).encode(TEXT).ids[:TOKENS], dtype=torch.int64)
    got: Dict[int, torch.Tensor] = {}

    def tap(what: str, l: int, v: Any) -> None:
        if what == "read" and l not in got:                      # (as many as the widest round asks with, from all over the text: 20 MiB for all blocks in the place of 200)
            got[l] = v[torch.tensor(spread(int(v.shape[0]), S.CHOICES), dtype=torch.int64, device=v.device)].float()

    mine = {"tap": tap, "experts": lambda l, x, ids, w: torch.zeros_like(x, dtype=torch.float32), "wave": None, "idle": lambda l, rows=0: None, "batch": None}
    before = {name: text.__dict__[name] for name in mine if name in text.__dict__}
    text.__dict__.update(mine)
    try:
        text.rows(ids, D.V41State.new(text.cfg), embed(ids))
    finally:
        for name in mine:
            text.__dict__.pop(name, None)
        text.__dict__.update(before)
    return got


def _tables(E: int, device: Any, seed: int, rows: int) -> Any:
    """Made-up places: four in ten experts here, some in a place without memory, a tenth in host RAM; the last of several rows does not count."""
    from flliper.srt.layers.moe.formhp_window_prep import Tables

    g = torch.Generator("cpu").manual_seed(seed)
    tier = torch.tensor([0, 0, 0, 0, 1, 1, 2, 3, 4, 5], dtype=torch.uint8)[torch.randint(0, 10, (E,), generator=g)]
    counts = torch.ones(max(rows, 1), dtype=torch.int8)
    counts[-1] = int(rows < 3)
    at = Tables(tier, torch.randperm(E, generator=g).to(torch.int16), torch.randperm(E, generator=g).to(torch.int32), torch.zeros(1, dtype=torch.int64), torch.zeros(E, dtype=torch.int32), counts,
                torch.tensor([E * 9 // 10], dtype=torch.int32), torch.zeros(1, dtype=torch.int64), 0, 3)
    return at._replace(**{n: getattr(at, n).to(device) for n in at._fields[:8]})


def as_before(k: Any, scores: torch.Tensor, bias: torch.Tensor, top_k: int, scale: float, at: Any, prep: Any = None) -> Tuple[torch.Tensor, ...]:
    """What :meth:`Small.choose` has to come to: the router's own kernel, then the window's (``prep``; None: its torch form)."""
    from flliper.srt.layers.moe import formhp_window_prep as wp

    ids, w = k.pick(scores, bias, top_k, scale)
    err = torch.zeros(1, dtype=torch.int64, device=scores.device)
    rest = dict(tier_host=at.on_host, tier_cpu=at.on_cpu, rmask=at.counts, bound=at.bound, rguard=at.beyond)
    got = None if prep is None else wp.window_prep(prep, ids, w, at.tier, at.slot, at.row, err, at.cold, at.heat, **rest)
    return (ids, w, *(got if got is not None else wp.reference_prep(ids, w, at.tier, at.slot, at.row, err, at.cold, at.heat, **rest)))


#: what the parts of a choice are called where they differ
PARTS = ("experts", "weights", "numbers for the window", "weights for the window", "rows of host RAM", "weights there", "places on this card", "weights here")


def differs(k: Any, scores: torch.Tensor, bias: torch.Tensor, top_k: int, scale: float, seed: int = 0) -> str:
    """"" or the first part of the joint choice of ``scores`` [T, E] that is not, bit for bit, what the two launches make."""
    T, E = int(scores.shape[0]), int(scores.shape[1])
    a, b = _tables(E, scores.device, seed, T), _tables(E, scores.device, seed, T)
    got, want = k.choose(scores, bias, top_k, scale, a), as_before(k, scores, bias, top_k, scale, b)
    if got is None:
        return "it does not take the round"
    for name, x, y in zip(PARTS, got, want):
        if x.dtype != y.dtype or not torch.equal(x, y):
            return f"other {name}"
    for name in ("cold", "heat", "beyond"):
        if not torch.equal(getattr(a, name), getattr(b, name)):
            return f"another count ({name})"
    return ""


def alike(scores: torch.Tensor, bias: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """The same scores with experts made equal: every row's best one twice more, in places of other lanes and of its own, all with one bias."""
    s, b = scores.clone(), torch.zeros_like(bias)
    E, best = int(s.shape[1]), s.argmax(-1)
    for away in (32, 7):
        s.scatter_(1, ((best + away) % E)[:, None], s.gather(1, best[:, None]))
    return s, b


def _check(text: Any, k: Any, rows: Dict[int, torch.Tensor], tokens: Sequence[int]) -> str:
    """"" or the block and the round that chooses otherwise."""
    c = text.cfg
    for l in range(c.layers):
        p = f"layers.{l}.ffn.gate."
        x, w, bias = rows[l], text.raw(p + "weight"), text.get(p + "bias")
        for i, T in enumerate(tokens):
            if l % len(tokens) != i and T != max(tokens):       # (every block with the widest round, and with one other)
                continue
            some = x[torch.arange(T, device=x.device) % int(x.shape[0])]
            s = k.dots(some, w)
            if not torch.equal(s, torch.cat([k.dots(v.contiguous(), w) for v in some.split(S.TOKENS)])):
                return f"block {l}, {T} tokens: other scores in one launch"
            holes = s.clone()
            holes[0, ::3], holes[-1] = float("nan"), float("nan")
            for what, a, b in (("", s, bias), (", experts made equal", *alike(s, bias)), (", scores that are no numbers", holes, bias)):
                if (why := differs(k, a, b, c.top_k, c.route_scale, seed=l)):
                    return f"block {l}, {T} tokens{what}: {why}"
    return ""


def _tape(call: Callable[[], Any]) -> Callable[[], None]:
    """``call`` recorded -> what plays it."""
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, capture_error_mode="thread_local"):
        call()
    return g.replay


def _in_two(got: Sequence[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
    """All :data:`PARTS` of a choice as two tensors: the numbers, int32 [T, 4 k], and the weights, fp32 [T, 4 k]."""
    return torch.cat([v.to(torch.int32) for v in got[::2]], 1), torch.cat(list(got[1::2]), 1)


def _played(text: Any, k: Any, rows: Dict[int, torch.Tensor], tokens: Sequence[int], tape: Callable[..., Callable[[], None]], prep: Any = None) -> Tuple[str, float]:
    """("" or how many choices of a recording were not those the products lead to, MiB of the card the driver has for the recording): every block with every number of ``tokens``, the products and the choice launched as a round
    launches them, :data:`PLAYS` times. All that comes of a choice is compared: the experts are computed by the window's tables, not by the numbers the router names. Every second time another stream works beside it, as in a round."""
    c, dev, asks = text.cfg, torch.device(text.device), []
    card = dev.type == "cuda"
    at = _tables(int(text.get("layers.0.ffn.gate.bias").shape[0]), dev, 0, S.CHOICES)
    for l in range(c.layers):
        p = f"layers.{l}.ffn.gate."
        w, bias, x = text.raw(p + "weight"), text.get(p + "bias"), rows[l]
        for T in tokens:
            some = x[:T] if int(x.shape[0]) >= T else x[torch.arange(T, device=dev) % int(x.shape[0])]
            asks.append((some, w, bias, _in_two(as_before(k, k.dots(some, w), bias, c.top_k, c.route_scale, at, prep))))
    wrong, scores = torch.zeros(1, dtype=torch.int64, device=dev), []

    def all_of_them() -> None:
        scores.clear()
        for x, w, bias, (numbers, weights) in asks:
            s = k.dots(x, w)
            a, b = _in_two(k.choose(s, bias, c.top_k, c.route_scale, at))
            scores.append(s)                                     # (kept: nobody else's memory, and to be overwritten)
            wrong.add_((a != numbers).any() | (b != weights).any())

    stands = lambda: torch.cuda.mem_get_info(dev)[0] + torch.cuda.memory_reserved(dev) if card else 0  # noqa: E731
    before = stands()
    play = tape(all_of_them)
    took = (before - stands()) / 2 ** 20
    wrong.zero_()                                                # (a recording runs nothing; whoever plays without one has run it once)
    other, busy = (torch.cuda.Stream(dev), S.held(dev)) if card else (None, None)
    for n in range(PLAYS):
        for s in scores:
            s.fill_(float("nan"))
        if other is not None and n % 2:
            with torch.cuda.stream(other):
                for _ in range(BESIDE):
                    busy()
        play()
    n = int(wrong)
    if other is not None:
        other.synchronize()
    return f"{n} of {PLAYS * len(asks)} choices in a recording are not those of the products in front of them" if n else "", took


def price_mib(c: Any) -> int:
    """MiB of the card :func:`settle` takes at its peak, booked for as long as it runs: the rows of every block that are kept; of a token of the text, while a block's attention runs, its streams, its raw rows of all blocks,
    its queries and answers, ten rows of its own, its picks; a search's scores; a source block's two matrices in fp32; and a quarter more, for torch takes memory in whole segments. (Without a card:
    test_the_text_of_the_router_s_question_fits_its_post.) The unpacked weights have a place of their own, booked with the text model."""
    row = 4 * c.hidden
    token = c.hc * row + 4 * c.head_dim * c.layers + 4 * c.heads * c.head_dim + 10 * row + 32 * c.index_topk + 8 * c.candidate_blocks
    return math.ceil(1.25 * (c.layers * S.CHOICES * row + TOKENS * token + 3 * 4 * c.index_heads * TOKENS ** 2 + 2 * c.head_dim * row) / 2 ** 20)


def _stands(dev: torch.device) -> Tuple[int, int]:
    """Bytes of the card this process's tensors have, and torch altogether."""
    return (int(torch.cuda.memory_allocated(dev)), int(torch.cuda.memory_reserved(dev))) if dev.type == "cuda" else (0, 0)


def settle(text: Any, k: Any, tokens: Sequence[int], model_dir: str = "", embed: Optional[Callable[[torch.Tensor], torch.Tensor]] = None, times: Optional[Callable[..., List[float]]] = None,
           window: Any = None, tape: Optional[Callable[..., Callable[[], None]]] = None) -> Optional[Choice]:
    """The choice of the rounds of ``tokens``, or None = the launches of before. ``k`` = the text's kernels (deepseek_v41_small.of); ``embed(ids)`` = the tokens' rows on the card. Before anything is recorded, and while the card
    has gigabytes that nobody uses yet: what it takes is booked (:func:`price_mib`) until it has gone back to the driver. Where there is no room for it, nothing is asked and everything stays as it was."""
    if k is None:
        return None
    k.wide, k.early = (), not late()
    if not on():
        logger.info("%s off (%s=0): a round's router in three launches, in four from twelve tokens on", MARK, ENV)
        return None
    from flliper.srt import formhp_vram_ledger as ledger

    tokens, t0, dev, got, why, used = sorted(T for T in set(tokens) if T <= S.CHOICES), time.perf_counter(), torch.device(text.device), None, "", ""
    try:
        mib = price_mib(text.cfg)
        with ledger.scope(POST, mib):
            card, before = dev.type == "cuda", _stands(dev)
            free = torch.cuda.mem_get_info(dev)[0] if card else 0
            if card:
                torch.cuda.reset_peak_memory_stats(dev)
            loader = torch.get_default_dtype()
            torch.set_default_dtype(torch.float32)               # (the loader has the checkpoint's type set for all of torch; the model's own code is written for the server's)
            try:
                got = _ask(text, k, tokens, model_dir, embed, times, tape)
            except Exception as exc:  # noqa: BLE001 -- a start does not end for a faster way. (Kept as words: its frames hold the rows)
                why = f"{type(exc).__name__}: {str(exc).strip()[:400]}"
            finally:
                torch.set_default_dtype(loader)
            if card:
                peak = (int(torch.cuda.max_memory_allocated(dev)) - before[0]) / 2 ** 20
                torch.cuda.empty_cache()
                after = _stands(dev)
                used = (f"; {peak:.0f} MiB of the card at its peak, {mib} booked meanwhile, behind it {(after[0] - before[0]) / 2 ** 20:+.1f} MiB in tensors and {(after[1] - before[1]) / 2 ** 20:+.1f} in torch's hands, "
                        f"{(torch.cuda.mem_get_info(dev)[0] - free) / 2 ** 20:+.1f} free on the card")
                if peak > mib:
                    logger.error("%s took more of the card than was booked: %.0f MiB for %d", MARK, peak, mib)
    except Exception as exc:  # noqa: BLE001 -- nor for want of room (formhp_vram_ledger.ScopeOverFreeError): then nothing has been launched
        got, why = None, f"{type(exc).__name__}: {str(exc).strip()[:400]}"
    if got is None:
        k.wide = ()
        logger.error("%s NOT IN USE: %s; a round's router in three launches or four, as before%s", MARK, why, used)
        return None
    quick, k.wide, said, whence = got
    logger.info("%s right: every block chooses the same experts, with the same weights and tables, over %s; us a block on the card by the tokens of a round, products + choice + the window's tables -> products + the joint one%s: "
                "%s | %d of %d rounds take it, %.1f s%s (%s=0: none)", MARK, whence, " / with wide products", ", ".join(said), sum(quick.values()), len(quick), time.perf_counter() - t0, used, ENV)
    return Choice(k, quick, window) if any(quick.values()) else None


def _ask(text: Any, k: Any, tokens: Sequence[int], model_dir: str, embed: Any, times: Any, tape: Any = None) -> Tuple[Dict[int, bool], Tuple[int, ...], List[str], str]:
    """(tokens of a round -> the joint choice is faster, the widths ``dots`` takes besides, the times in words, over which rows); raises where one choice is another. ``tape``: what records (None: the card's)."""
    c, dev = text.cfg, text.device
    try:
        rows, whence = states(text, embed, model_dir), "the rows its routers read of a text"
        if sorted(rows) != list(range(c.layers)):
            raise ValueError(f"{len(rows)} of {c.layers} blocks were heard")
    except torch.cuda.OutOfMemoryError:
        raise                                                    # (more than was booked: nothing else is tried)
    except Exception as exc:  # noqa: BLE001 -- said aloud, and made-up rows stand in for them
        logger.error("%s: no rows of a text at the start (%s: %s); made-up ones are taken", MARK, type(exc).__name__, str(exc).strip()[:300])
        g = torch.Generator("cpu").manual_seed(4)
        made = torch.randn((max(tokens), c.hidden), generator=g, dtype=torch.float32).to(dev)
        rows, whence = {l: made for l in range(c.layers)}, "made-up rows"
    k.wide = S.WIDE
    why = _check(text, k, rows, tokens)
    if why:
        raise ValueError(why)
    quick, said, wide = {}, [], set()
    prep = _prep(c, dev)
    if times is None:
        from flliper.srt.models.deepseek_v41_small import card_times as times
    some = []
    for l in range(0, c.layers, max(1, c.layers // BLOCKS)):
        p = f"layers.{l}.ffn.gate."
        some.append((text.raw(p + "weight"), text.get(p + "bias"), rows[l], _tables(int(text.get(p + "bias").shape[0]), dev, l, S.CHOICES)))
    for T in tokens:
        given = [(w, b, x[torch.arange(T, device=dev) % int(x.shape[0])], at) for w, b, x, at in some]

        def old() -> None:
            k.wide = ()
            for w, b, x, at in given:
                as_before(k, k.dots(x, w), b, c.top_k, c.route_scale, at, prep)

        def new(widths: Tuple[int, ...]) -> None:
            k.wide = widths
            for w, b, x, at in given:
                k.choose(k.dots(x, w), b, c.top_k, c.route_scale, at)

        ways = [old, lambda: new(())] + ([lambda: new(S.WIDE)] if S.pieces(T, S.WIDE) != S.pieces(T, ()) else [])
        us = [v / len(given) for v in times(ways, dev)]
        quick[T] = min(us[1:]) < us[0]
        if quick[T] and len(us) > 2 and us[2] < us[1]:
            wide |= {n for n in S.pieces(T, S.WIDE) if n in S.WIDE}
        said.append(f"{T}: {us[0]:.1f} -> {' / '.join(f'{v:.1f}' for v in us[1:])}{'' if quick[T] else ' (stays)'}")
    some = given = None
    k.wide = tuple(n for n in S.WIDE if n in wide)
    if tape is None and dev.type == "cuda":
        tape = _tape
    mine = [T for T in tokens if quick[T]]
    if tape is not None and mine:
        why, took = _played(text, k, rows, mine, tape, prep)
        if why and k.early:
            logger.error("%s: %s, where it may begin while they end; it begins when they have ended", MARK, why)
            k.early = False
            why, took = _played(text, k, rows, mine, tape, prep)
        if why:
            raise ValueError(why)
        said.append(f"{PLAYS * len(mine) * c.layers} choices of a recording right, begun {'while the products end' if k.early else 'behind the products'} ({took:.0f} MiB of the driver's for it)")
    return quick, k.wide, said, whence


def _prep(c: Any, dev: torch.device) -> Any:
    """The window's own kernel, for the clock; None = its torch form (a card without Triton has nothing else)."""
    from flliper.srt.layers.moe import formhp_window_prep as wp

    return wp.WindowPrep(c.experts, dev) if wp._HAS_TRITON and dev.type == "cuda" else None
