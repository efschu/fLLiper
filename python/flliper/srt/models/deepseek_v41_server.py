# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1-Flash behind the server's forward contract, under Form B: the HOST card holds the text model without its routed experts (EXL3 rows as
shipped), every rank the experts the boot plan placed on it. The conversation's state is kept HERE per request slot (``deepseek_v41.V41State``), not in the
runtime's K/V pool; with one request slot it is taken up again by the next question (``deepseek_v41_keep``), with more, or with ``--disable-radix-cache``, a prompt
is read from its first token on. The prompt runs in pieces; with one request slot a token is the fixed step of ``deepseek_v41_step`` (recorded as a CUDA graph per
context rung), with more slots the sequence form.

Images: no encoder is resident. Before a prompt is admitted the runtime's vision lease (``pdflip/vision_rank_runner``, tower family ``deepseek-v41``) turns every image into the rows of its tokens; here they take the places
of the embedding's (:meth:`DeepseekV41ForCausalLM._token_rows`). Which tokens are an image's is said by their numbers, in every way a prompt can go (``deepseek_v41``: AN IMAGE).

Fremdprojekt: the structure follows this tree's ``mistral_large_5.MistralLarge5ForCausalLM`` (its own-state path and ``_init_formb``)."""

from __future__ import annotations

import contextlib
import functools
import logging
import math
import os
import time
import types
from collections import deque
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

from flliper.srt.model_loader.exl3_dense import is_routed_expert, match_expert
from flliper.srt import formhp_goes_on
from flliper.srt import formhp_grammar_now as grammar_now
from flliper.srt import formhp_kv_index_vmm, formhp_rows
from flliper.srt import projection as _projection
from flliper.srt.models import deepseek_v41 as D
from flliper.srt.models import deepseek_v41_draft_experts as draft_experts
from flliper.srt.models import deepseek_v41_beside, deepseek_v41_choice, deepseek_v41_dspark, deepseek_v41_engram_pack, deepseek_v41_engram_rows, deepseek_v41_few_rows, deepseek_v41_index, deepseek_v41_keep, deepseek_v41_meter, deepseek_v41_over, deepseek_v41_prompt_attn, deepseek_v41_repeat, deepseek_v41_round_attn, deepseek_v41_round_row, deepseek_v41_round_turn, deepseek_v41_router, deepseek_v41_said, deepseek_v41_short, deepseek_v41_small, deepseek_v41_tables, deepseek_v41_take, deepseek_v41_tiles, deepseek_v41_trace, deepseek_v41_widths, deepseek_v41_words
from flliper.srt.models.deepseek_v41_ahead import Ahead
from flliper.srt.models.deepseek_v41_embed import EmbedFile, open_table
from flliper.srt.models.deepseek_v41_pd import Middle
from flliper.srt.models.deepseek_v41_step import abreast, DRAFT_LOOKS, Fixed, Gate

logger = logging.getLogger(__name__)

#: the folder with the two fp8 Engram shards and their index (deepseek-ai/DeepSeek-V4.1-Flash-1214, shards 47 / 48)
ENV_ENGRAM = "FLLIPER_DS41_ENGRAM_DIR"
#: context widths a decode graph is recorded at, besides the whole context
RUNGS = (8192, 65536, 262144)
#: tokens a round may have (the known one and drafts); which of them a round takes is said by the drafter's confidence and the rounds' measured times
ROUND_TOKENS = (1, 2, 3, 4, 6, 8, 12, 16, 20, 24)
#: ... and all of several conversations' together, at the most (deepseek_v41_small.TOKENS three times, deepseek_v41_index.TILE_ROUND twice): eight conversations have three each. With 8, four conversations had one draft each, and every one of their rounds stood at that
#: bound. With 16, four answers of code or JSON at once stood there again: nine rounds of ten had 16 rows, 13.4 of them stood, 31.5 ms. The partner cards record these widths and no other (:func:`round_widths`, formhp_rows)
ENV_ROWS, ROUND_ROWS = "FLLIPER_DS41_ROUND_ROWS", 24
#: rows of the rounds that read a prompt and nothing else (deepseek_v41_read), beside the widths above: the partner cards and the processor record them, too. ``FLLIPER_DS41_READ_ROWS`` = the widest of them, 0 = none.
#: A prompt pass of 139 tokens took 320 ms, for it is launched from Python block by block; a round's price is its rows'
READ_TOKENS = (32, 64, 128)
ENV_READ, READ_ROWS = "FLLIPER_DS41_READ_ROWS", 128
#: ... and in a recording's number, behind the widest of :data:`APART`'s: this, and its place among them
READ = 60
#: more in a recording's number (:meth:`DeepseekV41ForCausalLM.decode_graph_rungs`): its tokens may be of any conversations
APART = 32
#: a recording's number is its context width times this, and its tokens (:data:`APART` more)
RUNG = 64
#: tokens of the widest round of one conversation: more than the drafter's proposals and one, where the conversation's own text goes on behind them (deepseek_v41_repeat). The partner cards and the processor take :data:`ROUND_ROWS`
ENV_WIDE, WIDE = "FLLIPER_DS41_ROUND_TOKENS", 16
#: FLLIPER_DS41_PROMPT_TAIL=0: every block computes every prompt token (the comparison)
PROMPT_TAIL = os.environ.get("FLLIPER_DS41_PROMPT_TAIL", "1") != "0"
#: FLLIPER_DS41_DRAFTS: tokens the checkpoint's own drafter proposes a round (0 = no drafter, at most its block of 5)
ENV_DRAFTS = "FLLIPER_DS41_DRAFTS"


def drafts() -> int:
    return max(0, min(5, int(os.environ.get(ENV_DRAFTS, "") or 5)))


def widest() -> int:
    """Tokens of the widest round of a conversation: buffers, rings and recordings are made for it, and the plan books them. One and the drafter's proposals, or more where the text goes on behind them."""
    from flliper.srt.speculative import formhp_text_repeat

    own, asked = 1 + drafts(), int(os.environ.get(ENV_WIDE, "").strip() or min(WIDE, round_rows()))
    if own < 6 or asked <= own or not formhp_text_repeat.on():
        return own
    if asked not in ROUND_TOKENS:
        raise ValueError(f"{ENV_WIDE}={asked}: a round has one of {ROUND_TOKENS} tokens")
    if asked > round_rows():
        raise ValueError(f"{ENV_WIDE}={asked}: more than the widest round of all, {ENV_ROWS}={round_rows()}")
    return asked


def round_rows() -> int:
    """Tokens of the widest round there is, whoever they are of: 8, 12, 16, 20 or 24."""
    asked = int(os.environ.get(ENV_ROWS, "").strip() or ROUND_ROWS)
    if asked not in ROUND_TOKENS or asked < 8:
        raise ValueError(f"{ENV_ROWS}={asked}: the widest round has one of {tuple(n for n in ROUND_TOKENS if n >= 8)} tokens")
    return asked


#: ``FLLIPER_DS41_ROUND_ROWS_NOW`` (every round, for the switch file): several conversations' rounds have so many tokens at the most, of those that are recorded; empty = all of them. To compare two widths in one start
ENV_NOW = "FLLIPER_DS41_ROUND_ROWS_NOW"


#: how far a conversation's rows may be off by rounding when others share the drafter's launch, of their largest value (``_drafts_apart``)
DRAFTS_OFF = 0.25


def recorded(n: int) -> int:
    """The rows of the narrowest round there is for ``n`` tokens."""
    return next(k for k in ROUND_TOKENS if k >= n)


def each(talks: int) -> List[int]:
    """A token for each of so many conversations, and what is left of the narrowest round that has them (of five and of seven) for the last one."""
    return [1] * (talks - 1) + [1 + recorded(talks) - talks]


def rows_now(most: int) -> int:
    said = os.environ.get(ENV_NOW, "").strip()
    return min(most, max(8, int(said))) if said.isdigit() else most


def read_widths() -> Tuple[int, ...]:
    """The rows of the rounds this start has for prompts alone (:data:`READ_TOKENS`). They need rounds of drafts at all: without them nobody reads by rounds. A start that compares the two orders of a round (:func:`two_sets`)
    has none: its second set of recordings is booked for the answers' widths."""
    said = os.environ.get(ENV_READ, "").strip()
    most = READ_ROWS if not said else int(said)
    if most and most not in READ_TOKENS:
        raise ValueError(f"{ENV_READ}={most}: a round that reads a prompt has one of {READ_TOKENS} rows, 0 = there is none")
    return tuple(n for n in READ_TOKENS if n <= most) if widest() > 1 and not two_sets() else ()


def contexts(fixed: Any) -> Tuple[int, ...]:
    """The context widths the rounds of one conversation are recorded for, the narrowest first: what a search reads ends with the text. (All recordings together are one more than for a server of one conversation.)"""
    return (*(w for w in (RUNGS if fixed.talks == 1 else RUNGS[1:]) if w < fixed.ctx), fixed.ctx)


@functools.lru_cache(maxsize=4096)
def word_form(R: int, P: int, wide: int, block: int, parts: Tuple[Tuple[int, int], ...], drawn: Tuple[int, ...]) -> Tuple[int, np.ndarray, np.ndarray]:
    """What of a round's words (:meth:`DeepseekV41ForCausalLM.words_of`) hangs neither on its tokens nor on where they stand, for ``parts`` = (which conversation, how many tokens) of a round of ``R`` rows and ``P`` conversations at the most:
    (tokens of all, the words behind the ids with every place counted from its conversation's first token, whose conversation that is). Kept, for the card waits while the words are made, and the ways to share its rows come again."""
    n, first = sum(k for _w, k in parts), parts[0][1] if len(parts) == 1 else wide
    if n > R or len(parts) > P:
        raise ValueError(f"DS41: {n} tokens of {len(parts)} conversations, a round has {R} of {P}")
    rows, none, drafts = [sum(k for _w, k in parts[:i]) for i in range(len(parts))], [0] * (P - len(parts)), [-1] * R
    for (w, k), row, m in zip(parts, rows, drawn):
        m = min(m, k - 1)
        drafts[row: row + m] = [w * block + j for j in range(m)]
    form = ([i for _w, k in parts for i in range(k)] + [min(first + i, wide) for i in range(R - n)] + [k for _w, k in parts] + none + [w for w, k in parts for _ in range(k)] + [parts[0][0]] * (R - n)
            + rows + none + drafts + [0])
    return n, np.array(form, np.int64), np.array([i for i, (_w, k) in enumerate(parts) for _ in range(k)] + [0] * (R - n), np.int64)


def round_widths(talks: Optional[int] = None) -> Tuple[int, ...]:
    """The rows a round of a server for ``talks`` conversations may have (None = for several), for whoever records it beside this card (formhp_rows.own_widths): the partner cards and the processor."""
    most = widest() if talks == 1 else round_rows()
    return tuple(n for n in ROUND_TOKENS if n <= most) + read_widths()


#: (tokens, MiB) of the widest round recorded and the one pool all recordings share, by the start's own line (PDFLIP-GRAPH-POOL)
POOL_SEEN = (8, 100)


def wider_rounds_mib(t: Dict[str, Any], talks: int) -> int:
    """MiB of the card that rounds of ``talks`` conversations take beyond those of :data:`POOL_SEEN`'s width, by the checkpoint's text settings ``t``: the recordings' pool, as if all of it grew with the tokens, and a
    round's buffers. The plan books them (formhp_construct)."""
    more = (min(round_rows(), talks * widest()) if talks > 1 else widest()) - POOL_SEEN[0]
    return 0 if more <= 0 else math.ceil(more * (POOL_SEEN[1] / POOL_SEEN[0] + _row_bytes(t) / 2 ** 20))


#: MiB of the recordings' one pool a row of a round that reads a prompt takes: its streams and what a block makes of them; its search goes on in the room an answer's round has (deepseek_v41_step.SEARCHED). By two starts
#: (PDFLIP-GRAPH-POOL, the pool of the rounds): 480 MiB with a widest of 128 rows, 288 with one of 24. With 1.0, as it was held to be before, 64 MiB of the main card were booked by nobody
READ_ROW_MIB = 1.5


def read_rounds_mib(t: Dict[str, Any]) -> int:
    """MiB of the main card for the rounds that read prompts, by the checkpoint's text settings: what their widest takes of the pool, and its buffers; of every width the places its packed products are made in
    (:meth:`_Trunk._bundle`: they stand beside the pool); and for the answers that ride along what the head of their rows reads and makes (:meth:`DeepseekV41ForCausalLM.read_answers`), as if the drafter's pool, in which it runs, had
    room for nothing of it. (Its rings are in the windows' post: deepseek_v41_step.standing_rows.) The plan books them (formhp_construct)."""
    widths = read_widths()
    head = round_rows() * 4 * (int(t["vocab_size"]) + int(t["hidden_size"])) / 2 ** 20 if widths else 0.0
    return math.ceil(max(widths, default=0) * (READ_ROW_MIB + (_row_bytes(t) - 4 * int(t["vocab_size"])) / 2 ** 20) + sum(widths) * _product_bytes(t) / 2 ** 20 + head)


def _product_bytes(t: Dict[str, Any]) -> int:
    """Bytes a row of :meth:`_Trunk._bundle`'s places: of every product of a bundle its inputs and as much as its widest output, in fp16."""
    hidden, groups = int(t["hidden_size"]), int(t["o_groups"])
    bundles = ((2, hidden, int(t["moe_intermediate_size"])), (2, hidden, max(int(t["q_lora_rank"]), int(t["head_dim"]))),
               (groups, int(t["num_attention_heads"]) * int(t["head_dim"]) // groups, int(t["o_lora_rank"])))                        # (the shared expert's two; the queries' and the window's; the output's slices)
    return sum(2 * n * (k + out) for n, k, out in bundles)


#: MiB a row of a partner card's recording takes, by a 3080: what the widest took at one start, one of sixteen rows (8 MiB; 10 on a V100), as if all of it grew with the rows. (One of twenty-four took no more at the next: a good
#: deal of it does not.) Until a start has said what these take (FORMHP-PEERGRAPH-POOL)
PEER_ROW_MIB = 0.5


def read_peer_mib() -> float:
    """MiB of a partner card for the recordings of the rounds that read prompts. They share one pool, so the widest says what it has. (A V100 has a post of its own beside this, by the number of its recordings:
    formhp_plan.v100_rank_graph_extra_mib, 36 MiB for three.)"""
    return max(read_widths(), default=0) * PEER_ROW_MIB


def _row_bytes(t: Dict[str, Any]) -> int:
    """Bytes of the buffers a token of a round has: its logits; its embedding, and the streams the drafter reads; its Engram rows."""
    return 4 * (int(t["vocab_size"]) + int(t["hidden_size"]) * (1 + len(t["dspark_target_layer_ids"]))
                + len(t["engram_layer_ids"]) * (int(t["engram_max_ngram_size"]) - 1) * int(t["engram_n_heads"]) * int(t["engram_head_dim"]))


#: MiB cuBLAS has for each stream that has multiplied by it once, and how many do here: the rounds', the one beside them (deepseek_v41_beside), by the allocator's own picture of a start (FLLIPER_LOAD_MEMSNAP_DIR), and that of a
#: long prompt's pieces, which says so itself in front of the first one (deepseek_v41_pd.Middle._blas_ready)
CUBLAS_MIB, CUBLAS_STREAMS = 8.125, 3
#: .. what is left there: the abliteration's directions, the routers' and the gates' tables, 0.3 KiB behind a weight of the one piece
TABLES_MIB = 3.0
#: .. and what torch's blocks take beyond two thousand weights where each has its own (:data:`ENV_PIECE` = 0)
OWN_BLOCKS_MIB = 128.0


def one_piece() -> bool:
    return os.environ.get(ENV_PIECE, "1").strip() != "0"


def beside_mib(t: Dict[str, Any]) -> float:
    """MiB that stand on the main card from the start on beside the weights, the conversations' rows and what wider rounds take (:func:`wider_rounds_mib`), by the checkpoint's text settings ``t``. The plan books them."""
    return POOL_SEEN[0] * _row_bytes(t) / 2 ** 20 + CUBLAS_STREAMS * CUBLAS_MIB + TABLES_MIB + (0.0 if one_piece() else OWN_BLOCKS_MIB)


#: values up to which a plain tensor is kept in fp32 (the router's 384 x 5120 and everything smaller: 0.16 GiB more than as shipped)
WIDEN = 1 << 22
_SKIP = ("vision.", "aligner.", "image_")                       # (the images' encoder: read by the lease, for one image at a time)
_PARTS = ("trellis", "suh", "svh")
_UNREAD = (".mul1", ".mcg", ".compressor.ape")                      # (a rate and a codebook the shapes and the format say, too; of a compression this model does without)
#: ``FLLIPER_DS41_ONE_PIECE`` = 0: every weight of the text model has a block of its own of torch's allocator; else they stand one behind the other in one piece, each :data:`PIECE` bytes further or a multiple, as such blocks do
ENV_PIECE, PIECE = "FLLIPER_DS41_ONE_PIECE", 512
_SHARD = {"gate": ("w13_", "w1"), "up": ("w13_", "w3"), "down": ("w2_", "w2")}
ENV_PRODUCTS = "FLLIPER_DS41_FAST_PRODUCTS"


def fast_products() -> bool:
    """``FLLIPER_DS41_FAST_PRODUCTS`` (read at every call, also from the switch file): the queries' product (wq_b) and the output groups' (wo_a) of a prompt's attention through ExLlamaV3's launch, as wo_b;
    0 = through torch, as before."""
    return os.environ.get(ENV_PRODUCTS, "1").strip().lower() not in ("0", "false", "off", "no")


class _Block(nn.Module):
    """One decoder block as the runtime counts it; its tensors live in :class:`_Trunk`."""

    def __init__(self, layer: int):
        super().__init__()
        self.layer_id = int(layer)


class _MlpView:
    def __init__(self, experts: nn.Module):
        self.experts = experts


class Pace:
    """ms a round of n tokens takes: one straight line through the rounds so far, the old ones fading. A round's time jumps by a factor of two with the experts it finds in host RAM; a mean a
    size took those jumps for the price of a size and cut the rounds short (1 token 94 ms, 2 tokens 147, 3 tokens 102).

    How steep the line is only rounds of different sizes say. Where all have one size, as in a long answer of code, they say nothing, and the line keeps the slope of :data:`START` at the height the rounds have by now
    (:data:`HOLD`). It fell to 0 there: a wide round looked as cheap as a narrow one, the server took no other any more, and with one size alone the line never got its slope back."""

    #: before the first rounds: (tokens, ms, weight) by one start (one token 33 .. 43 ms, six 80 .. 92)
    START = ((1, 36.0, 20.0), (6, 85.0, 20.0))
    #: ... with the experts of a GGUF set (UD-IQ1_S: the faster quarter of settled rounds of 1, 2, 3, 4 and 6 tokens took 16.7, 17.3, 18.8, 19.7 and 23.2 ms). By the line above, twice as steep for its height, a server
    #: held rounds of six for 65 ms after 256 rounds, and took one or two tokens where four pay
    GGUF = ((1, 16.7, 20.0), (6, 23.2, 20.0))
    FADE = 0.995
    #: how much :data:`START`'s slope weighs against the rounds', for good: as so many rounds do of sizes that lie one token off their mean (200 rounds of all sizes, as many as count, weigh 600)
    HOLD = 100.0

    #: ms a conversation more costs before the first round of so many has been timed: its search and its drafts
    MORE = 1.5
    #: what is kept for the next start (:meth:`lasting`): the last rounds of each size, not a process' first ones (kernels are compiled, experts move in), and a size of which there are enough
    SETTLED, LAST, ENOUGH = 256, 512, 50

    def __init__(self, sizes: List[int], more: int = 0, start: Optional[Sequence[Tuple[int, float, float]]] = None):
        """``more`` = conversations beside the first one in these rounds. ``start`` = another line before the first rounds than :data:`START`."""
        self.sizes = list(sizes)
        self.START = tuple((n, ms + more * self.MORE, w) for n, ms, w in start or type(self).START)
        self.sums = [0.0] * 5                                    # weight, n, n^2, ms, n ms
        self._line_of: Tuple[Any, float, float] = (None, 0.0, 0.0)                               # (the sums, the line through them: :meth:`ms`)
        self.now = 1.0                                           # what the last few rounds have taken of what the line says
        #: tokens of a round -> what its rounds were since :meth:`said` was asked last: the ms of each; how many were chosen and the tokens hoped for; how many are over and the tokens that stood
        self.told: Dict[int, Tuple[List[float], List[float], List[int]]] = {}
        self.rounds, self.last = 0, {}                           # rounds so far; tokens of a round -> what the last settled ones took
        for n, ms, w in self.START:
            self._add(n, ms, w)

    def _add(self, n: int, ms: float, w: float = 1.0) -> None:
        self.sums = [s + w * x for s, x in zip(self.sums, (1.0, n, n * n, ms, n * ms))]            # (another list: :meth:`ms` goes by that)

    def _of(self, n: int) -> Tuple[List[float], List[float], List[int]]:
        return self.told.setdefault(int(n), ([], [0, 0.0], [0, 0]))

    def chose(self, n: int, hoped: float) -> None:
        """The next round has ``n`` tokens, ``hoped`` of them are expected to stand. (For :meth:`said` alone, as :meth:`stood`.)"""
        of = self._of(n)[1]
        of[0], of[1] = of[0] + 1, of[1] + hoped

    def stood(self, n: int, k: int) -> None:
        """A round of ``n`` tokens is over, ``k`` of them stand."""
        of = self._of(n)[2]
        of[0], of[1] = of[0] + 1, of[1] + int(k)

    def said(self) -> str:
        """What the rounds of every size were, and the count begins anew: how many, the ms from one to the next as they were measured (not the line's), the tokens hoped for and those that stood."""
        out = []
        for n, (ms, hoped, stood) in sorted(self.told.items()):
            ms = sorted(ms)
            took = "" if not ms else f" of {sum(ms) / len(ms):.1f} ms (" + ", ".join(f"{q} % {ms[min(len(ms) - 1, len(ms) * q // 100)]:.1f}" for q in (10, 25, 75, 90)) + ")"
            out.append(f"{n}: {stood[0]} rounds{took}, {hoped[1] / max(1, hoped[0]):.2f} hoped for, {stood[1] / max(1, stood[0]):.2f} stood")
        self.told = {}
        return " | ".join(out)

    def lasting(self) -> Dict[int, float]:
        """The middle ms of the settled rounds of every size there were enough of; {} = they say nothing about the next start: one size alone, or wider rounds that were quicker (whatever stood beside them)."""
        got = {n: sorted(ms)[len(ms) // 2] for n, ms in sorted(self.last.items()) if len(ms) >= self.ENOUGH}
        return got if len(got) > 1 and all(a <= b for a, b in zip(list(got.values()), list(got.values())[1:])) else {}

    @staticmethod
    def _line(ms: Any) -> Optional[Tuple[float, float, float]]:
        """(tokens, ms, ms a token more as a share of a round of one) of the middle of the line through ``ms`` by tokens; None = nothing, or nothing that rounds can have taken."""
        try:
            at = {int(n): float(v) for n, v in dict(ms or {}).items()}
        except (TypeError, ValueError):
            return None
        if len(at) < 2 or not all(1 <= n <= 64 and 1.0 <= v <= 1000.0 for n, v in at.items()):
            return None
        x, y = sum(at) / len(at), sum(at.values()) / len(at)
        per = sum((n - x) * (v - y) for n, v in at.items()) / sum((n - x) ** 2 for n in at)
        return (x, y, per / (y - per * (x - 1))) if 0.0 <= per <= y / x else None

    @classmethod
    def by(cls, ms: Any, listed: Sequence[Tuple[int, float, float]]) -> Tuple[Any, bool]:
        """(the line before the first rounds by what an earlier start has kept (:meth:`lasting`), None = nothing that can be used; is its slope the rounds' own?). ``listed`` = the list's line. The height is the rounds', the slope
        only if it is between half and twice the list's for that height. Wide rounds are chosen where the text is easy, whose experts are at hand, narrow ones where it is not: by such a day's times all sizes may look alike. A
        server that begins with that takes one size alone, learns nothing any more of the others, and the next start would begin the same way, for good."""
        mine, theirs = cls._line(ms), cls._line({n: v for n, v, _w in listed})
        if mine is None:
            return None, False
        x, y, share = mine
        own = 0.5 * theirs[2] <= share <= 2.0 * theirs[2]
        one = y / (1.0 + (share if own else theirs[2]) * (x - 1))
        return tuple((n, one * (1.0 + (share if own else theirs[2]) * (n - 1)), w) for n, _v, w in listed), own

    def took(self, n: int, ms: float) -> None:
        self._of(n)[0].append(float(ms))
        self.rounds += 1
        if self.rounds > self.SETTLED:
            self.last.setdefault(int(n), deque(maxlen=self.LAST)).append(float(ms))
        line = self.ms(n)
        ms = min(float(ms), 2.0 * line)                          # (a round that waited for a disk says nothing about its size)
        self.now += 0.25 * (ms / line - self.now)
        self.sums = [x * self.FADE for x in self.sums]
        self._add(int(n), ms)

    def best(self, sure: Sequence[float]) -> Tuple[float, int, float]:
        """The best round out of proposals that are this likely, each if the ones before it stand: (tokens a ms, how many tokens it computes, how many of them stand)."""
        got, stands, p, gain = (0.0, 1, 1.0), 1.0, 1.0, [1.0]
        for x in sure:
            p *= x
            stands += p
            gain.append(stands)
        most = len(gain)
        for n in self.sizes:
            if n <= most:
                rate = gain[n - 1] / self.ms(n)
                if rate > got[0]:
                    got = rate, n, gain[n - 1]
        return got

    def lately(self, n: int) -> float:
        """ms the next round of ``n`` tokens takes, by the last few rounds: a new topic makes all of them longer at once, the line follows over hundreds."""
        return self.now * self.ms(n)

    def ms(self, n: int) -> float:
        of, least, per = self._line_of
        if of is not self.sums:                                  # (asked for a size after the other while the card waits: the line is worked out once a round)
            least, per = self.line()
            self._line_of = self.sums, least, per
        return least + per * n

    def line(self) -> Tuple[float, float]:
        """(ms of a round without a token, ms a token more)."""
        w, x, xx, y, xy = self.sums
        (a, at_a, _w), (b, at_b, _w) = self.START
        slope = (at_b - at_a) / (b - a)
        slope *= y / w / (at_a + slope * (x / w - a))            # (as steep for its height as the line before the first rounds)
        per = (xy - x * y / w + self.HOLD * slope) / (max(0.0, xx - x * x / w) + self.HOLD)
        per = min(max(per, 0.0), y / x)                          # never cheaper with more tokens, never dearer a token than a round of its own
        return (y - per * x) / w, per


#: under this name a start leaves the next one what its rounds took. (What lies under "ms" has prompts' passes in it that ran between two rounds: nobody reads it.)
KEPT = "ms a round"


def timed(was: Optional[Tuple[float, int, Pace]]) -> float:
    """The round chosen last (when, its tokens, whose price it is) is over: what it took. -> now. (None = there was none, or a prompt has been read since: that was no round's time.)"""
    now = time.perf_counter()
    if was is not None and now - was[0] < 1.0:                   # (a longer gap is a pause between answers, no round)
        was[2].took(was[1], (now - was[0]) * 1e3)
    return now


def shared(rows: int, gains: Sequence[Sequence[float]], least: Sequence[float]) -> Optional[List[int]]:
    """``rows`` rows for conversations whose first n rows are worth ``gains[i][n - 1]``, each row less than the one before it: the split with the largest sum among those that give everybody ``least[i]`` and one row at the
    least; None = there is none. Everybody gets what he has to have, then row after row goes where it is worth most. (Sixteen rows for four conversations have some 300 splits, and the card waits while this is asked.)"""
    counts = []
    for g, need in zip(gains, least):
        n = next((n for n, x in enumerate(g, 1) if x >= need), None)
        if n is None:
            return None
        counts.append(n)
    left = rows - sum(counts)
    if left < 0 or rows > sum(map(len, gains)):
        return None
    for _ in range(left):
        best, to = -1.0, 0
        for i, (g, n) in enumerate(zip(gains, counts)):
            if n < len(g) and g[n] - g[n - 1] > best:
                best, to = g[n] - g[n - 1], i
        counts[to] += 1
    return counts


class _LayerView:
    """A block for the Form B construction: ``mlp.experts`` is the rank's tier module."""

    def __init__(self, experts: nn.Module):
        self.mlp = _MlpView(experts)

    def named_parameters(self):
        return iter(())


#: ``FLLIPER_DS41_GUESS`` = 0: the proposals are made when the host has decided on the token, not behind the round that names it
GUESS = os.environ.get("FLLIPER_DS41_GUESS", "1").strip() != "0"
#: ``FLLIPER_DS41_ENGRAM_GATE`` = 0: a round is launched when its Engram rows stand on the card; else as soon as its tokens are known, it waits for them itself (deepseek_v41_step.Gate)
ENGRAM_GATE = os.environ.get("FLLIPER_DS41_ENGRAM_GATE", "1").strip() != "0"
#: ``FLLIPER_DS41_BUNDLES`` = 0: a launch a packed product
BUNDLES = os.environ.get("FLLIPER_DS41_BUNDLES", "1").strip() != "0"
#: a round's shared expert starts in front of the block's router (:meth:`_begin`); 0 = behind the request to the other cards
SHARED_EARLY = os.environ.get("FLLIPER_DS41_SHARED_EARLY", "1").strip() != "0"
#: 1 = every length of a round is recorded twice in a start, the second time with the shared expert behind the request (as :data:`SHARED_EARLY` = 0 has it); which set a round replays says FLLIPER_ML5_WINDOW_FORK_ARM in
#: the switch file (1 = the early one, 0 = the other), from the next round on. For measuring: a start has one set otherwise
ENV_TWO_SETS = "FLLIPER_DS41_ROUND_AB"
#: rows up to which several packed products run as one launch (ExLlamaV3's bound is 32; a round has six)
BUNDLE_ROWS = 16
#: what every round reads of a block besides its packed products
_WIDE = ("_norm.weight", "norm.weight", "attn_sink", "_fn", "_base", "_scale", "gate.weight", "gate.bias", "compressor.wkv.weight", "compressor.wgate.weight", "indexer.wk.weight",
         "indexer.weights_proj.weight")


def stands_wide(name: str, numel: int, dtype: torch.dtype) -> bool:
    """Does the checkpoint's plain tensor ``name`` stand in fp32 on the card where the file has another type? The small ones do, a cast is a launch a use, but for the matrices whose kernels read 16 bits. The one place that
    says so: for :meth:`_Trunk.check`, and for who counts the card's bytes by the files' headers (4 a value then)."""
    return dtype != torch.float32 and numel <= WIDEN and not deepseek_v41_small.stays_half(name, dtype)


def weights_of(model_dir: str) -> Iterator[Tuple[str, int, torch.dtype, int, int]]:
    """(name, values, dtype, bytes in the file, bytes on the card) of every tensor :meth:`_Trunk.put` is given, by the headers of the shards: for the piece of memory they stand in, and for who books it."""
    from flliper.srt.model_loader import exl3_dense as xd
    from flliper.srt.model_loader.weight_utils import _SAFETENSORS_DTYPES

    elsewhere = {"__metadata__", "embed.weight", *deepseek_v41_engram_pack.booked(model_dir)[0]}
    for file in xd._index_files(model_dir):
        for name, t in xd._read_header(os.path.join(model_dir, file))[0].items():
            if (name in elsewhere or name.startswith(_SKIP) or name.endswith(_UNREAD) or is_routed_expert(name) or draft_experts.expert_of(name) is not None
                    or name.startswith("mtp.") and not drafts()):
                continue
            n, dtype, size = math.prod(int(d) for d in t["shape"]), _SAFETENSORS_DTYPES[t["dtype"]], int(t["data_offsets"][1]) - int(t["data_offsets"][0])
            yield name, n, dtype, size, 4 * n if name.rpartition(".")[2] not in _PARTS and stands_wide(name, n, dtype) else size


def two_sets() -> bool:
    return os.environ.get(ENV_TWO_SETS, "0").strip().lower() in ("1", "true", "on", "yes")


class _Trunk(nn.Module):
    """The host's tensors: packed linears (trellis / suh / svh) and the plain ones in the checkpoint's dtype."""

    def __init__(self, cfg: D.V41Config, home: torch.device):
        super().__init__()
        self.cfg, self.home = cfg, home
        self.packed: Dict[str, Dict[str, torch.Tensor]] = {}
        self.plain: Dict[str, torch.Tensor] = {}
        #: the Engram blocks' matrices in six bits (deepseek_v41_engram_pack.load); empty = the checkpoint's, in :attr:`plain`
        self.engram: Dict[int, torch.Tensor] = {}
        self.embed: Any = None
        self._had: Dict[int, torch.Tensor] = {}
        self._groups: Optional[torch.Tensor] = None
        self._bundles: Dict[Tuple[Tuple[str, ...], int], Any] = {}
        self._scratch: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        #: the products that go through ExLlamaV3's kernels for few rows (deepseek_v41_few_rows.settle); what is not here has the fixed launch
        self.few: Dict[Tuple[Any, ...], bool] = {}
        #: the shape of the fixed launch's tiles where another than the library's rule names was the fastest at the start (deepseek_v41_tiles.settle)
        self.tiles: Dict[Tuple[Any, ...], int] = {}
        #: what the library said to the last packed product: 0 = its kernels for few rows ran, else the number of a shape
        self.launched: Any = None
        #: what computes them for more tokens than the library's kernels take (deepseek_v41_exl3_rows.Wide)
        self.wide: Any = None
        #: the piece of memory the weights stand in (:meth:`room`; None = each has a block of its own), how far it is taken, and how many found no place in it
        self.piece: Optional[torch.Tensor] = None
        self._taken = self.beside = 0

    def room(self, model_dir: str) -> None:
        """One piece of the card's memory for all the weights :meth:`put` is about to be given. torch gives a tensor the whole of a free block if less than 1 MiB of it would be left (127 MiB with the two thousand tensors
        here), and a segment's rest of some MiB stays empty between them."""
        self.piece, self._taken, self.beside = None, 0, 0
        if not one_piece():
            return
        try:
            need = sum(-(-stands // PIECE) * PIECE for *_name, stands in weights_of(model_dir))
        except Exception as exc:  # noqa: BLE001 -- a start does not end for this: said, and torch lays them
            logger.warning("DS41 text model: the headers of %s say no sizes (%s: %s), every weight has a block of its own", model_dir, type(exc).__name__, str(exc)[:200])
            return
        self.piece = torch.empty(need, dtype=torch.uint8, device=self.home)

    def _stand(self, t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        n = t.numel() * dtype.itemsize
        if self.piece is None or self._taken + n > self.piece.numel():
            self.beside += self.piece is not None
            return t.to(self.home, dtype)
        at, self._taken = self._taken, self._taken + -(-n // PIECE) * PIECE
        return self.piece[at:at + n].view(dtype).view(t.shape).copy_(t)

    def put(self, name: str, t: torch.Tensor) -> None:
        base, _, part = name.rpartition(".")
        if part in _PARTS:
            self.packed.setdefault(base, {})[part] = self._stand(t, t.dtype)
        elif part not in ("mul1", "mcg"):
            self.plain[name] = self._stand(t, torch.float32 if stands_wide(name, t.numel(), t.dtype) else t.dtype)

    def get(self, name: str) -> torch.Tensor:
        t = self.plain[name]
        return t if t.dtype == torch.float32 else t.float()

    def widen(self) -> int:
        """The blocks' small tensors into fp32 for good (a round read and widened thirteen of them a block, a launch each); -> bytes more. What only the prompts read stays as it is."""
        more = 0
        for name, t in self.plain.items():
            if t.is_floating_point() and t.element_size() == 2 and name.startswith(("layers.", "mtp.", "norm.")) and name.endswith(_WIDE) and not deepseek_v41_small.stays_half(name, t.dtype):
                self.plain[name], more = t.float(), more + 2 * t.numel()
        return more

    # -- several packed products in one launch (ExLlamaV3's dsv4.py, MIT: ``x_fan``, ``_project_o_grouped``)
    def _bundle(self, names: Tuple[str, ...], rows: int, apart: bool) -> Optional[Dict[str, Any]]:
        """The address tables of ``names`` and the buffers of ``rows`` rows; None = not one kernel's (other bit rates, too many rows, first asked for inside a recording).
        ``apart`` = every product has rows of its own."""
        key = (names, rows)
        if key in self._bundles:
            return self._bundles[key]
        ps = [self.packed[n] for n in names]
        if self.home.type != "cuda" or not 1 <= rows <= max(BUNDLE_ROWS, D.FEW_ROWS[0]) or len({int(p["trellis"].shape[2]) for p in ps}) != 1 or len({int(p["trellis"].shape[0]) for p in ps}) != 1:
            self._bundles[key] = None
            return None
        if torch.cuda.is_current_stream_capturing():
            return None
        k_in, out = int(ps[0]["trellis"].shape[0]) * 16, [int(p["trellis"].shape[1]) * 16 for p in ps]
        shape = (k_in, tuple(out), rows, apart)
        if shape not in self._scratch:                           # one set for every block of the shape: the blocks run one after the other, a result is read before the next one's
            c = torch.empty((len(out), rows, max(out)), dtype=torch.float16, device=self.home)
            self._scratch[shape] = {"c": c, "had": torch.empty((len(out), rows, k_in), dtype=torch.float16, device=self.home),
                                    "c_ptrs": torch.tensor([int(c[i].data_ptr()) for i in range(len(out))], dtype=torch.long, device=self.home),
                                    "n": torch.tensor(out, dtype=torch.int32, device=self.home), "idx": torch.arange(len(out), device=self.home)[None], "out": out, "apart": bool(apart)}
        self._bundles[key] = dict(self._scratch[shape], names=names, K=float(ps[0]["trellis"].shape[2]) / 16.0,
                                  **{w: torch.tensor([int(p[w].data_ptr()) for p in ps], dtype=torch.long, device=self.home) for w in _PARTS})
        return self._bundles[key]

    def _run(self, b: Dict[str, Any], a: torch.Tensor, even: bool) -> None:
        from flliper.srt.expfmt.kernel_impl import exl3_cuda
        from flliper.srt.layers.quantization.exl3 import gemm_force_sms

        T, n0 = int(a.shape[1]), b["out"][0]
        first = b["c"] if even else b["c"][0].flatten()[: T * n0].view(1, T, n0)
        few = self.few.get((int(a.shape[2]), tuple(b["out"]), round(b["K"] * 16), T, b["apart"]), False)          # (they take no list of products, all of them are meant)
        if few and T > deepseek_v41_few_rows.MOST:
            self.launched = self.wide.launch(a if b["apart"] else a[0], [self.packed[n] for n in b["names"]], [c.flatten()[: T * n].view(T, n) for c, n in zip(b["c"], b["out"])], side="shared_experts" in b["names"][0])
            return
        self.launched = exl3_cuda.ext().exl3_mgemm(a, b["trellis"], first, b["suh"], b["had"], b["svh"], None if few else b["idx"], None, b["K"], -1, False, True, -1, -1,
                                                   0 if few else gemm_force_sms(a.device), 1, None if even else b["n"], None if even else b["c_ptrs"])

    def bundled(self, names: Tuple[str, ...], rows: int, apart: bool) -> bool:
        """Are these products of so many rows one launch (:meth:`many`; ``apart``: :meth:`each`)?"""
        b = self._bundle(names, rows, apart) if BUNDLES else None
        return b is not None and (not apart or len(set(b["out"])) == 1)

    def many(self, names: Tuple[str, ...], x: torch.Tensor) -> List[torch.Tensor]:
        """The products of the SAME rows ``x`` [T, k]; the results stand until the next call of these shapes."""
        b = self._bundle(names, int(x.shape[0]), False) if BUNDLES else None
        if b is None:
            return [self.lin(n, x) for n in names]
        self._run(b, x.to(torch.float16).contiguous()[None], len(set(b["out"])) == 1)
        if len(set(b["out"])) == 1:
            return list(b["c"].unbind(0))
        T = int(x.shape[0])
        return [b["c"][i].flatten()[: T * n].view(T, n) for i, n in enumerate(b["out"])]

    def each(self, names: Tuple[str, ...], xs: torch.Tensor) -> List[torch.Tensor]:
        """Product g of the rows ``xs[g]`` ([G, T, k])."""
        b = self._bundle(names, int(xs.shape[1]), True) if BUNDLES else None
        if b is None or len(set(b["out"])) != 1:
            return [self.lin(n, x) for n, x in zip(names, xs)]
        self._run(b, xs.to(torch.float16).contiguous(), True)
        return list(b["c"].unbind(0))

    def lin(self, name: str, x: torch.Tensor) -> torch.Tensor:
        """A prompt's many rows: the weight unpacked into the card's one scratch and multiplied (fp16); a round's few: straight from the packed bits (fp32). Never the kernel's own
        tuner (force 0): it times its shapes at the first call of every row count, 0.1 to 2.5 s a product (layers/quantization/exl3.gemm_force_sms) -- 5 s before the first
        block of every prompt here. (0 only where :attr:`few` says that the kernels for few rows take the call: they come before the tuner.)"""
        from flliper.srt.expfmt.kernel_impl import exl3_cuda
        from flliper.srt.layers.quantization import exl3

        p, a, e = self.packed[name], x.to(torch.float16).contiguous(), exl3_cuda.ext()
        T, k, n = int(a.shape[0]), int(a.shape[1]), int(p["trellis"].shape[1]) * 16
        least = exl3.unpack_min_rows() if T > D.FEW_ROWS[0] else 0                # (never in a recording: the scratch may be another one by the time it is replayed)
        if least and T >= least and callable(getattr(e, "reconstruct_had_slice", None)):
            y = torch.empty((T, n), dtype=torch.float16, device=a.device)
            # as many columns at a time as the scratch has room for (:meth:`scratch`: a block's widest product). The head's matrix, by which a prompt's own log probabilities are made, had it grow by 240 MiB, for good and booked by nobody
            step = min(exl3.UNPACK_SLICE_N, int(exl3._unpack_buffer(a.device, 0).numel()) // k // 128 * 128) or exl3.UNPACK_SLICE_N
            for n0 in range(0, n, step):
                n1 = min(n, n0 + step)
                w = exl3._unpack_buffer(a.device, k * (n1 - n0))[: k * (n1 - n0)].view(k, n1 - n0)
                e.reconstruct_had_slice(w, p["trellis"], p["suh"], p["svh"][n0:], float(p["trellis"].shape[2]) / 16.0, False, True, n0)
                e.hgemm_recon(a, w, y[:, n0:n1])
            return y
        y = torch.empty((T, n), dtype=torch.float32, device=a.device)
        key = (k, (n,), int(p["trellis"].shape[2]), T, False)
        few = self.few.get(key, False)
        if few and T > deepseek_v41_few_rows.MOST:
            self.launched = self.wide.launch(a, [p], [y], side="shared_experts" in name)
        else:
            self.launched = e.exl3_gemm(a, p["trellis"], y, p["suh"], torch.empty_like(a), p["svh"], -1 if few else self.tiles.get(key, -1), False, True, 0 if few else exl3.gemm_force_sms(a.device))
        return y

    def unpacked(self, wide: str, groups: Tuple[str, ...], rows: int) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """``V41Text.unpacked``: the wide weight in the card's one scratch (nobody multiplies through it before the block's last product), the groups' in a place of their own."""
        from flliper.srt.expfmt.kernel_impl import exl3_cuda
        from flliper.srt.layers.quantization import exl3

        e, least = exl3_cuda.ext(), exl3.unpack_min_rows()
        ps = [self.packed[n] for n in groups]
        if self._groups is None or not least or rows < least or not callable(getattr(e, "reconstruct_had_slice", None)) or len({tuple(p["trellis"].shape) for p in ps}) != 1:
            return None

        def open_(p: Dict[str, torch.Tensor], w: torch.Tensor) -> torch.Tensor:
            e.reconstruct_had_slice(w, p["trellis"], p["suh"], p["svh"], float(p["trellis"].shape[2]) / 16.0, False, True, 0)
            return w

        k, n = int(ps[0]["trellis"].shape[0]) * 16, int(ps[0]["trellis"].shape[1]) * 16
        for g, p in enumerate(ps):
            open_(p, self._groups[g * k * n: (g + 1) * k * n].view(k, n))
        q = self.packed[wide]
        kq, nq = int(q["trellis"].shape[0]) * 16, int(q["trellis"].shape[1]) * 16
        return open_(q, exl3._unpack_buffer(self.home, kq * nq)[: kq * nq].view(kq, nq)), self._groups[: len(ps) * k * n].view(len(ps), k, n)

    def product(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """``V41Text.product`` through ExLlamaV3's own launch (exllamav3_ext/hgemm_f16acc.cu, MIT), as :meth:`lin` has it for every other unpacked weight: a GeForce adds up in fp16 twice as fast as in fp32;
        it does so 32 products at a time and adds these sums in fp32. Too few rows, or a card that gains nothing by it: the launch takes cuBLAS itself. No stream waits for anything here."""
        from flliper.srt.expfmt.kernel_impl import exl3_cuda

        fn = getattr(exl3_cuda.ext(), "hgemm_recon" if w.dim() == 2 else "hgemm_batched", None) if fast_products() and x.is_cuda else None
        if not callable(fn) or x.dtype != torch.float16 or w.dtype != torch.float16:
            return x @ w
        y = torch.empty((*x.shape[:-1], int(w.shape[-1])), dtype=torch.float16, device=x.device)
        fn(x.contiguous(), w, y)
        return y

    def scratch(self) -> int:
        """The unpacked weight's place for the widest block product, taken at the start (inside a prompt's memory pool it would hold the pool); -> bytes."""
        from flliper.srt.layers.quantization import exl3

        most = max((int(p["trellis"].shape[0]) * 16 * min(int(p["trellis"].shape[1]) * 16, exl3.UNPACK_SLICE_N) for n, p in self.packed.items() if n.startswith("layers.")), default=0)
        if not most:
            return 0
        g = [p["trellis"] for n, p in self.packed.items() if n.startswith("layers.0.attn.wo_a.slice.")]
        self._groups = torch.empty(sum(int(t.shape[0]) * int(t.shape[1]) * 256 for t in g), dtype=torch.float16, device=self.home)
        return 2 * (int(exl3._unpack_buffer(self.home, most).numel()) + int(self._groups.numel()))

    def check(self) -> None:
        """Every tensor the text model reads is there, by name."""
        c, lack = self.cfg, []
        lin, own = ["head"], ["norm.weight"]
        for l in range(c.layers):
            a, f = f"layers.{l}.attn.", f"layers.{l}.ffn."
            lin += [a + n for n in ("wq_a", "wq_b", "wkv", "wo_b")] + [f"{a}wo_a.slice.{g}" for g in range(c.groups)] + [f"{f}shared_experts.{w}" for w in ("w1", "w2", "w3")]
            own += [a + n for n in ("attn_sink", "q_norm.weight", "kv_norm.weight")] + [f + "gate.weight", f + "gate.bias", f + "gate.bias_vl"] + [f"layers.{l}.{n}_norm.weight" for n in ("attn", "ffn")]
            own += [f"layers.{l}.hc_{s}_{n}" for s in ("attn", "ffn") for n in ("fn", "base", "scale")]
            if l in c.kv_sources:
                own += [a + "compressor.wkv.weight", a + "compressor.norm.weight", a + "indexer.wk.weight", a + "indexer.k_norm.weight"]
                own += [a + "compressor.wgate.weight"] if c.ratios[l] > 1 else []
            if l in c.index_sources:
                lin.append(a + "indexer.wq_b")
                own.append(a + "indexer.weights_proj.weight")
            if l in c.engram_layers:
                own += [f"layers.{l}.engram.{n}" for n in (*(() if l in self.engram else ("wkv.weight",)), "q_weight", "k_weight")]
        lack += [n for n in lin if set(self.packed.get(n, ())) != set(_PARTS)] + [n for n in own if n not in self.plain]
        if self.embed is None:
            lack.append("embed.weight")
        if lack:
            raise ValueError(f"DeepSeek-V4.1 host: {len(lack)} tensor(s) missing, first: {lack[:4]}")
        for n, t in self.plain.items():                       # read in fp32 at every use: the small ones stand so (a cast is a launch a use)
            if stands_wide(n, t.numel(), t.dtype):
                self.plain[n] = t.float()

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in [*self.plain.values(), *self.engram.values(), *(x for p in self.packed.values() for x in p.values())])


class _Body(nn.Module):
    """What the runner and the construction find as ``model.model``."""

    def __init__(self, blocks: nn.ModuleList, views: List[_LayerView]):
        super().__init__()
        self.blocks = blocks
        self.layers, self.start_layer = views, 0
        self.decoder_layers = list(blocks)


class _Head:
    """The logits processor's output head: float32 logits from the packed rows."""

    def __init__(self, trunk: _Trunk, vocab: int, hidden: int):
        self.trunk = trunk
        self.weight = torch.empty((int(vocab), int(hidden)), device="meta", dtype=torch.bfloat16)
        self.quant_method = self

    def apply(self, layer: Any, x: torch.Tensor, bias: Any = None) -> torch.Tensor:
        return self.trunk.lin("head", x)


#: MiB a prompt's copy buffers have taken of torch's page-locked cache at the most (357 503 tokens; 310 to 673 with 200 000 to 270 000)
PROMPT_PINNED_MIB = 1010
#: this process has the model, on a card
_ON_A_CARD = [False]


def prompt_bytes_to_come() -> int:
    """... and may still ask the driver for (``formhp_registered.to_come``)."""
    from flliper.srt.formhp_pin_cache import held_bytes

    return max(0, (PROMPT_PINNED_MIB << 20) - max(0, held_bytes())) if _ON_A_CARD[0] else 0


class Behind:
    """How fast the first tokens of an answer come behind a long prompt: a prompt that makes experts move and does not have them all back shows here, not in the time to its first token."""

    #: tokens a prompt has at the least; those that are counted
    LONG, FIRST = 16384, 200

    def __init__(self, prompt: int, all_cards: bool, now: Callable[[], float] = time.perf_counter):
        self.prompt, self.all_cards, self.now, self.tokens, self.rounds, self.t0 = int(prompt), bool(all_cards), now, 0, 0, now()

    def goes_on(self, stood: int, parts: int = 1) -> Optional["Behind"]:
        """A round is over, ``stood`` of its tokens stand. -> None = that was the last one that counts (or others have joined: no number for one answer comes of that)."""
        self.tokens, self.rounds = self.tokens + stood, self.rounds + 1
        if parts > 1:
            return None
        if self.tokens < self.FIRST:
            return self
        took = max(1e-9, self.now() - self.t0)
        logger.info("DS41 behind a prompt of %d tokens that was read %s: the first %d tokens in %.2f s, %.1f a second, in %d rounds", self.prompt, "by all cards as a pipeline" if self.all_cards else "another way", self.tokens, took,
                    self.tokens / took, self.rounds)
        return None


class DeepseekV41ForCausalLM(nn.Module):
    #: deepseek_v41_direction: the directions of a projection are being made on this server (None: it serves)
    _bench: Any = None
    #: where the embedding is a file (deepseek_v41_embed): a round's rows of it, and the one the drafter behind the round starts from. None = the recordings read the table in RAM
    embeds: Optional[Gate] = None
    draft_embeds: Optional[Gate] = None
    #: where a round's words are laid that come behind its launch (deepseek_v41_words.Words); None = they stand on the card in front of it
    late_words: Any = None
    #: FORMHP-PD (deepseek_v41_pd): the long middle of a prompt in wide pieces on this card alone; None = more than one request at a time, or no host
    middle: Optional[Middle] = None
    PROJECTION_TAP = "sublayer_output_v1"                    # FORMHP-PROJECTION: V41Text.projected applies it, to the attention's updates (site "mixer")

    def projection_weights(self) -> Tuple[Dict[Tuple[int, str], Dict[str, Tuple[int, Any]]], int, int, torch.device, torch.dtype]:
        """What writes a block's updates: (block, "mixer") -> {"wo_b": (columns, the packed weight's own product)}, (block, "ffn") -> {"shared_w2": ..} (the routed experts lie on every card and in RAM: not
        asked), on the card that computes them; then hidden size, blocks, device, dtype."""
        t, one = self.trunk, lambda n: (int(t.packed[n]["trellis"].shape[0]) * 16, lambda x: t.lin(n, x))
        blocks = range(self.cfg.layers if self.host else 0)
        return ({**{(l, "mixer"): {"wo_b": one(f"layers.{l}.attn.wo_b")} for l in blocks},
                 **{(l, "ffn"): {"shared_w2": one(n)} if n in t.packed else {} for l in blocks for n in (f"layers.{l}.ffn.shared_experts.w2",)}},
                self.cfg.hidden, self.cfg.layers, self.home, torch.float32)

    def __init__(self, config: Any, quant_config: Any = None, prefix: str = ""):
        super().__init__()
        from flliper.srt.formhp_construct import role_of_current_process
        from flliper.srt.formhp_worker_forward import formhp_active
        from flliper.srt.layers.logits_processor import LogitsProcessor

        if not formhp_active():
            raise RuntimeError("DeepseekV41ForCausalLM is served under Form B only (--formhp: the experts stand on every card and in host RAM)")
        home = torch.empty(0).device
        if home.type != "cuda":
            raise RuntimeError(f"DeepseekV41ForCausalLM needs a CUDA device, got {home}")
        self.home = torch.device("cuda", torch.cuda.current_device() if home.index is None else home.index)
        self.config, self.formb_role = config, role_of_current_process()
        self.host = self.formb_role == "host"
        if not self.host:                                        # (FORMHP-PD: long prompts go in wide pieces, for which the partner cards compute what they hold)
            from flliper.srt import formhp_pd_here

            formhp_pd_here.wanted(self.home)
        self.model_dir = self._model_dir(config)
        self.cfg = D.V41Config.from_dir(self.model_dir)
        self.tiers = nn.ModuleList(self._tiers(self.cfg))
        views = [_LayerView(t) for t in self.tiers]
        self.model = _Body(nn.ModuleList(_Block(l) for l in range(self.cfg.layers)), views)
        self.layers, self.start_layer, self.decoder_layers = views, 0, self.model.decoder_layers
        self.trunk = _Trunk(self.cfg, self.home) if self.host else None
        if self.host:
            deepseek_v41_prompt_attn.prepare(self.home)         # (its library is built beside the weights' loading, if this version of it was not yet)
            deepseek_v41_index.prepare(self.home)               # (and the kernel of a prompt's picks)
        self.lm_head = _Head(self.trunk, self.cfg.vocab, self.cfg.hidden) if self.host else None
        #: the drafter's routed experts: an arena block a stage on the card, an expert's row written once its nine tensors are there
        self._draft_raw: Dict[Tuple[int, int], Dict[Tuple[str, str], torch.Tensor]] = {}
        self._draft_blocks: Dict[int, Any] = {}
        self._draft_left = 0
        self.drafter: Any = None
        #: the round under way: (position of its known token, its tokens, how many of them stand)
        self._round: Optional[List[Any]] = None
        self.keeper = None
        self.logits_processor = LogitsProcessor(config)
        self.text: Optional[D.V41Text] = None
        self._states: Dict[int, D.V41State] = {}
        from flliper.srt.models.deepseek_v41_direction import bench

        self._bench = bench(self)
        self.fixed: Optional[Fixed] = None
        self._rung = 0
        logger.info("DS41 Form B: role %s on %s, %d blocks, experts a block %d..%d", self.formb_role, self.home, len(self.tiers),
                    min(int(t.num_local_experts) for t in self.tiers), max(int(t.num_local_experts) for t in self.tiers))

    @staticmethod
    def _model_dir(config: Any) -> str:
        for p in (getattr(config, "_name_or_path", None), getattr(config, "name_or_path", None)):
            if p and os.path.isfile(os.path.join(str(p), "config.json")):
                return str(p)
        from flliper.srt.runtime_context import get_server_args

        return str(get_server_args().model_path)

    def _tiers(self, c: D.V41Config) -> List[nn.Module]:
        from flliper.srt import formhp_lend_vmm as _flv
        from flliper.srt import formhp_va_head as _fva
        from flliper.srt.formhp_construct import local_expert_count, tier_module_scope
        from flliper.srt.layers.moe.fused_moe_triton.layer import FusedMoE
        from flliper.srt.layers.quantization.exl3 import Exl3Config

        if self._gguf_experts():
            from flliper.srt.layers.quantization.gguf_rows import GgufRowsConfig

            q = GgufRowsConfig()
        else:
            q = Exl3Config(codebook="mul1", model_dir=self.model_dir)
        name = "model.layers.{}.mlp.experts".format
        #: per block (the plan's rows, the host's rows behind them: addresses without pages, backed while no prompt needs the room -- formhp_lend_rows)
        rows = {l: (int(local_expert_count(c.experts, layer_id=l)), int(_fva.rows_for(l, q, prefix=name(l))) if self.host else 0) for l in range(c.layers)}
        views = self._lend_views(c, rows)
        out = []
        for l, (n, h) in rows.items():
            h = h if views is not None else 0
            with torch.device(self.home), tier_module_scope(), _fva.scope(h), _flv.views_scope(None if views is None else views.get(l)):
                out.append(FusedMoE(num_experts=n + h, hidden_size=c.hidden, intermediate_size=c.inter, layer_id=l, top_k=c.top_k, params_dtype=torch.bfloat16,
                                    reduce_results=False, quant_config=q, prefix=name(l), activation="silu", inplace=False))
        return out

    def _lend_views(self, c: D.V41Config, rows: Dict[int, Tuple[int, int]]) -> Optional[Dict[int, Dict[str, torch.Tensor]]]:
        """The host's expert fields of every block on one reservation a field (as ``mistral_large_5._formhp_lend_vmm_views``); None = no rows to lend."""
        from flliper.srt import formhp_expert_format as _ef
        from flliper.srt import formhp_lend_vmm as _flv

        if not any(h > 0 for _n, h in rows.values()) or _flv.backend() != "vmm":
            return None
        if _ef.current().name == "gguf":
            from flliper.srt.expfmt.formats.gguf import arena_rows

            specs = {l: arena_rows(l, c.hidden, c.inter) for l in rows}                  # (every layer has the types, and so the size, the checkpoint gave it)
        else:
            from flliper.srt.expfmt.formats.exl3 import layer_bits
            from flliper.srt.expfmt.kernel_impl.exl3_arena import field_shapes

            bits = {tuple(layer_bits(l)) for l in rows}
            if len(bits) != 1:
                return None
            specs = {f: (tuple(s), d) for f, (s, d) in field_shapes(c.hidden, c.inter, *next(iter(bits))).items()}
        return _flv.alloc_host_fields(self.home, sorted(rows), {l: n for l, (n, _h) in rows.items()}, {l: h for l, (_n, h) in rows.items()}, specs)

    # -- loading
    @staticmethod
    def _gguf_experts() -> bool:
        """The routed experts come out of a GGUF set beside the checkpoint (``gguf_layout.experts_source``); the drafter's stay the checkpoint's own."""
        from flliper.srt.expfmt import entry

        return entry.current().name == "gguf"

    def _fill_from_gguf(self) -> int:
        """This rank's experts out of the GGUF set into their slots; -> how many. (Those of a V100 are read by its own library.)"""
        import time

        from flliper.srt.expfmt.loaders.gguf import open_checkpoint
        from flliper.srt.formhp_construct import expert_slot_for_load
        from flliper.srt.layers.quantization.gguf_rows import fill

        t0, slots = time.perf_counter(), {l: [(e, expert_slot_for_load(l, e)) for e in range(self.cfg.experts)] for l in range(len(self.tiers))}
        n, size = fill(open_checkpoint(self.model_dir), ((l, t, [(e, int(s)) for e, s in slots[l] if s is not None]) for l, t in enumerate(self.tiers)))
        s = time.perf_counter() - t0
        logger.info("DS41 Form B %s: %d routed experts out of the GGUF set, %.2f GiB in %.1f s (%.2f GiB/s)", self.formb_role, n, size / 2**30, s, size / 2**30 / max(s, 1e-9))
        return n

    def _compare_experts(self, tokens: Sequence[int]) -> None:
        """Which launches a round's experts on this card take, by the clock and with the experts that lie here (gguf_wide.settle)."""
        from flliper.srt.expfmt.kernel_impl import gguf_wide
        from flliper.srt.expfmt.kernel_impl.gguf_arena import activation_limit
        from flliper.srt.formhp_construct import expert_slot_for_load

        fields = []
        for l, t in enumerate(self.tiers):
            held = [int(s) for s in (expert_slot_for_load(l, e) for e in range(self.cfg.experts)) if s is not None]
            if held and getattr(t, "w13_qweight", None) is not None:
                fields.append((t.w13_qweight.data, t.w2_qweight.data, int(t.w13_qweight_type.weight_type), int(t.w2_qweight_type.weight_type), held))
        gguf_wide.settle(fields, sorted({*tokens, gguf_wide.gr.ROWS}), self.cfg.top_k, activation_limit())          # (.. and a short piece of a prompt)

    def weight_name_needed(self, name: str) -> bool:
        if name.startswith(_SKIP) or name.endswith(_UNREAD):
            return False
        if name.startswith("mtp."):
            return self.host and drafts() > 0 and draft_experts.stays(name, self._draft_kept())
        hit = match_expert(name, {})
        if hit is None:
            return self.host and not (name.endswith(".engram.wkv.weight") and deepseek_v41_engram_pack.replaces(self.model_dir, name))
        if self._gguf_experts():
            return False
        from flliper.srt.formhp_construct import expert_slot_for_load

        return self._via_loader() and expert_slot_for_load(hit[1], hit[2]) is not None

    @staticmethod
    def _via_loader() -> bool:
        """False on a card whose own library reads this tier's experts after the load (the V100: ``formhp_construct.finish_tier_modules``)."""
        from flliper.srt.models.mistral_large_5 import _tier_experts_via_loader

        return bool(_tier_experts_via_loader())

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> None:
        from flliper.srt.formhp_construct import expert_places_for_load, expert_slot_for_load
        from flliper.srt.layers.quantization.exl3 import load_expert_tensor
        from flliper.srt.models.mistral_large_5 import HostTable

        placed, via = 0, self._via_loader()
        if self.host:
            self.trunk.room(self.model_dir)
        for name, t in weights:
            if not self.weight_name_needed(name):
                continue
            if name.startswith("mtp.") and ".ffn.experts." in name:
                _, stage, _, _, e, w, part = name.split(".")
                self._place_draft(int(stage), int(e), w, part, t)
                continue
            hit = None if name.startswith("mtp.") else match_expert(name, {})
            if hit is not None:
                field, shard = _SHARD[hit[3]]
                load_expert_tensor(getattr(self.tiers[hit[1]], field + hit[4]), t, name, shard, int(expert_slot_for_load(hit[1], hit[2])))
                placed += 1
            elif is_routed_expert(name):
                raise ValueError(f"{name}: a routed expert's tensor this model does not place")
            elif name == "embed.weight":
                from flliper.srt.runtime_context import get_server_args

                self.trunk.embed = open_table(t, str(getattr(get_server_args(), "model_path", "")))
                if self.trunk.embed is None:
                    self.trunk.embed = HostTable(int(t.shape[0]), int(t.shape[1]), torch.bfloat16)
                    self.trunk.embed.fill(t)
            else:
                self.trunk.put(name, deepseek_v41_router.exact(name, t))
        each = 9                                                 # (tensors an expert: trellis, suh and svh of three matrices)
        if via and self._gguf_experts():
            placed, each = self._fill_from_gguf(), 1
        want = each * sum(int(expert_places_for_load(l, int(t.num_local_experts))) for l, t in enumerate(self.tiers)) if via else 0
        if placed != want:
            raise ValueError(f"DS41 Form B {self.formb_role}: {placed} {'experts' if each == 1 else 'expert tensors'} placed, the plan gave this rank {want}")
        if self.host:
            logger.info("%s", deepseek_v41_router.line())
            self.trunk.engram = deepseek_v41_engram_pack.load(self.model_dir, self.home)
            self.trunk.check()
            if (p := self.trunk.piece) is not None:
                logger.info("DS41 text model: its weights stand in one piece of %.0f MiB, %.1f of them empty, %d beside it (%s=0: each in a block of its own)", p.numel() / 2**20,
                            (p.numel() - self.trunk._taken) / 2**20, self.trunk.beside, ENV_PIECE)
            self._open()
        from flliper.srt.utils.common import trim_heap

        trim_heap()
        logger.info("DS41 Form B %s: %d %s placed%s", self.formb_role, placed, "experts" if each == 1 else "expert tensors", f", text model {self.trunk.nbytes() / 2**30:.2f} GiB" if self.host else "")

    def _place_draft(self, stage: int, e: int, w: str, part: str, t: torch.Tensor) -> None:
        """One tensor of the drafter's experts. Straight to the card: kept on the host until they are stacked, the 4.8 GiB stayed in the process's heap for good."""
        from flliper.srt.expfmt.kernel_impl import exl3_arena as xa

        got = self._draft_raw.setdefault((stage, e), {})
        got[(w, part)] = t.clone()
        if len(got) < 9:
            return
        one = xa.block_from_projections([tuple(xa.projection(*(got[(m, p)] for p in _PARTS), "mul1") for m in ("w1", "w3", "w2"))])
        del self._draft_raw[(stage, e)]
        block, keep = self._draft_blocks.get(stage), self._draft_kept()[stage]
        if block is None:
            n = len(keep)
            block = self._draft_blocks[stage] = xa.Exl3ArenaBlock(**{f: torch.empty((n,) + tuple(getattr(one, f).shape[1:]), dtype=getattr(one, f).dtype, device=self.home)
                                                                     for f in xa.FIELDS}, codebook="mul1")
            self._draft_left += n
        for f in xa.FIELDS:
            getattr(block, f)[keep.index(e)].copy_(getattr(one, f)[0])
        self._draft_left -= 1

    def _draft_kept(self, why: bool = False) -> Any:
        """The experts of the drafter that stand on the card, block by block (deepseek_v41_draft_experts)."""
        got = self.__dict__.get("_draft_keep")
        if got is None:
            import json

            with open(os.path.join(self.model_dir, "config.json")) as f:
                got = self.__dict__["_draft_keep"] = draft_experts.chosen(json.load(f)["text_config"], self.model_dir)
        return got[1 if why else 0]

    def _say_prompt_end(self, last: int) -> None:
        """The blocks from ``last`` on compute a prompt's last tokens alone: a prompt is cut so that its last piece holds them all, the pieces before it then skip these blocks (``formhp_chunk_fit.set_prompt_end``)."""
        from flliper.srt import formhp_chunk_fit

        n = self.text.owed(last) if PROMPT_TAIL and D.SKIP else 0
        formhp_chunk_fit.set_prompt_end(n)
        logger.info("DS41 prompt end: %d tokens (the blocks from %d on compute no others; 0 = every token: switched off), the last piece of a prompt holds them (FORMHP-CHUNK-EVEN rule=ahead)", n, last)

    def _embedded(self, ids: torch.Tensor) -> torch.Tensor:
        """The rows of the tokens ``ids`` (on the host) on the card, out of the embedding in RAM or in its file."""
        table = self.trunk.embed
        return table.on(ids, self.home) if callable(getattr(table, "on", None)) else table[ids.to(self.home)]

    def _open(self) -> None:
        folder = str(os.environ.get(ENV_ENGRAM, "") or "").strip()
        if not folder:
            raise ValueError(f"DeepSeek-V4.1 needs its Engram tables: {ENV_ENGRAM}=<folder with shards 47 / 48 and model.safetensors.index.json>")
        e = self.cfg.engram
        table = D.Engram(self.cfg, D.compressed_token_map(os.path.join(self.model_dir, "tokenizer.json"), self.cfg.vocab, e["engram_compressed_vocab_size"]), folder, self.home)
        table.rounds = deepseek_v41_engram_rows.of(table)
        over = deepseek_v41_over.of(self.home) if self.home.type == "cuda" else None
        for t in (*table.table.values(), *([self.trunk.embed] if isinstance(self.trunk.embed, EmbedFile) else [])):
            t.over = over
        self.text = D.V41Text(self.cfg, self.trunk.lin, self.trunk.get, self._experts, self.home, table)
        self.text.wave = self._wave
        from flliper.srt import formhp_pf_overlap as _pfo

        _pfo.note_own_attention()          # (FORMHP-PIECE: the first long prompt of a start may be read in wide pieces, too)
        self.text.mixture, self.text.begin = self._mixture, self._begin
        self.text.idle = self._idle
        self.text.many, self.text.each = self.trunk.many, self.trunk.each
        self.text.raw = self.trunk.plain.__getitem__
        self.text.unpacked, self.text.product = self.trunk.unpacked, self.trunk.product
        deepseek_v41_prompt_attn.warm(self.home), deepseek_v41_index.warm(self.home)
        from flliper.srt import formhp_pf_line

        from flliper.srt.runtime_context import get_server_args

        args = get_server_args()
        places = int(getattr(args, "max_running_requests", 0) or 0)
        placed = 1 <= places <= deepseek_v41_tables.PLACES       # every conversation there may be has a place on the card; more of them are decoded token by token out of lists of their own
        keep = placed and deepseek_v41_keep.on() and not args.disable_radix_cache
        self.text.back = deepseek_v41_keep.BACK if keep else 0
        last = max(self.cfg.kv_sources)                          # (up to there a prompt's blocks compute every token, behind it the last ones only)
        formhp_pf_line.kinds(["all_rows"] * last + ["tail_rows"] * (self.cfg.layers - last))
        self._say_prompt_end(last)
        logger.info("DS41 blocks: %.0f MiB more for the small tensors in fp32, %.0f MiB for an unpacked weight", self.trunk.widen() / 2**20, self.trunk.scratch() / 2**20)
        table.pack = deepseek_v41_engram_pack.of(self.trunk.engram, self.text)
        if table.pack is not None:
            table.pack.stands()
        self._router_bias = deepseek_v41_router.Turned(self.trunk.plain)
        if placed:
            ctx, wide, spare = min(int(args.context_length or self.cfg.max_positions), self.cfg.max_positions), widest(), deepseek_v41_keep.SPARE if keep else 0
            reads = max((n for n in read_widths() if n <= formhp_rows.decode_rows(args)), default=0)
            if places == 1:
                self.fixed = Fixed(self.text, ctx, wide=wide, spare=spare, tables=deepseek_v41_tables.build, reads=reads)
            else:
                rings = deepseek_v41_tables.rings(self.text, wide, spare, self._draft_stages() if wide > 1 else 0, reads)
                self.fixed = Fixed(self.text, ctx, wide=wide, spare=spare, reads=reads, tables=functools.partial(deepseek_v41_tables.build, talks=places, also=rings), most=min(places * wide, formhp_rows.decode_rows(args), round_rows()))
                self._place = deepseek_v41_tables.buffers(self.fixed, places, rings)
                self.fixed.share(places, self._place)
            self.fixed.beside = deepseek_v41_beside.of(self.text, "layers.0.hc_attn")
            self.fixed.joined, self.fixed.ring_row, self.fixed.turn = (m.of(self.text) for m in (deepseek_v41_round_attn, deepseek_v41_round_row, deepseek_v41_round_turn))
            deepseek_v41_few_rows.settle(self.trunk, shared=self._gguf_experts())
            deepseek_v41_tiles.settle(self.trunk, [n for n in ROUND_TOKENS if n <= self.fixed.most], shared=self._gguf_experts())
            if self.host and self._gguf_experts():
                self._compare_experts([n for n in ROUND_TOKENS if n <= self.fixed.most])
            self.fixed.small = deepseek_v41_small.of(self.text)
            self.fixed.choice = deepseek_v41_choice.settle(self.text, self.fixed.small, [n for n in ROUND_TOKENS if n <= self.fixed.most], self.model_dir, self._embedded)
            deepseek_v41_short.settle(self.text)                       # (behind it: the norm and the router's choice go through its library where that is in use)
            deepseek_v41_index.settle(self.cfg, self.home, [n for n in ROUND_TOKENS if n <= self.fixed.most], sorted({r // RUNG for r in self.decode_graph_rungs()}))
            if two_sets():
                self._compare_rounds()
            self._open_rounds()
            if keep:
                self.keeper = k = deepseek_v41_keep.Keeper(self)
                logger.info("DS41 prefix: a conversation is taken up where it is known (%s=0 = every prompt from its first token on): %d bytes a token of rows in host RAM, as many as the tree has tokens%s, "
                            "%d anchors (%s)", deepseek_v41_keep.ENV, k.width // k.page, "" if k.places >= deepseek_v41_keep.TALKS * (self.fixed.ctx // k.page) else f", {k.places * k.page} at the most ({deepseek_v41_keep.ENV_ROWS})",
                            k.most, deepseek_v41_keep.ENV_ANCHORS)
                if self.fixed.tables is not None:
                    formhp_kv_index_vmm.install(self.fixed.tables, k)          # (a turn of the scheduler is the keeper's first: it knows when a place is free)
            _ON_A_CARD[0] = self.home.type == "cuda"
            self.middle = Middle(self.text, self._middle_store, self._middle_kernel, self.home, self._middle_help, self._middle_line)
            self._rung = self.fixed.ctx * RUNG + self.fixed.wide
            t = self.fixed.tables
            logger.info("DS41 decode state: fixed buffers for %d tokens, %.2f GiB%s, graphs at %s tokens", self.fixed.ctx, self.fixed.nbytes() / 2**30,
                        "" if t is None else f", {t.idle_bytes() / 2**30:.2f} of them room for experts until a conversation needs them ({deepseek_v41_tables.ENV}=0 = all from the start on)", self.decode_graph_rungs())
            if places > 1:
                logger.info("DS41 places: %d conversations at once, each up to %d tokens; a place has memory while its conversation is answered, and %d MiB of it whatever its length", places, self.fixed.ctx,
                            round(sum(p.rows * p.width for p in rings) / 2**20))

    def _wave(self, T: int) -> Any:
        """How a prompt piece runs as a wavefront over the blocks (``formhp_pf_overlap``, as ``mistral_large_5._formb_wavefront``); None = as one."""
        from flliper.srt import formhp_layerpf as _lpf
        from flliper.srt import formhp_pf_overlap as _pfo
        from flliper.srt.formhp_worker_forward import get_formhp_host_runtime

        if T < 2 or not _pfo.enabled():
            return None
        rt = get_formhp_host_runtime()
        why = rt.split_refusal(T)
        cuts = [c for c in rt.range_cuts(T) if 0 < c < T] if why is None else []
        why = why or (None if cuts else "split_rows") or _pfo.prepare_children(len(cuts) + 1)
        if why is not None:
            if T >= _pfo.NAME_MIN_ROWS:
                _pfo.fallback(why)
            return None
        wf = _pfo.Wavefront(T, cuts if len(cuts) > 1 else cuts[0])
        _lpf.note_pass(T, wf.K, max(b - a for a, b in zip(wf.bounds, wf.bounds[1:])))
        _pfo.note_wave_ok(own=True)
        return wf

    def _first_price(self) -> Any:
        """What rounds are held to take before there were any (:class:`Pace`): by the last start with these very experts, else by the list for their format. (``ds41-rounds.json`` beside the other learned files, by the
        checkpoint's fingerprint, the routed experts' files in it: formhp_stream_learn.Shelf.)"""
        self.round_shelf, kept = None, None
        try:
            from flliper.srt import formhp_tier_cost as tc
            from flliper.srt.layers.moe.formhp_stream_learn import Shelf

            folder = str(getattr(self, "model_dir", "") or "")
            key = tc.model_fingerprint(folder) if folder else ""
            if key:
                self.round_shelf = Shelf(key, path=tc.store_path_info(name="ds41-rounds.json", file_env="")[0])
                kept = (self.round_shelf.read() or {}).get(KEPT)
        except Exception as exc:  # noqa: BLE001 -- the list serves
            logger.warning("DS41 rounds: what earlier starts took is not read: %s: %s", type(exc).__name__, str(exc)[:200])
        self.round_list = Pace.GGUF if self._gguf_experts() else Pace.START
        start, own = Pace.by(kept, self.round_list)
        logger.info("DS41 rounds: before the first one its price is that of %s", "the list for " + ("GGUF" if self._gguf_experts() else "EXL3") + " experts" if start is None else
                    f"the last start with these experts, ms by its tokens {kept}" + ("" if own else ", with the slope of the list"))
        return start or self.round_list

    def _round_buffers(self) -> None:
        """The static buffers of a round: its tokens, their positions, their logits."""
        W, P, dev = self.fixed.most, self.fixed.talks, self.home
        self._ahead = torch.arange(W, dtype=torch.int64, device=dev)
        #: ... of one conversation: as :meth:`words_of` lays them, no row further behind its first token than its rings have room for
        self._along = self._ahead.clamp_max(self.fixed.wide)
        #: a round's words in one piece, one copy writes them all: its tokens, their positions; how many each of its parts has (a part = the tokens of one conversation, neighbours); the conversation each token is
        #: of; where a part begins; which draft lies behind each token, if it was drawn (its number among the conversations': deepseek_v41_markov.Draws), -1 = none; the round's number for the gates. (:func:`words_of` lays
        #: them; what no token needs names places nobody looks at)
        self._round_words = deepseek_v41_words.room(torch.cat([torch.zeros_like(self._ahead), self._ahead, torch.ones_like(self._ahead[:P]), torch.zeros_like(self._ahead), torch.zeros_like(self._ahead[:P]), torch.full_like(self._ahead, -1),
                                                                torch.zeros_like(self._ahead[:1])]))
        self.round_words = self._round_words[:-1]
        self.round_ids, self.round_pos, self.round_n, self.round_talk, self.round_at, self.round_draft = self.round_words[:-1].split((W, W, P, W, P, W))
        expect = self.round_words[-1:]
        if self.fixed.engram is not None and ENGRAM_GATE:
            try:
                self.fixed.gate = Gate(self.fixed.engram, expect)
            except Exception as exc:  # noqa: BLE001 -- named; the rows then stand on the card before a round is launched
                logger.warning("DS41 rounds: no gate for the Engram rows (%s: %s), a round is launched behind them", type(exc).__name__, str(exc)[:200])
        self.embeds = self.draft_embeds = None
        if isinstance(self.trunk.embed, EmbedFile):
            try:
                self.embeds, self.draft_embeds = (Gate(torch.zeros((k, int(self.trunk.embed.shape[1])), dtype=self.trunk.embed.dtype, device=dev), expect, looks) for k, looks in ((max(W, self.fixed.reads), None), (P, DRAFT_LOOKS)))
            except Exception as exc:  # noqa: BLE001 -- named; the table in RAM is the way it has always been
                logger.warning("DS41 embedding: no gate for a round's rows (%s: %s), the table goes into RAM after all", type(exc).__name__, str(exc)[:200])
                self.trunk.embed = self.trunk.embed.in_ram()
        #: a round's words where they come behind its launch; None = they always stand on the card in front of it
        self.late_words = deepseek_v41_words.open_(self._round_words)
        self.round_logits = torch.zeros((W, self.cfg.vocab), dtype=torch.float32, device=dev)
        #: the words of a round that reads a prompt: its rows' tokens, their positions, the conversation they are of (as often as there are rows); which of them is the prompt's last. The round's number stands with the others'
        R = self.fixed.reads
        self.read_words = torch.zeros(3 * R + 1, dtype=torch.int64, device=dev) if R else None
        #: ... and the logits of that row; what the first rows leave the blocks with, for the head of the answers that ride along (:meth:`read_answers`)
        self.read_logits, self.read_x = (torch.zeros(s, dtype=torch.float32, device=dev) if R else None for s in ((1, self.cfg.vocab), (W, self.cfg.hidden)))
        self.read_tapped = None
        self._draft_graph = self._name_graph = self._ahead_job = self._beside = self.rounds_ahead = None
        self.stats = {"rounds": 0, "tokens": 0, "rows": 0, "hoped": 0.0, "again": 0}
        start = self._first_price()
        self.pace = Pace([n for n in ROUND_TOKENS if n <= self.fixed.wide], start=start)
        #: rounds of several conversations have a price of their own: as many tokens of different texts want other experts, and every conversation is searched and drafted for by itself
        self.paces = [self.pace] + [Pace([n for n in ROUND_TOKENS if p <= n <= W], more=p - 1, start=start) for p in range(2, P + 1)]
        self._began = None
        self.clock: Dict[str, float] = {}

    def _take_drafter(self, drafter: Any, picks: Any = None) -> None:
        """What the drafter reads of a round, what it says, and what the host is told of both. ``picks`` = the count of its routers' picks (deepseek_v41_draft_experts.Picks)."""
        W, P, dev = self.fixed.most, self.fixed.talks, self.home
        self.draft_picks = picks
        self.drafter = drafter
        if P > 1 and self._place is not None:
            drafter.share(P, self._place("drafts"))
        self.text.taps = self.fixed.taps = drafter.targets
        self.draft_meter = deepseek_v41_meter.open_(P, drafter.block, self.cfg.vocab, dev, W)
        if self.draft_meter is not None:
            drafter.keep = self.draft_meter.keep
        self.round_tapped = torch.zeros((W, len(drafter.targets) * self.cfg.hidden), dtype=torch.float32, device=dev)
        if self.fixed.reads:
            self.read_tapped = torch.zeros((self.fixed.reads, len(drafter.targets) * self.cfg.hidden), dtype=torch.float32, device=dev)
        self.draft_ids = torch.zeros(P * drafter.block, dtype=torch.int64, device=dev)
        self.draft_sure = torch.zeros(P * drafter.block, dtype=torch.float32, device=dev)
        self.next_token, self.next_pos = (torch.zeros(P, dtype=torch.int64, device=dev) for _ in range(2))
        #: the token every row of the round names; what the host is told of a round: these, the next known token and its place, how many rounds have given up waiting for their rows (:meth:`_name`),
        #: then the proposals, and how often the drafter has given up waiting for its own (:meth:`_draft`; ``draft_lost`` = as far as the host has heard)
        self.draft_lost = 0
        self.noise_row = None if self.draft_embeds is None else self.trunk.embed[drafter.noise[:1]]
        self.round_best = torch.zeros(W, dtype=torch.int64, device=dev)
        self._named = torch.zeros(W + 2 * P + 1, dtype=torch.int64, device=dev)
        self._told = torch.zeros(2 * P * drafter.block + 1 + (0 if picks is None else int(picks.count.numel())), dtype=torch.float64, device=dev)      # (behind them the count of the routers' picks)
        self._named_host, self._told_host = (torch.zeros_like(t, device="cpu").pin_memory() if dev.type == "cuda" else torch.zeros_like(t) for t in (self._named, self._told))

    #: the answer that has begun behind a long prompt (:class:`Behind`), until its first tokens are counted
    _behind: Any = None
    #: name -> the buffer of every conversation there may be, [places, rows, values a row]; None = one place only
    _place: Optional[Callable[[Any], torch.Tensor]] = None

    def _draft_stages(self) -> int:
        """Blocks of the drafter."""
        import json

        with open(os.path.join(self.model_dir, "config.json")) as f:
            return int(json.load(f)["text_config"]["num_nextn_predict_layers"])

    def _open_rounds(self) -> None:
        """The buffers of a round, and the drafter."""
        import json

        self._round_buffers()
        if self.fixed.wide == 1:
            return
        from flliper.srt.expfmt.kernel_impl import exl3_arena as xa
        from flliper.srt.expfmt.kernel_impl import exl3_cuda
        from flliper.srt.models.deepseek_v41_dspark import Drafter

        with open(os.path.join(self.model_dir, "config.json")) as f:
            t = json.load(f)["text_config"]
        blocks = [self._draft_blocks.get(i) for i in range(int(t["num_nextn_predict_layers"]))]
        if self._draft_raw or self._draft_left or any(b is None for b in blocks):
            raise ValueError(f"DeepSeek-V4.1 drafter: {self._draft_left} experts missing, {len(self._draft_raw)} incomplete")
        keep, n = self._draft_kept(), int(t["dspark_n_routed_experts"])
        picks = draft_experts.Picks(keep, n, int(t["dspark_num_experts_per_tok"]), draft_experts.cut_routers(self.trunk.plain, keep), self.home, draft_experts.shelf(self.model_dir))

        def experts(i: int, x: torch.Tensor, ids: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            picks.hear(i, x, ids)
            return exl3_cuda.masked_moe(x.to(torch.float16).contiguous(), blocks[i], ids, w, out_fp32=True)

        self._take_drafter(Drafter(self.text, t, experts, self._draft_rows, self.fixed.wide, raw=self.trunk.plain.__getitem__), picks)
        self.taker = deepseek_v41_take.of(self.home, self.cfg.vocab)
        if self.taker is not None:                                # (nobody can take a drawn draft without it)
            self.drafter.draw(self.fixed.talks)
        deepseek_v41_tiles.settle_drafter(self.trunk, self.drafter.block, range(1, min(self.fixed.talks, deepseek_v41_dspark.LAUNCH) + 1), sorted({self.fixed.wide, self.fixed.most}))
        logger.info("DS41 drafter: %d blocks with %s of %d experts (%s), %d proposals a round, %.2f GiB", len(blocks), "/".join(str(len(k)) for k in keep), n, self._draft_kept(why=True), min(drafts(), self.fixed.wide - 1),
                    sum(getattr(b, f).numel() * getattr(b, f).element_size() for b in blocks for f in xa.FIELDS) / 2**30)

    def _experts(self, l: int, x: torch.Tensor, ids: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        from flliper.srt.formhp_worker_forward import formhp_host_routed

        return formhp_host_routed(l, x.to(torch.bfloat16).contiguous(), ids, w.to(torch.float32)).float()

    def _idle(self, l: int, rows: int = 0) -> None:
        """A window nobody reads. ``rows``: as wide as that at the least (a prompt's last 2549 rows went through the upper blocks behind windows of 16, and the 3080s refused them -- "layer 20
        window has 2549 rows, the pass started with 16")."""
        from flliper.srt import formhp_worker_forward as wf

        if not rows:
            wf.formhp_host_idle(l, self.cfg.hidden, self.cfg.top_k, self.home, torch.bfloat16)
            return
        rt = wf.get_formhp_host_runtime()                        # (as ``formhp_host_idle``: zeros whose routes name an expert of this card with weight 0)
        own = (rt.tier_map.host_tables()[0][int(l)] == 0).nonzero()[:, 0][: self.cfg.top_k]
        row = own.to(torch.int64) if len(own) == self.cfg.top_k else torch.arange(self.cfg.top_k)
        rt.idle_window = True
        try:
            wf.formhp_host_routed(l, torch.zeros((rows, self.cfg.hidden), dtype=torch.bfloat16, device=self.home), row.to(self.home).expand(rows, -1).contiguous(),
                                  torch.zeros((rows, self.cfg.top_k), dtype=torch.float32, device=self.home))
        finally:
            rt.idle_window = False

    def _begin(self, like: torch.Tensor, shared: Any) -> Any:
        """A recorded round's shared expert starts on the window's side stream before the block's router does. Behind the request it ran beside this card's own experts, and both read the same memory: the experts
        ended that much later (UD-IQ1_S on five cards: 55 us a block beside 5 to 6 us an expert, 43 of them the shared one). Beside the router and the request the card has next to nothing to read.
        None = any other pass, ``FLLIPER_DS41_SHARED_EARLY`` = 0, or the second set of a start that compares the two (:meth:`_compare_rounds`): :meth:`_mixture` runs it."""
        from flliper.srt import formhp_window_fork as fork
        from flliper.srt.formhp_worker_forward import host_window_begin

        if not SHARED_EARLY or fork.as_before():
            return None
        got: List[torch.Tensor] = []
        begun = host_window_begin(like, lambda: got.append(shared()))
        if begun is not None:
            begun.got = got
        return begun

    @staticmethod
    def _compare_rounds() -> None:
        """Every length of a round is recorded a second time with the shared expert behind the request (:data:`ENV_TWO_SETS`): both orders in one start, over the same experts."""
        from flliper.srt import formhp_window_fork as fork

        if SHARED_EARLY:
            fork.compare_launches()
        if not SHARED_EARLY or not fork.two_sets() or fork.both():
            logger.warning("DS41 rounds: %s=1, and still no second set of them: %s", ENV_TWO_SETS, "the shared expert does not start early in the first one either" if not SHARED_EARLY else
                           f"the comparison of {fork.ENV}={fork.mode()} goes first, or the window does not fork")
            return
        logger.info("DS41 rounds: recorded twice (%s=1), with the shared expert in front of the router and behind the request; %s=0 in the switch file replays the second set, 1 the first (FORMHP-GRAPHCLOCK says launches=new | old)",
                    ENV_TWO_SETS, fork.ARM_ENV)

    def _mixture(self, l: int, x: torch.Tensor, ids: torch.Tensor, w: torch.Tensor, shared: Any, owe: Any = None, xb: Optional[torch.Tensor] = None) -> Any:
        """A recorded round's window: the requests go out first, then the shared expert runs on the window's side stream beside this card's own experts
        (``formhp_window_fork``'s place in the window, as Mistral Large 5's mixer has it) unless it has begun already (:meth:`_begin`); any other window one after the other. ``xb`` = ``x`` in bf16, if somebody has made it; ``owe(routed, shared)`` = the
        two are handed on as they are (deepseek_v41_round_turn.Owed), None = their sum is wanted."""
        from flliper.srt.formhp_worker_forward import formhp_host_routed, host_window_forks

        if not host_window_forks(int(x.shape[0])):
            return self._experts(l, x, ids, w) + shared()
        got = getattr(shared, "got", None)
        if got is not None:
            beside = shared
        else:
            got = []

            def beside() -> None:
                got.append(shared())

            beside.beside = True
        y = formhp_host_routed(l, (x.to(torch.bfloat16) if xb is None else xb).contiguous(), ids, w.to(torch.float32), beside=beside)
        if got[0].is_cuda:
            got[0].record_stream(torch.cuda.current_stream(got[0].device))       # (made on the side stream, read here)
        return y.float() + got[0] if owe is None else owe(y, got[0])

    # -- serving
    @property
    def runtime_kv_layers(self) -> Optional[int]:
        """The runtime's K/V pool holds nothing of this model: one layer, for the scheduler's token slots."""
        return 1

    #: the routers' bias, turned while the server runs (deepseek_v41_router.Turned); None = this rank routes nothing
    _router_bias: Any = None

    #: no pass of this model looks a token's slot up (``out_cache_loc``, ``req_to_token``, the K/V pool): the runtime's lists of them may lie in host RAM (mem_cache/host_lists)
    runtime_lists = "host"

    def get_embed_and_head(self):
        return self.trunk.embed, self.lm_head.weight

    #: what conversations leave behind for the next question (deepseek_v41_keep); None = nothing
    keeper: Any = None

    def keeps_conversations(self) -> Optional[str]:
        """None = a prompt can go on where its conversation is known; else why every prompt is read from its first token on (mem_cache/state_radix_cache.cache_for asks)."""
        if not self.host:
            return "this rank computes experts"
        return None if self.keeper is not None else f"{deepseek_v41_keep.ENV}=0" if not deepseek_v41_keep.on() else "several requests at a time"

    # -- the recorded decode step (decode_cuda_graph_runner)
    def decode_graph_rungs(self) -> Tuple[int, ...]:
        """One number a graph: context width x :data:`RUNG` + tokens of the round, and :data:`APART` more where they may be of any conversations. A conversation alone in the first place has recordings that look up nothing by a
        token's conversation (:meth:`apart`): it is as fast as in a server of one."""
        if self.fixed is None:
            return ()
        fx = self.fixed
        alone = tuple(w * RUNG + n for w in contexts(fx) for n in ROUND_TOKENS if n <= fx.wide)
        reads = tuple(fx.ctx * RUNG + READ + k for k, n in enumerate(READ_TOKENS) if n <= fx.reads)
        return (alone if fx.talks == 1 else alone + tuple(fx.ctx * RUNG + APART + n for n in ROUND_TOKENS if n <= fx.most)) + reads

    @contextlib.contextmanager
    def decode_graph_rung(self, rung: int):
        old, self._rung = self._rung, int(rung)
        try:
            yield
        finally:
            self._rung = old

    def _decoding(self, forward_batch: Any) -> D.V41State:
        slot = int(forward_batch.req_pool_indices[0])
        st = self._states.get(slot)
        if st is None:
            raise RuntimeError(f"DeepseekV41ForCausalLM: a decode of request slot {slot}, which has no prompt here")
        self.turn_to(st.talk)
        return st

    def decode_graph_rung_for(self, forward_batch: Any) -> int:
        if self._one_each is not None:
            return self._one_each[0]
        base, tokens, _k = self._round
        return self.rung_of(base, len(tokens), self.apart([self.fixed.talk]))

    def apart(self, talks: Sequence[int]) -> bool:
        """A round of these conversations needs a recording that looks up whose every token is: there are several of them, or the one is not in the first place."""
        return list(talks) != [0]

    def rung_of(self, at: int, n: int, apart: bool = False) -> int:
        """The recording for ``n`` tokens from ``at`` on: the narrowest context that covers them; ``apart``: of any conversations (:meth:`apart`), and there is one context for all. There is one for the numbers in :data:`ROUND_TOKENS`
        (:func:`recorded`)."""
        fx = self.fixed
        return fx.ctx * RUNG + APART + n if apart else next((w for w in contexts(fx) if at + n <= w), fx.ctx) * RUNG + n

    def decode_answer(self, forward_batch: Any) -> Any:
        """The logits of this decode if the round before has them already: its next draft is the very token the sampler took. None = a round has to run."""
        if len(forward_batch.req_pool_indices) > 1:
            return None
        st, r = self._decoding(forward_batch), self._round
        self._now = torch.stack([forward_batch.positions[0].to(torch.int64), forward_batch.input_ids[0].to(torch.int64)]).tolist()
        if r is None or self.fixed.owner is not st:
            return None
        at, token = self._now
        base, tokens, k = r
        if at != base + k:
            raise RuntimeError(f"DeepseekV41ForCausalLM: a decode at position {at}, the round's next is {base + k}")
        if k >= len(tokens) or tokens[k] != token:
            return None
        r[2] = k + 1
        return self._out(k)

    def _out(self, k: int) -> Any:
        from flliper.srt.layers.logits_processor import LogitsProcessorOutput

        return LogitsProcessorOutput(next_token_logits=self.round_logits[k: k + 1] if self._one_each is None else self.round_logits[: self._one_each[1]])

    def round_rows(self) -> Any:
        """The rows of the round that has just been launched."""
        return self._out(0)

    def _end_round(self, st: D.V41State) -> None:
        r, self._round = self._round, None
        if r is not None and self.fixed.owner is st:
            self.fixed.stood(st, r[2])
            self._count(r[2], len(r[1]))
            self.heard(st, r[0], r[1][: r[2]])

    def _count(self, k: int, n: int, parts: int = 1) -> None:
        """One more round, ``k`` of its ``n`` tokens stand; ``parts`` = the conversations it was for."""
        if self._behind is not None:
            self._behind = self._behind.goes_on(int(k), parts)
        self.paces[parts - 1].stood(n, k)
        self.stats["rounds"] += 1
        self.stats["tokens"] += int(k)
        if self.stats["rounds"] % 256 == 0:
            t, r = self.stats, self.stats["rounds"]
            logger.info("DS41 rounds: %d, %.2f tokens a round of %.2f computed (%.2f hoped for by the confidence head); ms a round by its size %s; ms before a round %s; drafted a second time %d; the drafter gave up waiting for its row %d times (has to be 0)", r, t["tokens"] / r,
                        t["rows"] / r, t["hoped"] / r, {n: round(self.pace.ms(n)) for n in self.pace.sizes}, {k: round(v, 1) for k, v in self.clock.items()}, t["again"], int(getattr(self, "draft_lost", 0)))
            logger.info("DS41 rounds by their tokens, the last 256: %s", " || ".join(("" if p == 0 else f"{p + 1} conversations: ") + pace.said() for p, pace in enumerate(self.paces) if p == 0 or pace.told))
            took = self.pace.lasting()
            if took and getattr(self, "round_shelf", None) is not None and Pace.by(took, self.round_list)[1]:
                self.round_shelf.put({KEPT: {str(n): round(v, 2) for n, v in took.items()}})
            picks = getattr(self, "draft_picks", None)
            if picks is not None:
                count = self._told_host[2 * int(self.draft_ids.shape[0]) + 1:].tolist()          # (as the last proposals brought it)
                line = picks.said(count)
                if line:
                    logger.info("DS41 drafter experts: %s", line)
                picks.learn(count, id(self.fixed.owner))

    def before_decode_replay(self, forward_batch: Any) -> None:
        """A new round: which tokens of the last one stood, the drafter's proposals, their Engram rows."""
        self._one_each = None
        if len(forward_batch.req_pool_indices) > 1:
            return self._begin_one_each(forward_batch)
        st = self._decoding(forward_batch)
        at, token = self._now
        t0 = time.perf_counter()
        got = self._looked_ahead()
        self._end_round(st)
        if at != st.pos:
            raise RuntimeError(f"DeepseekV41ForCausalLM: the round decodes position {at}, the state kept here is at {st.pos}")
        tokens = [token]
        if self.drafter is not None:
            t1 = time.perf_counter()
            fresh = self.read_prompt(st, at)
            if grammar_now.constrained(forward_batch):
                got = None                                   # one token a round: the grammar has not been asked about any behind it (the drafter goes on reading, the next request finds it as ever)
            else:
                if fresh or got is None or got["token"] != token or got["at"] != at:
                    ids, sure = self.propose(token, at)
                    got = {"ids": ids, "sure": sure, "rows": None}
                tokens += got["ids"][: self._tokens_of(got["sure"]) - 1]
            self._took("draft_go", t1 - t0), self._took("draft_wait", time.perf_counter() - t1)
        self.stats["rows"] += len(tokens)
        if self.fixed.talks > 1 and _projection.runtime() is not None:             # (FORMHP-PROJECTION: every row reads a strength of its own then, and the scheduler has written one for the request: the drafts have it as well)
            reqs = getattr(forward_batch, "reqs", None)
            if not reqs:
                raise RuntimeError("DeepseekV41ForCausalLM: a round whose request nobody names, with a projection loaded: its drafts would have the strength the last round left")
            _projection.before_run(types.SimpleNamespace(reqs=[reqs[0]] * len(tokens)))
        t2 = time.perf_counter()
        self.fixed.feed(st, torch.tensor(tokens), None if got is None else got["rows"])
        if self.embeds is not None:
            self.embeds.begin(self.fixed.number), self.embeds.lay(0, self.trunk.embed.take(tokens)), self.embeds.open(self.fixed.number)
        t3 = time.perf_counter()
        self.round_ids[: len(tokens)].copy_(torch.tensor(tokens), non_blocking=False)
        self.round_pos.copy_(self._along + at)
        if self.drafter is not None:
            self.round_n[:1].fill_(len(tokens))
        if self.fixed.talks > 1:
            self.round_talk.fill_(self.fixed.talk), self.round_at.zero_(), self.round_n[1:].zero_()
        if self.fixed.gate is not None or self.embeds is not None:
            self.round_words[-1:].fill_(self.fixed.number)
        self._round = [at, tokens, 1]
        self._took("engram", t3 - t2), self._took("hand_over", time.perf_counter() - t3)

    #: a round the scheduler launches for several requests: its recording, how many they are, and its rows
    _one_each: Optional[Tuple[int, int, int]] = None

    def _begin_one_each(self, forward_batch: Any) -> None:
        """One token for each of the batch's requests in one round: one of them has a grammar, a penalty, or wants something else no round can be launched ahead for. The scheduler's sampler takes the rows."""
        self.rounds_over()
        asked = torch.stack([forward_batch.positions.to(torch.int64), forward_batch.input_ids.to(torch.int64)], 1).tolist()
        states, e, f, parts, grams = [self._states.get(int(i)) for i in forward_batch.req_pool_indices.tolist()], self.text.engram, self.fixed, [], []
        for st, (at, token) in zip(states, asked):
            if st is None or st.pos != at:
                raise RuntimeError(f"DeepseekV41ForCausalLM: a round decodes position {at}, the state kept here is at {None if st is None else st.pos}")
            self.turn_to(st.talk)
            f.enter(st)
            if self.drafter is not None:
                self.read_prompt(st, at)
            # There is no recording with a row for each of five or seven: the last one has rows for tokens behind its own, as a draft that does not stand has. They are the round's last, and nobody asks what they say
            more = recorded(len(asked)) - len(asked) if len(parts) == len(asked) - 1 else 0
            parts.append((st.talk, at, [token] * (1 + more)))
            grams.append(f.gram(st.ngram, torch.tensor(parts[-1][2])))
        number, rows = f.come([(talk, at, len(t)) for talk, at, t in parts]), sum(len(t) for _w, _a, t in parts)
        if e is not None:
            got = [f.look_up(st.ngram, torch.tensor(t)) for st, (_w, _a, t) in zip(states, parts)]
            if f.gate is not None:
                f.gate.begin(number)
            for row, x in enumerate(got):
                if f.gate is not None:
                    f.gate.lay(row, abreast(x))
                else:
                    f.engram[row: row + int(x[0].shape[0])].copy_(torch.from_numpy(abreast(x)))
            if f.gate is not None:
                f.gate.open(number)
        if self.embeds is not None:
            self.embeds.begin(number), self.embeds.lay(0, self.trunk.embed.take([t for _w, _a, some in parts for t in some])), self.embeds.open(number)
        self.round_words.copy_(torch.from_numpy(self.words_of(parts, number)))
        for st, g, (_w, at, tokens) in zip(states, grams, parts):
            st.pos += 1
            if g is not None:
                st.ngram = g[1: e.n].clone()
            self.heard(st, at, tokens[:1])
        self.stats["rows"] += rows
        self._one_each = self.rung_of(max(at for _w, at, _t in parts), rows, True), len(parts), rows

    def rounds_over(self) -> None:
        """Nothing of a round the scheduler launched is under way, and every conversation stands behind the last token of it that counts."""
        self._looked_ahead()
        if self._round is not None and self.fixed.owner is not None:
            self._end_round(self.fixed.owner)
        self._round = None

    def turn_to(self, talk: int) -> None:
        """What is not recorded is about this conversation from here on."""
        if self.fixed.talks > 1:
            self.fixed.turn_to(talk)
            if self.drafter is not None:
                self.drafter.turn_to(talk)

    def words_of(self, parts: Sequence[Tuple[int, int, List[int]]], number: int, to: Any = None, drawn: Sequence[int] = ()) -> Any:
        """The words of a round of these ``parts`` (which conversation, its first token's place, its tokens) into ``to`` (numpy, as :attr:`round_words` has them). Rows no token needs are the first conversation's, at
        places behind its longest round: what the drafter reads of them nobody sees. (All of these at the first such place. Its ring goes round: places further on would lie over the oldest rows of the window, which a
        conversation needs again where this round is thrown away because the answer has ended.) ``drawn``: how many of each part's tokens behind its first are drafts that were drawn, the first ones; () = none."""
        R, some = self.fixed.most, any(drawn)
        to = np.empty(int(self.round_words.shape[0]), np.int64) if to is None else to
        n, form, whose = word_form(R, self.fixed.talks, self.fixed.wide, self.drafter.block if some else 0, tuple([(w, len(t)) for w, _a, t in parts]), tuple(drawn) if some else ())
        to[R:] = form
        if len(parts) == 1:
            to[R: 2 * R] += parts[0][1]
            to[:n] = parts[0][2]
        else:
            to[R: 2 * R] += np.array([a for _w, a, _t in parts], np.int64)[whose]
            to[:n] = [t for _w, _a, tokens in parts for t in tokens]
        to[-1] = number
        return to

    def heard(self, st: D.V41State, at: int, tokens: List[int]) -> None:
        """These tokens of a conversation have been computed and stand."""
        if self.keeper is not None:
            self.keeper.heard(at, tokens) if self.fixed.talks == 1 else self.keeper.heard(at, tokens, st.talk)

    def read_prompt(self, st: D.V41State, at: int) -> bool:
        """The drafter reads the last rows of a prompt's piece that ends in front of ``at``. False = it has."""
        if not st.tapped:
            return False
        # as many of them as every block it looks at has: in a piece with few tokens behind it the upper ones have fewer or none, and what the prompt's end needs of this piece they all have (V41Text.owed)
        got = [st.tapped.get(l) for l in self.drafter.targets]
        n = min(0 if t is None else int(t.shape[0]) for t in got)
        if n:
            self.drafter.read(torch.cat([t[-n:] for t in got], -1), torch.arange(at - n, at, device=self.home))
        got = st.tapped = {}
        self.round_pos.copy_(self._along + at)                        # (what the recorded read writes there is behind the window)
        return True

    def propose(self, token: int, at: int) -> Tuple[List[int], List[float]]:
        """The drafter's tokens behind ``token``, which stands at ``at``, and how sure of each it is; made now, the host waits."""
        self.stats["again"] += 1
        self.next_token.fill_(token)
        self.next_pos.fill_(at)
        self.feed_drafter(token)
        apart = self.apart([self.fixed.talk])
        if self.fixed.talks > 1:                                  # (what is recorded reads the last round's rows once more: into this one's ring, whoever's they were, so behind what it sees)
            self.round_talk.fill_(self.fixed.talk)
            if self.rounds_ahead is not None:                     # (each has been read behind its round)
                self.round_pos.copy_(self._along + at)
        if self._draft_graph is not None:
            self._redraft(1 if apart else 0)
        elif apart:
            self._draft_for(0, 1)
        else:
            self._draft()
        return self.proposals(self._told)

    def proposals(self, told: torch.Tensor) -> Tuple[List[int], List[float]]:
        """What the drafter has said; nothing if it began without the embedding row of its token: it read the last one's then."""
        return self.proposals_for(told, 1)[0]

    def proposals_for(self, told: torch.Tensor, parts: int) -> List[Tuple[List[int], List[float]]]:
        """... for each of a round's parts."""
        B, said = self.drafter.block, told.tolist()
        P = len(self.draft_ids) // B
        lost, self.draft_lost = self.draft_lost, int(said[2 * P * B])
        if self.draft_lost != lost:
            logger.warning("DS41 drafter: the embedding row of its token did not come in time, or a later one lay there (%d so far), its proposals are dropped: the next round computes one token", self.draft_lost)
            return [([], [])] * parts
        return [([int(x) for x in said[p * B: (p + 1) * B]], said[(P + p) * B: (P + p + 1) * B]) for p in range(parts)]

    def feed_drafter(self, *tokens: int) -> None:
        """The drafter goes on from these tokens, one a part of the round: their embedding rows, where the table is a file. The one behind a round waits for it from the moment the round has named the token."""
        if self.draft_embeds is not None:
            self.draft_embeds.begin(self.fixed.number), self.draft_embeds.lay(0, self.trunk.embed.take(list(tokens))), self.draft_embeds.open(self.fixed.number)

    def _draft_rows(self, ids: torch.Tensor) -> torch.Tensor:
        """The embedding rows the drafter starts from (recorded): of its token, which only the card knows as yet, and at every other place the noise token's."""
        if self.draft_embeds is None:
            return self.trunk.embed[ids]
        first, n = self._drafts_of
        rows = self.draft_embeds.wait(first + n)[first:]
        if n == 1:
            return torch.cat([rows, self.noise_row.expand(int(ids.shape[0]) - 1, -1)])
        return torch.cat([rows[:, None], self.noise_row.expand(n, int(ids.shape[0]) // n - 1, -1)], 1).flatten(0, 1)

    #: the drafter's launches as they were before its short list, where a start has recorded it either way (deepseek_v41_dspark.both_ways)
    _draft_whole: Optional[Dict[int, List[Any]]] = None
    #: ... with two conversations a launch at the most, where all of them have one: for the switch file (deepseek_v41_dspark.ENV_AT_ONCE)
    _draft_twos: Optional[Dict[int, List[Any]]] = None
    #: ... those that keep its rows, where a start has asked for the meter (deepseek_v41_meter); did the last ones that ran do so?
    _draft_keeping: Optional[Dict[int, List[Any]]] = None
    _kept = False

    def _drafting(self) -> Dict[int, List[Any]]:
        """The drafter's launches for the next round, by its parts."""
        if self._draft_keeping is not None and self.draft_meter.looks():
            return self._draft_keeping
        if self._draft_whole is not None and not deepseek_v41_dspark.short_list():
            return self._draft_whole
        return self._draft_graphs if self._draft_twos is None or deepseek_v41_dspark.at_once() else self._draft_twos

    def _redraft(self, parts: int) -> None:
        """The drafter behind a round of ``parts``, as it was recorded."""
        these = self._drafting()
        self._kept = these is self._draft_keeping
        for g in these[parts]:
            g.replay()

    #: who names the tokens of rounds with a temperature (deepseek_v41_take.Taker); None = the server's sampler
    taker: Any = None

    def draw_heat(self, talk: int, heat: float) -> float:
        """The drafts of conversation ``talk`` come out of the drafter's own distribution at this temperature from now on, 0 = they are the likeliest tokens: when a request begins there, before its first drafts are made. -> the
        temperature they do come with."""
        draws = getattr(self.drafter, "draws", None)
        return 0.0 if draws is None else draws.of(talk, heat if self.taker is not None and deepseek_v41_take.on() else 0.0)

    def take_rows(self, logits: torch.Tensor, info: Any) -> Optional[torch.Tensor]:
        """The tokens the rows ``logits`` of the round behind which this is launched name, for requests with the parameters ``info`` (a row each): deepseek_v41_take. None = the server's sampler is to say."""
        if self.taker is None or not deepseek_v41_take.on():
            return None
        n = int(logits.shape[0])
        return self.taker(logits, info, self.round_draft[:n], self.round_words[1: n + 1], getattr(self.drafter, "draws", None))

    @property
    def draft_rows(self) -> Optional[torch.Tensor]:
        """fp32 [conversations x block, vocabulary]: the sums draft i of conversation c came from (c x block + i), before the temperature; None = no draft is drawn in this start. Always of the drafts that lie ready."""
        draws = getattr(self.drafter, "draws", None)
        return None if draws is None else draws.rows

    @property
    def draft_heat(self) -> Optional[torch.Tensor]:
        """fp32 [conversations x block]: the temperature each of them was drawn with, 0 = it is the likeliest token."""
        draws = getattr(self.drafter, "draws", None)
        return None if draws is None else draws.heat

    #: whose proposals the drafter is recorded for: a round's parts from the first on, how many at once
    _drafts_of: Tuple[int, int] = (0, 1)

    def _took(self, what: str, s: float) -> None:
        """ms a round, the newest weigh most; named in the rounds' line."""
        self.clock[what] = self.clock.get(what, s * 1e3) + 0.05 * (s * 1e3 - self.clock.get(what, s * 1e3))

    def rows_of(self, sures: Sequence[List[float]], alone: List[float]) -> List[int]:
        """The tokens of the next round, a number a conversation (:meth:`share_of`; one alone: :meth:`_tokens_of`)."""
        if len(sures) == 1:
            return [self._tokens_of(sures[0])]
        now, counts = timed(self._began), self.share_of(sures, alone)
        self._began = None
        if counts:
            self._began = (now, sum(counts), self.paces[len(counts) - 1])
            hoped = sum(1.0 + sum(math.prod(s[: i + 1]) for i in range(n - 1)) for s, n in zip(sures, counts))
            self.stats["hoped"] += hoped
            self.paces[len(counts) - 1].chose(sum(counts), hoped)
        return counts

    def rows_drawn(self, says: Sequence[deepseek_v41_widths.Said], alone: List[float]) -> List[int]:
        """:meth:`rows_of` where drafts were drawn: what may be looked at when is deepseek_v41_widths' business. ``alone`` as in :meth:`share_of`."""
        now, P = timed(self._began), len(says)
        self._began = None
        for i, s in enumerate(says if P > 1 else ()):
            best = self.pace.best(s.known())[0]
            alone[i] = best if not alone[i] else alone[i] + 0.1 * (best - alone[i])
        pace, counts = self.paces[P - 1], self._grown(says, alone)
        if counts:
            hoped = sum(s.stands for s in says)
            self._began = (now, sum(counts), pace)
            self.stats["hoped"] += hoped
            pace.chose(sum(counts), hoped)
        return counts

    def _grown(self, says: Sequence[deepseek_v41_widths.Said], alone: Sequence[float]) -> List[int]:
        P = len(says)
        pace = self.paces[P - 1]
        most = rows_now(max(pace.sizes)) if P > 1 else max(pace.sizes)
        return deepseek_v41_widths.grow(says, {n: pace.ms(n) for n in pace.sizes if n <= most}, [1.0 / a for a in alone] if P > 1 else [1.0])

    def widths_for(self, sures: Sequence[List[float]], guesses: Sequence[Optional[Sequence[float]]]) -> List[int]:
        """The choice :meth:`rows_of` and :meth:`rows_drawn` make, by nobody's account and for no round (deepseek_v41_ahead.Ahead._once_more). ``guesses``: of whose drafts were drawn, None = they were not."""
        P = len(sures)
        if any(g is not None for g in guesses):
            return self._grown([deepseek_v41_widths.Said(s, 0 if g is None else len(s), g or ()) for s, g in zip(sures, guesses)], [1.0] * P) or each(P)
        return [self.pace.best(sures[0])[1]] if P == 1 else self.share_of(sures, [1.0] * P) or each(P)

    def _tokens_of(self, sure: List[float]) -> int:
        """How many tokens the next round computes: the most tokens a ms, by how likely each draft stands and what rounds of that size have taken."""
        now = timed(self._began)
        _worth, take, stands = self.pace.best(sure)
        self._began = (now, take, self.pace)
        self.stats["hoped"] += stands
        self.pace.chose(take, stands)
        return take

    def worth(self, sure: List[float], parts: int = 1) -> float:
        """Tokens a ms a conversation makes of proposals that are this likely, in the best round it can have: one of its own, or its even share of one with ``parts`` conversations."""
        if parts == 1:
            return self.pace.best(sure)[0]
        pace, stands, p = self.paces[parts - 1], 1.0, 1.0
        best = 1.0 / pace.ms(parts)
        for n, x in enumerate(sure[: max(1, rows_now(self.fixed.most) // parts) - 1], 2):
            p *= x
            stands += p
            best = max(best, stands / pace.ms(n * parts))
        return best

    def share_of(self, sures: Sequence[List[float]], alone: List[float]) -> List[int]:
        """How many tokens each conversation has in the next round, one at the least: the most of what they make alone, added up, by how likely each draft stands and what rounds of so many conversations have taken.
        ``alone`` = tokens a ms each of them makes in rounds of its own, by the last ones (kept here). None of them gets less than half of its fair part, which is what it makes alone over their number, for the
        sake of the others; an empty list = one after the other is quicker, or the only way that is fair."""
        P, wide = len(sures), self.fixed.wide
        gains = [[1.0] for _ in sures]
        for g, sure in zip(gains, sures):
            p = 1.0
            for x in sure[: wide - 1]:
                p *= x
                g.append(g[-1] + p)
        pace, one = self.paces[P - 1], self.paces[0]
        for i, g in enumerate(gains):
            best = max(g[n - 1] / one.ms(n) for n in one.sizes if n <= len(g))
            alone[i] = best if not alone[i] else alone[i] + 0.1 * (best - alone[i])
        worth, most, best = [[x / a for x in g] for g, a in zip(gains, alone)], 0.0, []
        now = rows_now(max(pace.sizes))
        for N in pace.sizes:
            if N > now:
                break
            ms = pace.ms(N)
            counts = shared(N, worth, [0.5 * ms / P] * P)
            made = 0.0 if counts is None else sum(g[n - 1] for g, n in zip(worth, counts)) / ms
            if made > most:
                most, best = made, counts
        return best if most >= 1.0 else []

    @torch.no_grad()
    def _draft(self) -> None:
        tapped, pos = self.round_tapped, self.round_pos
        if self.fixed.talks > 1:                                  # (a round of one conversation has no more)
            tapped, pos = tapped[: self.fixed.wide], pos[: self.fixed.wide]
        self.drafter.read(tapped, pos, 0)
        ids, sure = self.drafter.propose(self.next_token[:1], self.next_pos[:1], 0)
        self.draft_ids[: self.drafter.block].copy_(ids)
        self.draft_sure[: self.drafter.block].copy_(sure)
        self._tell()

    @torch.no_grad()
    def _draft_for(self, first: int, n: int) -> None:
        """The proposals for ``n`` of a round's parts from ``first`` on; the first ones' launch reads the round for all of them."""
        if first == 0:
            W = self.fixed.most if n > 1 else self.fixed.wide     # (a round of one conversation has no more, wherever it stands)
            self.drafter.read(self.round_tapped[:W], self.round_pos[:W], self.round_talk[:W])
        self._drafts_of = (first, n)
        whose, B = self.round_talk.index_select(0, self.round_at[first: first + n]), self.drafter.block
        ids, sure = self.drafter.propose_for(self.next_token[first: first + n], self.next_pos[first: first + n], whose)
        self._drafts_of = (0, 1)
        self.draft_ids[first * B: (first + n) * B].copy_(ids.flatten())
        self.draft_sure[first * B: (first + n) * B].copy_(sure.flatten())
        self._tell()

    def _tell(self) -> None:
        """What the host is told of the drafter: everybody's proposals, how sure of each it is, how often it has given up."""
        ids, sure = self.draft_ids, self.draft_sure
        lost = torch.zeros_like(sure[:1]) if self.draft_embeds is None else self.draft_embeds.count[1:2]
        picks = getattr(self, "draft_picks", None)
        self._told.copy_(torch.cat([ids.double(), sure.double(), lost.double(), *(() if picks is None else (picks.count.flatten().double(),))]))

    #: one launch says which of a round's tokens stand (deepseek_v41_said); False = torch's
    said_at_once = False

    @torch.no_grad()
    def _name(self, alone: bool = True) -> None:
        """From the token every row names (``round_best``): which of the tokens of a round stand, the one behind them and its place, for each of its conversations; ``alone`` = it has only the one in the first place."""
        lost, way = [g.count for g in (self.fixed.gate, self.embeds, getattr(self, "late_words", None)) if g is not None], deepseek_v41_said.by_torch
        if getattr(self, "said_at_once", False):
            lost, way = lost + [self._none_lost] * (3 - len(lost)), deepseek_v41_said.by_kernel
        way(alone, self.round_best, self.round_ids, self.round_pos, self.round_n, self.round_at, lost, self.next_token, self.next_pos, self._named, self.fixed.wide)

    def _name_parts(self) -> None:
        """:meth:`_name` of a round of any conversations, for each of its parts by itself."""
        DeepseekV41ForCausalLM._name(self, False)

    @torch.no_grad()
    def behind_round(self, n: int, draw: Any = None, parts: int = 0, look: Any = None) -> Tuple[Any, Any]:
        """Right behind the launch of a round of ``n`` tokens, on a stream of its own: what its rows name, then the next round's proposals. ``draw(rows of logits)`` = the request's own sampler
        (on the round's stream), None = the likeliest tokens. ``parts``: how many conversations it was of, 0 = of the one in the first place alone. -> two events: the host has the first (``_named_host``), the second (``_told_host``, some 2 ms later)."""
        main = torch.cuda.current_stream(self.home)
        if look is not None:
            self.draft_meter.before(self.round_logits[:n])        # (the sampler writes over them)
        if draw is not None:
            self.round_best[:n].copy_(draw(self.round_logits[:n]))
        self._beside.wait_stream(main)
        with torch.cuda.stream(self._beside):
            if draw is None:
                W = self.fixed.most if parts > 1 else self.fixed.wide
                torch.argmax(self.round_logits[:W], -1, out=self.round_best[:W])
            self._heard.reverse()
            named, told = self._heard[0]
            (self._parts_graph if parts else self._name_graph).replay()
            self._named_host.copy_(self._named, non_blocking=True)
            named.record(self._beside)
            if look is not None and (self._kept or self._draft_keeping is None):      # (an instrument, before the drafter writes over what it has said: if the launches that said it have kept it)
                look()
            self._redraft(parts)
            self._told_host.copy_(self._told, non_blocking=True)
            told.record(self._beside)
        return named, told

    def after_decode_replay(self) -> None:
        """Right behind the launch of a round: the next one's proposals on a stream of their own, behind the round and beside the host's reading of it; a thread waits for them and has their
        Engram rows read. :meth:`before_decode_replay` takes them if the host decided on the same token -- it does wherever the likeliest is taken. (A request whose rounds are launched one
        behind the other does not come through here: :mod:`deepseek_v41_ahead`.)"""
        if self._name_graph is not None and self._one_each is not None:         # (the drafter reads on; nobody takes its proposals)
            self._ahead_job = self._worker.submit(self._hear_one_each, self.behind_round(self._one_each[2], None, self._one_each[1]))
            return
        if self._name_graph is None or self._round is None:
            return
        base, tokens, _k = self._round
        self._ahead_job = self._worker.submit(self._look_ahead, self.behind_round(len(tokens), None, int(self.apart([self.fixed.talk]))), base, len(tokens), getattr(self.fixed, "_gram", None))

    def _hear_one_each(self, heard: Tuple[Any, Any]) -> None:
        heard[0].synchronize()
        got, P = self._named_host.tolist(), self.fixed.talks
        self.feed_drafter(*got[-2 * P - 1: -P - 1])
        if got[-1]:
            raise RuntimeError(self.lost_rows(got[-P - 1]))
        heard[1].synchronize()

    def _look_ahead(self, heard: Tuple[Any, Any], base: int, n: int, gram: Optional[torch.Tensor]) -> Dict[str, Any]:
        heard[0].synchronize()
        got, P = self._named_host.tolist(), self.fixed.talks
        token, at, lost = got[-2 * P - 1], got[-P - 1], got[-1]
        if lost:
            raise RuntimeError(self.lost_rows(base))         # (whoever takes the job's result hears of it)
        self.feed_drafter(token)
        heard[1].synchronize()
        ids, sure = self.proposals(self._told_host)
        rows = None
        if gram is not None and 1 <= at - base <= n:
            rows = self.fixed.look_up(gram[at - base: at - base + self.text.engram.n - 1], torch.tensor([token] + ids[: self.fixed.wide - 1]))
        return {"token": token, "at": at, "ids": ids, "sure": sure, "rows": rows}

    def lost_rows(self, at: int) -> str:
        later = [name for name, g in (("the Engram tables", self.fixed.gate), ("the embedding", self.embeds)) if g is not None and int(g.count[2])]
        return (f"DeepSeek-V4.1: the round at {at} did not get its rows of the Engram tables or the embedding, its tokens are worth nothing: "
                + (f"the host had begun to lay a later round's rows of {' and '.join(later)} before the card was through with this one's" if later else "it gave up waiting for its words" if self.late_words is not None and int(self.late_words.count[1]) else "it gave up waiting for its rows"))

    def _looked_ahead(self) -> Optional[Dict[str, Any]]:
        """What :meth:`_look_ahead` found, waited for: nobody else uses the drafter's buffers, the Engram files or the kernels' lock words before it is through."""
        job, self._ahead_job = self._ahead_job, None
        if job is None:
            return None
        got = job.result()
        torch.cuda.current_stream(self.home).wait_stream(self._beside)
        return got

    @torch.no_grad()
    def _drafts_apart(self, draws: int = 6, looks: int = 4) -> Tuple[str, str]:
        """(why one launch of the drafter for :data:`deepseek_v41_dspark.LAUNCH` conversations is not to be used or "", what was seen), looked at with made-up windows, tokens and places.

        WHAT DECIDES is the counter-check: another window of one conversation, thirty times as large, has to change its rows by far more than any rounding, and nobody else's at all. A single row of a neighbour's that somebody sees shows
        then, and so does a launch that reads old windows.

        No two ways give the same numbers here. The products of ten rows and of twenty are other kernels' with sums in 16 bits; the attention's rows are rounded to eight bits, and a sum that ends on the other side of a step goes on with
        another value (played on a processor, noise of 1e-3 in every product is one of some 3e-2 behind two blocks, and a tenth of that without the rounding); a router that finds two experts all but alike takes the other one. On the
        card two conversations in a launch were 3e-2 off from each alone by their best draw, and four 6e-2. So the bound for that is wide (:data:`DRAFTS_OFF`): a row that is another one altogether is off by 1, and what is only
        rounded costs a draft now and then, never an answer.

        ONE LOOK SAYS LITTLE. A draw is rounded, a few hundredths, or somebody in it goes another way (another expert, another step), and then it is off by more than the bound. Within it were four in a launch in every other draw, two in
        five of six. And no start asks what the one before has asked: the drafter's experts are those that were picked most until then, so the same numbers go other ways. By these shares one of the conversations has none within in six
        draws in one start of fourteen, and the four together have less than half as many as two in one of four. So all of them in one launch have to be within it by their best draw, two fifths as often as two are, and each of them a
        quarter as often; and the token the head likes best has to be the one it likes when the conversation is alone, at least half as often as with two: that is what a draft is made of. Where that is not so, ``draws`` more with new
        numbers are added, ``looks`` times in all. Chance does not get through all of them; a conversation whose rows are wrong is never within, however often it is looked at. (What may get through: rows that are wrong now and then, for
        one conversation. That costs drafts.)

        (The windows are memory of this look's own: behind the places nobody has opened yet the real ones have none.)"""
        d, P, heads = self.drafter, min(self.fixed.talks, deepseek_v41_dspark.LAUNCH), getattr(self.drafter, "heads", None)
        if heads is None or P * d.block <= D.FEW_ROWS[0]:
            return "", ""
        g, talk, real = torch.Generator().manual_seed(11), torch.arange(P, device=self.home), d._all

        def off(a: torch.Tensor, b: torch.Tensor) -> float:
            v = float((a.float() - b.float()).abs().max() / b.float().abs().max().clamp_min(1e-30))
            return v if math.isfinite(v) else math.inf           # (max() of a number and none is the number)

        def run(first: int, n: int) -> List[Tuple[torch.Tensor, torch.Tensor]]:
            """What each of ``n`` conversations from ``first`` on has out of one launch: its rows, and what the head says of them."""
            self._drafts_of = (first, n)
            with D.few_rows(n * d.block):
                x, said = heads(token[first: first + n], pos[first: first + n], talk[first: first + n])
            return list(zip(x.split(d.block), said))

        def apart(a: Any, b: Any) -> List[float]:
            return [max(off(v[0], w[0]), off(v[1], w[1])) for v, w in zip(a, b)]

        def alike(a: Any, b: Any) -> int:
            """Places at which the head likes the same token best."""
            return sum(int((v[1].argmax(-1) == w[1].argmax(-1)).sum()) for v, w in zip(a, b))

        fours: List[List[float]] = []
        twos: List[List[float]] = []
        same, most = [0, 0], DRAFTS_OFF
        try:
            d._all = torch.empty(tuple(real.shape), dtype=real.dtype, device=self.home)
            for n in range(1, draws * looks + 1):
                d._all.copy_(torch.randn(d._all.shape, generator=g, dtype=torch.float32))
                token, pos = (torch.randint(lo, hi, (P,), generator=g).to(self.home) for lo, hi in ((0, self.cfg.vocab), (4 * self.cfg.window, 64 * self.cfg.window)))
                self.feed_drafter(*token.tolist())
                alone, once = [run(k, 1)[0] for k in range(P)], run(0, P)
                by_two = [r for at in deepseek_v41_dspark.launches(P, 2) for r in run(*at)]
                fours.append(apart(once, alone)), twos.append(apart(by_two, alone))
                same[0], same[1] = same[0] + alike(once, alone), same[1] + alike(by_two, alone)
                all_, two = ([min(v) for v in zip(*rows)] for rows in (fours, twos))
                within, before = ([sum(v <= most for v in of) for of in zip(*rows)] for rows in (fours, twos))          # (of each conversation's draws)
                fits = max(all_) <= most and 5 * sum(within) >= 2 * sum(before) and all(4 * w >= b for w, b in zip(within, before)) and 2 * same[0] >= same[1]
                if fits and n % draws == 0:
                    break
            own, others = math.inf, 0.0
            for k in range(P):
                was = d._all[k].clone()
                d._all[k].copy_(30.0 * torch.randn(was.shape, generator=g, dtype=torch.float32))
                moved = apart(run(0, P), once)
                d._all[k].copy_(was)
                own, others = min(own, moved[k]), max(others, *(moved[: k] + moved[k + 1:]))
        except Exception as exc:  # noqa: BLE001 -- two launches do it as well
            return f"{type(exc).__name__}: {str(exc).strip()[:300]}", ""
        finally:
            self._drafts_of, d._all = (0, 1), real
        seen = (f"another window of one changes its rows by {own:.1e} at the least and the others' by {others:.1e} at the most; conversation by conversation {' / '.join(f'{v:.1e}' for v in all_)} off from each alone, with two in a "
                f"launch {' / '.join(f'{v:.1e}' for v in two)}; within {most:.2f} in {' / '.join(map(str, within))} and {' / '.join(map(str, before))} of {n} draws; the head likes the same token best at {same[0]} and {same[1]} of {n * P * d.block} places")
        return "" if others <= 1e-6 and own >= 3.0 * most and fits else seen, seen

    def decode_graphs_captured(self, pool: Any = None) -> None:
        """Behind the runner's recordings: the drafter's own."""
        if self.drafter is None:
            return

        def held() -> Tuple[int, int]:
            """Bytes of the card that are not free, and those torch has of them."""
            if self.home.type != "cuda":
                return 0, 0
            free, total = torch.cuda.mem_get_info(self.home)
            return total - free, torch.cuda.memory_reserved(self.home)

        P, most, before = self.fixed.talks, 2, held()
        if P > 2 and deepseek_v41_dspark.at_once():
            why, seen = self._drafts_apart()
            most = 2 if why else min(P, deepseek_v41_dspark.LAUNCH)
            logger.log(logging.WARNING if why else logging.INFO, "DS41-DRAFT-AT-ONCE %s", f"NOT IN USE, two launches for more than two conversations: {why}" if why else
                       f"right: one launch of the drafter for {'all ' if most == P else 'up to '}{most} conversations of a round ({deepseek_v41_dspark.ENV_AT_ONCE}=0: two at the most){seen and '; '}{seen}")
        looked = held()

        def record(step: Any, pool: Any) -> Any:
            for _ in range(2):
                step()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool):
                step()
            return g

        def drafts(pool: Any, sizes: Tuple[int, ...] = (most,)) -> List[Dict[int, List[Any]]]:
            """For each of ``sizes``, the conversations of a launch at the most: a round's parts (0 = the conversation in the first place, alone) -> the launches that draft for all of them."""
            one, have, out = record(self._draft, pool), {}, []
            for size in sizes:
                out.append({0: [one]})
                for p in range(1, P + 1) if P > 1 else ():
                    parts = deepseek_v41_dspark.launches(p, size if p <= deepseek_v41_dspark.LAUNCH else sizes[0])         # (two a launch are there to be compared with four, no more recordings for that)
                    for at in parts:
                        if at not in have:
                            have[at] = record(lambda at=at: self._draft_for(*at), one.pool())
                    out[-1][p] = [have[at] for at in parts]
            return out

        keep, self.drafter.keep = getattr(self.drafter, "keep", None), None
        self._draft_graphs, *twos = drafts(pool, (most,) if most == 2 else (most, 2))
        self._draft_twos = twos[0] if twos else None
        self._draft_graph = self._draft_graphs[0][0]
        if keep is not None:
            self.drafter.keep = keep
            self._draft_keeping = drafts(self._draft_graph.pool())[0]
            self.drafter.keep = None                             # (what runs unrecorded keeps nothing either)
        if deepseek_v41_dspark.both_ways() and getattr(self.drafter, "short", False):
            self.drafter.short = False
            self._draft_whole = drafts(self._draft_graph.pool())[0]
            self.drafter.short = True
            logger.info("DS41 drafter: recorded either way, %s=1 / 0 in the switch file: out of the short list / out of the whole vocabulary", deepseek_v41_dspark.ENV_SHORT)
        if getattr(self, "draft_picks", None) is not None:
            self.draft_picks.count.zero_()                                          # (the recording's own runs are nobody's text)
        if GUESS:
            from concurrent.futures import ThreadPoolExecutor

            from flliper.srt.formhp_devorder import own_stream

            self._none_lost = torch.zeros(3, dtype=torch.int32, device=self.home)
            self.said_at_once = deepseek_v41_said.settle(int(self.round_best.shape[0]), P, self.fixed.wide, self.home)
            self._name_graph = record(self._name, self._draft_graph.pool())        # (one of the two runs at a time, what they leave stands in buffers of ours)
            self._parts_graph = None if self.fixed.talks == 1 else record(self._name_parts, self._draft_graph.pool())
            if self.fixed.talks > 1 and self.fixed.reads:                          # (its sums lie where the drafter's do: it runs behind the one before and in front of the one behind the round)
                self._head_graph = record(self._read_head, self._draft_graph.pool())
            self._beside, self._worker = own_stream(self.home), ThreadPoolExecutor(1, thread_name_prefix="ds41-ahead")
            #: a round's two events, and the last round's (its first one is read on the card's clock: Ahead). A whole round is slept through, the drafter's 2 ms are not: the next launch waits for them
            self._heard = [(torch.cuda.Event(blocking=True, enable_timing=True), torch.cuda.Event()) for _ in range(2)]
            self.texts = deepseek_v41_repeat.open_(self.cfg.vocab, self.fixed.talks, self.fixed.wide, self.drafter.block)
            self.rounds_ahead = Ahead(self)
        logger.info("DS41 drafter: its round is recorded%s%s", ", it runs behind every round from the tokens the round itself names; the next round can follow at once" if self.rounds_ahead is not None else "",
                    "" if self.home.type != "cuda" else self._recordings_took(P, before, looked, held()))

    @staticmethod
    def _recordings_took(talks: int, before: Tuple[int, int], looked: Tuple[int, int], now: Tuple[int, int]) -> str:
        """Three things with three posts: the recordings' pool, what the driver keeps for them, and what the look in front of them (:meth:`_drafts_apart`) has left in torch's hands, which is room for whoever comes next. Each
        argument = (bytes of the card that are not free, those torch has of them): in front of the look, behind it, behind the recordings."""
        (took, torchs), left = ((b - a) / 2 ** 20 for a, b in zip(looked, now)), (looked[1] - before[1]) / 2 ** 20
        return (f"; for up to {talks} conversations its recordings took {torchs:.0f} MiB of the card in torch's hands and {took - torchs:.0f} of the driver's (booked: 26 with the recordings of a round, "
                f"{deepseek_v41_dspark.twos_mib(talks)} beyond them), the look in front of them left {left:.0f} in torch's cache, which has a post of its own")

    def read_rung(self, n: int) -> int:
        """The recording that reads ``n`` rows of a prompt, one of :data:`READ_TOKENS`."""
        return self.fixed.ctx * RUNG + READ + READ_TOKENS.index(n)

    def read_round(self, parts: Sequence[Tuple[int, int, Sequence[int]]], last: int) -> None:
        """The words of a round that reads a prompt onto the card: ``parts`` = (conversation, its first token's place, its tokens), the answers' that ride along and behind them the prompt's; ``last`` = the row whose logits are
        wanted beside the answers'. (The round's number stands with an answer's words: :meth:`words_of`.)"""
        R, to, n = self.fixed.reads, np.zeros(3 * self.fixed.reads + 1, np.int64), 0
        for talk, at, tokens in parts:
            a, n = n, n + len(tokens)
            to[a: n], to[R + a: R + n], to[2 * R + a: 2 * R + n] = tokens, np.arange(at, at + n - a), talk
        to[3 * R] = last
        self.read_words.copy_(torch.from_numpy(to))

    def _read_step(self, width: int, n: int) -> Any:
        """A round that reads a prompt, as it is recorded: the blocks are an answer's round's, and the head computes the row the prompt ends with. What the drafter reads of the first rows, as many as an answer's widest round has, goes
        into that round's place as well: answers may ride there (:meth:`read_answers`)."""
        from flliper.srt.model_executor.forward_batch_info import ForwardMode

        R, W = self.fixed.reads, min(n, self.fixed.most)
        ids, pos, talk, last = self.read_words.split((R, R, R, 1))
        self.text.batch = types.SimpleNamespace(forward_mode=ForwardMode.DECODE, batch_size=1, reqs=())                  # (FORMHP-PROJECTION: one strength for all rows)
        with D.few_rows(n):
            x = self.fixed.step(self.trunk.embed[ids[:n]] if self.embeds is None else self.embeds.wait(n), pos[:n], width, talk[:n] if self.fixed.talks > 1 else 0)
        self.text.batch = None
        self.read_x[:W].copy_(x[:W])
        self.read_logits.copy_(self.trunk.lin("head", x.index_select(0, last)))
        if self.fixed.tapped is not None:
            self.read_tapped[:n].copy_(self.fixed.tapped)
            self.round_tapped[:W].copy_(self.fixed.tapped[:W])
        return self._out(0)

    def _read_head(self) -> None:
        with D.few_rows(int(self.read_x.shape[0])):              # (a recording: never through the card's one scratch, :meth:`_Trunk.lin`)
            self.round_logits.copy_(self.trunk.lin("head", self.read_x))

    #: ... as it is recorded; None = it is launched call by call
    _head_graph: Any = None

    def read_answers(self) -> None:
        """Right behind a round that reads a prompt and has answers' tokens in its first rows: their logits, where those of an answer's round stand. A launch of its own, so that nobody waits for it where no answer rides; of as many
        rows as an answer's widest round has, whose launch is known."""
        self._read_head() if self._head_graph is None else self._head_graph.replay()

    def _round_step(self, rung: int, forward_batch: Any) -> Any:
        width, n = divmod(int(rung), RUNG)
        if n >= READ:
            return self._read_step(width, READ_TOKENS[n - READ])
        apart = n > APART
        if apart:                                                # FORMHP-PROJECTION: a strength a row, not one a request (formhp_rounds_ahead writes them)
            from flliper.srt.model_executor.forward_batch_info import ForwardMode

            n -= APART
            forward_batch = types.SimpleNamespace(forward_mode=ForwardMode.DECODE, batch_size=n, reqs=())
        self.text.batch = forward_batch
        with D.few_rows(n):
            if self.late_words is not None:                      # (in front of all that reads one of them, the number for the other gates among them)
                self.late_words.wait()
            x = self.fixed.step(self.trunk.embed[self.round_ids[:n]] if self.embeds is None else self.embeds.wait(n), self.round_pos[:n], width, self.round_talk[:n] if apart else 0)
        self.text.batch = None
        self.round_logits[:n].copy_(self.trunk.lin("head", x))
        if self.fixed.tapped is not None:
            self.round_tapped[:n].copy_(self.fixed.tapped)
        return self._out(0)

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor, forward_batch: Any, inputs_embeds: Any = None, **kwargs):
        if forward_batch.forward_mode.is_target_verify():
            raise RuntimeError("DeepseekV41ForCausalLM: no drafter is served yet (start without --speculative-algorithm)")
        if self.fixed is not None and forward_batch.forward_mode.is_decode():
            from flliper.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode

            if get_is_capture_mode() or torch.cuda.is_current_stream_capturing():
                t = self.fixed.tables
                if t is not None and not t.there(0) and not torch.cuda.is_current_stream_capturing():
                    t.open(0, 1), self.round_pos.zero_()          # (nobody's conversation stands there, and the runs in front of a recording write rows: the first ones)
                return self._round_step(self._rung, forward_batch)
            have = self.decode_answer(forward_batch)
            if have is not None:
                return have
            self.before_decode_replay(forward_batch)
            return self._round_step(self.decode_graph_rung_for(forward_batch), forward_batch)
        if self.fixed is not None and self.drafter is not None:
            self._looked_ahead() if self.fixed.talks == 1 else self.rounds_over()
            if self.rounds_ahead is not None:
                self.rounds_ahead.land()
        self._began = None                                       # (what lies between the last round and the next one is this prompt, not a round: four conversations' rounds of 8 tokens stood at 530 ms by it, and narrow
        if self._router_bias is not None:                        #  ones were taken where wide ones pay)
            self._router_bias.look()                             # (no round is under way here)
        slots = [int(x) for x in forward_batch.req_pool_indices.tolist()]
        lens = [1] * len(slots) if forward_batch.forward_mode.is_decode() else [int(x) for x in forward_batch.extend_seq_lens.tolist()]
        #: the prompts' whole lengths, where only their last token's row is read: the upper blocks then skip the rows it does not depend on
        whole = None
        if not forward_batch.forward_mode.is_decode() and PROMPT_TAIL and forward_batch.orig_seq_lens is not None and not (
                forward_batch.return_logprob or forward_batch.is_prefill_only or getattr(forward_batch, "return_hidden_states_before_norm", False)
                or getattr(forward_batch, "capture_hidden_mode", None)):
            whole = [int(x) for x in forward_batch.orig_seq_lens.tolist()]
        reqs = getattr(forward_batch, "reqs", None) or ()
        begun = None                                             # (where the card's clock stands in front of a pass that is timed against rounds)
        if self.reader is not None and not forward_batch.forward_mode.is_decode():
            first = int(positions[0])
            why = self.reader.why_not(first, slots, lens, whole, reqs)
            if why is not None:
                self.reader.not_asked(why)
            else:
                begun = self.reader.begins()
                if self.reader.by_rounds(lens[0]):
                    from flliper.srt.layers.logits_processor import LogitsProcessorOutput

                    try:
                        row = self.reader.read(input_ids.cpu(), first, slots[0], reqs[0], begun)
                    finally:
                        self._no_pass()
                    if self.rounds_ahead is not None:
                        self.rounds_ahead.first.read("rounds")
                    return LogitsProcessorOutput(next_token_logits=row)
        left = self._wide_pieces(int(positions[0]), slots, lens, whole, reqs) if self.middle is not None and whole is not None else sum(lens)
        ahead = self.middle is not None and self.middle.tail is not None
        if ahead:                                                # (the last piece of the prompt has just run: its last rows go on through the upper blocks, whatever the runtime's pass covers)
            self._upper_blocks(forward_batch, self._states[slots[0]], reqs[0])
        if left:
            with self._prompt_pass(forward_batch, left):
                rows = self._pieces(input_ids[-left:], positions[-left:], slots, lens if len(lens) > 1 else [left], whole, reqs)
            if self.middle is not None and whole is not None and len(slots) == len(reqs) == 1 and int(positions[0]) + sum(lens) == whole[0]:
                self.middle.prompt_ends(reqs[0], whole[0])
        else:
            last = int(positions[0]) + sum(lens) == whole[0]     # (the runtime's last pass over the prompt asks for its last row)
            if last and self.middle.row is None:
                raise RuntimeError("DeepseekV41ForCausalLM: the prompt has been computed, and nobody has its last row")
            if last and whole is not None:
                self.middle.prompt_ends(reqs[0], whole[0])
            rows = [self.middle.row if last else torch.zeros((1, self.cfg.hidden), dtype=torch.float32, device=self.home)]
            if not ahead:
                self._no_pass()
        if whole is not None:
            ends = len(slots) == 1 and int(positions[0]) + sum(lens) == whole[0]
            self._behind = Behind(whole[0], self.middle is not None and self.middle.lead is not None and self.middle.lead.has_read(whole[0])) if ends and whole[0] >= Behind.LONG else None
        rows = [x.clone() if whole is None else x.clone().expand(n, -1) for x, n in zip(rows, lens)]      # (of a prompt only its last token's row is read, one stands for all of them)
        for slot in slots:                                       # what outlives the pass does not hold its pool; last, for it writes over the state in front of the pass
            self._states[slot].keep()
        if any(getattr(r, "multimodal_inputs", None) is not None for r in reqs):
            input_ids = input_ids.clamp(max=self.cfg.vocab - 1)                                           # (who asks for the prompt's own log probabilities looks its tokens up in them)
        got = self.logits_processor(input_ids, rows[0] if len(rows) == 1 else torch.cat(rows), self.lm_head, forward_batch)
        if begun is not None:
            self.reader.passed(lens[0], begun)
        if getattr(self, "rounds_ahead", None) is not None and not forward_batch.forward_mode.is_decode():
            self.rounds_ahead.first.read("a pass")
        return got

    #: who reads the few new tokens of a prompt by recorded rounds (deepseek_v41_read); None = nobody
    reader: Any = None

    def rounds_recorded(self, launch: Callable[[int], Any]) -> None:
        """Behind the recordings: ``launch(recording)`` sends one out. (Not where a prompt runs beside the answers, on a thread of its own: its rounds would go through the same buffers as theirs.)"""
        from flliper.srt.formhp_prefill_first import pdconc_env_on
        from flliper.srt.models import deepseek_v41_read

        if self.host and self.fixed is not None and self.fixed.wide > 1 and not pdconc_env_on():
            self.reader = deepseek_v41_read.Reader(self, launch)

    def _pieces(self, input_ids: torch.Tensor, positions: torch.Tensor, slots: List[int], lens: List[int], whole: Optional[List[int]], reqs: Sequence[Any] = ()) -> List[torch.Tensor]:
        """The sequence form of every request's piece: all its rows, or its last one where the prompts' lengths are given (``whole``)."""
        from flliper.srt.model_executor.forward_batch_info import ForwardMode

        rows, off = [], 0
        keeper = self.keeper if self.keeper is not None and self.keeper.tree is not None else None
        for slot, n in zip(slots, lens):
            first, req = int(positions[off]), reqs[len(rows)] if len(rows) < len(reqs) else None
            st = self._state_for(slot, first, req, keeper, first + n)
            ids = input_ids[off: off + n]
            own = ids.cpu()                                      # (in front of the pass: behind it the host would wait here for the card)
            if keeper is not None:
                keeper.before(st, own.numpy())
            # FORMHP-PROJECTION: this form is never recorded: a request's rows take its own strength as a number, its one token of a decode as its prompt's
            if self._bench is not None:
                self._bench.before(first, n)
            self.text.batch = types.SimpleNamespace(forward_mode=ForwardMode.EXTEND, reqs=reqs[len(rows): len(rows) + 1])
            if st.ahead is None and len(rows) < len(reqs):
                st.ahead = reqs[len(rows)].__dict__.pop("ds41_ahead", None)      # (:meth:`pass_comes`)
            with deepseek_v41_trace.over(self, own, first, req):
                rows.append(self.text.rows(own, st, self._token_rows(ids, own, first, req), after=None if whole is None else max(0, whole[len(rows)] - first - n), last=whole is not None,
                                           coming=self._coming(reqs[len(rows): len(rows) + 1], first + n, n)))
            self.text.batch = None
            # what is copied behind the last block is copied here, in the pass's own memory, which stands empty by now: beside it nothing is allocated for it, and it is in the piece's price
            if self.fixed is not None and self.drafter is not None:
                self.read_prompt(st, st.pos)
            if keeper is not None:
                keeper.piece(st, deepseek_v41_keep.over(req, st.pos))
            if self._bench is not None:
                self._bench.after(ids)
            off += n
        return rows

    # -- images
    def pad_input_ids(self, input_ids: List[int], mm_inputs: Any) -> List[int]:
        """Every token of an image carries that image's pad value, a number made of its content behind the vocabulary: the prefix tree tells two images apart, and the model knows its tokens by it."""
        from flliper.srt.managers.mm_utils import MultiModalityDataPaddingPatternMultimodalTokens

        return MultiModalityDataPaddingPatternMultimodalTokens().pad_input_tokens(input_ids, mm_inputs)

    def get_image_feature(self, items: Any) -> torch.Tensor:
        raise RuntimeError("DeepseekV41ForCausalLM: an image reached the forward without its rows -- no encoder is resident; the Form B vision lease (FLLIPER_FORMHP_VISION=lease) encodes an image before its request is "
                           "admitted")

    def _token_rows(self, ids: torch.Tensor, own: torch.Tensor, first: int, req: Any) -> torch.Tensor:
        """The rows [T, hidden] a prompt's tokens ``ids`` from ``first`` on go in with (``own`` = the same tokens on the host): the embedding's, and at the tokens of an image what its encoder has made of it, out of the
        host's RAM. An image token nobody has a row for is an error: no prompt goes on with zeros in its place."""
        image = own >= self.cfg.vocab
        n = int(image.sum())
        if not n:
            return self.trunk.embed[ids]
        x, end, done = self.trunk.embed[ids.clamp(max=self.cfg.vocab - 1)], first + int(own.shape[0]), 0
        for item in getattr(getattr(req, "multimodal_inputs", None), "mm_items", None) or ():
            rows, at = getattr(item, "precomputed_embeddings", None), 0
            for a, e in getattr(item, "offsets", None) or ():
                lo, hi, off, at = max(int(a), first), min(int(e) + 1, end), at, at + int(e) + 1 - int(a)
                if lo >= hi:
                    continue
                if not isinstance(rows, torch.Tensor) or rows.dim() != 2 or int(rows.shape[1]) != int(x.shape[1]) or int(rows.shape[0]) < off + hi - int(a):
                    self.get_image_feature([item])
                x[lo - first: hi - first] = rows[off + lo - int(a): off + hi - int(a)].to(x.device, x.dtype)
                done += hi - lo
        if done != n:
            raise RuntimeError(f"DeepseekV41ForCausalLM: {n} tokens of images among the prompt's tokens {first} .. {end - 1}, rows for {done} of them")
        return x

    def _state_for(self, slot: int, first: int, req: Any, keeper: Any, end: int) -> D.V41State:
        """The state at ``first`` of the request in this slot, whose tokens up to ``end`` are about to be read: the one that stands there, or the beginning of a new one."""
        end = max(end, deepseek_v41_keep.length(req))            # (wide pieces and the pipeline write ahead of the runtime: there is memory for all of the prompt before anybody begins)
        new, several = first == 0 or keeper is not None and not keeper.continues(req, self._states.get(slot), first), self.fixed is not None and self.fixed.talks > 1
        if several:
            if new:
                self.fixed.lies(None)                            # (whose prompt ended just now has its windows where this one's will lie)
                self.turn_to(keeper.talk_of(req) if keeper is not None else self._free_talk(slot))
            else:
                self.turn_to(self._states[slot].talk)
        if self.fixed is not None:
            self.fixed.reach(end)
        if new:
            self._round = None
            self._states.pop(slot, None)                         # (a beginning may fail: nobody goes on in what stood here before)
            self._states[slot] = keeper.begin(req, first) if keeper is not None else D.V41State.new(self.cfg) if self.fixed is None else self.fixed.state()
            if self.fixed is not None:
                self.fixed.fits(end)                             # (what the conversation before had behind it is in host RAM now)
        st = self._states.get(slot)
        if st is None or st.pos != first:
            raise RuntimeError(f"DeepseekV41ForCausalLM: request slot {slot} continues at position {first}, the state kept here is at "
                               f"{None if st is None else st.pos}")
        if self.fixed is not None and self.fixed.owner is st:
            self._end_round(st)
            self.fixed.leave()
        if several:
            self.fixed.lies(st)
        return st

    def _free_talk(self, slot: int) -> int:
        """The place of a new conversation where nobody keeps any (deepseek_v41_keep does): one no other request has."""
        taken = {st.talk for i, st in self._states.items() if i != slot and not st.gone}
        return next(k for k in range(self.fixed.talks) if k not in taken)

    # -- FORMHP-PD: the middle of a long prompt (deepseek_v41_pd)
    def _middle_store(self) -> Any:
        from flliper.srt import formhp_pd_home as H
        from flliper.srt import formhp_pd_form as form
        from flliper.srt.layers.moe import formhp_swap_direct as sd

        why, blocks, names = H.unfit(), range(max(self.cfg.kv_sources)), dict(sd._field_params())
        if why is not None:
            raise RuntimeError(why)
        #: of every layer: experts of the lower blocks may live in the upper ones' rows while a prompt goes through all cards
        self._own_rows = {l: form.arena(l, lambda f, l=l: getattr(self.tiers[l], names[f]).data, "mul1") for l in range(self.cfg.layers)}
        return H.home_store(self.home, self._own_rows.__getitem__, blocks)

    def _middle_help(self) -> Any:
        from flliper.srt import formhp_pd_home as H
        from flliper.srt.models.deepseek_v41_pd import MOST

        return H.helpers(self.middle.store, self.cfg.hidden, self.cfg.top_k, self.cfg.experts, max(self.cfg.kv_sources), MOST)

    def _middle_line(self) -> Any:
        """The host's lead of a pipeline over all cards (``formhp_pd_tools``)."""
        from flliper.srt import formhp_pd_tools as T
        from flliper.srt.models.deepseek_v41_kernels import streams
        from flliper.srt.models.deepseek_v41_pd import RING, WAVE
        from flliper.srt.models.deepseek_v41_stage import Home

        self.middle._open()                                  # (its store looks at every block once: a format whose rows differ from card to card has no pipeline)
        streams(self.home, wait=True)                        # (its kernels look at themselves once: here, not in the first piece's memory)
        return T.host_line(Home(self.text), T.kind_of(self.model_dir), self.home, self._own_rows.__getitem__, range(max(self.cfg.kv_sources)), RING, WAVE, checkpoint=self.model_dir,
                           rows=sorted(self._own_rows))

    def _middle_kernel(self) -> Any:
        from flliper.srt.formhp_pd_form import kernel

        k = kernel(self.home, self.cfg.hidden, self.cfg.inter)
        for block in self._own_rows.values():
            k.know(block)
        return k

    def _wide_pieces(self, first: int, slots: List[int], lens: List[int], whole: List[int], reqs: Sequence[Any]) -> int:
        """In front of a prompt's pass over ``lens`` tokens from ``first`` on: the wide pieces of its middle, on this card alone, until they have covered the pass (they may be ahead of it by then: a pass that
        finds its tokens computed has nothing to do). -> how many of the pass's tokens, its last ones, are left to it."""
        m, n = self.middle, sum(lens)
        if len(slots) != 1 or len(reqs) != 1 or self._bench is not None or not isinstance(getattr(reqs[0], "__dict__", None), dict):
            return n
        req, slot, end = reqs[0], slots[0], first + n
        keeper = self.keeper if self.keeper is not None and self.keeper.tree is not None else None
        st = self._states.get(slot)
        if m.req is not req or m.st is not st or st is None or st.pos < first:
            m.pass_begins(req, first, n)
            m.over()
            say, req.__dict__["ds41_pd_told"] = "ds41_pd_told" not in req.__dict__, True       # (once a prompt)
            if not m.next_piece(first, whole[0], say, n) and (m.lead is None or not m.lead.awaits(first, whole[0])):
                m.goes(req, "cards")
                return n
            tokens = deepseek_v41_keep.tokens_of(req)
            if len(tokens) != whole[0]:
                m.goes(req, "cards")
                return n
            st = self._state_for(slot, first, req, keeper, whole[0])
            m.req, m.st, m.tokens = req, st, tokens
            m.count["prompts"] += 1
        formhp_goes_on.begins()
        # asked in front of every pass that has something left to do: what kept the cards from it may be over
        at = st.pos
        instead = at < end and self._all_cards(st, req, keeper, whole[0])
        if st.pos > at:
            m.goes(req, "pieces")
        while st.pos < end:
            k = m.next_piece(st.pos, whole[0], say=instead, anyway=instead)
            if not k or not self._wide_piece(st, k, req, keeper, st.pos + k == whole[0]):
                break
        formhp_goes_on.over("a prompt's pieces")
        m.give_back()                                        # (some ms, against seconds a piece: the runtime decides on its next pass with the card's memory as it is, and the books hold no middle beside that pass)
        if st.pos < end:
            m.goes(req, "cards")
        return max(0, end - st.pos)

    def _upper_blocks(self, forward_batch: Any, st: D.V41State, req: Any) -> None:
        """The prompt's last rows, behind the lower blocks since the last wide piece, through the ones above with all cards: a prompt pass of its own over those rows. What is read of a prompt's end is read here."""
        m, keeper = self.middle, self.keeper if self.keeper is not None and self.keeper.tree is not None else None
        (own, shared), m.tail = m.tail, None
        t0, n = time.perf_counter(), int(own[0].shape[0])
        self.text.batch = types.SimpleNamespace(forward_mode=forward_batch.forward_mode, reqs=[req])
        try:
            with self._prompt_pass(forward_batch, n):
                row = self.text.rest(own, shared, st)
                if self.fixed is not None and self.drafter is not None:
                    self.read_prompt(st, st.pos)
                if keeper is not None:
                    keeper.piece(st, True)
                if row.is_cuda:
                    torch.cuda.current_stream(row.device).synchronize()              # (its time is the blocks', and nobody has anything else to do meanwhile)
        finally:
            self.text.batch = None
        m.row, took = row.clone(), time.perf_counter() - t0
        m.paces.took_end(took)
        logger.info("FORMHP-PD end: the last %d tokens through the upper blocks with all cards in %.2f s", n, took)

    def _all_cards(self, st: D.V41State, req: Any, keeper: Any, whole: int) -> bool:
        """The rest of the prompt through all cards, each of them computing blocks of its own (``deepseek_v41_pd.Lead``): as far as that goes. True = it was to go that way and something is left: that goes on in this card's
        own pieces."""
        from flliper.srt.model_executor.forward_batch_info import ForwardMode

        m = self.middle
        order = None if m.lead is None or m.lead.pictures(st.pos, m.tokens) else m.lead.order(st.pos, whole)
        if order is None:
            return False
        if st.ahead is None:
            st.ahead = req.__dict__.pop("ds41_ahead", None)

        rows = self._rows_of(order, st)

        def feed(p: Any) -> Tuple[Any, ...]:
            ids = torch.from_numpy(m.tokens[p.first: p.first + p.n])                          # (in RAM: the Engram rows are worked out there, and nobody waits for the card)
            table = self.trunk.embed
            embeds = lambda: table.on(ids, self.home) if callable(getattr(table, "on", None)) else table[ids.to(self.home, non_blocking=True)]                                  # noqa: E731
            if rows is not None:
                return ids, embeds, rows
            behind = order.pieces[p.piece + 1][1] if p.piece + 1 < len(order.pieces) else 0
            return ids, embeds, self._coming([req], p.first + p.n, behind) if behind else None

        def before(p: Any) -> None:
            if keeper is not None:
                keeper.before(st, m.tokens[p.first: p.first + p.n])

        def behind(p: Any) -> None:
            formhp_goes_on.piece(req.rid, st.pos, whole)
            if keeper is None:
                return
            keeper.moved(st)                                 # (whoever fails from here on, the blocks above among them, does not get the windows in front of the piece back: they are written over)
            if not p.tail:                                   # (of a prompt's end the upper blocks tell it)
                with m.own_memory():
                    keeper.piece(st, False)

        from flliper.srt.formhp_scheduler_hooks import asker_gone

        self.text.batch = types.SimpleNamespace(forward_mode=ForwardMode.EXTEND, reqs=[req])
        try:
            m.lead.run(order, st, feed, before, behind, lambda: asker_gone(req.rid))
        finally:
            self.text.batch = None
            if rows is not None:
                rows.close()
        return st.pos < whole and not asker_gone(req.rid)        # (nobody waits any more: the pass in hand ends by its own times, no wide piece is computed for it)

    def _rows_of(self, order: Any, st: D.V41State) -> Any:
        """Who reads the Engram rows of a whole prompt in the order the pipeline needs them (``deepseek_v41_rows.Rows``); None = there are none, or no native reader: piece by piece then."""
        from flliper.srt.models import deepseek_v41_rows as RO

        engram = self.text.engram
        if engram is None or not D.AHEAD or not all(t._open_bulk() for t in engram.table.values()):
            return None
        ahead, st.ahead = st.ahead, None
        return RO.Rows(engram, self.middle.tokens, order.pieces, RO.needs(order.plan.cut, len(order.pieces), engram.cfg.engram_layers, lag=int(order.plan.parts.get("lag", 0))), ahead)

    def _wide_piece(self, st: D.V41State, n: int, req: Any, keeper: Any, last: bool) -> bool:
        from flliper.srt.model_executor.forward_batch_info import ForwardMode

        m, at = self.middle, st.pos
        some = m.tokens[at: at + n]
        ids = torch.from_numpy(some).to(self.home)
        if keeper is not None:
            keeper.before(st, some)
        if st.ahead is None:
            st.ahead = req.__dict__.pop("ds41_ahead", None)
        self.text.batch = types.SimpleNamespace(forward_mode=ForwardMode.EXTEND, reqs=[req])
        try:
            if not m.run(ids, st, lambda: self._token_rows(ids, torch.from_numpy(some), at, req), coming=self._coming([req], at + n, n), last=last):
                return False
        finally:
            self.text.batch = None
        formhp_goes_on.piece(req.rid, st.pos, len(m.tokens))
        if keeper is not None:
            keeper.moved(st)
            if m.tail is None:                                   # (behind the last piece the blocks above are still to come: :meth:`_upper_blocks`)
                with m.own_memory():
                    keeper.piece(st, False)
        return True

    @staticmethod
    def _no_pass() -> None:
        """The pass the runtime has booked room for is not run: its booking ends as if it had been."""
        from flliper.srt import formhp_pfpool

        formhp_pfpool._ledger_pass_end()
        formhp_pfpool._seat_bell()

    @staticmethod
    def _coming(req: Sequence[Any], end: int, n: int) -> Optional[torch.Tensor]:
        """The prompt's tokens behind position ``end``, as many as this piece has: the next one is as wide as a rule, or the rest. None = none, or nobody says."""
        ids = deepseek_v41_keep.ids_of(req[0]) if req and D.AHEAD else None
        more = [] if ids is None else list(ids[end: end + n])
        if len(more) < D.BULK_TOKENS:
            return None
        req[0].ds41_read_from = end                              # (the piece that begins there has its rows under way)
        return torch.tensor(more, dtype=torch.int64)

    def pass_comes(self, reqs: Sequence[Any]) -> None:
        """A prompt pass over the next pieces of ``reqs`` is built (``formhp_scheduler_hooks.handback_pre_run``). In front of a prompt's first piece 470 ms lie between here and block 1, the lent expert places go back
        meanwhile; then the pass stood there for 350 to 630 ms more, until the Engram rows had come. They are asked for now, unless the piece before did it. A wide piece goes on beyond the pass, and so
        does the reading: all its rows for block 1 come before any for the later block, which has seconds to spare. (The pass had 15 404 of a piece's 33 658 tokens; the others' rows for block 1 stood behind these ones' for both.)"""
        table, m = None if self.text is None else self.text.engram, getattr(self, "middle", None)
        for r in reqs if table is not None and D.AHEAD else ():
            part, ids = getattr(r, "extend_range", None), deepseek_v41_keep.ids_of(r)
            if part is not None and m is not None and m.req is r and m.st is not None and part.start < m.st.pos:
                continue                                         # (the wide pieces are past this pass's beginning and have asked for what comes behind them: a second reading would stand in front of theirs)
            if part is None or ids is None or part.end - part.start < D.BULK_TOKENS or getattr(r, "ds41_read_from", None) == part.start:
                continue
            end = max(part.end, 0 if m is None else m.reach(part.start, len(ids)))
            r.ds41_ahead = D.Ahead.of(table, torch.tensor(list(ids[part.start: end]), dtype=torch.int64), table.behind(ids, part.start))

    def pass_ready(self, reqs: Sequence[Any]) -> None:
        """The scheduler's last step in front of a pass over ``reqs``, () = in front of anything else (``formhp_scheduler_hooks.handback_pre_run``): no round is in flight. A prompt that goes through all cards has the exchange
        of experts come to rest here, whatever else is computed has it go on. (Where a prompt is computed on a thread of its own the scheduler goes on asking meanwhile, ``formhp_pdconc`` with FLLIPER_FORMHP_PREFILL_FIRST=0: the
        exchange is the prompt's until it is through.)"""
        m = getattr(self, "middle", None)
        lead, r = None if m is None else m.lead, reqs[0] if len(reqs) == 1 else None
        if lead is None or lead.runs:
            return
        part, whole = getattr(r, "extend_range", None), deepseek_v41_keep.length(r)          # (with what it has said already, if its answer had to wait)
        if part is None or not whole or self._bench is not None:
            return lead.let_go()
        at = max(int(part.start), m.st.pos if m.req is r and m.st is not None else 0)
        if at >= int(part.end):                                  # (this card's own pieces are past the pass: it computes nothing, and the next one asks)
            return
        m.passed(r, int(part.start))
        lead.comes(at, whole, deepseek_v41_keep.tokens_of(r) if getattr(r, "multimodal_inputs", None) is not None else None, int(part.end) - int(part.start), r)

    @staticmethod
    @contextlib.contextmanager
    def _prompt_pass(forward_batch: Any, n: int):
        """The runtime's scopes around a prompt pass (as ``mistral_large_5._formb_pass_scope``): a wide one runs in a memory pool of its own that goes back whole --
        left in the general cache, 2.8 GiB of it stood empty through the decode where experts could live --, and its measured size prices the next one."""
        from flliper.srt import formhp_pfpool
        from flliper.srt.layers.moe.expert_offload import eager_pool_sync_scope
        from flliper.srt.models.mistral_large_5 import _formb_extend_pass

        if not _formb_extend_pass(forward_batch):
            yield False
            return
        with formhp_pfpool.pass_scope(int(n), True) as pooled, eager_pool_sync_scope():
            yield pooled


EntryClass = DeepseekV41ForCausalLM
