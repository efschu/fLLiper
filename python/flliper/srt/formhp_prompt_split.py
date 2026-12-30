# SPDX-License-Identifier: Apache-2.0
"""formhp-promptsplit-1104 (W2-1): the PRICE of Basalt's prompt-time layer split for Form B, as a would-cost line per prefill episode.

Prior art, ported (MIT, Basalt v0.2.1 snapshot): ``src/program/multi_gpu_plan.cpp`` 103-349 -- ``ps_link_table``, ``ps_stage``,
``ps_pipeline``, ``price_prompt_split``, ``prompt_split_order``, ``prompt_split_windows``, ``prompt_split_draft_room``,
``prompt_one_card_chunks``, ``prompt_chunk_list`` -- and the per-part pricing of ``src/program/generate/prompt_split.cpp`` 71-176 (the
4096-row floor, chunks the main card would read, a tier card's region in its last slots). Basalt's docs: docs/configuration/gpus.md
"Long prompts across the cards". The split: the main card reads layers [0, b1) of each chunk and hands it on, tier card 1 reads
[b1, b2) meanwhile, ... the last one ends at the last layer; the main card keeps the LAST chunk and reads its later layers itself once
the stages' state is back. Priced per part over every stage count and every set of cuts; it runs only when >= 5 % cheaper.

What is ours (each named where it is used):

* COSTS FROM OUR MEASUREMENT LINES, not Basalt's bandwidth formula (``u = 1.69 us x 1792 / mem_gbps`` per token-layer). That formula
  makes a 3080 2.5x slower than the 5090; measured it is 4.0x on BF16 GEMMs (51 vs 204-232 TFLOPS, card probe evidence-631) and 3.83x
  on Marlin W4A16 (55.4 vs 212.4, planner/nvfp4_lane_record.py), and our 5090 stage is bound by the host's
  thread). Per card and layer of a T-row chunk (:func:`measured_cards`):
  dense ``a + x b T`` (FORMHP-PFBAL dense fit of the host, ``PfBal.dense_a/b``; a 3080 has no dense measurement -- ``x`` =
  ``FLLIPER_FORMHP_PROMPT_SPLIT_PEER_DENSE_X``, default 4.0 from the BF16 probe, named DERIVED on the line), residents ``res T``
  (board ST_RES, ms per token-layer), every expert the card does not hold ``pe + issue + cet T`` (board ST_CONV + ST_STALL, the host
  thread's FORMHP-COLDISSUE issue cost ``HostSide.issue_pe``, board ST_CET per expert-row), and its link from the board's ST_H2D
  (measured ms per expert blob while every card streams = the rate under the shared uplink).
* "today" is the MEASURED wide-pass line of the episode's own boot (``formhp_chunk_fit.wide_pass_line``: a + b rows per pass, all
  three cards as they run today) over the episode's real passes -- Basalt prices "the main card alone" with its own formula; Form B
  today is not the main card alone (the 3080s compute their cold share), so its measured line is the honest reference.
* the hand-off of a chunk between stages goes P2P / BAR1 over the switch (``PsCard.hand_gbps``, the measured 20.45 GB/s of
  FLLIPER_FORMHP_PFBAL_P2P_GBPS), ONE copy, not through the host uplink (Basalt's StagedCopy is D2H + H2D, both on the card's link).
* a stage's room is lent from the 3080's slots of the layers OUTSIDE its stage first (those residents are idle during the episode);
  only an overflow evicts residents of its own layers (they stream then). A region larger than the lendable slots (Basalt's plan_lend
  ceiling, 85 %) cannot take that range (inf). The split's chunk is the widest that every stage's room holds (``split_chunks`` may be
  narrower than today's chunks -- PsPart keeps both lists, as Basalt's does).
* a stage's slots go back after its last chunk (``PsCard.giveback_ms``): the episode ends no sooner than every give-back (Basalt
  overlaps it with the main card's last chunk and does not price it; 0 keeps Basalt's price).

Runtime: ``FLLIPER_FORMHP_PROMPT_SPLIT`` = ``price`` (default: one ``FORMHP-PROMPT-SPLIT would_cost`` line per long-rest episode,
nothing executes differently), ``on`` (the same line plus the decision; the stage runner is not built yet -- W2-2 -- so a split
decision is named and the part is read as today), ``off``. The line is computed OFF the scheduler thread (one worker thread; the
search is numpy-vectorised over all cuts of a stage count, a few ms) from a snapshot taken at the episode end.

formhp-pf2b-1107 (plan 5k "PF2b", user principle: different tokens are independent, only a token's way through the layers is dependent):
the OWNERS variant (:func:`price_owners`, bottom of this file) prices the same episode with TOKENS GOING TO THE EXPERT OWNERS instead of
expert weights streaming to the stage card -- every card computes its OWN experts for every micro-batch (the exchange of Form B), the
dense layers are cut over the dense-capable cards (5090 / 3080 A / 3080 B; the V100 have no BF16 and hold no dense stage) and the
micro-batches (chunk 4096) run through them as a pipeline. Nothing is streamed, no slot is lent for experts. It is a PRICE (like the
rest of this module): the stage runner (dense weights on the 3080, a split forward) is not built; the line names the shares and the
bound, ``FEATURE-EFFECT pf2b-owners-price`` books the priced tok/s per pass size against the Soll.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import itertools
import logging
import math
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

MARK = "FORMHP-PROMPT-SPLIT"

# ---------------------------------------------------------------------------------------------------------------------
# Basalt's constants (multi_gpu_plan.cpp 103-117). Only ``KPS_MARGIN``, ``KPS_MAX_STAGES`` and the 4096 floor are used by OUR price;
# the rest is Basalt's bandwidth cost (``basalt_card``), kept for the port's fidelity tests and as the named mutant of the analysis.
# ---------------------------------------------------------------------------------------------------------------------
KPS_US_LAYER = 1.69        # us per token and layer at the start of the context, at KPS_REF_GBPS
KPS_REF_GBPS = 1792.0
KPS_GROWTH = 2.5e-6        # per cell of context before the token
KPS_US_TOKEN = 7.1         # us per token on the card that embeds it
KPS_LINK_EFF = 0.85        # the share of the probed link a chunk's expert stream gets
KPS_PLE_US_TOKEN = 46.0    # Basalt: the first chunk's wait for its n-gram rows, per token (ours: 0, no such wait)
KPS_DRAFT_US_ROW = 2.5     # Basalt: the draft layer's K/V of a row read back from the tier card
KPS_MARGIN = 0.95          # the split reads a part only when it is at least 5 % cheaper
KPS_MAX_STAGES = 8         # the most stages a split is priced with, the main card's included
SPLIT_MIN_CHUNK = 4096     # generate/prompt_split.cpp 125-129: chunks below it stay on the main card
GRID = 256                 # Basalt's chunk grid

MIB = 1 << 20


# ---------------------------------------------------------------------------------------------------------------------
# the data (multi_gpu_plan.hpp 59-93)
# ---------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class PsCard:
    """One card's side of a prompt read.

    ``compute(T, pos)`` -> float64 [L + 1, L + 1]: ms of layers [l0, l1) of a T-row chunk whose middle sits at ``pos`` (np.inf = this
    card cannot read that range). ``embed_ms(T, pos)``: the per-chunk part of the card that embeds the tokens (Basalt kPsUsToken).
    ``stream_bytes`` float64 [L + 1, L + 1]: the bytes a chunk streams to the card for layers [l0, l1) (np.inf = impossible).
    ``pos_dependent``: False = ``compute`` ignores ``pos`` (cached per T)."""

    name: str
    compute: Callable[[int, float], np.ndarray]
    stream_bytes: np.ndarray
    link_gbps: float = 0.0
    link_eff: float = KPS_LINK_EFF
    embed_ms: Callable[[int, float], float] = lambda T, pos: 0.0
    setup_ms: float = 0.0
    layer_lo: int = 0
    layer_hi: int = 0
    #: ours: > 0 = hand-offs as ONE P2P / BAR1 copy at this rate over the switch (not on the uplink); 0 = Basalt (its link, twice)
    hand_gbps: float = 0.0
    #: ours: ms after its last chunk until its slots are back (0 = Basalt: overlapped, not priced)
    giveback_ms: float = 0.0
    pos_dependent: bool = True
    _cache: Dict[Any, np.ndarray] = dataclasses.field(default_factory=dict, repr=False)

    def table(self, T: int, pos: float) -> np.ndarray:
        key = (int(T), float(pos)) if self.pos_dependent else int(T)
        t = self._cache.get(key)
        if t is None:
            t = np.asarray(self.compute(int(T), float(pos)), dtype=np.float64)
            if len(self._cache) > 256:
                self._cache.clear()
            self._cache[key] = t
        return t


@dataclasses.dataclass
class PsPart:
    """A part of a prompt and how each way reads it."""

    cell0: int = 0
    tier_chunks: List[int] = dataclasses.field(default_factory=list)
    split_chunks: List[int] = dataclasses.field(default_factory=list)
    row_bytes: int = 0
    draft_rows: int = 0
    host_gbps: float = 0.0
    #: ours: today's ms per tier chunk MEASURED (the wide-pass line); None = Basalt's price of the main card alone
    tier_ms_measured: Optional[List[float]] = None
    first_chunk_us_token: float = KPS_PLE_US_TOKEN
    draft_us_row: float = KPS_DRAFT_US_ROW


@dataclasses.dataclass
class PsPrice:
    tier_ms: float = 0.0
    split_ms: float = 0.0
    stages: int = 0
    cuts: List[int] = dataclasses.field(default_factory=list)
    stage_ms: List[float] = dataclasses.field(default_factory=list)
    stage_cuts: List[List[int]] = dataclasses.field(default_factory=list)
    split: bool = False

    def lb(self) -> int:
        return self.cuts[0] if self.cuts else 0


# ---------------------------------------------------------------------------------------------------------------------
# the port (multi_gpu_plan.cpp 134-285)
# ---------------------------------------------------------------------------------------------------------------------
def link_ms(c: PsCard, nbytes: Any) -> Any:
    """``ps_link_ms``: bytes over a card's link, ms (0 without a link)."""
    if c.link_gbps <= 0:
        return 0.0 * nbytes
    return nbytes / (c.link_eff * c.link_gbps * 1e9) * 1000.0


def link_table(c: PsCard) -> np.ndarray:
    """``ps_link_table``: [l0, l1] -> the card's expert stream of layers [l0, l1) per chunk, ms."""
    return link_ms(c, np.asarray(c.stream_bytes, dtype=np.float64))


def host_ms(part: PsPart, c: PsCard, nbytes: Any) -> Any:
    """``ps_pipeline``'s host_ms: a card's bytes over the host's bandwidth to every card at once (0: no limit, or a card without a
    link -- Basalt converts the card's link ms back, which is 0 there)."""
    if part.host_gbps <= 0 or c.link_gbps <= 0:
        return 0.0 * nbytes
    return nbytes / (part.host_gbps * 1e9) * 1000.0


def send_ms(c: PsCard, nbytes: float) -> float:
    """ours: the sender's side of a hand-off -- one P2P copy at ``hand_gbps``, else Basalt's copy over its link."""
    return nbytes / (c.hand_gbps * 1e9) * 1000.0 if c.hand_gbps > 0 else float(link_ms(c, nbytes))


def recv_ms(c: PsCard, nbytes: float) -> float:
    """ours: the receiver's side -- nothing more after a P2P copy, else Basalt's second copy over its link."""
    return 0.0 if c.hand_gbps > 0 else float(link_ms(c, nbytes))


def ps_stage(c: PsCard, T: int, pos: float, l0: Any, l1: Any, embeds: bool, link: np.ndarray) -> Any:
    """``ps_stage``: one stage's chunk of T rows around ``pos`` over layers [l0, l1), ms = max(compute, its stream)."""
    comp = c.table(T, pos)[l0, l1] + (c.embed_ms(T, pos) if embeds else 0.0)
    return np.maximum(comp, link[l0, l1])


def ps_pipeline(m: PsCard, st: Sequence[PsCard], links: Sequence[np.ndarray], main_link: np.ndarray, cuts: np.ndarray, part: PsPart,
                layers: int) -> np.ndarray:
    """``ps_pipeline``, vectorised over cut sets: ``cuts`` int [n, ns] (row = one set; stage k reads [cuts[k - 1], cuts[k] or
    ``layers``)), returns ms [n]. The same operations in the same order as Basalt's scalar loop; :func:`ps_pipeline_scalar` is the
    line-by-line port the tests compare it with."""
    cuts = np.asarray(cuts, dtype=np.int64)
    if cuts.ndim == 1:
        cuts = cuts[None, :]
    n_sets = cuts.shape[0]
    ns = len(st)
    full = np.full(n_sets, layers, dtype=np.int64)
    l1s = [cuts[:, k + 1] if k + 1 < ns else full for k in range(ns)]
    free_at = [np.zeros(n_sets) for _ in range(KPS_MAX_STAGES)]
    last_done = [np.zeros(n_sets) for _ in range(ns)]
    t = np.zeros(n_sets)
    for k in range(ns):
        t = np.maximum(t, st[k].setup_ms)
    host_free = np.zeros(n_sets)
    at = int(part.cell0)
    n = len(part.split_chunks)
    for i, T in enumerate(part.split_chunks):
        T = int(T)
        pos = float(at) + 0.5 * float(T)
        a = ps_stage(m, T, pos, 0, cuts[:, 0], True, main_link) + (part.first_chunk_us_token * T / 1000.0 if i == 0 else 0.0)
        hand = float(T) * float(part.row_bytes)
        t = np.maximum(t, host_free)
        if i + 1 < n and part.host_gbps > 0:
            shared = host_ms(part, m, m.stream_bytes[0, cuts[:, 0]])
            for k in range(ns):
                shared = shared + host_ms(part, st[k], st[k].stream_bytes[cuts[:, k], l1s[k]]) + (
                    0.0 if st[k].hand_gbps > 0 else host_ms(part, st[k], hand))
            host_free = t + shared
        if i + 1 < n:
            launch = np.maximum(t + a + send_ms(m, hand), free_at[0])
            t = launch
            for k in range(ns):
                done = launch + recv_ms(st[k], hand) + ps_stage(st[k], T, pos, cuts[:, k], l1s[k], False, links[k])
                last_done[k] = done
                if k + 1 < ns:
                    launch = np.maximum(done + send_ms(st[k], hand), free_at[k + 1])
                    free_at[k] = launch
                else:
                    free_at[k] = done
        else:
            t = (np.maximum(t + a, free_at[ns - 1]) + part.draft_rows * part.draft_us_row / 1000.0
                 + ps_stage(m, T, pos, cuts[:, 0], full, False, main_link))
        at += T
    for k in range(ns):  # ours: every stage's slots back (giveback 0 = Basalt: no later than the main card's end)
        if st[k].giveback_ms > 0:
            t = np.maximum(t, last_done[k] + st[k].giveback_ms)
    return t


def ps_pipeline_scalar(m: PsCard, st: Sequence[PsCard], links: Sequence[np.ndarray], main_link: np.ndarray, cuts: Sequence[int],
                       part: PsPart, layers: int) -> float:
    """Line-by-line port of Basalt's scalar ``ps_pipeline`` (plus our hand-off / give-back extensions), for the tests."""
    ns = len(st)
    free_at = [0.0] * KPS_MAX_STAGES
    last_done = [0.0] * ns
    t = 0.0
    for k in range(ns):
        t = max(t, st[k].setup_ms)
    host_free = 0.0
    at = int(part.cell0)
    n = len(part.split_chunks)
    for i, T in enumerate(part.split_chunks):
        T = int(T)
        pos = float(at) + 0.5 * float(T)
        a = float(ps_stage(m, T, pos, 0, cuts[0], True, main_link)) + (part.first_chunk_us_token * T / 1000.0 if i == 0 else 0.0)
        hand = float(T) * float(part.row_bytes)
        t = max(t, host_free)
        if i + 1 < n and part.host_gbps > 0:
            shared = float(host_ms(part, m, m.stream_bytes[0, cuts[0]]))
            for k in range(ns):
                l1 = cuts[k + 1] if k + 1 < ns else layers
                shared += float(host_ms(part, st[k], st[k].stream_bytes[cuts[k], l1])) + (
                    0.0 if st[k].hand_gbps > 0 else float(host_ms(part, st[k], hand)))
            host_free = t + shared
        if i + 1 < n:
            launch = max(t + a + send_ms(m, hand), free_at[0])
            t = launch
            for k in range(ns):
                l1 = cuts[k + 1] if k + 1 < ns else layers
                done = launch + recv_ms(st[k], hand) + float(ps_stage(st[k], T, pos, cuts[k], l1, False, links[k]))
                last_done[k] = done
                if k + 1 < ns:
                    launch = max(done + send_ms(st[k], hand), free_at[k + 1])
                    free_at[k] = launch
                else:
                    free_at[k] = done
        else:
            t = max(t + a, free_at[ns - 1]) + part.draft_rows * part.draft_us_row / 1000.0 + float(
                ps_stage(m, T, pos, cuts[0], layers, False, main_link))
        at += T
    for k in range(ns):
        if st[k].giveback_ms > 0:
            t = max(t, last_done[k] + st[k].giveback_ms)
    return t


def _cut_sets(s: int, st: Sequence[PsCard], layers: int) -> List[Tuple[int, ...]]:
    """Every cut set of ``s`` stages in Basalt's recursion order (lexicographic): cut k = stage k + 1's first layer, after cut k - 1
    and before both cards' ends."""
    def lo_of(k: int) -> int:
        return max(2, int(st[k].layer_lo))

    def hi_of(k: int) -> int:
        return min(int(st[k].layer_hi), layers) if int(st[k].layer_hi) > 0 else layers

    out: List[Tuple[int, ...]] = []
    cuts = [0] * (s - 1)

    def rec(k: int) -> None:
        if k == s - 1:
            out.append(tuple(cuts))
            return
        frm = max(lo_of(k), cuts[k - 1] + 1 if k > 0 else 2)
        to = min(hi_of(k - 1) if k > 0 else layers - 1, layers - (s - 1 - k))
        for c in range(frm, to + 1):
            cuts[k] = c
            rec(k + 1)

    rec(0)
    return out


def price_prompt_split(main_tier: PsCard, main_split: PsCard, peers: Sequence[PsCard], part: PsPart, max_stages: int,
                       layers: int) -> PsPrice:
    """``price_prompt_split``: both prices of ``part``. A split over s stages runs stage k (1 .. s - 1) on peers[s - 1 - k], so
    peers[0] always reads the last layers; the cheapest wins, fewer stages on a tie; ``split`` = at least 5 % below today."""
    p = PsPrice()
    if part.tier_ms_measured is not None:  # ours: today as measured
        p.tier_ms = float(sum(float(x) for x in part.tier_ms_measured))
    else:
        tier_link = link_table(main_tier)
        at = int(part.cell0)
        for i, T in enumerate(part.tier_chunks):
            T = int(T)
            p.tier_ms += float(ps_stage(main_tier, T, float(at) + 0.5 * float(T), 0, layers, True, tier_link)) + (
                part.first_chunk_us_token * T / 1000.0 if i == 0 else 0.0)
            at += T
    s_max = min(int(max_stages), len(peers) + 1, KPS_MAX_STAGES)
    p.stage_ms = [0.0] * max(s_max + 1, 0)
    p.stage_cuts = [[] for _ in p.stage_ms]
    if len(part.split_chunks) < 2 or s_max < 2:
        return p
    main_link = link_table(main_split)
    peer_link = [link_table(c) for c in peers]
    for s in range(2, s_max + 1):
        st = [peers[s - 1 - k] for k in range(1, s)]
        links = [peer_link[s - 1 - k] for k in range(1, s)]
        last = st[s - 2]
        if (min(int(last.layer_hi), layers) if int(last.layer_hi) > 0 else layers) < layers:
            continue  # the last stage ends at the last layer
        sets = _cut_sets(s, st, layers)
        if not sets:
            continue
        ms = ps_pipeline(main_split, st, links, main_link, np.array(sets, dtype=np.int64), part, layers)
        j = int(np.argmin(ms))  # the first minimum = Basalt's ``!found || t < best`` over the same order
        best = float(ms[j])
        p.stage_ms[s] = best
        p.stage_cuts[s] = list(sets[j])
        if p.stages == 0 or best < p.split_ms:
            p.split_ms = best
            p.stages = s
            p.cuts = list(sets[j])
    p.split = p.stages > 0 and p.split_ms < KPS_MARGIN * p.tier_ms
    return p


def prompt_split_order(rate: Sequence[float]) -> List[int]:
    """``prompt_split_order``: the order tier cards join (peers[0] first = reads the last layers): the higher rate first, the given order
    between equals. Basalt passes memory bandwidth; ours passes 1 / the card's measured ms of a reference stage."""
    return sorted(range(len(rate)), key=lambda i: -float(rate[i]))


def prompt_split_windows(ref: PsPrice, n_peers: int, margin: int, layers: int) -> List[Tuple[int, int]]:
    """``prompt_split_windows``: per card in join order the layers its stage weights must hold for every stage count worth it, widened by
    ``margin``; (0, 0) for a card none of them uses."""
    w = [(0, 0)] * n_peers
    for s in range(2, len(ref.stage_ms)):
        if ref.stage_ms[s] <= 0 or not (ref.stage_ms[s] < KPS_MARGIN * ref.tier_ms) or len(ref.stage_cuts[s]) + 1 != s:
            continue
        c = ref.stage_cuts[s]
        for k in range(1, s):
            if s - 1 - k >= n_peers:
                continue
            lo = max(2, c[k - 1] - margin)
            hi = min(layers, c[k] + margin) if k + 1 < s else layers
            x = w[s - 1 - k]
            w[s - 1 - k] = (lo, hi) if x[1] == 0 else (min(x[0], lo), max(x[1], hi))
    return w


def prompt_split_draft_room(chunks: Sequence[int], chunk: int, hand_rows: int) -> int:
    """``prompt_split_draft_room``: rows of the last card's output the hand-off buffers hold for the draft layer before the kept chunk."""
    room = 2 * max(0, int(hand_rows) - int(chunk))
    i0 = len(chunks) - 3 if len(chunks) >= 3 else 0
    for i in range(i0, len(chunks) - 1):
        room += int(chunks[i])
    return room


def _grid_chunk(tokens: int, cap: int) -> int:
    if tokens <= 0 or cap <= 0:
        return 0
    return min(int(cap), (int(tokens) + GRID - 1) // GRID * GRID)


def prompt_one_card_chunks(tokens: int, cap: int, head_ok: bool = False, head_chunk: int = 0) -> Tuple[int, int]:
    """``prompt_one_card_chunks``: equal chunks on the 256 grid for the fewest chunks of at most ``cap`` (+ an optional head chunk)."""
    want = _grid_chunk(tokens, cap)
    if want > 0 and tokens > cap:
        parts = (tokens + cap - 1) // cap
        want = _grid_chunk((tokens + parts - 1) // parts, cap)
    head = 0
    if head_ok and tokens > cap and tokens >= 2 * head_chunk and cap > head_chunk:
        rem = tokens - head_chunk
        parts = (rem + cap - 1) // cap
        want = _grid_chunk((rem + parts - 1) // parts, cap)
        head = head_chunk
    if head >= want:
        head = 0
    return want, head


def prompt_chunk_list(tokens: int, chunk: int, head: int = 0) -> List[int]:
    """``prompt_chunk_list``."""
    v: List[int] = []
    first = min(head, chunk) if (tokens > chunk and head > 0) else chunk
    at = 0
    while chunk > 0 and at < tokens:
        T = min(first if at == 0 else chunk, tokens - at)
        v.append(int(T))
        at += T
    return v


# ---------------------------------------------------------------------------------------------------------------------
# Basalt's own card (bandwidth cost): the port's fidelity and the analysis' named mutant ("Bandbreitenmass")
# ---------------------------------------------------------------------------------------------------------------------
def range_sum_table(per_layer: np.ndarray) -> np.ndarray:
    """[l0, l1] -> sum(per_layer[l0:l1]) (0 for l1 <= l0)."""
    v = np.asarray(per_layer, dtype=np.float64)
    pre = np.concatenate([[0.0], np.cumsum(v)])
    return np.triu(pre[None, :] - pre[:, None])


def basalt_card(name: str, mem_gbps: float, link_gbps: float, stream_bytes_per_layer: Sequence[float], *, main_mem_gbps: float = 0.0,
                setup_ms: float = 0.0, layer_lo: int = 0, layer_hi: int = 0) -> PsCard:
    """A card priced exactly as Basalt prices it (``ps_bw``, ``ps_stage``): u = 1.69 us x 1792 / bandwidth x (1 + 2.5e-6 pos)."""
    L = len(stream_bytes_per_layer)
    bw = mem_gbps if mem_gbps > 0 else (main_mem_gbps if main_mem_gbps > 0 else KPS_REF_GBPS)
    scale = KPS_REF_GBPS / bw
    nl = np.arange(L + 1, dtype=np.float64)
    nlayers = np.maximum(nl[None, :] - nl[:, None], 0.0)

    def compute(T: int, pos: float) -> np.ndarray:
        # (l1 - l0) x kPsUsLayer x scale x (1 + kPsGrowth x pos) per token, x T / 1000 (Basalt's operation order)
        return float(T) * (nlayers * KPS_US_LAYER * scale * (1.0 + KPS_GROWTH * pos)) / 1000.0

    def embed(T: int, pos: float) -> float:
        return float(T) * (KPS_US_TOKEN * scale) / 1000.0

    return PsCard(name=name, compute=compute, stream_bytes=range_sum_table(np.asarray(stream_bytes_per_layer, dtype=np.float64)),
                  link_gbps=float(link_gbps), link_eff=KPS_LINK_EFF, embed_ms=embed, setup_ms=float(setup_ms), layer_lo=int(layer_lo),
                  layer_hi=int(layer_hi), pos_dependent=True)


# ---------------------------------------------------------------------------------------------------------------------
# ours: the cards from the measurement lines
# ---------------------------------------------------------------------------------------------------------------------
#: the hand-off row of a chunk between two stages: the HC streams (hc 4 x hidden 2560, BF16; formhp_plan geometry defaults)
HAND_ROW_BYTES_DEFAULT = 4 * 2560 * 2
#: the drafter's window (DFLASH window pool W = 2048): the rows of the prompt's last cells it reads
DRAFT_WINDOW_DEFAULT = 2048
#: Basalt's plan_lend ceiling (formhp_chunk_fit.room_ceiling_bytes: 85 % of the arena) -- the most of a 3080's slots a stage may borrow
LEND_CEILING_FRAC = 0.85
#: the link model's efficiency on the shared x16 Gen4 uplink (formhp_cold_stream.UPLINK_GBPS_DEFAULT: 31.5 raw x 0.80 = 25.2)
UPLINK_EFF = 0.80
#: Basalt's setup: weights image over the link + 10 ms (generate/prompt_split.cpp 167)
SETUP_FIXED_MS = 10.0


@dataclasses.dataclass
class Rates:
    """A snapshot of the measured rates (taken on the scheduler thread at the episode end, priced on the worker). Per card index
    0 = host (5090), 1 / 2 = peer1 / peer2 (3080). ``src`` names every input's source for the line (G = a measurement of this boot,
    S = seed, D = derived)."""

    layers: int
    experts: int
    blob_bytes: float
    residents: np.ndarray             # int [3, L]: experts each card holds per layer (tier map)
    slots: List[int]                  # expert-layer slots per card (all layers)
    res_ms_tl: List[float]            # ST_RES: ms per token-layer of the card's residents
    cet_ms: List[float]               # ST_CET: ms per streamed expert x chunk row
    pe_ms: List[float]                # ST_CONV + ST_STALL: ms per streamed expert
    h2d_ms_pe: List[float]            # ST_H2D: ms per streamed expert blob on the card's copy stream
    issue_pe_ms: float                # HostSide.issue_pe: host-thread ms per streamed expert (FORMHP-COLDISSUE)
    dense_a: float                    # PfBal dense fit: ms per layer fixed
    dense_b: float                    # ... ms per layer per row
    peer_dense_x: float = 4.0
    dense_layer_bytes: float = 146.0 * MIB
    stage_mib_per_row: float = 1.1
    host_gbps: float = 31.5 * UPLINK_EFF
    p2p_gbps: float = 20.45
    hand_row_bytes: int = HAND_ROW_BYTES_DEFAULT
    draft_window: int = DRAFT_WINDOW_DEFAULT
    growth: float = 0.0
    #: full-attention (QSA) layers: every ``attn_every``-th (layer + 1) -- the NF P cut pin 29/11/8 layers with 7/3/2 attention layers
    #: (pdflip/form.py p_cut_pin) is exactly every 4th
    attn_every: int = 4
    #: ms of ONE full-attention layer per 16k-row prefix chunk on the QSA rows path: 3080 428-435, 5090 57 (x162 ATTN-TIMING-PREFILL,
    #: qsa/sparse_attn.py H58 note: the sm86 build spills, 7.5x; the prefix-free kernel is 3.3x) -- a 3080 stage's attention layers
    #: are priced from these, not from the dense ratio
    peer_attn_ms_16k: float = 430.0
    host_attn_ms_16k: float = 57.0
    #: formhp-pf2b-1107: experts per token the router picks (the owners price: a card receives a row when ANY of them is its own)
    topk: int = 8
    src: Dict[str, str] = dataclasses.field(default_factory=dict)

    def attn_mask(self) -> np.ndarray:
        e = max(1, int(self.attn_every))
        return np.array([(l + 1) % e == 0 for l in range(int(self.layers))], dtype=np.float64)

    def link_gbps(self, c: int) -> float:
        h = float(self.h2d_ms_pe[c])
        return float(self.blob_bytes) / (h * 1e6) if h > 0 and self.blob_bytes > 0 else 0.0


def _cold_counts(r: Rates, c: int) -> np.ndarray:
    return np.maximum(0, int(r.experts) - np.asarray(r.residents[c], dtype=np.int64)).astype(np.float64)


def stage_region_bytes(r: Rates, n_layers: int, T: int) -> float:
    """The bytes a stage of ``n_layers`` layers takes from its card's slots for chunks of T rows: its weights image, the chunk's
    transients (``stage_mib_per_row``: 1.1 MiB/row today, 0.3 after P-b, analysis sec. 3.3) and the two hand-off buffers."""
    return float(n_layers) * r.dense_layer_bytes + float(T) * r.stage_mib_per_row * MIB + 2.0 * float(T) * float(r.hand_row_bytes)


def _peer_tables(r: Rates, c: int, T: int) -> Tuple[np.ndarray, np.ndarray]:
    """[l0, l1] -> (streamed experts, extra evicted experts) of a stage on peer ``c`` reading layers [l0, l1) in T-row chunks.
    The region comes from the slots of the layers OUTSIDE the stage first; an overflow evicts residents of its own layers (they stream
    then); beyond the lend ceiling the range is impossible (inf)."""
    L = r.layers
    res = np.asarray(r.residents[c], dtype=np.float64)
    cold = _cold_counts(r, c)
    res_rng = range_sum_table(res)
    cold_rng = range_sum_table(cold)
    res_all = float(res.sum())
    nl = np.arange(L + 1, dtype=np.float64)
    nlayers = np.maximum(nl[None, :] - nl[:, None], 0.0)
    region = nlayers * r.dense_layer_bytes + float(T) * r.stage_mib_per_row * MIB + 2.0 * float(T) * float(r.hand_row_bytes)
    blob = max(1.0, float(r.blob_bytes))
    free_slots = max(0.0, float(r.slots[c]) - res_all)  # unused slots (none in a full tier)
    outside = (res_all - res_rng + free_slots) * blob
    over = np.maximum(0.0, region - outside)
    evict = np.minimum(res_rng, np.ceil(over / blob))
    ceiling = LEND_CEILING_FRAC * float(r.slots[c]) * blob
    bad = (region > ceiling) | (over > res_rng * blob)
    streamed = np.where(bad, np.inf, cold_rng + evict)
    return streamed, np.where(bad, np.inf, evict)


def _prefill_cards(n_cards: int) -> List[int]:
    """formhp-v100-1106: the board cards (1 .. n_cards - 1) whose partner takes prefill rows (``formhp_topology.PeerCard.prefill``,
    FLLIPER_FORMHP_PEER_CARDS; unset: every partner -- the v2 cards 1, 2)."""
    from flliper.srt import formhp_topology as _topo

    n = max(0, int(n_cards) - 1)
    try:
        seats = _topo.prefill_seats(_topo.peer_cards_from_env(n))
    except ValueError:
        seats = tuple(range(n))
    return [s + 1 for s in seats]


def measured_cards(r: Rates, T: int) -> Tuple[PsCard, List[PsCard]]:
    """(the main card in the split, the two 3080s in join order) for T-row chunks, from the measured rates."""
    L = r.layers
    blob = float(r.blob_bytes)
    nl = np.arange(L + 1, dtype=np.float64)
    nlayers = np.maximum(nl[None, :] - nl[:, None], 0.0)

    def make(c: int) -> PsCard:
        is_host = c == 0
        dense_x = 1.0 if is_host else float(r.peer_dense_x)
        res_cost = float(r.res_ms_tl[c])
        per_exp = float(r.pe_ms[c]) + float(r.issue_pe_ms)
        cet = float(r.cet_ms[c])
        if is_host:
            streamed = range_sum_table(_cold_counts(r, 0))
            attn_x = 0.0
        else:
            streamed, _ = _peer_tables(r, c, T)
            # the 3080's attention layers: its measured QSA rows time in place of dense_x x the 5090's (the host's dense fit holds them)
            # rev4 1105: the sign is peer - x * host (the dense term already charges x * host, smeared over the layers). The floor at 0
            # is deliberate: a 3080 attention layer is never priced BELOW the dense ratio's share (the smeared host fit could otherwise
            # make a short stage's attention negative) -- the conservative side for a split verdict. It bites when peer < x * host
            # (e.g. a rows32 / prefix-free W2-0 variant), and the line then says so (attn_peer_floor=, :func:`attn_peer_floored`).
            attn_x = max(0.0, float(r.peer_attn_ms_16k) - dense_x * float(r.host_attn_ms_16k)) / 16384.0
        n_attn = range_sum_table(r.attn_mask())

        def compute(TT: int, pos: float, streamed=streamed, dense_x=dense_x, res_cost=res_cost, per_exp=per_exp, cet=cet,
                    attn_x=attn_x) -> np.ndarray:
            dense = (nlayers * (r.dense_a + dense_x * r.dense_b * float(TT)) + n_attn * attn_x * float(TT)) * (1.0 + r.growth * pos)
            moe = np.where(np.isinf(streamed), np.inf, streamed * (per_exp + cet * float(TT)))  # (inf x 0 would be nan)
            return dense + nlayers * res_cost * float(TT) + moe

        lg = r.link_gbps(c)
        if not is_host:
            image = 0.5 * L * r.dense_layer_bytes  # Basalt's start price: each card's weights the later half's
            setup = (image / (lg * 1e9) * 1000.0 + SETUP_FIXED_MS) if lg > 0 else 0.0
            gb = stage_region_bytes(r, L // 2, T) / (r.host_gbps * 1e9) * 1000.0 if r.host_gbps > 0 else 0.0
        else:
            setup, gb = 0.0, 0.0
        return PsCard(name=("host" if c == 0 else f"peer{c}"), compute=compute, stream_bytes=streamed * blob, link_gbps=lg, link_eff=1.0,
                      setup_ms=setup, hand_gbps=float(r.p2p_gbps), giveback_ms=gb, pos_dependent=r.growth != 0.0)

    main = make(0)
    # formhp-v100-1106: every partner card that takes prefill rows (PeerCard.prefill; the x4 V100 takes none), the v2 pair as before
    peers = [make(c) for c in _prefill_cards(len(r.slots))]
    ref_T = max(int(T), SPLIT_MIN_CHUNK)
    speed = []
    for p in peers:  # Basalt orders by bandwidth; ours by the measured ms of a reference stage (the last 14 layers)
        v = float(p.table(ref_T, 0.0)[L - 14, L]) if L > 14 else float(p.table(ref_T, 0.0)[0, L])
        speed.append(0.0 if not math.isfinite(v) or v <= 0 else 1.0 / v)
    order = prompt_split_order(speed)
    return main, [peers[i] for i in order]


def split_chunk_fit(r: Rates, cap: int) -> int:
    """The widest split chunk (256 grid, <= ``cap``) whose stage region a quarter-depth stage (``layers // 4``, the smallest stage the
    3-stage cuts give a 3080) holds on BOTH 3080s (0: none >= 4096)."""
    T = (int(cap) + GRID - 1) // GRID * GRID  # today's widest pass on the grid (a 9000-row pass is one chunk of at most 9216)
    while T >= SPLIT_MIN_CHUNK:
        ok = True
        for c in _prefill_cards(len(r.slots)):
            if stage_region_bytes(r, max(1, r.layers // 4), T) > LEND_CEILING_FRAC * float(r.slots[c]) * float(r.blob_bytes):
                ok = False
                break
        if ok:
            return T
        T -= GRID
    return 0


def even_chunks(tokens: int, cap: int) -> List[int]:
    """The main card's chunking of ``tokens`` in at most ``cap`` rows (prompt_one_card_chunks + prompt_chunk_list, no head)."""
    if tokens <= 0 or cap <= 0:
        return []
    chunk, head = prompt_one_card_chunks(int(tokens), int(cap), False, 0)
    return prompt_chunk_list(int(tokens), chunk, head)


@dataclasses.dataclass
class EpisodeVerdict:
    line: str
    price: Optional[PsPrice]
    split: bool
    why: str
    split_chunks: List[int] = dataclasses.field(default_factory=list)
    peers: List[str] = dataclasses.field(default_factory=list)   # the 3080s in join order (peers[0] reads the last layers)


def price_episode(r: Rates, rows: Sequence[int], *, wall_ms: float, line: Optional[Tuple[float, float]], max_stages: int = 3,
                  cell0: int = 0) -> EpisodeVerdict:
    """The would-cost of one long-rest episode: today (its passes on the measured wide-pass line, and its measured forward wall)
    against the split per stage count, with the split's chunks the widest the 3080 stages hold."""
    rows = [int(x) for x in rows if int(x) > 0]
    toks = int(sum(rows))
    if not rows:
        return EpisodeVerdict(f"{MARK} would_cost: no passes recorded", None, False, "no passes")
    cap = max(rows)
    tier_ms_line = None if line is None else [float(line[0]) + float(line[1]) * float(x) for x in rows]
    tfit = split_chunk_fit(r, cap)
    if tfit < SPLIT_MIN_CHUNK:
        why = (f"no split: a stage of {max(1, r.layers // 4)} layers in chunks of {SPLIT_MIN_CHUNK} rows needs "
               f"{stage_region_bytes(r, max(1, r.layers // 4), SPLIT_MIN_CHUNK) / MIB:.0f} MiB of a 3080's slots, the lend ceiling is "
               f"{LEND_CEILING_FRAC * min(r.slots[c] for c in _prefill_cards(len(r.slots))) * r.blob_bytes / MIB:.0f} MiB")
        return EpisodeVerdict(why, None, False, why)
    split_chunks = even_chunks(toks, min(cap, tfit))
    if len(split_chunks) < 2:
        why = f"no split: {toks} tokens are one chunk of the split"
        return EpisodeVerdict(why, None, False, why)
    main, peers = measured_cards(r, max(split_chunks))
    part = PsPart(cell0=int(cell0), tier_chunks=list(rows), split_chunks=split_chunks, row_bytes=int(r.hand_row_bytes),
                  host_gbps=float(r.host_gbps), tier_ms_measured=tier_ms_line, first_chunk_us_token=0.0,
                  draft_rows=max(0, int(r.draft_window) - int(split_chunks[-1])), draft_us_row=KPS_DRAFT_US_ROW)
    if tier_ms_line is None:  # the wide-pass line is not measured yet: today = the episode's measured forward wall
        part.tier_ms_measured = [float(wall_ms)]
    pr = price_prompt_split(main, main, peers, part, max_stages, r.layers)
    return EpisodeVerdict("", pr, bool(pr.split), "priced", split_chunks, [p.name for p in peers])


def stages_text(pr: PsPrice, peers: Sequence[str], layers: int) -> str:
    out = []
    for s in range(2, len(pr.stage_ms)):
        ms = pr.stage_ms[s]
        if ms <= 0:
            continue
        c = pr.stage_cuts[s]
        lay = [f"0-{c[0] - 1}:host"]
        for k in range(1, s):
            l1 = c[k] if k + 1 < s else layers
            lay.append(f"{c[k - 1]}-{l1 - 1}:{peers[s - 1 - k] if s - 1 - k < len(peers) else '?'}")
        out.append(f"s{s}={'inf' if not math.isfinite(ms) else f'{ms:.0f}'}ms[{','.join(lay)}]")
    return " ".join(out) if out else "none"


# ---------------------------------------------------------------------------------------------------------------------
# runtime: the switch, the snapshot, the line
# ---------------------------------------------------------------------------------------------------------------------
def _env(name: str, default: Any) -> Any:
    try:
        from flliper.srt.environ import envs

        return getattr(envs, name).get()
    except Exception:  # noqa: BLE001 -- the env layer not up (unit context): the default
        import os

        raw = os.environ.get(name)
        if raw is None or raw == "":
            return default
        try:
            return type(default)(raw)
        except Exception:  # noqa: BLE001
            return default


def mode() -> str:
    """``FLLIPER_FORMHP_PROMPT_SPLIT``: price (default) | on | off (1/true = on, 0/false = off); anything else prices."""
    m = str(_env("FLLIPER_FORMHP_PROMPT_SPLIT", "price")).strip().lower()
    if m in ("0", "false", "no"):
        return "off"
    if m in ("1", "true", "yes"):
        return "on"
    return m if m in ("price", "on", "off") else "price"


_POOL: Optional[concurrent.futures.ThreadPoolExecutor] = None
_POOL_LOCK = threading.Lock()
STATS: Dict[str, int] = {"episodes": 0, "lines": 0, "split": 0, "failed": 0, "no_rates": 0}


def _pool() -> concurrent.futures.ThreadPoolExecutor:
    global _POOL
    with _POOL_LOCK:
        if _POOL is None:
            _POOL = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="formhp-psplit")
        return _POOL


def snapshot_rates() -> Optional[Rates]:
    """The measured rates of this process's Form B host runtime, without a device read (None: no host runtime / no board). Runs on the
    scheduler thread: table copies only."""
    try:
        from flliper.srt.formhp_worker_forward import get_formhp_host_runtime
        from flliper.srt.layers.moe import formhp_peer_cold as PC

        rt = get_formhp_host_runtime()
    except Exception:  # noqa: BLE001 -- not the Form B host
        return None
    hpc = getattr(rt, "peer_cold", None)
    tm = getattr(rt, "tier_map", None)
    tabs = getattr(tm, "_host_tabs", None) if tm is not None else None
    if hpc is None or tabs is None:
        return None
    src: Dict[str, str] = {}
    tab = np.array(hpc.rates.table(), dtype=np.float64, copy=True)
    tier_of = tabs[0].numpy() if hasattr(tabs[0], "numpy") else np.asarray(tabs[0])
    L, E = int(tier_of.shape[0]), int(tier_of.shape[1])
    from flliper.srt.formhp_placement import gpu_tiers

    # formhp-v100-1106: one row per card of the board's stats (host + every partner; the v2 board: three)
    n_cards = max(3, int(tab.shape[0])) if tab.ndim == 2 else 3
    residents = np.stack([(tier_of == t).sum(axis=1) for t in gpu_tiers(n_cards - 1)]).astype(np.int64)
    slots = [int(residents[i].sum()) for i in range(n_cards)]
    bal = getattr(hpc, "bal", None)
    blob = float(getattr(bal, "blob_bytes", 0) or 0)
    if blob <= 0:
        from flliper.srt.formhp_plan import EXPERT_LAYER_BYTES

        blob = float(EXPERT_LAYER_BYTES)
        src["blob"] = "S"
    else:
        src["blob"] = "G"
    meas = [bool(tab[c, PC.ST_N] > 0) for c in range(n_cards)]
    src["rates"] = "".join("G" if m else "S" for m in meas)
    if bal is not None and int(getattr(bal, "dense_measured", 0) or 0) > 0:
        da, db, src["dense"] = float(bal.dense_a), float(bal.dense_b), "G"
    else:
        from flliper.srt.layers.moe.formhp_pfbal import SEED_DENSE_MS_PER_TOKEN_LAYER

        da, db, src["dense"] = 0.0, float(SEED_DENSE_MS_PER_TOKEN_LAYER), "S"
    hs = getattr(bal, "hs", None) if bal is not None else None
    issue = float(getattr(hs, "issue_pe", 0.0) or 0.0) if hs is not None else 0.0
    src["issue"] = "G" if (hs is not None and int(getattr(hs, "issue_rounds", 0) or 0) > 0) else "S"
    try:
        from flliper.srt.layers.moe.formhp_cold_stream import uplink_gbps

        up = float(uplink_gbps())
    except Exception:  # noqa: BLE001
        up = 31.5
    host_gbps = float(_env("FLLIPER_FORMHP_PROMPT_SPLIT_HOST_GBPS", 0.0)) or up * UPLINK_EFF
    src["host_gbps"] = "D" if not float(_env("FLLIPER_FORMHP_PROMPT_SPLIT_HOST_GBPS", 0.0)) else "env"
    try:
        from flliper.srt.layers.moe.formhp_pfbal import p2p_gbps

        p2p = float(p2p_gbps())
    except Exception:  # noqa: BLE001
        p2p = 20.45
    return Rates(layers=L, experts=E, blob_bytes=blob, residents=residents, slots=slots,
                 res_ms_tl=[float(tab[c, PC.ST_RES]) for c in range(n_cards)],
                 cet_ms=[float(tab[c, PC.ST_CET]) for c in range(n_cards)],
                 pe_ms=[float(tab[c, PC.ST_CONV]) + max(0.0, float(tab[c, PC.ST_STALL])) for c in range(n_cards)],
                 h2d_ms_pe=[float(tab[c, PC.ST_H2D]) for c in range(n_cards)], issue_pe_ms=issue, dense_a=da, dense_b=db,
                 host_gbps=host_gbps, p2p_gbps=p2p, src=src, **env_inputs(src))


#: review w2-price-review-1105 F1/F4: the inputs W2-0 measures (w2_0_bench.py) -- name, Rates field, default, scale, the default's source tag
ENV_INPUTS = (
    ("FLLIPER_FORMHP_PROMPT_SPLIT_PEER_DENSE_X", "peer_dense_x", 4.0, 1.0, "D"),
    ("FLLIPER_FORMHP_PROMPT_SPLIT_DENSE_LAYER_MIB", "dense_layer_bytes", 146.0, float(MIB), "I"),
    ("FLLIPER_FORMHP_PROMPT_SPLIT_STAGE_MIB_PER_ROW", "stage_mib_per_row", 1.1, 1.0, "S"),
    ("FLLIPER_FORMHP_PROMPT_SPLIT_PEER_ATTN_MS_16K", "peer_attn_ms_16k", 430.0, 1.0, "Gx162"),
    ("FLLIPER_FORMHP_PROMPT_SPLIT_HOST_ATTN_MS_16K", "host_attn_ms_16k", 57.0, 1.0, "Gx162"),
)


def env_inputs(src: Optional[Dict[str, str]] = None) -> Dict[str, float]:
    """The env-set model inputs as Rates fields; ``src`` gets each one's tag (``env`` when set, else the default's tag), so the line
    never calls a W2-0 value DERIVED or a default MEASURED."""
    import os

    out: Dict[str, float] = {}
    for name, field, default, scale, tag in ENV_INPUTS:
        out[field] = float(_env(name, default)) * scale
        if src is not None:
            src[field] = "env" if (os.environ.get(name) or "").strip() else tag
    return out


def attn_peer_floored(r: Rates) -> bool:
    """rev4 1105: True when the 3080 attention term sits on its floor (``peer_attn_ms_16k < peer_dense_x x host_attn_ms_16k``):
    the line then prices the 3080 attention at the dense ratio's share, ABOVE the measured QSA time -- named, never silent."""
    return float(r.peer_attn_ms_16k) < float(r.peer_dense_x) * float(r.host_attn_ms_16k)


def episode_line(r: Rates, ep: Dict[str, Any], why_end: str, line: Optional[Tuple[float, float]], md: str) -> str:
    rows = [int(x) for x in ep.get("rows", [])]
    wall = float(ep.get("wall_ms", 0.0))
    v = price_episode(r, rows, wall_ms=wall, line=line)
    head = (f"{MARK} would_cost episode={int(ep.get('n', 0))} mode={md} end={why_end} tokens={sum(rows)} passes={len(rows)} "
            f"chunk_max={max(rows) if rows else 0} today_wall_ms={wall:.0f}")
    rates = (f"rates[{','.join(f'{k}:{v_}' for k, v_ in sorted(r.src.items()))}] dense_host={r.dense_a:.2f}+{r.dense_b * 1000:.3f}/krow "
             f"dense_peer_x={r.peer_dense_x:.2f}({r.src.get('peer_dense_x', 'D')}) res_ms_tl={'/'.join(f'{x:.2e}' for x in r.res_ms_tl)} "
             f"cet={'/'.join(f'{x:.2e}' for x in r.cet_ms)} pe={'/'.join(f'{x:.3f}' for x in r.pe_ms)} issue={r.issue_pe_ms:.3f} "
             f"link_gbps={'/'.join(f'{r.link_gbps(c):.1f}' for c in range(3))} host_gbps={r.host_gbps:.1f} p2p={r.p2p_gbps:.2f} "
             f"stage_mib_row={r.stage_mib_per_row:.2f} dense_layer_mib={r.dense_layer_bytes / MIB:.0f} "
             f"attn_16k_ms={r.host_attn_ms_16k:.0f}({r.src.get('host_attn_ms_16k', 'Gx162')})/{r.peer_attn_ms_16k:.0f}"
             f"({r.src.get('peer_attn_ms_16k', 'Gx162')}) attn_every={r.attn_every}"
             + (f" attn_peer_floor={r.peer_dense_x * r.host_attn_ms_16k:.0f}>{r.peer_attn_ms_16k:.0f}" if attn_peer_floored(r) else ""))
    if v.price is None:
        return (f"{head} today_line_ms={'?' if line is None else f'{sum(line[0] + line[1] * x for x in rows):.0f}'} verdict=no-split ({v.why})"
                f"{owners_text(r, rows, wall)} {rates}")
    pr = v.price
    best = pr.split_ms if pr.stages > 0 else float("nan")
    pct = (100.0 * (best / pr.tier_ms - 1.0)) if (pr.tier_ms > 0 and math.isfinite(best)) else float("nan")
    names = v.peers or [f"peer{c}" for c in _prefill_cards(len(r.slots))]
    verdict = "split" if pr.split else "no-split"
    tail = ""
    if md == "on" and pr.split:
        tail = " -> stage runner not built (W2-2): read as today"
    tail += owners_text(r, rows, wall)
    return (f"{head} today_ms={pr.tier_ms:.0f}({'line' if line is not None else 'wall'}) "
            f"split_chunks={len(v.split_chunks)}x{max(v.split_chunks)} {stages_text(pr, names, r.layers)} best=s{pr.stages}:{'inf' if not math.isfinite(best) else f'{best:.0f}'}ms ({pct:+.1f} % vs today) "
            f"verdict={verdict} (margin {100 * (1 - KPS_MARGIN):.0f} %){tail} {rates}")


def note_episode_end(ep: Dict[str, Any], why_end: str, line: Optional[Tuple[float, float]]) -> bool:
    """The long-rest episode ended (formhp_chunk_fit._longrest_end, scheduler thread): snapshot here, price + log on the worker.
    True when a line was queued. Never raises."""
    try:
        md = mode()
        if md == "off":
            return False
        STATS["episodes"] += 1
        r = snapshot_rates()
        if r is None:
            STATS["no_rates"] += 1
            return False
        # review F2: the long-rest episode's own number (formhp_chunk_fit LONGREST_STATS, the BEGIN line's episodes=) when given
        epc = {"rows": list(ep.get("rows", [])), "wall_ms": float(ep.get("wall_ms", 0.0)), "n": int(ep.get("n", STATS["episodes"]))}

        def work() -> None:
            try:
                s = episode_line(r, epc, why_end, line, md)
                STATS["lines"] += 1
                if " verdict=split " in s:
                    STATS["split"] += 1
                logger.info(s)
            except Exception as exc:  # noqa: BLE001 -- an instrument
                STATS["failed"] += 1
                logger.warning("%s would_cost failed: %s: %s", MARK, type(exc).__name__, str(exc)[:200])

        _pool().submit(work)
        return True
    except Exception as exc:  # noqa: BLE001 -- an instrument never breaks the give-back
        STATS["failed"] += 1
        logger.warning("%s snapshot failed: %s: %s", MARK, type(exc).__name__, str(exc)[:200])
        return False


# ---------------------------------------------------------------------------------------------------------------------
# formhp-pf2b-1107 PF2b: the OWNERS price -- tokens go to the expert owners, dense layers cut over the dense-capable cards
# ---------------------------------------------------------------------------------------------------------------------
#: the micro-batch of the pipeline (plan 5k: chunk 4096)
OWNERS_CHUNK = 4096
#: cards with a dense stage: the 5090 and the two 3080 (board cards 0, 1, 2); the V100 (sm70: no BF16, FP16 would be a format change) hold experts only
DENSE_CARDS = (0, 1, 2)
#: the Soll the line judges the priced tok/s against (plan 5k: > 5000 on every size, >= 9000 at 16k and above)
OWNERS_SOLL = ((8192, 5000.0), (12288, 5000.0), (1 << 60, 9000.0))


@dataclasses.dataclass
class OwnersPrice:
    wall_ms: float
    fill_ms: float
    steady_ms: float
    micro_batches: int
    chunk: int
    dense_layers: List[int]          # layers of dense stage per board card (0 for a card without a dense stage)
    busy_ms: List[float]             # per card and micro-batch: max(compute, link)
    bound: str                       # the card (and term) that sets the steady state
    tok_s: float = 0.0


def _owner_frac(r: Rates, c: int) -> float:
    """The share of a micro-batch's rows card ``c`` receives per layer: a row goes to ``c`` when any of its ``topk`` experts is one of ``c``'s
    (a card holding ``h`` of ``E`` experts is hit with probability 1 - (1 - h/E)^topk; compact rows, so only those cross)."""
    held = float(np.asarray(r.residents[c], dtype=np.float64).sum()) / max(1.0, float(r.layers) * float(r.experts))
    return 1.0 - (1.0 - min(1.0, max(0.0, held))) ** max(1, int(r.topk))


def _card_terms(r: Rates, c: int, T: int) -> Tuple[float, float, float, float]:
    """(dense ms per layer, attention ms per attention layer, expert compute ms per micro-batch over all layers, link ms per micro-batch over all
    layers) of board card ``c`` for a ``T``-row micro-batch. The link carries the rows routed to ``c``'s experts and their results back (the
    hidden row, ``hand_row_bytes / 4`` = hidden x 2 bytes), copy and compute overlap on separate engines."""
    x = 1.0 if c == 0 else float(r.peer_dense_x)
    dense_l = (float(r.dense_a) + x * float(r.dense_b) * float(T)) * (1.0 + float(r.growth))
    attn_l = 0.0 if c == 0 else max(0.0, float(r.peer_attn_ms_16k) - x * float(r.host_attn_ms_16k)) / 16384.0 * float(T)
    experts = float(r.layers) * float(r.res_ms_tl[c]) * float(T)
    gbps = float(r.p2p_gbps)
    rows = _owner_frac(r, c) * float(T)
    link = float(r.layers) * 2.0 * rows * (float(r.hand_row_bytes) / 4.0) / (gbps * 1e9) * 1000.0 if gbps > 0 else 0.0
    return dense_l, attn_l, experts, link


def price_owners(r: Rates, tokens: int, *, chunk: int = OWNERS_CHUNK, dense_cards: Sequence[int] = DENSE_CARDS, pf2a: bool = False) -> OwnersPrice:
    """The wall of ``tokens`` rows as a pipeline of ``chunk``-row micro-batches, tokens to the owners. A micro-batch's dense layers run on the
    dense-capable cards in layer order (``n_c`` layers on card ``c``, summing to the model's layers, searched over all cuts); every card also
    computes its own experts for every micro-batch (``L x res_ms_tl x T``) and moves the rows it receives over its P2P link, copy and compute
    overlapping (a card's busy time is the larger of the two). Fill = one micro-batch's latency (its dense stages in sequence, its experts
    waiting for the slowest owner); steady = the busiest card; wall = fill + (K - 1) x steady. ``pf2a`` = all dense layers on the host
    (the plan's PF2a: the 5090 dense for micro-batch k + 1 while the partners compute the experts of k)."""
    L = int(r.layers)
    T = max(1, min(int(chunk), int(tokens)))
    K = max(1, -(-int(tokens) // T))
    n_cards = len(r.slots)
    cards = (0,) if pf2a else tuple(c for c in dense_cards if c < n_cards)
    terms = [_card_terms(r, c, T) for c in range(n_cards)]
    pre = np.concatenate([[0.0], np.cumsum(r.attn_mask())])  # attention layers among the first i layers
    hand_one = float(T) * float(r.hand_row_bytes) / (float(r.p2p_gbps) * 1e9) * 1000.0 if r.p2p_gbps > 0 else 0.0
    exp_wait = max(t[2] for t in terms)

    def evaluate(cuts: Sequence[int]):
        edges = [0] + list(cuts) + [L]
        dense, nl = [0.0] * n_cards, [0] * n_cards
        for i, c in enumerate(cards):
            l0, l1 = edges[i], edges[i + 1]
            dense[c] = (l1 - l0) * terms[c][0] + float(pre[l1] - pre[l0]) * terms[c][1]
            nl[c] = l1 - l0
        busy = [max(dense[c] + terms[c][2], terms[c][3]) for c in range(n_cards)]
        k = int(np.argmax(busy))
        what = "link" if terms[k][3] >= dense[k] + terms[k][2] else ("dense" if dense[k] >= terms[k][2] else "experts")
        steady = max(busy)
        fill = sum(dense) + max(0, sum(1 for n in nl if n > 0) - 1) * hand_one + exp_wait
        return fill + (K - 1) * steady, fill, steady, busy, f"card{k}:{what}", nl

    if len(cards) <= 1:
        cut_sets: List[Tuple[int, ...]] = [()]
    elif len(cards) == 2:
        cut_sets = [(a,) for a in range(0, L + 1)]  # a card may get no dense layer (then PF2a's all-on-the-host is in the search)
    else:
        cut_sets = [(a, b) for a in range(0, L + 1) for b in range(a, L + 1)]
    best = None
    for cs in cut_sets:
        res = evaluate(cs)
        if best is None or res[0] < best[0]:
            best = res
    wall, fill, steady, busy, bound, nl = best
    return OwnersPrice(wall_ms=wall, fill_ms=fill, steady_ms=steady, micro_batches=K, chunk=T, dense_layers=nl, busy_ms=busy, bound=bound,
                       tok_s=float(tokens) / wall * 1000.0 if wall > 0 else 0.0)


def owners_soll(tokens: int) -> float:
    for hi, soll in OWNERS_SOLL:
        if int(tokens) < hi:
            return soll
    return OWNERS_SOLL[-1][1]


def owners_on() -> bool:
    """``FLLIPER_FORMHP_PF2B_OWNERS_PRICE`` (default ON): the line carries the owners price."""
    return str(_env("FLLIPER_FORMHP_PF2B_OWNERS_PRICE", "1")).strip().lower() not in ("0", "false", "no", "off")


def owners_text(r: Rates, rows: Sequence[int], wall_ms: float) -> str:
    """`` pf2b[...]`` for the episode's token count: the PF2a (all dense on the 5090) and PF2b (dense cut over 5090 / 3080 A / 3080 B) walls, the
    shares, the bound, tok/s against the Soll. Never raises (an instrument)."""
    if not owners_on():
        return ""
    try:
        toks = int(sum(int(x) for x in rows))
        if toks < OWNERS_CHUNK:
            return ""
        a = price_owners(r, toks, pf2a=True)
        b = price_owners(r, toks)
        share = "/".join(f"{100.0 * n / max(1, r.layers):.0f}" for n in b.dense_layers[:3])
        soll = owners_soll(toks)
        _note_effect(toks, b.tok_s, soll)
        return (f" pf2b[owners chunk={b.chunk}x{b.micro_batches} pf2a_ms={a.wall_ms:.0f}({a.tok_s:.0f} tok/s,{a.bound}) pf2b_ms={b.wall_ms:.0f}"
                f"({b.tok_s:.0f} tok/s,{b.bound}) dense_share={share}% fill_ms={b.fill_ms:.0f} steady_ms={b.steady_ms:.0f} soll={soll:.0f} "
                f"measured_today={float(toks) / wall_ms * 1000.0 if wall_ms > 0 else 0.0:.0f} tok/s; price only, stage runner not built]")
    except Exception as exc:  # noqa: BLE001 -- an instrument
        return f" pf2b[failed: {type(exc).__name__}: {str(exc)[:80]}]"


def _note_effect(tokens: int, tok_s: float, soll: float) -> None:
    try:
        from flliper.srt import formhp_pf2b_effect as eff

        eff.note_price(int(tokens), float(tok_s), float(soll))
    except Exception:  # noqa: BLE001
        pass
