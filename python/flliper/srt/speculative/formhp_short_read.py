# SPDX-License-Identifier: Apache-2.0
"""FORMHP-SHORT-READ (nemochonk-1223): the rest of a prompt behind its cached prefix -- the new message of a conversation -- goes through the recorded verify rounds, the window's rows
at a time, instead of through a prompt pass, for as long as that is quicker.

WHY. A prompt pass has a high fixed cost on the host's thread however few rows it has: up to 64 rows 82-88 ms on the 95B (28 layers) and 130-180 ms on the Qwen (48 layers; logs of 23.12.), the same for one
row, and 290-490 ms from 65 to 1 024 rows on the Qwen. A recorded round costs 7.5 ms (4 rows) and 15-16 ms (8 rows), one of 64 rows 31 ms. The median follow-up question of 23.12. brought 224 new tokens.
Basalt does this up to 64 (MIT, qwen4exp/serve/slots.cpp ``Engine::read_windows``): every token of the window is committed, the picks are discarded.

HOW. For the scheduler it stays a prompt pass: admission, cells, states, the draft behind it and the result are its own. Only the target's forward is another one:

* the states of the prefix are copied into the request's slot as the pass would do it (ModelRunner._maybe_execute_deferred_mamba_cow_and_clear);
* window by window a TARGET_VERIFY batch of these requests: row 0 is the first token the K/V lack, the "drafts" are the prompt's next tokens. Nothing is sampled and nothing is compared -- a token that is
  given cannot be refused: as many rows are kept as belong to the prompt, the state behind the last one is committed, the K/V of its rows stand where the pass had its cells;
* the FIRST window is the narrow one: its spare rows are the prompt's next tokens, their cells are the prompt's own and the next window writes them again -- no cell behind the prompt's end is touched.
  (A verify round treats refused drafts the same way.) Requests of different lengths end together, so the LAST window of each is a full one;
* the states that are kept of the rest -- the prefix tree's at its grid, the second ones where a later turn will branch off (pdflip/turn_anchor) -- are written behind the very row they belong to, by the
  commit of the round that holds it (:func:`_commit`);
* the last row's logits are sampled by the pass's own sampler, the hidden states of all rows go to the draft's prompt pass.

THE WIDE ROUND (speculative/formhp_wide_round, stage 2): one more recorded round, of one request and 64 rows (the 95B: 32), reads a rest in one launch, a longer one in several -- also a rest of one row: what
lies behind the prompt's end is refused like a wrong draft. Of the ways to read a rest (:func:`ways`) the one that takes least goes.

Two windows are in flight at most, as with decode rounds: the third waits for the first.

WHERE IT PAYS is measured, not set: the card's clock times every prompt pass behind a prefix and every round, from the begin of the forward to its end; every kind of round is tried a few times before the pass may win
(:class:`_Cost`, :func:`ways`), and from then on a rest whose rounds would take longer than a pass of that width goes through the pass. So nobody who writes beside it waits longer than for the pass, either.

WHAT DOES NOT GO THIS WAY is named (:func:`refusal`) and takes the pass as before: what the pass does quicker, fewer rows than a window (without the wide round), a piece of a longer prompt, picture rows in the
rest, log probs of prompt tokens, a prefix that is still being loaded, a prompt of the start itself, a prompt with another strength of the server's projection than the rounds' buffer holds, a server that is not
the Form B host alone.

``FLLIPER_FORMHP_SHORT_READ`` = the most tokens (default: no limit but the measured one; read at every pass; 0 = off). ``FLLIPER_FORMHP_SHORT_READ_WAY`` = own | wide: only rounds of that width, whatever they take (to compare them). ``FLLIPER_FORMHP_SHORT_READ_CHECK=n``: the next n of them run BOTH ways from the same start state, the pass's values are the ones that are used, and every
row is compared (:func:`check`, formhp_short_read_check) -- also with the way itself off (``.._SHORT_READ=0``): so a server can be asked before any answer goes this way.

Fremdprojekte: Basalt (above): the idea and the rule, no code -- its windows are its own C++ session's."""

from __future__ import annotations

import collections
import contextlib
import copy
import dataclasses
import logging
import os
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch

from flliper.srt import formhp_answer_guard as _answers
from flliper.srt import projection as _projection
from flliper.srt.speculative import formhp_wide_round as wide_round

logger = logging.getLogger(__name__)

MARK, ENV, CHECK_ENV, WAY_ENV = "FORMHP-SHORT-READ", "FLLIPER_FORMHP_SHORT_READ", "FLLIPER_FORMHP_SHORT_READ_CHECK", "FLLIPER_FORMHP_SHORT_READ_WAY"
IN_FLIGHT, KEEP = 2, 9
#: readings of a kind of round before its time counts (the first one meets cold experts), and how many of the server's widest rounds a rest may take until then
LEARN, TRY = 3, 8
#: every so many decisions of one width the other way goes once: what is not taken is not measured, and the experts that were cold when it was may be there by now
RETRY = 32
PRICE = "the pass is quicker for so many rows"
RING = "the K/V ring may be too small for the wide round"      # (as it is mapped now, for a prompt that deep: formhp_wide_round.Wide.fits)
#: one launch of a read: ("window", [(request, first row, rows that belong to it alone), ..]) in the round's own width, or ("wide", [the one])
Step = Tuple[str, List[tuple]]
#: the prompts of the start itself: they are there to make the prompt PASS ready (its kernels, its recorded sizes), so they take it
START_RIDS = ("formhp-cxxwarm-", "boot-warmup-", "HEALTH_CHECK")
STATS: "collections.Counter[str]" = collections.Counter()
_CHECKED = {"asked": "", "left": 0}


def _int(name: str, default: int) -> int:
    try:
        return int(str(os.environ.get(name, "") or default).strip())
    except ValueError:
        return default


def limit() -> Optional[int]:
    """The most rows somebody allows; None = nobody set one, 0 = switched off."""
    n = _int(ENV, -1)
    return n if n >= 0 else None


class _Mark:
    """A point on the card's clock (without a card: the host's)."""

    def __init__(self, device: Any):
        self.ev, self.t = None, time.perf_counter()
        if torch.device(device).type == "cuda":
            self.ev = torch.cuda.Event(enable_timing=True)
            self.ev.record()

    def passed(self) -> bool:
        return self.ev is None or self.ev.query()

    def until(self, end: "_Mark") -> float:
        return (end.t - self.t) * 1e3 if self.ev is None else float(self.ev.elapsed_time(end.ev))


class _Cost:
    """What a round of a kind and a pass of so many rows (in steps of 64, 128, 256 ..) take on this server: the smallest of the last nine of each, so a compile or a wait is not in it. A width nobody measured
    yet costs at least what the next smaller one does."""

    def __init__(self) -> None:
        self.ms: Any = collections.defaultdict(lambda: collections.deque(maxlen=KEEP))
        self.open: Any = collections.deque(maxlen=64)
        self.asked: Any = collections.Counter()

    def note(self, key: Tuple[str, int], n: int, begin: _Mark, device: Any) -> None:
        self.open.append((key, max(1, int(n)), begin, _Mark(device)))

    def least(self, kind: str, size: int) -> Optional[float]:
        while self.open and self.open[0][3].passed():
            key, n, a, b = self.open.popleft()
            self.ms[key].append(a.until(b) / n)
        known = [(k[1], min(v)) for k, v in self.ms.items() if k[0] == kind and k[1] <= size and v]
        return max(known)[1] if known else None

    def of(self, way: List["Step"]) -> Optional[float]:
        """None = one of its kinds of rounds has not been measured yet."""
        launches = collections.Counter((kind, len(part)) for kind, part in way)
        ms = {k: self.least(*k) for k in launches}
        return None if None in ms.values() else sum(n * ms[k] for k, n in launches.items())

    def pass_is_quicker(self, way: List["Step"], rows: int, fits: int) -> bool:
        """``fits`` = the rows of the server's widest round. As long as a kind of round of this way has not been read ``LEARN`` times, a rest of up to ``TRY`` such rounds goes by rounds and is measured (the 95B on the
        device, 24.12.: every follow-up brought more rows than one round has and nobody knew what a round takes, so all 25 took the pass -- switched on, never used). A rest longer than one round whose PASS nobody
        has measured takes the pass."""
        mine, whole = self.of(way), self.least("pass", _step(rows))
        if mine is None or not self.known(way):
            return rows > TRY * int(fits)
        if whole is None:
            return rows > int(fits)
        self.asked[_step(rows)] += 1
        return (mine >= whole) != (self.asked[_step(rows)] % RETRY == 0 and rows <= TRY * int(fits))

    def known(self, way: List["Step"]) -> bool:
        return all(len(self.ms[(kind, len(part))]) >= LEARN for kind, part in way)


def _step(rows: int) -> int:
    return max(64, 1 << (max(1, int(rows)) - 1).bit_length())


COST = _Cost()


def _kv(worker: Any) -> Any:
    """The target's K/V pool. (Asked of its runner: a worker of the DFlash kind has no allocator of its own, and the target's own is only there where somebody handed it one.)"""
    return worker.target_worker.model_runner.token_to_kv_pool


def _dev(values: List[int], dtype: torch.dtype, device: Any) -> torch.Tensor:
    return torch.tensor(values, dtype=dtype).to(device, non_blocking=True)      # (a blocking copy would wait for the window in flight)


# -- the two speculative workers: how each launches a recorded round -------------------------------------------------------------------------------------------------------------------------------
class _Chain:
    """EAGLEWorkerV2, a chain of MTP drafts (the 95B)."""

    def __init__(self, worker: Any):
        self.w, self.W = worker, int(getattr(worker, "speculative_num_draft_tokens", 0) or 0)

    def unfit(self) -> Optional[str]:
        w = self.w
        if int(getattr(w, "topk", 0) or 0) != 1 or self.W != int(w.speculative_num_steps) + 1:
            return "no chain of drafts"
        return "the plan of a round has a stream of its own" if getattr(w, "plan_stream", None) is not None else None

    def launch(self, win: Any, tok: torch.Tensor) -> Tuple[Any, bool]:
        from flliper.srt.speculative.eagle_info import EagleDraftInput

        dw = self.w.draft_worker
        parents, scores = dw._topk1_chain_meta(len(win.reqs))
        win.spec_info = dw._finish_draft_tree(win, EagleDraftInput(bonus_tokens=tok[:, 0]), parents, scores, tok[:, 1:].long(), None)
        f = self.w._verify_forward(win)
        return f.logits_output, bool(f.can_run_cuda_graph)

    def full_vocab(self, logits: torch.Tensor) -> torch.Tensor:
        return logits

    def numbers(self, W: int) -> List[tuple]:
        """What the worker and its drafter say about a round's width, for a round of ``W`` rows."""
        d = self.w.draft_worker
        return [(o, n, v) for o in (self.w, d) for n, v in (("speculative_num_draft_tokens", W), ("speculative_num_steps", W - 1))] + [(d, "_topk1_parents_prealloc", None)]


class _Block:
    """DFlashWorkerV2, a block of drafts (the Qwen). Its verify stands in the middle of its round: the same calls, without the draft in front and the accept behind."""

    def __init__(self, worker: Any):
        self.w, self.W = worker, int(worker.block_size)

    def unfit(self) -> Optional[str]:
        if getattr(self.w, "_solo_is_shadow", False):
            return "a rank that only mirrors the draft"
        return "two drafts are fed at once" if getattr(self.w, "_cross_dual_capture", False) else None

    def launch(self, win: Any, tok: torch.Tensor) -> Tuple[Any, bool]:
        from flliper.srt.speculative import dflash_worker_v2 as dfw

        tw, (b, W) = self.w.target_worker, tok.shape
        pos = win.seq_lens.to(torch.int64).view(b, 1) + torch.arange(W, dtype=torch.int64, device=win.seq_lens.device)
        win.out_cache_loc = tw.model_runner.req_to_token_pool.req_to_token[win.req_pool_indices.long().view(b, 1), pos].reshape(-1).to(torch.int64)
        verify = dfw.DFlashVerifyInput(draft_token=tok.reshape(-1), positions=pos.reshape(-1), draft_token_num=int(W))
        own = win.seq_lens_cpu
        win.seq_lens_cpu = own + int(W)                        # the host's bound of the round: the rows before it and its own
        win.seq_lens_sum = int(win.seq_lens_cpu.sum())
        fb, graph = verify.prepare_for_verify(win, tw)
        win.seq_lens_cpu, win.seq_lens_sum = own, int(own.sum())
        stage = dfw._ple_verify_stage_begin(tw.model_runner, win, verify)
        try:
            out = tw.forward_batch_generation(batch=None, forward_batch=fb, is_verify=True, skip_attn_backend_init=True)
        finally:
            dfw.disarm_ple_verify_gate(stage)
        return out.logits_output, bool(graph)

    def full_vocab(self, logits: torch.Tensor) -> torch.Tensor:
        lp = self.w._verify_local_vocab_processor()            # (a verify that keeps this rank's part of the vocabulary; a prompt pass never does)
        return logits if lp is None else lp.finish_local_verify_logits(logits, self.w.target_worker.model_runner.model.lm_head)

    def numbers(self, W: int) -> List[tuple]:
        return []                                              # (its launch goes by the tokens it is handed)


def _rounds_of(worker: Any) -> Any:
    return _Block(worker) if getattr(worker, "__dict__", {}).get("block_size") else _Chain(worker)


# -- which prompt pass goes this way -----------------------------------------------------------------------------------------------------------------------------------------------------------
def refusal(worker: Any, batch: Any) -> Optional[str]:
    """Why this prompt pass runs as before; None = it can go through the windows. Host reads only."""
    from flliper.srt.formhp_detach import host_is_detached

    most, compare = limit(), _check_left() > 0                # (a comparison: the pass answers whatever comes out, so neither the switch nor the price keeps it from a rest)
    if most == 0 and not compare:
        return "switched off"
    if _RUN["off"] is not None:
        return "switched off by an error"
    if not host_is_detached():
        return "not the Form B host alone"                    # (every other rank would have to run the same rounds)
    if not batch.forward_mode.is_extend() or not batch.reqs:
        return "no prompt pass"
    if any(str(r.rid or "").startswith(START_RIDS) for r in batch.reqs):
        return "a prompt of the start itself"
    if not _projection.rounds_read(batch):
        return "another strength than the recorded rounds hold"      # FORMHP-PROJECTION: the rounds would compute this question's rows with the last round's strength
    rounds = _rounds_of(worker)
    W, runner = rounds.W, worker.target_worker.model_runner
    graphs, why = getattr(runner, "decode_cuda_graph_runner", None), rounds.unfit()
    if why is not None:
        return why
    if graphs is None or W < 2 or int(graphs.num_tokens_per_bs) != W or not set(range(1, len(batch.reqs) + 1)) <= {int(b) for b in graphs.capture_bs}:
        return "no recorded round of this size"
    lens, pref = [int(x) for x in batch.extend_lens], [int(x) for x in batch.prefix_lens]
    if most is not None and not compare and any(n > most for n in lens):
        return "longer"
    if any(p + n != len(r.origin_input_ids) + len(r.output_ids) for p, n, r in zip(pref, lens, batch.reqs)) or getattr(batch, "chunked_req", None) is not None:
        return "a piece of a longer prompt"
    if any(p <= 0 for p in pref):
        return "no prefix"                                    # (a prompt that starts here has no state to go on from: its slot is cleared by the pass)
    if batch.return_logprob or getattr(batch, "return_hidden_states", False) or getattr(batch, "is_prefill_only", False):
        return "values of prompt rows are asked for"
    if getattr(batch, "input_embeds", None) is not None or getattr(batch, "replace_embeds", None) is not None or getattr(batch, "dllm_config", None) is not None:
        return "rows without tokens"
    if any(getattr(batch, n, False) for n in ("kv_session_spill_tick", "kv_session_prefill_spill")) or any(getattr(r, "lora_id", None) for r in batch.reqs):
        return "a session or an adapter of its own way"
    if int(getattr(batch, "hicache_consumer_index", -1) if getattr(batch, "hicache_consumer_index", -1) is not None else -1) != -1:
        return "the prefix is still being loaded"
    for r, p in zip(batch.reqs, pref):
        for item in getattr(getattr(r, "multimodal_inputs", None), "mm_items", None) or ():
            if any(int(end) >= p for _start, end in getattr(item, "offsets", None) or ((0, 1 << 62),)):
                return "a picture in the rest"
    if _kept(batch) is None:
        return "a state has to be kept that is not in the rest"
    if not _from_the_start(worker, batch):
        return "its start state is nowhere else"              # (only where the pass can still answer after an error -- the last piece of a longer prompt goes on from its own slot)
    way, wide = ways(worker, batch), wide_round.of(runner)
    ring = wide is not None and not wide.fits(_end(batch, wide))
    if not way:
        return RING if ring else "shorter than a window"
    widest = W * len(lens) if ring else wide.W if wide is not None else W * max(int(b) for b in graphs.capture_bs)
    if _way_asked() or compare or not COST.pass_is_quicker(way[0], sum(lens), widest):
        return None
    return RING if ring else PRICE


def _kept(batch: Any) -> Optional[List[List[Tuple[int, torch.Tensor]]]]:
    """Per request the states that are kept of its rest: (behind how many of its rows, the slot). The prefix tree's own first, then the second ones of the pass (pdflip/turn_anchor: where a later turn will
    branch off), these only where the pass would write them. None = one does not lie in the rest, or nobody can say on the host."""
    n = len(batch.reqs)
    pref, lens = [int(x) for x in batch.prefix_lens], [int(x) for x in batch.extend_lens]
    out: List[List[Tuple[int, torch.Tensor]]] = [[] for _ in range(n)]
    mask, slots = getattr(batch, "mamba_track_mask_cpu", None), getattr(batch, "mamba_track_indices", None)
    if mask is None and getattr(batch, "mamba_track_mask", None) is not None:
        return None
    for i, m in enumerate(mask if mask is not None else ()):
        if bool(m):
            if slots is None:
                return None
            out[i].append((int(batch.reqs[i].mamba_last_track_seqlen or -1) - pref[i], slots[i:i + 1]))
    for r, slot, t, p in _second(batch):
        out[r].append((t - p, slot))
    return None if any(not 0 < o <= lens[i] for i, ks in enumerate(out) for o, _slot in ks) else out


def _second(batch: Any) -> List[tuple]:
    """(request, slot, position, prefix) of the pass's second kept states, as the scheduler planned them; none where the pass would not write them either (another geometry than the planned one)."""
    tt = getattr(batch, "pdflip_turn_tracks", None)
    if tt is None or not len(tt) or not tt.geometry_matches(len(batch.reqs), [int(x) for x in batch.prefix_lens], [int(x) for x in batch.extend_lens]):
        return []
    return [(int(r), slot, int(t), int(p)) for r, slot, t, p in zip(tt.rows, tt.slots, tt.targets, tt.prefixes)]


def windows(lens: List[int], W: int) -> List[List[tuple]]:
    """Per window the rows it reads: ``(request, first row of it, rows that belong to it alone)``. The first window of a request is its narrow one; all requests end with the last window."""
    n = [-(-t // W) for t in lens]
    N, out = max(n), []
    for j in range(N):
        part = []
        for i, t in enumerate(lens):
            jj = j - (N - n[i])
            if jj < 0:
                continue
            r = t - (n[i] - 1) * W                            # 1..W rows of the narrow one
            part.append((i, 0, r) if jj == 0 else (i, r + (jj - 1) * W, W))
        out.append(part)
    return out


def _way_asked() -> str:
    w = str(os.environ.get(WAY_ENV, "") or "").strip().lower()
    return w if w in ("own", "wide") else ""


def _end(batch: Any, wide: Any) -> int:
    """Behind the last row a wide round of these requests can have."""
    return max(int(p) + int(n) for p, n in zip(batch.prefix_lens, batch.extend_lens)) + wide.W


def ways(worker: Any, batch: Any) -> List[List[Step]]:
    """The ways these rests can be read, the quickest first: in the round's own width, all requests together | one request after the other in the wide round | each request's odd rows in the own width and its
    full wide rounds behind them (their spare rows are the prompt's own next tokens). The wide round only where the cell table and the K/V ring hold all of it."""
    lens, W = [int(x) for x in batch.extend_lens], _rounds_of(worker).W
    out: List[List[Step]] = []
    asked, wide = _way_asked(), wide_round.of(worker.target_worker.model_runner)
    if asked != "wide" and all(n >= W for n in lens):
        out.append([("window", part) for part in windows(lens, W)])
    if wide is not None and asked != "own" and _end(batch, wide) <= wide.table_rows() and wide.fits(_end(batch, wide)):
        alone = [[(i, d, v) for ((_0, d, v),) in windows([n], wide.W)] for i, n in enumerate(lens)]
        out.append([("wide", [x]) for one in alone for x in one])
        if asked != "wide" and any(n > wide.W and n % wide.W for n in lens):
            mixed: List[Step] = []
            for i, n in enumerate(lens):
                odd = n % wide.W if n > wide.W else 0
                mixed += [("window", [(i, d, v)]) for ((_0, d, v),) in (windows([odd], W) if odd else [])]
                mixed += [("wide", [(i, odd + d, v)]) for ((_0, d, v),) in windows([n - odd], wide.W)]
            out.append(mixed)
    # what has not been read LEARN times goes first, the way with the fewest rounds in front: else the first kind that has a price keeps the others from ever getting one (24.12., the 95B: three rests in rounds of 4
    # rows, 7 ms each, and none in one of 32, 14 ms -- the pass won against the wrong round). Not where that takes more than TRY of them: there the known ones say enough.
    def first(way: List[Step]) -> Tuple[bool, float]:
        new = not COST.known(way) and len(way) <= TRY
        return (not new, float(len(way)) if new else float("inf") if COST.of(way) is None else COST.of(way))
    return [way for _f, _k, way in sorted((first(way), k, way) for k, way in enumerate(out))]


# -- the windows ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
_NOT_A_ROUNDS = ("extend_num_tokens", "extend_lens", "prefix_lens", "extend_logprob_start_lens", "extend_input_logprob_token_ids", "top_logprobs_nums", "token_ids_logprobs", "mamba_cow_src_indices",
                 "mamba_cow_dst_indices", "mamba_clear_indices", "mamba_track_indices", "mamba_track_mask", "mamba_track_seqlens", "mamba_track_mask_cpu", "mamba_track_seqlens_cpu", "pdflip_turn_tracks",
                 "input_ids", "out_cache_loc", "spec_info", "capture_hidden_mode")


def _some(t: torch.Tensor, who: List[int], n: int) -> torch.Tensor:
    return t if who == list(range(n)) else t[_dev(who, torch.long, t.device)]


def _window_batch(batch: Any, who: List[int], at: List[int], device: Any) -> Any:
    """The decode-side view of some of the pass's requests, their K/V complete up to ``at``."""
    from flliper.srt.model_executor.forward_batch_info import ForwardMode

    w = copy.copy(batch)
    w.reqs = [batch.reqs[i] for i in who]
    w.forward_mode = ForwardMode.DECODE
    w.req_pool_indices = _some(batch.req_pool_indices, who, len(batch.reqs))   # (per request: these fields, as ScheduleBatch.filter_batch has them)
    if getattr(batch, "req_pool_indices_cpu", None) is not None:
        w.req_pool_indices_cpu = batch.req_pool_indices_cpu[who]
    w.seq_lens_cpu = torch.tensor(at, dtype=getattr(getattr(batch, "seq_lens_cpu", None), "dtype", torch.int64))
    w.seq_lens = _dev(at, batch.seq_lens.dtype, device)
    w.orig_seq_lens = _dev(at, batch.orig_seq_lens.dtype if batch.orig_seq_lens is not None else torch.int32, device)
    w.seq_lens_sum, w.seq_lens_cpu_cache = int(sum(at)), None
    if isinstance(getattr(batch, "multimodal_inputs", None), list):
        w.multimodal_inputs = [batch.multimodal_inputs[i] for i in who]
    w.sampling_info = copy.copy(batch.sampling_info)
    w.has_grammar = w.return_logprob = w.is_extend_in_batch = w.all_extend_in_batch = False
    w.formhp_reads_prompt = True                               # nobody answers with these rows: no round of its requests begins here (formhp_penalties.begin_round)
    for name in _NOT_A_ROUNDS:
        if hasattr(w, name):
            setattr(w, name, None)
    return w


def _commit(worker: Any, win: Any, part: List[tuple], kept: List[List[Tuple[int, torch.Tensor]]], W: int) -> None:
    """The states behind the rows that belong to the prompt, as a decode round commits those behind its accepted ones (the same call: recurrent, conv, the per-layer embeddings' history), and those that are kept
    of rows of this round. A commit keeps one state a request beside its own; each further one is made before it (:func:`_keep_apart`)."""
    runner, device = worker.target_worker.model_runner, worker.device
    clear = getattr(_kv(worker), "clear_unaccepted_c128_draft_states", None)
    if clear is not None:
        clear(win.req_pool_indices, win.seq_lens, _dev([v for _i, _d, v in part], torch.int32, device), W)
    if runner.mambaish_config is None:
        return
    here = [[(o - d - 1, slot) for o, slot in kept[i] if d < o <= d + v] for i, d, v in part]
    places = getattr(getattr(runner.req_to_token_pool, "mamba_pool", None), "verify_places", None)
    if places is not None:                                     # (a wide round: it has written the states it was asked for, and an error if these are others)
        places.check([v - 1 for _i, _d, v in part] + [s for h in here for s, _slot in h])
    for k in range(1, max(len(h) for h in here)):
        _keep_apart(runner, [(n, *h[k]) for n, h in enumerate(here) if len(h) > k], len(part), device)
    tracks = also = None
    if any(here):
        none = _dev([-1], torch.int64, device)
        tracks = torch.cat([h[0][1].reshape(-1).to(device=device, dtype=torch.int64) if h else none for h in here])
        also = _dev([h[0][0] if h else -1 for h in here], torch.int64, device)
    steps = _dev([v - 1 for _i, _d, v in part], torch.int64, device)
    runner.attn_backend.update_mamba_state_after_mtp_verify(last_correct_step_indices=steps, mamba_track_indices=tracks, mamba_steps_to_track=also, model=runner.model)


def _apart(way: List[Step], kept: Optional[List[List[Tuple[int, torch.Tensor]]]], wide: Any) -> List[Step]:
    """A wide round that writes only the states it is asked for (``wide.places``) keeps one on the way beside the one behind its last row (formhp_wide_round.STATES). One whose pool holds every step's record (the Qwen's) keeps
    as many as there are, its way stays. Where the prefix tree keeps more in one of them, it ends behind the first and the rest is another round's."""
    if kept is None or getattr(wide, "places", None) is None:
        return way
    out: List[Step] = []
    for kind, part in way:
        if kind == "wide":
            (i, d, v), = part
            cuts = sorted({o for o, _slot in kept[i] if d < o < d + v})
            while len(cuts) > 1:
                o = cuts.pop(0)
                out.append((kind, [(i, d, o - d)]))
                d, v = o, d + v - o
            part = [(i, d, v)]
        out.append((kind, part))
    return out


def _reach(runner: Any, fb: Any, W: int) -> None:
    """The rotary table holds every row the rounds compute, also those behind the prompt's end: the runner's own margin (``_rope_lazy_batch_margin``) is cut for a round of the drafter's width. Asked with the
    pass's own batch, its end moved on by the widest round -- the real object: the runner reads more of it than its lengths (c27 ended on a stand-in, 24.12.)."""
    if fb.seq_lens_cpu is None:
        return                                                 # (a batch without the host's lengths: every round asks for itself)
    deep = copy.copy(fb)
    deep.seq_lens_cpu = fb.seq_lens_cpu + int(W)
    runner._ensure_rope_cache_for_batch(deep)


def _keep_apart(runner: Any, items: List[Tuple[int, int, torch.Tensor]], b: int, device: Any) -> None:
    """One more kept state of the round that just ran, for some of its ``b`` requests: (the request's place in the round, the step, the slot). The round's commit is made on that slot instead of the request's
    own. Where the pool holds a state for every step it is only another copy. Where it holds the steps' updates (the ring) they are added to the state the round began with: the slot gets that one first, and
    the ring's cursors stand for the real commit as they did."""
    back, pool = runner.attn_backend, runner.req_to_token_pool.mamba_pool
    linear = back.linear_attn_backend
    md, base = linear.forward_metadata, None
    at = _dev([n for n, _s, _slot in items], torch.int64, device)
    to = linear._translate_mamba_indices(torch.cat([slot.reshape(-1) for _n, _s, slot in items]).to(device=device, dtype=torch.int64))
    own = md.mamba_cache_indices[:b]
    slots, steps = torch.full_like(own, -1), torch.full((b,), -1, dtype=torch.int64, device=device)
    slots.index_copy_(0, at, to.to(own.dtype))
    steps.index_copy_(0, at, _dev([s for _n, s, _slot in items], torch.int64, device))
    if getattr(pool.mamba_cache, "intermediate_ssm", None) is None:
        pool.copy_from(own.index_select(0, at).to(torch.int64), to)
        base = pool.replayssm_cache_base.clone()
    linear.forward_metadata = dataclasses.replace(md, mamba_cache_indices=slots)
    try:
        back.update_mamba_state_after_mtp_verify(last_correct_step_indices=steps, mamba_track_indices=None, mamba_steps_to_track=None, model=runner.model)
    finally:
        linear.forward_metadata = md
        if base is not None:
            pool.replayssm_cache_base.copy_(base)


def read(worker: Any, batch: Any, look: Any = None) -> Any:
    """The target's side of this prompt pass, round by round. -> what ``target_worker.forward_batch_generation(batch)`` would have returned. ``look`` (a comparison) takes every row's logits as they come."""
    from flliper.srt import formhp_dstep as _dstep
    from flliper.srt.layers.logits_processor import LogitsProcessorOutput
    from flliper.srt.managers.utils import GenerationBatchResult
    from flliper.srt.model_executor.forward_batch_info import ForwardBatch
    from flliper.srt.speculative.formhp_df_full import no_check_on

    t0 = time.perf_counter()
    rounds, tw = _rounds_of(worker), worker.target_worker
    runner, ids, device, begin = tw.model_runner, batch.input_ids, worker.device, _Mark(worker.device)
    lens, pref, kept = [int(x) for x in batch.extend_lens], [int(x) for x in batch.prefix_lens], _kept(batch)
    first = [sum(lens[:i]) for i in range(len(lens))]          # a request's first row in the pass
    wide = wide_round.of(runner)
    way = _apart(ways(worker, batch)[0], kept, wide)
    tw.set_hicache_consumer(getattr(batch, "hicache_consumer_index", -1))
    fb = ForwardBatch.init_new(batch, runner)                  # the pass's own: the prefix's states now, the sample at the end
    _reach(runner, fb, max(wide.W if kind == "wide" else rounds.W for kind, _part in way))
    runner._maybe_execute_deferred_mamba_cow_and_clear(fb)
    hidden, last, graphs, done = None, [None] * len(lens), 0, collections.deque()
    runs: List[Tuple[str, int, int]] = []                      # (kind, requests, launches): stretches of equal rounds, each timed by itself
    with _dstep.suspended(), no_check_on(runner.decode_cuda_graph_runner):
        for kind, part in way:
            while len(done) >= IN_FLIGHT:
                done.popleft().synchronize()
            if runs and runs[-1][:2] == (kind, len(part)):
                runs[-1] = (kind, len(part), runs[-1][2] + 1)
            else:
                if runs and look is None:
                    COST.note(runs[-1][:2], runs[-1][2], begin, device)
                    begin = _Mark(device)
                runs.append((kind, len(part), 1))
            b, who, W = len(part), [i for i, _d, _v in part], wide.W if kind == "wide" else rounds.W
            rows = _dev([first[i] + min(d + k, lens[i] - 1) for i, d, _v in part for k in range(W)], torch.long, ids.device)      # (behind the prompt's end its last token again: nobody reads those rows)
            win = _window_batch(batch, who, [pref[i] + d for i, d, _v in part], device)
            with wide.around(batch.reqs[who[0]].req_pool_idx, pref[who[0]] + part[0][1], part[0][2], pref[who[0]] + lens[who[0]], rounds.numbers(W),
                             [o - d - 1 for i, d, v in part for o, _slot in (kept[i] if kept is not None else ()) if d < o <= d + v]) if kind == "wide" else contextlib.nullcontext():
                _RUN["launched"] = True
                out, graph = rounds.launch(win, ids.index_select(0, rows).view(b, W))
                _commit(worker, win, part, kept, W)
            graphs += int(graph)
            if hidden is None and out.hidden_states is not None:
                hidden = torch.empty((len(ids), *out.hidden_states.shape[1:]), dtype=out.hidden_states.dtype, device=out.hidden_states.device)
            for n, (i, d, v) in enumerate(part):               # (the next replay writes into these buffers)
                if hidden is not None:
                    hidden[first[i] + d:first[i] + d + v].copy_(out.hidden_states[n * W:n * W + v])
                if d + v == lens[i]:
                    last[i] = out.next_token_logits[n * W + v - 1].clone()
                if look is not None:
                    look.put(first[i] + d, out.next_token_logits[n * W:n * W + v], rounds.full_vocab)
            if ids.is_cuda:
                done.append(torch.cuda.Event())
                done[-1].record()
        while len(done) >= IN_FLIGHT:                          # (the round behind this pass is launched beside one window, not beside two)
            done.popleft().synchronize()
    if _second(batch):
        tt = batch.pdflip_turn_tracks
        tt.done.update(tt.required() if hasattr(tt, "required") else tt.need)      # (recurrent, conv, the per-layer embeddings' history: one commit writes them all)
    if getattr(runner, "war_fastpath_read_done_event", None) is not None:
        runner.war_fastpath_read_done_event = None             # (a round's: what follows here still reads -- the scheduler waits for the whole forward, as behind every prompt pass)
    logits = LogitsProcessorOutput(next_token_logits=rounds.full_vocab(torch.stack(last)), hidden_states=hidden)
    res = GenerationBatchResult(logits_output=logits, can_run_cuda_graph=False)
    res.next_token_ids = runner.sample(logits, fb)
    if look is None:                                           # (a round somebody looks into takes longer)
        COST.note(runs[-1][:2], runs[-1][2], begin, device)
    STATS["passes"] += 1
    STATS["rows"] += sum(lens)
    STATS["windows"] += len(way)
    n = STATS["passes"]
    if n <= 40 or n % 64 == 0:
        ms = lambda x: "-" if x is None else f"{x:.1f}"  # noqa: E731
        logger.info("%s pass=%d reqs=%d rows=%s read in %s (%d of %d launches recorded), %.1f ms on the host thread; the card's clock so far: a round of its own %s ms, a wide one %s ms, a prompt pass of up to %d "
                    "rows %s ms (%s=%s; 0 = a prompt pass)", MARK, n, len(lens), ",".join(map(str, lens)), said(way, rounds.W, wide), graphs, len(way), (time.perf_counter() - t0) * 1e3,
                    ms(COST.least("window", len(lens))), ms(COST.least("wide", 1)), _step(sum(lens)), ms(COST.least("pass", _step(sum(lens)))), ENV, "-" if limit() is None else limit())
    return res


def said(way: List[Step], W: int, wide: Any) -> str:
    n = {k: sum(kind == k for kind, _p in way) for k in ("window", "wide")}
    return " + ".join(f"{c} x {w} rows" for c, w in ((n["window"], W), (n["wide"], wide.W if wide is not None else 0)) if c)


#: whether the rounds of the pass at hand have begun; the error that ended this way for the life of the server
_RUN: Dict[str, Any] = {"launched": False, "off": None}


def _from_the_start(worker: Any, batch: Any) -> bool:
    """Can the pass still answer, now that rounds have run? Its rows overwrite theirs; every request's state has to come out of the prefix tree once more (its copy into the request's slot is part of the pass),
    and no group of the sparse attention's keys may stand open where the prefix ends (they wait in the request's own ring)."""
    runner, dst = worker.target_worker.model_runner, getattr(batch, "mamba_cow_dst_indices", None)
    if runner.mambaish_config is not None and (dst is None or int(dst.numel()) != len(batch.reqs)):
        return False
    kv = _kv(worker)
    return not getattr(kv, "qsa_key_state_buffer_pool", None) or all(int(p) % int(kv.qsa_compress_ratio) == 0 for p in batch.prefix_lens)


def _off(worker: Any, batch: Any, exc: BaseException, back: bool = False) -> None:
    """An error of this way never ends the server: named, off until the next start, the pass answers. (:func:`refusal` lets no prompt in whose start state would be gone then. Should one be here all the same, that
    request alone ends, with the error, and nothing of it goes into the prefix tree: a pass from a state that is not this prompt's would answer wrongly. ``back``: somebody holds that state and puts it back.)"""
    began = _RUN["launched"]
    _RUN["off"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    STATS["failed"] += 1
    lost = began and not back and not _from_the_start(worker, batch)
    logger.error("%s OFF until the next start: %s %s -- %s", MARK, _RUN["off"], "behind its first round" if began else "in front of its first round",
                 "the state its prompt began with is nowhere else: %s with this error" % ("the request ends" if len(batch.reqs) == 1 else "its requests end") if lost else "the prompt pass answers as ever",
                 exc_info=exc)
    if lost:
        from http import HTTPStatus

        from flliper.srt.managers.schedule_batch import FINISH_ABORT

        for r in batch.reqs:
            r.skip_radix_cache_insert = True
            r.to_finish = FINISH_ABORT(f"{MARK}: {_RUN['off']}", HTTPStatus.INTERNAL_SERVER_ERROR, "InternalServerError")


def forward(worker: Any, batch: Any, whole: Any) -> Any:
    """The target forward of a prompt pass: through the windows where they fit, else ``whole(batch)``, the worker's own step as before (each reason counted, and named the first times and every 64th)."""
    begin, _RUN["launched"], asked = _Mark(worker.device), False, dict(vars(batch))
    _answers.begins(batch)
    try:
        why = refusal(worker, batch)
        if why is None:
            if _check_due():
                return check(worker, batch, whole)
            return read(worker, batch)
    except Exception as exc:  # noqa: BLE001 -- named, once
        vars(batch).clear()
        vars(batch).update(asked)                              # (a forward TAKES some of its batch's fields: the pass still needs them)
        _off(worker, batch, exc)
        why = "switched off by an error"
    STATS[why] += 1
    if STATS[why] <= 8 or STATS[why] % 64 == 0:                # (24.12.: named once, and nobody saw that every follow-up took the pass)
        rows, ms = [int(x) for x in batch.extend_lens or ()], lambda x: "not known yet" if x is None else f"{x:.0f} ms"  # noqa: E731
        price = f": {ms(COST.of(ways(worker, batch)[0]))} in rounds, {ms(COST.least('pass', _step(sum(rows))))} in a pass" if why == PRICE else ""
        logger.info("%s not for this pass: %s%s (rows=%s behind %s; no. %d for this reason; taken so far %d)", MARK, why, price, ",".join(map(str, rows)), ",".join(str(int(x)) for x in batch.prefix_lens or ()),
                    STATS[why], STATS["passes"])
    res = whole(batch)
    if batch.forward_mode.is_extend() and batch.reqs and all(int(p) > 0 for p in batch.prefix_lens) and not any(str(r.rid or "").startswith(START_RIDS) for r in batch.reqs):
        COST.note(("pass", _step(sum(batch.extend_lens))), 1, begin, worker.device)      # (what this way is compared with: a pass behind a prefix. The start's own prompts have none: 61 ms where a follow-up takes 103 to 128)
    return res


# -- both ways on the same request -----------------------------------------------------------------------------------------------------------------------------------------------------------------
def _check_left() -> int:
    asked = str(os.environ.get(CHECK_ENV, "") or "").strip()
    if asked != _CHECKED["asked"]:
        _CHECKED["asked"], _CHECKED["left"] = asked, _int(CHECK_ENV, 0)
    return _CHECKED["left"]


def _check_due() -> bool:
    due = _check_left() > 0
    _CHECKED["left"] -= int(due)
    return due


def _leaves(x: Any) -> Iterator[torch.Tensor]:
    if isinstance(x, torch.Tensor):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from _leaves(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from _leaves(v)


def _rel(a: Any, b: Any) -> Tuple[float, int]:
    """The largest relative rms of the parts of ``a`` against those of ``b`` and which part it is (one part = one tensor of a layer or of all)."""
    worst, at = 0.0, -1
    for k, (x, y) in enumerate(zip(_leaves(a), _leaves(b))):
        x, y = x.detach().to("cpu", torch.float64), y.detach().to("cpu", torch.float64)
        r = float((x - y).norm() / y.norm().clamp_min(1e-30))
        if not r <= worst:                                     # (a value that is no number is the worst)
            worst, at = r, k
    return worst, at


def _states(mp: Any, slots: torch.Tensor) -> Tuple[List[torch.Tensor], List[Any]]:
    """What the slots hold, on the host -- a layer at a time (MambaPool.get_cpu_copy takes every layer's rows on the card first: some hundred MiB nobody booked)."""
    return [t[k][slots].cpu() for t in (*mp.mamba_cache.conv, mp.mamba_cache.temporal) for k in range(int(t.shape[0]))], [s.get_cpu_slots(slots) for s in mp._slot_siblings]


def _states_back(mp: Any, slots: torch.Tensor, held: Tuple[List[torch.Tensor], List[Any]]) -> None:
    rows = iter(held[0])
    for t in (*mp.mamba_cache.conv, mp.mamba_cache.temporal):
        for k in range(int(t.shape[0])):
            t[k][slots] = next(rows).to(t.device)
    for s, x in zip(mp._slot_siblings, held[1]):
        s.load_cpu_slots(x, slots)


def _cells(kv: Any, cells: torch.Tensor) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """The K/V of these cells and the keys the sparse attention chooses them by, as numbers (packed rows read back)."""
    rows, geo = list(_leaves(kv.get_cpu_copy(cells))), getattr(getattr(kv, "full_kv_pool", None), "kv_int8_geometry", None)
    if geo is not None:
        from flliper.srt.formhp_kvint8 import dequantize_rows

        rows = [dequantize_rows(t, geo.kv_heads, geo.head_dim, align=16 if geo.pad else 1) for t in rows]
    keys = [b[cells] for b in getattr(kv, "index_k_buffer_pool", None) or ()]                    # (a key a row: the 95B)
    if keys and getattr(kv, "index_fp8", False):
        from flliper.srt.mem_cache.sparse_mqa_kv_pool import dequant_index_rows

        keys = [dequant_index_rows(k, kv.index_head_dim) for k in keys]
    if getattr(kv, "qsa_compressed_k_buffer_pool", None):                                       # (a key a group of rows, written when the group is whole: the Qwen)
        group, n = torch.unique(cells // kv.qsa_compress_ratio, return_counts=True)
        keys = [b[group[n == kv.qsa_compress_ratio]] for b in kv.qsa_compressed_k_buffer_pool]
    return rows, [k.detach().cpu() for k in keys]


def _give_up(where: str, exc: BaseException) -> None:
    """The comparison is an instrument: its own error is named, it stays off until it is asked for anew, the prompt pass answers."""
    _CHECKED["left"] = 0
    STATS["check failed"] += 1
    logger.error("%s CHECK OFF: %s failed (%s: %s) -- the prompt pass answers as ever; %s set to another value asks again", MARK, where, type(exc).__name__, str(exc)[:300], CHECK_ENV, exc_info=exc)


def _seen(worker: Any, slots: torch.Tensor, kept: Optional[torch.Tensor], cells: torch.Tensor) -> tuple:
    """What a way left behind, on the host: (the requests' states, the kept ones or None, K/V, index keys)."""
    mp = worker.target_worker.model_runner.req_to_token_pool.mamba_pool
    return (_states(mp, slots), _states(mp, kept) if kept is not None and kept.numel() else None, *_cells(_kv(worker), cells))


def check(worker: Any, batch: Any, whole: Any) -> Any:
    """The rounds, the pass in two pieces and the pass, each from the same start state; then the pass whose values stand and are returned. Every row of each against that one's (formhp_short_read_check); rounds that lie
    further from it than it lies from itself by more than the limit end this way until the next start. All but the last read a copy of the batch: a forward TAKES some of its fields (ForwardBatch.init_new: whether
    hidden rows are wanted ..). An error of the comparison never ends the server (:func:`_give_up`), one of the rounds is theirs as ever (:func:`_off`)."""
    from flliper.srt.speculative import formhp_short_read_check as C

    held, seen, who, way = None, {}, "the start state", None
    try:
        runner, lens = worker.target_worker.model_runner, [int(x) for x in batch.extend_lens]
        pool, model, cells, nxt = runner.req_to_token_pool, runner.model, batch.out_cache_loc.long(), C.follows(batch.input_ids, lens)
        own = pool.get_mamba_indices(batch.req_pool_indices.long()).long()
        every = pool.translate_mamba_indices(torch.cat([own, *(slot.reshape(-1).to(own) for ks in _kept(batch) for _o, slot in ks)]))
        own, kept = every[:len(lens)], every[len(lens):]
        held, steps = _states(pool.mamba_pool, every), ways(worker, batch)[0]
        way = said(steps, _rounds_of(worker).W, wide_round.of(runner))
        borders = " ".join(str(sum(lens[:i]) + d) for _kind, part in steps for i, d, _v in part)

        def by_pass(rows: Any, a: int, some: Any) -> None:
            with C.head_of(model) as head:
                res = whole(some)
            C.rows_of(rows, a, model, head, res)

        def rounds(rows: Any) -> None:
            try:
                res = read(worker, copy.copy(batch), rows)
                rows.keep(0, res.logits_output.hidden_states)
                rows.close()
            except Exception as exc:  # noqa: BLE001
                if exc is not rows.failed:                     # (the look's own error says nothing about the rounds)
                    _off(worker, batch, exc, back=True)
                raise

        def pieces(rows: Any) -> None:
            for a, b in ((0, C.cut(lens[0])), (C.cut(lens[0]), lens[0])):
                by_pass(rows, a, C.piece(batch, a, b))

        for who, run in (("rounds", rounds), ("pieces", pieces if len(lens) == 1 and C.cut(lens[0]) else None), ("again", lambda rows: by_pass(rows, 0, copy.copy(batch)))):
            if run is None:
                continue
            try:
                rows = C.Rows(nxt)
                run(rows)
                seen[who] = (rows.close(), _seen(worker, own, None if who == "pieces" else kept, cells))
            finally:
                _states_back(pool.mamba_pool, every, held)     # (the start state again, whatever happened)
    except Exception as exc:  # noqa: BLE001
        _give_up(who, exc)
        return whole(batch)
    with C.head_of(model) as head:
        res = whole(batch)
    try:
        p = C.Rows(nxt)
        C.rows_of(p, 0, model, head, res)
        p, left, found = p.close(), _seen(worker, own, kept, cells), {}
        C.is_its_own(p, lens, res)
        part = lambda a, b: "not given" if a is None or b is None else "%.1e (part %d)" % _rel(a, b)  # noqa: E731
        for who, (rows, mine) in seen.items():
            found[who] = C.against(rows, p)
            logger.info("%s CHECK %s rows=%s behind %s%s: %s; relative rms, largest part: states %s, kept states %s, K/V %s, index keys %s", MARK, who, ",".join(map(str, lens)),
                        ",".join(str(int(x)) for x in batch.prefix_lens), f" in {way} (from rows {borders})" if who == "rounds" else "", C.line(found[who], rows, p), *(part(a, b) for a, b in zip(mine, left)))
        text, wrong = C.VERDICT.add(found)
        path = C.record(dict(rows=lens, behind=[int(x) for x in batch.prefix_lens], way=way, borders=borders, verdict=text), seen, p, left)
        logger.info("%s CHECK VERDICT %s; the pass's values are used; row by row: %s", MARK, text, path)
        if wrong is not None:
            _RUN["off"] = f"the rounds do not say what the pass says: {wrong}"
            STATS["wrong"] += 1
            logger.error("%s OFF until the next start: %s (the limit: %s=%g) -- every prompt takes the pass", MARK, _RUN["off"], C.LIMIT_ENV, C.limit())
    except Exception as exc:  # noqa: BLE001
        _give_up("the comparison", exc)
    return res
