# SPDX-License-Identifier: Apache-2.0
"""FORMHP-ROUNDS-AHEAD: the scheduler's side of a model that launches its rounds one behind the other (models/deepseek_v41_ahead: why, and what holds the numbers right).

Such a request's decode steps do not go through the worker: :func:`step` asks the model for the tokens behind the last one: it waits for the round it is in and launches the next one before it
returns. Where the runtime's lists of token slots are in host RAM (mem_cache/host_lists) all tokens of a round are handed over in one step, for every request that decodes; else one after the other, for one request. Nothing is sampled, copied or waited for a second time, so nothing a step does queues behind the round on the card. The result is on the host when the step returns and is
taken over in the same iteration (:func:`at_once`): the scheduler sees the end of an answer before it plans the next step, and no round is computed for a step nobody wants. A round that ran ahead
of a stop string is waited for there (:func:`behind`): beside a prompt's pass and at rest there is no round on the card, as before.

WHO GOES THIS WAY. A batch whose every token depends on nothing but its row of logits: any temperature, top-k, top-p, min-p. With a grammar, a penalty, a bias, a logit processor, or log probabilities asked for by
one of its requests, the scheduler samples token by token and its rounds are launched by it, as before. Decided whenever the batch is made of other requests than in the step before.

``FLLIPER_FORMHP_ROUNDS_AHEAD`` = 1 (default) | 0 (the scheduler launches every round); ``FLLIPER_FORMHP_ROUNDS_WHOLE`` = 1 (default) | 0 (a request that decodes alone gets its tokens one a step, as before;
several get a round's at once in either case). Both also in the switch file, for the next request."""

from __future__ import annotations

import dataclasses
import itertools
import logging
import os
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from flliper.srt import formhp_table_gate as _gate
from flliper.srt import projection as _projection
from flliper.srt.mem_cache import host_lists

logger = logging.getLogger(__name__)

MARK, ENV = "FORMHP-ROUNDS-AHEAD", "FLLIPER_FORMHP_ROUNDS_AHEAD"
ENV_WHOLE = "FLLIPER_FORMHP_ROUNDS_WHOLE"
HELD, NONE, AT_ONCE, TOKENS = "_formhp_rounds_ahead", "_formhp_rounds_ahead_none", "_formhp_at_once", "_formhp_tokens"
COUNT: Dict[str, int] = {}


def on() -> bool:
    return os.environ.get(ENV, "1").strip().lower() not in ("0", "false", "off", "no")


def whole_on() -> bool:
    return os.environ.get(ENV_WHOLE, "1").strip().lower() not in ("0", "false", "off", "no")


def not_plain(batch: Any, whole: bool = False) -> Optional[str]:
    """Why the tokens of this batch cannot be drawn from the rows of a round alone; None = they can. ``whole``: a step may bring a request several of them."""
    if len(batch.reqs) != 1 and not whole:
        return "several requests"
    s = batch.sampling_info
    if getattr(batch, "has_grammar", False) or any(getattr(r, "grammar", None) is not None for r in batch.reqs) or any(g is not None for g in s.grammars or ()) or s.vocab_mask is not None:
        return "grammar"
    if batch.return_logprob or getattr(batch, "return_hidden_states", False):
        return "log probabilities or hidden states asked for"
    if s.has_custom_logit_processor or s.logit_bias is not None:
        return "logit processor or bias"
    if getattr(s.penalizer_orchestrator, "is_required", False) or s.acc_additive_penalties is not None or s.acc_scaling_penalties is not None:
        return "penalty"
    return "seed" if s.sampling_seed is not None else None


def stops(r: Any) -> set:
    """The token ids that end this request (``Req._check_token_based_finish``)."""
    if r.sampling_params.ignore_eos:
        return set()
    out = set(r.sampling_params.stop_token_ids or ()) | set(r.eos_token_ids or ())
    t = getattr(r, "tokenizer", None)
    if t is not None:
        out |= {t.eos_token_id} | set(getattr(t, "additional_stop_token_ids", None) or ())
    return out


def _a_row_each(t: torch.Tensor, whose: Sequence[int]) -> torch.Tensor:
    """``t`` [requests, ...] for every row of a round, ``whose`` = the request each row is of; by work of the card alone."""
    out = torch.cat([t[k: k + 1].expand(len(list(rows)), *t.shape[1:]) for k, rows in itertools.groupby(whose)])
    _still_read(t)
    return out


def _still_read(t: torch.Tensor) -> None:
    """The scheduler's ``t`` is read on this thread's stream, behind the round that is under way: 20 to 30 ms from now. It was made on the scheduler's own stream, and there its memory is somebody else's as soon as nobody holds it: an
    answer ends, ``SamplingBatchInfo.filter_batch`` puts smaller tensors in its place, and the next small one there may be written over it before it has been read. Memory with this mark is given out again when the stream is past here."""
    if t.is_cuda:
        t.record_stream(torch.cuda.current_stream(t.device))


class Decode:
    """The decode of a batch's requests. ``ahead`` None: it goes the scheduler's way. ``whole``: a step takes all of a round's tokens. The methods up to :meth:`late` are the model's hooks
    (``deepseek_v41_ahead.Ahead``)."""

    def __init__(self, sched: Any, batch: Any, ahead: Any, whole: bool = False):
        self.sched, self.reqs, self.ahead, self.whole = sched, list(batch.reqs), ahead, whole
        self.at = self.said = self.read_done = None
        self.cut = False                                 # the last step's tokens were more than there were slots for
        self.by_row = False                              # the strengths are written row by row, in front of every launch (:meth:`rows`)
        if ahead is None:
            return
        self.runner = sched.tp_worker.model_runner
        self.graphs, self.ctx = self.runner.decode_cuda_graph_runner, int(self.runner.model.fixed.ctx)
        self.takes(batch)

    @property
    def req(self) -> Any:
        """The only request, where there is one."""
        return self.reqs[0]

    def takes(self, batch: Any) -> None:
        """What is known of the batch's requests, in their order."""
        self.reqs, self.info, self.infos, self.stops, self.whose = list(batch.reqs), batch.sampling_info, {}, [stops(r) for r in batch.reqs], None

    def prepare(self) -> None:
        self.graphs.prepare_round()

    def launch(self, rung: int, launched: Any = None, posted: Any = None, begun: Any = None, out: Any = None) -> Optional[int]:
        fs = self.sched.forward_stream
        fs.wait_stream(self.sched.schedule_stream)       # tables the scheduler's thread has changed since the last launch
        if self.read_done is None:
            self.read_done = torch.cuda.Event()
        self.read_done.record(fs)                        # a round reads nothing the scheduler writes: what it writes next waits for nothing behind this
        return self.graphs.launch_round(rung, launched, posted, begun, out)

    def conversation(self, i: int) -> Tuple[Any, Any, Any]:
        """The conversation of request ``i``: (which request, its prompt, what it has said so far)."""
        r = self.reqs[i]
        return r.rid, r.origin_input_ids, r.output_ids

    def rows(self, whose: List[int], more: int = 0) -> None:
        """The next round's rows are these requests' (by their place in the batch): each is computed with its own strength, and drawn from by its own sampler. ``more`` rows behind them are a prompt's that has the same strength
        (:meth:`goes_on`): said as well, for what stands there is the strength of whoever had these rows last."""
        self.whose, self.by_row = tuple(whose), True
        _projection.before_run(SimpleNamespace(reqs=[self.reqs[i] for i in whose] + [self.reqs[whose[-1]]] * more))

    def once_more(self, rung: int, whose: List[int]) -> None:
        """What :meth:`rows` and :meth:`launch` look up, for nothing (deepseek_v41_ahead.Ahead._once_more)."""
        _projection.offered(SimpleNamespace(reqs=[self.reqs[i] for i in whose]))
        self.graphs.round_key(rung)

    #: ways to share a round's rows among the requests whose numbers are kept on the card, four small tensors each
    WAYS = 256

    def draw(self, logits: torch.Tensor) -> torch.Tensor:
        """The tokens the requests draw from rows of logits, all of them in one call of the sampler."""
        from flliper.srt.layers.logits_processor import LogitsProcessorOutput

        n = int(logits.shape[0])
        whose = self.whose if self.whose is not None else (0,) * n
        if whose not in self.infos:
            # Nothing comes from the host here: a copy out of its memory may wait for all this thread's stream has been given (``torch.tensor(.., device=)`` does), and that is the round launched right before this: 20 to 30 ms, with the
            # drafter's launch behind them. With one conversation there are a handful of ways to share a round's rows, with four of them hundreds: every fourth or fifth round had a new one.
            i = self.info
            if len(self.infos) >= self.WAYS:
                self.infos.clear()
            self.infos[whose] = dataclasses.replace(i, penalizer_orchestrator=None, **{k: _a_row_each(getattr(i, k), whose) for k in ("temperatures", "top_ps", "top_ks", "min_ps")})
        take = getattr(self.runner.model, "take_rows", None)
        got = None if take is None or self.info.is_all_greedy else take(logits, self.infos[whose])          # (its drafts may have been drawn: a row takes the one behind it, or says another token)
        return got if got is not None else self.runner.sampler(LogitsProcessorOutput(next_token_logits=logits), self.infos[whose], False, None, None, None)

    def heat(self, i: int) -> float:
        """The temperature request ``i`` draws its tokens with, 0 = it takes the likeliest one (which stands in its parameters as top-k 1, at a temperature of 1)."""
        p = self.reqs[i].sampling_params
        return 0.0 if int(p.top_k) == 1 else max(0.0, float(p.temperature))

    def filters(self, n: int) -> Optional[Tuple[Any, ...]]:
        """(temperature, top-k, top-p, min-p) of the requests a round's ``n`` rows are of, a row each, on the card, and whether one of them cuts at all; None = no request of the batch has a temperature."""
        i = self.info
        if i.is_all_greedy:
            return None
        whose = self.whose if self.whose is not None else (0,) * n
        return (*(_a_row_each(getattr(i, k).reshape(-1), whose) for k in ("temperatures", "top_ks", "top_ps", "min_ps")), bool(i.need_top_k_sampling or i.need_top_p_sampling or i.need_min_p_sampling))

    def ends(self, tokens: List[int], at: int, i: int = 0) -> bool:
        """These tokens end the answer of request ``i``, as far as ids and counts say it: no further round is launched for it unless it is asked for. (A stop string is found by the scheduler.)"""
        r = self.reqs[i]
        return bool(r.to_finish) or at >= self.ctx or len(r.output_ids) + len(tokens) >= r.sampling_params.max_new_tokens or not self.stops[i].isdisjoint(tokens)

    def goes_on(self, i: int, scale: Optional[float] = None) -> bool:
        """Request ``i``, which stands still while a prompt is read, goes on behind it, and is computed with the strength ``scale`` (None = nobody has one). (Not one the pool had no room for: it has
        no slot any more, and is read again from its prompt.)"""
        r = self.reqs[i]
        return not r.finished() and r.req_pool_idx is not None and (scale is None or _projection.scale_of(r) == scale)

    # THE SLOTS OF A ROUND'S TOKENS. The scheduler looks before every step whether each request can have one more, and pauses one where that is not so. A round brings up to sixteen, and all beyond the first are asked for at once when it
    # is taken over (mem_cache/host_lists.more): a pool that cannot give them raises, in the middle of a decode, for everybody. So a round is only as wide as there are slots, a step brings a second one where both have room, and what
    # there is no slot for after all (a prompt came in meanwhile) is not taken over: the model goes on from the last token that was.
    def _slots(self) -> int:
        """Slots the pool can give out beside a page for every request, what the tree would give up counted in."""
        from flliper.srt.mem_cache.common import payable_size

        tree = self.sched.tree_cache
        pool = tree.token_to_kv_pool_allocator
        return payable_size(pool) + int(tree.evictable_size()) - len(self.reqs) * int(pool.page_size)

    def another(self) -> bool:
        """There is room for the most two rounds bring every request."""
        return self._slots() >= 2 * len(self.reqs) * int(self.runner.model.fixed.wide)

    def most(self, owed: int = 0) -> Optional[int]:
        """Tokens a request may have in the round that is launched now; ``owed`` = those of the round before, which have no slots yet. None = as many as a round has."""
        each = (self._slots() - owed) // max(1, len(self.reqs))
        return None if each >= int(self.runner.model.fixed.wide) else max(1, each)

    def _more(self, batch: Any, got: List[List[int]]) -> List[List[int]]:
        """The slots of a step's tokens, or of as many of them as there are slots for: one each in any case, the scheduler has seen to that. -> the tokens that have one"""
        from flliper.srt.mem_cache.common import PrefillOutOfPages

        self.cut, had = False, got
        if sum(len(t) - 1 for t in got) > self._slots():
            got = self._short(got, 1 + max(0, self._slots() // len(got)))
        try:
            host_lists.more(batch, [len(t) - 1 for t in got])
        except PrefillOutOfPages:                        # (the tree has given up less than it said)
            got = self._short(got, 1)
        self.cut = got is not had
        return got

    @staticmethod
    def _short(got: List[List[int]], most: int) -> List[List[int]]:
        n = COUNT["short of slots"] = COUNT.get("short of slots", 0) + 1
        out = [t[:most] for t in got]
        if n in (1, 10, 100, 1000):
            logger.warning("%s the pool has no slots for a round's tokens (%d such steps so far): %d of %d are taken over, the others are computed again when there is room", MARK, n, sum(map(len, out)), sum(map(len, got)))
        return out

    @staticmethod
    def late(left: Optional[float] = None) -> None:
        from flliper.srt.formhp_graph_window import late_switch

        late_switch(left)

    # -- the scheduler's
    def _given(self, i: int, at: int) -> int:
        """The token at ``at`` as the scheduler has it: behind a prompt the one its pass was sampled for."""
        r = self.reqs[i]
        if r.output_ids and len(r.origin_input_ids) + len(r.output_ids) == at + 1:
            return int(r.output_ids[-1])
        return int(self.sched.future_map.output_tokens_buf[int(r.req_pool_idx)])

    def step(self, batch: Any) -> Any:
        places = [int(n) - 1 for n in batch.seq_lens_cpu.tolist()]
        with self.sched.forward_stream_ctx:
            if not self.by_row:
                _projection.before_batch(batch)          # FORMHP-PROJECTION: the strength the recorded rounds read; written when another request's stands there, and then no round runs
            if self.whole:
                got = self._cut(self.ahead.round([(at, self._given(i, at)) for i, at in enumerate(places)]))
            else:
                self.said = self.ahead.token(places[0], self.said if self.at == places[0] else self._given(0, places[0]))
                got = [[self.said]]
        if self.whole:
            got = self._more(batch, got)
        self.at = places[0] + 1
        return self._result(batch, got)

    def _cut(self, got: List[List[int]]) -> List[List[int]]:
        """An answer ends with the first token that ends it, whatever the round computed behind that; and with as many as it may have."""
        out = []
        for r, stop, tokens in zip(self.reqs, self.stops, got):
            most = max(1, r.sampling_params.max_new_tokens - len(r.output_ids))
            end = next((k + 1 for k, t in enumerate(tokens) if t in stop), len(tokens))
            out.append(tokens[: min(end, most)])
        return out

    def _result(self, batch: Any, got: List[List[int]]) -> Any:
        from flliper.srt.layers.logits_processor import LogitsProcessorOutput
        from flliper.srt.managers.utils import GenerationBatchResult

        self.runner.war_fastpath_read_done_event = self.read_done
        out = GenerationBatchResult(logits_output=LogitsProcessorOutput(next_token_logits=None), next_token_ids=torch.tensor([t[-1] for t in got]), can_run_cuda_graph=True)
        if self.whole:
            setattr(out, TOKENS, got)
            out.num_correct_drafts = sum(len(t) for t in got) - len(got)      # (what the step brought beside a token for each request, as the runtime counts it)
        setattr(out, _gate.ATTR, self.ahead.end)         # the partners' word for the table of THIS round, not of the one launched since
        setattr(out, AT_ONCE, True)
        batch.input_ids = None
        return out

    def close(self, hold: bool = False) -> None:
        """``hold``: these requests go on behind a prompt. (Not from where the last round ended, if there were no slots for all of its tokens.)"""
        if self.ahead is not None:
            with self.sched.forward_stream_ctx:
                self.ahead.land(hold and self.whole and not self.cut)
                self._leave_tokens()

    def _leave_tokens(self) -> None:
        """Whoever decodes on does it from its last token, and where the scheduler samples the next one it looks for that where its own steps leave it (``overlap_utils.resolve_forward_inputs``): a round launched from here
        never writes there."""
        on = [r for r in self.reqs if r.req_pool_idx is not None and r.output_ids and not r.finished()]
        if on:
            relay = self.sched.future_map
            relay.stash_bonus_tokens(torch.tensor([int(r.req_pool_idx) for r in on]), torch.tensor([int(r.output_ids[-1]) for r in on], dtype=torch.int64, device=relay.output_tokens_buf.device))


def tokens_of(result: Any) -> Optional[List[List[int]]]:
    """The tokens a step brought each of its requests, where it may be more than one."""
    return getattr(result, TOKENS, None)


def _open(sched: Any, batch: Any) -> Optional[Decode]:
    model = getattr(getattr(getattr(sched, "tp_worker", None), "model_runner", None), "model", None)
    if not hasattr(model, "rounds_ahead"):
        sched.__dict__[NONE] = True                      # (every other model: one look, then one dict read a batch)
        return None
    ahead, whole = model.rounds_ahead, host_lists.here(getattr(batch, "req_to_token_pool", None)) and (len(batch.reqs) > 1 or whole_on())
    why = "switched off" if not on() else "no recorded rounds" if ahead is None else not_plain(batch, whole)
    states = [model._states.get(int(r.req_pool_idx)) for r in batch.reqs] if why is None else []
    if why is None and (any(st is None for st in states) or model._round is not None and not whole):
        why = "its decode has begun"
    COUNT[why or "ahead"] = COUNT.get(why or "ahead", 0) + 1
    if COUNT[why or "ahead"] == 1:
        logger.info("%s %s (%s=0 = the scheduler launches every round)", MARK,
                    "ON: the next round goes out as soon as the card has named the tokens of the last one, the scheduler takes them over beside it"
                    + (f", all of a round's at once ({ENV_WHOLE}=0: one a step where one request decodes)" if whole else "") if why is None else f"a request's rounds are launched by the scheduler: {why}", ENV)
    d = Decode(sched, batch, ahead if why is None else None, whole)
    if why is not None and hasattr(model, "draw_heat"):          # (the scheduler's sampler takes the rows of its rounds and knows nothing of drawn drafts: they are the likeliest tokens again)
        with sched.forward_stream_ctx:
            for r in batch.reqs:
                st = model._states.get(int(r.req_pool_idx))
                if st is not None:
                    model.draw_heat(st.talk, 0.0)
            if ahead is not None:
                ahead.take_back()                            # (tokens held back over a prompt: these rounds begin where the scheduler is)
    if why is None:
        with sched.forward_stream_ctx:
            if whole:
                model.rounds_over()
            ahead.begin(states if whole else states[0], d)
    return d


def _same(d: Decode, batch: Any) -> bool:
    return len(batch.reqs) == len(d.reqs) and all(a is b for a, b in zip(batch.reqs, d.reqs))


def _some(d: Decode, batch: Any) -> bool:
    """The batch is made of requests that were in it before, and of no other."""
    return d.ahead is not None and d.whole and bool(batch.reqs) and all(any(r is o for o in d.reqs) for r in batch.reqs)


def step(sched: Any, batch: Any) -> Any:
    """In front of every batch the scheduler runs beside its own work. A result = this decode step's tokens; None = the batch runs as ever (and no round of another request is on the card)."""
    if sched.__dict__.get(NONE):
        return None
    d, decodes = sched.__dict__.get(HELD), bool(batch.forward_mode.is_decode() and batch.reqs)
    if d is not None and not (decodes and _same(d, batch)):
        if decodes and _some(d, batch):                  # some are over, the others go on: so do their rounds
            d.takes(batch)
            d.ahead.only([d.runner.model._states[int(r.req_pool_idx)] for r in batch.reqs], d)
        else:
            d.close(hold=not decodes)
            d = sched.__dict__[HELD] = None
    if d is None and decodes:
        d = sched.__dict__[HELD] = _open(sched, batch)
    return d.step(batch) if d is not None and d.ahead is not None else None


def at_once(result: Any) -> bool:
    """The result is on the host: it is taken over in the iteration that made it."""
    return bool(getattr(result, AT_ONCE, False))


def behind(sched: Any, batch: Any) -> None:
    """At the end of an iteration: is the request over, or gone from the batch, nothing of it stays on the card."""
    d = sched.__dict__.get(HELD)
    if d is not None and (batch is None or all(r.finished() for r in d.reqs) or not _same(d, batch) and not _some(d, batch)):
        d.close()
        sched.__dict__[HELD] = None
