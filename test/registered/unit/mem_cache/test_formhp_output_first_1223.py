# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223 (FORMHP-OUTPUT-FIRST): the tokens of a result leave first, the cache hears of them behind that -- and whoever asks next finds the tree as it was before.

The real tree with the operation's settings (EAGLE bigram keys, the extra buffer's tracked states), real requests, the real result functions and the real streamer; only the card is missing: a pass "writes" its rows into
the request's table as the scheduler does. One conversation: a prompt, its answer round by round, the next question with a few new tokens.
* the first token is out before the prompt is in the tree, the last tokens before the request is released; with the switch off it is the other way round;
* (a) the next question is there the moment the last tokens are out: it resumes where it did with the old order, never from zero, never from half a booking; mutant: a scheduler that took it up INSIDE the output;
* (b) the booking is declined (no slot) or fails behind the first token: the answer goes on to its end, every row and every slot comes back, only the entry is missing; mutant: without the guard the scheduler dies;
  a failure inside the insert is raised as ever;
* the idle step's two walks wait for a rest of 0.3 s, and sixty seconds at the latest where the questions never leave one.
"""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

import types
from array import array
from unittest import mock

import pytest
import torch

from flliper.srt.disaggregation.utils import DisaggregationMode
from flliper.srt.managers.scheduler import Scheduler
from flliper.srt.managers.scheduler_components import batch_result_processor as brp
from flliper.srt.managers.scheduler_components import output_first as of
from flliper.srt.managers.scheduler_components.output_streamer import SchedulerOutputStreamer
from flliper.srt.mem_cache.unified_cache_components import mamba_component as mc
from flliper.srt.speculative.spec_info import SpeculativeAlgorithm

from test_formb_repeat_prompt_resume_1221 import _Op, _states

ENV = "FLLIPER_FORMHP_OUTPUT_FIRST"


class P(brp.SchedulerBatchResultProcessor):
    """The real result functions; what asks for a worker or for the state's track is answered here."""

    def _is_weightless_worker(self): return False
    def _is_form_a_worker(self): return False
    def _normalize_decode_outputs(self, **kw): return kw["next_token_ids"], None
    def _maybe_update_reasoning_tokens(self, *a, **k): return None
    def _mamba_prefix_cache_update(self, *a, **k): return None


class World:
    def __init__(self, monkeypatch, on=True, seen=None):
        monkeypatch.setenv(ENV, "1" if on else "0")
        self.op = _Op(monkeypatch, end_mark=False)
        self.cache, self.alloc, self.pool = self.op.cache, self.op.allocator, self.op.pool
        self.sent, self.on_send = [], None
        sa = types.SimpleNamespace(disaggregation_decode_enable_offload_kvcache=False, enable_metrics=False, enable_hisparse=False, tp_prefill_max_tokens=0, stream_interval=1,
                                   speculative_algorithm=None, enable_request_time_stats_logging=False)
        out = SchedulerOutputStreamer(send_to_detokenizer=types.SimpleNamespace(send_output=self._send), tree_cache=self.cache, ps=types.SimpleNamespace(dp_rank=0, attn_tp_rank=0), server_args=sa,
                                      is_generation=True, spec_algorithm=SpeculativeAlgorithm.NONE, disaggregation_mode=DisaggregationMode.NULL, enable_hicache_storage=lambda: False)
        self.free = {"kv": self.alloc.available_size(), "mamba": self.pool.mamba_allocator.available_size()}
        monkeypatch.setattr(brp, "get_server_args", lambda: types.SimpleNamespace(enable_mamba_extra_buffer_lazy=lambda: False))
        self.proc = P(is_generation=True, disaggregation_mode=DisaggregationMode.NULL, enable_overlap=True, enable_overlap_mlx=False, server_args=sa, model_config=types.SimpleNamespace(is_encoder_decoder=False),
                      token_to_kv_pool_allocator=self.alloc, tree_cache=self.cache, hisparse_coordinator=None, req_to_token_pool=self.pool, decode_offload_manager=None, metrics_collector=mock.MagicMock(),
                      metrics_reporter=types.SimpleNamespace(num_generated_tokens=0, gen_tokens_total=0, forward_ct_decode=0, report_decode_stats=lambda *a, **k: None, report_prefill_stats=lambda *a, **k: None,
                                                             update_spec_metrics=lambda *a, **k: None),
                      draft_worker=None, model_worker=types.SimpleNamespace(), logprob_result_processor=mock.MagicMock(), output_streamer=out, abort_request=lambda *a, **k: None, kv_session_offload=None)

    def _send(self, o):
        ids = [list(x) for x in (o.output_ids or [])]
        self.sent.append(types.SimpleNamespace(rids=list(o.rids), ids=ids, states=_states(self.cache), done=[r is not None for r in o.finished_reasons], kv=self.alloc.available_size()))
        if self.on_send is not None:
            self.on_send(o)

    # ---- one request, as the scheduler drives it
    def ask(self, rid, prompt, new=8):
        r = self.op.req(rid, prompt)
        r.sampling_params.max_new_tokens = new
        r.sampling_params.ignore_eos = True
        r.sampling_params.normalize(None)
        r.stream, r.inflight_middle_chunks, r.is_retracted, r.eos_token_ids = True, 0, False, None
        r.tokenizer = None
        r.time_stats = mock.MagicMock()
        return r

    def _write(self, r, end, track):
        start = r.extend_range.end if getattr(r, "extend_range", None) is not None else len(r.prefix_indices)
        start = max(start, len(r.prefix_indices))
        self.pool.write((r.req_pool_idx, slice(start, end)), self.alloc.alloc(end - start))
        r.set_extend_range(start, end)
        r.kv_committed_len = r.kv_allocated_len = end
        r.mamba_last_track_seqlen = track

    def prefill(self, r, token, track):
        self._write(r, len(r.origin_input_ids), track)
        b = types.SimpleNamespace(reqs=[r], return_logprob=False, spec_algorithm=SpeculativeAlgorithm.NONE, decoding_reqs=None, prefill_stats=None, dp_cooperation_info=None, batch_size=lambda: 1)
        self.proc.process_batch_result_prefill(b, types.SimpleNamespace(copy_done=None, routed_experts_output=None, indexer_topk_output=None, logits_output=types.SimpleNamespace(
            customized_info=None, hidden_states=None), next_token_ids=torch.tensor([token]), extend_input_len_per_req=None, extend_logprob_start_len_per_req=None, can_run_cuda_graph=False))

    def round(self, r, tokens, track):
        end = len(r.origin_input_ids) + len(r.output_ids) - 1 + len(tokens)
        self._write(r, end, track)
        r.full_untruncated_fill_ids = array("q", list(r.origin_input_ids) + list(r.output_ids) + list(tokens))
        b = types.SimpleNamespace(reqs=[r], return_logprob=False, spec_algorithm=SpeculativeAlgorithm.NONE, batch_size=lambda: 1)
        self.proc.process_batch_result_decode(b, types.SimpleNamespace(copy_done=None, routed_experts_output=None, indexer_topk_output=None, logits_output=types.SimpleNamespace(customized_info=None, hidden_states=None),
                                              next_token_ids=[list(tokens)], can_run_cuda_graph=False, num_correct_drafts=0, speculative_num_draft_tokens=None, num_block_accept_tokens=None, num_cap_tokens=None))

    def answer(self, r, first, rest, tracks):
        self.prefill(r, first, tracks[0])
        for t, tr in zip(rest, tracks[1:]):
            self.round(r, t, tr)

    def all_back(self):
        """Every row and every slot is free or in the tree; the tree given back too, nothing is left."""
        self.cache.evict(brp_evict(10 ** 6))
        return self.alloc.available_size() == self.free["kv"] and self.pool.mamba_allocator.available_size() == self.free["mamba"]


def brp_evict(n):
    from flliper.srt.mem_cache.base_prefix_cache import EvictParams

    return EvictParams(num_tokens=n, mamba_num=n)


PROMPT = list(range(700, 740))


def _talk(w):
    """A prompt of 40, an answer of 8 (three rounds), the next question on top; -> the two requests."""
    r = w.ask("a", PROMPT)
    w.answer(r, 9000, [[9001, 9002, 9003], [9004, 9005, 9006, 9007]], tracks=(37, 42, 46))
    assert r.finished()
    q = w.ask("b", PROMPT + [9000 + i for i in range(8)] + [5, 6, 7])
    return r, q


@pytest.mark.parametrize("on", [True, False])
def test_the_token_is_out_before_the_tree_knows_and_the_tree_ends_up_the_same(monkeypatch, on):
    w = World(monkeypatch, on)
    r, q = _talk(w)
    first, last = w.sent[0], w.sent[-1]
    assert first.ids == [[9000]] and last.done == [True]
    assert first.states == ([] if on else [37])                                    # the prompt's state: behind the token / in front of it
    assert (46 in last.states) == (not on)                                         # the turn's end: the same
    assert [t for s in w.sent for t in s.ids[0]] == [9000 + i for i in range(8)]
    assert len(q.prefix_indices) == 46 and _states(w.cache) == [37, 46]            # what the next question finds does not depend on the order


def test_the_next_question_is_there_before_the_booking_is_done(monkeypatch):
    """(a) The client asks again the moment it has the last tokens. The scheduler reads its messages after the result -- the booking is done by then."""
    w = World(monkeypatch)
    inbox = []
    w.on_send = lambda o: inbox.append("b") if o.finished_reasons[0] is not None else None
    r = w.ask("a", PROMPT)
    w.prefill(r, 9000, 37)
    w.round(r, [9001, 9002, 9003], 42)
    n = len(inbox)
    w.round(r, [9004, 9005, 9006, 9007], 46)
    assert n == 0 and inbox == ["b"]                                               # it is there, unread ...
    assert len(w.ask("b", PROMPT + [9000 + i for i in range(8)] + [5]).prefix_indices) == 46


def test_mutant_a_scheduler_that_takes_it_up_inside_the_output_misses_the_turn(monkeypatch):
    w = World(monkeypatch)
    got = []
    w.on_send = lambda o: got.append(len(w.ask("b", PROMPT + [9000 + i for i in range(8)] + [5]).prefix_indices)) if o.finished_reasons[0] is not None else None
    r = w.ask("a", PROMPT)
    w.answer(r, 9000, [[9001, 9002, 9003], [9004, 9005, 9006, 9007]], tracks=(37, 42, 46))
    assert got == [37]                                                             # the prompt's state only: nine tokens more than needed are computed again -- the order inside the scheduler is what counts


def _fail(monkeypatch, what):
    """The state's component fails for the unfinished booking: it has no slot (its own way to say no), or it raises."""
    real = mc.MambaComponent._prepare_for_caching_req_impl
    calls = []

    def f(self, req, insert_params, token_ids_len, is_finished):
        if not is_finished:
            calls.append(req.rid)
            if what == "raises":
                raise RuntimeError("no such slot")
            insert_params.mamba_value = None
            return 0
        return real(self, req, insert_params, token_ids_len, is_finished)

    monkeypatch.setattr(mc.MambaComponent, "_prepare_for_caching_req_impl", f)
    return calls


@pytest.mark.parametrize("what", ["declines", "raises"])
def test_a_booking_that_fails_behind_the_first_token_costs_the_entry_and_nothing_else(monkeypatch, what):
    w = World(monkeypatch)
    calls = _fail(monkeypatch, what)
    r = w.ask("a", PROMPT)
    w.prefill(r, 9000, 37)
    assert calls == ["a"] and w.sent[0].ids == [[9000]] and _states(w.cache) == []            # the token is out, the entry is missing
    w.round(r, [9001, 9002, 9003], 42)
    w.round(r, [9004, 9005, 9006, 9007], 46)
    assert r.finished() and [t for s in w.sent for t in s.ids[0]] == [9000 + i for i in range(8)]
    q = w.ask("b", PROMPT + [9000 + i for i in range(8)] + [5])
    assert len(q.prefix_indices) == 46                                                       # the turn's end was booked by its own release
    w.cache.dec_lock_ref(q.last_node)
    q.prefix_indices, q.cache_protected_len = q.prefix_indices[:0], 0
    w.pool.free_mamba_cache(q)
    w.pool.free(q)
    assert w.all_back()


def test_mutant_without_the_guard_the_scheduler_dies_with_the_token_out(monkeypatch):
    w = World(monkeypatch)
    _fail(monkeypatch, "raises")
    monkeypatch.setattr(type(w.cache), "_prepare_or_decline", lambda self, comp, req, p, n, fin: comp.prepare_for_caching_req(req=req, insert_params=p, token_ids_len=n, is_finished=fin))
    with pytest.raises(RuntimeError, match="no such slot"):
        w.prefill(w.ask("a", PROMPT), 9000, 37)
    assert w.sent[0].ids == [[9000]]


def test_a_failure_inside_the_insert_is_raised_as_ever(monkeypatch):
    w = World(monkeypatch)
    monkeypatch.setattr(type(w.cache), "insert", mock.Mock(side_effect=AssertionError("half a node")))
    with pytest.raises(AssertionError, match="half a node"):
        w.prefill(w.ask("a", PROMPT), 9000, 37)


def test_a_request_that_ends_with_its_first_token(monkeypatch):
    w = World(monkeypatch)
    r = w.ask("a", PROMPT, new=1)
    w.prefill(r, 9000, 37)
    assert w.sent[0].done == [True] and w.sent[0].states == [] and _states(w.cache) == [37] and r.req_pool_idx is None


def test_the_release_stays_inside_the_free_group(monkeypatch):
    w = World(monkeypatch)
    log = []
    a = w.alloc
    begin, end, free = a.free_group_begin, a.free_group_end, a.free
    monkeypatch.setattr(a, "free_group_begin", lambda: (log.append("begin"), begin())[1])
    monkeypatch.setattr(a, "free_group_end", lambda: (log.append("end"), end())[1])
    monkeypatch.setattr(a, "free", lambda x: (log.append("free"), free(x))[1])
    w.on_send = lambda o: log.append("out")
    r = w.ask("a", PROMPT)
    w.prefill(r, 9000, 37)
    w.round(r, [9001, 9002, 9003], 42)
    del log[:]
    w.round(r, [9004, 9005, 9006, 9007], 46)
    assert log[:2] == ["begin", "out"] and "free" in log[2:log.index("end")]          # (the group's own free stands behind its end)


@pytest.mark.parametrize("what", ["switch", "p_d_group", "hisparse", "offload", "sessions", "disaggregated"])
def test_where_the_output_reads_the_tree_it_is_booked_first(monkeypatch, what):
    w = World(monkeypatch, on=what != "switch")
    sa, p = w.proc.server_args, w.proc
    assert (of.later(p) is None) == (what == "switch")
    if what == "p_d_group": sa.tp_prefill_max_tokens = 4096
    if what == "hisparse": sa.enable_hisparse = True
    if what == "offload": sa.disaggregation_decode_enable_offload_kvcache = True
    if what == "sessions": object.__setattr__(p, "kv_session_offload", object())
    if what == "disaggregated": object.__setattr__(p, "disaggregation_mode", DisaggregationMode.DECODE)
    assert of.later(p) is None


# ---- the idle step's walks -------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def idle(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr("flliper.srt.managers.scheduler.time.monotonic", lambda: now[0])
    s = Scheduler.__new__(Scheduler)
    s.__dict__.update(_formhp_solo=True, idle_sleeper=types.SimpleNamespace(work_seq=0))
    return s, now


def test_the_walks_wait_for_a_rest(idle):
    s, now = idle
    s._idle_checks_due()
    s.idle_sleeper.work_seq += 1                                                   # an answer ended
    got = []
    for _ in range(10):
        got.append(s._idle_checks_due())
        now[0] += 0.07
    assert got == [False] * 5 + [True] * 5


def test_where_no_rest_ever_comes_they_run_after_a_minute(idle):
    """An agent that asks again 40 ms after every answer: a batch every 0.25 s, three idle steps between."""
    s, now = idle
    ran, t0 = [], now[0]
    while now[0] - t0 < 200:
        s.idle_sleeper.work_seq += 1
        now[0] += 0.21
        for _ in range(3):
            if s._idle_checks_due(): ran.append(now[0] - t0)
            now[0] += 0.013
    assert len(ran) == 3 and all(59.9 < b - a < 60.6 for a, b in zip([0.0] + ran, ran))


@pytest.mark.parametrize("what", ["switch", "not_solo", "no_sleeper"])
def test_elsewhere_every_idle_step_as_before(idle, monkeypatch, what):
    s, _ = idle
    if what == "switch": monkeypatch.setenv("FLLIPER_FORMHP_IDLE_CHECK_AFTER_MS", "0")
    if what == "not_solo": s._formhp_solo = False
    if what == "no_sleeper": s.idle_sleeper = None
    assert s._idle_checks_due() and s._idle_checks_due()
