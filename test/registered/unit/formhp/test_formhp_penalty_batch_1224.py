"""24.12., the request with ``presence_penalty`` ended the Qwen's server: ``AttributeError: 'NoneType' object has no attribute 'reqs'`` (penaltylib/orchestrator.py, out of
``ScheduleBatch.merge_batch``). The penalizers ask their batch for its requests through a weak reference; a switch inside the RUN (one request leaves or joins) makes a NEW batch object whose
sampling state was a shallow copy, so they went on naming the old one, and that is released.

Real classes throughout: ScheduleBatch, SamplingBatchInfo, the four penalizers, formhp_df_switch.successor_batch. CPU only.

Two kinds of test: what a switch leaves behind (red before the fix), and the way without a RUN -- the 95B's and the 422B's, whose worker offers none -- where the running batch stays one object
(green before and after: that way never could end the server)."""
import copy
import gc
import logging
import weakref
from types import SimpleNamespace

import pytest
import torch

from flliper.srt.managers import schedule_batch as sb
from flliper.srt.sampling import sampling_batch_info as sbi
from flliper.srt.sampling.sampling_params import SamplingParams
from flliper.srt.speculative import formhp_df_switch as sw
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

VOCAB = 11


class Req:
    def __init__(self, rid, slot, seqlen=5, **params):
        self.rid, self.slot, self.seqlen = rid, slot, seqlen
        self.sampling_params = SamplingParams(**params)
        self.tokenizer = SimpleNamespace(additional_stop_token_ids=None, eos_token_id=2)
        self.output_ids, self.finished_reason, self.done = [], None, False
        self.custom_logit_processor = self.grammar = None
        self.return_logprob = False

    def finished(self):
        return self.done


@pytest.fixture(autouse=True)
def _args(monkeypatch):
    monkeypatch.setattr(sbi, "get_server_args", lambda: SimpleNamespace(enable_deterministic_inference=False, enable_custom_logit_processor=False))


def batch(*reqs):
    """A batch as the prefill leaves it, with the sampling state it builds itself."""
    b = sb.ScheduleBatch(reqs=list(reqs), model_config=SimpleNamespace(is_encoder_decoder=False), device="cpu")
    b.req_pool_indices = torch.tensor([r.slot for r in reqs]); b.req_pool_indices_cpu = b.req_pool_indices.clone()
    b.seq_lens = torch.tensor([r.seqlen for r in reqs]); b.orig_seq_lens = b.seq_lens.to(torch.int32); b.seq_lens_cpu = b.seq_lens.clone()
    b.sampling_info = sbi.SamplingBatchInfo.from_schedule_batch(b, VOCAB)
    return b


def orch(b):
    return b.sampling_info.penalizer_orchestrator


def penalty_of(b, *tokens):
    """What the penalties take off each row's logits once every row has written the token named for it."""
    for step in tokens:
        orch(b).cumulate_output_tokens(torch.tensor(step))
    logits = torch.zeros(len(b.reqs), VOCAB)
    orch(b).apply(logits)
    return logits


def after_the_switch(leaves=(0,), join=None, n=2):
    """The scheduler's running batch once a RUN has switched: the successor, the old object released (the consumer is past it)."""
    old = batch(*[Req(f"r{i}", i) for i in range(n)])
    gone = weakref.ref(old)
    new = sw.successor_batch(old, [i for i in range(n) if i not in leaves], join)
    del old
    gc.collect()
    assert gone() is None, "the old batch must be released for the case to be the server's"
    return new


# -- after a switch in the RUN ----------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("params", [dict(presence_penalty=0.5), dict(frequency_penalty=0.5), dict(repetition_penalty=1.3), dict(min_new_tokens=4)], ids=lambda p: next(iter(p)))
def test_a_request_with_a_penalty_joins_after_one_has_left_inside_the_run(params):
    run = after_the_switch()
    run.merge_batch(batch(Req("user", 7, **params)))
    assert [r.rid for r in run.reqs] == ["r1", "user"] and len(run.sampling_info) == 2
    assert orch(run).is_required and orch(run).batch is run


def test_the_penalty_meets_its_own_row_and_no_other():
    run = after_the_switch()
    run.merge_batch(batch(Req("user", 7, presence_penalty=0.5)))
    want = torch.zeros(2, VOCAB)
    want[1, 3] = want[1, 4] = -0.5
    assert torch.equal(penalty_of(run, [3, 3], [3, 4]), want)


def test_a_request_that_came_in_by_the_switch_and_one_with_a_penalty_behind_it():
    run = after_the_switch(leaves=(), join=batch(Req("joined", 5)))
    run.merge_batch(batch(Req("user", 7, presence_penalty=0.5)))
    assert [r.rid for r in run.reqs] == ["r0", "r1", "joined", "user"]
    want = torch.zeros(4, VOCAB)
    want[3, 6] = -0.5
    assert torch.equal(penalty_of(run, [6, 6, 6, 6]), want)


def test_the_successor_counts_its_own_requests_while_the_old_batch_still_lives():
    """The consumer keeps the old object for the rounds before the switch: asked through it, the penalizers would count its three requests for the successor's one."""
    old = batch(Req("r0", 0), Req("r1", 1), Req("r2", 2))
    new = sw.successor_batch(old, [2], None)
    new.merge_batch(batch(Req("user", 7, presence_penalty=0.5)))
    assert penalty_of(new, [1, 1]).shape == (2, VOCAB)
    assert orch(old) is not orch(new) and orch(old).batch is old and not orch(old).is_required
    assert [r.rid for r in old.reqs] == ["r0", "r1", "r2"]


def test_what_was_counted_comes_along_and_the_old_batch_does_not_hear_of_the_rest():
    old = batch(Req("r0", 0, presence_penalty=0.5), Req("r1", 1, frequency_penalty=0.25))
    before = penalty_of(old, [3, 4])
    new = sw.successor_batch(old, [0, 1], None)
    now = penalty_of(new, [5, 4])
    assert now[0, 3] == now[0, 5] == -0.5 and now[1, 4] == -0.5
    logits = torch.zeros(2, VOCAB)
    orch(old).apply(logits)
    assert torch.equal(logits, before)


def test_the_list_of_custom_parameters_is_the_successors_own():
    old = batch(Req("r0", 0), Req("r1", 1))
    old.sampling_info.custom_params = [None, {"k": 1}]
    new = sw.successor_batch(old, [0, 1], None)
    new.sampling_info.custom_params.extend([None])
    assert old.sampling_info.custom_params == [None, {"k": 1}]


# -- any other way that takes a batch's place ------------------------------------------------------------------------------------------------------------------------------------------
def exchanged(old):
    """A batch object made the way successor_batch made it before: whoever writes the next such way."""
    new = copy.copy(old)
    new.reqs = list(old.reqs)
    new.sampling_info = copy.copy(old.sampling_info)
    return new


@pytest.mark.parametrize("lives", [True, False])
def test_a_merge_and_a_filter_ask_the_batch_they_work_on(lives, caplog):
    old = batch(Req("r0", 0), Req("r1", 1), Req("r2", 2, presence_penalty=0.5))
    new = exchanged(old)
    if not lives:
        del old
        gc.collect()
    with caplog.at_level(logging.WARNING, logger=sb.logger.name):
        new.filter_batch(keep_indices=[0, 1])          # the penalised one leaves: nobody needs a penalty any more
        assert not orch(new).is_required and orch(new).batch is new
        new.merge_batch(batch(Req("user", 7, presence_penalty=0.5)))
    want = torch.zeros(3, VOCAB)
    want[2, 3] = -0.5
    assert torch.equal(penalty_of(new, [3, 3, 3]), want)
    said = [r.getMessage() for r in caplog.records if "FORMHP-PENALTY-BATCH" in r.getMessage()]
    assert len(said) == 1 and ("another batch with 3" if lives else "a released batch") in said[0]


@pytest.mark.parametrize("lives", [True, False])
def test_a_merge_is_the_first_thing_that_happens_to_an_exchanged_batch(lives):
    old = batch(Req("r0", 0), Req("r1", 1), Req("r2", 2))
    new = exchanged(old)
    new.reqs, new.sampling_info.temperatures = new.reqs[:2], new.sampling_info.temperatures[:2]
    new.req_pool_indices, new.seq_lens = new.req_pool_indices[:2], new.seq_lens[:2]
    if not lives:
        del old
        gc.collect()
    new.merge_batch(batch(Req("user", 7, presence_penalty=0.5)))
    want = torch.zeros(3, VOCAB)
    want[2, 3] = -0.5
    assert torch.equal(penalty_of(new, [3, 3, 3]), want)


def test_the_batch_that_is_merged_in_is_asked_through_itself_too():
    """The running batch has a penalty, the one that comes in has none: its penalizers are prepared at the merge, from ITS requests."""
    run, old = batch(Req("user", 7, presence_penalty=0.5)), batch(Req("r0", 0), Req("r1", 1), Req("r2", 2))
    last = exchanged(old)
    last.reqs = last.reqs[:2]
    last.sampling_info.temperatures = last.sampling_info.temperatures[:2]
    last.req_pool_indices, last.seq_lens = last.req_pool_indices[:2], last.seq_lens[:2]
    run.merge_batch(last)
    want = torch.zeros(3, VOCAB)
    want[0, 3] = -0.5
    assert torch.equal(penalty_of(run, [3, 3, 3]), want)


def test_the_ordinary_way_says_nothing(caplog):
    run = batch(Req("r0", 0), Req("r1", 1))
    mine = orch(run)
    with caplog.at_level(logging.WARNING, logger=sb.logger.name):
        run.filter_batch(keep_indices=[1])
        run.merge_batch(batch(Req("user", 7, presence_penalty=0.5)))
    assert orch(run) is mine and not [r for r in caplog.records if "FORMHP-PENALTY-BATCH" in r.getMessage()]


# -- without a RUN: the 95B's and the 422B's way ---------------------------------------------------------------------------------------------------------------------------------------
def next_batch(running, last):
    """What Scheduler.get_next_batch_to_run does with the two (scheduler.py, "Merge the new batch into the running batch"; the finished ones leave by update_running_batch's filter_batch)."""
    running.filter_batch()
    last.filter_batch()
    if last.is_empty():
        return running
    if running.is_empty():
        return last
    running.merge_batch(last)
    return running


def end(*reqs):
    for r in reqs:
        r.done = True


@pytest.mark.parametrize("ending", [(), (0,), (1,), (0, 1)], ids=["both-stay", "first-ends", "second-ends", "both-end"])
def test_without_a_run_a_penalised_request_meets_a_batch_whose_requests_are_ending(ending):
    reqs = [Req("r0", 0), Req("r1", 1)]
    running = next_batch(sb.ScheduleBatch(reqs=[]), batch(*reqs))
    gc.collect()
    end(*[reqs[i] for i in ending])                    # an abort ends a request the same way: finished before the next batch is formed
    running = next_batch(running, batch(Req("user", 7, presence_penalty=0.5)))
    gc.collect()
    n = 3 - len(ending)
    assert len(running.reqs) == n and orch(running).batch is running and orch(running).is_required
    want = torch.zeros(n, VOCAB)
    want[-1, 3] = -0.5
    assert torch.equal(penalty_of(running, [3] * n), want)


@pytest.mark.parametrize("first_to_end", [0, 1], ids=["the-penalised-one-ends", "the-plain-one-ends"])
def test_without_a_run_two_at_once_one_with_a_penalty_and_one_without(first_to_end):
    pair = [Req("with", 0, presence_penalty=0.5), Req("without", 1)]
    running = next_batch(sb.ScheduleBatch(reqs=[]), batch(*pair))
    want = torch.zeros(2, VOCAB)
    want[0, 3] = -0.5
    assert torch.equal(penalty_of(running, [3, 3]), want)
    end(pair[first_to_end])
    running = next_batch(running, batch(Req("again", 7, presence_penalty=0.25), Req("plain", 8)))
    gc.collect()
    assert [r.rid for r in running.reqs] == [pair[1 - first_to_end].rid, "again", "plain"] and orch(running).batch is running
    want = torch.zeros(3, VOCAB)
    want[1, 4] = -0.25
    if first_to_end == 1:
        want[0, 3] = want[0, 4] = -0.5                 # what the one that stays had written before still counts
    assert torch.equal(penalty_of(running, [4, 4, 4]), want)
