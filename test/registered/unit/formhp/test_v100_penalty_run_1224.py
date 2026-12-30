# SPDX-License-Identifier: Apache-2.0
"""v100-1224 (FORMHP-PENALTY-RUN): a request with a penalty stays in the RUN of the DFlash2, and the answer is the one it got before.

A client may send a penalty with every request. The DFlash2's rounds have never counted one: every forward gets the sampling state without its penalizers, and the verify looks for their sum under
a name nobody sets. The RUN asked the scheduler's own state, which still has them, and refused: no request with a penalty could join inside a RUN, and no RUN could start on a changed batch that held one.
Held here with the real classes: what a round in Python does to the logits of such a batch (nothing), that the gate says exactly that for every kind of adjustment there is, and a RUN in which one request
leaves and one with a penalty joins, token for token against the reference."""
from __future__ import annotations

import dataclasses
import importlib.util
import itertools
import logging
import os
import pathlib
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.speculative import dflash_utils as du  # noqa: E402
from flliper.srt.speculative import dflash_worker_v2 as dw  # noqa: E402
from flliper.srt.speculative.spec_info import SpeculativeAlgorithm  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=25, suite="base-a-test-cpu")

HERE = pathlib.Path(__file__).parent


def _load(name):
    spec = importlib.util.spec_from_file_location(f"{name}_for_penalty_run", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PB = _load("test_formhp_penalty_batch_1224")          # a ScheduleBatch as the prefill leaves it, with the sampling state it builds itself
S2 = _load("test_formhp_decodeown_s2_switch_1107")    # the simulated card with the real RUN, the real scheduler loop and one leave + one join inside it
L, _fresh = S2.L, S2._fresh
LEAD = _load("test_formhp_cxxrun_s56_lead_narrow_1106")
VOCAB, BLOCK = PB.VOCAB, 4

PENALTIES = {"repetition": dict(repetition_penalty=1.3), "frequency": dict(frequency_penalty=0.7), "presence": dict(presence_penalty=0.9), "min_new_tokens": dict(min_new_tokens=50, max_new_tokens=60),
             "all of them": dict(repetition_penalty=1.1, frequency_penalty=0.2, presence_penalty=0.3, min_new_tokens=9, max_new_tokens=60)}


@pytest.fixture(autouse=True)
def _args(monkeypatch):
    monkeypatch.setattr(PB.sbi, "get_server_args", lambda: types.SimpleNamespace(enable_deterministic_inference=False, enable_custom_logit_processor=False))


def batch(*params, counted=3):
    """Requests with these sampling parameters, and an answer of ``counted`` tokens the penalizers were told of (more than this drafter's rounds ever tell them)."""
    b = PB.batch(*[PB.Req(f"r{i}", i, **p) for i, p in enumerate(params)])
    b.spec_algorithm = SpeculativeAlgorithm.DFLASH
    for step in range(counted):
        PB.orch(b).cumulate_output_tokens(torch.tensor([(3 + step + i) % VOCAB for i in range(len(params))]))
    return b


def round_in_python(b, overlap):
    """What a round makes of raw verify logits: the scheduler's own isolation around the worker's own adjustment -> (before, after, the gate the round itself asks)."""
    from flliper.srt.managers.scheduler import Scheduler

    logits = torch.randn(len(b.reqs) * BLOCK, VOCAB, generator=torch.Generator().manual_seed(5))
    before = logits.clone()
    own = b.sampling_info
    with Scheduler._forward_isolation(types.SimpleNamespace(record_batch_in_overlap=lambda _b: None), b, overlap=overlap):
        assert b.sampling_info is not own
        du.apply_dflash_verify_logits_adjustments(next_token_logits=logits, sampling_info=b.sampling_info, draft_token_num=BLOCK)
        asked = dw._verify_adjust_noop(b.sampling_info)
    assert b.sampling_info is own
    return before, logits, asked


@pytest.mark.parametrize("overlap", [True, False], ids=["overlap", "no overlap"])
@pytest.mark.parametrize("name", list(PENALTIES))
def test_a_round_in_python_leaves_the_logits_of_a_penalised_request_alone(name, overlap):
    b = batch({}, PENALTIES[name])
    assert PB.orch(b).is_required
    taken_off = PB.penalty_of(b)
    assert (taken_off[1] != 0).any() or name == "repetition", "the penalizers themselves have something to say"
    before, after, asked = round_in_python(b, overlap)
    assert torch.equal(before, after) and asked
    assert dw.round_adjust_noop(b.sampling_info), "so the RUN has nothing to wait for"
    assert not dw._verify_adjust_noop(b.sampling_info), "the question of before, asked of the scheduler's own state"


@pytest.mark.parametrize("overlap", [True, False], ids=["overlap", "no overlap"])
def test_the_gate_says_what_the_round_does(monkeypatch, overlap):
    """Every combination of a penalty, a bias and a custom processor: the RUN takes the batch exactly when a round in Python would not touch the logits."""
    monkeypatch.setattr(du, "apply_custom_logit_processor", lambda logits, si, num_tokens_in_batch=1: logits.sub_(1.0))
    seen = set()
    for penalty, bias, custom in itertools.product(PENALTIES.values(), (None, {"4": 2.5}), (False, True)):
        b = batch({}, dict(penalty, **({"logit_bias": bias} if bias else {})))
        b.sampling_info.has_custom_logit_processor = custom
        before, after, _asked = round_in_python(b, overlap)
        assert dw.round_adjust_noop(b.sampling_info) == torch.equal(before, after) == (bias is None and not custom), (penalty, bias, custom)
        seen.add(torch.equal(before, after))
    assert seen == {True, False}


def test_a_vocabulary_mask_still_keeps_the_round_in_python():
    b = batch({}, PENALTIES["presence"])
    assert dw.round_adjust_noop(dataclasses.replace(b.sampling_info, vocab_mask=torch.zeros(1))) is False
    assert dw.round_adjust_noop(None) and dw._verify_adjust_noop(None)


def test_a_changed_batch_with_a_penalty_finds_its_recordings(monkeypatch):
    st, ct, dff = LEAD._run(monkeypatch)
    got = st._lead_keys(batch({}, PENALTIES["all of them"]), ct, dff, 2)
    assert not isinstance(got, str), got
    assert st._lead_keys(batch({}, {"logit_bias": {"4": 2.5}}), ct, dff, 2) == "sampling_adjust"


# ------------------------------------------------------------------------------------------------------------------------------------------- one leaves, one with a penalty joins, inside the RUN
def _with_states(monkeypatch, running, joining):
    """The simulated world, its two batches with sampling states of the real class (greedy: the world draws no numbers)."""
    greedy = dict(temperature=0.0)
    init = S2.SwitchStub.__init__

    def states(self, world, join_batch, join_at):
        join_batch.sampling_info = batch(dict(greedy, **joining)).sampling_info
        init(self, world, join_batch, join_at)

    monkeypatch.setattr(S2.SwitchStub, "__init__", states)
    make = S2.SBatch.__init__

    def born(self, reqs, *a, **k):
        make(self, reqs, *a, **k)
        if len(reqs) == 2:
            self.sampling_info = batch(dict(greedy, **running), greedy).sampling_info

    monkeypatch.setattr(S2.SBatch, "__init__", born)


def _answers(L, monkeypatch, running, joining):
    with monkeypatch.context() as m:
        _with_states(m, running, joining)
        s, w, c = S2._run(L, m)
    try:
        st = s.__dict__["_cxxrun"]
        S2._replay(s.log, {0: (5, 100), 1: (9, 200), 2: (13, 150)}, pre_rounds=len(w.py_rounds))
        return [list(r.out) for r in (*w.reqs_all, c)], st, w.run.counts.copy()
    finally:
        os.close(w.pipe_r)
        w.pipe_w.close()


@pytest.mark.parametrize("running, joining", [({}, PENALTIES["presence"]), (PENALTIES["all of them"], {}), (PENALTIES["repetition"], PENALTIES["min_new_tokens"])],
                         ids=["the one that joins", "one that is running", "both"])
def test_a_request_with_a_penalty_joins_inside_the_run_and_every_answer_is_the_plain_one(L, monkeypatch, running, joining):  # noqa: F811
    got, st, counts = _answers(L, monkeypatch, running, joining)
    assert st.joins == 1 and st.leaves >= 1 and counts.get("switch_activated", 0) >= 1, (st.joins, st.leaves, counts, st.leave_refused)
    assert not any(k.startswith("switch_join_unsupported") or "sampling_adjust" in k for k in st.leave_refused), st.leave_refused
    assert min(map(len, got)) > 20


@pytest.mark.parametrize("stops, moves", [(4, False), (5, True)])
def test_no_run_goes_on_with_recordings_of_a_table_that_has_moved(L, monkeypatch, stops, moves):  # noqa: F811
    """The card counts, and the request that joins inside the RUN brings more stop tokens than the table is wide: it is made wider, somewhere else, and the recorded rounds would go on reading where it was -- its min_new_tokens would have
    no effect, or another request's. So the composition is refused by name, the RUN ends, and none begins on those recordings; the table that was left stands for the rounds under way. MUTANT: the move is not made known; the old table is
    given back at once."""
    from flliper.srt.speculative import formhp_penalties as pen
    from flliper.srt.speculative import formhp_round_record as rrec

    monkeypatch.setenv("FLLIPER_FORMHP_PENALTY", "1")
    monkeypatch.setattr(pen, "STOPS", 4)
    monkeypatch.setitem(pen._ACTIVE, "pool", None)
    pool = pen.install(9, 64, "cpu")
    before = pool.stops
    init, worlds = S2.SwitchStub.__init__, []

    def recorded(self, world, join_batch, join_at):
        """The rounds that count penalties are recorded too, and every recording knows where the buffers were."""
        tail = world.run.tail_fn()
        tail.last_fm = world.fm
        for k, e in list(tail.entries.items()):
            tail.entries[(*(tuple(k) + (None,) * 5)[:5], "pen")] = e
            e.fingerprint = (0, rrec.realloc_generation())
        plain = types.SimpleNamespace(repetition_penalty=1.0, frequency_penalty=0.0, presence_penalty=0.0, min_new_tokens=0, logit_bias=None)
        for r in (*world.reqs_all, *join_batch.reqs):
            r.sampling_params, r.output_ids, r.extend_batch_idx, r.retraction_count = types.SimpleNamespace(**{**vars(r.sampling_params), **vars(plain)}), r.out, 1, 0
        joining = join_batch.reqs[0]
        joining.sampling_params.min_new_tokens, joining.sampling_params.stop_token_ids = 500, set(range(40, 40 + stops))
        worlds.append(world)
        init(self, world, join_batch, join_at)

    monkeypatch.setattr(S2.SwitchStub, "__init__", recorded)
    generation = rrec.realloc_generation()
    s, w, c = S2._run(L, monkeypatch)
    try:
        st = s.__dict__["_cxxrun"]
        assert (pool.stops is not before) == moves == (rrec.realloc_generation() > generation) and pool.stops[7].tolist()[:stops] == list(range(40, 40 + stops))
        if moves:
            assert any(k.startswith("switch_fingerprint") for k in st.leave_refused) and w.run.counts.get("switch_activated", 0) == 0 and not any(7 in rows for rows in w.rows_seen), (st.leave_refused, w.run.counts)
            assert any(t is before for t in pool._left) and before.tolist() == [[-1] * 4] * 9                 # the rounds under way have read it to their end
        else:
            assert st.joins == 1 and w.run.counts.get("switch_activated", 0) >= 1 and any(7 in rows for rows in w.rows_seen), (st.leave_refused, w.run.counts)
    finally:
        os.close(w.pipe_r)
        w.pipe_w.close()


def test_a_bias_is_still_refused_before_anything_is_merged(L, monkeypatch):  # noqa: F811
    _got, st, _counts = _answers(L, monkeypatch, {}, dict(presence_penalty=0.5, logit_bias={"4": 2.5}))
    assert st.joins == 0 and any(k.startswith("switch_join_unsupported") for k in st.leave_refused), st.leave_refused


# ------------------------------------------------------------------------------------------------------------------------------------------- it is said
def test_a_request_whose_penalty_is_not_counted_is_named_when_it_arrives(caplog):
    ask = lambda **p: du.validate_dflash_request(types.SimpleNamespace(rid="r7", return_logprob=False, return_hidden_states=False, sampling_params=PB.SamplingParams(**p)), True, SpeculativeAlgorithm.DFLASH)  # noqa: E731
    with caplog.at_level(logging.INFO, logger=du.logger.name):
        assert ask() is None and ask(repetition_penalty=1.0, frequency_penalty=0.0, presence_penalty=0.0, min_new_tokens=0) is None
        assert not caplog.messages, "nothing asked, nothing said"
        assert ask(presence_penalty=0.5, repetition_penalty=1.05) is None
    (line,) = caplog.messages
    assert line.startswith("FORMHP-PENALTY rid=r7 repetition_penalty=1.05 presence_penalty=0.5: not counted while the answer is written")
