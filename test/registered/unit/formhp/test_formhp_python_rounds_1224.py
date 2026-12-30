"""nemochonk-1224 (FORMHP-PYROUNDS): the log says which of a request's rounds ran outside the C++ round engine, what sent them there and whose fault it was.

1343 rounds of the real requests had run in Python, the DEFECT line said "penalty" and no more, and a request's own last
line said nothing. Real classes: the MTP's tail stage refuses the round, the streamer hands the count on, the detokenizer passes it, the front writes it.
Every docstring names the MUTANT that turns the test red."""
from __future__ import annotations

import logging
import re
import types

import pytest

torch = pytest.importorskip("torch")

from flliper.srt.disaggregation.utils import DisaggregationMode  # noqa: E402
from flliper.srt.managers import detokenizer_manager as DM  # noqa: E402
from flliper.srt.managers import multi_tokenizer_mixin as MT  # noqa: E402
from flliper.srt.managers import tokenizer_manager as TM  # noqa: E402
from flliper.srt.managers.scheduler_components.output_streamer import _GenerationStreamAccumulator  # noqa: E402
from flliper.srt.sampling.sampling_params import SamplingParams  # noqa: E402
from flliper.srt.speculative import formhp_cxx_tail as ct  # noqa: E402
from flliper.srt.speculative import formhp_mtp_cxx_tail as mt  # noqa: E402
from flliper.srt.speculative import formhp_python_rounds as pyr  # noqa: E402
from flliper.srt.speculative.spec_info import SpeculativeAlgorithm  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


class Proc:
    """A processor of a client's own."""


def _req(rid, **k):
    sp = SamplingParams(max_new_tokens=16, **k.pop("sp", {}))
    return types.SimpleNamespace(rid=rid, sampling_params=sp, custom_logit_processor=k.get("proc"), return_logprob=k.get("logprob", False), return_hidden_states=k.get("hidden", False),
                                 grammar=k.get("grammar"), spec_verify_ct=0)


def _ctx(reqs, **si):
    info = types.SimpleNamespace(is_all_greedy=True, acc_additive_penalties=None, acc_scaling_penalties=None, logit_bias=None, has_custom_logit_processor=False, custom_logit_processor=None, vocab_size=64)
    info.__dict__.update(si)
    n = len(reqs)
    b = types.SimpleNamespace(reqs=reqs, sampling_info=info, has_grammar=any(r.grammar is not None for r in reqs), return_logprob=any(r.return_logprob for r in reqs),
                              return_hidden_states=any(r.return_hidden_states for r in reqs), mamba_track_indices=None, seq_lens=torch.zeros(n), req_pool_indices=torch.arange(n))
    lo = types.SimpleNamespace(next_token_logits=torch.zeros(4 * n, 64), hidden_states=torch.zeros(4 * n, 8))
    vi = types.SimpleNamespace(draft_token_num=4, draft_token=torch.zeros(4 * n, dtype=torch.int64), grammar=next((r.grammar for r in reqs if r.grammar is not None), None))
    fwd = types.SimpleNamespace(verify_input=vi, bs=n, logits_output=lo, vocab_mask=None, wl_worker=False, can_run_cuda_graph=True)
    return mt.MtpRoundCtx.of(b, fwd, None, 0.0)


def _tail(**w):
    ct.reset_defect_for_tests()
    return mt.MtpCxxTail(types.SimpleNamespace(speculative_num_draft_tokens=4, speculative_num_steps=3, topk=w.get("topk", 1)))


def _rounds(tail, ctx, n=1):
    for _ in range(n):
        for r in ctx.batch.reqs:
            r.spec_verify_ct += 1
        assert tail.round(ctx, None) is None       # refused: the caller runs the stretch in Python


def _defect(caplog):
    return [re.search(r"reason=(\S+) .* what=(\S+) rid=(\S+) ", m).groups() for m in caplog.messages if "DEFECT python_round" in m]


T = torch.zeros(1, 64)
CASES = [
    ("penalty", dict(sp={"repetition_penalty": 1.1}), dict(acc_additive_penalties=T, acc_scaling_penalties=T), "acc_additive_penalties,acc_scaling_penalties(repetition)"),
    ("penalty", dict(sp={"frequency_penalty": 0.2, "min_new_tokens": 5}), dict(acc_additive_penalties=T), "acc_additive_penalties(frequency,min_new_tokens)"),
    ("penalty", dict(sp={"logit_bias": {"4711": -100}}), dict(logit_bias=T), "logit_bias(logit_bias)"),
    ("logit_processor", dict(proc="Proc"), dict(has_custom_logit_processor=True, custom_logit_processor={1: (Proc(), T)}), "Proc"),
    ("logprob", dict(logprob=True), {}, "-"),
    ("hidden", dict(hidden=True), {}, "-"),
]


@pytest.mark.parametrize("why,mine,info,what", CASES, ids=[f"{c[0]}-{i}" for i, c in enumerate(CASES)])
def test_the_line_names_the_field_and_the_request_that_brought_it(caplog, why, mine, info, what):
    """MUTANT: the line names the batch's first request, whoever brought it."""
    caplog.set_level(logging.INFO)
    a, b, c = _req("harmlos"), _req("schuld", **mine), _req("auch-harmlos")
    _rounds(_tail(), _ctx([a, b, c], **info), 3)
    assert _defect(caplog) == [(why, what, "schuld")]
    assert not any("4711" in m or "-100" in m for m in caplog.messages)
    b.spec_verify_ct = 5
    assert (pyr.text(a), pyr.text(b), pyr.text(c)) == ("3/3 why=batch_peer", f"3/5 why={why}", "3/3 why=batch_peer")


def test_several_that_bring_it_are_counted_and_a_value_of_the_server_is_named(caplog):
    """MUTANT: the topk of the server is not named; the +n is left out."""
    caplog.set_level(logging.INFO)
    pen = dict(sp={"presence_penalty": 0.5})
    _rounds(_tail(), _ctx([_req("a", **pen), _req("b"), _req("c", **pen)], acc_additive_penalties=T))
    _rounds(_tail(topk=4), _ctx([_req("d")]))
    assert _defect(caplog) == [("penalty", "acc_additive_penalties(presence)", "a+1"), ("topk", "4", "-")]


def test_a_reason_of_the_round_is_nobodys_fault(caplog):
    """A round whose verify had no graph: every request of it counts the reason itself. MUTANT: batch_peer for all of them."""
    caplog.set_level(logging.INFO)
    reqs = [_req("a"), _req("b", sp={"frequency_penalty": 0.1})]
    pyr.note("verify_eager", types.SimpleNamespace(reqs=reqs))
    pyr.note("grammar_backend", types.SimpleNamespace(reqs=reqs))      # no request of the batch has a grammar the counter could see
    assert [pyr.text(r) for r in reqs] == ["2/0 why=grammar_backend"] * 2
    assert pyr.what("verify_eager", types.SimpleNamespace(reqs=reqs, sampling_info=None)) == ("-", "-")
    g = _req("g", grammar=Proc())
    assert pyr.what("grammar_backend", types.SimpleNamespace(reqs=[reqs[0], g], sampling_info=None)) == ("Proc", "g")


def test_the_most_frequent_reason_is_named():
    """MUTANT: the last one, or the first."""
    r = _req("a", sp={"frequency_penalty": 0.1})
    b = types.SimpleNamespace(reqs=[r])
    for why, n in (("warmup", 2), ("penalty", 9), ("verify_eager", 3)):
        for _ in range(n):
            pyr.note(why, b)
    r.spec_verify_ct = 20
    assert pyr.text(r) == "14/20 why=penalty"
    r.spec_verify_ct = 13                                          # the round under way when the answer ended is no round of it (MUTANT: 14/13)
    assert pyr.text(r) == "13/13 why=penalty"


def test_the_boots_own_rounds_are_no_defect_with_the_mtp_either(caplog):
    """The stage of the MTP never told ``_no`` which batch it was: the warm phases' rounds counted as live Python rounds (warmup:64 on every Nano boot). MUTANT: as it was."""
    from flliper.srt import formhp_cxxwarm as cw

    caplog.set_level(logging.INFO)
    rid = next(x for x in ("formhp-cxxwarm-greedy-bs1-0", "formhp-cxxwarm-x") if cw.is_warm_rid(x))
    _rounds(_tail(), _ctx([_req(rid, sp={"frequency_penalty": 0.1})], acc_additive_penalties=T))
    assert _defect(caplog) == [] and any("python_round warm reason=penalty" in m for m in caplog.messages)


def _accumulated(reqs):
    acc = _GenerationStreamAccumulator(return_logprob=False, return_hidden_states=False, return_routed_experts=False, return_indexer_topk=False, spec_algorithm=SpeculativeAlgorithm.NONE,
                                       disaggregation_mode=DisaggregationMode.NULL, default_stream_interval=1, default_force_stream_interval=1, get_cached_tokens_details=lambda r: None)
    for r in reqs:
        r.http_worker_ipc = r.finished_len = r.time_stats = r.multimodal_inputs = r.customized_info = None
        r.finished_output, r.stream, r.output_ids, r.output_ids_through_stop, r.decoded_text, r.origin_input_ids = False, False, [1, 2], [1, 2], "", [7]
        r.send_token_offset = r.send_output_token_logprobs_offset = r.send_decode_id_offset = r.reasoning_tokens = r.cached_tokens = r.retraction_count = 0
        r.mm_image_tokens = r.mm_audio_tokens = r.mm_video_tokens = 0
        r.finished = lambda r=r: r.finished_reason is not None
        r.init_incremental_detokenize = lambda r=r: (r.output_ids, 0)
        r.finished_reason = types.SimpleNamespace(to_json=lambda: {"type": "stop"}) if r.done else None
        acc.accept(req=r)
    return acc.to_payload(dp_rank=0, is_idle_batch=False)


def test_the_count_reaches_the_requests_last_line():
    """Scheduler -> detokenizer -> front, also through the way of several front processes. MUTANT: one of the hands drops the field; a request that is still running hands it on."""
    a, b, c = _req("a", sp={"repetition_penalty": 1.1}), _req("b"), _req("c")
    a.done, b.done, c.done = True, True, False
    for r in (a, b, c):
        r.spec_verify_ct = 9
    for _ in range(7):
        pyr.note("penalty", types.SimpleNamespace(reqs=[a, c]))
    out = _accumulated([a, b, c])
    assert out.python_rounds == ["7/9 why=penalty", None, None]
    d = DM.DetokenizerManager.__new__(DM.DetokenizerManager)
    d._decode_batch_token_id_output, d._observe_degen, d._b64_encode_per_request = (lambda r: ["", "", ""]), (lambda r: None), (lambda x: x)
    front = d.handle_batch_token_id_out(out)
    assert front.python_rounds == ["7/9 why=penalty", None, None]
    assert [MT._handle_output_by_index(o, 0).python_rounds for o in (out, front)] == [["7/9 why=penalty"]] * 2
    assert [TM._formhp_req_python_rounds(front, i) for i in range(4)] == ["7/9 why=penalty", None, None, None] and TM._formhp_req_python_rounds(object(), 0) is None
    meta = {"completion_tokens": 10, "finish_reason": {"type": "stop"}}
    line = TM._formhp_req_done_line("a", meta, 0.1, 1.0, None, penalties="rep:1.1", python_rounds=TM._formhp_req_python_rounds(front, 0))
    assert line.endswith("end=stop penalties=rep:1.1 python_rounds=7/9 why=penalty")
    assert "python_rounds" not in TM._formhp_req_done_line("b", meta, 0.1, 1.0, None)
