"""nemochonk-1224: which penalties a request really has, and which value is none.

The requests at the Nano (24.12.2026) brought a penalty: every decode round of theirs ran in Python (``FORMHP-CXXLOOP DEFECT python_round reason=penalty``), 8.5 ms instead of 7.5 to
8.1, and no line said which penalty. A batch is refused as soon as one of its requests makes ``SamplingBatchInfo`` hold a penalty tensor: a value that steers nothing must not.
Every docstring names the MUTANT that turns the test red."""
from __future__ import annotations

import types
from unittest.mock import patch

import pytest
import torch

from flliper.srt.managers import tokenizer_manager as TM
from flliper.srt.sampling import sampling_batch_info as SBI
from flliper.srt.sampling.sampling_params import SamplingParams
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

NEUTRAL = [{}, {"repetition_penalty": 1.0}, {"frequency_penalty": 0.0}, {"presence_penalty": 0}, {"min_new_tokens": 0}, {"logit_bias": None}, {"logit_bias": {}}, {"logit_bias": {"5": 0.0, "7": 0}},
           {"repetition_penalty": None, "frequency_penalty": None, "presence_penalty": None, "min_new_tokens": None}]
REAL = [{"repetition_penalty": 1.05}, {"frequency_penalty": 0.2}, {"presence_penalty": -0.1}, {"min_new_tokens": 3}, {"logit_bias": {"5": 0.0, "7": -2}}]


class _Batch:
    """(The penalties hold their batch by a weak reference.)"""


def _info(*params):
    reqs = [types.SimpleNamespace(sampling_params=SamplingParams(max_new_tokens=16, **p), custom_logit_processor=None, tokenizer=types.SimpleNamespace(additional_stop_token_ids=None, eos_token_id=2),
                                  output_ids=[], eos_token_ids={2}) for p in params]
    batch = _Batch()
    batch.reqs, batch.device = reqs, "cpu"
    args = types.SimpleNamespace(enable_deterministic_inference=False, enable_custom_logit_processor=False)
    with patch.object(SBI, "get_server_args", lambda: args), patch.object(SBI, "is_pin_memory_available", lambda _d: False):
        si = SBI.SamplingBatchInfo.from_schedule_batch(batch, 32)
        si.update_penalties()
    si._keep = batch
    return si


def _refused(si):
    """What ``formhp_mtp_cxx_tail._key`` asks."""
    return any(getattr(si, a, None) is not None for a in ("acc_additive_penalties", "acc_scaling_penalties", "logit_bias"))


@pytest.mark.parametrize("p", NEUTRAL, ids=str)
def test_a_value_that_steers_nothing_is_no_penalty(p):
    """MUTANT: an empty ``logit_bias`` counts as one (until 24.12.: a client that always sends the field ran in Python)."""
    assert not _refused(_info(p)) and TM._formhp_req_penalties(types.SimpleNamespace(obj=types.SimpleNamespace(sampling_params=p))) is None


@pytest.mark.parametrize("p", REAL, ids=str)
def test_a_real_one_is_kept_and_takes_the_whole_batch_with_it(p):
    """MUTANT: a bias with a zero in it is dropped whole. (One request with a penalty: every request of its batch leaves the round engine.)"""
    assert _refused(_info(p)) and _refused(_info({}, p))
    if "logit_bias" in p:
        assert torch.equal(_info({}, p).logit_bias, torch.tensor([[0.0] * 32, [0.0] * 7 + [-2.0] + [0.0] * 24]))


def test_the_requests_line_names_them(monkeypatch):
    """Name and value of each, of a bias the number of tokens, never which; the operator's default counts where the request says nothing. MUTANT: neutral values named; the token ids named."""
    say = lambda sp, preferred=None: TM._formhp_req_penalties(types.SimpleNamespace(obj=types.SimpleNamespace(sampling_params=sp)), preferred)  # noqa: E731
    assert say({"repetition_penalty": 1.1, "frequency_penalty": 0.25, "presence_penalty": 0.0, "min_new_tokens": 8, "logit_bias": {"4711": -100, "5": 0}}) == "rep:1.1,freq:0.25,min_new:8,bias:1"
    assert say({"temperature": 0.3}, {"repetition_penalty": 1.05}) == "rep:1.05" and say({"repetition_penalty": 1.0}, {"repetition_penalty": 1.05}) is None
    assert say(None) is None and TM._formhp_req_penalties(None) is None
    meta = {"completion_tokens": 10, "finish_reason": {"type": "stop"}}
    assert TM._formhp_req_done_line("a", meta, 0.1, 1.0, None, penalties="rep:1.1").endswith("end=stop penalties=rep:1.1")
    assert "penalties" not in TM._formhp_req_done_line("a", meta, 0.1, 1.0, None)
