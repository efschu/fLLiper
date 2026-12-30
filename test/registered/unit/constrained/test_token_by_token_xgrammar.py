# SPDX-License-Identifier: Apache-2.0
"""Constrained output token by token (flliper/srt/formhp_grammar_now) with the real automaton: xgrammar behind the server's own GrammarManager and ReasonerGrammarObject, the mask as SamplingBatchInfo builds it,
the scheduler's real loop. The "card" wants a token no form allows wherever a mask lets it, and the wished text next.

Over a small vocabulary of its own, and over DeepSeek-V4.1's where ``FLLIPER_TEST_DS41_TOKENIZER`` names a folder with its config.json, tokenizer.json and tokenizer_config.json. What masks the logits on a card is
not looked at here: the bits of the mask are."""

from __future__ import annotations

import json
import os
import sys
import types
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.test.test_utils import maybe_stub_sgl_kernel  # noqa: E402

maybe_stub_sgl_kernel()

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "formhp"))
import test_formhp_grammar_now as GNT  # noqa: E402  (the loop over a small planner)

from flliper.srt.constrained.grammar_manager import GrammarManager  # noqa: E402
from flliper.srt.constrained.reasoner_grammar_backend import ReasonerGrammarObject  # noqa: E402
from flliper.srt.constrained.xgrammar_backend import XGrammarGrammar  # noqa: E402
from flliper.srt.entrypoints.openai.protocol import Function, Tool  # noqa: E402
from flliper.srt.function_call.function_call_parser import FunctionCallParser  # noqa: E402
from flliper.srt.managers import schedule_batch as SB  # noqa: E402
from flliper.srt.parser.reasoning_parser import ReasoningParser  # noqa: E402
from flliper.srt.sampling.sampling_batch_info import SamplingBatchInfo  # noqa: E402
from flliper.srt.sampling.sampling_params import SamplingParams  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

NS = types.SimpleNamespace
_host_samples = GNT._host_samples                                      # (the fixture: this rank samples for the others)
CITY = {"type": "string", "enum": ["Zürich", "Oslo", "Bergen"]}                      # (no free text: in one the token nobody wants to see would be allowed)
SCHEMA = {"type": "object", "properties": {"city": CITY, "days": {"type": "integer"}, "sunny": {"type": "boolean"}}, "required": ["city", "days", "sunny"], "additionalProperties": False}
TOOL = Tool(type="function", function=Function(name="get_weather", description="", parameters={"type": "object", "properties": {"city": CITY}, "required": ["city"]}))
FORMS = {
    "json_schema": (lambda: json.dumps(SCHEMA), '{"city": "Zürich", "days": 12, "sunny": true}'),
    "regex": (lambda: r"[0-9]{4}-[0-9]{2}-[0-9]{2}", "1987-06-30"),
    "ebnf": (lambda: 'root ::= "yes, " reason\nreason ::= "it rains" | "it snows"', "yes, it snows"),
    "a call that has to be made": (lambda: json.dumps(FunctionCallParser([TOOL], "deepseekv41").get_structure_constraint("required")[1]), '[{"name": "get_weather", "parameters": {"city": "Oslo"}}]'),
}
THOUGHTS = 'The user asks for {"json"}, so: 1. a city.\n'


def _own():
    """Bytes, a few longer pieces, the marks of the thinking and the end; the model's rows are more than the words, as with real ones."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    signs = sorted(pre_tokenizers.ByteLevel.alphabet())
    words = {c: i for i, c in enumerate(signs)}
    merges = [('"', "c"), ('"', ":"), ("t", "r"), ("tr", "u"), ("tru", "e"), ("i", "t"), ("1", "9"), ('"', "}")]
    for a, b in merges:
        words[a + b] = len(words)
    t = Tokenizer(models.BPE(vocab=words, merges=merges))
    t.pre_tokenizer, t.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    t.add_special_tokens(["<end>", "<think>", "</think>"])
    tok = PreTrainedTokenizerFast(tokenizer_object=t, eos_token="<end>")
    return tok, len(tok) + 37, {tok.convert_tokens_to_ids("<end>")}


def _models():
    from transformers import PreTrainedTokenizerFast

    at = os.environ.get("FLLIPER_TEST_DS41_TOKENIZER", "")
    if not at:
        pytest.skip("FLLIPER_TEST_DS41_TOKENIZER names no folder")
    c = json.load(open(os.path.join(at, "config.json")))
    return PreTrainedTokenizerFast.from_pretrained(at), int(c["text_config"]["vocab_size"]), {int(c["eos_token_id"])}


@pytest.fixture(scope="module", params=["own", "deepseek-v4.1"])
def words(request):
    tok, rows, ends = _own() if request.param == "own" else _models()
    think_end = tok.encode(ReasoningParser(model_type="deepseek-v41", stream_reasoning=False, tokenizer=tok).detector.think_end_token, add_special_tokens=False)
    assert len(think_end) == 1, "the end of the thinking has to be one token"
    return NS(tok=tok, rows=rows, ends=ends, think_end=think_end[0], ids=lambda text: tok.encode(text, add_special_tokens=False))


@pytest.fixture(autouse=True)
def _rank(monkeypatch):
    monkeypatch.setattr(SB, "get_parallel", lambda: NS(tp_rank=0))


@pytest.fixture(scope="module")
def manager(words):
    args = NS(**vars(GNT.ARGS), skip_tokenizer_init=False, grammar_backend="xgrammar", reasoning_parser="deepseek-v41", enable_strict_thinking=False, constrained_json_disable_any_whitespace=False,
              constrained_json_whitespace_pattern=None)
    s = mock.MagicMock(server_args=args, tokenizer=words.tok, model_config=NS(vocab_size=words.rows, hf_eos_token_id=words.ends, think_end_id=words.think_end))
    s.dp_tp_group.world_size, s.ps.pp_rank, s.ps.pp_size = 1, 0, 1
    return GrammarManager(s)


def grammar(manager, form, thinks):
    """As a request gets it: asked for at the intake, compiled beside the rounds, taken when it is ready."""
    key = form if form in ("regex", "ebnf") else "json_schema"
    r = SB.Req("r", "", [1, 2, 3], SamplingParams(max_new_tokens=99, **{key: FORMS[form][0]()}))
    r.tokenizer, r.require_reasoning = None, thinks
    if manager.process_req_with_grammar(r):
        for _ in range(2000):
            if manager.get_ready_grammar_requests():
                break
    assert r.to_finish is None and isinstance(r.grammar, ReasonerGrammarObject) and isinstance(r.grammar.grammar, XGrammarGrammar)
    return r.grammar


class Req(GNT.Req):
    """``wants`` = the tokens the model would write; where the mask lets it, it takes ``never`` instead, which no form allows."""

    def __init__(self, words, rid, form, thinks, manager):
        super().__init__(rid, 25, "")
        self.words, self.grammar, self.never, self.masks = words, grammar(manager, form, thinks), words.ids("#")[0], []
        self.sampling_params = NS(json_schema="{}")
        self.thoughts = (words.ids(THOUGHTS) + [words.think_end]) if thinks else []
        self.wants = self.thoughts + words.ids(FORMS[form][1]) + sorted(words.ends)

    def draws(self):
        info = NS(grammars=[self.grammar], temperatures=torch.ones(1), vocab_size=self.words.rows, device="cpu")
        SamplingBatchInfo.update_regex_vocab_mask(info)
        assert info.vocab_mask.shape == (1, (self.words.rows + 31) // 32)
        lets = np.unpackbits(info.vocab_mask.numpy().view(np.uint8), bitorder="little")[: self.words.rows].astype(bool)
        self.masks.append(lets)
        at, self.drawn = self.drawn, self.drawn + 1
        score = np.zeros(self.words.rows)
        score[self.wants[min(at, len(self.wants) - 1)]] = 1.0
        if at >= len(self.thoughts):
            score[self.never] = 2.0
        return int(np.where(lets, score, -np.inf).argmax())


@pytest.mark.parametrize("thinks", [True, False], ids=["thinks", "does not think"])
@pytest.mark.parametrize("form", FORMS)
def test_the_answer_has_its_form(monkeypatch, words, manager, form, thinks):
    a, b = Req(words, "a", form, thinks, manager), Req(words, "b", form, not thinks, manager)
    plain = GNT.Req("c", 5, [7, 7])
    GNT.Loop(monkeypatch, a, plain, b)
    assert plain.out == [7, 7, GNT.STOP]
    for r in (a, b):                                                                                  # (the second has the compiled form out of the cache)
        n = len(r.thoughts)
        assert r.why == "schema" and r.out == r.wants, words.tok.decode(r.out)
        assert all(m.all() for m in r.masks[:n]), "the thinking is free, its end too"
        assert not any(m[r.never] or m[words.think_end] for m in r.masks[n:]), "from the first token behind it on the form holds"
        assert not any(m[len(words.tok):].any() for m in r.masks[n:]), "rows of the model without a word are never let through"
        assert set(np.flatnonzero(r.masks[-1])) == words.ends, "behind the last token there is only the end"
        text = words.tok.decode(r.out[n:-1])
        assert text == FORMS[form][1]
        if form == "json_schema":
            got = json.loads(text)
            assert set(got) == set(SCHEMA["required"]) and got["city"] in CITY["enum"] and isinstance(got["days"], int) and isinstance(got["sunny"], bool)
        elif form == "a call that has to be made":
            (call,) = json.loads(text)
            assert call["name"] == "get_weather" and set(call["parameters"]) == {"city"}


def test_a_token_the_form_does_not_allow_is_an_error(words, manager):
    """What the scheduler ends a request by, should a mask ever have been the wrong one."""
    g = grammar(manager, "regex", False)
    with pytest.raises(ValueError):
        g.accept_token(words.ids("#")[0])
