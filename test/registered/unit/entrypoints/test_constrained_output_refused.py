# SPDX-License-Identifier: Apache-2.0
"""A server that cannot constrain an answer (json_schema, response_format, regex, ebnf, structural_tag, a tool call that is required) says so with HTTP 400 in front of the first byte, on every route, streamed or not, and
goes on serving; a server that can takes the same requests. What comes past the routes ends with an error, alone. Over the real routes and serving classes; the model is a stand-in that answers one word."""
import json
import os
import sys
import types
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.test.test_utils import maybe_stub_sgl_kernel  # noqa: E402

maybe_stub_sgl_kernel()

import pytest  # noqa: E402
import torch  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from flliper.srt import formhp_grammar_now as G  # noqa: E402
from flliper.srt import rank_role  # noqa: E402
from flliper.srt.constrained import grammar_manager as GM  # noqa: E402
from flliper.srt.entrypoints import http_server as hs  # noqa: E402
from flliper.srt.entrypoints.anthropic.serving import AnthropicServing  # noqa: E402
from flliper.srt.entrypoints.openai import serving_base  # noqa: E402
from flliper.srt.entrypoints.openai.protocol import MessageProcessingResult  # noqa: E402
from flliper.srt.entrypoints.openai.serving_chat import OpenAIServingChat  # noqa: E402
from flliper.srt.entrypoints.openai.serving_completions import OpenAIServingCompletion  # noqa: E402
from flliper.srt.entrypoints.openai.serving_responses import OpenAIServingResponses  # noqa: E402
from flliper.srt.managers import schedule_batch as SB  # noqa: E402
from flliper.srt.managers import tp_worker as TW  # noqa: E402
from flliper.srt.managers.io_struct import GenerateReqInput  # noqa: E402
from flliper.srt.managers.scheduler import Scheduler  # noqa: E402
from flliper.srt.managers.tokenizer_manager import TokenizerManager  # noqa: E402
from flliper.srt.sampling.sampling_params import SamplingParams  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

KEYS = ("json_schema", "regex", "ebnf", "structural_tag")
SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}
FORM = {"type": "json_schema", "json_schema": {"name": "x", "schema": SCHEMA}}
TAG = {"type": "structural_tag", "structures": [{"begin": "<f>", "schema": SCHEMA, "end": "</f>"}], "triggers": ["<f>"]}
#: how the server is started: a rank that hosts the model for others and has no way for a grammar; one with a speculative algorithm; one process for all
CANNOT = dict(rank_role=None, weightless_kv_fastlane=True, speculative_algorithm=None)
#: ... and one that holds an answer to its form token by token, but not to a structural_tag
HOLDS = dict(rank_role=["host", "worker", "worker"], speculative_algorithm=None, weightless_kv_fastlane=False, enable_pdmux=False, pp_size=1, disaggregation_mode="null")
CAN = {"dflash": dict(rank_role=["host", "worker", "worker"], speculative_algorithm="DFLASH"), "nextn": dict(rank_role=["host", "worker"], speculative_algorithm="NEXTN"), "classic": dict(rank_role=None, speculative_algorithm=None)}


def tool(strict=None, name="f"):
    f = {"name": name, "description": "d", "parameters": SCHEMA}
    return {"type": "function", "function": f if strict is None else {**f, "strict": strict}}


CHAT = {"model": "x", "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 4}
TEXT = {"model": "x", "prompt": "Hi", "max_tokens": 4}
ASK = {"model": "x", "input": "Hi", "max_output_tokens": 4}
CALL = {"type": "function", "name": "f", "description": "d", "parameters": SCHEMA}
FORCED = {
    "chat json_schema": ("/v1/chat/completions", {**CHAT, "response_format": FORM}),
    "chat json_object": ("/v1/chat/completions", {**CHAT, "response_format": {"type": "json_object"}}),
    "chat structural_tag": ("/v1/chat/completions", {**CHAT, "response_format": TAG}),
    "chat regex": ("/v1/chat/completions", {**CHAT, "regex": "a+"}),
    "chat ebnf": ("/v1/chat/completions", {**CHAT, "ebnf": 'root ::= "a"'}),
    "chat required": ("/v1/chat/completions", {**CHAT, "tools": [tool()], "tool_choice": "required"}),
    "chat one function": ("/v1/chat/completions", {**CHAT, "tools": [tool(), tool(name="g")], "tool_choice": {"type": "function", "function": {"name": "f"}}}),
    "text json_schema": ("/v1/completions", {**TEXT, "json_schema": json.dumps(SCHEMA)}),
    "text response_format": ("/v1/completions", {**TEXT, "response_format": FORM}),
    "text regex": ("/v1/completions", {**TEXT, "regex": "a+"}),
    "text ebnf": ("/v1/completions", {**TEXT, "ebnf": 'root ::= "a"'}),
    "generate json_schema": ("/generate", {"text": "Hi", "sampling_params": {"json_schema": json.dumps(SCHEMA)}}),
    "generate regex": ("/generate", {"text": "Hi", "sampling_params": {"regex": "a+"}}),
    "generate an empty regex": ("/generate", {"text": "Hi", "sampling_params": {"regex": ""}}),
    "generate ebnf": ("/generate", {"text": "Hi", "sampling_params": {"ebnf": 'root ::= "a"'}}),
    "generate structural_tag": ("/generate", {"text": "Hi", "sampling_params": {"structural_tag": json.dumps(TAG)}}),
    "generate batch": ("/generate", {"text": ["Hi", "Ho"], "sampling_params": [{"temperature": 0}, {"regex": "a+"}]}),
    "responses required": ("/v1/responses", {**ASK, "tools": [CALL], "tool_choice": "required"}),
    "messages any": ("/v1/messages", {**CHAT, "tools": [{"name": "f", "input_schema": SCHEMA}], "tool_choice": {"type": "any"}}),
    "messages one tool": ("/v1/messages", {**CHAT, "tools": [{"name": "f", "input_schema": SCHEMA}], "tool_choice": {"type": "tool", "name": "f"}}),
}
PLAIN = {"/v1/chat/completions": CHAT, "/v1/completions": TEXT, "/generate": {"text": "Hi", "sampling_params": {"max_new_tokens": 4}}, "/v1/messages": CHAT, "/v1/responses": ASK}


class Untouched:
    """Arguments nobody may look at."""

    def __getattr__(self, name):
        raise AssertionError(f"{name} was read for a request that asks for no form")


class Front(TokenizerManager):
    """Takes a request and answers one word. ``untouched``: whoever decides about forms may not even ask for the server's arguments (all the others need them)."""

    untouched = False

    @property
    def server_args(self):
        if self.untouched and sys._getframe(1).f_globals["__name__"] == G.__name__:
            raise AssertionError("the server's arguments were read for a request that asks for no form")
        return self.args

    PARSER = "deepseekv41"

    def __init__(self, **start):
        self.took, self.server_status, self.gracefully_exit, self.rid_to_state = [], None, False, {}
        self.args = mock.MagicMock(weight_version="1", skip_tokenizer_init=False, tokenizer_worker_num=1, enable_cache_report=False, stream_response_default_include_usage=False,
                                          disable_overlap_schedule=False, tool_call_parser=self.PARSER, reasoning_parser=None, context_length=4096, **{"weightless_kv_fastlane": False, **start})
        self.request_logger = mock.MagicMock(log_requests=False)
        self.context_len, self.num_reserved_tokens = 4096, 0
        self.model_config = mock.Mock(is_multimodal=False, context_len=4096, hf_config=mock.Mock(architectures=["LlamaForCausalLM"], model_type="llama"))
        self.model_config.get_default_sampling_params.return_value = {}
        self.tokenizer, self.chat_template_name = mock.Mock(chat_template=None, bos_token_id=1, _chat_template_tokenizes=False, _ml_always_reasons=False, _ml_json_schema_setting=False), "llama-3"
        self.tokenizer.encode.return_value = [1, 2, 3]

    async def generate_request(self, obj, request=None):
        self.took.append(obj)
        yield {"text": "word", "output_ids": [5], "index": 0,
               "meta_info": {"id": "r", "prompt_tokens": 3, "completion_tokens": 1, "cached_tokens": 0, "weight_version": "1", "finish_reason": {"type": "stop", "matched": None}, "output_token_logprobs": None, "output_top_logprobs": None}}

    def create_abort_task(self, obj):
        return None


class Untemplated:
    """The real classes; only the way from messages to token ids is cut off (it asks for a template and a tokenizer)."""

    def _apply_conversation_template(self, request, is_multimodal):
        return MessageProcessingResult(prompt="Hi", prompt_ids=[1, 2, 3], image_data=None, audio_data=None, video_data=None, modalities=[], stop=[])


class Chat(Untemplated, OpenAIServingChat):
    pass


class Responses(Untemplated, OpenAIServingResponses):
    pass


@pytest.fixture
def server(monkeypatch):
    def make(**start):
        tm = Front(**start)
        tpl = types.SimpleNamespace(chat_template_name="llama-3", jinja_template_content_format=None, completion_template_name=None, reasoning_config=None, force_reasoning=False)
        chat = Chat(tm, tpl)
        for k, v in dict(openai_serving_chat=chat, openai_serving_completion=OpenAIServingCompletion(tm, tpl), openai_serving_responses=Responses(tm, tpl), anthropic_serving=AnthropicServing(chat)).items():
            monkeypatch.setattr(hs.app.state, k, v, raising=False)
        monkeypatch.setattr(hs, "_global_state", types.SimpleNamespace(tokenizer_manager=tm), raising=False)
        for m in (serving_base, hs):                         # (a stream is watched for a client that stops reading: not here)
            monkeypatch.setattr(m, "guard_generate_stream", lambda r, **k: r)
        return TestClient(hs.app, raise_server_exceptions=False), tm

    monkeypatch.delenv("FLLIPER_FORMHP_DRAFTER", raising=False), monkeypatch.setattr(G, "_SAID", set())
    return make


@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
@pytest.mark.parametrize("way", FORCED)
def test_it_says_400_and_goes_on(server, way, stream):
    client, tm = server(**CANNOT)
    path, body = FORCED[way]
    r = client.post(path, json={**body, "stream": stream})
    assert r.status_code == 400 and "does not enforce" in r.text and r.headers["content-type"].startswith("application/json") and not tm.took, r.text
    forced = body.get("tool_choice") is not None                                                # (what does not go is named, and what goes instead)
    assert ("tool call that has to be made" in r.text and "auto" in r.text) if forced else ("into the prompt" in r.text and any(k in r.text for k in G.KEYS)), r.text
    r = client.post(path, json={**PLAIN[path], "stream": stream})
    assert r.status_code == 200 and "word" in r.text and len(tm.took) == 1, r.text


@pytest.mark.parametrize("start", CAN)
@pytest.mark.parametrize("way", FORCED)
def test_a_server_that_can_takes_them_as_ever(server, way, start):
    client, tm = server(**CAN[start])
    path, body = FORCED[way]
    r = client.post(path, json=body)
    assert r.status_code == 200 and len(tm.took) == 1 and G.asked_for(tm.took[0].sampling_params), r.text


@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
@pytest.mark.parametrize("way", FORCED)
def test_a_host_without_a_speculative_algorithm_takes_what_it_holds_to(server, way, stream):
    """A schema, a regular expression, a grammar and a call that has to be made (as JSON: this model's own calls are not tags around JSON) are taken; a structural_tag is refused, and what goes instead is said."""
    client, tm = server(**HOLDS)
    path, body = FORCED[way]
    r = client.post(path, json={**body, "stream": stream})
    if "structural_tag" in way:
        assert r.status_code == 400 and "does not enforce a structural_tag" in r.text and "Take json_schema, regex or ebnf" in r.text and not tm.took, r.text
        return
    assert r.status_code == 200 and len(tm.took) == 1 and G.asked_for(tm.took[0].sampling_params) in G.HELD, r.text
    if body.get("tool_choice"):
        assert json.loads(tm.took[0].sampling_params["json_schema"])["type"] == "array"


@pytest.mark.parametrize("path,body,tools", [("/v1/chat/completions", CHAT, [tool(True), tool(False, "g")]), ("/v1/chat/completions", CHAT, [tool()]), ("/v1/responses", ASK, [{**CALL, "strict": True}, {**CALL, "name": "g"}])],
                         ids=["chat", "chat without strict", "responses"])
@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
def test_strict_tools_that_nobody_forces(server, monkeypatch, caplog, path, body, tools, stream):
    """tool_choice "auto", said or not: agents mark their tools ``strict`` all the time. Taken without the constraint where the server cannot hold to it, said once; with it everywhere else. (A format whose calls are
    tags around JSON; DeepSeek-V4.1's are not, and nobody constrains them.)"""
    strict = any(t.get("function", t).get("strict") for t in tools)
    monkeypatch.setattr(Front, "PARSER", "deepseekv4")
    for choice in ({}, {"tool_choice": "auto"}):
        client, tm = server(**(CANNOT if stream else HOLDS))
        for _ in range(2):
            r = client.post(path, json={**body, "tools": tools, "stream": stream, **choice})
            assert r.status_code == 200 and "word" in r.text, r.text
        assert len(tm.took) == 2 and not any(G.asked_for(o.sampling_params) for o in tm.took)
        client, tm = server(**CAN["dflash"])
        assert client.post(path, json={**body, "tools": tools, "stream": stream, **choice}).status_code == 200
        assert bool(G.asked_for(tm.took[0].sampling_params)) == strict
    assert sum("strict tools" in r.getMessage() for r in caplog.records) == (1 if strict else 0)


@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
@pytest.mark.parametrize("path,more", [*((p, {}) for p in PLAIN), ("/v1/chat/completions", {"tools": [tool(), tool(name="g")]}), ("/v1/messages", {"tools": [{"name": "f", "input_schema": SCHEMA}]})],
                         ids=[*(p.strip("/").replace("/", " ") for p in PLAIN), "chat with tools", "messages with tools"])
def test_an_ordinary_request_is_none_of_its_business(server, path, more, stream):
    """Whatever the server can or cannot: nobody looks at how it was started for a request that asks for no form."""
    client, tm = server(**CANNOT)
    tm.untouched = True
    r = client.post(path, json={**PLAIN[path], **more, "stream": stream})
    assert r.status_code == 200 and "word" in r.text and len(tm.took) == 1, r.text
    with pytest.raises(AssertionError, match="were read"):                                      # (one that asks for a form does make it look: the stand-in would have noticed)
        G.refusal({"regex": "a+"}, tm)


@pytest.mark.parametrize("start", [CANNOT, HOLDS], ids=["cannot", "holds"])
def test_a_request_as_agents_send_it(server, monkeypatch, start):
    """Several tools, one of them strict, "auto", streamed: from the route to the scheduler's intake nobody makes a grammar of it, and it is answered."""
    body = {**CHAT, "stream": True, "stream_options": {"include_usage": True}, "tool_choice": "auto", "parallel_tool_calls": True, "tools": [tool(), tool(True, "read_file"), tool(False, "run")],
            "messages": [{"role": "system", "content": "You are an agent."}, {"role": "user", "content": "Go"}]}
    client, tm = server(**start)
    r = client.post("/v1/chat/completions", json=body)
    assert r.status_code == 200 and "word" in r.text, r.text
    monkeypatch.setattr(SB, "get_parallel", lambda: types.SimpleNamespace(tp_rank=0))
    m, back = manager(monkeypatch, **start)
    req = request("agent", **{k: v for k, v in tm.took[0].sampling_params.items() if k in KEYS})
    m.process_req_with_grammar(req)
    assert not back.get_cached_or_future_value.called and req.grammar is None and req.to_finish is None


# ---- one place decides ----------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("start,drafter,can", [
    (CANNOT, "mtp", False), (CANNOT, "", False), ({**CANNOT, "disable_overlap_schedule": True}, "mtp", False), ({**CANNOT, "disable_overlap_schedule": True}, "", True),
    (HOLDS, "mtp", "held"), (HOLDS, "", "held"), ({**HOLDS, "pp_size": 2}, "mtp", False), ({**HOLDS, "disaggregation_mode": "decode"}, "mtp", False), ({**HOLDS, "enable_pdmux": True}, "mtp", False),
    ({**HOLDS, "weightless_kv_fastlane": True}, "", False), ({**HOLDS, "disable_overlap_schedule": True}, "mtp", False), ({**HOLDS, "disable_overlap_schedule": True}, "", True),
    ({"weightless_kv_fastlane": True}, "", False), ({"weightless_kv_fastlane": True, "speculative_algorithm": "EAGLE3"}, "", True), ({}, "", True), ({}, "mtp", True), (CAN["dflash"], "dflash2", True), (CAN["nextn"], "mtp", True)])
def test_who_can(monkeypatch, start, drafter, can):
    from flliper.srt import runtime_context

    monkeypatch.setenv("FLLIPER_FORMHP_DRAFTER", drafter)
    a = types.SimpleNamespace(**{**dict(rank_role=None, speculative_algorithm=None, disable_overlap_schedule=False, weightless_kv_fastlane=False), **start})
    held, can = G.HELD if can == "held" else G.KEYS if can else (), can is True                     # ("held": token by token, some of it)
    assert (G.grammar_unsupported(server_args=a) is None) == can and all((G.grammar_unsupported(k, a) is None) == (k in held) for k in G.KEYS)
    monkeypatch.setattr(runtime_context, "get_server_args", lambda: a)
    assert (G.grammar_unsupported() is None) == can


def test_the_other_ways_in(server):
    """Whatever does not come over these routes meets the tokenizer manager: a ValueError, which every route turns into 400."""
    _client, tm = server(**CANNOT)
    tm.context_len, tm.num_reserved_tokens, tm.allow_auto_truncate, tm.validate_total_tokens, tm.is_generation = 1000, 0, False, True, True
    with pytest.raises(ValueError, match="does not enforce"):
        tm._validate_one_request(GenerateReqInput(input_ids=[1], sampling_params={"regex": "a+"}), [1])


def test_an_ordinary_request_behind_the_routes(server, monkeypatch):
    """The same for every other way in, the scheduler's intake, the batch in front of a pass and the pass itself: with arguments that may not be read, and with none at all."""
    monkeypatch.setattr(SB, "get_parallel", lambda: types.SimpleNamespace(tp_rank=0))
    _client, tm = server(**CANNOT)
    tm.allow_auto_truncate, tm.validate_total_tokens, tm.is_generation, tm.untouched = False, True, True, True
    tm._validate_one_request(GenerateReqInput(input_ids=[1], sampling_params={"max_new_tokens": 4}), [1])
    with pytest.raises(AssertionError, match="were read"):
        tm._validate_one_request(GenerateReqInput(input_ids=[1], sampling_params={"regex": "a+"}), [1])
    for thinks in (False, True):
        m, _back = manager(monkeypatch, thinks, **CANNOT)
        m.server_args = Untouched()
        r = request("plain")
        assert m.process_req_with_grammar(r) is False and r.grammar is None and r.to_finish is None
        with pytest.raises(AssertionError, match="was read"):
            m.process_req_with_grammar(request("form", regex="a+"))
    asked, plain = request("asked"), request("plain")
    asked.grammar = mock.MagicMock()
    s = mock.MagicMock(server_args=Untouched(), _run_batch_forward=lambda b, _p: "result")
    assert Scheduler.run_batch(s, batch(plain)) == "result" and plain.to_finish is None
    with pytest.raises(AssertionError, match="was read"):
        Scheduler.run_batch(s, batch(plain, asked))
    del s.server_args
    assert Scheduler.run_batch(s, batch(plain)) == "result"


# ---- behind the routes ----------------------------------------------------------------------------------------------------------------------------
def request(rid, **form):
    p = SamplingParams(max_new_tokens=4, **form)
    r = SB.Req(rid, "Hi", [1, 2, 3], p)
    r.tokenizer = None
    return r


def manager(monkeypatch, thinks=False, **start):
    back = mock.MagicMock(enable_strict_thinking=thinks)
    back.get_cached_or_future_value.return_value = (mock.MagicMock(), True)
    monkeypatch.setattr(GM, "create_grammar_backend", lambda *a, **k: back)
    s = mock.MagicMock()
    s.server_args = types.SimpleNamespace(**{**dict(rank_role=None, speculative_algorithm=None, disable_overlap_schedule=False, weightless_kv_fastlane=False, skip_tokenizer_init=False), **start})
    return GM.GrammarManager(s), back


@pytest.mark.parametrize("thinks", [False, True])
@pytest.mark.parametrize("form", [dict(json_schema=json.dumps(SCHEMA)), dict(regex="a+"), dict(ebnf='root ::= "a"'), dict(structural_tag=json.dumps(TAG))], ids=lambda f: next(iter(f)))
def test_the_scheduler_ends_the_request_alone(monkeypatch, form, thinks):
    """Also where the model thinks first and the form would hold only behind that: what counts is what is asked for, not what the grammar does yet."""
    monkeypatch.setattr(SB, "get_parallel", lambda: types.SimpleNamespace(tp_rank=0))
    m, back = manager(monkeypatch, thinks, **CANNOT)
    r = request("bad", **form)
    r.require_reasoning = thinks
    assert m._enable_strict_thinking is False and m.process_req_with_grammar(r) is False and r.grammar is None and not m.grammar_queue and not back.get_cached_or_future_value.called
    assert r.to_finish.to_json()["status_code"] == 400 and "does not enforce" in r.to_finish.message
    good = request("good")
    good.require_reasoning = thinks
    assert m.process_req_with_grammar(good) is False and good.grammar is None and good.to_finish is None
    m, back = manager(monkeypatch, thinks, **CAN["nextn"])
    r = request("fine", **form)
    m.process_req_with_grammar(r)
    assert m._enable_strict_thinking is thinks and r.grammar is not None and r.to_finish is None


def batch(*reqs):
    b = mock.MagicMock(reqs=list(reqs), has_grammar=any(r.grammar is not None for r in reqs))
    b.sampling_info = types.SimpleNamespace(grammars=[r.grammar for r in reqs] if b.has_grammar else None)
    return b


def test_a_batch_that_got_as_far_as_a_pass(monkeypatch, caplog):
    """The pass is computed without the grammars; the request that has one ends with an error behind it, the one beside it goes on."""
    seen, s = [], mock.MagicMock(server_args=types.SimpleNamespace(**{**dict(disable_overlap_schedule=False, weightless_kv_fastlane=False), **CANNOT}))
    s._run_batch_forward = lambda b, _p: seen.append((b.has_grammar, b.sampling_info.grammars)) or "result"
    bad, good = request("bad", regex="a+"), request("good")
    bad.grammar = mock.MagicMock()
    b = batch(bad, good)
    assert Scheduler.run_batch(s, b) == "result" and seen == [(False, None)]
    assert bad.to_finish.to_json()["status_code"] == 400 and bad.grammar is None and good.to_finish is None and any("bad" in r.getMessage() for r in caplog.records)
    s.server_args.speculative_algorithm = "NEXTN"
    bad.grammar, bad.to_finish = mock.MagicMock(), None
    b = batch(bad, good)
    assert Scheduler.run_batch(s, b) == "result" and seen[-1] == (True, [bad.grammar, None]) and bad.to_finish is None


def test_a_host_that_holds_to_it_computes_the_pass_with_its_grammars(monkeypatch):
    """... and says that nothing they hang on is under way; what it does not hold to ends as above, at the intake already."""
    seen, s = [], mock.MagicMock(server_args=types.SimpleNamespace(**{**dict(disable_overlap_schedule=False), **HOLDS}), result_queue=[])
    s._run_batch_forward = lambda b, _p: seen.append((b.has_grammar, G.samples_now(b))) or "result"
    monkeypatch.setattr(SB, "get_parallel", lambda: types.SimpleNamespace(tp_rank=0)), monkeypatch.setattr(rank_role, "form_a_token_src_rank", lambda: 0)
    for form, fine in ((dict(json_schema=json.dumps(SCHEMA)), True), (dict(regex="a+"), True), (dict(ebnf='root ::= "a"'), True), (dict(structural_tag=json.dumps(TAG)), False)):
        m, _back = manager(monkeypatch, **HOLDS)
        r, good = request("form", **form), request("good")
        m.process_req_with_grammar(r)
        assert (r.grammar is not None) == (r.to_finish is None) == fine
        r.grammar, r.to_finish = mock.MagicMock(), None
        b = batch(r, good)
        setattr(b, G.NOW, False)
        assert Scheduler.run_batch(s, b) == "result" and seen[-1] == (fine, fine) and (r.to_finish is None) == fine and good.to_finish is None


def a_pass(monkeypatch, hosts, grammars):
    """One pass of the worker, on a rank whose tokens the others wait for (``hosts``) or on any other. -> what it gives back, its batch, what it sent."""
    sent = []
    monkeypatch.setattr(rank_role, "this_rank_is_form_a_host", lambda: hosts), monkeypatch.setattr(rank_role, "form_a_token_src_rank", lambda: 0)
    monkeypatch.setattr(TW, "broadcast_pyobj", lambda ids, *a, **k: sent.append(ids))
    out = types.SimpleNamespace(logits_output=types.SimpleNamespace(next_token_logits=None), can_run_graph=True, expert_distribution_metrics=None, routed_experts_output=None, indexer_topk_output=None)
    runner = types.SimpleNamespace(forward=lambda *a, **k: out, sample=lambda _l, fb: torch.tensor([7, 8]), is_weightless_worker=False, is_form_a_worker=False, is_weightless_head=False)
    w = types.SimpleNamespace(is_dllm=lambda: False, pp_group=types.SimpleNamespace(is_last_rank=True), model_runner=runner, enable_overlap=True, enable_spec=False, tp_size=1, tp_rank=0, pp_rank=0,
                              world_group=types.SimpleNamespace(cpu_group=None, ranks=[0]), server_args=Untouched())
    fb = mock.MagicMock(is_prefill_only=False, return_logprob=False)
    fb.sampling_info.grammars = grammars
    return TW.TpModelWorker.forward_batch_generation(w, None, forward_batch=fb), fb, sent


@pytest.mark.parametrize("hosts", [True, False])
def test_a_pass_does_not_end_the_server(monkeypatch, hosts):
    """The worker itself: a grammar in a pass whose tokens are due at its end. They are sampled then and there and go to the others; where nobody waits for them they are sampled later, as ever."""
    got, fb, sent = a_pass(monkeypatch, hosts, [mock.MagicMock(), None])
    if hosts:
        assert got.next_token_ids.tolist() == [7, 8] and got.delay_sample_func is None and sent == [[7, 8]] and fb.sampling_info.grammars is None
    else:
        assert got.delay_sample_func is not None and not sent and fb.sampling_info.grammars is not None


@pytest.mark.parametrize("hosts", [True, False])
def test_an_ordinary_pass(monkeypatch, caplog, hosts):
    got, _fb, sent = a_pass(monkeypatch, hosts, None)
    assert got.next_token_ids.tolist() == [7, 8] and got.delay_sample_func is None and sent == ([[7, 8]] if hosts else []) and not caplog.records
