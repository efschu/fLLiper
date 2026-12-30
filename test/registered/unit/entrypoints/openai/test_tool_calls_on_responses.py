# SPDX-License-Identifier: Apache-2.0
"""A call the model makes comes back as a call from /v1/responses, as it does from /v1/chat/completions: forced or free, whole or as a stream, whatever pieces the stream comes in.

The call readers find a call by the model's own marks. Some of them are special tokens (Mistral's [TOOL_CALLS] and [ARGS]), and an answer's text leaves special tokens out unless the request says otherwise.
The chat route says so where a reader needs them; /v1/responses asked the chat route for its prompt and forgot the word, so the call came back as the text "weather{..}". And a chunk that held the end of a
call and text behind it, which a drafter's round makes every now and then, broke the call in two, the second one without a name.

What runs is the server's: both routes over HTTP with their readers. The engine hands out a written answer and decodes it as the detokenizer does, by the request's own word. The tokenizers are small; that
their marks are special where the models' are is checked against the models' own where QWEN_TOK_DIR, FLLIPER_TEST_DS41_TOKENIZER and NEMOCHONK_TEKKEN_DIR name their folders."""

from __future__ import annotations

import json
import os
import types
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.test.test_utils import maybe_stub_sgl_kernel  # noqa: E402

maybe_stub_sgl_kernel()

import pytest  # noqa: E402

from flliper.srt.entrypoints import http_server  # noqa: E402
from flliper.srt.entrypoints.openai.serving_chat import OpenAIServingChat  # noqa: E402
from flliper.srt.entrypoints.openai.serving_responses import OpenAIServingResponses  # noqa: E402
from flliper.srt.parser.template_detection import ReasoningToggleConfig  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

NS = types.SimpleNamespace
ARGS = {"city": "Köln [1]", "days": 3}
JSON = json.dumps(ARGS, ensure_ascii=False)
TOOL = {"name": "weather", "description": "The weather of a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city", "days"]}}
THOUGHT, TEXT = "Let me see.", 'It rains in [Köln], {"so": ["it", {}]} <b>says</b> a[0].'
D = "｜DSML｜"
INVOKE = f'<{D} invoke name="weather">\n<{D} parameter name="city" string="true">Köln [1]</{D} parameter>\n<{D} parameter name="days" string="false">3</{D} parameter>\n</{D} invoke>\n'
QWENS = "<tool_call>\n<function=weather>\n<parameter=city>\nKöln [1]\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>"
MISTRALS = "[TOOL_CALLS]weather[ARGS]" + JSON

#: call reader -> (reasoning reader, special marks, marks that are none, the end of its thinking, a thought, a call, two of them, a forced call where it has another form)
MODELS = {
    "qwen3_coder": ("qwen3", (), ("<think>", "</think>", "<tool_call>", "</tool_call>"), "</think>", THOUGHT + "</think>\n\n", QWENS, QWENS + "\n" + QWENS, None),
    "deepseekv41": ("deepseek-v41", (), ("<think>", "</think>", D), "</think>", THOUGHT + "</think>", f"\n\n<{D} calls>\n{INVOKE}</{D} calls>", f"\n\n<{D} calls>\n{INVOKE}{INVOKE}</{D} calls>",
                    json.dumps([{"name": "weather", "parameters": ARGS}])),
    "mistral": ("mistral", ("[TOOL_CALLS]", "[ARGS]", "[THINK]", "[/THINK]"), (), "[/THINK]", "[THINK]" + THOUGHT + "[/THINK]", MISTRALS, MISTRALS * 2, None),
}
STEPS = pytest.mark.parametrize("stream, steps, incremental", [(False, 1, False), (True, 1, False), (True, 1, True), (True, 4, False), (True, 9, True)])


def small(special, plain):
    """One token a byte, and the marks."""
    from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    t = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}, merges=[]))
    t.pre_tokenizer, t.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    t.add_special_tokens([AddedToken(m, normalized=False, special=True) for m in ("</s>", *special)])
    t.add_tokens([AddedToken(m, normalized=False) for m in plain])
    tok = PreTrainedTokenizerFast(tokenizer_object=t, eos_token="</s>", clean_up_tokenization_spaces=False)
    tok.chat_template = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}"
    return tok


class Engine:
    """Stands in for the tokenizer manager and everything behind it: the answer is written already."""

    def __init__(self, tok, end, reader, thoughts):
        self.tokenizer, self.processor, self.num_reserved_tokens = tok, None, 0
        self.end, self.answer, self.steps, self.asked = tok.convert_tokens_to_ids(end), "", 1, []
        self.server_args = mock.Mock(
            enable_cache_report=False, tool_call_parser=reader, reasoning_parser=thoughts, stream_response_default_include_usage=False, incremental_streaming_output=False, chat_template_default_kwargs=None,
            preferred_sampling_params=None, context_length=None, tokenizer_metrics_allowed_custom_labels=None, rank_role=None, weightless_kv_fastlane=False,
        )
        self.model_config = mock.Mock(is_multimodal=False, context_len=1 << 15, hf_config=mock.Mock(model_type="m", architectures=["M"]))
        self.model_config.get_default_sampling_params.return_value = {}
        self.request_logger, self.create_abort_task = mock.Mock(log_requests=False), mock.Mock(return_value=None)

    async def generate_request(self, obj, raw_request=None):
        self.asked.append(obj)
        skip = obj.sampling_params.get("skip_special_tokens", True)
        out = self.tokenizer.encode(self.answer, add_special_tokens=False) + [self.tokenizer.eos_token_id]
        part, n = self.server_args.incremental_streaming_output and obj.stream, 0

        def text(k):
            k = min(k, len(out) - 1)                             # (the token an answer stops at is not in its text)
            while (t := self.tokenizer.decode(out[:k], skip_special_tokens=skip)).endswith("\ufffd"):
                k -= 1                                           # (nor is a character before its last byte is there)
            return t

        while n < len(out):
            last, n = n, min(n + self.steps, len(out)) if obj.stream else len(out)
            yield {
                "index": 0, "text": text(n)[len(text(last)):] if part else text(n), "output_ids": out[last:n] if part else out[:n],
                "meta_info": {"id": "x", "prompt_tokens": 3, "completion_tokens": n, "cached_tokens": 0, "reasoning_tokens": min(n, out.index(self.end) + 1) if obj.require_reasoning else 0, "weight_version": None,
                              "finish_reason": {"type": "stop", "matched": out[-1]} if n == len(out) else None},
            }


@pytest.fixture
def server(monkeypatch):
    from fastapi.testclient import TestClient

    app, names = http_server.app, ("openai_serving_chat", "openai_serving_responses")
    before = {n: getattr(app.state, n, None) for n in names}

    def start(reader):
        thoughts, special, plain, end, *_ = MODELS[reader]
        tok = small(special, plain)
        tok._ml_always_reasons = reader == "mistral"
        engine = Engine(tok, end, reader, thoughts)
        template = NS(chat_template_name=None, jinja_template_content_format="string", completion_template_name=None, force_reasoning=False,
                      reasoning_config=ReasoningToggleConfig(toggle_param="enable_thinking", default_enabled=True) if reader == "qwen3_coder" else None)
        monkeypatch.setattr(http_server, "_global_state", NS(tokenizer_manager=engine, template_manager=template))
        app.state.openai_serving_chat, app.state.openai_serving_responses = OpenAIServingChat(engine, template), OpenAIServingResponses(engine, template)
        return engine, TestClient(app)

    yield start
    for n, v in before.items():
        setattr(app.state, n, v)


def lines(text):
    return [json.loads(x[6:]) for x in text.splitlines() if x.startswith("data: ") and x[6:].strip() != "[DONE]"]


def responses(http, stream, choice=None, **body):
    """(thoughts, text, [(name, arguments)]) of /v1/responses; a stream's are those of its finished items, which its deltas have to add up to"""
    if choice:
        body.update(tools=[{"type": "function", **TOOL}], tool_choice=choice)
    r = http.post("/v1/responses", json={"model": "m", "input": "Weather?", "max_output_tokens": 900, "stream": stream, **body})
    assert r.status_code == 200, r.text
    if not stream:
        items = r.json()["output"]
    else:
        events = lines(r.text)
        items = [e["item"] for e in events if e["type"] == "response.output_item.done"]
        assert [i["id"] for i in events[-1]["response"]["output"]] == [i["id"] for i in items]
        for i in items:
            pieces = "".join(e["delta"] for e in events if e["type"].endswith(".delta") and e["item_id"] == i["id"])
            assert pieces == (i["arguments"] if i["type"] == "function_call" else i["content"][0]["text"])
    said = lambda kind: "".join(p["text"] for i in items if i["type"] == kind for p in i["content"])  # noqa: E731
    return said("reasoning"), said("message"), [(i["name"], json.loads(i["arguments"])) for i in items if i["type"] == "function_call"]


def chat(http, stream, choice=None):
    """The same of /v1/chat/completions"""
    body = {"tools": [{"type": "function", "function": TOOL}], "tool_choice": choice} if choice else {}
    r = http.post("/v1/chat/completions", json={"model": "m", "messages": [{"role": "user", "content": "Weather?"}], "max_tokens": 900, "stream": stream, **body})
    assert r.status_code == 200, r.text
    if not stream:
        m = r.json()["choices"][0]["message"]
        return m.get("reasoning_content") or "", m["content"] or "", [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in m.get("tool_calls") or ()]
    thoughts, text, calls = "", "", {}
    for d in (x["choices"][0]["delta"] for x in lines(r.text) if x.get("choices")):
        thoughts, text = thoughts + (d.get("reasoning_content") or ""), text + (d.get("content") or "")
        for c in d.get("tool_calls") or ():
            have = calls.setdefault(c["index"], ["", ""])
            have[0] += c["function"].get("name") or ""
            have[1] += c["function"].get("arguments") or ""
    return thoughts, text, [(n, json.loads(a)) for n, a in calls.values()]


@pytest.mark.parametrize("choice", ["required", "auto"])
@pytest.mark.parametrize("reader", MODELS)
@STEPS
def test_a_call_comes_back_as_a_call(server, reader, choice, stream, steps, incremental):
    engine, http = server(reader)
    engine.steps, engine.server_args.incremental_streaming_output = steps, incremental
    *_, thought, one, two, forced = MODELS[reader]
    for call, n in ((forced or one, 1),) if choice == "required" else ((one, 1), (two, 2)):
        engine.answer = thought + call
        got = responses(http, stream, choice)
        assert (got[0], got[1].strip(), got[2]) == (THOUGHT, "", [("weather", ARGS)] * n)
        assert got == chat(http, stream, choice)


@pytest.mark.parametrize("reader", MODELS)
@STEPS
def test_text_stays_text(server, reader, stream, steps, incremental):
    """With tools and without them. No mark of the model's shows in it, although the readers get to see them now."""
    engine, http = server(reader)
    engine.steps, engine.server_args.incremental_streaming_output = steps, incremental
    engine.answer = MODELS[reader][4] + TEXT
    assert [x.strip() for x in responses(http, stream)[:2]] == [THOUGHT, TEXT]
    for choice in (None, "auto", "none"):
        assert responses(http, stream, choice) == chat(http, stream, choice)


@pytest.mark.parametrize("incremental", [False, True])
@pytest.mark.parametrize("reader", MODELS)
def test_a_call_and_what_follows_it_in_one_chunk(server, reader, incremental):
    """Every size of a chunk up to a whole call: the call before, the text or the next call behind it, and the chat route's word for word."""
    engine, http = server(reader)
    engine.server_args.incremental_streaming_output = incremental
    *_, thought, one, two, _forced = MODELS[reader]
    for answer, n in ((one + "\n\nSo it rains.", 1), (two, 2)):
        engine.answer = thought + answer
        for engine.steps in range(1, 42):
            got = responses(http, True, "auto")
            assert got[2] == [("weather", ARGS)] * n, engine.steps
            assert got == chat(http, True, "auto"), engine.steps


def test_the_word_reaches_the_engine_and_a_client_may_say_it(server):
    engine, http = server("mistral")
    engine.answer = MODELS["mistral"][4] + TEXT
    said = lambda *a, **b: (responses(http, False, *a, **b), engine.asked[-1].sampling_params["skip_special_tokens"])[1]  # noqa: E731
    assert said("auto") is said("required") is said() is False, "this model always thinks, and its reader looks for the marks"
    engine, http = server("qwen3_coder")
    engine.answer = MODELS["qwen3_coder"][4] + TEXT
    assert said("auto") is said("required") is said(skip_special_tokens=False) is False and said() is said("none") is True


def test_the_marks_are_special_where_the_models_are():
    from transformers import AutoTokenizer

    from flliper.srt.utils.hf_transformers.tokenizer import get_tokenizer

    reads_tekken = int(pytest.importorskip("mistral_common").__version__.split(".")[0]) >= 2
    seen = 0
    for reader, at, file in (("qwen3_coder", "QWEN_TOK_DIR", "tokenizer.json"), ("deepseekv41", "FLLIPER_TEST_DS41_TOKENIZER", "tokenizer.json"), ("mistral", "NEMOCHONK_TEKKEN_DIR", "tekken.json")):
        at = os.environ.get(at, "")
        if not os.path.isfile(os.path.join(at, file)) or (reader == "mistral" and not reads_tekken):
            continue
        _, special, plain, *_ = MODELS[reader]
        tok, seen = get_tokenizer(at) if reader == "mistral" else AutoTokenizer.from_pretrained(at), seen + 1
        for mark in special + plain:
            (i,) = tok.encode(mark, add_special_tokens=False)
            assert tok.decode([i], skip_special_tokens=False) == mark
            assert tok.decode([i], skip_special_tokens=True) == ("" if mark in special else mark), (reader, mark)
    if not seen:
        pytest.skip("NOT RUN: no folder with a model's own tokenizer is named")
