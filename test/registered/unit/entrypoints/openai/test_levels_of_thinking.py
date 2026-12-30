# SPDX-License-Identifier: Apache-2.0
"""A level of thinking means the same on /v1/chat/completions, /v1/responses and /v1/messages, for each of the five models, and it is what docs/flliper/models.md says.

It did not. Qwen3.8's chat template takes xhigh, medium and low, and refuses the rest: "high" and "max" were HTTP 500 on /v1/messages, the route of the programming tools, and HTTP 400 on the chat route; /v1/responses knew three levels
and refused xhigh, which that template has. Now all of them take the same words and hand them on, and the one place that makes every prompt renders the nearest level the template has.

What runs is the server's, over HTTP: the three routes, the two Qwens' own templates, Mistral's own wrapper around a stand-in with the two models' settings, the lines of DeepSeek's own template that deal with the level (the whole of it where
FLLIPER_TEST_DS41_TOKENIZER names its folder). The engine notes the prompt it is given."""

from __future__ import annotations

import os
import pathlib
import re
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
from test_tool_calls_on_responses import Engine as _Engine  # noqa: E402
from test_tool_calls_on_responses import MODELS as READERS  # noqa: E402
from test_tool_calls_on_responses import small  # noqa: E402

from flliper.srt.entrypoints import http_server  # noqa: E402
from flliper.srt.entrypoints.anthropic.serving import AnthropicServing  # noqa: E402
from flliper.srt.entrypoints.openai.serving_chat import OpenAIServingChat  # noqa: E402
from flliper.srt.entrypoints.openai.serving_responses import OpenAIServingResponses  # noqa: E402
from flliper.srt.parser.template_detection import detect_reasoning_pattern  # noqa: E402
from flliper.srt.utils.hf_transformers.mistral_utils import patch_mistral_common_tokenizer  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

NS, HERE = types.SimpleNamespace, pathlib.Path(__file__).resolve()
ROWS = [[c.strip(" `") for c in line.strip("| \n").split("|")] for line in (HERE.parents[5] / "docs/flliper/models.md").read_text(encoding="utf-8").split("| asked for |")[1].split("\n\n")[0].splitlines()]
#: model -> {the word asked for (None: nothing): what the model gives}, as the page has it
PAGE = {model.strip(): {None if row[0] == "nothing" else row[0]: row[i + 1] for row in ROWS[2:]} for i, names in enumerate(ROWS[0]) for model in names.split(",")}
LEVELS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
QWENS = {"Qwen3.8-Flash-Next": HERE.parents[1] / "anthropic/nf_formb_chat_template_1109.jinja",
         "Qwen3.8-27B": HERE.parents[2] / "pdflip/fixtures/planer_1006/checkpoints/Qwen3.8-27B-INT8-gdncov-vocabembed/files/chat_template.jinja"}
DEEPSEEK = """{%- if thinking_mode is not defined -%}
    {%- if thinking is defined and thinking is not none -%}
        {%- set thinking_mode = "thinking" if thinking else "chat" -%}
    {%- elif enable_thinking is defined and enable_thinking is not none -%}
        {%- set thinking_mode = "thinking" if enable_thinking else "chat" -%}
    {%- else -%}
        {%- set thinking_mode = "chat" if (reasoning_effort is defined and reasoning_effort == "none") else "thinking" -%}
    {%- endif -%}
{%- endif -%}
{%- if reasoning_effort is not defined or reasoning_effort is none -%}{%- set reasoning_effort = "high" -%}{%- endif -%}
{%- set effort_map = {"none": 75, "minimal": 50, "low": 50, "medium": 75, "high": 75, "xhigh": 75, "max": 100} -%}
{%- if reasoning_effort is string and reasoning_effort in effort_map -%}
    {%- set budget = effort_map[reasoning_effort] -%}
{%- else -%}
    {{- raise_exception("Invalid reasoning effort: " ~ reasoning_effort ~ ", should be int within [1,100] or one of \\"low\\", \\"high\\", \\"max\\"") -}}
{%- endif -%}
{%- if thinking_mode == "thinking" -%}{{- "Reasoning Effort: " ~ budget ~ " (range 1-100, the higher the value, the more thorough the reasoning)\\n\\n" -}}{%- endif -%}
{%- for m in messages -%}{{ m.content if m.content is string else m.content[0].text }}{%- endfor -%}{{ "<think>" if thinking_mode == "thinking" else "</think>" }}"""


class MistralCommonStandIn:
    """What ``patch_mistral_common_tokenizer`` asks of a tokenizer of mistral_common's, with the settings both models have in their tekken.json: low, high and max, high by itself"""

    def __init__(self):
        levels = NS(values=[NS(value=v) for v in ("low", "high", "max")], default=NS(value="high"))
        self.tokenizer = NS(_instruct_request_normalizer=NS(_model_settings_builder=NS(reasoning_effort=levels)))
        self.text, self.chat_template = small(READERS["mistral"][1], ()), None
        self._orig_apply_chat_template = lambda messages, **kw: self.text.encode('[MODEL_SETTINGS]{"reasoning_effort": "%s"}' % kw.get("reasoning_effort", "high"))
        self.apply_chat_template = self._orig_apply_chat_template

    def __getattr__(self, name):
        return getattr(self.__dict__["text"], name)


def model(name):
    """-> (its tokenizer, which readers it has, {how a prompt says a level: the page's word})"""
    if name in QWENS:
        tok = small(*READERS["qwen3_coder"][1:3])
        tok.chat_template = QWENS[name].read_text(encoding="utf-8")
        return tok, "qwen3_coder", {r"Reasoning effort is set to (\w+)\.": None, r"</think>\s*$": "no thinking", r"<think>\s*$": "medium"}
    if name.startswith("Mistral"):
        return patch_mistral_common_tokenizer(MistralCommonStandIn()), "mistral", {r'"reasoning_effort": "(\w+)"': None}
    tok, own = small(*READERS["deepseekv41"][1:3]), pathlib.Path(os.environ.get("FLLIPER_TEST_DS41_TOKENIZER", "")) / "chat_template.jinja"
    tok.chat_template = own.read_text(encoding="utf-8") if own.is_file() else DEEPSEEK
    return tok, "deepseekv41", {"Reasoning Effort: 50 ": "low", "Reasoning Effort: 75 ": "high", "Reasoning Effort: 100 ": "max", "</think>$": "no thinking"}


class Engine(_Engine):
    async def generate_request(self, obj, raw_request=None):
        self.asked.append(obj)
        yield {"index": 0, "text": "ok", "output_ids": [1], "meta_info": {"id": "x", "prompt_tokens": 3, "completion_tokens": 1, "cached_tokens": 0, "reasoning_tokens": 0, "weight_version": None,
                                                                        "finish_reason": {"type": "stop", "matched": 1}}}


def told(route, level):
    """A request to this route that names the level, or none"""
    body = {"model": "m", "max_tokens": 1500, "messages": [{"role": "user", "content": "Hi"}]}
    if route == "/v1/responses":
        return {"model": "m", "input": "Hi", **({} if level is None else {"reasoning": {"effort": level}})}
    if level is not None:
        body.update({"output_config": {"effort": level}} if "messages" in route else {"reasoning_effort": level})
    return body


ROUTES, ENDS = ("/v1/chat/completions", "/v1/responses", "/v1/messages"), {"/v1/chat/completions": "[DONE]", "/v1/responses": "response.completed", "/v1/messages": "message_stop"}


@pytest.fixture
def start(monkeypatch):
    from fastapi.testclient import TestClient

    app, names = http_server.app, ("openai_serving_chat", "openai_serving_responses", "anthropic_serving")
    before = {n: getattr(app.state, n, None) for n in names}

    def go(tok, readers, template=None):
        if template is not None:
            tok.chat_template = template
        engine = Engine(tok, READERS[readers][3], readers, READERS[readers][0])
        force, config = detect_reasoning_pattern(tok.chat_template)
        manager = NS(chat_template_name=None, jinja_template_content_format="openai", completion_template_name=None, force_reasoning=force, reasoning_config=config)
        monkeypatch.setattr(http_server, "_global_state", NS(tokenizer_manager=engine, template_manager=manager))
        app.state.openai_serving_chat, app.state.openai_serving_responses = OpenAIServingChat(engine, manager), OpenAIServingResponses(engine, manager)
        app.state.anthropic_serving = AnthropicServing(app.state.openai_serving_chat)
        return engine, TestClient(app, raise_server_exceptions=False)

    yield go
    for n, v in before.items():
        setattr(app.state, n, v)


def refusal(answer):
    assert answer.status_code == 400, answer.text
    return answer.json()["error"]["message"]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("name", PAGE)
def test_a_level_means_the_same_on_every_route(start, name, stream):
    tok, readers, says = model(name)
    engine, http = start(tok, readers)
    assert set(PAGE[name]) == {None, *LEVELS}
    for level, given in PAGE[name].items():
        prompts = set()
        for route in ROUTES:
            answer = http.post(route, json={**told(route, level), "stream": stream})
            assert answer.status_code == 200 and (not stream or ENDS[route] in answer.text and '"error":{' not in answer.text.replace(" ", "")), (route, level, answer.text)
            prompts.add(tok.decode(engine.asked[-1].input_ids))
        (prompt,) = prompts
        assert next(word or m[1] for how, word in says.items() if (m := re.search(how, prompt))) == given, (level, prompt)


@pytest.mark.parametrize("route, body", [*((r, told(r, "turbo")) for r in ROUTES), ("/v1/chat/completions", {**told("/v1/chat/completions", None), "reasoning": {"effort": "turbo"}})])
def test_another_word_is_refused_with_the_levels(start, route, body):
    engine, http = start(*model("Qwen3.8-27B")[:2])
    said = refusal(http.post(route, json=body))
    assert all(f"'{level}'" in said for level in LEVELS) and not engine.asked


def test_the_chat_routes_other_spelling(start):
    engine, http = start(*model("Qwen3.8-27B")[:2])
    for level, given in PAGE["Qwen3.8-27B"].items():
        assert http.post("/v1/chat/completions", json={**told("/v1/chat/completions", None), "reasoning": {"effort": level}}).status_code == 200
        assert (f"set to {given}." in engine.tokenizer.decode(engine.asked[-1].input_ids)) == (given in ("low", "xhigh")), level


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("route", [*ROUTES, "/v1/messages/count_tokens"])
def test_what_a_template_will_not_have_is_the_requests_fault(start, route, stream):
    """(a level, and anything else: HTTP 400 and the template's own sentence. On /v1/messages it was "Internal server error")"""
    engine, http = start(*model("Qwen3.8-27B")[:2], template="{{ raise_exception('This model takes one and two.') }}")
    body = {k: v for k, v in told(route, "high").items() if "count" not in route or k in ("model", "messages")}
    assert "This model takes one and two." in refusal(http.post(route, json={**body, **({} if "count" in route else {"stream": stream})}))
    assert not engine.asked


def test_thinking_says_it_first(start):
    """/v1/messages has a word of its own for no thinking; where both are there and do not agree, it is the one that holds, as chat_template_kwargs do on the chat route"""
    engine, http = start(*model("Qwen3.8-27B")[:2])
    for thinking, thinks in (({"type": "enabled", "budget_tokens": 1024}, True), ({"type": "disabled"}, False)):
        for level in ("none", "max"):
            assert http.post("/v1/messages", json={**told("/v1/messages", level), "thinking": thinking}).status_code == 200
            assert engine.tokenizer.decode(engine.asked[-1].input_ids).rstrip().endswith("<think>") is thinks, (thinking, level)


def test_the_answer_names_the_level_where_its_type_can(start):
    """(an event of a stream is checked by the openai package, which knows four of the seven: any other ended the stream there)"""
    _, http = start(*model("Qwen3.8-27B")[:2])
    named = {level: http.post("/v1/responses", json=told("/v1/responses", level)).json()["reasoning"]["effort"] for level in LEVELS}
    assert named == {level: level if level in ("minimal", "low", "medium", "high") else None for level in LEVELS}


def test_harmony_names_its_levels():
    from flliper.srt.entrypoints.harmony_utils import get_system_message

    for level in ("low", "medium", "high", None):
        get_system_message(reasoning_effort=level)
    for level in ("none", "xhigh"):
        with pytest.raises(ValueError, match=f"{level}, but high, medium, low"):
            get_system_message(reasoning_effort=level)
