# SPDX-License-Identifier: Apache-2.0
"""How much a model is to think: ``reasoning.effort`` of /v1/responses reaches the prompt, as ``reasoning_effort`` of /v1/chat/completions does.

The level was taken in, checked and given back in the answer, and the prompt was rendered without it: every model thought as much as it does by itself, whatever the client asked for. A client that names no level gets just that, and
the answer names none either; "medium", which stood there, was this interface's word and not the model's. Qwen3.8's template refuses "high", which every client of this interface may say: it gets "xhigh", the nearest it has.

What runs is the server's, over HTTP, with Qwen3.8's own chat template; the engine is the stand-in of ``test_tool_calls_on_responses``."""

from __future__ import annotations

import os
import pathlib

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
from test_tool_calls_on_responses import MODELS, TEXT, lines, server  # noqa: E402,F401  (a fixture)

from flliper.srt.parser import template_detection  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

QWEN = (pathlib.Path(__file__).resolve().parents[1] / "anthropic" / "nf_formb_chat_template_1109.jinja").read_text(encoding="utf-8")


@pytest.fixture
def ask(server):  # noqa: F811
    """-> (the prompt the engine got, the level the answer names); ``level`` alone: of /v1/chat/completions, which names none"""
    engine, http = server("qwen3_coder")
    engine.answer = MODELS["qwen3_coder"][4] + TEXT

    def go(template, level=None, **body):
        engine.tokenizer.chat_template = template
        if not body:
            r = http.post("/v1/chat/completions", json={"model": "m", "messages": [{"role": "user", "content": "Weather?"}], "reasoning_effort": level})
        else:
            r = http.post("/v1/responses", json={"model": "m", "input": "Weather?", **body})
        assert r.status_code == 200, r.text
        answers = [] if not body else [e["response"] for e in lines(r.text) if "response" in e] if body["stream"] else [r.json()]
        said = {a["reasoning"]["effort"] for a in answers if a.get("reasoning")}
        assert len(said) <= 1
        return engine.tokenizer.decode(engine.asked[-1].input_ids), (said or {None}).pop()

    return go


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("named, level", [
    ({}, None), ({"reasoning": None}, None), ({"reasoning": {}}, None), ({"reasoning": {"summary": "auto"}}, None), ({"reasoning": {"effort": None}}, None),
    ({"reasoning": {"effort": "low"}}, "low"), ({"reasoning": {"effort": "medium"}}, "medium"), ({"reasoning": {"effort": "high"}}, "xhigh"),
])
def test_the_level_a_client_names_is_in_the_prompt(ask, named, level, stream):
    prompt, said = ask(QWEN, stream=stream, **named)
    assert prompt == ask(QWEN, level)[0]
    assert said == (named.get("reasoning") or {}).get("effort"), "the client's own word comes back, or none"


def test_the_levels_are_told_apart(ask):
    """(what the test above compares with: the chat route's prompts are three different ones, and the most is what this model does by itself)"""
    own, low, medium, most = (ask(QWEN, level)[0] for level in (None, "low", "medium", "xhigh"))
    assert len({own, low, medium}) == 3 and own == most and "set to low" in low and "set to xhigh" in most


def test_a_template_that_takes_every_level_gets_the_clients_word(ask):
    template = "{{ reasoning_effort | default('its own') }}{% for m in messages %} {{ m.content }}{% endfor %}"
    for level in ("low", "medium", "high"):
        assert ask(template, stream=False, reasoning={"effort": level})[0] == f"{level} Weather?"
    assert ask(template, stream=False, reasoning={})[0] == "its own Weather?"


@pytest.mark.parametrize("template, as_given, others", [
    (QWEN, ("low", "medium", "xhigh", "none"), {"minimal": "low", "high": "xhigh", "max": "xhigh"}),
    ("{% if reasoning_effort not in ['high', 'low', 'no_think'] %}{{ raise_exception('') }}{% endif %}", ("low", "high", "none"), {"minimal": "low", "medium": "high", "xhigh": "high", "max": "high"}),
    ("{% if reasoning_effort not in ('no_think', 'off') %}{{ raise_exception('') }}{% endif %}", ("low", "high", "none"), {}),
    ("{{ reasoning_effort }}", ("low", "high", "max", "none"), {}),
    ("", ("high",), {}),
    (None, ("high",), {}),
])
def test_the_nearest_level_a_template_has(template, as_given, others):
    assert {e: template_detection.effort_for_template(template, e) for e in (*as_given, *others)} == {**{e: e for e in as_given}, **others}
