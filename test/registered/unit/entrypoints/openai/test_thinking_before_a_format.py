# SPDX-License-Identifier: Apache-2.0
"""A model that thinks first thinks first on every route: the engine is told so (``require_reasoning``), the grammar of a format or of a tool call begins behind the thinking, and the answer is split there.

/v1/responses did not say it. A forced call came without a thought; with a strict tool that nobody forces the grammar forbade the end of the thinking, so the model never got to its answer; and a model
whose template does not show how its thinking is turned off (DeepSeek-V4.1) had its thoughts in the text of the answer. A request for several answers at once lost the word on every route.

The engine, the tokenizers and the model are those of constrained/test_answer_gap: the model wants to think, and every token goes through the request's own grammar."""

from __future__ import annotations

import asyncio
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "constrained"))
import test_answer_gap as AG  # noqa: E402
from test_answer_gap import _quiet, client, words  # noqa: E402,F401  (fixtures)

from flliper.srt.entrypoints.openai.protocol import RequestResponseMetadata, ResponsesRequest  # noqa: E402
from flliper.srt.managers.io_struct import GenerateReqInput  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

THOUGHTS, CALL, PERSON_IS = AG.THOUGHTS, AG.CALL, AG.PERSON_IS
STEPS = pytest.mark.parametrize("stream,steps,incremental", AG.STEPS)
TOOL = {"type": "function", "name": "register", "parameters": AG.PERSON}


def responses(http, stream, **body):
    """[(kind of the item, its text)] of /v1/responses, the thinking tokens it counted, and the text and the thoughts as they were streamed"""
    r = http.post("/v1/responses", json={"model": "m", "max_output_tokens": 900, "stream": stream, "input": "Who?", **body})
    assert r.status_code == 200, r.text
    said = lambda i: "".join(p["text"] for p in i["content"]) if i["type"] != "function_call" else json.loads(i["arguments"])  # noqa: E731
    if not stream:
        d = r.json()
        return [(i["type"], said(i)) for i in d["output"]], d["usage"]["reasoning_tokens"], None
    events = AG.lines(r.text)
    pieces = tuple("".join(e["delta"] for e in events if e["type"] == t) for t in ("response.reasoning_text.delta", "response.output_text.delta"))
    items = [e["item"] for e in events if e["type"] == "response.output_item.done"]
    return [(i["type"], said(i)) for i in items], events[-1]["response"]["usage"]["output_tokens_details"]["reasoning_tokens"], pieces


@STEPS
def test_a_forced_call_is_thought_about(words, client, stream, steps, incremental):  # noqa: F811
    engine, http = client(steps, incremental)
    engine.right, engine.other = CALL % "Jonas Berger", CALL % "text/plain"
    for strict in (False, True):
        items, thought, _ = responses(http, stream, tools=[{**TOOL, "strict": strict}], tool_choice="required")
        assert items == [("reasoning", THOUGHTS), ("function_call", PERSON_IS)]
        assert thought == len(words.ids(THOUGHTS)) + 1


@STEPS
def test_a_strict_tool_nobody_forces_lets_the_thinking_end(words, client, stream, steps, incremental):  # noqa: F811
    engine, http = client(steps, incremental)
    for text, want in (("It rains.", [("message", AG.BLANK + "It rains.")]), (CALL % "Jonas Berger", [("function_call", PERSON_IS)])):
        engine.right = text
        items, _, pieces = responses(http, stream, tools=[{**TOOL, "strict": True}])
        items = [i for i in items if i[0] != "message" or i[1].strip()]              # (the blank line in front of a call that nobody forced stays text, as on the other routes)
        assert items == [("reasoning", THOUGHTS)] + want
        assert not stream or (pieces[0], pieces[1].strip()) == (THOUGHTS, "It rains." if text == "It rains." else "")


@pytest.mark.parametrize("ids", [True, False], ids=["by its tokens", "by its text"])
@STEPS
def test_the_thoughts_of_deepseek_are_not_its_answer(words, client, stream, steps, incremental, ids):  # noqa: F811
    """No switch for the thinking is read from its template; that it thinks is the parser's rule, the one the chat route goes by. An engine that hands over no tokens leaves the split to the text."""
    engine, http = client(steps, incremental)
    if not ids:
        whole = engine.generate_request

        async def without_ids(obj, raw_request=None):
            async for answer in whole(obj, raw_request):
                yield {k: v for k, v in answer.items() if k != "output_ids"}

        engine.generate_request = without_ids
    engine.server_args.reasoning_parser, engine.server_args.tool_call_parser = "deepseek-v41", None
    from flliper.srt.entrypoints.http_server import app
    from flliper.srt.entrypoints.openai.serving_responses import OpenAIServingResponses

    template = app.state.openai_serving_responses.template_manager
    template.reasoning_config = None
    app.state.openai_serving_responses = OpenAIServingResponses(engine, template)
    engine.right = "It rains."
    assert responses(http, stream)[0] == [("reasoning", THOUGHTS), ("message", AG.BLANK + "It rains.")]


def streamed(serving, request, tok, ids, thought):
    """The items of the same answer, one token a chunk."""
    async def chunks():
        for k in range(1, len(ids) + 1):
            yield {"text": tok.decode(ids[:k]), "output_ids": ids[:k],
                   "meta_info": {"completion_tokens": k, "reasoning_tokens": min(k, thought), "finish_reason": {"type": "stop"} if k == len(ids) else None}}

    async def all_of_it():
        return [e async for e in serving.responses_stream_generator_non_harmony(request, {}, chunks(), "m", tok, RequestResponseMetadata(request_id="r"))]

    done = [e["item"] for e in AG.lines("".join(asyncio.run(all_of_it()))) if e["type"] == "response.output_item.done"]
    return [(i["type"], i["content"][0]["text"]) for i in done]


def test_an_answer_without_a_thought_of_a_model_that_opens_its_thinking_itself(words, client):  # noqa: F811
    """Mistral's: it may answer at once, and what it writes then is the answer -- the count of the thinking tokens says so, on /v1/responses as on the chat route. And a thought that quotes the end marker
    goes on behind the quotation."""
    if words.which != "one token":
        pytest.skip("one tokenizer is enough")
    engine, _ = client(1, False)
    from flliper.srt.entrypoints.http_server import app

    tok, _ = AG.small(True)
    tok.add_tokens(["[THINK]", "[/THINK]"])
    serving = app.state.openai_serving_responses
    engine.tokenizer, serving.reasoning_parser, serving.tool_call_parser = tok, "mistral", None
    request = ResponsesRequest(model="m", input="Who?")
    request._thinks_first = True
    say = lambda *pieces: [i for x in pieces for i in tok.encode(x, add_special_tokens=False)]  # noqa: E731
    end = tok.convert_tokens_to_ids("[/THINK]")
    for ids, want in ((say("Oslo."), [("message", "Oslo.")]), (say("[THINK]so[/THINK]Oslo."), [("reasoning", "so"), ("message", "Oslo.")]),
                      (say("[THINK]", "[/THI", "NK] ends it", "[/THINK]", "Oslo."), [("reasoning", "[/THINK] ends it"), ("message", "Oslo.")])):
        n, text = ids.index(end) + 1 if end in ids else 0, tok.decode(ids)
        answer = {"text": text, "output_ids": ids, "meta_info": {"reasoning_tokens": n, "completion_tokens": len(ids)}}
        items = serving._make_response_output_items(request, text, tok, serving._reasoning_token_truth(request, answer))
        assert [(i.type, i.content[0].text) for i in items] == want
        assert streamed(serving, request, tok, ids, n) == want


@pytest.mark.parametrize("stream", [False, True])
def test_a_forced_call_on_v1_messages_is_thought_about_too(words, client, stream):  # noqa: F811
    """It goes the way of the chat route, which says it."""
    AG.test_a_forced_call_on_v1_messages(words, client, stream, 1, False)


def test_several_answers_at_once_all_think(words, client):  # noqa: F811
    engine, http = client(1, False)
    _, engine.right, engine.other = AG.FORMS["json_schema"]
    one = engine.generate_request

    async def as_the_tokenizer_manager_does(obj, raw_request=None):
        obj.normalize_batch_and_arguments()
        answers = []
        for i in range(obj.parallel_sample_num):
            async for answer in one(obj[0]):
                answers.append({**answer, "index": i})
        yield answers

    engine.generate_request = as_the_tokenizer_manager_does
    r = http.post("/v1/chat/completions", json={"model": "m", "messages": [{"role": "user", "content": "Who?"}], "max_tokens": 900, "n": 2,
                                                "response_format": {"type": "json_schema", "json_schema": {"name": "person", "schema": AG.PERSON}}})
    assert r.status_code == 200, r.text
    assert [(c["message"]["reasoning_content"], c["message"]["content"]) for c in r.json()["choices"]] == [(THOUGHTS, engine.right)] * 2


def test_a_part_of_a_batch_keeps_the_word():
    for thinks in (True, False):
        obj = GenerateReqInput(input_ids=[[1], [2]], sampling_params={"max_new_tokens": 1}, require_reasoning=thinks)
        obj.normalize_batch_and_arguments()
        assert [obj[i].require_reasoning for i in range(2)] == [thinks] * 2
