# SPDX-License-Identifier: Apache-2.0
"""What a model writes beside its calls comes through character by character, whatever pieces the stream comes in, and the calls stay whole.

A request with tools has its answer read for calls, plain text too. Mistral's reader took every "]" out of a streamed text: the bracket that closes an old model's array of calls. Lists, code and links lost
theirs. A chunk with text and a call, or with two calls, gave only the first part away and kept the rest for a next chunk; the last chunk has none. And every reader kept an end such as "a[" or "x <" for good,
because a call could have begun with it.

One text for the readers of all the models served here: qwen3_coder (Qwen 27B, Flash-Next), mistral (NemoChonk Nano and Flash), deepseekv41 (DeepSeek-V4.1-Flash)."""

from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt.entrypoints.openai.protocol import Function, Tool
from flliper.srt.function_call.function_call_parser import FunctionCallParser
from flliper.test.ci.ci_register import register_cpu_ci

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "constrained"))
import test_answer_gap as AG  # noqa: E402
from test_answer_gap import _quiet, client, words  # noqa: E402,F401  (fixtures)

register_cpu_ci(est_time=90, suite="base-a-test-cpu")

ARGS = {"city": "Köln [1] }", "code": 'a[0] = {"b": [1, 2]}; // ]}'}
TOOLS = [Tool(type="function", function=Function(name="weather", parameters={"type": "object", "properties": {"city": {"type": "string"}, "code": {"type": "string"}}}))]
D = "｜DSML｜"
TEXT = """A list: [1, [2, 3], {"a": ["b", {}]}], it's "quoted" and `x[0]`; <b>bold</b> <tool> </x> a<b>c, i << 2 >> 1, [TOOL], [ARG], ]]> }}{{
- [ ] open
- [x] done, see [the page](http://x.y/[1]?q={z})

```c
if (a[i] < b[j] && c > d) { e[0] = "<]>"; }
a[b[0]] = c[d[e[1]]][2][f[g[h[3]]]]; m = [[1], [[2]], []]; [[x]]; ]] ]]]
```
"""
INVOKE = f'<{D} invoke name="weather">\n' + "".join(f'<{D} parameter name="{k}" string="true">{v}</{D} parameter>\n' for k, v in ARGS.items()) + f"</{D} invoke>\n"
CALLS = {
    "qwen3_coder": lambda n: "\n".join(["<tool_call>\n<function=weather>\n" + "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in ARGS.items()) + "</function>\n</tool_call>"] * n),
    "mistral": lambda n: ("[TOOL_CALLS]weather[ARGS]" + json.dumps(ARGS, ensure_ascii=False)) * n,
    "deepseekv41": lambda n: f"\n\n<{D} calls>\n{INVOKE * n}</{D} calls>",
}
READERS = pytest.mark.parametrize("reader", CALLS)


def read(reader, text, size):
    """(text, [(name, arguments)]) of a stream in pieces of ``size`` characters, closed as the routes close one"""
    p, said, calls = FunctionCallParser(TOOLS, reader), "", {}
    for i in range(0, len(text), size):
        some, items = p.parse_stream_chunk(text[i:i + size])
        said += some
        for c in items:
            have = calls.setdefault(c.tool_index, ["", ""])
            have[0], have[1] = have[0] + (c.name or ""), have[1] + (c.parameters or "")
    return said + p.parse_stream_end(), [(n, json.loads(a)) for n, a in calls.values()]


@READERS
def test_a_text_comes_through_as_it_was_written(reader):
    for size in [*range(1, 60), len(TEXT)]:
        assert read(reader, TEXT, size) == (TEXT, []), size
    for i in range(1, len(TEXT)):                                 # .. and wherever it ends
        for size in (1, 3, 7, i):
            assert read(reader, TEXT[:i], size) == (TEXT[:i], []), (i, size)


@READERS
def test_the_calls_stay_whole_in_any_piece(reader):
    """Text before a call, the call, text behind it (DeepSeek's calls end its turn: nothing is read behind them), two calls in a row."""
    call, two = [("weather", ARGS)], CALLS[reader](2)
    for text, calls, before in ((TEXT + CALLS[reader](1), call, TEXT), (CALLS[reader](1) + "\n\n" + TEXT, call, None), (two, call * 2, None), (TEXT + two, call * 2, TEXT)):
        for size in [*range(1, 40), 97, 200, len(text) - 1, len(text)]:
            said, got = read(reader, text, size)
            assert got == calls, size
            if before is not None:
                assert said.strip() == before.strip(), size
            elif reader != "deepseekv41" and text.endswith(TEXT):
                assert said == "\n\n" + TEXT, size


@READERS
def test_a_call_the_answer_was_cut_off_in_is_not_shown_as_text(reader):
    """The most tokens are reached inside the call: its marks and what stands between them are no words of the model's."""
    call = CALLS[reader](1)
    marks = {"qwen3_coder": "<tool_call>", "mistral": "[TOOL_CALLS]", "deepseekv41": f"<{D} calls>"}[reader]
    for i in range(call.index(marks) + len(marks), len(call)):
        for size in (1, 5, 11, i):
            p = FunctionCallParser(TOOLS, reader)
            said = "".join(p.parse_stream_chunk(call[k:min(k + size, i)])[0] for k in range(0, i, size)) + p.parse_stream_end()
            assert not said.strip(), (i, size)


def test_an_old_models_array_of_calls_still_loses_its_bracket_and_no_other():
    call = '[TOOL_CALLS] [{"name": "weather", "arguments": %s}]' % json.dumps(ARGS, ensure_ascii=False)
    for size in range(1, 30):
        assert read("mistral", call + " so a[0] and [b]", size) == (" so a[0] and [b]", [("weather", ARGS)]), size


ONE = pytest.mark.parametrize("words", ["one token"], indirect=True)
STREAMS = pytest.mark.parametrize("steps, incremental", [(1, False), (1, True), (2, False), (5, True), (9, True), (1000, False)])


@pytest.fixture
def routes(client):  # noqa: F811
    """The routes of a server whose model has this reader, and what each of them gives for an answer: the text, and the calls"""
    from flliper.srt.entrypoints.anthropic.serving import AnthropicServing
    from flliper.srt.entrypoints.http_server import app
    from flliper.srt.entrypoints.openai.serving_chat import OpenAIServingChat
    from flliper.srt.entrypoints.openai.serving_responses import OpenAIServingResponses

    schema = TOOLS[0].function.parameters

    def start(reader, steps, incremental):
        engine, http = client(steps, incremental)
        engine.server_args.tool_call_parser = reader
        template = app.state.openai_serving_chat.template_manager
        app.state.openai_serving_chat, app.state.openai_serving_responses = OpenAIServingChat(engine, template), OpenAIServingResponses(engine, template)
        app.state.anthropic_serving = AnthropicServing(app.state.openai_serving_chat)

        def chat(stream):
            _, text, calls = AG.chat(http, stream, tools=[{"type": "function", "function": {"name": "weather", "parameters": schema}}])
            return text, calls

        def responses(stream):
            r = http.post("/v1/responses", json={"model": "m", "max_output_tokens": 900, "stream": stream, "input": "Who?", "tools": [{"type": "function", "name": "weather", "parameters": schema}]})
            items = r.json()["output"] if not stream else [e["item"] for e in AG.lines(r.text) if e["type"] == "response.output_item.done"]
            return "".join(i["content"][0]["text"] for i in items if i["type"] == "message"), [(i["name"], json.loads(i["arguments"])) for i in items if i["type"] == "function_call"]

        def messages(stream):
            r = http.post("/v1/messages", json={"model": "m", "max_tokens": 900, "stream": stream, "messages": [{"role": "user", "content": "Who?"}], "tools": [{"name": "weather", "input_schema": schema}]})
            if not stream:
                blocks = r.json()["content"]
                return "".join(b["text"] for b in blocks if b["type"] == "text"), [(b["name"], b["input"]) for b in blocks if b["type"] == "tool_use"]
            events, calls = AG.lines(r.text), []
            for e in events:
                if e["type"] == "content_block_start" and e["content_block"]["type"] == "tool_use":
                    calls.append([e["content_block"]["name"], ""])
                elif e["type"] == "content_block_delta" and e["delta"]["type"] == "input_json_delta":
                    calls[-1][1] += e["delta"]["partial_json"]
            return "".join(e["delta"].get("text", "") for e in events if e["type"] == "content_block_delta"), [(n, json.loads(a)) for n, a in calls]

        return engine, {"chat": chat, "responses": responses, "messages": messages}

    return start


@ONE
@READERS
@STREAMS
def test_the_text_is_the_same_on_every_route_streamed_or_not(words, routes, reader, steps, incremental):  # noqa: F811
    engine, ask = routes(reader, steps, incremental)
    for engine.right in (TEXT, "the end is open: a[", "or so: x <"):
        for name, route in ask.items():
            for stream in (True, False):
                assert route(stream) == (AG.BLANK + engine.right, []), (name, stream)


@ONE
@READERS
@STREAMS
def test_two_calls_behind_a_text_on_every_route(words, routes, reader, steps, incremental):  # noqa: F811
    """/v1/responses reads Qwen's calls and DeepSeek's here; that Mistral's reach its reader there at all has a test of its own."""
    engine, ask = routes(reader, steps, incremental)
    engine.right = TEXT + CALLS[reader](2)
    for name in ("chat", "messages"):
        for stream in (True, False):
            text, calls = ask[name](stream)
            assert (text.strip(), calls) == (TEXT.strip(), [("weather", ARGS)] * 2), (name, stream)
