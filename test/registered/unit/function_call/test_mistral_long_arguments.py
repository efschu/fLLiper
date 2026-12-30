# SPDX-License-Identifier: Apache-2.0
"""A call with a long argument, a file that is written for one, in a stream of thousands of chunks: Mistral's reader read everything it had from the front with every chunk, to see whether the brackets close by now. 40 KB took
1.7 ms a chunk and 20 s together, 160 KB more than the model needs for its tokens. It goes on now from where it stopped, and finds what it found."""

from __future__ import annotations

import json
import random

import pytest

from flliper.srt.entrypoints.openai.protocol import Function, Tool
from flliper.srt.function_call import mistral_detector
from flliper.srt.function_call.base_format_detector import BaseFormatDetector
from flliper.srt.function_call.function_call_parser import FunctionCallParser
from flliper.srt.function_call.mistral_detector import MistralDetector
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

TOOLS = [Tool(type="function", function=Function(name=n, parameters={"type": "object"})) for n in ("write", "check")]
FILE = 'def f(x):\n    return {"a": [x, "b\\\\c"], "d": \'{\'}  # "quoted" {brace} \\"\n'


def call(name, arguments):
    return f"[TOOL_CALLS]{name}[ARGS]" + json.dumps(arguments, ensure_ascii=False)


def stream(text, step):
    """-> (the text beside the calls, [[name, arguments as sent]])"""
    parser, beside, calls = FunctionCallParser(TOOLS, "mistral"), "", {}
    for i in range(0, len(text), step):
        more, items = parser.parse_stream_chunk(text[i : i + step])
        beside += more or ""
        for c in items:
            of = calls.setdefault(c.tool_index, ["", ""])
            of[0], of[1] = of[0] + (c.name or ""), of[1] + (c.parameters or "")
    return beside + parser.parse_stream_end(), [[n, json.loads(a)] for n, a in calls.values()]


def straight(text, start):
    """The rule, a character at a time: where the bracket at ``start`` is closed"""
    opening, closing, depth, inside, escaped = text[start], "}" if text[start] == "{" else "]", 0, False, False
    for k in range(start, len(text)):
        if escaped or text[k] == "\\":
            escaped = not escaped
        elif text[k] == '"':
            inside = not inside
        elif not inside and text[k] in (opening, closing):
            depth += 1 if text[k] == opening else -1
            if depth == 0:
                return text[start : k + 1], k + 1
    return None, start


def anything(r, deep=0):
    kind = r.randrange(5 if deep < 3 else 3)
    if kind == 3:
        return [anything(r, deep + 1) for _ in range(r.randrange(4))]
    if kind == 4:
        return {anything_said(r): anything(r, deep + 1) for _ in range(r.randrange(4))}
    return r.choice([None, True, -1.5, 7]) if kind == 0 else anything_said(r)


def anything_said(r):
    return "".join(r.choice(['"', "\\", "{", "}", "[", "]", "\n", " ", "a", "ö", "[TOOL_CALLS]", "[ARGS]", ", "]) for _ in range(r.randrange(12)))


@pytest.mark.parametrize("seed", range(40))
def test_in_any_pieces_it_ends_where_the_rule_says(seed):
    r = random.Random(seed)
    text = "x" * r.randrange(3) + json.dumps(r.choice([{"a": anything(r)}, [anything(r)]]), ensure_ascii=r.random() < 0.5) + r.choice(["", " and on }]", "[TOOL_CALLS]"])
    start = min(i for i in (text.find("{"), text.find("[")) if i >= 0)
    reader, read, at, found = MistralDetector(), mistral_detector._NOTHING_READ, start, None
    while at < len(text) and not found:
        at = min(len(text), at + r.randrange(1, 9))
        found, end = reader._extract_json_value(text[:at], start, read)
        assert (found, end) == straight(text[:at], start)
        read = reader._args_read
    assert found and json.loads(found) is not None


@pytest.mark.parametrize("step", [1, 2, 3, 4, 7, 50, 10**6])
def test_calls_and_text_come_through(step):
    """(two calls of one name: the second one's arguments begin where the first one's did)"""
    long, short = {"path": "a.py", "text": FILE * 20}, {"path": "b", "text": "\\"}
    text = "So: " + call("write", short) + call("write", long) + call("check", {}) + call("write", [1, "]"])
    assert stream(text, step) == ("So: ", [["write", short], ["write", long], ["check", {}], ["write", [1, "]"]]])


def test_a_character_is_read_once(monkeypatch):
    class Counted:
        def __init__(self, pattern):
            self.pattern, self.read = pattern, 0

        def finditer(self, text, at):
            self.read += len(text) - at
            return self.pattern.finditer(text, at)

    marks = {k: Counted(p) for k, p in mistral_detector._MARKS.items()}
    monkeypatch.setattr(mistral_detector, "_MARKS", marks)
    monkeypatch.setattr(BaseFormatDetector, "parse_streaming_increment", lambda *_a, **_k: pytest.fail("what is in the argument was read as an array of calls"))
    file = "[TOOL_CALLS] [" + FILE * 100
    text = call("write", {"text": file})
    assert stream(text, 4)[1] == [["write", {"text": file}]]
    assert marks["{"].read <= len(text) + len(text) // 4, "once, and the last one of a chunk again where it is a backslash"


def test_what_is_no_json_is_not_read_over_and_over(monkeypatch):
    """(its brackets close, and it is none: the call does not come, as before, and what follows is not measured against all of it again)"""
    seen = []
    monkeypatch.setattr(mistral_detector, "_is_complete_json", lambda text: seen.append(len(text)) or False)
    text, calls = stream("[TOOL_CALLS]write[ARGS]{no json}" + "and on " * 200, 4)
    assert (text, calls, len(seen)) == ("", [], 1)


MARKED = 'x = "[TOOL_CALLS] [{" # [TOOL_CALLS]check[ARGS]{} or [ARGS]{b} or }] or [TOOL_CALLS] [{"name": "check", "arguments": {}}]'


@pytest.mark.parametrize("step", [1, 3, 10, 10**6, None])
def test_an_argument_may_hold_the_marks_of_a_call(step):
    """(somebody has a file written about them: how a call begins decides what form it has, not what is in it. ``None``: without a stream, where the call was lost and its text shown)"""
    text = "So: " + call("write", {"text": MARKED}) + call("check", {"a": "]"})
    if step is None:
        beside, items = FunctionCallParser(TOOLS, "mistral").parse_non_stream(text)
        got = beside + " ", [[c.name, json.loads(c.parameters)] for c in items]
    else:
        got = stream(text, step)
    assert got == ("So: ", [["write", {"text": MARKED}], ["check", {"a": "]"}]])


@pytest.mark.parametrize("step", [1, 3, None])
def test_in_the_array_of_older_models_too(step):
    text = "[TOOL_CALLS] [" + json.dumps({"name": "write", "arguments": {"text": MARKED}}) + "]"
    if step is None:
        items = FunctionCallParser(TOOLS, "mistral").parse_non_stream(text)[1]
        assert [[c.name, json.loads(c.parameters)] for c in items] == [["write", {"text": MARKED}]]
    else:
        assert stream(text, step) == ("", [["write", {"text": MARKED}]])
