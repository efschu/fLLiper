# SPDX-License-Identifier: Apache-2.0
"""The blank line DeepSeek writes in front of a block of calls belongs to the block, in whatever pieces the stream comes.

It was given away as text when it came in a chunk of its own. The client sent it back with its message, the chat template wrote its own blank line beside it, and from there on the prompt was
another one: every call of the answer was read again, 3 200 tokens for one long file."""

import json
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt.entrypoints.openai.protocol import Function, Tool
from flliper.srt.function_call.function_call_parser import FunctionCallParser
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

TOOLS = [Tool(type="function", function=Function(name="run", parameters={"type": "object", "properties": {"command": {"type": "string"}}}))]
D = "｜DSML｜"
TAGS = {"deepseekv41": ("calls", " "), "deepseekv4": ("tool_calls", ""), "deepseekv32": ("function_calls", "")}


def block(reader, calls=1):
    name, gap = TAGS[reader]
    one = f'<{D}{gap}invoke name="run">\n<{D}{gap}parameter name="command" string="true">ls\n\n</{D}{gap}parameter>\n</{D}{gap}invoke>'
    return f"<{D}{gap}{name}>\n" + "\n".join([one] * calls) + f"\n</{D}{gap}{name}>"


def stream(reader, pieces):
    p, said, calls = FunctionCallParser(TOOLS, reader), "", {}
    for piece in pieces:
        some, items = p.parse_stream_chunk(piece)
        said += some
        for c in items:
            calls[c.tool_index] = calls.get(c.tool_index, "") + (c.parameters or "")
    return said + p.parse_stream_end(), [json.loads(a) for a in calls.values()]


@pytest.mark.parametrize("before", ["", "I look.", "I look.\n", "I look.\n\n", "a <\n\n b\n"])
@pytest.mark.parametrize("calls", [1, 2])
def test_every_way_to_cut_it(before, calls):
    """In three pieces, cut at any two places, and in pieces of any size: the text is the one an answer read at once has."""
    text = before + "\n\n" + block("deepseekv41", calls)
    whole = FunctionCallParser(TOOLS, "deepseekv41").parse_non_stream(text)[0]
    assert whole == before
    right = (before, [{"command": "ls\n\n"}] * calls)
    end = len(before) + 2 + len(f"<{D} calls>") + 3                # (behind it the block has begun)
    for i in range(end):
        for k in range(i, len(text) + 1):
            assert stream("deepseekv41", [text[:i], text[i:k], text[k:]]) == right, (text[:i], text[i:k])
    for size in range(1, len(text) + 1):
        assert stream("deepseekv41", [text[i:i + size] for i in range(0, len(text), size)]) == right, size


@pytest.mark.parametrize("reader", TAGS)
def test_token_by_token(reader):
    for line in (["\n\n"], ["\n", "\n"]):
        for tag in (["<", D, block(reader)[1 + len(D):]], [block(reader)]):
            assert stream(reader, ["I look.", *line, *tag]) == ("I look.", [{"command": "ls\n\n"}])


@pytest.mark.parametrize("reader", TAGS)
def test_a_blank_line_that_no_call_follows_stays(reader):
    for text in ("One.\n\nTwo.\n\n\n\nThree.\n", "One.\n\n", "\n\n", "\n", "a\n\n<b>\n\n", "One.\n\n<" + "p>x\n\n"):
        for size in range(1, len(text) + 1):
            assert stream(reader, [text[i:i + size] for i in range(0, len(text), size)]) == (text, []), (text, size)
