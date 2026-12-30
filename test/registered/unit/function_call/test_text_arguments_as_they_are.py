# SPDX-License-Identifier: Apache-2.0
"""A text argument of a call comes through as the model wrote it, to its first and last blank and line break, whole and in a stream of any pieces, from the readers of all the models served here.

DeepSeek's cut them off. A file lost its last line break, and an edit the indentation of its first line: the new line of a program stood where it does not belong. The model writes a text as it is between its tags (its own chat template
does so with the calls of earlier turns, and SGLang's reader says the same of DeepSeek's reference parser)."""

from __future__ import annotations

import json

import pytest

from flliper.srt.entrypoints.openai.protocol import Function, Tool
from flliper.srt.function_call.function_call_parser import FunctionCallParser
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

TOOLS = [Tool(type="function", function=Function(name="edit", parameters={"type": "object", "properties": {"old": {"type": "string"}, "new": {"type": "string"}, "n": {"type": "integer"}}}))]
D = "｜DSML｜"


def tags(arguments, space):
    lines = [f'<{D}{space}parameter name="{k}" string="{"true" if isinstance(v, str) else "false"}">{v}</{D}{space}parameter>' for k, v in arguments.items()]
    return f'<{D}{space}invoke name="edit">\n' + "\n".join(lines) + f"\n</{D}{space}invoke>"


#: how each model writes a call
CALLS = {
    "mistral": lambda a: "[TOOL_CALLS]edit[ARGS]" + json.dumps(a),
    "qwen3_coder": lambda a: "<tool_call>\n<function=edit>\n" + "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in a.items()) + "</function>\n</tool_call>",
    "deepseekv41": lambda a: f"<{D} calls>\n{tags(a, ' ')}\n</{D} calls>",
    "deepseekv4": lambda a: f"<{D}tool_calls>\n{tags(a, '')}\n</{D}tool_calls>",
}
TEXTS = {
    "indented": ("    return 1", "        return 2"), "a_line_break_behind": ("a\n", "b\n\n"), "both": ("\n\n x \n", "\t"), "blank": (" ", "\n"), "empty": ("", "x"), "plain": ("a b", "c"),
    "like_a_closing_tag": ("x </", "a parameter "), "marks": ("<b> [x] {y} ", "\\n \"q\" "),
}


@pytest.mark.parametrize("texts", TEXTS.values(), ids=TEXTS)
@pytest.mark.parametrize("model", CALLS)
def test_a_text_comes_through_as_it_is(model, texts):
    arguments = dict(zip(("old", "new"), texts), n=3)
    text = CALLS[model](arguments)
    assert [[c.name, json.loads(c.parameters)] for c in FunctionCallParser(TOOLS, model).parse_non_stream(text)[1]] == [["edit", arguments]]
    for step in (*range(1, 12), 40, len(text)):
        parser, calls = FunctionCallParser(TOOLS, model), {}
        for i in range(0, len(text), step):
            for c in parser.parse_stream_chunk(text[i : i + step])[1]:
                of = calls.setdefault(c.tool_index, ["", ""])
                of[0], of[1] = of[0] + (c.name or ""), of[1] + (c.parameters or "")
        assert [[n, json.loads(a)] for n, a in calls.values()] == [["edit", arguments]], step
