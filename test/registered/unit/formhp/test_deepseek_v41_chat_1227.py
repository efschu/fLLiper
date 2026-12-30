"""DeepSeek-V4.1 over the chat API: its own template instead of V4's encoder, thinking told from the answer by the template's rule, tool calls with V4.1's tag names."""
import json
from types import SimpleNamespace as NS

import pytest

from flliper.srt.entrypoints.openai.chat_encoding import resolve_chat_encoding_spec
from flliper.srt.entrypoints.openai.protocol import Function, Tool
from flliper.srt.function_call.function_call_parser import FunctionCallParser
from flliper.srt.parser import template_detection as TD
from flliper.srt.parser.reasoning_parser import ReasoningParser, deepseek_v41_thinks

TOOLS = [Tool(type="function", function=Function(name=n, parameters={"type": "object", "properties": {"ort": {"type": "string"}, "tage": {"type": "integer"}}})) for n in ("wetter", "uhr")]
CALL = ('<｜DSML｜ calls>\n<｜DSML｜ invoke name="wetter">\n<｜DSML｜ parameter name="ort" string="true">Berlin</｜DSML｜ parameter>\n<｜DSML｜ parameter name="tage" string="false">3</｜DSML｜ parameter>\n'
        '</｜DSML｜ invoke>\n<｜DSML｜ invoke name="uhr">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>')


def test_its_own_template_is_used():
    config, with_template = (lambda a: NS(architectures=[a])), NS(chat_template="x")
    assert resolve_chat_encoding_spec(hf_config=config("DeepseekV41ForCausalLM"), tokenizer=with_template) is None
    assert resolve_chat_encoding_spec(hf_config=config("DeepseekV4ForCausalLM"), tokenizer=with_template) == "dsv4"
    assert resolve_chat_encoding_spec(hf_config=config("DeepseekV41ForCausalLM"), tokenizer=NS(chat_template=None)) == "dsv4"


@pytest.mark.parametrize("kwargs,effort,want", [
    (None, None, True), (None, "low", True), (None, "none", False), ({"thinking": False}, "high", False), ({"enable_thinking": True}, "none", True), ({"enable_thinking": False}, None, False),
    ({"thinking_mode": "chat", "thinking": True}, None, False), ({"thinking_mode": "thinking"}, "none", True), ({"reasoning_effort": "none"}, None, False)])
def test_when_it_thinks_is_the_templates_rule(kwargs, effort, want):
    assert deepseek_v41_thinks(kwargs, effort) is want


@pytest.mark.parametrize("step", [1, 3, 1000])
def test_the_thoughts_are_told_from_the_answer(step):
    """The prompt ends with ``<think>``: the text begins inside the thoughts."""
    text, p = "17 mal 20 ist 340, dazu 51.</think>391", ReasoningParser("deepseek-v41", stream_reasoning=True, force_reasoning=True)
    parts = [p.parse_stream_chunk(text[i:i + step]) for i in range(0, len(text), step)]
    assert "".join(r or "" for r, _ in parts) == "17 mal 20 ist 340, dazu 51." and "".join(n or "" for _, n in parts) == "391"
    p = ReasoningParser("deepseek-v41", stream_reasoning=True, force_reasoning=False)
    parts = [p.parse_stream_chunk(c) for c in ("Lissa", "bon.")]
    assert "".join(n or "" for _, n in parts) == "Lissabon." and not any(r for r, _ in parts)


def test_tool_calls_in_one_piece():
    p = FunctionCallParser(TOOLS, "deepseekv41")
    text, calls = p.parse_non_stream("Ich sehe nach.\n\n" + CALL)
    assert text == "Ich sehe nach." and [c.name for c in calls] == ["wetter", "uhr"]
    assert json.loads(calls[0].parameters) == {"ort": "Berlin", "tage": 3} and json.loads(calls[1].parameters) == {}


@pytest.mark.parametrize("step", [1, 2, 7, 40])
def test_tool_calls_as_they_are_written(step):
    p, text, names, args = FunctionCallParser(TOOLS, "deepseekv41"), "", {}, {}
    whole = "Ich sehe nach.\n\n" + CALL
    for i in range(0, len(whole), step):
        t, calls = p.parse_stream_chunk(whole[i:i + step])
        text += t or ""
        for c in calls:
            if c.name:
                names[c.tool_index] = c.name
            args[c.tool_index] = args.get(c.tool_index, "") + (c.parameters or "")
    assert names == {0: "wetter", 1: "uhr"} and json.loads(args[0]) == {"ort": "Berlin", "tage": 3} and json.loads(args[1] or "{}") == {}
    assert text.strip() == "Ich sehe nach." and "DSML" not in text


def test_v4_keeps_its_own_names():
    p = FunctionCallParser(TOOLS, "deepseekv4")
    _t, calls = p.parse_non_stream(CALL.replace("｜ calls", "｜tool_calls").replace("｜ ", "｜"))
    assert [c.name for c in calls] == ["wetter", "uhr"]
    names = [r.name for r in TD.TOOL_CALL_PARSER_RULES]
    assert names.index("deepseek_v41") < names.index("deepseek_v4")
