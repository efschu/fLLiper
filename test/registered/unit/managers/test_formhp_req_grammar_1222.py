# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222: the summary line of a finished request says what constrained its output.

90 % of the masked decode rounds since 21.12. belonged to one job, and the log named nobody: found by comparing token sums with a counter. The requests here go through the
real chat layer (its protocol, the function-call parser's rule, the sampling parameters) into the real line.
* tools on ``auto`` are free (what an agent sends); ``strict`` tools, ``required`` and a named function are ``tools:<kind>``;
* a response format, a regex, an ebnf are their kind, also beside a tool choice (they go before it).
"""
from __future__ import annotations

import os
import types
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.test.test_utils import maybe_stub_sgl_kernel  # noqa: E402

maybe_stub_sgl_kernel()

import pytest  # noqa: E402

from flliper.srt.entrypoints.openai.protocol import ChatCompletionRequest, MessageProcessingResult  # noqa: E402
from flliper.srt.entrypoints.openai.serving_chat import OpenAIServingChat  # noqa: E402
from flliper.srt.function_call.function_call_parser import FunctionCallParser  # noqa: E402
from flliper.srt.managers import tokenizer_manager as TM  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

SCHEMA = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}


def _tools(strict=False):
    f = {"name": "lookup", "description": "Look a symbol up.", "parameters": SCHEMA}
    return [{"type": "function", "function": dict(f, strict=True) if strict else f}]


@pytest.fixture
def chat():
    tm = types.SimpleNamespace(
        model_config=mock.Mock(is_multimodal=False), chat_template_name="llama-3", tokenizer=mock.Mock(chat_template=None, bos_token_id=1),
        server_args=mock.Mock(enable_cache_report=False, tool_call_parser="mistral", reasoning_parser=None, stream_response_default_include_usage=False),
        generate_request=mock.Mock(), create_abort_task=mock.Mock())
    tm.model_config.hf_config = mock.Mock(architectures=["LlamaForCausalLM"])
    template = types.SimpleNamespace(chat_template_name="llama-3", jinja_template_content_format=None, completion_template_name=None, reasoning_config=None, force_reasoning=False)
    return OpenAIServingChat(tm, template)


def _line(chat, **extra):
    """A request of a client -> the end of its FORMHP-REQ-DONE line."""
    req = ChatCompletionRequest(model="x", messages=[{"role": "user", "content": "Hi?"}], max_tokens=100, **extra)
    constraint = None
    if req.tools and req.tool_choice != "none":              # serving_chat._apply_jinja_template's call
        constraint = FunctionCallParser(req.tools, "mistral").get_structure_constraint(req.tool_choice, parallel_tool_calls=req.parallel_tool_calls)
    done = MessageProcessingResult(prompt="", prompt_ids=[1, 2, 3], image_data=None, audio_data=None, video_data=None, modalities=[], stop=[], tool_call_constraint=constraint)
    with mock.patch.object(chat, "_process_messages", return_value=done):
        obj, _ = chat._convert_to_internal_request(req)
    meta = {"prompt_tokens": 3, "cached_tokens": 0, "completion_tokens": 9, "finish_reason": {"type": "stop"}}
    line = TM._formhp_req_done_line("r", meta, 0.1, 1.0, 100, ("xhigh", "low"), TM._formhp_req_grammar(types.SimpleNamespace(obj=obj)))
    assert " end=stop effort=xhigh->low grammar=" in line
    return line.rsplit("grammar=", 1)[1], constraint


def test_tools_on_auto_are_free_as_an_agent_sends_them(chat):
    assert _line(chat) == ("-", None)
    assert _line(chat, tools=_tools()) == ("-", None)
    assert _line(chat, tools=_tools(), tool_choice="none")[0] == "-"


@pytest.mark.parametrize("extra", [dict(tools=_tools(strict=True)), dict(tools=_tools(), tool_choice="required"),
                                   dict(tools=_tools(), tool_choice={"type": "function", "function": {"name": "lookup"}}),
                                   dict(tools=_tools(), tool_choice="required", response_format={"type": "text"})])
def test_a_tool_choice_that_constrains_is_named_as_the_tools(chat, extra):
    kind, constraint = _line(chat, **extra)
    assert constraint is not None and kind == "tools:" + constraint[0] and constraint[0] in ("json_schema", "structural_tag")


@pytest.mark.parametrize("extra, kind", [
    (dict(response_format={"type": "json_schema", "json_schema": {"name": "entry", "schema": SCHEMA}}), "json_schema"),
    (dict(response_format={"type": "json_object"}), "json_schema"),
    (dict(regex="[a-z]+"), "regex"),
    (dict(ebnf='root ::= "a"'), "ebnf"),
    (dict(response_format={"type": "json_schema", "json_schema": {"name": "entry", "schema": SCHEMA}}, tools=_tools(), tool_choice="required"), "json_schema"),
])
def test_a_format_of_the_request_itself_is_its_kind(chat, extra, kind):
    assert _line(chat, **extra)[0] == kind


def test_a_request_without_parameters_and_an_older_caller():
    assert TM._formhp_req_grammar(types.SimpleNamespace(obj=types.SimpleNamespace())) == "-"
    assert TM._formhp_req_grammar(types.SimpleNamespace(obj=types.SimpleNamespace(sampling_params=[{}]))) == "-"
    assert "grammar=" not in TM._formhp_req_done_line("r", {"prompt_tokens": 5}, 0.0, 0.0, None)
