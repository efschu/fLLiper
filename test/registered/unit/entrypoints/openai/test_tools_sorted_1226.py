"""The tools of a chat request stand in the prompt in the order of their names (FLLIPER_TOOLS_SORTED, 26.12.2026).

A client with several MCP servers sends their tools in changing order. They stand at the beginning of the prompt: behind
the first one that stands elsewhere no cache knows the conversation, and all of it is computed again.

No GPU, no model: run with CUDA_VISIBLE_DEVICES=99.
"""

from flliper.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()  # must precede any import that pulls in sgl_kernel

import os
import random
import unittest
from typing import Optional
from unittest.mock import Mock, patch

from flliper.srt.entrypoints.openai.protocol import ChatCompletionRequest
from flliper.srt.entrypoints.openai.serving_chat import OpenAIServingChat
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class _TokenizerManager:
    def __init__(self):
        self.model_config = Mock(is_multimodal=False)
        self.server_args = Mock(
            enable_cache_report=False,
            tool_call_parser="hermes",
            reasoning_parser=None,
            stream_response_default_include_usage=False,
        )
        self.model_config.hf_config = Mock(architectures=["LlamaForCausalLM"])
        self.tokenizer = Mock()
        self.tokenizer.encode.return_value = [1, 2, 3]
        self.tokenizer.chat_template = None
        self.tokenizer.bos_token_id = 1
        # A bare Mock has every attribute, and all of them are true: these three
        # mark a tokenizer of mistral_common (mistral_utils sets them).
        self.tokenizer._chat_template_tokenizes = False
        self.tokenizer._ml_always_reasons = False
        self.tokenizer._ml_json_schema_setting = False


class _TemplateManager:
    def __init__(self):
        self.chat_template_name: Optional[str] = None
        self.jinja_template_content_format: Optional[str] = "string"
        self.completion_template_name: Optional[str] = None
        self.reasoning_config = None
        self.force_reasoning = False


NAMES = ["Read", "Bash", "mcp__mail__folders", "mcp__memory__context", "mcp__chat__ask", "mcp__accounts__list"]


def _request(names, **more) -> ChatCompletionRequest:
    tools = [
        {"type": "function", "function": {"name": n, "description": f"about {n}", "parameters": {"type": "object", "properties": {"b": {}, "a": {}}}}}
        for n in names
    ]
    return ChatCompletionRequest(model="x", messages=[{"role": "user", "content": "hello"}], tools=tools, **more)


class TestToolsSorted(unittest.TestCase):
    def setUp(self):
        self.tm = _TokenizerManager()
        self.chat = OpenAIServingChat(self.tm, _TemplateManager())

    def _rendered(self, names, **more):
        self.tm.tokenizer.apply_chat_template.reset_mock()
        request = _request(names, **more)
        self.chat._process_messages(request, is_multimodal=False)
        return self.tm.tokenizer.apply_chat_template.call_args.kwargs["tools"], request

    def test_every_order_gives_the_same_prompt(self):
        first, _ = self._rendered(NAMES)
        self.assertEqual(len(first), len(NAMES))
        for seed in range(8):
            names = random.Random(seed).sample(NAMES, len(NAMES))
            tools, request = self._rendered(names)
            self.assertEqual(tools, first)
            self.assertEqual([t.function.name for t in request.tools], sorted(NAMES))

    def test_nothing_inside_a_tool_is_touched(self):
        tools, _ = self._rendered(NAMES)
        for tool in tools:
            function = tool.get("function", tool)
            self.assertEqual(function["description"], "about " + function["name"])
            self.assertEqual(list(function["parameters"]["properties"]), ["b", "a"])

    def test_switched_off_the_order_is_the_clients(self):
        with patch.dict(os.environ, {"FLLIPER_TOOLS_SORTED": "0"}):
            _, request = self._rendered(NAMES)
        self.assertEqual([t.function.name for t in request.tools], NAMES)

    def test_a_named_tool_is_still_the_one_that_is_shown(self):
        tools, _ = self._rendered(NAMES, tool_choice={"type": "function", "function": {"name": "mcp__chat__ask"}})
        self.assertEqual([t.get("function", t)["name"] for t in tools], ["mcp__chat__ask"])

    def test_a_request_without_tools(self):
        request = ChatCompletionRequest(model="x", messages=[{"role": "user", "content": "hello"}])
        self.chat._process_messages(request, is_multimodal=False)
        self.assertFalse(request.tools)


if __name__ == "__main__":
    unittest.main()
