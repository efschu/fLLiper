"""CHAT-TOOLS (entrypoints/openai/tools_seen): the log says what changed in front of a conversation, never what it says.

No GPU, no model: run with CUDA_VISIBLE_DEVICES=99.
"""

from flliper.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()  # must precede any import that pulls in sgl_kernel

import os
import unittest
from typing import Optional
from unittest.mock import Mock, patch

from flliper.srt.entrypoints.openai import tools_seen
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


NAMES = ["Read", "Bash", "mcp__mail__folders", "mcp__memory__context"]
LOG = "flliper.srt.entrypoints.openai.tools_seen"


def _request(names=NAMES, system="You are careful.", about=None) -> ChatCompletionRequest:
    about = about or {}
    tools = [{"type": "function", "function": {"name": n, "description": about.get(n, f"about {n}"), "parameters": {"type": "object"}}} for n in names]
    return ChatCompletionRequest(model="x", messages=[{"role": "system", "content": system}, {"role": "user", "content": "a secret question"}], tools=tools)


class TestToolsSeen(unittest.TestCase):
    def setUp(self):
        self.seen = tools_seen.Seen()
        self.first = self._look()

    def _look(self, rid="r", **what):
        q = _request(**what)
        return self.seen.look(rid, q.tools, q.messages)

    def _part(self, line, name):
        return line.split(name + "=[")[1].split("]")[0].split()

    def test_the_first_request_is_named_and_the_same_again_is_not(self):
        self.assertIn("set=1 new tools=4", self.first)
        self.assertNotIn("against", self.first)
        self.assertIsNone(self._look())

    def test_another_order_is_no_change(self):
        self.assertIsNone(self._look(names=NAMES[::-1]))

    def test_a_missing_tool_and_its_return(self):
        gone = self._look(names=NAMES[:-1])
        self.assertEqual([len(self._part(gone, k)) for k in ("missing", "added", "changed")], [1, 0, 0])
        self.assertIn("system=same", gone)
        back = self._look()
        self.assertIn("set=1 known tools=4", back)
        self.assertEqual(self._part(back, "added"), self._part(gone, "missing"))

    def test_another_description_is_a_changed_tool(self):
        line = self._look(about={"Bash": "runs a command"})
        self.assertEqual([len(self._part(line, k)) for k in ("missing", "added", "changed")], [0, 0, 1])

    def test_another_system_text(self):
        line = self._look(system="You are quick.")
        self.assertEqual([len(self._part(line, k)) for k in ("missing", "added", "changed")], [0, 0, 0])
        self.assertTrue(line.endswith("system=other"))

    def test_no_name_and_no_text_in_a_line(self):
        lines = [self.first, self._look(names=NAMES[:-1], system="A private text.", about={"Bash": "a private description"})]
        for word in [*NAMES, "mail", "memory", "careful", "private", "secret", "about"]:
            for line in lines:
                self.assertNotIn(word, line)

    def test_two_tools_of_one_name_and_many_sets(self):
        self.assertIn("tools=2", self._look(names=["Bash", "Bash"]))
        for i in range(3 * tools_seen.KEEP):
            self.assertIsNotNone(self._look(system=f"number {i}"))
        self.assertLessEqual(len(self.seen.sets), tools_seen.KEEP)

    def test_every_chat_request_passes_it_and_the_switch(self):
        chat = OpenAIServingChat(_TokenizerManager(), _TemplateManager())
        with patch.object(tools_seen, "_SEEN", tools_seen.Seen()):
            with self.assertLogs(LOG, level="INFO") as got:
                chat._process_messages(_request(), is_multimodal=False)
            self.assertIn("CHAT-TOOLS rid=", got.output[0])
            with patch.dict(os.environ, {"FLLIPER_TOOLS_SEEN": "0"}), self.assertNoLogs(LOG, level="INFO"):
                chat._process_messages(_request(names=NAMES[:1]), is_multimodal=False)

    def test_a_broken_request_is_answered_all_the_same(self):
        with self.assertLogs(LOG, level="WARNING"):
            tools_seen.note("r", [object()], None)


if __name__ == "__main__":
    unittest.main()
