"""tool_reference inside tool_result must survive strict chat templates.

Befund (boot weg2_dkrnfnvfp4bbar1sw311090750, log lines ~4900-4935): Claude
Code sends ToolSearch results as ``tool_result`` blocks whose nested content
holds ``tool_reference`` items. The converter handed
``{"type": "tool_reference", "name": ...}`` straight to the chat template;
the NF model template (Qwen3.8-Flash-Next, chat_template.jinja bound from
/models/Qwen3.8-Flash-Next-NVFP4-nvidia) whitelists only
text/image/video item shapes and raises
``Unexpected item type in content.`` on anything else -- a 500 on BOTH
POST /v1/messages/count_tokens (handle_count_tokens) and the streaming
conversion of POST /v1/messages ("Error converting streaming request").
"""

import unittest
from pathlib import Path
from types import SimpleNamespace

from flliper.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()  # must precede imports that may pull in sgl_kernel

from jinja2 import Environment  # noqa: E402

from flliper.srt.entrypoints.anthropic.protocol import (  # noqa: E402
    AnthropicMessagesRequest,
)
from flliper.srt.entrypoints.anthropic.serving import (  # noqa: E402
    AnthropicServing,
)
from flliper.srt.entrypoints.openai.serving_chat import (  # noqa: E402
    normalize_assistant_tool_call_arguments,
)
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

# The real NF chat template, copied as fixture (identical to the overlay
# copy in Qwen3.8-Flash-Next-ABLITERATED-NVFP4-dealignai).
NF_TEMPLATE = (
    Path(__file__).parent / "nf_formb_chat_template_1109.jinja"
).read_text()


def _raise_exception(message):
    raise AssertionError(message)


def _render_nf(messages):
    """Render like OpenAIServingChat._apply_jinja_template does.

    Same pre-normalization of assistant tool-call arguments, same template
    variables; the parts-list content stays a list (the NF template is
    detected as the openai parts format -- that is what the boot log shows).
    """
    env = Environment()
    template = env.from_string(NF_TEMPLATE)
    for message in messages:
        normalize_assistant_tool_call_arguments(message)
    return template.render(
        messages=messages, tools=[], add_generation_prompt=True,
        raise_exception=_raise_exception,
    )


class _FakeOpenAIServingChat:
    """Just the surface the converter reads: tokenizer.chat_template."""

    def __init__(self, chat_template):
        self.tokenizer_manager = SimpleNamespace(
            tokenizer=SimpleNamespace(chat_template=chat_template)
        )

    def supports_native_reasoning_history(self):
        return False

    def wrap_reasoning_history(self, text):
        return f""


def _serving(chat_template):
    return AnthropicServing(_FakeOpenAIServingChat(chat_template))


def _toolsearch_request():
    """One Claude Code ToolSearch turn: tool_use, result with reference."""
    return AnthropicMessagesRequest.model_validate(
        {
            "model": "test-model",
            "max_tokens": 16,
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "call_1",
                            "name": "ToolSearch",
                            "input": {"query": "grep"},
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "call_1",
                            "content": [
                                {"type": "text", "text": "loaded tools"},
                                {
                                    "type": "tool_reference",
                                    "tool_name": "Grep",
                                },
                            ],
                        },
                        {"type": "text", "text": "thanks"},
                    ],
                },
            ],
        }
    )


class TestToolReferenceContentItem(unittest.TestCase):
    def test_strict_template_gets_text_part(self):
        """NF-style template: the reference arrives renderable as text."""
        serving = _serving(NF_TEMPLATE)
        chat_request = serving._convert_to_chat_completion_request(
            _toolsearch_request()
        )
        messages = chat_request.model_dump()["messages"]
        tool_message = [m for m in messages if m["role"] == "tool"][0]
        self.assertIn(
            {"type": "text", "text": "Tool loaded: Grep"},
            tool_message["content"],
        )
        self.assertNotIn(
            {"type": "tool_reference", "name": "Grep"},
            tool_message["content"],
        )
        # The whole converted conversation must render on the NF template
        # without hitting its raise_exception fallbacks.
        rendered = _render_nf(messages)
        self.assertIn("Tool loaded: Grep", rendered)

    def test_template_that_names_tool_reference_keeps_typed_part(self):
        """27B-style template (names the tag): typed part is preserved."""
        serving = _serving(
            "{% if item.type == 'tool_reference' %}{{ item.name }}{% endif %}"
        )
        chat_request = serving._convert_to_chat_completion_request(
            _toolsearch_request()
        )
        messages = chat_request.model_dump()["messages"]
        tool_message = [m for m in messages if m["role"] == "tool"][0]
        self.assertIn(
            {"type": "tool_reference", "name": "Grep"},
            tool_message["content"],
        )


class TestUnknownContentItems(unittest.TestCase):
    """Completeness: every remaining valid Anthropic block type survives."""

    def test_unknown_nested_item_counted_as_json_text(self):
        """Nested item no branch knows: counted via its JSON text."""
        serving = _serving(NF_TEMPLATE)
        request = AnthropicMessagesRequest.model_validate(
            {
                "model": "test-model",
                "max_tokens": 16,
                "messages": [
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "tool_use",
                                "id": "call_1",
                                "name": "Read",
                                "input": {},
                            }
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "call_1",
                                "content": [
                                    {
                                        "type": "container_upload",
                                        "file_id": "file_1",
                                    }
                                ],
                            },
                            {"type": "text", "text": "next"},
                        ],
                    },
                ],
            }
        )
        chat_request = serving._convert_to_chat_completion_request(request)
        messages = chat_request.model_dump()["messages"]
        tool_message = [m for m in messages if m["role"] == "tool"][0]
        rendered_tool = _render_nf([tool_message, {"role": "user",
                                                   "content": "next"}])
        self.assertIn("file_1", rendered_tool)
        rendered = _render_nf(messages)
        self.assertIn("file_1", rendered)

    def test_top_level_tool_reference_becomes_text(self):
        """Refs placed directly in a content list render as text too."""
        serving = _serving(NF_TEMPLATE)
        request = AnthropicMessagesRequest.model_validate(
            {
                "model": "test-model",
                "max_tokens": 16,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "tool_reference", "tool_name": "Grep"},
                            {"type": "text", "text": "which tool?"},
                        ],
                    }
                ],
            }
        )
        chat_request = serving._convert_to_chat_completion_request(request)
        rendered = _render_nf(chat_request.model_dump()["messages"])
        self.assertIn("Tool loaded: Grep", rendered)
        self.assertIn("which tool?", rendered)

    def test_unknown_top_level_block_skipped_not_500(self):
        """Unmodelled top-level tag: named skip, the turn still converts."""
        serving = _serving(NF_TEMPLATE)
        request = AnthropicMessagesRequest.model_validate(
            {
                "model": "test-model",
                "max_tokens": 16,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "web_search_tool_result",
                                "content": [],
                            },
                            {"type": "text", "text": "hello"},
                        ],
                    }
                ],
            }
        )
        chat_request = serving._convert_to_chat_completion_request(request)
        messages = chat_request.model_dump()["messages"]
        self.assertEqual(messages[-1]["content"], "hello")

    def test_note_fires_once_per_type_per_process(self):
        serving = _serving(NF_TEMPLATE)  # noqa: F841 - keep fake shape parity
        from flliper.srt.entrypoints.anthropic.serving import (
            _should_note_unknown_block,
        )

        self.assertTrue(_should_note_unknown_block("ctype1109_probe"))
        self.assertFalse(_should_note_unknown_block("ctype1109_probe"))


def _tool_result_request(nested_items, top_level=None):
    """ToolSearch-shaped turn with arbitrary nested items (review 1109)."""
    user_content = [
        {"type": "tool_result", "tool_use_id": "call_1", "content": nested_items}
    ]
    user_content += top_level or []
    user_content.append({"type": "text", "text": "next"})
    return AnthropicMessagesRequest.model_validate(
        {
            "model": "test-model",
            "max_tokens": 16,
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "call_1",
                            "name": "ToolSearch",
                            "input": {},
                        }
                    ],
                },
                {"role": "user", "content": user_content},
            ],
        }
    )


class TestReviewCtype1109(unittest.TestCase):
    """Review findings on b2a8c0891/521b7bfad."""

    def test_detection_needs_quoted_literal_not_the_word(self):
        from flliper.srt.entrypoints.anthropic.serving import (
            _chat_template_handles_tool_reference as handles,
        )

        self.assertFalse(handles(NF_TEMPLATE))
        self.assertFalse(handles(None))
        # Word in a Jinja comment or in prose: NOT a dispatching template.
        self.assertFalse(
            handles("{#- tool_reference parts are not supported -#}" + NF_TEMPLATE)
        )
        self.assertFalse(handles("{{ 'see tool_reference docs' }}"))
        # Every dispatch form carries the quoted literal.
        self.assertTrue(handles("{% if item.type == 'tool_reference' %}{% endif %}"))
        self.assertTrue(handles('{% if tr.type == "tool_reference" %}{% endif %}'))
        self.assertTrue(
            handles("{% if item.type in ['text', 'tool_reference'] %}{% endif %}")
        )

    def test_comment_only_template_gets_text_part(self):
        serving = _serving("{# tool_reference #}" + NF_TEMPLATE)
        messages = serving._convert_to_chat_completion_request(
            _toolsearch_request()
        ).model_dump()["messages"]
        tool_message = [m for m in messages if m["role"] == "tool"][0]
        self.assertIn(
            {"type": "text", "text": "Tool loaded: Grep"}, tool_message["content"]
        )

    def test_empty_or_missing_names_never_raise(self):
        """Empty/missing names, both placements: converts and renders."""
        request = _tool_result_request(
            [
                {"type": "tool_reference"},
                {"type": "tool_reference", "tool_name": ""},
                {"type": "tool_reference", "name": None},
            ],
            top_level=[
                {"type": "tool_reference"},
                {"type": "tool_reference", "name": ""},
            ],
        )
        for template in (
            NF_TEMPLATE,
            "{% if item.type == 'tool_reference' %}{% endif %}",
        ):
            messages = _serving(template)._convert_to_chat_completion_request(
                request
            ).model_dump()["messages"]
            self.assertEqual(messages[-1], {"role": "user", "content": "next"})
        rendered = _render_nf(
            _serving(NF_TEMPLATE)
            ._convert_to_chat_completion_request(request)
            .model_dump()["messages"]
        )
        self.assertIn("next", rendered)

    def test_top_level_typed_on_template_that_names_tag(self):
        serving = _serving("{% if item.type == 'tool_reference' %}{% endif %}")
        request = _tool_result_request(
            [{"type": "text", "text": "x"}],
            top_level=[{"type": "tool_reference", "tool_name": "Grep"}],
        )
        messages = serving._convert_to_chat_completion_request(
            request
        ).model_dump()["messages"]
        self.assertIn(
            {"type": "tool_reference", "name": "Grep"}, messages[-1]["content"]
        )

    def test_base64_document_is_elided_not_dumped(self):
        """A PDF via Read must not land as megabytes of base64 prompt text."""
        blob = "QUJD" * 5000
        request = _tool_result_request(
            [
                {
                    "type": "document",
                    "title": "spec.pdf",
                    "source": {
                        "type": "base64",
                        "media_type": "application/pdf",
                        "data": blob,
                    },
                },
                {
                    "type": "document",
                    "source": {"type": "text", "data": "plain doc body"},
                },
            ]
        )
        messages = _serving(NF_TEMPLATE)._convert_to_chat_completion_request(
            request
        ).model_dump()["messages"]
        tool_message = [m for m in messages if m["role"] == "tool"][0]
        flat = str(tool_message["content"])
        self.assertNotIn(blob[:400], flat)
        self.assertIn(f"<{len(blob)} base64 chars omitted>", flat)
        self.assertIn("spec.pdf", flat)
        self.assertIn("plain doc body", flat)
        self.assertLess(len(flat), 2000)
        self.assertIn("plain doc body", _render_nf(messages))


if __name__ == "__main__":
    unittest.main()
