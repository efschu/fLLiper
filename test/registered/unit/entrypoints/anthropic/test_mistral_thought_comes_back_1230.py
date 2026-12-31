# SPDX-License-Identifier: Apache-2.0
"""A thought a client sends back over ``/v1/messages`` is a thought for the NemoChonk models too: [THINK] and [/THINK] are their own tokens, as over ``/v1/chat/completions``.

mistral_common encodes the conversation itself, so there is no chat template that says whether it takes ``reasoning_content``. The server took that for a no and wrote the markers into the text, where
they are plain characters: the model read its own thought as something it had said, and the prompt was another one from the first token of the answer on -- it was read again on every turn.

Needs mistral_common >= 2 (as test_mistral_structured_1219.py); the checkpoint's own tokenizer is taken beside the small one where ``NEMOCHONK_TEKKEN_DIR`` names it."""

import os
import sys
from types import SimpleNamespace as NS
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.test.test_utils import maybe_stub_sgl_kernel  # noqa: E402

maybe_stub_sgl_kernel()

import pytest  # noqa: E402

from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

mistral_common = pytest.importorskip("mistral_common")
if int(str(mistral_common.__version__).split(".")[0]) < 2:
    pytest.skip("NOT RUN: needs mistral_common >= 2", allow_module_level=True)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "constrained"))
from test_mistral_structured_1219 import REAL_DIRS, load, write_small_tekken  # noqa: E402

from flliper.srt.entrypoints.anthropic.protocol import AnthropicMessagesRequest  # noqa: E402
from flliper.srt.entrypoints.anthropic.serving import AnthropicServing  # noqa: E402
from flliper.srt.entrypoints.openai.protocol import ChatCompletionRequest  # noqa: E402
from flliper.srt.entrypoints.openai.serving_chat import OpenAIServingChat  # noqa: E402

TOOL = {"type": "object", "properties": {"command": {"type": "string"}}}


@pytest.fixture(scope="module", params=["small", "real"])
def chat(request, tmp_path_factory):
    at = write_small_tekken(str(tmp_path_factory.mktemp("tekken"))) if request.param == "small" else next((d for d in REAL_DIRS if d and os.path.isfile(os.path.join(d, "tekken.json"))), None)
    if at is None:
        pytest.skip("NOT RUN: NEMOCHONK_TEKKEN_DIR names no folder with the model's tokenizer")
    args = mock.Mock(tool_call_parser="mistral", reasoning_parser="mistral", chat_template_default_kwargs=None, preferred_sampling_params=None, context_length=None)
    model = mock.Mock(is_multimodal=False, hf_config=mock.Mock(model_type="x", architectures=["MistralLarge5ForCausalLM"]))
    model.get_default_sampling_params.return_value = {}
    engine = NS(tokenizer=load(at), server_args=args, model_config=model)
    template = NS(chat_template_name=None, jinja_template_content_format="openai", force_reasoning=False, reasoning_config=None)
    return OpenAIServingChat(engine, template)


def test_both_routes_make_the_same_prompt(chat):
    tok = chat.tokenizer_manager.tokenizer
    think, end, call = (tok.convert_tokens_to_ids(x) for x in ("[THINK]", "[/THINK]", "[TOOL_CALLS]"))
    assert chat.supports_native_reasoning_history()
    said = {"type": "text", "text": "I look."}
    for thoughts in (["First this."], ["First this.", "Then that."]):
        for blocks in ([said], [said, {"type": "tool_use", "id": "toolu_aaaaaaaaa", "name": "run", "input": {"command": "ls"}}]):
            behind = [{"type": "tool_result", "tool_use_id": "toolu_aaaaaaaaa", "content": "ok"}] if len(blocks) > 1 else "Go on."
            asked = AnthropicMessagesRequest(
                model="m", max_tokens=9, tools=[{"name": "run", "description": "x", "input_schema": TOOL}],
                messages=[{"role": "user", "content": "Please."}, {"role": "assistant", "content": [{"type": "thinking", "thinking": t} for t in thoughts] + blocks}, {"role": "user", "content": behind}])
            ours = AnthropicServing(chat)._convert_to_chat_completion_request(asked)
            assert ours.messages[1].reasoning_content == "\n".join(thoughts) and "[THINK]" not in str(ours.messages[1].content)
            ids = list(chat._process_messages(ours, False).prompt_ids)
            assert ids.count(think) == ids.count(end) == 1 and ids.count(call) == len(blocks) - 1

            turn = {"role": "assistant", "content": "I look.", "reasoning_content": "\n".join(thoughts)}
            if len(blocks) > 1:
                turn["tool_calls"] = [{"id": "toolu_aaaaaaaaa", "type": "function", "function": {"name": "run", "arguments": '{"command": "ls"}'}}]
            last = {"role": "tool", "tool_call_id": "toolu_aaaaaaaaa", "content": "ok"} if len(blocks) > 1 else {"role": "user", "content": "Go on."}
            theirs = ChatCompletionRequest(model="m", messages=[{"role": "user", "content": "Please."}, turn, last], tools=[{"type": "function", "function": {"name": "run", "description": "x", "parameters": TOOL}}],
                                           reasoning_effort=ours.reasoning_effort)
            assert ids == list(chat._process_messages(theirs, False).prompt_ids)


def test_a_tokenizer_without_the_markers_gets_the_text(chat):
    tok = chat.tokenizer_manager.tokenizer
    with mock.patch.object(tok, "_encodes_reasoning_content", False):
        assert not chat.supports_native_reasoning_history()
    with mock.patch.object(chat.tokenizer_manager, "tokenizer", mock.MagicMock(chat_template="{{ messages }}")):
        assert not chat.supports_native_reasoning_history(), "a stand-in answers every question with an object"
