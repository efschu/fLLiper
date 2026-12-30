# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222 (v100, the front's share of a turn): a multimodal model whose requests go on as ids (Mistral Large 5: the tokenizer encodes the chat itself, images as
stand-in blocks) has its conversation no longer decoded back into a text nobody reads -- 35 ms a turn at 148k tokens. Every other multimodal model keeps its
text, and the responses endpoint, which took the text, takes the ids where they go on."""
import asyncio
import os
import sys
import types
import unittest
from unittest.mock import patch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_serving_chat as TS  # noqa: E402
from flliper.srt.entrypoints.openai import serving_chat as SC  # noqa: E402
from flliper.srt.entrypoints.openai.protocol import ChatCompletionRequest, ResponsesRequest  # noqa: E402
from flliper.srt.entrypoints.openai.serving_responses import OpenAIServingResponses  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

IDS = [1, 3, 1010, 2020, 4]


def serving(cls, standins):
    tm = TS._MockTokenizerManager()
    tm.model_config.is_multimodal = True
    tm.tokenizer.apply_chat_template = lambda *a, **k: list(IDS) if k.get("tokenize", True) else "rendered"
    tm.tokenizer.encode = lambda *a, **k: list(IDS)
    tm.tokenizer._ml_image_standins = standins
    tmpl = TS._MockTemplateManager()
    tmpl.chat_template_name = None
    tmpl.jinja_template_content_format = "openai"
    return cls(tm, tmpl)


def chat_request():
    return ChatCompletionRequest(model="x", messages=[{"role": "user", "content": "hello"}], max_tokens=5)


class IdsGoOn(unittest.TestCase):
    def convert(self, standins):
        decoded = []
        with patch.object(SC.pdflip_group_seg, "seg_decode", lambda tok, ids, **k: (decoded.append(list(ids)), "the text")[1]):
            g, _ = serving(SC.OpenAIServingChat, standins)._convert_to_internal_request(chat_request(), None)
        return g, decoded

    def test_the_text_is_not_made_where_the_ids_go_on(self):
        g, decoded = self.convert(True)
        self.assertEqual((g.input_ids, g.text, decoded), (IDS, None, []))

    def test_another_multimodal_model_keeps_its_text(self):
        for standins in (False, None, types.SimpleNamespace()):                    # not set, or a stand-in object that answers everything
            g, decoded = self.convert(standins)
            self.assertEqual((g.input_ids, g.text, decoded), (None, "the text", [IDS]))

    def test_the_responses_endpoint_takes_the_same_way(self):
        req = ResponsesRequest(model="x", input="hello")
        for standins, want in ((True, IDS), (False, "the text")):
            s = serving(OpenAIServingResponses, standins)
            with patch.object(SC.pdflip_group_seg, "seg_decode", lambda tok, ids, **k: "the text"):
                _, asked, engine, processed = asyncio.run(s._make_request(req, None, s.tokenizer_manager.tokenizer))
            self.assertEqual((asked, engine), ([want], [want]))
            self.assertEqual(processed.prompt_ids, IDS)


class ReusedIds(unittest.TestCase):
    """qwen-1224: a multimodal model whose text-only chats go on as their rendered ids (FLLIPER_ENABLE_REUSE_TEXT_ONLY_PROMPT_IDS: the round trip through the text is the identity, probed at the boot)
    had the text made all the same, on every turn: 15 ms at 217 000 tokens."""

    IMAGE = [{"type": "text", "text": "what is this"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]

    def serve(self, cls=SC.OpenAIServingChat):
        s = serving(cls, False)
        s._reuse_text_only_prompt_ids, s._tokenizer_auto_adds_specials, s.chat_encoding_spec = True, False, None
        s.tokenizer_manager.model_config.hf_config = types.SimpleNamespace(architectures=["Qwen4ExpForConditionalGeneration"])
        return s

    def convert(self, content="hello", handoff=lambda rid: False):
        decoded = []
        req = ChatCompletionRequest(model="x", messages=[{"role": "user", "content": content}], max_tokens=5)
        with patch.object(SC.pdflip_group_seg, "seg_decode", lambda tok, ids, **k: (decoded.append(list(ids)), "the text")[1]), patch.object(SC.pdflip_handoff, "exists", handoff):
            g, _ = self.serve()._convert_to_internal_request(req, None)
        return g, decoded

    def test_a_chat_without_images_makes_no_text(self):
        g, decoded = self.convert()
        self.assertEqual((g.input_ids, g.text, decoded), (IDS, None, []))

    def test_an_image_needs_its_text(self):
        g, decoded = self.convert(self.IMAGE)
        self.assertEqual((g.input_ids, g.text, decoded), (None, "the text", [IDS]))

    def test_switched_off_the_text_is_made_on_every_turn_as_before(self):
        """qwen-1224 (every group has a switch of its own), FLLIPER_FORMHP_FRONT_QUICK=0: made and read by nobody, the request goes on as its ids all the same."""
        from flliper.srt import formhp_fast_intake as fi

        fi.reset_for_tests()
        with patch.dict("os.environ", {fi.QUICK: "0"}):
            g, decoded = self.convert()
            self.assertEqual((g.input_ids, g.text, decoded), (IDS, None, [IDS]))
            g, decoded = self.convert(self.IMAGE)
            self.assertEqual((g.input_ids, g.text, decoded), (None, "the text", [IDS]))
        fi.reset_for_tests()

    def test_one_answer_for_the_render_and_the_request(self):
        """A hand-off that comes between them must not leave the request without a text and without its ids. MUTANT (asked twice): an empty text goes on -- the model answers nothing that was asked."""
        for first in (False, True):
            asked = []
            g, decoded = self.convert(handoff=lambda rid: (asked.append(1), first if len(asked) == 1 else not first)[1])
            self.assertEqual((g.input_ids, g.text, decoded, len(asked)), (None, "the text", [IDS], 1) if first else (IDS, None, [], 1))

    def test_the_responses_endpoint_takes_the_ids_where_there_is_no_text(self):
        s = self.serve(OpenAIServingResponses)
        with patch.object(SC.pdflip_group_seg, "seg_decode", lambda tok, ids, **k: "the text"), patch.object(SC.pdflip_handoff, "exists", lambda rid: False):
            _, asked, engine, processed = asyncio.run(s._make_request(ResponsesRequest(model="x", input="hello"), None, s.tokenizer_manager.tokenizer))
        self.assertEqual((asked, engine, processed.prompt), ([IDS], [IDS], ""))


class WhereTheFrontsTimeGoes(unittest.TestCase):
    """FORMHP-REQ-FRONT: one line a request as it leaves for the scheduler."""

    def line(self, marks=(100.006, 100.040), finish=100.060, sent=100.0625, created=100.0, switch="1"):
        from flliper.srt.managers import tokenizer_manager as TM

        ts = types.SimpleNamespace(created_time=created, tokenize_finish_time=finish, api_server_dispatch_finish_time=sent)
        obj = types.SimpleNamespace(**({"_formhp_front": marks} if marks else {}))
        with patch.dict(os.environ, {"FLLIPER_FORMHP_REQ_DONE_LINE": switch}):
            return TM._formhp_req_front(types.SimpleNamespace(time_stats=ts, obj=obj), types.SimpleNamespace(rid="r1", input_ids=[1] * 9))

    def test_the_line_names_each_part_and_they_add_up(self):
        self.assertEqual(self.line(), "FORMHP-REQ-FRONT rid=r1 tokens=9 ms=62.5 checks=6.0 chat=34.0 ids=20.0 send=2.5")

    def test_no_line_without_every_stamp_for_a_short_one_or_switched_off(self):
        from flliper.srt.managers import tokenizer_manager as TM

        for kw in (dict(marks=None), dict(finish=0.0), dict(marks=(100.050, 100.040)), dict(created=100.0590, marks=(100.0591, 100.0592)), dict(switch="0")):
            self.assertEqual(self.line(**kw), "", kw)
        self.assertEqual(TM._formhp_req_front(None, None), "")

    def test_the_endpoint_stamps_what_it_did(self):
        s = serving(SC.OpenAIServingChat, True)
        s.tokenizer_manager.server_args.context_length = None
        s.tokenizer_manager.request_logger = types.SimpleNamespace(log_requests=False)
        seen = []

        async def stream(adapted, processed, raw):
            seen.append(adapted)
            return s.create_error_response("stop here")

        s._handle_streaming_request = stream
        asyncio.run(s._serve(ChatCompletionRequest(model="x", messages=[{"role": "user", "content": "hello"}], max_tokens=5, stream=True), None))
        checked, converted = seen[0]._formhp_front
        self.assertTrue(0.0 < seen[0].received_time <= checked <= converted)


if __name__ == "__main__":
    unittest.main()
