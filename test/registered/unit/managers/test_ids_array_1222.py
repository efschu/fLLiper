# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222 (v100, the intake of a turn): the ids of a conversation go from the chat handler to the scheduler as ONE ``array('q')``.

c11, an agent at 540-550k tokens with five screenshots: 294 ms from the request to the scheduler. Every step on the way made a Python int of every token: the
handler's list was rebuilt, the image processor's again, the vocabulary check looped, the image packet carried a second copy to the scheduler, and there the image
tokens' pad values went through ``torch.as_tensor(array)`` and ``tolist`` -- 90 ms of the SCHEDULER's thread, every other session's rounds waiting. Pinned here:

  * the padding on the array (SGLang #40248) writes what the list path writes, overlapping and cut-off spans too, and leaves the request's own ids alone;
  * the image blocks are found where the old search found them; array in, array out, token for token the list path, known images and new ones;
  * the tokenizer manager's request is the same request; ids that are not in the vocabulary are refused as before; n > 1 still works;
  * the chat handler hands on the library's own ids; /tokenize still answers a plain list; messages stay the caller's;
  * a tool's schema is checked once (SGLang #46818), a bad one every time.

CPU; the image tests need mistral_common >= 2 and opencv (the head of test_mistral_large_5_vision_1219.py says how to run them)."""
import asyncio
import copy
import json
import os
import random
import sys
import types
import unittest
from array import array
from unittest import mock

import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "models"), os.path.join(HERE, "..", "entrypoints", "openai")]

import test_mistral_image_memo_1222 as IM  # noqa: E402
import test_serving_chat as TS  # noqa: E402

from flliper.srt import formhp_fast_intake as FI  # noqa: E402
from flliper.srt import formhp_pf2b_switches as SW  # noqa: E402
from flliper.srt.entrypoints import prompt_diverge as PD  # noqa: E402
from flliper.srt.entrypoints.openai import serving_chat as SC  # noqa: E402
from flliper.srt.entrypoints.openai.protocol import ChatCompletionRequest, TokenizeRequest  # noqa: E402
from flliper.srt.function_call import utils as FU  # noqa: E402
from flliper.srt.managers import mm_utils as MU  # noqa: E402
from flliper.srt.managers.io_struct import GenerateReqInput  # noqa: E402
from flliper.srt.managers.schedule_batch import Modality, MultimodalDataItem, MultimodalInputs  # noqa: E402
from flliper.srt.managers.tokenizer_manager import TokenizerManager  # noqa: E402
from flliper.srt.multimodal.processors import mistral_large_5 as MP  # noqa: E402
from flliper.srt.sampling.sampling_params import SamplingParams  # noqa: E402
from flliper.srt.utils import request_logger as RL  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

PAD = MU.MultiModalityDataPaddingPatternMultimodalTokens()


def setUpModule():
    os.environ.pop(FI.ENV, None)
    FI.reset_for_tests()


def switched(value):
    """The boot's value of the switch, for a with block."""
    return mock.patch.dict(os.environ, {FI.ENV: value})


def item(modality, offsets, pad):
    it = MultimodalDataItem(modality=modality, offsets=offsets)
    it.pad_value = pad
    return it


class Padding(unittest.TestCase):
    def case(self, rnd):
        n = rnd.randrange(1, 400)
        ids = array("q", [rnd.randrange(1, 1 << 40) for _ in range(n)])
        items = []
        for k in range(rnd.randrange(1, 5)):
            spans = []
            for _ in range(rnd.randrange(1, 4)):
                a = rnd.randrange(0, n + 5)                       # behind the end too: a prompt cut short
                spans.append((a, a + rnd.randrange(0, 60)))
            items.append(item(rnd.choice((Modality.IMAGE, Modality.IMAGE, Modality.AUDIO, Modality.VIDEO)), spans, (1 << 41) + k))
        return ids, MultimodalInputs(mm_items=items, im_token_id=7, audio_token_id=rnd.choice((None, 9)), video_token_id=None)

    def check(self):
        rnd = random.Random(3)
        for _ in range(400):
            ids, mm = self.case(rnd)
            before = list(ids)
            got = PAD.pad_input_tokens(ids, mm)
            self.assertIsInstance(got, array)
            self.assertEqual(got.typecode, "q")
            self.assertEqual(got.tolist(), PAD.pad_input_tokens(before, mm))      # the list path: unchanged, for every other caller
            self.assertEqual(list(ids), before)                                     # the unpadded ids are the request's own
            got.append(1)                                                           # nobody holds the buffer: it still grows

    def test_the_array_path_writes_what_the_list_path_writes(self):
        self.check()

    def test_mutants_are_caught(self):
        real = MU.pad_input_ids_array

        def short(ids, mm):                                                         # the last token of a span is part of it
            return real(ids, MultimodalInputs(mm_items=[item(i.modality, [(a, b - 1) for a, b in i.offsets], i.pad_value) for i in mm.mm_items],
                                              im_token_id=mm.im_token_id, audio_token_id=mm.audio_token_id, video_token_id=mm.video_token_id))

        def every(ids, mm):                                                         # a modality without a token id is left alone
            return real(ids, MultimodalInputs(mm_items=mm.mm_items, im_token_id=7, audio_token_id=9, video_token_id=8))

        def in_place(ids, mm):
            ids[:] = real(ids, mm)
            return ids

        for mutant in (short, every, in_place):
            with self.subTest(mutant=mutant.__name__), mock.patch.object(MU, "pad_input_ids_array", mutant), self.assertRaises(AssertionError):
                self.check()

    def test_a_prompt_without_images_comes_back_as_it_is(self):
        ids = array("q", [1, 2, 3])
        self.assertIs(PAD.pad_input_tokens(ids, MultimodalInputs(mm_items=[])), ids)


def old_blocks(ids, img, img_end):
    """image_blocks as it was (list.index)."""
    blocks, i = [], 0
    while True:
        try:
            i = ids.index(img, i)
        except ValueError:
            return blocks
        try:
            j = ids.index(img_end, i)
        except ValueError:
            raise ValueError("the prompt holds an image block without its [IMG_END]") from None
        blocks.append((i, j))
        i = j + 1


class Blocks(unittest.TestCase):
    def test_the_blocks_are_where_the_old_search_found_them(self):
        rnd, refused, found = random.Random(9), 0, 0
        for _ in range(3000):
            ids = [rnd.choice((1, 1, 1, 7, 7, 8)) for _ in range(rnd.randrange(0, 40))]
            try:
                want = old_blocks(ids, 7, 8)
            except ValueError as e:
                refused += 1
                for form in (ids, array("q", ids)):
                    with self.assertRaisesRegex(ValueError, "without its"):
                        MP.image_blocks(form, 7, 8)
                self.assertIn("without its", str(e))
                continue
            found += len(want)
            for form in (ids, array("q", ids)):
                self.assertEqual(MP.image_blocks(form, 7, 8), want)
        self.assertGreater(refused, 100)
        self.assertGreater(found, 1000)


def manager(proc=None, memo=None, vocab=1 << 20):
    """A real TokenizerManager without its processes (test_pdflip_s67_dprobe_stateless_1019's stand-in)."""
    tm = object.__new__(TokenizerManager)
    tm.rid_to_state = {}
    tm.server_args = types.SimpleNamespace(disable_radix_cache=False, language_only=False, enable_return_hidden_states=False, enable_custom_logit_processor=False,
                                           reasoning_parser=None, model_path="dummy", disaggregation_transfer_backend="mooncake", limit_mm_data_per_request=None,
                                           encoder_transfer_backend=None)
    tm.tokenizer, tm.mm_processor, tm.d_mm_item_cache, tm.p_known_image_cache = None, proc, None, memo
    tm.mm_lane_refusal = tm.pdflip_tok_ahead = None
    tm.model_config = types.SimpleNamespace(hf_config=types.SimpleNamespace(architectures=["MistralLarge5ForCausalLM"]), vocab_size=vocab, model_path="dummy")
    tm.pdflip_prompt_ids_digest = False
    tm.context_len, tm.max_req_input_len, tm.num_reserved_tokens = 1 << 20, 1 << 20, 0
    tm.allow_auto_truncate, tm.validate_total_tokens, tm.is_generation = False, True, True
    tm.preferred_sampling_params, tm.sampling_params_class = None, SamplingParams
    return tm


class Request(IM.Base):
    def tokenized(self, tm, obj):
        obj.sampling_params = {"max_new_tokens": 5}
        obj.normalize_batch_and_arguments()
        return asyncio.run(tm._tokenize_one_request(obj, stateless=True))

    def test_array_in_array_out_token_for_token_the_list_path(self):
        memo = self.memo()
        for n, new in ((2, 2), (2, 0), (4, 2), (4, 0)):
            with self.subTest(images=n, new=new):
                obj = self.turn(self.pics[:n])
                q = array("q", obj.input_ids)
                kept = list(q)
                known = [memo.get(k) for k in memo.keys(obj)]
                a = asyncio.run(self.proc.expand(obj.image_data, obj.input_ids, known))
                b = asyncio.run(self.proc.expand(obj.image_data, q, known))
                self.assertIs(type(a.input_ids), list)
                self.assertIsInstance(b.input_ids, array)
                self.assertEqual(b.input_ids.tolist(), a.input_ids)
                self.assertEqual({type(t) for t in a.input_ids}, {int})
                self.assertEqual([i.offsets for i in b.mm_items], [i.offsets for i in a.mm_items])
                self.assertEqual(list(q), kept)
                self.same_prompt(self.via(memo, obj), self.full(obj))
        with self.assertRaisesRegex(ValueError, "must arrive as the tokenizer's ids"):
            asyncio.run(self.proc.expand(obj.image_data, "text", None))

    def test_the_request_that_leaves_is_the_same_request(self):
        for memo in (None, self.memo()):
            tm = manager(self.proc, memo)
            for _turn in range(2):                                                  # the second one: every image known (with the memo)
                obj = self.turn(self.pics[:3])
                asa = copy.copy(obj)
                asa.input_ids = array("q", obj.input_ids)
                a, b = self.tokenized(tm, obj), self.tokenized(tm, asa)
                self.assertEqual((type(a.input_ids), a.input_ids.typecode), (array, "q"))
                self.assertEqual(a.input_ids, b.input_ids)
                self.assertEqual([i.offsets for i in a.mm_inputs.mm_items], [i.offsets for i in b.mm_inputs.mm_items])
                self.assertIsNone(a.mm_inputs.input_ids)                            # they travel once
                self.assertIsNone(b.mm_inputs.input_ids)
                # what the scheduler makes of it: the same keys of the prefix tree
                x, y = (MultimodalInputs.from_processor_output(t.mm_inputs) for t in (a, b))
                pa, pb = PAD.pad_input_tokens(a.input_ids, x), PAD.pad_input_tokens(b.input_ids, y)
                self.assertEqual(pa, pb)
                self.assertNotEqual(pa, a.input_ids)
                for it in x.mm_items:
                    for s, e in it.offsets:
                        self.assertEqual(set(pa[s:e + 1]), {it.pad_value})

    def test_switched_off_every_step_is_the_one_before(self):
        """FLLIPER_FORMHP_FAST_INTAKE=0: the same request by the former code -- a list to the image processor, the second copy in the packet, the padding through a
        tensor; the tree's keys are the same either way."""
        keys = []
        for value in ("1", "0"):
            tm, seen, blocks = manager(self.proc, self.memo()), [], []
            real, find = MU.pad_input_ids_array, MP.image_blocks
            with switched(value), mock.patch.object(MU, "pad_input_ids_array", lambda *a: (seen.append(1), real(*a))[1]), \
                    mock.patch.object(MP, "image_blocks", lambda ids, *a: (blocks.append(type(ids)), find(ids, *a))[1]):
                obj = self.turn(self.pics[:3])
                if value == "1":
                    obj.input_ids = array("q", obj.input_ids)
                t = self.tokenized(tm, obj)
                keys.append(array("q", PAD.pad_input_tokens(t.input_ids, MultimodalInputs.from_processor_output(t.mm_inputs))))
            self.assertEqual((len(seen), blocks), (1, [array]) if value == "1" else (0, [list]))
            self.assertEqual(t.mm_inputs.input_ids, None if value == "1" else t.input_ids.tolist())
        self.assertEqual(keys[0], keys[1])

    def test_another_models_packet_keeps_its_ids(self):
        proc = types.SimpleNamespace()                                             # no ids_travel_once: whatever reads them there still finds them

        async def process(**kw):
            return MP.MultimodalProcessorOutput(mm_items=[], input_ids=[5, 6, 7])

        proc.process_mm_data_async = process
        obj = self.turn(self.pics[:1])
        t = self.tokenized(manager(proc), obj)
        self.assertEqual((t.mm_inputs.input_ids, t.input_ids), ([5, 6, 7], array("q", [5, 6, 7])))


class Vocabulary(unittest.TestCase):
    def test_an_id_outside_the_vocabulary_is_refused_in_either_form(self):
        tm = manager(vocab=100)
        for ids in ([1, 99, 3], [0]):
            for form in (ids, array("q", ids), [ids, ids]):
                tm._validate_input_ids_in_vocab(form, 100)
        said = []
        for form in ([1, 100, 3], array("q", [1, 100, 3])):
            with self.assertRaises(ValueError) as e:
                tm._validate_input_ids_in_vocab(form, 100)
            said.append(str(e.exception))
        self.assertEqual(said[0], said[1])

    def test_a_prompt_cut_to_the_context_is_cut_as_an_array_too(self):
        tm = manager()
        tm.server_args.allow_auto_truncate = tm.allow_auto_truncate = True
        tm.context_len = tm.max_req_input_len = 50
        out = []
        for form in (list(range(80)), array("q", range(80))):
            obj = GenerateReqInput(input_ids=form, sampling_params={"max_new_tokens": 1}, rid="r")
            obj.normalize_batch_and_arguments()
            try:
                out.append(asyncio.run(tm._tokenize_one_request(obj, stateless=True)).input_ids)
            except ValueError as e:
                out.append(str(e))
        self.assertEqual(out[0], out[1])

    def test_several_answers_to_one_prompt(self):
        for form in ([1, 2, 3], array("q", [1, 2, 3])):
            obj = GenerateReqInput(input_ids=form, sampling_params={"max_new_tokens": 1, "n": 3})
            obj.normalize_batch_and_arguments()
            self.assertEqual((obj.is_single, obj.batch_size, len(obj.input_ids)), (False, 1, 3))
            self.assertEqual([list(obj[i].input_ids) for i in range(3)], [[1, 2, 3]] * 3)

    def test_the_request_log_shortens_an_array(self):
        for f in (RL._dataclass_to_string_truncated, RL._transform_data_for_logging):
            self.assertLess(len(str(f(array("q", range(100_000)), 64))), 2000)

    def test_the_request_log_hands_the_tokenizer_a_list(self):
        """Switched on (level 2 and up), the log turns the ids of a request without text into text: by the tokenizer's decode, which takes a list."""
        got = []
        tok = types.SimpleNamespace(decode=lambda ids, **k: got.append(ids) or "text")
        log = types.SimpleNamespace(log_requests=True, log_requests_level=2, log_requests_format="text", metadata=(64, set(), set()), _log=lambda s: None)
        for ids in ([1, 2, 3], array("q", [1, 2, 3])):
            obj = GenerateReqInput(input_ids=ids, sampling_params={}, rid="r")
            RL.RequestLogger.log_received_request(log, obj, tok)
            self.assertEqual(obj.text, "text")
        self.assertEqual([(type(x), x) for x in got], [(list, [1, 2, 3])] * 2)

    def test_the_prompt_watch_reads_the_same_bytes(self):
        ids = [random.randrange(1 << 20) for _ in range(5000)]
        self.assertEqual(PD._ids_bytes(array("q", ids)), PD._ids_bytes(ids))


TOOL = {"type": "function", "function": {"name": "read", "description": "Reads.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}


class Handler(IM.Base):
    """The chat handler on a real (small) mistral_common tokenizer."""

    def chat(self, multimodal=True):
        tm = TS._MockTokenizerManager()
        tm.model_config.is_multimodal = multimodal
        tm.server_args.context_length = None
        tm.tokenizer = self.tok
        tmpl = TS._MockTemplateManager()
        tmpl.chat_template_name = None
        tmpl.jinja_template_content_format = "openai"
        return SC.OpenAIServingChat(tm, tmpl)

    def request(self, **kw):
        messages = [{"role": "user", "content": [{"type": "text", "text": "Bitte ansehen"}, {"type": "image_url", "image_url": {"url": IM.V19.data_url(self.pics[0])}}]},
                    {"role": "assistant", "content": None, "tool_calls": [{"id": "abcdefghi", "type": "function", "function": {"name": "read", "arguments": '{"path": "a"}'}}]},
                    {"role": "tool", "tool_call_id": "abcdefghi", "content": "Inhalt der Datei"}, {"role": "assistant", "content": "gelesen"}, {"role": "user", "content": "und weiter?"}]
        return ChatCompletionRequest(model="x", messages=messages, tools=[copy.deepcopy(TOOL)], max_tokens=5, **kw)

    def test_the_librarys_own_ids_go_on_as_one_array(self):
        self.assertIs(getattr(self.tok, "_chat_template_tokenizes", False), True)
        for multimodal in (True, False):
            req = self.request()
            if not multimodal:
                req.messages[0].content = "Bitte ansehen"
            real, given = self.tok.apply_chat_template, []

            def apply(*a, **k):
                given.append(real(*a, **k))
                return given[-1]

            seen = []
            with mock.patch.object(self.tok, "apply_chat_template", apply), mock.patch.object(PD, "observe", lambda *a, **k: seen.append(k["ids"])):
                g, _ = self.chat(multimodal)._convert_to_internal_request(req, None)
            ids = given[0][0] if isinstance(given[0][0], (list, tuple)) else given[0]
            self.assertEqual({type(t) for t in ids}, {int})                       # what the handler now relies on: the library's ids are plain ints
            self.assertIsInstance(g.input_ids, array)
            self.assertEqual((g.input_ids.tolist(), g.text), (list(ids), None))
            self.assertIs(seen[0], g.input_ids)                                     # one conversion a request

    def test_switched_off_the_handler_hands_on_a_list(self):
        got = {}
        for value in ("1", "0"):
            copies, req = [], self.request()
            with switched(value), mock.patch.object(SC.copy, "deepcopy", lambda x, real=copy.deepcopy: (copies.append(1), real(x))[1]):
                got[value] = self.chat()._convert_to_internal_request(req, None)[0].input_ids
            self.assertEqual(len(copies), 0 if value == "1" else 2)
        self.assertEqual((type(got["1"]), type(got["0"])), (array, list))
        self.assertEqual(got["1"].tolist(), got["0"])

    def test_the_callers_messages_stay_the_callers(self):
        req = self.request()
        before = copy.deepcopy([m.model_dump() for m in req.messages])
        self.chat()._convert_to_internal_request(req, None)
        self.assertEqual([m.model_dump() for m in req.messages], before)
        self.assertIsNone(req.messages[1].content)

    def test_tokenize_answers_a_plain_list(self):
        from flliper.srt.entrypoints.openai.serving_tokenize import OpenAIServingTokenize

        chat = self.chat()
        s = OpenAIServingTokenize(chat.tokenizer_manager, chat.template_manager)
        ids = s._tokenize_chat_request(TokenizeRequest(model="x", messages=[{"role": "user", "content": "hallo"}]))
        self.assertIs(type(ids), list)
        self.assertEqual({type(t) for t in ids}, {int})
        json.dumps(ids)

    def test_an_encoder_of_its_own_gets_its_own_copy(self):
        got = []

        class Own(SC.OpenAIServingChat):
            def _encode_messages(self, messages, request, thinking_mode):
                got.append(messages)
                messages[0]["content"] = "overwritten"
                return None

        base = self.chat()
        own = Own(base.tokenizer_manager, base.template_manager)
        a = own._convert_to_internal_request(self.request(), None)[0]
        b = base._convert_to_internal_request(self.request(), None)[0]
        self.assertEqual((len(got), a.input_ids), (1, b.input_ids))


class Schemas(unittest.TestCase):
    def setUp(self):
        FU._check_json_schema_cached.cache_clear()

    def test_a_schema_is_checked_once_and_a_bad_one_every_time(self):
        calls = []

        def check(s):
            calls.append(json.dumps(s, sort_keys=True))
            if s.get("type") == "nonsense":
                raise ValueError("bad")

        good = {"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "integer"}}}
        for s in (good, {"properties": {"b": {"type": "integer"}, "a": {"type": "string"}}, "type": "object"}, copy.deepcopy(good)):
            FU.check_json_schema(s, check)
        self.assertEqual(len(calls), 1)
        good["properties"]["a"]["type"] = "integer"                              # the same object with another content is another schema
        FU.check_json_schema(good, check)
        self.assertEqual(len(calls), 2)
        for _ in range(3):
            with self.assertRaisesRegex(ValueError, "bad"):
                FU.check_json_schema({"type": "nonsense"}, check)
        self.assertEqual(len(calls), 5)
        # NaN is written as null: never taken for the schema with a null
        FU.check_json_schema({"type": "object", "default": None}, check)
        for _ in range(2):
            FU.check_json_schema({"type": "object", "default": float("nan")}, check)
        self.assertEqual(len(calls), 8)

    def test_switched_off_every_request_is_checked(self):
        calls = []
        with switched("0"):
            for _ in range(3):
                FU.check_json_schema({"type": "object"}, calls.append)
        self.assertEqual(len(calls), 3)

    def test_the_handler_still_refuses_a_bad_tool(self):
        tm = TS._MockTokenizerManager()
        tm.server_args.context_length = None
        chat = SC.OpenAIServingChat(tm, TS._MockTemplateManager())
        for params, wrong in ((TOOL["function"]["parameters"], False), ({"type": "object", "properties": {"a": {"type": "nonsense"}}}, True)):
            for _ in range(2):
                tool = copy.deepcopy(TOOL)
                tool["function"]["parameters"] = copy.deepcopy(params)
                said = chat._validate_request(ChatCompletionRequest(model="x", messages=[{"role": "user", "content": "x"}], tools=[tool], max_tokens=5))
                self.assertEqual(said is not None and "invalid 'parameters' schema" in said, wrong, said)


class Switch(unittest.TestCase):
    def test_the_file_turns_it_without_a_restart_and_the_log_says_so(self):
        import tempfile

        FI.reset_for_tests()
        clock = [100.0]
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {SW.FILE_ENV: os.path.join(d, "s.json")}), \
                mock.patch.object(FI.time, "monotonic", lambda: clock[0]):
            os.environ.pop(FI.ENV, None)
            f = os.path.join(d, "s.json")

            def look(text=None, gone=False):
                if gone:
                    os.unlink(f)
                elif text is not None:
                    with open(f, "w") as h:
                        h.write(text)
                    n = clock[0]
                    os.utime(f, ns=(int(n * 1e9), int(n * 1e9)))          # another time than the last writing, whatever the clock of the disk
                clock[0] += 2.0
                return FI.on()

            with self.assertLogs(FI.logger, "INFO") as log:
                self.assertTrue(look())                                              # no file, nothing in the environment
                self.assertTrue(look('{"FLLIPER_FORMHP_KVS_ARENA": "0"}'))         # a file that does not name it
                self.assertFalse(look('{"FLLIPER_FORMHP_FAST_INTAKE": "0"}'))
                self.assertFalse(look('{"FLLIPER_FORMHP_FAST_'))                    # caught half written: what was known holds
                self.assertFalse(look('{"FLLIPER_FORMHP_FAST_INTAKE": 0, "label": "x"}'))
                self.assertTrue(look('{"FLLIPER_FORMHP_FAST_INTAKE": "1"}'))
                with switched("0"):
                    self.assertTrue(look())                                          # the file's word goes before the boot's
                    self.assertFalse(look(gone=True))
                self.assertTrue(look())
            said = [r.getMessage() for r in log.records]
            self.assertEqual([("OFF" in s) for s in said], [False, True, False, True, False], said)      # one line a change, none in between
            self.assertTrue(all(s.startswith("FORMHP-FAST-INTAKE") for s in said))
        self.assertIn(FI.ENV, SW.NAMES)                                             # the ranks' poll thread takes the name too
        FI.reset_for_tests()

    def test_the_file_is_looked_at_once_a_second(self):
        FI.reset_for_tests()
        looks = []
        with mock.patch.object(FI.os, "stat", lambda p: looks.append(p) or (_ for _ in ()).throw(OSError())), mock.patch.object(FI.time, "monotonic", lambda: 5.0):
            for _ in range(50):
                FI.on()
        self.assertEqual(len(looks), 1)
        FI.reset_for_tests()


if __name__ == "__main__":
    unittest.main()
