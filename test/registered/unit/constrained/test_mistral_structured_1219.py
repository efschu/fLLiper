"""Structured output and the reasoning counter on a mistral_common tokenizer (nemochonk-1219, f1).

The standing Mistral server (NemoChonk-Nano, tekken v15) booted with
``Grammar backend disabled because tokenizer is not supported by XGrammar ... MistralCommonBackend`` and counted every
completion token as a reasoning token. One cause sat under both: the server resolves its markers and its vocabulary through
the transformers tokenizer interface, and the mistral_common backend answers neither -- ``encode("[/THINK]")`` is four text
tokens, ``get_vocab()`` is lossy and of a class xgrammar refuses.

What is checked here, on a small tekken file written by the test (and on the real one when ``NEMOCHONK_TEKKEN_DIR`` or the
desk copy is there):
  * a text that IS one special token's piece encodes to that token, a marker inside other text stays text;
  * ``init_xgrammar`` (the grammar backend's hook): every token by its bytes, control tokens never allowed, the tool-call
    frame and [THINK] / [/THINK] kept;
  * the server's own factory (``create_grammar_backend``) builds the xgrammar backend, and with ``--reasoning-parser
    mistral`` the reasoner whose grammar begins at the head of the answer OR after a think block the model opens itself;
  * a forced tool call is constrained to the tokenizer's own format ``[TOOL_CALLS]name[ARGS]{json}`` and parsed back;
  * the reasoning counter: think block counted to its end, an answer without one counts nothing;
  * the request's response format reaches the prompt ([MODEL_SETTINGS] json_schema).

CPU, no weights. Needs mistral_common >= 2 (the tekken v15 file format) and xgrammar; SKIPPED BY NAME otherwise -- a skipped
run is NOT a green one. The work container and the test image (htsglang-desk:cu130-pytest) carry mistral_common 1.11.5, which
cannot read a tekken v15 file; only the server image (flliper:0.1.0-nc1-cu130) has 2.0.0rc1. How this file is run:

  one-time, a private copy of the package (no dependency is touched: pydantic / tiktoken / jsonschema of the image serve it):
    pip install --no-deps --target mistral_common==2.0.0rc1
  work container (real tekken.json of the checkpoint beside the small one: 16 subtests):
    flock /tmp/pytest.lock env CUDA_VISIBLE_DEVICES= PYTHONPATH=pydeps:python \
      timeout 900 python3 -m pytest -q -p no:warnings -rs test/registered/unit/constrained/test_mistral_structured_1219.py
  side machine, no test lock (the copy lies in /mnt/fast/nemochonk-1219/pytest/front/pydeps; small tokenizer only: 8 subtests):
    FERN_ENV="-e PYTHONPATH=/t/pydeps:python" bash pytest_fern.sh front <tree> \
      -q -p no:warnings -rs test/registered/unit/constrained/test_mistral_structured_1219.py
  expected last line: "8 passed, 16 subtests passed" (work container) / "8 passed, 8 subtests passed" (side machine).
"""
import base64
import json
import os
import tempfile
import unittest
from types import SimpleNamespace

from flliper.test.ci.ci_register import register_cpu_ci
from flliper.test.test_utils import CustomTestCase

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

try:
    import mistral_common

    _MC_OK = int(str(mistral_common.__version__).split(".")[0]) >= 2
except Exception:  # noqa: BLE001
    _MC_OK = False
try:
    import xgrammar  # noqa: F401

    _XG_OK = True
except Exception:  # noqa: BLE001
    _XG_OK = False

REAL_DIRS = (os.environ.get("NEMOCHONK_TEKKEN_DIR", ""), "/srv/flliper/work/nemochonk-1219/karte/front/tok")

SPECIALS = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_RESULTS]",
            "[/TOOL_RESULTS]", "[TOOL_CALLS]", "[IMG]", "<pad>", "[IMG_BREAK]", "[IMG_END]", "[PREFIX]", "[MIDDLE]", "[SUFFIX]",
            "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[TOOL_CONTENT]"] + [f"<SPECIAL_{i}>" for i in range(20, 24)] + \
           ["[AUDIO]", "[BEGIN_AUDIO]"] + [f"<SPECIAL_{i}>" for i in range(26, 32)] + \
           ["[ARGS]", "[CALL_ID]", "[THINK]", "[/THINK]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"]
PRINTABLE = ("[THINK]", "[/THINK]")
N_SPECIAL = 100
#: multi-byte tokens beside the 256 single bytes (a byte-pair vocabulary every merge of which exists)
MERGES = [b'{"', b'":', b' "', b"th", b"er", b"in", b"\xc3\xb6"]

SCHEMA = {"type": "object", "properties": {"stadt": {"type": "string"}, "einwohner": {"type": "integer"}},
          "required": ["stadt", "einwohner"], "additionalProperties": False}
ANSWER = '{"stadt": "Köln", "einwohner": 1087863}'
TOOLS = [{"type": "function", "function": {"name": "wetter", "description": "Wetter einer Stadt", "strict": True,
                                            "parameters": {"type": "object", "properties": {"stadt": {"type": "string"}},
                                                           "required": ["stadt"], "additionalProperties": False}}}]


def write_small_tekken(folder: str) -> str:
    """A tekken v15 file with NemoChonk's special tokens and model settings over a 263-token byte-pair vocabulary."""
    vocab = [bytes([b]) for b in range(256)] + MERGES
    data = {
        "config": {"pattern": r"[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
                   "num_vocab_tokens": len(vocab) + N_SPECIAL, "default_vocab_size": len(vocab) + N_SPECIAL,
                   "default_num_special_tokens": N_SPECIAL, "version": "v15"},
        "vocab": [{"rank": i, "token_bytes": base64.b64encode(t).decode(), "token_str": t.decode("utf-8", "replace")}
                  for i, t in enumerate(vocab)],
        "special_tokens": [{"rank": i, "token_str": s, "is_control": s not in PRINTABLE} for i, s in enumerate(SPECIALS)],
        "model_settings_builder": {"reasoning_effort": {"type": "enum", "accepts_none": True, "default": "high",
                                                        "values": ["low", "high", "max"]},
                                   "json_schema": {"type": "json_schema", "accepts_none": False, "default": None}},
    }
    with open(os.path.join(folder, "tekken.json"), "w") as f:
        json.dump(data, f)
    return folder


def load(folder: str):
    from flliper.srt.utils.hf_transformers.tokenizer import get_tokenizer

    return get_tokenizer(folder)


def server_args(reasoning_parser=None):
    return SimpleNamespace(grammar_backend="xgrammar", constrained_json_disable_any_whitespace=False,
                           constrained_json_whitespace_pattern=None, enable_strict_thinking=False,
                           reasoning_parser=reasoning_parser, override=lambda *a, **k: None)


def allowed(backend, grammar, n):
    """The set of token ids the grammar object allows next."""
    import numpy as np

    mask = grammar.allocate_vocab_mask(n, 1, "cpu")
    grammar.fill_vocab_mask(mask, 0)
    bits = np.unpackbits(mask.numpy().view(np.uint8), bitorder="little")[:n]
    return set(int(i) for i in np.nonzero(bits)[0])


@unittest.skipUnless(_MC_OK and _XG_OK, "NOT RUN: needs mistral_common >= 2 and xgrammar -- put the private copy on PYTHONPATH "
                                         "(the command is in this file's head); a skipped run proves nothing")
class TestMistralStructured(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.toks = {"small": load(write_small_tekken(cls._tmp.name))}
        for d in REAL_DIRS:
            if d and os.path.isfile(os.path.join(d, "tekken.json")):
                cls.toks["real"] = load(d)
                break

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def each(self, check):
        for name, tok in self.toks.items():
            with self.subTest(tokenizer=name):
                check(tok)

    @staticmethod
    def ids(tok, text):
        return list(tok.encode(text, add_special_tokens=False))

    # -- the markers ---------------------------------------------------------------------------------------------------

    def test_a_special_piece_alone_encodes_to_its_token(self):
        def check(tok):
            inner = tok.tokenizer.instruct_tokenizer.tokenizer
            for piece in ("[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "</s>"):
                self.assertEqual(self.ids(tok, piece), [inner.get_special_token(piece)], piece)
            # a marker inside other text is text: user data never becomes a control token
            mixed = self.ids(tok, "a[/THINK]b")
            self.assertGreater(len(mixed), 3)
            self.assertNotIn(inner.get_special_token("[/THINK]"), mixed)
            self.assertEqual(tok.encode("[/THINK]", add_special_tokens=True)[-1], inner.get_special_token("[/THINK]"))

        self.each(check)

    # -- the vocabulary for xgrammar -----------------------------------------------------------------------------------

    def test_init_xgrammar_reads_every_token_by_its_bytes(self):
        from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy

        def check(tok):
            inner = tok.tokenizer.instruct_tokenizer.tokenizer
            info, override = tok.init_xgrammar()
            self.assertIsNone(override)
            self.assertEqual(info.vocab_size, inner.n_words)
            self.assertEqual(list(info.stop_token_ids), [tok.eos_token_id])
            special = set(info.special_token_ids)
            # only the tool-call frame keeps its text; the think markers are no text a grammar could spell (f1g)
            keep = {inner.get_special_token(p) for p in ("[TOOL_CALLS]", "[ARGS]", "[CALL_ID]")}
            self.assertFalse(special & keep)
            self.assertEqual(special | keep | {tok.eos_token_id}, set(range(inner.num_special_tokens)))
            decoded = info.decoded_vocab
            for i in (inner.num_special_tokens, inner.n_words - 1):
                self.assertEqual(bytes(decoded[i]), inner.id_to_byte_piece(i, SpecialTokenPolicy.RAISE))
            # no two text tokens share their bytes (get_vocab() collapses the ones that are not valid UTF-8)
            text_tokens = [bytes(t) for t in decoded[inner.num_special_tokens:]]
            self.assertEqual(len(set(text_tokens)), len(text_tokens))

        self.each(check)

    def test_the_server_factory_builds_the_xgrammar_backend(self):
        from flliper.srt.constrained.base_grammar_backend import create_grammar_backend
        from flliper.srt.constrained.xgrammar_backend import XGrammarGrammarBackend

        def check(tok):
            n = len(tok)
            backend = create_grammar_backend(server_args(), tok, n, {tok.eos_token_id})
            self.assertIsInstance(backend, XGrammarGrammarBackend)
            g = backend.dispatch_json(json.dumps(SCHEMA))
            first = allowed(backend, g, n)
            self.assertIn(self.ids(tok, "{")[0], first)
            self.assertFalse(first & set(range(tok.tokenizer.instruct_tokenizer.tokenizer.num_special_tokens)))
            for t in self.ids(tok, ANSWER):
                g.accept_token(t)
            self.assertFalse(g.is_terminated())
            g.accept_token(tok.eos_token_id)
            self.assertTrue(g.is_terminated())
            # regex and EBNF go the same way
            r = backend.dispatch_regex(r"(ja|nein)")
            for t in self.ids(tok, "nein"):
                r.accept_token(t)
            r.accept_token(tok.eos_token_id)
            self.assertTrue(r.is_terminated())
            e = backend.dispatch_ebnf('root ::= "a" | "b"')
            self.assertEqual({bytes(tok.tokenizer.instruct_tokenizer.tokenizer.id_to_byte_piece(i)) for i in
                              allowed(backend, e, n)}, {b"a", b"b"})

        self.each(check)

    # -- the reasoner: a think block the model opens itself ------------------------------------------------------------

    def reasoner(self, tok):
        from flliper.srt.constrained.base_grammar_backend import create_grammar_backend
        from flliper.srt.constrained.reasoner_grammar_backend import ReasonerGrammarBackend

        think_end = self.ids(tok, "[/THINK]")[0]
        backend = create_grammar_backend(server_args("mistral"), tok, len(tok), {tok.eos_token_id}, think_end_id=think_end)
        self.assertIsInstance(backend, ReasonerGrammarBackend)
        return backend

    def test_the_grammar_begins_at_the_head_or_after_the_think_block(self):
        def check(tok):
            n = len(tok)
            backend = self.reasoner(tok)
            start, end = self.ids(tok, "[THINK]")[0], self.ids(tok, "[/THINK]")[0]
            self.assertEqual(backend.think_start_id, start)
            brace = self.ids(tok, "{")[0]
            letter = self.ids(tok, "x")[0]

            # head: the JSON's first token or the token that opens the think block, nothing else
            g = backend._init_value_dispatch(("json", json.dumps(SCHEMA)), True)
            head = allowed(backend, g, n)
            self.assertIn(start, head)
            self.assertIn(brace, head)
            self.assertNotIn(letter, head)
            self.assertNotIn(end, head)

            # (a) think block, then the JSON
            for t in [start] + self.ids(tok, "erst denken") + [end]:
                g.accept_token(t)
            after = allowed(backend, g, n)
            self.assertIn(brace, after)
            self.assertNotIn(start, after)
            self.assertNotIn(letter, after)
            for t in self.ids(tok, ANSWER) + [tok.eos_token_id]:
                g.accept_token(t)
            self.assertTrue(g.is_terminated())

            # (b) no think block: the JSON from the first token on (before: never constrained, never terminated)
            g = backend._init_value_dispatch(("json", json.dumps(SCHEMA)), True)
            body = self.ids(tok, ANSWER)
            g.accept_token(body[0])
            self.assertNotIn(start, allowed(backend, g, n))
            g.rollback(1)                                    # a rejected draft token: back at the head
            self.assertEqual(allowed(backend, g, n), head)
            for t in body + [tok.eos_token_id]:
                g.accept_token(t)
            self.assertTrue(g.is_terminated())

            # (c) a rollback out of the think block's first token is the head again; a copy keeps the state
            g = backend._init_value_dispatch(("json", json.dumps(SCHEMA)), True)
            g.accept_token(start)
            self.assertIn(letter, allowed(backend, g, n))    # thinking: unconstrained
            c = g.copy()
            self.assertIn(letter, allowed(backend, c, n))
            g.rollback(1)
            self.assertEqual(allowed(backend, g, n), head)

            # a request that does not reason at all: the grammar from the first token, no start token offered
            g = backend._init_value_dispatch(("json", json.dumps(SCHEMA)), False)
            self.assertNotIn(start, allowed(backend, g, n))

        self.each(check)

    def test_without_the_start_id_the_think_block_is_assumed(self):
        """The object as it was (a template that prefills the start token: Qwen) is untouched: no head state."""
        from flliper.srt.constrained.reasoner_grammar_backend import ReasonerGrammarObject

        def check(tok):
            backend = self.reasoner(tok)
            inner = backend.grammar_backend.dispatch_json(json.dumps(SCHEMA))
            g = ReasonerGrammarObject(inner, backend.think_end_id)
            g.maybe_init_reasoning(True)
            self.assertTrue(g._is_thinking())
            for t in self.ids(tok, ANSWER) + [tok.eos_token_id]:
                g.accept_token(t)                           # read as thinking: the grammar is never consulted
            self.assertFalse(g.is_terminated())

        self.each(check)

    # -- forced tool calls ---------------------------------------------------------------------------------------------

    def test_a_forced_tool_call_is_constrained_to_the_tokenizers_format(self):
        from flliper.srt.entrypoints.openai.protocol import Tool
        from flliper.srt.function_call.function_call_parser import FunctionCallParser

        tools = [Tool(**t) for t in TOOLS]
        def check(tok):
            n = len(tok)
            parser = FunctionCallParser(tools, "mistral", tokenizer=tok)
            kind, tag = parser.get_structure_constraint("required")
            self.assertEqual(kind, "structural_tag")
            self.assertEqual(tag.structures[0].begin, "[TOOL_CALLS]wetter[ARGS]")
            self.assertEqual(tag.structures[0].end, "")
            backend = self.reasoner(tok)
            g = backend._init_value_dispatch(("structural_tag", json.dumps(tag.model_dump(by_alias=True))), True)
            call, args = self.ids(tok, "[TOOL_CALLS]")[0], self.ids(tok, "[ARGS]")[0]
            head = allowed(backend, g, n)
            self.assertIn(call, head)
            self.assertIn(backend.think_start_id, head)
            self.assertNotIn(self.ids(tok, "x")[0], head)    # required: no free text in front of the call
            text = '{"stadt": "Köln"}'
            for t in [call] + self.ids(tok, "wetter") + [args] + self.ids(tok, text):
                g.accept_token(t)
            self.assertIn(tok.eos_token_id, allowed(backend, g, n))
            got = parser.detector.detect_and_parse("[TOOL_CALLS]wetter[ARGS]" + text, tools)
            self.assertEqual([(c.name, json.loads(c.parameters)) for c in got.calls], [("wetter", {"stadt": "Köln"})])

        self.each(check)

        # no tokenizer (or a tokenizer before tekken v11): the JSON-array form, as before
        legacy = FunctionCallParser(tools, "mistral").get_structure_constraint("required")[1]
        self.assertEqual(legacy.structures[0].begin, '[TOOL_CALLS] [{"name":"wetter", "arguments":')

    # -- the reasoning counter -----------------------------------------------------------------------------------------

    def test_the_reasoning_counter(self):
        from flliper.srt.managers.schedule_batch import Req

        def req():
            return SimpleNamespace(_is_reasoning_over=False, reasoning_tokens=0, _reasoning_head_seen=False)

        start, end = 34, 35
        r = req()                                            # think block over two speculative rounds
        Req.update_reasoning_tokens(r, [start, 1000, 1001], end, start)
        Req.update_reasoning_tokens(r, [1002, end, 1003], end, start)
        Req.update_reasoning_tokens(r, [1004], end, start)
        self.assertEqual((r.reasoning_tokens, r._is_reasoning_over), (5, True))
        r = req()                                            # no think block: nothing is reasoning
        Req.update_reasoning_tokens(r, 1000, end, start)
        Req.update_reasoning_tokens(r, [1001, 1002], end, start)
        self.assertEqual((r.reasoning_tokens, r._is_reasoning_over), (0, True))
        r = req()                                            # a format without a start id: as before
        Req.update_reasoning_tokens(r, [1000, 1001], end)
        Req.update_reasoning_tokens(r, [end, 1002], end)
        self.assertEqual((r.reasoning_tokens, r._is_reasoning_over), (3, True))
        # the cause on the real tokenizer: the end marker's id was the first TEXT token of "[/THINK]"
        def check(tok):
            self.assertEqual(self.ids(tok, "[/THINK]"), [tok.convert_tokens_to_ids("[/THINK]")])

        self.each(check)

    # -- the response format in the prompt -----------------------------------------------------------------------------

    def test_the_response_format_reaches_the_prompt(self):
        from flliper.srt.entrypoints.openai.protocol import ChatCompletionRequest
        from flliper.srt.entrypoints.openai.serving_chat import OpenAIServingChat

        msgs = [{"role": "user", "content": "Hauptstadt?"}]

        def fmt(response_format):
            rq = ChatCompletionRequest(model="m", messages=msgs, response_format=response_format)
            return OpenAIServingChat._mistral_response_format(rq)

        self.assertIsNone(fmt(None))
        self.assertIsNone(fmt({"type": "text"}))
        self.assertEqual(fmt({"type": "json_object"}), {"type": "json_object"})
        js = fmt({"type": "json_schema", "json_schema": {"name": "antwort", "schema": SCHEMA, "strict": True}})
        self.assertEqual(js, {"type": "json_schema", "json_schema": {"name": "antwort", "schema": SCHEMA, "strict": True}})
        def check(tok):
            self.assertTrue(tok._ml_json_schema_setting)
            plain = tok.apply_chat_template(msgs, tokenize=True, return_dict=False)
            with_schema = tok.apply_chat_template(msgs, tokenize=True, return_dict=False, response_format=js)
            text = tok.decode([int(t) for t in with_schema], skip_special_tokens=False)
            self.assertIn('"json_schema"', text)
            self.assertIn('"einwohner"', text)
            self.assertNotIn('"json_schema"', tok.decode([int(t) for t in plain], skip_special_tokens=False))

        self.each(check)

if __name__ == "__main__":
    unittest.main()
