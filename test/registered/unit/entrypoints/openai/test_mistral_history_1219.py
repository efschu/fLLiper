"""An assistant turn that carries nothing, and what mistral_common refuses (nemochonk-1219, f1i).

Device 20.12. (ladder boot, needle chain at 253k tokens): one answer came back with an empty content, the client
put ``{"role": "assistant", "content": ""}`` into its history, and the next two requests died with HTTP 500 --
``mistral_common.exceptions.InvalidAssistantMessageException: Assistant message must have either content or tool_calls,
but not none`` (serving_chat ``_apply_jinja_template`` -> the tokenizer's request validator, uncaught).

Runs the tree's tokenizer wrapper (``utils/hf_transformers/mistral_utils.patch_mistral_common_tokenizer``: the
``apply_chat_template`` every endpoint calls) on the REAL mistral_common tokenizer -- a small tekken file and, where it
lies, the checkpoint's. What is pinned:

* a turn without content, tool calls and reasoning is left out, the prompt is the one mistral_common makes of the history
  without it, and the log names it (``MISTRAL-HISTORY``) -- never a silent rebuild, never an exception;
* the same turn WITH the client's reasoning is kept as a think-only turn ([THINK] .. [/THINK] </s>);
* every other history is handed on unchanged (same ids as the unwrapped tokenizer, no line);
* a request the tokenizer's validation refuses for another reason is a ValueError naming the refusal -- the chat endpoint
  answers a ValueError with HTTP 400 (``OpenAIServingBase._serve``), no longer 500.

Needs mistral_common >= 2 (tekken v15); NOT RUN otherwise -- the command is in the head of
test/registered/unit/constrained/test_mistral_structured_1219.py (the private copy on PYTHONPATH).
"""
import logging
import os
import sys
import tempfile
import unittest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from flliper.test.test_utils import CustomTestCase  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "constrained"))

try:
    import mistral_common

    _OK = int(str(mistral_common.__version__).split(".")[0]) >= 2
except Exception:  # noqa: BLE001
    _OK = False

LOG = "flliper.srt.utils.hf_transformers.mistral_utils"
U1 = {"role": "user", "content": "eins"}
U2 = {"role": "user", "content": "zwei"}
U3 = {"role": "user", "content": "drei"}
CALL = [{"id": "abcdefghi", "type": "function", "function": {"name": "f", "arguments": "{}"}}]
TOOLS = [{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object", "properties": {}}}}]
TOOL = {"role": "tool", "tool_call_id": "abcdefghi", "content": "42"}


def A(**kw):
    return dict({"role": "assistant"}, **kw)


@unittest.skipUnless(_OK, "NOT RUN: needs mistral_common >= 2 -- put the private copy on PYTHONPATH (the command is in "
                          "test_mistral_structured_1219.py's head); a skipped run proves nothing")
class TestSilentAssistantTurn(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from test_mistral_structured_1219 import REAL_DIRS, load, write_small_tekken

        cls._tmp = tempfile.TemporaryDirectory()
        cls.toks = {"small": load(write_small_tekken(cls._tmp.name))}
        for d in REAL_DIRS:
            if d and os.path.isfile(os.path.join(d, "tekken.json")):
                cls.toks["real"] = load(d)
                break

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    @staticmethod
    def ids(tok, messages, tools=None, raw=False):
        fn = tok._orig_apply_chat_template if raw else tok.apply_chat_template
        out = fn([dict(m) for m in messages], tokenize=True, tools=tools, return_dict=False, reasoning_effort="low")
        return [int(t) for t in (out[0] if out and isinstance(out[0], (list, tuple)) else out)]

    def test_the_premise_mistral_common_refuses_the_turn(self):
        from mistral_common.exceptions import InvalidAssistantMessageException

        for name, tok in self.toks.items():
            for content in ("", None, []):
                with self.subTest(tokenizer=name, content=content):
                    with self.assertRaises(InvalidAssistantMessageException):
                        self.ids(tok, [U1, A(content=content), U2], raw=True)

    def test_a_turn_that_carries_nothing_is_left_out_and_named(self):
        silent = {"''": A(content=""), "None": A(content=None), "[]": A(content=[]),
                  "[empty text]": A(content=[{"type": "text", "text": ""}]),
                  "'' + reasoning_content None": A(content="", reasoning_content=None),
                  "'' + tool_calls []": A(content="", tool_calls=[])}
        for name, tok in self.toks.items():
            want = self.ids(tok, [U1, U2])
            for kind, turn in silent.items():
                with self.subTest(tokenizer=name, turn=kind):
                    with self.assertLogs(LOG, level="INFO") as seen:
                        got = self.ids(tok, [U1, turn, U2])
                    self.assertEqual(got, want)
                    line = "\n".join(seen.output)
                    self.assertIn("MISTRAL-HISTORY 1 assistant message(s) without content, tool calls or reasoning", line)
                    self.assertIn("position(s) [1] of 3 messages", line)
            with self.subTest(tokenizer=name, shape="the needle chain's: q1, r1, q2, nothing, q3"):
                with self.assertLogs(LOG, level="INFO") as seen:
                    got = self.ids(tok, [U1, A(content="0,03 s"), U2, A(content=""), U3])
                self.assertEqual(got, self.ids(tok, [U1, A(content="0,03 s"), U2, U3]))
                self.assertIn("position(s) [3] of 5 messages", "\n".join(seen.output))
            with self.subTest(tokenizer=name, shape="two such turns"):
                with self.assertLogs(LOG, level="INFO") as seen:
                    got = self.ids(tok, [U1, A(content=""), U2, A(content=None), U3])
                self.assertEqual(got, self.ids(tok, [U1, U2, U3]))
                self.assertIn("MISTRAL-HISTORY 2 assistant message(s)", "\n".join(seen.output))
                self.assertIn("position(s) [1, 3] of 5 messages", "\n".join(seen.output))
            with self.subTest(tokenizer=name, shape="behind a tool result"):
                with self.assertLogs(LOG, level="INFO"):
                    got = self.ids(tok, [U1, A(content="", tool_calls=CALL), TOOL, A(content=""), U2], tools=TOOLS)
                self.assertEqual(got, self.ids(tok, [U1, A(content="", tool_calls=CALL), TOOL, U2], tools=TOOLS))
            with self.subTest(tokenizer=name, shape="the request's last message"):
                with self.assertLogs(LOG, level="INFO"):
                    got = self.ids(tok, [U1, A(content="")])
                self.assertEqual(got, self.ids(tok, [U1]))
            with self.subTest(tokenizer=name, shape="the caller's list is not touched"):
                history = [dict(U1), A(content=""), dict(U2)]
                with self.assertLogs(LOG, level="INFO"):
                    tok.apply_chat_template(history, tokenize=True, return_dict=False, reasoning_effort="low")
                self.assertEqual(history, [U1, A(content=""), U2])

    def test_a_think_only_turn_is_kept(self):
        """The client sent the turn's reasoning back: mistral_common's own form of a turn that was only thinking."""
        for name, tok in self.toks.items():
            start = tok.encode("[THINK]", add_special_tokens=False)[0]
            end = tok.encode("[/THINK]", add_special_tokens=False)[0]
            for field in ("reasoning_content", "reasoning"):
                for content in ("", None):
                    with self.subTest(tokenizer=name, field=field, content=content):
                        with self.assertNoLogs(LOG, level="INFO"):
                            got = self.ids(tok, [U1, A(**{"content": content, field: "nur gedacht"}), U2])
                        i, j = got.index(start), got.index(end)
                        self.assertEqual(tok.decode(got[i + 1:j]), "nur gedacht")
                        self.assertEqual(got[j + 1], tok.eos_token_id)
                        self.assertNotEqual(got, self.ids(tok, [U1, U2]))

    def test_every_other_history_is_handed_on_unchanged(self):
        histories = {
            "an answer": ([U1, A(content="ja"), U2], None),
            "whitespace": ([U1, A(content=" \n"), U2], None),
            "a tool call without content": ([U1, A(content="", tool_calls=CALL), TOOL, U2], TOOLS),
            "a tool call, content None": ([U1, A(content=None, tool_calls=CALL), TOOL], TOOLS),
            "one user turn": ([U1], None),
            "an answer in chunks": ([U1, A(content=[{"type": "text", "text": "ja"}]), U2], None),
        }
        for name, tok in self.toks.items():
            for kind, (msgs, tools) in histories.items():
                with self.subTest(tokenizer=name, history=kind):
                    with self.assertNoLogs(LOG, level="INFO"):
                        got = self.ids(tok, msgs, tools=tools)
                    self.assertEqual(got, self.ids(tok, msgs, tools=tools, raw=True))

    def test_a_refused_request_is_a_value_error_that_names_the_refusal(self):
        """Not a turn that carries nothing: the tokenizer's validation refuses the request -- the client's request, HTTP 400
        through the endpoint's ValueError arm (before: the raw exception, HTTP 500)."""
        import mistral_common.exceptions as mc

        refused = {
            "the last message is an answer": ([U1, A(content="ja")], None, "InvalidMessageStructureException"),
            "a tool result nobody asked for": ([U1, TOOL, U2], TOOLS, None),
            "a tool call that is not declared": ([U1, A(content="", tool_calls=[dict(CALL[0], id="x")]), dict(TOOL, tool_call_id="x"), U2],
                                                 TOOLS, None),
        }
        for name, tok in self.toks.items():
            for kind, (msgs, tools, cls_name) in refused.items():
                with self.subTest(tokenizer=name, request=kind):
                    try:
                        self.ids(tok, msgs, tools=tools, raw=True)
                    except mc.MistralCommonException as raw:
                        with self.assertRaises(ValueError) as got:
                            self.ids(tok, msgs, tools=tools)
                        self.assertIsInstance(got.exception.__cause__, type(raw))
                        self.assertEqual(str(got.exception), f"{type(raw).__name__}: {raw}")
                        if cls_name:
                            self.assertEqual(type(raw).__name__, cls_name)
                    else:
                        if cls_name:
                            self.fail("mistral_common took the request: the case is not exercised")
        # the endpoint's own arm, read from its source: a ValueError of the conversion is HTTP 400
        import inspect

        from flliper.srt.entrypoints.openai.serving_base import OpenAIServingBase

        src = inspect.getsource(OpenAIServingBase._serve)
        arm = src[src.index("except ValueError as e:"):]
        self.assertIn("status_code=400", arm[:arm.index("except", 10) if "except" in arm[10:] else len(arm)])


if __name__ == "__main__":
    unittest.main()
