"""A think block ends at its marker TOKEN, not where the text spells the marker (nemochonk-1219, f1h).

Device 20.12. (probe 1c of karte/front/chk_front.py) and (the same request without a grammar): the model
quotes its request inside its reasoning ("... genau die acht Zeichen [/THINK] ..."), the reasoning parser cut at the
first such TEXT -- reasoning_content ended in the middle of the thought and its rest, the real marker and the answer
landed in content.

What runs here is the tree's own code along the way of an answer:

* the scheduler's counter ``Req.update_reasoning_tokens`` over the output in accept runs of 1..4 tokens, capped like the
  output streamer does (never more than the output) -- its value is the ONLY source of the place, nothing is counted here;
* the detokenizer's incremental decode ``DetokenizerManager._decode_batch_token_id_output`` for the text of every chunk
  (it holds text back while a character is incomplete: the marker's characters can arrive a chunk after its token);
* ``ReasoningParser.parse_non_stream`` / ``parse_stream_chunk`` / ``parse_stream_end`` with the ids and the counts, and
  ``OpenAIServingChat._process_reasoning_stream`` / ``_reasoning_token_truth`` that hand them over.

Tokenizers: a byte-level stand-in with marker tokens (always runs; a marker written as text is spelled with byte
tokens); the Qwen tokenizer file (</think> is an added token: text that spells it is split into pieces here, as a model
spells it); the tekken tokenizers of test_mistral_structured_1219.py (need mistral_common >= 2 -- NOT RUN otherwise, the
command is in that file's head). Every case is checked against the text split it replaces: the cases with a marker
written as text MUST come out differently there (the premise of the test), the others the same.
"""
import itertools
import os
import sys
import unittest
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from flliper.test.test_utils import CustomTestCase  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "constrained"))

QWEN_DIRS = (os.environ.get("QWEN_TOK_DIR", ""), "/srv/flliper/work/basalt-boot-1028/tok")


class ByteTok:
    """Bytes as tokens 0..255, the markers as tokens of their own behind them."""

    def __init__(self, markers, special=()):
        self.ids = {m: 300 + i for i, m in enumerate(markers)}
        self.text = {v: k for k, v in self.ids.items()}
        self.special = {self.ids[m] for m in special}

    def encode(self, text, add_special_tokens=False):
        return [self.ids[text]] if text in self.ids else list(text.encode("utf-8"))

    def decode(self, ids, skip_special_tokens=False, spaces_between_special_tokens=True):
        out = b""
        for i in ids:
            if i < 256:
                out += bytes([i])
            elif not (skip_special_tokens and i in self.special):
                out += self.text[i].encode()
        return out.decode("utf-8", errors="replace")


def spell(tok, text, markers):
    """The ids of ``text`` with every marker in it WRITTEN AS TEXT: split in two pieces, so no marker token comes out."""
    ids, rest = [], text
    while rest:
        at = min((rest.find(m), m) for m in markers if m in rest) if any(m in rest for m in markers) else None
        if at is None:
            ids += tok.encode(rest, add_special_tokens=False)
            break
        i, m = at
        ids += tok.encode(rest[:i], add_special_tokens=False) if i else []
        ids += tok.encode(m[:3], add_special_tokens=False) + tok.encode(m[3:], add_special_tokens=False)
        rest = rest[i + len(m):]
    return ids


def counted(ids, end_id, start_id, runs):
    """[(output tokens so far, reasoning tokens reported)] after every accept run: the scheduler's counter + the cap of
    the output streamer (managers/scheduler_components/output_streamer.py)."""
    from flliper.srt.managers.schedule_batch import Req

    req = SimpleNamespace(_is_reasoning_over=False, reasoning_tokens=0, _reasoning_head_seen=False)
    out, at = [], 0
    for k in itertools.cycle(runs):
        run = ids[at:at + k]
        if not run:
            break
        at += len(run)
        Req.update_reasoning_tokens(req, run if len(run) > 1 else run[0], end_id, start_id)
        out.append((at, min(int(req.reasoning_tokens), at)))
    return out


def chunks_of(tok, ids, steps, skip):
    """[(text of the chunk, its ids)]: the detokenizer's own incremental decode of the output handed over in ``steps``."""
    from flliper.srt.managers.detokenizer_manager import DetokenizerManager

    detok = SimpleNamespace(decode_status={}, tokenizer=tok, disable_tokenizer_batch_decode=True,
                            trim_matched_stop=lambda out, finished, no_trim: out)
    out, last = [], 0
    for n, _ in steps:
        new = ids[last:n]
        recv = SimpleNamespace(rids=["r"], decoded_texts=[""], decode_ids=[new], read_offsets=[0],
                               finished_reasons=[{"type": "stop"} if n == len(ids) else None], no_stop_trim=[False],
                               skip_special_tokens=[skip], spaces_between_special_tokens=[True])
        out.append((DetokenizerManager._decode_batch_token_id_output(detok, recv)[0], new))
        last = n
    return out


def request(skip=False, **kw):
    return SimpleNamespace(skip_special_tokens=skip, chat_template_kwargs=None, **kw)


class Family:
    """A tokenizer with its detector: the marker ids as the scheduler resolves them (``Scheduler.init_tokenizer``)."""

    def __init__(self, name, tok, model_type, skip=False):
        from flliper.srt.parser.reasoning_parser import ReasoningParser

        self.name, self.tok, self.model_type, self.skip = name, tok, model_type, skip
        d = ReasoningParser(model_type, tokenizer=tok).detector
        self.start, self.end, self.tool = d.think_start_token, d.think_end_token, d.tool_start_token
        self.end_id = tok.encode(self.end, add_special_tokens=False)[0]
        self.start_tok = tok.encode(self.start, add_special_tokens=False)[0]
        self.start_id = self.start_tok if d.think_opened_by_model else None
        self.model_opens = d.think_opened_by_model

    def parser(self, stream_reasoning=True, tokenizer="own", req=None):
        from flliper.srt.parser.reasoning_parser import ReasoningParser

        return ReasoningParser(self.model_type, stream_reasoning=stream_reasoning, force_reasoning=True,
                               request=req or request(self.skip), tokenizer=self.tok if tokenizer == "own" else tokenizer)

    def ids(self, text):
        return spell(self.tok, text, (self.start, self.end))

    def answer(self, think, content, opened=None, ended=True):
        """(ids, reasoning text, content text) of ``[start] think [end] content``; markers inside the two texts are text."""
        opened = self.model_opens if opened is None else opened
        ids = ([self.start_tok] if opened else []) + self.ids(think) + ([self.end_id] if ended else []) + self.ids(content)
        return ids, think, content

    def text_of(self, ids):
        return self.tok.decode(ids, skip_special_tokens=self.skip, spaces_between_special_tokens=True)


def families():
    out = [Family("bytes/mistral", ByteTok(["[THINK]", "[/THINK]"]), "mistral"),
           Family("bytes/qwen", ByteTok(["<think>", "</think>", "<tool_call>"]), "qwen3")]
    for d in QWEN_DIRS:
        if d and os.path.isfile(os.path.join(d, "tokenizer.json")):
            from transformers import AutoTokenizer

            out.append(Family("qwen file", AutoTokenizer.from_pretrained(d), "qwen3", skip=True))
            break
    try:
        import mistral_common

        if int(str(mistral_common.__version__).split(".")[0]) >= 2:
            import tempfile

            from test_mistral_structured_1219 import REAL_DIRS, load, write_small_tekken

            keep = tempfile.TemporaryDirectory()
            out.append(Family("tekken small", load(write_small_tekken(keep.name)), "mistral"))
            out[-1].keep = keep
            for d in REAL_DIRS:
                if d and os.path.isfile(os.path.join(d, "tekken.json")):
                    out.append(Family("tekken real", load(d), "mistral"))
                    break
    except ImportError:
        pass
    return out


def cases(f):
    """name -> (ids, reasoning, content, the text split gives the same)."""
    e, s = f.end, f.start
    quote = f"Die Anfrage nennt die Zeichen {e} und will sie als Feld. Also {e} in das Feld, sonst nichts."
    out = {
        # the device's case: the marker quoted in the reasoning AND asked for in the answer
        "quoted": f.answer(quote, '{"marke": "' + e + '"}') + (False,),
        # the text marker right in front of the real one and right behind it
        "adjacent": f.answer("Am Ende steht " + e, e + " ist die Antwort.") + (False,),
        "plain": f.answer("Kurz ueberlegt.", "Die Antwort ist 42.") + (True,),
        # cut inside the block (max_tokens): nothing is content, whatever the reasoning spells
        "cut inside": f.answer(quote, "", ended=False) + (False,),
        "ends at the last token": f.answer("Kurz ueberlegt.", "") + (True,),
        # the answer begins with a character of two bytes: the detokenizer holds text back behind the marker
        "two-byte head": f.answer("Vor dem Ende steht " + e + " woertlich", "é ist der erste Buchstabe.") + (False,),
        "start marker as text": f.answer("Der Block beginnt mit " + s + " und endet.", "Fertig.") + (True,),
    }
    if f.model_opens:
        # no think block at all: the answer only TALKS about the markers
        text = f"Die Marke {s} oeffnet den Block, {e} schliesst ihn."
        out["no block"] = (f.ids(text), "", text, False)
        # f1i -- device 20.12. (needle chain at 253k, a tree before f1h): one answer of 72 tokens came back with an
        # EMPTY content. A plain answer without a think block is all CONTENT by the tokens (nothing was counted); the text
        # split of a request that "always reasons" (force_reasoning) saw no end marker and made the whole answer reasoning
        plain = "061: 31767\n062: 46915\n063: 72987"
        out["no block, plain answer"] = (f.ids(plain), "", plain, False)
    else:
        out["opened by the model's own start token"] = f.answer("Kurz ueberlegt.", "Die Antwort ist 42.", opened=True) + (True,)
    if f.tool and f.name.startswith("bytes"):
        # a tool-call start inside an open block ends it (the text split's rule, kept)
        ids = f.ids("Ich rufe das Werkzeug.") + [f.tok.ids[f.tool]] + f.ids('{"name": "x"}')
        out["tool start in the block"] = (ids, "Ich rufe das Werkzeug.", f.tool + '{"name": "x"}', True)
    return out


class TestThinkBlockEndsAtItsToken(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.families = families()

    def test_the_premise_a_marker_written_as_text_is_no_marker_token(self):
        for f in self.families:
            with self.subTest(family=f.name):
                ids = f.ids(f"a {f.end} b {f.start} c")
                self.assertNotIn(f.end_id, ids)
                self.assertNotIn(f.start_tok, ids)
                self.assertEqual(f.text_of(ids), f"a {f.end} b {f.start} c")

    def test_a_whole_answer(self):
        for f in self.families:
            for name, (ids, reasoning, content, same_by_text) in cases(f).items():
                with self.subTest(family=f.name, case=name):
                    text = f.text_of(ids)
                    n, r = counted(ids, f.end_id, f.start_id, (3,))[-1]
                    got = f.parser(stream_reasoning=False).parse_non_stream(text, output_ids=ids, reasoning_tokens=r,
                                                                            completion_tokens=n)
                    self.assertEqual(got, (reasoning, content))
                    by_text = f.parser(stream_reasoning=False, tokenizer=None).parse_non_stream(text)
                    self.assertEqual(by_text == got, same_by_text, by_text)
                    if name == "no block, plain answer":
                        # what the client got: the whole answer as reasoning_content, an empty content
                        self.assertEqual(by_text, (content, ""))

    def stream(self, f, ids, runs, cumulative, stream_reasoning=True, tokenizer="own"):
        steps = counted(ids, f.end_id, f.start_id, runs)
        parser = f.parser(stream_reasoning=stream_reasoning, tokenizer=tokenizer)
        reasoning, content, sent, pieces = "", "", [], []
        for (n, r), (text, new) in zip(steps, chunks_of(f.tok, ids, steps, f.skip)):
            sent += new
            kw = {} if tokenizer is None else dict(output_ids=list(sent) + [7, 7] if cumulative else new, reasoning_tokens=r,
                                                   completion_tokens=n, cumulative_ids=cumulative)
            a, b = parser.parse_stream_chunk(text, **kw)
            # nothing of the content before the reasoning is complete, no reasoning after content began
            self.assertFalse(a and content, (a, content))
            reasoning, content = reasoning + (a or ""), content + (b or "")
            pieces.append(a)
        a, b = parser.parse_stream_end()
        return reasoning + (a or ""), content + (b or ""), pieces

    def test_a_stream(self):
        for f in self.families:
            for name, (ids, reasoning, content, same_by_text) in cases(f).items():
                for runs in ((1,), (4,), (2, 3, 1), (len(ids),), (7, 1)):
                    for cumulative in (False, True):
                        with self.subTest(family=f.name, case=name, runs=runs, cumulative=cumulative):
                            got = self.stream(f, ids, runs, cumulative)
                            self.assertEqual(got[:2], (reasoning, content))
                with self.subTest(family=f.name, case=name, held="stream_reasoning=False"):
                    got = self.stream(f, ids, (2,), False, stream_reasoning=False)
                    self.assertEqual(got[:2], (reasoning, content))
                    # in ONE piece: with the chunk that ends the block, or at the stream's end
                    self.assertLessEqual(len([p for p in got[2] if p]), 1)
                if not same_by_text:
                    # the premise: the text split of a stream gets this case wrong -- shown with the whole answer in one
                    # chunk (cut in small chunks it can miss a marker written as text by accident: it only sees a marker
                    # that arrives whole)
                    with self.subTest(family=f.name, case=name, by="text"):
                        self.assertNotEqual(self.stream(f, ids, (len(ids),), False, tokenizer=None)[:2], (reasoning, content))

    def test_the_markers_characters_can_arrive_after_its_token(self):
        """The case 'two-byte head' in runs that end between the two bytes: the chunk that brings the marker's token
        brings no text behind the last blank (the detokenizer's rule for an incomplete character)."""
        seen = 0
        for f in self.families:
            ids, reasoning, content, _ = cases(f)["two-byte head"]
            at = ids.index(f.end_id)
            steps = counted(ids, f.end_id, f.start_id, (at + 2, 1, 3))      # .. marker + the first byte | the second | ..
            texts = [t for t, _ in chunks_of(f.tok, ids, steps, f.skip)]
            late = texts[0].count(f.end) < 2                 # the quoted one is there, the real one is not
            seen += late
            with self.subTest(family=f.name, marker_late=late):
                self.assertEqual(self.stream(f, ids, (at + 2, 1, 3), False)[:2], (reasoning, content))
        self.assertGreater(seen, 0, "no tokenizer here splits the character: the case was not exercised")

    def test_an_answer_that_does_not_print_the_marker(self):
        """Special tokens skipped by the request: the text holds no marker at all, the cut is the reasoning's length."""
        f = Family("bytes/skip", ByteTok(["<think>", "</think>", "<tool_call>"], special=["<think>", "</think>"]), "qwen3",
                   skip=True)
        ids, reasoning, content, _ = cases(f)["quoted"]
        text = f.text_of(ids)
        self.assertEqual(text, reasoning + content)
        n, r = counted(ids, f.end_id, f.start_id, (3,))[-1]
        self.assertEqual(f.parser(stream_reasoning=False).parse_non_stream(text, output_ids=ids, reasoning_tokens=r,
                                                                           completion_tokens=n), (reasoning, content))
        for runs in ((1,), (4,), (len(ids),)):
            with self.subTest(runs=runs):
                self.assertEqual(self.stream(f, ids, runs, False)[:2], (reasoning, content))

    def test_without_a_count_the_text_decides_as_before(self):
        from flliper.srt.parser import reasoning_parser as rp

        for f in self.families:
            ids, reasoning, content, _ = cases(f)["quoted"]
            text = f.text_of(ids)
            n, r = counted(ids, f.end_id, f.start_id, (3,))[-1]
            by_text = f.parser(stream_reasoning=False, tokenizer=None).parse_non_stream(text)
            self.assertNotEqual(by_text, (reasoning, content))
            unfit = {
                "no tokenizer": dict(parser=f.parser(False, tokenizer=None), output_ids=ids, reasoning_tokens=r),
                "no count": dict(parser=f.parser(False), output_ids=ids, reasoning_tokens=None),
                "no ids": dict(parser=f.parser(False), output_ids=None, reasoning_tokens=r),
                # fewer tokens counted than generated and the last counted one is no end marker: not this counter's number
                "count does not fit": dict(parser=f.parser(False), output_ids=ids, reasoning_tokens=2),
                "more counted than generated": dict(parser=f.parser(False), output_ids=ids, reasoning_tokens=n + 1),
            }
            if f.model_opens:
                # the block was opened and nothing was counted: the counter did not run for this request
                unfit["opened, nothing counted"] = dict(parser=f.parser(False), output_ids=ids, reasoning_tokens=0)
            for name, kw in unfit.items():
                with self.subTest(family=f.name, unfit=name):
                    parser = kw.pop("parser")
                    self.assertEqual(parser.parse_non_stream(text, completion_tokens=n, **kw), by_text)
            with self.subTest(family=f.name, unfit="the prompt holds a part of the answer"):
                det = rp.ReasoningParser(f.model_type, tokenizer=f.tok).detector
                det.continue_final_message = True
                self.assertIsNone(rp.ThinkByTokens.make(det, f.tok))
            with self.subTest(family=f.name, unfit="a detector with its own split"):
                self.assertIsNone(rp.ThinkByTokens.make(rp.ReasoningParser("gpt-oss").detector, f.tok))
            with self.subTest(family=f.name, unfit="a stream whose count does not fit"):
                # two tokens counted, more generated, the second one no end marker: the stream is split by the text from
                # its first chunk on -- the same pieces as a parser without a tokenizer gives
                steps = counted(ids, f.end_id, f.start_id, (3,))
                fit, by = f.parser(), f.parser(tokenizer=None)
                for (n_, r_), (t, new) in zip(steps, chunks_of(f.tok, ids, steps, f.skip)):
                    self.assertEqual(fit.parse_stream_chunk(t, output_ids=new, reasoning_tokens=min(2, n_), completion_tokens=n_),
                                     by.parse_stream_chunk(t))
                self.assertEqual(fit.parse_stream_end(), by.parse_stream_end())
            with self.subTest(family=f.name, unfit="a stream whose chunks lose the count"):
                steps = counted(ids, f.end_id, f.start_id, (2,))
                parser, got = f.parser(), ["", ""]
                for k, ((n_, r_), (t, new)) in enumerate(zip(steps, chunks_of(f.tok, ids, steps, f.skip))):
                    kw = dict(output_ids=new, reasoning_tokens=r_, completion_tokens=n_) if k < 3 else {}
                    a, b = parser.parse_stream_chunk(t, **kw)
                    got = [got[0] + (a or ""), got[1] + (b or "")]
                a, b = parser.parse_stream_end()
                # every character is handed on exactly once, split by the text from the fourth chunk on
                self.assertEqual(got[0] + (a or "") + f.end + got[1] + (b or ""),
                                 text[len(f.start):] if f.model_opens else text)

    def test_the_parser_of_the_boot_does_nothing_new(self):
        """A parser that is only asked for its markers (the scheduler's boot, the grammar backend) builds no token
        reading and asks the tokenizer nothing."""
        from flliper.srt.parser.reasoning_parser import ReasoningParser

        class Loud:
            def __getattr__(self, name):
                raise AssertionError("the tokenizer was asked for " + name)

        parser = ReasoningParser("mistral", stream_reasoning=False, tokenizer=Loud())
        self.assertIsNone(parser.by_tokens)
        self.assertEqual(parser.detector.think_end_token, "[/THINK]")
        self.assertEqual(parser.parse_non_stream("[THINK]a[/THINK]b"), ("a", "b"))

    def test_the_chat_endpoint_hands_the_counts_over(self):
        from flliper.srt.entrypoints.openai.serving_chat import OpenAIServingChat

        for f in self.families:
            ids, reasoning, content, _ = cases(f)["quoted"]
            for incremental in (True, False):
                with self.subTest(family=f.name, incremental=incremental):
                    counts = {"on": True}
                    chat = SimpleNamespace(
                        reasoning_parser=f.model_type, template_manager=SimpleNamespace(force_reasoning=False),
                        _get_reasoning_from_request=lambda req: counts["on"],
                        tokenizer_manager=SimpleNamespace(
                            tokenizer=f.tok, server_args=SimpleNamespace(incremental_streaming_output=incremental)))
                    chat._reasoning_token_truth = lambda req, item: OpenAIServingChat._reasoning_token_truth(chat, req, item)
                    req = request(f.skip, stream_reasoning=True)
                    steps = counted(ids, f.end_id, f.start_id, (3,))
                    parsers, got, sent = {}, ["", ""], []
                    for k, ((n, r), (text, new)) in enumerate(zip(steps, chunks_of(f.tok, ids, steps, f.skip))):
                        sent += new
                        item = {"text": text, "output_ids": new if incremental else sent,
                                "meta_info": {"reasoning_tokens": r, "completion_tokens": n}}
                        a, b = OpenAIServingChat._process_reasoning_stream(
                            chat, 0, text, parsers, item, req, "stop" if k == len(steps) - 1 else None)
                        got = [got[0] + (a or ""), got[1] + (b or "")]
                    self.assertEqual(tuple(got), (reasoning, content))
                    # the whole answer: the same three numbers
                    item = {"text": f.text_of(ids), "output_ids": ids, "meta_info": {"reasoning_tokens": r, "completion_tokens": n}}
                    truth = OpenAIServingChat._reasoning_token_truth(chat, req, item)
                    self.assertEqual(truth, {"output_ids": ids, "reasoning_tokens": r, "completion_tokens": n})
                    self.assertEqual(f.parser(False).parse_non_stream(item["text"], **truth), (reasoning, content))
                    # a request the counter does not run for brings nothing
                    counts["on"] = False
                    self.assertEqual(OpenAIServingChat._reasoning_token_truth(chat, req, item), {})


if __name__ == "__main__":
    unittest.main()
