# SPDX-License-Identifier: Apache-2.0
"""The whitespace a chat template writes between the thinking and an answer (parser/answer_gap; Qwen: a blank line) in front of an answer that is held to a format: it may stand there, once; the format's
automaton does not see it; the content comes without it.

What runs is the server's: the chat template, the grammar backend over the real xgrammar, a request's way to its grammar, the walks that build the masks of a round's drafts, the parsers, the three chat
routes over HTTP. The model is a script that does what one was seen to do: it wants the blank line behind its thinking and is right behind it; where a mask forbids the blank line it writes another answer
of the right form.

Tokenizers: two small ones over Qwen's template -- the blank line is one token, as in Qwen's own, or two -- and the model's own where ``QWEN_TOK_DIR`` names its folder."""

from __future__ import annotations

import itertools
import json
import os
import random
import types
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.test.test_utils import maybe_stub_sgl_kernel  # noqa: E402

maybe_stub_sgl_kernel()

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

pytest.importorskip("xgrammar", reason="NOT RUN: needs xgrammar")

from flliper.srt.constrained.base_grammar_backend import create_grammar_backend  # noqa: E402
from flliper.srt.constrained.grammar_manager import GrammarManager  # noqa: E402
from flliper.srt.constrained.reasoner_grammar_backend import ReasonerGrammarObject  # noqa: E402
from flliper.srt.entrypoints.openai.protocol import Function, Tool  # noqa: E402
from flliper.srt.function_call.function_call_parser import FunctionCallParser  # noqa: E402
from flliper.srt.managers import schedule_batch as SB  # noqa: E402
from flliper.srt.parser.reasoning_parser import ReasoningParser  # noqa: E402
from flliper.srt.sampling.sampling_params import SamplingParams  # noqa: E402
from flliper.srt.speculative import spec_utils as SU  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

NS = types.SimpleNamespace
UNIT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
TEMPLATES = {
    "Qwen3.8-Flash-Next": os.path.join(UNIT, "entrypoints", "anthropic", "nf_formb_chat_template_1109.jinja"),
    "Qwen3.8-27B": os.path.join(UNIT, "pdflip", "fixtures", "planer_1006", "checkpoints", "Qwen3.8-27B-INT8-gdncov-vocabembed", "files", "chat_template.jinja"),
}
BLANK = "\n\n"
THOUGHTS = 'Asked for is {"json"}, so:\n\n1. the name\n'
WIDTH = 8                                                        # rows of a verify block: the last token and seven drafts

PERSON = {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}}, "required": ["name", "age"], "additionalProperties": False}
RIGHT, WRONG = '{"name": "Jonas Berger", "age": 77}', '{"name": "text/plain", "age": 77}'
CALL = "<tool_call>\n<function=register>\n<parameter=name>\n%s\n</parameter>\n<parameter=age>\n77\n</parameter>\n</function>\n</tool_call>"


def tool(strict=False):
    return Tool(type="function", function=Function(name="register", description="", parameters=PERSON, **({"strict": True} if strict else {})))


def tag(choice, strict=False):
    kind, value = FunctionCallParser([tool(strict)], "qwen3_coder").get_structure_constraint(choice)
    return {kind: json.dumps(value.model_dump(by_alias=True))}


#: name -> (what it is among the sampling parameters, the right answer, the other one)
FORMS = {
    "json_schema": (lambda: {"json_schema": json.dumps(PERSON)}, RIGHT, WRONG),
    "json_object": (lambda: {"json_schema": '{"type": "object"}'}, RIGHT, WRONG),
    "regex": (lambda: {"regex": "[0-9]{4}-[0-9]{2}"}, "1987-06", "2000-01"),
    "choice": (lambda: {"regex": "(yes|no)"}, "no", "yes"),
    "ebnf": (lambda: {"ebnf": 'root ::= "yes, " r\nr ::= "it rains" | "it snows"'}, "yes, it snows", "yes, it rains"),
    "a forced call": (lambda: tag("required"), CALL % "Jonas Berger", CALL % "text/plain"),
    "a forced call of a strict tool": (lambda: tag("required", True), CALL % "Jonas Berger", CALL % "text/plain"),
}
FREE = {"a strict tool nobody forces": (lambda: tag("auto", True), "It rains. " + CALL % "Jonas Berger", "")}


# -- tokenizers, backends ----------------------------------------------------------------------------------------------


def small(blank_is_one_token):
    """Bytes, a few longer pieces, Qwen's marks (no special tokens there: a decode shows them) and Qwen's way to cut a text."""
    from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    signs = sorted(pre_tokenizers.ByteLevel.alphabet())
    words = {c: i for i, c in enumerate(signs)}
    merges = [("{", '"'), ('"', ":"), ("y", "e"), ("ye", "s"), ("i", "t"), ("1", "9")] + ([("Ċ", "Ċ")] if blank_is_one_token else [])
    for a, b in merges:
        words[a + b] = len(words)
    t = Tokenizer(models.BPE(vocab=words, merges=merges))
    cut = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    t.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(cut), "isolated"), pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    t.decoder = decoders.ByteLevel()
    t.add_special_tokens(["<|endoftext|>", "<|im_start|>", "<|im_end|>"])
    t.add_tokens([AddedToken(m, normalized=False) for m in ("<think>", "</think>", "<tool_call>", "</tool_call>")])
    tok = PreTrainedTokenizerFast(tokenizer_object=t, eos_token="<|im_end|>")
    tok.chat_template = open(TEMPLATES["Qwen3.8-Flash-Next"]).read()
    return tok, len(tok) + 37


def models_own():
    from transformers import AutoTokenizer

    at = os.environ.get("QWEN_TOK_DIR", "")
    if not os.path.isfile(os.path.join(at, "tokenizer.json")):
        pytest.skip("NOT RUN: QWEN_TOK_DIR names no folder with the model's tokenizer")
    c = json.load(open(os.path.join(at, "config.json")))
    return AutoTokenizer.from_pretrained(at), int(c.get("text_config", c)["vocab_size"])


def server_args(**kw):
    return NS(**{**dict(skip_tokenizer_init=False, grammar_backend="xgrammar", reasoning_parser="qwen3", enable_strict_thinking=False, constrained_json_disable_any_whitespace=False,
                        constrained_json_whitespace_pattern=None, chat_template=None, hf_chat_template_name=None, override=lambda *a, **k: None), **kw})


def made(which):
    tok, rows = models_own() if which == "qwen" else small(which == "one token")
    ids = lambda text: tok.encode(text, add_special_tokens=False)  # noqa: E731
    w = NS(tok=tok, rows=rows, ids=ids, end=ids("</think>")[0], stop=tok.eos_token_id, blank=ids("</think>" + BLANK)[1:], which=which)
    assert len(ids("</think>")) == 1 and len(w.blank) == (2 if which == "two tokens" else 1)
    w.backend = create_grammar_backend(server_args(), tok, rows, {w.stop}, think_end_id=w.end)
    w.manager = manager(w)
    return w


def manager(w, **args):
    s = mock.MagicMock(server_args=server_args(**args), tokenizer=w.tok, model_config=NS(vocab_size=w.rows, hf_eos_token_id={w.stop}, think_end_id=w.end))
    s.dp_tp_group.world_size, s.ps.pp_rank, s.ps.pp_size = 1, 0, 1
    return GrammarManager(s)


_MADE = {}


@pytest.fixture(params=["one token", "two tokens", "qwen"])
def words(request):
    if request.param not in _MADE:
        _MADE[request.param] = made(request.param)
    return _MADE[request.param]


@pytest.fixture(autouse=True)
def _quiet(monkeypatch):
    monkeypatch.setattr(SB, "get_parallel", lambda: NS(tp_rank=0))
    monkeypatch.delenv("FLLIPER_GRAMMAR_ANSWER_GAP", raising=False)
    monkeypatch.setattr(SU, "GRAMMAR_LIBRARY_WALK", True)
    SU._grammar_walk_reset()
    yield
    SU._grammar_walk_reset()


def grammar_of(m, thinks=True, **params):
    """As a request gets it: asked for at the intake, compiled beside the rounds or taken from the cache."""
    sp = SamplingParams(max_new_tokens=99, **params)
    sp.normalize(m.scheduler.tokenizer)
    r = SB.Req("r", "", [1, 2, 3], sp)
    r.tokenizer, r.require_reasoning = None, thinks
    if m.process_req_with_grammar(r):
        for _ in range(4000):
            if m.get_ready_grammar_requests():
                break
    assert r.to_finish is None and isinstance(r.grammar, ReasonerGrammarObject), r.to_finish
    return r.grammar


def behind_the_thinking(w, form, m=None, **params):
    g = grammar_of(w.manager if m is None else m, **form(), **params)
    for i in w.ids(THOUGHTS) + [w.end]:
        g.accept_token(i)
    return g


def row(w, g):
    m = torch.full((1, (w.rows + 31) // 32), -1, dtype=torch.int32)
    if not g.is_terminated():
        g.fill_vocab_mask(m, 0)
    return m


def allowed(w, g):
    bits = np.unpackbits(row(w, g).numpy().view(np.uint8), bitorder="little")[: w.rows]
    return {int(i) for i in np.nonzero(bits)[0]}


def formats_own(w, form):
    """What the format begins with, asked without any thinking in front of it."""
    return allowed(w, grammar_of(w.manager, thinks=False, **form()))


# -- what the template writes ------------------------------------------------------------------------------------------


def test_the_template_says_what_may_stand_there(words, tmp_path):
    from flliper.srt.parser import answer_gap as G

    w = words
    for name, at in TEMPLATES.items():
        assert G.read(w.tok, "</think>", open(at).read()).text == BLANK, name
    turn = "{% for m in messages %}{% if m.role == 'assistant' %}<think>{{ m.reasoning_content }}</think>{GAP}{{ m.content }}<|im_end|>{% else %}{{ m.content }}{% endif %}{% endfor %}"
    prompt = "{% for m in messages %}{{ m.content }}{% endfor %}{% if add_generation_prompt %}{% if enable_thinking is defined and not enable_thinking %}<think></think>{GAP}{% else %}<think>{% endif %}{% endif %}"
    for text in (turn, prompt):                                  # the finished turn says it; where a template leaves the thought out there, the prompt without thinking does
        assert G.read(w.tok, "</think>", text.replace("{GAP}", BLANK)).ids == tuple(w.blank)
        assert not G.read(w.tok, "</think>", text.replace("{GAP}", "")), "a template that writes nothing there changes nothing"
    assert not G.read(w.tok, "</think>", turn.replace("{GAP}", BLANK + "So: ")), "words of the template's own are no whitespace"
    assert not G.read(w.tok, "</think>", "{{ messages[0].content }}") and not G.read(None, "</think>") and not G.read(w.tok, "</think>", "{{ raise_exception('no') }}")
    assert not G.read(NS(_chat_template_tokenizes=True), "[/THINK]")
    # a template the server was started with goes before the tokenizer's: the scheduler reads it from the file as the routes do
    at = tmp_path / "own.jinja"
    at.write_text(turn.replace("{GAP}", ""))
    detector = ReasoningParser(model_type="qwen3", stream_reasoning=False, tokenizer=w.tok).detector
    assert G.of_server(server_args(), w.tok, detector).text == BLANK and not G.of_server(server_args(chat_template=str(at)), w.tok, detector)
    assert G.of_parser(w.tok, detector) == G.of_server(server_args(), w.tok, detector), "the routes and the scheduler read the same"
    other = ReasoningParser(model_type="minimax-append-think", stream_reasoning=False).detector
    assert not G.of_server(server_args(), w.tok, other) and not G.of_parser(w.tok, other), "a parser that would not take it off again: it may not stand there"


def test_deepseek_and_mistral_keep_the_masks_they_had(words):
    """Their templates write nothing there, so nothing may stand in front of a format."""
    w = words
    at = os.environ.get("FLLIPER_TEST_DS41_TOKENIZER", "")
    if w.which != "qwen" or not at:
        pytest.skip("NOT RUN: FLLIPER_TEST_DS41_TOKENIZER and QWEN_TOK_DIR name no folders")
    from transformers import PreTrainedTokenizerFast

    from flliper.srt.parser import answer_gap as G

    tok = PreTrainedTokenizerFast.from_pretrained(at)
    tok.chat_template = open(os.path.join(at, "chat_template.jinja")).read()
    text = tok.apply_chat_template([{"role": "user", "content": "Question"}, {"role": "assistant", "content": "Answer", "reasoning_content": "Thought"}], tokenize=False)
    assert "Thought</think>Answer" in text and not G.read(tok, "</think>")


# -- the masks ---------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("form", FORMS)
def test_behind_the_thinking_the_blank_line_may_stand_beside_the_formats_first_character(words, form):
    w, (params, right, _) = words, FORMS[form]
    first = formats_own(w, params)
    assert first and not first & set(w.blank), "the format itself does not begin with a blank line"
    g = behind_the_thinking(w, params)
    for i, piece in enumerate(w.blank):
        assert allowed(w, g) == first | {piece}, f"token {i} of the blank line"
        g.accept_token(piece)
    assert allowed(w, g) == first, "it stood there: from here on the format alone, a second one is refused"
    with pytest.raises(ValueError):
        g.copy_with_state = None
        g.accept_token(w.blank[0])
    # nobody is forced to write it, and the format goes on behind either way to its end
    for lead in ([], w.blank):
        g = behind_the_thinking(w, params)
        for i in lead + w.ids(right):
            assert i in allowed(w, g), (lead, w.tok.decode([i]))
            g.accept_token(i)
        assert w.stop in allowed(w, g)
        g.accept_token(w.stop)
        assert g.is_terminated()


def test_a_call_nobody_forces_and_a_prompt_that_closed_the_thinking_have_the_masks_they_had(words):
    w = words
    params = FREE["a strict tool nobody forces"][0]
    first = formats_own(w, params)
    assert set(w.blank) <= first, "in front of a call that nobody forces any text may stand"
    g = behind_the_thinking(w, params)
    for i in [None] + list(w.blank) + w.ids("It rains."):
        if i is not None:
            g.accept_token(i)
        assert allowed(w, g) == first
    for form, (params, right, _) in FORMS.items():                # thinking off: the template wrote the blank line into the prompt
        g = grammar_of(w.manager, thinks=False, **params())
        assert not set(w.blank) & allowed(w, g), form
        with pytest.raises(ValueError):
            g.accept_token(w.blank[0])


def test_the_switch_and_a_stop_that_the_blank_line_is(words, monkeypatch):
    """0 = as before; and a request that ends at a blank line gets none in front of its answer: it would end there."""
    w, (params, right, _) = words, FORMS["json_schema"]
    first = formats_own(w, params)
    for stop in ({"stop": BLANK}, {"stop": ["\n"]}, {"stop_regex": "\\n\\n"}, {"stop_token_ids": [w.blank[-1]]}):
        m = manager(w)
        for _ in range(2):                                       # compiled, then from the cache: a request's stop is its own
            assert allowed(w, behind_the_thinking(w, params, m=m, **stop)) == first, stop
            assert allowed(w, behind_the_thinking(w, params, m=m, stop="\nUser:")) == first | {w.blank[0]}
    monkeypatch.setenv("FLLIPER_GRAMMAR_ANSWER_GAP", "0")
    assert allowed(w, behind_the_thinking(w, params, m=manager(w))) == first


def test_a_backend_that_cannot_add_a_token_says_so_and_begins_with_the_format(words, monkeypatch, caplog):
    from flliper.srt.constrained.xgrammar_backend import XGrammarGrammarBackend

    monkeypatch.setattr(XGrammarGrammarBackend, "is_support_token_filter", property(lambda self: False))
    w, params = words, FORMS["choice"][0]
    with caplog.at_level("INFO"):
        m = manager(w)
    assert [r for r in caplog.records if "ANSWER-GAP none" in r.getMessage()]
    assert allowed(w, behind_the_thinking(w, params, m=m)) == formats_own(w, params)


# -- drafts ------------------------------------------------------------------------------------------------------------


def masks_one_by_one(w, form, tokens):
    """tokens -> the mask behind each of them, from an automaton that never drafted and never went back."""
    g, out = grammar_of(w.manager, **form()), []
    for i in tokens:
        g.accept_token(i)
        out.append(row(w, g)[0])
    return out


def chain(n):
    return torch.tensor(list(range(1, n)) + [-1]), torch.full((n,), -1)


@pytest.mark.parametrize("library", [True, False])
@pytest.mark.parametrize("form", ["json_schema", "choice", "a forced call", "a strict tool nobody forces"])
def test_a_block_may_be_cut_anywhere_around_the_blank_line(words, form, library, monkeypatch):
    """The end of the thinking, the blank line and the format's first tokens in ONE block of drafts, in two, and in every other cut -- right drafts, and a wrong one at every place of the block. Every row up to
    the first draft its own mask refuses is the mask an automaton gives that took the same tokens one by one, by the library's walk as by ours, and the automaton stands where it stood."""
    monkeypatch.setattr(SU, "GRAMMAR_LIBRARY_WALK", library)
    w = words
    params, right, _ = {**FORMS, **FREE}[form]
    for lead in (w.blank, []):
        text = w.ids("ok\n") + [w.end] + lead + w.ids(right)[:12]
        truth = masks_one_by_one(w, params, text)
        end = text.index(w.end)
        routes = {}
        for at in range(len(text) - 1):                          # the block's anchor: the last token the model wrote
            g = grammar_of(w.manager, **params())
            for i in text[: at + 1]:
                g.accept_token(i)
            for wrong in [None] + list(range(1, WIDTH)):
                block = text[at: at + WIDTH]
                block += [w.stop] * (WIDTH - len(block))
                n = min(WIDTH, len(text) - at)                   # rows with a right anchor
                if wrong is not None:
                    if wrong >= n:
                        continue
                    block[wrong] = {w.blank[0]: w.stop}.get(block[wrong], w.blank[0])
                rows = torch.full((WIDTH, (w.rows + 31) // 32), -1, dtype=torch.int32)
                before = row(w, g)
                how = SU.walk_draft_tree(*chain(WIDTH), torch.tensor(block), g, rows, vocab_size=w.rows)
                routes.setdefault(at - end, how)
                for r in range(n if wrong is None else wrong):
                    assert torch.equal(rows[r], truth[at + r]), (w.which, form, lead, "anchor", at, "row", r, "wrong", wrong, how)
                assert torch.equal(row(w, g), before), "the walk moved the automaton"
        if library and form != "a strict tool nobody forces":    # the library's walk only where the whitespace cannot come any more
            waits = 0 if not lead else len(lead) - 1
            assert all(how == ("python" if at <= waits else "library") for at, how in routes.items()), routes
    st = SU.grammar_walk_stats()
    assert st["off"] is None and st["unequal"] == 0, st
    assert bool(st["library"]) == library and st["why"].get("reasoner_answer_gap" if library else "switch")


@pytest.mark.parametrize("form", ["json_schema", "a strict tool nobody forces"])
def test_drafts_that_are_taken_back_leave_nothing_behind(words, form):
    """Any run of tokens, and any part of it given back -- over the format's beginning, the blank line and the end of the thinking: the automaton is the one that took only what stayed. A copy goes its own way."""
    w = words
    params, right, _ = {**FORMS, **FREE}[form]
    rng = random.Random(5)
    for lead in (w.blank, []):
        text = w.ids("ok\n") + [w.end] + lead + w.ids(right)[:9]
        truth = [row(w, grammar_of(w.manager, **params()))[0]] + masks_one_by_one(w, params, text)
        g, at = grammar_of(w.manager, **params()), 0
        for step in range(150):
            n = rng.randint(0, len(text) - at)
            for i in text[at: at + n]:
                g.accept_token(i)
            at += n
            back = rng.randint(0, min(at, 12))
            g.rollback(back)
            at -= back
            assert torch.equal(row(w, g)[0], truth[at]), (w.which, lead, step, at)
        # all of it back, then the other way: the blank line where there was none, none where there was one
        g.rollback(at)
        other = w.ids("ok\n") + [w.end] + ([] if lead else w.blank) + w.ids(right)[:9]
        for i, mask in zip(other, masks_one_by_one(w, params, other)):
            g.accept_token(i)
            assert torch.equal(row(w, g)[0], mask)


def test_a_copy_keeps_its_place(words):
    w, (params, right, _) = words, FORMS["json_schema"]
    g = behind_the_thinking(w, params)
    g.accept_token(w.blank[0])
    c = g.copy()
    assert (c.gap_taken, c.tokens_after_end, c.answer_gap) == (1, 1, g.answer_gap)
    assert torch.equal(row(w, c), row(w, g)), "(the copy of an automaton begins anew; in front of the format that is where this one stands)"
    c.rollback(1)
    assert w.blank[0] in allowed(w, c) and (g.gap_taken, c.gap_taken) == (1, 0)


# -- the content -------------------------------------------------------------------------------------------------------


def split(w, answer, thinks=True, form=True, stream=None, by_ids=True, cumulative=True):
    """(reasoning, content) of an answer's tokens, whole or handed over in steps of ``stream`` tokens. ``form``: its request holds it to a format."""
    tok, asked = w.tok, {"regex": ".*"} if form else {}
    p = ReasoningParser(model_type="qwen3", stream_reasoning=True, force_reasoning=thinks, tokenizer=tok, request=NS(skip_special_tokens=False, **asked))
    counted = lambda n: min(n, answer.index(w.end) + 1) if w.end in answer else n  # noqa: E731  (the scheduler's counter)
    if stream is None:
        kw = dict(output_ids=answer, reasoning_tokens=counted(len(answer)), completion_tokens=len(answer)) if by_ids else {}
        a, b = p.parse_non_stream(tok.decode(answer), **kw)
        return a or "", b or ""
    out, seen, n = ["", ""], "", 0
    while n < len(answer):
        last, n = n, min(n + stream, len(answer))
        text = tok.decode(answer[:n])
        kw = dict(output_ids=answer[:n] if cumulative else answer[last:n], reasoning_tokens=counted(n), completion_tokens=n, cumulative_ids=cumulative) if by_ids else {}
        for i, piece in enumerate(p.parse_stream_chunk(text[len(seen):], **kw)):
            out[i] += piece or ""
        seen = text
    for i, piece in enumerate(p.parse_stream_end()):
        out[i] += piece or ""
    return tuple(out)


WAYS = [dict(by_ids=b, cumulative=c, stream=s) for b, c in ((True, True), (True, False), (False, True)) for s in (None, 1, 2, 3, 5, 99)]


@pytest.mark.parametrize("way", WAYS, ids=lambda w: "-".join(f"{k}={v}" for k, v in w.items()))
def test_the_content_begins_with_the_format(words, way):
    w, thoughts = words, words.ids(THOUGHTS) + [words.end]
    for right in (RIGHT, "no", CALL % "x", ""):
        for lead in (w.blank, []):
            assert split(w, thoughts + lead + w.ids(right), **way) == (THOUGHTS, right), (right, lead)
    # any other answer stays as the model wrote it, and so does what a format says itself: behind the template's blank line, and where the prompt wrote that
    free = w.blank + w.ids("It rains.")
    assert split(w, thoughts + free, form=False, **way) == (THOUGHTS, BLANK + "It rains.")
    assert split(w, thoughts + w.blank + free, **way) == (THOUGHTS, BLANK + "It rains.")
    assert split(w, free, thinks=False, **{**way, "by_ids": False}) == ("", BLANK + "It rains.")
    # a call in the middle of the thinking ends it without a marker
    call = w.ids(CALL % "x")
    assert split(w, w.ids(THOUGHTS) + call, **way) == (THOUGHTS, CALL % "x")
    # cut off by the length limit: in the thinking, behind its end, in the blank line
    assert split(w, w.ids(THOUGHTS), **way) == (THOUGHTS, "") and split(w, thoughts, **way) == (THOUGHTS, "") and split(w, thoughts + w.blank, **way) == (THOUGHTS, "")
    half = "" if way["by_ids"] or len(w.blank) == 1 else "\n"     # (one line break alone: only its token says that it is the template's)
    assert split(w, thoughts + w.blank[:1], **way) == (THOUGHTS, half)


def test_only_the_tokens_the_grammar_let_pass_are_taken_off(words):
    """A format that begins with line breaks of its own, written as other tokens than the template's: with the tokens at hand its characters stay."""
    w = words
    if w.which == "two tokens":
        pytest.skip("here one line break after the other is the template's blank line")
    thoughts, nl = w.ids(THOUGHTS) + [w.end], w.ids("\n")
    assert nl != w.blank
    for stream, cumulative in itertools.product((None, 1, 2, 99), (True, False)):
        assert split(w, thoughts + nl + nl + w.ids("no"), stream=stream, cumulative=cumulative) == (THOUGHTS, BLANK + "no")


# -- the three routes, over HTTP ---------------------------------------------------------------------------------------


class Engine:
    """Stands in for the tokenizer manager and everything behind it. The model wants to write its thoughts, the blank line and the right answer; every token goes through the request's own grammar, asked for
    as the scheduler asks. Where the mask forbids the blank line, the other answer follows -- a model that was put into a place it does not know."""

    def __init__(self, w, steps, incremental):
        self.w, self.steps = w, steps
        self.server_args = mock.Mock(
            enable_cache_report=False, tool_call_parser="qwen3_coder", reasoning_parser="qwen3", stream_response_default_include_usage=False, incremental_streaming_output=incremental,
            chat_template_default_kwargs=None, preferred_sampling_params=None, context_length=None, tokenizer_metrics_allowed_custom_labels=None, rank_role=None, weightless_kv_fastlane=False,
        )
        self.model_config = mock.Mock(is_multimodal=False, context_len=1 << 15, hf_config=mock.Mock(model_type="qwen3", architectures=["Qwen3ForCausalLM"]))
        self.model_config.get_default_sampling_params.return_value = {}
        self.tokenizer, self.processor, self.num_reserved_tokens = w.tok, None, 0
        self.request_logger = mock.Mock(log_requests=False)
        self.create_abort_task = mock.Mock(return_value=None)
        self.right = self.other = ""
        self.wrote = []

    def writes(self, obj):
        w, params = self.w, SamplingParams(**obj.sampling_params)
        params.normalize(w.tok)
        r = SB.Req("r", "", list(obj.input_ids or [1]), params)
        r.tokenizer, r.require_reasoning = None, obj.require_reasoning
        if w.manager.process_req_with_grammar(r):
            for _ in range(4000):
                if w.manager.get_ready_grammar_requests():
                    break
        assert r.to_finish is None, r.to_finish
        out = []

        def put(i):
            if r.grammar is not None:
                if i not in allowed(w, r.grammar):
                    return False
                r.grammar.accept_token(i)
            out.append(i)
            return True

        if obj.require_reasoning:
            for i in w.ids(THOUGHTS) + [w.end]:
                assert put(i)
        blank = all(put(i) for i in w.blank) if obj.require_reasoning else True
        for i in w.ids(self.right if blank else self.other):
            assert put(i), (w.tok.decode(out), w.tok.decode([i]))
        assert put(w.stop)
        return out

    async def generate_request(self, obj, raw_request=None):
        w, out = self.w, self.writes(obj)
        self.wrote.append(w.tok.decode(out))
        n = 0

        def text(k):
            while (t := w.tok.decode([i for i in out[:k] if i != w.stop], skip_special_tokens=obj.sampling_params.get("skip_special_tokens", True))).endswith("\ufffd"):
                k -= 1                                           # (as the detokenizer does: a character is not there before its last byte is)
            return t

        while n < len(out):
            last, n = n, (len(out) if not obj.stream else min(n + self.steps, len(out)))
            part = self.server_args.incremental_streaming_output and obj.stream
            thought = min(n, out.index(w.end) + 1) if w.end in out else 0
            yield {
                "index": 0, "text": text(n)[len(text(last)):] if part else text(n), "output_ids": out[last:n] if part else out[:n],
                "meta_info": {"id": "x", "prompt_tokens": 3, "completion_tokens": n, "cached_tokens": 0, "reasoning_tokens": thought if obj.require_reasoning else 0, "weight_version": None,
                              "finish_reason": {"type": "stop", "matched": w.stop} if n == len(out) else None},
            }


@pytest.fixture
def client(words, monkeypatch):
    from fastapi.testclient import TestClient

    from flliper.srt.entrypoints import http_server
    from flliper.srt.entrypoints.anthropic.serving import AnthropicServing
    from flliper.srt.entrypoints.openai.serving_chat import OpenAIServingChat
    from flliper.srt.entrypoints.openai.serving_responses import OpenAIServingResponses
    from flliper.srt.parser.template_detection import ReasoningToggleConfig

    template = NS(chat_template_name=None, jinja_template_content_format="string", completion_template_name=None, force_reasoning=False,
                  reasoning_config=ReasoningToggleConfig(toggle_param="enable_thinking", default_enabled=True))
    app, names = http_server.app, ("openai_serving_chat", "openai_serving_responses", "anthropic_serving")
    before = {n: getattr(app.state, n, None) for n in names}

    def start(steps, incremental):
        engine = Engine(words, steps, incremental)
        monkeypatch.setattr(http_server, "_global_state", NS(tokenizer_manager=engine, template_manager=template))
        app.state.openai_serving_chat = OpenAIServingChat(engine, template)
        app.state.openai_serving_responses = OpenAIServingResponses(engine, template)
        app.state.anthropic_serving = AnthropicServing(app.state.openai_serving_chat)
        return engine, TestClient(app)

    yield start
    for n, v in before.items():
        setattr(app.state, n, v)


def lines(text):
    return [json.loads(x[6:]) for x in text.splitlines() if x.startswith("data: ") and x[6:].strip() != "[DONE]"]


def chat(client, stream, **body):
    """(thoughts, content, [(tool, its arguments)]) of /v1/chat/completions"""
    r = client.post("/v1/chat/completions", json={"model": "m", "messages": [{"role": "user", "content": "Who?"}], "temperature": 0, "max_tokens": 900, "stream": stream, **body})
    assert r.status_code == 200, r.text
    if not stream:
        m = r.json()["choices"][0]["message"]
        return m.get("reasoning_content") or "", m["content"] or "", [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in m.get("tool_calls") or ()]
    thoughts, content, calls = "", "", {}
    for d in (x["choices"][0]["delta"] for x in lines(r.text) if x.get("choices")):
        thoughts, content = thoughts + (d.get("reasoning_content") or ""), content + (d.get("content") or "")
        for c in d.get("tool_calls") or ():
            have = calls.setdefault(c["index"], ["", ""])
            have[0] += c["function"].get("name") or ""
            have[1] += c["function"].get("arguments") or ""
    return thoughts, content, [(n, json.loads(a)) for n, a in calls.values()]


PERSON_IS = {"name": "Jonas Berger", "age": 77}
STEPS = [(False, 1, False), (True, 1, False), (True, 1, True), (True, 4, False), (True, 7, True)]


@pytest.mark.parametrize("stream,steps,incremental", STEPS)
def test_a_format_on_v1_chat_completions(words, client, stream, steps, incremental):
    engine, http = client(steps, incremental)
    asked = {
        "json_schema": {"response_format": {"type": "json_schema", "json_schema": {"name": "person", "schema": PERSON, "strict": True}}},
        "json_object": {"response_format": {"type": "json_object"}},
        "regex": FORMS["regex"][0](), "choice": FORMS["choice"][0](), "ebnf": FORMS["ebnf"][0](),
    }
    for form, body in asked.items():
        _, engine.right, engine.other = FORMS[form]
        assert chat(http, stream, **body) == (THOUGHTS, engine.right, []), form
        # with the thinking off the prompt holds the blank line: nothing of the answer is taken off
        assert chat(http, stream, chat_template_kwargs={"enable_thinking": False}, **body) == ("", engine.right, []), form
    engine.right = "It rains."                                    # an answer without a format: every character as the model wrote it
    assert chat(http, stream) == (THOUGHTS, BLANK + "It rains.", [])


@pytest.mark.parametrize("stream,steps,incremental", STEPS)
def test_a_forced_call_on_v1_chat_completions(words, client, stream, steps, incremental):
    engine, http = client(steps, incremental)
    engine.right, engine.other = CALL % "Jonas Berger", CALL % "text/plain"
    for strict in (False, True):
        for choice in ("required", {"type": "function", "function": {"name": "register"}}):
            got = chat(http, stream, tools=[tool(strict).model_dump()], tool_choice=choice)
            assert got == (THOUGHTS, "", [("register", PERSON_IS)]), (strict, choice)
    # nobody forces it: the text in front of the call is the model's, as it was
    engine.right = "It rains. " + CALL % "Jonas Berger"
    plain, strict = (chat(http, stream, tools=[tool(s).model_dump()], tool_choice="auto") for s in (False, True))
    assert plain == strict and plain[0] == THOUGHTS and plain[2] == [("register", PERSON_IS)] and plain[1].strip() == "It rains."


@pytest.mark.parametrize("stream,steps,incremental", STEPS)
def test_a_forced_call_on_v1_messages(words, client, stream, steps, incremental):
    engine, http = client(steps, incremental)
    engine.right, engine.other = CALL % "Jonas Berger", CALL % "text/plain"
    body = {"model": "m", "max_tokens": 900, "stream": stream, "messages": [{"role": "user", "content": "Who?"}], "thinking": {"type": "enabled", "budget_tokens": 1024},
            "tools": [{"name": "register", "description": "", "input_schema": PERSON}], "tool_choice": {"type": "tool", "name": "register"}}
    r = http.post("/v1/messages", json=body)
    assert r.status_code == 200, r.text
    if not stream:
        blocks = r.json()["content"]
        thoughts, text = ("".join(b.get(k, "") for b in blocks if b["type"] == k) for k in ("thinking", "text"))
        calls = [b["input"] for b in blocks if b["type"] == "tool_use"]
    else:
        deltas = [d["delta"] for d in lines(r.text) if d["type"] == "content_block_delta"]
        thoughts, text, args = ("".join(d.get(k, "") for d in deltas) for k in ("thinking", "text", "partial_json"))
        calls = [json.loads(args)]
    assert (thoughts, text, calls) == (THOUGHTS, "", [PERSON_IS])


@pytest.mark.parametrize("stream,steps,incremental", STEPS)
def test_a_forced_call_on_v1_responses(words, client, stream, steps, incremental):
    engine, http = client(steps, incremental)
    engine.right, engine.other = CALL % "Jonas Berger", CALL % "text/plain"
    body = {"model": "m", "max_output_tokens": 900, "stream": stream, "input": "Who?", "tools": [{"type": "function", "name": "register", "parameters": PERSON}], "tool_choice": "required"}
    r = http.post("/v1/responses", json=body)
    assert r.status_code == 200, r.text
    items = r.json()["output"] if not stream else [d["item"] for d in lines(r.text) if d.get("type") == "response.output_item.done"]
    assert [json.loads(i["arguments"]) for i in items if i["type"] == "function_call"] == [PERSON_IS]
    assert not [i for i in items if i["type"] == "message"], "no text beside the call"
