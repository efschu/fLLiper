# SPDX-License-Identifier: Apache-2.0
"""ds41-1229: DeepSeek-V4.1's conversations are encoded message by message, each piece kept by its content (``front_tokens.MESSAGE_STARTS``, ``group_seg_tokens``).

The tokenizer is one of the same build, made here: byte-level BPE behind the same steps, no normalizer, the message starts ADDED tokens that are not special ones. With ``FLLIPER_TEST_DS41_TOKENIZER`` = the
checkpoint's folder (tokenizer.json, tokenizer_config.json, chat_template.jinja) the same tests run on the real one and its own template, too.

  * EXACT: ids, decoded text and the tokenizer manager's ids are the whole call's, over made-up conversations with tools, results, thoughts, images, umlauts, emojis and joined signs on both sides of every cut, and
    with texts that look like the template's own tokens; after an old message has changed; with other tools or another way of thinking;
  * COST: the next turn encodes its new messages and nothing else;
  * BOUNDS: tokens and pieces, the oldest goes first, the ids stay exact;
  * WHO KEEPS THE WHOLE CALL: a tokenizer with a normalizer, one with an added token across a cut, one without these tokens, the switch; Qwen's family keeps its own cut;
  * no word of a conversation in the log."""
from __future__ import annotations

import json
import logging
import os
import random

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

tokenizers = pytest.importorskip("tokenizers")
transformers = pytest.importorskip("transformers")

from flliper.srt.pdflip import front_tokens as FT  # noqa: E402
from flliper.srt.pdflip import group_seg_tokens as G  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="stage-a-test-cpu")

U, A, BOS, EOS, IMAGE = "<｜User｜>", "<｜Assistant｜>", "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜deepseek_image｜>"
SWITCH = "FLLIPER_DS41_CHAT_PIECES"
REAL = os.environ.get("FLLIPER_TEST_DS41_TOKENIZER", "")
HAVE = all(os.path.isfile(os.path.join(REAL, n)) for n in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")) if REAL else False
#: what stands right beside a cut
EDGES = ["", " ", "\n", "\r\n", "  \t", "\u200b", "🙂", "👍🏽", "👨‍👩‍👧", "ä", "Ü", "ß", "e\u0301", "日本", "\u202e", "<", "<｜", "｜>", "<｜User", "User｜>", U, A, EOS, BOS, IMAGE, "<think>", "</think>", "｜DSML｜",
         "<tool_result>", "12345", "'s", "—", "<|im_start|>", "\x00"]
WORDS = ("def lies(pfad): return open(pfad).read()  # Größe prüfen\n\n    für jede Zeile: naïve Café-Straße 2026 -> {\"k\": [1, 2, 3.5]} ; It's n't 🙂 日本語 "
         "The scheduler sends a request; the answer comes back.\tTabs   and   spaces\r\n") * 6


def small(normalizer=None, extra=(), first=(), special_starts=False, starts=(U, A), im_start=False, normalized=None):
    """A tokenizer built as DeepSeek-V4.1's is: words by patterns, byte-level BPE, added tokens of both kinds."""
    from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers

    t = Tokenizer(models.BPE())
    t.normalizer = normalizer if normalizer is not None else normalizers.Sequence([])
    t.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(r"\p{N}{1,3}"), "isolated"),
        pre_tokenizers.Split(Regex("[一-龥぀-ゟ゠-ヿ]+"), "isolated"),
        pre_tokenizers.Split(Regex(r"[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"), "isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    t.decoder, t.post_processor = decoders.ByteLevel(), processors.ByteLevel(trim_offsets=False)
    t.train_from_iterator([WORDS], trainers.BpeTrainer(vocab_size=700, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    t.add_special_tokens([AddedToken(x, special=True, normalized=False) for x in (BOS, EOS, IMAGE, *(("<|im_start|>", "<|im_end|>") if im_start else ()))])
    make = t.add_special_tokens if special_starts else t.add_tokens
    make([AddedToken(x, special=special_starts, normalized=not special_starts if normalized is None else normalized) for x in starts])
    t.add_tokens([AddedToken(x, special=False, normalized=True) for x in ("<think>", "</think>", "｜DSML｜", *extra)])
    t.add_tokens([AddedToken(x, special=False, normalized=False) for x in first])
    return transformers.PreTrainedTokenizerFast(tokenizer_object=t, bos_token=BOS, eos_token=EOS, clean_up_tokenization_spaces=False)


def render(ms, tools=None, thinking=True, **_kw):
    """The shape of the checkpoint's template: what ends a message and what begins one."""
    out = BOS + "".join(m["content"] for m in ms if m["role"] == "system")
    if tools:
        out += "\n\n## Tools\n" + "\n".join(json.dumps(x, ensure_ascii=False) for x in tools)
    for m in ms:
        if m["role"] == "user":
            out += U + m["content"]
        elif m["role"] == "tool":
            out += U + "<tool_result>" + m["content"] + "</tool_result>"
        elif m["role"] == "assistant":
            calls = "".join(f'\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="{c["function"]["name"]}">{json.dumps(c["function"]["arguments"], ensure_ascii=False)}</｜DSML｜ invoke>' for c in m.get("tool_calls") or ())
            out += A + "<think>" + (m.get("reasoning_content") or "") + "</think>" + m["content"] + calls + EOS
    return out + A + ("<think>" if thinking else "</think>")


class Family:
    def __init__(self, tok, text, real=False):
        self.tok, self.text, self.real, self.g = tok, text, real, G.GroupSegTokens(tok)


@pytest.fixture(scope="module", params=["small", pytest.param("real", marks=pytest.mark.skipif(not HAVE, reason="FLLIPER_TEST_DS41_TOKENIZER names no folder with the checkpoint's tokenizer"))])
def family(request):
    if request.param == "small":
        return Family(small(), render)
    tok = transformers.AutoTokenizer.from_pretrained(REAL)

    def text(ms, tools=None, thinking=True):
        """The checkpoint's template takes an image as a block of its own and refuses its token in a text."""
        def blocks(c):
            parts = [x for p in c.split(IMAGE) for x in ({"type": "image"}, {"type": "text", "text": p})][1:]
            return parts if len(parts) > 1 else c

        ms = [dict(m, content=blocks(m["content"]) if m["role"] == "user" else m["content"].replace(IMAGE, "")) for m in ms]
        for m in ms:
            if m.get("reasoning_content"):
                m["reasoning_content"] = m["reasoning_content"].replace(IMAGE, "")
            if m.get("tool_calls"):
                m["tool_calls"] = [dict(c, function=dict(c["function"], arguments={k: v.replace(IMAGE, "") for k, v in c["function"]["arguments"].items()})) for c in m["tool_calls"]]
        return tok.apply_chat_template(ms, tokenize=False, add_generation_prompt=True, tools=tools, return_dict=False, thinking=thinking)

    return Family(tok, text, real=True)


TOOLS = [{"type": "function", "function": {"name": "read_file", "description": f"Liest {U} eine Datei 🙂", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]


def talk(r, turns):
    def some(n):
        a = r.randrange(max(1, len(WORDS) - n))
        return r.choice(EDGES) + WORDS[a: a + n] + r.choice(EDGES)

    ms = [{"role": "system", "content": some(40)}]
    for i in range(turns):
        ms += [{"role": "user", "content": some(r.choice([0, 9, 120])) + r.choice(["", IMAGE, IMAGE + " was ist das?"])},
               {"role": "assistant", "content": r.choice(["", some(20)]), "reasoning_content": some(60),
                "tool_calls": [{"id": str(i), "type": "function", "function": {"name": "read_file", "arguments": {"path": some(5)}}}]},
               {"role": "tool", "tool_call_id": str(i), "content": some(r.choice([3, 300]))},
               {"role": "assistant", "content": some(80), "reasoning_content": some(10)}]
    return ms + [{"role": "user", "content": some(30)}]


def same(f, text):
    ids = f.g.encode(text)
    assert ids == f.tok.encode(text) and f.g.encode_call(text) == list(f.tok([text])["input_ids"][0]) and f.g.decode(ids) == f.tok.decode(ids)
    return ids


def test_every_conversation_gets_the_whole_calls_ids(family):
    assert family.g.seg.markers == (U, A) and family.g.enc_ok and family.g.dec_ok and family.g.call_ok, (family.g.enc_why, family.g.dec_why, family.g.call_why)
    r, n = random.Random(7), 0
    for i in range(60):
        n += len(same(family, family.text(talk(r, r.choice([1, 2, 4])), tools=TOOLS if i % 3 else None, thinking=bool(i % 2))))
    assert n > 10_000 and family.g.fallbacks == 0


def test_every_edge_on_both_sides_of_every_cut(family):
    for x in EDGES:
        for y in EDGES:
            same(family, BOS + x + U + y + x + A + y + "<think>" + x + "</think>" + y + EOS + U + x + A)


def test_the_next_turn_encodes_its_new_messages_only(family):
    f = Family(family.tok, family.text)
    r = random.Random(3)
    ms = talk(r, 6)
    before = f.text(ms, tools=TOOLS)
    same(f, before)
    new = [{"role": "assistant", "content": "ok", "reasoning_content": "gut"}, {"role": "tool", "tool_call_id": "x", "content": WORDS[:200]}]
    after = f.text(ms + new, tools=TOOLS)
    head = os.path.commonprefix([before, after])
    ids = f.g.encode(after)
    assert ids == f.tok.encode(after) and len(head) > 0.8 * len(before)
    new_ids = len(f.tok.encode(after[head.rindex(A):]))                      # the answer that stands now where the prompt ended, and what followed
    assert f.g.seg.last_encoded <= new_ids and f.g.seg.last_reused == len(ids) - f.g.seg.last_encoded and f.g.seg.last_reused > 0.5 * len(ids)
    assert f.g.decode(ids) == f.tok.decode(ids) and f.g.last_dec_decoded <= new_ids and f.g.last_dec_reused == len(ids) - f.g.last_dec_decoded      # (and back into text)


def test_an_old_message_that_changed_is_read_anew(family):
    f = Family(family.tok, family.text)
    ms = talk(random.Random(5), 5)
    same(f, f.text(ms, tools=TOOLS))
    for at, sign in ((1, "ä"), (4, "🙂"), (7, "\n")):
        other = [dict(m) for m in ms]
        other[at]["content"] = other[at]["content"] + sign
        ids = f.g.encode(f.text(other, tools=TOOLS))
        assert ids == f.tok.encode(f.text(other, tools=TOOLS)) and 0 < f.g.seg.last_encoded < 0.5 * len(ids)
    for kw in (dict(tools=None), dict(tools=TOOLS + TOOLS), dict(tools=TOOLS, thinking=False)):      # the tools and the way of thinking stand in the text: other text, other pieces
        text = f.text(ms, **kw)
        assert f.g.encode(text) == f.tok.encode(text)


def test_two_histories_one_answer(family):
    r = random.Random(11)
    ms = talk(r, 3)
    a, b = Family(family.tok, family.text), Family(family.tok, family.text)
    for _ in range(5):
        a.g.encode(a.text(talk(r, 2), tools=TOOLS))
    assert a.g.encode(a.text(ms)) == b.g.encode(b.text(ms)) == family.tok.encode(family.text(ms))


def test_the_store_is_bounded_and_the_oldest_goes_first(family):
    g = G.GroupSegTokens(family.tok, enc_cap=400, cap_entries=6)
    r = random.Random(13)
    for _ in range(30):
        text = family.text(talk(r, 2))
        assert g.encode(text) == family.tok.encode(text)
        assert len(g.seg.cache) <= 6 and (g.seg.cached_tokens <= 400 or len(g.seg.cache) == 1) and g.seg.cached_tokens == sum(len(v) for v in g.seg.cache.values())
    g = G.GroupSegTokens(family.tok, cap_entries=3)
    pieces = [f"{U}{i}" for i in range(5)]
    for p in pieces:
        g.encode(p)
    g.encode(pieces[3])
    assert g.seg.last_encoded == 0 and len(g.seg.cache) == 3
    g.encode(pieces[0])
    assert g.seg.last_encoded > 0


def test_a_text_without_a_message_is_the_whole_call(family):
    same(family, WORDS), same(family, "")
    assert family.g.seg.split(WORDS) == [WORDS] and family.g.seg.split("") == []


def test_no_word_of_a_conversation_in_the_log(family, caplog):
    f = Family(family.tok, family.text)
    f.g.seg.encode = None                                                    # (a failing cut is named, too)
    with caplog.at_level(logging.DEBUG):
        text = family.text([{"role": "system", "content": "s"}, {"role": "user", "content": "GEHEIMNIS 4711"}])
        assert f.g.encode(text) == family.tok.encode(text) and f.g.fallbacks == 1
        G._REG.clear()
        assert G.seg_encode(family.tok, text) == family.tok.encode(text)
    said = "\n".join(r.getMessage() for r in caplog.records)
    assert "FALLBACK" in said and "armed encode=1" in said and "GEHEIMNIS" not in said and "4711" not in said


# -- who keeps the whole call ------------------------------------------------------------------------------------------------------------------------------
def _whole(tok, why):
    g = G.GroupSegTokens(tok)
    text = render(talk(random.Random(1), 2))
    assert not g.enc_ok and why in g.enc_why, g.enc_why
    assert g.encode(text) == tok.encode(text) and g.decode(tok.encode(text)) == tok.decode(tok.encode(text)) and not g.seg.cache


def test_a_tokenizer_that_rewrites_the_text_keeps_the_whole_call():
    from tokenizers import normalizers

    assert FT.reads_the_raw_text(small()) and not FT.reads_the_raw_text(small(normalizer=normalizers.NFC())) and not FT.reads_the_raw_text(object())
    G_ = G.GroupSegTokens(small(normalizer=normalizers.NFC()))
    assert not G_.enc_ok                                                     # no row fits: its message starts are looked for in the rewritten text
    text = U + "e\u0301" + A
    assert G_.encode(text) == G_.tok.encode(text)
    _whole(small(normalizer=normalizers.NFC(), special_starts=True, normalized=True), "is normalized")      # a special one that is looked for in the rewritten text
    assert G.GroupSegTokens(small(normalizer=normalizers.NFC(), special_starts=True)).enc_ok                # ... and one that is looked for in the text itself


def test_an_added_token_across_a_cut_keeps_the_whole_call():
    _whole(small(extra=("ende<｜User",)), "overlaps")
    _whole(small(extra=("x" + A,)), "overlaps")


@pytest.mark.parametrize("token,behind,why", [("｜User", "", "is not one token"), ("User", "", "is not one token"), ("｜>x", "x", "begins inside it"), ("User｜>ab", "ab", "begins inside it")])
def test_a_token_that_is_looked_for_first_and_begins_inside_a_cut_keeps_the_whole_call(token, behind, why):
    tok = small(first=(token,))
    assert U not in tok.convert_ids_to_tokens(tok.encode("a" + U + behind)) and token in tok.convert_ids_to_tokens(tok.encode("a" + U + behind))      # it does take the message start apart
    _whole(tok, why)
    for tok in (small(extra=(token,)), small(first=(token,), special_starts=True)):      # looked for together with the message start, in the second pass or the first: that one begins further left
        g, text = G.GroupSegTokens(tok), "a" + U + behind + A + token + U
        assert g.enc_ok and g.encode(text) == tok.encode(text)


def test_a_tokenizer_without_these_tokens_keeps_the_whole_call():
    _whole(small(starts=(U,)), "is not one token")                           # one of the two alone is no row


def test_the_switch(monkeypatch):
    tok = small()
    monkeypatch.setenv(SWITCH, "0")
    _whole(tok, "is not one token")
    monkeypatch.setenv(SWITCH, "1")
    assert G.GroupSegTokens(tok).enc_ok


def test_special_message_starts_are_as_good():
    g = G.GroupSegTokens(small(special_starts=True))
    assert g.enc_ok and g.seg.markers == (U, A)


def test_qwens_family_keeps_its_own_cut():
    tok = small(im_start=True)
    g = G.GroupSegTokens(tok)
    assert g.enc_ok and g.seg.markers == ("<|im_start|>",) and g.seg.split(f"a{U}b<|im_start|>c") == [f"a{U}b", "<|im_start|>c"]
    assert g.marker_id == tok.convert_tokens_to_ids("<|im_start|>") and g.marker_ids == (g.marker_id,) and g.texts == list(G.CHECK_TEXTS)
    assert FT.SegmentEncoder(tok).markers == ("<|im_start|>",) == FT.MESSAGE_STARTS[0][0] and FT.MESSAGE_STARTS[0][1] is None


def test_a_load_check_that_fails_keeps_the_whole_call(monkeypatch):
    tok = small()
    split = FT.SegmentEncoder.split
    monkeypatch.setattr(FT.SegmentEncoder, "split", lambda self, t: [x[:-1] for x in split(self, t)])
    g = G.GroupSegTokens(tok)
    assert not g.enc_ok and "differs on a check text" in g.enc_why and not g.dec_ok and not g.call_ok
