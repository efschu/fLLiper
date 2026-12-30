# SPDX-License-Identifier: Apache-2.0
"""qwen-uebertrag-1223: a long NEW piece of a conversation is encoded in parts at once (pdflip/front_tokens.line_parts), id for id what the whole encode gives.

On a small byte-level BPE behind the Qwen word pattern, trained here; with ``QWEN_TOK=<folder>`` on the model's own as well."""
from __future__ import annotations

import os
import random

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt.pdflip import front_tokens as ft  # noqa: E402
from flliper.srt.pdflip import group_seg_tokens as gs  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=30, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

BITS = ["def f(x):", "return", " ", "  ", "\t", "\n", "\n\n", "\r\n", "\r", ";", "...", "'s", "'LL", "12345", "0", "Ünïcödé", "e\u0301", "\u0301", "日本語", "한국", "🙂", "🙂\u200d", "\u00a0", "\u2028", "\x0b", "<think>", "</tool_call>",
        "{\"k\": [1, 2]}", "#", "a", "Z", "—", "\ufeff", "\u200b", " \n", "\n ", "x\n", "?!\n", ")\r\n\r\n", "_", "\\n"]


def tiny(pattern=None, normalizer=True, extra=()):
    from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    t = Tokenizer(models.BPE())
    if normalizer:
        t.normalizer = normalizers.NFC() if normalizer is True else normalizer
    t.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(pattern or ft._WORDS_END_AT_LINES), behavior="isolated"), pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    t.decoder = decoders.ByteLevel()
    z = random.Random(1)
    texts = ["".join(z.choice(BITS) for _ in range(400)) for _ in range(60)] + [open(ft.__file__, encoding="utf-8").read()]
    t.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=900, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), special_tokens=[]))
    t.add_special_tokens([AddedToken(c, special=True, normalized=False) for c in ("<|im_start|>", "<|im_end|>")])
    t.add_tokens([AddedToken(c, special=False, normalized=False) for c in ("<think>", "</tool_call>") + tuple(extra)])
    return PreTrainedTokenizerFast(tokenizer_object=t)


def tokenizers():
    yield pytest.param(tiny, id="small")
    if os.path.isdir(os.environ.get("QWEN_TOK", "")):
        def real():
            from transformers import AutoTokenizer

            return AutoTokenizer.from_pretrained(os.environ["QWEN_TOK"])
        yield pytest.param(real, id="the-models-own")


def text(z, n):
    return "".join(z.choice(BITS) for _ in range(n))


@pytest.mark.parametrize("make", list(tokenizers()))
def test_parts_give_the_whole_encodes_ids(make):
    tok, z = make(), random.Random(7)
    assert ft.parts_sound(tok) == (True, "in up to 8 parts at once")
    enc, cut = ft.SegmentEncoder(tok), 0
    for i in range(150):
        s = text(z, z.randrange(10, 900))
        parts = ft.line_parts(s, 8, 40)                                                           # many cuts in a short text
        assert "".join(parts) == s and len(parts) <= 8
        cut += len(parts) - 1
        assert [x for p in tok(parts, return_attention_mask=False)["input_ids"] for x in p] == list(tok.encode(s)), repr(s[:80])
        assert [x for p in parts for x in enc._ids_of(p, {})] == list(tok.encode(s)), repr(s[:80])
    assert cut > 300
    long = text(z, 40000)
    assert len(ft.line_parts(long)) == 8 and list(enc._encode_new(long, {})) == list(enc._encode_new(long, {"add_special_tokens": False})) == list(tok.encode(long))
    whole = "<|im_start|>user\n" + long + "<|im_end|>\n<|im_start|>assistant\n"
    assert enc.encode(whole) == list(tok.encode(whole)) and enc.encode(whole) == list(tok.encode(whole)) and enc.last_encoded == 0


def test_a_cut_anywhere_else_would_show():
    tok, z = tiny(), random.Random(7)

    def anywhere(s):
        n = len(s) // 3
        a = s.index("\n", n) + 1
        return [s[:a], s[a:]]

    wrong = 0
    for i in range(80):
        s = text(z, 300)
        parts = anywhere(s)
        wrong += [x for p in tok(parts, return_attention_mask=False)["input_ids"] for x in p] != list(tok.encode(s))
    assert wrong > 0                                                                              # behind a line end, but in front of white space: "\n" + " \n" is one word


def test_who_is_not_cut():
    assert ft.line_parts("a\n" * 100) == ["a\n" * 100] and ft.line_parts("x" * 100000) == ["x" * 100000]
    assert ft.line_parts("\n" * 100000) == ["\n" * 100000]
    for tok, why in ((tiny(pattern=r"\s+|\S+"), "another word pattern"), (tiny(extra=("a\nb",)), "reaches over a line end")):
        ok, said = ft.parts_sound(tok)
        assert not ok and why in said, said
        s = "line of text\n" * 5000
        assert list(ft.SegmentEncoder(tok)._encode_new(s, {})) == list(tok.encode(s))
    from tokenizers import normalizers

    assert ft.parts_sound(tiny(normalizer=normalizers.NFKC()))[0] is False and ft.parts_sound(object())[0] is False


def test_a_failure_goes_back_to_the_whole(monkeypatch):
    tok = tiny()
    enc = ft.SegmentEncoder(tok)

    class Broken:
        def __getattr__(self, n):
            return getattr(tok, n)

        def __call__(self, *a, **k):
            raise RuntimeError("no batch")

    enc.tok, enc._quick = Broken(), None
    s = "line of text\n" * 5000
    assert list(enc._encode_new(s, {})) == list(tok.encode(s)) and enc.parts_ok is False and "no batch" in enc.parts_why


def test_the_load_check_says_so(caplog):
    caplog.set_level("INFO")
    g = gs.for_tokenizer(tiny())
    assert g.seg.parts_ok and g.enc_ok and "long_pieces=1 (in up to 8 parts at once)" in caplog.text


def test_an_indented_text_is_cut_too():
    """qwen-1224: only a line that begins at the margin was cut in front of -- a class of 10 000 lines stayed one part."""
    tok = tiny()
    s = "class A:\n" + "".join(f"    def f{i}(self):\n        return {i}\n\n" for i in range(6000))
    parts = ft.line_parts(s)
    assert len(parts) == 8 and max(map(len, parts)) < 1.2 * min(map(len, parts)) and "".join(parts) == s
    assert any(p.startswith("    ") for p in parts)
    assert list(ft.SegmentEncoder(tok)._encode_new(s, {})) == list(tok.encode(s))


def test_the_parts_run_beside_each_other_whatever_the_library_is_told(monkeypatch):
    """start 15c: TOKENIZERS_PARALLELISM=false (the tokenizer manager of a model with images) made them wait for each other. MUTANT (as it was, one behind the other): the barrier breaks."""
    import threading

    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    tok = tiny()
    enc = ft.SegmentEncoder(tok)
    s = "line of text\n" * 20000
    n, real = len(ft.line_parts(s)), enc._ids_of
    assert n == 8
    here = threading.Barrier(n, timeout=20)
    monkeypatch.setattr(enc, "_ids_of", lambda p, kw: (here.wait(), real(p, kw))[1])
    assert list(enc._encode_new(s, {})) == list(tok.encode(s)) and enc.parts_ok
    short = threading.Barrier(2, timeout=0.2)
    monkeypatch.setattr(enc, "_ids_of", lambda p, kw: (short.wait(), real(p, kw))[1])
    assert list(enc._encode_new("one line\n", {})) == list(tok.encode("one line\n")) and not enc.parts_ok       # a short piece takes no worker (nobody else came to the barrier)


@pytest.mark.parametrize("how", ["the start's environment", "the switch file of the running server"])
def test_switched_off_the_library_gets_one_batch_as_before_and_the_ids_are_the_same(monkeypatch, tmp_path, how):
    """qwen-1224 (every group has a switch of its own), FLLIPER_FORMHP_FRONT_QUICK. MUTANT (a switch nobody reads): our threads take the parts, ``ours`` counts them."""
    from flliper.srt import formhp_fast_intake as fi
    from flliper.srt import formhp_pf2b_switches as sw

    fi.reset_for_tests()
    f = tmp_path / "s.json"
    monkeypatch.setenv(sw.FILE_ENV, str(f))
    monkeypatch.setattr(fi, "LOOK_S", 0.0)
    monkeypatch.delenv(fi.QUICK, raising=False)
    tok = tiny()
    enc = ft.SegmentEncoder(tok)
    s, ours, batches, real, call = "line of text\n" * 20000, [], [], enc._ids_of, type(tok).__call__
    monkeypatch.setattr(enc, "_ids_of", lambda p, kw: (ours.append(1), real(p, kw))[1])
    monkeypatch.setattr(type(tok), "__call__", lambda self, t, **kw: (batches.append(len(t)), call(self, t, **kw))[1])
    whole = list(tok.encode(s))
    assert list(enc._encode_new(s, {})) == whole and len(ours) == 8 and batches == []
    if how.startswith("the start"):
        monkeypatch.setenv(fi.QUICK, "0")
    else:
        f.write_text('{"%s": "0"}' % fi.QUICK)
    ours.clear()
    assert list(enc._encode_new(s, {})) == whole and ours == [] and batches == [8] and enc.parts_ok
    assert list(enc._encode_new("one line\n", {})) == list(tok.encode("one line\n")) and ours == []
    monkeypatch.delenv(fi.QUICK, raising=False)
    f.unlink(missing_ok=True)
    assert list(enc._encode_new(s, {})) == whole and len(ours) == 8                               # and back
    fi.reset_for_tests()
    assert fi.QUICK in sw.NAMES


def test_what_another_caller_left_in_the_tokenizer_cuts_nothing_off():
    tok = tiny()
    enc = ft.SegmentEncoder(tok)
    s = "line of text\n" * 5000
    whole = list(tok.encode(s))
    tok(["line of text " * 50], truncation=True, max_length=7)
    assert tok.backend_tokenizer.truncation is not None                                           # it stays there until the next call through the library's front door
    assert list(enc._encode_new(s, {})) == whole and list(enc._encode_new("a b\n", {})) == list(tok.encode("a b\n"))
