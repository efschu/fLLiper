"""nemochonk-1222 (v100): utils/hf_transformers/mistral_encode_memo -- a chat turn takes the ids of the texts it already had from a memo.

The whole claim is "token for token the full path". Checked on the REAL mistral_common tokenizer (the small tekken file and, where it lies, the checkpoint's) through the
wrapper every endpoint calls (``patch_mistral_common_tokenizer``'s ``apply_chat_template``), turn by turn of growing conversations, against a second tokenizer of
the same files WITHOUT a memo:

  * a coding agent's conversation: tool schemas, tool calls, tool results with code blocks and JSON, umlauts, emoji, images, several text parts, a reasoning turn;
  * another date in the system prompt every turn; an old message edited; an old turn removed; the conversation compacted to a summary;
  * the memo is really used (the history's tokens come from it) and stays within its bytes, the least recently used out first, the answers still equal;
  * what callers do to a returned list never reaches the memo; short texts, bos / eos, a refused text take the full path; errors are not kept;
  * MUTANTS: a memo that cuts a text in the middle, one that knows a text by its head -- both give other ids on these conversations.

Needs mistral_common >= 2; the command is in the head of test/registered/unit/constrained/test_mistral_structured_1219.py."""
import copy
import os
import sys
import tempfile
import threading
import unittest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from flliper.test.test_utils import CustomTestCase  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "constrained"))

from flliper.srt.utils.hf_transformers.mistral_encode_memo import EncodeMemo, install  # noqa: E402

try:
    import mistral_common

    _OK = int(str(mistral_common.__version__).split(".")[0]) >= 2
except Exception:  # noqa: BLE001
    _OK = False

CODE = ("```python\ndef größe(x):\n    \"\"\"Fläche in m² -- 100 % geprüft\"\"\"\n    return {\"wert\": x * 2.5e-3, 'einheit': \"m²\"}  # ← hier\n```\n\n\n"
        "\tif (a<b && c>=d) { printf(\"%5.2f\\n\", a[i]->b); }\r\n") * 6
DEUTSCH = "Die Prüfung läuft über alle Schichten; übermäßige Sprünge fallen auf. Straße, Öl, Ähre – „so“, sagte er … 12 345,67 €  \n" * 8
TOOLS = [{"type": "function", "function": {"name": "read_file", "description": "Liest eine Datei " + "und gibt sie zeilenweise zurück. " * 12,
                                            "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["path"]}}}]


def system(day):
    return {"role": "system", "content": f"Du bist ein Agent in einem Repository. Heute ist der {day}. " + "Lies Dateien, bevor du sie änderst. " * 20}


def turn(i):
    cid = f"call{i:05d}"
    out = [{"role": "user", "content": f"Aufgabe {i}: " + DEUTSCH[i:] + CODE},
           {"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function", "function": {
               "name": "read_file", "arguments": '{"path": "/src/größe_%d.py", "limit": %d, "note": "%s"}' % (i, 100 + i, "x" * 300)}}]},
           {"role": "tool", "tool_call_id": cid, "content": f"{i}\t" + CODE * 2 + '{"rows": [1, 2, 3], "ok": true, "pfad": "C:\\\\tmp\\\\ä"}' + "  \n" * i},
           {"role": "assistant", "content": f"Ergebnis {i}: " + DEUTSCH[: 400 + 7 * i] + "🙂 fertig."}]
    if i % 3 == 1:
        out[0]["content"] = [{"type": "text", "text": out[0]["content"]}, {"type": "text", "text": "Zweiter Teil. " + DEUTSCH}]
    if i % 4 == 2:
        out[3]["reasoning_content"] = "Erst lesen, dann ändern. " * 20
    return out


def conversations():
    """(what, messages) in the order a client would send them: a growing history, then what clients do to one."""
    hist = []
    for i in range(6):
        t = turn(i)
        for k in range(1, 5):
            if t[k - 1]["role"] in ("user", "tool"):
                yield f"turn {i}.{k}", [system(f"{10 + i}. Dezember, {k} Uhr")] + hist + t[:k]
        hist += t
    ask = {"role": "user", "content": "Und jetzt? " + DEUTSCH}
    edited = copy.deepcopy(hist)
    edited[2]["content"] = edited[2]["content"].replace("wert", "Wert", 1)
    yield "an old tool result edited", [system("16.")] + edited + [ask]
    yield "one character less in an old message", [system("16.")] + [dict(hist[0], content=hist[0]["content"][:-1])] + hist[1:] + [ask]
    yield "an old turn removed", [system("16.")] + hist[:4] + hist[8:] + [ask]
    yield "compacted to a summary", [system("16."), {"role": "user", "content": "Zusammenfassung bisher: " + DEUTSCH * 3}, hist[-1], ask]
    yield "back to the full history", [system("16.")] + hist + [ask]


@unittest.skipUnless(_OK, "NOT RUN: needs mistral_common >= 2 (the command is in test_mistral_structured_1219.py's head); a skipped run proves nothing")
class TestEncodeMemo(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from test_mistral_structured_1219 import REAL_DIRS, load, write_small_tekken

        cls._tmp = tempfile.TemporaryDirectory()
        dirs = {"small": write_small_tekken(cls._tmp.name)}
        for d in REAL_DIRS:
            if d and os.path.isfile(os.path.join(d, "tekken.json")):
                dirs["real"] = d
                break
        before = os.environ.get("FLLIPER_ML5_ENCODE_MEMO_MIB")
        try:
            os.environ.pop("FLLIPER_ML5_ENCODE_MEMO_MIB", None)
            cls.memo = {k: load(d) for k, d in dirs.items()}
            os.environ["FLLIPER_ML5_ENCODE_MEMO_MIB"] = "0"
            cls.full = {k: load(d) for k, d in dirs.items()}
        finally:
            os.environ.pop("FLLIPER_ML5_ENCODE_MEMO_MIB", None)
            if before is not None:
                os.environ["FLLIPER_ML5_ENCODE_MEMO_MIB"] = before

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    @staticmethod
    def inner(tok):
        return tok.tokenizer.instruct_tokenizer.tokenizer

    @staticmethod
    def ids(tok, messages):
        out = tok.apply_chat_template(copy.deepcopy(messages), tokenize=True, tools=TOOLS, return_dict=False, reasoning_effort="low")
        return [int(t) for t in (out[0] if out and isinstance(out[0], (list, tuple)) else out)]

    def test_every_turn_is_token_for_token_the_full_path(self):
        for name in self.memo:
            m = self.inner(self.memo[name])._flliper_encode_memo
            self.assertIsNone(getattr(self.inner(self.full[name]), "_flliper_encode_memo", None))
            for what, msgs in conversations():
                with self.subTest(tokenizer=name, conversation=what):
                    before = dict(m.stats)
                    got, want = self.ids(self.memo[name], msgs), self.ids(self.full[name], msgs)
                    self.assertEqual(got, want)
                    if what == "back to the full history":
                        self.assertEqual(m.stats["misses"], before["misses"], "every long text of it was known")
                        self.assertGreater(m.stats["hit_tokens"] - before["hit_tokens"], 0.7 * len(want))
            self.assertLessEqual(m.bytes, m.limit)

    def test_images_among_the_texts(self):
        from flliper.srt.utils.hf_transformers.mistral_utils import standin_image_url

        img = {"type": "image_url", "image_url": {"url": standin_image_url()}}
        for name in self.memo:
            if self.memo[name].tokenizer.instruct_tokenizer.image_encoder is None:
                continue
            msgs = [system("1."), {"role": "user", "content": [{"type": "text", "text": DEUTSCH}, img]}, {"role": "assistant", "content": "Ein Bild. " + DEUTSCH},
                    {"role": "user", "content": [img, {"type": "text", "text": CODE}, img]}]
            for k in (2, 4, 4):
                self.assertEqual(self.ids(self.memo[name], msgs[:k]), self.ids(self.full[name], msgs[:k]), name)

    def test_a_small_memo_forgets_the_oldest_first_and_stays_right(self):
        for name in self.full:
            full = self.inner(self.full[name]).encode
            m = EncodeMemo(full, 60_000)
            texts = [f"{i} " + DEUTSCH for i in range(40)]
            for t in texts + texts[-3:] + texts[:2]:
                self.assertEqual(m(t, False, False), full(t, False, False))
                self.assertLessEqual(m.bytes, m.limit)
            self.assertGreater(m.stats["evicted"], 0)
            self.assertEqual(m.stats["hits"], 3, "the last ones were still there, the first ones gone")
            self.assertEqual(m.bytes, sum(m.cost(s, a) for s, a in m._d.items()))
            self.assertEqual(m("y" * 40_000, False, False), full("y" * 40_000, False, False))
            self.assertNotIn("y" * 40_000, m._d, "a text that alone fills a quarter is not kept")

    def test_mutants_give_other_ids(self):
        class Halves(EncodeMemo):
            """MUTANT: the text cut in the middle, the halves kept."""

            def __call__(self, s, bos, eos):
                if bos or eos or len(s) < self.min_chars:
                    return self.full(s, bos, eos)
                h = len(s) // 2
                return super().__call__(s[:h], False, False) + super().__call__(s[h:], False, False)

        class Head(EncodeMemo):
            """MUTANT: a text known by its first 300 characters and its length class."""

            def __call__(self, s, bos, eos):
                if bos or eos or len(s) < self.min_chars:
                    return self.full(s, bos, eos)
                k = s[:300]
                if k not in self._d:
                    self._keep(k, self.full(s, bos, eos))
                return self._d[k].tolist()

        for name in self.full:
            tok = self.full[name]
            inner, plain = self.inner(tok), self.inner(tok).encode
            for mutant in (Halves, Head):
                wrong = 0
                inner.encode = mutant(plain, 64 << 20)
                try:
                    for what, msgs in conversations():
                        got = self.ids(tok, msgs)
                        inner_now, inner.encode = inner.encode, plain
                        wrong += got != self.ids(tok, msgs)
                        inner.encode = inner_now
                finally:
                    inner.encode = plain
                self.assertGreater(wrong, 0, f"{mutant.__name__} passed on {name}")


class TestMemoItself(unittest.TestCase):
    @staticmethod
    def enc(calls):
        def encode(s, bos, eos):
            calls.append(s)
            if "boom" in s:
                raise ValueError("refused")
            return [1] * bool(bos) + [ord(c) for c in s] + [2] * bool(eos)

        return encode

    def test_only_the_plain_long_call_is_kept(self):
        calls = []
        m = EncodeMemo(self.enc(calls), 1 << 20, min_chars=8)
        for args in (("abcdefgh" * 4, False, False),) * 3 + (("abc", False, False),) * 2 + (("abcdefgh" * 4, True, False),) * 2 + (("abcdefgh" * 4, False, True),) * 2:
            self.assertEqual(m(*args), self.enc([])(*args))
        self.assertEqual(len(calls), 1 + 2 + 2 + 2)
        for _ in range(2):
            with self.assertRaises(ValueError):
                m("boom boom boom", False, False)
        self.assertEqual(len(m), 1, "an error is never kept")

    def test_a_callers_list_is_its_own(self):
        m = EncodeMemo(self.enc([]), 1 << 20, min_chars=4)
        for _ in range(3):
            got = m("abcdef", False, False)
            self.assertEqual(got, [97, 98, 99, 100, 101, 102])
            got.insert(0, 1)
            got.append(2)

    def test_threads(self):
        full = self.enc([])
        m, bad = EncodeMemo(full, 200_000, min_chars=4), []

        def work(k):
            for i in range(400):
                t = f"{(i * (k + 3)) % 90} " + "text " * 40
                if m(t, False, False) != full(t, False, False):
                    bad.append(t)
        ts = [threading.Thread(target=work, args=(k,)) for k in range(6)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        self.assertEqual(bad, [])
        self.assertLessEqual(m.bytes, m.limit)
        self.assertEqual(m.bytes, sum(m.cost(s, a) for s, a in m._d.items()))

    def test_install_leaves_other_tokenizers_alone(self):
        class Tekkenizer:
            def encode(self, s, bos, eos):
                return [len(s)]

        class SentencePieceTokenizer(Tekkenizer):
            pass

        t = Tekkenizer()
        self.assertIsNone(install(t, 0))
        self.assertIsNone(install(SentencePieceTokenizer(), 1 << 20))
        self.assertIsNone(install(None, 1 << 20))
        m = install(t, 1 << 20)
        self.assertIs(install(t, 1 << 20), m, "once per instance")
        self.assertIs(t.encode, m)
        self.assertEqual(t.encode("x" * 300, bos=False, eos=False), [300])


if __name__ == "__main__":
    unittest.main()
