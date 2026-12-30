"""Speculative rounds under a grammar mask give the SAME tokens as plain constrained decoding (nemochonk-1219, f1g).

Device 19.12. (tree 2300857257): a regex and an EBNF request came back formally valid and wrong in content
('ja, weil  igt  igt ...', 'Antwort: 12' for 12 x 12). The suspicion to settle: once the mask forces a token the model
would not have chosen, does the NEXT round still see what was emitted -- or does a rejected draft / a rolled-back
grammar state leave something behind?

What runs here is the tree's own code of a decode round with a grammar, off the card:

* ``speculative/spec_utils.generate_token_bitmask`` / ``traverse_tree`` -- the mask of every row of a draft chain
  (accept a draft token in the grammar, fill the row, roll back), on the request's REAL grammar object: the reasoner
  wrapper with the think block the model opens itself (f1) around xgrammar on the tokenizer's byte vocabulary;
* ``SchedulerBatchResultProcessor._accept_grammar_tokens`` -- the accepted run advances the request's grammar.

NOT run here: the kernel that lays the mask on the logits (``apply_vocab_mask`` -> ``apply_token_bitmask_inplace_triton``
exists for the card only; the test reads the mask's bits itself) and the worker's tensors of a round.

What stands in for the card: a scripted target whose next-token logits are a pure function of THE IDS IT WAS FED (so a
context that differs from the emitted text gives other tokens), and the round's bookkeeping of a topk-1 chain exactly
as ``EAGLEWorkerV2._verify_accept`` / ``FrozenKVMTPDraftWorker._draft_extend_for_decode`` do it for every Python round,
with or without a grammar: the rows are [t0, d1 .. d3] behind the committed ids, row i predicts the token after
block[: i + 1], a draft is accepted while it equals the prediction before it, the run is the accepted predictions plus
the bonus, the bonus is the next round's t0.

The reference is the same scripted target decoded one token at a time with a fresh grammar object (fill, apply, argmax,
accept) -- no drafts, no rollback. Equal tokens for every kind of draft (the target's own unmasked wish, the plan,
random ids, end tokens) = the mask of a row is the grammar's truth at that row and nothing of a rejected draft stays in
the grammar's state; and after EVERY round the request's object allows exactly what a fresh object fed with the emitted
ids allows.

Needs mistral_common >= 2 (tekken v15) and xgrammar; NOT RUN otherwise -- the command is in the head of
test_mistral_structured_1219.py (the private copy on PYTHONPATH).
"""
import json
import os
import sys
import tempfile
import types
import unittest
import zlib

import numpy as np
import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from flliper.test.test_utils import CustomTestCase  # noqa: E402

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    import mistral_common
    import xgrammar  # noqa: F401

    _OK = int(str(mistral_common.__version__).split(".")[0]) >= 2
except Exception:  # noqa: BLE001
    _OK = False

WIDTH = 4                                        # rows of a round: t0 + 3 drafts (the operation's MTP chain)
#: a cut for texts the grammar never ends (a JSON string of random bytes), by tokenizer: bytes need more ids
CUT = {"small": 96, "real": 40}
REGEX = r"(ja|nein), weil [a-z ]{5,60}\."
EBNF = 'root ::= "Antwort: " zahl\nzahl ::= [0-9] [0-9]? [0-9]?'
SCHEMA = {"type": "object", "properties": {"stadt": {"type": "string"}, "einwohner": {"type": "integer"}},
          "required": ["stadt", "einwohner"], "additionalProperties": False}
#: (key of the grammar, the target's own answer) -- "frei": what the model said on the device WITHOUT a grammar (the
#: mask binds: a digit / a sign the grammar has no place for); "passt": an answer the grammar takes as it is
CASES = {
    "regex frei": (("regex", REGEX), "ja, weil 20 grad celsius zwischen 0 und 100 grad celsius liegt."),
    "regex passt": (("regex", REGEX), "ja, weil es zwischen null und hundert grad liegt."),
    "ebnf frei": (("ebnf", EBNF), "12 × 12 = **144**."),
    "ebnf passt": (("ebnf", EBNF), "Antwort: 144"),
    "json frei": (("json", json.dumps(SCHEMA)), "Die Stadt ist Köln mit 1087863 Einwohnern."),
    "json passt": (("json", json.dumps(SCHEMA)), '{"stadt": "Köln", "einwohner": 1087863}'),
}


class Target:
    """Next-token logits as a pure function of the ids fed: its plan while the context is a prefix of the plan, else a
    ranking of the whole vocabulary that the context alone decides (one value a token, no two alike -- an affine map
    modulo a prime, its two numbers from a checksum of the context; nothing is stored)."""

    PRIME = 1000003                                  # > every vocabulary here: the map is one-to-one

    def __init__(self, n: int, plan, seed: int):
        assert n < self.PRIME
        self.n, self.plan, self.seed = n, tuple(plan), seed
        self.ids = torch.arange(n, dtype=torch.int64)

    def logits(self, context) -> torch.Tensor:
        context = tuple(int(t) for t in context)
        h = zlib.crc32(np.asarray(context, dtype=np.int64).tobytes()) ^ self.seed
        a, b = 1 + h % (self.PRIME - 1), (h >> 7) % self.PRIME
        out = ((self.ids * a + b) % self.PRIME).to(torch.float32) / self.PRIME
        k = len(context)
        if k < len(self.plan) and self.plan[:k] == context:
            out[self.plan[k]] += 10.0
        return out


def bits(mask, n):
    """[rows, n] bool: the tokens a packed mask allows (bit t of word t // 32, as the card's kernel reads it)."""
    return torch.from_numpy(np.unpackbits(mask.numpy().view(np.uint8), axis=-1, bitorder="little")[:, :n].astype(bool))


def lay(rows, mask, n):
    """The mask on the rows' logits: what is not allowed can not be the argmax."""
    return rows.masked_fill(~bits(mask, n), float("-inf"))


def allowed(grammar, n):
    mask = grammar.allocate_vocab_mask(n, 1, "cpu")
    grammar.fill_vocab_mask(mask, 0)
    return bits(mask, n)[0].numpy()


def accept(req, tokens):
    """The accepted run into the request's grammar: the scheduler's own method."""
    from flliper.srt.managers.scheduler_components.batch_result_processor import SchedulerBatchResultProcessor

    kept = SchedulerBatchResultProcessor._accept_grammar_tokens(types.SimpleNamespace(), req, [int(t) for t in tokens])
    assert req.to_finish is None, f"the grammar refused an emitted token of {tokens}"
    return kept


def first_token(target, grammar, n):
    """The prefill's token: the plain sampler's order -- fill, apply, argmax."""
    mask = grammar.allocate_vocab_mask(n, 1, "cpu")
    grammar.fill_vocab_mask(mask, 0)
    return int(lay(target.logits(()).unsqueeze(0), mask, n).argmax(-1))


def decode_plain(target, grammar, n, eos, cut):
    """One token at a time: the reference."""
    req = types.SimpleNamespace(grammar=grammar, rid="plain", to_finish=None)
    out = []
    while len(out) < cut and not grammar.is_terminated():
        mask = grammar.allocate_vocab_mask(n, 1, "cpu")
        grammar.fill_vocab_mask(mask, 0)
        out += accept(req, [int(lay(target.logits(out).unsqueeze(0), mask, n).argmax(-1))])
        if out[-1] == eos:
            break
    return out


def decode_rounds(target, grammar, n, eos, cut, drafts, fresh, check_every=1):
    """Rounds of [t0, d1 .. d3] with the tree's mask generation; ``fresh()`` = a new grammar object of the same request."""
    from flliper.srt.speculative.spec_utils import generate_token_bitmask

    req = types.SimpleNamespace(grammar=grammar, rid="rounds", to_finish=None)
    out = accept(req, [first_token(target, grammar, n)])
    committed = []                                  # what the target's K/V holds: every id but the last emitted one
    nxt = torch.tensor([[1, 2, 3, -1]])
    sib = torch.full((1, WIDTH), -1)
    rounds = binding = 0
    while len(out) < cut and not grammar.is_terminated() and out[-1] != eos:
        t0 = out[-1]
        block = [t0] + [int(d) for d in drafts(committed + [t0])]
        verify_input = types.SimpleNamespace(grammar=None)
        mask = generate_token_bitmask([req], verify_input, nxt, sib, torch.tensor([block]), n)
        assert verify_input.grammar is grammar
        rows = torch.stack([target.logits(committed + block[: i + 1]) for i in range(WIDTH)])
        own = rows.argmax(-1)
        predict = lay(rows, mask, n).argmax(-1)
        k = 0
        while k < WIDTH - 1 and int(predict[k]) == block[k + 1]:
            k += 1
        run = [int(predict[i]) for i in range(k + 1)]        # the accepted drafts' predictions + the bonus
        binding += int(any(int(own[i]) != run[i] for i in range(k + 1)))
        kept = accept(req, run)
        committed += block[: len(kept)]                      # t0 + the accepted drafts enter the K/V
        out += kept
        rounds += 1
        if rounds % check_every == 0 and not grammar.is_terminated():
            ref = fresh()
            for t in out:
                ref.accept_token(t)
            if not bool((allowed(grammar, n) == allowed(ref, n)).all()):
                raise AssertionError(f"after round {rounds} the request's grammar allows other tokens than a fresh one fed "
                                     f"with the {len(out)} emitted ids")
        assert committed == out[:-1], "the ids in the K/V are not the emitted ones"
    return out, rounds, binding


@unittest.skipUnless(_OK, "NOT RUN: needs mistral_common >= 2 and xgrammar -- put the private copy on PYTHONPATH (the command "
                          "is in test_mistral_structured_1219.py's head); a skipped run proves nothing")
class TestSpecRoundsUnderAMask(CustomTestCase):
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
    def ids(tok, text):
        return list(tok.encode(text, add_special_tokens=False))

    def backend(self, tok):
        from flliper.srt.constrained.base_grammar_backend import create_grammar_backend
        from test_mistral_structured_1219 import server_args

        return create_grammar_backend(server_args("mistral"), tok, len(tok), {tok.eos_token_id},
                                      think_end_id=self.ids(tok, "[/THINK]")[0])

    def test_rounds_equal_the_plain_decode(self):
        for name, tok in self.toks.items():
            n, eos, cut = len(tok), int(tok.eos_token_id), CUT[name]
            backend = self.backend(tok)
            start, end = self.ids(tok, "[THINK]")[0], self.ids(tok, "[/THINK]")[0]
            think = [start] + self.ids(tok, "kurz denken") + [end]
            rng = np.random.default_rng(1219)
            for case, (key, answer) in CASES.items():
                for thinks in (True, False):
                    plan = (think if thinks else []) + self.ids(tok, answer) + [eos]

                    def fresh():
                        return backend._init_value_dispatch(key, True)

                    target = Target(n, plan, seed=len(case) * 7 + int(thinks))
                    ref = decode_plain(target, fresh(), n, eos, cut)
                    # a marker of the think block is no text: none after the block's end, whatever the grammar has room for
                    body = ref[len(think):] if thinks else ref
                    self.assertFalse({start, end} & set(body), (name, case, thinks))
                    kinds = {
                        # what an ideal draft head proposes: the target's own unmasked chain
                        "own": lambda ctx: self._own_chain(target, ctx),
                        # the plan's next ids at this length (right inside the think block, across its end)
                        "plan": lambda ctx: [(plan + [eos] * WIDTH)[min(len(ctx) + j, len(plan) + WIDTH - 1)]
                                             for j in range(WIDTH - 1)],
                        "random": lambda ctx: [int(t) for t in rng.integers(0, n, WIDTH - 1)],
                        "ends": lambda ctx: [end, eos, start],
                        # the reference's own continuation: every draft is right, whole chains are accepted
                        "right": lambda ctx: [(ref + [eos] * WIDTH)[min(len(ctx) + j, len(ref) + WIDTH - 2)]
                                              for j in range(WIDTH - 1)],
                    }
                    for kind, drafts in kinds.items():
                        with self.subTest(tokenizer=name, case=case, thinks=thinks, drafts=kind):
                            got, rounds, binding = decode_rounds(target, fresh(), n, eos, cut, drafts, fresh,
                                                                 check_every=1 if name == "small" else 3)
                            self.assertEqual(got[:cut], ref[:cut])              # a round may end past the cut
                            if kind == "right" and len(ref) > WIDTH:
                                self.assertLess(rounds, len(ref) - 1)        # chains WERE accepted, not one token a round
                            if case.endswith("frei"):
                                self.assertGreater(binding, 0)               # the mask DID overrule the target
                    if case.endswith("passt"):
                        # a grammar that takes the model's answer as it is changes nothing of it
                        self.assertEqual(ref, plan)
                    else:
                        self.assertNotEqual(ref, plan)

    @staticmethod
    def _own_chain(target, ctx):
        chain, ctx = [], list(ctx)
        for _ in range(WIDTH - 1):
            chain.append(int(target.logits(ctx).argmax(-1)))
            ctx.append(chain[-1])
        return chain

    def test_the_device_answers_are_the_models_own_text_cut_by_the_mask(self):
        """Device 19.12. against the same questions WITHOUT a grammar (operation): '12 × 12 = **144**.' and
        'ja, weil 20 grad celsius zwischen 0 und 100 grad celsius liegt.'. Under the masks of the probe these very texts
        end where the device's answers went wrong: the EBNF takes '12' and then only a digit or the end (' ×' has no
        place), the regex takes the lone space this tokenizer puts before a number and then no digit."""
        if "real" not in self.toks:
            self.skipTest("NOT RUN: needs the real checkpoint's tekken.json (how IT splits a number)")
        tok = self.toks["real"]
        n, eos = len(tok), int(tok.eos_token_id)
        backend = self.backend(tok)
        end = self.ids(tok, "[/THINK]")[0]

        def after(key, text):
            g = backend._init_value_dispatch(key, True)
            for t in [self.ids(tok, "[THINK]")[0], end] + self.ids(tok, text):
                g.accept_token(t)
            return allowed(g, n)

        # a number is a lone space and the digits: the space fits the regex, the digits do not
        own = self.ids(tok, "ja, weil 20 grad")
        space, twenty = own[3], own[4]
        self.assertEqual((tok.decode([space]), tok.decode([twenty])), (" ", "20"))
        a = after(("regex", REGEX), "ja, weil")
        self.assertTrue(a[space])
        self.assertTrue(a[self.ids(tok, " es")[0]])
        a = after(("regex", REGEX), "ja, weil ")
        self.assertFalse(a[twenty])
        self.assertFalse(a[self.ids(tok, ".")[0]])                           # and five characters are still owed
        # the EBNF: the forced head, then the model's own '12', then a digit or the end -- never ' ×'
        twelve = self.ids(tok, "12")
        self.assertEqual(len(twelve), 1)
        a = after(("ebnf", EBNF), "Antwort: ")
        self.assertTrue(a[twelve[0]])
        self.assertTrue(a[self.ids(tok, "144")[0]])
        a = after(("ebnf", EBNF), "Antwort: 12")
        self.assertEqual(int(a.sum()), 11)
        self.assertTrue(a[eos])
        self.assertFalse(a[self.ids(tok, " ×")[0]])


if __name__ == "__main__":
    unittest.main()
