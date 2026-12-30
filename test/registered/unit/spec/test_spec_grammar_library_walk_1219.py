"""nemochonk-1219 (G1): the grammar mask of a speculative round from the LIBRARY's draft-tree walk
(``xgrammar.GrammarMatcher.traverse_draft_tree``) instead of the Python recursion ``spec_utils.traverse_tree``.

What must hold, and is checked here with a real xgrammar automaton over a small hand-made vocabulary (CPU, no model):
  * ``walk_draft_tree`` returns masks BIT-EQUAL to ``traverse_tree`` -- chains, trees with siblings, a refused first draft
    token, refused tokens deeper in the tree, the stop token inside the draft, a token beyond the vocabulary -- and leaves
    the automaton where it was;
  * the equality needs the reset of "nothing allowed" rows (mutant: the library's raw result differs exactly in rows of
    refused draft tokens -- if this stops failing, the test no longer sees such rows);
  * the reasoner wrapper: Python walk while it thinks, library walk once it generates;
  * a library without the method -> Python walk, ONE log line; a library whose masks differ / that raises -> the Python
    mask is used, one DEFECT line, library walk off for the process; counting mode (-1) keeps it on and counts;
  * FLLIPER_GRAMMAR_LIBRARY_WALK=0 is the Python walk; ``generate_token_bitmask`` leaves the rows of a request without
    grammar "everything allowed".

Needs xgrammar (the walk itself: >= 0.2.1). SKIPPED BY NAME without it -- a skipped run is NOT a green one.
"""

import json
import logging
import random
from types import SimpleNamespace

import pytest
import torch

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

xgr = pytest.importorskip("xgrammar", reason="NOT RUN: needs xgrammar")

from flliper.srt.constrained.reasoner_grammar_backend import (  # noqa: E402
    ReasonerGrammarObject,
)
from flliper.srt.constrained.xgrammar_backend import XGrammarGrammar  # noqa: E402
from flliper.srt.speculative import spec_utils as su  # noqa: E402

HAS_WALK = hasattr(xgr.GrammarMatcher, "traverse_draft_tree")
needs_walk = pytest.mark.skipif(not HAS_WALK, reason="NOT RUN: this xgrammar has no GrammarMatcher.traverse_draft_tree")

EOS = 0
PIECES = [b'{"', b'":', b'", "', b'"}', b"true", b"false", b"null", b'": "', b"name", b"age", b"tags", b'["', b'"]', b", ", b"12", b"345"]
VOCAB = [b"<eos>"] + [bytes([c]) for c in range(32, 127)] + PIECES + [b"", b""]
V = len(VOCAB)
THINK_END = V - 1  # a special (empty) token: no grammar ever allows it
WORDS = (V + 31) // 32

SCHEMA_A = {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "boolean"}}, "required": ["a", "b"]}
DOC_A = '{"a": 12, "b": true}'
SCHEMA_B = {"type": "object", "properties": {"name": {"type": "string"}, "tags": {"type": "array", "items": {"type": "string"}}},
            "required": ["name", "tags"]}
DOC_B = '{"name": "Mira O", "tags": ["x y", "z"]}'

CHAIN4 = ([1, 2, 3, -1], [-1, -1, -1, -1])
CHAIN8 = ([1, 2, 3, 4, 5, 6, 7, -1], [-1] * 8)
# 0 -> 1 ; 1 has sibling 2 ; 1 -> 3 ; 3 has sibling 4 ; 2 -> 5
TREE6 = ([1, 3, 5, -1, -1, -1], [-1, 2, -1, 4, -1, -1])
PARENT6 = {1: 0, 2: 0, 3: 1, 4: 1, 5: 2}
SINGLE = ([-1], [-1])


def ids(text):
    return [1 + (ord(c) - 32) for c in text]


@pytest.fixture(scope="module")
def compiler():
    info = xgr.TokenizerInfo(VOCAB, vocab_type=xgr.VocabType.RAW, vocab_size=V, stop_token_ids=[EOS], add_prefix_space=False)
    return xgr.GrammarCompiler(tokenizer_info=info)


def grammar(compiler, schema):
    ctx = compiler.compile_json_schema(json.dumps(schema))
    return XGrammarGrammar(xgr.GrammarMatcher(ctx, max_rollback_tokens=200), V, ctx, None, key_string="t")


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    su._grammar_walk_reset()
    monkeypatch.setattr(su, "GRAMMAR_LIBRARY_WALK", True)
    monkeypatch.delenv("FLLIPER_GRAMMAR_LIBRARY_WALK_CHECK", raising=False)
    yield
    su._grammar_walk_reset()


def fresh(n):
    return torch.full((n, WORDS), -1, dtype=torch.int32)


def next_mask(g):
    m = fresh(1)
    if not g.is_terminated():
        g.fill_vocab_mask(m, 0)
    return m


def both(g, shape, toks, check_state=True):
    """(python mask, walk_draft_tree mask, route) for one tree at the automaton's current state."""
    nt, ns, dt = torch.tensor(shape[0]), torch.tensor(shape[1]), torch.tensor(toks)
    before = next_mask(g)
    ref = fresh(len(toks))
    su.traverse_tree(nt, ns, dt, g, ref, vocab_size=V)
    got = fresh(len(toks))
    route = su.walk_draft_tree(nt, ns, dt, g, got, vocab_size=V)
    if check_state:
        assert torch.equal(next_mask(g), before), "the walk moved the automaton"
    return ref, got, route


def trees_at(rng, doc, i):
    """Draft trees for position i of a document: the true continuation, corrupted per node with probability 0.3
    (a random id, the stop token and ids beyond the vocabulary included)."""
    cont = doc[i + 1:] + [EOS] + [rng.randrange(V) for _ in range(8)]

    def tok(t):
        return t if rng.random() > 0.3 else rng.randrange(V + 2)

    yield "single", SINGLE, [doc[i]]
    yield "chain4", CHAIN4, [doc[i]] + [tok(t) for t in cont[:3]]
    yield "chain4 first refused", CHAIN4, [doc[i], THINK_END] + [tok(t) for t in cont[1:3]]
    yield "chain4 true", CHAIN4, [doc[i]] + cont[:3]
    yield "chain8", CHAIN8, [doc[i]] + [tok(t) for t in cont[:7]]
    yield "tree6", TREE6, [doc[i], tok(cont[0]), rng.randrange(V), tok(cont[1]), rng.randrange(V), rng.randrange(V)]


@needs_walk
@pytest.mark.parametrize("schema,text", [(SCHEMA_A, DOC_A), (SCHEMA_B, DOC_B)])
def test_library_walk_masks_are_bit_equal_to_the_python_walk(compiler, monkeypatch, schema, text):
    monkeypatch.setenv("FLLIPER_GRAMMAR_LIBRARY_WALK_CHECK", "0")  # the comparison is this test's own
    rng = random.Random(1219)
    doc = ids(text)
    g = grammar(compiler, schema)
    n = lib = refused_rounds = stop_rounds = 0
    for i, t in enumerate(doc):
        g.accept_token(t)
        for rep in range(6):
            for name, shape, toks in trees_at(rng, doc, i):
                acc0 = list(g.accepted_tokens)
                ref, got, route = both(g, shape, toks)
                assert torch.equal(ref, got), f"{name} at {i} tokens {toks}: rows {[r for r in range(len(toks)) if not torch.equal(ref[r], got[r])]} differ"
                assert g.accepted_tokens == acc0
                n += 1
                lib += route == "library"
                stop_rounds += EOS in toks[1:]
                # a refused draft token: its parent's row is filled and does not allow it
                par = PARENT6 if shape is TREE6 else {k: k - 1 for k in range(1, len(toks))}
                for k, p in par.items():
                    if bool(ref[p].ne(-1).any()) and toks[k] < V and not (int(ref[p][toks[k] // 32]) >> (toks[k] % 32)) & 1:
                        refused_rounds += 1
                        break
    assert not g.is_terminated()
    assert lib > n // 2, f"the library walk ran in {lib} of {n} rounds only"
    assert refused_rounds > 50 and stop_rounds > 10, (refused_rounds, stop_rounds)
    st = su.grammar_walk_stats()
    assert st["off"] is None and st["library"] == lib and st["why"].get("token_beyond_vocab", 0) > 0


@needs_walk
def test_the_stop_token_inside_the_draft_and_a_terminated_root(compiler, monkeypatch):
    monkeypatch.setenv("FLLIPER_GRAMMAR_LIBRARY_WALK_CHECK", "0")
    doc = ids(DOC_A)
    g = grammar(compiler, SCHEMA_A)
    for t in doc[:-1]:
        g.accept_token(t)
    # the root is the token before the closing brace: draft = "}" , stop , anything
    ref, got, route = both(g, CHAIN4, [doc[-2], doc[-1], EOS, ids("x")[0]])
    assert route == "library" and torch.equal(ref, got)
    assert bool(ref[2].eq(-1).all()), "python leaves the row after the stop token untouched"
    g.accept_token(doc[-1])
    ref, got, route = both(g, CHAIN4, [doc[-1], EOS, EOS, EOS])
    assert route == "library" and torch.equal(ref, got)
    g.accept_token(EOS)
    assert g.is_terminated()
    ref, got, route = both(g, CHAIN4, [EOS, 5, 6, 7])
    assert route == "python" and torch.equal(ref, got) and bool(got.eq(-1).all())
    assert su.grammar_walk_stats()["why"] == {"terminated": 1}


@needs_walk
def test_mutant_without_the_reset_the_library_differs_exactly_in_refused_rows(compiler):
    """The library writes "nothing allowed" for a draft token its parent refuses; traverse_tree leaves the row alone."""
    doc = ids(DOC_A)
    g = grammar(compiler, SCHEMA_A)
    g.accept_token(doc[0])
    toks = [doc[0], THINK_END, doc[1], doc[2]]
    nt, ns, dt = torch.tensor(CHAIN4[0]), torch.tensor(CHAIN4[1]), torch.tensor(toks)
    ref = fresh(4)
    su.traverse_tree(nt, ns, dt, g, ref, vocab_size=V)
    raw = fresh(4)
    assert g.matcher.traverse_draft_tree(nt, ns, dt, raw)
    assert torch.equal(raw[0], ref[0])
    assert not torch.equal(raw, ref), "the library now leaves refused rows alone: the reset in walk_draft_tree has no witness any more"
    assert bool(raw[1].eq(0).all()) and bool(ref[1].eq(-1).all())
    assert torch.equal(raw[2:], ref[2:]) and bool(ref[2:].eq(-1).all())  # below a refused token nothing is visited


@needs_walk
def test_reasoner_wrapper_python_while_thinking_library_once_it_generates(compiler, monkeypatch):
    monkeypatch.setenv("FLLIPER_GRAMMAR_LIBRARY_WALK_CHECK", "0")
    rng = random.Random(7)
    doc = ids(DOC_B)
    w = ReasonerGrammarObject(grammar(compiler, SCHEMA_B), think_end_id=THINK_END)
    w.maybe_init_reasoning(True)
    w.accept_token(ids("h")[0])
    ref, got, route = both(w, CHAIN4, [ids("h")[0], ids("m")[0], THINK_END, doc[0]], check_state=False)
    assert route == "python" and torch.equal(ref, got)
    assert w._is_thinking() and w.tokens_in_think == 1
    w.accept_token(THINK_END)
    assert w._is_generation() and w.tokens_after_end == 0
    routes = []
    for i, t in enumerate(doc):
        if i:
            w.accept_token(t)
        after = w.tokens_after_end
        for name, shape, toks in trees_at(rng, doc, i):
            if i == 0:
                toks = [THINK_END] + toks[1:]  # the root of the first constrained round is the token that closed the think block
            ref, got, route = both(w, shape, toks, check_state=False)
            assert torch.equal(ref, got), (name, i, toks)
            assert w.tokens_after_end == after and w._is_generation()
            routes.append(route)
        if i == 0:
            w.accept_token(t)
    assert routes.count("library") > len(routes) // 2
    assert su.grammar_walk_stats()["why"].get("reasoner_not_in_generation") == 1


class _NoWalk:
    """A matcher of a library that does not have the walk."""

    def __init__(self, m):
        self._m = m

    def accept_token(self, t):
        return self._m.accept_token(t)

    def rollback(self, k):
        return self._m.rollback(k)

    def is_terminated(self):
        return self._m.is_terminated()

    def fill_next_token_bitmask(self, mask, idx):
        return self._m.fill_next_token_bitmask(mask, idx)


class _Lying(_NoWalk):
    def traverse_draft_tree(self, nt, ns, dt, rows, time_threshold=-1.0):
        ok = self._m.traverse_draft_tree(nt, ns, dt, rows)
        rows[0, 1] ^= 1 << 5
        return ok


class _Raising(_NoWalk):
    def traverse_draft_tree(self, nt, ns, dt, rows, time_threshold=-1.0):
        rows[0].zero_()
        raise RuntimeError("boom")


def _lines(caplog, needle):
    return [r.getMessage() for r in caplog.records if needle in r.getMessage()]


def test_a_library_without_the_walk_takes_the_python_walk_and_says_so_once(compiler, caplog):
    caplog.set_level(logging.INFO)
    doc = ids(DOC_A)
    g = grammar(compiler, SCHEMA_A)
    g.matcher = _NoWalk(g.matcher)
    g.accept_token(doc[0])
    for _ in range(3):
        ref, got, route = both(g, CHAIN4, [doc[0], doc[1], doc[2], doc[3]])
        assert route == "python" and torch.equal(ref, got)
    st = su.grammar_walk_stats()
    assert st["why"] == {"library_without_walk": 3} and st["off"] is None
    assert len(_lines(caplog, "GRAMMAR-WALK")) == 1 and "library=off" in _lines(caplog, "GRAMMAR-WALK")[0]


@needs_walk
def test_a_differing_library_mask_is_caught_the_python_mask_is_used_and_the_walk_goes_off(compiler, caplog):
    caplog.set_level(logging.INFO)
    doc = ids(DOC_A)
    g = grammar(compiler, SCHEMA_A)
    g.matcher = _Lying(g.matcher)
    g.accept_token(doc[0])
    toks = [doc[0], doc[1], doc[2], doc[3]]
    ref, got, route = both(g, CHAIN4, toks)
    assert route == "library" and torch.equal(ref, got)  # judged, corrected
    st = su.grammar_walk_stats()
    assert st["unequal"] == 1 and st["off"] is not None and "rows [0]" in st["off"]
    for _ in range(3):
        ref, got, route = both(g, CHAIN4, toks)
        assert route == "python" and torch.equal(ref, got)
    assert su.grammar_walk_stats()["why"] == {"off": 3}
    assert len(_lines(caplog, "GRAMMAR-WALK DEFECT")) == 1


@needs_walk
def test_counting_mode_compares_every_walk_and_keeps_the_library_on(compiler, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    monkeypatch.setenv("FLLIPER_GRAMMAR_LIBRARY_WALK_CHECK", "-1")
    doc = ids(DOC_A)
    g = grammar(compiler, SCHEMA_A)
    real = g.matcher
    g.accept_token(doc[0])
    toks = [doc[0], doc[1], doc[2], doc[3]]
    for _ in range(100):
        ref, got, route = both(g, CHAIN4, toks)
        assert route == "library" and torch.equal(ref, got)
    g.matcher = _Lying(real)
    for _ in range(3):
        ref, got, route = both(g, CHAIN4, toks)
        assert route == "library" and torch.equal(ref, got)
    st = su.grammar_walk_stats()
    assert (st["checked"], st["equal"], st["unequal"], st["off"]) == (103, 100, 3, None)
    assert len(_lines(caplog, "GRAMMAR-WALK DEFECT")) == 3


@needs_walk
def test_the_default_check_compares_the_first_walks_only(compiler, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    monkeypatch.setenv("FLLIPER_GRAMMAR_LIBRARY_WALK_CHECK", "5")
    doc = ids(DOC_A)
    g = grammar(compiler, SCHEMA_A)
    g.accept_token(doc[0])
    for _ in range(9):
        ref, got, route = both(g, CHAIN4, [doc[0], doc[1], THINK_END, doc[3]])
        assert route == "library" and torch.equal(ref, got)
    st = su.grammar_walk_stats()
    assert (st["checked"], st["equal"], st["unequal"], st["library"]) == (5, 5, 0, 9)
    assert len(_lines(caplog, "check done: 5 walks compared, equal 5, unequal 0 -> library walk stays on")) == 1
    assert len(_lines(caplog, "library=on")) == 1


def test_a_raising_library_walk_hands_over_to_the_python_walk(compiler, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    doc = ids(DOC_A)
    toks = [doc[0], doc[1], doc[2], doc[3]]
    for budget in ("64", "0"):  # with and without the reference mask at hand
        su._grammar_walk_reset()
        monkeypatch.setenv("FLLIPER_GRAMMAR_LIBRARY_WALK_CHECK", budget)
        g = grammar(compiler, SCHEMA_A)
        g.matcher = _Raising(g.matcher)
        g.accept_token(doc[0])
        ref, got, route = both(g, CHAIN4, toks)
        assert route == "python" and torch.equal(ref, got)
        assert "raised RuntimeError: boom" in su.grammar_walk_stats()["off"]
    assert len(_lines(caplog, "GRAMMAR-WALK DEFECT")) == 2


def test_the_switch_off_is_the_python_walk(compiler, monkeypatch):
    monkeypatch.setattr(su, "GRAMMAR_LIBRARY_WALK", False)
    doc = ids(DOC_A)
    g = grammar(compiler, SCHEMA_A)
    g.accept_token(doc[0])
    ref, got, route = both(g, CHAIN4, [doc[0], doc[1], doc[2], doc[3]])
    assert route == "python" and torch.equal(ref, got)
    assert su.grammar_walk_stats()["why"] == {"switch": 1}


def test_generate_token_bitmask_leaves_a_request_without_grammar_everything_allowed(compiler, monkeypatch):
    monkeypatch.setenv("FLLIPER_GRAMMAR_LIBRARY_WALK_CHECK", "0")
    doc = ids(DOC_A)
    g = grammar(compiler, SCHEMA_A)
    g.accept_token(doc[0])
    toks = [doc[0], doc[1], THINK_END, doc[3]]
    nt = torch.tensor([CHAIN4[0], CHAIN4[0]])
    ns = torch.tensor([CHAIN4[1], CHAIN4[1]])
    dt = torch.tensor([[9, 9, 9, 9], toks])
    vi = SimpleNamespace(grammar=None)
    mask = su.generate_token_bitmask([SimpleNamespace(grammar=None), SimpleNamespace(grammar=g)], vi, nt, ns, dt, V)
    assert tuple(mask.shape) == (8, WORDS) and bool(mask[:4].eq(-1).all()) and vi.grammar is g
    ref = fresh(4)
    su.traverse_tree(nt[1], ns[1], dt[1], g, ref, vocab_size=V)
    assert torch.equal(mask[4:], ref) and bool(ref[0].ne(-1).any())
    assert su.grammar_walk_stats()["library"] == (1 if HAS_WALK else 0)
