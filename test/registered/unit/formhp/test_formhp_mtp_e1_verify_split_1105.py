"""D4-E1 formhp-mtp-cxxtail-1105: ``EAGLEWorkerV2.verify`` = ``_verify_accept(batch, _verify_forward(batch))`` -- the accept half split off
the target forward so the post-verify stretch can be recorded (E2/E3). Bit-identical: the two halves' statements, without the DSTEP
marks / their import / the hand-over, are the original ``verify`` body (23e70c1cf) statement for statement. CPU only, source level.

Danger directions pinned: (a) any statement of the old verify changed, dropped, reordered or added -> red (AST digest); (b) the DSTEP
marks of the accept (a_acc / a_mamba / a_pub) and of the forward (v_tail) missing on the MTP round -> red (§3b).
"""

import ast
import hashlib
import inspect
import textwrap

import pytest

#: sha256 over the ast.dump of the statements of EAGLEWorkerV2.verify at 23e70c1cf (docstring-free), one dump per line -- without its two ``if batch.has_grammar`` blocks:
#: those were changed on purpose by nemochonk-1222 (speculative/spec_grammar_overlap, SGLang #31488; their order against the launch: test_spec_grammar_overlap_1222). All 46
#: with the old blocks: 56d84df06a8e8b57a058d09f3b92f2431aa12832077f6e288c9e7bd9293ffba6 (still so at 29e490000e)
BASE_VERIFY_DIGEST = "ead421085c6c09986e3b4ef35f22f0f6cdb21d38faa0eee548f1d4800c79e20f"
BASE_VERIFY_STATEMENTS = 44
GRAMMAR_BLOCKS = 2


def _fn(cls, name):
    src = textwrap.dedent(inspect.getsource(getattr(cls, name)))
    return ast.parse(src).body[0]


def _is_mark(s, name=None):
    ok = (isinstance(s, ast.Expr) and isinstance(s.value, ast.Call) and isinstance(s.value.func, ast.Attribute)
          and isinstance(s.value.func.value, ast.Name) and s.value.func.value.id == "_dstep")
    return ok and (name is None or (s.value.args and getattr(s.value.args[0], "value", None) == name))


def _body(f):
    b = f.body
    if b and isinstance(b[0], ast.Expr) and isinstance(getattr(b[0], "value", None), ast.Constant):
        b = b[1:]
    return b


class _WithoutRule(ast.NodeTransformer):
    """qwen-mtp-1224 (FORMHP-MTP-RULE): the rule's own statements, and the accept's input where there is no rule (test_formhp_mtp_rule_1224 holds what it is with one)."""

    def visit_IfExp(self, n):
        return n.body if ast.unparse(n.test) == "_rule is None" else self.generic_visit(n)


def _without_rule(stmts):
    own = lambda s: (isinstance(s, ast.Assign) and ast.unparse(s.targets[0]) == "_rule") or (isinstance(s, ast.If) and ast.unparse(s.test).startswith("_rule is not None"))  # noqa: E731
    return [_WithoutRule().visit(s) for s in stmts if not own(s)]


def _is_dstep_import(s):
    return isinstance(s, ast.ImportFrom) and s.module == "flliper.srt" and any(a.asname == "_dstep" for a in s.names)


@pytest.fixture(scope="module")
def ew():
    try:
        from flliper.srt.speculative import eagle_worker_v2 as m
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"worker import: {exc}")
    return m


def test_the_two_halves_are_the_old_verify_statement_for_statement(ew):
    fw = [s for s in _body(_fn(ew.EAGLEWorkerV2, "_verify_forward")) if not _is_mark(s) and not _is_dstep_import(s)]
    assert isinstance(fw[-1], ast.Return) and "_VerifyFwd" in ast.dump(fw[-1])   # the hand-over
    fw = fw[:-1]
    ac = _without_rule([s for s in _body(_fn(ew.EAGLEWorkerV2, "_verify_accept")) if not _is_mark(s) and not _is_dstep_import(s)])
    unpack, ac = ac[:3], ac[3:]
    assert all(isinstance(s, ast.Assign) and "f" in {n.id for n in ast.walk(s.value) if isinstance(n, ast.Name)} for s in unpack)
    has_grammar = ast.dump(ast.parse("batch.has_grammar", mode="eval").body)
    grammar = [s for s in fw + ac if isinstance(s, ast.If) and ast.dump(s.test) == has_grammar]
    assert len(grammar) == GRAMMAR_BLOCKS and all(s in fw for s in grammar)
    seats = [s for s in fw if "begin_round" in ast.dump(s)]                      # nemochonk-1224: the seats of new requests with a penalty are written in the first half, outside every recording
    assert len(seats) == 1 and seats[0] is fw[-1] and not any("begin_round" in ast.dump(s) for s in ac)
    stmts = [s for s in fw + ac if s not in grammar and s not in seats]
    digest = hashlib.sha256("\n".join(ast.dump(s) for s in stmts).encode()).hexdigest()
    assert len(stmts) == BASE_VERIFY_STATEMENTS and digest == BASE_VERIFY_DIGEST


def test_verify_is_accept_of_forward(ew):
    v = _body(_fn(ew.EAGLEWorkerV2, "verify"))
    assert len(v) == 1 and isinstance(v[0], ast.Return)
    call = v[0].value
    assert call.func.attr == "_verify_accept" and call.args[1].func.attr == "_verify_forward"


def test_dstep_marks_of_the_split(ew):
    fw = _body(_fn(ew.EAGLEWorkerV2, "_verify_forward"))
    ac = _body(_fn(ew.EAGLEWorkerV2, "_verify_accept"))
    assert [i for i, s in enumerate(fw) if _is_mark(s, "v_tail")] == [len(fw) - 2]   # right before the hand-over
    order = [s.value.args[0].value for s in ac if _is_mark(s)]
    assert order == ["a_acc", "a_mamba", "a_pub"]
    rnd = _body(_fn(ew.EAGLEWorkerV2, "_forward_decode_round"))
    assert not any(_is_mark(s, "v_tail") for s in rnd)                                 # no double-charged v_tail on the round


def test_verify_fwd_fields_cover_the_accepts_reads(ew):
    names = {f.name for f in __import__("dataclasses").fields(ew._VerifyFwd)}
    assert names == {"verify_input", "logits_output", "vocab_mask", "wl_worker", "bs", "target_runner", "h58_t",
                     "can_run_cuda_graph", "forward_batch_output", "verify_forward_batch"}
