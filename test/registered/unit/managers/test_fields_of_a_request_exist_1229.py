# SPDX-License-Identifier: Apache-2.0
"""Whoever reads a field of a request (``Req``) or of a batch (``ScheduleBatch``) reads one that is there.

WHY. When SGLang's newer state was taken over, the length of a chunk went from ``req.extend_input_len`` to ``req.extend_range.length``. A dozen readers of ours kept the old name. None of them failed: ``getattr(req, "extend_input_len", 0)``
answers 0, an ``except`` answers "unknown", and every test's stand-in still had the field. What was left was a wrong number each: a group that had finished a prompt was taken for one that still reads.

WHAT IS HELD. The program's text is read: every ``x.name``, ``getattr(x, "name", ...)`` and ``hasattr(x, "name")`` where ``x`` is a request or a batch by what the same function does with it (it comes out of ``batch.reqs``, a waiting
queue, ``chunked_req``; its parameter is annotated; it is asked for two of the fields nobody else has). The name has to be one the class has, or one that somebody puts there (``x.name = ``, ``setattr``). Of a variable that is only
called like a request (``req``, ``creq``, one of ``reqs``) less is known, there are others of that name: it is enough that anything in the program has such a field. A name that is neither stands in :data:`KNOWN` with a reason, or
the test is red. Self-tests with stand-ins of their own inside the program put nothing there. CPU only, no model."""
from __future__ import annotations

import ast
import os
import re
from collections import defaultdict
from typing import Dict, Iterator, List, NamedTuple, Optional, Set, Tuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import pytest  # noqa: E402

from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from flliper.test.request_fields import own_fields, req_with  # noqa: E402

register_cpu_ci(est_time=90, suite="base-a-test-cpu")

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
PROGRAM = os.path.join(ROOT, "python", "flliper", "srt")

#: fields only a request has, and only a batch: two of them asked of a variable say what it is
ONLY = {
    "Req": {"origin_input_ids", "prefix_indices", "full_untruncated_fill_ids", "req_pool_idx", "extend_range", "kv_committed_len", "mamba_pool_idx", "host_hit_length", "retraction_count", "output_ids"},
    "ScheduleBatch": {"reqs", "extend_num_tokens", "forward_mode", "batch_is_full", "decoding_reqs", "filter_batch", "prepare_for_extend"},
}
#: where a request or a batch comes from, by the last name of an expression: what is looped over or taken by index, and single ones
LISTS = {"reqs", "waiting_queue", "can_run_list", "decoding_reqs"}
SINGLE = {"chunked_req": "Req", "running_batch": "ScheduleBatch", "last_batch": "ScheduleBatch", "cur_batch": "ScheduleBatch"}
#: called like a request, and nothing else says what it is; called like the batch of the model's side (``ForwardBatch``), which carries the requests as well
CALLED = re.compile(r"^_*(c|chunked_)?req$")
FORWARD = re.compile(r"^_*(forward_batch|fb)$")
LIKE, ANYBODY = "Req?", "*"
ASKS = ("getattr", "hasattr")

#: (class, field, file) -> why it may be asked for there although nobody has it
KNOWN: Dict[Tuple[str, str, str], str] = {
    ("Req", "extend_input_len", "managers/pp_admission_congruence.py"): "the stand-ins of three tests hand the length over under this name; a real request has none, and what is worked out right behind it is used",
    ("Req", "fill_ids", "speculative/dflash_draft_kv_producer.py"): "the second of three sources, for the stand-ins of its tests; a real request has answered get_fill_ids() in front of it",
    ("Req", "mamba", "pdflip/p_layer_split_runtime.py"): "its ctx.reqs are ReqSlot, a class of its own",
    ("Req", "pos", "pdflip/p_layer_split_runtime.py"): "its ctx.reqs are ReqSlot, a class of its own",
    ("Req", "is_holding_kv", "managers/scheduler_components/invariant_checker.py"): "asked of a session's slot, which has a row of its own like a request",
    ("ScheduleBatch", "n", "formhp_pdv100_adopt.py"): "behind the question for its reqs: a stand-in of the tests that only knows how many there are",
    (LIKE, "is_inference", "pdflip/vision_rank_runner.py"): "asked of a tensor (torch)",
    (LIKE, "_pdflip_window_open", "managers/phase_flip_draft_bootstrap.py"): "the change of phases inside one process: nobody opens such a window any more, and it goes as a whole",
    (LIKE, "seat_row", "formhp_kvstream.py"): "a hint nobody gives; the pool's seat_row_of answers behind it",
}


class Read(NamedTuple):
    owner: str
    name: str           # (``=NAME``: a constant of another module, :func:`missing` knows it)
    where: str
    silent: bool        # (a default, a hasattr, an except around it: a name that is not there makes no noise)


def _peeled(node: ast.AST) -> ast.AST:
    """``list(x)``, ``enumerate(x)``, ``x[:n]``, ``x or ()``, ``reversed(x)`` -> x."""
    while True:
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("list", "tuple", "enumerate", "reversed", "sorted", "iter") and node.args:
            node = node.args[0]
        elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
            node = node.value
        elif isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
            node = node.values[0]
        else:
            return node


def _last(node: ast.AST) -> str:
    """``a.b.c`` and ``getattr(a.b, "c", None)`` -> c; anything else: ''."""
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr" and len(node.args) > 1 and isinstance(node.args[1], ast.Constant):
        return str(node.args[1].value)
    return ""


def _said(note: Optional[ast.AST]) -> str:
    """The class an annotation names: ``Req``, ``"Req"``, ``Optional[Req]``; '' = another one or none."""
    if isinstance(note, ast.Subscript) and isinstance(note.value, ast.Name) and note.value.id == "Optional":
        note = note.slice
    name = note.id if isinstance(note, ast.Name) else note.value if isinstance(note, ast.Constant) and isinstance(note.value, str) else ""
    name = re.sub(r"^Optional\[(.*)\]$", r"\1", str(name))
    return name if name in ONLY else ""


def _names(target: ast.AST) -> List[str]:
    return [n.id for n in ast.walk(target) if isinstance(n, ast.Name)]


def _strings(tree: ast.Module) -> Dict[str, str]:
    """The module's own constants: ``MARK_ATTR = "_formhp_mark"``."""
    out = {}
    for n in tree.body:
        if isinstance(n, (ast.Assign, ast.AnnAssign)) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str):
            for t in n.targets if isinstance(n, ast.Assign) else [n.target]:
                if isinstance(t, ast.Name):
                    out[t.id] = n.value.value
    return out


def _functions(tree: ast.Module) -> Iterator[ast.AST]:
    """The outermost functions and methods; what is nested belongs to the one around it."""
    todo = list(tree.body)
    while todo:
        n = todo.pop(0)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield n
        elif isinstance(n, ast.ClassDef):
            todo.extend(n.body)
        elif isinstance(n, (ast.If, ast.Try, ast.With)):
            todo.extend(x for f in ("body", "orelse", "finalbody") for x in getattr(n, f, []) or [])
            todo.extend(x for h in getattr(n, "handlers", []) or [] for x in h.body)


def _kinds(nodes: List[ast.AST]) -> Dict[str, str]:
    """{variable: class} of a function, by where it comes from and by what it is asked for."""
    said: Dict[str, Set[str]] = defaultdict(set)
    asked: Dict[str, Set[str]] = defaultdict(set)
    other: Set[str] = set()                                          # (bound to something else as well: nothing is said of it)
    like: Set[str] = set()                                           # (one of ``reqs``)

    def came(target: ast.AST, value: ast.AST, loop: bool) -> None:
        core = _peeled(value)
        names = _names(target)
        if loop:
            if isinstance(target, ast.Tuple) and isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "enumerate":
                other.update(names[:1])
                names = names[1:]
            if isinstance(core, ast.Name) and re.search(r"(^|_)reqs$", core.id):
                like.update(names)
                return
            kind = "Req" if _last(core) in LISTS else ""
        elif isinstance(core, ast.Subscript):
            kind = "Req" if _last(_peeled(core.value)) in LISTS else ""
        elif isinstance(core, ast.Call) and isinstance(core.func, ast.Attribute) and core.func.attr == "init_new" and isinstance(core.func.value, ast.Name):
            kind = core.func.value.id if core.func.value.id in ONLY else ""
        else:
            kind = SINGLE.get(_last(core), "")
        for n in names:
            if kind:
                said[n].add(kind)
            elif not (isinstance(value, ast.Constant) and value.value is None):
                other.add(n)

    for n in nodes:
        if isinstance(n, (ast.For, ast.AsyncFor, ast.comprehension)):
            came(n.target, n.iter, True)
        elif isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name):
                    came(t, n.value, False)
                elif isinstance(t, ast.Tuple):
                    other.update(_names(t))
        elif isinstance(n, ast.NamedExpr):
            came(n.target, n.value, False)
        elif isinstance(n, ast.arg):
            if _said(n.annotation):
                said[n.arg].add(_said(n.annotation))
        elif isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name):
            asked[n.value.id].add(n.attr)
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ASKS and len(n.args) > 1 and isinstance(n.args[0], ast.Name) and isinstance(n.args[1], ast.Constant):
            asked[n.args[0].id].add(str(n.args[1].value))
    out = {}
    for v in set(said) | set(asked):
        by = said.get(v, set())
        if len(by) == 1 and v not in other:
            out[v] = next(iter(by))
        elif not by and v not in ("self", "cls"):
            fits = [k for k, only in ONLY.items() if len(only & asked[v]) >= 2]
            if fits == ["Req"] or fits == ["ScheduleBatch"] and "reqs" in asked[v] and not FORWARD.match(v):
                out[v] = fits[0]
            elif not fits and (CALLED.match(v) or v in like or ONLY["Req"] & asked[v]):
                out[v] = LIKE
    return out


def _swallowed(nodes: List[ast.AST]) -> Set[int]:
    """What stands inside a ``try`` whose ``except`` takes an AttributeError as well."""
    out: Set[int] = set()
    for n in nodes:
        if isinstance(n, ast.Try):
            caught = [c for h in n.handlers for c in (h.type.elts if isinstance(h.type, ast.Tuple) else [h.type])]
            if any(c is None or isinstance(c, ast.Name) and c.id in ("Exception", "BaseException", "AttributeError") for c in caught):
                out.update(id(x) for b in n.body for x in ast.walk(b))
    return out


def _has_stand_ins(nodes: List[ast.AST]) -> bool:
    """A self-test: it makes its own requests."""
    for n in nodes:
        if isinstance(n, ast.ClassDef):
            return True
        if isinstance(n, ast.Call) and (_called(n) == "SimpleNamespace" or _called(n) == "type" and len(n.args) == 3):
            return True
    return False


def _called(n: ast.Call) -> str:
    return n.func.id if isinstance(n.func, ast.Name) else n.func.attr if isinstance(n.func, ast.Attribute) else ""


def _given(n: ast.AST) -> Tuple[str, str]:
    """(variable, field) of ``x.field = `` and ``x[0].field = ``; ('', '') = something else."""
    if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store):
        base = n.value.value if isinstance(n.value, ast.Subscript) else n.value
        return base.id if isinstance(base, ast.Name) else "", n.attr
    return "", ""


def scan(source: str, where: str) -> Tuple[List[Read], Set[Tuple[str, str]], Dict[str, str]]:
    """(what is asked of requests and batches in this file, what is put on them -- under :data:`ANYBODY` what anything has at all --, the file's own constants)."""
    tree = ast.parse(source)
    consts, reads, puts, stand_ins = _strings(tree), [], set(), set()

    def name_of(node: ast.AST) -> str:
        if isinstance(node, ast.Constant):
            return str(node.value)
        last = node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else ""
        return consts.get(last) or ("=" + last if last.isupper() else "")

    for fn in _functions(tree):
        nodes = list(ast.walk(fn))
        mine = _has_stand_ins(nodes)
        if mine and re.search(r"self_?test|simulat|dry", fn.name):
            stand_ins.update(map(id, nodes))
        kinds = _kinds(nodes)
        for x, name in map(_given, nodes if not mine else ()):
            if x in kinds or CALLED.match(x):
                puts.add((kinds.get(x, LIKE), name))
        if not kinds:
            continue
        quiet = _swallowed(nodes)
        for n in nodes:
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in kinds:
                if isinstance(n.ctx, ast.Load) and (kinds[n.value.id] != LIKE or id(n) in quiet):      # (what is asked aloud of something of that name fails by itself where it is not there)
                    reads.append(Read(kinds[n.value.id], n.attr, f"{where}:{n.lineno}", id(n) in quiet))
            elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and len(n.args) > 1 and isinstance(n.args[0], ast.Name) and n.args[0].id in kinds:
                k, name = kinds[n.args[0].id], name_of(n.args[1])
                if name and n.func.id in ASKS:
                    reads.append(Read(k, name, f"{where}:{n.lineno}", n.func.id == "hasattr" or len(n.args) > 2))
                elif name and n.func.id == "setattr" and not mine:
                    puts.add((k, name))
    for n in ast.walk(tree):                                         # what anything here has or is given, the self-tests' stand-ins left out
        if id(n) in stand_ins:
            continue
        if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store):
            puts.add((ANYBODY, n.attr))
        elif isinstance(n, ast.ClassDef):
            for x in n.body:
                if isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    puts.add((ANYBODY, x.name))
                elif isinstance(x, (ast.Assign, ast.AnnAssign)):
                    puts.update((ANYBODY, t.id) for t in (x.targets if isinstance(x, ast.Assign) else [x.target]) if isinstance(t, ast.Name))
        elif isinstance(n, ast.Call) and _called(n) == "setattr" and len(n.args) > 1 and name_of(n.args[1]):
            puts.add((ANYBODY, name_of(n.args[1])))
        elif isinstance(n, ast.Call) and _called(n) == "SimpleNamespace":        # (something the program itself makes to stand for a request)
            puts.update((LIKE, a.arg) for a in n.keywords if a.arg)
    return reads, puts, consts


def missing() -> Dict[Tuple[str, str, str], List[Read]]:
    from flliper.srt.managers.schedule_batch import Req, ScheduleBatch

    reads: List[Read] = []
    puts: Set[Tuple[str, str]] = set()
    known: Dict[str, Set[str]] = defaultdict(set)
    for d, _sub, files in os.walk(PROGRAM):
        for f in sorted(files):
            if f.endswith(".py"):
                p = os.path.join(d, f)
                with open(p, encoding="utf-8") as fh:
                    r, w, c = scan(fh.read(), os.path.relpath(p, PROGRAM))
                reads += r
                puts |= w
                for k, v in c.items():
                    known[k].add(v)

    def names(name: str) -> Set[str]:
        return known.get(name[1:], set()) if name.startswith("=") else {name}

    req = set(own_fields(Req))
    has: Dict[str, Set[str]] = {"Req": req, LIKE: req, "ScheduleBatch": set(own_fields(ScheduleBatch)), ANYBODY: set()}
    for k, name in puts:
        has[k] |= names(name)
    out: Dict[Tuple[str, str, str], List[Read]] = defaultdict(list)
    for r in reads:
        asked = names(r.name)
        # a name with a leading underscore is a mark, one that is kept in a constant as well: it is enough that somebody sets it, whatever he calls the request there
        there = has[r.owner] | (has[ANYBODY] if r.owner == LIKE or r.name.startswith(("_", "=")) else set())
        if asked and not asked & there:
            out[r.owner, "|".join(sorted(asked)), r.where.rsplit(":", 1)[0]].append(r)
    return dict(out)


def test_every_field_that_is_read_is_there():
    found = missing()
    new = {k: v for k, v in found.items() if k not in KNOWN}
    assert not new, "nobody has or sets these fields, a default hides it:\n" + "\n".join(f"  {k}.{n}: {', '.join(r.where for r in v[:6])}" for (k, n, _f), v in sorted(new.items()))
    gone = sorted(k for k in KNOWN if k not in found)
    assert not gone, f"these exceptions are needed no more, take them out: {gone}"
    assert all(len(why) > 20 for why in KNOWN.values()), "every exception says why"


def test_what_the_scan_knows_of_a_request():
    """The very lines that were wrong, and neighbours that are right."""
    src = '''
MARK_ATTR = "_formhp_mark"
def one(req):
    return len(req.origin_input_ids) - len(req.prefix_indices) + int(getattr(req, "extend_input_len", 0) or 0)
def two(sched):
    cr = getattr(sched, "chunked_req", None)
    rows = 0 if cr is None else int(getattr(cr, "extend_input_len", 0) or 0)
    for i, r in enumerate(list(sched.waiting_queue or ())[:4]):
        setattr(r, MARK_ATTR, i)
    return rows, [getattr(q, MARK_ATTR, None) for q in sched.running_batch.reqs]
def three(batch):
    for r in batch.reqs:
        r._mine = batch.extend_num_tokens
    return batch.forward_mode, getattr(batch, "not_there", None)
def selftest():
    class R:
        extend_input_len = 0
    req = R()
    req.extend_input_len = 3
    req.origin_input_ids, req.prefix_indices = [], []
    return one(req)
def somebody_else(req):
    return getattr(req, "extend_input_len", None), req.rid
def caught(req):
    try:
        return int(req.extend_input_len)
    except Exception:
        return -1
def aloud(req):
    return req.get_header("x")
'''
    reads, puts, consts = scan(src, "x.py")
    assert consts == {"MARK_ATTR": "_formhp_mark"}
    asked = {(r.owner, r.name) for r in reads}
    assert len(reads) == len(set(reads))
    assert {("Req", "extend_input_len"), ("Req", "_formhp_mark"), ("ScheduleBatch", "not_there")} <= asked
    assert sorted((r.where, r.owner) for r in reads if r.name == "extend_input_len") == [("x.py:23", LIKE), ("x.py:26", LIKE), ("x.py:4", "Req"), ("x.py:7", "Req")]
    assert "get_header" not in {r.name for r in reads}, "a request of another kind"
    assert not [x for x in puts if x[1] == "extend_input_len"] and (ANYBODY, "_mine") in puts, "the self-test's stand-in is nobody"
    assert ("Req", "extend_input_len") not in puts and {("Req", "_formhp_mark"), ("Req", "_mine")} <= puts


@pytest.mark.parametrize("name", ["extend_range", "prefix_indices", "output_ids", "mamba_pool_idx", "rid", "set_extend_range", "finished"])
def test_what_a_request_has(name):
    from flliper.srt.managers.schedule_batch import Req

    assert name in own_fields(Req)


def test_a_stand_in_has_no_field_of_its_own():
    r = req_with(rid="a", origin_input_ids=[1, 2, 3], chunk=(1, 2), _formhp_mark=4)
    assert r.extend_range.length == 2 and r._formhp_mark == 4 and req_with().extend_range is None
    with pytest.raises(AttributeError, match="a request has no extend_input_len"):
        req_with(rid="a", extend_input_len=3)
    with pytest.raises(AttributeError):
        r.prefix_indices


def test_the_layer_split_reads_a_real_request():
    """Group P with ``--p-layer-split dynamic`` ended at its first prompt: this reader had no default that hid the missing field, and no test."""
    import dataclasses
    import types

    from flliper.srt.pdflip.p_layer_split_runtime import ctx_from_batch

    ctx = ctx_from_batch(types.SimpleNamespace(reqs=[req_with(rid="a", req_pool_idx=3, mamba_pool_idx=None, prefix_indices=[0] * 5, chunk=(5, 7))], out_cache_loc=None), None)
    assert dataclasses.astuple(ctx.reqs[0]) == ("a", 3, -1, 5, 7)


if __name__ == "__main__":
    for (k, n, _f), v in sorted(missing().items()):
        print(f"{k}.{n}  {len(v)}x  {'silent' if all(r.silent for r in v) else 'loud'}  {', '.join(r.where for r in v[:8])}")
