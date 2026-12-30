# SPDX-License-Identifier: Apache-2.0
"""formhp-oomfix-1109 F5 ((b)): the defect class "record_stream under the pass pool's route" is closed by a rule.

Under the pass pool's route (torch < 2.13) every ``Tensor.record_stream``'d free is parked until the pass ends: 230bq put payload (0.376 MiB/row), 230v7x9 device-collect
landing buffers (0.94 MiB/row, OOM on the 5090 twice). The fix pattern is :mod:`formhp_pendfree` (hold -> release after the last read is queued); ``record_stream`` stays only
in the ``if tk is None:`` branch (switch off / capture). This test walks the AST of the prefill-path files and reds a NEW bare ``record_stream``:

  * allowed: inside an ``if <tk> is None`` whose ``<tk>`` is assigned from a ``*.hold(...)`` call of the same function (the fallback of a hold);
  * allowed (rsrest-1109): inside a ``with <...outside_route...>(...)`` block -- the pass's route is SUSPENDED there (formhp_pfpool._outside_route): free() only
    inserts events (no deferred_blocks parking); the block returns at the next malloc with no capture underway (the re-allocation that follows in the same window, else the
    pass's end) -- true only where such a malloc follows (formhp_cold_stream.ca_release_slots / _ca_take_slot);
  * allowed: the named EXCEPTIONS below -- each with its reason; an exception that no longer exists is red as well (the list cannot rot);
  * everything else: red, naming file / function / line.

CPU only, no torch needed for the scan. Semgrep form: devtools/semgrep/record_stream_under_pool_route.yml.
"""

from __future__ import annotations

import ast
import os
from typing import Dict, List, Optional, Set, Tuple

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 4), "python", "flliper", "srt"))
FILES = ("layers/moe/formhp_exchange.py", "formhp_worker_forward.py", "formhp_devorder.py", "layers/moe/formhp_cold_stream.py")

#: (file, enclosing function) -> why a bare record_stream stays. Under torch 2.11 a record_stream'd free is parked while ANY pool route stands, whichever stream allocated the
#: block (review oomfix-1109). rsrest-1109 converted ``_pull_finish`` / ``_inbox_to_device`` (formhp_pendfree via ``_dc_hold_consumed``, the caller releases after its adds)
#: and ``ca_release_slots`` (the release runs in the suspended route) -- they are no longer exceptions. (review H4: ``_compact_read``'s ridx is held through the caller's ticket list too.) What stays, with its reason:
EXCEPTIONS: Dict[Tuple[str, str], str] = {
    ("layers/moe/formhp_cold_stream.py", "_plan_handoff_take"): "the plan-ahead hand-off (formhp-creditwait-1109): the plan tensors (pos_lut int64 + sg/sd fp32, <= ~0.5 MiB per layer) MUST be marked used by the consuming stream -- without it the put stream rewrote the block before the clone read it (garbage positions, device assert); the parked bytes are bounded by that size per pass and the consume runs in the MoE window of the host card's pass",
}


def _in_outside_route(fn: ast.AST, call: ast.Call) -> bool:
    """The call sits in a ``with <expr containing outside_route>:`` block of ``fn``."""
    for n in ast.walk(fn):
        if isinstance(n, ast.With):
            if any("outside_route" in ast.dump(it.context_expr) for it in n.items) and any(c is call for b in n.body for c in ast.walk(b)):
                return True
    return False


def _is_none_test_of(test: ast.AST, name: str) -> bool:
    if isinstance(test, ast.Compare) and isinstance(test.left, ast.Name) and test.left.id == name and len(test.ops) == 1 \
            and isinstance(test.ops[0], ast.Is) and isinstance(test.comparators[0], ast.Constant) and test.comparators[0].value is None:
        return True
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        return any(_is_none_test_of(v, name) for v in test.values)
    return False


def _hold_names(fn: ast.AST) -> Set[str]:
    out: Set[str] = set()
    for n in ast.walk(fn):
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Attribute) and n.value.func.attr == "hold":
            for t in n.targets:
                if isinstance(t, ast.Name):
                    out.add(t.id)
    return out


class _Scan(ast.NodeVisitor):
    def __init__(self) -> None:
        self.stack: List[ast.AST] = []
        self.names: List[str] = []
        self.hits: List[Tuple[str, int, bool]] = []   # (qualname, line, in a hold's None branch)

    def _func(self, node: ast.AST) -> None:
        self.names.append(node.name)  # type: ignore[attr-defined]
        self.stack.append(node)
        self.generic_visit(node)
        self.stack.pop()
        self.names.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = _func

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.names.append(node.name)
        self.stack.append(node)
        self.generic_visit(node)
        self.stack.pop()
        self.names.pop()

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Attribute) and node.func.attr == "record_stream":
            fn = next((s for s in reversed(self.stack) if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))), None)
            ok = False
            if fn is not None:
                holds = _hold_names(fn)
                ok = any(_in_none_branch(fn, node, h) for h in holds) or _in_outside_route(fn, node)
            self.hits.append((".".join(self.names), node.lineno, ok))
        self.generic_visit(node)


def _in_none_branch(fn: ast.AST, call: ast.Call, name: str) -> bool:
    for n in ast.walk(fn):
        if isinstance(n, ast.If) and _is_none_test_of(n.test, name):
            for b in n.body:
                if any(c is call for c in ast.walk(b)):
                    return True
    return False


def scan(source: str) -> List[Tuple[str, int, bool]]:
    s = _Scan()
    s.visit(ast.parse(source))
    return s.hits


def _violations(rel: str, source: str) -> List[str]:
    out = []
    for qual, line, ok in scan(source):
        if ok or (rel, qual) in EXCEPTIONS:
            continue
        out.append(f"{rel}:{line} {qual}: a bare record_stream (use formhp_pendfree.hold / release; record_stream only in the `if tk is None:` branch)")
    return out


def test_no_bare_record_stream_on_the_prefill_paths():
    bad: List[str] = []
    for rel in FILES:
        with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
            bad += _violations(rel, f.read())
    assert not bad, "\n".join(bad)


def test_the_exception_list_is_alive_and_justified():
    seen: Set[Tuple[str, str]] = set()
    for rel in FILES:
        with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
            for qual, _line, ok in scan(f.read()):
                if not ok:
                    seen.add((rel, qual))
    stale = sorted(set(EXCEPTIONS) - seen)
    assert not stale, f"exceptions without a bare record_stream any more (delete them): {stale}"
    assert all(len(why) > 40 for why in EXCEPTIONS.values())


def test_the_two_known_fix_helpers_are_the_hold_fallback_form():
    hits: Dict[str, bool] = {}
    for rel, fn in (("layers/moe/formhp_exchange.py", "_dc_hold"), ("layers/moe/formhp_exchange.py", "_dc_hold_consumed"), ("formhp_worker_forward.py", "_hold_put_payload")):
        with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
            for qual, _line, ok in scan(f.read()):
                if qual == fn:
                    hits[fn] = ok
    assert hits == {"_dc_hold": True, "_dc_hold_consumed": True, "_hold_put_payload": True}, hits


def test_mutant_a_new_bare_record_stream_is_red():
    src = "def land(part, cur):\n    part.record_stream(cur)\n"
    assert _violations("layers/moe/formhp_exchange.py", src), "the rule must bite on a bare record_stream"


def test_mutant_a_record_stream_outside_the_none_branch_of_the_hold_is_red():
    src = ("def f(part, cur):\n    tk = _pendfree.hold([part], [cur])\n    part.record_stream(cur)\n    return tk\n")
    assert _violations("formhp_worker_forward.py", src)


def test_a_record_stream_inside_the_suspended_route_passes_outside_it_is_red():
    inside = "def rel(self, g, cs):\n    with self._ca_outside_route():\n        g.record_stream(cs)\n"
    outside = "def rel(self, g, cs):\n    with self._ca_outside_route():\n        pass\n    g.record_stream(cs)\n"
    assert _violations("layers/moe/formhp_cold_stream.py", inside) == []
    assert _violations("layers/moe/formhp_cold_stream.py", outside)


def test_the_hold_fallback_forms_pass():
    src = ("def f(part, cur):\n    tk = _pendfree.hold([part], [cur])\n    if tk is None:\n        part.record_stream(cur)\n    return tk\n"
           "def g(parts, cur):\n    tk = _pendfree.hold(parts, [cur])\n    if tk is None and cur is not None:\n        for t in parts:\n            t.record_stream(cur)\n")
    assert _violations("formhp_worker_forward.py", src) == []


def test_the_semgrep_form_exists_and_names_the_same_files():
    p = os.path.join(ROOT, *([".."] * 3), "devtools", "semgrep", "record_stream_under_pool_route.yml")
    with open(p, encoding="utf-8") as f:
        txt = f.read()
    assert "htsglang-record-stream-under-pool-route" in txt and "$T.record_stream($S)" in txt
    assert all(os.path.basename(x) in txt for x in FILES)
