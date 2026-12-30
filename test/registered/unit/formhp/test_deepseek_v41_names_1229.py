# SPDX-License-Identifier: Apache-2.0
"""One name, one thing. A class of DeepSeek-V4.1's modules that binds a name twice has only the last one: a field hides a method of the same name, and nothing says so before somebody calls it. The same where a class begins with a
name of one kind and its instance gives it to another. Both came out of merging branches that did not know of each other, without a conflict in the text."""
import ast
import os
import textwrap

import pytest

from flliper.srt import formhp_rounds_ahead
from flliper.srt.models import deepseek_v41
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

FOLDER = os.path.dirname(os.path.abspath(deepseek_v41.__file__))
FILES = sorted(os.path.join(FOLDER, f) for f in os.listdir(FOLDER) if f.startswith("deepseek_v41") and f.endswith(".py")) + [os.path.abspath(formhp_rounds_ahead.__file__)]
#: what an annotation is made of: the first word tells the kind
KIND = lambda a: ast.unparse(a).replace("Optional[", "").split("[")[0].strip("\"'] ")  # noqa: E731


def twice(tree):
    """(class, name, what of it) of every name with two meanings."""
    for c in (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)):
        first, kinds = {}, {}
        for n in c.body:
            for name in [n.name] if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else [t.id for t in (n.targets if isinstance(n, ast.Assign) else [n.target] if isinstance(n, ast.AnnAssign) else []) if isinstance(t, ast.Name)]:
                decorated = {ast.unparse(d).split(".")[-1] for d in getattr(n, "decorator_list", ())}
                if name in first and not decorated & {"setter", "deleter", "getter", "overload"}:
                    yield c.name, name, f"lines {first[name]} and {n.lineno}"
                first[name] = n.lineno
                if isinstance(n, ast.AnnAssign):
                    kinds[name] = KIND(n.annotation)
        defs = [n for n in c.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        methods = {n.name for n in defs} - {n.name for n in defs if any(ast.unparse(d).endswith(".setter") for d in n.decorator_list)}
        for n in ast.walk(c):
            for t in n.targets if isinstance(n, ast.Assign) else [n.target] if isinstance(n, ast.AnnAssign) else []:
                if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self":
                    if t.attr in methods and not isinstance(getattr(n, "value", None), (ast.Attribute, ast.Name, ast.Lambda, ast.Call)):
                        yield c.name, t.attr, f"a method, and a field in line {n.lineno}"
                    if isinstance(n, ast.AnnAssign) and t.attr in kinds and "Any" not in (kinds[t.attr], KIND(n.annotation)) and kinds[t.attr] != KIND(n.annotation):
                        yield c.name, t.attr, f"{kinds[t.attr]} in the class, {KIND(n.annotation)} in line {n.lineno}"


@pytest.mark.parametrize("path", FILES, ids=lambda p: os.path.basename(p)[:-3])
def test_a_name_means_one_thing(path):
    with open(path, encoding="utf-8") as f:
        assert list(twice(ast.parse(f.read()))) == []


def test_what_it_sees():
    def said(body):
        return [(name, what.split(" ")[0]) for _c, name, what in twice(ast.parse("class A:\n" + textwrap.indent(textwrap.dedent(body), "    ")))]

    assert said("def kept(self): pass\nkept: Optional[Dict] = None") == [("kept", "lines")]                     # a field over a method
    assert said("handed: List[int] = []\ndef __init__(self):\n    self.handed: Dict[str, int] = {}") == [("handed", "List")]
    assert said("def out(self): pass\ndef __init__(self):\n    self.out = None") == [("out", "a")]
    assert said("x: Optional[int] = None\ndef __init__(self):\n    self.x: int = 3\n    self.y = 1\n    self.z = 0\n@property\ndef z(self): pass\n@z.setter\ndef z(self, v): pass") == []
