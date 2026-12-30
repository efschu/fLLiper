# SPDX-License-Identifier: Apache-2.0
"""A stand-in that is as the real thing wherever the test did not say otherwise.

``StandIn(Scheduler, ps=..., waiting_queue=[])`` has the fields it was given. Whatever else the code under test asks for comes from the class: a method, bound to the stand-in, a class value, or what ``__init__`` and the
``init_*`` methods set to a plain constant. A name the class does not have raises, as it would there: a field that was renamed is found by the test and not by a server."""
from __future__ import annotations

import ast
import copy
import functools
import inspect
import textwrap
import types
from typing import Any, Dict

_NOTHING = object()


@functools.lru_cache(maxsize=None)
def first_values(cls: type) -> Dict[str, Any]:
    """{field: constant} of every ``self.field = <constant>`` in ``__init__`` and the ``init_*`` methods of the class and those it is made from; the first one counts."""
    out: Dict[str, Any] = {}
    for c in cls.__mro__:
        if c is object:
            continue
        try:
            tree = ast.parse(textwrap.dedent(inspect.getsource(c)))
        except (OSError, TypeError, SyntaxError):
            continue
        for fn in (n for n in tree.body[0].body if isinstance(n, ast.FunctionDef) and (n.name == "__init__" or n.name.startswith("init_"))):
            for n in sorted((n for n in ast.walk(fn) if isinstance(n, (ast.Assign, ast.AnnAssign)) and n.value is not None), key=lambda n: n.lineno):
                try:
                    value = set() if ast.unparse(n.value) == "set()" else ast.literal_eval(n.value)
                except ValueError:
                    continue
                for t in n.targets if isinstance(n, ast.Assign) else [n.target]:
                    if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self":
                        out.setdefault(t.attr, value)
    return out


class StandIn(types.SimpleNamespace):
    def __init__(self, cls: type, **fields: Any) -> None:
        super().__init__(**fields)
        self.__dict__["_stands_for"] = cls

    def __getattr__(self, name: str) -> Any:          # (asked only for what is not there)
        cls = self.__dict__.get("_stands_for")
        if cls is None or name.startswith("__"):
            raise AttributeError(name)
        found = inspect.getattr_static(cls, name, _NOTHING)
        if found is not _NOTHING:
            return found.__get__(self, cls) if hasattr(found, "__get__") else found
        if name in first_values(cls):
            value = self.__dict__[name] = copy.copy(first_values(cls)[name])
            return value
        raise AttributeError(f"{cls.__name__} has no {name}")
