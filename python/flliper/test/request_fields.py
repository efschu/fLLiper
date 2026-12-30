# SPDX-License-Identifier: Apache-2.0
"""A request for a test that needs a few of its fields and not the whole of it.

A stand-in with fields somebody made up goes on passing when the real request has lost one of them: the readers of ``extend_input_len`` were green for as long as the stand-ins had it, and read nothing in a server. ``req_with`` hands
out the real class with the given fields only. One it does not have cannot be given, and one that was not given cannot be read."""
from __future__ import annotations

import ast
import functools
import inspect
import textwrap
from typing import Any, FrozenSet


@functools.lru_cache(maxsize=None)
def own_fields(cls: type) -> FrozenSet[str]:
    """What the class has itself: methods, properties, annotated and default fields, and every ``self.x = `` of its methods."""
    out = set(dir(cls))
    for c in cls.__mro__:
        if c is object:
            continue
        out |= set(getattr(c, "__annotations__", {}) or {})
        try:
            tree = ast.parse(textwrap.dedent(inspect.getsource(c)))
        except (OSError, TypeError, SyntaxError):
            continue
        out |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store) and isinstance(n.value, ast.Name) and n.value.id == "self"}
    return frozenset(out)


def req_with(**fields: Any) -> Any:
    """A ``Req`` with these fields; ``chunk=(start, tokens)`` is its ``extend_range``. A name that begins with ``_`` is one that somebody puts there and is taken as it is."""
    from flliper.srt.managers.schedule_batch import Req
    from flliper.srt.utils.common import Range

    if "chunk" in fields:
        at, n = fields.pop("chunk")
        fields["extend_range"] = Range(at, at + n)
    made_up = sorted(k for k in fields if not k.startswith("_") and k not in own_fields(Req))
    if made_up:
        raise AttributeError(f"a request has no {', '.join(made_up)}")
    r = Req.__new__(Req)
    r.__dict__.update({"extend_range": None, **fields})
    return r
