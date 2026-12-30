# SPDX-License-Identifier: Apache-2.0
"""Round 2: anti-drift support for `xchg_provider_smoke.py`'s BORROWED
production stubs (`_Stub`, `_LegStub`).

THE DRIFT (why this module exists, precedent: BAR1 transport stub
audit, `27c1791941`, `test/registered/unit/distributed/barlink_stub_support.
py`). `xchg_provider_smoke.py`'s own docstring states its rule: "the stub
BORROWS the real unbound methods rather than re-implementing them, so what
runs here is byte-for-byte the code the flip leg runs." That rule protects
the METHOD BODIES from drift -- a borrowed method can never diverge from the
real one, because it IS the real one. It does NOT protect the STUB's OWN
SURFACE: when a borrowed method starts calling a NEW `self.<name>` the stub
does not have, Python raises `AttributeError` -- and because every one of
`_pdflip_shadow_plan`'s callers wraps the whole derivation in `except
BaseException`, that `AttributeError` is caught, formatted into a string, and
returned as an ordinary "derivation failed" reason. The smoke's own `check()`
calls still catch this (a `plan is None` check fails), so THIS specific
class of drift is not silent -- but nothing FINDS it before the day it
happens, and nothing ROOT-CAUSES it once it does (a bare "AttributeError:
'_Stub' object has no attribute 'X'" names the symptom, not "a new production
method was added to this path").

("draft weights join the real exchange") added exactly this: `_pdflip_
shadow_plan` now calls `self._pdflip_xchg_draft_plan_or_none(...)` directly,
`_Stub` never borrowed it, and section [1] of the smoke started failing --
found by reading the output, not by any check built for the
purpose. THIS is the stub-drift class, and the fix shape is the
SAME one used: not a bigger stub, an AUDIT -- every `self.<name>` the
REAL production path (transitively) reads must be either provided by the
stub or listed here with a reason. A new call turns the audit RED naming
it; a call the production code drops turns its stale exclusion RED the same
way.

WHY THIS IS A DIFFERENT SHAPE, NOT A COPY. AUDITS
`__init__`-ASSIGNED ATTRIBUTES (state a constructor sets) via a single
non-transitive AST walk of one method. This file audits `self.<name>` READS
(state and methods a call GRAPH touches) via a walk that is TRANSITIVE: the
production entry point calls other production methods on the SAME class,
and those may call further ones, so `self_reads_reachable` follows any
discovered name that is itself a method DEFINED ON THE REAL CLASS, and
stops at anything that is not (a plain instance attribute, or a name the
real code never actually holds as a callable).

A GETATTR-DEFAULT READ IS INVISIBLE TO THIS AUDIT, ON PURPOSE. `getattr(
self, "draft_worker", None)` and `_pdflip_identity(self, "_pdflip_group_name",
"")`-style calls pass the attribute NAME as a plain string argument, not as
`self.draft_worker`/`self._pdflip_group_name` AST attribute syntax -- so they
never match the `ast.Attribute(value=Name("self"))` pattern this walk
looks for. That is exactly the right scope: a `getattr`-guarded read
already tolerates absence by construction (the real code supplies its own
default), so a stub missing that name cannot raise the way a direct
`self.X` access can. Auditing THOSE too would produce an ever-growing
exclusion table for names that were never actually a risk.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from typing import Sequence, Set


def self_reads_reachable(cls: type, entry_names: Sequence[str]) -> Set[str]:
    """Every `self.<name>` DIRECT READ (AST `Load`, never a `getattr(self,
    "name", ...)` call -- see the module docstring) reachable from
    `entry_names`' methods on `cls`, expanded TRANSITIVELY through any such
    name that is itself a method DEFINED ON `cls`.

    Walks `cls`'s OWN methods -- the REAL class, never the stub -- so a
    name the stub happens to lack does not prematurely end the walk: the
    whole point is to discover what the REAL call graph touches regardless
    of what any particular stub currently provides.

    A method that is called by the name of the class (``Cls.<name>(self, ...)``)
    is walked as well: the stub need not have it, what its body reads it does.
    """
    seen_methods: Set[str] = set()
    required: Set[str] = set()
    queue = list(entry_names)
    while queue:
        name = queue.pop()
        if name in seen_methods:
            continue
        seen_methods.add(name)
        member = cls.__dict__.get(name)
        if member is None:
            member = getattr(cls, name, None)
        if not (inspect.isfunction(member) or inspect.ismethod(member)):
            continue
        try:
            src = textwrap.dedent(inspect.getsource(member))
            tree = ast.parse(src)
        except (OSError, TypeError, SyntaxError):
            # A member this file cannot read the source of (e.g. a C
            # extension) cannot be walked further; it is not silently
            # dropped from `required` -- the CALLER that reached it already
            # added its name -- only its OWN body is unexamined.
            continue
        for node in ast.walk(tree):
            if (isinstance(node, ast.Attribute)
                    and isinstance(node.value, ast.Name)
                    and node.value.id == cls.__name__):
                queue.append(node.attr)
            if not (isinstance(node, ast.Attribute)
                    and isinstance(node.ctx, ast.Load)
                    and isinstance(node.value, ast.Name)
                    and node.value.id == "self"):
                continue
            attr = node.attr
            required.add(attr)
            if attr in seen_methods:
                continue
            sub = cls.__dict__.get(attr)
            if sub is None:
                sub = getattr(cls, attr, None)
            if inspect.isfunction(sub) or inspect.ismethod(sub):
                queue.append(attr)
    return required


#: What the audited way reads and the stub does not have, each with its reason.
#: The stubs take every method and every field with a default from the real
#: class (scripts/pdflip/xchg_stub.py), so only a field WITHOUT a default can
#: stand here: the class gets those from its scheduler.
#:
#: `_LegStub` (`_pdflip_xchg_bounce_leg`):
LEGSTUB_EXCLUSIONS = {
    "tp_worker": (
        "field without a default, read for the address books. Reached only "
        "through the real `_pdflip_seq_lane_descs`, which the stub overrides; "
        "dead for this caller."),
}

#: `_Stub` (`_pdflip_shadow_plan`) of xchg_provider_smoke.py: it sets the one
#: such field the way reads (`tp_worker`).
STUB_EXCLUSIONS: dict = {}

#: `_Stub` of xchg_leg_replay.py: it sets both workers.
LEG_REPLAY_STUB_EXCLUSIONS: dict = {}
