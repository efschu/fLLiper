# SPDX-License-Identifier: Apache-2.0
"""What the two desk scripts of the weight exchange (xchg_leg_replay.py, xchg_provider_smoke.py) put in the place of the scheduler's manager."""

from __future__ import annotations

import dataclasses
import inspect


def borrow_all(stub, cls) -> None:
    """The real methods of ``cls`` that the class of ``stub`` has no answer of its own for, and the fields of ``cls`` as they are before
    anything has happened. All of them and not a list by hand: such a list is out of date with the next method the exchange calls.
    What ``cls`` has no default for (its workers) stays the stub's own business."""
    own = vars(type(stub))
    for name, member in vars(cls).items():
        if not name.startswith("__") and name not in own and (inspect.isfunction(member) or isinstance(member, staticmethod)):
            setattr(type(stub), name, member)
    for f in dataclasses.fields(cls):
        if f.name in vars(stub) or f.name in own:
            continue
        if f.default is not dataclasses.MISSING:
            setattr(stub, f.name, f.default)
        elif f.default_factory is not dataclasses.MISSING:
            setattr(stub, f.name, f.default_factory())
