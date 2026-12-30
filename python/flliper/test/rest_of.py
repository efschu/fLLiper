# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1224: a stand-in answers for what it names itself and is the real class for the rest.

WHY. A stand-in that lists "the surface this function touches" is right on the day it is written. The function learns a call, the stand-in
does not, the test dies with ``AttributeError: '_Fake' object has no attribute ...`` before its first check -- and from then on it stands in the
lists as "red before, too", while nobody watches what it was written for. 24.12.: 41 tests of the caches and the scheduler were red that way.

``class _Fake(RestOf): REAL = "flliper.srt.mem_cache.unified_radix_cache:UnifiedRadixCache"`` -- a method the stand-in does not have is taken
from the real class and bound to the stand-in; data the stand-in does not have stays an AttributeError with its name."""
from __future__ import annotations

import importlib
import inspect
import types


class RestOf:
    REAL = ""      # "module:Class"

    def __getattr__(self, name: str):
        if name.startswith("__"):
            raise AttributeError(name)
        module, cls = type(self).REAL.split(":")
        real = getattr(importlib.import_module(module), cls)
        try:
            raw = inspect.getattr_static(real, name)
        except AttributeError:
            raise AttributeError(f"neither {type(self).__name__} nor {cls} has {name!r} (data the stand-in must set itself)") from None
        if isinstance(raw, staticmethod):
            return raw.__func__
        if isinstance(raw, classmethod):
            return types.MethodType(raw.__func__, real)
        if isinstance(raw, property):
            return raw.fget(self)
        return types.MethodType(raw, self) if inspect.isfunction(raw) else raw
