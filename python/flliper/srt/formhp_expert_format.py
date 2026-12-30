# SPDX-License-Identifier: Apache-2.0
"""formhp-expfmt-1030: compatibility name of Form B's expert-format layer -- the package is :mod:`flliper.srt.expfmt`
(descriptor / record / registry / entry / formats). Every public name (and, through ``__getattr__``, every module-level name of
``expfmt.entry``) is re-exported here, so ``formhp_expert_format.current()`` and ``expfmt.current()`` are the same state."""

from __future__ import annotations

from flliper.srt.expfmt import *  # noqa: F401,F403
from flliper.srt.expfmt import __all__  # noqa: F401
from flliper.srt.expfmt import entry as _entry


def __getattr__(name):
    return getattr(_entry, name)
