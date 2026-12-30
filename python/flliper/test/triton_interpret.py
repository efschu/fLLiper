"""Test helper: run the Triton kernels of a CPU unit test module through the Triton INTERPRETER whatever the import order of the pytest run.

Triton decides at DECORATION time whether ``@triton.jit`` builds a compiled-mode ``JITFunction`` or an ``InterpretedFunction`` (``knobs.runtime.interpret``,
the env ``TRITON_INTERPRET``). A test module that sets the env at import only helps when it is the first to import the kernel modules: in a combined run another
module (``layers/attention/test_qsa_*``, ...) imports them first, the kernels are compiled-mode, and every kernel call on a CPU tensor dies with
``RuntimeError: 0 active drivers`` -- 17 kvint8 / kvstream tests red in one combined run, green in each file alone (review 36). And the env set at import leaks
into every module collected after it.

``interpreted_kernels()`` scopes both: it sets ``TRITON_INTERPRET=1``, swaps every module-level compiled-mode kernel of the loaded ``flliper`` modules (and the ``@jit`` helpers of ``triton.language``) for an
``InterpretedFunction`` over the same Python function (one per kernel, so a kernel imported by name into several modules stays one object), and on exit puts the
kernels and the env back exactly as they were. Nothing is touched when the process already runs in interpreter mode (the env exported)."""
from __future__ import annotations

import os
import sys
from contextlib import contextmanager


@contextmanager
def interpreted_kernels():
    prev = os.environ.get("TRITON_INTERPRET")
    os.environ["TRITON_INTERPRET"] = "1"
    swapped = []
    try:
        from triton.runtime.interpreter import InterpretedFunction
        from triton.runtime.jit import JITFunction
    except Exception:  # noqa: BLE001 -- no triton: nothing to swap
        JITFunction = InterpretedFunction = None
    if JITFunction is not None:
        made = {}
        for name, mod in list(sys.modules.items()):
            # flliper's own kernels AND triton.language's standard helpers (tl.max, tl.sum, ... are ``@jit`` too): an interpreted kernel cannot call a
            # compiled-mode helper ("Cannot call @triton.jit'd outside of the scope of a kernel")
            if not (name.startswith("flliper.") or name == "triton.language" or name.startswith("triton.language.")) or mod is None:
                continue
            ns = getattr(mod, "__dict__", None)
            if ns is None:
                continue
            for attr, val in list(ns.items()):
                if isinstance(val, JITFunction) and not isinstance(val, InterpretedFunction):
                    new = made.get(id(val))
                    if new is None:
                        new = made[id(val)] = InterpretedFunction(val.fn)
                    ns[attr] = new
                    swapped.append((ns, attr, val))
    try:
        yield len(swapped)
    finally:
        for ns, attr, val in reversed(swapped):
            ns[attr] = val
        if prev is None:
            os.environ.pop("TRITON_INTERPRET", None)
        else:
            os.environ["TRITON_INTERPRET"] = prev
