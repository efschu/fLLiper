# SPDX-License-Identifier: Apache-2.0
"""formhp_v100_extload -- load a 1Cat torch extension library ONCE per process and never into a torch op namespace that is already registered (formhp-einecode LA12d).

Why (belegt, boot LA12B5c dce23d6aed, D-Log boot_weg2_..._dce23d6aed_1114_070703.D.log Z.719/776): the V100 world MEMBER is a real flliper scheduler process, not the old v100peer that loaded
the 1Cat extensions alone. ``torch.ops.load_library(<1cat>/vllm/_C.abi3.so)`` (-> ctypes.CDLL, frames #16/#17) ran the library's static ``TORCH_LIBRARY(_C, ...)`` a second time in a process whose namespace ``_C``
was already registered (the flliper tree imports ``vllm`` / ``vllm._C`` in several modules: srt/layers/quantization/fp8_kernel.py:109 ``import vllm._C``, layernorm.py:123, marlin_utils.py:41 ... -- that import
registers ``_C`` from the clone venv's own copy; UNBELEGT: that copy is a different path than DEFAULT_SO_DIR, which is why glibc ran the constructors again). The collision is a ``c10::Error`` thrown inside a static
initializer = ``terminate called after throwing an instance of 'c10::Error'`` = the process dies, uncatchable. So the namespace is asked BEFORE the dlopen: registered -> NOT loaded again, the caller's own
checks (required ops present) then say whether the registered library is the 1Cat one; not registered -> loaded as before. Pure torch + stdlib (importable by path in a lean hull).
"""
from __future__ import annotations

import logging
import os
from typing import Dict, Optional

import torch

logger = logging.getLogger(__name__)

_LOADED: Dict[str, str] = {}   # absolute library path -> namespace, loaded by THIS module (a second call for the same path is a no-op)


def namespace_registered(namespace: str) -> bool:
    """Does any op schema of ``namespace`` exist in this process (``_C::...``)? False when torch cannot say."""
    try:
        pre = f"{namespace}::"
        return any(str(getattr(s, "name", "")).startswith(pre) for s in torch._C._jit_get_all_schemas())
    except Exception:  # noqa: BLE001 -- cannot ask = behave as before (load)
        return False


def load_ext_library(path: str, namespace: Optional[str] = None) -> str:
    """Load ``path`` (a torch extension .so) unless it is already loaded by this module or ``namespace`` (default: the library's name without ``.abi3.so``) is registered by something else.
    -> "loaded" | "already" (this module did it) | "namespace-registered" (another copy owns the namespace: nothing is dlopened). Never raises for the skip cases."""
    ap = os.path.abspath(path)
    ns = namespace or os.path.basename(ap).split(".")[0]
    if ap in _LOADED:
        return "already"
    if namespace_registered(ns):
        logger.info("FORMHP-V100-EXTLOAD %s: torch op namespace '%s' is already registered in this process -- NOT loaded again (a second TORCH_LIBRARY(%s) aborts the process); the required ops are checked by the caller",
                    ap, ns, ns)
        _LOADED[ap] = ns
        return "namespace-registered"
    torch.ops.load_library(ap)
    _LOADED[ap] = ns
    return "loaded"


def reset_for_tests() -> None:
    _LOADED.clear()
