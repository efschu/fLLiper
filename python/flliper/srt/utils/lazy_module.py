# SPDX-License-Identifier: Apache-2.0
"""A module that is imported at its first use."""

import importlib.util
import sys
from types import ModuleType


class _NotInstalled(ModuleType):
    """Stands for a package that is not there: whoever asks it for something gets the ImportError."""

    def __getattr__(self, name: str):
        if name.startswith("__"):
            raise AttributeError(name)
        raise ImportError(f"No module named {self.__name__!r}", name=self.__name__)


def lazy_module(name: str, optional: bool = False) -> ModuleType:
    """``import name``, but nothing of it runs before somebody reads an attribute (``importlib.util.LazyLoader``). When there is no such module: ImportError now, or with ``optional`` at the first use.

    Made for ``deep_gemm``: ``layers/attention/dsa`` imported it in every rank although no card below sm_90 (nor the RTX 50 series) can run it. On the V100 ranks, whose torch is a CUDA 12
    build, the package (a CUDA 13 build) brought a second cuBLAS with it, 85 MiB of tables written at its start (27.12.2026)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.find_spec(name)
    if spec is None or spec.loader is None:
        if optional:
            return _NotInstalled(name)
        raise ImportError(f"No module named {name!r}", name=name)
    spec.loader = loader = importlib.util.LazyLoader(spec.loader)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    loader.exec_module(module)
    return module
