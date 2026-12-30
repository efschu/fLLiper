# SPDX-License-Identifier: Apache-2.0
"""Where the Python environment of the V100 cards lies. The server runs on CUDA 13, which compiles nothing for Volta any more: the rank of a V100 is a process of a second environment (torch 2.10 built
for CUDA 12.8, the scheduler's packages, the libraries of 1Cat's vLLM 1.5.2). ONE folder holds it, ``FLLIPER_V100_HOME``, in the image ``/opt/flliper/v100``:

  bin/python                            the interpreter of the ranks (``FLLIPER_V100_SCHED_PYTHON`` names another one)
  lib/python3.X/site-packages/vllm      1Cat's libraries (``FLLIPER_V100_1CAT_SO_DIR`` names another folder)
  tms                                   torch_memory_saver for CUDA 12 with this project's patch (``DREI_V100_TMS_DIR`` names another folder)

The shell scripts beside the ranks (layers/moe/formhp_v100_container) spell the same default out, a test holds them together. Standard library only."""

from __future__ import annotations

import os
import sys
from typing import Mapping, Optional

ENV = "FLLIPER_V100_HOME"
DEFAULT = "/opt/flliper/v100"
PYTHON_ENV = "FLLIPER_V100_SCHED_PYTHON"
ONECAT_ENV = "FLLIPER_V100_1CAT_SO_DIR"
TMS_ENV = "DREI_V100_TMS_DIR"


def _word(name: str, env: Optional[Mapping[str, str]]) -> str:
    return str((os.environ if env is None else env).get(name, "") or "").strip()


def home(env: Optional[Mapping[str, str]] = None) -> str:
    return _word(ENV, env) or DEFAULT


def python(env: Optional[Mapping[str, str]] = None) -> str:
    return _word(PYTHON_ENV, env) or os.path.join(home(env), "bin", "python")


def tms_dir(env: Optional[Mapping[str, str]] = None) -> str:
    return _word(TMS_ENV, env) or os.path.join(home(env), "tms")


def onecat_dir(env: Optional[Mapping[str, str]] = None) -> str:
    """In a rank: the copy its own interpreter has, the one ``import vllm`` takes (two copies of the library in one process register its operators twice, formhp_v100_extload)."""
    named = _word(ONECAT_ENV, env)
    if named:
        return named
    for p in sys.path:
        d = os.path.join(p or ".", "vllm")
        if os.path.isfile(os.path.join(d, "_C.abi3.so")):
            return d
    return os.path.join(home(env), "lib", "python%d.%d" % sys.version_info[:2], "site-packages", "vllm")


def hint(env: Optional[Mapping[str, str]] = None) -> str:
    """Behind a refusal: what is meant, and what names it."""
    return f"the V100 cards' own Python environment: {ENV}={home(env)}; the image has it in {DEFAULT}"
