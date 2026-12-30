# SPDX-License-Identifier: Apache-2.0
"""formhp_cpu_lib_cache -- where the CPU kernels' shared libraries lie between two boots (nemochonk-1222, pd84; stdlib only).

Every boot was silent for ~23 s after the plan's last line: all ranks compiled formhp_nvfp4_avx2.cpp and the grouped row kernel again (py-spy 22.12.:
``build_library (formhp_cpu_nvfp4_avx2.py) <- register_ext_kernel <- cpu_arith``), because their directory lay in the container and went with it.
Six modules keep their library here. The directory (``FLLIPER_FORMHP_CPU_LIB_DIR``) can be a volume that stays;
 So:
* the SOURCE -- every header of ours it includes -- and the flags are in every library's own name, as before (the test follows the includes);
* the COMPILER is in the directory's name (:func:`compiler_tag`: what ``--version`` and ``-dumpmachine`` say, and the file it is) -- another image, another
  directory, everything built again there;
* a library is written whole and synced before it gets its name (:func:`publish`), and one that is not whole is built again (:func:`load`): on 22.12.
  the host was switched off without a stop."""
from __future__ import annotations

import ctypes
import functools
import hashlib
import logging
import os
import struct
import subprocess
import tempfile
from typing import Any, Callable

logger = logging.getLogger(__name__)

ENV = "FLLIPER_FORMHP_CPU_LIB_DIR"


@functools.lru_cache(maxsize=8)
def compiler_tag(cxx: str) -> str:
    """The compiler's name for a directory: its version line, its target, the size and time of the program itself. One that does not answer gets a name of its
    own process (nothing is shared then)."""
    try:
        said = [subprocess.run([cxx, a], capture_output=True, text=True, timeout=20, check=True).stdout.strip() for a in ("--version", "-dumpmachine")]
        st = os.stat(os.path.realpath(cxx))
        return hashlib.sha256("\n".join([said[0].splitlines()[0], said[1], str(st.st_size), str(int(st.st_mtime))]).encode()).hexdigest()[:12]
    except (OSError, subprocess.SubprocessError, IndexError) as exc:
        logger.warning("FORMHP-CPU-LIB: the compiler %s does not say what it is (%s) -- its libraries are this process's only", cxx, exc)
        return f"pid{os.getpid()}"


def lib_dir(cxx: str) -> str:
    d = os.path.join(os.environ.get(ENV) or os.path.join(tempfile.gettempdir(), "flliper_formhp_cpu_lib"), compiler_tag(cxx))
    os.makedirs(d, exist_ok=True)
    return d


def whole(path: str) -> bool:
    """Is this ELF file complete (its section headers, which a linker writes last, end inside the file)?"""
    try:
        with open(path, "rb") as f:
            h = f.read(64)
            size = os.fstat(f.fileno()).st_size
        if len(h) < 64 or h[:4] != b"\x7fELF" or h[4] != 2:
            return False
        shoff, = struct.unpack_from("<Q", h, 0x28)
        entsize, num = struct.unpack_from("<HH", h, 0x3A)
        return 0 < shoff and shoff + entsize * num <= size
    except OSError:
        return False


def publish(tmp: str, so: str) -> str:
    """The finished library under its name: its bytes are on the disk first."""
    fd = os.open(tmp, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, so)
    return so


def ready(so: str, force: bool = False) -> bool:
    """Is the library there and whole (then nothing is built)?"""
    if force or not os.path.exists(so):
        return False
    if whole(so):
        return True
    logger.error("FORMHP-CPU-LIB: %s is not whole (cut short?) -- built again", so)
    return False


def load(build: Callable[..., str], cls: Callable[[str], Any] = ctypes.CDLL) -> Any:
    """``build(force=...)`` -> the library's path; loaded by ``cls`` (``PyDLL`` keeps the GIL); one the loader refuses is built again once."""
    path = build()
    try:
        return cls(path)
    except OSError as exc:
        logger.error("FORMHP-CPU-LIB: %s does not load (%s) -- built again", path, exc)
        return cls(build(force=True))
