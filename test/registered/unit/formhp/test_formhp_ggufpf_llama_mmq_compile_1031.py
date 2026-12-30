# SPDX-License-Identifier: Apache-2.0
"""formhp-ggufpf-1031: the llama.cpp MoE MMQ JIT module compiles for sm_86 (RTX 3080) and sm_120 (RTX 5090) without a card.

The translation unit is the one load_jit builds (jit_kernel/utils.py: ``#include "<abs path>/gguf_llama_mmq.cuh"`` + the
TVM_FFI_DLL_EXPORT_TYPED_FUNC wrappers of gguf_llama_mmq.py, -std=c++20 -O3 --expt-relaxed-constexpr -DSGL_CUDA_ARCH, the
vendored ggml include dirs), compiled to an object with ptxas (``-c``, not ``-fsyntax-only``: the MMA inline asm of mmq.cuh is
only checked by ptxas). The object must reference no ggml host symbol the shim does not define. NF's prefill types: IQ3_S (gate /
up) and IQ4_NL (down) on both cards; Q8_0 / IQ4_XS were compiled by hand for the commit (see its message).
Skipped when no nvcc is installed. One file, plain pytest, never -n.
"""

from __future__ import annotations

import os
import pathlib
import shutil
import subprocess

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.jit_kernel import gguf_llama_mmq as gl  # noqa: E402
from flliper.jit_kernel.utils import DEFAULT_INCLUDE, KERNEL_PATH  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=240, suite="base-a-test-cpu")


def _nvcc():
    home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or "/usr/local/cuda"
    cand = pathlib.Path(home) / "bin" / "nvcc"
    return str(cand) if cand.exists() else shutil.which("nvcc")


NVCC = _nvcc()
WRAPPERS = ["route", "gemm", "ws_bytes", "route_entries"]


def _tvm_include():
    import tvm_ffi

    return str(pathlib.Path(tvm_ffi.__file__).resolve().parent / "include")


@pytest.mark.skipif(NVCC is None, reason="no nvcc")
@pytest.mark.parametrize("arch,type_id", [(86, 21), (86, 20), (120, 21), (120, 20)])
def test_module_compiles_and_links_only_the_shim(tmp_path, arch, type_id):
    hdr = (KERNEL_PATH / "csrc" / "gguf_llama_mmq" / "gguf_llama_mmq.cuh").resolve()
    tu = tmp_path / "tu.cu"
    tu.write_text(f'#include "{hdr}"\n' + "".join(f"TVM_FFI_DLL_EXPORT_TYPED_FUNC({w}, (gguf_llama_mmq::{w}));\n" for w in WRAPPERS))
    obj = tmp_path / "tu.o"
    inc = [*DEFAULT_INCLUDE, _tvm_include(), *gl._vendored_includes()]
    cmd = [NVCC, "-std=c++20", "-O3", "--expt-relaxed-constexpr", f"-DSGL_CUDA_ARCH={arch * 10}",
           f"-gencode=arch=compute_{arch},code=sm_{arch}", "-Xcompiler", "-fPIC", f"-DFLLIPER_LLAMA_MMQ_TYPE={type_id}",
           *[f"-I{p}" for p in inc], "-c", str(tu), "-o", str(obj)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-4000:]
    nm = shutil.which("nm")
    if nm:
        und = subprocess.run([nm, "-C", "-u", str(obj)], capture_output=True, text=True).stdout
        assert not [ln for ln in und.splitlines() if "ggml" in ln], und
