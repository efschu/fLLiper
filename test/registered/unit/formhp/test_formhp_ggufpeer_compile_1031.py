# SPDX-License-Identifier: Apache-2.0
"""formhp-ggufpeer-1031: the live-lane MMVQ (decode sizes) of the llama.cpp JIT module compiles for sm_86 (RTX 3080) and sm_120 (RTX 5090)
without a card, with the wrappers ``live`` / ``gemv`` / ``live_len`` / ``mv_ws_bytes`` next to the MMQ ones.

Same translation unit as test_formhp_ggufpf_llama_mmq_compile_1031.py (what load_jit builds, compiled with ptxas via ``-c``); the
object must reference no ggml host symbol the shim does not define. NF's decode types: IQ3_S (gate / up), IQ4_NL (down), Q8_0 (five
down layers), IQ4_XS (one layer). Skipped when no nvcc is installed. One file, plain pytest, never -n.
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

register_cpu_ci(est_time=900, suite="base-a-test-cpu")


def _nvcc():
    home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or "/usr/local/cuda"
    cand = pathlib.Path(home) / "bin" / "nvcc"
    return str(cand) if cand.exists() else shutil.which("nvcc")


NVCC = _nvcc()
WRAPPERS = ["route", "gemm", "ws_bytes", "route_entries", "live", "gemv", "live_len", "mv_ws_bytes"]


def _tvm_include():
    import tvm_ffi

    return str(pathlib.Path(tvm_ffi.__file__).resolve().parent / "include")


def test_python_wrapper_list_matches_the_translation_unit():
    # the JIT's cuda_wrappers (jit_kernel/gguf_llama_mmq.py::_module) must name exactly the functions compiled here
    src = pathlib.Path(gl.__file__).read_text()
    for w in WRAPPERS:
        assert f'("{w}", "gguf_llama_mmq::{w}")' in src, w


@pytest.mark.skipif(NVCC is None, reason="no nvcc")
@pytest.mark.parametrize("arch,type_id", [(86, 21), (86, 20), (86, 8), (86, 23), (120, 21), (120, 20), (120, 8), (120, 23)])
def test_module_with_the_live_lane_mmvq_compiles_and_links_only_the_shim(tmp_path, arch, type_id):
    hdr = (KERNEL_PATH / "csrc" / "gguf_llama_mmq" / "gguf_llama_mmq.cuh").resolve()
    tu = tmp_path / "tu.cu"
    tu.write_text(f'#include "{hdr}"\n' + "".join(f"TVM_FFI_DLL_EXPORT_TYPED_FUNC({w}, (gguf_llama_mmq::{w}));\n" for w in WRAPPERS))
    obj = tmp_path / "tu.o"
    inc = [*DEFAULT_INCLUDE, _tvm_include(), *gl._vendored_includes()]
    cmd = [NVCC, "-std=c++20", "-O3", "--expt-relaxed-constexpr", f"-DSGL_CUDA_ARCH={arch * 10}",
           f"-gencode=arch=compute_{arch},code=sm_{arch}", "-Xcompiler", "-fPIC", f"-DFLLIPER_LLAMA_MMQ_TYPE={type_id}",
           *[f"-I{p}" for p in inc], "-c", str(tu), "-o", str(obj)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1500)
    assert r.returncode == 0, r.stderr[-4000:]
    nm = shutil.which("nm")
    if nm:
        und = subprocess.run([nm, "-C", "-u", str(obj)], capture_output=True, text=True).stdout
        assert not [ln for ln in und.splitlines() if "ggml" in ln], und
