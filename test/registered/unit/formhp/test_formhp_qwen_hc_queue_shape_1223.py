# SPDX-License-Identifier: Apache-2.0
"""qwen-v100-1223 (FORMHP-HC-QUEUE), the two long tests of test_formhp_qwen_hc_queue_1223 in a file of their own: the boot's self-tests through the kernel's PTX on the REAL GatedResidual, and the model's
own shape through nvcc for sm_120. No card."""
from __future__ import annotations

import contextlib
import os
import pathlib
import re
import subprocess
import sys
import tempfile
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import pytest  # noqa: E402

import test_formhp_qwen_hc_queue_1223 as M  # noqa: E402
from test_formhp_qwen_hc_queue_1223 import _as_served, card  # noqa: E402, F401  -- the fixtures

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=300, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

P, T, ju, CPU, needs_nvcc = M.P, M.T, M.ju, M.CPU, M.needs_nvcc


@needs_nvcc
@pytest.mark.parametrize("quantized", [True, False])
def test_the_self_tests_pass_on_the_real_module(card, monkeypatch, quantized):
    gr = M._gr(monkeypatch=monkeypatch, quantized=quantized)
    monkeypatch.setattr(P, "RMS_OVER", 1.1)                                                         # (a few rows of a small model: the figures of the pool's own rows are held below)
    monkeypatch.setattr(P, "RMS", 1.1)
    ok, why = P.selftest(gr, CPU, None, rows=(1, 17), draws=1)
    assert ok, why
    ok, why = P.selftest(gr, CPU, M._rp(), rows=(8,), draws=1)
    assert ok, why
    assert {c[1] for c in card.calls} == {True, False} and {c[0] for c in card.calls} == {1, 8, 17}
    ok, why = P.captured_selftest(gr, CPU, M._rp(), rows=8)
    assert ok, why


@needs_nvcc
def test_the_real_shape_compiles_without_a_stack_that_matters():
    """2560 x 4, rank 320, for the 5090: every shape of the kernel, and two blocks fit an SM (shared memory without the opt-in)."""
    import tvm_ffi.cpp as cpp

    got = {}

    def stop(_name, **kw):
        got.update(kw)
        raise T._Stop

    make = getattr(M.JIT, "__wrapped__", M.JIT)
    with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"TVM_FFI_CACHE_DIR": d}), mock.patch.object(cpp, "load_inline", stop), ju.override_jit_cuda_arch(12, 0):
        with contextlib.suppress(T._Stop):
            make(2560, 320)
        cu = pathlib.Path(d) / "cuda.cu"
        cu.write_text("\n".join(got["cuda_sources"]) + "\n", encoding="utf-8")
        inc = ["-I" + str(pathlib.Path(i).resolve()) for i in T._tvm_includes() + list(got.get("extra_include_paths", []))]
        p = subprocess.run([T._nvcc(), "-c", str(cu), "-o", os.devnull, "-Xcompiler", "-fPIC", "-arch=sm_120", "-Xptxas", "-v", *got.get("extra_cuda_cflags", []), *inc], capture_output=True, text=True,
                           timeout=1700)
    text = p.stdout + p.stderr
    assert p.returncode == 0, text[-3000:]
    used = re.findall(r"(\d+) bytes smem", text)
    stack = [int(v) for v in re.findall(r"(\d+) bytes cumulative stack size", text)]
    assert len(used) == 12 and max(map(int, used)) <= 48 * 1024 and max(stack, default=0) <= 64, (used, stack)
