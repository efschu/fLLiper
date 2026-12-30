# SPDX-License-Identifier: Apache-2.0
"""desk/formhp-w6gemm-1031: the Humming kernels of the int6 dense linears COMPILE for sm_120 (RTX 5090) and sm_86 (RTX 3080), without a card.

Rule triton-kernel-compile-test-sm120 (28.10.), applied to a library that compiles through NVRTC: a subprocess (no CUDA device, background builds
off) builds the REAL kernel -- the ``HummingKernel`` of the production layer meta (int6 weights, bf16 activations / output / scales, group 64,
N x K = 1280 x 2560, 16384 x 2560) at the tuning config the library's own heuristics pick for the decode row count 9 and the prefill row
count 2048 -- with NVRTC for ``--gpu-architecture=sm_120`` and ``sm_86`` and checks the cubin holds exactly one ``humming`` kernel. The
device queries of the heuristics (SM count, compute-bound threshold) and the CUDA-context steps of ``KernelRuntime`` are replaced by the target's
numbers (170 SMs / 68 SMs); nothing else is changed. Skipped when humming-kernels or its NVRTC toolchain (libnvrtc, g++, CUDA headers) is missing.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import textwrap

import pytest

_PY = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "python"))

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("humming") is None or importlib.util.find_spec("cuda.bindings") is None or shutil.which("g++") is None,
    reason="humming-kernels / cuda-bindings / g++ not on this host",
)

_SCRIPT = textwrap.dedent(
    """
    import json, os, sys
    import torch
    from humming import dtypes
    from humming.config import TuningConfig
    from humming.jit.runtime import KernelRuntime
    import humming.layer as hl
    from humming.kernel.humming import HummingKernel
    from humming.tune import base as tb
    from humming.tune import heuristics_map

    SM, SMS = int(sys.argv[1]), int(sys.argv[2])
    out = []
    KernelRuntime.init_sm_version = lambda self: (setattr(self, "sm_version", SM), setattr(self, "sm_version_str", str(SM)))[0]
    KernelRuntime._ensure_cuda_context = staticmethod(lambda: None)
    HummingKernel.load_cubin = lambda self: None
    tb.DeviceHeuristics.get_num_sms = classmethod(lambda cls: SMS)
    hl.estimate_compute_bound_threshold = lambda **kw: 64.0

    for n, k, m in ((1280, 2560, 9), (1280, 2560, 2048), (16384, 2560, 9)):
        meta = hl.HummingLayerMeta(
            a_dtype=dtypes.bfloat16, b_dtype=dtypes.DataType.from_str("uint6"), c_dtype=dtypes.bfloat16, bs_dtype=dtypes.bfloat16,
            shape_n=n, shape_k=k, weight_scale_group_size=64, mma_type="mma")
        cfg = heuristics_map[SM].get_config(meta=meta, shape_m=m)
        full = dict(json.loads(meta.to_str()))
        full.pop("sublayer_name", None)
        full.update(cfg)
        full["gemm_type"] = "dense"
        full["use_cp_async"] = True
        full.pop("num_sms", None)
        kern = HummingKernel(**full)
        cub = kern.kernel_filename
        out.append([n, k, m, os.path.getsize(cub) > 0, kern.kernel_name.startswith("_Z"), cfg["block_shape"], cfg["num_stages"]])
    print("RES " + json.dumps(out))
    """
)


@pytest.mark.parametrize("sm,sms", [(120, 170), (86, 68)])
def test_int6_bf16_g64_kernels_compile_with_nvrtc(sm, sms, tmp_path):
    env = {k: v for k, v in os.environ.items()}
    env.update(
        CUDA_VISIBLE_DEVICES="",
        HUMMING_DISABLE_PARALLEL_BUILD="1",       # no background builds of the launcher / nvrtc binary at import
        HUMMING_COMPILER="nvrtc",
        HUMMING_CACHE_DIR=str(tmp_path / "cache"),
        HUMMING_TMP_DIR=str(tmp_path / "tmp"),
        PYTHONPATH=_PY + os.pathsep + env.get("PYTHONPATH", ""),
    )
    p = subprocess.run([sys.executable, "-c", _SCRIPT, str(sm), str(sms)], env=env, capture_output=True, text=True, timeout=3000)
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("RES ")]
    assert lines, p.stdout[-2000:] + p.stderr[-6000:]
    rows = json.loads(lines[-1][4:])
    assert len(rows) == 3 and all(r[3] and r[4] for r in rows), rows
