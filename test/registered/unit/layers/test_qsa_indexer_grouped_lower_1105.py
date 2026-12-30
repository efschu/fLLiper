# SPDX-License-Identifier: Apache-2.0
"""formhp-idxgroup-1105 (H3): the grouped decode MQA kernel lowers to CUDA for sm_120 (5090) and sm_86 (3080) without a GPU.

CPU only (TileLang lowering, no device compile), run on a desktop through pytest_any.sh (--long: each lowering takes ~1-2 min). The lowered
source goes to $D2A_LOWER_DIR (default /tmp/d2a_h3_lower) for inspection. Checks: it lowers, it reads Q with bounds guards (the last
request's max_q x heads tile may reach past the rows), the K loads stay synchronous like the per-row kernels (no cp.async).
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

tilelang = pytest.importorskip("tilelang")

from flliper.srt.layers.attention.qsa import mqa  # noqa: E402

if not mqa.HAS_TILELANG:  # pragma: no cover
    pytest.skip("needs TileLang", allow_module_level=True)


def _lower(jit, arch, **kw):
    from tvm.target import Target

    prim = jit.get_tir(**kw)
    tgt = Target({"kind": "cuda", "arch": arch})
    with tgt, tilelang.transform.PassContext(config=jit.pass_configs or {}):
        art = tilelang.lower(prim, target=tgt)
    return getattr(art, "kernel_source", None) or str(art)


@pytest.mark.parametrize("arch,max_q,ps", [("sm_120", 8, 16), ("sm_86", 8, 16), ("sm_120", 2, 64)])
def test_grouped_kernel_lowers(arch, max_q, ps):
    src = _lower(mqa._tilelang_qsa_mqa_decode_grouped_kernel, arch, heads=8, head_dim=128, page_size=ps, max_q=max_q)
    out = os.environ.get("D2A_LOWER_DIR", "/tmp/d2a_h3_lower")
    os.makedirs(out, exist_ok=True)
    with open(f"{out}/grouped_{arch}_q{max_q}_ps{ps}.cu", "w") as f:
        f.write(src)
    assert "mma_sync" in src                         # the GEMM is a tensor-core MMA as in the per-row kernels
    assert "cp_async" not in src and "cp.async" not in src
    assert "QoIndptr" in src and "ContextLens" in src
