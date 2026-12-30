# SPDX-License-Identifier: Apache-2.0
"""formhp-coldh2d-1031: the grouped-blk GPU row kernel (kernel_impl/grouped_gpu.py) compiles for sm_86 AND sm_120 in every variant its
wrapper launches (triton_compile_check: the wrapper's real arguments recorded, then triton.compile -> PTX -> ptxas per target; the
interpreter tests never meet the compiler's rules -- formb164 rule). Matrix: every constexpr branch -- the four number kinds, the five
scale dtypes, 8-bit codes and the bit stream (2/3/4/5/6/7 bits), one scale per block (group >= 64 / channel) and several groups per
block, with and without per-row factors. CPU only (no GPU: compile only), subprocess without TRITON_INTERPRET, never -n.

nemochonk-1219 (e29a): the wrapper launches THREE kernels for all K lanes (``_gu_lanes_kernel`` / ``_u_lanes_kernel``,
``_down_lanes_kernel``, ``_combine_lanes_kernel``); the per-lane loop (``masked_moe_per_lane``: ``_gu_kernel`` / ``_u_kernel``,
``_down_kernel``) stays as the bit reference. Every one of them is recorded here (a kernel left out would launch for real -- no driver in
this subprocess), and the one-matrix kind (Mistral Large 5: clamped_relu2 over the up rows alone, ``_u_lanes_kernel`` / ``_u_kernel``)
joins the matrix: its kernels had no compile check before.
nemochonk-1219 (e29): the stage of the zero-copy assist's format path -- ``_items_kernel``, ``_stage_kernel`` and every lane kernel in its
STAGED variant join the matrix (a call with a ``GroupedStage``).
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=600, suite="base-a-test-cpu")

_CODE = """
import contextlib
import torch
from flliper.srt.expfmt.descriptor import FormatDescriptor as FD
from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc, grouped_gpu as gg
from flliper.srt.expfmt.loaders import mxfp4
from flliper.srt.expfmt.registry import ACT_CLAMPED_RELU2, ExpertKind
from flliper.test import triton_compile_check as tcc
P = "ct-pack-quantized"
descs = [FD("int-sym", 3, 32, "float16", P), FD("int-sym", 2, 16, "bfloat16", P), FD("int-sym", 5, 64, "float32", P),
         FD("int-sym", 6, -1, "bfloat16", P), FD("int-sym", 7, 8, "float16", P), FD("int-sym", 8, 128, "float16", P),
         FD("int-zp", 4, 32, "bfloat16", P, zp_dtype="uint8"), FD("int-zp", 8, 64, "float16", P, zp_dtype="uint8"),
         FD("int-zp", 3, 128, "float32", P, zp_dtype="uint8"),
         FD("fp4-e2m1", 4, 32, "float8_e8m0fnu", P), FD("fp4-e2m1", 4, 16, "float8_e4m3fn", P),
         FD("fp8-e4m3", 8, 128, "bfloat16", P), FD("fp8-e4m3", 8, 32, "float8_e8m0fnu", P), FD("fp8-e4m3", 8, -1, "float32", P)]
# nemochonk-1219 (e29a): the one-matrix kind -- the boot's own form (MXFP4) and an int / an fp8 form
one_descs = [mxfp4.MXFP4_DESC, FD("int-sym", 4, 32, "bfloat16", P), FD("fp8-e4m3", 8, 128, "bfloat16", P)]
GATED, ONE = ExpertKind(), ExpertKind(1, ACT_CLAMPED_RELU2, 16.0)
NAMES = ("_gu_lanes_kernel", "_u_lanes_kernel", "_down_lanes_kernel", "_combine_lanes_kernel", "_gu_kernel", "_u_kernel", "_down_kernel",
         "_items_kernel", "_stage_kernel")
H, I, S = 128, 64, 3
x, ids, wts = torch.zeros(4, H, dtype=torch.bfloat16), torch.zeros((4, 2), dtype=torch.int32), torch.ones(4, 2)
n = {"gated": 0, "one": 0}
with contextlib.ExitStack() as st:
    rec = {nm: st.enter_context(tcc.capture(gg, nm)) for nm in NAMES}   # every kernel of a call recorded (none launches)
    for tag, kind, ds in (("gated", GATED, descs), ("one", ONE, one_descs)):
        for d in ds:
            assert gc.cpu_refusal(d) is None, (d.key, gc.cpu_refusal(d))
            B = gc.geom(d)[4]
            w13 = torch.zeros((S, int(kind.shards) * I, H // 64, B), dtype=torch.uint8)
            w2 = torch.zeros((S, H, I // 64, B), dtype=torch.uint8)
            for f in (False, True):
                ones = torch.ones(S) if f else None
                blk = gg.GroupedBlkBlock(w13, w2, d, ones, ones, ones)
                gg.masked_moe(x, blk, ids, wts, out_fp32=True, kind=kind)            # the server's call (e29a: three launches)
                st = gg.GroupedStage(4, max(w13[0].numel(), w2[0].numel()), S, 8, "cpu")
                gg.masked_moe(x, blk, ids, wts, out_fp32=True, kind=kind, stage=st)  # e29: items + two stage copies + the STAGED lanes
                assert st.calls == 1 and st.skipped == 0, st.skip_why
                gg.masked_moe_per_lane(x, blk, ids, wts, out_fp32=True, kind=kind)   # the bit reference (2 K launches)
                n[tag] += 1
launches = {nm: len(r) for nm, r in rec.items()}
out = []
for cc in (86, 120):
    res = tcc.compile_all([ln for nm in NAMES for ln in rec[nm]], cc=cc)
    per = {nm: sum(1 for k, _e in res if k.startswith(nm + "[")) for nm in NAMES}
    out.append((cc, per, [k + " -> " + e for k, e in res if e is not None][:3]))
print("RES", repr((n, launches, out)))
"""


def test_grouped_gpu_kernel_compiles_for_sm86_and_sm120_in_every_variant():
    pytest.importorskip("triton")
    env = dict(os.environ)
    env.pop("TRITON_INTERPRET", None)
    env["CUDA_VISIBLE_DEVICES"] = ""
    p = subprocess.run([sys.executable, "-c", textwrap.dedent(_CODE)], env=env, capture_output=True, text=True, timeout=3000)
    got = [l for l in p.stdout.splitlines() if l.startswith("RES ")]
    assert got, p.stdout[-2000:] + p.stderr[-4000:]
    n, launches, out = eval(got[0][4:])
    g, o = n["gated"], n["one"]
    assert g == 28 and o == 6, n  # 14 + 3 descriptors x 2 factor modes
    # every call recorded: the three launches of masked_moe twice (in place, staged: + the items and two stage copies), the 2 K (K = 2)
    # of the per-lane reference
    assert launches == {"_gu_lanes_kernel": 2 * g, "_u_lanes_kernel": 2 * o, "_down_lanes_kernel": 2 * (g + o),
                        "_combine_lanes_kernel": 2 * (g + o), "_gu_kernel": 2 * g, "_u_kernel": 2 * o, "_down_kernel": 2 * (g + o),
                        "_items_kernel": g + o, "_stage_kernel": 2 * (g + o)}, launches
    for cc, per, bad in out:
        # distinct variants per kernel (deduplicated): 14 gated descriptors x 2 factor modes, 3 one-matrix ones x 2 (the down kernels
        # of an MXFP4 / fp8 one-matrix block are the gated block's variants), the combine has no format constexpr
        # (e29: the lane kernels twice, in place and STAGED; the items kernel one shape; the stage copy in int32 words and in bytes)
        want = {"_gu_lanes_kernel": 56, "_gu_kernel": 28, "_u_lanes_kernel": 12, "_u_kernel": 6, "_down_lanes_kernel": 60,
                "_down_kernel": 30, "_combine_lanes_kernel": 1, "_items_kernel": 1, "_stage_kernel": 1}
        assert all(per[k] >= v for k, v in want.items()), (cc, per)
        assert bad == [], (cc, bad)
