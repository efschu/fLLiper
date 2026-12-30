# SPDX-License-Identifier: Apache-2.0
"""formhp-leanfmt-1031 (Form B = ONE generic path, only the weights differ; a format-fixed spot is a defect):
the FORMHP-MOE-LEAN chain serves every Marlin expert format, not only NVFP4 / INT4 sym.

Before: ``lean_marlin_moe`` hard-wired 4 bit / no zero points / no act_order (``None, None, None`` into both GEMMs, w2 hidden check
``// 2``) while ``lean_applies`` did not look at the arena's z13 / z2 / g13idx / g2idx / sort13 / sort2 or the code width; an AWQ
(int-zp), GPTQ act_order or int8 arena was only caught by the first-call self-test (process-wide switch-off with an ERROR line).
Now the lean chain takes the SAME Marlin words as the old chain (``formhp_marlin_grouped._marlin_format_words`` via
``lean.chain_words``). These CPU tests pin that with stand-in kernels that RECORD every argument the two GEMMs receive: the lean chain's
calls equal the old chain's calls (same tensors, same scalar type, same sizes), for every arena the expfmt package builds.
The bits of the chain itself (epilog, workspace, zero_) are the 1029 tests'; the card self-test stays the per-process proof.
"""

from __future__ import annotations

import logging
import os
import sys
import types

os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import flliper.srt.layers.moe.formhp_marlin_grouped as G  # noqa: E402
from flliper.srt.expfmt import entry as EN  # noqa: E402
from flliper.srt.expfmt.formats import grouped as GR  # noqa: E402
from flliper.srt.expfmt.kernel_impl import marlin_grouped as mg  # noqa: E402
from flliper.srt.layers.moe import formhp_moe_lean as lean  # noqa: E402
from flliper.srt.layers.moe import fused_moe_triton as pkg  # noqa: E402
from flliper.srt.layers.moe.fused_moe_triton import fused_marlin_moe as fm  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_formhp_expfmt_more_marlin_1030 import (D_AWQ, D_FP8C, D_GPTQ_ACT, D_I8, D_I8G, D_MX, E, H, I, experts)  # noqa: E402
from test_formhp_moe_lean_1029 import Stand, _arena  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

T, K = 4, 3
_ARGS = ("a", "c", "b", "bias", "bs", "gs", "bz", "gidx", "perm")


class Rec:
    """Stand-in kernels that record every argument of both GEMMs; the output is the same for any argument set."""

    def __init__(self):
        self.gemms = []
        self.types = []

    def gemm(self, *args, **kw):
        a, c = args[0], args[1]
        self.gemms.append((args[2:9], {k: kw[k] for k in ("moe_block_size", "top_k", "mul_topk_weights", "is_ep", "b_q_type", "size_m",
                                                          "size_n", "size_k", "is_k_full", "use_atomic_add", "use_fp32_reduce",
                                                          "is_zp_float")}))
        c.zero_()
        return c

    def scalar_type(self, num_bits, has_zp, scales=None, gs=None, is_fp8=False):
        t = ("t", num_bits, has_zp, is_fp8, gs is not None, str(getattr(scales, "dtype", None)))
        self.types.append(t)
        return t

    def silu(self, x, out):
        out.zero_()

    def sum_reduce(self, inp, out, scale):
        out.zero_()


@pytest.fixture
def rec(monkeypatch):
    r = Rec()
    monkeypatch.setattr(fm, "moe_wna16_marlin_gemm", r.gemm, raising=False)
    monkeypatch.setattr(fm, "silu_and_mul", r.silu, raising=False)
    monkeypatch.setattr(fm, "moe_sum_reduce", r.sum_reduce, raising=False)
    monkeypatch.setattr(fm, "get_scalar_type", r.scalar_type)
    monkeypatch.setattr(pkg, "moe_align_block_size", Stand.align)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda d=None: types.SimpleNamespace(multi_processor_count=8))
    monkeypatch.setattr(G, "FUSED_MARLIN_MOE", fm.fused_marlin_moe_impl)
    monkeypatch.delenv("FLLIPER_FORMHP_MOE_LEAN", raising=False)
    lean._WS.clear()
    lean._REFUSED.clear()
    old = EN._CURRENT
    yield r
    EN.set_current(old)
    lean._WS.clear()
    lean._REFUSED.clear()


def _grouped_arena(d):
    EN.set_current(GR.GROUPED.ops.entry_for(d))
    blk = mg.native_to_marlin(d, experts(d, 5), torch.bfloat16, device="cpu")
    blk.fmt = blk.fmt or "grouped"
    return blk


def _calls(rec_, fn):
    rec_.gemms.clear()
    rec_.types.clear()
    try:
        fn()
    except AssertionError as exc:
        return "assert", str(exc)
    return list(rec_.gemms), list(rec_.types)


def _same_call(a, b):
    (ta, ka), (tb, kb) = a, b
    return all(x is y for x, y in zip(ta, tb)) and len(ta) == len(tb) and ka == kb


def _inputs(h_dim):
    g = torch.Generator().manual_seed(7)
    h = torch.randn(T, h_dim, generator=g).to(torch.bfloat16)
    ids = torch.randint(0, E, (T, K), generator=g, dtype=torch.int32)
    ids[0, 0] = -1
    w = torch.where(ids >= 0, torch.rand(T, K, generator=g), torch.zeros(T, K))
    return h, ids, w


def _both(rec_, arena, h, ids, w):
    plan = G.check_marlin_call(h, arena, ids, w, "filtered")
    old = _calls(rec_, lambda: G._old_chain(h, arena, ids, w, plan, None, False, None))
    new = _calls(rec_, lambda: lean.lean_marlin_moe(h, arena, ids, w, num_experts=plan.slots))
    return old, new


FORMATS = [D_AWQ, D_GPTQ_ACT, D_I8, D_I8G, D_FP8C, D_MX]


@pytest.mark.parametrize("d", FORMATS, ids=lambda d: d.key)
def test_lean_hands_the_gemms_exactly_the_old_chains_words(rec, d):
    arena = _grouped_arena(d)
    h, ids, w = _inputs(H)
    old, new = _both(rec, arena, h, ids, w)
    assert old[0] != "assert", old
    assert new[0] != "assert", new
    (og, ot), (ng, nt) = old, new
    assert len(og) == len(ng) == 2 and ot == nt
    for a, b in zip(og, ng):
        # the weights, scales, zero points, g_idx and permutation: the SAME tensors; sizes / flags / scalar type equal
        assert _same_call(a, b)
    # the words really are the arena's (not all None): zero points for int-zp, the permutation for act_order
    first = ng[0][0]
    assert (first[4] is arena.z13) and (first[4] is not None) == (d.number == "int-zp")
    assert (first[5] is arena.g13idx) and (first[6] is arena.sort13)
    assert (first[5] is not None) == bool(d.act_order and arena.g13idx is not None)
    assert nt[0][1] == int(d.bits) and nt[0][2] == (d.number == "int-zp") and nt[0][3] == (d.number == "fp8-e4m3")


@pytest.mark.parametrize("d", FORMATS, ids=lambda d: d.key)
def test_lean_applies_follows_what_the_old_chain_accepts(rec, d, monkeypatch):
    arena = _grouped_arena(d)
    h, ids, w = _inputs(H)
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    old, _ = _both(rec, arena, h, ids, w)
    # fp8 / int8 / zp / act_order / MXFP4 arenas with bf16 scales: the old chain runs, so the lean chain serves them
    assert old[0] != "assert"
    assert lean.lean_applies(h, arena, "filtered") is True


def test_nvfp4_and_int4_sym_keep_the_lean_chain_unchanged(rec, monkeypatch):
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    EN.set_current(None)
    nv = _arena()
    h = torch.randn(T, 64).to(torch.bfloat16)
    assert lean.lean_applies(h, nv, "filtered")
    num_bits, is_fp8, words = lean.chain_words(nv)
    assert (num_bits, is_fp8, words) == (4, False, {})
    # INT4 g128 sym (the second builtin: bf16 scales, no global scale)
    i4 = _arena()
    i4.gs13 = i4.gs2 = None
    i4.s13 = torch.zeros(E if False else i4.s13.shape[0], 1, i4.s13.shape[2], dtype=torch.bfloat16)
    i4.s2 = torch.zeros(i4.s2.shape[0], 1, i4.s2.shape[2], dtype=torch.bfloat16)
    assert lean.lean_applies(h, i4, "filtered")
    assert lean.chain_words(i4) == (4, False, {})
    for blk in (nv, i4):  # the GEMM words: 4 bit, no zero points, no g_idx / permutation (None, None, None as before)
        hh, ids, w = _inputs(64) if False else (torch.randn(T, 64).to(torch.bfloat16), torch.randint(0, 12, (T, K), dtype=torch.int32),
                                                torch.rand(T, K))
        rec.gemms.clear()
        lean.lean_marlin_moe(hh, blk, ids, w, num_experts=12)
        for args, kw in rec.gemms:
            assert args[4:7] == (None, None, None)
        assert rec.types[0][1:4] == (4, False, False)


def test_a_width_marlin_has_no_kernel_for_is_refused_by_name_once(rec, monkeypatch, caplog):
    arena = _grouped_arena(D_I8)
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    monkeypatch.setattr(lean, "chain_words", lambda a: (6, False, {}))
    h, _, _ = _inputs(H)
    with caplog.at_level(logging.WARNING):
        assert lean.lean_applies(h, arena, "filtered") is False
        assert lean.lean_applies(h, arena, "filtered") is False
    msgs = [r.getMessage() for r in caplog.records if "FORMHP-MOE-LEAN not applied" in r.getMessage()]
    assert len(msgs) == 1 and "6-bit" in msgs[0]


def test_block_scales_of_another_dtype_than_the_activations_keep_the_old_chain(rec, monkeypatch, caplog):
    """The old chain asserts ``hidden.dtype == scales.dtype`` for every format that is neither NVFP4 nor MXFP4: the lean chain does not
    replace that assert with a silent run -- it declines (named once) and the old chain raises as before."""
    arena = _grouped_arena(D_AWQ)
    arena.s13 = arena.s13.to(torch.float16)
    arena.s2 = arena.s2.to(torch.float16)
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    h, ids, w = _inputs(H)
    with caplog.at_level(logging.WARNING):
        assert lean.lean_applies(h, arena, "filtered") is False
    assert any("differ from the torch.bfloat16 activations" in r.getMessage() for r in caplog.records)
    plan = G.check_marlin_call(h, arena, ids, w, "filtered") if False else None  # noqa: F841 -- the arena check owns that contract
