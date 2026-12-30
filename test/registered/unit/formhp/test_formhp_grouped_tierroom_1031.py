# SPDX-License-Identifier: Apache-2.0
"""formhp-genrest-1031: the grouped formats' prefill tier call prices its own transient (``ExpertFormat.prefill_tier_transient_bytes``).

formhp-ggufroom-1031 gave GGUF its hook and left the grouped entry on the default (the Marlin chain of NVFP4). Counted from the call
that serves a group descriptor:

* a descriptor with a Marlin instance runs ``fused_marlin_moe``: the Marlin chain, EXCEPT act_order -- the Python wrapper of the GEMM
  (``jit_kernel/moe_wna16_marlin.py``) allocates the activation permute buffer ``a_tmp [size_m * top_k, size_k]`` per GEMM when the
  matrix carries g_idx / perm (pinned below against the real wrapper with a recording kernel module);
* a descriptor without a Marlin instance runs the Triton grouped-blk row kernel (cold ring): fp32 x / hb / o.

Everything else (zero points, int8 / fp8 / mxfp4) allocates nothing the Marlin chain does not: the default is exact for them. CPU only."""

from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_expert_format as E  # noqa: E402
from flliper.srt import formhp_plan as P  # noqa: E402
from flliper.srt.expfmt import entry as EN  # noqa: E402
from flliper.srt.expfmt.descriptor import FormatDescriptor  # noqa: E402
from flliper.srt.expfmt.formats import grouped as G  # noqa: E402
from flliper.srt.expfmt.kernel_impl import grouped_gpu as gg  # noqa: E402
from flliper.srt.expfmt.kernel_impl import marlin_grouped as mg  # noqa: E402

H, I, K, A = 2560, 640, 10, 2
D = {
    "int4g128": FormatDescriptor("int-sym", 4, 128, "bfloat16", "ct-pack-quantized"),
    "int4g128_actorder": FormatDescriptor("int-sym", 4, 128, "bfloat16", "gptq", act_order=True),
    "int8_actorder_g64": FormatDescriptor("int-sym", 8, 64, "bfloat16", "ct-int-quantized", act_order=True),
    "int4_zp_g32": FormatDescriptor("int-zp", 4, 32, "bfloat16", "ct-pack-quantized", zp_dtype="int4"),
    "int8_channel": FormatDescriptor("int-sym", 8, -1, "bfloat16", "ct-int-quantized"),
    "fp8_g128": FormatDescriptor("fp8-e4m3", 8, 128, "bfloat16", "ct-float-quantized"),
    "mxfp4": FormatDescriptor("fp4-e2m1", 4, 32, "float8_e8m0fnu", "ct-pack-quantized"),
    "zp_actorder_no_marlin": FormatDescriptor("int-zp", 4, 32, "bfloat16", "ct-pack-quantized", zp_dtype="int4", act_order=True),
}
MARLIN = EN.marlin_tier_transient_bytes


def _price(name, rows=2048, h=H, i=I, k=K, a=A):
    return G.make_entry(D[name]).prefill_tier_transient_bytes(rows, h, i, k, a)


@pytest.mark.parametrize("name", ["int4g128", "int4_zp_g32", "int8_channel", "fp8_g128", "mxfp4"])
def test_marlin_descriptors_without_act_order_are_exactly_the_marlin_chain(name):
    assert mg.marlin_refusal(D[name]) is None
    for rows in (1, 64, 2048):
        assert _price(name, rows) == MARLIN(rows, H, I, K, A)


@pytest.mark.parametrize("name", ["int4g128_actorder", "int8_actorder_g64"])
def test_act_order_adds_the_larger_activation_permute_buffer_over_the_end_state(name):
    t = 2048
    a1, a2 = K * H * A, K * I * A          # a_tmp of GEMM1 (rows*k x H) and GEMM2 (rows*k x I)
    extra = max(0, a1 - H * A, a2 - H * A)  # a_tmp lives while its GEMM runs, before the output exists
    assert extra == (K - 1) * H * A == 46080
    assert _price(name, t) == MARLIN(t, H, I, K, A) + t * extra
    assert _price(name, 1) == MARLIN(1, H, I, K, A) + extra
    # one group (channel) or a matrix with a single group: act_order is not active, no permute buffer
    one = FormatDescriptor("int-sym", 4, 128, "bfloat16", "gptq", act_order=True)
    assert mg.act_active(one, 128) is False
    assert G.make_entry(one).prefill_tier_transient_bytes(8, 128, 128, K, A) == MARLIN(8, 128, 128, K, A)


def test_act_order_only_on_the_gemm_whose_matrix_has_groups():
    # I = 128 = one group of g128: GEMM2 (K = I) is not act-ordered, GEMM1 (K = H) is
    d = D["int4g128_actorder"]
    assert mg.act_active(d, 2560) and not mg.act_active(d, 128)
    got = G.make_entry(d).prefill_tier_transient_bytes(100, 2560, 128, K, A)
    assert got == MARLIN(100, 2560, 128, K, A) + 100 * ((K - 1) * 2560 * A)
    # k = 1: a_tmp (1 x H) is smaller than the output (1 x H) -> never above the end state
    assert G.make_entry(d).prefill_tier_transient_bytes(100, 2560, 640, 1, A) == MARLIN(100, 2560, 640, 1, A)


def test_without_a_marlin_instance_the_triton_grouped_blk_chain_is_priced():
    d = D["zp_actorder_no_marlin"]
    assert mg.marlin_refusal(d) is not None and gg.grouped_gpu_refusal(d) is None
    t = 2048
    assert _price("zp_actorder_no_marlin", t) == t * (4 * H + 4 * K + 4 * I + 4 * H + A * H)
    assert _price("zp_actorder_no_marlin", t, a=4) == t * (0 + 4 * K + 4 * I + 4 * H + 4 * H)   # an fp32 wire is not copied


def test_plan_excess_over_the_measured_nvfp4_chain():
    geo = types.SimpleNamespace(hidden=H, moe_intermediate=I, top_k=K, act_bytes=A)
    prev = E.current() if E._entry._CURRENT is not None else None
    try:
        for name, want in (("int4g128", 0), ("int4_zp_g32", 0), ("mxfp4", 0), ("zp_actorder_no_marlin", 0),
                           ("int4g128_actorder", 2048 * (K - 1) * H * A), ("int8_actorder_g64", 2048 * (K - 1) * H * A)):
            E.set_current(G.make_entry(D[name]))
            P._TIER_EXCESS_MEMO.clear()
            assert P.tier_transient_excess_bytes(4096, geo=geo) == want, name   # one 2048-row sub-chunk is the peak
            assert P.tier_transient_excess_bytes(1000, geo=geo) == want * 1000 // 2048, name
    finally:
        E.set_current(prev)
        P._TIER_EXCESS_MEMO.clear()


def test_the_permute_buffer_is_what_the_real_gemm_wrapper_allocates(monkeypatch):
    """Pins ``a_tmp [size_m * top_k, size_k]`` (only with g_idx AND perm) against jit_kernel.moe_wna16_marlin.moe_wna16_marlin_gemm: a
    recording kernel module stands in for the JIT build; the wrapper's own allocations are the ones read."""
    from flliper.jit_kernel import moe_wna16_marlin as mw

    seen = []

    class Rec:
        def moe_wna16_marlin_gemm(self, *args):
            seen.append(args)

    monkeypatch.setattr(mw, "_jit_moe_wna16_marlin_module", lambda dtype: Rec())
    monkeypatch.setattr(mw, "_log_marlin_switches", lambda device: None)
    M, k, K_, N_ = 5, 3, 512, 256
    a = torch.zeros(M, K_, dtype=torch.bfloat16)
    ids = torch.zeros(8, dtype=torch.int32)
    st = types.SimpleNamespace(id=0)

    def run(g_idx, perm, size_m, top_k, size_k, size_n):
        seen.clear()
        mw.moe_wna16_marlin_gemm(a, None, torch.zeros(1, 1, 1, dtype=torch.int32), None, torch.zeros(1, 4, 8, dtype=torch.bfloat16), None,
                                 None, g_idx, perm, torch.zeros(4, dtype=torch.int32), ids, ids, ids, torch.zeros(1), 8, top_k, False,
                                 False, st, size_m, size_n, size_k, True, True, False)
        return tuple(seen[0][14].shape)   # a_tmp

    gi, pm = torch.zeros(1, K_, dtype=torch.int32), torch.zeros(1, K_, dtype=torch.int32)
    assert run(gi, pm, M, k, K_, 2 * N_) == (M * k, K_)           # GEMM1: rows * k x H
    assert run(gi, pm, M * k, 1, N_, K_) == (M * k, N_)           # GEMM2: rows * k x I
    assert run(None, None, M, k, K_, 2 * N_) == (0,)               # no act_order: nothing
    assert run(gi, None, M, k, K_, 2 * N_) == (0,)                 # g_idx without perm: nothing
