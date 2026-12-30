# SPDX-License-Identifier: Apache-2.0
"""formhp-exl3-1121: the CPU-tier kernel of the expert format ``exl3`` (expfmt/csrc/formhp_exl3_cpu.cpp, kernel_impl/exl3_cpu.py).

FINDING of the first boot (21.11.): the host builds its CPU tier whatever the plan places there, and the tier refused the
format (no kernel 'exl3-trellis') -- the boot died at the host construction. The stage now has its kernel:
  * the decode is the reference codec's, bit for bit (every K, the three codebooks);
  * one expert = swiglu(gate x, up x) -> down from the checkpoint's own rows, against the float64 oracle, at the model's geometry;
  * a row range computes whole 128-blocks in one fixed order: any split of the rows, any token grouping gives the same bits;
  * the engine sizes a run as rows x row bytes: the runs are padded to whole rows (``down`` 2560 rows of 323 B), the fields untouched;
  * the tier engine (pools, place, run) computes the rows through its external-row slot bit-equal to the single-thread driver.
"""

from __future__ import annotations

import ctypes

import numpy as np
import pytest
import torch

from flliper.srt.expfmt import exl3_codec as C
from flliper.srt.expfmt.kernel_impl import exl3_arena as XA
from flliper.srt.expfmt.kernel_impl import exl3_cpu as XC
from flliper.srt.expfmt.kernel_impl import exl3_rows as XR


@pytest.fixture(autouse=True)
def scalar_kernel(monkeypatch):
    """This file pins the SCALAR kernel (fp32 activations, bit-equal decode): the fast kernel has its own file
    (test_formhp_exl3_cpu_fast_1121.py) and would otherwise serve wherever its library is built."""
    monkeypatch.setenv(XC.ENV_FAST, "0")
    XC._reset_fast_for_tests()
    yield
    XC._reset_fast_for_tests()


def _oracle(e, x):
    blk = XR.block_from_rows(e.gu.reshape(1, -1), e.down.reshape(1, -1), e.n_embd, e.n_ff, e.k13, e.k2, e.codebook)
    wg, wu, wd = XA.slot_weights(blk, 0)
    xd = x.double().numpy()
    g = xd @ wg
    return torch.from_numpy((g / (1.0 + np.exp(-g)) * (xd @ wu)) @ wd)


@pytest.mark.parametrize("codebook", ["mul1", "mcg", "3inst"])
@pytest.mark.parametrize("k", [1, 2, 3, 4, 5, 6, 8])
def test_the_kernels_decode_is_the_reference_codecs_bit_for_bit(k, codebook):
    rng = np.random.default_rng(100 * k + len(codebook))
    tr = rng.integers(-32768, 32768, size=(5, 3, 16 * k), dtype=np.int64).astype(np.int16)
    got = XC.decode_inner(tr, codebook)
    want = C.decode_inner(tr, codebook).astype(np.float32)
    assert got.shape == want.shape == (80, 48)
    assert np.array_equal(got.view(np.uint32), want.view(np.uint32))


@pytest.mark.parametrize("geo", [(256, 128, 4, 4), (384, 128, 3, 5), (2560, 640, 4, 4)])
def test_one_expert_against_the_float64_oracle_and_any_token_grouping(geo):
    h, i, k13, k2 = geo
    g = torch.Generator().manual_seed(h + k13)
    e = XC.synthetic_rows(h, i, k13, k2, g)
    x = (torch.randn(4, h, generator=g) * 0.6).to(torch.bfloat16).float()
    out = XC.expert_forward(e, x)
    ref = _oracle(e, x)
    rel = float((out.double() - ref).norm() / ref.norm())
    assert torch.isfinite(out).all() and rel < 1e-4, rel
    for t in range(4):
        assert torch.equal(XC.expert_forward(e, x[t:t + 1]).view(torch.int32), out[t:t + 1].view(torch.int32))


def test_any_row_split_gives_the_same_bits():
    """The engine splits an expert's rows over its pools at byte-balanced points -- not at 128-blocks."""
    h, i = 256, 128
    g = torch.Generator().manual_seed(4)
    e = XC.synthetic_rows(h, i, 4, 3, g)
    XC.configure(h, i)
    L = XC.lib()
    nt = 3
    x = (torch.randn(nt, h, generator=g) * 0.6).contiguous()
    fptr, cptr = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)

    def rows(t, n):
        buf = (fptr * n)()
        for r in range(n):
            buf[r] = ctypes.cast(t[r].data_ptr(), fptr)
        return buf

    tg, td = XC.type_byte(4, "mul1", False), XC.type_byte(3, "mul1", True)
    L.fexl3_gu_rows.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
                                ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    L.fexl3_rows_dot.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                                 ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int]

    def run(cuts_i, cuts_h):
        ff = torch.full((nt, i), float("nan"))
        out = torch.full((nt, h), float("nan"))
        X, F, O = rows(x, nt), rows(ff, nt), rows(out, nt)
        for a, b in zip(cuts_i[:-1], cuts_i[1:]):
            assert L.fexl3_gu_rows(tg, e.gu.data_ptr(), 0, tg, e.gu.data_ptr(), 0, h, X, nt, F, a, b, 0) == 0
        for a, b in zip(cuts_h[:-1], cuts_h[1:]):
            assert L.fexl3_rows_dot(td, e.down.data_ptr(), 0, i, F, nt, O, a, b, 1.0, 0) == 0
        return ff, out

    f0, o0 = run([0, i], [0, h])
    assert torch.isfinite(f0).all() and torch.isfinite(o0).all()
    f1, o1 = run([0, 1, 50, 77, 127, 128], [0, 3, 129, 200, 255, 256])
    assert torch.equal(f0.view(torch.int32), f1.view(torch.int32)) and torch.equal(o0.view(torch.int32), o1.view(torch.int32))
    assert torch.equal(o0.view(torch.int32), XC.expert_forward(e, x).view(torch.int32))
    del cptr


def test_the_runs_are_whole_engine_rows_and_the_fields_keep_their_bytes():
    h, i, k13, k2 = 2560, 640, 4, 4
    gb, db = XR.row_bytes(h, i, k13, k2)
    fg, fd = XR.field_bytes(h, i, k13, k2)
    assert (gb, db) == XC.run_bytes(h, i, k13, k2)
    assert gb == fg == 2 * 640 * 1290 and fd == 825600 and db == 2560 * 323       # gu needs no pad at this geometry, down 1280 B
    assert fg + fd == XA.slot_bytes(h, i, k13, k2)                                 # the fields: the arena slot's bytes
    g = torch.Generator().manual_seed(1)
    e = XC.synthetic_rows(h, i, k13, k2, g)
    assert (int(e.gu.numel()), int(e.down.numel())) == (gb, db)
    assert not bool(e.down[fd:].any()), "the pad is zero"
    blk = XR.block_from_rows(e.gu.reshape(1, -1), e.down.reshape(1, -1), h, i, k13, k2, "mul1")
    g2, d2 = XR.rows_from_block(blk)
    assert torch.equal(g2[0], e.gu) and torch.equal(d2[0], e.down)                 # rows -> fields -> rows: the same bytes
    w = e.fmt_word
    assert w >> 24 == 1 and (w & 0xff) == ((w >> 8) & 0xff) == XC.type_byte(4, "mul1", False) and (w >> 16) & 0xff == XC.type_byte(4, "mul1", True)


@pytest.fixture()
def exl3_boot(tmp_path):
    """A tiny EXL3 checkpoint as the process's boot format (the tier's kernel choice and knob check read the boot format)."""
    import json

    from safetensors.numpy import save_file

    from flliper.srt import formhp_expert_format as ef
    from flliper.srt.expfmt.formats import exl3 as FX
    from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k

    h, i, kk = 256, 128, 4
    rng = np.random.default_rng(3)
    t = {}
    for e in range(2):
        for proj, (a, b) in (("gate", (h, i)), ("up", (h, i)), ("down", (i, h))):
            base = f"model.language_model.layers.0.mlp.experts.{e}.{proj}_proj"
            t[base + ".trellis"] = rng.integers(-32768, 32768, size=(a // 16, b // 16, 16 * kk), dtype=np.int64).astype(np.int16)
            t[base + ".suh"] = rng.standard_normal(a).astype(np.float16)
            t[base + ".svh"] = (rng.standard_normal(b) * 0.02).astype(np.float16)
    save_file(t, str(tmp_path / "model-00001-of-00001.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {n: "model-00001-of-00001.safetensors" for n in t}}))
    (tmp_path / "config.json").write_text(json.dumps({"quantization_config": {"quant_method": "exl3", "bits": 4.0, "codebook": "mul1"},
                                                      "text_config": {"hidden_size": h, "moe_intermediate_size": i, "num_experts": 2,
                                                                      "num_experts_per_tok": 2, "num_hidden_layers": 1}}))
    k._reset_tier_kernel_for_tests()
    try:
        fmt = ef.activate_from_checkpoint(str(tmp_path))
        assert fmt.name == "exl3"
        yield h, i, kk
    finally:
        ef.set_current(None)
        FX.set_boot_checkpoint(None)
        k._reset_tier_kernel_for_tests()
        k.lib().formhp_set_ext_kernel(None, None, None, 0)
        k._EXT_SET = None


def test_under_an_exl3_boot_the_tier_picks_the_kernel_and_its_pools_are_bit_equal_to_the_single_thread_driver(exl3_boot):
    """What the host construction does (FINDING of the first boot): ``tier_kernel()`` -> self-test -> the external-row slot; then the
    tier's own boot self-test (``arith_selftest``: pools, place, run) on EXL3 rows of the boot's geometry and rates."""
    from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
    from flliper.srt.layers.moe import formhp_cpu_tier as ct

    if not k.cpu_has_avx2():
        pytest.skip("host without AVX2: the tier engine does not run here")
    h, i, kk = exl3_boot
    assert k.tier_kernel() == k.KERNEL_EXT == k.kernel_for_format()
    assert "exl3 selftest=PASSED" in k.tier_kernel_why() and "scalar kernel (fast: switched off" in k.tier_kernel_why()
    assert XC.active_kernel() == "scalar"
    # FINDING boot X3A9 (21.11.): the scalar kernel takes NO prefill share (the split prices the AVX2 W4A16 speed; the host
    # stood in formhp_prefill_cpu_split.run beyond the peers' deadline) -- the stage serves the door / standby / cold-wave fall-back
    from flliper.srt.layers.moe import formhp_pfhyb, formhp_prefill_cpu_split

    assert k.tier_can_prefill() is False and formhp_prefill_cpu_split.split_enabled() is False
    del formhp_pfhyb
    g = torch.Generator().manual_seed(9)
    experts = [XC.synthetic_rows(h, i, kk, kk, g) for _ in range(3)]
    with ct.CpuTier(threads_per_ccd=2) as tier:
        assert tier.knobs["kernel"] == k.KERNEL_EXT
        ok, why = ct.arith_selftest(tier)
        assert ok and "ext exl3" in why, why
        placed = tier.place(experts)
        for e, p in zip(experts, placed):
            assert torch.equal(p.gu, e.gu) and torch.equal(p.down, e.down), "place() copied other bytes"
            assert p.fmt_word == e.fmt_word
        for nt in (1, 5):
            x = (torch.randn(nt, h, generator=g) * 0.6).to(torch.bfloat16).float()
            got = tier.run([(p, x) for p in placed])
            for e, y in zip(experts, got):
                assert torch.equal(y.view(torch.int32), XC.expert_forward(e, x).view(torch.int32))
