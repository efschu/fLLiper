# SPDX-License-Identifier: Apache-2.0
"""formhp-exprec-1029: expert precision per card and phase (layers/moe/formhp_exprec.py, formhp_csrc/formhp_exprec_*).

CPU only. What is pinned here:
* the switches (defaults 5090 w4a4 / 3080 w4a16 in both phases, overrides, a wrong value is named, the Notaus), the card mapping and
  the phase rule;
* the Marlin read of the kernels -- every lane's A fragments (xp_marlin_word_to_s8 / _bf16) and scale bytes (xp_scale_byte /
  xp_marlin_scale) against the repo's own Marlin packer (nvfp4_marlin_inplace.marlin_pack_ref, pinned to gptq_marlin_repack by its
  tests) -- through the host build, which runs the kernels' helpers lane for lane;
* the quantisers: w4a4 bit for bit against PFFP4's torch emulation of Basalt's quantize_kernel, w4a8 against the ZC Q8_0 block;
* the whole chain (host build) against the float64 oracle on the same rounded activations, all three modes and tile widths, and that
  a corrupted scale or a wrong expert fails it;
* the ZC w4a4 mode's fake-quant equals the chain's rounding; the workspace mirror equals the C one;
* the PFFP4 gate follows the 5090 prefill switch; the ledger posts; the libraries build for sm_86 AND sm_120 (nvcc, -Werror).
"""

from __future__ import annotations

import ctypes
import dataclasses
import os
import shutil

import pytest
import torch

from flliper.srt.layers.moe import formhp_exprec as xp
from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl
from flliper.srt.layers.quantization import nvfp4_marlin_inplace as mi

ENV_ALL = list(xp.ENV.values()) + [xp.MASTER_ENV, xp.W16_KERNEL_ENV, xp.PF_FP4_ENV, xp.PF_WAVE_ENV, xp.ON_FAIL_ENV,
                                   xp.ARENA_5090_PREFILL_ENV, xp.ARENA_3080_PREFILL_ENV]


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for n in ENV_ALL:
        monkeypatch.delenv(n, raising=False)
    yield


def _have_make():
    return shutil.which("make") is not None and shutil.which("g++") is not None


def _have_nvcc():
    return shutil.which("make") is not None and (os.path.exists("/usr/local/cuda/bin/nvcc") or shutil.which("nvcc"))


needs_sim = pytest.mark.skipif(not _have_make(), reason="needs make + g++")


# ------------------------------------------------------------------------------------------------------------------- switches
def test_the_defaults_are_w4a16_on_both_cards():
    """Since 30.10. (before: W4A4 for the prefill on the 5090): W4A16 on both cards in decode
    AND prefill; W4A4 / W4A8 only measured, behind an explicit switch."""
    assert xp.configured("5090", "decode") == "w4a16"
    assert xp.configured("5090", "prefill") == "w4a16"
    assert xp.configured("3080", "decode") == "w4a16"
    assert xp.configured("3080", "prefill") == "w4a16"
    # formhp-pffp4decode-1030: PFFP4 over the resident arena is opt-in (slower than the int8 chain at every prefill size, bench
    # 29.10.); the w4a4 prefill itself stays the default, the cold ring keeps PFFP4 (FLLIPER_FORMHP_PFFP4)
    assert xp.w16_kernel() == "marlin" and xp.on_fail_policy() == "abort" and not xp.pf_fp4_on() and xp.pf_wave() == 32


def test_switches_override_and_wrong_value_is_named(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_EXP_DECODE_3080", "W4A8")
    monkeypatch.setenv("FLLIPER_FORMHP_EXP_PREFILL_5090", "w4a16")
    assert xp.configured("3080", "decode") == "w4a8"
    assert xp.configured("5090", "prefill") == "w4a16"
    assert xp.configured("5090", "decode") == "w4a16"
    monkeypatch.setenv("FLLIPER_FORMHP_EXP_DECODE_5090", "w4a4")
    assert xp.configured("5090", "decode") == "w4a4"
    monkeypatch.setenv("FLLIPER_FORMHP_EXP_DECODE_5090", "w4a2")
    with pytest.raises(ValueError, match="FLLIPER_FORMHP_EXP_DECODE_5090"):
        xp.configured("5090", "decode")


def test_notaus_puts_every_card_on_w4a16(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_EXPREC", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_EXP_DECODE_3080", "w4a8")
    assert all(xp.configured(c, p) == "w4a16" for c in xp.CARDS for p in xp.PHASES)
    assert xp.ledger_mib("5090") == {} and xp.ledger_mib("3080") == {}
    assert "master=OFF" in xp.summary_line()


def test_card_mapping_by_capability():
    assert xp.card_of_capability((12, 0)) == "5090"
    assert xp.card_of_capability((8, 6)) == "3080"
    assert xp.card_of_capability((8, 9)) is None and xp.card_of_capability((9, 0)) is None
    assert xp.card_of(torch.device("cpu")) is None


def test_phase_rule_scope_then_published_then_rows():
    from flliper.srt.layers.moe import formhp_phase as ph

    assert xp.phase_for(8) == "decode" and xp.phase_for(xp.DECODE_MAX_ROWS + 1) == "prefill"
    tok = ph._phase.set("prefill")
    try:
        assert xp.phase_for(8) == "prefill"
        with xp.phase_scope("decode"):
            assert xp.phase_for(4096) == "decode"
    finally:
        ph._phase.reset(tok)


def test_decide_cpu_tensor_and_force(monkeypatch):
    h = torch.zeros(8, 2560)
    assert xp.decide(h) is None   # not a card
    with xp.force("w4a16"):
        assert xp.decide(h) is None


# ------------------------------------------------------------------------------------------------------------------- Marlin reads
def _kvalue(nib: int) -> int:
    mag = (0, 1, 2, 3, 4, 6, 8, 12)[nib & 7]
    return -mag if nib & 8 else mag


@needs_sim
def test_word_to_s8_gives_every_lane_its_marlin_rows_in_virtual_k_order():
    S = xp.sim_lib()
    g = torch.Generator().manual_seed(3)
    K, N = 16, 64
    q_kn = torch.randint(0, 16, (K, N), generator=g, dtype=torch.uint8)
    packed = mi.marlin_pack_ref(q_kn).view(torch.int32).reshape(-1)    # [2N] int32 = 128 words of the one 64-column group
    vreal = [int(S.formhp_exprec_sim_vreal(v)) for v in range(16)]
    assert sorted(vreal) == list(range(16))
    pa, pb = ctypes.c_uint32(), ctypes.c_uint32()
    for L in range(32):
        gq, t = L >> 2, L & 3
        for j in range(4):
            w = int(packed[4 * L + j]) & 0xFFFFFFFF
            S.formhp_exprec_sim_word_to_s8(w, ctypes.byref(pa), ctypes.byref(pb))
            for reg, n in ((pa.value, 16 * j + gq), (pb.value, 16 * j + gq + 8)):
                got = [((reg >> (8 * i)) & 0xFF) - (256 if (reg >> (8 * i)) & 0x80 else 0) for i in range(4)]
                want = [_kvalue(int(q_kn[vreal[4 * t + i], n])) for i in range(4)]
                assert got == want, (L, j, n)


@needs_sim
def test_scale_bytes_of_every_lane_against_the_marlin_scale_packer():
    S = xp.sim_lib()
    # 64 distinct positive E4M3 values for one 64-row chunk, one k-block
    codes = torch.arange(1, 65, dtype=torch.uint8)
    s_rm = codes.view(torch.float8_e4m3fn).reshape(64, 1)               # [N=64 rows, K/16=1]
    m = nl.scales_rowmajor_to_marlin(s_rm.unsqueeze(0))[0].view(torch.uint8).reshape(-1)   # [1, 64] -> 64 bytes
    for L in range(32):
        gq = L >> 2
        for j in range(4):
            for h in range(2):
                b = int(m[8 * gq + int(S.formhp_exprec_sim_scale_byte(j, h))])
                n = 16 * j + gq + 8 * h
                want = float(s_rm[n, 0].float()) * 2.0 ** -105
                assert float(S.formhp_exprec_sim_marlin_scale(b)) == pytest.approx(want, rel=0, abs=0), (L, j, h)


# ------------------------------------------------------------------------------------------------------------------- quantisers
@needs_sim
def test_e2m1_and_e4m3_rounding_match_the_pffp4_and_torch_rules():
    from flliper.srt.layers.moe.formhp_pffp4 import e2m1_round

    S = xp.sim_lib()
    vals = torch.tensor([0.0, 0.25, 0.26, 0.74, 0.75, 1.25, 1.26, 1.75, 2.5, 2.51, 3.5, 4.9, 5.0, 5.1, 6.0, 7.5, 100.0, -0.75,
                         -2.5, -5.0, -0.1], dtype=torch.float32)
    ref = e2m1_round(vals)
    for v, r in zip(vals.tolist(), ref.tolist()):
        assert int(S.formhp_exprec_sim_e2m1x2(v)) == int(round(2 * r)), v
    g = torch.Generator().manual_seed(1)
    x = torch.cat([torch.rand(2000, generator=g) * 440.0, torch.rand(2000, generator=g) * 0.02, torch.tensor([0.0, 448.0, 1e-4])])
    for v in x.tolist():
        want = float(torch.tensor(v).to(torch.float8_e4m3fn).float())
        assert float(S.formhp_exprec_sim_e4m3(v)) == want, v
    assert float(S.formhp_exprec_sim_e4m3(470.0)) == 448.0 and float(S.formhp_exprec_sim_e4m3(1e9)) == 448.0


@needs_sim
def test_w4a4_quantiser_is_basalts_bit_for_bit():
    from flliper.srt.layers.moe.formhp_pffp4 import quantize_fp4_rows_reference

    S = xp.sim_lib()
    g = torch.Generator().manual_seed(7)
    x = torch.randn(6, 2560, generator=g) * torch.tensor([0.01, 0.3, 1.0, 3.0, 50.0, 1.0])[:, None]
    x[5, 17] = 900.0   # an outlier channel
    codes, sb, gs = quantize_fp4_rows_reference(x)
    perm = xp._vreal_perm()
    q = torch.empty(2560, dtype=torch.int8)
    sa = torch.empty(160, dtype=torch.float32)
    gg = torch.empty(1, dtype=torch.float32)
    for r in range(6):
        row = x[r].contiguous()
        S.formhp_exprec_sim_quant_row(0, row.data_ptr(), 2560, q.data_ptr(), sa.data_ptr(), gg.data_ptr())
        real = torch.empty(2560, dtype=torch.float64).view(-1, 16)
        real[:, perm] = q.double().view(-1, 16)
        assert torch.equal(real.reshape(-1), (2 * codes[r]).double())
        assert torch.equal(sa, sb[r]) and float(gg) == float(gs[r])


@needs_sim
def test_w4a8_quantiser_is_the_zc_q8_0_block():
    from flliper.srt.layers.moe import formhp_zc as zc

    Z = zc.sim_lib()
    S = xp.sim_lib()
    g = torch.Generator().manual_seed(9)
    x = torch.randn(640, generator=g) * 2.0
    q = torch.empty(640, dtype=torch.int8)
    sa = torch.empty(40, dtype=torch.float32)
    gg = torch.empty(1, dtype=torch.float32)
    S.formhp_exprec_sim_quant_row(1, x.data_ptr(), 640, q.data_ptr(), sa.data_ptr(), gg.data_ptr())
    perm = xp._vreal_perm()
    real = torch.empty(640, dtype=torch.int8).view(-1, 16)
    real[:, perm] = q.view(-1, 16)
    real = real.reshape(-1)
    for bb in range(20):
        blk = x[32 * bb: 32 * bb + 32].contiguous()
        qz = torch.empty(32, dtype=torch.int8)
        d = float(Z.formhp_zc_sim_quant_block(blk.data_ptr(), qz.data_ptr()))
        assert torch.equal(qz, real[32 * bb: 32 * bb + 32])
        assert float(sa[2 * bb]) == d and float(sa[2 * bb + 1]) == d
    assert float(gg) == 1.0


# ------------------------------------------------------------------------------------------------------------------- the chain
def _block(E=3, H=256, I=128, seed=0):
    g = torch.Generator().manual_seed(seed)

    def proj(R, C):
        w = torch.randint(0, 256, (R, C // 2), generator=g, dtype=torch.uint8)
        s = (torch.rand(R, C // 16, generator=g) * 2 + 0.05).to(torch.float8_e4m3fn)
        return w, s

    gate = [proj(I, H) for _ in range(E)]
    up = [proj(I, H) for _ in range(E)]
    down = [proj(H, I) for _ in range(E)]
    g13 = torch.rand(E, generator=g) * 0.01 + 0.001
    g2 = torch.rand(E, generator=g) * 0.01 + 0.001
    nb = nl.native_block_from_checkpoint(
        torch.stack([torch.cat([gate[e][0], up[e][0]], 0) for e in range(E)]), torch.stack([down[e][0] for e in range(E)]),
        torch.stack([torch.cat([gate[e][1], up[e][1]], 0) for e in range(E)]), torch.stack([down[e][1] for e in range(E)]), g13, g2)
    mb = nl.native_to_marlin(nb)
    return dataclasses.replace(mb, gs13_f32=None, gs2_f32=None)


def _inputs(T=5, H=256, seed=1):
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(T, H, generator=g) * 2).to(torch.bfloat16)
    slots = torch.tensor([[0, 2], [1, -1], [2, 0], [-1, -1], [0, 1]], dtype=torch.int32)[:T]
    w = torch.rand(T, 2, generator=g)
    return x, slots, w


@needs_sim
@pytest.mark.parametrize("arith", ["w4a4", "w4a8", "w4a16"])
@pytest.mark.parametrize("nt", [1, 2, 4])
def test_host_build_matches_the_float64_oracle(arith, nt):
    blk = _block()
    x, slots, w = _inputs()
    y = xp.sim_run(x, blk, slots, w, arith, nt=nt)
    ref = xp.reference(x, blk, slots, w, arith)
    assert xp.rel_rms(y, ref) < 5e-3, xp.rel_rms(y, ref)
    assert torch.all(y[3] == 0)   # a token without a live lane: exactly 0


@needs_sim
def test_corrupted_scale_and_wrong_expert_fail_the_oracle():
    blk = _block()
    x, slots, w = _inputs()
    ref = xp.reference(x, blk, slots, w, "w4a8")
    bad = dataclasses.replace(blk, s13=blk.s13.clone())
    u = bad.s13.view(torch.uint8)
    u[0] = u[0].flip(-1)   # expert 0's gate/up scale bytes read in a wrong order (a layout error of the scale map)
    assert xp.rel_rms(xp.sim_run(x, bad, slots, w, "w4a8"), ref) > 2e-2
    swapped = torch.where(slots == 0, torch.full_like(slots, 1), torch.where(slots == 1, torch.zeros_like(slots), slots))
    assert xp.rel_rms(xp.sim_run(x, blk, swapped, w, "w4a8"), ref) > 0.2


@needs_sim
def test_tile_width_does_not_change_the_bits():
    blk = _block()
    x, slots, w = _inputs()
    for arith in ("w4a4", "w4a8"):
        ys = [xp.sim_run(x, blk, slots, w, arith, nt=nt) for nt in (1, 2, 4)]
        assert torch.equal(ys[0], ys[1]) and torch.equal(ys[0], ys[2])


@needs_sim
def test_out_scale_is_the_routed_scaling_factor():
    blk = _block()
    x, slots, w = _inputs()
    y1 = xp.sim_run(x, blk, slots, w, "w4a8")
    y2 = xp.sim_run(x, blk, slots, w, "w4a8", out_scale=2.0)
    assert torch.equal(y2, y1 * 2.0)


@needs_sim
def test_workspace_mirror_equals_the_c_map():
    S = xp.sim_lib()
    for (T, k, E, H, I) in ((8, 10, 150, 2560, 640), (48, 10, 2048, 2560, 640), (2048, 10, 200, 2560, 640), (5, 2, 3, 256, 128)):
        for mode in (0, 1, 2):
            nt = xp.nt_for(T)
            assert int(S.formhp_exprec_sim_ws_bytes(T, k, E, H, I, nt, mode)) == xp.ws_bytes(T, k, E, H, I, nt, mode)


def test_int8_workspace_fits_the_peer_held_prefill_scratch():
    """formhp-peeroom-1029: the peer's prefill windows carve the chain's workspace out of the held Marlin caches."""
    from flliper.srt.layers.moe import formhp_peer_scratch as ps

    for mode in (0, 1):
        need = xp.ws_bytes(2048, 10, 256, 2560, 640, xp.nt_for(2048), mode)
        assert need <= ps.scratch_bytes(2048, 10, 2560, 640), (mode, need)


# ------------------------------------------------------------------------------------------------------------------- ZC w4a4
@needs_sim
def test_zc_fake_quant_row_is_the_chains_w4a4_rounding():
    from flliper.srt.layers.moe import formhp_zc as zc

    Z = zc.sim_lib()
    Z.formhp_zc_sim_fq4_row.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p]
    Z.formhp_zc_sim_fq4_row.restype = None
    g = torch.Generator().manual_seed(4)
    x = torch.randn(3, 2560, generator=g) * 3
    want = xp.quant_values(x, "w4a4")
    for r in range(3):
        out = torch.empty(2560, dtype=torch.float32)
        row = x[r].contiguous()
        Z.formhp_zc_sim_fq4_row(row.data_ptr(), 2560, out.data_ptr())
        assert torch.equal(out.double(), want[r].float().double())


def test_zc_mode_without_a_card_keeps_the_cpu_tiers_arithmetic():
    from flliper.srt.layers.moe import formhp_zc as zc

    assert zc.zc_mode(torch.device("cpu")) == (1 if zc.zc_a16() else 0)
    assert xp.ZC_MODE == {"w4a8": 0, "w4a16": 1, "w4a4": 2}


# ------------------------------------------------------------------------------------------------------------------- wiring
def test_pffp4_attaches_only_under_5090_prefill_w4a4(monkeypatch):
    from flliper.srt.layers.moe import formhp_pffp4 as pf

    said = []

    class _Cs:
        device = torch.device("cpu")

    monkeypatch.setenv("FLLIPER_FORMHP_EXP_PREFILL_5090", "w4a8")
    assert pf.attach_pffp4(_Cs(), emit=said.append) is None
    assert "expert precision 5090 prefill = w4a8" in said[-1]
    monkeypatch.setenv("FLLIPER_FORMHP_EXP_PREFILL_5090", "w4a4")
    assert pf.attach_pffp4(_Cs(), emit=said.append) is None
    assert "not a CUDA card" in said[-1]   # it went on to the card check: the switch let it through
    monkeypatch.setenv("FLLIPER_FORMHP_EXPREC", "0")
    assert pf.attach_pffp4(_Cs(), emit=said.append) is None
    assert "5090 prefill = w4a16" in said[-1]


def test_ledger_posts_book_the_switches(monkeypatch):
    from flliper.srt import formhp_plan as fp

    assert xp.ledger_mib("5090") == {}   # the defaults: decode on Marlin, prefill w4a4 on the int8 chain (formhp-pffp4decode-1030)
    # formhp-prec12-1030: the resident arena is w4a16 by default; PFFP4 over it needs the arena to follow the w4a4 prefill switch
    monkeypatch.setenv(xp.PF_FP4_ENV, "1")
    assert xp.ledger_mib("5090") == {}
    monkeypatch.setenv(xp.ARENA_5090_PREFILL_ENV, "follow")
    assert xp.ledger_mib("5090") == {}   # desk/formhp-prefill-w4a16-1030: follow = the w4a16 prefill default, nothing booked
    monkeypatch.setenv("FLLIPER_FORMHP_EXP_PREFILL_5090", "w4a4")   # measurement switch
    # resident PFFP4 opted in: its scratch wave is booked
    host = xp.ledger_mib("5090")
    assert set(host) == {"pffp4 ggml scratch wave"}
    monkeypatch.setenv("FLLIPER_FORMHP_EXP_DECODE_5090", "w4a4")
    assert set(xp.ledger_mib("5090")) == {"decode graph workspace", "zc fake-quant x", "pffp4 ggml scratch wave"}
    monkeypatch.delenv("FLLIPER_FORMHP_EXP_DECODE_5090")
    assert host["pffp4 ggml scratch wave"] == pytest.approx(32 * xp.GGML_EXPERT_BYTES / 2**20)
    assert xp.ledger_mib("3080") == {}   # w4a16 on Marlin: nothing new
    posts = fp.FormHPPosts.section_2_3(mtp_gib=0.77) if hasattr(fp.FormHPPosts, "section_2_3") else None
    if posts is None:
        pytest.skip("no spec posts constructor in this tree")
    p2 = xp.ledger_posts(posts)
    assert p2.exprec_host_gib == pytest.approx(sum(host.values()) / 1024.0) and p2.exprec_peer_gib == 0.0
    assert p2.source_of("exprec_host_gib")[0] == "geometry"


def test_marlin_masked_moe_routes_through_the_switch():
    import inspect

    from flliper.srt.layers.moe import formhp_marlin_grouped as mg

    src = inspect.getsource(mg.marlin_masked_moe)
    assert "_xp.decide(hidden_states)" in src and "_xp.masked_moe(" in src


# ------------------------------------------------------------------------------------------------------------------- builds
@pytest.mark.skipif(not _have_nvcc(), reason="needs make + nvcc")
def test_device_library_builds_for_sm86_and_sm120(tmp_path, monkeypatch):
    import subprocess

    monkeypatch.setenv("FLLIPER_FORMHP_EXPREC_LIB_DIR", str(tmp_path))
    so = xp.build_library(force=True)
    L = ctypes.CDLL(so)
    for sym in ("formhp_exprec_run", "formhp_exprec_abi", "formhp_exprec_ws_bytes", "formhp_exprec_device_supported"):
        assert hasattr(L, sym)
    buf = (ctypes.c_uint64 * 8)()
    L.formhp_exprec_abi(buf, 8)
    assert tuple(buf)[0] == ctypes.sizeof(xp.ExprecArgs) and tuple(buf)[7] == xp.ABI_VERSION
    out = subprocess.run(["/usr/local/cuda/bin/cuobjdump", "--list-elf", so], capture_output=True, text=True).stdout
    assert "sm_86" in out and "sm_120" in out


@pytest.mark.skipif(not _have_nvcc(), reason="needs make + nvcc")
def test_zc_library_with_the_w4a4_mode_builds_for_sm86_and_sm120(tmp_path, monkeypatch):
    import subprocess

    from flliper.srt.layers.moe import formhp_zc as zc

    monkeypatch.setenv("FLLIPER_FORMHP_ZC_LIB_DIR", str(tmp_path))
    so = zc.build_library(force=True) if "force" in zc.build_library.__code__.co_varnames else zc.build_library()
    L = ctypes.CDLL(so)
    buf = (ctypes.c_uint64 * 6)()
    L.formhp_zc_abi(buf, 6)
    assert tuple(buf)[0] == ctypes.sizeof(zc.ZcArgs)
    L.formhp_zc_slot_abi(buf, 6)
    assert tuple(buf)[0] == ctypes.sizeof(zc.ZcSlotArgs)
    out = subprocess.run(["/usr/local/cuda/bin/cuobjdump", "--list-elf", so], capture_output=True, text=True).stdout
    assert "sm_86" in out and "sm_120" in out


def test_peer_prefill_workspace_is_carved_from_the_held_scratch():
    """formhp-peeroom-1029: inside a booked peer prefill window the chain's int8 workspace (128 MB at 2048 rows, more than cache13
    alone) is ONE contiguous piece of the held buffer, spanning cache13 and cache2 -- nothing is allocated at the spike."""
    from flliper.srt.layers.moe import formhp_peer_scratch as ps

    rows = 64   # the 2048-row geometry scaled down; the ratio cache13 : need is the same
    sc = ps.PeerPrefillScratch(rows, 10, 2560, 640, device="cpu")
    need = xp.ws_bytes(rows, 10, 256, 2560, 640, xp.nt_for(rows), 1)
    assert need > 2 * sc.cap13   # cache13 alone would not hold it
    with sc.active():
        ws = xp._workspace(need, torch.device("cpu"))
    assert ws.numel() == need and ws.data_ptr() == sc.buf.data_ptr()
    assert sc.stats["hits"] == 1


@needs_sim
def test_zc_w4a4_mode_equals_the_oracle_on_the_same_rounding():
    """ZC mode 2 (the 5090's w4a4 share of the CPU tier): x and h rounded by the chain's quantiser, the fp32-activation dot -- the
    host build against float64 on the same rounded values (exact fp32 arithmetic: 1e-6), and clearly apart from mode 1 (w4a16)."""
    from flliper.srt.layers.moe import formhp_zc as zc
    from flliper.srt.layers.moe.formhp_pffp4 import dequant_ggml_rows

    Z = zc.sim_lib()
    H, I = 2560, 640
    g = torch.Generator().manual_seed(0)
    gu = torch.randint(0, 256, (2 * I, H // 64, 36), generator=g, dtype=torch.uint8)
    gu[..., :4] = torch.randint(0x30, 0x40, (2 * I, H // 64, 4), generator=g, dtype=torch.uint8)
    dn = torch.randint(0, 256, (H, I // 64, 36), generator=g, dtype=torch.uint8)
    dn[..., :4] = torch.randint(0x30, 0x40, (H, I // 64, 4), generator=g, dtype=torch.uint8)
    x = torch.randn(2, H, generator=g).to(torch.bfloat16)
    wgu, wd = dequant_ggml_rows(gu), dequant_ggml_rows(dn)
    sg, su, sd = 0.01, 0.012, 0.02

    def run(mode):
        out = torch.zeros(2, H)
        arr = lambda t, v: (t * len(v))(*v)
        rc = Z.formhp_zc_sim_run(x.data_ptr(), 2, H, I, 1, arr(ctypes.c_uint64, [gu.data_ptr()]), arr(ctypes.c_uint64, [dn.data_ptr()]),
                                 arr(ctypes.c_float, [sg]), arr(ctypes.c_float, [su]), arr(ctypes.c_float, [sd]),
                                 arr(ctypes.c_int32, [0]), arr(ctypes.c_int32, [2]), arr(ctypes.c_int32, [0, 1]),
                                 arr(ctypes.c_float, [1.0, 0.5]), arr(ctypes.c_int32, [0, 1, 2]), arr(ctypes.c_int32, [0, 1]),
                                 out.data_ptr(), mode)
        assert rc == 0
        return out

    xq = xp.quant_values(x.float(), "w4a4")
    ref = torch.zeros(2, H, dtype=torch.float64)
    for t, wt in ((0, 1.0), (1, 0.5)):
        gg = sg * (wgu[:I] @ xq[t])
        uu = su * (wgu[I:] @ xq[t])
        hq = xp.quant_values((gg / (1 + torch.exp(-gg)) * uu).float().unsqueeze(0), "w4a4")[0]
        ref[t] = wt * sd * (wd @ hq)
    y4 = run(2)
    assert xp.rel_rms(y4, ref) < 1e-6
    assert xp.rel_rms(y4, run(1)) > 0.02
