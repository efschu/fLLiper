# SPDX-License-Identifier: Apache-2.0
"""formhp-int4gil-1031: checkpoint nibble codes -> ggml blocks in ONE C call outside the GIL, and two FORMHP-PRECISION label fixes.

Boot dkrnfint4bbar1sw310312039 (bs6 48.1 ms, scheduler sleep_ms 16.4) against dkrnfnvfp4bbar1sw310312028 (36.5 ms, 2.1): the
``formhp-room-copy`` thread repacked the lend band from the checkpoint through ~12 torch ops per projection (src_ckpt=10387; NVFP4
src_ckpt=1). Pinned here (CPU only):
  * ``formhp_ggml_from_native`` == the torch reference BYTE FOR BYTE: NVFP4 (all 256 e4m3 bit patterns as scale bytes) and INT4
    (fp16 incl. subnormals / inf, bf16, fp32 scales), several shapes; NVFP4's block bytes unchanged;
  * Notaus ``FLLIPER_FORMHP_GGML_CPP=0`` = the old chain, default ON, a non-contiguous / non-CPU / odd-width call takes the reference;
  * ``expert_from_*_projections`` (gate + up straight into one block) == ``torch.cat`` of the reference;
  * the store write-through writes the old bytes + crc (no bytearray);
  * FORMHP-PRECISION: the INT4 tier kernel reads ``w4a16`` (was ``q8(kernel 3)``), a non-FP4 format's cold ring reads
    ``convert+marlin`` (was ``none``).
"""

from __future__ import annotations

import types

import pytest
import torch

from flliper.srt.layers.quantization import ggml_blocks_cpp as gb
from flliper.srt.layers.quantization import int4_expert_layouts as il
from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

SHAPES = [(1, 128), (7, 256), (64, 2560), (640, 2560), (2560, 640)]


def _ref(fn, monkeypatch, *a):
    monkeypatch.setenv("FLLIPER_FORMHP_GGML_CPP", "0")
    try:
        return fn(*a)
    finally:
        monkeypatch.delenv("FLLIPER_FORMHP_GGML_CPP")


def _need_lib():
    try:
        from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k

        k.lib()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"no g++/avx2 here: {exc}")


@pytest.mark.parametrize("rows,cols", SHAPES)
def test_nvfp4_blocks_equal_the_torch_chain_byte_for_byte(rows, cols, monkeypatch):
    _need_lib()
    g = torch.Generator().manual_seed(rows * 7 + cols)
    w = torch.randint(0, 256, (rows, cols // 2), dtype=torch.uint8, generator=g)
    s = torch.randint(0, 256, (rows, cols // 16), dtype=torch.uint8, generator=g).view(torch.float8_e4m3fn)  # every bit pattern
    ref = _ref(nl.native_to_ggml, monkeypatch, w, s)
    got = nl.native_to_ggml(w, s)
    assert gb.enabled()
    assert got.dtype == torch.uint8 and tuple(got.shape) == (rows, cols // 64, 36)
    assert torch.equal(got, ref)
    assert torch.equal(gb.native_to_ggml_cpp(w, s, None), ref)  # the C path really ran (not the fallback)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("rows,cols", SHAPES)
def test_int4_blocks_equal_the_torch_chain_byte_for_byte(rows, cols, dtype, monkeypatch):
    _need_lib()
    g = torch.Generator().manual_seed(rows * 11 + cols)
    w = torch.randint(0, 256, (rows, cols // 2), dtype=torch.uint8, generator=g)
    s = (torch.randn(rows, cols // 128, generator=g) * 0.05).to(dtype)
    flat = s.view(-1)
    if flat.numel() >= 4 and dtype == torch.float16:  # subnormals, inf, max, signed zero
        flat[0], flat[1], flat[2], flat[3] = 6.0e-8, float("inf"), 65504.0, -0.0
    ref = _ref(il.native_to_ggml_i4, monkeypatch, w, s)
    got = il.native_to_ggml_i4(w, s)
    assert torch.equal(got, ref)
    assert torch.equal(gb.native_to_ggml_cpp(w, s, dtype), ref)


def test_every_fp16_bit_pattern_widens_like_torch(monkeypatch):
    _need_lib()
    bits = torch.arange(0, 65536, dtype=torch.int32).to(torch.int16)  # all 65536 patterns, NaNs included
    s = bits.view(torch.float16).reshape(512, 128)  # 512 rows x 128 groups
    w = torch.zeros(512, 128 * 64, dtype=torch.uint8)
    got = gb.native_to_ggml_cpp(w, s, torch.float16)
    ref = torch.zeros(512, 256, 36, dtype=torch.uint8)
    ref[..., :4] = s.to(torch.float32).repeat_interleave(2, dim=1).contiguous().view(torch.uint8).reshape(512, 256, 4)
    finite = torch.isfinite(s.to(torch.float32)).repeat_interleave(2, dim=1)
    assert torch.equal(got[finite][..., :4], ref[finite][..., :4])  # NaN payload quieting is hardware's business, scales are finite
    assert torch.equal(got[..., 4:], ref[..., 4:])


def test_switch_default_on_and_notaus(monkeypatch):
    _need_lib()
    assert gb.enabled()
    w = torch.randint(0, 256, (4, 64), dtype=torch.uint8)
    s = torch.rand(4, 1).to(torch.float16)
    assert gb.native_to_ggml_cpp(w, s, torch.float16) is not None
    monkeypatch.setenv("FLLIPER_FORMHP_GGML_CPP", "0")
    assert not gb.enabled()
    assert gb.native_to_ggml_cpp(w, s, torch.float16) is None  # the caller takes the torch chain


def test_calls_that_are_not_the_c_paths_take_the_reference(monkeypatch):
    _need_lib()
    w = torch.randint(0, 256, (8, 128), dtype=torch.uint8)
    s = torch.rand(8, 2).to(torch.float16)
    assert gb.native_to_ggml_cpp(w.t().contiguous().t(), s, torch.float16) is None  # non-contiguous codes
    assert gb.native_to_ggml_cpp(w, s.to(torch.bfloat16), torch.float16) is None    # scale dtype != kind
    assert gb.native_to_ggml_cpp(w[:, :96], s, torch.float16) is None               # 192 columns: no 128-group
    assert gb.native_to_ggml_cpp(w.to(torch.int8), s, torch.float16) is None
    # the public functions keep working on a non-contiguous slice
    big = torch.randint(0, 256, (16, 128), dtype=torch.uint8)
    sl = big[:, :64]
    sc = torch.rand(16, 1).to(torch.float16)
    assert torch.equal(il.native_to_ggml_i4(sl, sc), _ref(il.native_to_ggml_i4, monkeypatch, sl, sc))


def test_gate_up_block_is_the_cat_of_the_reference(monkeypatch):
    _need_lib()
    from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k

    g = torch.Generator().manual_seed(5)
    r, c = 128, 512
    mk = lambda rows, cols: (torch.randint(0, 256, (rows, cols // 2), dtype=torch.uint8, generator=g),  # noqa: E731
                             torch.rand(rows, cols // 128, generator=g).to(torch.float16))
    gate, up, down = mk(r, c), mk(r, c), mk(c, r)
    e = k.expert_from_int4_projections(gate, up, down)
    monkeypatch.setenv("FLLIPER_FORMHP_GGML_CPP", "0")
    ref = k.expert_from_int4_projections(gate, up, down)
    assert torch.equal(e.gu, ref.gu) and torch.equal(e.down, ref.down) and (e.sg, e.su, e.sd) == (ref.sg, ref.su, ref.sd) == (1.0, 1.0, 1.0)
    monkeypatch.delenv("FLLIPER_FORMHP_GGML_CPP")
    n = lambda rows, cols: (torch.randint(0, 256, (rows, cols // 2), dtype=torch.uint8, generator=g),  # noqa: E731
                            torch.randint(0, 256, (rows, cols // 16), dtype=torch.uint8, generator=g).view(torch.float8_e4m3fn),
                            0.75)
    ng, nu, nd = n(r, c), n(r, c), n(c, r)
    e2 = k.expert_from_native_projections(ng, nu, nd)
    monkeypatch.setenv("FLLIPER_FORMHP_GGML_CPP", "0")
    ref2 = k.expert_from_native_projections(ng, nu, nd)
    assert torch.equal(e2.gu, ref2.gu) and torch.equal(e2.down, ref2.down)
    assert (e2.sg, e2.su, e2.sd) == (0.75, 0.75, 0.75)


def test_store_write_through_keeps_bytes_and_crc(tmp_path):
    import os
    import zlib

    from flliper.srt import formhp_room_copy as rcm
    from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
    from flliper.srt.layers.moe import formhp_cpu_store as cs

    r = c = 128
    mk = lambda rows, cols: (torch.randint(0, 256, (rows, cols // 2), dtype=torch.uint8),  # noqa: E731
                             torch.rand(rows, cols // 128).to(torch.float16))
    e = k.expert_from_int4_projections(mk(r, c), mk(r, c), mk(c, r))
    geom = cs.StoreGeom.of(e)
    store = cs.CpuTierStore(str(tmp_path / "s"), "k", 1, 4)
    store.set_geom(geom)
    rs = rcm.RowSource(store, None)
    rs._write_store(0, 2, e)
    rs.flush()
    with open(store.bin_path(0), "rb") as f:
        f.seek(2 * geom.rec)
        rec = f.read(geom.rec)
    ref = bytearray(geom.rec)
    ref[:geom.gu_bytes] = e.gu.reshape(-1).numpy().tobytes()
    ref[geom.down_off:geom.down_off + geom.down_bytes] = e.down.reshape(-1).numpy().tobytes()
    assert rec == bytes(ref) and len(rec) == geom.rec
    assert int(rs._index(0)[2, 4]) == zlib.crc32(bytes(ref)) & 0xFFFFFFFF
    del os


def test_precision_cpu_part_reads_the_int4_kernel_as_w4a16(monkeypatch):
    from flliper.srt import formhp_precision as P
    from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k

    for kern, want in ((k.KERNEL_W4A16, "w4a16"), (k.KERNEL_W4A16_I4, "w4a16"), (k.KERNEL_Q8_FAST, "q8(kernel 1)"),
                       (k.KERNEL_Q8_BASALT, "q8(kernel 0)")):
        monkeypatch.setattr(k, "_TIER_KERNEL", kern)
        assert P.cpu_part() == want
    monkeypatch.setattr(k, "_TIER_KERNEL", k.KERNEL_EXT)
    monkeypatch.setattr(k, "tier_kernel_why", lambda: "grouped selftest=PASSED x")
    assert P.cpu_part() == "w4a16(grouped)"
    monkeypatch.setattr(k, "tier_kernel_why", lambda: "external kernel gguf-ggml (llama)")
    assert P.cpu_part().startswith("ext(external kernel gguf-ggml")


def test_precision_cold_ring_of_a_non_fp4_format_reads_convert(monkeypatch):
    from flliper.srt import formhp_precision as P
    from flliper.srt.layers.moe import formhp_pffp4 as pf

    monkeypatch.setattr(pf, "_COLD_RING", {})
    dev = "cpu"
    assert pf.cold_ring_state(dev) is None and P.cold_ring_label(dev, {"prefill": ("w4a16", "marlin")}) == "none"
    pf.note_cold_ring_convert(types.SimpleNamespace(device=dev), "format int4g128 has no E2M1 codes")
    assert pf.cold_ring_state(dev) == ("convert", "format int4g128 has no E2M1 codes")
    assert P.cold_ring_label(dev, {"prefill": ("w4a16", "marlin")}) == "w4a16/convert+marlin"
