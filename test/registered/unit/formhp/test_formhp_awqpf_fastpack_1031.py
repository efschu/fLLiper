# SPDX-License-Identifier: Apache-2.0
"""formhp-awqpf-1031 (loader fast pack): the AWQ prefill roots after formb225 (boot_..._dkrnfawq..._133928 vs NVFP4 boot_..._dkrnfnvfp4..._142155).

1. ``formhp_kv_elastic.fill_mover`` answered None for a mover on the format's device converters (``fdev``, ``mode`` stays "cpu"):
   every KV grow / chunk room then had the host converters' budget of 16 conversions per change ("layer 0: 42 host expert(s) found
   no CPU row (standby or free)" -> the PF58 prompt in 2176-row chunks, NVFP4 10752) and the KV-AHEAD copy-down / fill ran per
   expert on the host converters ("FORMHP-KV-AHEAD copy rows=1 ... ms=351.8 gbps=0.01"). Now a card mover is either kind; the
   mover methods those paths call (slots_to_cpu / slots_to_cpu_into / cpu_to_marlin_stacked + block_write_rows) give the bytes of
   the per-expert reference.
2. The load helpers ``pack_bitstream`` / ``unpack_int32_cols`` went through bit planes (~17 ms per 640x2560 projection): the room
   RAM copy's checkpoint path cost 120-165 ms per AWQ expert ("FORMHP-ROOM-RAM-COPY ... ms_per_expert=165.58 ... src_ckpt=385"),
   the first boot's CPU placement 489 s. The byte-wise path gives the same bytes.

Plain pytest, CPU only, never -n.
"""

from __future__ import annotations

import os
import types

import pytest
import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_kv_elastic as KE  # noqa: E402
from flliper.srt.expfmt.descriptor import FormatDescriptor  # noqa: E402
from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc  # noqa: E402
from flliper.srt.expfmt.kernel_impl import marlin_grouped as mg  # noqa: E402
from flliper.srt.expfmt.loaders import grouped_common as gcm  # noqa: E402

AWQ = FormatDescriptor("int-zp", 4, 32, "bfloat16", "ct-pack-quantized", zp_dtype="int4")   # cyankiwi Qwen3.8-Flash-Next AWQ
GPTQ = FormatDescriptor("int-sym", 4, 128, "bfloat16", "ct-pack-quantized")
H, I, N = 512, 256, 5


# ---- 2. the load helpers: byte-wise == bit planes ------------------------------------------------------------------------
def _ref(monkeypatch, fn, *a):
    monkeypatch.setenv("FLLIPER_FORMHP_LOADER_FASTPACK", "0")
    try:
        return fn(*a)
    finally:
        monkeypatch.delenv("FLLIPER_FORMHP_LOADER_FASTPACK", raising=False)


@pytest.mark.parametrize("bits", [1, 2, 4])
@pytest.mark.parametrize("shape", [(1, 8), (7, 64), (640, 2560), (3, 24)])
def test_pack_bitstream_bytewise_equals_bit_planes(bits, shape, monkeypatch):
    r, c = shape
    if (c * bits) % 8:
        pytest.skip("not whole bytes")
    g = torch.Generator().manual_seed(r * 131 + c + bits)
    # values above 2^bits too: both paths keep only the low ``bits`` (the reference masks bit by bit)
    codes = torch.randint(0, 256, (r, c), dtype=torch.uint8, generator=g)
    ref = _ref(monkeypatch, gcm.pack_bitstream, codes, bits)
    got = gcm.pack_bitstream(codes, bits)
    assert got.dtype == ref.dtype == torch.uint8 and got.shape == ref.shape
    assert torch.equal(got, ref)
    assert torch.equal(gcm.unpack_bitstream(got, bits, c), codes & ((1 << bits) - 1))


@pytest.mark.parametrize("bits", [1, 2, 4, 8])
def test_unpack_int32_cols_and_rows_bytewise_equal_shifts(bits, monkeypatch):
    g = torch.Generator().manual_seed(bits)
    packed = torch.randint(-2**31, 2**31 - 1, (24, 40), dtype=torch.int64, generator=g).to(torch.int32)
    ref = _ref(monkeypatch, gcm.unpack_int32_cols, packed, bits)
    got = gcm.unpack_int32_cols(packed, bits)
    assert got.dtype == torch.uint8 and torch.equal(got, ref)
    assert torch.equal(gcm.unpack_int32_rows(packed, bits), _ref(monkeypatch, gcm.unpack_int32_rows, packed, bits))
    # a non-contiguous source (a transposed view) gives the same values
    t = packed.t()
    assert torch.equal(gcm.unpack_int32_cols(t, bits), _ref(monkeypatch, gcm.unpack_int32_cols, t.contiguous(), bits))


def test_unpack_int32_cols_other_widths_keep_the_shift_path(monkeypatch):
    packed = torch.arange(-50, 50, dtype=torch.int32).reshape(10, 10)
    assert torch.equal(gcm.unpack_int32_cols(packed, 3), _ref(monkeypatch, gcm.unpack_int32_cols, packed, 3))


def test_ct_int_zp_record_identical_on_both_paths(monkeypatch):
    """The AWQ (compressed-tensors int asym pack-quantized) adapter builds the same record bytes either way."""
    from flliper.srt.expfmt.loaders.awq import ct_int_zp_from_tensors

    g = torch.Generator().manual_seed(7)
    n, k = 64, 256
    r = {"weight_packed": torch.randint(-2**31, 2**31 - 1, (n, k // 8), dtype=torch.int64, generator=g).to(torch.int32),
         "weight_scale": (torch.rand((n, k // 32), generator=g) * 0.01 + 0.001).to(torch.bfloat16),
         "weight_zero_point": torch.randint(-2**31, 2**31 - 1, (n // 8, k // 32), dtype=torch.int64, generator=g).to(torch.int32)}
    ref = _ref(monkeypatch, ct_int_zp_from_tensors, r, "x", AWQ)
    got = ct_int_zp_from_tensors(r, "x", AWQ)
    for f in ("codes", "scales", "zeros"):
        a, b = getattr(got, f), getattr(ref, f)
        assert a.dtype == b.dtype and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)), f
