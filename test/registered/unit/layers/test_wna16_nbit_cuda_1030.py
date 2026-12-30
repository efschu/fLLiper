# SPDX-License-Identifier: Apache-2.0
"""desk/wna16-nbit-native-1030: the CUDA kernels of the native N-bit route on a card (skipped without CUDA).

For every width 2..8 (dense bitstream, the checkpoint packing), symmetric and with a zero point, bf16 and fp16 activations,
fp16 and bf16 scales:
* ``dequant`` (prefill transient) == RNE of the exact (c - z) * s, bit for bit;
* ``gemv`` (CUDA cores) and ``mma`` (tensor cores, split-K and not) == the fp64 product with the exact weights within the
  fp32-accumulation bound, for the decode M range (1, 6, 8, 16, 24, 32, 48, 64) and an M > 64 chunked launch.
Run in the image: ``python -m pytest test/registered/unit/layers/test_wna16_nbit_cuda_1030.py -q``.
"""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA card")


def _case(bits, n, k, zp, sdt, seed):
    from flliper.srt.layers.quantization import wna16_nbit_triton as nb

    g = torch.Generator().manual_seed(seed)
    codes = torch.randint(0, 1 << bits, (n, k), generator=g, dtype=torch.int32)
    wp = nb.pack_codes_ref(codes, bits, nb.LAYOUT_DENSE).cuda()
    ng = k // 64
    sc = (torch.rand(n, ng, generator=g) * 0.02 + 0.001).to(sdt).cuda()
    zpk = None
    if zp:
        zc = torch.randint(0, 1 << bits, (n, ng), generator=g, dtype=torch.int32)
        zpk = nb.pack_codes_ref(zc.t().contiguous(), bits, nb.LAYOUT_DENSE).t().contiguous().cuda()
    ref = nb.dequant_ref(wp, sc, bits=bits, k=k, group=64, layout=nb.LAYOUT_DENSE, zero_point=zpk,
                         zp_layout=nb.LAYOUT_DENSE, dtype=torch.float64)
    return wp, sc, zpk, ref


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("zp", [False, True])
def test_dequant_is_one_rne_rounding_of_the_exact_product(bits, zp):
    from flliper.jit_kernel import wna16_nbit as cu

    for adt, sdt in ((torch.bfloat16, torch.float16), (torch.float16, torch.float16), (torch.bfloat16, torch.bfloat16)):
        wp, sc, zpk, ref = _case(bits, 192, 640, zp, sdt, bits)
        got = cu.dequant(wp, sc, bits=bits, k=640, group=64, out_dtype=adt, zero_point=zpk)
        assert torch.equal(got, ref.to(adt)), (bits, zp, adt, sdt)


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("zp", [False, True])
def test_gemv_and_mma_match_the_exact_weights(bits, zp):
    from flliper.jit_kernel import wna16_nbit as cu

    torch.manual_seed(bits)
    for n, k in ((200, 640), (4224, 1280)):
        for adt in (torch.bfloat16, torch.float16):
            wp, sc, zpk, ref = _case(bits, n, k, zp, torch.float16, bits + n)
            bias = (torch.randn(n) * 0.1).to(adt).cuda()
            for m in (1, 6, 8, 16, 24, 32, 48, 64, 80):
                x = (torch.randn(m, k) * 0.5).to(adt).cuda()
                yr = x.double() @ ref.t() + bias.double()
                den = x.double().abs() @ ref.abs().t() + bias.double().abs() + 1e-9
                tol = 2.0 ** -7  # fp32 accumulation + one rounding to the 16-bit output
                ys = {"mma": cu.mma(x, wp, sc, bits=bits, group=64, zero_point=zpk, bias=bias)}
                ys["mma_split1"] = cu.mma(x, wp, sc, bits=bits, group=64, zero_point=zpk, bias=bias, slices=1)
                ys["mma_narrow"] = cu.mma(x, wp, sc, bits=bits, group=64, zero_point=zpk, bias=bias, cfg=2)
                ys["mma_wide"] = cu.mma(x, wp, sc, bits=bits, group=64, zero_point=zpk, bias=bias, cfg=1)
                # dynamic shared memory > 48 KB: 256-column tiles, 4 stages
                ys["mma_256x8w4s"] = cu.mma(x, wp, sc, bits=bits, group=64, zero_point=zpk, bias=bias, cfg=5 | (4 << 8))
                ys["mma_256x16w3s"] = cu.mma(x, wp, sc, bits=bits, group=64, zero_point=zpk, bias=bias, cfg=7 | (3 << 8),
                                             slices=3)
                ys["mma_128x4t4s"] = cu.mma(x, wp, sc, bits=bits, group=64, zero_point=zpk, bias=bias, cfg=3 | (4 << 8))
                if m <= 32:
                    ys["mma_kw2"] = cu.mma(x, wp, sc, bits=bits, group=64, zero_point=zpk, bias=bias,
                                           cfg=2 | (2 << 8) | (2 << 16), slices=2)
                if m <= 32:
                    ys["gemv"] = cu.gemv(x, wp, sc, bits=bits, group=64, zero_point=zpk, bias=bias)
                for name, y in ys.items():
                    rel = float(((y.double() - yr).abs() / den).max())
                    assert rel <= tol, (name, bits, zp, n, k, str(adt), m, rel)
