# SPDX-License-Identifier: Apache-2.0
"""desk/formhp-w6gemm-1031: GPU tests of the Humming route (one card, < 1 GiB; run inside a gpuq window by devtools/wna16_humming_gpu_check_1031.sh).

Skipped without CUDA or without humming-kernels. They are the GPU half of what the CPU file ``test_wna16_humming_1031.py`` cannot run:

* BIT-EXACT repack + dequant: a one-hot activation (the identity matrix) makes the GEMM return the effective weight matrix itself
  (y[m, n] = w_eff[n, m], every other product an exact 0), which must equal RN_bf16((c - 32) * RN_bf16(s_fp16)) -- the weight the kernel is
  specified to multiply with -- for EVERY element, torch.equal. A layout error, a permuted group or a wrong zero point cannot pass;
* the route against the exact fp64 dequant of the checkpoint codes at every M range (1 .. 300, the tuned kernels of each range);
* CUDA-graph capture and replay of the adopted layer (no Python on replay, same bytes as eager);
* ``finalize`` end to end with the speed gate off: the layer is adopted, keeps its parameter names and booked bytes, apply_weights takes it.
"""

from __future__ import annotations

import os

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")

BITS, GROUP = 6, 64


def _hum():
    from flliper.srt.layers.quantization.compressed_tensors.schemes import wna16_humming as h

    ok, why = h.probe()
    if not ok:
        pytest.skip(why)
    return h


def _layer(n, k, seed=0, dev="cuda"):
    from flliper.srt.layers.quantization import wna16_nbit_triton as nb
    from flliper.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16 import CompressedTensorsWNA16

    os.environ["FLLIPER_WNA16_HUMMING"] = "0"   # the native layer first; the test adopts it itself
    g = torch.Generator().manual_seed(seed)
    codes = torch.randint(0, 64, (n, k), generator=g, dtype=torch.int32)
    packed = nb.pack_codes_ref(codes, BITS, nb.LAYOUT_DENSE)
    scale = (torch.rand(n, k // GROUP, generator=g) * 0.02 + 0.001).to(torch.float16)
    s = CompressedTensorsWNA16(strategy="group", num_bits=BITS, group_size=GROUP, symmetric=True)
    layer = torch.nn.Module()
    with torch.device(dev):
        s.create_weights(layer, output_size=n, input_size=k, output_partition_sizes=[n], input_size_per_partition=k,
                         params_dtype=torch.bfloat16, weight_loader=None)
    layer.weight_packed.load_column_parallel_weight(packed.to(dev), tp_rank=0)
    layer.weight_scale.load_column_parallel_weight(scale.to(dev), tp_rank=0)
    s.process_weights_after_loading(layer)
    os.environ.pop("FLLIPER_WNA16_HUMMING", None)
    layer.scheme = s
    return s, layer, codes, scale


@pytest.mark.parametrize("n,k", [(256, 128), (512, 256), (1280, 640)])
def test_identity_activation_returns_the_effective_weight_bit_for_bit(n, k):
    h = _hum()
    s, layer, codes, scale = _layer(n, k)
    st = h._build(s, layer, torch.bfloat16, lambda t: t)
    eye = torch.eye(k, dtype=torch.bfloat16, device="cuda")
    y = torch.cat([st.run(eye[a: a + 128]) for a in range(0, k, 128)], 0)          # [K, N] = w_eff.T
    sb = scale.to(torch.bfloat16).repeat_interleave(GROUP, dim=1)                    # [N, K] RN_bf16(s_fp16)
    q = (codes - 32).to(torch.bfloat16)                                              # exact in bf16
    want = (q * sb).t().contiguous().to("cuda")                                      # one RN_bf16 of the exact product
    assert torch.equal(y, want), int((y != want).sum())


@pytest.mark.parametrize("m", [1, 2, 7, 16, 17, 33, 48, 64, 65, 128, 300])
def test_every_m_range_matches_the_exact_dequant(m):
    from flliper.srt.layers.quantization import wna16_nbit_triton as nb

    h = _hum()
    s, layer, codes, scale = _layer(1280, 2560)
    st = h._build(s, layer, torch.bfloat16, lambda t: t)
    wref = nb.dequant_ref(layer.weight_packed.data, layer.weight_scale.data, bits=BITS, k=2560, group=GROUP, layout=nb.LAYOUT_DENSE,
                          dtype=torch.float64)
    x = (torch.randn(m, 2560, device="cuda") * 0.3).to(torch.bfloat16)
    y = st.run(x)
    ref = x.double() @ wref.t()
    bound = x.double().abs() @ wref.abs().t()
    assert bool(((y.double() - ref).abs() <= h.SELFTEST_REL_TOL * bound + h.SELFTEST_ABS_TOL).all())


def test_correctness_gate_function_passes_on_a_real_shape():
    h = _hum()
    s, layer, *_ = _layer(1280, 2560)
    st = h._build(s, layer, torch.bfloat16, lambda t: t)
    ok, why = h.correctness(s, layer, st)
    assert ok, why


def test_cuda_graph_capture_and_replay_equal_eager():
    h = _hum()
    s, layer, *_ = _layer(1280, 2560)
    st = h._build(s, layer, torch.bfloat16, lambda t: t)
    x = (torch.randn(9, 2560, device="cuda") * 0.3).to(torch.bfloat16)
    eager = st.apply(x, None).clone()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            st.apply(x, None)
    torch.cuda.current_stream().wait_stream(side)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = st.apply(x, None)
    x.copy_((torch.randn(9, 2560, device="cuda") * 0.3).to(torch.bfloat16))
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, st.apply(x, None)) and not torch.equal(out, eager)


def test_finalize_adopts_keeps_names_bytes_and_apply_weights_takes_it(monkeypatch):
    h = _hum()
    monkeypatch.setenv("FLLIPER_WNA16_HUMMING_GATE", "0")
    monkeypatch.setattr(h, "_VERDICT", {})
    s, layer, *_ = _layer(1280, 2560)
    before = sum(p.numel() * p.element_size() for p in layer.parameters())
    assert h.finalize(s, layer) is True
    assert layer.__dict__["_humming"] is not None and {n for n, _p in layer.named_parameters()} >= {"weight_packed", "weight_scale"}
    assert sum(p.numel() * p.element_size() for p in layer.parameters()) == before
    x = (torch.randn(5, 2560, device="cuda") * 0.3).to(torch.bfloat16)
    assert torch.equal(s.apply_weights(layer, x, None), layer._humming.run(x))
    assert s.precision_label(layer) == "w6a16-humming(dense,g64,bfloat16)"
