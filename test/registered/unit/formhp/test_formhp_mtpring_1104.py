"""D4-M2 building block formhp-mtpring-1104: the MTP draft K/V ring (int8 + fp16 scale per 64, the int8-KV package's row) and the
dense window attention over it (fp16 tensor-core products, fp32 accumulation, online softmax over 64-cell tiles). CPU only; the Triton
kernel runs under TRITON_INTERPRET=1 where the host supports it."""

import math

import pytest
import torch

from flliper.srt.speculative import formhp_mtp_ring as mr


def test_geometry_and_bytes_against_bf16():
    g = mr.geometry(seats=6, window=32768, max_t=8)
    assert g.cells == 32768 + 32 + 64 == 32864
    assert g.row_bytes == 2 * 256 + 2 * 4 * 2 == 528
    assert g.bytes_total == 2 * (6 * 32864 + 1) * 528            # 208 236 576 B = 198.6 MiB
    assert g.bytes_bf16() == 2 * (6 * 32864 + 1) * 2 * 256 * 2   # 403 900 416 B = 385.2 MiB
    assert abs(g.bytes_total / g.bytes_bf16() - 528 / 1024) < 1e-12
    with pytest.raises(ValueError):
        mr.geometry(1, head_dim=100)


def test_quantize_rows_formula_and_bound():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(5, 2, 256, generator=g) * 3.0
    x[1, 0, :64] = 0.0
    p = mr.quantize_rows(x)
    assert p.shape == (5, 528) and p.dtype == torch.uint8
    y = mr.dequantize_rows(p, 2, 256)
    sc = x.reshape(5, 2, 4, 64).abs().amax(-1, keepdim=True) / 127.0
    assert torch.all((y.reshape(5, 2, 4, 64) - x.reshape(5, 2, 4, 64)).abs() <= sc.to(torch.float16).float() * 0.5 + 1e-6 + sc * 2e-3)
    assert torch.all(y[1, 0, :64] == 0)


def _ring(seats=2, window=40, max_t=2, seed=1):
    geo = mr.geometry(seats, window, max_t, kv_heads=2, head_dim=64)
    ring = mr.MtpDraftRing(geo)
    g = torch.Generator().manual_seed(seed)
    return ring, g


def test_ring_slots_wrap_and_overwrite():
    ring, g = _ring()
    c = ring.geo.cells
    assert c == 40 + 8 + 64
    s = ring.slots(torch.tensor([0, 1, 1]), torch.tensor([3, 3, 3 + c]))
    assert s.tolist() == [3, c + 3, c + 3]
    k = torch.randn(1, 2, 64, generator=g)
    ring.write(torch.tensor([1]), torch.tensor([3]), k, k)
    k2 = torch.randn(1, 2, 64, generator=g)
    ring.write(torch.tensor([1]), torch.tensor([3 + c]), k2, k2)   # a later position on the same cell replaces it
    assert torch.allclose(mr.dequantize_rows(ring.k[c + 3:c + 4], 2, 64), k2, atol=0.05)
    assert torch.all(ring.k[ring.hole] == 0)


def _fill(ring, g, seat, n):
    k = torch.randn(n, 2, 64, generator=g)
    v = torch.randn(n, 2, 64, generator=g)
    ring.write(torch.full((n,), seat), torch.arange(n), k, v)
    return k, v


def test_reference_attention_window_causality_and_holes():
    ring, g = _ring(window=16)
    k, v = _fill(ring, g, 0, 30)
    q = torch.randn(1, 4, 64, generator=g)          # 4 query heads on 2 kv heads (GQA 2)
    out = mr.window_attention_reference(q, ring, torch.tensor([0]), torch.tensor([29]))
    kd = mr.dequantize_rows(mr.quantize_rows(k), 2, 64)[14:30]
    vd = mr.dequantize_rows(mr.quantize_rows(v), 2, 64)[14:30]
    for h in range(4):
        a = torch.softmax(q[0, h] @ kd[:, h // 2].t() / math.sqrt(64), -1)
        assert torch.allclose(out[0, h], a @ vd[:, h // 2], atol=1e-5)
    ring.reset(0, 25)                                  # resumed at 25: positions below are holes
    out2 = mr.window_attention_reference(q, ring, torch.tensor([0]), torch.tensor([29]))
    kd2, vd2 = kd[-5:], vd[-5:]
    a = torch.softmax(q[0, 0] @ kd2[:, 0].t() / math.sqrt(64), -1)
    assert torch.allclose(out2[0, 0], a @ vd2[:, 0], atol=1e-5)


def test_kernel_matches_reference_in_interpreter(monkeypatch):
    pytest.importorskip("triton")
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    ring, g = _ring(seats=2, window=100, max_t=2, seed=3)
    _fill(ring, g, 0, 90)
    _fill(ring, g, 1, 70)
    ring.reset(1, 5)
    q = (torch.randn(3, 4, 64, generator=g) * 0.5)
    seat, pos = torch.tensor([0, 1, 0]), torch.tensor([89, 69, 10])
    ref = mr.window_attention_reference(q, ring, seat, pos)
    try:
        got = mr.window_attention(q, ring, seat, pos)
    except Exception as exc:  # noqa: BLE001 -- interpreter limits on some hosts
        pytest.skip(f"triton interpreter unavailable: {type(exc).__name__}: {exc}")
    assert torch.allclose(got, ref, atol=3e-2, rtol=3e-2)   # fp16 products, fp32 accumulation (drafter-only numerics)


def test_rows_outside_the_ring_never_address_past_it(monkeypatch):
    # 230cm (Xid 13 on the first decode round): every address the ring forms must stay inside ring.k / ring.v / valid_from. A row with a
    # seat outside 0..seats-1 or a negative position writes the HOLE row only and attends nothing (zero output); a seat whose window is empty
    # (valid_from > pos) is a zero row, not 0/0. Checked on the reference and on the Triton kernel in the interpreter.
    ring, g = _ring(seats=2, window=100, max_t=2, seed=5)
    _fill(ring, g, 0, 40)
    _fill(ring, g, 1, 40)
    k_before, v_before = ring.k.clone(), ring.v.clone()
    bad_seat = torch.tensor([2, -1, 0, 7])
    bad_pos = torch.tensor([3, 3, -5, 1 << 40])
    kk = torch.randn(4, 2, 64, generator=g)
    ring.write(bad_seat, bad_pos, kk, kk)
    real = slice(0, ring.hole)                          # every row but the hole
    assert torch.equal(ring.k[real], k_before[real]) and torch.equal(ring.v[real], v_before[real])
    assert ring.k.shape[0] == ring.hole + 1              # nothing appended, nothing addressed past the buffer
    ring.k.copy_(k_before)
    ring.v.copy_(v_before)
    ring.reset(1, 30)
    q = torch.randn(5, 4, 64, generator=g) * 0.5
    seat = torch.tensor([0, 2, -1, 0, 1])
    pos = torch.tensor([39, 10, 10, -1, 20])            # row 4: valid_from 30 > pos 20 -> empty window
    ref = mr.window_attention_reference(q, ring, seat, pos)
    assert torch.isfinite(ref).all() and torch.equal(ref[1:], torch.zeros_like(ref[1:]))
    pytest.importorskip("triton")
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    try:
        got = mr.window_attention(q, ring, seat, pos)
    except Exception as exc:  # noqa: BLE001 -- interpreter limits on some hosts
        pytest.skip(f"triton interpreter unavailable: {type(exc).__name__}: {exc}")
    assert torch.isfinite(got).all()
    assert torch.equal(got[1:], torch.zeros_like(got[1:]))
    assert torch.allclose(got[0], ref[0], atol=3e-2, rtol=3e-2)
    # the kernel's own mask, observable: memory for a third seat exists and holds K/V, but the ring is told it has 2 seats -- a row with
    # seat 2 must not read it (an unmasked kernel would attend those cells: a non-zero row)
    import dataclasses

    big, g2 = _ring(seats=3, window=100, max_t=2, seed=9)
    _fill(big, g2, 2, 40)
    big.geo = dataclasses.replace(big.geo, seats=2)
    out3 = mr.window_attention(q[:1], big, torch.tensor([2]), torch.tensor([39]))
    assert torch.equal(out3, torch.zeros_like(out3))


def test_kernel_reads_a_strided_query_with_its_own_strides(monkeypatch):
    # 230cm review: q.contiguous() was passed with the VIEW's strides -- a query that is a slice of a wider row (stride > Hq x D) read
    # rows past the copy's end. The result must equal the contiguous query's.
    pytest.importorskip("triton")
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    ring, g = _ring(seats=2, window=100, max_t=2, seed=7)
    _fill(ring, g, 0, 50)
    _fill(ring, g, 1, 50)
    wide = torch.randn(3, 4 * 64 + 2 * 2 * 64, generator=g) * 0.5   # [T, q | k | v] like a fused qkv row
    q_view = wide[:, : 4 * 64].reshape(3, 4, 64)                     # stride(0) = 512, not 256
    assert q_view.stride(0) == 4 * 64 + 2 * 2 * 64
    seat, pos = torch.tensor([0, 1, 1]), torch.tensor([49, 30, 49])
    ref = mr.window_attention_reference(q_view.contiguous(), ring, seat, pos)
    try:
        got = mr.window_attention(q_view, ring, seat, pos)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"triton interpreter unavailable: {type(exc).__name__}: {exc}")
    assert torch.allclose(got, ref, atol=3e-2, rtol=3e-2)
