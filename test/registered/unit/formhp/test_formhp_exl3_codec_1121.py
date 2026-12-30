# SPDX-License-Identifier: Apache-2.0
"""formhp-exl3-1121 (1): the EXL3 trellis codec (flliper.srt.expfmt.exl3_codec) -- the reference every EXL3 kernel is checked against.

(the whole model from the EXL3
checkpoint, no second checkpoint mixed in).

Pinned here (CPU only):
  * the three codebooks: 65536 fp16 values each, the mul1 values are ``(1024 + byte sum of state * 0x83DCD12D) * 0x1eee + 0xc931`` (fp16 constants) in one
    fp16 rounding (ExLlamaV3 ``codebook.cuh``), roughly a unit normal;
  * the state of an element = the 16 bits of the tile's cyclic bit stream ending at bit ``(e + 1) K`` -- against a bit-by-bit walk, K 1..8;
  * the element order inside a tile is a permutation of the 16 x 16 positions (the kernels' fragment order);
  * ``W = diag(suh) . H . T . H . diag(svh)``, H its own inverse; a torch weight is ``W.T``;
  * a rate off the half steps is refused by name (the half steps themselves: test_formhp_exl3_halfrate_1226);
  * on real tensors (when the fixture extracted from the two checkpoints is present): the EXL3 weight equals the unquantised original of
    the same model within the 6-bit quantisation error, and an EXL3 expert equals the NVFP4 expert of the same model within two 4-bit errors.
"""

from __future__ import annotations

import json
import os
import struct

import numpy as np
import pytest

from flliper.srt.expfmt import exl3_codec as C

FIX_EXL3 = os.environ.get("FLLIPER_EXL3_FIXTURE", "/srv/flliper/exl3-src/meta/fix_exl3.bin")
FIX_ORIG = os.environ.get("FLLIPER_EXL3_FIXTURE_ORIG", "/srv/flliper/exl3-src/meta/fix_nvfp4.bin")


def _walk_states(trellis: np.ndarray, k: int) -> np.ndarray:
    """The definition, bit by bit: stream = the uint32 words most significant bit first; state(e) = bits [(e + 1) K - 16, (e + 1) K)."""
    words = trellis.reshape(-1).view(np.uint32)
    bits = []
    for w in words.tolist():
        bits.extend((w >> (31 - i)) & 1 for i in range(32))
    n = len(bits)
    assert n == 256 * k
    out = np.zeros(256, dtype=np.uint16)
    for e in range(256):
        end = (e + 1) * k
        v = 0
        for i in range(end - 16, end):
            v = (v << 1) | bits[i % n]
        out[e] = v
    return out


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5, 6, 7, 8])
def test_the_state_of_an_element_is_the_16_bit_window_ending_at_its_last_bit(k):
    rng = np.random.default_rng(1100 + k)
    tr = rng.integers(-32768, 32768, size=(3, 2, 16 * k), dtype=np.int16)
    got = C.decode_states(tr)
    assert got.shape == (3, 2, 256) and got.dtype == np.uint16
    for i in range(3):
        for j in range(2):
            assert np.array_equal(got[i, j], _walk_states(tr[i, j], k)), (k, i, j)


def test_mul1_is_the_byte_sum_codebook_in_one_fp16_rounding():
    t = C.codebook_table("mul1")
    assert t.dtype == np.float16 and t.shape == (65536,) and not t.flags.writeable
    k_inv = np.array([0x1EEE], dtype=np.uint16).view(np.float16)[0]
    k_bias = np.array([0xC931], dtype=np.uint16).view(np.float16)[0]
    assert float(k_inv) == 0.00676727294921875 and float(k_bias) == -10.3828125      # the kernels' fp16 constants (~ 1 / 147.8, ~ -10.38)
    for s in (0, 1, 2, 255, 256, 4660, 32768, 65535):
        x = (s * 0x83DCD12D) & 0xFFFFFFFF
        bsum = sum((x >> (8 * i)) & 0xFF for i in range(4))
        assert t[s] == np.float16(np.float64(1024 + bsum) * np.float64(k_inv) + np.float64(k_bias)), s
    f = t.astype(np.float64)
    assert abs(f.mean()) < 0.01 and abs(f.std() - 1.0) < 0.01 and -3.6 < f.min() < -3.3 and 3.2 < f.max() < 3.5


@pytest.mark.parametrize("cb", ["3inst", "mcg"])
def test_the_lop3_codebooks_add_the_two_fp16_halves(cb):
    t = C.codebook_table(cb)
    for s in (0, 1, 77, 4660, 65535):
        x = (s * (0xCBAC1FED if cb == "mcg" else 89226354) + (0 if cb == "mcg" else 64248484)) & 0xFFFFFFFF
        x = (x & 0x8FFF8FFF) ^ 0x3B603B60
        lo = np.array([x & 0xFFFF], dtype=np.uint16).view(np.float16)[0]
        hi = np.array([x >> 16], dtype=np.uint16).view(np.float16)[0]
        assert t[s] == np.float16(np.float64(lo) + np.float64(hi)), (cb, s)
    assert np.isfinite(t.astype(np.float64)).all() and 0.5 < t.astype(np.float64).std() < 1.5


def test_codebook_names_and_markers():
    assert C.CODEBOOKS == {"3inst": 0, "mcg": 1, "mul1": 2}
    assert C.codebook_of_markers(["trellis", "suh", "svh", "mul1"]) == "mul1"
    assert C.codebook_of_markers(["trellis", "suh", "svh", "mcg"]) == "mcg"
    assert C.codebook_of_markers(["trellis", "suh", "svh"]) == "3inst"
    with pytest.raises(C.Exl3CodecError):
        C.codebook_of_markers(["mcg", "mul1"])
    with pytest.raises(C.Exl3CodecError):
        C.codebook_table("nope")


def test_the_tile_order_is_a_permutation_in_the_kernels_fragment_order():
    row, col = C.tile_positions()
    assert sorted(zip(row.tolist(), col.tolist())) == [(r, c) for r in range(16) for c in range(16)]
    # lane 0 holds elements 0..7: rows 0, 1, 8, 9 of column 0, then of column 8; lane 4 the same rows of columns 1 and 9
    assert list(zip(row[:8].tolist(), col[:8].tolist())) == [(0, 0), (1, 0), (8, 0), (9, 0), (0, 8), (1, 8), (8, 8), (9, 8)]
    assert list(zip(row[32:36].tolist(), col[32:36].tolist())) == [(0, 1), (1, 1), (8, 1), (9, 1)]
    assert (int(row[8]), int(col[8])) == (2, 0) and (int(row[64]), int(col[64])) == (0, 2)


def test_the_inner_matrix_places_tile_i_j_at_rows_16i_columns_16j():
    rng = np.random.default_rng(7)
    tr = rng.integers(-32768, 32768, size=(4, 3, 64), dtype=np.int16)
    t = C.decode_inner(tr, "mul1")
    assert t.shape == (64, 48) and t.dtype == np.float16
    row, col = C.tile_positions()
    vals = C.codebook_table("mul1")[C.decode_states(tr)]
    for i, j, e in ((0, 0, 0), (1, 2, 17), (3, 1, 255), (2, 0, 100)):
        assert t[16 * i + row[e], 16 * j + col[e]] == vals[i, j, e]


def test_the_weight_is_suh_h_t_h_svh_and_a_torch_weight_is_its_transpose():
    rng = np.random.default_rng(11)
    tr = rng.integers(-32768, 32768, size=(16, 8, 64), dtype=np.int16)        # 256 -> 128, K = 4
    suh = (rng.standard_normal(256) * 0.1).astype(np.float16)
    svh = (rng.standard_normal(128) * 0.1).astype(np.float16)
    h = C.hadamard128()
    assert np.allclose(h @ h, np.eye(128), atol=1e-5) and np.array_equal(h, h.T)
    w = C.reconstruct_weight(tr, suh, svh, "mul1")
    t = C.decode_inner(tr, "mul1").astype(np.float64)
    hk = np.kron(np.eye(2), h.astype(np.float64))
    want = (suh.astype(np.float64)[:, None] * (hk @ t)) @ h.astype(np.float64) * svh.astype(np.float64)[None, :]
    assert w.shape == (256, 128) and w.dtype == np.float32 and np.allclose(w, want, rtol=1e-4, atol=1e-5)
    wt = C.reconstruct_weight(tr, suh, svh, "mul1", torch_layout=True)
    assert wt.shape == (128, 256) and np.array_equal(wt, w.T) and wt.flags.c_contiguous
    x = rng.standard_normal((3, 256)).astype(np.float32)
    assert np.allclose(x @ w, x @ wt.T, rtol=1e-5, atol=1e-6)
    assert C.reconstruct_weight(tr, suh, svh, "mul1", out_rows=100).shape == (256, 100)
    # the rotations are butterflies in a fixed order: a column chunk of the weight is bit-equal to the same columns of the whole
    part = C.reconstruct_weight(tr[:, :8], suh, svh[:128], "mul1")
    wide = np.concatenate([tr, tr[:, ::-1]], axis=1)
    whole = C.reconstruct_weight(wide, suh, np.concatenate([svh, svh[::-1]]), "mul1")
    assert np.array_equal(part, w) and np.array_equal(whole[:, :128], w)
    x1 = np.random.default_rng(2).standard_normal((256, 128)).astype(np.float32)
    assert np.allclose(C.rotate_rows(x1), hk.astype(np.float32) @ x1, rtol=1e-4, atol=1e-5)
    assert np.allclose(C.rotate_cols(x1), x1 @ h, rtol=1e-4, atol=1e-5)


def test_geometry_and_bytes_of_the_models_expert():
    assert C.linear_geometry((160, 40, 64)) == (2560, 640, 4) and C.linear_geometry((40, 160, 64)) == (640, 2560, 4)
    assert C.linear_geometry((160, 640, 96)) == (2560, 10240, 6)
    one = C.linear_bytes(2560, 640, 4)
    assert one == 819200 + 5120 + 1280 == 825600 and 3 * one == 2476800             # one expert of the 4.05 bpw checkpoint (K = 4)
    assert C.linear_bytes(640, 2560, 4) == one


def test_a_rate_off_the_half_steps_is_refused_by_name():
    tr = np.zeros((2, 2, 60), dtype=np.int16)                                        # 3.75 bits
    for fn in (C.bits_of_trellis, C.decode_states):
        with pytest.raises(C.Exl3CodecError, match="a bit rate of 3.75"):
            fn(tr)
    with pytest.raises(C.Exl3CodecError, match="a bit rate of 3.75"):
        C.linear_geometry((2, 2, 60))
    with pytest.raises(C.Exl3CodecError, match="int16"):
        C.decode_states(np.zeros((1, 1, 64), dtype=np.int32))
    with pytest.raises(C.Exl3CodecError, match="suh"):
        C.reconstruct_weight(np.zeros((8, 8, 64), dtype=np.int16), np.zeros(5, np.float16), np.zeros(128, np.float16), "mul1")


# ---- real tensors of the two checkpoints (extracted; skipped where the fixture is absent) ----------------------------

def _load(path):
    raw = open(path, "rb").read()
    n = struct.unpack("<Q", raw[:8])[0]
    head, base = json.loads(raw[8:8 + n]), 8 + n
    dt = {"I16": np.int16, "F16": np.float16, "I32": np.int32, "U8": np.uint8, "F32": np.float32, "BF16": np.uint16, "F8_E4M3": np.uint8}
    out = {}
    for k, v in head.items():
        a = np.frombuffer(raw, dtype=dt[v["dtype"]], count=int(np.prod(v["shape"])) if v["shape"] else 1, offset=base + v["off"])
        a = a.reshape(v["shape"])
        out[k] = (a.astype(np.uint32) << 16).view(np.float32) if v["dtype"] == "BF16" else a
    return out


def _cos(a, b):
    a, b = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


needs_fixture = pytest.mark.skipif(not (os.path.exists(FIX_EXL3) and os.path.exists(FIX_ORIG)), reason="no extracted checkpoint tensors")
P = "model.language_model.layers."


@needs_fixture
@pytest.mark.parametrize("base", ["0.linear_attn.in_proj_z", "0.mlp.shared_expert.gate_proj", "0.mlp.shared_expert.down_proj",
                                  "3.self_attn.k_proj"])
def test_real_dense_linears_equal_the_unquantised_original_within_the_6_bit_error(base):
    e, o = _load(FIX_EXL3), _load(FIX_ORIG)
    assert int(e[P + base + ".mul1"].size) == 1
    w = C.reconstruct_weight(e[P + base + ".trellis"], e[P + base + ".suh"], e[P + base + ".svh"], "mul1", torch_layout=True)
    ref = o[P + base + ".weight"]
    assert C.bits_of_trellis(e[P + base + ".trellis"]) == 6 and w.shape == ref.shape
    assert _cos(w, ref) > 0.9995 and np.linalg.norm(w - ref) / np.linalg.norm(ref) < 0.03


@needs_fixture
@pytest.mark.parametrize("base", ["0.mlp.experts.0", "20.mlp.experts.100"])
def test_real_experts_equal_the_nvfp4_experts_of_the_same_model_within_two_4_bit_errors(base):
    import torch

    from flliper.srt.layers.moe.formhp_cpu_nvfp4 import dequant_modelopt_float64

    e, o = _load(FIX_EXL3), _load(FIX_ORIG)
    for proj, shape in (("gate_proj", (640, 2560)), ("up_proj", (640, 2560)), ("down_proj", (2560, 640))):
        b = P + base + "." + proj
        w = C.reconstruct_weight(e[b + ".trellis"], e[b + ".suh"], e[b + ".svh"], "mul1", torch_layout=True)
        ref = dequant_modelopt_float64(torch.from_numpy(o[b + ".weight"].copy()),
                                       torch.from_numpy(o[b + ".weight_scale"].copy()).view(torch.float8_e4m3fn),
                                       torch.tensor(float(o[b + ".weight_scale_2"].ravel()[0]))).numpy()
        assert C.bits_of_trellis(e[b + ".trellis"]) == 4 and w.shape == shape == ref.shape
        assert _cos(w, ref) > 0.99, (b, _cos(w, ref))
