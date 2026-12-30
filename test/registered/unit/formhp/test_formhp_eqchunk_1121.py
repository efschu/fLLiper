# SPDX-License-Identifier: Apache-2.0
"""formhp-eqchunk-1121: the self-tests of the decode engine compare bytes in pieces, never through one mask as large as the tensor.

``torch.equal`` on a CUDA tensor builds the whole comparison mask first (``eq(a, b).all()``: one bool per element -- one byte per byte of a uint8 view). The
self-test of a sampling key (``formhp_df_full.DfFull.after_load``) compared the logits buffer (128 rows x the vocabulary, bf16 = 62 MiB) and asked the driver
for another 62 MiB no post carries: the CUDA OOM of the boots of 20./21.11. (25-47 MiB free). An OOM is an allocation that did
not go through the distributor -- find it. Here the allocation is removed. Hermetic, CPU only.
"""
import inspect
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt.speculative import formhp_df_full as DF
from flliper.srt.speculative import formhp_segment_graph as SG


def _u8(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (n,), dtype=torch.uint8, generator=g)


@pytest.mark.parametrize("n", [0, 1, 7, 64, 65, 1000, 4096])
@pytest.mark.parametrize("chunk", [1, 7, 64, 1 << 20])
def test_equal_views_are_equal_at_every_size_and_piece(n, chunk):
    x = _u8(n)
    assert SG.bytes_equal_chunked(x, x.clone(), chunk) is True


@pytest.mark.parametrize("pos", [0, 63, 64, 65, 127, 128, 999])
def test_one_differing_byte_anywhere_is_found_also_on_a_piece_border(pos):
    x = _u8(1000)
    y = x.clone()
    y[pos] ^= 1
    assert SG.bytes_equal_chunked(x, y, 64) is False


def test_views_of_different_length_are_not_equal():
    assert SG.bytes_equal_chunked(_u8(100), _u8(101), 64) is False


def test_no_piece_handed_to_torch_equal_is_larger_than_the_chunk(monkeypatch):
    """The point of the change: the mask torch.equal builds is as large as what it is handed."""
    seen = []
    real = torch.equal

    def spy(a, b):
        seen.append(int(a.numel()))
        return real(a, b)

    monkeypatch.setattr(SG.torch, "equal", spy)
    x = _u8(10_000)
    assert SG.bytes_equal_chunked(x, x.clone(), 512) is True
    assert seen and max(seen) <= 512 and sum(seen) == 10_000
    seen.clear()
    monkeypatch.setattr(SG, "EQ_CHUNK_BYTES", 256)                      # the default piece is read at call time
    assert SG.bytes_equal_chunked(x, x.clone()) is True and max(seen) <= 256


def test_the_first_difference_ends_the_compare(monkeypatch):
    n_calls = []
    real = torch.equal
    monkeypatch.setattr(SG.torch, "equal", lambda a, b: (n_calls.append(1), real(a, b))[1])
    x = _u8(10_000)
    y = x.clone()
    y[10] ^= 1
    assert SG.bytes_equal_chunked(x, y, 100) is False and len(n_calls) == 1


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.int64, torch.bool])
def test_the_graph_self_tests_compare_keeps_its_meaning_for_every_dtype_and_shape(dtype):
    a = (torch.arange(6 * 5 * 4) % 2).reshape(6, 5, 4).to(dtype)
    assert SG._bytes_equal(a, a.clone()) is True
    b = a.clone()
    b[5, 4, 3] = (~b[5, 4, 3]) if dtype == torch.bool else b[5, 4, 3] + 1
    assert SG._bytes_equal(a, b) is False
    assert SG._bytes_equal(a, a.reshape(6, 20)) is False                # another shape is another tensor
    assert SG._bytes_equal(a, a.to(torch.float64)) is False             # another dtype too
    t = a.transpose(0, 2)                                               # a non-contiguous view compares by its own element order
    assert SG._bytes_equal(t, t.contiguous()) is True


def test_nan_payloads_compare_by_bytes_not_by_value():
    a = torch.tensor([float("nan"), 1.0])
    assert SG._bytes_equal(a, a.clone()) is True                        # value compare would say NaN != NaN


def test_the_engines_self_test_uses_the_chunked_compare():
    assert DF._eq_chunked is SG.bytes_equal_chunked
    src = inspect.getsource(DF.DfFull.after_load)
    assert "_eq_chunked(_bytes(t), _bytes(s))" in src
    assert "torch.equal(_bytes(" not in src, "the whole-buffer compare is back: 62 MiB unbooked per self-test"
