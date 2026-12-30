# SPDX-License-Identifier: Apache-2.0
"""(398) the image part's weight reader reads ahead of the copy (multimodal_gen/runtime/loader/direct_safetensors.py).

Measured 30.11.: both NVMe pools give 3.1-3.3 GB/s, the one-buffer loop loaded Qwen-Image 2.1 at 1.9 GB/s (read, THEN copy, per chunk). The
reader thread must change nothing about WHAT arrives: same names, same order, same bytes, the filter applied before a byte is read, a short
file refused by name, and no thread left behind -- with 0 buffers ahead it is the old loop."""

import importlib.util
import json
import pathlib
import struct
import threading

import pytest
import torch

# the file alone: the package's __init__ pulls the whole image pipeline (imageio, diffusers), the reader needs torch and the standard library
_FILE = pathlib.Path(__file__).resolve().parents[4] / "python/flliper/multimodal_gen/runtime/loader/direct_safetensors.py"
_spec = importlib.util.spec_from_file_location("direct_safetensors_under_test", _FILE)
DS = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(DS)

CHUNK = 8192
_NAMES = {torch.float32: "F32", torch.int8: "I8", torch.bfloat16: "BF16", torch.int64: "I64", torch.uint8: "U8", torch.bool: "BOOL"}


def _write(path, tensors, pad=0, cut=0, dtype_name=None):
    """A safetensors file by hand: header + data in the given order; ``pad`` bytes of header padding shift the data off the block grid."""
    table, blob = {}, b""
    for name, t in tensors.items():
        raw = t.contiguous().view(torch.uint8).numpy().tobytes() if t.numel() else b""
        table[name] = {"dtype": (dtype_name or {}).get(name, _NAMES[t.dtype]), "shape": list(t.shape), "data_offsets": [len(blob), len(blob) + len(raw)]}
        blob += raw
    head = json.dumps({"__metadata__": {"k": "v"}, **table}).encode() + b" " * pad
    data = struct.pack("<Q", len(head)) + head + blob
    with open(path, "wb") as f:
        f.write(data[: len(data) - cut] if cut else data)
    return str(path)


def _tensors(seed=0):
    g = torch.Generator().manual_seed(seed)
    return {
        "a.weight": torch.randn(37, 11, generator=g),                                  # small, off the grid
        "b.big": torch.randint(-128, 127, (3 * CHUNK + 123,), generator=g, dtype=torch.int8),  # several chunks, an odd tail
        "c.empty": torch.zeros(0, 4),
        "d.exact": torch.randint(0, 255, (CHUNK,), generator=g, dtype=torch.uint8),    # exactly one chunk
        "e.bf16": torch.randn(513, 3, generator=g).to(torch.bfloat16),
        "f.i64": torch.arange(1000, dtype=torch.int64),
        "g.flag": torch.tensor([True, False, True]),
    }


def _readers():
    return [t for t in threading.enumerate() if t.name == "image-weights-reader" and t.is_alive()]


def _same(got, want):
    assert [n for n, _ in got] == list(want)
    for n, t in got:
        assert t.dtype == want[n].dtype and tuple(t.shape) == tuple(want[n].shape), n
        assert torch.equal(t, want[n]), n


@pytest.mark.parametrize("ahead", [0, 1, 3])
@pytest.mark.parametrize("pad", [0, 1, 777])
def test_398_same_tensors_with_and_without_the_reader_thread(tmp_path, ahead, pad):
    want = _tensors()
    path = _write(tmp_path / "w.safetensors", want, pad=pad)
    got = list(DS.direct_safetensors_iterator([path], "cpu", chunk_bytes=CHUNK, read_ahead=ahead))
    _same(got, want)
    assert DS.LAST["bytes"] == sum(t.numel() * t.element_size() for t in want.values()) and DS.LAST["read_ahead"] == ahead
    assert not _readers()


@pytest.mark.parametrize("ahead", [0, 3])
def test_398_the_filter_is_applied_before_the_read_and_files_follow_each_other(tmp_path, ahead):
    one, two = _tensors(1), {"z." + k: v for k, v in _tensors(2).items()}
    p1, p2 = _write(tmp_path / "1.safetensors", one, pad=5), _write(tmp_path / "2.safetensors", two)
    seen = []

    def keep(name):
        seen.append(name)
        return "big" not in name

    got = list(DS.direct_safetensors_iterator([p1, p2], "cpu", key_filter=keep, chunk_bytes=CHUNK, read_ahead=ahead))
    want = {k: v for k, v in {**one, **two}.items() if "big" not in k}
    _same(got, want)
    assert sorted(seen) == sorted({**one, **two})                       # every name asked once, none read twice
    assert DS.LAST["bytes"] == sum(t.numel() * t.element_size() for t in want.values())


@pytest.mark.parametrize("ahead", [0, 3])
def test_398_a_file_that_ends_inside_a_tensor_is_refused_by_name(tmp_path, ahead):
    path = _write(tmp_path / "cut.safetensors", _tensors(), cut=5000)
    with pytest.raises(OSError, match="short read"):
        list(DS.direct_safetensors_iterator([path], "cpu", chunk_bytes=CHUNK, read_ahead=ahead))
    assert not _readers()


def test_398_an_unknown_dtype_is_refused_before_a_byte_is_read(tmp_path):
    path = _write(tmp_path / "odd.safetensors", {"x": torch.zeros(4)}, dtype_name={"x": "C64"})
    with pytest.raises(ValueError, match="unsupported dtype"):
        next(DS.direct_safetensors_iterator([path], "cpu", chunk_bytes=CHUNK))


def test_398_closing_the_iterator_early_ends_the_reader(tmp_path):
    path = _write(tmp_path / "w.safetensors", _tensors())
    it = DS.direct_safetensors_iterator([path], "cpu", chunk_bytes=CHUNK, read_ahead=3)
    name, _t = next(it)
    assert name == "a.weight" and len(_readers()) == 1                  # the reader runs ahead while the caller holds the first tensor
    it.close()
    assert not _readers()


def test_398_a_missing_second_file_reaches_the_caller(tmp_path):
    path = _write(tmp_path / "w.safetensors", {"x": torch.ones(3)})
    with pytest.raises(OSError):
        list(DS.direct_safetensors_iterator([path, str(tmp_path / "none.safetensors")], "cpu", chunk_bytes=CHUNK, read_ahead=3))
    assert not _readers()


def test_398_the_switch_defaults_on_and_zero_is_the_old_loop(tmp_path, monkeypatch):
    monkeypatch.delenv(DS.READ_AHEAD_ENV, raising=False)
    assert DS.read_ahead_buffers() == 3
    monkeypatch.setenv(DS.READ_AHEAD_ENV, "nonsense")
    assert DS.read_ahead_buffers() == 3
    monkeypatch.setenv(DS.READ_AHEAD_ENV, "0")
    assert DS.read_ahead_buffers() == 0
    path = _write(tmp_path / "w.safetensors", _tensors())
    it = DS.direct_safetensors_iterator([path], "cpu", chunk_bytes=CHUNK)
    next(it)
    assert not _readers()                                               # 0 = no thread at all
    _same([("a.weight", _tensors()["a.weight"])] + list(it), _tensors())


def test_398_the_pieces_cover_a_tensor_once_on_the_block_grid():
    for begin, size in ((0, 0), (1, 1), (4095, 2), (4096, CHUNK), (123, 3 * CHUNK + 17), (CHUNK - 1, CHUNK + 1)):
        done = 0
        for aligned, want, skip, take in DS._pieces(begin, size, CHUNK):
            assert aligned % 4096 == 0 and want % 4096 == 0 and 0 < want <= CHUNK and take > 0
            assert aligned + skip == begin + done and skip + take <= want
            done += take
        assert done == size
