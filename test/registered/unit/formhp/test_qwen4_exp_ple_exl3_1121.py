# SPDX-License-Identifier: Apache-2.0
"""formhp-exl3-1121 (ple 1): the PLE n-gram table of an EXL3 checkpoint (flliper.srt.models.qwen4_exp_ple_exl3).


Pinned here (CPU only):
  * the header parser finds rows / words / K / the data offset and the side tensors without reading the table; a foreign format, version,
    codebook or a row width that does not hold the values is refused by name;
  * a row decodes to ``mul1[state] * scale + head_bias[head]`` -- against an independent bit-by-bit walk of the documented row format, for
    rows of every hash head including the heads' first and last rows; ids outside the vocabulary range give zero rows;
  * the device decode (plain torch ops; here on CPU tensors) equals the CPU reference bit for bit, pads a short id list, and refuses a call
    without ids;
  * the byte view the row movers take is one shard of 61 bf16 bit patterns per row at the tensor's file offset;
  * real rows of the 4.05 bpw checkpoint (when the extracted sample is present): the decode equals the FP8 table of the NVFP4 checkpoint of
    the same model within the 6-bit error (cosine > 0.999), for heads 0, 4, 9 and the all-zero last row.
"""

from __future__ import annotations

import json
import os
import struct

import numpy as np
import pytest
import torch
from safetensors.numpy import save_file

from flliper.srt.expfmt import exl3_codec as C
from flliper.srt.models import qwen4_exp_ple_exl3 as P

K, DIM, HEADS = 6, 160, 4
VOCAB = [11, 13, 7, 9]                                      # rows per hash head
OFFS = [0, 11, 24, 31]
ROWS = sum(VOCAB)
PREFIX = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
SAMPLE = os.environ.get("FLLIPER_EXL3_NGRAM_SAMPLE", "/srv/flliper/exl3-src/meta/ngram_rows.bin")


def _pack(states: np.ndarray, scales: np.ndarray, k: int = K) -> np.ndarray:
    """The documented row: word 0 = the fp16 scale's bits; then the ring stream, bits [i K, (i + 1) K) = the low K bits of state i."""
    n, dim = states.shape
    bits = ((states[:, :, None] >> np.arange(k)) & 1).reshape(n, dim * k // 16, 16)
    words = (bits << np.arange(16)).sum(-1).astype(np.uint16)
    return np.concatenate([scales.astype(np.float16).view(np.uint16).reshape(n, 1), words], 1).view(np.int16)


def _states(rng, n, dim=DIM, k=K):
    """Consistent ring states: state i = symbols i, i - 1, i - 2 (cyclic), K bits each from bit 0 up, cut to 16 bits."""
    sym = rng.integers(0, 1 << k, (n, dim), dtype=np.int64)
    st = np.zeros_like(sym)
    for j in range((15 + k) // k):
        st |= np.roll(sym, j, axis=1) << (j * k)
    return st & 0xFFFF


def _walk(row: np.ndarray, i: int, head_bias: np.ndarray, offs, k: int = K, dim: int = DIM) -> np.ndarray:
    """One row, bit by bit, straight from the format text."""
    scale = float(row[:1].view(np.float16)[0])
    stream = []
    for w in row[1:].view(np.uint16).tolist():
        stream.extend((w >> b) & 1 for b in range(16))
    sym = [sum(stream[p * k + b] << b for b in range(k)) for p in range(dim)]
    out = np.zeros(dim)
    head = max(h for h, o in enumerate(offs) if i >= o)
    tab = C.codebook_table("mul1")
    for p in range(dim):
        state = 0
        for j in range((15 + k) // k):
            state |= sym[(p - j) % dim] << (j * k)
        out[p] = np.float32(tab[state & 0xFFFF]) * np.float32(scale) + np.float32(head_bias[head, p])
    return out.astype(np.float32)


def _table(root, seed=1, meta=None, words=None):
    rng = np.random.default_rng(seed)
    tr = _pack(_states(rng, ROWS), (rng.random(ROWS) * 0.02 + 0.001))
    tr[-1] = 0                                                           # the padding row of the real table
    if words is not None:
        tr = np.ascontiguousarray(tr[:, :words])
    hb = (rng.standard_normal((HEADS, DIM)) * 0.001).astype(np.float16)
    t = {PREFIX + ".trellis": tr, PREFIX + ".head_bias": hb, PREFIX + ".head_offsets": np.array(OFFS, np.int64),
         PREFIX + ".head_vocab_sizes": np.array(VOCAB, np.int64), PREFIX + ".layer_multipliers": np.array([3, 5, 7], np.int64)}
    m = {"format": "exl3_ngram_trellis", "version": "1", "K": str(K), "codebook": "mul1", "row_dim": str(DIM), "rows": str(ROWS)}
    m.update(meta or {})
    os.makedirs(root, exist_ok=True)
    path = os.path.join(root, P.PLE_EXL3_FILE)
    save_file(t, path, metadata=m)
    return path, tr, hb


def test_the_header_names_the_table_without_reading_it(tmp_path):
    path, tr, hb = _table(str(tmp_path))
    loc = P.locate(path)
    assert (loc["prefix"], loc["rows"], loc["words"], loc["K"], loc["dim"]) == (PREFIX, ROWS, 61, K, DIM)
    with open(path, "rb") as fh:
        fh.seek(loc["data_offset"])
        assert fh.read(122) == tr[0].tobytes()
    assert loc["n_bytes"] == ROWS * 122 and P.encode_marker(loc).tolist() == [1, K, DIM, ROWS] and P.table_path(str(tmp_path)) == path
    t = P.Exl3MappedPleTable(path, total_rows=ROWS, embedding_dim=DIM)
    assert (t.row_bytes, t.kernel_row_elems, t.total_rows, t.shard_rows, t.embedding_dim, t.out_dtype) == (122, 61, ROWS, ROWS, DIM, torch.bfloat16)
    assert t.head_offsets.tolist() == OFFS and t.head_vocab_sizes.tolist() == VOCAB and t.layer_multipliers.tolist() == [3, 5, 7]
    assert np.array_equal(t.head_bias.numpy(), hb) and t.is_gguf and t.wants_ids and t.padded_rows(5) == 5 and t.padded_rows(0) == 1
    assert np.array_equal(t.read_rows([3, ROWS - 2]), tr[[3, ROWS - 2]].view(np.uint8).reshape(2, 122))
    with pytest.raises(IndexError):
        t.read_rows([ROWS])
    with pytest.raises(P.Exl3PleError, match="rows, the embedding expects"):
        P.Exl3MappedPleTable(path, total_rows=ROWS + 1)
    with pytest.raises(P.Exl3PleError, match="values per row"):
        P.Exl3MappedPleTable(path, embedding_dim=128)
    t.close()


@pytest.mark.parametrize("meta, words, text", [({"format": "other"}, None, "format"), ({"version": "2"}, None, "version"),
                                               ({"codebook": "mcg"}, None, "mul1"), ({"K": "4"}, None, "do not hold"),
                                               ({}, 60, "do not hold"), ({"rows": "5"}, None, "metadata says")])
def test_a_table_this_module_does_not_serve_is_refused_by_name(tmp_path, meta, words, text):
    path, _tr, _hb = _table(str(tmp_path), meta=meta, words=words)
    with pytest.raises(P.Exl3PleError, match=text):
        P.locate(path)
    with pytest.raises(P.Exl3PleError, match="cannot be opened"):
        P.locate(str(tmp_path / "nope.safetensors"))


def test_a_row_is_codebook_times_scale_plus_its_heads_bias(tmp_path):
    path, tr, hb = _table(str(tmp_path))
    t = P.Exl3MappedPleTable(path)
    ids = [0, 10, 11, 23, 24, 30, 31, ROWS - 2, 5, 17]                    # every head, the heads' first and last rows
    got = t.lookup_cpu(ids)
    assert got.dtype == torch.bfloat16 and tuple(got.shape) == (len(ids), DIM)
    for n, i in enumerate(ids):
        want = torch.from_numpy(_walk(tr[i], i, hb, OFFS)).to(torch.float16).to(torch.bfloat16)       # ExLlamaV3's rows are fp16; bf16 = that, cast
        assert torch.equal(got[n].view(torch.int16), want.view(torch.int16)), i
    last = t.lookup_cpu([ROWS - 1])                                       # zero bytes: scale 0 -> the head's bias alone
    assert torch.equal(last[0].view(torch.int16), torch.from_numpy(hb[3]).to(torch.float16).to(torch.bfloat16).view(torch.int16))
    part = t.lookup_cpu([2, 12, 26], vocab_start=11, vocab_end=24)        # the gather kernel's rule: outside the range -> a zero row
    assert torch.count_nonzero(part[0]) == 0 and torch.count_nonzero(part[2]) == 0 and torch.equal(part[1], t.lookup_cpu([12])[0])
    t.close()


def test_the_device_decode_equals_the_reference_and_needs_the_ids(tmp_path):
    path, tr, _hb = _table(str(tmp_path))
    t = P.Exl3MappedPleTable(path)
    ids = torch.tensor([30, 0, 12, 31, 24, 7], dtype=torch.int64)
    raw = torch.from_numpy(np.ascontiguousarray(tr[ids.numpy()])).view(torch.uint8).reshape(6, 122)
    dev = t.dequantize_device(raw, 6, ids)
    assert dev.dtype == torch.bfloat16 and torch.equal(dev.view(torch.int16), t.lookup_cpu(ids).view(torch.int16))
    padded = torch.zeros((8, 122), dtype=torch.uint8)                      # the gather's buffer: m >= n, the tail zero bytes
    padded[:6] = raw
    assert torch.equal(t.dequantize_device(padded, 8, ids)[:6], dev)
    assert torch.equal(t.dequantize_device(raw, 6, ids.to(torch.int32).reshape(2, 3)), dev)
    with pytest.raises(P.Exl3PleError, match="needs the row ids"):
        t.dequantize_device(raw, 6)
    with pytest.raises(P.Exl3PleError, match="expected uint8"):
        t.dequantize_device(raw.view(torch.int16), 6, ids)
    c = t.consts_on(torch.device("cpu"))
    assert c is t.consts_on(torch.device("cpu")) and set(c) == {"i0", "i1", "sh", "sh32", "codebook", "head_bias", "head_offsets"}
    t.close()


def _decode_one_step_int64(raw, ids, k, dim, codebook, head_bias, head_offsets):
    """The decode as it stood up to X3A19: ALL rows in one step on int64 windows (the reference of the stepwise 32-bit decode)."""
    n = int(raw.shape[0])
    w = raw.reshape(n, -1).contiguous().view(torch.int16)
    ix = P._indices(k, dim, w.device)
    scale = w[:, 0].contiguous().view(torch.float16).to(torch.float32)
    stream = w[:, 1:].to(torch.int64) & 0xFFFF
    window = stream.index_select(1, ix["i0"]) | (stream.index_select(1, ix["i1"]) << 16)
    sym = (window >> ix["sh"]) & ((1 << k) - 1)
    states = sym
    for j in range(1, (15 + k) // k):
        states = states | (torch.roll(sym, j, dims=1) << (j * k))
    states = states & 0xFFFF
    vals = codebook.index_select(0, states.reshape(-1)).reshape(n, dim).to(torch.float32) * scale.unsqueeze(1)
    head = (torch.bucketize(ids.reshape(-1).to(torch.int64), head_offsets, right=True) - 1).clamp_(0, int(head_offsets.numel()) - 1)
    return vals + head_bias.index_select(0, head).to(torch.float32)


def test_the_decode_runs_in_bounded_steps_and_gives_the_one_step_numbers_bit_for_bit(tmp_path):
    """FINDING boot X3A19 (21.11.): ``torch.OutOfMemoryError: Tried to allocate 274.00 MiB`` in ``decode_rows`` on the 5090 --
    a 13 952-token prefill chunk gathers 223 232 rows and the decode ran them in ONE step on int64 windows (272 MiB an intermediate,
    several alive, nothing of it booked). Now ``DECODE_STEP_ROWS`` rows a step on 32-bit windows: the same bits, a bounded transient,
    and that bound is a plan post of the host."""
    from flliper.srt.expfmt.kernel_impl import exl3_cuda as XC

    path, tr, _hb = _table(str(tmp_path))
    t = P.Exl3MappedPleTable(path)
    rng = np.random.default_rng(7)
    ids = torch.from_numpy(rng.integers(0, ROWS, size=4099).astype(np.int64))            # every head, rows repeated, not a multiple of a step
    raw = torch.from_numpy(np.ascontiguousarray(tr[ids.numpy()])).view(torch.uint8).reshape(-1, t.row_bytes)
    # every bit of a word matters: also rows of all ones / the sign bit set in every word (the 32-bit window's top bit)
    raw[5, 2:] = 0xFF
    raw[6, 2:] = 0x80
    c = t.consts_on(torch.device("cpu"))
    want = _decode_one_step_int64(raw, ids, t.K, t.embedding_dim, c["codebook"], c["head_bias"], c["head_offsets"])
    for step in (1, 7, 64, 4099, 8192):
        got = P.decode_rows(raw, ids, t.K, t.embedding_dim, c["codebook"], c["head_bias"], c["head_offsets"], c, step=step)
        assert got.dtype == torch.float32 and torch.equal(got.view(torch.int32), want.view(torch.int32)), step
    bf = P.decode_rows(raw, ids, t.K, t.embedding_dim, c["codebook"], c["head_bias"], c["head_offsets"], c, out_dtype=torch.bfloat16, step=64)
    assert bf.dtype == torch.bfloat16 and torch.equal(bf.view(torch.int16), want.to(torch.float16).to(torch.bfloat16).view(torch.int16))
    h16 = P.decode_rows(raw, ids, t.K, t.embedding_dim, c["codebook"], c["head_bias"], c["head_offsets"], c, out_dtype=torch.float16, step=64)
    assert h16.dtype == torch.float16 and torch.equal(h16.view(torch.int16), want.to(torch.float16).view(torch.int16))
    assert torch.equal(t.dequantize_device(raw, 4099, ids).view(torch.int16), bf.view(torch.int16))
    no_idx = P.decode_rows(raw[:9], ids[:9], t.K, t.embedding_dim, c["codebook"], c["head_bias"], c["head_offsets"])      # tables built inline
    assert torch.equal(no_idx, want[:9]) and tuple(P.decode_rows(raw[:0], ids[:0], t.K, t.embedding_dim, c["codebook"], c["head_bias"],
                                                               c["head_offsets"]).shape) == (0, t.embedding_dim)
    # straight into the caller's rows, a row not kept = +0.0 (the gather kernel's rule), a kept row untouched
    keep = torch.ones(4099, dtype=torch.bool)
    keep[::3] = False
    into = torch.full((4099, t.embedding_dim), 7.0, dtype=torch.bfloat16)
    assert t.dequantize_device(raw, 4099, ids, out=into, keep=keep) is into
    assert torch.equal(into[keep].view(torch.int16), bf[keep].view(torch.int16))
    assert int(torch.count_nonzero(into[~keep].view(torch.int16))) == 0, "a dropped row is +0.0 in every bit (not -0.0)"
    short = torch.empty((100, t.embedding_dim), dtype=torch.bfloat16)                  # the gather's buffer may be longer than the rows wanted
    t.dequantize_device(raw, 4099, ids, out=short)
    assert torch.equal(short.view(torch.int16), bf[:100].view(torch.int16))
    with pytest.raises(P.Exl3PleError, match="decode into"):
        t.dequantize_device(raw[:50], 50, ids, out=short)
    with pytest.raises(P.Exl3PleError, match="result rows"):
        P.decode_rows(raw, ids, t.K, t.embedding_dim, c["codebook"], c["head_bias"], c["head_offsets"], c, out=short)
    # the step's bound at the REAL table's width (K 6, 160 values = 60 words a row): what the plan books
    peak = P.step_peak_bytes(6, 160)
    assert P.DECODE_STEP_ROWS == 8192 and peak == 8192 * (4 * 60 + 3 * 4 * 160) == 17694720
    assert peak * 1.25 / 2 ** 20 <= XC.PLAN_PLE_DECODE_MIB <= 32, "the bound in the allocator's 2-MiB blocks, and no more than that"
    assert XC.host_work_buffers_plan_mib() >= XC.PLAN_PLE_DECODE_MIB
    t.close()


def test_the_row_movers_get_one_shard_of_61_bit_patterns_per_row(tmp_path):
    from flliper.srt.models.qwen4_exp_ple_table import CheckpointMappedPleTable

    path, tr, _hb = _table(str(tmp_path))
    t = P.Exl3MappedPleTable(path)
    rows = t.byte_rows_table()
    assert isinstance(rows, CheckpointMappedPleTable)
    assert (rows.embedding_dim, rows.dtype, rows.total_rows, rows.shard_rows) == (61, torch.bfloat16, ROWS, ROWS)
    assert rows.shard_files == (path,) and rows.shard_offsets == (t.data_offset,) and rows.bases == t.bases
    with open(path, "rb") as fh:                                          # what a pread mover reads for row 9
        raw = os.pread(fh.fileno(), 122, rows.shard_offsets[0] + 9 * 122)
    assert raw == tr[9].tobytes() and t.row_ptr(9) == t.base + 9 * 122
    t.close()


@pytest.mark.skipif(not os.path.exists(SAMPLE), reason="no extracted sample of the real table")
def test_real_rows_equal_the_fp8_table_of_the_same_model_within_the_6_bit_error():
    raw = open(SAMPLE, "rb").read()
    n = struct.unpack("<Q", raw[:8])[0]
    h, p = json.loads(raw[8:8 + n]), 8 + n

    def take(nb, dt):
        nonlocal p
        a = np.frombuffer(raw, dtype=dt, count=nb // np.dtype(dt).itemsize, offset=p)
        p += nb
        return a

    hb = take(h["head_bias"], np.float16).reshape(16, 160)
    ho = take(h["head_offsets"], np.int64)
    take(h["head_vocab_sizes"], np.int64)
    take(h["layer_multipliers"], np.int64)
    ids = [0, 1, 12345, 12500067, 100000000, 200000003, 320001535]
    rows = np.stack([take(h["row_bytes"], np.int16) for _ in ids])
    ws = float((take(h["ws"], np.uint16).astype(np.uint32) << 16).view(np.float32)[0])
    fp8 = [torch.from_numpy(take(160, np.uint8).copy()).view(torch.float8_e4m3fn).float().numpy().astype(np.float64) * ws for _ in ids]
    assert h["meta"]["format"] == "exl3_ngram_trellis" and int(h["meta"]["K"]) == 6
    dec = P.decode_rows(torch.from_numpy(rows.copy()), torch.tensor(ids), 6, 160, torch.from_numpy(C.codebook_table("mul1").copy()),
                        torch.from_numpy(hb.copy()), torch.from_numpy(ho.copy())).double().numpy()
    for i, d, f in zip(ids[:-1], dec[:-1], fp8[:-1]):
        cos = float(d @ f / (np.linalg.norm(d) * np.linalg.norm(f)))
        assert cos > 0.999 and abs(np.linalg.norm(d) / np.linalg.norm(f) - 1.0) < 0.03, (i, cos)
    assert np.abs(fp8[-1]).max() == 0.0 and np.abs(dec[-1]).max() < 0.01           # the padding row: zero bytes, the head's bias alone


# ---- the table in the embedding (formhp-exl3-1121 ple 2) ------------------------------------------------------------------------------
SPARSE = os.environ.get("FLLIPER_EXL3_SPARSE_CKPT", "/models/sparse/Qwen3.8-Flash-Next-exl3-4.05bpw")


def _fake_embedding(rows, dim=DIM):
    import types

    from flliper.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod
    from flliper.srt.layers.vocab_parallel_embedding import VocabParallelEmbeddingShardIndices
    from flliper.srt.utils import set_weight_attrs
    from torch import nn

    weight = nn.Parameter(torch.empty((rows, dim), dtype=torch.bfloat16), requires_grad=False)
    set_weight_attrs(weight, {"input_dim": 1, "output_dim": 0, "weight_loader": lambda *a, **k: None})
    si = VocabParallelEmbeddingShardIndices(
        padded_org_vocab_start_index=0, padded_org_vocab_end_index=rows, padded_added_vocab_start_index=rows, padded_added_vocab_end_index=rows,
        org_vocab_start_index=0, org_vocab_end_index=rows, added_vocab_start_index=rows, added_vocab_end_index=rows)
    return types.SimpleNamespace(
        weight=weight, quant_config=None, enable_tp=True, use_attn_tp_group=False, tp_size=1, num_embeddings=rows, org_vocab_size=rows,
        padding_size=1, num_added_embeddings=0, use_presharded_weights=False, org_vocab_size_padded=rows, num_embeddings_padded=rows,
        shard_indices=si, embedding_dim=dim, weight_scale=torch.ones(1, dtype=torch.bfloat16), quant_method=UnquantizedEmbeddingMethod(),
        num_embeddings_per_partition=rows, num_org_embeddings_per_partition=rows, num_added_embeddings_per_partition=0)


def test_the_embedding_adopts_the_table_and_gathers_through_the_pread_mover(tmp_path, monkeypatch):
    """The embedding takes the EXL3 table through the SAME door as the GGUF table: the movers are built over its byte view, a gather moves
    122-byte rows and decodes them with the row ids -- equal to the CPU reference, out-of-range ids zero rows."""
    from unittest import mock

    from flliper.srt.environ import envs
    from flliper.srt.models import qwen4_exp
    from flliper.srt.models import qwen4_exp_ple_table as pt

    path, _tr, _hb = _table(str(tmp_path))
    table = P.Exl3MappedPleTable(path)
    monkeypatch.setenv("FLLIPER_QWEN4_PLE_CKPT_GATHER", "pread")
    monkeypatch.setenv("FLLIPER_QWEN4_PLE_PREFETCH_MIN_ROWS", "1")
    emb = qwen4_exp.Qwen4ExpPinnedHostEmbedding(_fake_embedding(ROWS), backend="checkpoint")
    with envs.FLLIPER_QWEN4_PLE_DECODE_PREAD.override(False):
        emb.attach_gguf_table(table)
    assert emb._gguf_table is table and isinstance(emb._ckpt_table, pt.CheckpointMappedPleTable)
    assert emb._ckpt_table.row_bytes == 122 and emb._ckpt_table.shard_files == (path,) and emb._ckpt_pread is not None
    ids = torch.tensor([[0, 17, 30, 31], [-4, 12, 12, ROWS + 5]])
    with mock.patch.object(qwen4_exp, "_gather_ple_embedding_from_shards_kernel", None):          # the HMM kernel must not be reached
        got = emb.gather(ids)
    assert got.shape == (2, 4, DIM) and got.dtype == torch.bfloat16
    want = table.lookup_cpu(ids.reshape(-1).numpy(), 0, ROWS)
    assert torch.equal(got.view(-1, DIM).view(torch.int16), want.view(torch.int16))
    assert torch.count_nonzero(got[1, 0]) == 0 and torch.count_nonzero(got[1, 3]) == 0 and emb._ckpt_pread.stats["zero_rows"] == 2
    with pytest.raises(ValueError, match="rows"):
        qwen4_exp.Qwen4ExpPinnedHostEmbedding(_fake_embedding(ROWS + 1), backend="checkpoint").attach_gguf_table(table)
    table.close()


def test_the_marker_names_and_the_dense_caches_names_are_one_convention():
    from flliper.srt.model_loader import exl3_dense as D

    assert D.NGRAM_MARKER_LEAF == P.PLE_EXL3_MARKER_LEAF == "exl3_table" and D.NGRAM_FILE == P.PLE_EXL3_FILE


@pytest.mark.skipif(not os.path.exists(os.path.join(SPARSE, P.PLE_EXL3_FILE)), reason="no header-only copy of the checkpoint")
def test_the_real_table_opens_in_its_real_size_and_serves_the_sampled_rows():
    t = P.Exl3MappedPleTable(P.table_path(SPARSE))
    try:
        assert (t.total_rows, t.row_bytes, t.embedding_dim, t.K) == (320001536, 122, 160, 6)
        assert t.head_offsets.tolist()[:3] == [0, 20000003, 40000026] and int(t.head_offsets.numel()) == 16
        assert t.byte_rows_table().shard_offsets == (t.data_offset,)
        rows = t.lookup_cpu([0, 12345, 200000003]).float()
        assert torch.isfinite(rows).all() and all(0.05 < float(r.norm()) < 0.3 for r in rows)      # the sampled rows carry their real bytes
    finally:
        t.close()


class _NgramKernel:
    """``exllamav3_ext.ngram_dequant`` as its source reads (ngram.cu): per row the ring's bits, the mul1 value rounded to fp16, times
    the fp16 scale, plus the head's bias, rounded to fp16 -- with the argument checks of the binding."""

    def __init__(self):
        self.calls = []

    def ngram_dequant(self, packed, K, heads, aux, out, rotate):
        assert packed.dtype == torch.int16 and packed.is_contiguous() and out.dtype == torch.float16 and out.is_contiguous() and rotate is False
        U, words, dim = int(packed.shape[0]), int(packed.shape[1]), int(out.shape[1])
        assert words == 1 + dim * K // 16 and dim <= 256 and dim % 16 == 0 and int(out.shape[0]) >= U
        assert heads.dtype == torch.int32 and heads.is_contiguous() and int(heads.numel()) >= U
        assert aux.dtype == torch.float16 and aux.is_contiguous() and aux.dim() == 2 and int(aux.shape[1]) == dim
        w = packed.numpy().astype(np.uint16)
        scale = w[:, 0].copy().view(np.float16).astype(np.float32)
        bits = np.unpackbits(w[:, 1:].copy().view(np.uint8), axis=1, bitorder="little")              # [U, dim * K] ring bits
        i = np.arange(dim)[:, None]
        m = np.arange(16)[None, :]
        pos = (i - m // K) % dim
        state = (bits[:, pos * K + m % K].astype(np.uint32) << m.astype(np.uint32)).sum(axis=2).astype(np.uint32)
        prod = (state.astype(np.uint64) * 0x83DCD12D) & 0xFFFFFFFF
        h = (1024.0 + ((prod & 0xFF) + ((prod >> 8) & 0xFF) + ((prod >> 16) & 0xFF) + ((prod >> 24) & 0xFF))).astype(np.float32)
        k_inv = np.array([0x1EEE], dtype=np.uint16).view(np.float16).astype(np.float32)[0]
        k_bias = np.array([0xC931], dtype=np.uint16).view(np.float16).astype(np.float32)[0]
        v = (h * k_inv + k_bias).astype(np.float16).astype(np.float32) * scale[:, None]
        hd = np.clip(heads.numpy()[:U], 0, int(aux.shape[0]) - 1)
        out[:U] = torch.from_numpy((v + aux.numpy().astype(np.float32)[hd]).astype(np.float16))
        self.calls.append(U)


def test_the_kernel_path_hands_exllamav3s_row_decode_what_it_needs_and_gives_the_reference_rows(tmp_path):
    """ExLlamaV3's own row decode on the card (``ngram_dequant``, one launch) in place of some 25 torch launches per gather (boot
    X3A19: ``head_ms`` 0.74 ms a round against 0.20 ms for the NVFP4 boot). Here against a stand-in that computes what ngram.cu
    computes: the rows are the reference's (the two are ONE formula; a card's fused multiply-add may move a last fp16 bit, which the
    device test counts), the steps, the heads, the dropped rows and the result's dtype are this module's."""
    path, tr, _hb = _table(str(tmp_path))
    t = P.Exl3MappedPleTable(path)
    rng = np.random.default_rng(8)
    ids = torch.from_numpy(rng.integers(0, ROWS, size=301).astype(np.int64))
    raw = torch.from_numpy(np.ascontiguousarray(tr[ids.numpy()])).view(torch.uint8).reshape(-1, t.row_bytes)
    want = t.lookup_cpu(ids)                                                          # bf16 of the fp16 rows
    k = _NgramKernel()
    out = torch.full((301, t.embedding_dim), 3.0, dtype=torch.bfloat16)
    assert P.decode_rows_kernel(k, raw, ids, t.K, t.embedding_dim, t.head_bias, t.head_offsets, out, step=64) is out
    assert k.calls == [64, 64, 64, 64, 45] and torch.equal(out.view(torch.int16), want.view(torch.int16))
    keep = torch.ones(301, dtype=torch.bool)
    keep[::4] = False
    out2 = torch.full((301, t.embedding_dim), 3.0, dtype=torch.bfloat16)
    P.decode_rows_kernel(k, raw, ids, t.K, t.embedding_dim, t.head_bias, t.head_offsets, out2, keep=keep)
    assert torch.equal(out2[keep].view(torch.int16), want[keep].view(torch.int16)) and int(torch.count_nonzero(out2[~keep].view(torch.int16))) == 0
    h16 = torch.empty((301, t.embedding_dim), dtype=torch.float16)                    # fp16 rows: the kernel writes them in place
    P.decode_rows_kernel(k, raw, ids, t.K, t.embedding_dim, t.head_bias, t.head_offsets, h16)
    c = t.consts_on(torch.device("cpu"))
    ref16 = P.decode_rows(raw, ids, t.K, t.embedding_dim, c["codebook"], c["head_bias"], c["head_offsets"], c, out_dtype=torch.float16)
    assert torch.equal(h16.view(torch.int16), ref16.view(torch.int16))
    with pytest.raises(P.Exl3PleError, match="result rows"):
        P.decode_rows_kernel(k, raw, ids, t.K, t.embedding_dim, t.head_bias, t.head_offsets, out[:5])
    with pytest.raises(P.Exl3PleError, match="contiguous uint8"):
        P.decode_rows_kernel(k, raw.view(torch.int16), ids, t.K, t.embedding_dim, t.head_bias, t.head_offsets, out)
    # no kernel module on a CPU / switched off: the torch decode
    assert P.ngram_kernel(torch.device("cpu")) is None
    t.close()


def test_the_kernel_switch(monkeypatch):
    from flliper.srt.expfmt.kernel_impl import exl3_cuda as XC

    class _M:
        def ngram_dequant(self, *a):
            return None

    dev = torch.device("cuda:0")
    monkeypatch.delenv(P.ENV_NGRAM_KERNEL, raising=False)
    monkeypatch.setattr(XC, "ext", lambda: _M())
    assert isinstance(P.ngram_kernel(dev), _M)
    monkeypatch.setenv(P.ENV_NGRAM_KERNEL, "0")
    assert P.ngram_kernel(dev) is None
    monkeypatch.delenv(P.ENV_NGRAM_KERNEL, raising=False)
    monkeypatch.setattr(XC, "ext", lambda: object())                      # a module without the kernel
    assert P.ngram_kernel(dev) is None

    def boom():
        raise RuntimeError("no module")

    monkeypatch.setattr(XC, "ext", boom)
    assert P.ngram_kernel(dev) is None
