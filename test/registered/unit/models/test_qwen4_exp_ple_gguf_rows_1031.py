# SPDX-License-Identifier: Apache-2.0
"""formhp-ggufdec-1031: the GGUF IQ4_NL PLE table's rows take the safetensors table's movers.

formb225 (GGUF, 5090 + 2x3080) bs1: ``FORMHP-GRAPHCLOCK head_ms`` 153-241 ms of a 192-283 ms verify span -- the PLE gather of
the captured verify faulted 128 cold 90-byte rows per round through HMM, because ``attach_gguf_table`` wired none of the row
movers ("G2 first form"); NVFP4 (decode stage, autonomous pread workers) 0.25 ms. Now the GGUF table hands the movers its
BYTE VIEW (``GgufMappedPleTable.byte_rows_table``: a ``CheckpointMappedPleTable`` of 45 bf16 bit patterns per row at the
tensor's file offset) and dequantises after them.

CPU only (real GGUF file written with gguf-py, real pread worker processes, Triton interpreter on host addresses):

* the byte view: geometry, row pointers == the GGUF table's, file offset arithmetic (``ple_row_keys``) reads row r's bytes;
* the decode stage over the byte view stages the file's 90-byte rows, and the staged kernel serves them bit-equal to the
  plain kernel (every row a hit);
* ``attach_gguf_table`` builds the stage / pread gather / page warmer over the view, D-side warm sees it;
* ``Qwen4ExpPinnedHostEmbedding.gather`` end to end through the pread mover and through the plain kernel == the CPU
  reference lookup (bf16, exact).
"""

from __future__ import annotations

import ctypes
import functools
import os
import tempfile
import time
import types
from unittest import mock

import numpy as np
import pytest
import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import gguf  # noqa: E402
from triton.runtime.interpreter import InterpretedFunction  # noqa: E402

from flliper.srt.environ import envs  # noqa: E402
from flliper.srt.models import qwen4_exp_ple_decode_pread as dp  # noqa: E402
from flliper.srt.models import qwen4_exp_ple_gguf as PG  # noqa: E402
from flliper.srt.models import qwen4_exp_ple_prefetch as pf  # noqa: E402
from flliper.srt.models import qwen4_exp_ple_table as pt  # noqa: E402

qwen4_exp = pytest.importorskip("flliper.srt.models.qwen4_exp")

Q = gguf.GGMLQuantizationType
DIM = 160
RB = 90
ELEMS = 45
TOTAL = 256


def iq4_nl_rows(n_rows: int, dim: int = DIM, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    nb = dim // 32
    d = (rng.standard_normal((n_rows, nb)) * 0.05).astype("<f2")
    qs = rng.integers(0, 256, size=(n_rows, nb, 16), dtype=np.uint8)
    blocks = np.empty((n_rows, nb, 18), dtype=np.uint8)
    blocks[:, :, :2] = d.view(np.uint8).reshape(n_rows, nb, 2)
    blocks[:, :, 2:] = qs
    return blocks.reshape(n_rows, nb * 18)


@pytest.fixture
def gguf_table(tmp_path):
    rows = iq4_nl_rows(TOTAL, seed=5)
    path = str(tmp_path / "ple-00002-of-00002.gguf")
    w = gguf.GGUFWriter(path, "qwen4exp")
    w.add_tensor("token_embd.weight", np.arange(24, dtype=np.float32).reshape(3, 8))
    w.add_tensor(PG.PLE_TABLE_GGUF_NAME, rows, raw_dtype=Q.IQ4_NL)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    loc = PG.locate_gguf_tensor([path], PG.PLE_TABLE_GGUF_NAME)
    table = PG.map_ple_table_from_gguf(loc, total_rows=TOTAL, embedding_dim=DIM)
    yield table, rows, path
    table.close()


def _small_emb():
    """n-gram hash constants whose ids all fall into the 256-row table (H40 test's stand-in)."""
    g = torch.Generator().manual_seed(7)
    sizes = torch.tensor([13, 11, 17, 19, 7, 5, 3, 23, 13, 11, 17, 19, 7, 5, 3, 23], dtype=torch.long)
    offs = torch.cat([sizes.new_zeros(1), torch.cumsum(sizes, 0)[:-1]])
    mult = torch.randint(1 << 40, 1 << 62, (3,), generator=g) | 1
    emb = types.SimpleNamespace(
        enable_ple_fusion=False, ngram_size=3, heads_per_ngram=8, layer_multipliers=mult,
        ngram_heads_vocab_sizes=sizes, ngram_heads_offsets=offs, eos_token_id=7,
    )
    emb._shift_right_ignore_eos = functools.partial(qwen4_exp.Qwen4ExpNGramEmbedding._shift_right_ignore_eos, emb)
    return emb


def _bits(t: torch.Tensor) -> bytes:
    return bytes(t.contiguous().view(torch.uint8).numpy().reshape(-1))


# ---- the byte view ------------------------------------------------------------------------------------------------


def test_byte_view_is_a_checkpoint_table_over_the_same_bytes(gguf_table):
    table, rows, path = gguf_table
    v = table.byte_rows_table()
    assert isinstance(v, pt.CheckpointMappedPleTable)
    assert (v.row_bytes, v.embedding_dim, v.dtype) == (RB, ELEMS, torch.bfloat16)
    assert (v.shard_rows, v.total_rows) == (TOTAL, TOTAL)
    assert v.shard_files == (path,) and v.files == (path,)
    assert v.shard_offsets == (table.data_offset,)
    for r in (0, 1, 77, TOTAL - 1):
        assert v.row_ptr(r) == table.row_ptr(r)
    # the movers' file arithmetic: (file << 48) | offset reads row r's bytes from the GGUF file
    ids = torch.tensor([0, 5, 200, TOTAL - 1, TOTAL + 3, -1])
    in_range = (ids >= 0) & (ids < TOTAL)
    keys = pf.ple_row_keys(ids, in_range, v, [0])
    assert keys[~in_range].tolist() == [-1, -1]
    with open(path, "rb") as f:
        for k, r in zip(keys[in_range].tolist(), ids[in_range].tolist()):
            f.seek(k & ((1 << 48) - 1))
            assert f.read(RB) == rows[r].tobytes()


def test_byte_view_rows_dequantise_to_the_reference(gguf_table):
    table, rows, _ = gguf_table
    v = table.byte_rows_table()
    ids = [3, 9, 250]
    raw = np.stack([np.frombuffer(ctypes.string_at(v.row_ptr(r), RB), dtype=np.uint8) for r in ids])
    assert np.array_equal(raw, rows[ids])
    got = torch.from_numpy(PG.dequantize_iq4_nl_reference(raw, DIM)).to(torch.bfloat16)
    assert torch.equal(got, table.lookup_cpu(ids))


# ---- the decode stage over the byte view --------------------------------------------------------------------------


def test_decode_stage_stages_the_gguf_rows_and_the_staged_kernel_serves_them(gguf_table):
    table, rows, _ = gguf_table
    v = table.byte_rows_table()
    emb = _small_emb()
    p = dp.PleHashParamsPy.of(pf.PleHashParams.of(emb))
    st = dp.PleDecodeStager(v, functools.partial(pf.PleHashParams.of, emb), vocab_start=0, vocab_end=TOTAL,
                            procs=2, threads=2, budget_s=5.0, log_every=1000, device=torch.device("cpu"))
    try:
        assert st._rb == RB
        g = torch.Generator().manual_seed(1)
        ctx = torch.randint(0, 100, (1, 2 + 4), generator=g)
        st.stage(ctx.tolist(), sync_s=0.0, t_ready=time.monotonic())
        ids = torch.tensor(dp.ple_verify_row_ids(ctx.tolist(), p))
        n = ids.numel()
        assert n == 64 and bool(torch.all((ids >= 0) & (ids < TOTAL)))
        assert st.stage_ids[:n].tolist() == ids.tolist()
        for j in range(n):
            assert _bits(st.stage_rows[j]) == rows[int(ids[j])].tobytes()
        # the staged kernel (interpreter, host addresses as under HMM) == the plain kernel, every row from the stage
        staged = InterpretedFunction(dp._gather_ple_embedding_staged_kernel.fn)
        plain = InterpretedFunction(qwen4_exp._gather_ple_embedding_from_shards_kernel.fn)
        out = torch.zeros((n, ELEMS), dtype=torch.bfloat16)
        ctr = torch.zeros(2, dtype=torch.int32)
        addrs = torch.tensor([st.stage_ids.data_ptr(), st.stage_rows.data_ptr()], dtype=torch.int64)
        bases = torch.tensor(v.bases, dtype=torch.int64)
        staged[(n,)](bases, v.shard_rows, ids, addrs, ctr, out, embedding_dim=ELEMS, tp_vocab_start=0,
                     tp_vocab_end=TOTAL, is_fp8=False, BLOCK_D=64)
        ref = torch.zeros((n, ELEMS), dtype=torch.bfloat16)
        plain[(n,)](bases, v.shard_rows, ids, ref, embedding_dim=ELEMS, tp_vocab_start=0, tp_vocab_end=TOTAL,
                    is_fp8=False, BLOCK_D=64)
        assert _bits(out) == _bits(ref)
        assert ctr.tolist() == [n, n]
        deq = torch.from_numpy(PG.dequantize_iq4_nl_reference(out.view(torch.uint8).numpy(), DIM)).to(torch.bfloat16)
        assert torch.equal(deq, table.lookup_cpu(ids.numpy()))
    finally:
        st.close()


# ---- the embedding ------------------------------------------------------------------------------------------------


def _fake_embedding(rows, dim=DIM):
    from flliper.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod
    from flliper.srt.layers.vocab_parallel_embedding import VocabParallelEmbeddingShardIndices
    from flliper.srt.utils import set_weight_attrs
    from torch import nn

    weight = nn.Parameter(torch.empty((rows, dim), dtype=torch.bfloat16), requires_grad=False)
    set_weight_attrs(weight, {"input_dim": 1, "output_dim": 0, "weight_loader": lambda *a, **k: None})
    si = VocabParallelEmbeddingShardIndices(
        padded_org_vocab_start_index=0, padded_org_vocab_end_index=rows,
        padded_added_vocab_start_index=rows, padded_added_vocab_end_index=rows,
        org_vocab_start_index=0, org_vocab_end_index=rows,
        added_vocab_start_index=rows, added_vocab_end_index=rows,
    )
    return types.SimpleNamespace(
        weight=weight, quant_config=None, enable_tp=True, use_attn_tp_group=False, tp_size=1,
        num_embeddings=rows, org_vocab_size=rows, padding_size=1, num_added_embeddings=0,
        use_presharded_weights=False, org_vocab_size_padded=rows, num_embeddings_padded=rows,
        shard_indices=si, embedding_dim=dim, weight_scale=torch.ones(1, dtype=torch.bfloat16),
        quant_method=UnquantizedEmbeddingMethod(), num_embeddings_per_partition=rows,
        num_org_embeddings_per_partition=rows, num_added_embeddings_per_partition=0,
    )


def _cpu_dequant(table):
    """``dequantize_device`` without the CUDA wheel: the reference (bit-equal to ggml_dequantize, G2 GPU test)."""
    def deq(raw, m):
        assert raw.dtype == torch.uint8 and tuple(raw.shape) == (m, RB) and m * DIM % 256 == 0
        return torch.from_numpy(PG.dequantize_iq4_nl_reference(raw.numpy(), DIM)).to(torch.bfloat16)

    return mock.patch.object(table, "dequantize_device", deq)


def test_attach_builds_the_movers_over_the_byte_view(gguf_table, monkeypatch):
    table, _, path = gguf_table
    monkeypatch.setenv("FLLIPER_QWEN4_PLE_CKPT_GATHER", "pread")
    emb = qwen4_exp.Qwen4ExpPinnedHostEmbedding(_fake_embedding(TOTAL), backend="checkpoint")
    emb.decode_stage_params = functools.partial(pf.PleHashParams.of, _small_emb())
    with envs.FLLIPER_QWEN4_PLE_DECODE_PREAD.override(True), envs.FLLIPER_QWEN4_PLE_FILE_PREFETCH.override(True):
        emb.attach_gguf_table(table)
    try:
        assert emb._gguf_table is table
        v = emb._ckpt_table
        assert isinstance(v, pt.CheckpointMappedPleTable) and v.row_bytes == RB and v.shard_files == (path,)
        assert isinstance(emb._decode_stager, dp.PleDecodeStager) and emb._decode_stager._table is v
        assert emb._decode_stager._rb == RB
        assert emb._ckpt_pread is not None and emb._ckpt_pread._table is v
        assert emb._ckpt_prefetcher is not None

        class M:
            def modules(self):
                return [emb]

        assert pt._ple_tables_of(M()) == [v]  # the D-side warm walks the GGUF rows now
    finally:
        emb._decode_stager.close()


def test_gather_through_the_pread_mover_equals_the_reference(gguf_table, monkeypatch):
    table, _, _ = gguf_table
    monkeypatch.setenv("FLLIPER_QWEN4_PLE_CKPT_GATHER", "pread")
    monkeypatch.setenv("FLLIPER_QWEN4_PLE_PREFETCH_MIN_ROWS", "1")
    emb = qwen4_exp.Qwen4ExpPinnedHostEmbedding(_fake_embedding(TOTAL), backend="checkpoint")
    with envs.FLLIPER_QWEN4_PLE_DECODE_PREAD.override(False):
        emb.attach_gguf_table(table)
    assert emb._ckpt_pread is not None and emb._decode_stager is None
    ids = torch.tensor([[0, 17, 255, 300], [-4, 128, 128, 3]])
    with _cpu_dequant(table), mock.patch.object(
        qwen4_exp, "_gather_ple_embedding_from_shards_kernel", None  # the HMM kernel must not be reached
    ):
        got = emb.gather(ids)
    assert got.shape == (2, 4, DIM)
    assert torch.equal(got.view(-1, DIM), table.lookup_cpu(ids.reshape(-1).numpy(), 0, TOTAL))
    assert emb._ckpt_pread.stats["gathers"] == 1 and emb._ckpt_pread.stats["zero_rows"] == 2


def test_gather_through_the_plain_kernel_equals_the_reference(gguf_table, monkeypatch):
    table, _, _ = gguf_table
    monkeypatch.delenv("FLLIPER_QWEN4_PLE_CKPT_GATHER", raising=False)
    emb = qwen4_exp.Qwen4ExpPinnedHostEmbedding(_fake_embedding(TOTAL), backend="checkpoint")
    with envs.FLLIPER_QWEN4_PLE_DECODE_PREAD.override(False):
        emb.attach_gguf_table(table)
    assert emb._ckpt_pread is None
    ids = torch.tensor([5, 250, 256, 0, 99, -1, 7])
    plain = InterpretedFunction(qwen4_exp._gather_ple_embedding_from_shards_kernel.fn)
    with _cpu_dequant(table), mock.patch.object(qwen4_exp, "_gather_ple_embedding_from_shards_kernel", plain):
        got = emb.gather(ids)
    assert torch.equal(got, table.lookup_cpu(ids.numpy(), 0, TOTAL))
