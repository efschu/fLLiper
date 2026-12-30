# SPDX-License-Identifier: Apache-2.0
"""formhp-gguple-1031: the GGUF IQ4_NL PLE table on EVERY mover of the safetensors table, end to end through the
embedding's gather (and as fast; a format-fixed spot is a
defect).

Metal (boot 1031_132322, GGUF): "PLE-GGUF: IQ4_NL table attached (320001536 rows x 90 B); pread gather, prefetch, decode
stage and D-side warm are off for it (G2 first form)" -- every decode round and every small gather of the GGUF table went
through the HMM kernel (FORMHP-GRAPHCLOCK head_ms 153.6-241.1 of span 192.6-283.4 per verify replay; NVFP4 0.23-0.26 with
PLE-DECODE-PREAD / PLE-PREFETCH / PLE-AHEAD on its table).

The code is formhp-ggufdec-1031 (223fe6305, cherry-picked): ``GgufMappedPleTable.byte_rows_table()`` = a
``CheckpointMappedPleTable`` over the same bytes (45 bf16 bit patterns = 90 B per row, file offset from the GGUF header);
``attach_gguf_table`` adopts it for every mover (``_adopt_row_table``), ``_gather_gguf`` runs the shared row path
(``_gather_rows``) into a zeroed padded uint8 buffer and then ``ggml_dequantize`` (+0.0 rule). This file pins what that
commit's own tests leave open, each through ``emb.gather`` against ``lookup_cpu`` BIT FOR BIT (CPU, real pread worker
processes, real files, kernels in the Triton interpreter on host addresses):

* H40 decode stage: a round staged by the workers (90-byte rows at the GGUF data offset) is served from the stage (device
  counter == rows); a lying stage shows through; a retired stage reads the mapping, bytes unchanged; a TP vocab slice;
* H69 gate (stage behind the replay): passes after the publish, times out without it -- both bit-equal;
* H32 prefetch and PLE-AHEAD (prediction hits) and the NF-PLE-SMALL staged slot gather over the GGUF table;
* D-side warm: the byte view's pages are the GGUF file mapping's pages (base + 90 r, straddling rows name two pages);
* the switches keep their meaning (all off -> the HMM kernel, still bit-equal);
* the safetensors gather launches exactly as before (its own output, embedding_dim 160, BLOCK_D 256);
* every launch the GGUF movers make (plain / staged / gated / gate / small: embedding_dim 45, BLOCK_D 64) compiles for
  sm_120 (``triton.compile``, no GPU, no interpreter);
* locked GPU test (GGUF_GPU_TESTS=1): the staged / gated gather inside a captured CUDA graph == ``lookup_cpu``.
"""

from __future__ import annotations

import functools
import os
import subprocess
import sys
import textwrap
import time
import types
from array import array
from collections import namedtuple
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

gguf = pytest.importorskip("gguf")
from triton.runtime.interpreter import InterpretedFunction  # noqa: E402

from flliper.srt.models import qwen4_exp_ple_ahead as ah  # noqa: E402
from flliper.srt.models import qwen4_exp_ple_decode_pread as dp  # noqa: E402
from flliper.srt.models import qwen4_exp_ple_gguf as PG  # noqa: E402
from flliper.srt.models import qwen4_exp_ple_prefetch as pf  # noqa: E402
from flliper.srt.models import qwen4_exp_ple_table as PT  # noqa: E402

qwen4_exp = pytest.importorskip("flliper.srt.models.qwen4_exp")

Q = gguf.GGMLQuantizationType
DIM = 160
RB = 90
ROWS = 256
Range = namedtuple("Range", "start end")

STAGED = InterpretedFunction(dp._gather_ple_embedding_staged_kernel.fn)
GATED = InterpretedFunction(dp._gather_ple_embedding_gated_kernel.fn)
GATE = InterpretedFunction(dp._ple_stage_gate_kernel.fn)
PLAIN = InterpretedFunction(qwen4_exp._gather_ple_embedding_from_shards_kernel.fn)


def _iq4_nl_rows(n_rows: int, dim: int = DIM, seed: int = 0) -> np.ndarray:
    """Valid IQ4_NL rows (finite fp16 scales, random nibbles -- 0xFF bytes are bf16 NaN patterns in the bit copy)."""
    rng = np.random.default_rng(seed)
    nb = dim // 32
    d = (rng.standard_normal((n_rows, nb)) * 0.05).astype("<f2")
    qs = rng.integers(0, 256, size=(n_rows, nb, 16), dtype=np.uint8)
    blocks = np.empty((n_rows, nb, 18), dtype=np.uint8)
    blocks[:, :, :2] = d.view(np.uint8).reshape(n_rows, nb, 2)
    blocks[:, :, 2:] = qs
    return blocks.reshape(n_rows, nb * 18)


def _write_table(path: str, rows: np.ndarray) -> PG.GgufMappedPleTable:
    w = gguf.GGUFWriter(path, "qwen4exp")
    w.add_tensor("token_embd.weight", np.arange(24, dtype=np.float32).reshape(3, 8))
    w.add_tensor("per_layer_token_embd.weight", rows, raw_dtype=Q.IQ4_NL)
    w.add_tensor("tail.weight", np.ones((5, 7), dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    loc = PG.locate_gguf_tensor([path], PG.PLE_TABLE_GGUF_NAME)
    return PG.map_ple_table_from_gguf(loc, total_rows=rows.shape[0], embedding_dim=DIM)


@pytest.fixture
def table(tmp_path):
    t = _write_table(str(tmp_path / "ple-00002-of-00002.gguf"), _iq4_nl_rows(ROWS, seed=17))
    assert t.data_offset % 4096 != 0  # rows straddle pages, like the real table (offset 528499744 = 1024 mod 4096)
    yield t
    t.close()


_ENV = {
    "FLLIPER_QWEN4_PLE_DECODE_PREAD_PROCS": "2",
    "FLLIPER_QWEN4_PLE_DECODE_PREAD_THREADS": "2",
    "FLLIPER_QWEN4_PLE_DECODE_PREAD_BUDGET_MS": "5000",
    "FLLIPER_QWEN4_PLE_DECODE_PREAD_LOG_EVERY": "1000",
    "FLLIPER_QWEN4_PLE_PREFETCH_PROCS": "2",
    "FLLIPER_QWEN4_PLE_PREFETCH_THREADS": "4",
    "FLLIPER_QWEN4_PLE_PREFETCH_MIN_ROWS": "16",
    "FLLIPER_QWEN4_PLE_PREFETCH_ADMIT": "0",
    "FLLIPER_PDFLIP_PLE_STAGE_AUTONOMOUS": "0",
}


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    """Small worker pools, a generous host budget, the hint slot clean."""
    for k, v in _ENV.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv(PT.PLE_CKPT_GATHER_ENV, raising=False)
    pf._HINT = None
    yield
    pf._HINT = None


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bitwise (+0.0 vs -0.0 and NaN patterns count)."""
    return torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16))


def _ref(table, ids, vocab=(0, ROWS)):
    return table.lookup_cpu(torch.as_tensor(ids).reshape(-1).numpy(), vocab_start=vocab[0], vocab_end=vocab[1])


def _identity_hasher(tokens, lead):
    return tokens[lead:].clone()


def _small_emb(eos=7):
    """Qwen4ExpNGramEmbedding stand-in: ngram 3, 8 heads per n-gram, head sizes small enough that every id is a row of the
    256-row table (sum 196)."""
    g = torch.Generator().manual_seed(7)
    sizes = torch.tensor([13, 11, 17, 19, 7, 5, 3, 23, 13, 11, 17, 19, 7, 5, 3, 23], dtype=torch.long)
    offs = torch.cat([sizes.new_zeros(1), torch.cumsum(sizes, 0)[:-1]])
    mult = torch.randint(1 << 40, 1 << 62, (3,), generator=g) | 1
    emb = types.SimpleNamespace(
        enable_ple_fusion=False, ngram_size=3, heads_per_ngram=8, layer_multipliers=mult,
        ngram_heads_vocab_sizes=sizes, ngram_heads_offsets=offs, eos_token_id=eos,
    )
    emb._shift_right_ignore_eos = functools.partial(qwen4_exp.Qwen4ExpNGramEmbedding._shift_right_ignore_eos, emb)
    return emb


def _wrapper(rows=ROWS, vocab=None, dim=DIM):
    from flliper.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod
    from flliper.srt.layers.vocab_parallel_embedding import VocabParallelEmbeddingShardIndices
    from flliper.srt.utils import set_weight_attrs
    from torch import nn

    start, end = vocab or (0, rows)
    weight = nn.Parameter(torch.empty((end - start, dim), dtype=torch.bfloat16), requires_grad=False)
    set_weight_attrs(weight, {"input_dim": 1, "output_dim": 0, "weight_loader": lambda *a, **k: None})
    si = VocabParallelEmbeddingShardIndices(
        padded_org_vocab_start_index=start, padded_org_vocab_end_index=end,
        padded_added_vocab_start_index=rows, padded_added_vocab_end_index=rows,
        org_vocab_start_index=start, org_vocab_end_index=end,
        added_vocab_start_index=rows, added_vocab_end_index=rows,
    )
    emb = SimpleNamespace(
        weight=weight, quant_config=None, enable_tp=True, use_attn_tp_group=False, tp_size=1,
        num_embeddings=rows, org_vocab_size=rows, padding_size=1, num_added_embeddings=0,
        use_presharded_weights=False, org_vocab_size_padded=rows, num_embeddings_padded=rows,
        shard_indices=si, embedding_dim=dim, weight_scale=torch.ones(1, dtype=torch.bfloat16),
        quant_method=UnquantizedEmbeddingMethod(), num_embeddings_per_partition=end - start,
        num_org_embeddings_per_partition=end - start, num_added_embeddings_per_partition=0,
    )
    return qwen4_exp.Qwen4ExpPinnedHostEmbedding(emb, backend="checkpoint")


def _attach(table, *, hasher=None, stage=True, vocab=None):
    emb = _wrapper(vocab=vocab)
    emb.next_chunk_hasher = hasher
    emb.decode_stage_params = functools.partial(pf.PleHashParams.of, _small_emb()) if stage else None
    emb.attach_gguf_table(table)
    return emb


def _close(emb):
    for x in [emb._ckpt_pread, emb._ckpt_prefetcher, emb._decode_stager] + list(emb._retired_decode_stagers):
        if x is not None:
            x.close()


def _ctx(bs, w, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 248320, (bs, 2 + w), generator=g)


def _round_ids(st, ctx):
    return torch.tensor(dp.ple_verify_row_ids(ctx.tolist(), st.params()), dtype=torch.int64)


def _req(ids):
    return types.SimpleNamespace(rid="r1", extend_range=None, full_untruncated_fill_ids=array("q", ids.tolist()))


# ---- H40 / H69 decode stage, end to end ------------------------------------------------------------------------------------


def test_decode_round_is_served_from_the_stage_bit_equal(table):
    emb = _attach(table)
    st = emb._decode_stager
    try:
        assert st is not None and st._table is emb._ckpt_table and st._rb == RB
        with mock.patch.object(dp, "_gather_ple_embedding_staged_kernel", STAGED):
            ctx = _ctx(3, 4, seed=5)
            ids = _round_ids(st, ctx)
            assert ids.numel() == 3 * 4 * 16 and int(ids.max()) < ROWS
            st.stage(ctx.tolist(), sync_s=0.0, t_ready=time.monotonic())
            assert st.stats["hit"] == ids.numel()  # every row staged by the workers in time
            raw = st.stage_rows.view(torch.uint8)  # [capacity, 90]: the FILE's rows at the GGUF data offset
            assert tuple(raw.shape) == (st.capacity, RB)
            for j in (0, 17, ids.numel() - 1):
                assert bytes(raw[j].numpy()) == bytes(table.read_rows([int(ids[j])])[0])
            out = emb.gather(ids)
            assert _same(out, _ref(table, ids))
            assert st.counters.tolist() == [ids.numel(), ids.numel()]  # every row taken from the stage
            # a lying stage shows through: the gather really reads the stage, and dequantises the stage's bytes
            raw[0] ^= 0x5A
            out2 = emb.gather(ids)
            lie = torch.from_numpy(PG.dequantize_iq4_nl_reference(raw[:1].numpy(), DIM)).to(torch.bfloat16)
            assert _same(out2[0:1], lie) and not _same(out2[0:1], out[0:1])
            assert _same(out2[1:], out[1:])
            raw[0] ^= 0x5A
            # retired: every id -1, every row through the mapping, bytes unchanged
            st.retire()
            before = st.counters.tolist()[1]
            with mock.patch.object(qwen4_exp, "_gather_ple_embedding_from_shards_kernel", PLAIN):
                out3 = emb.gather(ids)
            assert _same(out3, out)
            assert st.counters.tolist()[1] == before
    finally:
        _close(emb)


def test_decode_stage_of_a_tp_vocab_slice(table):
    emb = _wrapper(vocab=(50, 150))
    emb.org_vocab_size = ROWS
    emb.decode_stage_params = functools.partial(pf.PleHashParams.of, _small_emb())
    emb.attach_gguf_table(table)
    st = emb._decode_stager
    try:
        with mock.patch.object(dp, "_gather_ple_embedding_staged_kernel", STAGED):
            ctx = _ctx(2, 3, seed=9)
            ids = _round_ids(st, ctx)
            st.stage(ctx.tolist(), sync_s=0.0, t_ready=time.monotonic())
            out = emb.gather(ids)
            assert _same(out, _ref(table, ids, (50, 150)))  # rows of other ranks: +0.0
            n_in = int(((ids >= 50) & (ids < 150)).sum())
            assert 0 < n_in < ids.numel()
            assert st.counters.tolist() == [n_in, n_in]
    finally:
        _close(emb)


def test_gated_stage_passes_or_times_out_bit_equal(table, monkeypatch):
    monkeypatch.setenv("FLLIPER_PDFLIP_PLE_STAGE_BEHIND_REPLAY", "1")
    emb = _attach(table)
    st = emb._decode_stager
    try:
        assert st.gated
        st._gate_spins = 8  # the interpreter spins in Python
        with mock.patch.object(dp, "_gather_ple_embedding_gated_kernel", GATED), \
                mock.patch.object(dp, "_ple_stage_gate_kernel", GATE):
            ctx = _ctx(2, 4, seed=21)
            ids = _round_ids(st, ctx)
            # warm-up gather (makes the gate state, expect -1): nothing armed, every row from the mapping
            assert _same(emb.gather(ids), _ref(table, ids))
            st.stage(ctx.tolist(), sync_s=0.0, t_ready=time.monotonic())
            st.arm_gate(1)
            st.publish(1)
            out1 = emb.gather(ids)
            assert _same(out1, _ref(table, ids))
            gate = st._gate_dev[st._ctr_device][2]
            assert gate.tolist() == [1, 0]
            hits = st.counters.tolist()[1]
            assert hits == ids.numel()
            # armed for round 2, never published: the gate times out, every row from the mapping, bytes unchanged
            st.arm_gate(2)
            assert _same(emb.gather(ids), out1)
            assert gate.tolist() == [1, 1]
            assert st.counters.tolist()[1] == hits
            st.disarm_gate()
    finally:
        _close(emb)


# ---- H32 prefetch / PLE-AHEAD / NF-PLE-SMALL, end to end --------------------------------------------------------------------


def test_h32_prefetch_hits_and_is_bit_equal(table, monkeypatch):
    monkeypatch.setenv(PT.PLE_CKPT_GATHER_ENV, "pread")
    monkeypatch.setenv("FLLIPER_QWEN4_PLE_AHEAD", "0")
    emb = _attach(table, hasher=_identity_hasher, stage=False)
    g = emb._ckpt_pread
    try:
        assert type(g) is pf.PlePrefetchGather
        ids = torch.randint(-8, ROWS + 40, (200,), generator=torch.Generator().manual_seed(3))
        req = _req(ids)
        chunk = 40
        for c in range(5):
            req.extend_range = Range(c * chunk, (c + 1) * chunk)
            pf.publish_ple_next_chunk([req], chunk)
            part = ids[c * chunk : (c + 1) * chunk]
            assert _same(emb.gather(part), _ref(table, part)), f"chunk {c}"
        assert g.stats["hit_rows"] >= 4 * chunk - 4 * 12  # chunks 1..4 from the prediction
    finally:
        _close(emb)


def test_ple_ahead_is_bit_equal(table, monkeypatch):
    monkeypatch.setenv(PT.PLE_CKPT_GATHER_ENV, "pread")
    monkeypatch.setattr(pf, "PLE_AHEAD_MIN_TOKENS", 16)
    emb = _attach(table, hasher=_identity_hasher, stage=False)
    g = emb._ckpt_pread
    try:
        assert isinstance(g, ah.PleAheadGather)
        ids = torch.randint(0, ROWS + 30, (720,), generator=torch.Generator().manual_seed(4))
        req = _req(ids)
        width, a = 120, 50
        for c in range(6):
            start, end = c * width, (c + 1) * width
            req.extend_range = Range(start, end)
            pf.publish_ple_next_chunk([req], width, cap=200)
            for lo, hi in ((start, start + a), (start + a, end)):
                part = ids[lo:hi]
                assert _same(emb.gather(part), _ref(table, part)), f"chunk {c} [{lo}, {hi})"
        assert g.stats["hit_rows"] > 0
    finally:
        _close(emb)


def test_small_extend_is_served_from_the_slot(table, monkeypatch):
    monkeypatch.setenv(PT.PLE_CKPT_GATHER_ENV, "pread")
    monkeypatch.setenv("FLLIPER_QWEN4_PLE_AHEAD", "0")
    emb = _attach(table, hasher=_identity_hasher, stage=False)
    g = emb._ckpt_pread
    patches = [mock.patch.object(pf, "_small_device", lambda t: True),
               mock.patch.object(pf, "_small_needs_pin", lambda t: False),
               mock.patch.object(pf, "_capturing", lambda t: False),
               mock.patch.object(dp, "_gather_ple_embedding_staged_kernel", STAGED)]
    for p in patches:
        p.start()
    try:
        ids = torch.randint(0, ROWS, (12,), generator=torch.Generator().manual_seed(8))
        req = _req(ids)
        req.extend_range = Range(0, 12)
        pf.publish_ple_next_chunk([req], 4096)
        assert _same(emb.gather(ids), _ref(table, ids))
        g._harvest_small()
        assert g.stats.get("small_gathers") == 1 and g.stats.get("small_kernel_hit") == 12  # every row from the slot
        # a wrong prediction costs a table read, never bytes
        req.extend_range = Range(0, 12)
        pf.publish_ple_next_chunk([req], 4096)
        actual = ids.clone()
        actual[2] = (actual[2] + 1) % ROWS
        assert _same(emb.gather(actual), _ref(table, actual))
        assert g.stats.get("small_gathers") == 2
    finally:
        for p in patches:
            p.stop()
        _close(emb)


# ---- warm, switches, the safetensors launch ---------------------------------------------------------------------------------


def test_d_side_warm_walks_the_gguf_mapping(table):
    emb = _attach(table, stage=False)

    class M:
        def modules(self):
            return [emb]

    try:
        view = emb._ckpt_table
        assert PT._ple_tables_of(M()) == [view]
        rows = [0, 45, 46, 255]
        want = []
        for r in rows:
            a = table.base + r * RB
            for p in (a >> 12, (a + RB - 1) >> 12):
                if p << 12 not in want:
                    want.append(p << 12)
        assert PT.ple_row_pages(view, rows) == want
        c = PT.warm_ple_rows(view, rows, max_pages=0)
        assert c["pages"] == len(want) and c["unmapped"] == 0 and c["warm"] + c["cold"] == len(want)
    finally:
        _close(emb)


def test_switches_off_keep_their_meaning(table, monkeypatch):
    monkeypatch.setenv("FLLIPER_QWEN4_PLE_FILE_PREFETCH", "0")
    monkeypatch.setenv("FLLIPER_QWEN4_PLE_DECODE_PREAD", "0")
    emb = _attach(table, hasher=_identity_hasher)
    assert emb._ckpt_pread is None and emb._ckpt_prefetcher is None and emb._decode_stager is None
    ids = torch.tensor([0, 39, 255, -4, 900, 77, 77], dtype=torch.int64)
    with mock.patch.object(qwen4_exp, "_gather_ple_embedding_from_shards_kernel", PLAIN):
        assert _same(emb.gather(ids), _ref(table, ids))


def test_safetensors_gather_launches_exactly_as_before(monkeypatch):
    monkeypatch.setenv("FLLIPER_QWEN4_PLE_FILE_PREFETCH", "0")
    monkeypatch.setenv("FLLIPER_QWEN4_PLE_DECODE_PREAD", "0")
    t = PT.CheckpointMappedPleTable((0,), ROWS, ROWS, torch.bfloat16, DIM, (), ("x",), shard_files=("x",), shard_offsets=(0,))
    emb = _wrapper()
    emb.attach_checkpoint_table(t)
    seen = []

    class Rec:
        def __getitem__(self, grid):
            return lambda *a, **kw: seen.append((grid, a, kw))

    ids = torch.arange(6)
    out = torch.empty((6, DIM), dtype=torch.bfloat16)
    with mock.patch.object(qwen4_exp, "_gather_ple_embedding_from_shards_kernel", Rec()):
        got = emb.gather(ids, out=out)
    assert got is out and len(seen) == 1
    grid, a, kw = seen[0]
    assert grid == (6,) and a[3] is out  # the caller's output itself, no byte buffer, no dequantise
    assert (kw["embedding_dim"], kw["BLOCK_D"], kw["is_fp8"]) == (DIM, 256, False)


# ---- sm_120 compile of every launch the GGUF movers make (no GPU, no interpreter) ---------------------------------------------

_COMPILE = r"""
import os, sys, tempfile, importlib.util, torch
from flliper.test import triton_compile_check as tcc
from flliper.srt.models import qwen4_exp as q
from flliper.srt.models import qwen4_exp_ple_decode_pread as dp
spec = importlib.util.spec_from_file_location("gguple", sys.argv[1]); T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)
os.environ.update(T._ENV)
os.environ.pop("FLLIPER_QWEN4_PLE_CKPT_GATHER", None)
table = T._write_table(os.path.join(tempfile.mkdtemp(), "t.gguf"), T._iq4_nl_rows(256, seed=1))
ids = torch.arange(12, dtype=torch.int64)
with tcc.capture(q, "_gather_ple_embedding_from_shards_kernel") as r1, \
        tcc.capture(dp, "_gather_ple_embedding_staged_kernel") as r2, \
        tcc.capture(dp, "_gather_ple_embedding_gated_kernel") as r3, \
        tcc.capture(dp, "_ple_stage_gate_kernel") as r4:
    os.environ["FLLIPER_QWEN4_PLE_DECODE_PREAD"] = "0"
    e = T._attach(table, stage=False); e.gather(ids); T._close(e)                    # HMM kernel over the byte view
    os.environ["FLLIPER_QWEN4_PLE_DECODE_PREAD"] = "1"
    for gated in ("0", "1"):
        os.environ["FLLIPER_PDFLIP_PLE_STAGE_BEHIND_REPLAY"] = gated
        e = T._attach(table); e.gather(ids); T._close(e)                             # H40 staged / H69 gate + gated
    e = T._attach(table, stage=False)
    raw = torch.zeros((16, 90), dtype=torch.uint8)
    e._launch_staged_small(e._ckpt_table, ids, raw.view(torch.bfloat16)[:12], torch.zeros(2, dtype=torch.int64),
                           torch.zeros(2, dtype=torch.int32), block_d=64)            # NF-PLE-SMALL over a slot
    T._close(e)
launches = r1 + r2 + r3 + r4
res = tcc.compile_all(launches, cc=120)
bad = [k + " -> " + err for k, err in res if err is not None]
raw45 = sum(1 for ln in r1 + r2 + r3 if ln.kwargs.get("embedding_dim") == 45 and ln.kwargs.get("BLOCK_D") == 64)
print("RES", repr((len(r1), len(r2), len(r3), len(r4), raw45, len(res), bad[:3])))
"""


def test_gguf_mover_launches_compile_for_sm120():
    py = os.path.abspath(qwen4_exp.__file__.rsplit("/flliper/", 1)[0])
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=py)
    env.pop("TRITON_INTERPRET", None)
    p = subprocess.run([sys.executable, "-c", textwrap.dedent(_COMPILE), os.path.abspath(__file__)], env=env,
                       capture_output=True, text=True, timeout=900)
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("RES ")]
    assert lines, p.stdout[-2000:] + p.stderr[-3000:]
    n1, n2, n3, n4, raw45, n_var, bad = eval(lines[0][4:])
    assert (n1, n2, n3, n4) == (1, 2, 1, 1), (n1, n2, n3, n4)  # every launch recorded (0 recorded is no proof)
    assert raw45 == 4  # the GGUF rows: 45 bf16 bit patterns per row, BLOCK_D 64
    assert n_var == 4 and bad == [], bad


# ---- GPU (locked) ---------------------------------------------------------------------------------------------------------

_gpu = pytest.mark.skipif(
    os.environ.get("GGUF_GPU_TESTS") != "1" or not torch.cuda.is_available(),
    reason="GPU tests are locked: set GGUF_GPU_TESTS=1 inside a booked gpuq window",
)


@_gpu
@pytest.mark.parametrize("gated", ["0", "1"])
def test_gpu_decode_gather_in_a_captured_graph_equals_lookup_cpu(table, gated, monkeypatch):
    monkeypatch.setenv("FLLIPER_PDFLIP_PLE_STAGE_BEHIND_REPLAY", gated)
    emb = _attach(table)
    st = emb._decode_stager
    try:
        ctx = _ctx(4, 4, seed=31)
        ids_h = _round_ids(st, ctx)
        ids = ids_h.cuda()
        out = torch.empty((ids.numel(), DIM), dtype=torch.bfloat16, device="cuda")
        emb.gather(ids, out=out)  # warm-up: device state outside the capture
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            emb.gather(ids, out=out)
        st.stage(ctx.tolist(), sync_s=0.0, t_ready=time.monotonic())
        if gated == "1":
            st.arm_gate(1)
            st.publish(1)
        out.fill_(3.0)
        graph.replay()
        torch.cuda.synchronize()
        assert _same(out.cpu(), _ref(table, ids_h))
        assert st.counters.cpu().tolist()[1] >= ids.numel()  # the replay took the staged rows
    finally:
        _close(emb)
