"""formhp-ggufhang-1031: the two GGUF-only roots of the formb225 death (boot 1031_132322, Rev a1152642b4, 15216-row pass).

1. The wheel's MMQ MoE kernel (sgl-kernel moe.cuh ``moe_q``) skips a block with ``blockIdx.y * mmq_x > num_tokens_post_padded``;
   the first TRAILING block (start == the post-pad count) still runs and loads the weight tile of ``expert_ids[that block]`` --
   an entry moe_align never wrote (a stale id of an earlier call, usually inside ``[0, E)``). After a KV-elastic shrink of the
   Form B host arena (slots/layer 182 -> 91) that id points at a row without pages: the 5090 died with a "Device Unknown
   Exception" in ``moe_q8_0`` (gpucore.2338; same in 12:46 gpucore.2443 and 10:41 gpucore.2453), the peers then raised
   FormhpPeerDeadline. The Python sanitiser masked only ids >= E. Now every trailing block is -1 (``sanitize_moe_expert_ids``);
   the vendored kernel source got the same bound later (kernrest-1031: ``>=``, test below) but the prebuilt wheel keeps the old one until it is rebuilt.
2. The GGUF IQ4_NL PLE table was gathered through the HMM kernel for every gather (pread refused for 90-byte rows): a
   15216-token prefill stood 143 s on the card. The pread gather now takes raw row bytes for every table and the GGUF table
   dequantises them itself (``GgufMappedPleTable.pread_rows_into``) -- one path, other bytes.

CPU only: no card, no kernel.
"""

from __future__ import annotations

import os
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest
import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

gguf = pytest.importorskip("gguf")

from flliper.srt.layers.quantization import gguf as fa  # noqa: E402
from flliper.srt.models import qwen4_exp_ple_gguf as PG  # noqa: E402
from flliper.srt.models import qwen4_exp_ple_table as PT  # noqa: E402

Q = gguf.GGMLQuantizationType
DIM = 160
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))


# ---- 1. trailing expert ids ------------------------------------------------------------------------------------------------


def test_trailing_blocks_with_in_range_stale_ids_become_minus_one():
    # block 4, post-pad 12: blocks starting at 0, 4, 8 are written by moe_align; 12, 16, 20 hold stale ids (in range!)
    ex = torch.tensor([3, 1, 2, 150, 7, 0], dtype=torch.int32)
    n = torch.tensor([12], dtype=torch.int32)
    out = fa.sanitize_moe_expert_ids(ex, n, 4, 215)
    assert out.tolist() == [3, 1, 2, -1, -1, -1]
    # the old sanitiser (>= E only) let the block at start == 12 through with slot 150: the formb225 read
    assert ex.masked_fill(ex >= 215, -1).tolist()[3] == 150


def test_valid_blocks_untouched_out_of_range_ids_masked():
    ex = torch.tensor([0, -1, 214, 215, 999, 5], dtype=torch.int32)
    n = torch.tensor([24], dtype=torch.int32)  # every block valid
    assert fa.sanitize_moe_expert_ids(ex, n, 4, 215).tolist() == [0, -1, 214, -1, -1, 5]
    # num_tokens_post_padded 0: nothing valid
    assert fa.sanitize_moe_expert_ids(ex, torch.zeros(1, dtype=torch.int32), 4, 215).tolist() == [-1] * 6


def test_gguf_arena_routing_aligns_through_the_trailing_sanitiser(monkeypatch):
    from flliper.srt.expfmt.kernel_impl import gguf_arena as ga

    name = "flliper.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size"
    fake = types.ModuleType(name)

    def align(ids, block, E):
        st = torch.full((32,), int(ids.numel()), dtype=torch.int32)
        # 2 written blocks (ids 0 and 1), then stale in-range ids the align kernel never touched
        return st, torch.tensor([0, 1, 90, 120, 3, 300, 7, 8], dtype=torch.int32), torch.tensor([8], dtype=torch.int32)

    fake.moe_align_block_size = align
    monkeypatch.setitem(sys.modules, name, fake)
    rt = ga._Routing(torch.zeros((2, 2), dtype=torch.int32), 215)
    st, ex, n = rt.aligned(4)
    assert ex.tolist() == [0, 1, -1, -1, -1, -1, -1, -1]
    assert rt.aligned(4)[1] is ex  # reused by the down projection


def test_the_vendored_wheel_kernel_guard_is_ge_and_precedes_the_stale_reads():
    """kernrest-1031: the vendored sgl-kernel source now skips the first trailing block (``col_dst_0 >= num_tokens_post_padded``,
    same bound as the IQ-MMQ JIT kernel) BEFORE reading sorted_token_ids / expert_ids. The prebuilt wheel is not rebuilt yet, so the
    Python sanitiser (test above) stays the live protection until the next wheel build."""
    src = open(os.path.join(REPO, "sgl-kernel", "csrc", "quantization", "gguf", "moe.cuh")).read()
    code = "\n".join(line.split("//")[0] for line in src.splitlines())
    assert "blockIdx.y * mmq_x > num_tokens_post_padded" not in code
    guard = "if (col_dst_0 >= num_tokens_post_padded[0]) return;"
    assert code.count(guard) == 1
    assert code.index(guard) < code.index("sorted_token_ids[col_dst_0")
    assert code.index(guard) < code.index("expert_ids[blockIdx.y]")


# ---- 2. GGUF PLE table through the pread gather ----------------------------------------------------------------------------


def _iq4_nl_rows(n_rows: int, dim: int = DIM, seed: int = 0) -> np.ndarray:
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
    rows = _iq4_nl_rows(53, seed=11)
    path = str(tmp_path / "ple-00002-of-00002.gguf")
    w = gguf.GGUFWriter(path, "qwen4exp")
    w.add_tensor("token_embd.weight", np.arange(24, dtype=np.float32).reshape(3, 8))
    w.add_tensor("per_layer_token_embd.weight", rows, raw_dtype=Q.IQ4_NL)
    w.add_tensor("tail.weight", np.ones((5, 7), dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    t = PG.map_ple_table_from_gguf(PG.locate_gguf_tensor([path], PG.PLE_TABLE_GGUF_NAME), total_rows=53, embedding_dim=DIM)
    yield t
    t.close()


def test_gguf_table_carries_the_pread_file_map(gguf_table):
    t = gguf_table
    assert t.shard_files == (t.path,) and t.shard_offsets == (t.data_offset,) and len(t.bases) == 1
    assert callable(t.pread_rows_into)


@pytest.mark.parametrize("vocab", [(0, 53), (10, 40)])
def test_gguf_pread_gather_equals_the_cpu_lookup_bit_for_bit(gguf_table, vocab):
    g = PT.PleCheckpointPreadGather(gguf_table, min_rows=1, workers=3)
    try:
        ids = torch.tensor([0, 52, 7, 7, 31, 60, -2, 39, 10, 9, 40], dtype=torch.int64)
        out = torch.full((ids.numel(), DIM), 9.0, dtype=torch.bfloat16)
        g.gather_into(ids, out, vocab_start=vocab[0], vocab_end=vocab[1])
        ref = gguf_table.lookup_cpu(ids.numpy(), vocab_start=vocab[0], vocab_end=vocab[1])
        assert torch.equal(out.view(torch.int16), ref.view(torch.int16))  # +0.0 for out-of-range rows, not -0.0
        # a second, larger gather reuses the staging
        ids2 = torch.arange(53, dtype=torch.int64).flip(0)
        out2 = torch.empty((53, DIM), dtype=torch.bfloat16)
        g.gather_into(ids2, out2, vocab_start=vocab[0], vocab_end=vocab[1])
        assert torch.equal(out2, gguf_table.lookup_cpu(ids2.numpy(), vocab_start=vocab[0], vocab_end=vocab[1]))
    finally:
        g.close()


def test_checkpoint_table_pread_bytes_still_are_the_values(tmp_path):
    """The staging is raw bytes now for every table: a bf16 checkpoint table's rows come back unchanged."""
    rows, dim = 41, 24
    vals = (torch.randn(rows, dim) * 3).to(torch.bfloat16)
    path = str(tmp_path / "shard.bin")
    head = 128
    with open(path, "wb") as f:
        f.write(b"\0" * head)
        f.write(vals.view(torch.int16).numpy().tobytes())
    mm = np.memmap(path, dtype=np.uint8, mode="r", offset=head, shape=(rows * dim * 2,))
    t = PT.CheckpointMappedPleTable(
        (int(mm.ctypes.data),), rows, rows, torch.bfloat16, dim, (mm,), (path,), shard_files=(path,), shard_offsets=(head,)
    )
    g = PT.PleCheckpointPreadGather(t, min_rows=1, workers=2)
    try:
        ids = torch.tensor([5, 0, 40, 41, 17, -1], dtype=torch.int64)
        out = torch.empty((6, dim), dtype=torch.bfloat16)
        g.gather_into(ids, out)
        want = torch.zeros((6, dim), dtype=torch.bfloat16)
        for j, i in enumerate(ids.tolist()):
            if 0 <= i < rows:
                want[j] = vals[i]
        assert torch.equal(out, want)
    finally:
        g.close()


def _wrapper(rows):
    qwen4_exp = pytest.importorskip("flliper.srt.models.qwen4_exp")
    from flliper.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod
    from flliper.srt.layers.vocab_parallel_embedding import VocabParallelEmbeddingShardIndices
    from flliper.srt.utils import set_weight_attrs
    from torch import nn

    weight = nn.Parameter(torch.empty((rows, DIM), dtype=torch.bfloat16), requires_grad=False)
    set_weight_attrs(weight, {"input_dim": 1, "output_dim": 0, "weight_loader": lambda *a, **k: None})
    si = VocabParallelEmbeddingShardIndices(
        padded_org_vocab_start_index=0, padded_org_vocab_end_index=rows,
        padded_added_vocab_start_index=rows, padded_added_vocab_end_index=rows,
        org_vocab_start_index=0, org_vocab_end_index=rows,
        added_vocab_start_index=rows, added_vocab_end_index=rows,
    )
    emb = SimpleNamespace(
        weight=weight, quant_config=None, enable_tp=True, use_attn_tp_group=False, tp_size=1,
        num_embeddings=rows, org_vocab_size=rows, padding_size=1, num_added_embeddings=0,
        use_presharded_weights=False, org_vocab_size_padded=rows, num_embeddings_padded=rows,
        shard_indices=si, embedding_dim=DIM, weight_scale=torch.ones(1, dtype=torch.bfloat16),
        quant_method=UnquantizedEmbeddingMethod(), num_embeddings_per_partition=rows,
        num_org_embeddings_per_partition=rows, num_added_embeddings_per_partition=0,
    )
    return qwen4_exp.Qwen4ExpPinnedHostEmbedding(emb, backend="checkpoint")


def test_attach_gguf_table_takes_the_pread_gather_under_the_same_switch(gguf_table, monkeypatch):
    monkeypatch.setenv(PT.PLE_CKPT_GATHER_ENV, "pread")
    monkeypatch.setenv("FLLIPER_QWEN4_PLE_PREFETCH_MIN_ROWS", "8")
    emb = _wrapper(53)
    emb.attach_gguf_table(gguf_table)
    try:
        assert isinstance(emb._ckpt_pread, PT.PleCheckpointPreadGather)

        # formhp-ggufdec-1031: the pread gather runs over the table's byte view inside _gather_gguf (the shared row path,
        # dequantise after it) -- the HMM kernel itself is what a prefill-sized gather must not reach
        import flliper.srt.models.qwen4_exp as Q4X

        class _Kernel:
            def __init__(self, hit=None):
                self.hit = hit

            def __getitem__(self, grid):
                def launch(*a, **k):
                    if self.hit is None:
                        raise AssertionError("a prefill-sized GGUF gather went to the HMM kernel")
                    self.hit.append(int(grid[0]))
                return launch

        monkeypatch.setattr(Q4X, "_gather_ple_embedding_from_shards_kernel", _Kernel())
        ids = torch.tensor([[3, 9, 52, 0, 17, 17, 44, 1, 2, 30]], dtype=torch.int64)
        out = emb.gather(ids)
        assert out.shape == (1, 10, DIM)
        assert torch.equal(out.view(10, DIM), gguf_table.lookup_cpu(ids.reshape(-1).numpy()))
        # below min_rows the kernel keeps the gather (decode / captured windows)
        hit = []
        monkeypatch.setattr(Q4X, "_gather_ple_embedding_from_shards_kernel", _Kernel(hit))
        emb.gather(torch.tensor([1, 2, 3], dtype=torch.int64))
        assert hit == [3]
    finally:
        emb._ckpt_pread.close()


def test_attach_gguf_table_default_switch_keeps_the_kernel(gguf_table, monkeypatch):
    monkeypatch.delenv(PT.PLE_CKPT_GATHER_ENV, raising=False)
    emb = _wrapper(53)
    emb.attach_gguf_table(gguf_table)
    assert emb._ckpt_pread is None
