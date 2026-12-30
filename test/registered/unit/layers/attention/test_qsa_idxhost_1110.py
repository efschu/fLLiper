# SPDX-License-Identifier: Apache-2.0
"""formhp-pfgap-1110, the QSA indexer's host gap in the prefill pass (other_between_wait_ms 160-270 ms at 1-4k rows).

Boot ``boot_..._d15fc67a69_1110_070347`` FORMHP-PFDENSE (per decoder-layer child of the host's model, card ms / host ms, medians over the
sampled passes): rows 1024-4095 (n=23) ``attn.indexer`` card 30 / host 334 ms (host - card = +272), rows >= 4096 (n=16) 47 / 416; every
other component's host time is at or below its card time. ``QSAIndexerMetadata.get_prefill_mqa_inputs`` ran ``sequence_lengths.tolist()``
(device tensor) once per QSA layer = a device sync: the host waited for every kernel queued before it, then the card idled while the host
built the indexer's launches. The lengths are the batch's host mirror (qsa_forward_lens, already read for ``max_length``), and the packed
compressed-key slots do not depend on the layer. CPU only, plain pytest, never -n."""

from __future__ import annotations

import inspect
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.attention.qsa import metadata as M  # noqa: E402
from flliper.srt.layers.attention.qsa.metadata import QSAIndexerMetadata  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

RATIO, CPS, DH = 4, 2, 16
LENS = [44, 23, 3]  # the third has no complete block


def _md(host=True, plan=True, lens=LENS, layers=3):
    g = torch.Generator().manual_seed(5)
    page = CPS * RATIO
    bufs = [torch.randn(40 * CPS, 1, DH, generator=g).to(torch.bfloat16) for _ in range(layers)]
    pool = types.SimpleNamespace(qsa_compressed_page_size=CPS, qsa_index_kv_heads=1, qsa_index_head_dim=DH,
                                 get_qsa_compressed_k_buffer=lambda layer: bufs[layer])
    perm = torch.randperm(40, generator=g)
    table = torch.full((len(lens), 64), -1, dtype=torch.int32)
    for b, L in enumerate(lens):
        pages = perm[b * 6:(b + 1) * 6]
        for t in range(L):
            table[b, t] = int(pages[t // page]) * page + t % page
    positions = torch.cat([torch.arange(max(0, L - 12), L) for L in lens])
    seq_ids = torch.cat([torch.full((min(12, L),), i, dtype=torch.int32) for i, L in enumerate(lens)])
    kw = dict(sequence_lengths_cpu=tuple(lens), prefill_plan={}) if host else {}
    if not plan:
        kw.pop("prefill_plan", None)
    md = QSAIndexerMetadata(sequence_lengths=torch.tensor(lens, dtype=torch.int32), token_to_batch_idx=seq_ids, token_slot_table=table,
                            out_cache_loc=torch.zeros(1, dtype=torch.int64), token_to_kv_pool=pool, compress_ratio=RATIO, block_topk=2, **kw)
    return md, positions


@pytest.fixture(autouse=True)
def _stats():
    for k in M._PLAN_STATS:
        M._PLAN_STATS[k] = 0
    yield


def test_the_gather_is_bit_identical_to_the_per_layer_build():
    new, pos = _md(host=True)
    old, _ = _md(host=False)
    for layer in range(3):
        a = new.get_prefill_mqa_inputs(layer, pos)
        b = old.get_prefill_mqa_inputs(layer, pos)
        assert all(torch.equal(x, y) for x, y in zip(a, b)), layer
    assert a[0].shape[0] == (44 // RATIO) + (23 // RATIO)


def test_repro_the_old_build_reads_the_device_lengths_once_per_layer():
    """RED before: the device tensor's tolist() ran in every layer's gather."""
    seen = []
    orig = torch.Tensor.tolist

    def spy(self):
        seen.append(self.is_floating_point() or self.dtype)
        return orig(self)

    torch.Tensor.tolist = spy
    try:
        old, pos = _md(host=False)
        for layer in range(3):
            old.get_prefill_mqa_inputs(layer, pos)
        n_old = len(seen)
        seen.clear()
        new, pos = _md(host=True)
        for layer in range(3):
            new.get_prefill_mqa_inputs(layer, pos)
        n_new = len(seen)
    finally:
        torch.Tensor.tolist = orig
    assert n_old == 3 and n_new == 0, (n_old, n_new)  # no device read per layer with the host lengths


def test_the_slots_are_built_once_per_forward_and_reused_by_every_layer():
    md, pos = _md()
    for layer in range(3):
        md.get_prefill_mqa_inputs(layer, pos)
    assert M._PLAN_STATS["built"] == 1 and M._PLAN_STATS["reused"] == 2 and M._PLAN_STATS["synced"] == 0
    assert md.prefill_plan["locs"].numel() == (44 // RATIO) + (23 // RATIO)


def test_a_metadata_without_a_plan_builds_per_call_but_still_without_the_device_read():
    md, pos = _md(host=True, plan=False)
    for layer in range(3):
        md.get_prefill_mqa_inputs(layer, pos)
    assert M._PLAN_STATS["built"] == 3 and M._PLAN_STATS["reused"] == 0 and M._PLAN_STATS["synced"] == 0


def test_the_plan_is_not_reused_for_other_lengths_or_another_slot_table():
    md, pos = _md()
    md.get_prefill_mqa_inputs(0, pos)
    import msgspec

    # a copy that shares the plan dict but not the batch
    other = msgspec.structs.replace(md, sequence_lengths_cpu=(40, 23, 3), token_slot_table=md.token_slot_table.clone())
    other.get_prefill_mqa_inputs(0, pos)
    assert M._PLAN_STATS["built"] == 2 and M._PLAN_STATS["reused"] == 0


def test_no_complete_block_gives_the_empty_keys():
    md, pos = _md(lens=[3, 2])
    keys, starts, ends, _ = md.get_prefill_mqa_inputs(0, pos)
    assert keys.shape == (0, 1, DH)


def test_a_simple_namespace_metadata_still_works():
    """test_qsa_phase_kernels_1029 calls the unbound method with a SimpleNamespace: no new fields."""
    md, pos = _md(host=False)
    ns = types.SimpleNamespace(token_to_kv_pool=md.token_to_kv_pool, compress_ratio=RATIO, sequence_lengths=md.sequence_lengths,
                               token_slot_table=md.token_slot_table, token_to_batch_idx=md.token_to_batch_idx)
    a = QSAIndexerMetadata.get_prefill_mqa_inputs(ns, 0, pos)
    b = md.get_prefill_mqa_inputs(0, pos)
    assert all(torch.equal(x, y) for x, y in zip(a, b))


def test_the_backend_hands_the_host_lengths_and_a_plan_to_the_extend_metadata():
    from flliper.srt.layers.attention import qwen_sparse_attn_backend as B

    src = inspect.getsource(B.QwenSparseAttnBackend._metadata_from_forward_batch)
    assert "seq_lens_host = tuple(int(x) for x in qsa_forward_lens(forward_batch)[:batch_size])" in src
    assert "sequence_lengths_cpu=seq_lens_host" in src and "prefill_plan={} if seq_lens_host is not None else None" in src
    assert src.index("forward_batch.forward_mode.is_extend()") < src.index("seq_lens_host = tuple(")  # extend batches only


def test_the_gather_source_reads_no_device_lengths_when_the_host_ones_are_there():
    src = inspect.getsource(M._prefill_key_slots)
    assert "host = getattr(md, \"sequence_lengths_cpu\", None)" in src and "sequence_lengths.tolist()" in src
    assert src.index("if host is not None:") < src.index("sequence_lengths.tolist()")
