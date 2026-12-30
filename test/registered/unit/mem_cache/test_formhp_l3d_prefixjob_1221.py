# SPDX-License-Identifier: Apache-2.0
"""line l3 + pd-v100 (before the device): after an L3D hit the request may go to the V100 group as a PREFIX job
while D decodes -- P then reads the K/V of [0, p) from the SHARED host copy (variant S: formhp_kvstream's host copy itself is a file in
/dev/shm, formhp_pdv100_kvshm), only the index keys and the GDP anchor come from rank 0's package (the card). The restore must therefore
write the K/V rows into that host copy, not into a device-only pool tensor: here a restarted server's host copy is a shared mapping, the
restore runs from the disk, the next prompt is what _eligible takes as a PREFIX job, and a SECOND mapping of the same files (a V100
process's own) reads the session's bytes at the job's prefix rows. Mutant: the restore writing into a private copy -- caught. CPU only."""
from __future__ import annotations

import pytest

import test_formhp_l3d_1221 as T
from flliper.srt import formhp_l3d as L3
from flliper.srt import formhp_pdv100_adopt as AD
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _no_tier_left_behind():
    L3._reset_for_tests()
    yield
    L3._reset_for_tests()


def _shared_streams(monkeypatch, dirpath):
    """Variant S (pd-v100 B2): every K/V layer's host copy is a shared file mapping (formhp_pdv100_kvshm.Region -- the buffer
    formhp_kvstream._host_copy_alloc hands the stream when FLLIPER_PDV100_KVSHM is set). -> the regions in the order they are made."""
    import os
    import types

    import torch

    from flliper.srt import formhp_pdv100_kvshm as KVS

    regions = []

    def make(rows):
        n = len(regions)
        rk = KVS.Region(os.path.join(dirpath, f"pdv100-kvhost-{n}-k.kv"), rows * T.ROW_KV, create=True)
        rv = KVS.Region(os.path.join(dirpath, f"pdv100-kvhost-{n}-v.kv"), rows * T.ROW_KV, create=True)
        regions.append((rk, rv, rows))
        return types.SimpleNamespace(host_k=rk.t.view(rows, T.ROW_KV), host_v=rv.t.view(rows, T.ROW_KV), row_bytes=T.ROW_KV,
                                     arena_k=torch.zeros((1,), dtype=torch.uint8))

    monkeypatch.setattr(T, "_Stream", make)
    return regions


def _restored_prefix_job(monkeypatch, tmp_path, mutant=None):
    """A session persisted on boot 1; boot 2 (its host copy shared: variant S) restores it from the disk at the next prompt's arrival; that
    prompt is what the group takes as a PREFIX job (_eligible). -> (server 2, the prompt, the job's prefix rows, P's mappings of boot 2's
    host copy: [(K, V)] per layer, opened anew from the files as a V100 process attaches them)."""
    from types import SimpleNamespace

    from flliper.srt import formhp_pdv100_kvshm as KVS

    shm = tmp_path / "shm"
    shm.mkdir()
    root = tmp_path / "l3" / "nc-direct"
    (tmp_path / "l3").mkdir()
    regions = _shared_streams(monkeypatch, str(shm))
    _s1, prompt, out, _states = T._session(monkeypatch, root)
    s2 = T._Server(monkeypatch, root)
    mine = regions[T.LAYERS: 2 * T.LAYERS]                                   # boot 2's layers
    assert len(mine) == T.LAYERS and all(st.host_k.data_ptr() == rk.ptr for st, (rk, _rv, _n) in
                                         zip(s2.kv.full_kv_pool.layer_streams, mine))
    p_view = [(KVS.Region(rk.path, rk.nbytes, create=False).t.view(n, T.ROW_KV), KVS.Region(rv.path, rv.nbytes, create=False).t.view(n, T.ROW_KV))
              for rk, rv, n in mine]
    if mutant is not None:
        mutant(s2)
    nxt = list(prompt) + list(out) + [7001 + i for i in range(40)]
    _req, _lk, rj = s2.arrive_and_restore("b-arrive", nxt)
    assert rj is not None and rj.ok, rj and rj.why
    monkeypatch.setattr(AD, "PREFIX_MIN", 16)
    why, m = AD._eligible(s2.sched, SimpleNamespace(rid="px", origin_input_ids=list(nxt), multimodal_inputs=None, return_logprob=False,
                                                    extra_key=None))
    assert why is None and m is not None, why
    p = len(m.device_indices)
    assert p == rj.d and AD._anchor_of(m.last_device_node) is not None      # a PREFIX job: [0, p) cached, its node holds the anchor
    return s2, nxt, [int(x) for x in m.device_indices[:p].tolist()], p_view


def _p_reads_the_session(s2, nxt, rows, p_view):
    """What the stages read for [0, p): K / V from the shared host copy (their own mapping), the index keys from rank 0's package (the
    card's index buffers at the rows) -- each the bytes boot 1's forward wrote for that position."""
    for layer, (pk, pv) in enumerate(p_view):
        for pos, slot in enumerate(rows):
            assert bytes(pk[slot].numpy()) == bytes(T._pattern(layer, pos, nxt[pos], 0, T.ROW_KV)), ("K", layer, pos, slot)
            assert bytes(pv[slot].numpy()) == bytes(T._pattern(layer, pos, nxt[pos], 1, T.ROW_KV)), ("V", layer, pos, slot)
            assert bytes(s2.kv.index_k_buffer_pool[layer][slot].numpy()) == bytes(T._pattern(layer, pos, nxt[pos], 2, T.ROW_IDX))


def test_after_a_restore_the_prefix_jobs_rows_are_in_the_shared_host_copy(monkeypatch, tmp_path):
    """After an L3D hit the request goes as a PREFIX job while D decodes; P reads the K/V of [0, p) from the SHARED
    host copy (variant S, /dev/shm/pdv100-kvhost-*), only the index keys and the GDP anchor come from rank 0's package. The restore writes
    the K/V rows into the stream's host copy itself (formhp_l3d: kbase / vbase = every layer's host_k / host_v -- in variant S the shared
    mapping, one storage) and drops their ring blocks; so a process that maps the same files reads the session's bytes."""
    s2, nxt, rows, p_view = _restored_prefix_job(monkeypatch, tmp_path)
    _p_reads_the_session(s2, nxt, rows, p_view)


def test_mutant_a_restore_into_a_private_copy_leaves_p_old_bytes(monkeypatch, tmp_path):
    """The case pd-v100 named: a restore that writes K / V somewhere else than the shared host copy (here: a private buffer of the same
    shape) -- P would compute the rest on old bytes; the check above catches it."""
    import numpy as np

    from flliper.srt.mem_cache.storage.file import l3d_native as nat

    keep = []

    def private(s2):
        bufs = [np.zeros(tuple(st.host_k.shape), dtype=np.uint8) for st in s2.kv.full_kv_pool.layer_streams for _ in (0, 1)]
        keep.append(bufs)
        s2.l3.kbase = nat.u64_array([int(b.ctypes.data) for b in bufs[0::2]])
        s2.l3.vbase = nat.u64_array([int(b.ctypes.data) for b in bufs[1::2]])

    s2, nxt, rows, p_view = _restored_prefix_job(monkeypatch, tmp_path, mutant=private)
    with pytest.raises(AssertionError):
        _p_reads_the_session(s2, nxt, rows, p_view)
