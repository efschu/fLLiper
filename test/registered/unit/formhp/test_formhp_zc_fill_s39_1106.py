# SPDX-License-Identifier: Apache-2.0
"""§39: ``ZcHost.row_rewritten`` writes the owner / staged tables with element fills on the current stream (no CPU scalar tensor, no
pageable H2D, no sync per element) and fences once per rewrite batch (230do py-spy: ``row_rewritten -> THPVariable_setitem ->
copy_kernel_cuda -> cudaStreamSynchronize`` on formhp-round-side; 230dn job 15: commit_cpu_register 79.7 ms)."""

import inspect
import types

import numpy as np
import pytest
import torch

from flliper.srt.layers.moe import formhp_zc as zc


class _Stream:
    def __init__(self):
        self.syncs = 0

    def synchronize(self):
        self.syncs += 1


@pytest.fixture
def host(monkeypatch):
    for k in zc.REWRITE_STATS:
        zc.REWRITE_STATS[k] = 0
    zc._TL.__dict__.clear()
    h = zc.ZcHost.__new__(zc.ZcHost)
    h.L, h.R = 3, 5
    h.stats = {"rewritten": 0}
    h.owner_h = np.full((3, 5), 2, np.int8)              # owned by a card
    h.owner = torch.full((3, 5), 2, dtype=torch.int8)
    h.ok_h = np.ones((3, 5), bool)
    h.zc_ok = torch.ones((3, 5), dtype=torch.int8)
    h._zcok_t, h._push_ev, h._pushing, h._late = torch.ones((3, 5), dtype=torch.int8), None, False, set()
    h._dirty_rows = set()
    h.share = None
    monkeypatch.setattr(zc, "_INSTALLED", h)
    return h


def _row(l, r):
    return types.SimpleNamespace(_zc_lr=(l, r), sg=1.0, su=1.0, sd=1.0)


def test_the_values_are_the_old_setitems_and_no_scalar_setitem_is_left(host):
    zc.row_rewritten(_row(1, 2))
    assert int(host.owner[1, 2]) == zc.OWNER_CPU and int(host.zc_ok[1, 2]) == 0
    assert int(host.owner[0, 0]) == 2 and int(host.zc_ok[0, 0]) == 1      # nothing else touched
    src = inspect.getsource(zc.ZcHost.row_rewritten)
    assert "self.owner[l, r] =" not in src and "self.zc_ok[l, r] =" not in src
    assert zc.REWRITE_STATS["fills"] == 2


def test_cuda_fills_are_fenced_once_per_batch_and_once_per_lone_row(host, monkeypatch):
    s = _Stream()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: s)
    cuda_like = []

    class _T:
        is_cuda = True
        device = "cuda:0"

        def __getitem__(self, idx):
            return types.SimpleNamespace(fill_=lambda v: cuda_like.append((idx, v)))

    host.owner, host.zc_ok = _T(), _T()
    zc.rewrite_batch_begin()
    for r in range(4):
        zc.row_rewritten(_row(0, r))
    assert s.syncs == 0                                     # inside the batch: no fence yet
    zc.rewrite_batch_end()
    assert s.syncs == 1 and len(cuda_like) == 8              # 4 rows x (owner + zc_ok), ONE fence
    host.owner_h[:] = 2
    zc.row_rewritten(_row(2, 1))                            # outside a batch: complete on return, like the old copy
    assert s.syncs == 2


def test_batched_fences_even_when_the_body_raises(host, monkeypatch):
    s = _Stream()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: s)

    @zc.batched
    def boom():
        zc._TL.pending = s
        raise RuntimeError("x")

    with pytest.raises(RuntimeError):
        boom()
    assert s.syncs == 1 and zc._TL.depth == 0 and zc.batched(boom) is boom


def test_the_row_loops_are_batched():
    from flliper.srt import formhp_kv_elastic as ke
    from flliper.srt import formhp_room_copy as rc
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    for fn in (sc.CascadeSwapDriver._commit_flip, sc.HostSwapStore.write_cpu_rows, rc.RoomRamCopy._adopt_items,
               rc.RoomRamCopy.side_adopt, rc.RoomRamCopy.side_apply, ke.HostKvElastic._ahead_adopt_items):
        assert getattr(fn, "_zc_batched", False), fn
