# SPDX-License-Identifier: Apache-2.0
"""formhp-seats-1109 stage 4, point 1 (V21: an explicit bucket ladder, not 1..N): the default ladder, the gap check, and the PADDED-ROW MASK -- a bs that replays a
larger bucket runs padded rows, and they must route NO expert (``topk_ids = -1`` through ``num_token_non_padded``). The router is the real
``layers.moe.topk._mask_topk_ids_padded_region``; the fake router counts the experts a window touches."""

from __future__ import annotations

import types

import pytest
import torch

from flliper.srt import formhp_seats as FS
from test_formhp_seats_dyn_1109 import _clean  # noqa: F401  (the fixture)


def test_the_default_ladder_is_explicit_and_ends_at_the_cap():
    assert FS.default_ladder(6) == (1, 2, 3, 4, 5, 6)
    assert FS.default_ladder(8) == (1, 2, 3, 4, 5, 6, 7, 8)
    assert FS.default_ladder(16) == (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16)
    assert FS.default_ladder(32) == (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20, 24, 28, 32)
    assert FS.default_ladder(14) == (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14)  # the cap is always the top rung
    assert FS.ladder_gaps(FS.default_ladder(16), 16) == [9, 11, 13, 14, 15]
    assert FS.padded_bucket(9, FS.default_ladder(16)) == 10 and FS.padded_bucket(17, FS.default_ladder(16)) is None


def test_a_ladder_needs_the_mask_and_a_top_rung_at_the_cap():
    lad = FS.default_ladder(16)
    ok, why = FS.buckets_ok(lad, 16, mask_ok=False)
    assert not ok and "nothing masks them" in why
    ok, why = FS.buckets_ok(lad, 16, mask_ok=True)
    assert ok and "masked" in why
    assert FS.buckets_ok(lad[:-1], 16, mask_ok=True)[0] is False  # no bucket for a batch of 16
    assert FS.buckets_ok(list(range(1, 9)), 8, mask_ok=False)[0]  # gapless: no mask needed


def _server_args(monkeypatch, bs, cap):

    monkeypatch.setattr("flliper.srt.runtime_context.get_server_args", lambda: types.SimpleNamespace(cuda_graph_bs_decode=bs, max_running_requests=cap))
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", "D")
    FS._MASK["on"] = None


def test_the_mask_is_decided_once_from_the_boots_ladder_and_reaches_the_graph_buffers(monkeypatch):
    from flliper.srt.model_executor import forward_batch_info as fbi

    monkeypatch.setattr(FS, "MASK_WIRED", True)  # (review K5: the mask is wired only with its integration test; here the decision logic is tested as if it were)
    monkeypatch.setattr(fbi, "get_parallel", lambda: types.SimpleNamespace(moe_ep_size=1))
    _server_args(monkeypatch, list(FS.default_ladder(16)), 16)
    assert FS.padding_mask_on() is True and fbi.enable_num_token_non_padded() is True
    _server_args(monkeypatch, list(range(1, 9)), 8)
    assert FS.padding_mask_on() is False and fbi.enable_num_token_non_padded() is False  # gapless: the buffer is not even registered
    monkeypatch.setenv(FS.ENV, "0")
    _server_args(monkeypatch, list(FS.default_ladder(16)), 16)
    assert FS.padding_mask_on() is False  # the feature off: nothing changes
    monkeypatch.setattr(fbi, "get_parallel", lambda: types.SimpleNamespace(moe_ep_size=2))
    assert fbi.enable_num_token_non_padded() is True  # EP keeps its own reason


class FakeRouter:
    """What a window asks of the experts: every id >= 0 of every row (the door skips ids < 0)."""

    def __init__(self, n_experts=512, top_k=10, seed=0):
        self.n, self.k = n_experts, top_k
        self.g = torch.Generator().manual_seed(seed)

    def route(self, rows):
        return torch.stack([torch.randperm(self.n, generator=self.g)[: self.k] for _ in range(rows)]).to(torch.int32)

    @staticmethod
    def touched(topk):
        return set(int(x) for x in topk.reshape(-1).tolist() if int(x) >= 0)


@pytest.mark.parametrize("bs,bucket,tpb", [(9, 10, 8), (11, 12, 8), (13, 16, 8), (17, 20, 8), (25, 28, 8), (1, 1, 8)])
def test_padded_rows_route_no_expert_through_the_real_router_mask(bs, bucket, tpb):
    r = FakeRouter(seed=bs)
    rows_real, rows_all = bs * tpb, bucket * tpb
    topk = r.route(rows_all)
    real_experts = FakeRouter.touched(topk[:rows_real])
    padded_only = FakeRouter.touched(topk[rows_real:]) - real_experts
    FS.pad_mask_rows(topk, torch.tensor(rows_real, dtype=torch.int32))
    assert bool((topk[rows_real:] == -1).all()) and bool((topk[:rows_real] >= 0).all())
    assert FakeRouter.touched(topk) == real_experts  # the window asks exactly the real rows' experts
    if rows_all > rows_real:
        assert padded_only  # (without the mask the padded rows WOULD have added experts: the mutant below)


def test_mutant_without_the_mask_the_padded_rows_touch_extra_experts():
    r = FakeRouter(seed=3)
    topk = r.route(80)
    unmasked = FakeRouter.touched(topk)
    real = FakeRouter.touched(topk[:72])
    assert len(unmasked) > len(real)  # the cost the mask removes: experts nobody asked for load into the window
    FS.pad_mask_rows(topk, torch.tensor(72, dtype=torch.int32))
    assert FakeRouter.touched(topk) == real


def test_the_guard_checks_real_requests_only_a_padded_bucket_is_no_seat_overrun():
    from test_formhp_seats_cap8_1109 import _RealBoss, _runtime

    rt = _runtime(FS_cap=8, boss=_RealBoss(free=2000.0))
    rt.mapped_pairs = rt._cap_pairs = 3  # 8 seats mapped
    rt.alloc.set_zone_limit(9, 9, "hot")
    FS.install_buckets(list(FS.default_ladder(8)))
    FS.guard(None, types.SimpleNamespace(reqs=list(range(8))))
    with pytest.raises(FS.SeatOverrun):
        FS.guard(None, types.SimpleNamespace(reqs=list(range(9))))
