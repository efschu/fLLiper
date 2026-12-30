# SPDX-License-Identifier: Apache-2.0
"""formhp-pincopy-1107 (S-E3 LENT tier, Sitz K): the tier code of a lent expert and its classification, CPU only (Triton under TRITON_INTERPRET=1).

FINDING pinned here: the code the interface drafted (LENT = 4) is the first V100's partner code (``peer_tier(2)`` = 4, the x4 is 5); the LENT code is the first code
AFTER the last partner (``lent_tier``): 4 with the two-3080 pair, 6 with four partners. The classify kernels' per-tier rows (``n_tiers_of``) grow by exactly one row,
and only when the map's lend feature is built (``lent_enabled``). While no cell is lent (``lent_active`` False) the classification is what it always was.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_placement as fp  # noqa: E402
from flliper.srt.layers.moe import formhp_classify_kernel as ck  # noqa: E402
from flliper.srt import formhp_worker_forward as fw  # noqa: E402
from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=40, suite="base-a-test-cpu")


def _map(n_peers=2, L=3, E=16, seed=0):
    """A map with host / partner / cpu cells (a random permutation per layer) and, for the lent tests, cells set to the lent code afterwards."""
    rng = np.random.default_rng(seed)
    tier_of = np.full((L, E), fp.TIER_CPU, np.uint8)
    slot_of = np.full((L, E), -1, np.int16)
    cpu_row = np.full((L, E), -1, np.int32)
    tiers = fp.gpu_tiers(n_peers)
    for layer in range(L):
        order = rng.permutation(E)
        for i, t in enumerate(tiers):
            chunk = order[i * 2:(i + 1) * 2]
            tier_of[layer, chunk] = t
            slot_of[layer, chunk] = np.arange(len(chunk), dtype=np.int16)
        cold = order[len(tiers) * 2:]
        cpu_row[layer, cold] = np.arange(cold.size, dtype=np.int32)
    return ExpertTierMap(torch.from_numpy(tier_of), torch.from_numpy(slot_of), torch.from_numpy(cpu_row), device="cpu", n_peers=n_peers)


def _lend(tm, cells):
    """Turn (layer, expert) cells into LENT cells in place: tier = lent code, the slot stays (the band slot), no CPU row."""
    for l, e in cells:
        tm.tier_of[l, e] = tm.lent_code
        tm.cpu_row[l, e] = -1
        if int(tm.slot_of[l, e]) < 0:
            tm.slot_of[l, e] = 5
    tm.lent_enabled = tm.lent_active = True


def test_the_lent_code_is_the_first_code_after_the_last_partner_not_4_in_the_five_card_form():
    assert fp.lent_tier(2) == 4 and fp.lent_tier(3) == 5 and fp.lent_tier(4) == 6      # 4 partners: 3080, 3080, V100 x16 = 4, V100 x4 = 5 -> LENT 6
    assert fp.peer_tier(2) == 4 and fp.peer_tier(3) == 5                              # the collision: 4 and 5 are the V100s' codes
    for n in range(2, 12):
        assert fp.lent_tier(n) not in set(fp.gpu_tiers(n)) | {fp.TIER_CPU, 255}
        assert fp.peer_seat(fp.lent_tier(n)) is None or fp.peer_seat(fp.lent_tier(n)) >= n            # never an existing seat's code
    assert _map(2).lent_code == 4 and _map(4).lent_code == 6


def test_without_a_lent_cell_the_classification_is_exactly_as_before():
    tm = _map(4)
    ids = torch.arange(16, dtype=torch.int64).reshape(4, 4)
    cls = tm.classify(1, ids)
    assert set(cls.masks) == {*tm.tiers} and not tm.lent_active
    assert torch.stack(list(cls.masks.values())).sum(0).eq(1).all()
    assert (tm.tier_capacities().keys()) == set(tm.tiers)


def test_a_lent_cell_has_its_own_mask_a_strict_partition_and_lent_ids():
    tm = _map(4)
    _lend(tm, [(1, 0), (1, 3), (1, 9)])
    ids = torch.tensor([[0, 3, 5], [9, 12, 1], [-1, 3, 7]], dtype=torch.int64)
    cls = tm.classify(1, ids)
    assert tm.lent_code in cls.masks and set(cls.masks) == {*tm.tiers, tm.lent_code}
    assert torch.stack([cls.masks[t] for t in sorted(cls.masks)]).sum(0)[ids >= 0].eq(1).all()      # strict partition (the masked -1 lookup is in no mask)
    want = torch.tensor([[0, 3, -1], [9, -1, -1], [-1, 3, -1]], dtype=torch.int64)
    assert torch.equal(cls.lent_ids(ids, tm.lent_code).long(), want)
    assert torch.equal(tm.lent_lookups(1, ids).long(), want)                           # the direct lookup (2 device ops) agrees
    assert torch.equal(tm.lent_lookups(0, ids).long(), torch.full_like(ids, -1))        # layer 0 has no lent cell
    # a lent lookup is in no host / partner / cpu mask: the fused host classify (HOST + CPU only) never sees it, the door never gets it
    for t in tm.tiers:
        assert not (cls.masks[t] & cls.masks[tm.lent_code]).any()


def test_n_tiers_of_grows_by_exactly_one_row_and_only_when_the_lend_feature_is_built():
    for n_peers, base in ((2, 4), (4, 6)):
        tm = _map(n_peers)
        assert ck.n_tiers_of(tm) == base
        tm.lent_enabled = True
        assert ck.n_tiers_of(tm) == tm.lent_code + 1 == base + 1


@pytest.mark.parametrize("n_peers", [2, 4])
def test_the_triton_kernel_carries_the_lent_row_bit_identical_to_the_reference(n_peers):
    tm = _map(n_peers, L=2, E=16)
    _lend(tm, [(0, 2), (0, 7), (1, 4)])
    rng = np.random.default_rng(9)
    for layer in (0, 1):
        ids = torch.from_numpy(rng.integers(0, 16, size=(6, 3))).to(torch.int64)
        got, ref = ck.classify_triton(tm, layer, ids), ck.classify_reference(tm, layer, ids)
        for f in got.__dataclass_fields__:
            a, b = getattr(got, f), getattr(ref, f)
            assert a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b), f
        lent = tm.lent_code
        assert int(got.ids_by_tier.shape[0]) == lent + 1
        lane = got.ids_by_tier[lent]
        sel = tm.tier_of[layer][ids] == lent
        assert torch.equal(lane[sel], tm.slot_of[layer][ids][sel].to(torch.int32))      # the lane holds the BAND slot of each lent lookup, -1 elsewhere
        assert bool((lane[~sel] == -1).all())


def test_the_worker_streams_the_lent_share_only_when_active_and_names_a_missing_branch():
    class TM:
        lent_active = False

        def lent_lookups(self, layer, ids):
            return torch.where(ids == 3, ids, torch.full_like(ids, -1))

    class CS:
        def call_lent(self, layer, h, lent_ids, w):
            return torch.full((h.shape[0], h.shape[1]), float((lent_ids >= 0).sum()))

    obj = type("W", (), {})()
    obj.tier_map, obj.cold_stream = TM(), CS()
    h, ids, w = torch.zeros(2, 4), torch.tensor([[3, 4], [3, 3]], dtype=torch.int32), torch.ones(2, 2)
    assert fw.FormhpHostRuntime._stream_lent(obj, 0, h, ids, w, 2, 4) is None             # inactive: nothing runs, no cost beyond one attribute read
    obj.tier_map.lent_active = True
    out = fw.FormhpHostRuntime._stream_lent(obj, 0, h, ids, w, 2, 4)
    assert float(out[0, 0]) == 3.0
    obj.cold_stream = object()
    with pytest.raises(fw.FormhpColdTierUnavailable, match="no pinned-copy branch"):
        fw.FormhpHostRuntime._stream_lent(obj, 0, h, ids, w, 2, 4)
