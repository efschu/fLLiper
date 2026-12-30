# SPDX-License-Identifier: Apache-2.0
"""v100lend-peer-1110 step 5 (contract P3): the ingest's slot state LENT in BOTH ingests (``formhp_arena_1cat`` for NVFP4, ``formhp_arena_1cat_raw`` for the other formats).
A LENT slot is not FREE (a LAND never picks it, a write into it is refused by name), holds no expert (``holds`` / ``local_of`` / ``sync_g2l`` skip it), and the tail API
(``tail_occupancy`` / ``lend_tail`` / ``return_tail``) is the guard of the lender. CPU only (a bare slot table; the scenarios run the real lender over a fake VMM driver)."""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import os

import numpy as np
import pytest
import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import flliper.srt.mem_cache.kv_vmm_backing as KV  # noqa: E402
from flliper.srt import formhp_peer_rows as PR  # noqa: E402
from flliper.srt.layers.moe import formhp_arena_1cat as ING  # noqa: E402
from flliper.srt.layers.moe import formhp_arena_1cat_raw as RAW  # noqa: E402

import v100lend_scenarios as S  # noqa: E402


# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_lent_slots_take_no_land_hold_no_expert_and_a_write_is_refused_by_name():
    S.scn_lent_slots_take_no_land_and_hold_no_expert(KV, PR, ING)


@pytest.mark.parametrize("mod", [ING, RAW], ids=["ingest", "ingest_raw"])
def test_both_ingests_share_the_lent_state_and_the_tail_api(mod):
    assert mod.LENT == 3 and (mod.FREE, mod.LANDED, mod.LIVE) == (0, 1, 2)
    cls = mod.V100Ingest if mod is ING else mod.V100RawIngest
    ing = object.__new__(cls)
    ing.cap, ing.owner, ing.state = {0: 8}, {0: np.array([0, 1, 2, -1, -1, -1, -1, -1], np.int32)}, {0: np.array([2, 2, 1, 0, 0, 0, 0, 0], np.int8)}
    assert ing.tail_occupancy(0, 2, 8) == [(2, 1, 2)] and ing.tail_occupancy(0, 3, 8) == []
    with pytest.raises(mod.V100IngestError):
        ing.lend_tail(0, 2, 8)                       # slot 2 is LANDED: nothing changes
    assert list(ing.state[0]) == [2, 2, 1, 0, 0, 0, 0, 0]
    assert ing.lend_tail(0, 3, 8) == 5 and list(ing.state[0][3:]) == [3] * 5 and ing.lend_tail(0, 3, 8) == 0
    assert ing.free_slots(0) == [] and ing.holds(0) == [0, 1, 2] and ing.local_of(0, 1) == 1
    assert ing.return_tail(0, 3, 8) == 5 and ing.free_slots(0) == [3, 4, 5, 6, 7]


def test_sync_g2l_never_indexes_the_tier_map_with_a_lent_slot():
    """A LENT slot has owner -1: ``tier_of[L, -1]`` would read the last expert's tier. The raw ingest's CPU-capable ``sync_g2l`` skips it."""
    ing = object.__new__(RAW.V100RawIngest)
    ing.E, ing.dev = 8, torch.device("cpu")
    ing.owner = {0: np.array([1, 2, -1, -1], np.int32)}
    ing.state = {0: np.array([RAW.LANDED, RAW.LIVE, RAW.LENT, RAW.FREE], np.int8)}
    import types
    ing.x = types.SimpleNamespace(g2l=torch.full((1, 8), -1, dtype=torch.int32), li={0: 0})
    tier_of = np.zeros((1, 8), np.int64)
    tier_of[0, 7] = 4
    ing.sync_g2l([0], tier_of, 4)
    assert ing.x.g2l[0].tolist() == [-1] * 8 and list(ing.state[0]) == [RAW.LANDED, RAW.LANDED, RAW.LENT, RAW.FREE]
