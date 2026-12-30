# SPDX-License-Identifier: Apache-2.0
"""formhp-swaproom-1027: the swap cascade's staging room never takes the driver's last MiB -- the allocator cache it counts is
handed back to the driver BEFORE the refill stream allocates.

Urgent 27.10.: formb92 (be9b7da1f9, boot_..._1027_085321) PDFLIP-VRAM-PEAK card_free_mib=3 (47 of 158
samples below 400); first at log line 3841 "phase=round ... card_free_start_mib=213 ... transient_mib=554" in the window of
"FORMHP-SWAP job=7 moves=614 ... stage_down_ms=602.3 stage_up_ms=220.9" while "CHUNK-FIT ... free 191 + cache 2241".
Cause: 7b5337f39 (formhp-swapbatch-1027) counts the GENERAL cache of the main stream as staging room; the staging tensors
are allocated on the cascade's refill stream (formhp-swap-stage thread), whose own pool cannot reuse those blocks -- the
allocator takes new segments until cudaMalloc fails at ~0 MiB driver-free, and only then releases cache and retries. In that
moment every non-torch allocation (saver cuMemCreate, peer copies, NCCL) runs into the 3 MiB.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt.layers.moe import formhp_swap_cascade as SC
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

MIB = 1 << 20
DEV = torch.device("cuda", 0)


@pytest.fixture
def card(monkeypatch):
    from flliper.srt.planner import graph_pool_ledger as gpl

    st = {"free": 191 * MIB, "reserved": 40000 * MIB, "allocated": 40000 * MIB - 2241 * MIB, "priv": 623 * MIB, "trims": 0}

    def empty_cache():
        st["trims"] += 1
        released = st["reserved"] - st["allocated"] - st["priv"]
        st["free"] += released
        st["reserved"] -= released

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev=None: (st["free"], 32111 * MIB))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda dev=None: st["reserved"])
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda dev=None: st["allocated"])
    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)
    monkeypatch.setattr(gpl, "last_private_free_or_none", lambda: st["priv"])
    monkeypatch.setattr(SC, "_corridor_floor_bytes", lambda: 1104 * MIB)
    SC._SWAPROOM["t"] = 0.0
    return st


def test_formb92_cache_room_is_handed_to_the_driver_first_and_the_line_holds(card):
    room = SC.staging_room_bytes(DEV)
    assert card["trims"] == 1
    # the room is driver-backed now: a staging of that size leaves the hard line + the decode's reserve free
    assert room > 0 and card["free"] - room >= (SC.SWAP_HARD_MIB + SC.SWAP_DECODE_RESERVE_MIB) * MIB


def test_driver_free_enough_never_trims(card):
    card["free"] = 4000 * MIB
    room = SC.staging_room_bytes(DEV)
    assert card["trims"] == 0 and room == 4000 * MIB - 1104 * MIB


def test_the_trim_is_rate_limited_and_meanwhile_only_driver_free_counts(card):
    SC.staging_room_bytes(DEV)
    card["free"] = 191 * MIB
    card["reserved"] += 2000 * MIB  # the cache grew again at once
    room = SC.staging_room_bytes(DEV)
    assert card["trims"] == 1 and room == max(0, min(SC.SWAP_SOFT_MIB * MIB, 191 * MIB - SC.SWAP_HARD_MIB * MIB))
