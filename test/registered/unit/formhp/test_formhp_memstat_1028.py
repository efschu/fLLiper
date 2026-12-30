# SPDX-License-Identifier: Apache-2.0
"""formhp-memstat-1028: the swap staging reads the allocator's cache bytes from ONE raw stats call. CPU only.

torch.cuda.memory_reserved() and memory_allocated() each run memory_stats(), which flattens the nested stats dict in Python
(_recurse_add_to_result) with the GIL held. py-spy formb169 (pyspy_tp0_bs1_169) formhp-swap-stage thread: staging_room_bytes
4.8 % inclusive, memory_stats 1.7 %, empty_cache 2.4 % -- once per staging batch and lane, beside the decode's scheduler
thread (formb170 bs6: GIL wait 6.4 ms a round, swap-thread CPU 15.2 ms).

Pinned: the general-cache reader (staging_room_bytes) and the peer's free-byte reader take one raw call and never
memory_stats; the value is reserved - allocated as before; a failing raw call falls back to the public readers.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

RES, ALLOC, SPLIT = 7 << 30, 5 << 30, 1 << 29


@pytest.fixture
def stats(monkeypatch):
    calls = {"raw": 0, "flat": 0}

    def raw(idx):
        calls["raw"] += 1
        return {"reserved_bytes": {"all": {"current": RES}}, "allocated_bytes": {"all": {"current": ALLOC}}, "inactive_split_bytes": {"all": {"current": SPLIT}}}

    def flat(device=None):
        calls["flat"] += 1
        return {"reserved_bytes.all.current": RES, "allocated_bytes.all.current": ALLOC, "inactive_split_bytes.all.current": SPLIT}

    monkeypatch.setattr(torch._C, "_cuda_memoryStats", raw, raising=False)
    monkeypatch.setattr(torch.cuda, "memory_stats", flat)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda d=None: flat(d)["reserved_bytes.all.current"])
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda d=None: flat(d)["allocated_bytes.all.current"])
    return calls


def test_repro_formb169_the_general_cache_is_one_raw_call_not_two_flattened_stats(stats, monkeypatch):
    from flliper.srt.planner import graph_pool_ledger as gpl

    monkeypatch.setattr(gpl, "last_private_free_or_none", lambda: 1 << 30)
    got = sc._general_cache_bytes(torch.device("cuda", 0))
    assert got == RES - ALLOC - (1 << 30)
    assert stats == {"raw": 1, "flat": 0}, stats  # before: raw 0, flat 2 (memory_reserved + memory_allocated)


def test_the_peer_free_bytes_read_one_raw_call(stats, monkeypatch):
    from flliper.srt.layers.moe import formhp_peer_cold as pcd

    obj = SimpleNamespace(mem_fn=None, cuda=True, device=torch.device("cuda", 0))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d=None: (3 << 30, 32 << 30))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert pcd.PeerColdExecutor._avail_bytes(obj) == (3 << 30) + RES - ALLOC - SPLIT      # nemochonk-1223: what lies beside live blocks stays (formhp_card_room)
    assert stats == {"raw": 1, "flat": 0}, stats


def test_a_failing_raw_call_falls_back_to_the_public_readers(stats, monkeypatch):
    def boom(idx):
        raise RuntimeError("no raw stats")

    monkeypatch.setattr(torch._C, "_cuda_memoryStats", boom, raising=False)
    assert sc.alloc_cache_bytes(torch.device("cuda", 0)) == RES - ALLOC
    assert stats["flat"] == 2
