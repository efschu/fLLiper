"""formhp-bs32-hf7d5-1112 (review of 3c1194c480 = sitze2 K2): the returnable torch cache the plan check counts is the GENERAL cache only.

``empty_cache`` hands back the unused cache of the general pool, never the free blocks of private CUDA-graph / MemPool pools nor the kept free bytes of the held pass pools. The first
form of K2 subtracted the pass pools only (``kept_free_bytes``) and over-counted by the graph-private share (up to ~2 GiB): ``_phys_fits`` answered "fits" and the map then found no
room (MAP FAILED loops, starving seats). Now the figure is ``formhp_chunk_fit.general_cache_bytes`` (the one ``ChunkFit.decide`` counts)."""
from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_sitze2k_1111 as K  # noqa: E402
from flliper.srt import formhp_chunk_fit as CF  # noqa: E402
from flliper.srt import formhp_seats as FS  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

MIB = 1 << 20


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    FS._WARM.update(pending=False, over=False, peak=0)
    yield
    FS._WARM.update(pending=False, over=False, peak=0)
    FS.install(None)


def _cuda(monkeypatch, reserved_mib, allocated_mib, private_free_mib):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a, **k: int(reserved_mib) * MIB)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a, **k: int(allocated_mib) * MIB)
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda *a, **k: {"inactive_split_bytes.all.current": 0})      # nothing beside live blocks (test_formhp_seat_cache_1223: what lies there stays)
    monkeypatch.setattr(CF, "graph_private_free_bytes", lambda: int(private_free_mib) * MIB)


def test_1_the_graph_private_free_blocks_are_not_returnable(monkeypatch):
    rt, log, boss = K._world(3324.0, monkeypatch=monkeypatch)
    _cuda(monkeypatch, reserved_mib=5000, allocated_mib=1000, private_free_mib=1800)      # cache 4000, of which 1800 sit in private graph pools
    assert rt._torch_cache_returnable_mib() == pytest.approx(2200.0), "reserved - allocated - graph-private (empty_cache never frees the private blocks)"


def test_2_the_plan_check_does_not_say_fits_on_the_private_blocks(monkeypatch):
    rt, log, boss = K._world(3000.0, monkeypatch=monkeypatch)                    # free 3000, floor 912 + beyond 300 = line 1212
    _cuda(monkeypatch, reserved_mib=4000, allocated_mib=1000, private_free_mib=2000)       # cache 3000: only 1000 returnable
    ok, why = rt._phys_fits(2112.0)                                              # 3000 + 1000 - 2112 = 1888 >= 1212 -> fits on the REAL returnable
    assert ok and "returnable torch cache 1000 MiB" in why, why
    _cuda(monkeypatch, reserved_mib=4000, allocated_mib=1000, private_free_mib=3000)       # the whole cache is private: nothing returnable
    ok, why = rt._phys_fits(2500.0)                                              # 3000 + 0 - 2500 = 500 < 1212; the old form counted 3000 and said fits
    assert not ok and "returnable torch cache" not in why, why


def test_3_without_a_private_share_the_general_cache_counts_whole(monkeypatch):
    rt, log, boss = K._world(3324.0, monkeypatch=monkeypatch)
    _cuda(monkeypatch, reserved_mib=2600, allocated_mib=1000, private_free_mib=0)
    assert rt._torch_cache_returnable_mib() == pytest.approx(1600.0)


def test_4_mutant_the_old_form_counts_the_private_blocks_and_is_caught(monkeypatch):
    """MUTANT: reserved - allocated - kept only (the first K2). Against test 1's numbers it answers 4000, not 2200."""
    rt, log, boss = K._world(3324.0, monkeypatch=monkeypatch)
    _cuda(monkeypatch, reserved_mib=5000, allocated_mib=1000, private_free_mib=1800)
    monkeypatch.setattr(CF, "general_cache_bytes", lambda t, d=None: int(torch.cuda.memory_reserved()) - int(torch.cuda.memory_allocated()))
    assert rt._torch_cache_returnable_mib() == pytest.approx(4000.0) != 2200.0
