# SPDX-License-Identifier: Apache-2.0
"""formhp-peerdeadlock-1103 / formhp-peerstage-1103 / formhp-peerreserved-1103 (parts 1 + 2): the 230be death of both 3080 peers.

boot_weg2_dkrnfnvfp4bbar1sw311032117_3d7bdca996_1103_211808.D.log: TP1 / TP2 ``FORMHP-VRAMLEDGER NEAR-OOM ... CUDA free at the peak 269 / 161
MiB ... booked=20078 used=20211 / 20319 delta=+133 / +241 open scopes={} | ... torch allocated 350 reserved 1894 cache 1544`` (the peer prefill round of
5824 rows; peer2 priced ``303 + 0.0574 MiB/row`` = 637 MiB by CHUNK-FIT, it took 1472 MiB of driver memory); ``FORMHP-SWAP-PEER ... prepare
n=71 ... staged=71`` (196.6 MiB staging on the peer swap stream, no peer booking); teardown py-spy: ``formhp-swap-peer0`` in ``staging_room_bytes ->
empty_cache -> cudaFree -> cuMemFree``, MainThread and the lane thread in ``cudaMemcpyAsync -> pthread_rwlock_rdlock`` -> heartbeat silent 5.3 s ->
PEER-DEAD -> FormhpPeerGone. Review peervram-review-1103 S1 / S3 / S4 / S7 / S8 / S9 / S10. CPU only."""

from __future__ import annotations

import inspect
import os
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_blocking_sync as BS  # noqa: E402
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_peer_vram as pv  # noqa: E402
from flliper.srt.layers.moe import formhp_peer_cold as PC  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20
DEV = torch.device("cuda", 0)


# ------------------------------------------------------------------------------------------------ part 1: no device sync on a peer
@pytest.fixture
def peer_card(monkeypatch):
    """TP2: free 161 MiB, torch reserved 1982 / allocated 351 (cache 1631)."""
    from flliper.srt.planner import graph_pool_ledger as gpl

    st = {"free": 161 * MIB, "reserved": 1982 * MIB, "allocated": 351 * MIB, "trims": 0}

    def empty_cache():
        st["trims"] += 1
        st["free"] += st["reserved"] - st["allocated"]
        st["reserved"] = st["allocated"]

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev=None: (st["free"], 20055 * MIB))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda dev=None: st["reserved"])
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda dev=None: st["allocated"])
    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)
    monkeypatch.setattr(gpl, "last_private_free_or_none", lambda: 0)
    monkeypatch.setattr(SC, "_corridor_floor_bytes", lambda: 400 * MIB)
    monkeypatch.setattr(SC, "pass_stage_cap_bytes", lambda: None)
    monkeypatch.setattr(pv, "plan_line_mib", lambda: 1024)
    monkeypatch.setattr(pv, "prefill_active", lambda: False)
    SC._SWAPROOM.update(t=0.0, trims=0, trim_ms=0.0, trim_ms_sum=0.0, peer_skipped=0, peer_in_round=0, peer_calls=0, peer_t_said=-1e18)
    SC._PEER_PROCESS["force"] = None
    yield st
    SC.mark_peer_side_thread(False)
    SC._PEER_PROCESS["force"] = None


def test_the_230be_peer_process_never_empties_the_cache(peer_card):
    """RED before: the 230be state (room 0 < 256, general cache 1631 > 512) called empty_cache on the peer -- the deadlock."""
    SC._PEER_PROCESS["force"] = True
    room = SC.staging_room_bytes(DEV)
    assert peer_card["trims"] == 0, "a cudaFree beside the peer's prearmed round deadlocks it (230be py-spy)"
    assert room == 0 and SC._SWAPROOM["peer_skipped"] == 1


def test_review_s1_the_synchronous_prepare_on_an_unmarked_thread_of_a_peer_does_not_trim(peer_card):
    """Review S1: ``PeerSwapData.prepare`` / ``land`` run synchronously on unmarked threads -- the rule is the process role, not the thread mark."""
    SC._PEER_PROCESS["force"] = True
    got = {}
    t = threading.Thread(target=lambda: got.setdefault("room", SC.staging_room_bytes(DEV)))
    t.start()
    t.join()
    assert not SC._PEER_SIDE.__dict__.get("on", False) and got["room"] == 0 and peer_card["trims"] == 0


def test_the_role_comes_from_the_armed_tp_rank(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setitem(BS._STATE, "tp_rank", 2)
    assert BS.formb_peer_role() and SC.peer_process()
    monkeypatch.setitem(BS._STATE, "tp_rank", 0)
    assert not BS.formb_peer_role() and not SC.peer_process()
    monkeypatch.setitem(BS._STATE, "tp_rank", None)
    assert not BS.formb_peer_role()


def test_the_worker_mark_is_a_second_key(peer_card):
    SC._PEER_PROCESS["force"] = False
    SC.mark_peer_side_thread()
    SC.staging_room_bytes(DEV)
    assert peer_card["trims"] == 0
    src = inspect.getsource(SC.PeerSwapData._worker)
    assert "mark_peer_side_thread()" in src and src.index("mark_peer_side_thread()") < src.index("while True")


def test_the_host_keeps_the_formb92_trim_and_its_ms_are_measured(peer_card):
    """Review S3: the host trim stays (its safety condition is a comment) and its duration is measured for the GIL price."""
    SC._PEER_PROCESS["force"] = False
    SC.staging_room_bytes(DEV)
    assert peer_card["trims"] == 1 and SC._SWAPROOM["trim_ms"] >= 0.0 and SC._SWAPROOM["trim_ms_sum"] >= SC._SWAPROOM["trim_ms"]
    src = inspect.getsource(SC.staging_room_bytes)
    assert "SAFETY CONDITION" in src and "GIL" in src


def test_the_host_s_trim_waits_until_no_drafter_stands_for_its_row(peer_card, monkeypatch):
    """The same safety condition on the host: DeepSeek-V4.1's drafter waits on the card for a word of the scheduler's thread. The swap thread trims when it has it; if that takes too long it does not, and does not
    ask again before the next trim would be due."""
    SC._PEER_PROCESS["force"] = False
    monkeypatch.setattr(BS, "OWED_WAIT_S", 0.03)
    SC._SWAPROOM.pop("later", None)
    left, got = [1], []
    BS.owe(lambda: pytest.fail("not by the swap thread"), lambda: bool(left[0]))
    try:
        def swap():
            t = threading.Thread(target=lambda: got.append(SC.staging_room_bytes(DEV)))
            t.start(), t.join(5.0)

        swap(), swap()
        assert peer_card["trims"] == 0 and SC._SWAPROOM["later"] == 1 and got == [0, 0]
        SC._SWAPROOM["t"], left[0] = 0.0, 0
        swap()
        assert peer_card["trims"] == 1 and got[2] > 256 * MIB
    finally:
        BS.owe(None)


def test_peer_staging_plans_to_the_plan_line_and_gets_nothing_in_a_prefill_round(peer_card, monkeypatch):
    SC._PEER_PROCESS["force"] = True
    peer_card["free"] = 1647 * MIB                      # after the round-start trim (FORMHP-CACHE-TRIM: 455 -> 1647)
    peer_card["reserved"] = 516 * MIB
    assert SC.staging_room_bytes(DEV) == (1647 - 1024) * MIB   # was max(free - 512 hard, ...) = 1135 MiB: the peer books no staging post
    monkeypatch.setattr(pv, "prefill_active", lambda: True)
    assert SC.staging_room_bytes(DEV) == 0 and SC._SWAPROOM["peer_in_round"] == 1


def test_peer_side_rules_switch_restores_the_old_behaviour(peer_card, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_PEER_SIDE_RULES", "0")
    SC._PEER_PROCESS["force"] = True
    SC.staging_room_bytes(DEV)
    assert peer_card["trims"] == 1


def test_feature_effect_peer_side_staging_counts(peer_card, monkeypatch):
    monkeypatch.setattr(fe, "on", lambda: True)
    fe.reset_for_tests()
    SC._PEER_PROCESS["force"] = True
    SC.staging_room_bytes(DEV)
    f = fe._FEATURES.get(SC.PSS)
    assert f is not None and f.counters.get("calls") == 1 and f.counters.get("trim_skipped") == 1 and f.samples["metric"] == [161.0]
    verdict, why, extra = SC._pss_verdict(f, 60.0)
    assert verdict == "IMPL_GAP" and "direct_share=" in extra
    fe.reset_for_tests()


# ------------------------------------------------------------------------------------------------ part 2: the measured peer price
class Cuda:
    def __init__(self, free, reserved, allocated):
        self.free, self.reserved, self.allocated = free * MIB, reserved * MIB, allocated * MIB
        self.peak_a, self.peak_r = self.allocated, self.reserved

    def mem_get_info(self, *a, **k):
        return self.free, 20055 * MIB

    def memory_allocated(self, *a, **k):
        return self.allocated

    def memory_reserved(self, *a, **k):
        return self.reserved

    def max_memory_allocated(self, *a, **k):
        return self.peak_a

    def max_memory_reserved(self, *a, **k):
        return self.peak_r

    def reset_peak_memory_stats(self, *a, **k):
        self.peak_a, self.peak_r = self.allocated, self.reserved


@pytest.fixture
def peer(monkeypatch):
    pv.detach_peer()
    pv.detach_host()
    monkeypatch.setattr(cf, "graph_private_free_bytes", lambda: 0)
    b = types.SimpleNamespace(stats=np.zeros((3, PC.N_ST), dtype=np.float64))
    yield b
    pv.detach_peer()
    pv.detach_host()
    pv.MEM["cuda"] = None


def _round_230be(c, rows=5824, alloc=637, res_peak=1982, ledger_free=None):
    """The round grows the allocator from reserved 516 to 1982 (all of it out of the driver), the tensors peak +637, the cache stays."""
    pv.prefill_begin()
    assert pv.prefill_active()
    c.peak_a = c.allocated + alloc * MIB
    c.peak_r = res_peak * MIB
    c.free -= (res_peak * MIB - c.reserved)
    c.reserved = res_peak * MIB
    if ledger_free is not None:
        pv.note_ledger(pv._P["card"], ledger_free)
    out = pv.prefill_end(rows)
    assert not pv.prefill_active()
    return out


def test_the_230be_round_is_priced_at_the_measured_driver_drop(peer):
    c = Cuda(free=1647, reserved=516, allocated=351)
    pv.MEM["cuda"] = c
    pv.attach_peer(peer, 2, "cpu")
    out = _round_230be(c)
    assert out == pytest.approx(1982 - 516), out                   # the driver paid 1466 MiB, not the 637 MiB of tensors
    assert pv._P["last_alloc_mib"] == pytest.approx(637.0) and pv._P["last_drop_mib"] == pytest.approx(1466.0)


def test_review_s7_no_modelled_term_a_trimmable_start_cache_is_not_added(peer):
    """Review S7: v1 added min(ret0, alloc) on top of the reserved growth (165 MiB here) -- the price is the measured drop alone."""
    c = Cuda(free=1647, reserved=516, allocated=351)              # cache 165 at the start
    pv.MEM["cuda"] = c
    pv.attach_peer(peer, 2, "cpu")
    assert _round_230be(c) == pytest.approx(1466.0)               # v1: 1466 + 165 = 1631


def test_the_ledgers_peak_aware_minimum_inside_the_round_counts(peer):
    c = Cuda(free=1647, reserved=516, allocated=351)
    pv.MEM["cuda"] = c
    pv.attach_peer(peer, 2, "cpu")
    assert _round_230be(c, ledger_free=161.0) == pytest.approx(1647 - 161)   # the NEAR-OOM sample of the round: 1486 MiB


def test_a_ledger_minimum_before_the_round_does_not_count(peer):
    c = Cuda(free=1647, reserved=516, allocated=351)
    pv.MEM["cuda"] = c
    pv.attach_peer(peer, 2, "cpu")
    pv.note_ledger(2, 50.0)                                        # between rounds (before the round-start trim)
    assert _round_230be(c) == pytest.approx(1466.0)


def test_a_round_served_from_the_cache_is_priced_at_its_allocated_peak(peer):
    c = Cuda(free=2000, reserved=900, allocated=345)
    pv.MEM["cuda"] = c
    pv.attach_peer(peer, 1, "cpu")
    assert _round_230be(c, rows=768, alloc=300, res_peak=900) == pytest.approx(300.0)


def test_the_price_switch_restores_the_allocated_price(peer, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_VRAM_PRICE_RESERVED", "0")
    c = Cuda(free=1647, reserved=516, allocated=351)
    pv.MEM["cuda"] = c
    pv.attach_peer(peer, 2, "cpu")
    assert _round_230be(c) == pytest.approx(637.0)


def test_the_measured_line_narrows_the_230be_width(peer):
    c = Cuda(free=1647, reserved=516, allocated=351)
    pv.MEM["cuda"] = c
    pv.attach_peer(peer, 2, "cpu")
    for rows in (1024, 2048, 3072, 3776, 4224, 4800, 5120, 5824):
        c.free, c.reserved, c.allocated = 1647 * MIB, 516 * MIB, 351 * MIB    # the round-start trim between rounds
        alloc = 303 + 0.0574 * rows
        _round_230be(c, rows=rows, alloc=int(alloc), res_peak=int(516 + 2.3 * alloc))
    pv.attach_host(peer)
    peer.stats[2, PC.ST_PV_FREE], peer.stats[2, PC.ST_PV_RET] = 1633.0, 32.0
    rows, note, binding = pv.cap_rows(5824, 64, plan_mib=1024, hard_mib=400)
    assert binding == "peer2" and rows < 5824, (rows, note)


def test_feature_effect_peer_vram_price(peer, monkeypatch):
    monkeypatch.setattr(fe, "on", lambda: True)
    fe.reset_for_tests()
    c = Cuda(free=1647, reserved=516, allocated=351)
    pv.MEM["cuda"] = c
    pv.attach_peer(peer, 2, "cpu")
    _round_230be(c)
    f = fe._FEATURES.get(pv.PVP)
    assert f is not None and f.samples["metric"][0] == pytest.approx(1466.0 / 637.0)
    assert pv._pvp_verdict(f, 60.0)[0] == "IMPL_GAP"
    fe.reset_for_tests()


# ------------------------------------------------------------------------------------------------ S4 / S10
def test_review_s4_the_round_end_waits_for_its_stream_not_the_device():
    src = inspect.getsource(PC.PeerPrefillClock.end)
    assert "_pfclock_stream_sync()" in src and "wait_stream(torch.cuda.current_stream()" in src


def test_review_s10_the_switches_are_registered_default_on():
    from flliper.srt.environ import envs

    for n in ("FLLIPER_FORMHP_SWAP_PEER_SIDE_RULES", "FLLIPER_FORMHP_PEER_VRAM_PRICE_RESERVED", "FLLIPER_FORMHP_PEER_PFCLOCK_STREAM_SYNC"):
        assert bool(getattr(envs, n).get()) is True, n
