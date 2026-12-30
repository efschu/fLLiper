# SPDX-License-Identifier: Apache-2.0
"""formhp-p2pslots-1028: the BAR1 swap slots per 3080 follow its measured free VRAM; the 5090's UP zone stays booked. CPU only.

formb169 (1b67d81a2): every cascade job hit host<->peer=64 = the 'formhp-swap' region's 32 DOWN + 32 UP slots per 3080
("region formhp-swap, 32 DOWN + 32 UP slots per 3080, 169.2 MiB"), deferred up to 1411. The 3080s showed 1.44 GiB
free at the region open but 180-202 MiB (NVML) in steady state -- what the peer runtime post books comes after the open.

Pinned (one file, plain pytest, never -n):
  * the auto rule: slots = (free - pending - keep) / (2 x slot), floor = the booked count, cap 256; unmeasured = the floor;
  * MUTANT GUARD (danger direction: OOM on a 3080): the region never takes VRAM below the keep (max(1-GB line, near-OOM 400 +
    user reserve)) after the pending posts; the formb169 open-time numbers keep the booked 32;
  * the group count is the SMALLEST any 3080 pays (one collective, every rank the same), auto off / a failed gather = booked;
  * FLLIPER_FORMHP_SWAP_P2P_SLOTS = an explicit count, booked in the peer dispatch post;
  * lanes with more slots than the 5090's UP zone: k < up_slots pushed + landed locally, k >= up_slots read over BAR1 --
    byte-exact against the legacy scatter (red on the line: the zone path read every slot from the zone).
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

from test_formhp_lanegil_1027 import _block, _codec, _same_block  # noqa: E402

from flliper.srt import formhp_plan as fp  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

MIB = 1 << 20


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in ("FLLIPER_FORMHP_SWAP_P2P_SLOTS", "FLLIPER_FORMHP_SWAP_P2P_SLOTS_AUTO", "FLLIPER_PDFLIP_USER_RESERVE_MIB_BY_CARD"):
        monkeypatch.delenv(k, raising=False)
    yield


# ------------------------------------------------------------------------------------------------------------------------------
# 1. the auto rule
# ------------------------------------------------------------------------------------------------------------------------------
def test_mutant_guard_formb169_open_time_free_keeps_the_booked_32():
    """1.44 GiB free at the open, the peer runtime post still to come, keep 1024: no slot beyond the booked 32 (the steady
    state ran at 180-202 MiB free -- any growth there would have been an OOM)."""
    n, why = fp.swap_bar1_auto_slots(1437.0, pending_mib=fp.peer_runtime_measured_mib(), keep_mib=1024.0)
    assert n == fp.SWAP_BAR1_SLOTS == 32, why


@pytest.mark.parametrize("free", [1500.0, 2600.0, 4000.0, 9000.0, 30000.0])
@pytest.mark.parametrize("keep", [1024.0, 400.0 + 2048.0])
def test_mutant_guard_the_region_never_takes_the_keep(free, keep):
    pending = 1300.0
    sb = fp.swap_bar1_slot_bytes()
    n, _why = fp.swap_bar1_auto_slots(free, pending_mib=pending, keep_mib=keep)
    assert 32 <= n <= fp.SWAP_BAR1_AUTO_CAP
    if n > 32:  # every grown slot is paid by measured slack beyond the pending posts and the keep
        assert 2 * n * sb <= (free - pending - keep) * MIB


def test_auto_grows_on_real_slack_and_caps():
    sb = fp.swap_bar1_slot_bytes()
    n, _ = fp.swap_bar1_auto_slots(1000.0 + 1024.0 + 96 * 2 * sb / MIB, pending_mib=1000.0, keep_mib=1024.0)
    assert n == 96
    n, why = fp.swap_bar1_auto_slots(1e6, pending_mib=0.0, keep_mib=1024.0)
    assert n == fp.SWAP_BAR1_AUTO_CAP == 256 and "cap 256" in why


@pytest.mark.parametrize("free", [None, float("nan"), 0.0, -5.0])
def test_unmeasured_free_is_the_booked_count(free):
    assert fp.swap_bar1_auto_slots(free, pending_mib=0.0, keep_mib=0.0)[0] == 32


# ------------------------------------------------------------------------------------------------------------------------------
# 2. the group count and the booking
# ------------------------------------------------------------------------------------------------------------------------------
def _group(vals, **kw):
    return sc.bar1_slots_for_group(None, None, rank=0, peers=(1, 2), world=3, gather=lambda v: list(vals), **kw)


def test_the_group_takes_the_smallest_3080():
    sb = fp.swap_bar1_slot_bytes()
    pend = fp.peer_runtime_measured_mib()
    rich = pend + 1024.0 + 128 * 2 * sb / MIB
    poor = pend + 1024.0 + 64 * 2 * sb / MIB
    n, why = _group([-1.0, rich, poor])
    assert n == 64 and "rank 1" in why and "rank 2" in why
    assert _group([-1.0, rich, -1.0])[0] == 32  # one 3080 unmeasured: the booked count


def test_auto_off_and_a_failed_gather_are_the_booked_count(monkeypatch):
    rich = 1e6
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_P2P_SLOTS_AUTO", "0")
    assert _group([-1.0, rich, rich])[0] == 32
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_P2P_SLOTS_AUTO")

    def boom(v):
        raise RuntimeError("gloo")

    n, why = sc.bar1_slots_for_group(None, None, rank=1, peers=(1, 2), gather=boom, free_mib=rich)
    assert n == 32 and "gather failed" in why


def test_the_user_reserve_raises_the_keep(monkeypatch):
    sb = fp.swap_bar1_slot_bytes()
    pend = fp.peer_runtime_measured_mib()
    free = pend + 1024.0 + 100 * 2 * sb / MIB
    assert _group([-1.0, free, free])[0] == 100
    monkeypatch.setenv("FLLIPER_PDFLIP_USER_RESERVE_MIB_BY_CARD", '{"GPU-aaaa": 2048}')
    assert _group([-1.0, free, free])[0] == 32  # keep = 400 + 2048 eats the slack: the 3080 keeps the user's reserve


def test_explicit_count_is_booked_in_the_peer_dispatch_post(monkeypatch):
    assert fp.swap_bar1_peer_bytes(fp.swap_bar1_booked_slots()) == fp.SWAP_BAR1_PEER_BYTES
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_P2P_SLOTS", "64")
    assert fp.swap_bar1_booked_slots() == 64
    assert fp.swap_bar1_peer_bytes(64) - fp.SWAP_BAR1_PEER_BYTES == 2 * 32 * fp.swap_bar1_slot_bytes()
    assert _group([-1.0, -1.0, -1.0])[0] == 64  # the floor of the auto count


# ------------------------------------------------------------------------------------------------------------------------------
# 3. lanes: more 3080 slots than the 5090's UP zone
# ------------------------------------------------------------------------------------------------------------------------------
ENTRIES = [(1, 0, 4, 1), (3, 0, 5, 3), (4, 2, 1, 0), (6, 1, 2, 5), (9, 3, 0, 2), (15, 3, 3, 4)]  # (k, layer, expert, src slot)
DST = {1: 5, 3: 0, 4: 2, 6: 4, 9: 3, 15: 1}


def _lanes(up_slots=4):
    bar = sc.SwapBar1Lanes.in_process(_codec(), slots=16, n_seats=2)
    bar.up_slots = up_slots
    bar.in_process_up(n_seats=2)
    return bar


def test_repro_slots_beyond_the_5090_zone_are_read_over_bar1_byte_exact():
    bar = _lanes(4)
    codec = bar.codec
    src = {l: _block(900 + l) for l in range(4)}
    # the peer's PREPARE: every outgoing expert into its own UP slot, then the push of what the zone holds
    for k, l, e, a in ENTRIES:
        bar.put_own_run(1, k, 33, l, [e], src[l], [a])
    pushed = sum(bar.push_up_rows(1, k, 1) for k, _l, _e, _a in ENTRIES)
    assert pushed == 2 * bar.stride  # k = 1, 3 only (zone of 4)
    assert bar.up_zone.numel() == bar.up_bytes_needed(codec, 4, 2, 3)  # the 5090 zone did not grow
    by_layer = {}
    for k, l, e, _a in ENTRIES:
        by_layer.setdefault(l, []).append((k, e))
    dst = {l: _block(950 + l) for l in range(4)}
    ref = {l: _block(950 + l) for l in range(4)}
    runs = [([k for k, _ in v], l, [e for _, e in v], dst[l], [DST[k] for k, _ in v]) for l, v in by_layer.items()]
    moved = bar.land_runs(1, 33, runs)
    assert moved == len(ENTRIES) * bar.stride
    for k, l, _e, _a in ENTRIES:
        sc._scatter_rows_to_block_legacy(codec, ref[l], [DST[k]], bar.rows(1, sc.UP, k, 1).clone())
    for l in range(4):
        _same_block(dst[l], ref[l])
    assert bar.xfer.get("up_local", 0) == 2 and bar.xfer["up"] == 2 + 4  # in-process: the peer pushed 2, the host read 4


def test_push_stops_at_the_zone_and_offsets_stay_inside_it():
    bar = _lanes(4)
    src = _block(990)
    bar.put_own_run(0, 2, 7, 0, [1, 2, 3], src, [0, 1, 2])
    assert bar.push_up_rows(0, 2, 3) == 2 * bar.stride  # k 2, 3 pushed; k 4 stays for the read
    assert bar.push_up_rows(0, 5, 2) == 0
    with pytest.raises(sc.FormhpControlError, match="UP zone slot 4"):
        bar.up_offset(0, 4)
    assert bar.up_offset(1, 0) - bar.up_offset(0, 0) == 4 * bar.stride  # seat stride = the zone's slots, not the region's


def test_equal_slots_is_the_old_layout():
    bar = sc.SwapBar1Lanes.in_process(_codec(), slots=16, n_seats=2)
    assert bar.up_slots == 16
    bar.in_process_up(n_seats=2)
    assert bar.up_offset(1, 3) == bar.base + (16 + 3) * bar.stride
