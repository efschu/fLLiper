# SPDX-License-Identifier: Apache-2.0
"""formhp-lane-profile-1110 (Ein Code, D): ONE lane class (``SwapBar1Lanes``), what differs per card is a LANE PROFILE -- CPU only, plain pytest.

Pinned:
  * the 3080's profile (READBACK) is the lane AS IT WAS: it installs no method on the instance, takes no state, classifies UP rows with the 3080's rules
    (unmarked rows are skipped, any format id passes), and a landing costs the same host waits;
  * the sm70 profile (RING_ZONE) is not a subclass: the lane IS ``SwapBar1Lanes``, the replaced methods are bound to the instance, the V100's rules (an
    unmarked row is torn, a foreign format id is bad) are the profile's;
  * the card profile hands the lane profile out (sm70 -> ringzone, sm86 / sm120 -> readback), the host knows a partner only by its kernel name;
  * MUTANTS: the 3080 profile with a replaced method / the ring profile without its torn-row rule are red.
"""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_card_profile as cp  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_lane_profile as lp  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_host as vh  # noqa: E402
from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

N = 4


@pytest.fixture(autouse=True)
def _every(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_P2P_CHECK", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_P2P_CHECK_EVERY", "1")


def _block(n: int = N, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randint(0, 256, s, dtype=torch.uint8, generator=g)  # noqa: E731
    return nl.MarlinExpertBlock(r(n, 160, 2560 * 4).view(torch.int32).reshape(n, 160, 2560), r(n, 40, 5120 * 4).view(torch.int32).reshape(n, 40, 5120),
                                r(n, 160, 1280).view(torch.float8_e4m3fn), r(n, 40, 2560).view(torch.float8_e4m3fn),
                                torch.randn(n, 1, generator=g).to(torch.bfloat16), torch.randn(n, 1, generator=g).to(torch.bfloat16))


def _shadows(lane) -> list:
    """The callables set on the INSTANCE that shadow a method of its class (what a profile that replaces lane methods leaves behind)."""
    return sorted(n for n, v in vars(lane).items() if callable(v) and hasattr(type(lane), n))


def _lane3080():
    blk = _block()
    codec = sc.MarlinPayloadCodec.from_block(blk)
    lanes = sc.SwapBar1Lanes.in_process(codec, 6)
    lanes.in_process_up()
    return lanes, blk, codec


def _ring(tmp_path, slots: int = 6):
    blk = _block()
    codec = sc.MarlinPayloadCodec.from_block(blk)
    stride = lp.lane_stride(codec.nbytes)
    win = vh.ShmWindow.create(str(tmp_path / "stg.win"), slots * stride)
    zone = torch.zeros(slots * stride, dtype=torch.uint8)
    lane = lp.ring_lane(codec, slots, seat=2, tier=4, bdf="0000:14:00.0", mapping=lp.ShmLaneMapping(win), up_zone=zone)
    return lane, blk, codec, zone


def test_the_3080_profile_is_the_lane_as_it_was():
    lanes, _blk, _codec = _lane3080()
    assert lanes.profile is lp.READBACK and lp.READBACK.METHODS == () and _shadows(lanes) == []
    assert lanes.stride == sc._align(sc._HDR_BYTES + lanes.codec.nbytes, sc._SLOT_ALIGN) and lanes.base == 3 * sc._BAR_CHECK_SLOT
    assert not hasattr(lanes, "seat") and not hasattr(lanes, "fx") and not hasattr(lanes, "check_zone")   # none of the ring lane's state / methods
    with pytest.raises(TypeError, match="takes no per-lane state"):
        sc.SwapBar1Lanes(lanes.codec, 4, profile=lp.READBACK, seat=1)


def test_the_3080_profile_keeps_the_old_classification_and_the_same_waits():
    lanes, blk, codec = _lane3080()
    lanes.put_own_run(0, 0, 5, 0, list(range(N)), blk, list(range(N)))
    lanes.push_up_rows(0, 0, N)
    b = lanes.up_offset(0, 0)
    rows = lanes.up_zone[b:b + N * lanes.stride].view(N, lanes.stride)
    rows[1, 32:36] = 0                                                                  # unmarked: the 3080 skips it (marks every N-th only)
    rows[0, 40:44] = torch.tensor([99], dtype=torch.int32).view(torch.uint8)   # any format id passes on the 3080
    rows[3, sc._HDR_BYTES + 50] ^= 0x01
    lanes._check_up_headers(0, 5, rows, [(j, j, 0, j) for j in range(N)])
    assert lanes._up_classify(rows, [(j, j) for j in range(N)], 5) == [(3, 3)]
    assert lanes._up_nbytes() == codec.nbytes and lanes._up_want_ck() is True and lanes._up_fid_ok(99) is True


def test_the_ring_profile_is_not_a_subclass_and_its_methods_belong_to_the_instance(tmp_path):
    lane, _blk, codec, _zone = _ring(tmp_path)
    assert type(lane) is sc.SwapBar1Lanes and lane.profile is lp.RING_ZONE
    assert set(lp.RING_ZONE.METHODS) <= {"put_runs", "land_runs", "check_zone", "ready", "offset", "up_offset", "_verify_up", "_check_up_headers",
                                         "note_up_wire", "_fall_back", "_land_read", "selftest", "_ck_take", "rows", "gbps", "on_line", "label_str"} | set(lp.RING_ZONE.METHODS)
    for name in ("put_runs", "land_runs", "check_zone", "ready", "_verify_up", "_check_up_headers", "note_up_wire", "offset", "up_offset"):
        assert name in lp.RING_ZONE.METHODS and getattr(lane, name).__self__ is lane, name
    assert lane.v100 is True and lane.direct is False and lane.base == 0 and lane.stride == lp.lane_stride(codec.nbytes)
    assert lane.profile.unmarked_up_row_is_bad is True
    # the base implementation stays reachable under the class
    assert sc.SwapBar1Lanes.land_runs is not lane.land_runs.__func__


def test_the_ring_profile_states_the_v100_facts(tmp_path):
    lane, _blk, codec, zone = _ring(tmp_path)
    rows = zone[:N * lane.stride].view(N, lane.stride)
    g = torch.Generator().manual_seed(3)
    rows[:, sc._HDR_BYTES:sc._HDR_BYTES + codec.nbytes] = torch.randint(0, 256, (N, codec.nbytes), dtype=torch.uint8, generator=g)
    for j in range(N):
        rows[j, :16] = torch.tensor([7, 0, j, 1], dtype=torch.int32).view(torch.uint8)
        rows[j, 16:32] = sc.payload_checksum_row(rows[j], codec.nbytes).view(torch.uint8)
        rows[j, 32:36] = torch.tensor([1], dtype=torch.int32).view(torch.uint8)
    idx = [(j, j) for j in range(N)]
    lane._check_up_headers(2, 7, rows, [(j, j, 0, j) for j in range(N)])
    assert lane._up_classify(rows, idx, 7) == []
    rows[2, 32:36] = 0                                                                  # unmarked: torn on the V100
    assert lane._up_classify(rows, idx, 7, fresh=True) == [(2, 2)]


def test_the_card_profile_hands_out_the_lane_profile():
    assert cp.SM70.lane_profile == "ringzone" and cp.SM70.make_lane_profile() is lp.RING_ZONE
    assert cp.SM86.make_lane_profile() is lp.READBACK and cp.SM120.make_lane_profile() is lp.READBACK
    assert cp.for_peer_kernel("sm70_nvfp4_fp16") is cp.SM70 and cp.for_peer_kernel("marlin") is cp.SM86
    with pytest.raises(ValueError, match="unknown lane profile"):
        lp.by_name("nope")


def test_mutant_the_3080_profile_with_a_replaced_method_is_red(monkeypatch):
    monkeypatch.setattr(lp.READBACK, "METHODS", ("put_runs",), raising=False)   # a profile that replaced a 3080 lane method
    monkeypatch.setattr(lp.READBACK, "bind", lambda lane, **st: setattr(lane, "put_runs", lambda *a, **k: 0))
    lanes, _blk, _codec = _lane3080()
    with pytest.raises(AssertionError):
        assert lp.READBACK.METHODS == () and _shadows(lanes) == []


def test_mutant_the_ring_profile_without_its_torn_row_rule_is_red(tmp_path, monkeypatch):
    lane, _blk, codec, zone = _ring(tmp_path)
    rows = zone[:2 * lane.stride].view(2, lane.stride)
    rows[:, :16] = torch.tensor([7, 0, 0, 1], dtype=torch.int32).view(torch.uint8)
    lane._check_up_headers(2, 7, rows[:1], [(0, 0, 0, 0)])
    assert lane._up_classify(rows[:1], [(0, 0)], 7, fresh=True) == [(0, 0)]      # flag 0: torn on the V100
    monkeypatch.setattr(lp.RING_ZONE, "unmarked_up_row_is_bad", False)
    with pytest.raises(AssertionError):
        assert lane._up_classify(rows[:1], [(0, 0)], 7, fresh=True) == [(0, 0)]


def test_the_3080_landing_costs_one_host_wait_and_the_ring_lane_check_the_same(tmp_path, monkeypatch):
    """The sync census of a landing: the 3080 profile (heads + words in ONE D2H) and the ring profile (header check + verify) both cost ONE ``Tensor.cpu``."""
    lanes, blk, _codec = _lane3080()
    lanes.put_own_run(0, 0, 5, 0, list(range(N)), blk, list(range(N)))
    lanes.push_up_rows(0, 0, N)
    monkeypatch.setattr(sc, "scatter_rows_multi", lambda *a, **k: None)
    n = {"cpu": 0}
    orig = torch.Tensor.cpu

    def cpu(t, *a, **k):
        n["cpu"] += 1
        return orig(t, *a, **k)

    monkeypatch.setattr(torch.Tensor, "cpu", cpu)
    lanes.land_runs(0, 5, [(list(range(N)), 0, list(range(N)), blk, list(range(N)))])
    assert n["cpu"] == 1
    monkeypatch.undo()
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_P2P_CHECK", "1")
    lane, _b, codec, zone = _ring(tmp_path)
    rows = zone[:N * lane.stride].view(N, lane.stride)
    for j in range(N):
        rows[j, :16] = torch.tensor([7, 0, j, 1], dtype=torch.int32).view(torch.uint8)
        rows[j, 16:32] = sc.payload_checksum_row(rows[j], codec.nbytes).view(torch.uint8)
        rows[j, 32:36] = torch.tensor([1], dtype=torch.int32).view(torch.uint8)
    n["cpu"] = 0
    monkeypatch.setattr(torch.Tensor, "cpu", cpu)
    lane._check_up_headers(2, 7, rows, [(j, j, 0, j) for j in range(N)])
    lane._verify_up(2, 7, rows, [(j, j) for j in range(N)])
    assert n["cpu"] == 1
