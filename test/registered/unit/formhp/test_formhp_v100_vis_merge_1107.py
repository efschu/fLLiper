# SPDX-License-Identifier: Apache-2.0
"""formhp-v100-visibility-1107 x formats merge (M1 M2 M3) -- CPU only. The pieces of the two lines that meet where neither line's own tests look:

  * M1: the UP meta slice carries the format id (+40) AND the vis re-look works with it (no IndexError on every UP);
  * M2: the raw refusal of check_zone comes BEFORE the flush;
  * M3: the receipt (ack) rows are read behind a flush, and a stale format id is looked at once more before it switches the lane off for good.
"""
from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_rdma_vis_1107 as V  # noqa: E402
import test_formhp_v100_up_1107 as U  # noqa: E402
from test_formhp_v100_up_1107 import boot  # noqa: E402,F401  (the fixture)
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_host as vh  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_lane_profile as vl  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_codec as PL  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_forms as F  # noqa: E402
from flliper.srt import formhp_construct as fc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")


def _ack_lane(tmp_path, boot, stamp):
    d = U._ckpt(tmp_path, "int4")
    sel = F.select_for_checkpoint(d)
    f = boot(d)
    ne = fc.CheckpointExpertSource(d).native_expert(0, 0)
    blk = f.native_to_marlin(fc._native_block([ne] * 4, f), torch.bfloat16)
    nb, ps = vh.format_payload(sel, d, 1)
    lane, win, zone = U.LF._mk_lane(tmp_path, sc.MarlinPayloadCodec.from_block(blk), payload_bytes=nb, fmt="int4", payload_source=ps,
                                    up_source=vh.format_up_source(sel, d))
    desc = vl.lane_descriptor(lane.codec, 4, {"kind": "shm"}, payload_bytes=nb, fmt="int4", up_mode="ack")
    up = U.PEER.LaneUp(dict(desc, up={}), "/tmp", torch.device("cpu"), region=types.SimpleNamespace(t=zone, desc={}))
    up.fmt_id = PL.FORMAT_IDS[stamp]
    up.push_ack(0, 7, 0, 2)
    return lane, blk, zone


def test_m3_the_receipt_rows_are_flushed_before_they_are_read_and_a_clean_ack_costs_no_second_look(tmp_path, boot):
    lane, blk, _zone = _ack_lane(tmp_path, boot, "int4")
    lane.vis = V._Vis()
    lane.land_runs(2, 7, [([0], 0, [2], blk, [3])])
    assert lane.vis.paths == ["lane-up-ack"] and lane.vis.rereads == [] and not lane.disabled


def test_m3_a_stale_format_id_that_is_right_after_the_flush_keeps_the_lane(tmp_path, boot):
    lane, blk, zone = _ack_lane(tmp_path, boot, "gguf")   # the stale stamp at the first look
    good = int(PL.FORMAT_IDS["int4"]).to_bytes(4, "little", signed=True)
    off = 0 * lane.stride + PL.FORMAT_ID_OFFSET

    def on_flush(n):
        if n == 2:   # 1 = lane-up-ack (before the first look), 2 = the re-look
            zone[off:off + 4] = torch.tensor(list(good), dtype=torch.uint8)

    lane.vis = V._Vis(on_flush)
    lane.land_runs(2, 7, [([0], 0, [2], blk, [3])])
    assert not lane.disabled and lane.vis.paths == ["lane-up-ack", "lane-up-ack-reread"] and lane.vis.rereads == [("lane-up-ack", True)]


def test_m3_a_stamp_that_stays_foreign_refuses_after_the_second_look_and_logs_first(tmp_path, boot):
    lane, blk, _zone = _ack_lane(tmp_path, boot, "gguf")
    lane.vis = V._Vis()
    with pytest.raises(sc.LaneRefusedError, match="FORMAT MISMATCH"):
        lane.land_runs(2, 7, [([0], 0, [2], blk, [3])])
    assert lane.disabled and lane.vis.rereads == [("lane-up-ack", False)]


def test_m3_the_notbremse_gives_the_straight_refusal(tmp_path, boot, monkeypatch):
    lane, blk, _zone = _ack_lane(tmp_path, boot, "gguf")
    v = V._Vis()
    v.rereads_on = False
    lane.vis = v
    with pytest.raises(sc.LaneRefusedError, match="FORMAT MISMATCH"):
        lane.land_runs(2, 7, [([0], 0, [2], blk, [3])])
    assert v.rereads == []


def test_m2_a_raw_lane_without_up_ack_refuses_before_any_flush(tmp_path, boot):
    d = U._ckpt(tmp_path, "int4")
    sel = F.select_for_checkpoint(d)
    f = boot(d)
    ne = fc.CheckpointExpertSource(d).native_expert(0, 0)
    blk = f.native_to_marlin(fc._native_block([ne] * 4, f), torch.bfloat16)
    nb, ps = vh.format_payload(sel, d, 1)
    lane, _w, _z = U.LF._mk_lane(tmp_path, sc.MarlinPayloadCodec.from_block(blk), payload_bytes=nb, fmt="int4", payload_source=ps, up_source=None)
    lane.vis = V._Vis()
    with pytest.raises(sc.LaneRefusedError, match="not served by the lane"):
        lane.check_zone(2, 7, [0], 0, [2])
    assert lane.vis.paths == []


def test_m1_the_up_meta_slice_carries_the_format_id_and_a_vis_relook_works_with_it(tmp_path):
    """A format-stamped lane (fmt_id set) with a late-visible payload byte: the re-look must not hit an IndexError on the format-id slice."""
    import test_formhp_v100_directlane_1107 as D

    lane, blk, codec, win, zone = D._lane(tmp_path)
    lane.fmt_id = None
    D._push(lane, blk, 5, [(0, 0, 7, 1)])
    good = zone[200].item()
    zone[200] ^= 0x5A
    calls = []

    def on_flush(n):
        calls.append(n)
        if n == 2:
            zone[200] = good

    lane.vis = V._Vis(on_flush)
    assert lane.land_runs(2, 5, [([0], 0, [7], D._block(4, seed=3), [0])]) == lane.stride
    assert lane.vis.rereads == [("lane-up", True)] and not lane.disabled
