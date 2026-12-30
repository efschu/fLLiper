# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-runner-1108 REAL_RUNNER step 5: mamba_radix_cache_strategy=extra_buffer -- the stage carries the track snapshots of its GDN layers
(formhp_pf2b_pools: StagePools(track=True), track_cuts / stage_track / track_refusal / writeback_track).

Pinned (CPU, the fakes of test_formhp_pf2b_pools_1108):
  * a stage with GDN layers on an extra_buffer pool without track slots REFUSES at bind (as p_layer_split.bind_pools does); with track slots
    it binds, the state shim has requests + scratch + one track slot per request;
  * track_cuts from a ForwardBatch's mask / indices / aligned lens (the host's own math, ForwardBatch.mamba_track_aligned_lens): absolute
    position = pass prefix + aligned len, masked-off and zero-length rows dropped;
  * stage_track: the cut at a segment's end -> seqlen = cut (final state), inside -> cut + 1 (_force_track_h), outside -> None; the backend's
    floor of that seqlen over the segment's prefix gives back the cut;
  * writeback_track -> apply_home at the HOST's track slots carries exactly the stage track slots' state;
  * track_refusal: a micro-batch prefix off the mamba chunk grid refuses the pass (named), on the grid / no cut -> None.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import importlib
import os
import sys
import types

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
TP = importlib.import_module("test_formhp_pf2b_pools_1108")

from flliper.srt import formhp_pf2b_pools as SP  # noqa: E402


class ExtraReq(TP.FakeReq):
    enable_mamba_extra_buffer = True


def test_bind_refuses_without_track_and_sizes_the_track_slots():
    with pytest.raises(RuntimeError, match="track=True"):
        SP.StagePools([7], [4], TP._geo(), tokens=32, requests=2).bind(TP.FakeKV(), ExtraReq())
    sp = SP.StagePools([7], [4], TP._geo(), tokens=32, requests=2, track=True)
    sp.bind(TP.FakeKV(), ExtraReq())
    assert sp.state_slots == 5 and sp.scratch_slot == 2 and [sp.track_slot(o) for o in (0, 1)] == [3, 4]
    assert sp.state_of(4)[0].shape[0] == 5
    with pytest.raises(ValueError):
        sp.track_slot(2)
    assert not SP.extra_buffer_on(TP.FakeReq()) and SP.extra_buffer_on(ExtraReq())
    SP.StagePools([7], [4], TP._geo(), tokens=32, requests=2).bind(TP.FakeKV(), TP.FakeReq())   # no_buffer: as before


def _fb(mask, prefix, seqlens, idx, chunk=64):
    fb = types.SimpleNamespace(mamba_track_mask=torch.tensor(mask), extend_prefix_lens=torch.tensor(prefix),
                               mamba_track_seqlens=torch.tensor(seqlens), mamba_track_indices=torch.tensor(idx))
    fb.mamba_track_aligned_lens = lambda: ((fb.mamba_track_seqlens - fb.extend_prefix_lens) // chunk) * chunk
    return fb


def test_track_cuts_from_the_batch():
    fb = _fb([True, False, True, True], [13440, 0, 0, 640], [13440 + 13441, 70, 31, 640 + 1000], [9, 8, 7, 6])
    cuts = SP.track_cuts(fb)
    assert cuts == [SP.TrackCut(0, 13440 + 13440, 9), SP.TrackCut(3, 640 + 960, 6)]   # row 2: aligned 0 -> nothing tracked
    assert SP.track_cuts(types.SimpleNamespace(mamba_track_aligned_lens=lambda: None)) == []


@pytest.mark.parametrize("cut,a,n,want", [(2048, 0, 2048, 2048), (1984, 0, 2048, 1985), (4096, 2048, 2048, 4096), (1024, 2048, 2048, None),
                                          (0, 0, 2048, None)])
def test_stage_track_seqlen_and_the_backend_floor(cut, a, n, want):
    got = SP.stage_track(cut, a, n)
    assert got == want
    if got is not None:
        assert a + ((got - a) // 64) * 64 == cut                                   # the stage backend floors back to the cut


def test_writeback_track_lands_in_the_host_track_slots():
    sp = SP.StagePools([7], [4], TP._geo(), tokens=32, requests=2, track=True)
    sp.bind(TP.FakeKV(), ExtraReq())
    for t in sp.state_of(4):
        t[sp.track_slot(1)] = torch.randn(t.shape[1:])
        t[1] = torch.randn(t.shape[1:])                                            # the request's own (final) state: not carried here
    payload = sp.writeback_track([1])
    home = (torch.zeros(9, 6, 4), torch.zeros(9, 6, 2, 2))
    SP.apply_home(payload, [], [4], None, lambda l: home, None, torch.tensor([7]), gdn_wb=True)
    assert torch.equal(home[0][7], sp.state_of(4)[0][sp.track_slot(1)]) and torch.equal(home[1][7], sp.state_of(4)[1][sp.track_slot(1)])
    assert home[0][1].abs().sum() == 0


def test_track_refusal():
    cuts = [SP.TrackCut(0, 4096, 3)]
    assert SP.track_refusal(cuts, [0, 2048, 4096], 64) is None
    assert "not on the mamba chunk grid" in SP.track_refusal(cuts, [0, 2050], 64)
    assert SP.track_refusal([], [0, 2050], 64) is None
