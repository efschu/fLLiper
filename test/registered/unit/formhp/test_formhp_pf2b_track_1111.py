# SPDX-License-Identifier: Apache-2.0
"""pf2b-prefill-pf2b-1111 R7 point 2 (Mamba track, Kohaerenzrisiko): a stage pass must not leave the host's track slots with garbage.

Two tracks the stage side does not carry today:
  * the extra_buffer GDN track snapshot (``mamba_track_mask`` / ``mamba_track_seqlens``): ``formhp_pf2b_pools.track_cuts`` names the tracked requests,
    ``track_refusal`` the chunk-grid precondition of a carrying stage. ``formhp_pf2b_exec.track_pass_refusal`` wires both into ``_stage_pass`` (BEFORE GO);
  * the turn anchor's second tracks (``pdflip_turn_tracks``): ``pass_refusal`` refuses a forward that carries them.

Pinned (CPU):
  * nothing tracked, or no GDN layer on a stage -> no refusal (today's passes are unchanged);
  * tracked requests + a remote GDN layer + ``STAGE_CARRIES_TRACK`` False -> named refusal; True -> ``track_refusal`` over the REAL micro-batch prefixes
    (an off-grid prefix refused by name, on-grid None; the scratch segment is no request);
  * ``_stage_pass`` ends the episode on today's path BEFORE GO (go_record never called) on such a refusal;
  * ``pass_refusal``: non-empty ``pdflip_turn_tracks`` refused, None / empty accepted.
MUTANTS (source run): the track_pass_refusal call removed from _stage_pass; the pdflip_turn_tracks test removed from pass_refusal; track_refusal not
reached when the carry flag is True -> the matching tests are red."""

import types

import pytest
import torch

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

from flliper.srt import formhp_pf2b_exec as X  # noqa: E402
from flliper.srt import formhp_pf2b_meta as M  # noqa: E402
from flliper.srt import formhp_pf2b_program as PG  # noqa: E402


@pytest.fixture(autouse=True)
def _no_host_carry(monkeypatch):
    """pf5h-1113: this file pins the STAGE-carries rule (STAGE_CARRIES_TRACK / track_refusal over the micro-batch prefixes); the host's own carry (FLLIPER_FORMHP_PF2B_TRACK_CARRY, default ON, pinned in
    test_formhp_pf2b_trackcarry_pf5h_1113) is switched off here so the old rule is what these tests read."""
    monkeypatch.setenv(X.TRACK_CARRY_ENV, "0")


class _Order:
    def __init__(self, segs):
        self.segs = segs

    def plan_segments(self):
        return list(self.segs)


ORDER_REMOTE = _Order([("5090", 0, 4), ("v100a", 4, 8)])          # layers 4..7: GDN 4,5,6 + QSA 7 on a stage
ORDER_HOST = _Order([("5090", 0, 8)])
ORDER_QSA_ONLY = _Order([("5090", 0, 3), ("v100a", 3, 4)])        # the one remote layer (3) is QSA


def _fb(mask, prefix, seqlens, idx, chunk=64):
    fb = types.SimpleNamespace(mamba_track_mask=torch.tensor(mask), extend_prefix_lens=torch.tensor(prefix),
                               mamba_track_seqlens=torch.tensor(seqlens), mamba_track_indices=torch.tensor(idx))
    fb.mamba_track_aligned_lens = lambda: ((fb.mamba_track_seqlens - fb.extend_prefix_lens) // chunk) * chunk
    return fb


def _blocks(prefixes):
    segs, start = [], 0
    for o, p in enumerate(prefixes):
        segs.append(PG.ReqSeg(req=o, start=start, length=8, prefix=p, pos0=p))
        start += 8
    segs.append(PG.ReqSeg(req=-1, start=start, length=8, prefix=0, pos0=0))      # the padding scratch
    return [PG.ArgBlock(seq=0, pass_no=0, row0=0, rows=start + 8, layer0=0, layer1=4, segs=tuple(segs))]


def test_nothing_tracked_or_no_remote_gdn_is_no_refusal():
    tracked = _fb([True], [0], [4096], [3])
    untracked = _fb([False], [0], [4096], [3])
    assert X.track_pass_refusal(untracked, ORDER_REMOTE, _blocks([0])) is None
    assert X.track_pass_refusal(types.SimpleNamespace(mamba_track_aligned_lens=lambda: None), ORDER_REMOTE, _blocks([0])) is None
    assert X.track_pass_refusal(tracked, ORDER_HOST, _blocks([0])) is None            # the host's own backend snapshots its layers
    assert X.track_pass_refusal(tracked, ORDER_QSA_ONLY, _blocks([0])) is None        # a remote segment without GDN layers has no state to track
    assert X.remote_gdn_layers(ORDER_REMOTE) == 3 and X.remote_gdn_layers(ORDER_HOST) == 0 and X.remote_gdn_layers(ORDER_QSA_ONLY) == 0


def test_tracked_requests_with_remote_gdn_are_refused_while_no_stage_carries_the_track():
    fb = _fb([True, False, True], [0, 0, 640], [4096, 70, 640 + 1000], [3, 4, 5])
    assert X.STAGE_CARRIES_TRACK is False                                              # the honest default: no stage carries it today
    why = X.track_pass_refusal(fb, ORDER_REMOTE, _blocks([0, 640]))
    assert why and "2 tracked request(s)" in why and "does not carry the track snapshot" in why


def test_a_carrying_stage_is_held_to_the_chunk_grid_over_the_real_prefixes():
    fb = _fb([True], [0], [4096], [3])
    assert X.track_pass_refusal(fb, ORDER_REMOTE, _blocks([0, 2048]), carries=True, chunk_size=64) is None
    why = X.track_pass_refusal(fb, ORDER_REMOTE, _blocks([0, 2050]), carries=True, chunk_size=64)
    assert why and "not on the mamba chunk grid" in why and "2050" in why
    # the flag is the module's: the same call without ``carries`` follows STAGE_CARRIES_TRACK
    old = X.STAGE_CARRIES_TRACK
    X.STAGE_CARRIES_TRACK = True
    try:
        assert "not on the mamba chunk grid" in X.track_pass_refusal(fb, ORDER_REMOTE, _blocks([0, 2050]), chunk_size=64)
    finally:
        X.STAGE_CARRIES_TRACK = old


def _executor_and_run(order):
    ex = X.HostPassExecutor.__new__(X.HostPassExecutor)
    ex._track = lambda run: None
    ex._line = lambda run: None
    run = X.EpisodeRun.__new__(X.EpisodeRun)
    run.env = types.SimpleNamespace(control=None)
    run.went = False
    run.reason = ""
    run.phase = "ready"
    run.order = order
    run._release = lambda: None
    run.passes = types.SimpleNamespace(pass_blocks=lambda reqs, last: types.SimpleNamespace(blocks=_blocks([0])))
    return ex, run


def test_stage_pass_refuses_a_tracked_pass_before_go(monkeypatch):
    monkeypatch.setattr(M, "pad_dryrun", lambda blocks, width=None: None)
    ex, run = _executor_and_run(ORDER_REMOTE)
    called = []
    monkeypatch.setattr(X, "go_record", lambda pb: called.append(1))
    out = ex._stage_pass(run, None, _fb([True], [0], [4096], [3]), [])
    assert out is None and run.phase == "ended"
    assert run.reason.startswith("break: extra_buffer") and "1 tracked request(s)" in run.reason
    assert not called                                                                  # BEFORE GO: go_record was never reached


def test_stage_pass_an_untracked_pass_still_reaches_go(monkeypatch):
    monkeypatch.setattr(M, "pad_dryrun", lambda blocks, width=None: None)
    ex, run = _executor_and_run(ORDER_REMOTE)
    called = []

    def stop_at_go(pb):
        called.append(1)
        raise RuntimeError("stop after GO")

    monkeypatch.setattr(X, "go_record", stop_at_go)
    ex._stage_pass(run, None, _fb([False], [0], [4096], [3]), [])
    assert called                                                                      # no cut -> no new refusal, GO attempted as before


class _Mode:
    def is_extend(self):
        return True

    def is_target_verify(self):
        return False


def _batch(**kw):
    return types.SimpleNamespace(forward_mode=_Mode(), return_logprob=False, batch_size=1, **kw)


def test_pass_refusal_names_the_turn_anchor_tracks():
    assert X.pass_refusal(_batch()) is None
    assert X.pass_refusal(_batch(pdflip_turn_tracks=None)) is None
    assert X.pass_refusal(_batch(pdflip_turn_tracks=[])) is None                       # empty = no second tracks
    why = X.pass_refusal(_batch(pdflip_turn_tracks=[(0, 1024)]))
    assert why and "pdflip_turn_tracks" in why and "not carried" in why
    assert "pdflip_turn_tracks" in X.pass_refusal(_batch(pdflip_turn_tracks=object()))   # unsized descriptor: refused, never guessed empty
