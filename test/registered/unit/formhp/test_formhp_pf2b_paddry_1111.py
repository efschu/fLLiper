# SPDX-License-Identifier: Apache-2.0
"""pf2b-prefill-pf2b-1111 part 4c review C (pre-GO dry-run): a structurally bad padded block (scratch not last / not alone, a bad tiling, a
batch_spec that cannot build) is a NAMED refusal to today's path BEFORE GO -- never a KeyError(-1) / shape crash after GO. pad_dryrun builds
batch_spec with a scratch-aware dummy mapping and checks the segment order / tiling; HostPassExecutor._stage_pass calls it right after
pass_blocks and refuses the episode (END_BREAK if it went) before go_record / host_send.

Pinned (CPU):
  * a well-formed padded block (and an already-full one) passes;
  * scratch first / two scratch segments / a bad tiling are refused by name;
  * _stage_pass refuses BEFORE GO when pad_dryrun names a reason (go_record never called), the episode ends on today's path.
MUTANT (source run): the pad_dryrun call removed from _stage_pass -> a bad block reaches go_record ->
test_stage_pass_refuses_a_bad_pad_before_go red.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import types

import pytest

from flliper.srt import formhp_pf2b_exec as X
from flliper.srt import formhp_pf2b_meta as M
from flliper.srt import formhp_pf2b_program as PG


def _padded_block(width=16, real=(10, 5)):
    segs = []
    start = 0
    for o, n in enumerate(real):
        segs.append(PG.ReqSeg(req=o, start=start, length=n, prefix=0, pos0=0))
        start += n
    if start < width:
        segs.append(PG.ReqSeg(req=-1, start=start, length=width - start, prefix=0, pos0=0))
    return PG.ArgBlock(seq=0, pass_no=0, row0=0, rows=width, layer0=0, layer1=4, segs=tuple(segs))


def test_pad_dryrun_accepts_a_well_formed_padded_block():
    assert M.pad_dryrun([_padded_block()]) is None
    assert M.pad_dryrun([_padded_block(width=15)]) is None        # already full, no scratch


def test_pad_dryrun_refuses_scratch_not_last_and_bad_tiling():
    # scratch FIRST but validly tiled (start 0,1,11), so ArgBlock construction passes and pad_dryrun sees the order defect
    bad = PG.ArgBlock(seq=0, pass_no=0, row0=0, rows=16, layer0=0, layer1=4,
                      segs=(PG.ReqSeg(-1, 0, 1, 0, 0), PG.ReqSeg(0, 1, 10, 0, 0), PG.ReqSeg(1, 11, 5, 0, 0)))
    assert "not last" in M.pad_dryrun([bad])
    two = PG.ArgBlock(seq=0, pass_no=0, row0=0, rows=16, layer0=0, layer1=4,
                      segs=(PG.ReqSeg(0, 0, 8, 0, 0), PG.ReqSeg(-1, 8, 4, 0, 0), PG.ReqSeg(-1, 12, 4, 0, 0)))
    assert "scratch segments" in M.pad_dryrun([two])


def test_pad_dryrun_refuses_a_bad_spec():
    # prefix != pos0 is a batch_spec ValueError -> a named dry-run refusal, never a crash after GO
    bad = PG.ArgBlock(seq=0, pass_no=0, row0=0, rows=10, layer0=0, layer1=4,
                      segs=(PG.ReqSeg(0, 0, 10, 3, 0),))
    assert "dry-run failed" in M.pad_dryrun([bad])


def test_stage_pass_refuses_a_bad_pad_before_go(monkeypatch):
    ex = X.HostPassExecutor.__new__(X.HostPassExecutor)
    ex._track = lambda run: None
    ex._line = lambda run: None
    run = X.EpisodeRun.__new__(X.EpisodeRun)
    run.env = types.SimpleNamespace()
    run.went = False
    run.reason = ""
    run.phase = "ready"
    run._release = lambda: None
    run.order = None                                             # R7 point 2: _stage_pass reads run.order for the track check (nothing tracked here)
    run.passes = types.SimpleNamespace(pass_blocks=lambda reqs, last: types.SimpleNamespace(blocks=[_padded_block()]))
    monkeypatch.setattr(M, "pad_dryrun", lambda blocks, width=None: "block 0: the scratch segment is not last (the real rows must stay the prefix)")
    called = []
    monkeypatch.setattr(X, "go_record", lambda pb: called.append(1))
    out = ex._stage_pass(run, None, None, [])
    assert out is None and run.phase == "ended"
    assert "pad dry-run" in run.reason and "not last" in run.reason
    assert not called                                            # GO was never reached -- the refusal is BEFORE it


def test_stage_pass_a_good_pad_reaches_go(monkeypatch):
    ex = X.HostPassExecutor.__new__(X.HostPassExecutor)
    ex._track = lambda run: None
    ex._line = lambda run: None
    run = X.EpisodeRun.__new__(X.EpisodeRun)
    run.env = types.SimpleNamespace(control=None)
    run.went = False
    run.reason = ""
    run.phase = "ready"
    run._release = lambda: None
    run.order = None                                             # R7 point 2: _stage_pass reads run.order for the track check (nothing tracked here)
    run.passes = types.SimpleNamespace(pass_blocks=lambda reqs, last: types.SimpleNamespace(blocks=[_padded_block()]))
    called = []

    def stop_at_go(pb):
        called.append(1)
        raise RuntimeError("stop after GO")                      # caught by _stage_pass -> the GO-not-sent refusal

    monkeypatch.setattr(X, "go_record", stop_at_go)
    out = ex._stage_pass(run, None, None, [])
    assert called and out is None                                # the dry-run passed, GO was attempted (then stopped by the stub)

# -- review C-dryrun: a full segment table leaves no place for the scratch segment ------------------------------------------------------

def _full_table_block(width=32, n=PG.ARG_MAX_REQS):
    segs = tuple(PG.ReqSeg(req=i, start=i, length=1, prefix=0, pos0=0) for i in range(n))
    return PG.ArgBlock(seq=0, pass_no=0, row0=0, rows=n, layer0=0, layer1=4, segs=segs)


def test_pad_dryrun_refuses_an_unpadded_narrow_block_with_a_full_table():
    """ARG_MAX_REQS real segments in a block narrower than the width: _pad_block cannot add the scratch (table full) -> the stage would meet a new
    width = a LATE CAPTURE. Named refusal BEFORE GO. No width given (padding off) = the old behavior; a full-width block with a full table is fine."""
    b = _full_table_block()
    why = M.pad_dryrun([b], width=32)
    assert why and "not padded" in why and "LATE CAPTURE" in why and f"{PG.ARG_MAX_REQS}/{PG.ARG_MAX_REQS}" in why
    assert M.pad_dryrun([b]) is None                                   # padding off: the tail width is the old, accepted form
    assert M.pad_dryrun([b], width=PG.ARG_MAX_REQS) is None            # exactly full width: nothing to pad
    assert M.pad_dryrun([_padded_block(width=32)], width=32) is None   # a padded block passes


def test_mutant_width_check_removed_lets_the_full_table_through(monkeypatch):
    """MUTANT (pytest.raises as in ropecache): pad_dryrun ignores the width -> the pin of the refusal must go RED. The previous form asserted the mutant's own
    return value (a tautology: it passed whatever the pin said)."""
    orig = M.pad_dryrun
    test_pad_dryrun_refuses_an_unpadded_narrow_block_with_a_full_table()          # green on the real code
    monkeypatch.setattr(M, "pad_dryrun", lambda blocks, width=None: orig(blocks, None))
    with pytest.raises(AssertionError):
        test_pad_dryrun_refuses_an_unpadded_narrow_block_with_a_full_table()
