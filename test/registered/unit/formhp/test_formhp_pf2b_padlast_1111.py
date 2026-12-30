# SPDX-License-Identifier: Apache-2.0
"""pf2b-prefill-pf2b-1111 part 4c: the last micro-batch of a pass is padded to the full width with a scratch segment (U2 contract §3).

The V100 stage captures a graph per (width, n) form; a random tail width per pass costs a fresh capture (1-2.3 s). Padding the tail to W with a
scratch segment (req = -1, appended LAST) leaves only (W, n <= R+1) forms -- captured once, kept warm. The scratch rows compute but write nothing
home: every write-back (KV / STATE / logit / compressed keys / ring tails) skips req < 0, and the peer's KV_OUT sends the real-row prefix.

Pinned (CPU):
  * pass_blocks pads the last block to width (scratch last, pos0 0, prefix 0), leaves the others, keeps the logits, switch off = no pad;
  * a full block / a full segment table is a no-op; the ArgBlock tiling invariant holds (rows == sum of lengths);
  * ks_tail_positions (the ONE shared rule) skips the scratch segment -- host and V100 agree on n_ks;
  * RunnerSlots gives the scratch ordinal one width of token slots, a real ordinal max_ctx; loc_of bounds the scratch by the width;
  * MUTANT: padding disabled leaves the tail width (the defect).
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import types

import pytest
import torch

from flliper.srt import formhp_pf2b_meta as MT
from flliper.srt import formhp_pf2b_passes as PS
from flliper.srt import formhp_pf2b_program as PG


def _reqs():
    return [PS.PassReq(rid="a", rows=10, prefix=0, finishes=True), PS.PassReq(rid="b", rows=5, prefix=4, finishes=False)]


def test_last_block_is_padded_to_width_scratch_last():
    ep = PS.EpisodePasses(width=16, n_layers=4, episode=1, max_reqs=8)
    pb = ep.pass_blocks(_reqs(), last=True)
    b = pb.blocks[-1]
    assert b.rows == 16
    real = [s for s in b.segs if s.req >= 0]
    scratch = [s for s in b.segs if s.req < 0]
    assert len(scratch) == 1
    sc = scratch[0]
    assert sc.start == sum(s.length for s in real) and sc.pos0 == 0 and sc.prefix == 0
    assert sc.length == 16 - sum(s.length for s in real)
    assert b.segs[-1].req == -1                       # scratch is LAST (the real rows stay the prefix)
    assert sum(s.length for s in b.segs) == b.rows    # the tiling invariant
    # logits unchanged: only the finishing real request, no scratch row
    assert pb.logit_rows == {b.seq: [(0, 9)]}
    # earlier blocks (if any) are not padded
    for ob in pb.blocks[:-1]:
        assert all(s.req >= 0 for s in ob.segs)


def test_switch_off_keeps_the_tail_width(monkeypatch):
    monkeypatch.setenv(PS.PAD_LAST_ENV, "0")
    ep = PS.EpisodePasses(width=16, n_layers=4, episode=1)
    pb = ep.pass_blocks(_reqs(), last=True)
    assert pb.blocks[-1].rows == 15 and all(s.req >= 0 for s in pb.blocks[-1].segs)


def test_full_block_and_full_table_are_noops():
    ep = PS.EpisodePasses(width=15, n_layers=4, episode=1)   # exactly full
    pb = ep.pass_blocks(_reqs(), last=True)
    assert pb.blocks[-1].rows == 15 and all(s.req >= 0 for s in pb.blocks[-1].segs)
    # a block already at ARG_MAX_REQS segments cannot take a scratch segment
    full = PG.ArgBlock(seq=0, pass_no=0, row0=0, rows=PG.ARG_MAX_REQS, layer0=0, layer1=4,
                       segs=tuple(PG.ReqSeg(req=i, start=i, length=1, prefix=0, pos0=0) for i in range(PG.ARG_MAX_REQS)))
    assert PS._pad_block(full, PG.ARG_MAX_REQS + 4) is full


def test_ks_tail_positions_skips_the_scratch():
    real = PG.ReqSeg(req=0, start=0, length=6, prefix=0, pos0=0)
    scratch = PG.ReqSeg(req=-1, start=6, length=2, prefix=0, pos0=0)
    got = PG.ks_tail_positions([real, scratch], 4)
    assert got == [(0, 4), (0, 5)]                    # only the real segment's open tail (6 % 4 = 2)
    assert all(o >= 0 for o, _p in got)


class _Alloc:
    page_size = 1

    def __init__(self):
        self.next = 0
        self.freed = []

    def alloc(self, n):
        out = torch.arange(self.next, self.next + n, dtype=torch.int64)
        self.next += n
        return out

    def free(self, locs):
        self.freed.append(locs)


class _Pool:
    def __init__(self, rows=8):
        self.req_to_token = torch.zeros(rows, 4096, dtype=torch.int64)
        self.used = 0

    def alloc(self, frs):
        out = []
        for fr in frs:
            fr.req_pool_idx = self.used
            out.append(self.used)
            self.used += 1
        return out

    def free(self, fr):
        pass


def test_runner_slots_scratch_is_one_width():
    runner = types.SimpleNamespace(req_to_token_pool=_Pool(), token_to_kv_pool_allocator=_Alloc())
    slots = MT.RunnerSlots(runner, max_ctx=1000, scratch_rows=16)
    r0 = slots.req_slot(0)
    s = slots.req_slot(-1)
    assert r0 != s
    assert slots.loc_of(0, 0, 1000) == list(range(1000))         # a real ordinal: max_ctx
    assert slots.loc_of(-1, 0, 16) == list(range(1000, 1016))    # the scratch: one width, after the real run
    with pytest.raises(ValueError):
        slots.loc_of(-1, 0, 17)                                  # beyond the scratch width
    slots.release()


def test_mutant_no_padding_leaves_the_tail(monkeypatch):
    """MUTANT: the pad switch ignored / _pad_block a no-op -> the tail width remains (a new V100 capture per pass)."""
    monkeypatch.setattr(PS, "_pad_block", lambda b, width: b)
    ep = PS.EpisodePasses(width=16, n_layers=4, episode=1)
    pb = ep.pass_blocks(_reqs(), last=True)
    assert pb.blocks[-1].rows == 15 and all(s.req >= 0 for s in pb.blocks[-1].segs)


# -- review C-dryrun: a pass with ARG_MAX_REQS requests leaves a segment place free for the scratch -----------------------------------------

def _many(n, rows=1):
    return [PS.PassReq(rid=f"r{i}", rows=rows, prefix=0, finishes=True) for i in range(n)]


def test_micro_batch_blocks_leaves_a_segment_place_free_for_the_scratch():
    passes = [[(i, 1, 0) for i in range(PG.ARG_MAX_REQS)]]            # 16 requests, 16 rows, width 32: ONE narrow block with a full table
    raw = PG.micro_batch_blocks(passes, 32, 0, 4)
    assert len(raw) == 1 and len(raw[0].segs) == PG.ARG_MAX_REQS      # without pad_slot: no place for the scratch
    cut = PG.micro_batch_blocks(passes, 32, 0, 4, pad_slot=True)
    assert [len(b.segs) for b in cut] == [PG.ARG_MAX_REQS - 1, 1]     # cut at a request boundary after 15 segments
    assert sum(b.rows for b in cut) == PG.ARG_MAX_REQS and cut[-1].flags & PG.F_LAST_OF_PASS and not cut[0].flags & PG.F_LAST_OF_PASS
    assert cut[1].segs[0].req == PG.ARG_MAX_REQS - 1 and cut[1].segs[0].start == 0
    full = PG.micro_batch_blocks([[(i, 2, 0) for i in range(PG.ARG_MAX_REQS)]], 32, 0, 4, pad_slot=True)
    assert [len(b.segs) for b in full] == [PG.ARG_MAX_REQS]           # a block that IS the full width needs no scratch: 16 segments stay


def test_pass_with_a_full_table_is_padded_to_width_and_passes_the_dryrun():
    ep = PS.EpisodePasses(width=32, n_layers=4, episode=1, max_reqs=PG.ARG_MAX_REQS)
    pb = ep.pass_blocks(_many(PG.ARG_MAX_REQS), last=True)
    assert len(pb.blocks) == 2
    for b in pb.blocks:
        assert b.rows == 32 and len(b.segs) <= PG.ARG_MAX_REQS and b.segs[-1].req == -1      # every block is the full width, scratch last
        assert sum(s.length for s in b.segs) == b.rows
    assert MT.pad_dryrun(pb.blocks, width=32) is None
    assert sorted(o for b in pb.blocks for o, _r in pb.logit_rows.get(b.seq, [])) == list(range(PG.ARG_MAX_REQS))   # every request finishes once


def test_mutant_no_free_place_leaves_an_unpadded_narrow_block(monkeypatch):
    """MUTANT: micro_batch_blocks ignores pad_slot (the old cut) -> the 16-segment narrow block cannot take the scratch and the dry-run names the LATE CAPTURE."""
    orig = PS.micro_batch_blocks
    monkeypatch.setattr(PS, "micro_batch_blocks", lambda *a, **k: orig(*a, **{**k, "pad_slot": False}))
    ep = PS.EpisodePasses(width=32, n_layers=4, episode=1, max_reqs=PG.ARG_MAX_REQS)
    pb = ep.pass_blocks(_many(PG.ARG_MAX_REQS), last=True)
    why = MT.pad_dryrun(pb.blocks, width=32)
    assert why and "LATE CAPTURE" in why
