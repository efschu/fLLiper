# SPDX-License-Identifier: Apache-2.0
"""pf2b-prefill-pf2b-1111 part 4c review C1: the host's _real_stage ran batch_spec over the padding scratch segment (req = -1) ->
KeyError(-1) on pr.slot_of -> StageAbort AFTER GO, the server dies. Now it runs the REAL rows only (the scratch is appended LAST, gets no
host slot and no write-back -- the PAD_SLOT_ID pattern: the remote stages compute the scratch into their own scratch slot), and pads its
output back to the full width so the hand-off carries W rows. The spec and the input ids stay consistent on the real rows (meta.fill over W
rows would not match a spec of the real rows).

Tested with the REAL _real_stage (only run_stage / batch_spec / _aux_ids are stubbed, the function under test is the code itself).
MUTANT (source run): _real_stage without the real-segment filter calls batch_spec over the scratch -> KeyError(-1) ->
test_real_stage_runs_real_rows_and_pads_output red.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import types

import torch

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


class _Pools:
    def locs(self, slot, pos0, n):
        return torch.arange(int(n), dtype=torch.int64)


def _pass_runner():
    pr = X._PassRunner.__new__(X._PassRunner)
    pr.slot_of = {0: 5, 1: 6}
    pr.row0 = {0: 0, 1: 10}
    pr.pre = {0: 0, 1: 0}
    pr.pools = _Pools()
    pr.run = types.SimpleNamespace(_meta=None)
    pr.order = types.SimpleNamespace(width=16, max_reqs=8)
    pr.aux = {}
    pr.mr = types.SimpleNamespace()
    return pr


def test_real_stage_runs_real_rows_and_pads_output(monkeypatch):
    pr = _pass_runner()
    fb = types.SimpleNamespace(input_ids=torch.arange(20, dtype=torch.int32), out_cache_loc=torch.zeros(20, dtype=torch.int64))
    blk = _padded_block()
    seen = {}
    real_batch_spec = M.batch_spec

    def spy_spec(b, req_slot, loc_of):
        seen["segs"] = tuple(int(s.req) for s in b.segs)
        seen["rows"] = int(b.rows)
        return real_batch_spec(b, req_slot, loc_of)

    def fake_run(mr, meta, l0, l1, x, first, last):
        seen["x_rows"] = None if x is None else int(x.shape[0])
        seen["spec_rows"] = int(meta.spec.rows) if hasattr(meta, "spec") else None
        return torch.ones(15, 8)

    monkeypatch.setattr(M, "batch_spec", spy_spec)
    monkeypatch.setattr(M, "run_stage", fake_run)
    monkeypatch.setattr(X, "_aux_ids", lambda mr: [])
    y = X._real_stage(pr.mr, fb, blk, 0, 4, None, True, pr)
    assert seen["segs"] == (0, 1) and seen["rows"] == 15           # the scratch never reached batch_spec (no KeyError(-1))
    assert seen["spec_rows"] == 15                                  # the spec is the real rows, consistent with the input ids
    assert y.shape[0] == 16                                         # output padded to the full width for the hand-off
    assert float(y[:15].sum()) == 15 * 8 and float(y[15].sum()) == 0.0
    # an input stream of W rows is reduced to the real prefix (the scratch is last)
    y2 = X._real_stage(pr.mr, fb, blk, 0, 4, torch.ones(16, 8), False, pr)
    assert seen["x_rows"] == 15 and y2.shape[0] == 16


def test_real_stage_full_block_is_unchanged(monkeypatch):
    """A block that is already full (no scratch) runs every row and pads nothing -- the default path stays."""
    pr = _pass_runner()
    fb = types.SimpleNamespace(input_ids=torch.arange(20, dtype=torch.int32), out_cache_loc=torch.zeros(20, dtype=torch.int64))
    blk = _padded_block(width=15)                                  # real (10, 5) fills 15, no scratch
    seen = {}
    real_batch_spec = M.batch_spec

    def spy_spec(b, req_slot, loc_of):
        seen["segs"] = tuple(int(s.req) for s in b.segs)
        return real_batch_spec(b, req_slot, loc_of)

    monkeypatch.setattr(M, "batch_spec", spy_spec)
    monkeypatch.setattr(M, "run_stage", lambda mr, meta, l0, l1, x, first, last: torch.ones(15, 8))
    monkeypatch.setattr(X, "_aux_ids", lambda mr: [])
    y = X._real_stage(pr.mr, fb, blk, 0, 4, None, True, pr)
    assert seen["segs"] == (0, 1) and y.shape[0] == 15 and float(y.sum()) == 15 * 8