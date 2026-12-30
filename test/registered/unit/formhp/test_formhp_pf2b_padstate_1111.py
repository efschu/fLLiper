# SPDX-License-Identifier: Apache-2.0
"""pf2b-prefill-pf2b-1111 part 4c review C2: the 3080 _state_out iterated pass_ordinals INCLUDING the padding scratch ordinal (-1, 0)
without a req < 0 skip -> one STATE_OUT payload too many. The host's _state_home receives one payload per REAL request, so the extra one
shifts every later pass onto request 0 / hangs the credits. Now _state_out skips req < 0 (the scratch slot's GDN state stays on the card).

Tested with the REAL _RealStage._state_out at a filled (padded) block -- pass_ordinals over the block carries the scratch, the function
under test is the code itself.
MUTANT (source run): _state_out without the req < 0 skip sends the extra payload -> test_state_out_skips_the_scratch red (3 instead of 2).
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import types

import torch

from flliper.srt import formhp_pf2b_exec as X
from flliper.srt import formhp_pf2b_program as PG
from flliper.srt import formhp_pf2b_stagesvc as SV
from flliper.srt.pdflip import p_layer_split as PLS


def _padded_block(width=16, real=(10, 5)):
    segs = []
    start = 0
    for o, n in enumerate(real):
        segs.append(PG.ReqSeg(req=o, start=start, length=n, prefix=0, pos0=0))
        start += n
    if start < width:
        segs.append(PG.ReqSeg(req=-1, start=start, length=width - start, prefix=0, pos0=0))
    return PG.ArgBlock(seq=0, pass_no=0, row0=0, rows=width, layer0=0, layer1=4, segs=tuple(segs))


def _stage(monkeypatch, calls, gdn_segs=None):
    monkeypatch.setattr(X, "payload_spec", lambda *a, **k: [])
    monkeypatch.setattr(X, "pack_payload", lambda *a, **k: b"x")
    monkeypatch.setattr(PLS, "writeback_payload", lambda *a, **k: {})
    return types.SimpleNamespace(
        segs=gdn_segs if gdn_segs is not None else [types.SimpleNamespace(gdn=[0, 1], li=2)],
        pools=types.SimpleNamespace(kv_of=lambda l: None, state_of=lambda l: None),
        clock={"state_out": 0},
        _state_idx=lambda o: torch.zeros(1, dtype=torch.int64),
        _send_bytes=lambda kind, li, buf: calls.append((kind, li)),
    )


def test_state_out_skips_the_scratch(monkeypatch):
    calls = []
    fs = _stage(monkeypatch, calls)
    SV._RealStage._state_out(fs, [(0, 0), (1, 4), (-1, 0)])         # pass_ordinals includes the scratch (-1, 0)
    assert len(calls) == 2 and fs.clock["state_out"] == 2          # one payload per REAL request, none for the scratch
    assert all(li == 2 for _k, li in calls)


def test_state_out_skips_scratch_from_a_padded_block(monkeypatch):
    """The filled block's own pass_ordinals carry the scratch last; two GDN segments each send only the real requests."""
    calls = []
    fs = _stage(monkeypatch, calls, gdn_segs=[types.SimpleNamespace(gdn=[0], li=2), types.SimpleNamespace(gdn=[1], li=3)])
    ords = SV.pass_ordinals([_padded_block()])
    assert ords == [(0, 0), (1, 0), (-1, 0)]                       # the scratch IS in the ordinals (the skip is necessary)
    SV._RealStage._state_out(fs, ords)
    assert len(calls) == 4 and fs.clock["state_out"] == 4          # 2 real requests x 2 GDN segments, no scratch payload
    assert sorted(li for _k, li in calls) == [2, 2, 3, 3]


def test_state_out_no_scratch_sends_every_request(monkeypatch):
    """Without a scratch ordinal every request sends -- the skip changes nothing on the unpadded path."""
    calls = []
    fs = _stage(monkeypatch, calls)
    SV._RealStage._state_out(fs, [(0, 0), (1, 4)])
    assert len(calls) == 2 and fs.clock["state_out"] == 2