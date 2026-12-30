# SPDX-License-Identifier: Apache-2.0
"""pf2b-prefill-pf2b-1111 part 4c review C3: exec.py stored the DFLASH aux with W rows (a remote stage captures the full padded width),
but _final_logits scattered it with the real-row indices (_rows_of skips req < 0) -> a shape mismatch (W rows into 15 home rows). Now it
scatters only the real PREFIX of each capture (the host's own capture is already real rows, a remote stage's is the full width with the
scratch last), so both shapes land without a mismatch.

Tested with the REAL _final_logits including the aux path (only the model's logits_processor / mixer are stubbed).
MUTANT (source run): _final_logits without the g[:real_rows] slice scatters W rows into the real home rows -> RuntimeError (shape
mismatch) -> test_final_logits_scatters_remote_full_width_aux red.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import types

import torch

from flliper.srt import formhp_pf2b_exec as X
from flliper.srt import formhp_pf2b_passes as PS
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


def _final_pr(aux_rows):
    pr = X._PassRunner.__new__(X._PassRunner)
    pr.reqs = [PS.PassReq("a", 10, 0, finishes=True), PS.PassReq("b", 5, 0, finishes=False)]
    pr.fb = types.SimpleNamespace(input_ids=torch.arange(15, dtype=torch.int32))
    pr.logit_rows = {0: torch.ones(8), 1: torch.ones(8)}
    pr.row0 = {0: 0, 1: 10}                                       # the home row of each request (C3 fixture: _rows_of needs row0 / pre)
    pr.pre = {0: 0, 1: 0}
    pr.pb = types.SimpleNamespace(blocks=[_padded_block()])
    pr.run = types.SimpleNamespace(passes=types.SimpleNamespace(ordinal={"a": 0, "b": 1}))
    pr.aux = {0: {0: torch.full((aux_rows, 8), 7.0)}}
    inner = types.SimpleNamespace(hidden_size=8, _dflash_completed_layer_ids=[0],
                                  hyper_connection_mixer=types.SimpleNamespace(mix=lambda rows: (rows, None)))
    captured = {}

    def lp(input_ids, full, lm_head, fb, aux):
        captured["aux"] = aux
        return "logits"

    m = types.SimpleNamespace(model=inner, capture_aux_hidden_states=True, lm_head=object(), logits_processor=lp)
    pr.mr = types.SimpleNamespace(model=m)
    return pr, captured


def test_final_logits_scatters_remote_full_width_aux(monkeypatch):
    pr, captured = _final_pr(aux_rows=16)                          # a remote stage's aux: full width, scratch last
    out = X._final_logits(pr)
    assert out == "logits"
    a = captured["aux"][0]
    assert a.shape == (15, 8)                                      # T x H, no shape mismatch
    assert float(a.sum()) == 15 * 8 * 7.0                          # the real prefix landed in every home row


def test_final_logits_scatters_host_real_row_aux(monkeypatch):
    pr, captured = _final_pr(aux_rows=15)                          # the host's own capture: already real rows
    X._final_logits(pr)
    assert captured["aux"][0].shape == (15, 8) and float(captured["aux"][0].sum()) == 15 * 8 * 7.0