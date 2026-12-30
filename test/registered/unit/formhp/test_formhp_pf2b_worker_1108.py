"""formhp-pf2b-runner-1108 S1g part 5: three stages as three concurrent "processes" (threads that share nothing but their hand-off windows)
composed from StageWorker + FlagHandoffSender / Receiver (S-E5 flag words, CPU form) + StageGraphs; the outputs equal the sequential run
(coherence, allclose); a tail micro-batch of another width runs eager; the hand-off rings of depth 2 hold the producers back as they must.
"""

from __future__ import annotations

import threading

import pytest
import torch

from flliper.srt import formhp_devorder as DO
from flliper.srt import formhp_pf2b_link as LK
from flliper.srt import formhp_pf2b_program as P
from flliper.srt import formhp_pf2b_worker as WK
from flliper.srt.layers.moe import formhp_pfcpp as _pf
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

needs_cpu_ops = pytest.mark.skipif(not _pf.se5_available("cpu"), reason="S-E5 stream ops (CPU build) not available")
D, L, W = 8, 9, 6


def _weights():
    g = torch.Generator().manual_seed(4)
    return [torch.randn(D, D, generator=g) * 0.4 for _ in range(L)]


def _layer(Ws):
    return lambda l, x, blk: x + torch.tanh(x @ Ws[l])


@needs_cpu_ops
def test_three_stage_processes_equal_sequential():
    Ws = _weights()
    rows = [W, W, W, W, 4]                       # the last one a tail: eager
    x0 = torch.randn(sum(rows), D, generator=torch.Generator().manual_seed(1))
    off = [0]
    for r in rows:
        off.append(off[-1] + r)
    blocks = [P.ArgBlock(seq=j, pass_no=0, row0=off[j], rows=r, layer0=0, layer1=L, segs=(P.ReqSeg(0, 0, r, off[j], off[j]),))
              for j, r in enumerate(rows)]
    lay = P.HandoffLayout(width=W, depth=2, hc_row_bytes=D * 4)
    win = {k: (torch.zeros(lay.required_bytes, dtype=torch.uint8), torch.zeros(lay.flag_bytes, dtype=torch.uint8)) for k in ("ab", "bc")}
    graphs = [LK.StageGraphs(W, capture=_fake_capture) for _ in range(3)]
    A = WK.StageWorker((0, 3), layer_fn=_layer(Ws), hc_cols=D, dtype=torch.float32, graphs=graphs[0],
                       sender=LK.FlagHandoffSender(lay, win["ab"][0], win["ab"][1], timeout_s=5.0))
    B = WK.StageWorker((3, 7), layer_fn=_layer(Ws), hc_cols=D, dtype=torch.float32, graphs=graphs[1],
                       receiver=LK.FlagHandoffReceiver(lay, win["ab"][0], win["ab"][1], DO.DevOrderChain(timeout_s=5.0)),
                       sender=LK.FlagHandoffSender(lay, win["bc"][0], win["bc"][1], timeout_s=5.0))
    C = WK.StageWorker((7, 9), layer_fn=_layer(Ws), hc_cols=D, dtype=torch.float32, graphs=graphs[2],
                       receiver=LK.FlagHandoffReceiver(lay, win["bc"][0], win["bc"][1], DO.DevOrderChain(timeout_s=5.0)))
    res: dict = {}
    errs: list = []

    def go(w, **kw):
        try:
            res.update(w.run(blocks, **kw))
        except BaseException as e:  # noqa: BLE001
            errs.append(e)
    ths = [threading.Thread(target=go, args=(A,), kwargs={"first_input": lambda b: x0[b.row0 - 0: b.row0 + b.rows].clone()}),
           threading.Thread(target=go, args=(B,)), threading.Thread(target=go, args=(C,))]
    for t in ths:
        t.start()
    for t in ths:
        t.join(30)
    assert not errs, errs
    for j, b in enumerate(blocks):
        ref = x0[b.row0:b.row0 + b.rows]
        for l in range(L):
            ref = ref + torch.tanh(ref @ Ws[l])
        assert torch.allclose(res[j], ref, rtol=1e-5, atol=1e-5), f"mb {j}"
    for g in graphs:
        assert g.stats["captured"] == 1 and g.stats["eager"] == 1 and g.stats["replayed"] == 4
    assert A.clock["mbs"] == B.clock["mbs"] == C.clock["mbs"] == len(rows)


def _fake_capture(fn, static_in):
    """Like a CUDA graph: a static output allocated once, every replay writes into it from the static input."""
    static_out = fn(static_in).clone()

    def replay():
        static_out.copy_(fn(static_in))
    return LK._Captured(replay=replay, static_in=static_in, static_out=static_out)
