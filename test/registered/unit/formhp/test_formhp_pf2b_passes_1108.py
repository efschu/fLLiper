"""formhp-pf2b-runner-1108 S1g part 6: an episode over SEVERAL scheduler passes (formhp_pf2b_passes) on three "ranks" (threads that share only
their link windows): the host feeds the first segment (input link), runs the middle one and collects the logit rows (output link); the layers
are STATEFUL per request (a GDN-like state slot = the request's ordinal, read through static metadata only), so the test checks that

* the state of every request carries across micro-batches AND passes, requests may join in a later pass, tails run eager;
* a graph capture (warm-up + capture execute the layer) writes only the SCRATCH slot, never a real request's state (``prime``);
* every rank derives the same argument blocks / ordinals / logit rows from its own copy of the passes;
* the output link carries exactly the last row of every request whose prefill completes in the pass, equal to the sequential run.
"""

from __future__ import annotations

import threading

import pytest
import torch

from flliper.srt import formhp_devorder as DO
from flliper.srt import formhp_pf2b_link as LK
from flliper.srt import formhp_pf2b_passes as PS
from flliper.srt import formhp_pf2b_program as P
from flliper.srt import formhp_pf2b_worker as WK
from flliper.srt.layers.moe import formhp_pfcpp as _pf
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _legacy_no_pad(monkeypatch):
    """pf2b-prefill-pf2b-1111 part 4c: these tests pin the ORIGINAL tail-width contract (the switch-off path). The default-ON padding
    (scratch segment to the full width) is pinned separately in test_formhp_pf2b_padlast_1111.py."""
    monkeypatch.setenv(PS.PAD_LAST_ENV, "0")

needs_cpu_ops = pytest.mark.skipif(not _pf.se5_available("cpu"), reason="S-E5 stream ops (CPU build) not available")
D, L, W, R = 8, 9, 4, 4                      # hidden, layers, width, request slots (+1 scratch)
SEGS = [("a", 0, 3), ("h", 3, 6), ("b", 6, 9)]
PASSES = [
    [PS.PassReq("A", 12, 0), PS.PassReq("B", 5, 0, True)],
    [PS.PassReq("A", 8, 12), PS.PassReq("C", 3, 0, True)],
    [PS.PassReq("A", 7, 20, True)],
]


class Meta:
    """The static metadata of one stage: row -> state slot, refreshed from the argument block before every replay."""

    def __init__(self):
        self.row_req = torch.zeros(W, dtype=torch.long)

    def refresh(self, blk):
        for s in blk.segs:
            self.row_req[s.start:s.start + s.length] = s.req


def _weights():
    g = torch.Generator().manual_seed(4)
    return [torch.randn(D, D, generator=g) * 0.4 for _ in range(L)]


def _stateful(Ws, S, meta):
    def layer(l, x, _blk):
        rr = meta.row_req[: x.shape[0]]
        y = x + torch.tanh(x @ Ws[l]) + 0.5 * torch.tanh(S[l][rr])
        S[l].index_add_(0, rr, 0.1 * x)
        return y
    return layer


def _scratch():
    return P.ArgBlock(seq=0, pass_no=0, row0=0, rows=W, layer0=0, layer1=L, segs=(P.ReqSeg(R, 0, W, 0, 0),))


def _inputs():
    g = torch.Generator().manual_seed(1)
    return [torch.randn(sum(r.rows for r in ps), D, generator=g) for ps in PASSES]


def _reference(Ws, X):
    S = [torch.zeros(R + 1, D) for _ in range(L)]
    meta = Meta()
    lay = _stateful(Ws, S, meta)
    ep = PS.EpisodePasses(W, L)
    out = {}
    for p, ps in enumerate(PASSES):
        pb = ep.pass_blocks(ps, last=p == len(PASSES) - 1)
        for b in pb.blocks:
            x = X[p][b.row0:b.row0 + b.rows]
            meta.refresh(b)
            for l in range(L):
                x = lay(l, x, b)
            for o, r in pb.logit_rows.get(b.seq, []):
                out[o] = x[r]
    return out, S


def _win(lay):
    return torch.zeros(lay.required_bytes, dtype=torch.uint8), torch.zeros(lay.flag_bytes, dtype=torch.uint8)


@needs_cpu_ops
@pytest.mark.parametrize("prime", [True, False])
def test_multi_pass_episode_equals_sequential(prime):
    Ws, X = _weights(), _inputs()
    ref, S_ref = _reference(Ws, X)
    hand = P.HandoffLayout(width=W, depth=2, hc_row_bytes=D * 4)
    outl = P.HandoffLayout(width=R, depth=2, hc_row_bytes=D * 4)
    win = {"in": _win(hand), "ah": _win(hand), "hb": _win(hand), "out": _win(outl)}
    snd = lambda k, lay: LK.FlagHandoffSender(lay, win[k][0], win[k][1], timeout_s=5.0)                      # noqa: E731
    rcv = lambda k, lay: LK.FlagHandoffReceiver(lay, win[k][0], win[k][1], DO.DevOrderChain(timeout_s=5.0))  # noqa: E731
    states = {c: [torch.zeros(R + 1, D) for _ in range(L)] for c in ("a", "h", "b")}
    metas = {c: Meta() for c in ("a", "h", "b")}
    graphs = {c: LK.StageGraphs(W, capture=_fake_capture) for c in ("a", "h", "b")}
    passes = {c: PS.EpisodePasses(W, L) for c in ("feed", "a", "h", "b", "collect")}   # one copy per rank / stream: same blocks
    pbs = {}

    def mk(c, l0, l1, **kw):
        return WK.StageWorker((l0, l1), layer_fn=_stateful(Ws, states[c], metas[c]), hc_cols=D, dtype=torch.float32, graphs=graphs[c],
                              meta_refresh=metas[c].refresh, scratch_block=_scratch() if prime else None, **kw)

    stages = {
        "feed": WK.StageWorker((0, 0), hc_cols=D, dtype=torch.float32, sender=snd("in", hand)),
        "a": mk("a", 0, 3, receiver=rcv("in", hand), sender=snd("ah", hand)),
        "h": mk("h", 3, 6, receiver=rcv("ah", hand), sender=snd("hb", hand)),
        "b": mk("b", 6, 9, receiver=rcv("hb", hand), sender=snd("out", outl)),
        "collect": WK.StageWorker((0, 0), hc_cols=D, dtype=torch.float32, receiver=rcv("out", outl)),
    }
    got, errs = {}, []

    def go(name):
        try:
            st = stages[name]
            st.begin()
            for p, ps in enumerate(PASSES):
                pb = passes[name].pass_blocks(ps, last=p == len(PASSES) - 1)
                pbs.setdefault(name, []).append(pb)
                if name == "b":
                    st.out_select = pb.out_select
                if name == "collect":
                    st.in_rows = pb.in_rows
                res = st.run_blocks(pb.blocks, first_input=lambda b, p=p: X[p][b.row0:b.row0 + b.rows].clone())
                for seq, rows in res.items():
                    for (o, _r), row in zip(pb.logit_rows[seq], rows):
                        got[o] = row
            st.end()
        except BaseException as e:  # noqa: BLE001
            errs.append((name, e))

    ths = [threading.Thread(target=go, args=(n,)) for n in stages]
    for t in ths:
        t.start()
    for t in ths:
        t.join(30)
    assert not errs, errs
    for n in stages:   # every rank derived the same blocks
        assert [b.pack() for pb in pbs[n] for b in pb.blocks] == [b.pack() for pb in pbs["feed"] for b in pb.blocks]
    assert sorted(got) == sorted(ref) == [0, 1, 2]
    same = all(torch.allclose(got[o], ref[o], rtol=1e-5, atol=1e-5) for o in ref)
    real_state_ok = all(torch.allclose(states[c][l][:R], S_ref[l][:R], atol=1e-5) for c, (_cc, a, b) in zip(("a", "h", "b"), SEGS)
                        for l in range(a, b))
    if prime:
        assert same and real_state_ok
        for c in ("a", "h", "b"):
            assert graphs[c].stats["captured"] == 1 and graphs[c].stats["eager"] > 0
    else:   # without the scratch slot the capture writes the first block's request state: the result must differ (the bug is real)
        assert not (same and real_state_ok)


def test_pass_blocks_numbering_and_logit_rows():
    ep = PS.EpisodePasses(W, L, episode=3)
    p0 = ep.pass_blocks(PASSES[0], last=False)
    p1 = ep.pass_blocks(PASSES[1], last=False)
    p2 = ep.pass_blocks(PASSES[2], last=True)
    seqs = [b.seq for pb in (p0, p1, p2) for b in pb.blocks]
    assert seqs == list(range(len(seqs)))
    assert {b.pass_no for b in p1.blocks} == {1} and all(b.episode == 3 for b in p2.blocks)
    assert not any(b.flags & P.F_LAST_OF_EPISODE for b in p0.blocks + p1.blocks)
    assert p2.blocks[-1].flags & P.F_LAST_OF_EPISODE and p0.blocks[-1].flags & P.F_LAST_OF_PASS
    assert ep.ordinal == {"A": 0, "B": 1, "C": 2}
    assert [o for v in p0.logit_rows.values() for o, _ in v] == [1]          # B finishes in pass 0, A not
    seg_a = [s for b in p1.blocks for s in b.segs if s.req == 0]
    assert seg_a[0].prefix == 12 and seg_a[0].pos0 == 12                         # A continues with its prefix
    for pb in (p0, p1, p2):                                                      # QSA grain: every extend prefix on a multiple of 4
        assert all(s.prefix % PS.QSA_GRAIN == 0 for b in pb.blocks for s in b.segs)
    assert [b.rows for b in p0.blocks] == [4, 4, 4, 4, 1]                        # width 4 = a multiple of the grain
    cut = PS.EpisodePasses(6, L).pass_blocks(PASSES[0], last=False)
    assert [b.rows for b in cut.blocks] == [4, 4, 4, 5]                          # width 6: cuts at 6 / 10 / 14 move down to the grain
    with pytest.raises(ValueError, match="QSA grain"):
        PS.EpisodePasses(W, L).pass_blocks([PS.PassReq("A", 8, 10)], last=True)
    with pytest.raises(RuntimeError, match="already ended"):
        ep.pass_blocks(PASSES[0], last=False)
    full = PS.EpisodePasses(W, L, max_reqs=2)
    full.pass_blocks(PASSES[0], last=False)
    with pytest.raises(PS.EpisodeFull, match="'C'"):
        full.pass_blocks(PASSES[1], last=False)
    assert PS.rank_stages(SEGS, "h", "h") == {"segments": [1], "feeds_input": True, "collects_output": True}


def _fake_capture(fn, static_in):
    """Like a CUDA graph capture: the warm-up / capture EXECUTE fn once (side effects included), a replay recomputes into the static output."""
    static_out = fn(static_in).clone()

    def replay():
        static_out.copy_(fn(static_in))
    return LK._Captured(replay=replay, static_in=static_in, static_out=static_out)
