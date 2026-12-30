"""formhp-pf2b-runner-1108 S1g part 3: the cross-process hand-off on S-E5's flag words and the graph cache per (segment, width)
(formhp_pf2b_link), on the CPU (DevOrderChain's CPU form: the chain waits in the calling thread; the stream ops' CPU kind).

* hand-off: the receiver gets exactly the sender's HC rows (and argument block) for every sequence number through a ring of depth 2; the
  arrive word carries the use, the CREDIT lands in the SENDER's credit window (the writer's window, never a remote read);
* the sender's credit wait: a put into a slot whose previous use was not consumed is held -- here it times out by name;
* graphs: the planned width is captured once and replayed (the static input refreshed), another width (a tail) runs eager.
"""

from __future__ import annotations

import pytest
import torch

from flliper.srt import formhp_devorder as DO
from flliper.srt import formhp_pf2b_link as LK
from flliper.srt import formhp_pf2b_program as P
from flliper.srt.layers.moe import formhp_pfcpp as _pf
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

needs_cpu_ops = pytest.mark.skipif(not _pf.se5_available("cpu"), reason="S-E5 stream ops (CPU build) not available")


def _windows(L):
    inbox = torch.zeros(L.required_bytes, dtype=torch.uint8)
    credit = torch.zeros(L.flag_bytes, dtype=torch.uint8)
    return inbox, credit


@needs_cpu_ops
def test_handoff_ring_carries_rows_and_credits_into_the_senders_window():
    L = P.HandoffLayout(width=8, depth=2, hc_row_bytes=16)
    inbox, credit = _windows(L)
    tx = LK.FlagHandoffSender(L, inbox, credit, timeout_s=2.0)
    rx = LK.FlagHandoffReceiver(L, inbox, credit, DO.DevOrderChain(timeout_s=2.0))
    for seq in range(6):
        hc = torch.arange(8 * 8, dtype=torch.bfloat16).reshape(8, 8) + seq
        arg = P.ArgBlock(seq=seq, pass_no=0, row0=0, rows=8, layer0=4, layer1=8, segs=(P.ReqSeg(0, 0, 8, seq * 8, seq * 8),)).pack()
        ids = torch.arange(8, dtype=torch.int32) * 1000 + seq                  # the token ids ride along (PLE on the stage)
        tx.put(seq, arg, hc, ids=ids)
        out = torch.zeros(8, 8, dtype=torch.bfloat16)
        oa = torch.zeros(P.ARG_BYTES, dtype=torch.uint8)
        oi = torch.zeros(8, dtype=torch.int32)
        rx.take(seq, 8, out, oa, out_ids=oi)
        assert torch.equal(out, hc) and torch.equal(oi, ids)
        assert P.ArgBlock.unpack(bytes(oa.numpy())).seq == seq
        k, u = L.slot_of(seq), L.use_of(seq)
        assert int(DO.Word.of(credit, L.consumed_flag(k)).view) == u          # the credit is in the sender's window
        assert int(DO.Word.of(inbox, L.arrive_flag(k)).view) == u


@needs_cpu_ops
def test_put_into_an_unconsumed_slot_is_held():
    L = P.HandoffLayout(width=4, depth=2, hc_row_bytes=8)
    inbox, credit = _windows(L)
    tx = LK.FlagHandoffSender(L, inbox, credit, timeout_s=0.3)
    hc = torch.zeros(4, 4, dtype=torch.bfloat16)
    tx.put(0, b"", hc)
    tx.put(1, b"", hc)
    with pytest.raises((DO.DevOrderTimeout, RuntimeError)):
        tx.put(2, b"", hc)                                                     # slot 0 use 1 was never consumed


def test_graph_cache_captures_once_replays_and_tails_run_eager():
    calls = {"capture": 0}

    def fake_capture(fn, static_in):
        calls["capture"] += 1
        box = {}

        def replay():
            box["out"] = fn(static_in)
        replay()
        cap = LK._Captured(replay=replay, static_in=static_in, static_out=None)
        cap.static_out = box
        return cap

    g = LK.StageGraphs(4, capture=fake_capture)
    fn = lambda x: x * 2   # noqa: E731
    for i in range(3):
        x = torch.full((4, 3), float(i))
        out = g.run(("seg1",), x, fn)
        assert torch.equal(out["out"], x * 2)
    tail = g.run(("seg1",), torch.ones(2, 3), fn)
    assert torch.equal(tail, torch.ones(2, 3) * 2)
    assert calls["capture"] == 1 and g.stats == {"captured": 1, "replayed": 3, "eager": 1}
    g2 = LK.StageGraphs(4)                                                     # the real CUDA capture on CPU tensors: eager
    assert torch.equal(g2.run("k", torch.ones(4, 2), fn), torch.ones(4, 2) * 2) and g2.stats["eager"] == 1


@needs_cpu_ops
def test_framed_handoff_v100_to_3080():
    """Fix A on the hand-off (formhp_pf2b_frame): the slot content goes framed, the sender fences, the receiver verifies + re-reads; a tile
    that never becomes right fails NAMED at the deadline instead of landing wrong bytes."""
    from flliper.srt import formhp_pf2b_frame as FR

    L = P.HandoffLayout(width=8, depth=2, hc_row_bytes=16, framed=True)
    inbox, credit = _windows(L)
    ss, rs = FR.FrameStats("v100b->3080a"), FR.FrameStats("v100b->3080a")
    tx = LK.FlagHandoffSender(L, inbox, credit, timeout_s=2.0, frame_salt=FR.salt(1, 4), frame_stats=ss)
    rx = LK.FlagHandoffReceiver(L, inbox, credit, DO.DevOrderChain(timeout_s=2.0), frame_salt=FR.salt(1, 4), frame_stats=rs,
                                frame_deadline_s=0.05)
    for seq in range(4):
        hc = torch.arange(8 * 8, dtype=torch.bfloat16).reshape(8, 8) + seq
        ids = torch.arange(8, dtype=torch.int32) + 100 * seq
        arg = P.ArgBlock(seq=seq, pass_no=0, row0=0, rows=8, layer0=4, layer1=8, segs=(P.ReqSeg(0, 0, 8, seq * 8, seq * 8),)).pack()
        tx.put(seq, arg, hc, ids=ids)
        out, oa, oi = torch.zeros(8, 8, dtype=torch.bfloat16), torch.zeros(P.ARG_BYTES, dtype=torch.uint8), torch.zeros(8, dtype=torch.int32)
        rx.take(seq, 8, out, oa, out_ids=oi)
        assert torch.equal(out, hc) and torch.equal(oi, ids) and P.ArgBlock.unpack(bytes(oa.numpy())).seq == seq
    assert ss.c["fences"] == 4 and rs.c["handoffs"] == 4 and rs.c["trailer_bad"] == 0 and rs.c["final_bad"] == 0
    # a stale tile (the slot's previous use) that never becomes visible: named failure, no wrong rows
    tx.put(4, arg, hc, ids=ids)
    k = L.slot_of(4)
    inbox[L.slot(k) + 600] ^= 0xFF
    with pytest.raises(RuntimeError, match="still wrong after the re-reads"):
        rx.take(4, 8, out, oa, out_ids=oi)
    assert rs.c["trailer_bad"] == 1 and rs.c["final_bad"] == 1 and rs.c["reread"] >= 1
