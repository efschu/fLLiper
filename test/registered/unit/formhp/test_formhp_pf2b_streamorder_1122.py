# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-streamorder-1122: a PF2b link sender without its own stream queues ALL of a put on the caller's current stream.

FINDING (Z1B56 408084c3ec / Z1B57 8301bab8bd, 21.11.): the first stage card's finiteness probe reads ``input_stream=ok weights=ok(179)
state_in=BAD['30.0', '30.1', '32.0', ...]`` -- the GDN state (and with it the K/V) the host sent for the request's prefix is garbage on arrival, every stage block
is NaN from block 0; the layout check of both sides says ok.

Cause, read in the code: ``FlagHandoffSender.put`` took ``sid = self.stream.cuda_stream if self.stream is not None else None`` for the credit WAIT and the ARRIVE
word and ran the payload COPY under ``torch.cuda.stream(self.stream)`` or, without a stream, on torch's current stream. A NULL handle is not "the current
stream" for the stream ops (formhp_pf.cu: ``cudaStream_t s = (cudaStream_t) w->stream``): it is CUDA's legacy default stream. The host's senders are built
without a stream (formhp_pf2b_exec ``_Wire.sender``) and the host's forwards run under the scheduler's ``forward_stream`` (managers/scheduler.py), a
non-blocking torch stream. So on the host the wait and the arrive word sat on stream 0 and the payload on forward_stream, unordered: the STATE payload -- thousands
of puts through two slots -- overwrote its slots long before the stage card took them, and an arrive word could pass the copy it announces. The stage side had
the order by hand for its byte links (formhp_pf2b_stagesvc._send_bytes: a side stream handed to the sender), the newer sender module by ``_sid`` (the current
stream).

Pinned here, CPU only (the three ops are observed where they are queued; CUDA's own ordering of one stream is not what is tested):
  * no stream given: the credit wait, the copy's stream context and the arrive word all get the CALLER's stream (plain and framed link);
  * a stream given: that stream, the caller's is not asked;
  * a host window: no stream at all (the CPU build waits on the calling thread), the ring still carries its rows;
  * the V100 weight lane (formhp_pf2b_v100w) follows the same rule.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import pytest
import torch

from flliper.srt import formhp_devorder as DO
from flliper.srt import formhp_pf2b_link as LK
from flliper.srt import formhp_pf2b_program as P
from flliper.srt.layers.moe import formhp_pfcpp as _pf

needs_cpu_ops = pytest.mark.skipif(not _pf.se5_available("cpu"), reason="S-E5 stream ops (CPU build) not available")


class _Stream:
    def __init__(self, handle):
        self.cuda_stream = handle


class _Spy:
    """Records the stream every op of a PUT is queued on (``active`` = a put is running: the receiver's chain uses the same stream ops for its own waits and
    credits); the ops themselves run as the CPU build runs them."""

    def __init__(self, monkeypatch, caller):
        self.ops, self.asked, self.active = [], 0, False
        wait0, write0 = _pf.stream_wait_u32, _pf.stream_write_u32

        def wait(addr, want, stream, **kw):
            if self.active:
                self.ops.append(("wait", stream))
            return wait0(addr, want, None, **kw)

        def write(addr, value, stream, **kw):
            if self.active:
                self.ops.append(("arrive", stream))
            return write0(addr, value, None, **kw)

        def ctx(stream):
            self.ops.append(("copy", None if stream is None else stream.cuda_stream))
            return LK._Null()

        def caller_stream(_window):
            self.asked += 1
            return caller

        monkeypatch.setattr(LK._pf, "stream_wait_u32", wait)
        monkeypatch.setattr(LK._pf, "stream_write_u32", write)
        monkeypatch.setattr(LK, "_stream_ctx", ctx)
        monkeypatch.setattr(LK, "_caller_stream", caller_stream)


def _ring(L, monkeypatch, *, caller, stream=None, **kw):
    inbox = torch.zeros(L.required_bytes, dtype=torch.uint8)
    credit = torch.zeros(L.flag_bytes, dtype=torch.uint8)
    spy = _Spy(monkeypatch, caller)
    tx = LK.FlagHandoffSender(L, inbox, credit, timeout_s=2.0, stream=stream, **kw)
    rx = LK.FlagHandoffReceiver(L, inbox, credit, DO.DevOrderChain(timeout_s=2.0), **{k: v for k, v in kw.items() if k != "frame_stats"})
    return tx, rx, spy


def _run(L, tx, rx, n=6, spy=None):
    for seq in range(n):
        hc = torch.arange(L.width * 8, dtype=torch.bfloat16).reshape(L.width, 8) + seq
        if spy is not None:
            spy.active = True
        tx.put(seq, b"", hc)
        if spy is not None:
            spy.active = False
        out = torch.zeros(L.width, 8, dtype=torch.bfloat16)
        rx.take(seq, L.width, out)
        assert torch.equal(out, hc)


@needs_cpu_ops
@pytest.mark.parametrize("framed", [False, True])
def test_a_sender_without_a_stream_queues_wait_copy_and_arrive_word_on_the_callers_stream(monkeypatch, framed):
    L = P.HandoffLayout(width=4, depth=2, hc_row_bytes=16, framed=framed)
    tx, rx, spy = _ring(L, monkeypatch, caller=_Stream(4711))
    _run(L, tx, rx, spy=spy)
    kinds = {k for k, _s in spy.ops}
    assert kinds == {"wait", "copy", "arrive"}                                  # six puts through two slots: every op kind was queued
    assert {s for _k, s in spy.ops} == {4711}                                   # ... and every one on the caller's stream, never on a NULL handle
    assert [k for k, _s in spy.ops].count("copy") == 6 == [k for k, _s in spy.ops].count("arrive") and spy.asked == 6
    # the order inside one put: (wait for the slot's credit,) the copy, then the arrive word
    seq = [k for k, _s in spy.ops]
    assert seq[:4] == ["copy", "arrive", "copy", "arrive"] and seq[4:7] == ["wait", "copy", "arrive"]


@needs_cpu_ops
def test_a_sender_with_its_own_stream_uses_it_and_does_not_ask_for_the_callers(monkeypatch):
    L = P.HandoffLayout(width=4, depth=2, hc_row_bytes=16)
    tx, rx, spy = _ring(L, monkeypatch, caller=_Stream(4711), stream=_Stream(99))
    _run(L, tx, rx, spy=spy)
    assert {s for _k, s in spy.ops} == {99} and spy.asked == 0


@needs_cpu_ops
def test_a_host_window_has_no_stream_and_the_ring_still_carries_its_rows():
    assert LK._caller_stream(torch.zeros(4, dtype=torch.uint8)) is None        # the CPU build: nothing to order, the calling thread waits
    L = P.HandoffLayout(width=4, depth=2, hc_row_bytes=16)
    inbox = torch.zeros(L.required_bytes, dtype=torch.uint8)
    credit = torch.zeros(L.flag_bytes, dtype=torch.uint8)
    tx = LK.FlagHandoffSender(L, inbox, credit, timeout_s=2.0)
    rx = LK.FlagHandoffReceiver(L, inbox, credit, DO.DevOrderChain(timeout_s=2.0))
    _run(L, tx, rx)


def test_the_host_and_the_v100_lane_build_their_senders_on_this_rule():
    """The host's wire hands no stream to its senders (they take the caller's = the forward stream); the V100 weight lane resolves a missing stream the same way."""
    import inspect

    from flliper.srt import formhp_pf2b_v100w as VW

    src = inspect.getsource(LK.FlagHandoffSender.put)
    assert "_caller_stream(self.inbox)" in src and "self.stream.cuda_stream if self.stream is not None else None" not in src
    vsrc = inspect.getsource(VW)
    assert "_caller_stream(self.lane)" in vsrc and "sid = self.stream.cuda_stream if self.stream is not None else None" not in vsrc
