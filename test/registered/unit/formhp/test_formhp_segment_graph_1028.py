# SPDX-License-Identifier: Apache-2.0
"""formhp-selaccgraph-1028: a round segment (first user: the DFlash2 selector accept) as one graph replay
(FORMHP-SEGGRAPH). CPU tests with injected graph classes: warm-up, the live self-test (eager first, state + RNG restored,
capture + replay compared, the eager result kept on a mismatch), staged inputs, pinned tensors in the key, the key cap."""

import logging

import pytest
import torch

from flliper.srt.speculative import formhp_segment_graph as sg


class _DeferredGraph:
    def capture(self, body):
        body()  # a real capture runs the Python body (records launches)

    def replay(self):
        pass


class _CpuGraph:
    """Capture records the body; replay re-runs it on the statics' current values (a faithful graph)."""

    def capture(self, body):
        self.body = body
        self.capturing = True
        body()
        self.capturing = False

    def replay(self):
        self.body()


def _mk(monkeypatch, graph_cls=_CpuGraph, **kw):
    monkeypatch.setenv("FLLIPER_FORMHP_SELACC_GRAPH", kw.pop("switch", "1"))
    return sg.SegmentGraph("selacc", switch_env="FLLIPER_FORMHP_SELACC_GRAPH", graph_cls=graph_cls,
                           require_cuda=False, warmup=kw.pop("warmup", 2), every=kw.pop("every", 256))


class _State:
    def __init__(self):
        self.stats = torch.zeros(3, dtype=torch.int64)
        self.probs = torch.zeros(2, 5)
        self.calls = 0


def _body_for(st):
    """out = cands * 2 + stats[0]; stats[0] += 1 (a mutable counter, like the q-guard's)."""

    def body(cands):
        st.calls += 1
        out = cands * 2 + st.stats[0]
        st.stats[0] += 1
        return (out.to(torch.int32),)

    return body


def _run(seg, st, cands, body=None):
    body = body or _body_for(st)
    return seg.run(key_extra=("k",), staged=[cands], pinned=[st.stats, st.probs], mutable=[st.stats],
                   zero_check=st.probs, body=body, eager=lambda: body(cands))


def test_off_returns_none(monkeypatch):
    seg = _mk(monkeypatch, switch="0")
    st = _State()
    assert _run(seg, st, torch.tensor([1, 2])) is None
    assert st.calls == 0 and seg.counts["off"] == 1


def test_warmup_then_selftest_then_graph(monkeypatch):
    seg = _mk(monkeypatch)
    st = _State()
    for _ in range(2):
        assert _run(seg, st, torch.tensor([1, 2])) is None  # caller runs eager
    # the caller's eager rounds would have run the body; emulate their counter effect
    st.stats[0] = 2
    out = _run(seg, st, torch.tensor([3, 4]))  # self-test round: eager (A), restore, capture+replay (B), B returned
    assert out is not None and out[0].tolist() == [8, 10]
    assert int(st.stats[0]) == 3  # exactly ONE round's effect on the mutable state
    out = _run(seg, st, torch.tensor([5, 6]))
    assert out[0].tolist() == [13, 15] and int(st.stats[0]) == 4
    assert seg.counts["graph"] == 2 and seg.counts["warmup"] == 2


def test_outputs_are_fresh_tensors_per_round(monkeypatch):
    seg = _mk(monkeypatch, warmup=0)
    st = _State()
    a = _run(seg, st, torch.tensor([1, 1]))
    b = _run(seg, st, torch.tensor([1, 1]))
    assert a[0].data_ptr() != b[0].data_ptr()
    assert a[0].tolist() == [2, 2] and b[0].tolist() == [3, 3]  # a was not overwritten by round b


def test_selftest_mismatch_keeps_eager_result_and_state(monkeypatch, caplog):
    seg = _mk(monkeypatch, graph_cls=_DeferredGraph, warmup=0)  # replay does nothing -> B != A
    st = _State()
    with caplog.at_level(logging.WARNING):
        out = _run(seg, st, torch.tensor([3, 4]))
    assert out is not None and out[0].tolist() == [6, 8]  # A (eager) is the round's result
    assert int(st.stats[0]) == 1  # the state after exactly one eager run
    assert any("SELFTEST FAIL" in m for m in caplog.messages)
    assert _run(seg, st, torch.tensor([3, 4])) is None  # the key stays eager
    assert seg.counts["selftest"] == 2


def test_capture_error_keeps_eager_result(monkeypatch):
    seg = _mk(monkeypatch, warmup=0)
    st = _State()
    state = {"n": 0}

    def body(c):
        state["n"] += 1
        if state["n"] >= 2:  # the eager run passes, the capture raises
            raise RuntimeError("not capturable")
        return (c + 1,)

    out = seg.run(key_extra=("k",), staged=[torch.tensor([1])], pinned=[], mutable=[], zero_check=None, body=body,
                  eager=lambda: body(torch.tensor([1])))
    assert out[0].tolist() == [2]
    assert seg.counts["error"] == 1


def test_zero_check_restores_the_zero_buffer(monkeypatch):
    seg = _mk(monkeypatch, graph_cls=_DeferredGraph, warmup=0)
    st = _State()

    def body(c):
        st.probs[0, 0] = 0.0
        return (c * 1,)

    # emulate a broken capture that leaves the buffer dirty
    class _Dirty(_DeferredGraph):
        def replay(self):
            st.probs[1, 1] = 7.0

    seg._graph_cls = _Dirty
    out = seg.run(key_extra=("z",), staged=[torch.tensor([1])], pinned=[st.probs], mutable=[], zero_check=st.probs,
                  body=body, eager=lambda: body(torch.tensor([1])))
    assert out[0].tolist() == [1]
    assert int(torch.count_nonzero(st.probs)) == 0


def test_pinned_pointer_change_is_a_new_key(monkeypatch):
    seg = _mk(monkeypatch, warmup=1)
    st = _State()
    _run(seg, st, torch.tensor([1]))
    assert _run(seg, st, torch.tensor([1])) is not None
    st.probs = torch.zeros(2, 5)  # re-allocated buffer
    assert _run(seg, st, torch.tensor([1])) is None
    assert seg.counts["warmup"] == 2


def test_key_cap_drops_oldest(monkeypatch):
    seg = _mk(monkeypatch, warmup=0)
    seg._max_keys = 3
    st = _State()
    for i in range(5):
        seg.run(key_extra=(i,), staged=[torch.tensor([1])], pinned=[], mutable=[], zero_check=None,
                body=lambda c: (c + 1,), eager=lambda: (torch.tensor([2]),))
    assert len(seg._ents) <= 3


def test_counter_line(monkeypatch, caplog):
    seg = _mk(monkeypatch, every=3)
    st = _State()
    with caplog.at_level(logging.INFO, logger=sg.logger.name):
        for _ in range(3):
            _run(seg, st, torch.tensor([1]))
    lines = [m for m in caplog.messages if m.startswith(sg.MARK)]
    assert lines and "name=selacc" in lines[-1] and "n=3" in lines[-1] and "warmup:2" in lines[-1]


def test_sampling_proxy_exposes_what_the_accept_reads():
    t = torch.ones(2, 1)
    p = sg.SamplingProxy(temperatures=t, top_ks=None, top_ps=None, need_top_k_sampling=False,
                         need_top_p_sampling=True)
    assert p.temperatures is t and p.need_top_p_sampling is True and p.top_ks is None
    d = sg.DraftProxy(max_top_k=4, uniform_top_k_value=None)
    assert d.max_top_k == 4 and d.uniform_top_k_value is None
