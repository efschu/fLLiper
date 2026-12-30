# SPDX-License-Identifier: Apache-2.0
"""formhp-graphclock-rest-1104 (A3 of forward-paketplan-v8): the GRAPHCLOCK line names the budget's "Rest". CPU only.

Pinned:
  * ``segments_from_trace`` returns ``gap`` (idle between two kernels of one window) and the identity
    ``moe_span == dense + put + door_store + host_tier + peer_wait + door_wait + add + gap`` holds exactly, for the two-launch put/door store
    and for the fused one;
  * ``tail_mark`` is a no-op unless a clock's verify capture is armed (``start`` .. ``end``), records the first call of a name only, and
    refuses unknown names;
  * ``tail_segments`` cuts the tail into four terms that add up to the ``tail`` term; a missing mark or a backwards chain gives None;
  * the line carries ``gap_ms gap_layer_us unsplit_ms unsplit_open_ms clos_ms`` always and ``tail_layer/mix/head/out_ms tail_marks`` when the tail
    marks ran; without them the line keeps its old keys and the new ones read the way the unmarked arithmetic gives;
  * the three call sites exist, in order, in the model forward and the logits processor, and never add a sync.
"""

from __future__ import annotations

import os
import re

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt import formhp_graphclock as gc
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

SRT = os.path.join(os.path.dirname(gc.__file__))


@pytest.fixture(autouse=True)
def _disarm():
    gc._TAIL_ARMED = None
    yield
    gc._TAIL_ARMED = None


def _table(layers, *, rtt_peer=500_000, rtt_cpu=300_000, dense=1_000_000, start=10_000_000, gap1=1_000, gap2=2_000):
    """Hand-built stamps (ns): per layer dense gap, put 4 us, [gap1], door store 3 us, host tier 50 us, peers / CPU, [gap2] before the door wait."""
    X = torch.zeros((layers, gc.TRACE_STRIDE), dtype=torch.int64)
    D = torch.zeros((layers, gc.TRACE_STRIDE), dtype=torch.int64)
    t = start
    for l in range(layers):
        if l:
            t += dense
        x0 = t
        x1 = x0 + 4_000
        d0 = x1 + gap1
        d1 = d0 + 3_000
        x2 = d1 + 50_000
        x3 = max(x2, x1 + rtt_peer)
        x4 = x3 + 6_000
        d2 = x4 + gap2
        d3 = max(d2, d1 + rtt_cpu)
        d4 = d3 + 5_000
        X[l, :5] = torch.tensor([x0, x1, x2, x3, x4])
        D[l, :5] = torch.tensor([d0, d1, d2, d3, d4])
        t = d4
    return X, D


def _closure(s):
    return sum(s[k] for k in ("dense", "put", "door_store", "host_tier", "peer_wait", "door_wait", "add", "gap"))


@pytest.mark.parametrize("rtt_peer,rtt_cpu", [(500_000, 300_000), (100_000, 2_000_000), (20_000, 20_000)])
def test_gap_closes_moe_span_exactly(rtt_peer, rtt_cpu):
    X, D = _table(5, rtt_peer=rtt_peer, rtt_cpu=rtt_cpu)
    s = gc.segments_from_trace(X, D, 5)
    assert s["gap"] == 5 * (1_000 + 2_000)
    assert s["gap_l"] == [3_000] * 5
    assert _closure(s) == s["moe_span"]


def test_gap_closes_moe_span_for_the_fused_put_door_launch():
    # one launch of two side-by-side blocks: the door store starts WITH the put, so only the peer-add -> door-wait gap exists
    X, D = _table(4, gap1=-1_000)
    for l in range(4):  # put block ends after the door block began: D0 < X1 is legal when fused
        D[l, gc.STORE_ENTER] = X[l, gc.STORE_ENTER]
        D[l, gc.REQ_STORED] = X[l, gc.STORE_ENTER] + 3_000
    s = gc.segments_from_trace(X, D, 4, put_door_fused=True)
    assert s is not None
    assert s["gap"] == 4 * 2_000
    assert s["door_store"] == 0
    assert _closure(s) == s["moe_span"]


def test_tail_mark_is_a_noop_unless_armed_and_first_call_wins():
    clk = gc.FormhpGraphClock(2, "cpu", every=1, per_line=1)
    gc.tail_mark("t_loop")  # nothing armed
    assert clk._tail_marks == {}
    clk.mark("start")
    gc.tail_mark("t_loop")
    first = clk._tail_marks["t_loop"]
    gc.tail_mark("t_loop")
    assert clk._tail_marks["t_loop"] == first
    clk.mark("end")
    gc.tail_mark("t_mix")  # disarmed again
    assert "t_mix" not in clk._tail_marks
    assert gc._TAIL_ARMED is None
    with pytest.raises(ValueError):
        clk.mark_tail("nope")


def test_tail_segments_sum_to_the_tail_and_refuse_a_broken_chain():
    ev = {"lend": 0.0, "t_loop": 0.10, "t_mix": 0.30, "t_lmhead": 0.70, "end": 0.80}
    el = lambda a, b: b - a  # noqa: E731
    seg = gc.tail_segments(el, ev["lend"], {k: ev[k] for k in gc.TAIL_MARKS}, ev["end"])
    assert tuple(seg) == gc.TAIL_TERMS
    assert seg["tail_layer"] == pytest.approx(0.10) and seg["tail_mix"] == pytest.approx(0.20)
    assert seg["tail_head"] == pytest.approx(0.40) and seg["tail_out"] == pytest.approx(0.10)
    assert sum(seg.values()) == pytest.approx(ev["end"] - ev["lend"])
    assert gc.tail_segments(el, 0.0, {"t_loop": 0.1, "t_mix": 0.2}, 0.8) is None  # a mark missing
    assert gc.tail_segments(el, 0.0, {"t_loop": 0.5, "t_mix": 0.2, "t_lmhead": 0.6}, 0.8) is None  # backwards


def _replay(clk, with_tail):
    clk.before_replay()
    for name in gc.MARKS[:3]:
        clk.mark(name)
    if with_tail:
        for name in gc.TAIL_MARKS:
            gc.tail_mark(name)
    clk.mark("end")
    clk.after_replay()


def _clock(layers=3, **kw):
    lines = []
    clk = gc.FormhpGraphClock(layers, "cpu", every=1, per_line=2, rank=0, emit=lines.append, **kw)
    X, D = _table(layers)
    clk.xchg_trace.copy_(X)
    clk.door_trace.copy_(D)
    return clk, lines


def test_line_carries_the_rest_fields_and_the_tail_split():
    clk, lines = _clock()
    for _ in range(2):
        _replay(clk, with_tail=True)
    assert len(lines) == 1
    kv = gc.parse_clock_line(lines[0])
    assert kv["gap_ms"] == "0.01/0.01" and kv["gap_layer_us"] == "3.0/3.0"  # 3 layers x 3 us, 3 us a layer
    for k in gc.TAIL_TERMS:
        assert k + "_ms" in kv
    assert kv["tail_marks"] == "2/2"
    # unsplit = span - dense - host_tier - peer_wait - door_wait is printed for every sample; the open part and the clock skew are numbers
    assert re.fullmatch(r"-?\d+\.\d+/-?\d+\.\d+", kv["unsplit_ms"])
    assert re.fullmatch(r"-?\d+\.\d+/-?\d+\.\d+", kv["unsplit_open_ms"])
    assert re.fullmatch(r"-?\d+\.\d+/-?\d+\.\d+", kv["clos_ms"])


def test_tail_terms_add_up_to_the_tail_in_a_sampled_replay():
    clk, lines = _clock()
    clk.per_line = 99
    _replay(clk, with_tail=True)
    m = clk._recs[0]["marks"]
    assert sum(m[k] for k in gc.TAIL_TERMS) == pytest.approx(m["tail"], abs=1e-6)


def test_without_tail_marks_the_line_keeps_its_old_keys():
    clk, lines = _clock()
    for _ in range(2):
        _replay(clk, with_tail=False)
    kv = gc.parse_clock_line(lines[0])
    assert "tail_layer_ms" not in kv and "tail_marks" not in kv
    assert kv["marks"] == "2/2" and "tail_ms" in kv and "gap_ms" in kv and "unsplit_open_ms" in kv


def test_a_partial_tail_chain_is_not_priced():
    clk, lines = _clock()
    clk.per_line = 99
    clk.before_replay()
    for name in gc.MARKS[:3]:
        clk.mark(name)
    gc.tail_mark("t_loop")
    gc.tail_mark("t_mix")  # t_lmhead never ran (no logits call in this forward)
    clk.mark("end")
    clk.after_replay()
    assert not any(k in clk._recs[0]["marks"] for k in gc.TAIL_TERMS)


def _text(*parts):
    with open(os.path.join(SRT, *parts)) as f:
        return f.read()


def test_call_sites_exist_in_order_and_add_no_sync():
    q = _text("models", "qwen4_exp.py")
    assert q.index('tail_mark("t_loop")') < q.index("self.hyper_connection_mixer.mix(hidden_states)") < q.index('tail_mark("t_mix")')
    lp = _text("layers", "logits_processor.py")
    assert lp.index("self._compute_lm_head(hidden_states, lm_head, embedding_bias)") < lp.index('tail_mark("t_lmhead")')
    src = _text("formhp_graphclock.py")
    body = src[src.index("def tail_mark("):src.index("def tail_segments(")] + src[src.index("def mark_tail("):src.index("def before_replay(")]
    for banned in ("synchronize", "torch.cuda.current_stream().sync", ".item()", ".cpu()"):
        assert banned not in body


# ---------------------------------------------------------------------------------------------------------------------------------------------
# review SOLL: an aborted capture must not leave the tail clock armed
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_disarm_tail_clears_a_clock_left_armed_by_an_aborted_capture():
    """``mark("start")`` arms; a capture that raises before ``mark("end")`` leaves it armed -- that is the defect. ``disarm_tail`` (the runner's
    capture finally) clears it; the next capture arms again, and eager ``tail_mark`` calls touch nothing in between."""
    clk = gc.FormhpGraphClock(2, "cpu", every=1, per_line=1)
    clk.mark("start")                      # the verify capture arms the tail clock
    assert gc._TAIL_ARMED is clk
    gc.tail_mark("t_loop")                 # a mark that ran inside the capture
    clk.mark("end")                        # never reached in the aborted case -- shown here to prove the arm/route pair works
    assert gc._TAIL_ARMED is None
    clk2 = gc.FormhpGraphClock(2, "cpu", every=1, per_line=1)
    clk2.mark("start")                     # the abort: no "end", the clock stays armed
    assert gc._TAIL_ARMED is clk2
    gc.disarm_tail()                       # the capture's finally
    assert gc._TAIL_ARMED is None
    n = len(clk2._tail_marks)
    gc.tail_mark("t_mix")                  # eager calls after the abort: no route, nothing recorded
    assert len(clk2._tail_marks) == n
    clk2.mark("start")                     # the next capture arms cleanly again
    assert gc._TAIL_ARMED is clk2
    gc.disarm_tail()                       # after a GOOD capture (mark("end") already cleared) it is a no-op
    assert gc._TAIL_ARMED is None


def test_the_verify_capture_disarms_the_tail_clock_in_its_finally():
    """Source pin (a3-review-1104.md): the runner's verify capture -- the block that carries ``capture_mark("start")``/``("end")`` -- wraps
    ``capture_one`` in try/finally and calls ``disarm_tail`` there, so an aborted capture cannot leave the clock armed for a foreign graph."""
    src = open(os.path.join(SRT, "model_executor", "runner", "decode_cuda_graph_runner.py")).read()
    i = src.index('_formhp_marks.capture_mark("start")')
    j = src.index("def ", src.index("_bind_clock_graph(shape_key)", i))
    seg = src[i:j]
    assert "finally:" in seg and "_formhp_disarm_tail()" in seg, "the verify capture does not disarm the tail clock"
    assert seg.index("try:") < seg.index("self.backend.capture_one") < seg.index("finally:") < seg.index("_formhp_disarm_tail()")
