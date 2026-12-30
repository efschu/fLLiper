# SPDX-License-Identifier: Apache-2.0
"""formhp-hostlayer-1026: the DFLASH verify stages its PLE rows (the pread workers), and FORMHP-GRAPHCLOCK splits ``outside``. CPU only.

Pinned:
  * the DFLASH verify posts the round's PLE windows ``[history | bonus d1 .. dk]`` to the autonomous stage and arms its gate BEFORE
    the target verify forward, disarms it after (also when the forward raises), and posts the bonus row after the mamba commit --
    the same round-level calls ``EAGLEWorkerV2.verify`` makes; the source order inside ``forward_batch_generation`` is pinned;
  * without a stage (no stager, idle batch) the helpers are no-ops that return None / False;
  * the four captured marks ``start / l0 / lend / end``: the decode runner's ``run_once`` wraps the forward with start/end,
    ``FormhpGraphRuntime.moe_forward`` marks l0 before layer 0's window and lend after the last one, only while capturing;
  * the mark arithmetic (launch / head / moe_ev / tail / post), a backwards or incomplete chain is refused, a sample whose marks were
    re-recorded by a later replay is counted ``marks_stale``, never priced; the line carries the five terms and ``marks=n/samples``.
"""

from __future__ import annotations

import os
import pathlib
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt import formhp_graph_window as gw
from flliper.srt import formhp_graphclock as gc
from flliper.srt.models import qwen4_exp_ple_decode_pread as dp
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

SRC = pathlib.Path(gc.__file__).resolve().parent


# --------------------------------------------------------------------------------------------------------------------------
# DFLASH verify -> PLE stage
# --------------------------------------------------------------------------------------------------------------------------
class _FakeAutoStager:
    """The surface ``begin_ple_verify_stage`` / ``post_ple_bonus_stage`` / ``disarm_ple_verify_gate`` touch on an autonomous stage."""

    active = True
    autonomous = True
    gated = True
    bonus_early = True

    def __init__(self):
        self.calls = []
        self.expect = None

    def snapshot_counters(self):
        self.calls.append(("snapshot",))

    def post(self, ctx, seq, *, part=dp.PART_VERIFY, width=0):
        self.calls.append(("post", ctx.tolist(), int(seq), int(part), int(width)))
        return True

    def arm_gate(self, seq):
        self.expect = int(seq)
        self.calls.append(("arm", int(seq)))

    def disarm_gate(self):
        self.expect = -1
        self.calls.append(("disarm",))

    def publish(self, seq):  # an autonomous round is never published by the host
        raise AssertionError("the host published an autonomous round")


def _ple_world(monkeypatch, stager):
    hist = torch.tensor([[11, 12], [21, 22], [31, 32]])
    emb = types.SimpleNamespace(_decode_stager=stager)
    model = types.SimpleNamespace(modules=lambda: [object(), emb])
    pool = types.SimpleNamespace(get_mamba_indices=lambda req: req + 1, get_ngram_context=lambda idx: hist[idx])
    runner = types.SimpleNamespace(model=model, req_to_token_pool=pool)
    batch = types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_idle=lambda: False), req_pool_indices=torch.tensor([0]))
    monkeypatch.setattr(dp, "_LIVE_STAGERS", 1)
    monkeypatch.setattr(dp, "_LIVE_BONUS", 1)
    dp._MODEL_EMBEDDINGS.pop(id(model), None)
    return runner, batch


@pytest.fixture
def W():
    from flliper.srt.speculative import dflash_worker_v2 as W

    return W


def test_dflash_verify_posts_and_arms_the_autonomous_stage(monkeypatch, W):
    st = _FakeAutoStager()
    runner, batch = _ple_world(monkeypatch, st)
    # the DFLASH verify row: [bonus, d1 .. d7] (block 8), flat
    vi = types.SimpleNamespace(draft_token=torch.tensor([5, 6, 7, 8, 9, 10, 11, 12]), draft_token_num=8)
    stage = W._ple_verify_stage_begin(runner, batch, vi)
    assert stage is not None and stage.autonomous and stage.seq == dp._GATE_SEQ
    # req 0 -> mamba slot 1 -> history [21, 22], then the verify row
    assert st.calls[0] == ("snapshot",)
    assert st.calls[1][:3] == ("post", [[21, 22, 5, 6, 7, 8, 9, 10, 11, 12]], stage.seq)
    assert st.calls[2] == ("arm", stage.seq) and st.expect == stage.seq
    W.disarm_ple_verify_gate(stage)
    assert st.expect == -1 and st.calls[-1] == ("disarm",)
    dp._MODEL_EMBEDDINGS.clear()


def test_dflash_bonus_post_after_the_commit(monkeypatch, W):
    st = _FakeAutoStager()
    runner, batch = _ple_world(monkeypatch, st)
    before = dp._BONUS_SEQ
    assert W._ple_bonus_stage_post(runner, batch, torch.tensor([9], dtype=torch.int32), 8)
    post = [c for c in st.calls if c[0] == "post"][-1]
    assert post[1] == [[21, 22, 9]] and post[2] == before + 1 and post[4] == 8
    assert post[3] == dp.PART_BONUS  # the bonus mailbox, not the verify one
    dp._MODEL_EMBEDDINGS.clear()


def test_dflash_helpers_are_no_ops_without_a_stage(monkeypatch, W):
    monkeypatch.setattr(dp, "_LIVE_STAGERS", 0)
    monkeypatch.setattr(dp, "_LIVE_BONUS", 0)
    runner = types.SimpleNamespace(model=object(), req_to_token_pool=object())
    batch = types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_idle=lambda: False), req_pool_indices=torch.tensor([0]))
    vi = types.SimpleNamespace(draft_token=torch.tensor([1, 2]), draft_token_num=2)
    assert W._ple_verify_stage_begin(runner, batch, vi) is None
    W.disarm_ple_verify_gate(None)  # the finally of the verify: None is fine
    assert W._ple_bonus_stage_post(runner, batch, torch.tensor([1]), 2) is False
    # a runner without model / pool attributes (a stub target) as well
    assert W._ple_verify_stage_begin(types.SimpleNamespace(), batch, vi) is None


def test_dflash_helper_call_order(monkeypatch, W):
    seen = []
    monkeypatch.setattr(W, "begin_ple_verify_stage", lambda m, p, b, v: seen.append(("begin", m, p)) or "S0")
    monkeypatch.setattr(W, "arm_ple_verify_gate", lambda s: seen.append(("arm", s)) or "S1")
    monkeypatch.setattr(W, "finish_ple_verify_stage", lambda s: seen.append(("finish", s)) or 0.0)
    runner = types.SimpleNamespace(model="M", req_to_token_pool="P")
    assert W._ple_verify_stage_begin(runner, None, None) == "S1"
    assert seen == [("begin", "M", "P"), ("arm", "S0"), ("finish", "S1")]


def _between(text, a, b):
    i = text.index(a)
    return text[i : text.index(b, i)]


def test_dflash_forward_batch_generation_source_order():
    text = (SRC / "speculative" / "dflash_worker_v2.py").read_text()
    start = text.index("    def forward_batch_generation(")
    nxt = text.find("\n    def ", start + 1)
    body = text[start:] if nxt < 0 else text[start:nxt]  # the last method of the class
    # formhp-devdraft-vprep-1028 (FORMHP-VPREP-EARLY): the verify prep is the nested _verify_prep, called by staged_prep (before
    # or after the length wait); the rank sync runs ONCE ahead of that call and never inside the prep (a self-test round prepares
    # twice, a collective must not run twice)
    order = [
        "self._tp_sync.sync(SpecTpSyncSite.DFLASH_SELECTOR, draft_tokens)",
        "_vpe_mod.staged_prep(",
        "ple_stage = _ple_verify_stage_begin(",
        "target_out = self.target_worker.forward_batch_generation(",
        "disarm_ple_verify_gate(ple_stage)",
        "self._update_target_mamba_state_after_verify(",
        "_ple_bonus_stage_post(",
        "self._append_target_hidden_to_draft_kv_by_loc(",
    ]
    pos = [body.index(o) for o in order]
    assert pos == sorted(pos), list(zip(order, pos))
    prep = _between(body, "def _verify_prep(rebuild_track=True):", "return verify_input, verify_forward_batch, seq_lens_pre_verify")
    assert "verify_input.prepare_for_verify(" in prep and "prepare_mamba_track_for_verify(batch)" in prep
    assert "_tp_sync.sync(" not in prep
    assert "prep=_verify_prep," in body
    # the disarm is the finally of the verify forward
    guarded = _between(body, "ple_stage = _ple_verify_stage_begin(", "logits_output = target_out.logits_output")
    assert "try:" in guarded and "finally:" in guarded and "disarm_ple_verify_gate(ple_stage)" in guarded
    # the bonus post is outside the optional mamba-commit branch (every round posts)
    post = _between(body, "_ple_bonus_stage_post(", "if new_seq_lens is None:")
    assert "self.target_worker.model_runner, batch, bonus, int(self.block_size)" in post


# --------------------------------------------------------------------------------------------------------------------------
# FORMHP-GRAPHCLOCK captured marks
# --------------------------------------------------------------------------------------------------------------------------
def test_mark_segments_arithmetic_and_refusals():
    el = lambda a, b: float(b - a)  # noqa: E731
    marks = {"start": 1.0, "l0": 41.0, "lend": 131.0, "end": 141.0}
    seg = gc.mark_segments(el, 0.5, marks, 141.25)
    assert seg == {"launch": 0.5, "head": 40.0, "moe_ev": 90.0, "tail": 10.0, "post": 0.25}
    assert sum(seg.values()) == pytest.approx(141.25 - 0.5)
    assert gc.mark_segments(el, 0.5, {k: v for k, v in marks.items() if k != "l0"}, 141.25) is None  # incomplete
    assert gc.mark_segments(el, 0.5, dict(marks, l0=200.0), 141.25) is None  # backwards: another replay's mark
    assert gc.mark_segments(el, None, marks, 141.25) is None

    def boom(a, b):
        raise RuntimeError("event not recorded")

    assert gc.mark_segments(boom, 0.5, marks, 141.25) is None


def _table(layers, start=10_000_000):
    X = torch.zeros((layers, gc.TRACE_STRIDE), dtype=torch.int64)
    D = torch.zeros((layers, gc.TRACE_STRIDE), dtype=torch.int64)
    t = start
    for l in range(layers):
        if l:
            t += 1_000_000
        X[l, :5] = torch.tensor([t, t + 4_000, t + 58_000, t + 504_000, t + 510_000])
        D[l, :5] = torch.tensor([t + 5_000, t + 8_000, t + 512_000, t + 512_500, t + 517_500])
        t += 517_500
    return X, D


class _Clock:
    """A settable perf_counter for the CPU marks."""

    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def test_clock_line_carries_head_and_tail(monkeypatch):
    fake = _Clock()
    monkeypatch.setattr(gc.time, "perf_counter", fake)
    lines = []
    clk = gc.FormhpGraphClock(2, "cpu", every=1, per_line=1, emit=lines.append)
    X, D = _table(2)
    clk.xchg_trace.copy_(X)
    clk.door_trace.copy_(D)
    # one "replay": ev0 at 100.000 s, start +0.1 ms, l0 +60 ms, lend +40 ms, end +2 ms, ev1 +0.05 ms
    clk.before_replay()
    for name, dt in (("start", 0.0001), ("l0", 0.060), ("lend", 0.040), ("end", 0.002)):
        fake.t += dt
        clk.mark(name)
    fake.t += 0.00005
    clk.after_replay()
    assert len(lines) == 1, lines
    kv = gc.parse_clock_line(lines[0])
    assert kv["launch_ms"] == "0.10/0.10" and kv["head_ms"] == "60.00/60.00" and kv["moe_ev_ms"] == "40.00/40.00"
    assert kv["tail_ms"] == "2.00/2.00" and kv["post_ms"] == "0.05/0.05"
    assert kv["marks"] == "1/1" and kv["marks_stale"] == "0"
    assert kv["span_ms"] == "102.15/102.15"


def test_clock_without_marks_keeps_the_old_line():
    lines = []
    clk = gc.FormhpGraphClock(2, "cpu", every=1, per_line=1, emit=lines.append)
    X, D = _table(2)
    clk.xchg_trace.copy_(X)
    clk.door_trace.copy_(D)
    clk.before_replay()
    clk.after_replay()
    assert "head_ms" not in lines[0] and "marks=" not in lines[0] and "dense_ms=" in lines[0]


def test_marks_of_a_later_replay_are_stale_not_priced(monkeypatch):
    fake = _Clock()
    monkeypatch.setattr(gc.time, "perf_counter", fake)
    lines = []
    clk = gc.FormhpGraphClock(2, "cpu", every=1, per_line=1, emit=lines.append)
    X, D = _table(2)
    clk.xchg_trace.copy_(X)
    clk.door_trace.copy_(D)
    for name in gc.MARKS:
        fake.t += 0.001
        clk.mark(name)
    # a pending CUDA-style sample whose read comes after ANOTHER replay was launched (the marks were re-recorded)
    clk._h_x.copy_(X)
    clk._h_d.copy_(D)
    clk._pending = (99.0, 101.0, None)
    clk._pending_replays = clk._replays
    clk._replays += 1
    clk.poll()
    kv = gc.parse_clock_line(lines[0])
    assert kv["marks"] == "0/1" and kv["marks_stale"] == "1" and kv["head_ms"] == "-"


def test_unknown_mark_is_refused():
    clk = gc.FormhpGraphClock(2, "cpu")
    with pytest.raises(ValueError):
        clk.mark("middle")


class _MarkSpy:
    def __init__(self):
        self.marks = []

    def mark(self, name):
        self.marks.append(name)


def test_capture_mark_only_while_capturing():
    spy = _MarkSpy()
    stub = types.SimpleNamespace(clock=spy, _capturing=lambda: False)
    gw.FormhpGraphRuntime.capture_mark(stub, "start")
    assert spy.marks == []
    stub._capturing = lambda: True
    gw.FormhpGraphRuntime.capture_mark(stub, "start")
    assert spy.marks == ["start"]
    gw.FormhpGraphRuntime.capture_mark(types.SimpleNamespace(clock=None, _capturing=lambda: True), "start")  # no clock: nothing


def test_moe_forward_marks_layer_zero_and_the_last_window():
    spy = _MarkSpy()
    L = 4
    window = types.SimpleNamespace(layers=L, op="idle", run=lambda layer, h, ids, w, s: h)
    capturing = [True]
    stub = types.SimpleNamespace(
        clock=spy, window=window, dry_depth=0, captured_windows=0, max_rows=8,
        _capturing=lambda: capturing[0], _capture_mode=lambda: True, state=types.SimpleNamespace(arm_dry=lambda: None),
        eligible=lambda rows: 0 < rows <= 8,
    )
    stub.capture_mark = lambda name: gw.FormhpGraphRuntime.capture_mark(stub, name)
    h = torch.zeros((2, 3))
    for layer in range(L):
        gw.FormhpGraphRuntime.moe_forward(stub, layer, h, torch.zeros((2, 1)), torch.zeros((2, 1)))
    assert spy.marks == ["l0", "lend"] and stub.captured_windows == L
    # the warm-up (capture mode, not capturing) records nothing
    capturing[0] = False
    spy.marks.clear()
    for layer in range(L):
        gw.FormhpGraphRuntime.moe_forward(stub, layer, h, torch.zeros((2, 1)), torch.zeros((2, 1)))
    assert spy.marks == []


def test_decode_runner_wraps_the_captured_forward_with_start_and_end():
    text = (SRC / "model_executor" / "runner" / "decode_cuda_graph_runner.py").read_text()
    run_once = _between(text, "            def run_once():", "            self.deepep_adapter.capture(")
    order = [
        "_formhp_marks = formhp_graph_hooks(self.model_runner)",
        '_formhp_marks.capture_mark("start")',
        "out = forward(",
        '_formhp_marks.capture_mark("end")',
        "for capture_hook in self.model_runner.capture_tail_hooks:",
    ]
    pos = [run_once.index(o) for o in order]
    assert pos == sorted(pos), list(zip(order, pos))
