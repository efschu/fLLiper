# SPDX-License-Identifier: Apache-2.0
"""formhp-attnstage-1103: the staged extend (QSA layers on the streamed pool) reports staging vs kernel per pass (instrument, decision-free). CPU only."""

from __future__ import annotations

import inspect
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_kvstream as ks  # noqa: E402


class Ev:
    def __init__(self, done=True, t=0.0):
        self.done, self.t = done, t

    def query(self):
        return self.done

    def elapsed_time(self, other):
        return other.t - self.t


def test_take_is_empty_without_calls_and_sums_and_resets():
    ks.take_attn_stage()
    assert ks.take_attn_stage() == ""
    ks.note_attn_stage(525000, 64, 537 << 20, 0.4, 0.9, (Ev(t=0.0), Ev(t=21.0), Ev(t=24.0)))
    ks.note_attn_stage(525000, 64, 537 << 20, 0.5, 1.1, (Ev(t=0.0), Ev(t=22.0), Ev(t=25.0)))
    line = ks.take_attn_stage()
    assert "attn_stage=0.9/43.0/2" in line and "attn_launch=2.0/6.0" in line and "attn_prefix=525000" in line, line
    assert "attn_rows=128" in line and "attn_stage_mib=1074" in line and "attn_ev=2/2" in line, line
    assert ks.take_attn_stage() == ""


def test_an_unfinished_event_is_skipped_never_waited_for():
    ks.take_attn_stage()
    ks.note_attn_stage(100, 10, 1 << 20, 0.1, 0.2, (Ev(t=0.0), Ev(t=1.0), Ev(done=False, t=2.0)))
    line = ks.take_attn_stage()
    assert "attn_stage=0.1/-/1" in line and "attn_ev=0/1" in line, line


def test_a_cpu_call_without_events_still_reports_host_ms():
    ks.take_attn_stage()
    ks.note_attn_stage(50, 5, 1 << 10, 0.3, 0.4)
    assert "attn_stage=0.3/-/1" in ks.take_attn_stage()


def test_the_backend_notes_each_staged_sequence_and_the_clock_hook_takes_it_per_round():
    from flliper.srt import formhp_worker_forward as fw
    from flliper.srt.layers.attention import qwen_sparse_attn_backend as qb

    src = inspect.getsource(qb.QwenSparseAttnBackend._forward_streamed_prefix_extend) if hasattr(qb, "QwenSparseAttnBackend") else ""
    assert "note_attn_stage(" in src and src.index("gather_rows(slots, \"k\"") < src.index("note_attn_stage(")
    wf = inspect.getsource(fw)
    assert wf.index("_kvs0.take_attn_stage(emit=False)") < wf.index("_kvs.take_attn_stage()") < wf.index("pclk.end_window(times")


def test_events_are_never_created_without_cuda_and_a_failing_record_never_raises():
    """The kvstream e2e driver runs the staged extend on a CPU box with a tensor that claims ``is_cuda``: ``torch.cuda.Event.record`` raised "No CUDA GPUs are
    available" and the instrument broke the pass (found in the 11-file run of 03.11.)."""
    class FakeQ:
        is_cuda = True

    import torch

    if not torch.cuda.is_available():
        assert ks.attn_events(FakeQ()) is None
    assert ks.attn_events(object()) is None

    class Bad:
        def record(self):
            raise RuntimeError("No CUDA GPUs are available")

    ks.ev_record((Bad(), Bad(), Bad()), 0)                                    # swallowed
    ks.ev_record(None, 0)
