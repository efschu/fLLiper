"""formhp-cxxrec-1111: the scheduler/streamer hook sites for the scheduler-side C++ recording module
``flliper.srt.formhp_cxxrec``.

Source pins (text slices, no heavy import needed on CPU):
  * handle_generate_request arms the recording AFTER the seats' note;
  * both scheduler loops step the state machine right after their process_input_requests call, and ONLY while the module-level
    flag says a recording runs (``ACTIVE[0]`` -- zero work on a boot that never armed one; overlap: before the _cxxrun loop_step);
  * _add_request_to_queue carries NO recording special case anymore (the join path is gone): neither ``capture_req`` nor
    ``_cxxrec_capture`` appears in scheduler.py;
  * get_internal_state attaches the recording's status for the boot's verdict wait;
  * OutputStreamer imports formhp_cxxrec at the TOP of its module and checks ``ACTIVE[0]`` before filtering.

Behaviour test (CPU): stream_output's drop path with a fake streamer -- with ACTIVE[0] the phase rids drop while the steering rids
(GO / ABORT) pass through; with ACTIVE[0] False NOTHING is filtered and every list stays the identical object.
"""

from __future__ import annotations

import types
from pathlib import Path
from types import SimpleNamespace

import pytest

rec = pytest.importorskip("flliper.srt.formhp_cxxrec")

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=30, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


def _module_dir() -> Path:
    # Works from a repo checkout (.../python/flliper/srt) and from an
    # installed tree (.../flliper/srt) alike; no torch import needed.
    HERE = Path(__file__).resolve()
    for cand in HERE.parents:
        for rel in ("python/flliper/srt", "flliper/srt"):
            if (cand / rel).is_dir():
                return cand / rel
    raise RuntimeError("flliper/srt source dir not found above the test file")


def _file_src(rel_from_srt: str) -> str:
    return (_module_dir() / rel_from_srt).read_text(encoding="utf-8")


def _method_src(rel_from_srt: str, name: str) -> str:
    """Slice one 4-space-indented method out of a source file: from its
    ``def name(`` header to the next method at the same indent level."""
    text = _file_src(rel_from_srt)
    start = text.index(f"def {name}(")
    nxt = text.find("\n    def ", start + 1)
    return text[start:nxt] if nxt != -1 else text[start:]


SCHED = "managers/scheduler.py"
STREAMER = "managers/scheduler_components/output_streamer.py"


def test_handle_generate_request_arms_cxxrec_after_seats():
    src = _method_src(SCHED, "handle_generate_request")
    assert "_cxxrec_mod.note_request_in(" in src
    # the seats' note keeps its precedence: it runs first
    assert src.index("_formhp_seats_in.note_request_in(") < src.index("_cxxrec_mod.note_request_in(")
    # ONE prefix test per request guards the call, and nothing is imported per request (the module is bound on top of scheduler.py)
    assert "startswith(_cxxrec_mod.REC_PREFIX)" in src
    assert src.index("startswith(_cxxrec_mod.REC_PREFIX)") < src.index("_cxxrec_mod.note_request_in(")
    assert "import formhp_cxxrec" not in src


def test_event_loop_overlap_steps_after_process_under_active_before_cxxrun():
    src = _method_src(SCHED, "event_loop_overlap")
    assert "_cxxrec.step(self)" in src
    assert src.index("if _cxxrec.ACTIVE[0]:") < src.index("_cxxrec.step(self)")  # only the flag read runs while idle
    assert src.index("self.process_input_requests(recv_reqs)") < src.index("_cxxrec.step(self)")
    assert src.index("_cxxrec.step(self)") < src.index("_cxxrun_sched.loop_step(")


def test_event_loop_normal_steps_after_process_under_active():
    src = _method_src(SCHED, "event_loop_normal")
    assert "_cxxrec.step(self)" in src
    assert src.index("if _cxxrec.ACTIVE[0]:") < src.index("_cxxrec.step(self)")
    assert src.index("self.process_input_requests(recv_reqs)") < src.index("_cxxrec.step(self)")


def test_add_request_to_queue_has_no_capture_branch():
    src = _method_src(SCHED, "_add_request_to_queue")
    assert "capture_req(" not in src and "_cxxrec_capture" not in src
    # the join path is gone whole-module: no capture marker anywhere in scheduler.py
    assert "_cxxrec_capture" not in _file_src(SCHED)


def test_add_request_to_queue_holds_wait_first_under_active():
    src = _method_src(SCHED, "_add_request_to_queue")
    guard = "_cxxrec_mod.ACTIVE[0] and not is_retracted and _cxxrec_mod.hold_wait_req(self, req)"
    assert guard in src
    # the hold is the FIRST thing the queue entry does (before any priority / queue work), and it returns only when hold_wait_req says so
    assert src.index(guard) < src.index("_set_or_validate_priority(")
    i = src.index(guard)
    assert src[i:].split("\n", 2)[1].strip() == "return"
    # the module is bound once at the top of scheduler.py (no per-request import)
    top = _file_src(SCHED)
    assert "from flliper.srt import formhp_cxxrec as _cxxrec_mod" in top
    assert top.index("from flliper.srt import formhp_cxxrec as _cxxrec_mod") < top.index("class Scheduler(")


def test_get_internal_state_reports_cxxrec():
    src = _method_src(SCHED, "get_internal_state")
    assert 'ret["formhp_cxxrec"]' in src


def test_stream_output_imports_on_top_and_checks_active_first():
    src = _method_src(STREAMER, "stream_output")
    assert "drop_rec_outputs(" in src
    assert "_cxxrec_o.ACTIVE[0]" in src
    assert src.index("_cxxrec_o.ACTIVE[0]") < src.index("drop_rec_outputs(")
    assert src.index("drop_rec_outputs(") < src.index("self._stream_output_generation(")
    assert "from flliper.srt import" not in src  # the import sits at the module top, not per call
    text = _file_src(STREAMER)
    assert "from flliper.srt import formhp_cxxrec as _cxxrec_o" in text[: text.index("logger = ")]


def _make_fake_streamer():
    try:
        from flliper.srt.managers.scheduler_components.output_streamer import (
            SchedulerOutputStreamer as OutputStreamer,
        )
    except Exception:  # noqa: BLE001 -- CPU world without the CUDA-era deps
        pytest.importorskip(
            "flliper.srt.managers.scheduler_components.output_streamer"
        )
        raise

    class S:
        is_generation = True
        calls: list = []

        # store the reference itself, not a copy: the pass-through case is
        # pinned as the IDENTICAL list object
        def _stream_output_generation(self, reqs, return_logprob, skip_req=None):
            S.calls.append(reqs)

        def _stream_output_embedding(self, reqs):
            S.calls.append(reqs)

    return OutputStreamer, S()


def test_stream_output_drop_rec_behaviour():
    OutputStreamer, fake = _make_fake_streamer()

    phase_a = SimpleNamespace(rid="formhp-cxxwarm-rec-a")
    phase_b = SimpleNamespace(rid="formhp-cxxwarm-rec-b")
    go = SimpleNamespace(rid="formhp-cxxwarm-rec-go-1")
    ab = SimpleNamespace(rid="formhp-cxxwarm-rec-abort-1")
    plain = SimpleNamespace(rid="user-1")

    rec.ACTIVE[0] = True
    try:
        # phase-only batch: nothing is streamed at all
        type(fake).calls = []
        OutputStreamer.stream_output(fake, [phase_a, phase_b], False)
        assert type(fake).calls == []

        # mixed batch: the phase rows drop, the steering rids (GO / ABORT) and the user row stay
        type(fake).calls = []
        mixed = [phase_a, go, plain, ab, phase_b]
        OutputStreamer.stream_output(fake, mixed, False)
        assert type(fake).calls == [[go, plain, ab]]

        # no phase rows: the identical list object passes through untouched
        type(fake).calls = []
        plain_only = [go, plain]
        OutputStreamer.stream_output(fake, plain_only, False)
        assert type(fake).calls == [[plain_only[0], plain]]
        assert type(fake).calls[0] is plain_only

        # the MethodType binding works the same way (the briefing's alternative)
        type(fake).calls = []
        bound = types.MethodType(OutputStreamer.stream_output, fake)
        bound([phase_a, plain], False)
        assert type(fake).calls == [[plain]]
    finally:
        rec.ACTIVE[0] = False

    # inactive: NO filtering at all -- every list reaches the streamer as the identical object
    type(fake).calls = []
    whole = [phase_a, plain]
    OutputStreamer.stream_output(fake, whole, False)
    assert type(fake).calls == [whole]
    assert type(fake).calls[0] is whole
