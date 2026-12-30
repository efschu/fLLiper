# SPDX-License-Identifier: Apache-2.0
"""formhp-donezeile-1108: the FORMHP-REQ-DONE summary line (one per finished
request) in the tokenizer manager. tuisignal-1109 S4: the FORMHP-REQ-LIVE line of
the original branch (2-s asyncio tick) is NOT part of this line -- the 2-s tick is
forbidden (event-driven only); the status page (S1+S2) carries the live values.

Covered:
(A) the DONE line is written EXACTLY ONCE per finished request by
    TokenizerManager._handle_batch_output (intermediate streaming chunks add
    nothing), through a minimal fake batch -- no GPU, no server.
(B) the fields are taken correctly from a fake meta_info (pp/cached/tg/limit/
    ttft_ms/e2e_ms/tok_s/accept_len/accept_rate/end): accept_len = tokens per
    verify round incl. bonus ((correct + verify_ct) / verify_ct, the Decode-batch
    "accept len"), tok_s = decode rate (tg-1)/(e2e-ttft), "-" placeholders.
(B2) TTFT source: stream -> tokenizer first_token_time; non-stream -> the
    scheduler's prefill_finished_time (the first non-stream arrival is the
    50th token); unknown -> "-".
(G) review 1108: never throws (a broken builder leaves the output path and the
    rid cleanup intact), no line work on intermediate chunks (danger direction:
    work per token), abort echo writes end=abort.
(C) division by zero is safe (tg=0, duration 0).
(D) the env switch FLLIPER_FORMHP_REQ_DONE_LINE default ON; "0" writes nothing.
(E) tuisignal-1109 S4: NO live tick exists (no REQ-LIVE marker, no asyncio task,
    no ReqState window counters) -- text test over the tokenizer-manager source.
(F) WORTLAUT-Test (an explicit text test, not a behavior test): the scheduler
    process module must NOT carry the FORMHP-REQ-DONE marker -- the line lives
    only in the tokenizer-manager path.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from types import SimpleNamespace

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")


from flliper.srt.managers.io_struct import BatchStrOutput
import flliper.srt.managers.tokenizer_manager as tm_mod
from flliper.srt.managers.io_struct import AbortReq
from flliper.srt.managers.tokenizer_manager import (
    ReqState,
    TokenizerManager,
    _formhp_req_done_enabled,
    _formhp_req_done_line,
    _formhp_req_ttft_s,
)
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MARKER = "FORMHP-REQ-DONE"
LIVE_MARKER = "FORMHP-REQ-LIVE"  # must stay absent (S4: no 2-s tick)


class FakeEvent:
    def __init__(self):
        self.n = 0

    def set(self):
        self.n += 1


class FakeStats:
    """Only the members _handle_batch_output and the line builders touch."""

    def __init__(self):
        self.created_time = time.perf_counter()
        self.first_token_time = 0.0
        self.finished_time = 0.0
        self.trace_ctx = SimpleNamespace(tracing_enable=False)

    def set_first_token_time(self, ts=None):
        self.first_token_time = ts or time.perf_counter()

    def set_finished_time(self, ts=None):
        self.finished_time = ts or time.perf_counter()

    def get_first_token_latency(self):
        return self.first_token_time - self.created_time

    def get_e2e_latency(self):
        return self.finished_time - self.created_time


def _make_tm_and_state():
    tm = TokenizerManager.__new__(TokenizerManager)
    obj = SimpleNamespace(
        return_logprob=False, stream=False, sampling_params={"max_new_tokens": 256}
    )
    state = ReqState(
        out_list=[], finished=False, event=FakeEvent(), obj=obj, time_stats=FakeStats()
    )
    tm.rid_to_state = {"r1": state}
    tm.enable_metrics = False
    tm.incremental_streaming_output = False
    tm.pdflip_output_book = None
    tm.dump_requests_folder = ""
    tm.crash_dump_folder = ""
    tm.enable_lora = False
    tm.server_args = SimpleNamespace(
        weight_version="v", batch_notify_size=16, speculative_algorithm=None
    )
    return tm, state


def _batch(finish_reason, texts):
    return BatchStrOutput(
        rids=["r1"],
        finished_reasons=[finish_reason],
        output_strs=[texts],
        output_ids=[[1, 2, 3]],
        prompt_tokens=[128],
        completion_tokens=[37],
        reasoning_tokens=[0],
        cached_tokens=[64],
        input_token_logprobs_val=None,
        input_token_logprobs_idx=None,
        output_token_logprobs_val=None,
        output_token_logprobs_idx=None,
        input_top_logprobs_val=None,
        input_top_logprobs_idx=None,
        output_top_logprobs_val=None,
        output_top_logprobs_idx=None,
        input_token_ids_logprobs_val=None,
        input_token_ids_logprobs_idx=None,
        output_token_ids_logprobs_val=None,
        output_token_ids_logprobs_idx=None,
        output_token_entropy_val=None,
        output_hidden_states=None,
        routed_experts=None,
        indexer_topk=None,
        placeholder_tokens_idx=None,
        placeholder_tokens_val=None,
        retraction_counts=[0],
    )


def _done_lines(caplog):
    return [r for r in caplog.records if MARKER in r.getMessage()]


def test_done_line_written_exactly_once_per_finished_request(caplog):
    tm, _state = _make_tm_and_state()
    with caplog.at_level(logging.INFO, logger="flliper.srt.managers.tokenizer_manager"):
        # intermediate streaming chunk: no finish reason -> no line yet
        asyncio.run(tm._handle_batch_output(_batch(None, "hel")))
        assert len(_done_lines(caplog)) == 0
        # final chunk: exactly one line
        asyncio.run(tm._handle_batch_output(_batch({"type": "stop"}, "lo")))
    lines = _done_lines(caplog)
    assert len(lines) == 1
    line = lines[0].getMessage()
    assert f"{MARKER} rid=r1" in line
    assert "pp=128 cached=64 tg=37 limit=256" in line
    assert "ttft_ms=" in line and "e2e_ms=" in line and "tok_s=" in line
    assert "end=stop" in line
    # the request state is gone after finishing (the line is not repeated)
    assert "r1" not in tm.rid_to_state


def test_done_line_switch_off_writes_nothing(caplog):
    os.environ["FLLIPER_FORMHP_REQ_DONE_LINE"] = "0"
    try:
        assert _formhp_req_done_enabled() is False
        tm, _state = _make_tm_and_state()
        with caplog.at_level(
            logging.INFO, logger="flliper.srt.managers.tokenizer_manager"
        ):
            asyncio.run(tm._handle_batch_output(_batch({"type": "stop"}, "hi")))
        assert len(_done_lines(caplog)) == 0
    finally:
        del os.environ["FLLIPER_FORMHP_REQ_DONE_LINE"]


def test_done_line_fields_from_fake_meta_info():
    meta = {
        "prompt_tokens": 96,
        "cached_tokens": 89,
        "completion_tokens": 1720,
        "spec_verify_ct": 430,
        "spec_num_correct_drafts": 1250,
        "spec_accept_rate": 0.4152,
        "finish_reason": {"type": "length"},
    }
    line = _formhp_req_done_line("abc", meta, 0.1024, 14.3789, 2048)
    assert line.startswith(f"{MARKER} rid=abc")
    assert "pp=96 cached=89 tg=1720 limit=2048" in line
    assert "ttft_ms=102.4 e2e_ms=14378.9" in line
    # tok_s = (tg-1) / (e2e - ttft) = 1719 / 14.2765 = 120.4
    assert "tok_s=120.4" in line
    # accept_len = (1250 + 430) / 430 = 3.91 tokens per verify round
    assert "accept_len=3.91 accept_rate=0.42 end=length" in line
    assert "acc=" not in line


def test_done_line_says_whether_a_salt_was_sent_and_never_which(caplog):
    """Done line says whether a salt was sent and never which."""
    meta = {"completion_tokens": 10, "finish_reason": {"type": "stop"}}
    assert _formhp_req_done_line("a", meta, 0.1, 1.0, None, salt=True).endswith("end=stop salt=yes")
    assert _formhp_req_done_line("a", meta, 0.1, 1.0, None, salt=False).endswith("end=stop salt=no")
    assert "salt=" not in _formhp_req_done_line("a", meta, 0.1, 1.0, None)
    for sent, want in ((None, "salt=no"), ("", "salt=no"), ("tenant-7-secret", "salt=yes")):      # through the output path itself
        caplog.clear()
        tm, state = _make_tm_and_state()
        state.obj.extra_key = sent
        with caplog.at_level(logging.INFO, logger="flliper.srt.managers.tokenizer_manager"):
            co = tm._handle_batch_output(_batch({"type": "stop"}, "lo"))      # it awaits nothing here: driven by hand, no event loop needed
            with pytest.raises(StopIteration):
                co.send(None)
        line = _done_lines(caplog)[-1].getMessage()
        assert line.endswith(want) and "tenant-7" not in caplog.text, line


def test_done_line_names_what_the_request_sampled_with(caplog):
    """nemochonk-1224: how many drafted tokens a round keeps depends on the temperature, and no line said it. MUTANTS: the request's own value not before the operator's; greedy written as temp:0."""
    for sent, operator, want in (({"temperature": 1.0, "top_p": 0.95, "top_k": 20}, None, "sampling=temp:1,top_p:0.95,top_k:20"), ({"temperature": 0.0, "top_p": 0.9}, None, "sampling=greedy"),
                                 ({}, {"temperature": 0.7}, "sampling=temp:0.7"), ({"temperature": 0.3}, {"temperature": 0.7, "top_p": 0.8}, "sampling=temp:0.3,top_p:0.8"), ({}, None, "salt=no")):
        caplog.clear()
        tm, state = _make_tm_and_state()
        state.obj.sampling_params = {"max_new_tokens": 256, **sent}
        tm.preferred_sampling_params = operator
        with caplog.at_level(logging.INFO, logger="flliper.srt.managers.tokenizer_manager"):
            co = tm._handle_batch_output(_batch({"type": "stop"}, "lo"))
            with pytest.raises(StopIteration):
                co.send(None)
        line = _done_lines(caplog)[-1].getMessage()
        assert line.endswith(want), line


def test_done_line_no_spec_fields_without_speculation():
    meta = {"completion_tokens": 10, "spec_verify_ct": 0, "finish_reason": {"type": "stop"}}
    line = _formhp_req_done_line("a", meta, 0.1, 1.0, None)
    assert "accept_len" not in line and "accept_rate" not in line


def test_ttft_source_stream_vs_nonstream():
    created = 100.0
    ts = SimpleNamespace(created_time=created, first_token_time=105.0)
    sched = SimpleNamespace(prefill_finished_time=101.5)
    stream = SimpleNamespace(obj=SimpleNamespace(stream=True), time_stats=ts)
    nonstream = SimpleNamespace(obj=SimpleNamespace(stream=False), time_stats=ts)
    assert abs(_formhp_req_ttft_s(stream, sched) - 5.0) < 1e-9
    # non-stream: first arrival (105.0) is the 50th token -> scheduler stamp
    assert abs(_formhp_req_ttft_s(nonstream, sched) - 1.5) < 1e-9
    # non-stream without the scheduler stamp: unknown, never the arrival time
    assert _formhp_req_ttft_s(nonstream, None) == 0.0
    assert _formhp_req_ttft_s(nonstream, SimpleNamespace()) == 0.0


def test_done_line_missing_fields_and_zero_division_safe():
    # tg=0 and duration 0 must not raise and must print placeholders
    line = _formhp_req_done_line("z", {"prompt_tokens": 5}, 0.0, 0.0, None)
    assert "pp=5 cached=- tg=- limit=- ttft_ms=- e2e_ms=- tok_s=- end=-" in line


def test_marker_wordlaut_not_in_scheduler_module():
    # WORTLAUT-TEST (ausdrücklich ein Text-/grep-Test, kein Verhaltens-Test):
    # der Abschlusspfad liegt im Tokenizer-Manager; das Scheduler-Modul darf
    # den Marker nicht enthalten (kein Takt/Poll im Scheduler, Auftragsregel).
    from pathlib import Path

    here = Path(__file__).resolve()
    # walk up to the repo root (the dir holding python/ and test/); works both
    # in the worktree and in the box_pytest rsync layout
    root = next(
        p for p in here.parents if (p / "python" / "flliper").is_dir()
    )
    src = (root / "python" / "flliper" / "srt" / "managers" / "scheduler.py").read_text()
    assert MARKER not in src
    assert LIVE_MARKER not in src


def _two_intermediate_chunks(tm):
    asyncio.run(tm._handle_batch_output(_batch(None, "a")))
    asyncio.run(tm._handle_batch_output(_batch(None, "b")))


def test_no_line_work_on_intermediate_chunks(monkeypatch):
    # DANGER DIRECTION (work per token): intermediate chunks must not touch
    # the DONE builder or the TTFT helper.
    calls = []
    monkeypatch.setattr(tm_mod, "_formhp_req_done_line", lambda *a, **k: calls.append("done") or "x")
    monkeypatch.setattr(tm_mod, "_formhp_req_ttft_s", lambda *a, **k: calls.append("ttft") or 0.0)
    tm, _state = _make_tm_and_state()
    _two_intermediate_chunks(tm)
    assert calls == []


def test_done_builder_exception_never_breaks_output_path(monkeypatch, caplog):
    def boom(*a, **k):
        raise ZeroDivisionError("builder broke")

    monkeypatch.setattr(tm_mod, "_formhp_req_done_line", boom)
    monkeypatch.setattr(tm_mod, "_FORMHP_REQ_LINE_WARNED", False)
    tm, state = _make_tm_and_state()
    with caplog.at_level(logging.INFO, logger="flliper.srt.managers.tokenizer_manager"):
        asyncio.run(tm._handle_batch_output(_batch({"type": "stop"}, "x")))
    # the output reached the request and its state was cleaned up
    assert state.out_list and state.event.n >= 1
    assert "r1" not in tm.rid_to_state
    assert any("FORMHP-REQ-LINE-ERROR" in r.getMessage() for r in caplog.records)


def test_abort_echo_writes_done_line_with_end_abort(caplog):
    tm, state = _make_tm_and_state()
    state.output_ids.extend([7, 8])
    with caplog.at_level(logging.INFO, logger="flliper.srt.managers.tokenizer_manager"):
        tm._handle_abort_req(AbortReq(rid="r1"))
    lines = [r.getMessage() for r in _done_lines(caplog)]
    assert len(lines) == 1
    assert "rid=r1" in lines[0] and "tg=2 limit=256" in lines[0] and "end=abort" in lines[0]
    assert "r1" not in tm.rid_to_state


def test_no_req_live_tick_in_tokenizer_manager():
    # tuisignal-1109 S4 (text test): the 2-s REQ-LIVE tick of the donezeile branch
    # must not exist here -- no marker, no env switch, no task, no window counters.
    from pathlib import Path

    here = Path(__file__).resolve()
    root = next(p for p in here.parents if (p / "python" / "flliper").is_dir())
    src = (root / "python" / "flliper" / "srt" / "managers" / "tokenizer_manager.py").read_text()
    for needle in (
        "FORMHP-REQ-LIVE",
        "FLLIPER_FORMHP_REQ_LIVE_LINE",
        "_formhp_live_loop",
        "_formhp_live_task",
        "_ensure_formhp_live_task",
        "live_prev_tokens",
    ):
        assert needle not in src, needle
    assert not hasattr(TokenizerManager, "_formhp_live_line")
    assert not hasattr(TokenizerManager, "_ensure_formhp_live_task")
    assert "live_prev_tokens" not in ReqState.__dataclass_fields__
    # and the DONE line itself is still wired
    assert "FORMHP-REQ-DONE" in src
