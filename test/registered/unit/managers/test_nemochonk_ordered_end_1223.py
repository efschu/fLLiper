# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223 (a restart is allowed at any time): the server is told to stop in the middle of requests.

* a request that ends within the drain's budget gets its whole answer: nobody is ended, nothing is aborted;
* one that does not gets a named 503 -- a stream its error event, a plain request its error answer -- BEFORE the ranks are told to go, never finish_reason "abort" (half a text a
  client takes for an answer); the schedulers drop it (one AbortReq of all) and only then end (ShutdownReq);
* the end comes also when the naming fails; budget 0 (wait for ever) never ends anybody;
* a stop is noticed at once (the poll was 5 s) and the drain's line does not come once a poll;
* the budget is shorter than the patience of ``docker stop -t 45`` including the ranks' own end;
* the rank: its orderly end writes the disk tier's queue (it is gone before the SIGTERM the drain hung on), wakes the sleeping write thread at once, never drains twice at a time;
* mutants: without the named end a client hears nothing; the ranks told first; without the drain the queued turn is lost.
"""
from __future__ import annotations

import asyncio
import inspect
import logging
import os
import threading
import time
import types
from http import HTTPStatus
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import fastapi  # noqa: E402
import pytest  # noqa: E402

from flliper.srt.managers import shutdown_gate as gate  # noqa: E402
from flliper.srt.managers import tokenizer_manager as tmod  # noqa: E402
from flliper.srt.managers.io_struct import GenerateReqInput  # noqa: E402
from flliper.srt.managers.tokenizer_manager import ReqState, TokenizerManager  # noqa: E402
from flliper.srt.mem_cache import l3_final_drain as fd  # noqa: E402
from flliper.srt.observability.req_time_stats import APIServerReqTimeStats  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def _tm(log, budget=0.2):
    tm = TokenizerManager.__new__(TokenizerManager)
    tm.server_args = mock.MagicMock(weight_version="1", skip_tokenizer_init=False, shutdown_drain_timeout_s=budget, tokenizer_worker_num=1)
    tm.rid_to_state, tm.server_status, tm.gracefully_exit = {}, None, False
    tm.enable_metrics = tm.enable_trace = tm.enable_lora = tm.incremental_streaming_output = False
    tm.crash_dump_folder, tm._subprocess_watchdog = "", None
    tm.request_logger = mock.MagicMock()
    tm.request_metrics_exporter_manager = mock.MagicMock(**{"exporter_enabled.return_value": False})
    tm._dispatch_to_scheduler = lambda req: log.append(("ranks", type(req).__name__, getattr(req, "abort_all", None)))
    return tm


def _open(tm, rid, stream):
    obj = mock.Mock(spec=GenerateReqInput, rid=rid, stream=stream, return_logprob=False, lora_path=None, log_metrics=False, background=False, sampling_params={})
    tm.rid_to_state[rid] = ReqState(out_list=[], finished=False, event=asyncio.Event(), obj=obj, time_stats=APIServerReqTimeStats())
    return obj


async def _client(tm, obj, log):
    try:
        async for out in tm._wait_one_response(obj):
            log.append(("client", obj.rid, out["meta_info"]["finish_reason"]))
    except fastapi.HTTPException as e:
        log.append(("client", obj.rid, {"type": "answer", "status_code": e.status_code, "message": e.detail}))


async def _stop(monkeypatch, tm, log, ends=(), after=0.02):
    """Two open requests (a plain one, a stream), then SIGTERM's flag; ``ends`` finish by themselves ``after`` seconds later. -> what happened, in order."""
    monkeypatch.setattr(gate, "DRAIN_POLL_INTERVAL_S", 0.01)
    monkeypatch.setattr(gate, "END_OPEN_GRACE_S", 0.1)
    monkeypatch.setattr(tmod, "kill_process_tree", lambda *a, **k: log.append(("kill",)))
    monkeypatch.setattr(tmod, "collect_scheduler_processes", lambda *a, **k: [])
    tasks = [asyncio.ensure_future(_client(tm, _open(tm, rid, stream), log)) for rid, stream in (("plain", False), ("stream", True))]
    await asyncio.sleep(0.01)
    tm.gracefully_exit = True

    def finish(rid):
        st = tm.rid_to_state.pop(rid)
        st.finished = True
        st.time_stats.set_finished_time()
        st.out_list.append({"text": "whole", "output_ids": [1], "meta_info": {"id": rid, "finish_reason": {"type": "stop"}, "completion_tokens": 1}})
        st.event.set()

    for rid in ends:
        asyncio.get_running_loop().call_later(after, finish, rid)
    with pytest.raises(SystemExit):
        await asyncio.wait_for(tm.sigterm_watchdog(), 8)
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    return log


def _of(log, who):
    return [x[1:] for x in log if x[0] == who]


def test_what_ends_in_time_is_whole_and_nobody_is_ended(monkeypatch):
    log = asyncio.run(_run(monkeypatch, 5.0, ("plain", "stream")))
    assert {r: f["type"] for r, f in _of(log, "client")} == {"plain": "stop", "stream": "stop"}
    assert _of(log, "ranks") == [("ShutdownReq", None)] and log[-1] == ("kill",)


async def _run(monkeypatch, budget, ends=(), **kw):
    log = []
    return await _stop(monkeypatch, _tm(log, budget), log, ends, **kw)


def test_what_does_not_end_in_time_hears_a_503_before_the_ranks_go(monkeypatch):
    log = asyncio.run(_run(monkeypatch, 0.2))
    heard = dict(_of(log, "client"))
    assert sorted(heard) == ["plain", "stream"]
    for rid, x in heard.items():
        assert x["type"] == ("answer" if rid == "plain" else "abort") and x["status_code"] == HTTPStatus.SERVICE_UNAVAILABLE and "Send it again" in x["message"]
    assert isinstance(heard["stream"]["status_code"], HTTPStatus)           # what serving_chat asks for to write an error event instead of a finished answer
    assert _of(log, "ranks") == [("AbortReq", True), ("ShutdownReq", None)]
    assert max(i for i, x in enumerate(log) if x[0] == "client") < log.index(("ranks", "ShutdownReq", None)) < log.index(("kill",))


def test_only_the_late_one_is_ended(monkeypatch):
    heard = dict(_of(asyncio.run(_run(monkeypatch, 0.3, ("plain",))), "client"))
    assert heard["plain"]["type"] == "stop" and heard["stream"]["status_code"] == HTTPStatus.SERVICE_UNAVAILABLE


def test_the_end_comes_when_the_naming_fails(monkeypatch):
    from flliper.srt import formhp_named_end as ne

    monkeypatch.setattr(ne, "end_open", mock.Mock(side_effect=RuntimeError("broken")))
    log = asyncio.run(_run(monkeypatch, 0.1))
    assert _of(log, "ranks")[-1] == ("ShutdownReq", None) and log[-1] == ("kill",)


def test_budget_zero_ends_nobody(monkeypatch):
    log = []
    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(asyncio.wait_for(_stop(monkeypatch, _tm(log, 0.0), log), 0.5))
    assert log == []


def test_mutant_without_the_named_end_no_client_hears_a_word(monkeypatch):
    async def nothing(tm):
        return 0

    monkeypatch.setattr(gate, "end_open", nothing)
    log = asyncio.run(_run(monkeypatch, 0.1))
    assert _of(log, "client") == [] and _of(log, "ranks") == [("ShutdownReq", None)]


def test_a_stop_is_noticed_at_once_and_the_line_does_not_come_once_a_poll(monkeypatch, caplog):
    assert gate.DRAIN_POLL_INTERVAL_S <= 0.5 and gate.DRAIN_SAY_S >= 2.0
    with caplog.at_level(logging.INFO):
        log = asyncio.run(_run(monkeypatch, 0.5))                           # ~50 polls
    lines = [r.getMessage() for r in caplog.records if "Gracefully exiting" in r.getMessage()]
    assert log[-1] == ("kill",) and lines == [lines[0]] and "number of requests 2" in lines[0]
    caplog.clear()
    with caplog.at_level(logging.INFO):
        asyncio.run(_run(monkeypatch, 5.0, ("plain", "stream")))
    lines = [r.getMessage() for r in caplog.records if "Gracefully exiting" in r.getMessage()]
    assert "number of requests 0" in lines[-1] and len(lines) <= 3          # a line when the number changes


def test_the_budget_fits_into_the_patience_of_who_stops_the_server():
    from flliper.srt.server_args import ServerArgs

    assert ServerArgs.__dataclass_fields__["shutdown_drain_timeout_s"].default == gate.DEFAULT_DRAIN_TIMEOUT_S
    src = inspect.getsource(TokenizerManager.sigterm_watchdog)
    ranks = 15.0
    assert "time.monotonic() + 15" in src                                   # the ranks' own end, waited for after the ShutdownReq
    assert gate.DEFAULT_DRAIN_TIMEOUT_S + gate.END_OPEN_GRACE_S + ranks + fd.FINAL_DRAIN_S + 1.0 <= 60.0   # our scripts stop with -t 100


# ---------------------------------------------------------------------------------------------------------------- the rank
class _Tier:
    """formhp_l3d's shape: a queue, a write thread that sleeps on its own event, the pass the drain calls."""

    def __init__(self, asleep=True):
        self.q, self.written, self.file_path, self.at_once = ["turn"], [], "/x", None
        self._l3wb_stop, self.wake_w, self.passes, self.most = threading.Event(), threading.Event(), 0, 0
        self._l3wb_thread = threading.Thread(target=self._loop, daemon=True)
        self._l3wb_thread.start()

    def _loop(self):
        while not self._l3wb_stop.is_set():
            self.wake_w.wait(timeout=2.5)                                   # asleep: the queued turn came without a wake (the worst moment)
            self.wake_w.clear()

    def l3_write_behind_pass(self, budget_bytes=None, quiet=None, cont=False, slice_s=None):
        self.passes += 1
        self.most = max(self.most, self.passes)
        n = len(self.q)
        time.sleep(0.05)
        self.written += self.q
        self.q = []
        self.passes -= 1
        return {"written": n, "bytes": n, "pending": 0}


@pytest.fixture
def tier(monkeypatch):
    t = _Tier()
    monkeypatch.setattr(fd, "_BACKENDS", {t})
    monkeypatch.setattr(fd, "_PRE_DRAIN", [])
    yield t
    t._l3wb_stop.set()
    t.wake_w.set()


def _rank_ends():
    from flliper.srt.managers.scheduler import Scheduler

    t0 = time.monotonic()                                                   # (the import alone takes seconds)
    Scheduler.release_host_resources(types.SimpleNamespace(hisparse_coordinator=None))
    return time.monotonic() - t0


def test_the_ranks_orderly_end_writes_the_queued_turn_and_wakes_the_writer(tier, caplog):
    with caplog.at_level(logging.WARNING):
        took = _rank_ends()
    assert tier.written == ["turn"] and took < 1.5                          # the write thread sleeps up to 2.5 s: woken, not waited for
    assert any("L3-FINAL-DRAIN" in r.getMessage() and "the orderly end" in r.getMessage() for r in caplog.records)


def test_the_orderly_end_comes_when_the_drain_raises(monkeypatch):
    monkeypatch.setattr(fd, "drain_now", mock.Mock(side_effect=RuntimeError("disk gone")))
    done = []
    from flliper.srt.managers.scheduler import Scheduler

    Scheduler.release_host_resources(types.SimpleNamespace(hisparse_coordinator=types.SimpleNamespace(destroy=lambda: done.append(1))))
    assert done == [1]


def test_never_two_drains_at_a_time_but_a_second_one_after_it(tier):
    ts = [threading.Thread(target=fd.drain_now, args=("x",)) for _ in range(3)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert tier.most == 1 and tier.written == ["turn"]
    tier.q = ["late"]
    fd.drain_now("SIGTERM")
    assert tier.written == ["turn", "late"]


def test_the_rank_calls_it_on_the_orderly_path_alone():
    from flliper.srt.managers import scheduler as S

    src = inspect.getsource(S.run_scheduler_process)
    i = src.index("scheduler.release_host_resources()")
    assert src[:i].rstrip().endswith("if scheduler.gracefully_exit:")       # a failed rank's card may be wedged: nothing is read from it


def test_mutant_without_the_drain_the_queued_turn_is_lost(tier, monkeypatch):
    given = []
    monkeypatch.setattr(fd, "drain_now", lambda *a: given.append(a) or [])
    _rank_ends()
    assert tier.written == [] and tier.q == ["turn"]
    assert given == [("the orderly end", fd.ORDERLY_DRAIN_S)] and fd.FINAL_DRAIN_S < fd.ORDERLY_DRAIN_S <= 10.0   # (its 15 s are waited for: the test of the budget above)


def test_an_end_whose_seconds_are_over_says_what_is_missing(tier, monkeypatch, caplog):
    go = threading.Event()
    monkeypatch.setattr(tier, "l3_write_behind_pass", lambda **k: go.wait(20) and {} or {})
    tier.still_open = lambda: "4 turn(s)"
    t0 = time.monotonic()
    with caplog.at_level(logging.WARNING):
        assert fd.drain_now("the orderly end", 0.2) == []
    assert time.monotonic() - t0 < 5.0
    go.set()
    line = [r.getMessage() for r in caplog.records if "stopped=timeout" in r.getMessage()]
    assert len(line) == 1 and "after 0.2 s" in line[0] and "not begun: /x: 4 turn(s)" in line[0]
    while fd._STATE["running"]:
        time.sleep(0.01)
