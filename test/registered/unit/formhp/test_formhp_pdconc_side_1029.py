# SPDX-License-Identifier: Apache-2.0
"""formhp-pdconc-1b-1029 stage 1b-S: a read beside the decoding seats runs each chunk's target forward on a side thread while
the scheduler thread keeps running decode rounds (Basalt generate.cpp:9535-9666).

CPU tests on a stand-in scheduler driven like the overlap loop (the same formhp_pdconc entry points the real loop calls:
side_poll at the top of an iteration, decode_turn as the gate, side_try_launch instead of run_batch, side_idle without a
batch): (a) decode rounds run WHILE a chunk's forward runs on thread B, (b) the mailbox job (draft KV / result) and the
chunk's preparation run on the scheduler thread, (c) seat tokens, the read's state and its first tokens bit-identical to the
serial order (deterministic CPU model), (d) a missing adapter = stage 1, named once, (e) the switch off = stage 1
byte-identical, (f) an error on thread B ends the read, named, the request aborted, the seats decode on, no hang. Plus the
lane, the KV-grow query, the round-tick pauses, the GIL yield, the DFlash split, and the wiring / mirror of run_batch.
"""

from __future__ import annotations

import ast
import logging
import os
import re
import threading
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt import formhp_pdconc as P
from flliper.test.ci.ci_register import register_cpu_ci
from flliper.srt.utils.common import Range  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

LOGGER = "flliper.srt.managers.scheduler"


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in list(os.environ):
        if k.startswith("FLLIPER_FORMHP_PDCONC"):
            monkeypatch.delenv(k, raising=False)
    P.reset_for_tests()
    P.reset_adapters_for_tests()
    P._SIDE_LIVE[0] = None
    P._off_said.clear()
    P._CAPTURE_READY[0] = None
    P.set_side_ready(P.side_path_ready)
    # formhp-sideread-1102: a side read needs a measured decode round (no seed); these tests are about the side path, not that gate
    from flliper.srt import formhp_round_transient as _frt

    _frt.reset_for_tests()
    _frt.note(122 << 20)
    yield
    _frt.reset_for_tests()
    P.reset_for_tests()
    P.reset_adapters_for_tests()
    P._SIDE_LIVE[0] = None
    P._off_said.clear()


def _ready_adapters():
    from contextlib import nullcontext

    P.register_side_adapters(lane_ready=lambda: (True, "test lane"), side_context=lambda: nullcontext(),
                             side_prefill_backend=lambda mr: nullcontext())


# ---------------------------------------------------------------------------------------------------------------------------
# stand-ins + a deterministic CPU model
# ---------------------------------------------------------------------------------------------------------------------------
class FM:
    def __init__(self, extend):
        self.e = extend

    def is_extend(self):
        return self.e

    def is_decode(self):
        return not self.e


class Batch:
    def __init__(self, reqs, extend, chunked_req=None):
        self.reqs = list(reqs)
        self.forward_mode = FM(extend)
        self.is_prefill_only = False
        self.chunked_req = chunked_req  # ScheduleBatch.init_new(chunked_req=self.chunked_req)

    def filter_out(self, req):
        """ScheduleBatch.filter_batch(chunked_req_to_exclude=[req])'s effect on what the gate reads (Q1 MUSS 1): the request
        leaves reqs, chunked_req and forward_mode stay."""
        self.reqs = [r for r in self.reqs if r is not req]

    def is_empty(self):
        return not self.reqs


class Req:
    def __init__(self, rid, total):
        self.rid = rid
        self.origin_input_ids = list(range(total))
        self.prefix_indices = []
        self.extend_range = None
        self.aborted = None


H = 16
_W = torch.Generator().manual_seed(7)
W1 = torch.randn(H, H, generator=_W, dtype=torch.float32)
W2 = torch.randn(H, 97, generator=_W, dtype=torch.float32)
EMB = torch.randn(97, H, generator=_W, dtype=torch.float32)


class Seat:
    """A decoding request: state h, one token per round (argmax of a fixed CPU model)."""

    def __init__(self, seed=None, h=None):
        self.h = h.clone() if h is not None else torch.randn(H, generator=torch.Generator().manual_seed(seed),
                                                              dtype=torch.float32)
        self.toks = []

    def step(self):
        self.h = torch.tanh(self.h @ W1 + EMB[self.toks[-1] if self.toks else 0])
        self.toks.append(int(torch.argmax(self.h @ W2)))


def prefill_chunk(state, ids):
    for t in ids:
        state = torch.tanh(state @ W1 + EMB[t % 97])
    return state


class Worker:
    """The DFlash split's names (the side read's eligibility asks for them)."""

    def forward_extend_prepare(self, batch):
        pass

    def forward_extend_target(self, batch):
        pass

    def forward_extend_finish(self, batch, out, on_publish=None, bind_owner=False):
        return out


class Sched:
    def __init__(self, seats):
        self._formhp_solo = True
        self.enable_overlap = True
        self.enable_unified_memory = False
        self.model_worker = Worker()
        self.running_batch = Batch(seats, extend=False)
        self.chunked_req = None
        self.last_batch = None
        self.idle_sleeper = None


class Model:
    """The read: its state (the 'draft KV' the mailbox job writes) is owned by the scheduler thread."""

    def __init__(self, req, chunk_s=0.03, fail_at=None):
        self.req = req
        self.st = torch.zeros(H)
        self.chunk_s = chunk_s
        self.fail_at = fail_at
        self.in_chunk = threading.Event()
        self.threads = {"pre": set(), "target": set(), "finish": set(), "fail": set()}
        self.chunks = 0

    def ops(self, sched):
        def pre(batch):
            self.threads["pre"].add(threading.current_thread().name)
            a = len(self.req.prefix_indices)
            n = self.req.extend_range.length
            return {"ids": self.req.origin_input_ids[a:a + n], "st": self.st.clone(), "end": a + n}

        def target(batch, t):
            self.threads["target"].add(threading.current_thread().name)
            self.chunks += 1
            if self.fail_at is not None and self.chunks == self.fail_at:
                raise RuntimeError("peer window lost")
            self.in_chunk.set()
            out = prefill_chunk(t["st"], t["ids"])
            time.sleep(self.chunk_s)  # the chunk's GPU time: the decode rounds run meanwhile
            self.in_chunk.clear()
            return out

        def finish(batch, t, out):
            self.threads["finish"].add(threading.current_thread().name)
            self.st = out  # the prompt's draft KV / the result: written on the scheduler thread
            return {"st": out, "end": t["end"]}

        def fail(batch, t, err):
            self.threads["fail"].add(threading.current_thread().name)
            for r in batch.reqs:
                r.aborted = f"{type(err).__name__}: {err}"
                if sched.chunked_req is r:
                    sched.chunked_req = None

        return P.SideOps(pre=pre, target=target, finish=finish, fail=fail)


def run_loop(total, width, n_seats, side=True, want_tokens=60, read_tokens=8, fail_at=None, chunk_s=0.03, fake_clock=False,
             attach_driver=True, max_iter=200_000, deadline_s=20.0):
    """The overlap loop's order on the Form B host, reduced to what the side read touches (scheduler.py event_loop_overlap:
    side poll at the top, get_next_batch_to_run = stash + gate + chunk build, side launch instead of run_batch, decode round,
    side idle without a batch). Returns a dict of the run."""
    t = [0.0]
    if fake_clock:
        P.reset_for_tests(lambda: t[0])
    else:
        P.reset_for_tests()
    P.state().selftested = True
    seats = [Seat(s) for s in range(1, n_seats + 1)]
    req = Req("read", total)
    sched = Sched(seats)
    model = Model(req, chunk_s=chunk_s, fail_at=fail_at)
    if attach_driver:
        sched._formhp_pdconc_side = P.SideDriver(sched, model.ops(sched))
    kinds = []
    decodes_in_chunk = [0]
    rows_done = [0]  # rows whose forward finished (the stash takes them)
    next_row = [0]  # rows handed to a chunk
    read_seat = [None]
    t_end = time.monotonic() + deadline_s

    def read_joins(st):
        read_seat[0] = Seat(h=st)  # the read's last chunk: it joins the running batch
        sched.running_batch.reqs.append(read_seat[0])

    def need():
        return any(len(s.toks) < want_tokens for s in seats) or (
            read_seat[0] is not None and len(read_seat[0].toks) < read_tokens)

    for _ in range(max_iter):
        assert time.monotonic() < t_end, "loop hung"
        # -- top of the iteration: the side read's mailbox --
        done = P.side_poll(sched)
        if done is not None:
            b, res = done
            rows_done[0] = res["end"]
            sched.last_batch = b
            kinds.append("p")
            if sched.chunked_req is None:
                read_joins(res["st"])  # the read's last chunk
        # -- get_next_batch_to_run --
        d = sched.__dict__.get("_formhp_pdconc_side")
        busy = d is not None and d.in_flight()
        if not busy and sched.chunked_req is req and len(req.prefix_indices) < rows_done[0]:
            req.prefix_indices = list(range(rows_done[0]))  # stash_chunked_request
        lb = sched.last_batch
        if lb is not None and sched.chunked_req is not None and lb.forward_mode.is_extend():
            lb.filter_out(sched.chunked_req)  # get_next_batch_to_run's merge filter runs BEFORE the gate
        held = P.decode_turn(sched, sched.running_batch, sched.last_batch)
        rest = total - next_row[0]
        if not held and not busy and req.aborted is None and rest > 0:
            n = min(width, rest)
            req.extend_range = Range(next_row[0], next_row[0] + n)
            next_row[0] += n
            sched.chunked_req = req if rest - n > 0 else None
            chunk = Batch([req], extend=True, chunked_req=sched.chunked_req)
            if side and P.side_try_launch(sched, chunk):
                kinds.append("S")
                sched.last_batch = None  # this iteration launched nothing here
            else:  # serial: run_batch on this thread
                a = len(req.prefix_indices)
                model.st = prefill_chunk(model.st, req.origin_input_ids[a:a + n])
                rows_done[0] = a + n
                kinds.append("P")
                sched.last_batch = chunk
                t[0] += 1.0
                if sched.chunked_req is None:
                    read_joins(model.st)
                else:
                    req.prefix_indices = list(range(rows_done[0]))  # the next pass's stash
            continue
        if sched.running_batch.reqs and need():
            for s in sched.running_batch.reqs:
                s.step()
            if model.in_chunk.is_set():
                decodes_in_chunk[0] += 1
            kinds.append("D")
            sched.last_batch = Batch(sched.running_batch.reqs, extend=False)
            t[0] += 0.1
            if not fake_clock:
                time.sleep(0.001)
            continue
        sched.last_batch = None
        if P.side_idle(sched):
            continue
        read_over = req.aborted is not None or (rest <= 0 and not busy and (sched.chunked_req is None))
        if read_over and not need() and not busy:
            break
    d = sched.__dict__.get("_formhp_pdconc_side")
    return {"kinds": "".join(kinds), "seats": [list(s.toks)[:want_tokens] for s in seats], "st": model.st, "model": model,
            "sched": sched, "req": req, "read_toks": None if read_seat[0] is None else list(read_seat[0].toks)[:read_tokens],
            "decodes_in_chunk": decodes_in_chunk[0], "driver": d}


# ---------------------------------------------------------------------------------------------------------------------------
# (a) (b) (c): decode WHILE the chunk runs, jobs on the scheduler thread, outputs bitwise equal to the serial order
# ---------------------------------------------------------------------------------------------------------------------------
def test_a_decode_rounds_run_while_the_chunk_forward_runs_on_thread_b():
    _ready_adapters()
    r = run_loop(total=4 * 8192 + 100, width=8192, n_seats=2)
    assert r["kinds"].count("S") == 5 and r["kinds"].count("p") == 5, r["kinds"]
    assert "P" not in r["kinds"]  # no chunk ran on the scheduler thread
    assert r["decodes_in_chunk"] >= 5  # decode rounds counted while thread B was inside a chunk's forward
    d = r["driver"]
    assert d.stats == {"launches": 5, "completed": 5, "failed": 0, "reads": 1}
    assert not d.lane.busy() and not P.side_read_active()


def test_b_preparation_and_mailbox_jobs_run_on_the_scheduler_thread():
    _ready_adapters()
    r = run_loop(total=3 * 8192, width=8192, n_seats=1)
    me = threading.current_thread().name
    th = r["model"].threads
    assert th["pre"] == {me} and th["finish"] == {me}  # allocation-side prep and the draft-KV/result job: here
    assert th["target"] == {"formhp-pdconc-side"}  # only the target forward on thread B
    assert r["driver"].lane.jobs == 3  # one mailbox job per chunk


def test_c_seat_tokens_and_prefill_result_bitwise_equal_to_the_serial_order():
    _ready_adapters()
    side = run_loop(total=3 * 8192 + 333, width=8192, n_seats=3, side=True, want_tokens=200)
    P._SIDE_LIVE[0] = None
    serial = run_loop(total=3 * 8192 + 333, width=8192, n_seats=3, side=False, attach_driver=False, fake_clock=True,
                      want_tokens=200)
    assert "S" in side["kinds"] and "S" not in serial["kinds"] and "P" in serial["kinds"]
    assert side["seats"] == serial["seats"]  # every seat's tokens, in order
    assert torch.equal(side["st"], serial["st"])  # the read's state after the last chunk, bitwise
    assert side["read_toks"] == serial["read_toks"] and len(side["read_toks"]) == 8  # the read's own first tokens


def test_side_line_names_the_read(caplog):
    _ready_adapters()
    with caplog.at_level(logging.INFO, logger=LOGGER):
        run_loop(total=3 * 8192, width=8192, n_seats=2)
    lines = [m for m in caplog.messages if m.startswith("FORMHP-PDCONC side rid=")]
    assert len(lines) == 1, caplog.messages
    m = re.search(r"chunks=(\d+) windows=(\d+) decodes=(\d+) jobs=(\d+) job_ms_max=([\d.]+) gap_max_ms=(\d+)", lines[0])
    assert m and int(m.group(1)) == 3 and int(m.group(2)) > 0 and int(m.group(4)) == 3
    assert "end=done" in lines[0]


# ---------------------------------------------------------------------------------------------------------------------------
# (d) (e): stage 1 stays when a part is missing / the switch is off
# ---------------------------------------------------------------------------------------------------------------------------
def test_d_missing_adapter_keeps_stage_1_named_once(caplog):
    with caplog.at_level(logging.INFO, logger=LOGGER):
        r = run_loop(total=3 * 16384, width=16384, n_seats=2, fake_clock=True)
    assert "S" not in r["kinds"] and r["kinds"].startswith("PD"), r["kinds"]  # stage 1: decode turns between the chunks
    assert "PP" not in r["kinds"][: r["kinds"].rindex("P") + 1]
    off = [m for m in caplog.messages if "side=off" in m]
    # formhp-pdconc1b-lane-1029: the lane module exists now -- outside a constructed Form B host its ready() is False, named
    assert len(off) == 1 and ("no second protocol lane" in off[0] or "lane not ready: no host lanes" in off[0]), off
    ok, why = P.lane_ready()
    assert not ok and ("formhp_lane" in why or "no host lanes" in why)


def test_d_each_missing_part_is_named():
    from contextlib import nullcontext

    sched = Sched([])
    P.register_side_adapters(lane_ready=lambda: (False, "peer lane not built"))
    assert P.adapters_ready(sched) == (False, "lane not ready: peer lane not built")
    P.register_side_adapters(lane_ready=lambda: (True, ""))
    P._LOOKED["side_context"] = (None, "flliper.srt.formhp_side_thread not importable (ModuleNotFoundError)")
    ok, why = P.adapters_ready(sched)
    assert not ok and why.startswith("no side-thread context")
    P.register_side_adapters(side_context=lambda: nullcontext())
    P._LOOKED["side_prefill_backend"] = (None, "x")
    ok, why = P.adapters_ready(sched)
    assert not ok and why.startswith("no side prefill backend")
    P.register_side_adapters(side_prefill_backend=lambda mr: nullcontext())
    assert P.adapters_ready(sched) == (True, "ready")
    P.register_side_adapters(lane_ready=lambda: 1 / 0)
    ok, why = P.adapters_ready(sched)
    assert not ok and "ZeroDivisionError" in why
    with pytest.raises(KeyError):
        P.register_side_adapters(nonsense=lambda: None)


def test_e_switch_off_is_stage_1_byte_identical(monkeypatch, caplog):
    _ready_adapters()
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_SIDE", "0")
    with caplog.at_level(logging.INFO, logger=LOGGER):
        off = run_loop(total=3 * 16384 + 7, width=16384, n_seats=2, fake_clock=True)
    plain = run_loop(total=3 * 16384 + 7, width=16384, n_seats=2, fake_clock=True, attach_driver=False, side=False)
    assert off["kinds"] == plain["kinds"] and "S" not in off["kinds"]
    assert off["seats"] == plain["seats"] and torch.equal(off["st"], plain["st"])
    assert any("side=off why=FLLIPER_FORMHP_PDCONC_SIDE=0" in m for m in caplog.messages)


def test_short_read_or_no_seats_never_goes_to_the_side():
    _ready_adapters()
    r = run_loop(total=16384, width=8192, n_seats=1, fake_clock=True)
    assert "S" not in r["kinds"]
    r = run_loop(total=3 * 16384, width=16384, n_seats=0, fake_clock=True, want_tokens=0)
    assert "S" not in r["kinds"] and r["kinds"].startswith("PPP"), r["kinds"]


# ---------------------------------------------------------------------------------------------------------------------------
# (f): an error on thread B
# ---------------------------------------------------------------------------------------------------------------------------
def test_f_error_on_thread_b_aborts_the_read_names_it_and_decode_goes_on(caplog):
    _ready_adapters()
    with caplog.at_level(logging.INFO, logger=LOGGER):
        r = run_loop(total=4 * 8192, width=8192, n_seats=2, fail_at=2, want_tokens=80)
    d = r["driver"]
    assert d.stats["failed"] == 1 and d.stats["completed"] == 1
    assert r["req"].aborted == "RuntimeError: peer window lost"
    assert r["sched"].chunked_req is None
    assert r["model"].threads["fail"] == {threading.current_thread().name}
    assert all(len(s) == 80 for s in r["seats"])  # the seats decoded on after the failure
    assert not d.lane.busy() and not P.side_read_active() and d.batch is None
    assert any("side read FAILED" in m and "peer window lost" in m for m in caplog.messages)
    assert any("FORMHP-PDCONC side rid=read" in m and "end=failed" in m for m in caplog.messages)


def test_failing_mailbox_job_ends_the_read_too():
    _ready_adapters()
    sched = Sched([Seat(1)])
    model = Model(Req("read", 3 * 8192))
    ops = model.ops(sched)
    ops.finish = lambda b, t, out: (_ for _ in ()).throw(ValueError("draft KV write failed"))
    d = sched._formhp_pdconc_side = P.SideDriver(sched, ops)
    model.req.extend_range = Range(0, 8192)
    sched.chunked_req = model.req
    assert d.try_launch(Batch([model.req], extend=True))
    t_end = time.monotonic() + 5
    while d.in_flight():
        assert time.monotonic() < t_end
        assert d.poll() is None
        d.idle()
    assert d.stats["failed"] == 1 and model.req.aborted == "ValueError: draft KV write failed"


# ---------------------------------------------------------------------------------------------------------------------------
# the gate, the lane, the queries
# ---------------------------------------------------------------------------------------------------------------------------
def test_gate_holds_while_a_chunk_is_in_flight_even_when_pdconc_is_off(monkeypatch):
    sched = Sched([Seat(1)])
    d = sched._formhp_pdconc_side = P.SideDriver(sched, Model(Req("r", 1)).ops(sched))
    d.batch = object()  # in flight
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC", "0")
    assert P.decode_turn(sched, sched.running_batch, None) is True
    d.batch = None
    assert P.decode_turn(sched, sched.running_batch, None) is False


def test_lane_post_runs_on_the_scheduler_thread_errors_travel_and_abort_wakes():
    lane = P.SideLane("t-lane")
    lane.start(lambda post, stop: [post(lambda: threading.current_thread().name) for _ in range(3)])
    while not lane.finished():
        if not lane.pump():
            lane.wait(0.001)
    ok, out, err = lane.take()
    assert ok and out == [threading.current_thread().name] * 3 and lane.jobs == 3
    lane.start(lambda post, stop: post(lambda: 1 / 0))
    while not lane.finished():
        if not lane.pump():
            lane.wait(0.001)
    ok, out, err = lane.take()
    assert not ok and isinstance(err, ZeroDivisionError)
    lane.start(lambda post, stop: post(lambda: "never"))
    time.sleep(0.02)
    lane.abort()  # the scheduler thread never pumps: thread B must not hang
    t_end = time.monotonic() + 2
    while not lane.finished():
        assert time.monotonic() < t_end
        time.sleep(0.001)
    ok, out, err = lane.take()
    assert not ok and isinstance(err, P.SideAborted)
    assert lane.post(lambda: 7) == 7  # not on a side thread: in place


def test_lane_selftest_passes():
    assert P.lane_selftest() == (True, "ok")


def test_run_on_scheduler_from_thread_b():
    _ready_adapters()
    sched = Sched([Seat(1)])
    seen = []
    model = Model(Req("read", 3 * 8192))
    ops = model.ops(sched)
    inner = ops.target

    def target(b, t):
        seen.append(P.run_on_scheduler(lambda: threading.current_thread().name))
        return inner(b, t)

    ops.target = target
    d = sched._formhp_pdconc_side = P.SideDriver(sched, ops)
    model.req.extend_range = Range(0, 8192)
    sched.chunked_req = model.req
    assert d.try_launch(Batch([model.req], extend=True))
    t_end = time.monotonic() + 5
    out = None
    while out is None:
        assert time.monotonic() < t_end
        out = d.poll()
        if out is None:
            d.idle()
    assert seen == [threading.current_thread().name]
    assert P.run_on_scheduler(lambda: 3) == 3


class ExK:
    def __init__(self, k, k_for):
        self.k, self.tokens, self.gdn = k, 1000, None
        self._k_for = k_for

    def k_for(self, tokens, g):
        return self._k_for


def test_kv_grows_only_from_free_vram_beside_a_side_read():
    assert P.kv_grow_refusal(ExK(100, 90), 2000) is None  # no side read: as before
    d = P.SideDriver(Sched([]), Model(Req("r", 1)).ops(Sched([])))
    d.read = P._SideReadStat(rid="r", t0=0.0)
    P._SIDE_LIVE[0] = d
    assert P.side_read_active()
    why = P.kv_grow_refusal(ExK(100, 90), 2000)
    assert why and "only from free VRAM" in why and "100->90" in why
    assert P.kv_grow_refusal(ExK(100, 100), 2000) is None  # fits beside the experts: grows
    assert P.kv_grow_refusal(ExK(100, None), 2000)  # unreachable: waits


def test_round_tick_pauses_beside_a_side_read():
    from flliper.srt import formhp_scheduler_hooks as Hk

    class Fit:
        cap = 0

    s = type("S", (), {})()
    s._formhp_chunk_fit = Fit()
    s.chunked_req = None
    assert Hk.side_read_live() is False and Hk._side_pause("zc") is False
    d = P.SideDriver(Sched([]), Model(Req("r", 1)).ops(Sched([])))
    d.read = P._SideReadStat(rid="r", t0=0.0)
    P._SIDE_LIVE[0] = d
    assert Hk.side_read_live() is True
    assert Hk.handback_tick(s, object()) == "held: side read live"  # the room stays the chunk's
    assert Hk._side_pause("cascade_idle") is True
    src = _src("formhp_scheduler_hooks.py")
    assert src.count('if not _side_pause("cascade_idle"):') == 2 and src.count('if not _side_pause("zc"):') == 2
    assert "_pdm.kv_grow_refusal(ex, want)" in _src("formhp_kv_elastic.py")


def test_gil_yield_waits_only_on_thread_b(monkeypatch):
    from flliper.srt import formhp_round_gate as RG

    calls = []
    monkeypatch.setattr(RG, "wait_outside", lambda max_s=0.015: calls.append(threading.get_ident()) or 0.001)

    def layer(x):
        return x + 1

    y = P._LayerYield()
    go, done = threading.Event(), threading.Event()
    ident = []

    def b():
        ident.append(threading.get_ident())
        assert y.begin([layer.__code__], threading.get_ident())
        for i in range(3):
            layer(i)
        go.set()
        done.wait(2)
        y.end()

    th = threading.Thread(target=b)
    th.start()
    go.wait(2)
    layer(0)  # the scheduler thread through the same code: no wait
    done.set()
    th.join()
    assert calls == ident * 3 and y.waits == 3
    layer(1)
    assert len(calls) == 3  # unregistered after end()
    assert not P._LayerYield().begin([], 0)


# ---------------------------------------------------------------------------------------------------------------------------
# the scheduler's side: DFlash split, loop wiring, run_batch mirror
# ---------------------------------------------------------------------------------------------------------------------------
def _src(rel):
    with open(os.path.join(os.path.dirname(P.__file__), rel), encoding="utf-8") as f:
        return f.read()


def _func_src(src, name):
    tree = ast.parse(src)
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef) and n.name == name:
            return ast.get_source_segment(src, n)
    raise AssertionError(name)


def test_dflash_extend_branch_is_the_three_steps_in_order():
    s = _src("speculative/dflash_worker_v2.py")
    f = _func_src(s, "forward_batch_generation")
    a = f.index("self._extend_note_and_capture(batch)")
    b = f.index("batch_output = _short_read.forward(self, batch, self.forward_extend_target)")      # (nemochonk-1223: the step, or a short rest through the recorded rounds)
    c = f.index("return self.forward_extend_finish(batch, batch_output, on_publish)")
    assert a < b < c
    fin = _func_src(s, "forward_extend_finish")
    assert fin.index("on_publish(batch_output.new_seq_lens)") < fin.index("self.prefill_after_target(")
    assert "self.target_worker.forward_batch_generation(batch)" in _func_src(s, "forward_extend_target")


def test_loop_wiring_in_the_overlap_loop():
    s = _src("managers/scheduler.py")
    loop = _func_src(s, "event_loop_overlap")
    assert loop.index("_side_done = _formhp_side_poll(self)") < loop.index("plan = self.get_next_batch_to_run(")
    assert loop.index("and _formhp_side_launch(self, batch)") < loop.index("batch_result = self.run_batch(batch)")
    assert "if not _formhp_side_idle(self):" in loop
    gn = _func_src(s, "get_next_batch_to_run")
    assert "_side_busy = _formhp_side_busy(self)" in gn
    assert "and not _side_busy:\n                self.stash_chunked_request(self.chunked_req)" in gn
    assert "if not _side_busy:\n            # (a chunked abort" in gn
    fw = _func_src(s, "_run_batch_forward")
    a = fw.index("if _formhp_preamble_only:")
    assert fw.index("time.sleep(self.forward_sleep_time)") < a < fw.index("if batch.forward_mode.is_prebuilt():")


def test_side_ops_mirror_every_call_of_run_batchs_overlap_branch():
    s = _src("managers/scheduler.py")
    run = _func_src(s, "run_batch") + _func_src(s, "_run_batch_forward")
    for name in P.MIRRORED_RUN_BATCH_CALLS:
        assert name in run, f"mirrored call {name!r} no longer in run_batch: update formhp_pdconc.scheduler_side_ops"
    fw = _func_src(s, "_run_batch_forward")
    seg = fw[fw.index("            if self.enable_overlap:"):
             fw.index("            elif self.enable_pdmux and batch.forward_mode.is_split_prefill():")]
    seg = "\n".join(line.split("#")[0] for line in seg.split("\n"))
    calls = set(re.findall(r"\b((?:self\.)?[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\(", seg))
    trivial = {"batch.batch_size", "batch.forward_mode.is_decode", "batch.spec_algorithm.is_none", "extend", "partial",
               "forward_done.record", "self.device_module.Event", "_cd_ring.acquire"}
    covered = tuple(P.MIRRORED_RUN_BATCH_CALLS) + tuple(P.NOT_MIRRORED_RUN_BATCH_CALLS)
    new = sorted(c for c in calls if c not in trivial and not any(k in c for k in covered))
    assert not new, f"run_batch's overlap branch calls {new}: mirror them in scheduler_side_ops or name why not"


# ---------------------------------------------------------------------------------------------------------------------------
# proven by a side chunk, the side-ready predicate at the decode capture, thread B's stream
# ---------------------------------------------------------------------------------------------------------------------------
def test_proven_set_once_decode_rounds_ran_beside_a_side_chunk(caplog):
    _ready_adapters()
    assert not P.state().proven
    with caplog.at_level(logging.INFO, logger=LOGGER):
        r = run_loop(total=3 * 8192, width=8192, n_seats=2)
    assert r["kinds"].startswith("SD")  # decode rounds while the first chunk was in flight
    assert P.state().proven
    assert any("proven:" in m and "beside a side chunk" in m for m in caplog.messages)


def test_no_proof_without_decode_beside_the_chunk():
    _ready_adapters()
    sched = Sched([Seat(1)])
    model = Model(Req("read", 3 * 8192), chunk_s=0.0)
    d = sched._formhp_pdconc_side = P.SideDriver(sched, model.ops(sched))
    model.req.extend_range = Range(0, 8192)
    sched.chunked_req = model.req
    assert d.try_launch(Batch([model.req], extend=True, chunked_req=model.req))
    t_end = time.monotonic() + 5
    while d.poll() is None:
        assert time.monotonic() < t_end
        d.idle()  # no decode round ran beside the chunk
    assert not P.state().proven


def test_a_model_that_sends_its_rounds_ahead_reads_no_prompt_beside_them():
    """formhp_rounds_ahead.step waits for the round that is out in front of every other pass; a side chunk does not ask it, so such a model (DeepSeek-V4.1) reads serially. Every other one as before."""
    from types import SimpleNamespace as NS

    _ready_adapters()
    for model, want in ((NS(), True), (NS(rounds_ahead=None), True), (NS(rounds_ahead=object()), False)):
        sched = Sched([Seat(1)])
        sched.tp_worker = NS(model_runner=NS(model=model))
        read = Model(Req("read", 3 * 8192), chunk_s=0.0)
        d = sched._formhp_pdconc_side = P.SideDriver(sched, read.ops(sched))
        read.req.extend_range = Range(0, 8192)
        sched.chunked_req = read.req
        batch = Batch([read.req], extend=True, chunked_req=read.req)
        kind, why = d.eligible(batch)
        assert (kind == "side") is want and ("rounds ahead" in why) is not want, (kind, why)
        assert d.try_launch(batch) is want
        t_end = time.monotonic() + 5
        while want and d.poll() is None:
            assert time.monotonic() < t_end
            d.idle()


def test_side_ready_predicate_is_registered_and_recorded_at_the_decode_capture(caplog):
    from contextlib import nullcontext

    assert P._SIDE_READY[0] is P.side_path_ready
    ok, why = P.side_ready()
    # stage 1 without a constructed lane: the decode capture keeps the whole card (formhp_lane.ready() names why)
    assert not ok and ("no second protocol lane" in why or "lane not ready: no host lanes" in why)
    assert P._CAPTURE_READY[0] is None  # asked outside a decode capture: nothing recorded
    P.register_side_adapters(lane_ready=lambda: (True, "t"), side_context=lambda: nullcontext(),
                             side_prefill_backend=lambda mr: nullcontext())
    with caplog.at_level(logging.INFO, logger=LOGGER):
        with P.decode_capture_scope():
            assert P.side_ready() == (True, "lane + side-thread context + prefill backend")
            P.register_side_adapters(lane_ready=lambda: (False, "later"))
            P.side_ready()  # the first answer inside the capture is the one kept
    assert P._CAPTURE_READY[0] == (True, "lane + side-thread context + prefill backend")
    assert any("side path at the decode capture: ready=True" in m for m in caplog.messages)


def test_side_launch_names_a_capture_outside_the_decode_partition(caplog):
    _ready_adapters()
    P._CAPTURE_READY[0] = (False, "no second protocol lane (x)")
    with caplog.at_level(logging.INFO, logger=LOGGER):
        run_loop(total=3 * 8192, width=8192, n_seats=1)
    assert sum("captured on the whole card" in m for m in caplog.messages) == 1


def test_thread_b_takes_the_prefill_partition_else_its_own_stream(monkeypatch):
    made = []

    class FakeStream:
        def __init__(self, priority=0):
            made.append(priority)

    monkeypatch.setattr(torch.cuda, "Stream", FakeStream)
    monkeypatch.setattr(P, "prefill_side_stream", lambda: "P-partition")
    own = [None]
    assert P.side_stream_for(own) == "P-partition" and made == []
    monkeypatch.setattr(P, "prefill_side_stream", lambda: None)
    s1 = P.side_stream_for(own)
    assert isinstance(s1, FakeStream) and made == [0] and P.side_stream_for(own) is s1  # default priority, built once

