# SPDX-License-Identifier: Apache-2.0
"""formhp-runwake-1109 (plan entkopplung-stand-7xb2-1109.md section 4 P3): the RUN's
scheduler thread is woken by EVENTS instead of the 2 ms tick of §36.

End to end (the REAL ``Scheduler.event_loop_overlap`` on a stub scheduler, the real engine library on a simulated card, the real ring / RunDriver / gate, the real
``formhp_runwake`` poller):
  (a) iterations per consumed round <= 2 (the tick ran ~17), no wake through the safety timeout under load;
  (b) a request arriving in the middle of a round gap is seen within ~2 ms (the intake socket is in the poller);
  (c) a pause the engine reached is served at once -- the rounds in flight at the pause publish while the engine waits there (its pause loop writes the wake fd);
  (d) the safety timeout fires without load, is counted and makes no clock.
Native (formhp_round_loop.cpp): the lag spin's F_WAKE write, the pause's ``at`` + publish watch, the RUN end's result; the ABI words; the wake counters.
Doorbell (TP ranks): a rank that woke for something only it saw rings the others; a bell from a foreign thread wakes; a socket that never gives up is masked.
Mutants (each is RED against the detector, a real defect fails the same way): the tick back (a), the intake socket missing in the poller (b), the engine without its
pause watch / without the publish write (C++ rebuilt with the line removed), no ring to the peers, no bell in request_safe_point."""

from __future__ import annotations

import ctypes
import inspect
import logging
import os
import shutil
import subprocess
import threading
import time
import types

import pytest

torch = pytest.importorskip("torch")
zmq = pytest.importorskip("zmq")

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import feature_effect_lines as fel  # noqa: E402
from flliper.srt import formhp_runwake as rw_mod  # noqa: E402
from flliper.srt.speculative import formhp_round_loop as rl  # noqa: E402
from flliper.srt.speculative import formhp_round_run as rr  # noqa: E402
from flliper.srt.speculative import formhp_round_run_sched as rs  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=120, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001 -- bare checkout
    pass

V = 997
ROWS, BLOCK = 2, 8
U64 = ctypes.c_uint64


def round_fn(last, length, rows=ROWS, block=BLOCK):
    toks, commit, bonus, nl, nlen = [], [], [], [], []
    for r in range(rows):
        h = (last[r] * 1103515245 + length[r] * 12345 + r * 7 + 11) % (1 << 31)
        c = 1 + h % block
        t = [(h // 3 + 31 * j) % V for j in range(block)]
        toks.extend(t)
        commit.append(c)
        bonus.append(t[c - 1])
        nl.append(t[c - 1])
        nlen.append(length[r] + c)
    return toks, commit, bonus, nl, nlen


@pytest.fixture(scope="module")
def L():
    return rl.lib()


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_RUN", "1")
    rr.reset_for_tests()
    rs.reset_for_tests()
    rw_mod.reset_for_tests()
    try:   # the process's engine wake fd is shared by every engine of the run: an earlier test's undrained writes are not this test's events
        while True:
            os.eventfd_read(rw_mod.engine_fd())
    except (BlockingIOError, OSError):
        pass
    yield
    rr.reset_for_tests()
    rs.reset_for_tests()
    rw_mod.reset_for_tests()


# ---------------------------------------------------------------------------------------------------------------------------------
# the harness: a simulated card + the real engine + the real scheduler loop (as test_formhp_cxxrun_s2s3_1105)
# ---------------------------------------------------------------------------------------------------------------------------------
class Card:
    def __init__(self, L, gpu_s=0.0):
        from flliper.srt.speculative import formhp_cxx_tail as ct

        self.ring = ct.ResultRing(block=BLOCK, ring=8, backend="mmap")
        self.drv = rl.HostSimDriver()
        self.eng = rl.Engine(self.drv, ring=8, L=L, spin_timeout_ns=int(10e9))
        self.last = torch.tensor([5, 9], dtype=torch.int64)
        self.length = torch.tensor([100, 200], dtype=torch.int64)
        self.out = torch.zeros(ROWS * BLOCK, dtype=torch.int64)
        self.commit = torch.zeros(ROWS, dtype=torch.int32)
        self.bonus = torch.zeros(ROWS, dtype=torch.int32)
        self.nsl = torch.zeros(ROWS, dtype=torch.int64)
        self.gpu_s = gpu_s
        self.stamps = []
        ex = self.drv.register(self._round)
        self.tail = [rl.Op(rl.OP_GRAPH, a=ex, name="round")] + self.ring.ops(self.out, self.commit, self.bonus, self.nsl, ROWS)
        self.body = list(self.tail)
        cmd = rl.Program(keep=[self])
        for op in self.tail:
            cmd.add(op)
        self.eng.set_program(1, cmd)

    def _round(self):
        t0 = time.perf_counter()
        if self.gpu_s:
            time.sleep(self.gpu_s)
        toks, commit, bonus, nl, nlen = round_fn(self.last.tolist(), self.length.tolist())
        self.out.copy_(torch.tensor(toks, dtype=torch.int64))
        self.commit.copy_(torch.tensor(commit, dtype=torch.int32))
        self.bonus.copy_(torch.tensor(bonus, dtype=torch.int32))
        self.last.copy_(torch.tensor(nl, dtype=torch.int64))
        self.length.copy_(torch.tensor(nlen, dtype=torch.int64))
        self.nsl.copy_(self.length)
        self.stamps.append((t0, time.perf_counter()))

    def close(self):
        self.eng.close()
        self.ring.close()


class FMode:
    name = "DECODE"

    def is_decode(self):
        return True

    def is_extend(self):
        return False

    def is_idle(self):
        return False


class Req:
    def __init__(self, rid, max_tokens):
        self.rid, self.max_tokens, self.out = rid, max_tokens, []

    def finished(self):
        return len(self.out) >= self.max_tokens


class Batch:
    def __init__(self, reqs):
        self.reqs = reqs
        self.forward_mode = FMode()
        self.has_grammar = False
        self.return_logprob = False
        self.is_extend_in_batch = False

    def copy(self):
        return self

    def batch_size(self):
        return len(self.reqs)

    def __bool__(self):
        return True


class Worker:
    def __init__(self, card, L):
        self.card, self.L = card, L
        self.round = 3
        self.driver = rr.RunDriver(card.eng, card.ring, rows=ROWS, block=BLOCK, on_round=lambda o: None, L=L)
        self.driver.install(0, card.body)
        self.runs = []
        self.boundaries = {}      # paused round -> the monotonic time its boundary was served

    def cxxrun_offer(self, batch):
        return self.driver, 0, self.round, 10_000

    def cxxrun_result(self, batch, out):
        return types.SimpleNamespace(round=out.round, tokens=out.tokens.tolist(), commit=out.commit.tolist(), run=True)

    def cxxrun_end(self, batch, end):
        self.round = end.next_round
        self.runs.append(end)

    def cxxrun_boundary(self, batch, p):
        self.boundaries[int(p)] = time.monotonic()

    def run_round(self):
        r = self.round
        self.round += 1
        res = self.card.eng.run_command(1, r)
        assert res.status == rl.DONE
        return types.SimpleNamespace(round=r, run=False)


class StubScheduler:
    def __init__(self, worker, max_tokens, pull=None):
        self.model_worker = worker
        self.gracefully_exit = False
        self._engine_paused = False
        self._formhp_solo = False
        self.enable_unified_memory = False
        self.idle_sleeper = None
        self._pending_spill_batch = None
        self.last_batch = None
        self.running_batch = None
        self.is_generation = True
        self.waiting_queue = []
        self.reqs = [Req(0, max_tokens), Req(1, max_tokens)]
        self.batch = Batch(self.reqs)
        self.iters = 0
        self.processed = []
        self.pull = pull
        self.seen = []   # (t_sent, t_seen) of every request taken from the intake socket
        self.cpu = [None, 0.0]   # the loop thread's CPU time at its first / last iteration (CLOCK_THREAD_CPUTIME_ID)
        self.request_receiver = types.SimpleNamespace(recv_requests=self._recv, recv_from_tokenizer=pull, recv_from_rpc=None)

    def _idle_quiet_skip(self, recv):      # qwen-1224: the loop asks this since formhp-z4d-1114; without it every test over the loop ended there and proved nothing. Without an idle sleeper the real one skips nothing
        from flliper.srt.managers.scheduler import Scheduler

        return Scheduler._idle_quiet_skip(self, recv)

    def _recv(self):
        self.iters += 1
        t = time.thread_time()
        if self.cpu[0] is None:
            self.cpu[0] = t
        self.cpu[1] = t
        out = []
        if self.pull is not None:
            while True:
                try:
                    m = self.pull.recv(zmq.NOBLOCK)
                except zmq.ZMQError:
                    break
                self.seen.append((float(m.decode()), time.monotonic()))
                out.append("req")
        return out

    def process_input_requests(self, recv):
        self.waiting_queue.extend(recv)

    def _pdflip_d_ext_commit(self):
        pass

    def _dual_group_lane_tick(self):
        pass

    def _pdflip_d_ext_poll(self):
        pass

    def _pdflip_d_ext_resolve(self, batch):
        pass

    def _apply_war_barrier(self):
        pass

    def _pdflip_post_wake_pass_log(self, batch):
        pass

    def is_disable_overlap_for_batch(self, batch, last_batch=None):
        return False

    def get_next_batch_to_run(self, running_batch=None, last_batch=None):
        if self.waiting_queue:
            self.waiting_queue.clear()
        b = None if any(r.finished() for r in self.reqs) else self.batch
        return types.SimpleNamespace(running_batch=b, batch_to_run=b)

    def run_batch(self, batch):
        return self.model_worker.run_round()

    def process_batch_result(self, batch, result):
        card = self.model_worker.card
        if not result.run:
            ok, _ = rl.wait_u64(card.ring.seq_host(result.round), result.round + 1, timeout_s=10.0)
            assert ok
            toks = card.ring.tokens(result.round, ROWS).tolist()
            commit = card.ring.commit(result.round, ROWS).tolist()
        else:
            toks, commit = result.tokens, result.commit
        for i, req in enumerate(batch.reqs):
            if req.finished():
                continue
            req.out.extend(toks[i * BLOCK: i * BLOCK + commit[i]][: req.max_tokens - len(req.out)])
        self.processed.append((result.round, result.run))

    def launch_batch_sample_if_needed(self, batch_result, batch):
        pass

    def on_idle(self):
        self.gracefully_exit = True

    def _dispatch_concurrent_spill(self, b):
        pass


def _loop(L, gpu_s, max_tokens, bg=None, pull=None, lib=None, prep=None):
    """Run the real event loop to the end; ``bg(s, w, card)`` is a background thread body started with it (time-driven stimuli); ``prep(s, w, card)`` runs before."""
    from flliper.srt.managers.scheduler import Scheduler

    card = Card(lib or L, gpu_s=gpu_s)
    w = Worker(card, lib or L)
    s = StubScheduler(w, max_tokens, pull=pull)
    if prep is not None:
        prep(s, w, card)
    th = threading.Thread(target=Scheduler.event_loop_overlap, args=(s,), daemon=True)
    th.start()
    bt = None
    if bg is not None:
        bt = threading.Thread(target=bg, args=(s, w, card), daemon=True)
        bt.start()
    th.join(90.0)
    alive = th.is_alive()
    s.gracefully_exit = True
    if bt is not None:
        bt.join(5.0)
    if alive:
        th.join(5.0)
    card.close()
    assert not alive, "event_loop_overlap did not finish"
    return s, w, card


def _iters_per_round(L, **kw):
    s, w, card = _loop(L, 0.02, 160, **kw)
    st = s.__dict__["_cxxrun"]
    assert st.rounds >= 20, f"too few RUN rounds ({st.rounds}) to rate"
    st.cpu_ms_per_round = (s.cpu[1] - s.cpu[0]) * 1e3 / st.rounds   # the loop thread's own CPU per consumed round (the stub's round work is ~0: the loop's overhead)
    return st.iters / st.rounds, st, s


# ---------------------------------------------------------------------------------------------------------------------------------
# (a) iterations per round
# ---------------------------------------------------------------------------------------------------------------------------------
def test_a_the_run_loop_takes_at_most_two_iterations_per_round_and_no_wake_comes_through_the_timeout(L):
    ipr, st, s = _iters_per_round(L)
    rw = rw_mod.get()
    print("RUNWAKE-IPR", round(ipr, 2), "loop_cpu_ms_per_round", round(st.cpu_ms_per_round, 3), rw.line())
    assert st.cpu_ms_per_round < 2.0, f"the loop thread's own CPU {st.cpu_ms_per_round:.2f} ms per round (stub work ~0; real work adds the consume)"
    assert ipr <= 2.0, f"{ipr:.2f} scheduler iterations per consumed round (the 2 ms tick ran ~17)"
    assert rw.c["timeout"] == 0, f"wakes_by_timeout={rw.c['timeout']}: an event nobody wrote"
    assert rw.c["pub"] >= st.rounds - 3, "the engine wrote its wake fd for (almost) every round"
    assert st.idle_waits >= st.rounds - 3 and st.idle_nowake == 0
    # the card is not slowed down by the scheduler's sleeping: ~20 ms per round
    assert any(r.finished() for r in s.reqs)


def _tick_wait(self, timeout_s=None, **kw):
    """MUTANT m1: the tick is back -- a 2 ms sleep per idle iteration, whatever the engine writes."""
    time.sleep(0.002)
    return ()


def test_m1_the_tick_back_is_red_in_the_iterations_test(L, monkeypatch):
    monkeypatch.setattr(rw_mod.RunWake, "wait", _tick_wait)
    ipr, st, _ = _iters_per_round(L)
    print("RUNWAKE-IPR-MUTANT-TICK", round(ipr, 2), "loop_cpu_ms_per_round", round(st.cpu_ms_per_round, 3))
    assert ipr > 2.0, "the 2 ms tick must read RED in the iterations test (a)"


# ---------------------------------------------------------------------------------------------------------------------------------
# (b) an arrival in the middle of the gap
# ---------------------------------------------------------------------------------------------------------------------------------
def _arrival_run(L, n=8, interval=0.113):
    ctx = zmq.Context.instance()
    pull = ctx.socket(zmq.PULL)
    push = ctx.socket(zmq.PUSH)
    ep = f"inproc://runwake-{time.monotonic_ns()}"
    pull.bind(ep)
    push.connect(ep)

    def bg(s, w, card):
        time.sleep(0.2)
        for _ in range(n):
            time.sleep(interval)
            push.send(str(time.monotonic()).encode())

    try:
        return _loop_arrivals(L, bg, pull, n, interval)
    finally:
        pull.close(0)
        push.close(0)


def _loop_arrivals(L, bg, pull, n, interval):
    from flliper.srt.managers.scheduler import Scheduler

    card = Card(L, gpu_s=0.04)       # a 40 ms round: an arrival lands in the gap, the next round event is up to 40 ms away
    w = Worker(card, L)
    s = StubScheduler(w, 100000, pull=pull)
    th = threading.Thread(target=Scheduler.event_loop_overlap, args=(s,), daemon=True)
    th.start()
    bt = threading.Thread(target=bg, args=(s, w, card), daemon=True)
    bt.start()
    bt.join(60.0)
    time.sleep(0.15)
    s.gracefully_exit = True
    for r in s.reqs:
        r.max_tokens = 0          # every request finished: the loop ends at the next batch decision
    th.join(30.0)
    alive = th.is_alive()
    card.close()
    assert not alive, "event_loop_overlap did not finish"
    return s, w, card


def _arrival_latencies_ms(L, monkeypatch=None):
    out = _arrival_run(L)
    s = out[0]
    return sorted((seen - sent) * 1e3 for sent, seen in s.seen)


def test_b_an_arrival_in_the_gap_is_seen_within_two_ms(L):
    p50 = None
    for attempt in range(3):        # wall-clock measurement on a shared box: repeated, the bound stays
        lat = _arrival_latencies_ms(L)
        p50 = lat[len(lat) // 2]
        print("RUNWAKE-ARRIVAL-MS", attempt, [round(x, 2) for x in lat])
        if len(lat) >= 6 and p50 <= 2.0:
            break
    assert len(lat) >= 6, f"only {len(lat)} arrivals seen"
    assert p50 <= 2.0, f"arrival-to-seen p50 {p50:.2f} ms (the intake socket must be in the poller)"
    assert max(lat) < 15.0, lat


def test_m3_the_intake_socket_missing_in_the_poller_is_red_in_the_arrival_test(L, monkeypatch):
    monkeypatch.setattr(rw_mod.RunWake, "_intake_sockets", staticmethod(lambda sched: []))
    lat = _arrival_latencies_ms(L)
    p50 = lat[len(lat) // 2] if lat else 1e9
    print("RUNWAKE-ARRIVAL-MS-MUTANT", [round(x, 2) for x in lat])
    assert p50 > 2.0, "without the socket in the poller an arrival waits for the next round event: RED"


# ---------------------------------------------------------------------------------------------------------------------------------
# (c) a reached pause is served at once
# ---------------------------------------------------------------------------------------------------------------------------------
def _pause_run(L, lib=None, n=5, mutate_driver=None):
    """n pauses, asked from a background thread in the middle of the RUN; returns (latencies ms: boundary served - the paused round's predecessor published, wake counters)."""
    lat = []

    def prep(s, w, card):
        if mutate_driver is not None:
            mutate_driver(w.driver)

    def bg(s, w, card):
        asked = 0
        while asked < n and not s.gracefully_exit:
            time.sleep(0.19)
            d = w.driver
            if d.running is None or d.pause.at or d.pause.req:
                continue
            if d.request_pause() is not None:
                asked += 1
        time.sleep(0.4)
        for r in s.reqs:
            r.max_tokens = 0

    s, w, card = _loop(L, 0.02, 100000, bg=bg, lib=lib, prep=prep)
    for p, t_served in sorted(w.boundaries.items()):
        k = p - 1 - 3                    # the card's stamp of round p - 1 (rounds 0..2 are not simulated: round r = stamps[r - 3])
        if 0 <= k < len(card.stamps):
            lat.append((t_served - (card.stamps[k][1] + time.monotonic() - time.perf_counter())) * 1e3)
    return lat, rw_mod.get().c, w


def test_c_a_reached_pause_is_served_at_once_the_in_flight_rounds_wake_the_loop(L):
    for attempt in range(3):
        lat, c, w = _pause_run(L)
        lat = sorted(lat)
        print("RUNWAKE-PAUSE-MS", attempt, [round(x, 2) for x in lat], dict(c))
        if len(lat) >= 3 and lat[len(lat) // 2] <= 3.0 and c["timeout"] == 0:
            break
    assert len(lat) >= 3, f"only {len(lat)} pauses served"
    assert lat[len(lat) // 2] <= 3.0, f"pause served p50 {lat[len(lat) // 2]:.2f} ms after the last round before it published"
    assert max(lat) < 20.0, lat
    assert c["timeout"] == 0 and c["pause"] >= len(lat), c


def test_m2_a_pause_without_its_wake_fd_is_red_in_the_pause_test(L):
    """MUTANT m2 (input form): the pause op does not write the wake fd (pause.wake_fd1 = 0) -- the rounds in flight at the pause publish unseen, the loop sleeps
    until the safety timeout."""
    def kill(drv):
        drv.pause.wake_fd1 = 0

    lat, c, _ = _pause_run(L, n=3, mutate_driver=kill)
    print("RUNWAKE-PAUSE-MS-MUTANT", [round(x, 1) for x in sorted(lat)], dict(c))
    assert (lat and max(lat) > 100.0) or c["timeout"] > 0, "a pause without a wake must wait for the safety timeout: RED"


# ---------------------------------------------------------------------------------------------------------------------------------
# native mutants: the same detectors against a rebuilt library with the line removed
# ---------------------------------------------------------------------------------------------------------------------------------
def _mutant_lib(tmp_path, old, new=""):
    d = rl._csrc_dir()
    for f in ("formhp_round_loop.cpp", "formhp_round_loop.h", "formhp_statuspage.h"):
        shutil.copy(os.path.join(d, f), tmp_path / f)
    src = (tmp_path / "formhp_round_loop.cpp").read_text()
    assert old in src, "the mutation anchor is gone from the C++ source"
    (tmp_path / "formhp_round_loop.cpp").write_text(src.replace(old, new, 1))
    so = tmp_path / "libmut.so"
    cxx = os.environ.get("CXX") or shutil.which("g++")
    if cxx is None:
        pytest.skip("no g++")
    r = subprocess.run([cxx, "-std=c++17", "-O2", "-pthread", "-fPIC", "-shared", str(tmp_path / "formhp_round_loop.cpp"), "-o", str(so)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    return rl.lib(str(so))


def _engine_wakes_per_round(lib):
    """A RUN of the simulated card: the engine's stats words ``wakes`` against the rounds it issued."""
    card = Card(lib, gpu_s=0.002)
    try:
        drv = rr.RunDriver(card.eng, card.ring, rows=ROWS, block=BLOCK, on_round=lambda o: None, L=lib)
        drv.install(0, card.body)
        assert drv.start(0, 3, grant=40, hold_prev=0)
        end = drv.finish(timeout_s=20.0)
        assert end.error is None
        st = card.eng.stats()
        return st["wakes"], end.rounds, st["wake_fail"]
    finally:
        card.close()


def test_the_engine_writes_the_wake_fd_for_every_round_and_the_end(L):
    wakes, rounds, fail = _engine_wakes_per_round(L)
    assert rounds >= 30 and fail == 0
    assert wakes >= rounds + 1, f"wakes={wakes} for {rounds} rounds (+ the RUN's end)"
    # the fd carries the kinds as bit fields: a RUN that ended wrote WAKE_END
    efd = rw_mod.engine_fd()
    v = 0
    try:
        while True:
            v += int(os.eventfd_read(efd))
    except (BlockingIOError, OSError):
        pass
    assert v & rl.WAKE_FIELD >= 0 and (v >> 48) >= 1


def test_m4_an_engine_without_its_publish_write_is_red(L, tmp_path):
    """MUTANT m4: the lag spin's F_WAKE write is removed from the C++ -- the engine tells nobody a round is published."""
    lib = _mutant_lib(tmp_path, "if (rc == 0 && (op.flags & FORMHP_RL_F_WAKE)) wake(FORMHP_RL_WAKE_PUB);")
    wakes, rounds, _ = _engine_wakes_per_round(lib)
    assert rounds >= 30
    assert not (wakes >= rounds + 1), "an engine that never writes the publish must fail the wake count: RED"


def _call_pause(lib, p, rnd):
    """formhp_rl_host_pause(args, user, round) with its real C types (an int pointer would be cut to 32 bits)."""
    fn = lib.formhp_rl_host_pause
    fn.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64]
    fn.restype = ctypes.c_int
    return fn(ctypes.c_void_p(ctypes.addressof(p)), 0, rnd)


def _pause_world(L, lib_wake=True):
    efd = os.eventfd(0, os.EFD_NONBLOCK | os.EFD_CLOEXEC)
    ring = (U64 * 16)()               # 8 slots of 2 words: word 0 = the slot's seq (round + 1)
    consumed = U64(3)
    p = rl.PauseC()
    p.req, p.timeout_ns = 5, int(5e9)
    if lib_wake:
        p.wake_fd1 = efd + 1
        p.ring_host, p.slot_bytes, p.ring_n, p.consumed = ctypes.addressof(ring), 16, 8, ctypes.addressof(consumed)
    return efd, ring, consumed, p


def _drain(efd):
    v = 0
    try:
        while True:
            v += int(os.eventfd_read(efd))
    except (BlockingIOError, OSError):
        pass
    return v


def _pause_watch(L):
    """The pause of round 5 with rounds 3 and 4 in flight: the engine writes WAKE_PAUSE at ``at`` and WAKE_PUB for each round published while it waits; the reader
    consumes them and resumes. Returns (pause bits, publish bits, thread result)."""
    efd, ring, consumed, p = _pause_world(L)
    res = []
    th = threading.Thread(target=lambda: res.append(_call_pause(L, p, 5)), daemon=True)
    th.start()
    try:
        deadline = time.monotonic() + 3.0
        v = 0
        while not (v >> 24) & rl.WAKE_FIELD and time.monotonic() < deadline:
            time.sleep(0.001)
            v += _drain(efd)
        assert p.at == 6
        pause_bits = (v >> 24) & rl.WAKE_FIELD
        pub = v & rl.WAKE_FIELD
        for r in (3, 4):                           # the card publishes round 3, then 4 -- while the engine waits at its pause
            ring[r % 8 * 2] = r + 1
            deadline = time.monotonic() + 3.0
            got = 0
            while not got and time.monotonic() < deadline:
                time.sleep(0.001)
                got = _drain(efd) & rl.WAKE_FIELD
            pub += got
            consumed.value = r + 1                 # the reader consumed it
        p.resume = 6
        th.join(5.0)
        return pause_bits, pub, res
    finally:
        p.resume = 6
        th.join(5.0)
        os.close(efd)


def test_the_pause_writes_at_and_watches_the_rounds_published_while_it_waits(L):
    pause_bits, pub, res = _pause_watch(L)
    assert res == [0] and pause_bits == 1, (pause_bits, res)
    assert pub == 2, f"the two rounds in flight at the pause must each be signalled (got {pub})"


def test_m5_a_pause_without_its_publish_watch_is_red(L, tmp_path):
    """MUTANT m5: the watch inside the pause's wait loop is removed from the C++ (the ``at`` write stays) -- the rounds in flight publish unseen."""
    lib = _mutant_lib(tmp_path, "if (watch) {", "if (false) {")
    efd, ring, consumed, p = _pause_world(lib)
    out = []
    th = threading.Thread(target=lambda: out.append(_call_pause(lib, p, 5)), daemon=True)
    th.start()
    try:
        time.sleep(0.05)
        _drain(efd)
        ring[3 % 8 * 2] = 4
        time.sleep(0.1)
        got = _drain(efd) & rl.WAKE_FIELD
    finally:
        p.resume = 6
        th.join(5.0)
        os.close(efd)
    assert got == 0, "the mutant must not signal a publish (that is the lost wake the watch fixes): the detector (publish count 2) is RED"


def test_the_abi_words_the_wake_stats_and_the_pause_layout(L):
    assert rl.lib() is L
    buf = (U64 * 13)()
    assert L.formhp_rl_wake_abi(buf, 13) == 13 and tuple(buf) == rl.wake_abi_expected()
    assert ctypes.sizeof(rl.PauseC) == buf[0] and rl.STATS[-3:] == ("switches", "wakes", "wake_fail")
    assert (rl.WAKE_PUB, rl.WAKE_PAUSE, rl.WAKE_END) == (1, 1 << 24, 1 << 48)
    p = rl.PauseC()
    assert p.wake_fd1 == 0, "a zeroed pause struct writes into no fd (fd + 1 = 0 = none)"


# ---------------------------------------------------------------------------------------------------------------------------------
# (d) the safety timeout: a net, counted, no clock
# ---------------------------------------------------------------------------------------------------------------------------------
def test_d_the_safety_timeout_fires_once_without_load_counts_and_makes_no_clock(caplog):
    caplog.set_level(logging.WARNING)
    rw = rw_mod.RunWake(safety_s=0.1)
    assert rw.attach(sockets=[], group=None)
    t0 = time.monotonic()
    r = rw.wait()
    dt = time.monotonic() - t0
    assert r == ("timeout",) and 0.09 <= dt < 0.5 and rw.c["timeout"] == 1
    # no further wake without an event: nothing woke the thread in the time a second timeout would have needed to pass in a series
    assert rw.c["wakes"] == 0
    assert any("FINDING wake_by_timeout n=1" in m for m in caplog.messages)
    assert "wakes_by_timeout=1" in rw.line()


def test_the_default_safety_timeout_is_long_and_never_a_tick():
    assert rw_mod.SAFETY_S >= 0.1, "a net of >= 100 ms (acceptance), never a 2 ms clock"


def test_a_raising_poll_is_counted_and_never_a_hot_loop(caplog):
    caplog.set_level(logging.WARNING)
    rw = rw_mod.RunWake(safety_s=0.05)
    assert rw.attach(sockets=[], group=None)

    class _Boom:
        def poll(self, ms):
            raise RuntimeError("poll broke")

    rw.poller = _Boom()
    assert rw.wait() == () and rw.c["errors"] == 1
    assert any("poller.poll raised" in m for m in caplog.messages)


# ---------------------------------------------------------------------------------------------------------------------------------
# the bell, the doorbell, the socket mask
# ---------------------------------------------------------------------------------------------------------------------------------
def test_a_bell_from_a_foreign_thread_wakes_the_poller_and_is_named():
    rw = rw_mod.get()
    assert rw.attach(sockets=[], group=None)
    rw.safety_s = 2.0
    threading.Timer(0.03, lambda: rw_mod.bell("handback")).start()
    t0 = time.monotonic()
    r = rw.wait()
    assert r == ("bell:handback",) and time.monotonic() - t0 < 0.5
    assert rw.bell_by == {"handback": 1} and rw.c["timeout"] == 0
    rw_mod.bell("x")   # a bell is a no-op for an unarmed process too (never raises)
    rw_mod.reset_for_tests()
    rw_mod.bell("y")


def test_m6_request_safe_point_rings_the_bell_the_loop_needs():
    """The KV-elastic hand-back's safe point is flagged by FOREIGN threads (map thread, fill thread, side thread) and acted on by the RUN loop; without the bell the
    flag waits for the next round event. MUTANT m6 = the bell call removed from the source -> RED here."""
    from flliper.srt import formhp_kv_elastic as ke

    src = inspect.getsource(ke.HostKvElastic.request_safe_point)
    assert "_rw.bell(\"handback\")" in src and src.index("self._sp_wanted = str(why)") < src.index("_rw.bell(\"handback\")")
    # functional: the bell reaches an armed RunWake
    rw = rw_mod.get()
    rw.attach(sockets=[], group=None)
    ex = types.SimpleNamespace(counters={}, return_open=lambda: True, _mapup_commit_ready=lambda m: True)
    ke.HostKvElastic.request_safe_point(ex, "side result")
    assert getattr(ex, "_sp_wanted", None) == "side result"
    assert rw.wait(0.5) == ("bell:handback",) and rw.bell_by.get("handback") == 1


def _pair(key="t1", rings=True):
    a, b = rw_mod.RunWake(safety_s=0.3), rw_mod.RunWake(safety_s=0.3)
    ctx = zmq.Context.instance()
    pull = ctx.socket(zmq.PULL)
    push = ctx.socket(zmq.PUSH)
    ep = f"inproc://door-{time.monotonic_ns()}"
    pull.bind(ep)
    push.connect(ep)
    gk = f"test-{os.getpid()}-{time.monotonic_ns()}"
    assert a.attach(sockets=[pull], group=(gk, [0, 1], 0))
    assert b.attach(sockets=[], group=(gk, [0, 1], 1))
    if not rings:
        a.ring_peers = lambda: 0       # MUTANT m7: no ring to the peers
    return a, b, pull, push


def test_the_rank_that_woke_for_an_arrival_rings_the_others_doorbell():
    a, b, pull, push = _pair()
    try:
        out = []
        th = threading.Thread(target=lambda: out.append((b.wait(), time.monotonic())), daemon=True)
        th.start()
        time.sleep(0.05)
        t0 = time.monotonic()
        push.send(b"x")
        ra = a.wait()
        th.join(2.0)
        assert ra == ("arrival",) and out and out[0][0] == ("door",)
        assert out[0][1] - t0 < 0.05, "the peer left its wait through the doorbell, not through its timeout"
        assert a.c["rings"] == 1 and b.c["door"] == 1 and b.c["timeout"] == 0
        # a doorbell wake rings nobody back (no ping-pong)
        assert b.c["rings"] == 0
    finally:
        a.close()
        b.close()
        pull.close(0)
        push.close(0)


def test_m7_without_the_ring_the_peer_is_red():
    a, b, pull, push = _pair(rings=False)
    try:
        out = []
        th = threading.Thread(target=lambda: out.append(b.wait()), daemon=True)
        th.start()
        time.sleep(0.05)
        push.send(b"x")
        a.wait()
        th.join(2.0)
        assert out == [("timeout",)], "without the ring a peer only leaves its wait through the safety timeout: RED"
    finally:
        a.close()
        b.close()
        pull.close(0)
        push.close(0)


def test_a_pure_round_publish_wake_rings_nobody_a_pause_and_an_end_do():
    a, b, pull, push = _pair()
    try:
        os.eventfd_write(a.engine_fd, rl.WAKE_PUB)
        assert a.wait() == ("pub",) and a.c["rings"] == 0
        os.eventfd_write(a.engine_fd, rl.WAKE_PAUSE)
        assert a.wait() == ("pause",) and a.c["rings"] == 1
        os.eventfd_write(a.engine_fd, rl.WAKE_END)
        assert a.wait() == ("end",) and a.c["rings"] == 2
        os.eventfd_write(a.engine_fd, rl.WAKE_PUB * 3 + rl.WAKE_PAUSE)     # the kinds are bit fields: three publishes + a pause in one drain
        assert set(a.wait()) == {"pub", "pause"} and a.c["pub"] == 4 and a.c["pause"] == 2
    finally:
        a.close()
        b.close()
        pull.close(0)
        push.close(0)


def test_an_intake_socket_that_never_gives_up_is_masked_not_a_hot_loop(caplog):
    caplog.set_level(logging.WARNING)
    ctx = zmq.Context.instance()
    pull, push = ctx.socket(zmq.PULL), ctx.socket(zmq.PUSH)
    ep = f"inproc://mask-{time.monotonic_ns()}"
    pull.bind(ep)
    push.connect(ep)
    rw = rw_mod.RunWake(safety_s=0.05)
    assert rw.attach(sockets=[pull], group=None)
    push.send(b"never read")           # the armed-flip intake rule leaves it in the socket
    time.sleep(0.02)
    seen = [rw.wait() for _ in range(rw_mod.SOCK_STREAK_MAX)]
    assert all(r == ("arrival",) for r in seen) and rw.c["sock_masked"] == 1
    assert rw.wait() == ("timeout",), "masked: the socket no longer wakes the poller"
    assert any("sock" in m and "poll set" in m for m in caplog.messages)
    pull.close(0)
    push.close(0)


# ---------------------------------------------------------------------------------------------------------------------------------
# prebuild (JIT-BUILD = 0) + the effect line
# ---------------------------------------------------------------------------------------------------------------------------------
def test_the_image_prebuild_is_found_at_boot_and_nothing_is_compiled(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.WARNING)
    so = rl.prebuild(str(tmp_path))
    assert os.path.exists(so) and os.path.basename(so).startswith("libformhp_round_loop_")
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setenv("FLLIPER_FORMHP_DOOR_LIB_DIR", str(cache))
    monkeypatch.setenv("FLLIPER_FORMHP_PREBUILT_DIR", str(tmp_path))

    def boom(*a, **k):
        raise AssertionError("g++ ran although the image's prebuild is in place (JIT-BUILD must be 0)")

    monkeypatch.setattr(rl.subprocess, "run", boom)
    assert rl.build_library() == so
    assert not [m for m in caplog.messages if "JIT-BUILD" in m]


def test_a_missing_prebuild_is_a_named_jit_build_at_boot(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.WARNING)
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setenv("FLLIPER_FORMHP_DOOR_LIB_DIR", str(cache))
    monkeypatch.setenv("FLLIPER_FORMHP_PREBUILT_DIR", str(tmp_path / "empty"))
    monkeypatch.setattr(rl.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("stop before g++")))
    with pytest.raises(RuntimeError):
        rl.build_library()
    assert any("JIT-BUILD start module=formhp_round_loop" in m for m in caplog.messages)


def test_the_effect_line_verdicts():
    def line():
        ls = [x for x in fe.tick(now=fe._clock() + 10_000.0) if "name=runwake " in x]
        assert len(ls) == 1, ls
        return ls[0]

    ok = {"iters_per_round": 1.1, "rounds": 900.0, "wakes_per_min": 1300.0, "wakes_by_timeout": 0.0}
    fe.reset_for_tests()
    fel.runwake(ok)
    ln = line()
    assert "verdict=OK" in ln and "wakes_by_timeout=0" in ln, ln
    fe.reset_for_tests()
    fel.runwake(dict(ok, wakes_by_timeout=2.0))
    ln = line()
    assert "verdict=HARM" in ln and "safety_timeout" in ln, ln
    fe.reset_for_tests()
    fel.runwake(dict(ok, iters_per_round=17.0))
    assert "verdict=IMPL_GAP" in line()
    fe.reset_for_tests()
    fel.runwake({"iters_per_round": 0.0, "rounds": 0.0})
    assert "verdict=MEASURED" in line()
    fe.reset_for_tests()


def test_the_window_figures_are_deltas_not_boot_totals():
    rw = rw_mod.RunWake()
    rw.c["wakes"], rw.c["timeout"] = 100, 1
    rw.note_sched(300, 200)
    e1 = rw.effect(now=rw.t0 + 60.0)
    assert e1["wakes_by_timeout"] == 1 and abs(e1["iters_per_round"] - 1.5) < 1e-9 and abs(e1["wakes_per_min"] - 100.0) < 1e-6
    rw.c["wakes"] += 30
    rw.note_sched(330, 220)
    e2 = rw.effect(now=rw.t0 + 120.0)
    assert e2["wakes_by_timeout"] == 0 and abs(e2["iters_per_round"] - 1.5) < 1e-9 and abs(e2["wakes_per_min"] - 30.0) < 1e-6


def test_the_old_tick_and_its_switch_are_gone_from_the_sources():
    assert not hasattr(rs, "idle_wait_s") and not hasattr(rs, "_IDLE_S") and not hasattr(rs, "IDLE_NAP_US")
    assert "FLLIPER_FORMHP_CXXRUN_IDLE_WAIT_MS" not in inspect.getsource(rs)
    src = inspect.getsource(rs._idle_wait)
    assert "wait_u64" not in src and "nap_us" not in src, "no seq-word nap loop in the idle wait"


# ---------------------------------------------------------------------------------------------------------------------------------
# review B1: the ENGINE rings the TP peers' doorbells itself (a rank whose Python thread blocks in the broadcast cannot)
# ---------------------------------------------------------------------------------------------------------------------------------
import socket as _socket  # noqa: E402


def _peer_socket(tag):
    s = _socket.socket(_socket.AF_UNIX, _socket.SOCK_DGRAM | _socket.SOCK_NONBLOCK)
    addr = b"\0rwtest-%d-%s" % (time.monotonic_ns(), tag.encode())
    s.bind(addr)
    return s, addr


def _door_to(addr):
    snd = _socket.socket(_socket.AF_UNIX, _socket.SOCK_DGRAM | _socket.SOCK_NONBLOCK)
    d = rw_mod.DoorC()
    ctypes.memmove(d.addr[0], addr, len(addr))
    d.len[0] = len(addr)
    d.fd = snd.fileno()
    d.n = 1
    return d, snd


def _count_datagrams(sock):
    n = 0
    try:
        while True:
            sock.recv(8)
            n += 1
    except (BlockingIOError, OSError):
        pass
    return n


def _pause_rings(lib):
    """The pause of round 5 with rounds 3, 4 in flight, a door to one peer: datagrams the peer got (at store + one per publish-watch step) and the door's own counter."""
    peer, addr = _peer_socket("p")
    d, snd = _door_to(addr)
    efd, ring, consumed, p = _pause_world(lib)
    p.door = ctypes.addressof(d)
    th = threading.Thread(target=lambda: _call_pause(lib, p, 5), daemon=True)
    th.start()
    try:
        deadline = time.monotonic() + 3.0
        while p.at != 6 and time.monotonic() < deadline:
            time.sleep(0.001)
        time.sleep(0.02)
        n_at = _count_datagrams(peer)
        got = 0
        for r in (3, 4):
            ring[r % 8 * 2] = r + 1
            deadline = time.monotonic() + 3.0
            k = 0
            while not k and time.monotonic() < deadline:
                time.sleep(0.001)
                k = _count_datagrams(peer)
            got += k
            consumed.value = r + 1
        p.resume = 6
        th.join(5.0)
        return n_at, got, int(d.sent), int(d.failed)
    finally:
        p.resume = 6
        th.join(5.0)
        os.close(efd)
        peer.close()
        snd.close()


def test_the_pause_rings_the_peers_itself_at_the_at_store_and_at_every_watch_step(L):
    assert _pause_rings(L) == (1, 2, 3, 0)


def test_m8_a_pause_that_does_not_ring_at_the_at_store_is_red(L, tmp_path):
    lib = _mutant_lib(tmp_path, "    door_ring(door);   // review B1: this rank's Python thread may be blocked in the TP broadcast -- the engine tells the other ranks itself\n")
    n_at, got, sent, failed = _pause_rings(lib)
    assert n_at == 0, "the mutant must not ring at the at store (the detector wants 1): RED"


def test_m9_a_pause_that_does_not_ring_at_the_watch_step_is_red(L, tmp_path):
    lib = _mutant_lib(tmp_path, "                door_ring(door);   // review B1: every round that publishes while this engine waits at its pause is an iteration all ranks must meet\n")
    n_at, got, sent, failed = _pause_rings(lib)
    assert n_at == 1 and got == 0, "no ring at a watch step (the detector wants 2): RED"


def _end_rings(lib):
    peer, addr = _peer_socket("e")
    d, snd = _door_to(addr)
    card = Card(lib, gpu_s=0.002)
    try:
        lib.formhp_rl_set_door(card.eng.h, ctypes.byref(d))
        drv = rr.RunDriver(card.eng, card.ring, rows=ROWS, block=BLOCK, on_round=lambda o: None, L=lib)
        drv.install(0, card.body)
        assert drv.start(0, 3, grant=10, hold_prev=0)
        end = drv.finish(timeout_s=20.0)
        assert end.error is None
        time.sleep(0.05)
        return _count_datagrams(peer), int(d.sent)
    finally:
        card.close()
        peer.close()
        snd.close()


def test_the_run_end_rings_the_peers_from_the_engine(L):
    n, sent = _end_rings(L)
    assert n == 1 and sent == 1


def test_m10_a_run_end_that_does_not_ring_is_red(L, tmp_path):
    lib = _mutant_lib(tmp_path, "door_ring((FormhpRlDoor*) (uintptr_t) door.load(std::memory_order_relaxed));")
    n, sent = _end_rings(lib)
    assert n == 0, "the mutant must not ring at the RUN's end (the detector wants 1): RED"


def test_python_rings_at_every_wake_while_its_own_engine_waits_at_a_pause_and_the_mutant_is_red(monkeypatch):
    """review B1.2: ``ring_extra`` (pub / timeout wakes too). MUTANT m11: ``RING_AT_PAUSE`` off -> the peer only leaves its wait through its timeout."""
    def attempt():
        a, b, pull, push = _pair()
        b.poller.unregister(b.engine_fd)   # one process = one engine fd: in a real group every rank has its own, here b must not share a's publish
        try:
            out = []
            th = threading.Thread(target=lambda: out.append(b.wait()), daemon=True)
            th.start()
            time.sleep(0.05)
            os.eventfd_write(a.engine_fd, rl.WAKE_PUB)
            ra = a.wait(ring_extra=True, at=7)
            th.join(2.0)
            return ra, out
        finally:
            a.close()
            b.close()
            pull.close(0)
            push.close(0)

    ra, out = attempt()
    assert ra == ("pub",) and out == [("door",)]
    monkeypatch.setattr(rw_mod, "RING_AT_PAUSE", False)
    ra, out = attempt()
    assert out == [("timeout",)], "without Python's ring at the pause the peer waits for its timeout: RED"


def test_the_timeout_finding_names_the_pause_and_the_blocked_recv(caplog):
    caplog.set_level(logging.WARNING)
    rw = rw_mod.RunWake(safety_s=0.05)
    assert rw.attach(sockets=[], group=None)
    rw.note_recv(3_000_000)
    rw.wait(at=42)
    assert any("own_engine_at_pause=round 41" in m and "blocked_recv_ms=3.0/3.0" in m for m in caplog.messages), caplog.messages
    assert "blocked_recv_ms=3/max3.0" in rw.line()


# ---------------------------------------------------------------------------------------------------------------------------------
# review B2: the key from the server's ports; the first failed ring is a WARN and a HARM
# ---------------------------------------------------------------------------------------------------------------------------------
def test_b2_the_doorbell_key_is_the_servers_ports_and_the_ranks_not_the_parent_pid():
    mk = lambda port, nccl: types.SimpleNamespace(tp_group=types.SimpleNamespace(ranks=[0, 1, 2], rank=1), server_args=types.SimpleNamespace(port=port, nccl_port=nccl))
    k1, ranks, me = rw_mod.RunWake._group(mk(30000, 30001))
    assert k1 == "30000-30001-0.1.2" and ranks == [0, 1, 2] and me == 1
    assert rw_mod.RunWake._group(mk(30000, 30001))[0] == k1 and rw_mod.RunWake._group(mk(30100, 30101))[0] != k1
    k3, _, _ = rw_mod.RunWake._group(types.SimpleNamespace(tp_group=types.SimpleNamespace(ranks=[0, 1], rank=0)))
    assert k3.startswith("pid")      # unreadable server_args: the named fallback


def test_b2_a_failed_ring_after_the_grace_is_a_warn_once_and_a_harm_and_early_failures_do_not_count(caplog, monkeypatch):
    caplog.set_level(logging.WARNING)
    rw = rw_mod.RunWake(safety_s=0.05)
    assert rw.attach(sockets=[], group=("k-nobody", [0, 1], 0))     # the peer (rank 1) never binds
    rw.ring_peers()
    assert rw.c["ring_early"] == 1 and rw.c["ring_fail"] == 0, "before the peers' grace a failed ring is no finding"
    rw.attach_t -= rw_mod.PEER_GRACE_S + 1.0
    rw.ring_peers()
    rw.ring_peers()
    assert rw.c["ring_fail"] == 2
    warns = [m for m in caplog.messages if "WARN ring_fail errno=" in m]
    assert len(warns) == 1 and "key=k-nobody" in warns[0], warns
    # the engine's own failed sends (the door struct's counter) are the same finding
    rw2 = rw_mod.RunWake(safety_s=0.05)
    assert rw2.attach(sockets=[], group=None)
    rw2.attach_t -= rw_mod.PEER_GRACE_S + 1.0
    d = rw_mod.DoorC()
    d.failed, d.first_errno = 3, 111
    rw2._door_struct = d
    rw2.wait()
    assert rw2.c["ring_fail"] == 3
    # the effect line: HARM
    fe.reset_for_tests()
    fel.runwake({"iters_per_round": 1.0, "rounds": 100.0, "ring_fail": 2.0})
    ls = [x for x in fe.tick(now=fe._clock() + 10_000.0) if "name=runwake " in x]
    assert len(ls) == 1 and "verdict=HARM" in ls[0] and "doorbell" in ls[0] and "ring_fail=2" in ls[0], ls
    fe.reset_for_tests()
    assert "ring_fail" in rw_mod.RunWake().effect()


# ---------------------------------------------------------------------------------------------------------------------------------
# review B4: a RUN start empties the engine's eventfd
# ---------------------------------------------------------------------------------------------------------------------------------
def test_b4_a_run_start_drains_the_engine_fd_so_a_stale_end_does_not_wake_and_ring():
    efd = rw_mod.engine_fd()
    os.eventfd_write(efd, rl.WAKE_END)
    assert rw_mod.drain_engine() == rl.WAKE_END and rw_mod.drain_engine() == 0
    src = inspect.getsource(rs.try_start)
    assert src.index("_runwake.drain_engine()") < src.index("driver.start(pid, first_round"), "the drain comes before the RUN's start"
    rw = rw_mod.get()
    assert rw.attach(sockets=[], group=None)
    os.eventfd_write(efd, rl.WAKE_END)
    rw_mod.drain_engine()
    assert rw.wait(0.05) == ("timeout",), "a drained END wakes nobody"


def test_b3_every_prebuild_block_is_ok_only_for_a_printed_so_that_exists():
    p = "/srv/flliper/gpu-arb/docker/delta_apply.sh"
    if not os.path.exists(p):
        pytest.skip("delta_apply.sh not on this machine")
    src = open(p).read()
    assert src.count('ph "ROUNDLOOP-Vorbau"') == 1 and src.count("prebuild_so ROUNDLOOP ") == 1 and src.count("formhp_round_loop --prebuild") == 1
    assert "prebuild_so KVSTREAM " in src and "GV=$H" not in src and 'ph "GEMV-Vorbau"' not in src, "the dead GEMV block is gone"
    fn = src.split("prebuild_so(){", 1)[1].split("\n}\n", 1)[0]
    assert "grep -oE '/[^[:space:]]+[.]so'" in fn and '[ -f "$so" ]' in fn and 'Vorbau OK: $so' in fn and "WARNUNG: FORMHP-$name" in fn
    assert "Vorbau OK: $(ls" not in src, "no block may report OK from an ls of the directory (an exit code 0 of a null run)"


def test_b3_a_module_without_prebuild_is_a_warning_not_a_dead_script_under_pipefail(tmp_path):
    """The planner's 7xc dry run: under ``set -euo pipefail`` a grep without a hit (a module with no --prebuild prints no .so) must not end delta_apply.sh."""
    import sys

    p = "/srv/flliper/gpu-arb/docker/delta_apply.sh"
    if not os.path.exists(p):
        pytest.skip("delta_apply.sh not on this machine")
    fn = open(p).read().split("prebuild_so(){", 1)[1].split("\n}\n", 1)[0]
    pkg = tmp_path / "py" / "fakepkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "nomain.py").write_text("x = 1\n")                       # imports and exits 0: the null run
    script = tmp_path / "t.sh"
    script.write_text("set -euo pipefail\nprebuild_so(){" + fn + "\n}\n" +
                      f'export PYTHONPATH={tmp_path / "py"}\nprebuild_so NOMAIN "{tmp_path}" -m fakepkg.nomain --prebuild {tmp_path}/pb\necho ALIVE\n')
    r = subprocess.run(["bash", str(script)], capture_output=True, text=True, env=dict(os.environ, PATH=os.path.dirname(sys.executable) + ":" + os.environ.get("PATH", "")))
    assert r.returncode == 0 and "ALIVE" in r.stdout, (r.stdout, r.stderr)
    assert "WARNUNG: FORMHP-NOMAIN Vorbau FEHLGESCHLAGEN" in r.stdout and "Vorbau OK" not in r.stdout
