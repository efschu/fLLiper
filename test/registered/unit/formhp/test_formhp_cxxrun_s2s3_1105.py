"""cxx-dauerschleife-1105 S2a + S3 (FORMHP-CXXRUN): the Form B window's per-round work as engine ops of a RUN round, and the RUN mode of
the REAL ``Scheduler.event_loop_overlap`` (stub scheduler object, simulated card, real engine library / gate / ring / RunDriver).

Pinned here:
  * S2a: the built-in C++ affine store (the zc announce on the 3080s' board) runs per RUN round without Python; the RunDriver takes
    it and still refuses any other host step; ``FormhpGraphRuntime.run_plan`` builds round word + announce + post copies,
    ``run_refusal`` names lanes / swap_busy / no launcher, ``run_lagged`` does the host half per consumed round and ends the run on
    a zc table flip; ``full_round_body`` composes window pre + verify + window post + tail (seq word last);
  * S3: the real event_loop_overlap runs a decode batch as a RUN (no round planning while it runs), the token streams equal the
    Python reference byte for byte, a new request ends the run at a boundary and a new run picks up, a finished request ends it;
  * the card's idle time between rounds does not depend on the scheduler's time with the RUN, and does on today's overlapped path
    (launch host time L + result time S > card time);
  * named fallback: a worker without ``cxxrun_offer`` -> ``by=worker_no_offer``, today's path, same tokens.
"""

from __future__ import annotations

import ctypes
import logging
import threading
import time
import types
from collections import deque

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from flliper.srt.speculative import formhp_round_loop as rl  # noqa: E402
from flliper.srt.speculative import formhp_round_run as rr  # noqa: E402
from flliper.srt.speculative import formhp_round_run_sched as rs  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=60, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001 -- bare checkout
    pass

V = 997
ROWS, BLOCK = 2, 8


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


def ref_streams(n_rounds, last=(5, 9), length=(100, 200)):
    last, length = list(last), list(length)
    out = [[] for _ in range(ROWS)]
    for _ in range(n_rounds):
        toks, commit, _, last, length = round_fn(last, length)
        for r in range(ROWS):
            out[r].extend(toks[r * BLOCK: r * BLOCK + commit[r]])
    return out


@pytest.fixture(scope="module")
def L():
    return rl.lib()


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_RUN", "1")
    rr.reset_for_tests()
    rs.reset_for_tests()
    yield
    rr.reset_for_tests()
    rs.reset_for_tests()


class Card:
    """Simulated card: device-resident round state, the ring, the engine, the round body (graph + ring copies + seq)."""

    def __init__(self, L, gpu_s=0.0, extra_pre=(), spin_s=10.0):
        from flliper.srt.speculative import formhp_cxx_tail as ct

        self.ring = ct.ResultRing(block=BLOCK, ring=8, backend="mmap")
        self.drv = rl.HostSimDriver()
        self.eng = rl.Engine(self.drv, ring=8, L=L, spin_timeout_ns=int(spin_s * 1e9))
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
        self.body = list(extra_pre) + self.tail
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


# ---------------------------------------------------------------------------------------------------------------------------------
# S2a
# ---------------------------------------------------------------------------------------------------------------------------------
def test_affine_store_runs_per_run_round_and_only_builtin_host_steps_pass(L):
    board = np.zeros(16, dtype=np.int64)
    st = rl.AffineStoreC()
    st.addr, st.stride, st.mod, st.mul, st.add, st.round_add = board.ctypes.data, 8, 16, 2, 2 + 1, 1000
    op = rl.affine_store_op(st, "fwl.zc_announce", L)
    c = Card(L, extra_pre=[op])
    got = []
    try:
        drv = rr.RunDriver(c.eng, c.ring, rows=ROWS, block=BLOCK, on_round=lambda o: got.append(o.round), L=L)
        drv.install(0, c.body, keep=[st, board])
        assert drv.start(0, 10, grant=6)
        end = drv.finish()
        assert end.why == "grant" and got == list(range(10, 16))
        for r in range(10, 16):
            k = r + 1000
            assert int(board[k % 16]) == ((k + 1) << 1) | 1  # formhp_zc.announce's word, written by C++
        assert int(st.stores) == 6
        bad = types.SimpleNamespace()
        fn = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64)(lambda a, u, r: 0)
        bad.op = rl.Op(rl.OP_HOST, a=ctypes.cast(fn, ctypes.c_void_p).value, b=1, name="py.host")
        with pytest.raises(rl.RoundLoopUnavailable):
            drv.install(3, [bad.op] + c.tail)
        with pytest.raises(rl.RoundLoopUnavailable):
            st0 = rl.AffineStoreC()
            rl.affine_store_op(st0, L=L)  # addr 0 / mod 0
    finally:
        c.close()


class _FakeWL:
    sim = False

    def __init__(self, dev_word, stats_host, stats_dev):
        self.dev_word, self.stats_host, self.stats_dev = dev_word, stats_host, stats_dev
        self.replay_event = "replay-done"

    def engine_ops_pre(self, word_host, round_base, ring):
        return [rl.Op(rl.OP_STAGE64, a=word_host, b=round_base, flags=rl.F_RING_A | rl.F_ROUND_VALUE, ring_stride=8, user=ring, name="fwl.pre.stage"),
                rl.Op(rl.OP_H2D, a=self.dev_word, b=word_host, n=8, flags=rl.F_RING_B, ring_stride=8, user=ring, name="fwl.pre.round")]

    def engine_ops_post(self):
        return [rl.Op(rl.OP_D2H, a=self.stats_host, b=self.stats_dev, n=8, name="fwl.post.stats")]


def _fake_graph_runtime(wl, zc=None, lanes=None, swap_state="IDLE", job=None):
    from flliper.srt.formhp_graph_window import FormhpGraphRuntime as G

    class Cursor:
        def __init__(self):
            self.round, self.next_layer = 0, 0

        def advance_round(self):
            self.round += 1

        def expect(self, *_a):
            pass

    class Swap:
        IDLE = "IDLE"

        def __init__(self):
            self.state, self.job, self.disabled = swap_state, job, None

        def tick(self):
            pass

    sw = Swap()
    rt = types.SimpleNamespace(_cursor=Cursor(), lanes=lanes, round_start=sw.tick, after_layer0=None, replay_done_event=None)
    f = types.SimpleNamespace(rt=rt, _wl=wl, _wl_tried=True, state=types.SimpleNamespace(dry=False), window=types.SimpleNamespace(zc=zc),
                              rounds_replayed=0, stats=types.SimpleNamespace(_pending=False), drains=0, checks=0)
    f.engine_round_ok = lambda: G.engine_round_ok(f)
    f.window_launcher = lambda: wl
    f.drain = lambda consume=True: setattr(f, "drains", f.drains + 1)
    f.check_peers_alive = lambda where: setattr(f, "checks", f.checks + 1)
    f.check_tier_map_unmoved = lambda: None
    return G, f


def test_window_run_plan_refusals_lagged_host_half_and_the_full_round_body(L):
    words = np.zeros(8, dtype=np.uint64)
    dev_word = np.zeros(1, dtype=np.int64)
    stats_dev = np.full(1, 7, dtype=np.int64)
    stats_host = np.zeros(1, dtype=np.int64)
    wl = _FakeWL(dev_word.ctypes.data, stats_host.ctypes.data, stats_dev.ctypes.data)
    board = np.zeros(32, dtype=np.int64)
    zc = types.SimpleNamespace(share=types.SimpleNamespace(zc_ring=board), enabled=True, split_captured=True, _sel=0)
    G, f = _fake_graph_runtime(wl, zc=zc)
    assert G.run_refusal(f) is None
    _, f2 = _fake_graph_runtime(None)
    assert G.run_refusal(f2) == "no_window_launcher"
    _, f3 = _fake_graph_runtime(wl, lanes=object())
    assert G.run_refusal(f3) == "lanes"
    _, f4 = _fake_graph_runtime(wl, swap_state="STAGING")
    assert G.run_refusal(f4) is None  # cxx-dauerschleife-1105 §13: a busy cascade keeps ticking inside the RUN, commits held (formhp_df_run)
    f.state.dry = True
    assert G.run_refusal(f) == "window_dry"
    f.state.dry = False

    plan = G.run_plan(f, words.ctypes.data, 500, 8, L)
    assert [op.name for op in plan["pre"]] == ["fwl.pre.stage", "fwl.pre.round", "fwl.zc_announce"] and plan["zc_sel"] == 0
    c = Card(L)
    try:
        verify = [rl.Op(rl.OP_NOP, name="verify.segment")]
        body, keep = rr.full_round_body(plan, verify, c.tail)
        names = [op.name for op in body]
        assert names.index("fwl.zc_announce") < names.index("verify.segment") < names.index("fwl.post.stats") < names.index("round")
        assert body[-1].kind == rl.OP_WRITE64
        with pytest.raises(rl.RoundLoopUnavailable):
            rr.full_round_body(plan, verify, c.tail[:-1])
        ends = []

        def consume(o):
            ev = G.run_lagged(f, plan)
            if ev:
                ends.append(ev)
                drv.request(ev)
            if o.round == 14:
                zc._sel = 1  # the zc plan flips the owner table: the run must end at the next boundary

        drv = rr.RunDriver(c.eng, c.ring, rows=ROWS, block=BLOCK, on_round=consume, L=L)
        drv.install(0, body, keep=keep + [words, dev_word, stats_dev, stats_host, board])
        assert drv.start(0, 10, grant=10_000)
        end = drv.finish()
        assert end.why == "boundary" and "zc" in end.events and ends and ends[0] == "zc"
        n = end.rounds
        assert f.rt._cursor.round == n and f.rounds_replayed == n and f.drains == n and f.checks == n
        assert int(dev_word[0]) == 10 + n - 1 + 500       # the round word of the last round (engine round + base)
        assert int(stats_host[0]) == 7                     # the post copy ran
        for r in range(10, 10 + n):
            k = r + 500
            assert int(board[k % 32]) == ((k + 1) << 1) | 0
    finally:
        c.close()


# ---------------------------------------------------------------------------------------------------------------------------------
# S3: the real event_loop_overlap
# ---------------------------------------------------------------------------------------------------------------------------------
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
    """The decode worker's RUN contract (S3): offer / result / end. Today's path: ``run_round`` (a COMMAND of the same round)."""

    def __init__(self, card, L, launch_host_s=0.0, offer=True):
        self.card, self.L = card, L
        self.round = 3  # rounds 0..2 = prefill / warm-up of today's path (not simulated)
        self.launch_host_s = launch_host_s
        self.driver = rr.RunDriver(card.eng, card.ring, rows=ROWS, block=BLOCK, on_round=lambda o: None, L=L)
        self.driver.install(0, card.body)
        if not offer:
            self.cxxrun_offer = None
        self.runs = []

    def cxxrun_offer(self, batch):
        return self.driver, 0, self.round, 10_000

    def cxxrun_result(self, batch, out):
        return types.SimpleNamespace(round=out.round, tokens=out.tokens.tolist(), commit=out.commit.tolist(), run=True)

    def cxxrun_end(self, batch, end):
        self.round = end.next_round
        self.runs.append(end)

    def run_round(self):
        if self.launch_host_s:
            time.sleep(self.launch_host_s)  # today's path: draft prep, verify prep, launch -- host work before the card gets the round
        r = self.round
        self.round += 1
        res = self.card.eng.run_command(1, r)
        assert res.status == rl.DONE
        return types.SimpleNamespace(round=r, run=False)


class StubScheduler:
    """Just enough of a Scheduler for ``Scheduler.event_loop_overlap`` (bound as ``self``)."""

    def __init__(self, worker, sched_s=0.0, max_tokens=60, inject_at=None):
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
        self.sched_s = sched_s
        self.reqs = [Req(0, max_tokens), Req(1, max_tokens)]
        self.batch = Batch(self.reqs)
        self.inject_at = inject_at
        self.injected = False
        self.iters = 0
        self.processed = []
        self.request_receiver = types.SimpleNamespace(recv_requests=self._recv)

    def _idle_quiet_skip(self, recv):      # the loop asks this since formhp-z4d-1114; without it the loop's THREAD died and the test then missed its run
        from flliper.srt.managers.scheduler import Scheduler

        return Scheduler._idle_quiet_skip(self, recv)

    def _recv(self):
        self.iters += 1
        if self.inject_at is not None and not self.injected and sum(len(r.out) for r in self.reqs) >= self.inject_at:
            self.injected = True
            return ["new-req"]
        return []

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
            self.waiting_queue.clear()  # "admitted" (its prefill is not simulated)
        # the stub's filter: a finished request ends the batch (a real scheduler would continue the rest as a smaller batch / new key)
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
                continue  # overshoot of a finished request (today's overlap does the same)
            req.out.extend(toks[i * BLOCK: i * BLOCK + commit[i]][: req.max_tokens - len(req.out)])
        self.processed.append((result.round, result.run))
        if self.sched_s:
            time.sleep(self.sched_s)  # the scheduler's result time (r_tokens / r_stream / ...)

    def launch_batch_sample_if_needed(self, batch_result, batch):
        pass

    def on_idle(self):
        self.gracefully_exit = True

    def _dispatch_concurrent_spill(self, b):
        pass


def _run_loop(L, run_on, gpu_s, sched_s, launch_s=0.0, offer=True, inject_at=None, max_tokens=60, monkeypatch=None):
    from flliper.srt.managers.scheduler import Scheduler

    if monkeypatch is not None:
        monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_RUN", "1" if run_on else "0")
    card = Card(L, gpu_s=gpu_s)
    w = Worker(card, L, launch_host_s=launch_s, offer=offer)
    s = StubScheduler(w, sched_s=sched_s, max_tokens=max_tokens, inject_at=inject_at)
    th = threading.Thread(target=Scheduler.event_loop_overlap, args=(s,), daemon=True)
    th.start()
    th.join(120.0)
    assert not th.is_alive(), "event_loop_overlap did not finish"
    card.close()
    return s, w, card


def _gaps(card):
    st = card.stamps[2:-2]
    g = sorted(st[i + 1][0] - st[i][1] for i in range(len(st) - 1))
    per = (st[-1][1] - st[0][0]) / len(st)
    return g[len(g) // 2], per


def test_event_loop_overlap_runs_the_decode_batch_as_a_run_and_equals_the_reference(L, monkeypatch):
    s, w, card = _run_loop(L, True, 0.002, 0.0, inject_at=40, monkeypatch=monkeypatch)
    n = max(r for r, _ in s.processed) + 1
    ref = ref_streams(n)
    for i, req in enumerate(s.reqs):
        assert req.out == ref[i][: len(req.out)], f"request {i} differs"
    assert any(r.finished() for r in s.reqs)
    run_rounds = [r for r, run in s.processed if run]
    assert run_rounds and len(run_rounds) >= len(s.processed) - 3  # almost every round came from a RUN
    assert [r for r, _ in s.processed] == sorted(set(r for r, _ in s.processed))  # in order, none twice
    whys = [(e.why, tuple(e.events)) for e in w.runs]
    assert ("boundary", ("new_request",)) in whys, whys      # the injected request ended a run at a boundary ...
    assert len(w.runs) >= 2 and w.runs[-1].why == "boundary" and "finish" in w.runs[-1].events  # ... a new run, ended by the finish
    assert all(e.error is None for e in w.runs)


def _idle_attempt(L, monkeypatch, gpu, launch):
    res = {}
    for run_on in (True, False):
        for sched in (0.0, 0.015):
            s, w, card = _run_loop(L, run_on, gpu, sched, launch_s=launch, max_tokens=70, monkeypatch=monkeypatch)
            n = max(r for r, _ in s.processed) + 1
            ref = ref_streams(n)
            for i, req in enumerate(s.reqs):
                assert req.out == ref[i][: len(req.out)]
            res[(run_on, sched)] = _gaps(card)
    return res


def _idle_holds(res, gpu):
    (g0, p0), (g1, p1) = res[(True, 0.0)], res[(True, 0.015)]
    (c0, q0), (c1, q1) = res[(False, 0.0)], res[(False, 0.015)]
    return (g0 < 0.004 and g1 < 0.004 and abs(g1 - g0) < 0.003 and p1 < gpu + 0.006) and (c1 - c0 > 0.004 and q1 > gpu + 0.004)


def test_card_idle_does_not_depend_on_scheduler_time_with_the_run_and_does_without(L, monkeypatch):
    # builder 06.11. (flaky in multi-file batteries: a WALL-CLOCK measurement of a real engine thread on a shared box): load only adds gaps / thread
    # delays, so the measurement is repeated until the (unchanged) bounds hold -- polling on the condition. A real defect fails every attempt.
    gpu, launch = 0.020, 0.012
    for attempt in range(4):
        res = _idle_attempt(L, monkeypatch, gpu, launch)
        print("CXXRUN-GAPS", attempt, {k: (round(v[0] * 1e3, 2), round(v[1] * 1e3, 2)) for k, v in res.items()})
        if _idle_holds(res, gpu):
            break
    (g0, p0), (g1, p1) = res[(True, 0.0)], res[(True, 0.015)]
    (c0, q0), (c1, q1) = res[(False, 0.0)], res[(False, 0.015)]
    assert g0 < 0.004 and g1 < 0.004 and abs(g1 - g0) < 0.003, res   # RUN: the card never waits for the scheduler
    assert p1 < gpu + 0.006, res                                      # RUN period = the card's round (the desk's best value)
    assert c1 - c0 > 0.004 and q1 > gpu + 0.004, res                  # today's overlapped path: L + S > card -> the card waits


def test_a_worker_without_an_offer_is_a_named_fallback_on_todays_path(L, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    s, w, card = _run_loop(L, True, 0.0, 0.0, offer=False, max_tokens=30, monkeypatch=monkeypatch)
    assert all(not run for _, run in s.processed) and not w.runs
    n = max(r for r, _ in s.processed) + 1
    ref = ref_streams(n)
    for i, req in enumerate(s.reqs):
        assert req.out == ref[i][: len(req.out)]
    assert any("FORMHP-CXXRUN OFF by=worker_no_offer" in m for m in caplog.messages)
