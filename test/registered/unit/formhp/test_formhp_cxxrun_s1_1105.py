"""cxx-dauerschleife-1105 S1 (FORMHP-CXXRUN, speculative/formhp_round_run.py): the decode round as a RUN of the C++ round engine.
CPU only: host-simulated stream (formhp_round_loop.HostSimDriver), the real engine library, the real steady gate, the real ResultRing.

The simulated round is device-resident like the real one: round R + 1 reads round R's device outputs (last token, length per row),
never a host value. The Python reference runs the same round function in a plain loop.

Pinned here:
  * K rounds run back to back without Python; every consumed round and the final device state equal the Python reference byte for byte;
  * an event from another thread ends the run at the next round boundary (no half round); today's path (COMMAND) continues from
    ``next_round``; a second run picks up -- the whole stretch equals the reference;
  * a stop id ends the run ``lag`` rounds late; the overshoot rounds equal the reference and the consumer drops the finished row's tokens;
  * the length bound (KV reservation / max_new_tokens) declines before a row passes it;
  * the card's idle time between rounds does not depend on the Python consumer's time (sleep in the consumer) -- the coupled path's does;
  * back-pressure: a consumer that does not poll is never overtaken (no slot overwritten), the run resumes when it polls;
  * an engine error is named, the rounds before it are consumed, the RUN is off for the process (named fallback afterwards);
  * named fallbacks (stage off, first round < lag, no program, rows); no device sync / host step in the round program;
  * instruments (§3b): ON line, run line with ``why``, FEATURE-EFFECT samples, FORMHP-DSTEP keeps writing on RUN rounds.
"""

from __future__ import annotations

import ctypes
import logging
import threading
import time

import pytest

torch = pytest.importorskip("torch")

from flliper.srt.speculative import formhp_round_loop as rl  # noqa: E402
from flliper.srt.speculative import formhp_round_run as rr  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=40, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001 -- bare checkout
    pass

V = 997


def round_fn(last, length, rows, block):
    """One round on plain ints: per row block tokens, a commit count in 1..block, bonus, new length. Pure function of (last, length)."""
    toks, commit, bonus = [], [], []
    nl, nlen = [], []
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


def reference(last, length, rows, block, n):
    out = []
    for _ in range(n):
        toks, commit, bonus, last, length = round_fn(last, length, rows, block)
        out.append((toks, commit, bonus, list(length)))
    return out, last, length


@pytest.fixture(scope="module")
def L():
    return rl.lib()


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_RUN", "1")
    rr.reset_for_tests()
    yield
    rr.reset_for_tests()


class World:
    """Engine + host-sim stream + ResultRing + a device-resident simulated round; ``body`` = round graph + ring copies + seq."""

    def __init__(self, L, rows=2, block=8, ring=8, gpu_s=0.0, lag=2, last0=(5, 9), len0=(100, 200), consume_sleep_s=0.0, **kw):
        from flliper.srt.speculative import formhp_cxx_tail as ct

        self.rows, self.block = rows, block
        self.last0, self.len0 = list(last0[:rows]), list(len0[:rows])
        self.ring = ct.ResultRing(block=block, ring=ring, backend="mmap")
        self.drv = rl.HostSimDriver()
        self.eng = rl.Engine(self.drv, ring=ring, L=L, spin_timeout_ns=int(10e9))
        self.last = torch.tensor(self.last0, dtype=torch.int64)
        self.length = torch.tensor(self.len0, dtype=torch.int64)
        self.out = torch.zeros(rows * block, dtype=torch.int64)
        self.commit = torch.zeros(rows, dtype=torch.int32)
        self.bonus = torch.zeros(rows, dtype=torch.int32)
        self.nsl = torch.zeros(rows, dtype=torch.int64)
        self.gpu_s = gpu_s
        self.stamps = []  # (start, end) per round on the stream thread
        self.ex = self.drv.register(self._round)
        self.body = [rl.Op(rl.OP_GRAPH, a=self.ex, name="round")] + self.ring.ops(self.out, self.commit, self.bonus, self.nsl, rows)
        self.got = []
        self.consume_sleep_s = consume_sleep_s
        self.finished = {}  # row -> round it hit a stop id
        self.stop_ids = set(kw.get("stop_ids", ()))
        self.run = rr.RunDriver(self.eng, self.ring, rows=rows, block=block, on_round=self._consume, lag=lag, L=L, **kw)
        # today's path: the same body as one COMMAND per round
        cmd = rl.Program(keep=[self])
        for op in self.body:
            cmd.add(op)
        self.eng.set_program(1, cmd)

    def _round(self):
        t0 = time.perf_counter()
        if self.gpu_s:
            time.sleep(self.gpu_s)
        toks, commit, bonus, nl, nlen = round_fn(self.last.tolist(), self.length.tolist(), self.rows, self.block)
        self.out.copy_(torch.tensor(toks, dtype=torch.int64))
        self.commit.copy_(torch.tensor(commit, dtype=torch.int32))
        self.bonus.copy_(torch.tensor(bonus, dtype=torch.int32))
        self.last.copy_(torch.tensor(nl, dtype=torch.int64))
        self.length.copy_(torch.tensor(nlen, dtype=torch.int64))
        self.nsl.copy_(self.length)
        self.stamps.append((t0, time.perf_counter()))

    def _consume(self, o):
        toks = o.tokens.tolist()
        commit = o.commit.tolist()
        for r in range(self.rows):
            if r in self.finished:
                continue
            for t in toks[r * self.block: r * self.block + commit[r]]:
                if t in self.stop_ids:
                    self.finished[r] = o.round
                    break
        self.got.append((o.round, (toks, commit, o.bonus.tolist(), o.nsl.tolist())))
        if self.consume_sleep_s:
            time.sleep(self.consume_sleep_s)

    def command_round(self, r):
        res = self.eng.run_command(1, r)
        assert res.status == rl.DONE, self.eng.describe_error(res)
        ok, _ = rl.wait_u64(self.ring.seq_host(r), r + 1, timeout_s=5.0)
        assert ok
        self.run.consumed.value = r
        assert self.run.poll() == 1

    def close(self):
        self.run.close()
        self.eng.close()
        self.ring.close()


def _check_equal(w, first, n):
    ref, last, length = reference(w.last0, w.len0, w.rows, w.block, first + n)
    rounds = [r for r, _ in w.got]
    assert rounds == list(range(first, first + n)), rounds[:5]
    for r, vals in w.got:
        assert vals == ref[r], f"round {r} differs from the Python reference"
    return ref


def _skip_python_rounds(w, first):
    """Rounds before ``first`` (prefill / warm-up) run on today's path."""
    for r in range(first):
        w.command_round(r)
    w.got.clear()


# ---------------------------------------------------------------------------------------------------------------------------------
def test_k_rounds_run_without_python_and_equal_the_python_reference(L):
    w = World(L)
    try:
        _skip_python_rounds(w, 10)
        w.run.install(0, w.body)
        assert w.run.start(0, 10, grant=12)
        end = w.run.finish()
        assert end.status == "declined" and end.why == "grant", end
        assert end.rounds == 12 and end.next_round == 22 and end.error is None
        _check_equal(w, 10, 12)
        _, last, length = reference(w.last0, w.len0, w.rows, w.block, 22)
        assert w.last.tolist() == last and w.length.tolist() == length
        st = w.eng.stats()
        assert st["runs"] == 1 and st["declines"] == 1
    finally:
        w.close()


def test_an_event_from_another_thread_ends_the_run_at_a_round_boundary_and_todays_path_continues(L):
    w = World(L, gpu_s=0.002)
    try:
        _skip_python_rounds(w, 4)
        w.run.install(0, w.body)
        five = threading.Event()
        orig = w._consume

        def consume(o):
            orig(o)
            if len(w.got) == 5:
                five.set()

        w.run.on_round = consume
        th = threading.Thread(target=lambda: (five.wait(5.0), w.run.request("new_request", "req-7")))
        th.start()
        assert w.run.start(0, 4, grant=10_000)
        end = w.run.finish()
        th.join()
        assert end.status == "declined" and end.why == "boundary" and end.events == ["new_request"] and end.payloads == ["req-7"]
        assert end.error is None and end.rounds >= 5
        nxt = end.next_round
        # today's path for three rounds (e.g. the admission round), then a second run
        for r in range(nxt, nxt + 3):
            w.command_round(r)
        assert w.run.start(0, nxt + 3, grant=4)
        end2 = w.run.finish()
        assert end2.why == "grant" and end2.rounds == 4
        _check_equal(w, 4, nxt + 3 + 4 - 4)
    finally:
        w.close()


def test_a_stop_id_ends_the_run_lag_rounds_late_and_the_overshoot_is_dropped(L):
    lag, first = 2, 6
    # a token committed by row 1 at round S that no row committed before
    ref, _, _ = reference([5, 9], [100, 200], 2, 8, 40)
    seen, stop, S = set(), None, None
    for r in range(40):
        toks, commit, _, _ = ref[r]
        rowtoks = [toks[i * 8: i * 8 + commit[i]] for i in range(2)]
        if r >= first + 4 and stop is None:
            cand = [t for t in rowtoks[1] if t not in seen and t not in rowtoks[0]]
            if cand:
                stop, S = cand[0], r
        for rt in rowtoks:
            seen.update(rt)
    assert stop is not None
    w = World(L, lag=lag, stop_ids=(stop,))
    try:
        _skip_python_rounds(w, first)
        w.run.install(0, w.body)
        assert w.run.start(0, first, grant=10_000)
        end = w.run.finish()
        assert end.why == "stop_id" and end.why_row == 1 and end.why_value == stop, end
        assert end.next_round == S + lag  # the gate of round S + lag read slot S
        _check_equal(w, first, S + lag - first)
        assert w.finished == {1: S}  # the consumer finished the row at S; rounds S+1 .. S+lag-1 for it are dropped
    finally:
        w.close()


def test_the_length_bound_declines_before_a_row_passes_it(L):
    w = World(L, max_len=[10_000, 260], reserve=24)
    try:
        _skip_python_rounds(w, 4)
        w.run.install(0, w.body)
        assert w.run.start(0, 4, grant=10_000)
        end = w.run.finish()
        assert end.why == "length" and end.why_row == 1
        assert end.why_value + 24 > 260
        _check_equal(w, 4, end.rounds)
        assert max(vals[3][1] for _, vals in w.got) <= 260  # no issued round took the row past its bound
    finally:
        w.close()


def _gaps(w, a, b):
    st = w.stamps[a:b]
    return [st[i + 1][0] - st[i][1] for i in range(len(st) - 1)]


def test_card_idle_between_rounds_does_not_depend_on_python_consumer_time(L):
    gpu, py, n = 0.020, 0.015, 14
    res = {}
    for sleep in (0.0, py):
        w = World(L, gpu_s=gpu, consume_sleep_s=sleep)
        try:
            _skip_python_rounds(w, 3)
            k0 = len(w.stamps)
            w.run.install(0, w.body)
            assert w.run.start(0, 3, grant=n)
            end = w.run.finish()
            assert end.rounds == n and end.error is None
            g = sorted(_gaps(w, k0 + 1, k0 + n))
            t = w.stamps[k0 + 1:k0 + n]
            res[sleep] = (g[len(g) // 2], (t[-1][1] - t[0][0]) / (len(t)))
            _check_equal(w, 3, n)
        finally:
            w.close()
    # the coupled path: COMMAND, consume (sleep), next COMMAND
    w = World(L, gpu_s=gpu, consume_sleep_s=py)
    try:
        k0 = len(w.stamps)
        for r in range(n):
            w.command_round(r)
        g = sorted(_gaps(w, k0 + 1, k0 + n))
        t = w.stamps[k0 + 1:k0 + n]
        coupled = (g[len(g) // 2], (t[-1][1] - t[0][0]) / len(t))
    finally:
        w.close()
    (g0, p0), (g1, p1) = res[0.0], res[py]
    assert g0 < 0.004 and g1 < 0.004, (res, coupled)       # RUN: the card does not wait for the host
    assert abs(g1 - g0) < 0.004, (res, coupled)            # ... whatever the consumer does
    assert p1 < gpu + 0.007, (res, coupled)                # period = max(card, host), not the sum
    assert coupled[0] > 0.010 and coupled[1] > gpu + py - 0.004, (res, coupled)  # the coupled path waits for Python every round


def test_backpressure_never_overtakes_a_consumer_that_does_not_poll(L):
    w = World(L, gpu_s=0.0005)
    try:
        _skip_python_rounds(w, 8)
        w.run.install(0, w.body)
        assert w.run.start(0, 8, grant=30)
        time.sleep(0.4)  # no poll
        issued = w.eng.next_round() - 8
        assert 0 < issued <= w.ring.ring, issued  # at most ring rounds ahead of the consumer word (8)
        end = w.run.finish()
        assert end.rounds == 30 and end.error is None
        _check_equal(w, 8, 30)
    finally:
        w.close()


_NATIVE_T = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_void_p)


def test_an_engine_error_is_named_the_rounds_before_are_consumed_and_the_run_goes_off(L, caplog):
    caplog.set_level(logging.INFO)
    w = World(L)
    try:
        _skip_python_rounds(w, 5)
        fail = _NATIVE_T(lambda args, user, rnd, stream: 77 if rnd == 11 else 0)
        body = [rl.Op(rl.OP_NATIVE, a=ctypes.cast(fail, ctypes.c_void_p).value, name="native.probe")] + w.body
        w.run.install(0, body, keep=[fail])
        assert w.run.start(0, 5, grant=10_000)
        end = w.run.finish()
        assert end.status == "error" and "native.probe" in end.error and "77" in end.error
        assert end.rounds == 6 and end.next_round == 11
        _check_equal(w, 5, 6)
        assert w.run.disabled and w.run.start(0, 11) is False and w.run.fallbacks.get("disabled") == 1
        assert any("FORMHP-CXXRUN" in m and "ERROR" in m for m in caplog.messages)
        assert any("FORMHP-CXXRUN OFF" in m and "by=disabled" in m for m in caplog.messages)
    finally:
        w.close()


def test_named_fallbacks(L, monkeypatch):
    w = World(L)
    try:
        assert w.run.start(0, 5) is False and w.run.fallbacks == {"no_program": 1}
        w.run.install(0, w.body)
        assert w.run.start(0, 1) is False and w.run.fallbacks["first_round"] == 1
        monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_RUN", "0")
        assert w.run.start(0, 5) is False and w.run.fallbacks["stage_off"] == 1
        monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_RUN", "1")
        monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP", "0")
        assert w.run.start(0, 5) is False and w.run.fallbacks["stage_off"] == 2
    finally:
        w.close()


def test_the_round_program_has_no_device_sync_and_no_host_step_but_the_gate(L):
    w = World(L)
    try:
        p = w.run.install(0, w.body)
        kinds = [op.kind for op in p.ops]
        # §14: the round-boundary pause first -- a built-in C++ host step (formhp_rl_host_pause: no Python, no stream op), whitelisted
        assert kinds[:4] == [rl.OP_HOST, rl.OP_SPIN64, rl.OP_SPIN64, rl.OP_GATE] and p.ops[0].name == "run.pause"
        assert int(p.ops[0].a) == rl.pause_fn(L)
        hosts = [op for op in p.ops if op.kind == rl.OP_HOST]
        assert rl.OP_SYNC not in kinds and all(int(op.a) in (rl.pause_fn(L), rl.affine_store_fn(L)) for op in hosts)
        assert kinds.count(rl.OP_GATE) == 1
        for bad in (rl.OP_SYNC, rl.OP_HOST, rl.OP_GATE):
            with pytest.raises(rl.RoundLoopUnavailable):
                w.run.install(2, [rl.Op(bad, a=1, name="bad")] + w.body)
    finally:
        w.close()


def test_instruments_on_line_run_line_feature_effect_and_dstep(L, caplog, monkeypatch):
    from flliper.srt import feature_effect as fe
    from flliper.srt import formhp_dstep as ds

    # a look at a round that is out takes longer than the 2 us of a wait on a machine with a load average of 150, and rounds 1 and 2 would count as waited for; the simulated card's round is 1 ms
    monkeypatch.setattr(rr, "WAIT_NS", 200_000)
    caplog.set_level(logging.INFO)
    fe.reset_for_tests()
    ds.reset_for_tests()
    ds.install(every=4)
    rr.reset_for_tests()
    w = World(L, gpu_s=0.001)
    try:
        _skip_python_rounds(w, 3)
        w.run.install(0, w.body)
        assert w.run.start(0, 3, grant=9)
        end = w.run.finish()
        assert end.rounds == 9
        msgs = caplog.messages
        assert any(m.startswith("FORMHP-CXXRUN ON spec=dflash lag=2 ring=8") for m in msgs), msgs
        run_lines = [m for m in msgs if m.startswith("FORMHP-CXXRUN rank=0")]
        assert run_lines and "rounds=9" in run_lines[-1] and "why=grant" in run_lines[-1] and "period_ms=" in run_lines[-1]
        f = fe._FEATURES[rr.FE_NAME]
        # §14a: the period is the CARD's round (seq-word publish to publish, seen by a lag spin that waited) -- 9 rounds with lag 2 publish
        # rounds F..F+6 inside the lag spins (the last two after the run's last issue), so at most 6 periods; never the host's issue period
        per = f.samples.get("period_ms", [])
        assert len(f.samples.get("host_ms", [])) == 9 and len(f.samples.get("metric", [])) == len(per)
        assert 4 <= len(per) <= 6 and min(per) >= 0.8 * 1.0, per  # sim card round 1 ms (gpu_s=0.001)
        assert "unseen=" in run_lines[-1] and "issue_ms=" in run_lines[-1]
        dlines = [m for m in msgs if m.startswith("FORMHP-DSTEP") and "run_period_ms=" in m]
        assert dlines, [m for m in msgs if "DSTEP" in m]
    finally:
        w.close()
        ds.reset_for_tests()
        fe.reset_for_tests()


def test_a_run_after_python_rounds_that_never_touched_the_ring(L):
    """Today's path (a Python round, or a tail ring with another numbering) leaves the ring slots before the first run round unwritten:
    the run primes them (the lag spin of round F reads slot F - lag)."""
    w = World(L)
    try:
        _, last, length = reference(w.last0, w.len0, w.rows, w.block, 10)
        w.last.copy_(torch.tensor(last, dtype=torch.int64))
        w.length.copy_(torch.tensor(length, dtype=torch.int64))
        w.run.install(0, w.body)
        assert w.run.start(0, 10, grant=5)
        end = w.run.finish(timeout_s=20.0)
        assert end.error is None and end.why == "grant" and end.rounds == 5, end
        _check_equal(w, 10, 5)
    finally:
        w.close()
