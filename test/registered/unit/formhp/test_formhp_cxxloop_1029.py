# SPDX-License-Identifier: Apache-2.0
"""formhp-cxxloop-1029 (U4): the Form B decode round engine in C++ (formhp_csrc/formhp_round_loop.{h,cpp}). CPU only, host-simulated
stream (speculative/formhp_round_loop.HostSimDriver).

Pinned here (engine core):
  * the library builds (g++ -Werror), its structs match the ctypes mirrors, the header's constants match the Python names;
  * COMMAND: a program's stream ops run in program order on the stream, round-relative ring addressing, STAGE64 / WRITE64 round values,
    the published sequence word is seen by a GIL-free wait (formhp_rl_wait_u64) only AFTER the slot's data landed;
  * RUN: rounds run back to back without Python until the stop word; the stop word moves while running; SKIP_FIRST / FIRST_ONLY;
  * GATE: a decline ends a RUN before any stream op of that round; a gate behind a stream op of its round is a named error, never a
    silent half round; a HOST op may not decline;
  * errors are named by op index + kind + code; a spin whose liveness event completed without the word is an error, not a hang;
  * halt -> STOPPED between rounds; the trace ring carries wall / spin / host / tag stamps.
"""

from __future__ import annotations

import ctypes
import os
import re
import threading
import time

import pytest

from flliper.srt.speculative import formhp_round_loop as rl

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=30, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001 -- bare checkout
    pass


@pytest.fixture(scope="module")
def L():
    return rl.lib()


class Mem:
    """Host buffers standing in for device / pinned memory (8-byte aligned)."""

    def __init__(self, n_u64: int):
        self.buf = (ctypes.c_uint64 * n_u64)()
        self.addr = ctypes.addressof(self.buf)

    def at(self, i: int) -> int:
        return self.addr + 8 * i

    def __getitem__(self, i: int) -> int:
        return int(self.buf[i])

    def __setitem__(self, i: int, v: int) -> None:
        self.buf[i] = v


def _engine(L, delay_s: float = 0.0, ring: int = 4, **over):
    drv = rl.HostSimDriver(delay_s=delay_s)
    over.setdefault("spin_timeout_ns", int(5e9))
    return rl.Engine(drv, ring=ring, L=L, **over), drv


# ---------------------------------------------------------------------------------------------------------------------------------
def test_library_builds_and_the_structs_match_the_mirrors(L):
    buf = (ctypes.c_uint64 * 11)()
    assert L.formhp_rl_abi(buf, 11) == 11
    assert tuple(buf) == rl.abi_expected()
    src = open(rl._sources()[1], encoding="utf-8").read()
    for name, v in (("NOP", rl.OP_NOP), ("H2D", rl.OP_H2D), ("D2H", rl.OP_D2H), ("D2D", rl.OP_D2D), ("MEMSET32", rl.OP_MEMSET32),
                    ("GRAPH", rl.OP_GRAPH), ("NATIVE", rl.OP_NATIVE), ("HOST", rl.OP_HOST), ("GATE", rl.OP_GATE), ("RECORD", rl.OP_RECORD),
                    ("WAIT_EVENT", rl.OP_WAIT_EVENT), ("WRITE64", rl.OP_WRITE64), ("SPIN64", rl.OP_SPIN64), ("SYNC", rl.OP_SYNC),
                    ("STAMP", rl.OP_STAMP), ("STAGE64", rl.OP_STAGE64)):
        assert re.search(rf"#define FORMHP_RL_OP_{name} {v}\b", src), name
    for name, v in (("DONE", rl.DONE), ("DECLINED", rl.DECLINED), ("ERROR", rl.ERROR), ("STOPPED", rl.STOPPED)):
        assert re.search(rf"#define FORMHP_RL_{name} {v}\b", src), name
    for name, v in (("RING_A", rl.F_RING_A), ("RING_B", rl.F_RING_B), ("ROUND_VALUE", rl.F_ROUND_VALUE), ("FIRST_ONLY", rl.F_FIRST_ONLY),
                    ("SKIP_FIRST", rl.F_SKIP_FIRST)):
        assert re.search(rf"#define FORMHP_RL_F_{name} {v}u\b", src), name


def _publish_program(drv, dev: Mem, host: Mem, ring: Mem, seq: Mem, calls: list, ring_n: int, slot_u64: int = 2):
    """stage(round) -> H2D -> 'graph' (dev[1] = dev[0] * 10 + 1) -> D2H dev[0..1] into the ring slot -> WRITE64 seq = round + 1."""

    def graph():
        calls.append(dev[0])
        dev[1] = dev[0] * 10 + 1

    ex = drv.register(graph)
    p = rl.Program()
    # the staged word lives in a RING of pinned slots (the engine may stage round R+1 before the stream copied round R's)
    p.add(rl.Op(rl.OP_STAGE64, a=host.at(0), b=0, flags=rl.F_ROUND_VALUE | rl.F_RING_A, ring_stride=8, user=4, name="stage"))
    p.add(rl.Op(rl.OP_H2D, a=dev.at(0), b=host.at(0), n=8, flags=rl.F_RING_B, ring_stride=8, user=4, name="h2d"))
    p.add(rl.Op(rl.OP_GRAPH, a=ex, name="verify", tag=1))
    p.add(rl.Op(rl.OP_D2H, a=ring.at(0), b=dev.at(0), n=8 * slot_u64, flags=rl.F_RING_A, ring_stride=8 * slot_u64, name="out"))
    p.add(rl.Op(rl.OP_WRITE64, a=seq.at(0), b=1, flags=rl.F_ROUND_VALUE, name="publish", tag=2))
    return p


def test_command_runs_the_ops_in_order_and_publishes_after_the_data(L):
    eng, drv = _engine(L, delay_s=0.002)
    try:
        dev, host, ring, seq = Mem(4), Mem(4), Mem(2 * 4), Mem(1)
        calls: list = []
        eng.set_program(0, _publish_program(drv, dev, host, ring, seq, calls, 4))
        r = eng.run_command(0, 5)
        assert r.status == rl.DONE and r.rounds == 1 and r.first_round == 5
        assert seq[0] in (0, 6)  # issued, maybe not yet run: the card may still be on it
        ok, _ = rl.wait_u64(seq.at(0), 6, timeout_s=5.0, L=L)
        assert ok
        slot = 5 % 4
        assert ring[2 * slot] == 5 and ring[2 * slot + 1] == 51
        assert calls == [5]
        kinds = [x[0] for x in drv.log]
        assert kinds == ["h2d", "graph", "d2h", "write64"]
        # the next round reuses no slot that is still being read: round 6 lands in slot 2
        r = eng.run_command(0, 6)
        assert r.status == rl.DONE
        assert rl.wait_u64(seq.at(0), 7, timeout_s=5.0, L=L)[0]
        assert ring[4] == 6 and ring[5] == 61 and ring[2] == 5
    finally:
        eng.close()


def test_run_goes_round_after_round_without_python_until_the_stop_word(L):
    eng, drv = _engine(L, delay_s=0.0005)
    try:
        dev, host, ring, seq = Mem(4), Mem(4), Mem(2 * 4), Mem(1)
        calls: list = []
        p = _publish_program(drv, dev, host, ring, seq, calls, 4)
        # round R > first waits for round R-1's publish before it stages (the device's lengths): SKIP_FIRST
        p.ops.insert(0, rl.Op(rl.OP_SPIN64, a=seq.at(0), b=0, flags=rl.F_ROUND_VALUE | rl.F_SKIP_FIRST, name="d_wait"))
        eng.set_program(1, p)
        eng.set_stop(13)
        assert eng.submit(1, 10, run=True) == 0
        # extend while running: the engine takes the new bound
        time.sleep(0.002)
        eng.set_stop(20)
        eng.set_stop(15)  # lower: ignored (monotone)
        r = eng.wait(10.0)
        assert r is not None and r.status == rl.DONE, eng.describe_error(r) if r else None
        assert r.first_round == 10 and r.rounds == 10
        drv.drain()  # the engine issued round 19; the (simulated) card finishes it after
        assert calls == list(range(10, 20))
        assert rl.wait_u64(seq.at(0), 20, timeout_s=5.0, L=L)[0]
        for rnd in range(16, 20):
            assert ring[2 * (rnd % 4)] == rnd and ring[2 * (rnd % 4) + 1] == rnd * 10 + 1
        st = eng.stats()
        assert st["runs"] == 1 and st["rounds"] == 10 and st["graphs"] == 10 and st["errors"] == 0
        tr = eng.trace(10)
        assert [int(t.round) for t in tr] == list(range(10, 20))
        assert all(t.tag_ns[1] > 0 and t.tag_ns[2] >= t.tag_ns[1] for t in tr)
        assert sum(int(t.spin_ns) for t in tr[1:]) > 0  # rounds 11.. waited for the previous publish
    finally:
        eng.close()


def test_a_gate_decline_ends_the_run_before_any_stream_op_of_its_round(L):
    eng, drv = _engine(L)
    try:
        dev, host, ring, seq = Mem(4), Mem(4), Mem(2 * 4), Mem(1)
        calls: list = []
        seen: list = []

        @rl.HOST_FN
        def gate(args, user, rnd):
            seen.append((int(user), int(rnd)))
            return rl.RL_DECLINE if rnd == 4 else rl.RL_OK

        p = rl.Program(keep=[gate])
        p.add(rl.Op(rl.OP_GATE, a=ctypes.cast(gate, ctypes.c_void_p).value, user=77, name="batch_same"))
        for op in _publish_program(drv, dev, host, ring, seq, calls, 4).ops:
            p.add(op)
        eng.set_program(2, p)
        eng.set_stop(100)
        assert eng.submit(2, 1, run=True) == 0
        r = eng.wait(10.0)
        assert r.status == rl.DECLINED and r.round == 4 and r.rounds == 3 and r.gate_op == 0
        drv.drain()
        assert calls == [1, 2, 3]
        assert seq[0] == 4  # round 3's publish; nothing of round 4
        assert seen[-1] == (77, 4)
        assert eng.next_round() == 4
    finally:
        eng.close()


def test_a_gate_behind_a_stream_op_is_an_error_and_a_host_op_may_not_decline(L):
    eng, drv = _engine(L)
    try:
        dev = Mem(2)

        @rl.HOST_FN
        def no(args, user, rnd):
            return rl.RL_DECLINE

        p = rl.Program(keep=[no])
        p.add(rl.Op(rl.OP_MEMSET32, a=dev.at(0), b=7, n=2))
        p.add(rl.Op(rl.OP_GATE, a=ctypes.cast(no, ctypes.c_void_p).value, name="late_gate"))
        eng.set_program(0, p)
        r = eng.run_command(0, 0)
        assert r.status == rl.ERROR and r.error_op == 1 and r.error_code == -1005
        assert "late_gate" in eng.describe_error(r)
        p2 = rl.Program(keep=[no])
        p2.add(rl.Op(rl.OP_HOST, a=ctypes.cast(no, ctypes.c_void_p).value, name="host"))
        eng.set_program(1, p2)
        r = eng.run_command(1, 0)
        assert r.status == rl.ERROR and r.error_code == -1003
    finally:
        eng.close()


def test_driver_errors_are_named_and_a_spin_without_its_word_is_an_error_not_a_hang(L):
    eng, drv = _engine(L)
    try:
        p = rl.Program()
        p.add(rl.Op(rl.OP_GRAPH, a=999, name="missing_graph"))  # the sim answers 400 (invalid handle)
        eng.set_program(0, p)
        r = eng.run_command(0, 3)
        assert r.status == rl.ERROR and r.error_op == 0 and r.error_code == 400 and r.round == 3
        assert "missing_graph" in eng.describe_error(r)
        word = Mem(1)
        _ev_obj, ev = drv.event()
        p2 = rl.Program()
        p2.add(rl.Op(rl.OP_RECORD, a=ev))
        p2.add(rl.Op(rl.OP_SPIN64, a=word.at(0), b=5, n=ev, name="never"))
        eng.set_program(1, p2)
        t0 = time.monotonic()
        r = eng.run_command(1, 0, timeout_s=10.0)
        assert r.status == rl.ERROR and r.error_code == -1001 and time.monotonic() - t0 < 5.0
    finally:
        eng.close()


def test_halt_stops_between_rounds_and_first_only_runs_once(L):
    eng, drv = _engine(L, delay_s=0.001)
    try:
        dev = Mem(4)
        n_first = []

        def g():
            dev[0] = dev[0] + 1

        ex = drv.register(g)
        ex_first = drv.register(lambda: n_first.append(1))
        _e, ev = drv.event(blocking=True)
        p = rl.Program()
        p.add(rl.Op(rl.OP_GRAPH, a=ex_first, flags=rl.F_FIRST_ONLY))
        p.add(rl.Op(rl.OP_GRAPH, a=ex))
        p.add(rl.Op(rl.OP_RECORD, a=ev))
        p.add(rl.Op(rl.OP_SYNC, a=ev))
        eng.set_program(0, p)
        eng.set_stop(1 << 40)
        assert eng.submit(0, 0, run=True) == 0
        time.sleep(0.05)
        eng.halt()
        r = eng.wait(10.0)
        assert r.status == rl.STOPPED and r.rounds >= 2
        drv.drain()
        assert dev[0] == r.rounds and len(n_first) == 1
        assert eng.submit(0, 0, run=False) == 0 and eng.wait(5.0).status == rl.DONE  # idle again
    finally:
        eng.close()


def test_busy_and_bad_programs_are_refused(L):
    eng, drv = _engine(L)
    try:
        with pytest.raises(rl.RoundLoopUnavailable):
            eng.set_program(0, rl.Program(ops=[rl.Op(rl.OP_H2D, a=0, b=8, n=8)]))  # null dst
        with pytest.raises(rl.RoundLoopUnavailable):
            eng.set_program(0, rl.Program(ops=[rl.Op(rl.OP_WRITE64, a=12, b=1)]))  # unaligned
        with pytest.raises(rl.RoundLoopUnavailable):
            eng.set_program(0, rl.Program(ops=[rl.Op(rl.OP_D2H, a=8, b=8, n=8, flags=rl.F_RING_A)]))  # ring without stride
        assert eng.submit(5, 0) == -2  # empty program
        _e, ev = drv.event(blocking=True)
        word = Mem(1)
        p = rl.Program(ops=[rl.Op(rl.OP_SPIN64, a=word.at(0), b=1)])
        eng.set_program(0, p)
        assert eng.submit(0, 0) == 0
        assert eng.submit(0, 1) == -1  # busy
        word[0] = 1
        assert eng.wait(5.0).status == rl.DONE
    finally:
        eng.close()


def test_the_simulated_stream_is_through_when_its_driver_is_closed():
    """A test gives the ring back behind ``close()``: a copy that was still queued then wrote into unmapped memory, and the whole process ended without a word."""
    drv = rl.HostSimDriver(delay_s=0.002)
    src, dst = (ctypes.c_uint8 * 50)(*range(1, 51)), (ctypes.c_uint8 * 50)()
    for i in range(50):
        assert drv._d2h(ctypes.addressof(dst) + i, ctypes.addressof(src) + i, 1, None) == 0
    drv.close()
    assert bytes(dst) == bytes(src) and not drv._th.is_alive()
    own = rl.HostSimDriver()                                              # ... and closed by the stream itself it does not wait for itself
    own._launch(own.register(own.close), None)
    own._th.join(5.0)
    assert not own._th.is_alive() and own.take_failed() is None


def test_wait_u64_times_out_and_sees_a_late_store(L):
    w = Mem(1)
    ok, _ = rl.wait_u64(w.at(0), 1, spin_us=50, nap_us=50, timeout_s=0.02, L=L)
    assert not ok

    def later():
        time.sleep(0.01)
        w[0] = 3

    t = threading.Thread(target=later)
    t.start()
    ok, end = rl.wait_u64(w.at(0), 2, spin_us=50, nap_us=50, timeout_s=5.0, L=L)
    t.join()
    assert ok and end > 0


# ---------------------------------------------------------------------------------------------------------------------------------
# stage TAIL: the recording's per-round epoch word in the round tail launches (CPU sim)
# ---------------------------------------------------------------------------------------------------------------------------------
class _FakeRec:
    """Stands in for formhp_round_record.Recorder at the call sites (no capture on CPU)."""

    def __init__(self, shift: int):
        self.shift = shift
        self.words = {}
        self.nested_calls = []
        self.ops = []
        self.plan_sigs = []

    def epoch_word(self, host_epoch):
        import torch

        return self.words.setdefault(int(host_epoch), torch.tensor([int(host_epoch) + self.shift], dtype=torch.int64))

    def nested(self, graph, name, keep=(), lookup=None):
        self.nested_calls.append((graph, name))

    def engine_ops(self, *ops, keep=()):
        self.ops.extend(ops)


@pytest.fixture
def rt_on(monkeypatch, tmp_path_factory):
    from flliper.srt.layers.moe.formhp_csrc import formhp_round_tail as RT

    monkeypatch.setenv("FLLIPER_FORMHP_ROUNDTAIL_CPP", "1")
    for p in RT.PARTS:
        monkeypatch.delenv(f"FLLIPER_FORMHP_ROUNDTAIL_{p.upper()}", raising=False)
    if "FLLIPER_FORMHP_GRAPH_LIB_DIR" not in os.environ:
        monkeypatch.setenv("FLLIPER_FORMHP_GRAPH_LIB_DIR", str(tmp_path_factory.getbasetemp() / "rtlib"))
    RT.reset_for_tests()
    yield RT
    RT.reset_for_tests()


def _recording(rec):
    from flliper.srt.speculative import formhp_round_record as rr

    class _Ctx:
        def __enter__(self):
            rr._TLS.rec = rec
            return rec

        def __exit__(self, *a):
            rr._TLS.rec = None
            return False

    return _Ctx()


def test_translate_reads_the_epoch_word_and_skips_host_bookkeeping_while_recording(rt_on):
    import torch

    from flliper.srt.speculative import dflash_solo_pool as sp

    RT = rt_on
    a = sp.DraftKVSlotMapper(2048, 600, ctx_cap=600, device="cpu", sync_free=True)
    b = sp.DraftKVSlotMapper(2048, 600, ctx_cap=600, device="cpu", sync_free=True)
    gen = torch.Generator().manual_seed(3)
    for m in (a, b):
        m.begin_round()
        m.begin_round()
    g = (torch.randperm(2048, generator=gen)[:48] + 1).to(torch.int64).view(6, 8)
    cl = torch.tensor([8, 3, 0, 5, 8, 1], dtype=torch.int32)
    b.on_global_free(torch.tensor([7, 9], dtype=torch.int64))  # a pending free: the recording must NOT drain it
    pend = list(b._pending_free)
    lb, ub = b._host_free_lb, b._alloc_ub_total
    want = RT.translate_write(a, g, cl)
    rec = _FakeRec(shift=5)
    with _recording(rec):
        got = RT.translate_write(b, g, cl)
    assert got is not None and torch.equal(want, got)
    assert (b._host_free_lb, b._alloc_ub_total) == (lb, ub) and list(b._pending_free) == pend
    assert list(rec.words) == [int(b._epoch)]
    diff = (b._slot_epoch - a._slot_epoch).unique().tolist()
    assert set(diff) == {0, 5}  # the touched slots carry the WORD's value (epoch + 5), nothing else moved
    for name in ("map", "_slot_global", "_slot_tail", "_free", "_counters"):
        assert torch.equal(getattr(a, name), getattr(b, name)), name


def test_tail_gather_reads_the_epoch_word_while_recording(rt_on):
    import torch

    from flliper.srt.speculative import dflash_solo_pool as P

    RT = rt_on
    G = 4000
    ms = [P.DraftKVSlotMapper(G, 900, 64, device="cpu", sync_free=True) for _ in range(2)]
    gen = torch.Generator().manual_seed(11)
    mapped = torch.randperm(G, generator=gen)[:600] + 1
    for m in ms:
        m.translate_write(mapped.clone())
        m.mark_window_tail(mapped[:350].clone())
        m.begin_round()
    a, b = ms
    tgt = torch.randint(0, G + 1, (10, 500), generator=gen).to(torch.int32)
    ta = torch.full((10, 300), -3, dtype=torch.int32)
    tb = ta.clone()
    rpi = torch.tensor([3, 1, 7], dtype=torch.int64)
    start = torch.tensor([10, 0, 40], dtype=torch.int64)
    lengths = torch.tensor([200, 250, 120], dtype=torch.int32)
    want = RT.tail_gather(a, tgt, ta, rpi, start, lengths, 260, lookback=64)
    rec = _FakeRec(shift=9)
    with _recording(rec):
        got = RT.tail_gather(b, tgt, tb, rpi, start, lengths, 260, lookback=64)
    assert want is not None and got is not None and torch.equal(ta, tb)
    assert set((b._slot_epoch - a._slot_epoch).unique().tolist()) == {0, 9}
    for name in ("map", "_slot_global", "_slot_tail", "_free", "_counters"):
        assert torch.equal(getattr(a, name), getattr(b, name)), name


# ---------------------------------------------------------------------------------------------------------------------------------
# stage TAIL: the result ring and the recorder's word staging, through the engine (host sim)
# ---------------------------------------------------------------------------------------------------------------------------------
def test_result_ring_ops_copy_the_round_and_publish_its_sequence_word(L):
    import torch

    from flliper.srt.speculative import formhp_cxx_tail as ct

    ring = ct.ResultRing(block=8, ring=4, backend="mmap")
    eng, drv = _engine(L, ring=4)
    try:
        bs = 3
        out = torch.arange(bs * 8, dtype=torch.int64) + 100
        commit = torch.tensor([3, 8, 1], dtype=torch.int32)
        bonus = torch.tensor([7, 8, 9], dtype=torch.int32)
        nsl = torch.tensor([40, 77, 12], dtype=torch.int64)
        p = rl.Program(keep=[out, commit, bonus, nsl])
        for op in ring.ops(out, commit, bonus, nsl, bs):
            p.add(op)
        eng.set_program(0, p)
        for rnd in (5, 6, 9):
            out += 1
            r = eng.run_command(0, rnd)
            assert r.status == rl.DONE
            assert rl.wait_u64(ring.seq_host(rnd), rnd + 1, timeout_s=5.0, L=L)[0]
            assert torch.equal(ring.tokens(rnd, bs), out) and torch.equal(ring.commit(rnd, bs), commit)
            assert torch.equal(ring.bonus(rnd, bs), bonus) and torch.equal(ring.nsl(rnd, bs), nsl)
            assert ring.seq(rnd) == rnd + 1
        assert ring.slot(5) == ring.slot(9) == 1 and ring.seq(5) == ring.seq(9) == 10  # round 9 reused round 5's slot
        with pytest.raises(Exception):
            ring.ops(out.to(torch.int32), commit, bonus, nsl, bs)  # wrong dtype is refused, never copied raw
    finally:
        eng.close()
        ring.close()


def test_recorder_words_are_staged_per_round_before_the_program(L):
    import torch

    from flliper.srt.speculative import formhp_round_record as rr

    rec = rr.Recorder("t", round_no=100, ring=4, device=torch.device("cpu"))
    w_a = rec.epoch_word(1000)  # x_kv's epoch at round 100
    w_b = rec.epoch_word(1001)  # the draft prep's, after begin_round
    assert rec.epoch_word(1000) is w_a and len(rec.words) == 2
    eng, drv = _engine(L, ring=4)
    seen = []
    try:
        ex = drv.register(lambda: seen.append((int(w_a[0]), int(w_b[0]))))
        rec.prog.add(rl.Op(rl.OP_GRAPH, a=ex, name="seg1"))
        p = rec.program()
        assert [op.name for op in p.ops][:4] == ["stage.epoch:1000", "h2d.epoch:1000", "stage.epoch:1001", "h2d.epoch:1001"]
        eng.set_program(0, p)
        for rnd in (100, 101, 107):
            assert eng.run_command(0, rnd).status == rl.DONE
        drv.drain()
        assert seen == [(1000, 1001), (1001, 1002), (1007, 1008)]
    finally:
        eng.close()


# ---------------------------------------------------------------------------------------------------------------------------------
# stage TAIL: the call sites take the recorder (fake recorder, no capture)
# ---------------------------------------------------------------------------------------------------------------------------------
def test_graph_backend_replay_becomes_a_nested_op_while_recording():
    from flliper.srt.model_executor.runner_backend import full_cuda_graph_backend as fb

    class _G:
        replayed = 0

        def replay(self):
            _G.replayed += 1

    be = fb.FullCudaGraphBackend.__new__(fb.FullCudaGraphBackend)
    g = _G()
    be._graphs = {"k": g}
    be._outputs = {"k": "OUT"}
    rec = _FakeRec(0)
    with _recording(rec):
        assert be.replay("k", None) == "OUT"
    assert rec.nested_calls == [(g, "graph.k")] and _G.replayed == 0


def test_future_map_publish_records_the_event_chain_as_engine_ops(monkeypatch):
    import torch

    from flliper.srt.managers import overlap_utils as ou
    from flliper.srt.speculative import formhp_round_record as rr

    fm = ou.FutureMap.__new__(ou.FutureMap)
    fm.new_seq_lens_buf = torch.zeros(16, dtype=torch.int64)
    fm.needs_confidence_relay = False
    fm.device = "cpu"

    class _Algo:
        def is_some(self):
            return True

    fm.spec_algo = _Algo()

    class _Ev:
        cuda_event = 0xABC

    fm.publish_ready = _Ev()
    fm._publish_fresh = False
    rec = _FakeRec(0)
    with _recording(rec):
        fm.publish(torch.tensor([3, 5]), torch.tensor([11, 12]))
    assert fm.new_seq_lens_buf[3] == 11 and fm.new_seq_lens_buf[5] == 12
    assert [(o.kind, o.a) for o in rec.ops] == [(rl.OP_WAIT_EVENT, 0xABC), (rl.OP_RECORD, 0xABC)]
    assert fm._publish_fresh is False  # the engine round's runner sets it per replayed round
    assert rr.active() is None


def test_draft_plan_signature_and_recorded_copies():
    import torch

    from flliper.srt.layers.attention import flashinfer_backend as fib
    from flliper.srt.speculative import formhp_round_record as rr

    class _W:
        is_cuda_graph_enabled = True

    w = _W()
    fib._cxx_note_plan_sig(w, 2, torch.tensor([0, 72, 144], dtype=torch.int32))
    assert w._formhp_plan_sig == (2, (0, 72, 144))
    fib._cxx_note_plan_sig(w, 2, torch.zeros(3, dtype=torch.int32, device="meta"))  # a device indptr: no signature
    assert w._formhp_plan_sig is None
    rec = _FakeRec(0)
    with _recording(rec):
        with pytest.raises(rr.RecordUnsupported):  # no signature -> never recorded
            fib._cxx_record_plan_copies(w, False, None, False, None, None, torch.zeros(4), None)
        w._formhp_plan_sig = (2, (0, 72, 144))
        with pytest.raises(rr.RecordUnsupported):  # ragged / custom mask are not recorded
            fib._cxx_record_plan_copies(w, True, None, False, None, None, torch.zeros(4), None)
        with pytest.raises(rr.RecordUnsupported):  # host kv_indices: no device copy to record
            fib._cxx_record_plan_copies(w, False, None, False, None, None, torch.zeros(4), None)


def test_dstep_has_the_engine_mark_and_the_worker_wiring_is_in_order():
    import inspect

    from flliper.srt import formhp_dstep as ds
    from flliper.srt.speculative import dflash_worker_v2 as dw

    assert "x_cxx" in ds.MARKS and ds.MARKS.index("x_cxx") == ds.MARKS.index("x_chain") + 1
    src = inspect.getsource(dw.DFlashWorkerV2.forward_batch_generation)
    order = [
        "def _round_tail(prefix_lens, seq_lens_pre_verify, on_publish):",
        "candidates = draft_tokens",
        '_dstep.mark("a_pred")',
        "if on_publish is not None:",
        "self._draft_chain_launch(",
        '_dstep.mark("x_chain")',
        "return out_tokens, commit_lens, new_seq_lens, next_draft_input",
        "_cxx_tail_mod.for_worker(self)",
        "_round_tail(\n                prefix_lens, seq_lens_pre_verify, on_publish\n            )",
        '_dstep.mark("x_cxx")',
        "_dstep.end()",
        "return GenerationBatchResult(",
    ]
    at = 0
    for k in order:  # each one after the previous one
        nxt = src.find(k, at)
        assert nxt >= 0, f"{k!r} not found after offset {at}"
        at = nxt + len(k)
    clock = inspect.getsource(dw.DFlashWorkerV2._draft_gpu_clock)
    assert "_cxx_recording() is not None" in clock


# ---------------------------------------------------------------------------------------------------------------------------------
# RUN: the built-in steady gate (C-API towards T3 / the scheduler)
# ---------------------------------------------------------------------------------------------------------------------------------
def _gate_world(L, eos_at_round=None, stop_ids=(2,), lag=2, rows=2, mapper_lb=10_000, max_len=10_000):
    import torch

    from flliper.srt.speculative import formhp_cxx_tail as ct

    ring = ct.ResultRing(block=8, ring=8, backend="mmap")
    eng, drv = _engine(L, ring=8, delay_s=0.0002)
    out = torch.full((rows * 8,), 7, dtype=torch.int64)
    commit = torch.full((rows,), 3, dtype=torch.int32)
    bonus = torch.zeros(rows, dtype=torch.int32)
    nsl = torch.full((rows,), 100, dtype=torch.int64)
    box = {"r": None}

    def g():
        # the stream runs the rounds in order: the round number is the count of graphs run so far (set by the caller)
        r = box["r"]
        box["r"] = r + 1
        out.fill_(7)
        if eos_at_round is not None and r == eos_at_round:
            out[8 + 1] = stop_ids[0]  # row 1, second committed token
        nsl.add_(3)

    ex = drv.register(g)

    g = rl.SteadyGateC()
    g.ring_host, g.slot_bytes, g.ring_n = ring.host, ring.slot_bytes, ring.ring
    g.off_tokens, g.off_commit, g.off_nsl = ring.off_tokens, ring.off_commit, ring.off_nsl
    g.rows, g.block, g.lag = rows, 8, lag
    g.n_stop = len(stop_ids)
    for i, t in enumerate(stop_ids):
        g.stop_ids[i] = t
    for r in range(rows):
        g.max_len[r] = max_len
    g.reserve = 8 * (lag + 1)
    g.mapper_lb, g.mapper_per_round = mapper_lb, 2 * rows * 8
    p = rl.Program(keep=[g, out, commit, bonus, nsl, ring])
    p.add(rl.steady_gate_op(g, L))
    # the lagged slot must be published before the gate reads it: the gate's own SPIN on slot R - lag (behind the gate is too late)
    p.ops.insert(0, rl.Op(rl.OP_SPIN64, a=ring.host, b=(1 - lag) & 0xFFFFFFFFFFFFFFFF, flags=rl.F_ROUND_VALUE | rl.F_RING_A,
                          ring_stride=ring.slot_bytes, user=ring.ring, shift=-lag, name="wait_lagged"))
    p.add(rl.Op(rl.OP_GRAPH, a=ex, name="round"))
    for op in ring.ops(out, commit, bonus, nsl, rows):
        p.add(op)
    p.box = box
    return eng, drv, ring, g, p


def test_steady_gate_declines_on_a_lagged_stop_id_before_queueing_the_next_round(L):
    eng, drv, ring, g, p = None, None, None, None, None
    try:
        eng, drv, ring, g, p = _gate_world(L, eos_at_round=13, lag=2)
        p.box["r"] = 10
        # rounds < first + lag have no lagged slot: the SPIN must not wait for them -> skip it for the first `lag` rounds by
        # running them as COMMANDs first (the scheduler's Python rounds before a RUN publish into the ring the same way)
        g.first_round = 10
        g.stop_round = 1 << 40
        eng.set_program(0, p)
        p2 = rl.Program(keep=p.keep, ops=p.ops[1:])  # without the lagged wait
        eng.set_program(1, p2)
        for rnd in (10, 11):
            assert eng.run_command(1, rnd).status == rl.DONE
        eng.set_stop(1 << 40)
        assert eng.submit(0, 12, run=True) == 0
        r = eng.wait(10.0)
        assert r.status == rl.DECLINED, eng.describe_error(r)
        assert r.round == 15 and g.why == 2 and g.why_row == 1 and g.why_value == 2  # round 13's EOS seen at round 15 (lag 2)
        drv.drain()
        assert ring.seq(14) == 15 and ring.seq(15) != 16  # rounds 13, 14 ran (the overlap lag), round 15 did not
    finally:
        if eng is not None:
            eng.close()
        if ring is not None:
            ring.close()


def test_steady_gate_boundary_grant_mapper_and_length(L):
    import threading

    eng, drv, ring, g, p = _gate_world(L, lag=1)
    p.box["r"] = 0
    try:
        g.first_round = 0
        g.stop_round = 1 << 40
        p2 = rl.Program(keep=p.keep, ops=p.ops[1:])
        eng.set_program(1, p2)
        eng.set_program(0, p)
        assert eng.run_command(1, 0).status == rl.DONE
        # boundary from another thread (T3 asks for a flip)
        eng.set_stop(1 << 40)
        assert eng.submit(0, 1, run=True) == 0
        t = threading.Timer(0.02, lambda: L.formhp_rl_boundary_request(ctypes.byref(g), 4))
        t.start()
        r = eng.wait(10.0)
        t.join()
        assert r.status == rl.DECLINED and g.why == 1 and g.why_value == 4
        assert L.formhp_rl_boundary_clear(ctypes.byref(g)) == 4 and g.boundary == 0
        nxt = int(r.round)
        # the grant
        g.stop_round = nxt + 3
        assert eng.submit(0, nxt, run=True) == 0
        r = eng.wait(10.0)
        assert r.status == rl.DECLINED and g.why == 5 and r.round == nxt + 3 and r.rounds == 3
        # the mapper's free bound: room for 2 more rounds of 32 slots
        nxt = int(r.round)
        g.stop_round = 1 << 40
        g.first_round, g.mapper_lb = nxt, 2 * 32 + 5
        assert eng.submit(0, nxt, run=True) == 0
        r = eng.wait(10.0)
        assert r.status == rl.DECLINED and g.why == 4 and r.rounds == 2
        # the length bound: nsl grows by 3 per round from where it is
        nxt = int(r.round)
        drv.drain()
        cur = int(ring.nsl(nxt - 1, 2)[0])
        g.mapper_lb = 1 << 40
        g.max_len[0] = cur + 3 * 2 + g.reserve
        assert eng.submit(0, nxt, run=True) == 0
        r = eng.wait(10.0)
        assert r.status == rl.DECLINED and g.why == 3 and g.why_row == 0
    finally:
        eng.close()
        ring.close()


# ---------------------------------------------------------------------------------------------------------------------------------
# stage TAIL: an armed round's host bookkeeping (fakes for the worker / engine; the device part is the self-test's job)
# ---------------------------------------------------------------------------------------------------------------------------------
def test_armed_round_does_the_stretchs_host_bookkeeping(monkeypatch):
    import functools
    import types

    import torch

    from flliper.srt.speculative import dflash_draft_chain as dc
    from flliper.srt.speculative import formhp_cxx_tail as ct

    class _Mapper:
        def __init__(self):
            self._epoch, self._alloc_ub_total, self._host_free_lb = 41, 1000, 500
            self.calls = []

        def _drain_pending(self):
            self.calls.append("drain")

        def _poll_snapshot(self):
            self.calls.append("poll")

    class _FM:
        _publish_fresh = False

        def publish(self, idx, nsl):  # never called by an armed round (the engine does the scatter)
            raise AssertionError("python publish in an armed round")

    class _Res:
        status = rl.DONE

    class _Eng:
        def __init__(self):
            self.cmds = []

        def run_command(self, pid, rnd, timeout_s=0):
            self.cmds.append((pid, rnd))
            return _Res()

    m = _Mapper()
    st = dc.DraftChainState.__new__(dc.DraftChainState)
    st.pending, st.launched, st.mode = None, 0, "armed"
    released = []
    w = types.SimpleNamespace(block_size=8, _solo_pool_mapper=m, _fwd_seq=77, _selector_sample=None,
                              _release_target_context_hidden=lambda lo: released.append(lo))
    w.__dict__["_draft_chain"] = st
    t = ct.CxxTail(w)
    t.engine = _Eng()
    t.ring = ct.ResultRing(block=8, ring=8, backend="mmap")
    try:
        bs = 2
        outs = (torch.zeros(bs, 8, dtype=torch.int64), torch.zeros(bs, dtype=torch.int32), torch.zeros(bs, dtype=torch.int64),
                torch.zeros(bs, dtype=torch.int32), torch.tensor([5, 6], dtype=torch.int64), torch.tensor([90, 91], dtype=torch.int64))
        e = ct.Entry(key=(bs, False, 0), state="armed", pid=3, outs=outs)
        e.statics = [torch.zeros(bs, dtype=torch.int64), torch.zeros(bs, dtype=torch.int64), torch.zeros(bs, dtype=torch.int64),
                     torch.zeros(bs, dtype=torch.int64)]
        fm = _FM()
        reqs = [object(), object()]
        batch = types.SimpleNamespace(req_pool_indices=torch.tensor([4, 9]), seq_lens=torch.tensor([88, 89]), reqs=reqs,
                                      mamba_track_indices=None)
        c = ct.RoundCtx(batch=batch, bs=bs, prefix_lens=torch.tensor([88, 89]), seq_lens_pre_verify=torch.tensor([88, 89]),
                        on_publish=functools.partial(fm.publish, batch.req_pool_indices), draft_input=None, logits_output="LO",
                        sampling_info=None, vocab_target_predict=None, grammar_vocab_mask=None, ak_widths=None, seq_lens_cpu_ready=None)
        monkeypatch.setattr(t, "_gates", lambda e, c: "")
        out_tokens, commit, nsl, ndi = t._engine_round(e, c)
        assert t.engine.cmds == [(3, 41)]  # the round number IS the mapper epoch the stretch reads first
        assert m._epoch == 42 and m._alloc_ub_total == 1032 and m._host_free_lb == 468 and m.calls == ["drain", "poll"]
        assert torch.equal(e.statics[0], torch.tensor([88, 89])) and torch.equal(e.statics[2], torch.tensor([4, 9]))
        assert fm._publish_fresh is True and released == ["LO"]
        assert out_tokens.device.type == "cpu" and out_tokens.numel() == bs * 8 and commit.dtype == torch.int32
        assert out_tokens.data_ptr() == t.ring.tokens(41, bs).data_ptr()  # the ring slot of this round, no copy
        assert ndi.bonus_tokens is outs[4] and ndi.new_seq_lens is outs[5]
        tok = st.pending
        assert tok is ndi.formhp_chain_mark and tok.fwd_seq == 77 and tok.future_slots is batch.req_pool_indices
        assert st.launched == 1 and t.engine_rounds == 1
    finally:
        t.ring.close()


def test_selftest_checksum_is_sliced_and_equals_the_unsliced_sums(monkeypatch):
    """formb192: the self-test's state checksum summed a 3.32 GiB state with dtype=int64 in one call and asked for 6.64 GiB
    (OOM, the C++ stretch never ran a round). It is taken slice by slice now; the result equals the unsliced formula."""
    import torch

    from flliper.srt.speculative import formhp_cxx_tail as ct

    assert ct.CHECKSUM_SLICE_WORDS % 21 == 0
    assert ct.CHECKSUM_SLICE_WORDS * 8 <= 64 << 20

    def unsliced(t):
        w = t.reshape(-1).view(torch.int32)
        s1 = int(torch.sum(w, dtype=torch.int64))
        s2 = int(torch.sum(w[::3], dtype=torch.int64))
        s3 = int(torch.sum(w[1::7], dtype=torch.int64))
        return (s1 * 1000003 + s2) * 1000033 + s3

    monkeypatch.setattr(ct, "CHECKSUM_SLICE_WORDS", 21 * 5)
    g = torch.Generator().manual_seed(7)
    ts = [torch.randint(-2**31, 2**31 - 1, (n,), dtype=torch.int32, generator=g) for n in (1, 104, 105, 106, 1000, 2203)]
    ts.append(torch.randn(37, 11, generator=g, dtype=torch.float32))
    assert ct._checksum(ts) == [unsliced(t) for t in ts]
    assert ct._checksum([None, torch.empty(0)]) == [0, 0]
    big_strided = torch.zeros(400, 2, dtype=torch.int32)[:, 0]
    assert ct._checksum([big_strided]) == [-1]


def test_selftest_probe_reads_only_the_rounds_slot_rows():
    """formb193: the probe summed whole pools; the pools are elastic VMM reservations and a read of an uncommitted page
    faulted the card. The probe takes per-(layer, slot) row views of the round's slots only, never a gather."""
    import torch

    from flliper.srt.speculative import formhp_cxx_tail as ct

    layers, n_slots = 3, 7
    t = torch.arange(layers * n_slots * 4, dtype=torch.float32).reshape(layers, n_slots, 4)
    rows = ct._rows(t, [5, 2], n_slots)
    assert len(rows) == layers * 2
    assert all(r.is_contiguous() and r.data_ptr() >= t.data_ptr() for r in rows)
    assert torch.equal(rows[1], t[0, 2]) and torch.equal(rows[-1], t[2, 2])
    flat = torch.arange(n_slots * 3, dtype=torch.int32).reshape(n_slots, 3)
    assert [r.tolist() for r in ct._rows(flat, [1], n_slots)] == [[3, 4, 5]]
    small = torch.zeros(4)
    assert ct._rows(small, [0], n_slots) == [small]
    with pytest.raises(RuntimeError, match="no slot axis"):
        ct._rows(torch.zeros(ct.CHECKSUM_SLICE_WORDS + 1), [0], n_slots)


def test_selftest_probe_reads_each_bundle_field_on_its_own_axis():
    """formb228/229c: every key failed on "pool tensor (36, 7, 8, 10240, 3) has no slot axis of 64" -- the intermediate conv
    window is indexed by batch position, the ReplaySSM ring by request row; only conv/ssm by mamba slot. Each field is read
    on its own axis, indices past an axis are dropped on the host, and no field raises."""
    import types

    import torch

    from flliper.srt.speculative import formhp_cxx_tail as ct

    layers, n_slots, max_pos, n_req = 2, 64, 7, 9
    big = ct.CHECKSUM_SLICE_WORDS  # a scratch tensor too large to go whole (the formb229c failure shape)
    b = types.SimpleNamespace(
        conv=torch.randn(layers, n_slots, 5),
        ssm=torch.randn(layers, n_slots, 3),
        inter_conv=torch.zeros(layers, max_pos, big // (layers * max_pos) + 1),
        inter_ssm=None,
        d=torch.randn(layers, n_req, 4),
        k=None, g=None, rawv=None, rawk=None,
        write_pos=torch.arange(n_req), cache_base=torch.arange(n_req), is_flush=None,
        ple_pairs=(),
    )
    rows = ct._bundle_rows(b, slots=[3, 60], n_slots=n_slots, positions=[0, 1, 2], req_rows=[4, 8, 99])
    # conv + ssm: 2 slots x 2 layers each; inter_conv: 3 positions x 2 layers; d: 2 live rows (99 dropped) x 2 layers;
    # write_pos/cache_base: 2 rows each
    assert len(rows) == 4 + 4 + 6 + 4 + 2 + 2
    assert torch.equal(rows[0], b.conv[0, 3]) and torch.equal(rows[3], b.conv[1, 60])
    assert torch.equal(rows[8], b.inter_conv[0, 0]) and torch.equal(rows[13], b.inter_conv[1, 2])
    assert torch.equal(rows[14], b.d[0, 4]) and torch.equal(rows[17], b.d[1, 8])
    assert [int(r) for r in rows[18:]] == [4, 8, 4, 8]


# ---------------------------------------------------------------------------------------------------------------------------------
# U4b (formb193b): the recording's stream alias, the refusals before any CUDA call, the clean fallback, the host-checked probe
# ---------------------------------------------------------------------------------------------------------------------------------
class _RecWithStreams(_FakeRec):
    def __init__(self, side, cur):
        super().__init__(shift=0)
        self._side, self._cur = side, cur


def test_mapper_takes_the_recording_stream_as_its_owner(monkeypatch):
    """formb193b: the recording runs the stretch on the recorder's capture stream; the mapper's owner gate said 'foreign'
    and every sync-free path fell back to the exact section (.item() + synchronize inside the capture -> capture invalidated)."""
    import torch

    from flliper.srt.speculative import dflash_solo_pool as sp

    m = sp.DraftKVSlotMapper(256, 64, ctx_cap=64, device="cpu", sync_free=True)
    fwd, side, other = object(), object(), object()
    m._stream_mode = "cuda"
    m._owner_stream = fwd
    cur = {"s": fwd}
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: cur["s"])
    assert m._on_owner_stream()
    cur["s"] = side
    assert not m._on_owner_stream()  # no recording: the side stream is foreign
    with _recording(_RecWithStreams(side, fwd)):
        assert m._on_owner_stream()  # the recorder's capture stream stands in for the forward stream
        cur["s"] = other
        assert not m._on_owner_stream()
    with _recording(_RecWithStreams(side, other)):
        cur["s"] = side
        assert not m._on_owner_stream()  # a recording that stands for ANOTHER stream is no alias of this owner


def test_mapper_python_bodies_refuse_inside_a_recording_before_any_device_op():
    import torch

    from flliper.srt.speculative import dflash_solo_pool as sp
    from flliper.srt.speculative import formhp_round_record as rr

    m = sp.DraftKVSlotMapper(256, 64, ctx_cap=64, device="cpu", sync_free=True)
    m.on_global_free(torch.tensor([3, 4], dtype=torch.int64))
    pend = list(m._pending_free)
    counters = m._counters.clone()
    lb = m._host_free_lb
    with _recording(_FakeRec(shift=0)):
        for call in (m._drain_pending, m._poll_snapshot, lambda: m._exact_section(lambda: None),
                     lambda: m.translate_write(torch.tensor([5, 6], dtype=torch.int64)),
                     lambda: m.translate_read(torch.tensor([5], dtype=torch.int64))):
            with pytest.raises(rr.RecordUnsupported, match="inside the C\\+\\+ engine's recording"):
                call()
    assert list(m._pending_free) == pend and torch.equal(m._counters, counters) and m._host_free_lb == lb
    assert not m._in_exact
    m._drain_pending()  # outside: the old body
    assert m._pending_free == []


def test_recorder_keeps_the_stretchs_exception_and_its_site(monkeypatch):
    """capture_end after an illegal call only says 'operation failed due to a previous error during capture'; the recorder keeps
    the stretch's own exception (with file:line) as the cause, capture_end's as the echo, and never joins a failed side stream."""
    from flliper.srt.speculative import formhp_round_record as rr

    class _Ctx:
        def __exit__(self, *a):
            return False

    class _Stream:
        def __init__(self):
            self.waits = 0

        def wait_stream(self, other):
            self.waits += 1

    def make():
        r = rr.Recorder.__new__(rr.Recorder)
        r._g, r._stream_ctx, r._cur, r._side = object(), _Ctx(), _Stream(), _Stream()
        r.failed, r.capture_error, r.join_error, r._dev_index = None, None, None, 0
        return r

    def bad_end(final=False, failed=False):
        raise RuntimeError("CUDA error: operation failed due to a previous error during capture")

    r = make()
    monkeypatch.setattr(r, "_end_seg", bad_end)

    def stretch():
        raise RuntimeError("Cannot synchronize a capturing stream")  # the illegal .item() of the stretch

    try:
        stretch()
    except RuntimeError as exc:
        assert r.__exit__(RuntimeError, exc, exc.__traceback__) is False  # the stretch's exception propagates
    assert r.failed.startswith("RuntimeError: Cannot synchronize a capturing stream at ")
    assert "stretch" in r.failed and "test_formhp_cxxloop_1029.py" in r.failed
    assert "previous error during capture" in r.capture_error
    assert r._cur.waits == 0 and rr.active() is None
    # no exception reached the recorder, the capture still ended invalid: a swallowed error, named as such
    r2 = make()
    monkeypatch.setattr(r2, "_end_seg", bad_end)
    with pytest.raises(rr.RecordUnsupported, match="swallowed"):
        r2.__exit__(None, None, None)
    # a clean end joins the side stream
    r3 = make()
    from flliper.srt.layers.attention import formhp_commit_graph as cg

    monkeypatch.setitem(cg._TorchGraph._streams, 0, r3._side)
    monkeypatch.setattr(r3, "_end_seg", lambda final=False, failed=False: None)
    assert r3.__exit__(None, None, None) is False and r3._cur.waits == 1


def test_recorder_host_sets_are_undone_on_failure_and_reapplied_per_engine_round():
    import types

    from flliper.srt.speculative import formhp_round_record as rr

    r = rr.Recorder.__new__(rr.Recorder)
    r.host_sets, r._host_saved = [], []
    mr = types.SimpleNamespace(war_fastpath_read_done_event="python-ev")
    r.host_set(mr, "war_fastpath_read_done_event", "engine-ev")
    r.host_set(mr, "war_fastpath_read_done_event", "engine-ev2")
    assert mr.war_fastpath_read_done_event == "engine-ev2"
    r.undo_host_sets()
    assert mr.war_fastpath_read_done_event == "python-ev"  # a failed recording leaves the Python round's event
    mr.war_fastpath_read_done_event = "later-python-ev"
    r.apply_host_sets()
    assert mr.war_fastpath_read_done_event == "engine-ev2" and len(r.host_sets) == 1


def test_war_event_of_a_recorded_replay_goes_through_the_recorder(monkeypatch):
    import types

    from flliper.srt.model_executor.runner import decode_cuda_graph_runner as dg
    from flliper.srt.speculative import formhp_round_record as rr

    class _Ev:
        cuda_event = 1234

    monkeypatch.setattr(rr, "fresh_event", lambda *a, **k: (_Ev(), 1234))
    r = rr.Recorder.__new__(rr.Recorder)
    r.host_sets, r._host_saved = [], []
    ops = []
    r.engine_ops = lambda *o, keep=(): ops.extend(o)
    mr = types.SimpleNamespace(war_fastpath_read_done_event="python-ev")
    dg._cxx_war_read_done(mr, r)
    assert isinstance(mr.war_fastpath_read_done_event, _Ev) and ops and ops[0].name == "war_read_done"
    r.undo_host_sets()
    assert mr.war_fastpath_read_done_event == "python-ev"


def test_stretch_fallbacks_reraise_inside_a_recording():
    """A fallback inside the stretch flips a process-wide switch (fused KV off, Triton accept off, the draft chain disabled); inside a
    recording the exception ends the recording instead -- and every such except in the stretch calls the guard first."""
    import inspect

    from flliper.srt.speculative import dflash_worker_v2 as dw

    with _recording(_FakeRec(shift=0)):
        with pytest.raises(ValueError):
            try:
                raise ValueError("x")
            except ValueError:
                dw._cxx_rec_reraise()
    try:
        raise ValueError("y")
    except ValueError:
        dw._cxx_rec_reraise()  # outside a recording: a no-op, the fallback runs
    W = dw.DFlashWorkerV2
    src = "".join(inspect.getsource(f) for f in (W._append_target_hidden_to_draft_kv_by_loc, W._accept_tail_fill_eager,
                                                  W._draft_chain_launch, W._draft_plan_skip_probe))
    src += inspect.getsource(dw)[inspect.getsource(dw).index("def _round_tail(prefix_lens"):][:30000]  # the inline stretch
    import re

    seen = 0
    for marker in ("self._use_fused_kv_materialize = False", "self._use_triton_accept_bonus = False",
                   "self._accept_tail_triton_ok = False", 'st.disable(f"the chained draft raised {exc!r}")'):
        for mo in re.finditer(re.escape(marker), src):
            before = src[max(0, mo.start() - 700): mo.start()]
            if "except Exception" not in before:
                continue  # a decision outside an except (init): not a fallback switch of the stretch
            seen += 1
            assert "_cxx_rec_reraise()" in before[before.rindex("except Exception"):], marker
    assert seen >= 5, seen


def test_segment_graph_records_its_graph_as_a_nested_op_and_refuses_without_one():
    import torch

    from flliper.srt.speculative import formhp_round_record as rr
    from flliper.srt.speculative import formhp_segment_graph as sg

    class _G:
        _g = "exec"

    seg = sg.SegmentGraph("selacc", switch_env="FLLIPER_FORMHP_SELACC_GRAPH_TEST_U4B", require_cuda=False)
    staged = [torch.tensor([1, 2])]
    pinned = [torch.zeros(3)]
    rec = _FakeRec(shift=0)
    with _recording(rec):
        with pytest.raises(rr.RecordUnsupported, match="not captured yet"):
            seg.run(key_extra=(1,), staged=staged, pinned=pinned, body=None, eager=lambda: (torch.zeros(1),))
    assert seg.counts["warmup"] == 0 and all(e.seen == 0 for e in seg._ents.values())  # its own warm-up untouched
    key = ((1,), tuple(sg._skey(t) for t in staged), tuple(sg._pkey(t) for t in pinned))
    e = seg._ents[key] = sg._Entry()
    e.graph = _G()
    e.statics = [torch.zeros(2, dtype=torch.int64)]
    out = torch.tensor([7.0])
    e.holder = [(out,)]
    rec.nested = lambda graph, name, keep=(), lookup=None: rec.nested_calls.append((graph, name, keep))
    with _recording(rec):
        got = seg.run(key_extra=(1,), staged=staged, pinned=pinned, body=None, eager=lambda: (torch.zeros(1),))
    assert torch.equal(e.statics[0], staged[0])  # the statics copy (captured in the real recording)
    g, name, keep = rec.nested_calls[-1]
    assert g is e.graph and name == "seg.selacc" and keep[0] is e.statics and keep[1] is e.holder
    assert torch.equal(got[0], out) and got[0].data_ptr() != out.data_ptr()


def test_probe_rows_are_host_checked_round_n_draft_slots():
    """formb193b: the probe indexed the draft KV pool with the buffer's CURRENT contents -- round N+1's GLOBAL slots
    (the chained draft had rewritten it) -- and the out-of-bounds gather killed the card. Now: round N's global slots (cloned
    before the stretch), translated through the mapper, every index checked on the host against the tensor it indexes."""
    import types

    import torch

    from flliper.srt.speculative import formhp_cxx_tail as ct

    m = types.SimpleNamespace(map=torch.tensor([0, 5, -1, 9, 3, 12, 7], dtype=torch.int32))
    pool = types.SimpleNamespace(k_buffer=[torch.zeros(10, 2, 4)], v_buffer=[torch.zeros(10, 2, 4)])
    md = types.SimpleNamespace(mamba_cache_indices=torch.tensor([2, 40, -1]))
    lab = types.SimpleNamespace(forward_metadata=md, req_to_token_pool=types.SimpleNamespace(
        get_speculative_mamba2_params_all_layers=lambda: types.SimpleNamespace(temporal=torch.zeros(3, 6, 1))))
    hl = types.SimpleNamespace(linear_attn_backend=lab)
    w = types.SimpleNamespace(_solo_pool_mapper=m, draft_model_runner=types.SimpleNamespace(token_to_kv_pool=pool),
                              target_worker=types.SimpleNamespace(model_runner=types.SimpleNamespace(attn_backend=hl)))
    t = ct.CxxTail.__new__(ct.CxxTail)
    t.w = w
    batch = types.SimpleNamespace(mamba_track_indices=torch.tensor([5, 6]))
    c = types.SimpleNamespace(batch=batch)
    glocs = torch.tensor([[1, 2, 3, 4], [5, 6, 0, 100000]], dtype=torch.int64)  # 100000: a global id far past the map
    kv, mamba, notes = ct.CxxTail._probe_rows(t, c, glocs)
    # map: 1->5, 2->-1 (dropped), 3->9, 4->3, 5->12 (>= 10 pool rows: dropped), 6->7, 0->0 (hole: dropped), 100000 dropped
    assert kv == [5, 9, 3, 7] and notes == []
    assert mamba == [2, 5]  # 40 >= 6 slots, -1, 6 >= 6: dropped on the host


def test_key_takes_narrow_windows_and_sampling_only_with_the_round_rng(monkeypatch):
    import types

    import torch

    from flliper.srt.speculative import formhp_cxx_tail as ct
    from flliper.srt.speculative import formhp_round_rng as rrng

    class _Seg:
        on = True

    st = types.SimpleNamespace(mode="armed")
    m = types.SimpleNamespace(sync_free=True)
    w = types.SimpleNamespace(_solo_is_shadow=False, _selector_sample=None, _solo_pool_mapper=m,
                              _draft_sampler=types.SimpleNamespace(rng=object()))
    w.__dict__.update(_accept_tail_mode=True, _draft_chain=st, _selacc_seg=_Seg())
    t = ct.CxxTail.__new__(ct.CxxTail)
    t.w = w
    greedy = types.SimpleNamespace(is_all_greedy=True)
    samp = types.SimpleNamespace(is_all_greedy=False, need_top_k_sampling=True, need_top_p_sampling=False,
                                 need_min_p_sampling=True)
    batch = types.SimpleNamespace(has_grammar=False, return_logprob=False, return_hidden_states=False, mamba_track_indices=None,
                                  seq_lens=torch.zeros(2))
    lo = types.SimpleNamespace(next_token_logits=torch.zeros(1))

    def ctx(si, ak=None):
        return ct.RoundCtx(batch=batch, bs=2, prefix_lens=None, seq_lens_pre_verify=None, on_publish=None,
                           draft_input=types.SimpleNamespace(max_top_k=20, uniform_top_k_value=None), logits_output=lo,
                           sampling_info=si, vocab_target_predict=None, grammar_vocab_mask=None, ak_widths=ak,
                           seq_lens_cpu_ready=lambda: None)

    assert t._key(ctx(greedy)) == ((2, False, 0, False, None), "")
    assert t._key(ctx(greedy, ak=[3, 8])) == ((2, False, 0, True, None), "")
    monkeypatch.setattr(rrng, "active", lambda dev: None)
    assert t._key(ctx(samp)) == (None, "sampling_rng_off")
    monkeypatch.setattr(rrng, "active", lambda dev: object())
    assert t._key(ctx(samp)) == (None, "sampling_plain")
    w._selector_sample = ("cand", "q")
    assert t._key(ctx(samp)) == ((2, False, 0, False, (True, False, True, 20, None)), "")
    w._draft_sampler = types.SimpleNamespace(rng=None)
    assert t._key(ctx(samp)) == (None, "sampling_draft_rng")
    assert ct._key_str((2, False, 0, True, (True, False, True, 20, None))) == \
        "bs2/track=False/interval=0/narrow/sampling=True,False,True,20,None"


def test_armed_sampling_narrow_round_restores_the_stretchs_host_effects(monkeypatch):
    import functools
    import types

    import torch

    from flliper.srt.speculative import dflash_draft_chain as dc
    from flliper.srt.speculative import formhp_cxx_tail as ct

    class _Mapper:
        _epoch, _alloc_ub_total, _host_free_lb = 7, 0, 10_000

        def _drain_pending(self):
            pass

        def _poll_snapshot(self):
            pass

    class _Res:
        status = rl.DONE

    class _Eng:
        def run_command(self, pid, rnd, timeout_s=0):
            return _Res()

    class _Rec:
        applied = 0

        def apply_host_sets(self):
            _Rec.applied += 1

    st = dc.DraftChainState.__new__(dc.DraftChainState)
    st.pending, st.launched, st.mode = None, 0, "armed"
    ak = types.SimpleNamespace(arm=types.SimpleNamespace(armed=True), narrowed=True)
    w = types.SimpleNamespace(block_size=8, _solo_pool_mapper=_Mapper(), _fwd_seq=3, _selector_sample=None,
                              _release_target_context_hidden=lambda lo: None)
    w.__dict__.update(_draft_chain=st, _formhp_adaptive_k_rt=ak)
    t = ct.CxxTail(w)
    t.engine = _Eng()
    t.ring = ct.ResultRing(block=8, ring=8, backend="mmap")
    try:
        bs = 1
        outs = tuple(torch.zeros(n, dtype=d) for n, d in ((8, torch.int64), (1, torch.int32), (1, torch.int64), (1, torch.int32),
                                                          (1, torch.int64), (1, torch.int64)))
        sel = ("cand-view", "q-view")
        e = ct.Entry(key=(1, False, 0, True, (True, False, False, None, None)), state="armed", pid=0, outs=outs,
                     rec=_Rec(), selector_after=sel)
        e.statics = [torch.zeros(1, dtype=torch.int64) for _ in range(4)]
        batch = types.SimpleNamespace(req_pool_indices=torch.tensor([4]), seq_lens=torch.tensor([9]), reqs=[object()],
                                      mamba_track_indices=None)
        fm = types.SimpleNamespace(_publish_fresh=False, publish=lambda *a: None)
        c = ct.RoundCtx(batch=batch, bs=bs, prefix_lens=torch.tensor([9]), seq_lens_pre_verify=torch.tensor([9]),
                        on_publish=functools.partial(fm.publish, batch.req_pool_indices), draft_input=None, logits_output="LO",
                        sampling_info=None, vocab_target_predict=None, grammar_vocab_mask=None, ak_widths=[3],
                        seq_lens_cpu_ready=None)
        monkeypatch.setattr(t, "_gates", lambda e, c: "")
        t._engine_round(e, c)
        assert ak.arm.armed is False and ak.narrowed is False  # the accept's after_accept, host half
        assert w._selector_sample is sel and st.pending.selector_sample is sel  # the next round consumes the chained sample
        assert _Rec.applied == 1
    finally:
        t.ring.close()


def test_a_recording_that_invalidated_its_capture_stops_the_stage(monkeypatch):
    # formhp-cxxbadtok-1101: the stage-off rule holds WITHOUT the chain token guard (the -1 embedding fault could kill the rank)
    monkeypatch.setenv("FLLIPER_FORMHP_CHAIN_TOKEN_GUARD", "0")
    import types

    from flliper.srt.speculative import formhp_cxx_tail as ct

    t = ct.CxxTail(types.SimpleNamespace(block_size=8))
    e1 = ct.Entry(key=(1, True, 256, False, None))
    t._record_failed(e1, types.SimpleNamespace(failed="RecordUnsupported: x at a.py:1 f", capture_error=None), RuntimeError())
    # formhp-cxxoff-1101b (formb230b/c deaths): any failed self-test -- a clean recording failure too -- turns the stage off
    assert e1.state == "dead" and "a.py:1" in e1.dead
    assert t.disabled is not None and "no further key is recorded" in t.disabled
    e2 = ct.Entry(key=(6, True, 256, False, None))
    t._record_failed(e2, types.SimpleNamespace(failed="RuntimeError: y at b.py:2 g",
                                               capture_error="AcceleratorError: operation failed"), RuntimeError())
    assert e2.state == "dead" and "capture_end: AcceleratorError" in e2.dead
    assert t.disabled is not None and "pool retired" in t.disabled


def test_recordings_are_booked_and_measured_on_every_path(monkeypatch):
    """Rule 29.10. + Q1 M3: the recordings are a host post-pool item while stage TAIL is on; every recording (pass AND fail) is
    measured -- torch reserved growth and the driver's free-memory drop (graph exec instantiation is outside torch) -- plus the
    per-key statics / outputs summed over keys; the key count is in the line; past the booking a named line, never a gate."""
    import types

    import torch

    from flliper.srt import formhp_plan as fp
    from flliper.srt.speculative import formhp_cxx_tail as ct

    monkeypatch.delenv("FLLIPER_FORMHP_CXXLOOP", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_CXXLOOP_TAIL", raising=False)
    assert fp.host_post_pool_items_mib()[fp.CXXLOOP_RECORD_ITEM] == fp.cxxloop_record_pool_mib() > fp.CXXLOOP_RECORD_POOL_MIB == 8     # (how much: test_formhp_recordings_book_1224)
    monkeypatch.setattr(fp, "cxxloop_record_pool_mib", lambda: 8)
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_TAIL", "0")
    assert fp.CXXLOOP_RECORD_ITEM not in fp.host_post_pool_items_mib()
    t = ct.CxxTail(types.SimpleNamespace(block_size=8))
    e = ct.Entry(key=(1, True, 256, False, None), pid=0, program=object())
    e.statics = [torch.zeros(1 << 18, dtype=torch.int32)]  # 1 MiB of per-key statics
    t.entries[e.key] = e
    monkeypatch.setattr(ct, "_mem_snapshot", lambda: (10 << 20, 100 << 20))
    t._book_pool((7 << 20, 104 << 20), e)  # torch +3, driver +4 (the exec instantiation is the extra MiB)
    assert t.pool_mib == 4.0
    assert "torch +3.0, driver +4.0" in t.last_pool_line and "keyed_mib=1.00" in t.last_pool_line
    assert "total=5.0" in t.last_pool_line and f"keys=1/{rl.MAX_PROGRAMS}" in t.last_pool_line
    warned = []
    monkeypatch.setattr(t, "_name_once", lambda tag, msg, *a, **k: warned.append(tag))
    t._book_pool((10 << 20, 104 << 20), None)  # a failed recording counts the same way
    assert t.pool_mib == 8.0 and warned == ["pool_over"]  # 8 + 1 keyed > 8 booked


class _HarnessMapper:
    _epoch, _alloc_ub_total, _host_free_lb = 5, 0, 1 << 30

    def _drain_pending(self):
        pass


def _selftest_harness(monkeypatch, *, overwrite_slots=True):
    """A CxxTail whose _selftest runs on fakes up to the probe (host state / fingerprint stubbed)."""
    import types

    import torch

    from flliper.srt.speculative import formhp_cxx_tail as ct

    buf = torch.arange(64, dtype=torch.int64).view(8, 8) + 1000
    w = types.SimpleNamespace(block_size=8, _solo_pool_mapper=_HarnessMapper(), _draft_verify_out_cache_loc_buf=buf)
    t = ct.CxxTail(w)
    monkeypatch.setattr(t, "_host_state", lambda: {})
    monkeypatch.setattr(t, "_restore", lambda s: None)
    monkeypatch.setattr(t, "_fingerprint", lambda c: ())
    batch = types.SimpleNamespace(reqs=[types.SimpleNamespace(rid="r1")])
    c = types.SimpleNamespace(bs=1, batch=batch, prefix_lens=None, seq_lens_pre_verify=None, on_publish=None,
                              logits_output=types.SimpleNamespace(hidden_states="H"))
    out = (torch.zeros(1, 8, dtype=torch.int64), torch.ones(1, dtype=torch.int32), torch.tensor([9]),
           types.SimpleNamespace(bonus_tokens=torch.tensor([3]), new_seq_lens=torch.tensor([9])))

    def py_tail(*a):
        if overwrite_slots:
            buf[:1].fill_(-77)  # the chained draft of N+1 rewrites the slot buffer (formb193b)
        return out

    return t, c, py_tail, out, buf


def test_selftest_clones_round_n_slots_before_the_stretch_and_needs_compared_state(monkeypatch):
    """Q1 S1 (kills Mu2: clone after the stretch) + M2: the probe gets round N's slots as they were BEFORE the stretch; and a probe
    without draft KV rows / mamba slots kills the key before any recording or engine run."""
    import torch

    from flliper.srt.speculative import formhp_cxx_tail as ct

    t, c, py_tail, out, buf = _selftest_harness(monkeypatch)
    want = buf[:1].clone()
    seen = {}

    def probe_rows(c_, glocs):
        seen["glocs"] = glocs.clone()
        return [], [4], []

    monkeypatch.setattr(t, "_probe_rows", probe_rows)
    monkeypatch.setattr(t, "_probe", lambda *a: {"out_tokens": torch.zeros(8)})
    monkeypatch.setattr(t, "_record_and_test", lambda *a: (_ for _ in ()).throw(AssertionError("recorded without state")))
    e = ct.Entry(key=(1, False, 0, False, None))
    assert t._selftest(e, c, py_tail) is out
    assert torch.equal(seen["glocs"], want) and not torch.equal(seen["glocs"], buf[:1])
    assert e.state == "dead" and "no state to compare (draft KV rows 0, mamba slots 1)" in e.dead
    # a probe error / a note kills the same way
    e2 = ct.Entry(key=(1, False, 0, False, None))
    monkeypatch.setattr(t, "_probe_rows", lambda c_, g: ([7], [4], ["mamba slots n/a (x)"]))
    t._selftest(e2, c, py_tail)
    assert e2.state == "dead" and "mamba slots n/a" in e2.dead


def test_engine_mismatch_restores_the_rng_word_stops_the_stage_and_names_the_requests(monkeypatch, caplog):
    """Q1 M4 + S6: after an engine run that does not match (or broke off), the RNG word goes back to the Python run's end, the
    stage stops, the requests are named, and every program slot is emptied."""
    import logging
    import types

    import torch

    from flliper.srt.speculative import formhp_cxx_tail as ct

    t, c, *_ = _selftest_harness(monkeypatch)

    class _Rng:
        counter = torch.tensor([17])

        def restore(self, w):
            self.counter = w.clone()

    class _Eng:
        def __init__(self):
            self.progs = {}

        def set_program(self, pid, prog):
            self.progs[pid] = len(prog.ops)

    t.engine = _Eng()
    rng = _Rng()
    e = ct.Entry(key=(1, False, 0, False, None), pid=2, rec=object(), program=object(), outs=(1,))
    other = ct.Entry(key=(2, False, 0, False, None), pid=3, rec=object(), program=object(), outs=(1,))
    t.entries = {e.key: e, other.key: other}
    with caplog.at_level(logging.ERROR):
        t._overwritten(e, c, rng, torch.tensor([12]), "engine != python: x")
    assert int(rng.counter) == 12 and t.disabled is not None and e.state == "dead"
    assert "SELFTEST STATE OVERWRITTEN" in caplog.text and "rids=['r1']" in caplog.text
    assert t.engine.progs == {2: 0, 3: 0} and e.rec is None and other.program is None and other.outs is None


def test_pool_retire_anywhere_in_the_recording_stops_the_stage_and_the_join_never_raises(monkeypatch):
    """Q1 M1: a capture recovery in nested() / engine_ops() / a begin retires a pool but arrives as an ordinary exception; the
    retirement count decides. The side-stream join after a recording never raises (the cause is kept) and is skipped when the
    recovery replaced the side stream."""
    import types

    from flliper.srt.layers.attention import formhp_commit_graph as cg
    from flliper.srt.speculative import formhp_cxx_tail as ct
    from flliper.srt.speculative import formhp_round_record as rr

    dp = cg._DevicePool()
    monkeypatch.setitem(cg._TorchGraph._pools, 0, dp)
    assert rr.pool_retired(0) == 0
    dp.retired = 2
    assert rr.pool_retired(0) == 2 and rr.pool_retired(99) == 0
    t = ct.CxxTail(types.SimpleNamespace(block_size=8))
    e = ct.Entry(key=(1, True, 256, False, None))
    t._record_failed(e, types.SimpleNamespace(failed="RuntimeError: boom at x.py:3 nested", capture_error=None), RuntimeError(),
                     retired=True)
    assert t.disabled is not None and "pool retired" in t.disabled

    class _S:
        def __init__(self, fail=False):
            self.fail, self.waits = fail, 0

        def wait_stream(self, other):
            if self.fail:
                raise RuntimeError("operation not permitted when stream is capturing")
            self.waits += 1

    r = rr.Recorder.__new__(rr.Recorder)
    r._dev_index, r.join_error = 0, None
    r._side, r._cur = _S(), _S(fail=True)
    monkeypatch.setitem(cg._TorchGraph._streams, 0, r._side)
    r._join_side(True)  # raises inside: kept, not thrown
    assert "operation not permitted" in r.join_error
    r2 = rr.Recorder.__new__(rr.Recorder)
    r2._dev_index, r2.join_error, r2._side, r2._cur = 0, None, _S(), _S()
    r2._join_side(True)  # the device's side stream is another object now: replaced by a recovery
    assert r2._cur.waits == 0 and "replaced" in r2.join_error
    r2._join_side(False)


def test_a_recaptured_nested_graph_forces_a_new_recording(monkeypatch):
    """Q1 S5: the owner of a nested graph (draft graph backend, commit / segment graph) recaptured it -- the armed key gives its
    program back and records again instead of launching the old exec."""
    import types

    import torch

    from flliper.srt.speculative import dflash_draft_chain as dc
    from flliper.srt.speculative import formhp_cxx_tail as ct

    m = types.SimpleNamespace(_on_owner_stream=lambda: True, _in_exact=False, _host_free_lb=1 << 30)
    w = types.SimpleNamespace(block_size=8, _solo_pool_mapper=m, draft_window_size=2048, _draft_chain_struct=lambda b, r: None)
    t = ct.CxxTail(w)
    monkeypatch.setattr(dc, "gate_launch", lambda **k: None)
    monkeypatch.setattr(t, "_fingerprint", lambda c: ("fp",))
    owners = {"g": "old"}
    rec = types.SimpleNamespace(plan_sigs=[], nested_owners=[(lambda: owners["g"], "old")])
    e = ct.Entry(key=(1, False, 0, False, None), state="armed", pid=-1, rec=rec, fingerprint=("fp",))
    c = types.SimpleNamespace(bs=1, batch=types.SimpleNamespace(seq_lens_cpu=None), draft_input=types.SimpleNamespace(nxt_kv_lens_cpu=None),
                              seq_lens_cpu_ready=None)
    t._stream_handle = None
    t._stream_handle = 0
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: types.SimpleNamespace(cuda_stream=0))
    assert t._gates(e, c) == ""
    owners["g"] = "new"
    assert t._gates(e, c) == "nested_graph" and e.state == "warm" and e.rec is None


def test_sampling_key_refuses_a_greedy_transition_round(monkeypatch):
    """Q1 S8: a greedy batch that still carries a selector sample is no sampling key (selector_after never crosses over)."""
    import types

    import torch

    from flliper.srt.speculative import formhp_cxx_tail as ct
    from flliper.srt.speculative import formhp_round_rng as rrng

    class _Seg:
        on = True

    w = types.SimpleNamespace(_selector_sample=("cand", "q"), _draft_sampler=types.SimpleNamespace(rng=object()))
    w.__dict__["_selacc_seg"] = _Seg()
    t = ct.CxxTail.__new__(ct.CxxTail)
    t.w = w
    monkeypatch.setattr(rrng, "active", lambda dev: object())
    c = types.SimpleNamespace(sampling_info=types.SimpleNamespace(is_all_greedy=True), batch=types.SimpleNamespace(seq_lens=torch.zeros(1)),
                              draft_input=None)
    assert t._sampling_key(c) == (None, "sampling_transition")


# ---------------------------------------------------------------------------------------------------------------------------------
# U4b R1 groundwork: the Form B window's replay hooks in two halves (device=False = host half for an engine-issued replay)
# ---------------------------------------------------------------------------------------------------------------------------------
def _window_fake(monkeypatch, calls):
    import types

    from flliper.srt import formhp_graph_window as gw

    class _Cur:
        round = 41

        def expect(self, *a):
            calls.append("expect")

        def advance_round(self):
            calls.append("advance")
            self.round += 1

    class _WL:
        sim = False
        replay_event = "replay-ev"

        def pre(self, r, dry):
            calls.append(("wl.pre", r, dry))
            return True

        def post(self):
            calls.append("wl.post")
            return True

    class _State:
        dry = False

        def clear_dry(self):
            calls.append("clear_dry")

        def set_round(self, r):
            calls.append(("set_round", r))

    class _Clock:
        def before_replay(self, r):
            calls.append("clock.before")

        def after_replay(self):
            calls.append("clock.after")

    class _HostClock:
        def begin_window(self, r, rows):
            calls.append("hostclock.begin")

        def end_window(self):
            calls.append("hostclock.end")

    w = gw.FormhpGraphRuntime.__new__(gw.FormhpGraphRuntime)
    w.rt = types.SimpleNamespace(_cursor=_Cur(), hostclock=_HostClock(), after_layer0=lambda: calls.append("layer0"),
                                 replay_done_event=None)
    w._wl, w._wl_tried = _WL(), True
    w.state = _State()
    w.clock = _Clock()
    w.stats = types.SimpleNamespace(_pending=False, snapshot_async=lambda: calls.append("snapshot"))
    w.rounds_replayed = 0
    w.check_tier_map_unmoved = lambda: calls.append("tiermap")
    w.check_peers_alive = lambda why: calls.append("peers")
    w.drain = lambda consume=True: calls.append("drain")
    w._zc_announce = lambda r, live=False: calls.append(("announce", r))
    w._round_start = lambda defer_grant=False: calls.append("tick")
    w._release_grant = lambda: calls.append("grant")
    w.consume_pending = lambda: calls.append("consume")
    monkeypatch.setattr(gw, "_hc_clock", lambda when, r=0: calls.append(f"hc.{when}"))
    monkeypatch.setattr(gw._round_gate, "leave", lambda: calls.append("gate.leave"))
    return w


def test_window_hooks_host_half_is_the_full_hook_minus_its_stream_work(monkeypatch):
    full, host = [], []
    w = _window_fake(monkeypatch, full)
    w.before_replay(8)
    w.after_replay()
    w2 = _window_fake(monkeypatch, host)
    assert w2.engine_round_ok() is None
    w2.before_replay(8, device=False)
    w2.after_replay(device=False)
    device_only = {("wl.pre", 41, False), "clock.before", "hc.before", "clock.after", "hc.after", "wl.post"}
    assert [c for c in full if c not in device_only] == host  # same host steps, same order
    assert all(c in full for c in device_only)
    assert w2.rt.replay_done_event == "replay-ev" and w2.stats._pending is True and w2.rt._cursor.round == 42
    w2.state.dry = True
    assert w2.engine_round_ok() == "window_dry"
    w2._wl = None
    assert w2.engine_round_ok() == "no_window_launcher"


def test_window_launcher_engine_ops_mirror_fwl_pre_and_post():
    import types

    import torch

    from flliper.srt.layers.moe import formhp_window_launch as wlm

    wl = wlm.WindowLauncher.__new__(wlm.WindowLauncher)
    wl.sim = False
    wl._d_state = torch.zeros(4, dtype=torch.int64)
    wl.replay_event = types.SimpleNamespace(cuda_event=0x11)
    wl.stats_event = types.SimpleNamespace(cuda_event=0x12)
    wl._snaps = [(1000, 2000, 64), (3000, 4000, 8)]
    wl._zero = (5000, 96)
    pre = wl.engine_ops_pre(word_host=7000, round_base=-3, ring=8)
    assert [o.kind for o in pre] == [rl.OP_STAGE64, rl.OP_H2D]
    assert pre[0].b == (-3) & 0xFFFFFFFFFFFFFFFF and pre[0].flags == rl.F_RING_A | rl.F_ROUND_VALUE
    assert pre[1].a == wl._d_state.data_ptr() and pre[1].n == 8 and pre[1].flags == rl.F_RING_B  # d_state[ROUND] = word 0
    post = wl.engine_ops_post()
    assert [(o.kind, o.a, o.b, o.n) for o in post] == [
        (rl.OP_RECORD, 0x11, 0, 0), (rl.OP_D2H, 1000, 2000, 64), (rl.OP_D2H, 3000, 4000, 8), (rl.OP_MEMSET32, 5000, 0, 96),
        (rl.OP_RECORD, 0x12, 0, 0)]
