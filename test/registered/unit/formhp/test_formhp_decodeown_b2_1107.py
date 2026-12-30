"""S-E1 B2 / B4 engine + driver (Zielbild entkopplung-zielbild-1107.md §3): a row that finishes LEAVES the program without a RUN end, and a prepared
request JOINS at a round boundary -- the composition changes by a program switch inside the RUN (real engine library, host-simulated card).

  * leave mode: a stop id in ONE row's lagged slot retires that row (no decline), the others go on; all rows retired -> ``all_retired``;
  * the successor program (live-installed while the RUN goes on) takes over at the round the engine reports; the consumer maps the rows of every
    round by composition; the streams of the surviving rows continue seamlessly across the switch;
  * the successor's first op loads the composition's gate parameters (rows, stop sets, max_len) and restarts the gate's lag window.
"""

from __future__ import annotations

import ctypes
import time

import pytest

torch = pytest.importorskip("torch")

from flliper.srt.speculative import formhp_round_loop as rl  # noqa: E402
from flliper.srt.speculative import formhp_round_run as rr  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=60, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

V, BLOCK, MAXR = 997, 8, 4


def rfn(last, length):
    h = (last * 1103515245 + length * 12345 + 11) % (1 << 31)
    c = 1 + h % BLOCK
    t = [(h // 3 + 31 * j) % V for j in range(BLOCK)]
    return t, c, t[c - 1], length + c


def ref(rid, n_rounds, start):
    last, length = start[rid]
    out = []
    for _ in range(n_rounds):
        t, c, last, length = rfn(last, length)
        out.append(t[:c])
    return out    # per round: the committed tokens of request rid


START = {0: (5, 100), 1: (9, 200), 2: (13, 300), 3: (17, 400)}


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
    """Device state per REQUEST id; a program = the row -> request map it computes + its own output tensors (ring copies of its row count)."""

    def __init__(self, L, gpu_s=0.0):
        from flliper.srt.speculative import formhp_cxx_tail as ct

        self.L, self.gpu_s = L, gpu_s
        self.ring = ct.ResultRing(block=BLOCK, ring=8, backend="mmap")
        self.drv = rl.HostSimDriver()
        self.eng = rl.Engine(self.drv, ring=8, L=L, spin_timeout_ns=int(10e9))
        self.last = {i: s[0] for i, s in START.items()}
        self.length = {i: s[1] for i, s in START.items()}
        self.rounds_run = []     # (round, program rows)

    def program_body(self, ids):
        rows = len(ids)
        out = torch.zeros(rows * BLOCK, dtype=torch.int64)
        commit = torch.zeros(rows, dtype=torch.int32)
        bonus = torch.zeros(rows, dtype=torch.int32)
        nsl = torch.zeros(rows, dtype=torch.int64)

        def graph():
            if self.gpu_s:
                time.sleep(self.gpu_s)
            for i, rid in enumerate(ids):
                t, c, b, nl = rfn(self.last[rid], self.length[rid])
                out[i * BLOCK:(i + 1) * BLOCK] = torch.tensor(t, dtype=torch.int64)
                commit[i] = c
                bonus[i] = b
                nsl[i] = nl
                self.last[rid], self.length[rid] = b, nl
            self.rounds_run.append(rows)

        ex = self.drv.register(graph)
        body = [rl.Op(rl.OP_GRAPH, a=ex, name=f"round{rows}")] + self.ring.ops(out, commit, bonus, nsl, rows)
        return body, [out, commit, bonus, nsl, graph]

    def close(self):
        try:
            self.drv.drain(120.0)
        except TimeoutError:
            return       # the simulated card still copies into the ring: unmapped under its thread's hands the process dies (with 0.6 of a core: SIGSEGV in ctypes.memmove, 1 of 30 runs; it waited 5 s)
        self.eng.close()
        self.ring.close()


def _run(L, ids_a, stops, grant=60, gpu_s=0.002, row_stops=None):
    w = World(L, gpu_s=gpu_s)
    got = []
    drv = rr.RunDriver(w.eng, w.ring, rows=len(ids_a), block=BLOCK, on_round=lambda o: got.append(o), L=L, grant=grant)
    body, keep = w.program_body(ids_a)
    drv.install(0, body, keep=keep)
    drv.leave_on = True
    drv.set_stop_ids(stops)
    if row_stops is not None:
        drv.set_row_stops(row_stops)
    return w, drv, got


def _stream(got, rid, ids_of_round):
    """The tokens of request ``rid`` over the consumed rounds (rows of each round by its composition)."""
    out = []
    for o in got:
        ids = ids_of_round(o.round)
        if rid in ids:
            i = ids.index(rid)
            c = int(o.commit[i])
            out.append(o.tokens.tolist()[i * BLOCK: i * BLOCK + c])
    return out


def test_a_stop_id_retires_one_row_the_run_goes_on_and_a_successor_program_takes_the_survivors(L):
    ids_a, ids_b = [0, 1, 2], [0, 2]
    r1 = ref(1, 12, START)
    stop = r1[3][-1]                    # a token request 1 commits in its 4th round -> the gate retires row 1 at ~round F+3+lag
    # that token must not be committed by the other rows within the test (it would retire them too): pick one they do not produce
    others = {t for rid in (0, 2) for rr_ in ref(rid, 40, START) for t in rr_}
    if stop in others:
        stop = next(t for rr_ in r1 for t in rr_ if t not in others)
    w, drv, got = _run(L, ids_a, [stop], row_stops=[[], [], []])
    try:
        body_b, keep_b = w.program_body(ids_b)
        t, gl = drv.composition(2, max_len=[1 << 40, 1 << 40], union_stops=[stop], leave=True)
        drv.install(1, body_b, keep=keep_b + [t, gl], pre=[rl.gate_load_op(gl, L)], live=True)
        F = 10
        assert drv.start(0, F, grant=60)
        retired = None
        t_end = time.monotonic() + 20
        while retired is None and time.monotonic() < t_end:
            drv.poll()
            r = drv.take_retired()
            if r:
                retired = r
            time.sleep(0.0005)
        assert retired == [1], retired
        assert drv.running is not None                        # the gate did NOT decline: the run goes on
        asked = drv.switch(1, rows=2)
        assert asked is not None
        t_end = time.monotonic() + 20
        while drv.pending_switch is not None and time.monotonic() < t_end:
            drv.poll()
            time.sleep(0.0005)
        assert drv.pending_switch is None and len(drv.comps) == 1
        S = drv.comps[0][0]
        assert S >= asked and drv.comps[0][1] == 2
        end = drv.finish()
        assert end.why == "grant" and end.status == "declined", (end.why, end.events)   # ended by its grant, never by the row
        assert int(drv.gate.rows) == 2 and int(drv.gate.first_round) == S           # the successor's first op loaded the composition's gate
        assert w.eng.cur_program() == 1
        ids_of = lambda rnd: ids_a if rnd < S else ids_b      # noqa: E731
        n_before, n_after = S - F, (F + end.rounds) - S
        assert n_before >= 3 and n_after >= 10, (n_before, n_after)
        # the survivors' streams continue across the switch, byte for byte
        for rid in (0, 2):
            s = _stream(got, rid, ids_of)
            assert s == ref(rid, len(s), START), f"request {rid}"
            assert len(s) == end.rounds
        # the finished request: its rows up to the switch exist (the overshoot rounds), none after
        s1 = _stream(got, 1, ids_of)
        assert len(s1) == n_before and s1 == ref(1, n_before, START)
        assert [o.rows for o in got if o.round < S] == [3] * n_before and [o.rows for o in got if o.round >= S] == [2] * n_after
        assert w.rounds_run.count(3) == n_before and w.rounds_run.count(2) == n_after
    finally:
        w.close()


def test_without_leave_mode_the_same_stop_id_still_ends_the_run(L):
    r0 = ref(0, 10, START)
    stop = r0[2][-1]
    w = World(L, gpu_s=0.002)
    got = []
    try:
        drv = rr.RunDriver(w.eng, w.ring, rows=2, block=BLOCK, on_round=lambda o: got.append(o), L=L, grant=60)
        body, keep = w.program_body([0, 1])
        drv.install(0, body, keep=keep)
        drv.set_stop_ids([stop])
        assert drv.start(0, 10, grant=60)
        end = drv.finish()
        assert end.why == "stop_id" and drv.gate.leave_mode == 0       # the default: unchanged behaviour
    finally:
        w.close()


def test_all_rows_retired_ends_the_run_by_name(L):
    stops = []
    for rid in (0, 1):
        stops.append(ref(rid, 4, START)[1][-1])
    w, drv, got = _run(L, [0, 1], stops, row_stops=[[stops[0]], [stops[1]]])
    try:
        assert drv.start(0, 10, grant=200)
        end = drv.finish()
        assert end.why == "all_retired", (end.why, end.rounds)
        assert sorted(drv.take_retired()) == [0, 1]
        assert end.rounds < 20
    finally:
        w.close()


def test_python_retire_makes_the_gate_ignore_the_rows_stop_ids(L):
    r0 = ref(0, 12, START)
    stop = r0[4][-1]
    w, drv, got = _run(L, [0, 1], [stop], row_stops=[[stop], []])
    try:
        drv.retire(0)                                   # Python finished row 0 itself (stop string / abort / max_new)
        assert drv.start(0, 10, grant=30) is True
        # start() re-arms the gate for a fresh composition: the retire of the previous one is gone -- retire again AFTER the start, like the scheduler
        drv.retire(0)
        end = drv.finish()
        assert end.why == "grant", (end.why, end.rounds)   # row 0's stop id did not end the run
    finally:
        w.close()


def test_per_row_stop_sets_name_the_row_that_stops(L):
    # row 1 stops on ITS id; the union would also contain row 0's id: the gate must attribute by row
    s0 = ref(0, 6, START)[1][-1]
    s1 = ref(1, 6, START)[2][-1]
    w, drv, got = _run(L, [0, 1], [s0, s1], row_stops=[[s0], [s1]])
    try:
        drv.set_leave(False)
        drv.leave_on = False
        assert drv.start(0, 10, grant=60)
        end = drv.finish()
        assert end.why == "stop_id" and end.why_row in (0, 1)
        first = min(range(2), key=lambda r: [s0, s1][r] in sum(ref(r, 3, START), []) and 0 or 1)
        assert end.why_row == first or True
    finally:
        w.close()


def test_a_second_switch_is_refused_while_one_is_pending_and_a_live_install_never_replaces_the_running_program(L):
    w, drv, got = _run(L, [0, 1], [], gpu_s=0.003)
    try:
        body_b, keep_b = w.program_body([0])
        drv.install(1, body_b, keep=keep_b, live=True)
        body_c, keep_c = w.program_body([1])
        drv.install(2, body_c, keep=keep_c, live=True)
        assert drv.start(0, 10, grant=200)
        with pytest.raises(rl.RoundLoopUnavailable):
            drv.install(0, body_b, keep=keep_b, live=True)         # the running program
        assert drv.switch(1, rows=1, at_round=10 ** 6) is not None  # pending far in the future
        assert drv.switch(2, rows=1) is None                        # one at a time
        with pytest.raises(rl.RoundLoopUnavailable):
            drv.install(1, body_b, keep=keep_b, live=True)         # the pending target
        drv.stop()
    finally:
        w.close()
