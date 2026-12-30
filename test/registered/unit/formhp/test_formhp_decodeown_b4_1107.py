"""S-E1 B2/B3/B4 scheduler wiring over the REAL ``Scheduler.event_loop_overlap`` + the real engine / RunDriver (host-simulated card): a finished request
LEAVES and a prepared request JOINS by a program switch inside the RUN, the KV release waits in the release list until the card completed the row's last
round, GL-5 holds an admission that may hit a deferred prefix, a refused switch ends the RUN as before. The worker that composes the successor programs is a
simulation (the real DfRun composer needs a card session: statics / selacc / PLE must become stream-safe program ops)."""

from __future__ import annotations

import collections
import importlib.util
import logging
import os
import sys
import threading
import types

import pytest

torch = pytest.importorskip("torch")

from flliper.srt.speculative import formhp_decodeown as fdo  # noqa: E402
from flliper.srt.speculative import formhp_round_loop as rl  # noqa: E402
from flliper.srt.speculative import formhp_round_run as rr  # noqa: E402
from flliper.srt.speculative import formhp_round_run_sched as rs  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=90, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


def _load(name, fname):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), fname)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


B2 = _load("_b2_world", "test_formhp_decodeown_b2_1107.py")
BLOCK, START = B2.BLOCK, B2.START


@pytest.fixture(scope="module")
def L():
    return rl.lib()


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_RUN", "1")
    rr.reset_for_tests()
    rs.reset_for_tests()
    fdo.DEFER["list"] = None
    yield
    rr.reset_for_tests()
    rs.reset_for_tests()
    fdo.DEFER["list"] = None


class FMode:
    name = "DECODE"

    def is_decode(self):
        return True

    def is_extend(self):
        return False

    def is_idle(self):
        return False


class Req:
    def __init__(self, rid, max_tokens, prompt=None):
        self.rid, self.max_tokens, self.out = rid, max_tokens, []
        self.origin_input_ids = prompt if prompt is not None else [rid * 1000 + k for k in range(80)]
        self.fin_handled = False

    def finished(self):
        return len(self.out) >= self.max_tokens


class Batch:
    def __init__(self, reqs):
        self.reqs = list(reqs)
        self.forward_mode = FMode()
        self.has_grammar = False
        self.return_logprob = False
        self.is_extend_in_batch = False

    def copy(self):
        return self

    def batch_size(self):
        return len(self.reqs)

    def __bool__(self):
        return bool(self.reqs)


class Worker3:
    """A simulated worker with the S-E1 contract: offer / result / end + ``cxxrun_switch`` (successor program composed and installed live)."""

    def __init__(self, world, L, refuse=None, with_switch=True):
        self.w, self.L, self.refuse = world, L, refuse
        self.round = 10
        self.driver = None
        self.pid = 1
        self.ends, self.switch_calls = [], []
        if with_switch:
            self.cxxrun_switch = self._switch

    def _driver(self, ids):
        drv = rr.RunDriver(self.w.eng, self.w.ring, rows=len(ids), block=BLOCK, on_round=lambda o: None, L=self.L, grant=100000)
        return drv

    def cxxrun_offer(self, batch):
        ids = [r.rid for r in batch.reqs]
        drv = self._driver(ids)
        body, keep = self.w.program_body(ids)
        drv.install(0, body, keep=keep)
        self.driver, self.pid = drv, 1
        return drv, 0, self.round, 100000

    def _switch(self, batch, dead, join):
        self.switch_calls.append((list(dead), bool(join)))
        if self.refuse:
            return self.refuse
        alive = [r for i, r in enumerate(batch.reqs) if i not in set(dead)] + (list(join.reqs) if join is not None else [])
        ids = [r.rid for r in alive]
        drv = self.driver
        body, keep = self.w.program_body(ids)
        t, gl = drv.composition(len(ids), max_len=[1 << 40] * len(ids), union_stops=[], leave=True)
        pid, self.pid = self.pid, self.pid + 1
        drv.install(pid, body, keep=keep + [t, gl], pre=[rl.gate_load_op(gl, self.L)], live=True)
        return types.SimpleNamespace(batch=Batch(alive), rows=len(ids), pid=pid, keep=[t, gl], left=[batch.reqs[i] for i in dead],
                                     joined=list(join.reqs) if join is not None else [])

    def cxxrun_result(self, batch, out):
        return types.SimpleNamespace(tokens=out.tokens.tolist(), commit=out.commit.tolist(), run=True, round=out.round, rows=out.rows)

    def cxxrun_end(self, batch, end):
        self.round = end.next_round
        self.ends.append(end)


class Stub:
    def __init__(self, worker, reqs, waiting_at=None, waiting_req=None, join_at=None, join_req=None, waiting_when=None):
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
        self.reqs = list(reqs)
        self.batch = Batch(self.reqs)
        self.processed = []
        self.released = []          # (rid, consumed round when the release RAN, rounds the row was in)
        self.waiting_when = waiting_when
        self.waiting_at, self.waiting_req, self.join_at, self.join_req = waiting_at, waiting_req, join_at, join_req
        self.done_waiting = self.done_join = False
        self.request_receiver = types.SimpleNamespace(recv_requests=self._recv)
        self.world_streams = {}

    def _idle_quiet_skip(self, recv):      # the loop asks this since formhp-z4d-1114; without it the loop's THREAD died and the test then missed its run
        from flliper.srt.managers.scheduler import Scheduler

        return Scheduler._idle_quiet_skip(self, recv)

    def _recv(self):
        n = sum(len(r.out) for r in self.reqs)
        if not self.done_waiting and ((self.waiting_at is not None and n >= self.waiting_at) or (self.waiting_when is not None and self.waiting_when(self))):
            self.done_waiting = True
            self.waiting_queue.append(self.waiting_req)
        if self.join_at is not None and not self.done_join and n >= self.join_at:
            self.done_join = True
            self.__dict__.setdefault("_cxxrun_join_q", collections.deque()).append(Batch([self.join_req]))
        return []

    def process_input_requests(self, recv):
        pass

    def _pdflip_d_ext_commit(self): pass
    def _dual_group_lane_tick(self): pass
    def _pdflip_d_ext_poll(self): pass
    def _pdflip_d_ext_resolve(self, batch): pass
    def _apply_war_barrier(self): pass
    def _pdflip_post_wake_pass_log(self, batch): pass
    def is_disable_overlap_for_batch(self, batch, last_batch=None): return False
    def launch_batch_sample_if_needed(self, batch_result, batch): pass
    def _dispatch_concurrent_spill(self, b): pass

    def on_idle(self):
        self.gracefully_exit = True

    def get_next_batch_to_run(self, running_batch=None, last_batch=None):
        self.waiting_queue.clear()
        alive = [r for r in self.reqs if not r.finished()]
        if self.join_req is not None and self.done_join and self.join_req not in self.reqs and not self.join_req.finished():
            pass
        if len(alive) != len(self.reqs):
            self.reqs = alive
            self.batch = Batch(alive)
        b = self.batch if self.batch.reqs else None
        return types.SimpleNamespace(running_batch=b, batch_to_run=b)

    def run_batch(self, batch):
        raise AssertionError("today's path must not run: the engine takes every decode batch")

    def _relay_forward_payload(self, fi, result):
        pass

    def process_batch_result(self, batch, result):
        w = self.model_worker
        for i, req in enumerate(batch.reqs):
            if req.finished():
                continue
            c = result.commit[i]
            req.out.extend(result.tokens[i * BLOCK: i * BLOCK + c][: req.max_tokens - len(req.out)])
            if req.finished() and not req.fin_handled:
                req.fin_handled = True
                drv = w.driver

                def rel(req=req, drv=drv):
                    self.released.append((req.rid, int(drv.consumed.value)))

                lst = fdo.DEFER["list"]
                if lst is not None and lst.covers(req):
                    lst.add(req, rel)
                else:
                    rel()
        self.processed.append((result.round, result.rows))


def _run(L, monkeypatch, reqs, gpu_s=0.003, **kw):
    from flliper.srt.managers.scheduler import Scheduler

    w = B2.World(L, gpu_s=gpu_s)
    worker = Worker3(w, L, refuse=kw.pop("refuse", None), with_switch=kw.pop("with_switch", True))
    s = Stub(worker, reqs, **kw)
    th = threading.Thread(target=Scheduler.event_loop_overlap, args=(s,), daemon=True)
    th.start()
    th.join(120.0)
    assert not th.is_alive(), "event_loop_overlap did not finish"
    w.close()
    return s, w, worker


def _ref_tokens(rid, n):
    out, last, length = [], START[rid][0], START[rid][1]
    while len(out) < n:
        t, c, last, length = B2.rfn(last, length)
        out.extend(t[:c])
    return out[:n]


def _ok(s):
    for r in s.reqs_all:
        assert r.out == _ref_tokens(r.rid, len(r.out)), f"request {r.rid} differs from the reference"


def test_a_finished_request_leaves_without_a_run_end_and_its_release_waits_for_the_card(L, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    reqs = [Req(0, 400), Req(1, 40), Req(2, 400)]
    s, w, worker = _run_with(L, monkeypatch, reqs)
    st = s.__dict__["_cxxrun"]
    _ok(s)
    r1 = next(r for r in reqs if r.rid == 1)
    assert r1.finished() and len(r1.out) == 40
    # ONE RUN for the whole load: request 1 left by a program switch, nobody else ended it (the end is the survivors' own finish / all rows done)
    assert st.leaves >= 1 and st.fallbacks == {} and len(worker.ends) <= 2
    assert not any(e.why == "stop_id" for e in worker.ends)
    assert ([], False) not in worker.switch_calls and worker.switch_calls[0][0] == [1]
    assert fdo.snapshot()["counts"].get("leave", 0) >= 1 and fdo.snapshot()["counts"].get("finish_in_run", 0) >= 1
    # the release of request 1 ran only after the card completed the last round of its row: the rounds with 3 rows end at S - 1
    rid1 = [c for rid, c in s.released if rid == 1]
    assert len(rid1) == 1
    first_two_rows = [rnd for rnd, rows in s.processed if rows == 2]
    S = min(first_two_rows)
    assert rid1[0] - 1 >= S - 1, (rid1, S)
    assert [rows for _, rows in s.processed].count(3) == S - 10
    assert any("FORMHP-CXXRUN LEAVE on" in m for m in caplog.messages)
    # ZP-20: the consumer's cost per round by bs and its longest pause are measured (the new acceptance of S-E1)
    assert set(fdo._S["consume"]) >= {2, 3} and all(len(v) > 0 for v in fdo._S["consume"].values()) and fdo._S["gap_max"] > 0


def test_a_prepared_request_joins_at_a_round_boundary_without_a_run_end(L, monkeypatch):
    reqs = [Req(0, 300), Req(1, 300)]
    newcomer = Req(3, 60)
    s, w, worker = _run_with(L, monkeypatch, reqs, join_at=60, join_req=newcomer)
    st = s.__dict__["_cxxrun"]
    assert st.joins == 1 and st.starts == 1, (st.joins, st.starts)       # no RUN end for the join
    assert newcomer.finished() and len(newcomer.out) == 60
    _ok(s)
    assert [rows for _, rows in s.processed].count(3) > 10
    assert ([], True) in worker.switch_calls
    assert fdo.snapshot()["counts"].get("join") == 1


def test_a_refused_switch_is_named_and_the_finished_row_ends_the_run_as_before(L, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    reqs = [Req(0, 400), Req(1, 30), Req(2, 400)]
    s, w, worker = _run_with(L, monkeypatch, reqs, refuse="switch_no_key")
    st = s.__dict__["_cxxrun"]
    _ok(s)
    assert st.leave_refused.get("switch_no_key", 0) >= 1 and st.leaves == 0
    assert st.starts >= 2                                  # today's path: the finished row ended the RUN, the survivors started a new one
    assert any("LEAVE refused by=switch_no_key" in m for m in caplog.messages)


def test_a_worker_without_a_switch_keeps_todays_run_end_and_says_so_once(L, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    reqs = [Req(0, 300), Req(1, 30)]
    s, w, worker = _run_with(L, monkeypatch, reqs, with_switch=False)
    st = s.__dict__["_cxxrun"]
    assert st.leave_on is False and st.starts >= 2 and st.leaves == 0
    assert sum("LEAVE off by=worker_no_switch" in m for m in caplog.messages) == 1


def test_gl5_a_waiting_request_with_the_prefix_of_a_deferred_release_is_not_admitted_before_the_insert(L, monkeypatch):
    prompt = [7] * 80
    reqs = [Req(0, 400), Req(1, 40, prompt=prompt), Req(2, 400)]
    follow = Req(9, 10, prompt=prompt + [1, 2, 3])
    s, w, worker = _run_with(L, monkeypatch, reqs, waiting_when=lambda st_: any(r.rid == 1 and r.finished() for r in st_.reqs), waiting_req=follow)
    st = s.__dict__["_cxxrun"]
    _ok(s)
    # the follow-up turn arrived while request 1's release was still in the list: the RUN was NOT ended for it before the insert ran
    assert st.gl5_holds >= 1 or fdo.snapshot()["counts"].get("gl5_hold", 0) >= 1


def test_mutant_without_leave_the_finished_request_ends_the_run(L, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_LEAVE", "0")
    reqs = [Req(0, 300), Req(1, 30), Req(2, 300)]
    s, w, worker = _run_with(L, monkeypatch, reqs)
    st = s.__dict__["_cxxrun"]
    assert st.leaves == 0 and st.starts >= 2       # the form S-E1 replaces: a finish ends the RUN


def _run_with(L, monkeypatch, reqs, **kw):
    s, w, worker = _run(L, monkeypatch, reqs, **kw)
    s.reqs_all = [r for r in reqs] + ([kw["join_req"]] if kw.get("join_req") is not None else []) + ([kw["waiting_req"]] if kw.get("waiting_req") is not None else [])
    s.reqs_all = [r for r in s.reqs_all if r.out]
    return s, w, worker
