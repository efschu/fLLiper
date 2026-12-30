"""S-E1 B1 (Zielbild entkopplung-zielbild-1107.md; the objection 07.11. to the first form): the RUN's KV STOCK is reserved ONCE at the offer
(grant 256 rounds deep, shortened by the pool's payable size); nothing in the scheduler thread extends it, no integer poll in loop_step; an empty stock
ends the RUN by the name ``stock_empty``; every reserved page has its way back.

Over the REAL ``Scheduler.event_loop_overlap`` + the REAL ``DfRun`` (the s2b2 simulated card world, a counting KV pool):
  * prepare_for_decode (the reservation) runs exactly once per RUN, at its offer -- a top-up in loop_step (the mutant) is caught;
  * the stock account balances: pool net == the rows' kv_allocated_len at every RUN end, and zero after every request finished and released;
  * a scheduler thread that stalls does not make the stock run out nor leak it;
  * the end of an exhausted stock is named ``stock_empty`` and the stock books (KVSTOCK) are written.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
import time

import pytest

torch = pytest.importorskip("torch")

from flliper.srt.speculative import formhp_decodeown as fdo  # noqa: E402
from flliper.srt.speculative import formhp_round_loop as rl  # noqa: E402
from flliper.srt.speculative import formhp_round_run as rr  # noqa: E402
from flliper.srt.speculative import formhp_round_run_sched as rs  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=120, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


def _load(name, fname):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), fname)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


W = _load("_s2b2_world", "test_formhp_cxxrun_s2b2_1105.py")


@pytest.fixture(scope="module")
def L():
    return rl.lib()


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    for k, v in (("FLLIPER_FORMHP_CXXLOOP", "1"), ("FLLIPER_FORMHP_CXXLOOP_RUN", "1"), ("FLLIPER_FORMHP_CXXRUN_FULL", "1")):
        monkeypatch.setenv(k, v)
    rr.reset_for_tests()
    rs.reset_for_tests()
    yield
    rr.reset_for_tests()
    rs.reset_for_tests()


class Pool:
    """A counting KV pool: every token the reservation takes and every token a release gives back."""

    def __init__(self):
        self.alloc = self.freed = 0
        self.calls = []        # (thread name, reserve_override) of every reservation

    @property
    def net(self):
        return self.alloc - self.freed

    def release(self, req):
        self.freed += int(req.kv_allocated_len)
        req.kv_allocated_len = 0
        req.released = True


def _count_pool(monkeypatch, pool):
    import threading

    def prep(self, batch, reserve_override=None):
        pool.calls.append((threading.current_thread().name, reserve_override))
        for req in batch.reqs:
            if getattr(req, "released", False):
                continue
            new = max(req.kv_allocated_len, req.kv_committed_len + int(reserve_override or 2 * W.BLOCK))
            pool.alloc += new - req.kv_allocated_len
            req.kv_allocated_len = new
        self.reserves.append(reserve_override)

    monkeypatch.setattr(W.FakeNDI, "prepare_for_decode", prep)


def _balanced(pool, w):
    """reserved == used + stock + returned: the pool's net is exactly what the live rows hold; after their release nothing is left (no leak)."""
    held = sum(int(r.kv_allocated_len) for r in w.reqs_all)
    assert pool.net == held, (pool.alloc, pool.freed, held)
    for r in w.reqs_all:
        if not getattr(r, "released", False):
            pool.release(r)
    assert pool.net == 0 and pool.alloc == pool.freed, (pool.alloc, pool.freed)


def _loop(L, monkeypatch, pool, stall_at=None, stall_s=0.0, max_tokens=120, hook=None, **kw):
    """event_loop_overlap over the s2b2 world; finished requests are RELEASED into the pool (their reservation comes back)."""
    from flliper.srt.managers.scheduler import Scheduler

    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_RUN", "1")
    w = W.World(L, max_tokens=max_tokens, **kw)
    # the world's own initial reservation of its two requests (kv_allocated_len = length + 2 blocks) is part of the books
    for r in w.reqs:
        pool.alloc += int(r.kv_allocated_len)
    s = W.StubScheduler(w)
    snaps = []
    orig_end = w.w.cxxrun_end

    def end(batch, e):
        snaps.append((pool.net, sum(int(r.kv_allocated_len) for r in w.reqs_all)))
        return orig_end(batch, e)

    w.w.cxxrun_end = end
    orig_proc = s.process_batch_result
    state = {"n": 0, "stalled": False}

    def proc(batch, result):
        orig_proc(batch, result)
        state["n"] += 1
        if stall_at is not None and state["n"] == stall_at and not state["stalled"]:
            state["stalled"] = True
            time.sleep(stall_s)       # the scheduler thread hangs (a pass, the GIL, an admission)
        for r in batch.reqs:
            if r.finished() and not getattr(r, "released", False):
                pool.release(r)       # release_kv_cache: everything above committed (and the committed part) goes back
        if hook is not None:
            hook(s, w, batch)

    s.process_batch_result = proc
    import threading

    th = threading.Thread(target=Scheduler.event_loop_overlap, args=(s,), daemon=True, name="sched")
    th.start()
    th.join(120.0)
    assert not th.is_alive()
    w.close()
    return s, w, snaps


def test_the_stock_is_reserved_once_per_run_at_the_offer_and_never_in_the_loop(L, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_GRANT", "200")
    pool = Pool()
    _count_pool(monkeypatch, pool)
    s, w, snaps = _loop(L, monkeypatch, pool)
    W._check_streams(w)
    st = s.__dict__["_cxxrun"]
    assert st.starts >= 1
    # one reservation per RUN start: the offer. A top-up inside the RUN would add calls.
    assert len(pool.calls) == st.starts, (len(pool.calls), st.starts)
    # and only on the scheduler thread, never from the loop's own bookkeeping
    assert {t for t, _ in pool.calls} == {"sched"}
    assert [e.why for e in w.runs].count("grant") == 0       # the 200-round stock covers the whole load: no grant end at all


def test_mutant_a_topup_in_loop_step_is_caught_by_the_count(L, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_GRANT", "200")
    pool = Pool()
    _count_pool(monkeypatch, pool)
    real = rs.loop_step

    def mutant(sched, recv_n=0):
        st = sched.__dict__.get("_cxxrun")
        if st is not None and st.active() and int(st.driver.consumed.value) % 5 == 0:
            st.batch.spec_info.prepare_for_decode(st.batch, reserve_override=64)   # the rejected form: KV work inside loop_step
        return real(sched, recv_n)

    monkeypatch.setattr(rs, "loop_step", mutant)
    s, w, snaps = _loop(L, monkeypatch, pool)
    assert len(pool.calls) > s.__dict__["_cxxrun"].starts, "the mutant must add reservations inside the RUN"


def test_the_stock_books_balance_pool_net_equals_the_rows_and_zero_after_every_release(L, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_GRANT", "40")
    pool = Pool()
    _count_pool(monkeypatch, pool)
    # request 1 is much shorter than request 0: it finishes early with most of its reserved stock unused
    orig_init = W.World.__init__

    def init(self, *a, **k):
        orig_init(self, *a, **k)
        self.reqs[1].max_tokens = 30

    monkeypatch.setattr(W.World, "__init__", init)
    s, w, snaps = _loop(L, monkeypatch, pool, max_tokens=150)
    assert w.reqs[1].finished() and getattr(w.reqs[1], "released", False)        # the short request finished and gave its stock back
    assert snaps and all(net == held for net, held in snaps), snaps          # reserved == held by the rows (used + stock) at every RUN end
    _balanced(pool, w)
    snap = fdo.snapshot()["counts"]
    assert snap.get("kv_reserved", 0) > 0 and snap.get("kv_used", 0) > 0
    assert any("FORMHP-CXXRUN KVSTOCK" in m for m in caplog.messages)


def test_mutant_no_return_at_the_exit_leaves_the_pool_unbalanced(L, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_GRANT", "40")
    pool = Pool()
    _count_pool(monkeypatch, pool)
    pool.release = lambda req: setattr(req, "released", True)      # the finish gives nothing back
    s, w, snaps = _loop(L, monkeypatch, pool, max_tokens=60)
    assert pool.net != 0, "the test's balance check must see a pool that never got its pages back"


def test_the_end_of_an_empty_stock_is_named_stock_empty_and_counted(L, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_GRANT", "12")
    pool = Pool()
    _count_pool(monkeypatch, pool)
    s, w, snaps = _loop(L, monkeypatch, pool, max_tokens=200)
    W._check_streams(w)
    n_grant = [e.why for e in w.runs].count("grant")
    assert n_grant >= 3
    assert fdo.snapshot()["counts"].get("stock_empty", 0) == n_grant


def test_a_stalled_scheduler_thread_neither_ends_the_run_nor_leaks_the_stock(L, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_GRANT", "200")
    pool = Pool()
    _count_pool(monkeypatch, pool)
    # ring 8 x 4 ms card rounds = 32 ms of consumer lag the engine tolerates (the one named wait: back-pressure); the stall stays inside it
    s, w, snaps = _loop(L, monkeypatch, pool, stall_at=12, stall_s=0.020, gpu_s=0.004, max_tokens=100)
    W._check_streams(w)
    st = s.__dict__["_cxxrun"]
    assert len(pool.calls) == st.starts                         # no refill needed, none attempted
    assert [e.why for e in w.runs].count("grant") == 0
    _balanced(pool, w)


# ---- the condition: 256 rounds of stock must not tip the KV payability ---------------------------------------------------
def _offer_with_pool(L, monkeypatch, payable, grant="256", prep_fail_above=None):
    import types

    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_GRANT", grant)
    from flliper.srt.mem_cache import common as _common

    monkeypatch.setattr(_common, "payable_size", lambda alloc: payable)
    w = W.World(L)
    W._armed(w)
    w.batch.token_to_kv_pool_allocator = types.SimpleNamespace(page_size=1)
    if prep_fail_above is not None:
        orig = W.FakeNDI.prepare_for_decode

        def prep(self, batch, reserve_override=None):
            if reserve_override is not None and reserve_override > prep_fail_above and not getattr(self, "_failed_once", False):
                self._failed_once = True
                raise RuntimeError("pool full")
            return orig(self, batch, reserve_override)

        monkeypatch.setattr(W.FakeNDI, "prepare_for_decode", prep)
    return w, w.run.offer(w.batch)


def test_a_roomy_pool_gets_the_full_256_round_stock(L, monkeypatch):
    w, offer = _offer_with_pool(L, monkeypatch, payable=10 ** 7)
    try:
        assert not isinstance(offer, str), offer
        assert offer[3] == 256 and w.run.counts.get("stock_share_cut", 0) == 0
    finally:
        w.run.cancel(w.batch)
        w.close()


def test_a_tight_pool_keeps_the_former_64_rounds_and_the_cut_is_counted(L, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    w, offer = _offer_with_pool(L, monkeypatch, payable=4000)       # share 1000 tokens: below even the 64-round stock of two rows -> the floor
    try:
        assert not isinstance(offer, str), offer
        assert offer[3] == 64, offer[3]
        assert w.run.counts.get("stock_share_cut") == 1
        assert fdo.snapshot()["counts"].get("stock_share_cut") == 1
        assert any("boundary stock_share_cut" in m for m in caplog.messages)
    finally:
        w.run.cancel(w.batch)
        w.close()


def test_a_mid_pool_takes_the_depth_its_share_pays(L, monkeypatch):
    w, offer = _offer_with_pool(L, monkeypatch, payable=9000)       # share 2250: more than 64 rounds, less than 256
    try:
        assert not isinstance(offer, str), offer
        g = offer[3]
        assert 64 < g < 256, g
        cost = lambda gg: sum(w.run.reserve_fn(W.BLOCK) + (gg + 2) * W.BLOCK for _ in w.reqs)   # noqa: E731 -- the same formula, both rows page 1
        assert cost(g) <= 2250 + 2 * 16 + 1 and cost(g + 1) > 2250 - 2 * 16
    finally:
        w.run.cancel(w.batch)
        w.close()


def test_when_the_pool_refuses_the_reservation_kv_short_grant_shortens_and_counts(L, monkeypatch):
    # the share lets 256 through (roomy payable) but the pool then refuses the reservation: the existing short grant takes over, counted
    w, offer = _offer_with_pool(L, monkeypatch, payable=10 ** 7, prep_fail_above=900)
    try:
        assert not isinstance(offer, str), offer
        assert 0 < offer[3] < 256
        assert fdo.snapshot()["counts"].get("kv_short_grant") == 1
    finally:
        w.run.cancel(w.batch)
        w.close()
