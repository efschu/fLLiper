"""formhp-ropelazy-1108 (review-cxxselftest-1108, HOCH): the lazy RoPE cos/sin fill bound to the RUN EVENTS (offer, join) of the C++ round engine.

Before: the lazy reservation was filled only in ``ModelRunner.forward()``; inside a RUN (CXXLOOP / CXXRUN) no forward runs, so a decode that
crossed the filled edge read unwritten rows. Now the offer (after the KV pre-reservation) and the join (after the joined rows' reservation) fill
every lazy cache up to ``max(kv_allocated_len) + margin`` (+ the staged offset for the staged cache), on the current stream, before the engine's
order event; never inside a recording / capture (named refusal), never a reallocation (clamp at the reservation, named).

Checked here (CPU; the REAL DfRun.offer over the s2b2 card world, the REAL successor composer under the REAL ``Scheduler.event_loop_overlap``,
the REAL lazy reservation (``lazy_cos_sin_cache.reserve``, CPU fallback) and the REAL in-place growth (``RotaryEmbedding._ensure_cos_sin_cache_length``);
the rotary layer is a stand-in that builds row i as the value i):
* the offer fills past the RUN's reach; unwritten rows (NaN) below the reach are gone; one FORMHP-ROPE-EVENT line per fill (old -> new, ms);
* MUTANT: the offer without the fill leaves rows of the RUN's reach unwritten -> the same check is red;
* a second offer whose reach is covered fills nothing (one int comparison, the cost is measured and printed);
* inside a recording: no fill, the RUN is refused by name (``rope_fill``), counted;
* a hard bound past the reservation: refused by name, the buffer pointer unchanged, the cache still lazy (never reallocated);
  only the margin past it: clamped, filled to the capacity, no refusal;
* the staged offset lifts only the staged module's bound;
* the join fills for the joined rows after their reservation and BEFORE ``eng.order()``; MUTANT: the join without the fill -> red;
* FLLIPER_FORMHP_ROPE_EVENT_FILL=0: off (default on).

CPU only, one file, plain pytest, never -n. No determinism / bit-equality criteria.
"""

from __future__ import annotations

import collections
import importlib.util
import logging
import os
import sys
import threading
import time
import types

import pytest

torch = pytest.importorskip("torch")

from flliper.srt.layers.rotary_embedding import lazy_cos_sin_cache as lc  # noqa: E402
from flliper.srt.layers.rotary_embedding.base import RotaryEmbedding  # noqa: E402
from flliper.srt.speculative import formhp_rope_event as rev  # noqa: E402
from flliper.srt.speculative import formhp_round_loop as rl  # noqa: E402
from flliper.srt.speculative import formhp_round_record as rrec  # noqa: E402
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


W = _load("_s2b2_world_ropelazy", "test_formhp_cxxrun_s2b2_1105.py")
SW = _load("_s2_switch_ropelazy", "test_formhp_decodeown_s2_switch_1107.py")
MARGIN = 16
CHUNK = 64


@pytest.fixture(scope="module")
def L():
    return rl.lib()


class FakeRope:
    """The rotary stand-in: row i = the value i (cos half and sin half), grown through the REAL lazy branch of RotaryEmbedding."""

    _ensure_cos_sin_cache_length = RotaryEmbedding._ensure_cos_sin_cache_length
    _relinquish_lazy_cos_sin_cache = RotaryEmbedding._relinquish_lazy_cos_sin_cache

    def __init__(self, capacity, cols=4, staged=False):
        self.rotary_dim = cols
        self.fills = []
        if staged:
            self.stage_offsets = [0, 0, 1000]
        self.cos_sin_cache = lc.reserve(self, capacity, cols, torch.device("cpu"), torch.float32)
        assert self.cos_sin_cache is not None
        self.cos_sin_cache[self._lazy_cos_sin.filled:] = float("nan")     # the unwritten reservation: a read of it is visible

    def _build_cos_sin_rows(self, start, end, *, device=None, dtype=None):
        self.fills.append((start, end))
        return torch.arange(start, end, dtype=torch.float32).unsqueeze(1).repeat(1, self.rotary_dim)

    @property
    def state(self):
        return self._lazy_cos_sin

    def unwritten_below(self, bound):
        """Rows < ``bound`` that still carry the unwritten reservation."""
        b = min(int(bound), int(self.cos_sin_cache.shape[0]))
        return int(torch.isnan(self.cos_sin_cache[:b, 0]).sum())


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    for k, v in (("FLLIPER_FORMHP_CXXLOOP", "1"), ("FLLIPER_FORMHP_CXXLOOP_RUN", "1"), ("FLLIPER_FORMHP_CXXRUN_FULL", "1"),
                 ("FLLIPER_FORMHP_CXXRUN_GRANT", "12")):
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("FLLIPER_FORMHP_ROPE_EVENT_FILL", raising=False)
    monkeypatch.setattr(lc, "lazy_chunk_rows", lambda: CHUNK)
    for m in list(lc._LAZY_MODULES):
        lc.drop(m)
    rr.reset_for_tests()
    rs.reset_for_tests()
    rev.reset_for_tests()
    yield
    for m in list(lc._LAZY_MODULES):
        lc.drop(m)
    rr.reset_for_tests()
    rs.reset_for_tests()
    rev.reset_for_tests()


def _world(L):
    w = W.World(L)
    W._armed(w)
    w.w.model_runner._rope_lazy_batch_margin = MARGIN
    return w


def _close(w):
    try:
        os.close(w.pipe_r)
        w.pipe_w.close()
    except Exception:  # noqa: BLE001
        pass
    w.close()


def _reach(reqs):
    return max(int(r.kv_allocated_len) for r in reqs) + MARGIN


# ---- the offer -------------------------------------------------------------------------------------------------------------------------
def test_the_offer_fills_the_runs_reach_before_the_engine_runs(L, caplog):
    caplog.set_level(logging.INFO)
    rope, draft = FakeRope(8192), FakeRope(4096)          # target + draft: both lazy caches of the process
    w = _world(L)
    try:
        assert rope.state.filled == CHUNK and draft.state.filled == CHUNK
        ptr0 = rope.cos_sin_cache.data_ptr()
        offer = w.run.offer(w.batch)
        assert not isinstance(offer, str), offer
        reach = _reach(w.reqs)
        assert reach > CHUNK                                  # the RUN reaches past the prefill's fill: the hole the review named
        for m in (rope, draft):
            assert m.state.filled > reach, (m.state.filled, reach)
            assert m.unwritten_below(reach + 1) == 0
            assert torch.equal(m.cos_sin_cache[:reach + 1, 0], torch.arange(reach + 1, dtype=torch.float32))
        assert rope.cos_sin_cache.data_ptr() == ptr0 and rope.state.ptr == ptr0     # in place: the recorded address stays
        lines = [m for m in caplog.messages if "FORMHP-ROPE-EVENT fill at=offer" in m]
        assert len(lines) == 2 and all("ms" in m and f"rows {CHUNK} -> " in m for m in lines), lines
        assert rev.counts()["fills"] == 2
        w.run.cancel(w.batch)
    finally:
        _close(w)


def test_mutant_offer_without_the_fill_leaves_the_runs_reach_unwritten(L, monkeypatch):
    rope = FakeRope(8192)
    monkeypatch.setattr(rev, "fill_for_run", lambda *a, **k: None)     # the mutant: the offer's fill removed
    w = _world(L)
    try:
        offer = w.run.offer(w.batch)
        assert not isinstance(offer, str), offer
        reach = _reach(w.reqs)
        # the check of the test above is red for the mutant
        assert rope.state.filled <= reach and rope.unwritten_below(reach + 1) > 0
        w.run.cancel(w.batch)
    finally:
        _close(w)


def test_a_covered_reach_fills_nothing_and_costs_one_comparison(L, capsys):
    rope = FakeRope(8192)
    w = _world(L)
    try:
        assert not isinstance(w.run.offer(w.batch), str)
        w.run.cancel(w.batch)
        n_fills, fills = rev.counts()["fills"], list(rope.fills)
        assert not isinstance(w.run.offer(w.batch), str)       # the same rows, the same reservation: covered
        w.run.cancel(w.batch)
        assert rev.counts()["fills"] == n_fills and rope.fills == fills
        # the fast path's price at an event (named, not a criterion of correctness)
        n = 20000
        t0 = time.perf_counter()
        for _ in range(n):
            rev.fill_for_run(w.w, w.batch, where="offer")
        us = (time.perf_counter() - t0) / n * 1e6
        with capsys.disabled():
            print(f"\nFORMHP-ROPE-EVENT fast path (covered reach, bs={len(w.reqs)}): {us:.2f} us per event call")
        assert rope.fills == fills
    finally:
        _close(w)


def test_inside_a_recording_nothing_is_filled_and_the_run_is_refused_by_name(L, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    rope = FakeRope(8192)
    monkeypatch.setattr(rrec, "active", lambda: object())
    w = _world(L)
    try:
        got = w.run.offer(w.batch)
        assert got == "rope_fill", got
        assert rope.state.filled == CHUNK and rope.fills == [(0, CHUNK)]
        assert rev.counts()["refused_recording"] == 1
        assert any("NOT filled: a recording is active" in m for m in caplog.messages)
        assert any("OFF by=rope_fill" in m for m in caplog.messages)
    finally:
        _close(w)


def test_past_the_reservation_is_refused_never_reallocated(L):
    rope = FakeRope(160)                                  # the RUN's hard reach (kv_allocated_len ~ 300) is past the reservation
    w = _world(L)
    try:
        ptr0 = rope.cos_sin_cache.data_ptr()
        got = w.run.offer(w.batch)
        assert got == "rope_fill", got
        assert rope.cos_sin_cache.data_ptr() == ptr0 and getattr(rope, "_lazy_cos_sin", None) is not None and rope in lc._LAZY_MODULES
        assert rope.state.filled == 160 and rope.unwritten_below(160) == 0     # filled in place to the capacity, nothing more
        assert rev.counts()["refused_uncovered"] == 1
    finally:
        _close(w)


def test_only_the_margin_past_the_reservation_is_a_clamp_not_a_refusal(L):
    w = _world(L)
    try:
        top = max(int(r.kv_allocated_len) for r in w.reqs)
        # the reservation the offer will make: compute it by a first offer without any lazy cache, then size the cache between top and top + margin
        assert not isinstance(w.run.offer(w.batch), str)
        w.run.cancel(w.batch)
        top = max(int(r.kv_allocated_len) for r in w.reqs)
        rope = FakeRope(top + MARGIN // 2)
        ptr0 = rope.cos_sin_cache.data_ptr()
        assert not isinstance(w.run.offer(w.batch), str)
        w.run.cancel(w.batch)
        assert rope.state.filled == top + MARGIN // 2 and rope.cos_sin_cache.data_ptr() == ptr0
        assert rev.counts().get("clamped_margin", 0) >= 1 and not rev.counts().get("refused_uncovered")
    finally:
        _close(w)


def test_the_switch_off_leaves_the_old_behaviour(L, monkeypatch):
    rope = FakeRope(8192)
    monkeypatch.setenv("FLLIPER_FORMHP_ROPE_EVENT_FILL", "0")
    w = _world(L)
    try:
        assert not isinstance(w.run.offer(w.batch), str)
        w.run.cancel(w.batch)
        assert rope.state.filled == CHUNK and not rev.counts()
    finally:
        _close(w)


# ---- the fill primitive ----------------------------------------------------------------------------------------------------------------
def test_the_staged_offset_lifts_only_the_staged_module():
    plain, staged = FakeRope(8192), FakeRope(8192, staged=True)
    got = lc.fill_in_place(200, staged_extra=1000, slack=MARGIN)
    assert {e["module"] for e in got} == {"FakeRope"} and len(got) == 2
    assert 200 < plain.state.filled < 1000 + CHUNK and plain.unwritten_below(201) == 0
    assert staged.state.filled > 1200 and staged.unwritten_below(1201) == 0
    assert lc.fill_in_place(200, staged_extra=1000) == []      # covered: nothing to do


def test_a_moved_buffer_is_reported_never_touched():
    rope = FakeRope(8192)
    rope.cos_sin_cache = torch.zeros(10, 4)                   # somebody replaced the buffer (a .to())
    got = lc.fill_in_place(500)
    assert len(got) == 1 and got[0]["moved"] and rope.state.filled == CHUNK


# ---- the join ---------------------------------------------------------------------------------------------------------------------------
def _join_run(L, monkeypatch, c_len, mutant=False):
    from flliper.srt.managers.scheduler import Scheduler

    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_GRANT", "400")
    seq = []
    real = rev.fill_for_run

    def spy(w, batch, reqs=None, where="offer", **kw):   # formhp-yarnstage-run-1108: + row_ends (the per-row staged need)
        rows = list(batch.reqs if reqs is None else reqs)
        seq.append(("fill", where, tuple(r.rid for r in rows), tuple(int(r.kv_allocated_len) for r in rows)))
        return None if (mutant and where == "join") else real(w, batch, reqs=reqs, where=where, **kw)

    monkeypatch.setattr(rev, "fill_for_run", spy)
    order0 = rl.Engine.order

    def order(self):
        seq.append(("order",))
        return order0(self)

    monkeypatch.setattr(rl.Engine, "order", order)
    w = SW.SwitchWorld(L, max_tokens=170)
    w.w.model_runner._rope_lazy_batch_margin = MARGIN
    w.reqs[0].max_tokens = 40
    c = W.Req(2, 7, c_len, 120)
    c.first_bonus = 13
    c.track_slots, c.next_track = [20, 21], 0
    w.fm.new_seq_lens_buf[7], w.fm.output_tokens_buf[7] = c_len, 13
    jb = SW.SBatch([c])
    s = SW.SwitchStub(w, jb, 30)
    s.batch = w.batch = SW.SBatch(w.reqs)
    s.reqs = w.reqs
    th = threading.Thread(target=Scheduler.event_loop_overlap, args=(s,), daemon=True)
    th.start()
    th.join(120.0)
    assert not th.is_alive(), "event_loop_overlap did not finish"
    w.close()
    try:
        os.close(w.pipe_r)
        w.pipe_w.close()
    except Exception:  # noqa: BLE001
        pass
    return s, w, c, seq


def test_the_join_fills_for_the_joined_rows_before_the_engine_order(L, monkeypatch):
    rope = FakeRope(1 << 14)
    s, w, c, seq = _join_run(L, monkeypatch, c_len=150)
    assert w.run.counts.get("switch_composed", 0) >= 1, w.run.counts
    joins = [i for i, e in enumerate(seq) if e[0] == "fill" and e[1] == "join"]
    assert len(joins) == 1, seq
    i = joins[0]
    assert seq[i][2] == (2,)                                   # the joined row only
    assert seq[i][3][0] > 150 + 2 * W.BLOCK                   # after its reservation (the request came with length + 2 blocks)
    assert ("order",) in seq[i + 1:], seq[i:]                  # before the engine waits Python's stream (compose's eng.order())
    assert rope.state.filled > seq[i][3][0] + MARGIN and rope.unwritten_below(seq[i][3][0] + MARGIN + 1) == 0


def test_the_join_grows_the_fill_when_the_joined_row_reaches_further(L, monkeypatch):
    rope = FakeRope(1 << 14)
    s, w, c, seq = _join_run(L, monkeypatch, c_len=3000)
    if not w.run.counts.get("switch_composed", 0):
        pytest.skip(f"the world refused the long join ({w.run.counts}); the join call itself is covered by the test above")
    offer_reach = max(e[3][0] if len(e[3]) == 1 else max(e[3]) for e in seq if e[0] == "fill" and e[1] == "offer") + MARGIN
    jreach = [e for e in seq if e[0] == "fill" and e[1] == "join"][0][3][0] + MARGIN
    assert jreach > offer_reach
    assert rope.state.filled > jreach and rope.unwritten_below(jreach + 1) == 0
    assert any(f[1] > offer_reach for f in rope.fills)


def test_mutant_join_without_the_fill_leaves_the_joined_reach_unwritten(L, monkeypatch):
    rope = FakeRope(1 << 14)
    s, w, c, seq = _join_run(L, monkeypatch, c_len=3000, mutant=True)
    if not w.run.counts.get("switch_composed", 0):
        pytest.skip("the world refused the long join")
    jreach = [e for e in seq if e[0] == "fill" and e[1] == "join"][0][3][0] + MARGIN
    assert rope.state.filled <= jreach and rope.unwritten_below(jreach + 1) > 0
