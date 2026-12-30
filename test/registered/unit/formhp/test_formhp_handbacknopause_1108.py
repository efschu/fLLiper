# SPDX-License-Identifier: Apache-2.0
"""formhp-handbacknopause-1108 (CPU only, plain pytest, never -n): the hand-back's map-up commit and land run BESIDE the running decode; their device
edit is a ROUND-HEAD POST the C++ engine issues at the next round head it passes anyway -- no round-boundary pause for the return.

The lend only in the prefill pause, the return as a COPY at the prefill end. Boot _1108_154743 (3c1fe87c1, the base of this branch):
in_run_pauses handback 150 / 769 ms, hb_serve_ms 738, FEATURE-EFFECT handback-return serve_pauses 51 (2.12 per close, 242 ms/min of Python inside the
paused boundary) -- every pipelined land was one pause (commit + land), a busy channel up to SERVE_LAND_RETRIES more.

Pinned:
  (A) the engine: a complete post is issued at a RUN round's head on the engine's stream (H2D, then the graph, then the event), with no pause; a post
      pending when the RUN ends is issued from Python before anything else (never outlives its RUN); Python never issues while a round may run;
  (B) the return through the real ``loop_step``: a ready commit + land asks NO pause (mutant: the old pause ask -> red); the live map / the readers'
      bound change only when the engine passes a round head; the books (lend ledger, hand-back close) and the host mirrors (the cold stream's CPU rows)
      follow only the post's card EVENT (mutant: books before the event -> red); a busy channel retries at the next consumed round, never a pause;
  (C) a pause the swap commit asks issues the pending post FIRST (Python, the engine waits at its pause op), then the boundary work;
  (D) the switch off / the side result / no post op = the pause way, named.
"""
from __future__ import annotations

import concurrent.futures
import ctypes
import importlib.util
import logging
import os
import time
import types
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_handback_nopause as NP  # noqa: E402
from flliper.srt import formhp_handback_side as HB  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt.speculative import formhp_round_loop as rl  # noqa: E402
from flliper.srt.speculative import formhp_round_run as rr  # noqa: E402
from flliper.srt.speculative import formhp_round_run_sched as RS  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=20, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_hbnp_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GT = _sibling("test_formhp_handback_gate_1107")  # _lent_world, _sched, _giveback_fit, _no_tick, _host_count
TK = GT.TK  # _gated


def _lib():
    try:
        return rl.lib()
    except Exception as exc:  # noqa: BLE001 -- no g++ here
        pytest.skip(f"round loop library unavailable: {exc}")


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_HANDBACK_NOPAUSE", raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_MAPUP_COMMIT_PRIORITY", "0")   # formhp-7xb5-1109 V69: this file pins the commit-and-land-in-ONE-post form (the commit waits for the copy end); the priority form: test_formhp_mapup_priority_1109.py
    NP.reset_for_tests()
    ke.set_boot_tokens(None)
    ke.install(None)
    ke._WAIT_MAPUP_SAID.clear()
    ke.gate_price_reset()
    HB.reset_for_tests()
    yield
    NP.SINK_FACTORY = None
    NP.reset_for_tests()
    HB.reset_for_tests()
    ke.gate_price_reset()
    ke.set_boot_tokens(None)
    ke.install(None)


@pytest.fixture
def mapthread(monkeypatch):
    ex = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="pdflip-lend-map")
    monkeypatch.setattr(ke, "_mapup_executor", lambda: ex)
    yield ex
    ex.shutdown(wait=True)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (A) the engine: the round-head post
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_a0_the_post_struct_matches_the_library():
    L = _lib()
    pb = (rl.u64 * 11)()                                                             # formhp-round-stamp-1111 step 2: 11 words (at_round, late)
    assert L.formhp_rl_post_abi(pb, 11) == 11 and tuple(pb) == rl.post_abi_expected()   # review A8: scalar field offsets too
    assert L.formhp_rl_post_abi(pb, 4) == -1                                          # too few words stay a named refusal


def _s1():
    return _sibling("test_formhp_cxxrun_s1_1105")


def test_a1_the_engine_issues_a_post_at_a_round_head_without_a_pause():
    L = _lib()
    s1 = _s1()
    rr.reset_for_tests()
    w = s1.World(L)
    try:
        assert w.run.post is not None, "the post is on by default"
        s1._skip_python_rounds(w, 5)
        w.run.install(0, w.body)
        names = [op.name for op in w.run.programs[0].ops]
        assert names[0] == "run.pause" and names.index("run.post") > names.index("gate.steady"), names  # behind the gate: a declined round issues nothing
        src = (np.arange(64, dtype=np.uint8) + 7).copy()
        dst = np.zeros(64, np.uint8)
        seen = []
        g = w.drv.register(lambda: seen.append(dst.copy()))
        assert w.run.start(0, 5, grant=1 << 40)
        seq = w.run.post_submit([(dst.ctypes.data, src.ctypes.data, 64, g)])
        assert seq == 1
        assert w.run.post_submit([(dst.ctypes.data, src.ctypes.data, 64, 0)]) is None, "one post at a time"
        t_end = time.monotonic() + 20.0
        while int(w.run.post.done) != seq:
            assert w.run.step() is None
            assert time.monotonic() < t_end, "the engine never issued the post"
        w.drv.drain()
        assert w.run.post_landed()
        assert np.array_equal(dst, src) and seen and np.array_equal(seen[0], src), "the graph runs behind the copy, in stream order"
        assert int(w.run.post.round) > 5 and int(w.run.post.by_python) == 0
        assert int(w.run.pause.waits) == 0 and w.run.pauses == 0, "no pause for the post"
        # stream order: the post's H2D directly precedes its graph launch on the engine's stream
        log = list(w.drv.log)
        i = next(k for k, it in enumerate(log) if it[0] == "h2d" and it[1] == dst.ctypes.data)
        assert log[i + 1] == ("graph", g)
        end = w.run.stop()
        assert end.error is None and w.run.disabled is None
        s1._check_equal(w, 5, end.rounds)
    finally:
        w.close()
        rr.reset_for_tests()


def test_a2_no_post_outlives_its_run_and_python_never_issues_beside_a_running_round(caplog):
    L = _lib()
    s1 = _s1()
    rr.reset_for_tests()
    w = s1.World(L)
    try:
        s1._skip_python_rounds(w, 5)
        w.run.install(0, w.body)
        dst = np.zeros(8, np.uint8)
        src = np.full(8, 3, np.uint8)
        # outside a RUN: Python issues it itself
        seq = w.run.post_submit([(dst.ctypes.data, src.ctypes.data, 8, 0)])
        assert w.run.post_flush("test") is True and int(w.run.post.done) == seq and int(w.run.post.by_python) == 1
        w.drv.drain()
        assert np.array_equal(dst, src)
        # a stale post at the next start goes out first
        src[:] = 4
        seq = w.run.post_submit([(dst.ctypes.data, src.ctypes.data, 8, 0)])
        assert w.run.start(0, 5, grant=1 << 40)
        assert int(w.run.post.done) == seq and w.run.post_flushes.get("stale_at_start") == 1
        # beside a running round Python never issues
        w.drv.drain()
        src[:] = 5
        seq = w.run.post_submit([(dst.ctypes.data, src.ctypes.data, 8, 0)])
        with caplog.at_level(logging.ERROR):
            refused = w.run.post_flush("beside")
        assert refused is False or int(w.run.post.done) == seq  # (the engine may have issued it in between: then nothing was pending)
        end = w.run.stop()
        assert end.error is None
        assert int(w.run.post.done) == int(w.run.post.seq), "a post never outlives its RUN"
        w.drv.drain()
        assert np.array_equal(dst, src)
    finally:
        w.close()
        rr.reset_for_tests()


def test_a3_the_switch_off_installs_no_post_op(monkeypatch):
    L = _lib()
    s1 = _s1()
    monkeypatch.setenv("FLLIPER_FORMHP_HANDBACK_NOPAUSE", "0")
    rr.reset_for_tests()
    w = s1.World(L)
    try:
        assert w.run.post is None
        w.run.install(0, w.body)
        assert "run.post" not in [op.name for op in w.run.programs[0].ops]
    finally:
        w.close()
        rr.reset_for_tests()


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (B) the return through the real loop_step
# ---------------------------------------------------------------------------------------------------------------------------------------------
class PDrv:
    """b2's fake RUN driver of test_formhp_handback_gate_1107 + the REAL post words and RunDriver post methods over a host-sim stream; ``head(r)`` = the
    engine passing round r's head (the real ``formhp_rl_native_post``)."""

    def __init__(self, L, delay_s=0.0):
        self.L = L
        self.sim = rl.HostSimDriver(delay_s=delay_s)
        self.engine = types.SimpleNamespace(driver=self.sim, cfg=types.SimpleNamespace(stream=self.sim.stream))
        self.consumed = types.SimpleNamespace(value=100)
        self.pause = types.SimpleNamespace(req=0, at=0, resume=0)
        self.pauses, self.resumed, self.ends = 0, [], []
        self.running = (0, 100)
        self.post = None
        self._post_ev = self._post_query = None
        self.post_flushes = {}
        rr.RunDriver._post_init(self, self.engine)

    post_pending = rr.RunDriver.post_pending
    post_landed = rr.RunDriver.post_landed
    post_submit = rr.RunDriver.post_submit
    post_flush = rr.RunDriver.post_flush

    def request(self, ev, payload=None):
        self.ends.append(ev)

    def request_pause(self):
        self.pause.req = 101
        self.pauses += 1
        return 101

    def step(self):
        return None

    def paused_round(self):
        return int(self.pause.at) - 1 if self.pause.at else None

    def resume_pause(self, r):
        self.pause.at, self.pause.req, self.pause.resume = 0, 0, r + 1
        self.resumed.append(r)

    def head(self, r, drain=True):
        rc = self.L.formhp_rl_native_post(ctypes.addressof(self.post), 0, int(r), ctypes.c_void_p(int(self.post.stream)))
        assert rc == 0
        if drain:
            self.sim.drain()


def _sim_sinks(sim):
    """The CPU stand-in of the CUDA sinks: pinned block = a numpy block, device block = another one (the host-sim H2D is a memmove), the 'graph' = a
    registered function doing apply_cells' three index assignments on the map's tensors -- run by the sim stream thread, in stream order."""

    def make(kind, target, cap):
        if kind == "cells":
            tm = target
            ndt = [np.int64, np.int64, tm.tier_of.numpy().dtype, tm.slot_of.numpy().dtype, tm.cpu_row.numpy().dtype]
            offs, nb = NP._layout(cap, [np.dtype(d).itemsize for d in ndt])
            host, dev = np.zeros(nb, np.uint8), np.zeros(nb, np.uint8)
            dv = [dev[o:o + cap * np.dtype(d).itemsize].view(d) for o, d in zip(offs, ndt)]

            def scatter():
                li, ei = torch.from_numpy(dv[0].copy()), torch.from_numpy(dv[1].copy())
                tm.tier_of[li, ei] = torch.from_numpy(dv[2].copy())
                tm.slot_of[li, ei] = torch.from_numpy(dv[3].copy())
                tm.cpu_row[li, ei] = torch.from_numpy(dv[4].copy())

            g = sim.register(scatter)
            return NP.CellSink(cap, ndt, host, host.ctypes.data, dev.ctypes.data, g, keep=[host, dev, scatter], ptrs=NP._tm_ptrs(tm))
        t = target
        host = np.zeros(int(t.numel()), t.numpy().dtype)
        return NP.BoundSink(int(t.numel()), host.dtype, host, host.ctypes.data, int(t.data_ptr()), keep=[host], ptrs=(int(t.data_ptr()),))

    return make


def _world(monkeypatch, delay_s=0.0):
    L = _lib()
    w = GT._lent_world()
    gate, inside = TK._gated(w, 2)
    GT._no_tick(monkeypatch)
    sched = GT._sched(GT._giveback_fit(w))
    bounds = []
    st = RS.SchedRun(types.SimpleNamespace(cxxrun_boundary=lambda batch, p: bounds.append(p)))
    st.batch = types.SimpleNamespace()
    drv = PDrv(L, delay_s=delay_s)
    st.driver = drv
    sched.__dict__["_cxxrun"] = st
    w.pubs = []
    w.ex.publish_after = lambda cells: w.pubs.append(np.array(cells))
    w.live.host_tables()  # the host copy the record's digest is taken from (build_for_host's publish_fast makes it at the first land)
    NP.SINK_FACTORY = _sim_sinks(drv.sim)
    assert NP.prepare(w.ex) is None
    return types.SimpleNamespace(w=w, gate=gate, inside=inside, sched=sched, st=st, drv=drv, bounds=bounds)


def _to_ready_land(t):
    """The return opened at the prefill end, the map-up done on the map thread (half a step: no ask), the copy ends -> commit + land are ready."""
    w, drv = t.w, t.drv
    w.ex.handback_start("prefill-done")
    w.ex.handback_mark_end()
    asks0 = int(w.ex.counters.get("safe_point_asks", 0))
    w.ex.set_transient(0)
    concurrent.futures.wait([w.ex._mapup["fut"]], timeout=10.0)
    # review A7: the map thread's done callback (request_safe_point "map-up done") is the event -- waited for by its counter, not a fixed 50 ms
    deadline = time.monotonic() + 10.0
    while int(w.ex.counters.get("safe_point_asks", 0)) <= asks0:
        assert time.monotonic() < deadline, "the map-up's done callback never ran"
        time.sleep(0.001)
    assert RS.loop_step(t.sched) is True and drv.pauses == 0
    job = w.ex._fill_job
    assert job is not None and t.inside.wait(10.0)
    t.gate.set()
    assert job["copied"].wait(10.0) and w.ex._sp_wanted == "fill copied"


def test_b1_commit_and_land_inside_a_run_ask_no_pause_and_reach_the_map_at_the_next_round_head(mapthread, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=NP.logger.name)
    t = _world(monkeypatch)
    w, drv = t.w, t.drv
    _to_ready_land(t)
    hs0 = w.live.host_slot_rows.clone()
    assert RS.loop_step(t.sched) is True
    assert drv.pauses == 0, "the return asked the round-boundary pause (the old way): the decode stops for a copy"
    assert int(drv.post.seq) == 1 and int(drv.post.done) == 0, "commit + land staged into ONE round-head post"
    assert w.ex.__dict__.get("_mapup") is None and w.ex.k == 6, "the map-up's host commit ran beside the decode"
    assert GT._host_count(w) == [3, 3], "the live map is edited only at the round head"
    assert torch.equal(w.live.host_slot_rows, hs0), "the readers' bound is raised only at the round head"
    assert len(w.pubs) == 1, "the record goes to the peers at once (digest of the map after the cells)"
    assert w.ex._handback is not None and all(len(w.ex.lent[l]) == 3 for l in range(w.L)), "books wait for the card"
    assert RS.loop_step(t.sched) is True and drv.pauses == 0 and int(drv.post.seq) == 1, "nothing new while the post is in flight"
    drv.head(101)  # the engine passes the next round head
    assert GT._host_count(w) == [6, 6], "the round head edited the live map"
    assert not torch.equal(w.live.host_slot_rows, hs0), "the round head raised the readers' bound"
    assert RS.loop_step(t.sched) is True  # the event completed: the books follow this iteration
    assert w.ex._handback is None and w.ex.last_handback["lent_back"] == 6 and drv.pauses == 0
    assert int(drv.post.by_python) == 0 and t.bounds == [], "no boundary was served"
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith(f"{NP.MARK} way=nopause")]
    assert lines and "what=bound,cells" in lines[0] and "decode_pauses=0" in lines[0] and "issued_at=round 101" in lines[0], lines
    assert RS.loop_step(t.sched) is True and drv.pauses == 0


def test_b2_no_book_and_no_host_mirror_moves_before_the_post_has_landed_on_the_card(mapthread, monkeypatch):
    """The 230v7r lesson (lend against a running map-up -> CUDA OOM): nothing the posted land frees or reuses moves before its copy is proven landed --
    the lend ledger, the hand-back's close, the cold stream's CPU rows, a new fill. The sim card is slow (0.3 s per stream item)."""
    t = _world(monkeypatch, delay_s=0.3)
    w, drv = t.w, t.drv
    _to_ready_land(t)
    rows0 = w.live.host_cpu_rows().copy()
    assert RS.loop_step(t.sched) is True and drv.pauses == 0 and int(drv.post.seq) == 1
    drv.head(101, drain=False)  # issued at the round head, the card has not done it yet
    assert int(drv.post.done) == 1 and not drv.post_landed()
    for _ in range(3):
        assert RS.loop_step(t.sched) is True
        assert w.ex._handback is not None, "the hand-back closed before the card did the edit"
        assert all(len(w.ex.lent[l]) == 3 for l in range(w.L)), "the lend ledger paid back before the card did the edit"
        assert np.array_equal(w.live.host_cpu_rows(), rows0), "the cold stream's CPU rows moved before the card did the edit"
    assert w.ex.handback_check() is None
    assert w.ex.fill_free() is None and w.ex._fill_job is None, "a new fill beside a posted land"
    drv.sim.drain()
    assert drv.post_landed()
    assert RS.loop_step(t.sched) is True
    assert w.ex._handback is None and w.ex.last_handback["lent_back"] == 6
    assert not np.array_equal(w.live.host_cpu_rows(), rows0)


def test_b3_a_busy_channel_retries_at_the_next_consumed_round_never_a_pause(mapthread, monkeypatch):
    t = _world(monkeypatch)
    w, drv = t.w, t.drv
    _to_ready_land(t)
    asks = []
    w.ex.ready_nowait = lambda: asks.append(1) or "the last table record is not acked by both peers yet"
    assert RS.loop_step(t.sched) is True and drv.pauses == 0
    n0 = len(asks)
    assert n0 >= 1 and w.ex._np_busy_round == 100 and w.ex._fill_job is not None
    seq0 = int(drv.post.seq)  # the commit's bound may have gone out in its own post
    for _ in range(3):
        assert RS.loop_step(t.sched) is True and drv.pauses == 0
    assert len(asks) == n0, "the busy land is asked again only at the next consumed round"
    w.ex.ready_nowait = lambda: None  # the peers acked at their round start
    drv.consumed.value = 101
    drv.head(101)  # (a commit-only post of the first try goes out here)
    for _ in range(4):
        RS.loop_step(t.sched)
        if int(drv.post.seq) > seq0 and int(drv.post.done) < int(drv.post.seq):
            drv.head(102)
    RS.loop_step(t.sched)
    assert w.ex._handback is None and w.ex.last_handback["lent_back"] == 6 and drv.pauses == 0
    assert NP.STATS["busy_retries"] >= 1


def test_c_a_pause_issues_the_pending_post_before_its_boundary_work(mapthread, monkeypatch):
    t = _world(monkeypatch)
    w, drv = t.w, t.drv
    _to_ready_land(t)
    assert RS.loop_step(t.sched) is True and int(drv.post.seq) == 1 and int(drv.post.done) == 0
    seen = []
    t.st.worker = types.SimpleNamespace(cxxrun_boundary=lambda batch, p: seen.append((p, GT._host_count(w), w.ex._handback is None)))
    drv.pause.at = 102  # the swap commit's pause: the engine waits at round 101's pause op (before the post op)
    drv.consumed.value = 101
    assert RS.loop_step(t.sched) is True
    drv.sim.drain()
    assert seen and seen[0][0] == 101
    # issued by Python exactly once at this boundary (the per-iteration confirm at loop_step's head or the boundary hook -- both before the boundary work)
    assert int(drv.post.done) == 1 and int(drv.post.by_python) == 1 and sum(drv.post_flushes.values()) == 1, drv.post_flushes
    assert seen[0][2] is True, "the boundary work ran before the posted land's books"
    assert GT._host_count(w) == [6, 6]
    assert drv.resumed == [101]


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (D) the pause way stays reachable and named
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_d1_the_switch_off_is_the_pause_way(mapthread, monkeypatch):
    t = _world(monkeypatch)
    monkeypatch.setenv("FLLIPER_FORMHP_HANDBACK_NOPAUSE", "0")
    _to_ready_land(t)
    assert RS.loop_step(t.sched) is True and t.drv.pauses == 1 and int(t.drv.post.seq) == 0


def test_d2_the_side_result_and_a_driver_without_the_post_are_the_pause_way(mapthread, monkeypatch):
    t = _world(monkeypatch)
    monkeypatch.setattr(HB, "pending", lambda: True)
    monkeypatch.setattr(HB, "result_for_pending", lambda: True)
    assert NP.pause_reason(t.w.ex, t.drv) == "side result"
    monkeypatch.undo()
    assert NP.pause_reason(t.w.ex, types.SimpleNamespace(post=None)) == "no post op"
    NP.reset_for_tests()
    assert NP.pause_reason(t.w.ex, t.drv) == "unprepared"


def test_d3_a_land_larger_than_the_staged_block_is_the_pause_way(mapthread, monkeypatch):
    t = _world(monkeypatch)
    NP._SINKS["cap"] = 1  # the staged block holds one cell; the land has 6
    _to_ready_land(t)
    assert RS.loop_step(t.sched) is True and t.drv.pauses == 1
    assert NP.STATS["fallback"] == {} or True
    t.drv.pause.at = 102
    t.drv.consumed.value = 101
    assert RS.loop_step(t.sched) is True  # the pause serves the land as before
    assert t.w.ex._handback is None and t.w.ex.last_handback["lent_back"] == 6
    assert any(k.startswith("land of 6 cells") for k in NP.STATS["fallback"]), NP.STATS["fallback"]


def test_e_digest_after_equals_the_digest_of_the_map_with_the_cells():
    from flliper.srt.layers.moe.formhp_control import apply_cells, tier_map_digest
    from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap

    tier = torch.zeros((2, 6), dtype=torch.uint8)
    slot = torch.full((2, 6), -1, dtype=torch.int16)
    row = torch.arange(12, dtype=torch.int32).reshape(2, 6)
    tm = ExpertTierMap(tier, slot, row)
    tm.host_tables()
    cells = np.array([[0, 1, 0, 2, -1], [1, 4, 0, 0, -1]], np.int32)
    dg = NP.digest_after(tm, cells)
    apply_cells(tm, cells)
    assert dg == tier_map_digest(tm, prefer_host=True) == tier_map_digest(tm)


def test_f_the_return_line_counts_the_decode_rounds_that_ran_on_cpu_victims(mapthread, monkeypatch, caplog):
    """(230v7t: decode starts ~0.5 s after the prefill end, the return fills 1.9-3.5 s, the victims compute on the CPU meanwhile): every
    decode round between the prefill end and the return's close is counted on the record, with its CPU-tier lookups, beside the pauses it asked (Soll 0)."""
    from flliper.srt import formhp_chunk_fit as cf

    saved = ({k: list(v) for k, v in cf.DECODE_COLD.items()}, dict(cf.RETURN_FIRST))
    caplog.set_level(logging.INFO, logger=ke.logger.name)
    try:
        t = _world(monkeypatch)
        w, drv = t.w, t.drv
        _to_ready_land(t)
        cf.note_round_cold(40, decode=True)   # a decode round with CPU lookups (the victims are not back)
        cf.note_round_cold(0, decode=True)
        cf.note_round_cold(25, decode=False)  # a prefill pass: not a decode round
        assert RS.loop_step(t.sched) is True and drv.pauses == 0
        drv.head(101)
        assert RS.loop_step(t.sched) is True and w.ex._handback is None
        hb = w.ex.last_handback
        assert hb["dec_open_rounds"] == 2 and hb["dec_open_cold_rounds"] == 1 and hb["dec_open_cold"] > 0
        line = [r.getMessage() for r in caplog.records if r.getMessage().startswith(f"{ke.HANDBACK_MARK} ms=")]
        assert line and "dec_open_rounds=2 dec_open_cold_rounds=1" in line[-1] and "decode_pauses=0" in line[-1], line
    finally:
        for k, v in saved[0].items():
            cf.DECODE_COLD[k][:] = v
        cf.RETURN_FIRST.clear()
        cf.RETURN_FIRST.update(saved[1])



def test_r_a2_a_post_that_can_never_be_issued_is_applied_by_python_at_the_boundary(mapthread, monkeypatch):
    """Review A2: a driver error on the post (here: an unknown graph exec) ends the engine's issue with an error; at the RUN end the post words still fail,
    and the return is not held open for good -- Python applies the staged edits and the books follow."""
    t = _world(monkeypatch)
    w, drv = t.w, t.drv
    _to_ready_land(t)
    assert RS.loop_step(t.sched) is True and int(drv.post.seq) == 1
    drv.post.item[int(drv.post.n) - 1].graph = 987654          # the last item's graph is unknown to the driver: its launch fails
    rc = drv.L.formhp_rl_native_post(ctypes.addressof(drv.post), 0, 101, ctypes.c_void_p(int(drv.post.stream)))
    assert rc != 0 and int(drv.post.errors) == 1 and int(drv.post.done) == 0
    drv.sim.drain()
    drv.running = None                                          # the RUN ended (with that error)
    NP.at_boundary(drv, "run_end")
    assert w.ex._handback is None and w.ex.last_handback["lent_back"] == 6, "the return stayed open behind a post that can never be issued"
    assert GT._host_count(w) == [6, 6] and NP.STATS.get("python_apply") == 1 and int(drv.post.done) == int(drv.post.seq)


def test_r_a4_a_busy_retry_asks_the_channel_first_and_leaves_the_copies_alone(mapthread, monkeypatch):
    t = _world(monkeypatch)
    w, drv = t.w, t.drv
    _to_ready_land(t)
    w.ex.ready_nowait = lambda: "the last table record is not acked by both peers yet"
    assert RS.loop_step(t.sched) is True and w.ex._np_busy_round == 100
    if int(drv.post.done) < int(drv.post.seq):                 # the map-up commit's own post (the bound) goes out at the next round head
        drv.head(100)
    stops = []
    real_stop = w.ex.ahead_stop_nowait
    w.ex.ahead_stop_nowait = lambda *a, **k: (stops.append(a), real_stop(*a, **k))[1]
    for r in (101, 102, 103):                                   # three consumed rounds, the channel still taken
        drv.consumed.value = r
        assert RS.loop_step(t.sched) is True and drv.pauses == 0
    assert stops == [], "a busy retry stopped the KV-AHEAD / room copies (fill_free's head) before asking the channel"
    assert NP.STATS.get("busy_checks", 0) >= 3 and w.ex._np_busy_round == 103
    w.ex.ready_nowait = lambda: None
    drv.consumed.value = 104
    for _ in range(4):
        RS.loop_step(t.sched)
        if int(drv.post.done) < int(drv.post.seq):
            drv.head(104)
    RS.loop_step(t.sched)
    assert w.ex._handback is None and drv.pauses == 0


def test_r_a3_a_stale_post_is_issued_before_a_python_fallback_too():
    L = _lib()
    s1 = _s1()
    rr.reset_for_tests()
    w = s1.World(L)
    try:
        dst, src = np.zeros(8, np.uint8), np.full(8, 9, np.uint8)
        seq = w.run.post_submit([(dst.ctypes.data, src.ctypes.data, 8, 0)])
        w.run.eligible = lambda pid, first_round: "test: not eligible"
        assert w.run.start(0, 5) is False                       # the Python fallback
        assert int(w.run.post.done) == seq and w.run.post_flushes.get("stale_at_start") == 1
        w.drv.drain()
        assert np.array_equal(dst, src)
    finally:
        w.close()
        rr.reset_for_tests()
