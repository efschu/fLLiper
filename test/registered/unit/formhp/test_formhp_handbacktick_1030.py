# SPDX-License-Identifier: Apache-2.0
"""formhp-handbacktick-1030 HAND-BACK EAGER: the chunk room's hand-back does not wait for the next scheduler tick. CPU only,
plain pytest (never -n).

formb206 12725d3289 (boot_weg2_dkrnfnvfp4bbar1sw310301110_12725d3289_1030_111100.D.log):
  ``FORMHP-ROOM-HANDBACK still open 2565 ms ... fill_in_flight=0/102 batches issued=False ticks=1`` then
  ``FORMHP-KVELASTIC fill ... async=1 ... wall_ms=1879.0 ticks=2 ... thread_ms=464.1`` and
  ``FORMHP-ROOM-HANDBACK ms=2701.8 ... shrink_ms=274.5 fill_ms=7.1 ... fill_wall_ms=1879.0 fill_ticks=2 ... back_ms=2665.4``
  beside ``LOOP-ITER-SLOW iter=892 total_ms=2691.2 ... sched_ms=1060.0 run_ms=1609.3``: the fill thread had copied the 924
  lent experts after 464 ms, the flip (map edit + record) came only at the NEXT round tick, behind the next request's 1609 ms
  prefill forward. formb205 bcf569c18: the same per job (wall - thread 40-330 ms) plus the owed rest's job
  starting one tick after the first landed.

The fix advances the open hand-back at the last safe point before every forward (``handback_pre_run``): the tick's own
``fill_free`` (flip only after the fill event and ``ready()`` -- the same fences), the owed rest started at once, the line
closed there; before a prefill forward a bounded wait for a fill thread that is about to finish. Nothing is unmapped there.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import threading
import time
import types
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

H = ke.TIER_HOST
SCHED_PY = Path(ke.__file__).with_name("managers") / "scheduler.py"


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_hbtick_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PK = _sibling("test_formhp_pkgg_1027")  # the real-dtype store, the card mover on CPU tensors, the held fill lane


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    ke.set_boot_tokens(None)
    ke.install(None)
    for k in ("FLLIPER_FORMHP_HANDBACK_EAGER", "FLLIPER_FORMHP_HANDBACK_EAGER_WAIT_MS"):
        monkeypatch.delenv(k, raising=False)
    yield
    ke.set_boot_tokens(None)
    ke.install(None)


class _FM:
    """A ForwardMode stand-in (``is_extend`` names TARGET_VERIFY too, as the real one does)."""

    def __init__(self, name):
        self.name = name

    def is_extend(self):
        return self.name in ("EXTEND", "MIXED", "TARGET_VERIFY", "SPLIT_PREFILL")

    def is_target_verify(self):
        return self.name == "TARGET_VERIFY"


def _batch(mode="EXTEND"):
    return types.SimpleNamespace(forward_mode=_FM(mode), reqs=())


def _sched():
    return types.SimpleNamespace(_formhp_kvelastic_broken=None)


def _host_count(w):
    return [int((w.live.tier_of[l] == H).sum()) for l in range(w.L)]


def _gated(w, at=2):
    """The fill thread blocks inside its ``at``-th conversion launch until the test opens the gate."""
    gate, inside = threading.Event(), threading.Event()
    mv = w.store.mover
    base = mv.cpu_to_marlin_stacked
    n = {"calls": 0}

    def conv(rows):
        n["calls"] += 1
        if n["calls"] == at:
            inside.set()
            assert gate.wait(10.0)
        return base(rows)

    mv.cpu_to_marlin_stacked = conv
    return gate, inside


def _open_handback(gate_at=None, *, background=True, max_cells=None):
    """The room lent 3 rows per layer (experts 1, 3, 5 -> CPU), the prefill ended, the room goes back whole: the shrink maps
    the rows back and starts the fill job (its thread when ``background``)."""
    w = PK._real_world()
    w.ex.background = background
    w.ex.fill_batch = 2
    w.ex.set_transient(600)
    assert w.ex.k == 3 and all(w.ex.lent[l] == {1: 4, 3: 6, 5: 8} for l in range(w.L))
    if max_cells is not None:
        w.ex.max_cells = max_cells  # after the lend (its own record carries 8 cells): the fill job is cut at this many
    gate = inside = None
    if gate_at is not None:
        gate, inside = _gated(w, gate_at)
    w.ex.handback_start("last-chunk")
    w.ex.handback_mark_end()
    w.ex.set_transient(0)  # shrink: rows mapped back, the fill job starts (copies only)
    ke.install(w.ex)
    return w, gate, inside


def _join(w):
    job = w.ex._fill_job
    assert job is not None and job.get("thread") is not None
    job["thread"].join(10.0)
    assert job["finished"].is_set()
    return job


def _hb_lines(caplog):
    return [r.getMessage() for r in caplog.records if ke.HANDBACK_MARK in r.getMessage()]


# ---------------------------------------------------------------------------------------------------------------------------
# 1. the flip does not wait for the tick
# ---------------------------------------------------------------------------------------------------------------------------
def test_repro_formb206_the_copied_fill_flips_before_the_next_forward_not_at_the_tick(caplog):
    w, _g, _i = _open_handback()
    _join(w)  # The thread copied every lent expert (thread_ms=464) ...
    n_pub = len(w.pub)
    assert _host_count(w) == [3, 3] and w.ex._handback is not None  # ... nothing flipped by the thread itself
    with caplog.at_level(logging.INFO, logger=ke.logger.name):
        did = hooks.handback_pre_run(_sched(), _batch("EXTEND"))  # the next request's prefill is about to launch
    assert did == "landed"
    assert _host_count(w) == [6, 6] and len(w.pub) == n_pub + 1  # flipped + one record, BEFORE the forward (was: next tick)
    hb = w.ex.last_handback
    assert w.ex._handback is None and hb["lent_back"] == 6 and not hb["interrupted"]
    assert hb["eager_lands"] == 1 and hb["first_issue_ms"] >= 0.0
    line = _hb_lines(caplog)[-1]
    assert " eager=1 eager_lands=1 " in line and "eager_wait_ms=" in line and "first_issue_ms=" in line


def test_the_eager_point_runs_the_same_flip_as_the_tick():
    """Same map, same bytes, same records as the tick's flip (the eager point calls the tick's own fill_free)."""
    worlds = {}
    for form in ("tick", "eager"):
        w, _g, _i = _open_handback()
        _join(w)
        if form == "tick":
            w.ex.fill_free()
            w.ex.handback_check()
        else:
            hooks.handback_pre_run(_sched(), _batch("DECODE"))
        assert w.ex._handback is None and w.ex.last_handback["lent_back"] == 6
        worlds[form] = w
    PK._same_state(PK._state(worlds["tick"]), PK._state(worlds["eager"]))
    assert PK._published(worlds["tick"]) == PK._published(worlds["eager"])


def test_the_owed_rest_starts_its_copies_in_the_same_call():
    """formb205: two fill jobs per hand-back, the second started a tick after the first landed."""
    w, _g, _i = _open_handback(max_cells=2)  # the job takes 2 cells, 4 stay owed
    job1 = _join(w)
    n_threads = w.ex.counters["fill_threads"]
    assert hooks.handback_pre_run(_sched(), _batch("DECODE")) == "landed"
    assert sum(_host_count(w)) == 6 + 2  # job 1 flipped
    job2 = w.ex._fill_job
    assert job2 is not None and job2 is not job1 and w.ex.counters["fill_threads"] == n_threads + 1  # rest copying now
    assert w.ex._handback is not None and w.ex._handback["eager_lands"] == 1
    for _ in range(10):  # the rest lands at the following eager points
        if w.ex._handback is None:
            break
        if w.ex._fill_job is not None and w.ex._fill_job.get("thread") is not None:
            w.ex._fill_job["thread"].join(10.0)
        hooks.handback_pre_run(_sched(), _batch("DECODE"))
    assert w.ex._handback is None and _host_count(w) == [6, 6] and w.ex.last_handback["lent_back"] == 6


# ---------------------------------------------------------------------------------------------------------------------------
# 2. the bounded wait before a prefill forward
# ---------------------------------------------------------------------------------------------------------------------------
def test_before_a_prefill_the_eager_point_waits_for_a_fill_about_to_finish(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_HANDBACK_EAGER_WAIT_MS", "2000")
    w, gate, inside = _open_handback(gate_at=2)
    assert inside.wait(10.0)
    monkeypatch.setattr(w.ex, "_fill_thread_left_ms", lambda job: 200.0)  # its own rate: ~200 ms left
    threading.Timer(0.03, gate.set).start()  # it finishes 30 ms later
    t0 = time.perf_counter()
    assert hooks.handback_pre_run(_sched(), _batch("EXTEND")) == "landed"
    assert (time.perf_counter() - t0) < 1.5
    hb = w.ex.last_handback
    assert hb["eager_waits"] == 1 and hb["eager_wait_ms"] > 0 and _host_count(w) == [6, 6]


@pytest.mark.parametrize("mode", ["DECODE", "TARGET_VERIFY"])
def test_a_decode_or_verify_round_never_waits(monkeypatch, mode):
    monkeypatch.setenv("FLLIPER_FORMHP_HANDBACK_EAGER_WAIT_MS", "2000")
    w, gate, inside = _open_handback(gate_at=2)
    assert inside.wait(10.0)
    monkeypatch.setattr(w.ex, "_fill_thread_left_ms", lambda job: 1.0)
    t0 = time.perf_counter()
    try:
        assert hooks.handback_pre_run(_sched(), _batch(mode)) == "copying"
        assert (time.perf_counter() - t0) < 0.5 and w.ex._handback["eager_waits"] == 0 and _host_count(w) == [3, 3]
    finally:
        gate.set()
        _join(w)
    assert hooks.handback_pre_run(_sched(), _batch(mode)) == "landed"


@pytest.mark.parametrize("left", [None, 10_000.0])
def test_no_wait_without_a_rate_or_beyond_the_budget(monkeypatch, left):
    monkeypatch.setenv("FLLIPER_FORMHP_HANDBACK_EAGER_WAIT_MS", "300")
    w, gate, inside = _open_handback(gate_at=2)
    assert inside.wait(10.0)
    monkeypatch.setattr(w.ex, "_fill_thread_left_ms", lambda job: left)
    t0 = time.perf_counter()
    try:
        assert hooks.handback_pre_run(_sched(), _batch("EXTEND")) == "copying"
        assert (time.perf_counter() - t0) < 0.2 and w.ex._handback["eager_waits"] == 0  # the forward is not delayed for nothing
    finally:
        gate.set()
        _join(w)


def test_the_wait_is_bounded_and_flips_nothing_while_the_thread_copies(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_HANDBACK_EAGER_WAIT_MS", "1000")
    w, gate, inside = _open_handback(gate_at=2)
    assert inside.wait(10.0)
    monkeypatch.setattr(w.ex, "_fill_thread_left_ms", lambda job: 20.0)  # window max(2, 20 x 1.5) = 30 ms
    n_pub = len(w.pub)
    t0 = time.perf_counter()
    try:
        assert hooks.handback_pre_run(_sched(), _batch("EXTEND")) == "copying"
        dt = time.perf_counter() - t0
        assert 0.02 <= dt < 0.5 and w.ex._handback["eager_waits"] == 1
        assert _host_count(w) == [3, 3] and len(w.pub) == n_pub  # nothing flipped, nothing published
    finally:
        gate.set()
        _join(w)
    assert hooks.handback_pre_run(_sched(), _batch("EXTEND")) == "landed"


def test_the_rest_prediction_follows_the_threads_progress():
    w = PK._real_world()
    job = {"batches": [0] * 10, "pos": 0, "issued": False, "t0": time.perf_counter() - 0.1}
    assert w.ex._fill_thread_left_ms(job) is None
    job["pos"] = 5
    assert 90.0 <= w.ex._fill_thread_left_ms(job) <= 200.0  # 100 ms for 5 batches -> ~100 ms for the other 5
    job["pos"] = 10
    assert w.ex._fill_thread_left_ms(job) == 0.0


# ---------------------------------------------------------------------------------------------------------------------------
# 3. the fences stand: no flip before the fill event or a free channel, nothing unmapped
# ---------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("busy", ["a round is in flight", "the last table record is not acked by both peers yet",
                                  "the swap cascade is staging_down"])
def test_a_busy_channel_holds_the_flip_at_the_eager_point(busy):
    w, _g, _i = _open_handback()
    job = _join(w)
    n_pub = len(w.pub)
    w.state["busy"] = busy
    assert hooks.handback_pre_run(_sched(), _batch("EXTEND")) == "held"
    assert _host_count(w) == [3, 3] and len(w.pub) == n_pub and job["land_waits"] == 1 and w.holds[-1] is True
    w.state["busy"] = None
    assert hooks.handback_pre_run(_sched(), _batch("EXTEND")) == "landed" and _host_count(w) == [6, 6]


def test_the_fill_event_is_the_fence_even_after_a_wait(monkeypatch):
    """The copies issued, the GPU event not done (HeldLane): no flip at the eager point, with or without a wait budget."""
    monkeypatch.setenv("FLLIPER_FORMHP_HANDBACK_EAGER_WAIT_MS", "50")
    monkeypatch.setattr(ke, "_FillLane", PK._HeldLane)
    w, _g, _i = _open_handback(background=False)
    job = w.ex._fill_job
    assert job is not None and job["issued"]
    n_pub = len(w.pub)
    for mode in ("EXTEND", "DECODE"):
        assert hooks.handback_pre_run(_sched(), _batch(mode)) == "held"
        assert _host_count(w) == [3, 3] and len(w.pub) == n_pub
    PK._HeldLane.last.done = True
    assert hooks.handback_pre_run(_sched(), _batch("EXTEND")) == "landed" and _host_count(w) == [6, 6]


def test_the_eager_point_unmaps_nothing_and_changes_no_stage(monkeypatch):
    w, _g, _i = _open_handback()
    _join(w)

    def boom(*a, **k):
        raise AssertionError("the eager point must not edit rows / stages")

    for name in ("shrink", "grow", "set_transient", "_grow", "prestage", "_room_grow"):
        monkeypatch.setattr(w.ex, name, boom)
    monkeypatch.setattr(w.ex.arena, "set_rows", boom)
    k0, t0 = w.ex.k, w.ex.tokens
    assert hooks.handback_pre_run(_sched(), _batch("EXTEND")) == "landed"
    assert (w.ex.k, w.ex.tokens) == (k0, t0)


# ---------------------------------------------------------------------------------------------------------------------------
# 4. scope, switch, wiring
# ---------------------------------------------------------------------------------------------------------------------------
def test_switch_off_leaves_the_flip_to_the_tick(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_HANDBACK_EAGER", "0")
    w, _g, _i = _open_handback()
    _join(w)
    assert hooks.handback_pre_run(_sched(), _batch("EXTEND")) is None
    assert w.ex.handback_advance(wait_ms=100.0) is None
    assert _host_count(w) == [3, 3] and w.ex._handback is not None
    with caplog.at_level(logging.INFO, logger=ke.logger.name):
        w.ex.fill_free()  # the round tick flips it as before
        w.ex.handback_check()
    assert _host_count(w) == [6, 6] and w.ex._handback is None and w.ex.last_handback["eager_lands"] == 0
    assert " eager=0 eager_lands=0 " in _hb_lines(caplog)[-1]


def test_no_open_hand_back_no_eager_work():
    """A stage shrink's fill (no hand-back) keeps the tick: the eager point never calls fill_free for it."""
    w = PK._real_world()
    w.ex.background = True
    w.ex.grow(7000)
    w.ex.shrink(1000)  # a fill job without a hand-back
    ke.install(w.ex)
    calls = []
    w.ex.fill_free = lambda *a, **k: calls.append(1)
    assert hooks.handback_pre_run(_sched(), _batch("EXTEND")) is None and calls == []
    job = getattr(w.ex, "_fill_job", None)
    if job is not None and job.get("thread") is not None:
        job["thread"].join(10.0)


def test_side_read_and_broken_executor_hold_it(monkeypatch):
    w, _g, _i = _open_handback()
    _join(w)
    monkeypatch.setattr(hooks, "side_read_live", lambda: True)
    assert hooks.handback_pre_run(_sched(), _batch("EXTEND")) == "held: side read live" and _host_count(w) == [3, 3]
    monkeypatch.setattr(hooks, "side_read_live", lambda: False)
    s = _sched()
    s._formhp_kvelastic_broken = "RuntimeError: x"
    assert hooks.handback_pre_run(s, _batch("EXTEND")) is None and _host_count(w) == [3, 3]
    assert hooks.handback_pre_run(_sched(), _batch("EXTEND")) == "landed"


def test_a_failing_advance_is_named_once_and_the_tick_takes_over(monkeypatch, caplog):
    w, _g, _i = _open_handback()
    _join(w)
    n0 = hooks.pre_run_fails()
    monkeypatch.setattr(w.ex, "handback_advance", lambda **k: (_ for _ in ()).throw(RuntimeError("x")))
    with caplog.at_level(logging.WARNING, logger=hooks.logger.name):
        assert hooks.handback_pre_run(_sched(), _batch("EXTEND")) is None
    assert hooks.pre_run_fails() == n0 + 1
    w.ex.fill_free()
    assert _host_count(w) == [6, 6]


def test_long_forward_names_prefills_only():
    for mode, want in (("EXTEND", True), ("MIXED", True), ("SPLIT_PREFILL", True), ("DECODE", False),
                       ("TARGET_VERIFY", False)):
        assert hooks._long_forward(_batch(mode)) is want, mode
    assert hooks._long_forward(None) is False
    try:
        from flliper.srt.model_executor.forward_batch_info import ForwardMode
    except Exception:  # noqa: BLE001 -- the real enum is optional here
        return
    assert hooks._long_forward(_batch_real(ForwardMode.EXTEND)) is True
    assert hooks._long_forward(_batch_real(ForwardMode.TARGET_VERIFY)) is False
    assert hooks._long_forward(_batch_real(ForwardMode.DECODE)) is False


def _batch_real(fm):
    return types.SimpleNamespace(forward_mode=fm, reqs=())


def _loop_body(src, name):
    i = src.index(f"    def {name}(self")
    j = src.index("\n    def ", i + 10)
    return src[i:j]


@pytest.mark.parametrize("loop", ["event_loop_overlap", "event_loop_normal"])
def test_the_scheduler_calls_the_eager_point_between_the_batch_build_and_the_launch(loop):
    body = _loop_body(SCHED_PY.read_text(), loop)
    a = body.index("self.get_next_batch_to_run(")
    b = body.index("_formhp_hooks.handback_pre_run(self, batch)")
    c = body.index("self.run_batch(batch)")
    assert a < b < c
    assert "self._formhp_solo is True" in body[a:b + 1] or "self._formhp_solo is True" in body[b - 200:b]


# ---------------------------------------------------------------------------------------------------------------------------
# 5. ROOM SNAPSHOT FAST: the resident-cache credit before the shrink without the allocation-history trace ring
#    formb205 snapshot 3.6-4.4 ms before FORMHP-OWED-ALLOC armed (ring 200000 python stacks), 218-264 ms
#    after; formb206 471.4 + 215.7 ms in one give-back (CHUNK-ROOM "... + snapshot 471.4 ms").
# ---------------------------------------------------------------------------------------------------------------------------
import random  # noqa: E402
import sys  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402

MIB = 1 << 20


def _segs(rng, n=12):
    out = []
    for i in range(n):
        blocks = []
        for _ in range(rng.randint(1, 6)):
            blocks.append({"state": rng.choice(["inactive", "active_allocated", "active_pending_free"]),
                           "size": rng.choice([2, 20, 63, 64, 65, 128, 300, 1024]) * MIB,
                           "frames": [{"filename": "x.py", "line": 1, "name": "f"}] * 3})
        out.append({"device": rng.choice([0, 0, 0, 1]), "stream": rng.choice([7, 7, 9]),
                    "segment_pool_id": rng.choice([(0, 0), (0, 0), (1, 2)]), "segment_type": "large",
                    "total_size": sum(b["size"] for b in blocks), "blocks": blocks})
    return out


class _Snap:
    """torch.cuda.memory_snapshot: the same segments with or without the trace ring (the ring is not in the segment list)."""

    def __init__(self, segs):
        self.segs, self.calls = segs, []

    def __call__(self, mempool_id=None, include_traces=True):
        self.calls.append(include_traces)
        return self.segs


def _free_all(segs, dev=0):
    return sum(b["size"] for s in segs if s["device"] == dev for b in s["blocks"] if b["state"] == "inactive")


@pytest.mark.parametrize("seed", range(40))
def test_the_fast_credit_never_exceeds_the_full_snapshots(monkeypatch, seed):
    rng = random.Random(seed)
    segs = _segs(rng)
    snap = _Snap(segs)
    monkeypatch.setattr(torch_mod().cuda, "memory_snapshot", snap)
    lag = rng.choice([0, 0, 64 * MIB, 10_000 * MIB])  # a reserved-allocated reading below / at the segments' free bytes
    monkeypatch.setattr(SC, "alloc_cache_bytes", lambda dev: max(0, _free_all(segs) - lag))
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_SNAPSHOT_FAST", "0")
    full = cf.resident_cache_free_bytes(device=0, stream=7)
    assert snap.calls[-1] is True
    monkeypatch.delenv("FLLIPER_FORMHP_ROOM_SNAPSHOT_FAST")
    fast = cf.resident_cache_free_bytes(device=0, stream=7)
    assert snap.calls[-1] is False  # the trace ring is not serialised
    assert 0 <= fast <= full
    if lag == 0:
        assert fast == full  # same segments, same credit: nothing lost when the stats agree


def test_the_cap_binds_when_the_segments_claim_more_than_the_allocator_holds_free(monkeypatch):
    segs = [{"device": 0, "stream": 7, "segment_pool_id": (0, 0), "blocks": [{"state": "inactive", "size": 512 * MIB}]}]
    monkeypatch.setattr(torch_mod().cuda, "memory_snapshot", _Snap(segs))
    monkeypatch.setattr(SC, "alloc_cache_bytes", lambda dev: 100 * MIB)
    assert cf.resident_cache_free_bytes(device=0, stream=7) == 100 * MIB


def test_a_torch_without_the_keyword_takes_the_full_snapshot(monkeypatch):
    segs = [{"device": 0, "stream": 7, "segment_pool_id": (0, 0), "blocks": [{"state": "inactive", "size": 128 * MIB}]}]
    calls = []
    monkeypatch.setattr(torch_mod().cuda, "memory_snapshot", lambda: calls.append(1) or segs)
    monkeypatch.setattr(SC, "alloc_cache_bytes", lambda dev: 10_000 * MIB)
    n0 = cf.EMPTY_CACHE_STATS["snap_full"]
    assert cf.resident_cache_free_bytes(device=0, stream=7) == 128 * MIB and calls == [1]
    assert cf.EMPTY_CACHE_STATS["snap_full"] == n0 + 1


def test_an_unreadable_snapshot_gives_no_credit(monkeypatch):
    monkeypatch.setattr(torch_mod().cuda, "memory_snapshot",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("refused")))
    assert cf.resident_cache_free_bytes(device=0, stream=7) == 0


def torch_mod():
    import torch

    return torch


def _room_card(monkeypatch, gc_mib, free_mib=9000, levels=None):
    """The swapfast card on a fake arena (handback_1027's harness) with a counting memory_snapshot. ``levels``: the lent room
    as that many arena granules (a whole give-back leaves no sub-granule rest)."""
    SF = _sibling("test_formhp_swapfast_1027")
    card = SF._Card(free_mib=free_mib, general_cache_mib=gc_mib)
    ex = SF._elastic(card, transient_mib=2000 if levels is None else -(-levels * SF.LEVEL // MIB))
    ex._want_fill = False  # a HostKvElastic.__init__ field the stub skips (the give-back's owed / fill paths read it)
    calls = []
    seg = [{"device": 0, "stream": 0, "segment_pool_id": (0, 0), "blocks": [{"state": "inactive", "size": 256 * MIB}]}]

    def snap(mempool_id=None, include_traces=True):
        calls.append(include_traces)
        return seg

    stub = card.torch_stub()
    stub.cuda.memory_snapshot = snap
    stub.cuda.current_stream = lambda: types.SimpleNamespace(cuda_stream=0)
    monkeypatch.setattr(ke, "installed", lambda: ex)
    monkeypatch.setattr(cf, "room_linger_s", lambda: 0.0)
    monkeypatch.setattr(cf, "_host_general_cache", lambda: card.gc)
    monkeypatch.setattr(SC, "_corridor_floor_bytes", lambda: SF.FLOOR_MIB * MIB)
    monkeypatch.setattr(cf, "decode_verify_bytes", lambda: 0)
    monkeypatch.setitem(sys.modules, "torch", stub)
    f = cf.ChunkFit(16384, 64)
    f._avail = card.free
    return f, ex, calls


def test_no_eager_keep_part_no_snapshot_at_all(monkeypatch):
    """keep_regrow (the decode's cache, 0 with no general cache) + verify = 0: the credit is 0 either way -- no snapshot."""
    f, ex, calls = _room_card(monkeypatch, gc_mib=0)
    n0 = cf.EMPTY_CACHE_STATS["snap_skipped"]
    f.room(16384, 0, decode_live=True, long_queued=False)
    assert calls == [] and cf.EMPTY_CACHE_STATS["snap_skipped"] == n0 + 1


def test_with_an_eager_keep_part_the_room_reads_the_fast_snapshot(monkeypatch):
    f, ex, calls = _room_card(monkeypatch, gc_mib=512)
    f.room(16384, 0, decode_live=True, long_queued=False)
    assert calls == [False]


def test_switch_off_the_room_reads_the_full_snapshot_as_before(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_SNAPSHOT_FAST", "0")
    f, ex, calls = _room_card(monkeypatch, gc_mib=0)
    f.room(16384, 0, decode_live=True, long_queued=False)
    assert calls == [True]


def test_the_handback_line_names_the_snapshot_ms(caplog):
    w, _g, _i = _open_handback()
    _join(w)
    w.ex._handback["snapshot_ms"] = 4.2
    with caplog.at_level(logging.INFO, logger=ke.logger.name):
        hooks.handback_pre_run(_sched(), _batch("EXTEND"))
    assert " snapshot_ms=4.2" in _hb_lines(caplog)[-1]


# ---------------------------------------------------------------------------------------------------------------------------
# 6. FORMHP-OWED-ALLOC LEAN: the live blocks' stacks only (no history ring), the window enforced at every lend / give-back
#    formb205 armed (ring 200000, python stacks) -> the room snapshot 4 -> 218-264 ms; formb206 armed and
#    still recording (no owed event: the window was checked only at an owed rest).
# ---------------------------------------------------------------------------------------------------------------------------
from flliper.srt import formhp_owed_alloc as OA  # noqa: E402


class _HistMem:
    def __init__(self):
        self.arms, self.calls = [], []

    def _record_memory_history(self, enabled="all", **kw):
        self.arms.append(dict(kw, enabled=enabled))
        self.calls.append(("history", enabled))

    def _snapshot(self):
        self.calls.append(("snapshot",))
        fr = [{"filename": "/x/flliper/srt/layers/moe/door.py", "line": 41, "name": "grow_buf"}]
        return {"segments": [{"device": 0, "segment_pool_id": (0, 0), "stream": 7, "total_size": 1600 * MIB, "blocks": [
            {"state": "active_allocated", "size": 900 * MIB, "frames": fr},
            {"state": "inactive", "size": 700 * MIB, "frames": []}]},
            {"device": 0, "segment_pool_id": (0, 0), "stream": 7, "total_size": 264 * MIB, "blocks": [  # a pinned segment
                {"state": "active_allocated", "size": 8 * MIB, "frames": fr},
                {"state": "inactive", "size": 256 * MIB, "frames": []}]}]}

    def _dump_snapshot(self, path):
        self.calls.append(("dump", path))


@pytest.fixture
def hist(monkeypatch):
    OA.reset_for_tests()
    monkeypatch.delenv("FLLIPER_FORMHP_OWED_ALLOC_FULL", raising=False)
    mem = _HistMem()
    monkeypatch.setattr(OA, "_memory", lambda: mem)
    yield mem
    OA.reset_for_tests()


def test_the_default_arms_the_live_stacks_only_no_history_ring(hist):
    assert OA.on_lend(now=0.0) is True
    assert hist.arms == [{"enabled": "state", "context": "state", "stacks": "python"}]  # no "all", no max_entries ring


def test_the_full_form_is_a_switch(hist, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_OWED_ALLOC_FULL", "1")
    assert OA.on_lend(now=0.0) is True
    assert hist.arms == [{"enabled": "all", "context": "alloc", "stacks": "python", "max_entries": OA.MAX_ENTRIES}]


@pytest.mark.parametrize("closer", ["lend", "back"])
def test_repro_formb206_the_window_closes_without_an_owed_event(hist, closer):
    assert OA.on_lend(now=0.0) is True
    assert OA.on_lend(now=OA.WINDOW_S - 1.0) is False and ("history", None) not in hist.calls  # inside the window: armed
    assert OA.on_back(now=OA.WINDOW_S - 1.0) is False and ("history", None) not in hist.calls
    t = OA.WINDOW_S + 1.0  # Was 497 s after arming; any later lend / full give-back closes it now
    if closer == "lend":
        OA.on_lend(now=t)
    else:
        assert OA.on_back(now=t) is True
    assert ("history", None) in hist.calls and not [c for c in hist.calls if c[0] == "dump"]
    assert OA.on_lend(now=t + 1.0) is False and len(hist.arms) == 2  # one shot: never re-armed


def test_lean_keeps_the_diagnosis_the_instrument_was_built_for(hist, tmp_path, monkeypatch):
    """formb147's question -- WHICH live allocation keeps the room owed: the sites (live blocks' stacks) and the pin lines
    (segments) come from the state the LEAN form keeps; the dump is written; the recording stops."""
    monkeypatch.setenv("FLLIPER_PDFLIP_EVIDENCE_DIR", str(tmp_path))
    OA.on_lend(now=0.0)
    sites = OA.on_owed(2366 * MIB, now=74.0)
    assert sites and sites[0] == ("flliper/srt/layers/moe/door.py:41 grow_buf", 908 * MIB, 2)
    assert [c for c in hist.calls if c[0] == "dump"] and ("history", None) in hist.calls
    pins = OA.pin_lines(hist._snapshot())  # segments + blocks: the same input in both forms
    assert pins and pins[0].startswith("PIN free=256 MiB of a 264 MiB segment")


def test_a_full_give_back_runs_the_window_check(monkeypatch):
    f, ex, _calls = _room_card(monkeypatch, gc_mib=0, free_mib=30000, levels=8)
    ex.give_back_fit = lambda want, budget: 0  # the card pays the room whole (the stub arena leaves a sub-granule rest)
    backs = []
    monkeypatch.setattr(OA, "on_back", lambda now=None: backs.append(1) or False)
    f.room(16384, 0, decode_live=True, long_queued=False)
    assert ex.transient == 0 and not ex.room_owed
    assert backs == [1]
