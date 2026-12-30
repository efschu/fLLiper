# SPDX-License-Identifier: Apache-2.0
"""formhp-pdconc-1029, Q1 review pdconc1b (30.10.) MUSS 2-4 + S1/S2/S3: decode graphs on the whole card by default, thread B's
workspaces zeroed before every side chunk, thread B one persistent (pre-warmed) thread, its backend built and booked at
construction (never lazily), TSAFE=0 = stage 1 (named) instead of a refused side chunk."""

from __future__ import annotations

import contextlib
import os
import threading

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt import formhp_pdconc as P
from flliper.srt import formhp_pdconc_tsafe as T
from flliper.srt import formhp_side_thread as ST
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in list(os.environ):
        if k.startswith("FLLIPER_FORMHP_PDCONC"):
            monkeypatch.delenv(k, raising=False)
    P.reset_for_tests()
    yield
    P.reset_for_tests()


# --- MUSS 2 ------------------------------------------------------------------------------------------------------------------
def test_musst2_capture_at_side_ready_is_the_whole_card(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")

    class FakeStream:
        @staticmethod
        def priority_range():
            return (0, -5)

        def __init__(self, priority=0):
            self.priority = priority

    monkeypatch.setattr(torch.cuda, "Stream", FakeStream)
    P.set_side_ready(lambda: (True, "test"))
    try:
        P._GREEN.update(split=("P", "D"), tried=True)  # a partition exists
        with P.decode_capture_scope():
            st = P.capture_stream(0)
        assert isinstance(st, FakeStream) and st.priority == -4  # whole card, one below the greatest (the round's branches have that, qwen-v100-1223) -- not "D"
        assert not P.green_decode_on()
    finally:
        P.set_side_ready(lambda: (False, "stage 1b not wired"))


# --- MUSS 3 ------------------------------------------------------------------------------------------------------------------
def _target_harness(monkeypatch, order):
    class Ev:
        def record(self, s):
            order.append("ev_out")

    class S:
        def wait_event(self, ev):
            order.append("wait_in")

    monkeypatch.setattr(torch.cuda, "set_device", lambda d: None)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", Ev)

    class MW:
        def forward_extend_target(self, batch):
            order.append("target")
            return "out"

    sched = type("Sched", (), {})()
    sched.model_worker = MW()
    ops = P.scheduler_side_ops(sched)
    return ops, {"device": 0, "stream": S(), "ev_in": object()}


def test_musst3_side_chunk_zeroes_the_side_workspaces_before_the_target(monkeypatch):
    # p2wide-1103 follow-up: SIDE_ZEROED is a module-global counter; the second width parameter (capw0 after capw1) saw the first one's chunk (2 == 1). It starts at
    # zero here (monkeypatch restores it), so the scenario is the same under both width rules.
    monkeypatch.setitem(P.SIDE_ZEROED, "chunks", 0)
    monkeypatch.setitem(P.SIDE_ZEROED, "buffers", 0)
    order = []
    monkeypatch.setattr(T, "zero_side_workspaces", lambda: order.append("zero") or 3)
    ops, t = _target_harness(monkeypatch, order)
    assert ops.target("batch", t) == "out"
    assert order == ["wait_in", "zero", "target", "ev_out"]
    assert P.SIDE_ZEROED["chunks"] == 1 and P.SIDE_ZEROED["buffers"] == 3


def test_musst3_zeroing_failure_is_named_and_the_chunk_runs(monkeypatch):
    order = []

    def boom():
        raise RuntimeError("no workspace")

    monkeypatch.setattr(T, "zero_side_workspaces", boom)
    ops, t = _target_harness(monkeypatch, order)
    assert ops.target("batch", t) == "out"


# --- MUSS 4 ------------------------------------------------------------------------------------------------------------------
def test_musst4_side_lane_runs_every_chunk_on_one_persistent_thread():
    lane = P.SideLane()
    seen = []
    for _ in range(3):
        lane.start(lambda post, stop: seen.append(threading.get_ident()) or "done")
        ok, out, err = lane.take()
        assert ok and out == "done" and err is None
    assert len(set(seen)) == 1  # one long-lived thread, not one per chunk
    if T.enabled():  # thread B is formhp_pdconc_tsafe's worker -- the thread prepare_side warmed cuBLAS on
        assert seen[0] == T._side_thread().worker.thread.ident


def test_musst4_side_inflight_sees_the_side_chunk():  # S3
    lane = P.SideLane()
    inside = []
    lane.start(lambda post, stop: inside.append(T.side_inflight()))
    lane.take()
    assert inside == [1] and T.side_inflight() == 0


class Runner:
    def __init__(self):
        self.attn_backend = "decode"
        self.gpu_id = 0


def test_musst4_no_lazy_backend_build_on_thread_b(monkeypatch):
    built = []
    monkeypatch.setattr(T, "_SIDE_BACKENDS", {})
    real = T.side_prefill_backend

    def spy(mr, *, build=True):
        built.append(build)
        return real(mr, build=build)

    monkeypatch.setattr(T, "side_prefill_backend", spy)
    with pytest.raises(T.SideThreadRefused):
        with ST.side_prefill_backend(Runner()):
            pass
    assert built == [False]


def test_musst4_prepared_at_construction_and_booked(monkeypatch):
    calls = []
    monkeypatch.setattr(T, "side_prefill_backend", lambda mr, build=True: calls.append(("backend", build)) or "be")
    monkeypatch.setattr(T, "side_stream", lambda dev=None: "side-stream")
    monkeypatch.setattr(T, "prewarm_side_thread", lambda dev, stream=None: calls.append(("warm", stream)) or {"ms": 1.0})
    monkeypatch.setattr(T, "zero_side_workspaces", lambda: calls.append(("zero",)) or 1)
    sched = type("Sched", (), {})()
    sched.tp_worker = type("W", (), {"model_runner": Runner()})()
    ok, why = P.prepare_side_at_construction(sched)
    assert ok, why
    assert calls == [("backend", True), ("warm", "side-stream"), ("zero",)]
    from flliper.srt import formhp_plan as FP

    # 384 attention workspace + 88 cuBLAS + 1 thread B's own eager input registry (formhp-sideeager-1102, SIDE_EAGER_INPUT_MIB)
    assert FP.host_post_pool_items_mib().get(FP.PDCONC_SIDE_ITEM) == P.side_booking_mib() == 384 + 88 + P.SIDE_EAGER_INPUT_MIB == 473
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_SIDE", "0")
    assert FP.PDCONC_SIDE_ITEM not in FP.host_post_pool_items_mib()  # the kill switch leaves the plan as it was
    ok, why = P.prepare_side_at_construction(sched)
    assert not ok


# --- S1 ----------------------------------------------------------------------------------------------------------------------
def test_s1_tsafe_off_is_stage_1_not_an_abort(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_TSAFE", "0")
    ok, why = P.side_path_ready()
    assert not ok and "TSAFE" in why
    ok, why = P.adapters_ready(object())
    assert not ok and "TSAFE" in why
    assert P.side_booking_mib() == 0


# --- S14 ---------------------------------------------------------------------------------------------------------------------
def test_s14_overdue_side_chunk_is_named_report_only(monkeypatch):
    t = [0.0]
    d = P.SideDriver(object(), ops=None, clock=lambda: t[0])

    class Lane:
        jobs = 0

        def pump(self):
            return 0

        def finished(self):
            return False

    d.lane = Lane()
    d.batch, d.t_launch, d._overdue_n = "chunk", 0.0, 0
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_SIDE_OVERDUE_S", "30")
    t[0] = 10.0
    assert d.poll() is None and getattr(d, "overdue_named", 0) == 0
    t[0] = 31.0
    assert d.poll() is None and d.overdue_named == 1
    t[0] = 45.0
    d.poll()
    assert d.overdue_named == 1  # once per period, not every iteration
    t[0] = 61.0
    d.poll()
    assert d.overdue_named == 2 and d.batch == "chunk"  # nothing killed: the chunk is still in flight


# --- S2 (plan part) ----------------------------------------------------------------------------------------------------------
def test_s2_pdconc_kill_switch_books_no_lane_bytes(monkeypatch):
    from flliper.srt import formhp_plan as FP

    assert FP.pdconc_lane_bytes() > 0
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC", "0")
    assert FP.pdconc_lane_bytes() == 0
    assert FP.PDCONC_SIDE_ITEM not in FP.host_post_pool_items_mib()


# --- S4: chunk64's copy-wait price under pdconc ----------------------------------------------------------------------------
def test_s4_copy_wait_price_counts_the_decode_turns():
    from flliper.srt import formhp_chunk_fit as cf

    kw = dict(line=(300.0, 0.15), conv_ms=2.0, bg_ms=4.0)
    ok0, why0 = cf.copy_wait_price(600, 64, 30000, 16384, 64, **kw)
    assert "beside" not in why0
    P.state().proven = True
    P.state().read = P._Read(rid="x", total=40000, beside=True, t0=0.0)
    ok1, why1 = cf.copy_wait_price(600, 64, 30000, 16384, 64, **kw)
    assert "share 0.50" in why1

    def costs(why):
        import re

        nums = re.findall(r"= (\d+) ms", why)
        return float(nums[1]), float(nums[-1])  # cost_wait, cost_narrow

    w0, n0 = costs(why0)
    w1, n1 = costs(why1)
    assert w1 > w0 and n1 <= n0  # the wait costs the turns, a narrow chunk covers more copy-down


# --- S16: the C++ round engine never issues a replay on another stream than the one lanes.begin ordered ----------------------
def test_s16_engine_round_refused_on_a_stream_other_than_the_lane_begin_stream(monkeypatch):
    """lanes.begin (R-L2) orders lane D behind the tier-map record with a wait on the CURRENT Python stream (before_replay ->
    _round_start, also with device=False). The engine may only issue the round on that same stream: formhp_cxx_tail._gates
    refuses ('stream') when the current stream is not the engine's -- the round then takes the Python path on the current
    stream. Pinned here (Q1 pdconc1b S16)."""
    import types

    from flliper.srt.speculative import dflash_draft_chain as dc
    from flliper.srt.speculative import formhp_cxx_tail as ct

    m = types.SimpleNamespace(_on_owner_stream=lambda: True, _in_exact=False, _host_free_lb=1 << 30)
    w = types.SimpleNamespace(block_size=8, _solo_pool_mapper=m, draft_window_size=2048, _draft_chain_struct=lambda b, r: None)
    t = ct.CxxTail(w)
    monkeypatch.setattr(dc, "gate_launch", lambda **k: None)
    monkeypatch.setattr(t, "_fingerprint", lambda c: ("fp",))
    rec = types.SimpleNamespace(plan_sigs=[], nested_owners=[])
    e = ct.Entry(key=(1, False, 0, False, None), state="armed", pid=-1, rec=rec, fingerprint=("fp",))
    c = types.SimpleNamespace(bs=1, batch=types.SimpleNamespace(seq_lens_cpu=None), draft_input=types.SimpleNamespace(nxt_kv_lens_cpu=None),
                              seq_lens_cpu_ready=None)
    t._stream_handle = 0x10  # the engine's stream
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: types.SimpleNamespace(cuda_stream=0x10))
    assert t._gates(e, c) == ""
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: types.SimpleNamespace(cuda_stream=0x20))
    assert t._gates(e, c) == "stream"


# --- formb202pd boot death (30.10.): the side booking comes out of the expert space, not the KV minimum -------------
def test_formb202pd_side_booking_paid_by_the_experts_not_the_kv_budget(monkeypatch):
    """formb202pd: the pool budget lost the 472 MiB post-pool item while the plan only RENAMED it inside the measured host runtime
    lump (unnamed rest 0.50 -> 0.04 GiB): the expert space stayed, the KV budget went 203 MiB below zero before one token. Now the
    item is added to the host runtime post -> the expert space pays it (VRAM = experts, elastic); the KV post does not move."""
    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_plan as FP

    def boot():
        return fc.solve_boot_plan(fc.BootInputs(budgets_mib=(32607, 20480, 20480))).plan

    on = boot()
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_SIDE", "0")
    off = boot()
    side_gib = 473 / 1024.0  # 384 + 88 + 1 (formhp-sideeager-1102: thread B's own eager input registry)
    assert on.posts.host_runtime_gib == pytest.approx(off.posts.host_runtime_gib + side_gib)
    assert on.fixed_gib[0] == pytest.approx(off.fixed_gib[0] + side_gib)  # the host's fixed posts carry it
    assert on.expert_gib[0] == pytest.approx(off.expert_gib[0] - side_gib, abs=1e-6)  # ... paid by the expert space
    assert on.slots[0] <= off.slots[0]
    assert on.fixed_gib[1:] == off.fixed_gib[1:] and on.expert_gib[1:] == off.expert_gib[1:]  # peers untouched
    assert on.posts.kv_bytes_per_token == off.posts.kv_bytes_per_token and on.posts.context_tokens == off.posts.context_tokens
    # the post-pool reserve keeps it free for the allocation at detach (the KV pool budget loses what the experts gave)
    monkeypatch.delenv("FLLIPER_FORMHP_PDCONC_SIDE")
    assert FP.host_post_pool_items_mib().get(FP.PDCONC_SIDE_ITEM) == 473


def test_formb202pdb_tier_map_identical_on_host_and_peer_with_side_on_and_off(monkeypatch):
    """formb202pdb (36f0282bf check_declarations: rank 1 tier_map 98d1e715.. vs rank 0 fbf3b149..): every rank solves
    the host's slots; the side booking read THIS rank's cuBLAS figures (sm86 on a 3080: 4 + 8 MiB, sm120 on the 5090: 56 + 32,
    plus the host's measurement). Now the plan -- and the tier map -- is the same whatever device the solving rank has."""
    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_pf_overlap as pfo
    from flliper.srt.layers.moe.formhp_control import tier_map_digest

    def solve(major, measured):
        monkeypatch.setattr(pfo, "_sm_major", lambda: major)
        monkeypatch.setattr(pfo, "_cuda_live", lambda: False)
        pfo.note_measured_child_mib(measured)
        b = fc.solve_boot_plan(fc.BootInputs(budgets_mib=(32607, 20480, 20480)))
        return b.plan.slots, tier_map_digest(b.tier_map())

    try:
        for side in ("1", "0"):
            monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_SIDE", side)
            host = solve(12, 140.0)  # the 5090 after its own construction measured one child
            peer = solve(8, None)  # a 3080 (sm86), nothing measured
            assert host == peer, (side, host[0], peer[0])
    finally:
        pfo.note_measured_child_mib(None)


def test_side_item_books_at_capture_in_the_vram_ledger():
    from flliper.srt import formhp_vram_ledger as VL

    assert VL._RUNTIME_ITEM_PHASE["pdconc side thread attention workspace + cuBLAS"] == "capture"
