# SPDX-License-Identifier: Apache-2.0
"""formhp-cpucold2-1026: the CPU tier's STEALING run (chunk claims, the caller computes too, per-item phase order).

Acceptance:
  * bit-identical to the fused static-slice run (steal=0) for every token count, several experts, one and two pools,
    a parked pool, and through the door adapter's C body (formhp_tier_run_refs);
  * a run completes while a worker's cpu is taken by another thread (the measured stall: 84 -> 441-592 us median with
    one competitor on one worker cpu) -- asserted on the CALLER doing work, not on a wall time (shared host);
  * late workers never corrupt a later launch: steal runs interleaved with place() / probe (launches that wait for
    every worker) stay exact;
  * the knob is ON by default.

CPU only, one file, plain pytest (never -n). Synthetic experts, no checkpoint, no GPU.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import time

import pytest
import torch

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
from flliper.srt.layers.moe import formhp_cpu_tier as T

pytestmark = pytest.mark.skipif(not k.cpu_has_avx2(), reason="needs avx2/fma/f16c")

H, I = 2560, 640


def proj(n, kk, seed):
    g = torch.Generator().manual_seed(seed)
    w = torch.randint(0, 256, (n, kk // 2), dtype=torch.uint8, generator=g)
    s = (torch.rand((n, kk // 16), generator=g) * 0.2 + 0.01).to(torch.float8_e4m3fn)
    return (w, s, 0.0021)


def expert(seed):
    return k.expert_from_native_projections(proj(I, H, seed), proj(I, H, seed + 1), proj(H, I, seed + 2))


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int32)


def _phys():
    """One cpu per allowed core; when only SMT siblings are allowed (``taskset -c 16-23`` beside a live NF boot, whose CPU tier
    owns cpus 0-15) the allowed cpus themselves."""
    allowed = set(os.sched_getaffinity(0))
    out = []
    for c in T.detect_ccds():
        out.extend(x for x in c.physical if x in allowed)
    return out or sorted(allowed)


def tier(steal, pools=1, threads=4, **knobs):
    phys = _phys()[: max(2, threads)]
    if pools == 1:
        ccds = [T.Ccd(0, tuple(phys), tuple(phys))]
    else:  # a fake two-CCD split of the allowed cores: exercises the multi-pool launch
        h = len(phys) // 2
        ccds = [T.Ccd(0, tuple(phys[:h]), tuple(phys[:h])), T.Ccd(1, tuple(phys[h:]), tuple(phys[h:]))]
    return T.CpuTier(ccds=ccds, knobs=dict(steal=steal, hugepages=0, **knobs))


def run_both(experts, xs, **kw):
    out = {}
    for steal in (0, 1):
        with tier(steal, **kw) as t:
            placed = t.place(experts)
            out[steal] = t.run(list(zip(placed, xs)))
            if steal:
                out["stats"] = t.steal_stats()
    return out


@pytest.mark.parametrize("nt", [1, 2, 3, 5, 8])
def test_steal_is_bit_identical_to_fused(nt):
    ex = [expert(11), expert(21), expert(31)]
    g = torch.Generator().manual_seed(nt)
    xs = [torch.randn(nt, H, generator=g) * (1 + i) for i in range(3)]
    r = run_both(ex, xs)
    for i, (u, v) in enumerate(zip(r[0], r[1])):
        assert torch.equal(bits(u), bits(v)), f"expert {i} nt={nt}: the stealing run differs from the fused run"
    st = r["stats"]
    assert st["runs"] >= 1 and st["chunks_caller"] + st["chunks_workers"] > 0


@pytest.mark.parametrize("chunk", [1, 4096, 1 << 20])
def test_chunk_size_does_not_change_the_result(chunk):
    """1 byte = one row (gate/up) / one row pair (down) per claim; 1 MiB = a whole phase of an item in one claim."""
    ex = [expert(41), expert(51)]
    g = torch.Generator().manual_seed(3)
    xs = [torch.randn(4, H, generator=g) for _ in range(2)]
    with tier(0) as t:
        ref = t.run(list(zip(t.place(ex), xs)))
    with tier(1, steal_chunk_bytes=chunk) as t:
        got = t.run(list(zip(t.place(ex), xs)))
    for u, v in zip(ref, got):
        assert torch.equal(bits(u), bits(v)), f"chunk_bytes={chunk} changes the result"


def test_two_pools_and_a_parked_pool():
    if len(_phys()) < 4:
        pytest.skip("needs 4 physical cores")
    ex = [expert(61), expert(71), expert(81)]
    g = torch.Generator().manual_seed(5)
    xs = [torch.randn(2, H, generator=g) for _ in range(3)]
    r = run_both(ex, xs, pools=2)
    for u, v in zip(r[0], r[1]):
        assert torch.equal(bits(u), bits(v))
    with tier(1, pools=2) as t:
        placed = t.place(ex)
        t.set_active_ccds([0])  # pool 1 parked: its workers are not launched, the result must not change
        got = t.run(list(zip(placed, xs)))
    for u, v in zip(r[0], got):
        assert torch.equal(bits(u), bits(v)), "a parked pool changes the stealing run's result"


def test_door_adapter_body_is_identical_with_and_without_steal():
    """formhp_tier_run_refs = the poller's adapter body (miss union, run, routing combine)."""
    R, K, E = 8, 10, 6
    ex = [expert(100 + 3 * i) for i in range(E)]
    g = torch.Generator().manual_seed(9)
    x = torch.randn(R, H, generator=g).to(torch.bfloat16)
    ids = torch.full((R, K), -1, dtype=torch.int32)
    for r in range(R):  # 1-3 cold lookups per row, shared experts across rows (the verify window's shape)
        for j in range(1 + r % 3):
            ids[r, j] = (r + 2 * j) % E
    w = torch.rand(R, K, generator=g)
    outs = {}
    for steal in (0, 1):
        with tier(steal) as t:
            placed = t.place(ex)
            refs = (k.ExpertRef * E)()
            for i, p in enumerate(placed):
                refs[i].gu, refs[i].down = p.gu.data_ptr(), p.down.data_ptr()
                refs[i].sg, refs[i].su, refs[i].sd = p.sg, p.su, p.sd
                refs[i].n_embd, refs[i].n_ff = p.n_embd, p.n_ff
            out = torch.empty(R, H, dtype=torch.float32)
            from flliper.srt.layers.moe.formhp_door_runtime import Geom, TierCall

            c = TierCall()
            c.seq, c.layer, c.n_rows = 1, 0, R
            c.x, c.ids, c.w, c.out = x.data_ptr(), ids.data_ptr(), w.data_ptr(), out.data_ptr()
            c.geom = Geom(max_rows=R, hidden=H, topk=K, nslot=2)
            L = k.lib()
            fn = L.formhp_tier_run_refs
            fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
            fn.restype = ctypes.c_int
            assert fn(t.group_handle, ctypes.addressof(refs), E, ctypes.addressof(c), None) == 0
            outs[steal] = out
    assert torch.equal(bits(outs[0]), bits(outs[1])), "door adapter body differs between the stealing and the fused run"


def test_run_completes_with_a_worker_cpu_taken_and_the_caller_computes():
    """One spinning competitor pinned to a worker's cpu (the production stall). The stealing run must finish and the
    caller must have taken chunks itself; results stay exact. No wall-time assertion (shared host)."""
    phys = _phys()
    if len(phys) < 2:
        pytest.skip("needs 2 physical cores")
    ex = [expert(201), expert(211)]
    g = torch.Generator().manual_seed(13)
    xs = [torch.randn(1, H, generator=g) for _ in range(2)]
    with tier(0, threads=2) as t:
        ref = t.run(list(zip(t.place(ex), xs)))
    with tier(1, threads=2) as t:
        placed = t.place(ex)
        cpu = t.pool_cpus[0][1][-1]
        comp = subprocess.Popen(["taskset", "-c", str(cpu), sys.executable, "-c", "while True: pass"])
        try:
            time.sleep(0.2)
            for _ in range(50):
                got = t.run(list(zip(placed, xs)))
                for u, v in zip(ref, got):
                    assert torch.equal(bits(u), bits(v))
        finally:
            comp.kill()
            comp.wait()
        st = t.steal_stats()
    assert st["runs"] >= 50 and st["chunks_caller"] > 0, st


def test_late_workers_never_corrupt_a_waiting_launch():
    """Steal runs (no wait for the workers) back to back with place() and the cpu probe (launches that wait for every
    worker's pending decrement): the quiesce must keep both exact and the probe must see every worker."""
    ex = [expert(301), expert(311)]
    g = torch.Generator().manual_seed(17)
    xs = [torch.randn(3, H, generator=g) for _ in range(2)]
    with tier(0) as t:
        ref = t.run(list(zip(t.place(ex), xs)))
    with tier(1, spin_us=0) as t:  # workers sleep after every call: the late-wake path is the common one
        placed = t.place(ex)
        for i in range(40):
            got = t.run(list(zip(placed, xs)))
            for u, v in zip(ref, got):
                assert torch.equal(bits(u), bits(v)), f"iteration {i}"
            if i % 5 == 0:
                placed = t.place(ex)
            if i % 7 == 0:
                seen = t.probe_pinning()
                assert all(len(p) == len(c) for p, (_, c) in zip(seen, t.pool_cpus))


def test_late_worker_of_the_previous_run_cannot_claim_into_the_next_one():
    """formb19b deadline_done: n0/n1 were raised before the claim words were reopened, so a late worker still on
    the previous generation could CAS the old word against the NEW count, compute a chunk of the new tables and count it
    twice -> done overshoot -> the caller waits forever (no DONE) / phase 1 on an incomplete ff. The test hook widens the
    window between the table rebuild and the reopening to 200 us; item counts change every run (the trigger), workers sleep
    after each run (late wake-ups) and a spinner takes one worker cpu. Before the fix: hung after 9 runs; after: every run
    exact, none refused."""
    import threading

    cpus = _phys()
    if len(cpus) < 3:
        pytest.skip("needs 3 cpus")
    ex = [expert(901 + 3 * i) for i in range(4)]
    g = torch.Generator().manual_seed(1)
    xs = [torch.randn(1, H, generator=g) for _ in range(4)]
    with tier(0, threads=3) as t:
        pl = t.place(ex)
        refs = {n: t.run(list(zip(pl[:n], xs[:n]))) for n in (1, 2, 3, 4)}
    res = {"bad": 0, "done": 0}
    with tier(1, threads=3, spin_us=0) as t:
        pl = t.place(ex)
        comp = subprocess.Popen(["taskset", "-c", str(t.pool_cpus[0][1][-1]), sys.executable, "-c", "while True: pass"])
        k.lib().formhp_steal_test_gap(200_000)

        def go():
            for it in range(300):
                n = (1, 4, 2, 4, 1, 3)[it % 6]
                got = t.run(list(zip(pl[:n], xs[:n])))
                res["bad"] += not all(torch.equal(bits(a), bits(b)) for a, b in zip(refs[n], got))
                res["done"] += 1

        th = threading.Thread(target=go, daemon=True)
        try:
            th.start()
            th.join(timeout=60)
        finally:
            k.lib().formhp_steal_test_gap(0)
            comp.kill()
            comp.wait()
        assert not th.is_alive(), f"the stealing run hung (lost/overshot done count) after {res['done']} runs"
        st = t.steal_stats()
    assert res == {"bad": 0, "done": 300}, res
    assert st["protocol_errors"] == 0, st


def test_steal_is_on_by_default():
    assert T.CpuTier.default_knobs()["steal"] == 1


# ---------------------------------------------------------------------------------------------------------------------
# background threads (swap staging) off the CPU tier's cpus
# ---------------------------------------------------------------------------------------------------------------------
def _in_thread(fn):
    import threading

    box = {}

    def run():
        box["line"] = fn()
        box["aff"] = sorted(os.sched_getaffinity(0))
        box["nice"] = os.getpriority(os.PRIO_PROCESS, threading.get_native_id())

    t = threading.Thread(target=run)
    t.start()
    t.join()
    return box


def test_cpu_tier_reserves_its_worker_cpus_and_releases_them():
    before = set(T.reserved_cpus())
    with tier(1, threads=2) as t:
        workers = {c for _, cs in t.pool_cpus for c in cs}
        assert workers <= set(T.reserved_cpus())
    assert set(T.reserved_cpus()) == before


def test_background_thread_leaves_the_worker_cpus_and_raises_nice(monkeypatch):
    allowed = sorted(os.sched_getaffinity(0))
    if len(allowed) < 3:
        pytest.skip("needs 3 cpus")
    monkeypatch.setenv("FLLIPER_FORMHP_BG_PIN", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_BG_NICE", "5")
    T.reserve_cpus(allowed[:2])
    try:
        box = _in_thread(lambda: T.pin_background_thread("test-bg"))
    finally:
        T.release_cpus(allowed[:2])
    assert not set(box["aff"]) & set(allowed[:2]), box
    assert set(box["aff"]) == set(allowed[2:]) - set(T.reserved_cpus())
    assert box["nice"] >= 5 and "FORMHP-BG-PIN thread=test-bg cpus=" in box["line"]
    assert sorted(os.sched_getaffinity(0)) == allowed, "the CALLING thread only: the main thread keeps its affinity"


def test_background_pin_off_and_no_free_cpu_leave_the_thread_unchanged(monkeypatch):
    allowed = sorted(os.sched_getaffinity(0))
    monkeypatch.setenv("FLLIPER_FORMHP_BG_PIN", "0")
    T.reserve_cpus(allowed[:1])
    try:
        box = _in_thread(lambda: T.pin_background_thread("test-bg"))
    finally:
        T.release_cpus(allowed[:1])
    assert box["aff"] == allowed and box["line"] == ""
    monkeypatch.setenv("FLLIPER_FORMHP_BG_PIN", "1")
    T.reserve_cpus(allowed)
    try:
        box = _in_thread(lambda: T.pin_background_thread("test-bg", nice=0))
    finally:
        T.release_cpus(allowed)
    assert box["aff"] == allowed and "no free cpu" in box["line"]


def test_swap_staging_thread_pins_itself(monkeypatch):
    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    calls = []
    monkeypatch.setattr(T, "pin_background_thread", lambda name, nice=None: calls.append(name) or "")
    drv = SC.CascadeSwapDriver.__new__(SC.CascadeSwapDriver)  # only the background-worker half is exercised
    import queue
    import threading

    drv.device, drv._stream, drv._q, drv._done, drv._bg_error = None, None, queue.Queue(), threading.Event(), None
    drv._q.put(lambda: None)
    drv._q.put(None)
    drv._worker()
    assert calls == ["formhp-swap-stage"]


# ---------------------------------------------------------------------------------------------------------------------
# FORMHP-GRAPHCLOCK carries the stealing-run counters (the door split the next boot reads)
# ---------------------------------------------------------------------------------------------------------------------
def _stamps(layers):
    from flliper.srt import formhp_graphclock as gc

    X = torch.zeros((layers, gc.TRACE_STRIDE), dtype=torch.int64)
    D = torch.zeros((layers, gc.TRACE_STRIDE), dtype=torch.int64)
    t = 10_000_000
    for l in range(layers):
        x = [t, t + 4_000, t + 58_000, t + 500_000, t + 506_000]
        d = [t + 5_000, t + 8_000, t + 508_000, t + 508_000 + 3_000, t + 516_000]
        X[l, :5] = torch.tensor(x)
        D[l, :5] = torch.tensor(d)
        t = d[4] + 1_000_000
    return X, D


def test_graphclock_line_carries_the_steal_counters():
    from flliper.srt import formhp_graphclock as gc

    lines = []
    st = [(100, 1_000_000, 50_000, 1, 10, 1_000_000, 90_000, 5, 15, 0)]
    clk = gc.FormhpGraphClock(3, "cpu", every=2, per_line=2, rank=0, door_stats=lambda: st[0], emit=lines.append)
    X, D = _stamps(3)
    clk.xchg_trace.copy_(X)
    clk.door_trace.copy_(D)
    for i in range(4):
        clk.before_replay()
        if i == 2:  # +96 requests, +40 non-empty runs of 80 us mean, 30 of 120 chunks by the caller, 2 us p1 wait per run
            st[0] = (196, 1_000_000 + 96 * 20_000, 60_000, 3, 50, 1_000_000 + 40 * 80_000, 120_000, 35, 105, 80_000)
        clk.after_replay()
    assert len(lines) == 1, lines
    kv = gc.parse_clock_line(lines[0])
    assert kv["door_served"] == "96" and kv["door_tier_us"] == "20.0/60.0"
    assert kv["door_runs"] == "40" and kv["door_run_us"] == "80.0/120.0"
    assert kv["door_caller_chunks"] == "0.25" and kv["door_p1wait_us"] == "2.0"


def test_door_stats_reader_appends_the_tier_counters_and_survives_without_them():
    from types import SimpleNamespace

    from flliper.srt import formhp_graphclock as gc

    s = SimpleNamespace(served=7)
    x = SimpleNamespace(tier_ns_sum=70, tier_ns_max=20, gaps_gt_1ms=0)
    with tier(1, threads=2) as t:
        rt = SimpleNamespace(status=lambda i: s, status_ex=lambda i: x, tiers=[SimpleNamespace(tier=t)])
        got = gc.door_stats_reader(rt)()
    assert got[:4] == (7, 70, 20, 0) and len(got) == 15  # formhp-cpucost: + rt_visits; formhp-winfix-1102: + prep_ns, rt_duty_skips, rt_switches; cpu-input-1228: + along_runs
    rt_old = SimpleNamespace(status=lambda i: s, status_ex=lambda i: x, tiers=[])
    assert gc.door_stats_reader(rt_old)() == (7, 70, 20, 0)


# ---------------------------------------------------------------------------------------------------------------------
# the captured window's DONE wait follows the poller heartbeat (slow != dead), and the adapter ticks it while computing
# ---------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def door_sim(tmp_path_factory):
    from flliper.srt.layers.moe import formhp_graph_ops as ops

    out = str(tmp_path_factory.mktemp("doorsim") / "libformhp_door_sim.so")
    r = subprocess.run(["make", "-C", ops.CSRC_DIR, f"DOOR_SIM_SO={out}", out], capture_output=True, text=True)
    if r.returncode != 0:
        pytest.fail(f"door sim build failed:\n{r.stdout}\n{r.stderr}")
    L = ctypes.CDLL(out)
    assert L.formhp_door_sim_abi() == ctypes.sizeof(ops.DoorEndpointC), "FormhpDoorEndpoint ABI drift"
    L.formhp_sim_door_wait.argtypes = [ops.DoorEndpointC, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
    return L


def _door_rig(deadline_ns):
    from flliper.srt.layers.moe import formhp_door as D
    from flliper.srt.layers.moe import formhp_door_runtime as R
    from flliper.srt.layers.moe import formhp_graph_ops as ops

    blk = R.DoorBlock(D.MailboxLayout(max_rows=8, hidden=64, topk=4), 1, 4, backend="mmap")
    door = blk.doors[0]
    st = torch.zeros(8, dtype=torch.int64)
    ep = ops.door_endpoint(door.layer(0).endpoint_spec(deadline_ns=deadline_ns), st.data_ptr())
    return D, R, blk, door, st, ep


def _respond(R, door, seq, rows):
    base = door.base + door.layout.resp_slot_off(seq) + door.layout.resp_trailer_off
    R.store_u64(base, rows)
    R.store_u64(base + 8, seq)
    R.store_u64(door.base + door_off_done(), seq)


def door_off_done():
    from flliper.srt.layers.moe import formhp_door as D

    return D.OFF_DONE


def test_done_wait_outlives_the_deadline_while_the_poller_beats(door_sim):
    """Poller alive but late: 4 deadlines (4 x 40 ms) without DONE, the heartbeat ticking every 5 ms -> no abort, the wait ends
    OK when DONE comes, FORMHP_DSTATE_LATE counts the extra windows. (formb19b died on exactly this: deadline_done, poller alive.)"""
    import threading

    D, R, blk, door, st, ep = _door_rig(40_000_000)
    stop = threading.Event()

    def poller():
        t_end = time.monotonic() + 0.16
        while time.monotonic() < t_end:
            R.store_u64(door.base + D.OFF_BEAT, R.load_u64(door.base + D.OFF_BEAT) + 1)
            time.sleep(0.005)
        _respond(R, door, 1, 8)

    th = threading.Thread(target=poller)
    th.start()
    door_sim.formhp_sim_door_wait(ep, 0, 0, 8)  # role 0 = FORMHP_ROLE_PRODUCER (the host card waiting on DONE)
    th.join()
    stop.set()
    s = st.tolist()
    assert s[D.C["FORMHP_DSTATE_ABORT"]] == 0, f"a late but beating poller was aborted: {s}"
    assert s[D.C["FORMHP_DSTATE_LAST_CODE"]] == D.C["FORMHP_WAIT_OK"], s
    assert s[D.C["FORMHP_DSTATE_LATE"]] >= 2, s
    blk.close()


def test_done_wait_still_aborts_when_the_heartbeat_stands(door_sim):
    D, R, blk, door, st, ep = _door_rig(30_000_000)
    t0 = time.monotonic()
    door_sim.formhp_sim_door_wait(ep, 0, 0, 8)
    dt = time.monotonic() - t0
    s = st.tolist()
    reason, _who, seq = D.decode_abort_word(s[D.C["FORMHP_DSTATE_ABORT"]])
    assert reason == D.C["FORMHP_ABORT_DEADLINE_DONE"] and seq == 1, s
    assert s[D.C["FORMHP_DSTATE_LATE"]] == 0 and dt < 1.0, (s, dt)
    blk.close()


def test_adapter_ticks_the_heartbeat_while_a_request_computes():
    """The door adapter runs on the poller thread; while its run makes progress it ticks the BEAT word it was given."""
    from flliper.srt.layers.moe.formhp_door_runtime import DoorCpuTier, Geom, TierCall

    R_, K, E = 4, 4, 3
    beat = (ctypes.c_uint64 * 1)(7)
    for steal in (0, 1):
        with tier(steal, threads=2) as t:
            dt = DoorCpuTier(t, 1, E)
            try:
                placed = t.place([expert(400 + 3 * i) for i in range(E)])
                for i, p in enumerate(placed):
                    dt.register(0, i, p)
                dt.set_beat_word(ctypes.addressof(beat))
                x = torch.randn(R_, H).to(torch.bfloat16)
                ids = torch.tensor([[0, 1, -1, -1], [2, -1, -1, -1], [0, -1, -1, -1], [1, 2, -1, -1]], dtype=torch.int32)
                w = torch.rand(R_, K)
                out = torch.empty(R_, H)
                c = TierCall()
                c.seq, c.layer, c.n_rows = 1, 0, R_
                c.x, c.ids, c.w, c.out = x.data_ptr(), ids.data_ptr(), w.data_ptr(), out.data_ptr()
                c.geom = Geom(max_rows=R_, hidden=H, topk=K, nslot=1)
                before = beat[0]
                fn = k.lib().formhp_door_tier_fn
                fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
                assert fn(dt.user_ptr, ctypes.addressof(c)) == 0
                assert beat[0] > before, f"steal={steal}: the adapter did not tick the heartbeat"
            finally:
                dt.close()
