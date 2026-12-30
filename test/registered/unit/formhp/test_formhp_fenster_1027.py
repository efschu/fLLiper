# SPDX-License-Identifier: Apache-2.0
"""formhp-fenster-1027 (DOOR-ROWS): the captured window's door tail as ONE kernel. CPU only.

formb75 (bs2, 16 verify rows) spent 2.76 ms a window in GRAPHCLOCK ``add``: after the CPU's DONE the 5090 copied every response row
(16 x 2560 f32) over PCIe into a resp tensor, then ``total.add_(resp)`` and ``total.to(bf16)`` ran as two more kernels. The CPU tier
writes +0.0f into every row without a CPU-tier lookup, and which rows have one is on the device (``cpu_slots >= 0``).

Pinned here, on the REAL kernel body (host simulation, formhp_host_sim.h):
  * the fused kernel is bit-equal to wait_copy_skip + ``total += resp`` + ``.to(bfloat16)``, signed zeros included;
  * it never reads a row without a CPU-tier lookup (garbage there changes nothing);
  * the empty-layer defer, the last-layer wait and the abort behave exactly like the unfused kernel;
  * the boot self-test passes on the real body and FAILS on a mutant; bind_door_rows arms only after it, off by name otherwise;
  * the window takes the fused tail when the backend is armed and returns the same numbers.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import ctypes
import subprocess
import threading
import time
from types import SimpleNamespace

import pytest
import torch

import formhp_wp11_kit as kit
import test_formhp_construct_wp11b as cw
from flliper.srt import formhp_graph_window as gw
from flliper.srt import formhp_graphclock as gc
from flliper.srt.formhp_graph_guard import as_device_kernel
from flliper.srt.layers.moe import formhp_door as D
from flliper.srt.layers.moe import formhp_door_runtime as R
from flliper.srt.layers.moe import formhp_graph_ops as ops
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

vp, i32, u32 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint32
HID, TOPK = 64, 4


@pytest.fixture(scope="module")
def dsim(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("dsim") / "libformhp_door_sim.so")
    r = subprocess.run(["make", "-C", ops.CSRC_DIR, f"DOOR_SIM_SO={out}", out], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    lib = ctypes.CDLL(out)
    assert lib.formhp_door_sim_abi() == ctypes.sizeof(ops.DoorEndpointC)
    lib.formhp_sim_door_store_credit.argtypes = [ops.DoorEndpointC, vp, vp, vp, i32, i32, vp, i32]
    lib.formhp_sim_door_wait_copy_skip.argtypes = [ops.DoorEndpointC, i32, i32, vp, i32, i32, vp, vp, i32]
    lib.formhp_sim_door_wait_add_rows.argtypes = [ops.DoorEndpointC, i32, i32, vp, vp, vp, i32, i32, i32, vp, vp, i32]
    lib.formhp_sim_door_add_rows_selftest.argtypes = [vp, vp, vp, vp, i32, i32, u32, i32, i32]
    return lib


def _door_rig(deadline_ns=200_000_000, layers=4):
    blk = R.DoorBlock(D.MailboxLayout(max_rows=8, hidden=HID, topk=TOPK), 1, layers, backend="mmap")
    door = blk.doors[0]
    st = torch.zeros(8, dtype=torch.int64)
    trace = torch.zeros((layers, gc.TRACE_STRIDE), dtype=torch.int64)
    ep = ops.door_endpoint(door.layer(0).endpoint_spec(deadline_ns=deadline_ns), st.data_ptr(), trace=int(trace.data_ptr()))
    return blk, door, st, trace, ep


def _respond(door, seq, rows_f32):
    """The poller's answer: response rows (f32 [rows, HID]), trailer, DONE = seq."""
    rows = int(rows_f32.shape[0])
    base = door.base + door.layout.resp_slot_off(seq)
    src = rows_f32.contiguous()
    ctypes.memmove(base, src.data_ptr(), src.numel() * 4)
    R.store_u64(base + door.layout.resp_trailer_off, rows)
    R.store_u64(base + door.layout.resp_trailer_off + 8, seq)
    R.store_u64(door.base + D.OFF_DONE, seq)


def _slots(rows, with_cpu):
    s = torch.full((rows, TOPK), -1, dtype=torch.int32)
    for r in with_cpu:
        s[r, r % TOPK] = 7 + r
    return s


def _total(rows, seed=3):
    g = torch.Generator().manual_seed(seed)
    t = torch.randn((rows, HID), generator=g, dtype=torch.float32)
    t[:, :5] = -0.0  # -0.0 + (+0.0) = +0.0: a row without CPU lookups must still be ADDED
    return t


def _cpu_answer(rows, with_cpu, seed=5):
    """What the CPU tier writes: its partial in the rows with a CPU id, +0.0f everywhere else."""
    g = torch.Generator().manual_seed(seed)
    a = torch.zeros((rows, HID), dtype=torch.float32)
    for r in with_cpu:
        a[r] = torch.randn(HID, generator=g)
    return a


def _fused(dsim, ep, layer, total, slots, cold, ctl, threads=64, unroll=3):
    out = torch.empty(total.shape, dtype=torch.bfloat16)
    dsim.formhp_sim_door_wait_add_rows(ep, layer, int(total.shape[0]), total.data_ptr(), out.data_ptr(), slots.data_ptr(), TOPK,
                                       int(total.shape[0]), unroll, cold.data_ptr(), ctl.data_ptr(), threads)
    return out


def _bits(t):
    return t.view(torch.int32) if t.dtype == torch.float32 else t.view(torch.int16)


# ----------------------------------------------------------------------------------------------------------------------------------
# the kernel body
# ----------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("threads,unroll", [(64, 3), (32, 1), (512, 10)])
def test_fused_tail_is_bit_equal_to_copy_add_cast(dsim, threads, unroll):
    blk, door, st, trace, ep = _door_rig()
    rows, with_cpu = 6, (1, 4)
    seq = 2  # layer 1 of round 0
    _respond(door, seq, _cpu_answer(rows, with_cpu))
    slots, cold, ctl = _slots(rows, with_cpu), torch.tensor([2], dtype=torch.int64), torch.zeros(ops.DOOR_CTL_WORDS, dtype=torch.int64)
    # the unfused tail: wait+copy, total += resp, cast
    resp = torch.full((rows, HID), 9.0, dtype=torch.float32)
    dsim.formhp_sim_door_wait_copy_skip(ep, 1, rows, resp.data_ptr(), rows, unroll, cold.data_ptr(), ctl.data_ptr(), threads)
    ref = _total(rows) + resp
    ref_out = ref.to(torch.bfloat16)
    # the fused tail on the same answer
    tot = _total(rows)
    out = _fused(dsim, ep, 1, tot, slots, cold, ctl, threads, unroll)
    assert torch.equal(_bits(tot), _bits(ref)) and torch.equal(_bits(out), _bits(ref_out))
    assert int(trace[1, gc.DOOR_SKIPPED]) == 0 and st.tolist()[D.C["FORMHP_DSTATE_ABORT"]] == 0
    assert int(trace[1, 2]) > 0 and int(trace[1, 4]) >= int(trace[1, 3]) > 0, "WAIT_ENTER / WAIT_OK / COPY_END stamps for GRAPHCLOCK"
    blk.close()


def test_rows_without_a_cpu_lookup_are_never_read(dsim):
    blk, door, st, trace, ep = _door_rig()
    rows, with_cpu = 5, (2,)
    ans = _cpu_answer(rows, with_cpu)
    poisoned = ans.clone()
    for r in range(rows):
        if r not in with_cpu:
            poisoned[r] = float("nan")  # a read of such a row would poison the sum
    _respond(door, 2, poisoned)
    tot = _total(rows)
    want = _total(rows) + ans
    out = _fused(dsim, ep, 1, tot, _slots(rows, with_cpu), torch.tensor([1], dtype=torch.int64),
                 torch.zeros(ops.DOOR_CTL_WORDS, dtype=torch.int64))
    assert not torch.isnan(tot).any() and torch.equal(_bits(tot), _bits(want))
    assert torch.equal(_bits(out), _bits(want.to(torch.bfloat16)))
    blk.close()


def test_empty_layer_is_deferred_adds_exact_zeros_and_the_next_store_settles_it(dsim):
    blk, door, st, trace, ep = _door_rig()
    rows = 4
    ctl = torch.zeros(ops.DOOR_CTL_WORDS, dtype=torch.int64)
    x = torch.zeros((rows, HID), dtype=torch.bfloat16)
    ids = torch.full((rows, TOPK), -1, dtype=torch.int32)
    wt = torch.zeros((rows, TOPK), dtype=torch.float32)
    dsim.formhp_sim_door_store_credit(ep, x.data_ptr(), ids.data_ptr(), wt.data_ptr(), rows, 0, ctl.data_ptr(), 32)
    tot = _total(rows)
    t0 = time.monotonic()
    out = _fused(dsim, ep, 0, tot, ids, torch.zeros(1, dtype=torch.int64), ctl)
    assert time.monotonic() - t0 < 0.1, "an empty layer must not spin on DONE"
    want = _total(rows) + torch.zeros((rows, HID))
    assert ctl.tolist() == [1, rows] and int(trace[0, gc.DOOR_SKIPPED]) == 1
    assert torch.equal(_bits(tot), _bits(want)) and torch.equal(_bits(out), _bits(want.to(torch.bfloat16)))
    # the next store waits for the deferred DONE before it overwrites the slot
    th = threading.Thread(target=lambda: (time.sleep(0.05), _respond(door, 1, torch.zeros((rows, HID)))))
    th.start()
    t0 = time.monotonic()
    dsim.formhp_sim_door_store_credit(ep, x.data_ptr(), ids.data_ptr(), wt.data_ptr(), rows, 1, ctl.data_ptr(), 32)
    th.join()
    assert time.monotonic() - t0 >= 0.04 and ctl.tolist()[0] == 0 and st.tolist()[D.C["FORMHP_DSTATE_ABORT"]] == 0
    blk.close()


def test_last_layer_always_waits_and_an_aborted_graph_adds_zeros(dsim):
    blk, door, st, trace, ep = _door_rig(layers=4)
    rows, with_cpu = 3, (0, 2)
    ctl = torch.zeros(ops.DOOR_CTL_WORDS, dtype=torch.int64)
    seq = 4  # layer 3 = the last of round 0: waits even with a zero count
    th = threading.Thread(target=lambda: (time.sleep(0.03), _respond(door, seq, _cpu_answer(rows, with_cpu))))
    th.start()
    tot = _total(rows)
    t0 = time.monotonic()
    _fused(dsim, ep, 3, tot, _slots(rows, with_cpu), torch.zeros(1, dtype=torch.int64), ctl)
    th.join()
    assert time.monotonic() - t0 >= 0.02 and ctl.tolist()[0] == 0 and int(trace[3, gc.DOOR_SKIPPED]) == 0
    assert torch.equal(_bits(tot), _bits(_total(rows) + _cpu_answer(rows, with_cpu)))
    # aborted: no wait, no read, exact zeros added (the unfused kernel zero-fills resp)
    st[D.C["FORMHP_DSTATE_ABORT"]] = 0x7E << 56
    tot = _total(rows)
    out = _fused(dsim, ep, 3, tot, _slots(rows, with_cpu), torch.tensor([2], dtype=torch.int64), ctl)
    want = _total(rows) + torch.zeros((rows, HID))
    assert torch.equal(_bits(tot), _bits(want)) and torch.equal(_bits(out), _bits(want.to(torch.bfloat16)))
    blk.close()


# ----------------------------------------------------------------------------------------------------------------------------------
# boot self-test + arming
# ----------------------------------------------------------------------------------------------------------------------------------
class _SimDoorLib:
    """The fused tail's self-test entries of the CUDA library, served by the host simulation (``drop`` = a mutant without the add)."""

    def __init__(self, dsim, drop=False):
        self.d, self.drop = dsim, drop

    def formhp_door_rows_max(self):
        return 64

    def formhp_door_launch_add_rows_selftest(self, src, total, out, slots, topk, rows, hidden, threads, unroll, _stream):
        if self.drop:  # mutant: the response is never added (a zero response read instead)
            z = torch.zeros(rows * hidden, dtype=torch.float32)
            self.d.formhp_sim_door_add_rows_selftest(z.data_ptr(), total, out, slots, topk, rows, hidden, unroll, threads)
            return 0
        self.d.formhp_sim_door_add_rows_selftest(src, total, out, slots, topk, rows, hidden, unroll, threads)
        return 0


def test_selftest_passes_on_the_real_body_and_fails_on_a_mutant(dsim):
    ok, why = ops.door_rows_selftest(_SimDoorLib(dsim), "cpu", hidden=HID, topk=TOPK, max_rows=16)
    assert ok, why
    bad, why_bad = ops.door_rows_selftest(_SimDoorLib(dsim, drop=True), "cpu", hidden=HID, topk=TOPK, max_rows=16)
    assert not bad and "differs" in why_bad


def _bare_backend(lib, *, tier_skip=True):
    be = ops.CudaGraphBackend.__new__(ops.CudaGraphBackend)
    be.lib, be.stream_fn, be.hidden, be.max_rows = lib, (lambda: 0), HID, 16
    be.door_ep = SimpleNamespace(geom=SimpleNamespace(topk=TOPK))
    be.tier_skip = tier_skip
    be.door_ctl = torch.zeros(ops.DOOR_CTL_WORDS, dtype=torch.int64) if tier_skip else None
    be._cold = torch.zeros(4, dtype=torch.int64) if tier_skip else None
    return be


def test_bind_door_rows_arms_after_the_selftest_and_names_why_not(dsim, monkeypatch, caplog):
    monkeypatch.setattr(ops, "set_door_rows_argtypes", lambda L: True)
    be = _bare_backend(_SimDoorLib(dsim))
    with caplog.at_level("INFO"):
        assert be.bind_door_rows("cpu") and be.door_rows
    assert any("FORMHP-DOOR-ROWS self-test PASSED" in r.getMessage() for r in caplog.records)
    be = _bare_backend(_SimDoorLib(dsim, drop=True))
    assert not be.bind_door_rows("cpu") and not be.door_rows and "differs" in be.door_rows_why
    be = _bare_backend(_SimDoorLib(dsim), tier_skip=False)
    assert not be.bind_door_rows("cpu") and "tier-skip" in be.door_rows_why
    monkeypatch.setattr(ops, "door_rows_enabled", lambda: False)
    be = _bare_backend(_SimDoorLib(dsim))
    assert not be.bind_door_rows("cpu") and be.door_rows_why == "FLLIPER_FORMHP_DOOR_ROWS=0"


def test_unarmed_backend_declines_and_old_library_has_no_argtypes():
    be = ops.CudaGraphBackend.__new__(ops.CudaGraphBackend)
    assert be.door_rows is False and be.door_collect_rows(0, None, None, None) is False
    assert ops.set_door_rows_argtypes(SimpleNamespace()) is False


# ----------------------------------------------------------------------------------------------------------------------------------
# the window takes the fused tail
# ----------------------------------------------------------------------------------------------------------------------------------
class _RowsBackend(gw.ReferenceGraphBackend):
    """The CPU twin with the fused tail: the same door wait + copy, the rows added, then the cast into ``out`` (what the kernel does)."""

    door_rows = True

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.rows_calls = 0

    def door_collect_rows(self, layer, total, cpu_slots, out):
        self.rows_calls += 1
        assert cpu_slots.dtype == torch.int32 and cpu_slots.shape[0] == total.shape[0] and cpu_slots.is_contiguous()
        self.door_collect(layer, total)
        out.copy_(total.to(out.dtype))
        return True


@pytest.fixture
def world(tmp_path):
    made = []

    def make(**kw):
        w = cw.World(tmp_path, **kw)
        made.append(w)
        return w

    yield make
    for w in made:
        w.world.stop.set()
        for t in w.world.threads:
            t.join(10.0)
        w.world.host.close()


def _attach(w, cls):
    rt = w.host
    state = gw.GraphState("cpu")
    be = cls(rt.exchange, rt.cpu_tier, state, deadline_s=5.0)
    rt.host_experts = as_device_kernel(rt.host_experts)
    return gw.FormhpGraphRuntime(rt, be, state=state, heat=False, capture_mode=lambda: False, capturing=lambda: False), be


def test_window_takes_the_fused_tail_and_returns_the_same_numbers(world):
    T = 3
    res = {}
    for cls in (gw.ReferenceGraphBackend, _RowsBackend):
        w = world()
        graph, be = _attach(w, cls)
        outs, traces = [], []
        for rnd in range(2):
            for layer in range(kit.L):
                h = kit.make_h(rnd, layer, T)
                ids, wt = kit.make_route(rnd, layer, T)
                outs.append(graph.moe_forward(layer, h, ids, wt, shared_out=kit.shared_out(w.W, h)))
                traces.append([op for op, _ in graph.window.trace])
        res[cls.__name__] = (outs, traces, getattr(be, "rows_calls", 0))
        assert not w.world.errors
    (ro, rt_, _), (fo, ft, n) = res["ReferenceGraphBackend"], res["_RowsBackend"]
    assert all(torch.equal(a, b) and a.dtype == b.dtype for a, b in zip(ro, fo)), "the fused tail changed the numbers"
    assert n == 2 * kit.L
    assert "door_collect_rows" in ft[0] and "cast_out" not in ft[0] and "door_collect" not in ft[0]
    assert "door_collect" in rt_[0] and "cast_out" in rt_[0]


# ----------------------------------------------------------------------------------------------------------------------------------
# swap COMMIT parts sized by their measured fixed cost
# ----------------------------------------------------------------------------------------------------------------------------------
def _lane_driver(budget_ms=1.0, seed_gbps=12.0, land_rate=0.0, fixed_s=0.0, amortise=True, nbytes=2_770_000):
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    drv = sc.CascadeSwapDriver.__new__(sc.CascadeSwapDriver)
    drv.settings = sc.CascadeSettings(commit_budget_ms=budget_ms, seed_land_gbps=seed_gbps, commit_fixed_amortise=amortise)
    drv.mailbox = SimpleNamespace(codec=SimpleNamespace(nbytes=nbytes))
    drv._land_rate, drv._part_fixed_s = land_rate, fixed_s
    return drv


def test_commit_lane_items_take_the_measured_fixed_cost_as_their_floor():
    # not measured yet: the budget alone (1 ms x 12 GB/s / 2.77 MB = 4), as before
    d = _lane_driver()
    assert d.commit_lane_items() == 4 and "not measured" in d.commit_fixed_str()
    # formb75 job 14: ~2.4 ms fixed a part -> a part lands at least ceil(2.4 ms x 12 GB/s / 2.77 MB) = 11 experts a lane
    d = _lane_driver(fixed_s=2.4e-3)
    assert d.commit_lane_items() == 11 and "commit_fixed_ms=2.40(measured,amortised)" in d.commit_fixed_str()
    # a faster measured landing widens both terms
    d = _lane_driver(fixed_s=2.4e-3, land_rate=24e9)
    assert d.commit_lane_items() == 21
    # the budget term still rules when it is the larger one
    d = _lane_driver(budget_ms=10.0, fixed_s=1e-3)
    assert d.commit_lane_items() == 43
    # switched off (A/B, or a test that wants one expert a part): the budget alone
    d = _lane_driver(fixed_s=2.4e-3, amortise=False)
    assert d.commit_lane_items() == 4 and "(measured,off)" in d.commit_fixed_str()
    d = _lane_driver(budget_ms=1e-6, seed_gbps=1e-6, fixed_s=0.0)
    assert d.commit_lane_items() == 1


def test_amortise_switch_reads_its_env(monkeypatch):
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_COMMIT_AMORTISE", "0")
    assert sc.CascadeSettings.from_env().commit_fixed_amortise is False
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_COMMIT_AMORTISE", "1")
    assert sc.CascadeSettings.from_env().commit_fixed_amortise is True
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_COMMIT_AMORTISE")
    assert sc.CascadeSettings.from_env().commit_fixed_amortise is True
