# SPDX-License-Identifier: Apache-2.0
"""formhp-barput-1029: FORMHP-PUTGRID / FORMHP-TAIL -- the put and the add of the captured MoE window as grid launches. CPU only.

formb178d (FORMHP-GRAPHCLOCK, 48 layers a round): put 1.55 ms (bs6) / 0.37 (bs1), add 1.77 / 0.39 -- ~32 / ~37 us a layer at bs6. The
put was ONE block walking h once per seat (the payload store's "memory" clobber keeps the next h load behind it: one dependent L2 round
trip per 4 KiB step, 120 steps at bs6) plus a second block walking h a third time for the door; the add was two one-block kernels with
serial trips, two fence+flag tails and total crossing VRAM four times.

Pinned here, on the REAL kernel bodies (formhp_xchg_kernels.cu over the host simulation, formhp_host_sim.h; the blocks of a grid run one
after another, in both orders, so either end of the grid leads):
  * the grid tail equals wait_add_skip + wait_add_rows within the tolerance (total, bf16 out, windows, door, state, control words) for rows
    1 / 8 / 48, stage combinations host only / +peers / +seat0+CPU / +peers+CPU / last layer, bf16 and fp32 wire, 1..7 blocks, through
    the same tail_selftest the boot runs on the card; replays on the same grid control words reset them;
  * a MUTANT tail (the CPU row added before the peers' partials) is caught by that self-test;
  * the grid put+door writes every byte put_skip + store_credit write (putdoor_selftest, rows 1 / 8 / 48), also with deferred settles;
    a MUTANT grid put (the door weights from the peers' weights) is caught;
  * the trace stamps keep the GRAPHCLOCK order; arming / OFF lines; the window issues ONE tail launch when armed;
  * the CUDA source compiles for sm_120 (nvcc, -Xptxas -Werror) -- the card's compiler, no GPU needed.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import ctypes
import shutil
import subprocess
import types

import pytest
import torch

from flliper.srt import formhp_graph_window as gw
from flliper.srt import formhp_graphclock as gc
from flliper.srt.layers.moe import formhp_door as D
from flliper.srt.layers.moe import formhp_graph_ops as ops
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

C = ops.C
vp, i32, u32 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint32
HID, TOPK, ROWS, LAYERS = 64, 4, 48, 4
THREADS = 64


def _build(tmp_path_factory, name, defs=""):
    out = str(tmp_path_factory.mktemp(name) / "libformhp_xchg_sim.so")
    r = subprocess.run(["make", "-C", ops.CSRC_DIR, f"SIM_SO={out}", f"SIM_DEFS={defs}", out], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    lib = ctypes.CDLL(out)
    lib.formhp_sim_put_skip.argtypes = [ops.XchgEndpointC, vp, vp, vp, i32, i32, vp, u32, vp, i32]
    lib.formhp_sim_door_store_credit.argtypes = [ops.DoorEndpointC, vp, vp, vp, i32, i32, vp, i32]
    lib.formhp_sim_wait_add_skip.argtypes = [ops.XchgEndpointC, vp, i32, i32, i32, vp, i32]
    lib.formhp_sim_door_wait_add_rows_x.argtypes = [ops.DoorEndpointC, i32, i32, vp, vp, vp, i32, i32, i32, vp, vp, i32]
    lib.formhp_sim_putgrid.argtypes = [ops.XchgEndpointC, ops.DoorEndpointC, vp, vp, vp, i32, i32, vp, u32, vp, vp, vp, vp, vp, i32, i32, i32, i32,
                                       i32]
    lib.formhp_sim_tail.argtypes = [ops.XchgEndpointC, ops.DoorEndpointC, vp, vp, vp, i32, i32, i32, i32, vp, vp, vp, vp, i32, i32, i32]
    lib.formhp_sim_grid_abi.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_int]
    return lib


@pytest.fixture(scope="module")
def xsim(tmp_path_factory):
    return _build(tmp_path_factory, "barput")


@pytest.fixture(scope="module")
def xsim_mut(tmp_path_factory):
    return _build(tmp_path_factory, "barput_mut", "-DFORMHP_TAIL_MUTANT=1 -DFORMHP_PUTGRID_MUTANT=1")


def _eps(part_bytes=2, max_rows=ROWS, layers=LAYERS):
    x = ops.XchgEndpointC()
    x.deadline_ns = 1_000_000_000
    x.layers_per_round, x.max_uses_per_window = layers, 1
    x.peer_req_flag_off, x.peer_consumed_flag_off, x.peer_req_slot_off = 0, 16, 64
    slot1 = (64 + 16 + max_rows * HID * 4 + 15) // 16 * 16
    x.host_part_flag_off[0], x.host_part_flag_off[1] = 0, 16
    x.host_part_slot_off[0], x.host_part_slot_off[1] = 64, slot1
    x.counter_base, x.hidden, x.topk, x.readback, x.probe_mask, x.part_bytes = 5, HID, TOPK, 1, 0, part_bytes
    d = ops.DoorEndpointC()
    d.geom = ops.GeomC(max_rows, HID, TOPK, 2)
    d.deadline_ns, d.layers_per_round, d.self_, d.n_mirrors = 1_000_000_000, layers, 0, 0
    d.probe_mask, d.load_mode, d.claim_mode = int(C["FORMHP_DOOR_PROBE_MASK"]), 0, 0
    return x, d


def _tail_serial(lib, threads=THREADS):
    def run(x, d, total, out, slots, rows, layer, seat, cold, dctl, gctl):
        lib.formhp_sim_wait_add_skip(x, total.data_ptr(), rows, layer, 3, seat.data_ptr(), threads)
        lib.formhp_sim_door_wait_add_rows_x(d, layer, rows, total.data_ptr(), out.data_ptr(), slots.data_ptr(), TOPK, rows, 3, cold.data_ptr(),
                                            dctl.data_ptr(), threads)
    return run


def _tail_grid(lib, blocks, order, unroll=2, threads=THREADS):
    def run(x, d, total, out, slots, rows, layer, seat, cold, dctl, gctl):
        lib.formhp_sim_tail(x, d, total.data_ptr(), out.data_ptr(), slots.data_ptr(), TOPK, rows, layer, unroll, seat.data_ptr(), cold.data_ptr(),
                            dctl.data_ptr(), gctl.data_ptr(), blocks, threads, order)
    return run


def _put_serial(lib, threads=THREADS):
    def run(x, d, h, ids, w, rows, layer, tier, e, seat, dids, dw, dctl):
        lib.formhp_sim_put_skip(x, h.data_ptr(), ids.data_ptr(), w.data_ptr(), rows, layer, tier.data_ptr(), e, seat.data_ptr(), threads)
        lib.formhp_sim_door_store_credit(d, h.data_ptr(), dids.data_ptr(), dw.data_ptr(), rows, layer, dctl.data_ptr(), threads)
    return run


def _put_grid(lib, blocks, order, unroll=3, threads=THREADS, gctl=None, keep=-1):
    gctl = torch.zeros(ops.GRID_CTL_WORDS, dtype=torch.int64) if gctl is None else gctl

    def run(x, d, h, ids, w, rows, layer, tier, e, seat, dids, dw, dctl):
        lib.formhp_sim_putgrid(x, d, h.data_ptr(), ids.data_ptr(), w.data_ptr(), rows, layer, tier.data_ptr(), e, seat.data_ptr(), dids.data_ptr(),
                               dw.data_ptr(), dctl.data_ptr(), gctl.data_ptr(), unroll, keep, blocks, threads, order)
    run.gctl = gctl
    return run


def test_grid_abi_matches_the_python_mirror(xsim):
    buf = (ctypes.c_uint64 * 8)()
    assert xsim.formhp_sim_grid_abi(buf, 8) == len(ops.GRID_ABI)
    assert tuple(buf[: len(ops.GRID_ABI)]) == ops.GRID_ABI


# ----------------------------------------------------------------------------------------------------------------------------------
# FORMHP-TAIL
# ----------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("part_bytes", [2, 4])
@pytest.mark.parametrize("blocks,order", [(1, 0), (3, 0), (3, 1), (7, 1)])
def test_tail_is_bit_identical_to_the_unfused_pair(xsim, part_bytes, blocks, order):
    x, d = _eps(part_bytes)
    ok, why = ops.tail_selftest(_tail_serial(xsim), _tail_grid(xsim, blocks, order), xep=x, dep=d, max_rows=ROWS, device="cpu",
                                rows_set=(1, 8, 48), launches=2)
    assert ok, why
    assert "15 cases" in why and "rows 1/8/48" in why


@pytest.mark.parametrize("unroll", [1, 4])
def test_tail_unroll_and_threads_do_not_change_bits(xsim, unroll):
    x, d = _eps(2)
    ok, why = ops.tail_selftest(_tail_serial(xsim, threads=32), _tail_grid(xsim, 2, 1, unroll=unroll, threads=96), xep=x, dep=d, max_rows=ROWS,
                                device="cpu", rows_set=(8, 48))
    assert ok, why


def test_tail_mutant_with_a_doubled_cpu_term_is_caught(xsim, xsim_mut):  # formhp-padmask-1109: a real error; a mere sum ORDER is inside the tolerance (78d05b7f9)
    x, d = _eps(2)
    ok, why = ops.tail_selftest(_tail_serial(xsim), _tail_grid(xsim_mut, 3, 0), xep=x, dep=d, max_rows=ROWS, device="cpu", rows_set=(8,))
    print("MUTANT tail:", why)
    assert not ok and "differs" in why, why


def test_tail_stamps_keep_the_graphclock_order(xsim):
    x, d = _eps(2)
    xt = torch.zeros((LAYERS, gc.TRACE_STRIDE), dtype=torch.int64)
    dt = torch.zeros((LAYERS, gc.TRACE_STRIDE), dtype=torch.int64)
    gen = torch.Generator().manual_seed(4)
    s = ops._TailScratch(x, d, "cpu", rows=8, layer=1, want=(1, 0), cpu=True, gen=gen)
    s.xep.trace, s.dep.trace = xt.data_ptr(), dt.data_ptr()
    _tail_grid(xsim, 3, 1)(*s.args())
    X, Dd = xt[1].tolist(), dt[1].tolist()
    order = (X[gc.WAIT_ENTER], X[gc.WAIT_OK], X[gc.COPY_END], Dd[gc.WAIT_ENTER], Dd[gc.WAIT_OK], Dd[gc.COPY_END])
    assert all(v > 0 for v in order) and list(order) == sorted(order), order
    assert X[gc.SEATS_STAMPED] == 1 and X[gc.SEAT_SEEN[0]] > 0 and X[gc.SEAT_SEEN[1]] == 0  # seat 1 had no entries: not waited on
    assert Dd[gc.DOOR_SKIPPED] == 0
    assert int(s.t["state"][int(C["FORMHP_DSTATE_ABORT"])]) == 0


def test_tail_on_an_aborted_graph_adds_zeros_and_raises_no_credit(xsim):
    x, d = _eps(2)
    gen = torch.Generator().manual_seed(6)
    a = ops._TailScratch(x, d, "cpu", rows=8, layer=1, want=(1, 1), cpu=True, gen=gen)
    b = ops._TailScratch(x, d, "cpu", rows=8, layer=1, want=(1, 1), cpu=True, gen=gen, src=a)
    for s in (a, b):
        s.t["state"][int(C["FORMHP_DSTATE_ABORT"])] = 0x7E << 56
    total0 = a.t["total"].clone()
    _tail_serial(xsim)(*a.args())
    _tail_grid(xsim, 3, 0)(*b.args())
    want = total0 + torch.zeros_like(total0)
    for s in (a, b):
        assert torch.equal(s.t["total"].view(torch.int32), want.view(torch.int32))
        assert torch.equal(s.t["out"].view(torch.int16), want.to(torch.bfloat16).view(torch.int16))
    assert torch.equal(a.t["peer0"], b.t["peer0"]) and not bool(b.t["peer0"].ne(0).any()), "no consumed flag on an aborted graph"
    assert b.t["grid_ctl"][8:11].tolist() == [0, 0, 1]


# ----------------------------------------------------------------------------------------------------------------------------------
# FORMHP-PUTGRID
# ----------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("blocks,order", [(1, 0), (3, 0), (3, 1), (5, 1)])
def test_put_grid_writes_the_bytes_of_put_skip_and_store_credit(xsim, blocks, order):
    x, d = _eps(2)
    grid = _put_grid(xsim, blocks, order)
    ok, why = ops.putdoor_selftest(_put_serial(xsim), grid, xep=x, dep=d, experts=32, max_rows=ROWS, device="cpu", rows_set=(1, 8, 48))
    assert ok, why
    assert "6 cases" in why and "rows 1/8/48" in why
    assert grid.gctl[0:3].tolist() == [0, 0, 6], "the counters come back to zero after every launch (6 launches on one control block)"


@pytest.mark.parametrize("blocks,order", [(1, 0), (4, 1)])
def test_put_grid_door_sparse_stores_only_the_rows_the_cpu_reads(xsim, blocks, order):
    x, d = _eps(2)
    keep = ops.PUTGRID_DOOR_KEEP
    ok, why = ops.putdoor_selftest(_put_serial(xsim), _put_grid(xsim, blocks, order, keep=keep), xep=x, dep=d, experts=32, max_rows=ROWS,
                                   device="cpu", rows_set=(8, 48), door_keep=keep)
    assert ok, why
    n = int(why.split(" unread door rows")[0].rsplit(", ", 1)[1])
    assert n == 2 * len([r for r in range(keep, 48) if r % 3 == 1]), why  # rows >= 16 without a CPU-tier id, two layers; none at 8 rows
    # the same sparse launch against the full comparison: the skipped rows differ -> the check is not vacuous
    ok, why = ops.putdoor_selftest(_put_serial(xsim), _put_grid(xsim, blocks, order, keep=keep), xep=x, dep=d, experts=32, max_rows=ROWS,
                                   device="cpu", rows_set=(48,))
    assert not ok and "door differs" in why, why


def test_door_keep_is_the_cpu_warm_predictors_row_count():
    import re

    src = open(os.path.join(os.path.dirname(ops.CSRC_DIR), "csrc", "formhp_nvfp4_avx2.cpp")).read()
    m = re.search(r"constexpr int kWarmMaxTok = (\d+)", src)
    assert m and int(m.group(1)) == ops.PUTGRID_DOOR_KEEP, "the grid put must store every door row the warm predictor reads"
    assert "j.n_tok = std::min(n_rows, kWarmMaxTok);" in src and "if (S.tok_of_row[r] < 0) continue;" in src


def test_put_grid_mutant_is_caught(xsim, xsim_mut):
    x, d = _eps(2)
    ok, why = ops.putdoor_selftest(_put_serial(xsim), _put_grid(xsim_mut, 3, 0), xep=x, dep=d, experts=32, max_rows=ROWS, device="cpu",
                                   rows_set=(8,))
    print("MUTANT put:", why)
    assert not ok and "door" in why, why


def test_put_grid_settles_the_deferred_partials_and_the_door_like_the_serial_pair(xsim):
    """Both settles armed: seat 0 has a pending partial (flag already there), the door a deferred DONE (already answered)."""
    x, d = _eps(2)
    rows, layer, experts = 8, 1, 32
    gen = torch.Generator().manual_seed(9)
    h = torch.randn(rows, HID, generator=gen).to(torch.bfloat16)
    ids = torch.randint(0, experts, (rows, TOPK), generator=gen, dtype=torch.int32)
    w = torch.rand(rows, TOPK, generator=gen)
    tier = torch.randint(0, 3, (experts,), generator=gen, dtype=torch.uint8)
    dids = torch.randint(-1, experts, (rows, TOPK), generator=gen, dtype=torch.int32)
    dw = torch.rand(rows, TOPK, generator=gen)
    _, prev_use = ops._xchg_ids(x, 3, 0)
    prev_dseq = D.door_seq(3, 0, LAYERS)
    lay = D.MailboxLayout(max_rows=ROWS, hidden=HID, topk=TOPK, nslot=2)
    runs = []
    for fn in (_put_serial(xsim), _put_grid(xsim, 3, 1)):
        s = ops._PutDoorScratch(x, d, lambda n: torch.zeros(int(n), dtype=torch.uint8), rows, round_no=3)
        s.host[0:4].view(torch.int32)[0] = ops._i32(prev_use)  # seat 0's partial of layer 0 arrived (host_part_flag_off[0] = 0)
        s.seat_ctl[2] = (1 << 32) | prev_use
        rb = lay.resp_slot_off(prev_dseq)
        tr = s.door[rb + lay.resp_trailer_off: rb + lay.resp_trailer_off + 16].view(torch.int64)
        tr[0], tr[1] = rows, prev_dseq
        s.door[D.OFF_DONE: D.OFF_DONE + 8].view(torch.int64)[0] = prev_dseq
        s.door_ctl[0], s.door_ctl[1] = 1, rows  # layer 0's DONE wait was deferred
        fn(s.xep, s.dep, h, ids, w, rows, layer, tier, experts, s.seat_ctl, dids, dw, s.door_ctl)
        runs.append(s)
    a, b = runs
    wns = int(C["FORMHP_DSTATE_WAIT_NS"])
    for name, p, q in zip(("peer0", "peer1", "door", "state", "seat_ctl", "door_ctl"), a.tensors(), b.tensors()):
        if name == "state":
            p, q = p.clone(), q.clone()
            p[wns] = q[wns] = 0
        assert torch.equal(p, q), name
    assert int(a.state[int(C["FORMHP_DSTATE_ABORT"])]) == 0
    assert a.seat_ctl[2].item() == 0 and a.door_ctl[0].item() == 0, "both settles ran"
    assert int(a.peer[0][16:20].view(torch.int32)[0]) == ops._i32(prev_use), "seat 0's credit (consumed flag) was raised"


def test_put_grid_stamps_keep_the_fused_graphclock_order(xsim):
    x, d = _eps(2)
    xt = torch.zeros((LAYERS, gc.TRACE_STRIDE), dtype=torch.int64)
    dt = torch.zeros((LAYERS, gc.TRACE_STRIDE), dtype=torch.int64)
    s = ops._PutDoorScratch(x, d, lambda n: torch.zeros(int(n), dtype=torch.uint8), 8, round_no=3)
    s.xep.trace, s.dep.trace = xt.data_ptr(), dt.data_ptr()
    gen = torch.Generator().manual_seed(2)
    h = torch.randn(8, HID, generator=gen).to(torch.bfloat16)
    ids = torch.randint(0, 32, (8, TOPK), generator=gen, dtype=torch.int32)
    w = torch.rand(8, TOPK, generator=gen)
    tier = torch.randint(0, 3, (32,), generator=gen, dtype=torch.uint8)
    _put_grid(xsim, 3, 0)(s.xep, s.dep, h, ids, w, 8, 1, tier, 32, s.seat_ctl, ids, w, s.door_ctl)
    X, Dd = xt[1].tolist(), dt[1].tolist()
    assert 0 < X[gc.STORE_ENTER] <= X[gc.REQ_STORED] and 0 < Dd[gc.STORE_ENTER] <= Dd[gc.REQ_STORED]


# ----------------------------------------------------------------------------------------------------------------------------------
# arming, the window's call
# ----------------------------------------------------------------------------------------------------------------------------------
class _FakeLib:
    def formhp_grid_abi(self, buf, n):
        for i, v in enumerate(ops.GRID_ABI):
            buf[i] = v
        return len(ops.GRID_ABI)

    formhp_putgrid_launch = types.SimpleNamespace()
    formhp_tail_launch = types.SimpleNamespace()


def _backend(**kw):
    be = object.__new__(ops.CudaGraphBackend)
    be.lib = _FakeLib()
    be.tier_skip, be.put_door, be.door_rows = True, True, True
    be.seat_ctl = torch.zeros(4, dtype=torch.int64)
    be.door_ctl = torch.zeros(2, dtype=torch.int64)
    be._cold = torch.zeros(LAYERS, dtype=torch.int64)
    be.max_rows = ROWS
    be.__dict__.update(kw)
    return be


def _no_argtypes(monkeypatch):
    monkeypatch.setattr(ops, "set_grid_argtypes", lambda L: True)


def test_bind_arms_only_after_a_passed_selftest_and_names_every_off(monkeypatch, caplog):
    _no_argtypes(monkeypatch)
    monkeypatch.delenv("FLLIPER_FORMHP_PUT_GRID", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_TAIL_GRID", raising=False)
    be = _backend()
    assert be.bind_put_grid("cpu", experts=32, selftest=lambda: (True, "ok")) and be.put_grid
    assert be.bind_tail("cpu", selftest=lambda: (True, "ok")) and be.tail
    assert be.grid_ctl is not None and be.grid_ctl.shape == (ops.GRID_CTL_WORDS,) and not bool(be.grid_ctl.ne(0).any())
    be = _backend()
    assert not be.bind_put_grid("cpu", experts=32, selftest=lambda: (False, "peer0 differs")) and be.put_grid_why == "peer0 differs"
    assert not be.bind_tail("cpu", selftest=lambda: (False, "total differs")) and be.tail_why == "total differs"
    assert not be.bind_put_grid("cpu", experts=32, selftest=lambda: (_ for _ in ()).throw(RuntimeError("boom"))) and "boom" in be.put_grid_why
    be = _backend(put_door=False, put_door_why="FLLIPER_FORMHP_PUTDOOR=0", door_rows=False, door_rows_why="FLLIPER_FORMHP_DOOR_ROWS=0")
    assert not be.bind_put_grid("cpu", experts=32, selftest=lambda: (True, "ok")) and "PUTDOOR" in be.put_grid_why
    assert not be.bind_tail("cpu", selftest=lambda: (True, "ok")) and "DOOR-ROWS" in be.tail_why
    monkeypatch.setenv("FLLIPER_FORMHP_PUT_GRID", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_TAIL_GRID", "0")
    be = _backend()
    with caplog.at_level("INFO"):
        assert not be.bind_put_grid("cpu", experts=32, selftest=lambda: (True, "ok"))
        assert not be.bind_tail("cpu", selftest=lambda: (True, "ok"))
    assert be.put_grid_why == "FLLIPER_FORMHP_PUT_GRID=0" and be.tail_why == "FLLIPER_FORMHP_TAIL_GRID=0"
    msgs = [r.getMessage() for r in caplog.records]
    assert any("FORMHP-PUTGRID OFF" in m for m in msgs) and any("FORMHP-TAIL OFF" in m for m in msgs)


def test_class_defaults_are_the_old_launches():
    assert ops.CudaGraphBackend.put_grid is False and ops.CudaGraphBackend.tail is False


def test_switches_default_on(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PUT_GRID", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_TAIL_GRID", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PUT_GRID_DOOR_SPARSE", raising=False)
    assert ops.put_grid_enabled() and ops.tail_grid_enabled() and ops.put_grid_door_keep() == ops.PUTGRID_DOOR_KEEP
    monkeypatch.setenv("FLLIPER_FORMHP_PUT_GRID_DOOR_SPARSE", "0")
    assert ops.put_grid_door_keep() == -1


class _RecBackend:
    max_rows = 8
    door_rows = True
    put_door = False

    def __init__(self, tail):
        self.tail = tail
        self.calls = []

    def put_request(self, layer, h, ids32, w32):
        self.calls.append("put_request")

    def door_submit(self, layer, h, slots, cw):
        self.calls.append("door_submit")

    def collect_peers(self, layer, total):
        self.calls.append("collect_peers")

    def door_collect(self, layer, total):
        self.calls.append("door_collect")

    def door_collect_rows(self, layer, total, slots, out):
        self.calls.append("door_collect_rows")
        out.copy_(total.to(out.dtype))
        return True

    def window_tail(self, layer, total, slots, out):
        self.calls.append("window_tail")
        out.copy_(total.to(out.dtype))
        return True

    def round_advance(self):
        self.calls.append("round_advance")


@pytest.mark.parametrize("tail", [False, True])
def test_window_issues_one_tail_launch_when_armed(tail, monkeypatch):
    T, H, K = 2, 16, 4
    be = _RecBackend(tail)
    win = object.__new__(gw.FormhpGraphWindow)
    win.backend, win.stats, win.zc, win.max_rows, win.hidden, win.layers, win.trace, win.op = be, None, None, 8, H, 4, [], "idle"
    win.rt = types.SimpleNamespace(exchange=types.SimpleNamespace(dtype=torch.bfloat16),
                                   host_experts=lambda layer, h, s, w: torch.full((T, H), 0.5, dtype=torch.float32))
    z32 = torch.zeros(T, K, dtype=torch.int32)
    zf = torch.zeros(T, K, dtype=torch.float32)
    monkeypatch.setattr(gw.FormhpGraphWindow, "_fused_prep", lambda self, layer, ids, w: (z32, zf, z32, zf, z32, zf))
    for layer in (0, 3):
        out = win.run(layer, torch.zeros(T, H, dtype=torch.bfloat16), torch.zeros(T, K, dtype=torch.int64), torch.zeros(T, K))
        assert out.shape == (T, H) and out.dtype == torch.bfloat16 and bool((out == 0.5).all())
    if tail:
        assert be.calls == ["put_request", "door_submit", "window_tail"] * 2 + ["round_advance"]
        assert win.op == "idle" and [s[0] for s in win.trace][-2:] == ["window_tail", "round_advance"]
    else:
        assert be.calls == ["put_request", "door_submit", "collect_peers", "door_collect_rows"] * 2 + ["round_advance"]


# ----------------------------------------------------------------------------------------------------------------------------------
# the card's compiler
# ----------------------------------------------------------------------------------------------------------------------------------
def _nvcc():
    p = os.environ.get("NVCC") or ("/usr/local/cuda/bin/nvcc" if os.path.exists("/usr/local/cuda/bin/nvcc") else shutil.which("nvcc"))
    if p is None:
        pytest.skip("nvcc not found")
    return p


def test_cuda_source_compiles_for_sm120_without_warnings(tmp_path):
    """The grid kernels and their launchers through nvcc for sm_120 (the 5090) with the library's own flags (-Xptxas -Werror, all
    warnings as errors) -- a compile probe, no GPU. sm_86 (the 3080s) rides along: the library is built for both."""
    obj = tmp_path / "x.o"
    cmd = [_nvcc(), "-std=c++17", "-gencode", "arch=compute_120,code=sm_120", "-gencode", "arch=compute_86,code=sm_86", "-O2", "-Xptxas", "-Werror",
           "-Werror", "all-warnings", "-Xcompiler", "-fPIC", "-c", os.path.join(ops.CSRC_DIR, "formhp_xchg_kernels.cu"), "-o", str(obj)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    nm = shutil.which("nm")
    if nm:
        syms = subprocess.run([nm, "-g", str(obj)], capture_output=True, text=True).stdout
        for s in ("formhp_putgrid_launch", "formhp_tail_launch", "formhp_grid_abi"):
            assert s in syms, s
