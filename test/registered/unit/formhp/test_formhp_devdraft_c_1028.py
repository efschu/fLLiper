# SPDX-License-Identifier: Apache-2.0
"""formhp-devdraft-c-1028: FORMHP-PUTDOOR -- put (both peers) and the door store of one MoE layer as ONE launch of two blocks.

CPU only: the UNMODIFIED kernel bodies over the host simulation (formhp_xchg_sim.cpp), the fused kernel in both block orders against
put_skip + store_credit through the same putdoor_selftest the boot runs on the card; the arming in bind_put_door; the window's call.
Red on 0aa71fa3b (no putdoor_selftest / formhp_sim_putdoor_skip / put_door)."""

import ctypes
import subprocess
import types

import pytest
import torch

from flliper.srt.layers.moe import formhp_graph_ops as ops
from flliper.srt import formhp_graph_window as gw

C = ops.C
vp, i32, u32 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint32


@pytest.fixture(scope="module")
def xsim(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("putdoor") / "libformhp_xchg_sim.so")
    r = subprocess.run(["make", "-C", ops.CSRC_DIR, f"SIM_SO={out}", out], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    lib = ctypes.CDLL(out)
    lib.formhp_sim_put_skip.argtypes = [ops.XchgEndpointC, vp, vp, vp, i32, i32, vp, u32, vp, i32]
    lib.formhp_sim_door_store_credit.argtypes = [ops.DoorEndpointC, vp, vp, vp, i32, i32, vp, i32]
    lib.formhp_sim_putdoor_skip.argtypes = [ops.XchgEndpointC, ops.DoorEndpointC, vp, vp, vp, i32, i32, vp, u32, vp, vp, vp, vp, i32, i32]
    return lib


def _eps(hidden=64, topk=4, max_rows=8, layers=4):
    x = ops.XchgEndpointC()
    x.deadline_ns = 1_000_000_000
    x.layers_per_round, x.max_uses_per_window = layers, 1
    x.peer_req_flag_off, x.peer_consumed_flag_off, x.peer_req_slot_off = 0, 16, 64
    x.host_part_flag_off[0], x.host_part_flag_off[1] = 0, 16
    x.host_part_slot_off[0], x.host_part_slot_off[1] = 64, 1024
    x.counter_base, x.hidden, x.topk, x.readback, x.probe_mask, x.part_bytes = 5, hidden, topk, 0, 0, 4
    d = ops.DoorEndpointC()
    d.geom = ops.GeomC(max_rows, hidden, topk, 2)
    d.deadline_ns, d.layers_per_round, d.self_, d.n_mirrors = 1_000_000_000, layers, 0, 0
    d.probe_mask, d.load_mode, d.claim_mode = int(C["FORMHP_DOOR_PROBE_MASK"]), 0, 0
    return x, d


def _serial(lib, threads=64):
    def run(x, d, h, ids, w, rows, layer, tier, e, seat, dids, dw, dctl):
        lib.formhp_sim_put_skip(x, h.data_ptr(), ids.data_ptr(), w.data_ptr(), rows, layer, tier.data_ptr(), e, seat.data_ptr(), threads)
        lib.formhp_sim_door_store_credit(d, h.data_ptr(), dids.data_ptr(), dw.data_ptr(), rows, layer, dctl.data_ptr(), threads)
    return run


def _fused(lib, order, threads=64):
    def run(x, d, h, ids, w, rows, layer, tier, e, seat, dids, dw, dctl):
        lib.formhp_sim_putdoor_skip(x, d, h.data_ptr(), ids.data_ptr(), w.data_ptr(), rows, layer, tier.data_ptr(), e, seat.data_ptr(),
                                    dids.data_ptr(), dw.data_ptr(), dctl.data_ptr(), threads, order)
    return run


@pytest.mark.parametrize("order", [0, 1])
def test_fused_equals_two_launches_byte_for_byte(xsim, order):
    x, d = _eps()
    ok, why = ops.putdoor_selftest(_serial(xsim), _fused(xsim, order), xep=x, dep=d, experts=32, max_rows=8, device="cpu")
    assert ok, why
    assert "4 cases" in why


def test_selftest_catches_a_fused_launch_without_the_door_block(xsim):
    x, d = _eps()

    def put_only(x_, d_, h, ids, w, rows, layer, tier, e, seat, dids, dw, dctl):
        xsim.formhp_sim_put_skip(x_, h.data_ptr(), ids.data_ptr(), w.data_ptr(), rows, layer, tier.data_ptr(), e, seat.data_ptr(), 64)

    ok, why = ops.putdoor_selftest(_serial(xsim), put_only, xep=x, dep=d, experts=32, max_rows=8, device="cpu")
    assert not ok and "door" in why


def test_selftest_catches_one_flipped_peer_byte(xsim):
    x, d = _eps()
    inner = _fused(xsim, 0)

    def flip(x_, d_, h, ids, w, rows, layer, tier, e, seat, dids, dw, dctl):
        inner(x_, d_, h, ids, w, rows, layer, tier, e, seat, dids, dw, dctl)
        p = ctypes.cast(x_.peer_win[1] + int(x_.peer_req_slot_off) + 16, ctypes.POINTER(ctypes.c_uint8))
        p[0] ^= 1

    ok, why = ops.putdoor_selftest(_serial(xsim), flip, xep=x, dep=d, experts=32, max_rows=8, device="cpu")
    assert not ok and "peer1" in why


class _FakeLib:
    def formhp_putdoor_abi(self):
        return 1

    formhp_putdoor_launch_skip = object()


def _backend(**kw):
    be = object.__new__(ops.CudaGraphBackend)
    be.lib = _FakeLib()
    be.tier_skip = True
    be.seat_ctl = torch.zeros(4, dtype=torch.int64)
    be.door_ctl = torch.zeros(2, dtype=torch.int64)
    be.max_rows = 8
    be.__dict__.update(kw)
    return be


def test_bind_put_door_arms_only_after_a_passed_selftest(monkeypatch):
    monkeypatch.delenv(ops.PUTDOOR_ENV, raising=False)
    monkeypatch.setattr(ops, "set_putdoor_argtypes", lambda L: True)
    be = _backend()
    assert be.bind_put_door("cpu", experts=32, selftest=lambda: (True, "ok")) and be.put_door
    be = _backend()
    assert not be.bind_put_door("cpu", experts=32, selftest=lambda: (False, "diff")) and not be.put_door
    assert be.put_door_why == "diff"
    be = _backend(tier_skip=False)
    assert not be.bind_put_door("cpu", experts=32, selftest=lambda: (True, "ok")) and not be.put_door
    monkeypatch.setenv(ops.PUTDOOR_ENV, "0")
    be = _backend()
    assert not be.bind_put_door("cpu", experts=32, selftest=lambda: (True, "ok")) and not be.put_door


def test_class_default_is_two_launches():
    assert ops.CudaGraphBackend.put_door is False


class _RecBackend:
    max_rows = 8
    door_rows = False

    def __init__(self, put_door):
        self.put_door = put_door
        self.calls = []

    def put_door_submit(self, layer, h, ids32, w32, slots, cw):
        self.calls.append("put_door")

    def put_request(self, layer, h, ids32, w32):
        self.calls.append("put_request")

    def door_submit(self, layer, h, slots, cw):
        self.calls.append("door_submit")

    def collect_peers(self, layer, total):
        self.calls.append("collect_peers")

    def door_collect(self, layer, total):
        self.calls.append("door_collect")

    def round_advance(self):
        self.calls.append("round_advance")


@pytest.mark.parametrize("fused", [False, True])
def test_window_issues_one_launch_when_armed(fused, monkeypatch):
    T, H, K = 2, 16, 4
    be = _RecBackend(fused)
    win = object.__new__(gw.FormhpGraphWindow)
    win.backend, win.stats, win.zc, win.max_rows, win.hidden, win.layers, win.trace, win.op = be, None, None, 8, H, 4, [], "idle"
    win.rt = types.SimpleNamespace(exchange=types.SimpleNamespace(dtype=torch.bfloat16),
                                   host_experts=lambda layer, h, s, w: torch.zeros(T, H, dtype=torch.float32))
    z32 = torch.zeros(T, K, dtype=torch.int32)
    zf = torch.zeros(T, K, dtype=torch.float32)
    monkeypatch.setattr(gw.FormhpGraphWindow, "_fused_prep", lambda self, layer, ids, w: (z32, zf, z32, zf, z32, zf))
    out = win.run(0, torch.zeros(T, H, dtype=torch.bfloat16), torch.zeros(T, K, dtype=torch.int64), torch.zeros(T, K))
    assert out.shape == (T, H)
    want = ["put_door"] if fused else ["put_request", "door_submit"]
    assert be.calls[: len(want)] == want
    assert ("put_door" in be.calls) == fused and ("put_request" in be.calls) != fused
