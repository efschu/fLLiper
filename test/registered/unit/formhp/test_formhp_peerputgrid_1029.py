# SPDX-License-Identifier: Apache-2.0
"""formhp-d2d-1029 (FORMHP-PEERPUTGRID): the 3080 peer's partial put as a grid (formhp_xchg_peer_putgrid_kernel). CPU only.

The REAL kernel bodies run through the host simulation (formhp_host_sim.h; a grid = its blocks one after another, in both orders, so the
bytes cannot depend on which block takes ticket 0 or finishes last). Pinned:
  * the ABI table (threads / blocks max / control words) both ways, and the block count per row bucket;
  * the boot self-test (``putgrid_selftest`` in a LOCAL window built by ``scratch_endpoint``) passes for every wire form (bf16 wire from a
    bf16 / fp32 partial, fp32 wire from a bf16 / fp32 partial) and FAILS by name for a grid kernel that drops a block's stores;
  * end to end: with the grid put armed, the device peers serve every round bit-exact against the dense reference, the host's results are
    identical to the one-block put's (SwiGLU world), and the round's put launches are grid launches;
  * the switch FLLIPER_FORMHP_PEER_PUT_GRID=0 and a library / stand-in without the grid put keep the one-block put (named reason).
"""

from __future__ import annotations

import ctypes
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest
import torch

import formhp_wp11_kit as kit
import test_formhp_peergraph_1026 as tp
from test_formhp_peergraph_1026 import fabric_window_pointers, sim, world  # noqa: F401 -- fixtures
from flliper.srt import formhp_peer_graph as pg
from flliper.srt.formhp_graph_guard import as_device_kernel, kernel_scope
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

L = kit.L
vp, i32 = ctypes.c_void_p, ctypes.c_int32


def _grid_argtypes(lib):
    lib.formhp_sim_peer_putgrid.argtypes = [pg.PeerEndpointC, vp, i32, i32, vp, i32, i32, i32]
    lib.formhp_sim_peer_put.argtypes = [pg.PeerEndpointC, vp, i32, i32, i32]


class SimGridKernels(tp.SimPeerKernels):
    """The sim's peer kernels plus the grid put (``put`` dispatches like CudaPeerKernels.put once ``grid_ctl`` is set)."""

    has_putgrid = True
    grid_ctl = None

    def __init__(self, lib, ep, threads=(8, 16), order=0, drop_block=False):
        super().__init__(lib, ep, threads)
        _grid_argtypes(lib)
        self.order, self.drop_block = order, drop_block

    def _grid(self, ep, partial, rows, layer, gctl, blocks):
        threads = self.threads[1]
        with kernel_scope():
            self.lib.formhp_sim_peer_putgrid(ep, partial.data_ptr(), int(rows), int(layer), gctl.data_ptr(), int(blocks), threads, self.order)
        if self.drop_block and rows > 1:  # a broken grid: the last 16-B store of the payload never landed
            last = int(ep.host_win) + int(ep.host_part_slot_off) + 16 + rows * int(ep.hidden) * int(ep.part_bytes) - 16
            ctypes.memset(last, 0x5A, 16)

    def put(self, layer, partial):
        if self.grid_ctl is None:
            return super().put(layer, partial)
        self.calls.append(("putgrid", layer))
        rows = int(partial.shape[0])
        blocks = pg.putgrid_blocks(rows, int(self.ep.hidden), int(self.ep.part_bytes), bool(self.ep.src_bf16))
        with self.PUT_LOCK:
            self._grid(self.ep, partial, rows, layer, self.grid_ctl, blocks)

    def put_one_ep(self, ep, partial, rows, layer):
        with kernel_scope():
            self.lib.formhp_sim_peer_put(ep, partial.data_ptr(), int(rows), int(layer), self.threads[1])

    def put_grid_ep(self, ep, partial, rows, layer, gctl, blocks):
        self._grid(ep, partial, rows, layer, gctl, blocks)


@pytest.fixture(autouse=True)
def _grid_on(monkeypatch):
    """The grid put is default off until the peer path is on D2D physics; these tests run it switched on."""
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_PUT_GRID", "1")


def attach_grid(sim, w, *, order=0, drop_block=False, selftest=True):
    out = {}
    for r, peer in w.world.peers.items():
        plib = tp._private_lib(sim, r)
        gr = pg.FormhpPeerGraphRuntime(peer, kernels_factory=lambda ep, _l=plib: SimGridKernels(_l, ep, (8, 16), order, drop_block), rows=None)
        gr.classify = (lambda layer, ids, _g=gr: tp.ref_classify(_g, layer, ids))
        if selftest:
            gr.putgrid_result = gr.putgrid_selftest()
        gr.peer.experts = as_device_kernel(gr.peer.experts)
        peer.graph = gr
        out[r] = gr
    return out


def test_abi_and_block_count(sim):
    # the sim carries the ABI table (both builds), the CUDA launcher only exists in the CUDA build
    buf = (ctypes.c_uint64 * 3)()
    sim.formhp_peer_putgrid_abi.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_int]
    assert sim.formhp_peer_putgrid_abi(buf, 3) == 3 and tuple(buf) == pg.PUTGRID_ABI

    class _Lib:
        formhp_peer_putgrid_abi = sim.formhp_peer_putgrid_abi
        formhp_xchg_launch_peer_putgrid = sim.formhp_sim_peer_putgrid  # stand-in symbol for the argtypes path

    assert pg.set_putgrid_argtypes(_Lib) is True
    assert pg.putgrid_blocks(8, 2560, 2, True) == 5  # 2560 stores / 512
    assert pg.putgrid_blocks(48, 2560, 2, True) == 8  # the cap (FLLIPER_FORMHP_PEER_PUT_GRID_BLOCKS, default 8)
    assert pg.putgrid_blocks(1, 2560, 2, True) == 1
    assert pg.putgrid_blocks(8, 2560, 4, False) == 8  # fp32 copy: hidden/4 stores per row, capped

    class _Old:
        pass

    assert pg.set_putgrid_argtypes(_Old()) is False


@pytest.mark.parametrize("part_bytes,src_bf16", [(2, 1), (2, 0), (4, 1), (4, 0)])
@pytest.mark.parametrize("order", [0, 1])
def test_selftest_every_wire_form_and_block_order(sim, world, part_bytes, src_bf16, order):
    w = world()
    plib = tp._private_lib(sim, 1)
    peer = w.world.peers[1]
    gr = pg.FormhpPeerGraphRuntime(peer, kernels_factory=lambda ep: SimGridKernels(plib, ep, (8, 16), order), rows=None)
    gr.ep.part_bytes, gr.ep.src_bf16 = part_bytes, src_bf16
    gr.ep.hidden = 8192  # the self-test's own window: wide enough that the grid has many blocks (8 rows -> 16 / 32 blocks)
    assert pg.putgrid_blocks(min(8, gr.max_rows), 8192, part_bytes, bool(src_bf16)) >= 8
    k = gr.kernels
    gctl = torch.zeros(pg.PUTGRID_ABI[2], dtype=torch.int64)
    ok, why = pg.putgrid_selftest(k.put_one_ep, k.put_grid_ep, gr.ep, "cpu", max_rows=gr.max_rows, gctl=gctl, sync=lambda: None)
    assert ok, why
    assert "byte-identical" in why and int(gctl[0]) == 0 and int(gctl[1]) == 0 and int(gctl[2]) > 0  # launches counted, counters reset


def test_selftest_fails_by_name_for_a_broken_grid(sim, world):
    w = world()
    grs = attach_grid(sim, w, drop_block=True)
    for g in grs.values():
        ok, why = g.putgrid_result
        assert not ok and "bytes differ" in why and g.kernels.grid_ctl is None and not g.putgrid_ok
        assert g.putgrid_why.startswith("FAILED -> one-block put")


@pytest.mark.parametrize("order", [0, 1])
def test_grid_put_serves_rounds_bit_exact(sim, world, order):
    w = world()
    grs = attach_grid(sim, w, order=order)
    for g in grs.values():
        assert g.putgrid_result[0], g.putgrid_result[1]
        assert g.putgrid_ok and g.kernels.grid_ctl is not None
    for rnd in range(3):
        w.forward(3, rnd)  # every layer against the dense reference
    assert tp._settled(lambda: all(g.replays == 3 and g.declined == 0 for g in grs.values()))
    for g in grs.values():
        assert [c for c, _ in g.kernels.calls] == ["wait", "putgrid"] * (3 * L)
    assert not w.world.errors


def test_grid_and_one_block_give_the_same_bits_with_swiglu(sim, world):
    outs = {}
    for name in ("one", "grid"):
        w = world(kind="swiglu")
        if name == "grid":
            grs = attach_grid(sim, w)
            assert all(g.putgrid_ok for g in grs.values())
        else:
            tp.attach_peers(sim, w)
        res = []
        for rnd in range(2):
            for layer in range(L):
                h = kit.make_h(rnd, layer, 4)
                ids, wt = kit.make_route(rnd, layer, 4)
                res.append(w.host.moe_forward(layer, h, ids, wt, shared_out=kit.shared_out(w.W, h)))
        outs[name] = res
        assert not w.world.errors
    assert all(torch.equal(a, b) for a, b in zip(outs["one"], outs["grid"]))


def test_switch_off_and_stand_in_keep_the_one_block_put(sim, world, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_PUT_GRID", "0")
    w = world()
    grs = attach_grid(sim, w)
    for g in grs.values():
        ok, why = g.putgrid_result
        assert not ok and "FLLIPER_FORMHP_PEER_PUT_GRID=0" in why and g.kernels.grid_ctl is None
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_PUT_GRID", "1")
    w2 = world()
    for g in tp.attach_peers(sim, w2).values():  # SimPeerKernels: no grid put
        assert "without the grid put" in g.putgrid_why and not g.putgrid_ok


def test_block_cap_env(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_PUT_GRID_BLOCKS", "32")
    assert pg.putgrid_blocks(48, 2560, 2, True) == 30 and pg.putgrid_blocks(256, 2560, 2, True) == 32
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_PUT_GRID_BLOCKS", "0")
    assert pg.putgrid_blocks(48, 2560, 2, True) == 1


@pytest.mark.parametrize("once", ["1", "0"])
def test_fence_once_keeps_every_byte_of_the_one_block_put(sim, world, monkeypatch, once):
    """KERNEL_FENCE_ONCE changes only where the fence is issued: the grid self-test (grid vs one-block, every byte) passes both ways, and
    the endpoint word carries the bit."""
    monkeypatch.setenv("FLLIPER_FORMHP_KERNEL_FENCE_ONCE", once)
    w = world()
    plib = tp._private_lib(sim, 1)
    gr = pg.FormhpPeerGraphRuntime(w.world.peers[1], kernels_factory=lambda ep: SimGridKernels(plib, ep, (8, 16), 0), rows=None)
    assert (int(gr.ep.readback) & 2) == (2 if once == "1" else 0)
    gr.ep.hidden = 8192
    k = gr.kernels
    gctl = torch.zeros(pg.PUTGRID_ABI[2], dtype=torch.int64)
    ok, why = pg.putgrid_selftest(k.put_one_ep, k.put_grid_ep, gr.ep, "cpu", max_rows=gr.max_rows, gctl=gctl, sync=lambda: None)
    assert ok, why
