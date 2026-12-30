# SPDX-License-Identifier: Apache-2.0
"""v100-1223: a partner's window sends its expert pass's sums in the precision they are in. FORMHP-WINDOW-ONE and the V100's passes sum in FP32; the rounding to the wire's BF16 was a start of its own in
front of the put kernel (7 us of a V100), which can do it on the way out. Whole rounds of the partner's program over the host simulation of the exchange kernels, with the real ``CudaPeerKernels.put``."""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import types

import pytest
import torch

import formhp_wp11_kit as kit
import test_formhp_peergraph_1026 as tp
import test_formhp_peerputgrid_1029 as tg
from test_formhp_peergraph_1026 import fabric_window_pointers, sim, world  # noqa: F401 -- fixtures
from test_formhp_peerputgrid_1029 import _grid_on  # noqa: F401
from flliper.srt import formhp_peer_graph as pg
from flliper.srt.formhp_graph_guard import kernel_scope
from flliper.srt.layers.moe.formhp_onecat_tier import OneCatTierExperts
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")
L = kit.L


class RealPut(tg.SimGridKernels):
    """``CudaPeerKernels.put`` itself, its launchers answered by the simulation."""

    puts_both, ep_of, _rc = pg.CudaPeerKernels.puts_both, pg.CudaPeerKernels.ep_of, pg.CudaPeerKernels._rc
    launches = 0
    stream_fn = staticmethod(lambda: 0)

    def __init__(self, lib, ep, **kw):
        super().__init__(lib, ep, **kw)
        self.sent = []

        def one(ep, part, rows, layer, stream):
            with kernel_scope():
                self.lib.formhp_sim_peer_put(ep, part, rows, layer, self.threads[1])
            return 0

        def grid(ep, part, rows, layer, gctl, blocks, stream):
            with kernel_scope():
                self.lib.formhp_sim_peer_putgrid(ep, part, rows, layer, gctl, blocks, self.threads[1], 0)
            return 0

        self.lib.formhp_xchg_launch_peer_put, self.lib.formhp_xchg_launch_peer_putgrid = one, grid

    def put(self, layer, partial):
        self.sent.append((layer, partial.dtype))
        with self.PUT_LOCK:
            pg.CudaPeerKernels.put(self, layer, partial)


class Sums:
    """A tier whose pass rounds to BF16 itself, or hands over FP32 sums in the windows ``own`` names (the same values, so the wire must carry the same bits)."""

    def __init__(self, inner, own):
        self.inner, self.own, self.asked = inner, own, []

    def __call__(self, layer, h, slots, w):
        return self.inner(layer, h, slots, w)

    def call_bf16(self, layer, h, slots, w):
        self.asked.append("bf16")
        with kernel_scope():                                                             # device code: the round's guard does not count its reads
            return self.inner(layer, h, slots, w).to(torch.bfloat16).contiguous()

    def call_own_masked(self, layer, h, slots, w):
        self.asked.append("own")
        with kernel_scope():
            y = self.inner(layer, h, slots, w).to(torch.bfloat16)
            return (y.float() if self.own(layer) else y).contiguous()


def _rounds(sim, w, own, *, grid, kernels=RealPut):
    out = {}
    for r, peer in w.world.peers.items():
        plib = tp._private_lib(sim, r)
        peer.experts = Sums(peer.experts, own)
        gr = pg.FormhpPeerGraphRuntime(peer, kernels_factory=lambda ep, _l=plib: kernels(_l, ep), rows=None)
        assert gr.src_bf16
        gr.classify = (lambda layer, ids, _g=gr: tp.ref_classify(_g, layer, ids))
        if grid:
            ok, why = gr.putgrid_selftest()
            assert ok, why
        gr.sums = peer.experts
        peer.graph = gr
        out[r] = gr
    res = []
    for rnd in range(2):
        for layer in range(L):
            h = kit.make_h(rnd, layer, 4)
            ids, wt = kit.make_route(rnd, layer, 4)
            res.append(w.host.moe_forward(layer, h, ids, wt, shared_out=kit.shared_out(w.W, h)))
    assert not w.world.errors
    assert tp._settled(lambda: all(g.kernels.launches == 2 * L for g in out.values()))         # the host has the last answer a moment before the partner's put returns
    return res, out


@pytest.mark.parametrize("grid", [False, True], ids=["one block", "grid"])
def test_windows_of_either_precision_put_the_same_bits_on_the_wire(sim, world, grid):
    want, _ = _rounds(sim, world(), lambda layer: False, grid=grid)
    for own in (lambda layer: True, lambda layer: layer % 2 == 0):
        got, grs = _rounds(sim, world(), own, grid=grid)
        assert all(torch.equal(a, b) for a, b in zip(want, got))
        for g in grs.values():
            assert g.kernels.sent == [(l, torch.float32 if own(l) else torch.bfloat16) for _ in range(2) for l in range(L)] and set(g.sums.asked) == {"own"}
            assert g.kernels.launches == 2 * L and int(g.ep.src_bf16) == 1                 # the window's own endpoint is what it was


@pytest.mark.parametrize("why", ["the put reads one precision", "switched off"])
def test_a_put_that_reads_one_precision_gets_that_one(sim, world, monkeypatch, why):
    if why == "switched off":
        monkeypatch.setenv("FLLIPER_FORMHP_PEER_OWN_PRECISION", "0")
    _, grs = _rounds(sim, world(), lambda layer: True, grid=False, kernels=type("One", (RealPut,), {"puts_both": why == "switched off"}))
    for g in grs.values():
        assert set(g.sums.asked) == {"bf16"} and {d for _, d in g.kernels.sent} == {torch.bfloat16}


def test_the_grids_self_test_covers_every_source(sim, world):
    w = world()
    peer = w.world.peers[1]
    peer.experts = Sums(peer.experts, lambda layer: True)
    seen = []

    class Broken(RealPut):
        def put_grid_ep(self, ep, partial, rows, layer, gctl, blocks):
            seen.append(partial.dtype)
            super().put_grid_ep(ep, partial, rows, layer, gctl, blocks)
            if partial.dtype == torch.float32 and rows > 1:                              # only the FP32 form drops its last store
                import ctypes

                ctypes.memset(int(ep.host_win) + int(ep.host_part_slot_off) + 16 + rows * int(ep.hidden) * int(ep.part_bytes) - 16, 0x5A, 16)

    gr = pg.FormhpPeerGraphRuntime(peer, kernels_factory=lambda ep: Broken(tp._private_lib(sim, 1), ep), rows=None)
    ok, why = gr.putgrid_selftest()
    assert not ok and why.startswith("fp32 partials: ") and "bytes differ" in why and gr.kernels.grid_ctl is None and set(seen) == {torch.bfloat16, torch.float32}


def test_the_endpoint_of_the_other_source_differs_in_one_word():
    ep = pg.PeerEndpointC()
    ep.hidden, ep.part_bytes, ep.src_bf16, ep.seat = 2560, 2, 1, 3
    k = types.SimpleNamespace(ep=ep)
    of = lambda t: pg.CudaPeerKernels.ep_of(k, t)  # noqa: E731
    assert of(torch.bfloat16) is ep and of(torch.float32) is not ep and int(ep.src_bf16) == 1
    other = of(torch.float32)
    assert int(other.src_bf16) == 0
    other.src_bf16 = 1
    assert bytes(other) == bytes(ep)


def test_a_v100_hands_over_its_work_buffer(monkeypatch):
    tier, buffer = object.__new__(OneCatTierExperts), torch.randn(4, 8)
    monkeypatch.setattr(OneCatTierExperts, "_run", lambda self, layer, h, slots, w: buffer, raising=True)
    assert tier.call_own_masked(0, None, None, None) is buffer and tier.call_bf16_masked(0, None, None, None).dtype == torch.bfloat16
