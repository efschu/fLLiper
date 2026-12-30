# SPDX-License-Identifier: Apache-2.0
"""formhp-peerchain-1029 (P2.6 step 2a, FORMHP-PEERCLS): the peer's classify + weight mask folded into its wait kernel. CPU only.

The REAL kernel bodies (formhp_xchg_peer_wait_cls_kernel / formhp_xchg_peer_classify_kernel of formhp_xchg_kernels.cu) run through the host
simulation (formhp_host_sim.h) inside the REAL round program and driver of the in-process world (the harness of test_formhp_peergraph_1026).
Pinned:
  * the classify struct's ABI (library vs ctypes mirror);
  * the boot self-test passes on every layer at 1 / max rows (by_tier, tier / slot / row, counts, err, weight bits against the Triton
    classify_lookups under the interpreter + torch.where), and FAILS by name on a corrupted lane (the fold then stays off);
  * end to end: with the fold the device peers serve every round bit-exact against the dense reference, the round's kernel sequence is
    wait_cls / put per layer (no separate classify), and the host's results are bit-identical to the same world with the fold off;
  * the switch FLLIPER_FORMHP_PEER_CLS_FOLD=0 and a stand-in without wait_cls keep the separate classify (named reason);
  * drained (DRY) folded waits zero-fill and classify zeros like the separate kernels (no window touched).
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
from flliper.srt import formhp_graph_window as gw
from flliper.srt import formhp_peer_graph as pg
from flliper.srt.formhp_graph_guard import HostSyncGuard, as_device_kernel, kernel_scope
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

L = kit.L
vp, i32 = ctypes.c_void_p, ctypes.c_int32


def _cls_argtypes(lib):
    lib.formhp_sim_peer_wait_cls.argtypes = [pg.PeerEndpointC, pg.PeerClassifyC, vp, vp, vp, i32, i32, i32]
    lib.formhp_sim_peer_classify.argtypes = [pg.PeerClassifyC, vp, vp, i32, i32, i32]


class SimClsKernels(tp.SimPeerKernels):
    """The peer kernels of the sim plus the folded wait and the lane function."""

    has_cls = True

    def __init__(self, lib, ep, threads=(8, 16), corrupt=False):
        super().__init__(lib, ep, threads)
        _cls_argtypes(lib)
        self.corrupt = corrupt

    def wait_cls(self, layer, h, ids, w, cls):
        self.calls.append(("wait_cls", layer))
        with kernel_scope(), self.WAIT_LOCK:
            self.lib.formhp_sim_peer_wait_cls(self.ep, cls, h.data_ptr(), ids.data_ptr(), w.data_ptr(), int(h.shape[0]), layer, self.threads[0])

    def classify_only(self, cls, ids, w, layer):
        with kernel_scope():
            self.lib.formhp_sim_peer_classify(cls, ids.data_ptr(), w.data_ptr(), int(ids.numel()), layer, self.threads[0])
        if self.corrupt and layer == L - 1:
            p = ctypes.cast(int(cls.by_tier), ctypes.POINTER(ctypes.c_int32))
            p[0] = p[0] + 7  # one lane of tier 0 wrong


def attach_cls(sim, w, *, threads=(8, 16), corrupt=False, selftest=True):
    out = {}
    for r, peer in w.world.peers.items():
        plib = tp._private_lib(sim, r)
        gr = pg.FormhpPeerGraphRuntime(peer, kernels_factory=lambda ep, _l=plib: SimClsKernels(_l, ep, threads, corrupt), rows=None)
        real = gr.classify

        def locked(layer, ids, _real=real):
            with tp._CLS_LOCK:
                return _real(layer, ids)

        gr.classify = locked
        if selftest:
            with tp._CLS_LOCK:
                gr.cls_ok_result = gr.cls_selftest()
        gr.peer.experts = as_device_kernel(gr.peer.experts)
        peer.graph = gr
        out[r] = gr
    return out


def test_cls_abi_matches_the_library(sim):
    pg.check_cls_abi(sim)
    buf = (ctypes.c_uint64 * 4)()
    sim.formhp_peer_cls_abi.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_int]
    assert sim.formhp_peer_cls_abi(buf, 4) == 4 and tuple(buf) == pg.cls_abi_expected()


def test_selftest_passes_on_every_layer_and_fails_by_name_on_a_bad_lane(sim, world):
    w = world()
    grs = attach_cls(sim, w)
    for g in grs.values():
        ok, why = g.cls_ok_result
        assert ok and g.cls_fold and f"{2 * L} (rows, layer) cases bit-identical" in why, why
    w2 = world()
    bad = attach_cls(sim, w2, corrupt=True)
    for g in bad.values():
        ok, why = g.cls_ok_result
        assert not ok and not g.cls_fold and "by_tier differs" in why and f"layer {L - 1}" in why, why


@pytest.mark.parametrize("threads", [(8, 16), (3, 5)])
def test_folded_peers_serve_bit_exact_and_launch_no_separate_classify(sim, world, threads):
    w = world()
    grs = attach_cls(sim, w, threads=threads)
    calls = {r: [] for r in grs}
    for r, g in grs.items():
        real = g.classify
        g.classify = (lambda layer, ids, _r=r, _real=real: calls[_r].append(layer) or _real(layer, ids))
    for rnd in range(3):
        w.forward(3, rnd)  # every layer against the dense reference
    assert tp._settled(lambda: all(g.replays == 3 and g.declined == 0 for g in grs.values()))
    for r, g in grs.items():
        assert g.cls_fold
        assert [c for c, _ in g.kernels.calls] == ["wait_cls", "put"] * (3 * L)
        assert calls[r] == []  # the separate classify never ran
    assert not w.world.errors


def test_fold_on_and_off_give_the_same_bits_with_swiglu(sim, world):
    outs = {}
    for name in ("off", "fold"):
        w = world(kind="swiglu")
        if name == "fold":
            grs = attach_cls(sim, w)
            assert all(g.cls_fold for g in grs.values())
        else:
            grs = tp.attach_peers(sim, w)
            assert not any(getattr(g, "cls_fold", False) for g in grs.values())
        res = []
        for rnd in range(2):
            for layer in range(L):
                h = kit.make_h(rnd, layer, 4)
                ids, wt = kit.make_route(rnd, layer, 4)
                res.append(w.host.moe_forward(layer, h, ids, wt, shared_out=kit.shared_out(w.W, h)))
        outs[name] = res
        assert not w.world.errors
    assert all(torch.equal(a, b) for a, b in zip(outs["off"], outs["fold"]))


def test_switch_off_and_stand_in_keep_the_separate_classify(sim, world, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_CLS_FOLD", "0")
    w = world()
    grs = attach_cls(sim, w, selftest=False)
    for g in grs.values():
        assert g.cls_c is None and not g.cls_fold and "FLLIPER_FORMHP_PEER_CLS_FOLD=0" in g.cls_why
        ok, why = g.cls_selftest()
        assert not ok and not g.cls_fold
    monkeypatch.delenv("FLLIPER_FORMHP_PEER_CLS_FOLD")
    w2 = world()
    grs2 = tp.attach_peers(sim, w2)  # SimPeerKernels: no wait_cls
    for g in grs2.values():
        assert g.cls_c is None and "without wait_cls" in g.cls_why


def test_drained_folded_wait_touches_no_window_and_reads_nothing_on_the_host(sim, world):
    w = world()
    grs = attach_cls(sim, w)
    w.world.stop.set()
    for t in w.world.threads:
        t.join(10.0)
    tier_of = w.boot.tables.tier_of
    rank, layer = next((int(tier_of[l][0]), l) for l in range(3, -1, -1) if int(tier_of[l][0]) in grs)
    gr = grs[rank]
    host_win = w.world.fabric.windows[0]
    before = host_win.clone()
    gr.state.arm_dry()
    prog = gr.programs[layer]
    with HostSyncGuard() as guard:
        prog.run()
    assert guard.violations == [], guard.summary()
    assert torch.equal(host_win, before)
    assert torch.count_nonzero(gr.h_buf[:3]) == 0
    assert ("wait_cls", 1) in gr.kernels.calls
    assert gr._h_state.tolist()[gw.ST_ABORT] & ((1 << 64) - 1) == gw.DRY_WORD
