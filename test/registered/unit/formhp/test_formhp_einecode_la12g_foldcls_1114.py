# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode LA12g A1 / A2 / A3 (review LA12B5f', CPU only).

A1  FLLIPER_FORMHP_PF_GLUE off: ``await_request`` of a compact seat reads the header ONCE (``_take_compact_request`` used to read it, then ``_check_header_full`` again).
A2  the host takes a compact seat out of the cold split (``HostPeerCold.no_cold_cards``): its caps are 0 in ``_split`` and the peer's abort only fires on cold ROWS for a compact window.
A3  the folded C++ classify (FORMHP-PEERCLS) writes n_tiers lanes and serves my_tier 4 / 5 (the V100 seats 2 / 3): the REAL kernel body (formhp_peer_classify_lanes, host simulation)
    against the Triton classify_lookups of a six-lane workspace + torch.where, bit for bit; the library names its lane limit; a library without it keeps the Triton path by name.
UNTESTED here: the nvcc build for sm_70 (the library's name carries the source hash: the prebuilt sm70 library must be rebuilt from THIS tree) and a launch on the V100.
"""
from __future__ import annotations

import ctypes
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest
import torch

import formhp_wp11_kit as kit
from flliper.srt import formhp_peer_graph as pg
from flliper.srt.layers.moe import formhp_classify_kernel as ck
from flliper.srt.layers.moe import formhp_peer_cold as pcold
from flliper.test.ci.ci_register import register_cpu_ci
from test_formhp_peergraph_1026 import fabric_window_pointers, sim  # noqa: F401 -- fixtures
from test_formhp_pfcompact_1106 import CODE, X4, _geo, _route, _tier_map4, _world
from flliper.srt.layers.moe import formhp_prefill_compact as pc

register_cpu_ci(est_time=60, suite="base-a-test-cpu")
vp, i32 = ctypes.c_void_p, ctypes.c_int32


# ---------------------------------------------------------------------------------------------------------------------------------
# A1
# ---------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("compact", [True, False])
def test_a1_with_glue_off_the_header_is_read_once(compact, monkeypatch):
    tmap = _tier_map4()
    geo = _geo(sub=3, max_dec=2)
    _f, ex = _world(geo)
    if compact:
        ex[0].set_compact_peers({X4: CODE[X4]}, lambda: tmap)
    ex[X4].request_compact = True
    ex[X4]._pf_glue_on = False                               # FLLIPER_FORMHP_PF_GLUE off: the flag wait returns no header words
    reads = []
    real = ex[X4]._read_header
    ex[X4]._read_header = lambda base: (reads.append(base), real(base))[1]
    h = kit.make_h(0, 1, 3)
    ids, wt = _route(1, 3, tmap, "random", 0)
    ex[0].place_request_chunk(X4, h, ids.to(torch.int32), wt, 0, 1, 0, 2, deadline_s=5.0)
    ex[X4].await_request(0, 1, 0, deadline_s=5.0)
    assert len(reads) == 1, reads                            # was 2 for a dense request (compact read + _check_header_full)


# ---------------------------------------------------------------------------------------------------------------------------------
# A2
# ---------------------------------------------------------------------------------------------------------------------------------
def test_a2_a_compact_seat_is_out_of_the_cold_split_caps():
    hc = pcold.HostPeerCold.__new__(pcold.HostPeerCold)
    assert pcold.HostPeerCold.no_cold_cards is not None if hasattr(pcold.HostPeerCold, "no_cold_cards") else True   # instance attribute, set in __init__
    import inspect

    src = inspect.getsource(pcold.HostPeerCold)
    assert "self.no_cold_cards: frozenset = frozenset()" in src
    i = src.index("for c in self.no_cold_cards:")
    assert "caps[int(c)] = 0" in src[i: i + 300]
    assert "if c not in self.no_cold_cards" in src                      # the hybrid budget's cap sum leaves the compact seat out too


def test_a2_construct_hands_the_compact_cards_to_the_cold_split_and_the_peer_aborts_only_on_cold_rows():
    import inspect

    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_worker_forward as fw

    src = inspect.getsource(fc.attach_peer_cold)
    assert "rt.peer_cold.no_cold_cards = _cc" in src and "1 + int(_cx.geometry.seat_of(p_)) for p_ in _cx.compact_peers" in src
    wf = inspect.getsource(fw.FormhpPeerRuntime._serve)
    assert "if cold_ok and dense_c is not None and not getattr(cold, \"compact_ok\", False):" in wf and "FORMHP-PFCOMPACT: compact request AND cold rows" in wf
    assert "compact request on a seat with a cold share" not in wf     # the blanket abort of LA12B5f is gone


# ---------------------------------------------------------------------------------------------------------------------------------
# A3
# ---------------------------------------------------------------------------------------------------------------------------------
def _cls_struct(tm, ws, wts, my_tier, nt):
    c = pg.PeerClassifyC()
    c.tier_of, c.slot_of, c.cpu_row = int(tm.tier_of.data_ptr()), int(tm.slot_of.data_ptr()), int(tm.cpu_row.data_ptr())
    c.tier_out, c.slot_out, c.row_out = int(ws.tier.data_ptr()), int(ws.slot.data_ptr()), int(ws.row.data_ptr())
    c.by_tier, c.counts, c.err, c.wts_out = int(ws.by_tier.data_ptr()), int(ws.counts.data_ptr()), int(ws.err.data_ptr()), int(wts.data_ptr())
    c.num_experts, c.num_layers, c.my_tier, c.n_tiers = int(tm.num_experts), int(tm.num_layers), my_tier, (0 if nt == 4 else nt)
    return c


def test_a3_the_library_names_its_lane_limit(sim):
    buf = (ctypes.c_uint64 * 5)()
    sim.formhp_peer_cls_abi.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_int]
    assert sim.formhp_peer_cls_abi(buf, 5) == 5 and buf[4] == 8
    assert pg.cls_max_tiers(sim) == 8
    pg.check_cls_abi(sim)                                                     # the four-word question still answers (an older Python asks 4)
    assert pg.cls_max_tiers(None) == 0


@pytest.mark.parametrize("my_tier", [1, 2, 4, 5])
def test_a3_the_folded_lane_function_is_the_triton_classify_on_six_lanes(sim, my_tier):
    sim.formhp_sim_peer_classify.argtypes = [pg.PeerClassifyC, vp, vp, i32, i32, i32]
    tm = _tier_map4()
    nt = pg.peer_ws_tiers(tm, my_tier)                                       # 4 for the 3080 seats, 6 for the V100 seats
    assert nt == (4 if my_tier < 4 else 6)
    rows, k = 5, kit.K
    ws = ck.ClassifyWorkspace(rows * k, kit.E, torch.device("cpu"), n_tiers=nt)
    ws_ref = ck.ClassifyWorkspace(rows * k, kit.E, torch.device("cpu"), n_tiers=nt)
    g = torch.Generator().manual_seed(1114 + my_tier)
    for layer in range(kit.L):
        ids = torch.randint(-2, kit.E + 3, (rows, k), generator=g, dtype=torch.int32)
        w = torch.randn((rows, k), generator=g, dtype=torch.float32)
        w.view(-1)[:3] = torch.tensor([-0.0, float("nan"), 1e-40])
        wts = torch.zeros(rows * k, dtype=torch.float32)
        for x in (ws, ws_ref):
            x.counts.zero_()
            x.err.zero_()
        c = _cls_struct(tm, ws, wts, my_tier, nt)
        sim.formhp_sim_peer_classify(c, ids.data_ptr(), w.data_ptr(), rows * k, layer, 8)
        ref = ck.classify_lookups(tm, layer, ids, ws_ref)
        got = ws.by_tier[: nt * rows * k].view(nt, rows, k)
        assert torch.equal(got, ref), (layer, my_tier)
        ref_w = torch.where(ref[my_tier] >= 0, w, torch.zeros_like(w))
        assert torch.equal(wts.view(torch.int32), ref_w.reshape(-1).view(torch.int32)), (layer, my_tier)   # the masked weights, bit for bit (-0.0 / NaN included)
        assert torch.equal(ws.counts, ws_ref.counts) and torch.equal(ws.err, ws_ref.err)


def _fold_self(my_tier, lib):
    tm = _tier_map4()
    nt = pg.peer_ws_tiers(tm, my_tier)
    ws = ck.ClassifyWorkspace(8 * kit.K, kit.E, torch.device("cpu"), n_tiers=nt)
    ns = types.SimpleNamespace(
        kernels=types.SimpleNamespace(wait_cls=lambda *a: None, has_cls=True, lib=lib),
        peer=types.SimpleNamespace(tier_map=tm, my_tier=my_tier),
        ws=ws, wts_buf=torch.zeros(8 * kit.K), cls_c=None)
    ns._cls_struct = lambda w_, t_: pg.FormhpPeerGraphRuntime._cls_struct(ns, w_, t_)
    return ns, pg.FormhpPeerGraphRuntime._setup_cls_fold(ns)


def test_a3_a_seat_above_two_folds_when_the_library_knows_the_lanes_and_names_its_refusal_when_not(sim, monkeypatch):
    ns, why = _fold_self(4, sim)
    assert ns.cls_c is not None and why.startswith("built") and ns.cls_c.n_tiers == 6 and ns.cls_c.my_tier == 4
    ns3, why3 = _fold_self(2, sim)                                           # a 3080 seat: four lanes, n_tiers stays 0 (the struct of before)
    assert ns3.cls_c is not None and ns3.cls_c.n_tiers == 0
    old = types.SimpleNamespace(formhp_peer_cls_abi=None)                    # a library built before LA12g: no lane limit
    ns2, why2 = _fold_self(5, old)
    assert ns2.cls_c is None and "folded classify writes 0 lanes" in why2 and "Triton classify serves" in why2
    monkeypatch.setattr(pg, "cls_max_tiers", lambda lib: 4)                  # an old library answers four words: 4 lanes
    ns4, why4 = _fold_self(5, sim)
    assert ns4.cls_c is None and "writes 4 lanes, this tier map has 6" in why4
