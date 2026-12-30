# SPDX-License-Identifier: Apache-2.0
"""formhp-fenster2-1027: CPU tests of the int2 port of peerrtt-1026 B/E+F/G and of the HC work. CPU only.

Pinned here:
  * G in the TIER-SKIP wait kernel (the one production runs): bf16 partials are added bit-identically to the fp32 wire, in seat order,
    with a skipped seat adding nothing -- the real kernel body over the host simulation.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import ctypes
import subprocess

import pytest
import torch

from flliper.srt.layers.moe import formhp_graph_ops as ops
from flliper.test.ci.ci_register import register_cpu_ci

import test_formhp_peerrtt_1026 as prt

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

vp, i32 = ctypes.c_void_p, ctypes.c_int32
H = prt.H


@pytest.fixture(scope="module")
def xsim(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("xsim") / "libformhp_xchg_sim.so")
    r = subprocess.run(["make", "-C", ops.CSRC_DIR, f"SIM_SO={out}", out], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    lib = ctypes.CDLL(out)
    lib.formhp_sim_wait_add_skip.argtypes = [ops.XchgEndpointC, vp, i32, i32, i32, vp, i32]
    return lib


def _bf16(rows, seed):
    g = torch.Generator().manual_seed(seed)
    v = (torch.randn((rows, H), generator=g) * 3).to(torch.bfloat16)
    v[0, :3] = torch.tensor([0.0, -0.0, 1e-30]).to(torch.bfloat16)
    return v


@pytest.mark.parametrize("want", [(1, 1), (1, 0), (0, 1)])
@pytest.mark.parametrize("threads,unroll", [(1, 1), (64, 3), (512, 5)])
@pytest.mark.parametrize("rows", [1, 3, 4])
def test_skip_wait_adds_bf16_partials_bit_identically_to_the_fp32_wire(xsim, want, threads, unroll, rows):
    a, b = _bf16(rows, 1), _bf16(rows, 2)
    totals = {}
    for pb in (4, 2):
        w = prt.Win(rows=rows)
        w.ep.part_bytes = pb
        for seat, part in ((0, a), (1, b)):
            if not want[seat]:
                continue  # a seat without entries in this layer: nothing written, not waited on
            base = w.g.host_part_slot(seat, 0)
            hdr = w.host[base: base + 16].view(torch.uint32)
            hdr[0], hdr[1], hdr[2], hdr[3] = 0, 0, 1, rows
            if pb == 4:
                w.host[base + 16: base + 16 + rows * H * 4].view(torch.float32)[:] = part.float().reshape(-1)
            else:
                w.host[base + 16: base + 16 + rows * H * 2].view(torch.bfloat16)[:] = part.reshape(-1)
            f = w.g.host_part_arrive_flag(seat, 0)
            w.host[f: f + 4].view(torch.uint32)[0] = w.use
        ctl = torch.zeros(ops.SEAT_CTL_WORDS, dtype=torch.int64)
        ctl[0], ctl[1] = want  # the seat counts the put_skip kernel wrote (layer 0 of 4: not the last layer)
        w.ep.deadline_ns = 1_000_000_000
        total = torch.full((rows, H), 1.0)
        total[0, 0] = -0.0
        xsim.formhp_sim_wait_add_skip(w.ep, total.data_ptr(), rows, 0, unroll, ctl.data_ptr(), threads)
        assert w.verdict() is None
        totals[pb] = total
    expect = torch.full((rows, H), 1.0)
    expect[0, 0] = -0.0
    if want[0]:
        expect = expect + a.float()
    if want[1]:
        expect = expect + b.float()
    assert torch.equal(totals[4].view(torch.int32), expect.view(torch.int32))
    assert torch.equal(totals[2].view(torch.int32), expect.view(torch.int32))


# ----------------------------------------------------------------------------------------------------------------------------------
# HC: router split-K + persistent CTAs per SM (layers/hc_read_fused.py), the real kernel under the Triton interpreter
# ----------------------------------------------------------------------------------------------------------------------------------
import sys  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "layers"))
import test_hc_read_fused_1026 as hrt  # noqa: E402

from flliper.srt.layers import hc_read_fused as hr  # noqa: E402


def test_router_split_choice_fills_the_card_with_divisors_of_the_k_tiles():
    assert hr.router_split(170, 512, 2560) == 5   # 32 blocks x 5 splits of 2 K tiles
    assert hr.router_split(2, 512, 2560) == 1     # the interpreter's 2 programs: the former router
    assert hr.router_split(40, 512, 2560) == 1
    assert hr.router_split(170, 64, 512) == 2     # 2 K tiles only
    assert hr.router_split(400, 16, 4096) == 16   # capped by ROUTER_SPLIT_MAX and a divisor of 16 tiles


def test_choose_grid_mult_needs_equal_outputs_and_a_margin_over_the_baseline_noise():
    t = {1: [30.0, 29.0, 31.0], 2: [25.0, 25.5, 24.0], 3: [24.0, 23.0, 23.5], 4: [20.0, 20.0, 20.0]}
    assert hr.choose_grid_mult(t, {1: True, 2: True, 3: True, 4: False})[0] == 3   # x4 differs: never taken
    assert hr.choose_grid_mult({1: [30.0, 29.0, 31.0], 2: [29.5, 29.5, 29.5]}, {1: True, 2: True})[0] == 1  # inside the noise
    best, why = hr.choose_grid_mult(t, {1: True, 2: True, 3: True, 4: True})
    assert best == 4 and "x4=20.0us" in why and why.endswith("-> x4")
    assert hr.choose_grid_mult({}, {})[0] == 1


def test_router_split_and_grid_mult_under_the_interpreter():
    res = hrt._run("""
        bad = []
        g = torch.Generator().manual_seed(11)
        for h, NE, RS in ((512, 64, 2), (1024, 64, 4)):
            W = mk(h=h, NE=NE)
            hc = W["hc"]
            for T in (1, 5, 16):
                x = torch.randn(T, hc * h, generator=g).to(DT)
                bo = torch.randn(T, h, generator=g).to(DT)
                injp = torch.randn(T, hc, generator=g) * 2
                kw = dict(router_w=W["wr"], gate_w=W["wg"], top_k=10, renormalize=True)
                args = (x, hr.HcPending(bo, injp), W["nw"], W["wd"], W["sd"], W["wu"], W["su"], W["wi"], hc, h, 1e-6)
                o1 = hr.hc_read(*args, router_splits=1, **kw)
                l1 = o1.logits.clone()
                outs = []
                for gm in (1, 2, 3):
                    o = hr.hc_read(*args, router_splits=RS, grid_mult=gm, **kw)
                    outs.append((o, o.logits.clone()))
                oS, lS = outs[0]
                same = all(torch.equal(oS.x, o.x) and torch.equal(oS.mixed, o.mixed) and torch.equal(oS.inj, o.inj)
                           and torch.equal(oS.ids, o.ids) and torch.equal(oS.weights, o.weights) and torch.equal(lS, l)
                           and torch.equal(oS.gate_sh, o.gate_sh) for o, l in outs[1:])
                rest = torch.equal(oS.x, o1.x) and torch.equal(oS.mixed, o1.mixed) and torch.equal(oS.inj, o1.inj) and torch.equal(oS.gate_sh, o1.gate_sh)
                ref = oS.mixed.double() @ W["wr"].double().t()
                sab = oS.mixed.double().abs() @ W["wr"].double().abs().t()
                okc, use = hr._ulp_contract(lS, ref, sab, DT)
                ids, w = topk_ref(oS.mixed, lS)
                okt = hr._same_topk(oS.ids, oS.weights, ids, w, lS)[0]
                near = float((lS - l1).abs().max()) <= 2 ** -9 * float(l1.abs().max())
                clean = hr.counters_clean(torch.device("cpu"))[0]
                if not (same and rest and okc and okt and near and clean):
                    bad.append((h, RS, T, same, rest, okc, round(use, 3), okt, near, clean))
        print("RES", bad)
    """)
    assert res == "[]", res


def test_the_self_test_passes_with_the_router_split():
    res = hrt._run("""
        W = mk(h=1024, NE=64)
        gr, moe, mix_today = stub(W)
        hr.router_split = lambda sm, ne, h: 4   # the card's choice (the interpreter would pick 1)
        ok, router_ok, why = hr.selftest(gr, moe, rows=(1, 5, 16), mix_today=mix_today, topk_today=lambda m, lg: topk_ref(m, lg), native=True)
        print("RES", ok, router_ok, "router stage FAILED" in why)
    """)
    assert res == "True True False", res


def test_the_tune_hook_names_off_failure_and_choice(monkeypatch, caplog):
    import types

    from flliper.srt.layers import hyperconnection as hcm

    cls = next(c for c in vars(hcm).values() if isinstance(c, type) and hasattr(c, "_hc_read_tune"))
    st = hr.HcReadState
    monkeypatch.setattr(st, "grid_mult", 1)
    monkeypatch.setattr(st, "tuned", False)
    fake = types.SimpleNamespace(HcReadState=st, TUNE_TAG=hr.TUNE_TAG, tune_enabled=lambda: False, tune_grid=None)
    with caplog.at_level("INFO"):
        cls._hc_read_tune(object(), fake, None)
    assert st.tuned and st.grid_mult == 1 and any("FORMHP-HC-READ-TUNE OFF" in r.getMessage() for r in caplog.records)

    def boom(gr, moe):
        raise RuntimeError("event timing failed")

    st.tuned = False
    st.grid_mult = 3
    fake = types.SimpleNamespace(HcReadState=st, TUNE_TAG=hr.TUNE_TAG, tune_enabled=lambda: True, tune_grid=boom)
    with caplog.at_level("INFO"):
        cls._hc_read_tune(object(), fake, None)
    assert st.tuned and st.grid_mult == 1 and any("FORMHP-HC-READ-TUNE FAILED" in r.getMessage() for r in caplog.records)

    def good(gr, moe):
        st.grid_mult = 2
        return 2, "rows=16+48 router=on x1=30.0us x2=24.0us -> x2"

    fake = types.SimpleNamespace(HcReadState=st, TUNE_TAG=hr.TUNE_TAG, tune_enabled=lambda: True, tune_grid=good)
    cls._hc_read_tune(object(), fake, None)          # already tuned: no second measurement ...
    assert st.grid_mult == 1
    with caplog.at_level("INFO"):
        cls._hc_read_tune(object(), fake, object(), again=True)   # ... except once more for the FFN read with the router fold
    assert st.grid_mult == 2 and any("grid=x2 CTAs per SM" in r.getMessage() for r in caplog.records)
