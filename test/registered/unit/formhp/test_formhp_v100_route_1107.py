# SPDX-License-Identifier: Apache-2.0
"""formhp-v100-launches-1107: the routing / activation / combine kernels of the sort-based V100 expert forms (formhp_v100_route). CPU only, Triton
interpreter (TRITON_INTERPRET=1). Each kernel is compared with the torch chain it replaces (the previous code of the forms, written out here as the
independent reference) on random lists with foreign lanes; the sm_70 GEMMs are not involved (their stand-ins are in the per-form tests)."""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.moe import formhp_v100_experts_int4 as XI  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_route as R  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

CPU = torch.device("cpu")


def lists(n_lanes, cap, n_experts=64, seed=0, dead_frac=0.5):
    gen = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, n_experts, (n_lanes,), generator=gen, dtype=torch.int32)
    g2l = torch.full((n_experts,), -1, dtype=torch.int32)
    held = torch.randperm(n_experts, generator=gen)[:cap]
    g2l[held] = torch.arange(cap, dtype=torch.int32)
    if dead_frac >= 1.0:
        g2l.fill_(-1)
    return ids, g2l


def ref_route(ids, g2l, cap):
    """The torch chain of the grouped / TurboMind forms (previous code)."""
    local = g2l.index_select(0, ids.long())
    valid = local >= 0
    key = torch.where(valid, local.long(), torch.full_like(local.long(), cap))
    skey, sidx = torch.sort(key, stable=True)
    offs = torch.searchsorted(skey, torch.arange(cap + 1)).to(torch.int32)
    inv = torch.empty(ids.numel(), dtype=torch.int32)
    inv.scatter_(0, sidx, torch.arange(ids.numel(), dtype=torch.int32))
    return sidx.to(torch.int32), inv, offs


@pytest.mark.parametrize("lanes,cap,seed", [(1, 1, 0), (4, 3, 1), (10, 5, 2), (60, 24, 3), (160, 40, 4), (333, 120, 5), (640, 128, 6)])
def test_route_sort_equals_the_torch_chain(lanes, cap, seed):
    ids, g2l = lists(lanes, cap, n_experts=max(cap + 4, 64), seed=seed)
    wk = R.RouteWork(R.ROUTE_MAX_LANES, 512, CPU)
    sidx, inv, offs = R.route_sort(ids, g2l, cap, wk)
    rs, ri, ro = ref_route(ids, g2l, cap)
    assert torch.equal(offs, ro), (offs, ro)
    nv = int(ro[cap])
    assert torch.equal(sidx[:nv], rs[:nv])                              # the live lanes: same stable order
    assert torch.equal(torch.sort(sidx).values, torch.arange(lanes, dtype=torch.int32))   # a permutation of all lanes
    assert torch.equal(inv[sidx.long()], torch.arange(lanes, dtype=torch.int32))          # inv is its inverse
    assert torch.equal(inv.long()[torch.nonzero(inv < nv).flatten()].sort().values, torch.arange(nv))
    # every lane the chain puts at a live position gets the same position here
    live_lanes = rs[:nv].long()
    assert torch.equal(inv[live_lanes], ri[live_lanes])


def test_route_sort_all_foreign_and_all_local():
    wk = R.RouteWork(R.ROUTE_MAX_LANES, 512, CPU)
    ids, g2l = lists(37, 8, dead_frac=1.0)
    sidx, inv, offs = R.route_sort(ids, g2l, 8, wk)
    assert int(offs[8]) == 0 and bool((offs == 0).all())
    ids = torch.tensor([3, 3, 3, 1, 1, 2], dtype=torch.int32)
    g2l = torch.tensor([-1, 0, 1, 2], dtype=torch.int32)
    sidx, inv, offs = R.route_sort(ids, g2l, 3, wk)
    assert sidx.tolist() == [3, 4, 5, 0, 1, 2] and offs.tolist() == [0, 2, 3, 6]      # stable: lanes 3,4 (local 0), 5 (local 1), then 0,1,2 (local 2)
    assert inv.tolist() == [3, 4, 5, 0, 1, 2]


def test_route_sort_int64_ids_and_unaligned_sizes():
    wk = R.RouteWork(R.ROUTE_MAX_LANES, 512, CPU)
    ids, g2l = lists(77, 20, seed=9)
    a = R.route_sort(ids, g2l, 20, wk)
    out_a = [x.clone() for x in a]
    b = R.route_sort(ids.long(), g2l, 20, wk)
    assert all(torch.equal(x, y) for x, y in zip(out_a, b))


@pytest.mark.parametrize("lanes,cap,bm,seed", [(6, 5, 8, 0), (20, 7, 8, 1), (60, 24, 16, 2), (160, 40, 16, 3), (60, 100, 8, 4), (100, 10, 16, 5)])
def test_route_blocks_equals_the_int4_reference(lanes, cap, bm, seed):
    ids, g2l = lists(lanes, cap, n_experts=max(cap + 4, 64), seed=seed)
    w = torch.rand(lanes, generator=torch.Generator().manual_seed(seed))
    wk = R.RouteWork(R.ROUTE_MAX_LANES, 512, CPU)
    sorted_ids, eid, ntpp, weff = R.route_blocks(ids, w, g2l, cap, bm, wk)
    local = g2l.index_select(0, ids.long())
    valid = local >= 0
    rs, re, rn = XI.route_blocks(local.clamp(min=0), valid, cap, bm)
    assert torch.equal(sorted_ids, rs) and torch.equal(eid, re) and torch.equal(ntpp, rn)
    assert torch.equal(weff, torch.where(valid, w, torch.zeros(())))


def test_route_blocks_dead_lane_semantics():
    """Id -1 (expert not on this card) has no lane in the padded list; the sentinel R fills every pad."""
    ids = torch.tensor([5, 9, 5, 2], dtype=torch.int32)
    g2l = torch.full((16,), -1, dtype=torch.int32)
    g2l[5], g2l[2] = 0, 1
    wk = R.RouteWork(R.ROUTE_MAX_LANES, 512, CPU)
    sorted_ids, eid, ntpp, weff = R.route_blocks(ids, torch.ones(4), g2l, 2, 4, wk)
    assert sorted_ids[:8].tolist() == [0, 2, 4, 4, 3, 4, 4, 4] and eid[:2].tolist() == [0, 1] and int(ntpp[0]) == 8
    assert weff.tolist() == [1.0, 0.0, 1.0, 1.0]


def test_gather_rows_and_swiglu_and_combine_sorted_equal_the_chain():
    gen = torch.Generator().manual_seed(11)
    S, K, HH, I, cap = 12, 10, 96, 40, 20
    ids, g2l = lists(S * K, cap, n_experts=64, seed=12)
    wk = R.RouteWork(R.ROUTE_MAX_LANES, 512, CPU)
    sidx, inv, offs = R.route_sort(ids, g2l, cap, wk)
    nv = offs[cap:]
    n = int(nv)
    h = torch.randn(S, HH, generator=gen).bfloat16()
    xs = R.gather_rows(h, sidx, nv, K)
    ref = h.to(torch.float16).index_select(0, sidx.long() // K)
    assert torch.equal(xs[:n], ref[:n]) and bool((xs[n:] == 0).all())
    gu = torch.randn(S * K, 2 * I, generator=gen).half()
    inter = R.swiglu(gu, nv, I)
    chain = (torch.nn.functional.silu(gu[:, :I].float()) * gu[:, I:].float()).to(torch.float16)
    assert (inter[:n].float() - chain[:n].float()).abs().max() <= 2e-3 * chain[:n].float().abs().max() + 1e-6
    assert bool((inter[n:] == 0).all())
    gate, up = gu[:, :I].contiguous(), gu[:, I:].contiguous()
    assert torch.equal(R.swiglu(gate, nv, I, up=up), inter)
    assert torch.equal(R.swiglu(gate, None, I, up=up, n_fixed=n), inter)
    y = torch.randn(S * K, HH, generator=gen).half()
    w = torch.rand(S, K, generator=gen)
    out = torch.empty(S, HH)
    R.combine_sorted(y, inv, w, nv, out, K)
    local = g2l.index_select(0, ids.long()).view(S, K)
    ref_out = torch.zeros(S, HH)
    for t in range(S):
        for j in range(K):
            if local[t, j] >= 0:
                ref_out[t] += float(w[t, j]) * y[int(inv[t * K + j])].float()
    assert torch.allclose(out, ref_out, rtol=1e-5, atol=1e-5)


def test_lanes_and_combine_lanes_equal_the_chain():
    gen = torch.Generator().manual_seed(21)
    T, K, HH, cap = 7, 10, 64, 12
    ids, g2l = lists(T * K, cap, n_experts=64, seed=22)
    ids = ids.view(T, K).contiguous()
    w = torch.rand(T, K, generator=gen)
    lid, weff = R.lanes(ids, w, g2l)
    local = g2l.index_select(0, ids.reshape(-1).long()).view(T, K)
    assert torch.equal(lid, local.clamp(min=0).to(torch.int32))
    assert torch.equal(weff, torch.where(local >= 0, w, torch.zeros(())))
    y = torch.randn(T * K, HH, generator=gen).half()
    y[(weff.view(-1) == 0).nonzero().flatten()] = float("nan")             # a dead lane's row must not be read
    out = torch.empty(T, HH)
    R.combine_lanes(y, weff, out, K)
    ref = (torch.nan_to_num(y.float().view(T, K, HH)) * weff[..., None]).sum(1)
    assert torch.allclose(out, ref, rtol=1e-5, atol=1e-5) and bool(torch.isfinite(out).all())


def test_fits_and_usable(monkeypatch):
    assert R.fits(640, 512) and not R.fits(2048 * 10, 8) and not R.fits(10, 5000) and not R.fits(0, 4)
    assert R.usable(CPU)                       # the interpreter is on in this file; there is no off switch (the chain is the automatic fallback)
    wk = R.RouteWork(64, 8, CPU)
    with pytest.raises(ValueError):
        R.route_sort(torch.zeros(200, dtype=torch.int32), torch.zeros(4, dtype=torch.int32), 4, wk)


# ======================================================================================================================================
# sm_70 compile (no card needed: Triton lowers to PTX and ptxas builds the cubin for compute 7.0) -- the CPU counterpart of `nvcc -c`
# ======================================================================================================================================
_SM70_JOBS = {
    "route_sort": ("_route_sort_kernel", {"ids_ptr": "*i32", "g2l_ptr": "*i32", "skey_ptr": "*i32", "sidx_ptr": "*i32", "inv_ptr": "*i32", "offs_ptr": "*i32",
                                         "R": "i32", "CAP": "i32", "NE": "i32", "RP": "constexpr", "CP": "constexpr", "STEPS": "constexpr"},
                   {"RP": 1024, "CP": 512, "STEPS": 11}),
    "route_blocks": ("_route_blocks_kernel", {"ids_ptr": "*i64", "g2l_ptr": "*i32", "w_ptr": "*fp32", "weff_ptr": "*fp32", "skey_ptr": "*i32", "sidx_ptr": "*i32",
                                             "inv_ptr": "*i32", "offs_ptr": "*i32", "pend_ptr": "*i32", "sorted_ids_ptr": "*i32", "eid_ptr": "*i32",
                                             "ntpp_ptr": "*i32", "R": "i32", "CAP": "i32", "NE": "i32", "MAXPAD": "i32", "NBLK": "i32", "BM": "constexpr", "RP": "constexpr",
                                             "CP": "constexpr", "STEPS": "constexpr", "ESTEPS": "constexpr", "FB": "constexpr", "BB": "constexpr"},
                     {"BM": 16, "RP": 1024, "CP": 512, "STEPS": 11, "ESTEPS": 10, "FB": 1024, "BB": 128}),
    "gather_rows": ("_gather_rows_kernel", {"h_ptr": "*bf16", "sidx_ptr": "*i32", "nv_ptr": "*i32", "xs_ptr": "*fp16", "K": "constexpr", "HH": "i32", "HB": "constexpr"},
                    {"K": 10, "HB": 4096}),
    "swiglu_fused": ("_swiglu_kernel", {"gate_ptr": "*fp16", "up_ptr": "*fp16", "inter_ptr": "*fp16", "nv_ptr": "*i32", "R": "i32", "NV_FIXED": "i32",
                                       "STRIDE": "constexpr", "UPOFF": "constexpr", "NI": "constexpr", "USE_NV": "constexpr", "RB": "constexpr", "CB": "constexpr"},
                     {"STRIDE": 1280, "UPOFF": 640, "NI": 640, "USE_NV": True, "RB": 16, "CB": 128}),
    "swiglu_pair": ("_swiglu_kernel", {"gate_ptr": "*fp16", "up_ptr": "*fp16", "inter_ptr": "*fp16", "nv_ptr": "*fp16", "R": "i32", "NV_FIXED": "i32",
                                      "STRIDE": "constexpr", "UPOFF": "constexpr", "NI": "constexpr", "USE_NV": "constexpr", "RB": "constexpr", "CB": "constexpr"},
                    {"STRIDE": 768, "UPOFF": 0, "NI": 768, "USE_NV": False, "RB": 16, "CB": 128}),
    "combine_sorted": ("_combine_sorted_kernel", {"y_ptr": "*fp16", "inv_ptr": "*i32", "ws_ptr": "*fp32", "nv_ptr": "*i32", "out_ptr": "*fp32", "KK": "constexpr",
                                                 "HH": "i32", "BLOCK": "constexpr"}, {"KK": 10, "BLOCK": 512}),
    "combine_lanes": ("_combine_lanes_kernel", {"y_ptr": "*fp16", "weff_ptr": "*fp32", "out_ptr": "*fp32", "KK": "constexpr", "HH": "i32", "BLOCK": "constexpr"},
                      {"KK": 10, "BLOCK": 512}),
    "lanes": ("_lanes_kernel", {"ids_ptr": "*i32", "w_ptr": "*fp32", "g2l_ptr": "*i32", "lid_ptr": "*i32", "weff_ptr": "*fp32", "R": "i32", "NE": "i32", "RB": "constexpr"},
              {"RB": 256}),
}


_SM70_SCRIPT = """
import importlib.util, json, os, sys
os.environ.pop("TRITON_INTERPRET", None)
spec = importlib.util.spec_from_file_location("formhp_v100_route", sys.argv[1])
R = importlib.util.module_from_spec(spec)
sys.modules["formhp_v100_route"] = R
spec.loader.exec_module(R)
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
name, sig, consts = json.loads(sys.argv[2])
k = triton.compile(ASTSource(fn=getattr(R, name), signature=sig, constexprs=consts), target=GPUTarget("cuda", 70, 32))
assert ".target sm_70" in k.asm["ptx"] and len(k.asm["cubin"]) > 0
print("SM70_OK", len(k.asm["ptx"]), len(k.asm["cubin"]))
"""


@pytest.mark.parametrize("name", sorted(_SM70_JOBS))
def test_route_kernels_lower_to_sm70_cubin_without_a_card(name, tmp_path):
    """The sort / binary search / barrier / scatter (tl.sort, tl.cumsum, debug_barrier) must LOWER for the V100: Triton -> PTX -> ptxas (compute 7.0).
    A fresh process without the interpreter (the CPU counterpart of `nvcc -c`)."""
    import json
    import subprocess
    import sys

    script = tmp_path / "compile_sm70.py"
    script.write_text(_SM70_SCRIPT)
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    r = subprocess.run([sys.executable, str(script), R.__file__, json.dumps(_SM70_JOBS[name])], capture_output=True, text=True, env=env, timeout=300)
    if r.returncode and ("ptxas" in r.stderr.lower() and "not found" in r.stderr.lower() or "No module named" in r.stderr):
        pytest.skip(f"no Triton CUDA toolchain here: {r.stderr[-300:]}")
    assert r.returncode == 0 and "SM70_OK" in r.stdout, r.stderr[-1500:]


def test_l3_ids_outside_the_expert_table_are_foreign_lanes():
    """-1 / >= n_experts must neither read g2l out of range nor count as a local lane (route_sort, route_blocks, lanes)."""
    g2l = torch.full((16,), -1, dtype=torch.int32)
    g2l[3], g2l[5] = 0, 1
    ids = torch.tensor([3, -1, 5, 9999, 3, 16, -7, 5], dtype=torch.int32)
    wk = R.RouteWork(R.ROUTE_MAX_LANES, 512, CPU)
    sidx, inv, offs = R.route_sort(ids, g2l, 2, wk)
    assert offs.tolist() == [0, 2, 4] and sidx[:4].tolist() == [0, 4, 2, 7]           # only the lanes with a valid id on a held expert
    sorted_ids, eid, ntpp, weff = R.route_blocks(ids, torch.ones(8), g2l, 2, 4, wk)
    assert weff.tolist() == [1, 0, 1, 0, 1, 0, 0, 1]
    lid, we = R.lanes(ids.view(2, 4).contiguous(), torch.ones(2, 4), g2l)
    assert we.view(-1).tolist() == [1, 0, 1, 0, 1, 0, 0, 1] and lid.view(-1).tolist() == [0, 0, 1, 0, 0, 0, 0, 1]


def test_l4_gather_rows_takes_a_non_contiguous_activation():
    wk = R.RouteWork(R.ROUTE_MAX_LANES, 512, CPU)
    ids = torch.tensor([1, 2, 1, 2], dtype=torch.int32)
    g2l = torch.tensor([-1, 0, 1], dtype=torch.int32)
    sidx, inv, offs = R.route_sort(ids, g2l, 2, wk)
    base = torch.randn(2, 8).bfloat16()
    h = torch.stack([base, base * 2], 2)[:, :, 0]                          # a strided view
    assert not h.is_contiguous()
    xs = R.gather_rows(h, sidx, offs[2:], 2)
    assert torch.equal(xs.float(), h.contiguous().to(torch.float16).index_select(0, sidx.long() // 2).float())
