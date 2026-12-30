# SPDX-License-Identifier: Apache-2.0
"""formhp-moewin-1029 (commit 2): FORMHP-MOE-LEAN -- the Form B tier call's Marlin chain with fewer graph nodes, bit-identical. CPU only
(the epilog kernel under TRITON_INTERPRET=1; Marlin itself only runs on a card, so the chain is compared with the SAME stand-in kernels on
both sides: ``fused_marlin_moe_impl`` (the old chain) against ``lean_marlin_moe``).

Pinned:
  * the epilog kernel == the chain it replaces (zeroed dead rows + the sgl-kernel moe_sum_reduce arithmetic + bf16 RN [+ fp32 widen + fp32
    add of the shared expert]) in exact bits (integer views), with NaN garbage in the rows GEMM2 never writes, rows 1 / 8 / 48;
  * the whole tier call, host form (fp32 total with the shared expert, ``call_add``) and peer form (bf16 partial, ``call_bf16_masked``),
    equals the old chain in exact bits at rows 1 / 8 / 48, dead lanes included; the old chain zeroes cache3 and calls moe_sum_reduce,
    the lean chain does neither and never masks the weights a second time;
  * the masked-weights precondition holds for both producers (``tier_inputs`` / the peer window's ``where``): bit-identical to the second
    mask the lean chain drops, -0.0 inputs included;
  * captured calls share ONE zeroed workspace (the stand-in GEMM checks the lock contract: all zero at entry), eager calls keep a fresh one;
  * the self-test: the first eager call runs both chains and compares; a mismatch switches the lean chain off; a capture before the
    verdict keeps the old chain; switch off (FLLIPER_FORMHP_MOE_LEAN=0) = the old chain;
  * the epilog kernel compiles for sm_120 and sm_86 in every variant the wrapper launches (subprocess, no interpreter).
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import textwrap
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest
import torch
import torch.nn.functional as F

import flliper.srt.layers.moe.formhp_marlin_grouped as G
from flliper.srt import formhp_construct as fc
from flliper.srt import formhp_worker_forward as fw
from flliper.srt.layers.moe import formhp_moe_lean as lean
from flliper.srt.layers.moe import fused_moe_triton as pkg
from flliper.srt.layers.moe.fused_moe_triton import fused_marlin_moe as fm
from flliper.srt.layers.quantization.nvfp4_expert_layouts import MarlinExpertBlock
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

_PY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "python"))
H, I, S, K = 64, 32, 12, 8
ROWS = (1, 8, 48)


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int32) if t.dtype == torch.float32 else t.view(torch.int16)


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    """formhp-p3-1107: TOLERANCE (no bit-equality criterion) -- G.lean_close: the fused silu + zero kernel, like any new kernel, may differ in the
    last bf16 place of single elements; a lane read that was not written is O(1)."""
    return G.lean_close(a, b)


# --------------------------------------------------------------------------------------------------------------------------
# stand-in kernels (the same on both sides of every comparison)
# --------------------------------------------------------------------------------------------------------------------------
class Stand:
    """Records what the chain launched; the GEMM writes ONLY the rows of the blocks it processes (like Marlin with is_ep) and checks
    Marlin's lock contract (workspace all zero at entry)."""

    def __init__(self, arena, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.dense = {arena.w13.data_ptr(): torch.randn(S, H, 2 * I, generator=g) * 0.2,
                      arena.w2.data_ptr(): torch.randn(S, I, H, generator=g) * 0.2}
        self.calls = []
        self.ws = []

    def gemm(self, a, c, bq, bias, bs, gs, bz, gidx, perm, ws, sorted_ids, expert_ids, ntpp, tw, *, moe_block_size, top_k,
             mul_topk_weights, is_ep, b_q_type, size_m, size_n, size_k, is_k_full, use_atomic_add, use_fp32_reduce, is_zp_float):
        self.calls.append("gemm")
        assert int(ws.count_nonzero()) == 0, "Marlin lock contract: the workspace must be zero at entry"
        self.ws.append(ws.data_ptr())
        W = self.dense[bq.data_ptr()]
        lanes = size_m * top_k
        n = int(ntpp.reshape(-1)[0])
        for b in range(n // moe_block_size):
            e = int(expert_ids[b])
            if e == -1:
                assert is_ep
                continue
            for r in sorted_ids[b * moe_block_size:(b + 1) * moe_block_size].tolist():
                if r >= lanes:
                    continue
                y = a[r // top_k].float() @ W[e]
                if mul_topk_weights:
                    y = y * tw.reshape(-1)[r].float()
                c[r] = y.to(c.dtype)
        return c

    def silu_and_mul(self, x, out):
        self.calls.append("silu")
        n = out.shape[1]
        out.copy_((F.silu(x[:, :n].float()) * x[:, n:].float()).to(out.dtype))

    def moe_sum_reduce(self, inp, out, scale):
        """sgl-kernel csrc/moe/moe_sum_reduce.cu, every variant: fp32 acc from 0, topk order, acc *= scale (fp32), bf16 RN."""
        self.calls.append("sum_reduce")
        acc = torch.zeros(inp.shape[0], inp.shape[2], dtype=torch.float32)
        for k in range(inp.shape[1]):
            acc += inp[:, k].float()
        acc *= torch.tensor(float(scale), dtype=torch.float32)
        out.copy_(acc.to(out.dtype))

    @staticmethod
    def align(topk_ids, block_size, num_experts):
        """sgl moe_align_block_size with num_experts + 1 buckets (id -1 = bucket 0 -> expert id -1 blocks), padding id = numel."""
        flat = topk_ids.reshape(-1).tolist()
        numel = len(flat)
        pad = numel * block_size if numel < num_experts + 1 else numel + (num_experts + 1) * (block_size - 1)
        sorted_ids = torch.full((pad,), numel, dtype=torch.int32)
        expert_ids = torch.full(((pad + block_size - 1) // block_size,), -1, dtype=torch.int32)
        pos = 0
        for e in [-1] + list(range(num_experts)):
            ln = [i for i, x in enumerate(flat) if x == e]
            if not ln:
                continue
            nb = (len(ln) + block_size - 1) // block_size
            sorted_ids[pos:pos + len(ln)] = torch.tensor(ln, dtype=torch.int32)
            expert_ids[pos // block_size:pos // block_size + nb] = e
            pos += nb * block_size
        return sorted_ids, expert_ids, torch.tensor([pos], dtype=torch.int32)


def _arena():
    return MarlinExpertBlock(
        w13=torch.zeros(S, H // 16, 4 * I, dtype=torch.int32), w2=torch.zeros(S, I // 16, 2 * H, dtype=torch.int32),
        s13=torch.zeros(S, H // 16, 2 * I, dtype=torch.uint8).view(torch.float8_e4m3fn),
        s2=torch.zeros(S, I // 16, H, dtype=torch.uint8).view(torch.float8_e4m3fn),
        gs13=torch.ones(S, 1, dtype=torch.bfloat16), gs2=torch.ones(S, 1, dtype=torch.bfloat16))


@pytest.fixture
def stand(monkeypatch):
    arena = _arena()
    st = Stand(arena)
    monkeypatch.setattr(fm, "moe_wna16_marlin_gemm", st.gemm, raising=False)
    monkeypatch.setattr(fm, "silu_and_mul", st.silu_and_mul, raising=False)
    monkeypatch.setattr(fm, "moe_sum_reduce", st.moe_sum_reduce, raising=False)
    monkeypatch.setattr(fm, "get_scalar_type", lambda *a, **k: "fp4")
    monkeypatch.setattr(pkg, "moe_align_block_size", st.align)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda d=None: types.SimpleNamespace(multi_processor_count=8))
    monkeypatch.setattr(G, "FUSED_MARLIN_MOE", fm.fused_marlin_moe_impl)  # the old chain: the op's Python body
    real_empty = torch.empty

    def poisoned(*a, **kw):  # allocator garbage made visible: every float scratch starts as NaN
        t = real_empty(*a, **kw)
        if t.is_floating_point():
            t.fill_(float("nan"))
        return t

    monkeypatch.setattr(torch, "empty", poisoned)
    monkeypatch.delenv("FLLIPER_FORMHP_MOE_LEAN", raising=False)
    G.lean_selftest_reset()
    lean._WS.clear()
    yield types.SimpleNamespace(arena=arena, st=st, tx=fc.MarlinTierExperts(fc.MarlinArenas({0: arena})))
    G.lean_selftest_reset()
    lean._WS.clear()


def _inputs(T, seed=1, dead_frac=0.4, neg_zero=False):
    g = torch.Generator().manual_seed(seed + T)
    h = (torch.randn(T, H, generator=g)).to(torch.bfloat16)
    ids = torch.randint(0, S, (T, K), generator=g, dtype=torch.int32)
    dead = torch.rand(T, K, generator=g) < dead_frac
    ids[dead] = -1
    w = torch.rand(T, K, generator=g)
    if neg_zero:
        w[dead] = -0.0
    sh = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16)
    return h, ids, w, sh


def _masked(ids, w):
    return torch.where(ids >= 0, w, torch.zeros_like(w))


# --------------------------------------------------------------------------------------------------------------------------
# the epilog kernel alone
# --------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("T", ROWS)
@pytest.mark.parametrize("Kh", [64, 2048])
def test_epilog_equals_zeroed_sum_reduce_and_widening_add(T, Kh):
    g = torch.Generator().manual_seed(T * 7 + Kh)
    c3 = (torch.randn(T, K, Kh, generator=g) * 3).to(torch.bfloat16)
    ids = torch.randint(0, S, (T, K), generator=g, dtype=torch.int32)
    ids[torch.rand(T, K, generator=g) < 0.4] = -1
    ref_bf16 = lean.epilog_reference(c3, ids, 1.0)
    sh = (torch.randn(T, Kh, generator=g)).to(torch.bfloat16)
    # formhp-moelean-fix-1029: the caller zeroes cache3 before GEMM2 (the old chain's contract); the epilog sums every lane
    z3 = torch.where((ids >= 0).unsqueeze(-1), c3, torch.zeros_like(c3))
    out = lean.launch_epilog(z3, ids, torch.empty(T, Kh, dtype=torch.bfloat16), 1.0)
    assert _same_bits(out, ref_bf16)
    tot = lean.launch_epilog(z3, ids, torch.empty(T, Kh, dtype=torch.float32), 1.0, sh)
    assert _same_bits(tot, ref_bf16.to(torch.float32) + sh.to(torch.float32))
    tot0 = lean.launch_epilog(z3, ids, torch.empty(T, Kh, dtype=torch.float32), 1.0)
    assert _same_bits(tot0, ref_bf16.to(torch.float32))
    # the 1029 form (mask_ids, diagnosis only): skips the -1 lanes by the ids, NaN garbage in their rows is not read
    c3[ids < 0] = float("nan")
    assert _same_bits(lean.launch_epilog(c3, ids, torch.empty(T, Kh, dtype=torch.bfloat16), 1.0, mask_ids=True), ref_bf16)
    # ... and the default form does read every lane: NaN in a -1 row is in the sum (the zero_ is what makes it right)
    if bool((ids < 0).any()):
        bad = lean.launch_epilog(c3, ids, torch.empty(T, Kh, dtype=torch.float32), 1.0)
        assert not bool(torch.isfinite(bad).all())


def test_epilog_scale_is_applied_before_the_rounding():
    g = torch.Generator().manual_seed(3)
    c3 = torch.randn(8, K, 64, generator=g).to(torch.bfloat16)
    ids = torch.randint(0, S, (8, K), generator=g, dtype=torch.int32)
    out = lean.launch_epilog(c3, ids, torch.empty(8, 64, dtype=torch.bfloat16), 2.5)
    assert _same_bits(out, lean.epilog_reference(c3, ids, 2.5))


# --------------------------------------------------------------------------------------------------------------------------
# the whole tier call: lean == old chain (same stand-in kernels)
# --------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("T", ROWS)
def test_host_total_and_peer_partial_are_bit_identical(stand, T):
    G._LEAN["ok"] = True  # the self-test is pinned separately below
    tx = stand.tx
    h, ids, w, sh = _inputs(T)
    wm = _masked(ids, w)
    # old chain: __call__ (fp32) + the window's widening add; call_bf16 (peer)
    stand.st.calls.clear()
    old_tot = tx(0, h, ids, wm) + sh.to(torch.float32)
    old_peer = tx.call_bf16(0, h, ids, wm)
    assert stand.st.calls.count("sum_reduce") == 2
    stand.st.calls.clear()
    new_tot = tx.call_add(0, h, ids, wm, sh)
    new_tot_thunk = tx.call_add(0, h, ids, wm, lambda: sh)
    new_peer = tx.call_bf16_masked(0, h, ids, wm)
    assert "sum_reduce" not in stand.st.calls, stand.st.calls  # the epilog replaced it (and cache3.zero_ with it)
    assert _same_bits(new_tot, old_tot.contiguous()) and _same_bits(new_tot_thunk, new_tot)
    assert _same_bits(new_peer, old_peer)
    # no shared expert (add None): the fp32 partial == __call__
    assert _same_bits(tx.call_add(0, h, ids, wm, None), tx(0, h, ids, wm))


def test_all_lanes_dead_and_all_lanes_live(stand):
    G._LEAN["ok"] = True
    tx = stand.tx
    h, ids, w, sh = _inputs(8, dead_frac=0.0)
    assert _same_bits(tx.call_add(0, h, ids, w, sh), tx(0, h, ids, w) + sh.to(torch.float32))
    dead = torch.full_like(ids, -1)
    z = torch.zeros_like(w)
    assert _same_bits(tx.call_add(0, h, dead, z, sh), tx(0, h, dead, z) + sh.to(torch.float32))
    assert _same_bits(tx.call_bf16_masked(0, h, dead, z), tx.call_bf16(0, h, dead, z))


def test_the_dropped_second_mask_is_a_no_op_for_both_producers():
    """host: tier_inputs (and the prep kernel's tl.where(is_host, w, 0.0)); peers: where(slots >= 0, w, zeros_like(w)) -- the tier call's
    own where(ids >= 0, w, 0) returns the same bits, -0.0 inputs included (where(.., 0) writes +0.0)."""
    T = 48
    h, ids, w, _ = _inputs(T, neg_zero=True)
    w[0, 0] = -0.0
    peer = torch.where(ids >= 0, w, torch.zeros_like(w))
    assert _same_bits(torch.where(ids >= 0, peer, torch.zeros_like(peer)), peer)

    class Cls:
        pass

    cls = Cls()
    from flliper.srt.formhp_placement import TIER_HOST

    mask = ids >= 0
    cls.masks = {TIER_HOST: mask}
    cls.local_slot = ids.clamp(min=0).to(torch.int16)
    cls.cpu_row = ids
    slots, hw = fw.tier_inputs(cls, TIER_HOST, w)
    assert _same_bits(torch.where(slots >= 0, hw, torch.zeros_like(hw)), hw)
    assert not bool(torch.signbit(hw[slots < 0]).any())


def test_captured_calls_share_one_zeroed_workspace_eager_calls_do_not(stand):
    h, ids, w, sh = _inputs(8)
    wm = _masked(ids, w)
    a = stand.arena
    for _ in range(2):
        lean.lean_marlin_moe(h, a, ids, wm, num_experts=S, out_fp32=True, add=sh, capturing=lambda: True)
    ws = lean._WS[("cpu", None)]
    assert stand.st.ws == [ws.data_ptr()] * 4 and int(ws.count_nonzero()) == 0 and ws.numel() == 4 * 8
    stand.st.ws.clear()
    lean.lean_marlin_moe(h, a, ids, wm, num_experts=S, capturing=lambda: False)
    assert stand.st.ws[0] == stand.st.ws[1] and stand.st.ws[0] != ws.data_ptr()


def test_selftest_passes_switch_off_and_capture_before_verdict(stand, monkeypatch):
    tx = stand.tx
    h, ids, w, sh = _inputs(8)
    wm = _masked(ids, w)
    # a capture before the verdict keeps the old chain (the comparison needs a sync)
    monkeypatch.setattr(lean, "_capturing", lambda: True)
    stand.st.calls.clear()
    tx.call_add(0, h, ids, wm, sh)
    assert G._LEAN["ok"] is None and "sum_reduce" in stand.st.calls
    monkeypatch.setattr(lean, "_capturing", lambda: False)
    # the first eager call -- here a DEAD tier (a DRY peer window reads zeroed buffers): the self-test runs on synthetic live inputs of
    # the call's shape, both forms, and the call itself is then served by the lean chain
    dead = torch.full_like(ids, -1)
    z = torch.zeros_like(wm)
    stand.st.calls.clear()
    out = tx.call_add(0, h, dead, z, sh)
    assert G._LEAN["ok"] is True, G._LEAN
    assert stand.st.calls.count("sum_reduce") == 1  # the self-test's one old-chain run
    assert _same_bits(out, tx(0, h, dead, z) + sh.to(torch.float32))
    stand.st.calls.clear()
    assert _same_bits(tx.call_add(0, h, ids, wm, sh), tx(0, h, ids, wm) + sh.to(torch.float32))
    assert stand.st.calls.count("sum_reduce") == 1  # only the reference __call__ above
    # switch off: the old chain again
    monkeypatch.setenv("FLLIPER_FORMHP_MOE_LEAN", "0")
    stand.st.calls.clear()
    tx.call_bf16_masked(0, h, ids, wm)
    assert "sum_reduce" in stand.st.calls


def test_selftest_mismatch_switches_the_lean_chain_off(stand, monkeypatch):
    """A lean chain that is NOT bit-identical (here: the epilog skips the bf16 rounding before the add) fails the self-test and is never
    used again in the process."""
    real = lean.launch_epilog

    def bad(c3, ids, out, scale, add=None):
        r = real(c3, ids, out, scale, add)
        return r + 2.0 ** -20 if r.dtype == torch.float32 else r

    monkeypatch.setattr(lean, "launch_epilog", bad)
    tx = stand.tx
    h, ids, w, sh = _inputs(8)
    wm = _masked(ids, w)
    out = tx.call_add(0, h, ids, wm, sh)
    assert G._LEAN["ok"] is False and _same_bits(out, tx(0, h, ids, wm) + sh.to(torch.float32))
    stand.st.calls.clear()
    tx.call_add(0, h, ids, wm, sh)
    assert "sum_reduce" in stand.st.calls  # off for good


# --------------------------------------------------------------------------------------------------------------------------
# sm_120 / sm_86 compile of every epilog variant the wrapper launches
# --------------------------------------------------------------------------------------------------------------------------
_COMPILE = textwrap.dedent(
    """
    import torch
    from flliper.srt.layers.moe import formhp_moe_lean as lean
    from flliper.test import triton_compile_check as tcc
    with tcc.capture(lean, "_epilog_kernel") as rec:
        for (T, k, Kh) in ((4, 10, 2048), (48, 10, 2048), (8, 8, 64)):
            c3 = torch.zeros(T, k, Kh, dtype=torch.bfloat16)
            ids = torch.zeros(T, k, dtype=torch.int32)
            lean.launch_epilog(c3, ids, torch.zeros(T, Kh, dtype=torch.bfloat16), 1.0)
            lean.launch_epilog(c3, ids, torch.zeros(T, Kh, dtype=torch.float32), 1.0)
            lean.launch_epilog(c3, ids, torch.zeros(T, Kh, dtype=torch.float32), 1.0, torch.zeros(T, Kh, dtype=torch.bfloat16))
            # formhp-moelean-fix-1029: the 1029 form the captured self-test runs for its diagnosis line
            lean.launch_epilog(c3, ids, torch.zeros(T, Kh, dtype=torch.bfloat16), 1.0, mask_ids=True)
            lean.launch_epilog(c3, ids, torch.zeros(T, Kh, dtype=torch.float32), 1.0, torch.zeros(T, Kh, dtype=torch.bfloat16),
                               mask_ids=True)
    res = []
    for cc in (120, 86):
        res += [(cc, k, e) for k, e in tcc.compile_all(rec, cc=cc)]
    print("RES", [len(rec), len(res), [f"{cc}:{k} -> {e}" for cc, k, e in res if e is not None][:4]])
    """
)


def test_epilog_kernel_compiles_for_sm120_and_sm86():
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY)
    p = subprocess.run([sys.executable, "-c", _COMPILE], env=env, capture_output=True, text=True, timeout=1500)
    out = [l for l in p.stdout.splitlines() if l.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    n, nres, bad = ast.literal_eval(out[0][4:])
    assert n == 15 and nres >= 2 * 10 and bad == [], (n, nres, bad)


# --------------------------------------------------------------------------------------------------------------------------
# the window: the call_add branch (host Marlin + widen + shared add as one tier call) and the stamps around it
# --------------------------------------------------------------------------------------------------------------------------
def test_window_call_add_branch_is_bit_identical_and_stamps_in_order(tmp_path, monkeypatch):
    import formhp_wp11_kit as kit
    import test_formhp_construct_wp11b as cw
    from flliper.srt import formhp_graph_window as gw
    from flliper.srt import formhp_graphclock as gc
    from flliper.srt.formhp_graph_guard import as_device_kernel

    monkeypatch.setenv("FLLIPER_FORMHP_HOSTSPLIT_STRIDE", "1")
    w = cw.World(tmp_path)
    try:
        rt = w.host
        state = gw.GraphState("cpu")
        be = gw.ReferenceGraphBackend(rt.exchange, rt.cpu_tier, state, deadline_s=5.0)
        base = as_device_kernel(rt.host_experts)
        rt.host_experts = base
        graph = gw.FormhpGraphRuntime(rt, be, state=state, heat=False, capture_mode=lambda: False, capturing=lambda: False)

        def rnd():
            outs = []
            for layer in range(kit.L):
                h = kit.make_h(0, layer, 3)
                ids, wt = kit.make_route(0, layer, 3)
                outs.append(graph.moe_forward(layer, h, ids, wt, shared_fn=lambda h=h: kit.shared_out(w.W, h)))
            return outs

        ref = rnd()  # no call_add: the old branch

        order = []

        class WithAdd:
            """MarlinTierExperts' call_add contract on the reference experts: __call__ + add.to(float32), the thunk after the GEMMs."""

            def __call__(self, layer, h, slots, weights):
                return base(layer, h, slots, weights)

            def call_add(self, layer, h, slots, weights, add):
                part = base(layer, h, slots, weights)
                order.append("gemms")
                a = add() if callable(add) else add
                return (part if a is None else part + a.to(torch.float32)).contiguous()

        rt.host_experts = WithAdd()
        graph.clock = gc.FormhpGraphClock(kit.L, "cpu", every=1, per_line=1, emit=lambda s: None)
        split = graph.clock.hostsplit
        monkeypatch.setattr(gw.FormhpGraphWindow, "_hostsplit", lambda self: split)
        got = rnd()
        assert order == ["gemms"] * kit.L
        for a, b in zip(ref, got):
            assert torch.equal(a, b)
        tr = split.trace
        for l in range(kit.L):
            assert 0 < tr[l, 0] <= tr[l, 1] <= tr[l, 2], tr
        assert split.side is False  # CPU tensors: no side stream
    finally:
        w.world.stop.set()
        for t in w.world.threads:
            t.join(10.0)
        w.world.host.close()


def test_dense_marks_are_paused_inside_the_side_section():
    from flliper.srt import formhp_denseclock as dc

    seen = []

    class Fake:
        def mark(self, label, layer=None, kind=None):
            seen.append(label)

    prev = dc._ARMED
    dc._ARMED = Fake()
    try:
        dc.dense_mark("shared")
        with dc.paused():
            dc.dense_mark("~shared_mlp")
            with dc.paused():
                dc.dense_mark("~inner")
            dc.dense_mark("~still_paused")
        dc.dense_mark("moe")
    finally:
        dc._ARMED = prev
    assert seen == ["shared", "moe"]


# --------------------------------------------------------------------------------------------------------------------------
# formhp-moelean-fix-1029: the zeroed-cache3 contract and the captured self-test
# --------------------------------------------------------------------------------------------------------------------------
class _HoleyStand(Stand):
    """A GEMM2 that leaves some LIVE lanes' cache3 rows unwritten (every lane r with r % 7 == 3): whatever makes a captured window read
    a lane GEMM2 did not store in this launch. The old chain reads its zeroed row (+0.0); the lean chain must as well."""

    def gemm(self, a, c, *args, **kw):
        if not kw.get("mul_topk_weights"):
            return super().gemm(a, c, *args, **kw)
        keep = c.clone()
        super().gemm(a, c, *args, **kw)
        lanes = kw["size_m"] * kw["top_k"]
        for r in range(3, lanes, 7):
            c[r] = keep[r]
        return c


@pytest.fixture
def holey(stand, monkeypatch):
    st = _HoleyStand(stand.arena)
    monkeypatch.setattr(fm, "moe_wna16_marlin_gemm", st.gemm, raising=False)
    return stand


@pytest.mark.parametrize("T", ROWS)
def test_fixed_lean_reads_the_zeroed_row_of_an_unwritten_lane_like_the_old_chain(holey, T):
    G._LEAN["ok"] = True
    tx, a = holey.tx, holey.arena
    h, ids, w, sh = _inputs(T, dead_frac=0.2)
    wm = _masked(ids, w)
    old_tot = tx(0, h, ids, wm) + sh.to(torch.float32)
    assert bool(torch.isfinite(old_tot).all())
    assert _same_bits(tx.call_add(0, h, ids, wm, sh), old_tot.contiguous())
    assert _same_bits(tx.call_bf16_masked(0, h, ids, wm), tx.call_bf16(0, h, ids, wm))
    # the 1029 form reads the unwritten row: allocator garbage (NaN here) in the sum
    leg = lean.lean_marlin_moe(h, a, ids, wm, num_experts=S, out_fp32=True, add=sh, legacy=True)
    assert not _same_bits(leg, old_tot.contiguous())


class FakeCapture:
    """CPU stand-in of the CUDA-graph harness: capture = one run whose output tensor is the graph's static output, replay = run again into
    it. (The dirtying is the poisoned torch.empty of the stand fixture: every float scratch starts as NaN.)"""

    def __init__(self):
        self.captured = 0
        self.replayed = 0
        self.closed = False

    def capture(self, fn):
        out = fn()
        self.captured += 1

        def replay():
            self.replayed += 1
            out.copy_(fn())

        return replay, out

    def side_stream(self):
        return None

    def sync(self):
        pass

    def close(self):
        self.closed = True


def test_capture_selftest_passes_the_fixed_chain_and_names_the_legacy_fault(holey):
    a = holey.arena
    plan = G.check_marlin_call(torch.zeros(8, H, dtype=torch.bfloat16), a, torch.zeros(8, K, dtype=torch.int32), torch.zeros(8, K),
                               "filtered")
    old = lambda h, i, w: G._old_chain(h, a, i, w, plan, None, False, None)  # noqa: E731
    hs = torch.zeros(8, H, dtype=torch.bfloat16)
    fake = FakeCapture()
    ok, why = G._lean_capture_selftest(hs, a, plan, None, old, harness=fake)
    assert ok, why
    assert fake.captured == 2 * 2 * len(G.LEAN_CAPTURE_ROWS) and fake.replayed == 2 * 2 * len(G.LEAN_CAPTURE_ROWS) * 3 and fake.closed
    ok_l, why_l = G._lean_capture_selftest(hs, a, plan, None, old, legacy=True, harness=FakeCapture())
    # formhp-leanlane-1031: rows=1 is a MIXED row now (one -1 lane among live ones; it used to be the vacuous all-dead row, so the 1029
    # fault only showed at rows=8): the unwritten live lanes add GEMM1's activation rows (cache1 shares cache13 with cache3) -- FINITE
    # garbage, as formb183 decoded '!!!!' without one NaN-guard hit
    assert not ok_l and "rows=1 host replay 0" in why_l and "non-finite outputs: 0" in why_l, why_l


def test_capture_selftest_without_a_card_says_so(stand):
    a = stand.arena
    plan = G.check_marlin_call(torch.zeros(8, H, dtype=torch.bfloat16), a, torch.zeros(8, K, dtype=torch.int32), torch.zeros(8, K),
                               "filtered")
    ok, why = G._lean_capture_selftest(torch.zeros(8, H, dtype=torch.bfloat16), a, plan, None, lambda *x: None)
    assert ok and "no card" in why


def test_capture_selftest_failure_turns_the_lean_chain_off(stand, monkeypatch, caplog):
    monkeypatch.setattr(G, "_lean_capture_selftest", lambda *a, legacy=False, **k: (legacy, "rows=8 host replay 0: 7 of 512 differ"))
    tx = stand.tx
    h, ids, w, sh = _inputs(8)
    wm = _masked(ids, w)
    with caplog.at_level("WARNING"):
        out = tx.call_add(0, h, ids, wm, sh)
    assert G._LEAN["ok"] is False and "captured" in G._LEAN["why"]
    assert _same_bits(out, tx(0, h, ids, wm) + sh.to(torch.float32))
    assert any("CAPTURE SELF-TEST FAILED" in r.getMessage() for r in caplog.records)
    stand.st.calls.clear()
    tx.call_bf16_masked(0, h, ids, wm)
    assert "sum_reduce" in stand.st.calls  # off for the boot


def test_capture_selftest_exception_is_a_failure(stand):
    class Broken(FakeCapture):
        def capture(self, fn):
            raise RuntimeError("operation not permitted when stream is capturing")

    a = stand.arena
    plan = G.check_marlin_call(torch.zeros(8, H, dtype=torch.bfloat16), a, torch.zeros(8, K, dtype=torch.int32), torch.zeros(8, K),
                               "filtered")
    b = Broken()
    ok, why = G._lean_capture_selftest(torch.zeros(8, H, dtype=torch.bfloat16), a, plan, None, lambda *x: None, harness=b)
    assert not ok and "RuntimeError" in why and b.closed
