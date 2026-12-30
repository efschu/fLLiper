# SPDX-License-Identifier: Apache-2.0
"""formhp-v100-launches-1107: the sort-based V100 expert forms (NVFP4 grouped, FP8 / MXFP4 TurboMind, int4 wna16, GGUF lanes) with the routing /
SwiGLU / combine kernels of formhp_v100_route ON (the Triton interpreter runs them on the CPU). Three things:

  1. the existing format tests (the CPU stand-ins of the sm_70 GEMMs against the fp32 reference) re-run through the route path -- imported from
     test_formhp_v100_formats_1107, so the same checks hold with the new kernels in the chain;
  2. A/B on identical inputs: route ON vs the previous torch chain (forced via _rt_mod = None), tolerance;
  3. the kernel STARTS per layer before / after (CPU proxy: one per non-view, non-allocation aten op -- a sort counts 3 -- plus one per Triton start
     plus one per sm_70 op stand-in); printed with -s, asserted as a bound. The card's real count is measured by tools/v100/v100_formats_gpu_test.py.
"""
from __future__ import annotations

import importlib.util
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest  # noqa: E402
import torch  # noqa: E402
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402

from flliper.srt.layers.moe import formhp_v100_experts as X  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_experts_gguf as XG  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_experts_int4 as XI  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_experts_tm as TM  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_forms as F  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_route as RT  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

pytest.importorskip("gguf")
_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_formhp_v100_formats_1107.py")
_spec = importlib.util.spec_from_file_location("fmt_tests_1107_for_route", _p)
FT = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = FT
_spec.loader.exec_module(FT)

CPU = torch.device("cpu")
QT = FT.QT

# 1 -- the format tests of the previous seat, now through the route kernels (the module-level names are collected by pytest)
test_gguf_experts_match_fp32_reference = FT.test_gguf_experts_match_fp32_reference
test_gguf_foreign_experts_add_exactly_zero_and_g2l = FT.test_gguf_foreign_experts_add_exactly_zero_and_g2l
test_int4_experts_match_fp32_reference_decode_and_dequant_paths = FT.test_int4_experts_match_fp32_reference_decode_and_dequant_paths
test_fp8_experts_match_reference_and_export_returns_the_shipped_values = FT.test_fp8_experts_match_reference_and_export_returns_the_shipped_values
test_mxfp4_experts_match_reference_and_export_returns_the_shipped_bytes = FT.test_mxfp4_experts_match_reference_and_export_returns_the_shipped_bytes
test_b3_the_decode_graph_body_never_takes_the_prefill_chain_at_any_bucket = FT.test_b3_the_decode_graph_body_never_takes_the_prefill_chain_at_any_bucket


# ======================================================================================================================================
# start counter (CPU proxy)
# ======================================================================================================================================
class StartCounter(TorchDispatchMode):
    """Counts the kernels a torch op sequence would start on a card: one per aten op that is not a view / an allocation; a sort counts 3 (radix
    passes); a Triton start (interpreter) and every call of a wrapped sm_70 op count 1 and suspend the counting inside."""

    ALLOC = ("empty", "empty_strided", "empty_like", "new_empty", "new_empty_strided", "resize_", "set_", "detach", "lift_fresh")

    def __init__(self):
        super().__init__()
        self.n = 0
        self.paused = 0
        self.log = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if not self.paused:
            name = func._schema.name.split("::")[1]
            is_view = any(r.alias_info is not None and not r.alias_info.is_write for r in func._schema.returns)
            if not is_view and name not in self.ALLOC:
                self.n += 3 if name.startswith("sort") else 1
                self.log.append(name)
        return func(*args, **(kwargs or {}))

    def start(self, k=1):
        self.n += k
        self.log.append("<start>")


def counting(monkeypatch, ops_obj, names):
    """Wrap the sm_70 op stand-ins ``names`` of ``ops_obj`` and the Triton interpreter's launch; returns the counter (use it as a context manager)."""
    from triton.runtime import interpreter as itp

    c = StartCounter()

    def wrap(fn):
        def inner(*a, **k):
            c.start()
            c.paused += 1
            try:
                return fn(*a, **k)
            finally:
                c.paused -= 1
        return inner

    for nm in names:
        monkeypatch.setattr(ops_obj, nm, wrap(getattr(ops_obj, nm)))
    orig = itp.GridExecutor.__call__

    def call(self, *a, **k):
        c.start()
        c.paused += 1
        try:
            return orig(self, *a, **k)
        finally:
            c.paused -= 1

    monkeypatch.setattr(itp.GridExecutor, "__call__", call)
    return c


def _hit_ids(T, K, E, gen, held):
    """Per row K distinct experts, the first one always a held expert (so every row has a live lane and the comparison is not 0 == 0)."""
    rows = []
    for t in range(T):
        p = torch.randperm(E, generator=gen).tolist()
        e = held[t % len(held)]
        p.remove(e)
        rows.append([e] + p[:K - 1])
    return torch.tensor(rows, dtype=torch.int32)


def run_pair(make, monkeypatch, T, K, H, seed=3, ops_names=()):
    """-> (out_route, starts_route, out_chain, starts_chain) for one decode_into of T rows on the SAME experts object."""
    gen = torch.Generator().manual_seed(seed)
    h = (torch.randn(T, H, generator=gen) * 0.5).bfloat16()
    E = 8
    ids = _hit_ids(T, K, E, gen, [1, 2, 5, 7])
    wts = torch.softmax(torch.randn(T, K, generator=gen), 1)
    res = []
    for env in ("1", "0"):
        x = make()
        assert getattr(x, "_rt_mod", None) is not None, "the route is armed (verified, scratch allocated) at the end of __init__"
        if env == "0":
            x._rt_mod = None                                  # the previous torch chain, forced (the automatic fallback's path) for the A/B
        wk = x.work_for(T)
        if getattr(x, "_route_mod", None) is not None and x._route_mod() is not None and hasattr(x, "_route_work"):
            x._route_work()                                   # the scratch is allocated once, in the eager warm-up, never inside the graph
        c = counting(monkeypatch, x.ops, ops_names)
        with c:
            out = x.decode_into(wk, 0, h, ids, wts).clone()
        res += [out, c.n - c.log.count("clone")]            # the clone is the harness copying the result out, not a kernel of the layer
        monkeypatch.undo()
        monkeypatch.setenv("TRITON_INTERPRET", "1")
    return res[0], res[1], res[2], res[3]


# ======================================================================================================================================
# 2 + 3  A/B and starts per layer, per form
# ======================================================================================================================================
def _report(name, T, new, old):
    print(f"STARTS {name} T={T}: route {new}  previous chain {old}")


@pytest.mark.parametrize("T", [1, 6, 16])
def test_gguf_static_route_vs_chain(tmp_path, monkeypatch, T):
    H, I, E, K = 256, 256, 8, 2
    types = [(QT.Q4_K, QT.Q4_K, QT.Q6_K)]
    held = {0: [1, 3, 4, 6]}

    def make():
        return FT._gguf_experts(tmp_path, types, H, I, E, K, held, fused=True)[0]

    out_r, n_r, out_c, n_c = run_pair(make, monkeypatch, T, K, H, ops_names=("moe",))
    assert FT.rel(out_r, out_c) < 1e-3 and float(out_r.abs().sum()) > 0
    _report("gguf", T, n_r, n_c)
    assert n_r <= 8 and n_r < n_c / 2, (n_r, n_c)         # lanes + cast + 3 ggml ops + swiglu + combine


@pytest.mark.parametrize("T", [1, 6, 16])
def test_int4_route_vs_chain(tmp_path, monkeypatch, T):
    H, I, E, K, G = 128, 64, 8, 2, 32
    gen = torch.Generator().manual_seed(7)
    d = str(tmp_path / "ck")
    FT._int4_checkpoint(d, H, I, E, K, 1, G, False, gen)
    sel = F.select_for_checkpoint(d)
    held = {0: [1, 2, 5, 7]}

    def make():
        return XI.V100ExpertsInt4(d, held, CPU, selection=sel, ops=FT.Wna16RefOps(), log=lambda s: None, prefill_slab_tokens=128, spare=1)

    out_r, n_r, out_c, n_c = run_pair(make, monkeypatch, T, K, H, ops_names=("gemm",))
    assert FT.rel(out_r, out_c) < 1e-3 and float(out_r.abs().sum()) > 0
    _report("int4", T, n_r, n_c)
    assert n_r <= 8 and n_r < n_c / 2, (n_r, n_c)


@pytest.mark.parametrize("form,names", [("block", "weight_scale_inv")])
@pytest.mark.parametrize("T", [1, 6, 16])
def test_fp8_turbomind_route_vs_chain(tmp_path, monkeypatch, T, form, names):
    H, I, E, K = 256, 256, 8, 2
    gen = torch.Generator().manual_seed(31)
    d = str(tmp_path / "ck")
    FT._fp8_checkpoint(d, H, I, E, K, 1, form, gen, names)
    sel = F.select_for_checkpoint(d)
    held = {0: [1, 2, 5, 7]}

    def make():
        return TM.V100ExpertsTm(d, held, CPU, selection=sel, ops=FT.TmOpsRef(), log=lambda s: None, spare=1, prefill_slab_tokens=8)

    out_r, n_r, out_c, n_c = run_pair(make, monkeypatch, T, K, H, ops_names=("stage",))
    assert FT.rel(out_r, out_c) < 1e-3 and float(out_r.abs().sum()) > 0
    _report("fp8/mxfp4 turbomind", T, n_r, n_c)
    assert n_r <= 8 and n_r < n_c / 3, (n_r, n_c)         # route + gather + zeros + stage + swiglu + zeros + stage + combine


class DenseStageOps:
    """The 1Cat NVFP4 dense stage on dense fp32 'weights' (the CPU stand-in of nvfp4_moe_dense_stage_sm70_out: out[a:b] = x[a:b] @ W[e])."""

    def __init__(self, W13, W2):
        self.W = {(2 * 0 + 0): W13}
        self.W13, self.W2 = W13, W2

    def nvfp4_moe_dense_stage_sm70_out(self, out, x, offs, dense_ids, pw, ps, c, k, n, group):
        W = pw
        for e in range(c):
            a, b = int(offs[e]), int(offs[e + 1])
            if b > a:
                out[a:b] = (x[a:b].float() @ W[e]).half()


def _grouped(H, I, E, K, held, gen):
    """A V100ExpertsGrouped without a card: only what _moe touches, dense fp32 stand-in weights."""
    x = object.__new__(X.V100ExpertsGrouped)
    c = len(held)
    W13 = torch.randn(c, H, 2 * I, generator=gen) * 0.05
    W2 = torch.randn(c, I, H, generator=gen) * 0.05
    x.ops = DenseStageOps(W13, W2)
    x.dev, x.H, x.I, x.E, x.K = CPU, H, I, E, K
    x.layers, x.li, x.cap = [0], {0: 0}, {0: c}
    x.ptrs = {0: ((W13, None), (W2, None))}
    x.dense_ids = torch.arange(c, dtype=torch.int32)
    x.ar64 = torch.arange(c + 1, dtype=torch.int64)
    g2l = torch.full((1, E), -1, dtype=torch.int32)
    g2l[0, torch.tensor(held)] = torch.arange(c, dtype=torch.int32)
    x.g2l = g2l
    x.work = {}
    x._expand_layer = lambda L: None
    x.work_for = lambda T: type("W", (), {"T": T, "out": torch.zeros(T, H)})()
    return x, W13, W2


@pytest.mark.parametrize("T", [1, 6, 16, 48, 100])   # 100 x top-3 = 300 lanes: more than 64 x K (the scratch of the decode buckets), still <= 1024
def test_nvfp4_grouped_route_vs_chain_and_reference(monkeypatch, T):
    H, I, E, K = 64, 32, 8, 3
    held = [1, 2, 5, 7]
    gen = torch.Generator().manual_seed(5)
    h = (torch.randn(T, H, generator=gen) * 0.5).bfloat16()
    ids = _hit_ids(T, K, E, gen, held)
    wts = torch.softmax(torch.randn(T, K, generator=gen), 1)
    outs = []
    for env in ("1", "0"):
        x, W13, W2 = _grouped(H, I, E, K, held, torch.Generator().manual_seed(9))
        X.V100ExpertsGrouped._route_mod(x)
        if env == "0":
            x._rt_mod = None
        wk = x.work_for(T)
        if X.V100ExpertsGrouped._route_mod(x) is not None:
            X.V100ExpertsGrouped._route_work(x)
        c = counting(monkeypatch, x.ops, ("nvfp4_moe_dense_stage_sm70_out",))
        with c:
            out = X.V100ExpertsGrouped.decode_into(x, wk, 0, h, ids, wts).clone()
        outs.append((out, c.n - c.log.count("clone")))
        monkeypatch.undo()
        monkeypatch.setenv("TRITON_INTERPRET", "1")
    (o_r, n_r), (o_c, n_c) = outs
    assert FT.rel(o_r, o_c) < 1e-3 and float(o_r.abs().sum()) > 0
    mats = {e: (W13[l][:, :I].t(), W13[l][:, I:].t(), W2[l].t()) for l, e in enumerate(held)}
    ref = FT.ref_moe(h.float(), ids, wts, set(held), mats, H)
    assert FT.rel(o_r, ref) < 5e-3
    _report("nvfp4 grouped (expand excluded)", T, n_r, n_c)
    assert n_r <= 6 and n_r < n_c / 2, (n_r, n_c)         # route + gather + stage + swiglu + stage + combine


def test_more_than_the_route_lanes_takes_the_chain_and_says_so_once():
    """No off switch: the torch chain is only the automatic fallback -- a prefill slab (more than ROUTE_MAX_LANES lanes: 4096 = a full 256-row decode bucket of top-16, formhp-v100bs32-1109;
    1024 before) -- and it is NAMED, once per form."""
    x, W13, W2 = _grouped(64, 32, 8, 3, [1, 2, 5, 7], torch.Generator().manual_seed(1))
    lines = []
    x.log = lines.append
    gen = torch.Generator().manual_seed(2)
    S = RT.ROUTE_MAX_LANES // 3 + 100                                  # x 3 lanes > ROUTE_MAX_LANES
    h = (torch.randn(S, 64, generator=gen) * 0.5).bfloat16()
    ids = _hit_ids(S, 3, 8, gen, [1, 2, 5, 7])
    w = torch.softmax(torch.randn(S, 3, generator=gen), 1)
    out = torch.zeros(S, 64)
    X.V100ExpertsGrouped._moe(x, 0, h, ids, w, out)
    X.V100ExpertsGrouped._moe(x, 0, h, ids, w, out)
    said = [s for s in lines if s.startswith(RT.MARK + f" torch chain for a call of {3 * S} lanes")]
    assert len(said) == 1 and float(out.abs().sum()) > 0


def test_launch_starts_report_the_route_counts(monkeypatch):
    x, _, _ = _grouped(64, 32, 8, 3, [1, 2], torch.Generator().manual_seed(1))
    assert X.V100ExpertsGrouped.launch_starts(x, 6) is None             # not armed yet: launch_starts only READS, it never verifies / compiles
    assert X.V100ExpertsGrouped._route_mod(x) is not None               # (armed at the end of __init__ in production)
    assert X.V100ExpertsGrouped.launch_starts(x, 6) == 8
    assert X.V100ExpertsGrouped.launch_starts(x, 5000) is None          # a prefill slab keeps the torch chain


# ======================================================================================================================================
# the load-time check and its named fallback
# ======================================================================================================================================
def test_verify_passes_on_the_real_kernels_and_is_cached(monkeypatch):
    RT._VERIFIED.clear()
    lines = []
    assert RT.verify(CPU, lines.append) is None
    assert len(lines) == 1 and lines[0].startswith(RT.MARK + " check on cpu: ok")
    assert RT.verify(CPU, lines.append) is None and len(lines) == 1          # cached per device: checked (and said) once


@pytest.mark.parametrize("what,why", [("swiglu", "swiglu differs"), ("combine_sorted", "combine_sorted differs"), ("route_sort", "route_sort")])
def test_verify_catches_a_wrong_kernel_and_the_form_falls_back_to_the_chain(monkeypatch, what, why):
    real = getattr(RT, what)

    def bad(*a, **k):
        r = real(*a, **k)
        if what == "route_sort":
            r[2][1:] += 1                                              # offsets off by one
        else:
            r.mul_(1.5)
        return r

    monkeypatch.setattr(RT, what, bad)
    RT._VERIFIED.clear()
    x, _, _ = _grouped(64, 32, 8, 3, [1, 2], torch.Generator().manual_seed(1))
    lines = []
    x.log = lines.append
    assert X.V100ExpertsGrouped._route_mod(x) is None
    assert any(s.startswith(RT.MARK + " FALLBACK to the torch chain") and why in s for s in lines), lines
    monkeypatch.undo()
    RT._VERIFIED.clear()


def test_verify_turns_an_exception_into_a_reason(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("PTX: tl.sort is not supported on sm_70")

    monkeypatch.setattr(RT, "route_sort", boom)
    RT._VERIFIED.clear()
    assert "tl.sort is not supported" in RT.verify(CPU)
    monkeypatch.undo()
    RT._VERIFIED.clear()


def test_a1_a_slab_between_64k_and_1024_lanes_runs_in_the_grouped_form_with_small_top_k():
    """RouteWork is sized for fits() (1024 lanes), not for 64 * K: K=3, S=100 -> R=300 > pow2(192)=256 used to raise ValueError in route_sort."""
    x, W13, W2 = _grouped(64, 32, 8, 3, [1, 2, 5, 7], torch.Generator().manual_seed(1))
    gen = torch.Generator().manual_seed(2)
    S = 100
    h = (torch.randn(S, 64, generator=gen) * 0.5).bfloat16()
    ids = _hit_ids(S, 3, 8, gen, [1, 2, 5, 7])
    w = torch.softmax(torch.randn(S, 3, generator=gen), 1)
    assert RT.fits(300, 4) and x.K == 3
    out_r = torch.zeros(S, 64)
    X.V100ExpertsGrouped._moe(x, 0, h, ids, w, out_r)                    # the route kernels: no exception
    assert X.V100ExpertsGrouped._route_work(x).skey.numel() >= 1024
    x._rt_mod = None
    out_c = torch.zeros(S, 64)
    X.V100ExpertsGrouped._moe(x, 0, h, ids, w, out_c)                    # the previous chain
    assert FT.rel(out_r, out_c) < 1e-3 and float(out_r.abs().sum()) > 0


def test_a1_every_form_sizes_its_scratch_for_the_route_limit():
    import inspect
    for cls in (X.V100ExpertsGrouped, TM.V100ExpertsTm, XI.V100ExpertsInt4):
        assert "max(DECODE_WORK_MAX_TOKENS * self.K, self._route_mod().ROUTE_MAX_LANES)" in inspect.getsource(cls._route_work), cls.__name__


def test_a1_tm_slab_between_64k_and_1024_lanes_runs(tmp_path, monkeypatch):
    """TM form, top-2: S=70 -> 140 lanes > 64 x K = 128 (the decode scratch) but <= 1024: _moe (the prefill / slab entry) must run the route kernels."""
    H, I, E, K = 256, 256, 8, 2
    gen = torch.Generator().manual_seed(31)
    d = str(tmp_path / "ck")
    FT._fp8_checkpoint(d, H, I, E, K, 1, "block", gen, "weight_scale_inv")
    sel = F.select_for_checkpoint(d)
    x = TM.V100ExpertsTm(d, {0: [1, 2, 5, 7]}, CPU, selection=sel, ops=FT.TmOpsRef(), log=lambda s: None, spare=1, prefill_slab_tokens=8)
    assert x._rt_mod is not None
    S = 70
    h = (torch.randn(S, H, generator=gen) * 0.5).bfloat16()
    ids = _hit_ids(S, K, E, gen, [1, 2, 5, 7])
    w = torch.softmax(torch.randn(S, K, generator=gen), 1)
    out_r = torch.zeros(S, H)
    x._moe(0, h, ids, w, out_r)
    x._rt_mod = None
    out_c = torch.zeros(S, H)
    x._moe(0, h, ids, w, out_c)
    assert FT.rel(out_r, out_c) < 1e-3 and float(out_r.abs().sum()) > 0
