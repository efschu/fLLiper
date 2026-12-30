# SPDX-License-Identifier: Apache-2.0
"""GGUF experts whose activation has a limit (DeepSeek-V4.1: config ``swiglu_limit`` 10): ``down(silu(min(gate x, c)) * clip(up x, -c, c))``. Against the exact product of ggml's own decoded rows in fp64, with inputs that go beyond
the limit on both sides. An expert computed without it is right until a value is beyond it and wrong in silence from there on: every test here says how far off that one is."""

from __future__ import annotations

import ctypes
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")
import numpy as np
import pytest
import torch

from flliper.srt.expfmt import entry
from flliper.srt.expfmt.kernel_impl import gguf_cpu as G
from flliper.srt.expfmt.registry import ExpertKind
from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as K
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

H, I, C = 512, 256, 10.0
IQ1, IQ2, Q4 = 19, 16, 12
#: (gate, up, down): UD-IQ1_S has the first three; the last one is a type ggml's vec_dot alone computes
MIXES = {"IQ1_S": (IQ1, IQ1, IQ1), "down IQ2_XXS": (IQ1, IQ1, IQ2), "IQ2_XXS": (IQ2, IQ2, IQ2), "Q4_K": (Q4, Q4, Q4)}


def rows(t, n_rows, n, d, seed):
    """Random blocks of type ``t`` whose scale is ``d``."""
    rng = np.random.default_rng(seed)
    if t == Q4:
        w = rng.integers(0, 256, (n_rows * n // 256, 144), dtype=np.uint8)
        w[:, 0:2] = np.frombuffer(np.float16(d / 40).tobytes(), np.uint8)
        w[:, 2:4] = np.frombuffer(np.float16(d / 40 * 7.5 * 31 / 32).tobytes(), np.uint8)              # (d and dmin: values on both sides of zero)
        w[:, 4:16] = rng.integers(100, 156, (len(w), 12), dtype=np.uint8)
    else:
        b = {IQ1: 50, IQ2: 66}[t]
        w = rng.integers(0, 256, (n_rows * n // 256, b), dtype=np.uint8)
        w[:, 0:2] = np.frombuffer(np.float16(d).tobytes(), np.uint8)
    return torch.from_numpy(w.reshape(n_rows, -1).copy())


def expert(mix, seed=0, d=None):
    """``d`` None: a scale at which a quarter to a third of gate x and up x lies beyond the limit on each side."""
    tg, tu, td = MIXES[mix]
    d = {IQ1: 0.05, IQ2: 0.012, Q4: 0.05}[tg] if d is None else d
    g, u, w = rows(tg, I, H, d, seed), rows(tu, I, H, d, seed + 1), rows(td, H, I, 0.01, seed + 2)
    return G.GgufCpuRows(torch.cat([g.reshape(-1), u.reshape(-1)]) if tg != tu else torch.cat([g, u]), w, tg, tu, td, H, I)


exact = G.exact_forward


def off(got, want):
    return float((got.double() - want).norm() / want.norm())


@pytest.fixture
def limit(monkeypatch):
    def to(c):
        monkeypatch.setattr(entry, "current_kind", lambda: ExpertKind(clamp=c))
        return entry.current_kind()
    yield to
    G.lib().fgguf_configure(0.0)
    monkeypatch.setattr(K, "_EXT_SET", None)


@pytest.mark.parametrize("arith", [G.ARITH_LLAMA, G.ARITH_A16], ids=["llama", "a16"])
@pytest.mark.parametrize("nt", [1, 5])
@pytest.mark.parametrize("mix", list(MIXES))
def test_an_expert_beyond_the_limit_is_the_models(limit, mix, nt, arith):
    e, x = expert(mix), torch.randn((nt, H), generator=torch.Generator().manual_seed(nt)) * 2.0
    want, a, b = exact(e, x, C)
    assert min(float(v.double().mean()) for v in (a > C, b > C, b < -C)) > 0.15                                  # (beyond it on every side that has one)
    G.configure(limit(C))
    assert off(G.expert_forward(e, x, arith), want) < 0.03
    G.configure(limit(0.0))
    without = G.expert_forward(e, x, arith)
    assert off(without, want) > 1.0 and off(without, exact(e, x, 0.0)[0]) < 0.03                                # (what it computed before)


def test_the_limit_leaves_alone_what_does_not_reach_it(limit):
    e, x = expert("IQ1_S", d=0.001), torch.randn((3, H), generator=torch.Generator().manual_seed(3))
    want, a, b = exact(e, x, C)
    assert float(a.abs().max()) < C and float(b.abs().max()) < C
    G.configure(limit(0.0))
    without = G.expert_forward(e, x)
    G.configure(limit(C))
    assert torch.equal(G.expert_forward(e, x), without) and off(without, want) < 0.03


def test_a_value_that_is_no_number_stays_one(limit):
    """min and max of a NaN and the limit are the limit, the wrong way round: an expert that broke would hand on a number. (By the fp32 path: ggml's own quantiser ends the process at one.)"""
    e, x = expert("IQ1_S"), torch.randn((2, H), generator=torch.Generator().manual_seed(4))
    x[1, 7] = float("nan")
    G.configure(limit(C))
    out = G.expert_forward(e, x, G.ARITH_A16)
    assert bool(torch.isfinite(out[0]).all()) and not bool(torch.isfinite(out[1]).any())


@pytest.mark.parametrize("mix", ["IQ1_S", "down IQ2_XXS", "IQ2_XXS"])
def test_the_pool_has_it_from_the_boots_expert_kind(limit, mix):
    """The way of a server: the tier's kernel is registered with the kind of the boot's experts, and the pool cuts the rows."""
    e, x = expert(mix), torch.randn((3, H), generator=torch.Generator().manual_seed(5)) * 2.0
    L, out = K.lib(), torch.zeros((3, H))
    cpus = sorted(os.sched_getaffinity(0))[:2]
    grp = L.formhp_group_create(1, (ctypes.c_int * 2)(0, len(cpus)), (ctypes.c_int * len(cpus))(*cpus))
    try:
        L.formhp_group_set_knobs(grp, 50, 1, K.KERNEL_EXT, 0, 3)
        it = (K.Item * 1)()
        it[0].gu, it[0].down, it[0].x, it[0].out = e.gu.data_ptr(), e.down.data_ptr(), x.data_ptr(), out.data_ptr()
        it[0].sg = it[0].su = it[0].sd = 1.0
        it[0].n_embd, it[0].n_ff, it[0].nt, it[0].pad = H, I, 3, e.fmt_word
        for c, right in ((C, True), (0.0, False), (C, True)):                                                       # (another boot's kind in the same process: registered anew)
            limit(c)
            assert K.register_ext_kernel("gguf-ggml") == K.KERNEL_EXT and G.lib().fgguf_limit() == c
            assert L.formhp_group_run(grp, it, 1) == 0
            assert (off(out, exact(e, x, C)[0]) < 0.03) == right
    finally:
        L.formhp_group_destroy(grp)


@pytest.fixture
def tier(monkeypatch):
    """The tier of a server that starts with the three mixtures of UD-IQ1_S."""
    from flliper.srt.expfmt.formats import gguf as fg
    from flliper.srt.layers.moe import formhp_cpu_tier as CT

    monkeypatch.setattr(CT, "_gguf_boot", lambda: True)
    monkeypatch.setitem(fg._BOOT, "types", {l: MIXES[m] for l, m in enumerate(("IQ1_S", "down IQ2_XXS", "IQ2_XXS"))})
    monkeypatch.setattr(K, "kernel_for_format", lambda: K.KERNEL_EXT)
    cpus = tuple(sorted(os.sched_getaffinity(0))[:2])
    with CT.CpuTier(ccds=[CT.Ccd(0, cpus, cpus)], threads_per_ccd=2, knobs={"kernel": K.KERNEL_EXT}) as t:
        yield CT, t


def test_the_start_check_goes_beyond_the_limit(limit, tier, monkeypatch):
    """RED before: the check held the pool against the same kernel, with inputs that never came near the limit. A kernel without it passed."""
    CT, t = tier
    limit(C)
    K.register_ext_kernel("gguf-ggml")
    ok, said = CT.arith_selftest(t, tokens=(1, 3))
    assert ok and "beyond the activation limit 10" in said, said
    L = G.lib()
    L.fgguf_configure(0.0)                                                 # .. the kernel that was never told
    ok, said = CT.arith_selftest(t, tokens=(1, 3))
    assert not ok and "computes an activation limit of 0, the boot's experts have 10" in said, said
    monkeypatch.setattr(L, "fgguf_limit", lambda: C)                       # .. and the one that says it does, and does not
    ok, said = CT.arith_selftest(t, tokens=(1, 3))
    assert not ok and "from the exact product" in said and "beyond the activation limit 10" in said, said
    monkeypatch.undo()


def test_a_model_without_a_limit_is_held_against_the_exact_product_too(limit, tier):
    CT, t = tier
    limit(0.0)
    K.register_ext_kernel("gguf-ggml")
    ok, said = CT.arith_selftest(t, tokens=(1, 3))
    assert ok and "of the exact product" in said and "limit" not in said, said


def test_another_kind_of_expert_is_refused_by_name(limit):
    from flliper.srt.expfmt.registry import ACT_CLAMPED_RELU2

    with pytest.raises(ValueError, match="gated SwiGLU"):
        G.configure(ExpertKind(shards=1, activation=ACT_CLAMPED_RELU2, clamp=16.0))


def test_the_kernel_says_that_it_computes_it():
    from flliper.srt.expfmt import registry as R
    from flliper.srt.expfmt.formats import gguf  # noqa: F401

    assert [k.limit for k in R._KERNELS if k.name == "ggml-cpu-vec-dot-q8"] == [True]


# ------------------------------------------------------------------------------------------------------------------------------------- the V100
def _v100(tmp_path, types, held, c, monkeypatch, act):
    """The V100's experts over the CPU stand-in of its ops (test_formhp_v100_formats_1107), the boot's kind as given."""
    import test_formhp_v100_formats_1107 as V

    monkeypatch.setattr(entry, "current_kind", lambda: ExpertKind(clamp=c))
    d, bank = V._mk_dir(tmp_path, types, 256, 256, 5, 2)
    sel = V.F.select_for_checkpoint(d, env={"FLLIPER_FORMHP_ACT_PRECISION": f"gguf={act}"})
    x = V.XG.V100ExpertsGguf(d, held, torch.device("cpu"), selection=sel, ops=V.GgmlOpsRef(), log=lambda s: None, prefill_slab_tokens=8)
    return x, V._mats(bank, 0, types, held[0])


def _sum(h, ids, w, mats, c):
    """sum_j w[t, j] * expert(h[t]) over the held ones, by the definition in fp64. -> (that, the largest gate x, the largest |up x|)."""
    out, g_, u_ = torch.zeros(h.shape, dtype=torch.float64), 0.0, 0.0
    for t in range(h.shape[0]):
        for j in range(ids.shape[1]):
            if int(ids[t, j]) in mats:
                wg, wu, wd = (m.double() for m in mats[int(ids[t, j])])
                a, b = wg @ h[t].double(), wu @ h[t].double()
                g_, u_ = max(g_, float(a.max())), max(u_, float(b.abs().max()))
                p, q = (a.clamp(max=c), b.clamp(-c, c)) if c > 0 else (a, b)
                out[t] += float(w[t, j]) * (wd @ (p * torch.sigmoid(p) * q))
    return out, g_, u_


@pytest.mark.parametrize("how", ["decode", "eager", "fp16"])
def test_the_v100_bounds_them_in_every_pass(tmp_path, monkeypatch, how):
    """The recorded round (every lane), the eager one (the lanes it holds) and the fp16 reference."""
    import gguf

    gen = torch.Generator().manual_seed(7)
    h, ids, w = (torch.randn((4, 256), generator=gen) * 4.0).bfloat16(), torch.tensor([[0, 1], [2, 3], [3, 0], [1, 4]]), torch.softmax(torch.randn((4, 2), generator=gen), 1)
    types, held = [(gguf.GGMLQuantizationType.Q4_K,) * 2 + (gguf.GGMLQuantizationType.Q6_K,)], {0: [0, 2, 3]}
    for c in (C, 0.0):
        x, mats = _v100(tmp_path, types, held, c, monkeypatch, "fp16" if how == "fp16" else "q8_1")
        want, g_, u_ = _sum(h.float(), ids, w, mats, C)
        assert x.LIMIT and x.limit == c and g_ > C and u_ > C, (g_, u_)
        got = x.decode_into(x.work_for(4), 0, h, ids, w) if how == "decode" else x.partial(0, h, ids, w)
        assert (off(got, want) < 0.02) == (c > 0), (c, off(got, want))
        assert off(got, _sum(h.float(), ids, w, mats, c)[0]) < 0.02


@pytest.mark.parametrize("how", ["decode", "eager", "fp16"])
def test_a_lane_of_an_expert_the_v100_does_not_hold_adds_nothing(tmp_path, monkeypatch, how):
    """The recorded round computes every lane, those of other cards' experts on slot 0. RED before where the torch chain adds them up: what lies there may decode to NaN, and NaN * 0 spoils the row."""
    import gguf

    gen = torch.Generator().manual_seed(9)
    h, ids, w = torch.randn((3, 256), generator=gen).bfloat16(), torch.tensor([[2, 1], [1, 4], [3, 2]]), torch.softmax(torch.randn((3, 2), generator=gen), 1)
    x, _mats = _v100(tmp_path, [(gguf.GGMLQuantizationType.Q4_K,) * 2 + (gguf.GGMLQuantizationType.Q6_K,)], {0: [0, 2, 3]}, C, monkeypatch, "fp16" if how == "fp16" else "q8_1")
    run = lambda: (x.decode_into(x.work_for(3), 0, h, ids, w) if how == "decode" else x.partial(0, h, ids, w)).clone()  # noqa: E731
    want = run()
    for bank in (x.w1[0], x.w3[0], x.w2[0]):
        bank[0].fill_(0xFF)                                                 # (expert 0's slot: nobody asks for him here)
    assert torch.equal(run(), want) and bool(torch.isfinite(want).all()) and float(want[1].abs().max()) == 0.0


def test_a_v100_form_without_the_limit_is_refused_by_name(tmp_path, monkeypatch):
    import test_formhp_v100_formats_1107 as V

    monkeypatch.setattr(entry, "current_kind", lambda: ExpertKind(clamp=C))
    monkeypatch.setattr(V.F, "format_from_checkpoint", lambda d: ("int4", "test"))
    monkeypatch.setattr(V.F, "geometry_from_checkpoint", lambda d: V.F.Geometry(256, 256, 5, 2, 1))
    monkeypatch.setattr(V.F, "kind_from_checkpoint", lambda d: V.F.KIND_SWIGLU)
    with pytest.raises(V.F.V100FormRefused, match="activation limit of 10"):
        V.F.select_for_checkpoint(str(tmp_path))


def test_the_v100s_own_kernel_bounds_them():
    """The recorded round's SwiGLU start (Triton, here by its interpreter): gate from above, up on both sides, a NaN stays one, and without a limit what it was."""
    from flliper.srt.layers.moe import formhp_v100_route as RT

    gen = torch.Generator().manual_seed(8)
    g, u = (torch.randn((6, 256), generator=gen) * 12).half(), (torch.randn((6, 256), generator=gen) * 12).half()
    g[1, 3] = float("nan")
    for c in (C, 0.0):
        got = RT.swiglu(g, None, 256, up=u, n_fixed=6, limit=c)
        a, b = (g.float().clamp(max=c), u.float().clamp(-c, c)) if c else (g.float(), u.float())
        want = torch.nn.functional.silu(a) * b
        ok = torch.isfinite(want)
        assert not bool(torch.isfinite(got[1, 3])) and float((got[ok].float() - want[ok]).abs().max()) < 2e-3 * float(want[ok].abs().max())


def test_the_v100s_start_looks_at_the_kernel_with_the_limit(monkeypatch):
    """It is a kernel of its own to Triton (two: gate and up as two inputs, or as one). RED before: the start looked at the one without the limit alone, and a card on which the other computes something else served it."""
    from flliper.srt.layers.moe import formhp_v100_route as RT

    gen, right = torch.Generator().manual_seed(10), RT.swiglu
    g, u = torch.randn((32, 64), generator=gen), torch.randn((32, 64), generator=gen)
    assert RT._swiglu_bounds(g, u, C) and not RT._swiglu_bounds(g * 0.1, u, C)                                  # (values that stay within the limit say nothing)
    for one, wrong in ((False, 0.0), (False, C + 1), (True, 0.0), (True, C + 1)):
        monkeypatch.setattr(RT, "swiglu", lambda gu, nv, i, up=None, limit=0.0, **k: right(gu, nv, i, up=up, limit=wrong if (up is None) == one else limit, **k))
        assert not RT._swiglu_bounds(g, u, C), (one, wrong)
    monkeypatch.setattr(RT, "swiglu", right)
    said, asked = [], []
    monkeypatch.setattr(RT, "_VERIFIED", {})
    monkeypatch.setattr(RT, "_swiglu_bounds", lambda a, b, c: asked.append(c) or False)
    why = RT.verify(torch.device("cpu"), said.append, C)
    assert asked == [C] and "activation limit 10" in why and "FALLBACK" in said[-1] and list(RT._VERIFIED) == ["cpu limit=10"]        # (a model without one has a check of its own)
