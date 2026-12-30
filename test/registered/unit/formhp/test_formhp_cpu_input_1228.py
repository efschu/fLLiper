# SPDX-License-Identifier: Apache-2.0
"""How the processor cuts EXL3 experts that lie in host RAM: what it does with the activations once and what once a piece.

The row kernel turns the activations into a form of its own at the head of every call (sign and scale, a Hadamard transform over 128 values, int16). One call was one block of 128 output rows: 18 blocks and 40
for an expert of DeepSeek-V4.1, 56 and 12 for one of the 422B, the input turned anew for each.

The world: experts of random bits in both kinds these models have, the real library, threads of the test's own cpus. What is right is measured, not assumed: the float64 result of the reference codec, and today's
kernel on one thread."""
from __future__ import annotations

import ctypes
import json
import os
import threading

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_expert_format as ef  # noqa: E402
from flliper.srt.expfmt import entry as EE  # noqa: E402
from flliper.srt.expfmt.formats import exl3 as FX  # noqa: E402
from flliper.srt.expfmt.kernel_impl import exl3_arena as XA  # noqa: E402
from flliper.srt.expfmt.kernel_impl import exl3_cpu as XC  # noqa: E402
from flliper.srt.expfmt.kernel_impl import exl3_rows as XR  # noqa: E402
from flliper.srt.expfmt.registry import ACT_CLAMPED_RELU2, ExpertKind  # noqa: E402
from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as K  # noqa: E402
from flliper.srt.layers.moe import formhp_cpu_tier as CT  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")
pytestmark = pytest.mark.skipif(not K.cpu_has_avx2(), reason="host without AVX2: the tier engine does not run here")

#: the two models' experts, smaller: (hidden, inter, bits, kind)
KINDS = {"gated": (640, 1152, 2.5, ExpertKind(clamp=10.0)), "one-matrix": (384, 896, 3, ExpertKind(shards=1, activation=ACT_CLAMPED_RELU2, clamp=16.0))}


def boot(tmp_path, monkeypatch, name):
    """A tiny EXL3 checkpoint as the process's boot format: the tier takes its kernel from there."""
    from safetensors.numpy import save_file

    h, i, bits, kind = KINDS[name]
    monkeypatch.setattr(EE, "current_kind", lambda: kind)
    rng, t = np.random.default_rng(3), {}
    for proj, (a, b) in (("gate", (h, i)), ("up", (h, i)), ("down", (i, h))):
        base = f"model.language_model.layers.0.mlp.experts.0.{proj}_proj"
        t[base + ".trellis"] = rng.integers(-32768, 32768, size=(a // 16, b // 16, int(16 * bits)), dtype=np.int64).astype(np.int16)
        t[base + ".suh"], t[base + ".svh"] = rng.standard_normal(a).astype(np.float16), (rng.standard_normal(b) * 0.02).astype(np.float16)
    save_file(t, str(tmp_path / "model-00001-of-00001.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {n: "model-00001-of-00001.safetensors" for n in t}}))
    (tmp_path / "config.json").write_text(json.dumps({"quantization_config": {"quant_method": "exl3", "bits": float(bits), "codebook": "mul1"}, "text_config": {
        "hidden_size": h, "moe_intermediate_size": i, "num_experts": 1, "num_experts_per_tok": 1, "num_hidden_layers": 1}}))
    K._reset_tier_kernel_for_tests()
    assert ef.activate_from_checkpoint(str(tmp_path)).name == "exl3" and K.tier_kernel() == K.KERNEL_EXT and XC.active_kernel() == "x3"


@pytest.fixture(params=sorted(KINDS))
def world(request, tmp_path, monkeypatch):
    boot(tmp_path, monkeypatch, request.param)
    h, i, bits, kind = KINDS[request.param]
    g = torch.Generator().manual_seed(29)
    experts = [XC.synthetic_rows(h, i, bits, bits, g, "mul1", kind.shards) for _ in range(6)]
    try:
        yield request.param, h, i, kind, experts, g
    finally:
        ef.set_current(None)
        FX.set_boot_checkpoint(None)
        K._reset_tier_kernel_for_tests()
        K.lib().formhp_set_ext_kernel(None, None, None, 0)
        K._EXT_SET = None


def pool(threads, ccds=1, **knobs):
    cpus = sorted(os.sched_getaffinity(0))
    each = max(1, min(threads, len(cpus)) // ccds)
    return CT.CpuTier(ccds=[CT.Ccd(c, tuple(cpus[c * each:(c + 1) * each]), tuple(cpus[c * each:(c + 1) * each])) for c in range(ccds)], knobs=dict(hugepages=0, **knobs))


def rows(nt, h, g, by=0.6):
    return (torch.randn(nt, h, generator=g) * by).to(torch.bfloat16).float()


def exact(e, x, kind):
    """The expert's result in float64, by the reference codec."""
    wg, wu, wd = XA.slot_weights(XR.block_from_rows(e.gu.reshape(1, -1), e.down.reshape(1, -1), int(e.n_embd), int(e.n_ff), e.k13, e.k2, "mul1"), 0)
    xd = x.double().numpy()
    return torch.from_numpy(XA.activation_f64(kind.shards)(None if wg is None else xd @ wg, xd @ wu) @ wd)


def off(y, ref):
    """How far a result is off, the worst row: |y - ref| / |ref|."""
    y, ref = y.double(), ref.double()
    return float(((y - ref).norm(dim=1) / ref.norm(dim=1).clamp_min(1e-30)).max())


def items(experts, nts, h, i):
    out = (K.Item * len(experts))()
    for it, e, nt in zip(out, experts, nts):
        it.gu, it.down, it.sg, it.su, it.sd = e.gu.data_ptr(), e.down.data_ptr(), 1.0, 1.0, 1.0
        it.n_embd, it.n_ff, it.nt, it.pad = h, i, nt, int(e.fmt_word)
    return out


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ large pieces first
def pieces(its, phase, threads):
    buf = (ctypes.c_int * (3 * 65536))()
    n = K.lib().formhp_steal_cut_falling(its, len(its), phase, threads, buf, 65536)
    assert n > 0
    return [tuple(buf[3 * j:3 * j + 3]) for j in range(n)]


@pytest.mark.parametrize("h,i", [(5120, 2304), (1536, 7168)], ids=["deepseek", "422b"])
@pytest.mark.parametrize("n,threads", [(1, 16), (2, 16), (6, 16), (48, 16), (48, 3), (1, 1)])
def test_the_pieces_cover_every_expert_once_and_fall_in_size(h, i, n, threads):
    its = (K.Item * n)()
    for k, it in enumerate(its):
        it.n_embd, it.n_ff, it.nt, it.pad = h, i, 1 + k % 7, 1 << 24
    was = K.lib().formhp_ext_row_align()
    K.lib().formhp_set_ext_row_align(128)
    try:
        for phase, all_rows in ((0, i), (1, h)):
            got = pieces(its, phase, threads)
            assert [p[0] for p in got] == sorted(p[0] for p in got)
            for k in range(n):
                by = [p[1:] for p in got if p[0] == k]
                assert by[0][0] == 0 and by[-1][1] == all_rows and all(a[1] == b[0] for a, b in zip(by, by[1:])), "whole, nothing twice"
                assert all(r0 % 128 == 0 and r1 % 128 == 0 for r0, r1 in by), "whole row blocks"
            left = sum(all_rows // 128 * ((it.nt + 3) // 4) for it in its)
            for k, r0, r1 in got:
                passes = (its[k].nt + 3) // 4
                cost = (r1 - r0) // 128 * passes
                assert cost <= max(passes, left / (2 * threads)), "no piece is more than its share of what is left"
                left -= cost
            blocks = n * all_rows // 128
            if n == 1 and threads == 16:
                assert len(got) >= 0.6 * blocks, "one expert, many threads: next to nothing changes"
            if n == 48:
                assert len(got) < 0.3 * blocks, "many experts: far fewer calls, so far fewer inputs turned"
    finally:
        K.lib().formhp_set_ext_row_align(was)


def test_the_results_are_the_same_bits(world):
    """The input is turned once a piece and not once a block, by the same arithmetic in the same order: nothing about a result may change."""
    _name, h, _i, _kind, experts, g = world
    calls = [(e, rows(nt, h, g)) for e, nt in zip(experts * 3, (1, 3, 6, 2, 7, 64, 1, 5, 33, 1, 1, 4, 9, 1, 2, 17, 1, 1))]
    want = [XC.expert_forward(e, x) for e, x in calls]
    for threads, ccds in ((1, 1), (3, 1), (4, 2)):
        with pool(threads, ccds) as tier:
            assert tier.knobs["falling"] == 1, "on without a word"
            runs = {}
            for falling in (1, 0, 1):
                tier.set_cuts(falling=falling, along=False)
                was = tier.steal_stats()
                for got, w in zip(tier.run(calls), want):
                    assert torch.equal(got.view(torch.int32), w.view(torch.int32))
                now = tier.steal_stats()
                runs[falling] = now["chunks_caller"] + now["chunks_workers"] - was["chunks_caller"] - was["chunks_workers"]
                assert now["protocol_errors"] == 0
            assert runs[1] < runs[0], (threads, runs)


def test_unequal_pools_share_no_row_block(world):
    """Two groups of cpus of unequal speed: their border was a row somewhere in a block, both computed it."""
    _name, h, _i, _kind, experts, g = world
    calls = [(e, rows(2, h, g)) for e in experts[:3]]
    want = [XC.expert_forward(e, x) for e, x in calls]
    with pool(4, 2) as tier:
        K.lib().formhp_group_set_capacity(tier.group_handle, (ctypes.c_double * 2)(1.0, 0.71))
        for falling in (1, 0):
            tier.set_cuts(falling=falling, along=False)
            for got, w in zip(tier.run(calls), want):
                assert torch.equal(got.view(torch.int32), w.view(torch.int32))


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ along the input
def test_a_decode_rounds_experts_are_cut_along_their_input_and_as_right_as_before(world):
    """One to six experts of a layer, one to eight rows each, any number of threads: as near to the exact result as today's kernel, and the two next to each other within the spread the kernel is allowed."""
    name, h, _i, kind, experts, g = world
    worst = 0.0
    for threads, ccds in ((1, 1), (2, 1), (3, 1), (4, 2)):
        with pool(threads, ccds) as tier:
            assert tier.knobs["along"] == 1, "on without a word"
            for nts in ((1,), (3,), (6,), (1, 1), (5, 7, 1), (2, 8, 4), (1, 3, 6, 1, 7, 2)):
                calls = [(e, rows(nt, h, g, by)) for e, nt, by in zip(experts, nts, (0.6, 3.0, 0.1, 0.6, 1.0, 9.0))]
                was = tier.steal_stats()
                got = tier.run(calls)
                now = tier.steal_stats()
                assert now["along_runs"] == was["along_runs"] + 1 and now["protocol_errors"] == 0
                for y, (e, x) in zip(got, calls):
                    old, ref = XC.expert_forward(e, x), exact(e, x, kind)
                    assert off(y, ref) <= 1.1 * off(old, ref) + 1e-6, (name, threads, nts)
                    worst = max(worst, off(y, old))
    assert 0.0 < worst <= XC.X3_SPREAD, worst


def by_hand(e, x, kind, h, i, wrong=""):
    """The four steps with the library's two functions, one after the other; ``wrong`` = what one piece does that it must not."""
    L, nt, two = XC.configure_x3(h, i, kind), int(x.shape[0]), kind.shards
    L.fexl3x_slice.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 2 + [ctypes.c_int] * 3 + [ctypes.c_void_p] * 2 + [ctypes.c_int]
    L.fexl3x_close.argtypes = [ctypes.c_int] * 2 + [ctypes.c_void_p, ctypes.c_int] + [ctypes.c_void_p] * 2 + [ctypes.c_int, ctypes.c_void_p] + [ctypes.c_int] * 2 + [ctypes.c_void_p, ctypes.c_float]
    ptrs = lambda a: (ctypes.c_void_p * a.shape[0])(*[a[t].ctypes.data for t in range(a.shape[0])])  # noqa: E731
    act = x.numpy()
    for stage in (0, 1):
        n_in, n_out, mats = ((h, i, two), (i, h, 1))[stage]
        t = XC.type_byte(e.k2 if stage else e.k13, "mul1", bool(stage))
        run, tiles = (e.down if stage else e.gu).data_ptr(), n_in // 16
        cuts = [0, 3, tiles // 2, tiles // 2 + 1, tiles - 5, tiles]                        # five pieces, borders inside a block of 128 inputs
        acc, sums = np.zeros((mats, len(cuts) - 1, nt, n_out), np.float32), np.zeros((mats, len(cuts) - 1, nt), np.float32)
        for m in range(mats):
            for p, (k0, k1) in enumerate(zip(cuts, cuts[1:])):
                to, frm, src = p, m, act
                if stage == 0 and m == 0 and p == 1:
                    if wrong == "left out":
                        continue
                    if wrong == "another stretch":
                        src = np.roll(act, -16, axis=1).copy()                                       # the next tile's input under this one's weights
                    if wrong == "another matrix" and mats == 2:
                        frm = 1
                assert L.fexl3x_slice(stage, frm, t, run, ptrs(src), nt, k0, k1, ptrs(acc[m, to]), sums[m, to].ctypes.data, 0) == 0
                if wrong == "twice" and stage == 0 and m == 0 and p == 1:
                    assert L.fexl3x_slice(stage, frm, t, run, ptrs(src), nt, k0, k1, ptrs(acc[m, to]), sums[m, to].ctypes.data, 1) == 0
        parts = (ctypes.c_void_p * (mats * nt * 8))()
        for m in range(mats):
            for q in range(nt):
                for p in range(len(cuts) - 1):
                    parts[(m * nt + q) * 8 + p] = acc[m, p, q].ctypes.data
        out, n = np.zeros((nt, n_out), np.float32), (ctypes.c_int * 2)(len(cuts) - 1, len(cuts) - 1)
        assert L.fexl3x_close(stage, t, run, nt, parts, n, 8, sums.sum(axis=1).copy().ctypes.data, 0, n_out // 128, ptrs(out), 1.0) == 0
        act = out
    return torch.from_numpy(act)


@pytest.mark.parametrize("nt", [1, 3, 6])
def test_a_piece_in_the_wrong_place_is_far_off(world, nt):
    """The bound tells a wrong sum from a rounded one: one of the first GEMM's five pieces left out, done twice, done with its neighbour's input or with the other matrix."""
    _name, h, i, kind, experts, g = world
    e, x = experts[0], rows(nt, h, g)
    old = XC.expert_forward(e, x)
    assert off(by_hand(e, x, kind, h, i), old) <= XC.X3_SPREAD
    for wrong in ("left out", "twice", "another stretch") + (("another matrix",) if kind.gated else ()):
        far = off(by_hand(e, x, kind, h, i, wrong), old)
        assert far > 300 * XC.X3_SPREAD, (wrong, far)


def test_every_unit_is_done_once_and_no_band_is_closed_too_early(monkeypatch):
    """The run's own order, with a kernel that counts instead of computing: every stretch of every expert's input once and by one thread, a band closed when all of them are in, the second GEMM behind the whole
    first one, everybody's sums in it and nobody else's."""
    L = K.lib()
    I32, VP, PP = ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)
    H, F, seen = 1024, 640, []
    floats = lambda p, n: np.ctypeslib.as_array(ctypes.cast(p, ctypes.POINTER(ctypes.c_float)), (n,))  # noqa: E731

    @ctypes.CFUNCTYPE(I32, I32, I32, I32, VP, PP, I32, I32, I32, PP, VP, I32)
    def cut(stage, mat, _type, run, act, nt, k0, k1, acc, sums, add):
        n_in, n_out = (F, H) if stage else (H, F)
        for t in range(nt):
            a, s = floats(acc[t], n_out), floats(sums, nt)
            here = float(floats(act[t], n_in)[k0 * 16:k1 * 16].sum())
            a[:] = (a if add else 0.0) + here
            s[t] = (s[t] if add else 0.0) + (k1 - k0)
        seen.append(("cut", int(run), stage, mat, k0, k1, threading.get_ident()))
        return 0

    @ctypes.CFUNCTYPE(I32, I32, I32, VP, I32, PP, ctypes.POINTER(I32), I32, VP, I32, I32, PP, ctypes.c_float)
    def close(stage, _type, run, nt, parts, n_parts, stride, sums, b0, b1, out, _scale):
        n_in, n_out, mats = ((H, F, 2), (F, H, 1))[stage]
        for t in range(nt):
            total = 0.0
            for m in range(mats):
                tiles = float(floats(sums, mats * nt)[m * nt + t])
                if tiles != n_in / 16:
                    seen.append(("EARLY", int(run), stage, m, tiles))
                total += sum(floats(parts[(m * nt + t) * stride + p], n_out)[b0 * 128] for p in range(n_parts[m]))
            floats(out[t], n_out)[b0 * 128:b1 * 128] = total / mats / n_in                     # the mean of the input: any lost or doubled stretch shows in the result
        seen.append(("close", int(run), stage, 0, b0, b1, threading.get_ident()))
        return 0

    rb = ctypes.CFUNCTYPE(ctypes.c_longlong, I32, ctypes.c_longlong)(lambda _t, n: n)
    never = ctypes.CFUNCTYPE(I32)(lambda: 1 / 0)
    cast = lambda f: ctypes.cast(f, VP)  # noqa: E731
    monkeypatch.setattr(K, "_EXT_SET", None)
    L.formhp_set_ext_kernel(cast(never), cast(never), cast(rb), 0)
    L.formhp_set_ext_row_align(128)
    L.formhp_set_ext_along(cast(cut), cast(close))
    cpus = sorted(os.sched_getaffinity(0))[:4]
    group = L.formhp_group_create(2, (I32 * 3)(0, len(cpus) // 2, len(cpus)), (I32 * len(cpus))(*cpus))
    L.formhp_group_set_knobs(group, 2000, 1, K.KERNEL_EXT, 0, 3)
    rng = np.random.default_rng(5)
    try:
        for n in (1, 1, 2, 5, 1, 3):
            nts = [int(rng.integers(1, 9)) for _ in range(n)]
            xs, outs = [np.float32(rng.integers(-3, 4, (nt, H))) for nt in nts], [np.full((nt, H), np.nan, np.float32) for nt in nts]
            its = (K.Item * n)()
            for k, it in enumerate(its):
                it.gu, it.down, it.x, it.out = 0x1000 * (k + 1), 0x1000 * (k + 1) + 8, xs[k].ctypes.data, outs[k].ctypes.data
                it.sg = it.su = it.sd = 1.0
                it.n_embd, it.n_ff, it.nt, it.pad = H, F, nts[k], 1 << 24
            seen.clear()
            assert L.formhp_group_run(group, its, n) == 0
            assert not [s for s in seen if s[0] == "EARLY"], seen[:4]
            for k in range(n):
                np.testing.assert_allclose(outs[k], np.repeat(xs[k].mean(axis=1, keepdims=True), H, axis=1), atol=1e-6)
                for stage, run, units, mats in ((0, 0x1000 * (k + 1), H // 16, 2), (1, 0x1000 * (k + 1) + 8, F // 16, 1)):
                    for m in range(mats):
                        mine = sorted(s[4:6] for s in seen if s[:4] == ("cut", run, stage, m))
                        assert mine[0][0] == 0 and mine[-1][1] == units and all(a[1] == b[0] for a, b in zip(mine, mine[1:]))
                    mine = sorted(s[4:6] for s in seen if s[:3] == ("close", run, stage))
                    assert mine[0][0] == 0 and mine[-1][1] == (H if stage else F) // 128 and all(a[1] == b[0] for a, b in zip(mine, mine[1:]))
                order = [s[:3] for s in seen if s[1] in (0x1000 * (k + 1), 0x1000 * (k + 1) + 8)]
                first = {s: min(j for j, o in enumerate(order) if (o[0], o[2]) == s) for s in (("cut", 1), ("close", 1), ("close", 0))}
                last = {s: max(j for j, o in enumerate(order) if (o[0], o[2]) == s) for s in (("cut", 0), ("close", 0), ("cut", 1))}
                assert last["cut", 0] < first["close", 0] and last["close", 0] < first["cut", 1] and last["cut", 1] < first["close", 1]
    finally:
        L.formhp_group_destroy(group)
        L.formhp_set_ext_kernel(None, None, None, 0)
        K._reset_tier_kernel_for_tests()


def test_a_thread_that_comes_late_takes_nothing_of_the_next_run(world):
    """Runs of every kind one after the other, the workers held up between them: every result as right as the first."""
    _name, h, _i, _kind, experts, g = world
    calls = [(e, rows(nt, h, g)) for e, nt in zip(experts, (1, 1, 2, 1, 3, 1))]
    want = [XC.expert_forward(e, x) for e, x in calls]
    rng = np.random.default_rng(11)
    L = K.lib()
    with pool(4, 2, spin_us=30) as tier:
        try:
            for r in range(240):
                L.formhp_steal_test_gap(int(rng.choice([0, 0, 20_000, 120_000])))
                L.formhp_pool_test_nap(int(rng.choice([0, 0, 50_000])))
                tier.set_cuts(falling=bool(rng.integers(2)), along=r % 3 != 0)
                pick = [int(k) for k in rng.permutation(6)[:int(rng.integers(1, 7))]]
                for y, k in zip(tier.run([calls[k] for k in pick]), pick):
                    assert off(y, want[k]) <= XC.X3_SPREAD, (r, pick, k)
        finally:
            L.formhp_steal_test_gap(0)
            L.formhp_pool_test_nap(0)
        assert tier.steal_stats()["protocol_errors"] == 0


def test_what_stays_in_row_blocks(world):
    """More than eight rows an expert, more than 64 experts, switched off: the way before, bit for bit."""
    _name, h, _i, _kind, experts, g = world
    with pool(3) as tier:
        for along, calls in ((True, [(experts[0], rows(9, h, g))]), (True, [(experts[k % 6], rows(1, h, g)) for k in range(65)]), (True, [(experts[0], rows(1, h, g)), (experts[1], rows(20, h, g))]),
                             (False, [(experts[0], rows(1, h, g))])):
            tier.set_cuts(along=along)
            was = tier.steal_stats()["along_runs"]
            for y, (e, x) in zip(tier.run(calls), calls):
                assert torch.equal(y.view(torch.int32), XC.expert_forward(e, x).view(torch.int32))
            assert tier.steal_stats()["along_runs"] == was


def test_a_layers_request_as_the_door_makes_it(world):
    """Rows, ids and weights of a round: the experts' union, each row's weighted sum, rows without an expert of the processor's written 0."""
    from flliper.srt.layers.moe import formhp_door_runtime as DR

    _name, h, i, _kind, experts, g = world
    ids = torch.tensor([[0, 3, -1], [-1, -1, -1], [3, 5, 1], [1, -1, 0], [2, 2, -1]], dtype=torch.int32)
    w = torch.rand(ids.shape, generator=g)
    x = rows(len(ids), h, g).to(torch.bfloat16)
    refs = (K.ExpertRef * 6)(*[K.ExpertRef(e.gu.data_ptr(), e.down.data_ptr(), 1.0, 1.0, 1.0, h, i, int(e.fmt_word)) for e in experts])
    out = torch.full((len(ids), h), float("nan"))
    c = DR.TierCall(seq=1, layer=0, n_rows=len(ids), x=x.data_ptr(), ids=ids.data_ptr(), w=w.data_ptr(), out=out.data_ptr(), geom=DR.Geom(len(ids), h, ids.shape[1], 1))
    want = torch.stack([sum((w[r, j] * XC.expert_forward(experts[k], x[r:r + 1].float())[0] for j, k in enumerate(ids[r].tolist()) if k >= 0), torch.zeros(h)) for r in range(len(ids))])
    with pool(3) as tier:
        assert K.lib().formhp_tier_run_refs(tier.group_handle, refs, 6, ctypes.byref(c), None) == 0
        assert tier.steal_stats()["along_runs"] == 1
    assert not out[1].any() and off(out[[0, 2, 3, 4]], want[[0, 2, 3, 4]]) <= XC.X3_SPREAD


def test_the_servers_own_check_at_its_start(world, monkeypatch):
    """It holds both ways to the single-thread kernel, the one of a decode round and the one an expert with many rows of a prompt takes: a fault in either ends the start."""
    with pool(3) as tier:
        ok, why = CT.arith_selftest(tier)
        assert ok and "at T=1/3/7 (cut along the input" in why and "bit-equal to the single-thread kernel at T=12 (row blocks)" in why, why
        tier.set_cuts(along=False)
        ok, why = CT.arith_selftest(tier)
        assert ok and "along" not in why and "bit-equal to the single-thread kernel at T=1/3/7/12" in why, why
        tier.set_cuts(along=True)
        true = XC.expert_forward
        for off_by, only, at in ((1.001, lambda nt: nt <= 8, "T=1 "), (1.0 + 2e-7, lambda nt: nt > 8, "T=12 ")):     # (row blocks: the same bits or none)
            monkeypatch.setattr(XC, "expert_forward", lambda e, x, f=off_by, o=only: true(e, x) * (f if o(int(x.shape[0])) else 1.0))
            ok, why = CT.arith_selftest(tier)
            assert not ok and "differs from the single-thread kernel" in why and at in why, why


def test_the_switches_reach_a_tier_that_runs(world, monkeypatch):
    _name, h, _i, _kind, experts, g = world
    with pool(2) as tier:
        for env, knob in ((CT.ENV_BIG, "falling"), (CT.ENV_ALONG, "along")):
            monkeypatch.setenv(env, "0")
            CT.on_switches({"FLLIPER_FORMHP_RAM_SHARE": "1"})
            assert tier.knobs[knob] == 1, "somebody else's switch"
            CT.on_switches({env: "0"})
            assert tier.knobs[knob] == 0
            x = rows(3, h, g)
            assert off(tier.run([(experts[0], x)])[0], XC.expert_forward(experts[0], x)) <= XC.X3_SPREAD
            monkeypatch.delenv(env)
            CT.on_switches({env: None})
            assert tier.knobs[knob] == 1
    CT.on_switches({CT.ENV_BIG: None})                                         # a tier that is gone is asked nothing
