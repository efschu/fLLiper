# SPDX-License-Identifier: Apache-2.0
"""v100-1223 (FORMHP-WINDOW-ONE): the experts of a decode window on a 3080 or the 5090 in one kernel start (jit_kernel/csrc/moe/experts_window_w4a16.cuh).

The kernel's own source runs on the CPU (cuda_block_sim, pd-v100's bench; grid_together: several blocks on the card at once, in whatever order the dice say, with room for all of them or for two)
against the exact pass in FP64 over experts packed by the tree's own functions: NVFP4 with SwiGLU (Qwen) and MXFP4 with the clamped relu2 (Mistral). Planted faults have to show."""
from __future__ import annotations

import os
import shutil
import subprocess

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

import types

import flliper.jit_kernel as jk
from flliper.jit_kernel import experts_window_w4a16 as K
from flliper.srt.expfmt.registry import ExpertKind
from flliper.srt.layers.moe import formhp_window_one as W
from flliper.srt.layers.quantization import nvfp4_expert_layouts as L
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=200, suite="base-a-test-cpu")
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(os.path.abspath(jk.__file__)), "csrc", "moe")
has_gxx = pytest.mark.skipif(shutil.which("g++") is None, reason="no g++")

LUT = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float64)
CLAMP = 16.0
#: K, I, gated, E8M0
QWEN, MISTRAL = (2560, 640, 1, 0), (768, 4096, 0, 1)
SMALL_Q, SMALL_M = (384, 256, 1, 0), (256, 640, 0, 1)


# ------------------------------------------------------------------------------------------------------------------------------------------------- experts
def matrices(e, n, k, e8m0, gen):
    """(codes, scales, factor as the arena holds them, the dense matrices in FP64) of ``e`` random matrices [n, k], packed by the tree's own functions."""
    codes = torch.randint(0, 16, (e, n, k), dtype=torch.uint8, generator=gen)
    w = L.weight_native_to_marlin(codes[..., 0::2] | codes[..., 1::2] << 4)
    if e8m0:
        from flliper.srt.layers.quantization.marlin_utils import marlin_permute_scales
        from flliper.srt.layers.quantization.marlin_utils_fp4 import mxfp4_marlin_process_scales

        b = torch.randint(114, 125, (e, n, k // 32), dtype=torch.uint8, generator=gen)
        bf = b.view(torch.float8_e8m0fnu).to(torch.bfloat16)
        s = torch.stack([mxfp4_marlin_process_scales(marlin_permute_scales(x.t().contiguous(), k, n, 32), input_dtype=torch.bfloat16) for x in bf])
        return w, s.view(torch.uint8), None, LUT[codes.long()] * (2.0 ** (b.double() - 127)).repeat_interleave(32, -1)
    v = (2.0 ** (torch.rand((e, n, k // 16), generator=gen) * 6 + 2.4)).to(torch.float8_e4m3fn)
    g = L.global_scale_f32_to_marlin(1e-3 * (1 + torch.rand(e, generator=gen)))
    dense = LUT[codes.long()] * v.to(torch.float32).double().repeat_interleave(16, -1) * L.global_scale_marlin_to_f32(g).double()[:, None, None]
    return w, L.scales_rowmajor_to_marlin(v).view(torch.uint8), g, dense


class Experts:
    def __init__(self, geo, n, seed=3):
        self.geo, self.n = geo, n
        k, i, gated, e8m0 = geo
        gen = torch.Generator().manual_seed(seed)
        self.w1, self.s1, self.g1, self.d1 = matrices(n, i * (1 + gated), k, e8m0, gen)
        self.w2, self.s2, self.g2, self.d2 = matrices(n, k, i, e8m0, gen)

    def exact(self, x, ids, weight):
        """(the pass, the sum of its terms' magnitudes) in FP64."""
        k, i, gated, _ = self.geo
        out, mag = torch.zeros(x.shape, dtype=torch.float64), torch.zeros(x.shape, dtype=torch.float64)
        for r, j in torch.nonzero(ids >= 0).tolist():
            e = int(ids[r, j])
            y = self.d1[e] @ x[r].double()
            h = torch.nn.functional.silu(y[:i]) * y[i:] if gated else torch.relu(CLAMP * torch.tanh(y / CLAMP)) ** 2
            out[r] += float(weight[r, j]) * (self.d2[e] @ h)
            mag[r] += abs(float(weight[r, j])) * (self.d2[e].abs() @ h.abs())
        return out, mag


def call(experts, rows, topk, share, seed, *, crowd=None, masked=False):
    """(x, ids, weight): every place of a row is here with probability ``share``; ``crowd``: this expert is asked for by every row; ``masked``: the last rows ask for nobody."""
    gen = torch.Generator().manual_seed(seed)
    ids = torch.full((rows, topk), -1, dtype=torch.int32)
    for r in range(rows):
        pick = torch.randperm(experts.n, generator=gen)[:topk].to(torch.int32)
        n = pick.numel()
        ids[r, :n] = torch.where(torch.rand(n, generator=gen) < share, pick, torch.full((n,), -1, dtype=torch.int32))
        if crowd is not None and not (ids[r] == crowd).any():
            ids[r, r % topk] = crowd
    if masked:
        ids[rows - rows // 3:] = -1
    x = torch.randn((rows, experts.geo[0]), generator=gen).to(torch.bfloat16)
    return x, ids, torch.where(ids >= 0, torch.softmax(torch.randn((rows, topk), generator=gen), 1), torch.zeros(()))


# ------------------------------------------------------------------------------------------------------------------------------------------------- the bench
def build(directory, geo, *extra):
    exe = str(directory / ("sim_" + "_".join(str(v) for v in geo) + "".join(extra).replace("-D", "_").replace("=", "")))
    if not os.path.exists(exe):
        flags = [f"-DWEX_{n}={v}" for n, v in zip(("K", "I", "GATED", "E8M0"), geo)]
        subprocess.run(["g++", "-std=c++20", "-O2", "-fno-strict-aliasing", "-w", "-I", SRC, *flags, *extra, "-o", exe, os.path.join(HERE, "cuda_block_sim", "window_experts_sim.cpp")], check=True,
                       timeout=300)
    return exe


@pytest.fixture(scope="module")
def sims(tmp_path_factory):
    d = tmp_path_factory.mktemp("window")
    return lambda geo, *extra: build(d, geo, *extra)


def write(d, **arrays):
    os.makedirs(d, exist_ok=True)
    for n, t in arrays.items():
        if t is not None:
            t.detach().contiguous().view(torch.uint8).numpy().tofile(os.path.join(d, n))


def read(d, name, dtype):
    return torch.from_numpy(np.fromfile(os.path.join(d, name), dtype=np.uint8)).view(dtype)


def run(exe, d, experts, calls, *, blocks, resident=0, seed=0, words=None, patience=60):
    """The outputs of ``calls`` one after the other on the same counters, and the counters."""
    topk = int(calls[0][1].shape[1])
    if words is None:
        words = torch.zeros(3 + 64 * 16, dtype=torch.int64)
    write(d, w1=experts.w1, w2=experts.w2, s1=experts.s1, s2=experts.s2, g1=experts.g1, g2=experts.g2, words=words, scale=torch.tensor([CLAMP], dtype=torch.float64),
          meta=torch.tensor([len(calls), topk, experts.n] + [int(x.shape[0]) for x, _, _ in calls], dtype=torch.int64),
          **{f"{n}{c}": t for c, one in enumerate(calls) for n, t in zip(("x", "ids", "weight"), one)})
    r = subprocess.run([exe, str(d), str(blocks), str(resident), str(seed)], capture_output=True, text=True, timeout=900, env={**os.environ, "SIM_PATIENCE": str(patience)})
    if r.returncode:
        raise RuntimeError(r.stderr[-300:])
    return [read(d, f"out{c}", torch.float32).view(-1, experts.geo[0]) for c in range(len(calls))], read(d, "words", torch.int64), r.stdout


def error(got, want, mag):
    """The largest deviation in units of the terms' magnitudes; infinite where something is not finite or a row nobody serves is not zero."""
    if not bool(torch.isfinite(got).all()) or bool((got[mag.sum(1) == 0] != 0).any()):
        return float("inf")
    return float(((got.double() - want).abs() / mag.clamp(min=1e-30)).max())


LIMIT = 2.0 ** -11   # the activations are stored with 11 bits, everything else is wider; measured 1.2e-4 at most


# ------------------------------------------------------------------------------------------------------------------------------------------- the kernel's numbers
@has_gxx
@pytest.mark.parametrize("geo", [SMALL_Q, SMALL_M], ids=["nvfp4 swiglu", "mxfp4 relu2"])
@pytest.mark.parametrize("rows,topk,share,kw", [(1, 10, 1.0, {}), (8, 10, 0.3, {}), (8, 10, 1.0, {}), (20, 10, 0.4, dict(crowd=2)), (64, 10, 0.25, dict(crowd=5, masked=True)), (5, 4, 0.0, {})],
                         ids=["one row", "a session", "all here", "three packs of one expert", "eight sessions, rows without an expert", "nothing here"])
def test_against_the_exact_pass(sims, tmp_path, geo, rows, topk, share, kw):
    ex = Experts(geo, 12)
    c = call(ex, rows, topk, share, rows, **kw)
    (got,), words, said = run(sims(geo), tmp_path, ex, [c], blocks=5)
    err = error(got, *ex.exact(*c))
    assert err < LIMIT, (err, said)
    packs = sum((int((c[1] == e).any(1).sum()) + 7) // 8 for e in range(ex.n))
    first, second = (int(v) for v in said.split("items")[1].split())
    items = packs * (first + second) if packs else 16
    assert words[:3].tolist() == [items + 5, items + 5, packs * first] and words[3:3 + packs].tolist() == [first] * packs


@has_gxx
def test_an_expert_a_row_names_twice_counts_twice(sims, tmp_path):
    ex = Experts(SMALL_Q, 5)
    x, ids, w = call(ex, 3, 6, 1.0, 1)
    ids[1, 4] = ids[1, 0]
    (got,), _, _ = run(sims(SMALL_Q), tmp_path, ex, [(x, ids, w)], blocks=3)
    assert error(got, *ex.exact(x, ids, w)) < LIMIT


@has_gxx
@pytest.mark.parametrize("geo,rows", [(QWEN, 8), (MISTRAL, 4)], ids=["qwen", "mistral"])
def test_the_models_own_sizes(sims, tmp_path, geo, rows):
    """An activation of 4096 values goes through the second product in four parts that meet in the output."""
    ex = Experts(geo, 5)
    c = call(ex, rows, 10, 0.5, 7)
    (got,), _, said = run(sims(geo), tmp_path, ex, [c], blocks=9)
    assert error(got, *ex.exact(*c)) < LIMIT
    assert said.split("stages")[1].split() == ["6", "items", *(("10", "20") if geo == QWEN else ("32", "24"))] and int(said.split()[1]) <= 99 * 1024


# --------------------------------------------------------------------------------------------------------------------------------- blocks that wait for each other
def _row_of_calls(ex, seed):
    """What follows each other in a round: windows of other sizes, one without an expert here, on the counters the one before left."""
    return [call(ex, 8, 6, 0.5, seed), call(ex, 3, 6, 1.0, seed + 1), call(ex, 4, 6, 0.0, seed + 2), call(ex, 20, 6, 0.4, seed + 3, crowd=1), call(ex, 1, 6, 0.6, seed + 4)]


def _together(exe, d, ex, *, blocks, resident, seed, **kw):
    calls = _row_of_calls(ex, seed)
    got, words, _ = run(exe, d, ex, calls, blocks=blocks, resident=resident, seed=seed, **kw)
    return [error(g, *ex.exact(*c)) for g, c in zip(got, calls)], words


@has_gxx
@pytest.mark.parametrize("geo", [SMALL_Q, SMALL_M], ids=["nvfp4 swiglu", "mxfp4 relu2"])
@pytest.mark.parametrize("blocks,resident", [(6, 6), (6, 2), (7, 1), (1, 1)], ids=["all on the card", "room for two of six", "room for one", "one block"])
@pytest.mark.parametrize("seed", range(4))
def test_blocks_in_any_order_and_with_any_room(sims, tmp_path, geo, blocks, resident, seed):
    """Nobody waits for a block that is not on the card: whatever else runs there, the call ends."""
    ex = Experts(geo, 7)
    errs, words = _together(sims(geo), tmp_path, ex, blocks=blocks, resident=resident, seed=seed)
    assert max(errs) < LIMIT and int(words[0]) == int(words[1]) > 0


@has_gxx
@pytest.mark.parametrize("mutant,why", [(1, "an expert's second pack computes the first one's rows"), (2, "nobody waits"), (3, "the output is not cleared"), (4, "counters on top of the last call's"),
                                        (5, "the next call's tickets begin where this one's did")], ids=lambda v: v if isinstance(v, str) else str(v))
def test_planted_faults_show(sims, tmp_path, mutant, why):
    ex = Experts(SMALL_Q, 7)
    exe, seen = sims(SMALL_Q, f"-DWEX_MUTANT={mutant}"), []
    for seed in range(4):
        try:
            errs, _ = _together(exe, tmp_path / str(seed), ex, blocks=6, resident=6, seed=seed, patience=2)
            seen.append(max(errs))
        except RuntimeError as e:
            assert "DEADLOCK" in str(e) or "OUTSIDE" in str(e), e
            seen.append(float("inf"))
    assert max(seen) > 10 * LIMIT, (why, seen)


# ------------------------------------------------------------------------------------------------------------------------------------------------ the Python side
RELU2 = ExpertKind(shards=1, activation="clamped_relu2", clamp=CLAMP)


def block(ex, **kw):
    """The experts as the server's arena."""
    e8m0 = ex.geo[3]
    f = {"w13": ex.w1, "w2": ex.w2, "s13": ex.s1.view(torch.float8_e8m0fnu if e8m0 else torch.float8_e4m3fn), "s2": ex.s2.view(torch.float8_e8m0fnu if e8m0 else torch.float8_e4m3fn), "gs13": ex.g1,
         "gs2": ex.g2}
    return L.MarlinExpertBlock(**{**f, **kw})


@pytest.mark.parametrize("geo,kind", [(SMALL_Q, None), (SMALL_M, RELU2)], ids=["nvfp4 swiglu", "mxfp4 relu2"])
def test_the_arena_says_what_the_kernel_is_built_for(geo, kind):
    ex = Experts(geo, 3)
    shape = K.shape_of(block(ex), kind)
    assert shape == K.Shape(geo[0], geo[1], bool(geo[2]), bool(geo[3]), CLAMP if kind else 0.0), shape
    c = call(ex, 5, 6, 0.7, 4)
    (want, terms), (own, mine) = ex.exact(*c), K.reference(shape, c[0], block(ex), *c[1:])
    assert float((want - own).abs().max()) < 1e-9 * float(terms.max()) and float((terms - mine).abs().max()) < 1e-9 * float(terms.max())


def test_experts_it_is_not_for():
    q, m = block(Experts(SMALL_Q, 2)), block(Experts(SMALL_M, 2))
    for arena, kind, why in ((q, RELU2, "not plain experts"), (m, None, "not gated experts"), (block(Experts(SMALL_Q, 2), z13=torch.zeros(1)), None, "zero points"),
                             (block(Experts(SMALL_Q, 2), gs2=None), None, "factors"), (types.SimpleNamespace(w13=None), None, "no stack"),
                             (L.MarlinExpertBlock(w13=q.w13, w2=q.w2, s13=q.s13.view(torch.uint8).to(torch.bfloat16), s2=q.s2, gs13=q.gs13, gs2=q.gs2), None, "neither"),
                             (block(Experts((192, 128, 1, 0), 2)), None, "multiples")):
        got = K.shape_of(arena, kind)
        assert isinstance(got, str) and why in got, got
    assert K.unfit_device(torch.device("cpu")) and K.words(8, 10) == 83


class Card:
    """What the boot needs of a card: recorded calls are run again when their graph is replayed; a way costs what the test says."""

    capturing = False
    replays = 0

    def __init__(self, device):
        pass

    def capture(self, fn):
        type(self).capturing = True
        try:
            out = fn()
        finally:
            type(self).capturing = False

        def replay():
            type(self).replays += 1
            type(self).capturing = True
            again = fn()
            type(self).capturing = False
            for o, a in zip(out, again):
                o.copy_(a)
        return replay, out

    def sync(self):
        pass

    def close(self):
        pass


@pytest.fixture
def server(monkeypatch):
    """The module with a kernel that computes in FP32 on the CPU."""
    W.reset_for_tests()
    log, ran = [], []
    for lv in ("info", "warning", "error"):
        monkeypatch.setattr(W.logger, lv, lambda m, *a, _l=lv: log.append((_l, m % a)))

    def kernel(shape, x, arena, ids, weight, h, counters, out, blocks=0):
        assert tuple(h.shape) == (ids.numel(), shape.i) and h.element_size() == 2 and out.dtype == torch.float32 and counters.numel() >= K.words(*ids.shape)
        ran.append((int(x.shape[0]), counters is W.State.counters))
        counters[:2] += 7
        out.copy_(K.reference(shape, x, arena, ids, weight, dtype=torch.float32)[0])

    monkeypatch.setattr(K, "run", kernel)
    monkeypatch.setattr(K, "load", lambda shape: None)
    monkeypatch.setattr(K, "unfit_device", lambda d: None)
    monkeypatch.setattr(W, "_capturing", lambda: Card.capturing)
    monkeypatch.delenv(W.ENV, raising=False)
    yield types.SimpleNamespace(log=log, ran=ran, kernel=kernel, mp=monkeypatch)
    W.reset_for_tests()
    Card.capturing = False


def _boot(server, geo=SMALL_Q, kind=None, times=None, **kw):
    stacks = [block(Experts(geo, 12, seed=s)) for s in (3, 4)]
    chained = []

    def chain(x, arena, ids, weight, add):
        chained.append(int(x.shape[0]))
        y = K.reference(K.shape_of(arena, kind), x, arena, ids, weight, dtype=torch.float32)[0].to(torch.bfloat16)
        return y if add is None else y.float() + add.float()

    if times is not None:
        server.mp.setattr(W, "race", lambda shape, arenas, places, topk, share, device, chain, rows, *, added, **k: [W.Cell(r, *times(r)) for r in rows])
    ok = W.boot(stacks, kind, **{**dict(topk=6, max_rows=64, share=0.3, added=False, chain=chain, device="cpu"), **kw})
    return ok, stacks, chained


def test_the_boot_judges_and_every_window_takes_the_faster_way(server):
    ok, (arena, _), chained = _boot(server, times=lambda r: (50.0, 30.0 if r < 32 else 60.0))
    assert ok and W.State.ok and chained == [1, 8, 8, 64, 20, 8]
    assert [r for r in (1, 3, 8, 20, 22, 23, 24, 33, 64, 65, 0) if W.takes(r)] == [1, 3, 8, 20, 22]          # nearest by ratio: 22 is nearer to 16 than to 32
    line = server.log[-1][1]
    assert "ON at rows 1, 2, 3" in line and "8 rows 50.0 -> 30.0" in line and "64 rows 50.0 -> 60.0" in line and "NVFP4 384 -> 256, SwiGLU" in line and "deviation from FP64" in line
    server.mp.setenv(W.ENV, "1")
    assert W.takes(64)
    server.mp.setenv(W.ENV, "0")
    assert not W.takes(1)


def test_the_border_can_be_set_for_each_card(server):
    """A search has to repeat what another start did: the border of 45 rows its race had measured, not what the race says today."""
    server.mp.setenv(W.UPTO_ENV, " 45,64 ,,0")
    assert [W.pinned(r) for r in (0, 1, 2, 3, 4, None)] == [45, 64, None, 0, None, None]
    W.State.upto = W.pinned(0)
    ok, _, _ = _boot(server, times=lambda r: (50.0, 30.0 if r < 32 else 60.0))
    assert ok and [r for r in range(0, 70) if W.takes(r)] == list(range(1, 46))
    line = server.log[-1][1]
    assert "44, 45: this card's experts" in line and f"the border is SET, not measured: {W.UPTO_ENV}, 45 rows on this card" in line and "64 rows 50.0 -> 60.0" in line
    with W.aside():
        assert not W.takes(8)
    server.mp.setenv(W.ENV, "1")
    assert W.takes(45) and not W.takes(46), "the border stands before the switch"
    server.mp.setenv(W.ENV, "0")
    assert not W.takes(8)
    server.mp.delenv(W.ENV)
    W.State.upto = 0
    assert not any(W.takes(r) for r in range(65))
    W.State.upto = None
    assert [r for r in (8, 22, 23, 64) if W.takes(r)] == [8, 22], "without one the race decides"
    server.mp.delenv(W.UPTO_ENV)
    assert W.pinned(0) is None
    for bad in ("45,x", "65", "-1", "4.5,8"):
        server.mp.setenv(W.UPTO_ENV, bad)
        with pytest.raises(ValueError, match=W.UPTO_ENV):
            W.pinned(1)


def test_a_wrong_result_or_an_error_keeps_todays_chain(server):
    right = server.kernel

    def wrong(shape, x, arena, ids, weight, h, counters, out, blocks=0):
        right(shape, x, arena, ids, weight, h, counters, out)
        if int(x.shape[0]) == 64:
            out[63] *= 1.01

    server.mp.setattr(K, "run", wrong)
    assert _boot(server)[0] is False and server.log[-1][0] == "error" and "64 rows" in server.log[-1][1] and not W.takes(1) and W.State.counters is None
    W.reset_for_tests()
    server.mp.setattr(K, "run", lambda *a, **k: 1 / 0)
    assert _boot(server)[0] is False and "ZeroDivisionError" in server.log[-1][1]
    W.reset_for_tests()
    server.mp.setenv(W.ENV, "0")
    assert _boot(server)[0] is False and server.log[-1] == ("warning", "FORMHP-WINDOW-ONE OFF: FLLIPER_FORMHP_WINDOW_ONE=0 -> today's chain")


def test_the_race_draws_what_a_decode_round_asks_for():
    """The load the two ways are timed under is a decode round's: the shares the server counted (FORMHP-TIER-HITS), a session's rows that ask for much the same experts (host_experts_med 30 at eight rows)."""
    def mean(rows, places, share, session):
        got = [W.as_in_operation(rows, list(range(places)), 10, 16, share, "cpu", s, session)[1] for s in range(24)]
        assert all(len(set(r[r >= 0].tolist())) == int((r >= 0).sum()) for ids in got for r in ids), "no expert twice in a row"
        return sum(int((i >= 0).sum()) for i in got) / 24, sum(int(torch.unique(i[i >= 0]).numel()) for i in got) / 24

    lookups, experts = mean(8, 700, W.HOST_SHARE, 8)
    assert 53 < lookups < 59 and 27 < experts < 36, (lookups, experts)
    assert mean(8, 700, W.HOST_SHARE, 1)[1] > experts + 8, "rows that have nothing to do with each other ask for more"
    lookups, experts = mean(64, 700, W.HOST_SHARE, 8)
    assert 430 < lookups < 466 and 130 < experts < 190, (lookups, experts)
    lookups, _experts = mean(64, 250, W.PEER_SHARE, 8)
    assert 74 < lookups < 92, lookups
    assert W.SESSIONS * 8 == 64


def test_the_race_times_both_ways_out_of_graphs(server):
    """The real race with a stand-in for the card's clock: sixteen windows a graph, layer after layer, the host's with a second partial on top."""
    now = [0.0]

    class Event:
        def __init__(self, enable_timing=False):
            pass

        def record(self):
            self.t = now[0]

        def synchronize(self):
            pass

        def elapsed_time(self, other):
            return other.t - self.t

    server.mp.setattr(torch.cuda, "Event", Event)
    shape = K.Shape(384, 256, True, False)
    stacks = [block(Experts(SMALL_Q, 12, seed=s)) for s in (3, 4, 5)]
    W.State.counters = torch.zeros(K.words(64, 16), dtype=torch.int64)
    order = []

    def chain(x, arena, ids, weight, add):
        now[0] += 0.05
        order.append(([a is arena for a in stacks].index(True), add is not None))
        return x.float()

    real = server.kernel

    def kernel(*a, **k):
        now[0] += 0.02
        real(*a, **k)

    server.mp.setattr(K, "run", kernel)
    cells = W.race(shape, stacks, [list(range(12))] * 3, 6, 0.3, torch.device("cpu"), chain, (1, 8), added=True, card=Card)
    assert [(c.rows, round(c.chain_us, 3), round(c.one_us, 3)) for c in cells] == [(1, 50.0, 20.0), (8, 50.0, 20.0)] and all(c.one for c in cells)
    # a card that gets slower and slower: what is timed second does not pay for it
    slower = [1.0]

    def tired(fn, us):
        def run(*a, **k):
            slower[0] *= 1.0005
            now[0] += us * slower[0]
            return fn(*a, **k)
        return run

    server.mp.setattr(K, "run", tired(real, 0.030))
    c = W.race(shape, stacks, [list(range(12))] * 3, 6, 0.3, torch.device("cpu"), tired(lambda x, *a: x.float(), 0.0303), (8,), added=False, card=Card)[0]
    assert 0 < c.experts <= 12
    assert c.one and 1.0 < c.chain_us / c.one_us < 1.02, c
    assert order[:16] == [(i % 3, True) for i in range(16)] and all(recorded for _, recorded in server.ran)


def test_a_window_in_the_precision_its_caller_takes(server):
    ok, (arena, _), _ = _boot(server, times=lambda r: (50.0, 30.0))
    ex = Experts(SMALL_Q, 12, seed=3)
    x, ids, w = call(ex, 8, 6, 0.5, 9)
    want, terms = ex.exact(x, ids, w)
    ask = lambda **k: W.maybe(x, arena, ids, w, **{**dict(out_fp32=False, add=None, scaling=None), **k})  # noqa: E731
    server.ran.clear()
    wide, narrow, total = ask(own=True), ask(), ask(out_fp32=True, add=lambda: torch.ones_like(x))
    assert wide.dtype == torch.float32 and error(wide, want, terms) < LIMIT and narrow.dtype == torch.bfloat16 and torch.equal(narrow, wide.to(torch.bfloat16)) and torch.equal(total, wide + 1.0)
    assert server.ran == [(8, False)] * 3                                          # outside a recording every call counts on its own counters
    said = []
    alone = ask(out_fp32=True, add=lambda: said.append("the experts are done"))    # a window without a shared expert (the Mistral adds its own outside): the thunk is asked and answers None
    assert said and alone.dtype == torch.float32 and torch.equal(alone, ask(out_fp32=True)) and torch.equal(alone, wide)
    Card.capturing = True
    ask(own=True)
    assert server.ran[-1] == (8, True)
    Card.capturing = False
    assert ask(scaling=0.5) is None and W.maybe(x.float(), arena, ids, w, out_fp32=True, add=None, scaling=None) is None
    assert W.maybe(x, block(Experts(SMALL_Q, 12), gs2=None), ids, w, out_fp32=True, add=None, scaling=None) is None
    with W.aside():
        assert ask() is None


def test_marlins_call_asks_it_first(server, monkeypatch):
    """formhp_marlin_grouped.marlin_masked_moe: a window whose weights are masked, nothing wider, nothing in place."""
    from flliper.srt.layers.moe import formhp_marlin_grouped as mg

    ok, (arena, _), _ = _boot(server, times=lambda r: (50.0, 30.0))
    old = []
    monkeypatch.setattr(mg, "_old_chain", lambda x, *a, **k: old.append(int(x.shape[0])) or torch.zeros_like(x))
    monkeypatch.setattr(mg, "_lean_or_none", lambda *a, **k: None)
    ex = Experts(SMALL_Q, 12, seed=3)
    x, ids, w = call(ex, 8, 6, 0.5, 9)
    want, terms = ex.exact(x, ids, w)
    got = mg.marlin_masked_moe(x, arena, ids, w, masked_weights=True, own_precision=True)
    assert got.dtype == torch.float32 and error(got, want, terms) < LIMIT and old == []
    assert mg.marlin_masked_moe(x, arena, ids, w, masked_weights=True).dtype == torch.bfloat16 and old == []
    assert mg.marlin_masked_moe(x, arena, ids, w).dtype == torch.bfloat16 and old == [8]          # weights nobody masked
    wide = call(ex, 65, 6, 0.5, 9)
    mg.marlin_masked_moe(wide[0], arena, *wide[1:], masked_weights=True)
    assert old == [8, 65]
    assert mg.WINDOW_ROWS == W.MAX_ROWS


def test_the_construction_hands_over_the_arenas(server, monkeypatch):
    from flliper.srt import formhp_construct as fc
    from flliper.srt.layers.moe import formhp_marlin_grouped as mg

    stacks = {l: block(Experts(SMALL_Q, 12, seed=l)) for l in (0, 1)}
    experts = fc.MarlinTierExperts(types.SimpleNamespace(blocks=stacks))
    asked = {}
    monkeypatch.setattr(W, "boot", lambda arenas, kind, **k: asked.update(k, arenas=arenas, kind=kind) or True)
    monkeypatch.setattr(mg, "_lean_or_none", lambda *a, **k: None)
    monkeypatch.setattr(mg, "_old_chain", lambda x, *a, **k: torch.zeros_like(x))
    assert W.at_construction(experts, host=False, topk=10, max_rows=32) is True
    assert asked["arenas"] == [stacks[0], stacks[1]] and asked["kind"].gated and (asked["share"], asked["added"], asked["max_rows"]) == (W.PEER_SHARE, False, 32)
    ex = Experts(SMALL_Q, 12, seed=0)
    x, ids, w = call(ex, 8, 6, 0.5, 9)
    assert asked["chain"](x, stacks[0], ids, w, None).dtype == torch.bfloat16
    W.State.ok, W.State.shape = True, K.shape_of(stacks[0])
    got = experts.call_own_masked(0, x, ids, w)
    assert got.dtype == torch.float32 and error(got, *ex.exact(x, ids, w)) < LIMIT
    assert experts.call_bf16_masked(0, x, ids, w).dtype == torch.bfloat16 and experts.call_add(0, x, ids, w, None).dtype == torch.float32
    W.reset_for_tests()
    monkeypatch.setattr(W, "boot", lambda *a, **k: 1 / 0)
    assert W.at_construction(experts, host=True, topk=10, max_rows=32) is False and server.log[-1][0] == "error"
    W.reset_for_tests()
    monkeypatch.setattr(W, "boot", lambda *a, **k: True)
    monkeypatch.setenv(W.UPTO_ENV, "45,64,45")
    for rank, upto in ((0, 45), (1, 64), (2, 45), (3, None), (None, None)):                    # (a V100's rank has no such kernel, and no number)
        assert W.at_construction(experts, host=rank == 0, topk=10, max_rows=64, rank=rank) is True and W.State.upto == upto
    monkeypatch.setenv(W.UPTO_ENV, "45,sixty")
    with pytest.raises(ValueError, match="45,64,45"):                                          # a start that is to repeat another one does not measure instead
        W.at_construction(experts, host=True, topk=10, max_rows=64, rank=0)
    assert "max_rows=geo.max_decode_rows, rank=rank)" in open(fc.__file__).read()
