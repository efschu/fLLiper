# SPDX-License-Identifier: Apache-2.0
"""formhp-v100-launches-1107: FEWER KERNEL STARTS per layer in the V100 expert pass. CPU only (no V100 test: the V100 runs in the production server).

The sm_70 kernels (1Cat's raw NVFP4 ops, the new one-start-per-stage library) are replaced by small CPU stand-ins of their documented contract
(per route / per group independent, 1Cat's wrapper limit M in {4, 8, 16}); the Triton pack / reduce kernels run in the Triton interpreter
(TRITON_INTERPRET=1). What these tests pin: the arithmetic of the plumbing (which groups a start covers, the gmeta pointer, the grid-stride
loop over more groups than the grid, the mode switch and the named fallbacks), the start counts per bucket, and the build command of the library.
The kernel numbers themselves (tolerance against the chunk path, µs per layer) are measured by tools/v100/v100_formats_gpu_test.py in the next V100
window.
"""
from __future__ import annotations

import ctypes
import os
import subprocess

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.moe import formhp_peer_roundclock as RC  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_experts as X  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_launch as LM  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

CPU = torch.device("cpu")
H, K = X.H, X.K


# ======================================================================================================================================
# stand-ins
# ======================================================================================================================================
def f13(xrow: torch.Tensor, e: int) -> torch.Tensor:
    """The fake W13+SwiGLU of ONE route: an expert-dependent function of its input row (fp16 [160])."""
    return (xrow[:160].float() * ((e % 7) + 1) * 0.5 + e * 0.001).half()


def f2(irow: torch.Tensor, e: int) -> torch.Tensor:
    """The fake W2 of ONE route (fp16 [2560])."""
    return (irow.float().repeat(16) * ((e % 5) + 1)).half()


class Fake1Cat:
    """1Cat's two raw ops with THEIR host-wrapper limits (W13: exactly 4 / 8 / 16 virtual tokens; W2: 1..16)."""

    def __init__(self):
        self.starts = 0
        self.w13_sizes = []

    def nvfp4_moe_qpn_raw_w13_swiglu_batch_sm70_out(self, out, x, w13, c13, g13, ids, interleaved):
        tokens = x.shape[0]
        assert tokens in (4, 8, 16) and out.shape == (tokens * 10, 160) and ids.numel() == tokens * 10, "1Cat wrapper: expected exact M4/M8/M16"
        self.starts += 1
        self.w13_sizes.append(tokens)
        for r in range(tokens * 10):
            e = int(ids[r])
            out[r] = f13(x[r // 10], e) if 0 <= e < 512 else 0

    def nvfp4_moe_qpn_raw_w2_reduce_sm70_out(self, out, inter, w2, c2, g2, ids, topk_w):
        tokens = out.shape[0]
        assert 1 <= tokens <= 16 and inter.shape == (tokens * 10, 160) and topk_w.shape == (tokens, 10)
        self.starts += 1
        for t in range(tokens):
            acc = torch.zeros(H)
            for s in range(10):
                e = int(ids[t * 10 + s])
                if 0 <= e < 512:
                    acc = acc + f2(inter[t * 10 + s], e).float().half().float() * float(topk_w[t, s])
            out[t] = acc.half()


class FakeLaunch:
    """The one-start-per-stage library: a grid of ``grid_groups`` groups in flight, each block walking groups by grid-stride up to the OCCUPIED
    groups it reads from the device pointer ``gmeta_last`` (the very loop of formhp_v100_moe_launch.cu)."""

    so = "fake.so"

    def __init__(self):
        self.starts = 0
        self.grid = []
        self.totals = []
        self.pairs = []

    def _occupied(self, gmeta_last: int, groups_total: int) -> int:
        pair = (ctypes.c_int32 * 2).from_address(gmeta_last)
        return max(0, min(pair[0] + pair[1], groups_total))          # the kernel's clamp to [0, G]

    def w13(self, x, w13, c13, g13, ids, inter, gmeta_last, interleaved, grid_groups, groups_total):
        self.starts += 1
        self.grid.append(("w13", grid_groups))
        self.totals.append(groups_total)
        self.pairs.append(tuple((ctypes.c_int32 * 2).from_address(gmeta_last)))
        routes, gy = self._occupied(gmeta_last, groups_total) * 10, grid_groups * 10
        for by in range(gy):                       # blockIdx.y
            for r in range(by, routes, gy):        # route += gridDim.y
                e = int(ids[r])
                inter[r] = f13(x[r // 10], e) if 0 <= e < 512 else 0

    def w2(self, inter, w2, c2, g2, ids, wv, vout, gmeta_last, grid_groups, groups_total):
        self.starts += 1
        self.grid.append(("w2", grid_groups))
        groups = self._occupied(gmeta_last, groups_total)
        for by in range(grid_groups):
            for g in range(by, groups, grid_groups):
                acc = torch.zeros(H)
                for s in range(10):
                    e = int(ids[g * 10 + s])
                    if 0 <= e < 512:
                        acc = acc + f2(inter[g * 10 + s], e).float().half().float() * float(wv[g * 10 + s])
                vout[g] = acc.half()


def toy_reference(held):
    """The fp32 reference of the TOY expert model (what the stand-in kernels compute per sub-route, without their fp16 roundings) -- the seam of
    V100Experts._fp32_reference (the real one reads the checkpoint bits, tested below with a synthetic checkpoint)."""
    def ref(L, subset, h, ids, w):
        out = torch.zeros(h.shape[0], H)
        for t in range(h.shape[0]):
            for j in range(ids.shape[1]):
                e = int(ids[t, j])
                if e in subset:
                    loc = held.index(e)
                    for sh in range(4):
                        slot = loc * 4 + sh
                        out[t] += float(w[t, j]) * f2(f13(h[t].half(), slot), slot).float()
        return out
    return ref


def make_experts(held, mode="all", groups=32, lib=None):
    """A V100Experts without a card: just what decode_into / _check_launch / _setup_launch touch."""
    x = object.__new__(X.V100Experts)
    x.dev = CPU
    x.ops = Fake1Cat()
    x.interleaved = False
    x.layers = [0]
    x.experts = {0: list(held)}
    x.li = {0: 0}
    g2l = torch.full((1, 512), -1, dtype=torch.int32)
    g2l[0, torch.tensor(list(held))] = torch.arange(len(held), dtype=torch.int32)
    x.g2l = g2l
    dummy = dict(w13=torch.zeros(1), c13=torch.zeros(1), g13=torch.zeros(1), w2=torch.zeros(1), c2=torch.zeros(1), g2=torch.zeros(1))
    x.view = lambda L: dummy
    x.work = {}
    x.log = lambda s: None
    x.ckpt = "toy"
    x._fp32_reference = toy_reference(list(held))
    x.launch, x.launch_so, x.launch_mode, x.launch_groups, x.launch_check, x.launch_target_us = lib, "-", mode, groups, "", "-"
    return x


def run(x, T, seed=3, all_held=False, held=None):
    gen = torch.Generator().manual_seed(seed)
    h = torch.randn(T, H, generator=gen).bfloat16()
    if all_held:
        pool = torch.tensor(sorted(held), dtype=torch.int32)
        ids = pool[torch.randint(0, len(pool), (T, K), generator=gen)].contiguous()
    else:
        ids = torch.stack([torch.randperm(64, generator=gen)[:K] for _ in range(T)]).to(torch.int32)
    w = torch.rand(T, K, generator=gen) + 0.05
    wk = x.work_for(T)
    return x.decode_into(wk, 0, h, ids, w).clone(), wk


HELD = [1, 2, 3, 5, 8, 13, 21, 34, 40, 55]


# ======================================================================================================================================
# start counts
# ======================================================================================================================================
@pytest.mark.parametrize("T,old,fb", [(1, 4, 4), (2, 4, 4), (3, 6, 6), (6, 8, 6), (8, 10, 6), (16, 18, 10), (32, 34, 18), (48, 50, 26), (64, 66, 34)])
def test_starts_per_layer_now_fallback_and_was(T, old, fb):
    """decode_into per layer: mode all = 4 at EVERY bucket (T=1, 2 included); the fallback chunk16 = 2 + 2 * chunks of 16; was (chunk-8 loop) 2 + 2*ceil(4T/8)."""
    G = 4 * T
    assert LM.starts_per_layer("all", G) == 4
    assert LM.starts_per_layer("chunk16", G) == fb
    assert LM.chunk8_starts(G) == old == 2 + 2 * -(-G // 8)


@pytest.mark.parametrize("T", range(1, 65))
def test_chunks_cover_the_groups_exactly_with_1cat_sizes(T):
    G = 4 * T
    for size in (8, 16):
        ch = LM.chunks_for(G, size)
        assert sum(p for _, p in ch) == G and all(p in (4, 8, 16) for _, p in ch)
        assert [a for a, _ in ch] == [sum(p for _, p in ch[:i]) for i in range(len(ch))]
    assert LM.chunks_for(G, 16) == X.DecodeWork(T, CPU).chunks            # DecodeWork.chunks = the fallback's chunks of 16


def test_no_switches_are_left():
    """No env switch for a dead path: the mode / groups / route variables and helpers are gone; the constants are constants."""
    for name in ("ENV", "ENV_GROUPS", "mode_from_env", "groups_from_env", "DEFAULT_GROUPS"):
        assert not hasattr(LM, name), name
    assert LM.GROUPS_IN_FLIGHT == 32 and LM.MODES == ("all", "chunk16")
    from flliper.srt.layers.moe import formhp_v100_route as RT
    assert not hasattr(RT, "ENV") and not hasattr(RT, "enabled")
    src = open(X.__file__).read() + open(LM.__file__).read() + open(RT.__file__).read()
    for var in ("FLLIPER_FORMHP_V100_LAUNCHES", "FLLIPER_FORMHP_V100_LAUNCH_GROUPS", "FLLIPER_FORMHP_V100_ROUTE"):
        assert var not in src, var


def test_on_line_has_the_measured_values_and_no_todo():
    s = LM.on_line("all", [1, 8, 48], "libx.so", "check ok")
    assert s.startswith(LM.MARK + " ON mode=all") and "rows8=4(was 10)" in s and "rows48=4(was 50)" in s and "check ok" in s
    assert "TODO" not in s and "T=48 865.6" in s and "T=6 125.5" in s and "T=1 36.9" in s and "chunk16: T=6 152.6 T=48 1009" in s
    assert LM.measured_us("all", 6) == 125.5 and LM.measured_us("chunk16", 48) == 1009.0 and LM.measured_us("all", 7) is None


# ======================================================================================================================================
# the plumbing: one start per stage == the fallback's chunks of 16
# ======================================================================================================================================
@pytest.mark.parametrize("T", [1, 2, 3, 6, 8, 16, 24])
@pytest.mark.parametrize("groups", [1, 5, 32, 4096])
def test_one_start_per_stage_equals_the_chunk16_fallback(T, groups):
    lib = FakeLaunch()
    x = make_experts(HELD, "all", groups, lib)
    got, wk = run(x, T, all_held=True, held=HELD)          # every route on a held expert: 4 groups per token, i.e. up to 96 groups
    assert lib.starts == 2 and x.ops.starts == 0           # W13 + W2: one start each at EVERY bucket (T=1, 2 too), no 1Cat call
    assert all(g == min(wk.G, groups) for _, g in lib.grid)
    x.launch_mode = "chunk16"
    ref, _ = run(x, T, all_held=True, held=HELD)
    assert x.ops.starts == 2 * len(wk.chunks) and all(p in (4, 8, 16) for p in x.ops.w13_sizes)
    assert torch.equal(got, ref) and float(got.abs().sum()) > 0       # same per-route arithmetic: equal here (a stand-in; the card is checked against fp32)


def test_sparse_occupancy_visits_only_the_occupied_groups():
    """Few held routes (the V100 at bs6: ~20-30 of 192 groups): the loop bound is the occupied count, the rest is never touched."""
    lib = FakeLaunch()
    x = make_experts(HELD[:3], "all", 32, lib)
    got, wk = run(x, 16)
    occupied = int(wk.gmeta[-1, 0] + wk.gmeta[-1, 1])
    assert 0 < occupied < wk.G
    assert float((wk.ids[occupied * K:] >= 0).sum()) == 0          # the pack kernel put every route in front
    x.launch_mode = "chunk16"
    ref, _ = run(x, 16)
    assert torch.equal(got, ref)


def test_mutant_wrong_gmeta_pointer_is_caught():
    """The loop bound must come from the LAST token's pair: the first token's pair covers a prefix only."""
    lib = FakeLaunch()
    x = make_experts(HELD, "all", 32, lib)
    wk = x.work_for(8)
    wk.gmeta_last = wk.gmeta.data_ptr()                              # mutant: token 0 instead of token T-1
    got, _ = run(x, 8, all_held=True, held=HELD)
    x.launch_mode = "chunk16"
    ref, _ = run(x, 8, all_held=True, held=HELD)
    assert not torch.equal(got, ref)


def test_gmeta_last_points_at_the_last_tokens_pair():
    for T in (1, 5, 48):
        wk = X.DecodeWork(T, CPU)
        wk.gmeta[-1, 0], wk.gmeta[-1, 1] = 7, 3
        pair = (ctypes.c_int32 * 2).from_address(wk.gmeta_last)
        assert (pair[0], pair[1]) == (7, 3)


# ======================================================================================================================================
# setup, load-time check against the fp32 reference, the named fallback
# ======================================================================================================================================
def _setup(monkeypatch, lib):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(LM, "open_lib", lambda log=None: lib)
    X._LAUNCH.clear()
    x = make_experts(HELD, "chunk16", 0, None)
    lines = []
    x.log = lines.append
    x._setup_launch()
    return x, lines


def test_setup_is_on_with_the_fp32_check_line(monkeypatch):
    x, lines = _setup(monkeypatch, FakeLaunch())
    assert x.launch_mode == "all" and x.launch is not None and x.launch_groups == LM.GROUPS_IN_FLIGHT == 32
    on = [s for s in lines if s.startswith(LM.MARK + " ON")]
    assert len(on) == 1 and "mode=all" in on[0] and "check ok [all] vs fp32 from the checkpoint bits" in on[0]
    assert "rows48=4(was 50)" in on[0] and "rows16=4(was 18)" in on[0] and "T=48 865.6" in on[0]
    assert x.launch_starts(48) == 4 and x.launch_starts(1) == 4 and x.launch_target_us == "60-75"
    assert x.launch_ref_us(6) == "125.5" and x.launch_ref_us(7) is None


def test_setup_library_that_cannot_be_built_falls_back_to_chunk16_by_name_and_checks_it(monkeypatch):
    def boom(log=None):
        raise LM.LaunchUnavailable("nvcc not found")

    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(LM, "open_lib", boom)
    X._LAUNCH.clear()
    x = make_experts(HELD, "all", 0, None)
    lines = []
    x.log = lines.append
    x._setup_launch()
    assert x.launch_mode == "chunk16" and x.launch is None
    assert any(s.startswith(LM.MARK + " FALLBACK to chunk16") and "nvcc not found" in s for s in lines)
    on = [s for s in lines if " ON " in s]
    assert len(on) == 1 and "mode=chunk16" in on[0] and "check ok [chunk16]" in on[0] and "fallback chunk16 (nvcc not found" in on[0]
    assert x.launch_starts(48) == 26 and x.launch_ref_us(48) == "1009"


def test_setup_check_is_against_fp32_not_against_a_variant(monkeypatch):
    """A kernel that is WRONG IN THE SAME WAY in both launch modes (a common-mode error) passes a variant comparison and fails the fp32 reference."""
    class Wrong(FakeLaunch):
        def w2(self, *a, **k):
            super().w2(*a, **k)
            a[6].mul_(1.5)                                              # vout *= 1.5

    x, lines = _setup(monkeypatch, Wrong())
    assert x.launch_mode == "chunk16" and x.launch is None             # fell back ...
    assert any("FALLBACK to chunk16" in s and "differs from the fp32 reference" in s for s in lines)
    assert any(" ON " in s and "check ok [chunk16]" in s for s in lines)   # ... and the fallback itself is checked (its ops are right here)


def test_setup_fails_loudly_when_the_fallback_is_wrong_too(monkeypatch):
    class WrongOps(Fake1Cat):
        def nvfp4_moe_qpn_raw_w2_reduce_sm70_out(self, out, *a, **k):
            super().nvfp4_moe_qpn_raw_w2_reduce_sm70_out(out, *a, **k)
            out.mul_(2.0)

    class Wrong(FakeLaunch):
        def w2(self, *a, **k):
            super().w2(*a, **k)
            a[6].mul_(1.5)

    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(LM, "open_lib", lambda log=None: Wrong())
    X._LAUNCH.clear()
    x = make_experts(HELD, "chunk16", 0, None)
    x.ops = WrongOps()
    x.log = lambda s: None
    with pytest.raises(X.V100ExpertsError, match="chunk16 fallback fails the fp32 check as well"):
        x._setup_launch()


def test_setup_check_runs_through_the_loop_beyond_the_groups_in_flight(monkeypatch):
    """The all-held 48-token check has 192 occupied groups against 32 in flight: a library that only handles the first grid-width of groups fails it."""
    class NoLoop(FakeLaunch):
        def _occupied(self, gmeta_last, groups_total):
            return min(super()._occupied(gmeta_last, groups_total), 32)

    x, lines = _setup(monkeypatch, NoLoop())
    assert x.launch_mode == "chunk16"
    assert any("FALLBACK to chunk16" in s and "fp32 reference" in s for s in lines)


def test_fp32_reference_reads_the_checkpoint_bits(monkeypatch):
    """The real reference: e2m1 x e4m3 block scale (per 16) x fp32 global from the raw tensors, SwiGLU in fp32 -- against a plain python loop."""
    gen = torch.Generator().manual_seed(5)
    Hh, I = 64, 32
    E2 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]

    def proj(n, k):
        w = torch.randint(0, 256, (n, k // 2), generator=gen, dtype=torch.int64).to(torch.uint8)
        sc = (torch.rand(n, k // 16, generator=gen) * 2 + 0.25).to(torch.float8_e4m3fn)
        return {"weight": w, "weight_scale": sc, "weight_scale_2": torch.tensor(0.01 + float(torch.rand(1, generator=gen)) * 0.01)}

    raw = {e: {"gate_proj": proj(I, Hh), "up_proj": proj(I, Hh), "down_proj": proj(Hh, I)} for e in (3, 7)}
    monkeypatch.setattr(X, "load_layer_raw", lambda ckpt, L, experts: {e: raw[e] for e in experts})
    x = object.__new__(X.V100Experts)
    x.ckpt = "synthetic"

    def deq(tw):
        n, k2 = tw["weight"].shape
        out = torch.zeros(n, 2 * k2)
        for i in range(n):
            for j in range(2 * k2):
                b = int(tw["weight"][i, j // 2])
                code = (b >> 4) if j % 2 else (b & 15)
                out[i, j] = E2[code] * float(tw["weight_scale"][i, j // 16].float()) * float(tw["weight_scale_2"])
        return out

    h = torch.randn(2, Hh, generator=gen).bfloat16()
    ids = torch.tensor([[3, 9], [7, 3]])
    w = torch.tensor([[0.5, 0.25], [0.75, 0.125]])
    got = X.V100Experts._fp32_reference(x, 0, [3, 7], h, ids, w)
    want = torch.zeros(2, Hh)
    for t in range(2):
        for j in range(2):
            e = int(ids[t, j])
            if e in raw:
                g, u, d = (deq(raw[e][p]) for p in ("gate_proj", "up_proj", "down_proj"))
                xx = h[t].float()
                want[t] += float(w[t, j]) * ((torch.nn.functional.silu(g @ xx) * (u @ xx)) @ d.t())
    assert torch.allclose(got, want, rtol=1e-4, atol=1e-5) and float(want.abs().sum()) > 0


# ======================================================================================================================================
def test_roundclock_fe_line_carries_starts_and_us_per_layer_with_target():
    out = []
    rc = RC.RoundClock(rank=3, seat=3, kind="v100-pcie-16gb", every=2, layers=48, emit=out.append, kernel="nvfp4-x")
    rc.starts_fn = lambda rows: 4
    rc.us_target = "60-75"
    rc.ref_us_fn = lambda rows: {6: "125.5"}.get(rows)
    for i in range(2):
        rc.note_round(6, 1.0)
        rc.note_terms({"wait": 1.0, "idle": 0.0, "compute": 3.6, "put": 0.4, "span": 5.0})   # 3.6 ms / 48 layers = 75 us
    fe = [s for s in out if s.startswith("FEATURE-EFFECT")][0]
    assert fe.endswith("starts_per_layer=4 us_per_layer=75.0 target_us_per_layer=60-75 start_floor_us_per_layer=30 ref_us_per_layer=125.5"), fe
    assert "rows_p50=6" in fe and "metric=card_ms" in fe                  # the old fields are untouched, the new ones come last


def test_roundclock_fe_line_without_starts_is_the_old_line():
    out = []
    rc = RC.RoundClock(rank=0, seat=0, kind="rtx3080", every=1, layers=48, emit=out.append)
    rc.note_round(6, 1.0)
    fe = [s for s in out if s.startswith("FEATURE-EFFECT")][0]
    assert "starts_per_layer" not in fe and "ref_us_per_layer" not in fe


# ======================================================================================================================================
# the library: source, build command
# ======================================================================================================================================
def test_cu_source_has_the_abi_and_the_loop_bound_from_gmeta():
    src = open(LM.SRC).read()
    for sym in ("formhp_v100_launch_abi", "formhp_v100_w13_all", "formhp_v100_w2_all", "occupied_groups", "route += gridDim.y", "token += gridDim.y"):
        assert sym in src
    assert "Apache-2.0" in src and "1Cat-vLLM" in src                    # the borrowed bodies are attributed
    mk = open(os.path.join(os.path.dirname(LM.SRC), "Makefile")).read()
    assert "V100MOE_SO" in mk and "formhp_v100_moe_launch.cu" in mk and "compute_70,code=sm_70" in mk


def test_build_command_is_sm70_with_the_makefile_flags_and_is_cached(monkeypatch, tmp_path):
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        open(cmd[cmd.index("-o") + 1], "wb").write(b"ELF")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    fake_nvcc = tmp_path / "nvcc"
    fake_nvcc.write_text("#!/bin/sh\n")
    monkeypatch.setenv("FLLIPER_V100_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("FLLIPER_V100_NVCC", str(fake_nvcc))
    monkeypatch.delenv(LM.ENV_SO, raising=False)
    monkeypatch.setattr(subprocess, "run", fake_run)
    so = LM.build()
    assert so.endswith(".so") and os.path.exists(so) and len(calls) == 1
    cmd = " ".join(calls[0])
    for flag in ("-std=c++17", "-O2", "arch=compute_70,code=sm_70", "-Wno-deprecated-gpu-targets", "-Xptxas -Werror", "-Werror all-warnings", "-shared",
                 "-Xcompiler -fPIC", LM.SRC):
        assert flag in cmd, flag
    assert LM.build() == so and len(calls) == 1                           # cached by source hash: no second compile
    monkeypatch.setenv(LM.ENV_SO, str(tmp_path / "missing.so"))
    with pytest.raises(LM.LaunchUnavailable):
        LM.build()


# ======================================================================================================================================
# review 34ffd64b7 (review): M1 / M2 / L1..L5
# ======================================================================================================================================
def test_m1_a_dead_cuda_context_after_a_failed_check_fails_loudly_not_as_a_fallback(monkeypatch):
    class Crash(FakeLaunch):
        def w2(self, *a, **k):
            raise LM.LaunchUnavailable("formhp_v100_w2_all: CUDA error 700")

    def sync(*a, **k):                         # after the failed start the context is dead: every sync raises
        raise RuntimeError("CUDA error: an illegal memory access was encountered")

    monkeypatch.setattr(torch.cuda, "synchronize", sync)
    monkeypatch.setattr(LM, "open_lib", lambda log=None: Crash())
    X._LAUNCH.clear()
    x = make_experts(HELD, "chunk16", 0, None)
    x.log = lambda s: None
    with pytest.raises(X.V100ExpertsError, match="the launch check / verify left the CUDA context dead"):
        x._setup_launch()


def test_m1_verify_raises_when_the_context_is_dead_and_falls_back_when_it_is_alive(monkeypatch):
    from flliper.srt.layers.moe import formhp_v100_route as RT

    def boom(*a, **k):
        raise RuntimeError("kernel crashed")

    monkeypatch.setattr(RT, "route_sort", boom)
    RT._VERIFIED.clear()
    assert "kernel crashed" in RT.verify(CPU)                             # alive (CPU / sync ok): a named reason
    RT._VERIFIED.clear()
    monkeypatch.setattr(RT, "_sync", lambda dev: (_ for _ in ()).throw(RuntimeError("illegal memory access")))
    with pytest.raises(RuntimeError, match="the launch check / verify left the CUDA context dead"):
        RT.verify(CPU)
    monkeypatch.undo()
    RT._VERIFIED.clear()


def test_m2_launch_starts_is_pure_arithmetic_and_never_allocates_or_verifies():
    x = make_experts(HELD, "all", 32, FakeLaunch())

    def no(*a, **k):
        raise AssertionError("launch_starts touched the card / a work buffer between two rounds")

    x.work_for = no
    assert x.launch_starts(48) == 4 and x.launch_starts(1) == 4
    x.launch_mode = "chunk16"
    assert x.launch_starts(48) == 2 + 2 * 12 and x.launch_starts(5000) == x.launch_starts(X.DECODE_WORK_MAX_TOKENS)   # clamped to the largest bucket (formhp-v100bs32-1109: 256 rows, was 64)


def test_m2_every_sort_based_form_arms_its_route_at_the_end_of_init():
    import inspect
    from flliper.srt.layers.moe import formhp_v100_experts_gguf as XG
    from flliper.srt.layers.moe import formhp_v100_experts_int4 as XI
    from flliper.srt.layers.moe import formhp_v100_experts_tm as TM

    for cls in (X.V100ExpertsGrouped, TM.V100ExpertsTm, XI.V100ExpertsInt4, XG.V100ExpertsGguf):
        src = inspect.getsource(cls.__init__).rstrip().splitlines()
        tail = "\n".join(src[-4:])
        assert "self._route_mod()" in tail, cls.__name__                  # verify + scratch at load, not in the first flush()
        assert "getattr(self, \"_rt_mod\", None)" in inspect.getsource(cls.launch_starts), cls.__name__


def test_l1_build_has_a_deadline_for_the_lock_and_for_nvcc(monkeypatch, tmp_path):
    import fcntl

    fake_nvcc = tmp_path / "nvcc"
    fake_nvcc.write_text("#!/bin/sh\n")
    monkeypatch.setenv("FLLIPER_V100_CACHE", str(tmp_path / "c"))
    monkeypatch.setenv("FLLIPER_V100_NVCC", str(fake_nvcc))
    monkeypatch.delenv(LM.ENV_SO, raising=False)
    seen = {}

    def hang(cmd, **kw):
        seen.update(kw)
        raise subprocess.TimeoutExpired(cmd, kw["timeout"])

    monkeypatch.setattr(subprocess, "run", hang)
    with pytest.raises(LM.LaunchUnavailable, match="did not finish"):
        LM.build()
    assert 0 < seen["timeout"] <= LM.BUILD_TIMEOUT_S
    monkeypatch.setattr(LM, "BUILD_TIMEOUT_S", 1)
    other = open(os.path.join(str(tmp_path / "c"), "build.lock"), "w")
    fcntl.flock(other, fcntl.LOCK_EX)
    try:
        with pytest.raises(LM.LaunchUnavailable, match="still held"):
            LM.build()
    finally:
        other.close()


def test_l2_the_load_check_covers_foreign_ids_partial_groups_and_a_foreign_last_token(monkeypatch):
    lib = FakeLaunch()
    x, lines = _setup(monkeypatch, lib)
    assert x.launch_mode == "all" and any("foreign last token" in s for s in lines)
    p48 = [p for p, g in zip(lib.pairs, lib.totals) if g == 192]
    assert len(p48) == 2
    mixed, allheld = p48
    assert mixed[1] == 0 and 0 < mixed[0] < 192                          # last token: start = total, count 0
    assert allheld[0] + allheld[1] == 192


def test_l3_groups_total_is_passed_and_bounds_the_loop():
    lib = FakeLaunch()
    x = make_experts(HELD, "all", 32, lib)
    _, wk = run(x, 8, all_held=True, held=HELD)
    assert lib.totals and all(t == wk.G for t in lib.totals)
    wk.gmeta[-1, 0], wk.gmeta[-1, 1] = 10_000, 7                         # a corrupt gmeta can never walk past the bucket
    assert lib._occupied(wk.gmeta_last, wk.G) == wk.G
    wk.gmeta[-1, 0], wk.gmeta[-1, 1] = -50, 3
    assert lib._occupied(wk.gmeta_last, wk.G) == 0
    src = open(LM.SRC).read()
    assert "groups_total" in src and "n > groups_total ? groups_total" in src


def test_l5_the_stream_is_the_one_of_the_tensors_device(monkeypatch):
    seen = []

    class S:
        cuda_stream = 77

    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: (seen.append(dev), S())[1])
    assert LM.LaunchLib._stream(CPU) == 77 and seen == [CPU]


def test_split_k_note_is_in_the_headers():
    assert "split-K 5" in open(LM.SRC).read() and "split-K 1" in open(LM.SRC).read()
    assert "Split-K note" in open(LM.__file__).read()


def test_a2_the_load_check_covers_the_new_small_buckets_t1_and_t2(monkeypatch):
    lib = FakeLaunch()
    x, lines = _setup(monkeypatch, lib)
    assert x.launch_mode == "all" and set(lib.totals) >= {4, 8, 24, 192}      # G of T = 1, 2, 6, 48
    t1 = [p for p, g in zip(lib.pairs, lib.totals) if g == 4]
    t2 = [p for p, g in zip(lib.pairs, lib.totals) if g == 8]
    assert t1 and t1[-1][0] + t1[-1][1] > 0                                    # T=1 all held: occupied
    assert t2 and t2[0][1] == 0                                              # T=2: the last token entirely foreign (count 0)
    assert any("T=1 all held, 2 mixed" in s for s in lines)


def test_a3_the_allocator_cache_is_released_after_the_check_and_before_the_on_line():
    import inspect
    src = inspect.getsource(X.V100Experts._setup_launch)
    assert src.index("self._check_launch(LM)") < src.index("torch.cuda.empty_cache()") < src.index("self.log(LM.on_line(")


def test_on_line_after_a_failed_warmup_shows_no_library(monkeypatch):
    class Crash(FakeLaunch):
        so = "libx.so"

        def w13(self, *a, **k):
            raise LM.LaunchUnavailable("warm-up failed")

    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(LM, "open_lib", lambda log=None: Crash())
    X._LAUNCH.clear()
    x = make_experts(HELD, "chunk16", 0, None)
    lines = []
    x.log = lines.append
    x._setup_launch()
    on = [s for s in lines if " ON " in s][0]
    assert "mode=chunk16" in on and "lib=-" in on and "libx.so" not in on


def test_vram_plan_decode_books_the_graph_buckets_24_32_48_64_too():
    """formhp-v100eager-1109 (b1): the plan books the buckets 24 / 32 / 48 / 64 too, now as ONE DecodeWork of the largest rung (the buckets are prefix views of
    it, formhp_v100_experts.build_decode_work) -- not one instance per count (the old sum: 18.7 MiB of instances for 1..16 + 24 / 32 / 48 / 64)."""
    a = X.vram_plan({0: [1, 2]})["decode"]
    assert a == X.decode_work_bytes(64) and a > X.decode_work_bytes(48)   # the biggest legacy bucket is inside the one instance
    assert X.vram_plan({0: [1, 2]}, decode_ladder=list(range(1, 49)))["decode"] == X.decode_work_bytes(48)
