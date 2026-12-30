# SPDX-License-Identifier: Apache-2.0
"""formhp-v100grouped-1110 (K1a..K1e): the GROUPED NVFP4 decode pass of the V100 expert module. CPU only (no V100 test: the V100 runs in the production server;
the card stage is `scaling` of tools/v100/v100_formats_gpu_test.py, run by hand between two boots).

What these tests run, and what they cannot:
  * the REAL kernel source (formhp_csrc/formhp_v100_grouped_kernels.cuh) compiled with g++ over the host simulation of the CUDA primitives
    (formhp_v100_grouped_sim.cpp: blocks of std::threads, fp16 with correctly rounded conversions, the Volta mma m8n8k4 as a warp exchange) -- the plan, W13 + SwiGLU, W2 over
    the four quarters (K = 640 in one accumulator) and the fixed-order reduce run for real, against numpy references built from the weight BITS (an independent
    decode of the nibble / e4m3 layout), by TOLERANCE (the sim rounds like the card: fp16 products, never bit equality as a goal). It proves the algorithm and the
    layout, not PTX scheduling or HBM speed (that is the card stage's job);
  * the plumbing of V100Experts: dispatch by GROUPED_MIN_T, the static buffers (DecodePackWork, vram_plan['decode_grouped']), the load check and its named
    fallback, with a stand-in library whose PLAN is the real C++ plan and whose W13 / W2 are toy functions;
  * seven MUTANTS that must turn red: kPack 9, plan without g2l, plan without the id < 0 guard, reduce ignoring lk_valid, W2 over three quarters, GROUPED_MIN_T = 257,
    an allocation inside the graph body.
"""
from __future__ import annotations

import ast
import ctypes
import fcntl
import hashlib
import inspect
import math
import os
import subprocess
import tempfile
import textwrap
from collections import Counter
from typing import List

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.moe import formhp_v100_experts as X  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_launch as LM  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_peer as P  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=400, suite="base-a-test-cpu")

CPU = torch.device("cpu")
H, K = X.H, X.K
CSRC = os.path.dirname(LM.GROUPED_SRC)
KER = os.path.join(CSRC, "formhp_v100_grouped_kernels.cuh")
GEOM = {0: (64, 32), 1: (2560, 160)}   # the sim's two instantiations: (hidden, quarter inter); 1 = the production shape


# ======================================================================================================================================
# the sim library (g++), plain pointers
# ======================================================================================================================================
def build_sim(mut: int = 0) -> str:
    names = ("formhp_v100_grouped_sim.cpp", "formhp_v100_grouped_kernels.cuh", "formhp_host_sim.h", "formhp_door_common.h")
    paths = [os.path.join(CSRC, n) for n in names] + [os.path.join(os.path.dirname(CSRC), "formhp_door_protocol.h")]
    h = hashlib.sha256(f"mut={mut}".encode() + b"".join(open(p, "rb").read() for p in paths)).hexdigest()[:14]
    so = os.path.join(tempfile.gettempdir(), f"fl_v100g_sim_{h}.so")
    with open(so + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if not os.path.exists(so):
            tmp = so + f".tmp{os.getpid()}"
            cmd = ["g++", "-std=c++17", "-O1", "-g", "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas", "-pthread", "-fPIC", "-shared"]
            cmd += [f"-DFORMHP_V100G_MUT={mut}"] if mut else []
            r = subprocess.run(cmd + [paths[0], "-o", tmp], capture_output=True, text=True, cwd=CSRC)
            assert r.returncode == 0, r.stderr[-3000:]
            os.replace(tmp, so)
    return so


class Sim:
    """The sim library through ctypes; every buffer is a numpy array (or a raw pointer)."""

    def __init__(self, mut: int = 0):
        self.mut = mut
        L = self.L = ctypes.CDLL(build_sim(mut))
        vp, ci = ctypes.c_void_p, ctypes.c_int
        L.formhp_v100g_sim_plan.argtypes = [vp] * 10 + [ci] * 4
        L.formhp_v100g_sim_w13.argtypes = [ci, ci] + [vp] * 9 + [ci, ci]
        L.formhp_v100g_sim_w2.argtypes = [ci] + [vp] * 9 + [ci, ci]
        L.formhp_v100g_sim_reduce.argtypes = [ci, vp, vp, vp, vp, ci]
        abi = (ctypes.c_int * 6)()
        assert L.formhp_v100g_sim_abi(abi, 6) == 0
        self.kPack, self.kShards, self.kLocalMax, self.kMaxLookups, self.kRoutes, self.kExperts = list(abi)

    def plan_ptr(self, ids, g2l, h, x16, rows, experts, sizes, total, lk, stats, T, hidden, threads=256, conv=2):
        r = self.L.formhp_v100g_sim_plan(ids, g2l, h, x16, rows, experts, sizes, total, lk, stats, T, hidden, threads, conv)
        assert r == 0, r

    def plan(self, ids: np.ndarray, g2l: np.ndarray, g2l_off: int = 0, h=None, hidden=64, stats=None, threads=256):
        """ids [T, 10] int32 (any values), g2l a [512 + off] int32 array whose row starts at element ``g2l_off`` -> dict of the plan's buffers."""
        T = ids.shape[0]
        n = T * 10
        h_bf = np.zeros((T, hidden), np.uint16) if h is None else h
        d = dict(ids=np.ascontiguousarray(ids, np.int32), g2l=g2l, x16=np.zeros((T, hidden), np.uint16), rows=np.full(n * 9 + 16, -7, np.int32),
                 experts=np.full(n, -7, np.int32), sizes=np.full(n, -7, np.int32), total=np.full(1, -7, np.int32), lk=np.full(n, -7, np.int32))
        pt = lambda a, off=0: a.ctypes.data + 4 * off  # noqa: E731
        self.plan_ptr(pt(d["ids"]), pt(g2l, g2l_off), h_bf.ctypes.data, d["x16"].ctypes.data, pt(d["rows"]), pt(d["experts"]), pt(d["sizes"]), pt(d["total"]),
                      pt(d["lk"]), stats.ctypes.data if stats is not None else None, T, hidden, threads, 2)
        return d


@pytest.fixture(scope="module")
def sim():
    return Sim(0)


# ======================================================================================================================================
# plan checks (the oracle is plain Python over the ids)
# ======================================================================================================================================
def make_g2l(held, offset=4):
    """A [512] int32 map with SENTINEL elements in front (g2l[-1..-4] = 3: a valid local expert): an id in -4..-1 that reaches the table lands on one. Returns (array, offset)."""
    a = np.full(512 + offset, -1, np.int32)
    a[:offset] = 3
    for loc, e in enumerate(held):
        a[offset + e] = loc
    return a, offset


def plan_problems(d: dict, ids: np.ndarray, g2l: np.ndarray, off: int, S: Sim) -> List[str]:
    """Every property of a plan the kernels rely on, from the ids and the map alone."""
    probs: List[str] = []
    flat = ids.reshape(-1)
    loc = np.full(flat.size, -1, np.int64)
    for i, e in enumerate(flat):
        if 0 <= e < 512 and 0 <= g2l[off + e] < 128:
            loc[i] = g2l[off + e]
    valid = loc >= 0
    if not np.array_equal(d["lk"][:flat.size], valid.astype(np.int32)):
        probs.append("lk_valid differs from the valid lookups")
    cnt = Counter(loc[valid].tolist())
    want_total = sum(-(-c // 8) for c in cnt.values())
    total = int(d["total"][0])
    if total != want_total:
        probs.append(f"total {total} != sum ceil(n_e / 8) = {want_total}")
    seen = Counter()
    per_expert_packs = {}
    for p in range(max(0, min(total, flat.size))):
        sz, ex = int(d["sizes"][p]), int(d["experts"][p])
        if not 1 <= sz <= 8:
            probs.append(f"pack {p}: size {sz} outside 1..8")
            continue
        per_expert_packs.setdefault(ex, []).append(sz)
        for r in range(sz):
            lk = int(d["rows"][p * 8 + r])           # the layout is rows[pack * 8 + r], stride 8: the A operand of an m8n8k4 has 8 rows
            if not 0 <= lk < flat.size or not valid[lk]:
                probs.append(f"pack {p} row {r}: lookup {lk} is not a valid lookup")
                continue
            seen[lk] += 1
            if loc[lk] != ex:
                probs.append(f"pack {p}: lookup {lk} belongs to local expert {loc[lk]}, the pack says {ex}")
    if sorted(seen) != np.flatnonzero(valid).tolist() or any(v != 1 for v in seen.values()):
        probs.append("a valid lookup is missing or sits in more than one pack (or a foreign one is packed)")
    for ex, sizes in per_expert_packs.items():
        if any(s != 8 for s in sizes[:-1]):
            probs.append(f"expert {ex}: pack sizes {sizes} (all but the last pack of an expert are full)")
        if sum(sizes) != cnt.get(ex, -1):
            probs.append(f"expert {ex}: packs hold {sum(sizes)} lookups, it has {cnt.get(ex)}")
    return probs


def plan_scenarios():
    """(name, ids, held): random ids with -1, >= 512, foreign experts, and an expert with 20 hits (3 packs)."""
    rng = np.random.default_rng(5)
    held = [5, 9, 17, 300, 41, 77]
    out = []
    pool = np.array([5, 9, 17, 300, 41, 77, 1, 2, 511, -1, -3, 512, 600, 2 ** 20], np.int32)
    for T in (1, 3, 7, 32, 65):
        out.append((f"random T={T}", rng.choice(pool, (T, 10)).astype(np.int32), held))
    ids = np.full((3, 10), 1, np.int32)
    ids[0, :7] = 9
    ids[1, :7] = 9
    ids[2, :6] = 9      # 20 hits on expert 9 (global) -> local 1 -> ceil(20 / 8) = 3 packs
    ids[0, 7:] = [5, 5, 300]
    out.append(("20 hits on one expert", ids, held))
    out.append(("all foreign", np.full((4, 10), 2, np.int32), held))
    out.append(("all negative", np.full((2, 10), -1, np.int32), held))
    big = rng.choice(np.array(held, np.int32), (256, 10)).astype(np.int32)       # 2560 lookups on 6 experts: ~427 each = 54 packs per expert
    out.append(("256 rows on 6 experts", big, held))
    return out


@pytest.mark.parametrize("name,ids,held", plan_scenarios(), ids=[s[0] for s in plan_scenarios()])
def test_sim_plan_is_exact(sim, name, ids, held):
    g2l, off = make_g2l(held)
    d = sim.plan(ids, g2l, off)
    assert plan_problems(d, ids, g2l, off, sim) == []


def test_sim_plan_twenty_hits_make_three_packs_of_8_8_4(sim):
    name, ids, held = [s for s in plan_scenarios() if s[0] == "20 hits on one expert"][0]
    g2l, off = make_g2l(held)
    d = sim.plan(ids, g2l, off)
    n9 = int((ids == 9).sum())
    packs = [(int(d["experts"][p]), int(d["sizes"][p])) for p in range(int(d["total"][0])) if int(d["experts"][p]) == 1]
    assert n9 == 20 and sorted(s for _, s in packs) == [4, 8, 8]


def test_sim_plan_a_local_ordinal_beyond_the_view_is_foreign(sim):
    """g2l = 200 (>= 128 local slots of the [512]-sub-slot view) can never be packed: it would index past the arena view."""
    g2l, off = make_g2l([5, 9])
    g2l[off + 9] = 200
    ids = np.array([[5, 9] * 5], np.int32)
    d = sim.plan(ids, g2l, off)
    assert int(d["total"][0]) == 1 and int(d["lk"][:10].sum()) == 5


def test_sim_plan_converts_bf16_rows_to_fp16(sim):
    """The other CTAs of the plan start: x16 = fp16(bf16 rows), the conversion of the old pack kernel (``row.to(tl.float16)``)."""
    gen = torch.Generator().manual_seed(2)
    for T, hidden in ((1, 64), (5, 2560)):
        h = torch.randn(T, hidden, generator=gen).bfloat16()
        h[0, 0], h[0, 1] = 70000.0, -1e-9     # fp16 overflow -> inf, underflow -> 0, like the torch conversion
        hb = h.view(torch.int16).numpy().view(np.uint16)
        g2l, off = make_g2l([5])
        d = sim.plan(np.full((T, 10), 5, np.int32), g2l, off, h=hb, hidden=hidden)
        assert np.array_equal(d["x16"], h.to(torch.float16).view(torch.int16).numpy().view(np.uint16))


def test_sim_plan_stats_count_packs_valid_lookups_and_calls(sim):
    name, ids, held = [s for s in plan_scenarios() if s[0] == "20 hits on one expert"][0]
    g2l, off = make_g2l(held)
    stats = np.zeros(3, np.uint64)
    d = sim.plan(ids, g2l, off, stats=stats)
    d = sim.plan(ids, g2l, off, stats=stats)
    assert stats.tolist() == [2 * int(d["total"][0]), 2 * int(d["lk"].sum()), 2]


# ======================================================================================================================================
# the math: W13 + SwiGLU, W2 over four quarters, reduce -- against numpy built from the weight bits
# ======================================================================================================================================
LUT = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], np.float32)
NIB_POS = [0, 2, 4, 6, 1, 3, 5, 7]      # k offset inside a 32-bit word of nibble i: the kernel's decode order is n0 n4 n1 n5 n2 n6 n3 n7


def e4m3(codes: np.ndarray) -> np.ndarray:
    e, m = (codes >> 3) & 15, codes & 7
    return ((1.0 + m / 8.0) * 2.0 ** (e.astype(np.float64) - 7)).astype(np.float32)


class Arena:
    """Random weights in the arena's tile layout, ``nloc`` local experts x 4 quarters (slot = loc * 4 + shard)."""

    def __init__(self, geom: int, nloc: int, seed: int):
        self.H, self.IQ = GEOM[geom]
        self.geom, self.nloc = geom, nloc
        ns = nloc * 4
        rng = np.random.default_rng(seed)
        H_, IQ = self.H, self.IQ
        gl = (0.02, 0.08) if geom == 0 else (0.01, 0.03)
        self.w13 = rng.integers(0, 2 ** 32, (ns, H_ * 2 * IQ // 8), dtype=np.uint32)
        self.c13 = ((rng.integers(5, 10, (ns, (H_ // 16) * 2 * IQ)) << 3) | rng.integers(0, 8, (ns, (H_ // 16) * 2 * IQ))).astype(np.uint8)
        self.g13 = rng.uniform(*gl, (ns, 2)).astype(np.float32)
        self.w2 = rng.integers(0, 2 ** 32, (ns, IQ * H_ // 8), dtype=np.uint32)
        self.c2 = ((rng.integers(5, 10, (ns, (IQ // 16) * H_)) << 3) | rng.integers(0, 8, (ns, (IQ // 16) * H_))).astype(np.uint8)
        self.g2 = rng.uniform(*gl, (ns, 1)).astype(np.float32)
        self._cache = {}

    @staticmethod
    def deq(words, codes, K_, N, glob_n):
        tiles = N // 32
        w = words.reshape(tiles, K_ // 8, 32).astype(np.int64)
        nib = np.stack([(w >> (4 * i)) & 15 for i in range(8)], -1)
        val = LUT[nib & 7] * np.where(nib & 8, -1.0, 1.0).astype(np.float32)
        arr = np.zeros((tiles, K_ // 8, 32, 8), np.float32)
        for i in range(8):
            arr[..., NIB_POS[i]] = val[..., i]
        Wm = arr.transpose(0, 2, 1, 3).reshape(N, K_)                              # n = tile * 32 + col, k = k8 * 8 + pos
        sc = e4m3(codes.reshape(K_ // 16, tiles, 32)).transpose(1, 2, 0).reshape(N, K_ // 16)
        return Wm * np.repeat(sc, 16, axis=1) * glob_n[:, None]

    def w13_mat(self, slot, interleaved):
        key = ("13", slot, interleaved)
        if key not in self._cache:
            N = 2 * self.IQ
            n = np.arange(N)
            glob = np.where((n // 32) % 2 == 0, self.g13[slot, 0], self.g13[slot, 1]) if interleaved else np.where(n < self.IQ, self.g13[slot, 0], self.g13[slot, 1])
            self._cache[key] = self.deq(self.w13[slot], self.c13[slot], self.H, N, glob.astype(np.float32))
        return self._cache[key]

    def w2_mat(self, slot):
        key = ("2", slot)
        if key not in self._cache:
            self._cache[key] = self.deq(self.w2[slot], self.c2[slot], self.IQ, self.H, np.full(self.H, self.g2[slot, 0], np.float32))
        return self._cache[key]


def silu(x):
    return x / (1.0 + np.exp(-x))


def ref_w13(ar: Arena, x16f: np.ndarray, loc: np.ndarray, interleaved: bool) -> np.ndarray:
    """inter[l, shard * IQ + c] in fp32 for every valid lookup l (the others stay 0)."""
    IQ = ar.IQ
    out = np.zeros((loc.size, 4 * IQ), np.float32)
    for l in range(loc.size):
        if loc[l] < 0:
            continue
        x = x16f[l // 10]
        for s in range(4):
            Wm = ar.w13_mat(int(loc[l]) * 4 + s, interleaved)
            y = Wm @ x
            if interleaved:
                # interleaved: output column c of quarter tile q: tile q*2 + c // 16 inside the 32-wide tile, gate at 2 * (c % 16), up one further
                gate = np.array([y[((c_ // 32) * 2 + (c_ % 32) // 16) * 32 + 2 * (c_ % 16)] for c_ in range(IQ)])
                up = np.array([y[((c_ // 32) * 2 + (c_ % 32) // 16) * 32 + 2 * (c_ % 16) + 1] for c_ in range(IQ)])
            else:
                gate, up = y[:IQ], y[IQ:]
            out[l, s * IQ:(s + 1) * IQ] = silu(gate) * up
    return out


def ref_w2(ar: Arena, inter: np.ndarray, loc: np.ndarray) -> np.ndarray:
    out = np.zeros((loc.size, ar.H), np.float32)
    for l in range(loc.size):
        if loc[l] < 0:
            continue
        for s in range(4):
            out[l] += ar.w2_mat(int(loc[l]) * 4 + s) @ inter[l, s * ar.IQ:(s + 1) * ar.IQ]
    return out


def half_of(u16: np.ndarray) -> np.ndarray:
    return u16.view(np.float16).astype(np.float32)


def rel_rows(got: np.ndarray, ref: np.ndarray) -> float:
    """worst per-row relative L2 error (the norm floored at the mean row norm, like the load check)."""
    nr = np.linalg.norm(ref, axis=1)
    fl = max(float(nr.mean()), 1e-12)
    return float((np.linalg.norm(got - ref, axis=1) / np.maximum(nr, fl)).max())


def run_sim_math(S: Sim, geom: int, T: int, interleaved: bool = False, pif: int = 64, seed: int = 1, held=(5, 9, 17, 300), pool=None, garbage=True):
    """plan -> W13 -> W2 -> reduce on the sim. Returns (problems, details)."""
    probs: List[str] = []
    ar = Arena(geom, len(held), seed)
    Hh, IQ = ar.H, ar.IQ
    rng = np.random.default_rng(seed + 100)
    pool = np.array([5, 9, 17, 300, 1, 2, -1, 600, 511] if pool is None else pool, np.int32)
    ids = rng.choice(pool, (T, 10)).astype(np.int32)
    w = (rng.random((T, 10)) + 0.05).astype(np.float32)
    h = (rng.standard_normal((T, Hh)) * 0.5).astype(np.float32)
    hb = (torch.from_numpy(h).bfloat16()).view(torch.int16).numpy().view(np.uint16)
    g2l, off = make_g2l(list(held))
    d = S.plan(ids, g2l, off, h=hb, hidden=Hh)
    probs += plan_problems(d, ids, g2l, off, S)
    n, total = T * 10, int(d["total"][0])
    inter = np.zeros((n, 4 * IQ), np.uint16)
    routed = np.full((n, Hh), 0x4700 if garbage else 0, np.uint16)      # 7.0 in every row a call does not write (a foreign lookup must never be read)
    out = np.zeros((T, Hh), np.float32)
    pm = n
    # W13
    cap = dict(geom=geom, il=int(interleaved))
    S.L.formhp_v100g_sim_w13(geom, int(interleaved), d["x16"].ctypes.data, ar.w13.ctypes.data, ar.c13.ctypes.data, ar.g13.ctypes.data, d["rows"].ctypes.data,
                             d["experts"].ctypes.data, d["sizes"].ctypes.data, d["total"].ctypes.data, inter.ctypes.data, pif, pm)
    S.L.formhp_v100g_sim_w2(geom, inter.ctypes.data, ar.w2.ctypes.data, ar.c2.ctypes.data, ar.g2.ctypes.data, d["rows"].ctypes.data, d["experts"].ctypes.data,
                            d["sizes"].ctypes.data, d["total"].ctypes.data, routed.ctypes.data, pif, pm)
    S.L.formhp_v100g_sim_reduce(geom, routed.ctypes.data, w.ctypes.data, d["lk"].ctypes.data, out.ctypes.data, T)
    loc = np.array([g2l[off + e] if 0 <= e < 512 and 0 <= g2l[off + e] < 128 else -1 for e in ids.reshape(-1)])
    x16f = half_of(d["x16"])
    ref_i = ref_w13(ar, x16f, loc, interleaved)
    got_i = half_of(inter)
    v = loc >= 0
    e1 = rel_rows(got_i[v], ref_i[v]) if v.any() else 0.0
    if not np.isfinite(got_i).all() or e1 >= 2e-2:
        probs.append(f"W13 + SwiGLU differs from the numpy reference: worst row rel {e1:.3e}")
    ref_r = ref_w2(ar, got_i, loc)                      # W2 judged on the sim's own W13 output: one stage at a time
    got_r = half_of(routed)
    e2 = rel_rows(got_r[v], ref_r[v]) if v.any() else 0.0
    if not np.isfinite(got_r[v]).all() or e2 >= 2e-2:
        probs.append(f"W2 over the four quarters differs from the numpy reference: worst row rel {e2:.3e}")
    ref_o = np.zeros((T, Hh), np.float64)
    for t in range(T):
        for j in range(10):
            if loc[t * 10 + j] >= 0:
                ref_o[t] += got_r[t * 10 + j].astype(np.float64) * float(w[t, j])
    if not np.allclose(out, ref_o, rtol=1e-5, atol=1e-5 * max(1.0, float(np.abs(ref_o).max()))):
        probs.append(f"reduce differs from the fixed-order sum over the valid lookups: max abs {float(np.abs(out - ref_o).max()):.3e}")
    return probs, dict(total=total, e1=e1, e2=e2, ids=ids, packs=total)


@pytest.mark.parametrize("T,pif", [(1, 1), (3, 1), (9, 2), (9, 8)])
def test_sim_math_small_shape(sim, T, pif):
    """Small K (hidden 64, quarter inter 32): packs of several rows per expert (T = 9: ~12 lookups per held expert -> two packs), a grid narrower than the packs (grid-stride)."""
    probs, det = run_sim_math(sim, 0, T, pif=pif, seed=T * 7 + pif)
    assert probs == [], probs
    if T == 9:
        assert det["packs"] > 4                                   # >= 2 packs on some expert: A really carries several rows
    if pif == 1 and T == 9:
        assert det["packs"] > 1                                   # one block in flight must still cover every pack


def test_sim_math_interleaved_layout(sim):
    """The interleaved W13 layout (32-column gate / up interleave; the global of a tile is the warp's projection index, as in the lookup kernels it replaces)."""
    probs, _ = run_sim_math(sim, 0, 5, interleaved=True, pif=2, seed=3)
    assert probs == [], probs


def test_sim_math_production_shape_hidden_2560_quarter_160(sim):
    """The production instantiation (K = 2560, quarter inter 160 = five tiles per shard, 20 W13 blocks, 80 W2 tiles, 40 split-K groups per warp) on two held experts,
    two packs in flight (the grid-stride visits more packs than the grid is wide)."""
    probs, det = run_sim_math(sim, 1, 3, pif=2, seed=9, held=(5, 9), pool=[5, 9])
    assert probs == [], probs
    assert det["packs"] >= 3


def test_sim_math_the_four_quarters_are_summed_in_one_register(sim):
    """K = 640 in ONE accumulator: the W2 output of a lookup equals the dense sum over all four quarters (the reference sums the quarters; a W2 that skipped one or rounded
    per quarter beyond fp16 resolution would leave the 2e-2 tolerance on random quarters of equal weight)."""
    probs, det = run_sim_math(sim, 0, 4, pif=8, seed=21)
    assert probs == [] and det["e2"] < 5e-3


# ======================================================================================================================================
# the buffers, the plan item, the dispatch
# ======================================================================================================================================
def test_pack_work_bytes_equal_the_allocation_and_the_plan_item():
    for T in (32, 33, 48, 64, 128, 256):
        pw = X.DecodePackWork(T, CPU)
        assert pw.nbytes() == X.decode_grouped_extra_bytes(T) == 51640 * T + 28
        assert X.GROUPED_BYTES_PER_ROW == 51640 and X.GROUPED_FIXED_BYTES == 28
    for T in (1, 16, 31):
        assert X.decode_grouped_extra_bytes(T) == 0            # below GROUPED_MIN_T nothing is allocated, nothing is booked
    assert abs(X.decode_grouped_extra_bytes(256) / 2 ** 20 - 12.61) < 0.02


def test_pack_work_views_are_prefixes_of_one_instance():
    base = X.DecodePackWork(64, CPU)
    v = base.prefix(32)
    assert v.T == 32 and v.total.data_ptr() == base.total.data_ptr() and v.stats.data_ptr() == base.stats.data_ptr()
    for name in ("routed", "rows", "experts", "sizes", "lk_valid"):
        assert getattr(v, name).data_ptr() == getattr(base, name).data_ptr() and getattr(v, name).numel() * 2 == getattr(base, name).numel()
    with pytest.raises(X.V100ExpertsError):
        base.prefix(65)


def test_the_alias_arithmetic_of_the_shared_decode_work_fits():
    """The grouped pass reads / writes the shared DecodeWork: x16 [T, H] in ``xin`` [4T, H]; the W13 output [10T, 640] IS ``inter`` [40T, 160]; the result in ``out``."""
    for T in (32, 64, 256):
        wk = X.DecodeWork(T, CPU)
        assert wk.xin.numel() >= T * H and wk.inter.numel() == K * T * 640 == 40 * T * 160 and wk.out.shape == (T, H)
    assert X.decode_work_bytes(256) == 256 * 64328              # the pinned DecodeWork layout is untouched


def test_vram_plan_books_the_grouped_buffers_as_their_own_item():
    asg = {L: [0, 1] for L in range(48)}
    lad = list(range(1, 65))
    p = X.vram_plan(asg, decode_ladder=lad)
    assert p["decode_grouped"] == X.decode_grouped_extra_bytes(64) > 0 and p["decode"] == X.decode_work_bytes(64)
    # every item by name, each once; the four at the end came later: the private check source and the expansion tables (formhp-xid31-1112), the dummy sub-slots (formhp-v100arena-1112), the land block
    # (formhp-z2r5-1116: 0 with its switch off) and a stage of the pipeline (0 here)
    parts = p["arena"] + p["workspace"] + p["prefill"] + p["decode"] + p["decode_grouped"] + p["tables"] + p["graphs"] + p["resident"] + p["post_init"] \
        + p["xid_named"] + p["ptr_dummy"] + p["land_block"] + p["stage"]
    assert p["total"] == parts and p["xid_named"] == X.POST_INIT_XID_NAMED_BYTES > 0 and p["ptr_dummy"] == X.POST_INIT_PTR_DUMMY_BYTES > 0 and p["land_block"] == X.land_block_bytes() and p["stage"] == 0
    # probe: the item moves the total by exactly its own size (one rung higher / lower)
    q = X.vram_plan(asg, decode_ladder=list(range(1, 257)))
    assert q["decode_grouped"] == X.decode_grouped_extra_bytes(256)
    assert q["total"] - p["total"] == (X.decode_work_bytes(256) - X.decode_work_bytes(64)) + (X.decode_grouped_extra_bytes(256) - X.decode_grouped_extra_bytes(64)) \
        + (X.decode_pool_est_bytes(256) - X.decode_pool_est_bytes(64)) + (q["graph_prefill"] - p["graph_prefill"]) + (q["prefill"] - p["prefill"])
    # a card whose top rung is below GROUPED_MIN_T books nothing for it
    small = X.vram_plan(asg, decode_ladder=list(range(1, 25)))
    assert small["decode_grouped"] == 0


def test_the_peer_books_the_grouped_buffers_with_the_work_term():
    src = inspect.getsource(P.V100Peer.__init__)
    assert '"decode_grouped"' in src and '"work_mib"' in src


# ---- stand-in library: the REAL plan (C++ sim), toy W13 / W2 / reduce on the plan's buffers ------------------------------------------------
def f13(xrow: torch.Tensor, slot: int) -> torch.Tensor:
    return (xrow[:160].float() * ((slot % 7) + 1) * 0.5 + slot * 0.001).half()


def f2(irow: torch.Tensor, slot: int) -> torch.Tensor:
    return (irow.float().repeat(16) * ((slot % 5) + 1)).half()


class FakeGrouped:
    """The grouped library on CPU tensors: ``plan`` is the C++ sim's plan (real pack logic); W13 / W2 walk the plan's packs with the toy expert functions; reduce is the fixed-order
    sum. Records every start (the order and the arguments the dispatch passes)."""

    so = "fake_grouped.so"

    def __init__(self, S: Sim):
        self.S = S
        self.calls: list = []

    def plan(self, ids, g2l_row, h, x16, rows, experts, sizes, total, lk_valid, stats, tokens):
        self.calls.append(("plan", tokens, int(stats)))
        conv = max(1, min(64, -(-tokens * H // (1024 * 8))))
        self.S.plan_ptr(ids.data_ptr(), g2l_row.data_ptr(), h.data_ptr(), x16.data_ptr(), rows.data_ptr(), experts.data_ptr(), sizes.data_ptr(), total.data_ptr(),
                        lk_valid.data_ptr(), int(stats) or None, tokens, H, 256, conv)

    def w13(self, x16, w13, c13, g13, rows, experts, sizes, total, inter, interleaved, packs_in_flight, tokens):
        self.calls.append(("w13", tokens, packs_in_flight))
        for p in range(int(total[0])):
            for r in range(int(sizes[p])):
                lk = int(rows[p * 8 + r])
                for s in range(4):
                    slot = int(experts[p]) * 4 + s
                    inter.view(-1, 640)[lk, s * 160:(s + 1) * 160] = f13(x16[lk // 10], slot)

    def w2(self, inter, w2, c2, g2, rows, experts, sizes, total, routed, packs_in_flight, tokens):
        self.calls.append(("w2", tokens, packs_in_flight))
        for p in range(int(total[0])):
            for r in range(int(sizes[p])):
                lk = int(rows[p * 8 + r])
                acc = torch.zeros(H)
                for s in range(4):
                    acc += f2(inter.view(-1, 640)[lk, s * 160:(s + 1) * 160], int(experts[p]) * 4 + s).float()
                routed[lk] = acc.half()

    def reduce(self, routed, topk_w, lk_valid, out, tokens):
        self.calls.append(("reduce", tokens))
        for t in range(tokens):
            acc = torch.zeros(H)
            for j in range(10):
                if int(lk_valid[t * 10 + j]):
                    acc += routed[t * 10 + j].float() * float(topk_w[t, j])
            out[t] = acc


class FakeLookup:
    """The lookup library (mode all): records the starts; its math is not needed here."""

    so = "fake_lookup.so"

    def __init__(self):
        self.starts = 0

    def w13(self, *a, **k):
        self.starts += 1

    def w2(self, *a, **k):
        self.starts += 1


HELD = [1, 2, 3, 5, 8, 13, 21, 34, 40, 55]


class _NoTriton:
    """The lookup path's Triton pack / reduce kernels are not under test here (test_formhp_v100_launches_1107 runs them in the interpreter): ``kernel[grid](...)`` does nothing."""

    def __getitem__(self, grid):
        return lambda *a, **k: None


@pytest.fixture
def no_triton(monkeypatch):
    monkeypatch.setattr(X, "_v100_decode_pack", _NoTriton())
    monkeypatch.setattr(X, "_v100_decode_reduce", _NoTriton())


def toy_reference(held):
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


def make_experts(S: Sim, lib=None, lookup=None, ladder=(1, 31, 32, 64), min_t=None):
    """A V100Experts without a card: just what decode_into / _setup_grouped / _check_grouped touch."""
    x = object.__new__(X.V100Experts)
    x.dev = CPU
    x.interleaved = False
    x.layers = [0]
    x.experts = {0: list(HELD)}
    x.li = {0: 0}
    g2l = torch.full((1, 512), -1, dtype=torch.int32)
    g2l[0, torch.tensor(HELD)] = torch.arange(len(HELD), dtype=torch.int32)
    x.g2l = g2l
    dummy = dict(w13=torch.zeros(1), c13=torch.zeros(1), g13=torch.zeros(1), w2=torch.zeros(1), c2=torch.zeros(1), g2=torch.zeros(1))
    x.view = lambda L: dummy
    x.log = lambda s: None
    x.ckpt = "toy"
    x._fp32_reference = toy_reference(list(HELD))
    x.work_max, x.work = X.build_decode_work(ladder, CPU)
    x._alloc_pack_work(CPU)
    if min_t is not None:
        x.grouped_min_t = min_t
    x.grouped = lib
    x.launch, x.launch_so, x.launch_mode, x.launch_groups, x.launch_check, x.launch_target_us = lookup, "-", "all", 32, "", "-"
    x.ops = None
    return x


def batch(T, seed=3, all_held=True, dtype_ids=torch.int32):
    gen = torch.Generator().manual_seed(seed)
    h = torch.randn(T, H, generator=gen).bfloat16()
    pool = torch.tensor(sorted(HELD) if all_held else list(range(64)), dtype=torch.int32)
    ids = pool[torch.randint(0, len(pool), (T, K), generator=gen)].contiguous().to(dtype_ids)
    w = (torch.rand(T, K, generator=gen) + 0.05)
    return h, ids, w


def test_rungs_at_or_above_min_t_get_pack_views_below_do_not(sim):
    x = make_experts(sim)
    assert x.pack_max is not None and x.pack_max.T == 64
    assert {T: (wk.pk is not None) for T, wk in x.work.items()} == {1: False, 31: False, 32: True, 64: True}
    small = make_experts(sim, ladder=(1, 8, 16))
    assert small.pack_max is None and all(wk.pk is None for wk in small.work.values())      # nothing allocated, never taken


def test_dispatch_at_min_t_takes_the_grouped_pass_in_four_starts_below_it_the_lookup_kernels(sim, no_triton):
    lib, lk = FakeGrouped(sim), FakeLookup()
    x = make_experts(sim, lib, lk)
    assert x.grouped_min_t == LM.GROUPED_MIN_T == 32 and LM.GROUPED_STARTS == 4
    h, ids, w = batch(32)
    wk = x.work_for(32)
    out = x.decode_into(wk, 0, h, ids, w)
    assert [c[0] for c in lib.calls] == ["plan", "w13", "w2", "reduce"] and lk.starts == 0          # 4 starts, the lookup library untouched
    assert all(c[1] == 32 for c in lib.calls) and lib.calls[0][2] == wk.pk.stats.data_ptr()          # the plan counts into the work's own counters
    assert out.data_ptr() == wk.out.data_ptr()
    ref = toy_reference(list(HELD))(0, set(HELD), h, ids, w)
    assert float((out - ref).norm() / ref.norm()) < 5e-3
    assert int(wk.pk.stats[2]) == 1 and int(wk.pk.stats[1]) == 32 * 10 and int(wk.pk.stats[0]) == int(wk.pk.total[0]) > 0
    # below min_t: the lookup path (Triton pack in the interpreter + library w13 / w2), grouped untouched
    lib.calls.clear()
    h, ids, w = batch(31)
    x.decode_into(x.work_for(31), 0, h, ids, w)
    assert lib.calls == [] and lk.starts == 2


@pytest.mark.parametrize("what", ["ids_int64", "w_bf16", "h_fp32", "no_lib", "no_pack_buffers", "wrong_shape"])
def test_dispatch_falls_back_to_the_lookup_kernels_when_the_grouped_pass_cannot_read_the_inputs(sim, no_triton, what):
    lib, lk = FakeGrouped(sim), FakeLookup()
    x = make_experts(sim, None if what == "no_lib" else lib, lk)
    T = 32
    h, ids, w = batch(T, dtype_ids=torch.int64 if what == "ids_int64" else torch.int32)
    if what == "w_bf16":
        w = w.bfloat16()
    if what == "h_fp32":
        h = h.float()
    wk = x.work_for(T)
    if what == "no_pack_buffers":
        wk.pk = None
    if what == "wrong_shape":
        ids = ids[:, :9].contiguous()
    try:
        x.decode_into(wk, 0, h, ids, w)
    except Exception:  # noqa: BLE001 -- the lookup path may not take a malformed input either; the point is the grouped library was not called
        pass
    assert lib.calls == [], what


def test_dispatch_with_min_t_beyond_every_rung_never_takes_the_grouped_pass(sim):
    """GROUPED_MIN_T is the one switch point: 257 (above DECODE_WORK_MAX_TOKENS) means the grouped pass is dead code -- that is what the mutant test below catches."""
    assert 1 <= LM.GROUPED_MIN_T <= X.DECODE_WORK_MAX_TOKENS


def dispatch_problems(min_t: int) -> List[str]:
    """The dispatch contract for a given GROUPED_MIN_T: rungs >= min_t are taken by the grouped pass, below not; min_t <= DECODE_WORK_MAX_TOKENS."""
    probs = []
    mp = pytest.MonkeyPatch()
    mp.setattr(X, "_v100_decode_pack", _NoTriton())
    mp.setattr(X, "_v100_decode_reduce", _NoTriton())
    if not 1 <= min_t <= X.DECODE_WORK_MAX_TOKENS:
        probs.append(f"GROUPED_MIN_T {min_t} outside 1..{X.DECODE_WORK_MAX_TOKENS}: the grouped pass is never reachable")
    S = Sim(0)
    lib = FakeGrouped(S)
    x = make_experts(S, lib, FakeLookup(), ladder=(1, 31, 32, 64), min_t=min_t)
    for T in (31, 32, 64):
        h, ids, w = batch(T)
        before = len(lib.calls)
        wk = x.work_for(T)
        if wk.T >= min_t and wk.pk is None:
            probs.append(f"T={T} >= {min_t} has no pack buffers")
            continue
        x.decode_into(wk, 0, h, ids, w)
        took = len(lib.calls) > before
        if took != (T >= min_t):
            probs.append(f"T={T}: grouped taken={took}, expected {T >= min_t}")
    mp.undo()
    return probs


def test_dispatch_contract_holds_for_the_shipped_min_t():
    assert dispatch_problems(LM.GROUPED_MIN_T) == []


# ======================================================================================================================================
# setup: the load check against fp32, the named fallbacks, the lines
# ======================================================================================================================================
def _setup(monkeypatch, sim, lib=None, open_exc=None, wrong=False):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    if open_exc is not None:
        def boom(log=None):
            raise open_exc
        monkeypatch.setattr(LM, "open_grouped_lib", boom)
    else:
        lib = lib or FakeGrouped(sim)
        if wrong:
            orig = lib.w2

            def bad(*a, **k):
                orig(*a, **k)
                a[8].mul_(1.5)          # routed *= 1.5
            lib.w2 = bad
        monkeypatch.setattr(LM, "open_grouped_lib", lambda log=None: lib)
    X._LAUNCH.clear()
    x = make_experts(sim, None, FakeLookup())
    lines: List[str] = []
    x.log = lines.append
    x._setup_grouped()
    return x, lines


def test_setup_is_on_with_the_fp32_check_line_and_the_feature_effect(monkeypatch, sim):
    x, lines = _setup(monkeypatch, sim)
    assert x.grouped is not None and x.grouped_so == "fake_grouped.so"
    on = [s for s in lines if s.startswith(LM.GROUPED_MARK + " ON")]
    assert len(on) == 1 and "min_t=32" in on[0] and "packs_in_flight=64" in on[0] and "starts_per_layer=4" in on[0] and "check ok [grouped] vs fp32" in on[0]
    assert "rows_on_grouped=32,64" in on[0]
    fe = [s for s in lines if s.startswith("FEATURE-EFFECT name=v100-grouped")]
    assert len(fe) == 1 and "active=1" in fe[0] and "path=grouped" in fe[0] and "min_t=32" in fe[0]
    assert not any("FALLBACK" in s for s in lines)


def test_setup_check_runs_the_big_rung_through_more_packs_than_are_in_flight(monkeypatch, sim):
    lib = FakeGrouped(sim)
    x, lines = _setup(monkeypatch, sim, lib)
    w13 = [c for c in lib.calls if c[0] == "w13"]
    # the warm-up start (T = 1, module load outside any capture), then (T_lo x 3, T_top x 2): the five production-mix cases of the check
    assert [c[1] for c in w13] == [1, 32, 32, 32, 64, 64]


def test_setup_library_that_cannot_be_built_falls_back_by_name(monkeypatch, sim, no_triton):
    x, lines = _setup(monkeypatch, sim, open_exc=LM.LaunchUnavailable("nvcc not found"))
    assert x.grouped is None
    assert any(s == f"{LM.GROUPED_MARK} FALLBACK lookup: LaunchUnavailable: nvcc not found" for s in lines)
    fe = [s for s in lines if s.startswith("FEATURE-EFFECT name=v100-grouped")]
    assert len(fe) == 1 and "active=0" in fe[0] and "path=lookup" in fe[0] and "nvcc_not_found" in fe[0]
    assert not any(" ON " in s for s in lines)
    # ... and the decode keeps working on the lookup path for every T (grouped is None)
    h, ids, w = batch(32)
    x.launch = FakeLookup()
    x.decode_into(x.work_for(32), 0, h, ids, w)
    assert x.launch.starts == 2


def test_setup_check_failure_against_fp32_falls_back_by_name(monkeypatch, sim):
    x, lines = _setup(monkeypatch, sim, wrong=True)
    assert x.grouped is None
    assert any(s.startswith(LM.GROUPED_MARK + " FALLBACK lookup:") and "differs from the fp32 reference" in s for s in lines)
    assert any(s.startswith("FEATURE-EFFECT name=v100-grouped active=0") for s in lines)


def test_setup_a_dead_cuda_context_after_a_failed_check_fails_loudly_not_as_a_fallback(monkeypatch, sim):
    def sync(*a, **k):
        raise RuntimeError("CUDA error: an illegal memory access was encountered")

    class Crash(FakeGrouped):
        def w13(self, *a, **k):
            raise LM.LaunchUnavailable("formhp_v100_grouped_w13: CUDA error 700")

    monkeypatch.setattr(torch.cuda, "synchronize", sync)
    monkeypatch.setattr(LM, "open_grouped_lib", lambda log=None: Crash(sim))
    x = make_experts(sim, None, FakeLookup())
    x.log = lambda s: None
    monkeypatch.setattr(X.V100Experts, "_grouped_warmup", lambda self, lib: None)
    with pytest.raises(X.V100ExpertsError, match="the grouped check left the CUDA context dead"):
        x._setup_grouped()


def test_setup_without_a_grouped_rung_is_off_and_allocates_nothing(monkeypatch, sim):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    x = make_experts(sim, None, FakeLookup(), ladder=(1, 8, 16))
    lines: List[str] = []
    x.log = lines.append
    x._setup_grouped()
    assert x.grouped is None and any(s.startswith(LM.GROUPED_MARK + " OFF") for s in lines)
    assert any("FEATURE-EFFECT name=v100-grouped active=0" in s for s in lines)


def test_init_arms_the_grouped_pass_after_the_launch_setup_and_it_is_on_by_default():
    src = inspect.getsource(X.V100Experts.__init__)
    assert src.index("self._setup_launch()") < src.index("self._setup_grouped()")
    body = inspect.getsource(X.V100Experts._setup_grouped) + inspect.getsource(X.V100Experts._grouped_takes)
    assert "os.environ" not in body and "getenv" not in body                  # on by default: no switch can turn it off (the named fallback is the only way out)


# ======================================================================================================================================
# the live words (K1d)
# ======================================================================================================================================
def test_grouped_fields_report_packs_per_lookup_us_per_pack_and_path(sim):
    x = make_experts(sim, FakeGrouped(sim), FakeLookup())
    x.pack_max.stats.copy_(torch.tensor([480, 1200, 48], dtype=torch.int64))      # 48 layer calls = one round of 48 layers
    words, fe = x.grouped_fields(compute_ms_p50=4.8, layers=48, rounds=256)
    assert "path=grouped" in words and "packs_per_layer=10.0" in words and "packs_per_lookup=0.400" in words and "grouped_layer_calls=48" in words
    assert "us_per_pack=10.00" in words                                           # 4.8 ms / (480 packs / 1 round) = 10 us
    assert fe.startswith("active=1 metric=us_per_pack path=grouped") and "rounds_on_grouped=1" in fe
    words2, _ = x.grouped_fields(compute_ms_p50=4.8, layers=48)                   # no new calls: deltas are zero
    assert "packs_per_layer=- " in words2 and "us_per_pack=-" in words2
    x.grouped = None
    w3, fe3 = x.grouped_fields(layers=48)
    assert "path=lookup" in w3 and fe3.startswith("active=0")


def test_peer_window_fields_carry_the_eager_counters_and_the_grouped_words(monkeypatch):
    seen = []
    p = object.__new__(P.V100Peer)
    p.rank, p.seat, p.stats = 3, 0, {"rounds": 256}
    p.g = type("G", (), {"layers_per_round": 48})()
    p.rclk = type("R", (), {"_v": {"compute": [4.0, 5.0, 6.0]}})()
    p.lib = type("L", (), {"grouped_fields": staticmethod(lambda **kw: (f"path=grouped packs_per_lookup=0.4 comp={kw['compute_ms_p50']} rounds={kw['rounds']}", "active=1 metric=us_per_pack path=grouped"))})()
    monkeypatch.setattr(P, "log", seen.append)
    monkeypatch.setattr(P.V100Peer, "_eager_fields", lambda self: "eager_rounds=0")
    out = p._window_fields()
    assert out == "eager_rounds=0 path=grouped packs_per_lookup=0.4 comp=5.0 rounds=256"
    assert seen == ["FEATURE-EFFECT name=v100-grouped rank=3 seat=0 active=1 metric=us_per_pack path=grouped"]
    p.lib = type("L", (), {})()                                                     # another form: nothing appended, nothing written
    seen.clear()
    assert p._window_fields() == "eager_rounds=0" and seen == []
    p.lib = type("L", (), {"grouped_fields": staticmethod(lambda **kw: 1 / 0)})()  # an instrument never stops the peer
    assert p._window_fields() == "eager_rounds=0"


# ======================================================================================================================================
# the library: source, build command, ABI wrapper
# ======================================================================================================================================
def test_grouped_sources_have_the_abi_attribution_and_the_makefile_targets():
    cu = open(LM.GROUPED_SRC).read()
    for sym in ("formhp_v100_grouped_abi", "formhp_v100_grouped_plan", "formhp_v100_grouped_w13", "formhp_v100_grouped_w2", "formhp_v100_grouped_reduce"):
        assert sym in cu
    ker = open(KER).read()
    assert "Apache-2.0" in ker and "1Cat-vLLM" in ker and "nvfp4_grouped_decode_sm70.cu" in ker
    for sym in ("plan_kernel", "grouped_w13_kernel", "grouped_w2_kernel", "grouped_reduce_kernel", "gridDim.y", "kMaxLookups = 2560"):
        assert sym in ker
    mk = open(os.path.join(CSRC, "Makefile")).read()
    assert "V100G_SO" in mk and "formhp_v100_grouped.cu" in mk and "V100G_SIM_SO" in mk and "formhp_v100_grouped_sim.cpp" in mk and "compute_70,code=sm_70" in mk
    assert LM.GROUPED_DEPS == (KER,)


def test_build_grouped_is_its_own_library_with_the_same_flags_cached_by_source_and_header_hash(monkeypatch, tmp_path):
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        open(cmd[cmd.index("-o") + 1], "wb").write(b"ELF")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    fake_nvcc = tmp_path / "nvcc"
    fake_nvcc.write_text("#!/bin/sh\n")
    monkeypatch.setenv("FLLIPER_V100_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("FLLIPER_V100_NVCC", str(fake_nvcc))
    monkeypatch.delenv(LM.ENV_GROUPED_SO, raising=False)
    monkeypatch.delenv(LM.ENV_SO, raising=False)
    monkeypatch.setattr(subprocess, "run", fake_run)
    so = LM.build_grouped()
    assert os.path.basename(so).startswith("libformhp_v100_grouped_sm70_") and so.endswith(".so") and len(calls) == 1
    cmd = " ".join(calls[0])
    for flag in ("-std=c++17", "-O2", "arch=compute_70,code=sm_70", "-Wno-deprecated-gpu-targets", "-Xptxas -Werror", "-Werror all-warnings", "-shared", "-Xcompiler -fPIC",
                 LM.GROUPED_SRC):
        assert flag in cmd, flag
    assert LM.build_grouped() == so and len(calls) == 1                       # cached
    lookup_so = LM.build()
    assert lookup_so != so and os.path.basename(lookup_so).startswith("libformhp_v100_moe_launch_sm70_") and len(calls) == 2   # the lookup library is separate
    # the kernel header is part of the hash: a changed header = a new library
    real_open = open

    def patched_open(path, mode="r", *a, **k):
        f = real_open(path, mode, *a, **k)
        if str(path) == KER and "b" in mode:
            return type("F", (), {"read": lambda self: f.read() + b"//x", "__enter__": lambda self: self, "__exit__": lambda self, *e: f.close()})()
        return f

    monkeypatch.setattr("builtins.open", patched_open)
    assert LM.build_grouped() != so
    monkeypatch.undo()
    monkeypatch.setenv(LM.ENV_GROUPED_SO, str(tmp_path / "missing.so"))
    with pytest.raises(LM.LaunchUnavailable):
        LM.build_grouped()


def test_grouped_lib_wrapper_passes_pointers_in_abi_order_and_maps_zero_stats_to_null(monkeypatch):
    class FnRec:
        def __init__(self, name, rec):
            self.name, self.rec, self.restype, self.argtypes = name, rec, None, None

        def __call__(self, *a):
            self.rec.append((self.name, a))
            return 0

    rec: list = []

    class FakeCDLL:
        def __init__(self, so):
            self.formhp_v100_grouped_abi = lambda: 1
            self.formhp_v100_grouped_abi.restype = None
            for n in ("plan", "w13", "w2", "reduce"):
                setattr(self, f"formhp_v100_grouped_{n}", FnRec(n, rec))

    monkeypatch.setattr(LM.C, "CDLL", FakeCDLL)
    monkeypatch.setattr(LM.GroupedLib, "_stream", staticmethod(lambda dev=None: 77))
    lib = LM.GroupedLib("x.so")
    t = {n: torch.zeros(4, dtype=torch.int32) for n in "abcdefghijk"}
    lib.plan(t["a"], t["b"], t["c"], t["d"], t["e"], t["f"], t["g"], t["h"], t["i"], 0, 32)
    lib.plan(t["a"], t["b"], t["c"], t["d"], t["e"], t["f"], t["g"], t["h"], t["i"], 123, 32)
    lib.w13(t["a"], t["b"], t["c"], t["d"], t["e"], t["f"], t["g"], t["h"], t["i"], True, 64, 32)
    lib.w2(t["a"], t["b"], t["c"], t["d"], t["e"], t["f"], t["g"], t["h"], t["i"], 64, 32)
    lib.reduce(t["a"], t["b"], t["c"], t["d"], 32)
    assert [r[0] for r in rec] == ["plan", "plan", "w13", "w2", "reduce"]
    assert rec[0][1][9] is None and rec[1][1][9] == 123 and rec[0][1][10] == 32 and rec[0][1][11] == 77
    assert rec[2][1][9:] == (1, 64, 32, 77) and rec[3][1][9:] == (64, 32, 77) and rec[4][1][4:] == (32, 77)
    assert rec[0][1][0] == t["a"].data_ptr() and rec[0][1][8] == t["i"].data_ptr()
    rec.clear()

    class BadCDLL(FakeCDLL):
        def __init__(self, so):
            super().__init__(so)
            self.formhp_v100_grouped_abi = lambda: 2
            self.formhp_v100_grouped_abi.restype = None

    monkeypatch.setattr(LM.C, "CDLL", BadCDLL)
    with pytest.raises(LM.LaunchUnavailable, match="grouped ABI 2 != 1"):
        LM.GroupedLib("x.so")


def test_on_line_names_min_t_packs_in_flight_and_the_fallback():
    s = LM.grouped_on_line("libg.so", "check ok", [8, 32, 64])
    assert s.startswith("FORMHP-V100-GROUPED ON min_t=32 packs_in_flight=64 lib=libg.so starts_per_layer=4") and "rows_on_grouped=32,64" in s and "check ok" in s
    assert LM.grouped_fallback_line("boom") == "FORMHP-V100-GROUPED FALLBACK lookup: boom"
    assert LM.GROUPED_MAX_LOOKUPS == 2560 == X.DECODE_WORK_MAX_TOKENS * K


def test_the_sim_and_the_launch_wrapper_agree_on_the_constants(sim):
    assert (sim.kPack, sim.kShards, sim.kLocalMax, sim.kMaxLookups, sim.kRoutes, sim.kExperts) == (8, 4, 128, LM.GROUPED_MAX_LOOKUPS, K, 512)
    assert sim.kLocalMax == X.MAX_EXPERTS_PER_LAYER


# ======================================================================================================================================
# K1e: the card stage exists (it cannot run here)
# ======================================================================================================================================
def test_the_scaling_stage_and_its_flags_are_in_the_gpu_test_tool():
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "tools", "v100", "v100_formats_gpu_test.py")
    if not os.path.exists(path):
        pytest.skip("tools/ not part of the synced test tree")
    src = open(path).read()
    ast.parse(src)
    for tok in ('@stage("scaling")', "--routing", "uniform512", "--scale-buckets", "--variants", "lookup,tm,grouped", "AT_PHYSICS", "IMPL_GAP", "n_regs", "n_spills",
                "GROUPED_MIN_T candidate", "prefill_into", "1.15", "decode_ladder"):
        assert tok in src, tok


# ======================================================================================================================================
# mutants: each must turn a check red
# ======================================================================================================================================
def all_sim_problems(S: Sim) -> List[str]:
    """The plan scenarios + the math scenarios, collected (not asserted): baseline [] , a mutant must leave something here."""
    probs: List[str] = []
    for name, ids, held in plan_scenarios():
        g2l, off = make_g2l(held)
        if name.startswith("256 rows"):
            continue
        probs += [f"{name}: {p}" for p in plan_problems(S.plan(ids, g2l, off), ids, g2l, off, S)]
    p, _ = run_sim_math(S, 0, 9, pif=2, seed=4)
    probs += p
    return probs


def test_baseline_of_the_mutant_oracle_is_clean(sim):
    assert all_sim_problems(sim) == []


@pytest.mark.parametrize("mut,why,caught_by", [(1, "kPack 9: the A operand has 8 rows", "outside 1..8"),
                                               (2, "plan without g2l: the global id as the slot", "lk_valid differs"),
                                               (3, "plan without the id < 0 guard (reads g2l[-1])", "lk_valid differs"),
                                               (4, "reduce ignores lk_valid", "reduce differs from the fixed-order sum"),
                                               (5, "W2 sums three quarters", "W2 over the four quarters differs")])
def test_mutant_is_red(mut, why, caught_by):
    probs = all_sim_problems(Sim(mut))
    assert probs, f"mutant {mut} ({why}) was NOT caught"
    assert any(caught_by in p for p in probs), f"mutant {mut} ({why}) is red, but not through '{caught_by}': {probs[:4]}"


def test_mutant_6_min_t_257_is_red():
    assert dispatch_problems(LM.GROUPED_MIN_T) == []
    assert dispatch_problems(257), "GROUPED_MIN_T = 257 was NOT caught"


FORBIDDEN_ATTRS = {"item", "cpu", "tolist", "synchronize", "numpy"}
FORBIDDEN_TORCH = {"empty", "zeros", "ones", "full", "empty_like", "zeros_like", "tensor", "arange", "randn", "rand", "clone"}


def graph_body_problems(src: str, names=("_run_grouped",)) -> List[str]:
    """No host sync and no allocation in the graph body of the grouped pass: neither ``.item()`` / ``.cpu()`` / ``.tolist()`` / ``synchronize`` nor a ``torch.<allocator>`` call."""
    probs: List[str] = []
    tree = ast.parse(textwrap.dedent(src))
    for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in names]:
        for n in ast.walk(fn):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
                if n.func.attr in FORBIDDEN_ATTRS:
                    probs.append(f"{fn.name}: .{n.func.attr}() (host sync)")
                if isinstance(n.func.value, ast.Name) and n.func.value.id == "torch" and n.func.attr in FORBIDDEN_TORCH:
                    probs.append(f"{fn.name}: torch.{n.func.attr}() (allocation)")
    return probs


def _grouped_branch_of_decode_into() -> str:
    src = textwrap.dedent(inspect.getsource(X.V100Experts.decode_into))
    fn = ast.parse(src).body[0]
    branch = next(n for n in fn.body if isinstance(n, ast.If) and "_grouped_takes" in ast.dump(n.test))
    return "def _branch():\n" + textwrap.indent(ast.get_source_segment(src, branch), "    ")


def test_ast_the_grouped_graph_body_has_no_sync_and_no_allocation():
    src = inspect.getsource(X.V100Experts._run_grouped)
    assert graph_body_problems(src, ("_run_grouped",)) == []
    assert graph_body_problems(_grouped_branch_of_decode_into(), ("_branch",)) == []
    # the wrapper's four starts are pure launches too
    assert graph_body_problems(inspect.getsource(LM.GroupedLib), ("plan", "w13", "w2", "reduce")) == []


def test_mutant_7_an_allocation_in_the_graph_body_is_red():
    src = inspect.getsource(X.V100Experts._run_grouped).replace("        T = wk.T\n", "        T = wk.T\n        scratch = torch.empty(T, 4)\n")
    assert "torch.empty" in src and graph_body_problems(src, ("_run_grouped",)), "an allocation in the graph body was NOT caught"
    src2 = inspect.getsource(X.V100Experts._run_grouped).replace("        T = wk.T\n", "        T = wk.T\n        n = int(pk.total.item())\n")
    assert graph_body_problems(src2, ("_run_grouped",)), "a host sync in the graph body was NOT caught"


def test_the_peer_modules_import_nothing_heavy():
    """einecode S2: the V100 peer runs the tree's modules under the lean hull (v100_rank.py), so the launch and experts modules may import tree modules -- but never a
    heavy / sm86-bound package (the hull's guard refuses them by name at run time; this is the static twin for the two modules this work touched)."""
    heavy = ("transformers", "sglang", "sgl_kernel", "flashinfer", "msgspec", "vllm")
    for mod in (LM, X):
        tree = ast.parse(open(mod.__file__).read())
        for n in ast.walk(tree):
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in n.names] + ([n.module] if isinstance(n, ast.ImportFrom) and n.module else [])
                assert not any(nm and nm.split(".")[0] in heavy for nm in names), (mod.__name__, names)
