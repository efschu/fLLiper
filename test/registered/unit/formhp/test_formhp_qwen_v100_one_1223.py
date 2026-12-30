# SPDX-License-Identifier: Apache-2.0
"""qwen-v100-1223 (FORMHP-V100-ONE): a V100's expert pass in ONE kernel start. CPU: the REAL kernel source over the host simulation (formhp_v100_one_sim.cpp), the REAL class V100Experts with a library that
runs it, and the kernel's own compile for sm_70 where a CUDA 12 nvcc lies.

  * the plan every block makes for itself: each lookup this card holds in exactly one place, by expert, eight a pack; foreign, masked and out-of-range ids nowhere; and it is the same one every time;
  * the numbers against a reference built from the weights' bits: few packs, more than a round of them, every number of warps a pack, both layouts, up to 64 rows; the card's own shape on some blocks;
  * the wait: all blocks at once, some of them late, two windows one behind the other; the counters stand at zero again;
  * the class: check, race, dispatch, the lines, every way it says no;
  * planted faults are found."""
from __future__ import annotations

import ctypes
import fcntl
import hashlib
import mmap
import os
import re
import subprocess
import sys
import tempfile
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_formhp_v100grouped_1110 as T0  # noqa: E402  -- the weights in the arena's layout, their FP32 matrices, the class without a card

from flliper.srt.layers.moe import formhp_v100_experts as X  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_launch as LM  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=300, suite="base-a-test-cpu")

T0.GEOM[7] = (128, 32)                                              # the simulation's small shape
SMALL, CARD = 7, 1
CSRC = os.path.dirname(LM.ONE_SRC)
SOURCES = ("formhp_v100_one_sim.cpp", "formhp_v100_grouped_sim.cpp", "formhp_v100_one_kernels.cuh", "formhp_v100_grouped_kernels.cuh", "formhp_host_sim.h", "formhp_door_common.h")


def _build(mut: int = 0) -> str:
    h = hashlib.sha256(f"mut={mut}".encode() + b"".join(open(os.path.join(CSRC, n), "rb").read() for n in SOURCES)).hexdigest()[:14]
    so = os.path.join(tempfile.gettempdir(), f"fl_v100o_sim_{h}.so")
    with open(so + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if not os.path.exists(so):
            tmp = f"{so}.tmp{os.getpid()}"
            r = subprocess.run(["g++", "-std=c++17", "-O1", "-fno-strict-aliasing", "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas", "-pthread", "-fPIC", "-shared", f"-DFORMHP_V100O_MUT={mut}", os.path.join(CSRC, SOURCES[0]),
                                "-o", tmp], capture_output=True, text=True, cwd=CSRC)
            assert r.returncode == 0, r.stderr[-3000:]
            os.replace(tmp, so)
    return so


def _lib(mut: int = 0):
    lib, vp, ci = ctypes.CDLL(_build(mut)), ctypes.c_void_p, ctypes.c_int
    lib.formhp_v100o_sim.argtypes = [ci, ci] + [vp] * 12 + [ci, vp, ci, vp, ci, vp]
    lib.formhp_v100o_sim_all.argtypes = [ci] + [vp] * 13 + [ci, vp]
    lib.formhp_v100o_sim_plan.argtypes = [vp, vp, ci, vp, vp, vp, vp]
    return lib


@pytest.fixture(scope="module")
def lib():
    return _lib()


def _ids(T, held, rng, share=0.4, junk=True):
    """Ten different ids a row, as a top-k gives them; with ``junk`` also the ones that are nobody's: masked rows (-1), 512 and beyond."""
    others = [e for e in range(512) if e not in held]
    ids = np.empty((T, 10), np.int32)
    for t in range(T):
        n = min(len(held), int((rng.random(10) < share).sum()))
        row = [*rng.choice(held, n, replace=False), *rng.choice(others, 10 - n, replace=False)]
        ids[t] = rng.permutation(row)
        if junk and t % 3 == 1:
            ids[t, rng.integers(10)] = rng.choice([-1, -3, 512, 600, 2 ** 20])
    if junk and T > 4:
        ids[T // 2] = -1
    return ids


def _local(ids, g2l, off):
    return np.array([g2l[off + e] if 0 <= e < 512 and 0 <= g2l[off + e] < 128 else -1 for e in ids.reshape(-1)])


# ---- the plan -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _plan(lib, ids, g2l, off):
    T = ids.shape[0]
    place, lookup, expert, count = (np.full(n, -9, np.int16) for n in (T * 10, T * 80, T * 10, T * 10))
    packs = lib.formhp_v100o_sim_plan(ids.ctypes.data, g2l.ctypes.data + 4 * off, T, *(a.ctypes.data for a in (place, lookup, expert, count)))
    return packs, place, lookup, expert, count


@pytest.mark.parametrize("T", [1, 8, 9, 23, 64])
def test_every_lookup_of_this_card_has_one_place_and_nobody_elses_has_any(lib, T):
    rng = np.random.default_rng(T)
    held = [5, 9, 17, 300, 41, 77, 511, 0]
    ids = _ids(T, held, rng, share=0.6)
    g2l, off = T0.make_g2l(held)
    g2l[off + 77] = 200                                              # beyond the view of 128 local experts: nobody's
    loc = _local(ids, g2l, off)
    packs, place, lookup, expert, count = _plan(lib, ids, g2l, off)
    asked = {e: np.flatnonzero(loc == e) for e in sorted(set(loc[loc >= 0]))}
    assert packs == sum(-(-len(v) // 8) for v in asked.values())
    assert (place[loc < 0] == -1).all() and len(set(place[loc >= 0])) == (loc >= 0).sum()
    for i in np.flatnonzero(loc >= 0):
        p, r = divmod(int(place[i]), 8)
        assert p < packs and expert[p] == loc[i] and r < count[p] and lookup[p * 8 + r] == i
    for e, lk in asked.items():
        assert sorted(count[p] for p in range(packs) if expert[p] == e) == sorted([8] * (len(lk) // 8) + ([len(lk) % 8] if len(lk) % 8 else []))
    again = _plan(lib, ids, g2l, off)
    assert again[0] == packs and all(np.array_equal(a, b) for a, b in zip(again[1:], (place, lookup, expert, count)))


def test_no_hit_makes_no_pack(lib):
    g2l, off = T0.make_g2l([5, 9])
    assert _plan(lib, np.full((8, 10), -1, np.int32), g2l, off)[0] == 0 and _plan(lib, np.arange(100, 180, dtype=np.int32).reshape(8, 10), g2l, off)[0] == 0


# ---- the numbers --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _window(geom, T, held, seed, share, interleaved, junk=True):
    ar = T0.Arena(geom, len(held), seed)
    rng = np.random.default_rng(seed + 50)
    ids = _ids(T, held, rng, share, junk)
    w = (rng.random((T, 10)) + 0.05).astype(np.float32)
    h = torch.from_numpy((rng.standard_normal((T, ar.H)) * 0.5).astype(np.float32)).bfloat16()
    g2l, off = T0.make_g2l(held)
    loc = _local(ids, g2l, off)
    x16 = h.to(torch.float16).float().numpy()
    routed = T0.ref_w2(ar, T0.ref_w13(ar, x16, loc, interleaved), loc)
    ref = (routed.reshape(T, 10, ar.H).astype(np.float64) * w[:, :, None]).sum(1)
    return types.SimpleNamespace(ar=ar, ids=ids, w=w, h=h.view(torch.int16).numpy().view(np.uint16).copy(), g2l=g2l, off=off, loc=loc, ref=ref, T=T, il=int(interleaved),
                                 inter=np.full((T * 10, 4 * ar.IQ), 0x7E00, np.uint16), out=np.full((T, ar.H), np.nan, np.float32))      # NaN wherever nobody writes


def _args(q):
    a = q.ar
    return [q.ids.ctypes.data, q.w.ctypes.data, q.g2l.ctypes.data + 4 * q.off, q.h.ctypes.data, *(x.ctypes.data for x in (a.w13, a.c13, a.g13, a.w2, a.c2, a.g2, q.inter))]


def _run(lib, q, geom=0, first=None, second=None):
    blocks = q.ar.H // 32
    first, second = np.asarray(range(blocks) if first is None else first, np.int32), np.asarray(range(blocks) if second is None else second, np.int32)
    packs = ctypes.c_int(-1)
    assert lib.formhp_v100o_sim(geom, q.il, *_args(q), q.out.ctypes.data, q.T, first.ctypes.data, len(first), second.ctypes.data, len(second), ctypes.byref(packs)) == 0
    cols = np.concatenate([np.arange(b * 32, b * 32 + 32) for b in second])
    return packs.value, _error(q.out[:, cols], q.ref[:, cols])


def _error(got, ref):
    if not np.isfinite(got).all():
        return float("inf")
    n = np.linalg.norm(ref, axis=1)
    return float((np.linalg.norm(got - ref, axis=1) / np.maximum(n, max(n.mean(), 1e-12))).max())


CASES = {  # name: rows, experts on the card, share of the lanes, interleaved, packs at least / at the most
    "one row": (1, 3, 0.9, False, 1, 3), "a session's rows": (8, 6, 0.3, False, 2, 6), "two warps a pack": (8, 8, 0.6, True, 5, 8), "one warp a pack": (9, 14, 0.9, False, 9, 16),
    "more than a round": (17, 20, 0.95, False, 17, 60), "a wide window": (64, 24, 0.5, True, 33, 80)}


@pytest.mark.parametrize("case", CASES)
def test_the_numbers_are_those_of_the_weights_bits(lib, case):
    T, held, share, il, least, most = CASES[case]
    q = _window(SMALL, T, list(range(3, 3 + 7 * held, 7)), 11 + T + held, share, il)
    packs, err = _run(lib, q)
    assert least <= packs <= most and err < 3e-3, (packs, err)
    none = [t for t in range(T) if (q.loc.reshape(T, 10)[t] < 0).all()]
    assert (q.out[none] == 0).all()                                 # a row nobody asked this card for: nought, not what was there


def test_the_cards_own_shape_on_two_packs(lib):
    """2560 x 640 as 80 blocks: the twenty pieces of each pack by their own blocks, then some of the output tiles."""
    q = _window(CARD, 3, [5, 9], 4, 0.99, False, junk=False)
    packs, err = _run(lib, q, geom=1, first=range(40), second=(0, 33, 79))
    assert packs == 2 and err < 3e-3, (packs, err)


# ---- the wait --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _at_once(lib, q, late, words):
    late = np.asarray(late, np.int32)
    assert lib.formhp_v100o_sim_all(q.il, *_args(q), words.ctypes.data, q.out.ctypes.data, q.T, late.ctypes.data) == 0
    return _error(q.out, q.ref)


@pytest.mark.parametrize("late", [(0, 0, 0, 0), (150, 0, 0, 0), (0, 0, 80, 160)])
def test_all_blocks_at_once_whoever_is_late(lib, late):
    words = np.zeros(2, np.int32)
    for seed, T, share in ((3, 8, 0.4), (4, 1, 0.1), (5, 8, 0.0), (6, 9, 0.9)):      # one window behind the other, one of them without a hit: the counters start at nought each time
        q = _window(SMALL, T, [3, 10, 17, 24, 31, 38, 45], seed, share, False)
        assert _at_once(lib, q, late, words) < 3e-3 and words.tolist() == [0, 0], seed


# ---- nothing beyond a field's end ----------------------------------------------------------------------------------------------------------------------------------------------------------------
def _at_the_edge(a: np.ndarray, cut: int = 0) -> np.ndarray:
    """A copy of ``a`` that ends where a locked page begins (pd-v100's bench does the same); ``cut`` bytes of it already behind the edge."""
    page = mmap.PAGESIZE
    room = -(-(a.nbytes - cut) // page) * page
    m = mmap.mmap(-1, room + page)
    base = ctypes.addressof(ctypes.c_char.from_buffer(m))
    assert ctypes.CDLL(None, use_errno=True).mprotect(ctypes.c_void_p(base + room), ctypes.c_size_t(page), 0) == 0
    v = np.frombuffer(m, a.dtype, (a.nbytes - cut) // a.itemsize, room - (a.nbytes - cut))
    v[:] = a.reshape(-1)[: v.size]
    KEEP.append(m)
    return v


KEEP = []


def _edge(cut: int) -> int:
    """Every field of a window ends at a locked page: a read or a write behind it ends the process. ``cut``: the last bytes of the scratch lie behind it, so that it must."""
    lib = _lib()
    for T, held, share in ((1, 2, 0.9), (8, 6, 0.4), (17, 20, 0.95), (64, 24, 0.5)):
        q = _window(SMALL, T, list(range(3, 3 + 7 * held, 7)), 70 + T, share, False)
        q.ids[-1, -1] = 3                                             # the last lookup is a hit: its scratch row is the field's last
        q = types.SimpleNamespace(**{**q.__dict__, "ids": _at_the_edge(q.ids), "w": _at_the_edge(q.w), "g2l": _at_the_edge(q.g2l[q.off:]), "off": 0, "h": _at_the_edge(q.h), "inter": _at_the_edge(q.inter, cut),
                                     "out": _at_the_edge(q.out), "ar": types.SimpleNamespace(H=q.ar.H, **{n: _at_the_edge(getattr(q.ar, n)) for n in ("w13", "c13", "g13", "w2", "c2", "g2")})})
        first = np.arange(4, dtype=np.int32)
        packs = ctypes.c_int(-1)
        lib.formhp_v100o_sim(0, 0, *_args(q), q.out.ctypes.data, T, first.ctypes.data, 4, first.ctypes.data, 4, ctypes.byref(packs))
        assert np.isfinite(q.out).all() and packs.value > 0
    print("INSIDE", flush=True)
    return 0


@pytest.mark.parametrize("cut,inside", [(0, True), (64, False)], ids=["all fields whole", "the scratch cut short"])
def test_no_read_and_no_write_behind_the_end_of_a_field(lib, cut, inside):
    r = subprocess.run([sys.executable, os.path.abspath(__file__), "edge", str(cut)], capture_output=True, text=True, timeout=400)
    assert (r.returncode == 0 and "INSIDE" in r.stdout) if inside else r.returncode < 0, (r.returncode, r.stderr[-600:])


def _twice(lib, tries=1):
    """Rows that name an expert up to ten times (no top-k does): every naming counts with its own weight."""
    worst = 0.0
    for k in range(tries):
        q = _window(SMALL, 9, [3, 10, 17], 90 + k, 0.5, False)
        q.ids[:, ::2], q.ids[4] = 10, 3
        q.loc = _local(q.ids, q.g2l, q.off)
        x16 = torch.from_numpy(q.h.view(np.int16)).view(torch.bfloat16).to(torch.float16).float().numpy().reshape(9, -1)
        q.ref = (T0.ref_w2(q.ar, T0.ref_w13(q.ar, x16, q.loc, False), q.loc).reshape(9, 10, -1).astype(np.float64) * q.w[:, :, None]).sum(1)
        worst = max(worst, _run(lib, q)[1])
    return worst


def test_an_expert_named_twice_in_a_row_counts_twice(lib):
    assert _twice(lib, 2) < 3e-3


@pytest.mark.parametrize("mut,what", [(1, "the ninth row of an expert"), (2, "the last quarter"), (3, "a pack of a later round"), (4, "nobody waits"), (5, "an expert named twice")])
def test_a_planted_fault_is_found(mut, what):
    bad = _lib(mut)
    if mut == 5:
        assert not _twice(bad, 6) < 3e-3, what
        return
    if mut == 4:
        q = _window(SMALL, 8, [3, 10, 17, 24], 3, 0.6, False)
        assert not _at_once(bad, q, (200, 0, 0, 0), np.zeros(2, np.int32)) < 3e-3, what
        return
    q = {1: lambda: _window(SMALL, 17, [3, 10], 8, 0.99, False, junk=False), 2: lambda: _window(SMALL, 8, list(range(3, 60, 7)), 8, 0.7, False), 3: lambda: _window(SMALL, 17, list(range(3, 143, 7)), 8, 0.95, False)}[mut]()
    assert not _run(bad, q)[1] < 3e-3, what


# ---- the kernel for the card -------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_it_compiles_for_the_card_as_the_server_builds_it(tmp_path):
    nvcc = next((p for p in (os.environ.get("FLLIPER_V100_NVCC", ""), LM.NVCC_DEFAULT, "/usr/local/cuda-12.9/bin/nvcc") if p and os.path.isfile(p)), None)
    if nvcc is None:
        pytest.skip("no nvcc of CUDA 12 (13 knows no sm_70)")
    r = subprocess.run([nvcc, *LM.NVCC_FLAGS, "-Xptxas", "-v", LM.ONE_SRC, "-o", str(tmp_path / "one.so")], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    used = [int(m) for m in re.findall(r"one_kernel.*?Used (\d+) registers", r.stderr + r.stdout, re.S)]
    assert len(used) == 2 and max(used) <= 128 and re.findall(r"(\d+) bytes spill stores", r.stderr + r.stdout) and "spill" in r.stderr + r.stdout   # 512 threads of a block share 65 536 registers
    assert set(re.findall(r"(\d+) bytes spill stores", r.stderr + r.stdout)) == {"0"}


# ---- the class ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
class _One:
    """The library, a window's result out of the reference the class checks against, times what the test says; ``wrong`` spoils one row."""

    so = "/cache/fake_one.so"

    def __init__(self, x, wrong=None, leaves=(0, 0)):
        self.x, self.wrong, self.leaves, self.calls = x, wrong, leaves, []

    def run(self, ids, topk_w, g2l_row, h, v, inter, words, out, interleaved, tokens):
        self.calls.append(tokens)
        out.copy_(self.x._fp32_reference(0, list(T0.HELD), h, ids, topk_w))
        if self.wrong is not None and len(self.calls) == self.wrong:
            out[0, :8] += out[0].abs().max() + 1.0
        words[0], words[1] = self.leaves


@pytest.fixture
def stand(monkeypatch):
    """V100Experts on the CPU (test_formhp_v100grouped_1110.make_experts) with a card of 80 multiprocessors played around it."""
    x = T0.make_experts(None, lookup=T0.FakeLookup(), ladder=(1, 2, 8, 16, 32, 64, 128))
    x.said = []
    x.log = x.said.append
    x.dev = types.SimpleNamespace(type="cuda")
    here = torch.device("cpu")
    for name in ("zeros", "full"):
        monkeypatch.setattr(torch, name, (lambda real: lambda *a, **k: real(*a, **{**k, **({"device": here} if k.get("device") is x.dev else {})}))(getattr(torch, name)))
    monkeypatch.setattr(torch.Tensor, "to", (lambda real: lambda self, *a, **k: self if a and a[0] is x.dev else real(self, *a, **k))(torch.Tensor.to))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda *a: None)
    sms = [80]
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda d: types.SimpleNamespace(multi_processor_count=sms[0]))
    monkeypatch.delenv(LM.ENV_ONE, raising=False)
    x.sms, x.lib = sms, _One(x)
    monkeypatch.setattr(LM, "open_one_lib", lambda log=None: x.lib)
    monkeypatch.setattr(X, "load_launch", lambda: LM)
    return x


def _raced(monkeypatch, wins):
    monkeypatch.setattr(X.V100Experts, "_race_one", lambda self, rungs: (self.one_us.update({8: (54.0, 24.0)}), frozenset(r for r in rungs if r in wins))[1])


def test_it_serves_the_rungs_it_won_and_says_so(stand, monkeypatch):
    _raced(monkeypatch, {1, 2, 8, 16})
    stand._setup_one()
    line = stand.said[-1]
    assert line.startswith("FORMHP-V100-ONE ON at rows 1..2, 8, 16: one start a layer instead of four") and "8 rows 54.0 -> 24.0" in line and "check ok against FP32" in line
    ref, stand.lib.calls = stand._fp32_reference, []
    for T, one in ((8, True), (32, False)):
        gen = torch.Generator().manual_seed(T)
        h, ids, w = X.V100Experts._routes(stand, 0, T, gen, share=0.3)
        assert all(len(set(r)) == len(r) for r in ids.tolist() if -1 not in r)
        got = stand._one_takes(stand.work_for(T), h, ids, w)
        assert got is one and stand.launch_starts(T) == (1 if one else 4)
        if one:
            out = stand.decode_into(stand.work_for(T), 0, h, ids, w)
            assert stand.lib.calls == [8] and torch.allclose(out, ref(0, list(T0.HELD), h, ids, w))
    h, ids, w = X.V100Experts._routes(stand, 0, 8, torch.Generator().manual_seed(1), share=0.3)
    assert not stand._one_takes(stand.work_for(8), h.float(), ids, w) and not stand._one_takes(stand.work_for(8), h, ids.long(), w)


@pytest.mark.parametrize("why", ["switched off", "a smaller card", "a row is wrong", "the counters stand", "no library"])
def test_every_way_it_says_no_leaves_the_four_starts(stand, monkeypatch, why):
    _raced(monkeypatch, {1, 2, 8, 16, 32, 64})
    if why == "switched off":
        monkeypatch.setenv(LM.ENV_ONE, "0")
    elif why == "a smaller card":
        stand.sms[0] = 72
    elif why == "a row is wrong":
        stand.lib.wrong = 4                                          # the third window of the check (the first call is the warm-up)
    elif why == "the counters stand":
        stand.lib.leaves = (0, 3)
    else:
        monkeypatch.setattr(LM, "open_one_lib", lambda log=None: (_ for _ in ()).throw(LM.LaunchUnavailable("nvcc not found")))
    stand._setup_one()
    word = {"switched off": "OFF: FLLIPER_FORMHP_V100_ONE=0", "a smaller card": "OFF: 72 multiprocessors, 80 blocks", "a row is wrong": "FALLBACK four starts: V100ExpertsError: one-start pass",
            "the counters stand": "counters [0, 3] (0, 0 expected)", "no library": "FALLBACK four starts: LaunchUnavailable: nvcc not found"}[why]
    assert word in stand.said[-1] and stand.one is None and not stand.one_rungs and stand.launch_starts(8) == 4
    h, ids, w = X.V100Experts._routes(stand, 0, 8, torch.Generator().manual_seed(1), share=0.3)
    assert not stand._one_takes(stand.work_for(8), h, ids, w)


def test_all_takes_every_rung_without_a_race(stand, monkeypatch):
    monkeypatch.setenv(LM.ENV_ONE, "all")
    monkeypatch.setattr(X.V100Experts, "_race_one", lambda self, rungs: pytest.fail("timed"))
    stand._setup_one()
    assert stand.one_rungs == frozenset(t for t in stand.work if t <= 64) and 128 not in stand.one_rungs and "not timed (all)" in stand.said[-1]


def test_the_race_gives_a_rung_to_the_faster_one(stand, monkeypatch):
    """The real race with a card played: the four starts 30 us + 4 a row's hit, the one start 12 us + 5; events tell the time of the graph that ran."""
    now, took = [0.0], []

    class Graph:
        def replay(self):
            now[0] += self.us / 1000.0

    class Event:
        def __init__(self, **k):
            pass

        def record(self):
            self.t = now[0]

        def elapsed_time(self, other):
            return other.t - self.t

    import contextlib

    @contextlib.contextmanager
    def graph(g, **k):
        took.append([])
        yield
        g.us = sum(took[-1])

    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "graph", graph)
    slow_from = 48

    def pass_(self, wk, layer, h, ids, w):
        one = wk.T in self.one_rungs
        assert ids.shape == (wk.T, 10) and all(len(set(r)) == 10 for r in ids.tolist())
        took[-1].append((12.0 + (60.0 if wk.T >= slow_from else 0.0)) if one else 30.0)

    monkeypatch.setattr(X.V100Experts, "decode_into", pass_)
    stand.one, stand.one_us = stand.lib, {}
    rungs = sorted(t for t in stand.work if t <= 64)
    won = X.V100Experts._race_one(stand, rungs)
    assert won == frozenset(r for r in rungs if r <= 32) and stand.one_us[8] == pytest.approx((30.0, 12.0)) and stand.one_us[64] == pytest.approx((30.0, 72.0))
    assert all(len(t) == 24 for t in took)


def test_the_words_of_the_switch_and_the_order_of_the_set_up():
    import inspect

    assert [LM.one_mode({LM.ENV_ONE: v}) for v in ("", "1", "0", "off", "all", "ALL")] == ["1", "1", "0", "0", "all", "all"] and LM.one_mode({}) == "1"
    src = inspect.getsource(X.V100Experts.__init__)
    assert src.index("self._setup_grouped()") < src.index("self._setup_one()")
    assert X._ranges([1, 2, 3, 8, 16, 17]) == "1..3, 8, 16..17" and X._ranges([]) == ""


if __name__ == "__main__":
    sys.exit(_edge(int(sys.argv[2])) if sys.argv[1:2] == ["edge"] else pytest.main([__file__, "-q"]))
