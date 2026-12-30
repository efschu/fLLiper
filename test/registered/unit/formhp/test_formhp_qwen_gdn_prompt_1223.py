# SPDX-License-Identifier: Apache-2.0
"""qwen-uebertrag-1223 (FORMHP-GDN-PROMPT): the linear mixer of a prompt pass through Basalt's kernels (jit_kernel/gdn_prompt_basalt, layers/gdn_prompt).

No card here. The kernels' own PTX, built by nvcc for sm_120, runs in flliper.test.ptx_emulator (plus the few instructions below), against the step-by-step FP64 form of the same arithmetic:
  * a request's rows off the 16-token grid after a carried state and three rows before: every normed row, the state behind the last one, nothing written outside the outputs;
  * the same rows cut where a state is kept: the same result, the kept state the one a shorter slice ends with;
  * the driver (the model's real forward, metadata and state pool layouts): two requests of a pass, kept states, the conv's window, who goes the new way and who does not;
  * the boot's verdict: passed, refused by name, timed;
  * MUTANTS of the source are caught: Basalt's own order of the value heads, a decay that is forgotten, a conv window off by one, a cut that starts at the wrong chunk.
"""
from __future__ import annotations

import contextlib
import functools
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import types
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.jit_kernel import gdn_prompt_basalt as K  # noqa: E402
import test_formhp_qwen_turn_cut_1223 as turn  # noqa: E402
from flliper.srt.model_executor.forward_context import ForwardContext, forward_context  # noqa: E402
from ptx_more_1223 import More  # noqa: E402
from test_formhp_qwen_turn_cut_1223 import _env as turn_env  # noqa: E402,F401 -- the fixture: the server's track grid

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=240, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


def _nvcc():
    for c in (shutil.which("nvcc"), os.path.join(os.environ.get("CUDA_HOME", ""), "bin", "nvcc"), "/usr/local/cuda/bin/nvcc"):
        if c and os.path.isfile(c):
            return c
    return None


def _tvm_includes():
    import tvm_ffi.libinfo as li

    return [li.find_include_path(), li.find_dlpack_include_path()]


class _Stop(Exception):
    pass


def _plan(arch=(12, 0)):
    import tvm_ffi.cpp as cpp

    from flliper.jit_kernel import utils as ju

    got = {}

    def fake(name, **kw):
        got.update(kw)
        raise _Stop()

    fn = getattr(K._jit_gdn_prompt_module, "__wrapped__", K._jit_gdn_prompt_module)
    with tempfile.TemporaryDirectory(prefix="gdn-tvm-") as cache, mock.patch.dict(os.environ, {"TVM_FFI_CACHE_DIR": cache}), mock.patch.object(cpp, "load_inline", fake), \
            ju.override_jit_cuda_arch(*arch):
        with contextlib.suppress(_Stop):
            fn()
    assert "cuda_sources" in got, "load_jit never reached the compiler"
    return got


def _build(mode, change=None, arch=(12, 0)):
    plan = _plan(arch)
    src = "\n".join(plan["cuda_sources"]) + "\n"
    with tempfile.TemporaryDirectory(prefix="gdn-nvcc-") as d:
        cuh = pathlib.Path(re.search(r'#include "([^"]+gdn_prompt_basalt\.cuh)"', src).group(1))
        if change is not None:
            text = cuh.read_text(encoding="utf-8")
            new = change(text)
            assert new != text, "the mutation found nothing to change"
            cu2 = pathlib.Path(d) / "gdn_prompt_basalt.cuh"
            cu2.write_text(new, encoding="utf-8")
            src = src.replace(str(cuh), str(cu2))
        cu, out = pathlib.Path(d) / "cuda.cu", pathlib.Path(d) / "out"
        cu.write_text(src, encoding="utf-8")
        cmd = [_nvcc(), mode, str(cu), "-o", str(out), "-Xcompiler", "-fPIC", f"-arch=sm_{arch[0]}{arch[1]}"] + (["-Xptxas", "-v"] if mode == "-c" else []) \
            + list(plan.get("extra_cuda_cflags", [])) + ["-I" + str(pathlib.Path(i).resolve()) for i in _tvm_includes() + list(plan.get("extra_include_paths", []))]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
        assert p.returncode == 0, f"nvcc rc={p.returncode}\n{(p.stdout + p.stderr)[-3000:]}"
        return out.read_text(encoding="utf-8") if mode == "-ptx" else p.stdout + p.stderr


needs_nvcc = pytest.mark.skipif(not _nvcc(), reason="needs nvcc (compile only, no device)")


@functools.lru_cache(maxsize=8)
def _ptx(mutant=None):
    return _build("-ptx", change=None if mutant is None else (lambda t: MUTANTS[mutant](t)))


class Gdn(More):
    """The instructions of these kernels the interpreter does not know: a warp's shift, the 8 x 8 transpose of half words, the TF32 product, an arrival that waits for the thread's own copies."""

    OURS = re.compile(r"^(shfl\.sync\.(?:up|idx)|movmatrix|cp\.async\.mbarrier|fence\.mbarrier|mma\.\S*m16n8k8\.|add\.rz|cvt\.rn\.f32\.s32|cvt\.f32\.bf16|div\.rn\.f32)")
    MINE = re.compile(More.MINE.pattern + "|" + OURS.pattern)

    def _mbarrier(self, f, o, val, address, put, m, nt, bars, sleep, pc, p):
        op = self.ops[int(f[2])] if f[1] == "more" else ""
        if not self.OURS.match(op):
            return super()._mbarrier(f, o, val, address, put, m, nt, bars, sleep, pc, p)
        ln = np.arange(nt)
        w, g, t = ln // 32 * 32, (ln % 32) // 4, ln % 4
        if op.startswith("fence"):
            return None
        if op.startswith("cp.async.mbarrier"):                                                  # the copies are complete at once: an arrival like any other
            return super()._mbarrier(["mbarrier", "arrive", "shared"], ["_", o[0]], val, address, put, m, nt, bars, sleep, pc, p)
        if op.startswith("shfl"):                                                               # d|p = a of lane - b where that lane exists and takes part, else a unchanged, p false
            d, _, flag = o[0].partition("|")
            by, a, mask = val(o[2], "u32").astype(np.int64), val(o[1], "u32"), val(o[4], "u32")
            clamp = val(o[3], "u32")
            split, bound = (clamp >> np.uint32(8)) & np.uint32(31), clamp & np.uint32(31)
            if ".idx." in op:                                                                   # lane b of the group of ``width`` lanes this one is in
                at = w + (((ln % 32) & split.astype(np.int64)) | (by & bound.astype(np.int64) & ~split.astype(np.int64) & 31))
                put(d, a[at], m)
                if flag:
                    put(flag, np.ones(nt, np.bool_), m)
                return None
            low = ((ln % 32) & split.astype(np.int64)) | (bound.astype(np.int64) & ~split.astype(np.int64) & 31)
            src = ln % 32 - by
            ok = src >= low
            at = w + np.where(ok, src, ln % 32)
            assert ((mask[m] >> (ln[m] % 32).astype(np.uint32)) & 1).all()
            put(d, a[at], m)
            if flag:
                put(flag, ok, m)
            return None
        if op.startswith("movmatrix"):
            a, r = val(o[1], "u32"), np.zeros(nt, np.uint32)
            for h in (0, 1):                                                                    # lane (g, t) gets A[2 t + h][g]; A[i][j] lies in lane 4 i + j / 2, half j % 2
                src = w + 4 * (2 * t + h) + g // 2
                r |= ((a[src] >> (np.uint32(16) * (g % 2).astype(np.uint32))) & np.uint32(0xFFFF)) << np.uint32(16 * h)
            put(o[0], r, m)
            return None
        if op.startswith("mma"):
            reg = [[x.strip() for x in q.strip("{} ").split(",")] for q in o]
            tf = lambda tok: (val(tok, "u32") & np.uint32(0xFFFFE000)).view(np.float32).astype(np.float64)  # noqa: E731
            nw = nt // 32
            A, B = np.zeros((nw, 16, 8)), np.zeros((nw, 8, 8))
            for i in range(4):                                                                  # reg i: row g + 8 (i & 1), inner t + 4 (i >> 1)
                A[ln // 32, g + 8 * (i & 1), t + 4 * (i >> 1)] = tf(reg[1][i])
            for i in range(2):                                                                  # reg i: inner t + 4 i, column g
                B[ln // 32, t + 4 * i, g] = tf(reg[2][i])
            P = np.einsum("wik,wkj->wij", A, B)
            for q in range(4):
                put(reg[0][q], (val(reg[3][q], "f32").astype(np.float64) + P[ln // 32, g + 8 * (q >> 1), 2 * t + (q & 1)]).astype(np.float32), m)
            return None
        if op.startswith("add.rz"):
            a, b = val(o[1], "f32"), val(o[2], "f32")
            x = a.astype(np.float64) + b.astype(np.float64)
            y = x.astype(np.float32)
            put(o[0], np.where(np.abs(y.astype(np.float64)) > np.abs(x), np.nextafter(y, np.float32(0)), y), m)
        elif op == "cvt.f32.bf16":
            put(o[0], (val(o[1], "u16").astype(np.uint32) << np.uint32(16)).view(np.float32), m)
        elif op.startswith("cvt"):
            put(o[0], val(o[1], "s32").astype(np.float32), m)
        else:                                                                                   # div.rn.f32
            with np.errstate(all="ignore"):
                put(o[0], (val(o[1], "f32").astype(np.float64) / val(o[2], "f32").astype(np.float64)).astype(np.float32), m)
        return None


# ---- operands and buffers ------------------------------------------------------------------------------------------------------------------------------------------
GUARD = 256
EPS = 1e-6


def _in(t):
    return t.contiguous().view(torch.uint8).numpy().reshape(-1).copy()


def _out(nbytes):
    return np.full(int(nbytes) + GUARD, 0xAB, np.uint8)


def _take(buf, shape, dt):
    assert (buf[-GUARD:] == 0xAB).all(), "written behind an output"
    return torch.from_numpy(buf[:-GUARD].copy()).view(dt).view(*shape).clone()


def _case(rows, seed=0):
    g = torch.Generator().manual_seed(seed)
    n = lambda *s: torch.randn(*s, generator=g, dtype=torch.float32)  # noqa: E731
    return dict(qkvz=(n(rows, K.QKV + K.V) * torch.exp(0.5 * n(1, K.QKV + K.V))).to(torch.bfloat16), ba=(n(rows, 2 * K.HV) * 2).to(torch.bfloat16), hist=n(K.QKV, 3).to(torch.bfloat16).float(),
                state=n(K.HV, K.S, K.S) * 0.2, w=n(K.QKV, 4) * 0.4 + torch.tensor([0.0, 0.0, 0.1, 0.8]), a_log=n(K.HV) * 0.5 - 3.0, dt=n(K.HV) - 2.0, gamma=n(K.S) * 0.2 + 1.0)


class _Ptx:
    """The three launches in the interpreter, in place of the launchers of jit_kernel/gdn_prompt_basalt (same arguments)."""

    def __init__(self, mutant=None):
        self.ptx, self.log = _ptx(mutant), []

    def prepare(self, qkv, hist, a, b, w, a_log, dt, work):
        rows, chunks = int(qkv.shape[0]), -(-int(qkv.shape[0]) // K.CHUNK)
        assert a.stride(0) == b.stride(0)
        bufs = {"QKV": self._rows(qkv), "HIST": _in(hist), "A": self._rows(a), "B": self._rows(b), "W": _in(w), "AL": _in(a_log), "DT": _in(dt), "qk": _out(K.HK * chunks * 8192),
                "ctl": _out(K.HV * chunks * 2304)}
        self._run("gdn_prepare_kernel", (K.HK * chunks, 1), 256, ["HIST", "QKV", qkv.stride(0), "W", "A", "B", a.stride(0), "AL", "DT", K.L2_EPS, rows, "qk", "ctl"], bufs)
        work[:] = torch.from_numpy(np.concatenate([bufs["qk"][:-GUARD], bufs["ctl"][:-GUARD]]))
        self.log.append(("prepare", rows))

    def recur(self, qkv, hist, w, work, at, total, state, y):
        rows, chunks = int(qkv.shape[0]), -(-int(total) // K.CHUNK)
        packed = work.numpy()
        cut = K.HK * chunks * 8192
        st = np.concatenate([_in(state), np.full(GUARD, 0xAB, np.uint8)])
        bufs = {"QKV": self._rows(qkv), "HIST": _in(hist), "W": _in(w), "QK": packed[:cut].copy(), "CTL": packed[cut:].copy(), "state": st, "y": _out(rows * K.V * 2)}
        self._run("gdn_chunk_kernel", (K.HV * 4, 1), 160, ["state", "HIST", "QKV", qkv.stride(0), "W", "QK", "CTL", at // K.CHUNK, chunks, "y", rows], bufs, 4 * (8192 + 2176 + 1024) + 64)
        state.copy_(_take(bufs["state"], state.shape, torch.float32))
        y.copy_(_take(bufs["y"], (rows, K.V), torch.bfloat16))
        self.log.append(("recur", at, rows))

    def norm(self, y, z, gamma, eps, silu, out):
        rows = int(y.shape[0])
        bufs = {"Z": self._rows(z), "G": _in(gamma), "Y": _in(y), "out": _out(rows * K.V * 2)}
        self._run(f"gdn_out_norm_token_kernelI13__nv_bfloat16Lb{int(silu)}E", (rows, 1), 512, ["Z", z.stride(0), "G", eps, "Y", "out"], bufs)
        out.copy_(_take(bufs["out"], (rows, K.V), torch.bfloat16))
        self.log.append(("norm", rows))

    @staticmethod
    def _rows(t):
        """A strided [rows, cols] view with everything between its rows, from its first element on."""
        n = (int(t.shape[0]) - 1) * t.stride(0) + int(t.shape[1])
        return _in(t.as_strided((n,), (1,)))

    def _run(self, entry, grid, threads, args, bufs, dyn=0):
        before = {k: v.copy() for k, v in bufs.items() if k.isupper()}
        Gdn(self.ptx, entry).run(grid, threads, args, bufs, dynamic_shared=dyn)
        for k, v in before.items():
            assert (bufs[k] == v).all(), f"operand {k} written"


@pytest.fixture
def ptx(monkeypatch):
    k = _Ptx()
    for n in ("prepare", "recur", "norm"):
        monkeypatch.setattr(K, n, getattr(k, n))
    return k


def _mixer_run(c, cuts=(), silu=True, k=None):
    from flliper.srt.layers import gdn_prompt as gp

    rows = int(c["qkvz"].shape[0])
    w = gp.Weights(c["w"], c["a_log"], c["dt"], c["gamma"], EPS, silu)
    st, y, kept = c["state"].clone(), torch.empty((rows, K.V), dtype=torch.bfloat16), []
    gp.slice_(w, c["qkvz"], c["ba"], c["hist"], st, list(cuts), lambda j: kept.append(st.clone()), y)
    out = torch.empty((rows, K.V), dtype=torch.bfloat16)
    K.norm(y, c["qkvz"][:, K.QKV:], w.gamma, w.eps, w.silu, out)
    return out, st, kept


def _want(c, rows=None, silu=True):
    q, ba = c["qkvz"][:rows], c["ba"][:rows]
    n, _y, st = K.reference(q, (ba[:, :K.HV], ba[:, K.HV:]), c["hist"], c["w"], c["a_log"], c["dt"], c["state"], c["gamma"], EPS, silu)
    z = q[:, K.QKV:].double().view(-1, K.HV, K.S)
    gate = (z * torch.sigmoid(z) if silu else torch.sigmoid(z)).abs() * c["gamma"].double()
    return n, st, gate.reshape(n.shape)


def _rounded(c, silu=True):
    """Today's form of the same rows: the conv's q / k / v and the normed q / k stored as BF16 (the chunk rule's inputs), everything behind them exact. -> its error, as :func:`_far` gives it."""
    import torch.nn.functional as F

    bf = lambda t: t.to(torch.bfloat16).double()  # noqa: E731
    rows = int(c["qkvz"].shape[0])
    x = torch.cat((c["hist"].double().t(), c["qkvz"][:, :K.QKV].double()))
    acc = sum(c["w"].double()[:, j][None] * x[j: j + rows] for j in range(4))
    act = bf(acc * torch.sigmoid(acc))
    q, k, v = act[:, :2048].view(rows, 16, 128), act[:, 2048:4096].view(rows, 16, 128), act[:, 4096:].view(rows, 48, 128)
    q, k = (bf(t / torch.sqrt((t * t).sum(-1, keepdim=True) + K.L2_EPS)) for t in (q, k))
    g = torch.exp(-torch.exp(c["a_log"].double())[None] * F.softplus(c["ba"][:, K.HV:].double() + c["dt"].double()[None]))
    beta, st, of, out = torch.sigmoid(c["ba"][:, :K.HV].double()), c["state"].double().clone(), torch.arange(K.HV) // 3, []
    for t in range(rows):
        kt, qt = k[t][of], q[t][of]
        st = st * g[t][:, None, None]
        st = st + (beta[t][:, None] * (v[t] - torch.einsum("hvk,hk->hv", st, kt)))[:, :, None] * kt[:, None, :]
        out.append(torch.einsum("hvk,hk->hv", st, qt) * K.S ** -0.5)
    y, z = bf(torch.stack(out)), c["qkvz"][:, K.QKV:].double().view(rows, K.HV, K.S)
    n = y / torch.sqrt((y * y).mean(-1, keepdim=True) + EPS) * c["gamma"].double() * (z * torch.sigmoid(z) if silu else torch.sigmoid(z))
    want, want_st, gate = _want(c, silu=silu)
    return _far(bf(n.reshape(rows, K.V)), st, want, want_st, gate)


def _far(got, st, want, want_st, gate):
    """(the worst and the mean error of a normed value, in the size of a normed value (1) times its gate, the state's error in itself)"""
    e = (got.double() - want).abs() / gate.clamp_min(1e-3)
    return float(e.max()), float(e.mean()), float((st.double() - want_st).norm() / want_st.norm())


LIMIT = (0.1, 6e-3, 5e-3)


@needs_nvcc
def test_the_kernels_compile_for_the_5090_and_name_what_they_need():
    said = _build("-c")
    assert "gdn_chunk_kernel" in said and "gdn_prepare_kernel" in said and set(re.findall(r"(\d+) bytes spill", said)) <= {"0"}
    with mock.patch.object(torch.cuda, "get_device_capability", lambda d: (8, 6)):
        assert "8.6" in K.unfit(torch.device("cuda"), 16, 48, 128, 128, 4)
    with mock.patch.object(torch.cuda, "get_device_capability", lambda d: (12, 0)):
        assert K.unfit(torch.device("cuda"), 16, 48, 128, 128, 4) is None and "32 value heads" in K.unfit(torch.device("cuda"), 16, 32, 128, 128, 4)


@needs_nvcc
@pytest.mark.parametrize("silu", [True, False])
def test_a_requests_rows_and_its_state_are_those_of_the_step_by_step_form(ptx, silu):
    c = _case(37, seed=3)
    got, st, _ = _mixer_run(c, silu=silu)
    want, want_st, gate = _want(c, silu=silu)
    (worst, mean, state), (rw, rm, rs) = _far(got, st, want, want_st, gate), _rounded(c, silu)
    print("worst", worst, rw, "mean", mean, rm, "state", state, rs)
    assert worst < LIMIT[0] and mean < LIMIT[1] and state < LIMIT[2]
    assert mean <= 2.0 * rm and state <= 2.0 * rs                                              # of the size today's chain has from its BF16 operands alone


@needs_nvcc
def test_a_cut_for_a_kept_state_changes_nothing(ptx):
    c = _case(53, seed=4)
    whole, st, _ = _mixer_run(c)
    got, st2, kept = _mixer_run(c, cuts=(16, 48))
    assert [x for x in ptx.log if x[0] == "recur"][-3:] == [("recur", 0, 16), ("recur", 16, 32), ("recur", 48, 5)]
    assert torch.equal(got, whole) and torch.equal(st, st2)                                   # the same chunks in the same order
    for n, k in zip((16, 48), kept):
        _n, half, _g = _want(c, n)
        assert float((k.double() - half).norm() / half.norm()) < LIMIT[2]


MUTANTS = {
    "the value heads in Basalt's order": lambda t: t.replace("head = qh * G + j;", "head = qh + j * HK;"),
    "the state keeps no decay": lambda t: t.replace("const float decay = p.prefix[CK - 1];", "const float decay = 1.0f;"),
    "the conv's window one row late": lambda t: t.replace("const int row = g - 3 + i;", "const int row = g - 2 + i > 15 ? 15 : g - 2 + i;"),
    "a cut starts at the first chunk's packets": lambda t: t.replace("* stride + first;   // ADAPTED: value head h reads key head h / G", "* stride;"),
    "z read one head to the left": lambda t: t.replace("const In* zr = z + t * ldz + head * S;", "const In* zr = z + t * ldz + (head ? head - 1 : 0) * S;"),
}


@needs_nvcc
@pytest.mark.parametrize("mutant", list(MUTANTS))
def test_a_mutant_of_the_source_is_caught(monkeypatch, mutant):
    k = _Ptx(mutant)
    for n in ("prepare", "recur", "norm"):
        monkeypatch.setattr(K, n, getattr(k, n))
    c = _case(21, seed=5)
    got, st, _ = _mixer_run(c, cuts=(16,))
    want, want_st, gate = _want(c)
    got = _far(got, st, want, want_st, gate)
    print(mutant, got)
    assert not all(x < y for x, y in zip(got, LIMIT)), got


# ---------------------------------------------------------------------------------------------------------------------
# the driver: the real backend's metadata, the pool's layouts, the boot's verdict (the three launches as the step-by-step form)
# ---------------------------------------------------------------------------------------------------------------------
class _Steps:
    """prepare / recur / norm in torch, one token after the other: what a driver may rely on, no more."""

    def __init__(self, shift=0):
        self.ab, self.log, self.shift = {}, [], shift

    def prepare(self, qkv, hist, a, b, w, a_log, dt, work):
        assert int(work.data_ptr()) % 256 == 0 and int(work.numel()) == K.work_bytes(int(qkv.shape[0]))
        self.ab[int(work.data_ptr())] = (a.clone(), b.clone(), a_log, dt)
        self.log.append(("prepare", int(qkv.shape[0])))

    def recur(self, qkv, hist, w, work, at, total, state, y):
        a, b, a_log, dt = self.ab[int(work.data_ptr())]
        n = int(qkv.shape[0])
        assert at % 16 == 0 and at + n <= total == int(a.shape[0]) and hist.dtype == torch.float32 and hist.is_contiguous()
        z = torch.zeros((n, K.V), dtype=torch.bfloat16)
        _n, out, st = K.reference(torch.cat((qkv, z), 1), (b[at: at + n], a[at: at + n]), hist, w, a_log, dt, state, torch.ones(K.S), EPS, True, dtype=torch.float32)
        state.copy_(st)
        y.copy_(out)
        self.log.append(("recur", int(at), n))

    def norm(self, y, z, gamma, eps, silu, out):
        t, g = y.float().view(-1, K.HV, K.S), z.float().reshape(-1, K.HV, K.S)
        n = t / torch.sqrt((t * t).mean(-1, keepdim=True) + eps) * gamma * (g * torch.sigmoid(g) if silu else torch.sigmoid(g))
        out.copy_(n.roll(self.shift, 0).reshape(out.shape))


@pytest.fixture
def steps(monkeypatch):
    from flliper.srt.layers import gdn_prompt as gp

    k = _Steps()
    for n in ("prepare", "recur", "norm"):
        monkeypatch.setattr(K, n, getattr(k, n))
    monkeypatch.setattr(gp, "PromptState", type("PromptState", (), dict(ok=None, why="", cells=[], launches=0, short=0, few=None, chained=0)))
    monkeypatch.delenv(gp.ENV, raising=False)
    return k


def _mixer(c):
    from flliper.srt.layers.attention.fla.layernorm_gated import RMSNorm

    norm = RMSNorm(K.S, eps=EPS, dtype=torch.bfloat16)
    norm.weight.data.copy_(c["gamma"])
    return types.SimpleNamespace(norm=norm, attn=types.SimpleNamespace(
        layer_id=0, conv_weights=c["w"].to(torch.bfloat16), bias=None, activation="silu", A_log=c["a_log"], dt_bias=c["dt"], num_q_heads=K.HK, num_k_heads=K.HK, num_v_heads=K.HV, head_q_dim=K.S,
        head_k_dim=K.S, head_v_dim=K.S, q_dim=K.HK * K.S, k_dim=K.HK * K.S, v_dim=K.V))


def _world(reqs, turns, track, seed=7):
    """The real backend (its metadata with the pass's own tracks and the turn's), a pool in the model's layouts."""
    rows = sum(n for _p, n in reqs)
    c = _case(rows, seed)
    c["w"] = c["w"].to(torch.bfloat16).float()
    c["gamma"] = c["gamma"].to(torch.bfloat16).float()
    pool = turn.Pool(reqs)
    g = torch.Generator().manual_seed(seed + 1)
    pool.conv = (torch.randn(turn.SLOTS, K.QKV, 3, generator=g)).to(torch.bfloat16)
    pool.ssm = torch.randn(turn.SLOTS, K.HV, K.S, K.S, generator=g) * 0.2
    be, fb = turn._backend(pool), turn._batch(reqs, turns, track)
    with forward_context(ForwardContext(attn_backend=be)):
        be.init_forward_metadata(fb)
    return c, pool, be, fb


def _after(c, pool0, reqs, r, n):
    """The conv window and the state of request ``r`` after ``n`` rows of the pass, step by step."""
    at = sum(m for _p, m in reqs[:r])
    hist = pool0.conv[5 + r].float() * (1.0 if reqs[r][0] > 0 else 0.0)
    q, ba = c["qkvz"][at: at + n], c["ba"][at: at + n]
    _n, y, st = K.reference(q, (ba[:, :K.HV], ba[:, K.HV:]), hist, c["w"], c["a_log"], c["dt"], pool0.ssm[5 + r], c["gamma"], EPS, True)
    return q[-3:, :K.QKV].t(), st, _n


def test_two_requests_of_a_pass_find_their_states_and_leave_them_and_the_kept_ones(turn_env, steps):  # noqa: F811
    from flliper.srt.layers import gdn_prompt as gp

    reqs = [(0, 330), (128, 260)]                                                                # a new request (no window before it) and one that goes on
    c, pool, be, fb = _world(reqs, turns=[(0, 192), (1, 128 + 64)], track=[True, True])
    before = types.SimpleNamespace(conv=pool.conv.clone(), ssm=pool.ssm.clone())
    md = be.forward_metadata
    assert sorted(md.track_h_cuts) == [(0, 192), (0, 320), (1, 64), (1, 256)] and len(md.track_h_cuts) == md.track_ssm_h_src.numel()
    chunks = [(330 - 1) // 64 + 1, (260 - 1) // 64 + 1]
    assert [r * chunks[0] + n // 64 for r, n in md.track_h_cuts] == md.track_ssm_h_src.tolist()  # the host's list names the card's
    out = gp.serve(_mixer(c), c["qkvz"], c["ba"], fb, be, [330, 260])
    assert out.shape == (590, K.V) and out.dtype == torch.bfloat16
    near = lambda a, b: float((a.double() - b.double()).norm() / b.double().norm()) < 2e-3  # noqa: E731
    at = 0
    for r, (_p, n) in enumerate(reqs):
        win, st, normed = _after(c, before, reqs, r, n)
        assert torch.equal(pool.conv[5 + r], win) and near(pool.ssm[5 + r], st)
        assert float((out[at: at + n].double() - normed).norm() / normed.norm()) < 5e-3          # rounded to bf16 twice, before and behind the norm
        at += n
    for slot, r, n in [(20, 0, 320), (21, 1, 256), (30, 0, 192), (31, 1, 64)]:
        win, st, _ = _after(c, before, reqs, r, n)
        assert torch.equal(pool.conv[slot], win) and near(pool.ssm[slot], st), slot
    rest = [i for i in range(turn.SLOTS) if i not in (5, 6, 20, 21, 30, 31)]
    assert torch.equal(pool.ssm[rest], before.ssm[rest]) and torch.equal(pool.conv[rest], before.conv[rest])
    assert [x for x in steps.log if x[0] == "recur"] == [("recur", 0, 192), ("recur", 192, 128), ("recur", 320, 10), ("recur", 0, 64), ("recur", 64, 192), ("recur", 256, 4)]


def test_a_pass_that_ends_on_a_kept_state_copies_the_last_one(turn_env, steps):  # noqa: F811
    from flliper.srt.layers import gdn_prompt as gp

    reqs = [(64, 256)]
    c, pool, be, fb = _world(reqs, turns=[], track=[True])
    assert be.forward_metadata.track_h_cuts == [] and be.forward_metadata.track_ssm_final_src.tolist() == [5]
    assert gp.serve(_mixer(c), c["qkvz"], c["ba"], fb, be, [256]) is not None
    assert torch.equal(pool.ssm[20], pool.ssm[5]) and torch.equal(pool.conv[20], pool.conv[5])


def test_who_goes_the_new_way(turn_env, steps, monkeypatch):  # noqa: F811
    from flliper.srt import formhp_pf2b_switches as sw
    from flliper.srt.layers import gdn_prompt as gp

    reqs = [(64, 300)]
    c, pool, be, fb = _world(reqs, turns=[], track=[False])
    m, seen = _mixer(c), []
    monkeypatch.setattr(gp, "decide", lambda *a: (seen.append(1), setattr(gp.PromptState, "ok", True), setattr(gp.PromptState, "cells", [gp.Cell(300, 10.0, 5.0), gp.Cell(9000, 5.0, 10.0)])))
    go = lambda q=c["qkvz"], b=c["ba"], f=fb: gp.maybe(m, q, b, f)  # noqa: E731
    with forward_context(ForwardContext(attn_backend=be)):
        assert go() is None and not seen                                                         # rows in host memory
        monkeypatch.setattr(gp, "_on_card", lambda t: True)
        assert go(c["qkvz"][:200], c["ba"][:200]) is None and not seen                           # rows that are not the batch's
        few = gp.ONE_ROWS - 1
        assert go(c["qkvz"][:few], c["ba"][:few], types.SimpleNamespace(extend_seq_lens_cpu=[few])) is None and not seen      # a handful
        two = types.SimpleNamespace(extend_seq_lens_cpu=[200, 100])
        assert go(f=two) is None and not seen                                                    # a short request among others
        assert go() is not None and seen == [1] and gp.PromptState.launches == 1
        monkeypatch.setattr(gp.PromptState, "cells", [gp.Cell(300, 5.0, 10.0)])
        assert go() is None                                                                      # measured slower at this width
        monkeypatch.setenv(gp.ENV, "1")
        assert go() is not None
        monkeypatch.setenv(gp.ENV, "0")
        assert go() is None
        monkeypatch.delenv(gp.ENV)
        monkeypatch.setattr(gp.PromptState, "cells", [])
        be.forward_metadata.track_h_cuts = [(0, 64)]
        be.forward_metadata.has_mamba_track_mask, be.forward_metadata.track_ssm_h_src = True, torch.zeros(2)
        kept = pool.ssm.clone()
        assert go() is None and torch.equal(pool.ssm, kept)                                      # a kept state nobody named on the host: untouched
        monkeypatch.setattr(gp.PromptState, "ok", False)
        assert go() is None
    assert gp.ENV in sw.NAMES and seen == [1]


@pytest.mark.parametrize("reqs", [[(128, 700), (0, 64)], [(0, 36), (64, 600)], [(64, 5), (128, 800), (0, 1)], [(128, 2), (64, 530)]], ids=lambda r: "+".join(str(n) for _p, n in r))
def test_a_wide_pass_goes_through_the_kernels_however_few_rows_one_of_its_requests_has(turn_env, steps, monkeypatch, caplog, reqs):  # noqa: F811
    """main-1226: the last piece of a long prompt took the first page of the next one along, and those 64 rows sent all 16 082 through today's chain, which keeps 100 to 140 KiB a row more; nobody had booked them.
    Every request finds its state and leaves it, also one with fewer rows than the conv's window looks back. MUTANTS: the bound of 256 rows a request (nothing goes the new way); the window taken from the rows
    before it (the neighbour's) for one of two rows."""
    from flliper.srt.layers import gdn_prompt as gp

    c, pool, be, fb = _world(reqs, turns=[], track=[False] * len(reqs))
    monkeypatch.setattr(gp, "_on_card", lambda t: True)
    monkeypatch.setattr(gp.PromptState, "ok", True)
    monkeypatch.setattr(gp.PromptState, "few", True)
    before = types.SimpleNamespace(conv=pool.conv.clone(), ssm=pool.ssm.clone())
    with forward_context(ForwardContext(attn_backend=be)):
        out = gp.maybe(_mixer(c), c["qkvz"], c["ba"], fb)
    assert out is not None and gp.PromptState.launches == len(reqs) and gp.PromptState.chained == 0
    at = 0
    for r, (p, n) in enumerate(reqs):
        win, st, normed = _after(c, before, reqs, r, n)
        if n < 3:                                                                                # its last three inputs reach back behind its own rows, never into the request in front of it
            win = torch.cat((before.conv[5 + r][:, n:] * (1 if p > 0 else 0), win[:, -n:]), dim=1) if win.shape[1] >= n else win
        assert torch.equal(pool.conv[5 + r].float(), win.float()), f"request {r}: the window it leaves"
        assert float((pool.ssm[5 + r].double() - st.double()).norm() / st.double().norm()) < 2e-3
        assert float((out[at: at + n].double() - normed).norm() / normed.norm()) < 5e-3
        at += n


def test_who_keeps_a_pass_of_several_with_todays_chain(turn_env, steps, monkeypatch, caplog):  # noqa: F811
    """Few rows a request on average: a launch of its own for each would cost more than it saves. A slice shorter than the boot could prove: said aloud, its memory is not in the books. The switch at 256: as before."""
    from flliper.srt.layers import gdn_prompt as gp

    st = gp.PromptState
    monkeypatch.delenv(gp.ONE_ENV, raising=False)
    monkeypatch.setattr(st, "ok", True)
    monkeypatch.setattr(st, "few", True)
    assert gp.takes([16018, 64]) and gp.takes([5885, 55, 54, 57]) and gp.takes([16122, 6]) and gp.takes([300]) and not gp.takes([])
    assert not gp.takes([200, 100]) and not gp.takes([60] * 8) and gp.takes([256, 256]) and not gp.takes([600, 0])
    monkeypatch.setattr(st, "few", False)
    assert gp.takes([16018, 64]) and gp.takes([8000, gp.ONE_ROWS]) and not gp.takes([8000, gp.ONE_ROWS - 1])
    monkeypatch.setenv(gp.ONE_ENV, "256")
    for proven in (False, True):                                                                 # .. whatever the boot has proven
        monkeypatch.setattr(st, "few", proven)
        assert not gp.takes([16018, 64]) and not gp.takes([16018, 255]) and gp.takes([16018, 256]) and not gp.takes([255]) and gp.takes([256])
    monkeypatch.setattr(st, "few", False)
    monkeypatch.delenv(gp.ONE_ENV)
    reqs = [(128, 600), (0, 7)]
    c, pool, be, fb = _world(reqs, turns=[], track=[False, False])
    monkeypatch.setattr(gp, "_on_card", lambda t: True)
    kept = pool.ssm.clone()
    with forward_context(ForwardContext(attn_backend=be)), caplog.at_level("INFO"):
        assert gp.maybe(_mixer(c), c["qkvz"], c["ba"], fb) is None and torch.equal(pool.ssm, kept)
        assert st.chained == 1 and "a pass of 607 rows goes through today's chain, the shortest of its 2 requests has 7" in caplog.text and caplog.records[-1].levelname == "WARNING"
        # the start's first prompt pass has such a one in it: the look at both ways comes first, and its verdict counts for this very pass
        monkeypatch.setattr(st, "ok", None)
        monkeypatch.setattr(st, "few", None)
        looked = []
        monkeypatch.setattr(gp, "decide", lambda *a: (looked.append(1), setattr(st, "ok", True), setattr(st, "few", False)))
        assert gp.maybe(_mixer(c), c["qkvz"], c["ba"], fb) is None and torch.equal(pool.ssm, kept) and looked == [1] and st.chained == 2
        monkeypatch.setattr(st, "few", True)
        assert gp.maybe(_mixer(c), c["qkvz"], c["ba"], fb) is not None and st.chained == 2


@needs_nvcc
@pytest.mark.parametrize("rows", [1, 2, 5, 15, 17])
def test_the_kernels_compute_a_handful_of_rows_as_exactly(ptx, rows):
    """What a request of a few rows beside a long one asks of them: less than one chunk of 16, and one row behind it."""
    c = _case(rows, seed=100 + rows)
    got, st, _ = _mixer_run(c)
    want, want_st, gate = _want(c)
    own, own_st = K.rounded(c["qkvz"], (c["ba"][:, :K.HV], c["ba"][:, K.HV:]), c["hist"], c["w"], c["a_log"], c["dt"], c["state"], c["gamma"], EPS, True)
    err = lambda r: float(((r.double() - want) / (want.abs() + gate)).pow(2).mean().sqrt())  # noqa: E731
    far = lambda s: float((s.double() - want_st).norm() / want_st.norm())  # noqa: E731
    print("rows", err(got) / err(own), "state", far(st) / far(own_st))
    assert err(got) <= 1.005 * err(own) and far(st) <= 1.005 * far(own_st)


@pytest.mark.parametrize("rows,takes", [(31, False), (32, True), (45, True), (183, True)])
def test_a_short_question_alone_goes_the_new_way_and_finds_and_leaves_its_state(turn_env, steps, monkeypatch, rows, takes):  # noqa: F811
    """qwen-1224: a pass of one request from ONE_ROWS on -- the whole way through the backend's metadata and pool, against the same rows inside a long request's (test_two_requests_.. holds that one)."""
    from flliper.srt.layers import gdn_prompt as gp

    c, pool, be, fb = _world([(64, rows)], turns=[], track=[False])
    monkeypatch.setattr(gp, "_on_card", lambda t: True)
    monkeypatch.setattr(gp.PromptState, "ok", True)
    monkeypatch.setattr(gp.PromptState, "cells", [])
    before = pool.ssm.clone()
    with forward_context(ForwardContext(attn_backend=be)):
        got = gp.maybe(_mixer(c), c["qkvz"], c["ba"], fb)
    assert (got is not None) == takes and torch.equal(pool.ssm, before) == (not takes)
    if takes:
        assert got.shape[0] == rows and torch.isfinite(got.float()).all()


@pytest.mark.parametrize("says,rows,takes", [(None, 45, True), ("256", 45, False), ("256", 255, False), ("256", 256, True), ("100", 99, False), ("100", 100, True), ("9999", 256, True), ("1", 31, False), ("junk", 32, True)])
def test_from_how_many_rows_on_a_question_alone_goes_the_new_way_is_a_switch(turn_env, steps, monkeypatch, caplog, says, rows, takes):  # noqa: F811
    """qwen-1224 (every group has a switch of its own): 256 = as before; never under the shortest slice the boot's self-test holds, never over what every request needs."""
    from flliper.srt import formhp_pf2b_switches as sw
    from flliper.srt.layers import gdn_prompt as gp

    monkeypatch.delenv(gp.ONE_ENV, raising=False) if says is None else monkeypatch.setenv(gp.ONE_ENV, says)
    c, pool, be, fb = _world([(64, rows)], turns=[], track=[False])
    monkeypatch.setattr(gp, "_on_card", lambda t: True)
    monkeypatch.setattr(gp.PromptState, "ok", True)
    monkeypatch.setattr(gp.PromptState, "cells", [])
    before = pool.ssm.clone()
    with forward_context(ForwardContext(attn_backend=be)), caplog.at_level("INFO"):
        got = gp.maybe(_mixer(c), c["qkvz"], c["ba"], fb)
    assert (got is not None) == takes and torch.equal(pool.ssm, before) == (not takes) and gp.ONE_ENV in sw.NAMES
    assert (f"a question of {rows} rows alone" in caplog.text) == (takes and rows < gp.MIN_ROWS)     # the log says that the rule acts, and only then


# ---- today's chain and the verdict -----------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def chain(monkeypatch):
    """The Triton kernels of today's chain in torch, behind the names the driver calls them by (the backend's own)."""
    from flliper.srt.layers.attention.fla import layernorm_gated as lg
    from flliper.srt.layers.attention.linear import gdn_backend as gb

    bf = lambda t: t.to(torch.bfloat16)  # noqa: E731

    def conv(x, w, bias, *, activation, conv_states, has_initial_state, cache_indices, query_start_loc, seq_lens_cpu):
        assert x.shape[0] == K.QKV and bias is None and activation == "silu" and bool(has_initial_state[0]) and query_start_loc.tolist() == [0, x.shape[1]] and seq_lens_cpu == [x.shape[1]]
        seq = torch.cat((conv_states[0].float(), x.float()), 1)
        acc = sum(w[:, j].float()[:, None] * seq[:, j: j + x.shape[1]] for j in range(4))
        return bf(acc * torch.sigmoid(acc))

    def split(x, nq, nk, nv, dq, dk, dv):
        t = x.shape[0]
        return x[:, :2048].reshape(1, t, nq, dq), x[:, 2048:4096].reshape(1, t, nk, dk), x[:, 4096:].reshape(1, t, nv, dv)

    def gates(a_log, a, b, dt):
        return (-torch.exp(a_log) * torch.nn.functional.softplus(a.float() + dt.float()))[None], torch.sigmoid(b.float())[None]

    def extend(*, q, k, v, g, beta, ssm_states, cache_indices, query_start_loc):
        q, k = (bf(t.float() / torch.sqrt((t.float() ** 2).sum(-1, keepdim=True) + 1e-6)).float() for t in (q, k))
        st, of, out = ssm_states[0], torch.arange(K.HV) // 3, []
        for t in range(q.shape[1]):
            kt, qt = k[0, t][of], q[0, t][of]
            st = st * torch.exp(g[0, t])[:, None, None]
            st = st + (beta[0, t][:, None] * (v[0, t].float() - torch.einsum("hvk,hk->hv", st, kt)))[:, :, None] * kt[:, None, :]
            out.append(torch.einsum("hvk,hk->hv", st, qt) * K.S ** -0.5)
        ssm_states[0] = st
        return bf(torch.stack(out))[None], None, None

    monkeypatch.setattr(gb, "causal_conv1d_fn", conv)
    monkeypatch.setattr(gb, "fused_qkv_split_gdn_prefill", split, raising=False)                 # the backend imports it on a card only; the Qwen's rows are wider than it takes
    monkeypatch.setattr(gb, "fused_gdn_gating", gates)

    def norm(self, x, z=None):
        t, g = x.float(), z.float().reshape(x.shape)
        return bf(t / torch.sqrt((t * t).mean(-1, keepdim=True) + self.eps) * self.weight.float() * (g * torch.sigmoid(g)))

    monkeypatch.setattr(lg.RMSNorm, "forward", norm)
    return extend


def test_the_boot_holds_both_ways_against_the_exact_form_and_times_them(turn_env, steps, chain, monkeypatch, caplog):  # noqa: F811
    from flliper.srt.layers import formhp_card_timer as ct
    from flliper.srt.layers import gdn_prompt as gp
    from flliper.srt.layers import hc_read_prompt as hp

    c, pool, be, fb = _world([(0, 300)], turns=[], track=[False])
    be.kernel_dispatcher.extend = chain
    m = _mixer(c)
    monkeypatch.setattr(gp, "TESTS", ((37, 0), (85, 48)))
    assert min(n for n, _c in gp.FEW_TESTS) == 1 and max(n for n, _c in gp.FEW_TESTS) < gp.ONE_ROWS and {n % 16 for n, _c in gp.FEW_TESTS} - {0}
    monkeypatch.setattr(gp, "TIME_ROWS", (64,))
    monkeypatch.setattr(K, "unfit", lambda *a: None)
    monkeypatch.setattr(hp, "_formb_peer", lambda: False)
    monkeypatch.setattr(ct, "TorchCard", lambda dev: "card")
    monkeypatch.setattr(gp, "_room", lambda dev: 1 << 40)
    ran = []
    monkeypatch.setattr(ct, "launch_us", lambda fn, card, reps, warmup: (fn(), ran.append(card), 30.0 / len(ran))[2])
    with forward_context(ForwardContext(attn_backend=be)), caplog.at_level("INFO", logger=gp.logger.name):
        gp.decide(m, c["qkvz"], c["ba"])
    assert gp.PromptState.ok is True and ran == ["card"] * 2 and [(x.rows, x.new) for x in gp.PromptState.cells] == [(64, True)]
    assert "self-test PASSED" in caplog.text and "rows=64 today 0.030 ms new 0.015 -> NEW" in caplog.text
    assert gp.PromptState.few is True and f"slices below {gp.ONE_ROWS} rows PASSED" in caplog.text
    said = re.search(r"2 slices of 37 .. 85 rows, errors: rows=(\S+) largest=(\S+) state=(\S+); an exact computation with the same roundings rows=(\S+) largest=(\S+) state=(\S+) \(allowed 1.02 times\); "
                     r"today's chain rows=(\S+)", caplog.text)
    assert said and all(0.0 < float(v) < 1.0 for v in said.groups())                             # figures, not an infinite one that lets everything pass


# ---- how exact it must be (qwen-v100-1223) ----------------------------------------------------------------------------------------------------------------------------
@needs_nvcc
@pytest.mark.parametrize("rows, silu", [(37, False), (48, True)])
def test_the_kernels_are_as_exact_as_their_own_roundings_let_them_be(ptx, rows, silu):
    """The kernels' PTX beside K.rounded: the same errors to a thousandth, and after one chunk the same state but for FP32's noise -- nothing they round is missing in it."""
    c = _case(rows, seed=rows)
    got, st, _ = _mixer_run(c, silu=silu)
    want, want_st, gate = _want(c, silu=silu)
    own, own_st = K.rounded(c["qkvz"], (c["ba"][:, :K.HV], c["ba"][:, K.HV:]), c["hist"], c["w"], c["a_log"], c["dt"], c["state"], c["gamma"], EPS, silu)
    err = lambda r: float(((r.double() - want) / (want.abs() + gate)).pow(2).mean().sqrt())  # noqa: E731
    far = lambda s: float((s.double() - want_st).norm() / want_st.norm())  # noqa: E731
    print("rows", err(got) / err(own), "state", far(st) / far(own_st))
    assert 0.999 < err(got) / err(own) < 1.001 and 0.999 < far(st) / far(own_st) < 1.001
    c = {k: v[:16] if k in ("qkvz", "ba") else v for k, v in c.items()}
    _got, one, _ = _mixer_run(c, silu=silu)
    _o, own_one = K.rounded(c["qkvz"], (c["ba"][:, :K.HV], c["ba"][:, K.HV:]), c["hist"], c["w"], c["a_log"], c["dt"], c["state"], c["gamma"], EPS, silu)
    # FP32's noise, and what it turns over: a value within that noise of the border between two bf16 steps, about one in 2^15, goes to the other side. The roundings themselves are at 1e-3 here
    assert float((one.double() - own_one).norm() / own_one.norm()) < 5e-5


SMALL = {
    "q and k rounded once more": ("q, k = (bf(t / torch.sqrt((t * t).sum(-1, keepdim=True) + L2_EPS)) for t in (q, k))",
                                  "q, k = (bf(bf(3.0 * bf(t / torch.sqrt((t * t).sum(-1, keepdim=True) + L2_EPS))) / 3.0) for t in (q, k))"),
    "the state cut, not rounded": ("pre, sb = cum.exp(), bf(st)", "pre, sb = cum.exp(), torch.where(bf(st).abs() > st.abs(), bf(st) * (1 - 2.0 ** -8), bf(st))"),
    "the output rounded once more": ("@ tf(d)) * S ** -0.5)", "@ tf(d)) * S ** -0.5 * 1.5) / 1.5"),
    "a decay off by 1/1024": ("st = st * pre[:, -1][:, None, None]", "st = st * (1 - 2.0 ** -10) * pre[:, -1][:, None, None]"),
}


@pytest.mark.parametrize("what", [None, *SMALL])
def test_the_boot_refuses_a_kernel_that_is_a_little_less_exact(turn_env, steps, chain, monkeypatch, what):  # noqa: F811
    """The self-test over a kernel that rounds where the real one rounds (K.rounded itself, what the test above holds the real one to) and over the same with one small thing wrong."""
    import inspect
    import textwrap

    from flliper.srt.layers import gdn_prompt as gp

    src, space = textwrap.dedent(inspect.getsource(K.rounded)), dict(vars(K))
    if what:
        old, new = SMALL[what]
        assert src.count(old) == 1, old
        src = src.replace(old, new)
        if what == "the output rounded once more":
            src = src.replace("out.append(bf((pre", "out.append(bf(bf((pre")
            src = src.replace("* 1.5) / 1.5.permute", "* 1.5) / 1.5).permute") if "* 1.5) / 1.5.permute" in src else src
    exec(compile(src, "a kernel", "exec"), space)  # noqa: S102 -- this file's own source with one place changed
    c, last = _case(64), {}

    def slice_(w, qkvz, ba, hist, st, cuts, keep, y):
        way = lambda n: space["rounded"](qkvz[:n], (ba[:n, :K.HV], ba[:n, K.HV:]), hist, w.conv, w.a_log, w.dt, before, w.gamma, w.eps, w.silu)  # noqa: E731
        before = st.clone()
        for j, cut in enumerate(cuts):
            st.copy_(way(cut)[1])
            keep(j)
        rows, end = way(int(qkvz.shape[0]))
        st.copy_(end)
        last["rows"] = rows

    monkeypatch.setattr(gp, "slice_", slice_)
    monkeypatch.setattr(K, "norm", lambda y, z, gamma, eps, silu, out: out.copy_(last["rows"]))
    ok, why = gp.selftest(_mixer(c), chain, torch.device("cpu"), ((37, 0), (85, 48)))
    print(what, ok, why)
    assert ok is (what is None), why


@pytest.mark.parametrize("how, said", [("rows shifted", "self-test FAILED"), ("no launcher", "could not be judged"), ("another shape", "OFF")])
def test_a_verdict_against_the_new_way_leaves_todays_chain_and_says_so(turn_env, steps, chain, monkeypatch, caplog, how, said):  # noqa: F811
    from flliper.srt.layers import gdn_prompt as gp
    from flliper.srt.layers import hc_read_prompt as hp

    c, pool, be, fb = _world([(0, 300)], turns=[], track=[False])
    be.kernel_dispatcher.extend = chain
    monkeypatch.setattr(gp, "TESTS", ((37, 0),))
    monkeypatch.setattr(hp, "_formb_peer", lambda: False)
    if how != "another shape":
        monkeypatch.setattr(K, "unfit", lambda *a: None)
    if how == "rows shifted":
        steps.shift = 1
    if how == "no launcher":
        monkeypatch.setattr(K, "prepare", lambda *a: (_ for _ in ()).throw(RuntimeError("no nvcc here")))
    with forward_context(ForwardContext(attn_backend=be)), caplog.at_level("INFO", logger=gp.logger.name):
        gp.decide(_mixer(c), c["qkvz"], c["ba"])
        assert gp.PromptState.ok is False and said in caplog.text
        monkeypatch.setattr(gp, "_on_card", lambda t: True)
        assert gp.maybe(_mixer(c), c["qkvz"], c["ba"], fb) is None


@pytest.mark.parametrize("how", ["not exact enough", "it raises"])
def test_a_verdict_against_a_handful_of_rows_leaves_the_rest_as_it_is(turn_env, steps, chain, monkeypatch, caplog, how):  # noqa: F811
    """The slices below ONE_ROWS have a verdict of their own: where it is against them, or cannot be reached, only a pass with such a one in it keeps today's chain, and the log says so as an error. MUTANT: the test of a
    handful of rows under the outer handler alone -- today's chain, which runs in it as well, need only refuse a single row, and every pass of the start goes the old way."""
    from flliper.srt.layers import gdn_prompt as gp
    from flliper.srt.layers import hc_read_prompt as hp

    c, pool, be, fb = _world([(0, 300)], turns=[], track=[False])
    be.kernel_dispatcher.extend = chain
    monkeypatch.setattr(gp, "TESTS", ((37, 0),))
    monkeypatch.setattr(gp, "TIME_ROWS", ())
    monkeypatch.setattr(hp, "_formb_peer", lambda: False)
    monkeypatch.setattr(K, "unfit", lambda *a: None)
    real = gp.selftest

    def one(m, e, d, tests):
        if tests is not gp.FEW_TESTS:
            return real(m, e, d, tests)
        if how == "it raises":
            raise RuntimeError("today's chain takes no single row")
        return False, "made up"

    monkeypatch.setattr(gp, "selftest", one)
    with forward_context(ForwardContext(attn_backend=be)), caplog.at_level("INFO", logger=gp.logger.name):
        gp.decide(_mixer(c), c["qkvz"], c["ba"])
    assert gp.PromptState.ok is True and gp.PromptState.few is False
    assert [r.levelname for r in caplog.records if "slices below" in r.getMessage()] == ["ERROR"]
    assert gp.takes([8000, 64]) and not gp.takes([8000, 7])


def test_the_models_forward_hands_the_projections_over_and_projects_what_comes_back(monkeypatch):
    from flliper.srt.layers import gdn_prompt as gp
    from flliper.srt.models import qwen3_5 as qm

    me = object.__new__(qm.Qwen3_5GatedDeltaNet)
    torch.nn.Module.__init__(me)
    me.num_v_heads, me.num_k_heads, me.local_num_v_heads, me.local_num_k_heads, me.head_k_dim, me.head_v_dim = 48, 16, 48, 16, 128, 128
    q, ba, got = torch.zeros(300, 16384), torch.zeros(300, 96), []
    me._forward_input_proj = lambda x: (q, ba)
    me.out_proj = lambda x: (x + 1, None)
    monkeypatch.setattr(qm, "_is_cuda", True)
    monkeypatch.setattr(gp, "maybe", lambda *a: (got.append(a), torch.full((300, 6144), 2.0))[1])
    fb = types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_extend_without_speculative=lambda: True, is_target_verify=lambda: False))
    out = me.forward(torch.zeros(300, 2560), fb)
    assert torch.equal(out, torch.full((300, 6144), 3.0)) and got[0][0] is me and got[0][1] is q and got[0][2] is ba and got[0][3] is fb
