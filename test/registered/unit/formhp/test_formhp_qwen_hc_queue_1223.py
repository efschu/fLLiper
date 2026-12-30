# SPDX-License-Identifier: Apache-2.0
"""qwen-v100-1223 (FORMHP-HC-QUEUE): a hyper-connection read of a decode window through the queued kernel -- its own PTX (nvcc, sm_120) on ptx_card_1223.Card, where the blocks of a launch take turns
at every access to global memory and an access that nothing orders is an error; and layers/hc_read_decode on the REAL GatedResidual. No card.

  * 1 .. 64 rows, with and without a pending half, router and shared gate, 1 .. 40 blocks in many orders: every stage against the FP64 form of its own input (the judge of the boot itself), nothing
    written behind an output, no input written, every counter back at zero, the next launch on the same counters right again;
  * planted faults: a missing wait, a count before the barrier, a count without release, a look without acquire, a counter left behind, a wrong factor -- each one is found;
  * the boot's decision: passes on the layer's own weights, refuses a wrong kernel with an ERROR line, keeps the Triton read where that is faster, times cold weights, never raises into a read,
    decides nothing inside a capture; the switch; what the harness calls is what the C++ launcher declares and hands to the kernel, in that order.
"""
from __future__ import annotations

import contextlib
import functools
import inspect
import logging
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import types
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import ptx_card_1223 as C  # noqa: E402
import test_formhp_qwen_hc_prompt_1223 as T  # noqa: E402
import test_formhp_qwen_hc_prompt_read_1223 as R  # noqa: E402  -- the model's own module on the CPU
from flliper.jit_kernel import hc_read_queue as Q  # noqa: E402
from flliper.jit_kernel import utils as ju  # noqa: E402
from flliper.srt.layers import hc_read_decode as P  # noqa: E402
from flliper.srt.layers import hc_read_fused as hr  # noqa: E402
from flliper.srt.layers import hyperconnection as H  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=400, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

needs_nvcc = T.needs_nvcc
N, LR, NE, K = 512, 64, 64, 10
D = Q.HC * N
ND, NUP = (LR // 16 + 1) * 8, N // 16
CPU = torch.device("cpu")
CUH = pathlib.Path(ju.__file__).resolve().parent / "csrc/hc/hc_read_queue.cuh"
JIT = Q._jit_hc_read_queue_module


# ---- the kernel's PTX ---------------------------------------------------------------------------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=16)
def _ptx(fault=()):
    """The module as load_jit hands it to tvm_ffi, compiled for the 5090; ``fault``: ((old, new), ...) planted into a copy of the source."""
    import tvm_ffi.cpp as cpp

    got = {}

    def stop(_name, **kw):
        got.update(kw)
        raise T._Stop

    make = getattr(JIT, "__wrapped__", JIT)
    with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"TVM_FFI_CACHE_DIR": d}), mock.patch.object(cpp, "load_inline", stop), ju.override_jit_cuda_arch(12, 0):
        with contextlib.suppress(T._Stop):
            make(N, LR)
        src = "\n".join(got["cuda_sources"]) + "\n"
        if fault:
            new = CUH.read_text(encoding="utf-8")
            for a, b in fault:
                assert new.count(a) == 1, (new.count(a), a)
                new = new.replace(a, b)
            cu2 = pathlib.Path(d) / "planted.cuh"
            cu2.write_text(new, encoding="utf-8")
            assert str(CUH) in src
            src = src.replace(str(CUH), str(cu2))
        cu, out = pathlib.Path(d) / "cuda.cu", pathlib.Path(d) / "k.ptx"
        cu.write_text(src, encoding="utf-8")
        inc = ["-I" + str(pathlib.Path(i).resolve()) for i in T._tvm_includes() + list(got.get("extra_include_paths", []))]
        p = subprocess.run([T._nvcc(), "-ptx", str(cu), "-o", str(out), "-Xcompiler", "-fPIC", "-arch=sm_120", *got.get("extra_cuda_cflags", []), *inc], capture_output=True, text=True, timeout=1200)
        assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
        return out.read_text(encoding="utf-8")


GUARD = 256


class OnCard:
    """The JIT module: its launchers with the C++ launchers' parameters, grid and kernel arguments (test_the_calls_are_the_launchers), the kernel on the tensors' own memory. ``record``: what a CUDA
    graph does -- a launch inside a capture is written down, not run."""

    def __init__(self, ptx, seed=0):
        self.ptx, self.seed, self.calls, self.record, self.kernels = ptx, seed, [], None, {}

    def hc_read_queue_work(self):
        return ND * 64 * 17 + 64 * 4 + 64 * LR // 2 + 4 * (1024 // 16 + 1) * 64 * 16

    def hc_read_queue_counters(self):
        return 12 * 64

    def hc_read_queue(self, x, x_out, bo, inj, write, w_norm, w_down, w_up, w_inject, eps, mixed, inj_out, router, w_router, w_gate, gate, logits, ids, weights, gate_out, top_k, renorm, work, cnt,
                      blocks):
        if self.record is not None:
            self.record.append(functools.partial(self.hc_read_queue, *list(locals().values())[1:]))
            return
        rows, grid = int(x.shape[0]), min(int(blocks), max(ND, NUP))
        assert not write or (x_out.data_ptr() != x.data_ptr() and inj.data_ptr() != inj_out.data_ptr())
        self.calls.append((rows, bool(write), bool(router), grid))
        ne = int(w_router.shape[0]) if router else 0
        bufs, seen = {}, {}

        def b(t, name):
            assert t.is_contiguous() and t.data_ptr() % (16 if t.dtype == torch.bfloat16 else 4) == 0, name
            if t.data_ptr() not in seen:
                seen[t.data_ptr()] = name
                bufs[name] = t.view(torch.uint8).reshape(-1).numpy()
            return seen[t.data_ptr()]

        inputs = [b(x, "x"), b(w_norm, "w_norm"), b(w_down, "w_down"), b(w_up, "w_up"), b(w_inject, "w_inject")] + ([b(bo, "bo"), b(inj, "inj")] if write else [])
        if router:
            inputs += [b(w_router, "w_router")] + ([b(w_gate, "w_gate")] if gate else [])
        for t, name, used in ((x_out, "x_out", write), (mixed, "mixed", True), (inj_out, "inj_out", True), (logits, "logits", router), (ids, "ids", router), (weights, "weights", router),
                              (gate_out, "gate_out", gate), (cnt, "cnt", True)):
            if used:
                b(t, name)
        raw, at, part = work.view(torch.uint8).numpy(), 0, {}
        for name, k in (("dp", ND * 64 * 16), ("dn", ND * 64), ("rs", 64 * 4), ("sw", 64 * LR // 2), ("rp", 4 * 65 * 64 * 16)):
            bufs[name] = raw[at:at + 4 * k]
            part[name] = name
            at += 4 * k
        assert at == raw.size
        nowhere = 0                                                                    # what a launch without that part must not touch
        args = [b(x, "x"), D, b(bo, "bo") if write else nowhere, b(inj, "inj") if write else nowhere, b(x_out, "x_out") if write else b(x, "x"), "w_norm", "w_down", "w_up", "w_inject", float(eps),
                "mixed", "inj_out", "w_router" if router else nowhere, "w_gate" if gate else nowhere, "logits" if router else nowhere, "ids" if router else nowhere, "weights" if router else nowhere,
                "gate_out" if gate else nowhere, "dp", "dn", "rs", "sw", "rp", "cnt", rows, ne, ne // 16 + int(bool(gate)) if router else 0, int(top_k), int(bool(renorm)), 16]
        entry = f"read_kernelILi{1 if rows <= 16 else 2 if rows <= 32 else 4}ELb{int(bool(write))}ELb{int(bool(router))}E"
        k = self.kernels.get(entry) or self.kernels.setdefault(entry, C.Card(self.ptx, entry))
        self.seed = None if self.seed is None else self.seed + 1
        k.launch(grid, 256, args, bufs, inputs=inputs, seed=self.seed)


def _gr(seed=0, monkeypatch=None, quantized=True):
    return R._gr(quantized, seed=seed, monkeypatch=monkeypatch)


def _rp(gate=True, seed=3, ne=NE, k=K, renorm=True):
    g = torch.Generator().manual_seed(seed)
    return dict(router_w=(torch.randn(ne, N, generator=g) * 0.05).to(torch.bfloat16), gate_w=(torch.randn(1, N, generator=g) * 0.05).to(torch.bfloat16) if gate else None, top_k=k, renormalize=renorm)


def _torch_read(gr, x, pending, rp, weights=None):
    """The Triton read's place: the same arithmetic in FP32, rounded where a kernel hands on."""
    r = Q.reference(x, None if pending is None else (pending[0], pending[1]), P.hp._norm_w(gr), gr.input_mix_weight_down.weight, gr.input_mix_weight_up.weight, gr.block_inject_weight.weight,
                    float(gr.hc_norm.variance_epsilon), w_router=None if rp is None else rp["router_w"], w_gate=None if rp is None or rp["gate_w"] is None else rp["gate_w"].reshape(-1),
                    top_k=0 if rp is None else rp["top_k"], renormalize=True if rp is None else rp["renormalize"], dt=torch.float32)
    return hr.HcReadOut(r.x, r.mixed, r.inj, r.ids, r.weights, None if r.gate is None else r.gate.view(-1, 1), r.logits)


@pytest.fixture(autouse=True)
def _as_served():
    with torch.inference_mode():
        yield


class Graph:
    """torch.cuda.CUDAGraph for OnCard: the launches of the capture, run again by every replay."""

    mod = None

    def __init__(self):
        self.launches, self.replays = [], 0

    def replay(self):
        self.replays += 1
        for f in self.launches:
            f()


@pytest.fixture
def card(monkeypatch):
    mod = OnCard(_ptx()) if T._nvcc() and T._tvm_includes() else OnCard("")
    monkeypatch.setattr(Q, "_jit_hc_read_queue_module", lambda n, lr: mod if (n, lr) == (N, LR) else pytest.fail(f"module for {n}, {lr}"))
    monkeypatch.setattr(Q, "unfit", lambda *a: None)
    monkeypatch.setattr(P, "_blocks", lambda device: 7)
    monkeypatch.setattr(P, "_triton", lambda gr, x, pend, rp, w=None: _arithmetic(gr, x, pend, early=True))    # it rounds where the Triton read rounds (_torch_read rounds less often)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: mod.record is not None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)

    @contextlib.contextmanager
    def graph(g, **kw):
        mod.record = g.launches
        try:
            yield
        finally:
            mod.record = None

    monkeypatch.setattr(torch.cuda, "graph", graph)
    for k, v in (("ok", {}), ("why", {}), ("cells", {}), ("scratch", {}), ("launches", 0)):
        monkeypatch.setattr(P.QueueState, k, v)
    monkeypatch.delenv(P.ENV, raising=False)
    return mod


def _judged(gr, rows, rp, write, seed):
    x, bo = P.hp._stream(gr, rows, CPU, seed)
    inj = torch.randn(rows, Q.HC, generator=torch.Generator().manual_seed(seed)) * 6.0
    pend = hr.HcPending(bo, inj) if write else None
    out = P.launch(gr, x, pend, rp)
    return P._judge(gr, x, bo if write else torch.zeros_like(bo), inj, rp, out) or P._clean(gr, CPU)


# ---- the kernel ------------------------------------------------------------------------------------------------------------------------------------------------------------------
@needs_nvcc
@pytest.mark.parametrize("rows,blocks,write,router,gate", [(1, 1, True, False, False), (3, 5, False, False, False), (8, 7, True, True, True), (16, 3, False, True, False), (17, 6, True, False, False),
                                                           (32, 7, False, True, True), (33, 5, True, True, True), (48, 9, True, False, False), (64, 7, True, True, True), (64, 40, False, False, False)])
def test_a_read_is_the_read(card, monkeypatch, rows, blocks, write, router, gate):
    gr, rp = _gr(monkeypatch=monkeypatch), _rp(gate) if router else None
    monkeypatch.setattr(P, "_blocks", lambda device: blocks)
    assert _judged(gr, rows, rp, write, seed=rows) is None
    assert _judged(gr, rows, rp, write, seed=rows + 100) is None                                  # the next launch on the same counters and the same scratch
    assert card.calls == [(rows, write, router, min(blocks, max(ND, NUP)))] * 2


@needs_nvcc
def test_many_orders_of_the_blocks(card, monkeypatch):
    gr, rp = _gr(monkeypatch=monkeypatch), _rp()
    for seed in [None, *range(0, 600, 100)]:
        card.seed = seed
        monkeypatch.setattr(P, "_blocks", lambda device, s=seed: 2 + (s or 0) // 100 * 3)
        assert _judged(gr, 8, rp, True, seed=5) is None, seed


@needs_nvcc
@pytest.mark.parametrize("k,renorm", [(1, True), (8, False), (16, True)])
def test_the_picks_of_other_routers(card, monkeypatch, k, renorm):
    gr = _gr(monkeypatch=monkeypatch)
    rp = _rp(k=k, renorm=renorm, ne=NE)
    assert _judged(gr, 5, rp, True, seed=9) is None


@needs_nvcc
def test_equal_scores_pick_the_lowest_ids_and_a_pick_is_never_twice(card, monkeypatch):
    gr, rp = _gr(monkeypatch=monkeypatch), _rp()
    rp["router_w"][:] = rp["router_w"][:1]                                                          # every expert the same row: every score the same
    x, bo = P.hp._stream(gr, 4, CPU, 3)
    out = P.launch(gr, x, None, rp)
    assert out.ids.tolist() == [list(range(K))] * 4 and torch.allclose(out.weights, torch.full((4, K), 1.0 / K))


FAULTS = {
    "the count before the barrier": ("publish(int* p) {\n  __syncthreads();\n  if (threadIdx.x == 0) count_up(p);", "publish(int* p) {\n  if (threadIdx.x == 0) count_up(p);"),
    "a count without release and acquire": ("atom.acq_rel.gpu.global.add.s32", "atom.relaxed.gpu.global.add.s32"),
    "a look without acquire": ("ld.acquire.gpu.global.b32", "ld.relaxed.gpu.global.b32"),
    "nobody waits for the low-rank rows": ("if (first) await(cnt + C_FOLD, NKB, late);", ""),
    "one fold too few": ("await(cnt + C_FOLD, NKB, late)", "await(cnt + C_FOLD, NKB - 1, late)"),
    "nobody waits for the mixed rows": ("if (first) await(cnt + C_MIXED, NUP, late);", ""),
    "the top-k before the last logits": ("await(cnt + C_LOGITS, blocks_r, late)", "await(cnt + C_LOGITS, blocks_r - 1, late)"),
    "an arrival count left behind": ("if (tid == 0) cnt[C_ARR + kb] = 0;", ""),
    "a queue left behind": ("&& tid < NCNT) cnt[tid * LINE] = 0;", "&& tid < NCNT && tid != 2) cnt[tid * LINE] = 0;"),
    "a stream without its norm": ("v += s_rs[t * HC + c] * (", "v += (c == 2 ? s_rs[t * HC] : s_rs[t * HC + c]) * ("),
    "a stale factor of the norm": ("  if (tid < MT * 16 * HC) s_rs[tid] = r;\n  if (kb == 0 && tid < T * HC) rs[tid] = r;\n  __syncthreads();\n",
                                   "  if (tid < MT * 16 * HC) s_rs[tid] = r;\n  if (kb == 0 && tid < T * HC) rs[tid] = r;\n"),
    "the half without its gate": ("const float f = WRITE ? 2.0f * sigm(", "const float f = WRITE ? 1.0f * sigm("),
    "a row twice": ("const int row = 8 * i + g, t = row < T ? row : T - 1;\n    r[i >> 1][i & 1]", "const int row = 8 * i + g, t = row < T - 1 ? row : 0;\n    r[i >> 1][i & 1]"),
    "the gate's row for the last experts": ("const bool gate = rb == ne / 16;\n  send_rows(", "const bool gate = rb >= ne / 16 - 1;\n  send_rows("),
}


@needs_nvcc
@pytest.mark.parametrize("name", FAULTS)
def test_a_planted_fault_is_found(card, monkeypatch, name):
    card.ptx = _ptx((FAULTS[name],))
    gr, rp, found = _gr(monkeypatch=monkeypatch), _rp(), []
    for seed in range(4):
        card.seed = 1000 * seed
        try:
            why = _judged(gr, 8, rp, True, seed=5)
        except (C.Race, RuntimeError, IndexError) as e:
            why = str(e)
        P.QueueState.scratch.clear()
        if why:
            found.append(why)
            break
    assert found, f"{name}: not found"
    print(name, "->", found[0][:180])


# ---- how exact a read must be --------------------------------------------------------------------------------------------------------------------------------------------------------
def _sized(monkeypatch):
    """Weights that give the low-rank values and the gate's logits the size they have in the model (layer 0, 23.12.: standard deviations 1.4 .. 2.3 and 3 .. 5)."""
    gr = _gr(monkeypatch=monkeypatch)
    gr.input_mix_weight_down.weight.mul_(4)
    gr.input_mix_weight_up.weight.mul_(2)
    return gr


def _arithmetic(gr, x, pending, loss=None, early=False):
    """The read's arithmetic in FP32, rounded to bf16 at the places a kernel rounds -- and ``loss``: one small thing wrong. ``early``: 1 / rms before the down product, as the Triton read has it."""
    b = lambda t: t.to(torch.bfloat16).to(torch.float32)  # noqa: E731
    wd, wu, wn = (t.float() for t in (gr.input_mix_weight_down.weight, gr.input_mix_weight_up.weight, P.hp._norm_w(gr).reshape(-1)))
    s = Q.reference(x, None if pending is None else (pending[0], pending[1]), wn, wd, wu, gr.block_inject_weight.weight, float(gr.hc_norm.variance_epsilon))
    g = s.x.float().unflatten(-1, (Q.HC, N))
    r = torch.rsqrt(g.pow(2).mean(-1) + float(gr.hc_norm.variance_epsilon))
    z0, d = b(s.x.float() * (1 + wn)).unflatten(-1, (Q.HC, N)), torch.zeros(x.shape[0], LR)
    for c in range(Q.HC):
        d = d + r[:, c:c + 1] * (z0[:, c] @ wd[:, c * N:(c + 1) * N].t())
        d = b(d) if loss == "a sum rounded once more" else d
    if early:
        d = b((g * r.unsqueeze(-1)).flatten(-2) * (1 + wn)) @ wd.t()
    a = b(b(d) / Q.HC)
    u = b(a * torch.sigmoid(a)) @ wu.t()
    step = torch.exp2(torch.floor(torch.log2(u.abs().clamp_min(1e-30))) - 7)
    gate = b(torch.sigmoid(torch.trunc(u / step) * step if loss == "one truncation" else b(u)) * (1 + 2.0 ** -8 * (loss == "a gate off by 1/256")))
    m = b(gate * b((g * r.unsqueeze(-1)).flatten(-2) * (1 + wn))).unflatten(-1, (Q.HC, N))
    v = b(b(m[:, 0] + m[:, 1]) + b(m[:, 2] + m[:, 3])) / Q.HC if loss == "a mean rounded twice" else (m[:, 0] + m[:, 1] + m[:, 2] + m[:, 3]) / Q.HC
    return hr.HcReadOut(s.x, v.to(torch.bfloat16), s.inj, None, None, None, None)


@pytest.mark.parametrize("loss", [None, "a sum rounded once more", "one truncation", "a gate off by 1/256", "a mean rounded twice"])
def test_the_measure_is_what_bf16_alone_does_and_small_losses_are_found(card, monkeypatch, loss):
    """The boot's own pool of rows: an exact way passes, with error / sigma near 1; one that loses a few percent is refused, though no single read shows it."""
    gr, asked = _sized(monkeypatch), []
    monkeypatch.setattr(P, "launch", lambda g, x, pend, rp, w=None: _arithmetic(g, x, pend, loss))
    monkeypatch.setattr(P, "_triton", lambda g, x, pend, rp, w=None: (asked.append(pend is not None), _arithmetic(g, x, pend, early=True))[1])
    ok, why = P.selftest(gr, CPU, None)
    print(loss, ok, why)
    assert ok is (loss is None), why
    new, *rest = (float(v) for v in re.findall(r"rms=([\d.]+)", why))                                   # (a gross loss is refused at the first read, without the pool)
    assert not rest or (f"over {2 * P.POOL_DRAWS * sum(P.TEST_ROWS) * N} values" in why and len(rest) == 2 and 0.95 < rest[1] < 1.02)     # (all of them; those of both ways; the Triton read's)
    assert (0.95 < new < 1.02 and rest) if loss is None else new > 1.04
    assert set(asked) == {True} and len(asked) <= P.POOL_DRAWS * len(P.TEST_ROWS)                        # the Triton read only as the server runs it: the other form would be compiled for this alone


def test_a_one_sided_rounding_is_found_by_its_mean():
    n, exact = 4_000_000, P.Pool()
    e = torch.randn(n, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    ref = P.Pool().add(e, torch.zeros(n), torch.ones(n))
    assert exact.add(e + 0.002, torch.zeros(n), torch.ones(n)).refused(ref) is None                  # what the model's own rows scatter
    assert "bias=+0.02" in P.Pool().add(e + 0.02, torch.zeros(n), torch.ones(n)).refused(ref)
    few = P.Pool().add(e[:9216] + 0.013, torch.zeros(9216), torch.ones(9216))                        # nine thousand values scatter by 0.01 themselves
    assert few.refused(P.Pool().add(e[:9216], torch.zeros(9216), torch.ones(9216))) is None


def test_a_loss_only_the_quotient_sees_is_found_on_the_rows_of_both():
    """Where sigma is generous, both ways lie under the bound; the new one is held to the old one on the same rows, not to all its own."""
    e = torch.randn(400_000, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    pool = lambda f: P.Pool().add(f * e, torch.zeros(len(e)), torch.ones(len(e)))  # noqa: E731
    assert pool(0.93).refused(pool(0.93), pool(0.935)) is None and pool(0.93).refused(pool(0.93)) is None
    assert "on the rows of both rms=0.94" in pool(0.93).refused(pool(0.93), pool(0.945))


def test_each_place_has_its_own_switch(monkeypatch):
    from flliper.srt.environ import envs

    names = [P.ENV, P.ENV + "_ATTN", P.ENV + "_FFN"]
    for n in names:
        monkeypatch.delenv(n, raising=False)
        assert hasattr(envs, n)
    say = lambda **kw: [monkeypatch.setenv(P.ENV + ("" if k == "both" else "_" + k), v) for k, v in kw.items()]  # noqa: E731
    assert (P.way("attn"), P.way("ffn"), P.way()) == ("auto", "auto", "auto")
    say(FFN="0")
    assert (P.way("attn"), P.way("ffn")) == ("auto", "0")
    say(FFN="", ATTN="1")
    assert (P.way("attn"), P.way("ffn")) == ("1", "auto")
    say(both="0", FFN="1")                                                                          # a common 0 is off for both, whatever one of them says
    assert (P.way("attn"), P.way("ffn"), P.way()) == ("0", "0", "0")
    say(both="1", ATTN="0", FFN="")
    assert (P.way("attn"), P.way("ffn")) == ("0", "1")


def test_one_wrong_value_in_a_pool_is_found(card, monkeypatch):
    gr = _sized(monkeypatch)
    monkeypatch.setattr(P, "_triton", lambda g, x, pend, rp, w=None: _arithmetic(g, x, pend, early=True))

    def launch(g, x, pend, rp, w=None):
        out = _arithmetic(g, x, pend)
        if x.shape[0] == 48:
            want, sigma = P.exact(g, out.x, True)
            out.mixed[17, 300] = (want[17, 300] + 12 * sigma[17, 300]).to(torch.bfloat16)
        return out

    monkeypatch.setattr(P, "launch", launch)
    ok, why = P.selftest(gr, CPU, None)
    assert not ok and why.startswith("rows=48: mixed, error / sigma") and "largest=1" in why


# ---- the boot's decision on the model's own module ------------------------------------------------------------------------------------------------------------------------------
def _fake_times(monkeypatch, triton, queued):
    """The card's clock: ``triton`` / ``queued``: rows -> us (None: it could not be read)."""
    from flliper.srt.layers import formhp_card_timer as ct

    turn, asked = [0], []

    def launch_us(fn, card, reps, warmup):
        i = turn[0]
        turn[0] += 1
        rows = P.TIME_ROWS[i // 2 % len(P.TIME_ROWS)]
        asked.append((rows, "queued" if i % 2 else "triton", reps, warmup))
        return (queued if i % 2 else triton)(rows)

    monkeypatch.setattr(ct, "launch_us", launch_us)
    monkeypatch.setattr(ct, "TorchCard", lambda device: types.SimpleNamespace())
    monkeypatch.setattr(P.hp, "_room", lambda device: 1 << 40)
    return asked


def _quick(monkeypatch):
    monkeypatch.setattr(P.selftest, "__defaults__", ((1, 8), 1))
    monkeypatch.setattr(P, "RMS_OVER", 1.2)                                                         # (18 rows of a small model)
    monkeypatch.setattr(P, "RMS", 1.2)
    monkeypatch.setattr(P.captured_selftest, "__defaults__", (8, 2))


@needs_nvcc
def test_the_first_read_decides_per_kind_and_the_faster_way_serves(card, monkeypatch, caplog):
    gr, rp = _gr(monkeypatch=monkeypatch), _rp()
    _quick(monkeypatch)
    asked = _fake_times(monkeypatch, lambda rows: 30.0, lambda rows: 20.0 if rows <= 16 else 40.0)
    x, bo = P.hp._stream(gr, 8, CPU, 1)
    pend = hr.HcPending(bo, torch.randn(8, 4))
    with caplog.at_level(logging.INFO, logger=P.logger.name):
        a = P.read(gr, x, pend, None)
        assert a is not None and P.QueueState.ok == {"attn": True} and P.QueueState.launches == 1
        b = P.read(gr, x, pend, rp)
        assert b is not None and P.QueueState.ok == {"attn": True, "ffn": True} and b.ids.shape == (8, K) and b.gate_sh.shape == (8, 1)
    text = caplog.text
    assert text.count("self-test PASSED") == 2 and "rows=16 Triton 30.0 us queued 20.0 us -> QUEUED; rows=32 Triton 30.0 us queued 40.0 us -> Triton" in text
    assert {(w, r) for _n, w, r, _u in asked} == {("triton", 2 * P.COPIES), ("queued", 2 * P.COPIES)}
    x64, _ = P.hp._stream(gr, 64, CPU, 1)
    assert P.read(gr, x64, None, None) is None                                                     # the Triton read was faster there
    monkeypatch.setenv(P.ENV, "1")
    assert P.read(gr, x64, None, None) is not None
    monkeypatch.setenv(P.ENV + "_ATTN", "0")                                                       # one place alone
    assert P.read(gr, x, pend, None) is None and P.read(gr, x, pend, rp) is not None
    monkeypatch.delenv(P.ENV + "_ATTN")
    monkeypatch.setenv(P.ENV, "0")
    assert P.read(gr, x, pend, None) is None


@needs_nvcc
def test_the_timing_reads_cold_weights(card, monkeypatch):
    """Every launch of a timing reads another copy of the matrices: together more than the L2 of the 5090."""
    from flliper.srt.layers import formhp_card_timer as ct

    gr, seen = _gr(monkeypatch=monkeypatch), []
    monkeypatch.setattr(P, "launch", lambda g, x, p, rp, w=None: seen.append(w[0].data_ptr()))
    monkeypatch.setattr(P, "_triton", lambda g, x, p, rp, w=None: seen.append(w[0].data_ptr()))
    monkeypatch.setattr(ct, "launch_us", lambda fn, card, reps, warmup: [fn() for _ in range(reps + warmup)] and 1.0)
    cells, _said = P.timing(gr, CPU, None, widths=(8,), card=object(), room=1 << 40)
    assert len(set(seen[:P.COPIES])) == P.COPIES and seen[0] == seen[P.COPIES] and gr.input_mix_weight_down.weight.data_ptr() not in seen and len(cells) == 1
    assert P.COPIES * 2 * (320 * 4 * 2560) * 2 > 96 * 2 ** 20                                        # at the model's shape
    cells, said = P.timing(gr, CPU, None, widths=(8,), card=object(), room=0)
    assert cells == [] and "not timed" in said


@needs_nvcc
def test_a_wrong_kernel_is_refused_and_the_triton_read_serves(card, monkeypatch, caplog):
    card.ptx = _ptx((FAULTS["a stream without its norm"],))
    _quick(monkeypatch)
    gr = _gr(monkeypatch=monkeypatch)
    x, bo = P.hp._stream(gr, 8, CPU, 1)
    with caplog.at_level(logging.INFO, logger=P.logger.name):
        assert P.read(gr, x, None, None) is None and P.read(gr, x, None, None) is None
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1 and "self-test FAILED -> the Triton read" in errors[0] and P.QueueState.ok == {"attn": False}
    from flliper.srt import formhp_selftest_report as rep

    assert rep.verdict(errors[0], logging.ERROR) is False


def test_nothing_ever_raises_into_a_read_and_nothing_is_decided_inside_a_capture(card, monkeypatch, caplog):
    gr = _gr(monkeypatch=monkeypatch)
    x, bo = P.hp._stream(gr, 8, CPU, 1)
    card.record = []
    assert P.read(gr, x, None, None) is None and P.QueueState.ok == {}
    card.record = None

    def broken(*a, **kw):
        raise RuntimeError("planted")

    monkeypatch.setattr(P, "selftest", broken)
    with caplog.at_level(logging.ERROR, logger=P.logger.name):
        assert P.read(gr, x, None, None) is None
    assert "could not be judged (RuntimeError: planted) -> the Triton read" in caplog.text
    monkeypatch.setattr(P.QueueState, "ok", {})
    monkeypatch.setattr(Q, "unfit", lambda *a: "compute capability 8.x")
    with caplog.at_level(logging.WARNING, logger=P.logger.name):
        assert P.read(gr, x, None, None) is None
    assert "attn read OFF: compute capability 8.x -> the Triton read" in caplog.text
    monkeypatch.setattr(Q, "unfit", lambda *a: None)
    monkeypatch.setattr(P.QueueState, "ok", {"attn": True})
    monkeypatch.setattr(P, "launch", broken)                                                         # a launcher that refuses in the middle of the service
    caplog.clear()
    with caplog.at_level(logging.ERROR, logger=P.logger.name):
        assert P.read(gr, x, None, None) is None and P.read(gr, x, None, None) is None
    assert caplog.text.count("attn read raised (RuntimeError: planted) -> the Triton read from here on") == 1 and P.QueueState.ok == {"attn": False}


@needs_nvcc
def test_a_read_that_cannot_be_timed_is_served_untimed_and_says_so(card, monkeypatch, caplog):
    gr = _gr(monkeypatch=monkeypatch)
    _quick(monkeypatch)
    _fake_times(monkeypatch, lambda rows: None, lambda rows: 20.0)
    x, _ = P.hp._stream(gr, 8, CPU, 1)
    with caplog.at_level(logging.INFO, logger=P.logger.name):
        assert P.read(gr, x, None, None) is not None
    assert "UNTIMED" in caplog.text and P.QueueState.cells == {"attn": []}


@needs_nvcc
def test_the_scratch_is_there_before_a_capture_needs_it(card, monkeypatch):
    gr = _gr(monkeypatch=monkeypatch)
    x, _ = P.hp._stream(gr, 8, CPU, 1)
    monkeypatch.setattr(P.QueueState, "ok", {"attn": True})
    monkeypatch.setattr(P.QueueState, "cells", {"attn": [P.Cell(8, 2.0, 1.0, 0)]})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    card.record = []
    with pytest.raises(RuntimeError, match="scratch was not made before the capture"):
        P.launch(gr, x, None, None)
    card.record = None
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    P._scratch(gr, CPU)
    card.record = []
    assert P.read(gr, x, None, None) is not None and len(card.record) == 1


def test_what_the_launcher_would_refuse_goes_the_triton_way(card, monkeypatch):
    """The launcher raises on an operand it does not take; the self-test has seen the first layer's. So every call and every layer is looked at before."""
    gr, rp = _gr(monkeypatch=monkeypatch), _rp()
    monkeypatch.setattr(P.QueueState, "ok", {"attn": True, "ffn": True})
    ran = []
    monkeypatch.setattr(P, "launch", lambda *a, **kw: ran.append(1) or "ran")
    x, bo = P.hp._stream(gr, 8, CPU, 1)
    inj = torch.randn(8, 4)
    wide = torch.zeros(8 * D + 8, dtype=torch.bfloat16)
    off = wide[4:4 + 8 * D].view(8, D)                                                             # 8 bytes off the grid
    assert P.read(gr, x, hr.HcPending(bo, inj), rp) == "ran" and P.read(gr, x, None, None) == "ran"
    assert P.read(gr, torch.zeros(16, D, dtype=torch.bfloat16)[::2], None, None) == "ran"             # strided rows are fine
    n = len(ran)
    for bad in ((off, None), (x.to(torch.float16), None), (torch.zeros(65, D, dtype=torch.bfloat16), None), (torch.zeros(8, 2 * D, dtype=torch.bfloat16)[:, ::2], None),
                (x, hr.HcPending(bo.t().contiguous().t(), inj)), (x, hr.HcPending(bo[:4], inj)), (x, hr.HcPending(bo, inj.half())), (x, hr.HcPending(bo, torch.randn(4, 8).t()))):
        assert P.read(gr, bad[0], bad[1], None) is None
    for name in ("input_mix_weight_down", "input_mix_weight_up", "block_inject_weight"):              # a later layer
        gr2 = _gr(monkeypatch=monkeypatch)
        m = getattr(gr2, name)
        w = m.weight
        kept = torch.zeros(w.numel() + 8, dtype=torch.bfloat16)
        m.weight = torch.nn.Parameter(kept[4:4 + w.numel()].view(w.shape), requires_grad=False)
        assert P._fits(gr2, x, None) is not None and P.read(gr2, x, None, None) is None, name
    bad_router = dict(rp, router_w=torch.zeros(N, NE, dtype=torch.bfloat16).t())
    assert P.read(gr, x, None, bad_router) is None and len(ran) == n


class _Cuda(torch.Tensor):
    """A host tensor that says it is the card's: what GatedResidual.read asks of a decode window's stream."""

    is_cuda = property(lambda self: True)


@needs_nvcc
def test_a_decode_half_through_the_models_own_read(card, monkeypatch, caplog):
    """GatedResidual.read, as the decoder layer calls it for a decode window: the first eager read decides, the attention and the FFN half go through the queued kernel, the router's picks and the
    shared expert's gate lie on the MoE block, a captured read runs the same kernel, and with the switch at 0 the Triton read serves."""
    st = hr.HcReadState
    for k in ("ok", "router_ok", "csplit_ok", "bgroup_ok", "dfast_ok", "rowchunk_ok", "rowchunk_router_ok", "sync_ok", "sync_router_ok", "tuned"):        # behind the Triton read's own boot
        monkeypatch.setattr(st, k, True)
    monkeypatch.setattr(st, "sync_tuned", {"attn", "ffn"})
    monkeypatch.setattr(st, "phases_tuned", {"attn", "ffn"})
    monkeypatch.setattr(hr, "available", lambda: True)
    monkeypatch.setattr(hr, "prealloc", lambda *a, **kw: None)
    monkeypatch.setattr(hr, "clock_slot", lambda *a, **kw: None)
    gr, rp, triton = _gr(monkeypatch=monkeypatch), _rp(), []

    def hc_read(x, pending, *a, **kw):
        triton.append(int(x.shape[0]))
        return _torch_read(gr, x, pending, rp if "router_w" in kw else None)

    monkeypatch.setattr(hr, "hc_read", hc_read)
    cfg = types.SimpleNamespace(use_grouped_topk=False, correction_bias=None, custom_routing_function=None, num_fused_shared_experts=None, routed_scaling_factor=None, scoring_func="softmax",
                                output_format=None, top_k=K, renormalize=True)
    lin = lambda w: types.SimpleNamespace(weight=w, bias=None, quant_method=None)  # noqa: E731
    moe = types.SimpleNamespace(gate=lin(rp["router_w"]), topk=types.SimpleNamespace(topk_config=cfg), shared_expert=object(), shared_expert_gate=lin(rp["gate_w"]))
    _quick(monkeypatch)
    _fake_times(monkeypatch, lambda rows: 30.0, lambda rows: 20.0)
    x, bo = P.hp._stream(gr, 8, CPU, 4)
    inj = torch.randn(8, 4, generator=torch.Generator().manual_seed(4)) * 6.0
    pend = hr.HcPending(bo, inj)
    want = _torch_read(gr, x, pend, rp)
    with caplog.at_level(logging.INFO):
        mixed, res = gr.read(x.as_subclass(_Cuda), pend)                                            # the attention half
        assert P.QueueState.launches == 1 and triton == [] and isinstance(res, hr.HcReadRes)
        assert torch.allclose(mixed.float(), want.mixed.float(), atol=0.1) and torch.allclose(res.x.float(), want.x.float(), rtol=2.0 ** -7, atol=1e-4)    # one unit in the last place
        mixed, res = gr.read(x.as_subclass(_Cuda), pend, moe)                                       # the FFN half
    assert P.QueueState.launches == 2 and triton == [] and "raised" not in caplog.text and not [r for r in caplog.records if r.levelno >= logging.ERROR]
    m, ids, w = moe._hc_routed
    assert m is mixed and ids.shape == (8, K) and torch.allclose(w.sum(-1), torch.ones(8), atol=1e-4) and moe._hc_gate_sh[0] is mixed and moe._hc_gate_sh[1].shape == (8, 1)
    p = torch.softmax(mixed.double() @ rp["router_w"].double().t(), -1)
    assert bool((p.gather(-1, ids.long()) >= p.topk(K, -1).values[:, -1:] * 0.99).all())
    g = Graph()
    with torch.cuda.graph(g):
        mixed, res = gr.read(x.as_subclass(_Cuda), pend)
    assert len(g.launches) == 1 and P.QueueState.launches == 3
    mixed.zero_()
    g.replay()
    assert torch.allclose(mixed.float(), want.mixed.float(), atol=0.1)
    monkeypatch.setenv(P.ENV, "0")
    gr.read(x.as_subclass(_Cuda), pend, moe)
    assert triton == [8] and P.QueueState.launches == 3


def test_the_calls_are_the_launchers():
    """OnCard is called with what the C++ launcher declares, and hands the kernel what the launcher does."""
    src = CUH.read_text(encoding="utf-8")
    decl = re.search(r"^void hc_read_queue\((.*?)\) \{", src, re.S | re.M).group(1)
    names = [p.split()[-1] for p in decl.split(",")]
    assert names == list(inspect.signature(OnCard.hc_read_queue).parameters)[1:]
    py = inspect.getsource(Q.read)
    call = re.search(r"\.hc_read_queue\((.*?)\)\n    return QueueRead", py, re.S).group(1)
    assert len(re.findall(r",(?![^()]*\))", call)) + 1 == len(names)
    params = [p.split()[-1].lstrip("*") for p in re.search(r"^read_kernel\((.*?)\) \{", src, re.S | re.M).group(1).split(",")]
    kernel = re.search(r"<<<grid, THREADS, 0, st>>>\((.*?)\);\n  \};", src, re.S).group(1)
    given = [re.sub(r"hrq_at<[^>]*>\((\w+)\)|\((?:int|float)\) (\w+)", lambda m: m.group(1) or m.group(2), a.strip()) for a in re.split(r",(?![^<]*>\()", kernel)]
    assert len(given) == len(params) == 30
    assert given == ["x", "x.stride(0)", "bo", "inj", "x_out", "w_norm", "w_down", "w_up", "w_inject", "eps", "mixed", "inj_out", "w_router", "w_gate", "logits", "ids", "weights", "gate_out", "dp",
                     "dn", "rs", "reinterpret_cast<uint16_t*>(sw)", "rp", "cnt", "T", "ne", "blocks_r", "top_k", "renorm ? 1 : 0", "16u"]
    assert params == ["x", "ldx", "bo", "inj", "xo", "wn", "wd", "wu", "wi", "eps", "mixed", "inj_out", "wr", "wg", "logits", "ids", "weights", "gate_out", "dp", "dn", "rs", "sw", "rp", "cnt", "T", "ne",
                      "blocks_r", "k", "renorm", "upper"]
    m = OnCard("")
    assert "return (int64_t) ND * ROWS * 17 + ROWS * HC + ROWS * LR / 2 + (int64_t) (NQ * (1024 / 16 + 1)) * ROWS * 16;" in src and m.hc_read_queue_work() == ND * 64 * 17 + 256 + 32 * LR + 260 * 1024
    assert "C_END = 12 * LINE" in src and "C_ERR = NCNT * LINE" in src and "LINE = 64, NCNT = 8;" in src and Q.ERR == 512 and m.hc_read_queue_counters() == 768


def test_the_read_of_the_window_asks_the_queued_kernel_first_and_the_switch_is_registered():
    from flliper.srt.environ import envs

    assert str(envs.FLLIPER_FORMHP_HC_QUEUE.get()) == "auto"
    src = inspect.getsource(H.GatedResidual._read_fused)
    a, b = src.index("hc_read_decode.read(self, x, pending, rp) if bf16 else None"), src.index("out = hr.hc_read(x, pending")
    assert a < b and "if out is None:" in src[a:b] and src.index("st.ok is None") < a                 # behind the Triton read's own self-tests
