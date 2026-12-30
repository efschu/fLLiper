# SPDX-License-Identifier: Apache-2.0
"""qwen-uebertrag-1223 (FORMHP-DENSE-H): a prompt pass's dense products with FP16 sums (jit_kernel/bf16_f16gemm).

No card here: the kernels' own PTX (nvcc, sm_120) in flliper.test.ptx_emulator -- shapes off and on the 128-row tile, blocks that walk several tiles, more blocks than tiles, all folds, rows of very
different size, zero rows and values below FP16's normal range -- against the float64 product; nothing written behind an output, no operand touched. MUTANTS of the source are caught."""
from __future__ import annotations

import contextlib
import functools
import os
import pathlib
import re
import subprocess
import sys
import tempfile
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_qwen_hc_prompt_1223 as H  # noqa: E402
from flliper.jit_kernel import bf16_f16gemm as G  # noqa: E402
from flliper.srt.layers import dense_prompt as D  # noqa: E402
from flliper.srt.layers import hc_read_prompt as PR  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=240, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

needs_nvcc = H.needs_nvcc
SMEM = 6 * 16384 + 48


def _build(mode, change=None, arch=(12, 0)):
    import tvm_ffi.cpp as cpp

    from flliper.jit_kernel import utils as ju

    got = {}

    def fake(name, **kw):
        got.update(kw)
        raise H._Stop()

    fn = getattr(G._jit_module, "__wrapped__", G._jit_module)
    with tempfile.TemporaryDirectory(prefix="bfh-") as d:
        with mock.patch.dict(os.environ, {"TVM_FFI_CACHE_DIR": d}), mock.patch.object(cpp, "load_inline", fake), ju.override_jit_cuda_arch(*arch), contextlib.suppress(H._Stop):
            fn()
        src = "\n".join(got["cuda_sources"]) + "\n"
        if change is not None:
            cuh = pathlib.Path(re.search(r'#include "([^"]+bf16_f16gemm\.cuh)"', src).group(1))
            text = cuh.read_text(encoding="utf-8")
            new = change(text)
            assert new != text, "the mutation found nothing to change"
            cu2 = pathlib.Path(d) / "bf16_f16gemm.cuh"
            cu2.write_text(new, encoding="utf-8")
            src = src.replace(str(cuh), str(cu2))
        cu, out = pathlib.Path(d) / "cuda.cu", pathlib.Path(d) / "out"
        cu.write_text(src, encoding="utf-8")
        cmd = [H._nvcc(), mode, str(cu), "-o", str(out), "-Xcompiler", "-fPIC", f"-arch=sm_{arch[0]}{arch[1]}"] + (["-Xptxas", "-v"] if mode == "-c" else []) \
            + list(got.get("extra_cuda_cflags", [])) + ["-I" + str(pathlib.Path(i).resolve()) for i in H._tvm_includes() + list(got.get("extra_include_paths", []))]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
        assert p.returncode == 0, f"nvcc rc={p.returncode}\n{(p.stdout + p.stderr)[-3000:]}"
        return out.read_text(encoding="utf-8") if mode == "-ptx" else p.stdout + p.stderr


@functools.lru_cache(maxsize=1)
def _ptx():
    return _build("-ptx")


def _case(m, n, k, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(m, k, generator=g) * 2.0 ** torch.randint(-9, 9, (m, 1), generator=g)
    x[:, 5] *= 60.0                                                       # the model's rows have one large channel
    w = torch.randn(n, k, generator=g) * 0.05
    w[:, 3] *= 2.0 ** -20                                                 # below FP16's normal range
    if m > 2:
        x[1] = 0
    return x.to(torch.bfloat16), w.to(torch.bfloat16)


def _run(ptx, x, w, blocks, fold=G.FOLD):
    """Both kernels as the launcher makes them -> y"""
    from flliper.test.ptx_emulator import Kernel, TensorMap

    (m, k), n = x.shape, w.shape[0]
    b = {"X": H._in(x), "XH": np.full(m * k * 2 + 256, 0xAB, np.uint8), "BACK": np.full(m * 4 + 256, 0xAB, np.uint8)}
    Kernel(ptx, "widen_kernel").run((m, 1), 256, ["X", k // 2, k, "XH", "BACK"], b)
    assert (b["XH"][m * k * 2:] == 0xAB).all() and (b["BACK"][m * 4:] == 0xAB).all() and (b["X"] == H._in(x)).all()
    back = b["BACK"][: m * 4].view(np.float32)
    big = x.float().abs().amax(1).numpy()
    assert ((big == 0) | ((big / back >= 1.0) & (big / back < 2.0))).all()
    b = {"XH": b["XH"][: m * k * 2].copy(), "BACK": b["BACK"][: m * 4].copy(), "W": H._in(w), "Y": np.full(m * n * 2 + 256, 0xAB, np.uint8)}
    maps = [TensorMap("XH", 2 * k, m, 128, 128), TensorMap("W", 2 * k, n, 128, 128)]
    kept = {k_: v.copy() for k_, v in b.items() if k_ != "Y"}
    Kernel(ptx, f"gemm_kernelILi{fold}E").run((blocks, 1), 288, [maps, "BACK", "Y", m, n // 128, k // 64, n, blocks], b, dynamic_shared=SMEM)
    assert (b["Y"][m * n * 2:] == 0xAB).all() and all((b[k_] == v).all() for k_, v in kept.items())
    return torch.from_numpy(b["Y"][: m * n * 2].view(np.int16).copy()).view(torch.bfloat16).view(m, n)


def _judge(y, x, w, fold=G.FOLD):
    """'' = right: one rounding to bf16, what the sums' FP16 rounding may add (2^-12 of the partial sums, FOLD / 16 of them each), and what the smallest values lose."""
    ref, terms = x.double() @ w.double().t(), x.double().abs() @ w.double().abs().t()
    big = x.double().abs().amax(1, keepdim=True)
    room = ref.abs() * 2.0 ** -8 + terms * 2.0 ** -10 * (fold / 64) ** 0.5 + big * x.shape[1] * 2.0 ** -25
    far = float(((y.double() - ref).abs() / room.clamp_min(1e-300)).max())
    rms = float(((y.double() - ref).pow(2).sum() / (ref.to(torch.bfloat16).double() - ref).pow(2).sum().clamp_min(1e-300)).sqrt())
    print(f"fold {fold}: {far:.2f} of the room, {rms:.4f} times the one rounding's error (rms)")
    return "" if far <= 1.0 and rms <= {64: 1.06, 128: 1.12, 256: 1.25}[fold] else f"off by {far:.2f} of what the rounding explains, {rms:.3f} times the one rounding's error (rms)"


@needs_nvcc
@pytest.mark.parametrize("m,n,k,blocks,fold", [(1, 128, 64, 1, 128), (128, 256, 192, 2, 64), (130, 256, 320, 1, 128), (300, 384, 256, 4, 256), (257, 128, 640, 3, 128),
                                                (64, 128, 1280, 1, 64), (64, 128, 1280, 1, 128), (64, 128, 1280, 1, 256)])
def test_the_product_is_the_float64_one(m, n, k, blocks, fold):
    """(130, 256, ...) on one block: it walks four tiles; (300, 384) on four: nine tiles, 2 + 2 + 2 + 3; K of 320 / 640 leaves a last, shorter partial sum or none."""
    x, w = _case(m, n, k, seed=m)
    why = _judge(_run(_ptx(), x, w, blocks, fold), x, w, fold)
    assert not why, why


@needs_nvcc
@pytest.mark.parametrize("old,new", [
    ("j / row_tiles * BT, full + s", "j % row_tiles * BT, full + s"),                                       # the wrong rows
    ("b[mr >> 1][2 * (mr & 1)], b[mr >> 1][2 * (mr & 1) + 1]", "b[mr >> 1][2 * (mr & 1) + 1], b[mr >> 1][2 * (mr & 1)]"),   # the halves of a K step exchanged
    ("c[2] += h_f(p[1]), c[3] += h_f(p[1] >> 16);", "c[2] += h_f(p[0]), c[3] += h_f(p[1] >> 16);"),
    ("(254u - emax) << 23", "(255u - emax) << 23"),
    ("span % SPANS == SPANS - 1 || span == nspan - 1", "span % SPANS == SPANS - 1"),                        # the last partial sum forgotten
    ("const float f = back[t];", "const float f = back[t ^ 1];"),
])
def test_mutants_of_the_source_are_caught(old, new):
    def change(text):
        assert old in text, old
        return text.replace(old, new)

    x, w = _case(200, 256, 192, seed=4)
    try:
        y = _run(_build("-ptx", change), x, w, 2)
    except (AssertionError, IndexError):
        return
    assert _judge(y, x, w)


@needs_nvcc
def test_it_builds_for_the_5090_without_a_spill():
    out = _build("-c")
    regs = [int(x) for x in re.findall(r"Used (\d+) registers", out)]
    print(regs)
    assert len(regs) == 4 and max(regs) <= 224 and not [x for x in re.findall(r"(\d+) bytes spill", out) if int(x)], out[-1500:]


def test_what_cannot_be_multiplied_this_way_is_named(monkeypatch):
    cuda = torch.device("cuda", 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d=None: (12, 0))
    assert G.unfit(cuda, 16384, 2560, 3.0) is None and G.scratch_bytes(8192, 2560) == 8192 * 5124
    assert "CUDA only" in G.unfit(torch.device("cpu"), 128, 64, 1.0) and "grid" in G.unfit(cuda, 96, 2560, 1.0) and "grid" in G.unfit(cuda, 128, 100, 1.0)
    assert "FP16's range" in G.unfit(cuda, 128, 64, 256.0) and "FP16's range" in G.unfit(cuda, 128, 64, float("nan")) and G.unfit(cuda, 128, 64, 255.0) is None
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d=None: (8, 6))
    assert "12.0" in G.unfit(cuda, 128, 64, 1.0)
    src = (pathlib.Path(G.__file__).parent / "csrc" / "gemm" / "bf16_f16gemm.cuh").read_text(encoding="utf-8")
    assert src.index("cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM") < src.index("gemm_kernel<F><<<")        # 96 KB of shared memory have to be asked for
    assert all(f"BFH_RUN({f})" in src for f in G.FOLDS) and G.FOLD in G.FOLDS


# ---- behind the driver (srt/layers/dense_prompt) with the model's own linear modules ----------------------------------------------------------------------------------------------------
class OnHost:
    """The JIT module's launcher with the C++ launcher's parameters (test_the_call_is_the_launchers), its kernels' PTX run on the tensors' own memory. ``fault``: what the card would do wrong."""

    def __init__(self, ptx, fault=None):
        self.ptx, self.fault, self.calls = ptx, fault, []

    def bf16_f16gemm(self, w, x, y, scratch, wmax, fold, sms):
        assert float(w.abs().max()) == wmax and scratch.dtype == torch.uint8 and int(scratch.numel()) >= G.scratch_bytes(*x.shape) and not int(scratch.data_ptr()) & 15
        self.calls.append((tuple(x.shape), int(w.shape[0])))
        got = _run(self.ptx, x.contiguous(), w, min(sms, -(-int(x.shape[0]) // 128) * (int(w.shape[0]) // 128)), fold)
        y.copy_(got if self.fault is None else self.fault(got, x, w))


@pytest.fixture
def card(monkeypatch):
    """The driver on the CPU: a card of three SMs, wide passes from 100 rows on, a fresh verdict, the clock says the new way is faster."""
    host = OnHost(_ptx() if H._nvcc() and H._tvm_includes() else "")
    monkeypatch.setattr(G, "_jit_module", lambda: host)
    monkeypatch.setattr(G, "unfit", lambda device, n, k, wmax, fold=G.FOLD: "off the grid" if n % 128 or k % 64 else None if wmax * 2 * fold < G.F16_MAX else "a weight too large")
    monkeypatch.setattr(G, "_sms", lambda index: 3)
    monkeypatch.setattr(D, "_on_card", lambda x: True)
    monkeypatch.setattr(D, "_capturing", lambda: False)
    monkeypatch.setattr(D, "MIN_ROWS", 100)
    monkeypatch.setattr(D, "TEST_ROWS", 130)
    monkeypatch.setattr(D, "TEST_COLS", 128)
    monkeypatch.setattr(D, "VERDICTS", {})
    monkeypatch.setattr(D, "MARKED", [])
    monkeypatch.setattr(D, "timing", lambda x, w, big: ([D.Cell(2048, 2.0, 1.0)], "faster"))
    monkeypatch.setattr(PR, "_formb_peer", lambda: False)
    monkeypatch.delenv(D.ENV, raising=False)
    return host


def _layer(n=256, k=192, seed=2):
    """The linear module as the model builds it, with its own quant method."""
    from flliper.srt.layers.linear import ReplicatedLinear

    layer = ReplicatedLinear(k, n, bias=False, params_dtype=torch.bfloat16)
    x, w = _case(150, n, k, seed=seed)
    with torch.no_grad():
        layer.weight.copy_(w)
    return layer, x


@needs_nvcc
def test_a_marked_modules_wide_product_goes_the_new_way_and_every_other_stays(card, monkeypatch, caplog):
    caplog.set_level("INFO")
    layer, x = _layer()
    with torch.inference_mode():
        assert torch.equal(layer(x)[0], torch.nn.functional.linear(x, layer.weight)) and not card.calls and not D.VERDICTS            # nobody marked it
        D.mark(layer, None)
        y = layer(x)[0]
        assert [c[0] for c in card.calls] == [(130, 192), (150, 192)], card.calls                                                     # the self-test's rows, then the pass
        v = D.VERDICTS[(0, 256, 192)]
        assert v.ok and v.launches == 1 and not _judge(y, x, layer.weight)
        assert "N=256 K=192 self-test PASSED" in caplog.text and "without a pause: faster" in caplog.text
        n = len(card.calls)
        layer(x[:99])                                                                                                                 # a narrow pass
        monkeypatch.setenv(D.ENV, "0")
        assert torch.equal(layer(x)[0], torch.nn.functional.linear(x, layer.weight)) and len(card.calls) == n                         # the switch
        monkeypatch.setenv(D.ENV, "auto")
        monkeypatch.setattr(v, "cells", [D.Cell(140, 1.0, 1.02), D.Cell(4000, 2.0, 1.0)])
        layer(x)
        assert len(card.calls) == n                                                                                                   # slower at the width nearest to this pass
        monkeypatch.setenv(D.ENV, "1")
        layer(x)
        assert len(card.calls) == n + 1                                                                                               # whatever the clock said


@needs_nvcc
@pytest.mark.parametrize("name,fault", [
    ("a partial sum is missing", lambda y, x, w: (y.double() - x[:, :128].double() @ w[:, :128].double().t()).to(y.dtype)),
    ("rounded once more", lambda y, x, w: (y.float() * 1.004).to(y.dtype)),
    ("two rows exchanged", lambda y, x, w: y[[1, 0, *range(2, len(y))]]),
    ("one value", lambda y, x, w: y.index_put((torch.tensor([7]), torch.tensor([9])), y[7, 9] + y.abs().max() / 8)),
    ("cut instead of rounded", lambda y, x, w: (lambda e: (e.view(torch.int32) & -65536).view(torch.float32).to(y.dtype))((x.double() @ w.double().t()).float().contiguous())),
    ("not finite", lambda y, x, w: y / 0.0),
])
def test_a_wrong_product_is_refused_and_cublas_serves(card, caplog, name, fault):
    card.fault = fault
    layer, x = _layer()
    D.mark(layer)
    with torch.inference_mode():
        assert torch.equal(layer(x)[0], torch.nn.functional.linear(x, layer.weight)) and torch.equal(layer(x)[0], torch.nn.functional.linear(x, layer.weight))
    v = D.VERDICTS[(0, 256, 192)]
    assert v.ok is False and len(card.calls) == 1 and "FAILED" in caplog.text, name
    print(name, v.why)


@needs_nvcc
def test_the_form_with_its_own_roundings_is_what_the_kernel_makes(card):
    """`rounded` says what is allowed: the kernel's errors are its errors (the interpreter's tensor core adds sixteen products exactly and rounds the sum once)."""
    for seed, fold in ((3, 128), (4, 64)):
        x, w = _case(256, 256, 640, seed=seed)
        y, own, want = _run(_ptx(), x, w, 3, fold), D.rounded(x, w, fold), x.double() @ w.double().t()
        a, b = (y.double() - want).pow(2).mean().sqrt(), (own.double() - want).pow(2).mean().sqrt()
        print(f"fold {fold}: {float(a / b):.5f} times")
        assert abs(float(a / b) - 1.0) < 0.004


def test_what_nobody_asks_for_and_what_cannot_be_is_cublas(card, monkeypatch, caplog):
    layer, x = _layer(n=96)
    D.mark(layer)
    with torch.inference_mode():
        assert D.maybe(layer, x) is None and "off the grid" in caplog.text and D.maybe(layer, x, torch.zeros(96)) is None and D.maybe(layer, x.float()) is None and D.maybe(layer, x[None]) is None
        layer, x = _layer()
        D.mark(layer)
        monkeypatch.setattr(D, "_capturing", lambda: True)
        assert D.maybe(layer, x) is None and (0, 256, 192) not in D.VERDICTS                          # inside a recording nothing is judged
        monkeypatch.setattr(D, "_capturing", lambda: False)
        monkeypatch.setattr(PR, "_formb_peer", lambda: True)
        assert D.maybe(layer, x) is None and "stage card" in caplog.text
        D.VERDICTS.clear()
        monkeypatch.setattr(PR, "_formb_peer", lambda: False)
        monkeypatch.setattr(D, "judge", lambda *a: (_ for _ in ()).throw(RuntimeError("no memory")))
        assert D.maybe(layer, x) is None and "no memory" in caplog.text and D.VERDICTS[(0, 256, 192)].ok is False
    assert not card.calls


@needs_nvcc
def test_one_layer_with_a_large_weight_stays_with_cublas_and_a_written_weight_is_looked_at_again(card):
    layer, x = _layer()
    other, _x = _layer(seed=5)
    D.mark(layer, other)
    layer(x)
    with torch.no_grad():
        other.weight[3, 4] = 300.0
    n = len(card.calls)
    assert torch.equal(other(x)[0], torch.nn.functional.linear(x, other.weight)) and len(card.calls) == n
    with torch.no_grad():
        other.weight[3, 4] = 0.0
    other(x)
    assert len(card.calls) == n + 1


def test_the_race_is_run_without_a_pause_and_decides_by_width():
    """A card at its power limit: alone the new way is faster, in a row it is not (the numbers of start13b_karte.py, 8 192 rows); at 2 048 rows it is in both."""
    from flliper.srt.layers import formhp_card_timer as T

    class Card:
        def __init__(self):
            self.t = 0.0

        def mark(self):
            return self.t

        def us(self, a, b):
            return b - a

    card, now = Card(), [0.0]

    def way(us):
        def fn():
            card.t += us
            now[0] += us / 1e6
        return fn

    got = T.sustained_us((way(9083.0), way(10022.0)), card, clock=lambda: now[0])
    assert got == pytest.approx([9083.0, 10022.0]) and not D.Cell(8192, *got).new and D.Cell(2048, 882.0, 755.0).new and not D.Cell(2048, 755.0, 755.0).new
    slow_start = {"n": 0}

    def settling():
        slow_start["n"] += 1
        us = 9000.0 if slow_start["n"] <= 8 else 10000.0                       # the first tenths of a second at a clock the card does not keep
        card.t += us
        now[0] += us / 1e6

    assert T.sustained_us((settling,), card, rounds=1, clock=lambda: now[0]) == pytest.approx([10000.0])
    assert T.sustained_us((way(400000.0),), card, rounds=1, clock=lambda: now[0]) == [None]


@needs_nvcc
def test_the_boot_judges_every_marked_shape_before_the_first_prompt(card, monkeypatch, caplog):
    """qwen-1224: start 15c, 24.12. -- the first prompt behind the start stood 6 s in this race. MUTANT: a boot that decides nothing leaves the first wide product to do it (as it was)."""
    (one, x), (same, _), (other, y) = _layer(), _layer(seed=5), _layer(n=128, k=64, seed=7)
    seen = []
    decide = D.decide
    monkeypatch.setattr(D, "decide", lambda v, rows, w: seen.append((tuple(rows.shape), tuple(w.shape))) or decide(v, rows, w))
    D.mark(one, None, same, other)
    with torch.inference_mode():
        assert D.decide_at_boot() == 2 and seen == [((130, 192), (256, 192)), ((130, 64), (128, 64))]          # one test a shape, with rows of its own
        assert D.VERDICTS[(0, 256, 192)].ok and D.VERDICTS[(0, 128, 64)].ok
        assert D.maybe(one, x) is not None and D.maybe(same, x) is not None and D.maybe(other, y) is not None and len(seen) == 2          # the prompts use it, none of them tests
        assert D.decide_at_boot() == 0 and len(seen) == 2


@needs_nvcc
def test_what_the_boot_cannot_judge_is_left_to_the_first_wide_pass(card, monkeypatch, caplog):
    layer, x = _layer()
    D.mark(layer)
    with torch.inference_mode():
        with monkeypatch.context() as m:
            m.setattr(D, "_room", lambda: D.BOOT_ROOM - 1)
            assert D.decide_at_boot() == 0 and not D.VERDICTS and "the first wide pass does it" in caplog.text
        with monkeypatch.context() as m:
            m.setattr(D, "judge", lambda *a: (_ for _ in ()).throw(RuntimeError("no memory")))
            assert D.decide_at_boot() == 0 and not D.VERDICTS                                                   # the test broke: no word about the kernel
        for name, value in (("_capturing", lambda: True), ("way", lambda: "0"), ("boot_on", lambda: False)):
            with monkeypatch.context() as m:
                m.setattr(D, name, value)
                assert D.decide_at_boot() == 0 and not D.VERDICTS
        assert D.maybe(layer, x) is not None and D.VERDICTS[(0, 256, 192)].ok
        # a kernel the boot finds WRONG stays off for the prompts as well
        D.VERDICTS.clear()
        card.fault = lambda got, a, w: got * 1.01
        assert D.decide_at_boot() == 1 and D.VERDICTS[(0, 256, 192)].ok is False and D.maybe(layer, x) is None
        gone, _ = _layer(n=128, k=64)
        D.mark(gone)
        del gone
        __import__("gc").collect()
        assert D.decide_at_boot() == 0                                                                          # a model that went leaves nothing to test


def test_the_boot_asks_before_anybody_is_served():
    import inspect

    from flliper.srt.layers.attention.qsa import rows_prewarm as RP
    from flliper.srt.managers import scheduler as S

    src = inspect.getsource(RP.run_boot_prewarm)
    assert __import__("flliper.srt.environ", fromlist=["envs"]).envs.FLLIPER_FORMHP_DENSE_H_BOOT.get() is True and D.boot_on()
    assert src.index("prompt_rows.decide_for(sigs)") < src.index("dense_prompt.decide_at_boot()") < src.index("sa.close_rows_prewarm_recording()")
    assert "run_boot_prewarm()" in inspect.getsource(S.Scheduler.warm_qsa_rows_forms)
    rows = D.boot_rows(2560, "cpu").float()
    big = rows.abs().amax(0)
    assert rows.shape == (D.TEST_ROWS, 2560) and float(big.max() / big.median()) > 20 and torch.equal(D.boot_rows(2560, "cpu").float(), rows)


def test_the_models_layers_are_marked_and_the_switch_is_registered():
    from flliper.srt import environ, formhp_pf2b_switches as sw
    from flliper.srt.models import qwen4_exp as q

    assert environ.envs.FLLIPER_FORMHP_DENSE_H.get() == "auto" and D.ENV in sw.NAMES
    src = pathlib.Path(q.__file__).read_text(encoding="utf-8")
    linear, attention = src.split("class Qwen4ExpLinearDecoderLayer(")[1].split("class Qwen4ExpAttentionDecoderLayer(")
    assert 'dense_prompt.mark(getattr(self.linear_attn, "in_proj_qkvz", None), getattr(self.linear_attn, "out_proj", None))' in linear
    assert 'dense_prompt.mark(getattr(self, "qkv_proj", None), getattr(self, "o_proj", None))' in attention


def test_the_call_is_the_launchers():
    """The stand-in above takes what the C++ launcher takes, in its order, and starts the kernels with its arguments."""
    src = (pathlib.Path(G.__file__).parent / "csrc" / "gemm" / "bf16_f16gemm.cuh").read_text(encoding="utf-8")
    sig = re.search(r"void bf16_f16gemm\(([^)]*)\)", src).group(1)
    assert [a.split()[-1] for a in sig.split(",")] == list(__import__("inspect").signature(OnHost.bf16_f16gemm).parameters)[1:]
    assert "widen_kernel<<<(unsigned) m, WIDEN, 0, st>>>(reinterpret_cast<const uint32_t*>(px), x.stride(0) / 2, (int) k, reinterpret_cast<uint32_t*>(ps), back);" in src
    assert "gemm_kernel<F><<<blocks, THREADS, SMEM, st>>>(maps, back, reinterpret_cast<uint32_t*>(py), (int) m, (int) row_tiles, (int) (k / KS), (int64_t) y.stride(0), (int) blocks);" in src
    assert "maps.x = bfh_map(ps, m, 2 * k), maps.w = bfh_map(pw, n, 2 * k);" in src and "float* const back = reinterpret_cast<float*>(ps + m * 2 * k);" in src


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
