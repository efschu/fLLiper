# SPDX-License-Identifier: Apache-2.0
"""qwen-v100-1223 (FORMHP-QSA-PROMPT): a prompt's rows attend through Basalt's prompt kernel (jit_kernel/qsa_prompt_rows, layers/attention/qsa/prompt_rows). No card: the kernel's own PTX (nvcc,
sm_120) runs in the interpreter, its asynchronous copies delivered only at the wait that completes them.

  * the kernel against the FP64 form of the attention: lists of every length around a tile, with holes, counted, empty; the log-sum-exp; nothing written outside its outputs;
  * planted faults are caught, a forgotten wait too;
  * the boot: the self-test decides, the timing says what it costs (or decides, FLLIPER_FORMHP_QSA_PROMPT=auto), a fault or no room keeps today's kernel and says so; the REAL rows launcher and the
    REAL boot warm-up lead here, with one row as with thousands (v100-1224); a recorded round of up to 64 rows does not;
  * what the launcher is called with is what the C++ launcher declares, in that order.
"""
from __future__ import annotations

import contextlib
import functools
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

import test_formhp_qwen_hc_prompt_1223 as T  # noqa: E402  -- nvcc and the include paths
from ptx_more_1223 import More  # noqa: E402

from flliper.jit_kernel import qsa_prompt_rows as K  # noqa: E402
from flliper.srt import formhp_kvint8 as kvi8  # noqa: E402
from flliper.srt.layers.attention.qsa import prompt_rows as P  # noqa: E402
from flliper.srt.layers.attention.qsa import sparse_attn as sa  # noqa: E402
from flliper.srt.layers.hc_read_prompt import Cell  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=180, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

needs_nvcc = T.needs_nvcc
CPU = torch.device("cpu")
HEADS, KV, HD = 24, 2, 256
GEO = kvi8.geometry(KV, HD)
SCALE = HD ** -0.5
JIT = K._jit_qsa_prompt_rows_module


# ---- build ------------------------------------------------------------------------------------------------------------------------------------------------------------------------
class _Stop(Exception):
    pass


def _build(mode="-ptx", change=None, arch=(12, 0)):
    import tvm_ffi.cpp as cpp

    from flliper.jit_kernel import utils as ju

    got = {}

    def fake(name, **kw):
        got.update(kw)
        raise _Stop()

    with tempfile.TemporaryDirectory(prefix="qpr-") as d, mock.patch.dict(os.environ, {"TVM_FFI_CACHE_DIR": d}), mock.patch.object(cpp, "load_inline", fake), ju.override_jit_cuda_arch(*arch):
        with contextlib.suppress(_Stop):
            getattr(JIT, "__wrapped__", JIT)(HEADS, KV)
        src = "\n".join(got["cuda_sources"]) + "\n"
        cuh = pathlib.Path(re.search(r'#include "([^"]+qsa_prompt_rows\.cuh)"', src).group(1))
        if change is not None:
            text = cuh.read_text(encoding="utf-8")
            new = change(text)
            assert new != text, "the mutation found nothing to change"
            (pathlib.Path(d) / "qsa_prompt_rows.cuh").write_text(new, encoding="utf-8")
            src = src.replace(str(cuh), str(pathlib.Path(d) / "qsa_prompt_rows.cuh"))
        cu, out = pathlib.Path(d) / "cuda.cu", pathlib.Path(d) / "out"
        cu.write_text(src, encoding="utf-8")
        cmd = [T._nvcc(), mode, str(cu), "-o", str(out), "-Xcompiler", "-fPIC", f"-arch=sm_{arch[0]}{arch[1]}"] + (["-Xptxas", "-v"] if mode == "-c" else []) \
            + list(got.get("extra_cuda_cflags", [])) + ["-I" + str(pathlib.Path(i).resolve()) for i in T._tvm_includes() + list(got.get("extra_include_paths", []))]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
        assert p.returncode == 0, f"nvcc rc={p.returncode}\n{(p.stdout + p.stderr)[-3000:]}"
        return out.read_text(encoding="utf-8") if mode == "-ptx" else p.stdout + p.stderr


@functools.lru_cache(maxsize=1)
def _ptx():
    return _build()


class OnHost:
    """The JIT module with the C++ launcher's parameters (test_the_call_is_the_launchers) and grid; the kernel's PTX on the tensors' own memory."""

    def __init__(self, ptx, late=True):
        self.ptx, self.late, self.calls = ptx, late, []

    def qsa_prompt_rows(self, q, k_pool, v_pool, row_bytes, rows, counts, counted, scale, out, lse):
        self.calls.append((int(q.shape[0]), bool(counted)))
        assert all(t.is_contiguous() for t in (q, k_pool, v_pool, rows, counts, out, lse)) and rows.dtype == torch.int32 and out.dtype == q.dtype == torch.bfloat16
        bufs, seen, call = {}, {}, []
        for a in (q, k_pool, v_pool, int(row_bytes), rows, counts if counted else 0, int(rows.shape[1]), float(scale) * 1.4426950408889634, out, lse):
            if isinstance(a, torch.Tensor):
                if a.data_ptr() not in seen:
                    seen[a.data_ptr()] = f"b{len(bufs)}"
                    bufs[f"b{len(bufs)}"] = a.view(torch.uint8).reshape(-1).numpy()
                a = seen[a.data_ptr()]
            call.append(a)
        More(self.ptx, "prompt_rows_kernel", late=self.late).run((int(q.shape[0]), KV * K.blocks(HEADS, KV)), 128, call, bufs)


@pytest.fixture
def host(monkeypatch):
    mod = OnHost(_ptx() if T._nvcc() and T._tvm_includes() else "")
    monkeypatch.setattr(K, "_jit_qsa_prompt_rows_module", lambda heads, kv: mod if (heads, kv) == (HEADS, KV) else pytest.fail(f"module for {heads}, {kv}"))
    monkeypatch.setattr(K, "unfit", lambda *a: None)
    monkeypatch.setattr(P, "_on_card", lambda q: True)
    for k, v in (("ok", None), ("why", ""), ("cells", []), ("launches", 0)):
        monkeypatch.setattr(P.RowsState, k, v)
    monkeypatch.delenv(P.ENV, raising=False)
    return mod


def _case(n, cap, cells, seed=0):
    g = torch.Generator().manual_seed(seed)
    rows = torch.stack([torch.randperm(cells, generator=g)[:cap] for _ in range(n)]).int()
    return P._q(n, HEADS, HD, CPU, g), P._pool(cells, GEO, CPU, g), P._pool(cells, GEO, CPU, g), rows


def _err(got, want, terms):
    return float(((got.double() - want.double()).abs() / terms.double().clamp_min(1e-30)).max())


# ---- the kernel --------------------------------------------------------------------------------------------------------------------------------------------------------------------
@needs_nvcc
@pytest.mark.parametrize("cap", [1, 15, 16, 17, 63, 64, 65, 131])
def test_a_row_attends_to_its_own_cells(host, cap):
    q, kp, vp, rows = _case(2, cap, 200, seed=cap)
    want, wl, terms = K.reference(q, kp, vp, GEO.row_bytes, KV, rows, SCALE)
    got, lse = K.prompt_rows(q, kp, vp, GEO.row_bytes, KV, rows, SCALE)
    assert _err(got, want, terms) <= 2.0 ** -6 and float((got == want).float().mean()) > 0.85
    assert float((lse - wl).abs().max()) < 1e-4


@needs_nvcc
def test_the_real_width(host):
    q, kp, vp, rows = _case(1, 2051, 3000, seed=7)
    want, wl, terms = K.reference(q, kp, vp, GEO.row_bytes, KV, rows, SCALE)
    got, lse = K.prompt_rows(q, kp, vp, GEO.row_bytes, KV, rows, SCALE)
    assert _err(got, want, terms) <= 2.0 ** -6 and float((lse - wl).abs().max()) < 1e-4


@needs_nvcc
def test_holes_counts_and_a_row_of_nothing(host):
    q, kp, vp, rows = _case(4, 70, 100, seed=3)
    holes = rows.clone()
    holes[0] = -1
    holes[1, ::3] = -1
    holes[2, :64] = -1                                                                             # whole tiles, the first ones, name no cell
    holes[3, 5:] = -1
    for r, cnt in ((holes, None), (rows, torch.tensor([0, 1, 33, 70], dtype=torch.int32))):
        want, wl, terms = K.reference(q, kp, vp, GEO.row_bytes, KV, r, SCALE, cnt)
        got, lse = K.prompt_rows(q, kp, vp, GEO.row_bytes, KV, r, SCALE, cnt)
        assert not bool(got[0].any()) and bool(torch.isinf(lse[0]).all()) and bool((lse[0] < 0).all())
        assert _err(got, want, terms) <= 2.0 ** -6
        assert float((lse[1:] - wl[1:]).abs().max()) < 1e-4


@needs_nvcc
def test_large_and_tiny_values_stay_finite(host):
    q, kp, vp, rows = _case(2, 40, 60, seed=5)
    q = (q.float() * torch.tensor([3000.0, 1e-6])[:, None, None]).to(torch.bfloat16)
    s = vp[:, 512:].contiguous().view(torch.float16)
    s[::2] = 500.0                                                                                 # beyond 256: the V tile is decoded with its scale divided
    vp[:, 512:] = s.view(torch.uint8)
    want, wl, terms = K.reference(q, kp, vp, GEO.row_bytes, KV, rows, SCALE)
    got, _lse = K.prompt_rows(q, kp, vp, GEO.row_bytes, KV, rows, SCALE)
    assert bool(torch.isfinite(got.float()).all()) and _err(got, want, terms) <= 2.0 ** -6


@needs_nvcc
def test_nothing_is_written_outside_and_nothing_read_outside(host):
    q, kp, vp, rows = _case(2, 20, 40, seed=9)
    lse, out = np.full(2 * HEADS * 4 + 256, 0xAB, np.uint8), np.full(2 * HEADS * HD * 2 + 256, 0xAB, np.uint8)
    b = {"Q": q.view(torch.uint8).reshape(-1).numpy().copy(), "K": kp.reshape(-1).numpy().copy(), "V": vp.reshape(-1).numpy().copy(), "R": rows.view(torch.uint8).reshape(-1).numpy().copy(),
         "out": out, "lse": lse}
    before = {k: v.copy() for k, v in b.items() if k.isupper()}
    More(_ptx(), "prompt_rows_kernel", late=True).run((2, KV), 128, ["Q", "K", "V", GEO.row_bytes, "R", 0, 20, 0.09, "out", "lse"], b)
    assert (out[-256:] == 0xAB).all() and (lse[-256:] == 0xAB).all() and all((b[k] == v).all() for k, v in before.items())


FAULTS = {
    "K's scale of the neighbouring group": ("__half2float(ksc[key * 4 + g])", "__half2float(ksc[key * 4 + (g ^ 1)])"),
    "V's scale of the neighbouring group": ("const int g = (db + h) >> 2;", "const int g = ((db + h) >> 2) ^ 1;"),
    "holes are attended": ("const bool c0 = (there >> c) & 1u", "const bool c0 = true"),
    "the other K/V head's codes": ("rr * row_bytes + kvh * HD + c * 16", "rr * row_bytes + (kvh ^ 1) * HD + c * 16"),
    "query values out of order": ("e = q_position(d);", "e = d;"),
    "the running sums are not rescaled": ("o[b][h][0] *= al0;", "o[b][h][0] *= 1.0f;"),
    "a warp's part joins without its weight": ("L += mw == -INFINITY ? 0.0f : S.lw[w][r] * ex2(mw - Mr);", "L += mw == -INFINITY ? 0.0f : S.lw[w][r];"),
    "V is used before it is there": ("cp_async_wait1();   // this tile's V is in (the next K may still be coming)", ""),
    "K is used before it is there": ("cp_async_wait1();   // this tile's K is in (its V may still be coming)", ""),
    "the next tile's rows come too late": ("r0 = r_a;\n", ""),
}


@needs_nvcc
@pytest.mark.parametrize("name", list(FAULTS))
def test_planted_faults_are_refused_by_the_self_test(host, monkeypatch, name):
    old, new = FAULTS[name]
    with monkeypatch.context() as m:
        m.setattr(K, "_jit_qsa_prompt_rows_module", JIT)
        host.ptx = _build(change=lambda text: text.replace(old, new) if text.count(old) == 1 else pytest.fail(f"{text.count(old)} x {old}"))
    monkeypatch.setattr(P, "_today", _todays)
    ok, why = P.selftest(CPU, HEADS, 131, SCALE, GEO, n=3)
    assert not ok, why


def _todays(q, kp, vp, rows, scale, counts, geo):
    """Today's kernel as the self-test sees it: the FP64 form, a unit in the last place off."""
    out, lse, _t = K.reference(q, kp, vp, geo.row_bytes, geo.kv_heads, rows, scale, counts)
    return (out.float() * (1 + 2.0 ** -8)).to(torch.bfloat16), lse


# ---- the boot ------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@needs_nvcc
def test_the_self_test_passes_and_the_timing_decides(host, monkeypatch, caplog):
    monkeypatch.setattr(P, "_today", _todays)
    monkeypatch.setattr(P, "TEST_ROWS", 3)
    monkeypatch.setattr(P, "selftest", functools.partial(P.selftest, n=3))
    monkeypatch.setattr(P, "timing", lambda *a: ([Cell(512, 2.0, 3.0, 0), Cell(8192, 9.0, 4.0, 0)], "said"))
    with caplog.at_level(logging.INFO):
        P.decide(CPU, HEADS, 131, SCALE, GEO)
    assert P.RowsState.ok is True, P.RowsState.why
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "FORMHP-QSA-PROMPT self-test PASSED" in text and "card time: said" in text
    q, kp, vp, rows = _case(70, 4, 40)
    monkeypatch.setenv(P.ENV, "auto")
    assert P.attend(q, kp, vp, rows, SCALE, None, GEO) is None                                     # today's is faster near 512
    monkeypatch.delenv(P.ENV)                                                                      # as a start has it: the exact one, whatever it costs
    out, lse = P.attend(q, kp, vp, rows, SCALE, None, GEO)
    assert out.shape == q.shape and lse.shape == (70, HEADS) and host.calls[-1] == (70, False)
    monkeypatch.setenv(P.ENV, "0")
    assert P.attend(q, kp, vp, rows, SCALE, None, GEO) is None
    P.decide(CPU, HEADS, 131, SCALE, GEO)                                                          # once a process
    assert len([r for r in caplog.records if "self-test" in r.getMessage()]) == 1


class FakeCard:
    def __init__(self):
        self.t = 0.0

    def hold(self, steps):
        pass

    def mark(self):
        return self.t

    def passed(self, mark):
        return False

    def us(self, a, b):
        return b - a


def test_the_timing_compares_the_same_cells_and_names_what_has_no_room(host, monkeypatch):
    card, seen = FakeCard(), {}

    def old(q, kp, vp, rows, scale, counts, geo, shared=False):
        assert shared, "timed against the way a pass goes today"
        seen[int(q.shape[0])] = (rows.data_ptr(), kp.data_ptr())
        assert int(rows.min()) >= 0 and int(rows.max()) < P.TIME_CELLS and bool((rows[:, 1:] > rows[:, :-1]).all())
        card.t += 5.0 * q.shape[0]

    def new(q, kp, vp, rb, kv, rows, scale, counts=None):
        assert seen[int(q.shape[0])] == (rows.data_ptr(), kp.data_ptr())
        card.t += 200.0 + 2.0 * q.shape[0]

    monkeypatch.setattr(P, "TIME_CELLS", 1024)
    monkeypatch.setattr(P, "_today", old)
    monkeypatch.setattr(K, "prompt_rows", new)
    cells, said = P.timing(CPU, HEADS, 131, SCALE, GEO, widths=(16, 128, 4096), card=card, room=(P.FREE_MIB << 20) + (40 << 20))
    assert [(c.rows, c.new) for c in cells] == [(16, False), (128, True)] and "rows=4096 not timed" in said and "rows=128 today 0.640 ms new 0.456 ms -> NEW" in said
    assert "rows=16 today 0.080 ms new 0.232 ms -> today (NEW all the same: it is exact)" in said and said.count("all the same") == 1
    monkeypatch.setenv(P.ENV, "auto")
    assert "all the same" not in P.timing(CPU, HEADS, 131, SCALE, GEO, widths=(16,), card=card, room=(P.FREE_MIB << 20) + (40 << 20))[1]


def test_a_short_pass_is_timed_against_the_blocks_it_has_today(host, monkeypatch):
    """Few rows' cells are shared out over several blocks each (sparse_attn.rows_splits); the self-test's reference is one block a row."""
    got = []
    monkeypatch.setattr(sa, "_launch_int8_rows", lambda *a: got.append(1))
    monkeypatch.setattr(sa, "_launch_int8_rows_split", lambda *a: got.append(a[-1]))
    monkeypatch.setattr(sa, "_get_rows_config", lambda n: (32, 8, 2))
    monkeypatch.setattr(sa, "_sms", lambda device: 170)
    q, kp, vp, rows = _case(8, 2051, 3000)
    for n in (8, 64):
        P._today(q[:1].expand(n, -1, -1).contiguous(), kp, vp, rows[:1].expand(n, -1).contiguous(), SCALE, None, GEO, True)
        assert got.pop() == sa.rows_splits(n, KV, 2051, 32, 170) > 1
    P._today(q, kp, vp, rows, SCALE, None, GEO)
    assert got == [1] and not host.calls


def test_a_fault_a_refusal_and_no_figure_are_said_loudly(host, monkeypatch, caplog):
    with caplog.at_level(logging.WARNING):
        monkeypatch.setattr(P, "selftest", lambda *a: (_ for _ in ()).throw(RuntimeError("no room")))
        P.decide(CPU, HEADS, 131, SCALE, GEO)
        assert P.RowsState.ok is False and "no room" in P.RowsState.why
        monkeypatch.setattr(P.RowsState, "ok", None)
        monkeypatch.setattr(P, "selftest", lambda *a: (False, "off by a lot"))
        P.decide(CPU, HEADS, 131, SCALE, GEO)
        assert P.RowsState.ok is False
        monkeypatch.setattr(P.RowsState, "ok", None)
        monkeypatch.setattr(P, "selftest", lambda *a: (True, "ok"))
        monkeypatch.setattr(P, "timing", lambda *a: ([Cell(512, None, None, 0)], "?"))
        P.decide(CPU, HEADS, 131, SCALE, GEO)
        assert P.RowsState.ok is True and P.RowsState.cells == []
        monkeypatch.setattr(P.RowsState, "ok", None)
        monkeypatch.setattr(K, "unfit", lambda *a: "8 heads")
        P.decide(CPU, HEADS, 131, SCALE, GEO)
        assert P.RowsState.ok is False
    text = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(text) == 3 and "could not be judged" in text[0] and "FAILED" in text[1] and "UNTIMED" in text[2]


# ---- the real call sites ---------------------------------------------------------------------------------------------------------------------------------------------------------------
@needs_nvcc
def test_the_real_rows_launcher_leads_every_pass_here_and_a_recorded_round_not(host, monkeypatch):
    launched = []
    monkeypatch.setattr(sa, "_launch_int8_rows", lambda *a: launched.append("one"))
    monkeypatch.setattr(sa, "_launch_int8_rows_split", lambda *a: launched.append("split"))
    monkeypatch.setattr(sa, "rows_splits", lambda *a: 1)
    monkeypatch.setattr(sa, "_get_rows_config", lambda n: (64, 8, 2))
    q, kp, vp, rows = _case(66, 9, 40)
    call = lambda n, **kw: sa.sparse_attn_rows_triton(q[:n], kp[:, None, :], vp[:, None, :], rows[:n].long(), SCALE, kv_int8=GEO, **kw)  # noqa: E731
    call(66)
    assert launched == ["one"] and not host.calls                                                  # not judged yet: today's kernel
    monkeypatch.setattr(P.RowsState, "ok", True)
    out, lse = call(66)
    want, wl, terms = K.reference(q, kp, vp, GEO.row_bytes, KV, rows, SCALE)
    assert launched == ["one"] and host.calls == [(66, False)] and _err(out, want, terms) <= 2.0 ** -6
    call(66, row_counts=torch.full((66,), 5))
    assert host.calls[-1] == (66, True)
    for n in (64, 8, 1):                                                                            # a short question's pass
        out, lse = call(n)
        assert host.calls[-1] == (n, False) and _err(out, want[:n], terms[:n]) <= 2.0 ** -6
    monkeypatch.setattr(P, "_capturing", lambda: True)
    call(66)                                                                                        # a recorded pass
    assert launched == ["one"] and len(host.calls) == 6
    call(64)                                                                                        # a recorded round of a model without a reader of its own for those
    assert launched == ["one", "one"] and len(host.calls) == 6
    monkeypatch.setattr(P, "_capturing", lambda: False)
    monkeypatch.setitem(sa._ROWS_PIN, "cfg", (64, 8, 2))                                            # one kernel for prompt and window is asked for
    call(66)
    assert launched == ["one"] * 3 and len(host.calls) == 6


def test_what_the_launcher_would_refuse_goes_to_todays_kernel(host, monkeypatch):
    monkeypatch.setattr(P.RowsState, "ok", True)
    q, kp, vp, rows = _case(70, 9, 40)
    wide = torch.zeros(40, 1056, dtype=torch.uint8)
    assert P.attend(q, wide[:, :528], vp, rows, SCALE, None, GEO) is None
    assert P.attend(q.float(), kp, vp, rows, SCALE, None, GEO) is None
    assert P.attend(q, kp, vp, rows.long(), SCALE, None, GEO) is None
    monkeypatch.setattr(K, "unfit", lambda *a: "cells of 530 bytes")
    assert P.attend(q, kp, vp, rows, SCALE, None, GEO) is None and not host.calls


def test_the_real_boot_warm_up_ends_with_the_decision(monkeypatch):
    from flliper.srt.layers.attention.qsa import rows_prewarm as W

    got = []
    monkeypatch.setattr(P, "decide", lambda *a: got.append(a))
    pool = torch.zeros(4, 1, 528, dtype=torch.uint8)
    sig = dict(heads=HEADS, head_dim=HD, dtype=torch.bfloat16, k=2051, k_pool=pool, v_pool=pool, source="derived", kv_int8=GEO, key=("a",))
    monkeypatch.setattr(sa, "derived_rows_prewarm_signatures", lambda: ([dict(sig, kv_int8=None, key=("b",)), sig], []))
    monkeypatch.setattr(sa, "rows_prewarm_signatures", lambda: [])
    monkeypatch.setattr(sa, "rows_launch_forms_of", lambda *a: [(1, (32, 8, 2))])
    monkeypatch.setattr(sa, "sparse_attn_rows_triton", lambda *a, **k: None)
    import flliper.srt.rank_role as rr

    monkeypatch.setattr(rr, "this_rank_is_form_a_worker", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a: types.SimpleNamespace(multi_processor_count=170, max_threads_per_multi_processor=1536))
    monkeypatch.setattr(W, "_make_inputs", lambda *a: (None, None, None))
    res = W.run_boot_prewarm()
    assert res is not None and res.status == "ok"
    assert len(got) == 1 and got[0][1:4] == (HEADS, 2051, 1 / 16) and got[0][4] is GEO


# ---- names -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_the_call_is_the_launchers():
    import inspect

    src = (pathlib.Path(K.__file__).parent / "csrc" / "attention" / "qsa_prompt_rows.cuh").read_text(encoding="utf-8")
    decl = re.search(r"\nvoid qsa_prompt_rows\((.*?)\) \{", src, re.S).group(1)
    assert [p.split()[-1] for p in decl.split(",")] == list(inspect.signature(OnHost.qsa_prompt_rows).parameters)[1:]


def test_the_cells_are_kvint8s():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(5, KV, HD, generator=g)
    packed = kvi8.pack_rows(x, KV, HD) if hasattr(kvi8, "pack_rows") else None
    if packed is None:
        pytest.skip("no packer")
    got = K.cells(packed.reshape(5, -1), GEO.row_bytes, KV)
    assert float((got - x.double()).abs().max()) <= float(x.abs().max()) / 120


@needs_nvcc
def test_it_builds_for_the_5090_and_the_3080_without_a_spill():
    for arch in ((12, 0), (8, 6)):
        out = _build("-c", arch=arch)
        assert "prompt_rows_kernel" in out and not any(int(x) for x in re.findall(r"(\d+) bytes spill", out)), out[-1200:]


def test_what_the_kernel_cannot_serve_is_named(monkeypatch):
    cuda = torch.device("cuda", 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d=None: (12, 0))
    assert K.unfit(cuda, 24, 2, 256, 528) is None
    assert "CUDA only" in K.unfit(CPU, 24, 2, 256, 528) and "8 heads" in K.unfit(cuda, 8, 1, 256, 264) and "cells of 530" in K.unfit(cuda, 24, 2, 256, 530)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d=None: (7, 0))
    assert "8.0+" in K.unfit(cuda, 24, 2, 256, 528)


def test_the_switch_is_registered_for_the_boot_and_the_running_server():
    from flliper.srt import formhp_pf2b_switches as S
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_QSA_PROMPT.get() == "1" == P.way() and P.ENV in S.NAMES


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
