# SPDX-License-Identifier: Apache-2.0
"""formhp-dense-1026 (the > 16-row strand): the FP8 dense GEMMs at 17..64 rows pick their kernel from CUDA-graph timings on the live card. CPU only
(the timer is injected; the GEMV kernel itself runs under the Triton interpreter).

Pinned:
  * the wide GEMV (``max_rows`` up to 64, BLOCK_M 32 / 64) equals the dequantised fp64 reference for rows 17 / 33 / 48 / 64, with and without the
    one-launch split-K, both e4m3 decodes -- and the default ``max_rows`` still refuses 17 rows (every old caller unchanged);
  * ``tune``: the fastest candidate wins only at >= 5 % gain over the default lane, a candidate that raises or declines is skipped, an untimeable default
    keeps itself, the log line names default / best / gain / candidates;
  * the candidate set: the W8A8 backends, then GEMV tiles whose CTA count lies between half and eight times the SM count (the first, heuristic one
    excepted); no duplicates; ``allow_gemv=False`` is the W8A8 backends only;
  * ``pick``: tunes once per (N, K, row tile) and caches (including 'keep default'), never inside a capture (nothing cached, the default lane), never past
    the time budget, never for <= small-T or > 64 rows, never when switched off or for CPU tensors, any failure keeps the default;
  * ``FormhpDenseFp8LinearMethod.apply``: <= small-T rows unchanged, a ``gemv`` decision calls the GEMV with the chosen tile and ``max_rows=64`` (bias
    added), a ``w8a8`` decision runs that backend, no decision = the default W8A8.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import subprocess
import sys
import textwrap
import types

import pytest
import torch

from flliper.srt.layers.quantization import formhp_fp8_autotune as at
from flliper.srt.layers.quantization import formhp_fp8_gemv as fg
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

_PY = fg.__file__.rsplit("/flliper/", 1)[0]


def _run(code: str) -> str:
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY)
    p = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], env=env, capture_output=True, text=True, timeout=1500)
    out = [l for l in p.stdout.splitlines() if l.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    return out[0][4:]


# ----------------------------------------------------------------------------------------------------------------------------
def test_the_wide_gemv_equals_the_reference_for_17_to_64_rows():
    res = _run("""
        import json, torch
        from flliper.srt.layers.quantization import formhp_fp8_gemv as fg
        g = torch.Generator().manual_seed(11)
        out = []
        for N, K in ((96, 1024), (70, 768)):
            w = torch.randn(N, K, generator=g) * 0.5
            s = (w.abs().amax(1) / 448.0).float()
            codes = (w / s[:, None]).to(torch.float8_e4m3fn)
            for M in (17, 33, 48, 64):
                x = torch.randn(M, K, generator=g)
                ref = (x.double() @ (codes.double() * s[:, None].double()).t()).float()
                for native in (False, True):
                    for sk in (False, True):
                        cfg = fg.default_gemv_config(M, N, K, 4)
                        cfg = (cfg[0], 128, 2, 4, 2) if sk else cfg
                        y = fg.formhp_fp8_gemv(x, codes, s.unsqueeze(1), torch.float32, cfg=cfg, native=native, sk=sk, max_rows=64)
                        out.append([N, K, M, native, sk, float((y - ref).abs().max() / ref.abs().max()), fg.block_m_for(M)])
        refuse = fg.formhp_fp8_gemv(torch.randn(17, 1024), codes[:96, :1024], s[:96].unsqueeze(1), torch.float32)
        print("RES " + json.dumps([out, refuse is None, fg.gemv_bucket(17), fg.gemv_bucket(33), fg.gemv_bucket(64)]))
    """)
    import json

    rows, refused, b17, b33, b64 = json.loads(res)
    assert refused and (b17, b33, b64) == (32, 64, 64)
    assert len(rows) == 2 * 4 * 2 * 2
    for N, K, M, native, sk, err, bm in rows:
        assert err < 1e-5 and bm == (32 if M <= 32 else 64), (N, K, M, native, sk, err, bm)


def test_block_m_and_the_default_max_rows():
    assert [fg.block_m_for(r) for r in (1, 16, 17, 32, 33, 64)] == [16, 16, 32, 32, 64, 64]
    assert fg.GEMV_MAX_ROWS == 16 and fg.GEMV_WIDE_MAX_ROWS == 64


# ----------------------------------------------------------------------------------------------------------------------------
def _timer(table):
    def timer(fn):
        return table[fn()]
    return timer


def _run_factory(raises=(), declines=()):
    def run(kind, spec):
        key = (kind, spec)
        if key in raises:
            raise RuntimeError("compile failed")
        return lambda: key
    return run


DEF = ("w8a8", "cutlass")


def _cands(**kw):
    return at.candidates(2560, 4096, 32, 170, **kw)


def test_tune_switches_only_at_five_percent_gain_and_skips_failures():
    cands = _cands()
    gemv = [c for c in cands if c[0] == "gemv"]
    assert len(gemv) >= 2
    table = {c: 100.0 for c in cands}
    table[DEF] = 100.0
    table[gemv[1]] = 40.0
    table[gemv[0]] = 60.0
    dec, line = at.tune(2560, 4096, 32, _run_factory(), DEF, 170, timer=_timer(table))
    assert dec == at.Decision("gemv", gemv[1][1], 40.0, 100.0)
    assert "best=gemv:" in line and "gain=2.50x" in line and "SWITCH" in line and "default=w8a8:cutlass 100.0us" in line
    # 4 % faster: noise, keep the default
    table = {c: 100.0 for c in cands}
    table[gemv[0]] = 96.0
    dec, line = at.tune(2560, 4096, 32, _run_factory(), DEF, 170, timer=_timer(table))
    assert dec is None and "keep default" in line
    # a faster candidate that fails to compile is not a candidate; the next best wins
    table = {c: 100.0 for c in cands}
    table[gemv[0]], table[gemv[1]] = 10.0, 50.0
    dec, line = at.tune(2560, 4096, 32, _run_factory(raises={gemv[0]}), DEF, 170, timer=_timer(table))
    assert dec.spec == gemv[1][1] and dec.us == 50.0


def test_an_untimeable_default_keeps_itself():
    def run(kind, spec):
        raise RuntimeError("cutlass declines")

    dec, line = at.tune(2560, 4096, 32, run, DEF, 170, timer=lambda fn: fn())
    assert dec is None and "not timeable" in line


def test_candidate_set():
    cands = _cands()
    assert cands[:3] == [("w8a8", "cutlass"), ("w8a8", "torch"), ("w8a8", "triton")]
    gemv = [c[1] for c in cands if c[0] == "gemv"]
    assert len(set(gemv)) == len(gemv)
    first = fg.default_gemv_config(32, 2560, 4096, 170)
    assert gemv[0] == tuple(first)
    for bn, bk, split, warps, stages in gemv[1:]:
        ctas = -(-2560 // bn) * split
        assert 85 <= ctas <= 8 * 170 and (split == 1 or 4096 // split >= 2 * bk)
    assert all(c[0] == "w8a8" for c in _cands(allow_gemv=False))


# ----------------------------------------------------------------------------------------------------------------------------
class FakeX:
    is_cuda = True
    dtype = torch.bfloat16
    device = "cuda:0"
    shape = (24, 4096)

    def dim(self):
        return 2

    def numel(self):
        return 24 * 4096


class FakeMethod:
    def small_t(self):
        return 16


def _layer(n=2560, k=4096):
    return types.SimpleNamespace(weight=types.SimpleNamespace(shape=(k, n)), weight_scale=None)


@pytest.fixture(autouse=True)
def _clean():
    at.reset()
    yield
    at.reset()


def test_pick_tunes_once_per_key_caches_and_never_tunes_in_a_capture(monkeypatch):
    calls = []
    monkeypatch.setattr(at, "_capturing", lambda: True)
    monkeypatch.setattr(at, "tune", lambda *a, **k: (calls.append(a[:3]) or (at.Decision("gemv", (32, 128, 1, 4, 3), 5.0, 9.0), "line")))
    assert at.pick(FakeMethod(), _layer(), FakeX()) is None and calls == [] and at.decisions() == {}       # in a capture: nothing tried, nothing cached
    monkeypatch.setattr(at, "_capturing", lambda: False)
    d = at.pick(FakeMethod(), _layer(), FakeX())
    assert d.kind == "gemv" and calls == [(2560, 4096, 32)]
    assert at.pick(FakeMethod(), _layer(), FakeX()) is d and len(calls) == 1                                  # cached
    assert at.pick(FakeMethod(), _layer(n=16480), FakeX()) == d and len(calls) == 2                           # another shape tunes again
    # in a capture, a CACHED decision is served
    monkeypatch.setattr(at, "_capturing", lambda: True)
    assert at.pick(FakeMethod(), _layer(), FakeX()) is d


def test_pick_keeps_the_default_for_no_gain_budget_failure_and_out_of_range_rows(monkeypatch):
    monkeypatch.setattr(at, "_capturing", lambda: False)
    monkeypatch.setattr(at, "tune", lambda *a, **k: (None, "keep"))
    assert at.pick(FakeMethod(), _layer(), FakeX()) is None and (2560, 4096, 32) in at.decisions()           # 'keep default' is cached too
    x16, x65 = FakeX(), FakeX()
    x16.numel = lambda: 16 * 4096
    x65.numel = lambda: 65 * 4096
    assert at.pick(FakeMethod(), _layer(), x16) is None and at.pick(FakeMethod(), _layer(), x65) is None
    assert (2560, 4096, 32) in at.decisions() and len(at.decisions()) == 1
    at.reset()
    monkeypatch.setattr(at, "_env", lambda name, default: 0 if name == "FLLIPER_FORMHP_FP8_AUTOTUNE_BUDGET_S" else default)
    at._TUNED_S[0] = 1.0
    boom = []
    monkeypatch.setattr(at, "tune", lambda *a, **k: boom.append(1))
    assert at.pick(FakeMethod(), _layer(), FakeX()) is None and boom == []                                    # budget spent: no tuning
    at.reset()
    monkeypatch.setattr(at, "_env", lambda name, default: default)

    def broken(*a, **k):
        raise RuntimeError("graph capture refused")

    monkeypatch.setattr(at, "tune", broken)
    assert at.pick(FakeMethod(), _layer(), FakeX()) is None                                                   # any failure keeps the default
    monkeypatch.setattr(at, "enabled", lambda: False)
    assert at.pick(FakeMethod(), _layer(), FakeX()) is None
    cpu = FakeX()
    cpu.is_cuda = False
    monkeypatch.setattr(at, "enabled", lambda: True)
    assert at.pick(FakeMethod(), _layer(), cpu) is None


# ----------------------------------------------------------------------------------------------------------------------------
def _method():
    from flliper.srt.layers.quantization.formhp_dense_fp8 import FormhpDenseFp8LinearMethod

    return FormhpDenseFp8LinearMethod()


def test_apply_routes_by_the_decision(monkeypatch):
    m = _method()
    seen = []
    monkeypatch.setattr(m, "apply_w8a8", lambda layer, x, bias=None, backend=None: (seen.append(("w8a8", backend)) or "W8A8"))
    monkeypatch.setattr(m, "apply_w8a16", lambda layer, x, bias=None, cfg=None: (seen.append("w8a16") or "W8A16"))
    monkeypatch.setattr(m, "lane", lambda x: "w8a8")
    layer = types.SimpleNamespace(weight=torch.zeros(8, 4), weight_scale=torch.ones(4, 1))
    x = torch.zeros(24, 8)
    # no decision (CPU / not tuned): the default lane, exactly as before
    assert m.apply(layer, x) == "W8A8" and seen == [("w8a8", None)]
    # a W8A8 backend decision
    seen.clear()
    monkeypatch.setattr(at, "pick", lambda method, lyr, xx: at.Decision("w8a8", "torch", 5.0, 9.0))
    assert m.apply(layer, x) == "W8A8" and seen == [("w8a8", "torch")]
    # a GEMV decision: the chosen tile, up to 64 rows, bias added
    seen.clear()
    got = {}

    def fake_gemv(xx, w_nk, sc, dt, cfg=None, native=None, sk=None, max_rows=16):
        got.update(cfg=cfg, max_rows=max_rows, wshape=tuple(w_nk.shape))
        return torch.ones(xx.shape[0], 4)

    monkeypatch.setattr(at, "pick", lambda method, lyr, xx: at.Decision("gemv", (64, 128, 2, 4, 3), 5.0, 9.0))
    monkeypatch.setattr(fg, "formhp_fp8_gemv", fake_gemv)
    y = m.apply(layer, x, bias=torch.full((4,), 2.0))
    assert got == {"cfg": (64, 128, 2, 4, 3), "max_rows": 64, "wshape": (4, 8)} and float(y[0, 0]) == 3.0 and seen == []
    # a declining tuned GEMV falls back to the default lane
    monkeypatch.setattr(fg, "formhp_fp8_gemv", lambda *a, **k: None)
    assert m.apply(layer, x) == "W8A8"
    # <= small-T rows: the W8A16 lane, never the tuner
    seen.clear()
    monkeypatch.setattr(m, "lane", lambda xx: "w8a16")
    monkeypatch.setattr(at, "pick", lambda *a: (_ for _ in ()).throw(AssertionError("the tuner must not run at small T")))
    assert m.apply(layer, x) == "W8A16"
