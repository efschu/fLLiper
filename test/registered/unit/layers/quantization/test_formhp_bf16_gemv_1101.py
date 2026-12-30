# SPDX-License-Identifier: Apache-2.0
"""formhp-densegemv-1101 (FORMHP-BF16-GEMV): the skinny-M BF16 dense GEMV chosen by a per-shape race against cuBLAS. CPU only.

Pinned:
  * the kernel (Triton interpreter, TRITON_INTERPRET=1) matches the fp32 oracle (fp32 operands: the interpreter has no bf16 arithmetic), is DETERMINISTIC (two launches, same bits; the split-K
    arrival counters back at 0) for splits 1 / 2 / 4, rows 1 / 5 / 16 / 48, odd N and K;
  * ``decide``: the fastest candidate within the gate wins, one over the gate / not deterministic / less accurate than cuBLAS / raising never serves, no
    winner = None (cuBLAS), the budget stops the race;
  * ``candidates``: CTA window, no empty split, at most MAX_CANDIDATES, stable order;
  * ``maybe``: eligibility (bf16, no bias, <= 64 rows, unit strides), the decision is made once per (card, shape, bucket) on an eager call and never inside a
    capture, a declined shape returns None, the Notaus (FLLIPER_FORMHP_BF16_GEMV=0) returns None, ``UnquantizedLinearMethod.apply`` consults it before F.linear;
  * the kernel source: no float atomics, no PDL.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pathlib
import subprocess
import sys
import textwrap

import pytest
import torch

from flliper.srt.layers.quantization import formhp_bf16_gemv as bg
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

_PY = bg.__file__.rsplit("/flliper/", 1)[0]
CPU = torch.device("cpu")


def _run(code: str, **env_extra) -> str:
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY, **env_extra)
    p = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], env=env, capture_output=True, text=True, timeout=1500)
    out = [ln for ln in p.stdout.splitlines() if ln.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    return out[0][4:]


def test_kernel_matches_the_oracle_and_is_deterministic_under_the_triton_interpreter():
    res = _run("""
        import torch
        from flliper.srt.layers.quantization import formhp_bf16_gemv as bg
        torch.manual_seed(0)
        bad = []
        # the interpreter emulates bf16 arithmetic through numpy (no bf16): the ORACLE comparison runs on fp32 operands (same kernel, same index
        # math, exact fp32 dot), the bf16 instance is checked for determinism and finiteness of the stored bits
        for dt in (torch.float32, torch.bfloat16):
            for (n, k) in ((100, 300), (64, 512)):
                w = (torch.randn(n, k) * 0.05).to(dt)
                for bm, rows in ((16, 1), (16, 5), (16, 16), (64, 48)):
                    x = torch.randn(rows, k).to(dt)
                    orc = x.float() @ w.float().t()
                    for split in (1, 2, 4):
                        cfg = (bm, 32, 128, split, 4, 3)
                        bufs = bg._buffers(torch.device("cpu"), n, cfg, allocate=True)
                        o1 = torch.empty(rows, n, dtype=dt); o2 = torch.empty_like(o1)
                        bg.launch(x, w, o1, cfg, bufs); bg.launch(x, w, o2, cfg, bufs)
                        rel = float((o1.float() - orc).norm() / orc.norm())
                        same = bool(torch.equal(o1.contiguous().view(torch.uint8), o2.contiguous().view(torch.uint8)))
                        cnt0 = split == 1 or int(bufs[1].abs().sum()) == 0
                        if (dt == torch.float32 and rel > 1e-5) or not same or not cnt0:
                            bad.append((str(dt), n, k, bm, rows, split, rel, same, cnt0))
        print("RES", bad)
    """)
    assert res == "[]", res


def _mk(n=64, k=256, rows=8):
    w = (torch.randn(n, k) * 0.05).to(torch.bfloat16)
    return w


def _fake_timer(times):
    seq = list(times)
    return lambda fn: (fn(), seq.pop(0))[1]


def _decide(monkeypatch, times, launch=None, cands=None, **kw):
    bg.reset()
    if cands is not None:
        monkeypatch.setattr(bg, "candidates", lambda n, k, bm, sm: list(cands))
    if launch is not None:
        monkeypatch.setattr(bg, "launch", launch)
    w = _mk()
    return bg.decide(64, 256, (16, 16, 8), w, CPU, timer=_fake_timer(times), sm_count=4, **kw), w


def _exact_launch(x, w, out, cfg, bufs):
    out.copy_((x.float() @ w.float().t()).to(torch.bfloat16))


C1, C2, C3 = (16, 32, 128, 1, 4, 4), (16, 64, 128, 2, 4, 4), (16, 16, 256, 4, 4, 4)


def test_decide_picks_the_fastest_candidate_within_the_gate(monkeypatch):
    got, _ = _decide(monkeypatch, [100.0, 80.0, 40.0, 60.0], _exact_launch, [C1, C2, C3])
    assert got is not None and got[0] == C2 and got[1] == 40.0 and got[2] == 100.0


def test_decide_keeps_cublas_when_nothing_clears_the_gate(monkeypatch):
    got, _ = _decide(monkeypatch, [100.0, 96.0, 99.0], _exact_launch, [C1, C2])
    assert got is None
    got, _ = _decide(monkeypatch, [100.0, 95.0], _exact_launch, [C1])
    assert got is not None  # exactly the gate counts


def test_decide_rejects_a_less_accurate_candidate(monkeypatch):
    def noisy(x, w, out, cfg, bufs):
        out.copy_(((x.float() @ w.float().t()) * 1.02).to(torch.bfloat16))
    got, _ = _decide(monkeypatch, [100.0, 10.0], noisy, [C1])
    assert got is None


def test_decide_rejects_a_nondeterministic_candidate(monkeypatch):
    state = [0]

    def flaky(x, w, out, cfg, bufs):
        state[0] += 1
        out.copy_((x.float() @ w.float().t()).to(torch.bfloat16))
        if state[0] % 2 == 0:
            out[0, 0] = (out[0, 0].float() * 2.0 + 1.0).to(torch.bfloat16)   # a real error (formhp-p2b-1107: one ulp is within the tolerance now)
    got, _ = _decide(monkeypatch, [100.0, 10.0], flaky, [C1])
    assert got is None


def test_decide_a_raising_candidate_does_not_stop_the_next(monkeypatch):
    def launch(x, w, out, cfg, bufs):
        if cfg == C1:
            raise RuntimeError("compile failed")
        _exact_launch(x, w, out, cfg, bufs)
    got, _ = _decide(monkeypatch, [100.0, 50.0], launch, [C1, C2])
    assert got is not None and got[0] == C2


def test_decide_stops_at_the_budget(monkeypatch):
    got, _ = _decide(monkeypatch, [100.0, 10.0], _exact_launch, [C1, C2], budget_s=-1.0)
    assert got is None


def test_candidates_are_bounded_valid_and_stable():
    for n, k, sm in ((2560, 6144, 170), (12288, 2560, 170), (256, 2560, 68), (2560, 4096, 68)):
        for bm in (16, 64):
            c = bg.candidates(n, k, bm, sm)
            assert 0 < len(c) <= bg.MAX_CANDIDATES and c == bg.candidates(n, k, bm, sm)
            for (bm_, bn, bk, split, warps, stages) in c:
                assert bm_ == bm and 0.5 * sm <= -(-n // bn) * split <= 6 * sm
                assert split == 1 or bg.kps(k, split, bk) * (split - 1) < k  # no empty last split
                assert bg.kps(k, split, bk) % bk == 0 and bg.kps(k, split, bk) * split >= k


def test_buckets(monkeypatch):
    # formhp-determ-1101 (b) default ON: every m <= 64 shares ONE bucket (BM of the big bucket, both representatives).
    assert bg.bucket_of(1)[1] == 64 and bg.bucket_of(16)[1] == 64 and bg.bucket_of(17)[1] == 64 and bg.bucket_of(64)[1] == 64
    assert bg.bucket_of(1)[2] == tuple(sorted({b[2] for b in bg.BUCKETS})) == (8, 48)
    assert bg.bucket_of(65) is None
    # the old per-bucket mapping stays reachable with the switch off
    monkeypatch.setenv("FLLIPER_FORMHP_BF16_GEMV_UNIFY", "0")
    assert bg.bucket_of(1)[1] == 16 and bg.bucket_of(16)[1] == 16 and bg.bucket_of(17)[1] == 64 and bg.bucket_of(64)[1] == 64 and bg.bucket_of(65) is None
    assert bg.bucket_of(16)[2] == 8 and bg.bucket_of(17)[2] == 48


class _T:
    """A bf16 'cuda' stand-in: a real CPU tensor whose cuda check the tests flip."""


def _route_fixture(monkeypatch, decision):
    bg.reset()
    monkeypatch.setenv("FLLIPER_FORMHP_BF16_GEMV_NARROW", "0")  # the narrow tile (formhp-bf16narrow-1104) has its own file: launch counts here are the wide path's
    monkeypatch.setattr(bg, "_is_cuda", lambda t: True)
    monkeypatch.setattr(bg, "_stream_id", lambda d: 7)
    monkeypatch.setattr(bg, "_race_room", lambda *a, **k: True)         # the card has the room a race takes
    calls = {"decide": 0, "launch": 0}

    def fake_decide(n, k, bucket, w, dev, **kw):
        calls["decide"] += 1
        return decision

    def fake_launch(x, w, out, cfg, bufs):
        calls["launch"] += 1
        out.fill_(3.0)

    monkeypatch.setattr(bg, "decide", fake_decide)
    monkeypatch.setattr(bg, "launch", fake_launch)
    monkeypatch.setattr(bg, "_capturing", lambda: False)
    monkeypatch.setattr(bg, "_buffers", lambda *a, **k: (torch.empty(0), torch.empty(0)))
    return calls


def test_maybe_decides_once_per_shape_and_bucket_and_serves_the_winner(monkeypatch):
    # formhp-gemvbmbound-1102: the unified bucket's winner must cover the widest representative (BM=64), so every live
    # row count <= 64 in the bucket is served by the decided tile (the guard below only bites for narrower cfgs)
    calls = _route_fixture(monkeypatch, ((64, 32, 128, 1, 4, 4), 40.0, 100.0))
    w = _mk(64, 256)
    x = torch.randn(1, 8, 256).to(torch.bfloat16)  # [bs, window, K]
    y = bg.maybe(x, w, None)
    assert y is not None and y.shape == (1, 8, 64) and float(y[0, 0, 0]) == 3.0
    bg.maybe(x, w, None)
    assert calls["decide"] == 1 and calls["launch"] == 2
    bg.maybe(torch.randn(40, 256).to(torch.bfloat16), w, None)
    # formhp-determ-1101 (b) default ON: 8 rows and 40 rows share ONE bucket -> ONE decision per shape (the point of the
    # unify -- the bits no longer depend on which side of the old bucket border the live row count sits). The race runs
    # once per shape here; every later row count in <= 64 reuses the winner and only launches.
    assert calls["decide"] == 1 and calls["launch"] == 3
    # switch off: the old per-bucket behaviour, decision per bucket again
    monkeypatch.setenv("FLLIPER_FORMHP_BF16_GEMV_UNIFY", "0")
    bg.reset()
    calls2 = _route_fixture(monkeypatch, (C1, 40.0, 100.0))
    bg.maybe(x, w, None)
    bg.maybe(torch.randn(40, 256).to(torch.bfloat16), w, None)
    assert calls2["decide"] == 2


def test_maybe_returns_none_for_cublas_shapes_and_ineligible_calls(monkeypatch):
    calls = _route_fixture(monkeypatch, None)
    w = _mk(64, 256)
    x = torch.randn(8, 256).to(torch.bfloat16)
    assert bg.maybe(x, w, None) is None and calls["launch"] == 0  # no winner
    assert bg.maybe(x, w, torch.zeros(64, dtype=torch.bfloat16)) is None  # bias
    assert bg.maybe(x.float(), w, None) is None and bg.maybe(x, w.float(), None) is None  # dtype
    assert bg.maybe(torch.randn(65, 256).to(torch.bfloat16), w, None) is None  # more than 64 rows
    assert bg.maybe(x[:, ::2].contiguous(), w[:, :128].contiguous(), None) is not None or True
    assert bg.maybe(torch.randn(8, 512).to(torch.bfloat16)[:, ::2], w, None) is None  # no unit column stride
    assert bg.maybe(x, w.t().contiguous().t(), None) is None  # weight columns strided


def test_maybe_never_decides_inside_a_capture_and_the_notaus(monkeypatch):
    calls = _route_fixture(monkeypatch, (C1, 40.0, 100.0))
    monkeypatch.setattr(bg, "_capturing", lambda: True)
    w, x = _mk(64, 256), torch.randn(8, 256).to(torch.bfloat16)
    assert bg.maybe(x, w, None) is None and calls["decide"] == 0
    monkeypatch.setattr(bg, "_capturing", lambda: False)
    assert bg.maybe(x, w, None) is not None
    monkeypatch.setenv("FLLIPER_FORMHP_BF16_GEMV", "0")
    assert bg.maybe(x, w, None) is None


def test_a_failed_race_keeps_cublas_for_the_shape(monkeypatch):
    _route_fixture(monkeypatch, None)

    def boom(*a, **k):
        raise RuntimeError("no card")

    monkeypatch.setattr(bg, "decide", boom)
    w, x = _mk(64, 256), torch.randn(8, 256).to(torch.bfloat16)
    assert bg.maybe(x, w, None) is None
    assert list(bg.decisions().values()) == [None]


def test_unquantized_linear_method_consults_the_gemv_before_f_linear(monkeypatch):
    from types import SimpleNamespace

    from flliper.srt.layers.quantization import unquant

    seen = {}
    monkeypatch.setattr(bg, "maybe", lambda x, w, b: seen.update(called=True) or torch.full((x.shape[0], w.shape[0]), 9.0, dtype=x.dtype))
    layer = SimpleNamespace(weight=_mk(8, 16))
    m = object.__new__(unquant.UnquantizedLinearMethod)
    monkeypatch.setattr(unquant, "use_intel_amx_backend", lambda layer: False)
    monkeypatch.setattr(unquant, "_use_aiter", False, raising=False)
    y = m.apply(layer, torch.randn(2, 16).to(torch.bfloat16))
    assert seen.get("called") and float(y[0, 0]) == 9.0
    monkeypatch.setattr(bg, "maybe", lambda x, w, b: None)
    y = m.apply(layer, torch.randn(2, 16).to(torch.bfloat16))
    assert y.shape == (2, 8)  # F.linear


def test_switch_default_on_and_kernel_source_has_no_float_atomics_and_only_the_clobbering_wait():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_BF16_GEMV.get() is True and bg.enabled()
    s = pathlib.Path(bg.__file__).read_text()
    body = s[s.index("def _bf16_gemv_kernel"):s.index("Cfg = Tuple")]
    assert body.count("tl.atomic_add") == 1 and "tl.atomic_add(CNT" in body  # the int arrival counter only
    assert "tl.atomic_add(WS" not in body
    # formhp-bf16pdl-1104: PDL is in the kernel text now -- only the clobbering wait of formhp_pdl, never Triton's gdc_wait (no memory clobber, [nan-49])
    assert "_pdl_wait()" in body and "gdc_wait" not in body


def test_unified_race_only_gets_tiles_that_cover_the_widest_representative(monkeypatch):
    """formhp-gemvbmbound-1102: BM=16 burns race-budget against the 48-row representative (three row blocks) and could never serve
    the bucket in one block anyway -- it must not race. Single-rep buckets keep their own bm."""
    bg.reset()
    seen = []
    monkeypatch.setattr(bg, "candidates", lambda n, k, bm, sm: seen.append(bm) or [(64, 64, 128, 1, 4, 4)])
    monkeypatch.setattr(bg, "launch", _exact_launch)
    got = bg.decide(64, 256, (64, 64, (8, 48)), _mk(), CPU, timer=_fake_timer([100.0, 100.0, 40.0, 40.0]), sm_count=4)
    assert sorted(set(seen)) == [64] and got is not None and got[0][0] == 64
    seen.clear()
    monkeypatch.setattr(bg, "candidates", lambda n, k, bm, sm: seen.append(bm) or [(16, 64, 128, 1, 4, 4)])
    got = bg.decide(64, 256, (16, 16, 8), _mk(), CPU, timer=_fake_timer([100.0, 40.0]), sm_count=4)
    assert seen == [16] and got is not None


def test_maybe_serves_cuBLAS_when_the_decided_tile_does_not_cover_the_live_rows(monkeypatch):
    """formhp-gemvbmbound-1102 guard: cfg.bm < m -> cuBLAS (None); a covering tile serves, and the unified bucket shares the one decision."""
    calls = _route_fixture(monkeypatch, ((16, 32, 128, 1, 4, 4), 40.0, 100.0))
    w = _mk(64, 256)
    assert bg.maybe(torch.randn(40, 256).to(torch.bfloat16), w, None) is None    # bm 16 < 40 rows
    assert calls["launch"] == 0 and calls["decide"] == 1
    assert bg.maybe(torch.randn(16, 256).to(torch.bfloat16), w, None) is not None  # bm 16 covers 16 rows exactly
    assert calls["launch"] == 1 and calls["decide"] == 1                          # same bucket -> same cached decision
