# SPDX-License-Identifier: Apache-2.0
"""formhp-bf16narrow-1104 (D3-4a, Paketplan v8 §4 D3): the raced BF16 GEMV tile runs with BLOCK_M 16 at <= 16 rows where the card shows it
bit-identical to the wide (BLOCK_M 64) tile. CPU only; the bits of the card are the eager self-test's (``narrow_verdict``), pinned here by its logic.

Pinned:
  * the kernel at BLOCK_M 16 with the wide tile's BN / BK / SPLIT (Triton interpreter, fp32 operands): matches the oracle, deterministic, counters back
    at 0, for rows 1 / 8 / 16 and splits 1 / 2 / 4 -- the masked row block is right;
  * ``narrow_verdict``: identical bits + not slower = ON; one differing value = declined with the count; non-deterministic = declined; slower = declined
    (the timings are reported);
  * ``maybe``: <= 16 rows serve the narrow tile once the verdict is ON, 17+ rows the wide tile; the verdict is made once per (card, shape, tile) on an
    eager call, never inside a capture (the wide tile serves there); a capture without the narrow workspace serves the wide tile, never cuBLAS; a
    declined or raising verdict keeps the wide tile; FLLIPER_FORMHP_BF16_GEMV_NARROW=0 = the wide tile; default on;
  * FEATURE-EFFECT ``bf16-narrow-bm`` gets the ratio and the byte-floor physics.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import subprocess
import sys
import textwrap

import torch

from flliper.srt.layers.quantization import formhp_bf16_gemv as bg
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=240, suite="base-a-test-cpu")

_PY = bg.__file__.rsplit("/flliper/", 1)[0]
CPU = torch.device("cpu")
WIDE = (64, 32, 128, 2, 4, 4)


def _run(code: str) -> str:
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY)
    p = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], env=env, capture_output=True, text=True, timeout=1500)
    out = [ln for ln in p.stdout.splitlines() if ln.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    return out[0][4:]


def test_narrow_tile_matches_the_oracle_and_is_deterministic_under_the_interpreter():
    res = _run("""
        import torch
        from flliper.srt.layers.quantization import formhp_bf16_gemv as bg
        torch.manual_seed(0)
        bad = []
        for (n, k) in ((100, 300), (64, 512)):
            w = (torch.randn(n, k) * 0.05).float()
            for rows in (1, 8, 16):
                x = torch.randn(rows, k).float()
                orc = x @ w.t()
                for split in (1, 2, 4):
                    wide = (64, 32, 128, split, 4, 3)
                    cfg = bg.narrow_cfg(wide)
                    assert cfg == (16, 32, 128, split, 4, 3)
                    bufs = bg._buffers(torch.device("cpu"), n, cfg, allocate=True)
                    o1 = torch.empty(rows, n); o2 = torch.empty_like(o1)
                    bg.launch(x, w, o1, cfg, bufs); bg.launch(x, w, o2, cfg, bufs)
                    rel = float((o1 - orc).norm() / orc.norm())
                    same = bool(torch.equal(o1.view(torch.int32), o2.view(torch.int32)))
                    cnt0 = split == 1 or int(bufs[1].abs().sum()) == 0
                    if rel > 1e-5 or not same or not cnt0:
                        bad.append((n, k, rows, split, rel, same, cnt0))
        print("RES", bad)
    """)
    assert res == "[]", res


def _fake_timer(times):
    seq = list(times)
    return lambda fn: (fn(), seq.pop(0))[1]


def _exact(x, w, out, cfg, bufs):
    out.copy_((x.float() @ w.float().t()).to(out.dtype))


def _verdict(monkeypatch, launch, times):
    bg.reset()
    monkeypatch.setattr(bg, "launch", launch)
    monkeypatch.setattr(bg, "_buffers", lambda *a, **k: (torch.empty(0), torch.empty(0)))
    torch.manual_seed(1104)   # 7xc: w (and the probe rows narrow_verdict draws) were unseeded -> the injected error could land inside the tolerance by chance
    w = (torch.randn(64, 256) * 0.05).to(torch.bfloat16)
    return bg.narrow_verdict(64, 256, WIDE, w, CPU, timer=_fake_timer(times))


def test_verdict_on_for_identical_bits_and_not_slower(monkeypatch):
    ok, nus, wus, why = _verdict(monkeypatch, _exact, [20.0, 15.0])
    assert ok and (nus, wus) == (15.0, 20.0) and why == ""
    ok, nus, wus, _ = _verdict(monkeypatch, _exact, [20.0, 20.0])
    assert ok  # equal time is not slower


def test_verdict_declines_one_differing_value(monkeypatch):
    def launch(x, w, out, cfg, bufs):
        _exact(x, w, out, cfg, bufs)
        if cfg[0] == bg.NARROW_BM and x.shape[0] == 8:
            out[3, 5] = (out[3, 5].float() + 8.0).to(torch.bfloat16)   # a real error, absolute +8: never inside the relative tolerance (|v| ~ N(0, 0.8); one ulp is within it)
    ok, nus, wus, why = _verdict(monkeypatch, launch, [20.0, 10.0])
    assert not ok and nus is None and "rows 8" in why and "differs" in why and "1 of 512" in why


def test_verdict_declines_nondeterminism_and_a_slower_tile(monkeypatch):
    st = [0]

    def flaky(x, w, out, cfg, bufs):
        _exact(x, w, out, cfg, bufs)
        if cfg[0] == bg.NARROW_BM:
            st[0] += 1
            if st[0] % 2 == 0:
                out[0, 0] = (out[0, 0].float() * 2.0 + 1.0).to(torch.bfloat16)   # a real error (formhp-p2b-1107: one ulp is within the tolerance now)
    ok, _n, _w, why = _verdict(monkeypatch, flaky, [20.0, 10.0])
    assert not ok and "not repeatable" in why
    ok, nus, wus, why = _verdict(monkeypatch, _exact, [20.0, 21.0])
    assert not ok and (nus, wus) == (21.0, 20.0) and "not faster" in why


def _route(monkeypatch, verdict=(True, 10.0, 20.0, "")):
    bg.reset()
    monkeypatch.delenv("FLLIPER_FORMHP_BF16_GEMV_NARROW", raising=False)
    monkeypatch.setattr(bg, "_is_cuda", lambda t: True)
    monkeypatch.setattr(bg, "_stream_id", lambda d: 7)
    monkeypatch.setattr(bg, "_race_room", lambda *a, **k: True)         # the card has the room a race takes
    calls = {"decide": 0, "verdict": 0, "cfgs": []}

    def fake_decide(n, k, bucket, w, dev, **kw):
        calls["decide"] += 1
        return (WIDE, 40.0, 100.0)

    def fake_verdict(n, k, cfg, w, dev, **kw):
        calls["verdict"] += 1
        if isinstance(verdict, Exception):
            raise verdict
        return verdict

    def fake_launch(x, w, out, cfg, bufs):
        calls["cfgs"].append(tuple(cfg))
        out.fill_(3.0)

    monkeypatch.setattr(bg, "decide", fake_decide)
    monkeypatch.setattr(bg, "narrow_verdict", fake_verdict)
    monkeypatch.setattr(bg, "launch", fake_launch)
    monkeypatch.setattr(bg, "_capturing", lambda: False)
    monkeypatch.setattr(bg, "_buffers", lambda *a, **k: (torch.empty(0), torch.empty(0)))
    return calls


def _w():
    return (torch.randn(64, 256) * 0.05).to(torch.bfloat16)


def test_maybe_serves_the_narrow_tile_at_16_rows_or_fewer_only(monkeypatch):
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_BF16_GEMV_NARROW.get() is True and bg.narrow_on()
    calls = _route(monkeypatch)
    w = _w()
    for rows in (1, 8, 16):
        assert bg.maybe(torch.randn(rows, 256).to(torch.bfloat16), w, None) is not None
    assert bg.maybe(torch.randn(17, 256).to(torch.bfloat16), w, None) is not None
    assert bg.maybe(torch.randn(48, 256).to(torch.bfloat16), w, None) is not None
    assert calls["cfgs"] == [bg.narrow_cfg(WIDE)] * 3 + [WIDE, WIDE]
    assert calls["decide"] == 1 and calls["verdict"] == 1  # once per (card, shape, tile)


def test_capture_before_the_verdict_serves_the_wide_tile_and_decides_nothing(monkeypatch):
    calls = _route(monkeypatch)
    w = _w()
    bg.maybe(torch.randn(48, 256).to(torch.bfloat16), w, None)  # the race, eager (48 rows: no verdict yet)
    monkeypatch.setattr(bg, "_capturing", lambda: True)
    assert bg.maybe(torch.randn(8, 256).to(torch.bfloat16), w, None) is not None
    assert calls["verdict"] == 0 and calls["cfgs"][-1] == WIDE
    monkeypatch.setattr(bg, "_capturing", lambda: False)
    bg.maybe(torch.randn(8, 256).to(torch.bfloat16), w, None)
    assert calls["verdict"] == 1 and calls["cfgs"][-1] == bg.narrow_cfg(WIDE)


def test_capture_without_the_narrow_workspace_serves_the_wide_tile_never_cublas(monkeypatch):
    calls = _route(monkeypatch)
    w = _w()
    bg.maybe(torch.randn(8, 256).to(torch.bfloat16), w, None)  # eager: verdict ON
    monkeypatch.setattr(bg, "_capturing", lambda: True)
    monkeypatch.setattr(bg, "_buffers", lambda dev, n, cfg, allocate: None if cfg[0] == bg.NARROW_BM else (torch.empty(0), torch.empty(0)))
    assert bg.maybe(torch.randn(8, 256).to(torch.bfloat16), w, None) is not None
    assert calls["cfgs"][-1] == WIDE


def test_declined_or_raising_verdict_and_the_switch_keep_the_wide_tile(monkeypatch, caplog):
    for v in ((False, None, None, "rows 8: BM 16 differs from BM 64 in 3 of 512 values"), RuntimeError("no card")):
        calls = _route(monkeypatch, v)
        w = _w()
        bg.maybe(torch.randn(8, 256).to(torch.bfloat16), w, None)
        bg.maybe(torch.randn(8, 256).to(torch.bfloat16), w, None)
        assert calls["cfgs"] == [WIDE, WIDE] and calls["verdict"] == 1
    calls = _route(monkeypatch)
    monkeypatch.setenv("FLLIPER_FORMHP_BF16_GEMV_NARROW", "0")
    bg.maybe(torch.randn(8, 256).to(torch.bfloat16), _w(), None)
    assert calls["cfgs"] == [WIDE] and calls["verdict"] == 0


def test_feature_effect_line_gets_ratio_and_physics(monkeypatch):
    from flliper.srt import feature_effect as fe
    from flliper.srt import feature_effect_lines as fel

    monkeypatch.setattr(fe, "on", lambda: True)
    monkeypatch.setitem(fe._STATE, "t0", None)  # a fresh window: no flush between the two observations
    f = fe._FEATURES.pop(fel.BN16, None)
    try:
        fel.bf16_narrow(16384, 2560, True, 30.0, 40.0, 46.8, "")
        fel.bf16_narrow(96, 2560, False, None, None, 0.3, "rows 8: BM 16 differs from BM 64 in 3 of 768 values")
        g = fe._FEATURES[fel.BN16]
        assert g.samples["metric"] == [0.75] and abs(g.samples["phys"][0] - 46.8 / 40.0) < 1e-9
        assert g.counters == {"on": 1.0, "declined": 1.0, "bits_differ": 1.0}
        ev = fe.evaluate(g, 60.0)
        assert ev["verdict"] in ("OK", "AT_PHYSICS", "IMPL_GAP") and "shapes_on=1" in ev["extra"]
    finally:
        fe._FEATURES.pop(fel.BN16, None)
        if f is not None:
            fe._FEATURES[fel.BN16] = f


def test_every_narrow_tile_of_the_race_candidates_compiles_for_sm86_and_sm120():
    """The narrow variant of every BM-64 candidate the race can pick for the NF host's shapes compiles (frontend through ptxas, no card)."""
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY)
    code = textwrap.dedent("""
        import torch
        from flliper.srt.layers.quantization import formhp_bf16_gemv as bg
        from flliper.test import triton_compile_check as tcc
        shapes = ((2560, 6144), (16384, 2560), (13312, 2560), (1280, 2560), (2560, 640), (320, 10240), (512, 2560))
        seen = set()
        with tcc.capture(bg, "_bf16_gemv_kernel") as rec:
            for (n, k) in shapes:
                w = torch.empty(n, k, dtype=torch.bfloat16)
                for sm in (170, 68):
                    for cfg in bg.candidates(n, k, 64, sm):
                        ncfg = bg.narrow_cfg(cfg)
                        key = (ncfg, k if cfg[3] == 1 else 0, n % cfg[1])
                        if key in seen:
                            continue
                        seen.add(key)
                        for rows in (1, 8, 16):
                            x = torch.empty(rows, k, dtype=torch.bfloat16)
                            out = torch.empty(rows, n, dtype=torch.bfloat16)
                            bufs = (torch.empty(ncfg[3] * ncfg[0] * n, dtype=torch.float32), torch.zeros(-(-n // ncfg[1]), dtype=torch.int32)) if ncfg[3] > 1 else (out, out)
                            bg.launch(x, w, out, ncfg, bufs)
        bad = []
        for cc_ in (86, 120):
            res = tcc.compile_all(rec, cc=cc_)
            bad += [str(cc_) + " " + kk + " -> " + e for kk, e in res if e is not None]
        print("RES", [len(rec), bad[:3]])
    """)
    p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=1700)
    out = [ln for ln in p.stdout.splitlines() if ln.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    import ast

    n, bad = ast.literal_eval(out[0][4:])
    assert n >= 10 and bad == [], (n, bad)
