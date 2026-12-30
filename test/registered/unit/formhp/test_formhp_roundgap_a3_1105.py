# SPDX-License-Identifier: Apache-2.0
"""formhp-roundgap-a3-1105 (order A3): the round boundary's ms per span, measured on the CPU desk with the KV elastic at the NF shape (48
layers, KVSTREAM on, six decoding seats, a waiting queue), plus the sub-span instrument itself. CPU only.

Pinned:
  * FORMHP-ROUNDGAP carries the kv_* sub-spans of rt_kv (sidemem / statecache / r1d / sideel / hold / land / fill / release / roomcopy,
    rt_kv_stage) and the s_* sub-spans of sched; the result sub-spans (r_wait / r_prep / r_tokens / r_stream / r_total) ride the line
    as ``result_spans=`` ("Zeile fehlt" -> red);
  * ACCEPTANCE (desk): the KV elastic's tick under KVSTREAM at the NF shape costs <= the budget per boundary (median), every part named;
    the measured table is printed (pytest -s) for the report.
"""
from __future__ import annotations

import importlib.util
import os
import statistics
import time
import types
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_kvstream as ks  # noqa: E402
from flliper.srt import formhp_kvstream_stage as kss  # noqa: E402
from flliper.srt import formhp_round_side as rs  # noqa: E402
from flliper.srt import formhp_roundgap as rg  # noqa: E402
from flliper.srt.pdflip import d_seat_vram as V  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

#: desk budget for the KV elastic's whole tick at the NF shape (median ms per boundary, this CPU; the live Soll is the gap <= 0.5 ms)
BUDGET_MS = 0.25


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_a3_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


KV = _sibling("test_formhp_kv_elastic_1026")
STAGES = (1000, 2000, 4000, 7000)


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    for m in (kss, rs, rg, fe):
        m.reset_for_tests()
    ke.set_boot_tokens(None)
    ke.install(None)
    # formhp-kv-stage-lean-1111: this file pins the FIXED-top tick (one-time grow, rt_kv_stage span), the LEAN=0 fallback
    monkeypatch.setenv(kss.LEAN_ENV, "0")
    monkeypatch.setattr(ks, "_PLAN", object())
    yield
    for m in (kss, rs, rg, fe):
        m.reset_for_tests()
    ke.set_boot_tokens(None)
    ke.install(None)


class _B:
    def __init__(self, decode=True):
        self.forward_mode = types.SimpleNamespace(is_decode=lambda: decode)


def _nf_world(monkeypatch):
    w = KV._world(L=48)
    ke.install(w.ex)
    monkeypatch.setattr(V, "_engage_kv_cap", lambda alloc, tokens, page: tokens)
    monkeypatch.setattr(ke, "resolved_stage_tokens", lambda env=None: STAGES)
    s = KV._sched(running_tokens=(2500, 1800, 900, 700, 400, 300), waiting_tokens=(3000, 1200), seats=6)
    ke.scheduler_tick(s)  # the one-time top grow
    assert w.ex.tokens == 7000
    return w, s


def _drive(s, n=2000):
    hist = {}
    for _ in range(n):
        rg.result_done(_B())
        t0 = time.perf_counter()
        ke.scheduler_tick(s)
        rg.span("rt_kv", t0)
        for k, v in rg._S["spans"].items():
            hist.setdefault(k, []).append(v)
        rg.launch(_B())
    return {k: (statistics.median(v), max(v)) for k, v in hist.items()}


def test_kv_tick_spans_at_the_nf_shape_within_budget(monkeypatch, capsys):
    w, s = _nf_world(monkeypatch)
    _drive(s, 200)  # warm
    got = _drive(s)
    with capsys.disabled():
        print("\nA3 desk spans (median / max ms per boundary):")
        for k, (m, x) in sorted(got.items(), key=lambda kv: -kv[1][0]):
            print(f"  {k:16s} {m:8.4f} {x:8.3f}")
    for k in ("kv_sidemem", "kv_statecache", "kv_r1d", "kv_sideel", "kv_hold", "kv_land", "kv_fill", "kv_release", "kv_roomcopy",
              "rt_kv_stage", "rt_kv"):
        assert k in got, (k, sorted(got))
    assert got["rt_kv"][0] <= BUDGET_MS, got


def test_line_carries_sub_spans_and_result_spans(monkeypatch, caplog):
    w, s = _nf_world(monkeypatch)
    with caplog.at_level("INFO"):
        for _ in range(rg.EVERY):
            rg.result_begin(_B())
            t = time.perf_counter()
            t = rg.res_span("r_wait", t)
            rg.res_span("r_tokens", t)
            rg.result_done(_B())
            ke.scheduler_tick(s)
            rg.launch(_B())
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith(rg.MARK + " n=")]
    assert lines and "kv_land:" in lines[0] and "rt_kv_stage:" in lines[0]
    assert "result_spans=" in lines[0] and "r_wait:" in lines[0] and "r_tokens:" in lines[0]


def test_mutant_result_spans_missing_is_red(monkeypatch, caplog):
    monkeypatch.setattr(rg, "result_begin", lambda batch=None: None)   # mutant: the result part not opened
    with caplog.at_level("INFO"):
        for _ in range(rg.EVERY):
            rg.result_begin(_B())
            rg.res_span("r_wait", time.perf_counter())
            rg.result_done(_B())
            rg.launch(_B())
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith(rg.MARK + " n=")]
    assert lines and "r_wait:" not in lines[0]


def test_sched_sub_spans_are_wired():
    import inspect

    from flliper.srt.managers import scheduler as S

    src = inspect.getsource(S.Scheduler.get_next_batch_to_run)
    for name in ("s_pre", "s_tick", "s_merge", "s_ticks", "s_admit", "s_decode"):
        assert f'span_next("{name}"' in src, name
    loop = inspect.getsource(S.Scheduler.event_loop_overlap)
    assert "_roundgap.result_begin(tmp_batch)" in loop and '_roundgap.res_span("r_total"' in loop
    from flliper.srt.managers.scheduler_components import batch_result_processor as B

    src = inspect.getsource(B.BatchResultProcessor.process_batch_result_decode) if hasattr(B, "BatchResultProcessor") else inspect.getsource(B)
    for name in ("r_wait", "r_prep", "r_tokens", "r_stream"):
        assert f'res_span("{name}"' in src, name
