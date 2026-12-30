# SPDX-License-Identifier: Apache-2.0
"""cxx-dauerschleife-1106 §29: CXXWARM runs the long-prefill kernels once in a short prefill BEFORE the wide grow phase. 230dl: the
boot's first long chunk (3584 rows of the grow phase, priced 3329 MiB by the plan) took +3428 MiB of torch allocated and OOMed -- the first
use of the long-prefill kernels (Triton cold loads, autotune, workspaces) rode on it; 230dk's steady chunks measured 0.6-0.7 MiB / row.
FORMHP-CHUNK-FIT FIRST-CHUNK names the effect: the first wide chunks' growth against the plan and against the boot's steady per-row value."""

from __future__ import annotations

import logging
import types

from flliper.srt import formhp_chunk_fit as cf
from flliper.srt import formhp_cxxwarm as cw

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=5, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

MIB = 1 << 20


def test_the_prewarm_runs_first_with_its_own_prompt(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_CXXWARM_PREWARM", raising=False)
    ph = cw.plan(6, 2048, 8, 16384)
    pre, grow = ph[0], ph[1]
    assert pre.name == "prewarm" and pre.bs == 1 and pre.max_new == 1 and pre.prompt_len == 2112 and pre.prompt_base == cw.PREWARM_PROMPT_BASE
    assert grow.name == "grow" and grow.prompt_len == 16384
    a = cw.payload(pre, 32000)["input_ids"]
    b = cw.payload(grow, 32000)["input_ids"]
    assert a[0] != b[0] and a[:8] != b[:8]          # no radix prefix shared with the grow prompt: the grow phase stays full width
    assert cw.plan(6, 64, 8, 16384)[0].prompt_len == cw.PREWARM_MIN_ROWS
    monkeypatch.setenv("FLLIPER_FORMHP_CXXWARM_PREWARM", "0")
    assert cw.plan(6, 2048, 8, 16384)[0].name == "grow"


def test_the_catch_up_never_repeats_the_prewarm(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_CXXWARM_PREWARM", raising=False)
    base = cw.plan(1, 2048, 8, 8192)
    extra = cw.catchup_phases(base, [("tail", "bs1/track=True/interval=256")], 1)
    assert not any("prewarm" in p.name for p in extra)


def test_the_first_wide_chunks_name_their_growth_against_plan_and_steady(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(cf, "plan_need_bytes", lambda rows: int((75 + 0.908 * rows) * MIB))
    fit = types.SimpleNamespace()
    assert cf._first_chunk_line(fit, 64, 50 * MIB) is None                       # below FIRST_CHUNK_MIN_ROWS
    l1 = cf._first_chunk_line(fit, 3584, 3428 * MIB)                              # 230dl's first chunk
    assert "i=1 rows=3584 grown_mib=3428 plan_mib=3329 ratio=1.03" in l1 and "first_excess_mib=-" in l1
    cf._first_chunk_line(fit, 3761, int(2557 * MIB))                              # 230dk-like steady chunks
    l3 = cf._first_chunk_line(fit, 4375, int(2363 * MIB))
    assert "i=3" in l3 and "steady_mib_per_row=0.680" in l3
    assert "first_excess_mib=991" in l3                                           # 3428 - 3584 x 0.680
    cf._first_chunk_line(fit, 2959, int(2225 * MIB))
    assert cf._first_chunk_line(fit, 4096, int(2800 * MIB)) is None              # FIRST_CHUNK_LINES per boot
    assert sum(1 for m in caplog.messages if "FIRST-CHUNK" in m) == 4


def test_the_chunk_sample_feeds_the_first_chunk_line():
    import inspect

    assert "_first_chunk_line(self, int(rows), int(grow))  # §29" in inspect.getsource(cf.ChunkFit)
