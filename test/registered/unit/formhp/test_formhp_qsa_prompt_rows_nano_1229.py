# SPDX-License-Identifier: Apache-2.0
"""FORMHP-QSA-PROMPT with 16 and with 32 query heads over one K/V head (Mistral's Nano 95B and Flash 422B; the Qwen has 12 over each of two). The four warps of a row meet in shared memory, where each has laid its part of the
output, a slice of the dimensions at a time: halves of 16 heads do not fit there. The kernel was refused by its own static assertion then, and the server read its prompts with the old one. More than 16 heads are no block's work, one
product takes 16 rows: two blocks share them out, over the same cells.

On the harness of test_formhp_qwen_qsa_prompt_rows_1223: the kernel's own PTX in the interpreter, against the FP64 form of the attention."""

import functools
import logging
import os
import pathlib
import re
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import pytest  # noqa: E402

import test_formhp_qwen_qsa_prompt_rows_1223 as Q  # noqa: E402
from flliper.srt import formhp_kvint8 as kvi8  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

K, P = Q.K, Q.P


@functools.lru_cache(maxsize=None)
def _ptx(heads, kv):
    return Q._build()


def _form(monkeypatch, heads, kv):
    """The harness with this many query heads over this many K/V heads, a cell's row on the 16-byte grid of the K/V stream as the server packs it."""
    for name, v in (("HEADS", heads), ("KV", kv), ("GEO", kvi8.geometry(kv, Q.HD, 16))):
        monkeypatch.setattr(Q, name, v)


@pytest.fixture
def host(monkeypatch, request):
    heads, kv = getattr(request, "param", (16, 1))
    _form(monkeypatch, heads, kv)
    mod = Q.OnHost(_ptx(heads, kv) if Q.T._nvcc() and Q.T._tvm_includes() else "")
    monkeypatch.setattr(K, "_jit_qsa_prompt_rows_module", lambda h, k: mod if (h, k) == (heads, kv) else pytest.fail(f"module for {h}, {k}"))
    monkeypatch.setattr(K, "unfit", lambda *a: None)
    for k, v in (("ok", None), ("why", ""), ("cells", []), ("launches", 0)):
        monkeypatch.setattr(P.RowsState, k, v)
    monkeypatch.delenv(P.ENV, raising=False)
    return mod


@Q.needs_nvcc
@pytest.mark.parametrize("cap", [1, 16, 65, 131])
@pytest.mark.parametrize("host", [(16, 1), (15, 1), (28, 2), (32, 1), (48, 2)], indirect=True, ids=["16 over one", "15 over one", "14 over each of two", "32 over one", "24 over each of two"])
def test_a_row_attends_to_its_own_cells(host, cap):
    """Four slices, four, and the most heads that go into two; then two blocks a K/V head. MUTANT: two slices for all, the kernel is not built; the second block reads the cells of a K/V head that is not there."""
    q, kp, vp, rows = Q._case(2, cap, 200, seed=cap)
    want, wl, terms = K.reference(q, kp, vp, Q.GEO.row_bytes, Q.KV, rows, Q.SCALE)
    got, lse = K.prompt_rows(q, kp, vp, Q.GEO.row_bytes, Q.KV, rows, Q.SCALE)
    assert Q._err(got, want, terms) <= 2.0 ** -6 and float((got == want).float().mean()) > 0.85
    assert float((lse - wl).abs().max()) < 1e-4


@Q.needs_nvcc
@pytest.mark.parametrize("host", [(16, 1), (32, 1)], indirect=True, ids=["16 over one", "32 over one"])
def test_the_start_takes_it(host, monkeypatch, caplog):
    """The start's own judgement, with the lists as long as the model's: full, with holes, counted."""
    monkeypatch.setattr(P, "_today", Q._todays)
    monkeypatch.setattr(P, "selftest", functools.partial(P.selftest, n=2))
    monkeypatch.setattr(P, "timing", lambda *a: ([Q.Cell(8192, 9.0, 4.0, 0)], "said"))
    with caplog.at_level(logging.INFO):
        P.decide(Q.CPU, Q.HEADS, 2048, Q.SCALE, Q.GEO)
    assert P.RowsState.ok is True, P.RowsState.why
    assert "self-test PASSED" in caplog.text and P.OLD not in caplog.text


@Q.needs_nvcc
@pytest.mark.parametrize("heads", [16, 32])
def test_it_builds_for_the_5090_and_the_3080_without_a_spill(monkeypatch, heads):
    _form(monkeypatch, heads, 1)
    for arch in ((12, 0), (8, 6)):
        out = Q._build("-c", arch=arch)
        assert "prompt_rows_kernel" in out and not any(int(x) for x in re.findall(r"(\d+) bytes spill", out)), out[-1200:]


def test_how_the_query_heads_of_a_kv_head_are_shared_out(monkeypatch):
    """The flags of the models that ran before are the ones they had."""
    flags = []
    monkeypatch.setattr(K, "load_jit", lambda *a, extra_cuda_cflags, **k: flags.append(extra_cuda_cflags))
    build = getattr(K._jit_qsa_prompt_rows_module, "__wrapped__", K._jit_qsa_prompt_rows_module)
    for form in ((24, 2), (16, 1), (32, 1)):
        build(*form)
    assert flags == [["-DQPR_G=12", "-DQPR_KV=2"], ["-DQPR_G=16", "-DQPR_KV=1"], ["-DQPR_G=16", "-DQPR_KV=1", "-DQPR_SPLIT=2"]]
    assert [K.blocks(h, kv) for h, kv in ((24, 2), (16, 1), (32, 1), (64, 1), (20, 1), (8, 1), (17, 1), (65, 1), (128, 1), (24, 5), (24, 0))] == [1, 1, 2, 4, 2, 0, 0, 0, 0, 0, 0]


COMPILER = """RuntimeError: ninja exited with status 2
stdout:
[1/3] /usr/local/cuda/bin/nvcc -DQPR_G=16 cuda.cu
FAILED: cuda.o
/src/csrc/attention/qsa_prompt_rows.cuh(98): error: static assertion failed with "merge rows overlay the stages"
  static_assert(NWARP * G * Smem::OSTRIDE * 4 <= NWARP * 2 * HALF_BYTES, "merge rows overlay the stages");
1 error detected in the compilation of "cuda.cu"."""


@pytest.mark.parametrize("what, level, reason", [
    ("does not build", logging.ERROR, 'qsa_prompt_rows.cuh(98): error: static assertion failed with "merge rows overlay the stages"'),
    ("fails", logging.ERROR, "off by a lot"),
    ("does not fit", logging.WARNING, "the prompt kernel does not serve 8 heads over 1 of 256"),
    ("is switched off", logging.WARNING, "FLLIPER_FORMHP_QSA_PROMPT=0")])
def test_a_start_that_stays_with_the_old_kernel_says_so_in_one_line_and_why(monkeypatch, caplog, what, level, reason):
    """MUTANT: the compiler's pages, and somewhere behind them "today's rows kernel"."""
    monkeypatch.setattr(P.RowsState, "ok", None)
    monkeypatch.setattr(P.RowsState, "cells", [])
    monkeypatch.setattr(K, "unfit", lambda *a: "8 heads over 1 of 256" if what == "does not fit" else None)
    monkeypatch.setattr(P, "timing", lambda *a: ([Q.Cell(8192, 9.0, 4.0, 0)], "said"))

    def selftest(*a):
        if what == "does not build":
            raise RuntimeError(COMPILER)
        return (False, "off by a lot") if what == "fails" else (True, "ok")

    monkeypatch.setattr(P, "selftest", selftest)
    monkeypatch.setenv(P.ENV, "0" if what == "is switched off" else "1")
    with caplog.at_level(logging.INFO):
        P.decide(Q.CPU, 16, 2048, Q.SCALE, kvi8.geometry(1, 256, 16))
    said = [r for r in caplog.records if P.OLD in r.getMessage()]
    assert len(said) == 1 and said[0].levelno == level and "\n" not in said[0].getMessage() and reason in said[0].getMessage()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
