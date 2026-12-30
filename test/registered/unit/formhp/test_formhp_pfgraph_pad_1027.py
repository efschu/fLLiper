# SPDX-License-Identifier: Apache-2.0
"""formhp-pfgraphpad-1027: the Form B prefill graphs' attention / GDN breaks hand their kernels a bucket-padded tail that is
ZERO, not graph-pool garbage, and the self-test's diagnosis names live rows only.

(dense lever towards > 7000 tok/s): every boot since formb77 turns every bucket off --
"FORMHP-PFGRAPH selftest bucket=64 ... rel_hidden=inf rel_hc=inf ... -> OFF (numerics: output 0: non-finite rows in the replay;
first_nonfinite=gdn@0:output)" (formb83 log lines 1478-2355, eager finite). Two defects in formhp_pfgraph.py:

  * _pf_linear_attention / _pf_attention pass the WHOLE bucket to the kernel; the rows past the live ones are what the graph
    segment left in its pool (torch.empty: any bit pattern, NaN/Inf included). A kernel that mixes rows inside a chunk (the
    chunked gated delta rule's intra-chunk products, 0 x NaN = NaN) carries that into LIVE rows; _pf_attention did not even zero
    its output tail (MoE / PLE breaks always did);
  * the GDN diagnosis checked its whole output BEFORE the tail was zeroed -- "gdn@0:output" named the padding garbage, not
    the first live non-finite row.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import types

import pytest
import torch

from flliper.srt import formhp_pfgraph as pf
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.fixture
def ctx(monkeypatch):
    def install(bucket, rows):
        c = types.SimpleNamespace(forward_batch=types.SimpleNamespace(num_token_non_padded_cpu=rows), num_tokens=bucket,
                                  raw_num_tokens=rows)
        monkeypatch.setattr(pf, "_context", lambda: c)
        return c

    return install


def _nan_tail(t, live):
    t[live:] = float("nan")
    return t


def test_gdn_kernel_that_mixes_rows_sees_a_zero_tail_and_live_rows_stay_finite(ctx, monkeypatch):
    from flliper.srt.layers import radix_linear_attention as rla

    ctx(8, 6)

    def chunked(mixed_qkv, a, b, output, layer_id):  # intra-chunk products over the whole chunk (0 x NaN = NaN)
        mix = 0.0 * (mixed_qkv.sum() + a.sum() + b.sum())
        output[:, :6] = (mixed_qkv[:6, :3] + mix).reshape(1, 6, 1, 3)

    monkeypatch.setattr(rla, "unified_linear_attention_with_output", chunked)
    q = _nan_tail(torch.ones(8, 5), 6)
    a = _nan_tail(torch.ones(8, 2), 6)
    b = _nan_tail(torch.ones(8, 2), 6)
    out = torch.full((1, 8, 1, 3), float("nan"))
    pf.linear_attention_break(q, a, b, out, 0)
    assert bool(torch.isfinite(out).all()) and bool((out[:, :6] == 1).all()) and torch.count_nonzero(out[:, 6:]) == 0
    assert bool((q[:6] == 1).all()) and torch.count_nonzero(q[6:]) == 0  # live rows untouched, the tail zero


def test_attention_zeroes_its_input_and_output_tails(ctx, monkeypatch):
    from flliper.srt.layers import radix_attention as ra

    ctx(8, 5)

    def attn(q, k, v, out, save, lid, **kw):
        out[:5] = q[:5] + 0.0 * (k.sum() + v.sum())

    monkeypatch.setattr(ra, "unified_attention_with_output", attn)
    q, k, v = (_nan_tail(torch.ones(8, 4), 5) for _ in range(3))
    out = torch.full((8, 4), float("nan"))
    pf.attention_break(q, k, v, out, True, 3)
    assert bool(torch.isfinite(out).all()) and bool((out[:5] == 1).all()) and torch.count_nonzero(out[5:]) == 0


def test_attention_break_keeps_none_inputs(monkeypatch):
    from flliper.srt.layers import radix_attention as ra

    seen = []
    monkeypatch.setattr(ra, "unified_attention_with_output", lambda q, k, v, out, save, lid, **kw: seen.append(lid))
    pf.attention_break(None, None, None, None, True, 11)
    assert seen == [11]


def test_the_diagnosis_names_live_rows_not_the_padding(ctx, monkeypatch):
    from flliper.srt.layers import radix_linear_attention as rla

    ctx(8, 6)
    monkeypatch.setattr(rla, "unified_linear_attention_with_output",
                        lambda q, a, b, out, lid: out[:, :6].fill_(1.0))  # writes the live rows only, the tail stays garbage
    with pf._diag_scope() as dg:
        pf.linear_attention_break(torch.ones(8, 5), torch.ones(8, 2), torch.ones(8, 2), torch.full((1, 8, 1, 3), float("nan")), 0)
    assert dg["first"] is None
    with pf._diag_scope() as dg:  # a really non-finite live row is named
        monkeypatch.setattr(rla, "unified_linear_attention_with_output",
                            lambda q, a, b, out, lid: out[:, :6].fill_(float("inf")))
        pf.linear_attention_break(torch.ones(8, 5), torch.ones(8, 2), torch.ones(8, 2), torch.zeros(1, 8, 1, 3), 7)
    assert dg["first"] == "gdn@7:output"
