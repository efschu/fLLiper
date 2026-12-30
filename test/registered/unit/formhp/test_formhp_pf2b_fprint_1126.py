# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-fprint-1126 (265): the number probe -- what a stage card computed, as a few numbers a row, comparable between two cards.

Z1D57 / Z1D58 (26.11.), werkzeug/pf2b_nadelkette.py, 72k tokens with 96 marker lines asked from the cache: today's path 0 of 96 wrong, PF2b on
5090 + both 3080 0, with v100a (layers 36-38) in the chain 17-76 (markers 12-15 and 17 wrong in every episode of one fixed prompt), with both
V100 71-92. The V100 stage was only ever checked against itself; (264) read the difference out of the source and was wrong at the device."""

from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_formhp_pf2b_compute_1cat_1110 as S  # noqa: E402  (the compute tests' CPU doubles)

from flliper.srt import formhp_pf2b_compute_1cat as VS  # noqa: E402
from flliper.srt import formhp_pf2b_meta as MT  # noqa: E402


def test_265_the_sketch_is_one_definition_on_both_stage_kinds_and_measures_a_relative_difference(monkeypatch):
    monkeypatch.delenv(MT.FPRINT_ENV, raising=False)
    assert (VS.FPRINT_K, VS.FPRINT_EVERY, VS.FPRINT_SEED, VS.FPRINT_ENV, VS.FPRINT_DIM_MAX) == (MT.FPRINT_K, MT.FPRINT_EVERY, MT.FPRINT_SEED, MT.FPRINT_ENV,
                                                                                               MT.FPRINT_DIM_MAX)
    long_row = torch.randn(16384, generator=torch.Generator().manual_seed(6))          # in_proj's [q | k | v | z] row: both cards sketch its first 10 240 values
    assert MT.fprint_rel(MT.fprint_row(long_row), VS.fprint_values(long_row[:10240].half())) < 0.01
    g = torch.Generator().manual_seed(5)
    for dim in (2560, 10240):
        row = torch.randn(dim, generator=g) * 3.0
        a, b = MT.fprint_row(row.bfloat16()), VS.fprint_values(row.half())           # a 3080's bf16 row, a V100's fp16 row: the same row
        assert len(a) == len(b) == MT.FPRINT_K + 1
        assert MT.fprint_rel(a, b) < 0.01 and abs(a[-1] - b[-1]) < 0.01 * b[-1], "the same row on two cards: the same numbers up to rounding"
        for eps in (0.05, 0.3, 1.0):                                                   # a row that differs by eps (relative): the sketch says about eps
            other = row + eps * torch.randn(dim, generator=g) * 3.0
            rel = MT.fprint_rel(MT.fprint_row(other), MT.fprint_row(row))
            assert 0.4 * eps < rel < 2.2 * eps, (dim, eps, rel)
        twice = MT.fprint_rel(MT.fprint_row(2.0 * row), MT.fprint_row(row))
        assert 0.99 < twice < 1.01, "a row twice too large reads 1.0"
    words = MT.fprint_word("L36.mlp_in", a) + " " + MT.fprint_word("y0", b) + " block=8 pos0=20544 rows=2048"
    got = MT.fprint_parse("FORMHP-PF2B-STAGE FPRINT card=3080a episode=3 layers=[36,39) " + words)
    assert sorted(got) == ["L36.mlp_in", "y0"] and MT.fprint_rel(got["L36.mlp_in"], a) < 1e-3
    # the pass's first block, and the blocks on the ABSOLUTE grid: an episode that began at row 4160 and one that began at 8256 probe the same rows
    assert MT.fprint_due(0) and MT.fprint_due(0, 4160, 2048) and not MT.fprint_due(3, 10304, 2048)
    a_ = [4160 + k * 2048 for k in range(1, 34) if MT.fprint_due(k, 4160 + k * 2048, 2048)]
    b_ = [8256 + k * 2048 for k in range(1, 32) if MT.fprint_due(k, 8256 + k * 2048, 2048)]
    assert a_ == b_ == [32832, 65600]
    monkeypatch.setenv(MT.FPRINT_ENV, "0")
    assert not MT.fprint_due(0) and not VS.fprint_on()


def test_265_layer_trace_hands_every_step_s_result_to_the_note():
    class Lay:
        def __init__(self):
            self.linear_attn = torch.nn.Identity()

        def _prepare_qwen4_exp_attn(self, h, residual, fb, *, ple_batch=None):
            return h + 1.0, residual

        def _prepare_qwen4_exp_mlp(self, h, residual, fb):
            return h * 2.0, residual

        def _run_qwen4_exp_mlp(self, h, fb):
            return h - 3.0

    lay, seen = Lay(), {}
    x = torch.ones(4, 6)

    def note(name, r):
        t = MT.fprint_first(r)
        seen[MT.FPRINT_STEP_NAMES[name]] = float(t[0, 0])

    with MT.layer_trace(lay, note=note) as trace:
        h, _ = lay._prepare_qwen4_exp_attn(x, None, None)
        h = lay.linear_attn(h)
        h, _ = lay._prepare_qwen4_exp_mlp(h, None, None)
        h = lay._run_qwen4_exp_mlp(h, None)
    assert seen == {"attn_in": 2.0, "attn_out": 2.0, "mlp_in": 4.0, "mlp_out": 1.0}
    assert [n for n, _i, _o in trace] == ["_prepare_qwen4_exp_attn", "linear_attn", "_prepare_qwen4_exp_mlp", "_run_qwen4_exp_mlp"]
    assert "_prepare_qwen4_exp_attn" not in lay.__dict__, "the shadows are taken away again"
    with MT.layer_trace(lay) as trace2:                      # without a note: as before
        lay._run_qwen4_exp_mlp(x, None)
    assert len(trace2) == 1
    assert MT.fprint_first((None, torch.zeros(3, dtype=torch.int64), torch.ones(2, 5))).shape == (2, 5) and MT.fprint_first(torch.ones(3)) is None


def test_265_the_v100_stage_takes_rows_of_its_buffers_and_says_them_behind_the_pass(monkeypatch):
    monkeypatch.delenv(VS.FPRINT_ENV, raising=False)
    D = 16
    st = VS.V100Stage.__new__(VS.V100Stage)
    st.spec = types.SimpleNamespace(rank=3, episode=7, layers=(36, 39))
    st.layers = [36, 37, 38]
    st._fp_dev = torch.zeros(VS.FPRINT_SLOTS, D, dtype=torch.float16)
    g = torch.Generator().manual_seed(9)
    x_in, y, blk = torch.randn(8, D, generator=g).half(), torch.randn(8, D, generator=g).half(), torch.randn(8, 4, generator=g).half()
    ctx = {"man": types.SimpleNamespace(seq=1)}
    seg = types.SimpleNamespace(pos0=32832, req=0)
    assert st._fp_block(ctx, types.SimpleNamespace(seq=3, rows=2048, segs=[types.SimpleNamespace(pos0=10304, req=0)])) is None, "off the grid, not the first"
    rec = st._fp_block(ctx, types.SimpleNamespace(seq=14, rows=2048, segs=[seg, types.SimpleNamespace(pos0=0, req=-1)]))
    assert rec["pos0"] == 32832 and rec["base"] == VS.FPRINT_SLOTS // 2, "pass 1 has the second half of the buffer"
    st._fp_take(rec, "x0", x_in, 0)
    st._fp_take(rec, "xm", x_in, 4)
    st._fp_take(rec, "L36.mlp_in", blk, 0)
    st._fp_take(rec, "L36.routed", None, 0)                  # a buffer the layer kind does not have: left out
    st._fp_take(rec, "y0", y, 0)
    lines = st.fprint_lines(ctx["fp"])
    assert len(lines) == 1 and "FPRINT rank=3 episode=7 layers=[36,39) block=14 pos0=32832 " in lines[0]
    got = MT.fprint_parse(lines[0])
    assert sorted(got) == ["L36.mlp_in", "x0", "xm", "y0"]
    assert MT.fprint_rel(got["x0"], MT.fprint_row(x_in[0])) < 1e-3 and MT.fprint_rel(got["xm"], MT.fprint_row(x_in[4])) < 1e-3
    assert MT.fprint_rel(got["L36.mlp_in"], MT.fprint_row(blk[0])) < 1e-3 and MT.fprint_rel(got["y0"], MT.fprint_row(y[0])) < 1e-3
    assert st.fprint_lines(None) == [] and st.fprint_lines([]) == []
    # a pass queued behind (the other parity) writes the other half
    ctx0 = {"man": types.SimpleNamespace(seq=2)}
    first = st._fp_block(ctx0, types.SimpleNamespace(seq=0, rows=2048, segs=[types.SimpleNamespace(pos0=4160, req=0)]))
    assert first["base"] == 0 and first["pos0"] == 4160, "a pass's first block is always taken"
    # the half is the bound: a block of this stage takes 4 + (1 + 9) x 3 = 34 rows, three of them fit in 128 slots, the fourth is not taken
    per = 4 + (1 + len(VS.FPRINT_LAYER_FIELDS)) * 3
    assert per == 34 and VS.FPRINT_SLOTS // 2 == 128
    for j in range(per):
        st._fp_take(first, f"m{j}", x_in, 0)
    for k in range(1, 3):
        r = st._fp_block(ctx0, types.SimpleNamespace(seq=14 + 16 * (k - 1), rows=2048, segs=[types.SimpleNamespace(pos0=32768 * k, req=0)]))
        for j in range(per):
            st._fp_take(r, f"n{j}", x_in, 0)
    assert len(ctx0["fp"]) == 3 and sum(len(r["rows"]) for r in ctx0["fp"]) == 102
    assert st._fp_block(ctx0, types.SimpleNamespace(seq=46, rows=2048, segs=[types.SimpleNamespace(pos0=98304, req=0)])) is None
    monkeypatch.setenv(VS.FPRINT_ENV, "0")
    assert st._fp_block({"man": types.SimpleNamespace(seq=0)}, types.SimpleNamespace(seq=0, rows=2048, segs=[seg])) is None
    import inspect

    src = inspect.getsource(VS.V100Stage.queue_block)
    assert src.index('self._fp_take(fpb, "x0", a.x_in, 0)') < src.index("].replay()") < src.index('self._fp_take(fpb, f"L{l}.attn_in"') < src.index('self._fp_take(fpb, "y0"')
    assert "for nm, fld in FPRINT_LAYER_FIELDS:" in src
    assert "_tap.copy_(a.blk_in[0])" in inspect.getsource(VS.OneCatParts.parts), "the attention block's input is tapped inside the layer's graph"
    assert 'self.fprint_lines(s.get("fp"))' in inspect.getsource(VS.V100Stage.finish_pass)



def test_266_the_mix_reference_is_the_model_s_hc_read_and_tells_the_two_readings_of_the_norm_apart():
    """Z1D59 (76ed5aeb6f), layer 36, the row at position 32768, a 3080 against v100a on one prompt: the stage's input agrees (rel 0.06 =
    the noise of the one differing header token), "L36.attn_out" rel 2.4 at rms x 2.08, "L36.mlp_in" rel 1.28 at rms x 1.06, "L36.mlp_out" rel 4.5
    at rms x 5.2 -- the first thing the V100 layer computes is already another vector. The reference says which reading of the norm's table a
    3080 computes: the model's own code, re-stated here from layers/hyperconnection (GroupedGemmaRMSNorm, ``_mix_compute``)."""
    from flliper.srt.layers.hyperconnection import GroupedGemmaRMSNorm

    HC, H, LR, PAD = 4, 32, 6, 2
    g = torch.Generator().manual_seed(266)
    norm = GroupedGemmaRMSNorm(HC * H, eps=1e-6, group_size=H)
    w = (torch.randn(HC * H, generator=g) * 0.3).clamp(-0.6, 1.5)
    norm.weight.data.copy_(w)
    down, inject = torch.randn(LR, HC * H, generator=g) * 0.2, torch.randn(HC, HC * H, generator=g) * 0.2
    up = torch.randn(HC * H, LR, generator=g) * 0.5
    x = torch.randn(3, HC * H, generator=g) * 2.0
    xn = norm(x)                                                                      # x_norm * (1.0 + weight)
    mix = torch.nn.functional.silu(torch.nn.functional.linear(xn, down) / HC)          # _mix_compute, line for line
    mix = torch.sigmoid(torch.nn.functional.linear(mix, up)).unflatten(-1, (HC, H))
    want = (mix * xn.unflatten(-1, (HC, H))).mean(dim=-2)
    table = 1.0 + w                                                                   # formhp_pf2b_v100w 'gemma': the table carries 1 + w
    tab_down = torch.cat([down, inject, torch.zeros(PAD, HC * H)])                    # 'hc_down': [down | block_inject | zero rows]
    got1 = VS.hc_mix_reference(x[1], table, tab_down, up, HC, LR, 1e-6)
    got2 = VS.hc_mix_reference(x[1], 1.0 + table, tab_down, up, HC, LR, 1e-6)
    torch.testing.assert_close(got1, want[1], atol=1e-5, rtol=1e-4)                   # the table as the multiplier: the model's read
    assert MT.fprint_rel(MT.fprint_row(got2), MT.fprint_row(want[1])) > 0.3, "1 + the table is another vector: the two lines tell them apart"
    # the read's injection logits and the combine behind the block (``_combine_compute``, line for line), then the MLP's own read of the result
    blk = torch.randn(3, H, generator=g)
    w_inj = 2 * torch.sigmoid(torch.nn.functional.linear(xn, inject) / HC)
    comb = (x.unflatten(-1, (HC, H)) + blk.unsqueeze(-2) * w_inj.unsqueeze(-1)).flatten(-2)
    r1, inj1 = VS.hc_read_reference(x[1], table, tab_down, up, HC, LR, 1e-6)
    torch.testing.assert_close(r1, want[1], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(VS.hc_combine_reference(x[1], blk[1], inj1, HC), comb[1], atol=1e-5, rtol=1e-4)


def test_266_layer_trace_reaches_into_the_gdn_block_and_the_moe_by_dotted_names():
    class Sub(torch.nn.Module):
        def __init__(self, k):
            super().__init__()
            self.k = k

        def forward(self, x):
            return x * self.k, None                      # a linear's (out, bias) pair

    class Lay:
        def __init__(self):
            self.linear_attn = torch.nn.Module()
            self.linear_attn.in_proj_qkvz = Sub(2.0)
            self.linear_attn.norm = Sub(3.0)
            self.mlp = torch.nn.Module()
            self.mlp.gate = Sub(5.0)

    lay, seen = Lay(), {}
    x = torch.ones(4, 6)
    with MT.layer_trace(lay, MT.FPRINT_STEPS, note=lambda n, r: seen.__setitem__(MT.FPRINT_STEP_NAMES[n], float(MT.fprint_first(r)[0, 0]))) as trace:
        lay.linear_attn.in_proj_qkvz(x)
        lay.linear_attn.norm(x.reshape(8, 3))            # a row a head: [rows * heads, dv]
        lay.mlp.gate(x)
    assert seen == {"qkvz": 2.0, "normed": 3.0, "logits": 5.0} and len(trace) == 3
    assert not lay.linear_attn.norm._forward_hooks and not lay.mlp.gate._forward_hooks, "the hooks are taken away again"
    assert set(MT.LAYER_STEPS) < set(MT.FPRINT_STEPS)
