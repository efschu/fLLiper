"""ds41-1227 FORMHP-TIER-CALLS: the host card gives its expert kernel all rows of a prompt window at once, not a sub-chunk at a time.

A call has a price of its own (2.84 ms of the 5090's own experts, fitted over 50 passes of DeepSeek-V4.1): four a layer for 13 experts, twelve for the streamed ones.

  * the pieces: neighbours together up to the switch's rows, none is cut, 0 = a sub-chunk each, only for a kernel that takes any number of rows;
  * a pass through the server's own window, in one range and in two, a pass of 8 to 40 rows in sub-chunks of 8: the same answer, every lookup once (FORMHP-PASS-TALLY), one call a layer; the two ranges still overlap;
  * the streamed experts, wave by wave and side calls, too;
  * ds41-1228: a wide call sums into the window's own rows (the kernel with the bindings' contract, ``test_formhp_exl3_cuda_1121``): no buffer of its own, an own expert's call writes them, a streamed one adds
    to them; a kernel that does not add there is an error by name, and nothing stays lent.
"""

from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest
import torch

import formhp_wp11_kit as kit
import test_formhp_coldh2d_1031 as cold
from test_formhp_ranges_keep_their_way_1227 import once, server  # noqa: F401 -- a host with two partners whose passes run in two ranges, every one counted
from test_v100_pass_tally_1225 import counted, lib  # noqa: F401

from flliper.srt import formhp_pf_overlap as pfo
from flliper.srt.expfmt.kernel_impl import exl3_cuda as xc
from flliper.srt.layers.moe import formhp_tier_calls as TC
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=40, suite="base-a-test-cpu")


def test_neighbours_go_together_up_to_so_many_rows(monkeypatch):
    b = [(0, 2048), (2048, 2048), (4096, 2048), (6144, 1624)]
    assert TC.cut(b, 8192) == [(0, 7768)] and TC.cut(b, 4096) == [(0, 4096), (4096, 3672)] and TC.cut(b, 2048) == b
    assert TC.cut(b, 6144) == [(0, 6144), (6144, 1624)] and TC.cut([(0, 5000)], 2048) == [(0, 5000)] and TC.cut([], 8192) == []
    assert TC.cut([(0, 8), (16, 8)], 64) == [(0, 8), (16, 8)]                                  # (no neighbours)
    assert TC.pieces(5000, 2048) == [(0, 2048), (2048, 2048), (4096, 904)]                      # no boot format here: a call a sub-chunk
    monkeypatch.setattr(TC, "any_rows", lambda: True)
    assert TC.pieces(5000, 2048) == [(0, 5000)] and TC.pieces(16384, 2048) == [(0, 8192), (8192, 8192)] and TC.pieces(0, 2048) == []
    for value, rows in (("0", 2048), ("1024", 2048), ("4096", 4096), ("16384", 16384)):
        monkeypatch.setenv(TC.ENV, value)
        assert TC.rows_a_call(2048) == rows


@pytest.mark.parametrize("name,switches,yes", [("exl3", {}, True), ("nvfp4", {}, False), ("exl3", {xc.ENV_WIDE: "0"}, False), ("exl3", {xc.ENV_GROUPED: "0"}, False)])
def test_only_a_kernel_that_takes_any_number_of_rows(monkeypatch, name, switches, yes):
    from flliper.srt import formhp_expert_format as ef

    monkeypatch.setattr(ef, "current", lambda: types.SimpleNamespace(name=name))
    for k, v in switches.items():
        monkeypatch.setenv(k, v)
    assert TC.any_rows() is yes


@pytest.mark.parametrize("counted", ["calls"], indirect=True)
@pytest.mark.parametrize("rows", [40, 21, 16])
def test_a_pass_in_two_ranges_computes_the_same_in_one_call_a_layer(server, counted, monkeypatch, rows):  # noqa: F811
    s = server(rows=rows)
    want = s.truth(counted)
    own, real = [], s.host.host_experts
    monkeypatch.setattr(s.host, "host_experts", lambda layer, h, sl, w: own.append((int(layer), int(h.shape[0]))) or real(layer, h, sl, w))
    split = []
    after = s.host._pfo_after_collect
    monkeypatch.setattr(s.host, "_pfo_after_collect", lambda *a, **k: split.append(a[0]) or after(*a, **k))
    n = -(-rows // 8)
    for most, calls in ((0, n), (1000, 1), (16, -(-rows // 16))):
        monkeypatch.setenv(TC.ENV, str(most))
        monkeypatch.setattr(TC, "any_rows", lambda: True)
        own.clear(), split.clear()
        got = s.run()
        assert once(counted()) and torch.equal(got, want), most
        assert [sum(1 for lay, _r in own if lay == layer) for layer in range(kit.L)] == [calls] * kit.L and sum(r for _l, r in own) == rows * kit.L, (most, own)
        assert len(split) >= kit.L                                                             # the first range got its rows out of the middle of every window: they still overlap


def test_the_streamed_experts_too(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_COLD_GROUPED_NVFP4", "0")
    seen = []
    for on in (False, True):
        monkeypatch.setattr(TC, "any_rows", lambda on=on: on)
        arenas, cs = cold._cs()
        fn, calls = cs.tier_fn, []
        cs.tier_fn = lambda mb, h, slots, w: calls.append(int(h.shape[0])) or fn(mb, h, slots, w)
        res = cold._round_with_rescue(cs, arenas)
        for layer, (got, (h, slots, w), _q) in res.items():
            cold.p1.assert_near(got, cold.p1.dense_reference(arenas[layer], h, slots, w))
        waves = cs.stats["waves"]
        assert calls == ([12] * waves if on else [8, 4] * waves)                               # 12 rows in sub-chunks of 8
        assert f" tier_calls={len(calls)} " in cs.issue_line()
        seen.append(waves)
    assert seen[0] == seen[1]


@pytest.fixture()
def kernel(monkeypatch):
    """EXL3's tier call with the kernel module stood in for by its contract; 700 rows are wide, 256 are not."""
    import test_formhp_exl3_cuda_1121 as x3

    f = x3.FakeExt()
    f.fused, f.gathers, f.decoded = [], 0, []
    for name in ("_TABLES", "_SCRATCH", "_FUSED", "_WIDE_OUT"):
        monkeypatch.setattr(xc, name, {})
    monkeypatch.delenv(xc.ENV_TILES, raising=False)
    xc.set_ext(f)
    g = torch.Generator().manual_seed(9)
    rows = 700
    ids = torch.stack([torch.randperm(x3.S + 3, generator=g)[:3] for _ in range(rows)]).to(torch.int64)
    ids[ids >= x3.S] = -1
    yield types.SimpleNamespace(block=x3._block(seed=5), x=(torch.randn(rows, x3.H, generator=g) * 0.5).to(torch.bfloat16), ids=ids, w=torch.rand(rows, 3, generator=g), H=x3.H, I=x3.I, rows=rows)
    xc.set_ext(None)


def test_an_own_expert_s_wide_call_writes_the_window_s_rows_themselves(kernel):
    k = kernel
    want = xc.masked_moe(k.x, k.block, k.ids, k.w, out_fp32=True)
    assert [int(o.shape[0]) for o in xc._WIDE_OUT[("cpu", k.H, k.I)]] == [1024]                  # the buffer of its own a wide call takes, for good
    xc._WIDE_OUT.clear()
    total = torch.full((k.rows + 200, k.H), 7.0)
    with TC.into(total[100: 100 + k.rows]):
        got = xc.masked_moe(k.x, k.block, k.ids, k.w, out_fp32=True)
    assert torch.equal(got, want) and torch.equal(total[100: 100 + k.rows], want) and got.data_ptr() != total[100].data_ptr()
    assert bool((total[:100] == 7.0).all() and (total[-100:] == 7.0).all())
    assert not any(xc._WIDE_OUT.values())                                                       # none of its own, and nothing stays lent


def test_a_streamed_expert_s_wide_call_adds_to_what_stands(kernel, monkeypatch):
    k = kernel
    one = xc.masked_moe(k.x, k.block, k.ids, k.w, out_fp32=True)
    xc._WIDE_OUT.clear()
    out = torch.randn(k.rows, k.H, generator=torch.Generator().manual_seed(3))
    before = out.clone()
    for n in (1, 2):
        with TC.into(out, add=True):
            xc.masked_moe(k.x, k.block, k.ids, k.w)
        assert torch.allclose(out, before + n * one, atol=2e-5 * float(one.abs().max()) + 1e-5) and type(out) is torch.Tensor
    monkeypatch.setenv(xc.ENV_GROUPED, "0")                                                     # another kernel: it writes its rows, it does not add
    with pytest.raises(RuntimeError, match="did not add"), TC.into(out, add=True):
        xc.masked_moe(k.x, k.block, k.ids, k.w)
    with pytest.raises(ValueError), TC.into(out, add=True):
        raise ValueError("the call failed")
    assert not any(xc._WIDE_OUT.values())


def test_which_calls_sum_there(monkeypatch):
    out, arena = types.SimpleNamespace(is_cuda=True), types.SimpleNamespace(codebook="mul1")
    monkeypatch.setattr(TC, "any_rows", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert TC.adds_there(arena, out, 7768, 2048) and not TC.adds_there(arena, out, 2048, 2048)
    assert not TC.adds_there(types.SimpleNamespace(codebook="mcg"), out, 7768, 2048) and not TC.adds_there(object(), out, 7768, 2048) and TC.wide(out, 7768, 2048)
    assert not TC.wide(torch.zeros(1), 7768, 2048)                                             # the processor
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert not TC.wide(out, 7768, 2048) and not TC.adds_there(arena, out, 7768, 2048)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(TC, "any_rows", lambda: False)
    assert not TC.wide(out, 7768, 2048)


@pytest.mark.parametrize("grouped", ["0", "1"])
def test_the_streamed_experts_of_a_window_add_up_in_its_one_buffer(monkeypatch, grouped):
    """The real cold stream, wave by wave and with all of a layer's waves in one call; its kernel stood in for by one that keeps EXL3's word (a buffer from ``_scratch``, zeroed, added into, a copy handed out)."""
    monkeypatch.setenv("FLLIPER_FORMHP_COLD_GROUPED_NVFP4", grouped)
    monkeypatch.setattr(TC, "any_rows", lambda: True)
    monkeypatch.setattr(TC, "adds_there", lambda arena, out, rows, sub: rows > sub)
    for name in ("_SCRATCH", "_WIDE_OUT"):
        monkeypatch.setattr(xc, name, {})
    monkeypatch.setattr(xc, "MAX_SLOTS", 4)
    arenas, cs = cold._cs()
    fn, lent = cs.tier_fn, []

    def tier(mb, h, slots, w):
        rows = int(h.shape[0])
        buf = xc._scratch(h.device, int(h.shape[1]), 32, rows)["out"][:rows]
        lent.append(isinstance(buf, TC._Sums))
        buf.zero_()
        buf += fn(mb, h, slots, w)
        return buf.to(torch.bfloat16)

    cs.tier_fn = tier
    hidden = int(cold.p1.window(40)[0].shape[1])
    monkeypatch.setattr(xc, "_SCRATCH", {("cpu", hidden, 32): {"out": torch.zeros(4, hidden)}})
    for layer, (got, (h, slots, w), _q) in cold._round_with_rescue(cs, arenas).items():
        cold.p1.assert_near(got, cold.p1.dense_reference(arenas[layer], h, slots, w))
    assert lent and all(lent) and not any(xc._WIDE_OUT.values())


def test_the_switch_is_on_and_in_the_switch_file():
    from flliper.srt import formhp_pf2b_switches as sw
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_TIER_CALL_ROWS.get() == 8192 and TC.ENV in sw.NAMES and pfo is not None
