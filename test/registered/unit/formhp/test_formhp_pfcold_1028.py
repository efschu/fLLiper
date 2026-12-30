# SPDX-License-Identifier: Apache-2.0
"""formhp-pfcold-1028: a 3080's cold share is copied to the card in ONE call per layer (P5 cold_apply).

PeerColdExecutor.stage_copy issued two ``copy_`` per cold row in a Python loop (gate/up + down) and read the row's scales one
numpy scalar at a time -- ~400-1300 rows a round per 3080 (FORMHP-PREFILLCLOCK rank=1/2 cold_experts), each copy a dispatcher
call with the GIL held, inside the peer's cold_apply section (prefetch_next stages layer + 1 there). Now the 2n copies go out as
ONE ``torch._foreach_copy_`` (the pattern of formhp-cpu3080gil-1027, 8c957c846) and the scales are read as one array.
``FLLIPER_FORMHP_PEER_COLD_FOREACH`` (default on).
"""

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.moe import formhp_peer_cold as PC  # noqa: E402


def _executor():
    import test_formhp_peercold_1026 as T
    import test_formhp_prefill_stream_1026 as ps

    arenas = {0: ps.arena(8)}
    sh = PC.create_local(PC.ColdShare.layout_for(arenas))
    sh.publish(T._place_into(sh, arenas))
    ex = PC.PeerColdExecutor(sh, 0, device="cpu", wave=8, tier_fn=ps.marlin_dense_tier_fn, emit=lambda line: None, ring_max=8)
    return ex, sh


def _bytes(pending):
    _k, _layer, rows, w13b, w2b, pos_lut, sg, sd, _c = pending
    return rows, w13b.clone(), w2b.clone(), pos_lut.clone(), sg.clone(), sd.clone()


def test_stage_copy_issues_one_foreach_copy_and_no_per_row_copy(monkeypatch):
    ex, _ = _executor()
    calls = {"copy_": 0, "foreach": 0}
    real_copy, real_fe = torch.Tensor.copy_, torch._foreach_copy_
    monkeypatch.setattr(torch.Tensor, "copy_", lambda self, *a, **k: (calls.__setitem__("copy_", calls["copy_"] + 1),
                                                                        real_copy(self, *a, **k))[1])
    monkeypatch.setattr(torch, "_foreach_copy_", lambda *a, **k: (calls.__setitem__("foreach", calls["foreach"] + 1),
                                                                   real_fe(*a, **k))[1])
    ex.stage_copy(0, [1, 4, 6, 7])
    assert calls == {"copy_": 0, "foreach": 1}


def test_the_staged_bytes_and_scales_equal_the_per_row_path(monkeypatch):
    rows = [1, 4, 6, 7]
    ex, sh = _executor()
    sh.scales[0, 4, 0] = 3.5  # a row whose scale a swap rewrote: read from the board, as before
    got = _bytes(ex.stage_copy(0, rows))
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_COLD_FOREACH", "0")
    ex2, sh2 = _executor()
    sh2.scales[0, 4, 0] = 3.5
    ref = _bytes(ex2.stage_copy(0, rows))
    for a, b in zip(got[1:], ref[1:]):
        assert torch.equal(a, b)
    assert float(ex._stream.arenas[0][4].sg) == 3.5 and float(ex._stream.arenas[0][4].su) == 3.5


def test_switch_off_keeps_the_per_row_copies(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_COLD_FOREACH", "0")
    ex, _ = _executor()
    n = {"copy_": 0}
    real = torch.Tensor.copy_
    monkeypatch.setattr(torch.Tensor, "copy_", lambda self, *a, **k: (n.__setitem__("copy_", n["copy_"] + 1), real(self, *a, **k))[1])
    ex.stage_copy(0, [1, 4])
    assert n["copy_"] >= 4


def _host_stream(wave=3):
    import test_formhp_prefill_stream_1026 as ps
    from flliper.srt.layers.moe import formhp_cold_stream as CS

    ex = ps.arena()
    return ps, ex, CS.GpuStreamColdWave({0: ex}, device="cpu", wave=wave, stream_all_min=1, sub_chunk_rows=5,
                                        tier_fn=ps.marlin_dense_tier_fn, pin=False)


def test_host_ring_copies_one_foreach_per_wave_and_the_same_result(monkeypatch):
    """The host card's cold stream (_copy_wave): ONE _foreach_copy_ per wave, the window's result bit-equal to the per-row path."""
    ps, ex, cs = _host_stream()
    h, slots, w = ps.window(1)
    n = {"foreach": 0}
    real_fe = torch._foreach_copy_
    monkeypatch.setattr(torch, "_foreach_copy_", lambda *a, **k: (n.__setitem__("foreach", n["foreach"] + 1), real_fe(*a, **k))[1])
    got = cs(0, h, slots, w)
    assert n["foreach"] == cs.stats["waves"] and n["foreach"] >= 2
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_COLD_FOREACH", "0")
    _, _, cs2 = _host_stream()
    n["foreach"] = 0
    ref = cs2(0, h, slots, w)
    assert n["foreach"] == 0
    assert torch.equal(got, ref)
