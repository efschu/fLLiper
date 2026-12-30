# SPDX-License-Identifier: Apache-2.0
"""FLLIPER_FORMHP_COLD_VIEWS: the streamed experts of a format whose staged rows are arena rows (EXL3) are computed where they landed, not from a copy: a layer that fits the ring no longer holds the ring
twice. What the copy was for -- the next wave may be written into a group while the last one is still being computed -- is held by the event the next copy waits for, now recorded behind the computing: that
order, and who uses a block that was given back, is test_v100_card_book_1225's. Here: the real class on small EXL3 experts."""
from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from test_formhp_exl3_format_1121 import _ckpt  # noqa: E402
from flliper.srt import formhp_expert_format as ef  # noqa: E402
from flliper.srt.expfmt.formats import exl3 as FX  # noqa: E402
from flliper.srt.expfmt.kernel_impl import exl3_arena as XA  # noqa: E402
from flliper.srt.expfmt.kernel_impl import exl3_cpu as xc  # noqa: E402
from flliper.srt.layers.moe import formhp_cold_stream as CS  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

SWITCH = "FLLIPER_FORMHP_COLD_VIEWS"
LAYERS, EXPERTS, ROWS, TOP = 4, 10, 12, 3
#: waves of two in three groups: layers 0 and 2 fit the ring (one call over it), layers 1 and 3 do not (a call a wave)
LIVE = {0: [1, 3, 6, 8], 1: list(range(10)), 2: [0, 2, 4, 5, 7, 9], 3: list(range(10))}


def _tier(mb, h, local, w):
    return XA.masked_moe(h, mb, local, w, out_fp32=True)


def test_a_copy_of_one_row_is_a_copy(cold):
    """The fields of a single staged row are one run of bytes already: ``contiguous()`` handed them out as they lay in the ring, and the ring was given back as if they had been copied."""
    from flliper.srt.expfmt.kernel_impl import exl3_rows as xr

    e = cold.arenas[0][0]
    for n in (1, 2):
        gu, down = torch.stack([e.gu] * n), torch.stack([e.down] * n)
        for views in (False, True):
            blk = xr.block_from_rows(gu, down, *FX.cpu_geometry(), 3, 3, FX.boot_codebook(), views)
            for f in XA.FIELDS:
                own = getattr(blk, f).untyped_storage().data_ptr()
                assert (own in (gu.untyped_storage().data_ptr(), down.untyped_storage().data_ptr())) is views, (n, f)


@pytest.fixture()
def cold(tmp_path, monkeypatch):
    monkeypatch.delenv(SWITCH, raising=False)
    _ckpt(str(tmp_path / "ck"), {l: (3, 3) for l in range(LAYERS)})
    fmt = ef.activate_from_checkpoint(str(tmp_path / "ck"))
    h, i = FX.cpu_geometry()
    g = torch.Generator().manual_seed(17)
    arenas = {l: [xc.synthetic_rows(h, i, 3, 3, g, FX.boot_codebook()) for _ in range(EXPERTS)] for l in range(LAYERS)}

    def make(tier=_tier, **kw):
        cs = CS.GpuStreamColdWave(arenas, device="cpu", wave=2, stream_all_min=1, sub_chunk_rows=8, convert=fmt.ops.cold_convert(), tier_fn=tier, pin=False, ring_slots=6, side_wave=2, **kw)
        cs.ring_rows_per_group = 1
        cs.live_rows = lambda layer: LIVE[layer]
        return cs

    def window(layer, rows=None):
        q = torch.Generator().manual_seed(100 + layer)
        pick = torch.tensor(LIVE[layer] if rows is None else rows)
        slots = torch.stack([pick[torch.randperm(len(pick), generator=q)[:TOP]] for _ in range(ROWS)]).to(torch.int32)
        slots[2, 1] = -1                                    # (another tier's lookup)
        return torch.randn(ROWS, h, generator=q), slots, torch.rand(ROWS, TOP, generator=q)

    yield types.SimpleNamespace(make=make, window=window, arenas=arenas)
    ef.set_current(None)
    FX.set_boot_checkpoint(None)


def _pass(cs, cold):
    return [cs(l, *cold.window(l)) for l in range(LAYERS)]


def test_the_answers_are_the_ones_of_the_copy(cold, monkeypatch):
    monkeypatch.setenv(SWITCH, "0")
    off = cold.make()
    ref = _pass(off, cold)
    monkeypatch.setenv(SWITCH, "1")
    on = cold.make()
    got = _pass(on, cold)
    assert on.stats["grouped_calls"] == off.stats["grouped_calls"] == 2 and on.stats["grouped_fallback"] == 2      # both ways were walked
    for l, (a, b) in enumerate(zip(got, ref)):
        assert torch.equal(a, b), f"layer {l}"
        assert float(a.abs().max()) > 0


@pytest.mark.parametrize("call_rows, pieces", [("0", 2), ("8192", 1)])
def test_nothing_is_there_twice_when_the_experts_are_computed(cold, monkeypatch, call_rows, pieces):
    """``pieces``: the kernel's calls over a window's 12 rows -- one a sub-chunk of 8, or one for all of them (FORMHP-TIER-CALLS, the default)."""
    monkeypatch.setenv("FLLIPER_FORMHP_TIER_CALL_ROWS", call_rows)
    seen, took = [], []

    def tier(mb, h, local, w):
        took.append(int(h.shape[0]))
        field = mb.w13
        rows = {b[0].untyped_storage().data_ptr() for b in (cs._ring or [])}
        own = field.untyped_storage()
        seen.append((own.data_ptr() in rows, own.nbytes() == field.numel() * field.element_size()))
        return _tier(mb, h, local, w)

    for on in ("0", "1"):
        monkeypatch.setenv(SWITCH, on)
        seen.clear(), took.clear()
        cs = cold.make(tier)
        _pass(cs, cold)
        cs(3, *cold.window(3), rows=[1, 4, 5])              # a second call on the layer: its own buffers
        assert cs.stats["side_calls"] == 1 and cs.stats["side_waves"] == 2
        waves = 1 + 5 + 1 + 5                               # (one call over the ring, or one a wave)
        main, side = seen[:-2 * pieces], seen[-2 * pieces:]
        assert len(main) == pieces * waves and sum(took) == ROWS * (waves + 2), "every wave over all the rows, each row once"
        if on == "1":
            assert all(m == (True, False) for m in main) and all(s == (False, False) for s in side)
        else:
            assert all(s == (False, True) for s in seen), "the copy: a field with bytes of its own"


def test_a_format_that_converts_is_left_alone(cold):
    cs = cold.make()
    assert callable(cs._in_place())
    cs.convert = lambda a, b, c, d, layer=None: None        # (Marlin formats: another layout on the card)
    assert cs._in_place() is None


@pytest.mark.parametrize("raw, on", [(None, True), ("", True), ("1", True), ("0", False), ("off", False), ("no", False)])
def test_the_switch_is_on_and_can_be_changed_while_the_server_runs(cold, monkeypatch, raw, on):
    from flliper.srt import formhp_pf2b_switches as sw

    monkeypatch.delenv(SWITCH, raising=False)
    if raw is not None:
        monkeypatch.setenv(SWITCH, raw)
    assert CS.cold_views_on() is on and (cold.make()._in_place() is not None) is on
    assert SWITCH in sw.NAMES
